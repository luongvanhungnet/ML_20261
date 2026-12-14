"""Checkpoint 2 - phase 1: baseline Decision Tree + Random Forest on UNSW-NB15 (attack_cat, 10 classes).

The official TEST set is not used for modelling here: it is read only for the data checks of
step 1 (class distribution, exact overlap with train). All model numbers come from stratified
5-fold CV on a stratified 60,000-row sample of the official TRAIN set.

Usage (one command, from the repo root):
    python checkpoint2/rf_baseline_unsw.py                 # full run (~ several minutes)
    python checkpoint2/rf_baseline_unsw.py --summary-only  # rebuild SUMMARY_phase1.md from the result files

Outputs in checkpoint2/phase1/:
    data_checks.json, shortcut_check.csv, results_phase1.csv,
    cv_per_class_<model>_<features>_<weight>.csv, confusion_oof_<best RF>.csv/.png,
    SUMMARY_phase1.md, run_log.txt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from data_unsw import (HERE, SEED, TARGET, TTL_COLS, feature_columns, load_raw, make_pipeline, split_xy,
                       stratified_sample)

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
OUT = HERE / "phase1"
SHORTCUT_N, CV_N = 20_000, 60_000
FIT_LIMIT_S = 600
MODELS = ("DT", "RF")
FEATURE_SETS = ("all_features", "no_ttl")
WEIGHTS = ("none", "balanced")


class Tee:
    """Mirror stdout into run_log.txt."""
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def make_estimator(model: str, weight: str):
    if model == "DT":
        return DecisionTreeClassifier(random_state=SEED, class_weight=None if weight == "none" else "balanced")
    return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED,
                                  class_weight=None if weight == "none" else "balanced_subsample")


def row_hash(df: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(df, index=False)


# ---------------------------------------------------------------- 1. data checks
def data_checks(train: pd.DataFrame, test: pd.DataFrame, info: dict) -> dict:
    feats = feature_columns(train)
    out = {"files": info, "n_features": len(feats), "features": feats, "ttl_columns": TTL_COLS}

    dist = pd.DataFrame({"train_count": train[TARGET].value_counts(), "test_count": test[TARGET].value_counts()})
    dist = dist.fillna(0).astype(int).sort_values("train_count", ascending=False)
    dist["train_pct"] = (dist["train_count"] / len(train) * 100).round(2)
    dist["test_pct"] = (dist["test_count"] / len(test) * 100).round(2)
    out["class_distribution"] = dist.to_dict(orient="index")

    hashes = {}
    for name, df in (("train", train), ("test", test)):
        h_full, h_feat = row_hash(df[feats + [TARGET]]), row_hash(df[feats])
        hashes[name] = (h_full, h_feat)
        n_labels = df.groupby(h_feat.values)[TARGET].nunique()
        conflicting = n_labels[n_labels > 1].index
        in_conflict = h_feat.isin(conflicting)
        out[name] = {
            "rows": int(len(df)),
            "duplicate_rows": int(h_full.duplicated().sum()),
            "duplicate_rows_pct": round(float(h_full.duplicated().mean() * 100), 2),
            "unique_rows": int(h_full.nunique()),
            "conflicting_feature_vectors": int(len(conflicting)),
            "rows_with_conflicting_labels": int(in_conflict.sum()),
            "rows_with_conflicting_labels_by_class": {k: int(v) for k, v in
                                                      df.loc[in_conflict.values, TARGET].value_counts().items()},
        }
    tr_full, tr_feat = set(hashes["train"][0]), set(hashes["train"][1])
    te_full, te_feat = hashes["test"]
    out["test_vs_train"] = {
        "test_rows_identical_to_a_train_row": int(te_full.isin(tr_full).sum()),
        "test_rows_identical_to_a_train_row_pct": round(float(te_full.isin(tr_full).mean() * 100), 2),
        "unique_records_in_both": int(len(set(te_full) & tr_full)),
        "test_rows_with_features_seen_in_train": int(te_feat.isin(tr_feat).sum()),
        "test_rows_with_features_seen_in_train_but_label_differs":
            int((te_feat.isin(tr_feat) & ~te_full.isin(tr_full)).sum()),
    }
    return out


# ---------------------------------------------------------------- 2. shortcut check
def shortcut_check(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scoring = {"macro_f1": "f1_macro", "accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy"}
    no_ttl = [c for c in X.columns if c not in TTL_COLS]
    runs = [(f, "single_feature", [f], DecisionTreeClassifier(max_depth=3, random_state=SEED)) for f in X.columns]
    runs += [("ALL features (depth=3)", "reference", list(X.columns),
              DecisionTreeClassifier(max_depth=3, random_state=SEED)),
             ("no_ttl features (depth=3)", "reference", no_ttl,
              DecisionTreeClassifier(max_depth=3, random_state=SEED)),
             ("Dummy (most_frequent)", "reference", list(X.columns), DummyClassifier(strategy="most_frequent"))]
    rows = []
    for name, kind, cols, est in runs:
        s = cross_validate(make_pipeline(est, cols), X[cols], y, cv=skf, scoring=scoring)
        rows.append({"feature": name, "kind": kind, "is_ttl": name in TTL_COLS,
                     "macro_f1_mean": s["test_macro_f1"].mean(), "macro_f1_std": s["test_macro_f1"].std(),
                     "accuracy_mean": s["test_accuracy"].mean(),
                     "balanced_accuracy_mean": s["test_balanced_accuracy"].mean()})
    df = pd.DataFrame(rows)
    ranked = df[df["kind"] == "single_feature"].sort_values("macro_f1_mean", ascending=False)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return pd.concat([ranked, df[df["kind"] == "reference"]], ignore_index=True)


# ---------------------------------------------------------------- 3. cross-validation
def run_cv(model, feat_tag, weight, X, y, folds, labels):
    feats = list(X.columns) if feat_tag == "all_features" else [c for c in X.columns if c not in TTL_COLS]
    est = make_estimator(model, weight)
    oof = np.empty(len(y), dtype=object)
    fold_rows, fold_class_f1 = [], []
    for k, (tr, va) in enumerate(folds, 1):
        pipe = clone(make_pipeline(est, feats))
        t0 = time.perf_counter()
        pipe.fit(X.iloc[tr][feats], y.iloc[tr])
        fit_t = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = pipe.predict(X.iloc[va][feats])
        pred_t = time.perf_counter() - t0
        pred_tr = pipe.predict(X.iloc[tr][feats])
        y_va = y.iloc[va]
        oof[va] = pred
        fold_rows.append({"macro_f1": f1_score(y_va, pred, average="macro", labels=labels),
                          "accuracy": accuracy_score(y_va, pred),
                          "balanced_accuracy": balanced_accuracy_score(y_va, pred),
                          "train_macro_f1": f1_score(y.iloc[tr], pred_tr, average="macro", labels=labels),
                          "fit_s": fit_t, "predict_s": pred_t})
        fold_class_f1.append(f1_score(y_va, pred, average=None, labels=labels))
        print(f"  {model} {feat_tag:<12} {weight:<8} fold {k}: macro-F1 {fold_rows[-1]['macro_f1']:.4f} "
              f"| fit {fit_t:6.1f}s | predict {pred_t:5.2f}s", flush=True)
    f = pd.DataFrame(fold_rows)
    oof = oof.astype(str)
    p, r, f1, sup = precision_recall_fscore_support(y, oof, labels=labels, zero_division=0)
    fold_class_f1 = np.vstack(fold_class_f1)
    per_class = pd.DataFrame({"class": labels, "precision_oof": p, "recall_oof": r, "f1_oof": f1,
                              "f1_fold_mean": fold_class_f1.mean(0), "f1_fold_std": fold_class_f1.std(0),
                              "support": sup})
    row = {"model": model, "features": feat_tag, "class_weight": weight,
           "class_weight_param": None if weight == "none" else ("balanced" if model == "DT" else "balanced_subsample"),
           "n_features": len(feats),
           "cv_macro_f1_mean": f["macro_f1"].mean(), "cv_macro_f1_std": f["macro_f1"].std(),
           "cv_accuracy_mean": f["accuracy"].mean(), "cv_accuracy_std": f["accuracy"].std(),
           "cv_balanced_accuracy_mean": f["balanced_accuracy"].mean(),
           "cv_balanced_accuracy_std": f["balanced_accuracy"].std(),
           "train_macro_f1_mean": f["train_macro_f1"].mean(),
           "overfit_gap": f["train_macro_f1"].mean() - f["macro_f1"].mean(),
           "oof_macro_f1": f1_score(y, oof, average="macro", labels=labels),
           "fit_time_s_mean": f["fit_s"].mean(), "fit_time_s_max": f["fit_s"].max(),
           "predict_time_s_mean": f["predict_s"].mean(),
           "cv_rows": len(y), "cv_folds": len(folds)}
    row.update({f"f1_oof_{c}": v for c, v in zip(labels, f1)})
    return row, oof, per_class


def save_confusion(y, oof, labels, title, slug):
    cm = confusion_matrix(y, oof, labels=labels)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    pd.DataFrame(cm_pct, index=labels, columns=labels).rename_axis("true \\ predicted").to_csv(
        OUT / f"confusion_oof_{slug}_rownorm_pct.csv", float_format="%.4f")
    pd.DataFrame(cm, index=labels, columns=labels).rename_axis("true \\ predicted").to_csv(
        OUT / f"confusion_oof_{slug}_counts.csv")
    annot = np.array([[f"{cm_pct[i, j]:.1f}%" if cm[i, j] else "" for j in range(len(labels))]
                      for i in range(len(labels))])
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(cm_pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100, square=True, linewidths=1,
                linecolor="white", xticklabels=labels, yticklabels=labels, annot_kws={"size": 9},
                cbar_kws={"label": "% of true class (row-normalised)", "shrink": 0.7}, ax=ax)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    plt.tight_layout()
    fig.savefig(OUT / f"confusion_oof_{slug}.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 4. summary (reads result files only)
def f4(x):
    return f"{x:.4f}"


def write_summary():
    checks = json.loads((OUT / "data_checks.json").read_text(encoding="utf-8"))
    res = pd.read_csv(OUT / "results_phase1.csv")
    sc = pd.read_csv(OUT / "shortcut_check.csv")
    run = checks["run"]
    best_slug = run["best_rf_config"]
    best = res[(res["model"] == "RF")].sort_values("cv_macro_f1_mean", ascending=False).iloc[0]
    cm = pd.read_csv(OUT / f"confusion_oof_{best_slug}_rownorm_pct.csv", index_col=0)
    per_class = pd.read_csv(OUT / f"cv_per_class_{best_slug}.csv")
    tr, tv = checks["train"], checks["test_vs_train"]
    files = checks["files"]

    L = ["# Checkpoint 2 – Giai đoạn 1: Baseline DT + RF trên UNSW-NB15 (`attack_cat`, 10 lớp)", ""]
    L.append(f"**Thiết lập.** Train chính thức là `{files['train_file']}` ({files['train_rows']:,} dòng). "
             f"Tên hai file bị đảo nên script chọn train theo số dòng. Mẫu CV có {run['cv_rows']:,} dòng phân tầng, "
             f"chia {run['cv_folds']} fold, seed {SEED}. Có {checks['n_features']} đặc trưng "
             f"(`proto/service/state` dùng OrdinalEncoder); cấu hình no_ttl bỏ `sttl, dttl, ct_state_ttl`. "
             f"**Tập test chưa được dùng để huấn luyện hay đánh giá.**")
    L.append(f"**Dữ liệu.** Train có {tr['duplicate_rows']:,} dòng trùng ({tr['duplicate_rows_pct']}%) và "
             f"{tr['rows_with_conflicting_labels']:,} dòng thuộc {tr['conflicting_feature_vectors']:,} vector đặc trưng "
             f"mang nhiều nhãn. {tv['test_rows_identical_to_a_train_row']:,} dòng test "
             f"({tv['test_rows_identical_to_a_train_row_pct']}%) trùng hệt một dòng train. "
             f"Mẫu CV có {run['cv_duplicate_rows']:,} dòng trùng ({run['cv_duplicate_rows_pct']}%), "
             f"nên điểm CV có thể hơi lạc quan.")
    L += ["", "## 1. Kết quả CV 5-fold", "",
          "| Mô hình | Đặc trưng | class_weight | CV Macro-F1 | Accuracy | Bal. Acc | Train Macro-F1 | Gap | Fit (s/fold) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in res.iterrows():
        L.append(f"| {r['model']} | {r['features']} | {r['class_weight']} | "
                 f"{f4(r['cv_macro_f1_mean'])} ± {f4(r['cv_macro_f1_std'])} | {f4(r['cv_accuracy_mean'])} | "
                 f"{f4(r['cv_balanced_accuracy_mean'])} | {f4(r['train_macro_f1_mean'])} | {f4(r['overfit_gap'])} | "
                 f"{r['fit_time_s_mean']:.1f} |")
    L.append(f"\nLần fit lâu nhất mất {res['fit_time_s_max'].max():.1f} s (giới hạn {FIT_LIMIT_S} s), "
             f"nên không cần giảm mẫu. Train Macro-F1 chỉ đạt {res['train_macro_f1_mean'].min():.4f}–"
             f"{res['train_macro_f1_mean'].max():.4f} dù cây mọc hết cỡ. Một nguyên nhân là "
             f"{tr['rows_with_conflicting_labels']:,} dòng train có vector đặc trưng trùng nhau nhưng khác nhãn, "
             f"nên mô hình không thể khớp hoàn toàn.")

    L += ["", "## 2. Mức giảm Macro-F1 khi bỏ TTL (all_features − no_ttl)", "",
          "| Mô hình | class_weight | all_features | no_ttl | Δ |", "|---|---|---|---|---|"]
    drops = {}
    for m in MODELS:
        for w in WEIGHTS:
            a = res[(res.model == m) & (res.features == "all_features") & (res.class_weight == w)].iloc[0]
            b = res[(res.model == m) & (res.features == "no_ttl") & (res.class_weight == w)].iloc[0]
            drops[(m, w)] = a["cv_macro_f1_mean"] - b["cv_macro_f1_mean"]
            L.append(f"| {m} | {w} | {f4(a['cv_macro_f1_mean'])} | {f4(b['cv_macro_f1_mean'])} | "
                     f"{drops[(m, w)]:+.4f} |")

    single = sc[sc["kind"] == "single_feature"].head(5)
    ref = sc[sc["kind"] == "reference"].set_index("feature")
    L += ["", f"## 3. Top 5 đặc trưng \"đường tắt\" (cây depth=3 dùng 1 đặc trưng, 3-fold, mẫu {run['shortcut_rows']:,} dòng)", ""]
    L.append(" · ".join(f"**{r['feature']}** {f4(r['macro_f1_mean'])} (acc {f4(r['accuracy_mean'])})"
                        for _, r in single.iterrows()))
    L.append(f"\nĐể so sánh, cùng cây depth=3: dùng toàn bộ đặc trưng đạt "
             f"{f4(ref.loc['ALL features (depth=3)', 'macro_f1_mean'])}, dùng no_ttl đạt "
             f"{f4(ref.loc['no_ttl features (depth=3)', 'macro_f1_mean'])}, còn Dummy (luôn đoán lớp đông nhất) đạt "
             f"{f4(ref.loc['Dummy (most_frequent)', 'macro_f1_mean'])}. Đặc trưng mạnh nhất khi đứng một mình "
             f"chỉ bằng {single.iloc[0]['macro_f1_mean'] / best['cv_macro_f1_mean']:.0%} Macro-F1 của RF tốt nhất "
             f"({f4(best['cv_macro_f1_mean'])}). Vậy với bài toán 10 lớp, **không có đặc trưng đơn lẻ nào là "
             f"đường tắt**.")

    worst = per_class.sort_values("f1_oof").head(3)
    L += ["", f"## 4. Ba lớp có F1 thấp nhất (RF tốt nhất: `{best_slug}`, out-of-fold)", ""]
    for _, r in worst.iterrows():
        row = cm.loc[r["class"]].drop(r["class"]).sort_values(ascending=False).head(2)
        conf = ", ".join(f"{k} {v:.1f}%" for k, v in row.items())
        L.append(f"* **{r['class']}**: F1 {f4(r['f1_oof'])}, recall {f4(r['recall_oof'])}, "
                 f"có {int(r['support'])} mẫu. Bị đoán nhầm sang: {conf}.")

    m, w = "RF", best["class_weight"]
    d = drops[(m, w)]
    a = res[(res.model == m) & (res.features == "all_features") & (res.class_weight == w)].iloc[0]
    b = res[(res.model == m) & (res.features == "no_ttl") & (res.class_weight == w)].iloc[0]
    ttl_ranks = sc[(sc["kind"] == "single_feature") & (sc["is_ttl"])][["feature", "rank"]]
    ttl_txt = ", ".join(f"{r.feature} hạng {int(r.rank)}" for r in ttl_ranks.itertuples())
    L += ["", "## 5. Đề xuất bối cảnh chính", ""]
    sd_a, sd_b = a["cv_macro_f1_std"], b["cv_macro_f1_std"]
    rel = "nhỏ hơn" if d < min(sd_a, sd_b) else "xấp xỉ" if d < 2 * max(sd_a, sd_b) else "lớn hơn hẳn"
    span = f"{min(drops.values()):+.4f} đến {max(drops.values()):+.4f}"
    if d < 0.02:
        L.append(f"**Chọn no_ttl.** Trên cả 4 cặp cấu hình, bỏ 3 cột TTL làm Macro-F1 thay đổi từ {span}. "
                 f"Với RF tốt nhất (class_weight={w}), mức giảm là {d:+.4f} (từ {f4(a['cv_macro_f1_mean'])} xuống "
                 f"{f4(b['cv_macro_f1_mean'])}), {rel} độ lệch chuẩn giữa các fold ({sd_a:.4f} / {sd_b:.4f}). "
                 f"Dùng một mình thì TTL không phải đường tắt ({ttl_txt}). Tuy nhiên, theo EDA, giá trị TTL gắn với "
                 f"cấu hình testbed hơn là với hành vi tấn công. Bỏ chúng gần như không mất hiệu năng mà loại được "
                 f"nguy cơ mô hình học theo testbed. all_features vẫn được giữ làm cấu hình tham chiếu.")
    else:
        L.append(f"**Chọn no_ttl, kèm all_features làm cận trên.** Bỏ TTL làm Macro-F1 thay đổi từ {span}. "
                 f"Với RF tốt nhất (class_weight={w}), mức giảm là {d:+.4f} (từ {f4(a['cv_macro_f1_mean'])} xuống "
                 f"{f4(b['cv_macro_f1_mean'])}), {rel} độ lệch chuẩn giữa các fold, tức là mô hình dựa đáng kể vào "
                 f"TTL ({ttl_txt}). Kết quả no_ttl phản ánh khả năng tổng quát hoá trung thực hơn; khoảng chênh với "
                 f"all_features là phần hiệu năng đến từ TTL.")
    (OUT / "SUMMARY_phase1.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Saved {OUT / 'SUMMARY_phase1.md'}")


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)
    sys.stdout = Tee(OUT / "run_log.txt")
    t_start = time.perf_counter()
    np.random.seed(SEED)

    train, test, info = load_raw()
    print(f"Train = {info['train_file']} ({info['train_rows']:,} rows) | "
          f"Test = {info['test_file']} ({info['test_rows']:,} rows) | names swapped: {info['file_names_swapped']}")

    print("\n[1] Data checks", flush=True)
    checks = data_checks(train, test, info)
    print(json.dumps({k: checks[k] for k in ("train", "test", "test_vs_train")}, indent=1))
    X, y = split_xy(train)
    del test                                   # the test set is not used after the data checks

    print(f"\n[2] Shortcut check: depth-3 tree on each single feature, 3-fold, {SHORTCUT_N:,}-row sample", flush=True)
    X_s, y_s = stratified_sample(X, y, SHORTCUT_N)
    sc = shortcut_check(X_s, y_s)
    sc.to_csv(OUT / "shortcut_check.csv", index=False)
    print(sc.head(10).to_string(index=False))
    print(sc[sc["kind"] == "reference"].to_string(index=False))

    print(f"\n[3] 5-fold stratified CV on a {CV_N:,}-row stratified train sample", flush=True)
    X_c, y_c = stratified_sample(X, y, CV_N)
    X_c, y_c = X_c.reset_index(drop=True), y_c.reset_index(drop=True)
    labels = y_c.value_counts().index.tolist()
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_c, y_c))
    cv_dup = row_hash(pd.concat([X_c, y_c], axis=1)).duplicated()
    checks["run"] = {"seed": SEED, "shortcut_rows": int(len(y_s)), "cv_rows": int(len(y_c)), "cv_folds": len(folds),
                     "cv_class_counts": {k: int(v) for k, v in y_c.value_counts().items()},
                     "cv_duplicate_rows": int(cv_dup.sum()), "cv_duplicate_rows_pct": round(float(cv_dup.mean() * 100), 2)}

    rows, oofs = [], {}
    for model in MODELS:
        for feat_tag in FEATURE_SETS:
            for weight in WEIGHTS:
                slug = f"{model}_{feat_tag}_{weight}"
                row, oof, per_class = run_cv(model, feat_tag, weight, X_c, y_c, folds, labels)
                per_class.to_csv(OUT / f"cv_per_class_{slug}.csv", index=False)
                rows.append(row)
                oofs[slug] = oof
                print(f"{slug:<28} CV macro-F1 {row['cv_macro_f1_mean']:.4f} +/- {row['cv_macro_f1_std']:.4f} | "
                      f"train {row['train_macro_f1_mean']:.4f} | gap {row['overfit_gap']:.4f}", flush=True)
                if row["fit_time_s_max"] > FIT_LIMIT_S:
                    print(f"WARNING: a fit took {row['fit_time_s_max']:.0f}s > {FIT_LIMIT_S}s - reduce CV_N")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results_phase1.csv", index=False)

    best = res[res["model"] == "RF"].sort_values("cv_macro_f1_mean", ascending=False).iloc[0]
    best_slug = f"RF_{best['features']}_{best['class_weight']}"
    save_confusion(y_c, oofs[best_slug], labels,
                   f"RF ({best['features']}, class_weight={best['class_weight']}): out-of-fold confusion matrix\n"
                   f"5-fold CV on {len(y_c):,} train rows, OOF macro-F1 {best['oof_macro_f1']:.4f}", best_slug)
    checks["run"]["best_rf_config"] = best_slug
    checks["run"]["total_runtime_s"] = round(time.perf_counter() - t_start, 1)
    (OUT / "data_checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary()
    print(f"Total runtime: {checks['run']['total_runtime_s']} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-only", action="store_true", help="rebuild SUMMARY_phase1.md from result files")
    if parser.parse_args().summary_only:
        write_summary()
    else:
        main()
