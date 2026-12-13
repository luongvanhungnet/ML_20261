"""Checkpoint 2 - phase 2: tuned HistGradientBoosting on UNSW-NB15 (attack_cat, 10 classes), no_ttl as main setting.

Steps
 1. Same 60,000-row stratified train sample as phase 1, two 5-fold CV protocols:
      stratified - StratifiedKFold (the phase-1 folds)
      group      - StratifiedGroupKFold, groups = identical no_ttl feature vectors, so duplicated rows never
                   sit on both sides of a split (a more honest estimate: ~30% of the sample are duplicates).
 2. Random search over HistGradientBoosting on the group protocol: class-weight exponent alpha
    (sample weight = balanced_weight ** alpha), learning_rate, max_leaf_nodes, min_samples_leaf, l2_regularization.
 3. Comparison under both protocols: phase-1 DT / RF baselines, the screening HGB (alpha 0.5, defaults),
    the tuned HGB (no_ttl and all_features).
 4. Per-class decision weights on predicted probabilities (argmax of proba * w), learned on out-of-fold
    probabilities of the tuned HGB on the FULL train set (group 5-fold). Their gain is estimated by
    cross-fitting (learn on 4 folds, score the 5th); they are used only if that gain is positive.
 5. Final models are trained on the full train set. The official TEST set is read only here, once,
    after every choice above is fixed.

Usage (from the repo root):
    python checkpoint2/hgb_phase2_unsw.py                 # full run
    python checkpoint2/hgb_phase2_unsw.py --summary-only  # rebuild SUMMARY_phase2.md from the result files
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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import ParameterSampler, StratifiedGroupKFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from data_unsw import HERE, SEED, TTL_COLS, load_raw, load_test, make_pipeline, split_xy, stratified_sample
from rf_baseline_unsw import Tee, row_hash

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
OUT = HERE / "phase2"
CV_N = 60_000
N_SEARCH = 24
N_BOOT = 1000
FIT_LIMIT_S = 600
PARAM_SPACE = {"alpha": [0.0, 0.25, 0.5, 0.75, 1.0],
               "learning_rate": [0.05, 0.1, 0.2],
               "max_leaf_nodes": [15, 31, 63, 127],
               "min_samples_leaf": [10, 20, 50, 100],
               "l2_regularization": [0.0, 0.1, 1.0]}
SCREEN = {"alpha": 0.5, "learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 20,
          "l2_regularization": 0.0}                      # sklearn defaults + sqrt class weights (screening run)
WEIGHT_GRID = np.geomspace(0.25, 4.0, 17)


# ---------------------------------------------------------------- models
def make_hgb(p):
    return HistGradientBoostingClassifier(learning_rate=p["learning_rate"], max_leaf_nodes=p["max_leaf_nodes"],
                                          min_samples_leaf=p["min_samples_leaf"],
                                          l2_regularization=p["l2_regularization"], max_iter=500,
                                          early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
                                          random_state=SEED)


SPEC_DT = {"name": "DT_none", "kind": "dt", "params": {}}
SPEC_RF = {"name": "RF_balanced_subsample", "kind": "rf", "params": {}}


def spec_hgb(name, params):
    return {"name": name, "kind": "hgb", "params": dict(params)}


def fit_model(spec, feats, X, y):
    """Fit the pipeline of `spec` on X[feats]; HGB gets sample weights balanced_weight ** alpha."""
    if spec["kind"] == "dt":
        est, alpha = DecisionTreeClassifier(random_state=SEED), 0.0
    elif spec["kind"] == "rf":
        est, alpha = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED,
                                            class_weight="balanced_subsample"), 0.0
    else:
        est, alpha = make_hgb(spec["params"]), spec["params"]["alpha"]
    pipe = make_pipeline(est, feats)
    kw = {"model__sample_weight": compute_sample_weight("balanced", y) ** alpha} if alpha > 0 else {}
    t0 = time.perf_counter()
    pipe.fit(X[feats], y, **kw)
    return pipe, time.perf_counter() - t0


def cv_run(spec, feats, X, y, folds, labels):
    f1s, accs, baccs, tr_f1s, fits, iters = [], [], [], [], [], []
    oof = np.empty(len(y), dtype=object)
    for tr, va in folds:
        pipe, fit_t = fit_model(spec, feats, X.iloc[tr], y.iloc[tr])
        pred = pipe.predict(X.iloc[va][feats])
        oof[va] = pred
        y_va = y.iloc[va]
        f1s.append(f1_score(y_va, pred, average="macro", labels=labels))
        accs.append(accuracy_score(y_va, pred))
        baccs.append(balanced_accuracy_score(y_va, pred))
        tr_f1s.append(f1_score(y.iloc[tr], pipe.predict(X.iloc[tr][feats]), average="macro", labels=labels))
        fits.append(fit_t)
        if spec["kind"] == "hgb":
            iters.append(pipe[-1].n_iter_)
    per_class = f1_score(y, oof.astype(str), average=None, labels=labels)
    row = {"model": spec["name"], "features": "all_features" if set(TTL_COLS) <= set(feats) else "no_ttl",
           "cv_macro_f1_mean": np.mean(f1s), "cv_macro_f1_std": np.std(f1s, ddof=1),
           "cv_accuracy_mean": np.mean(accs), "cv_balanced_accuracy_mean": np.mean(baccs),
           "train_macro_f1_mean": np.mean(tr_f1s), "overfit_gap": np.mean(tr_f1s) - np.mean(f1s),
           "fit_time_s_mean": np.mean(fits), "fit_time_s_max": np.max(fits),
           "hgb_n_iter_mean": np.mean(iters) if iters else np.nan}
    row.update({f"f1_oof_{c}": v for c, v in zip(labels, per_class)})
    return row


# ---------------------------------------------------------------- fast metrics on integer labels
def macro_f1_int(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)))


def fit_decision_weights(P, y, rounds=3):
    """Coordinate ascent on per-class multipliers w (prediction = argmax(P * w)) to maximise macro-F1."""
    k = P.shape[1]
    w = np.ones(k)
    best = macro_f1_int(y, P.argmax(1), k)
    for _ in range(rounds):
        improved = False
        for c in range(k):
            for g in WEIGHT_GRID:
                trial = w.copy()
                trial[c] = g
                s = macro_f1_int(y, (P * trial).argmax(1), k)
                if s > best + 1e-9:
                    best, w, improved = s, trial, True
        if not improved:
            break
    return w, best


def save_confusion(y_true, y_pred, labels, title, slug):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    pd.DataFrame(cm_pct, index=labels, columns=labels).rename_axis("true \\ predicted").to_csv(
        OUT / f"confusion_{slug}_rownorm_pct.csv", float_format="%.4f")
    pd.DataFrame(cm, index=labels, columns=labels).rename_axis("true \\ predicted").to_csv(
        OUT / f"confusion_{slug}_counts.csv")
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
    fig.savefig(OUT / f"confusion_{slug}.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)
    sys.stdout = Tee(OUT / "run_log.txt")
    t_start = time.perf_counter()
    np.random.seed(SEED)

    train, _, info = load_raw()                  # the test frame is discarded here, re-read only in step 5
    X, y = split_xy(train)
    del train
    all_feats = list(X.columns)
    no_ttl = [c for c in all_feats if c not in TTL_COLS]
    labels = y.value_counts().index.tolist()
    print(f"Train = {info['train_file']} ({len(y):,} rows), {len(no_ttl)} no_ttl features", flush=True)

    X_c, y_c = stratified_sample(X, y, CV_N)
    X_c, y_c = X_c.reset_index(drop=True), y_c.reset_index(drop=True)
    groups = row_hash(X_c[no_ttl]).values
    folds_s = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_c, y_c))
    folds_g = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_c, y_c, groups))
    group_sizes = pd.Series(groups).map(pd.Series(groups).value_counts())
    run = {"seed": SEED, "train_file": info["train_file"], "train_rows": int(len(y)), "cv_rows": int(len(y_c)),
           "cv_groups": int(pd.Series(groups).nunique()),
           "cv_rows_in_shared_groups_pct": round(float((group_sizes > 1).mean() * 100), 2),
           "n_search": N_SEARCH, "param_space": PARAM_SPACE, "screen_params": SCREEN}
    print(f"CV sample {len(y_c):,} rows, {run['cv_groups']:,} distinct no_ttl vectors "
          f"({run['cv_rows_in_shared_groups_pct']}% of rows share their vector with another row)", flush=True)

    # ---- 2. random search on the group protocol ----------------------------------------------------------
    print(f"\n[2] HGB random search ({N_SEARCH} configs, group 5-fold, no_ttl)", flush=True)
    sampled = list(ParameterSampler(PARAM_SPACE, n_iter=N_SEARCH, random_state=SEED))
    configs = [SCREEN] + [p for p in sampled if p != SCREEN][:N_SEARCH - 1]
    search_rows = []
    for i, p in enumerate(configs, 1):
        row = cv_run(spec_hgb(f"HGB_cfg{i:02d}", p), no_ttl, X_c, y_c, folds_g, labels)
        row.update({f"param_{k}": v for k, v in p.items()})
        search_rows.append(row)
        print(f"  cfg{i:02d} {p} -> group CV macro-F1 {row['cv_macro_f1_mean']:.4f} +/- {row['cv_macro_f1_std']:.4f}"
              f" | iters {row['hgb_n_iter_mean']:.0f} | fit {row['fit_time_s_mean']:.1f}s", flush=True)
    search = pd.DataFrame(search_rows).sort_values("cv_macro_f1_mean", ascending=False)
    search.to_csv(OUT / "tuning_hgb.csv", index=False)
    best_params = {k: search.iloc[0][f"param_{k}"] for k in PARAM_SPACE}
    best_params = {k: (int(v) if k in ("max_leaf_nodes", "min_samples_leaf") else float(v))
                   for k, v in best_params.items()}
    run["best_params"] = best_params
    print(f"Best: {best_params}", flush=True)
    best_spec = spec_hgb("HGB_tuned", best_params)

    # ---- 3. comparison under both protocols ----------------------------------------------------------------
    print("\n[3] Comparison: stratified vs group 5-fold", flush=True)
    comp = []
    for proto, folds in (("stratified", folds_s), ("group", folds_g)):
        for spec, feats in ((SPEC_DT, no_ttl), (SPEC_RF, no_ttl), (spec_hgb("HGB_screen", SCREEN), no_ttl),
                            (best_spec, no_ttl), (best_spec, all_feats)):
            row = cv_run(spec, feats, X_c, y_c, folds, labels)
            row["protocol"] = proto
            comp.append(row)
            print(f"  {proto:<10} {row['model']:<22} {row['features']:<12} macro-F1 {row['cv_macro_f1_mean']:.4f} "
                  f"+/- {row['cv_macro_f1_std']:.4f} | train {row['train_macro_f1_mean']:.4f}", flush=True)
    comp = pd.DataFrame(comp)
    comp.insert(0, "protocol", comp.pop("protocol"))
    comp.to_csv(OUT / "cv_comparison.csv", index=False)

    # ---- 4. decision weights from full-train OOF probabilities ---------------------------------------------
    print("\n[4] Out-of-fold probabilities of the tuned HGB on the full train set (group 5-fold)", flush=True)
    groups_full = row_hash(X[no_ttl]).values
    folds_full = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups_full))
    P = None
    max_fit = 0.0
    for k, (tr, va) in enumerate(folds_full, 1):
        pipe, fit_t = fit_model(best_spec, no_ttl, X.iloc[tr], y.iloc[tr])
        max_fit = max(max_fit, fit_t)
        if P is None:
            classes = list(pipe.classes_)
            P = np.zeros((len(y), len(classes)))
        P[va] = pipe.predict_proba(X.iloc[va][no_ttl])
        print(f"  fold {k}: fit {fit_t:.1f}s", flush=True)
    K = len(classes)
    yi = pd.Categorical(y, categories=classes).codes.astype(int)
    cross = []
    for k, (_, va) in enumerate(folds_full, 1):
        mask = np.ones(len(y), bool)
        mask[va] = False
        w_k, _ = fit_decision_weights(P[mask], yi[mask])
        cross.append({"fold": k, "raw": macro_f1_int(yi[va], P[va].argmax(1), K),
                      "adjusted": macro_f1_int(yi[va], (P[va] * w_k).argmax(1), K)})
    cross = pd.DataFrame(cross)
    w_final, oof_adj = fit_decision_weights(P, yi)
    gain = float(cross["adjusted"].mean() - cross["raw"].mean())
    dw = {"classes": classes, "weights": [round(float(v), 4) for v in w_final],
          "oof_macro_f1_raw": macro_f1_int(yi, P.argmax(1), K), "oof_macro_f1_adjusted_in_sample": oof_adj,
          "crossfit_per_fold": cross.to_dict(orient="records"),
          "crossfit_raw_mean": float(cross["raw"].mean()), "crossfit_adjusted_mean": float(cross["adjusted"].mean()),
          "crossfit_gain": gain, "use_weights": gain > 0}
    (OUT / "decision_weights.json").write_text(json.dumps(dw, indent=2), encoding="utf-8")
    print(f"  OOF macro-F1 raw {dw['oof_macro_f1_raw']:.4f}; cross-fitted raw {dw['crossfit_raw_mean']:.4f} -> "
          f"adjusted {dw['crossfit_adjusted_mean']:.4f} (gain {gain:+.4f}); use weights: {dw['use_weights']}", flush=True)

    # ---- 5. final models on the full train set, ONE evaluation on the official test set --------------------
    print("\n[5] Final models on the full train set; official test set opened now (once)", flush=True)
    X_te, y_te = load_test()
    run["test_rows"] = int(len(y_te))
    main_name = "HGB_tuned_no_ttl+weights" if dw["use_weights"] else "HGB_tuned_no_ttl"
    preds, fit_times = {}, {}
    hgb, fit_times["HGB_tuned_no_ttl"] = fit_model(best_spec, no_ttl, X, y)
    P_te = hgb.predict_proba(X_te[no_ttl])
    assert list(hgb.classes_) == classes
    preds["HGB_tuned_no_ttl"] = np.asarray(classes)[P_te.argmax(1)]
    preds["HGB_tuned_no_ttl+weights"] = np.asarray(classes)[(P_te * w_final).argmax(1)]
    fit_times["HGB_tuned_no_ttl+weights"] = fit_times["HGB_tuned_no_ttl"]
    for name, spec, feats in (("HGB_tuned_all_features", best_spec, all_feats), ("RF_balanced_subsample_no_ttl", SPEC_RF, no_ttl),
                              ("DT_none_no_ttl", SPEC_DT, no_ttl)):
        model, fit_times[name] = fit_model(spec, feats, X, y)
        preds[name] = model.predict(X_te[feats])
        print(f"  fitted {name} in {fit_times[name]:.1f}s", flush=True)
    max_fit = max(max_fit, *fit_times.values())
    run["max_fit_time_s"] = round(max_fit, 1)

    yt = pd.Categorical(y_te, categories=classes).codes.astype(int)
    pi = {n: pd.Categorical(p, categories=classes).codes.astype(int) for n, p in preds.items()}
    rng = np.random.default_rng(SEED)
    boot = {n: [] for n in pi}
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(yt), len(yt))
        for n, p in pi.items():
            boot[n].append(macro_f1_int(yt[idx], p[idx], K))
    boot = {n: np.asarray(v) for n, v in boot.items()}
    rows = []
    for n, p in preds.items():
        per_class = f1_score(y_te, p, average=None, labels=labels)
        diff = boot[main_name] - boot[n]
        rows.append({"model": n, "is_main": n == main_name, "fit_time_s": fit_times[n],
                     "test_macro_f1": f1_score(y_te, p, average="macro", labels=labels),
                     "test_macro_f1_ci_low": np.percentile(boot[n], 2.5),
                     "test_macro_f1_ci_high": np.percentile(boot[n], 97.5),
                     "main_minus_model": float(np.mean(diff)) if n != main_name else 0.0,
                     "main_minus_model_ci_low": np.percentile(diff, 2.5) if n != main_name else 0.0,
                     "main_minus_model_ci_high": np.percentile(diff, 97.5) if n != main_name else 0.0,
                     "test_accuracy": accuracy_score(y_te, p), "test_balanced_accuracy": balanced_accuracy_score(y_te, p),
                     **{f"f1_{c}": v for c, v in zip(labels, per_class)}})
        print(f"  TEST {n:<28} macro-F1 {rows[-1]['test_macro_f1']:.4f} "
              f"[{rows[-1]['test_macro_f1_ci_low']:.4f}, {rows[-1]['test_macro_f1_ci_high']:.4f}] | "
              f"acc {rows[-1]['test_accuracy']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "test_results.csv", index=False)
    p, r, f, s = precision_recall_fscore_support(y_te, preds[main_name], labels=labels, zero_division=0)
    pd.DataFrame({"class": labels, "precision": p, "recall": r, "f1": f, "support": s}).to_csv(
        OUT / "test_per_class_main.csv", index=False)
    save_confusion(y_te, preds[main_name], labels,
                   f"{main_name}: confusion matrix on the official test set\n"
                   f"{len(y_te):,} rows, macro-F1 {rows[[x['model'] for x in rows].index(main_name)]['test_macro_f1']:.4f}",
                   "test_main")
    run["main_model"] = main_name
    run["total_runtime_s"] = round(time.perf_counter() - t_start, 1)
    (OUT / "run_info.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    write_summary()
    print(f"Total runtime: {run['total_runtime_s']} s")


# ---------------------------------------------------------------- summary (reads result files only)
def f4(x):
    return f"{x:.4f}"


def write_summary():
    run = json.loads((OUT / "run_info.json").read_text(encoding="utf-8"))
    dw = json.loads((OUT / "decision_weights.json").read_text(encoding="utf-8"))
    search = pd.read_csv(OUT / "tuning_hgb.csv")
    comp = pd.read_csv(OUT / "cv_comparison.csv")
    test = pd.read_csv(OUT / "test_results.csv")
    pc = pd.read_csv(OUT / "test_per_class_main.csv")
    cm = pd.read_csv(OUT / "confusion_test_main_rownorm_pct.csv", index_col=0)
    bp = run["best_params"]
    main = test[test["is_main"]].iloc[0]
    rf = test[test["model"] == "RF_balanced_subsample_no_ttl"].iloc[0]
    names = {"DT_none": "DT none (GĐ1)", "RF_balanced_subsample": "RF balanced (GĐ1)",
             "HGB_screen": "HGB sàng lọc (α=0.5, mặc định)", "HGB_tuned": "HGB tinh chỉnh"}

    L = ["# Checkpoint 2 – Giai đoạn 2: HistGradientBoosting tinh chỉnh trên UNSW-NB15 (`attack_cat`, 10 lớp)", ""]
    L.append(f"**Thiết lập.** Bối cảnh chính no_ttl, seed {run['seed']}. Tinh chỉnh và so sánh trên mẫu "
             f"{run['cv_rows']:,} dòng train với 2 cách chia 5 fold: *phân tầng* (giống GĐ1) và *theo nhóm* "
             f"(các dòng có vector đặc trưng giống hệt luôn nằm cùng một fold; {run['cv_groups']:,} nhóm, "
             f"{run['cv_rows_in_shared_groups_pct']}% số dòng thuộc nhóm có từ 2 dòng). Mô hình cuối được huấn luyện "
             f"trên toàn bộ {run['train_rows']:,} dòng train. **Tập test chính thức chỉ được mở một lần ở bước "
             f"cuối, sau khi mọi lựa chọn đã cố định.** Lần fit lâu nhất: {run['max_fit_time_s']} s.")

    L += ["", "## 1. So sánh trên CV (Macro-F1, mẫu 60k)", "",
          "| Mô hình | Đặc trưng | CV phân tầng | CV theo nhóm | Train F1 (nhóm) | Gap (nhóm) |", "|---|---|---|---|---|---|"]
    for (m, feat), g in comp.groupby(["model", "features"], sort=False):
        s = g[g.protocol == "stratified"].iloc[0]
        gr = g[g.protocol == "group"].iloc[0]
        L.append(f"| {names.get(m, m)} | {feat} | {f4(s['cv_macro_f1_mean'])} ± {f4(s['cv_macro_f1_std'])} | "
                 f"{f4(gr['cv_macro_f1_mean'])} ± {f4(gr['cv_macro_f1_std'])} | {f4(gr['train_macro_f1_mean'])} | "
                 f"{f4(gr['overfit_gap'])} |")

    best_alpha = search.groupby("param_alpha")["cv_macro_f1_mean"].max()
    top = search.iloc[0]
    L += ["", f"## 2. Tinh chỉnh HGB ({run['n_search']} cấu hình, chọn theo CV theo nhóm)", ""]
    L.append(f"Cấu hình tốt nhất: α={bp['alpha']}, learning_rate={bp['learning_rate']}, "
             f"max_leaf_nodes={bp['max_leaf_nodes']}, min_samples_leaf={bp['min_samples_leaf']}, "
             f"l2_regularization={bp['l2_regularization']}. CV theo nhóm đạt {f4(top['cv_macro_f1_mean'])} ± "
             f"{f4(top['cv_macro_f1_std'])}, trung bình {top['hgb_n_iter_mean']:.0f} vòng boosting. "
             f"Điểm tốt nhất theo α (số mũ trọng số lớp): "
             + ", ".join(f"α={a:g}: {f4(v)}" for a, v in best_alpha.items()) + ".")

    L += ["", "## 3. Trọng số quyết định từng lớp (xác suất OOF trên toàn bộ train, CV theo nhóm)", ""]
    verdict = "nên **được dùng** cho mô hình chính" if dw["use_weights"] else "nên **không được dùng**"
    L.append(f"Macro-F1 OOF khi chọn lớp có xác suất cao nhất: {f4(dw['oof_macro_f1_raw'])}. Ước lượng trung thực "
             f"(học trọng số trên 4 fold, chấm trên fold còn lại): {f4(dw['crossfit_raw_mean'])} → "
             f"{f4(dw['crossfit_adjusted_mean'])} ({dw['crossfit_gain']:+.4f}), {verdict}. Trọng số: "
             + ", ".join(f"{c} {w:g}" for c, w in zip(dw["classes"], dw["weights"]) if abs(w - 1) > 1e-9) + ".")

    L += ["", f"## 4. Kết quả trên tập test chính thức ({run['test_rows']:,} dòng)", "",
          "| Mô hình | Macro-F1 [KTC 95%] | Accuracy | Bal. Acc | Mô hình chính hơn bao nhiêu [KTC 95%] |",
          "|---|---|---|---|---|"]
    for _, r in test.iterrows():
        d = "—" if r["is_main"] else (f"{r['main_minus_model']:+.4f} [{r['main_minus_model_ci_low']:+.4f}, "
                                      f"{r['main_minus_model_ci_high']:+.4f}]")
        nm = f"**{r['model']}** (chính)" if r["is_main"] else r["model"]
        L.append(f"| {nm} | {f4(r['test_macro_f1'])} [{f4(r['test_macro_f1_ci_low'])}, "
                 f"{f4(r['test_macro_f1_ci_high'])}] | {f4(r['test_accuracy'])} | {f4(r['test_balanced_accuracy'])} | {d} |")
    classes = [c[3:] for c in test.columns if c.startswith("f1_")]
    L += ["", "F1 từng lớp trên test:", "", "| | " + " | ".join(classes) + " |", "|---" * (len(classes) + 1) + "|",
          "| Mô hình chính | " + " | ".join(f"{main['f1_' + c]:.2f}" for c in classes) + " |",
          "| RF GĐ1 | " + " | ".join(f"{rf['f1_' + c]:.2f}" for c in classes) + " |"]

    d, lo, hi = rf["main_minus_model"], rf["main_minus_model_ci_low"], rf["main_minus_model_ci_high"]
    sig = ("cao hơn có ý nghĩa thống kê" if lo > 0 else "thấp hơn có ý nghĩa thống kê" if hi < 0
           else "chưa khác biệt có ý nghĩa thống kê")
    hgb_cv = comp[(comp.model == "HGB_tuned") & (comp.features == "no_ttl") & (comp.protocol == "group")].iloc[0]
    worst = pc.sort_values("f1").head(3)
    worst_txt = "; ".join(
        f"{r['class']} {r['f1']:.2f} (nhầm sang " + ", ".join(
            f"{k} {v:.0f}%" for k, v in cm.loc[r["class"]].drop(r["class"]).sort_values(ascending=False).head(2).items())
        + ")" for _, r in worst.iterrows())
    L += ["", "## 5. Kết luận", ""]
    L.append(f"* Trên test, mô hình chính `{main['model']}` đạt Macro-F1 {f4(main['test_macro_f1'])}, so với RF GĐ1 "
             f"{f4(rf['test_macro_f1'])}: chênh {d:+.4f} [{lo:+.4f}, {hi:+.4f}], tức là {sig}.")
    cnt = pd.read_csv(OUT / "confusion_test_main_counts.csv", index_col=0)
    pcx = pc.set_index("class")
    fz = test["f1_Fuzzers"]
    L.append(f"* Điểm giảm từ CV theo nhóm ({f4(hgb_cv['cv_macro_f1_mean'])}) xuống test "
             f"({f4(main['test_macro_f1'])}) chủ yếu do lệch phân phối của lớp Normal. Ở test, "
             f"{int(cnt.loc['Normal', 'Fuzzers']):,} dòng Normal ({cm.loc['Normal', 'Fuzzers']:.1f}%) bị đoán là Fuzzers "
             f"và {int(cnt.loc['Normal', 'Analysis']):,} dòng ({cm.loc['Normal', 'Analysis']:.1f}%) bị đoán là Analysis. "
             f"Vì vậy precision của Fuzzers chỉ còn {pcx.loc['Fuzzers', 'precision']:.2f}, của Analysis "
             f"{pcx.loc['Analysis', 'precision']:.3f}. F1 của Fuzzers là {hgb_cv['f1_oof_Fuzzers']:.2f} trên CV nhưng chỉ "
             f"{fz.min():.2f}–{fz.max():.2f} trên test ở cả 5 mô hình, nên đây là đặc điểm của dữ liệu, "
             f"không phải lỗi riêng của HGB.")
    L.append(f"* Ba lớp yếu nhất trên test: {worst_txt}.")
    (OUT / "SUMMARY_phase2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Saved {OUT / 'SUMMARY_phase2.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-only", action="store_true", help="rebuild SUMMARY_phase2.md from result files")
    if parser.parse_args().summary_only:
        write_summary()
    else:
        main()
