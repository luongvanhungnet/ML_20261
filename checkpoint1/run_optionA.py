"""Option A experiment runner (CIC-IDS2017, 11 fine-grained classes, BENIGN kept).

One command reproduces everything from the raw CSV files:

    python checkpoint1/run_optionA.py              # rebuild data + run all models
    python checkpoint1/run_optionA.py --reuse-data # skip data preparation

Only the validation set and 5-fold stratified CV on the training set are used.
The test set is never loaded here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score, silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, export_text

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data_optionA import PREP_LOG_PATH, SEED, load_splits, prepare_data  # noqa: E402

np.random.seed(SEED)
RESULTS_PATH = HERE / "results_optionA.csv"
SUMMARY_PATH = HERE / "SUMMARY_optionA.md"
FIG_DIR = HERE / "figures"
REPORT_DIR = HERE / "reports"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def scaled(estimator):
    # Scaler inside the pipeline -> fitted on the training data (or training folds) only.
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def build_models():
    # name -> (estimator, n_jobs for cross_validate; 1 when the model already uses all cores)
    return {
        "Logistic Regression": (scaled(LogisticRegression(max_iter=2000, class_weight="balanced",
                                                          random_state=SEED)), 5),
        "KNN (k=5)": (scaled(KNeighborsClassifier(n_neighbors=5, n_jobs=-1)), 1),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED), 5),
        "Random Forest": (RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED), 1),
        "Gaussian NB": (scaled(GaussianNB()), 5),
        "Linear SVM": (scaled(LinearSVC(random_state=SEED)), 5),
        "MLP (128,64)": (scaled(MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True,
                                              random_state=SEED)), 5),
    }


def run_supervised(name, model, cv_jobs, X_tr, y_tr, X_val, y_val, role="main", note=""):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = model.predict(X_val)
        predict_time = time.perf_counter() - t0
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        note = (note + "; " if note else "") + "ConvergenceWarning on final fit"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        cv_scores = cross_validate(clone(model), X_tr, y_tr, cv=CV, scoring="f1_macro", n_jobs=cv_jobs)["test_score"]
    row = {
        "model": name, "role": role,
        "macro_f1": f1_score(y_val, pred, average="macro"),
        "accuracy": accuracy_score(y_val, pred),
        "balanced_accuracy": balanced_accuracy_score(y_val, pred),
        "cv_macro_f1_mean": cv_scores.mean(), "cv_macro_f1_std": cv_scores.std(),
        "cv_macro_f1": f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}",
        "fit_time_s": fit_time, "predict_time_s": predict_time,
        "ari": np.nan, "silhouette": np.nan, "notes": note,
    }
    print(f"{name:<45} val macro-F1 {row['macro_f1']:.4f} | CV {row['cv_macro_f1']} | "
          f"fit {fit_time:7.1f}s | predict {predict_time:6.2f}s {('| ' + note) if note else ''}", flush=True)
    return row, pred


def run_kmeans(n_clusters, X_tr, X_val, y_val):
    km = Pipeline([("scaler", StandardScaler()),
                   ("kmeans", KMeans(n_clusters=n_clusters, n_init=10, random_state=SEED))])
    t0 = time.perf_counter()
    km.fit(X_tr)                                   # labels are NOT used
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    clusters = km.predict(X_val)
    predict_time = time.perf_counter() - t0
    X_val_scaled = km.named_steps["scaler"].transform(X_val)
    sil = silhouette_score(X_val_scaled, clusters, sample_size=min(10_000, len(X_val)), random_state=SEED)
    row = {"model": f"K-means (k={n_clusters})", "role": "clustering",
           "macro_f1": np.nan, "accuracy": np.nan, "balanced_accuracy": np.nan,
           "cv_macro_f1_mean": np.nan, "cv_macro_f1_std": np.nan, "cv_macro_f1": "",
           "fit_time_s": fit_time, "predict_time_s": predict_time,
           "ari": adjusted_rand_score(y_val, clusters), "silhouette": sil,
           "notes": "unsupervised; ARI vs. true labels and silhouette (10k-row sample) on validation"}
    print(f"{row['model']:<45} ARI {row['ari']:.4f} | silhouette {sil:.4f} | fit {fit_time:.1f}s", flush=True)
    return row


def save_report_and_confusion(name, y_val, pred, labels):
    y_val, pred = np.asarray(labels)[y_val], np.asarray(labels)[pred]     # codes -> class names
    slug = name.split(" (")[0].lower().replace(" ", "_")
    report = classification_report(y_val, pred, labels=labels, digits=4, zero_division=0)
    (REPORT_DIR / f"classification_report_{slug}.txt").write_text(
        f"{name} - validation set ({len(y_val):,} rows)\n\n{report}", encoding="utf-8")
    report_df = pd.DataFrame(classification_report(y_val, pred, labels=labels, output_dict=True, zero_division=0)).T
    report_df.to_csv(REPORT_DIR / f"classification_report_{slug}.csv")

    cm = confusion_matrix(y_val, pred, labels=labels)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    annot = np.array([[f"{cm[i, j]}\n{cm_pct[i, j]:.0f}%" if cm[i, j] else "" for j in range(len(labels))]
                      for i in range(len(labels))])
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(cm_pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100, square=True, linewidths=1,
                linecolor="white", xticklabels=labels, yticklabels=labels, annot_kws={"size": 8},
                cbar_kws={"label": "% of true class", "shrink": 0.7}, ax=ax)
    ax.set_title(f"{name}: confusion matrix on the validation set "
                 f"(macro-F1 {f1_score(y_val, pred, average='macro'):.4f})", loc="left", fontweight="bold")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    plt.tight_layout()
    fig.savefig(FIG_DIR / f"confusion_{slug}.png", dpi=130)
    plt.close(fig)

    pairs = [{"model": name, "true": labels[i], "predicted": labels[j], "count": int(cm[i, j]),
              "pct_of_true": cm_pct[i, j]}
             for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j] > 0]
    return report_df, pd.DataFrame(pairs).sort_values("count", ascending=False)


def main(reuse_data: bool):
    FIG_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    if not reuse_data:
        prepare_data()
    X_tr, y_tr, X_val, y_val = load_splits()           # test set intentionally not loaded
    labels = sorted(y_tr.unique())
    # Integer-encode the classes (index into `labels`). Needed because MLPClassifier with
    # early_stopping=True fails on string labels in scikit-learn 1.8; metrics are unchanged.
    code = {name: i for i, name in enumerate(labels)}
    y_tr, y_val = y_tr.map(code).to_numpy(), y_val.map(code).to_numpy()
    print(f"\nTrain {X_tr.shape}, validation {X_val.shape}, {len(labels)} classes\n", flush=True)

    rows, preds, fitted = [], {}, {}
    for name, (model, cv_jobs) in build_models().items():
        row, pred = run_supervised(name, model, cv_jobs, X_tr, y_tr, X_val, y_val)
        rows.append(row)
        preds[name], fitted[name] = pred, model
    rows.append(run_kmeans(len(labels), X_tr, X_val, y_val))

    # ---- shortcut checks -----------------------------------------------------
    dt2 = DecisionTreeClassifier(max_depth=2, random_state=SEED)
    row, _ = run_supervised("Decision Tree (max_depth=2)", dt2, 5, X_tr, y_tr, X_val, y_val, role="shortcut check")
    rows.append(row)
    (REPORT_DIR / "decision_tree_depth2_rules.txt").write_text(
        export_text(dt2, feature_names=list(X_tr.columns), class_names=labels), encoding="utf-8")

    rf = fitted["Random Forest"]
    t0 = time.perf_counter()
    perm = permutation_importance(rf, X_val, y_val, scoring="f1_macro", n_repeats=5, random_state=SEED, n_jobs=1)
    print(f"Permutation importance computed in {time.perf_counter() - t0:.1f}s", flush=True)
    perm_df = (pd.DataFrame({"feature": X_val.columns, "importance_mean": perm.importances_mean,
                             "importance_std": perm.importances_std})
               .sort_values("importance_mean", ascending=False).reset_index(drop=True))
    perm_df.index += 1
    perm_df.to_csv(HERE / "rf_permutation_importance.csv", index_label="rank")

    top = perm_df["feature"].tolist()
    for k in (1, 2):
        feats = top[:k]
        row, _ = run_supervised(f"Random Forest (top-{k} permutation feature{'s' if k > 1 else ''})",
                                RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED), 1,
                                X_tr[feats], y_tr, X_val[feats], y_val, role="shortcut check",
                                note="features: " + ", ".join(feats))
        rows.append(row)

    fig, ax = plt.subplots(figsize=(9, 5))
    top10 = perm_df.head(10)[::-1]
    ax.barh(top10["feature"], top10["importance_mean"], xerr=top10["importance_std"], color="#2a78d6")
    ax.set_xlabel("Drop in validation macro-F1 when the feature is shuffled")
    ax.set_title("Random Forest: top-10 permutation importance (validation)", loc="left", fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "rf_permutation_importance_top10.png", dpi=130)
    plt.close(fig)

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_PATH, index=False, float_format="%.4f")

    # ---- reports + confusion matrices for RF and the best model -------------------
    main_rows = results[results["role"] == "main"].sort_values("macro_f1", ascending=False)
    best = main_rows.iloc[0]["model"]
    to_report = ["Random Forest"] + ([best] if best != "Random Forest" else
                                     [main_rows[main_rows["model"] != "Random Forest"].iloc[0]["model"]])
    reports, pairs = {}, []
    for name in to_report:
        reports[name], p = save_report_and_confusion(name, y_val, preds[name], labels)
        pairs.append(p.head(5))
    pd.concat(pairs).to_csv(HERE / "top_confused_pairs.csv", index=False, float_format="%.2f")
    write_summary(results, reports, pd.concat(pairs), perm_df, best, to_report)
    print(f"\nWrote {RESULTS_PATH.name}, {SUMMARY_PATH.name}, figures/ and reports/")


def fmt(x, nd=4):
    return "–" if pd.isna(x) else f"{x:.{nd}f}"


def write_summary(results, reports, pairs, perm_df, best, reported):
    log = json.loads(PREP_LOG_PATH.read_text(encoding="utf-8"))
    after, sample = log["class_counts_after_cleaning"], log["class_counts_sample"]
    rf_row = results.set_index("model").loc["Random Forest"]
    rf_f1 = rf_row["macro_f1"]
    rf_rep = reports["Random Forest"]
    class_rows = rf_rep.drop(index=["accuracy", "macro avg", "weighted avg"], errors="ignore")
    weak = class_rows[class_rows["f1-score"] < 0.90].sort_values("f1-score")
    dt2 = results.set_index("model").loc["Decision Tree (max_depth=2)"]
    top1 = results[results["model"].str.startswith("Random Forest (top-1")].iloc[0]
    top2 = results[results["model"].str.startswith("Random Forest (top-2")].iloc[0]

    L = ["# Phương án A: CIC-IDS2017 đa lớp chi tiết (checkpoint 1)", ""]
    L += ["**Dữ liệu.**",
          f"* Từ {log['rows_raw']:,} dòng gốc (8 file), mình bỏ lần lượt:",
          f"  * Heartbleed: {log['rows_dropped_heartbleed']:,} dòng.",
          f"  * NaN/Inf: {log['rows_dropped_nan_inf']:,} dòng.",
          f"  * **Bản ghi trùng: {log['rows_dropped_duplicates']:,} dòng.**",
          f"  * Cùng đặc trưng nhưng khác nhãn: {log['rows_dropped_conflicts']:,} dòng.",
          f"* Còn lại {log['rows_after_cleaning']:,} dòng, {log['n_features']} đặc trưng.",
          f"* Đã bỏ `Destination Port`, {len(log['constant_columns_dropped'])} cột hằng số và "
          f"{len(log['duplicate_columns_dropped'])} cột trùng y hệt cột khác.",
          f"* Lấy mẫu tối đa 20,000 dòng/lớp, được {log['rows_sampled']:,} dòng; chia 60/20/20 "
          f"(train {log['split_sizes']['train']:,} / val {log['split_sizes']['val']:,} / "
          f"test {log['split_sizes']['test']:,}, **chưa đụng tập test**).", ""]
    L += ["| Lớp | " + " | ".join(sample) + " |", "|---|" + "---|" * len(sample),
          "| Sau làm sạch | " + " | ".join(f"{after[c]:,}" for c in sample) + " |",
          "| Trong mẫu | " + " | ".join(f"{sample[c]:,}" for c in sample) + " |", ""]

    L += ["**Kết quả** (Macro-F1 / Acc / Bal-Acc trên validation; CV = 5-fold phân tầng trên train):", "",
          "| Mô hình | Macro-F1 | Accuracy | Bal. Acc | CV Macro-F1 | Fit (s) | Predict (s) |",
          "|---|---|---|---|---|---|---|"]
    for _, r in results.iterrows():
        if r["role"] == "clustering":
            L.append(f"| {r['model']} | ARI {fmt(r['ari'])} | Silhouette {fmt(r['silhouette'])} | – | – | "
                     f"{fmt(r['fit_time_s'], 1)} | {fmt(r['predict_time_s'], 2)} |")
        elif r["role"] == "main":
            name = f"**{r['model']}**" if r["model"] == best else r["model"]
            L.append(f"| {name} | {fmt(r['macro_f1'])} | {fmt(r['accuracy'])} | {fmt(r['balanced_accuracy'])} | "
                     f"{r['cv_macro_f1']} | {fmt(r['fit_time_s'], 1)} | {fmt(r['predict_time_s'], 2)} |")
    notes = results[(results["role"] == "main") & results["notes"].astype(str).str.len().gt(0)]
    if len(notes):
        L.append("")
        L.append("Ghi chú: " + "; ".join(
            f"{r['model']} chưa hội tụ hoàn toàn (ConvergenceWarning, max_iter mặc định)"
            if "ConvergenceWarning" in str(r["notes"]) else f"{r['model']}: {r['notes']}"
            for _, r in notes.iterrows()) + ".")
    L.append("")

    top10 = ", ".join(f"`{f}` ({v:.3f})" for f, v in zip(perm_df["feature"].head(10), perm_df["importance_mean"].head(10)))
    L += ["**Kiểm tra đường tắt.**",
          f"* Decision Tree depth=2: Macro-F1 {fmt(dt2['macro_f1'])} (CV {dt2['cv_macro_f1']}).",
          f"* Top-10 permutation importance của RF (độ giảm Macro-F1 trên validation): {top10}.",
          f"* RF chỉ dùng top-1 đặc trưng: Macro-F1 {fmt(top1['macro_f1'])}.",
          f"* RF chỉ dùng top-2 đặc trưng: Macro-F1 {fmt(top2['macro_f1'])}.",
          f"* Kết luận: " + ("**1–2 đặc trưng giải thích gần hết hiệu năng**, cần cảnh giác đường tắt." if
                             top2["macro_f1"] >= 0.95 * rf_f1 else
                             "không có 1–2 đặc trưng nào giải thích gần hết; hiệu năng cần nhiều đặc trưng kết hợp."),
          ""]

    L.append("**Cặp lớp hay bị nhầm nhất** (validation, số dòng và % của lớp thật):")
    L.append("")
    for name in reported:
        sub = pairs[pairs["model"] == name].head(5)
        L.append(f"* {name}: " + "; ".join(f"{r['true']} → {r['predicted']} {r['count']} ({r['pct_of_true']:.1f}%)"
                                         for _, r in sub.iterrows()) + ".")
    L.append("")

    L.append(f"**Kết luận** (theo RF Macro-F1 trên validation = {fmt(rf_f1)}; CV {rf_row['cv_macro_f1']}):")
    L.append("")
    if rf_f1 <= 0.95:
        L.append("* **Phương án A ĐẠT** (RF Macro-F1 ≤ 0.95): bài toán đủ khó để áp dụng tính toán tiến hóa.")
    elif rf_f1 > 0.97:
        L.append("* RF Macro-F1 > 0.97, bài toán vẫn quá dễ. **Đề xuất chuyển sang UNSW-NB15** "
                 "(dùng bộ train/test chính thức).")
    else:
        L.append("* RF Macro-F1 nằm giữa 0.95 và 0.97: chưa đạt ngưỡng khó, nhưng cũng chưa quá dễ.")
    if len(weak):
        L.append("* Các lớp còn yếu (F1 < 0.90 với RF): "
                 + ", ".join(f"{c} (F1 {r['f1-score']:.3f}, support {int(r['support'])})" for c, r in weak.iterrows())
                 + ".")
        strong = class_rows[class_rows["f1-score"] >= 0.97]
        smallest = class_rows["support"].idxmin()
        L.append(f"* Lưu ý: {len(strong)}/{len(class_rows)} lớp có F1 ≥ 0.97, nên độ khó dồn gần hết vào "
                 f"{len(weak)} lớp yếu ở trên. Lớp {smallest} chỉ có {int(class_rows.loc[smallest, 'support'])} "
                 f"mẫu validation (1 mẫu ≈ {100 / class_rows.loc[smallest, 'support']:.1f}% recall), nên Macro-F1 "
                 f"dao động mạnh: validation {fmt(rf_f1)} so với CV {rf_row['cv_macro_f1']}.")
    L += ["", "_Nguồn số liệu: `results_optionA.csv`, `prep_log_optionA.json`, `rf_permutation_importance.csv`, "
          "`top_confused_pairs.csv`. File này được `run_optionA.py` tự sinh._"]
    SUMMARY_PATH.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reuse-data", action="store_true", help="skip data preparation")
    main(parser.parse_args().reuse_data)
