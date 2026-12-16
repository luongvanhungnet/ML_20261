"""Checkpoint 2 - phase 4, final step: ONE evaluation of the CMA-ES-tuned Random Forest on the official test set.

Everything is fixed before the test set is read:
  * hyperparameters of RF + CMA-ES and RF + random search come from phase4/run_info.json (chosen on train data);
  * the main model is RF + CMA-ES (best on the fresh validation sample, phase4/validation_results.csv);
  * comparison models: the phase-1 RF (balanced_subsample) and the phase-2 tuned HGB (no decision weights).
All four are trained on the full official train set (175,341 rows, 39 no_ttl features, 300 trees for the RFs) and
scored once on the official test set (82,332 rows). Uncertainty: 1,000 bootstrap resamples of the test rows,
paired across models (the same resample for every model). The script refuses to run twice unless --force is given.

Usage (from the repo root):
    python checkpoint2/phase4/rf_cmaes_test.py                 # the single test evaluation (a few minutes on CPU)
    python checkpoint2/phase4/rf_cmaes_test.py --summary-only  # rebuild SUMMARY_test.md from the result files
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # checkpoint2/ (shared modules)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support

from data_unsw import HERE, SEED, TTL_COLS, load_test, load_train
from hgb_phase2_unsw import fit_model, macro_f1_int, spec_hgb
from rf_baseline_unsw import Tee
from rf_cmaes_phase4 import FINAL_TREES, fit_rf

warnings.filterwarnings("ignore")
P4 = HERE / "phase4"
OUT = P4 / "test"
PHASE2 = HERE / "phase2"
N_BOOT = 1000
MAIN = "RF_cma_es"
MODELS = ["RF_phase1", "RF_random_search", "RF_cma_es", "HGB_phase2"]
PHASE2_NAMES = {"RF_phase1": "RF_balanced_subsample_no_ttl", "HGB_phase2": "HGB_tuned_no_ttl"}
NAMES = {"RF_phase1": "RF cơ sở (balanced_subsample)", "RF_random_search": "RF + Random Search",
         "RF_cma_es": "RF + CMA-ES", "HGB_phase2": "HGB tinh chỉnh"}


def save_confusion(y_true, y_pred, labels, title, slug):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    pd.DataFrame(cm, index=labels, columns=labels).rename_axis("true \\ predicted").to_csv(
        OUT / f"confusion_test_{slug}_counts.csv")
    pd.DataFrame(cm_pct, index=labels, columns=labels).rename_axis("true \\ predicted").to_csv(
        OUT / f"confusion_test_{slug}_rownorm_pct.csv", float_format="%.4f")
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
    fig.savefig(OUT / f"confusion_test_{slug}.png", dpi=130)
    plt.close(fig)


def main(force: bool):
    OUT.mkdir(exist_ok=True)
    if (OUT / "test_results.csv").exists() and not force:
        sys.exit("Test results already exist - the test set is evaluated once. "
                 "Use --summary-only to rebuild the summary, or --force to redo the evaluation.")
    sys.stdout = Tee(OUT / "run_log.txt")
    t_start = time.perf_counter()
    info4 = json.loads((P4 / "run_info.json").read_text(encoding="utf-8"))
    X, y = load_train()
    feats = [c for c in X.columns if c not in TTL_COLS]
    labels = y.value_counts().index.tolist()
    rf_params = {"RF_phase1": None, "RF_random_search": info4["best_params"]["random_search"],
                 "RF_cma_es": info4["best_params"]["cma_es"]}
    print(f"Train {len(y):,} rows, {len(feats)} no_ttl features; main model: {MAIN}", flush=True)
    for n, p in rf_params.items():
        print(f"  {n:<17} {p if p is not None else 'class_weight=balanced_subsample, sklearn defaults'}", flush=True)

    # ---- 1. fit on the full train set (all choices are fixed at this point) ----------------------------------
    print("\n[1] Fitting the final models on the full train set", flush=True)
    models, fit_times = {}, {}
    for n, p in rf_params.items():
        models[n], fit_times[n] = fit_rf(p, FINAL_TREES, X, y, feats)
        print(f"  fitted {n:<17} in {fit_times[n]:.1f}s", flush=True)
    models["HGB_phase2"], fit_times["HGB_phase2"] = fit_model(
        spec_hgb("HGB_phase2", info4["hgb_phase2_params"]), feats, X, y)
    print(f"  fitted {'HGB_phase2':<17} in {fit_times['HGB_phase2']:.1f}s", flush=True)

    # ---- 2. the official test set, read once --------------------------------------------------------------------
    print("\n[2] Official test set opened now (once)", flush=True)
    X_te, y_te = load_test()
    preds = {n: np.asarray(models[n].predict(X_te[feats])).astype(str) for n in MODELS}
    k = len(labels)
    yt = pd.Categorical(y_te, categories=labels).codes.astype(int)
    pi = {n: pd.Categorical(p, categories=labels).codes.astype(int) for n, p in preds.items()}
    assert yt.min() >= 0 and all(p.min() >= 0 for p in pi.values())
    rng = np.random.default_rng(SEED)
    boot = {n: np.empty(N_BOOT) for n in MODELS}
    for b in range(N_BOOT):
        idx = rng.integers(0, len(yt), len(yt))
        for n in MODELS:
            boot[n][b] = macro_f1_int(yt[idx], pi[n][idx], k)

    val = pd.read_csv(P4 / "validation_results.csv").set_index("model")
    is_normal = (y_te == "Normal").to_numpy()
    rows, per_class = [], []
    for n in MODELS:
        p = preds[n]
        pr, rc, f1, sup = precision_recall_fscore_support(y_te, p, labels=labels, zero_division=0)
        row ={"model": n, "is_main": n == MAIN, "fit_time_s": fit_times[n],
               "test_macro_f1": float(f1.mean()),
               "test_macro_f1_ci_low": np.percentile(boot[n], 2.5),
               "test_macro_f1_ci_high": np.percentile(boot[n], 97.5),
               "test_macro_precision": float(pr.mean()), "test_macro_recall": float(rc.mean()),
               "test_accuracy": accuracy_score(y_te, p), "test_balanced_accuracy": balanced_accuracy_score(y_te, p),
               "validation_macro_f1": val.loc[n, "cv_macro_f1_mean"],
               "normal_to_fuzzers_pct": float((p[is_normal] == "Fuzzers").mean() * 100),
               "main_minus_model": 0.0, "main_minus_model_ci_low": 0.0, "main_minus_model_ci_high": 0.0}
        row["validation_minus_test"] = row["validation_macro_f1"] - row["test_macro_f1"]
        rows.append(row)
        per_class += [{"model": n, "class": c, "precision": a, "recall": b_, "f1": f, "support": int(s)}
                      for c, a, b_, f, s in zip(labels, pr, rc, f1, sup)]
    main_f1 = rows[MODELS.index(MAIN)]["test_macro_f1"]
    for row in rows:
        if row["model"] != MAIN:
            diff = boot[MAIN] - boot[row["model"]]
            row.update(main_minus_model=main_f1 - row["test_macro_f1"],
                       main_minus_model_ci_low=np.percentile(diff, 2.5),
                       main_minus_model_ci_high=np.percentile(diff, 97.5))
        print(f"  TEST {row['model']:<17} macro-F1 {row['test_macro_f1']:.4f} "
              f"[{row['test_macro_f1_ci_low']:.4f}, {row['test_macro_f1_ci_high']:.4f}] | "
              f"acc {row['test_accuracy']:.4f} | validation {row['validation_macro_f1']:.4f} | "
              f"Normal->Fuzzers {row['normal_to_fuzzers_pct']:.1f}%", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "test_results.csv", index=False)
    pd.DataFrame(per_class).to_csv(OUT / "test_per_class.csv", index=False)
    for n in MODELS:
        if n != MAIN:
            r = res.set_index("model").loc[n]
            print(f"  {MAIN} - {n:<17} {r['main_minus_model']:+.4f} "
                  f"[{r['main_minus_model_ci_low']:+.4f}, {r['main_minus_model_ci_high']:+.4f}]", flush=True)

    for n in ("RF_phase1", "RF_cma_es"):
        r = res.set_index("model").loc[n]
        save_confusion(y_te, preds[n], labels,
                       f"{n}: confusion matrix on the official test set\n"
                       f"{len(y_te):,} rows, macro-F1 {r['test_macro_f1']:.4f}", n)

    # ---- 3. reproduction check against the earlier single test evaluation (phase 2) --------------------------
    p2 = pd.read_csv(PHASE2 / "test_results.csv").set_index("model")
    repro = {n: {"phase2_model": m, "phase2_test_macro_f1": float(p2.loc[m, "test_macro_f1"]),
                 "this_run_test_macro_f1": float(res.set_index("model").loc[n, "test_macro_f1"])}
             for n, m in PHASE2_NAMES.items()}
    for n, d in repro.items():
        d["difference"] = d["this_run_test_macro_f1"] - d["phase2_test_macro_f1"]
        print(f"  reproduction {n}: {d['this_run_test_macro_f1']:.6f} vs phase 2 {d['phase2_test_macro_f1']:.6f} "
              f"(diff {d['difference']:+.6f})", flush=True)

    run = {"seed": SEED, "n_boot": N_BOOT, "train_rows": int(len(y)), "test_rows": int(len(y_te)),
           "features": len(feats), "rf_trees": FINAL_TREES, "main_model": MAIN,
           "rf_params": rf_params, "hgb_params": info4["hgb_phase2_params"],
           "test_class_counts": {c: int(v) for c, v in y_te.value_counts().items()},
           "reproduction_vs_phase2": repro, "total_runtime_s": round(time.perf_counter() - t_start, 1)}
    (OUT / "run_info_test.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary()
    print(f"Total runtime: {run['total_runtime_s']} s")


# ---------------------------------------------------------------- summary (reads result files only)
def verdict(lo, hi):
    if lo > 0:
        return "cao hơn, có ý nghĩa thống kê (CI > 0)"
    if hi < 0:
        return "thấp hơn, có ý nghĩa thống kê (CI < 0)"
    return "không có ý nghĩa thống kê (CI chứa 0)"


def write_summary():
    res = pd.read_csv(OUT / "test_results.csv").set_index("model")
    pc = pd.read_csv(OUT / "test_per_class.csv")
    run = json.loads((OUT / "run_info_test.json").read_text(encoding="utf-8"))
    p2 = pd.read_csv(PHASE2 / "test_results.csv").set_index("model")
    cma, base = res.loc[MAIN], res.loc["RF_phase1"]
    prm = run["rf_params"][MAIN]
    L = [
        "# Đánh giá cuối trên tập test: Random Forest tối ưu bằng CMA-ES",
        "",
        f"**Thiết lập.** Mọi lựa chọn được cố định trước khi mở tập test. Tham số của RF + CMA-ES và RF + Random "
        f"Search được chọn chỉ trên dữ liệu train. RF + CMA-ES là mô hình chính vì tốt nhất trên mẫu kiểm chứng. "
        f"Cả 4 mô hình học trên toàn bộ {run['train_rows']:,} dòng train ({run['features']} đặc trưng, RF "
        f"{run['rf_trees']} cây), rồi đánh giá **một lần** trên {run['test_rows']:,} dòng test. Khoảng tin cậy 95% "
        f"tính bằng bootstrap {run['n_boot']:,} lần trên các dòng test, ghép cặp giữa các mô hình (cùng một mẫu "
        f"bootstrap cho mọi mô hình).",
        "",
        f"Tham số RF + CMA-ES: min_samples_leaf={prm['min_samples_leaf']}, max_features={prm['max_features']}, "
        f"max_depth={prm['max_depth']}, max_samples={prm['max_samples']}, α={prm['alpha']}, "
        f"criterion={prm['criterion']}. RF cơ sở: class_weight=balanced_subsample, còn lại mặc định của scikit-learn.",
        "",
        "## 1. Kết quả trên tập test",
        "",
        "| Mô hình | Macro-F1 [CI 95%] | Macro-Precision | Macro-Recall | Accuracy | Bal. Acc | Macro-F1 kiểm chứng (CV) "
        "| Giảm CV → test | Normal bị đoán là Fuzzers | Fit (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n in MODELS:
        r = res.loc[n]
        name = f"**{NAMES[n]}**" if n == MAIN else NAMES[n]
        L.append(f"| {name} | {r.test_macro_f1:.4f} [{r.test_macro_f1_ci_low:.4f}, {r.test_macro_f1_ci_high:.4f}] | "
                 f"{r.test_macro_precision:.4f} | {r.test_macro_recall:.4f} | {r.test_accuracy:.4f} | "
                 f"{r.test_balanced_accuracy:.4f} | {r.validation_macro_f1:.4f} | {r.validation_minus_test:.4f} | "
                 f"{r.normal_to_fuzzers_pct:.1f}% | {r.fit_time_s:.1f} |")
    if "HGB_tuned_no_ttl+weights" in p2.index:
        L += ["", f"Tham khảo: HGB tinh chỉnh + trọng số quyết định theo lớp đạt Macro-F1 test "
                  f"{p2.loc['HGB_tuned_no_ttl+weights', 'test_macro_f1']:.4f}."]
    L += ["", "## 2. So sánh theo cặp: RF + CMA-ES − mô hình khác (bootstrap ghép cặp)", "",
          "| So với | Chênh lệch Macro-F1 | CI 95% | Kết luận |", "|---|---|---|---|"]
    for n in MODELS:
        if n != MAIN:
            r = res.loc[n]
            L.append(f"| {NAMES[n]} | {r.main_minus_model:+.4f} | [{r.main_minus_model_ci_low:+.4f}, "
                     f"{r.main_minus_model_ci_high:+.4f}] | {verdict(r.main_minus_model_ci_low, r.main_minus_model_ci_high)} |")

    b = pc[pc.model == "RF_phase1"].set_index("class")
    c = pc[pc.model == MAIN].set_index("class")
    L += ["", "## 3. Từng lớp trên tập test: RF cơ sở so với RF + CMA-ES", "",
          "| Lớp | Số mẫu test | Precision RF cơ sở | Recall RF cơ sở | F1 RF cơ sở | Precision RF + CMA-ES "
          "| Recall RF + CMA-ES | F1 RF + CMA-ES | ΔF1 |", "|---|---|---|---|---|---|---|---|---|"]
    for cl in b.index:
        L.append(f"| {cl} | {b.loc[cl, 'support']:,} | {b.loc[cl, 'precision']:.3f} | {b.loc[cl, 'recall']:.3f} | "
                 f"{b.loc[cl, 'f1']:.3f} | {c.loc[cl, 'precision']:.3f} | {c.loc[cl, 'recall']:.3f} | "
                 f"{c.loc[cl, 'f1']:.3f} | {c.loc[cl, 'f1'] - b.loc[cl, 'f1']:+.3f} |")
    L += ["", "![Confusion matrix RF + CMA-ES](confusion_test_RF_cma_es.png)", ""]

    d = (c["f1"] - b["f1"]).sort_values()
    up = ", ".join(f"{cl} {b.loc[cl, 'f1']:.3f} → {c.loc[cl, 'f1']:.3f}" for cl in d.index[::-1][:3])
    down = ", ".join(f"{cl} {b.loc[cl, 'f1']:.3f} → {c.loc[cl, 'f1']:.3f}" for cl in d.index[:3] if d[cl] < 0)
    rb = run["reproduction_vs_phase2"]
    L += ["## 4. Kết luận", "",
          f"* RF + CMA-ES so với RF cơ sở trên test: {cma.test_macro_f1:.4f} so với {base.test_macro_f1:.4f}, "
          f"chênh {base.main_minus_model:+.4f} [{base.main_minus_model_ci_low:+.4f}, "
          f"{base.main_minus_model_ci_high:+.4f}], {verdict(base.main_minus_model_ci_low, base.main_minus_model_ci_high)}.",
          f"* Trên mẫu kiểm chứng (CV) mức chênh là {cma.validation_macro_f1 - base.validation_macro_f1:+.4f}. "
          f"Từ CV sang test, Macro-F1 giảm {cma.validation_minus_test:.4f} với RF + CMA-ES và "
          f"{base.validation_minus_test:.4f} với RF cơ sở.",
          f"* Lớp tăng F1 nhiều nhất: {up}." + (f" Lớp giảm: {down}." if down else " Không lớp nào giảm F1."),
          f"* Tỉ lệ dòng Normal của test bị đoán là Fuzzers: {base.normal_to_fuzzers_pct:.1f}% (RF cơ sở), "
          f"{cma.normal_to_fuzzers_pct:.1f}% (RF + CMA-ES).",
          f"* Kiểm tra tái lập: RF cơ sở đạt {rb['RF_phase1']['this_run_test_macro_f1']:.4f}, lần đánh giá test "
          f"trước đó đạt {rb['RF_phase1']['phase2_test_macro_f1']:.4f} (chênh {rb['RF_phase1']['difference']:+.6f}); "
          f"HGB đạt {rb['HGB_phase2']['this_run_test_macro_f1']:.4f} so với "
          f"{rb['HGB_phase2']['phase2_test_macro_f1']:.4f} (chênh {rb['HGB_phase2']['difference']:+.6f}).",
          ""]
    (OUT / "SUMMARY_test.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Saved {OUT / 'SUMMARY_test.md'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-only", action="store_true", help="rebuild SUMMARY_test.md from result files")
    parser.add_argument("--force", action="store_true", help="redo the test evaluation even if results exist")
    args = parser.parse_args()
    if args.summary_only:
        write_summary()
    else:
        main(args.force)
