"""Checkpoint 2 - phase 4: Random Forest hyperparameters tuned with CMA-ES (vs random search, same budget).

Search
  * search sample: the phase-1/2 60,000-row stratified train sample, no_ttl features (39);
  * fitness: macro-F1 of a 100-tree RF, mean over 3-fold StratifiedGroupKFold (groups = identical no_ttl vectors);
  * genotype x in [0, 1]^6 decoded to
        min_samples_leaf 1-200 (log scale), max_features 0.05-1.0, max_depth 5-60 (x >= 0.9 -> unlimited),
        max_samples 0.2-1.0, class-weight exponent alpha 0-1 (sample weight = balanced_weight ** alpha),
        criterion gini / entropy;
  * CMA-ES (`cma`, x0 = 0.5, sigma0 = 0.25, bounds [0, 1], seed 42) vs random search (uniform, seed 42),
    budget 150 fitness evaluations each, one run per method (every evaluation costs 3 RF fits).
Validation (not biased by the search)
  * fresh sample: 60,000 stratified train rows that were NOT in the search sample;
  * 5-fold StratifiedGroupKFold, 300 trees: RF phase 1 (balanced_subsample), RF best of random search,
    RF best of CMA-ES and the phase-2 tuned HGB, all on the same folds (fold-level differences are paired).
The official test set is NOT used in this phase. Earlier phases are imported, never modified.

Code and results live in checkpoint2/phase4/; shared modules are imported from checkpoint2/.

Usage (from the repo root):
    python checkpoint2/phase4/rf_cmaes_phase4.py                 # full run (~25-30 min on CPU)
    python checkpoint2/phase4/rf_cmaes_phase4.py --summary-only  # rebuild SUMMARY_phase4.md from the result files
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

from data_unsw import HERE, SEED, TTL_COLS, load_train, make_pipeline, stratified_sample
from hgb_phase2_unsw import fit_model, spec_hgb
from rf_baseline_unsw import Tee, row_hash

warnings.filterwarnings("ignore")
OUT = HERE / "phase4"
PHASE2 = HERE / "phase2"
CV_N = 60_000
BUDGET = 150
SEARCH_TREES, FINAL_TREES = 100, 300
SEARCH_FOLDS, VALID_FOLDS = 3, 5
CMA_SIGMA0 = 0.25
NAMES = {"RF_phase1": "RF GĐ1 (balanced_subsample)", "RF_random_search": "RF + Random Search",
         "RF_cma_es": "RF + CMA-ES", "HGB_phase2": "HGB tinh chỉnh (GĐ2)"}


def decode(x):
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    return {"min_samples_leaf": int(round(np.exp(x[0] * np.log(200)))),
            "max_features": round(0.05 + 0.95 * x[1], 3),
            "max_depth": None if x[2] >= 0.9 else int(round(5 + x[2] / 0.9 * 55)),
            "max_samples": round(0.2 + 0.8 * x[3], 3),
            "alpha": round(float(x[4]), 3),
            "criterion": "gini" if x[5] < 0.5 else "entropy"}


def fit_rf(params, n_trees, X, y, feats):
    """params=None -> the phase-1 RF (class_weight='balanced_subsample', sklearn defaults otherwise)."""
    if params is None:
        est, sw = RandomForestClassifier(n_estimators=n_trees, n_jobs=-1, random_state=SEED,
                                         class_weight="balanced_subsample"), None
    else:
        est = RandomForestClassifier(n_estimators=n_trees, n_jobs=-1, random_state=SEED,
                                     criterion=params["criterion"], max_depth=params["max_depth"],
                                     min_samples_leaf=params["min_samples_leaf"],
                                     max_features=params["max_features"], max_samples=params["max_samples"])
        sw = compute_sample_weight("balanced", y) ** params["alpha"] if params["alpha"] > 0 else None
    pipe = make_pipeline(est, feats)
    t0 = time.perf_counter()
    pipe.fit(X[feats], y, **({"model__sample_weight": sw} if sw is not None else {}))
    return pipe, time.perf_counter() - t0


class SearchFitness:
    """Counts evaluations, caches identical decoded configurations, keeps the history."""

    def __init__(self, method, X, y, folds, feats, labels, cache):
        self.method, self.X, self.y, self.folds, self.feats, self.labels = method, X, y, folds, feats, labels
        self.cache, self.history, self.best = cache, [], -np.inf

    def __call__(self, x):
        params = decode(x)
        key = json.dumps(params, sort_keys=True)
        cached = key in self.cache
        if not cached:
            scores, fit_t = [], 0.0
            for tr, va in self.folds:
                pipe, t = fit_rf(params, SEARCH_TREES, self.X.iloc[tr], self.y.iloc[tr], self.feats)
                fit_t += t
                scores.append(f1_score(self.y.iloc[va], pipe.predict(self.X.iloc[va][self.feats]),
                                       average="macro", labels=self.labels))
            self.cache[key] = (float(np.mean(scores)), float(np.std(scores, ddof=1)), fit_t)
        mean, std, fit_t = self.cache[key]
        self.best = max(self.best, mean)
        self.history.append({"method": self.method, "eval": len(self.history) + 1, **params, "fitness": mean,
                             "fitness_std": std, "fit_time_s": 0.0 if cached else fit_t, "cached": cached,
                             "best_so_far": self.best})
        print(f"  {self.method:<13} eval {len(self.history):>3}: {mean:.4f} (best {self.best:.4f}) "
              f"{'cached' if cached else f'{fit_t:.1f}s'} {params}", flush=True)
        return mean


def cv_eval(name, fit_fn, X, y, folds, labels):
    oof = np.empty(len(y), dtype=object)
    fold_f1, accs, baccs, tr_f1, fits = [], [], [], [], []
    for tr, va in folds:
        pipe, t = fit_fn(X.iloc[tr], y.iloc[tr])
        pred = pipe.predict(X.iloc[va][pipe.feature_names_in_])
        oof[va] = pred
        fold_f1.append(f1_score(y.iloc[va], pred, average="macro", labels=labels))
        accs.append(accuracy_score(y.iloc[va], pred))
        baccs.append(balanced_accuracy_score(y.iloc[va], pred))
        tr_f1.append(f1_score(y.iloc[tr], pipe.predict(X.iloc[tr][pipe.feature_names_in_]), average="macro",
                              labels=labels))
        fits.append(t)
    row = {"model": name, "cv_macro_f1_mean": np.mean(fold_f1), "cv_macro_f1_std": np.std(fold_f1, ddof=1),
           "cv_accuracy_mean": np.mean(accs), "cv_balanced_accuracy_mean": np.mean(baccs),
           "train_macro_f1_mean": np.mean(tr_f1), "overfit_gap": np.mean(tr_f1) - np.mean(fold_f1),
           "fit_time_s_mean": np.mean(fits)}
    row.update({f"f1_oof_{c}": v for c, v in zip(labels, f1_score(y, oof.astype(str), average=None, labels=labels))})
    print(f"  {name:<17} macro-F1 {row['cv_macro_f1_mean']:.4f} +/- {row['cv_macro_f1_std']:.4f} | "
          f"train {row['train_macro_f1_mean']:.4f} | fit {row['fit_time_s_mean']:.1f}s", flush=True)
    return row, fold_f1


def main():
    import cma
    OUT.mkdir(exist_ok=True)
    sys.stdout = Tee(OUT / "run_log.txt")
    t_start = time.perf_counter()
    X, y = load_train()
    feats = [c for c in X.columns if c not in TTL_COLS]
    labels = y.value_counts().index.tolist()

    X_s, y_s = stratified_sample(X, y, CV_N)                       # = the phase-1/2 sample
    rest = ~X.index.isin(X_s.index)
    X_v, y_v = stratified_sample(X[rest], y[rest], CV_N)          # fresh validation sample, disjoint rows
    X_s, y_s, X_v, y_v = (d.reset_index(drop=True) for d in (X_s, y_s, X_v, y_v))
    folds_s = list(StratifiedGroupKFold(n_splits=SEARCH_FOLDS, shuffle=True, random_state=SEED)
                   .split(X_s, y_s, row_hash(X_s[feats]).values))
    folds_v = list(StratifiedGroupKFold(n_splits=VALID_FOLDS, shuffle=True, random_state=SEED)
                   .split(X_v, y_v, row_hash(X_v[feats]).values))
    info = {"seed": SEED, "budget": BUDGET, "search_trees": SEARCH_TREES, "final_trees": FINAL_TREES,
            "search_folds": SEARCH_FOLDS, "valid_folds": VALID_FOLDS, "search_rows": int(len(y_s)),
            "valid_rows": int(len(y_v)), "features": len(feats), "cma_sigma0": CMA_SIGMA0,
            "valid_class_counts": {k: int(v) for k, v in y_v.value_counts().items()}}
    print(f"Search sample {len(y_s):,} rows ({SEARCH_FOLDS}-fold group CV), fresh validation sample "
          f"{len(y_v):,} disjoint rows ({VALID_FOLDS}-fold group CV), {len(feats)} no_ttl features", flush=True)

    # ---- reference: the phase-1 RF under the search protocol ------------------------------------------------
    ref_scores = []
    for tr, va in folds_s:
        pipe, _ = fit_rf(None, SEARCH_TREES, X_s.iloc[tr], y_s.iloc[tr], feats)
        ref_scores.append(f1_score(y_s.iloc[va], pipe.predict(X_s.iloc[va][feats]), average="macro", labels=labels))
    info["phase1_rf_search_protocol_fitness"] = float(np.mean(ref_scores))
    print(f"Phase-1 RF under the search protocol: {np.mean(ref_scores):.4f}", flush=True)

    # ---- search ------------------------------------------------------------------------------------------------
    cache = {}
    print(f"\n[1] Random search ({BUDGET} evaluations)", flush=True)
    rs = SearchFitness("random_search", X_s, y_s, folds_s, feats, labels, cache)
    rng = np.random.default_rng(SEED)
    t0 = time.perf_counter()
    for _ in range(BUDGET):
        rs(rng.uniform(0, 1, 6))
    info["random_search_time_s"] = round(time.perf_counter() - t0, 1)

    print(f"\n[2] CMA-ES ({BUDGET} evaluations)", flush=True)
    ce = SearchFitness("cma_es", X_s, y_s, folds_s, feats, labels, cache)
    es = cma.CMAEvolutionStrategy(np.full(6, 0.5), CMA_SIGMA0, {"bounds": [0, 1], "maxfevals": BUDGET, "seed": SEED,
                                                                "verbose": -9})
    t0 = time.perf_counter()
    while not es.stop() and len(ce.history) < BUDGET:
        xs = es.ask()
        xs = xs[:BUDGET - len(ce.history)]
        fs = [-ce(x) for x in xs]
        if len(fs) == es.popsize:
            es.tell(xs, fs)
    info["cma_es_time_s"] = round(time.perf_counter() - t0, 1)
    info["cma_es_stop"] = ", ".join(es.stop().keys()) or "budget"
    info["cma_es_popsize"] = int(es.popsize)
    hist = pd.DataFrame(rs.history + ce.history)
    hist.to_csv(OUT / "search_history.csv", index=False)

    best = {}
    for m in ("random_search", "cma_es"):
        h = hist[hist.method == m]
        b = h.loc[h["fitness"].idxmax()]
        best[m] = {k: (None if pd.isna(b[k]) else (int(b[k]) if k in ("min_samples_leaf", "max_depth") else b[k]))
                   for k in ("min_samples_leaf", "max_features", "max_depth", "max_samples", "alpha", "criterion")}
        best[m]["max_features"], best[m]["max_samples"], best[m]["alpha"] = (
            float(best[m]["max_features"]), float(best[m]["max_samples"]), float(best[m]["alpha"]))
        info[f"{m}_best_fitness"] = float(b["fitness"])
        info[f"{m}_best_eval"] = int(b["eval"])
        info[f"{m}_unique_fits"] = int((~h["cached"]).sum())
        print(f"Best {m}: {b['fitness']:.4f} at eval {int(b['eval'])}: {best[m]}", flush=True)

    # ---- validation on the fresh sample ------------------------------------------------------------------------
    print(f"\n[3] Validation on the fresh sample ({VALID_FOLDS}-fold group CV, {FINAL_TREES} trees)", flush=True)
    hgb_params = json.loads((PHASE2 / "run_info.json").read_text(encoding="utf-8"))["best_params"]
    models = {"RF_phase1": lambda Xa, ya: fit_rf(None, FINAL_TREES, Xa, ya, feats),
              "RF_random_search": lambda Xa, ya: fit_rf(best["random_search"], FINAL_TREES, Xa, ya, feats),
              "RF_cma_es": lambda Xa, ya: fit_rf(best["cma_es"], FINAL_TREES, Xa, ya, feats),
              "HGB_phase2": lambda Xa, ya: fit_model(spec_hgb("HGB_tuned", hgb_params), feats, Xa, ya)}
    rows, folds_scores = [], {}
    for name, fn in models.items():
        row, fs = cv_eval(name, fn, X_v, y_v, folds_v, labels)
        rows.append(row)
        folds_scores[name] = fs
    pd.DataFrame(rows).to_csv(OUT / "validation_results.csv", index=False)
    pd.DataFrame({"fold": range(1, VALID_FOLDS + 1), **folds_scores}).to_csv(OUT / "validation_folds.csv", index=False)

    info["best_params"] = best
    info["hgb_phase2_params"] = hgb_params
    info["total_runtime_s"] = round(time.perf_counter() - t_start, 1)
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    plot_convergence()
    write_summary()
    print(f"Total runtime: {info['total_runtime_s']} s")


def plot_convergence():
    hist = pd.read_csv(OUT / "search_history.csv")
    info = json.loads((OUT / "run_info.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for m, color, label in (("cma_es", "#e34948", "CMA-ES"), ("random_search", "#7d7a72", "Random search")):
        h = hist[hist.method == m]
        ax.scatter(h["eval"], h["fitness"], s=12, color=color, alpha=0.35, lw=0)
        ax.plot(h["eval"], h["best_so_far"], color=color, lw=2.2, label=f"{label} (best so far)")
    ax.axhline(info["phase1_rf_search_protocol_fitness"], color="#6250d6", ls="--", lw=1.5,
               label="Phase-1 RF (balanced_subsample), same protocol")
    ax.set_xlabel("Fitness evaluations")
    ax.set_ylabel("Macro-F1 (3-fold group CV, 100 trees)")
    ax.set_title("RF hyperparameter search on the 60k search sample (dots = individual evaluations)",
                 loc="left", fontweight="bold")
    lo = min(hist["best_so_far"].min(), info["phase1_rf_search_protocol_fitness"])
    ax.set_ylim(lo - 0.03, hist["fitness"].max() + 0.01)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=False)
    plt.tight_layout()
    fig.savefig(OUT / "convergence.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- summary (reads result files only)
def f4(x):
    return f"{x:.4f}"


def fmt_params(p):
    depth = "không giới hạn" if p["max_depth"] is None else p["max_depth"]
    return (f"min_samples_leaf={p['min_samples_leaf']}, max_features={p['max_features']}, max_depth={depth}, "
            f"max_samples={p['max_samples']}, α={p['alpha']}, criterion={p['criterion']}")


def write_summary():
    info = json.loads((OUT / "run_info.json").read_text(encoding="utf-8"))
    hist = pd.read_csv(OUT / "search_history.csv")
    val = pd.read_csv(OUT / "validation_results.csv").set_index("model")
    folds = pd.read_csv(OUT / "validation_folds.csv")
    labels = [c[7:] for c in val.columns if c.startswith("f1_oof_")]

    L = ["# Checkpoint 2 – Giai đoạn 4: Tối ưu siêu tham số Random Forest bằng CMA-ES", ""]
    L.append(f"**Thiết lập.** Bối cảnh no_ttl ({info['features']} đặc trưng), seed {info['seed']}. **Tìm kiếm:** trên mẫu "
             f"{info['search_rows']:,} dòng của GĐ1–2, CV {info['search_folds']}-fold theo nhóm, RF {info['search_trees']} cây. "
             f"Fitness là Macro-F1. Có 6 tham số (min_samples_leaf, max_features, max_depth, max_samples, số mũ trọng số "
             f"lớp α, criterion). CMA-ES (popsize {info['cma_es_popsize']}, σ0 = {info['cma_sigma0']}) so với Random "
             f"Search, mỗi bên {info['budget']} lần đánh giá, mỗi bên chạy một lần (seed {info['seed']}). **Kiểm chứng:** "
             f"trên một mẫu mới {info['valid_rows']:,} dòng train không trùng dòng với mẫu tìm kiếm, CV "
             f"{info['valid_folds']}-fold theo nhóm, {info['final_trees']} cây; cả 4 mô hình dùng chung các fold. "
             f"**Tập test không được dùng ở giai đoạn này.**")

    L += ["", "## 1. Kết quả tìm kiếm (mẫu tìm kiếm, CV 3-fold, 100 cây)", "",
          "| Phương pháp | Macro-F1 tốt nhất | Đạt ở lần đánh giá | Số lần fit thực tế | Thời gian | Cấu hình tốt nhất |",
          "|---|---|---|---|---|---|"]
    for m, nm in (("random_search", "Random Search"), ("cma_es", "CMA-ES")):
        L.append(f"| {nm} | {f4(info[f'{m}_best_fitness'])} | {info[f'{m}_best_eval']} | {info[f'{m}_unique_fits']} | "
                 f"{info[f'{m}_time_s'] / 60:.1f} phút | {fmt_params(info['best_params'][m])} |")
    L.append(f"\nCùng giao thức này, RF GĐ1 đạt {f4(info['phase1_rf_search_protocol_fitness'])}. "
             f"Các lần đánh giá trùng cấu hình được lấy từ cache, không fit lại.")
    L += ["", "![Đường hội tụ](convergence.png)"]

    L += ["", f"## 2. Kiểm chứng trên mẫu mới (CV {info['valid_folds']}-fold theo nhóm, {info['final_trees']} cây)", "",
          "| Mô hình | Macro-F1 | Accuracy | Bal. Acc | Train F1 | Gap | Fit (s/fold) |", "|---|---|---|---|---|---|---|"]
    for m in ("RF_phase1", "RF_random_search", "RF_cma_es", "HGB_phase2"):
        r = val.loc[m]
        L.append(f"| {NAMES[m]} | {f4(r['cv_macro_f1_mean'])} ± {f4(r['cv_macro_f1_std'])} | {f4(r['cv_accuracy_mean'])} | "
                 f"{f4(r['cv_balanced_accuracy_mean'])} | {f4(r['train_macro_f1_mean'])} | {f4(r['overfit_gap'])} | "
                 f"{r['fit_time_s_mean']:.1f} |")

    L += ["", "Chênh lệch theo từng fold (cùng fold nên so sánh theo cặp):", ""]
    pairs = [("RF_cma_es", "RF_phase1"), ("RF_cma_es", "RF_random_search"), ("RF_cma_es", "HGB_phase2")]
    pair_txt = {}
    for a, b in pairs:
        d = folds[a] - folds[b]
        pair_txt[(a, b)] = (d.mean(), int((d > 0).sum()), len(d))
        L.append(f"* {NAMES[a]} − {NAMES[b]}: trung bình {d.mean():+.4f} (thấp nhất {d.min():+.4f}, cao nhất "
                 f"{d.max():+.4f}); cao hơn ở {int((d > 0).sum())}/{len(d)} fold.")

    L += ["", "F1 từng lớp (OOF, mẫu kiểm chứng):", "", "| Mô hình | " + " | ".join(labels) + " |",
          "|---" * (len(labels) + 1) + "|"]
    for m in ("RF_phase1", "RF_cma_es", "HGB_phase2"):
        L.append(f"| {NAMES[m]} | " + " | ".join(f"{val.loc[m, 'f1_oof_' + c]:.2f}" for c in labels) + " |")

    L += ["", "## 3. Kết luận", ""]
    g = val.loc["RF_cma_es", "cv_macro_f1_mean"] - val.loc["RF_phase1", "cv_macro_f1_mean"]
    mean_rs, pos_rs, n = pair_txt[("RF_cma_es", "RF_random_search")]
    mean_h, pos_h, _ = pair_txt[("RF_cma_es", "HGB_phase2")]
    L.append(f"* RF + CMA-ES so với RF GĐ1: {g:+.4f} Macro-F1 trên mẫu kiểm chứng, cao hơn ở "
             f"{pair_txt[('RF_cma_es', 'RF_phase1')][1]}/{n} fold. Gap overfit thay đổi từ "
             f"{f4(val.loc['RF_phase1', 'overfit_gap'])} thành {f4(val.loc['RF_cma_es', 'overfit_gap'])}.")
    L.append(f"* CMA-ES so với Random Search (cùng {info['budget']} lần đánh giá): trên mẫu tìm kiếm "
             f"{info['cma_es_best_fitness'] - info['random_search_best_fitness']:+.4f}; trên mẫu kiểm chứng {mean_rs:+.4f} "
             f"(cao hơn ở {pos_rs}/{n} fold). Mỗi phương pháp chỉ chạy một seed, nên chưa đủ để kết luận phương pháp nào "
             f"tìm kiếm tốt hơn một cách tổng quát.")
    L.append(f"* RF + CMA-ES so với HGB GĐ2: {mean_h:+.4f} (cao hơn ở {pos_h}/{n} fold).")
    (OUT / "SUMMARY_phase4.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Saved {OUT / 'SUMMARY_phase4.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-only", action="store_true", help="rebuild SUMMARY_phase4.md from result files")
    if parser.parse_args().summary_only:
        write_summary()
    else:
        main()
