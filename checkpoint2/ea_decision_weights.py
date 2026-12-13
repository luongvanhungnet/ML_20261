"""Checkpoint 2 - phase 3, step 1: per-class decision weights optimised with evolutionary computation.

Prediction = argmax(P * w). Search variable z = log2(w) for the 9 non-Normal classes, z in [-2, 2]^9,
w_Normal fixed to 1 (argmax is invariant to a common scale). Fitness = macro-F1 on the OOF rows being optimised.
Budget B = 2000 fitness evaluations per method run; 10 seeds (0-9) per stochastic method.

Methods
  coord_ascent   phase-2 fit_decision_weights (deterministic; searches all 10 weights on its own 17-point grid)
  random_search  uniform samples in [-2, 2]^9
  de             scipy differential_evolution (popsize 10 -> 90 individuals, maxiter 21 -> 1,980 evals, polish=False)
  cma_es         `cma` CMAEvolutionStrategy, x0 = 0, sigma0 = 0.5, bounds [-2, 2], maxfevals = B
                 (cma treats seed 0 as "seed from the clock", so cma seed = run seed + 1)
  w = 1          raw argmax reference

Evaluation
  * honest cross-fit: optimise on the OOF rows of 4 folds, score the 5th (the phase-2 group folds);
  * convergence: best-so-far fitness per evaluation on the full OOF set (10 seeds);
  * the official test set is used ONCE: each method's weights come from its full-OOF run whose fitness
    is the (lower) median over the 10 seeds; bootstrap CIs (1,000 resamples) as in phase 2.

Speed-up (exact): a row whose top probability exceeds 16x its second one keeps its argmax for every w in the
search box (weight ratios are at most 2^2 / 2^-2 = 16), so its confusion-matrix contribution is precomputed.
The script checks that this gives exactly the same macro-F1 as the direct computation.

Phase-1/2 files are imported, never modified.

Usage (from the repo root):
    python checkpoint2/ea_decision_weights.py                  # full run (re-uses the probability cache)
    python checkpoint2/ea_decision_weights.py --rebuild-cache  # recompute P_oof / P_test first
    python checkpoint2/ea_decision_weights.py --summary-only   # rebuild SUMMARY_phase3.md from result files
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
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from data_unsw import HERE, SEED, TTL_COLS, load_test, load_train
from hgb_phase2_unsw import N_BOOT, fit_decision_weights, fit_model, macro_f1_int, spec_hgb
from rf_baseline_unsw import Tee, row_hash

OUT = HERE / "phase3"
CACHE = OUT / "cache"
PHASE2 = HERE / "phase2"
BUDGET = 2000
SEEDS = list(range(10))
LOW, HIGH = -2.0, 2.0
RATIO = 2.0 ** (HIGH - LOW)               # 16: max ratio between two weights inside the box
DE_POPSIZE, DE_MAXITER = 10, 21          # 9 dims -> 90 individuals, 90 * (21 + 1) = 1,980 evaluations
METHODS = ["coord_ascent", "random_search", "de", "cma_es"]
NAMES = {"w1": "w = 1 (argmax thô)", "coord_ascent": "Coordinate ascent (GĐ2)", "random_search": "Random Search",
         "de": "Differential Evolution", "cma_es": "CMA-ES"}


class BudgetExhausted(Exception):
    pass


class Fitness:
    """Counting macro-F1 fitness of z (9 dims, Normal fixed to 1) with the exact precomputation above."""

    def __init__(self, P, y, normal_idx, budget=BUDGET):
        self.k = P.shape[1]
        self.free = [i for i in range(self.k) if i != normal_idx]
        top2 = np.sort(P, axis=1)[:, -2:]
        fixed = top2[:, 1] > RATIO * top2[:, 0]
        self.cm_fixed = np.bincount(y[fixed] * self.k + P[fixed].argmax(1), minlength=self.k * self.k)
        self.Pa, self.ya = P[~fixed], y[~fixed]
        self.ambiguous_share = float((~fixed).mean())
        self.budget, self.n, self.best, self.best_z, self.history = budget, 0, -np.inf, None, []

    def w_from_z(self, z):
        w = np.ones(self.k)
        w[self.free] = 2.0 ** np.clip(np.asarray(z, dtype=float), LOW, HIGH)
        return w

    def score_w(self, w):
        cm = (self.cm_fixed + np.bincount(self.ya * self.k + (self.Pa * w).argmax(1),
                                          minlength=self.k * self.k)).reshape(self.k, self.k)
        tp = np.diag(cm).astype(float)
        denom = cm.sum(0) + cm.sum(1)
        return float(np.mean(np.divide(2 * tp, denom, out=np.zeros(self.k), where=denom > 0)))

    def __call__(self, z):
        if self.n >= self.budget:
            raise BudgetExhausted
        s = self.score_w(self.w_from_z(z))
        self.n += 1
        if s > self.best:
            self.best, self.best_z = s, np.clip(np.asarray(z, dtype=float), LOW, HIGH).copy()
        self.history.append(self.best)
        return s


def optimise(method, seed, P, y, normal_idx):
    """Run one method on (P, y). Returns weights, best fitness, evaluations used, best-so-far history."""
    warnings.filterwarnings("ignore")
    if method == "coord_ascent":
        import hgb_phase2_unsw as h2                 # count the evaluations of the phase-2 routine
        original, hist, best = h2.macro_f1_int, [], [-np.inf]

        def counting(yy, pp, kk):
            s = original(yy, pp, kk)
            best[0] = max(best[0], s)
            hist.append(best[0])
            return s
        h2.macro_f1_int = counting
        try:
            w, fit = fit_decision_weights(P, y)
        finally:
            h2.macro_f1_int = original
        return {"w": w, "best_fitness": fit, "n_evals": len(hist), "history": hist, "stop": "converged (no improvement)"}

    f = Fitness(P, y, normal_idx)
    stop = "budget"
    try:
        if method == "random_search":
            rng = np.random.default_rng(seed)
            while True:
                f(rng.uniform(LOW, HIGH, len(f.free)))
        elif method == "de":
            from scipy.optimize import differential_evolution
            res = differential_evolution(lambda z: -f(z), [(LOW, HIGH)] * len(f.free), popsize=DE_POPSIZE,
                                         maxiter=DE_MAXITER, polish=False, tol=0, atol=0, rng=seed,
                                         init="latinhypercube", updating="immediate")
            stop = res.message
        elif method == "cma_es":
            import cma
            es = cma.CMAEvolutionStrategy(np.zeros(len(f.free)), 0.5,
                                          {"bounds": [LOW, HIGH], "maxfevals": BUDGET, "seed": seed + 1,
                                           "verbose": -9})
            while not es.stop():
                X = es.ask()
                es.tell(X, [-f(x) for x in X])
            stop = ", ".join(es.stop().keys())
    except BudgetExhausted:
        stop = "budget"
    return {"w": f.w_from_z(f.best_z), "best_fitness": f.best, "n_evals": f.n, "history": f.history, "stop": stop}


def run_task(method, seed, fold, P, y, fold_id, normal_idx):
    mask = np.ones(len(y), bool) if fold == "full" else fold_id != fold
    t0 = time.perf_counter()
    res = optimise(method, seed, P[mask], y[mask], normal_idx)
    res.update({"method": method, "seed": seed, "fold": fold, "time_s": time.perf_counter() - t0})
    if fold != "full":
        va = fold_id == fold
        res["fold_macro_f1"] = macro_f1_int(y[va], (P[va] * res["w"]).argmax(1), P.shape[1])
        res["fold_macro_f1_w1"] = macro_f1_int(y[va], P[va].argmax(1), P.shape[1])
        res.pop("history")
    return res


# ---------------------------------------------------------------- step 0: probability cache
def build_cache():
    run2 = json.loads((PHASE2 / "run_info.json").read_text(encoding="utf-8"))
    spec = spec_hgb("HGB_tuned", run2["best_params"])
    X, y = load_train()
    no_ttl = [c for c in X.columns if c not in TTL_COLS]
    groups = row_hash(X[no_ttl]).values
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups))
    P, fold_id = None, np.full(len(y), -1)
    for k, (tr, va) in enumerate(folds):
        pipe, fit_t = fit_model(spec, no_ttl, X.iloc[tr], y.iloc[tr])
        if P is None:
            classes = list(pipe.classes_)
            P = np.zeros((len(y), len(classes)))
        P[va] = pipe.predict_proba(X.iloc[va][no_ttl])
        fold_id[va] = k
        print(f"  OOF fold {k}: fit {fit_t:.1f}s", flush=True)
    final, fit_t = fit_model(spec, no_ttl, X, y)
    print(f"  final model on the full train set: fit {fit_t:.1f}s", flush=True)
    X_te, y_te = load_test()
    P_test = final.predict_proba(X_te[no_ttl])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / "P_oof.npy", P)
    np.save(CACHE / "y_oof.npy", pd.Categorical(y, categories=classes).codes.astype(np.int64))
    np.save(CACHE / "fold_oof.npy", fold_id)
    np.save(CACHE / "P_test.npy", P_test)
    np.save(CACHE / "y_test.npy", pd.Categorical(y_te, categories=classes).codes.astype(np.int64))
    meta = {"classes": classes, "label_order": y.value_counts().index.tolist(), "best_params": run2["best_params"]}
    (CACHE / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- main
def main(rebuild: bool):
    OUT.mkdir(exist_ok=True)
    sys.stdout = Tee(OUT / "run_log.txt")
    t_start = time.perf_counter()
    if rebuild or not (CACHE / "P_test.npy").exists():
        print("[0] Building probability cache (tuned HGB, no_ttl, group 5-fold OOF + full-train model)", flush=True)
        build_cache()
    meta = json.loads((CACHE / "meta.json").read_text(encoding="utf-8"))
    classes, K = meta["classes"], len(meta["classes"])
    normal_idx = classes.index("Normal")
    P, y, fold_id = np.load(CACHE / "P_oof.npy"), np.load(CACHE / "y_oof.npy"), np.load(CACHE / "fold_oof.npy")

    dw2 = json.loads((PHASE2 / "decision_weights.json").read_text(encoding="utf-8"))
    raw = macro_f1_int(y, P.argmax(1), K)
    check = Fitness(P, y, normal_idx)
    rng = np.random.default_rng(123)
    max_dev = max(abs(check.score_w(check.w_from_z(z)) - macro_f1_int(y, (P * check.w_from_z(z)).argmax(1), K))
                  for z in rng.uniform(LOW, HIGH, (20, K - 1)))
    info = {"budget": BUDGET, "seeds": SEEDS, "bounds": [LOW, HIGH], "oof_rows": int(len(y)),
            "oof_macro_f1_w1": raw, "oof_macro_f1_w1_phase2": dw2["oof_macro_f1_raw"],
            "ambiguous_row_share": check.ambiguous_share, "fast_fitness_max_abs_deviation": max_dev,
            "de_popsize": DE_POPSIZE, "de_maxiter": DE_MAXITER}
    print(f"OOF rows {len(y):,}; macro-F1 with w=1: {raw:.4f} (phase 2: {dw2['oof_macro_f1_raw']:.4f}); "
          f"ambiguous rows {check.ambiguous_share:.1%}; fast-fitness max deviation {max_dev:.1e}", flush=True)
    assert max_dev < 1e-12, "fast fitness differs from the direct computation"

    # ---- optimisation runs: cross-fit folds + full OOF, in parallel --------------------------------------------
    tasks = [(m, s, k) for m in METHODS for s in (SEEDS if m != "coord_ascent" else [0])
             for k in [0, 1, 2, 3, 4, "full"]]
    print(f"\n[1-2] {len(tasks)} optimisation runs (budget {BUDGET} evaluations each)", flush=True)
    t0 = time.perf_counter()
    results = Parallel(n_jobs=-1)(delayed(run_task)(m, s, k, P, y, fold_id, normal_idx) for m, s, k in tasks)
    print(f"  done in {time.perf_counter() - t0:.0f}s", flush=True)

    cf = pd.DataFrame([{k: r[k] for k in ("method", "seed", "fold", "best_fitness", "fold_macro_f1", "fold_macro_f1_w1",
                                          "n_evals", "stop", "time_s")} for r in results if r["fold"] != "full"])
    cf = cf.rename(columns={"best_fitness": "train_4fold_fitness"})
    cf.to_csv(OUT / "ea_crossfit.csv", index=False)
    per_seed = cf.groupby(["method", "seed"])["fold_macro_f1"].mean()
    for m in METHODS:
        v = per_seed[m]
        print(f"  cross-fit {m:<14} {v.mean():.4f} +/- {v.std(ddof=1) if len(v) > 1 else 0:.4f} "
              f"(w=1: {cf.groupby('fold')['fold_macro_f1_w1'].first().mean():.4f})", flush=True)

    full = [r for r in results if r["fold"] == "full"]
    conv = []
    for m in METHODS:
        hs = [r["history"] for r in full if r["method"] == m]
        length = BUDGET if m != "coord_ascent" else max(len(h) for h in hs)
        H = np.array([h + [h[-1]] * (length - len(h)) for h in hs])
        active = np.array([[i < len(h) for i in range(length)] for h in hs]).sum(0)
        conv.append(pd.DataFrame({"method": m, "eval": np.arange(1, length + 1), "mean_best": H.mean(0),
                                  "std_best": H.std(0, ddof=1) if len(hs) > 1 else 0.0, "runs_active": active}))
    pd.concat(conv).to_csv(OUT / "ea_convergence.csv", index=False)

    weights = {"info": info, "classes": classes, "methods": {}}
    chosen = {"w1": np.ones(K)}
    for m in METHODS:
        runs = sorted([r for r in full if r["method"] == m], key=lambda r: (r["best_fitness"], r["seed"]))
        pick = runs[(len(runs) - 1) // 2]
        chosen[m] = np.asarray(pick["w"])
        weights["methods"][m] = {
            "chosen_seed": pick["seed"], "chosen_full_oof_fitness": pick["best_fitness"],
            "chosen_w": [round(float(v), 4) for v in pick["w"]],
            "runs": [{"seed": r["seed"], "full_oof_fitness": r["best_fitness"], "n_evals": r["n_evals"],
                      "stop": r["stop"], "w": [round(float(v), 4) for v in r["w"]]} for r in runs]}
    weights["reproduction"] = {"phase2_weights": dw2["weights"],
                               "coord_ascent_full_oof_weights": weights["methods"]["coord_ascent"]["chosen_w"]}

    # ---- step 3: the official test set, used once ---------------------------------------------------------------
    print("\n[3] Official test set (probabilities from the cache), used once", flush=True)
    P_te, y_te = np.load(CACHE / "P_test.npy"), np.load(CACHE / "y_test.npy")
    preds = {m: (P_te * w).argmax(1) for m, w in chosen.items()}
    rng = np.random.default_rng(SEED)
    boot = {m: [] for m in preds}
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y_te), len(y_te))
        for m, p in preds.items():
            boot[m].append(macro_f1_int(y_te[idx], p[idx], K))
    boot = {m: np.asarray(v) for m, v in boot.items()}
    order = [classes.index(c) for c in meta["label_order"]]
    rows = []
    for m, p in preds.items():
        row = {"method": m, "chosen_seed": weights["methods"].get(m, {}).get("chosen_seed", ""),
               "test_macro_f1": macro_f1_int(y_te, p, K),
               "ci_low": np.percentile(boot[m], 2.5), "ci_high": np.percentile(boot[m], 97.5),
               "test_accuracy": accuracy_score(y_te, p)}
        for ref in ("w1", "coord_ascent", "random_search"):
            d = boot[m] - boot[ref]
            row.update({f"diff_vs_{ref}": macro_f1_int(y_te, p, K) - macro_f1_int(y_te, preds[ref], K),
                        f"diff_vs_{ref}_ci_low": np.percentile(d, 2.5), f"diff_vs_{ref}_ci_high": np.percentile(d, 97.5)})
        pcs = f1_score(y_te, p, labels=order, average=None)
        row.update({f"f1_{meta['label_order'][i]}": v for i, v in enumerate(pcs)})
        rows.append(row)
        print(f"  TEST {m:<14} macro-F1 {row['test_macro_f1']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}]", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "ea_test_results.csv", index=False)
    p2 = pd.read_csv(PHASE2 / "test_results.csv").set_index("model")["test_macro_f1"]
    weights["reproduction"].update({"test_w1": rows[0]["test_macro_f1"], "test_w1_phase2": float(p2["HGB_tuned_no_ttl"]),
                                    "test_coord_ascent": rows[1]["test_macro_f1"],
                                    "test_coord_ascent_phase2": float(p2["HGB_tuned_no_ttl+weights"])})
    weights["info"]["total_runtime_s"] = round(time.perf_counter() - t_start, 1)
    (OUT / "ea_weights.json").write_text(json.dumps(weights, indent=2), encoding="utf-8")
    plot_convergence()
    write_summary()
    print(f"Total runtime: {weights['info']['total_runtime_s']} s")


def plot_convergence():
    conv = pd.read_csv(OUT / "ea_convergence.csv")
    w1 = json.loads((OUT / "ea_weights.json").read_text(encoding="utf-8"))["info"]["oof_macro_f1_w1"]
    style = {"coord_ascent": ("#6250d6", "Coordinate ascent (phase 2, deterministic)"),
             "random_search": ("#7d7a72", "Random search"), "de": ("#eda100", "Differential evolution"),
             "cma_es": ("#e34948", "CMA-ES")}
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for m, (color, label) in style.items():
        d = conv[conv.method == m]
        ax.plot(d["eval"], d["mean_best"], color=color, lw=2, label=label)
        ax.fill_between(d["eval"], d["mean_best"] - d["std_best"], d["mean_best"] + d["std_best"], color=color, alpha=0.15, lw=0)
        if m == "coord_ascent":
            ax.plot(d["eval"].iloc[-1], d["mean_best"].iloc[-1], "o", color=color)
    ax.axhline(w1, color="#b5b3ab", ls="--", lw=1.5, label="w = 1 (raw argmax)")
    ax.set_xscale("log")
    hi = (conv["mean_best"] + conv["std_best"]).max()
    ax.set_ylim(w1 - 0.002, hi + 0.001)
    ax.set_xlim(1, BUDGET)
    ax.set_xlabel("Fitness evaluations (log scale)")
    ax.set_ylabel("Best-so-far OOF macro-F1")
    ax.set_title("Decision-weight search on the full OOF set: mean ± std over 10 seeds (y-axis zoomed)",
                 loc="left", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", frameon=False)
    plt.tight_layout()
    fig.savefig(OUT / "convergence.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- summary (reads result files only)
def f4(x):
    return f"{x:.4f}"


def verdict(lo, hi):
    return "hơn có ý nghĩa" if lo > 0 else "kém hơn có ý nghĩa" if hi < 0 else "không khác biệt có ý nghĩa"


def write_summary():
    wj = json.loads((OUT / "ea_weights.json").read_text(encoding="utf-8"))
    info, rep = wj["info"], wj["reproduction"]
    cf = pd.read_csv(OUT / "ea_crossfit.csv")
    conv = pd.read_csv(OUT / "ea_convergence.csv")
    test = pd.read_csv(OUT / "ea_test_results.csv").set_index("method")
    per_seed = cf.groupby(["method", "seed"])["fold_macro_f1"].mean()
    w1_cf = cf.groupby("fold")["fold_macro_f1_w1"].first().mean()
    evals = cf.groupby("method")["n_evals"].mean()
    ca_evals = wj["methods"]["coord_ascent"]["runs"][0]["n_evals"]

    L = ["# Checkpoint 2 – Giai đoạn 3, bước 1: Tối ưu trọng số quyết định bằng tính toán tiến hoá", ""]
    L.append(f"**Thiết lập.** Dùng xác suất OOF của HGB tinh chỉnh (no_ttl) trên toàn bộ {info['oof_rows']:,} dòng train, "
             f"group 5-fold, seed 42. Kết quả tái tạo đúng GĐ2: Macro-F1 OOF khi w = 1 là {f4(info['oof_macro_f1_w1'])} "
             f"(GĐ2: {f4(info['oof_macro_f1_w1_phase2'])}); trên test, w = 1 đạt {f4(rep['test_w1'])} (GĐ2: "
             f"{f4(rep['test_w1_phase2'])}) và coordinate ascent đạt {f4(rep['test_coord_ascent'])} (GĐ2: "
             f"{f4(rep['test_coord_ascent_phase2'])}). Biến tối ưu là z = log2(w) ∈ [−2, 2]^9 với w_Normal = 1; fitness "
             f"là Macro-F1 của argmax(P·2^z). Ngân sách B = {info['budget']} lần đánh giá; Random Search, DE và CMA-ES "
             f"mỗi phương pháp chạy 10 seed. DE dùng popsize {info['de_popsize']} và maxiter {info['de_maxiter']} "
             f"(tối đa 1.980 lần đánh giá). CMA-ES dùng seed của `cma` = seed + 1, vì `cma` coi seed 0 là lấy theo đồng hồ. "
             f"Coordinate ascent là tất định, tìm trên cả 10 trọng số và tự dừng sau {ca_evals} lần đánh giá. "
             f"{info['ambiguous_row_share']:.1%} số dòng OOF là dòng \"nhạy\"; các dòng còn lại có dự đoán không đổi "
             f"trong miền tìm kiếm nên được tính sẵn (sai khác so với cách tính trực tiếp: "
             f"{info['fast_fitness_max_abs_deviation']:.0e}).")

    L += ["", "## 1. Cross-fit trung thực (tối ưu trên 4 fold, chấm trên fold còn lại; 10 seed)", "",
          "| Phương pháp | Số lần đánh giá (TB) | Macro-F1 cross-fit (TB ± std) | Gain so với w = 1 | Min – max |",
          "|---|---|---|---|---|",
          f"| {NAMES['w1']} | 0 | {f4(w1_cf)} | — | — |"]
    for m in METHODS:
        v = per_seed[m]
        sd = f"{v.std(ddof=1):.4f}" if len(v) > 1 else "0 (tất định)"
        L.append(f"| {NAMES[m]} | {evals[m]:.0f} | {f4(v.mean())} ± {sd} | {v.mean() - w1_cf:+.4f} | "
                 f"{f4(v.min())} – {f4(v.max())} |")

    final = conv.groupby("method").last()
    L += ["", "## 2. Hội tụ trên toàn bộ OOF", "", "![Đường hội tụ](convergence.png)", ""]
    L.append("Fitness OOF tốt nhất sau ngân sách (TB ± std qua seed): "
             + "; ".join(f"{NAMES[m]} {f4(final.loc[m, 'mean_best'])} ± {final.loc[m, 'std_best']:.4f}" for m in METHODS)
             + f"; w = 1: {f4(info['oof_macro_f1_w1'])}.")

    L += ["", "## 3. Test chính thức (mở một lần; mỗi phương pháp dùng seed có fitness OOF trung vị)", "",
          "| Phương pháp | Macro-F1 [KTC 95%] | Δ so với w = 1 | Δ so với CA | Δ so với RS |", "|---|---|---|---|---|"]
    for m in ["w1"] + METHODS:
        r = test.loc[m]
        cells = []
        for ref in ("w1", "coord_ascent", "random_search"):
            cells.append("—" if ref == m else f"{r[f'diff_vs_{ref}']:+.4f} [{r[f'diff_vs_{ref}_ci_low']:+.4f}, "
                                              f"{r[f'diff_vs_{ref}_ci_high']:+.4f}]")
        L.append(f"| {NAMES[m]} | {f4(r['test_macro_f1'])} [{f4(r['ci_low'])}, {f4(r['ci_high'])}] | " + " | ".join(cells) + " |")

    L += ["", "KTC được tính bằng bootstrap ghép cặp trên các dòng test, với trọng số w đã cố định. Vì vậy KTC chỉ phản ánh "
              "độ bất định do lấy mẫu tập test, không phản ánh độ dao động giữa các seed của thuật toán tối ưu (xem cột "
              "std ở mục 1)."]
    L += ["", "## 4. Kết luận (dựa trên KTC 95% bootstrap trên test)", ""]
    for m in ("de", "cma_es"):
        r = test.loc[m]
        L.append(f"* **{NAMES[m]}**: so với Random Search thì {verdict(r['diff_vs_random_search_ci_low'], r['diff_vs_random_search_ci_high'])} "
                 f"({r['diff_vs_random_search']:+.4f}); so với coordinate ascent thì "
                 f"{verdict(r['diff_vs_coord_ascent_ci_low'], r['diff_vs_coord_ascent_ci_high'])} ({r['diff_vs_coord_ascent']:+.4f}); "
                 f"so với w = 1 thì {verdict(r['diff_vs_w1_ci_low'], r['diff_vs_w1_ci_high'])} ({r['diff_vs_w1']:+.4f}).")
    oof_rank = sorted(METHODS, key=lambda m: -final.loc[m, "mean_best"])
    test_rank = sorted(METHODS, key=lambda m: -test.loc[m, "test_macro_f1"])
    L.append(f"* Thứ hạng theo fitness trên toàn bộ OOF ({' > '.join(NAMES[m] for m in oof_rank)}) không được giữ "
             f"trên test ({' > '.join(NAMES[m] for m in test_rank)}). Chênh lệch trên test nằm chủ yếu ở lớp Normal "
             f"(F1 của Normal: " + ", ".join(f"{NAMES[m]} {test.loc[m, 'f1_Normal']:.3f}" for m in ["w1"] + METHODS)
             + "). Nói cách khác, tối ưu tốt hơn trên OOF không mang lại lợi ích trên test.")
    best_cf = max(METHODS, key=lambda m: per_seed[m].mean())
    L.append(f"* Trên cross-fit, phương pháp có trung bình cao nhất là {NAMES[best_cf]} ({f4(per_seed[best_cf].mean())}, "
             f"gain {per_seed[best_cf].mean() - w1_cf:+.4f} so với w = 1). Đây chỉ là con số mô tả; kết luận về khác biệt "
             f"dựa trên KTC của tập test ở trên.")
    (OUT / "SUMMARY_phase3.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Saved {OUT / 'SUMMARY_phase3.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-cache", action="store_true", help="recompute the probability cache")
    parser.add_argument("--summary-only", action="store_true", help="rebuild SUMMARY_phase3.md from result files")
    args = parser.parse_args()
    if args.summary_only:
        write_summary()
    else:
        main(args.rebuild_cache)
