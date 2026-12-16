"""Recreate Phase 4 out-of-fold confusion matrices without opening the test set.

Run from the repository root:
    python report/scripts/generate_rf_confusions.py

The script reconstructs the disjoint 60,000-row Phase 4 validation sample and
its five StratifiedGroupKFold splits using the original seed and preprocessing
code. It refits only the Phase 1 RF baseline and the saved best CMA-ES RF
configuration; it does not repeat either hyperparameter search.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT2 = ROOT / "checkpoint2"
sys.path.insert(0, str(CHECKPOINT2))
sys.path.insert(0, str(CHECKPOINT2 / "phase4"))

from data_unsw import SEED, TTL_COLS, load_train, stratified_sample  # noqa: E402
from rf_baseline_unsw import row_hash  # noqa: E402
from rf_cmaes_phase4 import fit_rf  # noqa: E402

OUT = ROOT / "report"
ART = OUT / "artifacts"
FIG = OUT / "figures" / "models"
MODEL_NAMES = {
    "RF_phase1": "RF baseline",
    "RF_cma_es": "RF + CMA-ES",
}
SHORT_LABELS = ["Normal", "Generic", "Expl.", "Fuzz.", "DoS", "Recon.", "Anal.", "Backd.", "Shell.", "Worms"]


def save_confusion_figure(
    matrices: dict[str, np.ndarray], labels: list[str], result: pd.DataFrame
) -> None:
    """Render OOF counts as English-labeled, row-normalized heatmaps."""
    short = SHORT_LABELS if len(labels) == len(SHORT_LABELS) else labels
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.3), constrained_layout=True)
    cmap = sns.color_palette("Blues", as_cmap=True)
    for ax, name in zip(axes, ("RF_phase1", "RF_cma_es")):
        cm = matrices[name]
        row_pct = cm / cm.sum(axis=1, keepdims=True) * 100
        annot = np.asarray([[f"{v:,}" if v else "" for v in row] for row in cm])
        sns.heatmap(
            row_pct, annot=annot, fmt="", cmap=cmap, vmin=0, vmax=100, square=True,
            linewidths=.35, linecolor="white", xticklabels=short, yticklabels=short,
            cbar=(name == "RF_cma_es"),
            cbar_kws={"label": "True-class share (%)"} if name == "RF_cma_es" else None,
            annot_kws={"fontsize": 7}, ax=ax,
        )
        metric = result.loc[result["model"] == name, "macro_f1_fold_mean"].iloc[0]
        ax.set_title(f"{MODEL_NAMES[name]}\nMean CV Macro-F1 = {metric:.4f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.tick_params(axis="x", labelrotation=55, labelsize=7)
        ax.tick_params(axis="y", labelrotation=0, labelsize=7)
    fig.suptitle(
        "OOF Confusion Matrices: 60,000-Row Validation Sample\n"
        "Cell color: row-normalized (%); annotations: counts",
        fontsize=12, fontweight="bold",
    )
    fig.savefig(FIG / "rf_baseline_vs_cmaes_confusion.pdf", bbox_inches="tight")
    fig.savefig(FIG / "rf_baseline_vs_cmaes_confusion.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ART.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["--plot-only"]:
        result = pd.read_csv(ART / "rf_confusion_metrics.csv")
        matrices = {
            name: pd.read_csv(ART / f"confusion_{name}_counts.csv", index_col=0).to_numpy()
            for name in ("RF_phase1", "RF_cma_es")
        }
        labels = pd.read_csv(ART / "confusion_RF_phase1_counts.csv", index_col=0).index.tolist()
        save_confusion_figure(matrices, labels, result)
        print(f"Rendered English confusion figure under {FIG}", flush=True)
        return
    run = json.loads((CHECKPOINT2 / "phase4" / "run_info.json").read_text(encoding="utf-8"))
    X, y = load_train()
    features = [c for c in X.columns if c not in TTL_COLS]

    # Match phase4: first recover the search sample, then sample validation
    # from the remaining training rows, and preserve the same index sequence.
    X_search, y_search = stratified_sample(X, y, run["search_rows"], seed=SEED)
    is_fresh = ~X.index.isin(X_search.index)
    X_valid, y_valid = stratified_sample(X.loc[is_fresh], y.loc[is_fresh], run["valid_rows"], seed=SEED)
    X_valid, y_valid = X_valid.reset_index(drop=True), y_valid.reset_index(drop=True)
    folds = list(StratifiedGroupKFold(n_splits=run["valid_folds"], shuffle=True, random_state=SEED).split(
        X_valid, y_valid, row_hash(X_valid[features]).values
    ))
    labels = y.value_counts().index.tolist()
    specs = {
        "RF_phase1": None,
        "RF_cma_es": run["best_params"]["cma_es"],
    }
    rows: list[dict] = []
    matrices: dict[str, np.ndarray] = {}
    for name, params in specs.items():
        oof = np.empty(len(y_valid), dtype=object)
        fold_scores = []
        for fold_no, (train_idx, valid_idx) in enumerate(folds, start=1):
            model, _ = fit_rf(params, run["final_trees"], X_valid.iloc[train_idx], y_valid.iloc[train_idx], features)
            pred = model.predict(X_valid.iloc[valid_idx][features])
            oof[valid_idx] = pred
            fold_scores.append(f1_score(y_valid.iloc[valid_idx], pred, average="macro", labels=labels))
            print(f"{MODEL_NAMES[name]} fold {fold_no}/{len(folds)} complete", flush=True)
        oof = oof.astype(str)
        cm = confusion_matrix(y_valid, oof, labels=labels)
        matrices[name] = cm
        row_sums = cm.sum(axis=1, keepdims=True)
        row_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100
        for suffix, values in (("counts", cm), ("row_percent", row_pct)):
            frame = pd.DataFrame(values, index=labels, columns=labels)
            frame.index.name = "true\\predicted"
            frame.to_csv(ART / f"confusion_{name}_{suffix}.csv", float_format="%.4f")
        rows.append({
            "model": name,
            "rows": len(y_valid),
            "macro_f1_fold_mean": float(np.mean(fold_scores)),
            "macro_f1_fold_std": float(np.std(fold_scores, ddof=1)),
            "oof_macro_f1_pooled": float(f1_score(y_valid, oof, average="macro", labels=labels)),
            "oof_accuracy_pooled": float(accuracy_score(y_valid, oof)),
            "fold_scores": "|".join(f"{x:.12f}" for x in fold_scores),
        })
    result = pd.DataFrame(rows)
    result.to_csv(ART / "rf_confusion_metrics.csv", index=False, encoding="utf-8-sig")

    # Heatmap color is row-normalized; annotations retain the exact OOF counts.
    save_confusion_figure(matrices, labels, result)

    metadata = {
        "source_protocol": "checkpoint2/phase4/rf_cmaes_phase4.py validation protocol",
        "validation_rows": len(y_valid),
        "folds": run["valid_folds"],
        "trees": run["final_trees"],
        "seed": SEED,
        "features": features,
        "labels": labels,
        "official_test_loaded": False,
        "note": "OOF predictions were regenerated on the existing fresh validation sample; the CMA-ES search was not rerun.",
    }
    (ART / "rf_confusion_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(result.to_string(index=False))
    print(f"Saved matrices and figure under {OUT}", flush=True)


if __name__ == "__main__":
    main()
