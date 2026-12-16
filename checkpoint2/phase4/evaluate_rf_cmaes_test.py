"""One-time final evaluation of RF baseline and the saved CMA-ES RF on official test.

This script does not tune hyperparameters. It fits each fixed configuration on
the complete official training partition, evaluates once on the official test
partition, and writes metrics/confusion matrices for the report.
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
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checkpoint2"))
sys.path.insert(0, str(ROOT / "checkpoint2" / "phase4"))

from data_unsw import SEED, TTL_COLS, load_test, load_train  # noqa: E402
from rf_cmaes_phase4 import fit_rf  # noqa: E402

PHASE4 = ROOT / "checkpoint2" / "phase4"
ART = ROOT / "report" / "artifacts"
FIG = ROOT / "report" / "figures" / "models"
MODEL_NAMES = {"RF_phase1": "RF baseline", "RF_cma_es": "RF + CMA-ES"}
SHORT_LABELS = ["Normal", "Generic", "Expl.", "Fuzz.", "DoS", "Recon.", "Anal.", "Backd.", "Shell.", "Worms"]


def save_test_confusion_figure(matrices: dict[str, np.ndarray], metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.3), constrained_layout=True)
    cmap = sns.color_palette("Blues", as_cmap=True)
    for ax, name in zip(axes, ("RF_phase1", "RF_cma_es")):
        cm = matrices[name]
        row_pct = cm / cm.sum(axis=1, keepdims=True) * 100
        annot = np.asarray([[f"{v:,}" if v else "" for v in row] for row in cm])
        sns.heatmap(
            row_pct, annot=annot, fmt="", cmap=cmap, vmin=0, vmax=100, square=True,
            linewidths=.35, linecolor="white", xticklabels=SHORT_LABELS, yticklabels=SHORT_LABELS,
            cbar=(name == "RF_cma_es"),
            cbar_kws={"label": "True-class share (%)"} if name == "RF_cma_es" else None,
            annot_kws={"fontsize": 7}, ax=ax,
        )
        score = metrics.loc[metrics.model == name, "macro_f1"].iloc[0]
        ax.set_title(f"{MODEL_NAMES[name]}\nOfficial-test Macro-F1 = {score:.4f}",
                     fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.tick_params(axis="x", labelrotation=55, labelsize=7)
        ax.tick_params(axis="y", labelrotation=0, labelsize=7)
    fig.suptitle(
        "Final Confusion Matrices: Official 82,332-Row Test Set\n"
        "Cell color: row-normalized (%); annotations: counts",
        fontsize=12, fontweight="bold",
    )
    fig.savefig(FIG / "rf_baseline_vs_cmaes_official_test.pdf", bbox_inches="tight")
    fig.savefig(FIG / "rf_baseline_vs_cmaes_official_test.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ART.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["--plot-only"]:
        metrics = pd.read_csv(ART / "rf_official_test_metrics.csv")
        matrices = {
            name: pd.read_csv(ART / f"confusion_{name}_official_test_counts.csv", index_col=0).to_numpy()
            for name in ("RF_phase1", "RF_cma_es")
        }
        save_test_confusion_figure(matrices, metrics)
        print(f"Rendered test confusion figure under {FIG}", flush=True)
        return
    run = json.loads((PHASE4 / "run_info.json").read_text(encoding="utf-8"))
    X_train, y_train = load_train()
    X_test, y_test = load_test()
    features = [col for col in X_train.columns if col not in TTL_COLS]
    labels = y_train.value_counts().index.tolist()
    params_by_model = {
        "RF_phase1": None,
        "RF_cma_es": run["best_params"]["cma_es"],
    }
    matrices: dict[str, np.ndarray] = {}
    metric_rows: list[dict] = []
    per_class_frames = []

    for name, params in params_by_model.items():
        print(f"Fitting {MODEL_NAMES[name]} on {len(y_train):,} official training rows...", flush=True)
        model, fit_seconds = fit_rf(params, run["final_trees"], X_train, y_train, features)
        pred = model.predict(X_test[features])
        cm = confusion_matrix(y_test, pred, labels=labels)
        matrices[name] = cm
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, pred, labels=labels, zero_division=0
        )
        per_class_frames.append(pd.DataFrame({
            "model": name, "class": labels, "precision": precision, "recall": recall,
            "f1": f1, "support": support,
        }))
        metric_rows.append({
            "model": name,
            "train_rows": len(y_train),
            "test_rows": len(y_test),
            "features": len(features),
            "trees": run["final_trees"],
            "macro_f1": f1_score(y_test, pred, average="macro", labels=labels),
            "accuracy": accuracy_score(y_test, pred),
            "balanced_accuracy": balanced_accuracy_score(y_test, pred),
            "fit_seconds": fit_seconds,
        })
        for suffix, values in (
            ("counts", cm),
            ("row_percent", cm / cm.sum(axis=1, keepdims=True) * 100),
        ):
            pd.DataFrame(values, index=labels, columns=labels).rename_axis("true\\predicted").to_csv(
                ART / f"confusion_{name}_official_test_{suffix}.csv", float_format="%.4f"
            )
        print(f"Completed {MODEL_NAMES[name]}: test Macro-F1={metric_rows[-1]['macro_f1']:.6f}", flush=True)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(ART / "rf_official_test_metrics.csv", index=False, encoding="utf-8-sig")
    per_class = pd.concat(per_class_frames, ignore_index=True)
    per_class.to_csv(ART / "rf_official_test_per_class.csv", index=False, encoding="utf-8-sig")

    save_test_confusion_figure(matrices, metrics)

    metadata = {
        "protocol": "final one-time evaluation after hyperparameter selection",
        "official_test_loaded": True,
        "train_file": "UNSW_NB15_testing-set.csv",
        "train_rows": len(y_train),
        "test_file": "UNSW_NB15_training-set.csv",
        "test_rows": len(y_test),
        "features": features,
        "trees": run["final_trees"],
        "seed": SEED,
        "cma_es_params": run["best_params"]["cma_es"],
        "test_used_for_tuning": False,
    }
    (ART / "rf_official_test_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(metrics.to_string(index=False), flush=True)
    print(f"Saved final test metrics and confusion matrices under {ART}", flush=True)


if __name__ == "__main__":
    main()
