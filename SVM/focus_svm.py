"""Fit the V3 decision thresholds on grouped training predictions only."""

import json
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from SVM.focus_model import FOCUS, FocusSVM, decide
from SVM.optimize_svm import OUT as V1, refit, validation_split
from SVM.svm_v2 import OUT as V2, per_label, representation, train_svm
from SVM.unsw_svm import RESULTS, SEED, TARGET, evaluate, load_data

OUT = V2.parent / "results_v3"


def conflict_f1(truth, pred, conflicts, focus):
    # Stress test: count only conflicting positives but retain every false positive.
    scores = []
    for j in focus:
        hits = ((truth == j) & (pred == j) & conflicts).sum()
        fp = ((truth != j) & (pred == j)).sum()
        positives = ((truth == j) & conflicts).sum()
        scores.append(2 * hits / max(1, hits + positives + fp))
    return np.array(scores)


def validation_margins(x, y, runs):
    train, valid = validation_split(x, y)
    first = refit(x.iloc[train], y.iloc[train], runs["v1"]["validation"]["best"])
    best = runs["v2"]["validation"]["best"]
    encoder = representation()
    z = encoder.fit_transform(x.iloc[train], y.iloc[train])
    second = train_svm(z, y.iloc[train], best["C"], best["alpha"])
    xv = x.iloc[valid]
    return first.decision_function(xv), second.decision_function(encoder.transform(xv)), valid


def select(x, y, v1, raw, valid, classes, shifts):
    truth = pd.Index(classes).get_indexer(y.iloc[valid])
    groups = pd.util.hash_pandas_object(x.iloc[valid], index=False).to_numpy()
    conflicts = pd.Series(truth).groupby(groups).transform("nunique").to_numpy() > 1
    focus = pd.Index(classes).get_indexer(FOCUS)
    grid = list(product([-1.0, -0.8, -0.7, -0.65], [-0.91, -0.90, -0.89, -0.88, -0.87, -0.86]))
    predictions = [decide(v1, raw, classes, shifts, pair) for pair in grid]

    def metrics(pred, rows):
        f1 = per_label(truth[rows], pred[rows], len(classes))
        stress = conflict_f1(truth[rows], pred[rows], conflicts[rows], focus)
        return dict(macro_f1=f1.mean(), Analysis=f1[focus[0]], Backdoor=f1[focus[1]],
                    stress_analysis=stress[0], stress_backdoor=stress[1],
                    score=0.5 * (f1.mean() + stress.min()))

    # Cross-fit the two gates. V1 and V2 were previously selected on this holdout.
    cross = np.empty_like(truth)
    folds = GroupKFold(4, shuffle=True, random_state=SEED)
    for fit, check in folds.split(truth, groups=groups):
        best = max(predictions, key=lambda pred: metrics(pred, fit)["score"])
        cross[check] = best[check]
    rows = [dict(v1_gate=a, v2_gate=b, **metrics(pred, slice(None)))
            for (a, b), pred in zip(grid, predictions)]
    pd.DataFrame(rows).to_csv(OUT / "validation.csv", index=False)
    return grid[np.argmax([row["score"] for row in rows])], metrics(cross, slice(None))


def finish(x, y, xt, yt, info, runs, margins):
    OUT.mkdir(exist_ok=True)
    for run in runs.values():
        if run["split"] != info or run["features"] != list(x) or run["target"] != TARGET:
            raise ValueError("Mismatched inputs or train/test split")
    v1, v2 = [joblib.load(path / "linear_svm.joblib") for path in (V1, V2)]
    shifts = np.array([runs["v2"]["margin_offsets"][label] for label in v2.classes_])
    gates, validation = select(x, y, *margins, v2.classes_, shifts)
    print("Selected gates:", gates, validation, flush=True)
    model = FocusSVM(v1, v2, shifts, gates)
    metrics, pc, cm = evaluate(model, xt, yt)
    summary = dict(target=TARGET, features=list(x), split=info, model="V1 and V2 LinearSVC",
                   gates=dict(v1=gates[0], v2=gates[1]), validation=validation, test=metrics)
    scores = pd.DataFrame({name: run["test"] for name, run in runs.items()})
    classes = pd.DataFrame({key: pd.read_csv(folder / "per_class.csv", index_col=TARGET)["f1-score"]
                            for key, folder in FOLDERS.items()})
    scores["v3"] = pd.Series(metrics)
    classes["v3"] = pc["f1-score"]
    for frame, name in [(scores, "comparison"), (classes, "f1_by_class")]:
        frame["delta_v3_v1"] = frame["v3"] - frame["v1"]
        frame.to_csv(OUT / f"{name}.csv", index_label=frame.index.name or "metric")
        print(frame.to_string())
    pc.to_csv(OUT / "per_class.csv")
    cm.to_csv(OUT / "confusion_matrix.csv")
    joblib.dump(model, OUT / "focus_svm.joblib", compress=3)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


FOLDERS = {"baseline": RESULTS, "v1": V1, "v2": V2}


def main():
    runs = {key: json.loads((p / "summary.json").read_text(encoding="utf-8")) for key, p in FOLDERS.items()}
    x, y, xt, yt, info = load_data()
    finish(x, y, xt, yt, info, runs, validation_margins(x, y, runs))


if __name__ == "__main__":
    main()
