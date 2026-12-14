"""Nonlinear representation of the 42 UNSW-NB15 inputs for a linear SVM."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, OrdinalEncoder
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from SVM.optimize_svm import OUT as PREVIOUS, validation_split
from SVM.unsw_svm import CAT_COLS, RESULTS, SEED, TARGET, evaluate, load_data
from SVM.leaf_encoder import LeafEncoder

OUT = Path(__file__).resolve().parent / "results_v2"
FOCUS = ("Analysis", "Backdoor")
GRID = [(0.003, alpha) for alpha in (0.0, 0.4, 0.7)] + [(0.0005, 0.0), (0.015, 0.0)]


def representation():
    direct = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)],
        remainder=make_pipeline(FunctionTransformer(np.log1p), MinMaxScaler()),
    )
    tree_input = ColumnTransformer(
        [("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS)],
        remainder="passthrough",
    )
    trees = RandomForestClassifier(
        n_estimators=80, min_samples_leaf=10, max_depth=18, class_weight="balanced_subsample",
        n_jobs=4, random_state=SEED,
    )
    leaves = make_pipeline(tree_input, LeafEncoder(trees), OneHotEncoder(handle_unknown="ignore"))
    return FeatureUnion([("direct", direct), ("leaves", leaves)])


def train_svm(z, y, c, alpha):
    weights = compute_sample_weight("balanced", y) ** alpha
    model = LinearSVC(C=c, dual=True, tol=1e-3, max_iter=3000, random_state=SEED)
    model.fit(z, y, sample_weight=weights)
    if model.n_iter_ >= model.max_iter:
        raise RuntimeError("SVM did not converge")
    return model


def search(x, y):
    train, valid = validation_split(x, y)
    encoder = representation()
    z = encoder.fit_transform(x.iloc[train], y.iloc[train])
    zv = encoder.transform(x.iloc[valid])
    print("Grouped training and validation:", z.shape, zv.shape, flush=True)
    scores = []
    for c, alpha in GRID:
        svm = train_svm(z, y.iloc[train], c, alpha)
        margins = svm.decision_function(zv)
        pred = svm.classes_[margins.argmax(axis=1)]
        f1 = f1_score(y.iloc[valid], pred, average=None, labels=svm.classes_)
        print(c, alpha, svm.n_iter_, f1.mean(), f1, flush=True)
        scores.append(margins)
    return np.array(scores), valid, svm.classes_.astype(str)


def per_label(truth, pred, size):
    hits = np.bincount(truth[truth == pred], minlength=size)
    counts = np.bincount(truth, minlength=size) + np.bincount(pred, minlength=size)
    return 2 * hits / np.maximum(counts, 1)


def objective(f1, focus):
    # Each priority class contributes 18%, each other class contributes 8%.
    return 0.8 * f1.mean() + 0.2 * f1[focus].mean()


def fit_offsets(scores, truth, focus):
    """Coordinate search for additive shifts in one-vs-rest SVM margins."""
    k = scores.shape[1]
    offsets = np.zeros(k)
    for step, limit in [(0.1, 0.6), (0.025, 0.1)]:
        for j in range(k):
            other = scores + offsets
            other[:, j] = -np.inf
            runner = other.argmax(axis=1)
            gap = other.max(axis=1) - scores[:, j]

            def quality(value):
                pred = np.where(value > gap, j, runner)
                return objective(per_label(truth, pred, k), focus), -abs(value)

            choices = offsets[j] + np.arange(-round(limit / step), round(limit / step) + 1) * step
            offsets[j] = max(choices, key=quality)
    return offsets


def select(x, y, margins, valid, classes):
    focus = np.flatnonzero(np.isin(classes, FOCUS))
    truth = pd.Index(classes).get_indexer(y.iloc[valid])
    groups = pd.util.hash_pandas_object(x.iloc[valid], index=False).to_numpy()
    folds = list(GroupKFold(4, shuffle=True, random_state=SEED).split(truth, groups=groups))
    rows = []
    for i, (c, alpha) in enumerate(GRID):
        scores = margins[i]
        calibrated = np.empty_like(truth)
        for fit, check in folds:
            offsets = fit_offsets(scores[fit], truth[fit], focus)
            calibrated[check] = (scores[check] + offsets).argmax(axis=1)
        for shifted, pred in [(False, scores.argmax(axis=1)), (True, calibrated)]:
            f1 = per_label(truth, pred, len(classes))
            rows.append(dict(C=c, alpha=alpha, offsets=shifted, macro_f1=f1.mean(),
                             accuracy=(pred == truth).mean(), objective=objective(f1, focus),
                             **dict(zip(classes, f1))))
    report = pd.DataFrame(rows).sort_values("objective", ascending=False)
    report.to_csv(OUT / "validation.csv", index=False)
    print(report.round(4).to_string(index=False), flush=True)
    winner = report.iloc[0].to_dict()
    chosen = GRID.index((winner["C"], winner["alpha"]))
    offsets = (fit_offsets(margins[chosen], truth, focus)
               if winner["offsets"] else np.zeros(len(classes)))
    return winner, offsets


def fit_final(x, y, classes, winner, offsets):
    encoder = representation()
    z = encoder.fit_transform(x, y)
    svm = train_svm(z, y, winner["C"], winner["alpha"])
    if not np.array_equal(svm.classes_, classes):
        raise ValueError("Class order changed between validation and refit.")
    # Apply the shifts once, including when calling predict on the saved model.
    svm.intercept_ += offsets
    return Pipeline([("encoder", encoder), ("svm", svm)])


def save(model, xt, yt, info, winner, offsets, validation_size):
    versions = {"baseline": RESULTS, "v1": PREVIOUS}
    previous = {name: json.loads((path / "summary.json").read_text(encoding="utf-8"))
                for name, path in versions.items()}
    features = model.feature_names_in_.tolist()
    for run in previous.values():
        if run["split"] != info or run["features"] != features or run["target"] != TARGET:
            raise ValueError("The input columns, target and split must match the previous runs.")
    metrics, per_class, matrix = evaluate(model, xt, yt)
    svm = model.named_steps["svm"]
    summary = {
        "target": TARGET,
        "split": info,
        "features": features,
        "encoded_features": svm.n_features_in_,
        "model": "LinearSVC with direct inputs and one-hot random forest leaves",
        "parameters": svm.get_params(),
        "weight_exponent": winner["alpha"],
        "iterations": int(svm.n_iter_),
        "margin_offsets": dict(zip(svm.classes_.tolist(), offsets.tolist())),
        "validation": {
            "method": "V1 grouped holdout, 4-fold grouped cross-fitting for margin offsets",
            "selection": "0.8 * macro F1 + 0.2 * mean F1 of Analysis and Backdoor",
            "seed": SEED, "validation_rows": validation_size,
            "fit_rows": info["train_rows"] - validation_size, "best": winner,
        },
        "test": metrics,
    }
    scores = pd.DataFrame({name: data["test"] for name, data in previous.items()})
    scores["v2"] = pd.Series(metrics)
    by_class = pd.DataFrame({
        name: pd.read_csv(path / "per_class.csv", index_col=TARGET)["f1-score"]
        for name, path in versions.items()
    })
    by_class["v2"] = per_class["f1-score"]
    for frame, name in [(scores, "comparison"), (by_class, "f1_by_class")]:
        frame["delta_v2_v1"] = frame["v2"] - frame["v1"]
        frame.to_csv(OUT / f"{name}.csv", index_label=frame.index.name or "metric")
        print(frame.to_string())
    per_class.to_csv(OUT / "per_class.csv")
    matrix.to_csv(OUT / "confusion_matrix.csv")
    joblib.dump(model, OUT / "linear_svm.joblib", compress=3)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    x, y, xt, yt, info = load_data()
    margins, valid, classes = search(x, y)
    winner, offsets = select(x, y, margins, valid, classes)
    model = fit_final(x, y, classes, winner, offsets)
    save(model, xt, yt, info, winner, offsets, len(valid))


if __name__ == "__main__":
    main()
