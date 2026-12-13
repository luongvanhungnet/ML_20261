"""Tune a linear SVM on grouped training data and evaluate the winner once."""

import json
import warnings
from itertools import product
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, MinMaxScaler, OneHotEncoder
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from SVM.unsw_svm import CAT_COLS, RESULTS, SEED, TARGET, evaluate, load_data

OUT = RESULTS.parent / "results_optimized"
GRID = list(product([0.01, 0.1], [0.0, 0.5, 1.0]))


def preprocessor(x):
    # One-hot discrete values (including TTL). Keep continuous values and also
    # encode their intervals so a linear classifier can learn non-monotone effects.
    distinct = x.nunique()
    discrete = [col for col in x if col in CAT_COLS or distinct[col] <= 64]
    continuous = [col for col in x if col not in discrete]
    return ColumnTransformer([
        ("discrete", OneHotEncoder(handle_unknown="ignore"), discrete),
        ("continuous", make_pipeline(FunctionTransformer(np.log1p), MinMaxScaler()), continuous),
        ("intervals", KBinsDiscretizer(n_bins=64, strategy="quantile", encode="onehot",
                                       subsample=None, random_state=SEED), continuous),
    ])


def fit_prep(prep, x):
    with warnings.catch_warnings():
        # Repeated quantiles yield fewer distinct intervals for tied values.
        warnings.filterwarnings("ignore", message="Bins whose width are too small.*", category=UserWarning)
        return prep.fit_transform(x)


def fit_svm(x, y, c, alpha):
    weights = compute_sample_weight("balanced", y) ** alpha
    svm = LinearSVC(C=c, dual=False, random_state=SEED, max_iter=3000)
    return svm.fit(x, y, sample_weight=weights)


def validation_split(x, y):
    # Equal input vectors must stay together even when their labels disagree.
    groups = pd.util.hash_pandas_object(x, index=False).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, valid = next(splitter.split(x, y, groups))
    if np.intersect1d(groups[train], groups[valid]).size or set(y.iloc[valid]) != set(y):
        raise ValueError("Validation must cover all classes without overlapping training groups.")
    return train, valid


def score_candidate(x, y, xv, yv, c, alpha):
    start = perf_counter()
    model = fit_svm(x, y, c, alpha)
    pred = model.predict(xv)
    return dict(C=c, alpha=alpha, macro_f1=f1_score(yv, pred, average="macro"),
                accuracy=accuracy_score(yv, pred), iterations=int(model.n_iter_),
                converged=bool(model.n_iter_ < model.max_iter),
                seconds=round(perf_counter() - start, 2))


def tune(x, y):
    train, valid = validation_split(x, y)
    prep = preprocessor(x.iloc[train])
    xt = fit_prep(prep, x.iloc[train])
    xv = prep.transform(x.iloc[valid])
    print("Fit / validation shapes:", xt.shape, xv.shape, flush=True)
    rows = []
    jobs = (joblib.delayed(score_candidate)(xt, y.iloc[train], xv, y.iloc[valid], c, alpha)
            for c, alpha in GRID)
    for row in joblib.Parallel(n_jobs=3, return_as="generator_unordered")(jobs):
        print(row, flush=True)
        rows.append(row)
        pd.DataFrame(rows).sort_values(["C", "alpha"]).to_csv(OUT / "validation.csv", index=False)
    best = max((r for r in rows if r["converged"]),
               key=lambda r: (r["macro_f1"], r["accuracy"], -r["C"], -r["alpha"]))
    return best, {"fit_rows": len(train), "validation_rows": len(valid)}


def refit(x, y, best):
    prep = preprocessor(x)
    encoded = fit_prep(prep, x)
    svm = fit_svm(encoded, y, best["C"], best["alpha"])
    if svm.n_iter_ >= svm.max_iter:
        raise RuntimeError("Full training reached max_iter. Check convergence before testing.")
    return Pipeline([("prep", prep), ("svm", svm)])


def save_results(model, x_test, y_test, info, best, split):
    baseline = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    features = model.feature_names_in_.tolist()
    if baseline["split"] != info or baseline["features"] != features or baseline["target"] != TARGET:
        raise ValueError("The baseline and tuned model must use the same features, target and split.")
    metrics, per_class, matrix = evaluate(model, x_test, y_test)
    svm = model.named_steps["svm"]
    summary = {
        "target": TARGET,
        "split": info,
        "features": features,
        "encoded_features": svm.n_features_in_,
        "model": "LinearSVC",
        "parameters": svm.get_params(),
        "weight_exponent": best["alpha"],
        "iterations": int(svm.n_iter_),
        "iteration_limit_reached": bool(svm.n_iter_ >= svm.max_iter),
        "validation": {
            "method": "First split of StratifiedGroupKFold(5), grouped by all 42 input features",
            "seed": SEED, **split, "best": best,
        },
        "test": metrics,
    }
    scores = pd.DataFrame({"baseline": baseline["test"], "optimized": metrics})
    scores["delta"] = scores["optimized"] - scores["baseline"]
    scores.to_csv(OUT / "comparison.csv", index_label="metric")
    per_class.to_csv(OUT / "per_class.csv")
    matrix.to_csv(OUT / "confusion_matrix.csv")
    joblib.dump(model, OUT / "linear_svm.joblib")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(scores.to_string())
    print(per_class.to_string())


def main():
    OUT.mkdir(exist_ok=True)
    x, y, x_test, y_test, info = load_data()
    best, split = tune(x, y)
    print("Refitting on all training rows:", best, flush=True)
    model = refit(x, y, best)
    save_results(model, x_test, y_test, info, best, split)


if __name__ == "__main__":
    main()
