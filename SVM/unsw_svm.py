"""Linear SVM baseline for UNSW-NB15. Run from the repository root with python -m SVM.unsw_svm."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from checkpoint2.data_unsw import CAT_COLS, DATA_DIR, SEED, TARGET, load_raw, split_xy

RESULTS = Path(__file__).resolve().parent / "results"


def load_data(data_dir=DATA_DIR):
    train, test, info = load_raw(data_dir)
    if not info["matches_official_sizes"]:
        raise ValueError(f"Unexpected UNSW-NB15 split sizes: {info}")
    x_train, y_train = split_xy(train)
    x_test, y_test = split_xy(test)
    if x_train.shape[1] != 42 or not x_train.columns.equals(x_test.columns):
        raise ValueError("Expected the same 42 input features in both files.")
    return x_train, y_train, x_test, y_test, info


def build_pipeline():
    # Keep every category and scale all remaining (numeric) features.
    prep = ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)],
        remainder=StandardScaler(),
    )
    return Pipeline([
        ("prep", prep),
        ("svm", LinearSVC(random_state=SEED)),
    ])


def evaluate(model, x_test, y_test):
    predicted = model.predict(x_test)
    labels = model.classes_
    report = classification_report(
        y_test, predicted, labels=labels, output_dict=True, zero_division=0
    )
    per_class = pd.DataFrame([report[label] for label in labels], index=labels)
    per_class.index.name = TARGET
    per_class["support"] = per_class["support"].astype(int)
    matrix = pd.DataFrame(
        confusion_matrix(y_test, predicted, labels=labels), index=labels, columns=labels
    )
    matrix.index.name = "actual"
    metrics = {
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }
    return metrics, per_class, matrix


def main():
    x_train, y_train, x_test, y_test, info = load_data()
    print(f"Training on {x_train.shape} with {y_train.nunique()} classes", flush=True)
    model = build_pipeline()
    model.fit(x_train, y_train)
    metrics, per_class, matrix = evaluate(model, x_test, y_test)
    svm = model.named_steps["svm"]
    summary = {
        "target": TARGET,
        "split": info,
        "features": x_train.columns.tolist(),
        "encoded_features": svm.n_features_in_,
        "model": "LinearSVC",
        "parameters": svm.get_params(),
        "iterations": int(svm.n_iter_),
        "iteration_limit_reached": bool(svm.n_iter_ >= svm.max_iter),
        "test": metrics,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    per_class.to_csv(RESULTS / "per_class.csv")
    matrix.to_csv(RESULTS / "confusion_matrix.csv")
    joblib.dump(model, RESULTS / "linear_svm.joblib")
    print(per_class.to_string())
    print(metrics)


if __name__ == "__main__":
    main()
