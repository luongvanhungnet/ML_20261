import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    classification_report,
    confusion_matrix,
    f1_score,
    homogeneity_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    train_path = root / "dataset" / "unsw_nb15" / "UNSW_NB15_training-set.csv"
    test_path = root / "dataset" / "unsw_nb15" / "UNSW_NB15_testing-set.csv"
    report_json_path = root / "ml" / "reports" / "unsw_nb15_knn_kmeans.json"
    report_json_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    drop_cols = ["id", "attack_cat", "label"]
    feature_cols = [c for c in train_df.columns if c not in drop_cols]
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(train_df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    X_train_full = train_df[feature_cols]
    y_train_full = train_df["label"].to_numpy()
    X_test = test_df[feature_cols]
    y_test = test_df["label"].to_numpy()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    # Validation split from training set for selecting KNN k
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.2,
        random_state=42,
        stratify=y_train_full,
    )

    X_tr_proc = preprocessor.fit_transform(X_tr)
    X_val_proc = preprocessor.transform(X_val)

    knn_val_results = []
    best_k = 5
    best_val_f1 = -1.0
    for k in [3, 5, 7, 11]:
        t_k = time.perf_counter()
        knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
        knn.fit(X_tr_proc, y_tr)
        val_pred = knn.predict(X_val_proc)
        val_acc = float(accuracy_score(y_val, val_pred))
        val_f1 = float(f1_score(y_val, val_pred))
        knn_val_results.append(
            {
                "k": k,
                "val_accuracy": round(val_acc, 4),
                "val_f1": round(val_f1, 4),
                "elapsed_sec": round(time.perf_counter() - t_k, 2),
            }
        )
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_k = k

    # Fit preprocessor and best KNN on full training set, evaluate on official test set
    X_train_proc = preprocessor.fit_transform(X_train_full)
    X_test_proc = preprocessor.transform(X_test)

    t_knn_test = time.perf_counter()
    best_knn = KNeighborsClassifier(n_neighbors=best_k, n_jobs=-1)
    best_knn.fit(X_train_proc, y_train_full)
    y_test_pred = best_knn.predict(X_test_proc)
    knn_test_time = time.perf_counter() - t_knn_test

    knn_test_metrics = {
        "best_k": best_k,
        "accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
        "precision": round(float(precision_score(y_test, y_test_pred)), 4),
        "recall": round(float(recall_score(y_test, y_test_pred)), 4),
        "f1": round(float(f1_score(y_test, y_test_pred)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_test_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_test_pred, target_names=["Normal (0)", "Attack (1)"], output_dict=True
        ),
        "elapsed_sec": round(knn_test_time, 2),
    }

    # KMeans clustering on preprocessed training features
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(X_train_proc.shape[0], size=10000, replace=False)
    X_train_sample = X_train_proc[sample_idx]

    kmeans_results = []
    best_cluster_k = 2
    best_sil = -1.0
    for k in [2, 3, 4, 5, 6]:
        t_km = time.perf_counter()
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        train_clusters = km.fit_predict(X_train_proc)
        sil = float(silhouette_score(X_train_sample, train_clusters[sample_idx]))
        ch = float(calinski_harabasz_score(X_train_proc, train_clusters))
        test_clusters = km.predict(X_test_proc)
        ari_test = float(adjusted_rand_score(y_test, test_clusters))
        hom_test = float(homogeneity_score(y_test, test_clusters))
        kmeans_results.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette_sample_10k": round(sil, 4),
                "calinski_harabasz": round(ch, 2),
                "test_ari_vs_label": round(ari_test, 4),
                "test_homogeneity_vs_label": round(hom_test, 4),
                "elapsed_sec": round(time.perf_counter() - t_km, 2),
            }
        )
        if sil > best_sil:
            best_sil = sil
            best_cluster_k = k

    summary = {
        "dataset": {
            "train_rows": int(train_df.shape[0]),
            "test_rows": int(test_df.shape[0]),
            "raw_features": len(feature_cols),
            "numeric_features": len(num_cols),
            "categorical_features": len(cat_cols),
            "encoded_features": int(X_train_proc.shape[1]),
        },
        "knn": {
            "validation": knn_val_results,
            "test": knn_test_metrics,
        },
        "kmeans": {
            "best_k_by_silhouette": best_cluster_k,
            "runs": kmeans_results,
        },
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    report_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
