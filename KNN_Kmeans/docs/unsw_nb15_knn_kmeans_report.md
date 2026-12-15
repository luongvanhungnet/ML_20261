# UNSW-NB15: KNN & KMeans Experiment Report

## 1. Dataset & Preprocessing
- **Source**: `dataset/unsw_nb15/` (`UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv`)
- **Samples**: 82,332 training rows; 175,341 testing rows
- **Features**: 42 raw input features (39 numeric, 3 categorical: `proto`, `service`, `state`), excluding `id`, `attack_cat`, and `label`.
- **Pipeline**:
  - Numeric: median imputation + `StandardScaler`
  - Categorical: most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`
  - Total encoded features: **190**

---

## 2. K-Nearest Neighbors (KNN) — Binary Classification (`label`)
A stratified 80/20 split of `UNSW_NB15_training-set.csv` was used to select `k` from `{3, 5, 7, 11}`:

| `k` | Val Accuracy | Val F1 | Elapsed (s) |
|---:|---:|---:|---:|
| **3** | 0.9303 | **0.9356** | 15.04 |
| 5 | 0.9308 | 0.9355 | 15.27 |
| 7 | 0.9307 | 0.9352 | 14.75 |
| 11 | 0.9302 | 0.9345 | 15.26 |

### Official Test Set Evaluation (`k=3`, 175,341 rows)
- **Accuracy**: `0.8772`
- **Precision (Attack)**: `0.9769`
- **Recall (Attack)**: `0.8394`
- **F1-score (Attack)**: `0.9030`
- **Macro-F1**: `0.8679`
- **Confusion Matrix** (`[Normal, Attack]`):
  - True Normal: `53,631` | False Positive: `2,369`
  - False Negative: `19,162` | True Attack: `100,179`

**Takeaway**: KNN achieves strong precision (`97.69%`) on attacks and `87.72%` overall accuracy on the unseen test set, with most errors being false negatives (`19,162` attacks predicted as normal).

---

## 3. K-Means Clustering (`k = 2..6`, Unsupervised)
Fitted on the 82,332 preprocessed training rows (`n_init=10`, `random_state=42`) without labels. Silhouette was computed on a 10,000-row random sample; ARI and Homogeneity were evaluated against `label` on the test set.

| `k` | Inertia | Silhouette (10k) | Calinski-Harabasz | Test ARI vs `label` | Test Homogeneity | Elapsed (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2,704,643.38 | 0.2991 | 19,876.69 | **0.1097** | 0.0832 | 4.85 |
| 3 | 2,370,971.05 | 0.3044 | 17,130.03 | 0.0239 | 0.1365 | 2.61 |
| 4 | 2,166,611.94 | 0.3112 | 15,085.47 | 0.0240 | 0.1370 | 2.82 |
| 5 | 2,005,406.47 | 0.3193 | 13,877.92 | 0.0375 | **0.1712** | 3.30 |
| **6** | 1,891,178.66 | **0.3199** | 12,767.28 | 0.0249 | 0.1374 | 4.07 |

**Takeaway**: Silhouette peaks slightly at `k=6` (`0.3199`), while `k=2` has the highest Calinski-Harabasz index (`19,876.69`) and highest ARI (`0.1097`) against binary `label`. Overall low ARI/homogeneity indicates that unsupervised Euclidean clusters in the 190-D encoded space do not align cleanly with the binary attack/normal boundary, unlike supervised KNN.
