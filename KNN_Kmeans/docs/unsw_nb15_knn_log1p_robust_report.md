# UNSW-NB15: KNN Optimization Report (`log1p` + `RobustScaler`)

## 1. Mục tiêu & Thay đổi Pipeline
So với cấu hình gốc trong [unsw_nb15_knn_kmeans_report.md](file:///D:/Documents/2026.1/ML/code/cyber_security/KNN_Kmeans/docs/unsw_nb15_knn_kmeans_report.md), thử nghiệm này giữ nguyên:
- Tập train: `UNSW_NB15_training-set.csv` (`82,332` dòng)
- Tập test: `UNSW_NB15_testing-set.csv` (`175,341` dòng)
- Mô hình: `KNeighborsClassifier(n_neighbors=3)`
- 3 đặc trưng phân loại (`proto`, `service`, `state`): `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`

**Điểm thay đổi ở 39 đặc trưng số**:
- Trước: `SimpleImputer(median)` + `StandardScaler`
- Mới: `SimpleImputer(median)` + `np.log1p(np.clip(X, 0, None))` + `RobustScaler`

---

## 2. Kết quả trên tập Test (`175,341` dòng, `k=3`)

| Chỉ số | Bản gốc (`StandardScaler`) | Mới (`log1p` + `RobustScaler`) | Thay đổi |
|---|---:|---:|---:|
| **Accuracy** | `0.8772` | **`0.8943`** | **+0.0171** (+1.71%) |
| **Precision (Attack)** | `0.9769` | **`0.9822`** | **+0.0053** |
| **Recall (Attack)** | `0.8394` | **`0.8603`** | **+0.0209** (+2.09%) |
| **F1-score (Attack)** | `0.9030` | **`0.9172`** | **+0.0142** |
| **Macro-F1** | `0.8679` | **`0.8855`** | **+0.0176** |
| **False Positive** | `2,369` | **`1,861`** | Giảm `508` ca |
| **False Negative** | `19,162` | **`16,673`** | Giảm `2,489` ca |

### Confusion Matrix (`[Normal, Attack]`)
- **True Normal**: `54,139` | **False Positive**: `1,861`
- **False Negative**: `16,673` | **True Attack**: `102,668`
- **Thời gian thực thi**: `721.57s`

---

## 3. Kết luận
Áp dụng `np.log1p` để nén phân phối lệch phải kết hợp `RobustScaler` giúp cải thiện toàn diện hiệu năng của KNN (`k=3`) trên tập test, nâng Accuracy từ `87.72%` lên **`89.43%`**, đồng thời giảm được `2,489` ca bỏ sót tấn công (False Negative) và `508` ca báo nhầm (False Positive).

---

## 4. Tối ưu tiếp theo với PCA (`n_components=0.95`)
Khi thêm bước **`PCA(n_components=0.95)`** (giữ lại 95% phương sai) sau bước `log1p` + `RobustScaler` + `OneHotEncoder`:
- **Số chiều đầu vào**: giảm từ `190` chiều xuống còn **`12` chiều**
- **Thời gian thực thi**: **`3.32s`** (nhanh hơn ~217 lần so với `721.57s` ở 190 chiều)

| Chỉ số | Bản gốc (`StandardScaler`) | `log1p` + `RobustScaler` | `log1p` + `RobustScaler` + **PCA (12D)** |
|---|---:|---:|---:|
| **Accuracy** | `0.8772` | `0.8943` | **`0.8990`** |
| **Precision (Attack)** | `0.9769` | **`0.9822`** | `0.9759` |
| **Recall (Attack)** | `0.8394` | `0.8603` | **`0.8732`** |
| **F1-score (Attack)** | `0.9030` | `0.9172` | **`0.9217`** |
| **Macro-F1** | `0.8679` | `0.8855` | **`0.8898`** |
| **False Positive** | `2,369` | **`1,861`** | `2,577` |
| **False Negative** | `19,162` | `16,673` | **`15,132`** |

### Confusion Matrix (`[Normal, Attack]`)
- **True Normal**: `53,423` | **False Positive**: `2,577`
- **False Negative**: `15,132` | **True Attack**: `104,209`

**Nhận xét**: PCA giúp loại bỏ nhiễu từ không gian 190 chiều, nâng **Accuracy** lên **`89.90%`**, **Recall (Attack)** lên **`87.32%`** (giảm thêm `1,541` ca bỏ sót tấn công so với khi chưa dùng PCA), đồng thời rút ngắn thời gian chạy xuống chỉ còn `3.32` giây.
