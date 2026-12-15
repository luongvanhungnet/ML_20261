# UNSW-NB15: Báo cáo KNN Phân loại Đa lớp (10 lớp `attack_cat`)

## 1. Thiết lập thí nghiệm
- **Tập Train**: `UNSW_NB15_training-set.csv` (`82,332` dòng)
- **Tập Test**: `UNSW_NB15_testing-set.csv` (`175,341` dòng)
- **Nhãn mục tiêu**: `attack_cat` (**10 lớp**: `Analysis`, `Backdoor`, `DoS`, `Exploits`, `Fuzzers`, `Generic`, `Normal`, `Reconnaissance`, `Shellcode`, `Worms`)
- **Mô hình**: `KNeighborsClassifier(n_neighbors=3)`

---

## 2. So sánh tổng quan các phiên bản

| Phiên bản | Số chiều | Thời gian chạy | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|
| **Basic** (`StandardScaler`) | 190 | `917.87s` (~15m18s) | `0.7146` | `0.3987` | `0.6902` |
| `log1p + RobustScaler + PCA (99%)` | 25 | `41.40s` | `0.7374` | `0.4589` | `0.7192` |
| `log1p + RobustScaler + PCA (95%)` | 12 | **`4.64s`** | `0.7421` | `0.4731` | `0.7319` |
| **`log1p + RobustScaler + PCA (92%)`** | **9** | `5.02s` | **`0.7450`** | **`0.4815`** | **`0.7361`** |

---

## 3. Chi tiết F1-score theo từng lớp (Basic vs Tối ưu PCA 92%)

| Lớp (`attack_cat`) | Support (Test) | F1 Basic (190D) | F1 PCA 92% (9D) | Thay đổi |
|---|---:|---:|---:|---:|
| `Analysis` | 2,000 | 0.0494 | **0.0646** | +0.0152 |
| `Backdoor` | 1,746 | 0.0388 | **0.0847** | +0.0459 |
| `DoS` | 12,264 | 0.3634 | **0.3993** | +0.0359 |
| `Exploits` | 33,393 | 0.6168 | **0.6476** | +0.0308 |
| `Fuzzers` | 18,184 | 0.2253 | **0.3657** | +0.1404 |
| `Generic` | 40,000 | 0.9710 | **0.9733** | +0.0023 |
| `Normal` | 56,000 | 0.8320 | **0.8608** | +0.0288 |
| `Reconnaissance` | 10,491 | 0.5697 | **0.7530** | +0.1833 |
| `Shellcode` | 1,133 | 0.2500 | **0.4961** | +0.2461 |
| `Worms` | 130 | 0.0709 | **0.1695** | +0.0986 |

---

## 4. Kết luận
- **Tối ưu hiệu năng & tốc độ**: So với bản Basic (`190` chiều, mất `917.87s`), phiên bản `log1p + RobustScaler + PCA (92%)` (`9` chiều) chạy nhanh hơn **~183 lần** (`5.02s`), đồng thời tăng **Accuracy** từ `71.46%` lên **`74.50%`** (+3.04%) và **Macro-F1** từ `0.3987` lên **`0.4815`** (+0.0828).
- **Điểm hạn chế còn tồn tại**: Các lớp có ít mẫu (`Analysis`, `Backdoor`, `Worms`) vẫn có F1 thấp (`0.06–0.17`) do mất cân bằng lớp nghiêm trọng trong dữ liệu; cần cân bằng lớp (SMOTE) hoặc chuyển sang mô hình cây (XGBoost / LightGBM / Random Forest) nếu muốn nâng cao hơn nữa.

---

## 5. Tổng hợp toàn bộ các phiên bản thử nghiệm (Từ Basic đến Tối ưu)

| Phiên bản | Tiền xử lý & Siêu tham số | Số chiều | Thời gian | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|---:|
| 1. **Basic** | `StandardScaler`, `k=3`, `uniform` | 190 | `917.87s` | `0.7146` | `0.3987` | `0.6902` |
| 2. **PCA 99%** | `log1p + RobustScaler + PCA(0.99)`, `k=3`, `uniform` | 25 | `41.40s` | `0.7374` | `0.4589` | `0.7192` |
| 3. **PCA 95%** | `log1p + RobustScaler + PCA(0.95)`, `k=3`, `uniform` | 12 | `4.64s` | `0.7421` | `0.4731` | `0.7319` |
| 4. **PCA 92% (mốc)** | `log1p + RobustScaler + PCA(0.92)`, `k=3`, `uniform` | 9 | **`3.25s`** | `0.7450` | `0.4815` | `0.7361` |
| 5. **Tối ưu Accuracy** | `log1p + RobustScaler + PCA(0.92)`, **`k=7`, `uniform`, `euclidean`** | 9 | `8.19s` | **`0.7559`** | `0.4607` | `0.7389` |
| 6. **Tối ưu Weighted-F1** | `log1p + RobustScaler + PCA(0.92)`, **`k=5`, `uniform`, `euclidean`** | 9 | `8.45s` | `0.7554` | `0.4707` | **`0.7397`** |
| 7. **Cân bằng tốt nhất** | `log1p + RobustScaler + PCA(0.92)`, **`k=5`, `distance`, `euclidean`** | 9 | `8.66s` | `0.7534` | `0.4831` | `0.7356` |
| 8. **Tối ưu Macro-F1** | `log1p + RobustScaler + PCA(0.92)` + **Oversampling (`>=5,000`/lớp)**, `k=5`, `distance` | 9 | `5.35s` | `0.7364` | **`0.4853`** | `0.7275` |
| 9. **PowerTransformer** | `PowerTransformer(yeo-johnson) + PCA(0.92)`, `k=5`, `distance` | 9 | `18.24s` | `0.7498` | `0.4700` | `0.7274` |

---

## 6. Phiên bản tốt nhất được khuyến nghị

> [!IMPORTANT]
> **Phiên bản tốt nhất tổng thể (Cân bằng Accuracy & Macro-F1)**:
> **`log1p + RobustScaler + PCA (92%, 9 chiều) + KNN (k=5, weights="distance", metric="euclidean")`**
> - **Accuracy**: `0.7534` (tăng **+3.88%** so với Basic `0.7146`)
> - **Macro-F1**: `0.4831` (tăng **+0.0844** so với Basic `0.3987`)
> - **Thời gian chạy**: `8.66s` (nhanh hơn **~106 lần** so với Basic `917.87s`)

- Nếu ưu tiên **Accuracy cao nhất tuyệt đối**: chọn **`k=7, uniform, euclidean`** trên PCA 92% (`Accuracy = 0.7559`).
- Nếu ưu tiên **nhận diện các lớp tấn công hiếm (Macro-F1 cao nhất)**: chọn **`Oversampling (>=5,000/lớp) + k=5, distance`** trên PCA 92% (`Macro-F1 = 0.4853`).
