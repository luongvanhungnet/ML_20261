# Checkpoint 2 – Giai đoạn 2: HistGradientBoosting tinh chỉnh trên UNSW-NB15 (`attack_cat`, 10 lớp)

**Thiết lập.** Bối cảnh chính no_ttl, seed 42. Tinh chỉnh và so sánh trên mẫu 60,000 dòng train với 2 cách chia 5 fold: *phân tầng* (giống GĐ1) và *theo nhóm* (các dòng có vector đặc trưng giống hệt luôn nằm cùng một fold; 38,712 nhóm, 43.22% số dòng thuộc nhóm có từ 2 dòng). Mô hình cuối được huấn luyện trên toàn bộ 175,341 dòng train. **Tập test chính thức chỉ được mở một lần ở bước cuối, sau khi mọi lựa chọn đã cố định.** Lần fit lâu nhất: 13.9 s.

## 1. So sánh trên CV (Macro-F1, mẫu 60k)

| Mô hình | Đặc trưng | CV phân tầng | CV theo nhóm | Train F1 (nhóm) | Gap (nhóm) |
|---|---|---|---|---|---|
| DT none (GĐ1) | no_ttl | 0.5668 ± 0.0144 | 0.5556 ± 0.0177 | 0.8244 | 0.2687 |
| RF balanced (GĐ1) | no_ttl | 0.5602 ± 0.0156 | 0.5928 ± 0.0111 | 0.7836 | 0.1908 |
| HGB sàng lọc (α=0.5, mặc định) | no_ttl | 0.6179 ± 0.0180 | 0.6198 ± 0.0091 | 0.7310 | 0.1111 |
| HGB tinh chỉnh | no_ttl | 0.6259 ± 0.0204 | 0.6267 ± 0.0062 | 0.7016 | 0.0749 |
| HGB tinh chỉnh | all_features | 0.6353 ± 0.0133 | 0.6296 ± 0.0126 | 0.7041 | 0.0745 |

## 2. Tinh chỉnh HGB (24 cấu hình, chọn theo CV theo nhóm)

Cấu hình tốt nhất: α=0.5, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=0.0. CV theo nhóm đạt 0.6267 ± 0.0062, trung bình 112 vòng boosting. Điểm tốt nhất theo α (số mũ trọng số lớp): α=0: 0.5931, α=0.25: 0.6234, α=0.5: 0.6267, α=0.75: 0.6098, α=1: 0.5684.

## 3. Trọng số quyết định từng lớp (xác suất OOF trên toàn bộ train, CV theo nhóm)

Macro-F1 OOF khi chọn lớp có xác suất cao nhất: 0.6326. Ước lượng trung thực (học trọng số trên 4 fold, chấm trên fold còn lại): 0.6323 → 0.6371 (+0.0048), nên **được dùng** cho mô hình chính. Trọng số: Analysis 1.1892, Backdoor 1.1892, Fuzzers 0.7071, Generic 1.1892, Reconnaissance 0.4204, Shellcode 0.25, Worms 0.2973.

## 4. Kết quả trên tập test chính thức (82,332 dòng)

| Mô hình | Macro-F1 [KTC 95%] | Accuracy | Bal. Acc | Mô hình chính hơn bao nhiêu [KTC 95%] |
|---|---|---|---|---|
| HGB_tuned_no_ttl | 0.5019 [0.4880, 0.5138] | 0.7117 | 0.5898 | +0.0057 [-0.0065, +0.0166] |
| **HGB_tuned_no_ttl+weights** (chính) | 0.5077 [0.4909, 0.5217] | 0.7334 | 0.5553 | — |
| HGB_tuned_all_features | 0.5137 [0.5004, 0.5251] | 0.7091 | 0.6138 | -0.0061 [-0.0201, +0.0076] |
| RF_balanced_subsample_no_ttl | 0.4943 [0.4776, 0.5089] | 0.7487 | 0.5292 | +0.0135 [-0.0034, +0.0309] |
| DT_none_no_ttl | 0.4553 [0.4418, 0.4677] | 0.7229 | 0.4902 | +0.0522 [+0.0363, +0.0682] |

F1 từng lớp trên test:

| | Normal | Generic | Exploits | Fuzzers | DoS | Reconnaissance | Analysis | Backdoor | Shellcode | Worms |
|---|---|---|---|---|---|---|---|---|---|---|
| Mô hình chính | 0.81 | 0.97 | 0.70 | 0.38 | 0.39 | 0.86 | 0.04 | 0.07 | 0.43 | 0.43 |
| RF GĐ1 | 0.85 | 0.98 | 0.70 | 0.39 | 0.24 | 0.86 | 0.00 | 0.07 | 0.44 | 0.42 |

## 5. Kết luận

* Trên test, mô hình chính `HGB_tuned_no_ttl+weights` đạt Macro-F1 0.5077, so với RF GĐ1 0.4943: chênh +0.0135 [-0.0034, +0.0309], tức là chưa khác biệt có ý nghĩa thống kê.
* Điểm giảm từ CV theo nhóm (0.6267) xuống test (0.5077) chủ yếu do lệch phân phối của lớp Normal. Ở test, 8,454 dòng Normal (22.8%) bị đoán là Fuzzers và 1,718 dòng (4.6%) bị đoán là Analysis. Vì vậy precision của Fuzzers chỉ còn 0.28, của Analysis 0.025. F1 của Fuzzers là 0.72 trên CV nhưng chỉ 0.31–0.39 trên test ở cả 5 mô hình, nên đây là đặc điểm của dữ liệu, không phải lỗi riêng của HGB.
* Ba lớp yếu nhất trên test: Analysis 0.04 (nhầm sang DoS 35%, Exploits 25%); Backdoor 0.07 (nhầm sang Exploits 32%, DoS 30%); Fuzzers 0.38 (nhầm sang Normal 14%, Exploits 8%).
