# Checkpoint 2 – Giai đoạn 4: Tối ưu siêu tham số Random Forest bằng CMA-ES

**Thiết lập.** Bối cảnh no_ttl (39 đặc trưng), seed 42. **Tìm kiếm:** trên mẫu 60,000 dòng của GĐ1–2, CV 3-fold theo nhóm, RF 100 cây. Fitness là Macro-F1. Có 6 tham số (min_samples_leaf, max_features, max_depth, max_samples, số mũ trọng số lớp α, criterion). CMA-ES (popsize 9, σ0 = 0.25) so với Random Search, mỗi bên 150 lần đánh giá, mỗi bên chạy một lần (seed 42). **Kiểm chứng:** trên một mẫu mới 60,000 dòng train không trùng dòng với mẫu tìm kiếm, CV 5-fold theo nhóm, 300 cây; cả 4 mô hình dùng chung các fold. **Tập test không được dùng ở giai đoạn này.**

## 1. Kết quả tìm kiếm (mẫu tìm kiếm, CV 3-fold, 100 cây)

| Phương pháp | Macro-F1 tốt nhất | Đạt ở lần đánh giá | Số lần fit thực tế | Thời gian | Cấu hình tốt nhất |
|---|---|---|---|---|---|
| Random Search | 0.6212 | 147 | 150 | 11.9 phút | min_samples_leaf=8, max_features=0.353, max_depth=42, max_samples=0.665, α=0.409, criterion=entropy |
| CMA-ES | 0.6269 | 145 | 150 | 32.5 phút | min_samples_leaf=2, max_features=0.668, max_depth=12, max_samples=0.921, α=0.47, criterion=entropy |

Cùng giao thức này, RF GĐ1 đạt 0.5766. Các lần đánh giá trùng cấu hình được lấy từ cache, không fit lại.

![Đường hội tụ](convergence.png)

## 2. Kiểm chứng trên mẫu mới (CV 5-fold theo nhóm, 300 cây)

| Mô hình | Macro-F1 | Accuracy | Bal. Acc | Train F1 | Gap | Fit (s/fold) |
|---|---|---|---|---|---|---|
| RF GĐ1 (balanced_subsample) | 0.5536 ± 0.0158 | 0.7985 | 0.5557 | 0.7823 | 0.2287 | 2.8 |
| RF + Random Search | 0.5915 ± 0.0190 | 0.8116 | 0.5960 | 0.6940 | 0.1025 | 4.8 |
| RF + CMA-ES | 0.6165 ± 0.0155 | 0.7981 | 0.6335 | 0.7121 | 0.0955 | 11.0 |
| HGB tinh chỉnh (GĐ2) | 0.5963 ± 0.0217 | 0.7958 | 0.6200 | 0.7003 | 0.1040 | 3.0 |

Chênh lệch theo từng fold (cùng fold nên so sánh theo cặp):

* RF + CMA-ES − RF GĐ1 (balanced_subsample): trung bình +0.0629 (thấp nhất +0.0412, cao nhất +0.0800); cao hơn ở 5/5 fold.
* RF + CMA-ES − RF + Random Search: trung bình +0.0251 (thấp nhất +0.0039, cao nhất +0.0671); cao hơn ở 5/5 fold.
* RF + CMA-ES − HGB tinh chỉnh (GĐ2): trung bình +0.0202 (thấp nhất +0.0075, cao nhất +0.0423); cao hơn ở 5/5 fold.

F1 từng lớp (OOF, mẫu kiểm chứng):

| Mô hình | Normal | Generic | Exploits | Fuzzers | DoS | Reconnaissance | Analysis | Backdoor | Shellcode | Worms |
|---|---|---|---|---|---|---|---|---|---|---|
| RF GĐ1 (balanced_subsample) | 0.92 | 0.99 | 0.68 | 0.72 | 0.43 | 0.82 | 0.14 | 0.14 | 0.62 | 0.08 |
| RF + CMA-ES | 0.90 | 0.99 | 0.68 | 0.73 | 0.46 | 0.83 | 0.30 | 0.21 | 0.65 | 0.42 |
| HGB tinh chỉnh (GĐ2) | 0.90 | 0.99 | 0.66 | 0.73 | 0.47 | 0.82 | 0.28 | 0.22 | 0.63 | 0.30 |

## 3. Kết luận

* RF + CMA-ES so với RF GĐ1: +0.0629 Macro-F1 trên mẫu kiểm chứng, cao hơn ở 5/5 fold. Gap overfit thay đổi từ 0.2287 thành 0.0955.
* CMA-ES so với Random Search (cùng 150 lần đánh giá): trên mẫu tìm kiếm +0.0057; trên mẫu kiểm chứng +0.0251 (cao hơn ở 5/5 fold). Mỗi phương pháp chỉ chạy một seed, nên chưa đủ để kết luận phương pháp nào tìm kiếm tốt hơn một cách tổng quát.
* RF + CMA-ES so với HGB GĐ2: +0.0202 (cao hơn ở 5/5 fold).
