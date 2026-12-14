# Checkpoint 2 – Giai đoạn 3, bước 1: Tối ưu trọng số quyết định bằng tính toán tiến hoá

**Thiết lập.** Dùng xác suất OOF của HGB tinh chỉnh (no_ttl) trên toàn bộ 175,341 dòng train, group 5-fold, seed 42. Kết quả tái tạo đúng GĐ2: Macro-F1 OOF khi w = 1 là 0.6326 (GĐ2: 0.6326); trên test, w = 1 đạt 0.5019 (GĐ2: 0.5019) và coordinate ascent đạt 0.5077 (GĐ2: 0.5077). Biến tối ưu là z = log2(w) ∈ [−2, 2]^9 với w_Normal = 1; fitness là Macro-F1 của argmax(P·2^z). Ngân sách B = 2000 lần đánh giá; Random Search, DE và CMA-ES mỗi phương pháp chạy 10 seed. DE dùng popsize 10 và maxiter 21 (tối đa 1.980 lần đánh giá). CMA-ES dùng seed của `cma` = seed + 1, vì `cma` coi seed 0 là lấy theo đồng hồ. Coordinate ascent là tất định, tìm trên cả 10 trọng số và tự dừng sau 511 lần đánh giá. 42.7% số dòng OOF là dòng "nhạy"; các dòng còn lại có dự đoán không đổi trong miền tìm kiếm nên được tính sẵn (sai khác so với cách tính trực tiếp: 0e+00).

## 1. Cross-fit trung thực (tối ưu trên 4 fold, chấm trên fold còn lại; 10 seed)

| Phương pháp | Số lần đánh giá (TB) | Macro-F1 cross-fit (TB ± std) | Gain so với w = 1 | Min – max |
|---|---|---|---|---|
| w = 1 (argmax thô) | 0 | 0.6323 | — | — |
| Coordinate ascent (GĐ2) | 511 | 0.6371 ± 0 (tất định) | +0.0048 | 0.6371 – 0.6371 |
| Random Search | 2000 | 0.6354 ± 0.0017 | +0.0031 | 0.6321 – 0.6369 |
| Differential Evolution | 1980 | 0.6386 ± 0.0010 | +0.0063 | 0.6374 – 0.6409 |
| CMA-ES | 1856 | 0.6387 ± 0.0009 | +0.0064 | 0.6375 – 0.6399 |

## 2. Hội tụ trên toàn bộ OOF

![Đường hội tụ](convergence.png)

Fitness OOF tốt nhất sau ngân sách (TB ± std qua seed): Coordinate ascent (GĐ2) 0.6398 ± 0.0000; Random Search 0.6365 ± 0.0011; Differential Evolution 0.6407 ± 0.0005; CMA-ES 0.6418 ± 0.0005; w = 1: 0.6326.

## 3. Test chính thức (mở một lần; mỗi phương pháp dùng seed có fitness OOF trung vị)

| Phương pháp | Macro-F1 [KTC 95%] | Δ so với w = 1 | Δ so với CA | Δ so với RS |
|---|---|---|---|---|
| w = 1 (argmax thô) | 0.5019 [0.4880, 0.5138] | — | -0.0058 [-0.0166, +0.0065] | +0.0076 [-0.0038, +0.0203] |
| Coordinate ascent (GĐ2) | 0.5077 [0.4909, 0.5217] | +0.0058 [-0.0065, +0.0166] | — | +0.0134 [+0.0116, +0.0153] |
| Random Search | 0.4943 [0.4782, 0.5089] | -0.0076 [-0.0203, +0.0038] | -0.0134 [-0.0153, -0.0116] | — |
| Differential Evolution | 0.5019 [0.4855, 0.5157] | +0.0000 [-0.0124, +0.0107] | -0.0058 [-0.0074, -0.0043] | +0.0076 [+0.0056, +0.0095] |
| CMA-ES | 0.5013 [0.4849, 0.5149] | -0.0006 [-0.0130, +0.0100] | -0.0064 [-0.0081, -0.0048] | +0.0070 [+0.0049, +0.0089] |

KTC được tính bằng bootstrap ghép cặp trên các dòng test, với trọng số w đã cố định. Vì vậy KTC chỉ phản ánh độ bất định do lấy mẫu tập test, không phản ánh độ dao động giữa các seed của thuật toán tối ưu (xem cột std ở mục 1).

## 4. Kết luận (dựa trên KTC 95% bootstrap trên test)

* **Differential Evolution**: so với Random Search thì hơn có ý nghĩa (+0.0076); so với coordinate ascent thì kém hơn có ý nghĩa (-0.0058); so với w = 1 thì không khác biệt có ý nghĩa (+0.0000).
* **CMA-ES**: so với Random Search thì hơn có ý nghĩa (+0.0070); so với coordinate ascent thì kém hơn có ý nghĩa (-0.0064); so với w = 1 thì không khác biệt có ý nghĩa (-0.0006).
* Thứ hạng theo fitness trên toàn bộ OOF (CMA-ES > Differential Evolution > Coordinate ascent (GĐ2) > Random Search) không được giữ trên test (Coordinate ascent (GĐ2) > Differential Evolution > CMA-ES > Random Search). Chênh lệch trên test nằm chủ yếu ở lớp Normal (F1 của Normal: w = 1 (argmax thô) 0.775, Coordinate ascent (GĐ2) 0.807, Random Search 0.740, Differential Evolution 0.798, CMA-ES 0.787). Nói cách khác, tối ưu tốt hơn trên OOF không mang lại lợi ích trên test.
* Trên cross-fit, phương pháp có trung bình cao nhất là CMA-ES (0.6387, gain +0.0064 so với w = 1). Đây chỉ là con số mô tả; kết luận về khác biệt dựa trên KTC của tập test ở trên.
