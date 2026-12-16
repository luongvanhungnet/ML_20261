# Đánh giá cuối trên tập test: Random Forest tối ưu bằng CMA-ES

**Thiết lập.** Mọi lựa chọn được cố định trước khi mở tập test. Tham số của RF + CMA-ES và RF + Random Search được chọn chỉ trên dữ liệu train. RF + CMA-ES là mô hình chính vì tốt nhất trên mẫu kiểm chứng. Cả 4 mô hình học trên toàn bộ 175,341 dòng train (39 đặc trưng, RF 300 cây), rồi đánh giá **một lần** trên 82,332 dòng test. Khoảng tin cậy 95% tính bằng bootstrap 1,000 lần trên các dòng test, ghép cặp giữa các mô hình (cùng một mẫu bootstrap cho mọi mô hình).

Tham số RF + CMA-ES: min_samples_leaf=2, max_features=0.668, max_depth=12, max_samples=0.921, α=0.47, criterion=entropy. RF cơ sở: class_weight=balanced_subsample, còn lại mặc định của scikit-learn.

## 1. Kết quả trên tập test

| Mô hình | Macro-F1 [CI 95%] | Macro-Precision | Macro-Recall | Accuracy | Bal. Acc | Macro-F1 kiểm chứng (CV) | Giảm CV → test | Normal bị đoán là Fuzzers | Fit (s) |
|---|---|---|---|---|---|---|---|---|---|
| RF cơ sở (balanced_subsample) | 0.4943 [0.4776, 0.5089] | 0.5174 | 0.5292 | 0.7487 | 0.5292 | 0.5536 | 0.0593 | 19.8% | 78.8 |
| RF + Random Search | 0.5026 [0.4884, 0.5148] | 0.4971 | 0.5738 | 0.7313 | 0.5738 | 0.5915 | 0.0889 | 24.7% | 149.9 |
| **RF + CMA-ES** | 0.5044 [0.4918, 0.5156] | 0.5047 | 0.5913 | 0.6856 | 0.5913 | 0.6165 | 0.1122 | 33.2% | 300.8 |
| HGB tinh chỉnh | 0.5019 [0.4880, 0.5138] | 0.4917 | 0.5898 | 0.7117 | 0.5898 | 0.5963 | 0.0945 | 28.2% | 66.9 |

Tham khảo: HGB tinh chỉnh + trọng số quyết định theo lớp đạt Macro-F1 test 0.5077.

## 2. So sánh theo cặp: RF + CMA-ES − mô hình khác (bootstrap ghép cặp)

| So với | Chênh lệch Macro-F1 | CI 95% | Kết luận |
|---|---|---|---|
| RF cơ sở (balanced_subsample) | +0.0100 | [-0.0041, +0.0252] | không có ý nghĩa thống kê (CI chứa 0) |
| RF + Random Search | +0.0018 | [-0.0083, +0.0128] | không có ý nghĩa thống kê (CI chứa 0) |
| HGB tinh chỉnh | +0.0025 | [-0.0076, +0.0129] | không có ý nghĩa thống kê (CI chứa 0) |

## 3. Từng lớp trên tập test: RF cơ sở so với RF + CMA-ES

| Lớp | Số mẫu test | Precision RF cơ sở | Recall RF cơ sở | F1 RF cơ sở | Precision RF + CMA-ES | Recall RF + CMA-ES | F1 RF + CMA-ES | ΔF1 |
|---|---|---|---|---|---|---|---|---|
| Normal | 37,000 | 0.955 | 0.768 | 0.851 | 0.994 | 0.584 | 0.736 | -0.116 |
| Generic | 18,871 | 0.999 | 0.968 | 0.983 | 0.997 | 0.967 | 0.982 | -0.001 |
| Exploits | 11,132 | 0.726 | 0.673 | 0.699 | 0.709 | 0.662 | 0.685 | -0.014 |
| Fuzzers | 6,062 | 0.294 | 0.562 | 0.386 | 0.241 | 0.665 | 0.354 | -0.032 |
| DoS | 4,089 | 0.301 | 0.197 | 0.238 | 0.313 | 0.435 | 0.364 | +0.126 |
| Reconnaissance | 3,496 | 0.926 | 0.798 | 0.857 | 0.885 | 0.835 | 0.859 | +0.002 |
| Analysis | 677 | 0.002 | 0.003 | 0.003 | 0.001 | 0.003 | 0.001 | -0.001 |
| Backdoor | 583 | 0.037 | 0.317 | 0.066 | 0.043 | 0.177 | 0.070 | +0.004 |
| Shellcode | 378 | 0.326 | 0.688 | 0.442 | 0.203 | 0.926 | 0.333 | -0.110 |
| Worms | 44 | 0.609 | 0.318 | 0.418 | 0.659 | 0.659 | 0.659 | +0.241 |

![Confusion matrix RF + CMA-ES](confusion_test_RF_cma_es.png)

## 4. Kết luận

* RF + CMA-ES so với RF cơ sở trên test: 0.5044 so với 0.4943, chênh +0.0100 [-0.0041, +0.0252], không có ý nghĩa thống kê (CI chứa 0).
* Trên mẫu kiểm chứng (CV) mức chênh là +0.0629. Từ CV sang test, Macro-F1 giảm 0.1122 với RF + CMA-ES và 0.0593 với RF cơ sở.
* Lớp tăng F1 nhiều nhất: Worms 0.418 → 0.659, DoS 0.238 → 0.364, Backdoor 0.066 → 0.070. Lớp giảm: Normal 0.851 → 0.736, Shellcode 0.442 → 0.333, Fuzzers 0.386 → 0.354.
* Tỉ lệ dòng Normal của test bị đoán là Fuzzers: 19.8% (RF cơ sở), 33.2% (RF + CMA-ES).
* Kiểm tra tái lập: RF cơ sở đạt 0.4943, lần đánh giá test trước đó đạt 0.4943 (chênh +0.000000); HGB đạt 0.5019 so với 0.5019 (chênh +0.000000).
