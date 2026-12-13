# Phương án A: CIC-IDS2017 đa lớp chi tiết (checkpoint 1)

**Dữ liệu.**
* Từ 2,830,743 dòng gốc (8 file), mình bỏ lần lượt:
  * Heartbleed: 11 dòng.
  * NaN/Inf: 2,867 dòng.
  * **Bản ghi trùng: 594,712 dòng.**
  * Cùng đặc trưng nhưng khác nhãn: 540 dòng.
* Còn lại 2,232,613 dòng, 64 đặc trưng.
* Đã bỏ `Destination Port`, 8 cột hằng số và 5 cột trùng y hệt cột khác.
* Lấy mẫu tối đa 20,000 dòng/lớp, được 95,488 dòng; chia 60/20/20 (train 57,292 / val 19,098 / test 19,098, **chưa đụng tập test**).

| Lớp | Benign | DDoS | DoS_Hulk | DoS_Slow | DoS_GoldenEye | BruteForce | PortScan | Web_BruteForce | Bot | Web_XSS | Web_Other |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Sau làm sạch | 1,896,402 | 128,011 | 172,712 | 10,611 | 10,286 | 9,150 | 1,850 | 1,470 | 1,412 | 652 | 57 |
| Trong mẫu | 20,000 | 20,000 | 20,000 | 10,611 | 10,286 | 9,150 | 1,850 | 1,470 | 1,412 | 652 | 57 |

**Kết quả** (Macro-F1 / Acc / Bal-Acc trên validation; CV = 5-fold phân tầng trên train):

| Mô hình | Macro-F1 | Accuracy | Bal. Acc | CV Macro-F1 | Fit (s) | Predict (s) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7397 | 0.9261 | 0.8593 | 0.7386 ± 0.0038 | 11.4 | 0.01 |
| KNN (k=5) | 0.8518 | 0.9803 | 0.8404 | 0.8398 ± 0.0086 | 0.1 | 3.25 |
| Decision Tree | 0.8855 | 0.9869 | 0.8980 | 0.8708 ± 0.0193 | 0.9 | 0.01 |
| **Random Forest** | 0.9033 | 0.9893 | 0.8905 | 0.8748 ± 0.0120 | 1.6 | 0.07 |
| Gaussian NB | 0.5345 | 0.7363 | 0.6940 | 0.5459 ± 0.0327 | 0.1 | 0.09 |
| Linear SVM | 0.7942 | 0.9550 | 0.8049 | 0.7654 ± 0.0171 | 73.7 | 0.01 |
| MLP (128,64) | 0.8381 | 0.9806 | 0.8304 | 0.8283 ± 0.0090 | 23.7 | 0.02 |
| K-means (k=11) | ARI 0.2679 | Silhouette 0.3819 | – | – | 0.7 | 0.01 |

Ghi chú: Linear SVM chưa hội tụ hoàn toàn (ConvergenceWarning, max_iter mặc định).

**Kiểm tra đường tắt.**
* Decision Tree depth=2: Macro-F1 0.1802 (CV 0.1797 ± 0.0009).
* Top-10 permutation importance của RF (độ giảm Macro-F1 trên validation): `Fwd IAT Min` (0.015), `Init_Win_bytes_backward` (0.015), `Init_Win_bytes_forward` (0.012), `Fwd Header Length` (0.009), `Total Length of Fwd Packets` (0.007), `Subflow Fwd Bytes` (0.007), `Fwd Packet Length Mean` (0.007), `min_seg_size_forward` (0.007), `Total Length of Bwd Packets` (0.006), `Avg Fwd Segment Size` (0.006).
* RF chỉ dùng top-1 đặc trưng: Macro-F1 0.4050.
* RF chỉ dùng top-2 đặc trưng: Macro-F1 0.7149.
* Kết luận: không có 1–2 đặc trưng nào giải thích gần hết; hiệu năng cần nhiều đặc trưng kết hợp.

**Cặp lớp hay bị nhầm nhất** (validation, số dòng và % của lớp thật):

* Random Forest: Web_XSS → Web_BruteForce 76 (58.5%); Web_BruteForce → Web_XSS 59 (20.1%); Benign → DoS_Hulk 10 (0.2%); Benign → Bot 8 (0.2%); BruteForce → Benign 7 (0.4%).
* Decision Tree: Web_BruteForce → Web_XSS 75 (25.5%); Web_XSS → Web_BruteForce 64 (49.2%); Benign → DoS_Hulk 14 (0.4%); Bot → Benign 11 (3.9%); Benign → Web_Other 8 (0.2%).

**Kết luận** (theo RF Macro-F1 trên validation = 0.9033; CV 0.8748 ± 0.0120):

* **Phương án A ĐẠT** (RF Macro-F1 ≤ 0.95): bài toán đủ khó để áp dụng tính toán tiến hóa.
* Các lớp còn yếu (F1 < 0.90 với RF): Web_XSS (F1 0.423, support 130), Web_BruteForce (F1 0.762, support 294), Web_Other (F1 0.800, support 12).
* Lưu ý: 8/11 lớp có F1 ≥ 0.97, nên độ khó dồn gần hết vào 3 lớp yếu ở trên. Lớp Web_Other chỉ có 12 mẫu validation (1 mẫu ≈ 8.3% recall), nên Macro-F1 dao động mạnh: validation 0.9033 so với CV 0.8748 ± 0.0120.

_Nguồn số liệu: `results_optionA.csv`, `prep_log_optionA.json`, `rf_permutation_importance.csv`, `top_confused_pairs.csv`. File này được `run_optionA.py` tự sinh._
