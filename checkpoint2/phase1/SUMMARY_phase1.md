# Checkpoint 2 – Giai đoạn 1: Baseline DT + RF trên UNSW-NB15 (`attack_cat`, 10 lớp)

**Thiết lập.** Train chính thức là `UNSW_NB15_testing-set.csv` (175,341 dòng). Tên hai file bị đảo nên script chọn train theo số dòng. Mẫu CV có 60,000 dòng phân tầng, chia 5 fold, seed 42. Có 42 đặc trưng (`proto/service/state` dùng OrdinalEncoder); cấu hình no_ttl bỏ `sttl, dttl, ct_state_ttl`. **Tập test chưa được dùng để huấn luyện hay đánh giá.**
**Dữ liệu.** Train có 67,601 dòng trùng (38.55%) và 30,528 dòng thuộc 1,772 vector đặc trưng mang nhiều nhãn. 4,247 dòng test (5.16%) trùng hệt một dòng train. Mẫu CV có 18,124 dòng trùng (30.21%), nên điểm CV có thể hơi lạc quan.

## 1. Kết quả CV 5-fold

| Mô hình | Đặc trưng | class_weight | CV Macro-F1 | Accuracy | Bal. Acc | Train Macro-F1 | Gap | Fit (s/fold) |
|---|---|---|---|---|---|---|---|---|
| DT | all_features | none | 0.5666 ± 0.0093 | 0.7902 | 0.5541 | 0.8302 | 0.2636 | 0.6 |
| DT | all_features | balanced | 0.5414 ± 0.0081 | 0.7549 | 0.5476 | 0.7864 | 0.2450 | 0.6 |
| DT | no_ttl | none | 0.5668 ± 0.0144 | 0.7882 | 0.5552 | 0.8302 | 0.2634 | 0.6 |
| DT | no_ttl | balanced | 0.5307 ± 0.0091 | 0.7525 | 0.5345 | 0.7864 | 0.2558 | 0.6 |
| RF | all_features | none | 0.5530 ± 0.0093 | 0.8160 | 0.5333 | 0.8260 | 0.2730 | 2.1 |
| RF | all_features | balanced | 0.5682 ± 0.0139 | 0.7831 | 0.5549 | 0.7946 | 0.2265 | 2.8 |
| RF | no_ttl | none | 0.5430 ± 0.0117 | 0.8147 | 0.5264 | 0.8262 | 0.2832 | 2.2 |
| RF | no_ttl | balanced | 0.5602 ± 0.0156 | 0.7817 | 0.5486 | 0.7946 | 0.2344 | 2.8 |

Lần fit lâu nhất mất 3.0 s (giới hạn 600 s), nên không cần giảm mẫu. Train Macro-F1 chỉ đạt 0.7864–0.8302 dù cây mọc hết cỡ. Một nguyên nhân là 30,528 dòng train có vector đặc trưng trùng nhau nhưng khác nhãn, nên mô hình không thể khớp hoàn toàn.

## 2. Mức giảm Macro-F1 khi bỏ TTL (all_features − no_ttl)

| Mô hình | class_weight | all_features | no_ttl | Δ |
|---|---|---|---|---|
| DT | none | 0.5666 | 0.5668 | -0.0002 |
| DT | balanced | 0.5414 | 0.5307 | +0.0107 |
| RF | none | 0.5530 | 0.5430 | +0.0101 |
| RF | balanced | 0.5682 | 0.5602 | +0.0079 |

## 3. Top 5 đặc trưng "đường tắt" (cây depth=3 dùng 1 đặc trưng, 3-fold, mẫu 20,000 dòng)

**smean** 0.2514 (acc 0.6085) · **sbytes** 0.2325 (acc 0.6023) · **dload** 0.2079 (acc 0.5319) · **ct_srv_dst** 0.2049 (acc 0.5820) · **ct_srv_src** 0.2000 (acc 0.5673)

Để so sánh, cùng cây depth=3: dùng toàn bộ đặc trưng đạt 0.2404, dùng no_ttl đạt 0.2291, còn Dummy (luôn đoán lớp đông nhất) đạt 0.0484. Đặc trưng mạnh nhất khi đứng một mình chỉ bằng 44% Macro-F1 của RF tốt nhất (0.5682). Vậy với bài toán 10 lớp, **không có đặc trưng đơn lẻ nào là đường tắt**.

## 4. Ba lớp có F1 thấp nhất (RF tốt nhất: `RF_all_features_balanced`, out-of-fold)

* **Analysis**: F1 0.0599, recall 0.1228, có 684 mẫu. Bị đoán nhầm sang: DoS 36.1%, Backdoor 19.2%.
* **Backdoor**: F1 0.0690, recall 0.1541, có 597 mẫu. Bị đoán nhầm sang: DoS 38.4%, Exploits 21.1%.
* **DoS**: F1 0.3226, recall 0.3226, có 4197 mẫu. Bị đoán nhầm sang: Exploits 28.7%, Analysis 17.4%.

## 5. Đề xuất bối cảnh chính

**Chọn no_ttl.** Trên cả 4 cặp cấu hình, bỏ 3 cột TTL làm Macro-F1 thay đổi từ -0.0002 đến +0.0107. Với RF tốt nhất (class_weight=balanced), mức giảm là +0.0079 (từ 0.5682 xuống 0.5602), nhỏ hơn độ lệch chuẩn giữa các fold (0.0139 / 0.0156). Dùng một mình thì TTL không phải đường tắt (ct_state_ttl hạng 6, dttl hạng 7, sttl hạng 12). Tuy nhiên, theo EDA, giá trị TTL gắn với cấu hình testbed hơn là với hành vi tấn công. Bỏ chúng gần như không mất hiệu năng mà loại được nguy cơ mô hình học theo testbed. all_features vẫn được giữ làm cấu hình tham chiếu.
