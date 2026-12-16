# Bàn giao: viết báo cáo môn ML — Random Forest và RF + CMA-ES trên UNSW-NB15

"RF + EMA" trong yêu cầu của người dùng = **RF + CMA-ES** (Covariance Matrix Adaptation Evolution Strategy, một thuật toán tiến hóa), dùng để tối ưu siêu tham số RF. Hỏi lại người dùng nếu cần tên khác.

## Quy tắc bắt buộc
- Mọi con số trong báo cáo phải lấy từ file kết quả bên dưới. Không bịa số, không làm tròn lại từ số đã làm tròn.
- Báo cáo viết tiếng Việt; code/print trong repo là tiếng Anh.
- Tập test đã được mở **đúng một lần** cho RF + CMA-ES (`phase4/test/`). Không chạy lại; script tự chặn lần chạy thứ hai.
- Không cần chạy lại. Phase 4 mất ~47 phút.

## Bài toán và dữ liệu
- Phân loại `attack_cat`, 10 lớp, lệch mạnh (Worms chỉ ~0.07%). Metric chính: **Macro-F1**.
- Hai file gốc bị đảo tên: train = `UNSW_NB15_testing-set.csv` (175,341 dòng), test = `UNSW_NB15_training-set.csv` (82,332 dòng).
- Tiền xử lý: bỏ `id`, `label`; gộp nhãn "Backdoors" → "Backdoor"; OrdinalEncoder cho `proto/service/state`; seed 42.
- Bối cảnh chính **no_ttl** (39 đặc trưng, bỏ `sttl, dttl, ct_state_ttl` vì TTL gắn với testbed). Lý do: phase1/SUMMARY mục 5.
- Dữ liệu có nhiều dòng trùng và 30,528 dòng có vector đặc trưng giống nhau nhưng khác nhãn. Vì vậy dùng **group CV**: StratifiedGroupKFold, nhóm = hash của vector đặc trưng, để dòng trùng không rơi vào cả train lẫn validation.

## Bản đồ file (`checkpoint2/`)
| File | Ý nghĩa |
|---|---|
| `eda_unsw_nb15.ipynb` | EDA dữ liệu |
| `data_unsw.py` | Load dữ liệu, chọn train/test theo số dòng, lấy mẫu phân tầng, pipeline encoder (dùng chung) |
| `rf_baseline_unsw.py` → `phase1/` | **Phase 1, baseline DT/RF**: 5-fold stratified CV trên mẫu 60k; so sánh all_features/no_ttl × class_weight; kiểm tra đường tắt |
| `hgb_phase2_unsw.py` → `phase2/` | Phase 2: HGB tinh chỉnh + group CV + **đánh giá test một lần** (có RF baseline trên test) |
| `ea_decision_weights.py` → `phase3/` | Phase 3: tối ưu trọng số quyết định của **HGB** (không phải RF). Chỉ dùng làm tham khảo |
| `phase4/rf_cmaes_phase4.py` → `phase4/` | **Phase 4, RF + CMA-ES vs RF + Random Search**: phần chính của báo cáo |
| `phase4/rf_cmaes_test.py` → `phase4/test/` | **Đánh giá test một lần**: 4 mô hình học trên toàn bộ train, bootstrap CI ghép cặp |

File quan trọng nhất cho báo cáo:
- `phase1/results_phase1.csv` (+ `cv_per_class_RF_*.csv`): kết quả RF baseline.
- `phase2/test_results.csv`: RF baseline trên test.
- `phase4/run_info.json`: cấu hình, thời gian, tham số tốt nhất.
- `phase4/search_history.csv`: 150 lần đánh giá của mỗi phương pháp.
- `phase4/validation_results.csv`: **bảng so sánh chính**, có F1 từng lớp.
- `phase4/validation_folds.csv`: Macro-F1 từng fold, dùng cho so sánh theo cặp.
- `phase4/convergence.png`: đường hội tụ.
- `phase4/test/test_results.csv`, `test_per_class.csv` (precision/recall/F1 từng lớp), `SUMMARY_test.md`, `confusion_test_RF_*.png`: **kết quả test**.
- `phase*/SUMMARY_*.md`: tóm tắt tiếng Việt, có thể trích nguyên.

## Phương pháp RF + CMA-ES (phase 4)
- **Không gian tìm kiếm.** Vector x ∈ [0,1]^6 được giải mã thành 6 tham số:
  - `min_samples_leaf` = round(200^x0)
  - `max_features` = 0.05 + 0.95·x1
  - `max_depth`: None nếu x2 ≥ 0.9, ngược lại từ 5 đến 60
  - `max_samples` = 0.2 + 0.8·x3
  - α: trọng số mẫu = balanced^α
  - `criterion`: gini hoặc entropy
- **Fitness.** Macro-F1 trung bình, group CV 3-fold, RF 100 cây, trên mẫu tìm kiếm 60k (cùng mẫu phase 1–2).
- **CMA-ES.** Thư viện `cma` 4.6.0; x0 = 0.5, σ0 = 0.25, popsize 9, ngân sách 150 lần đánh giá.
- **Đối chứng.** Random Search đồng nhất trên [0,1]^6, cùng 150 lần đánh giá. Mỗi phương pháp 1 seed.
- **Kiểm chứng công bằng.** Mẫu mới 60k dòng không trùng với mẫu tìm kiếm, group CV 5-fold, 300 cây. Cả 4 mô hình (RF phase 1, RF+RS, RF+CMA-ES, HGB phase 2) dùng chung fold.

## Số liệu chính (đã kiểm tra với file)
- **Kiểm chứng** (nguồn: `validation_results.csv`). RF phase 1 là 0.5536 ± 0.0158; **RF + CMA-ES là 0.6165 ± 0.0155**; RF + RS là 0.5915; HGB là 0.5963.
- **Gap overfit** (train − CV): 0.2287 → 0.0955.
- **Theo cặp fold:** CMA-ES − RF phase 1 = +0.0629, thắng 5/5 fold. CMA-ES − RS = +0.0251 (5/5); CMA-ES − HGB = +0.0202 (5/5).
- **F1 lớp yếu** (RF phase 1 → RF + CMA-ES): Worms 0.08 → 0.42; Analysis 0.14 → 0.30; Backdoor 0.14 → 0.21. Normal giảm nhẹ 0.92 → 0.90.
- **Tham số tốt nhất CMA-ES:** leaf 2, max_features 0.668, depth 12, max_samples 0.921, α 0.47, entropy.
- **Fitness trên mẫu tìm kiếm:** CMA-ES 0.6269 (eval 145), RS 0.6212 (eval 147), RF phase 1 0.5766.
- **Thời gian:** CMA-ES 32.5 phút, RS 11.9 phút. Fit RF + CMA-ES mất 11.0 s/fold, RF phase 1 mất 2.8 s/fold.
- **Test** (nguồn: `phase4/test/test_results.csv`):
  - Macro-F1: RF cơ sở 0.4943 [0.4776, 0.5089]; **RF + CMA-ES 0.5044 [0.4918, 0.5156]**; RF + RS 0.5026; HGB 0.5019.
  - RF + CMA-ES − RF cơ sở = +0.0100, CI [−0.0041, +0.0252] → **không có ý nghĩa thống kê**. So với RS và HGB cũng không có ý nghĩa.
  - Accuracy giảm từ 0.7487 xuống 0.6856. Tỉ lệ Normal bị đoán thành Fuzzers tăng từ 19.8% lên 33.2%; F1 Normal giảm từ 0.851 xuống 0.736.
  - F1 tăng: Worms 0.418 → 0.659, DoS 0.238 → 0.364. F1 giảm: Shellcode 0.442 → 0.333. Analysis gần 0 ở cả hai mô hình.
  - Mức giảm CV → test: RF + CMA-ES 0.1122, RF cơ sở 0.0593. Nguyên nhân là test lệch phân phối so với train (Normal bị đoán thành Fuzzers).

## Cảnh báo khi viết
- Số từ các giao thức khác nhau **không so trực tiếp được**:
  - Phase 1: stratified CV; RF no_ttl = 0.5602.
  - Phase 2: group CV; RF = 0.5928.
  - Phase 4 search: 3-fold, 100 cây; điểm thiên lạc quan cho cấu hình thắng.
  - Phase 4 validation: con số chính để so sánh.
- **Thông điệp chính phải trung thực:** CMA-ES cải thiện rõ trên dữ liệu kiểm chứng (+0.0629, 5/5 fold), nhưng trên test mức tăng chỉ còn +0.0100 và không có ý nghĩa thống kê. Mô hình đổi accuracy và lớp Normal để lấy recall của các lớp nhỏ.
- 1 seed/phương pháp → không được kết luận "CMA-ES luôn tốt hơn RS"; chỉ nói được rằng cấu hình CMA-ES tìm ra lần này tốt hơn.
- Confusion matrix có sẵn chỉ gồm:
  - `phase1/confusion_oof_RF_all_features_balanced.png`: RF **all_features**, không phải no_ttl.
  - `phase2/confusion_test_main.png`: HGB.
  - `phase4/test/confusion_test_RF_phase1.png` và `confusion_test_RF_cma_es.png`: RF cơ sở và RF + CMA-ES trên test (no_ttl).

## Chạy lại (mỗi phase 1 lệnh, từ thư mục gốc repo)
`python checkpoint2/rf_baseline_unsw.py` · `python checkpoint2/hgb_phase2_unsw.py` · `python checkpoint2/ea_decision_weights.py` · `python checkpoint2/phase4/rf_cmaes_phase4.py` · `python checkpoint2/phase4/rf_cmaes_test.py` (thêm `--summary-only` để chỉ dựng lại SUMMARY).
Git: phase 1–3 đã commit trên branch `phase2` (PR #5 chưa merge); `phase4/` và file này **chưa commit**.
