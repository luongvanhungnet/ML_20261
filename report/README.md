# Báo cáo UNSW-NB15

Báo cáo tiếng Việt thống nhất trong một tài liệu LaTeX, tối đa 5 trang A4:

- Chương 1 tóm tắt nguồn và cấu trúc dữ liệu, phân bố 10 lớp, chất lượng/rò rỉ dữ liệu và tiền xử lý.
- Chương 2 trình bày RF cơ sở, công thức, tối ưu siêu tham số bằng CMA-ES, kết quả kiểm chứng và ma trận nhầm lẫn trên test chính thức.
- main.tex ghép hai chương, dùng chung tài liệu tham khảo và kiểm tra giới hạn 5 trang.
- figures/dataset/ chứa biểu đồ phân tích dữ liệu; figures/models/ chứa ma trận nhầm lẫn RF cơ sở và RF+CMA-ES.
- artifacts/ lưu số liệu nguồn; scripts/generate_dataset_figures.py dựng hình dữ liệu, scripts/generate_rf_confusions.py tái tạo dự đoán OOF theo protocol Phase 4. Script checkpoint2/phase4/evaluate_rf_cmaes_test.py fit cấu hình đã chốt trên toàn bộ train và đánh giá test một lần; test không tham gia tìm kiếm siêu tham số.
- Bảng test, khoảng tin cậy bootstrap 95% và so sánh ghép cặp lấy từ checkpoint2/phase4/test/SUMMARY_test.md và test_results.csv.
- Ma trận test được lưu ở figures/models/rf_baseline_vs_cmaes_official_test.pdf. Để chỉ dựng lại hình từ các ma trận CSV đã lưu mà không fit lại, chạy từ thư mục gốc:

      python checkpoint2/phase4/evaluate_rf_cmaes_test.py --plot-only
- Để chỉ dựng lại hình ma trận tiếng Anh từ các CSV OOF đã lưu mà không fit lại mô hình, chạy:

      python report/scripts/generate_rf_confusions.py --plot-only

## Biên dịch

Yêu cầu XeLaTeX và BibTeX. Chạy trong thư mục report/:

    xelatex -interaction=nonstopmode -halt-on-error main.tex
    bibtex main
    xelatex -interaction=nonstopmode -halt-on-error main.tex
    xelatex -interaction=nonstopmode -halt-on-error main.tex

PDF đầu ra là main.pdf. Tài liệu báo lỗi khi vượt quá 5 trang.
