# UNSW-NB15: Báo cáo Tỷ lệ Thiếu Dữ liệu (Missing Data)

## 1. Tổng quan
Kiểm tra toàn bộ **45 cột** trên hai tập dữ liệu trong `dataset/unsw_nb15/`:
- **Tập Train** (`UNSW_NB15_training-set.csv`): `82,332` dòng
- **Tập Test** (`UNSW_NB15_testing-set.csv`): `175,341` dòng

## 2. Bảng tỷ lệ giá trị thiếu chuẩn (`NaN` / Null)

| Nhóm cột | Số cột | Train Missing (`NaN`) | Train Tỷ lệ (%) | Test Missing (`NaN`) | Test Tỷ lệ (%) |
|---|---:|---:|---:|---:|---:|
| Đặc trưng số (Numeric) | 39 | 0 | 0.00% | 0 | 0.00% |
| Đặc trưng phân loại (`proto`, `service`, `state`) | 3 | 0 | 0.00% | 0 | 0.00% |
| Cột khác (`id`, `attack_cat`, `label`) | 3 | 0 | 0.00% | 0 | 0.00% |
| **Tổng cộng** | **45** | **0** | **0.00%** | **0** | **0.00%** |

> **Nhận xét**: Cả tập Train và Test đều **không có giá trị `NaN`/Null nào** (`0.00%`). Do đó, bước `median imputation` và `most_frequent imputation` trong pipeline thực tế không làm thay đổi dữ liệu và **không gây thiên vị** do điền khuyết.

## 3. Lưu ý về giá trị khuyết ẩn (`"-"` trong cột `service`)
Mặc dù không có `NaN`, cột phân loại `service` sử dụng ký tự `"-"` để biểu thị dịch vụ không xác định / không áp dụng:

| Cột | Giá trị đặc biệt | Train (Số dòng) | Train Tỷ lệ (%) | Test (Số dòng) | Test Tỷ lệ (%) |
|---|---|---:|---:|---:|---:|
| `service` | `"-"` | 47,153 / 82,332 | 57.27% | 94,168 / 175,341 | 53.71% |

Vì `"-"` là một chuỗi hợp lệ, `OneHotEncoder` coi đây là một nhóm riêng biệt (`service_-`), tương tự như cách xử lý nhãn `"Missing"`, nên không bị gộp nhầm vào các dịch vụ khác.
