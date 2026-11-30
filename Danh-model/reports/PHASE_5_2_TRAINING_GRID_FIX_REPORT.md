# PHASE 5.2 — TRAINING GRID FIX REPORT (BUG-14)

- **Ngày giờ thực hiện:** 2026-11-26 00:02 (+07:00)
- **Git HEAD trước fix:** `37a0de521090d719530c1af5b6c38c9b67851834`
- **Git HEAD sau fix:** `37a0de521090d719530c1af5b6c38c9b67851834`
- **Bug xử lý:** `BUG-14` (Medium / P1)

---

## 1. File đã sửa & tạo mới

- Sửa: `Danh-model/train.py` (thêm `validate_param_grid()`, bỏ hardcode 3 khóa sau `GridSearchCV`, dùng `best_pipeline.set_params(**best_params)`, ghi nhận động `param_*` trong `tuning_summary.json` và cả `grid_best_params` + `best_params` trong `metadata.json`).
- Tạo mới: `Danh-model/tests/test_phase5_2_training_grid.py` (12 test cases).

---

## 2. Nguyên nhân gốc & Cách sửa

- **Nguyên nhân gốc:** `train_and_tune()` giả định `grid_search.best_params_` luôn có đủ 3 khóa `svm__estimator__C`, `svm__estimator__gamma`, `svm__estimator__class_weight`, nên khi truyền custom `param_grid` thiếu bất kỳ khóa nào, `GridSearchCV` chạy xong mới ném `KeyError`. Đồng thời không kiểm tra grid rỗng hoặc tên tham số sai trước khi chạy CV.
- **Cách sửa:**
  1. Thêm `validate_param_grid(param_grid, pipeline)` kiểm tra trước khi load dữ liệu/chạy CV: từ chối grid rỗng (`{}`, `[]`, `[{}]`), tên tham số không nằm trong `pipeline.get_params()`, hoặc danh sách giá trị rỗng/sai kiểu.
  2. Khởi tạo `best_pipeline = build_svm_pipeline(...)` rồi áp dụng trực tiếp `best_pipeline.set_params(**best_params)` từ `grid_search.best_params_`, sau đó đọc cấu hình hiệu lực (`C`, `gamma`, `class_weight`) trực tiếp từ `best_pipeline.named_steps["svm"].estimator`.
  3. Trong `tuning_summary.json`, trích xuất động các cột `param_*` hiện có trong `cv_df.columns`.

---

## 3. Kiểm thử thực tế (Verification)

Lệnh chạy:
```bash
python -m pytest Danh-model/tests/test_phase5_2_training_grid.py Danh-model/tests/test_phase3_reproducibility.py -v
```
Kết quả: **17 passed, 0 failed** (`9.44s`), bao gồm:
- Grid đủ 3 khóa (`C`, `gamma`, `class_weight`).
- Grid thiếu `gamma` (`C`, `class_weight`).
- Grid chỉ có `C` (nhiều giá trị).
- Grid chỉ có `gamma` (nhiều giá trị).
- 8 trường hợp grid rỗng / tên tham số sai / value rỗng hoặc sai kiểu đều bị từ chối bằng `ValueError` trước khi load features hoặc fit.
- Khôi phục thông số mặc định đúng vào `best_pipeline` và ghi đúng `metadata.json` / `tuning_summary.json`.

---

## 4. Xác nhận bảo toàn & Phase tiếp theo

- Không chạy training trên dataset thật; model production giữ nguyên 100% SHA-256.
- **Phase tiếp theo:** **PHASE 5.3 — FIX BUG-15 (Class Integrity during Training & Metadata Consistency)** kết hợp xử lý sớm **OBS-01** (`feature_dim` validation).
