# PHASE 5.3 — CLASS INTEGRITY FIX REPORT (BUG-15 & OBS-01)

- **Ngày giờ thực hiện:** 2026-11-26 00:03 (+07:00)
- **Git HEAD trước fix:** `37a0de521090d719530c1af5b6c38c9b67851834`
- **Git HEAD sau fix:** `37a0de521090d719530c1af5b6c38c9b67851834`
- **Bug & Observation xử lý:** `BUG-15` (Medium / P1) và `OBS-01` (Feature Dimension Validation)

---

## 1. File đã sửa & tạo mới

- Sửa:
  - `Danh-model/train.py` (tăng cường `load_features()`, thêm `validate_training_class_coverage()`, tham số tách biệt `allow_subset_classes=False`, kiểm tra post-fit consistency, cập nhật metadata `trained_class_ids`, `trained_classes`, `subset_mode`).
  - `Danh-model/predict.py` (cập nhật `_validate_metadata_if_present()` để hỗ trợ và kiểm tra chặt cả metadata production 11 lớp và metadata explicit subset mode).
  - `Danh-model/extract_features.py` (bổ sung cảnh báo nếu một lớp có `total > 0` nhưng `detected == 0`).
- Tạo mới:
  - `Danh-model/tests/test_phase5_3_class_integrity.py` (9 test cases).

---

## 2. Nguyên nhân gốc & Cách sửa

- **Nguyên nhân gốc (`BUG-15` & `OBS-01`):**
  - `load_features()` chỉ nạp `.npz` mà không kiểm tra `X.ndim == 2`, `X.shape[1] == 63`, empty/mismatch `X`/`y`/`subjects`, `NaN`/`Inf`, hoặc nhãn ngoài `[0, 10]`.
  - `train_and_tune()` không kiểm tra sự có mặt của toàn bộ `11` lớp và số mẫu tối thiểu mỗi lớp trước `GridSearchCV`, nhưng `metadata` lại ghi cứng `num_classes = 11` dù `pipeline.classes_` thực tế chỉ có 10 lớp.
- **Cách sửa:**
  1. `load_features()` xác thực đầy đủ key `("X", "y", "subjects")`, shape 2D `(N, 63)`, tính hữu hạn, khớp số mẫu, kiểu số nguyên của `y`, nhãn trong `[0, 10]` và `classes` khớp `CLASSES`.
  2. `validate_training_class_coverage()` ở chế độ mặc định (`allow_subset_classes=False`) fail-fast bằng `ValueError` trước `GridSearchCV` nếu thiếu bất kỳ lớp nào trong `CLASSES` ở `train` hoặc `val`, hoặc số mẫu/lớp `< max(cv_folds, calibration_cv)`.
  3. Tách riêng chế độ thử nghiệm `allow_subset_classes=True` (mặc định `False`), ghi chính xác `num_classes = len(fitted_class_ids)`, `trained_class_ids`, `trained_classes`, `subset_mode = True` vào metadata và kiểm tra đối chiếu sau `fit()`.

---

## 3. Kiểm thử thực tế (Verification)

Lệnh chạy:
```bash
python -m pytest Danh-model/tests/test_phase5_3_class_integrity.py -v
```
Kết quả: **9 passed, 0 failed** (`6.19s`), gồm:
- Đủ 11 lớp → PASS, metadata khớp `num_classes=11`, `trained_class_ids=[0..10]`, `subset_mode=False`.
- Thiếu lớp ID `0`, `5`, `10` → FAIL-FAST với `ValueError` trước `GridSearchCV.fit` (xác minh bằng monkeypatch cấm `GridSearchCV.fit`, không sinh artifact).
- Chế độ `allow_subset_classes=True` → tạo model 10 lớp với `metadata["num_classes"] == 10` và load/predict chính xác bằng `GesturePredictor`.
- Nhãn ngoài miền (`11`), lệch sample `X`/`y`, `X` rỗng, số mẫu/lớp `< cv_folds` → đều từ chối bằng `ValueError`.
- `OBS-01`: `X` có `62` hoặc `64` chiều bị từ chối bằng `ValueError`, `63` chiều PASS.

---

## 4. Xác nhận bảo toàn & Phase tiếp theo

- Không chạy training trên dataset thật; model production giữ nguyên 100% SHA-256.
- **Phase tiếp theo:** **PHASE 5.4 — INVESTIGATE & RESOLVE OBSERVATIONS (`OBS-02`, `OBS-03`, `OBS-04`)**.
