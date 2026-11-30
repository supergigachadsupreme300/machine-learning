# PHASE 19 — QA27-08 FIX REPORT (`Danh-model/` ONLY)

**Defect ID:** `QA27-08` (LOW, `train.py`)  
**Trạng thái hiện tại:** **`FIXED_VERIFIED`**

---

## 1. Mô tả lỗi & Nguyên nhân gốc

Trong [train.py](file:///d:/MayHoc/machine-learning/Danh-model/train.py), cả `rotate_landmarks_xy()`, `augment_class_rotations()`, lẫn `train_and_tune()` trước đây chỉ ép `float(angle)` và lọc `float(a) != 0.0`:
- `float('nan') != 0.0` và `float('inf') != 0.0` đều trả `True`, nên góc không hữu hạn đi thẳng vào `np.cos/np.sin` tạo vector đặc trưng chứa `NaN`/`Inf`.
- Gọi `train_and_tune(..., zoom_in_tilt_angles=[float('nan')])` gây lỗi muộn bên trong `GridSearchCV`: `ValueError: All the 2 fits failed` sau khi đã tốn thời gian chạy pipeline.

---

## 2. Sửa lỗi tối thiểu đã áp dụng

Thêm 2 helper kiểm tra tập trung trong [train.py](file:///d:/MayHoc/machine-learning/Danh-model/train.py):
- `validate_tilt_angle(angle)`: chặn `bool`/`np.bool_`, kiểu không phải số, và mọi giá trị không hữu hạn (`not math.isfinite(val)` → `NaN`, `+Inf`, `-Inf`), ném ngay `ValueError(f"Tilt angle must be finite (cannot be NaN or Inf), got {angle!r}.")`.
- `validate_tilt_angles(raw_angles)`: xác nhận `raw_angles` là `Sequence` (không phải `str`/`bytes`) và kiểm tra **mọi** phần tử ngay trước khi lọc `!= 0.0` hoặc bỏ qua lớp không khớp.
- Gọi tại cả 3 điểm đầu vào API: `rotate_landmarks_xy()`, `augment_class_rotations()`, và `train_and_tune()` (cả `class_tilt_angles` và `zoom_in_tilt_angles`). Không sửa CLI defaults hay thuật toán xoay góc hữu hạn.

---

## 3. Kiểm chứng sau khi sửa

- **Regression tests** trong [test_qa27_defects.py](file:///d:/MayHoc/machine-learning/Danh-model/tests/test_qa27_defects.py) (`67 passed in 3.18s`):
  - `test_qa27_08_non_finite_or_invalid_tilt_angle_rejected_at_all_apis`: parametrize qua `nan`, `inf`, `-inf`, `True`, `False`, `"30"`, `None` trên `rotate_landmarks_xy`, `augment_class_rotations`, `augment_zoom_in_rotations`, và `train_and_tune` (không tạo artifact model).
  - `test_qa27_08_valid_positive_negative_zero_finite_angles_stay_finite`: xác nhận góc âm/dương/`0.0` vẫn tạo tensor `float32` hữu hạn 100%.
- **Re-run QA27-08 probes độc lập:**
  - `augment_nan`, `augment_inf`, `augment_ninf`, `rotate_nan`, `train_and_tune_nan` đều trả `ValueError: Tilt angle must be finite (cannot be NaN or Inf), got ...` và `model_exists: False`.
- **QA findings cập nhật:** [qa_findings_2026-11-27.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/qa_findings_2026-11-27.json) chuyển `QA27-08` thành `FIXED_VERIFIED`.
