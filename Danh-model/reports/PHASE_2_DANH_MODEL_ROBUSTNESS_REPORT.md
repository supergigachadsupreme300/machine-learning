# PHASE 2 — DANH-MODEL ROBUSTNESS FIX REPORT

- **Ngày giờ thực hiện:** 2026-11-25 22:58 (+07:00)
- **Git HEAD trước fix:** `37a0de521090d719530c1af5b6c38c9b67851834`
- **Git HEAD sau fix:** `37a0de521090d719530c1af5b6c38c9b67851834` (không commit, không thay đổi lịch sử)
- **Git Status:** `?? Danh-model/`
- **Phạm vi Bug xử lý:** `BUG-05`, `BUG-07`, `BUG-08`, `BUG-09`, `BUG-10`

---

## 1. File đã sửa & tạo mới trong Phase 2

- Sửa:
  - `Danh-model/normalization.py`
  - `Danh-model/predict.py`
  - `Danh-model/camera_test.py`
  - `Danh-model/evaluate.py`
  - `Danh-model/train.py`
  - `Danh-model/extract_features.py`
- Tạo mới:
  - `Danh-model/tests/test_phase2_robustness.py` (33 regression tests)

---

## 2. Chi tiết khắc phục từng Bug

### BUG-05 — Corrupt File Reporting (`extract_features.py`)
- **Nguyên nhân gốc:** Trước khi fix, danh sách `corrupt_files` bị bỏ qua và JSON report chỉ ghi tổng số lượng `corrupt_images`.
- **Cách sửa:** Lưu trường `corrupt_files` (chứa `path`, `split`, `label`, `reason`, `detail`) vào báo cáo JSON cùng `corrupt_images` và cờ `corrupt_files_truncated` giới hạn bởi `MAX_FAILED_FILE_DETAILS = 500` để bảo vệ kích thước report với dataset lớn.
- **Kiểm chứng:** `test_bug05_corrupt_file_list_and_truncation_in_report` xác minh JSON output trên đĩa chứa đầy đủ đường dẫn, nguyên nhân, tổng số và hành vi cắt ngưỡng `max_failure_details=2` trên 3 ảnh lỗi.

### BUG-07 — Empty Split & Shape Mismatch Validation (`evaluate.py`)
- **Nguyên nhân gốc:** `evaluate.py` gọi trực tiếp `model.predict(X)` không kiểm tra split rỗng, lệch số lượng mẫu `X`/`y`/`subjects`, sai số chiều đặc trưng, hay nhãn ngoài miền.
- **Cách sửa:** Tách hàm `load_and_validate_split_features()` và `evaluate_split()`, kiểm tra trước `model.predict`:
  - Tồn tại đủ key `("X", "y", "subjects")`.
  - `X.ndim == 2` và `X.shape[1] == 63` (`FEATURE_DIM`), toàn bộ phần tử hữu hạn (`np.isfinite`).
  - `X.shape[0] > 0` và `y.shape[0] > 0` (nếu rỗng báo `ValueError("Cannot evaluate empty split...")`).
  - `X.shape[0] == y.shape[0] == subjects.shape[0]`.
  - `y` là 1D integer trong `[0, len(classes) - 1]`.
  - Đồng bộ kiểm tra artifact (`_load_and_validate_classes`, `_validate_pipeline`, `_validate_metadata_if_present`).
- **Kiểm chứng:** `test_bug07_evaluate_valid_and_missing_class_subset` và `test_bug07_evaluate_rejects_empty_and_mismatched_splits` PASS.

### BUG-08 — CLI & Parameter Validation (`predict.py`, `camera_test.py`, `train.py`, `extract_features.py`)
- **Nguyên nhân gốc:** Thiếu kiểm tra giới hạn `--threshold`, `--smooth`, `--camera`, `--cv-folds`, `--seed`; đặc biệt `GestureSmoother.__init__` âm thầm ép `max(1, stable_frames)` với giá trị sai.
- **Cách sửa:**
  - Tạo hàm dùng chung `validate_confidence_threshold()` (chỉ nhận số hữu hạn thuộc `[0.0, 1.0]`, từ chối `bool`, `NaN`, `Inf`) và `validate_stable_frames()` (chỉ nhận `int >= 1`, từ chối `bool`, `float`, `<= 0`).
  - Áp dụng trong `GesturePredictor.__init__`, `GestureSmoother.__init__`, CLI `predict.py`, và CLI `camera_test.py` (kèm kiểm tra `--camera >= 0`).
  - Bổ sung kiểm tra `--cv-folds >= 2` và `--seed >= 0` trong `train.py`, và chặn `bool` trong `_validate_failure_rate_arg()` của `extract_features.py`.
- **Kiểm chứng:** 16 test case tham số & CLI subprocess (`predict.py`, `camera_test.py`, `train.py`) đều PASS.

### BUG-09 — Normalization Validation (`normalization.py`)
- **Nguyên nhân gốc:** `np.ndarray` đi thẳng vào `.reshape(21, 3)` cho phép mảng `(63,)` hoặc `(7, 9)` lọt qua hoặc ném lỗi NumPy khó hiểu; đầu vào `Sequence` và `ndarray` kiểm tra bất nhất và không chặn `NaN`/`Inf` hay boolean.
- **Cách sửa:** Thống nhất toàn bộ qua `landmarks_to_array()` + `_extract_point_coords()`:
  - Bắt buộc đúng `21` landmarks và mỗi landmark có đúng `3` tọa độ `(x, y, z)` hữu hạn, không phải `bool`.
  - `np.ndarray` bắt buộc 2D shape `(21, 3)` và dtype số.
  - Giữ nguyên tuyệt đối kết quả tính toán toán học cho mọi đầu vào hợp lệ.
- **Kiểm chứng:** `test_bug09_valid_inputs_produce_identical_outputs` xác nhận `ndarray`, `list`, và `SimpleNamespace` cho vector chuẩn hóa giống hệt nhau; 12 test case input sai cấu trúc/shape/`NaN`/`Inf` đều ném `ValueError` nhất quán.

### BUG-10 — GestureSmoother Semantics & Dead State Removal (`predict.py`, `camera_test.py`)
- **Nguyên nhân gốc:**
  - Thuộc tính `_last_stable` chỉ được gán và xóa, không bao giờ đọc (dead state).
  - Docstring ghi sai *"above threshold"* dù không kiểm tra confidence và không nêu rõ semantics sau khi đạt `N` frame.
  - `max(1, stable_frames)` sửa âm thầm giá trị invalid.
- **Quyết định Semantics:** Qua kiểm tra `camera_test.py` (nơi duy nhất sử dụng `GestureSmoother`), smoother đóng vai trò **Continuous State Stabilizer** (duy trì phát nhãn ổn định trên mọi frame từ frame thứ `N` trở đi để hiển thị/giữ trạng thái, reset ngay khi gặp `None` hoặc đổi nhãn; không phải one-shot event emitter của virtual mouse controller).
- **Cách sửa:** Xóa bỏ hoàn toàn `_last_stable`; thêm thuộc tính công khai `run_label`, `run_count`, `is_stable`; kiểm tra chặt `update()` chỉ nhận `None` hoặc chuỗi khác rỗng; cập nhật docstring mô tả rõ cả 4 yếu tố nghiệp vụ và ranh giới với event emission.
- **Kiểm chứng:** `test_bug10_smoother_continuous_state_and_reset_semantics` PASS.

---

## 3. Kết quả kiểm thử (Verification)

Lệnh đã chạy:
```bash
python -m pytest Danh-model/tests/ -v
```
Kết quả thực tế:
- **51 passed, 0 failed** trong `12.27s` (`18` tests Phase 1 + `33` tests Phase 2, 14 cảnh báo `FutureWarning` của BUG-06 sẽ xử lý ở Phase 3).

---

## 4. Xác nhận bảo toàn Dataset & Artifacts gốc

- Không chạy `train.py` hay `extract_features.py` trên dataset thật.
- SHA-256 của toàn bộ `Danh-model/models/*` và `Danh-model/reports/evaluation_{val,test}.json` khớp 100% với baseline Phase 0.

---

## 5. Phase tiếp theo

**PHASE 3 — DEPENDENCY & REPRODUCIBILITY:**
- **BUG-06:** Đánh giá và xử lý cảnh báo deprecation của `SVC(probability=True)` trên `scikit-learn 1.9.1` (khảo sát `CalibratedClassifierCV(SVC(), ensemble=False)` trên mini fixture về `predict_proba`, `GridSearchCV`, thời gian fit, và bảo toàn tương thích model cũ).
- **BUG-12:** Tạo `Danh-model/requirements.txt` độc lập pin version đã kiểm chứng (có `joblib` và Python version), đồng thời bổ sung kiểm tra `sklearn_version` trong `metadata.json` khi load model (cảnh báo/từ chối theo chính sách rõ ràng + test khi thiếu metadata hoặc sai version).

Vui lòng xác nhận để tiến hành **PHASE 3**.
