# PHASE 20 — LOW/INFO CLOSURE REPORT (`Danh-model/` ONLY)

**Date:** 2026-11-30  
**Scope:** `D:\MayHoc\machine-learning\Danh-model\` ONLY  
**Runtime:** Windows 64-bit, Python 3.14.8 (`C:\Python314\python.exe`), pytest 9.1.1, scikit-learn 1.9.1, mediapipe 0.10.35

---

## 1. Executive Summary

Phase 20 đã xử lý và đóng toàn bộ các finding LOW/INFO còn lại từ `QA_AUDIT_DANH_MODEL_V8.md` (`QA7-08`, `QA7-09`, `QA7-10`, `QA7-11`, `AUD-11-02`) mà **không** retrain model, **không** thay đổi dataset, và **không** làm biến đổi bất kỳ artifact nào trong `Danh-model/models/`.

- **Kết quả kiểm thử:** Full suite tăng từ `278 passed` lên **`294 passed, 0 failed, 0 skipped`** trong `61.05s`.
- **Artifact integrity:** Toàn bộ 7 file trong `Danh-model/models/` giữ nguyên SHA-256 bit-for-bit so với baseline trước Phase 20.
- **Verdict:** **PASS** (đối với mục tiêu đóng QA7-08..11 và AUD-11-02 trong phạm vi offline).

---

## 2. Baseline Findings

Trước khi chỉnh sửa Phase 20:
- `pytest`: `278 passed, 0 failed`.
- Active model: `Danh-model/models/best_svm_pipeline.joblib` (`807,709` bytes, SHA-256 `0a65457419156ecaa6138fb85fd304b03b3989751f6c4d9ce3f02c9285bf367d`, 12 classes).
- Các finding đang OPEN từ `QA_AUDIT_DANH_MODEL_V8.md`:
  - `QA7-08` (LOW): `normalization.py` chấp nhận mảng `complex` qua `np.issubdtype(..., np.number)` và âm thầm cast sang `float32`; `train.py` / `evaluate.py` / `predict.py` chưa chặn dtype phức.
  - `QA7-09` (LOW): Docstring của `predict.py` và `GesturePredictor` mô tả ổn định theo thời gian trong khi `GesturePredictor.predict_bgr()` chạy stateless đơn khung hình.
  - `QA7-10` (LOW): `extract_features.py` lưu `sample.path.name` (chỉ basename) vào mảng `paths` của `.npz`.
  - `QA7-11` (LOW): `train.py` gọi `f1_score(..., average="macro"|"weighted")` thiếu `zero_division=0` so với `evaluate.py`; `camera_test.py` tính `estimated_max_fps` bằng `1e-6` ngay cả khi `frames_processed == 0`.
  - `AUD-11-02` (LOW/INFO): Một số báo cáo lịch sử 11 lớp (`V5`, `V6`, `V7`, `2026-11-27`, `PHASE_5`, `PHASE_11`, `PHASE19`) chưa có banner `SUPERSEDED`, và `LIVE_TEST_LOG_TEMPLATE.md` vẫn liệt kê 11 cử chỉ.

*(Lưu ý `QA7-12` INFO trong V8 về tên trường `requested_coordinates` trong JSONL telemetry giữ nguyên schema để bảo toàn tương thích ngược với các bài test/tool phân tích Phase 15–18.)*

---

## 3. QA7-08 Resolution (Complex-array silent cast)

- **Nguyên nhân:** `np.issubdtype(dtype, np.number)` trả về `True` với `complex64`/`complex128`, nên `np.asarray(..., dtype=np.float32)` tự động bỏ phần ảo.
- **Thay đổi:**
  - `Danh-model/normalization.py`: Từ chối tường minh `complex` / `np.complexfloating` trong `_extract_point_coords()` và `landmarks_to_array()` bằng `ValueError` trước khi chuyển sang `float32`.
  - `Danh-model/train.py`: Chặn `np.issubdtype(X.dtype, np.complexfloating)` trong `load_features()` và `rotate_landmarks_xy()`.
  - `Danh-model/evaluate.py`: Chặn `np.issubdtype(X.dtype, np.complexfloating)` trong `load_and_validate_split_features()`.
  - `Danh-model/predict.py`: Chặn `np.issubdtype(features.dtype, np.complexfloating)` trong `_predict_proba_from_features()`.
- **Biểu diễn 63D:** Không đổi (`(21, 3)` -> `(63,)`, `float32`).
- **Tests:** 9 test case trong `tests/test_phase20_low_info_closure.py` kiểm tra real-valued hợp lệ, complex `imag != 0` và `imag == 0` (`complex64`, `complex128`, sequence, object, `load_features`, `evaluate`, `rotate_landmarks_xy`, `_predict_proba_from_features`).

---

## 4. QA7-09 Resolution (Smoother contract & documentation)

- **Phân tích kiến trúc:**
  - **Probability smoothing:** Không áp dụng trong pipeline (mỗi frame dùng `predict_proba` trực tiếp).
  - **Stateless single-frame gating:** `GesturePredictor.predict_bgr()` phân loại từng ảnh/frame độc lập với `confidence_threshold` (`0.70`) và OOD `kernel_similarity` (`0.30`).
  - **Consecutive-frame confirmation (Gesture stabilization):** `GestureSmoother` (`predict.py`) được gọi ở tầng caller (`camera_test.py`, `virtual_mouse.py`), yêu cầu `stable_frames` liên tiếp khớp nhãn trước khi phát trạng thái ổn định liên tục.
  - **Action debouncing / smoothing:** `GestureCommandManager` + `CursorSmoother` (`gesture_manager.py`).
- **Thay đổi:** Cập nhật docstring của `Danh-model/predict.py` (module và `GesturePredictor`) phản ánh đúng kiến trúc hiện hành; giữ nguyên 100% hành vi runtime để bảo toàn tương thích ngược.
- **Tests:** `test_qa7_09_predictor_is_stateless_and_smoother_performs_consecutive_confirmation` (xác nhận `GesturePredictor.predict_bgr()` stateless qua các ảnh thật `CLICK` & `RIGHT_CLICK` và `GestureSmoother` xác nhận theo chuỗi frame liên tiếp).

---

## 5. QA7-10 Resolution (Basename-only cache paths)

- **Nguyên nhân:** `extract_features.py` ghi `sample.path.name` vào `paths_list`, khiến các file trùng tên ở hai thư mục class khác nhau không phân biệt được trong mảng `paths` của cache `.npz`.
- **Thay đổi:**
  - `Danh-model/extract_features.py`: Thêm hàm `normalize_sample_cache_key(sample_path, split_root=..., split_name=..., fallback_label=...)` tạo khóa POSIX chuẩn hóa dạng `<CLASS>/<filename>` (ví dụ `CLICK/A__img.jpg`), và sử dụng trong `extract_split_features()`.
  - `Danh-model/tests/test_phase6_independent_qa.py`: Dùng `Path(str(name)).name` khi kiểm tra prefix subject để tương thích cả cache cũ đã ship (basename) lẫn cache mới (`<CLASS>/<filename>`).
- **Tests:** `test_qa7_10_cache_paths_distinguish_same_basename_and_normalize_unicode` kiểm tra 12 class dùng cùng tên file có dấu cách + tiếng Việt (`A__ảnh trùng tên.jpg`), chuẩn hóa path chứa `..`, cache hit/miss với `compute_split_fingerprint`, và giữ nguyên 63D features.

---

## 6. QA7-11 Resolution (Zero-division inconsistency)

- **Kiểm tra toàn bộ phép chia:**
  - `train.py` (`f1_score` trên Validation): Bổ sung `zero_division=0` cho cả `average="macro"` và `average="weighted"`, đồng bộ 100% với `evaluate.py` và `classification_report(..., zero_division=0)`.
  - `camera_test.py` (`run_camera_loop`): Sửa `estimated_max_fps` trả về `0.0` khi `latencies_ms` rỗng / `mean_ms <= 0` thay vì chia cho `1e-6` ra `1e9`.
  - `normalization.py` (`normalize_landmarks`), `evaluate.py` (`save_confusion_matrix_plot`), `gesture_manager.py` (`CursorSmoother`), `extract_features.py`: Đã có guard hợp lý cho degenerate/zero-sum và reject `NaN`/`Inf` trước phép chia.
- **Tests:** `test_qa7_11_normalization_zero_near_zero_normal_degenerate_and_non_finite` và `test_qa7_11_train_and_eval_zero_division_policy_and_cm_zero_row`.

---

## 7. AUD-11-02 Resolution (Stale report snapshots)

- Không xóa hoặc sửa số liệu lịch sử bên trong các báo cáo cũ.
- Thêm banner `> **SUPERSEDED (historical snapshot ...)**` kèm timestamp (`2026-11-30`), hash model 12 lớp hiện hành (`0a65457419156ecaa6138fb85fd304b03b3989751f6c4d9ce3f02c9285bf367d`) và liên kết tới `PHASE20_LOW_INFO_CLOSURE_REPORT.md` & `PHASE21_RIGHT_CLICK_ACCEPTANCE_REPORT.md` cho 8 báo cáo lịch sử:
  - `QA_AUDIT_DANH_MODEL_V5.md`, `QA_AUDIT_DANH_MODEL_V6.md`, `QA_AUDIT_DANH_MODEL_V7.md`, `QA_INDEPENDENT_AUDIT_2026-11-27.md`, `PHASE_5_MODEL_EVALUATION_REPORT.md`, `PHASE_11_INDEPENDENT_ACCEPTANCE_AUDIT_REPORT.md`, `PHASE19_FINAL_REPORT.md`, `PHASE19_NEW_MODEL_ARTIFACT_VERIFICATION.md`.
- Cập nhật `Danh-model/reports/LIVE_TEST_LOG_TEMPLATE.md` lên đủ 12 cử chỉ (thêm `RIGHT_CLICK`).

---

## 8. Files Changed

- Source (`Danh-model/`):
  - `Danh-model/normalization.py`
  - `Danh-model/predict.py`
  - `Danh-model/extract_features.py`
  - `Danh-model/train.py`
  - `Danh-model/evaluate.py`
  - `Danh-model/camera_test.py`
- Tests (`Danh-model/tests/`):
  - `Danh-model/tests/test_phase20_low_info_closure.py` *(mới — 13 tests)*
  - `Danh-model/tests/test_phase21_right_click_acceptance.py` *(mới — 3 tests)*
  - `Danh-model/tests/test_phase6_independent_qa.py` *(cập nhật tương thích path)*
- Reports (`Danh-model/reports/`):
  - 8 file báo cáo lịch sử gắn banner `SUPERSEDED`, `LIVE_TEST_LOG_TEMPLATE.md`, `PHASE20_LOW_INFO_CLOSURE_REPORT.md`, `PHASE21_RIGHT_CLICK_ACCEPTANCE_REPORT.md`.

---

## 9. Regression Tests

- **Trước Phase 20:** `278 passed, 0 failed`
- **Sau Phase 20 + Phase 21 (`C:\Python314\python.exe -m pytest d:\MayHoc\machine-learning\Danh-model\tests -q -ra --tb=short`):**
  - **Total:** `294`
  - **Passed:** `294`
  - **Failed:** `0`
  - **Skipped:** `0`
  - **Runtime:** `61.05s`
  - *(1 `RuntimeWarning` dự kiến từ `test_phase15_telemetry_write_failure_does_not_crash_loop` kiểm tra `QA7-06`.)*

---

## 10. Independent Verification

Xác nhận toàn bộ 7 artifact trong `Danh-model/models/` **không thay đổi SHA-256** trước và sau Phase 20:
- `best_svm_pipeline.joblib` (`807,709` B): `0a65457419156ecaa6138fb85fd304b03b3989751f6c4d9ce3f02c9285bf367d`
- `classes.json` (`200` B): `64b793988bb5da92fe5824be684283f4411baf09bfcf0633b5dcee4160c6ca79`
- `metadata.json` (`2,247` B): `bebff44a750f8d1658af7f6c0805e0bbc181efef6346ab29710afca169da9f31`
- `extraction_manifest.json` (`1,725` B): `9352b10331d24ce1d12ec6869c102bd0a2079c78cb3bf78afe6ee541e596babf`
- `features_train.npz` (`1,679,940` B): `30a53041e44c6af6c0e890c7783fb1d19f8aa352a14f65161bf9c0d9dca78ba5`
- `features_val.npz` (`334,349` B): `81aba54575736368f3980e6de1898f19462745746e9e6c96a18e1b33505d2c89`
- `features_test.npz` (`676,162` B): `5c298fb44e2239d453ee1eaae82d30846e3a7ac5837aeb9d9d33ca2b8399f3b9`

---

## 11. Remaining Risks

- Các cache `.npz` hiện tại trong `Danh-model/models/` được giữ nguyên theo chính sách không retrain/không ghi đè artifact, nên mảng `paths` bên trong `.npz` hiện hành vẫn ở định dạng basename cũ cho đến lần extract tiếp theo (code mới sẽ tự ghi dạng `<CLASS>/<filename>`).
- Chưa chạy `--live` và chưa kiểm thử webcam thực tế (chi tiết xem `PHASE21_RIGHT_CLICK_ACCEPTANCE_REPORT.md`).

---

## 12. Final Verdict

**PASS** *(QA7-08, QA7-09, QA7-10, QA7-11 và AUD-11-02 đã được xử lý, kiểm thử đầy đủ và không phát sinh regression).*
