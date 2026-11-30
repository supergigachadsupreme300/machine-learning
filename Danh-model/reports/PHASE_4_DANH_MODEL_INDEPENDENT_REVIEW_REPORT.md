# PHASE 4 — DANH-MODEL INDEPENDENT REVIEW REPORT

- **Ngày giờ thực hiện:** 2026-11-25 23:29 (+07:00)
- **Git HEAD trước toàn bộ chuỗi QA:** `37a0de521090d719530c1af5b6c38c9b67851834`
- **Git HEAD sau review:** `37a0de521090d719530c1af5b6c38c9b67851834` (không commit, không push, không thay đổi lịch sử)
- **Git diff trên các file tracked ngoài phạm vi:** Rỗng (`0` thay đổi; `git status -s -u` chỉ liệt kê `?? Danh-model/...`)

---

## 1. Đánh giá độc lập theo 10 tiêu chí (Independent Review Checklist)

| STT | Tiêu chí kiểm tra độc lập | Kết quả | Bằng chứng kiểm chứng |
|:---:|:---|:---:|:---|
| 1 | **Có sửa đúng nguyên nhân gốc không?** | **ĐẠT** | Toàn bộ 12 lỗi đều sửa đúng root cause: `pipeline.classes_[best_idx]` thay cho index trực tiếp (`BUG-01`), validation chữ ký/kiểu/nội dung artifact & metadata (`BUG-02`, `BUG-12`), `Path.read_bytes() + cv2.imdecode` cho Unicode (`BUG-03`), tracking chi tiết & ngưỡng lỗi (`BUG-04`, `BUG-05`), `CalibratedClassifierCV(ensemble=False)` (`BUG-06`), guard split rỗng & mismatch (`BUG-07`), validation tham số không ép kiểu âm thầm (`BUG-08`), shape/finite validation đồng nhất (`BUG-09`), xóa dead state & chuẩn hóa semantics (`BUG-10`), `validate_split_integrity(strict=True)` (`BUG-11`). |
| 2 | **Có tạo regression không?** | **ĐẠT** | `56/56` regression tests thuộc Phase 1–3 PASS toàn bộ (`19.44s`, `0` warnings); model production `best_svm_pipeline.joblib` và dataset thật `data/split` kiểm tra tương thích thành công. |
| 3 | **Có silent failure còn tồn tại không?** | **ĐẠT** | Đã loại bỏ tất cả cơ chế nuốt lỗi hoặc fallback âm thầm: thiếu `classes.json` báo lỗi thay vì fallback; thiếu `metadata.json` hoặc lệch `sklearn` `major.minor` từ chối mặc định; `GestureSmoother` bỏ `max(1, stable_frames)`; dataset rỗng/lớp thừa bị từ chối ở `strict=True`; extraction fail vượt ngưỡng hoặc `0%` detection dừng với `RuntimeError`. |
| 4 | **Mapping nhãn có an toàn không?** | **ĐẠT** | `GesturePredictor._predict_from_features` ánh xạ qua `int(self.pipeline.classes_[best_idx]) -> self.classes[class_id]`; `classes.json` bắt buộc khớp `CLASSES`; test parametrized chứng minh an toàn khi thiếu lớp ID `0`, `5`, hoặc `10`. |
| 5 | **Dataset integrity có được bảo vệ không?** | **ĐẠT** | `load_split_samples(..., strict=True)` từ chối thiếu lớp, lớp rỗng, lớp thừa (`NEUTRAL`), file lạ trong split root và file không phải ảnh; hỗ trợ chế độ `strict=False` để báo cáo. Đã kiểm tra read-only trên dataset thật (`4.662 / 823 / 1.211` ảnh) đạt `is_valid=True`. |
| 6 | **Extraction report có truy vết được không?** | **ĐẠT** | `extract_split_features()` ghi rõ tổng ảnh, số detect, phân loại 4 nguyên nhân (`no_hand_detected`, `corrupt_image`, `read_error`, `processing_error`), tỷ lệ lỗi từng lớp/split, danh sách `failed_files` và `corrupt_files` kèm đường dẫn/nguyên nhân và cờ `truncated`. |
| 7 | **Artifact có được bảo vệ không?** | **ĐẠT** | Toàn bộ 11 tệp artifact và báo cáo gốc trong `Danh-model/models/` & `Danh-model/reports/` giữ nguyên SHA-256 tuyệt đối so với Phase 0 (không chạy `train.py`/`extract_features.py` trên dữ liệu thật). |
| 8 | **Requirements có tái lập được môi trường không?** | **ĐẠT** | `Danh-model/requirements.txt` pin đầy đủ các gói thực sự dùng (`numpy==2.5.4`, `pandas==2.3.3`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `opencv-python==5.0.0.93`, `mediapipe==0.10.35`, `matplotlib==3.11.2`, `pytest==9.1.1`), ghi rõ Python hỗ trợ (`>=3.10,<3.15`, verified `3.14.8`), không kéo phụ thuộc module khác. |
| 9 | **Các file ngoài phạm vi có bị thay đổi không?** | **ĐẠT** | `Quy-model/`, `data/`, `machine_learning/`, `functions/` và lịch sử Git hoàn toàn nguyên vẹn (`git diff --stat` rỗng). |
| 10 | **Có thay đổi kết quả normalization hoặc semantics prediction ngoài ý muốn không?** | **ĐẠT** | `normalize_landmarks` giữ nguyên công thức toán học (chứng minh qua `test_bug09_valid_inputs_produce_identical_outputs`); `GestureSmoother` giữ nguyên continuous state semantics phù hợp `camera_test.py` và xóa `_last_stable` dư thừa. |

---

## 2. Bảng tổng kết Verdict (BUG-01 đến BUG-12)

| BUG | Severity | Root Cause | Fix Status | Regression Test | Verdict |
|:---|:---|:---|:---|:---|:---|
| **BUG-01** | Critical | `predict.py` index trực tiếp `self.classes[best_idx]` thay vì `pipeline.classes_[best_idx]`; `evaluate.py` thiếu cố định `labels`. | Fixed (`predict.py`, `evaluate.py`) | `test_bug01_label_mapping_handles_full_and_subset_models` (6 cases) | **FIXED & VERIFIED** |
| **BUG-02** | Critical | Thiếu validate `classes.json`, `pipeline.classes_`, `predict_proba`, `metadata.json` và fallback âm thầm khi thiếu file. | Fixed (`predict.py`) | `test_bug02_*` (6 test functions) | **FIXED & VERIFIED** |
| **BUG-03** | Critical | `cv2.imread()` lỗi trên đường dẫn Unicode/tiếng Việt trên Windows. | Fixed (`dataset.py`, `extract_features.py`, `predict.py`) | `test_bug03_unicode_path_reading_and_extraction`, `test_bug03_predict_cli_handles_unicode_path` | **FIXED & VERIFIED** |
| **BUG-04** | Critical | Ảnh không detect tay bị loại âm thầm, thiếu phân loại lỗi, danh sách file và ngưỡng dừng. | Fixed (`extract_features.py`, `config.py`) | `test_bug04_extraction_tracks_reasons_and_thresholds`, `test_bug04_extraction_warns_and_aborts_above_thresholds` | **FIXED & VERIFIED** |
| **BUG-05** | Medium | Báo cáo extraction chỉ lưu `len(corrupt_files)`, mất danh sách đường dẫn và nguyên nhân. | Fixed (`extract_features.py`) | `test_bug05_corrupt_file_list_and_truncation_in_report` | **FIXED & VERIFIED** |
| **BUG-06** | Medium | `SVC(probability=True)` bị deprecated từ `scikit-learn 1.9` (phát `FutureWarning`). | Fixed (`config.py`, `train.py`: `CalibratedClassifierCV(SVC, ensemble=False)`) | `test_bug06_calibrated_svm_train_and_tune_no_deprecation_warnings` (mini fixture; *chưa retrain trên dataset thật theo quy tắc bảo toàn*) | **FIXED & VERIFIED** |
| **BUG-07** | High | `evaluate.py` không kiểm tra split rỗng, lệch mẫu `X`/`y`, sai shape/dimension trước `model.predict()`. | Fixed (`evaluate.py`) | `test_bug07_evaluate_valid_and_missing_class_subset`, `test_bug07_evaluate_rejects_empty_and_mismatched_splits` | **FIXED & VERIFIED** |
| **BUG-08** | Medium | Thiếu kiểm tra `--threshold` `[0, 1]`, `--smooth >= 1`, `--camera >= 0`, `--cv-folds >= 2`; sửa âm thầm `max(1, stable_frames)`. | Fixed (`predict.py`, `camera_test.py`, `train.py`, `extract_features.py`) | `test_bug08_rejects_invalid_*`, `test_bug08_cli_rejects_invalid_flags` (16 cases) | **FIXED & VERIFIED** |
| **BUG-09** | High | `normalization.py` validate bất nhất giữa `ndarray` (reshape lỏng) và `Sequence`, không chặn `NaN`/`Inf`/`bool`. | Fixed (`normalization.py`) | `test_bug09_valid_inputs_produce_identical_outputs`, `test_bug09_consistent_rejection_of_malformed_landmarks` (13 cases) | **FIXED & VERIFIED** |
| **BUG-10** | Medium | `GestureSmoother._last_stable` là state chết, docstring sai và thiếu phân biệt state vs event emission. | Fixed (`predict.py`, verified với `camera_test.py`) | `test_bug10_smoother_continuous_state_and_reset_semantics` | **FIXED & VERIFIED** |
| **BUG-11** | Critical | `dataset.py` chấp nhận lớp rỗng, bỏ qua lớp thừa và file không hợp lệ. | Fixed (`dataset.py`) | `test_bug11_dataset_integrity_checks`, `test_bug11_real_dataset_split_integrity_read_only` | **FIXED & VERIFIED** |
| **BUG-12** | Medium | Thiếu `Danh-model/requirements.txt` và không kiểm tra `sklearn_version`/metadata khi load artifact. | Fixed (`requirements.txt`, `predict.py`, `evaluate.py`, `README.md`) | `test_bug12_*` (4 test functions) | **FIXED & VERIFIED** |

---

## 3. Bằng chứng xác minh toàn cục & SHA-256

### 3.1. Lệnh kiểm chứng cuối cùng
- `python -m py_compile Danh-model/config.py Danh-model/dataset.py Danh-model/normalization.py Danh-model/extract_features.py Danh-model/train.py Danh-model/evaluate.py Danh-model/predict.py Danh-model/camera_test.py` → **Exit code 0**.
- `python -m pytest Danh-model/tests/ -v` → **56 passed, 0 failed, 0 warnings** (`19.44s`).

### 3.2. Xác nhận SHA-256 Artifacts & Reports gốc không đổi 100%

| File | SHA-256 (Phase 0 Baseline == Phase 4 Post-Review) | Trạng thái |
|:---|:---|:---:|
| `Danh-model/models/best_svm_pipeline.joblib` | `6B93196F226328D8CB7D977DBA67D7D27E906839FA502F66B1A9C40C2757DAC2` | Bảo toàn |
| `Danh-model/models/classes.json` | `8422F1B8D4E6CB4F5C06FA13F9E8E891DDC40B2F3DFBE1E062721C386AA872AA` | Bảo toàn |
| `Danh-model/models/metadata.json` | `F46DC2058953890C21F2C8F9012929FAC343E7154E50705B9BC8B487A0507B6C` | Bảo toàn |
| `Danh-model/models/features_train.npz` | `8BAFF924E921227981778B490CE44D50036995CAC588E2A8B76E88482812304B` | Bảo toàn |
| `Danh-model/models/features_val.npz` | `B31C47B4AB477C221EEDE86B2A5FA584B8AD17A4BEAB66AE1147E02098538249` | Bảo toàn |
| `Danh-model/models/features_test.npz` | `88D80D3BE962B10AEE7BDE7204E4A2E94D674DADB811A8220A39BE6F78509193` | Bảo toàn |
| `Danh-model/reports/evaluation_val.json` | `9F095107D31C0AEAB722F53064D0A710A297A69CAA0C72F783D7D84519D6F1FA` | Bảo toàn |
| `Danh-model/reports/evaluation_test.json` | `E5950737220CCCD0BFF83CD64E5A86A81F1FD05EAC5683C71D55C4672394C5DE` | Bảo toàn |
| `Danh-model/reports/feature_extraction_summary.json` | `EB0AEC39FFA487200BA376CAB629F5026D7B7B65137FB8ADD50169459E3D8807` | Bảo toàn |
| `Danh-model/reports/tuning_summary.json` | `9DB469297B56479F232CBCE8887C2AFFDD996E5DC30C9D94677FE3C1FB92D02E` | Bảo toàn |
| `Danh-model/reports/cv_results.csv` | `72C7A354B27F033256AC5978B5B988F42B2875A94C54EE02B4625CB8DB7B8445` | Bảo toàn |

---

## 4. Vấn đề còn lưu ý & Đề xuất bước tiếp theo

1. **Đề xuất Retrain có kiểm soát (tùy chọn):**
   - `best_svm_pipeline.joblib` hiện tại trên đĩa được huấn luyện trước QA Fix bằng `SVC(probability=True)` (`Val Acc = 99,24%`, `Test Acc = 93,97%`).
   - `train.py` sau fix sử dụng `CalibratedClassifierCV(SVC(kernel='rbf'), method='sigmoid', cv=5, ensemble=False)` (không còn deprecation warning trên `sklearn 1.9.1`). Nếu muốn đồng bộ model production theo `train.py` mới và đo lại toàn bộ metrics Val/Test thực tế cho cấu hình `CalibratedClassifierCV`, cần phê duyệt riêng để chạy lại `python Danh-model/train.py` và `evaluate.py`.
2. **Bước tiếp theo trong lộ trình Virtual Mouse:**
   - **PHASE 6 — REAL-TIME RECOGNITION:** Kiểm thử `python Danh-model/camera_test.py` trên webcam thực tế ở chế độ chỉ hiển thị (chưa điều khiển chuột).
   - **PHASE 7 — VIRTUAL MOUSE INTEGRATION:** Xây dựng tầng điều khiển chuột ảo (cursor smoothing, gesture command manager với debounce/cooldown, failsafe) sau khi Phase 6 đạt yêu cầu.
