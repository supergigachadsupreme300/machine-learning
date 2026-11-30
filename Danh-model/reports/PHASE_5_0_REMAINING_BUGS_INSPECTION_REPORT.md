# PHASE 5.0 — REMAINING BUGS INSPECTION REPORT

- **Ngày giờ thực hiện:** 2026-11-26 00:00 (+07:00)
- **Git Branch & HEAD:** `master` @ `37a0de521090d719530c1af5b6c38c9b67851834`
- **Git Status:** Chỉ chứa `Danh-model/` (tracked files của toàn bộ repository sạch 100%)
- **File mã nguồn đã sửa:** `0` (Read-Only Inspection)
- **`pip check`:** `No broken requirements found.`

---

## 1. Baseline Artifacts & Checksums (Bảo toàn nguyên vẹn)

| File | SHA-256 | LastWriteTime |
|:---|:---|:---|
| `models/best_svm_pipeline.joblib` | `6B93196F226328D8CB7D977DBA67D7D27E906839FA502F66B1A9C40C2757DAC2` | 11/25/2026 3:01 PM |
| `models/classes.json` | `8422F1B8D4E6CB4F5C06FA13F9E8E891DDC40B2F3DFBE1E062721C386AA872AA` | 11/25/2026 3:01 PM |
| `models/metadata.json` | `F46DC2058953890C21F2C8F9012929FAC343E7154E50705B9BC8B487A0507B6C` | 11/25/2026 3:01 PM |
| `models/features_train.npz` | `8BAFF924E921227981778B490CE44D50036995CAC588E2A8B76E88482812304B` | 11/25/2026 2:59 PM |
| `models/features_val.npz` | `B31C47B4AB477C221EEDE86B2A5FA584B8AD17A4BEAB66AE1147E02098538249` | 11/25/2026 2:59 PM |
| `models/features_test.npz` | `88D80D3BE962B10AEE7BDE7204E4A2E94D674DADB811A8220A39BE6F78509193` | 11/25/2026 3:00 PM |

---

## 2. Kết quả tái hiện độc lập 3 lỗi mới (BUG-13, BUG-14, BUG-15)

### 2.1. BUG-13 — [HIGH / P0] Unicode CLI Output Crash trên Windows `cp1252`
- **Vị trí:** `Danh-model/predict.py:482-495` (`print(json.dumps(..., ensure_ascii=False))`).
- **Tái hiện thực tế:**
  Chạy `test_bug03_predict_cli_handles_unicode_path` với `PYTHONIOENCODING=cp1252`:
  ```text
  File "C:\Python314\Lib\encodings\cp1252.py", line 19, in encode
  UnicodeEncodeError: 'charmap' codec can't encode character '\u01b0' in position 124: character maps to <undefined>
  Exit code: 1 (stdout rỗng)
  ```
- **Nguyên nhân gốc:** `predict.py` gọi `print(json.dumps(..., ensure_ascii=False))` trực tiếp ra `sys.stdout`. Trên Windows console/pipe sử dụng encoding `cp1252` (hoặc bất kỳ codec non-UTF-8 nào), ký tự Unicode tiếng Việt trong đường dẫn `image` gây `UnicodeEncodeError` ngay khi ghi stdout, dù quá trình đọc ảnh và suy luận đã thành công.
- **Kỳ vọng:** Output JSON thành công với mọi encoding console (`cp1252`, `UTF-8`, piped, redirected), không mất cấu trúc JSON hay dữ liệu Unicode khi có thể xuất UTF-8, và không lỗi nếu stream không hỗ trợ `reconfigure()`.
- **Ảnh hưởng tới 12 bug cũ:** Liên quan trực tiếp tới `BUG-03` (một nửa đường dẫn Unicode ở khâu đọc đã sửa, nhưng khâu xuất CLI bị gãy trên `cp1252`).

### 2.2. BUG-14 — [MEDIUM / P1] `train_and_tune(param_grid=...)` ném `KeyError` với custom grid thiếu khóa
- **Vị trí:** `Danh-model/train.py:151-154`:
  ```python
  best_C = best_params["svm__estimator__C"]
  best_gamma = best_params["svm__estimator__gamma"]
  best_cw = best_params["svm__estimator__class_weight"]
  ```
- **Tái hiện thực tế:** Truyền `param_grid={"svm__estimator__C": [1.0]}` trên dữ liệu synthetic `66 × 63`:
  - `GridSearchCV` chạy hoàn tất, sau đó ném `KeyError: "'svm__estimator__gamma'"`.
- **Nguyên nhân gốc:** `train_and_tune()` hardcode truy cập cả 3 khóa trong `grid_search.best_params_` sau khi `GridSearchCV` kết thúc, và không validate tính hợp lệ của `param_grid` (grid rỗng, khóa không hợp lệ, thiếu khóa) trước khi chạy CV.
- **Kỳ vọng:** Validate `param_grid` sớm (từ chối grid rỗng, không phải dict, tên param không hợp lệ hoặc value rỗng); hỗ trợ đầy đủ custom grid thiếu 1 hoặc nhiều khóa bằng cách dùng giá trị mặc định của `build_svm_pipeline()` qua `best_params.get(...)` hoặc truyền `pipeline.set_params(**best_params)` / clone trực tiếp.
- **Ảnh hưởng tới 12 bug cũ:** Liên quan `BUG-06` (tên tham số mới `svm__estimator__*` sau khi chuyển sang `CalibratedClassifierCV`).

### 2.3. BUG-15 — [MEDIUM / P1] Training chấp nhận dataset thiếu lớp và ghi metadata sai lệch
- **Vị trí:** `Danh-model/train.py:46-53` (`load_features`), `123-124`, và `209-210` (`num_classes: len(CLASSES)`, `classes: CLASSES`).
- **Tái hiện thực tế:** Tạo `features_train.npz` thiếu hoàn toàn lớp `0` (`CLICK`), chỉ còn 10 lớp `[1..10]` (`60` mẫu):
  ```text
  BUG-15 actual: metadata num_classes= 11 model.classes_= [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
  ```
  `GridSearchCV` và `fit` chạy thành công, lưu model 10 lớp nhưng `classes.json` và `metadata.json` vẫn ghi `num_classes = 11`!
- **Nguyên nhân gốc:** `load_features()` chỉ kiểm tra tồn tại file `.npz` mà không kiểm tra phân phối nhãn `y` và độ phủ đủ `11` lớp; `metadata` gán cứng `CLASSES` thay vì đối chiếu với `pipeline.classes_`.
- **Kỳ vọng:** Production training phải fail-fast trước `GridSearchCV` nếu thiếu bất kỳ lớp nào trong `CLASSES`, có nhãn ngoài `[0, 10]`, hoặc số mẫu mỗi lớp `< max(cv_folds, calibration_cv)` (không đủ cho Stratified CV/calibration). Chỉ hỗ trợ tập lớp con ở chế độ explicit riêng (ví dụ `allow_subset_classes=True`, mặc định `False`) và metadata/classes thực tế phải phản ánh nhất quán tuyệt đối.
- **Ảnh hưởng tới 12 bug cũ:** Liên quan `BUG-01`, `BUG-02`, `BUG-11`.

---

## 3. Khảo sát 4 Observation (OBS-01 đến OBS-04)

| ID | Vị trí | Hiện trạng quan sát từ source code | Hướng xử lý dự kiến ở Phase 5.4 |
|:---|:---|:---|:---|
| **OBS-01** | `train.py:46-53` | `load_features()` không kiểm tra `X.ndim == 2`, `X.shape[1] == FEATURE_DIM (63)`, không kiểm tra empty, mismatch `X`/`y`, `NaN`/`Inf`, hay nhãn `y` ngoài `[0, 10]`. | Xử lý triệt để cùng `BUG-15` với hàm validate dùng chung/rõ ràng trước `GridSearchCV`. |
| **OBS-02** | `extract_features.py:276` | `--max-failure-rate 1.5` hoặc `-0.1` ném `ValueError` traceback (exit 1) thay vì `parser.error(...)` (exit 2) như `predict.py` và `camera_test.py`. | Bọc `_validate_failure_rate_arg` bằng `try/except ValueError as exc: parser.error(str(exc))` trong `main()`. |
| **OBS-03** | `models/best_svm_pipeline.joblib`, `models/metadata.json` | Artifact production gốc (15:01) vẫn dùng `SVC(probability=True)` cũ (`qa_test_report.md` ghi nhận 2/654 mẫu lệch `predict` vs `argmax(predict_proba)`), trong khi `train.py` mới dùng `CalibratedClassifierCV`. | Phân tích định lượng độc lập sự khác biệt giữa 2 pipeline (không ghi đè artifact gốc) và xuất khuyến nghị retrain có kiểm soát chờ phê duyệt. |
| **OBS-04** | `extract_features.py:293-318`, `train.py:46-53` | Khi `extract_features.py` abort giữa chừng (hoặc chạy với tham số/dataset khác), file `.npz` cũ trên đĩa không bị vô hiệu hóa và `train.py` không có manifest/fingerprint kiểm tra độ tươi & nguồn gốc cache. | Thiết kế cơ chế **Extraction Manifest** (`extraction_manifest.json` + fingerprint dataset/config + trạng thái `completed`/`aborted`) để `train.py` phát hiện và từ chối cache stale hoặc incomplete. |

---

## 4. Xác nhận bảo toàn & Phase tiếp theo

- **Thay đổi file trong Phase 5.0:** `0` file mã nguồn bị sửa; các artifacts `models/` và reports cũ giữ nguyên 100% SHA-256.
- **Vấn đề chưa xử lý:** `BUG-13`, `BUG-14`, `BUG-15` đang ở trạng thái **OPEN** (đã tái hiện xong); `OBS-01..OBS-04` chờ xử lý/đánh giá ở các phase tương ứng.
- **Phase tiếp theo:** **PHASE 5.1 — FIX BUG-13 (Unicode CLI Output on Windows `cp1252`)**.
