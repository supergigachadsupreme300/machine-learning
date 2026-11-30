> **SUPERSEDED (snapshot lịch sử).** Số liệu trong file này phản ánh trạng thái tại thời điểm ghi. Trạng thái hiện hành: xem `QA_AUDIT_DANH_MODEL_V6.md` (168/168 tests).

# QA TEST REPORT — Danh-model (MediaPipe + SVM)

- **Người thực hiện:** QA Lead (kiểm thử độc lập, không sửa source code)
- **Thời điểm:** 2026-11-25 23:35–23:55 (+07:00)
- **Đối tượng:** `D:\MayHoc\machine-learning\Danh-model` — phiên bản code cập nhật lúc 22:53–23:00
- **Phương pháp:** đọc source, chạy lại toàn bộ test của repo, dựng harness độc lập trong thư mục tạm, chạy end-to-end trên dữ liệu thật, kiểm tra artifact/metadata, guardrails trích xuất, webcam thật.
- **Nguyên tắc:** không sửa file nguồn, không ghi đè artifact trong repo. Mọi thí nghiệm ghi vào `%TEMP%\opencode\qa-danh`, `%TEMP%\opencode\qa-repro`, `%TEMP%\opencode\qa-fake`.
- **Trạng thái repo sau kiểm thử:** `git status -s` chỉ có `?? Danh-model/`; model/features/reports trong repo vẫn giữ nguyên timestamp cũ (15:01/15:24), không bị harness ghi đè.

---

## 1. Kết luận điều hành (Executive Summary)

| Hạng mục | Kết quả |
|:---|:---|
| 12 lỗi gốc (BUG-01…BUG-12) | **Đã sửa đúng root cause** — kiểm chứng độc lập, xem §3 |
| Bộ test của repo | **55 passed, 1 failed** (`test_bug03_predict_cli_handles_unicode_path`) → CI đang đỏ |
| Chạy lại pipeline độc lập (train → extract val → evaluate val/test) | **PASS**; val extraction cho feature **bit-identical** với bản gốc |
| Guardrails extraction (0-detection / warning / abort / corrupt / truncation) | **PASS** |
| Kiểm tra artifact & metadata (missing / version / classes / feature_dim) | **PASS** — thông báo lỗi rõ ràng |
| Webcam thật (`camera_test.py`, display-only) | **PASS** — khởi động, không traceback (QA tự terminate sau 12 s) |
| Requirements pin vs môi trường | **PASS** — 8/8 khớp, `pip check` sạch |
| **Lỗi mới phát hiện** | **03**: BUG-13 (High), BUG-14 (Medium), BUG-15 (Medium) |
| **Quan sát / rủi ro phụ** | 04: OBS-01…OBS-04 |

**Kết luận:** Bản mới đã xử lý đúng và đủ 12 lỗi cũ, chất lượng tổng thể tốt. Tuy nhiên **chưa thể coi là “all green”** vì còn 1 test của chính repo fail (BUG-13), 1 lỗi API train với custom grid (BUG-14), và 1 lỗ hổng kiểm tra lớp bị thiếu khi train (BUG-15). Đề xuất xử lý theo thứ tự P0 → P2 ở §7.

---

## 2. Môi trường & phạm vi

- Windows 64-bit, Python **3.14.8**
- numpy 2.5.4 · pandas 2.3.3 · scikit-learn 1.9.1 · joblib 1.6.0 · opencv-python 5.0.0.93 · mediapipe 0.10.35 · matplotlib 3.11.2 · pytest 9.1.1
- Dataset thật: `data/split/{train,val,test}` (11 lớp); test chỉ chứa subject **D** (hold-out), train/val chứa **A/B/C**.
- Artifact production trong repo: model cũ huấn luyện 15:01 (pipeline `SVC(probability=True)`), vẫn load được bằng code mới.

---

## 3. Ma trận kiểm chứng 12 lỗi gốc

| ID | Nội dung lỗi gốc | Trạng thái | Bằng chứng độc lập |
|:---|:---|:---:|:---|
| BUG-01 | Ánh xạ nhãn theo vị trí `CLASSES[best_idx]` | **FIXED** | `predict.py` dùng `pipeline.classes_` + `_validate_pipeline`; test `test_bug01_label_mapping_handles_full_and_subset_models` PASS; probe: model `classes_=[0..10]`, argmax idx 1 → map đúng `MOUSE_DOWN` |
| BUG-02 | `classes.json` sai/thiếu bị bỏ qua | **FIXED** | Probe `classes_short.json` → `ValueError: Class mapping ... does not match configured CLASSES`; test BUG-02 (5 test) PASS |
| BUG-03 | `cv2.imread` lỗi đường dẫn Unicode | **FIXED (đọc ảnh)** | `read_image_bgr` đọc thành công `ảnh_cử_chỉ_tiếng_việt.jpg` → `shape (480,640,3) uint8`; test `test_bug03_unicode_path_reading_and_extraction` PASS. **Lưu ý:** CLI vẫn crash ở bước in JSON → BUG-13 |
| BUG-04 | Trích xuất thầm lặng bỏ ảnh lỗi | **FIXED** | `feature_extraction_summary.json` có `failed_no_hand/failed_corrupt/failed_read_error/failed_other`, `failure_rate_pct`, danh sách file lỗi; guardrails hoạt động (§5.4) |
| BUG-05 | Danh sách file corrupt bị vứt bỏ | **FIXED** | `corrupt_files` + cờ `corrupt_files_truncated`; test BUG-05 PASS; probe 11 ảnh 0-byte → `failed_corrupt=11` |
| BUG-06 | `SVC(probability=True)` phát FutureWarning | **FIXED** | Pipeline mới `CalibratedClassifierCV(SVC, method='sigmoid', ensemble=False)`; rerun train không phát FutureWarning; test BUG-06 PASS |
| BUG-07 | Split rỗng/mismatch gây crash mơ hồ | **FIXED** | `evaluate_split` raise `ValueError` rõ ràng cho empty/X-y mismatch/subjects mismatch (§5.5); test BUG-07 PASS |
| BUG-08 | Không validate threshold/smoothing | **FIXED** | `--threshold 1.01` → exit 2, `confidence_threshold must be within [0.0, 1.0]`; `stable_frames=0/1.5` → ValueError; test BUG-08 (3 test) PASS |
| BUG-09 | Validate ndarray không nhất quán | **FIXED** | `normalization.py` thống nhất kiểm tra shape/len/NaN; test BUG-09 (2 test) PASS |
| BUG-10 | Thuộc tính chết `_last_stable` | **FIXED** | `GestureSmoother` mới có semantics rõ ràng (continuous state, reset khi `None`); test BUG-10 PASS; probe: `[None, 'CLICK', 'CLICK']` với `stable_frames=2` |
| BUG-11 | Thư mục lớp rỗng bị bỏ qua thầm lặng | **FIXED** | `strict_dataset=True` → `ValueError: ... empty classes: ['MOUSE_RIGHT']`; test BUG-11 (2 test) PASS |
| BUG-12 | Thiếu requirements/pin phiên bản | **FIXED** | 8/8 pin khớp môi trường; `pip check`: “No broken requirements found”; test BUG-12 (4 test) PASS |

---

## 4. Lỗi mới phát hiện (chi tiết)

### BUG-13 — [HIGH] CLI `predict.py` crash khi in JSON có ký tự Unicode trên console Windows (cp1252)

- **Vị trí:** `Danh-model/predict.py:482-495` (`print(json.dumps(..., ensure_ascii=False))`)
- **Tái hiện:**
  ```powershell
  cd D:\MayHoc\machine-learning
  python Danh-model\predict.py "C:\Users\x1-admin\AppData\Local\Temp\opencode\qa-danh\ảnh_cử_chỉ_tiếng_việt.jpg"
  ```
- **Thực tế:** exit code **1**, stdout rỗng, stderr:
  ```
  File "C:\Python314\Lib\encodings\cp1252.py", line 19, in encode
  UnicodeEncodeError: 'charmap' codec can't encode character '\u1ea3' in position 77: character maps to <undefined>
  ```
  (Chạy qua pytest, tên file tạm chứa `\u01b0`, lỗi tại `position 123`.)
- **Kỳ vọng:** in JSON thành công (hoặc escape Unicode) với mọi đường dẫn hợp lệ.
- **Bằng chứng CI:** `python -m pytest Danh-model\tests\ -q` → `1 failed, 55 passed in 21.34s`; test fail: `test_phase1_critical.py::test_bug03_predict_cli_handles_unicode_path`.
- **Tác động:** người dùng Windows dùng ảnh có tên tiếng Việt sẽ nhận exit 1 dù ảnh đọc và suy luận thành công; bộ test hồi quy của repo đang đỏ.
- **Gợi ý sửa (không áp dụng):** `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` trước khi in, hoặc `ensure_ascii=True`, hoặc ghi JSON qua `sys.stdout.buffer` với UTF-8.

### BUG-14 — [MEDIUM] `train_and_tune(param_grid=...)` ném `KeyError` với grid tùy chỉnh thiếu khóa

- **Vị trí:** `Danh-model/train.py:151-154`
  ```python
  best_C = best_params["svm__estimator__C"]
  best_gamma = best_params["svm__estimator__gamma"]
  best_cw = best_params["svm__estimator__class_weight"]
  ```
- **Tái hiện (đã chạy trong harness tạm):**
  ```python
  train.train_and_tune(
      train_features_path=..., val_features_path=...,
      param_grid={"svm__estimator__C": [1.0]},
      cv_folds=2, calibration_cv=2, verbose=0,
  )
  ```
- **Thực tế:** `KeyError: 'svm__estimator__gamma'` sau khi GridSearchCV chạy xong (tốn thời gian vô ích).
- **Kỳ vọng:** hoặc chấp nhận grid từng phần (dùng giá trị mặc định cho khóa vắng mặt), hoặc từ chối sớm với thông báo yêu cầu đủ 3 khóa.
- **Tác động:** API công khai (được dùng bởi chính `tests/test_phase3_reproducibility.py`) nhưng chỉ hoạt động với grid đủ 3 khóa; test hiện tại dùng `mini_grid` đủ khóa nên không phát hiện.
- **Gợi ý sửa:** `best_C = best_params.get("svm__estimator__C", 1.0)`, tương tự cho gamma/class_weight, hoặc validate `set(param_grid) >= {3 khóa}` ngay đầu hàm.

### BUG-15 — [MEDIUM] Train chấp nhận split thiếu hẳn 1 lớp, sinh model 10 lớp nhưng metadata ghi 11

- **Vị trí:** `train.py:46-53` (`load_features` không validate) và `train.py:123-124`, metadata `num_classes` tại `train.py:209` lấy từ `CLASSES` chứ không từ dữ liệu.
- **Tái hiện:** train features bỏ toàn bộ lớp `CLICK` (10 lớp × 8 mẫu), val đủ 11 lớp; gọi `train_and_tune` với grid đủ khóa.
- **Thực tế:**
  ```
  TRAIN ACCEPTED MISSING CLASS
  metadata num_classes: 11 | metadata classes: 11
  model.classes_: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] -> n_classes: 10
  predict_proba width: (1, 10)
  ```
- **Kỳ vọng:** từ chối train nếu thiếu lớp hoặc mỗi lớp có ít hơn `calibration_cv` mẫu; hoặc metadata phản ánh đúng số lớp thực tế.
- **Tác động:** nếu toàn bộ ảnh của một lớp không detect được tay (guardrail hiện chỉ kiểm tra tỷ lệ lỗi tổng, không kiểm tra “0 detection theo lớp”), model production có thể âm thầm mất lớp; metadata/`classes.json` không nhất quán với model.
- **Gợi ý sửa:** trong `load_features`/`train_and_tune`, kiểm tra `set(y) == set(range(len(CLASSES)))` và `np.bincount(y).min() >= calibration_cv`, báo lỗi rõ ràng.

---

## 5. Kết quả kiểm thử chi tiết

### 5.1 Bộ test hồi quy của repo

```
cd D:\MayHoc\machine-learning
python -m pytest Danh-model\tests\ -q
→ 1 failed, 55 passed in 21.34s
FAILED Danh-model/tests/test_phase1_critical.py::test_bug03_predict_cli_handles_unicode_path
```
27 hàm test (12 phase 1, 8 phase 2, 7 phase 3). Ngoài test Unicode, toàn bộ pass — bao gồm mapping, classes/metadata, extraction thresholds, evaluate split, threshold/smoother, normalization, reproducibility, requirements.

### 5.2 Tái lập pipeline trong clone tạm (`qa-repro`)

Thiết lập: copy `*.py` + junction `data`, `machine_learning`; giữ artifact repo nguyên vẹn.

| Kiểm tra | Kết quả |
|:---|:---|
| `train.py` (grid mặc định) | PASS — best `C=100.0`, `gamma='scale'`, `class_weight=None`; val acc **0.992355**, macro-F1 **0.993187**, weighted-F1 0.992354; 686 support vectors; model 464,629 bytes; grid search ~76 s |
| `extract_features.py --splits val` | PASS — 823 ảnh, 654 detected, 169 failed (20.53%); **X/y/paths/subjects bit-identical** với artifact gốc |
| So sánh metadata | `best_params`, `val_accuracy`, `val_macro_f1`, `train_samples`, `val_samples`, `train_subjects`, `val_subjects`, `n_support_vectors_total` **MATCH**; `cv_best_macro_f1` 0.986771 (artifact cũ) vs 0.987008 (rerun) — khác do pipeline cũ dùng `SVC(probability=True)`, bản mới dùng `CalibratedClassifierCV` trong GridSearchCV |
| Dự đoán trên val | `predict` **identical** với model cũ; `predict_proba` khác (bản chất calibration thay đổi) |
| `evaluate.py --split val` | PASS — acc 0.9924, macro-F1 0.9932 (654 mẫu) |
| `evaluate.py --split test` | PASS — acc **0.9388**, macro-F1 **0.9359** (1.161 mẫu); recall thấp nhất: `MOUSE_UP` 0.7157, `MOUSE_RIGHT` 0.8393 |

Ghi chú: artifact test cũ ghi 93.97%; rerun model calibrated cho 93.88% (chênh ~1 mẫu/1.161) — không phải lỗi hồi quy.

### 5.3 Guardrails extraction (repo giả lập, dữ liệu cách ly)

| Case | Kỳ vọng | Thực tế |
|:---|:---|:---|
| 100% ảnh không có tay (22 ảnh) | RuntimeError, không ghi npz | `RuntimeError: Extraction produced 0 valid feature vectors out of 22 images in split 'val' (100% failure).` exit 1, `npz_written: False` |
| 11 detected + 33 noise + 11 corrupt (80%) với `--max-failure-rate 0.9` | Cảnh báo, vẫn ghi kết quả | `UserWarning: High extraction failure rate ... 80.00% (44/55 failed)`; exit 0; ghi 11 mẫu; `failed_no_hand=33`, `failed_corrupt=11` |
| `--max-failure-rate 0.1` trên val thật (20.53%) | Abort, giữ npz cũ | `RuntimeError: ... 20.53%, exceeding max_failure_rate=10.00%`; exit 1; `features_val.npz` timestamp không đổi |
| `max_failure_details=5` | Cắt danh sách + cờ truncated | `failed_files_len=5, truncated=true`; `corrupt_files_len=5, truncated=true`; `corrupt_images=11` |
| `--max-failure-rate 1.5 / -0.1 / nan` | Từ chối | `ValueError: max_failure_rate must be in [0.0, 1.0] ...`, exit 1 (**traceback**, xem OBS-02) |
| `--max-failure-rate abc` | argparse error | exit 2, `invalid float value: 'abc'` |

### 5.4 Kiểm tra artifact / metadata / classes (harness tạm)

| Case | Kết quả |
|:---|:---|
| `classes.json` thiếu lớp | `ValueError: Class mapping ... does not match configured CLASSES` |
| Model thiếu `classes_` / sai kiểu / trùng ID | ValueError rõ ràng (test BUG-02 PASS) |
| Metadata thiếu (`require_metadata=True`) | `FileNotFoundError: Metadata file not found ...` |
| Metadata thiếu (`require_metadata=False`) | Warning + tiếp tục, evaluate PASS |
| `sklearn_version` lệch major/minor (1.8.0 vs 1.9.1) | `ValueError: Incompatible scikit-learn version ...` |
| Lệch version + `allow_version_mismatch=True` | Warning + tiếp tục, evaluate PASS |
| Metadata `classes` sai thứ tự | `ValueError: Metadata classes mismatch ...` |
| Metadata `feature_dim=42` | `ValueError: Metadata feature_dim mismatch ...` |
| `evaluate_split` empty / X-y mismatch / subjects mismatch / dim 62 / NaN / label 11 / float labels / thiếu key | Tất cả raise `ValueError` mô tả đúng vấn đề |

### 5.5 Kiểm tra khác

- **Dataset integrity:** split giả lập có lớp rỗng → `ValueError: ... empty classes: ['MOUSE_RIGHT']`.
- **Smoother:** `stable_frames=0` → ValueError; `1.5` → ValueError; `stable_frames=2` → `[None, 'CLICK', 'CLICK']`; `update(None)` reset; `update("")` → ValueError.
- **Mapping:** model subset/full được validate ID trong `[0, 10]`; nhãn lấy qua `pipeline.classes_` (không còn phụ thuộc vị trí).
- **Webcam:** `camera_test.py --camera 0 --smooth 3` khởi động “DISPLAY-ONLY”, đọc frame 640×480, không traceback; QA terminate sau 12 s (returncode 1 do terminate, không phải crash).
- **Predict ảnh thật (artifact repo):** `CLICK` conf 0.9897, exit 0; ảnh trắng → `NO_HAND`, exit 0; threshold 1.01 → exit 2.
- **Requirements:** 8/8 pin khớp phiên bản cài đặt; `pip check` sạch.
- **Nhất quán `predict` vs `argmax(predict_proba)`:** model cũ 2/654 lệch (0.31%, do `SVC(probability=True)`), model calibrated mới 0/654 — xem OBS-03.

---

## 6. Hạn chế của đợt kiểm thử

1. Không có người thật thực hiện cử chỉ trước webcam; chỉ xác nhận vòng lặp camera khởi động/đọc frame/không crash, chưa xác minh độ chính xác realtime.
2. Dữ liệu “không tay” cho guardrail là ảnh nhiễu tổng hợp, không đại diện đầy đủ phân phối ảnh thực.
3. Chỉ kiểm thử trên một môi trường (Windows, Python 3.14.8); chưa kiểm tra Python 3.10–3.13 dù README tuyên bố hỗ trợ.
4. Không retrain artifact production trong repo (theo yêu cầu không sửa/ghi đè); các đánh giá val/test dùng model calibrated trong clone tạm.
5. Bộ test repo chạy 27 hàm; các nhánh lỗi mới (BUG-14, BUG-15) chưa có test hồi quy.

---

## 7. Khuyến nghị ưu tiên (không thay đổi source trong đợt này)

| Ưu tiên | Hành động |
|:---:|:---|
| **P0** | Sửa BUG-13 (UTF-8 stdout hoặc `ensure_ascii=True`) để CLI không crash và CI xanh; thêm test chạy CLI với đường dẫn Unicode trên console cp1252 |
| **P1** | Sửa BUG-14: validate đủ khóa grid sớm hoặc dùng `.get()` với mặc định; thêm test custom grid từng phần |
| **P1** | Sửa BUG-15: validate đủ 11 lớp + số mẫu tối thiểu mỗi lớp trước khi GridSearchCV; thêm test thiếu lớp |
| **P2** | OBS-01: validate `X.shape[1] == FEATURE_DIM` và `y` trong `[0, 10]` ngay trong `load_features` để báo lỗi sớm, tránh thông báo sklearn khó hiểu |
| **P2** | OBS-02: dùng `parser.error(...)` cho `--max-failure-rate` giống `predict.py` (exit 2, không traceback) |
| **P2** | Retrain artifact production bằng pipeline calibrated mới; cập nhật metadata/reports; khi đó `predict`/`predict_proba` sẽ nhất quán 100% (OBS-03) |
| **P3** | OBS-04: cân nhắc kiểm tra “độ tươi” của feature cache (hash/manifest) hoặc xóa/đánh dấu stale khi extraction abort, tránh train bằng feature cũ |

---

## 8. Lệnh tái hiện chính

```powershell
# 1) Bộ test repo (đang đỏ 1 test)
cd D:\MayHoc\machine-learning
python -m pytest Danh-model\tests\ -q

# 2) Lỗi Unicode CLI
python Danh-model\predict.py "C:\Users\x1-admin\AppData\Local\Temp\opencode\qa-danh\ảnh_cử_chỉ_tiếng_việt.jpg"

# 3) Tái lập pipeline trong clone tạm
cd C:\Users\x1-admin\AppData\Local\Temp\opencode\qa-repro\machine-learning
python Danh-model\train.py
python Danh-model\extract_features.py --splits val
python Danh-model\evaluate.py --split val
python Danh-model\evaluate.py --split test

# 4) Guardrails extraction
python Danh-model\extract_features.py --splits val --max-failure-rate 0.1
python Danh-model\extract_features.py --splits val --max-failure-rate 1.5

# 5) Probe tổng hợp (harness QA)
cd C:\Users\x1-admin\AppData\Local\Temp\opencode\qa-danh
python probe_remaining.py        # BUG-14, evaluate/metadata validation
python probe_guardrails.py       # 0-detection / warning / corrupt / truncation
python probe_final_checks.py     # Unicode read, classes, integrity, smoother, artifacts
python probe_missing_class.py    # BUG-15
```

---

## 9. Phụ lục — Trạng thái 12 lỗi cũ + 3 lỗi mới

| ID | Mức độ | Trạng thái |
|:---|:---|:---|
| BUG-01…BUG-12 | Critical/High/Medium (theo báo cáo gốc) | **FIXED & VERIFIED** |
| BUG-13 Unicode console output | **High** | **OPEN** — CI fail |
| BUG-14 Partial custom param grid | **Medium** | **OPEN** |
| BUG-15 Missing class accepted in train | **Medium** | **OPEN** |
| OBS-01 Train không validate feature dim | Low | Observation |
| OBS-02 Extract CLI traceback thay vì argparse | Low | Observation |
| OBS-03 Artifact production vẫn là pipeline cũ | Info | Retrain recommended |
| OBS-04 Feature cache có thể stale sau abort | Low | Observation |

---

## 10. Cập nhật sau Phase 5 QA Hardening (2026-11-26 00:10 +07:00)

- **Bối cảnh:** Các findings ở §1–§9 phía trên được bảo toàn nguyên vẹn để truy vết lịch sử. Dưới đây là kết quả xác minh sau khi thực hiện **PHASE 5.0–5.6** trên `Danh-model/`:
- **Bộ test hồi quy toàn cục:** Chạy `PYTHONIOENCODING=cp1252 python -m pytest Danh-model/tests/ -v` → **90 passed, 0 failed, 0 warnings** (`57.03s`).
- **Cập nhật trạng thái các lỗi & quan sát mới:**
  - **BUG-13 (Unicode CLI `cp1252`):** **FIXED & VERIFIED** (`predict.py` thêm `_configure_safe_stdio()` và `format_json_for_stream()`; `test_bug03_predict_cli_handles_unicode_path` + 4 tests mới PASS dưới `cp1252` & `utf-8`).
  - **BUG-14 (Custom/Partial `param_grid`):** **FIXED & VERIFIED** (`train.py` thêm `validate_param_grid()` + `set_params(**best_params)`; 12 tests PASS).
  - **BUG-15 (Missing class & metadata integrity):** **FIXED & VERIFIED** (`train.py` thêm `validate_training_class_coverage()` fail-fast trước `GridSearchCV` + tách `allow_subset_classes=False`; 6 tests PASS).
  - **OBS-01 (Feature dim validation):** **FIXED & VERIFIED** (`load_features()` kiểm tra `(N, 63)` và nhãn; 3 tests PASS với 62/63/64 chiều).
  - **OBS-02 (`--max-failure-rate` CLI error):** **FIXED & VERIFIED** (`extract_features.py` dùng `parser.error(...)` trả exit code `2` không traceback; 8 cases PASS).
  - **OBS-03 (Production artifact calibration):** **DEFERRED — APPROVAL REQUIRED** (đối chiếu định lượng hoàn tất trong `PHASE_5_4_OBSERVATIONS_ASSESSMENT_REPORT.md`; giữ nguyên model production 15:01 chờ phê duyệt retrain).
  - **OBS-04 (Stale feature cache):** **FIXED & VERIFIED** (triển khai `extraction_manifest.json` + ghi nguyên tử + kiểm tra `cache_sha256`, `dataset_fingerprint`, `config_fingerprint` trong `train.py`; `test_obs04_manifest_verifies_fresh_cache_and_rejects_stale_or_aborted` PASS).
- **Báo cáo chi tiết:** `PHASE_5_0_REMAINING_BUGS_INSPECTION_REPORT.md` đến `PHASE_5_6_INDEPENDENT_REVIEW_REPORT.md`.
