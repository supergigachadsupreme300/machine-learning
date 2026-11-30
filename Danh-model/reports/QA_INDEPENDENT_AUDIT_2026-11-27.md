> **SUPERSEDED (historical snapshot as of prior 11-class / earlier QA cycle).** Current authoritative state (2026-11-30, 12 classes including `RIGHT_CLICK`, `best_svm_pipeline.joblib` SHA-256 `0a65457419156ecaa6138fb85fd304b03b3989751f6c4d9ce3f02c9285bf367d`): see `PHASE20_LOW_INFO_CLOSURE_REPORT.md` and `PHASE21_RIGHT_CLICK_ACCEPTANCE_REPORT.md`.

# QA Testing Report — Independent Audit 2026-11-27 (AUDIT MODE, re-reviewed 16:32)

> **Lịch sử review (quan trọng)**: (A) audit ban đầu ~13:00 trên code cũ phát hiện 7 defect; (B) phát hiện source bị phiên bản khác sửa lúc 13:24–13:52, re-review 14:38 xác nhận 7 defect đã fixed; (C) phát hiện thêm thay đổi lúc 15:26–16:28 (tilt augmentation, OOD guard, model huấn luyện lại 16:26, thêm test phase17/18), re-review 16:32 chạy lại toàn bộ probe và **phát hiện 1 defect mới QA27-08**. QA audit này **không sửa source**; mọi fix đến từ phiên bản ngoài và đã được QA re-verify.

## 1. Executive Summary

- **Project**: `Danh-model` — MediaPipe HandLandmarker + SVM RBF, virtual mouse (`D:\MayHoc\machine-learning\Danh-model`).
- **Tested version (hiện tại)**: `config.py`/`train.py` mtime 16:28:34; `predict.py` 15:26:46; `diagnostic_telemetry.py` 15:33:27; `virtual_mouse.py` 15:41:07. Model tạo lại 16:26:21: `best_svm_pipeline.joblib` = **582,197 bytes**, `created_at_utc=2026-11-27T09:26:21Z`, `base_train_samples=3841`, `train_samples=8281` (tilt augmentation), `num_classes=11`, `best_params.C=100.0, gamma=0.01`, sklearn 1.9.1. `models/extraction_manifest.json` vẫn khớp cache gốc (`num_samples=3841`).
- **Testing scope**: audit độc lập, không sửa source, không ghi đè `models/`. Phủ `config`, `dataset`, `collect_dataset`, `split_dataset`, `extract_features`, `train` (kể cả tilt augmentation mới), `evaluate`, `predict` (kể cả OOD guard mới), `camera_test`, `gesture_manager`, `diagnostic_telemetry`, `virtual_mouse`, CLI. Camera/predictor/backend giả; **không chạy `--live` với OS input thật**.
- **Overall result**: **PASS WITH WARNINGS**. 7 defect ban đầu đã fixed & verified; còn **1 defect LOW mới (QA27-08)** ở API augmentation, programmatic-only, fail rõ ràng (không tạo artifact hỏng). Repo suite hiện tại **246 passed / 0 failed**.
- **Main risks**: QA27-08 (góc tilt NaN/Inf → feature không finite → GridSearchCV fail với thông báo khó hiểu). Không có CRITICAL/HIGH; luồng CLI mặc định dùng góc finite từ config nên không chạm vào defect này.

## 2. Test Statistics

| Metric | Audit 13:00 (pre-fix) | Re-review 14:38 | Re-review 16:32 (hiện tại) |
|---|---:|---:|---:|
| Total independent checks | 316 | 316 | 342 |
| PASS (hành vi đúng) | 308 | 309 | 333 |
| FAIL | 8 (7 tái hiện + 1 rò rỉ) | 7 (inverted = fix verified) | 9 (7 fix-verified + 2 QA27-08) |
| BLOCKED (webcam thật, `--live`) | 2 | 2 | 2 |
| Open defect | 7 | 0 | **1 (QA27-08, LOW)** |
| Repo pytest | 171 passed | 231 passed | **246 passed / 0 failed / 53.53s** |

342 check hiện tại = 316 check gốc (đều chạy lại) + 25 check probe tính năng mới (augmentation/OOD) + 1 check impact NaN qua `train_and_tune`.

| Harness | Checks | Kết quả 16:32 |
|---|---:|---|
| `qa27_artifact_predict.py` | 3 | 3 PASS (model mới 11 lớp, proba [1,11]) |
| `qa27_train_probe.py` | 23 | 23 PASS (temp sạch) |
| `qa27_gesture_probe.py` | 67 | 66 PASS / 1 inverted (NaN cooldown bị reject) |
| `qa27_vm_probe.py` | 29 | 29 PASS |
| `qa27_split_probe.py` | 22 | 17 PASS / 5 inverted (fix split) |
| `qa27_collect_probe.py` | 33 | 32 PASS / 1 inverted (race hết) |
| `qa27_telemetry_manifest_probe.py` | 18 | 18 PASS (manifest shipped 3841 vẫn hợp lệ) |
| `qa27_camera_probe.py` | 24 | 24 PASS |
| `qa27_predict_probe.py` | 34 | 34 PASS (gồm guardrail artifact) |
| `qa27_extract_probe.py` | 24 | 24 PASS |
| `qa27_eval_probe.py` | 22 | 22 PASS |
| `qa27_cli_probe.py` | 15 | 15 PASS |
| Unicode CLI cp1252 / UTF-8 | 2 | 2 PASS |
| `qa27_newfeatures_probe.py` (mới) | 25 | 23 PASS / 2 FAIL = QA27-08 |
| `qa27_nan_angle_train.py` (mới) | 1 | evidence QA27-08 (GridSearchCV fail, không artifact) |

Evidence thô: `%TEMP%\opencode\qa-danh\qa27_*_out.txt`, `*_review_out.txt`, `*_review2_out.txt`, `qa27_newfeatures_probe_out.txt`, `qa27_nan_angle_train_out.txt`, `qa27_pytest_review2_out.txt`.

## 3. Defect Summary

| ID | Severity | Module | Description | Status |
|---|---|---|---|---|
| QA27-01 | MEDIUM | `split_dataset.py` | test member lọt train/val | Fixed & verified |
| QA27-02 | MEDIUM | `split_dataset.py` | member trùng → sai counts + leakage | Fixed & verified |
| QA27-03 | LOW | `split_dataset.py` | partial copy, retry block | Fixed & verified |
| QA27-04 | LOW | `collect_dataset.py` | race filename | Fixed & verified |
| QA27-05 | LOW | `virtual_mouse.py` | telemetry init leak | Fixed & verified |
| QA27-06 | LOW | `gesture_manager.py` | NaN cooldown | Fixed & verified |
| QA27-07 | LOW | `split_dataset.py` | class test rỗng | Fixed & verified |
| **QA27-08** | **LOW** | **`train.py`** | **góc tilt NaN/Inf → feature không finite, training fail khó hiểu** | **CONFIRMED, OPEN** |

Không có CRITICAL/HIGH. Không fix nào do QA audit này áp dụng.

## 4. Detailed Findings

### QA27-01 → QA27-07 (đã fix & verify)

Tất cả 7 defect phát hiện lúc 13:00 vẫn giữ nguyên trạng thái **FIXED & VERIFIED** ở lần review 16:32 (evidence `qa27_*_review2_out.txt`):

- QA27-01: `ValueError: test_member ('D') không được trùng với train_members ...` (`split_dataset.py:85`).
- QA27-02: `ValueError: train_members chứa thành viên bị trùng ...` (`split_dataset.py:80`).
- QA27-03: staging + `os.replace`, 0 file partial, retry thành công (`split_dataset.py:212-256`).
- QA27-04: `_SAVE_PATH_LOCK` + `open(path,"xb")`, 40/40 file, 0 collision (`collect_dataset.py:128,169-178`).
- QA27-05: telemetry init nằm trong `try`, cleanup `released=true, predictor_closed=true` (`virtual_mouse.py:383-412,523,527`).
- QA27-06: `ValueError: click_cooldown_s must be finite and >= 0.0, got nan` (`gesture_manager.py:131-142,158-168`).
- QA27-07: `ValueError: Không đủ ảnh Test (tối thiểu 1 từ D) cho CLICK` (`split_dataset.py:168`).

Chi tiết reproduction/evidence gốc được giữ trong `qa_findings_2026-11-27.json` và các file `qa27_*_out.txt`.

### QA27-08 — Góc tilt NaN/Inf không bị validate trong augmentation (LOW, OPEN)

- **Affected module**: `train.py:204` (`angles = tuple(float(a) for a in raw_angles if float(a) != 0.0)`), `:212-214` (gọi `rotate_landmarks_xy` không kiểm finite), `:176-192` (`rotate_landmarks_xy` nhận `float(angle_deg)` rồi `np.cos/np.sin`).
- **Preconditions**: gọi API `augment_class_rotations()` hoặc `train_and_tune()` với `zoom_in_tilt_angles` / `class_tilt_angles` chứa `NaN` hoặc `Inf`. Config mặc định (`ZOOM_IN_TILT_AUGMENT_ANGLES`, `ZOOM_OUT_TILT_AUGMENT_ANGLES`) là finite; CLI không expose tham số này → chỉ caller lập trình chạm vào.
- **Reproduction**:
  ```python
  X_aug, y_aug = train.augment_class_rotations(X, y, {"ZOOM_IN": [float("nan")]})
  # hoặc
  train.train_and_tune(..., zoom_in_tilt_angles=[float("nan")])
  ```
- **Expected**: `ValueError` ngay khi validate góc, trước khi tạo bản augmentation.
- **Actual**: `angles=(nan,)` được chấp nhận; `X_aug` chứa `NaN` (kiểm `np.all(np.isfinite(X_aug)) == False`). Qua `train_and_tune`, log in `X=(24,63) ... class_tilt_angles={'ZOOM_IN': [nan]}` rồi GridSearchCV fail: `ValueError: All the 2 fits failed. ...`; **không tạo artifact**.
- **Evidence**: `qa27_newfeatures_probe_out.txt :: augment_nonfinite_angle_nan` (finite=false), `augment_nonfinite_angle_inf` (finite=false); `qa27_nan_angle_train_out.txt` (`result=EXCEPTION`, `artifact_exists=false`).
- **Root cause**: thiếu `math.isfinite()` khi parse góc; `float('nan') != 0.0` là True nên góc đi vào vòng lặp; phép cos/sin NaN lan vào feature.
- **Impact**: training thất bại với thông báo không chỉ đúng nguyên nhân, tốn thời gian grid search; không có artifact hỏng được lưu (nên rủi ro dữ liệu thấp). Đối xứng với QA27-06 đã fix ở `CommandConfig`.
- **Suggested fix**: trong `augment_class_rotations` (và/hoặc `rotate_landmarks_xy`) validate `val = float(a); if not math.isfinite(val): raise ValueError(f"tilt angle must be finite, got {a!r}")` trước khi đưa vào `angles`.

## 5. Security Findings

**Confirmed vulnerabilities trong scope**: không có. Không có auth/API/network surface; CLI/desktop cục bộ. Không phát hiện path traversal, injection hay lộ secret; không chạy destructive attack.

**Potential risks (chưa khai thác)**: `joblib.load()` trên artifact local không xác thực bytes model (metadata chỉ check classes/dim/version); `allow_version_mismatch=True` / `require_metadata=False` là escape hatch có chủ đích; `--live` dùng Win32 `SendInput` với fail-safe góc trái (đã kiểm qua fake backend).

## 6. Regression Results

| Regression | Kết quả 16:32 |
|---|---|
| BUG-13 Unicode CLI (cp1252 + UTF-8) | exit 0, JSON an toàn |
| BUG-14 partial param grid | grid chỉ C, `best_params` khớp SVC |
| BUG-15 class coverage / subset | reject 10-class, subset 2-class OK |
| OBS-01/OBS-04 feature & manifest integrity | 23/23 + 18/18, shipped manifest `num_samples=3841` hợp lệ |
| 7 defect QA27 ban đầu | vẫn fixed, probe inverted 7 check |
| Model mới (augmentation) | 11 lớp, `predict_proba` [1,11], blank/noise → NO_HAND |
| Evaluate trên model mới | accuracy **0.938846**, macro-F1 **0.935974**, 1161 mẫu test, 3 output file |
| Extraction | MediaPipe thật 11/11, manifest atomic, tamper detected |
| OOD guard mới | threshold invalid reject; `sim_zero=0.6654`, outlier `sim=0.0` (lower) ✓ |
| Tilt augmentation mới | counts/labels/no-mutation/dtype đúng; **NaN/Inf angle = QA27-08** |
| Virtual mouse / state machine | 29/29; 66/67 (NaN cooldown bị reject = fix) |
| Repo suite | **246 passed / 0 failed / 53.53s** (gồm `test_qa27_defects.py`, `test_phase17_zoom_robustness.py`, `test_phase18_zoom_out_and_hud.py`) |

**Không có test nào bị xóa/sửa yếu đi bởi QA audit này.**

## 7. Limitations

- **BLOCKED — webcam thật**: dùng `FakeCapture`; không đo latency camera thật.
- **BLOCKED — `virtual_mouse --live` Win32 `SendInput` thật**: không chạy unattended; chỉ fake backend.
- Không test GUI `imshow`/`waitKey` tương tác; chỉ HUD render frame nhỏ.
- Không đo hiệu năng dưới tải; latency SVM 50 runs trong evaluate.
- Không huấn luyện lại full grid ở lần review này; dùng artifact hiện tại + subset tổng hợp trong temp.
- Không có auth/database/network để test theo phase tương ứng của skill.
- QA không sửa source; source/model thay đổi bởi phiên bản ngoài lúc 13:24–16:28. `models/` không bị QA ghi đè. Chỉ thêm 2 file báo cáo/findings.

**Tài liệu cũ không dùng làm evidence**: `reports/qa_test_report.md`, `reports/qa_findings.json`, `reports/DANH_MODEL_QA_REPORT.md`, các `PHASE_*` trước đó. Báo cáo này là nguồn hiện hành.

## 8. Final Assessment

**PASS WITH WARNINGS** — 7 defect ban đầu đã fixed & verified; 246 test repo pass; 333/342 check độc lập xác nhận hành vi đúng, 7 check inverted là fix-verification, 2 check là evidence QA27-08. Còn **1 defect LOW mở (QA27-08)**, programmatic-only và fail rõ ràng, không chặn luồng production CLI; không có CRITICAL/HIGH. Nên validate góc tilt finite trong bản tiếp theo để đối xứng với fix QA27-06.

> **Cập nhật Phase 19 (sau review 16:32):** `QA27-08` đã được sửa trong `train.py` (`validate_tilt_angle` / `validate_tilt_angles`), kiểm chứng bằng 8 regression test mới trong `tests/test_qa27_defects.py` (`67 passed`) và cập nhật trạng thái `FIXED_VERIFIED` trong `qa_findings_2026-11-27.json`; xem chi tiết tại `PHASE19_QA27_08_FIX_REPORT.md` và `PHASE19_FINAL_REPORT.md`.
