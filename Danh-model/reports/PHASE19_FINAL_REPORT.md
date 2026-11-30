> **SUPERSEDED (historical snapshot as of prior 11-class / earlier QA cycle).** Current authoritative state (2026-11-30, 12 classes including `RIGHT_CLICK`, `best_svm_pipeline.joblib` SHA-256 `0a65457419156ecaa6138fb85fd304b03b3989751f6c4d9ce3f02c9285bf367d`): see `PHASE20_LOW_INFO_CLOSURE_REPORT.md` and `PHASE21_RIGHT_CLICK_ACCEPTANCE_REPORT.md`.

# PHASE 19 — FINAL ACCEPTANCE REPORT (`Danh-model/` ONLY)

**Phạm vi:** `D:\MayHoc\machine-learning\Danh-model\` ONLY  
**Baseline QA:** [QA_INDEPENDENT_AUDIT_2026-11-27.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/QA_INDEPENDENT_AUDIT_2026-11-27.md) & [qa_findings_2026-11-27.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/qa_findings_2026-11-27.json)

---

## 1. Bảng Phân Tách Trạng Thái Kiểm Chứng (Section 10)

| Hạng mục kiểm chứng | Trạng thái | Bằng chứng xác nhận |
|---|---|---|
| **Unit test (`Danh-model/tests/`)** | **PASS** | **`254 passed in 57.37s`** (`0 failed`), gồm `246` baseline + `8` regression tests mới cho `QA27-08` trong [test_qa27_defects.py](file:///d:/MayHoc/machine-learning/Danh-model/tests/test_qa27_defects.py) (`67 passed in 3.18s`). |
| **Offline evaluation (`best_svm_pipeline.joblib`)** | **PASS** | Val (`N=654`): Accuracy `0.9908`, Macro-F1 `0.9918`; Test Subject D (`N=1,161`): Accuracy `0.9388`, Macro-F1 `0.9360`; `ZOOM_IN` `110/110`, `ZOOM_OUT` `108/108`. |
| **Mocked LIVE pipeline** | **PASS** | `FakeCap` + `StubPredictor` + `DryRunMouseBackend` trong `test_phase15_diagnostic_telemetry.py`, `test_phase17_zoom_robustness.py`, `test_phase18_zoom_out_and_hud.py`, `test_qa27_defects.py` đều PASS. |
| **Unlabeled LIVE smoke log (`live_diag_phase18.jsonl`)** | **OBSERVED** *(không có ground-truth)* | Ghi nhận `2,467` frames chạy trên model mới (`16:28–16:30`): `2,467/2,467` ACTIVE (`0` false fail-safe), mọi timing stage hữu hạn, chưa có cột `ground_truth`. |
| **Real webcam recognition (20 trials/gesture có ground-truth)** | **BLOCKED (HITL)** | Agent không chạy camera vật lý; chờ người dùng thu 6 file JSONL có `--ground-truth` theo [PHASE19_LIVE_VALIDATION_GUIDE.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/PHASE19_LIVE_VALIDATION_GUIDE.md). |
| **Real Win32 OS input (`--live`)** | **BLOCKED (HITL)** | Agent không phát `SendInput`/`SetCursorPos` unattended; chỉ thực hiện sau khi kiểm chứng phân loại xong. |

---

## 2. Tóm tắt Kết quả Từng Nhiệm vụ (`Task A – Task F`)

- **Task A (`QA27-08`):** Đã sửa bằng `validate_tilt_angle()` và `validate_tilt_angles()` trong [train.py](file:///d:/MayHoc/machine-learning/Danh-model/train.py) tại cả `rotate_landmarks_xy()`, `augment_class_rotations()`, và `train_and_tune()`. Chặn `NaN`, `+Inf`, `-Inf`, `bool`, chuỗi; [qa_findings_2026-11-27.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/qa_findings_2026-11-27.json) đã chuyển `QA27-08` sang **`FIXED_VERIFIED`**. Xem [PHASE19_QA27_08_FIX_REPORT.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/PHASE19_QA27_08_FIX_REPORT.md).
- **Task B (Model Identity):** Xác nhận LIVE (`virtual_mouse.py` → `GesturePredictor`) và Evaluation (`evaluate.py`) nạp cùng một file [best_svm_pipeline.joblib](file:///d:/MayHoc/machine-learning/Danh-model/models/best_svm_pipeline.joblib) (`582,197 bytes`, SHA-256 `6A3D6560DBDA5BF24E5254490D202E539EB9B66A30C50A16B73F8723576D4210`), `11` lớp khớp `config.CLASSES`, `63` features, `predict_proba` shape `[1, 11]`. Xem [PHASE19_NEW_MODEL_ARTIFACT_VERIFICATION.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/PHASE19_NEW_MODEL_ARTIFACT_VERIFICATION.md).
- **Task C (6-Class Cross-Class Analysis):** `ZOOM_IN` Test D F1 tăng `0.9217 → 0.9442` (`110/110`), `ZOOM_OUT` Test D recall `1.0000` (`108/108`), **`0`** nhầm lẫn offline cho cả 4 cặp `ZOOM_IN ↔ MOUSE_L/R` và `ZOOM_OUT ↔ SCROLL_L/R`. Xem [PHASE19_CROSS_CLASS_ANALYSIS.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/PHASE19_CROSS_CLASS_ANALYSIS.md).
- **Task D (Tilt Augmentation Review):** `3,841 → 8,281` mẫu (`+1,962 ZOOM_IN`, `+2,478 ZOOM_OUT`), `float32` hữu hạn, không làm biến đổi mảng gốc (`features_train.npz` giữ nguyên SHA-256 `01DF59F0...`), đánh đổi duy nhất là `CLICK → ZOOM_OUT` tăng nhẹ `2 → 6` trên Test D. Xem [PHASE19_TILT_AUGMENTATION_ANALYSIS.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/PHASE19_TILT_AUGMENTATION_ANALYSIS.md).
- **Task E (LIVE Validation Prep):** Đã bổ sung `--ground-truth` tùy chọn trong [virtual_mouse.py](file:///d:/MayHoc/machine-learning/Danh-model/virtual_mouse.py) và hướng dẫn 6×20 lần thử trong [PHASE19_LIVE_VALIDATION_GUIDE.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/PHASE19_LIVE_VALIDATION_GUIDE.md).
- **Task F (Performance Diagnostics — tách 9 công đoạn):**

| Công đoạn | Nguồn đo (`live_diag_phase18.jsonl` `N=2,467` hoặc micro-bench `500` runs) | P50 (ms) | P90 / P95 (ms) |
|---|---|---:|---:|
| **Camera acquisition (`cap.read`)** | `live_diag_phase18.jsonl` | `2.43` | `18.27` *(p90)* *(tới `24.76 ms` ở nhịp chờ VSYNC)* |
| **MediaPipe processing** | `live_diag_phase18.jsonl` | `11.42` | `24.15` *(p90)* |
| **Feature extraction (`63D`)** | `live_diag_phase18.jsonl` | `0.14` | `0.24` *(p90)* |
| **SVM inference (`predict_proba + OOD`)** | `live_diag_phase18.jsonl` | `2.29` | `4.54` *(p90)* |
| **Smoothing (`GestureSmoother`)** | Micro-bench `500` runs (`virtual_mouse.py` ghi `smoothing_ms`) | `0.0002` | `0.0003` *(p95)* |
| **Command processing (`GestureCommandManager`)** | Micro-bench `500` runs (`virtual_mouse.py` ghi `command_processing_ms`) | `0.0009` | `0.0010` *(p95)* |
| **HUD rendering (`draw + imshow + waitKey`)** | `live_diag_phase18.jsonl` (`prev_rendering_ms`) | `13.09` | `17.48` *(p90)* |
| **Telemetry (`JSONL flush`)** | `live_diag_phase18.jsonl` (`prev_telemetry_ms`) | `0.17` | `0.26` *(p90)* |
| **Total frame time** | `live_diag_phase18.jsonl` (`total_frame_ms`) | `31.72` | `62.10` *(p90)* |

→ **Kết luận Task F:** `SVM` chỉ tốn `~2.3 ms` và hoàn toàn không phải nguyên nhân chênh lệch `47.4 FPS` vs `24.7 FPS`; biến động đến từ thời gian chờ phần cứng `cap.read()` webcam 30 Hz + `cv2.waitKey(1)`.
