# RIGHT_CLICK Acceptance Report — `Danh-model/`

- **Timestamp:** `2026-12-03T11:00:30+07:00`
- **Scope:** `D:\MayHoc\machine-learning\Danh-model\` ONLY (cập nhật hậu retrain; không chạy `--live`, không mở webcam tự động)
- **Source Revision:** `aa7570c` + uncommitted symmetric-tilt update in `config.py`, `train.py`, `tests/test_phase22_symmetric_click_tilt.py`
- **Model Artifact:** [best_svm_pipeline.joblib](file:///d:/MayHoc/machine-learning/Danh-model/models/best_svm_pipeline.joblib) (`952,029` bytes / `0.9079 MB`)
- **Artifact SHA-256:** `2C52EDF059F538EDC8580EBF8C813B7FFA752D7569A4CEEEF40DBA01ABE65A83`
- **Test Results (`Danh-model/tests/`):** `320 passed, 0 failed, 0 skipped` in `72.95s` (1 expected `RuntimeWarning` for `QA7-06`)
- **Status Banner:** **`LIVE HUMAN VERIFICATION PENDING`**
- **Final Verdict:** **PASS WITH WARNINGS**

---

## 1. Artifact Identity & 12-Class Mapping Verification

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| [best_svm_pipeline.joblib](file:///d:/MayHoc/machine-learning/Danh-model/models/best_svm_pipeline.joblib) | `952,029` | `2C52EDF059F538EDC8580EBF8C813B7FFA752D7569A4CEEEF40DBA01ABE65A83` |
| [classes.json](file:///d:/MayHoc/machine-learning/Danh-model/models/classes.json) | `200` | `64B793988BB5DA92FE5824BE684283F4411BAF09BFCF0633B5DCEE4160C6CA79` |
| [metadata.json](file:///d:/MayHoc/machine-learning/Danh-model/models/metadata.json) | `2,351` | `A3A84A00D3CA9F5DF5E03233B5CC8BEBC233AF96F6BF4CAC5A422B86F3D367A5` |
| [extraction_manifest.json](file:///d:/MayHoc/machine-learning/Danh-model/models/extraction_manifest.json) | `1,725` | `9352B10331D24CE1D12EC6869C102BD0A2079C78CB3BF78AFE6EE541E596BABF` |

- `classes.json`, `metadata["classes"]`, và `config.CLASSES` ([config.py](file:///d:/MayHoc/machine-learning/Danh-model/config.py#L37-L50)) khớp chính xác 12 lớp theo thứ tự:
  `['CLICK', 'MOUSE_DOWN', 'MOUSE_LEFT', 'MOUSE_RIGHT', 'MOUSE_UP', 'RIGHT_CLICK', 'SCROLL_DOWN', 'SCROLL_LEFT', 'SCROLL_RIGHT', 'SCROLL_UP', 'ZOOM_IN', 'ZOOM_OUT']`.
- `CLICK` ở index `0`; `RIGHT_CLICK` ở index `5`; `pipeline.classes_.tolist() == [0..11]`; `predict_proba()` trả về shape `(N, 12)` với tổng xác suất mỗi hàng bằng `1.0`.
- Model 11 lớp cũ tại `Danh-model/models/backup_11class/` bị `GesturePredictor` từ chối tường minh bằng `ValueError` (xác minh bởi `test_phase21_artifact_identity_12_classes_and_old_11class_rejection`).

---

## 2. Offline Classification Performance (`RIGHT_CLICK` vs `CLICK`)

| Split | Class | Precision | Recall | F1-score | Support | Ghi chú |
|---|---|---:|---:|---:|---:|---|
| **Val (`A,B,C`)** | `RIGHT_CLICK` | **`1.0000`** | **`1.0000`** | **`1.0000`** | `81` | `0` lỗi |
| **Test (`D`)** | `RIGHT_CLICK` | **`1.0000`** | **`1.0000`** | **`1.0000`** | `165` | `0` lỗi |
| **Test (`D`)** | `CLICK` | `0.9706` | `0.9263` | `0.9479` | `285` | `15` -> `ZOOM_OUT`, `0` -> `RIGHT_CLICK` |

- **Confusion `CLICK` ↔ `RIGHT_CLICK` (Test D, `N = 2,985`):**
  - `RIGHT_CLICK -> CLICK`: **`0 / 165`**
  - `CLICK -> RIGHT_CLICK`: **`0 / 285`**
  - `RIGHT_CLICK -> các lớp khác`: **`0 / 165`**
  - `Các lớp khác -> RIGHT_CLICK`: **`0`**
- **Phân bố xác suất `RIGHT_CLICK` trên Test D (`n = 165`):**
  - `P(RIGHT_CLICK)`: min **`0.9660`**, p05 **`0.9662`**, median **`0.9672`**, mean **`0.9707`**, p95 **`0.9962`**, max **`0.9999`**.
  - Margin `P(RIGHT_CLICK) - P(CLICK)`: min **`0.9660`**, median **`0.9672`**, max **`0.9999`**.
  - Mọi mẫu (`165/165`) vượt ngưỡng mặc định `DEFAULT_CONFIDENCE_THRESHOLD = 0.70`.

---

## 3. Virtual Mouse Mapping, DRY-RUN & Guardrails Verification

Kiểm chứng trực tiếp qua mã nguồn ([gesture_manager.py](file:///d:/MayHoc/machine-learning/Danh-model/gesture_manager.py#L311-L571), [virtual_mouse.py](file:///d:/MayHoc/machine-learning/Danh-model/virtual_mouse.py#L212-L219)), bộ test pytest (`test_right_click_integration.py`, `test_phase21_right_click_acceptance.py`), và mô phỏng read-only với `DryRunMouseBackend`:

1. **Mapping tách biệt hoàn toàn:**
   - `stable_gesture == "CLICK"` -> `self.backend.left_click()` (trong `Win32MouseBackend`: `MOUSEEVENTF_LEFTDOWN` + `MOUSEEVENTF_LEFTUP`).
   - `stable_gesture == "RIGHT_CLICK"` -> `self.backend.right_click()` (trong `Win32MouseBackend`: `MOUSEEVENTF_RIGHTDOWN` + `MOUSEEVENTF_RIGHTUP`).
   - Không có fallback từ `RIGHT_CLICK` sang `CLICK`.
2. **Gesture stabilization (`GestureSmoother(stable_frames=3, release_frames=2)`):**
   - Chuỗi `RIGHT_CLICK` frame 1 & 2 trả về `stable=None`, `ActionOutcome('IDLE', executed=False)`; frame 3 phát `'RIGHT_CLICK'` (`executed=True`).
3. **Anti-repeat latch & Cooldown (`click_cooldown_s=0.70`, `release_frames_required=2`):**
   - Frame 4 giữ nguyên `RIGHT_CLICK` trả về `ActionOutcome('RIGHT_CLICK_LATCHED', executed=False)` (không bắn click lặp).
   - Kích hoạt lại `CLICK` trong `0.30s < 0.70s` trả về `CLICK_COOLDOWN`.
   - Đợi `0.80s >= 0.70s` sau khi nhả đủ frame thì `RIGHT_CLICK` thực thi lại bình thường (`DryRunMouseBackend.events`: `[('right_click', (960, 540)), ('left_click', (960, 540)), ('left_click', (960, 540)), ('right_click', (960, 540))]`).
4. **Chặn `LOW_CONFIDENCE` & `NO_HAND`:**
   - Khi `conf < 0.70` hoặc `kernel_similarity < 0.30`, `GesturePredictor.predict_bgr()` trả về `status="LOW_CONFIDENCE", label=None` ([predict.py](file:///d:/MayHoc/machine-learning/Danh-model/predict.py#L595-L609)), `smoother.update(None)` và `manager.handle_prediction(None)` luôn trả `IDLE` (`5/5` frames không click).
5. **Drag-end guard (`QA7-07`):**
   - Chuyển từ `MOUSE_DOWN` (drag) sang `RIGHT_CLICK` trả về `ActionOutcome('DRAG_END', executed=True, reason='released drag without triggering RIGHT_CLICK')` — không bắn nhầm right-click tại điểm thả.

---

## 4. Regression Testing

- **Lệnh:** `d:\MayHoc\machine-learning\.venv\Scripts\python.exe -m pytest d:\MayHoc\machine-learning\Danh-model\tests -q -ra --tb=short`
- **Kết quả:** **`320 passed, 0 failed, 0 skipped`** trong `72.95s` (bao gồm `test_right_click_integration.py`, `test_phase21_right_click_acceptance.py`, và `test_phase22_symmetric_click_tilt.py`).
- **Artifacts:** `classes.json`, `extraction_manifest.json`, và `features_*.npz` giữ nguyên SHA-256; `best_svm_pipeline.joblib` & `metadata.json` cập nhật đồng bộ sau retrain đã phê duyệt.

---

## 5. Limitations

- **LIVE HUMAN VERIFICATION PENDING:** Không chạy `--live`, không mở webcam vật lý trong kiểm thử tự động theo chính sách an toàn.
- `Win32MouseBackend.right_click()` chỉ mới được xác minh qua mock `ctypes.windll.user32.SendInput`, chưa xác minh thực tế trên ứng dụng Windows đích (bao gồm cửa sổ Admin bị Windows UIPI chặn).
- Độ chính xác `RIGHT_CLICK` (`100%` trên 165 mẫu Subject D và 81 mẫu Val) được đo từ ảnh tĩnh đã thu trong dataset, chưa đo dưới chuyển động chuyển tiếp liên tục từ các tư thế khác trên webcam thật.
