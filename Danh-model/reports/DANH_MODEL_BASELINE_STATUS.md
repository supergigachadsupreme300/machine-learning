# Danh-model Production Baseline Status & Live Readiness Audit

- **Timestamp:** `2026-12-03T11:00:30+07:00`
- **Scope:** `D:\MayHoc\machine-learning\Danh-model\` ONLY (cập nhật hậu retrain đối xứng sau phê duyệt + regression test suite)
- **Source Revision:** `aa7570c` + uncommitted symmetric-tilt update in `config.py`, `train.py`, `tests/test_phase22_symmetric_click_tilt.py`
- **Final Verdict:** **PASS WITH WARNINGS** *(Offline symmetric-tilt baseline verified; **NOT LIVE READY** — `LIVE HUMAN VERIFICATION PENDING`)*

---

## 1. Baseline Preservation Record (Section 4)

### 1.1. Artifact Inventory, Sizes & SHA-256

| Artifact | Path | Size (bytes) | SHA-256 |
|---|---|---:|---|
| Model pipeline (current) | [best_svm_pipeline.joblib](file:///d:/MayHoc/machine-learning/Danh-model/models/best_svm_pipeline.joblib) | `952,029` | `2C52EDF059F538EDC8580EBF8C813B7FFA752D7569A4CEEEF40DBA01ABE65A83` |
| Class mapping | [classes.json](file:///d:/MayHoc/machine-learning/Danh-model/models/classes.json) | `200` | `64B793988BB5DA92FE5824BE684283F4411BAF09BFCF0633B5DCEE4160C6CA79` |
| Model metadata (current) | [metadata.json](file:///d:/MayHoc/machine-learning/Danh-model/models/metadata.json) | `2,351` | `A3A84A00D3CA9F5DF5E03233B5CC8BEBC233AF96F6BF4CAC5A422B86F3D367A5` |
| Prior baseline backup | `Danh-model/models_backup_20261130_211530/best_svm_pipeline.joblib` | `807,709` | `0A65457419156ECAA6138FB85FD304B03B3989751F6C4D9CE3F02C9285BF367D` |
| Extraction manifest | [extraction_manifest.json](file:///d:/MayHoc/machine-learning/Danh-model/models/extraction_manifest.json) | `1,725` | `9352B10331D24CE1D12EC6869C102BD0A2079C78CB3BF78AFE6EE541E596BABF` |
| Train features | [features_train.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_train.npz) | `1,679,940` | `30A53041E44C6AF6C0E890C7783FB1D19F8AA352A14F65161BF9C0D9DCA78BA5` |
| Val features | [features_val.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_val.npz) | `334,349` | `81ABA54575736368F3980E6DE1898F19462745746E9E6C96A18E1B33505D2C89` |
| Test features | [features_test.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_test.npz) | `676,162` | `5C298FB44E2239D453EE1EAAE82D30846E3A7AC5837AEB9D9D33CA2B8399F3B9` |

### 1.2. Model Metadata & Class Contract

- **Model type:** `Pipeline(StandardScaler -> CalibratedClassifierCV[SVC(kernel='rbf'), method='sigmoid', cv=5, ensemble=False])`
- **Best params:** `C=100.0`, `gamma=0.01`, `class_weight='balanced'` (`1,382` support vectors)
- **Feature dim:** `63` (`21` MediaPipe hand landmarks × `3` coords `(x, y, z)`)
- **Train / Val / Test counts:** `7,420` base (`19,348` with `CLICK`/`ZOOM_IN`/`ZOOM_OUT` tilt aug) / `1,463` / `2,985`
- **CV best macro-F1 (5-fold `StratifiedGroupKFold`):** `0.988552`
- **`scikit-learn` version:** `1.9.1` (khớp runtime trong `.venv`)
- **Class labels & order (`12` classes):**
  `0: CLICK`, `1: MOUSE_DOWN`, `2: MOUSE_LEFT`, `3: MOUSE_RIGHT`, `4: MOUSE_UP`, `5: RIGHT_CLICK`, `6: SCROLL_DOWN`, `7: SCROLL_LEFT`, `8: SCROLL_RIGHT`, `9: SCROLL_UP`, `10: ZOOM_IN`, `11: ZOOM_OUT`

### 1.3. Baseline Test & Benchmark Metrics

- **Pytest suite (`Danh-model/tests/`):** **`320 passed, 0 failed, 0 skipped`** in `72.95s` (1 expected `RuntimeWarning` for `QA7-06` telemetry failure test).
- **Shipped 12-class Evaluation (from [evaluation_val.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/evaluation_val.json) & [evaluation_test.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/evaluation_test.json)):**
  - Val (`A/B/C`, `N=1,463`): Accuracy **`0.993165`**, Macro-F1 **`0.993360`** (`CLICK` `1.0000`, `ZOOM_OUT` `0.9964`, `RIGHT_CLICK` `1.0000`)
  - Test (`D`, `N=2,985`): Accuracy **`0.960804`**, Macro-F1 **`0.961421`**, Weighted-F1 **`0.960822`**, `RIGHT_CLICK` F1 **`1.0000`**, `CLICK` Recall **`0.9263`** (`F1 = 0.9479`), `ZOOM_OUT` Precision **`0.9416`** (`F1 = 0.9591`), SVM Latency p50 **`1.7774 ms`** (p95 `2.6840 ms`), Model Size **`0.9079 MB`**
  - McNemar vs Baseline trước retrain (`0A654574...`): `b=28, c=11`, **`p = 0.009475`** (cải thiện có ý nghĩa thống kê)
- **User-supplied Controlled 11-Class Benchmark (reference):**
  - Danh SVM: Accuracy `95.2482%`, Macro-F1 `95.2301%`, latency p50 `1.82 ms`, model size `0.79 MB`
  - Toan RF: Accuracy `95.5319%`, Macro-F1 `95.5755%` (`McNemar p = 0.554`, chưa chứng minh ưu thế thống kê)
  - Quy Decision Tree: Accuracy `76.7730%` trên cùng unseen subject

---

## 2. Tổng hợp Priority 1–3

1. **Priority 1 — `CLICK` vs `ZOOM_OUT` ([CLICK_ZOOM_OUT_ERROR_ANALYSIS.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/CLICK_ZOOM_OUT_ERROR_ANALYSIS.md)):**
   - Sau retrain đối xứng (`CLICK_TILT_AUGMENT_ANGLES = ±15/30/45°`), lỗi `CLICK -> ZOOM_OUT` trên Test `D` giảm từ `35/285` xuống **`15/285`** (`-57.1%`), `CLICK` recall tăng `0.8351 -> 0.9263`, `ZOOM_OUT` precision tăng `0.8801 -> 0.9416`.
2. **Priority 2 — `RIGHT_CLICK` Acceptance ([RIGHT_CLICK_ACCEPTANCE_REPORT.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/RIGHT_CLICK_ACCEPTANCE_REPORT.md)):**
   - Giữ nguyên `165/165` (`P=1.0, R=1.0, F1=1.0`) trên Test `D` và `81/81` trên Val, `0` nhầm lẫn với `CLICK`.
   - DRY-RUN `GestureCommandManager` mapping `CLICK -> left_click`, `RIGHT_CLICK -> right_click`, anti-repeat latch, cooldown `0.70s`, `LOW_CONFIDENCE` gating và `QA7-07` đều đạt; chờ xác minh webcam người thật.
3. **Priority 3 — Generalization Validation ([GENERALIZATION_VALIDATION_REPORT.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/GENERALIZATION_VALIDATION_REPORT.md)):**
   - `Test D` độc lập `100%` với `A/B/C`; CV nội bộ `StratifiedGroupKFold` có `0` overlap giữa base và augmented copies.
   - `Train` vs `Val` (`A/B/C`) trùng `427/1,463` cặp mirror (`Val` `0.9932` mang tính lạc quan).
   - LOSO 4-fold với symmetric tilt đạt trung bình **`0.9646 ± 0.0057`** (tăng từ `0.9622`), nhưng tổng số người chỉ là 4 nên **không** đủ cơ sở kết luận tổng quát hóa với mọi người dùng.

---

## 3. Priority 4 — LIVE Readiness Audit (Read-Only Code & Policy Audit)

| Hạng mục | Trạng thái | Bằng chứng trong code & Ghi chú |
|---|---|---|
| **Camera lifecycle** | PASS | [virtual_mouse.py](file:///d:/MayHoc/machine-learning/Danh-model/virtual_mouse.py#L510-L513) kiểm tra `cap.isOpened()`, thoát sạch ở `finally: cap.release()` (L720-L721); [camera_test.py](file:///d:/MayHoc/machine-learning/Danh-model/camera_test.py#L151-L208) tương tự. |
| **MediaPipe lifecycle** | PASS | `GesturePredictor` dùng `RunningMode.VIDEO` với timestamp tăng đơn điệu (`ts = max(ts, _last_timestamp_ms + 1)` ở [predict.py](file:///d:/MayHoc/machine-learning/Danh-model/predict.py#L555-L560)), đóng qua `predictor.close()` trong `finally`. |
| **Model loading** | PASS | Kiểm tra đủ `classes.json`, `pipeline.classes_`, `metadata.json` (`feature_dim=63`, `sklearn_version` major.minor match). |
| **Prediction stability** | PASS (với cảnh báo) | `GesturePredictor.predict_bgr()` stateless; ổn định nhờ `GestureSmoother`. Tuy nhiên `30/35` lỗi `CLICK -> ZOOM_OUT` có `conf >= 0.80` nên giữ tư thế `CLICK` nghiêng tay có thể kích nhầm `ZOOM_OUT` sau 3 frame. |
| **Confidence & OOD gating** | PASS | `DEFAULT_CONFIDENCE_THRESHOLD = 0.70`, `DEFAULT_OOD_MIN_KERNEL_SIMILARITY = 0.30` -> đều trả `LOW_CONFIDENCE` (`label=None`). |
| **Gesture smoothing** | PASS | `GestureSmoother(stable_frames=3, release_frames=2)` yêu cầu 3 frame liên tiếp để kích hoạt và dung sai tối đa 2 frame rớt. |
| **Cooldown / debounce / latch** | PASS | `click_cooldown_s=0.70`, `zoom_cooldown_s=0.60`, `scroll_cooldown_s=0.15`, `release_frames_required=2`, latch riêng cho từng discrete gesture + `QA7-07` drag guard. |
| **Fail-safe & UIPI** | PASS (mocked) | `check_corner_failsafe()` kiểm tra cả màn chính `(0..2, 0..2)` và virtual screen origin `(vx..vx+2, vy..vy+2)`; từ chối resume `'p'` khi chuột vẫn ở góc; DPI-aware + cảnh báo UIPI khi gửi vào cửa sổ Admin. |
| **Telemetry** | PASS | [diagnostic_telemetry.py](file:///d:/MayHoc/machine-learning/Danh-model/diagnostic_telemetry.py) opt-in qua `--diagnostic-log`, read-only với luồng điều khiển, tự tắt kèm `RuntimeWarning` nếu lỗi I/O. |
| **DRY-RUN default** | PASS | Mặc định `live=False` dùng `DryRunMouseBackend`, không gọi OS mouse API trừ khi truyền `--live`. |
| **Resource cleanup** | PASS | `finally` đóng telemetry, gọi `manager.reset_all()` (nhả drag nếu đang giữ), `cap.release()`, `cv2.destroyAllWindows()`, `predictor.close()`. |

### Quy trình kiểm thử thủ công DRY-RUN (Bắt buộc trước khi bật `--live`)

1. **Chạy Display-Only (tùy chọn):**
   ```powershell
   d:\MayHoc\machine-learning\.venv\Scripts\python.exe Danh-model\camera_test.py --threshold 0.70 --smooth 3
   ```
   Kiểm tra nhận diện 12 cử chỉ và góc nghiêng `CLICK` vs `ZOOM_OUT`; bấm `q` hoặc `ESC` để thoát.
2. **Chạy Virtual Mouse DRY-RUN + Telemetry:**
   ```powershell
   d:\MayHoc\machine-learning\.venv\Scripts\python.exe Danh-model\virtual_mouse.py --threshold 0.70 --smooth 3 --diagnostic-log Danh-model\reports\manual_dry_run.jsonl
   ```
   Xác minh HUD hiển thị `Mode: DRY-RUN (SAFE)`, con trỏ Windows thật **không** di chuyển:
   - Thử `CLICK` (nghiêng cổ tay tự nhiên lẫn thẳng) và `RIGHT_CLICK` -> xác nhận HUD `Action: CLICK` / `RIGHT_CLICK`, sau đó `*_LATCHED`.
   - Thử `ZOOM_OUT`, `ZOOM_IN`, `MOUSE_*`, `SCROLL_*`, `MOUSE_DOWN` rồi chuyển `CLICK` (`DRAG_END`).
   - Kiểm tra phím `p` (tạm dừng / tiếp tục) và kéo chuột vào góc trên-trái (chỉ kích hoạt `FAIL-SAFE` ở chế độ `--live`).
3. **Chỉ chuyển sang `--live` sau khi DRY-RUN ổn định** và ghi lại kết quả vào [LIVE_TEST_LOG_TEMPLATE.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/LIVE_TEST_LOG_TEMPLATE.md).

---

## 4. Kết quả thực hiện Retrain có kiểm soát (Đã hoàn tất)

1. **Thay đổi đã áp dụng:** Thêm `CLICK_TILT_AUGMENT_ANGLES = (-45.0, -30.0, -15.0, 15.0, 30.0, 45.0)` trong [config.py](file:///d:/MayHoc/machine-learning/Danh-model/config.py) và [train.py](file:///d:/MayHoc/machine-learning/Danh-model/train.py); giữ nguyên kiến trúc `StandardScaler -> CalibratedClassifierCV[SVC-RBF]`.
2. **Kết quả sau full `GridSearchCV` + `evaluate.py` + `pytest`:**
   - `CLICK -> ZOOM_OUT`: `35 -> 15` (`-57.1%`); `CLICK` F1 `0.8981 -> 0.9479`; `ZOOM_OUT` F1 `0.9245 -> 0.9591`; `RIGHT_CLICK` F1 giữ `1.0000`.
   - Test `D` Accuracy: `0.9551 -> 0.9608`, Macro-F1: `0.9563 -> 0.9614`, **McNemar `p = 0.009475`**.
   - Regression tradeoff ghi nhận: `ZOOM_IN` F1 `0.9824 -> 0.9723` (`-0.0101`), `MOUSE_UP` `-0.0041`, `SCROLL_DOWN` `-0.0045`.
   - `pytest Danh-model/tests/`: **`320 passed, 0 failed, 0 skipped`** (`72.95s`).
3. **Đề xuất tiếp theo (không retrain thêm khi chưa duyệt):** Thu thêm ảnh thật từ 2–3 unseen subjects mới (gồm `CLICK` nghiêng tay và `ZOOM_OUT` xoay ngang) rồi lặp lại quy trình DRY-RUN + LIVE validation.

---

## 5. Limitations & Final Verdict

- **Limitations:** Chưa có human-in-the-loop webcam/`--live` verification; tổng quát hóa mới đo trên 4 subjects (`A, B, C, D`); còn `15/285` lỗi `CLICK -> ZOOM_OUT` và `ZOOM_IN` giảm nhẹ `-0.0101`.
- **Final Verdict:** **PASS WITH WARNINGS** *(Baseline offline sau retrain đã xác minh ổn định; **CHƯA LIVE READY** cho đến khi hoàn tất manual DRY-RUN & human webcam verification).*
