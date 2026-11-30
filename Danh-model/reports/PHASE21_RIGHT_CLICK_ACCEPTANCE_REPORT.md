# PHASE 21 — RIGHT_CLICK ACCEPTANCE VERIFICATION REPORT (`Danh-model/` ONLY)

**Date:** 2026-11-30  
**Scope:** `D:\MayHoc\machine-learning\Danh-model\` ONLY (read-only verification + DRY-RUN/unit tests; zero retraining, zero `--live` execution)  
**Status Banner:** `OFFLINE ACCEPTANCE PASSED — LIVE HUMAN VERIFICATION PENDING`

---

## 1. Executive Summary

Xác minh độc lập toàn bộ pipeline 12 lớp và tích hợp `RIGHT_CLICK`:
- Artifact đang ship trong `Danh-model/models/` chứa đủ 12 lớp (`classes.json` khớp `config.CLASSES` và `metadata.json`), `predict_proba` trả về 12 xác suất, và từ chối model 11 lớp cũ (`backup_11class/`) khi đối chiếu với cấu hình hiện tại.
- Trên tập Test độc lập Subject D (`2,985` mẫu), `RIGHT_CLICK` đạt **Precision = `1.0000`**, **Recall = `1.0000`**, **F1 = `1.0000`** (`165/165`), **0 nhầm lẫn** với `CLICK` hay 10 lớp còn lại, confidence tối thiểu **`0.9660`**.
- Toàn bộ chỉ số tổng thể tăng so với baseline 11 lớp cũ: Test Accuracy `0.938846` -> **`0.955109`**, Macro-F1 `0.935974` -> **`0.956276`**.
- Virtual Mouse mapping (`CLICK` -> `left_click`, `RIGHT_CLICK` -> `right_click`), anti-repeat latch, cooldown, drag-to-click guard (`QA7-07`), `LOW_CONFIDENCE`/`NO_HAND` gating và fail-safe đều được xác minh ở chế độ `DRY-RUN`.
- Chưa kiểm thử webcam thực tế và `--live` theo chính sách an toàn.

---

## 2. Artifact Identity

| Artifact | Path | Size (bytes) | SHA-256 |
|---|---|---:|---|
| Model pipeline | `Danh-model/models/best_svm_pipeline.joblib` | 807,709 | `0a65457419156ecaa6138fb85fd304b03b3989751f6c4d9ce3f02c9285bf367d` |
| Class mapping | `Danh-model/models/classes.json` | 200 | `64b793988bb5da92fe5824be684283f4411baf09bfcf0633b5dcee4160c6ca79` |
| Model metadata | `Danh-model/models/metadata.json` | 2,247 | `bebff44a750f8d1658af7f6c0805e0bbc181efef6346ab29710afca169da9f31` |
| Extraction manifest | `Danh-model/models/extraction_manifest.json` | 1,725 | `9352b10331d24ce1d12ec6869c102bd0a2079c78cb3bf78afe6ee541e596babf` |
| Train cache | `Danh-model/models/features_train.npz` | 1,679,940 | `30a53041e44c6af6c0e890c7783fb1d19f8aa352a14f65161bf9c0d9dca78ba5` |
| Val cache | `Danh-model/models/features_val.npz` | 334,349 | `81aba54575736368f3980e6de1898f19462745746e9e6c96a18e1b33505d2c89` |
| Test cache | `Danh-model/models/features_test.npz` | 676,162 | `5c298fb44e2239d453ee1eaae82d30846e3a7ac5837aeb9d9d33ca2b8399f3b9` |

- **Training timestamp (`created_at_utc`):** `2026-11-30T14:38:03.527302+00:00`
- **Model type:** `Pipeline(StandardScaler -> CalibratedClassifierCV[SVC(kernel='rbf'), method='sigmoid', cv=5, ensemble=False])`
- **Best params:** `C=100.0`, `gamma=0.01`, `class_weight='balanced'` (`1,171` support vectors)
- **Dataset counts in metadata:** `base_train_samples=7,420`, `train_samples=15,256` (với `ZOOM_IN`/`ZOOM_OUT` tilt augmentation), `val_samples=1,463`.

---

## 3. 12-Class Mapping Verification

- `classes.json` và `metadata["classes"]` khớp nhau và khớp `config.CLASSES`:
  `['CLICK', 'MOUSE_DOWN', 'MOUSE_LEFT', 'MOUSE_RIGHT', 'MOUSE_UP', 'RIGHT_CLICK', 'SCROLL_DOWN', 'SCROLL_LEFT', 'SCROLL_RIGHT', 'SCROLL_UP', 'ZOOM_IN', 'ZOOM_OUT']` (`len=12`).
- `CLICK` ở index `0`, `RIGHT_CLICK` ở index `5`.
- `pipeline.classes_.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]`.
- `predict_proba(X_test)` trả về shape `(2985, 12)` với tổng xác suất mỗi hàng bằng `1.0`.
- Kiểm tra từ chối model 11 lớp cũ (`Danh-model/models/backup_11class/`): `GesturePredictor` raise `ValueError: Class mapping in ... does not match configured CLASSES`.

---

## 4. Dataset / Test Set Evidence

- **Independent Test split (`features_test.npz`):** `2,985` mẫu thuộc duy nhất Subject **`D`** (`subjects == ['D']`), tách biệt hoàn toàn với Train/Val (`subjects == ['A', 'B', 'C']`).
- **Không trộn dữ liệu / không retrain / không dữ liệu giả:** Toàn bộ đánh giá Phase 21 tính trực tiếp từ `features_test.npz` và `best_svm_pipeline.joblib` đang ship.

---

## 5. Overall Evaluation Metrics (So sánh 11 lớp cũ vs 12 lớp mới)

| Split | Metric | 11-class Backup (dataset cũ) | 12-class Active (dataset mới) | Delta |
|---|---|---:|---:|---:|
| **Val (`A,B,C`)** | Samples | 654 | 1,463 | +809 |
| | Accuracy | 0.990826 | **0.991114** | +0.000288 |
| | Macro F1 | 0.991772 | **0.991446** | -0.000326 |
| **Test (`D`)** | Samples | 1,161 | 2,985 | +1,824 |
| | Accuracy | 0.938846 | **0.955109** | **+0.016263** |
| | Macro Precision | 0.942300 | **0.957641** | **+0.015341** |
| | Macro Recall | 0.937742 | **0.957462** | **+0.019720** |
| | Macro F1 | 0.935974 | **0.956276** | **+0.020302** |

---

## 6. Per-Class Metrics (Test Subject D, N=2,985)

| Class | Precision | Recall | F1-score | Support | 11-class Old F1 (Old Support) |
|---|---:|---:|---:|---:|---:|
| `CLICK` | 0.9714 | 0.8351 | 0.8981 | 285 | 0.9714 (125) |
| `MOUSE_DOWN` | 0.8884 | 0.9729 | 0.9287 | 221 | 0.9308 (80) |
| `MOUSE_LEFT` | 0.9656 | 0.9806 | 0.9731 | 258 | 0.9813 (109) |
| `MOUSE_RIGHT` | 0.9915 | 0.9000 | 0.9435 | 260 | 0.8976 (112) |
| `MOUSE_UP` | 0.9841 | 0.9686 | 0.9763 | 255 | 0.8295 (102) |
| **`RIGHT_CLICK`** | **1.0000** | **1.0000** | **1.0000** | **165** | *(new)* |
| `SCROLL_DOWN` | 0.9649 | 0.9129 | 0.9382 | 241 | 0.9418 (93) |
| `SCROLL_LEFT` | 0.9852 | 0.9925 | 0.9888 | 268 | 0.9956 (114) |
| `SCROLL_RIGHT` | 0.9011 | 0.9919 | 0.9443 | 248 | 0.9050 (101) |
| `SCROLL_UP` | 0.9593 | 0.9962 | 0.9774 | 260 | 0.9298 (107) |
| `ZOOM_IN` | 1.0000 | 0.9654 | 0.9824 | 260 | 0.9442 (110) |
| `ZOOM_OUT` | 0.8801 | 0.9735 | 0.9245 | 264 | 0.9686 (108) |

---

## 7. CLICK vs RIGHT_CLICK Confusion & Probability Analysis

- **Confusion Matrix (Test Subject D, N=2,985):**
  - `RIGHT_CLICK -> CLICK`: **`0`** (`0/165`).
  - `CLICK -> RIGHT_CLICK`: **`0`** (`0/285`).
  - `RIGHT_CLICK -> 10 lớp khác`: **`0`** (`165/165` đúng tuyệt đối).
  - `10 lớp khác -> RIGHT_CLICK`: **`0`** (`0` false positive).
  - Các nhầm lẫn của `CLICK` (`47/285`): `35` mẫu sang `ZOOM_OUT`, `3` `MOUSE_DOWN`, `3` `SCROLL_LEFT`, `2` `MOUSE_LEFT`, `1` `MOUSE_RIGHT`, `1` `MOUSE_UP`, `1` `SCROLL_RIGHT`, `1` `SCROLL_UP`.
  - False positive vào `CLICK`: `7` mẫu từ `ZOOM_OUT`.
- **Thống kê xác suất & margin trên Test Subject D:**
  - **`RIGHT_CLICK` (`n=165`):**
    - `P(RIGHT_CLICK)`: min **`0.9660`**, p05 **`0.9662`**, median **`0.9672`**, mean **`0.9707`**, max **`0.9999`**.
    - Mẫu có Top-1 confidence `< 0.70` hoặc `< 0.80`: **`0 / 165`**.
    - Khoảng cách xác suất `P(RIGHT_CLICK) - P(CLICK)`: min **`0.9660`**, median **`0.9672`**, mean **`0.9707`**, max **`0.9999`**.
  - **`CLICK` (`n=285`):**
    - `P(CLICK)`: min `0.0000`, p05 `0.0000`, median `0.9424`, mean `0.7995`, max `1.0000`.
    - Mẫu có Top-1 confidence `< 0.70`: **`10 / 285`** (bị `GesturePredictor` chặn thành `LOW_CONFIDENCE`, không kích hoạt click); `< 0.80`: **`11 / 285`**.
    - Các mẫu `CLICK` bị dự đoán thấp/lệch đều nghiêng về `ZOOM_OUT`, `SCROLL_LEFT`, `MOUSE_LEFT`, `MOUSE_DOWN`, `SCROLL_RIGHT`, `MOUSE_UP` — **không có mẫu nào nghiêng về `RIGHT_CLICK`**.

---

## 8. Virtual Mouse Mapping

Audit `Danh-model/gesture_manager.py` và `Danh-model/virtual_mouse.py`:
1. `RIGHT_CLICK` có nhánh mapping riêng (`elif stable_gesture == "RIGHT_CLICK": self.backend.right_click()`).
2. `CLICK` giữ nguyên `self.backend.left_click()`.
3. Không có fallback mặc định từ `RIGHT_CLICK` sang `CLICK`.
4. Không thể kích hoạt nhầm `left_click()` khi đầu vào là `RIGHT_CLICK`.
5. Cooldown (`click_cooldown_s = 0.70s`) và `release_frames_required` (`2`) tách biệt theo key gesture (`"CLICK"` vs `"RIGHT_CLICK"`).
6. Giữ lâu `RIGHT_CLICK` chỉ bắn 1 lần rồi khóa (`RIGHT_CLICK_LATCHED`).
7. `LOW_CONFIDENCE` truyền `res.label = None` -> reset smoother -> `IDLE` (không click).
8. `NO_HAND` truyền `res.label = None` -> reset smoother -> `IDLE` (không click).
9. `manager.set_paused(True)` / góc trên-trái `FAIL-SAFE` trả về `PAUSED`, chặn mọi thao tác chuột; thả drag (`MOUSE_DOWN` -> `RIGHT_CLICK` / `CLICK`) trả về `DRAG_END` và không click nhầm.

---

## 9. DRY-RUN Verification

- Kiểm chứng qua `virtual_mouse.run_virtual_mouse(..., live=False, show_window=False)` sử dụng `DryRunMouseBackend` (`test_phase21_virtual_mouse_dry_run_mapping_click_vs_right_click_and_guards` & `test_production_model_and_dry_run_end_to_end_on_real_test_images`):
  - Chuỗi ảnh thật `RIGHT_CLICK` + `CLICK` từ `data/split/test/` ghi nhận đúng `["right_click", "left_click"]` trên `DryRunMouseBackend`, không gọi OS mouse API.
  - Chuỗi nhấp nháy `MOUSE_LEFT <-> MOUSE_RIGHT`, `NO_HAND`, `LOW_CONFIDENCE`, và giữ lâu đều không sinh thao tác lặp hay click ngoài ý muốn.

---

## 10. Regression Results

- **Command:** `C:\Python314\python.exe -m pytest d:\MayHoc\machine-learning\Danh-model\tests -q -ra --tb=short`
- **Before Phase 20/21:** `278 passed, 0 failed`
- **After Phase 20/21:** **`294 passed, 0 failed, 0 skipped`** in `61.05s`
- **New tests added:**
  - `tests/test_phase20_low_info_closure.py` (`13` tests)
  - `tests/test_phase21_right_click_acceptance.py` (`3` tests)
- **Artifacts:** Tất cả SHA-256 trong `Danh-model/models/` giữ nguyên 100%.

---

## 11. Manual Webcam Test Procedure (DRY-RUN trước, LIVE sau)

1. **Bước 1 — Webcam Display-Only (tuỳ chọn):**
   ```powershell
   C:\Python314\python.exe Danh-model/camera_test.py --threshold 0.70 --smooth 3
   ```
   Xác nhận cử chỉ `CLICK` và `RIGHT_CLICK` hiển thị ổn định trên HUD; nhấn `q` hoặc `ESC` để thoát.
2. **Bước 2 — Virtual Mouse DRY-RUN (bắt buộc trước LIVE):**
   ```powershell
   C:\Python314\python.exe Danh-model/virtual_mouse.py --threshold 0.70 --smooth 3
   ```
   Kiểm tra HUD hiện `Mode: DRY-RUN (SAFE)`:
   - Giữ `RIGHT_CLICK` -> `Action: RIGHT_CLICK (...)`, sau đó chuyển `RIGHT_CLICK_LATCHED`; chuột thật đứng yên.
   - Thả tay rồi thử `CLICK` -> `Action: CLICK (...)` -> `CLICK_LATCHED`.
   - Thử `MOUSE_DOWN` drag rồi chuyển `CLICK` -> `Action: DRAG_END`, không sinh `CLICK`.
3. **Bước 3 — Live Verification (chỉ khi người dùng chủ động test):**
   Điền kết quả 12 cử chỉ và checklist vào `Danh-model/reports/LIVE_TEST_LOG_TEMPLATE.md` khi chạy `virtual_mouse.py --live` trên cửa sổ thường (không Admin) với fail-safe góc trên-trái màn hình.

---

## 12. LIVE Limitations

- `--live` bị cấm trong quá trình kiểm thử tự động theo chính sách an toàn.
- Chỉ mới kiểm chứng `Win32MouseBackend.right_click()` qua mock `ctypes.windll.user32.SendInput` (`MOUSEEVENTF_RIGHTDOWN`, `MOUSEEVENTF_RIGHTUP`).
- Độ chính xác liên tục trên webcam thật dưới điều kiện ánh sáng, tốc độ chuyển động tay thực tế của người dùng chưa được đo.

---

## 13. Remaining Risks

1. **Chưa có human-in-the-loop webcam/`--live` verification** cho cả `RIGHT_CLICK` lẫn 11 lớp cũ trên máy thật.
2. **Recall `CLICK` trên Subject D mới là `0.8351`** (giảm so với `0.9520` trên tập test cũ nhỏ hơn, chủ yếu do `35/285` ảnh `CLICK` nhầm sang `ZOOM_OUT` ở các góc nhìn gần nhau; không nhầm sang `RIGHT_CLICK`).
3. **Độ trễ SVM p50 (`~4.66–7.33 ms`)** tăng so với bản 11 lớp (`~1.77 ms`) do tăng support vectors (`862 -> 1,171`).

---

## 14. Final Verdict

**OFFLINE ACCEPTANCE PASSED — LIVE HUMAN VERIFICATION PENDING**

**Overall Verdict:** **PASS WITH WARNINGS**
