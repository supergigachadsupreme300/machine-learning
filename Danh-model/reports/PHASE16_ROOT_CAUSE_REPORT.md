# PHASE 16 (WITH ADDENDUM) — ROOT CAUSE REPORT: `ZOOM_IN` & `ZOOM_OUT` LIVE MISCLASSIFICATION

**Baseline QA:** [QA_INDEPENDENT_AUDIT_2026-11-27.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/QA_INDEPENDENT_AUDIT_2026-11-27.md) + Phase 17 (`242 passed`, SVM retrain cho `ZOOM_IN` ngày `2026-11-27 15:05`).  
**Bằng chứng LIVE thực tế:**
- `ZOOM_IN`: [live_diag_zoom.jsonl](file:///d:/MayHoc/machine-learning/Danh-model/reports/live_diag_zoom.jsonl) (`17,619` frames) & [live_diag_zoom_20trials.jsonl](file:///d:/MayHoc/machine-learning/Danh-model/reports/live_diag_zoom_20trials.jsonl) (`7,995` frames).
- `ZOOM_OUT`: [live_diag_phase17.jsonl](file:///d:/MayHoc/machine-learning/Danh-model/reports/live_diag_phase17.jsonl) (`6,712` frames, ghi lúc `15:19–15:23`) + 2 ảnh chụp LIVE (`SCROLL_RIGHT 0.87`, `SCROLL_LEFT 0.94`, `SCROLL_COOLDOWN`).

---

## 1. Bảng phân loại 8 giả thuyết nguyên nhân gốc (Section 6)

| # | Nguyên nhân giả thuyết | Trạng thái | Bằng chứng xác nhận |
|---|---|---|---|
| **1** | **Dataset class overlap** *(giữa `ZOOM_IN ↔ MOUSE_*` & `ZOOM_OUT ↔ SCROLL_*`)* | **NOT A CAUSE** | Offline confusion giữa 6 lớp trên Val (`N=654`) & Test (`N=1,161`) bằng **`0`** (`0/169` cho `ZOOM_IN ↔ MOUSE_L/R`; `0/182` cho `ZOOM_OUT ↔ SCROLL_L/R`). Khoảng cách centroid `StandardScaler` là `7.34–9.62`. *(Overlap tự nhiên chỉ tồn tại nhẹ giữa `MOUSE_RIGHT → SCROLL_RIGHT` 17/112 ở Test và `ZOOM_IN ↔ MOUSE_UP` pre-Phase 17).* |
| **2** | **Inconsistent gesture definitions** *(tư thế LIVE khác hoặc biến thể rộng hơn định nghĩa hẹp trong dataset)* | **CONFIRMED** | Dataset `ZOOM_IN` (`-21°..+22°`) là nắm tay thẳng đứng ngón cái lên; `ZOOM_OUT` (`-16°..+21°`) là 5 ngón xòe thẳng đứng. Trên LIVE, `ZOOM_IN` khi giữ thẳng đứng đạt `79.8%` frame đúng trong phiên 20-trial; ngay khi nghiêng/xoay cổ tay hoặc khép nhẹ ngón ngoài, tư thế đi ra ngoài định nghĩa hẹp của tập train. |
| **3** | **Landmark orientation sensitivity** *(Vector 63D không bất biến góc xoay `XY` + thiếu mẫu nghiêng cho `ZOOM_OUT`)* | **CONFIRMED** | Xoay 108 mẫu Test thật `ZOOM_OUT` đi `-60°`/`-75°` biến **`75%`–`85.2%`** thành `SCROLL_LEFT`; xoay `+75°` biến **`73.1%`** thành `SCROLL_RIGHT`. Khi kết hợp ngón áp út/út hơi gập 50% + nghiêng `±45°`, `ZOOM_OUT` rơi xuống `13–15%`. Tương tự cơ chế đã chứng minh trên `ZOOM_IN` pre-Phase 17. |
| **4** | **Camera mirroring** | **NOT A CAUSE** | `collect_dataset.py:229` và `virtual_mouse.py:459` đều `cv2.flip(frame, 1)` đúng 1 lần; `extract_features.py:175` không lật thêm. |
| **5** | **Feature normalization mismatch** | **NOT A CAUSE** | Cả extraction và LIVE gọi chung `normalize_landmarks()` trong [normalization.py](file:///d:/MayHoc/machine-learning/Danh-model/normalization.py) (`63` chiều `float32`, `0.145 ms`). |
| **6** | **SVM class confusion** *(tại vùng ranh giới góc nghiêng lớn ở không gian 63D)* | **CONFIRMED** *(thứ phát sau #2 & #3)* | Vì không có dữ liệu `ZOOM_OUT` ở góc nghiêng `±30°..±60°` trong train (trong khi `SCROLL_LEFT/RIGHT` phủ tới `±70°–90°`), vùng feature nghiêng thuộc về siêu phẳng/support vector của `SCROLL_LEFT/RIGHT` (`kernel_similarity = 0.75–0.81` thực đo ở `live_diag_phase17.jsonl`). |
| **7** | **Temporal instability** *(Threshold `0.70`, `GestureSmoother(3)`, hay `SCROLL_COOLDOWN`)* | **NOT A CAUSE** *(cho lỗi phân loại)* | Trong `live_diag_phase17.jsonl`, tại `f=2050..2060` và `f=2202..2210`, nhãn **sai ngay từ `raw_label` ở mức `0.873` / `0.934`**, giữ ổn định nhiều frame liên tiếp. `SCROLL_COOLDOWN` chỉ là giới hạn tốc độ `0.15s` sau khi lệnh `SCROLL_*` sai mục tiêu **đã thực thi**. |
| **8** | **Confidence calibration limitations** *(RBF SVM + Platt sigmoid)* | **CONFIRMED** *(khuếch đại độ tự tin khi sai)* | `CalibratedClassifierCV(sigmoid)` chuẩn hóa tổng xác suất về 1 trên 11 lớp; khi bàn tay xòe hơi nghiêng rơi gần vùng `SCROLL_LEFT/RIGHT` (`ks ~ 0.77`), xác suất đạt ngay `0.87–0.94` dù cấu hình 5 ngón vẫn gần `ZOOM_OUT` (`top_2 = ZOOM_OUT 0.109`). P2 `ks >= 0.30` chỉ chặn ngoại lệ xa hẳn support vectors chứ không chặn vùng gần cụm `SCROLL_*`. |

*(Ghi chú thêm — **FPS variation `47.4 vs 24.7 FPS`:** **CONFIRMED** do `fps = 1/(now-prev_time)` tức thời cộng nhịp chờ phần cứng `cap.read()` webcam 30 Hz (`33.3 ms`) khi CPU chạy `~14–16 ms`, hoàn toàn **không** phải SVM bị chậm).*  
*(Trạng thái **UNCONFIRMED**: tỷ lệ chính xác định lượng từng attempt có ground-truth của `ZOOM_OUT` khi người dùng thực hiện chuỗi 20 lần giữ tay thẳng đứng có nghỉ giữa chừng trên bản telemetry mới).*

---

## 2. Trả lời tổng hợp: Tại sao `ZOOM_IN` → `MOUSE_*` và `ZOOM_OUT` → `SCROLL_*`?

Cả hai hiện tượng cùng chia sẻ **một cơ chế hình học thống nhất**:

1. **Định nghĩa dataset đều thẳng đứng và hẹp góc:**
   - `ZOOM_IN`: nắm tay + ngón cái dựng lên (`-21°..+22°`).
   - `ZOOM_OUT`: cả 5 ngón xòe thẳng đứng (`-16°..+21°`).
2. **Các lớp ngang (`MOUSE_LEFT/RIGHT`, `SCROLL_LEFT/RIGHT`) chia đôi theo số ngón duỗi và dấu tọa độ `±x`:**
   - **1 ngón trỏ ngang** (`MOUSE_LEFT` / `MOUSE_RIGHT`) ↔ gần cấu trúc nắm tay có hướng khi `ZOOM_IN` nghiêng `±45°..±75°`.
   - **2+ ngón duỗi ngang** (`SCROLL_LEFT` / `SCROLL_RIGHT`) ↔ gần cấu trúc bàn tay mở khi `ZOOM_OUT` nghiêng `±45°..±75°` (nhất là khi góc nghiêng/yaw làm ngón áp út/út hơi khuất hoặc hơi gập).
3. **Phase 17 mới xử lý `ZOOM_IN`, chưa xử lý `ZOOM_OUT`:**
   - Sau Phase 17, `ZOOM_IN` nghiêng `±60°` đạt `97.3–100%` `ZOOM_IN` (Test D: `110/110`), nhưng `ZOOM_OUT` vẫn giữ phân bố train hẹp `-15.5°..+21.0°` nên trong `live_diag_phase17.jsonl` vẫn ghi nhận `20` lần chuyển tiếp trực tiếp `ZOOM_OUT ↔ SCROLL_LEFT/RIGHT` (`f=2049→2050`: `ZOOM_OUT 0.811 → SCROLL_RIGHT 0.873`, `top_2=ZOOM_OUT 0.109`).

---

## 3. Ma trận nhầm lẫn 6×6 trên Test Subject D (`N=1,161` tổng, trích 6 lớp = `654` mẫu)

*(Đầy đủ trên artifact hiện tại `best_svm_pipeline.joblib`: Accuracy toàn bộ `0.9414`, Macro-F1 `0.9388`; xem chi tiết tại [PHASE16_ZOOM_IN_DATASET_ANALYSIS.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/PHASE16_ZOOM_IN_DATASET_ANALYSIS.md)).*

| True \ Pred | `ZOOM_IN` | `MOUSE_LEFT` | `MOUSE_RIGHT` | `ZOOM_OUT` | `SCROLL_LEFT` | `SCROLL_RIGHT` |
|---|---:|---:|---:|---:|---:|---:|
| **`ZOOM_IN` (110)** | **110** | 0 | 0 | 0 | 0 | 0 |
| **`MOUSE_LEFT` (109)** | 0 | **105** | 0 | 0 | 2 | 0 |
| **`MOUSE_RIGHT` (112)** | 1 | 0 | **94** | 0 | 0 | 17 |
| **`ZOOM_OUT` (108)** | 0 | 0 | 0 | **108** | 0 | 0 |
| **`SCROLL_LEFT` (114)** | 0 | 0 | 0 | 0 | **114** | 0 |
| **`SCROLL_RIGHT` (101)** | 0 | 0 | 0 | 0 | 0 | **100** |

---

## 4. Safe Continuous LIVE Protocol cho `ZOOM_OUT` (với telemetry 6 lớp & tách timing mới)

1. Khởi chạy chế độ **dry-run** trước (tránh phát cuộn ngang/zoom thật vào cửa sổ khác):
   ```powershell
   python machine-learning/Danh-model/virtual_mouse.py --diagnostic-log machine-learning/Danh-model/reports/live_diag_zoom_out_trials.jsonl
   ```
2. Thực hiện **20 lần giữ tư thế `ZOOM_OUT`** (xòe cả 5 ngón thẳng đứng `0°`, giữ `2s`/lần, hạ tay nghỉ `2s` giữa mỗi lần để tạo ranh giới `NO_HAND`).
3. Thử nghiệm thêm có ghi chú:
   - Nhóm A (10 lần): Giữ 5 ngón thật thẳng đứng `0°` (`p5..p95` của dataset).
   - Nhóm B (10 lần): Nghiêng cổ tay nhẹ `±25°..±40°` để log lại toàn bộ `tracked_probabilities` (`ZOOM_IN`, `ZOOM_OUT`, `MOUSE_LEFT`, `MOUSE_RIGHT`, `SCROLL_LEFT`, `SCROLL_RIGHT`) và `timings_ms` (`camera_acquisition_ms`, `mediapipe_ms`, `feature_extraction_ms`, `svm_ms`).
