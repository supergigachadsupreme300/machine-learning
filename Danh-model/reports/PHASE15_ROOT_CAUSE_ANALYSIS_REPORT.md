# PHASE 15 — ROOT CAUSE ANALYSIS REPORT (`Danh-model/` ONLY)

**Phạm vi:** `Danh-model/` ONLY (không truy cập/chỉnh sửa module khác)  
**Trạng thái điều tra:** Đã kiểm chứng toàn bộ bằng đọc code, probe thực nghiệm offline trên mô hình & tập Test thực tế (`1,161` mẫu Subject D), mô phỏng `GestureSmoother`/`cv2.flip`, và chạy **`171/171` pytest** (`+3` test telemetry mới). Các phiên **LIVE thực tế trên máy người dùng** được ghi nhận đúng trạng thái **`NOT TESTED` / `BLOCKED`** theo ràng buộc an toàn.

---

## 1. Bảng Tổng Kết Giả Thuyết Theo Từng Tầng (`H1–H7`)

| ID | Tầng | Vấn đề | Evidence | Status | Severity | Recommendation |
|---|---|---|---|---|---|---|
| **H1** | **Camera** | Nguy cơ rớt frame/FPS thấp hoặc thoát vòng lặp im lặng khi `not ret` | `virtual_mouse.py:418-420` thoát im lặng khi `cap.read()` trả `False`. Phase 6 hardware smoke từng đo `30/30` frames tại `34.9 FPS` (cảnh trống), nhưng chưa có log từ phiên LIVE của người dùng. | **UNCONFIRMED** | Medium | Dùng `--diagnostic-log` trong phiên HITL LIVE để đo `dropped_frame_count` & `frame_interval_ms` thực tế. |
| **H2** | **MediaPipe** | Bỏ sót bàn tay (`NO_HAND`) đặc biệt ở tư thế chúc xuống | `feature_extraction_summary.json` & Phase 8: tỷ lệ miss raw trên tập ảnh thật là **`33.7%` ở `MOUSE_DOWN` (`204/606`)**, **`31.5%` ở `SCROLL_DOWN` (`192/609`)**, **`21.7%` ở `MOUSE_LEFT`**, **`13.3%` ở `MOUSE_UP`**. Probe trực tiếp `GesturePredictor`: `0/5` ảnh đầu tập Test `MOUSE_DOWN` detect được tay (`NO_HAND`). | **CONFIRMED** | **High** | Cải thiện ánh sáng/nền/khoảng cách `40–70 cm` khi test LIVE; ở phase cải tiến ML sau này, bổ sung dữ liệu góc nghiêng/chúc xuống hoặc xem xét fallback threshold MediaPipe có kiểm chứng. |
| **H3** | **SVM / Features** | 1) `MOUSE_UP` nhầm nhiều sang `ZOOM_IN`/`SCROLL_UP`; 2) `MOUSE_RIGHT` nhầm `SCROLL_RIGHT`; 3) Nhạy cảm lật gương / trái-phải tay | `evaluation_test.json` & probe trên Subject D (`N=1,161`): `MOUSE_UP` chỉ đạt raw accuracy **`71.57%` (`73/102`)**, trong đó **14/102** thành `ZOOM_IN` và **14/102** thành `SCROLL_UP` (đều đạt conf `>= 0.70`); `MOUSE_RIGHT` đạt **`83.93%` (`94/112`)** (`18/112` -> `SCROLL_RIGHT`). Probe `cv2.flip(img, 1)` làm **`MOUSE_LEFT` đảo 5/5 thành `MOUSE_RIGHT`** và **`MOUSE_RIGHT` đảo 5/5 thành `MOUSE_LEFT`/`SCROLL_LEFT`**. Ngược lại `normalization.py` & `pipeline.classes_` khớp 100% (`0` sai lệch `predict` vs `predict_proba`) → **NOT A CAUSE** cho lỗi mapping. | **CONFIRMED** | **High** | Thêm đặc trưng khoảng cách đầu ngón (Landmark `8↔12`) & góc khớp ngón để tách 1 ngón vs 2 ngón vs nắm tay (phase sau); cảnh báo người dùng dùng đúng tay & chiều gương đồng bộ tập train. |
| **H4** | **Threshold (`0.70`)** | **Nguyên nhân trực tiếp khiến `MOUSE_DOWN` gần như bất động hoàn toàn ở cấu hình mặc định `0.70`** | Probe định lượng trên `best_svm_pipeline.joblib`: trên tập **Test (D)**, **100.0% (`74/74`)** dự đoán `MOUSE_DOWN` đúng có xác suất hiệu chỉnh **`0.6470 – 0.6722` (median `0.6542`) < `0.70`** → bị loại 100% thành `LOW_CONFIDENCE` (`0/80` qua ngưỡng)! Trên **Val**, `88.1%` bị loại ở `0.70`. Giảm `0.70 -> 0.65` cứu từ `0/80 -> 65/80` (`81.25%`) ở Test và `11.9% -> 90.5%` ở Val với **`false_acc = 0.075` không đổi** trên cả 7 cử chỉ. | **CONFIRMED** | **Critical** *(cho `MOUSE_DOWN`)* | Trình người dùng phê duyệt đổi `DEFAULT_CONFIDENCE_THRESHOLD` từ `0.70` → `0.62–0.65` (hoặc tái hiệu chỉnh calibration cho `MOUSE_DOWN`) sau khi có log HITL đối chứng A/B (`0.70` vs `0.65`). |
| **H5** | **Smoothing (`stable_frames=3`)** | Reset tức thì về `0` khi rớt **chỉ 1 frame** `NO_HAND`/`LOW_CONFIDENCE`, gây chậm, đứt quãng & nhả drag giữa chừng | Code `predict.py:120-122`: `if label is None: self.reset(); return None`. Chỉ 1 frame nhiễu ở frame thứ 3 xóa sạch 2 frame đúng trước đó và đẩy `stable_label=None` vào `GestureCommandManager`, kích hoạt `release_drag()` ngay lập tức (`gesture_manager.py:397-402`). | **CONFIRMED** | **Medium** | Sau khi có log LIVE đo tỷ lệ `smoothing_reset`, xem xét cơ chế *grace period* (ví dụ giữ trạng thái qua tối đa 1 frame `None` trước khi reset cứng) hoặc `stable_frames=2` có kiểm chứng. |
| **H6** | **Command Manager** | Giải thích trực tiếp triệu chứng **Nhóm C (HUD đúng gesture nhưng chuột không phản hồi)** | Kiểm tra `gesture_manager.py`: (1) Mặc định `pointer_mode="landmark"` khiến `MOUSE_UP/LEFT/RIGHT` **không** đi theo hướng nhãn mà theo `Landmark 8`, kẹp bởi EMA `0.35` + **deadzone `3 px`** (trượt nhỏ < ~`8.6 px` hoặc chạm mép ROI bị trả `MOVE_DEADZONE`, `executed=False`); (2) `mouse_down_mode="drag"` khiến `MOUSE_DOWN` chỉ bấm giữ chuột trái (`DRAG_START`), không di chuột xuống; (3) `CLICK`/`ZOOM_IN`/`ZOOM_OUT` khóa **anti-repeat latch** sau 1 lần bấm (`*_LATCHED`, cần ≥ `2` frame hạ tay); (4) Khi `paused=True`, HUD vẫn in `Gesture: ...` trong khi manager trả `PAUSED`. | **CONFIRMED** | **High** *(lệch kỳ vọng UX + deadzone/latch)* | Chụp log HITL kiểm tra tỉ lệ `MOVE_DEADZONE`, `*_LATCHED`, `*_COOLDOWN`; cân nhắc cung cấp chế độ preset dễ dùng hơn hoặc hiển thị trực quan trạng thái `LATCHED`/`DEADZONE`/`DRAG` nổi bật trên HUD. |
| **H7** | **Windows Backend** | 1) `move_to` dùng `SetCursorPos` nhưng chưa kiểm tra `BOOL` return (`0` khi UIPI chặn); 2) Zoom 1 tick `Ctrl+Wheel` tức thời; 3) Kiểm chứng LIVE desktop chưa chạy được bởi chính sách an toàn | Kiểm tra code `virtual_mouse.py:185-190`: `SetCursorPos(cx, cy)` không kiểm tra thất bại như `SendInput` ở `_send`. Hành vi `SendInput`/`SetCursorPos` thật trên Windows desktop & ứng dụng Admin của người dùng bị **BLOCKED** ở agent (phải qua HITL ở Phase 15.4). | **CONFIRMED** *(code gap ở `SetCursorPos`)* / **BLOCKED** *(live OS verification)* | **Medium** | Kiểm tra `SetCursorPos` return value + cảnh báo UIPI tương tự `_send` ở phase sửa lỗi tiếp theo; chạy HITL LIVE test trên app thường trước app Admin. |

---

## 2. Bảng Kết Quả Của 7 Cử Chỉ Trọng Tâm

*(Do chính sách an toàn cấm Agent tự chạy `--live` và chưa nhận log HITL từ người dùng, các chỉ số **LIVE HITL** được giữ nguyên **`NOT TESTED`**; cột phụ ghi kèm **bằng chứng offline/simulated đã đo trên Test Subject D (`N=1,161`)** để phân tách rõ dữ liệu thực đo vs phần chờ HITL.)*

| Gesture | Recognition rate (HITL LIVE) | Action success rate (HITL LIVE) | Avg latency | P95 latency | Main issue (Bằng chứng code + offline Subject D) |
|---|---:|---:|---:|---:|---|
| **`MOUSE_UP`** | `NOT TESTED` *(Offline Test D: `71.57%` raw, `69/102` smooth=3)* | `NOT TESTED` | `NOT TESTED` *(Offline SVM p50: `3.62 ms`; video tracking ~`13.5 ms`)* | `NOT TESTED` | **Nhầm `ZOOM_IN` (`14/102`) & `SCROLL_UP` (`14/102`) ở SVM (H3)**; ở `landmark` mode chỉ di chuyển theo đầu ngón trỏ (H6). |
| **`MOUSE_DOWN`** | `NOT TESTED` *(Offline Test D: `92.50%` raw, nhưng **`0/80` qua `thr=0.70`**, `56/80` qua `thr=0.65` smooth=3)* | `NOT TESTED` | `NOT TESTED` | `NOT TESTED` | **100% dự đoán đúng bị loại ở `thr=0.70` (`max=0.6722`, H4)** + **MediaPipe miss `33.7%` (H2)** + mặc định là **kéo giữ chuột (`drag`)**, không phải đi xuống (H6). |
| **`MOUSE_LEFT`** | `NOT TESTED` *(Offline Test D: `96.33%` raw, `98/109` smooth=3)* | `NOT TESTED` | `NOT TESTED` | `NOT TESTED` | **Đảo ngược 100% thành `MOUSE_RIGHT` nếu lật gương/sai tay (H3)**; chuyển động chuột phụ thuộc ROI + deadzone `3 px` (H6). |
| **`MOUSE_RIGHT`** | `NOT TESTED` *(Offline Test D: `83.93%` raw, `87/112` smooth=3)* | `NOT TESTED` | `NOT TESTED` | `NOT TESTED` | **Nhầm `SCROLL_RIGHT` (`18/112`)** & nhạy cảm đảo chiều gương (H3); chuyển động phụ thuộc ROI + deadzone (H6). |
| **`CLICK`** | `NOT TESTED` *(Offline Test D: `96.80%` raw, `116/125` smooth=3)* | `NOT TESTED` | `NOT TESTED` | `NOT TESTED` | **Anti-repeat latch (`CLICK_LATCHED`) + cooldown `0.70s`** khiến giữ tay chỉ click 1 lần dù HUD vẫn hiện `CLICK` (H6); UIPI trên app Admin (H7). |
| **`ZOOM_IN`** | `NOT TESTED` *(Offline Test D: `96.36%` raw, `102/110` smooth=3)* | `NOT TESTED` | `NOT TESTED` | `NOT TESTED` | Latch + cooldown `0.60s` (H6); gửi 1 tick `Ctrl+Wheel` có thể bị app không hỗ trợ zoom hoặc UIPI bỏ qua (H7). |
| **`ZOOM_OUT`** | `NOT TESTED` *(Offline Test D: `100.0%` raw, `106/108` smooth=3)* | `NOT TESTED` | `NOT TESTED` | `NOT TESTED` | Tương tự `ZOOM_IN`: latch + cooldown `0.60s` (H6) + 1 tick `Ctrl+Wheel` / UIPI (H7). |

---

## 3. Trả Lời Trực Tiếp 12 Câu Hỏi Bắt Buộc (Mục 17)

1. **Lỗi nằm ở tầng nào?** Nằm đồng thời ở **4 tầng đã CONFIRMED**: MediaPipe detection (`H2`), SVM feature/domain generalization (`H3`), Confidence Threshold `0.70` (`H4`), Temporal Smoother hard-reset (`H5`) + UX/Logic tầng `GestureCommandManager` (`H6`) + lỗ hổng kiểm tra `SetCursorPos` ở `Win32MouseBackend` (`H7`).
2. **Có bao nhiêu root cause đã `CONFIRMED`?** Có **5 tầng có bằng chứng định lượng/mã nguồn xác nhận (`H2`, `H3`, `H4`, `H5`, `H6`)** và **1 lỗi kiểm tra lỗi `SetCursorPos` xác nhận ở code tầng `H7`** (trong khi `H1 Camera` là `UNCONFIRMED` và kiểm chứng OS LIVE của `H7` là `BLOCKED` chờ log HITL).
3. **Gesture nào có tỷ lệ nhận diện thấp nhất?** Trên tập Test Subject D: **`MOUSE_UP` có raw accuracy thấp nhất (`71.57%`)** nếu tính theo argmax không ngưỡng; nhưng **ở cấu hình mặc định `threshold=0.70`, `MOUSE_DOWN` có tỷ lệ được chấp nhận là `0.0%` (`0/80`)** — cộng thêm `33.7%` rớt ở MediaPipe.
4. **Gesture nào có độ trễ cao nhất?** Trên tập LIVE thật chưa có log HITL (`NOT TESTED`); về mặt cơ chế/offline, **`MOUSE_DOWN` và `MOUSE_UP`** chịu độ trễ xác nhận cao nhất do tỷ lệ `LOW_CONFIDENCE`/`NO_HAND` liên tục reset `GestureSmoother(3)` về `0`.
5. **Có trường hợp HUD đúng nhưng backend không thực hiện hành động không?** **CÓ (`CONFIRMED` trong code):** Xảy ra trong 4 trường hợp: (a) chạy thiếu `--live` (`DryRunMouseBackend`), (b) `CLICK`/`ZOOM_IN`/`ZOOM_OUT` đang bị `*_LATCHED` hoặc `*_COOLDOWN`, (c) `MOUSE_*` có bước dịch ngón trỏ nằm trong `MOVE_DEADZONE` (`< 3 px` sau EMA `0.35`) hoặc ở `DRAG_HOLD`, (d) `manager.paused == True` (HUD vẫn hiển thị `Gesture: <nhãn>`).
6. **Có trường hợp backend gửi lệnh thành công nhưng Windows không thực hiện không?** Ở chế độ LIVE OS thực chưa được agent kiểm tra (`BLOCKED`); trong code, `SetCursorPos` trong `Win32MouseBackend.move_to` **không kiểm tra giá trị trả về**, và các cửa sổ chạy quyền Administrator chịu **Windows UIPI** sẽ chặn `SendInput`/`SetCursorPos` từ terminal thường.
7. **Threshold có phải nguyên nhân không?** **CÓ — là nguyên nhân số 1 chặn `MOUSE_DOWN` (`CONFIRMED`)**, vì `100%` mẫu `MOUSE_DOWN` đúng trên tập Test D có xác suất `0.6470–0.6722 < 0.70`, khiến `MOUSE_DOWN` không bao giờ vượt qua ngưỡng mặc định `0.70`. Ngược lại, **không phải** nguyên nhân gây `MOUSE_UP -> ZOOM_IN` (vì lỗi đó vẫn có xác suất `>= 0.70`).
8. **Smoothing có phải nguyên nhân không?** **CÓ (yếu tố khuếch đại `CONFIRMED`):** `GestureSmoother` reset ngay về `0` khi chỉ có **1 frame** `NO_HAND`/`LOW_CONFIDENCE`, làm phản hồi chậm và ngắt `drag` giữa chừng.
9. **MediaPipe có phải nguyên nhân không?** **CÓ một phần (`CONFIRMED` trên dữ liệu thật):** Tỷ lệ rớt landmarks là `33.7%` ở `MOUSE_DOWN` và `31.5%` ở `SCROLL_DOWN`; khi tay chụp ngược/hướng xuống hoặc ánh sáng kém, `NO_HAND` liên tiếp chặn toàn bộ chuỗi phía sau.
10. **Có cần cải thiện model không, hay vấn đề nằm ở pipeline realtime?** **Cả hai:** (a) Vấn đề pipeline realtime (`threshold=0.70` chặn `MOUSE_DOWN`, `GestureSmoother` reset cứng, `landmark` + `drag` + `deadzone` + `latch` gây hiểu lầm là chuột "đơ") chiếm đa số triệu chứng Nhóm B/C/D; (b) Vấn đề ở model/feature (`MOUSE_UP -> ZOOM_IN`/`SCROLL_UP` 28%, `MOUSE_RIGHT -> SCROLL_RIGHT` 16%, nhạy cảm lật gương tay trái/phải) gây ra triệu chứng Nhóm A.
11. **Những thay đổi nào thực sự cần thiết?** Chờ phiên HITL xác nhận log thực tế rồi thực hiện theo thứ tự an toàn (xem `PHASE15_RECOMMENDATIONS_AND_NEXT_PHASE.md`).
12. **Phase tiếp theo nên sửa những file nào?** `Danh-model/config.py`, `Danh-model/predict.py`, `Danh-model/gesture_manager.py`, `Danh-model/virtual_mouse.py` (chỉ áp dụng khi bạn chạy xong HITL & phê duyệt).

---

## 4. Kiểm Chứng Regression Trong Phase 15

- **Số test trước Phase 15:** `168 passed` (`QA_AUDIT_DANH_MODEL_V6.md`).
- **Test mới thêm:** `3` tests trong `Danh-model/tests/test_phase15_diagnostic_telemetry.py` (`3 passed in 2.35s`).
- **Số test sau Phase 15:** **`171 passed, 0 failed, 0 skipped, 0 xfailed`** (`59.95s` với `python -m pytest Danh-model/tests -q -ra --tb=short`).
- **Test chưa thực hiện:** Phiên HITL LIVE 140 lần thử với webcam & chuột thật (cần người dùng tự chạy theo `PHASE15_LIVE_TEST_PROTOCOL.md`).
- **Ghi chú integrity artifacts:** Trong lần kiểm tra `2026-11-27` (`task-906`), phát hiện `features_*.npz`, `metadata.json`, `extraction_manifest.json` có timestamp `2026-11-26 22:02–22:05` (do người dùng chạy lại extraction/train trước phiên Phase 15 hôm nay); SHA-256 của `best_svm_pipeline.joblib` (`BE64C509...`) giữ nguyên và `extraction_manifest.json` khớp 100% với cả 3 file `.npz` (`171/171` passed). Phase 15 không sửa model hay dataset.

---

## 5. Addendum — Điều tra `ZOOM_IN` → `MOUSE_LEFT` / `MOUSE_RIGHT` trong LIVE

Xem phân tích đầy đủ tại [ZOOM_IN_MISCLASSIFICATION_ANALYSIS.md](file:///d:/MayHoc/machine-learning/Danh-model/reports/ZOOM_IN_MISCLASSIFICATION_ANALYSIS.md):
- **Dataset `ZOOM_IN`:** nắm tay thẳng đứng + ngón cái hướng lên (`palm_y ≈ -0.96`, góc nghiêng `p5..p95` trong `-21°..+22°`), `0/169` nhầm sang `MOUSE_LEFT`/`MOUSE_RIGHT` trên Val+Test.
- **Nguyên nhân LIVE (`conf 0.87–0.88`):** xoay/nghiêng cổ tay `±45°..±75°` làm vector rời khỏi cụm `ZOOM_IN` vào vùng `MOUSE_LEFT` (`-60° → 0.8863`) hoặc `MOUSE_RIGHT` (`+60° → 0.9010`), kết hợp sigmoid calibration bão hòa xác suất ngoài phân bố. `PAUSED (FAIL-SAFE)` chỉ chặn thực thi chuột, không ảnh hưởng prediction.
- **Telemetry bổ sung (opt-in):** `predict.py` và `diagnostic_telemetry.py` đã ghi Top-1/Top-2/Top-3 cùng `ZOOM_IN`, `MOUSE_LEFT`, `MOUSE_RIGHT` probabilities vào JSONL khi bật `--diagnostic-log`.
