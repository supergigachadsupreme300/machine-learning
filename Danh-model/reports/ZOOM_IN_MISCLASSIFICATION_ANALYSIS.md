# PHASE 15 ADDENDUM — `ZOOM_IN_MISCLASSIFICATION_ANALYSIS` (`Danh-model/` ONLY)

**Phạm vi:** `D:\MayHoc\machine-learning\Danh-model\` ONLY  
**Trạng thái ràng buộc:** Không sửa dataset, không retrain SVM, không đổi class mapping/feature/threshold/smoothing mặc định, không vô hiệu hóa fail-safe.

---

## 1. Tóm tắt sự cố LIVE & Bằng chứng định lượng thu thập được

- **Báo cáo người dùng (2 ảnh chụp LIVE):**
  - Ảnh 1: thực hiện cử chỉ dự định `ZOOM_IN` → hệ thống hiển thị `MOUSE_LEFT`, confidence `0.88`, `Mode: PAUSED (FAIL-SAFE)`, `Action: PAUSED (manager paused)`.
  - Ảnh 2: thực hiện cử chỉ dự định `ZOOM_IN` → hệ thống hiển thị `MOUSE_RIGHT`, confidence `0.87`, `Mode: PAUSED (FAIL-SAFE)`, `Action: PAUSED (manager paused)`.
- **Đối chiếu nhật ký LIVE thực tế trong [live_diag.jsonl](file:///d:/MayHoc/machine-learning/Danh-model/reports/live_diag.jsonl) (`4,304` frames):**
  - `FAIL-SAFE` kích hoạt tại `frame 1129` khi con trỏ OS ở `[0, 0]`; `3,176/4,304` frames về sau có `pause_state=True, pause_reason="FAIL-SAFE"`.
  - Khi đang paused, các frame `2426..2432` nhận diện `ZOOM_IN` (`0.7997..0.8176`), ngay sau đó tại `2433..2434` chuyển sang `MOUSE_LEFT` (`0.9784 / 0.9747`) và `2440..2470` ổn định ở `MOUSE_LEFT` (`0.8685..0.8806`). Ở một đoạn khác (`2582..2635`), hệ thống ổn định ở `MOUSE_RIGHT` (`0.870..0.875`).

---

## 2. Phân tách hai vấn đề: Classification vs Fail-safe

| Khía cạnh | Vấn đề A — Classification | Vấn đề B — Fail-safe (`PAUSED`) |
|---|---|---|
| **Vị trí code** | `predict.py` (`GesturePredictor.predict_bgr`, `normalization.py`) | `virtual_mouse.py:416-420`, `gesture_manager.py:424-425` |
| **Ảnh hưởng lên dự đoán SVM?** | Có — trả trực tiếp `MOUSE_LEFT` / `MOUSE_RIGHT` (> `0.70`) | **KHÔNG.** `predict_bgr()` và `GestureSmoother.update()` chạy trước và độc lập hoàn toàn với `manager.paused` (`virtual_mouse.py:454-465`). |
| **Ảnh hưởng lên thực thi chuột?** | Nếu không pause, `MOUSE_LEFT`/`MOUSE_RIGHT` sẽ di chuyển chuột theo `Landmark 8` | **CÓ.** Khi `manager.paused == True`, `handle_prediction()` trả `ActionOutcome("PAUSED", False, "manager paused")`, chặn 100% OS mouse/zoom input. |
| **Kết luận tách bạch** | Là nguyên nhân khiến HUD hiển thị sai nhãn | **Không phải nguyên nhân gây misclassification.** Hai ảnh chỉ tình cờ chụp lúc con trỏ OS đã chạm góc `[0, 0]`. |

---

## 3. Task 1 & Task 3 — Định nghĩa Dataset `ZOOM_IN` vs `MOUSE_LEFT` / `MOUSE_RIGHT` & Pipeline Feature

Kiểm tra trực tiếp [features_train.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_train.npz), [features_val.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_val.npz), [features_test.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_test.npz) và [feature_extraction_summary.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/feature_extraction_summary.json):

### 3.1. Số lượng mẫu và tỷ lệ phát hiện theo split & subject

| Lớp | Train (`A/B/C`) detected / raw | Val (`A/B/C`) detected / raw | Test (`D`) detected / raw |
|---|---:|---:|---:|
| **`ZOOM_IN`** | `327 / 427` (`A=158, B=87, C=82`, miss `23.42%`) | `59 / 75` (`A=28, B=12, C=19`, miss `21.33%`) | `110 / 110` (`D=110`, miss `0.0%`) |
| **`MOUSE_LEFT`** | `311 / 419` (`A=143, B=82, C=86`, miss `25.78%`) | `54 / 74` (`A=21, B=19, C=14`, miss `27.03%`) | `109 / 112` (`D=109`, miss `2.68%`) |
| **`MOUSE_RIGHT`** | `386 / 430` (`A=216, B=85, C=85`, miss `10.23%`) | `71 / 76` (`A=40, B=16, C=15`, miss `6.58%`) | `112 / 112` (`D=112`, miss `0.0%`) |

### 3.2. Đặc trưng hình học 3D chuẩn hóa (`(21, 3)` sau tịnh tiến Wrist `0` & chia scale `0→9`)

- **`ZOOM_IN` (bàn tay thẳng đứng — nắm tay + ngón cái hướng lên):**
  - Trục lòng bàn tay `Palm(0→9)` trung bình: `(-0.03, -0.96, -0.03)` (Train), `(+0.00, -0.97, -0.03)` (Test) → thẳng đứng hướng lên (`-y`).
  - `Thumb(2→4)` duỗi thẳng lên: vector `(-0.02, -0.47, -0.06)`, độ thẳng `0.889`, `tip_y - mcp_y = -0.827`, khoảng cách `tip(4)→wrist(0)` = `1.18` (Train) / `1.16` (Test).
  - Bốn ngón `Index`, `Middle`, `Ring`, `Pinky` gập chặt: độ thẳng `0.447 / 0.413 / 0.386 / 0.415`, `tip→wrist` = `0.94 / 0.83 / 0.76 / 0.76`, khoảng cách `thumb(4)↔index(8)` = `0.32` (Train) / `0.29` (Test).
  - Góc nghiêng mặt phẳng ảnh `atan2(x9, -y9)` (`0°` = thẳng đứng tuyệt đối):
    - Train (`A,B,C`): `p5 = -21.3°`, `median = -3.9°`, `p95 = +21.7°` (`A` nghiêng phải nhẹ `palm_x=+0.07`, `B` `-0.07`, `C` nghiêng trái nhẹ `-0.17`).
    - Val: `p5 = -22.9°`, `median = -6.8°`, `p95 = +21.8°`.
    - Test (`D`): `p5 = -13.8°`, `median = -1.2°`, `p95 = +25.6°` (`palm_x = +0.00`).
- **Đối chiếu `MOUSE_LEFT` & `MOUSE_RIGHT`:**
  - `MOUSE_LEFT`: `Palm(0→9) = (-0.70, -0.56, -0.19)`, `Index(5→8)` duỗi thẳng sang trái `(-0.87, +0.03, -0.27)` (`straight = 0.987`, `tip→wrist = 1.86`).
  - `MOUSE_RIGHT`: `Palm(0→9) = (+0.73, -0.42, -0.29)`, `Index(5→8)` duỗi thẳng sang phải `(+0.88, -0.03, -0.30)` (`straight = 0.985`, `tip→wrist = 1.97`).

### 3.3. Kiểm tra Feature Pipeline & Mirroring (Task 3)

- **Số chiều & Normalization:** Cả extraction (`extract_features.py:187`) và LIVE (`predict.py:446`) đều gọi `normalize_landmarks()` trong [normalization.py](file:///d:/MayHoc/machine-learning/Danh-model/normalization.py) cho vector `63` chiều (`float32`), giữ nguyên thứ tự landmark `0..20`. **Không có sai lệch code giữa train và LIVE.**
- **Camera mirroring:** `collect_dataset.py:229` và `virtual_mouse.py:449` đều dùng `cv2.flip(frame, 1)` đúng 1 lần; `extract_features.py:175` không lật thêm. Ngoài ra, lật trục `X` (`-x`) centroid `ZOOM_IN` vẫn ra `ZOOM_IN (0.8023)` do `ZOOM_IN` đối xứng dọc.
- **Điểm nhạy cảm cốt lõi của feature:** `normalize_landmarks()` **không chuẩn hóa góc xoay trong mặt phẳng (`roll`) hay góc nghiêng cổ tay**. Mọi thành phần tọa độ `(x, y, z)` đều gắn chặt vào hướng trên-dưới-trái-phải của khung hình camera.

---

## 4. Task 4 — Phân tích Confusion & Thực nghiệm nhạy góc nghiêng

### 4.1. Confusion offline (Val `N=654`, Test `N=1,161`)

- **Val:** `ZOOM_IN` đúng `58/59` (`98.3%`), sai `1 → MOUSE_UP`, **`0` lần nhầm `MOUSE_LEFT` hay `MOUSE_RIGHT`** (`max P(MOUSE_LEFT)=0.1283`, `max P(MOUSE_RIGHT)=0.0010`).
- **Test (Subject D, accuracy `0.9388`):** `ZOOM_IN` đúng `106/110` (`96.4%`), sai `4 → MOUSE_UP`, **`0` lần nhầm `MOUSE_LEFT` hay `MOUSE_RIGHT`** (`max P(MOUSE_LEFT)=0.0001`, `max P(MOUSE_RIGHT)=0.0001`). Chiều ngược lại có `14/102` mẫu `MOUSE_UP` bị đoán thành `ZOOM_IN`.
- **Khoảng cách centroid trong không gian `StandardScaler`:** Gần `ZOOM_IN` nhất là `SCROLL_UP (2.207)`, `MOUSE_UP (2.757)`, `CLICK (2.937)`, `ZOOM_OUT (3.295)`; xa hơn rất nhiều là `MOUSE_LEFT (6.867)` và `MOUSE_RIGHT (8.240)`. → **Không có class overlap tự nhiên giữa `ZOOM_IN` thẳng đứng với `MOUSE_LEFT/RIGHT` trên dataset chuẩn.**

### 4.2. Thực nghiệm xoay góc nghiêng bàn tay trên toàn bộ `110` mẫu Test `ZOOM_IN`

Xoay các mẫu `ZOOM_IN` thật của Subject D trong mặt phẳng `XY` quanh cổ tay `0`:

| Góc nghiêng `XY` (`0°` = thẳng đứng) | Dự đoán trên `110` mẫu `ZOOM_IN` | `mean P(ZOOM_IN)` | `mean P(MOUSE_LEFT)` | `mean P(MOUSE_RIGHT)` |
|---:|---|---:|---:|---:|
| **`-75°`** (nghiêng trái mạnh) | **`110/110 MOUSE_LEFT` (100%)** | `0.0014` | **`0.8486`** | `0.0000` |
| **`-60°`** (nghiêng trái) | **`91/110 MOUSE_LEFT`**, `18 ZOOM_IN`, `1 MOUSE_UP` | `0.1480` | **`0.7159`** *(centroid: `0.8863`)* | `0.0000` |
| **`-45°`** | `61 MOUSE_LEFT`, `49 ZOOM_IN` | `0.4317` | `0.4891` | `0.0000` |
| **`+0°`** (chuẩn dataset) | **`106 ZOOM_IN`**, `4 MOUSE_UP` | **`0.7795`** | `0.0000` | `0.0000` |
| **`+45°`** | `57 MOUSE_RIGHT`, `22 CLICK`, `19 MOUSE_UP`, `12 ZOOM_IN` | `0.1351` | `0.0000` | `0.3793` |
| **`+60°`** (nghiêng phải) | **`109/110 MOUSE_RIGHT` (99.1%)**, `1 CLICK` | `0.0000` | `0.0132` | **`0.8907`** *(centroid: `0.9010`)* |
| **`+75°`** (nghiêng phải mạnh) | **`86 MOUSE_RIGHT`**, `24 MOUSE_LEFT` | `0.0000` | `0.1703` | **`0.7431`** |

---

## 5. Task 2 — Bổ sung Telemetry Xác suất Top-3 & Lớp mục tiêu

Để tránh chỉ nhìn Top-1 confidence khi debug LIVE, đã bổ sung **opt-in diagnostic metadata** (không làm thay đổi dự đoán, threshold, smoothing hay hành vi chuột mặc định):
- [predict.py](file:///d:/MayHoc/machine-learning/Danh-model/predict.py): `PredictionResult` thêm 2 trường tùy chọn `top_probabilities` (Top-3 `[(label, prob), ...]`) và `class_probabilities` (`dict` đủ 11 lớp).
- [diagnostic_telemetry.py](file:///d:/MayHoc/machine-learning/Danh-model/diagnostic_telemetry.py): Khi chạy `--diagnostic-log`, trường `svm` ghi thêm `top_1_class`, `top_1_probability`, `top_2_class`, `top_2_probability`, `top_3_class`, `top_3_probability`, `top_3`, và `tracked_probabilities` (`{"ZOOM_IN": ..., "MOUSE_LEFT": ..., "MOUSE_RIGHT": ...}`).

---

## 6. Trả lời trực tiếp 8 câu hỏi Deliverable

1. **Dataset định nghĩa chính xác tư thế `ZOOM_IN` như thế nào?**  
   Bàn tay **thẳng đứng hướng lên** (`palm_y ≈ -0.96`, độ lệch góc `p5..p95` chỉ trong khoảng `-21°..+22°`), **ngón cái dựng thẳng lên** (`straight_mean = 0.889`), **4 ngón trỏ/giữa/áp út/út gập vào lòng bàn tay** (`straight_mean = 0.39..0.45`, đầu ngón trỏ cách cổ tay `0.94` so với `1.86–1.97` khi duỗi).
2. **Tư thế LIVE có khớp với dataset không?**  
   Không hoàn toàn ở các frame bị lỗi: người dùng hoặc **nghiêng cổ tay/bàn tay sang trái/phải vượt quá `±35°..±60°`**, hoặc quay nghiêng góc nhìn khiến hướng trục tay/ngón cái lệch sang `-x` hoặc `+x` so với phạm vi `±22°` của tập train. Ở các đoạn giữ tay thẳng đứng (`frames 296..358`, `1933..1956`, `2426..2432`, `4154..4182` trong `live_diag.jsonl`), mô hình vẫn nhận đúng `ZOOM_IN` (`0.80–0.97`).
3. **Vì sao `ZOOM_IN` bị phân loại thành `MOUSE_LEFT`?**  
   Khi bàn tay `ZOOM_IN` bị nghiêng/xoay sang trái (`-45°` đến `-75°`) hoặc cổ tay lệch sang `-x`, toàn bộ vector `Palm(0→9)` và `Thumb/Knuckles` mang tọa độ `x < 0` tương tự tư thế chỉ ngang trái của `MOUSE_LEFT`. Xoay `-60°` trên centroid `ZOOM_IN` cho `MOUSE_LEFT` với xác suất `0.8863`; xoay `-75°` đẩy `110/110` mẫu Test sang `MOUSE_LEFT`.
4. **Vì sao `ZOOM_IN` bị phân loại thành `MOUSE_RIGHT`?**  
   Đối xứng chiều ngược lại: khi bàn tay nghiêng/xoay sang phải (`+45°` đến `+60°`), các vector chuyển sang `+x`, rơi vào nửa không gian của `MOUSE_RIGHT`. Xoay `+60°` trên centroid cho `MOUSE_RIGHT` (`0.9010`), và trên `110` mẫu Test cho `109/110` (`99.1%`) thành `MOUSE_RIGHT` (`mean_p = 0.8907`).
5. **Confidence cao (`0.87–0.88`) có thể được giải thích như thế nào?**  
   Pipeline dùng `SVC(C=100, gamma='scale', RBF)` bọc bởi `CalibratedClassifierCV(method='sigmoid', cv=5)`. RBF là hàm nhân cục bộ gắn quanh support vectors: ngay khi tư thế lệch khỏi cụm `ZOOM_IN` (`±45°+`), `P(ZOOM_IN)` rớt xuống `~0.0001`, còn hàm sigmoid từng lớp + bước chuẩn hóa tổng `p_i / sum(p)` bão hòa về phía lớp có nửa không gian gần nhất (`MOUSE_LEFT` / `MOUSE_RIGHT`) ở mức `0.87–0.90` thay vì trả entropy đều (`0.09`), ngay cả trên mẫu OOD (ví dụ `np.zeros(63)` vẫn ra `MOUSE_LEFT = 0.7473`).
6. **Có vấn đề về feature extraction hoặc normalization không?**  
   Không có bug hay mismatch code (`63` chiều, `normalize_landmarks()`, và `cv2.flip(frame, 1)` giống hệt giữa offline và LIVE). Tuy nhiên, thuật toán chuẩn hóa hiện tại **không bất biến phép xoay (`rotation-invariant`)**, nên chỉ cần nghiêng tay là đổi hoàn toàn phân lớp.
7. **Có dấu hiệu class overlap không?**  
   Offline **không có overlap** giữa `ZOOM_IN` với `MOUSE_LEFT`/`MOUSE_RIGHT` (`0/169` trên Val+Test; khoảng cách centroid `StandardScaler` lần lượt là `6.867` và `8.240`). Overlap thực tế trên dataset chuẩn chỉ tồn tại giữa `ZOOM_IN` với `MOUSE_UP` (`dist = 2.757`; `14/102` `MOUSE_UP` nhầm sang `ZOOM_IN` ở Test). Nhầm với `MOUSE_LEFT/RIGHT` phát sinh **ngoài phân bố train (`OOD tilt`)** trong LIVE.
8. **Có cần thay đổi dataset/model không, hay chỉ cần điều chỉnh cách thực hiện gesture?**  
   - **Trước mắt (không sửa model):** Chỉ cần điều chỉnh cách đặt tay theo đúng tư thế dataset (`Task 5` bên dưới) là hệ thống đã nhận đúng `ZOOM_IN`.
   - **Dài hạn (phase cải tiến model riêng sau khi người dùng phê duyệt):** Nếu muốn người dùng được phép nghiêng tay thoải mái hơn khi `ZOOM_IN`, cần bổ sung mẫu `ZOOM_IN` với góc nghiêng `±30°..±45°` và/hoặc đánh giá thêm cơ chế OOD rejection để mô hình không tự tin `0.88` trên tư thế ngoài phân bố.

---

## 7. Task 5 — Hướng dẫn tái hiện an toàn trên phiên LIVE

1. Di chuyển chuột thật ra khỏi góc trên-trái (`(0, 0)`) để không tự kích hoạt `FAIL-SAFE`.
2. Khởi động lệnh kèm telemetry mới (đã ghi Top-3 & `tracked_probabilities`):
   ```powershell
   python machine-learning/Danh-model/virtual_mouse.py --live --diagnostic-log machine-learning/Danh-model/reports/live_diag_zoom.jsonl
   ```
3. Nếu HUD đang hiện `Mode: PAUSED`, nhấn **`p`** một lần để chuyển sang `ACTIVE`.
4. Đặt bàn tay cách webcam `40–70 cm`, **giữ cẳng tay và mu bàn tay thẳng đứng (`0°`, không nghiêng trái/phải)**, **ngón cái dựng thẳng lên**, **4 ngón còn lại nắm gọn vào lòng bàn tay**.
5. Trước khi kiểm tra hành động zoom trên cửa sổ ứng dụng, chỉ quan sát nhãn `Gesture:` trên HUD và kiểm tra lại trong `live_diag_zoom.jsonl` các trường `svm.top_3` và `svm.tracked_probabilities` (`ZOOM_IN`, `MOUSE_LEFT`, `MOUSE_RIGHT`).
