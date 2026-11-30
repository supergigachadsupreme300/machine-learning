# PHASE 16 — FEATURE PIPELINE, TIMINGS & ORIENTATION ANALYSIS (`Danh-model/` ONLY)

**Phạm vi:** [normalization.py](file:///d:/MayHoc/machine-learning/Danh-model/normalization.py), [extract_features.py](file:///d:/MayHoc/machine-learning/Danh-model/extract_features.py), [collect_dataset.py](file:///d:/MayHoc/machine-learning/Danh-model/collect_dataset.py), [predict.py](file:///d:/MayHoc/machine-learning/Danh-model/predict.py), [diagnostic_telemetry.py](file:///d:/MayHoc/machine-learning/Danh-model/diagnostic_telemetry.py), [virtual_mouse.py](file:///d:/MayHoc/machine-learning/Danh-model/virtual_mouse.py).

---

## 1. Xác minh đồng nhất 63D Feature Pipeline (Training vs LIVE)

| Bước xử lý | Training / Extraction | LIVE Inference (`virtual_mouse.py`) | Kết luận |
|---|---|---|---|
| **Camera mirroring** | `collect_dataset.py:229`: `cv2.flip(frame, 1)` 1 lần; `extract_features.py:175` không lật thêm | `virtual_mouse.py:459`: `cv2.flip(frame, 1)` 1 lần | **NHẤT QUÁN** |
| **MediaPipe Task** | `hand_landmarker.task`, RGB, `num_hands=1` (`IMAGE`) | `hand_landmarker.task`, RGB, `num_hands=1` (`VIDEO`) | **KHỚP CẤU HÌNH** *(Lưu ý: chế độ `VIDEO` dùng tracking giữa các frame khi chuyển động nhanh)* |
| **Landmark order & validity** | `0..20`, `landmarks_to_array()` kiểm tra 21×3 hữu hạn | `0..20`, dùng chính `normalize_landmarks()` | **KHỚP 100%** |
| **Normalization (63D)** | Trừ `Wrist 0`, chia `\|\|lm9 - lm0\|\|` → `float32(63,)` | Dùng chính `normalize_landmarks()` | **KHỚP 100%** |
| **Class mapping** | `0..10` từ `classes.json` | `self.classes[int(cid)]` qua `pipeline.classes_` | **KHỚP 100%** |

---

## 2. Nguyên nhân hình học: Vì sao `ZOOM_IN` và `ZOOM_OUT` đều nhạy cảm góc nghiêng?

- **Hệ trục cố định theo khung hình:** `normalize_landmarks()` chỉ tịnh tiến về `Wrist 0` và chia scale `0→9`, **không xoay trục theo hướng bàn tay**.
- **Giai đoạn trước Phase 17 (`ZOOM_IN`):** Tập train chỉ phủ góc nghiêng `-21.3°..+21.7°` → nghiêng `-60°` chuyển sang `MOUSE_LEFT`, `+60°` chuyển sang `MOUSE_RIGHT`. Sau Phase 17 (`train.py` augment `-50°..+50°`), `ZOOM_IN` chịu được `±60°` (`97–100%`).
- **Hiện tại đối với `ZOOM_OUT`:** Tập train `ZOOM_OUT` chỉ phủ **`-15.5°..+21.0°`** và **chưa** có augmentation góc nghiêng như `ZOOM_IN`. Khi bàn tay xòe nghiêng sang trái/phải (`-60°..+75°`) hoặc góc nhìn nghiêng làm ngón áp út/út hơi khuất/gập nhẹ, 5 vector ngón duỗi chuyển từ trục `-y` sang `-x`/`+x` gần với cụm `SCROLL_LEFT` / `SCROLL_RIGHT`.

---

## 3. Đo lường tách riêng từng công đoạn FPS & Latency (Section 4 & 5)

### 3.1. Micro-benchmark các công đoạn CPU trên máy kiểm thử (`640×480`, `50` lần chạy, không mở webcam thật)

| Công đoạn | Code nguồn | P50 (ms) | P95 (ms) | Ghi chú |
|---|---|---:|---:|---|
| **MediaPipe (`640×480`, `NO_HAND`)** | `predict.py:497-505` | **`10.912`** | **`11.852`** | Chiếm **>75% tổng thời gian CPU** *(trên ảnh có tay trong LIVE `p50=11.4–12.5 ms`, `p90=30.3 ms`)* |
| **Feature Extraction (`normalize_landmarks`)** | `normalization.py:97-121` | **`0.145`** | **`0.165`** | Cực nhẹ, không đáng kể |
| **SVM `predict_proba` + RBF OOD** | `predict.py:468-520` | **`2.343`** | **`3.251`** | Ổn định; chỉ ~2–3 ms mỗi frame |
| **HUD Rendering (`draw_virtual_mouse_hud`)** | `virtual_mouse.py:505` | **`0.523`** | **`0.629`** | Chưa tính thời gian đợi `cv2.waitKey(1)` |
| **Telemetry JSONL write & flush** | `diagnostic_telemetry.py:249` | **`0.135`** | **`0.260`** | Chi phí ghi log rất nhỏ (`< 0.3 ms`) |

### 3.2. Giải thích chênh lệch thực tế trong `live_diag_phase17.jsonl` (`47.4 FPS, 15.8 ms` vs `24.7 FPS, 14.1 ms`)

- Tổng xử lý CPU (`MediaPipe + Normalization + SVM + HUD + Telemetry`) chỉ dao động **`13.5 – 16.0 ms`**.
- Biến động mạnh của `frame_interval_ms` (`15.9 ms` → `62.8 FPS` xen kẽ `51.5 ms` → `19.4 FPS`) đến trực tiếp từ **thời gian chờ `cap.read()` đồng bộ khung hình webcam 30 Hz (`33.3 ms`)** kết hợp với công thức hiển thị `fps = 1.0 / (now - prev_time)` **không làm mượt**:
  - Khi frame vừa kịp lấy từ buffer mà không phải đợi VSYNC: `camera_acquisition_ms` thấp → tổng `~21 ms` (`~47.4 FPS`).
  - Khi vòng lặp quay lại sớm (vì xử lý xong ở `~15 ms`) nên `cap.read()` phải chờ hết nửa chu kỳ `33.3 ms` còn lại: `camera_acquisition_ms ~25–35 ms` → tổng `~40–51 ms` (`~19.5–24.7 FPS`).

### 3.3. Nâng cấp Telemetry Opt-in cho Section 4 & 5 (không đổi hành vi production)

- [predict.py](file:///d:/MayHoc/machine-learning/Danh-model/predict.py) & [diagnostic_telemetry.py](file:///d:/MayHoc/machine-learning/Danh-model/diagnostic_telemetry.py) & [virtual_mouse.py](file:///d:/MayHoc/machine-learning/Danh-model/virtual_mouse.py):
  - `tracked_probabilities` nay ghi đủ **6 lớp**: `ZOOM_IN`, `ZOOM_OUT`, `MOUSE_LEFT`, `MOUSE_RIGHT`, `SCROLL_LEFT`, `SCROLL_RIGHT`.
  - Ghi tách riêng `timings_ms`: `camera_acquisition_ms`, `mediapipe_ms`, `feature_extraction_ms`, `svm_ms`, `prev_rendering_ms`, `prev_telemetry_ms`, `total_frame_ms`.
