# PHASE 16 — LIVE PROBABILITY, COOLDOWN & LATENCY ANALYSIS (`Danh-model/` ONLY)

**Nguồn dữ liệu LIVE thực tế trong `Danh-model/reports/`:**
1. [live_diag_phase17.jsonl](file:///d:/MayHoc/machine-learning/Danh-model/reports/live_diag_phase17.jsonl) — **`6,712` frames** (`2026-11-27T08:19:00Z → 08:23:47Z`, phiên sau Phase 17 nơi xảy ra hai ảnh `ZOOM_OUT → SCROLL_RIGHT 0.87 / SCROLL_LEFT 0.94`).
2. [live_diag_zoom.jsonl](file:///d:/MayHoc/machine-learning/Danh-model/reports/live_diag_zoom.jsonl) — **`17,619` frames** (`ZOOM_IN → MOUSE_LEFT / MOUSE_RIGHT`).
3. [live_diag.jsonl](file:///d:/MayHoc/machine-learning/Danh-model/reports/live_diag.jsonl) — **`4,304` frames** (phiên đầu khi chạm `FAIL-SAFE`).

---

## 1. Phân tích phiên `live_diag_phase17.jsonl` (`N = 6,712` frames)

- **Phân bố status:** `OK = 2,662` (`39.66%`), `NO_HAND = 3,975` (`59.22%`), `LOW_CONFIDENCE = 75` (`1.12%`).
- **Tỷ lệ thực thi vs Cooldown cho `ZOOM_OUT`, `SCROLL_LEFT`, `SCROLL_RIGHT`:**
  - `ZOOM_OUT`: `458` raw → `451` (`>=0.70`) → `390` stable → `17` `ZOOM_OUT` executed, `304` `ZOOM_OUT_LATCHED`, `32` `ZOOM_OUT_COOLDOWN`, `37` `PAUSED`.
  - `SCROLL_RIGHT`: `412` raw → `409` (`>=0.70`) → `381` stable → **`80` `SCROLL_RIGHT` executed**, **`301` `SCROLL_COOLDOWN` (`executed=False`)**.
  - `SCROLL_LEFT`: `404` raw → `360` (`>=0.70`) → `329` stable → **`71` `SCROLL_LEFT` executed**, **`258` `SCROLL_COOLDOWN` (`executed=False`)**.

### Tách bạch Issue B (`SCROLL_COOLDOWN`)

- Trong [gesture_manager.py](file:///d:/MayHoc/machine-learning/Danh-model/gesture_manager.py#L501-L518), mọi nhãn `SCROLL_*` đều có `scroll_cooldown_s = 0.15s`.
- Ngay khi SVM dự đoán sai `ZOOM_OUT → SCROLL_RIGHT / SCROLL_LEFT` liên tiếp 3 frame (`f=2052`, `f=2200`, `f=2204`, `f=2209`), hệ thống **đã thực sự bắn lệnh cuộn ngang (`SCROLL_RIGHT` / `SCROLL_LEFT`, `2` ticks)**, rồi kìm các frame tiếp theo trong `0.15s` bằng trạng thái **`SCROLL_COOLDOWN`** (`f=2053..2057`, `f=2202..2208`).
- **Kết luận:** `SCROLL_COOLDOWN` không phải nguyên nhân gây sai nhãn; nó chỉ chứng tỏ lệnh scroll ngang sai mục tiêu thực sự đã kích hoạt lặp lại mỗi `0.15s`.

---

## 2. Dấu vết từng frame `ZOOM_OUT → SCROLL_RIGHT (0.873)` và `SCROLL_LEFT (0.934)`

Ghi nhận **`20` lần chuyển tiếp trực tiếp** `ZOOM_OUT ↔ SCROLL_LEFT/RIGHT` trong [live_diag_phase17.jsonl](file:///d:/MayHoc/machine-learning/Danh-model/reports/live_diag_phase17.jsonl):

### 2.1. Cửa sổ Ảnh 1 — `ZOOM_OUT → SCROLL_RIGHT` (`frames 2044..2060`)

| Frame | FPS HUD | `frame_interval_ms` | `inference_ms` | `raw_label` (conf) | Top-2 | Top-3 | `kernel_sim` | Action |
|---:|---:|---:|---:|---|---|---|---:|---|
| `2047` | `15.6` | `64.1` | `10.79` | **`ZOOM_OUT`** (`0.8114`) | `SCROLL_RIGHT` (`0.1719`) | `MOUSE_RIGHT` (`0.0163`) | — | `ZOOM_OUT_LATCHED` |
| `2049` | `61.6` | `16.2` | `11.11` | **`ZOOM_OUT`** (`0.8111`) | `SCROLL_RIGHT` (`0.1722`) | `MOUSE_RIGHT` (`0.0163`) | — | `ZOOM_OUT_LATCHED` |
| `2050` | `14.4` | `69.2` | `11.59` | **`SCROLL_RIGHT`** (`0.8732`) | **`ZOOM_OUT`** (`0.1090`) | `MOUSE_RIGHT` (`0.0173`) | — | `IDLE` |
| `2052` | `62.5` | `16.0` | `11.16` | **`SCROLL_RIGHT`** (`0.8731`) | **`ZOOM_OUT`** (`0.1091`) | `MOUSE_RIGHT` (`0.0173`) | — | **`SCROLL_RIGHT`** *(chạy thật!)* |
| `2054` | **`48.9`** | **`20.5`** | **`12.18`** | **`SCROLL_RIGHT`** (`0.8734`) | **`ZOOM_OUT`** (`0.1087`) | `MOUSE_RIGHT` (`0.0174`) | **`0.7730`** | **`SCROLL_COOLDOWN`** |
| `2057` | **`19.5`** | **`51.3`** | **`11.93`** | **`SCROLL_RIGHT`** (`0.8734`) | **`ZOOM_OUT`** (`0.1088`) | `MOUSE_RIGHT` (`0.0174`) | **`0.7657`** | **`SCROLL_COOLDOWN`** |

- Lặp lại tương tự ở `frames 3065..3165`: **`ZOOM_OUT (0.8105) + SCROLL_RIGHT (0.1728)`** ↔ **`SCROLL_RIGHT (0.8729) + ZOOM_OUT (0.1094)`**.

### 2.2. Cửa sổ Ảnh 2 — `SCROLL_LEFT ~0.93–0.94` (`frames 2198..2210`)

- `f=2202..2210`: `SCROLL_LEFT` **`0.9331..0.9343`**, Top-2 `MOUSE_LEFT` (`0.0507..0.0519`), Top-3 `MOUSE_DOWN` (`0.0124..0.0146`), `kernel_sim = 0.7507..0.8063`, `action = SCROLL_COOLDOWN` xen kẽ `SCROLL_LEFT` (`f=2204`, `f=2209`).
- Khi vừa rút bớt ngón / xoay sang trái (`f=2191..2199`), `raw_label` dao động giữa `SCROLL_LEFT (0.63)` → `CLICK (0.97)` → `SCROLL_LEFT (0.998 → 0.915 → 0.934)` trước khi giữ ổn định trên `0.93`.

### 2.3. Vì sao P2 (`ood_min_kernel_similarity = 0.30`) không chặn các frame này và vì sao confidence đạt `0.87–0.94`?

- `kernel_similarity` thực đo ở các frame `SCROLL_RIGHT 0.873` và `SCROLL_LEFT 0.934` đều là **`0.751 – 0.806`** (`>> 0.30`)!
- Nghĩa là khi bàn tay xòe nghiêng cổ tay sang phải/trái `±45°..±75°` (hoặc khép nhẹ 2 ngón ngoài theo góc camera), tọa độ chuẩn hóa thực sự rơi **sát vùng cụm mẫu `SCROLL_RIGHT` / `SCROLL_LEFT`** nên `RBF` cho similarity cao (`~0.77`) và Platt sigmoid trả xác suất `0.87–0.94`.

---

## 3. Phân tích FPS dao động (`47.4 FPS, 15.8 ms` vs `24.7 FPS, 14.1 ms`)

Trong [live_diag_phase17.jsonl](file:///d:/MayHoc/machine-learning/Danh-model/reports/live_diag_phase17.jsonl), `inference_latency_ms` cực kỳ ổn định khi có tay:
- `ZOOM_OUT`: `inference_latency_ms p10/p50/p90 = 10.9 / 11.6 / 23.4 ms`, nhưng `fps` dao động `16.3 – 51.7`.
- `SCROLL_LEFT`: `inference_latency_ms p10/p50/p90 = 10.9 / 11.4 / 12.7 ms`, nhưng `fps` dao động **`19.5 – 53.2`**.
- `SCROLL_RIGHT`: `inference_latency_ms p10/p50/p90 = 10.9 / 11.4 / 12.4 ms`, nhưng `fps` dao động **`19.0 – 55.0`**.

**Nguyên nhân trực tiếp từ code ([virtual_mouse.py](file:///d:/MayHoc/machine-learning/Danh-model/virtual_mouse.py#L459-L462)):**
1. HUD hiển thị `fps = 1.0 / (now - prev_time)` **không qua bộ lọc trung bình (EMA)**.
2. Vì tổng xử lý CPU mỗi frame (`MediaPipe + SVM + HUD + telemetry ≈ 14–16 ms`) **nhanh hơn chu kỳ phần cứng của webcam 30 Hz (`33.3 ms`)**:
   - Frame lấy được ảnh sẵn trong buffer (`cap.read()` trả nhanh `~4–8 ms`) → tổng chu kỳ **`~16–21 ms` → `47.4–62.8 FPS`** (nhưng `inference_ms` vẫn `~12–16 ms`).
   - Frame kế tiếp `cap.read()` phải **chờ khung hình webcam phần cứng tiếp theo** (`~26–39 ms` wait) → tổng chu kỳ **`~40–52 ms` → `19.4–24.7 FPS`** (dù `inference_ms` chỉ `~12–14 ms`).
3. Kết luận Section 5: Biến thiên FPS **không phải** do SVM latency chậm lại; nó là nhịp giao thoa giữa thời gian chờ `cap.read()` của webcam USB 30 Hz và việc dùng FPS tức thời từng frame.
