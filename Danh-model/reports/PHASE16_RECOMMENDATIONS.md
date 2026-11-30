# PHASE 16 (WITH ADDENDUM) — RECOMMENDATIONS (`Danh-model/` ONLY)

**Trạng thái:** Chỉ đề xuất dựa trên bằng chứng; **không** thay đổi model, ngưỡng, smoothing, hay hành vi điều khiển khi chưa được phê duyệt.

---

## 1. Bước tiếp theo an toàn (Chưa đụng model/hành vi)

1. **Chạy protocol kiểm chứng `ZOOM_OUT` có ghi nhãn ground truth** bằng bộ telemetry 6 lớp + tách timing mới vừa bổ sung vào `diagnostic_telemetry.py`:
   ```powershell
   python machine-learning/Danh-model/virtual_mouse.py --diagnostic-log machine-learning/Danh-model/reports/live_diag_zoom_out_trials.jsonl
   ```
   - 10 lần xòe 5 ngón thẳng đứng `0°` (xác nhận giống cách bạn đã chạy cho `ZOOM_IN`), rồi 10 lần hơi nghiêng tự nhiên để thu phân phối xác suất 6 lớp và `timings_ms`.
2. **Cách giữ tư thế tạm thời để tránh `ZOOM_OUT → SCROLL_LEFT/RIGHT` trên model hiện tại:**
   - Giữ bàn tay **xòe hết cả 5 ngón và giữ cổ tay thẳng đứng (`-15°..+17°`)** đối diện camera (không xoay nghiêng cổ tay sang trái/phải và không để ngón áp út/út khuất phía sau ngón giữa).

---

## 2. Đề xuất kỹ thuật cho Phase sau (Cần bạn phê duyệt rõ ràng trước khi làm)

| Đề xuất | Phạm vi giải quyết | Đánh đổi / Rủi ro cần kiểm chứng |
|---|---|---|
| **R1 — Áp dụng wrist-tilt augmentation `±20°..±50°` cho `ZOOM_OUT`** *(tương tự đã làm cho `ZOOM_IN` ở Phase 17)* | Ngăn `ZOOM_OUT` nghiêng nhẹ bị lật sang `SCROLL_LEFT` / `SCROLL_RIGHT` | Cần kiểm tra kỹ trên Test Subject D xem có làm giảm precision/recall của **`CLICK`** hoặc **`SCROLL_LEFT`/`SCROLL_RIGHT`** không (vì thực nghiệm vừa đo thấy `ZOOM_OUT` xoay `-45°` tiến gần cụm `CLICK`: `62/108`) |
| **R2 — Phân biệt rõ 5 ngón vs 2 ngón (bổ sung feature hình học phụ hoặc thu thập thêm góc nghiêng thực tế)** | Tách triệt để `ZOOM_OUT` (4–5 ngón duỗi) khỏi `SCROLL_LEFT/RIGHT` (chỉ 2 ngón duỗi) bất kể góc nghiêng cổ tay | Thay đổi feature representation → bắt buộc re-extract + retrain toàn bộ + đánh giá chéo đầy đủ |
| **R3 — Làm mượt EMA cho hiển thị FPS trên HUD** (`fps_ema = 0.2*fps_inst + 0.8*fps_ema`) | Giúp chỉ số FPS trên HUD không nhảy giật `24.7 ↔ 47.4 FPS` do nhịp chờ USB webcam 30 Hz | Chỉ ảnh hưởng hiển thị HUD, không tác động tới logic nhận diện hay chuột |
| **R4 — Bổ sung feedback `SCROLL_COOLDOWN` vs `ZOOM_OUT` trên HUD hoặc tăng cảnh báo trạng thái** | Tránh người dùng tưởng `ZOOM_OUT` đang hoạt động khi thực chất `SCROLL_*` đang chạy ngầm trong `0.15s` cooldown | Thay đổi hiển thị HUD, cần thống nhất với người dùng |
