# PHASE 15 — HUMAN-IN-THE-LOOP LIVE TEST PROTOCOL (`Danh-model/` ONLY)

Mục đích: Hướng dẫn bạn tự chạy phiên **LIVE + Diagnostic Log** trên máy thật để thu thập đủ 140 lần thử (7 cử chỉ × 20 lần), phân biệt rạch ròi **Recognition Success** vs **Action Success**.

---

## 1. Điều kiện chuẩn bị trước khi chạy

1. Mở **PowerShell** tại `D:\MayHoc\machine-learning` (chạy quyền user bình thường trước; không cần Admin trừ khi test app Admin ở bước riêng).
2. Chọn ứng dụng mục tiêu **không chạy quyền Administrator** (ví dụ Notepad, File Explorer hoặc trình duyệt thường có nội dung có thể zoom).
3. Đặt bàn tay trước webcam ở khoảng cách **40–70 cm**, ánh sáng đều từ phía trước/trên, nền sau đơn giản ít nhiễu.
4. Kiểm tra DRY-RUN trước (chuột thật không di chuyển):
   ```powershell
   python Danh-model\virtual_mouse.py --diagnostic-log Danh-model\reports\hitl_dryrun.jsonl
   ```
   Xác nhận webcam lên hình rõ, HUD hiện `DRY-RUN (SAFE)`, bấm `'q'` để thoát.

---

## 2. Chạy phiên LIVE có ghi log chuẩn

**Thí nghiệm A (Cấu hình mặc định `threshold=0.70`):**
```powershell
python Danh-model\virtual_mouse.py --live --diagnostic-log Danh-model\reports\hitl_live_thr070.jsonl
```

**Thí nghiệm B (So sánh 1 biến `threshold=0.65`, giữ nguyên mọi tham số khác):**
```powershell
python Danh-model\virtual_mouse.py --live --threshold 0.65 --diagnostic-log Danh-model\reports\hitl_live_thr065.jsonl
```

*(Tùy chọn kiểm tra directional mode nếu cần đối chứng với pointer landmark mặc định: thêm `--pointer-mode directional --mouse-down-mode move_down` và ghi vào file log riêng `hitl_live_directional.jsonl`.)*

---

## 3. Quy trình thử 7 cử chỉ (20 lần / cử chỉ = 140 lần thử)

Với **từng cử chỉ theo thứ tự bảng dưới**, thực hiện đúng chu trình cho mỗi lần thử (`trial 1..20`):
1. **Nghỉ / Trung tính (1–2 giây):** Rút tay khỏi vùng nhận diện hoặc hạ tay để HUD về `(NO_HAND)` (reset latch & smoother).
2. **Thực hiện cử chỉ:** Đưa tay vào giữ đúng tư thế mục tiêu trong ~`1–2 giây`.
3. **Quan sát HUD (`Status`, `Raw`, `Conf`, `Gesture`, `Action`) & hành vi thật trên cửa sổ Notepad/trình duyệt.**
4. **Kết thúc:** Hạ tay về trạng thái nghỉ trước lần thử kế tiếp. Tránh click liên tiếp vào nút đóng/xóa nguy hiểm.

| Thứ tự | Cử chỉ | Số lần thử | Tư thế tay chuẩn | Hành động kỳ vọng ở chế độ mặc định (`landmark` + `drag`) |
|---:|---|---:|---|---|
| 1 | `MOUSE_UP` | 20 | 1 ngón trỏ hướng lên | Di chuyển con trỏ chuột theo đầu ngón trỏ (`MOVE`) |
| 2 | `MOUSE_DOWN` | 20 | 1 ngón trỏ hướng xuống | Kích hoạt giữ chuột trái + kéo theo đầu ngón trỏ (`DRAG_START` / `DRAG_MOVE`), **không** tự kéo con trỏ đi xuống |
| 3 | `MOUSE_LEFT` | 20 | 1 ngón trỏ hướng trái | Di chuyển con trỏ chuột theo đầu ngón trỏ (`MOVE`) |
| 4 | `MOUSE_RIGHT` | 20 | 1 ngón trỏ hướng phải | Di chuyển con trỏ chuột theo đầu ngón trỏ (`MOVE`) |
| 5 | `CLICK` | 20 | Tư thế OK | Thực hiện 1 lần click chuột trái rồi giữ latch đến khi hạ tay (`CLICK`) |
| 6 | `ZOOM_IN` | 20 | Nắm bàn tay | Thực hiện 1 lần `Ctrl + Wheel Up` trong cửa sổ hỗ trợ zoom (`ZOOM_IN`) |
| 7 | `ZOOM_OUT` | 20 | Mở 5 ngón tay | Thực hiện 1 lần `Ctrl + Wheel Down` trong cửa sổ hỗ trợ zoom (`ZOOM_OUT`) |

---

## 4. Lưu ý an toàn & Thu thập log gửi phân tích

- **Dừng khẩn cấp (Fail-Safe):** Kéo chuột thật vào **góc trên-trái màn hình** (`x <= 2, y <= 2`) để hệ thống chuyển ngay sang `PAUSED (FAIL-SAFE)`. Muốn chạy tiếp phải kéo chuột thật ra khỏi góc trước khi bấm `'p'`.
- **Thoát an toàn:** Bấm `'q'` hoặc `ESC` trên cửa sổ HUD (hệ thống tự gọi `release_drag()` bảo đảm không kẹt chuột trái).
- **Nếu click/zoom không tác dụng trên cửa sổ mục tiêu:** Quan sát terminal xem có dòng `WARNING: SendInput injected ... Windows UIPI ...` hay không (nếu có, cửa sổ đó đang chạy quyền Administrator).
- **Xuất kết quả:** Sau khi hoàn tất, gửi các tệp `.jsonl` (`hitl_live_thr070.jsonl`, `hitl_live_thr065.jsonl`) cùng ghi chú ứng dụng đang mở để tính chính xác `Recognition rate`, `Action success rate`, `P50/P95 latency`, số lần `smoothing reset` và `backend failure`.
