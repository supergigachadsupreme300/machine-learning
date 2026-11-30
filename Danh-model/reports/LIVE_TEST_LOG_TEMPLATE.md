# LIVE TEST LOG TEMPLATE — `Danh-model`

Điền thủ công sau khi chạy phiên kiểm thử live trên desktop thật.

---

## 1. Thông tin môi trường

- **Ngày thực hiện:** `____-__-__`
- **Máy / Thiết bị:** `____________________`
- **Phiên bản Windows:** `____________________`
- **Độ phân giải màn hình + Scale DPI:** `________ x ________ @ ____%`
- **Điều kiện ánh sáng & nền:** `____________________`
- **Chỉ số camera (`--camera`):** `0` / `___`
- **Lệnh đã chạy:** `python Danh-model/virtual_mouse.py --live --threshold 0.65`

---

## 2. Kết quả kiểm thử 12 cử chỉ

| STT | Cử chỉ | Nhận đúng? (`✓` / `✗`) | Nhầm thành gì (nếu có) | Ghi chú (Conf / góc tay / khoảng cách) |
|---:|---|:---:|---|---|
| 1 | `CLICK` | | | |
| 2 | `RIGHT_CLICK` | | | |
| 3 | `MOUSE_UP` | | | |
| 4 | `MOUSE_DOWN` | | | |
| 5 | `MOUSE_LEFT` | | | |
| 6 | `MOUSE_RIGHT` | | | |
| 7 | `SCROLL_UP` | | | |
| 8 | `SCROLL_DOWN` | | | |
| 9 | `SCROLL_LEFT` | | | |
| 10 | `SCROLL_RIGHT` | | | |
| 11 | `ZOOM_IN` | | | |
| 12 | `ZOOM_OUT` | | | |

---

## 3. Checklist xác minh thủ công Phase 13

| Bước | Nội dung kiểm tra | Kết quả (`PASS` / `FAIL`) | Ghi chú |
|---:|---|:---:|---|
| 1 | Chạy `python Danh-model/virtual_mouse.py` (không `--live`): HUD ghi `DRY-RUN (SAFE)`, chuột thật đứng yên | | |
| 2 | Chạy `python Danh-model/virtual_mouse.py --live --threshold 0.65`: HUD ghi `LIVE CONTROL` | | |
| 3 | Đưa ngón trỏ tới 4 mép ROI: con trỏ tới được sát mép màn hình nhưng KHÔNG tự pause | | |
| 4 | Chủ động kéo chuột thật vào góc trên-trái: tự chuyển `PAUSED (FAIL-SAFE)`; bấm `'p'` khi còn trong góc phải bị từ chối | | |
| 5 | Thử trên màn hình scale `100%` và `125%`/`150%`: con trỏ phủ hết màn hình chính | | |
| 6 | Thử click vào cửa sổ chạy bằng Admin: nếu bị chặn phải có 1 dòng cảnh báo UIPI trên stderr | | |
