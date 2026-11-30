# PHASE 15 — RECOMMENDATIONS & NEXT PHASE PLAN (`Danh-model/` ONLY)

Mọi đề xuất dưới đây dựa trên bằng chứng xác thực từ Phase 15. **Chưa tự ý thay đổi cấu hình production, model, hay hành vi điều khiển trong Phase 15.**

---

## 1. Danh Sách Vấn Đề Xác Nhận & Mức Độ Ưu Tiên

| Ưu tiên | Vấn đề | File dự kiến sửa (Phase sau) | Tác động kỳ vọng | Rủi ro & Cách kiểm soát |
|---|---|---|---|---|
| **P0** | **Ngưỡng mặc định `0.70` chặn 100% `MOUSE_DOWN` đúng trên Test D (`H4`)** | `Danh-model/config.py` | Khôi phục khả năng nhận `MOUSE_DOWN` từ `0%` → `~81%` (ở `0.65`, `0` tăng `false_acc`) hoặc tùy chỉnh theo kết quả log HITL `0.70` vs `0.65`. | Ngưỡng quá thấp làm tăng nhận nhầm giữa frame chuyển tiếp → phải dùng log HITL từ `PHASE15_LIVE_TEST_PROTOCOL.md` để chốt ngưỡng tối ưu. |
| **P1** | **`GestureSmoother` reset trắng sau 1 frame `NO_HAND`/`LOW_CONFIDENCE` (`H5`)** | `Danh-model/predict.py` | Giảm hẳn hiện tượng giật/chậm và rơi `DRAG` giữa chừng khi MediaPipe miss 1 frame đơn lẻ (thêm tham số *grace frames* `max_missed_frames=1`). | Có thể làm trễ nhẹ khi chuyển cử chỉ nếu grace quá lớn → giới hạn `1` frame và viết test regression riêng cho drag release. |
| **P1** | **`Win32MouseBackend.move_to` chưa kiểm tra lỗi `SetCursorPos` (`H7`)** | `Danh-model/virtual_mouse.py` | Cảnh báo rõ UIPI/desktop lock ngay cả khi người dùng chỉ cố di chuyển chuột (không cần chờ click/scroll). | Chỉ đọc return `BOOL` + ghi log cảnh báo 1 lần, không thay đổi tọa độ hay làm sập vòng lặp. |
| **P2** | **UX & chế độ điều khiển chuột (`H6`)** | `Danh-model/gesture_manager.py`, `virtual_mouse.py` | Giải quyết kỳ vọng "chỉ hướng nào chuột đi hướng đó" vs "`landmark` bám ngón trỏ": có thể làm rõ trong HUD (`LOCKED/DEADZONE/DRAG`), hoặc cho người dùng chọn preset mặc định (`directional` vs `landmark` + `move_down` vs `drag`). | Thay đổi mặc định có thể ảnh hưởng test Phase 7 nếu không giữ `CommandConfig` tương thích ngược → cần quyết định rõ từ người dùng. |
| **P2** | **Nhầm `MOUSE_UP` ↔ `ZOOM_IN`/`SCROLL_UP` (28%) & `MOUSE_RIGHT` → `SCROLL_RIGHT` (16%) + nhạy cảm lật gương (`H2`, `H3`)** | `Danh-model/normalization.py`, `extract_features.py`, `train.py` *(sau HITL)* | Bổ sung đặc trưng hình học (khoảng cách `Landmark 8↔12`, góc gập đốt ngón), dữ liệu góc nghiêng/hướng xuống và data augmentation lật ngang (tùy chọn cho `LEFT/RIGHT` chỉ định rõ hoặc phân biệt tay trái/phải). | Phải extract & retrain toàn bộ pipeline có kiểm chứng chéo Subject D, không làm vỡ độ chính xác các lớp đang đạt `96–100%`. |

---

## 2. Lộ Trình Đề Xuất Cho Phase Tiếp Theo (Sau Khi Có Log HITL)

1. **Bước 1 (Bạn tự chạy trên máy thật):** Thực hiện `PHASE15_LIVE_TEST_PROTOCOL.md` với `--diagnostic-log` cho `0.70` và `0.65` (tối thiểu 140 lần thử hoặc 1 phiên thử đầy đủ các gesture hay lỗi) và gửi file `.jsonl`.
2. **Bước 2 (Phân tích log LIVE):** Tính toàn bộ chỉ số `Recognition rate`, `Action success rate`, `P50/P95 latency`, số lần `MOVE_DEADZONE`, `*_LATCHED`, `NO_HAND` reset, `SendInput` failure từ `.jsonl` thật của bạn.
3. **Bước 3 (Phase 16 — Controlled Pipeline Fix, chờ phê duyệt):**
   - Áp dụng chỉnh sửa tối thiểu đã chứng minh từ log (ngưỡng `DEFAULT_CONFIDENCE_THRESHOLD`, *grace frames* cho `GestureSmoother`, kiểm tra `SetCursorPos` trong `Win32MouseBackend`, và điều chỉnh UX/HUD theo quyết định của bạn).
   - Cập nhật/bổ sung feature engineering & dữ liệu `MOUSE_UP`/`MOUSE_DOWN`/`MOUSE_RIGHT` nếu tỷ lệ nhầm LIVE xác nhận cần retrain ở Phase 17.
