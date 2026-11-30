# PHASE 7 — VIRTUAL MOUSE INTEGRATION REPORT

- **Ngày giờ thực hiện:** 2026-11-26 14:47 (+07:00)
- **Module:** `Danh-model/gesture_manager.py` & `Danh-model/virtual_mouse.py`
- **Chế độ mặc định:** **DRY-RUN (SAFE)** — chỉ thực thi điều khiển chuột OS thực khi người dùng truyền tường minh cờ `--live`

---

## A. Executive Summary

Đã hoàn thành tích hợp tầng điều khiển chuột ảo (**Virtual Mouse**) độc lập trong `Danh-model/` không phụ thuộc thư viện ngoài (`Win32 SendInput` qua `ctypes.windll.user32`), vượt qua **103/103 tests** và chạy kiểm thử webcam dry-run thành công (`15/15` frames).

Các năng lực mục tiêu đã triển khai đầy đủ:
- **Move cursor:** Điều khiển bằng tọa độ ngón trỏ (**Landmark 8**) qua vùng **Calibration ROI** `[0.15..0.85]` + **EMA smoothing** (`alpha=0.35`) + **Deadzone** (`3.0 px`), hoặc chế độ `--pointer-mode directional`.
- **Left click (`CLICK`):** Kích hoạt một lần theo cạnh (edge-triggered), **anti-repeat latch** yêu cầu nhả tay tối thiểu `2` frame và **cooldown** `0,70s`.
- **Mouse down / drag (`MOUSE_DOWN`):** Nhấn giữ chuột trái + kéo mượt theo Landmark 8; tự động nhả `mouse_up()` ngay lập tức khi cử chỉ đổi, mất tay (`NO_HAND`), độ tin cậy thấp (`LOW_CONFIDENCE`), tạm dừng (`p`) hoặc kích hoạt Fail-Safe.
- **Scroll 4 hướng (`SCROLL_UP/DOWN/LEFT/RIGHT`):** Điều tiết tần suất bằng `scroll_cooldown_s = 0,15s` (`2` ticks/lần).
- **Zoom (`ZOOM_IN/OUT`):** Phóng to/thu nhỏ (`Ctrl + Wheel`) với anti-repeat latch và cooldown `0,60s`.

---

## B. Scope

Phạm vi Phase 7 bao gồm:
1. Xây dựng `gesture_manager.py`: `CommandConfig`, `CursorSmoother`, `DryRunMouseBackend`, `GestureCommandManager`.
2. Xây dựng `virtual_mouse.py`: `Win32MouseBackend` (`ctypes.windll.user32`), `check_corner_failsafe()`, `draw_virtual_mouse_hud()`, `run_virtual_mouse()`, và CLI an toàn (`--live` opt-in).
3. Cập nhật `README.md` và viết bộ kiểm thử `tests/test_phase7_virtual_mouse.py`.

---

## C. Evidence

- [gesture_manager.py](file:///d:/MayHoc/machine-learning/Danh-model/gesture_manager.py)
- [virtual_mouse.py](file:///d:/MayHoc/machine-learning/Danh-model/virtual_mouse.py)
- [test_phase7_virtual_mouse.py](file:///d:/MayHoc/machine-learning/Danh-model/tests/test_phase7_virtual_mouse.py) (6 test functions toàn diện cho ROI, EMA, deadzone, click debounce/latch/cooldown, drag auto-release, scroll/zoom rate-limit, fail-safe, CLI validation)
- [README.md](file:///d:/MayHoc/machine-learning/Danh-model/README.md)

---

## D. Findings

1. **Tách biệt rõ ràng phân loại SVM và di chuyển con trỏ:** SVM chịu trách nhiệm phân loại 11 cử chỉ tĩnh; tọa độ ngón trỏ Landmark 8 điều khiển trực tiếp vị trí con trỏ qua vùng ROI và bộ lọc EMA/deadzone, tránh chuyển động giật cục theo bước rời rạc.
2. **Không cần cài thêm gói toàn cục:** `Win32MouseBackend` dùng `ctypes.windll.user32` (`SendInput`, `SetCursorPos`, `GetSystemMetrics`, `GetCursorPos`) sẵn có trên Windows nên không cần cài `pyautogui` và giữ `Danh-model/requirements.txt` nguyên vẹn.
3. **An toàn chống kẹt thao tác:** Mọi chuyển đổi sang trạng thái không ổn định (`None`), chuyển cử chỉ, bấm `p`, kích hoạt fail-safe góc trên-trái `(<=2, <=2)` hoặc thoát `q`/`ESC` đều gọi `release_drag()` bảo đảm nút chuột trái không bao giờ bị kẹt ở trạng thái nhấn giữ.

---

## E. Risk Assessment

1. **Rủi ro nhầm `MOUSE_UP` sang `ZOOM_IN`/`SCROLL_UP` hoặc `MOUSE_RIGHT` sang `SCROLL_RIGHT` khi dùng `--live`:**
   - Như đã phân tích ở Phase 5, đây là các cặp cử chỉ gần hình dạng nhất trên người dùng mới (Member D).
   - *Kiểm soát:* Bắt buộc qua `confidence_threshold` (`0.65`–`0.70`), `GestureSmoother(stable_frames=3)`, anti-repeat latch trên `ZOOM_IN/OUT`/`CLICK`, nút tạm dừng nhanh `'p'`, và Fail-Safe góc trên-trái màn hình.
2. **Phạm vi OS hỗ trợ cho chế độ `--live`:**
   - `Win32MouseBackend` hỗ trợ Windows (`win32`); chạy trên hệ điều hành khác ở chế độ `DryRunMouseBackend` vẫn hoạt động bình thường nhưng `--live` sẽ báo lỗi rõ ràng.

---

## F. Changes

- **Tạo mới:** `Danh-model/gesture_manager.py`, `Danh-model/virtual_mouse.py`, `Danh-model/tests/test_phase7_virtual_mouse.py`, `Danh-model/reports/PHASE_7_VIRTUAL_MOUSE_REPORT.md`.
- **Sửa:** `Danh-model/README.md`.
- **Ngoài `Danh-model/`:** Không thay đổi (`git diff --stat` rỗng; `Quy-model/`, `data/`, `machine_learning/`, `functions/` nguyên vẹn).

---

## G. Verification

1. `python -m py_compile` trên toàn bộ 10 file `.py` của `Danh-model/`: **Exit code 0**.
2. `python Danh-model/virtual_mouse.py --max-frames 15 --no-window --threshold 0.65` (webcam thật, chế độ dry-run): **Exit code 0**, `frames_processed=15`, `live=False`.
3. `PYTHONIOENCODING=cp1252 python -m pytest Danh-model/tests/ -q`: **103 passed, 0 failed, 0 skipped, 0 warnings** (`43.21s`).

---

## H. Next Steps: PHASE 8 — FINAL RESEARCH REPORT

1. Tổng hợp **PHASE 8 — FINAL RESEARCH REPORT** trình bày đầy đủ: Mục tiêu, Cơ sở lý thuyết, Dataset, Phương pháp chuẩn hóa & SVM, Thực nghiệm Tuning, Kết quả Validation/Test, Phân tích lỗi, Tích hợp Real-time & Virtual Mouse, Hạn chế và Hướng phát triển.
2. Sau khi bạn chạy thử `python Danh-model/virtual_mouse.py` (dry-run) và sẵn sàng điều khiển chuột thật, có thể tự kích hoạt bằng lệnh:
   `python Danh-model/virtual_mouse.py --live --threshold 0.65`

---

## I. Approval Required

Xin vui lòng xác nhận hoàn thành **PHASE 7** và phê duyệt thực hiện **PHASE 8 — FINAL RESEARCH REPORT** (báo cáo nghiên cứu tổng kết toàn dự án).
