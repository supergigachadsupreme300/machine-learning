# PHASE 15 — DIAGNOSTIC DESIGN REPORT (`Danh-model/` ONLY)

**Target Files:** `Danh-model/diagnostic_telemetry.py` *(mới)*, `Danh-model/virtual_mouse.py` *(chỉ thêm flag opt-in `--diagnostic-log`)*  
**Test File:** `Danh-model/tests/test_phase15_diagnostic_telemetry.py`  
**Default Impact:** **ZERO** (tắt hoàn toàn mặc định; không tạo file, không format JSON, không đổi logic dự đoán hay chuột)

---

## 1. Vì sao cần bổ sung Instrumentation tối thiểu?

Trong baseline trước Phase 15, `virtual_mouse.py` chỉ vẽ HUD tức thời theo frame và in thông báo ngắn ra console — không lưu lại `frame_id`, khoảng thời gian giữa frame, trạng thái trước/sau `GestureSmoother`, nguyên nhân reset, hay trạng thái `cooldown`/`latch`/`SendInput error`. Để điều tra thực tế 7 tầng `H1–H7` trong phiên người dùng tự chạy LIVE 140 lần thử, cần chế độ ghi log cấu trúc **JSONL opt-in**.

---

## 2. Thiết kế Telemetry (`DiagnosticTelemetryLogger`)

Kích hoạt duy nhất khi người dùng truyền `--diagnostic-log <duong_dan.jsonl>` vào `virtual_mouse.py`. Mỗi frame ghi 1 dòng JSON (UTF-8) gồm 7 nhóm trường tương ứng 7 tầng:

| Tầng | Các trường ghi nhận trong JSONL |
|---|---|
| **Meta** | `timestamp_utc`, `t_rel_ms`, `frame_id` |
| **Camera (7.1)** | `camera.read_success`, `width`, `height`, `frame_interval_ms`, `fps`, `dropped_frame_count` |
| **MediaPipe (7.2)** | `mediapipe.hand_detected`, `landmark_count`, `landmark_valid`, `no_hand_frame_count`, `detection_rate` |
| **SVM (7.3)** | `svm.raw_label`, `predicted_label`, `confidence`, `status`, `inference_latency_ms`, `low_confidence_count` |
| **Threshold (7.4)** | `threshold_filter.configured_threshold`, `accepted`, `rejection_reason` |
| **Smoother (7.5)** | `smoother.incoming_label`, `previous_label`, `previous_run_count`, `current_label`, `current_run_count`, `required_stable_frames`, `emitted_stable_label`, `reset_reason`, `frames_until_stable`, `time_until_stable_ms` |
| **Command Manager (7.6)** | `command_manager.stable_label`, `index_tip`, `pointer_mode`, `mouse_down_mode`, `action_name`, `action_executed`, `action_reason`, `drag_state`, `cooldown_blocked`, `latched_blocked`, `pause_state`, `pause_reason`, `failsafe_state` |
| **Windows Backend (7.7)** | `backend.backend_type`, `live_enabled`, `dpi_mode`, `send_failure_count`, `last_send_error`, `requested_action`, `requested_coordinates`, `actual_cursor_position` *(read-only query)* |

---

## 3. Đánh giá Ảnh hưởng Runtime & Bảo vệ An toàn

- **Không đổi hành vi production:** Telemetry chỉ đọc giá trị `res`, `prev_run_label`, `smoother`, `outcome`, `manager`, `backend` sau khi bước xử lý frame đã quyết định xong.
- **Độ trễ đo được (200 frame liên tiếp trên SSD cục bộ):** **`0.034 ms/frame`** (~`0.25%` so với độ trễ MediaPipe+SVM `13.50 ms/frame`). Khi không bật `--diagnostic-log`, chi phí bằng `0 ms`.
- **An toàn lỗi I/O:** Nếu `write()` hoặc `flush()` gặp `OSError` (đầy ổ đĩa/quyền ghi), logger tự đóng an toàn (`_closed = True`) và trả `None` — **không** ném ngoại lệ làm sập vòng lặp điều khiển.

---

## 4. Regression Tests Bổ Sung (`test_phase15_diagnostic_telemetry.py`)

1. `test_phase15_default_mode_creates_no_telemetry_files` — Chứng minh chế độ mặc định không tạo bất kỳ file log nào trong thư mục làm việc.
2. `test_phase15_diagnostic_telemetry_preserves_predictions_and_captures_failures` — Mô phỏng chuỗi `OK -> NO_HAND -> LOW_CONFIDENCE -> OK -> OK` và `read_success=False` + `FailingLiveBackend` (`send_failure_count=1`, `last_send_error=5`): chứng minh kết quả `frames_processed=5, executed_actions=1` giữ nguyên, log ghi chính xác reset `NO_HAND`, lọc `LOW_CONFIDENCE` (`raw_label="MOUSE_DOWN"`), `frames_until_stable=2`, backend error và frame drop.
3. `test_phase15_telemetry_write_failure_does_not_crash_loop` — Mô phỏng `OSError` khi ghi đĩa: không crash vòng lặp.
