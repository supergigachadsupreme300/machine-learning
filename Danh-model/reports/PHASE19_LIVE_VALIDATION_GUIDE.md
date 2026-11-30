# PHASE 19 — SAFE LIVE VALIDATION GUIDE (`Danh-model/` ONLY)

Tài liệu hướng dẫn người dùng tự chạy kiểm chứng LIVE cho 6 cử chỉ trên model mới (Agent **không** tự điều khiển chuột Win32 hoặc camera).

---

## 1. Checklist Bắt Buộc Trước Mỗi Phiên LIVE

1. **Xác nhận artifact & hash trước khi chạy:**
   - Model: `Danh-model/models/best_svm_pipeline.joblib` (`582,197 bytes`, SHA-256 `6A3D6560DBDA5BF24E5254490D202E539EB9B66A30C50A16B73F8723576D4210`).
   - Class mapping: `11` lớp (`classes.json` SHA-256 `8422F1B8...`).
   - Cấu hình mặc định: `confidence_threshold = 0.70`, `smooth_frames = 3`, `ood_min_kernel_similarity = 0.30`.
2. **Xác nhận Fail-safe:** Giữ chuột ở giữa màn hình chính; biết rõ đưa chuột về góc `(0..2, 0..2)` hoặc `(SM_XVIRTUALSCREEN..+2, SM_YVIRTUALSCREEN..+2)` sẽ kích hoạt `PAUSED (FAIL-SAFE)`.

---

## 2. Quy Trình Thu Thập ≥ 20 Lần Thử Độc Lập Cho Mỗi Cử Chỉ

Chạy lần lượt **từng cử chỉ riêng biệt** ở chế độ **an toàn dry-run trước** (không phát zoom/scroll/move thật vào cửa sổ ứng dụng cho đến khi độ chính xác phân loại được xác nhận):

```powershell
# 1. ZOOM_IN (20 lần giữ tay 1.5-2s, nghỉ hạ tay 2s giữa mỗi lần)
python machine-learning/Danh-model/virtual_mouse.py --ground-truth ZOOM_IN --diagnostic-log machine-learning/Danh-model/reports/live_val_zoom_in.jsonl

# 2. ZOOM_OUT
python machine-learning/Danh-model/virtual_mouse.py --ground-truth ZOOM_OUT --diagnostic-log machine-learning/Danh-model/reports/live_val_zoom_out.jsonl

# 3. MOUSE_LEFT
python machine-learning/Danh-model/virtual_mouse.py --ground-truth MOUSE_LEFT --diagnostic-log machine-learning/Danh-model/reports/live_val_mouse_left.jsonl

# 4. MOUSE_RIGHT
python machine-learning/Danh-model/virtual_mouse.py --ground-truth MOUSE_RIGHT --diagnostic-log machine-learning/Danh-model/reports/live_val_mouse_right.jsonl

# 5. SCROLL_LEFT
python machine-learning/Danh-model/virtual_mouse.py --ground-truth SCROLL_LEFT --diagnostic-log machine-learning/Danh-model/reports/live_val_scroll_left.jsonl

# 6. SCROLL_RIGHT
python machine-learning/Danh-model/virtual_mouse.py --ground-truth SCROLL_RIGHT --diagnostic-log machine-learning/Danh-model/reports/live_val_scroll_right.jsonl
```

**Quy tắc thu thập:**
- Mỗi file test **1 cử chỉ duy nhất**, thực hiện **≥ 20 lần** đưa tay lên giữ `1.5–2 giây`, hạ tay ra khỏi khung hình `2 giây` (tạo ranh giới `NO_HAND` để đếm attempt sạch). Không trộn nhiều cử chỉ trong 1 lần thử.
- Không tắt fail-safe. Khi toàn bộ 6 cử chỉ đạt tỷ lệ nhận diện ổn định, mới chạy lại thêm bước `--live` trong trình duyệt/editor để xác nhận hành động OS `Ctrl+Wheel` / `Move` / `Scroll` thật.

---

## 3. Các Trường Bắt Buộc Được Tự Động Ghi Trong Mỗi Frame JSONL

Mỗi dòng JSONL (khi bật `--diagnostic-log`) ghi đủ:
- `timestamp_utc`, `frame_id`, `ground_truth` (`--ground-truth`)
- `svm`: `raw_label`, `predicted_label`, `confidence` (`top_1_probability`), `top_2_class/probability`, `top_3`, `tracked_probabilities` (đủ 6 lớp `ZOOM_IN`, `ZOOM_OUT`, `MOUSE_LEFT`, `MOUSE_RIGHT`, `SCROLL_LEFT`, `SCROLL_RIGHT`), `kernel_similarity`, `feature_extraction_latency_ms`, `inference_latency_ms`
- `mediapipe`: `landmark_valid`, `processing_latency_ms`
- `smoother`: `current_label`, `current_run_count`, `emitted_stable_label`, `reset_reason`
- `command_manager`: `action_name`, `action_executed`, `cooldown_blocked`, `pause_state`, `failsafe_state`
- `timings_ms`: `camera_acquisition_ms`, `mediapipe_ms`, `feature_extraction_ms`, `svm_ms`, `smoothing_ms`, `command_processing_ms`, `prev_rendering_ms`, `prev_telemetry_ms`, `total_frame_ms`.
