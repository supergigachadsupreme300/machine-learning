# PHASE 15 — BASELINE AUDIT REPORT (`Danh-model/` ONLY)

**Mode:** Read-Only Baseline Inspection  
**Scope:** `D:\MayHoc\machine-learning\Danh-model\` ONLY  
**Verified Baseline Suite (pre-telemetry):** `168 passed, 0 failed, 0 skipped, 0 xfailed` (`QA_AUDIT_DANH_MODEL_V6.md`)

---

## 1. Kiến trúc & Cấu hình Runtime Mặc định Xác minh từ Source Code

Kiểm tra trực tiếp `Danh-model/config.py`, `gesture_manager.py`, `predict.py`, `virtual_mouse.py`:

| Tham số | Giá trị thực tế trong code | Nguồn (`file:line`) |
|---|---|---|
| Confidence threshold | `0.70` | `config.py:73` (`DEFAULT_CONFIDENCE_THRESHOLD`) |
| Smoothing window | `3` frames liên tiếp | `config.py:74` (`DEFAULT_SMOOTHING_WINDOW`) |
| Pointer mode | `"landmark"` (theo Index Tip Landmark 8) | `gesture_manager.py:94` |
| Mouse down mode | `"drag"` (nhấn giữ chuột trái + kéo) | `gesture_manager.py:95` |
| ROI margins | `roi_margin_x = 0.15`, `roi_margin_y = 0.15` | `gesture_manager.py:96-97` |
| EMA alpha / Deadzone | `ema_alpha = 0.35`, `deadzone_px = 3.0` | `gesture_manager.py:98-99` |
| Failsafe inset | `failsafe_inset_px = 4` (chặn tự kẹt góc trên-trái) | `gesture_manager.py:107` |
| Directional step | `directional_step_px = 18` (chỉ khi `--pointer-mode directional`) | `gesture_manager.py:100` |
| Cooldowns | `click = 0.70s`, `zoom = 0.60s`, `scroll = 0.15s`, `move = 0.0s` | `gesture_manager.py:102-105` |
| Release frames required | `2` frame không phải gesture rời rạc để nhả latch | `gesture_manager.py:106` |
| MediaPipe thresholds | `detection = 0.5`, `presence = 0.5`, `tracking = 0.5` | `config.py:59-61` |
| Model & Task paths | `Danh-model/models/best_svm_pipeline.joblib`; `machine_learning/ui/models/hand_landmarker.task` *(external dependency)* | `config.py:15-17,30` |

---

## 2. Luồng Xử Lý Thực Tế (End-to-End Data Flow)

```text
Webcam Frame (cv2.VideoCapture -> cap.read -> cv2.flip(..., 1))
  │  [virtual_mouse.py:378,418-422] — Thoát vòng lặp nếu ret == False
  ▼
MediaPipe HandLandmarker (RunningMode.VIDEO, detect_for_video(mp_image, ts_ms))
  │  [predict.py:425-443] — Trả NO_HAND (label=None, raw_label=None) nếu không thấy tay
  ▼
Geometric Normalization (21×3 -> tịnh tiến về Wrist 0, chia scale 0→9 -> vector 63D)
  │  [normalization.py:97-121, predict.py:446]
  ▼
Calibrated RBF-SVM (Pipeline: StandardScaler -> CalibratedClassifierCV[SVC, sigmoid, cv=5])
  │  [predict.py:405-417] — Lấy probs = predict_proba(), raw_label = classes[pipeline.classes_[argmax]]
  ▼
Confidence Filter (conf < confidence_threshold [mặc định 0.70] -> LOW_CONFIDENCE, label=None)
  │  [predict.py:450-467] — LOẠI MỌI DỰ ĐOÁN < 0.70 (giữ raw_label để hiển thị HUD)
  ▼
GestureSmoother (liên tiếp stable_frames=3 cùng nhãn; label==None -> reset() về 0 ngay lập tức)
  │  [predict.py:118-137, virtual_mouse.py:428] — 1 frame miss/low-conf xóa sạch chuỗi đếm
  ▼
GestureCommandManager.handle_prediction(stable_label, index_tip=lm8)
  │  [gesture_manager.py:373-490]
  │  ├─ paused == True -> PAUSED (executed=False)
  │  ├─ stable_label is None -> release_drag(), cursor_smoother.reset(), IDLE/DRAG_END
  │  ├─ MOUSE_DOWN (drag) -> DRAG_START / DRAG_MOVE / DRAG_HOLD (không tự di chuyển xuống!)
  │  ├─ MOUSE_UP/DOWN(move)/LEFT/RIGHT (landmark) -> CursorSmoother(ROI + EMA + deadzone 3px) -> move_to()
  │  ├─ CLICK / ZOOM_IN / ZOOM_OUT -> latch chống lặp + cooldown (0.70s / 0.60s) -> 1 lần rồi LATCHED
  │  └─ SCROLL_* -> scroll_cooldown 0.15s -> 2 ticks
  ▼
MouseBackend (DryRunMouseBackend mặc định | Win32MouseBackend khi có --live)
  │  [virtual_mouse.py:119-229, 373]
  │  ├─ SetCursorPos(cx, cy) — KHÔNG kiểm tra giá trị trả về BOOL!
  │  └─ SendInput() — Kiểm tra sent != len(inputs), cảnh báo UIPI 1 lần qua stderr
  ▼
Windows OS (UIPI / Elevated Admin window / App-specific Ctrl+Wheel support)
```

---

## 3. Các Điểm Nghi Vấn Xác Định Từ Baseline Audit

1. **Mặc định an toàn `DRY-RUN` nếu không truyền `--live`:** Chương trình vẫn hiển thị `Action: MOVE / CLICK` trên HUD trong khi `DryRunMouseBackend` không chạm chuột thật (`virtual_mouse.py:373`).
2. **Ngưỡng `0.70` vs phân phối xác suất `CalibratedClassifierCV`:** Cần đo định lượng xem lớp nào (`MOUSE_DOWN`, v.v.) bị `LOW_CONFIDENCE` loại bỏ ở ngưỡng mặc định `0.70` (`predict.py:450`).
3. **`GestureSmoother.update(None)` reset cứng ngay sau 1 frame lỗi (`predict.py:120-122`):** Khiến phản hồi chậm hoặc rơi giữa chừng và ngắt `DRAG` (`release_drag()`) nếu MediaPipe miss 1 frame hoặc confidence tụt nhẹ 1 frame.
4. **Khoảng cách kỳ vọng hành vi ở `GestureCommandManager`:**
   - Trong `pointer_mode="landmark"`, 4 nhãn `MOUSE_*` **không** di chuyển theo hướng nhãn mà đi theo tọa độ `Landmark 8` (`index_tip`) qua bộ lọc EMA `0.35` + deadzone `3 px` (`MOVE_DEADZONE` nếu bước < ~`8.6 px` hoặc nằm ngoài ROI bị kẹp mép).
   - Trong `mouse_down_mode="drag"`, `MOUSE_DOWN` thực hiện giữ chuột trái để kéo, **không** di chuyển chuột xuống.
   - `CLICK`, `ZOOM_IN`, `ZOOM_OUT` dùng **anti-repeat latch**: giữ tay lâu HUD vẫn hiện đúng tên cử chỉ nhưng manager trả `*_LATCHED` (`executed=False`).
5. **Nhạy cảm đối xứng gương / tay trái vs tay phải:** `cv2.flip(frame, 1)` (`virtual_mouse.py:422`) khớp `collect_dataset` cũ, nhưng `normalization.py` không chuẩn hóa bất biến gương (handedness). Nếu tay người dùng ngược chiều dữ liệu gốc, `MOUSE_LEFT` và `MOUSE_RIGHT` sẽ đảo chiều.
6. **`Win32MouseBackend.move_to` (`virtual_mouse.py:185-190`):** Gọi `SetCursorPos` nhưng chưa kiểm tra `BOOL` return value (UIPI có thể chặn di chuyển trỏ chuột vào vùng nâng quyền mà không log cảnh báo); `zoom_in/out` gửi `1` wheel tick cùng phím `Ctrl` gần như tức thời.

---

## 4. Giới hạn chưa thể xác minh chỉ bằng Audit tĩnh

- Độ ổn định FPS thực tế và `dropped_frame_count` của webcam người dùng trong điều kiện ánh sáng phòng thực.
- Tỷ lệ `NO_HAND` và nhầm nhãn khi bàn tay di chuyển liên tục trên desktop thật.
- Tác động thực tế của UIPI, DPI multi-monitor và phản hồi ứng dụng Windows cụ thể với `SendInput` (`--live` bị cấm tự chạy bởi chính sách Phase 15).
