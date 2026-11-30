# PHASE 6 — REAL-TIME RECOGNITION REPORT

- **Ngày giờ thực hiện:** 2026-11-26 14:43 (+07:00)
- **Module:** `Danh-model/camera_test.py` & `Danh-model/predict.py`
- **Chế độ vận hành:** **DISPLAY-ONLY** (tuyệt đối chưa kích hoạt chuột ảo / bàn phím hệ thống)

---

## A. Executive Summary

Đã hoàn thiện và kiểm chứng pipeline nhận diện cử chỉ thời gian thực qua webcam (`camera_test.py`) ở chế độ **chỉ hiển thị (display-only)**:
- Tích hợp đầy đủ chuỗi xử lý: **Webcam (`640×480`) → MediaPipe HandLandmarker (`RunningMode.VIDEO`) → Chuẩn hóa 63D → Calibrated SVM RBF (`predict_proba`) → Ngưỡng tin cậy & `GestureSmoother` → HUD Overlay**.
- Kiểm chứng trực tiếp trên phần cứng webcam (`--camera 0 --max-frames 30 --no-window`): đạt `mean = 28,68 ms/frame`, `p50 = 27,71 ms` (`34,9 FPS` ước tính khi chạy palm detector liên tục).
- Kiểm chứng chuỗi `VIDEO` mode có bàn tay trên 50 ảnh kiểm thử thực tế (Member D): đạt `mean = 13,50 ms/frame`, `p50 = 12,53 ms` (**`74,1 FPS` ước tính** nhờ tracking ROI của MediaPipe) và **`37/37` (100%)** dự đoán ổn định chính xác.

---

## B. Scope

Phạm vi Phase 6 bao gồm:
1. Tách `process_frame()`, `render_hud_overlay()`, và `run_camera_loop()` trong `Danh-model/camera_test.py` để hỗ trợ cả giao diện trực quan lẫn kiểm thử tự động/headless (`--max-frames`, `--no-window`).
2. Bổ sung hiển thị trạng thái trực quan trên HUD (`Gesture`, `Raw`, `Conf`, `Stable: run_count/N`, `FPS`, `Latency ms`, banner `MODE: DISPLAY ONLY (Mouse disabled)`), hỗ trợ thoát bằng phím `q` hoặc `ESC`.
3. Kiểm chứng hoạt động webcam thật, kiểm chứng `RunningMode.VIDEO` với chuỗi ảnh thực tế và chạy toàn bộ bộ regression test `Danh-model/tests/`.

---

## C. Evidence

### 1. Telemetry thực tế trên Webcam phần cứng (`--camera 0 --max-frames 30 --no-window --threshold 0.65`)
- **Độ phân giải camera:** `640×480`
- **Số frame xử lý:** `30 / 30` (không lỗi đọc, không traceback)
- **Trạng thái phát hiện:** `NO_HAND = 30` (môi trường kiểm thử không có tay người trước camera)
- **Độ trễ đầu-cuối (MediaPipe palm detector + overhead):** `mean = 28,68 ms`, `p50 = 27,71 ms`, `p95 = 34,96 ms` → **34,9 FPS**.

### 2. Benchmark `RunningMode.VIDEO` có bàn tay trên chuỗi ảnh Member D (`50` ảnh, 5 lớp × 10 ảnh, `threshold=0.65`, `smooth=3`)
- **Độ trễ đầu-cuối có bàn tay (Landmark Tracking + Normalization + Calibrated SVM + HUD):**
  - `mean = 13,50 ms`
  - `p50 = 12,53 ms`
  - `p95 = 19,27 ms`
  - **Tốc độ tối đa ước tính:** **74,1 FPS**
- **Độ chính xác:** Raw frame `47/50` (`94,0%`); sau bộ ổn định `GestureSmoother(stable_frames=3)` phát `37/37` (**100,0% chính xác** trên các frame đã ổn định).

### 3. Mã nguồn & Kiểm thử
- Code chính: [camera_test.py](file:///d:/MayHoc/machine-learning/Danh-model/camera_test.py), [predict.py](file:///d:/MayHoc/machine-learning/Danh-model/predict.py)
- Test mới: [test_phase6_realtime.py](file:///d:/MayHoc/machine-learning/Danh-model/tests/test_phase6_realtime.py)

---

## D. Findings

1. **Hiệu ứng ROI Tracking trong `RunningMode.VIDEO`:** Khi không có bàn tay, MediaPipe phải chạy palm detector toàn khung hình (~28 ms/frame); ngay khi bắt được bàn tay, cơ chế tracking ROI theo frame giảm độ trễ xuống ~12,5 ms/frame (~74 FPS), dư sức chạy mượt ở 30 FPS trên CPU.
2. **Tác dụng lọc nhiễu của `GestureSmoother`:** Với `stable_frames=3`, 3 mẫu nhiễu đơn lẻ trong 50 ảnh test không tích lũy đủ chuỗi liên tiếp nên không bị phát thành nhãn ổn định (`37/37` phát ổn định đều đúng nhãn).
3. **Ngưỡng tin cậy thực tế trên `CalibratedClassifierCV`:** Với `mean_max_proba ~0,83`, chạy `camera_test.py` ở `--threshold 0.65` hoặc `0.70` đều giữ độ chính xác cao; `--threshold 0.65` giúp giảm tỷ lệ bị từ chối `LOW_CONFIDENCE` từ ~5,8% xuống ~0,6% trên Validation.

---

## E. Risk Assessment

1. **Chưa có người thật thao tác liên tục 11 cử chỉ trực tiếp trước webcam trong phòng lab:**
   - Phần cứng webcam đã kiểm chứng khởi tạo, độ phân giải `640×480` và đọc 30 frame thực tế; luồng có bàn tay `VIDEO` mode được kiểm chứng bằng chuỗi ảnh thực tế của Member D. Người dùng cần tự chạy `python Danh-model/camera_test.py` thử thực hiện cả 11 tư thế tay trong điều kiện ánh sáng thực tế trước khi kích hoạt chuột ảo.
2. **Rủi ro kích hoạt lệnh ngoài ý muốn khi chuyển sang Phase 7:**
   - Trong Phase 6 tuyệt đối chưa gọi bất kỳ API điều khiển chuột/phím nào. Ở Phase 7 bắt buộc phải có `GestureCommandManager` (cooldown, debounce, deadzone, fail-safe, chế độ dry-run mặc định).

---

## F. Changes

- **Sửa:** `Danh-model/camera_test.py` (tách `render_hud_overlay()`, `process_frame()`, `run_camera_loop()`, thêm `--max-frames`, `--no-window`, phím `ESC`, HUD bán trong suốt).
- **Tạo mới:** `Danh-model/tests/test_phase6_realtime.py` (2 tests), `Danh-model/reports/PHASE_6_REALTIME_RECOGNITION_REPORT.md`.
- **Không thay đổi:** `Quy-model/`, `data/`, `machine_learning/`, `functions/`, và toàn bộ `Danh-model/models/*`.

---

## G. Verification

1. `python -m py_compile Danh-model/camera_test.py`: **Passed**.
2. `python Danh-model/camera_test.py --camera 0 --max-frames 30 --no-window --threshold 0.65`: **Exit 0**, 30 frames `640×480`, `28.68 ms` mean.
3. Benchmark `RunningMode.VIDEO` trên 50 ảnh thật Member D: **13.50 ms** mean (`74.1 FPS`), `37/37` stabilized emissions chính xác.
4. Full `pytest` suite (`Danh-model/tests/`): chạy ngay sau chỉnh sửa cuối cùng (97 tests).

---

## H. Next Steps: PHASE 7 — VIRTUAL MOUSE INTEGRATION

Bước tiếp theo sau khi người dùng thử nghiệm thực tế `python Danh-model/camera_test.py` và phê duyệt:
1. Thiết kế & xây dựng `gesture_manager.py` (Debounce, Cooldown, Drag toggle/hold state, Deadzone, Chống kích hoạt lặp cho `CLICK` / `ZOOM_IN` / `ZOOM_OUT` / `SCROLL_*`).
2. Xây dựng `virtual_mouse.py` (ánh xạ tọa độ đầu ngón trỏ Landmark 8 + vùng calibration + EMA/One-Euro cursor smoothing + fail-safe dừng khẩn cấp, mặc định chạy `--dry-run` cho đến khi người dùng bật điều khiển thật).

---

## I. Approval Required

Xin vui lòng xác nhận kết quả **PHASE 6** (bạn có thể chạy thử trực tiếp `python Danh-model/camera_test.py` để quan sát HUD webcam) và phê duyệt nếu muốn chuyển sang **PHASE 7 — VIRTUAL MOUSE INTEGRATION**.
