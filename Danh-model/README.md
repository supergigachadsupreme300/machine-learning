# Danh-model — Static Hand Gesture Recognition Using SVM

Module nhận diện cử chỉ bàn tay tĩnh (**12 lớp**: `CLICK`, `MOUSE_DOWN`, `MOUSE_LEFT`, `MOUSE_RIGHT`, `MOUSE_UP`, `RIGHT_CLICK`, `SCROLL_DOWN`, `SCROLL_LEFT`, `SCROLL_RIGHT`, `SCROLL_UP`, `ZOOM_IN`, `ZOOM_OUT`) sử dụng **MediaPipe Hand Landmarker** (`mediapipe.tasks`) để trích xuất đặc trưng hình học 63 chiều và **Support Vector Machine (RBF Kernel)** để phân loại.

## 1. Môi trường & Cài đặt độc lập

- **Phiên bản Python hỗ trợ:** Python `>=3.10,<3.15` (đã kiểm chứng trên **Python 3.14.8**, Windows 64-bit).
- Cài đặt dependencies riêng của module (không phụ thuộc module khác):

```bash
pip install -r Danh-model/requirements.txt
```

## 2. Cấu trúc thư mục

```text
Danh-model/
├── config.py             # Cấu hình đường dẫn, 12 nhãn lớp, tham số GridSearch & ngưỡng an toàn
├── dataset.py            # Loader, kiểm tra toàn vẹn dataset và đọc ảnh hỗ trợ Unicode
├── normalization.py      # Chuẩn hóa tịnh tiến (Wrist origin) & tỷ lệ (Scale invariance)
├── extract_features.py   # Trích xuất đặc trưng 21x3 = 63 chiều, thống kê lỗi & cache .npz
├── train.py              # Huấn luyện Pipeline(StandardScaler -> CalibratedClassifierCV[SVC]) + GridSearchCV
├── evaluate.py           # Đánh giá trên Val/Test, kiểm tra split hợp lệ, xuất Confusion Matrix
├── predict.py            # Dự đoán ảnh đơn, kiểm tra artifact/version & GestureSmoother
├── camera_test.py        # Kiểm thử webcam thời gian thực (chế độ chỉ hiển thị)
├── gesture_manager.py    # Bộ quản lý lệnh chuột: ROI calibration, EMA smoothing, debounce, cooldown
├── virtual_mouse.py      # Bộ điều khiển Virtual Mouse (mặc định dry-run an toàn; thêm --live để bật)
├── requirements.txt      # Danh sách thư viện pin version độc lập cho Danh-model
├── tests/                # Bộ kiểm thử hồi quy (pytest)
├── models/               # Nơi lưu feature caches, best_svm_pipeline.joblib, classes.json, metadata.json
└── reports/              # Nơi lưu các biểu đồ, confusion matrix và báo cáo kiểm nghiệm
```

## 3. Quy trình chạy thực nghiệm

Chạy các lệnh từ thư mục gốc repository (`D:\MayHoc\machine-learning`):

```bash
# Bước 1: Trích xuất đặc trưng MediaPipe cho Train, Val, Test
python Danh-model/extract_features.py

# Bước 2: Huấn luyện và tìm kiếm siêu tham số SVM (GridSearchCV trên Train + đánh giá Val)
python Danh-model/train.py

# Bước 3: Đánh giá chi tiết trên Validation
python Danh-model/evaluate.py --split val

# Bước 4: Đánh giá độc lập cuối cùng trên Test (Member D) sau khi đã chốt mô hình
python Danh-model/evaluate.py --split test

# Bước 5: Kiểm thử suy luận trên 1 ảnh
python Danh-model/predict.py path/to/image.jpg

# Bước 6: Kiểm thử webcam thời gian thực (Display-only)
python Danh-model/camera_test.py

# Bước 7a: Kiểm thử Virtual Mouse ở chế độ DRY-RUN an toàn (không tác động chuột thật)
python Danh-model/virtual_mouse.py

# Bước 7b: Kích hoạt điều khiển chuột thật (chỉ bật khi đã kiểm thử webcam ổn định)
# Phím 'p': Tạm dừng/Tiếp tục | 'q'/ESC: Thoát | Đưa chuột vào góc trên-trái: Fail-safe dừng khẩn cấp
python Danh-model/virtual_mouse.py --live --threshold 0.65

# Chạy toàn bộ regression tests
python -m pytest Danh-model/tests/ -v
```

## 4. Chính sách toàn vẹn & tương thích phiên bản

- **Zero Data Leakage:** `StandardScaler` và bộ phân loại SVM được đóng gói trong cùng một `sklearn.pipeline.Pipeline`, chỉ fit trên Train / từng fold CV.
- **Tương thích `scikit-learn` khi load model:** `GesturePredictor` và `evaluate.py` đọc `metadata.json` để kiểm tra `sklearn_version`, `classes` và `feature_dim`. Nếu thiếu `metadata.json` hoặc sai khác `major.minor` của `scikit-learn`, hệ thống từ chối load để tránh sai lệch ngầm. Khi chuyển sang môi trường khác, hãy cài đúng phiên bản từ `Danh-model/requirements.txt` hoặc chạy lại `train.py` trong môi trường đích để tái tạo model tương thích.

## 5. Live test với webcam thật

- **Quy ước lật gương & điều khiển con trỏ theo nhãn (`directional`):**
  - Cả `collect_dataset.py` và `virtual_mouse.py` đều lật gương webcam nhất quán bằng `cv2.flip(frame, 1)`.
  - Mặc định `virtual_mouse.py` điều khiển con trỏ theo **nhãn cử chỉ** (`--pointer-mode directional`, `--mouse-down-mode move_down`):
    - `MOUSE_UP` / `MOUSE_DOWN` / `MOUSE_LEFT` / `MOUSE_RIGHT`: trôi con trỏ với tốc độ `cursor_speed_px_per_s = 450.0 px/s` (`* dt`, giới hạn `max_dt_s = 0.1 s`), không phụ thuộc tọa độ tay trong khung hình.
    - Quy ước mặc định (`invert_horizontal = False`): người dùng thực hiện `MOUSE_LEFT` -> con trỏ đi sang **trái** màn hình; `MOUSE_RIGHT` -> sang **phải** màn hình (truyền `--invert-horizontal` nếu muốn đảo chiều ngang).
    - Tham số ổn định mặc định: `min_confidence = 0.70`, `stable_frames = 3`, `release_frames = 2`.
- **Thứ tự chạy an toàn:**
  1. Chạy chế độ **DRY-RUN** trước (`python Danh-model/virtual_mouse.py`) để kiểm tra webcam, HUD (`Stable`, `Cursor`, `Status`, `Raw`, `Conf` vs `threshold`) và độ ổn định nhận diện mà không tác động chuột thật.
  2. Có thể bật `--debug-predict --ground-truth <LABEL>` để in top-3 xác suất mỗi frame và lưu các frame lệch nhãn có `conf >= 0.8` vào `Danh-model/debug/`.
  3. Khi cử chỉ ổn định, mới bật điều khiển thật:
     ```bash
     python Danh-model/virtual_mouse.py --live --threshold 0.70
     ```
- **Cơ chế Fail-Safe:** Kéo chuột thật vào **góc trên-trái màn hình** (`x <= 2, y <= 2`) để tạm dừng khẩn cấp (`PAUSED (FAIL-SAFE)`). Phải đưa chuột thật ra khỏi góc trên-trái trước khi bấm phím `'p'` để tiếp tục (bấm `'q'` hoặc `ESC` để thoát).
- **Lưu ý quyền Windows (UIPI):** Cửa sổ chạy bằng quyền Administrator (Task Manager, Admin PowerShell, v.v.) có thể chặn click/scroll từ tiến trình thường (`WARNING: SendInput injected ... Windows UIPI ...`). Cần chạy terminal với quyền Administrator nếu muốn điều khiển các cửa sổ đó.
- **Lưu ý chất lượng ML thực tế:**
  - Cử chỉ hướng xuống (`MOUSE_DOWN`, `SCROLL_DOWN`) có tỷ lệ MediaPipe phát hiện tay thấp hơn (`~66–69%`).
  - `MOUSE_UP` đạt recall `71.57%` trên tập Test Subject D (dễ nhầm với `SCROLL_UP` hoặc `ZOOM_IN`).
  - Gợi ý môi trường test: ánh sáng đều, nền phía sau đơn giản ít nhiễu, giữ bàn tay cách camera khoảng **40–70 cm**.
- **Dependency ngoài thư mục `Danh-model/`:** `Danh-model/config.py` mặc định đọc model MediaPipe `hand_landmarker.task` từ `machine_learning/ui/models/hand_landmarker.task`. Nếu copy riêng thư mục `Danh-model/` ra ngoài repository, hãy copy kèm tệp `hand_landmarker.task` và cập nhật đường dẫn `HAND_LANDMARKER_TASK` trong `Danh-model/config.py`.
