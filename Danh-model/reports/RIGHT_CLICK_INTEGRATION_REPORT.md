# RIGHT_CLICK Integration Report (`Danh-model`)

## A. Executive Summary

- **Trạng thái tích hợp:** Hoàn tất tích hợp gesture `RIGHT_CLICK` vào toàn bộ pipeline `Danh-model/` (config, dataset validation, feature extraction, SVM training/calibration, evaluation, prediction, dataset collector và Virtual Mouse controller).
- **Kết quả tổng quan:**
  - Model 12 lớp giữ nguyên kiến trúc **MediaPipe HandLandmarker (21 landmarks -> 63D normalized vector)** + **`Pipeline(StandardScaler -> CalibratedClassifierCV[SVC(kernel='rbf'), method='sigmoid', cv=5, ensemble=False])`**.
  - Trên tập Test độc lập (Subject D, `2,985` mẫu), accuracy đạt **`95.51%`** và Macro-F1 đạt **`95.63%`** (tăng so với baseline 11 lớp: accuracy `93.88%`, Macro-F1 `93.60%`).
  - Riêng `RIGHT_CLICK` đạt **Precision = `1.0000`**, **Recall = `1.0000`**, **F1 = `1.0000`** trên cả Validation (`81/81`) và Test (`165/165`), với **0 nhầm lẫn hai chiều** giữa `CLICK` và `RIGHT_CLICK`.
  - Virtual Mouse phân biệt rạch ròi `CLICK` (`left_click`) và `RIGHT_CLICK` (`right_click`), giữ nguyên chế độ `DRY-RUN` mặc định, chống lặp khi giữ lâu (`RIGHT_CLICK_LATCHED`), cooldown (`RIGHT_CLICK_COOLDOWN`) và cơ chế `FAIL-SAFE`.
- **Những thành phần đã thay đổi:**
  - Source: `Danh-model/config.py`, `Danh-model/collect_dataset.py`, `Danh-model/split_dataset.py`, `Danh-model/train.py`, `Danh-model/gesture_manager.py`, `Danh-model/virtual_mouse.py`.
  - Artifacts: Backup bộ artifact 11 lớp vào `Danh-model/models/backup_11class/` và cập nhật artifact 12 lớp mới trong `Danh-model/models/` + báo cáo trong `Danh-model/reports/`.
  - Tests: Bổ sung `Danh-model/tests/test_right_click_integration.py` và cập nhật các assertion phụ thuộc số lớp cố định `11` trong bộ regression tests.

---

## B. Dataset Audit

### 1. Đường dẫn dataset `RIGHT_CLICK`
- **Raw dataset:** `D:\MayHoc\machine-learning\data\raw\{A,B,C,D}\RIGHT_CLICK\`
- **Split dataset:** `D:\MayHoc\machine-learning\data\split\{train,val,test}\RIGHT_CLICK\`

### 2. Số lượng mẫu, hợp lệ, lỗi và trùng lặp (`RIGHT_CLICK`)

| Split / Member | Tổng ảnh | Định dạng | Hợp lệ (MediaPipe detect) | Ảnh lỗi / Corrupt / Read Error / No-hand | Trùng lặp SHA-256 nội bộ | Trùng lặp chéo split / với `CLICK` |
|---|---:|---|---:|---:|---:|---:|
| Raw `A` | 174 | `.jpg` (174) | 174 (100%) | 0 | 0 | 0 |
| Raw `B` | 191 | `.jpg` (191) | 191 (100%) | 0 | 0 | 0 |
| Raw `C` | 176 | `.jpg` (176) | 176 (100%) | 0 | 0 | 0 |
| Raw `D` | 165 | `.jpg` (165) | 165 (100%) | 0 | 0 | 0 |
| **Raw Total** | **706** | `.jpg` (706) | **706 (100%)** | **0** | **0** | **0** |
| Split `train` (`A, B, C`) | 460 (`A:150, B:164, C:146`) | `.jpg` (460) | 460 (100%) | 0 | 0 | 0 |
| Split `val` (`A, B, C`) | 81 (`A:24, B:27, C:30`) | `.jpg` (81) | 81 (100%) | 0 | 0 | 0 |
| Split `test` (`D`) | 165 (`D:165`) | `.jpg` (165) | 165 (100%) | 0 | 0 | 0 |

### 3. Phân bố toàn dataset 12 lớp sau extract (`data/split/`)
- **Train (`A, B, C`):** `8,277` ảnh -> `7,420` mẫu detect thành công (`857` lỗi `no_hand_detected`, tỷ lệ lỗi `10.35%`; `0` corrupt). Sau wrist-tilt augmentation cho `ZOOM_IN` và `ZOOM_OUT`: `15,256` mẫu train.
- **Validation (`A, B, C`):** `1,642` ảnh -> `1,463` mẫu detect thành công (`179` lỗi `no_hand_detected`, tỷ lệ lỗi `10.90%`; `0` corrupt).
- **Test (`D` độc lập):** `3,070` ảnh -> `2,985` mẫu detect thành công (`85` lỗi `no_hand_detected`, tỷ lệ lỗi `2.77%`; `0` corrupt).
- **Data leakage check:** `train` và `val` chỉ chứa prefix `A__`, `B__`, `C__`; `test` chỉ chứa prefix `D__`. Không có trùng lặp SHA-256 giữa `train`, `val`, `test` của `RIGHT_CLICK` hay giữa `CLICK` và `RIGHT_CLICK`.

---

## C. Implementation

### 1. Danh sách file source đã chỉnh sửa (trong `Danh-model/`)
- `Danh-model/config.py`: Thêm `"RIGHT_CLICK"` vào `CLASSES` theo đúng thứ tự bảng chữ cái (`index 5`, giữa `"MOUSE_UP"` và `"SCROLL_DOWN"`), tổng `12` lớp. Giữ nguyên `FEATURE_DIM = 63`, `SVM_PARAM_GRID`, `DEFAULT_CONFIDENCE_THRESHOLD = 0.70`, `DEFAULT_SMOOTHING_WINDOW = 3`, `DEFAULT_OOD_MIN_KERNEL_SIMILARITY = 0.30`.
- `Danh-model/collect_dataset.py`: Thêm phím tắt `ord("p"): "RIGHT_CLICK"` vào `KEY_MAP` và dùng thông điệp động theo `len(DATASET_LABELS)`.
- `Danh-model/split_dataset.py`: Cập nhật thông báo lỗi dùng `len(CLASSES)` động thay cho số `11` cố định.
- `Danh-model/train.py`: Cập nhật thông báo lỗi `validate_training_class_coverage` dùng `len(CLASSES)` động.
- `Danh-model/gesture_manager.py`:
  - Thêm `right_click(self) -> None` vào `MouseBackend` Protocol và `DryRunMouseBackend` (ghi `("right_click", (cursor_x, cursor_y))` vào `events`).
  - Thêm `"RIGHT_CLICK"` vào `GestureCommandManager._DISCRETE_GESTURES` (`{"CLICK", "RIGHT_CLICK", "ZOOM_IN", "ZOOM_OUT"}`).
  - Áp dụng `click_cooldown_s` (`0.70s`) và anti-repeat latch độc lập cho `CLICK` và `RIGHT_CLICK`; dispatch `CLICK -> backend.left_click()`, `RIGHT_CLICK -> backend.right_click()`.
- `Danh-model/virtual_mouse.py`: Thêm hằng số Win32 `MOUSEEVENTF_RIGHTDOWN = 0x0008`, `MOUSEEVENTF_RIGHTUP = 0x0010` và method `Win32MouseBackend.right_click()` gửi cặp sự kiện nhấn/nhả chuột phải qua `SendInput`.

### 2. Model Artifact & Backup Verification
- **Backup 11 lớp (`Danh-model/models/backup_11class/`):**
  - `best_svm_pipeline.joblib`: `582,197` bytes, SHA-256 `6a3d6560dbda5bf24e5254490d202e539eb9b66a30c50a16b73f8723576d4210`
  - `classes.json`: `182` bytes, SHA-256 `8422f1b8d4e6cb4f5c06fa13f9e8e891ddc40b2f3dfbe1e062721c386aa872aa`
  - `metadata.json`: `2,024` bytes, SHA-256 `7ef2f4fe68e08aecc375b219488cbd4dfa71883e01bf99`
- **Production 12 lớp mới (`Danh-model/models/`):**
  - `best_svm_pipeline.joblib`: `807,709` bytes (`0.7703 MB`), `1,171` support vectors, SHA-256 `0a65457419156ecaa6138fb85fd304b03b3989751f6c4d9ce3f02c9285bf367d`
  - `classes.json`: `200` bytes, SHA-256 `64b793988bb5da92fe5824be684283f4411baf09bfcf0633b5dcee4160c6ca79`
  - `metadata.json`: `2,090` bytes, SHA-256 `cf086ec16207564cf24aafaec8412a682c7f7798d2c17edd46a4de16ad4a3125`
  - `extraction_manifest.json`: `1,725` bytes, SHA-256 `9352b10331d24ce1d12ec6869c102bd0a2079c78cb3bf78afe6ee541e596babf`
- **Tương thích ngược / Bảo vệ nhầm model:** `GesturePredictor._load_and_validate_classes` và `_validate_metadata_if_present` từ chối ngay (`ValueError`) nếu nạp `classes.json` hoặc `metadata.json` 11 lớp cũ với `config.CLASSES` 12 lớp mới.

---

## D. Model Evaluation

### 1. So sánh trước và sau tích hợp
*(Lưu ý: bộ 12 lớp đánh giá trên dataset mở rộng mới — Val `1,463` mẫu, Test `2,985` mẫu; bộ 11 lớp cũ đánh giá trên dataset cũ — Val `654` mẫu, Test `1,161` mẫu.)*

| Metric | 11-class Val (cũ, N=654) | 12-class Val (mới, N=1,463) | 11-class Test D (cũ, N=1,161) | 12-class Test D (mới, N=2,985) |
|---|---:|---:|---:|---:|
| Accuracy | 0.9908 | **0.9911** | 0.9388 | **0.9551** |
| Macro Precision | 0.9922 | 0.9916 | 0.9423 | **0.9576** |
| Macro Recall | 0.9916 | 0.9915 | 0.9377 | **0.9575** |
| Macro F1 | 0.9918 | 0.9914 | 0.9360 | **0.9563** |
| Best Hyperparams | `C=100, gamma=0.01, cw=None` | `C=100, gamma=0.01, cw='balanced'` | `C=100, gamma=0.01, cw=None` | `C=100, gamma=0.01, cw='balanced'` |
| SVM p50 Latency | 1.8063 ms | 8.9886 ms | 1.7742 ms | 7.3328 ms |

### 2. Phân tích `CLICK` vs `RIGHT_CLICK` & các cặp dễ nhầm (Test Subject D, N=2,985)
- **`RIGHT_CLICK`:** `165 / 165` đúng (**Precision = `1.0000`, Recall = `1.0000`, F1 = `1.0000`**). `0` mẫu bị nhầm sang `CLICK` hay bất kỳ lớp nào khác.
- **`CLICK`:** `238 / 285` đúng (**Precision = `0.9714`, Recall = `0.8351`, F1 = `0.8981`**).
  - `CLICK -> RIGHT_CLICK`: **0 mẫu** (`0.0%`).
  - Các nhầm lẫn của `CLICK`: `35` mẫu sang `ZOOM_OUT`, `3` sang `MOUSE_DOWN`, `3` sang `SCROLL_LEFT`, `2` sang `MOUSE_LEFT`, `1` sang `MOUSE_RIGHT`, `1` sang `MOUSE_UP`, `1` sang `SCROLL_RIGHT`, `1` sang `SCROLL_UP`.
- **Các cặp khác đáng chú ý trên Test D:**
  - `MOUSE_RIGHT -> SCROLL_RIGHT`: `26 / 260` mẫu.
  - `SCROLL_DOWN -> MOUSE_DOWN`: `21 / 241` mẫu.

### 3. Per-class Metrics (12-class Test Subject D, N=2,985)

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `CLICK` | 0.9714 | 0.8351 | 0.8981 | 285 |
| `MOUSE_DOWN` | 0.8884 | 0.9729 | 0.9287 | 221 |
| `MOUSE_LEFT` | 0.9656 | 0.9806 | 0.9731 | 258 |
| `MOUSE_RIGHT` | 0.9915 | 0.9000 | 0.9435 | 260 |
| `MOUSE_UP` | 0.9841 | 0.9686 | 0.9763 | 255 |
| `RIGHT_CLICK` | 1.0000 | 1.0000 | 1.0000 | 165 |
| `SCROLL_DOWN` | 0.9649 | 0.9129 | 0.9382 | 241 |
| `SCROLL_LEFT` | 0.9852 | 0.9925 | 0.9888 | 268 |
| `SCROLL_RIGHT` | 0.9011 | 0.9919 | 0.9443 | 248 |
| `SCROLL_UP` | 0.9593 | 0.9962 | 0.9774 | 260 |
| `ZOOM_IN` | 1.0000 | 0.9654 | 0.9824 | 260 |
| `ZOOM_OUT` | 0.8801 | 0.9735 | 0.9245 | 264 |

*(Confusion matrix đầy đủ được lưu tại `Danh-model/reports/confusion_matrix_val.png`, `Danh-model/reports/confusion_matrix_test.png`, `Danh-model/reports/evaluation_val.json`, `Danh-model/reports/evaluation_test.json`.)*

---

## E. Virtual Mouse

- **DRY-RUN mode:** Mặc định `live=False` sử dụng `DryRunMouseBackend`; các test end-to-end (`run_virtual_mouse(..., live=False)`) và test trên ảnh thật Subject D xác nhận không tác động chuột OS, chỉ ghi nhận event `("right_click", (x, y))` và `("left_click", (x, y))`.
- **Action mapping:** `CLICK` -> `left_click()`, `RIGHT_CLICK` -> `right_click()`. Trên mock `Win32MouseBackend` (`SendInput`), `right_click()` gửi đúng chuỗi `[MOUSEEVENTF_RIGHTDOWN (0x0008), MOUSEEVENTF_RIGHTUP (0x0010)]`.
- **Cooldown / Debounce / Anti-repeat:**
  - `GestureSmoother` chặn mọi frame `NO_HAND`, `LOW_CONFIDENCE` (`< 0.70` hoặc OOD `kernel_similarity < 0.30`), và chuỗi không ổn định (`< smooth_frames`).
  - Giữ `RIGHT_CLICK` liên tục chỉ kích hoạt 1 lần rồi chuyển sang `RIGHT_CLICK_LATCHED` cho đến khi nhả đủ `release_frames_required` frame.
  - Kích hoạt lại trong vòng `click_cooldown_s` (`0.70s`) bị chặn bằng `RIGHT_CLICK_COOLDOWN`.
- **Fail-safe:** Trạng thái `paused` / corner fail-safe trả về `PAUSED` và không kích hoạt `right_click()`.

---

## F. Regression Testing

- **Command:** `C:\Python314\python.exe -m pytest d:\MayHoc\machine-learning\Danh-model\tests -v`
- **Tổng số test:** `262`
- **Passed:** `262`
- **Failed:** `0`
- **Skipped:** `0`
- **Ghi chú:** Đã cập nhật các unit/contract test cũ vốn hardcode số lớp `11` hoặc số mẫu dataset cũ (`test_phase1_critical.py`, `test_phase3_reproducibility.py`, `test_phase5_3_class_integrity.py`, `test_phase5_4_observations.py`, `test_phase6_independent_qa.py`, `test_phase10_dataset_workflow.py`, `test_phase17_zoom_robustness.py`, `test_phase18_zoom_out_and_hud.py`, `test_qa27_defects.py`) và bổ sung `8` test mới trong `test_right_click_integration.py`.

---

## G. Remaining Risks

1. **Chưa kiểm thử webcam thực tế ở chế độ `--live`:** Theo quy định an toàn tự động hóa, `Win32MouseBackend.right_click()` mới được kiểm chứng bằng mock `SendInput`, chưa bấm chuột phải thật lên cửa sổ OS qua webcam trực tiếp.
2. **Recall của `CLICK` trên Subject D (`0.8351`):** Dù không nhầm sang `RIGHT_CLICK` (`0` mẫu), có `35/285` ảnh `CLICK` của Subject D bị phân loại thành `ZOOM_OUT` (do thế tay gần giống ở một số góc nhìn). Cần lưu ý khi test thực tế giữa `CLICK` và `ZOOM_OUT`.
3. **Độ nhạy nghiêng cổ tay cực đại của `ZOOM_IN`:** Ở góc xoay tổng hợp `-60°` (vượt ngoài biên augment `-50°`), recall đạt `88.46%` (trong khi `-35°..+60°` đạt `90.77%..96.54%`).
4. **SVM Latency tăng nhẹ:** Số support vectors tăng từ `862` lên `1,171` làm `svm_single_sample_latency` p50 tăng từ `~1.77 ms` lên `~7.33 ms` (vẫn đáp ứng real-time ~30 FPS nhưng cần theo dõi cùng thời gian MediaPipe trên máy yếu).
5. **Điều kiện xác nhận LIVE thủ công:**
   - Bước 1: Chạy `python Danh-model/virtual_mouse.py` (DRY-RUN mặc định), thực hiện lần lượt `CLICK`, `RIGHT_CLICK`, giữ lâu `RIGHT_CLICK` và chuyển nhanh `CLICK <-> RIGHT_CLICK` để xác nhận HUD hiện `RIGHT_CLICK` -> `RIGHT_CLICK_LATCHED` -> `CLICK`.
   - Bước 2: Chạy `python Danh-model/virtual_mouse.py --live` trên cửa sổ không nâng quyền Admin (tránh Windows UIPI), kiểm tra chuột góc trên-trái kích hoạt `PAUSED (FAIL-SAFE)`, và xác nhận thao tác chuột phải mở context menu đúng 1 lần mỗi cử chỉ.

---

## H. Final Verdict

**PASS WITH WARNINGS**
