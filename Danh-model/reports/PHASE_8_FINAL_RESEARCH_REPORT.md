> **SUPERSEDED (snapshot lịch sử).** Số liệu trong file này phản ánh trạng thái tại thời điểm ghi. Trạng thái hiện hành: xem `QA_AUDIT_DANH_MODEL_V6.md` (168/168 tests).

# BÁO CÁO NGHIÊN CỨU TỔNG HỢP (PHASE 8 — FINAL RESEARCH REPORT)

## Đề tài: Nhận diện cử chỉ bàn tay tĩnh sử dụng MediaPipe Hand Landmarker và Support Vector Machine (SVM) cho hệ thống điều khiển chuột ảo (Virtual Mouse)

- **Module triển khai độc lập:** `D:\MayHoc\machine-learning\Danh-model`
- **Repository:** `https://github.com/supergigachadsupreme300/machine-learning.git` (`master` @ `37a0de521090d719530c1af5b6c38c9b67851834`)
- **Môi trường kiểm chứng:** Windows 64-bit, Python `3.14.8`, MediaPipe `0.10.35`, scikit-learn `1.9.1`, OpenCV `5.0.0.93`, NumPy `2.5.4`, Joblib `1.6.0`
- **Ngày hoàn tất:** 2026-11-26

---

## 1. Mục tiêu nghiên cứu & yêu cầu kỹ thuật

Xây dựng hoàn chỉnh hệ thống nhận diện **11 cử chỉ bàn tay tĩnh** theo thời gian thực qua webcam để điều khiển chuột máy tính (Virtual Mouse), tuân thủ các nguyên tắc cốt lõi:
1. Chỉ sử dụng thuật toán **Support Vector Machine (SVM)** trên đặc trưng hình học trích xuất từ **MediaPipe Hand Landmarker** (`21` điểm × `3` tọa độ = `63` đặc trưng), tuyệt đối không dùng Deep Learning hay KNN để phân loại.
2. Tận dụng bộ dữ liệu ảnh tĩnh sẵn có `data/split` (tách biệt đối tượng kiểm thử **Subject D** hoàn toàn khỏi **Subjects A, B, C**), bảo toàn nguyên vẹn dataset gốc và vùng code của thành viên khác (`Quy-model/`).
3. Đảm bảo khả năng tái lập, phòng chống rò rỉ dữ liệu (**Zero Data Leakage**), xử lý mất cân bằng dữ liệu, và kiểm soát an toàn khi chuyển đổi sang lệnh chuột ảo (confidence threshold, temporal smoothing, debounce, cooldown, anti-repeat, fail-safe).

---

## 2. Cơ sở lý thuyết

### 2.1. Trích xuất đặc trưng bàn tay với MediaPipe Hand Landmarker
Hệ thống sử dụng API Tasks hiện đại `mediapipe.tasks.python.vision.HandLandmarker` cùng tệp trọng số `hand_landmarker.task` (do `mp.solutions.hands` không còn khả dụng trên `mediapipe 0.10.35` / Python `3.14`). Mô hình ước lượng 21 điểm mốc 3D:
$$P_i = (x_i, y_i, z_i), \quad i \in \{0, 1, \dots, 20\}$$
trong đó $P_0$ là cổ tay (Wrist), $P_8$ là đầu ngón trỏ (Index Tip), và $P_9$ là khớp gốc ngón giữa (Middle MCP).

### 2.2. Chuẩn hóa hình học bất biến (Geometric Normalization)
Tọa độ gốc từ MediaPipe phụ thuộc vào vị trí bàn tay trong khung hình và khoảng cách đến camera. Để đạt tính bất biến vị trí và kích thước giữa các người tham gia:
1. **Translation Invariance:** Dịch chuyển gốc tọa độ về cổ tay $P_0$:
   $$P'_i = P_i - P_0, \quad \forall i \in \{0, \dots, 20\} \implies P'_0 = (0, 0, 0)$$
2. **Scale Invariance:** Chia toàn bộ tọa độ cho chiều dài khung xương tham chiếu từ cổ tay đến khớp gốc ngón giữa $D_{\text{ref}} = \|P'_9\|_2$ (có fallback về chuẩn cực đại nếu suy biến $< 10^{-6}$):
   $$\hat{P}_i = \frac{P'_i}{D_{\text{ref}}}, \quad \mathbf{v} = [\hat{x}_0, \hat{y}_0, \hat{z}_0, \dots, \hat{x}_{20}, \hat{y}_{20}, \hat{z}_{20}] \in \mathbb{R}^{63}$$

### 2.3. Support Vector Machine với nhân RBF & Hiệu chỉnh xác suất
Bộ phân loại sử dụng `sklearn.svm.SVC` với hàm nhân Radial Basis Function (RBF):
$$K(\mathbf{x}, \mathbf{x}') = \exp\left(-\gamma \|\mathbf{x} - \mathbf{x}'\|^2\right)$$
- Siêu tham số $C$ điều chỉnh đánh đổi giữa lề cực đại (margin width) và phạt lỗi phân loại.
- Siêu tham số $\gamma$ kiểm soát bán kính ảnh hưởng của từng support vector.
- Chuẩn hóa Z-score (`StandardScaler`) được đóng gói trực tiếp trong `sklearn.pipeline.Pipeline` cùng bộ phân loại để chỉ tính $\mu_{\text{train}}, \sigma_{\text{train}}$ trên dữ liệu huấn luyện.
- Để loại bỏ cảnh báo deprecation của `SVC(probability=True)` trên `scikit-learn 1.9.1` và bảo đảm tính nhất quán 100% giữa `predict()` và `argmax(predict_proba())`, pipeline sử dụng `CalibratedClassifierCV(SVC(kernel='rbf'), method='sigmoid', cv=5, ensemble=False)` (Platt scaling trên 5-fold CV với một mô hình SVC duy nhất fit trên toàn bộ tập Train).

---

## 3. Khảo sát và kiểm toán Dataset

### 3.1. Phân bố dữ liệu gốc & Tính toàn vẹn
Kiểm toán toàn bộ **6.696 ảnh** `.jpg` độ phân giải đồng nhất `640×480` tại `data/split` (Phase 1):
- **Không có ảnh hỏng đọc** (`corrupt: 0`), **không có ảnh trùng lặp** (6.696 mã MD5 duy nhất, `0` trùng lặp xuyên tập).
- **Phân chia theo đối tượng (Subject-Independent Split):**
  - `train/` (`A, B, C` ~85%): **4.662 ảnh** (419–430 ảnh/lớp).
  - `val/` (`A, B, C` ~15%): **823 ảnh** (74–76 ảnh/lớp).
  - `test/` (`D` 100% held-out): **1.211 ảnh** (101–125 ảnh/lớp).

### 3.2. Kết quả trích xuất MediaPipe trên 11 lớp

| Lớp cử chỉ | Tổng ảnh | Số mẫu trích xuất hợp lệ | Tỷ lệ trích xuất | Train (A, B, C) | Val (A, B, C) | Test (D) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `CLICK` | 619 | 579 | 93,5% | 387/420 (92,1%) | 67/74 (90,5%) | 125/125 (100,0%) |
| `MOUSE_DOWN` | 606 | 402 | **66,3%** | 280/428 (65,4%) | 42/76 (55,3%) | 80/102 (78,4%) |
| `MOUSE_LEFT` | 605 | 474 | 78,3% | 311/419 (74,2%) | 54/74 (73,0%) | 109/112 (97,3%) |
| `MOUSE_RIGHT` | 618 | 569 | 92,1% | 386/430 (89,8%) | 71/76 (93,4%) | 112/112 (100,0%) |
| `MOUSE_UP` | 603 | 523 | 86,7% | 363/420 (86,4%) | 58/74 (78,4%) | 102/109 (93,6%) |
| `SCROLL_DOWN` | 609 | 417 | **68,5%** | 281/423 (66,4%) | 43/75 (57,3%) | 93/111 (83,8%) |
| `SCROLL_LEFT` | 609 | 556 | 91,3% | 379/421 (90,0%) | 63/74 (85,1%) | 114/114 (100,0%) |
| `SCROLL_RIGHT` | 603 | 558 | 92,5% | 388/427 (90,9%) | 69/75 (92,0%) | 101/101 (100,0%) |
| `SCROLL_UP` | 606 | 487 | 80,4% | 326/424 (76,9%) | 54/75 (72,0%) | 107/107 (100,0%) |
| `ZOOM_IN` | 612 | 496 | 81,0% | 327/427 (76,6%) | 59/75 (78,7%) | 110/110 (100,0%) |
| `ZOOM_OUT` | 606 | 595 | **98,2%** | 413/423 (97,6%) | 74/75 (98,7%) | 108/108 (100,0%) |
| **Tổng cộng** | **6.696** | **5.656** | **84,5%** | **3.841 / 4.662** | **654 / 823** | **1.161 / 1.211** |

- **Mất cân bằng dữ liệu:** Trong tập Train hợp lệ, số mẫu dao động từ `280` (`MOUSE_DOWN`) đến `413` (`ZOOM_OUT`), tỷ lệ max/min $\approx 1,47:1$ (mức nhẹ). Không có lớp nào bị mất hoàn toàn.

---

## 4. Phương pháp & Kiến trúc hệ thống (`Danh-model/`)

```text
Danh-model/
├── config.py             # Cấu hình tập trung, 11 lớp, RANDOM_SEED=42, ngưỡng guardrail
├── dataset.py            # Đọc ảnh Unicode-safe (read_bytes + imdecode), kiểm tra integrity & fingerprint
├── normalization.py      # Kiểm tra (21, 3) hữu hạn + chuẩn hóa Translation & Scale 63D
├── extract_features.py   # Trích xuất MediaPipe, thống kê 4 loại lỗi, ghi nguyên tử & extraction_manifest.json
├── train.py              # Xác thực manifest & đủ 11 lớp, GridSearchCV 5-fold trên Pipeline SVM
├── evaluate.py           # Kiểm tra split không rỗng, xuất Metrics, Confusion Matrix, Latency
├── predict.py            # Xác thực artifact/metadata/sklearn_version, ánh xạ pipeline.classes_, GestureSmoother
├── camera_test.py        # Kiểm thử webcam thời gian thực (Display-only, RunningMode.VIDEO)
├── gesture_manager.py    # CursorSmoother (ROI + EMA + deadzone) & GestureCommandManager (debounce/cooldown/drag)
├── virtual_mouse.py      # Điều khiển Win32 SendInput (mặc định DRY-RUN, cần --live để kích hoạt thật)
├── requirements.txt      # Pin chính xác 8 thư viện độc lập cho Python 3.14.8
└── tests/                # 8 test suites (103 regression & integration tests)
```

---

## 5. Thực nghiệm tối ưu siêu tham số SVM

Không gian tìm kiếm lưới (`GridSearchCV`, 5-fold `StratifiedKFold`, tối ưu `f1_macro`, `random_state=42`):
- $C \in \{0.1, 1.0, 10.0, 100.0\}$
- $\gamma \in \{\text{'scale'}, \text{'auto'}, 0.001, 0.01, 0.1\}$
- `class_weight` $\in \{\text{None}, \text{'balanced'}\}$
- Tổng số cấu hình khảo sát: **40 cấu hình** × 5 folds = **200 lượt fit**.

Kết quả tìm kiếm ([tuning_summary.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/tuning_summary.json)):
- **Cấu hình tốt nhất (Rank 1):** `C = 100.0`, `gamma = 'scale'`, `class_weight = None` — **CV Macro-F1 = `0,9870`** ($\pm 0,0053$), Train Macro-F1 = `0,9999`.
- Ghi nhận `gamma='scale'` và `gamma='auto'` cùng `class_weight=None` và `'balanced'` tại `C=100` đạt cùng điểm CV `0,9870` (do `StandardScaler` đưa phương sai mỗi chiều về `1.0` và mức lệch lớp nhẹ).
- Cấu hình $C=10.0, \gamma=\text{'auto'}$ đạt `0,9863` ($\pm 0,0042$).
- Cấu hình kém nhất ($C=0.1, \gamma=0.001$) chỉ đạt `0,2470` trên CV (underfitting).
- **Thời gian:** GridSearchCV = **196,76s**; Final Fit trên 3.841 mẫu = **2,0139s**.

---

## 6. Kết quả đánh giá mô hình (Validation & Test độc lập)

### 6.1. Tổng hợp các chỉ số bắt buộc

| Chỉ số | Validation (A, B, C — 654 mẫu) | Test độc lập (D — 1.161 mẫu) |
|:---|:---:|:---:|
| **Accuracy** | **99,24%** (`0,992355`) | **93,88%** (`0,938846`) |
| **Macro Precision** | **0,9934** | **0,9403** |
| **Macro Recall** | **0,9932** | **0,9375** |
| **Macro F1-score** | **0,9932** | **0,9359** |
| **Weighted F1-score** | **0,9924** | **0,9376** |
| **SVM Single-Sample Latency** | p50: `4,48 ms` / p95: `7,19 ms` | p50: `3,62 ms` / p95: `9,20 ms` |
| **End-to-End Video Latency (có tay)** | — | mean: `13,50 ms` / p50: `12,53 ms` (**74,1 FPS**) |
| **End-to-End Webcam Hardware (`NO_HAND`)** | — | mean: `28,68 ms` / p50: `27,71 ms` (**34,9 FPS**) |
| **Model Size** | `0,4431 MB` (`464.629 bytes`) | `0,4431 MB` (`464.629 bytes`, `686` support vectors) |
| **`predict()` vs `argmax(predict_proba)`** | **0 / 654 lệch** | **0 / 1.161 lệch** |

### 6.2. Kết quả chi tiết từng lớp trên tập Test (Subject D — 1.161 mẫu)

| Lớp cử chỉ | Precision | Recall | F1-score | Support |
|:---|:---:|:---:|:---:|:---:|
| `SCROLL_LEFT` | 0,9913 | 1,0000 | **0,9956** | 114 |
| `ZOOM_OUT` | 0,9818 | 1,0000 | **0,9908** | 108 |
| `CLICK` | 0,9918 | 0,9680 | 0,9798 | 125 |
| `MOUSE_LEFT` | 0,9722 | 0,9633 | 0,9677 | 109 |
| `SCROLL_DOWN` | 0,9271 | 0,9570 | 0,9418 | 93 |
| `SCROLL_UP` | 0,8833 | 0,9907 | 0,9339 | 107 |
| `MOUSE_DOWN` | 0,9367 | 0,9250 | 0,9308 | 80 |
| `ZOOM_IN` | 0,8833 | 0,9636 | 0,9217 | 110 |
| `MOUSE_RIGHT` | 1,0000 | 0,8393 | 0,9126 | 112 |
| `SCROLL_RIGHT` | 0,8403 | 0,9901 | 0,9091 | 101 |
| `MOUSE_UP` | 0,9359 | 0,7157 | **0,8111** | 102 |

---

## 7. Phân tích chuyên sâu

1. **Lớp nhận diện tốt nhất:** `SCROLL_LEFT` (`F1 = 0,9956`, Recall `100%`), `ZOOM_OUT` (`F1 = 0,9908`, Recall `100%`), `CLICK` (`F1 = 0,9798`), và `MOUSE_LEFT` (`F1 = 0,9677`).
2. **Các cặp cử chỉ nhầm lẫn chính (từ Confusion Matrix Test):**
   - `MOUSE_RIGHT` → `SCROLL_RIGHT` (`18/112` mẫu): khác biệt chỉ là 1 ngón trỏ vs 2 ngón song song hướng ngang.
   - `MOUSE_UP` → `SCROLL_UP` (`14/102` mẫu): 1 ngón vs 2 ngón hướng lên.
   - `MOUSE_UP` ↔ `ZOOM_IN` (`14` mẫu `MOUSE_UP → ZOOM_IN` và `4` mẫu ngược lại): phối cảnh camera làm ngón trỏ giơ lên bị rút ngắn gần giống nắm tay.
   - `MOUSE_DOWN` ↔ `SCROLL_DOWN` (`6 + 4 = 10` mẫu): 1 ngón vs 2 ngón hướng xuống.
3. **Khả năng tổng quát hóa sang người tham gia mới (Subject D):** Đạt **93,88% Accuracy** và **0,9359 Macro-F1** dù Subject D hoàn toàn chưa từng xuất hiện trong Train/Val. Chuẩn hóa theo gốc cổ tay và chiều dài xương bàn tay (0→9) đã bù trừ tốt sự khác biệt kích thước tay.
4. **Độ trễ thời gian thực & Tác dụng làm mượt:** Pipeline `RunningMode.VIDEO` đạt trung bình `13,50 ms/frame` (**74,1 FPS**) khi đang track tay; kết hợp `GestureSmoother(stable_frames=3)` lọc nhiễu đơn khung hình đạt `37/37` (100%) trên chuỗi kiểm thử video từ dữ liệu D.
5. **Độ tin cậy kỹ thuật & QA Hardening:** Đã xử lý triệt để `BUG-01` đến `BUG-15` và `OBS-01..04`, đạt **103/103 tests PASS** (dưới `PYTHONIOENCODING=cp1252`), `pip check` sạch, `git diff` bên ngoài `Danh-model/` bằng `0`.

---

## 8. Hạn chế hiện tại

1. **Tỷ lệ bắt tay của MediaPipe giảm ở cử chỉ hướng xuống:** `MOUSE_DOWN` (`66,3%`) và `SCROLL_DOWN` (`68,5%`) có tỷ lệ rớt landmarks cao hơn do palm detector mặc định ưu tiên bàn tay hướng lên.
2. **Nhạy cảm ở góc nhìn nghiêng với cặp 1 ngón vs 2 ngón (`MOUSE_*` vs `SCROLL_*`):** Khi ngón giữa không khép hoàn toàn hoặc góc nghiêng che khuất khoảng cách giữa hai ngón, SVM dễ nhầm `MOUSE_RIGHT` với `SCROLL_RIGHT` và `MOUSE_UP` với `SCROLL_UP`/`ZOOM_IN`.
3. **Phân bố xác suất sau hiệu chỉnh OvR Sigmoid:** `CalibratedClassifierCV` đưa `mean_max_proba` về `~0,83` (so với `~0,97` của LIBSVM cũ), khiến ngưỡng mặc định `0,70` từ chối ~`5,8%` mẫu Val và ~`7,1%` mẫu Test (`LOW_CONFIDENCE`). Ngưỡng `0,60–0,65` đạt tỷ lệ chấp nhận `98,8%–100%` với độ chính xác tương đương.
4. **Kiểm thử người thật trực tiếp liên tục trên `--live`:** Phần điều khiển chuột thật (`Win32MouseBackend`) đã được kiểm thử kỹ bằng unit tests và dry-run trên webcam, nhưng chưa thực hiện phiên thử nghiệm người thật thao tác dài với chế độ `--live`.

---

## 9. Hướng phát triển

1. **Bổ sung đặc trưng hình học chuyên biệt (Feature Engineering):** Ngoài 63 tọa độ chuẩn hóa, có thể bổ sung các góc gập khớp ngón tay (cosine angles giữa các đốt ngón trỏ/ngón giữa) và khoảng cách tương đối đầu ngón trỏ ↔ đầu ngón giữa (`Landmark 8 ↔ Landmark 12`) để tách rõ hơn nhóm 1 ngón (`MOUSE_*`) và 2 ngón (`SCROLL_*`).
2. **Tăng cường dữ liệu xoay/lật (Data Augmentation) & đa dạng hóa góc chụp:** Thu thập thêm mẫu của nhiều người dùng ở nhiều điều kiện ánh sáng cho `MOUSE_UP`, `MOUSE_DOWN`, `SCROLL_DOWN`.
3. **Hiệu chỉnh ngưỡng tin cậy động & Profile người dùng:** Cho phép lưu calibration ROI riêng theo khung hình webcam của từng người dùng và sử dụng ngưỡng khuyến nghị `0,65` cho `virtual_mouse.py`.
4. **Hỗ trợ đa nền tảng:** Bổ sung backend cho Linux/macOS (nếu mở rộng ngoài Windows 64-bit hiện tại).

---

## 10. Phụ lục — Danh mục Artifacts & Lệnh vận hành

- **Model & Metadata:** [best_svm_pipeline.joblib](file:///d:/MayHoc/machine-learning/Danh-model/models/best_svm_pipeline.joblib), [classes.json](file:///d:/MayHoc/machine-learning/Danh-model/models/classes.json), [metadata.json](file:///d:/MayHoc/machine-learning/Danh-model/models/metadata.json), [extraction_manifest.json](file:///d:/MayHoc/machine-learning/Danh-model/models/extraction_manifest.json)
- **Báo cáo đánh giá:** [evaluation_val.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/evaluation_val.json), [evaluation_test.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/evaluation_test.json), [confusion_matrix_val.png](file:///d:/MayHoc/machine-learning/Danh-model/reports/confusion_matrix_val.png), [confusion_matrix_test.png](file:///d:/MayHoc/machine-learning/Danh-model/reports/confusion_matrix_test.png)
- **Bộ kiểm thử tự động:** `python -m pytest Danh-model/tests/ -q` (**103 passed**)
- **Chạy Virtual Mouse:**
  - Chế độ an toàn (dry-run): `python Danh-model/virtual_mouse.py --threshold 0.65`
  - Chế độ điều khiển thật: `python Danh-model/virtual_mouse.py --live --threshold 0.65`
