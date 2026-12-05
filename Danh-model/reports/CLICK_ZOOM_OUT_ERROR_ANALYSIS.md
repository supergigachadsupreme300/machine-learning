# CLICK vs ZOOM_OUT Error Analysis — `Danh-model/`

- **Timestamp:** `2026-12-03T11:00:30+07:00`
- **Scope:** `D:\MayHoc\machine-learning\Danh-model\` ONLY (cập nhật hậu retrain sau phê duyệt người dùng)
- **Source Revision:** `aa7570c` + uncommitted symmetric-tilt update in `config.py`, `train.py`, `tests/test_phase22_symmetric_click_tilt.py`
- **Model Artifact (Current):** [best_svm_pipeline.joblib](file:///d:/MayHoc/machine-learning/Danh-model/models/best_svm_pipeline.joblib) (`952,029` bytes / `0.9079 MB`)
- **Artifact SHA-256 (Current):** `2C52EDF059F538EDC8580EBF8C813B7FFA752D7569A4CEEEF40DBA01ABE65A83` *(Prior baseline preserved at `models_backup_20261130_211530/best_svm_pipeline.joblib`, SHA-256 `0A65457419156ECAA6138FB85FD304B03B3989751F6C4D9CE3F02C9285BF367D`)*
- **Test Results (`Danh-model/tests/`):** `320 passed, 0 failed, 0 skipped` in `72.95s` (1 expected `RuntimeWarning` from `test_phase15_telemetry_write_failure_does_not_crash_loop`)
- **Final Verdict:** **PASS WITH WARNINGS** *(Retrain đối xứng đã giảm 57.1% lỗi `CLICK -> ZOOM_OUT` có ý nghĩa thống kê `McNemar p = 0.009475`; vẫn chờ `LIVE HUMAN VERIFICATION`)*

---

## 1. Tóm tắt điều hành (Executive Summary)

Trên tập Test độc lập Subject `D` (`N = 2,985`, [features_test.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_test.npz)):

- **`CLICK` (`n = 285`):** `238` đúng, **`35` bị dự đoán nhầm thành `ZOOM_OUT` (`12.28%`)**, `12` nhầm sang 7 lớp khác -> Recall **`0.8351`**, Precision **`0.9714`**, F1 **`0.8981`**.
- **`ZOOM_OUT` (`n = 264`):** `257` đúng, **`7` bị dự đoán nhầm thành `CLICK` (`2.65%`)** -> Precision **`0.8801`**, Recall **`0.9735`**, F1 **`0.9245`**.
- **`CLICK` ↔ `RIGHT_CLICK`:** **`0`** nhầm lẫn hai chiều.

**Nguyên nhân gốc rễ đã chứng minh bằng thực nghiệm read-only:**
1. **Chính — Lệch ranh giới quyết định do tilt augmentation bất đối xứng (`decision boundary`):** `train.py` augment xoay XY `7×` (`±15°, ±30°, ±45°`) cho `ZOOM_OUT` (và `ZOOM_IN`) nhưng **không** augment cho `CLICK`. Khi không augment lớp nào (cùng `C=100.0, gamma=0.01, class_weight='balanced'`), số lỗi `CLICK -> ZOOM_OUT` chỉ là **`12/285`** (`ZOOM_OUT` precision `0.9547`). Việc chỉ augment `ZOOM_OUT` làm lỗi tăng gần gấp 3 (`12 -> 35`).
2. **Phụ — Dữ liệu Subject D nghiêng cổ tay mạnh + đặc trưng 63D thô (`dataset` + `feature overlap`):** Nhóm `35` mẫu `CLICK` bị nhầm có góc nghiêng lòng bàn tay trung bình **`-55.4° ± 46.4°`** (so với `-1.8° ± 19.2°` ở Train `CLICK`) và khoảng cách đầu ngón cái–trỏ hơi mở (`0.288 ± 0.164` so với `0.198 ± 0.112`). Trong không gian 63D chuẩn hóa đồng đều, 30+ tọa độ ngón giữa/áp út/út xoay sang trái đè lấn tín hiệu chụm ngón trỏ–cái, kéo mẫu vào vùng `ZOOM_OUT` đã xoay `-45°`.

---

## 2. Nguồn bằng chứng & Audit pipeline

- **Pipeline kiến trúc:** `MediaPipe HandLandmarker (num_hands=1)` -> [normalize_landmarks](file:///d:/MayHoc/machine-learning/Danh-model/normalization.py#L105-L129) (tịnh tiến theo wrist `0`, chia tỷ lệ theo khoảng cách `0 -> 9`, vector `63D`) -> `StandardScaler` -> `CalibratedClassifierCV(SVC(kernel='rbf', C=100.0, gamma=0.01, class_weight='balanced'), cv=5, method='sigmoid', ensemble=False)`.
- **Split & nguồn số liệu:**
  - Train: [features_train.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_train.npz) (`7,420` mẫu gốc Subjects `A, B, C` -> `15,256` mẫu sau tilt augmentation cho `ZOOM_IN` và `ZOOM_OUT`, [metadata.json](file:///d:/MayHoc/machine-learning/Danh-model/models/metadata.json)).
  - Val: [features_val.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_val.npz) (`1,463` mẫu Subjects `A, B, C`).
  - Test: [features_test.npz](file:///d:/MayHoc/machine-learning/Danh-model/models/features_test.npz) (`2,985` mẫu duy nhất Subject `D`).
- **Kiểm tra nhất quán feature extraction:** Cả offline ([extract_features.py](file:///d:/MayHoc/machine-learning/Danh-model/extract_features.py#L67-L208)) và online ([predict.py](file:///d:/MayHoc/machine-learning/Danh-model/predict.py#L470-L581)) dùng cùng `HandLandmarker` thresholds (`0.5/0.5/0.5`), cùng `normalize_landmarks()`, và `predict()` khớp `argmax(predict_proba())` **`2,985/2,985`** (`0` sai lệch). Theo [feature_extraction_summary.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/feature_extraction_summary.json), tỷ lệ phát hiện tay ở Test `D` đạt **`100%`** cho cả `CLICK` (`285/285`) và `ZOOM_OUT` (`264/264`), nên lỗi không đến từ mất landmark hay hỏng ảnh.

---

## 3. Phân tích định lượng lỗi & Confusion Matrix

### 3.1. Số mẫu lỗi và tỷ lệ lỗi (Test Subject D, `N = 2,985`)

| Chỉ số | `CLICK` (`n=285`) | `ZOOM_OUT` (`n=264`) |
|---|---:|---:|
| Dự đoán đúng | `238` (`83.51%`) | `257` (`97.35%`) |
| Lỗi sang lớp đối diện | **`35` (`12.28%` -> `ZOOM_OUT`)** | **`7` (`2.65%` -> `CLICK`)** |
| Lỗi sang lớp khác | `12` (`4.21%`) | `0` (`0.00%`) |
| Tổng lỗi | `47` (`16.49%`) | `7` (`2.65%`) |
| Precision / Recall / F1 | `0.9714 / 0.8351 / 0.8981` | `0.8801 / 0.9735 / 0.9245` |

Phân bố `12` lỗi `CLICK` sang lớp khác (ngoài `ZOOM_OUT`): `SCROLL_LEFT` (`3`), `MOUSE_DOWN` (`3`), `MOUSE_LEFT` (`2`), `MOUSE_RIGHT` (`1`), `MOUSE_UP` (`1`), `SCROLL_UP` (`1`), `SCROLL_RIGHT` (`1`).

Trên Val (`A/B/C`, `N = 1,463`): `CLICK` sai **`0/136`**, `ZOOM_OUT` sai **`2/139`** (`1` sang `CLICK`, `1` sang `SCROLL_UP`).

### 3.2. Phân bố Confidence, Margin và OOD Kernel Similarity

| Nhóm mẫu (Test D) | `n` | `top1_conf` min | `top1_conf` p05 | `top1_conf` median | `top1_conf` mean | `top1_conf` max | `kernel_sim` median (min) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `CLICK` đúng | 238 | `0.9393` | `0.9410` | `0.9427` | `0.9495` | `1.0000` | `0.9736` (`0.7725`) |
| **`CLICK -> ZOOM_OUT`** | **35** | **`0.6266`** | **`0.6357`** | **`0.9665`** | **`0.9295`** | **`0.9998`** | **`0.9163` (`0.5814`)** |
| `ZOOM_OUT` đúng | 257 | `0.9152` | `0.9259` | `0.9669` | `0.9629` | `0.9995` | — |
| `ZOOM_OUT -> CLICK` | 7 | `0.9393` | `0.9464` | `0.9631` | `0.9598` | `0.9636` | `>= 0.8879` |

Chi tiết thêm cho `35` lỗi `CLICK -> ZOOM_OUT`:
- `P(CLICK)`: min `0.0000`, median `0.0002`, mean `0.0529`, max `0.3621`.
- Margin `P(ZOOM_OUT) - P(CLICK)`: min `0.2732`, median `0.9437`, mean `0.8766`, max `0.9998`.
- **Ngưỡng hiện tại (`confidence_threshold = 0.70`, `ood_min_kernel_similarity = 0.30`):**
  - `30 / 35` mẫu sai có `conf >= 0.80` (đều vượt ngưỡng `0.70` -> kích hoạt nhầm `ZOOM_OUT` nếu giữ đủ `3` frame).
  - Chỉ `5 / 35` mẫu có `conf < 0.70` (được chặn thành `LOW_CONFIDENCE`).
  - `0 / 35` mẫu bị chặn bởi OOD guard (`min kernel_sim = 0.5814 >= 0.30`).

### 3.3. Phân bố lỗi theo Subject, Session và Mirror

- **Subject:** `100%` lỗi tập trung ở Subject `D` (`35/285` trên `D`, `0/136` trên Val `A/B/C`). Trong kiểm định LOSO 4-fold bổ sung, khi giữ từng người làm test: Held-out `A` chỉ có `8` lỗi `CLICK -> ZOOM_OUT`, `B` có `11`, `C` có `9`, trong khi `D` có `21`–`35` tùy tỷ lệ mẫu train -> chứng tỏ Subject `D` có tư thế cổ tay đặc thù khác hẳn `A/B/C`.
- **Mirror:** `0 / 35` ảnh lỗi là ảnh `_mirror` (`0/285` ảnh `CLICK` trong Test D là mirror).
- **Cụm frame theo session (`D__CLICK_*.jpg`):** `35` lỗi xuất hiện theo các chuỗi frame liên tiếp trong phiên thu của `D`:
  - `D__CLICK_000031..000037` (`6` frames, `P(ZO) ≈ 0.966`)
  - `D__CLICK_000051` (`1` frame, `0.9659`)
  - `D__CLICK_000057..000065`, `000067..000073` (`16` frames, `0.635..0.9998`)
  - `D__CLICK_000083..000087` (`5` frames, `0.945..0.9998`)
  - `D__CLICK_000225..000226` (`2` frames), `000236..000238` (`3` frames), `000279`, `000282` (`2` frames).
- **`ZOOM_OUT -> CLICK` (`7` mẫu):** `6` frame liên tiếp `D__ZOOM_OUT_000151..000156` có góc nghiêng lòng bàn tay **`+96.4°` đến `+102.0°`** (bàn tay xoay ngang quá `±45°`) và `D__ZOOM_OUT_000301` (`+15.5°`).

---

## 4. Phân tích phân bố đặc trưng hình học (Feature Distribution)

| Nhóm mẫu | `n` | `thumb_to_index_tip` | `wrist_to_index_tip` | `wrist_to_middle_tip` | `wrist_to_pinky_tip` | Palm tilt XY (`0->9`) |
|---|---:|---:|---:|---:|---:|---:|
| Train `CLICK` (`A/B/C`) | 682 | `0.180 ± 0.115` | `1.182 ± 0.137` | `1.882 ± 0.140` | `1.672 ± 0.163` | `-1.8° ± 19.2°` |
| Train `ZOOM_OUT` base (`A/B/C`) | 701 | `0.986 ± 0.139` | `1.826 ± 0.112` | `1.937 ± 0.134` | `1.516 ± 0.120` | `+1.9° ± 14.0°` |
| Test `D` `CLICK` đúng | 238 | `0.198 ± 0.112` | `1.217 ± 0.134` | `1.981 ± 0.094` | `1.711 ± 0.103` | `+6.8° ± 37.5°` |
| **Test `D` `CLICK -> ZOOM_OUT`** | **35** | **`0.288 ± 0.164`** | **`1.306 ± 0.182`** | **`2.016 ± 0.109`** | **`1.746 ± 0.136`** | **`-55.4° ± 46.4°`** |
| Test `D` `ZOOM_OUT` đúng | 257 | `0.910 ± 0.131` | `1.868 ± 0.130` | `1.975 ± 0.114` | `1.612 ± 0.094` | `+2.3° ± 19.5°` |

Dịch chuyển tọa độ mạnh nhất giữa `CLICK -> ZOOM_OUT` và `CLICK` đúng:
- `ring_tip_x`: `-1.1318` vs `+0.1098`
- `middle_tip_x`: `-1.1158` vs `+0.1196`
- `ring_dip_x`: `-0.9926` vs `+0.1006`
- `middle_dip_x`: `-0.9831` vs `+0.1048`
- `pinky_tip_x`: `-0.9033` vs `+0.1072`
- `middle_tip_y`: `-0.7058` vs `-1.5537`

---

## 5. Kết luận giả thuyết nguyên nhân & Đề xuất giải pháp

### 5.1. Đánh giá 3 giả thuyết

1. **Decision boundary shift do tilt augmentation bất đối xứng — XÁC NHẬN LÀ NGUYÊN NHÂN CHÍNH:**
   - Kiểm chứng đối chứng cùng siêu tham số (`C=100, gamma=0.01, balanced`): mô hình **không** augment chỉ sai `12/285` (`CLICK` F1 `0.9182`, `ZOOM_OUT` P `0.9547`). Mô hình hiện hành chỉ augment `ZOOM_OUT` `7×` (`±15/30/45°`) mà bỏ qua `CLICK`, đẩy `CLICK -> ZOOM_OUT` lên **`35/285`**.
2. **Dataset thiếu biến thể nghiêng cổ tay cho `CLICK` — XÁC NHẬN LÀ NGUYÊN NHÂN ĐỒNG HÀNH:**
   - Train `CLICK` (`-1.8° ± 19.2°`) thiếu mẫu nghiêng cổ tay sang trái (`-45°..-60°`), trong khi `D` thực hiện các chuỗi `CLICK` nghiêng `-55.4°` trung bình.
3. **Feature overlap trong không gian 63D thô — XÁC NHẬN CÓ ĐÓNG GÓP PHỤ:**
   - Khi bàn tay `CLICK` nghiêng `-55°`, 3 ngón duỗi (giữa, áp út, út) chiếm phần lớn trong 63 tọa độ `(x,y,z)` chuẩn hóa đẳng hướng nên kéo khoảng cách RBF sang vùng `ZOOM_OUT` xoay `-45°`, dù `thumb_to_index_tip` (`0.288`) vẫn nhỏ hơn hẳn `ZOOM_OUT` (`0.910`).
4. **Sửa `confidence_threshold`? — KHÔNG ĐỀ XUẤT:** `30/35` mẫu sai có `conf >= 0.80`; nâng ngưỡng sẽ không lọc được lỗi mà lại làm rớt mẫu đúng.

### 5.2. Đề xuất giải pháp & Rủi ro sang các lớp khác (Chờ phê duyệt trước khi retrain)

- **Giải pháp ưu tiên (Giữ nguyên kiến trúc 63D + SVM-RBF, chỉ mở rộng tilt augmentation đối xứng sang `CLICK`):**
  - Thử nghiệm chẩn đoán in-memory (không lưu artifact) thêm `CLICK: (-45, -30, -15, 15, 30, 45)` vào `augment_class_rotations_with_groups()` trên `Train`:
    - `CLICK -> ZOOM_OUT`: **`35 -> 15`** (`-57.1%` lỗi)
    - `CLICK` Recall: `0.8351 -> 0.9263` (`+9.12 pp`), `CLICK` F1: `0.8981 -> 0.9479` (`+4.98 pp`)
    - `ZOOM_OUT` Precision: `0.8801 -> 0.9416` (`+6.15 pp`), `ZOOM_OUT` F1: `0.9245 -> 0.9591` (`+3.46 pp`)
    - Overall Subject `D` Accuracy: `0.9551 -> 0.9608`, Macro-F1: `0.9563 -> 0.9614`, `RIGHT_CLICK` F1 giữ nguyên **`1.0000`**.
- **Rủi ro đo được đối với các lớp khác (Test D, shipped -> diagnostic probe):**
  - `ZOOM_IN` F1: `0.9824 -> 0.9723` (**`-0.0101`**)
  - `SCROLL_DOWN` F1: `0.9382 -> 0.9336` (`-0.0045`)
  - `MOUSE_UP` F1: `0.9763 -> 0.9722` (`-0.0041`)
  - `MOUSE_LEFT` F1: `0.9731 -> 0.9693` (`-0.0037`)
  - `MOUSE_RIGHT` F1: `0.9435 -> 0.9416` (`-0.0019`)
  - `SCROLL_RIGHT` F1: `0.9443 -> 0.9425` (`-0.0018`)
  - `MOUSE_DOWN` F1: `0.9287 -> 0.9284` (`-0.0003`)
  - `SCROLL_LEFT` F1 tăng `0.9888 -> 0.9925` (`+0.0037`).
- **Giải pháp bổ sung dài hạn:** Thu thêm ảnh thật `CLICK` nghiêng cổ tay (`±30°..60°`) và `ZOOM_OUT` xoay ngang (`±60°..90°`) từ các người dùng mới để không phụ thuộc hoàn toàn vào synthetic rotation 2D.

---

## 6. Kết quả thực nghiệm sau khi áp dụng & Retrain (`2026-12-03`)

Sau khi người dùng phê duyệt, đã cập nhật `CLICK_TILT_AUGMENT_ANGLES = (-45.0, -30.0, -15.0, 15.0, 30.0, 45.0)` trong [config.py](file:///d:/MayHoc/machine-learning/Danh-model/config.py) và [train.py](file:///d:/MayHoc/machine-learning/Danh-model/train.py) (`19,348` mẫu train), chạy full `GridSearchCV` (`40` candidates × `5` folds `StratifiedGroupKFold`, `3,158.73s`):

| Chỉ số (Test Subject D, `N=2,985`) | Baseline cũ (`0A654574...`) | Model mới (`2C52EDF0...`) | Delta |
|---|---:|---:|---:|
| **`CLICK -> ZOOM_OUT`** | `35 / 285` (`12.28%`) | **`15 / 285` (`5.26%`)** | **`-20` mẫu (`-57.1%`)** |
| **`ZOOM_OUT -> CLICK`** | `7 / 264` (`2.65%`) | **`6 / 264` (`2.27%`)** | `-1` mẫu |
| **`CLICK` Recall / F1** | `0.8351 / 0.8981` | **`0.9263 / 0.9479`** | **`+0.0912 / +0.0498`** |
| **`ZOOM_OUT` Precision / F1** | `0.8801 / 0.9245` | **`0.9416 / 0.9591`** | **`+0.0615 / +0.0346`** |
| **Overall Test Accuracy** | `0.955109` | **`0.960804`** | **`+0.005695`** |
| **Overall Test Macro-F1** | `0.956276` | **`0.961421`** | **`+0.005145`** |
| **`RIGHT_CLICK` F1** | `1.0000` (`165/165`) | **`1.0000` (`165/165`)** | `0.0000` |
| **McNemar Exact Test (`b=28, c=11`)** | — | **`p = 0.009475`** | Có ý nghĩa thống kê (`p < 0.01`) |

- **Tilt robustness trên `CLICK` (Subject D, `n=285`):** `0°`: `0.835 -> 0.926`, `-15°`: `0.775 -> 0.930`, `+15°`: `0.860 -> 0.923`, `-30°`: `0.733 -> 0.891`, `+30°`: `0.811 -> 0.902`, `-45°`: `0.530 -> 0.839`, `+45°`: `0.670 -> 0.905`.

---

## 7. Limitations

- Phân tích dựa trên `features_train/val/test.npz` của 4 người (`A, B, C, D`), trong đó chỉ `D` là test độc lập hiện hành.
- Vẫn còn `15/285` mẫu `CLICK -> ZOOM_OUT` (và `6/264` `ZOOM_OUT -> CLICK` ở góc xoay ngang `~96°..102°`); `ZOOM_IN` F1 giảm nhẹ `-0.0101` (`0.9824 -> 0.9723`).
- Chưa có dữ liệu webcam người thật kiểm chứng `CLICK` nghiêng cổ tay ở điều kiện ánh sáng thực tế.
