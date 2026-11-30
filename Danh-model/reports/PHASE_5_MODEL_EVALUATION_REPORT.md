> **SUPERSEDED (historical snapshot as of prior 11-class / earlier QA cycle).** Current authoritative state (2026-11-30, 12 classes including `RIGHT_CLICK`, `best_svm_pipeline.joblib` SHA-256 `0a65457419156ecaa6138fb85fd304b03b3989751f6c4d9ce3f02c9285bf367d`): see `PHASE20_LOW_INFO_CLOSURE_REPORT.md` and `PHASE21_RIGHT_CLICK_ACCEPTANCE_REPORT.md`.

# PHASE 5 — MODEL EVALUATION REPORT

- **Ngày giờ lập báo cáo:** 2026-11-25 22:55 (+07:00)
- **Mô hình đánh giá:** `Danh-model/models/best_svm_pipeline.joblib` (`Pipeline(StandardScaler -> SVC[kernel='rbf', C=100.0, gamma='scale', class_weight=None])`)
- **Dữ liệu kiểm chứng:**
  - Validation: `Danh-model/models/features_val.npz` (`654` mẫu, subjects `A, B, C`)
  - Test (độc lập): `Danh-model/models/features_test.npz` (`1.161` mẫu, subject `D` — chưa từng xuất hiện trong Train/Val)

---

## A. Executive Summary

Quá trình đánh giá toàn diện mô hình SVM RBF trên cả tập **Validation (A, B, C)** và tập **Test độc lập (Member D)** đã hoàn tất:

- **Validation (`654` mẫu):** Accuracy = **99,24%**, Macro Precision = **0,9934**, Macro Recall = **0,9932**, Macro F1 = **0,9932**, Weighted F1 = **0,9924** (chỉ 5/654 mẫu sai).
- **Test độc lập (`1.161` mẫu — Member D):** Accuracy = **93,97%**, Macro Precision = **0,9415**, Macro Recall = **0,9383**, Macro F1 = **0,9368**, Weighted F1 = **0,9385** (1.091/1.161 mẫu đúng).
- **Thời gian & tài nguyên:**
  - Thời gian huấn luyện: GridSearchCV 200 fits = **91,10s**; Final fit trên Train = **0,6136s**.
  - Độ trễ suy luận SVM đơn mẫu: p50 = **0,25 ms**, p95 = **0,43 ms**, p99 = **0,64 ms** (Test).
  - Độ trễ đầu-cuối ước tính (MediaPipe ~20–28 ms + SVM ~0,25 ms): **~20,3–28,3 ms/frame** (~35–49 FPS), đáp ứng tốt webcam thời gian thực.
  - Kích thước mô hình: **0,4427 MB** (`464.229 bytes`, `686` support vectors).

---

## B. Scope

Phạm vi đánh giá Phase 5 bao gồm:
1. Tổng hợp đầy đủ các chỉ số bắt buộc trên Validation và Test: Accuracy, Macro/Weighted Precision, Recall, F1-score, Classification Report, Confusion Matrix.
2. Đo lường Training Time, Inference Latency (p50, p95, p99) và Model Size.
3. Phân tích chuyên sâu: lớp tốt nhất, lớp nhầm lẫn nhiều nhất, cặp cử chỉ dễ nhầm, mức độ mất cân bằng dữ liệu, khả năng chạy real-time và khả năng tổng quát hóa sang người dùng mới (Member D).

---

## C. Evidence

### 1. Bảng so sánh chỉ số tổng hợp (Validation vs Test)

| Chỉ số đánh giá | Validation (A, B, C — 654 mẫu) | Test độc lập (D — 1.161 mẫu) | Chênh lệch (Val → Test) |
|:---|:---:|:---:|:---:|
| **Accuracy** | **99,24%** (0,992355) | **93,97%** (0,939707) | -5,27% |
| **Macro Precision** | **0,9934** (0,993354) | **0,9415** (0,941477) | -0,0519 |
| **Macro Recall** | **0,9932** (0,993175) | **0,9383** (0,938348) | -0,0548 |
| **Macro F1-score** | **0,9932** (0,993187) | **0,9368** (0,936757) | -0,0564 |
| **Weighted F1-score** | **0,9924** (0,992354) | **0,9385** (0,938486) | -0,0539 |
| **Batch Inference Time** | 0,0499s (654 mẫu) | 0,0727s (1.161 mẫu) | — |
| **SVM Single-Sample Latency** | p50: 0,2496 ms / p95: 0,6081 ms | p50: 0,2500 ms / p95: 0,4315 ms | ~0,25 ms |
| **Model Size** | 0,4427 MB (464.229 bytes) | 0,4427 MB (464.229 bytes) | — |
| **GridSearchCV / Final Fit Time** | 91,0952s / 0,6136s | — | — |

### 2. Classification Report chi tiết trên tập Test (Member D — 1.161 mẫu)

Nguồn: `Danh-model/reports/classification_report_test.txt` & `evaluation_test.json`

| Lớp cử chỉ | Precision | Recall | F1-score | Support |
|:---|:---:|:---:|:---:|:---:|
| `CLICK` | 0,9918 | 0,9680 | 0,9798 | 125 |
| `MOUSE_DOWN` | 0,9367 | 0,9250 | 0,9308 | 80 |
| `MOUSE_LEFT` | 0,9725 | 0,9725 | 0,9725 | 109 |
| `MOUSE_RIGHT` | 1,0000 | 0,8393 | 0,9126 | 112 |
| `MOUSE_UP` | 0,9481 | 0,7157 | **0,8156** | 102 |
| `SCROLL_DOWN` | 0,9271 | 0,9570 | 0,9418 | 93 |
| `SCROLL_LEFT` | 0,9913 | 1,0000 | **0,9956** | 114 |
| `SCROLL_RIGHT` | 0,8403 | 0,9901 | 0,9091 | 101 |
| `SCROLL_UP` | 0,8833 | 0,9907 | 0,9339 | 107 |
| `ZOOM_IN` | 0,8833 | 0,9636 | 0,9217 | 110 |
| `ZOOM_OUT` | 0,9818 | 1,0000 | 0,9908 | 108 |

### 3. Tệp bằng chứng trực quan & số liệu

- `Danh-model/reports/evaluation_val.json` & `classification_report_val.txt` & `confusion_matrix_val.png`
- `Danh-model/reports/evaluation_test.json` & `classification_report_test.txt` & `confusion_matrix_test.png`

---

## D. Findings (Phân tích chuyên sâu 6 câu hỏi bắt buộc)

1. **Lớp nào nhận diện tốt nhất?**
   - Trên Validation: **6/11 lớp** đạt F1 tuyệt đối `1,0000` (`CLICK`, `MOUSE_DOWN`, `MOUSE_LEFT`, `SCROLL_DOWN`, `SCROLL_UP`, `ZOOM_OUT`).
   - Trên Test (Member D): **`SCROLL_LEFT`** (F1 = **0,9956**, Recall `100%`), **`ZOOM_OUT`** (F1 = **0,9908**, Recall `100%`), **`CLICK`** (F1 = **0,9798**), và **`MOUSE_LEFT`** (F1 = **0,9725**). Đây đều là các tư thế có hình học khớp ngón tách biệt rõ rệt và ít bị che khuất.

2. **Lớp nào thường bị nhầm lẫn?**
   - **`MOUSE_UP`** có kết quả thấp nhất trên Test: Recall chỉ đạt **71,57%** (73/102 đúng, F1 = **0,8156**).
   - **`MOUSE_RIGHT`** có Recall giảm còn **83,93%** (94/112 đúng, F1 = **0,9126**), kéo Precision của **`SCROLL_RIGHT`** xuống **0,8403**.

3. **Các cặp cử chỉ nào có hình dạng gần giống nhau (Error Analysis từ Confusion Matrix Test)?**
   - **`MOUSE_RIGHT` → `SCROLL_RIGHT` (18 mẫu nhầm):** Cả hai đều hướng ngang sang phải; khác biệt duy nhất là giơ 1 ngón trỏ vs 2 ngón (trỏ + giữa). Khi nhìn từ góc nghiêng hoặc ngón giữa của Member D chưa khép sát hoàn toàn, vector landmarks gần trùng khớp.
   - **`MOUSE_UP` → `SCROLL_UP` (14 mẫu nhầm):** Tương tự cặp `RIGHT`, chỉ khác biệt 1 ngón vs 2 ngón hướng lên.
   - **`MOUSE_UP` ↔ `ZOOM_IN` (14 mẫu `MOUSE_UP` → `ZOOM_IN` và 4 mẫu `ZOOM_IN` → `MOUSE_UP`):** Khi ngón trỏ của `MOUSE_UP` bị phối cảnh rút ngắn (foreshortening) hoặc hơi gập, cấu hình khớp tiến sát về nắm tay (`ZOOM_IN`).
   - **`MOUSE_DOWN` ↔ `SCROLL_DOWN` (6 mẫu `MOUSE_DOWN` → `SCROLL_DOWN` và 4 mẫu ngược lại):** Cùng nhóm cử chỉ chúc xuống (1 ngón vs 2 ngón).

4. **Dataset có mất cân bằng không?**
   - Ở tập ảnh gốc Train (4.662 ảnh): phân bố gần như đều (~419–430 ảnh/lớp).
   - Sau khi MediaPipe trích xuất (3.841 mẫu hợp lệ): tồn tại **mất cân bằng nhẹ** (tỷ lệ max/min $\approx 1,47:1$, thấp nhất `MOUSE_DOWN` 280 mẫu, cao nhất `ZOOM_OUT` 413 mẫu). Trên tập Test (Member D), `MOUSE_DOWN` có 80 mẫu và `SCROLL_DOWN` có 93 mẫu, nhưng cả hai vẫn đạt F1 trên `0,93`. Việc `class_weight=None` và `balanced` cho kết quả CV như nhau (`0,9868`) chứng tỏ độ lệch này không làm suy giảm mô hình.

5. **Mô hình có đủ nhanh để chạy webcam real-time không?**
   - **Đạt chuẩn real-time.** Độ trễ suy luận thuần SVM ở mức sub-millisecond (**p50 = 0,25 ms**, **p95 = 0,43 ms**). Tổng độ trễ toàn pipeline (MediaPipe HandLandmarker ~20–28 ms/ảnh + chuẩn hóa + SVM ~0,25 ms) vào khoảng **20–28 ms/frame**, tương ứng **~35–49 FPS** trên CPU.

6. **Mô hình có tổng quát hóa tốt trên người tham gia chưa xuất hiện trong Train không?**
   - **Tổng quát hóa tốt.** Dù không có bất kỳ ảnh nào của Member D trong Train/Val, mô hình vẫn đạt **93,97% Accuracy** và **0,9368 Macro-F1** trên 1.161 mẫu của D. Phép chuẩn hóa tọa độ theo cổ tay (Translation) và khoảng cách khớp 0→9 (Scale) đã giúp mô hình ổn định trước khác biệt kích thước tay của người dùng mới.

---

## E. Risk Assessment

1. **Rủi ro nhầm lẫn giữa `MOUSE_UP` / `MOUSE_RIGHT` với `SCROLL_UP` / `SCROLL_RIGHT` và `ZOOM_IN` khi điều khiển chuột thực tế:**
   - Khi triển khai Virtual Mouse ở Phase 6–7, việc nhầm `MOUSE_UP` sang `ZOOM_IN` (13,7% trên D) hoặc `MOUSE_RIGHT` sang `SCROLL_RIGHT` (16,1% trên D) có thể gây thao tác cuộn/zoom ngoài ý muốn.
   - *Biện pháp kiểm soát:* Áp dụng `confidence_threshold >= 0.70`, `GestureSmoother` (`stable_frames >= 3`) ở Phase 6 và cơ chế `cooldown` + `debounce` ở Phase 7.
2. **Rủi ro rơi landmarks ở cử chỉ hướng xuống (`MOUSE_DOWN`, `SCROLL_DOWN`):**
   - Tỷ lệ phát hiện của MediaPipe ở hai lớp này thấp hơn các lớp khác (78,4%–83,8% trên D, 65%–66% trên Train). Khi người dùng thực hiện ngoài thực tế, cần giữ bàn tay nằm gọn trong khung hình webcam và đủ sáng.

---

## F. Changes

- **Tạo mới:** `Danh-model/reports/PHASE_5_MODEL_EVALUATION_REPORT.md`
- **Bảo toàn nguyên vẹn:** Không sửa/ghi đè `best_svm_pipeline.joblib`, `features_*.npz`, `metadata.json`, `evaluation_val.json`, `evaluation_test.json`, `data/`, hoặc `Quy-model/`.

---

## G. Verification

- Đối chiếu trực tiếp số liệu từ [evaluation_val.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/evaluation_val.json), [evaluation_test.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/evaluation_test.json), [classification_report_val.txt](file:///d:/MayHoc/machine-learning/Danh-model/reports/classification_report_val.txt), [classification_report_test.txt](file:///d:/MayHoc/machine-learning/Danh-model/reports/classification_report_test.txt), [metadata.json](file:///d:/MayHoc/machine-learning/Danh-model/models/metadata.json) và [feature_extraction_summary.json](file:///d:/MayHoc/machine-learning/Danh-model/reports/feature_extraction_summary.json).

---

## H. Next Steps

Tùy theo ưu tiên của người dùng, có hai hướng bước tiếp theo rõ ràng:
1. **Tiếp tục lộ trình QA Bug Fix & Hardening:** Chuyển sang **PHASE 2 — ROBUSTNESS FIX** (`BUG-05`, `BUG-07`, `BUG-08`, `BUG-09`, `BUG-10`) → **PHASE 3** (`BUG-06`, `BUG-12`) → **PHASE 4** (Independent Review) trước khi tích hợp chuột ảo.
2. **Hoặc chuyển sang PHASE 6 — REAL-TIME RECOGNITION:** Chạy thử nghiệm `Danh-model/camera_test.py` ở chế độ hiển thị webcam trực tiếp (không điều khiển chuột).

---

## I. Approval Required

Xin vui lòng xác nhận hoàn thành **PHASE 5 — MODEL EVALUATION** và chỉ định hướng tiếp theo (**PHASE 2 QA Robustness Fix** hoặc **PHASE 6 Real-Time Recognition**).
