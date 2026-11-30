# PHASE 0 — DANH-MODEL INSPECTION REPORT

- **Ngày giờ thực hiện:** 2026-11-25 22:47 (+07:00)
- **Git Branch:** `master...origin/master`
- **Git HEAD trước inspection:** `37a0de521090d719530c1af5b6c38c9b67851834` (`Merge pull request #4 from supergigachadsupreme300/feat/database-dataset`)
- **Git HEAD sau inspection:** `37a0de521090d719530c1af5b6c38c9b67851834` (không thay đổi)
- **Git Status:** `?? Danh-model/` (các thư mục `data/`, `Quy-model/`, `machine_learning/`, `functions/` sạch, không có thay đổi)
- **File mã nguồn đã sửa:** `0` (Read-Only Inspection)

---

## 1. Cấu trúc hiện tại của `Danh-model`

```text
D:\MayHoc\machine-learning\Danh-model\
├── config.py
├── dataset.py
├── normalization.py
├── extract_features.py
├── train.py
├── evaluate.py
├── predict.py
├── camera_test.py
├── README.md
├── models\
│   ├── .gitkeep
│   ├── best_svm_pipeline.joblib      (464.229 bytes)
│   ├── classes.json                  (182 bytes)
│   ├── features_train.npz            (869.306 bytes)
│   ├── features_val.npz              (149.908 bytes)
│   ├── features_test.npz             (262.804 bytes)
│   └── metadata.json                 (1.040 bytes)
└── reports\
    ├── .gitkeep
    ├── classification_report_test.txt
    ├── classification_report_val.txt
    ├── confusion_matrix_test.png
    ├── confusion_matrix_val.png
    ├── cv_results.csv
    ├── evaluation_test.json
    ├── evaluation_val.json
    ├── feature_extraction_summary.json
    └── tuning_summary.json
```

**Trạng thái test hiện có:**
- `Danh-model/` hiện có **0** file test tự động (`tests/` chưa tồn tại).
- `machine_learning/tests/test_data.py` chỉ là stub `assert False` của template gốc (ngoài phạm vi `Danh-model/`, không đụng vào).

---

## 2. Baseline Artifacts & SHA-256 Checksums (Bảo toàn nguyên vẹn)

### 2.1. `Danh-model/models/`

| File | Kích thước (bytes) | SHA-256 | Ghi chú |
|:---|---:|:---|:---|
| `best_svm_pipeline.joblib` | 464.229 | `6B93196F226328D8CB7D977DBA67D7D27E906839FA502F66B1A9C40C2757DAC2` | `classes_ = [0..10]` (`int64`), `sklearn 1.9.1` |
| `classes.json` | 182 | `8422F1B8D4E6CB4F5C06FA13F9E8E891DDC40B2F3DFBE1E062721C386AA872AA` | 11 lớp chuẩn |
| `features_train.npz` | 869.306 | `8BAFF924E921227981778B490CE44D50036995CAC588E2A8B76E88482812304B` | `X=(3841, 63)`, `y=(3841,)`, subjects `A,B,C` |
| `features_val.npz` | 149.908 | `B31C47B4AB477C221EEDE86B2A5FA584B8AD17A4BEAB66AE1147E02098538249` | `X=(654, 63)`, `y=(654,)`, subjects `A,B,C` |
| `features_test.npz` | 262.804 | `88D80D3BE962B10AEE7BDE7204E4A2E94D674DADB811A8220A39BE6F78509193` | `X=(1161, 63)`, `y=(1161,)`, subject `D` |
| `metadata.json` | 1.040 | `F46DC2058953890C21F2C8F9012929FAC343E7154E50705B9BC8B487A0507B6C` | `val_acc=0.992355`, `val_macro_f1=0.993187` |

### 2.2. `Danh-model/reports/` (Evaluation & Feature Reports gốc)

| File | Kích thước (bytes) | SHA-256 |
|:---|---:|:---|
| `evaluation_test.json` | 4.129 | `E5950737220CCCD0BFF83CD64E5A86A81F1FD05EAC5683C71D55C4672394C5DE` |
| `evaluation_val.json` | 3.861 | `9F095107D31C0AEAB722F53064D0A710A297A69CAA0C72F783D7D84519D6F1FA` |
| `feature_extraction_summary.json` | 4.104 | `EB0AEC39FFA487200BA376CAB629F5026D7B7B65137FB8ADD50169459E3D8807` |
| `tuning_summary.json` | 3.524 | `9DB469297B56479F232CBCE8887C2AFFDD996E5DC30C9D94677FE3C1FB92D02E` |
| `cv_results.csv` | 17.260 | `72C7A354B27F033256AC5978B5B988F42B2875A94C54EE02B4625CB8DB7B8445` |

---

## 3. Kết quả xác minh 12 BUG trên source code hiện tại

| BUG ID | Mức độ | Trạng thái xác minh | File & Function bị ảnh hưởng | Nguyên nhân gốc xác minh từ source code |
|:---|:---|:---|:---|:---|
| **BUG-01** | Critical | **XÁC NHẬN** | `predict.py`: `GesturePredictor.predict_bgr` (L146–149)<br>`evaluate.py`: `main` (L141–147) | `raw_label = self.classes[best_idx]` dùng trực tiếp vị trí cột xác suất `argmax(probs)` thay vì ánh xạ qua `class_id = int(self.pipeline.classes_[best_idx])`. Nếu model thiếu 1 lớp (ví dụ thiếu ID 5), mọi lớp phía sau bị lệch nhãn âm thầm. |
| **BUG-02** | Critical | **XÁC NHẬN** | `predict.py`: `GesturePredictor.__init__` (L96–102) | Không kiểm tra tính hợp lệ/kiểu dữ liệu của `classes.json`, không kiểm tra thuộc tính `classes_` và `predict_proba` của `pipeline`, không kiểm tra từng phần tử trong `pipeline.classes_` có nằm trong `0 <= cid < len(self.classes)`, không kiểm tra `classes.json` khớp `CLASSES`/`metadata.json`, và fallback âm thầm sang `CLASSES` nếu thiếu `classes.json`. |
| **BUG-03** | Critical | **XÁC NHẬN** | `extract_features.py`: `extract_split_features` (L81)<br>`predict.py`: `main` (L186) | Dùng `cv2.imread(str(path))` vốn lỗi trên Windows khi đường dẫn/tên file chứa ký tự Unicode (tiếng Việt có dấu), trả về `None` khiến `extract_features.py` tưởng ảnh corrupt và `predict.py` báo `FileNotFoundError`. |
| **BUG-04** | Critical | **XÁC NHẬN** | `extract_features.py`: `extract_split_features` (L71–131) | Ảnh không phát hiện bàn tay chỉ cộng dồn `failed` và `continue` âm thầm; không phân tách nguyên nhân (`no_hand_detected`, `corrupt_image`, `read_error`), không lưu danh sách file lỗi, không có tỷ lệ thất bại từng lớp và không có ngưỡng cảnh báo/dừng khi tỷ lệ lỗi vượt mức cho phép. |
| **BUG-05** | Medium | **XÁC NHẬN** | `extract_features.py`: `extract_split_features` (L74, L84, L127) | `corrupt_files` được thu thập ở dòng 84 nhưng report JSON ở dòng 127 chỉ ghi `"corrupt_images": len(corrupt_files)`, làm mất toàn bộ danh sách đường dẫn và nguyên nhân lỗi. |
| **BUG-06** | Medium | **XÁC NHẬN** | `train.py`: `main` (L86–90, L122–129) | Sử dụng `SVC(probability=True)` phát sinh `FutureWarning` trên `scikit-learn 1.9.1` (sẽ bỏ ở 1.11, khuyến nghị `CalibratedClassifierCV(SVC(), ensemble=False)`). |
| **BUG-07** | High | **XÁC NHẬN** | `evaluate.py`: `main` (L125–131) | Không kiểm tra `X.shape[0] == 0`, không kiểm tra `len(X) == len(y_true)`, không kiểm tra `X.ndim == 2` và `X.shape[1] == FEATURE_DIM`, cũng không kiểm tra tính đồng nhất lớp trước `model.predict(X)`, khiến sklearn ném lỗi nội bộ khó hiểu. |
| **BUG-08** | Medium | **XÁC NHẬN** | `predict.py`: `main` (L178–190), `GesturePredictor.__init__` (L88, L103), `GestureSmoother.__init__` (L53)<br>`camera_test.py`: `main` (L44–64)<br>`train.py`: `main` (L57–68) | `--threshold` không kiểm tra miền `[0.0, 1.0]` hoặc `NaN`/`Inf`; `--smooth` không kiểm tra `>= 1` mà bị `max(1, stable_frames)` sửa âm thầm trong `GestureSmoother.__init__`; `--camera` không kiểm tra `>= 0`; `--cv-folds` không kiểm tra `>= 2`. |
| **BUG-09** | High | **XÁC NHẬN** | `normalization.py`: `landmarks_to_array` (L11–23), `normalize_landmarks` (L26–42) | `np.ndarray` đi thẳng vào `.reshape(21, 3)` cho phép mảng hình dạng `(7, 9)` hoặc `(63,)` lọt qua hoặc ném lỗi NumPy thô; `Sequence` không kiểm tra từng phần tử có đủ 3 tọa độ `(x, y, z)` hợp lệ (hoặc chứa `NaN`/`Inf`), dẫn tới hành vi validation bất nhất giữa `ndarray` và `Sequence`. |
| **BUG-10** | Medium | **XÁC NHẬN** | `predict.py`: `GestureSmoother` (L49–77)<br>`camera_test.py`: `main` (L81, L90) | `_last_stable` là state chết (chỉ gán, không bao giờ đọc); docstring ghi sai *"above threshold"* dù class không kiểm tra confidence và không mô tả semantics sau khi đã đạt ngưỡng `N` frame (hiện đang phát nhãn liên tục mỗi frame khi chuỗi giữ nguyên). |
| **BUG-11** | Critical | **XÁC NHẬN** | `dataset.py`: `load_split_samples` (L28–59) | Không kiểm tra thư mục lớp rỗng (`0` ảnh hợp lệ), không phát hiện thư mục lớp thừa ngoài `CLASSES`, không phát hiện file ảnh nằm sai chỗ hoặc file không hợp lệ trong thư mục lớp, dẫn đến chấp nhận âm thầm dataset thiếu/thừa dữ liệu. |
| **BUG-12** | Medium | **XÁC NHẬN** | `Danh-model/` (thiếu `requirements.txt`)<br>`predict.py`, `evaluate.py` (không kiểm tra `metadata.json` / version `sklearn`) | Chưa có `Danh-model/requirements.txt` độc lập; khi nạp model không đọc `metadata.json` để kiểm tra `sklearn_version`, `feature_dim`, `classes` nhằm cảnh báo hoặc chặn sai khác môi trường. |

---

## 4. Phân tích phụ thuộc giữa các lỗi (Bug Dependencies)

1. **BUG-01 ↔ BUG-02 ↔ BUG-12 (Chuỗi an toàn Artifact & Inference):**
   - Ánh xạ nhãn an toàn qua `pipeline.classes_[best_idx]` (BUG-01) chỉ tin cậy được nếu `classes_`, `classes.json` và `metadata.json` đã được xác thực đồng bộ về nội dung, kiểu, miền ID và version `scikit-learn` ngay khi load (BUG-02 & BUG-12).
2. **BUG-03 ↔ BUG-04 ↔ BUG-05 ↔ BUG-11 (Chuỗi toàn vẹn Dữ liệu & Trích xuất):**
   - Đọc đường dẫn Unicode bằng `np.fromfile + cv2.imdecode` (BUG-03) giúp phân biệt đúng **file không đọc được/IO error** với **ảnh corrupt** (BUG-05) và **không nhận diện được bàn tay** (BUG-04), sau khi `dataset.py` đã chặn thư mục rỗng/lớp thừa/file lỗi (BUG-11).
3. **BUG-07 ↔ BUG-01 ↔ BUG-12 (Chuỗi đánh giá):**
   - `evaluate.py` cần xác thực artifact (BUG-02/12) và kiểm tra split không rỗng, khớp số lượng mẫu/chiều đặc trưng (BUG-07), đồng thời truyền `labels` chuẩn vào `classification_report` nếu có lớp bị thiếu.
4. **BUG-08 ↔ BUG-09 ↔ BUG-10 (Chuỗi kiểm soát đầu vào & Smoother):**
   - Bỏ ép kiểu âm thầm `max(1, stable_frames)` (BUG-08) gắn trực tiếp với chuẩn hóa hành vi & semantics của `GestureSmoother` (BUG-10).

---

## 5. Đề xuất xử lý rủi ro & bảo toàn dữ liệu trước khi sửa

1. **Tuyệt đối không chạy `train.py` hay `extract_features.py` trên dataset thật trong quá trình FIX:** Toàn bộ test dùng thư mục tạm (`tmp_path` / `tempfile`), ảnh synthetic tạo bằng OpenCV/NumPy, và model SVM mini huấn luyện trên fixture.
2. **Bảo toàn 100% `models/` và `reports/` gốc:** Đối chiếu lại SHA-256 ở mục 2 ở cuối Phase 4 để chứng minh không một byte nào của artifacts gốc bị ghi đè.
3. **Đề xuất semantics cho BUG-10 (`GestureSmoother`):**
   - Hiện `camera_test.py` cần hiển thị nhãn ổn định liên tục theo thời gian thực khi người dùng giữ nguyên tư thế tay (`stable_label` dùng cho UI display và giữ trạng thái).
   - Thiết kế chuẩn hóa rõ: `GestureSmoother` giữ vai trò **Continuous State Stabilizer** (duy trì phát nhãn `label` trên mọi frame kể từ frame thứ `N` liên tiếp, reset khi gặp `None` hoặc đổi nhãn), bổ sung thuộc tính công khai `last_stable` và `run_count` (xóa dead state), từ chối `stable_frames < 1` bằng `ValueError`, và cập nhật docstring chuẩn xác (tách bạch khái niệm *state stabilization* với *event emission* dành cho Phase Virtual Mouse sau này).

---

## 6. Kế hoạch triển khai các Phase tiếp theo

- **PHASE 1 — CRITICAL BUG FIX:** Sửa BUG-01, BUG-02, BUG-03, BUG-04, BUG-11 (`dataset.py`, `extract_features.py`, `predict.py`, `config.py`, `evaluate.py` phần label mapping) + viết unit/regression tests trong `Danh-model/tests/`.
- **PHASE 2 — ROBUSTNESS FIX:** Sửa BUG-05, BUG-07, BUG-08, BUG-09, BUG-10 (`normalization.py`, `extract_features.py`, `evaluate.py`, `predict.py`, `camera_test.py`, `train.py`) + mở rộng regression tests.
- **PHASE 3 — DEPENDENCY & REPRODUCIBILITY:** Xử lý BUG-06 (`CalibratedClassifierCV` / deprecation handling & đánh giá thử nghiệm trên synthetic fixture) và BUG-12 (`Danh-model/requirements.txt` + kiểm tra version trong `metadata.json` khi load artifact) + test tái lập.
- **PHASE 4 — INDEPENDENT REVIEW:** Rà soát 10 tiêu chí review độc lập, đối chiếu `git diff`, chạy toàn bộ bộ regression tests, xác minh SHA-256 artifacts gốc không đổi, tổng hợp bảng Verdict BUG-01..BUG-12.

---

**Phase tiếp theo:** **PHASE 1 — CRITICAL BUG FIX** (BUG-01, BUG-02, BUG-03, BUG-04, BUG-11).
Vui lòng xác nhận báo cáo inspection Phase 0 để bắt đầu triển khai Phase 1.
