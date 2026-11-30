# PHASE 3 — DANH-MODEL REPRODUCIBILITY REPORT

- **Ngày giờ thực hiện:** 2026-11-25 23:01 (+07:00)
- **Git HEAD trước fix:** `37a0de521090d719530c1af5b6c38c9b67851834`
- **Git HEAD sau fix:** `37a0de521090d719530c1af5b6c38c9b67851834` (không commit, không thay đổi lịch sử)
- **Git Status:** `?? Danh-model/`
- **Phạm vi Bug xử lý:** `BUG-06`, `BUG-12`

---

## 1. File đã sửa & tạo mới trong Phase 3

- Tạo mới:
  - `Danh-model/requirements.txt`
  - `Danh-model/tests/test_phase3_reproducibility.py` (5 regression tests)
- Sửa:
  - `Danh-model/config.py` (cập nhật `SVM_PARAM_GRID` sang prefix `svm__estimator__*` và thêm `CALIBRATION_CV_FOLDS = 5`)
  - `Danh-model/train.py` (chuyển sang `CalibratedClassifierCV(SVC(kernel='rbf'), method='sigmoid', cv=5, ensemble=False)`, hàm `build_svm_pipeline`, `get_support_vector_count`, `train_and_tune`)
  - `Danh-model/predict.py` (chính sách kiểm tra `metadata.json` bắt buộc mặc định + kiểm tra tương thích `sklearn_version`)
  - `Danh-model/evaluate.py` (tích hợp `require_metadata` và `allow_version_mismatch`)
  - `Danh-model/README.md` (hướng dẫn cài đặt độc lập & chính sách xử lý model từ môi trường khác)
  - `Danh-model/tests/test_phase1_critical.py`, `test_phase2_robustness.py` (đồng bộ fixture tạo `metadata.json` & dùng `CalibratedClassifierCV` để không phát sinh cảnh báo deprecation)

---

## 2. Chi tiết khắc phục từng Bug

### BUG-06 — SVC Deprecation trên `scikit-learn 1.9.1` (`config.py`, `train.py`)
- **Nguyên nhân gốc:** `SVC(probability=True)` bị deprecated từ `scikit-learn 1.9` (sẽ gỡ bỏ ở `1.11`), phát sinh hàng loạt `FutureWarning`.
- **Cách sửa:**
  - Thay `SVC(kernel="rbf", probability=True)` trong `train.py` bằng:
    `CalibratedClassifierCV(estimator=SVC(kernel="rbf", random_state=seed), method="sigmoid", cv=5, ensemble=False)`.
  - Cập nhật `SVM_PARAM_GRID` trong `config.py` thành `svm__estimator__C`, `svm__estimator__gamma`, `svm__estimator__class_weight`.
  - Cập nhật `get_support_vector_count()` để hỗ trợ cả `CalibratedClassifierCV` và model cũ `SVC(probability=True)`.
- **Đánh giá tác động & kết quả thử nghiệm trên fixture:**
  - Trên synthetic fixture (11 lớp, `GridSearchCV` 2-fold): **0 `FutureWarning`**, `predict_proba` tổng bằng `1.0`, độ chính xác `100%`, `n_support_vectors_total > 0`, thời gian fit toàn bộ `train_and_tune` + `GridSearchCV` trên mini fixture nằm trong vài giây.
  - **Lưu ý quan trọng:** Do quy tắc bảo toàn không chạy `train.py` trên dataset thật khi chưa được duyệt, các chỉ số thực tế trên tập Train/Val/Test thật đối với cấu hình `CalibratedClassifierCV` **chưa được đo lại** và không tự suy diễn giữ nguyên số liệu cũ (đề xuất retrain kiểm chứng sau Phase 4).
  - Model gốc `best_svm_pipeline.joblib` vẫn tương thích hoàn toàn với `predict.py` và `evaluate.py`.

### BUG-12 — Independent `requirements.txt` & Version Validation (`requirements.txt`, `predict.py`, `evaluate.py`, `README.md`)
- **Nguyên nhân gốc:** Thiếu `requirements.txt` riêng cho `Danh-model`; khi load model không đọc `metadata.json` để xác thực `sklearn_version`.
- **Cách sửa:**
  - Tạo `Danh-model/requirements.txt` pin chính xác các gói đang dùng và đã kiểm chứng (`numpy==2.5.4`, `pandas==2.3.3`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `opencv-python==5.0.0.93`, `mediapipe==0.10.35`, `matplotlib==3.11.2`, `pytest==9.1.1`), ghi rõ `Python >=3.10,<3.15` (đã kiểm chứng trên `3.14.8`), không phụ thuộc module khác.
  - Bổ sung `_parse_version_tuple()`, `_validate_sklearn_version()` và cập nhật `_validate_metadata_if_present()` trong `predict.py`:
    - Mặc định `require_metadata=True`: từ chối nếu thiếu `metadata.json` hoặc thiếu `sklearn_version`.
    - Sai khác `major.minor` của `scikit-learn` (ví dụ `1.8.0` hoặc `2.0.0` so với `1.9.1`): **từ chối load (`ValueError`)** trừ khi truyền tường minh `allow_version_mismatch=True` (sẽ phát `UserWarning`).
    - Sai khác chỉ ở mức `patch` (cùng `major.minor`): phát `UserWarning` và cho phép load.
  - Tài liệu hóa trong `README.md` cách xử lý model từ môi trường khác (cài lại theo `requirements.txt` hoặc retrain trên môi trường đích).
- **Kiểm chứng:** 4 test case cho `requirements.txt`, thiếu metadata, lệch `major.minor`/`patch` `sklearn_version`, và load thật `best_svm_pipeline.joblib` + `metadata.json` gốc đều PASS.

---

## 3. Kết quả kiểm thử (Verification)

Lệnh đã chạy:
```bash
python -m pytest Danh-model/tests/ -v
```
Kết quả thực tế:
- **56 passed, 0 failed, 0 warnings** trong `25.94s` (`18` tests Phase 1 + `33` tests Phase 2 + `5` tests Phase 3).

---

## 4. Xác nhận bảo toàn Dataset & Artifacts gốc

- Không chạy `train.py` hay `extract_features.py` trên dataset thật.
- SHA-256 của toàn bộ `Danh-model/models/*` và `Danh-model/reports/evaluation_{val,test}.json` khớp 100% với baseline Phase 0.

---

## 5. Phase tiếp theo

**PHASE 4 — INDEPENDENT REVIEW:**
- Rà soát độc lập toàn bộ 10 tiêu chí review (nguyên nhân gốc, regression, silent failures, label mapping, dataset integrity, extraction traceability, artifact protection, requirements reproducibility, `git diff` scope, normalization & prediction semantics).
- Xuất `PHASE_4_DANH_MODEL_INDEPENDENT_REVIEW_REPORT.md` kèm bảng tổng kết Verdict chính thức cho `BUG-01` đến `BUG-12`.
