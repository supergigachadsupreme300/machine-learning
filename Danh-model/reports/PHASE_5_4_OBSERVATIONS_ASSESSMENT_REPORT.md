# PHASE 5.4 — OBSERVATIONS ASSESSMENT & RESOLUTION REPORT

- **Ngày giờ thực hiện:** 2026-11-26 00:06 (+07:00)
- **Git HEAD trước & sau:** `37a0de521090d719530c1af5b6c38c9b67851834`
- **Phạm vi:** `OBS-01`, `OBS-02`, `OBS-03`, `OBS-04`

---

## 1. Tổng hợp đánh giá & quyết định từng Observation

| ID | Mức độ | Phân tích & Xử lý | Trạng thái |
|:---|:---|:---|:---|
| **OBS-01** | Low | `train.py:load_features()` đã bổ sung kiểm tra `X.ndim == 2`, `X.shape[1] == 63`, hữu hạn (`NaN`/`Inf`), `y` trong `[0, 10]`, và khớp `classes`. Đã test với 62, 63, 64 features. | **FIXED & VERIFIED** |
| **OBS-02** | Low | `extract_features.py:main()` đã bọc `_validate_failure_rate_arg(args.max_failure_rate)` bằng `parser.error(str(exc))` — trả exit code `2` sạch sẽ không traceback với `1.5`, `-0.1`, `nan`, `inf`, `abc`. | **FIXED & VERIFIED** |
| **OBS-03** | Info | Đã chạy đối chiếu định lượng giữa model production cũ `SVC(probability=True)` và pipeline mới `CalibratedClassifierCV(SVC, ensemble=False)` trong bộ nhớ (không ghi đè artifact gốc). Cần phê duyệt riêng trước khi retrain. | **DEFERRED — APPROVAL REQUIRED** |
| **OBS-04** | High | Đã triển khai `extraction_manifest.json` kèm `run_id`, `cache_sha256`, `dataset_fingerprint`, `config_fingerprint`, ghi `.npz` nguyên tử (`os.replace`) và từ chối cache cũ/aborted/thiếu manifest khi training (`verify_cache=True`). | **FIXED & VERIFIED** |

---

## 2. Chi tiết phân tích OBS-03 (Production Artifact Calibration)

### 2.1. Thực nghiệm đối chiếu (Read-Only, không ghi đè model gốc)
Chạy đối chiếu trên `features_train.npz` (3.841), `features_val.npz` (654) và `features_test.npz` (1.161):

| Chỉ số | Pipeline cũ (`SVC(probability=True)`) | Pipeline mới (`CalibratedClassifierCV`, `cv=5`, `ensemble=False`) |
|:---|:---:|:---:|
| **Val Accuracy / Macro-F1** (`predict()`) | `0.992355` / `0.993187` | `0.992355` / `0.993187` (0 khác biệt) |
| **Val `predict()` vs `argmax(predict_proba)`** | **2 / 654** lệch | **0 / 654** lệch (nhất quán 100%) |
| **Test Accuracy / Macro-F1** (`predict()`) | `0.939707` / `0.936757` | `0.938846` / `0.935914` (chênh 1 mẫu `MOUSE_LEFT`: `0.9725` vs `0.9633`) |
| **Test `predict()` vs `argmax(predict_proba)`** | **3 / 1.161** lệch | **0 / 1.161** lệch (nhất quán 100%) |
| **Mean max probability (Val / Test)** | `0.9701` / `0.9344` | `0.8327` / `0.8300` |
| **Số mẫu dưới ngưỡng `< 0.70` (Val / Test)** | `8` (1,2%) / `66` (5,7%) | `38` (5,8%) / `83` (7,1%) |
| **Thời gian fit trên Train** | `0.6136s` | `0.5955s` |

### 2.2. Nguyên nhân kỹ thuật
- `SVC(probability=True)` dùng biểu quyết One-vs-One (OvO) rời rạc cho `predict()`, nhưng dùng ghép cặp xác suất Wu-Lin-Weng cho `predict_proba()`. Ở vùng biên giữa `MOUSE_UP` và `SCROLL_UP` (Val idx 251, Test idx 470), xác suất ghép cặp thấp (`0.2817`, `0.2749`) nên `argmax(proba)` nghiêng sang `SCROLL_UP` dù `predict()` chọn `MOUSE_UP`.
- `CalibratedClassifierCV(..., method='sigmoid', ensemble=False)` hiệu chỉnh sigmoid OvR chuẩn và định nghĩa `predict() == classes_[argmax(predict_proba())]`, loại bỏ hoàn toàn bất đồng nhất (`0` mismatch). Tuy nhiên chuẩn hóa tổng xác suất từ 11 bộ sigmoid OvR khiến `mean_max_proba` giảm từ ~`0.97` xuống ~`0.83`, làm tỷ lệ từ chối `LOW_CONFIDENCE` tại ngưỡng `0.70` tăng từ `1,2% → 5,8%` trên Val.

### 2.3. Tác động đến điều khiển cử chỉ & Khuyến nghị
- `GesturePredictor` luôn sử dụng `predict_proba()` kết hợp `confidence_threshold=0.70`, nên các ca bất đồng nhất của model cũ (xác suất `0.27–0.48`) đều đã bị chặn dưới dạng `LOW_CONFIDENCE`, không gây kích hoạt nhầm hành động.
- **Khuyến nghị:** Chuyển sang `CalibratedClassifierCV` khi được phép retrain đồng bộ, **kèm hiệu chỉnh ngưỡng `DEFAULT_CONFIDENCE_THRESHOLD` trên Validation** (khảo sát `0.60–0.65` so với `0.70`) và chạy lại đánh giá đầy đủ trước khi bàn giao. **Không tự ý retrain khi chưa có phê duyệt.**

#### Quy trình Retrain & Verification đề xuất (chờ phê duyệt):
1. Chạy `python Danh-model/extract_features.py` để tạo `features_*.npz` mới kèm `extraction_manifest.json` đã ký provenance.
2. Chạy `python Danh-model/train.py` để huấn luyện `CalibratedClassifierCV` pipeline và cập nhật `best_svm_pipeline.joblib` + `metadata.json`.
3. Chạy `python Danh-model/evaluate.py --split val` và `--split test`, kiểm tra phân bố `predict_proba` trên Val để chốt ngưỡng `DEFAULT_CONFIDENCE_THRESHOLD`.
4. Chạy `python -m pytest Danh-model/tests/ -v` xác nhận toàn bộ test pass trên artifact mới.

---

## 3. Chi tiết triển khai OBS-02 & OBS-04

- **File đã sửa:** `Danh-model/config.py`, `Danh-model/dataset.py`, `Danh-model/extract_features.py`, `Danh-model/train.py`.
- **File test tạo mới:** `Danh-model/tests/test_phase5_4_observations.py` (9 test cases).
- **Cơ chế `OBS-04` (`extraction_manifest.json`):**
  - `extract_features.py` ghi trạng thái `"in_progress"` trước khi chạy split, ghi `.npz` nguyên tử qua `os.replace()` kèm `run_id`, `dataset_fingerprint`, `config_fingerprint`, sau đó cập nhật `"completed"` kèm `cache_sha256`. Nếu lỗi/abort, trạng thái cập nhật thành `"aborted"`.
  - `train.py` (`verify_feature_cache_manifest()`) kiểm tra bắt buộc manifest hợp lệ khi chạy mặc định/production (`verify_cache=True`), từ chối nếu thiếu manifest, trạng thái `!= "completed"`, hash cache sai khác, dataset thay đổi hoặc config thay đổi.
  - **Lưu ý bảo toàn:** Không xóa hay ghi đè `features_*.npz` cũ của production. Do các file `.npz` 14:59 chưa có `extraction_manifest.json`, chạy `train.py` production sẽ từ chối an toàn và yêu cầu chạy `extract_features.py` trước.

---

## 4. Kiểm thử thực tế Phase 5.4

- `python -m pytest Danh-model/tests/test_phase5_4_observations.py -v`: **9 passed, 0 failed** (`8.52s`).
- **Phase tiếp theo:** **PHASE 5.5 — FULL REGRESSION VERIFICATION**.
