# PHASE 1 — DANH-MODEL CRITICAL BUG FIX REPORT

- **Ngày giờ thực hiện:** 2026-11-25 22:53 (+07:00)
- **Git HEAD trước fix:** `37a0de521090d719530c1af5b6c38c9b67851834`
- **Git HEAD sau fix:** `37a0de521090d719530c1af5b6c38c9b67851834` (không commit, không thay đổi lịch sử)
- **Git Status:** `?? Danh-model/` (ngoài `Danh-model/` không có file nào bị sửa)
- **Phạm vi Bug xử lý:** `BUG-01`, `BUG-02`, `BUG-03`, `BUG-04`, `BUG-11`

---

## 1. File đã sửa & tạo mới trong Phase 1

- Sửa:
  - `Danh-model/config.py`
  - `Danh-model/dataset.py`
  - `Danh-model/extract_features.py`
  - `Danh-model/predict.py`
  - `Danh-model/evaluate.py` (cố định tham số `labels` cho `classification_report`)
- Tạo mới:
  - `Danh-model/tests/test_phase1_critical.py` (18 regression tests)

---

## 2. Chi tiết khắc phục từng Bug

### BUG-01 — Label Mapping (`predict.py`, `evaluate.py`)
- **Nguyên nhân gốc:** `predict_bgr()` lấy trực tiếp `self.classes[best_idx]` với `best_idx = argmax(probs)`. Khi model chỉ chứa tập con của 11 lớp (ví dụ thiếu lớp ID 5), chỉ số cột xác suất bị lệch so với ID thật của lớp phía sau.
- **Cách sửa:** Tách hàm `_predict_from_features()` trong `predict.py`, tra cứu `class_id = int(self.pipeline.classes_[best_idx])`, sau đó mới ánh xạ `self.classes[class_id]`. Trong `evaluate.py`, truyền `labels=list(range(len(CLASSES)))` vào `classification_report()`.
- **Kiểm chứng:** 6 test case parametrized (đủ 11 lớp, thiếu ID 5 kiểm tra lớp 6 & 10, thiếu lớp đầu ID 0 kiểm tra lớp 1 & 10, thiếu lớp cuối ID 10) đều PASS.

### BUG-02 — Artifact Consistency (`predict.py`)
- **Nguyên nhân gốc:** `GesturePredictor.__init__` không kiểm tra sự tồn tại bắt buộc của `classes.json` (fallback âm thầm về `CLASSES`), không kiểm tra JSON hợp lệ, không kiểm tra nội dung/thứ tự `classes.json`, không kiểm tra `pipeline.classes_`, `predict_proba` hay `metadata.json`.
- **Cách sửa:** Bổ sung `_load_and_validate_classes()`, `_validate_pipeline()`, và `_validate_metadata_if_present()`. Nếu thiếu `classes.json`, JSON lỗi, lệch nội dung/thứ tự so với `CLASSES`, `pipeline.classes_` chứa kiểu không phải số nguyên/nằm ngoài `[0, len(classes)-1]`, model lỗi khi load, hoặc `metadata.json` lệch cấu hình, quá trình khởi tạo dừng ngay lập tức với ngoại lệ tường minh (`FileNotFoundError` / `ValueError` / `RuntimeError`).
- **Kiểm chứng:** 6 test case cho missing `classes.json`, invalid JSON, swapped `classes.json`, out-of-range/string `classes_`, corrupt `.joblib`, metadata mismatch đều PASS.

### BUG-03 — Unicode Path (`dataset.py`, `extract_features.py`, `predict.py`)
- **Nguyên nhân gốc:** `cv2.imread(str(path))` trên Windows thất bại (trả về `None`) khi đường dẫn hoặc tên file chứa ký tự Unicode có dấu tiếng Việt.
- **Cách sửa:** Tạo helper dùng chung `read_image_bgr(image_path)` trong `dataset.py` đọc raw bytes bằng `Path.read_bytes()` (hỗ trợ đầy đủ Unicode trên Windows) kết hợp `np.frombuffer(..., dtype=np.uint8)` và `cv2.imdecode(..., cv2.IMREAD_COLOR)`. Phân biệt rõ `FileNotFoundError` / `OSError` với `CorruptImageError` (file 0 byte hoặc giải mã thất bại). Áp dụng thống nhất ở cả `extract_features.py` và `predict.py`.
- **Kiểm chứng:** Test đọc ảnh, trích xuất feature trên thư mục và file tiếng Việt có dấu + khoảng trắng (`Thư mục cử chỉ có dấu/A__ảnh_cử_chỉ_tiếng_Việt_0.jpg`) và chạy CLI `predict.py` qua `subprocess` trên đường dẫn tiếng Việt đều PASS.

### BUG-04 — Feature Extraction Failure (`extract_features.py`, `config.py`)
- **Nguyên nhân gốc:** Ảnh không phát hiện bàn tay bị bỏ qua âm thầm, chỉ cộng biến đếm `failed`; không phân loại nguyên nhân, không lưu danh sách file lỗi, không có tỷ lệ thất bại từng lớp, không có ngưỡng cảnh báo/dừng.
- **Cách sửa:**
  - Phân tách thống kê từng lớp và từng split theo 4 nhóm: `failed_no_hand`, `failed_corrupt`, `failed_read_error`, `failed_other` kèm `failure_rate_pct`.
  - Ghi nhận danh sách `failed_files` (và `corrupt_files`) gồm `path`, `split`, `label`, `reason`, `detail` (giới hạn chi tiết JSON bởi `MAX_FAILED_FILE_DETAILS = 500` kèm cờ `truncated`).
  - Không bao giờ tạo vector giả cho ảnh lỗi.
  - Cấu hình ngưỡng trong `config.py` có giải thích căn cứ: `EXTRACTION_WARNING_FAILURE_RATE = 0.25` (cảnh báo khi vượt 25% — trên mức 20,53% đã quan sát ở tập val) và `DEFAULT_MAX_EXTRACTION_FAILURE_RATE = 0.50` (dừng với `RuntimeError` nếu vượt 50% hoặc phát hiện 0 mẫu hợp lệ).
- **Kiểm chứng:** Test giả lập đủ 3 nguyên nhân lỗi (`no_hand_detected`, `corrupt_image`, `read_error`), kiểm tra thống kê từng lớp, kiểm tra cảnh báo vượt 20% và `RuntimeError` khi vượt `max_failure_rate` đều PASS.

### BUG-11 — Dataset Integrity (`dataset.py`)
- **Nguyên nhân gốc:** `load_split_samples` không kiểm tra thư mục lớp rỗng (`0` ảnh), bỏ qua âm thầm thư mục lớp thừa ngoài `CLASSES`, và bỏ qua file lạ trong thư mục split/lớp.
- **Cách sửa:** Bổ sung `DatasetIntegrityReport` và `validate_split_integrity(split_name, split_root, strict=True)`. Chế độ `strict=True` (mặc định cho training/extraction) từ chối ngay khi thiếu lớp, lớp rỗng, có thư mục lớp thừa (ví dụ `NEUTRAL`), có file lạ trong split root hoặc file không phải ảnh hợp lệ trong thư mục lớp. Chế độ `strict=False` trả về báo cáo chi tiết mà không làm gián đoạn quá trình audit.
- **Kiểm chứng:** Test đầy đủ 11 lớp, thiếu lớp, lớp rỗng, lớp thừa (`NEUTRAL`), file không phải ảnh, kiểm tra `strict=False`, và kiểm tra read-only dataset thật `data/split/{train,val,test}` (`4662`, `823`, `1211` ảnh) đều PASS.

---

## 3. Kết quả kiểm thử (Verification)

Lệnh đã chạy:
```bash
python -m pytest Danh-model/tests/test_phase1_critical.py -v
```
Kết quả thực tế:
- **18 passed, 0 failed** trong `5.04s` (12 cảnh báo `FutureWarning` từ `SVC(probability=True)` thuộc phạm vi BUG-06 sẽ xử lý ở Phase 3).

---

## 4. Xác nhận bảo toàn Dataset & Artifacts gốc

- Không chạy `train.py` hay `extract_features.py` trên dataset thật.
- SHA-256 của toàn bộ artifacts trong `Danh-model/models/` giữ nguyên 100% so với Phase 0:
  - `best_svm_pipeline.joblib`: `6B93196F226328D8CB7D977DBA67D7D27E906839FA502F66B1A9C40C2757DAC2`
  - `classes.json`: `8422F1B8D4E6CB4F5C06FA13F9E8E891DDC40B2F3DFBE1E062721C386AA872AA`
  - `metadata.json`: `F46DC2058953890C21F2C8F9012929FAC343E7154E50705B9BC8B487A0507B6C`
  - `features_train.npz`: `8BAFF924E921227981778B490CE44D50036995CAC588E2A8B76E88482812304B`
  - `features_val.npz`: `B31C47B4AB477C221EEDE86B2A5FA584B8AD17A4BEAB66AE1147E02098538249`
  - `features_test.npz`: `88D80D3BE962B10AEE7BDE7204E4A2E94D674DADB811A8220A39BE6F78509193`

---

## 5. Các vấn đề còn tồn tại & Phase tiếp theo

Các bug thuộc Phase 2 và Phase 3 vẫn đang chờ xử lý theo lộ trình:
- **Phase 2 (Robustness Fix):** `BUG-05` (bảo đảm contract & test báo cáo file corrupt đầy đủ trên JSON output thực tế), `BUG-07` (`evaluate.py` kiểm tra split rỗng & lệch mẫu), `BUG-08` (validation tham số CLI), `BUG-09` (validation nhất quán trong `normalization.py`), `BUG-10` (xóa dead state & chuẩn hóa semantics/docstring của `GestureSmoother`).
- **Phase 3 (Dependency & Reproducibility):** `BUG-06` (`SVC(probability=True)` deprecation) & `BUG-12` (`requirements.txt` + kiểm tra version trong `metadata.json`).

**Phase tiếp theo:** **PHASE 2 — ROBUSTNESS FIX** (`BUG-05`, `BUG-07`, `BUG-08`, `BUG-09`, `BUG-10`).
