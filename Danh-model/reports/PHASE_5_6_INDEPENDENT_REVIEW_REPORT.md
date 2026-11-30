# PHASE 5.6 — INDEPENDENT REVIEW REPORT (FINAL QUALITY GATE)

- **Ngày giờ thực hiện:** 2026-11-26 00:09 (+07:00)
- **Git HEAD trước & sau:** `37a0de521090d719530c1af5b6c38c9b67851834`
- **Git diff ngoài `Danh-model/`:** Rỗng (`0` thay đổi tại `Quy-model/`, `data/`, `machine_learning/`, `functions/`)

---

## 1. Kiểm tra 10 tiêu chí Independent Review

| STT | Tiêu chí rà soát | Trạng thái | Bằng chứng độc lập |
|:---:|:---|:---:|:---|
| 1 | **Root cause đã được xử lý chưa?** | **ĐẠT** | `BUG-13`: `format_json_for_stream()` xử lý encode-safe cho mọi encoding console/pipe; `BUG-14`: `validate_param_grid()` + `set_params(**best_params)` thay thế hardcode 3 khóa; `BUG-15`: `validate_training_class_coverage()` chặn thiếu lớp trước `GridSearchCV` + tách `allow_subset_classes`; `OBS-01/02/04`: validate `feature_dim`, `parser.error` exit 2, và `extraction_manifest.json` chống stale cache. |
| 2 | **Có còn silent failure không?** | **ĐẠT** | Thiếu lớp, sai `feature_dim`, grid rỗng/lỗi, cache aborted/stale/thiếu manifest, metadata thiếu/lệch `sklearn` `major.minor`, tham số CLI sai miền, dataset lớp rỗng/thừa đều bị từ chối với exception/exit code rõ ràng. |
| 3 | **Có làm ảnh hưởng 12 bug cũ không?** | **ĐẠT** | 56/56 tests của `BUG-01..BUG-12` tiếp tục PASS 100% dưới `PYTHONIOENCODING=cp1252` với `0` warnings. |
| 4 | **Có thay đổi behavior của prediction không?** | **ĐẠT** | Kiểm chứng độc lập trên production artifact (`best_svm_pipeline.joblib`): Val `0.992355`, Test `0.939707`, ảnh thật `CLICK` tại đường dẫn Unicode cho `status='OK'`, `label='CLICK'`, `confidence=0.9897`. |
| 5 | **Có làm sai metadata không?** | **ĐẠT** | `metadata.json` gốc bất biến; `train_and_tune()` kiểm tra đối chiếu `fitted_class_ids == trained_class_ids` sau fit và ghi `num_classes`, `trained_class_ids`, `trained_classes`, `subset_mode` chính xác. |
| 6 | **Có thể sử dụng stale cache không?** | **ĐẠT** | Không khi chạy mặc định/production (`verify_cache=True`): `verify_feature_cache_manifest()` bắt buộc có `extraction_manifest.json`, `status=='completed'`, khớp `cache_sha256`, `dataset_fingerprint`, `config_fingerprint` và metadata nhúng trong `.npz`. |
| 7 | **Có thay đổi artifacts production không?** | **ĐẠT** | Toàn bộ 11 artifacts/reports production giữ nguyên SHA-256 tuyệt đối so với baseline Phase 0. |
| 8 | **Có sửa file ngoài phạm vi không?** | **ĐẠT** | `git diff --stat` rỗng; `git status -s -u` chỉ chứa các file trong `Danh-model/`. |
| 9 | **Test có thực sự tái hiện lỗi gốc không?** | **ĐẠT** | Phase 5.0 đã tái hiện đầy đủ `UnicodeEncodeError` (`cp1252`), `KeyError: 'svm__estimator__gamma'`, và model 10 lớp metadata 11 lớp trước khi sửa; các regression test Phase 5.1–5.4 kiểm tra chính xác các nhánh lỗi đó. |
| 10 | **Có thể tái lập kết quả trên môi trường được pin không?** | **ĐẠT** | `requirements.txt` khớp 8/8 package cài đặt (`importlib.metadata`), `pip check` sạch. |

---

## 2. Bảng tổng kết trạng thái toàn bộ Findings

| ID | Severity | Status | Regression Test | Evidence |
|:---|:---|:---|:---|:---|
| **BUG-01..12** | Original (Critical/High/Medium) | **FIXED & VERIFIED** | 56 tests (`test_phase1..3`) | `PHASE_4_DANH_MODEL_INDEPENDENT_REVIEW_REPORT.md` & Phase 5.5 rerun `56/56 PASS` |
| **BUG-13** | P0 (High) | **FIXED & VERIFIED** | `test_phase5_1_unicode_cli.py` (5) + `test_bug03_predict_cli_handles_unicode_path` | `PYTHONIOENCODING=cp1252`: `6/6 PASS`, real `CLICK` Unicode CLI `exit 0` |
| **BUG-14** | P1 (Medium) | **FIXED & VERIFIED** | `test_phase5_2_training_grid.py` (12) | Hỗ trợ partial/single-key grid; reject empty/invalid grid trước fit |
| **BUG-15** | P1 (Medium) | **FIXED & VERIFIED** | `test_phase5_3_class_integrity.py` (6) | Fail-fast thiếu lớp ID `0/5/10` trước `GridSearchCV.fit`; hỗ trợ explicit `allow_subset_classes` |
| **OBS-01** | Observation (Low) | **FIXED & VERIFIED** | `test_obs01_feature_dimension_validation` (3) | Từ chối `62` & `64` features tại `load_features()`, chấp nhận `63` |
| **OBS-02** | Observation (Low) | **FIXED & VERIFIED** | `test_phase5_4_observations.py` (8 cases) | `--max-failure-rate 1.5 / -0.1 / nan / inf / abc` trả exit `2`, không traceback |
| **OBS-03** | Observation (Info) | **DEFERRED — APPROVAL REQUIRED** | `scratch/obs03_compare.py` (read-only) | Đối chiếu định lượng: `CAL` sửa `2/654` & `3/1161` mismatch `predict` vs `argmax`, chờ duyệt retrain |
| **OBS-04** | Observation (High) | **FIXED & VERIFIED** | `test_obs04_manifest_verifies_fresh_cache_and_rejects_stale_or_aborted` | `extraction_manifest.json` chặn cache aborted, dataset/config drift, hash mismatch, thiếu manifest |

---

## 3. Lưu ý chuyển giao & Đề xuất phê duyệt cuối (OBS-03)

1. Toàn bộ lỗi **BUG-01 đến BUG-15** và **OBS-01, OBS-02, OBS-04** đã đạt **FIXED & VERIFIED** với **90/90 tests PASS** dưới `cp1252`.
2. **OBS-03 (`DEFERRED — APPROVAL REQUIRED`):**
   - Production artifacts hiện tại (`models/best_svm_pipeline.joblib`, `models/features_*.npz`) được giữ nguyên bản để tuân thủ chính sách bảo toàn.
   - Do chưa có `extraction_manifest.json` cho các `.npz` tạo từ 14:59 và `best_svm_pipeline.joblib` dùng `SVC(probability=True)` cũ, nếu muốn nâng cấp đồng bộ production model lên pipeline `CalibratedClassifierCV` + sinh manifest hợp lệ cho lần train tiếp theo, **cần người dùng phê duyệt riêng** quy trình 4 bước trong `PHASE_5_4_OBSERVATIONS_ASSESSMENT_REPORT.md` (chạy `extract_features.py` → `train.py` → `evaluate.py --split val/test` → `pytest`).
