# PHASE 5.5 — REGRESSION VERIFICATION REPORT

- **Ngày giờ thực hiện:** 2026-11-26 00:08 (+07:00)
- **Git HEAD:** `37a0de521090d719530c1af5b6c38c9b67851834`
- **Điều kiện môi trường chạy:** Windows 64-bit, Python `3.14.8`, `PYTHONIOENCODING=cp1252` (tái hiện đúng cấu hình console Windows gây lỗi trước đó)

---

## 1. Kết quả các hạng mục kiểm thử

| Hạng mục kiểm tra | Lệnh thực thi | Kết quả thực tế |
|:---|:---|:---|
| **Syntax Compilation** | `python -m py_compile Danh-model/*.py` (8 files) | **PASS** (Exit code `0`) |
| **Dependency Integrity** | `python -m pip check` | **PASS** (`No broken requirements found.`) |
| **Module Imports** | Import toàn bộ 8 modules (`config`, `dataset`, `normalization`, `extract_features`, `train`, `evaluate`, `predict`, `camera_test`) | **PASS** (8/8 imported cleanly) |
| **Requirements Pin Match** | Đối chiếu `Danh-model/requirements.txt` với `importlib.metadata` | **PASS** (8/8 pinned versions khớp chính xác) |
| **Full Pytest Suite (dưới `cp1252`)** | `$env:PYTHONIOENCODING="cp1252"; python -m pytest Danh-model/tests/ -v` | **90 passed, 0 failed, 0 skipped, 0 warnings** (`57.03s`) |
| **Dataset Integrity (Read-only)** | `test_bug11_real_dataset_split_integrity_read_only` | **PASS** (`4.662 / 823 / 1.211` ảnh hợp lệ) |
| **Production Artifacts Load & Eval** | `test_bug12_existing_production_artifacts_load_cleanly` + `evaluate_split` vào temp dir | **PASS** (Val Acc `0.992355`, Test Acc `0.939707`) |
| **Git Diff ngoài phạm vi** | `git diff --stat` | **Rỗng (`0` thay đổi ngoài `Danh-model/`)** |

---

## 2. Phân bổ 90 Regression Tests

| Test Suite | Bug / Observation | Số tests | Kết quả |
|:---|:---|:---:|:---|
| `tests/test_phase1_critical.py` | `BUG-01`, `BUG-02`, `BUG-03`, `BUG-04`, `BUG-11` | 18 | **18 PASS** |
| `tests/test_phase2_robustness.py` | `BUG-05`, `BUG-07`, `BUG-08`, `BUG-09`, `BUG-10` | 33 | **33 PASS** |
| `tests/test_phase3_reproducibility.py` | `BUG-06`, `BUG-12` | 5 | **5 PASS** |
| `tests/test_phase5_1_unicode_cli.py` | `BUG-13` | 5 | **5 PASS** |
| `tests/test_phase5_2_training_grid.py` | `BUG-14` | 12 | **12 PASS** |
| `tests/test_phase5_3_class_integrity.py` | `BUG-15`, `OBS-01` | 9 | **9 PASS** |
| `tests/test_phase5_4_observations.py` | `OBS-02`, `OBS-04` | 8 | **8 PASS** |
| **Tổng cộng** | **BUG-01..15 + OBS-01,02,04** | **90** | **90 PASS / 0 FAIL** |

*Lưu ý:* Không có test nào bị xóa, skip hoặc nới lỏng assertion; test duy nhất fail ở báo cáo trước (`test_bug03_predict_cli_handles_unicode_path`) nay PASS dưới cả `cp1252` và `utf-8`.

---

## 3. Xác nhận bảo toàn & Phase tiếp theo

- Không chạy training thật trên dataset gốc.
- Toàn bộ SHA-256 của `models/*` và `reports/evaluation_*.json` giữ nguyên 100%.
- **Phase tiếp theo:** **PHASE 5.6 — INDEPENDENT REVIEW & FINAL SIGN-OFF**.
