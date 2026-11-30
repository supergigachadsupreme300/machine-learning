# PHASE 10.3 — QA-A03 WINDOWS UNICODE FIX REPORT

**Finding:** `QA-A03` (Medium)  
**Scope Note:** Root `machine-learning/split_dataset.py` (authored by `Le Vu Duc`) was left untouched per user constraint (`chỉ thực hiện trên Danh-model`). Implemented cleanly inside `Danh-model/split_dataset.py`.  
**Status:** **IMPLEMENTED & VERIFIED IN `Danh-model/split_dataset.py`** *(root `split_dataset.py` remains UNMODIFIED / OPEN for owner handoff)*

---

## 1. Root Cause Addressed

On default Windows consoles (`cp1252`), printing Vietnamese progress lines such as `"Đã xác nhận 11 gesture:"` or `"Hoàn thành! Ảnh gốc trong raw vẫn được giữ nguyên."` without `PYTHONIOENCODING=utf-8` raised `UnicodeEncodeError: 'charmap' codec can't encode character '\u0110'`.

---

## 2. Minimal Solution Implemented (`Danh-model/split_dataset.py`)

- **`_configure_safe_stdio()`:** Called only inside CLI `main()`, reconfigures `sys.stdout` and `sys.stderr` to `utf-8` with `errors="replace"` whenever non-UTF (or sets `errors="replace"`), without modifying global OS/user environment variables and wrapped against `AttributeError`/`ValueError`/`OSError` for custom wrapped streams.
- **`_safe_print()`:** Catches `UnicodeEncodeError` if a non-reconfigurable legacy `cp1252` stream is used directly, degrading unencodable glyphs cleanly with `errors="replace"`.
- **Pre-creation Validation (`validate_and_plan_split`):** Performs all input checks (`raw_dir`, ratio sum, 4 members, 11 matching classes, minimum sample counts `>= 2` across `A/B/C`, and existing-output check) **before** creating any directory inside `output_dir`, guaranteeing failed runs create zero partial splits.
- **Preserved Split Rules:** Subject A/B/C 85/15 split (`TRAIN_RATIO = 0.85`, `VAL_RATIO = 0.15`, `RANDOM_SEED = 42`), Subject D 100% isolated Test set, `<member>__<filename>` prefixes unchanged.

---

## 3. Verification (`Danh-model/tests/test_phase10_dataset_workflow.py`)

- `test_phase10_split_cli_unicode_encodings_and_no_env_workaround[cp1252]`: **PASSED** (exit `0`, zero `UnicodeEncodeError`).
- `test_phase10_split_cli_unicode_encodings_and_no_env_workaround[utf-8]`: **PASSED** (exit `0`, exact Vietnamese strings preserved in stdout).
- `test_phase10_split_cli_unicode_encodings_and_no_env_workaround[None]`: **PASSED** (`PYTHONIOENCODING` unset from subprocess env -> default Windows execution exits `0` cleanly).
- `test_phase10_stream_encode_error_fallback_prints_without_partial_split`: **PASSED** (strict `cp1252` custom stream without `.reconfigure()` completes `88/22/22` split cleanly).
- `test_phase10_failed_validation_creates_zero_partial_output`: **PASSED** (validation failure exits `2` before creating `output_dir`).
