# PHASE 9.3 — QA-A01 CLI ERROR HANDLING REPORT

**Finding ID:** `QA-A01`  
**Severity:** Low (CLI Operational Error Handling)  
**Target Files:** `machine-learning/Danh-model/predict.py`, `machine-learning/Danh-model/camera_test.py`  
**Ownership:** `Danh-model/` (Authorized Scope)  
**Status:** **FIXED & VERIFIED**

---

## 1. Root Cause Analysis

Both `Danh-model/predict.py:main()` and `Danh-model/camera_test.py:main()` already caught CLI flag `ValueError` via `parser.error(str(exc))` (exiting cleanly with code `2` without a Python traceback), matching the module's CLI convention (`test_phase5_4_observations.py`, `test_phase6_realtime.py`, `test_phase7_virtual_mouse.py`).

However, downstream operational calls were unguarded:
- `predict.py:516-522` invoked `read_image_bgr(args.image_path)` and `GesturePredictor(...)` outside `try...except`, leaking raw tracebacks on `FileNotFoundError`, `IsADirectoryError`, `CorruptImageError`, `OSError`, or `RuntimeError`.
- `camera_test.py:263-269` invoked `run_camera_loop(...)` outside `try...except`, leaking a raw traceback when the requested webcam index could not be opened (`RuntimeError`).

---

## 2. Applied Minimal Fix

- **`Danh-model/predict.py`:**
  - Imported `CorruptImageError` alongside `read_image_bgr`.
  - Wrapped `read_image_bgr(...)` and `GesturePredictor(...)` execution inside `try...except (FileNotFoundError, IsADirectoryError, CorruptImageError, ValueError, OSError, RuntimeError) as exc: parser.error(str(exc))`.
- **`Danh-model/camera_test.py`:**
  - Wrapped `run_camera_loop(...)` inside `try...except (ValueError, OSError, RuntimeError) as exc: parser.error(str(exc))`.

Library/API exceptions (`read_image_bgr`, `GesturePredictor`, `run_camera_loop`) remain completely intact when imported programmatically, and unexpected programming exceptions (e.g., `TypeError`, `KeyError`, `AttributeError`) are NOT swallowed.

---

## 3. Regression Verification

Added in `Danh-model/tests/test_phase9_safety_and_cli.py`:
- `test_qa_a01_predict_cli_missing_file_clean_exit_2` (Vietnamese missing path -> exit code `2`, `"Traceback"` absent, `"error:"` and `"not found"` present in stderr) — **passed**.
- `test_qa_a01_predict_cli_directory_path_clean_exit_2` -> exit code `2`, zero traceback — **passed**.
- `test_qa_a01_predict_cli_corrupt_image_clean_exit_2` -> exit code `2`, zero traceback — **passed**.
- `test_qa_a01_camera_cli_unavailable_index_clean_exit_2` (`--camera 99 --no-window --max-frames 1`) -> exit code `2`, `"cannot open webcam"` in stderr, zero traceback — **passed**.
- Existing `predict.py` valid inference & Unicode CLI tests (`test_phase1_critical.py`, `test_phase5_1_unicode_cli.py`) — all **passed**.
