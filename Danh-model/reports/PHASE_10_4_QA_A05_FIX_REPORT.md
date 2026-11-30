# PHASE 10.4 — QA-A05 CLEAN OVERWRITE REFUSAL REPORT

**Finding:** `QA-A05` (Low)  
**Scope Note:** Root `machine-learning/split_dataset.py` left untouched; implemented inside `Danh-model/split_dataset.py`.  
**Status:** **IMPLEMENTED & VERIFIED IN `Danh-model/split_dataset.py`** *(root `split_dataset.py` remains UNMODIFIED / OPEN for owner handoff)*

---

## 1. Behavior Implemented (`Danh-model/split_dataset.py`)

- `validate_and_plan_split()` inspects `output_dir.rglob("*")` for any existing file and raises `FileExistsError` **before** any `mkdir` or `shutil.copy2`.
- `main()` catches `(FileExistsError, FileNotFoundError, ValueError, OSError)` and emits `parser.error(str(exc))` — matching `Danh-model` CLI convention (exit code `2`, clear error message on `stderr`, zero Python traceback).
- Unexpected programming errors (`TypeError`, `KeyError`, etc.) are not swallowed.

---

## 2. Verification (`Danh-model/tests/test_phase10_dataset_workflow.py`)

- `test_phase10_split_clean_overwrite_refusal_preserves_hashes`: **PASSED**
  1. First run creates 132 synthetic split files (`exit 0`), SHA-256 recorded for every output file.
  2. Second run on same `output_dir` under `cp1252` refuses cleanly (`returncode == 2`, `"Traceback"` absent, `"error:"` in `stderr`).
  3. Full output directory SHA-256 map matches before/after bit-for-bit (`132` files, 0 additions, 0 modifications, 0 deletions).
