# PHASE 10.5 — END-TO-END DATASET WORKFLOW TEST REPORT

**Test File:** `Danh-model/tests/test_phase10_dataset_workflow.py` (`test_phase10_end_to_end_collect_then_split_workflow`)  
**Workspace:** Isolated `tmp_path` synthetic fixtures only (0 real images touched, 0 webcam capture, 0 model training).  
**Status:** **PASSED (11/11 workflow tests passed)**

---

## Verified End-to-End Pipeline

1. **Multi-member synthetic collection (`collect_dataset.save_frame_image`):**
   - Collected `A: 4`, `B: 3`, `C: 3`, `D: 2` images per class across all **11** `CLASSES` (`132` images total under `raw/<member>/<LABEL>/`), plus `1` synthetic `NEUTRAL` frame per member routed to separate `neutral/<member>/NEUTRAL/` (`4` files).
2. **Splitter execution under `cp1252` (`split_dataset.py` CLI):**
   - Ran `python Danh-model/split_dataset.py --raw-dir ... --output-dir ...` with `PYTHONIOENCODING=cp1252` -> `returncode == 0`, zero encoding errors.
3. **Contract Assertions Passed:**
   - All 11 gesture classes present in `train`, `val`, `test`; `"NEUTRAL"` absent from `split/`.
   - Zero silent drops: all `132` raw dataset files accounted for (`8` train + `2` val + `2` test per class).
   - Ratio verified per class: `round(10 * 0.85) = 8` train / `2` val (`80/20` rounded from `85/15` on 10 A+B+C samples).
   - Subject isolation & file prefixes: `train/` & `val/` contain only `A__`, `B__`, `C__` prefixes; `test/` contains only `D__` prefixes.
   - Raw SHA-256 hashes unchanged; separate `neutral/` directory preserved untouched (`4` `.jpg` files).
   - Re-run overwrite refusal verified (`returncode == 2`, zero traceback, split output SHA-256 bit-identical).
