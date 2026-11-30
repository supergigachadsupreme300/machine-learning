# PHASE 10.2 — QA-A04 COLLECTION PATH & IMPORT SAFETY REPORT

**Finding:** `QA-A04` (Medium)  
**Scope Note:** Root `machine-learning/collect_dataset.py` (authored by `Le Vu Duc`) was left untouched per user constraint (`chỉ thực hiện trên Danh-model`). The compliant replacement workflow was built inside `Danh-model/collect_dataset.py`.  
**Status:** **IMPLEMENTED & VERIFIED IN `Danh-model/collect_dataset.py`** *(root `collect_dataset.py` remains UNMODIFIED / OPEN for owner handoff)*

---

## 1. Fixes Implemented in `Danh-model/collect_dataset.py`

1. **Member-scoped directory structure (`data/raw/<member>/<LABEL>/`):**
   - Requires `--member` in `{"A", "B", "C", "D"}` (normalized uppercase via `normalize_member`).
   - Resolves target folders via `resolve_target_dir(raw_dir, member, label)` -> `<raw_dir>/<member>/<LABEL>/` so every captured frame is directly discoverable by `split_dataset.py`.
2. **11-Class Contract + `NEUTRAL` Handling:**
   - `DATASET_LABELS = tuple(CLASSES)` aligns cleanly with the 11 documented gesture classes (`readme.md:37-51`, `Danh-model/config.py:37-49`, `tests/test_dataset_integrity.py:26-38`).
   - `NEUTRAL` is rejected by default (`normalize_label`), preventing silent pollution of `data/raw/<member>/` (`EXPECTED_CLASSES = 11`). When `--include-neutral` is passed explicitly, frames save cleanly into separate `<neutral_dir>/<member>/NEUTRAL/`.
3. **Zero Import-Time Side Effects:**
   - No `mkdir`, no `cv2.VideoCapture`, no `print`, and no capture loop execute on module import.
   - `ensure_member_label_dirs()` runs inside `run_collection_loop()` **only after** `cv2.VideoCapture(camera_index).isOpened()` succeeds.
4. **Collision-Free File Saving & Format Alignment:**
   - `count_images()` uses `IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}` (`config.IMAGE_EXTENSIONS`).
   - `next_unique_image_path()` increments until unused filename is found, preventing overwrite even when gaps exist in numbered files.
   - `save_frame_image()` encodes via `cv2.imencode(".jpg", frame)` + `Path.write_bytes()` (Unicode Windows path safe).

---

## 2. Verification (`Danh-model/tests/test_phase10_dataset_workflow.py`)

- `test_phase10_import_has_zero_filesystem_or_camera_side_effects`: **PASSED** (importing `collect_dataset` + `split_dataset` leaves `tmp_path` empty and never touches `cv2.VideoCapture`).
- `test_phase10_collect_writes_member_scoped_dirs_and_handles_neutral`: **PASSED** (verifies all 11 `<raw_dir>/<member>/<LABEL>/` directories, default `NEUTRAL` rejection, and separate `<neutral_dir>/<member>/NEUTRAL/` routing with `--include-neutral`).
- `test_phase10_collect_protects_existing_files_on_gaps`: **PASSED** (verifies existing `B_CLICK_000002.jpg` hash stays unchanged when gap leaves `count == 1`; saves `B_CLICK_000003.jpg`).
- `test_phase10_cli_invalid_arguments_and_missing_camera_clean_exit`: **PASSED** (invalid `--member` and `--camera 99` exit cleanly with code `2`, zero traceback, zero directories created).
