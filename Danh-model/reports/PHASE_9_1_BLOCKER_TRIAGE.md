# PHASE 9.1 — READ-ONLY BLOCKER TRIAGE REPORT

**Repository:** `D:\MayHoc` (`machine-learning/`)  
**Baseline HEAD:** `37a0de521090d719530c1af5b6c38c9b67851834` (`37a0de5`)  
**Baseline Audit Sources:** `reports/QA_AUDIT_REPORT.md`, `reports/QA_TEST_REPORT.md`  
**Audit Date:** 2026-11-26  
**Baseline Automated Gate:** 180 passed, 9 xfailed (`strict=True`), 0 failed across 5 test suites (`Danh-model`: 103/103 passed).

---

## 1. Executive Summary

Independent read-only inspection confirms the repository release verdict **FAIL**:

- **4 High-severity blockers** remain open outside `Danh-model/`:
  - **BUG-Q01**, **BUG-Q02**, **BUG-Q03** belong to `Quy-model/` (protected team-member module — strictly read-only).
  - **BUG-U04** belongs to `machine_learning/ui/` (outside `Danh-model/` authorized remediation scope; requires UI-owner fix or explicit authorization).
- **3 Medium-severity defects** (`BUG-Q04`, `BUG-Q05`, `BUG-F01`) belong to `Quy-model/` and `functions/`.
- **2 Low-severity UI defects** (`BUG-U01`, `BUG-U03`) belong to `machine_learning/ui/`.
- **2 Low-severity `Danh-model` findings** (`QA-A02`, `QA-A01`) are confirmed inside authorized `Danh-model/` scope and queued for Phase 9.2 and Phase 9.3 minimal fixes.

No files were modified during Phase 9.1.

---

## 2. Priority Release Blockers (High Severity)

### 2.1 BUG-Q01 — Unicode/Vietnamese File Paths Fail Landmark Extraction on Windows

| Field | Detail |
|---|---|
| **Severity** | **HIGH** (Release Blocker) |
| **Module / Owner** | `Quy-model/` — **`Quy-model` owner** (DO NOT MODIFY) |
| **File & Line** | `Quy-model/dataset.py:34` (`extract_landmarks`) |
| **Regression Test** | `Quy-model/tests/test_quy_model.py::test_extract_landmarks_supports_unicode_path` (`@pytest.mark.xfail(strict=True)`) |
| **Reproduction Command** | `python -m pytest Quy-model/tests -k test_extract_landmarks_supports_unicode_path -rx` |
| **Expected Behavior** | `extract_landmarks()` reads any valid image at UTF-8/Vietnamese paths on Windows and returns the 63-dim normalized hand landmark vector consistently with ASCII paths. |
| **Actual Behavior** | `cv2.imread(str(img_bgr))` returns `None` on non-ASCII Windows paths, so `extract_landmarks()` silently returns `None` and `predict_image()` reports `"No hand detected"`. |
| **Root Cause** | `dataset.py:34` uses OpenCV's narrow-char `cv2.imread(str(img_bgr))` instead of reading raw bytes (`Path(...).read_bytes()`) + `np.frombuffer` + `cv2.imdecode(..., cv2.IMREAD_COLOR)`. |
| **Dependencies & Risks** | Blocks Windows inference (`predict_image`, `link.predict_and_map`) and training (`load_data`) whenever paths include Vietnamese characters. Same bug pattern previously fixed in `Danh-model` (`BUG-03`). Low fix risk, isolated to `dataset.py:33-37`. |

---

### 2.2 BUG-Q02 — `evaluate.py` Silently Caps Dataset via `IMG_SIZE` Misuse

| Field | Detail |
|---|---|
| **Severity** | **HIGH** (Release Blocker) |
| **Module / Owner** | `Quy-model/` — **`Quy-model` owner** (DO NOT MODIFY) |
| **File & Line** | `Quy-model/evaluate.py:28` (`load_data(data_dir, IMG_SIZE)`); note `dataset.py:52` signature `load_data(data_dir, max_per_class: int = 0)` and `config.py:18` (`IMG_SIZE = 64`). Also note `QA_TEST_REPORT.md` §6 flags the same pattern in `Quy-model/train.py:28`. |
| **Regression Test** | `Quy-model/tests/test_quy_model.py::test_evaluate_uses_full_dataset_not_img_size_as_cap` (`@pytest.mark.xfail(strict=True)`) |
| **Reproduction Command** | `python -m pytest Quy-model/tests -k test_evaluate_uses_full_dataset_not_img_size_as_cap -rx` |
| **Expected Behavior** | `evaluate.main()` passes `max_per_class=0` (or omits the 2nd positional argument) so evaluation runs against the full dataset. |
| **Actual Behavior** | Passing `IMG_SIZE` (`64`) as the 2nd positional argument sets `max_per_class=64`, silently truncating every gesture class to 64 images. |
| **Root Cause** | Signature mismatch after migrating `Quy-model` from pixel/image resizing (`IMG_SIZE = 64`) to MediaPipe landmarks without removing the `IMG_SIZE` argument from `load_data(...)` calls. |
| **Dependencies & Risks** | Invalidates `Quy-model/reports/evaluation.json` metrics and potentially trained model quality if `train.py` uses the same call. Fixing `train.py` + `evaluate.py` requires the owner to re-run evaluation and decide whether to retrain `Quy-model/models/best.joblib`. |

---

### 2.3 BUG-Q03 — Missing Runtime Dependencies in `Quy-model/requirements.txt`

| Field | Detail |
|---|---|
| **Severity** | **HIGH** (Release Blocker) |
| **Module / Owner** | `Quy-model/` — **`Quy-model` owner** (DO NOT MODIFY) |
| **File & Line** | `Quy-model/requirements.txt:1-5` |
| **Regression Test** | `Quy-model/tests/test_quy_model.py::test_requirements_declare_runtime_imports` (`@pytest.mark.xfail(strict=True)`) |
| **Reproduction Command** | `python -m pytest Quy-model/tests -k test_requirements_declare_runtime_imports -rx` |
| **Expected Behavior** | `pip install -r Quy-model/requirements.txt` installs all packages needed to import and execute `dataset.py`, `train.py`, `evaluate.py`, `predict.py`, `camera_test.py`. |
| **Actual Behavior** | `requirements.txt` lists only `numpy>=1.23.0`, `pillow>=9.0.0`, `scikit-learn>=1.2.0`, `matplotlib>=3.6.0`, `joblib>=1.2.0`, omitting `opencv-python` and `mediapipe` (`dataset.py:7,9-11`). |
| **Root Cause** | `requirements.txt` was not updated when MediaPipe + OpenCV landmark extraction was introduced. |
| **Dependencies & Risks** | Clean deployment/CI environment setup fails immediately with `ModuleNotFoundError` for `cv2` and `mediapipe`. Zero code-regression risk to add pins matching tested runtime versions. |

---

### 2.4 BUG-U04 — UI Index Pointing Never Detects `point_down`, `point_left`, or `point_right`

| Field | Detail |
|---|---|
| **Severity** | **HIGH** (Release Blocker) |
| **Module / Owner** | `machine_learning/ui/` — **`UI` owner** (outside `Danh-model/`; do not modify without authorization) |
| **File & Line** | `machine_learning/ui/model_adapter.py:390-397` (`_is_index_pointing`) and `:378-380` (`_finger_extended`) |
| **Regression Test** | `machine_learning/ui/tests/test_ui_core.py::test_index_pointing_works_for_all_four_directions` (`@pytest.mark.xfail(strict=True)`) |
| **Reproduction Command** | `$env:QT_QPA_PLATFORM="offscreen"; python -m pytest machine_learning/ui/tests -k test_index_pointing_works_for_all_four_directions -rx` |
| **Expected Behavior** | Single-index pointing classifies as `point_up`, `point_down`, `point_left`, or `point_right` via `_point_direction(lm)` (:400-408) in all four orientations. |
| **Actual Behavior** | Only `point_up` succeeds. For `down`, `left`, and `right`, `_is_index_pointing()` returns `False`, causing `_classify()` (:360-372) to skip direction mapping and fall back to `"0"`/`str(fingers)`. |
| **Root Cause** | `_is_index_pointing()` calls `ModelAdapter._finger_extended(lm, 8, 6)` (`lm[8].y < lm[6].y - 0.015`), which only holds when the index tip points upward in image coordinates. Horizontal or downward pointing fails the vertical `y` inequality. |
| **Dependencies & Risks** | Prevents UI users from triggering `point_down`, `point_left`, or `point_right` cursor moves in `functions.execute_gesture`. Fix must preserve curled-finger rejection for middle/ring/pinky (`12/10`, `16/14`, `20/18`) regardless of hand rotation (e.g., distance-from-wrist/MCP vector comparison) without breaking `"ok"`, `"fist"`, `"open_hand"`, or numeric fallback. |

---

## 3. Authorized `Danh-model` Findings (In-Scope for Phase 9.2 & 9.3)

### 3.1 QA-A02 — Non-Finite Normalized Coordinates Collapse to ROI Corners in `CursorSmoother`

| Field | Detail |
|---|---|
| **Severity** | **LOW** (Safety hardening) |
| **Module / Owner** | `Danh-model/` — **`Danh-model` owner** (AUTHORIZED) |
| **File & Line** | `Danh-model/gesture_manager.py:155-169` (`CursorSmoother.map_normalized_to_screen`) and `:171-190` (`CursorSmoother.update`) |
| **Regression Test** | None yet (to be added in Phase 9.2) |
| **Reproduction Command** | `python -c "import sys; sys.path.insert(0, 'Danh-model'); from gesture_manager import CursorSmoother; print(CursorSmoother(1000, 500).map_normalized_to_screen(float('nan'), 0.5))"` -> returns `(999.0, 249.5)` |
| **Expected Behavior** | Non-finite (`NaN`, `+Inf`, `-Inf`) or non-numeric (`bool`, `str`) coordinates must never silently clamp into valid screen pixel coordinates or trigger mouse movement. Invalid ROI/screen dimensions must be rejected cleanly. |
| **Actual Behavior** | In Python, `min(x_max, float('nan'))` evaluates to `x_max` (because first arg wins when comparison `nan < x_max` is `False`), mapping `NaN` to `(999.0, 249.5)` (bottom-right/right-edge ROI corner) and `+Inf`/`-Inf` to ROI max/min corners. Passing through `update()` calls `backend.move_to(...)` and corrupts `_smooth_x`/`_smooth_y` EMA state. |
| **Root Cause** | `map_normalized_to_screen` converts directly via `float(norm_x)` and `max(x_min, min(x_max, ...))` without `math.isfinite` or numeric/bool type validation, and `CursorSmoother.__init__` silently coerces invalid `screen_width`/`screen_height` via `max(1, int(...))` without validating `roi_margin`, `ema_alpha`, or `deadzone_px`. |
| **Dependencies & Risks** | Callers: `GestureCommandManager._move_cursor` (`gesture_manager.py:294`), `GestureCommandManager.handle_prediction` drag start/move (`:346,349`), and `test_phase7_virtual_mouse.py`. Existing tests assert finite out-of-ROI clamping (`map_normalized_to_screen(0.0, 0.0) == (0.0, 0.0)`, `(1.0, 1.0) == (1000.0, 500.0)`), so finite clamping MUST stay while `NaN`/`±Inf`/non-numeric return `None` from `map_normalized_to_screen` (or safe invalid signal) and `None` from `update()` without mutating `_smooth_x`/`_smooth_y`. |

---

### 3.2 QA-A01 — Raw Tracebacks Exposed for Operational CLI Errors in `predict.py` and `camera_test.py`

| Field | Detail |
|---|---|
| **Severity** | **LOW** (CLI UX / operational error handling) |
| **Module / Owner** | `Danh-model/` — **`Danh-model` owner** (AUTHORIZED) |
| **File & Line** | `Danh-model/predict.py:516-531` (`main()`); `Danh-model/camera_test.py:263-269` (`main()`); see also `Danh-model/virtual_mouse.py:426` |
| **Regression Test** | None yet for `main()` CLI operational exits (to be added in Phase 9.3) |
| **Reproduction Command** | `python Danh-model/predict.py Danh-model/nonexistent.jpg` -> raises uncaught `FileNotFoundError` traceback; directory path -> uncaught `IsADirectoryError`; corrupt image -> uncaught `CorruptImageError`; invalid camera -> uncaught `RuntimeError` traceback in `camera_test.py`. |
| **Expected Behavior** | Expected CLI input/operational failures (`FileNotFoundError`, `IsADirectoryError`, `CorruptImageError`, `OSError`, `RuntimeError`) fail cleanly with an actionable error message and exit code `2` via `parser.error(...)` (matching existing `validate_confidence_threshold` / `--camera` handling), without raw tracebacks. Unexpected programming errors still propagate. |
| **Actual Behavior** | `predict.py:516-522` calls `read_image_bgr` and `GesturePredictor` outside any `try...except`; `camera_test.py:263-269` calls `run_camera_loop` outside any `try...except`, printing full Python tracebacks with exit code `1`. |
| **Root Cause** | Argument validation in `predict.py:511-514` and `camera_test.py:253-261` wraps `ValueError` with `parser.error(str(exc))`, but downstream I/O, corrupt-image, and camera-open runtime errors are left unhandled in `main()`. |
| **Dependencies & Risks** | Python API behavior (`read_image_bgr`, `GesturePredictor`, `run_camera_loop`) must remain unchanged so unit tests expecting `FileNotFoundError`, `IsADirectoryError`, `CorruptImageError`, `RuntimeError` at the library layer continue passing (`103/103`). Only CLI `main()` boundaries convert expected operational exceptions into `parser.error(...)` (exit code `2`). Also inspect `test_bug06` / CLI error tests to confirm exit code contract. |

---

## 4. Other Open Defects (Medium & Low — Outside `Danh-model/`)

| ID | Severity | Module / Owner | File & Line | Strict XFail Test | Summary & Risk |
|---|---|---|---|---|---|
| **BUG-Q04** | **MEDIUM** | `Quy-model` owner (DO NOT MODIFY) | `Quy-model/dataset.py:54,58` | `Quy-model/tests/test_quy_model.py::test_load_data_accepts_documented_png_format` | Scans only `*.jpg` despite `readme.md` documenting `jpg`/`jpeg`/`png`/`bmp`/`webp`; drops non-JPG classes silently. |
| **BUG-Q05** | **MEDIUM** | `Quy-model` owner (DO NOT MODIFY) | `Quy-model/link.py:31` | `Quy-model/tests/test_quy_model.py::test_predict_and_map_handles_no_hand` | `result["label"].upper()` raises `AttributeError` when `predict_image` returns `label=None` (`"No hand detected"`). |
| **BUG-F01** | **MEDIUM** | `functions` owner (outside `Danh-model/`) | `functions/screen_actions.py:31-55` | `functions/tests/test_functions.py::test_modifier_is_released_when_scroll_raises` | `swipe_left`, `swipe_right`, `zoom_in`, `zoom_out` call `keyUp` only on happy path; scroll exceptions leave `shift` or `ctrl` stuck down. |
| **BUG-U01** | **LOW** | `machine_learning/ui` owner (outside `Danh-model/`) | `machine_learning/ui/model_adapter.py:127-136` | `machine_learning/ui/tests/test_ui_core.py::test_mock_mode_labels_exist_in_gesture_config` | `_mock_gestures` includes `"0"`, absent from `config/gestures.json`, causing UI fallback styling/labels. |
| **BUG-U03** | **LOW** | `machine_learning/ui` owner (outside `Danh-model/`) | `machine_learning/ui/data_collector.py:446` | `machine_learning/ui/tests/test_data_collector_widgets.py::test_grid_rebuild_does_not_accumulate_layout_items` | `_rebuild_gesture_grid` appends `self.grid.addStretch()` every rebuild without clearing prior items/stretches, growing layout unboundedly. |

---

## 5. Ownership & Remediation Gate Matrix

| Module | Open Findings | Authorized in Phase 9? | Action Plan |
|---|---|---|---|
| `Danh-model/` | `QA-A02` (Low), `QA-A01` (Low) | **YES** | Minimal isolated fix + regression tests + module reports (Phases 9.2–9.3). |
| `Quy-model/` | `BUG-Q01`, `BUG-Q02`, `BUG-Q03` (High), `BUG-Q04`, `BUG-Q05` (Medium) | **NO (Protected)** | Strict read-only; deliver exact technical handoff in Phase 9.4. |
| `machine_learning/ui/` | `BUG-U04` (High), `BUG-U01`, `BUG-U03` (Low) | **NO (Outside scope)** | Do not modify; deliver High-blocker handoff for `BUG-U04` in Phase 9.4 and confirm ownership with user. |
| `functions/` | `BUG-F01` (Medium) | **NO (Outside scope)** | Documented in triage & regression suite (`strict xfail` preserved). |
