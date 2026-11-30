# PHASE 12 — CONTROLLED ROBUSTNESS FIX REPORT (`Danh-model/` ONLY)

**Repository:** `D:\MayHoc\machine-learning`  
**Scope:** `Danh-model/` **ONLY**  
**Git HEAD:** `37a0de521090d719530c1af5b6c38c9b67851834` (`37a0de5`)  
**Target Findings:** `AUD-11-01` (`LOW`) and `AUD-12-01` (`LOW`) from `Danh-model/reports/QA_AUDIT_DANH_MODEL_V4.md`  
**Audit/Fix Mode:** Targeted minimal fixes + regression tests (zero model retraining, zero dataset modification, zero `--live` OS mouse input)

---

## A. Executive Summary

- **Phase 12 Outcome:** **PASS** — both confirmed Low robustness findings (`AUD-11-01` and `AUD-12-01`) were reproduced before editing, resolved with minimal surgical fixes inside `Danh-model/`, verified with dedicated regression tests, and confirmed regression-free.
- **Test Count Before Fix (V4 Baseline):** `143 passed, 0 failed, 0 skipped, 0 xfailed` (`61.92s`).
- **Tests Added:** `16` new regression tests in `Danh-model/tests/test_phase12_robustness_fixes.py` (`3` for `AUD-11-01`, `13` for `AUD-12-01`).
- **Test Count After Fix:** **`159 passed, 0 failed, 0 skipped, 0 xfailed`** (`67.35s`).
- **Model & Dataset Integrity:** `0` changes to `Danh-model/models/*` (SHA-256 bit-identical before/after) or `data/*`; ML metrics (`0.938846` Test accuracy, `0.935914` Test Macro-F1, `0` `predict()`/`predict_proba()` disagreements) completely preserved.

---

## B. Scope Compliance

- All reads, code modifications, test additions, and CLI checks stayed strictly inside `Danh-model/`, `Danh-model/tests/`, and `Danh-model/reports/`.
- Did **not** access, read, modify, or test `Quy-model/`, `Quy-model/tests/`, root-level `collect_dataset.py` / `split_dataset.py`, UI, `functions/`, or the repository-wide QA runner (`qa/run_all_qa.py`).
- Did **not** execute `virtual_mouse.py --live` or emit OS clicks/moves/drags.
- `git diff --name-only` is empty (0 tracked files changed).

---

## C. Baseline & Pre-Fix Reproduction

- **Pre-fix Pytest (`python -m pytest Danh-model/tests -q -ra --tb=short`):** `143 passed in 61.92s` (matches QA V4 baseline exactly).
- **Pre-fix `AUD-11-01` Reproduction:**
  - Command: `python Danh-model/virtual_mouse.py --camera 99 --no-window --max-frames 1`
  - Result: **`EXIT=1`**, raw Python traceback (`virtual_mouse.py:426 -> 289`, `RuntimeError: Cannot open webcam index 99`).
- **Pre-fix `AUD-12-01` Reproduction:**
  - Probe: `GestureCommandManager(DryRunMouseBackend(1920, 1080), CommandConfig(pointer_mode='landmark', mouse_down_mode='drag')).handle_prediction('MOUSE_DOWN', index_tip=c)` for `c in [(), (1,)]`
  - Result: **`IndexError: tuple index out of range`** at `Danh-model/gesture_manager.py:414` (`self.cursor_smoother.update(index_tip[0], index_tip[1])`).

---

## D. `AUD-11-01` Fix (`Danh-model/virtual_mouse.py`)

- **Root Cause:**
  1. `run_virtual_mouse()` (`virtual_mouse.py:280-289`) initialized `GesturePredictor` before opening `cv2.VideoCapture(camera_index)` and raised `RuntimeError` without releasing `cap` or guarding exceptions thrown by `VideoCapture(...)`.
  2. `main()` (`virtual_mouse.py:426-435`) called `run_virtual_mouse(...)` without catching operational `(ValueError, OSError, RuntimeError)` exceptions via `parser.error(str(exc))` (unlike `camera_test.py` and `predict.py`).
- **Files Changed:** `Danh-model/virtual_mouse.py`, `Danh-model/tests/test_phase12_robustness_fixes.py`.
- **Solution Applied:**
  - In `run_virtual_mouse()`: open and check `cv2.VideoCapture(camera_index)` inside a `try...except Exception` block *before* loading `GesturePredictor`, calling `cap.release()` whenever `cap is not None` on initialization failure and propagating the exception cleanly so inference and mouse backend are never reached.
  - In `main()`: wrap `run_virtual_mouse(...)` in `try...except (ValueError, OSError, RuntimeError) as exc: parser.error(str(exc))`, preserving unexpected exceptions while emitting concise CLI error output and standard `argparse` exit code `2` without altering DRY-RUN or `--live` logic.
- **Regression Tests Verified (`test_phase12_robustness_fixes.py`):**
  1. `test_aud11_01_cli_unavailable_camera_exits_2_without_traceback` (`exit=2`, no `Traceback`, `"cannot open webcam index 99"` in stderr).
  2. `test_aud11_01_unopened_camera_releases_resource_skips_inference_and_mouse` (`isOpened() == False` triggers `cap.release()`, 0 `predict_bgr` calls, `backend.events == []`).
  3. `test_aud11_01_videocapture_exception_skips_inference_and_mouse_and_exits_2` (`VideoCapture` raising `OSError` runs 0 inference calls, 0 mouse actions, exits cleanly with code `2`).
- **Before / After:**
  - Before: `python Danh-model/virtual_mouse.py --camera 99 --no-window --max-frames 1` -> `exit=1`, raw `RuntimeError` traceback.
  - After: **`exit=2`**, `Traceback` absent, `virtual_mouse.py: error: Cannot open webcam index 99`.

---

## E. `AUD-12-01` Fix (`Danh-model/gesture_manager.py`)

- **Root Cause:** In `GestureCommandManager.handle_prediction()` (`gesture_manager.py:409-415`), the drag-start branch (`if not self._is_dragging:`) called `self.backend.mouse_down()`, set `self._is_dragging = True`, and directly indexed `index_tip[0]`, `index_tip[1]` (`:414`) without first calling `_step_landmark(index_tip)` (`:339-348`), which already validates `isinstance(..., (tuple, list))`, `len == 2`, and finite non-bool numeric coordinates.
- **Files Changed:** `Danh-model/gesture_manager.py`, `Danh-model/tests/test_phase12_robustness_fixes.py`.
- **Solution Applied:**
  - Reused existing `_step_landmark(index_tip)` inside the drag-start branch **before** invoking `self.backend.mouse_down()` or setting `self._is_dragging = True`:
    - When `invalid_reason is not None`, immediately returns `ActionOutcome("DRAG_INVALID", False, invalid_reason)` with zero cursor movement, zero click/mouse-down, and unchanged `_is_dragging` / `cursor_smoother` state.
    - When `index_tip is None` or coordinates are valid, preserves exact `DRAG_START`, `DRAG_MOVE`, `DRAG_HOLD`, `DRAG_END`, and debounce contracts.
- **Regression Tests Verified (`test_phase12_robustness_fixes.py`):**
  1. `test_aud12_01_mouse_down_drag_start_rejects_malformed_index_tip` (`()`, `(1,)`, `(0.5, 0.5, 0.5)`, `"bad"`, `("0.5", 0.5)`, `(True, 0.5)`, `(0.5, False)`, `(nan, 0.5)`, `(0.5, inf)`, `(-inf, 0.5)`, `(np.nan, np.float32(0.5))`, `object()` — 12 cases): verifies `DRAG_INVALID`, `executed=False`, `is_dragging=False`, `button_down=False`, `backend.events=[]`, cursor unchanged, followed by intact valid `DRAG_START` -> `DRAG_MOVE` -> `DRAG_END`.
  2. `test_aud12_01_drag_accepts_none_list_valid_and_out_of_range_finite_and_preserves_debounce`: verifies `index_tip=None` drag lifecycle, 2-element list `[0.5, 0.5]`, safe finite out-of-range ROI clamping `(-0.4, 1.4) -> (0, 1000)`, and anti-repeat discrete debounce on `CLICK` right after invalid drag rejection.
- **Before / After:**
  - Before: `handle_prediction("MOUSE_DOWN", index_tip=())` / `(1,)` raised `IndexError: tuple index out of range`.
  - After: Clean `ActionOutcome("DRAG_INVALID", False, "malformed index_tip coordinate")`, zero mouse actions, state preserved.

---

## F. Regression Testing

- **Focused Phase 12 Tests:** `python -m pytest Danh-model/tests/test_phase12_robustness_fixes.py -v --tb=short` -> **`16 passed in 4.29s`**.
- **Full `Danh-model/` Suite:** `python -m pytest Danh-model/tests -q -ra --tb=short` -> **`159 passed in 67.35s`** (`0 failed`, `0 skipped`, `0 xfailed`).
- **CLI `--help` Smoke (`8/8` exit `0`):** `extract_features.py`, `train.py`, `evaluate.py`, `predict.py`, `camera_test.py`, `virtual_mouse.py`, `collect_dataset.py`, `split_dataset.py`.
- **Camera Negative CLI Probe:** `python Danh-model/virtual_mouse.py --camera 99 --no-window --max-frames 1` -> **`exit=2`**, `Traceback` absent, `virtual_mouse.py: error: Cannot open webcam index 99`.
- **Virtual Mouse Safety & Gesture Robustness:** Verified strictly via `DryRunMouseBackend` and mocks; zero OS input events generated; `--live` disabled by default and never executed.

---

## G. Artifact and Dataset Integrity (Before vs After Fix)

| Artifact | Before-Fix SHA-256 | After-Fix SHA-256 | Status |
|---|---|---|---|
| `Danh-model/models/best_svm_pipeline.joblib` | `BE64C509CF043B8D278230F1ADCFB44059B5AC9C28C8B415C658924AFCBFF72A` | `BE64C509CF043B8D278230F1ADCFB44059B5AC9C28C8B415C658924AFCBFF72A` | **UNCHANGED** |
| `Danh-model/models/features_train.npz` | `C5192ED04C72587B0EF3553FAAB3A68A5FADAE45807B8AA4E40CAE720718B2D4` | `C5192ED04C72587B0EF3553FAAB3A68A5FADAE45807B8AA4E40CAE720718B2D4` | **UNCHANGED** |
| `Danh-model/models/features_val.npz` | `6C5D2A0DDD937D568C10DBFB3620537DA6B0178280EE347937C825F2C35BCA38` | `6C5D2A0DDD937D568C10DBFB3620537DA6B0178280EE347937C825F2C35BCA38` | **UNCHANGED** |
| `Danh-model/models/features_test.npz` | `02BDAD8F16E31496A3F020977914A182632D542B1837C7529FD66389FE2CA394` | `02BDAD8F16E31496A3F020977914A182632D542B1837C7529FD66389FE2CA394` | **UNCHANGED** |
| `Danh-model/models/metadata.json` | `C9DA4C4627DBA01166CC950CFADC2FB0592C4E77B8BB7EEE4C32969735F6F94C` | `C9DA4C4627DBA01166CC950CFADC2FB0592C4E77B8BB7EEE4C32969735F6F94C` | **UNCHANGED** |
| `Danh-model/models/extraction_manifest.json` | `6794FAADD790B3E3E224026482CC6042681959CC518E8719436785E69049A894` | `6794FAADD790B3E3E224026482CC6042681959CC518E8719436785E69049A894` | **UNCHANGED** |

Dataset splits (`data/split/`), class mapping (`classes.json`), ML hyperparameters, and feature extraction code were not touched (`test_phase6_independent_qa.py` passed inside the 159-test run).

---

## H. Changed Files

| File | Change | Reason | Related Finding |
|---|---|---|---|
| `Danh-model/virtual_mouse.py` | Guard camera open/predictor init (`cap.release()` on failure) and catch `(ValueError, OSError, RuntimeError)` in `main()` via `parser.error(...)` | Clean CLI exit `2`, zero raw traceback, zero inference/mouse actions or leaked camera handle on init error | `AUD-11-01` |
| `Danh-model/gesture_manager.py` | Reuse `_step_landmark(index_tip)` in drag-start before calling `mouse_down()` / setting `_is_dragging` | Prevent `IndexError` on malformed `index_tip` and block invalid drag initiation cleanly (`DRAG_INVALID`) | `AUD-12-01` |
| `Danh-model/tests/test_phase12_robustness_fixes.py` | Add 16 targeted regression tests (`3` CLI/mock camera init + `13` drag-start/smoothing/debounce robustness cases) | Permanent regression protection for `AUD-11-01` and `AUD-12-01` | `AUD-11-01`, `AUD-12-01` |
| `Danh-model/reports/PHASE_12_CONTROLLED_ROBUSTNESS_FIX_REPORT.md` | Create Phase 12 audit & remediation verification report | Phase 12 deliverable | `AUD-11-01`, `AUD-12-01` |

### Diff Review & Additional Observations
- Every code edit directly addresses `AUD-11-01` or `AUD-12-01` with zero duplicated validators, zero API changes, and zero opportunistic refactoring.
- *Additional Observation (out of Phase 12 fix scope):* When `run_virtual_mouse` raises inside `main()`, MediaPipe still logs TFLite C++ info/warning lines prior to exit if invoked after `GesturePredictor` init — harmless to stdout/stderr contracts and unchanged here. In `run_virtual_mouse`, opening `cv2.VideoCapture` before `GesturePredictor` now avoids MediaPipe C++ startup altogether when the camera fails to open.

---

## I. Remaining Findings & Accepted Limitations

| ID / Item | Severity | Status | Notes |
|---|---|---|---|
| `AUD-11-01` | Low | **CLOSED (FIXED & VERIFIED)** | Clean exit `2` without traceback verified via CLI & 3 tests |
| `AUD-12-01` | Low | **CLOSED (FIXED & VERIFIED)** | Malformed `index_tip` drag start handled via `_step_landmark` (`DRAG_INVALID`) & 13 tests |
| `AUD-11-02` *(from Phase 11)* | Low | **OPEN (Doc-only)** | Older historical reports (`qa_test_report.md` §§1–9, old snapshot lines in `QA_FOLDER_VERIFICATION_REPORT.md` / `PHASE_8_FINAL_RESEARCH_REPORT.md`) not edited per Phase 12 two-finding scope |
| `AUD-11-03..05` *(from Phase 11)* | Info | **ACCEPTED** | Shared `.task` / `data/split/` path coupling, trusted local `joblib.load`, `MOUSE_UP` recall (`71.57%`) / downward detection rate |
| Testing Limitations | Limitation | **OPEN / BLOCKED BY POLICY** | `--live` desktop mouse control, continuous human webcam accuracy, line/branch coverage (`pytest-cov` absent), Python `3.10–3.13` & non-Windows matrices remain unverified |

---

## J. Final Verdict (`Danh-model/` Phase 12)

**PASS**

Both confirmed robustness defects (`AUD-11-01` and `AUD-12-01`) were reproduced beforehand, fixed minimally strictly inside `Danh-model/`, guarded by 16 new regression tests, and verified against the complete module suite (**`159/159` passed, `0` failed, `0` skipped, `0` xfailed**) with zero regressions and zero changes to model artifacts or datasets.
