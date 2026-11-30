> **SUPERSEDED (historical snapshot as of prior 11-class / earlier QA cycle).** Current authoritative state (2026-11-30, 12 classes including `RIGHT_CLICK`, `best_svm_pipeline.joblib` SHA-256 `0a65457419156ecaa6138fb85fd304b03b3989751f6c4d9ce3f02c9285bf367d`): see `PHASE20_LOW_INFO_CLOSURE_REPORT.md` and `PHASE21_RIGHT_CLICK_ACCEPTANCE_REPORT.md`.

# PHASE 11 — DANH-MODEL INDEPENDENT FINAL ACCEPTANCE AUDIT REPORT

**Audit Mode:** `AUDIT ONLY` (zero source code, model artifact, dataset, or metadata modifications)  
**Target Scope:** `D:\MayHoc\machine-learning\Danh-model\` **ONLY**  
**Git HEAD:** `37a0de521090d719530c1af5b6c38c9b67851834` (`37a0de5`)  
**Audit Timestamp:** `2026-11-26`  
**Runtime Environment:** Windows 64-bit, Python `3.14.8`, `pytest 9.1.1`, `numpy 2.5.4`, `scikit-learn 1.9.1`, `joblib 1.6.0`, `opencv-python 5.0.0.93`, `mediapipe 0.10.35`, `pandas 2.3.3`, `matplotlib 3.11.2`

---

## A. Executive Summary

- **Module Audited:** `Danh-model/` (11-class MediaPipe Hand Landmarker + RBF-SVM static gesture recognition, real-time display, dry-run virtual mouse controller, and module-scoped dataset collection/splitting tools).
- **Acceptance Status (`Danh-model/` ONLY):** **PASS WITH WARNINGS**
- **Automated Module Test Suite:** **143 passed, 0 failed, 0 skipped, 0 xfailed** in `60.95s` (`python -m pytest Danh-model/tests -q -ra --tb=short`).
- **Dependency Check:** `python -m pip check` -> `No broken requirements found`; 8/8 pinned packages in `Danh-model/requirements.txt` aligned with the runtime.
- **Open Defects / Risks by Severity (within `Danh-model/`):**
  - **CRITICAL:** 0
  - **HIGH:** 0
  - **MEDIUM:** 0
  - **LOW:** 2 (`AUD-11-01`: `virtual_mouse.py` runtime camera error prints raw traceback with exit `1`; `AUD-11-02`: stale historical sections in `qa_test_report.md` / `QA_FOLDER_VERIFICATION_REPORT.md` / `PHASE_8_FINAL_RESEARCH_REPORT.md`)
  - **INFO:** 3 (`AUD-11-03`: runtime dependency on shared `hand_landmarker.task` & `data/split`; `AUD-11-04`: trusted local `joblib.load` boundary; `AUD-11-05`: `MOUSE_UP` test recall `71.57%` and lower MediaPipe detection rate on downward gestures)

---

## B. Scope and Safety Compliance

- **Accessed Strictly Within `Danh-model/` Scope:**
  - Inspected `Danh-model/*.py` (12 modules), `Danh-model/tests/` (12 test files, 143 collected cases), `Danh-model/models/` (7 artifact/manifest/cache files), `Danh-model/reports/`, `Danh-model/requirements.txt`, `Danh-model/README.md`, and `data/split/` strictly read-only via `Danh-model/dataset.py` & `Danh-model/config.py`.
- **Confirmation of Non-Interference:**
  - Did **not** read, inspect, run, modify, or restore `Quy-model/`, `Quy-model/tests/`, `UI/`, `functions/`, root `collect_dataset.py`, root `split_dataset.py`, or `qa/run_all_qa.py`.
  - Any reference in historical reports to `Quy-model/`, `UI/`, `functions/`, or root scripts was treated strictly as **OUT OF SCOPE**.
- **Operations Executed:**
  - Read-only `git rev-parse HEAD`, `git status -s -u -- Danh-model`, `git diff -- Danh-model`.
  - Full `Danh-model/tests` execution (`143 passed`).
  - `python -m pip check`, CLI `--help` checks (8/8 entry points), negative CLI probes (no live camera capture), read-only artifact/manifest SHA-256 and `predict()`/`predict_proba()` consistency verification, read-only `validate_split_integrity`, and single-image Unicode inference probe in an isolated temporary directory (`tempfile.mkdtemp()`, deleted immediately after verification).
- **Actively Skipped Operations (Safety & Audit Rules):**
  - Did **not** execute `virtual_mouse.py --live` or generate any OS mouse clicks/drags/keystrokes.
  - Did **not** capture real webcam video or run hardware collection (`collect_dataset.py` live GUI).
  - Did **not** retrain the SVM, regenerate features/metadata/manifests, or edit source/dataset files (`git diff -- Danh-model` = empty).

---

## C. Baseline Verification

| Prior Claim / Artifact | Verification Classification | Independent Audit Evidence |
|---|---|---|
| `143/143` tests passing (`Danh-model/tests`) | **VERIFIED** | Re-executed `python -m pytest Danh-model/tests -q -ra --tb=short` -> `143 passed in 60.95s` (0 failed, 0 skipped, 0 xfailed). |
| `ART-01` closed (calibrated SVM pipeline, manifest/metadata/metrics parity) | **VERIFIED** | `best_svm_pipeline.joblib` is `Pipeline([('scaler', StandardScaler), ('svm', CalibratedClassifierCV)])`, `464,629` bytes, `0` `predict()` vs `argmax(predict_proba())` disagreements across `3,841 + 654 + 1,161 = 5,656` samples; SHA-256 matches manifest 100%. |
| `QA-A01` closed (`predict.py` & `camera_test.py` clean CLI error handling) | **VERIFIED** *(with gap `AUD-11-01`)* | `predict.py` (missing file -> exit `2`, no traceback) & `camera_test.py` (`--camera 99` -> exit `2`, no traceback) verified. However, `virtual_mouse.py --camera 99` still leaks a `RuntimeError` traceback (`exit=1`) — recorded as new finding **`AUD-11-01`**. |
| `QA-A02` closed (`CursorSmoother` NaN/Inf/type/dimension guard) | **VERIFIED** | Inspected `gesture_manager.py` and verified 29 Phase 9 test cases pass (`NaN`/`±Inf`/`bool`/`str` rejected cleanly; `DryRunMouseBackend` records 0 unintended cursor moves). |
| `QA-A03`, `QA-A04`, `QA-A05` in `Danh-model/` copies (`collect_dataset.py`, `split_dataset.py`) | **VERIFIED** | Verified 11 tests in `test_phase10_dataset_workflow.py` pass + direct CLI probes exit `2` cleanly (`has_traceback=False`) and zero import-time side effects occur. |
| `OBS-D1` (`QA_FOLDER_VERIFICATION_REPORT.md:145` missing-file traceback in `predict.py`) | **OBSOLETE** | Superseded by Phase 9.3 fix (`predict.py:516-526`); direct CLI probe confirms exit `2`, no traceback. |
| `qa_test_report.md` §§1–9 (`55 passed, 1 failed` Nov 25 snapshot) | **OBSOLETE** | Historical snapshot superseded by current `143 passed` baseline. |
| Real-time human accuracy, `--live` mouse control, multi-OS / Python `3.10–3.13`, line coverage | **NOT VERIFIED** | Accepted audit/environment limitations (no hardware camera capture, `--live` barred, `pytest-cov` absent). |
| References in Phase 9/10 reports to `Quy-model/`, `UI/`, `functions/`, root `collect_dataset.py` / `split_dataset.py` | **OUT OF SCOPE** | Excluded from Phase 11 audit per §2 mandate. |

---

## D. Test Results

### D.1. Pytest Execution

```text
python -m pytest Danh-model/tests -q -ra --tb=short
-> 143 passed in 60.95s (0:01:00)
```

| Test Suite File | Covered Functional Areas | Cases | Outcome |
|---|---|---:|---|
| `test_phase1_critical.py` | Label mapping (`BUG-01`), artifact/classes validation (`BUG-02`), Unicode read/CLI (`BUG-03`), extraction failure accounting (`BUG-04`), split integrity (`BUG-11`) | 18 | 18 passed |
| `test_phase2_robustness.py` | Corrupt file tracking (`BUG-05`), empty/mismatch eval guards (`BUG-07`), threshold/smoothing validation (`BUG-08`), landmark shape/NaN validation (`BUG-09`), `GestureSmoother` (`BUG-10`) | 33 | 33 passed |
| `test_phase3_reproducibility.py` | Calibrated pipeline without warnings (`BUG-06`), `sklearn` version policy & artifact loading (`BUG-12`) | 5 | 5 passed |
| `test_phase5_1_unicode_cli.py` | Unicode CLI output under `cp1252`, `utf-8`, redirected stdout, fallback stream (`BUG-13`) | 4 | 4 passed |
| `test_phase5_2_training_grid.py` | Custom & partial SVM hyperparameter grids (`BUG-14`) | 12 | 12 passed |
| `test_phase5_3_class_integrity.py` | Missing-class training refusal (`BUG-15`), `OBS-01` validation | 9 | 9 passed |
| `test_phase5_4_observations.py` | Manifest validation & stale cache detection (`OBS-02`, `OBS-04`) | 9 | 9 passed |
| `test_phase6_independent_qa.py` | Production artifact contract, metric parity, subject D hold-out, manifest SHA-256 | 5 | 5 passed |
| `test_phase6_realtime.py` | `RunningMode.VIDEO` real held-out image stabilization & `-max-frames` validation | 2 | 2 passed |
| `test_phase7_virtual_mouse.py` | ROI calibration, EMA smoothing, deadzone, debounce/cooldown, drag lifecycle, corner failsafe | 6 | 6 passed |
| `test_phase9_safety_and_cli.py` | `CursorSmoother` non-finite/dimension safety (`QA-A02`) & `predict`/`camera_test` exit-2 CLI errors (`QA-A01`) | 29 | 29 passed |
| `test_phase10_dataset_workflow.py` | Import safety, member-scoped collector (`QA-A04`), `cp1252` splitter (`QA-A03`), overwrite refusal (`QA-A05`), E2E temp workflow | 11 | 11 passed |
| **Total** | | **143** | **143 passed, 0 failed, 0 skipped, 0 xfailed** |

*Test validity note:* `test_phase7_virtual_mouse.py` and `test_phase9_safety_and_cli.py` exercise `DryRunMouseBackend` and synthetic mocks intentionally (to avoid live desktop OS control); `test_phase10_dataset_workflow.py` exercises synthetic images in `tmp_path`. Real-image & artifact contract tests (`test_phase6_independent_qa.py`, `test_phase6_realtime.py`, `test_phase1_critical.py`) run against real held-out images and production `.joblib`/`.npz` files.

### D.2. Independent CLI Verification

All **8/8** CLI scripts exited `0` cleanly on `--help`:
`extract_features.py`, `train.py`, `evaluate.py`, `predict.py`, `camera_test.py`, `virtual_mouse.py`, `collect_dataset.py`, `split_dataset.py`.

Error-path probes:

| Script & Arguments | Observed Exit | Raw Traceback? | Observed Result |
|---|---:|---:|---|
| `predict.py Danh-model/nonexistent_file.jpg` | `2` | **No** | `predict.py: error: Image file not found: ...` |
| `camera_test.py --camera 99 --no-window --max-frames 1` | `2` | **No** | `camera_test.py: error: Cannot open webcam index 99` |
| `collect_dataset.py --member A --camera 99 --no-window --max-frames 1` | `2` | **No** | `collect_dataset.py: error: Cannot open webcam index 99` (no dirs created) |
| `split_dataset.py --raw-dir Danh-model/nonexistent_raw` | `2` | **No** | `split_dataset.py: error: Không tìm thấy thư mục dữ liệu gốc: ...` |
| `extract_features.py --max-failure-rate 1.5` | `2` | **No** | `extract_features.py: error: max_failure_rate must be in [0.0, 1.0], got 1.5` |
| `train.py --cv-folds 1` | `2` | **No** | `train.py: error: --cv-folds must be >= 2, got 1` |
| `virtual_mouse.py --threshold 1.5` | `2` | **No** | `virtual_mouse.py: error: confidence_threshold must be within [0.0, 1.0], got 1.5.` |
| `virtual_mouse.py --camera 99 --no-window --max-frames 1` | **`1`** | **Yes (`AUD-11-01`)** | Uncaught `RuntimeError: Cannot open webcam index 99` |

---

## E. Dataset Integrity (Read-Only)

Verified directly via `dataset.validate_split_integrity()` and `extraction_manifest.json` against `data/split/`:

| Split | `is_valid` | Raw Images | Extracted Samples | Detection Rate | Subjects Observed | Missing / Empty / Extra Classes |
|---|---|---:|---:|---:|---|---|
| `train` | `True` | `4,662` | `3,841` | `82.39%` | `['A', 'B', 'C']` | None (`0 / 0 / 0`) |
| `val` | `True` | `823` | `654` | `79.47%` | `['A', 'B', 'C']` | None (`0 / 0 / 0`) |
| `test` | `True` | `1,211` | `1,161` | `95.87%` | `['D']` (isolated) | None (`0 / 0 / 0`) |
| **Total** | **`True`** | **`6,696`** | **`5,656`** | **`84.47%`** | `A, B, C` vs `D` | **0 corrupt, 0 leakage** |

Per-class raw image counts (`validate_split_integrity`):
- **Train (4,662):** `CLICK` 420, `MOUSE_DOWN` 428, `MOUSE_LEFT` 419, `MOUSE_RIGHT` 430, `MOUSE_UP` 420, `SCROLL_DOWN` 423, `SCROLL_LEFT` 421, `SCROLL_RIGHT` 427, `SCROLL_UP` 424, `ZOOM_IN` 427, `ZOOM_OUT` 423.
- **Val (823):** `CLICK` 74, `MOUSE_DOWN` 76, `MOUSE_LEFT` 74, `MOUSE_RIGHT` 76, `MOUSE_UP` 74, `SCROLL_DOWN` 75, `SCROLL_LEFT` 74, `SCROLL_RIGHT` 75, `SCROLL_UP` 75, `ZOOM_IN` 75, `ZOOM_OUT` 75.
- **Test (1,211):** `CLICK` 125, `MOUSE_DOWN` 102, `MOUSE_LEFT` 112, `MOUSE_RIGHT` 112, `MOUSE_UP` 109, `SCROLL_DOWN` 111, `SCROLL_LEFT` 114, `SCROLL_RIGHT` 101, `SCROLL_UP` 107, `ZOOM_IN` 110, `ZOOM_OUT` 108.

Verification of fingerprints & Unicode path handling:
- `dataset.compute_split_fingerprint()` matches `extraction_manifest.json["dataset_fingerprint"]` (`True` on `train`, `val`, `test`).
- `dataset.compute_extraction_config_fingerprint()` matches `extraction_manifest.json["config_fingerprint"]` (`True` on all 3 splits).
- Temp Unicode filename copy (`ảnh_cử_chỉ_tiếng_Việt.jpg` of `data/split/test/CLICK/*.jpg`) predicted identically to ASCII original: `status="OK", label="CLICK", confidence=0.9012`.
- `Danh-model/collect_dataset.py` and `Danh-model/split_dataset.py` align with the 11-class `data/raw/<member>/<LABEL>/` -> `data/split/{train,val,test}/<LABEL>/<member>__<file>` contract (`NEUTRAL` excluded by default from the 11 classes).

---

## F. Model Artifact Integrity

- **Artifact Loaded:** `Danh-model/models/best_svm_pipeline.joblib`
  - **Type:** `Pipeline(steps=[('scaler', StandardScaler()), ('svm', CalibratedClassifierCV(...))])`
  - **File Size:** `464,629` bytes (`== metadata.json["model_size_bytes"]`)
  - **SHA-256:** `BE64C509CF043B8D278230F1ADCFB44059B5AC9C28C8B415C658924AFCBFF72A`
- **Metadata & Class Alignment:**
  - `classes.json` (`11` strings) == `list(config.CLASSES)` (`True`) == `metadata.json["classes"]` (`True`).
  - `pipe.classes_` == `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]` (`True`).
  - `metadata.json["sklearn_version"]` (`1.9.1`) == runtime `sklearn.__version__` (`1.9.1`).
  - `feature_dim == 63`, all `X` arrays finite (`np.all(np.isfinite(X)) == True`).
- **Feature Cache SHA-256 Verification (`extraction_manifest.json`):**
  - `features_train.npz` (`3,841` samples): `c5192ed04c72587b0ef3553faab3a68a5fadae45807b8aa4e40cae720718b2d4` — **MATCH**
  - `features_val.npz` (`654` samples): `6c5d2a0ddd937d568c10dbfb3620537da6b0178280ee347937c825f2c35bca38` — **MATCH**
  - `features_test.npz` (`1,161` samples): `02bdad8f16e31496a3f020977914a182632d542b1837c7529fd66389fe2ca394` — **MATCH**
- **Prediction Consistency:** `pipe.predict(X)` vs `np.argmax(pipe.predict_proba(X), axis=1)` produced **0 disagreements** across `train` (3,841), `val` (654), and `test` (1,161).
- **Portability / External Coupling (`AUD-11-03`):** Model `.joblib`, `.npz`, `classes.json`, and `metadata.json` require no external module files for vector classification, while raw-image landmark extraction/inference depends on `config.HAND_LANDMARKER_TASK` (`machine_learning/ui/models/hand_landmarker.task`) and `data/split/`.

---

## G. ML Quality

### G.1. Independently Recomputed vs Reported Metrics

| Split | Samples (Subjects) | Live Accuracy | Live Macro-F1 | Matches `evaluation_*.json`? |
|---|---:|---:|---:|---|
| Train (`features_train.npz`) | `3,841` (`A, B, C`) | `1.000000` | `1.000000` | N/A (in-sample fit) |
| Validation (`features_val.npz`) | `654` (`A, B, C`) | `0.992355` | `0.993187` | **Exact match** (`val_accuracy`, `val_macro_f1`, `evaluation_val.json`) |
| Test (`features_test.npz`) | `1,161` (`D`) | `0.938846` | `0.935914` | **Exact match** (`evaluation_test.json`) |

### G.2. Confusion & Per-Class Analysis (`Test` — Unseen Subject `D`, 1,161 Samples)

- **Strongest Classes:** `SCROLL_LEFT` (`P=0.9913`, `R=1.0000`, `F1=0.9956`), `ZOOM_OUT` (`P=0.9818`, `R=1.0000`, `F1=0.9908`), `CLICK` (`P=0.9918`, `R=0.9680`, `F1=0.9798`), `MOUSE_LEFT` (`P=0.9722`, `R=0.9633`, `F1=0.9677`).
- **Weakest Class (`MOUSE_UP`, `102` support):** `Precision=0.9359`, **`Recall=0.7157`**, `F1=0.8111` (73/102 correct). Per `evaluation_test.json` confusion matrix (`row 4`): **14** predicted as `SCROLL_UP`, **14** predicted as `ZOOM_IN`, **1** predicted as `SCROLL_RIGHT`.
- **Second Weakest (`MOUSE_RIGHT`, `112` support):** `Precision=1.0000`, **`Recall=0.8393`**, `F1=0.9126` (94/112 correct; `row 3`: **18** predicted as `SCROLL_RIGHT`).
- **Downward Extraction Drop:** While extracted `MOUSE_DOWN` (`F1=0.9308`) and `SCROLL_DOWN` (`F1=0.9418`) classify well when landmarks succeed, MediaPipe `HandLandmarker` failed to detect hands on `33.7%` of `MOUSE_DOWN` (`204/606` raw missed) and `31.5%` of `SCROLL_DOWN` (`192/609` raw missed) due to inverted/downward hand orientation (`PHASE_8_FINAL_RESEARCH_REPORT.md` §3.2, `extraction_summary`).
- **Root-Cause Evidence:** Confusion errors cluster cleanly between 1-finger pointing (`MOUSE_*`) vs 2-finger scrolling (`SCROLL_*`) along matching axes (`MOUSE_RIGHT -> SCROLL_RIGHT`: 18; `MOUSE_UP -> SCROLL_UP`: 14; `MOUSE_DOWN -> SCROLL_DOWN`: 6) and foreshortened `MOUSE_UP -> ZOOM_IN`: 14. Offline test accuracy (`93.88%` on Subject `D`) demonstrates cross-subject generalization across `A/B/C -> D` static photos, but **does not prove live continuous webcam accuracy across arbitrary lighting, backgrounds, motion blur, or user hand poses.**

---

## H. Virtual Mouse Safety (`gesture_manager.py`, `virtual_mouse.py`)

Verified via source inspection and `test_phase7_virtual_mouse.py` (6 passed) + `test_phase9_safety_and_cli.py` (25 QA-A02 safety tests passed, `DryRunMouseBackend` only):
- **Safe Default Mode (`DRY-RUN`):** `run_virtual_mouse(..., live: bool = False)` and CLI `--live` (`action="store_true"`) instantiate `DryRunMouseBackend()` by default; OS `Win32MouseBackend` (`SendInput`) is unreachable unless `--live` is explicitly supplied.
- **Coordinate Validation (`QA-A02`):** `CursorSmoother._to_finite_float` rejects `NaN`, `+Inf`, `-Inf`, `bool`, `np.bool_`, `str`, `None`; `map_normalized_to_screen` and `update` return `None` while preserving prior `_smooth_x`/`_smooth_y`; finite out-of-ROI coordinates clamp cleanly to `[0, screen - 1]`; invalid screen dimensions (`<= 0`, `bool`) or invalid ROI/EMA/deadzone parameters raise `ValueError`. `GestureCommandManager._step_landmark` rejects invalid/malformed coordinates (`MOVE_INVALID` / `DRAG_INVALID`, `executed=False`) with zero `backend.move_to` calls.
- **Debounce, Cooldown, Drag & Failsafe:** Verified by tests: discrete gestures (`CLICK`, `ZOOM_IN`, `ZOOM_OUT`) enforce anti-repeat latching until `release_frames_required` non-matching frames plus cooldowns; `MOUSE_DOWN` drag mode releases held mouse button on `None`/gesture switch/`set_paused(True)`/`reset_all()`; `NO_HAND`/`None` resets cursor smoother and releases drag (`0` unintended actions); `check_corner_failsafe` triggers at top-left `(x <= 2, y <= 2)`.

---

## I. Security and Robustness

- **Confirmed Vulnerabilities:** None (`0` Critical/High/Medium).
- **Input & CLI Robustness:**
  - `predict.py` and `camera_test.py` wrap operational failures (`FileNotFoundError`, `IsADirectoryError`, `CorruptImageError`, `ValueError`, `OSError`, `RuntimeError`) via `parser.error(...)` (exit `2`, no raw tracebacks). `collect_dataset.py` and `split_dataset.py` inside `Danh-model/` also exit `2` cleanly with pre-creation validation and overwrite refusal.
  - **Gap (`AUD-11-01`, Low):** `virtual_mouse.py:426-434` leaves `run_virtual_mouse(...)` unguarded in `main()`, exposing a raw `RuntimeError` traceback on unavailable webcam (`exit=1`).
- **Path, Image, & Metadata Hardening:**
  - `dataset.read_image_bgr` validates existence, directory vs file, non-empty bytes, and `cv2.imdecode` before inference.
  - `predict.py` strictly validates `classes.json`, `metadata.json` (`feature_dim`, `classes`, `sklearn_version` major.minor match), and `pipeline.classes_`.
  - `Danh-model/collect_dataset.py` checks existing filenames before writing (`next_unique_image_path`); `Danh-model/split_dataset.py` refuses overwriting existing non-empty `output_dir`.
- **Dependency Pinning:** 8/8 packages strictly pinned (`==`) in `Danh-model/requirements.txt`; `pip check` clean.
- **Serialization Trust Boundary (`AUD-11-04`, Info):** `joblib.load()` uses pickle deserialization; artifacts are local and repo-generated, with no network download path in `Danh-model/`.

---

## J. Findings Register (`Danh-model/` Scope)

| ID | Severity | Finding | Evidence | Status | Recommendation |
|---|---|---|---|---|---|
| **AUD-11-01** | **LOW** | `virtual_mouse.py` leaks raw `RuntimeError` traceback (`exit=1`) when webcam/init fails | Probe: `python Danh-model\virtual_mouse.py --camera 99 --no-window --max-frames 1` -> `exit=1`, `Traceback` + `RuntimeError: Cannot open webcam index 99`; code at `virtual_mouse.py:426-434` | **OPEN** | In future FIX phase, wrap `run_virtual_mouse(...)` in `try...except (ValueError, OSError, RuntimeError) as exc: parser.error(str(exc))` + add CLI test. |
| **AUD-11-02** | **LOW** | Historical stale metrics/status in older docs inside `Danh-model/reports/` | `qa_test_report.md:1-26` states `55 passed, 1 failed`; `QA_FOLDER_VERIFICATION_REPORT.md:145,201` still mentions `OBS-D1` and `103 passed`; `PHASE_8_FINAL_RESEARCH_REPORT.md:184` states `103 passed` | **OPEN** | Mark older reports as historical snapshots in a cleanup commit or regenerate summary banner. |
| **AUD-11-03** | **INFO** | Runtime dependence on shared `hand_landmarker.task` and repo `data/split/` | `Danh-model/config.py:10-17` points outside `Danh-model/` for task model and dataset | **ACCEPTED** | Keep documented in `README.md`; bundle `hand_landmarker.task` inside `Danh-model/` only if standalone distribution is needed. |
| **AUD-11-04** | **INFO** | `joblib.load()` deserialization requires trusted `.joblib` artifacts | `predict.py`, `evaluate.py` call `joblib.load(model_path)` | **ACCEPTED** | Keep artifacts local/trusted; avoid loading unverified user `.joblib` files. |
| **AUD-11-05** | **INFO** | `MOUSE_UP` recall `71.57%` on Subject D; ~32–34% raw MediaPipe miss rate on downward gestures | `evaluation_test.json` (`MOUSE_UP` 73/102) & `feature_extraction_summary.json` | **ACCEPTED LIMITATION** | Collect more varied `MOUSE_UP`/`MOUSE_RIGHT`/downward samples and consider finger-separation/angle features in future ML iteration. |
| **QA-A01, QA-A02, ART-01** | — | Prior CLI, cursor smoother, and calibrated model artifact findings | Verified via Phase 9/6 tests & direct probes (`143/143`) | **VERIFIED CLOSED** | — |
| **QA-A03, QA-A04, QA-A05** *(in `Danh-model/`)* | — | Module-scoped collector/splitter (`Danh-model/collect_dataset.py`, `split_dataset.py`) | Verified via 11 tests (`test_phase10_dataset_workflow.py`) + direct CLI probes | **VERIFIED CLOSED** *(module-scoped)* | — |

---

## K. Limitations

1. **Human-in-the-loop real-time evaluation:** Not performed; offline test accuracy (`93.88%`) and static-image `VIDEO`-mode smoke tests do not guarantee continuous live webcam performance.
2. **Live OS mouse control (`--live`):** Deliberately barred by audit safety policy; `Win32MouseBackend` (`SendInput`/`SetCursorPos`) behavior on Windows desktop was reviewed statically only.
3. **Code coverage:** Line/branch coverage percentage was not measured (`pytest-cov` not installed).
4. **Cross-platform & Python version matrix:** Verified only on Windows 64-bit / Python `3.14.8` (not tested on Python `3.10–3.13`, Linux, or macOS; `Win32MouseBackend` is Windows-only).
5. **Hardware webcam capture (`collect_dataset.py` GUI):** Interactive `cv2.imshow` / keyboard loop was not tested against physical webcam hardware in this audit.

---

## L. Final Acceptance Decision (`Danh-model/` ONLY)

**VERDICT: PASS WITH WARNINGS**

`Danh-model/` passes all automated quality gates (**143/143** pytest cases, **0** failures, **0** xfails), maintains complete model-artifact, metadata, manifest, and dataset split integrity (`0` `predict`/`predict_proba` disagreements across `5,656` extracted samples; `99.24%` validation / `93.88%` unseen-subject test accuracy), enforces `DRY-RUN` and finite-coordinate virtual mouse guardrails, and cleanly isolates its new `collect_dataset.py` and `split_dataset.py` workflow utilities.

Acceptance carries non-blocking **warnings** due to one minor raw traceback path in `virtual_mouse.py` (`AUD-11-01`, Low), historical documentation drift (`AUD-11-02`, Low), weaker `MOUSE_UP` (`71.57%`) recall on unseen subject `D` (`AUD-11-05`), and the unverified live hardware/desktop execution (`--live` mouse & continuous human webcam session). Repository-wide status is outside Phase 11 scope and is intentionally not declared here.

---

## M. Recommended Next Steps (`Danh-model/` ONLY)

1. *(If user authorizes FIX mode for `Danh-model/`)* Guard `run_virtual_mouse(...)` in `Danh-model/virtual_mouse.py:426-434` with `try...except (ValueError, OSError, RuntimeError) as exc: parser.error(str(exc))` + regression test to close **`AUD-11-01`**.
2. Mark historical report snapshots (`qa_test_report.md` §§1–9, stale bullets in `QA_FOLDER_VERIFICATION_REPORT.md` / `PHASE_8_FINAL_RESEARCH_REPORT.md`) as superseded to close **`AUD-11-02`**.
3. Run a controlled human-in-the-loop webcam + `--live` workstation validation session (`virtual_mouse.py --live --threshold 0.65`) before practical desktop deployment.
4. *(Future ML improvement)* Collect additional varied samples for `MOUSE_UP`, `MOUSE_RIGHT`, `MOUSE_DOWN`, and `SCROLL_DOWN`, and evaluate adding geometric finger-spread features (`Landmark 8 ↔ Landmark 12`) to reduce `MOUSE_*` vs `SCROLL_*` confusion.
5. *(Optional CI hardening)* Measure branch/line coverage with `pytest-cov` and verify dependencies on Python `3.10–3.13` if multi-version compatibility continues to be advertised.
