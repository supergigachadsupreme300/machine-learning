# QA Testing Report — Danh-model (V4)

> **SUPERSEDED.** Phase 12 fixed AUD-11-01 and AUD-12-01; independent retest passes 159/159 tests.
> See [`QA_AUDIT_DANH_MODEL_V5.md`](QA_AUDIT_DANH_MODEL_V5.md).

**Mode:** AUDIT MODE (read-only; no source, artifact, dataset, or configuration was modified)
**Scope:** `Danh-model/` only
**Date:** 2026-11-26T11:31Z
**Baseline:** HEAD `37a0de5`; suite re-executed this cycle → **143 passed in 103.09 s**
**Prior audit:** `PHASE_11_INDEPENDENT_ACCEPTANCE_AUDIT_REPORT.md` (PASS WITH WARNINGS; AUD-11-01)
**Raw output:** `reports/danh_model_pytest_output.txt`

---

## 1. Executive Summary

- **Project / module:** `Danh-model/` — 11-class MediaPipe landmark + calibrated SVM recognizer, realtime display, dry-run virtual mouse, and module-local dataset collector/splitter.
- **Version:** `37a0de5`, Windows / Python 3.14.8.
- **Scope:** Full module suite, negative CLI probes, cursor-command malformed-input probes, and regression verification of all previously closed findings.
- **Overall result:** **PASS WITH WARNINGS** — no High/Critical defects; two LOW robustness findings (one confirmed from Phase 11, one new).
- **Main risks:** traceback leakage on a camera-open error path; an unguarded index-tip access on drag start. Both are low-likelihood in the normal pipeline.

---

## 2. Test Statistics

| Metric | Count |
|---|---:|
| Total test cases | 194 |
| PASS | 186 |
| FAIL (defect-revealing cases) | 3 |
| XFAIL | 0 |
| BLOCKED (`--live`) | 1 |
| NOT RUN (environment/human-dependent) | 4 |

| Source | Cases | Result |
|---|---:|---|
| `python -m pytest Danh-model/tests -q` | 143 | 143 passed, 0 failed, 0 xfailed |
| Targeted CLI probes | 6 | 5 passed, 1 defect (AUD-11-01) |
| Malformed `index_tip` probes | 40 | 38 passed, 2 defects (AUD-12-01) |
| Safety-blocked / not-run | 5 | 1 blocked (`--live`), 4 environment/human-dependent |

---

## 3. Defect Summary

| ID | Severity | Module | Description | Status |
|---|---|---|---|---|
| AUD-11-01 | LOW | `virtual_mouse.py` | Invalid camera index leaks `RuntimeError` traceback (exit 1) instead of clean CLI exit 2 | CONFIRMED (from Phase 11) |
| AUD-12-01 | LOW | `gesture_manager.py` | Drag start directly indexes `index_tip[0]/[1]`, raising `IndexError` on malformed tuples | NEW — OPEN |
| ART-01 | MEDIUM | model artifact | Artifact drift / predict-proba disagreement | CLOSED & retested |
| QA-A01 | LOW | CLI | Raw tracebacks for file/camera errors in `predict.py`/`camera_test.py` | CLOSED & retested |
| QA-A02 | LOW | cursor smoother | `NaN`/`Inf` coords clamped to screen corner | CLOSED & retested |
| QA-A03/A04/A05 | MED/LOW | Danh-local dataset scripts | cp1252 splitter, wrong collector layout, overwrite traceback | CLOSED in Danh-model copies & retested |

---

## 4. Detailed Findings

### AUD-11-01 — LOW: `virtual_mouse.py` camera-open error leaks traceback

- **Preconditions:** CLI invoked with an unavailable camera index.
- **Steps:** `python Danh-model/virtual_mouse.py --camera 99 --no-window --max-frames 1`.
- **Expected:** Clean `parser.error` message, exit 2, no traceback — consistent with `camera_test.py` and `collect_dataset.py`.
- **Actual:** Exit **1** with `RuntimeError: Cannot open webcam index 99` traceback.
- **Evidence:** Probe output this cycle: `vm_bad_camera exit=1 traceback=True`. Contrast: `camera_test.py --camera 99` → exit 2, clean; `collect_dataset.py --member A --camera 99` → exit 2, clean.
- **Impact:** Poor CLI UX and noisy automation logs; no functional/data risk.
- **Root cause:** `virtual_mouse.py` `main()` does not catch `RuntimeError` from camera open (unlike the other two entry points fixed in Phase 9.3).
- **Suggested fix:** Wrap camera initialization in `try/except (OSError, RuntimeError)` → `parser.error(str(exc))`.

### AUD-12-01 — LOW: drag start crashes on malformed `index_tip`

- **Affected code:** `Danh-model/gesture_manager.py:413-415` (`handle_prediction`, drag-start branch).
- **Preconditions:** `CommandConfig(pointer_mode="landmark", mouse_down_mode="drag")`; `GestureCommandManager` using a dry-run backend.
- **Steps:** Call `handle_prediction("MOUSE_DOWN", index_tip=tuple())` or `index_tip=(1,)`.
- **Expected:** Reject malformed coordinates cleanly (`DRAG_INVALID`, `executed=False`, zero mouse actions), consistent with `_step_landmark()` at lines 339-348 which already validates tuple length and finiteness.
- **Actual:** `IndexError: tuple index out of range` from the direct `index_tip[0]`, `index_tip[1]` access on line 414.
- **Evidence:** In-process probe:
  ```text
  MOUSE_DOWN landmark tip=()   -> EXC IndexError: tuple index out of range
  MOUSE_DOWN landmark tip=(1,) -> EXC IndexError: tuple index out of range
  MOUSE_DOWN landmark tip=(nan, 0.5) -> DRAG_START executed (update() safely returns None)
  ```
  Parallel cases with `pointer_mode="directional"` and valid 2-tuples all behave correctly; `MOUSE_UP`/`MOUSE_RIGHT` in landmark mode already return `MOVE_INVALID` for malformed tips.
- **Impact:** A malformed landmark tuple would crash the `--live` loop at drag start. In the real pipeline `index_tip` is always `(float(lm8.x), float(lm8.y))`, so likelihood is low; severity LOW.
- **Root cause:** Drag-start path bypasses the `_step_landmark()` guard added for QA-A02; only the drag-move path uses it.
- **Suggested fix:** Reuse `_step_landmark(index_tip)` in the drag-start branch; if `invalid_reason` is not None, return `ActionOutcome("DRAG_INVALID", False, ...)` and do not call `mouse_down()`.

### Previously closed findings — regression verified

- 143 tests pass, including 29 Phase 9 safety/CLI tests and 11 Phase 10 workflow tests.
- Artifact is `CalibratedClassifierCV`, 0 `predict()`/`predict_proba()` disagreements across 5,656 samples; metrics match shipped reports exactly (test 0.938846 / macro-F1 0.935914).
- Root dataset scripts remain out of scope and unchanged; Danh-local replacements stay green.

---

## 5. Security Findings

- No confirmed vulnerabilities in scope.
- INFO: `joblib.load()` on an attacker-controlled artifact could execute code; artifacts are local/trusted.
- INFO: `--live` explicit-opt-in default is preserved and was not exercised; dry-run is the default.
- No secrets/keys were found in Danh-model sources in earlier scans; no DB/API/auth surface exists.

---

## 6. Regression Results

| Check | Result |
|---|---|
| `python -m pytest Danh-model/tests -q` | PASS — 143 passed |
| `python -m pytest Danh-model/tests/test_phase10_dataset_workflow.py -q` | PASS — 11 passed (this cycle) |
| CLI negative probes (`predict`, `camera_test`, `collect_dataset`, `split_dataset`) | 5/6 clean exit 2; 1 failure → AUD-11-01 |
| Malformed `index_tip` matrix | 38/40 clean; 2 failures → AUD-12-01 |
| Artifact/metric parity | PASS — exact match, 0 disagreements |
| Unicode inference probe (Phase 11) | PASS — `CLICK`, conf 0.9012 |

---

## 7. Limitations

- `--live` mouse control deliberately BLOCKED; only DryRunBackend-based tests were run.
- No human performer or physical camera capture; realtime accuracy unverified.
- No coverage measurement (`pytest-cov` absent).
- Windows / Python 3.14.8 only; README's 3.10–3.13 support claim unverified.
- Repository-wide gate is currently broken because `Quy-model/tests/` is missing, but that module is outside this audit's scope.

---

## 8. Final Assessment

**PASS WITH WARNINGS for `Danh-model/`.** All 143 tests pass; all prior High/Medium findings in this folder are closed and independently retested. Two LOW robustness issues remain: AUD-11-01 (camera-error traceback in `virtual_mouse.py`) and the new AUD-12-01 (malformed `index_tip` on drag start). Both should be fixed in the next cleanup cycle, with regression tests added before removal of any guard.
