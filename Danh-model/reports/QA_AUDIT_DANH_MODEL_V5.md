> **SUPERSEDED (historical snapshot as of prior 11-class / earlier QA cycle).** Current authoritative state (2026-11-30, 12 classes including `RIGHT_CLICK`, `best_svm_pipeline.joblib` SHA-256 `0a65457419156ecaa6138fb85fd304b03b3989751f6c4d9ce3f02c9285bf367d`): see `PHASE20_LOW_INFO_CLOSURE_REPORT.md` and `PHASE21_RIGHT_CLICK_ACCEPTANCE_REPORT.md`.

# QA Testing Report — Danh-model (V5)

**Mode:** AUDIT MODE (read-only; no source, artifact, dataset, or configuration modified)
**Scope:** `Danh-model/` only
**Date:** 2026-11-26T11:50Z
**Baseline:** HEAD `37a0de5`; Phase 12 fixes applied by the module owner
**Prior audit:** `QA_AUDIT_DANH_MODEL_V4.md` (two LOW findings open)
**Raw output:** `reports/danh_model_pytest_output.txt`

---

## 1. Executive Summary

- **Module:** `Danh-model/` — MediaPipe + calibrated SVM classifier, realtime display, dry-run virtual mouse, module-local dataset scripts.
- **Version:** `37a0de5`, Windows / Python 3.14.8.
- **Scope:** Full module suite, independent retest of AUD-11-01 and AUD-12-01 fixes, CLI boundary probes, malformed-coordinate matrix, and artifact hash verification.
- **Overall result:** **PASS WITH WARNINGS** — all defects in this folder are closed; only documentation staleness (LOW) and accepted INFO items/limitations remain.
- **Main risks:** None blocking. Historical reports still contain obsolete snapshots; live/human realtime accuracy remains unverified.

---

## 2. Test Statistics

| Metric | Count |
|---|---:|
| Total test cases | 185 |
| PASS | 180 |
| FAIL | 0 |
| XFAIL | 0 |
| BLOCKED (`--live`) | 1 |
| NOT RUN (environment/human-dependent) | 4 |

| Source | Cases | Result |
|---|---:|---|
| `python -m pytest Danh-model/tests -q` | 159 | 159 passed, 0 failed, 0 xfailed, 68.18 s |
| CLI boundary probes | 4 | 4 passed |
| Malformed/valid `index_tip` matrix | 11 | 11 passed |
| Artifact SHA-256 checks | 6 | 6 matched Phase 12 values |
| Safety-blocked / not-run | 5 | 1 blocked (`--live`), 4 environment/human-dependent |

---

## 3. Defect Summary

| ID | Severity | Module | Description | Status |
|---|---|---|---|---|
| AUD-11-01 | LOW | `virtual_mouse.py` | Camera-open failure leaked `RuntimeError` traceback | **CLOSED — independently retested** |
| AUD-12-01 | LOW | `gesture_manager.py` | Drag start raised `IndexError` on malformed `index_tip` | **CLOSED — independently retested** |
| AUD-11-02 | LOW | docs | Historical reports contain stale snapshots | OPEN (documentation only) |
| AUD-11-03 | INFO | config | Shared `.task` model and root `data/split` dependency | ACCEPTED |
| AUD-11-04 | INFO | artifact | Trusted local `joblib.load()` boundary | ACCEPTED |
| AUD-11-05 | INFO | ML quality | `MOUSE_UP` recall 71.57%; downward detection rate ~31–34% | ACCEPTED |
| ART-01 / QA-A01 / QA-A02 / QA-A03/A04/A05 | MED/LOW | Danh-model | Previously closed robustness/workflow findings | CLOSED & covered by 159 tests |

No CRITICAL, HIGH, or MEDIUM defect is open in `Danh-model/`.

---

## 4. Detailed Findings

### AUD-11-01 — CLOSED (fix verified)

- **Original repro:** `python Danh-model/virtual_mouse.py --camera 99 --no-window --max-frames 1` → exit 1 + `RuntimeError` traceback.
- **Retest this cycle:** exit **2**, no `Traceback`, stderr `virtual_mouse.py: error: Cannot open webcam index 99`.
- **Adjacent probes:** `--camera -1` → exit 2 clean; `--threshold 1.5` → exit 2 clean; valid 3-frame dry-run → exit 0.
- **Evidence:** CLI probe table above; Phase 12 added 3 regression tests now included in the 159-test suite.
- **Assessment:** Fix is correct and confined to camera init/`main()` error handling; DRY-RUN default unchanged.

### AUD-12-01 — CLOSED (fix verified)

- **Original repro:** `GestureCommandManager(... pointer_mode="landmark", mouse_down_mode="drag").handle_prediction("MOUSE_DOWN", index_tip=())` → `IndexError`.
- **Retest matrix (11 cases):**
  - Malformed/non-finite tips `()`, `(1,)`, `(0.5,0.5,0.5)`, `"bad"`, `("0.5",0.5)`, `(True,0.5)`, `(nan,0.5)`, `(0.5,inf)` → all `DRAG_INVALID`, `executed=False`, `events=0`, `_is_dragging=False`.
  - Valid tips `None`, `[0.5,0.5]`, `(0.5,0.5)` → `DRAG_START`, one backend event, `_is_dragging=True`.
- **Evidence:** Source now reuses `_step_landmark()` before `mouse_down()` in `gesture_manager.py`; Phase 12 added 13 regression tests, all passing.
- **Assessment:** Guard is consistent with move/drag-move paths; no state corruption on invalid input.

### Remaining observation

**AUD-11-02 (LOW, documentation only).** Older sections of `qa_test_report.md`, the historical snapshot in `QA_FOLDER_VERIFICATION_REPORT.md`, and `PHASE_8_FINAL_RESEARCH_REPORT.md` still show superseded figures (e.g., 55 passed / 1 failed). Current banners point readers to newer reports, but the stale text remains. Suggest archiving or adding a `SUPERSEDED` header to those sections. No code/data risk.

---

## 5. Security Findings

- No confirmed vulnerabilities in scope.
- No changes to source/artifacts during this audit (`git diff` empty for tracked files).
- INFO: `joblib.load()` on an untrusted file could execute code; the shipped model is local/trusted.
- `--live` remains explicit-opt-in and was not executed; dry-run behavior verified (0 unintended OS actions in tests).
- No DB/API/authentication surface exists in this module.

---

## 6. Regression Results

| Check | Result |
|---|---|
| Full `Danh-model` suite | PASS — 159 passed, 0 failed, 0 xfailed |
| Phase 12 regression file (16 tests, included above) | PASS |
| AUD-11-01 CLI retest | PASS — exit 2, no traceback |
| AUD-12-01 malformed-tip matrix | PASS — 11/11 |
| Artifact SHA-256 (model, 3 caches, metadata, manifest) | PASS — all 6 match Phase 12 values |
| Valid dry-run CLI | PASS — exit 0 |

All previously closed findings (ART-01, QA-A01, QA-A02, QA-A03/A04/A05) remain green.

---

## 7. Limitations

- `--live` desktop mouse control BLOCKED by audit policy; only DryRunBackend/mocks exercised.
- No human performer or physical camera capture; realtime gesture accuracy unverified.
- No line/branch coverage (`pytest-cov` absent).
- Windows / Python 3.14.8 only; README's 3.10–3.13 support claim unverified.
- Repository-wide gate remains broken because `Quy-model/tests/` is missing; out of this audit's scope.

---

## 8. Final Assessment

**PASS WITH WARNINGS for `Danh-model/`.** All functional and robustness defects in this folder are closed and independently retested; 159/159 tests pass with unchanged model/dataset hashes. Remaining items are one LOW documentation issue, three accepted INFO observations, and environmental limitations. No release blocker exists within `Danh-model/`.
