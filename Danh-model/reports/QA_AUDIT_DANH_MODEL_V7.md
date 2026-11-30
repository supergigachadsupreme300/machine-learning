> **SUPERSEDED (historical snapshot as of prior 11-class / earlier QA cycle).** Current authoritative state (2026-11-30, 12 classes including `RIGHT_CLICK`, `best_svm_pipeline.joblib` SHA-256 `0a65457419156ecaa6138fb85fd304b03b3989751f6c4d9ce3f02c9285bf367d`): see `PHASE20_LOW_INFO_CLOSURE_REPORT.md` and `PHASE21_RIGHT_CLICK_ACCEPTANCE_REPORT.md`.

# QA Testing Report — Danh-model (V7)

**Mode:** AUDIT MODE (read-only; no source, config, model, dataset or existing report edits)
**Scope:** `D:\MayHoc\machine-learning\Danh-model\` only
**Date:** 2026-11-30
**Runtime:** Windows 64-bit, Python 3.14.8 (`C:\Python314\python.exe`), pytest 9.1.1, sklearn 1.9.1, mediapipe 0.10.35; `pip check` → `No broken requirements found`
**Prior report:** `QA_AUDIT_DANH_MODEL_V6.md` (168/168, 2026-11-26) — superseded by the 12-class migration completed during this cycle.

> **Important context:** the workspace was actively changing during this audit. At the start, `config.CLASSES` had 12 labels while shipped artifacts had 11; a fully trained 12-class candidate (`models/candidate_12class/`) was then promoted to `models/` mid-run (20:58–20:59 local). All results below are from the **final, stable state** after promotion. Both the broken intermediate state and the fixed final state are recorded as evidence.

---

## 1. Executive Summary

| Item | Result |
|---|---|
| Final automated suite (stable state) | **262 passed, 0 failed, 0 skipped, 0 xfailed** in `88.90 s` |
| Intermediate suite (pre-promotion) | 250 passed, 11 failed — all failures caused by the 11-vs-12 class mismatch |
| Intermediate suite (during promotion) | 261 passed, 1 failed — transient config/artifact race; isolated re-run of that test: PASS |
| Independent artifact checks | **48/48 PASS** (SHA-256, counts, splits, metadata, metrics recomputed, predict/proba agreement) |
| Independent metric recomputation | Test acc `0.955109`, macro-F1 `0.956276` (2,985 samples) and Val acc `0.991114`, macro-F1 `0.991446` (1,463 samples) — all match `evaluation_*.json` and `metadata.json` exactly |
| Real-image end-to-end CLI | PASS — `predict.py` on a real test image returned `CLICK`, conf `0.9774`, exit `0` |
| Negative CLI probes | 5/5 exit `2`, no traceback |
| Overall result | **PASS WITH WARNINGS** — functional gates green; real defects remain in non-default/adjacent code paths and in training methodology |

**Main risks:** one HIGH CV-leakage defect in `train.py`, one HIGH data-quality defect in `collect_dataset.py` (HUD text burned into saved training images), plus several MEDIUM/LOW confirmed issues. None affect the current production inference artifact. Live webcam/human accuracy and OS-level `--live` mouse control remain unverified by policy.

---

## 2. Test Statistics

| Metric | Count |
|---|---:|
| Automated pytest cases (final) | 262 |
| PASS | 262 |
| FAIL | 0 |
| Independent artifact/probe checks PASS | 48 + 5 CLI + 1 real-image CLI |
| BLOCKED (`--live` OS mouse by audit policy) | 1 |
| NOT RUN (human/webcam, coverage, version/OS matrix) | 3 |

Reproduce:
```powershell
cd D:\MayHoc\machine-learning
& 'C:\Python314\python.exe' -m pytest Danh-model/tests -q -ra --tb=short
```

---

## 3. Defect Summary

| ID | Severity | Module | Description | Status |
|---|---|---|---|---|
| QA7-01 | **HIGH** | `train.py:499-539` | CV leakage: tilt augmentation applied before `StratifiedKFold`, so near-duplicate rotated copies land in both train and validation folds; ~60% of CV-val rows have their original in the same fold's train set. `cv_best_macro_f1`, `cv_results.csv` and grid search selection are optimistically biased. | **OPEN** — no test covers this |
| QA7-02 | **HIGH** | `collect_dataset.py:230-285` | HUD/label text drawn in-place onto `frame` before `cv2.imencode()` on the default `show_window=True` path → label text and an incrementing counter are burned into saved training images. | **OPEN** — current dataset samples show no text (collected with `--no-window` or before the bug), so no artifact corruption observed, but default CLI path is affected |
| QA7-03 | MEDIUM | `train.py:490-505,617-618` | Tilt augmentation silently skipped for unknown class names and when `allow_subset_classes=True`, while metadata still records the requested angles → false provenance. | **OPEN** |
| QA7-04 | MEDIUM | `extract_features.py:276-292` | Corrupt/unreadable `extraction_manifest.json` is silently replaced with `{}`, destroying provenance for all other splits; valid caches then fail validation. | **OPEN** |
| QA7-05 | MEDIUM | `collect_dataset.py:200-224` | `cv2.VideoCapture` handle leaked when camera-open fails or directory creation raises before `try/finally`. | **OPEN** |
| QA7-06 | MEDIUM | `diagnostic_telemetry.py:280-285` | Any `OSError` on write/flush silently sets `_closed=True`; all later `record_frame()` calls are dropped with no warning, and counters are mutated before the failed write. | **OPEN** |
| QA7-07 | LOW | `gesture_manager.py:446-506` | `MOUSE_DOWN` (drag) → `CLICK` switch releases drag and fires `left_click()` in the same frame → unintended click at drop location. Decision/test needed. | **OPEN** |
| QA7-08 | LOW | `normalization.py:41,66-72` | Complex-valued landmark arrays pass the numeric check and are silently cast to float32 (imaginary part discarded) with only a `ComplexWarning`. | **OPEN** |
| QA7-09 | LOW | `predict.py:1,106-165,494-570` | Module docstring claims temporal stabilization; `GestureSmoother` exists but `GesturePredictor.predict_bgr()` never uses it. | **OPEN** (documentation) |
| QA7-10 | LOW | `extract_features.py:194` | Cache `paths` store basename only → same filename in two class folders is indistinguishable. | **OPEN** |
| QA7-11 | LOW | `train.py:570-571` vs `evaluate.py:228-233` | Inconsistent zero-division policy (`warn` vs explicit `0`) between training and evaluation metrics. | **OPEN** |
| QA7-12 | INFO | `gesture_manager.py` / `diagnostic_telemetry.py` | `requested_coordinates` actually reports post-action cursor position; non-finite floats serialize as bare `NaN` (strict JSON parsers reject). | **OPEN** |
| AUD-11-02 | LOW | `reports/` | Historical reports still contain superseded metrics (11-class/103-pass snapshots) without clear `SUPERSEDED` headers in every file. | **OPEN** (docs) |

No CRITICAL defect. Two HIGH defects are confirmed by code inspection and read-only reproduction. The final production artifact itself is healthy.

---

## 4. Detailed Findings (highest priority)

### QA7-01 — HIGH: CV leakage from train-only augmentation
`train.py:508-511` augments `X_train` with rotated near-duplicates, then `train.py:520,525-539` splits that augmented array with `StratifiedKFold(shuffle=True, random_state=42)` and feeds it to `GridSearchCV`. Read-only reproduction on the current cache (7,420 base → 15,256 augmented rows): in each of 5 folds, 1,828–1,829 of ~3,051 validation rows had their original sample present in that fold's training set (~59.9%). A controlled 3-fold run showed macro-F1 0.9772 (base-only) vs 0.9787 (leaky). **Impact:** CV score and hyperparameter selection are optimistically biased; final val/test numbers are unaffected. **Fix direction:** group by base sample (e.g. `GroupKFold`) so augmented copies never cross a fold boundary, or augment only the training portion inside each fold. Add a regression test asserting zero base-sample overlap between fold train/val sets.

### QA7-02 — HIGH: label text burned into captured training images
`collect_dataset.py:241-268` draws member/label, a changing image counter, and key hints via `cv2.putText()` **directly onto `frame`**. `collect_dataset.py:277-285` then passes that same mutated frame to `save_frame_image()` → `cv2.imencode()`. Verified in memory that `putText` mutates its input (445 changed pixels). Default CLI uses `show_window=not --no-window` (line 366), so the default path is affected. A sample scan of current `data/raw/**` and `data/split/**` images found **0/36** images with green/yellow HUD-like pixels in the text ROI, so existing data appears clean; the defect is latent in the default capture path. **Fix direction:** save a copy of the frame before overlay, e.g. `save_frame_image(frame.copy(), ...)` or draw the HUD on a separate display frame.

### QA7-04 — MEDIUM: corrupt manifest silently wipes provenance
`extract_features.py:280-292`: on `JSONDecodeError`/`OSError`, `manifest = {}`; the file is then overwritten with only the current split. A later `verify_feature_cache_manifest("train")` raises even though the cache is intact. Fail-loud is the documented policy elsewhere; this path violates it.

---

## 5. Security Findings

- No confirmed security vulnerability in scope (0 CRITICAL/HIGH security issues).
- Default virtual-mouse path is DRY-RUN; `--live` is explicit opt-in and was not executed. No OS mouse/keyboard event was generated by this audit.
- `joblib.load()` trust boundary acknowledged (local/repo-generated artifacts only).
- No DB, API, auth or network surface exists in this module.

---

## 6. Regression Results

| Check | Result |
|---|---|
| Full suite, final stable state | **PASS — 262 passed, 0 failed** (88.90 s) |
| Full suite, pre-promotion broken state | FAIL — 250 passed / 11 failed (all 11 caused by 11-vs-12 class mismatch) |
| Artifact contract probe (48 checks) | PASS 48/48 after promotion; FAIL 47/48 before (`config.CLASSES == classes.json`) |
| Real-image CLI (`predict.py`, CLICK image) | PASS — label `CLICK`, conf `0.9774`, exit `0` |
| Negative CLI matrix (5 scripts) | PASS — all exit `2`, no traceback |
| `pip check` | PASS |

The two intermediate failures are explained by promotion ordering, not by product defects: the 12-class model/`classes.json` were promoted before `config.py` was updated in one test process's view, producing an expected class-mismatch error; the isolated failing test passed on re-run and the final full suite is fully green.

---

## 7. Limitations

1. `--live` desktop mouse control BLOCKED by audit policy; only `DryRunMouseBackend`/mocks exercised.
2. No human performer or physical webcam session; continuous realtime accuracy unverified (offline 95.51% test accuracy is not proof of live performance).
3. No line/branch coverage (`pytest-cov` not installed).
4. Windows / Python 3.14.8 only; README's 3.10–3.13 claim untested. `Win32MouseBackend` is Windows-only.
5. `evaluation_test.json` currently reports 15 keys under `per_class_report` (14 per-class dicts + a `macro avg` entry); the metric totals recompute correctly, but consumers must filter dict-valued entries.
6. The workspace changed during the audit; conclusions reflect the final stable state recorded by file mtimes at 20:58–20:59 local.

---

## 8. Final Assessment

**PASS WITH WARNINGS for `Danh-model/`.**

All automated quality gates pass in a fresh, stable run (262/262), the shipped artifacts are internally consistent and independently verified (48/48), and real-image inference works end-to-end. However, this audit uncovered two previously unreported HIGH defects outside the regression suite's coverage: CV leakage in the training pipeline (QA7-01) and HUD text contamination on the default dataset-collection path (QA7-02). Neither affects the current production model artifact, but both should be fixed before the next retrain/data-collection cycle. No release blocker exists for the current inference artifact.

### Recommended next steps
1. Fix QA7-01 before the next `train.py` run; add a fold-overlap regression test.
2. Fix QA7-02 before any further dataset collection; verify newly captured images contain no HUD pixels.
3. Address QA7-03/04/05/06 (fail-loud and resource handling) in a controlled patch with tests.
4. Update README to state 12 classes / `RIGHT_CLICK` and add `SUPERSEDED` headers to remaining stale reports (AUD-11-02).
5. Controlled human-in-the-loop session: `camera_test.py` → `virtual_mouse.py --live --threshold 0.65` with the Phase 13 checklist.
