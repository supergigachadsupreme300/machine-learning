> **SUPERSEDED (snapshot lịch sử).** Số liệu trong file này phản ánh trạng thái tại thời điểm ghi. Trạng thái hiện hành: xem `QA_AUDIT_DANH_MODEL_V6.md` (168/168 tests).

# QA Folder Verification Report — `Danh-model/`

> **UPDATE (2026-11-26T10:21Z):** this folder now has 143 passing tests (Phase 10 added 11
> dataset-workflow tests). Repository gate is broken because `Quy-model/tests/` was deleted.
> See [`reports/QA_AUDIT_REPORT_V3.md`](../../reports/QA_AUDIT_REPORT_V3.md).
>
> **LATEST DANH-MODEL AUDIT (2026-11-26T11:31Z):** PASS WITH WARNINGS — 143/143 tests plus
> two LOW findings (AUD-11-01, AUD-12-01). See [`QA_AUDIT_DANH_MODEL_V4.md`](QA_AUDIT_DANH_MODEL_V4.md).

**Date:** 2026-11-26T08:30Z
**Folder:** `D:\MayHoc\machine-learning\Danh-model`
**Method:** read-only inspection + full pytest execution + CLI/runtime smoke + artifact cross-check
**Snapshot:** HEAD `37a0de5`; all QA work is untracked; no production source, artifact, or dataset was modified
**Raw pytest output:** `reports/danh_model_pytest_output.txt` (repository `reports/` folder)

---

## 1. Executive summary

| Item | Result |
|---|---|
| Full folder test suite | **103 passed, 0 failed, 0 xfailed, 0 errors** in **59.92 s** |
| Newest additions | Phase 6 real-time (2 tests), Phase 7 virtual mouse (6 tests), Phase 6 artifact contract (5 tests) — all green |
| Known previous defect ART-01 | **CLOSED** — production model retrained with calibrated pipeline; `predict()`/`predict_proba()` agree on all splits |
| Current test metrics | Accuracy **0.938846**, macro F1 **0.935914**, 1,161 subject-D samples — matches `reports/evaluation_test.json` exactly |
| Validation metrics | Accuracy **0.992355**, macro F1 **0.993187**, 654 samples — matches metadata |
| CLI smoke | 5/5 scripts respond to `--help`; real-image inference with Vietnamese filename succeeds |
| Runtime smoke | `camera_test.py` 5 frames, ~30 fps; `virtual_mouse.py` dry-run 5 frames, 0 actions, no failsafe trigger |
| Static check | 20 Python files compile cleanly |
| Gate verdict | **PASS — no open functional defects in this folder** |

---

## 2. Folder inventory and scope

58 files (excluding `__pycache__`) were inspected:

| Group | Contents |
|---|---|
| Top-level modules (10) | `config.py`, `dataset.py`, `normalization.py`, `extract_features.py`, `train.py`, `evaluate.py`, `predict.py`, `camera_test.py`, `gesture_manager.py`, `virtual_mouse.py` |
| Tests (10 files, 103 collected cases) | Phase 1, 2, 3, 5.1–5.4, 6 (independent + realtime), 7 (virtual mouse) |
| Models (7) | `best_svm_pipeline.joblib`, `classes.json`, `metadata.json`, `extraction_manifest.json`, three `features_*.npz` |
| Reports (24) | Evaluation JSON/CSV/text, confusion matrices, extraction summary, PHASE_0–8 reports, historical QA findings |
| Packaging/docs | `README.md`, `requirements.txt` |

All 20 Python files were parsed with `compile()` without writing bytecode; no syntax errors were found.

Out of scope in this cycle: human-in-the-loop realtime accuracy, live mouse control (`--live`), retraining, and verification of the Python 3.10–3.13 compatibility claim.

---

## 3. Environment

| Component | Version |
|---|---|
| Windows 64-bit / Python | 3.14.8 |
| pytest | 9.1.1 |
| NumPy / pandas | 2.5.4 / 2.3.3 |
| scikit-learn / joblib | 1.9.1 / 1.6.0 |
| OpenCV / MediaPipe | 5.0.0.93 / 0.10.35 |
| Matplotlib | 3.11.2 |

`python -m pip check` → `No broken requirements found`; the 8 pins in `requirements.txt` match the installed versions.

---

## 4. Test execution

```
cd D:\MayHoc\machine-learning
python -m pytest Danh-model/tests -q -ra --tb=short
→ 103 passed in 59.92s
```

| Test file | Collected cases | Area |
|---|---:|---|
| `test_phase1_critical.py` | 18 | BUG-01..04, BUG-11, Unicode reading, extraction guardrails |
| `test_phase2_robustness.py` | 33 | BUG-05, 07..10, CLI validation, normalization, smoother |
| `test_phase3_reproducibility.py` | 5 | BUG-06, BUG-12, version policy, artifact loading |
| `test_phase5_1_unicode_cli.py` | 4 | BUG-13, UTF-8 CLI under cp1252/utf-8 |
| `test_phase5_2_training_grid.py` | 12 | BUG-14, partial/invalid custom grids |
| `test_phase5_3_class_integrity.py` | 9 | BUG-15, OBS-01 class/dimension validation |
| `test_phase5_4_observations.py` | 9 | OBS-02, OBS-04 manifest/stale cache |
| `test_phase6_independent_qa.py` | 5 | Production artifact contract (metrics, metadata, manifest, hold-out) |
| `test_phase6_realtime.py` | 2 | VIDEO-mode stabilization on real held-out images |
| `test_phase7_virtual_mouse.py` | 6 | ROI mapping, EMA/deadzone, debounce/cooldown, drag, failsafe |

No failures, errors, skips, or expected failures. The strict xfail that previously guarded ART-01 has been removed by the implementing change; all artifact contract assertions now pass unconditionally.

---

## 5. CLI and runtime smoke checks

All five entry points returned exit 0 for `--help`:

```
extract_features.py   train.py   evaluate.py   predict.py   camera_test.py
virtual_mouse.py (also checked) — supports --camera/--threshold/--smooth/
                                  --pointer-mode/--mouse-down-mode/--live/
                                  --max-frames/--no-window
```

Real-image inference (copy of a held-out subject-D image with a Vietnamese filename):

```
python Danh-model\predict.py "...\ảnh_cử_chỉ_tiếng_Việt.jpg"
→ {"status":"OK","label":"CLICK","confidence":0.9012,"latency_ms":92.88}  exit=0
```

Bounded live smoke (5 frames each, no user interaction required):

| Command | Result |
|---|---|
| `camera_test.py --max-frames 5 --no-window` | exit 0; DISPLAY-ONLY; 5/5 frames `NO_HAND` (empty scene), mean 32.87 ms, est. max 30.4 fps |
| `virtual_mouse.py --max-frames 5 --no-window` | exit 0; DRY-RUN (safe); 5 frames, 0 executed actions, failsafe not triggered |

This confirms the new realtime/virtual-mouse code starts, processes camera frames, and honors the safety defaults. It does **not** validate gesture accuracy with a human in front of the camera.

---

## 6. Artifact and data verification

| Check | Evidence |
|---|---|
| Model | `Pipeline(StandardScaler -> CalibratedClassifierCV[SVC], cv=5, ensemble=False)`; 63 features; classes 0–10 |
| Metadata | Recreated `2026-11-26T07:24:18Z`; `model_type` describes the calibrated pipeline; sklearn 1.9.1 |
| Size | Model 464,629 bytes — matches `metadata.model_size_bytes` and `evaluation_test.json.model_size_bytes` |
| Traincache | 3,841 samples, accuracy 1.0 (in-sample, expected) |
| Validation | 654 samples, accuracy 0.992355, macro F1 0.993187 — exact match with metadata |
| Test (subject D) | 1,161 samples, accuracy 0.938846, macro F1 0.935914 — exact match with `evaluation_test.json` |
| Predict/proba consistency | 0 disagreements on train (3,841), val (654), and test (1,161) |
| Feature data | All features finite; all 11 classes present in each split; test subjects = {D}, train/val = A/B/C |
| Manifest | `cache_sha256`, `num_samples`, `run_id`, dataset/config fingerprints match all three `.npz` caches |
| Detection coverage | 3,841/4,662 train (82.4%), 654/823 val (79.5%), 1,161/1,211 test (95.9%) of raw images produced landmarks |

Weakest classes on the held-out test set: `MOUSE_UP` recall 0.7157 (F1 0.8111) and `MOUSE_RIGHT` recall 0.8393 (F1 0.9126). These remain the best targets for additional data.

### ART-01 status

Previously the shipped artifact was an older `SVC(probability=True)` model that could not be reproduced by `train.py`, with a handful of `predict()`/`predict_proba()` disagreements. It is **closed**: the model was retrained on 2026-11-26T07:24Z with the calibrated pipeline, metadata and reports were regenerated, and the strict xfail regression test now passes unconditionally.

---

## 7. Open observations (no functional defects)

| ID | Severity | Observation |
|---|---|---|
| OBS-D1 | Low | `predict.py` on a missing file raises `FileNotFoundError` with a traceback instead of a clean argparse error (`predict.py:516` → `dataset.py:38`). |
| OBS-D2 | Info | MediaPipe/TensorFlow Lite emit warnings on stderr (XNNPACK delegate, feedback tensors, ROI projection). Harmless; JSON stdout stays parseable. |
| OBS-D3 | Low | `Danh-model/reports/qa_test_report.md` sections 1–9 still describe the 2026-11-25 snapshot (55 passed / 1 failed, three open bugs). Its section 10 and the Phase 5–8 reports are current. Mark the old sections superseded or archive the file to avoid confusing future readers. |
| OBS-D4 | Info | `Danh-model/` has no local `data/` directory; `config.py` intentionally points to the repository-level `data/split`. README's "independent dependencies" claim covers packages, not data. |

---

## 8. Limitations

- No line/branch coverage measurement (`pytest-cov` is not installed).
- No retraining in this cycle; artifact verification used the shipped files.
- Realtime tests feed stored held-out images through VIDEO mode; no human gestures were performed.
- Live mouse control (`--live`) was intentionally not exercised; only the safe dry-run path was run.
- One platform only (Windows, Python 3.14.8), despite the README's `>=3.10,<3.15` claim.

---

## 9. Recommendations

| Priority | Action |
|---|---|
| P1 | Retire or clearly mark as historical the stale sections of `qa_test_report.md` (OBS-D3). |
| P1 | Collect more `MOUSE_UP` and `MOUSE_RIGHT` samples; they dominate remaining test errors. |
| P2 | Replace the missing-file traceback with `parser.error(...)` for a clean exit code 2 (OBS-D1). |
| P2 | Add `pytest-cov` to CI and publish coverage for the folder's modules, including `gesture_manager.py` and `virtual_mouse.py`. |
| P2 | Keep the Phase 6 artifact contract tests in the standard gate so a future artifact/code drift is caught immediately. |
| P3 | Perform a human-in-the-loop realtime and dry-run validation before enabling `virtual_mouse.py --live` on a workstation. |
| P3 | Validate Python 3.10–3.13 in isolated environments if compatibility support remains advertised. |

---

## 10. Reproduce

```powershell
cd D:\MayHoc\machine-learning

# Full folder suite
python -m pytest Danh-model/tests -q -ra

# Dependency integrity
python -m pip check

# Bounded runtime smoke
python Danh-model\camera_test.py --max-frames 5 --no-window
python Danh-model\virtual_mouse.py --max-frames 5 --no-window

# Real-image inference
python Danh-model\predict.py "data\split\test\CLICK\D__CLICK_000202.jpg"
```

---

## 11. Sign-off

| Gate | Status |
|---|---|
| Automated folder suite | **PASS** — 103 passed, 0 xfailed, 0 unexpected failures |
| Artifact/metric consistency | **PASS** — all recorded figures reproduced exactly |
| CLI and safety smoke | **PASS** — display-only/dry-run defaults verified |
| Open functional defects | **0** |
| Recommendation | Folder is ready to ship as a module; address the low-priority observations in the next cleanup cycle |
