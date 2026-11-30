> **SUPERSEDED (snapshot lịch sử).** Số liệu trong file này phản ánh trạng thái tại thời điểm ghi. Trạng thái hiện hành: xem `QA_AUDIT_DANH_MODEL_V6.md` (168/168 tests).

# Danh-model — Independent QA Test Report

> **SUPERSEDED SNAPSHOT (2026-11-26 06:55Z).** The folder was subsequently extended with Phases 6–8,
> the production model was retrained with the calibrated pipeline, and ART-01 is now **closed**.
> Fresh folder-level result: **103 passed, 0 failed**. See
> [`Danh-model/reports/QA_FOLDER_VERIFICATION_REPORT.md`](../Danh-model/reports/QA_FOLDER_VERIFICATION_REPORT.md).

**Date:** 2026-11-26
**Target:** `D:\MayHoc\machine-learning\Danh-model` (MediaPipe hand landmarks + RBF-SVM, 11 gestures)
**Commit / tree:** `37a0de5`; QA additions untracked, production source/artifacts unchanged
**Raw output:** [`reports/danh_model_pytest_output.txt`](danh_model_pytest_output.txt)
**Related history:** `Danh-model/reports/qa_test_report.md` (2026-11-25 and Phase 5 update) is preserved; this report supersedes it with today's fresh execution.

---

## 1. Executive summary

| Item | Result |
|---|---|
| Full module suite | **94 passed, 1 xfailed, 0 failed, 0 errors** in **48.67 s** (95 tests) |
| Existing baseline (before this QA) | **90 passed** in 39.34 s — no regression |
| New independent artifact tests | 5 added: **4 passed, 1 xfailed** |
| Production metrics | Test accuracy **0.939707**, macro F1 **0.936757**, 1,161 subject-D samples — **recomputed and matched exactly** |
| Validation metrics | Accuracy **0.992355**, macro F1 **0.993187**, 654 samples — matched metadata |
| Real-image CLI | PASS on a real test image and on a Vietnamese-named copy (`CLICK`, conf 0.9897; `MOUSE_UP`, conf 0.9734) |
| Dependencies | 8/8 pins match installed versions; `pip check` clean |
| Open finding | **ART-01 (Medium)**: shipped model predates current training code; `predict()` and `argmax(predict_proba())` disagree on 3/1,161 test samples |
| Gate verdict | **PASS** — no functional regression; one known artifact-drift xfail remains |

The module is functionally healthy. The single xfail is not a broken feature: it is a strict regression guard for the previously deferred decision to keep the older production model artifact.

---

## 2. Scope and method

- Ran the complete existing regression suite (90 tests across 7 files) plus a new read-only artifact contract suite (5 tests).
- Independently recomputed validation/test metrics from the shipped `*.npz` caches and `best_svm_pipeline.joblib`, then compared with `metadata.json` and `reports/evaluation_test.json`.
- Verified the extraction manifest hashes/counts/fingerprints against every shipped feature cache.
- Exercised `predict.py` end-to-end on real dataset images, including a Unicode (Vietnamese) filename.
- Checked dependency pins and `pip check`.
- Did not retrain, rewrite artifacts, or modify any production file. All probes were read-only; temporary image copies live in `%TEMP%\opencode\qa-danh-fresh`.

---

## 3. Environment

| Component | Version |
|---|---|
| OS | Windows 64-bit (`win32`) |
| Python | 3.14.8 |
| pytest | 9.1.1 |
| NumPy | 2.5.4 |
| pandas | 2.3.3 |
| scikit-learn | 1.9.1 |
| joblib | 1.6.0 |
| OpenCV | 5.0.0.93 |
| MediaPipe | 0.10.35 |
| Matplotlib | 3.11.2 |

---

## 4. Commands and results

Full suite (final run):

```powershell
cd D:\MayHoc\machine-learning
python -m pytest Danh-model/tests -q -ra --durations=10
# 94 passed, 1 xfailed in 48.67s
```

Baseline without the new file:

```powershell
python -m pytest Danh-model/tests -q
# 90 passed in 39.34s
```

New artifact contract tests only:

```powershell
python -m pytest Danh-model/tests/test_phase6_independent_qa.py -q -rxX
# 4 passed, 1 xfailed in 1.63s
```

Dependency check:

```powershell
python -m pip check
# No broken requirements found
```

### Test distribution

| File | Focus | Tests |
|---|---|---:|
| `test_phase1_critical.py` | Original BUG-01..04, BUG-11 fixes | 13 functions / parametrized |
| `test_phase2_robustness.py` | BUG-05, BUG-07..10 robustness | 9 functions / parametrized |
| `test_phase3_reproducibility.py` | BUG-06, BUG-12 reproducibility & artifacts | 5 functions |
| `test_phase5_1_unicode_cli.py` | BUG-13 UTF-8 CLI under cp1252/utf-8 | 3 functions / parametrized |
| `test_phase5_2_training_grid.py` | BUG-14 partial/invalid custom grids | 2 functions / parametrized |
| `test_phase5_3_class_integrity.py` | BUG-15, OBS-01 class/dim validation | 5 functions / parametrized |
| `test_phase5_4_observations.py` | OBS-02 CLI rate validation, OBS-04 manifest | 3 functions / parametrized |
| `test_phase6_independent_qa.py` | **New**: production artifact contract | 5 functions |

The historical findings BUG-01..BUG-15 and OBS-01, OBS-02, OBS-04 are all covered by passing tests in the current tree.

---

## 5. Evidence

### 5.1 Model and metadata

| Property | Observed value |
|---|---|
| Artifact | `models/best_svm_pipeline.joblib`, 464,229 bytes |
| Pipeline | `StandardScaler -> SVC(C=100.0, gamma='scale', probability=True, random_state=42)` |
| Input dimension | 63 features; `n_features_in_ = 63` |
| Classes | 11, ids `0..10`, aligned with `models/classes.json` and `config.CLASSES` |
| sklearn version | 1.9.1 (matches `metadata.json`) |
| Train / val samples | 3,841 / 654 detected landmark vectors |
| Best params | `C=100.0`, `gamma='scale'`, `class_weight=None` |

### 5.2 Metrics recomputed from shipped caches

| Split | Samples | Accuracy | Macro F1 | Source of truth | Result |
|---|---:|---:|---:|---|---|
| Validation | 654 | 0.992355 | 0.993187 | `models/metadata.json` | exact match |
| Test (subject D) | 1,161 | 0.939707 | 0.936757 | `reports/evaluation_test.json` | exact match |

Weakest test classes (from `reports/evaluation_test.json`):

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `MOUSE_UP` | 0.9481 | **0.7157** | 0.8156 | 102 |
| `MOUSE_RIGHT` | 1.0000 | **0.8393** | 0.9126 | 112 |
| `MOUSE_DOWN` | 0.9367 | 0.9250 | 0.9308 | 80 |

These two classes account for a large share of the remaining errors and are the most valuable next data-collection target.

### 5.3 Split integrity at the feature level

- Test feature cache: 1,161 samples, all 11 classes present, `subjects == {"D"}`, all filenames prefixed `D__`.
- Train/val feature caches: subjects restricted to A/B/C; no D leakage.
- All 11 class ids present in each cache; all features finite; no NaN/Inf.

Raw images vs detected features (detection failures are expected and tracked in `reports/feature_extraction_summary.json`):

| Split | Raw images | Detected | Detection rate |
|---|---:|---:|---:|
| Train | 4,662 | 3,841 | 82.4% |
| Validation | 823 | 654 | 79.5% |
| Test | 1,211 | 1,161 | 95.9% |

`metadata.json` reports *detected* sample counts, not raw image counts; this is intentional but should be stated when comparing with the root dataset totals (6,696 raw images).

### 5.4 Extraction manifest

For all three splits: `status == completed`, `cache_sha256` matches the current file, `num_samples` matches the `.npz` length, and `run_id`, `dataset_fingerprint`, `config_fingerprint` in the cache match the manifest. All three splits share one extraction run id.

### 5.5 End-to-end CLI (real images)

Two real images from `data/split/test` were copied to a temp directory; one was given a Vietnamese filename.

```powershell
python Danh-model\predict.py "C:\Users\x1-admin\AppData\Local\Temp\opencode\qa-danh-fresh\ảnh_cử_chỉ_tiếng_Việt.jpg"
# {"status":"OK","label":"CLICK","confidence":0.9897,"latency_ms":68.06}  exit=0

python Danh-model\predict.py "C:\Users\x1-admin\AppData\Local\Temp\opencode\qa-danh-fresh\mouse_up.jpg"
# {"status":"OK","label":"MOUSE_UP","confidence":0.9734,"latency_ms":42.24}  exit=0
```

This confirms Unicode path reading, landmark extraction, JSON output, label mapping, and the shipped model all work together on real data.

---

## 6. Open finding

### ART-01 — Medium: production artifact predates current training code

**Evidence**

- Shipped pipeline step `svm` is `SVC(probability=True)`; `metadata.json:model_type` describes the same old pipeline.
- Current `train.build_svm_pipeline()` (`train.py:174-195`) emits `StandardScaler -> CalibratedClassifierCV(SVC, cv=5, ensemble=False)`.
- `predict()` and `argmax(predict_proba())` disagree on **3/1,161** test samples and **2/654** validation samples (0.26% / 0.31%).
- Guarded by `Danh-model/tests/test_phase6_independent_qa.py::test_shipped_artifact_matches_current_training_pipeline` (`xfail(strict=True)`).

**Impact.** The shipped classifier is still usable and its recorded metrics are accurate, but `train.py` cannot reproduce it. Consumers that read `label` and consumers that read `predict_proba` confidence can disagree on a small number of samples. Earlier QA deferred retraining pending approval (`PHASE_5_4_OBSERVATIONS_ASSESSMENT_REPORT.md`); this run confirms the condition is unchanged.

**Recommended fix (not applied).** After approval, retrain with the current calibrated pipeline in a controlled copy, regenerate `models/*`, `reports/*`, and `metadata.json`, then remove the xfail marker. Expect metrics to shift by roughly one sample, as previously assessed. `strict=True` will produce an XPASS failure until the marker is removed, so the fix cannot be forgotten.

### Lower-priority observations

- `predict.py` on a nonexistent path raises `FileNotFoundError` with a traceback (`predict.py:516` → `dataset.py:38`) instead of a clean argparse error. Functionally correct, poor CLI polish.
- Every CLI invocation emits MediaPipe/TensorFlow Lite warnings on stderr (XNNPACK delegate, feedback tensors, ROI projection). Harmless; JSON on stdout remains parseable.

---

## 7. Limitations of this cycle

- No line/branch coverage measurement (`pytest-cov` not installed).
- No live webcam accuracy test with a human performer; only real still images were used.
- No retraining of the production artifact (by design, to avoid overwriting repo artifacts).
- Only Python 3.14.8 / Windows was tested, although the README claims `>=3.10,<3.15`.
- No automatic verification of `python Danh-model/extract_features.py` or `train.py` full CLI in this run; their logic is covered by unit/integration tests with temporary data and by the historical Phase 5 pipeline reproduction.

---

## 8. Recommendations

| Priority | Action |
|---|---|
| **P0** | None for functional correctness — the module suite is green. |
| **P1** | Resolve ART-01: approve and execute a retrain with the calibrated pipeline, regenerate reports, remove the xfail marker, re-run the full suite. |
| **P1** | Prioritize collecting more `MOUSE_UP` and `MOUSE_RIGHT` images; these have the weakest recall (0.7157 / 0.8393). |
| **P2** | Make `predict.py` report a missing/unreadable image via `parser.error(...)` (exit 2, no traceback). |
| **P2** | Add `pytest-cov` to CI and publish coverage for `Danh-model/*.py`. |
| **P2** | Add a scheduled artifact-contract check (the new Phase 6 suite) so drift is detected before release. |
| **P3** | Verify the claimed Python 3.10–3.13 support in separate environments if that promise is kept in the README. |

---

## 9. Reproduce

```powershell
cd D:\MayHoc\machine-learning

# Full module gate
python -m pytest Danh-model/tests -q -ra

# Independent artifact verification only
python -m pytest Danh-model/tests/test_phase6_independent_qa.py -q -rxX

# Dependency integrity
python -m pip check

# Real-image inference
python Danh-model\predict.py "data\split\test\CLICK\D__CLICK_000202.jpg"
```

---

## 10. Deliverables and sign-off

| Item | Status |
|---|---|
| `Danh-model/tests/test_phase6_independent_qa.py` | Added (5 tests, read-only) |
| `reports/danh_model_pytest_output.txt` | Added (raw 95-test pytest output) |
| `reports/DANH_MODEL_QA_REPORT.md` | This report |
| Production code / models / reports | **Unchanged** |
| Automated gate | **PASS** — 94 passed, 1 expected failure, 0 unexpected failures |
| Release recommendation | Module is functionally sound; schedule the ART-01 retrain as a controlled follow-up |
