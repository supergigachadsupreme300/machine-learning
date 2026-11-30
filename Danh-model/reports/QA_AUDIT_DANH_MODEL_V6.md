> **SUPERSEDED (historical snapshot as of prior 11-class / earlier QA cycle).** Current authoritative state (2026-11-30, 12 classes including `RIGHT_CLICK`, `best_svm_pipeline.joblib` SHA-256 `0a65457419156ecaa6138fb85fd304b03b3989751f6c4d9ce3f02c9285bf367d`): see `PHASE20_LOW_INFO_CLOSURE_REPORT.md` and `PHASE21_RIGHT_CLICK_ACCEPTANCE_REPORT.md`.

# QA Testing Report — Danh-model (V6)

**Mode:** AUDIT MODE (read-only; zero source, artifact, dataset, config, or report edits outside this new report)
**Scope:** `D:\MayHoc\machine-learning\Danh-model\` only
**Date:** 2026-11-26
**Baseline:** git HEAD `37a0de5`; working tree has untracked `Danh-model/` and `Danh-model.zip`; `git diff --name-only` = empty
**Runtime:** Windows 64-bit, Python 3.14.8, pytest 9.1.1 (`python -m pip check` → `No broken requirements found`)
**Prior audit:** `QA_AUDIT_DANH_MODEL_V5.md` (159-pass baseline, before Phase 13)

---

## 1. Executive Summary

- **Module:** `Danh-model/` — MediaPipe Hand Landmarker + calibrated RBF-SVM, 11-class static gesture recognition, realtime display, dry-run/live virtual mouse, module-local dataset tools.
- **Overall result:** **PASS WITH WARNINGS**.
- **Freshly executed automated suite:** **168 passed, 0 failed, 0 skipped, 0 xfailed** in `371.78 s` (`python -m pytest Danh-model/tests -q -ra --tb=short`). Confirms the Phase 13 claim independently; prior V5 report's `159` figure is superseded by 9 Phase 13 tests.
- **Independent probes:** 5/5 negative CLI cases exit `2` with no traceback; 8/8 `--help` entries exit `0`; 3/3 feature caches match manifest SHA-256; model/metadata/manifest hashes match the recorded Phase 12 baseline.
- **Main risks (non-blocking):** one LOW documentation-staleness finding (`AUD-11-02`) remains open; live OS mouse control and human/webcam realtime accuracy remain unverified by policy; no line/branch coverage measurement; multi-version/multi-OS matrix untested.

---

## 2. Test Statistics

| Metric | Count |
|---|---:|
| Automated pytest cases executed | 168 |
| PASS | 168 |
| FAIL | 0 |
| SKIPPED / XFAILED | 0 |
| Independent CLI negative probes PASS | 5 |
| CLI `--help` smoke PASS | 8 |
| Artifact SHA-256 checks PASS | 6 |
| BLOCKED (`--live` OS mouse by audit policy) | 1 |
| NOT RUN (human/webcam, coverage, version/OS matrix) | 4 |

Reproducible commands:
```powershell
cd D:\MayHoc\machine-learning
python -m pytest Danh-model/tests -q -ra --tb=short
python Danh-model/virtual_mouse.py --camera 99 --no-window --max-frames 1
python Danh-model/predict.py Danh-model/khong_ton_tai.jpg
python Danh-model/split_dataset.py --raw-dir Danh-model/khong_ton_tai_raw
python Danh-model/train.py --cv-folds 1
python Danh-model/extract_features.py --max-failure-rate 1.5
```

---

## 3. Defect Summary

| ID | Severity | Module | Description | Status |
|---|---|---|---|---|
| AUD-11-02 | LOW | `reports/` (docs) | Historical reports retain superseded metrics/status (`55 passed/1 failed`, `103 passed`, `OBS-D1`) | **OPEN** (documentation only) |
| AUD-11-01 | LOW | `virtual_mouse.py` | Camera init failure leaked `RuntimeError` traceback | **CLOSED** — re-probed: exit `2`, no traceback |
| AUD-12-01 | LOW | `gesture_manager.py` | Drag start `IndexError` on malformed `index_tip` | **CLOSED** — covered by 13 Phase 12 tests |
| H1–H6 (Phase 13) | LOW/MED | `gesture_manager.py`, `virtual_mouse.py`, `predict.py` | Corner fail-safe trap, DPI awareness, ignored `SendInput` return, unclear banners, weak HUD, unhelpful missing-task error | **CLOSED** — fixes F1–F6 present in source, 9 tests green |
| AUD-11-03 | INFO | `config.py` | Shared `hand_landmarker.task` / repo `data/split` coupling | ACCEPTED |
| AUD-11-04 | INFO | artifacts | Trusted local `joblib.load()` boundary | ACCEPTED |
| AUD-11-05 | INFO | ML quality | `MOUSE_UP` recall 71.57% on subject D; ~31–34% MediaPipe miss on downward gestures | ACCEPTED LIMITATION |

No CRITICAL, HIGH, or MEDIUM defect is open in scope. No new defect was found in this audit cycle.

---

## 4. Detailed Findings

### AUD-11-02 — LOW, OPEN (documentation drift)
Verified stale content is still present:
- `reports/qa_test_report.md:17,75,124` — `55 passed, 1 failed` snapshot with `BUG-03` failing.
- `reports/QA_FOLDER_VERIFICATION_REPORT.md:22,72,148,204` — `103 passed` and `OBS-D1` listed as open.
- `reports/PHASE_8_FINAL_RESEARCH_REPORT.md:184`, `reports/DANH_MODEL_QA_REPORT.md:5` — `103 passed`.
- `reports/qa_findings.json:19-26,137-181` — old `BUG-13/14/15` marked `OPEN` even though `phase5_followup` later marks them fixed.

Impact: reader confusion only. No code, model, or data risk. Recommendation: add a `SUPERSEDED — historical snapshot` header or archive these artifacts (requires explicit authorization; not modified in AUDIT MODE).

### Verified-closed items (fresh evidence this cycle)
- **AUD-11-01 / AUD-12-01 / Phase 13 H1–H6:** source inspection confirmed `failsafe_inset_px` (`gesture_manager.py:107,134-140,350`), `_enable_dpi_awareness` + `send_failure_count` (`virtual_mouse.py:82,123,125,142`), clear DRY-RUN/LIVE banners (`virtual_mouse.py:394,400`), `pause_reason` HUD (`virtual_mouse.py:257,279,284,342,414,451`), and resolved-path remediation for missing task file (`predict.py:365`). All corresponding tests are inside the 168 passing cases.
- **Negative CLI matrix (all exit `2`, `Traceback=False`):**
  | Probe | Last stderr line |
  |---|---|
  | `virtual_mouse.py --camera 99 --no-window --max-frames 1` | `error: Cannot open webcam index 99` |
  | `predict.py khong_ton_tai.jpg` | `error: Image file not found: ...` |
  | `split_dataset.py --raw-dir khong_ton_tai_raw` | `error: Không tìm thấy thư mục dữ liệu gốc: ...` |
  | `train.py --cv-folds 1` | `error: --cv-folds must be >= 2, got 1` |
  | `extract_features.py --max-failure-rate 1.5` | `error: max_failure_rate must be in [0.0, 1.0], got 1.5` |
- **`--help` smoke (8/8 exit `0`):** `extract_features.py`, `train.py`, `evaluate.py`, `predict.py`, `camera_test.py`, `virtual_mouse.py`, `collect_dataset.py`, `split_dataset.py`.

---

## 5. Security Findings

- No confirmed vulnerability in scope (0 CRITICAL/HIGH/MEDIUM).
- Default virtual-mouse path remains DRY-RUN; `--live` is explicit opt-in and was not executed. No OS mouse/keyboard event was generated by this audit.
- `joblib.load()` trust boundary acknowledged as INFO (`AUD-11-04`): artifacts are local/repo-generated; do not load untrusted `.joblib`.
- No DB, API, or authentication surface exists in this module.

---

## 6. Regression Results

| Check | Result |
|---|---|
| Full `Danh-model/` suite (168 cases) | **PASS** — 168 passed, 0 failed, 0 skipped, 0 xfailed |
| Phase 13 live-mouse fixes (9 cases, included above) | PASS |
| Phase 12 robustness fixes (16 cases, included above) | PASS |
| AUD-11-01 CLI re-probe | PASS — exit `2`, no traceback |
| CLI `--help` smoke (8 scripts) | PASS — all exit `0` |
| `features_{train,val,test}.npz` SHA-256 vs `extraction_manifest.json` | PASS — 3/3 exact match |
| `best_svm_pipeline.joblib`, `metadata.json`, `extraction_manifest.json` hashes vs Phase 12 baseline | PASS — 3/3 unchanged |
| `python -m pip check` | PASS — no broken requirements |

Observed hashes (lowercase SHA-256): model `be64c509…afcbff72a`; train `c5192ed0…718b2d4`; val `6c5d2a0d…35bca38`; test `02bdad8f…2ca394`; metadata `c9da4c46…f6f94c`; manifest `6794faad…69049a894`.

---

## 7. Limitations

1. `--live` desktop mouse control BLOCKED by audit policy; only `DryRunMouseBackend`/mocks exercised.
2. No human performer or physical webcam session; continuous realtime accuracy unverified (offline test accuracy 93.88% is not proof of live performance).
3. No line/branch coverage (`pytest-cov` not installed).
4. Windows / Python 3.14.8 only; README's 3.10–3.13 claim untested. `Win32MouseBackend` is Windows-only.
5. No control over `Danh-model.zip` (untracked) — not inspected as an executable artifact.

---

## 8. Final Assessment

**PASS WITH WARNINGS for `Danh-model/`.**

All automated quality gates pass in a fresh run (`168/168`), all previously confirmed functional/robustness defects are closed and re-verified, artifact hashes are intact, and no new defect was found. Non-blocking residuals: `AUD-11-02` (stale documentation), three accepted INFO items, and environment/policy limitations. No release blocker exists within `Danh-model/`. Repository-wide status (e.g. `Quy-model/`, UI, root scripts) is outside this scope.

### Recommended next steps
1. With authorization: mark historical report snapshots as `SUPERSEDED` / archive them to close `AUD-11-02`.
2. Controlled human-in-the-loop session: `python Danh-model/camera_test.py` then `python Danh-model/virtual_mouse.py --live --threshold 0.65` with the Phase 13 manual checklist.
3. Optional CI hardening: add `pytest-cov` and a Python 3.10–3.13 matrix if compatibility is to be claimed.
4. Future ML iteration: collect more `MOUSE_UP` / `MOUSE_RIGHT` / downward-gesture samples and evaluate finger-separation features.
