# QA Testing Report — Danh-model (V8, regression verification)

**Mode:** AUDIT MODE (read-only; no source, config, model, dataset or existing report edits)
**Scope:** `D:\MayHoc\machine-learning\Danh-model\` only
**Date:** 2026-11-30 (second audit cycle)
**Runtime:** Windows 64-bit, Python 3.14.8, pytest 9.1.1, sklearn 1.9.1
**Prior report:** `QA_AUDIT_DANH_MODEL_V7.md` — reported the 12-class migration race plus defects QA7-01..12.

> This cycle verifies the fixes applied in response to V7. Evidence is from fresh execution against the stable post-fix state (artifacts rewritten 21:38, regression tests added 21:40).

---

## 1. Executive Summary

| Item | Result |
|---|---|
| Full automated suite (fresh) | **278 passed, 0 failed, 0 skipped** in `57.86 s` |
| New QA7 regression suite | **16 tests**, all passing (included in 278) |
| Independent artifact probe | **48/48 PASS** |
| Independent fix-verification probe | **13/13 PASS** (CV group disjointness, augmentation provenance, manifest fail-loud) |
| Overall result | **PASS WITH WARNINGS** |

**Key outcome:** all 7 actionable defects from V7 (QA7-01..07) are **CLOSED — verified by source inspection, fresh tests, and independent read-only probes**. The model was retrained with the leakage-free CV strategy: `cv_best_macro_f1` fell from `0.991016` → `0.988667` (optimistic bias removed); val/test metrics unchanged. Five LOW/INFO findings remain open.

---

## 2. Test Statistics

| Metric | Count |
|---|---:|
| Automated pytest cases | 278 |
| PASS | 278 |
| FAIL / SKIPPED / XFAILED | 0 |
| Independent artifact checks | 48 PASS |
| Independent fix checks | 13 PASS |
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
| QA7-01 | HIGH | `train.py` | CV leakage from augmentation before split | **CLOSED** — `StratifiedGroupKFold(base_sample_id, augment_in_train_fold_only=True)`; independent probe: 0 group overlap, 0 augmented val rows across 5 folds |
| QA7-02 | HIGH | `collect_dataset.py` | HUD text burned into saved images | **CLOSED** — `display_frame = raw_frame.copy()`; `save_frame_image(raw_frame, ...)`; regression test asserts zero HUD pixels in saved image |
| QA7-03 | MEDIUM | `train.py` | Augmentation skipped but metadata claimed applied | **CLOSED** — `augmentation_applied` + `augmentation_skip_reasons`; probe: unknown class now recorded `unknown_class:<name>` |
| QA7-04 | MEDIUM | `extract_features.py` | Corrupt manifest silently wiped | **CLOSED** — raises `ValueError`, original file preserved (probe verified) |
| QA7-05 | MEDIUM | `collect_dataset.py` | Camera handle leaked pre-`try` | **CLOSED** — regression test verifies release on init-after-open failure |
| QA7-06 | MEDIUM | `diagnostic_telemetry.py` | Telemetry silently self-disabled | **CLOSED** — emits `RuntimeWarning`; probe verified 1 warning + `_closed=True` |
| QA7-07 | LOW | `gesture_manager.py` | Drag→click unintended click | **CLOSED** — gesture latched on drag end; regression test passes |
| QA7-08 | LOW | `normalization.py` | Complex arrays silently cast to float32 | **OPEN** — `np.issubdtype(dtype, np.number)` still accepts complex; not reachable from MediaPipe |
| QA7-09 | LOW | `predict.py` | Smoother documented but unused | **OPEN** — docstring still claims temporal stabilization |
| QA7-10 | LOW | `extract_features.py` | Cache paths store basename only | **OPEN** |
| QA7-11 | LOW | `train.py` / `evaluate.py` | Inconsistent zero-division policy | **OPEN** |
| QA7-12 | INFO | telemetry / gesture_manager | `requested_coordinates` misnamed; bare `NaN` JSON | **OPEN** |
| AUD-11-02 | LOW | `reports/` | Stale historical report snapshots | **OPEN** (docs) |

No CRITICAL defect. No HIGH or MEDIUM defect remains open.

---

## 4. Detailed Findings — verified fixes

### QA7-01 — HIGH → CLOSED
`train.py:222-320` now implements `augment_class_rotations_with_groups()` (base `group_id` inherited by rotated copies), `validate_cv_folds_no_group_leakage()` (raises on group overlap or augmented val rows), and `build_grouped_cv_splits()` (`StratifiedGroupKFold` over base samples; augmented copies only in train folds). `train_and_tune` uses them at `train.py:611`. Metadata records `cv_strategy`. **Independent probe** on synthetic 12-class data: augmentation 480→640 rows, 5 folds built, `overlap=0`, `aug_val=0`, all 12 classes in every val fold. Retrained model `cv_best_macro_f1=0.988667` (down from 0.991016, consistent with bias removal); val `0.991114`, test `0.955109` — all recomputed exactly from shipped caches.

### QA7-02 — HIGH → CLOSED
`collect_dataset.py:246` creates `display_frame = raw_frame.copy()`; HUD drawn on the copy (247-273); `save_frame_image(raw_frame, ...)` at 283-290. Regression test `test_qa7_02_saved_image_has_zero_hud_overlay_and_reads_unicode_path` asserts saved image matches clean flipped raw frame.

### QA7-03/04/05/06/07 — CLOSED
Source inspection plus the 16-test `test_qa7_fixes.py` suite and independent probes confirm each fix. Notably, the fresh full suite emitted one `RuntimeWarning` for telemetry write failure — this is the **intended** new fail-loud behavior, not a defect.

---

## 5. Security Findings

- No confirmed security vulnerability in scope.
- `--live` OS mouse control remains explicit opt-in, not executed during audit.
- `joblib.load()` trust boundary acknowledged (local/repo-generated artifacts only).
- No DB, API, auth or network surface in this module.

---

## 6. Regression Results

| Check | Result |
|---|---|
| Full suite, final stable state | **PASS — 278 passed, 0 failed** (57.86 s) |
| `test_qa7_fixes.py` (16 new cases) | PASS |
| Artifact contract probe (48 checks) | PASS |
| Fix-verification probe (13 checks) | PASS |
| Real-image CLI (prior cycle) | PASS — `CLICK`, conf 0.9774, exit 0 |
| `pip check` | PASS |

---

## 7. Limitations

1. `--live` desktop mouse control BLOCKED by audit policy; only dry-run/mocks exercised.
2. No human performer or physical webcam session; realtime accuracy unverified.
3. No line/branch coverage (`pytest-cov` not installed).
4. Windows / Python 3.14.8 only; README's 3.10–3.13 claim untested.
5. The workspace changed twice during the overall QA engagement (20:58 and 21:38 promotions); conclusions reflect the final stable state at 21:40.

---

## 8. Final Assessment

**PASS WITH WARNINGS for `Danh-model/`.**

All automated gates pass (278/278), all HIGH/MEDIUM defects from V7 are closed and independently verified, and the 12-class artifact set is internally consistent (48/48). Remaining items are LOW/INFO only (QA7-08..12, AUD-11-02), plus policy/environment limitations. No release blocker exists in scope.

### Recommended next steps
1. Reject complex-valued landmarks explicitly in `normalization.py` (QA7-08).
2. Either integrate `GestureSmoother` into `GesturePredictor.predict_bgr()` or correct the docstring (QA7-09).
3. Store relative paths with class folder in feature caches (QA7-10); align zero-division policy (QA7-11).
4. Mark stale reports `SUPERSEDED` (AUD-11-02).
5. Controlled human-in-the-loop webcam/`--live` session with the Phase 13 checklist.
