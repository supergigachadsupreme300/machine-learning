# PHASE 10 — FINAL DATASET WORKFLOW REPORT

**Project:** Hand Gesture Recognition (`D:\MayHoc\machine-learning`)  
**Baseline HEAD:** `37a0de521090d719530c1af5b6c38c9b67851834` (`37a0de5`)  
**Final HEAD:** `37a0de521090d719530c1af5b6c38c9b67851834` (`37a0de5`, zero commits/pushes)  
**Scope Mode:** Strictly scoped to `Danh-model/` per user directive (`chỉ thực hiện trên Danh-model` + choice to build compliant scripts/tests inside `Danh-model/` without touching the 2 root scripts).  
**`Danh-model` Verdict:** **PASS** (`143/143` tests passed)  
**Repository Release Verdict:** **FAIL** *(4 High-severity blockers in `Quy-model`/`UI` remain OPEN)*

---

## 1. Working-Tree & File Inventory

### Added Inside `Danh-model/` (Authorized Scope)
- `Danh-model/collect_dataset.py` — import-safe, member-scoped (`data/raw/<member>/<LABEL>/`), 11-class dataset collector with collision-free saves and opt-in `--include-neutral` separation.
- `Danh-model/split_dataset.py` — import-safe, Windows cp1252-safe 85/15 A/B/C + D-only splitter with pre-creation validation and clean exit-2 overwrite refusal.
- `Danh-model/tests/test_phase10_dataset_workflow.py` — 11 synthetic/subprocess/dry tests covering import safety, `QA-A03`, `QA-A04`, `QA-A05`, and full end-to-end collection->split workflow.
- `Danh-model/reports/PHASE_10_1_DATASET_WORKFLOW_INSPECTION.md`
- `Danh-model/reports/PHASE_10_2_QA_A04_FIX_REPORT.md`
- `Danh-model/reports/PHASE_10_3_QA_A03_FIX_REPORT.md`
- `Danh-model/reports/PHASE_10_4_QA_A05_FIX_REPORT.md`
- `Danh-model/reports/PHASE_10_5_END_TO_END_REPORT.md`
- `Danh-model/reports/PHASE_10_6_REGRESSION_REPORT.md`
- `Danh-model/reports/PHASE_10_FINAL_REPORT.md`

### Explicitly Not Modified (Zero Tracked Diffs)
- `collect_dataset.py` (root, `Le Vu Duc`)
- `split_dataset.py` (root, `Le Vu Duc`)
- `Quy-model/*` (`git status` clean)
- `Danh-model/dataset.py`, `extract_features.py`, `train.py`, `evaluate.py`, `predict.py`, `normalization.py`, `gesture_manager.py`, `virtual_mouse.py`, `camera_test.py`
- `Danh-model/models/*` (model/feature artifacts SHA-256 unchanged)
- `data/*` (original raw/split datasets untouched; 6,696 split/raw integrity verified)
- `functions/*`, `machine_learning/ui/*`

---

## 2. Finding Classification

| ID | Context / Location | Classification | Evidence |
|---|---|---|---|
| **QA-A04** (`Danh-model/collect_dataset.py`) | Member-scoped collector (`<raw>/<member>/<LABEL>/`), 11 classes + separated `NEUTRAL`, zero import-time I/O/camera | **FIXED AND VERIFIED** *(in `Danh-model/`)* | `test_phase10_import_has_zero_filesystem_or_camera_side_effects`, `test_phase10_collect_writes_member_scoped_dirs_and_handles_neutral`, `test_phase10_collect_protects_existing_files_on_gaps`, `test_phase10_cli_invalid_arguments_and_missing_camera_clean_exit` |
| **QA-A03** (`Danh-model/split_dataset.py`) | Vietnamese CLI output on default Windows `cp1252` without env workaround | **FIXED AND VERIFIED** *(in `Danh-model/`)* | `test_phase10_split_cli_unicode_encodings_and_no_env_workaround[cp1252|utf-8|None]`, `test_phase10_stream_encode_error_fallback_prints_without_partial_split` |
| **QA-A05** (`Danh-model/split_dataset.py`) | Existing split overwrite refusal -> clean exit code `2`, zero traceback, zero hash change | **FIXED AND VERIFIED** *(in `Danh-model/`)* | `test_phase10_split_clean_overwrite_refusal_preserves_hashes`, `test_phase10_failed_validation_creates_zero_partial_output` |
| **QA-A04 / QA-A03 / QA-A05** (root `collect_dataset.py`, `split_dataset.py`) | Legacy root scripts authored by `Le Vu Duc` outside `Danh-model/` | **OPEN (SCOPE-GATED)** | Unmodified per user scope choice (`PHASE_10_1_DATASET_WORKFLOW_INSPECTION.md` handoff ready if owner adopts changes) |
| **BUG-Q01, BUG-Q02, BUG-Q03, BUG-U04** | High-severity defects in `Quy-model/` and `machine_learning/ui/` | **OPEN** | Untouched outside `Danh-model/`; blocks repository-wide release PASS |
| **QA-A01, QA-A02, ART-01** | Prior `Danh-model/` CLI, cursor smoother, and calibrated model artifact findings | **FIXED AND VERIFIED** | Preserved inside `143/143` `Danh-model/tests` pass |

---

## 3. Verified Commands & Outputs

```text
python -m pytest Danh-model/tests/test_phase10_dataset_workflow.py -v --tb=short
-> 11 passed in 3.32s

python -m pytest tests/test_dataset_integrity.py -q --tb=short
-> 6 passed in 0.68s

python -m pytest Danh-model/tests -q --tb=short
-> 143 passed in 89.69s (0:01:29)
```

---

## 4. Documented Dataset Directory Contract

- Standard collection & training raw tree: `data/raw/{A,B,C,D}/<11_CLASSES>/*.{jpg,jpeg,png,bmp,webp}`
- Optional `NEUTRAL` separation (`--include-neutral`): `data/neutral/{A,B,C,D}/NEUTRAL/*.jpg` (excluded from `split_dataset` 11-class verification)
- Split output tree: `data/split/{train,val,test}/<11_CLASSES>/<member>__<filename>` (`A/B/C` 85/15 shuffled with seed `42`; `D` 100% isolated in `test`)

---

## 5. Remaining Limitations

1. Root scripts `collect_dataset.py` and `split_dataset.py` outside `Danh-model/` still contain `QA-A03`, `QA-A04`, and `QA-A05` until synced by their owner or explicitly authorized.
2. Interactive webcam capture loop in `Danh-model/collect_dataset.py` with live OpenCV GUI (`SPACE`/`Q` key capture) was not executed against physical hardware in CI; only camera-failure exit-2 behavior, import safety, directory resolution, frame saving (`save_frame_image`), and synthetic end-to-end collection->split were verified automatically.
3. Repository-wide release remains **FAIL** until High blockers (`BUG-Q01`, `BUG-Q02`, `BUG-Q03`, `BUG-U04`) outside `Danh-model/` are resolved.
