# PHASE 10.6 — REGRESSION VERIFICATION REPORT

**Git HEAD:** `37a0de521090d719530c1af5b6c38c9b67851834` (`37a0de5`)  
**Scope Policy Verified:** Only `Danh-model/` files created/modified in Phase 10. Zero changes to `Quy-model/`, `collect_dataset.py` (root), `split_dataset.py` (root), `functions/`, `machine_learning/ui/`, `data/`, or production model artifacts.

---

## 1. Executed Test Suites (Latest Run After Final Edit)

| Command | Result | Notes |
|---|---|---|
| `python -m pytest Danh-model/tests/test_phase10_dataset_workflow.py -v --tb=short` | **11 passed in 3.32s** | New Phase 10 import-safety, `QA-A03`, `QA-A04`, `QA-A05`, and E2E workflow tests. |
| `python -m pytest tests/test_dataset_integrity.py -q --tb=short` | **6 passed in 0.68s** | Real repository `data/raw` & `data/split` integrity (6,696 images, subject D hold-out) unchanged. |
| `python -m pytest Danh-model/tests -q --tb=short` | **143 passed in 89.69s** | Baseline **132** + **11** new Phase 10 tests = **143 passed, 0 failed**. |

---

## 2. Comparison Against V2 Baseline

- **Baseline `Danh-model` count:** `132 passed` (`QA_AUDIT_REPORT_V2.md`).
- **Current `Danh-model` count:** `143 passed` (+11 tests added in `Danh-model/tests/test_phase10_dataset_workflow.py`; 0 skipped, 0 failed).
- **Previous closed findings verified preserved inside 143/143:**
  - `QA-A01`: CLOSED (`test_phase9_safety_and_cli.py` passed).
  - `QA-A02`: CLOSED (`test_phase9_safety_and_cli.py` passed).
  - `ART-01`: CLOSED (`test_phase6_independent_qa.py` passed).
- **Repository-wide QA runner (`qa/run_all_qa.py`):** Not re-run because user previously authorized deleting `Quy-model/tests/` to keep `Quy-model/` cleanly untouched.

---

## 3. Artifact & Non-Interference SHA-256 Check

Verified bit-identical to pre-Phase 10 baseline:
- `Danh-model/models/best_svm_pipeline.joblib`: `BE64C509CF043B8D278230F1ADCFB44059B5AC9C28C8B415C658924AFCBFF72A`
- `Danh-model/models/features_train.npz`: `C5192ED04C72587B0EF3553FAAB3A68A5FADAE45807B8AA4E40CAE720718B2D4`
- `Danh-model/models/features_val.npz`: `6C5D2A0DDD937D568C10DBFB3620537DA6B0178280EE347937C825F2C35BCA38`
- `Danh-model/models/features_test.npz`: `02BDAD8F16E31496A3F020977914A182632D542B1837C7529FD66389FE2CA394`
- `Danh-model/models/metadata.json`: `C9DA4C4627DBA01166CC950CFADC2FB0592C4E77B8BB7EEE4C32969735F6F94C`
- `git diff --name-only`: empty (0 modified tracked files).
