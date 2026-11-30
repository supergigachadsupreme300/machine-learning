# PHASE 9.5 — FULL REGRESSION VERIFICATION REPORT

**Repository:** `D:\MayHoc` (`machine-learning/`)  
**Git HEAD:** `37a0de521090d719530c1af5b6c38c9b67851834` (`37a0de5`)  
**Verification Runner:** `python qa/run_all_qa.py` (`QA_RUNNER_EXIT=0`)  
**Safety Compliance:** Zero live mouse/keyboard actions executed; zero production model retraining; zero changes to `Quy-model/`, `functions/`, `machine_learning/ui/`, or `data/`.

---

## 1. Automated QA Gate Results (`qa/run_all_qa.py`)

| Suite | Command | Outcome | Passed | XFailed (`strict=True`) | Failed | Duration |
|---|---|---|---:|---:|---:|---:|
| `dataset-integrity` | `python -m pytest tests -q --tb=short` | **PASS** | 6 | 0 | 0 | 1.14s (`0.48s` pytest) |
| `danh-model` | `python -m pytest Danh-model/tests -q --tb=short` | **PASS** | 132 | 0 | 0 | 62.97s (`61.03s` pytest) |
| `quy-model` | `python -m pytest Quy-model/tests -q --tb=short` | **PASS** | 21 | 5 | 0 | 7.48s (`5.97s` pytest) |
| `functions` | `python -m pytest functions/tests -q --tb=short` | **PASS** | 21 | 1 | 0 | 1.31s (`0.12s` pytest) |
| `ui-core` (`QT_QPA_PLATFORM=offscreen`) | `python -m pytest machine_learning/ui/tests -q --tb=short` | **PASS** | 29 | 3 | 0 | 2.00s (`0.93s` pytest) |
| **Total (5 active suites)** | — | **ALL SUITES EXIT 0** | **209** | **9** | **0** | **~74.9s** |

*(Note: `machine_learning-placeholder` remains skipped by default in `qa/run_all_qa.py` unless `--include-placeholder` is passed.)*

---

## 2. `Danh-model` Targeted Expansion (+29 Tests)

Baseline before Phase 9: **103 passed**.  
After Phase 9 (`Danh-model/tests/test_phase9_safety_and_cli.py`): **132 passed, 0 failed**.

Breakdown of verified checks:
- **QA-A02 (`CursorSmoother` & `GestureCommandManager`):**
  - 13 parametrized non-finite / non-numeric rejection cases (`NaN`, `+Inf`, `-Inf`, `np.nan`, `np.inf`, `bool`, `str`, `None`).
  - Safe state preservation on invalid coordinates (`_smooth_x`, `_smooth_y` unchanged).
  - Valid ROI boundaries `[0.1, 0.9]`, normalized endpoints `(0.0, 0.0)` / `(1.0, 1.0)`, and finite out-of-range clamping (`-0.5`, `1.5`).
  - 9 parametrized constructor dimension/parameter rejections (`screen_width <= 0`, `screen_height <= 0`, `bool`, `roi_margin` out of `[0.0, 0.5)`, `ema_alpha` invalid, `deadzone_px < 0`).
  - Dry-run `GestureCommandManager` proof that `NaN`, `+Inf`, `-Inf`, string, and bool inputs trigger zero `move_to` calls during movement and drag states.
- **QA-A01 (`predict.py` & `camera_test.py` CLIs):**
  - Missing image file (including Vietnamese Unicode filename) -> exit code `2`, clean error message on stderr, no `Traceback`.
  - Directory passed as `image_path` -> exit code `2`, clean error message on stderr, no `Traceback`.
  - Corrupt image bytes -> exit code `2`, clean error message on stderr, no `Traceback`.
  - Unavailable webcam index (`--camera 99 --no-window --max-frames 1`) -> exit code `2`, clean `"cannot open webcam"` error on stderr, no `Traceback`.

---

## 3. Integrity & Non-Interference Checks

- **`Quy-model/` protection:** Zero files edited, moved, or retrained; all 5 strict `xfail` defect guards (`BUG-Q01..Q05`) remain intact (`21 passed, 5 xfailed`).
- **`functions/` and `machine_learning/ui/`:** Zero files edited; all strict `xfail` guards (`BUG-F01`, `BUG-U01`, `BUG-U03`, `BUG-U04`) remain intact.
- **Model & Feature Artifact SHA-256 Hashes Verified Unchanged:**
  - `Danh-model/models/best_svm_pipeline.joblib`: `BE64C509CF043B8D278230F1ADCFB44059B5AC9C28C8B415C658924AFCBFF72A`
  - `Danh-model/models/features_train.npz`: `C5192ED04C72587B0EF3553FAAB3A68A5FADAE45807B8AA4E40CAE720718B2D4`
  - `Danh-model/models/features_val.npz`: `6C5D2A0DDD937D568C10DBFB3620537DA6B0178280EE347937C825F2C35BCA38`
  - `Danh-model/models/features_test.npz`: `02BDAD8F16E31496A3F020977914A182632D542B1837C7529FD66389FE2CA394`
  - `Danh-model/models/metadata.json`: `C9DA4C4627DBA01166CC950CFADC2FB0592C4E77B8BB7EEE4C32969735F6F94C`
  - `Quy-model/models/best.joblib`: `04251B8A5BD3B6958AE5CBEE7C205CFAA36CDF17F4CE51F4DA672C99AAFCCF8D`
