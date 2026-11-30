# PHASE 14 — DOCUMENTATION CLEANUP & LIVE-TEST READINESS REPORT (`Danh-model/` ONLY)

**Scope:** `Danh-model/reports/` and `Danh-model/README.md` **ONLY**  
**Goal:** Close `AUD-11-02` (`LOW`, documentation staleness) and prepare clear live-test guidance & manual log template without altering any Python source, tests, `models/*`, `requirements.txt`, or `data/*`.  
**Status:** **PASS — `AUD-11-02` CLOSED**

---

## 1. Summary of Documentation Changes

1. **Added `SUPERSEDED (snapshot lịch sử)` warning headers** to the top of all 4 historical snapshot reports while keeping all original historical content intact underneath:
   - `Danh-model/reports/qa_test_report.md`
   - `Danh-model/reports/QA_FOLDER_VERIFICATION_REPORT.md`
   - `Danh-model/reports/PHASE_8_FINAL_RESEARCH_REPORT.md` *(historical text preserved; top banner directs readers to `QA_AUDIT_DANH_MODEL_V6.md` `168/168 tests`)*
   - `Danh-model/reports/DANH_MODEL_QA_REPORT.md`
2. **Updated `Danh-model/reports/qa_findings.json`:**
   - Updated `BUG-13`, `BUG-14`, `BUG-15` `"status"` from `"OPEN"` to `"CLOSED"`, added `"closed_in_phase"` (`"Phase 5.1"`, `"Phase 5.2"`, `"Phase 5.3"`), and pointed `"evidence"` to the corresponding Phase 5 reports + `QA_AUDIT_DANH_MODEL_V6.md` (`168/168`).
   - Added closed `OBS-D1` entry (`"status": "CLOSED"`, `"closed_in_phase": "Phase 9.3"`, `"evidence": "Danh-model/reports/PHASE_9_3_CLI_ERROR_HANDLING_REPORT.md"`, referencing `QA_FOLDER_VERIFICATION_REPORT.md` origin) without modifying other finding fields.
   - Validated JSON syntax with `python -m json.tool Danh-model/reports/qa_findings.json`.
3. **Updated `Danh-model/README.md`:**
   - Added `## 5. Live test với webcam thật` covering safe dry-run -> `--live --threshold 0.65` run order, top-left fail-safe & `'p'` resume rule, Windows UIPI Admin-window note, ML recall/detection caveats (`MOUSE_DOWN`/`SCROLL_DOWN` `~66–69%`, `MOUSE_UP` `71.57%`) with lighting/distance tips (`40–70 cm`), and external `hand_landmarker.task` path dependency (`machine_learning/ui/models/hand_landmarker.task`).
4. **Created `Danh-model/reports/LIVE_TEST_LOG_TEMPLATE.md`:**
   - Manual verification template with environment fields (date, machine, Windows version, screen resolution + DPI scale, lighting/background, camera index), 11-gesture accuracy/confusion table, and Phase 13 6-step manual checklist (`PASS`/`FAIL`).

---

## 2. Verification Results

- **JSON validation:** `python -m json.tool Danh-model/reports/qa_findings.json` -> **`JSON_TOOL_OK` (exit `0`)**.
- **Full `Danh-model/` pytest suite:** `python -m pytest Danh-model/tests -q --tb=short` -> **`168 passed in 51.92s`** (`0` failed, `0` skipped, `0` xfailed).
- **Non-interference:** Zero `.py`, test, `requirements.txt`, or `data/*` files modified; `virtual_mouse.py --live` not run; zero files modified outside `Danh-model/`.
- **`Danh-model/models/*` SHA-256 Verification (unchanged bit-for-bit):**
  - `best_svm_pipeline.joblib`: `BE64C509CF043B8D278230F1ADCFB44059B5AC9C28C8B415C658924AFCBFF72A`
  - `features_train.npz`: `C5192ED04C72587B0EF3553FAAB3A68A5FADAE45807B8AA4E40CAE720718B2D4`
  - `features_val.npz`: `6C5D2A0DDD937D568C10DBFB3620537DA6B0178280EE347937C825F2C35BCA38`
  - `features_test.npz`: `02BDAD8F16E31496A3F020977914A182632D542B1837C7529FD66389FE2CA394`
  - `metadata.json`: `C9DA4C4627DBA01166CC950CFADC2FB0592C4E77B8BB7EEE4C32969735F6F94C`
  - `extraction_manifest.json`: `6794FAADD790B3E3E224026482CC6042681959CC518E8719436785E69049A894`
- **`AUD-11-02` Disposition:** **CLOSED** (all V6-flagged stale markdown snapshots now carry top `SUPERSEDED` headers pointing to `QA_AUDIT_DANH_MODEL_V6.md`, and `qa_findings.json` closes `BUG-13/14/15` and `OBS-D1`).

---

## 3. Danh sách file đã thay đổi / tạo mới

- Sửa:
  - `Danh-model/reports/qa_test_report.md`
  - `Danh-model/reports/QA_FOLDER_VERIFICATION_REPORT.md`
  - `Danh-model/reports/PHASE_8_FINAL_RESEARCH_REPORT.md`
  - `Danh-model/reports/DANH_MODEL_QA_REPORT.md`
  - `Danh-model/reports/qa_findings.json`
  - `Danh-model/README.md`
- Tạo mới:
  - `Danh-model/reports/LIVE_TEST_LOG_TEMPLATE.md`
  - `Danh-model/reports/PHASE_14_DOC_CLEANUP_REPORT.md`
