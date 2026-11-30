# PHASE 13 — LIVE VIRTUAL MOUSE DIAGNOSIS & CONTROLLED FIX REPORT (`Danh-model/` ONLY)

**Scope:** `Danh-model/`, `Danh-model/tests/`, `Danh-model/reports/` **ONLY**  
**Mode:** Controlled diagnosis + minimal surgical fixes + mocked/dry-run verification (no `--live` execution, no real `SendInput`/`SetCursorPos`, no model retraining, no dataset edits)  
**Baseline Pytest:** `159 passed`  
**Post-Fix Pytest:** **`168 passed, 0 failed, 0 skipped, 0 xfailed`** (`+9` new tests in `test_phase13_live_mouse_fixes.py`)  

---

## A. Executive Summary

- **Verdict:** **PASS** — all 6 hypotheses (`H1–H6`) explaining why users experience `"không điều khiển được chuột"` / fail-safe lockouts / silent DPI or UIPI issues on Windows were confirmed via read-only code inspection and non-live probes, fixed minimally with `F1–F6`, verified with 9 new mocked/dry-run regression tests (red-before-fix -> green-after-fix), and confirmed regression-free across the entire module suite (**`168/168` passed**).
- **Test Counts:**
  - Before fixes: `159 passed` (`python -m pytest Danh-model/tests -q`, `55.40s`).
  - Phase 13 new tests before fix: `8 failed` (`test_phase13_live_mouse_fixes.py`, proving pre-fix reproduction).
  - Phase 13 new tests after fix: **`9 passed`** (`2.20s`).
  - Full suite after fix: **`168 passed`** (`python -m pytest Danh-model/tests -q -ra --tb=short`, `54.28s`).
- **Model & Dataset Protection:** All 6 SHA-256 digests under `Danh-model/models/` (`best_svm_pipeline.joblib`, `features_{train,val,test}.npz`, `metadata.json`, `extraction_manifest.json`) remain bit-identical to pre-Phase 13 baseline.

---

## B. Scope Compliance

- Modified **only**:
  - `Danh-model/gesture_manager.py`
  - `Danh-model/virtual_mouse.py`
  - `Danh-model/predict.py`
  - `Danh-model/tests/test_phase13_live_mouse_fixes.py` *(new)*
  - `Danh-model/reports/PHASE_13_LIVE_VIRTUAL_MOUSE_FIX_REPORT.md` *(new)*
- Confirmed **zero** execution of `virtual_mouse.py --live` and **zero** real OS `SendInput`/`SetCursorPos` calls (all tests used `DryRunMouseBackend` or monkeypatched `ctypes.windll`/`cv2`).
- Confirmed **zero** edits to `Danh-model/models/*`, `data/*`, `Quy-model/`, root-level scripts, UI, `functions/`, or `qa/`.
- `git diff --name-only` is empty (0 modified tracked files).

---

## C. Bảng giả thuyết H1–H6 (`CONFIRMED` / `REJECTED`)

| Hypothesis | Verdict | Pre-Fix Evidence |
|---|---|---|
| **H1 (Corner Fail-Safe Trap)** | **CONFIRMED** | Probe with `CommandConfig()` + `DryRunMouseBackend(1920, 1080)` moving to `index_tip=(0.15, 0.15)` mapped to `(0, 0)`, making `check_corner_failsafe(backend) == True`. Calling `set_paused(False)` kept `pos=(0, 0)` and `check_corner_failsafe(backend) == True`, so the next loop frame immediately re-paused. |
| **H2 (Missing Windows DPI Awareness)** | **CONFIRMED** | `Win32MouseBackend.__init__` (`virtual_mouse.py:95-104`) performed no DPI awareness initialization before `GetSystemMetrics(0/1)`. At 125%/150% scaling, Windows virtualizes metrics/coordinates. |
| **H3 (`SendInput` Return Value Ignored)** | **CONFIRMED** | `Win32MouseBackend._send` (`virtual_mouse.py:106-108`) discarded `SendInput(...)` return count (`0` when blocked by Windows UIPI on Admin/elevated windows) with zero warning or error state. |
| **H4 (Unclear DRY-RUN Startup Banner)** | **CONFIRMED** | `run_virtual_mouse` (`virtual_mouse.py:296-299`) printed `"Virtual Mouse started in DRY-RUN (SAFE) mode..."`, not warning plainly that the real mouse will NOT move unless `--live` is passed. |
| **H5 (Insufficient HUD Diagnostics)** | **CONFIRMED** | `draw_virtual_mouse_hud` (`virtual_mouse.py:220-255`) omitted `raw_label`, confidence vs `threshold` comparison, explicit `status` field (`OK`/`LOW_CONFIDENCE`/`NO_HAND`), and pause cause (`USER` vs `FAIL-SAFE`). |
| **H6 (Unhelpful Missing Task Path Error)** | **CONFIRMED** | `GesturePredictor.__init__` (`predict.py:362`) raised `FileNotFoundError: MediaPipe task file not found: <raw_arg>` without `.resolve()` path or `HAND_LANDMARKER_TASK` (`config.py`) guidance. |

---

## D. Chi tiết các Fix đã áp dụng (`F1–F6`)

### F1 (H1) — Corner Fail-Safe Protection & Safe Resume Guard
- **Root Cause:** Landmark top-left ROI edge (`0.15, 0.15`) mapped directly to `(0, 0)` inside the `<= (2, 2)` fail-safe trigger box, and `'p'` resumed immediately even when the real cursor remained inside `(<=2, <=2)`.
- **Files / Lines Changed:**
  - `Danh-model/gesture_manager.py:107,133-140,348-371`: Added `failsafe_inset_px: int = 4` to `CommandConfig` (with validation) and `_clamp_outside_failsafe_corner()` inside `_step_landmark()` so gesture-driven landmark targets near `(0..3, 0..3)` clamp cleanly to `(4, 4)` (while raw `CursorSmoother` ROI unit-test math and all 3 other edges `(1919, 0)`, `(0, 1079)`, `(1919, 1079)` remain 100% preserved).
  - `Danh-model/virtual_mouse.py:231-244,412-455`: Added `toggle_pause_state()` refusing resume when `live=True` and `check_corner_failsafe(backend)` is still `True`, printing `"Move the real mouse out of the top-left corner, then press 'p'"` and keeping `pause_reason="FAIL-SAFE"`.
- **Tests:** `test_phase13_f1_top_left_roi_edge_does_not_trigger_corner_failsafe`, `test_phase13_f1_refuses_resume_while_real_cursor_still_in_failsafe_corner`.
- **Before / After:** `(0.15, 0.15)` -> `(0, 0)` (`failsafe=True`) -> after fix `(4, 4)` (`failsafe=False`); resuming while real cursor is at `(0, 0)` -> previously re-paused silently -> after fix refuses resume with clear prompt until moved out of corner.

### F2 (H2) — Process DPI Awareness Initialization
- **Root Cause:** `Win32MouseBackend.__init__` queried `GetSystemMetrics` in DPI-unaware mode by default.
- **Files / Lines Changed:** `Danh-model/virtual_mouse.py:82-104,122-123`: Added `_enable_dpi_awareness(user32)` (tries `SetProcessDpiAwarenessContext(-4)` -> `shcore.SetProcessDpiAwareness(2)` -> `SetProcessDPIAware()`, guarded by `try/except`) and invoked it at `Win32MouseBackend.__init__` startup before any `GetSystemMetrics` call.
- **Tests:** `test_phase13_f2_win32_backend_enables_dpi_awareness_before_screen_metrics`, `test_phase13_f2_win32_backend_falls_back_when_dpi_context_unavailable`.
- **Before / After:** No DPI awareness -> Per-Monitor v2 (with legacy fallback) enabled safely before screen coordinate queries.

### F3 (H3) — `SendInput` Return Value & Single UIPI Warning
- **Root Cause:** `Win32MouseBackend._send` ignored `SendInput` return count `0`.
- **Files / Lines Changed:** `Danh-model/virtual_mouse.py:124-152`: Captured `sent = SendInput(...)`, read `kernel32.GetLastError()` on `sent != len(inputs)`, tracked `send_failure_count` / `last_send_error`, and printed one non-spamming `WARNING` to `stderr` mentioning UIPI / Administrator windows without raising.
- **Test:** `test_phase13_f3_sendinput_zero_warns_once_with_uipi_hint_without_crashing`.
- **Before / After:** Silent failure (`return None`) -> explicit single warning with `GetLastError` & UIPI hint; loop stays alive.

### F4 (H4) — Clear `DRY-RUN` and `LIVE` Banners
- **Root Cause:** Previous banner did not state clearly that the physical mouse will stay idle without `--live`.
- **Files / Lines Changed:** `Danh-model/virtual_mouse.py:389-400`.
- **Tests:** `test_phase13_f4_dry_run_banner_clearly_warns_real_mouse_will_not_move`, `test_phase13_f4_live_banner_confirms_live_and_failsafe_keys`.
- **Before / After:** Prints `"DRY-RUN: the real mouse will NOT move. Use --live to control the real mouse."` when `live=False`, and explicit `"LIVE CONTROL ENABLED..."` with fail-safe instructions when `live=True`.

### F5 (H5) — Diagnostic HUD Details
- **Root Cause:** HUD hid `raw_label`, confidence vs `threshold`, explicit `res.status`, and pause reason (`USER` vs `FAIL-SAFE`).
- **Files / Lines Changed:** `Danh-model/virtual_mouse.py:247-350,439-451`: Added optional `threshold` and `pause_reason` parameters to `draw_virtual_mouse_hud()` displaying `Mode: PAUSED (USER|FAIL-SAFE)`, `Status: ... | Raw: ... | Conf: ... (<|>= thr ...)`, `Action`, `FPS`, and fail-safe recovery prompt.
- **Test:** `test_phase13_f5_hud_draws_raw_label_threshold_status_and_pause_reason`.

### F6 (H6) — Actionable Missing `hand_landmarker.task` Message
- **Root Cause:** Missing task exception printed raw un-resolved path without remediation hint.
- **Files / Lines Changed:** `Danh-model/predict.py:361-367`: Shows `task_path.resolve()` plus instruction to place `'hand_landmarker.task'` there or update `HAND_LANDMARKER_TASK` in `Danh-model/config.py`.
- **Test:** `test_phase13_f6_missing_task_error_shows_resolved_path_and_remediation`.

---

## E. Hạn chế còn lại & Ghi chú thiết kế

1. **Windows UIPI với cửa sổ Administrator / Elevated:** Không một tiến trình user-level nào (kể cả đã kiểm tra `SendInput` + bật DPI awareness) có thể gửi input chuột/phím vào cửa sổ đang chạy Run as Administrator nếu bản thân terminal chạy `virtual_mouse.py --live` không có cùng privilege level (bản vá F3 cảnh báo rõ cho người dùng khi gặp).
2. **Đa màn hình (Multi-monitor):** `GetSystemMetrics(0/1)` và `SetCursorPos` ánh xạ trên không gian màn hình chính (`primary display`); hỗ trợ virtual desktop tọa độ âm hay màn hình phụ khác DPI nằm ngoài phạm vi tối thiểu Phase 13.
3. **Chất lượng ML ở một số cử chỉ (giữ nguyên theo phạm vi):** Theo Phase 11, `MOUSE_UP` có recall `71.57%` trên Subject `D` và tỷ lệ detect landmarks hướng xuống (`MOUSE_DOWN`/`SCROLL_DOWN`) khoảng `66–69%`. Ngoài ra, thiết kế hiện tại chỉ di chuyển con trỏ bằng 4 cử chỉ `MOUSE_*` (và `MOUSE_DOWN` drag); nếu người dùng muốn đổi thiết kế cho phép cử chỉ khác hoặc con trỏ tự do mọi lúc, cần phê duyệt thiết kế riêng ở phase tiếp theo.
4. **Chưa chạy live hardware desktop:** Theo ràng buộc Phase 13, toàn bộ hành vi `--live` OS được xác minh qua mock `ctypes` / `DryRunMouseBackend`, chờ người dùng kiểm thử thủ công bằng checklist bên dưới.

---

## F. Checklist xác minh thủ công cho người dùng

1. Chạy `python Danh-model/virtual_mouse.py` (không `--live`): HUD phải ghi `DRY-RUN (SAFE)`, console in rõ `DRY-RUN: the real mouse will NOT move.`, chuột thật đứng yên.
2. Chạy `python Danh-model/virtual_mouse.py --live --threshold 0.65`: HUD phải ghi `LIVE CONTROL`.
3. Đưa ngón trỏ tới 4 mép ROI: con trỏ tới được sát mép màn hình nhưng **KHÔNG** tự kích hoạt fail-safe pause.
4. Chủ động kéo chuột thật bằng tay/touchpad vào góc trên-trái: chương trình phải tự chuyển sang `PAUSED (FAIL-SAFE)`; bấm `'p'` khi con trỏ thật vẫn nằm trong góc phải bị từ chối kèm thông báo yêu cầu đưa chuột ra khỏi góc trước khi resume.
5. Thử trên màn hình Windows scale `100%` và `125%`/`150%`: con trỏ phải di chuyển phủ hết toàn bộ diện tích màn hình chính.
6. Thử hover/click vào cửa sổ chạy bằng Administrator (ví dụ Task Manager / Admin PowerShell): nếu hệ điều hành chặn input, terminal stderr phải xuất hiện đúng 1 dòng cảnh báo `WARNING: SendInput injected ... Windows UIPI ... Admin`.
