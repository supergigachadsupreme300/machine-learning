# PHASE 9.2 — QA-A02 SAFETY REPORT (`CursorSmoother`)

**Finding ID:** `QA-A02`  
**Severity:** Low (Safety Hardening)  
**Target File:** `machine-learning/Danh-model/gesture_manager.py`  
**Ownership:** `Danh-model/` (Authorized Scope)  
**Status:** **FIXED & VERIFIED**

---

## 1. Root Cause Analysis

Before the fix, `CursorSmoother.map_normalized_to_screen()` (`Danh-model/gesture_manager.py:155-169`) computed:

```python
clamped_x = max(x_min, min(x_max, float(norm_x)))
clamped_y = max(y_min, min(y_max, float(norm_y)))
```

Because IEEE-754 `NaN` comparisons evaluate `False`, Python's `min(x_max, float("nan"))` evaluates `float("nan") < x_max` as `False` and returns the first argument (`x_max`). Similarly, `+Inf` and `-Inf` clamped silently to `x_max`/`x_min`. Thus, invalid/corrupted detection inputs (e.g., `(nan, 0.5)` on a `1000x500` screen) silently resolved to valid ROI corner coordinates `(999.0, 249.5)` and flowed through `CursorSmoother.update()` into `backend.move_to()`, corrupting EMA smoothing state (`_smooth_x`, `_smooth_y`) and risking sudden cursor jumps. Additionally, `CursorSmoother.__init__()` coerced `screen_width <= 0` or `screen_height <= 0` via `max(1, int(...))` without validating `roi_margin_x`, `roi_margin_y`, `ema_alpha`, or `deadzone_px`.

---

## 2. Callers & Contract Compatibility Assessment

All callers in `Danh-model/` were inspected:
- `GestureCommandManager._move_cursor()` (`Danh-model/gesture_manager.py`) and drag move (`handle_prediction`) call `cursor_smoother.update(index_tip[0], index_tip[1])` and skip `backend.move_to(...)` whenever `update()` returns `None`.
- `virtual_mouse.py:320-325` extracts `(float(lm8.x), float(lm8.y))` and passes it to `manager.handle_prediction(...)`.
- Existing unit test `test_phase7_virtual_mouse.py::test_cursor_smoother_roi_calibration_ema_and_deadzone` requires finite normalized values including ROI edges and `[0.0, 1.0]` bounds (`(0.0, 0.0) -> (0.0, 0.0)`, `(1.0, 1.0) -> (1000.0, 500.0)` on `1001x501`) to map deterministically.

---

## 3. Applied Safety Fix

Changes made in `machine-learning/Danh-model/gesture_manager.py`:

1. **Strict numeric/finite coercion (`_to_finite_float`):** Rejects `bool`, `np.bool_`, `str`, `bytes`, `None`, `NaN`, `+Inf`, `-Inf`, and non-convertible objects, returning `None`.
2. **Constructor validation (`CursorSmoother.__init__`):** Raises `ValueError` on invalid screen dimensions (`<= 0`, `bool`, non-integer) or non-finite/out-of-range ROI/smoothing parameters (`roi_margin` not in `[0.0, 0.5)`, `ema_alpha` not in `(0.0, 1.0]`, `deadzone_px < 0.0`).
3. **Explicit invalid coordinate handling (`map_normalized_to_screen` & `update`):**
   - `map_normalized_to_screen(norm_x, norm_y)` returns `None` when either coordinate is non-finite or non-numeric, while keeping finite ROI clamping intact.
   - `update(norm_x, norm_y)` returns `None` immediately when `map_normalized_to_screen` returns `None`, leaving `_smooth_x` and `_smooth_y` untouched (preserving the previous safe cursor state).
4. **Command manager guardrail (`GestureCommandManager._step_landmark`):** Rejects malformed tuples or non-finite coordinates cleanly as `ActionOutcome("MOVE_INVALID", False, ...)` / `ActionOutcome("DRAG_INVALID", False, ...)` before touching `backend.move_to(...)`.

---

## 4. Regression Verification (Mocks & `DryRunMouseBackend` Only)

No live OS mouse control was executed. Regression coverage added in `Danh-model/tests/test_phase9_safety_and_cli.py`:
- `test_qa_a02_map_rejects_non_finite_and_non_numeric_coords` (`NaN`, `+Inf`, `-Inf`, `np.nan`, `np.inf`, `bool`, `str`, `None`) — **13/13 passed**.
- `test_qa_a02_update_preserves_previous_safe_cursor_state` — **passed**.
- `test_qa_a02_valid_boundaries_and_out_of_roi_finite_clamping` (`0.0`, `0.1`, `0.9`, `1.0`, `-0.5`, `1.5`) — **passed**.
- `test_qa_a02_invalid_dimensions_or_params_raise_value_error` — **9/9 passed**.
- `test_qa_a02_invalid_coords_produce_zero_mouse_actions` (proves `DryRunMouseBackend.events` records zero `move_to` events on invalid coordinates) — **passed**.
- Pre-existing `Danh-model/tests/test_phase7_virtual_mouse.py` — **6/6 passed**.
