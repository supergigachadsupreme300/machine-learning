"""Regression and integration tests for Phase 7 Virtual Mouse integration."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from gesture_manager import (
    CommandConfig,
    CursorSmoother,
    DryRunMouseBackend,
    GestureCommandManager,
)
from virtual_mouse import Win32MouseBackend, check_corner_failsafe


class _FakeClock:
    def __init__(self, start: float = 100.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_cursor_smoother_roi_calibration_ema_and_deadzone() -> None:
    cs = CursorSmoother(
        screen_width=1001,
        screen_height=501,
        roi_margin_x=0.15,
        roi_margin_y=0.15,
        ema_alpha=0.5,
        deadzone_px=5.0,
    )
    # Corners clamped to ROI bounds
    assert cs.map_normalized_to_screen(0.0, 0.0) == (0.0, 0.0)
    assert cs.map_normalized_to_screen(1.0, 1.0) == (1000.0, 500.0)
    assert cs.map_normalized_to_screen(0.5, 0.5) == pytest.approx((500.0, 250.0))

    # First sample initializes exact position
    assert cs.update(0.5, 0.5) == (500, 250)
    # Micro-jitter inside deadzone (< 5px) suppressed
    assert cs.update(0.501, 0.501) is None
    # Large move smoothed via EMA (alpha=0.5 -> midpoint ~ (750, 375))
    pos = cs.update(0.85, 0.85)
    assert pos == (750, 375)


def test_command_manager_click_debounce_antirepeat_and_cooldown() -> None:
    clock = _FakeClock()
    backend = DryRunMouseBackend()
    cfg = CommandConfig(click_cooldown_s=1.0, release_frames_required=2)
    mgr = GestureCommandManager(backend=backend, config=cfg, clock=clock)

    # First click executes
    out1 = mgr.handle_prediction("CLICK")
    assert out1.executed and out1.action == "CLICK"

    # Holding CLICK across frames & past cooldown is blocked by anti-repeat latch
    clock.advance(2.0)
    out2 = mgr.handle_prediction("CLICK")
    assert not out2.executed and out2.action == "CLICK_LATCHED"

    # Single release frame is not enough (release_frames_required=2)
    mgr.handle_prediction(None)
    out3 = mgr.handle_prediction("CLICK")
    assert not out3.executed and out3.action == "CLICK_LATCHED"

    # Two release frames unlatch; then cooldown check still protects rapid double-clicks
    mgr.handle_prediction(None)
    mgr.handle_prediction(None)
    out4 = mgr.handle_prediction("CLICK")
    assert out4.executed and out4.action == "CLICK"

    # Release 2 frames immediately within cooldown -> blocked by cooldown
    mgr.handle_prediction(None)
    mgr.handle_prediction(None)
    clock.advance(0.2)
    out5 = mgr.handle_prediction("CLICK")
    assert not out5.executed and out5.action == "CLICK_COOLDOWN"

    assert len([e for e in backend.events if e[0] == "left_click"]) == 2


def test_command_manager_drag_lifecycle_and_safe_autorelease() -> None:
    clock = _FakeClock()
    backend = DryRunMouseBackend(1001, 1001)
    cfg = CommandConfig(pointer_mode="landmark", mouse_down_mode="drag", ema_alpha=1.0, deadzone_px=0.0)
    mgr = GestureCommandManager(backend=backend, config=cfg, clock=clock)

    # Start drag
    out1 = mgr.handle_prediction("MOUSE_DOWN", index_tip=(0.5, 0.5))
    assert out1.executed and out1.action == "DRAG_START"
    assert mgr.is_dragging and backend.button_down

    # Drag move tracks index finger
    out2 = mgr.handle_prediction("MOUSE_DOWN", index_tip=(0.85, 0.85))
    assert out2.executed and out2.action == "DRAG_MOVE"
    assert (backend.cursor_x, backend.cursor_y) == (1000, 1000)

    # Unstable/no-hand prediction releases drag immediately
    out3 = mgr.handle_prediction(None)
    assert out3.executed and out3.action == "DRAG_END"
    assert not mgr.is_dragging and not backend.button_down

    # Switching away from MOUSE_DOWN also releases drag before running next command
    mgr.handle_prediction("MOUSE_DOWN", index_tip=(0.5, 0.5))
    assert mgr.is_dragging
    out4 = mgr.handle_prediction("ZOOM_IN")
    assert out4.executed and out4.action == "ZOOM_IN"
    assert not mgr.is_dragging and not backend.button_down


def test_command_manager_scroll_zoom_and_directional_modes() -> None:
    clock = _FakeClock()
    backend = DryRunMouseBackend(1000, 1000)
    cfg = CommandConfig(
        pointer_mode="directional",
        mouse_down_mode="move_down",
        directional_step_px=20,
        scroll_ticks=3,
        scroll_cooldown_s=0.2,
        zoom_cooldown_s=0.5,
        release_frames_required=1,
    )
    mgr = GestureCommandManager(backend=backend, config=cfg, clock=clock)

    start_x, start_y = backend.get_cursor_pos()
    mgr.handle_prediction("MOUSE_UP")
    mgr.handle_prediction("MOUSE_RIGHT")
    mgr.handle_prediction("MOUSE_DOWN")
    mgr.handle_prediction("MOUSE_LEFT")
    assert backend.get_cursor_pos() == (start_x, start_y)

    # Scroll rate limiting
    assert mgr.handle_prediction("SCROLL_UP").executed
    assert not mgr.handle_prediction("SCROLL_UP").executed  # cooldown
    clock.advance(0.25)
    assert mgr.handle_prediction("SCROLL_DOWN").executed
    clock.advance(0.25)
    assert mgr.handle_prediction("SCROLL_LEFT").executed
    clock.advance(0.25)
    assert mgr.handle_prediction("SCROLL_RIGHT").executed

    scroll_events = [e for e in backend.events if e[0].startswith("scroll_")]
    assert scroll_events == [
        ("scroll_vertical", (3,)),
        ("scroll_vertical", (-3,)),
        ("scroll_horizontal", (-3,)),
        ("scroll_horizontal", (3,)),
    ]

    # Zoom anti-repeat + cooldown
    assert mgr.handle_prediction("ZOOM_OUT").executed
    assert not mgr.handle_prediction("ZOOM_OUT").executed  # latched
    mgr.handle_prediction(None)
    clock.advance(0.6)
    assert mgr.handle_prediction("ZOOM_OUT").executed

    # Unknown label rejected
    with pytest.raises(ValueError, match="Unknown gesture"):
        mgr.handle_prediction("NEUTRAL")


def test_command_config_validation_and_failsafe() -> None:
    with pytest.raises(ValueError):
        CommandConfig(pointer_mode="invalid")
    with pytest.raises(ValueError):
        CommandConfig(ema_alpha=0.0)
    with pytest.raises(ValueError):
        CommandConfig(click_cooldown_s=-0.1)

    backend = DryRunMouseBackend()
    backend.move_to(500, 500)
    assert not check_corner_failsafe(backend)
    backend.move_to(1, 2)
    assert check_corner_failsafe(backend)

    # Read-only Win32 system metrics check (no OS cursor/click mutation)
    if sys.platform == "win32":
        w32 = Win32MouseBackend()
        w, h = w32.get_screen_size()
        assert w > 0 and h > 0
        cx, cy = w32.get_cursor_pos()
        assert isinstance(cx, int) and isinstance(cy, int)


def test_virtual_mouse_cli_validation() -> None:
    proc_bad = subprocess.run(
        [sys.executable, str(MODULE_DIR / "virtual_mouse.py"), "--threshold", "1.5"],
        capture_output=True,
        text=True,
    )
    assert proc_bad.returncode == 2
