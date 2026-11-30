"""Phase 13 regression tests for live virtual mouse diagnosis & fixes (mocked/dry-run only)."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import predict
import virtual_mouse
from gesture_manager import (
    ActionOutcome,
    CommandConfig,
    DryRunMouseBackend,
    GestureCommandManager,
)


# --------------------------------------------------------------------------- #
# F1 (H1): Corner fail-safe must not trap user hand movement or resume in corner
# --------------------------------------------------------------------------- #
def test_phase13_f1_top_left_roi_edge_does_not_trigger_corner_failsafe() -> None:
    backend = DryRunMouseBackend(1920, 1080)
    mgr = GestureCommandManager(backend=backend, config=CommandConfig(pointer_mode="landmark"))

    for tip in [(0.15, 0.15), (0.0, 0.0), (0.15, 0.0), (0.0, 0.15)]:
        mgr.cursor_smoother.reset()
        out = mgr.handle_prediction("MOUSE_UP", index_tip=tip)
        assert out.executed is True
        assert virtual_mouse.check_corner_failsafe(backend) is False

    # Other 3 screen edges remain reachable without tripping top-left fail-safe
    mgr_no_deadzone = GestureCommandManager(
        backend=DryRunMouseBackend(1920, 1080),
        config=CommandConfig(pointer_mode="landmark", ema_alpha=1.0, deadzone_px=0.0),
    )
    assert mgr_no_deadzone.handle_prediction("MOUSE_UP", index_tip=(1.0, 0.0)).executed
    assert mgr_no_deadzone.backend.get_cursor_pos() == (1919, 0)
    assert mgr_no_deadzone.handle_prediction("MOUSE_UP", index_tip=(0.0, 1.0)).executed
    assert mgr_no_deadzone.backend.get_cursor_pos() == (0, 1079)
    assert mgr_no_deadzone.handle_prediction("MOUSE_UP", index_tip=(1.0, 1.0)).executed
    assert mgr_no_deadzone.backend.get_cursor_pos() == (1919, 1079)


def test_phase13_f1_refuses_resume_while_real_cursor_still_in_failsafe_corner(capsys) -> None:
    backend = DryRunMouseBackend(1920, 1080)
    backend.move_to(0, 0)
    mgr = GestureCommandManager(backend=backend, config=CommandConfig())
    mgr.set_paused(True)

    # Attempting to resume while cursor is still at (0, 0) in live mode must refuse
    still_paused, reason = virtual_mouse.toggle_pause_state(
        mgr, backend, live=True, current_reason="FAIL-SAFE"
    )
    assert still_paused is True
    assert mgr.paused is True
    assert reason == "FAIL-SAFE"
    out_msg = capsys.readouterr().out
    assert "Move the real mouse out of the top-left corner" in out_msg

    # Moving cursor out of top-left corner allows clean resume
    backend.move_to(300, 300)
    still_paused2, reason2 = virtual_mouse.toggle_pause_state(
        mgr, backend, live=True, current_reason="FAIL-SAFE"
    )
    assert still_paused2 is False
    assert mgr.paused is False
    assert reason2 == ""


# --------------------------------------------------------------------------- #
# F2 (H2): DPI awareness enabled before GetSystemMetrics
# --------------------------------------------------------------------------- #
def test_phase13_f2_win32_backend_enables_dpi_awareness_before_screen_metrics(monkeypatch) -> None:
    call_order: list[str] = []

    class FakeSendInput:
        argtypes = None
        restype = None

        def __call__(self, n, arr, size):
            return n

    class FakeUser32:
        def __init__(self) -> None:
            self.SendInput = FakeSendInput()

        def SetProcessDpiAwarenessContext(self, ctx) -> int:
            call_order.append("SetProcessDpiAwarenessContext")
            return 1

        def GetSystemMetrics(self, idx: int) -> int:
            call_order.append(f"GetSystemMetrics({idx})")
            return 2880 if idx == 0 else 1620  # simulated unscaled physical px at 150% DPI

    fake_windll = SimpleNamespace(user32=FakeUser32(), kernel32=SimpleNamespace(GetLastError=lambda: 0))
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")

    backend = virtual_mouse.Win32MouseBackend()
    assert backend.dpi_mode == "per_monitor_v2"
    assert backend.get_screen_size() == (2880, 1620)
    assert call_order[0] == "SetProcessDpiAwarenessContext"
    assert call_order[1].startswith("GetSystemMetrics")


def test_phase13_f2_win32_backend_falls_back_when_dpi_context_unavailable(monkeypatch) -> None:
    class FakeSendInput:
        argtypes = None
        restype = None

        def __call__(self, n, arr, size):
            return n

    class LegacyUser32:
        def __init__(self) -> None:
            self.SendInput = FakeSendInput()
            self.dpi_aware_called = False

        def SetProcessDPIAware(self) -> int:
            self.dpi_aware_called = True
            return 1

        def GetSystemMetrics(self, idx: int) -> int:
            return 1920 if idx == 0 else 1080

    legacy_u32 = LegacyUser32()
    fake_windll = SimpleNamespace(user32=legacy_u32, kernel32=SimpleNamespace(GetLastError=lambda: 0))
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")

    backend = virtual_mouse.Win32MouseBackend()
    assert legacy_u32.dpi_aware_called is True
    assert backend.dpi_mode == "system_aware"


# --------------------------------------------------------------------------- #
# F3 (H3): SendInput return count checked & UIPI warning emitted once
# --------------------------------------------------------------------------- #
def test_phase13_f3_sendinput_zero_warns_once_with_uipi_hint_without_crashing(monkeypatch, capsys) -> None:
    class BlockedSendInput:
        argtypes = None
        restype = None

        def __call__(self, n, arr, size):
            return 0  # UIPI blocked

    class FakeUser32:
        def __init__(self) -> None:
            self.SendInput = BlockedSendInput()

        def SetProcessDpiAwarenessContext(self, ctx) -> int:
            return 1

        def GetSystemMetrics(self, idx: int) -> int:
            return 1920 if idx == 0 else 1080

    fake_windll = SimpleNamespace(user32=FakeUser32(), kernel32=SimpleNamespace(GetLastError=lambda: 5))
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")

    backend = virtual_mouse.Win32MouseBackend()
    backend.left_click()
    backend.scroll_vertical(2)

    captured = capsys.readouterr()
    assert backend.send_failure_count == 3  # 2 events in left_click + 1 in scroll_vertical
    assert backend.last_send_error == 5
    # Warning emitted exactly once (not spammed per call)
    assert captured.err.count("UIPI") == 1
    assert "GetLastError=5" in captured.err
    assert "Admin" in captured.err


# --------------------------------------------------------------------------- #
# F4 (H4) & F5 (H5): Clear startup banners & informative HUD diagnostics
# --------------------------------------------------------------------------- #
def test_phase13_f4_dry_run_banner_clearly_warns_real_mouse_will_not_move(monkeypatch, capsys) -> None:
    class FakeCap:
        def isOpened(self) -> bool:
            return True

        def read(self):
            return False, None

        def release(self) -> None:
            pass

    class StubPredictor:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda idx: FakeCap())
    monkeypatch.setattr(virtual_mouse, "GesturePredictor", StubPredictor)

    virtual_mouse.run_virtual_mouse(camera_index=0, live=False, show_window=False)
    out = capsys.readouterr().out
    assert "DRY-RUN: the real mouse will NOT move." in out
    assert "Use --live to control the real mouse." in out


def test_phase13_f4_live_banner_confirms_live_and_failsafe_keys(monkeypatch, capsys) -> None:
    class FakeCap:
        def isOpened(self) -> bool:
            return True

        def read(self):
            return False, None

        def release(self) -> None:
            pass

    class StubPredictor:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda idx: FakeCap())
    monkeypatch.setattr(virtual_mouse, "GesturePredictor", StubPredictor)
    monkeypatch.setattr(virtual_mouse, "Win32MouseBackend", lambda: DryRunMouseBackend(1920, 1080))

    virtual_mouse.run_virtual_mouse(camera_index=0, live=True, show_window=False)
    out = capsys.readouterr().out
    assert "LIVE CONTROL ENABLED" in out
    assert "FAIL-SAFE" in out
    assert "'p'" in out


def test_phase13_f5_hud_draws_raw_label_threshold_status_and_pause_reason(monkeypatch) -> None:
    rendered_texts: list[str] = []

    def spy_put_text(img, text, org, fontFace, fontScale, color, thickness=1, *args, **kwargs):
        rendered_texts.append(text)
        return img

    monkeypatch.setattr(cv2, "putText", spy_put_text)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res = predict.PredictionResult(
        status="LOW_CONFIDENCE",
        label=None,
        raw_label="MOUSE_UP",
        confidence=0.42,
        latency_ms=12.5,
        landmarks=None,
    )
    virtual_mouse.draw_virtual_mouse_hud(
        frame,
        res=res,
        stable_label=None,
        outcome=ActionOutcome("IDLE", False, "unstable or no hand"),
        config=CommandConfig(),
        fps=30.0,
        live_mode=True,
        paused=True,
        threshold=0.65,
        pause_reason="FAIL-SAFE",
    )

    joined = "\n".join(rendered_texts)
    assert "PAUSED (FAIL-SAFE)" in joined
    assert "LOW_CONFIDENCE" in joined
    assert "MOUSE_UP" in joined
    assert "0.65" in joined
    assert "top-left corner" in joined


# --------------------------------------------------------------------------- #
# F6 (H6): Missing hand_landmarker.task reports absolute path & remediation
# --------------------------------------------------------------------------- #
def test_phase13_f6_missing_task_error_shows_resolved_path_and_remediation(tmp_path: Path) -> None:
    missing = tmp_path / "missing_dir" / "hand_landmarker.task"
    with pytest.raises(FileNotFoundError) as excinfo:
        predict.GesturePredictor(task_path=missing)
    msg = str(excinfo.value)
    assert str(missing.resolve()) in msg
    assert "HAND_LANDMARKER_TASK" in msg
    assert "config.py" in msg
