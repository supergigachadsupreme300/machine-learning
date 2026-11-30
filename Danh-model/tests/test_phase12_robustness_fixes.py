"""Phase 12 regression tests for AUD-11-01 (virtual_mouse camera CLI) and AUD-12-01 (drag-start validation)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MODULE_DIR.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import virtual_mouse
from gesture_manager import CommandConfig, DryRunMouseBackend, GestureCommandManager


class _FakeClock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


# --------------------------------------------------------------------------- #
# AUD-11-01: virtual_mouse camera initialization failure handling (mocked/CLI)
# --------------------------------------------------------------------------- #
def test_aud11_01_cli_unavailable_camera_exits_2_without_traceback() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(MODULE_DIR / "virtual_mouse.py"),
            "--camera",
            "99",
            "--no-window",
            "--max-frames",
            "1",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert "error:" in proc.stderr.lower()
    assert "cannot open webcam index 99" in proc.stderr.lower()


def test_aud11_01_unopened_camera_releases_resource_skips_inference_and_mouse(monkeypatch) -> None:
    events: list[str] = []
    backend = DryRunMouseBackend()

    class FakeClosedCap:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            events.append("cap_released")

    class SpyPredictor:
        def __init__(self, *args, **kwargs) -> None:
            events.append("predictor_init")

        def predict_bgr(self, frame):
            events.append("predict_bgr")
            raise AssertionError("Inference must not run when camera failed to open")

        def close(self) -> None:
            events.append("predictor_closed")

    monkeypatch.setattr(cv2, "VideoCapture", lambda idx: FakeClosedCap())
    monkeypatch.setattr(virtual_mouse, "DryRunMouseBackend", lambda: backend)
    monkeypatch.setattr(virtual_mouse, "GesturePredictor", SpyPredictor)

    with pytest.raises(RuntimeError, match="Cannot open webcam index 99"):
        virtual_mouse.run_virtual_mouse(camera_index=99, max_frames=1, show_window=False)

    assert "cap_released" in events
    assert "predict_bgr" not in events
    assert backend.events == []


def test_aud11_01_videocapture_exception_skips_inference_and_mouse_and_exits_2(monkeypatch) -> None:
    backend = DryRunMouseBackend()
    infer_calls = 0

    class SpyPredictor:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def predict_bgr(self, frame):
            nonlocal infer_calls
            infer_calls += 1

        def close(self) -> None:
            pass

    def boom_capture(idx: int):
        raise OSError(f"camera driver error for index {idx}")

    monkeypatch.setattr(cv2, "VideoCapture", boom_capture)
    monkeypatch.setattr(virtual_mouse, "DryRunMouseBackend", lambda: backend)
    monkeypatch.setattr(virtual_mouse, "GesturePredictor", SpyPredictor)
    monkeypatch.setattr(sys, "argv", ["virtual_mouse.py", "--camera", "3", "--no-window", "--max-frames", "1"])

    with pytest.raises(SystemExit) as excinfo:
        virtual_mouse.main()

    assert excinfo.value.code == 2
    assert infer_calls == 0
    assert backend.events == []


# --------------------------------------------------------------------------- #
# AUD-12-01: GestureCommandManager drag-start malformed & non-finite landmarks
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "bad_tip",
    [
        (),
        (1,),
        (0.5, 0.5, 0.5),
        "bad",
        ("0.5", 0.5),
        (True, 0.5),
        (0.5, False),
        (float("nan"), 0.5),
        (0.5, float("inf")),
        (float("-inf"), 0.5),
        (np.nan, np.float32(0.5)),
        object(),
    ],
)
def test_aud12_01_mouse_down_drag_start_rejects_malformed_index_tip(bad_tip) -> None:
    clock = _FakeClock()
    backend = DryRunMouseBackend(1920, 1080)
    cfg = CommandConfig(pointer_mode="landmark", mouse_down_mode="drag", ema_alpha=1.0, deadzone_px=0.0)
    mgr = GestureCommandManager(backend=backend, config=cfg, clock=clock)

    outcome = mgr.handle_prediction("MOUSE_DOWN", index_tip=bad_tip)

    assert outcome.action == "DRAG_INVALID"
    assert outcome.executed is False
    assert mgr.is_dragging is False
    assert backend.button_down is False
    assert backend.events == []
    assert backend.get_cursor_pos() == (960, 540)

    # Invalid attempt must not corrupt subsequent valid drag lifecycle
    start = mgr.handle_prediction("MOUSE_DOWN", index_tip=(0.5, 0.5))
    assert start.executed is True and start.action == "DRAG_START"
    assert mgr.is_dragging is True and backend.button_down is True

    move = mgr.handle_prediction("MOUSE_DOWN", index_tip=(0.85, 0.85))
    assert move.executed is True and move.action == "DRAG_MOVE"
    assert backend.get_cursor_pos() == (1919, 1079)

    end = mgr.handle_prediction(None)
    assert end.executed is True and end.action == "DRAG_END"
    assert mgr.is_dragging is False and backend.button_down is False


def test_aud12_01_drag_accepts_none_list_valid_and_out_of_range_finite_and_preserves_debounce() -> None:
    clock = _FakeClock()
    backend = DryRunMouseBackend(1001, 1001)
    cfg = CommandConfig(
        pointer_mode="landmark",
        mouse_down_mode="drag",
        ema_alpha=1.0,
        deadzone_px=0.0,
        release_frames_required=2,
        click_cooldown_s=1.0,
    )
    mgr = GestureCommandManager(backend=backend, config=cfg, clock=clock)

    # None index_tip preserves existing optional-landmark drag behavior
    start_none = mgr.handle_prediction("MOUSE_DOWN", index_tip=None)
    assert start_none.executed is True and start_none.action == "DRAG_START"
    assert mgr.is_dragging is True and backend.button_down is True
    assert mgr.handle_prediction("MOUSE_DOWN", index_tip=None).action == "DRAG_HOLD"
    assert mgr.handle_prediction(None).action == "DRAG_END"

    # List with two valid finite floats + out-of-[0,1] finite clamping work safely
    start_list = mgr.handle_prediction("MOUSE_DOWN", index_tip=[0.5, 0.5])
    assert start_list.executed is True and start_list.action == "DRAG_START"
    move_clamped = mgr.handle_prediction("MOUSE_DOWN", index_tip=(-0.4, 1.4))
    assert move_clamped.executed is True and move_clamped.action == "DRAG_MOVE"
    assert backend.get_cursor_pos() == (0, 1000)
    assert mgr.handle_prediction(None).action == "DRAG_END"

    # Discrete debounce contract stays untouched after invalid + valid drag sequences
    assert mgr.handle_prediction("MOUSE_DOWN", index_tip=()).action == "DRAG_INVALID"
    assert mgr.handle_prediction("CLICK").action == "CLICK"
    clock.advance(2.0)
    assert mgr.handle_prediction("CLICK").action == "CLICK_LATCHED"
    mgr.handle_prediction(None)
    assert mgr.handle_prediction("CLICK").action == "CLICK_LATCHED"
    mgr.handle_prediction(None)
    mgr.handle_prediction(None)
    assert mgr.handle_prediction("CLICK").action == "CLICK"
