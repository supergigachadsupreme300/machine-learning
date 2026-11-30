"""Regression tests for directional label-based cursor control, smoother hysteresis, and pause freeze."""

from __future__ import annotations

import inspect
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import collect_dataset
import config
import predict
import virtual_mouse
from gesture_manager import ActionOutcome, CommandConfig, DryRunMouseBackend, GestureCommandManager


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _lm21(x: float = 0.5, y: float = 0.5):
    return [SimpleNamespace(x=x, y=y, z=0.0) for _ in range(21)]


# --------------------------------------------------------------------------- #
# 1 & 2) Directional speed * dt, screen boundary clamp, and coordinate independence
# --------------------------------------------------------------------------- #
def test_directional_mouse_up_10_frames_moves_exact_speed_times_dt_no_horizontal() -> None:
    clock = _FakeClock()
    backend = DryRunMouseBackend(1920, 1080)  # starts at (960, 540)
    start_x, start_y = backend.get_cursor_pos()

    cfg = CommandConfig(cursor_speed_px_per_s=300.0, max_dt_s=0.1)
    mgr = GestureCommandManager(backend=backend, config=cfg, clock=clock)

    dt = 0.02  # 300 * 0.02 = 6 px/frame -> 10 frames = 60 px up
    for _ in range(10):
        out = mgr.handle_prediction("MOUSE_UP", index_tip=(0.1, 0.9), dt=dt)
        assert out.executed is True
        assert out.action == "MOVE"

    end_x, end_y = backend.get_cursor_pos()
    assert end_x == start_x  # zero horizontal drift
    assert end_y == start_y - int(round(300.0 * dt * 10))


def test_directional_dt_clamped_by_max_dt_and_bounds_clamped() -> None:
    backend = DryRunMouseBackend(100, 100)
    backend.move_to(50, 10)
    cfg = CommandConfig(cursor_speed_px_per_s=400.0, max_dt_s=0.05)  # max 20 px/frame
    mgr = GestureCommandManager(backend=backend, config=cfg)

    # Lag spike dt=5.0s must be clamped to max_dt_s=0.05 -> 20 px up -> y=0 (clamped)
    mgr.handle_prediction("MOUSE_UP", dt=5.0)
    assert backend.get_cursor_pos() == (50, 0)
    mgr.handle_prediction("MOUSE_UP", dt=0.05)
    assert backend.get_cursor_pos() == (50, 0)


def test_landmark_coordinate_changes_do_not_alter_directional_movement() -> None:
    backend1 = DryRunMouseBackend(1920, 1080)
    backend2 = DryRunMouseBackend(1920, 1080)
    mgr1 = GestureCommandManager(backend=backend1, config=CommandConfig(cursor_speed_px_per_s=400.0))
    mgr2 = GestureCommandManager(backend=backend2, config=CommandConfig(cursor_speed_px_per_s=400.0))

    # Same label MOUSE_LEFT, wildly different hand coordinates -> identical cursor movement
    for tip1, tip2 in [((0.1, 0.1), (0.9, 0.9)), ((0.8, 0.2), (0.2, 0.8)), ((0.5, 0.5), (0.05, 0.95))]:
        mgr1.handle_prediction("MOUSE_LEFT", index_tip=tip1, dt=0.025)
        mgr2.handle_prediction("MOUSE_LEFT", index_tip=tip2, dt=0.025)

    assert backend1.get_cursor_pos() == backend2.get_cursor_pos()
    assert backend1.get_cursor_pos()[0] < 960
    assert backend1.get_cursor_pos()[1] == 540


def test_non_directional_gestures_keep_cursor_still_and_discrete_latch_once() -> None:
    clock = _FakeClock()
    backend = DryRunMouseBackend(1920, 1080)
    start_pos = backend.get_cursor_pos()
    cfg = CommandConfig(click_cooldown_s=1.0, zoom_cooldown_s=1.0, release_frames_required=2)
    mgr = GestureCommandManager(backend=backend, config=cfg, clock=clock)

    # CLICK & ZOOM_IN never move cursor and latch-once until released
    assert mgr.handle_prediction("CLICK", dt=0.02).action == "CLICK"
    assert mgr.handle_prediction("CLICK", dt=0.02).action == "CLICK_LATCHED"
    mgr.handle_prediction(None, dt=0.02)
    mgr.handle_prediction(None, dt=0.02)
    clock.advance(0.2)
    assert mgr.handle_prediction("CLICK", dt=0.02).action == "CLICK_COOLDOWN"

    mgr.handle_prediction(None, dt=0.02)
    mgr.handle_prediction(None, dt=0.02)
    assert mgr.handle_prediction("ZOOM_IN", dt=0.02).action == "ZOOM_IN"
    assert mgr.handle_prediction("ZOOM_IN", dt=0.02).action == "ZOOM_IN_LATCHED"

    assert backend.get_cursor_pos() == start_pos
    assert [e for e in backend.events if e[0] in ("move_to", "move_rel")] == []


# --------------------------------------------------------------------------- #
# 3) GestureSmoother release_frames hysteresis & virtual_mouse flicker / NO_HAND
# --------------------------------------------------------------------------- #
def test_gesture_smoother_release_frames_hysteresis() -> None:
    sm = predict.GestureSmoother(stable_frames=3, release_frames=2)
    assert sm.update("MOUSE_UP") is None
    assert sm.update("MOUSE_UP") is None
    assert sm.update("MOUSE_UP") == "MOUSE_UP"

    # Two missed frames tolerated (release_frames=2)
    assert sm.update(None) == "MOUSE_UP"
    assert sm.update(None) == "MOUSE_UP"
    # Third consecutive miss stops and resets
    assert sm.update(None) is None
    assert sm.run_label is None


def test_virtual_mouse_flicker_low_conf_no_hand_never_move_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Alternating MOUSE_LEFT/MOUSE_RIGHT, LOW_CONFIDENCE, NO_HAND -> 0 cursor moves
    sequence = [
        predict.PredictionResult("NO_HAND", None, None, 0.0, 2.0, None),
        predict.PredictionResult("LOW_CONFIDENCE", None, "MOUSE_UP", 0.69, 2.0, _lm21(0.1, 0.1)),
        predict.PredictionResult("OK", "MOUSE_LEFT", "MOUSE_LEFT", 0.90, 2.0, _lm21(0.2, 0.2)),
        predict.PredictionResult("OK", "MOUSE_RIGHT", "MOUSE_RIGHT", 0.90, 2.0, _lm21(0.8, 0.8)),
        predict.PredictionResult("OK", "MOUSE_LEFT", "MOUSE_LEFT", 0.90, 2.0, _lm21(0.3, 0.3)),
        predict.PredictionResult("OK", "MOUSE_RIGHT", "MOUSE_RIGHT", 0.90, 2.0, _lm21(0.9, 0.9)),
    ]

    class SeqCap:
        def __init__(self) -> None:
            self.i = 0

        def isOpened(self) -> bool:
            return True

        def read(self):
            if self.i >= len(sequence):
                return False, None
            self.i += 1
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    class SeqPred:
        def __init__(self, *a, **k) -> None:
            self.i = 0

        def predict_bgr(self, frame):
            r = sequence[self.i]
            self.i += 1
            return r

        def close(self) -> None:
            pass

    backends: list[DryRunMouseBackend] = []
    orig_dry = DryRunMouseBackend
    monkeypatch.setattr(cv2, "VideoCapture", lambda idx: SeqCap())
    monkeypatch.setattr(virtual_mouse, "GesturePredictor", SeqPred)
    monkeypatch.setattr(
        virtual_mouse,
        "DryRunMouseBackend",
        lambda *a, **k: (backends.append(orig_dry(*a, **k)) or backends[-1]),
    )

    summary = virtual_mouse.run_virtual_mouse(
        camera_index=0, threshold=0.70, smooth_frames=3, release_frames=2, live=False, show_window=False
    )
    assert summary["executed_actions"] == 0
    assert backends[0].get_cursor_pos() == (960, 540)
    assert backends[0].events == []


# --------------------------------------------------------------------------- #
# 4) Mirror consistency & invert_horizontal = True / False
# --------------------------------------------------------------------------- #
def test_cv2_flip_consistent_and_invert_horizontal_reverses_left_right() -> None:
    assert "cv2.flip(frame, 1)" in inspect.getsource(collect_dataset.run_collection_loop)
    assert "cv2.flip(frame, 1)" in inspect.getsource(virtual_mouse.run_virtual_mouse)

    b_norm = DryRunMouseBackend(1920, 1080)
    m_norm = GestureCommandManager(
        backend=b_norm, config=CommandConfig(cursor_speed_px_per_s=200.0, invert_horizontal=False)
    )
    m_norm.handle_prediction("MOUSE_LEFT", dt=0.05)  # -10 px
    assert b_norm.get_cursor_pos() == (950, 540)
    m_norm.handle_prediction("MOUSE_RIGHT", dt=0.05)  # +10 px
    assert b_norm.get_cursor_pos() == (960, 540)

    b_inv = DryRunMouseBackend(1920, 1080)
    m_inv = GestureCommandManager(
        backend=b_inv, config=CommandConfig(cursor_speed_px_per_s=200.0, invert_horizontal=True)
    )
    m_inv.handle_prediction("MOUSE_LEFT", dt=0.05)  # inverted -> +10 px
    assert b_inv.get_cursor_pos() == (970, 540)
    m_inv.handle_prediction("MOUSE_RIGHT", dt=0.05)  # inverted -> -10 px
    assert b_inv.get_cursor_pos() == (960, 540)


# --------------------------------------------------------------------------- #
# 5) PAUSED freezes all mouse calls; resume resets smoother cleanly
# --------------------------------------------------------------------------- #
def test_paused_freezes_all_mouse_actions_and_resume_resets_smoother(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = DryRunMouseBackend(1920, 1080)
    cfg = CommandConfig(cursor_speed_px_per_s=300.0)
    mgr = GestureCommandManager(backend=backend, config=cfg)
    smoother = predict.GestureSmoother(stable_frames=3, release_frames=2)

    # Warm up 2 frames of CLICK before pause
    assert smoother.update("CLICK") is None
    assert smoother.update("CLICK") is None

    paused, _ = virtual_mouse.toggle_pause_state(mgr, backend, live=False, smoother=smoother)
    assert paused is True and mgr.paused is True
    assert smoother.run_label is None and smoother.run_count == 0

    # While paused, zero mouse actions allowed for any gesture
    for g in ("MOUSE_UP", "MOUSE_DOWN", "MOUSE_LEFT", "MOUSE_RIGHT", "CLICK", "RIGHT_CLICK", "SCROLL_UP", "ZOOM_IN"):
        out = mgr.handle_prediction(g, dt=0.05)
        assert out.executed is False and out.action == "PAUSED"
    assert backend.events == []

    # Resume resets smoother so 1 frame of CLICK does NOT fire from pre-pause state
    still_paused, _ = virtual_mouse.toggle_pause_state(mgr, backend, live=False, smoother=smoother)
    assert still_paused is False
    assert smoother.update("CLICK") is None

    # Also verify PAUSED HUD does not draw yellow finger dot
    circles: list = []
    monkeypatch.setattr(cv2, "circle", lambda *a, **k: circles.append(a))
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    res = predict.PredictionResult("OK", "MOUSE_UP", "MOUSE_UP", 0.9, 1.0, _lm21())
    virtual_mouse.draw_virtual_mouse_hud(
        frame, res=res, stable_label=None, outcome=ActionOutcome("PAUSED", False, "paused"),
        config=cfg, fps=30.0, live_mode=False, paused=True, threshold=0.70, pause_reason="USER",
    )
    assert circles == []


# --------------------------------------------------------------------------- #
# 6) HUD diagnostic lines & virtual_mouse --debug-predict clean frame saving
# --------------------------------------------------------------------------- #
def test_hud_shows_stable_and_cursor_status_and_debug_predict_saves_clean_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rendered: list[str] = []
    monkeypatch.setattr(cv2, "putText", lambda img, text, *a, **k: rendered.append(text) or img)

    cfg = CommandConfig()
    frame = np.zeros((320, 640, 3), dtype=np.uint8)
    res = predict.PredictionResult(
        "OK", "MOUSE_UP", "MOUSE_UP", 0.91, 2.0, _lm21(),
        top_probabilities=[("MOUSE_UP", 0.91), ("SCROLL_UP", 0.06), ("ZOOM_IN", 0.03)],
    )
    virtual_mouse.draw_virtual_mouse_hud(
        frame, res=res, stable_label="MOUSE_UP",
        outcome=ActionOutcome("MOVE", True, "directional(0, -10)"),
        config=cfg, fps=30.0, live_mode=False, paused=False, threshold=0.70,
    )
    joined = "\n".join(rendered)
    assert "Stable: MOUSE_UP" in joined
    assert "Cursor: MOVING UP" in joined

    rendered.clear()
    virtual_mouse.draw_virtual_mouse_hud(
        frame, res=res, stable_label="CLICK",
        outcome=ActionOutcome("CLICK", True, "executed"),
        config=cfg, fps=30.0, live_mode=False, paused=False, threshold=0.70,
    )
    assert "Cursor: IDLE" in "\n".join(rendered)

    # --debug-predict saves raw clean frame (no HUD pixels) when conf>=0.8 & mismatch
    raw_bgr = np.full((120, 160, 3), 95, dtype=np.uint8)

    class OneCap:
        def __init__(self) -> None:
            self.done = False

        def isOpened(self) -> bool:
            return True

        def read(self):
            if self.done:
                return False, None
            self.done = True
            return True, raw_bgr.copy()

        def release(self) -> None:
            pass

    class StubPred:
        def __init__(self, *a, **k) -> None:
            pass

        def predict_bgr(self, f):
            return predict.PredictionResult(
                "OK", "MOUSE_LEFT", "MOUSE_LEFT", 0.89, 2.0, _lm21(),
                top_probabilities=[("MOUSE_LEFT", 0.89), ("ZOOM_IN", 0.08), ("MOUSE_RIGHT", 0.03)],
            )

        def close(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda idx: OneCap())
    monkeypatch.setattr(virtual_mouse, "GesturePredictor", StubPred)
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a, **k: ord("q"))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    dbg_dir = tmp_path / "debug"
    virtual_mouse.run_virtual_mouse(
        camera_index=0,
        threshold=0.70,
        smooth_frames=3,
        release_frames=2,
        live=False,
        show_window=True,
        ground_truth="ZOOM_IN",
        debug_predict=True,
        debug_dir=dbg_dir,
    )
    saved = list(dbg_dir.glob("*.jpg"))
    assert len(saved) == 1
    decoded = cv2.imdecode(np.fromfile(str(saved[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
    ok, enc = cv2.imencode(".jpg", cv2.flip(raw_bgr, 1))
    assert ok
    assert np.array_equal(decoded, cv2.imdecode(enc, cv2.IMREAD_COLOR))


# --------------------------------------------------------------------------- #
# 7) Parameter validation: NaN / Inf / <= 0 / negative / bool rejected
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), 0.0, -10.0, True])
def test_new_cursor_float_params_reject_invalid(bad) -> None:
    with pytest.raises(ValueError):
        CommandConfig(cursor_speed_px_per_s=bad)
    with pytest.raises(ValueError):
        CommandConfig(max_dt_s=bad)


@pytest.mark.parametrize("bad_dt", [float("nan"), float("inf"), float("-inf"), -0.01, True])
def test_handle_prediction_rejects_invalid_dt(bad_dt) -> None:
    mgr = GestureCommandManager(backend=DryRunMouseBackend())
    with pytest.raises(ValueError):
        mgr.handle_prediction("MOUSE_UP", dt=bad_dt)


@pytest.mark.parametrize("bad_rf", [-1, 1.5, True])
def test_release_frames_and_invert_horizontal_validation(bad_rf) -> None:
    with pytest.raises(ValueError):
        predict.validate_release_frames(bad_rf)
    with pytest.raises(ValueError):
        CommandConfig(invert_horizontal="yes")  # type: ignore[arg-type]

    proc = subprocess.run(
        [sys.executable, str(MODULE_DIR / "virtual_mouse.py"), "--speed", "-5"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
