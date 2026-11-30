"""Phase 9 regression tests for QA-A02 (CursorSmoother safety) and QA-A01 (CLI error handling)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MODULE_DIR.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from gesture_manager import (
    CommandConfig,
    CursorSmoother,
    DryRunMouseBackend,
    GestureCommandManager,
)


# --------------------------------------------------------------------------- #
# QA-A02: CursorSmoother safety & coordinate validation (mocks/dry-run only)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("nx", "ny"),
    [
        (float("nan"), 0.5),
        (0.5, float("nan")),
        (float("nan"), float("nan")),
        (float("inf"), 0.5),
        (0.5, float("inf")),
        (float("-inf"), 0.5),
        (0.5, float("-inf")),
        (np.nan, np.float32(0.5)),
        (np.inf, -np.inf),
        (True, 0.5),
        (0.5, False),
        ("0.5", 0.5),
        (None, 0.5),
    ],
)
def test_qa_a02_map_rejects_non_finite_and_non_numeric_coords(nx, ny) -> None:
    cs = CursorSmoother(1000, 500, roi_margin_x=0.15, roi_margin_y=0.15)
    assert cs.map_normalized_to_screen(nx, ny) is None
    assert cs.update(nx, ny) is None


def test_qa_a02_update_preserves_previous_safe_cursor_state() -> None:
    cs = CursorSmoother(1001, 501, roi_margin_x=0.1, roi_margin_y=0.1, ema_alpha=0.5, deadzone_px=3.0)
    first = cs.update(0.5, 0.5)
    assert first == (500, 250)

    # Non-finite and non-numeric inputs must return None and leave EMA state intact.
    assert cs.update(float("nan"), 0.5) is None
    assert cs.update(float("inf"), float("-inf")) is None
    assert cs.update("bad", 0.5) is None

    # Subsequent small shift relative to (500, 250) stays inside deadzone, proving
    # smoothed history was not corrupted to ROI corner (1000, 250) or NaN.
    assert cs.update(0.501, 0.5) is None


def test_qa_a02_valid_boundaries_and_out_of_roi_finite_clamping() -> None:
    cs = CursorSmoother(1001, 501, roi_margin_x=0.1, roi_margin_y=0.1)
    # Exact ROI boundaries [0.1, 0.9]
    assert cs.map_normalized_to_screen(0.1, 0.1) == (0.0, 0.0)
    assert cs.map_normalized_to_screen(0.9, 0.9) == pytest.approx((1000.0, 500.0))
    # Valid [0.0, 1.0] endpoints
    assert cs.map_normalized_to_screen(0.0, 0.0) == (0.0, 0.0)
    assert cs.map_normalized_to_screen(1.0, 1.0) == (1000.0, 500.0)
    # Finite out-of-[0, 1] values clamp safely to ROI bounds (never negative or > screen)
    assert cs.map_normalized_to_screen(-0.5, -0.2) == (0.0, 0.0)
    assert cs.map_normalized_to_screen(1.5, 2.0) == (1000.0, 500.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"screen_width": 0, "screen_height": 500},
        {"screen_width": 1000, "screen_height": -1},
        {"screen_width": True, "screen_height": 500},
        {"screen_width": 1000, "screen_height": 500, "roi_margin_x": -0.01},
        {"screen_width": 1000, "screen_height": 500, "roi_margin_x": 0.5},
        {"screen_width": 1000, "screen_height": 500, "roi_margin_y": float("nan")},
        {"screen_width": 1000, "screen_height": 500, "ema_alpha": 0.0},
        {"screen_width": 1000, "screen_height": 500, "ema_alpha": float("inf")},
        {"screen_width": 1000, "screen_height": 500, "deadzone_px": -1.0},
    ],
)
def test_qa_a02_invalid_dimensions_or_params_raise_value_error(kwargs) -> None:
    with pytest.raises(ValueError):
        CursorSmoother(**kwargs)


def test_qa_a02_invalid_coords_produce_zero_mouse_actions() -> None:
    backend = DryRunMouseBackend(1920, 1080)
    cfg = CommandConfig(pointer_mode="landmark", mouse_down_mode="drag", move_cooldown_s=0.0)
    mgr = GestureCommandManager(backend=backend, config=cfg)

    # First valid move sets a safe position
    ok = mgr.handle_prediction("MOUSE_UP", index_tip=(0.5, 0.5))
    assert ok.executed is True
    assert backend.events == [("move_to", (960, 540))]

    # NaN / +Inf / -Inf / non-numeric never invoke backend.move_to
    for bad_tip in [
        (float("nan"), 0.5),
        (0.5, float("inf")),
        (float("-inf"), 0.5),
        ("nan", 0.5),
        (True, 0.5),
    ]:
        out = mgr.handle_prediction("MOUSE_UP", index_tip=bad_tip)
        assert out.executed is False
        assert out.action == "MOVE_INVALID"

    # Drag hold also rejects invalid coordinates cleanly without moving cursor
    start = mgr.handle_prediction("MOUSE_DOWN", index_tip=(0.5, 0.5))
    assert start.action == "DRAG_START"
    drag_bad = mgr.handle_prediction("MOUSE_DOWN", index_tip=(float("nan"), 0.5))
    assert drag_bad.executed is False
    assert drag_bad.action == "DRAG_INVALID"

    # Only the initial valid move_to + drag mouse_down exist; zero invalid moves!
    assert [ev[0] for ev in backend.events] == ["move_to", "mouse_down"]
    assert backend.get_cursor_pos() == (960, 540)


# --------------------------------------------------------------------------- #
# QA-A01: CLI operational error handling without raw Python tracebacks
# --------------------------------------------------------------------------- #
def _run_cli(script: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(MODULE_DIR / script), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )


def test_qa_a01_predict_cli_missing_file_clean_exit_2(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist_ảnh.jpg"
    proc = _run_cli("predict.py", [str(missing)])
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert "error:" in proc.stderr.lower()
    assert "not found" in proc.stderr.lower()


def test_qa_a01_predict_cli_directory_path_clean_exit_2(tmp_path: Path) -> None:
    proc = _run_cli("predict.py", [str(tmp_path)])
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert "error:" in proc.stderr.lower()


def test_qa_a01_predict_cli_corrupt_image_clean_exit_2(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-a-valid-jpeg-stream")
    proc = _run_cli("predict.py", [str(corrupt)])
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert "error:" in proc.stderr.lower()


def test_qa_a01_camera_cli_unavailable_index_clean_exit_2() -> None:
    proc = _run_cli("camera_test.py", ["--camera", "99", "--no-window", "--max-frames", "1"])
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert "error:" in proc.stderr.lower()
    assert "cannot open webcam" in proc.stderr.lower()
