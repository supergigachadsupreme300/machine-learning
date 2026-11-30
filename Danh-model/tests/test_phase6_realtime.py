"""Regression and integration tests for Phase 6 real-time recognition."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from mediapipe.tasks.python import vision

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from camera_test import process_frame
from dataset import read_image_bgr
from predict import GesturePredictor, GestureSmoother


def test_phase6_cli_rejects_negative_max_frames() -> None:
    proc = subprocess.run(
        [sys.executable, str(MODULE_DIR / "camera_test.py"), "--max-frames", "-5"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2


def test_phase6_process_frame_video_mode_stabilizes_real_test_sequence() -> None:
    """Simulate a real-time VIDEO stream using held-out Member D images."""
    test_root = MODULE_DIR.parent / "data" / "split" / "test"
    click_imgs = sorted((test_root / "CLICK").glob("*.jpg"))[:4]
    zoom_imgs = sorted((test_root / "ZOOM_OUT").glob("*.jpg"))[:4]
    assert len(click_imgs) == 4 and len(zoom_imgs) == 4

    predictor = GesturePredictor(
        confidence_threshold=0.65,
        running_mode=vision.RunningMode.VIDEO,
    )
    smoother = GestureSmoother(stable_frames=3)

    try:
        # 1. Blank frame -> NO_HAND, no stable gesture
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        annotated, res_blank, stable_blank = process_frame(blank, predictor, smoother, fps=30.0)
        assert annotated.shape == (480, 640, 3)
        assert res_blank.status == "NO_HAND"
        assert stable_blank is None

        # 2. 4 consecutive CLICK frames -> frames 1-2 stabilize, frames 3-4 emit "CLICK"
        click_stable = []
        for p in click_imgs:
            frame = read_image_bgr(p)
            _, res, st = process_frame(frame, predictor, smoother, fps=30.0)
            assert res.raw_label == "CLICK"
            click_stable.append(st)
        assert click_stable[0] is None and click_stable[1] is None
        assert click_stable[2] == "CLICK" and click_stable[3] == "CLICK"

        # 3. Switch to 4 consecutive ZOOM_OUT frames -> resets run, emits on frame 3-4
        zoom_stable = []
        for p in zoom_imgs:
            frame = read_image_bgr(p)
            _, res, st = process_frame(frame, predictor, smoother, fps=30.0)
            assert res.raw_label == "ZOOM_OUT"
            zoom_stable.append(st)
        assert zoom_stable[0] is None and zoom_stable[1] is None
        assert zoom_stable[2] == "ZOOM_OUT" and zoom_stable[3] == "ZOOM_OUT"
    finally:
        predictor.close()
