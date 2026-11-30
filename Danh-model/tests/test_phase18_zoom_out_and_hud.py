"""Phase 18 tests for R1 (ZOOM_OUT tilt augmentation), R3 (FPS EMA), and R4 (HUD feedback)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import joblib
import numpy as np

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import config
import predict
import train
import virtual_mouse
from gesture_manager import ActionOutcome, CommandConfig


# --------------------------------------------------------------------------- #
# R1: ZOOM_OUT tilt augmentation (train-only) & retrained model resilience
# --------------------------------------------------------------------------- #
def test_r1_augment_class_rotations_handles_zoom_in_and_zoom_out() -> None:
    rng = np.random.RandomState(1)
    n_samples = 2 * len(config.CLASSES)
    X = rng.randn(n_samples, config.FEATURE_DIM).astype(np.float32)
    y = np.repeat(np.arange(len(config.CLASSES), dtype=np.int64), 2)

    X_aug, y_aug = train.augment_class_rotations(
        X, y, {"ZOOM_IN": (-20.0, 20.0), "ZOOM_OUT": (-15.0, 0.0, 15.0)}
    )
    zi = config.CLASSES.index("ZOOM_IN")
    zo = config.CLASSES.index("ZOOM_OUT")
    assert len(X_aug) == n_samples + 4 + 4
    assert int((y_aug == zi).sum()) == 6
    assert int((y_aug == zo).sum()) == 6


def test_r1_retrained_model_handles_tilted_test_zoom_out() -> None:
    classes = json.loads(config.CLASSES_FILE.read_text(encoding="utf-8"))
    zo = classes.index("ZOOM_OUT")
    pipe = joblib.load(config.BEST_MODEL_FILE)
    z_te = np.load(config.FEATURES_FILES["test"], allow_pickle=False)
    X_zo = z_te["X"][z_te["y"] == zo]

    for deg in (-60.0, -45.0, -35.0, 0.0, 35.0, 45.0, 60.0):
        Xr = train.rotate_landmarks_xy(X_zo, deg)
        preds = pipe.predict(Xr)
        recall = float((preds == zo).mean())
        assert recall >= 0.90, f"ZOOM_OUT recall at tilt {deg:+.0f} deg dropped to {recall:.3f}"


# --------------------------------------------------------------------------- #
# R3: EMA FPS smoothing prevents USB VSYNC reciprocal jitter on HUD
# --------------------------------------------------------------------------- #
def test_r3_update_fps_ema_dampens_hardware_jitter() -> None:
    fps_ema = None
    readings = [47.4, 24.7, 48.9, 19.5, 55.8, 22.0]
    smoothed = []
    for inst in readings:
        fps_ema = virtual_mouse.update_fps_ema(fps_ema, inst, alpha=0.2)
        smoothed.append(fps_ema)

    assert smoothed[0] == readings[0]
    # Smoothed range stays tightly bounded around ~30-45 FPS instead of swinging 19..56
    assert max(smoothed[1:]) - min(smoothed[1:]) < 15.0
    assert 25.0 <= smoothed[-1] <= 45.0


# --------------------------------------------------------------------------- #
# R4: Clearer HUD feedback for SCROLL_COOLDOWN / *_LATCHED / MOVE_DEADZONE
# --------------------------------------------------------------------------- #
def test_r4_hud_formats_cooldown_latch_and_deadzone_hints(monkeypatch) -> None:
    cfg = CommandConfig()
    txt_scroll, color_scroll = virtual_mouse.format_hud_action_line(
        "SCROLL_RIGHT", ActionOutcome("SCROLL_COOLDOWN", False, "scroll cooldown active"), cfg
    )
    assert "SCROLL_COOLDOWN" in txt_scroll
    assert "SCROLL_RIGHT" in txt_scroll
    assert "0.15s" in txt_scroll
    assert color_scroll == (0, 215, 255)

    txt_latch, _ = virtual_mouse.format_hud_action_line(
        "ZOOM_OUT", ActionOutcome("ZOOM_OUT_LATCHED", False, "anti-repeat latch"), cfg
    )
    assert "ZOOM_OUT_LATCHED" in txt_latch
    assert "re-arm" in txt_latch

    txt_dz, _ = virtual_mouse.format_hud_action_line(
        "MOUSE_LEFT", ActionOutcome("MOVE_DEADZONE", False, "within deadzone"), cfg
    )
    assert "MOVE_DEADZONE" in txt_dz
    assert "3.0px" in txt_dz

    rendered: list[str] = []
    monkeypatch.setattr(cv2, "putText", lambda img, text, *a, **k: rendered.append(text) or img)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res = predict.PredictionResult("OK", "SCROLL_RIGHT", "SCROLL_RIGHT", 0.87, 15.0, None)
    virtual_mouse.draw_virtual_mouse_hud(
        frame,
        res=res,
        stable_label="SCROLL_RIGHT",
        outcome=ActionOutcome("SCROLL_COOLDOWN", False, "scroll cooldown active"),
        config=cfg,
        fps=32.5,
        live_mode=True,
        paused=False,
        threshold=0.70,
    )
    joined = "\n".join(rendered)
    assert "SCROLL_RIGHT firing every 0.15s" in joined
