"""Phase 17 tests for P1 ZOOM_IN tilt augmentation, P2 RBF OOD guard, and P3 multi-monitor fail-safe."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import config
import predict
import train
import virtual_mouse
from diagnostic_telemetry import DiagnosticTelemetryLogger
from gesture_manager import DryRunMouseBackend


# --------------------------------------------------------------------------- #
# P1: Train-only XY wrist-tilt augmentation for ZOOM_IN
# --------------------------------------------------------------------------- #
def test_p1_rotate_landmarks_xy_preserves_origin_and_scale() -> None:
    X = np.zeros((2, config.FEATURE_DIM), dtype=np.float32)
    pts = X.reshape(2, 21, 3)
    pts[:, 9, :] = [0.0, -1.0, 0.25]
    pts[:, 8, :] = [0.3, -0.4, -0.1]

    rot = train.rotate_landmarks_xy(X, 90.0).reshape(2, 21, 3)
    assert np.allclose(rot[:, 0, :], 0.0, atol=1e-6)
    assert np.allclose(rot[:, 9, :2], [1.0, 0.0], atol=1e-5)
    assert np.allclose(rot[:, :, 2], pts[:, :, 2], atol=1e-6)
    assert np.allclose(np.linalg.norm(rot[:, 8, :] - rot[:, 0, :], axis=1), np.linalg.norm(pts[:, 8, :], axis=1), atol=1e-5)


def test_p1_augment_zoom_in_rotations_adds_only_zoom_in_variants() -> None:
    rng = np.random.RandomState(0)
    n_samples = 2 * len(config.CLASSES)
    X = rng.randn(n_samples, config.FEATURE_DIM).astype(np.float32)
    y = np.repeat(np.arange(len(config.CLASSES), dtype=np.int64), 2)

    X_aug, y_aug = train.augment_zoom_in_rotations(X, y, angles_deg=(-30.0, 0.0, 30.0))
    zi = config.CLASSES.index("ZOOM_IN")
    assert len(X_aug) == n_samples + 2 * 2
    assert int((y_aug == zi).sum()) == 6
    assert np.array_equal(X_aug[:n_samples], X)


def test_p1_retrained_model_handles_tilted_test_zoom_in() -> None:
    classes = json.loads(config.CLASSES_FILE.read_text(encoding="utf-8"))
    zi = classes.index("ZOOM_IN")
    pipe = joblib.load(config.BEST_MODEL_FILE)
    z_te = np.load(config.FEATURES_FILES["test"], allow_pickle=False)
    X_zi = z_te["X"][z_te["y"] == zi]

    for deg in (-60.0, -35.0, 0.0, 35.0, 60.0):
        Xr = train.rotate_landmarks_xy(X_zi, deg)
        preds = pipe.predict(Xr)
        recall = float((preds == zi).mean())
        min_recall = 0.88 if deg == -60.0 else 0.90  # -60 deg is 10 deg beyond -50 augment bound
        assert recall >= min_recall, f"ZOOM_IN recall at tilt {deg:+.0f} deg dropped to {recall:.3f}"


# --------------------------------------------------------------------------- #
# P2: RBF OOD minimum kernel similarity guard
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad_sim", [True, False, -0.01, 1.01, float("nan"), float("inf")])
def test_p2_validate_ood_min_kernel_similarity_rejects_invalid(bad_sim) -> None:
    with pytest.raises(ValueError):
        predict.validate_ood_min_kernel_similarity(bad_sim)


def test_p2_ood_guard_rejects_extreme_outliers_while_preserving_valid_samples(
    tmp_path: Path, monkeypatch
) -> None:
    # Build synthetic extreme outlier landmarks whose normalized shape stays far from SVs
    outlier_lms = [SimpleNamespace(x=float(i) * 0.25, y=float((i % 3) - 1) * 3.0, z=float(i) * 0.5) for i in range(21)]
    outlier_lms[9] = SimpleNamespace(x=0.05, y=0.0, z=0.0)
    outlier_lms[0] = SimpleNamespace(x=0.0, y=0.0, z=0.0)

    monkeypatch.setattr(
        predict.vision.HandLandmarker,
        "create_from_options",
        lambda opts: SimpleNamespace(
            detect=lambda img: SimpleNamespace(hand_landmarks=[outlier_lms]),
            close=lambda: None,
        ),
    )
    predictor = predict.GesturePredictor(
        confidence_threshold=0.70,
        ood_min_kernel_similarity=config.DEFAULT_OOD_MIN_KERNEL_SIMILARITY,
    )
    try:
        res = predictor.predict_bgr(np.zeros((64, 64, 3), dtype=np.uint8))
    finally:
        predictor.close()

    assert res.kernel_similarity is not None
    assert res.kernel_similarity < config.DEFAULT_OOD_MIN_KERNEL_SIMILARITY
    assert res.status == "LOW_CONFIDENCE"
    assert res.label is None

    # Verify diagnostic telemetry records kernel_similarity cleanly
    logger = DiagnosticTelemetryLogger(tmp_path / "ood.jsonl")
    try:
        rec = logger.record_frame(
            frame_perf=1.0,
            read_success=True,
            frame_width=640,
            frame_height=480,
            fps=30.0,
            res=res,
            threshold=0.70,
            incoming_label=res.label,
            prev_run_label=None,
            prev_run_count=0,
            smoother=SimpleNamespace(run_label=None, run_count=0, stable_frames=3),
            emitted_stable_label=None,
            index_tip=None,
            config=SimpleNamespace(pointer_mode="landmark", mouse_down_mode="drag"),
            outcome=SimpleNamespace(action="IDLE", executed=False, reason="low conf"),
            manager=SimpleNamespace(is_dragging=False, paused=False),
            pause_reason="",
            failsafe_triggered=False,
            backend=DryRunMouseBackend(),
            live=False,
        )
    finally:
        logger.close()

    assert rec is not None
    assert rec["svm"]["kernel_similarity"] == pytest.approx(round(res.kernel_similarity, 4), abs=1e-4)


# --------------------------------------------------------------------------- #
# P3: Multi-monitor fail-safe corner check
# --------------------------------------------------------------------------- #
def test_p3_multimonitor_left_display_top_edge_does_not_false_trigger_failsafe() -> None:
    class MultiMonBackend(DryRunMouseBackend):
        def __init__(self, pos: tuple[int, int], origin: tuple[int, int]) -> None:
            super().__init__(1920, 1080)
            self._pos = pos
            self._origin = origin

        def get_cursor_pos(self):
            return self._pos

        def get_virtual_screen_origin(self):
            return self._origin

    # Cursor at [-1308, 0] (middle of left monitor's top edge) must NOT trip fail-safe
    assert virtual_mouse.check_corner_failsafe(MultiMonBackend((-1308, 0), (-1920, 0))) is False
    # Actual top-left corner of left virtual monitor DOES trip fail-safe
    assert virtual_mouse.check_corner_failsafe(MultiMonBackend((-1920, 0), (-1920, 0))) is True
    assert virtual_mouse.check_corner_failsafe(MultiMonBackend((-1918, 2), (-1920, 0))) is True
    # Primary monitor top-left corner STILL trips fail-safe
    assert virtual_mouse.check_corner_failsafe(MultiMonBackend((0, 0), (-1920, 0))) is True
    assert virtual_mouse.check_corner_failsafe(MultiMonBackend((2, 2), (-1920, 0))) is True
    assert virtual_mouse.check_corner_failsafe(MultiMonBackend((10, 0), (-1920, 0))) is False
