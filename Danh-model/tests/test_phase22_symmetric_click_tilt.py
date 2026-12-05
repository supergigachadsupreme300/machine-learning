"""Phase 22 regression tests for symmetric CLICK wrist-tilt augmentation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import CLASSES, CLICK_TILT_AUGMENT_ANGLES, ZOOM_IN_TILT_AUGMENT_ANGLES, ZOOM_OUT_TILT_AUGMENT_ANGLES
from train import rotate_landmarks_xy

MODELS_DIR = MODULE_DIR / "models"


def test_phase22_metadata_records_symmetric_click_tilt_augmentation() -> None:
    meta = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    classes_json = json.loads((MODELS_DIR / "classes.json").read_text(encoding="utf-8"))

    assert classes_json == CLASSES
    assert len(CLASSES) == 12
    assert meta["augmentation_applied"] is True
    assert meta["augmentation_skip_reasons"] == {}

    tilt_map = meta["class_tilt_augment_angles"]
    assert tilt_map["CLICK"] == list(CLICK_TILT_AUGMENT_ANGLES)
    assert tilt_map["ZOOM_IN"] == list(ZOOM_IN_TILT_AUGMENT_ANGLES)
    assert tilt_map["ZOOM_OUT"] == list(ZOOM_OUT_TILT_AUGMENT_ANGLES)
    assert meta["train_samples"] > meta["base_train_samples"]


def test_phase22_click_zoom_out_separation_and_old_classes_preserved() -> None:
    pipe = joblib.load(MODELS_DIR / "best_svm_pipeline.joblib")
    d_te = np.load(MODELS_DIR / "features_test.npz", allow_pickle=False)
    X_te, y_te = d_te["X"], d_te["y"]

    y_pred = pipe.predict(X_te)
    cm = confusion_matrix(y_te, y_pred, labels=list(range(len(CLASSES))))

    clk_idx = CLASSES.index("CLICK")
    zo_idx = CLASSES.index("ZOOM_OUT")
    rc_idx = CLASSES.index("RIGHT_CLICK")

    assert accuracy_score(y_te, y_pred) >= 0.96
    assert f1_score(y_te, y_pred, average="macro", zero_division=0) >= 0.96
    assert int(cm[clk_idx, zo_idx]) <= 15
    assert recall_score(y_te == clk_idx, y_pred == clk_idx) >= 0.92
    assert f1_score(y_te == zo_idx, y_pred == zo_idx) >= 0.95
    assert cm[rc_idx, rc_idx] == int((y_te == rc_idx).sum()) == 165
    assert cm[clk_idx, rc_idx] == 0 and cm[rc_idx, clk_idx] == 0


def test_phase22_click_tilt_robustness_under_xy_rotations() -> None:
    pipe = joblib.load(MODELS_DIR / "best_svm_pipeline.joblib")
    d_te = np.load(MODELS_DIR / "features_test.npz", allow_pickle=False)
    X_te, y_te = d_te["X"], d_te["y"]

    clk_idx = CLASSES.index("CLICK")
    X_clk = X_te[y_te == clk_idx]

    for deg in (-30.0, 30.0, -45.0, 45.0):
        X_rot = rotate_landmarks_xy(X_clk, deg)
        preds = pipe.predict(X_rot)
        acc = float(np.mean(preds == clk_idx))
        assert acc >= 0.82, f"CLICK tilt accuracy at {deg} deg dropped to {acc:.4f}"
