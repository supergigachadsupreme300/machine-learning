"""Phase 21 independent acceptance verification tests for RIGHT_CLICK (read-only/DRY-RUN)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import joblib
import numpy as np
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import predict
import virtual_mouse
from config import CLASSES, DEFAULT_CONFIDENCE_THRESHOLD, FEATURE_DIM
from gesture_manager import CommandConfig, DryRunMouseBackend, GestureCommandManager

MODELS_DIR = MODULE_DIR / "models"


def test_phase21_artifact_identity_12_classes_and_old_11class_rejection() -> None:
    classes_json = json.loads((MODELS_DIR / "classes.json").read_text(encoding="utf-8"))
    meta = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    pipe = joblib.load(MODELS_DIR / "best_svm_pipeline.joblib")

    assert classes_json == CLASSES
    assert len(classes_json) == 12
    assert "RIGHT_CLICK" in classes_json
    assert "CLICK" in classes_json
    assert meta["classes"] == classes_json
    assert meta["num_classes"] == 12
    assert meta["subset_mode"] is False
    assert pipe.classes_.tolist() == list(range(12))

    # Reject old 11-class backup if mistakenly paired with current config
    backup_11 = MODELS_DIR / "backup_11class"
    if backup_11.is_dir():
        with pytest.raises(ValueError, match="does not match configured CLASSES"):
            predict.GesturePredictor(
                model_path=backup_11 / "best_svm_pipeline.joblib",
                classes_path=backup_11 / "classes.json",
                metadata_path=backup_11 / "metadata.json",
            )


def test_phase21_offline_test_right_click_vs_click_separation_and_proba_invariants() -> None:
    classes_json = json.loads((MODELS_DIR / "classes.json").read_text(encoding="utf-8"))
    pipe = joblib.load(MODELS_DIR / "best_svm_pipeline.joblib")
    d_te = np.load(MODELS_DIR / "features_test.npz", allow_pickle=False)
    X_te, y_te, subj_te = d_te["X"], d_te["y"], d_te["subjects"]

    assert set(subj_te.tolist()) == {"D"}
    probs = pipe.predict_proba(X_te)
    assert probs.shape == (len(X_te), 12)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    y_pred = pipe.predict(X_te)
    assert np.array_equal(y_pred, probs.argmax(axis=1))
    assert accuracy_score(y_te, y_pred) >= 0.95
    assert f1_score(y_te, y_pred, average="macro", zero_division=0) >= 0.95

    cm = confusion_matrix(y_te, y_pred, labels=list(range(12)))
    rc_idx = classes_json.index("RIGHT_CLICK")
    clk_idx = classes_json.index("CLICK")

    # Zero bidirectional confusion between CLICK and RIGHT_CLICK
    assert cm[rc_idx, clk_idx] == 0
    assert cm[clk_idx, rc_idx] == 0
    # RIGHT_CLICK achieves 100% precision & recall on Subject D test split
    assert cm[rc_idx, rc_idx] == int((y_te == rc_idx).sum()) == 165
    assert int(cm[:, rc_idx].sum()) == 165

    rc_probs = probs[y_te == rc_idx, rc_idx]
    assert float(rc_probs.min()) >= DEFAULT_CONFIDENCE_THRESHOLD


def test_phase21_virtual_mouse_dry_run_mapping_click_vs_right_click_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lm = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
    sequence = [
        predict.PredictionResult("NO_HAND", None, None, 0.0, 2.0, None),
        predict.PredictionResult("LOW_CONFIDENCE", None, "RIGHT_CLICK", 0.50, 2.0, lm),
        predict.PredictionResult("OK", "RIGHT_CLICK", "RIGHT_CLICK", 0.97, 2.0, lm),
        predict.PredictionResult("OK", "CLICK", "CLICK", 0.94, 2.0, lm),  # <2 frames -> reset
        predict.PredictionResult("OK", "RIGHT_CLICK", "RIGHT_CLICK", 0.97, 2.0, lm),
        predict.PredictionResult("OK", "RIGHT_CLICK", "RIGHT_CLICK", 0.97, 2.0, lm),  # stable -> right_click
        predict.PredictionResult("OK", "RIGHT_CLICK", "RIGHT_CLICK", 0.97, 2.0, lm),  # held -> latched
        predict.PredictionResult("NO_HAND", None, None, 0.0, 2.0, None),
        predict.PredictionResult("NO_HAND", None, None, 0.0, 2.0, None),
        predict.PredictionResult("OK", "CLICK", "CLICK", 0.94, 2.0, lm),
        predict.PredictionResult("OK", "CLICK", "CLICK", 0.94, 2.0, lm),  # stable -> left_click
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
        camera_index=0, threshold=0.70, smooth_frames=2, live=False, show_window=False
    )
    assert summary["live"] is False
    assert summary["executed_actions"] == 2
    assert [e[0] for e in backends[0].events] == ["right_click", "left_click"]

    # Fail-safe blocks both CLICK and RIGHT_CLICK
    dry = DryRunMouseBackend()
    mgr = GestureCommandManager(backend=dry, config=CommandConfig())
    mgr.set_paused(True)
    assert mgr.handle_prediction("RIGHT_CLICK").action == "PAUSED"
    assert mgr.handle_prediction("CLICK").action == "PAUSED"
    assert dry.events == []
