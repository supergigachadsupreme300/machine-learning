"""Phase 4 & Phase 7 tests for RIGHT_CLICK classification, mapping, and Virtual Mouse."""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import joblib
import numpy as np
import pytest
import sklearn
from sklearn.metrics import confusion_matrix

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import collect_dataset
import evaluate
import predict
import split_dataset
import train
import virtual_mouse
from config import CLASSES, FEATURE_DIM
from gesture_manager import CommandConfig, DryRunMouseBackend, GestureCommandManager


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _make_synthetic_npz(
    path: Path,
    class_ids: list[int],
    per_class: int = 6,
    *,
    subj: str = "A",
    classes_list: list[str] = CLASSES,
) -> None:
    rng = np.random.RandomState(42)
    X_parts, y_parts = [], []
    for cid in class_ids:
        center = np.full((1, FEATURE_DIM), float(cid) * 4.0, dtype=np.float32)
        X_parts.append(center + rng.normal(0.0, 0.08, size=(per_class, FEATURE_DIM)).astype(np.float32))
        y_parts.extend([cid] * per_class)
    np.savez_compressed(
        path,
        X=np.vstack(X_parts),
        y=np.asarray(y_parts, dtype=np.int64),
        subjects=np.array([subj] * len(y_parts)),
        classes=np.asarray(classes_list),
    )


def _lm21(x: float = 0.5, y: float = 0.5):
    return [SimpleNamespace(x=x, y=y, z=0.0) for _ in range(21)]


# --------------------------------------------------------------------------- #
# Phase 4: RIGHT_CLICK class contract, prediction, confusion matrix & errors
# --------------------------------------------------------------------------- #
def test_right_click_in_classes_and_collect_keymap() -> None:
    assert "CLICK" in CLASSES
    assert "RIGHT_CLICK" in CLASSES
    assert CLASSES == sorted(CLASSES)
    assert len(CLASSES) == 12
    assert "RIGHT_CLICK" in collect_dataset.DATASET_LABELS
    assert "RIGHT_CLICK" in collect_dataset.KEY_MAP.values()
    assert split_dataset.EXPECTED_CLASSES == len(CLASSES)


def test_right_click_and_click_classification_and_predict_proba(tmp_path: Path) -> None:
    tr = tmp_path / "tr.npz"
    va = tmp_path / "va.npz"
    _make_synthetic_npz(tr, list(range(len(CLASSES))), per_class=6, subj="A")
    _make_synthetic_npz(va, list(range(len(CLASSES))), per_class=3, subj="B")

    out = tmp_path / "out"
    meta = train.train_and_tune(
        train_features_path=tr,
        val_features_path=va,
        model_out_path=out / "m.joblib",
        classes_out_path=out / "classes.json",
        metadata_out_path=out / "metadata.json",
        cv_results_out_path=out / "cv.csv",
        tuning_summary_out_path=out / "ts.json",
        param_grid={"svm__estimator__C": [1.0]},
        cv_folds=2,
        calibration_cv=2,
        verbose=0,
    )
    assert meta["num_classes"] == len(CLASSES)
    assert "RIGHT_CLICK" in meta["classes"]

    predictor = predict.GesturePredictor(
        model_path=out / "m.joblib",
        classes_path=out / "classes.json",
        metadata_path=out / "metadata.json",
        confidence_threshold=0.0,
        ood_min_kernel_similarity=0.0,
    )
    try:
        click_cid = CLASSES.index("CLICK")
        rc_cid = CLASSES.index("RIGHT_CLICK")

        feat_click = np.full((1, FEATURE_DIM), float(click_cid) * 4.0, dtype=np.float32)
        feat_rc = np.full((1, FEATURE_DIM), float(rc_cid) * 4.0, dtype=np.float32)

        lbl_c, conf_c, _, probs_c = predictor._predict_proba_from_features(feat_click)
        lbl_rc, conf_rc, _, probs_rc = predictor._predict_proba_from_features(feat_rc)

        assert lbl_c == "CLICK" and conf_c > 0.5
        assert lbl_rc == "RIGHT_CLICK" and conf_rc > 0.5
        assert len(probs_c) == len(CLASSES)
        assert len(probs_rc) == len(CLASSES)
        assert probs_rc["RIGHT_CLICK"] > probs_rc["CLICK"]
        assert probs_c["CLICK"] > probs_c["RIGHT_CLICK"]
    finally:
        predictor.close()


def test_confusion_matrix_detects_click_vs_right_click_misclassifications(tmp_path: Path) -> None:
    click_cid = CLASSES.index("CLICK")
    rc_cid = CLASSES.index("RIGHT_CLICK")

    y_true = np.array([click_cid, click_cid, rc_cid, rc_cid], dtype=np.int64)
    # 1 CLICK misclassified as RIGHT_CLICK, 1 RIGHT_CLICK misclassified as CLICK
    y_pred = np.array([click_cid, rc_cid, click_cid, rc_cid], dtype=np.int64)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    assert cm[click_cid, rc_cid] == 1  # CLICK -> RIGHT_CLICK error
    assert cm[rc_cid, click_cid] == 1  # RIGHT_CLICK -> CLICK error
    assert cm[click_cid, click_cid] == 1
    assert cm[rc_cid, rc_cid] == 1

    # Verify evaluate.evaluate_split records this exact confusion matrix in JSON
    tr = tmp_path / "tr.npz"
    va = tmp_path / "va.npz"
    _make_synthetic_npz(tr, list(range(len(CLASSES))), per_class=6, subj="A")
    _make_synthetic_npz(va, list(range(len(CLASSES))), per_class=3, subj="B")

    out = tmp_path / "out"
    train.train_and_tune(
        train_features_path=tr,
        val_features_path=va,
        model_out_path=out / "m.joblib",
        classes_out_path=out / "classes.json",
        metadata_out_path=out / "metadata.json",
        cv_results_out_path=out / "cv.csv",
        tuning_summary_out_path=out / "ts.json",
        param_grid={"svm__estimator__C": [1.0]},
        cv_folds=2,
        calibration_cv=2,
        verbose=0,
    )
    # Swap 1 CLICK sample feature with 1 RIGHT_CLICK sample feature in test npz to force bidirectional confusion
    te = tmp_path / "te.npz"
    X_te = np.vstack([
        np.full((2, FEATURE_DIM), float(click_cid) * 4.0, dtype=np.float32),
        np.full((2, FEATURE_DIM), float(rc_cid) * 4.0, dtype=np.float32),
    ])
    X_te[1] = np.full((FEATURE_DIM,), float(rc_cid) * 4.0, dtype=np.float32)
    X_te[2] = np.full((FEATURE_DIM,), float(click_cid) * 4.0, dtype=np.float32)
    y_te = np.array([click_cid, click_cid, rc_cid, rc_cid], dtype=np.int64)
    np.savez_compressed(te, X=X_te, y=y_te, subjects=np.array(["D"] * 4), classes=np.asarray(CLASSES))

    metrics = evaluate.evaluate_split(
        "test",
        model_path=out / "m.joblib",
        feat_path=te,
        classes_path=out / "classes.json",
        metadata_path=out / "metadata.json",
        reports_dir=out / "reports",
        latency_runs=5,
    )
    eval_cm = metrics["confusion_matrix"]
    assert eval_cm[click_cid][rc_cid] == 1
    assert eval_cm[rc_cid][click_cid] == 1


def test_missing_right_click_in_training_and_mismatched_old_model_rejected(tmp_path: Path) -> None:
    rc_cid = CLASSES.index("RIGHT_CLICK")
    without_rc = [cid for cid in range(len(CLASSES)) if cid != rc_cid]

    tr = tmp_path / "tr_no_rc.npz"
    va = tmp_path / "va.npz"
    _make_synthetic_npz(tr, without_rc, per_class=6, subj="A")
    _make_synthetic_npz(va, list(range(len(CLASSES))), per_class=3, subj="B")

    with pytest.raises(ValueError, match="RIGHT_CLICK"):
        train.train_and_tune(
            train_features_path=tr,
            val_features_path=va,
            model_out_path=tmp_path / "m.joblib",
            param_grid={"svm__estimator__C": [1.0]},
            cv_folds=2,
            calibration_cv=2,
            verbose=0,
        )

    # Simulate old 11-class classes.json (missing RIGHT_CLICK) -> GesturePredictor must reject!
    old_11_classes = [c for c in CLASSES if c != "RIGHT_CLICK"]
    pipe = train.build_svm_pipeline(C=1.0, calibration_cv=2)
    rng = np.random.RandomState(42)
    X11 = np.vstack([rng.normal(i * 3.0, 0.1, (4, FEATURE_DIM)) for i in range(11)]).astype(np.float32)
    y11 = np.repeat(np.arange(11), 4)
    pipe.fit(X11, y11)

    m_path = tmp_path / "old11.joblib"
    c_path = tmp_path / "old11_classes.json"
    meta_path = tmp_path / "old11_meta.json"
    joblib.dump(pipe, m_path)
    c_path.write_text(json.dumps(old_11_classes), encoding="utf-8")
    meta_path.write_text(
        json.dumps(
            {
                "classes": old_11_classes,
                "num_classes": 11,
                "feature_dim": FEATURE_DIM,
                "sklearn_version": sklearn.__version__,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match configured CLASSES"):
        predict.GesturePredictor(model_path=m_path, classes_path=c_path, metadata_path=meta_path)

    # Even if classes.json was overwritten with 12 classes, mismatched metadata must be rejected!
    c_path.write_text(json.dumps(CLASSES), encoding="utf-8")
    with pytest.raises(ValueError, match="Metadata classes mismatch"):
        predict.GesturePredictor(model_path=m_path, classes_path=c_path, metadata_path=meta_path)


# --------------------------------------------------------------------------- #
# Phase 7: Virtual Mouse DRY-RUN & mocked Win32 SendInput RIGHT_CLICK tests
# --------------------------------------------------------------------------- #
def test_virtual_mouse_right_click_distinct_from_left_click_debounce_latch_cooldown() -> None:
    clock = _FakeClock()
    backend = DryRunMouseBackend()
    cfg = CommandConfig(click_cooldown_s=1.0, release_frames_required=2)
    mgr = GestureCommandManager(backend=backend, config=cfg, clock=clock)

    # 1. RIGHT_CLICK executes right_click ONLY (never left_click)
    out1 = mgr.handle_prediction("RIGHT_CLICK")
    assert out1.executed is True
    assert out1.action == "RIGHT_CLICK"
    assert [e[0] for e in backend.events] == ["right_click"]

    # 2. Holding RIGHT_CLICK across many frames & past cooldown does NOT repeat
    clock.advance(2.0)
    for _ in range(5):
        hold_out = mgr.handle_prediction("RIGHT_CLICK")
        assert hold_out.executed is False
        assert hold_out.action == "RIGHT_CLICK_LATCHED"
    assert len([e for e in backend.events if e[0] == "right_click"]) == 1

    # 3. Single release frame is insufficient (release_frames_required=2)
    mgr.handle_prediction(None)
    still_latched = mgr.handle_prediction("RIGHT_CLICK")
    assert still_latched.executed is False
    assert still_latched.action == "RIGHT_CLICK_LATCHED"

    # 4. Two release frames unlatch; CLICK executes left_click independently
    mgr.handle_prediction(None)
    mgr.handle_prediction(None)
    out_left = mgr.handle_prediction("CLICK")
    assert out_left.executed is True and out_left.action == "CLICK"
    assert [e[0] for e in backend.events] == ["right_click", "left_click"]

    # 5. Re-triggering RIGHT_CLICK after unlatching, then testing cooldown
    mgr.handle_prediction(None)
    mgr.handle_prediction(None)
    out2 = mgr.handle_prediction("RIGHT_CLICK")
    assert out2.executed is True and out2.action == "RIGHT_CLICK"

    mgr.handle_prediction(None)
    mgr.handle_prediction(None)
    clock.advance(0.2)
    out_cd = mgr.handle_prediction("RIGHT_CLICK")
    assert out_cd.executed is False and out_cd.action == "RIGHT_CLICK_COOLDOWN"
    assert [e[0] for e in backend.events] == ["right_click", "left_click", "right_click"]


def test_virtual_mouse_no_hand_low_confidence_unstable_and_failsafe_never_click(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sequence = [
        predict.PredictionResult("NO_HAND", None, None, 0.0, 2.0, None),
        predict.PredictionResult("LOW_CONFIDENCE", None, "RIGHT_CLICK", 0.55, 2.0, _lm21()),
        predict.PredictionResult("OK", "RIGHT_CLICK", "RIGHT_CLICK", 0.92, 2.0, _lm21()),
        predict.PredictionResult("OK", "CLICK", "CLICK", 0.91, 2.0, _lm21()),  # unstable switch (<2 frames)
        predict.PredictionResult("OK", "RIGHT_CLICK", "RIGHT_CLICK", 0.94, 2.0, _lm21()),
        predict.PredictionResult("OK", "RIGHT_CLICK", "RIGHT_CLICK", 0.95, 2.0, _lm21()),  # now stable (2 frames)
        predict.PredictionResult("OK", "RIGHT_CLICK", "RIGHT_CLICK", 0.96, 2.0, _lm21()),  # held -> latched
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

    class SeqPredictor:
        def __init__(self, *args, **kwargs) -> None:
            self.k = 0

        def predict_bgr(self, frame):
            res = sequence[self.k]
            self.k += 1
            return res

        def close(self) -> None:
            pass

    created_backends: list[DryRunMouseBackend] = []
    orig_dry = DryRunMouseBackend

    def spy_dry(*args, **kwargs):
        b = orig_dry(*args, **kwargs)
        created_backends.append(b)
        return b

    monkeypatch.setattr(cv2, "VideoCapture", lambda idx: SeqCap())
    monkeypatch.setattr(virtual_mouse, "GesturePredictor", SeqPredictor)
    monkeypatch.setattr(virtual_mouse, "DryRunMouseBackend", spy_dry)

    summary = virtual_mouse.run_virtual_mouse(
        camera_index=0,
        threshold=0.70,
        smooth_frames=2,
        live=False,
        show_window=False,
    )
    assert summary["live"] is False
    assert summary["frames_processed"] == len(sequence)
    # Exactly 1 executed action: frame 6 (2nd consecutive RIGHT_CLICK after reset)
    assert summary["executed_actions"] == 1
    assert len(created_backends) == 1
    assert [e[0] for e in created_backends[0].events] == ["right_click"]

    # Fail-safe pause blocks RIGHT_CLICK too
    backend = DryRunMouseBackend()
    mgr = GestureCommandManager(backend=backend, config=CommandConfig())
    mgr.set_paused(True)
    paused_out = mgr.handle_prediction("RIGHT_CLICK")
    assert paused_out.executed is False and paused_out.action == "PAUSED"
    assert backend.events == []


def test_win32_backend_right_click_sends_rightdown_and_rightup_only_when_mocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent_flags: list[int] = []

    class FakeSendInput:
        argtypes = None
        restype = None

        def __call__(self, n, arr, size):
            for i in range(n):
                sent_flags.append(int(arr[i].union.mi.dwFlags))
            return n

    class FakeUser32:
        def __init__(self) -> None:
            self.SendInput = FakeSendInput()

        def SetProcessDpiAwarenessContext(self, ctx) -> int:
            return 1

        def GetSystemMetrics(self, idx: int) -> int:
            return 1920 if idx == 0 else 1080

    fake_windll = SimpleNamespace(
        user32=FakeUser32(),
        kernel32=SimpleNamespace(GetLastError=lambda: 0),
    )
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")

    backend = virtual_mouse.Win32MouseBackend()
    backend.right_click()
    assert sent_flags == [
        virtual_mouse.Win32MouseBackend.MOUSEEVENTF_RIGHTDOWN,
        virtual_mouse.Win32MouseBackend.MOUSEEVENTF_RIGHTUP,
    ]


def test_production_model_and_dry_run_end_to_end_on_real_test_images() -> None:
    """Verify promoted 12-class model classifies held-out Subject D RIGHT_CLICK & CLICK cleanly."""
    test_root = MODULE_DIR.parent / "data" / "split" / "test"
    rc_imgs = sorted((test_root / "RIGHT_CLICK").glob("*.jpg"))[:3]
    clk_imgs = sorted((test_root / "CLICK").glob("*.jpg"))[:3]
    assert len(rc_imgs) == 3 and len(clk_imgs) == 3

    predictor = predict.GesturePredictor(confidence_threshold=0.70)
    smoother = predict.GestureSmoother(stable_frames=3)
    backend = DryRunMouseBackend()
    mgr = GestureCommandManager(backend=backend, config=CommandConfig(release_frames_required=1))
    try:
        for p in rc_imgs:
            res = predictor.predict_bgr(predict.read_image_bgr(p))
            assert res.status == "OK" and res.label == "RIGHT_CLICK"
            stable = smoother.update(res.label)
            mgr.handle_prediction(stable)

        assert [e[0] for e in backend.events] == ["right_click"]

        # Release for 1 frame, then feed 3 CLICK frames
        mgr.handle_prediction(smoother.update(None))
        for p in clk_imgs:
            res = predictor.predict_bgr(predict.read_image_bgr(p))
            assert res.status == "OK" and res.label == "CLICK"
            stable = smoother.update(res.label)
            mgr.handle_prediction(stable)

        assert [e[0] for e in backend.events] == ["right_click", "left_click"]
    finally:
        predictor.close()
