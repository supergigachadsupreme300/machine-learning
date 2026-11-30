"""Phase 15 tests for opt-in JSONL diagnostic telemetry & pipeline edge behavior."""

from __future__ import annotations

import json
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
from diagnostic_telemetry import DiagnosticTelemetryLogger


def _lm21(x: float = 0.5, y: float = 0.5):
    return [SimpleNamespace(x=x, y=y, z=0.0) for _ in range(21)]


def test_phase15_default_mode_creates_no_telemetry_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    class FakeCap:
        def __init__(self) -> None:
            self.n = 0

        def isOpened(self) -> bool:
            return True

        def read(self):
            self.n += 1
            if self.n > 2:
                return False, None
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    class StubPredictor:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def predict_bgr(self, frame):
            return predict.PredictionResult(
                status="OK",
                label="CLICK",
                raw_label="CLICK",
                confidence=0.9,
                latency_ms=2.0,
                landmarks=_lm21(),
            )

        def close(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda idx: FakeCap())
    monkeypatch.setattr(virtual_mouse, "GesturePredictor", StubPredictor)

    summary = virtual_mouse.run_virtual_mouse(
        camera_index=0, threshold=0.70, smooth_frames=2, live=False, show_window=False
    )
    assert summary["frames_processed"] == 2
    assert summary["executed_actions"] == 1
    assert list(tmp_path.iterdir()) == []


def test_phase15_diagnostic_telemetry_preserves_predictions_and_captures_failures(
    tmp_path: Path, monkeypatch
) -> None:
    sequence = [
        predict.PredictionResult("OK", "CLICK", "CLICK", 0.91, 4.0, _lm21()),
        predict.PredictionResult("NO_HAND", None, None, 0.0, 3.0, None),
        predict.PredictionResult("LOW_CONFIDENCE", None, "MOUSE_DOWN", 0.65, 4.2, _lm21()),
        predict.PredictionResult("OK", "CLICK", "CLICK", 0.92, 4.1, _lm21()),
        predict.PredictionResult("OK", "CLICK", "CLICK", 0.93, 4.3, _lm21()),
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

    class FailingLiveBackend:
        dpi_mode = "per_monitor_v2"
        send_failure_count = 1
        last_send_error = 5

        def get_screen_size(self):
            return (1920, 1080)

        def get_cursor_pos(self):
            return (960, 540)

        def move_to(self, x: int, y: int) -> None:
            pass

        def move_rel(self, dx: int, dy: int) -> None:
            pass

        def left_click(self) -> None:
            pass

        def mouse_down(self) -> None:
            pass

        def mouse_up(self) -> None:
            pass

        def scroll_vertical(self, ticks: int) -> None:
            pass

        def scroll_horizontal(self, ticks: int) -> None:
            pass

        def zoom_in(self) -> None:
            pass

        def zoom_out(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda idx: SeqCap())
    monkeypatch.setattr(virtual_mouse, "GesturePredictor", SeqPredictor)
    monkeypatch.setattr(virtual_mouse, "Win32MouseBackend", FailingLiveBackend)

    log_path = tmp_path / "diag.jsonl"
    summary = virtual_mouse.run_virtual_mouse(
        camera_index=0,
        threshold=0.70,
        smooth_frames=2,
        live=True,
        show_window=False,
        diagnostic_log=log_path,
    )
    # Behavioral parity: only frames 4 & 5 form 2 consecutive CLICKs (after frame 2 NO_HAND reset)
    assert summary["frames_processed"] == 5
    assert summary["executed_actions"] == 1

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    # 5 read=True frames + 1 final read=False EOF record
    assert len(rows) == 6
    assert rows[1]["mediapipe"]["hand_detected"] is False
    assert rows[1]["smoother"]["reset_reason"] == "NO_HAND"
    assert rows[2]["threshold_filter"]["accepted"] is False
    assert rows[2]["svm"]["raw_label"] == "MOUSE_DOWN"
    assert rows[4]["smoother"]["emitted_stable_label"] == "CLICK"
    assert rows[4]["smoother"]["frames_until_stable"] == 2
    assert rows[4]["command_manager"]["action_executed"] is True
    assert rows[4]["backend"]["send_failure_count"] == 1
    assert rows[4]["backend"]["last_send_error"] == 5
    assert rows[5]["camera"]["read_success"] is False
    assert rows[5]["camera"]["dropped_frame_count"] == 1


def test_phase15_telemetry_write_failure_does_not_crash_loop(tmp_path: Path, monkeypatch) -> None:
    logger = DiagnosticTelemetryLogger(tmp_path / "ro.jsonl")
    monkeypatch.setattr(logger._fh, "write", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))

    res = predict.PredictionResult("NO_HAND", None, None, 0.0, 1.0, None)
    out = logger.record_frame(
        frame_perf=1.0,
        read_success=True,
        frame_width=640,
        frame_height=480,
        fps=30.0,
        res=res,
        threshold=0.70,
        incoming_label=None,
        prev_run_label=None,
        prev_run_count=0,
        smoother=SimpleNamespace(run_label=None, run_count=0, stable_frames=3),
        emitted_stable_label=None,
        index_tip=None,
        config=SimpleNamespace(pointer_mode="landmark", mouse_down_mode="drag"),
        outcome=SimpleNamespace(action="IDLE", executed=False, reason="no hand"),
        manager=SimpleNamespace(is_dragging=False, paused=False),
        pause_reason="",
        failsafe_triggered=False,
        backend=SimpleNamespace(get_cursor_pos=lambda: (0, 0)),
        live=False,
    )
    assert out is None
    assert logger._closed is True


def test_phase15_addendum_top3_and_tracked_probabilities_logged(
    tmp_path: Path, monkeypatch
) -> None:
    """Task 2: PredictionResult and JSONL log expose Top-1/2/3 and ZOOM_IN/MOUSE_LEFT/RIGHT probs."""
    import joblib
    import config
    from normalization import normalize_landmarks

    classes = json.loads(config.CLASSES_FILE.read_text(encoding="utf-8"))
    pipe = joblib.load(config.BEST_MODEL_FILE)
    z_test = np.load(config.FEATURES_FILES["test"], allow_pickle=False)

    zi_idx = classes.index("ZOOM_IN")
    zi_sample = z_test["X"][z_test["y"] == zi_idx][0].reshape(21, 3)

    # Rotate vertical ZOOM_IN hand -60 deg in XY plane -> matches LIVE MOUSE_LEFT misclassification
    rad = np.deg2rad(-60.0)
    rot_left = zi_sample.copy()
    rot_left[:, 0] = zi_sample[:, 0] * np.cos(rad) - zi_sample[:, 1] * np.sin(rad)
    rot_left[:, 1] = zi_sample[:, 0] * np.sin(rad) + zi_sample[:, 1] * np.cos(rad)

    monkeypatch.setattr(predict.vision.HandLandmarker, "create_from_options", lambda opts: SimpleNamespace(
        detect=lambda img: SimpleNamespace(hand_landmarks=[[SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in rot_left]]),
        close=lambda: None,
    ))
    predictor = predict.GesturePredictor(confidence_threshold=0.70)
    try:
        res = predictor.predict_bgr(np.zeros((64, 64, 3), dtype=np.uint8))
    finally:
        predictor.close()

    assert res.top_probabilities is not None
    assert len(res.top_probabilities) == 3
    assert res.top_probabilities[0][0] == res.raw_label
    assert abs(res.top_probabilities[0][1] - res.confidence) < 1e-9
    assert res.class_probabilities is not None
    assert set(res.class_probabilities.keys()) == set(classes)
    assert abs(sum(res.class_probabilities.values()) - 1.0) < 1e-5

    # Confirm GesturePredictor matches pipe.predict_proba on rotated ZOOM_IN (now resilient -> ZOOM_IN)
    feats = normalize_landmarks(rot_left).reshape(1, -1)
    direct_probs = pipe.predict_proba(feats)[0]
    expected_label = classes[int(pipe.classes_[int(np.argmax(direct_probs))])]
    assert res.raw_label == expected_label == "ZOOM_IN"

    logger = DiagnosticTelemetryLogger(tmp_path / "probs.jsonl")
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
            smoother=SimpleNamespace(run_label=res.label, run_count=1, stable_frames=3),
            emitted_stable_label=None,
            index_tip=(0.5, 0.5),
            config=SimpleNamespace(pointer_mode="landmark", mouse_down_mode="drag"),
            outcome=SimpleNamespace(action="IDLE", executed=False, reason="waiting"),
            manager=SimpleNamespace(is_dragging=False, paused=False),
            pause_reason="",
            failsafe_triggered=False,
            backend=SimpleNamespace(get_cursor_pos=lambda: (500, 500)),
            live=False,
            stage_timings={"smoothing_ms": 0.01, "command_processing_ms": 0.02},
            ground_truth="ZOOM_IN",
        )
    finally:
        logger.close()

    assert rec is not None
    assert rec["ground_truth"] == "ZOOM_IN"
    assert rec["timings_ms"]["smoothing_ms"] == 0.01
    assert rec["timings_ms"]["command_processing_ms"] == 0.02
    svm = rec["svm"]
    assert svm["top_1_class"] == res.raw_label
    assert svm["top_2_class"] == res.top_probabilities[1][0]
    assert svm["top_3_class"] == res.top_probabilities[2][0]
    assert len(svm["top_3"]) == 3
    assert set(svm["tracked_probabilities"].keys()) == {
        "ZOOM_IN",
        "ZOOM_OUT",
        "MOUSE_LEFT",
        "MOUSE_RIGHT",
        "SCROLL_LEFT",
        "SCROLL_RIGHT",
    }
    assert svm["tracked_probabilities"]["ZOOM_IN"] >= 0.70
    assert svm["feature_extraction_latency_ms"] is not None
    assert svm["svm_latency_ms"] is not None
    assert rec["mediapipe"]["processing_latency_ms"] is not None
    assert "total_frame_ms" in rec["timings_ms"]

