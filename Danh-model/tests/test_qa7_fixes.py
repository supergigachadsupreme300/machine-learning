"""Regression tests for QA7 defects (QA7-01 through QA7-07) and diagnostic tools."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import collect_dataset


# --------------------------------------------------------------------------- #
# 1) QA7-02 & QA7-05: collect_dataset.py raw frame preservation + cap cleanup
# --------------------------------------------------------------------------- #
def test_qa7_02_saved_image_has_zero_hud_overlay_and_reads_unicode_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "Thư mục ảnh cử chỉ" / "raw"
    # Known uniform BGR frame (no bright green/yellow overlay pixels)
    known_frame = np.full((240, 480, 3), fill_value=0, dtype=np.uint8)
    known_frame[:, :] = (40, 70, 100)

    class FakeCap:
        def __init__(self) -> None:
            self.released = False
            self.reads = 0

        def isOpened(self) -> bool:
            return True

        def read(self):
            self.reads += 1
            if self.reads <= 2:
                return True, known_frame.copy()
            return False, None

        def release(self) -> None:
            self.released = True

    fake_cap = FakeCap()
    displayed_frames: list[np.ndarray] = []
    keys = iter([ord(" "), ord("q")])

    monkeypatch.setattr(cv2, "VideoCapture", lambda idx: fake_cap)
    monkeypatch.setattr(cv2, "imshow", lambda title, img: displayed_frames.append(img.copy()))
    monkeypatch.setattr(cv2, "waitKey", lambda delay: next(keys, ord("q")))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    summary = collect_dataset.run_collection_loop(
        member="A",
        raw_dir=raw_dir,
        camera_index=0,
        show_window=True,
    )
    assert fake_cap.released is True
    assert summary["saved_count"] == 1
    assert len(displayed_frames) >= 1

    # Display frame MUST have HUD overlay pixels, whereas saved image MUST match clean flipped raw frame
    expected_clean = cv2.flip(known_frame, 1)
    assert not np.array_equal(displayed_frames[0], expected_clean)

    saved_files = list((raw_dir / "A" / "CLICK").glob("*.jpg"))
    assert len(saved_files) == 1
    decoded_saved = cv2.imdecode(np.fromfile(str(saved_files[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded_saved is not None

    ok, encoded_clean = cv2.imencode(".jpg", expected_clean)
    assert ok
    decoded_clean = cv2.imdecode(encoded_clean, cv2.IMREAD_COLOR)
    assert np.array_equal(decoded_saved, decoded_clean)


def test_qa7_05_camera_released_when_init_after_open_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = {"released": False, "destroyed": False}

    class FakeCap:
        def isOpened(self) -> bool:
            return True

        def release(self) -> None:
            state["released"] = True

    monkeypatch.setattr(cv2, "VideoCapture", lambda idx: FakeCap())
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: state.__setitem__("destroyed", True))
    monkeypatch.setattr(
        collect_dataset,
        "ensure_member_label_dirs",
        lambda *a, **k: (_ for _ in ()).throw(PermissionError("disk blocked")),
    )

    with pytest.raises(PermissionError, match="disk blocked"):
        collect_dataset.run_collection_loop(
            member="A",
            raw_dir=tmp_path / "raw",
            camera_index=0,
            show_window=True,
        )
    assert state["released"] is True
    assert state["destroyed"] is False


# --------------------------------------------------------------------------- #
# 2) QA7-01 & QA7-03: Grouped CV splits (zero aug leakage) & truthful metadata
# --------------------------------------------------------------------------- #
def test_qa7_01_grouped_cv_splits_disjoint_and_val_unaugmented() -> None:
    import train
    from config import CLASSES, FEATURE_DIM

    rng = np.random.RandomState(42)
    per_class = 6
    X_parts, y_parts = [], []
    for cid in range(len(CLASSES)):
        center = np.full((1, FEATURE_DIM), float(cid) * 3.0, dtype=np.float32)
        X_parts.append(center + rng.normal(0.0, 0.1, size=(per_class, FEATURE_DIM)).astype(np.float32))
        y_parts.extend([cid] * per_class)
    X_base = np.vstack(X_parts)
    y_base = np.asarray(y_parts, dtype=np.int64)

    X_aug, y_aug, group_ids, is_aug, applied, skipped = train.augment_class_rotations_with_groups(
        X_base, y_base, {"ZOOM_IN": [-30.0, 30.0], "ZOOM_OUT": [-20.0, 20.0]}
    )
    assert applied == {"ZOOM_IN": [-30.0, 30.0], "ZOOM_OUT": [-20.0, 20.0]}
    assert skipped == {}
    assert len(X_aug) == len(X_base) + per_class * 4

    splits = train.build_grouped_cv_splits(
        X_base, y_base, group_ids, is_aug, cv_folds=5, seed=42
    )
    assert len(splits) == 5

    all_val_indices = []
    for tr_idx, va_idx in splits:
        tr_groups = set(group_ids[tr_idx].tolist())
        va_groups = set(group_ids[va_idx].tolist())
        # Zero group overlap across train and val folds
        assert tr_groups.isdisjoint(va_groups)
        # Val fold contains zero augmented copies
        assert not np.any(is_aug[va_idx])
        # Train fold contains augmented copies ONLY from training groups
        assert np.any(is_aug[tr_idx])
        all_val_indices.extend(va_idx.tolist())

    # Every base sample is evaluated exactly once in CV
    assert sorted(all_val_indices) == list(range(len(X_base)))


def test_qa7_01_rejects_corrupted_group_leakage() -> None:
    import train
    from sklearn.model_selection import StratifiedKFold
    from config import CLASSES, FEATURE_DIM

    rng = np.random.RandomState(42)
    X_base = rng.randn(len(CLASSES) * 5, FEATURE_DIM).astype(np.float32)
    y_base = np.repeat(np.arange(len(CLASSES), dtype=np.int64), 5)

    X_aug, y_aug, group_ids, is_aug, _, _ = train.augment_class_rotations_with_groups(
        X_base, y_base, {"ZOOM_IN": [-30.0, 30.0]}
    )
    # Naive StratifiedKFold on pre-augmented data leaks base group_ids across train/val
    leaky_splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_aug, y_aug))
    with pytest.raises(RuntimeError, match="group leakage detected"):
        train.validate_cv_folds_no_group_leakage(leaky_splits, group_ids, is_aug)

    # Putting an augmented sample into val fold also raises
    grouped_splits = train.build_grouped_cv_splits(
        X_base, y_base, group_ids, is_aug, cv_folds=5, seed=42
    )
    tr0, va0 = grouped_splits[0]
    aug_idx = int(np.flatnonzero(is_aug)[0])
    bad_aug_splits = [(tr0, np.append(va0, aug_idx))]
    with pytest.raises(RuntimeError, match="group leakage detected|augmented samples"):
        train.validate_cv_folds_no_group_leakage(bad_aug_splits, group_ids, is_aug)


def test_qa7_03_skipped_augmentation_recorded_truthfully_in_metadata(tmp_path: Path) -> None:
    import train
    from config import CLASSES, FEATURE_DIM

    rng = np.random.RandomState(7)
    kept_ids = [c for c in range(len(CLASSES)) if c != 0]
    X_tr = np.vstack([rng.normal(float(c) * 3.0, 0.1, (4, FEATURE_DIM)) for c in kept_ids]).astype(np.float32)
    y_tr = np.repeat(np.asarray(kept_ids, dtype=np.int64), 4)
    X_va = np.vstack([rng.normal(float(c) * 3.0, 0.1, (2, FEATURE_DIM)) for c in kept_ids]).astype(np.float32)
    y_va = np.repeat(np.asarray(kept_ids, dtype=np.int64), 2)

    tr_npz = tmp_path / "tr.npz"
    va_npz = tmp_path / "va.npz"
    np.savez_compressed(tr_npz, X=X_tr, y=y_tr, subjects=np.array(["A"] * len(y_tr)), classes=np.asarray(CLASSES))
    np.savez_compressed(va_npz, X=X_va, y=y_va, subjects=np.array(["B"] * len(y_va)), classes=np.asarray(CLASSES))

    out = tmp_path / "out"
    meta = train.train_and_tune(
        train_features_path=tr_npz,
        val_features_path=va_npz,
        model_out_path=out / "m.joblib",
        classes_out_path=out / "classes.json",
        metadata_out_path=out / "metadata.json",
        cv_results_out_path=out / "cv.csv",
        tuning_summary_out_path=out / "ts.json",
        param_grid={"svm__estimator__C": [1.0]},
        cv_folds=2,
        calibration_cv=2,
        verbose=0,
        allow_subset_classes=True,
        class_tilt_angles={"ZOOM_IN": [-20.0, 20.0]},
    )
    assert meta["augmentation_applied"] is False
    assert meta["class_tilt_augment_angles"] == {}
    assert meta["zoom_in_tilt_augment_angles"] == []
    assert meta["augmentation_skip_reasons"] == {"ZOOM_IN": "skipped_in_subset_mode"}


# --------------------------------------------------------------------------- #
# 3) QA7-07 & Smoother flicker + float validation
# --------------------------------------------------------------------------- #
def test_qa7_07_drag_end_into_click_never_triggers_unintended_click() -> None:
    from gesture_manager import CommandConfig, DryRunMouseBackend, GestureCommandManager

    backend = DryRunMouseBackend(1000, 1000)
    cfg = CommandConfig(pointer_mode="landmark", mouse_down_mode="drag", ema_alpha=1.0, deadzone_px=0.0)
    mgr = GestureCommandManager(backend=backend, config=cfg)

    out_start = mgr.handle_prediction("MOUSE_DOWN", index_tip=(0.5, 0.5))
    assert out_start.executed and out_start.action == "DRAG_START"
    assert mgr.is_dragging

    # Switching straight from drag -> CLICK must release drag WITHOUT clicking
    out_switch = mgr.handle_prediction("CLICK")
    assert out_switch.executed and out_switch.action == "DRAG_END"
    assert not mgr.is_dragging and not backend.button_down

    # Holding CLICK on the next frame stays latched until relaxed
    out_hold = mgr.handle_prediction("CLICK")
    assert not out_hold.executed and out_hold.action == "CLICK_LATCHED"
    assert [e for e in backend.events if e[0] in ("left_click", "right_click")] == []

    # Same protection for drag -> RIGHT_CLICK
    mgr.handle_prediction(None)
    mgr.handle_prediction(None)
    mgr.handle_prediction("MOUSE_DOWN", index_tip=(0.5, 0.5))
    out_rc = mgr.handle_prediction("RIGHT_CLICK")
    assert out_rc.executed and out_rc.action == "DRAG_END"
    assert [e for e in backend.events if e[0] in ("left_click", "right_click")] == []


def test_qa7_flickering_mouse_left_right_produces_zero_actions_in_virtual_mouse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import predict
    import virtual_mouse
    from types import SimpleNamespace
    from gesture_manager import DryRunMouseBackend

    lm = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
    sequence = [
        predict.PredictionResult("OK", "MOUSE_LEFT", "MOUSE_LEFT", 0.9, 2.0, lm),
        predict.PredictionResult("OK", "MOUSE_RIGHT", "MOUSE_RIGHT", 0.9, 2.0, lm),
        predict.PredictionResult("OK", "MOUSE_LEFT", "MOUSE_LEFT", 0.9, 2.0, lm),
        predict.PredictionResult("OK", "MOUSE_RIGHT", "MOUSE_RIGHT", 0.9, 2.0, lm),
        predict.PredictionResult("OK", "MOUSE_LEFT", "MOUSE_LEFT", 0.9, 2.0, lm),
        predict.PredictionResult("OK", "MOUSE_RIGHT", "MOUSE_RIGHT", 0.9, 2.0, lm),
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
        camera_index=0, threshold=0.70, smooth_frames=3, live=False, show_window=False
    )
    assert summary["frames_processed"] == 6
    assert summary["executed_actions"] == 0
    assert backends[0].events == []


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -0.1, True])
def test_qa7_float_validators_reject_non_finite_and_negative(bad) -> None:
    import predict
    import virtual_mouse

    with pytest.raises(ValueError):
        predict.validate_confidence_threshold(bad)
    with pytest.raises(ValueError):
        predict.validate_ood_min_kernel_similarity(bad)
    with pytest.raises(ValueError):
        virtual_mouse.update_fps_ema(None, bad)
    with pytest.raises(ValueError):
        virtual_mouse.update_fps_ema(bad, 30.0)


# --------------------------------------------------------------------------- #
# 4) Artifact integrity (full-class mismatch, QA7-04 corrupt manifest, QA7-06 warning)
# --------------------------------------------------------------------------- #
def test_qa7_non_subset_model_with_fewer_pipeline_classes_rejected(tmp_path: Path) -> None:
    import json
    import joblib
    import sklearn
    import predict
    import train
    from config import CLASSES, FEATURE_DIM

    # Build a 10-class pipeline while claiming subset_mode=False & 12-class classes.json
    rng = np.random.RandomState(42)
    X10 = np.vstack([rng.normal(float(i) * 3.0, 0.1, (4, FEATURE_DIM)) for i in range(10)]).astype(np.float32)
    y10 = np.repeat(np.arange(10, dtype=np.int64), 4)
    pipe = train.build_svm_pipeline(C=1.0, calibration_cv=2)
    pipe.fit(X10, y10)

    m_path = tmp_path / "m.joblib"
    c_path = tmp_path / "classes.json"
    meta_path = tmp_path / "metadata.json"
    joblib.dump(pipe, m_path)
    c_path.write_text(json.dumps(CLASSES), encoding="utf-8")
    meta_path.write_text(
        json.dumps(
            {
                "classes": CLASSES,
                "num_classes": len(CLASSES),
                "subset_mode": False,
                "feature_dim": FEATURE_DIM,
                "sklearn_version": sklearn.__version__,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="do not match full classes.json"):
        predict.GesturePredictor(model_path=m_path, classes_path=c_path, metadata_path=meta_path)


def test_qa7_04_corrupt_manifest_raises_and_preserves_original_file(tmp_path: Path) -> None:
    import extract_features

    manifest_path = tmp_path / "extraction_manifest.json"
    corrupt_bytes = b"{corrupt json provenance"
    manifest_path.write_bytes(corrupt_bytes)

    with pytest.raises(ValueError, match="Corrupt extraction manifest"):
        extract_features._update_manifest_entry(manifest_path, "val", {"status": "completed"})

    assert manifest_path.read_bytes() == corrupt_bytes


def test_qa7_06_telemetry_write_failure_emits_warning_not_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import warnings
    from types import SimpleNamespace
    import predict
    from diagnostic_telemetry import DiagnosticTelemetryLogger

    logger = DiagnosticTelemetryLogger(tmp_path / "tel.jsonl")
    monkeypatch.setattr(
        logger._fh, "write", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))
    )

    res = predict.PredictionResult("NO_HAND", None, None, 0.0, 1.0, None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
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
    assert any("Diagnostic telemetry write failed" in str(w.message) for w in caught)


# --------------------------------------------------------------------------- #
# 5) --debug-predict CLI & mismatch saving
# --------------------------------------------------------------------------- #
def test_qa7_debug_predict_prints_top3_and_saves_high_conf_mismatch(tmp_path: Path) -> None:
    import json
    import subprocess
    import predict

    # 1. Helper behavior: saves only when confidence >= 0.8 and label != expected_label
    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    img_path = tmp_path / "zoom_sample.jpg"
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    img_path.write_bytes(buf.tobytes())

    debug_dir = tmp_path / "debug"
    res_low = predict.PredictionResult(
        status="OK", label="MOUSE_LEFT", raw_label="MOUSE_LEFT", confidence=0.79, latency_ms=1.0
    )
    assert (
        predict.save_debug_mismatch_frame(
            img, image_path=img_path, res=res_low, expected_label="ZOOM_IN", debug_dir=debug_dir
        )
        is None
    )

    res_match = predict.PredictionResult(
        status="OK", label="ZOOM_IN", raw_label="ZOOM_IN", confidence=0.95, latency_ms=1.0
    )
    assert (
        predict.save_debug_mismatch_frame(
            img, image_path=img_path, res=res_match, expected_label="ZOOM_IN", debug_dir=debug_dir
        )
        is None
    )

    res_high_mismatch = predict.PredictionResult(
        status="OK",
        label="MOUSE_LEFT",
        raw_label="MOUSE_LEFT",
        confidence=0.88,
        latency_ms=1.0,
        top_probabilities=[("MOUSE_LEFT", 0.88), ("ZOOM_IN", 0.09), ("MOUSE_RIGHT", 0.03)],
    )
    saved = predict.save_debug_mismatch_frame(
        img,
        image_path=img_path,
        res=res_high_mismatch,
        expected_label="ZOOM_IN",
        debug_dir=debug_dir,
    )
    assert saved is not None and saved.is_file()
    assert "mismatch_exp_ZOOM_IN_pred_MOUSE_LEFT" in saved.name

    # 2. CLI end-to-end on a real test image (CLICK image evaluated with --expected-label ZOOM_IN)
    real_click = sorted((MODULE_DIR.parent / "data" / "split" / "test" / "CLICK").glob("*.jpg"))[0]
    cli_debug_dir = tmp_path / "cli_debug"
    proc = subprocess.run(
        [
            sys.executable,
            str(MODULE_DIR / "predict.py"),
            str(real_click),
            "--debug-predict",
            "--expected-label",
            "ZOOM_IN",
            "--debug-dir",
            str(cli_debug_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert len(payload["top_3"]) == 3
    assert "Top-3:" in proc.stderr
    assert payload["confidence"] >= 0.8
    assert Path(payload["debug_saved_path"]).is_file()
