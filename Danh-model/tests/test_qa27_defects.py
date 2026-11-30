"""Regression tests for QA27-01 through QA27-07 in Danh-model."""

from __future__ import annotations

import math
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import collect_dataset
import split_dataset
import virtual_mouse
from config import CLASSES
from gesture_manager import CommandConfig


def _make_raw_tree(
    raw_dir: Path,
    *,
    members: tuple[str, ...] = ("A", "B", "C", "D"),
    counts_by_member: dict[str, int] | None = None,
) -> None:
    """Create a minimal valid 11-class member-scoped raw dataset tree."""
    counts = counts_by_member or {m: 2 for m in members}
    raw_dir.mkdir(parents=True, exist_ok=True)
    for member in members:
        n = counts.get(member, 2)
        for label in CLASSES:
            label_dir = raw_dir / member / label
            label_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(1, n + 1):
                (label_dir / f"{member}_{label}_{idx:03d}.jpg").write_bytes(
                    f"{member}-{label}-{idx}".encode("ascii")
                )


def _dummy_bgr(seed: int) -> np.ndarray:
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    img[:, :] = (seed % 256, (seed * 3) % 256, (seed * 7) % 256)
    return img


# --------------------------------------------------------------------------- #
# QA27-01, QA27-02, QA27-07: Split configuration and test-set integrity
# --------------------------------------------------------------------------- #
def test_qa27_01_duplicate_and_empty_train_members_rejected(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _make_raw_tree(raw)

    with pytest.raises(ValueError, match="trùng"):
        split_dataset.split_dataset(
            raw,
            tmp_path / "out_dup",
            train_members=("A", "A", "B"),
            test_member="D",
            verbose=False,
        )

    with pytest.raises(ValueError, match="train_members"):
        split_dataset.split_dataset(
            raw,
            tmp_path / "out_empty",
            train_members=(),
            test_member="D",
            verbose=False,
        )


def test_qa27_02_train_test_member_overlap_rejected_and_counts_match_disk(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    _make_raw_tree(raw)

    with pytest.raises(ValueError, match="trùng|overlap|test_member"):
        split_dataset.split_dataset(
            raw,
            tmp_path / "out_leak",
            train_members=("A", "D"),
            test_member="D",
            verbose=False,
        )

    assert not (tmp_path / "out_leak").exists()

    out_ok = tmp_path / "out_ok"
    summary = split_dataset.split_dataset(
        raw,
        out_ok,
        train_members=("A", "B", "C"),
        test_member="D",
        verbose=False,
    )
    for split_name in ("train", "val", "test"):
        disk_count = sum(1 for p in (out_ok / split_name).rglob("*.jpg") if p.is_file())
        assert summary["totals"][split_name] == disk_count
    assert summary["totals"]["total"] == (
        summary["totals"]["train"] + summary["totals"]["val"] + summary["totals"]["test"]
    )


def test_qa27_07_empty_test_class_rejected(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _make_raw_tree(raw, counts_by_member={"A": 2, "B": 2, "C": 2, "D": 0})
    out = tmp_path / "out_empty_test"

    with pytest.raises(ValueError, match="Test|ảnh"):
        split_dataset.split_dataset(
            raw,
            out,
            train_members=("A", "B", "C"),
            test_member="D",
            verbose=False,
        )

    assert not out.exists()


# --------------------------------------------------------------------------- #
# QA27-03: Atomic staged split prevents half-written unrecoverable output
# --------------------------------------------------------------------------- #
def test_qa27_03_mid_copy_failure_leaves_no_partial_output_and_allows_retry(
    tmp_path: Path, monkeypatch
) -> None:
    raw = tmp_path / "raw"
    _make_raw_tree(raw)
    out = tmp_path / "splits"

    real_copy2 = shutil.copy2
    calls = {"n": 0}

    def flaky_copy2(src, dst, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("simulated disk write failure")
        return real_copy2(src, dst, *args, **kwargs)

    monkeypatch.setattr(shutil, "copy2", flaky_copy2)
    with pytest.raises(OSError, match="simulated disk write failure"):
        split_dataset.split_dataset(raw, out, verbose=False)

    assert not out.exists()
    stray_temps = [p for p in tmp_path.iterdir() if p.name.startswith(".tmp_split_")]
    assert stray_temps == []

    monkeypatch.setattr(shutil, "copy2", real_copy2)
    summary = split_dataset.split_dataset(raw, out, verbose=False)
    assert summary["totals"]["total"] == len(CLASSES) * 8


# --------------------------------------------------------------------------- #
# QA27-04: Concurrent save_frame_image calls never collide or overwrite
# --------------------------------------------------------------------------- #
def test_qa27_04_concurrent_save_frame_image_no_collisions(tmp_path: Path) -> None:
    raw = tmp_path / "raw"

    def _save_one(i: int) -> Path:
        return collect_dataset.save_frame_image(
            _dummy_bgr(i),
            raw_dir=raw,
            member="A",
            label="CLICK",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        saved_paths = list(pool.map(_save_one, range(40)))

    assert len(saved_paths) == 40
    assert len(set(saved_paths)) == 40
    assert all(p.is_file() and p.stat().st_size > 0 for p in saved_paths)
    disk_files = list((raw / "A" / "CLICK").glob("*.jpg"))
    assert len(disk_files) == 40


# --------------------------------------------------------------------------- #
# QA27-05: Camera & predictor cleanup when telemetry logger init fails
# --------------------------------------------------------------------------- #
def test_qa27_05_telemetry_init_error_releases_cap_and_closes_predictor(
    tmp_path: Path, monkeypatch
) -> None:
    state = {"released": False, "closed": False}

    class FakeCap:
        def isOpened(self) -> bool:
            return True

        def release(self) -> None:
            state["released"] = True

    class StubPredictor:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def close(self) -> None:
            state["closed"] = True

    def failing_logger(*args, **kwargs):
        raise PermissionError("cannot open diagnostic log")

    monkeypatch.setattr(cv2, "VideoCapture", lambda idx: FakeCap())
    monkeypatch.setattr(virtual_mouse, "GesturePredictor", StubPredictor)
    monkeypatch.setattr(virtual_mouse, "DiagnosticTelemetryLogger", failing_logger)

    with pytest.raises(PermissionError, match="cannot open diagnostic log"):
        virtual_mouse.run_virtual_mouse(
            camera_index=0,
            threshold=0.70,
            smooth_frames=2,
            live=False,
            show_window=False,
            diagnostic_log=tmp_path / "blocked.jsonl",
        )

    assert state["released"] is True
    assert state["closed"] is True


# --------------------------------------------------------------------------- #
# QA27-06: CommandConfig rejects NaN, Inf, -Inf, and bool numeric values
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf"), True, False])
@pytest.mark.parametrize(
    "field",
    [
        "roi_margin_x",
        "roi_margin_y",
        "ema_alpha",
        "deadzone_px",
        "click_cooldown_s",
        "zoom_cooldown_s",
        "scroll_cooldown_s",
        "move_cooldown_s",
    ],
)
def test_qa27_06_command_config_rejects_non_finite_and_bool_floats(
    field: str, bad_float
) -> None:
    with pytest.raises(ValueError):
        CommandConfig(**{field: bad_float})


@pytest.mark.parametrize("bad_int", [True, False, 0, -1])
@pytest.mark.parametrize("field", ["directional_step_px", "scroll_ticks", "release_frames_required"])
def test_qa27_06_command_config_rejects_bool_and_non_positive_ints(field: str, bad_int) -> None:
    with pytest.raises(ValueError):
        CommandConfig(**{field: bad_int})


def test_qa27_06_command_config_allows_valid_boundary_values() -> None:
    cfg = CommandConfig(
        roi_margin_x=0.0,
        roi_margin_y=0.0,
        ema_alpha=1.0,
        deadzone_px=0.0,
        click_cooldown_s=0.0,
        zoom_cooldown_s=0.0,
        scroll_cooldown_s=0.0,
        move_cooldown_s=0.0,
        directional_step_px=1,
        scroll_ticks=1,
        release_frames_required=1,
        failsafe_inset_px=0,
    )
    assert math.isfinite(cfg.click_cooldown_s)


# --------------------------------------------------------------------------- #
# QA27-08: train.py tilt angle validation rejects NaN / +/-Inf / bool
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "bad_angle",
    [float("nan"), float("inf"), float("-inf"), True, False, "30", None],
)
def test_qa27_08_non_finite_or_invalid_tilt_angle_rejected_at_all_apis(
    tmp_path: Path, bad_angle
) -> None:
    import train
    from config import FEATURE_DIM

    n_samples = 2 * len(CLASSES)
    X = np.zeros((n_samples, FEATURE_DIM), dtype=np.float32)
    y = np.repeat(np.arange(len(CLASSES), dtype=np.int64), 2)

    with pytest.raises(ValueError):
        train.rotate_landmarks_xy(X, bad_angle)

    with pytest.raises(ValueError):
        train.augment_class_rotations(X, y, {"ZOOM_IN": [bad_angle]})

    with pytest.raises(ValueError):
        train.augment_zoom_in_rotations(X, y, angles_deg=[15.0, bad_angle])

    tr_npz = tmp_path / "tr.npz"
    va_npz = tmp_path / "va.npz"
    for p in (tr_npz, va_npz):
        np.savez_compressed(
            p,
            X=X,
            y=y,
            subjects=np.array(["A"] * len(y)),
            classes=np.asarray(CLASSES),
        )

    with pytest.raises(ValueError):
        train.train_and_tune(
            train_features_path=tr_npz,
            val_features_path=va_npz,
            model_out_path=tmp_path / "m.joblib",
            zoom_in_tilt_angles=[bad_angle],
            cv_folds=2,
            calibration_cv=2,
            verbose=0,
        )

    with pytest.raises(ValueError):
        train.train_and_tune(
            train_features_path=tr_npz,
            val_features_path=va_npz,
            model_out_path=tmp_path / "m2.joblib",
            class_tilt_angles={"ZOOM_OUT": [-15.0, bad_angle]},
            cv_folds=2,
            calibration_cv=2,
            verbose=0,
        )
    assert not (tmp_path / "m.joblib").exists()
    assert not (tmp_path / "m2.joblib").exists()


def test_qa27_08_valid_positive_negative_zero_finite_angles_stay_finite() -> None:
    import train
    from config import FEATURE_DIM

    rng = np.random.RandomState(42)
    n_samples = 2 * len(CLASSES)
    X = rng.randn(n_samples, FEATURE_DIM).astype(np.float32)
    y = np.repeat(np.arange(len(CLASSES), dtype=np.int64), 2)

    X_aug, y_aug = train.augment_class_rotations(
        X, y, {"ZOOM_IN": [-45.0, 0.0, 45.0], "ZOOM_OUT": [-30.0, 30.0]}
    )
    assert np.all(np.isfinite(X_aug))
    assert X_aug.dtype == np.float32
    assert len(X_aug) == n_samples + 4 + 4
