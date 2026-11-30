"""Regression tests for Phase 5.4 observations (OBS-02 CLI validation, OBS-04 cache manifest)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import CLASSES, FEATURE_DIM
from extract_features import _validate_failure_rate_arg, run_extraction
from train import train_and_tune


def _make_image_bytes(red_channel: int = 0) -> bytes:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :, 1] = 180
    img[:, :, 2] = red_channel
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class _FakeLandmarker:
    def detect(self, mp_image):
        arr = mp_image.numpy_view()
        if int(arr[0, 0, 0]) > 200:
            return SimpleNamespace(hand_landmarks=[])
        lms = [SimpleNamespace(x=0.1 * i, y=0.05 * i, z=0.01 * i) for i in range(21)]
        return SimpleNamespace(hand_landmarks=[lms])


def _build_temp_split_dataset(root: Path, per_class: int = 4) -> None:
    img_ok = _make_image_bytes(red_channel=0)
    for split in ("train", "val"):
        for cls in CLASSES:
            d = root / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(per_class):
                (d / f"A__img_{i}.jpg").write_bytes(img_ok)


# ==============================================================================
# OBS-02: extract_features CLI validation uses parser.error (exit 2)
# ==============================================================================


@pytest.mark.parametrize("valid_rate", [0.0, 0.5, 1.0])
def test_obs02_valid_failure_rates_accepted(valid_rate: float) -> None:
    assert _validate_failure_rate_arg(valid_rate) == valid_rate


@pytest.mark.parametrize("bad_arg", ["1.5", "-0.1", "nan", "inf", "abc"])
def test_obs02_extract_cli_rejects_invalid_rate_with_exit2_no_traceback(bad_arg: str) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(MODULE_DIR / "extract_features.py"),
            "--splits",
            "val",
            "--max-failure-rate",
            bad_arg,
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr


# ==============================================================================
# OBS-04: Extraction Manifest & Stale Feature Cache Detection
# ==============================================================================


def test_obs04_manifest_verifies_fresh_cache_and_rejects_stale_or_aborted(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data_split"
    _build_temp_split_dataset(data_root, per_class=4)

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = tmp_path / "reports"
    feat_files = {
        "train": models_dir / "features_train.npz",
        "val": models_dir / "features_val.npz",
    }
    manifest_path = models_dir / "extraction_manifest.json"
    report_path = reports_dir / "extraction_summary.json"
    task_file = tmp_path / "fake.task"
    task_file.write_bytes(b"task-v1")

    # 1. Missing manifest rejected when verify_cache=True
    n_samples = 4 * len(CLASSES)
    np.savez_compressed(
        feat_files["train"],
        X=np.zeros((n_samples, FEATURE_DIM), dtype=np.float32),
        y=np.repeat(np.arange(len(CLASSES)), 4),
        subjects=np.array(["A"] * n_samples),
        classes=np.asarray(CLASSES),
    )
    np.savez_compressed(
        feat_files["val"],
        X=np.zeros((n_samples, FEATURE_DIM), dtype=np.float32),
        y=np.repeat(np.arange(len(CLASSES)), 4),
        subjects=np.array(["A"] * n_samples),
        classes=np.asarray(CLASSES),
    )
    with pytest.raises(FileNotFoundError, match="Extraction manifest not found"):
        train_and_tune(
            train_features_path=feat_files["train"],
            val_features_path=feat_files["val"],
            manifest_path=manifest_path,
            split_root=data_root,
            task_path=task_file,
            verify_cache=True,
        )

    # 2. Clean extraction creates verified manifest + cache -> training succeeds
    run_extraction(
        splits=["train", "val"],
        landmarker=_FakeLandmarker(),
        split_root=data_root,
        features_files=feat_files,
        manifest_path=manifest_path,
        report_path=report_path,
        task_path=task_file,
        max_failure_rate=0.5,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["train"]["status"] == "completed"
    assert manifest["val"]["status"] == "completed"

    meta = train_and_tune(
        train_features_path=feat_files["train"],
        val_features_path=feat_files["val"],
        model_out_path=models_dir / "m.joblib",
        classes_out_path=models_dir / "classes.json",
        metadata_out_path=models_dir / "metadata.json",
        cv_results_out_path=reports_dir / "cv.csv",
        tuning_summary_out_path=reports_dir / "ts.json",
        param_grid={"svm__estimator__C": [1.0]},
        cv_folds=2,
        calibration_cv=2,
        verbose=0,
        manifest_path=manifest_path,
        split_root=data_root,
        task_path=task_file,
        verify_cache=True,
    )
    assert meta["train_samples"] == n_samples

    # 3. Dataset modification after extraction detected -> rejected as stale
    extra_img = data_root / "train" / "CLICK" / "A__extra.jpg"
    extra_img.write_bytes(_make_image_bytes(red_channel=0))
    with pytest.raises(ValueError, match="dataset_fingerprint mismatch"):
        train_and_tune(
            train_features_path=feat_files["train"],
            val_features_path=feat_files["val"],
            manifest_path=manifest_path,
            split_root=data_root,
            task_path=task_file,
            verify_cache=True,
        )
    extra_img.unlink()

    # 4. Config / task file modification after extraction detected -> rejected
    task_file.write_bytes(b"task-v2-changed")
    with pytest.raises(ValueError, match="config_fingerprint mismatch"):
        train_and_tune(
            train_features_path=feat_files["train"],
            val_features_path=feat_files["val"],
            manifest_path=manifest_path,
            split_root=data_root,
            task_path=task_file,
            verify_cache=True,
        )
    task_file.write_bytes(b"task-v1")

    # 5. Aborted extraction marks old cache on disk as aborted -> training rejects old npz
    (data_root / "train" / "CLICK" / "A__img_0.jpg").write_bytes(_make_image_bytes(red_channel=255))
    old_train_bytes = feat_files["train"].read_bytes()
    with pytest.raises(RuntimeError, match="exceeding max_failure_rate"):
        run_extraction(
            splits=["train"],
            landmarker=_FakeLandmarker(),
            split_root=data_root,
            features_files=feat_files,
            manifest_path=manifest_path,
            report_path=report_path,
            task_path=task_file,
            max_failure_rate=0.0,
        )
    # Old cache bytes remain untouched on disk, but manifest marks it aborted
    assert feat_files["train"].read_bytes() == old_train_bytes
    aborted_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert aborted_manifest["train"]["status"] == "aborted"

    with pytest.raises(ValueError, match="stale or incomplete"):
        train_and_tune(
            train_features_path=feat_files["train"],
            val_features_path=feat_files["val"],
            manifest_path=manifest_path,
            split_root=data_root,
            task_path=task_file,
            verify_cache=True,
        )

    # 6. Cache file tampered after completion -> cache_sha256 mismatch rejected
    (data_root / "train" / "CLICK" / "A__img_0.jpg").write_bytes(_make_image_bytes(red_channel=0))
    run_extraction(
        splits=["train"],
        landmarker=_FakeLandmarker(),
        split_root=data_root,
        features_files=feat_files,
        manifest_path=manifest_path,
        report_path=report_path,
        task_path=task_file,
        max_failure_rate=0.5,
    )
    np.savez_compressed(
        feat_files["train"],
        X=np.zeros((n_samples, FEATURE_DIM), dtype=np.float32),
        y=np.repeat(np.arange(len(CLASSES)), 4),
        subjects=np.array(["A"] * n_samples),
        classes=np.asarray(CLASSES),
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        train_and_tune(
            train_features_path=feat_files["train"],
            val_features_path=feat_files["val"],
            manifest_path=manifest_path,
            split_root=data_root,
            task_path=task_file,
            verify_cache=True,
        )
