"""Regression tests for Phase 2 robustness fixes (BUG-05, BUG-07, BUG-08, BUG-09, BUG-10)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import joblib
import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import CLASSES, FEATURE_DIM
from extract_features import extract_split_features
from evaluate import evaluate_split, load_and_validate_split_features
from normalization import landmarks_to_array, normalize_landmarks
from predict import (
    GesturePredictor,
    GestureSmoother,
    validate_confidence_threshold,
    validate_stable_frames,
)


def _make_dummy_image_bytes() -> bytes:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :, 1] = 180
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class _FakeOkLandmarker:
    def detect(self, mp_image):
        lms = [SimpleNamespace(x=0.1 * i, y=0.05 * i, z=0.01 * i) for i in range(21)]
        return SimpleNamespace(hand_landmarks=[lms])


def _make_temp_eval_artifacts(
    tmp_path: Path, included_cids: list[int] | None = None
) -> tuple[Path, Path, Path]:
    if included_cids is None:
        included_cids = list(range(len(CLASSES)))
    rng = np.random.RandomState(42)
    X_list, y_list = [], []
    for cid in included_cids:
        X_list.append(
            np.full((5, FEATURE_DIM), fill_value=float(cid) * 3.0, dtype=np.float32)
            + rng.normal(0.0, 0.05, size=(5, FEATURE_DIM)).astype(np.float32)
        )
        y_list.extend([cid] * 5)
    X = np.vstack(X_list)
    y = np.asarray(y_list, dtype=np.int64)

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(kernel="rbf", random_state=42),
            ),
        ]
    )
    # Use CalibratedClassifierCV for probability support without deprecation warnings
    from sklearn.calibration import CalibratedClassifierCV
    import sklearn

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svm",
                CalibratedClassifierCV(
                    estimator=SVC(kernel="rbf", random_state=42),
                    cv=2,
                    method="sigmoid",
                    ensemble=False,
                ),
            ),
        ]
    )
    pipe.fit(X, y)

    model_path = tmp_path / "svm.joblib"
    classes_path = tmp_path / "classes.json"
    meta_path = tmp_path / "metadata.json"
    joblib.dump(pipe, model_path)
    classes_path.write_text(json.dumps(CLASSES), encoding="utf-8")
    meta_path.write_text(
        json.dumps(
            {
                "classes": CLASSES,
                "num_classes": len(CLASSES),
                "feature_dim": FEATURE_DIM,
                "sklearn_version": sklearn.__version__,
            }
        ),
        encoding="utf-8",
    )
    return model_path, classes_path, meta_path


# ==============================================================================
# BUG-05: Corrupt File Reporting in JSON
# ==============================================================================


def test_bug05_corrupt_file_list_and_truncation_in_report(tmp_path: Path) -> None:
    split_dir = tmp_path / "train"
    img_bytes = _make_dummy_image_bytes()
    for cls in CLASSES:
        cls_dir = split_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        (cls_dir / "A__ok.jpg").write_bytes(img_bytes)

    # Add 3 corrupt images across different classes
    corrupt_targets = [
        split_dir / "CLICK" / "A__corrupt_1.jpg",
        split_dir / "MOUSE_UP" / "A__corrupt_2.jpg",
        split_dir / "ZOOM_IN" / "A__corrupt_3.jpg",
    ]
    for p in corrupt_targets:
        p.write_bytes(b"corrupt-jpeg-payload")

    _, _, _, _, stats = extract_split_features(
        "train",
        _FakeOkLandmarker(),
        split_root=tmp_path,
        max_failure_rate=0.5,
        max_failure_details=2,
    )

    report_path = tmp_path / "extraction_report.json"
    report_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    loaded = json.loads(report_path.read_text(encoding="utf-8"))

    assert loaded["corrupt_images"] == 3
    assert loaded["corrupt_files_truncated"] is True
    assert len(loaded["corrupt_files"]) == 2
    for entry in loaded["corrupt_files"]:
        assert "path" in entry and entry["reason"] == "corrupt_image" and entry["detail"]


# ==============================================================================
# BUG-07: Evaluation Empty Split & Sample Mismatch Validation
# ==============================================================================


def test_bug07_evaluate_valid_and_missing_class_subset(tmp_path: Path) -> None:
    model_path, classes_path, meta_path = _make_temp_eval_artifacts(tmp_path)
    reports_dir = tmp_path / "reports"

    # Subset split (only classes 0, 2, 10)
    feat_path = tmp_path / "features_val.npz"
    X_sub = np.vstack(
        [
            np.full((3, FEATURE_DIM), 0.0, dtype=np.float32),
            np.full((3, FEATURE_DIM), 6.0, dtype=np.float32),
            np.full((3, FEATURE_DIM), 30.0, dtype=np.float32),
        ]
    )
    y_sub = np.array([0, 0, 0, 2, 2, 2, 10, 10, 10], dtype=np.int64)
    subj_sub = np.array(["A"] * 9)
    np.savez_compressed(feat_path, X=X_sub, y=y_sub, subjects=subj_sub, classes=np.asarray(CLASSES))

    metrics = evaluate_split(
        "val",
        model_path=model_path,
        feat_path=feat_path,
        classes_path=classes_path,
        metadata_path=meta_path,
        reports_dir=reports_dir,
        latency_runs=10,
    )
    assert metrics["num_samples"] == 9
    assert metrics["accuracy"] == 1.0
    assert (reports_dir / "evaluation_val.json").is_file()
    assert (reports_dir / "confusion_matrix_val.png").is_file()


def test_bug07_evaluate_rejects_empty_and_mismatched_splits(tmp_path: Path) -> None:
    model_path, classes_path, meta_path = _make_temp_eval_artifacts(tmp_path)

    # 1. Empty split
    empty_npz = tmp_path / "empty.npz"
    np.savez_compressed(
        empty_npz,
        X=np.empty((0, FEATURE_DIM), dtype=np.float32),
        y=np.empty((0,), dtype=np.int64),
        subjects=np.empty((0,), dtype=str),
    )
    with pytest.raises(ValueError, match="Cannot evaluate empty split"):
        evaluate_split(
            "val",
            model_path=model_path,
            feat_path=empty_npz,
            classes_path=classes_path,
            metadata_path=meta_path,
            reports_dir=tmp_path / "rep1",
        )

    # 2. Sample count mismatch (X=5, y=3)
    mismatch_npz = tmp_path / "mismatch.npz"
    np.savez_compressed(
        mismatch_npz,
        X=np.zeros((5, FEATURE_DIM), dtype=np.float32),
        y=np.zeros((3,), dtype=np.int64),
        subjects=np.array(["A"] * 5),
    )
    with pytest.raises(ValueError, match="Sample count mismatch"):
        load_and_validate_split_features(mismatch_npz, "val", len(CLASSES))

    # 3. Feature dimension mismatch (63 expected, 10 provided)
    bad_dim_npz = tmp_path / "bad_dim.npz"
    np.savez_compressed(
        bad_dim_npz,
        X=np.zeros((4, 10), dtype=np.float32),
        y=np.zeros((4,), dtype=np.int64),
        subjects=np.array(["A"] * 4),
    )
    with pytest.raises(ValueError, match="Feature dimension mismatch"):
        load_and_validate_split_features(bad_dim_npz, "val", len(CLASSES))


# ==============================================================================
# BUG-08: CLI & Parameter Validation
# ==============================================================================


@pytest.mark.parametrize("bad_threshold", [-0.1, 1.01, float("nan"), float("inf"), True])
def test_bug08_rejects_invalid_thresholds(bad_threshold) -> None:
    with pytest.raises(ValueError):
        validate_confidence_threshold(bad_threshold)


@pytest.mark.parametrize("bad_smooth", [0, -3, 1.5, False, "3"])
def test_bug08_rejects_invalid_smooth_without_clamping(bad_smooth) -> None:
    with pytest.raises(ValueError):
        validate_stable_frames(bad_smooth)
    with pytest.raises(ValueError):
        GestureSmoother(stable_frames=bad_smooth)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "script,args",
    [
        ("predict.py", ["dummy.jpg", "--threshold", "1.5"]),
        ("predict.py", ["dummy.jpg", "--threshold", "-0.2"]),
        ("camera_test.py", ["--threshold", "1.5"]),
        ("camera_test.py", ["--smooth", "0"]),
        ("camera_test.py", ["--camera", "-1"]),
        ("train.py", ["--cv-folds", "1"]),
    ],
)
def test_bug08_cli_rejects_invalid_flags(script: str, args: list[str]) -> None:
    proc = subprocess.run(
        [sys.executable, str(MODULE_DIR / script), *args],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0


# ==============================================================================
# BUG-09: Consistent Normalization Input Validation
# ==============================================================================


def test_bug09_valid_inputs_produce_identical_outputs() -> None:
    rng = np.random.RandomState(42)
    arr = rng.rand(21, 3).astype(np.float32)
    as_list = arr.tolist()
    as_objs = [SimpleNamespace(x=float(r[0]), y=float(r[1]), z=float(r[2])) for r in arr]

    out_arr = normalize_landmarks(arr)
    out_list = normalize_landmarks(as_list)
    out_objs = normalize_landmarks(as_objs)

    assert out_arr.shape == (63,) and out_arr.dtype == np.float32
    assert np.allclose(out_arr, out_list, atol=1e-6)
    assert np.allclose(out_arr, out_objs, atol=1e-6)
    assert np.allclose(out_arr[:3], 0.0, atol=1e-6)


@pytest.mark.parametrize(
    "bad_input",
    [
        np.zeros((20, 3), dtype=np.float32),
        np.zeros((21, 2), dtype=np.float32),
        np.zeros((63,), dtype=np.float32),
        np.zeros((7, 9), dtype=np.float32),
        np.full((21, 3), np.nan, dtype=np.float32),
        [[0.0, 0.0, 0.0]] * 20,
        [[0.0, 0.0]] * 21,
        [[0.0, 0.0, 0.0, 1.0]] * 21,
        [[0.0, 0.0, float("inf")]] * 21,
        [SimpleNamespace(x=0.0, y=0.0)] * 21,
        "not_landmarks",
        123,
    ],
)
def test_bug09_consistent_rejection_of_malformed_landmarks(bad_input) -> None:
    with pytest.raises(ValueError):
        landmarks_to_array(bad_input)
    with pytest.raises(ValueError):
        normalize_landmarks(bad_input)


# ==============================================================================
# BUG-10: GestureSmoother Semantics & No Dead State
# ==============================================================================


def test_bug10_smoother_continuous_state_and_reset_semantics() -> None:
    smoother = GestureSmoother(stable_frames=3)
    assert not hasattr(smoother, "_last_stable")
    assert not smoother.is_stable

    # Frame 1 & 2: stabilizing
    assert smoother.update("CLICK") is None
    assert smoother.run_count == 1
    assert smoother.update("CLICK") is None
    assert smoother.run_count == 2
    assert not smoother.is_stable

    # Frame 3+: confirmed & continuously emits stable state
    assert smoother.update("CLICK") == "CLICK"
    assert smoother.is_stable
    assert smoother.update("CLICK") == "CLICK"
    assert smoother.run_count == 4

    # Label switch resets count to 1 and waits for 3 frames of new label
    assert smoother.update("ZOOM_IN") is None
    assert smoother.run_label == "ZOOM_IN"
    assert smoother.run_count == 1
    assert not smoother.is_stable
    assert smoother.update("ZOOM_IN") is None
    assert smoother.update("ZOOM_IN") == "ZOOM_IN"

    # None resets immediately
    assert smoother.update(None) is None
    assert smoother.run_label is None
    assert smoother.run_count == 0
    assert not smoother.is_stable

    with pytest.raises(ValueError):
        smoother.update("")
