"""Regression tests for Phase 1 critical fixes (BUG-01, BUG-02, BUG-03, BUG-04, BUG-11)."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import cv2
import joblib
import numpy as np
import pytest
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import CLASSES, FEATURE_DIM
from dataset import (
    CorruptImageError,
    load_split_samples,
    read_image_bgr,
    validate_split_integrity,
)
from extract_features import extract_split_features
from predict import GesturePredictor


def _make_dummy_image_bytes() -> bytes:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :, 1] = 200
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _create_mini_dataset(
    root: Path,
    split_name: str = "train",
    classes: list[str] = CLASSES,
    images_per_class: int = 1,
    filename_prefix: str = "A__sample",
) -> Path:
    img_bytes = _make_dummy_image_bytes()
    split_dir = root / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    for cls in classes:
        cls_dir = split_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(images_per_class):
            (cls_dir / f"{filename_prefix}_{i}.jpg").write_bytes(img_bytes)
    return split_dir


def _train_temp_svm(
    tmp_path: Path,
    included_class_ids: list[int],
    classes_json_content=CLASSES,
) -> tuple[Path, Path]:
    rng = np.random.RandomState(42)
    X_parts = []
    y_parts = []
    for cid in included_class_ids:
        center = np.full((1, FEATURE_DIM), fill_value=float(cid) * 5.0, dtype=np.float32)
        samples = center + rng.normal(0.0, 0.1, size=(6, FEATURE_DIM)).astype(np.float32)
        X_parts.append(samples)
        y_parts.extend([cid] * 6)

    X = np.vstack(X_parts)
    y = np.asarray(y_parts, dtype=np.int64)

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

    model_path = tmp_path / "temp_svm.joblib"
    classes_path = tmp_path / "classes.json"
    meta_path = tmp_path / "metadata.json"
    joblib.dump(pipe, model_path)
    classes_path.write_text(json.dumps(classes_json_content), encoding="utf-8")
    meta_path.write_text(
        json.dumps(
            {
                "classes": classes_json_content,
                "num_classes": len(classes_json_content),
                "feature_dim": FEATURE_DIM,
                "sklearn_version": sklearn.__version__,
            }
        ),
        encoding="utf-8",
    )
    return model_path, classes_path


def _fake_landmarks(offset: float = 0.0):
    return [
        SimpleNamespace(
            x=0.1 * i + offset,
            y=0.05 * i + offset,
            z=0.01 * i,
        )
        for i in range(21)
    ]


class _FakeLandmarker:
    """Deterministic stub for MediaPipe HandLandmarker."""

    def __init__(self, fail_names: set[str] | None = None):
        self.fail_names = fail_names or set()
        self.calls = 0

    def detect(self, mp_image):
        self.calls += 1
        # Use red channel threshold (>200 avoids JPEG compression rounding)
        arr = mp_image.numpy_view()
        if int(arr[0, 0, 0]) > 200:
            return SimpleNamespace(hand_landmarks=[])
        return SimpleNamespace(hand_landmarks=[_fake_landmarks()])


# ==============================================================================
# BUG-01: Label Mapping via pipeline.classes_
# ==============================================================================


@pytest.mark.parametrize(
    "missing_ids,query_cid",
    [
        ([], 5),          # full 11 classes
        ([5], 6),         # missing class id 5 -> id 6 must still map to CLASSES[6]
        ([5], 10),        # labels after missing id 5
        ([0], 1),         # missing first class -> id 1 must map to CLASSES[1]
        ([0], 10),        # missing first class -> last class
        ([10], 9),        # missing last class
    ],
)
def test_bug01_label_mapping_handles_full_and_subset_models(
    tmp_path: Path, missing_ids: list[int], query_cid: int
) -> None:
    included = [cid for cid in range(len(CLASSES)) if cid not in missing_ids]
    model_path, classes_path = _train_temp_svm(tmp_path, included)

    predictor = GesturePredictor(
        model_path=model_path,
        classes_path=classes_path,
        confidence_threshold=0.0,
    )
    try:
        feature = np.full((1, FEATURE_DIM), fill_value=float(query_cid) * 5.0, dtype=np.float32)
        label, conf = predictor._predict_from_features(feature)
        assert label == CLASSES[query_cid]
        assert 0.0 <= conf <= 1.0
    finally:
        predictor.close()


# ==============================================================================
# BUG-02: Artifact Consistency Validation
# ==============================================================================


def test_bug02_missing_classes_file_raises(tmp_path: Path) -> None:
    model_path, classes_path = _train_temp_svm(tmp_path, list(range(len(CLASSES))))
    classes_path.unlink()
    with pytest.raises(FileNotFoundError, match="Classes mapping file not found"):
        GesturePredictor(model_path=model_path, classes_path=classes_path)


def test_bug02_invalid_json_classes_file_raises(tmp_path: Path) -> None:
    model_path, classes_path = _train_temp_svm(tmp_path, list(range(len(CLASSES))))
    classes_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        GesturePredictor(model_path=model_path, classes_path=classes_path)


def test_bug02_mismatched_classes_content_or_order_raises(tmp_path: Path) -> None:
    swapped = list(CLASSES)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    model_path, classes_path = _train_temp_svm(
        tmp_path, list(range(len(CLASSES))), classes_json_content=swapped
    )
    with pytest.raises(ValueError, match="does not match configured CLASSES"):
        GesturePredictor(model_path=model_path, classes_path=classes_path)


def test_bug02_out_of_range_or_non_int_model_classes_raises(tmp_path: Path) -> None:
    model_path, classes_path = _train_temp_svm(tmp_path, [0, 1, 99])
    with pytest.raises(ValueError, match="out of valid range"):
        GesturePredictor(model_path=model_path, classes_path=classes_path)

    # Also test string labels trained directly into SVC
    rng = np.random.RandomState(42)
    X = rng.normal(0.0, 1.0, size=(9, FEATURE_DIM)).astype(np.float32)
    y_str = np.array(["CLICK"] * 3 + ["MOUSE_DOWN"] * 3 + ["MOUSE_LEFT"] * 3)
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
    pipe.fit(X, y_str)
    joblib.dump(pipe, model_path)
    with pytest.raises(ValueError, match="integer class IDs"):
        GesturePredictor(model_path=model_path, classes_path=classes_path)


def test_bug02_corrupt_model_artifact_raises(tmp_path: Path) -> None:
    bad_model = tmp_path / "corrupt.joblib"
    bad_model.write_bytes(b"corrupt joblib payload")
    classes_path = tmp_path / "classes.json"
    classes_path.write_text(json.dumps(CLASSES), encoding="utf-8")

    with pytest.raises(RuntimeError, match="Failed to load model artifact"):
        GesturePredictor(model_path=bad_model, classes_path=classes_path)


def test_bug02_metadata_mismatch_raises(tmp_path: Path) -> None:
    model_path, classes_path = _train_temp_svm(tmp_path, list(range(len(CLASSES))))
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text(
        json.dumps({"classes": CLASSES, "num_classes": len(CLASSES), "feature_dim": 42}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="feature_dim mismatch"):
        GesturePredictor(model_path=model_path, classes_path=classes_path, metadata_path=meta_path)


# ==============================================================================
# BUG-03: Unicode Paths (Vietnamese filenames, folders, spaces)
# ==============================================================================


def test_bug03_unicode_path_reading_and_extraction(tmp_path: Path) -> None:
    unicode_dir = tmp_path / "Thư mục cử chỉ có dấu" / "train"
    _create_mini_dataset(
        tmp_path / "Thư mục cử chỉ có dấu",
        split_name="train",
        images_per_class=1,
        filename_prefix="A__ảnh_cử_chỉ_tiếng_Việt",
    )

    sample_file = unicode_dir / "CLICK" / "A__ảnh_cử_chỉ_tiếng_Việt_0.jpg"
    bgr = read_image_bgr(sample_file)
    assert bgr.shape == (64, 64, 3)

    # Corrupt & missing checks
    corrupt_file = tmp_path / "Thư mục cử chỉ có dấu" / "ảnh_hỏng.jpg"
    corrupt_file.write_bytes(b"not an image")
    with pytest.raises(CorruptImageError):
        read_image_bgr(corrupt_file)

    with pytest.raises(FileNotFoundError):
        read_image_bgr(tmp_path / "Thư mục cử chỉ có dấu" / "không_tồn_tại.jpg")

    # Test extract_split_features on Unicode dataset path
    X, y, paths, subjects, stats = extract_split_features(
        "train",
        _FakeLandmarker(),
        split_root=tmp_path / "Thư mục cử chỉ có dấu",
    )
    n_cls = len(CLASSES)
    assert X.shape == (n_cls, FEATURE_DIM)
    assert len(y) == n_cls
    assert stats["detected_images"] == n_cls
    assert "ảnh_cử_chỉ_tiếng_Việt" in paths[0]


def test_bug03_predict_cli_handles_unicode_path(tmp_path: Path) -> None:
    img_path = tmp_path / "Thư mục tiếng Việt" / "ảnh kiểm thử dấu.jpg"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(_make_dummy_image_bytes())

    proc = subprocess.run(
        [sys.executable, str(MODULE_DIR / "predict.py"), str(img_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "NO_HAND"


# ==============================================================================
# BUG-04: Feature Extraction Failure Tracking & Thresholds
# ==============================================================================


def test_bug04_extraction_tracks_reasons_and_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split_dir = _create_mini_dataset(tmp_path, split_name="train", images_per_class=2)

    # Create a "no hand" image (blue channel=255 triggers FakeLandmarker empty result)
    no_hand_img = np.zeros((64, 64, 3), dtype=np.uint8)
    no_hand_img[:, :, 2] = 255  # RGB[0,0,0] = 255 after BGR->RGB
    ok, buf = cv2.imencode(".jpg", no_hand_img)
    assert ok
    (split_dir / "CLICK" / "A__sample_1.jpg").write_bytes(buf.tobytes())

    # Corrupt image in MOUSE_DOWN
    corrupt_path = split_dir / "MOUSE_DOWN" / "A__sample_1.jpg"
    corrupt_path.write_bytes(b"corrupt_bytes")

    # Simulate OSError read error in MOUSE_LEFT
    read_err_path = split_dir / "MOUSE_LEFT" / "A__sample_1.jpg"
    orig_read = read_image_bgr

    def flaky_read(p: Path):
        if Path(p) == read_err_path:
            raise OSError("Simulated disk I/O error")
        return orig_read(p)

    monkeypatch.setattr("extract_features.read_image_bgr", flaky_read)

    X, y, paths, subjects, stats = extract_split_features(
        "train",
        _FakeLandmarker(),
        split_root=tmp_path,
        max_failure_rate=0.5,
        warning_failure_rate=0.25,
    )

    n_cls = len(CLASSES)
    assert stats["total_images"] == 2 * n_cls
    assert stats["detected_images"] == 2 * n_cls - 3
    assert stats["failed_images"] == 3
    assert stats["failed_no_hand"] == 1
    assert stats["failed_corrupt"] == 1
    assert stats["failed_read_error"] == 1
    assert X.shape == (2 * n_cls - 3, FEATURE_DIM)
    assert len(y) == 2 * n_cls - 3
    assert len(stats["failed_files"]) == 3
    reasons = {item["label"]: item["reason"] for item in stats["failed_files"]}
    assert reasons == {
        "CLICK": "no_hand_detected",
        "MOUSE_DOWN": "corrupt_image",
        "MOUSE_LEFT": "read_error",
    }
    assert stats["per_class"]["CLICK"]["failure_rate_pct"] == 50.0


def test_bug04_extraction_warns_and_aborts_above_thresholds(tmp_path: Path) -> None:
    split_dir = _create_mini_dataset(tmp_path, split_name="train", images_per_class=1)
    # Corrupt 3 out of 11 images (~27.3%)
    for cls in CLASSES[:3]:
        (split_dir / cls / "A__sample_0.jpg").write_bytes(b"bad")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        X, y, _, _, stats = extract_split_features(
            "train",
            _FakeLandmarker(),
            split_root=tmp_path,
            max_failure_rate=0.50,
            warning_failure_rate=0.20,
        )
    assert len(caught) == 1
    assert "High extraction failure rate" in str(caught[0].message)
    assert X.shape == (len(CLASSES) - 3, FEATURE_DIM)

    with pytest.raises(RuntimeError, match="exceeding max_failure_rate"):
        extract_split_features(
            "train",
            _FakeLandmarker(),
            split_root=tmp_path,
            max_failure_rate=0.20,
        )


# ==============================================================================
# BUG-11: Dataset Integrity Validation
# ==============================================================================


def test_bug11_dataset_integrity_checks(tmp_path: Path) -> None:
    # 1. Valid dataset matching configured CLASSES
    _create_mini_dataset(tmp_path / "valid", split_name="train", images_per_class=1)
    rep = validate_split_integrity("train", split_root=tmp_path / "valid", strict=True)
    assert rep.is_valid
    assert rep.total_images == len(CLASSES)

    # 2. Missing a class
    _create_mini_dataset(
        tmp_path / "missing_cls", split_name="train", classes=CLASSES[:-1], images_per_class=1
    )
    with pytest.raises(ValueError, match="missing classes"):
        load_split_samples("train", split_root=tmp_path / "missing_cls", strict=True)

    # 3. Empty class directory
    _create_mini_dataset(tmp_path / "empty_cls", split_name="train", images_per_class=1)
    for p in (tmp_path / "empty_cls" / "train" / "CLICK").iterdir():
        p.unlink()
    with pytest.raises(ValueError, match="empty classes"):
        load_split_samples("train", split_root=tmp_path / "empty_cls", strict=True)

    # 4. Extra unknown class directory (e.g., NEUTRAL)
    _create_mini_dataset(tmp_path / "extra_cls", split_name="train", images_per_class=1)
    (tmp_path / "extra_cls" / "train" / "NEUTRAL").mkdir()
    with pytest.raises(ValueError, match="unexpected extra classes"):
        load_split_samples("train", split_root=tmp_path / "extra_cls", strict=True)

    # Non-strict report mode exposes problems without raising
    audit = validate_split_integrity("train", split_root=tmp_path / "extra_cls", strict=False)
    assert not audit.is_valid
    assert audit.extra_classes == ["NEUTRAL"]

    # 5. Non-image file inside class dir
    _create_mini_dataset(tmp_path / "non_img", split_name="train", images_per_class=1)
    (tmp_path / "non_img" / "train" / "CLICK" / "notes.txt").write_text("bad", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid/non-image entries"):
        load_split_samples("train", split_root=tmp_path / "non_img", strict=True)


def test_bug11_real_dataset_split_integrity_read_only() -> None:
    """Verify the real repository data/split passes strict integrity checks."""
    for split, expected_total in [("train", 8277), ("val", 1642), ("test", 3070)]:
        rep = validate_split_integrity(split, strict=True)
        assert rep.is_valid
        assert rep.total_images == expected_total
