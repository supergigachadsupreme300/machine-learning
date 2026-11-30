"""Regression tests for Phase 3 dependency & reproducibility (BUG-06, BUG-12)."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pytest
import sklearn

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import CLASSES, FEATURE_DIM
from predict import GesturePredictor, _validate_sklearn_version
from train import build_svm_pipeline, train_and_tune


# ==============================================================================
# BUG-06: CalibratedClassifierCV(SVC, ensemble=False) Deprecation Fix
# ==============================================================================


def test_bug06_calibrated_svm_train_and_tune_no_deprecation_warnings(
    tmp_path: Path,
) -> None:
    rng = np.random.RandomState(42)

    def _make_npz(path: Path, per_class: int, subjects_label: str) -> None:
        X_list, y_list = [], []
        for cid in range(len(CLASSES)):
            center = np.full((1, FEATURE_DIM), float(cid) * 3.0, dtype=np.float32)
            X_list.append(
                center + rng.normal(0.0, 0.1, size=(per_class, FEATURE_DIM)).astype(np.float32)
            )
            y_list.extend([cid] * per_class)
        np.savez_compressed(
            path,
            X=np.vstack(X_list),
            y=np.asarray(y_list, dtype=np.int64),
            subjects=np.array([subjects_label] * (per_class * len(CLASSES))),
            classes=np.asarray(CLASSES),
        )

    train_npz = tmp_path / "features_train.npz"
    val_npz = tmp_path / "features_val.npz"
    _make_npz(train_npz, per_class=8, subjects_label="A")
    _make_npz(val_npz, per_class=3, subjects_label="B")

    model_out = tmp_path / "models" / "best_svm_pipeline.joblib"
    classes_out = tmp_path / "models" / "classes.json"
    meta_out = tmp_path / "models" / "metadata.json"
    cv_out = tmp_path / "reports" / "cv_results.csv"
    tuning_out = tmp_path / "reports" / "tuning_summary.json"

    mini_grid = {
        "svm__estimator__C": [1.0, 10.0],
        "svm__estimator__gamma": ["scale"],
        "svm__estimator__class_weight": [None],
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        meta = train_and_tune(
            train_features_path=train_npz,
            val_features_path=val_npz,
            model_out_path=model_out,
            classes_out_path=classes_out,
            metadata_out_path=meta_out,
            cv_results_out_path=cv_out,
            tuning_summary_out_path=tuning_out,
            param_grid=mini_grid,
            cv_folds=2,
            calibration_cv=2,
            seed=42,
            verbose=0,
        )

    future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future_warnings) == 0, f"Unexpected FutureWarnings: {[str(w.message) for w in future_warnings]}"

    assert meta["sklearn_version"] == sklearn.__version__
    assert meta["val_accuracy"] == 1.0
    assert meta["n_support_vectors_total"] > 0
    assert model_out.is_file() and meta_out.is_file() and cv_out.is_file()

    # Load into GesturePredictor and verify predict_proba invariants
    predictor = GesturePredictor(
        model_path=model_out,
        classes_path=classes_out,
        metadata_path=meta_out,
        confidence_threshold=0.0,
    )
    try:
        sample = np.full((1, FEATURE_DIM), 15.0, dtype=np.float32)  # class 5
        probs = predictor.pipeline.predict_proba(sample)[0]
        assert np.isclose(probs.sum(), 1.0, atol=1e-5)
        label, conf = predictor._predict_from_features(sample)
        assert label == CLASSES[5]
        assert conf > 0.5
    finally:
        predictor.close()


# ==============================================================================
# BUG-12: Independent requirements.txt & Metadata/Version Validation
# ==============================================================================


def test_bug12_requirements_file_self_contained_and_pinned() -> None:
    req_path = MODULE_DIR / "requirements.txt"
    assert req_path.is_file()
    content = req_path.read_text(encoding="utf-8")

    # Supported Python documented
    assert "Python" in content
    # Required pinned dependencies
    for pkg in (
        "numpy==",
        "pandas==",
        "scikit-learn==",
        "joblib==",
        "opencv-python==",
        "mediapipe==",
        "matplotlib==",
    ):
        assert pkg in content, f"Missing pinned dependency {pkg} in requirements.txt"

    # Must not depend on unrelated modules
    for forbidden in ("PySide6", "pyautogui", "Quy-model"):
        assert forbidden not in content


def test_bug12_missing_metadata_rejected_by_default_and_warned_when_optional(
    tmp_path: Path,
) -> None:
    rng = np.random.RandomState(42)
    X = np.vstack([rng.normal(i * 3.0, 0.1, (4, FEATURE_DIM)) for i in range(len(CLASSES))]).astype(np.float32)
    y = np.repeat(np.arange(len(CLASSES)), 4)

    pipe = build_svm_pipeline(C=1.0, calibration_cv=2)
    pipe.fit(X, y)

    model_path = tmp_path / "m.joblib"
    classes_path = tmp_path / "classes.json"
    joblib.dump(pipe, model_path)
    classes_path.write_text(json.dumps(CLASSES), encoding="utf-8")

    # Default strict policy rejects missing metadata.json
    with pytest.raises(FileNotFoundError, match="Metadata file not found"):
        GesturePredictor(model_path=model_path, classes_path=classes_path)

    # Explicit opt-out warns and allows loading
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pred = GesturePredictor(
            model_path=model_path,
            classes_path=classes_path,
            require_metadata=False,
        )
        pred.close()
    assert any("Metadata file missing" in str(w.message) for w in caught)


def test_bug12_sklearn_version_compatibility_policy(tmp_path: Path) -> None:
    # Minor / Major mismatch rejected by default
    with pytest.raises(ValueError, match="Incompatible scikit-learn version"):
        _validate_sklearn_version("1.8.0", runtime_version="1.9.1", allow_version_mismatch=False)
    with pytest.raises(ValueError, match="Incompatible scikit-learn version"):
        _validate_sklearn_version("2.0.0", runtime_version="1.9.1", allow_version_mismatch=False)

    # Allowed with warning when explicitly overridden
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _validate_sklearn_version("1.8.0", runtime_version="1.9.1", allow_version_mismatch=True)
    assert any("Incompatible scikit-learn version" in str(w.message) for w in caught)

    # Patch difference warns only
    with warnings.catch_warnings(record=True) as caught_patch:
        warnings.simplefilter("always")
        _validate_sklearn_version("1.9.0", runtime_version="1.9.1", allow_version_mismatch=False)
    assert any("Patch version difference" in str(w.message) for w in caught_patch)

    # End-to-end reject when metadata.json has incompatible version
    rng = np.random.RandomState(42)
    X = np.vstack([rng.normal(i * 3.0, 0.1, (4, FEATURE_DIM)) for i in range(len(CLASSES))]).astype(np.float32)
    y = np.repeat(np.arange(len(CLASSES)), 4)
    pipe = build_svm_pipeline(C=1.0, calibration_cv=2)
    pipe.fit(X, y)

    model_path = tmp_path / "m.joblib"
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
                "sklearn_version": "1.7.2",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Incompatible scikit-learn version"):
        GesturePredictor(model_path=model_path, classes_path=classes_path, metadata_path=meta_path)


def test_bug12_existing_production_artifacts_load_cleanly() -> None:
    """Verify the original production model, classes, and metadata pass strict validation."""
    pred = GesturePredictor()
    try:
        assert pred.metadata is not None
        assert pred.metadata["sklearn_version"] == sklearn.__version__
        assert len(pred.classes) == len(CLASSES)
    finally:
        pred.close()
