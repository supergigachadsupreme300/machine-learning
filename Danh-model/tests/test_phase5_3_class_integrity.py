"""Regression tests for Phase 5.3 BUG-15 (class integrity) and OBS-01 (feature dim)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import CLASSES, FEATURE_DIM
from predict import GesturePredictor
from train import load_features, train_and_tune


def _write_npz(
    path: Path,
    class_ids: list[int],
    per_class: int = 6,
    dim: int = FEATURE_DIM,
    subj: str = "A",
) -> None:
    rng = np.random.RandomState(42)
    X_parts, y_parts = [], []
    for cid in class_ids:
        center = np.full((1, dim), float(cid) * 3.0, dtype=np.float32)
        X_parts.append(
            center + rng.normal(0.0, 0.1, size=(per_class, dim)).astype(np.float32)
        )
        y_parts.extend([cid] * per_class)
    X = np.vstack(X_parts) if X_parts else np.empty((0, dim), dtype=np.float32)
    y = np.asarray(y_parts, dtype=np.int64)
    np.savez_compressed(
        path,
        X=X,
        y=y,
        subjects=np.array([subj] * len(y)),
        classes=np.asarray(CLASSES),
    )


def test_bug15_full_11_classes_succeeds_and_matches_metadata(tmp_path: Path) -> None:
    tr = tmp_path / "tr.npz"
    va = tmp_path / "va.npz"
    _write_npz(tr, list(range(len(CLASSES))), per_class=6, subj="A")
    _write_npz(va, list(range(len(CLASSES))), per_class=3, subj="B")

    out = tmp_path / "out"
    meta = train_and_tune(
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
    model = joblib.load(out / "m.joblib")
    assert model.classes_.tolist() == list(range(len(CLASSES)))
    assert meta["num_classes"] == len(CLASSES)
    assert meta["subset_mode"] is False
    assert meta["trained_class_ids"] == list(range(len(CLASSES)))
    assert meta["trained_classes"] == list(CLASSES)
    assert meta["feature_dim"] == 63


@pytest.mark.parametrize("missing_cid", [0, 5, 10])
def test_bug15_missing_class_fails_fast_before_fit(
    tmp_path: Path, missing_cid: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    tr = tmp_path / "tr_missing.npz"
    va = tmp_path / "va.npz"
    _write_npz(tr, [c for c in range(len(CLASSES)) if c != missing_cid], per_class=6)
    _write_npz(va, list(range(len(CLASSES))), per_class=3)

    from sklearn.model_selection import GridSearchCV

    def _forbid_fit(*args, **kwargs):
        raise AssertionError("GridSearchCV.fit must not be called when classes are missing")

    monkeypatch.setattr(GridSearchCV, "fit", _forbid_fit)

    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Missing classes"):
        train_and_tune(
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
        )
    assert not (out / "m.joblib").exists()
    assert not (out / "metadata.json").exists()


def test_bug15_explicit_subset_mode_writes_accurate_metadata_and_loads(tmp_path: Path) -> None:
    tr = tmp_path / "tr_sub.npz"
    va = tmp_path / "va_sub.npz"
    kept_ids = [c for c in range(len(CLASSES)) if c != 0]
    _write_npz(tr, kept_ids, per_class=6)
    _write_npz(va, kept_ids, per_class=3)

    out = tmp_path / "out"
    meta = train_and_tune(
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
        allow_subset_classes=True,
    )

    assert meta["subset_mode"] is True
    assert meta["num_classes"] == len(kept_ids)
    assert meta["trained_class_ids"] == kept_ids
    assert meta["trained_classes"] == [CLASSES[c] for c in kept_ids]

    pred = GesturePredictor(
        model_path=out / "m.joblib",
        classes_path=out / "classes.json",
        metadata_path=out / "metadata.json",
        confidence_threshold=0.0,
    )
    try:
        lbl, _ = pred._predict_from_features(np.full((1, FEATURE_DIM), 15.0, dtype=np.float32))
        assert lbl == CLASSES[5]
    finally:
        pred.close()


def test_bug15_rejects_out_of_range_empty_mismatch_and_small_class(tmp_path: Path) -> None:
    va = tmp_path / "va.npz"
    _write_npz(va, list(range(len(CLASSES))), per_class=3)

    # 1. Out-of-range label
    bad_lbl = tmp_path / "bad_lbl.npz"
    n_cls = len(CLASSES)
    np.savez_compressed(
        bad_lbl,
        X=np.zeros((n_cls, FEATURE_DIM), dtype=np.float32),
        y=np.array(list(range(n_cls - 1)) + [n_cls], dtype=np.int64),
        subjects=np.array(["A"] * n_cls),
    )
    with pytest.raises(ValueError, match="out-of-range label IDs"):
        load_features("train", bad_lbl)

    # 2. Sample mismatch
    mismatch = tmp_path / "mismatch.npz"
    np.savez_compressed(
        mismatch,
        X=np.zeros((10, FEATURE_DIM), dtype=np.float32),
        y=np.zeros((9,), dtype=np.int64),
        subjects=np.array(["A"] * 10),
    )
    with pytest.raises(ValueError, match="Sample count mismatch"):
        load_features("train", mismatch)

    # 3. Empty X
    empty = tmp_path / "empty.npz"
    _write_npz(empty, [], per_class=0)
    with pytest.raises(ValueError, match="cannot be empty"):
        load_features("train", empty)

    # 4. Too few samples per class for CV
    small = tmp_path / "small.npz"
    _write_npz(small, list(range(len(CLASSES))), per_class=2)
    with pytest.raises(ValueError, match="at least 3 samples"):
        train_and_tune(
            train_features_path=small,
            val_features_path=va,
            param_grid={"svm__estimator__C": [1.0]},
            cv_folds=3,
            calibration_cv=2,
        )


@pytest.mark.parametrize("dim,should_pass", [(62, False), (63, True), (64, False)])
def test_obs01_feature_dimension_validation(tmp_path: Path, dim: int, should_pass: bool) -> None:
    tr = tmp_path / f"tr_{dim}.npz"
    _write_npz(tr, list(range(len(CLASSES))), per_class=3, dim=dim)

    if should_pass:
        X, y, _ = load_features("train", tr)
        assert X.shape == (3 * len(CLASSES), 63)
        assert len(y) == 3 * len(CLASSES)
    else:
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            load_features("train", tr)
