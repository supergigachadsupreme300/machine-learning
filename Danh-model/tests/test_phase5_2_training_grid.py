"""Regression tests for Phase 5.2 BUG-14 (custom/partial param_grid handling)."""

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
from train import build_svm_pipeline, train_and_tune, validate_param_grid


def _make_synthetic_split_npz(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.RandomState(42)

    def _write(name: str, per_class: int, subj: str) -> Path:
        X_parts, y_parts = [], []
        for cid in range(len(CLASSES)):
            center = np.full((1, FEATURE_DIM), float(cid) * 3.0, dtype=np.float32)
            X_parts.append(
                center + rng.normal(0.0, 0.1, size=(per_class, FEATURE_DIM)).astype(np.float32)
            )
            y_parts.extend([cid] * per_class)
        out = tmp_path / name
        np.savez_compressed(
            out,
            X=np.vstack(X_parts),
            y=np.asarray(y_parts, dtype=np.int64),
            subjects=np.array([subj] * (per_class * len(CLASSES))),
            classes=np.asarray(CLASSES),
        )
        return out

    return _write("train.npz", 6, "A"), _write("val.npz", 3, "B")


@pytest.mark.parametrize(
    "grid,expected_keys,expected_total_candidates",
    [
        (
            {
                "svm__estimator__C": [1.0, 10.0],
                "svm__estimator__gamma": ["scale"],
                "svm__estimator__class_weight": [None],
            },
            {"svm__estimator__C", "svm__estimator__gamma", "svm__estimator__class_weight"},
            2,
        ),
        (
            {"svm__estimator__C": [1.0], "svm__estimator__class_weight": [None, "balanced"]},
            {"svm__estimator__C", "svm__estimator__class_weight"},
            2,
        ),
        (
            {"svm__estimator__C": [0.1, 1.0, 10.0]},
            {"svm__estimator__C"},
            3,
        ),
        (
            {"svm__estimator__gamma": ["scale", "auto", 0.01]},
            {"svm__estimator__gamma"},
            3,
        ),
    ],
)
def test_bug14_custom_and_partial_param_grids(
    tmp_path: Path, grid: dict, expected_keys: set[str], expected_total_candidates: int
) -> None:
    tr_npz, va_npz = _make_synthetic_split_npz(tmp_path)
    out_dir = tmp_path / "out"

    meta = train_and_tune(
        train_features_path=tr_npz,
        val_features_path=va_npz,
        model_out_path=out_dir / "model.joblib",
        classes_out_path=out_dir / "classes.json",
        metadata_out_path=out_dir / "metadata.json",
        cv_results_out_path=out_dir / "cv_results.csv",
        tuning_summary_out_path=out_dir / "tuning_summary.json",
        param_grid=grid,
        cv_folds=2,
        calibration_cv=2,
        seed=42,
        verbose=0,
    )

    assert set(meta["grid_best_params"].keys()) == expected_keys
    assert set(meta["best_params"].keys()) == {"C", "gamma", "class_weight"}

    # Verify defaults were applied for omitted keys and persisted in fitted pipeline
    fitted = joblib.load(out_dir / "model.joblib")
    inner_svc = fitted.named_steps["svm"].estimator
    assert inner_svc.C == meta["best_params"]["C"]
    assert inner_svc.gamma == meta["best_params"]["gamma"]
    assert inner_svc.class_weight == meta["best_params"]["class_weight"]

    tuning = json.loads((out_dir / "tuning_summary.json").read_text(encoding="utf-8"))
    assert tuning["total_candidates"] == expected_total_candidates
    assert tuning["grid_best_params"] == meta["grid_best_params"]


@pytest.mark.parametrize(
    "bad_grid",
    [
        {},
        [],
        [{}],
        {"svm__estimator__not_a_real_param": [1.0]},
        {"svm__C": [1.0]},  # old non-calibrated parameter name rejected clearly
        {"svm__estimator__C": []},
        {"svm__estimator__C": "1.0"},
        "not_a_dict",
    ],
)
def test_bug14_invalid_or_empty_param_grid_rejected_before_fit(
    tmp_path: Path, bad_grid
) -> None:
    pipe = build_svm_pipeline()
    with pytest.raises(ValueError):
        validate_param_grid(bad_grid, pipe)

    # Also verify train_and_tune fails fast before loading features or fitting
    with pytest.raises(ValueError):
        train_and_tune(
            train_features_path=tmp_path / "nonexistent.npz",
            val_features_path=tmp_path / "nonexistent_val.npz",
            param_grid=bad_grid,
            cv_folds=2,
            calibration_cv=2,
        )
