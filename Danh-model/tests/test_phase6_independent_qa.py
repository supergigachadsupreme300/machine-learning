"""Phase 6 independent QA: contract tests for the shipped production artifacts.

These tests are read-only. They load the production model, feature caches,
metadata, and evaluation report, then verify that the numbers and contracts
recorded in the repository actually match the shipped binary artifacts.

Run from the repository root:

    python -m pytest Danh-model/tests/test_phase6_independent_qa.py -q
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
import sklearn
from sklearn.metrics import accuracy_score, f1_score

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import CLASSES, FEATURE_DIM  # noqa: E402

MODELS_DIR = MODULE_DIR / "models"
REPORTS_DIR = MODULE_DIR / "reports"
SPLITS = ("train", "val", "test")


def _load_features(split: str) -> dict[str, np.ndarray]:
    path = MODELS_DIR / f"features_{split}.npz"
    assert path.is_file(), f"missing feature cache: {path}"
    with np.load(path, allow_pickle=True) as data:
        return {name: data[name] for name in data.files}


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODELS_DIR / "best_svm_pipeline.joblib")


@pytest.fixture(scope="module")
def features() -> dict[str, dict[str, np.ndarray]]:
    return {split: _load_features(split) for split in SPLITS}


def test_shipped_model_reproduces_recorded_evaluation_metrics(
    model, features: dict[str, dict[str, np.ndarray]]
) -> None:
    report = json.loads((REPORTS_DIR / "evaluation_test.json").read_text(encoding="utf-8"))
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))

    test = features["test"]
    test_pred = model.predict(test["X"])
    test_accuracy = float(accuracy_score(test["y"], test_pred))
    test_macro_f1 = float(f1_score(test["y"], test_pred, average="macro"))

    assert report["split"] == "test"
    assert report["subjects"] == ["D"]
    assert report["num_samples"] == len(test["y"]) == 2985
    assert report["accuracy"] == pytest.approx(test_accuracy, abs=1e-6)
    assert report["macro_f1"] == pytest.approx(test_macro_f1, abs=1e-6)

    val = features["val"]
    val_pred = model.predict(val["X"])
    assert metadata["val_samples"] == len(val["y"]) == 1463
    assert metadata["val_accuracy"] == pytest.approx(
        float(accuracy_score(val["y"], val_pred)), abs=1e-6
    )
    assert metadata["val_macro_f1"] == pytest.approx(
        float(f1_score(val["y"], val_pred, average="macro")), abs=1e-6
    )

    model_size = (MODELS_DIR / "best_svm_pipeline.joblib").stat().st_size
    assert metadata["model_size_bytes"] == model_size
    assert report["model_size_bytes"] == model_size

    # A regression floor, not a claim that 93.97% is acceptable forever.
    assert test_accuracy >= 0.90
    assert test_macro_f1 >= 0.90


def test_metadata_classes_and_feature_contract_match_artifacts(
    model, features: dict[str, dict[str, np.ndarray]]
) -> None:
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    classes_json = json.loads((MODELS_DIR / "classes.json").read_text(encoding="utf-8"))

    assert classes_json == CLASSES
    assert metadata["classes"] == CLASSES
    assert metadata["num_classes"] == len(CLASSES) == 12
    assert metadata["feature_dim"] == FEATURE_DIM == 63
    assert metadata["sklearn_version"] == sklearn.__version__

    assert model.n_features_in_ == FEATURE_DIM
    assert model.classes_.tolist() == list(range(len(CLASSES)))

    for split, data in features.items():
        X, y = data["X"], data["y"]
        assert X.shape == (len(y), FEATURE_DIM), f"{split}: unexpected feature shape"
        assert np.isfinite(X).all(), f"{split}: non-finite features"
        assert set(np.unique(y).tolist()) == set(range(len(CLASSES))), (
            f"{split}: missing/extra class ids"
        )
        assert data["classes"].tolist() == CLASSES


def test_feature_splits_preserve_subject_holdout(features: dict[str, dict[str, np.ndarray]]) -> None:
    test = features["test"]
    assert set(test["subjects"].tolist()) == {"D"}
    assert all(Path(str(name)).name.startswith("D__") for name in test["paths"])

    for split in ("train", "val"):
        subjects = set(features[split]["subjects"].tolist())
        assert subjects <= {"A", "B", "C"}, f"{split}: subject leakage {subjects}"
        assert all(
            Path(str(name)).name.split("__", 1)[0] in {"A", "B", "C"}
            for name in features[split]["paths"]
        ), f"{split}: filename/subject mismatch"


def test_extraction_manifest_matches_shipped_feature_caches() -> None:
    manifest = json.loads(
        (MODELS_DIR / "extraction_manifest.json").read_text(encoding="utf-8")
    )
    run_ids = {manifest[split]["run_id"] for split in SPLITS}
    assert len(run_ids) == 1, "feature splits came from different extraction runs"

    for split in SPLITS:
        record = manifest[split]
        cache_path = MODELS_DIR / f"features_{split}.npz"
        data = _load_features(split)

        assert record["status"] == "completed"
        assert record["cache_sha256"] == hashlib.sha256(cache_path.read_bytes()).hexdigest()
        assert record["num_samples"] == len(data["y"])
        assert str(data["run_id"]) == record["run_id"]
        assert str(data["dataset_fingerprint"]) == record["dataset_fingerprint"]
        assert str(data["config_fingerprint"]) == record["config_fingerprint"]


def test_shipped_artifact_matches_current_training_pipeline(
    model, features: dict[str, dict[str, np.ndarray]]
) -> None:
    from train import build_svm_pipeline

    current = build_svm_pipeline()
    assert type(model.named_steps["svm"]).__name__ == type(current.named_steps["svm"]).__name__

    metadata = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    assert "CalibratedClassifierCV" in metadata["model_type"]

    for split in SPLITS:
        X = features[split]["X"]
        predicted = model.predict(X)
        proba_label = model.predict_proba(X).argmax(axis=1)
        assert np.array_equal(predicted, proba_label), f"{split}: predict/proba disagree"
