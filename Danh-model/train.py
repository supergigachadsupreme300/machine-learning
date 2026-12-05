"""Train and tune RBF-kernel SVM pipeline on extracted hand landmark features."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import (
    BEST_MODEL_FILE,
    CALIBRATION_CV_FOLDS,
    CLASSES,
    CLASSES_FILE,
    CLICK_TILT_AUGMENT_ANGLES,
    CV_FOLDS,
    CV_RESULTS_FILE,
    EXTRACTION_MANIFEST_FILE,
    FEATURE_DIM,
    FEATURES_FILES,
    HAND_LANDMARKER_TASK,
    METADATA_FILE,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    SPLIT_DATA_DIR,
    SVM_PARAM_GRID,
    TUNING_SUMMARY_FILE,
    ZOOM_IN_TILT_AUGMENT_ANGLES,
    ZOOM_OUT_TILT_AUGMENT_ANGLES,
)
from dataset import (
    compute_extraction_config_fingerprint,
    compute_file_sha256,
    compute_split_fingerprint,
)


def load_features(split_name: str, features_path: Optional[Path] = None):
    path = Path(features_path) if features_path is not None else FEATURES_FILES[split_name]
    if not path.is_file():
        raise FileNotFoundError(
            f"Features file not found: {path}. Run extract_features.py first."
        )
    data = np.load(path, allow_pickle=False)
    for required_key in ("X", "y", "subjects"):
        if required_key not in data:
            raise ValueError(
                f"Split '{split_name}' feature archive {path} is missing required key '{required_key}'."
            )

    X = data["X"]
    y = data["y"]
    subjects = data["subjects"]

    if X.ndim != 2:
        raise ValueError(
            f"Split '{split_name}' features X must be 2D, got shape {X.shape}."
        )
    if np.issubdtype(X.dtype, np.complexfloating):
        raise ValueError(
            f"Split '{split_name}' features X must be real-valued, got complex dtype {X.dtype}."
        )
    if X.shape[0] == 0 or y.shape[0] == 0:
        raise ValueError(
            f"Split '{split_name}' cannot be empty (X={X.shape[0]}, y={y.shape[0]})."
        )
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"Sample count mismatch in split '{split_name}': "
            f"X has {X.shape[0]} samples, y has {y.shape[0]} labels."
        )
    if subjects.shape[0] != X.shape[0]:
        raise ValueError(
            f"Subject metadata mismatch in split '{split_name}': "
            f"X has {X.shape[0]} samples, subjects has {subjects.shape[0]}."
        )
    if X.shape[1] != FEATURE_DIM:
        raise ValueError(
            f"Feature dimension mismatch in split '{split_name}': "
            f"expected {FEATURE_DIM} features, got {X.shape[1]}."
        )
    if not np.all(np.isfinite(X)):
        raise ValueError(f"Split '{split_name}' features X contain NaN or Inf values.")

    if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer):
        raise ValueError(
            f"Split '{split_name}' labels y must be a 1D integer array, "
            f"got shape={y.shape}, dtype={y.dtype}."
        )
    if int(np.min(y)) < 0 or int(np.max(y)) >= len(CLASSES):
        raise ValueError(
            f"Split '{split_name}' contains out-of-range label IDs "
            f"(min={int(np.min(y))}, max={int(np.max(y))}, valid=[0, {len(CLASSES) - 1}])."
        )
    if "classes" in data and list(data["classes"].tolist()) != list(CLASSES):
        raise ValueError(
            f"Split '{split_name}' classes metadata mismatch in {path}: "
            f"expected {CLASSES}, got {data['classes'].tolist()}."
        )

    return X, y, subjects


def validate_training_class_coverage(
    y_train: np.ndarray,
    y_val: np.ndarray,
    cv_folds: int,
    calibration_cv: int,
    allow_subset_classes: bool = False,
) -> list[int]:
    """Ensure class completeness and sufficient per-class sample counts before GridSearchCV."""
    expected_ids = list(range(len(CLASSES)))
    present_train = sorted(set(int(v) for v in y_train.tolist()))
    present_val = sorted(set(int(v) for v in y_val.tolist()))

    if not allow_subset_classes:
        missing_train = [
            f"{cid}:{CLASSES[cid]}" for cid in expected_ids if cid not in present_train
        ]
        if missing_train:
            raise ValueError(
                f"Production training requires all {len(CLASSES)} gesture classes in train split. "
                f"Missing classes: {missing_train}. "
                "Pass allow_subset_classes=True only for isolated experimental subset models."
            )
        missing_val = [
            f"{cid}:{CLASSES[cid]}" for cid in expected_ids if cid not in present_val
        ]
        if missing_val:
            raise ValueError(
                f"Production validation requires all {len(CLASSES)} gesture classes in val split. "
                f"Missing classes: {missing_val}."
            )
    else:
        if len(present_train) < 2:
            raise ValueError(
                f"Subset training requires at least 2 distinct classes, got {present_train}."
            )
        unseen_in_train = [cid for cid in present_val if cid not in present_train]
        if unseen_in_train:
            raise ValueError(
                f"Validation split contains class IDs absent from train split: {unseen_in_train}."
            )

    min_required = max(cv_folds, calibration_cv)
    counts = np.bincount(y_train, minlength=len(CLASSES))
    too_small = [
        f"{cid}:{CLASSES[cid]}({int(counts[cid])})"
        for cid in present_train
        if int(counts[cid]) < min_required
    ]
    if too_small:
        raise ValueError(
            f"Each trained class must have at least {min_required} samples "
            f"(max(cv_folds={cv_folds}, calibration_cv={calibration_cv})). "
            f"Insufficient samples in: {too_small}."
        )

    return present_train


def validate_tilt_angle(angle: Any) -> float:
    """Validate a single wrist-tilt angle (degrees) is finite and non-boolean."""
    if isinstance(angle, (bool, np.bool_)) or not isinstance(
        angle, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"Tilt angle must be a finite numeric value (degrees), got {angle!r}."
        )
    val = float(angle)
    if not math.isfinite(val):
        raise ValueError(
            f"Tilt angle must be finite (cannot be NaN or Inf), got {angle!r}."
        )
    return val


def validate_tilt_angles(raw_angles: Sequence[Any]) -> tuple[float, ...]:
    """Validate every tilt angle in a sequence is finite before augmentation."""
    if isinstance(raw_angles, (str, bytes)) or not isinstance(raw_angles, Sequence):
        raise ValueError(
            f"Tilt angles must be a sequence of finite numbers, got {raw_angles!r}."
        )
    return tuple(validate_tilt_angle(a) for a in raw_angles)


def rotate_landmarks_xy(X: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate 63D normalized landmarks in the image XY plane around Wrist (0)."""
    deg = validate_tilt_angle(angle_deg)
    if isinstance(X, np.ndarray) and np.issubdtype(X.dtype, np.complexfloating):
        raise ValueError(f"Expected real-valued feature array, got complex dtype {X.dtype}.")
    if X.ndim != 2 or X.shape[1] != FEATURE_DIM:
        raise ValueError(
            f"Expected 2D feature array with shape (N, {FEATURE_DIM}), got {X.shape}."
        )
    if len(X) == 0:
        return X.copy()
    pts = X.reshape(-1, 21, 3).astype(np.float32, copy=True)
    rad = np.deg2rad(deg)
    c = np.float32(np.cos(rad))
    s = np.float32(np.sin(rad))
    rx = pts[:, :, 0] * c - pts[:, :, 1] * s
    ry = pts[:, :, 0] * s + pts[:, :, 1] * c
    pts[:, :, 0] = rx
    pts[:, :, 1] = ry
    return pts.reshape(-1, FEATURE_DIM)


def augment_class_rotations_with_groups(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_angles: Dict[str, Sequence[float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, list[float]], Dict[str, str]]:
    """Augment specified classes with XY-plane wrist-tilt variants while tracking base group IDs.

    Every base sample receives a unique integer ``group_id`` (0..N-1) and ``is_augmented=False``.
    Every rotated copy inherits its source sample's ``group_id`` and ``is_augmented=True``.
    """
    n_base = len(X_train)
    base_groups = np.arange(n_base, dtype=np.int64)
    X_parts = [X_train]
    y_parts = [y_train]
    group_parts = [base_groups]
    aug_flag_parts = [np.zeros(n_base, dtype=bool)]
    applied_angles: Dict[str, list[float]] = {}
    skipped_reasons: Dict[str, str] = {}

    for class_name, raw_angles in class_angles.items():
        validated = validate_tilt_angles(raw_angles)
        angles = [a for a in validated if a != 0.0]
        if not angles:
            skipped_reasons[class_name] = "no_non_zero_angles"
            continue
        if class_name not in CLASSES:
            skipped_reasons[class_name] = f"unknown_class:{class_name}"
            continue
        cid = CLASSES.index(class_name)
        mask = y_train == cid
        if not np.any(mask):
            skipped_reasons[class_name] = f"no_samples_in_train:{class_name}"
            continue
        X_cls = X_train[mask]
        cls_groups = base_groups[mask]
        for deg in angles:
            X_parts.append(rotate_landmarks_xy(X_cls, deg))
            y_parts.append(np.full(len(X_cls), cid, dtype=y_train.dtype))
            group_parts.append(cls_groups)
            aug_flag_parts.append(np.ones(len(X_cls), dtype=bool))
        applied_angles[class_name] = list(angles)

    if len(X_parts) == 1:
        return X_train, y_train, base_groups, aug_flag_parts[0], applied_angles, skipped_reasons
    return (
        np.vstack(X_parts).astype(np.float32),
        np.concatenate(y_parts),
        np.concatenate(group_parts),
        np.concatenate(aug_flag_parts),
        applied_angles,
        skipped_reasons,
    )


def validate_cv_folds_no_group_leakage(
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    group_ids: np.ndarray,
    is_augmented: Optional[np.ndarray] = None,
) -> None:
    """Verify every CV fold has disjoint train/val group_ids and no augmented val rows."""
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        tr_groups = set(int(g) for g in group_ids[tr_idx].tolist())
        va_groups = set(int(g) for g in group_ids[va_idx].tolist())
        overlap = tr_groups & va_groups
        if overlap:
            raise RuntimeError(
                f"CV fold {fold_idx} group leakage detected: {len(overlap)} overlapping groups."
            )
        if is_augmented is not None and np.any(is_augmented[va_idx]):
            raise RuntimeError(
                f"CV fold {fold_idx} validation split contains augmented samples."
            )


def build_grouped_cv_splits(
    X_base: np.ndarray,
    y_base: np.ndarray,
    group_ids: np.ndarray,
    is_augmented: np.ndarray,
    *,
    cv_folds: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build StratifiedGroupKFold splits where augmented copies only appear in train folds."""
    n_base = len(X_base)
    base_groups = np.arange(n_base, dtype=np.int64)
    if len(group_ids) != len(is_augmented):
        raise ValueError("group_ids and is_augmented length mismatch.")

    splitter = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for _, base_va in splitter.split(X_base, y_base, groups=base_groups):
        val_group_mask = np.isin(group_ids, base_va)
        tr_idx = np.flatnonzero(~val_group_mask)
        va_idx = np.flatnonzero((~is_augmented) & val_group_mask)
        splits.append((tr_idx, va_idx))

    validate_cv_folds_no_group_leakage(splits, group_ids, is_augmented)
    return splits


def augment_class_rotations(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_angles: Dict[str, Sequence[float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Augment specified gesture classes with XY-plane wrist-tilt variants (train-only)."""
    X_aug, y_aug, _, _, _, _ = augment_class_rotations_with_groups(X_train, y_train, class_angles)
    return X_aug, y_aug


def augment_zoom_in_rotations(
    X_train: np.ndarray,
    y_train: np.ndarray,
    angles_deg: Sequence[float] = ZOOM_IN_TILT_AUGMENT_ANGLES,
) -> tuple[np.ndarray, np.ndarray]:
    """Augment ZOOM_IN training samples with XY-plane wrist-tilt variants (train-only)."""
    return augment_class_rotations(X_train, y_train, {"ZOOM_IN": angles_deg})


def build_svm_pipeline(
    C: float = 1.0,
    gamma: str | float = "scale",
    class_weight: str | None = None,
    seed: int = RANDOM_SEED,
    calibration_cv: int = CALIBRATION_CV_FOLDS,
) -> Pipeline:
    """Build StandardScaler -> CalibratedClassifierCV(SVC, ensemble=False) pipeline."""
    base_svc = SVC(
        kernel="rbf",
        C=C,
        gamma=gamma,
        class_weight=class_weight,
        random_state=seed,
    )
    calibrated = CalibratedClassifierCV(
        estimator=base_svc,
        method="sigmoid",
        cv=calibration_cv,
        ensemble=False,
    )
    return Pipeline(steps=[("scaler", StandardScaler()), ("svm", calibrated)])


def get_support_vector_count(pipeline: Pipeline) -> int:
    """Extract total support vectors from either CalibratedClassifierCV or SVC."""
    svm_step = pipeline.named_steps["svm"]
    if hasattr(svm_step, "n_support_"):
        return int(svm_step.n_support_.sum())
    if hasattr(svm_step, "calibrated_classifiers_") and svm_step.calibrated_classifiers_:
        inner = svm_step.calibrated_classifiers_[0].estimator
        if hasattr(inner, "n_support_"):
            return int(inner.n_support_.sum())
    return 0


def validate_param_grid(param_grid: Any, pipeline: Pipeline) -> dict | list[dict]:
    """Validate custom or default GridSearchCV parameter grid against pipeline params."""
    valid_param_names = set(pipeline.get_params().keys())

    def _validate_single_grid_dict(grid_dict: Any) -> dict:
        if not isinstance(grid_dict, dict) or not grid_dict:
            raise ValueError(
                "param_grid must be a non-empty dictionary mapping parameter names to candidate values."
            )
        normalized: dict = {}
        for key, values in grid_dict.items():
            if not isinstance(key, str) or key not in valid_param_names:
                raise ValueError(
                    f"Invalid parameter name in param_grid: {key!r}. "
                    f"Must be one of pipeline parameters (e.g., 'svm__estimator__C', "
                    f"'svm__estimator__gamma', 'svm__estimator__class_weight')."
                )
            if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple, np.ndarray)):
                raise ValueError(
                    f"Candidate values for parameter {key!r} must be a non-empty sequence, got {values!r}."
                )
            val_list = list(values)
            if not val_list:
                raise ValueError(
                    f"Candidate value list for parameter {key!r} cannot be empty."
                )
            normalized[key] = val_list
        return normalized

    if isinstance(param_grid, list):
        if not param_grid:
            raise ValueError("param_grid list cannot be empty.")
        return [_validate_single_grid_dict(item) for item in param_grid]

    return _validate_single_grid_dict(param_grid)


def verify_feature_cache_manifest(
    split_name: str,
    feat_path: Path,
    manifest_path: Path,
    split_root: Path = SPLIT_DATA_DIR,
    task_path: Path = HAND_LANDMARKER_TASK,
) -> dict:
    """Verify feature cache freshness, integrity, and provenance via extraction_manifest.json."""
    manifest_path = Path(manifest_path)
    feat_path = Path(feat_path)

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Extraction manifest not found: {manifest_path}. "
            "Cannot verify feature cache provenance (possible stale or unverified cache). "
            "Run extract_features.py before training."
        )

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt extraction manifest {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict) or split_name not in manifest:
        raise ValueError(
            f"Extraction manifest {manifest_path} has no record for split '{split_name}'. "
            "Run extract_features.py for this split first."
        )

    entry = manifest[split_name]
    if not isinstance(entry, dict) or entry.get("status") != "completed":
        status = entry.get("status") if isinstance(entry, dict) else "invalid"
        raise ValueError(
            f"Feature cache for split '{split_name}' is stale or incomplete "
            f"(manifest status={status!r}). Re-run extract_features.py cleanly."
        )

    actual_sha = compute_file_sha256(feat_path)
    if entry.get("cache_sha256") != actual_sha:
        raise ValueError(
            f"Feature cache SHA-256 mismatch for split '{split_name}' ({feat_path}): "
            "cache file was modified or comes from a different run."
        )

    current_dataset_fp = compute_split_fingerprint(split_name, split_root=split_root)
    if entry.get("dataset_fingerprint") != current_dataset_fp:
        raise ValueError(
            f"Dataset split '{split_name}' changed since feature extraction "
            "(dataset_fingerprint mismatch). Re-run extract_features.py."
        )

    current_config_fp = compute_extraction_config_fingerprint(task_path=task_path)
    if entry.get("config_fingerprint") != current_config_fp:
        raise ValueError(
            f"Extraction config or hand_landmarker.task changed since split '{split_name}' "
            "was extracted (config_fingerprint mismatch). Re-run extract_features.py."
        )

    data = np.load(feat_path, allow_pickle=False)
    for meta_key, manifest_key in (
        ("run_id", "run_id"),
        ("dataset_fingerprint", "dataset_fingerprint"),
        ("config_fingerprint", "config_fingerprint"),
    ):
        if meta_key not in data or str(data[meta_key].item()) != entry.get(manifest_key):
            raise ValueError(
                f"Embedded provenance '{meta_key}' in {feat_path} does not match {manifest_path}."
            )

    return entry


def train_and_tune(
    train_features_path: Optional[Path] = None,
    val_features_path: Optional[Path] = None,
    model_out_path: Path = BEST_MODEL_FILE,
    classes_out_path: Path = CLASSES_FILE,
    metadata_out_path: Path = METADATA_FILE,
    cv_results_out_path: Path = CV_RESULTS_FILE,
    tuning_summary_out_path: Path = TUNING_SUMMARY_FILE,
    param_grid: Optional[Dict[str, list[Any]] | list[Dict[str, list[Any]]]] = None,
    cv_folds: int = CV_FOLDS,
    calibration_cv: int = CALIBRATION_CV_FOLDS,
    seed: int = RANDOM_SEED,
    verbose: int = 1,
    allow_subset_classes: bool = False,
    manifest_path: Optional[Path] = None,
    split_root: Path = SPLIT_DATA_DIR,
    task_path: Path = HAND_LANDMARKER_TASK,
    verify_cache: Optional[bool] = None,
    zoom_in_tilt_angles: Optional[Sequence[float]] = None,
    class_tilt_angles: Optional[Dict[str, Sequence[float]]] = None,
) -> dict:
    """Run GridSearchCV on train features, refit best calibrated SVM, and persist artifacts."""
    if cv_folds < 2:
        raise ValueError(f"cv_folds must be >= 2, got {cv_folds}")
    if calibration_cv < 2:
        raise ValueError(f"calibration_cv must be >= 2, got {calibration_cv}")
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")

    pipeline = build_svm_pipeline(seed=seed, calibration_cv=calibration_cv)
    grid = validate_param_grid(
        param_grid if param_grid is not None else SVM_PARAM_GRID,
        pipeline,
    )

    model_out_path = Path(model_out_path)
    classes_out_path = Path(classes_out_path)
    metadata_out_path = Path(metadata_out_path)
    cv_results_out_path = Path(cv_results_out_path)
    tuning_summary_out_path = Path(tuning_summary_out_path)

    model_out_path.parent.mkdir(parents=True, exist_ok=True)
    cv_results_out_path.parent.mkdir(parents=True, exist_ok=True)

    X_train, y_train, subj_train = load_features("train", train_features_path)
    X_val, y_val, subj_val = load_features("val", val_features_path)

    should_verify_cache = (
        verify_cache
        if verify_cache is not None
        else (
            (train_features_path is None and val_features_path is None)
            or manifest_path is not None
        )
    )
    if should_verify_cache:
        resolved_manifest = (
            Path(manifest_path) if manifest_path is not None else EXTRACTION_MANIFEST_FILE
        )
        tr_entry = verify_feature_cache_manifest(
            "train",
            train_features_path if train_features_path is not None else FEATURES_FILES["train"],
            resolved_manifest,
            split_root=split_root,
            task_path=task_path,
        )
        va_entry = verify_feature_cache_manifest(
            "val",
            val_features_path if val_features_path is not None else FEATURES_FILES["val"],
            resolved_manifest,
            split_root=split_root,
            task_path=task_path,
        )
        if tr_entry.get("config_fingerprint") != va_entry.get("config_fingerprint"):
            raise ValueError(
                "Train and val feature caches were extracted with different configs."
            )

    trained_class_ids = validate_training_class_coverage(
        y_train,
        y_val,
        cv_folds=cv_folds,
        calibration_cv=calibration_cv,
        allow_subset_classes=allow_subset_classes,
    )
    trained_class_names = [CLASSES[cid] for cid in trained_class_ids]

    if class_tilt_angles is not None:
        effective_class_angles: Dict[str, list[float]] = {
            cname: [a for a in validate_tilt_angles(angs) if a != 0.0]
            for cname, angs in class_tilt_angles.items()
        }
    elif zoom_in_tilt_angles is not None:
        effective_class_angles = {
            "ZOOM_IN": [a for a in validate_tilt_angles(zoom_in_tilt_angles) if a != 0.0]
        }
    elif train_features_path is None:
        effective_class_angles = {
            "CLICK": list(CLICK_TILT_AUGMENT_ANGLES),
            "ZOOM_IN": list(ZOOM_IN_TILT_AUGMENT_ANGLES),
            "ZOOM_OUT": list(ZOOM_OUT_TILT_AUGMENT_ANGLES),
        }
    else:
        effective_class_angles = {}

    base_train_samples = int(X_train.shape[0])
    X_base, y_base = X_train, y_train
    applied_class_angles: Dict[str, list[float]] = {}
    aug_skip_reasons: Dict[str, str] = {}

    if effective_class_angles and allow_subset_classes:
        aug_skip_reasons = {
            cname: "skipped_in_subset_mode" for cname in effective_class_angles
        }
        group_ids = np.arange(base_train_samples, dtype=np.int64)
        is_augmented = np.zeros(base_train_samples, dtype=bool)
    elif effective_class_angles:
        (
            X_train,
            y_train,
            group_ids,
            is_augmented,
            applied_class_angles,
            aug_skip_reasons,
        ) = augment_class_rotations_with_groups(
            X_base, y_base, class_angles=effective_class_angles
        )
    else:
        group_ids = np.arange(base_train_samples, dtype=np.int64)
        is_augmented = np.zeros(base_train_samples, dtype=bool)

    print(
        f"Loaded Train: X={X_train.shape} (base={base_train_samples}, "
        f"applied_class_tilt_angles={applied_class_angles}, "
        f"skipped={aug_skip_reasons}), "
        f"subjects={sorted(set(subj_train.tolist()))}"
    )
    print(f"Loaded Val  : X={X_val.shape}, subjects={sorted(set(subj_val.tolist()))}")

    cv = build_grouped_cv_splits(
        X_base,
        y_base,
        group_ids,
        is_augmented,
        cv_folds=cv_folds,
        seed=seed,
    )

    print("\nStarting GridSearchCV (scoring='f1_macro', StratifiedGroupKFold by base_sample_id)...")
    print(f"Parameter grid: {grid}")

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        verbose=verbose,
        refit=False,
        return_train_score=True,
    )

    t0 = time.perf_counter()
    # LIBSVM releases the GIL; threading avoids Windows loky IPC stalls on large grids.
    with joblib.parallel_backend("threading"):
        grid_search.fit(X_train, y_train)
    cv_duration = time.perf_counter() - t0

    best_params = dict(grid_search.best_params_)
    best_pipeline = build_svm_pipeline(seed=seed, calibration_cv=calibration_cv)
    best_pipeline.set_params(**best_params)

    effective_svc = best_pipeline.named_steps["svm"].estimator
    effective_best_params = {
        "C": effective_svc.C,
        "gamma": effective_svc.gamma,
        "class_weight": effective_svc.class_weight,
    }

    t_fit = time.perf_counter()
    best_pipeline.fit(X_train, y_train)
    final_fit_duration = time.perf_counter() - t_fit

    # Verify post-fit model & label consistency
    fitted_class_ids = [int(cid) for cid in best_pipeline.classes_]
    if fitted_class_ids != trained_class_ids:
        raise RuntimeError(
            f"Fitted model classes_ {fitted_class_ids} do not match expected {trained_class_ids}."
        )
    if not allow_subset_classes and fitted_class_ids != list(range(len(CLASSES))):
        raise RuntimeError(
            f"Production model missing classes after fit: {fitted_class_ids}."
        )

    y_val_pred = best_pipeline.predict(X_val)
    val_acc = float(accuracy_score(y_val, y_val_pred))
    val_macro_f1 = float(f1_score(y_val, y_val_pred, average="macro", zero_division=0))
    val_weighted_f1 = float(f1_score(y_val, y_val_pred, average="weighted", zero_division=0))

    print("\n=== BEST CONFIGURATION ===")
    print(f"Best Params      : {best_params}")
    print(f"CV Best Macro-F1 : {grid_search.best_score_:.4f}")
    print(f"GridSearch Time  : {cv_duration:.2f}s")
    print(f"Final Fit Time   : {final_fit_duration:.4f}s")
    print(f"Validation Acc   : {val_acc:.4f}")
    print(f"Validation MacF1 : {val_macro_f1:.4f}")
    print(f"Validation WtdF1 : {val_weighted_f1:.4f}")
    print("\nValidation Classification Report:")
    print(
        classification_report(
            y_val,
            y_val_pred,
            labels=list(range(len(CLASSES))),
            target_names=CLASSES,
            digits=4,
            zero_division=0,
        )
    )

    cv_df = pd.DataFrame(grid_search.cv_results_).sort_values(by="rank_test_score")
    cv_df.to_csv(cv_results_out_path, index=False)

    joblib.dump(best_pipeline, model_out_path)
    with open(classes_out_path, "w", encoding="utf-8") as f:
        json.dump(CLASSES, f, indent=2)

    model_size_bytes = model_out_path.stat().st_size

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": (
            f"Pipeline(StandardScaler -> CalibratedClassifierCV"
            f"[SVC(kernel='rbf'), method='sigmoid', cv={calibration_cv}, ensemble=False])"
        ),
        "feature_dim": int(X_train.shape[1]),
        "num_classes": len(fitted_class_ids),
        "classes": list(CLASSES),
        "trained_class_ids": fitted_class_ids,
        "trained_classes": trained_class_names,
        "subset_mode": bool(allow_subset_classes),
        "random_seed": seed,
        "base_train_samples": base_train_samples,
        "train_samples": int(X_train.shape[0]),
        "augmentation_applied": bool(applied_class_angles),
        "augmentation_skip_reasons": aug_skip_reasons,
        "zoom_in_tilt_augment_angles": list(applied_class_angles.get("ZOOM_IN", [])),
        "class_tilt_augment_angles": applied_class_angles,
        "cv_strategy": "StratifiedGroupKFold(base_sample_id, augment_in_train_fold_only=True)",
        "val_samples": int(X_val.shape[0]),
        "train_subjects": sorted(set(subj_train.tolist())),
        "val_subjects": sorted(set(subj_val.tolist())),
        "best_params": effective_best_params,
        "grid_best_params": best_params,
        "cv_folds": cv_folds,
        "calibration_cv_folds": calibration_cv,
        "cv_best_macro_f1": round(float(grid_search.best_score_), 6),
        "grid_search_duration_seconds": round(cv_duration, 4),
        "final_train_duration_seconds": round(final_fit_duration, 4),
        "val_accuracy": round(val_acc, 6),
        "val_macro_f1": round(val_macro_f1, 6),
        "val_weighted_f1": round(val_weighted_f1, 6),
        "model_size_bytes": int(model_size_bytes),
        "model_size_mb": round(model_size_bytes / (1024 * 1024), 4),
        "n_support_vectors_total": get_support_vector_count(best_pipeline),
        "sklearn_version": sklearn.__version__,
    }

    with open(metadata_out_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    param_cols = sorted(c for c in cv_df.columns if c.startswith("param_"))
    top_cols = [
        "rank_test_score",
        *param_cols,
        "mean_test_score",
        "std_test_score",
        "mean_train_score",
        "mean_fit_time",
    ]
    available_cols = [c for c in top_cols if c in cv_df.columns]
    top10 = cv_df[available_cols].head(10).to_dict(orient="records")
    with open(tuning_summary_out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_params": metadata["best_params"],
                "grid_best_params": metadata["grid_best_params"],
                "cv_best_macro_f1": metadata["cv_best_macro_f1"],
                "total_candidates": len(cv_df),
                "top_10_candidates": top10,
            },
            f,
            indent=2,
        )

    print(f"\nSaved model bundle -> {model_out_path} ({metadata['model_size_mb']:.3f} MB)")
    print(f"Saved metadata     -> {metadata_out_path}")
    print(f"Saved CV results   -> {cv_results_out_path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and tune RBF-kernel SVM pipeline on extracted features."
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=CV_FOLDS,
        help="Number of StratifiedKFold splits for GridSearchCV.",
    )
    parser.add_argument(
        "--calibration-cv",
        type=int,
        default=CALIBRATION_CV_FOLDS,
        help="Number of CV folds inside CalibratedClassifierCV.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for reproducibility.",
    )
    args = parser.parse_args()
    if args.cv_folds < 2:
        parser.error(f"--cv-folds must be >= 2, got {args.cv_folds}")
    if args.calibration_cv < 2:
        parser.error(f"--calibration-cv must be >= 2, got {args.calibration_cv}")
    if args.seed < 0:
        parser.error(f"--seed must be >= 0, got {args.seed}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_and_tune(
        cv_folds=args.cv_folds,
        calibration_cv=args.calibration_cv,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
