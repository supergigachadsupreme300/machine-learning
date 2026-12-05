"""Evaluate trained SVM model on Validation or held-out Test split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional, cast, cast

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import (
    BEST_MODEL_FILE,
    CLASSES,
    CLASSES_FILE,
    FEATURE_DIM,
    FEATURES_FILES,
    METADATA_FILE,
    REPORTS_DIR,
)
from predict import (
    _load_and_validate_classes,
    _validate_metadata_if_present,
    _validate_pipeline,
)


def benchmark_svm_latency(model, X: np.ndarray, num_runs: int = 500) -> dict:
    """Measure single-sample SVM inference latency (excluding MediaPipe)."""
    if len(X) == 0:
        return {}

    latencies_ms = []
    # Warm-up
    for i in range(min(10, len(X))):
        _ = model.predict_proba(X[i : i + 1])

    for i in range(num_runs):
        sample = X[i % len(X) : (i % len(X)) + 1]
        t0 = time.perf_counter()
        _ = model.predict_proba(sample)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "num_runs": num_runs,
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
    }


def save_confusion_matrix_plot(
    cm: np.ndarray, classes: list[str], title: str, out_path: Path
) -> None:
    """Plot and save confusion matrix with counts and row-normalized heatmap."""
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall (Row Normalized)")

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            pct = cm_norm[i, j] * 100.0
            text_color = "white" if cm_norm[i, j] > thresh else "black"
            label_text = f"{count}\n({pct:.0f}%)" if count > 0 else "0"
            ax.text(
                j,
                i,
                label_text,
                ha="center",
                va="center",
                color=text_color,
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def load_and_validate_split_features(
    feat_path: Path, split_name: str, num_classes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load .npz split features and validate non-empty, shape, finiteness, and label alignment."""
    if not feat_path.is_file():
        raise FileNotFoundError(f"Features file not found: {feat_path}")

    data = np.load(feat_path, allow_pickle=False)
    for required_key in ("X", "y", "subjects"):
        if required_key not in data:
            raise ValueError(
                f"Split '{split_name}' feature archive {feat_path} is missing key '{required_key}'."
            )

    X = data["X"]
    y_true = data["y"]
    subjects = data["subjects"]

    if X.ndim != 2:
        raise ValueError(
            f"Split '{split_name}' features X must be a 2D array, got shape {X.shape}."
        )
    if np.issubdtype(X.dtype, np.complexfloating):
        raise ValueError(
            f"Split '{split_name}' features X must be real-valued, got complex dtype {X.dtype}."
        )
    if X.shape[0] == 0 or y_true.shape[0] == 0:
        raise ValueError(
            f"Cannot evaluate empty split '{split_name}': X has {X.shape[0]} samples "
            f"and y has {y_true.shape[0]} labels."
        )
    if X.shape[0] != y_true.shape[0]:
        raise ValueError(
            f"Sample count mismatch in split '{split_name}': "
            f"X has {X.shape[0]} samples but y has {y_true.shape[0]} labels."
        )
    if subjects.shape[0] != X.shape[0]:
        raise ValueError(
            f"Subject metadata mismatch in split '{split_name}': "
            f"X has {X.shape[0]} samples but subjects has {subjects.shape[0]} entries."
        )
    if X.shape[1] != FEATURE_DIM:
        raise ValueError(
            f"Feature dimension mismatch in split '{split_name}': "
            f"expected {FEATURE_DIM}, got {X.shape[1]}."
        )
    if not np.all(np.isfinite(X)):
        raise ValueError(f"Split '{split_name}' features X contain NaN or Inf values.")

    if y_true.ndim != 1 or not np.issubdtype(y_true.dtype, np.integer):
        raise ValueError(
            f"Split '{split_name}' labels y must be a 1D integer array, "
            f"got shape={y_true.shape}, dtype={y_true.dtype}."
        )
    if int(np.min(y_true)) < 0 or int(np.max(y_true)) >= num_classes:
        raise ValueError(
            f"Split '{split_name}' contains out-of-range label IDs "
            f"(min={int(np.min(y_true))}, max={int(np.max(y_true))}, valid=[0, {num_classes - 1}])."
        )

    return X, y_true, subjects


def evaluate_split(
    split_name: str,
    model_path: Path = BEST_MODEL_FILE,
    feat_path: Optional[Path] = None,
    classes_path: Path = CLASSES_FILE,
    metadata_path: Optional[Path] = None,
    reports_dir: Path = REPORTS_DIR,
    latency_runs: int = 500,
    require_metadata: bool = True,
    allow_version_mismatch: bool = False,
) -> dict:
    """Evaluate a trained model on a validated feature split and write evaluation outputs."""
    model_path = Path(model_path)
    classes_path = Path(classes_path)
    reports_dir = Path(reports_dir)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. Run train.py first."
        )

    classes = _load_and_validate_classes(classes_path)
    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model artifact {model_path}: {exc}") from exc

    _validate_pipeline(model, classes)

    resolved_meta = (
        Path(metadata_path)
        if metadata_path is not None
        else (METADATA_FILE if model_path == BEST_MODEL_FILE else model_path.parent / "metadata.json")
    )
    _validate_metadata_if_present(
        resolved_meta,
        classes,
        require_exists=require_metadata,
        allow_version_mismatch=allow_version_mismatch,
    )

    resolved_feat_path = Path(feat_path) if feat_path is not None else FEATURES_FILES[split_name]
    X, y_true, subjects = load_and_validate_split_features(
        resolved_feat_path, split_name, len(classes)
    )

    reports_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    y_pred = model.predict(X)
    batch_infer_s = time.perf_counter() - t0

    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_p = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_r = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    all_label_ids = list(range(len(classes)))
    cls_report_dict = classification_report(
        y_true,
        y_pred,
        labels=all_label_ids,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    cls_report_str = cast(
        str,
        classification_report(
            y_true,
            y_pred,
            labels=all_label_ids,
            target_names=classes,
            digits=4,
            zero_division=0,
        ),
    )
    cm = confusion_matrix(y_true, y_pred, labels=all_label_ids)

    latency_stats = benchmark_svm_latency(model, X, num_runs=latency_runs)
    model_size_bytes = model_path.stat().st_size

    metrics = {
        "split": split_name,
        "subjects": sorted(set(subjects.tolist())),
        "num_samples": int(len(y_true)),
        "accuracy": round(acc, 6),
        "macro_precision": round(macro_p, 6),
        "macro_recall": round(macro_r, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_precision": round(weighted_p, 6),
        "weighted_recall": round(weighted_r, 6),
        "weighted_f1": round(weighted_f1, 6),
        "batch_inference_seconds": round(batch_infer_s, 6),
        "svm_single_sample_latency": latency_stats,
        "model_size_bytes": int(model_size_bytes),
        "model_size_mb": round(model_size_bytes / (1024 * 1024), 4),
        "per_class_report": cls_report_dict,
        "confusion_matrix": cm.tolist(),
    }

    metrics_file = reports_dir / f"evaluation_{split_name}.json"
    report_txt_file = reports_dir / f"classification_report_{split_name}.txt"
    cm_img_file = reports_dir / f"confusion_matrix_{split_name}.png"

    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(report_txt_file, "w", encoding="utf-8") as f:
        f.write(f"=== EVALUATION REPORT ({split_name.upper()}) ===\n")
        f.write(f"Samples          : {len(y_true)} (subjects={metrics['subjects']})\n")
        f.write(f"Accuracy         : {acc:.4f}\n")
        f.write(f"Macro Precision  : {macro_p:.4f}\n")
        f.write(f"Macro Recall     : {macro_r:.4f}\n")
        f.write(f"Macro F1         : {macro_f1:.4f}\n")
        f.write(f"Weighted F1      : {weighted_f1:.4f}\n")
        f.write(f"SVM p50 Latency  : {latency_stats.get('p50_ms')} ms\n")
        f.write(f"Model Size       : {metrics['model_size_mb']:.3f} MB\n\n")
        f.write(cls_report_str)

    save_confusion_matrix_plot(
        cm,
        classes,
        title=(
            f"SVM RBF Confusion Matrix ({split_name.upper()}, "
            f"Acc={acc:.2%}, Macro-F1={macro_f1:.2%})"
        ),
        out_path=cm_img_file,
    )

    print(f"\n=== EVALUATION ({split_name.upper()}) ===")
    print(f"Samples         : {len(y_true)} | Subjects: {metrics['subjects']}")
    print(f"Accuracy        : {acc:.4f}")
    print(f"Macro F1        : {macro_f1:.4f}")
    print(f"Weighted F1     : {weighted_f1:.4f}")
    print(f"SVM Latency p50 : {latency_stats.get('p50_ms')} ms (p95: {latency_stats.get('p95_ms')} ms)")
    print(f"Model Size      : {metrics['model_size_mb']:.3f} MB")
    print("\n" + cls_report_str)
    print(f"Saved metrics -> {metrics_file}")
    print(f"Saved report  -> {report_txt_file}")
    print(f"Saved plot    -> {cm_img_file}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved SVM model on a chosen split."
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="Target split to evaluate ('val' or 'test').",
    )
    args = parser.parse_args()
    evaluate_split(args.split)


if __name__ == "__main__":
    main()
