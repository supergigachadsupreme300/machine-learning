"""Dataset loader, integrity checks, and Unicode-safe image reading."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from config import (
    CLASSES,
    FEATURE_DIM,
    HAND_LANDMARKER_TASK,
    IMAGE_EXTENSIONS,
    MIN_HAND_DETECTION_CONFIDENCE,
    MIN_HAND_PRESENCE_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    SPLIT_DATA_DIR,
)


class CorruptImageError(ValueError):
    """Raised when an image file exists and is readable but cannot be decoded."""


def read_image_bgr(image_path: Path) -> np.ndarray:
    """Read an image into BGR format, safely supporting Unicode/Windows paths.

    Distinguishes missing/unreadable files (FileNotFoundError / OSError) from
    corrupt or empty image files (CorruptImageError).
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Expected image file, got directory: {path}")

    raw_bytes = path.read_bytes()
    if not raw_bytes:
        raise CorruptImageError(f"Empty image file (0 bytes): {path}")

    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise CorruptImageError(f"Failed to decode image (corrupt or unsupported): {path}")
    return bgr


@dataclass(frozen=True)
class ImageSample:
    path: Path
    label: str
    label_id: int
    split: str
    subject_id: str


@dataclass
class DatasetIntegrityReport:
    split: str
    split_dir: Path
    total_images: int = 0
    per_class_counts: Dict[str, int] = field(default_factory=dict)
    missing_classes: List[str] = field(default_factory=list)
    empty_classes: List[str] = field(default_factory=list)
    extra_classes: List[str] = field(default_factory=list)
    unexpected_root_files: List[str] = field(default_factory=list)
    non_image_files: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return (
            not self.missing_classes
            and not self.empty_classes
            and not self.extra_classes
            and not self.unexpected_root_files
            and not self.non_image_files
            and self.total_images > 0
        )


def parse_subject_id(filename: str) -> str:
    """Extract participant prefix (e.g., 'A' from 'A__img.jpg')."""
    if "__" in filename:
        return filename.split("__", 1)[0]
    return "UNKNOWN"


def validate_split_integrity(
    split_name: str,
    split_root: Path = SPLIT_DATA_DIR,
    strict: bool = True,
) -> DatasetIntegrityReport:
    """Validate structure and class completeness of a dataset split directory."""
    if split_name not in {"train", "val", "test"}:
        raise ValueError(f"Invalid split_name: {split_name!r}")

    split_dir = Path(split_root) / split_name
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    report = DatasetIntegrityReport(split=split_name, split_dir=split_dir)
    expected_set = set(CLASSES)

    for entry in sorted(split_dir.iterdir(), key=lambda p: p.name):
        if entry.is_dir():
            if entry.name not in expected_set:
                report.extra_classes.append(entry.name)
        elif entry.is_file():
            report.unexpected_root_files.append(entry.name)
        else:
            report.unexpected_root_files.append(entry.name)

    for class_name in CLASSES:
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            report.missing_classes.append(class_name)
            report.per_class_counts[class_name] = 0
            continue

        valid_count = 0
        for item in sorted(class_dir.iterdir(), key=lambda p: p.name):
            if not item.is_file() or item.suffix.lower() not in IMAGE_EXTENSIONS:
                report.non_image_files.append(str(item))
            else:
                valid_count += 1

        report.per_class_counts[class_name] = valid_count
        report.total_images += valid_count
        if valid_count == 0:
            report.empty_classes.append(class_name)

    if strict and not report.is_valid:
        problems = []
        if report.missing_classes:
            problems.append(f"missing classes: {report.missing_classes}")
        if report.empty_classes:
            problems.append(f"empty classes: {report.empty_classes}")
        if report.extra_classes:
            problems.append(f"unexpected extra classes: {report.extra_classes}")
        if report.unexpected_root_files:
            problems.append(f"unexpected files in split root: {report.unexpected_root_files}")
        if report.non_image_files:
            problems.append(
                f"invalid/non-image entries ({len(report.non_image_files)}): "
                f"{report.non_image_files[:5]}"
            )
        if report.total_images == 0:
            problems.append("no valid images found")
        raise ValueError(
            f"Dataset integrity check failed for split '{split_name}' at {split_dir}: "
            + "; ".join(problems)
        )

    return report


def load_split_samples(
    split_name: str,
    split_root: Path = SPLIT_DATA_DIR,
    strict: bool = True,
) -> List[ImageSample]:
    """Load sorted image samples for a split ('train', 'val', or 'test')."""
    report = validate_split_integrity(split_name, split_root=split_root, strict=strict)
    split_dir = report.split_dir

    samples: List[ImageSample] = []
    for label_id, class_name in enumerate(CLASSES):
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            continue

        files = sorted(
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in files:
            samples.append(
                ImageSample(
                    path=img_path,
                    label=class_name,
                    label_id=label_id,
                    split=split_name,
                    subject_id=parse_subject_id(img_path.name),
                )
            )

    return samples


def compute_file_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_split_fingerprint(
    split_name: str, split_root: Path = SPLIT_DATA_DIR
) -> str:
    """Compute deterministic fingerprint over sorted image paths, sizes, and mtimes."""
    split_dir = Path(split_root) / split_name
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    entries = []
    for class_name in CLASSES:
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            entries.append(f"MISSING:{class_name}")
            continue
        files = sorted(
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for p in files:
            st = p.stat()
            entries.append(f"{class_name}/{p.name}:{st.st_size}:{st.st_mtime_ns}")

    payload = "\n".join(entries).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_extraction_config_fingerprint(
    task_path: Path = HAND_LANDMARKER_TASK,
    min_detection_confidence: float = MIN_HAND_DETECTION_CONFIDENCE,
) -> str:
    """Compute fingerprint covering classes, feature dim, thresholds, and landmarker task."""
    task_p = Path(task_path)
    task_stat = (
        f"{task_p.stat().st_size}:{task_p.stat().st_mtime_ns}"
        if task_p.is_file()
        else "MISSING"
    )
    payload = json.dumps(
        {
            "classes": list(CLASSES),
            "feature_dim": FEATURE_DIM,
            "min_detection_confidence": float(min_detection_confidence),
            "min_presence_confidence": float(MIN_HAND_PRESENCE_CONFIDENCE),
            "min_tracking_confidence": float(MIN_TRACKING_CONFIDENCE),
            "task_stat": task_stat,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
