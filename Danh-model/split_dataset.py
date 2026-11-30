"""Reproducible, Windows-safe dataset splitter matching the 11-class repository contract.

Preserves the established subject-isolated split policy:
- Subjects A, B, C -> merged per gesture, shuffled with seed=42, 85% Train / 15% Val.
- Subject D -> 100% isolated Test set.
- Output files carry ``<member>__<original_filename>`` prefixes.
- Existing non-empty output directories are never overwritten (clean exit code 2).
- Importing this module performs zero filesystem I/O or console output.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import CLASSES, DATA_DIR, IMAGE_EXTENSIONS, RANDOM_SEED

DEFAULT_RAW_DIR = DATA_DIR / "raw"
DEFAULT_OUTPUT_DIR = DATA_DIR / "split"

TRAIN_MEMBERS: Tuple[str, ...] = ("A", "B", "C")
TEST_MEMBER: str = "D"
TRAIN_RATIO: float = 0.85
VAL_RATIO: float = 0.15
EXPECTED_CLASSES: int = len(CLASSES)


def _configure_safe_stdio() -> None:
    """Configure stdout/stderr cleanly on Windows cp1252 consoles without env vars."""
    for stream in (sys.stdout, sys.stderr):
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        encoding = (getattr(stream, "encoding", None) or "").lower()
        try:
            if not encoding.startswith("utf"):
                stream.reconfigure(encoding="utf-8", errors="replace")
            else:
                stream.reconfigure(errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def _safe_print(text: str = "") -> None:
    """Print ``text`` safely even if stdout encoding cannot represent all characters."""
    try:
        print(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        safe_text = text.encode(enc, errors="replace").decode(enc, errors="replace")
        print(safe_text)


def _list_images(folder: Path) -> List[Path]:
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def validate_split_config(train_members: Sequence[str], test_member: str) -> None:
    """Validate train/test member configuration to prevent silent overlap or duplication."""
    if not train_members:
        raise ValueError("train_members không được rỗng.")
    for member in train_members:
        if not isinstance(member, str) or not member.strip():
            raise ValueError(f"Tên thành viên trong train_members không hợp lệ: {member!r}")
    if len(set(train_members)) != len(train_members):
        raise ValueError(f"train_members chứa thành viên bị trùng: {list(train_members)}")
    if not isinstance(test_member, str) or not test_member.strip():
        raise ValueError(f"test_member không hợp lệ: {test_member!r}")
    if test_member in train_members:
        raise ValueError(
            f"test_member ({test_member!r}) không được trùng với train_members ({list(train_members)}) "
            "để tránh rò rỉ dữ liệu."
        )


def validate_and_plan_split(
    raw_dir: Path,
    output_dir: Path,
    *,
    train_members: Sequence[str] = TRAIN_MEMBERS,
    test_member: str = TEST_MEMBER,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    seed: int = RANDOM_SEED,
    expected_classes: int = EXPECTED_CLASSES,
) -> Tuple[List[str], Dict[str, Dict[str, List[Tuple[str, Path]]]]]:
    """Validate inputs and compute the full split plan BEFORE creating any output dirs."""
    raw_root = Path(raw_dir)
    out_root = Path(output_dir)

    validate_split_config(train_members, test_member)

    if not raw_root.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu gốc: {raw_root}")

    if abs(train_ratio + val_ratio - 1.0) > 1e-9 or not (0.0 < train_ratio < 1.0):
        raise ValueError(
            f"TRAIN_RATIO ({train_ratio}) + VAL_RATIO ({val_ratio}) phải bằng 1.0 và nằm trong (0, 1)."
        )

    all_members = list(train_members) + [test_member]
    for member in all_members:
        member_dir = raw_root / member
        if not member_dir.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục thành viên: {member_dir}")

    ref_dir = raw_root / train_members[0]
    labels = sorted(folder.name for folder in ref_dir.iterdir() if folder.is_dir())
    if len(labels) != expected_classes:
        raise ValueError(
            f"Yêu cầu {expected_classes} gesture, nhưng tìm thấy {len(labels)} gesture: {labels}"
        )

    if sorted(CLASSES) != labels and expected_classes == len(CLASSES):
        raise ValueError(
            f"Danh sách gesture {labels} không khớp hợp đồng {len(CLASSES)} lớp {sorted(CLASSES)}."
        )

    for member in all_members:
        member_dir = raw_root / member
        member_labels = sorted(folder.name for folder in member_dir.iterdir() if folder.is_dir())
        if member_labels != labels:
            raise ValueError(
                f"Thư mục gesture của {member} không đồng nhất. Đang có: {member_labels}; yêu cầu: {labels}"
            )

    if out_root.exists():
        existing_files = [path for path in out_root.rglob("*") if path.is_file()]
        if existing_files:
            raise FileExistsError(
                f"{out_root} đã có {len(existing_files)} file! "
                "Từ chối ghi đè — hãy xóa hoặc chọn thư mục split mới trước khi chạy lại."
            )

    rng = random.Random(seed)
    plan: Dict[str, Dict[str, List[Tuple[str, Path]]]] = {}

    for label in labels:
        combined: List[Tuple[str, Path]] = []
        for member in train_members:
            for image_path in _list_images(raw_root / member / label):
                combined.append((member, image_path))

        if len(combined) < 2:
            raise ValueError(f"Không đủ ảnh (tối thiểu 2 từ A/B/C) để chia Train/Val cho {label}")

        rng.shuffle(combined)
        train_count = max(1, min(round(len(combined) * train_ratio), len(combined) - 1))
        train_items = combined[:train_count]
        val_items = combined[train_count:]
        test_items = [(test_member, p) for p in _list_images(raw_root / test_member / label)]
        if len(test_items) < 1:
            raise ValueError(
                f"Không đủ ảnh Test (tối thiểu 1 từ {test_member}) cho {label}"
            )

        plan[label] = {
            "train": train_items,
            "val": val_items,
            "test": test_items,
        }

    return labels, plan


def split_dataset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    train_members: Sequence[str] = TRAIN_MEMBERS,
    test_member: str = TEST_MEMBER,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    seed: int = RANDOM_SEED,
    expected_classes: int = EXPECTED_CLASSES,
    verbose: bool = True,
) -> dict:
    """Validate dataset, create split directories atomically after checks, and copy files."""
    labels, plan = validate_and_plan_split(
        raw_dir=Path(raw_dir),
        output_dir=Path(output_dir),
        train_members=train_members,
        test_member=test_member,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
        expected_classes=expected_classes,
    )

    out_root = Path(output_dir)
    if verbose:
        _safe_print(f"Đã xác nhận {len(labels)} gesture:")
        for label in labels:
            _safe_print(f" - {label}")
        _safe_print("\n========== SPLITTING DATASET ==========")

    out_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = out_root.parent / f".tmp_split_{out_root.name}_{uuid.uuid4().hex[:8]}"
    summary = defaultdict(dict)
    total_train = 0
    total_val = 0
    total_test = 0

    try:
        for split_name in ("train", "val", "test"):
            for label in labels:
                (staging_root / split_name / label).mkdir(parents=True, exist_ok=True)

        for label in labels:
            splits_for_label = plan[label]
            if verbose:
                _safe_print(f"\nProcessing: {label}")
                counts_by_member: Dict[str, int] = defaultdict(int)
                for m, _ in splits_for_label["train"] + splits_for_label["val"]:
                    counts_by_member[m] += 1
                for m in train_members:
                    _safe_print(f"  {m}: {counts_by_member[m]} ảnh")

            for split_name in ("train", "val", "test"):
                for member, image_path in splits_for_label[split_name]:
                    dest = staging_root / split_name / label / f"{member}__{image_path.name}"
                    shutil.copy2(image_path, dest)

            tr_n = len(splits_for_label["train"])
            va_n = len(splits_for_label["val"])
            te_n = len(splits_for_label["test"])
            summary[label] = {"train": tr_n, "val": va_n, "test": te_n}
            total_train += tr_n
            total_val += va_n
            total_test += te_n

            if verbose:
                _safe_print(f"  Train      : {tr_n}")
                _safe_print(f"  Validation : {va_n}")
                _safe_print(f"  Test       : {te_n}")

        if out_root.exists():
            # validate_and_plan_split already ensured out_root contains zero files.
            shutil.rmtree(out_root)
        os.replace(staging_root, out_root)
    except BaseException:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise

    total_all = total_train + total_val + total_test
    if verbose:
        _safe_print("\n" + "=" * 70)
        _safe_print("             DATASET SPLITTING REPORT")
        _safe_print("=" * 70)
        _safe_print(f"{'GESTURE':<22}{'TRAIN':>10}{'VAL':>10}{'TEST':>10}{'TOTAL':>10}")
        _safe_print("-" * 70)
        for label in labels:
            res = summary[label]
            _safe_print(
                f"{label:<22}{res['train']:>10}{res['val']:>10}{res['test']:>10}{sum(res.values()):>10}"
            )
        _safe_print("-" * 70)
        _safe_print(f"{'TOTAL':<22}{total_train:>10}{total_val:>10}{total_test:>10}{total_all:>10}")
        if total_all:
            _safe_print("\nACTUAL DATASET RATIOS")
            _safe_print(f"Train      : {total_train / total_all * 100:.2f}%")
            _safe_print(f"Validation : {total_val / total_all * 100:.2f}%")
            _safe_print(f"Test       : {total_test / total_all * 100:.2f}%")
        _safe_print(f"\nOUTPUT DIRECTORY: {out_root.resolve()}")
        _safe_print("Hoàn thành! Ảnh gốc trong raw vẫn được giữ nguyên.")

    return {
        "labels": labels,
        "summary": dict(summary),
        "totals": {
            "train": total_train,
            "val": total_val,
            "test": total_test,
            "total": total_all,
        },
        "output_dir": str(out_root),
    }


def main(argv: Optional[list[str]] = None) -> int:
    _configure_safe_stdio()
    parser = argparse.ArgumentParser(
        description="Split member-organized dataset (A/B/C -> 85/15 Train/Val, D -> Test)."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Input raw dataset root (default: data/raw).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output split directory (default: data/split).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for Train/Val shuffling (default: 42).",
    )
    args = parser.parse_args(argv)

    try:
        split_dataset(
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            seed=args.seed,
            verbose=True,
        )
    except (FileExistsError, FileNotFoundError, ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
