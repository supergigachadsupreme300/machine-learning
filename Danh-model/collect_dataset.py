"""Member-scoped dataset collector aligned with the 11-class repository contract.

Safely importable with zero side effects: importing this module never creates
directories, initializes a webcam, or starts a capture loop. All filesystem
and camera operations happen only inside explicit functions or ``main()``.
"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import CLASSES, DATA_DIR, IMAGE_EXTENSIONS

VALID_MEMBERS = ("A", "B", "C", "D")
DATASET_LABELS = tuple(CLASSES)
NEUTRAL_LABEL = "NEUTRAL"
DEFAULT_RAW_DIR = DATA_DIR / "raw"
DEFAULT_NEUTRAL_DIR = DATA_DIR / "neutral"

KEY_MAP = {
    ord("u"): "MOUSE_UP",
    ord("d"): "MOUSE_DOWN",
    ord("l"): "MOUSE_LEFT",
    ord("r"): "MOUSE_RIGHT",
    ord("i"): "SCROLL_UP",
    ord("k"): "SCROLL_DOWN",
    ord("j"): "SCROLL_LEFT",
    ord("h"): "SCROLL_RIGHT",
    ord("o"): "CLICK",
    ord("p"): "RIGHT_CLICK",
    ord("z"): "ZOOM_IN",
    ord("x"): "ZOOM_OUT",
}


def _configure_safe_stdio() -> None:
    """Safely configure stdout/stderr to avoid UnicodeEncodeError on Windows cp1252."""
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        reconfigure: Any = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        encoding = (getattr(stream, "encoding", None) or "").lower()
        try:
            if not encoding.startswith("utf"):
                reconfigure(encoding="utf-8", errors="replace")
            else:
                reconfigure(errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def normalize_member(member: str) -> str:
    """Validate and normalize member identifier to A, B, C, or D."""
    if not isinstance(member, str):
        raise ValueError(f"member must be a string in {VALID_MEMBERS}, got {member!r}")
    normalized = member.strip().upper()
    if normalized not in VALID_MEMBERS:
        raise ValueError(f"member must be one of {VALID_MEMBERS}, got {member!r}")
    return normalized


def normalize_label(label: str, *, include_neutral: bool = False) -> str:
    """Validate gesture label against the configured dataset classes (or optional NEUTRAL)."""
    if not isinstance(label, str):
        raise ValueError(f"label must be a string, got {label!r}")
    normalized = label.strip().upper()
    if normalized == NEUTRAL_LABEL:
        if not include_neutral:
            raise ValueError(
                f"NEUTRAL is not part of the {len(DATASET_LABELS)} dataset gesture classes; "
                "pass --include-neutral to save NEUTRAL outside data/raw/<member>/."
            )
        return NEUTRAL_LABEL
    if normalized not in DATASET_LABELS:
        raise ValueError(f"Unknown label {label!r}; expected one of {DATASET_LABELS}")
    return normalized


def resolve_target_dir(
    raw_dir: Path,
    member: str,
    label: str,
    *,
    include_neutral: bool = False,
    neutral_dir: Optional[Path] = None,
) -> Path:
    """Return member-scoped target folder without mutating the filesystem."""
    norm_member = normalize_member(member)
    norm_label = normalize_label(label, include_neutral=include_neutral)
    if norm_label == NEUTRAL_LABEL:
        base = Path(neutral_dir) if neutral_dir is not None else Path(raw_dir).parent / "neutral"
        return base / norm_member / NEUTRAL_LABEL
    return Path(raw_dir) / norm_member / norm_label


def count_images(folder: Path) -> int:
    """Count supported image files in ``folder`` (returns 0 if folder does not exist)."""
    target = Path(folder)
    if not target.is_dir():
        return 0
    return sum(
        1
        for path in target.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def ensure_member_label_dirs(raw_dir: Path, member: str) -> list[Path]:
    """Create the 11 standard label directories under ``<raw_dir>/<member>/``."""
    norm_member = normalize_member(member)
    created: list[Path] = []
    for label in DATASET_LABELS:
        folder = Path(raw_dir) / norm_member / label
        folder.mkdir(parents=True, exist_ok=True)
        created.append(folder)
    return created


_SAVE_PATH_LOCK = threading.Lock()


def next_unique_image_path(folder: Path, member: str, label: str, ext: str = ".jpg") -> Path:
    """Choose a collision-free output path so existing samples are never overwritten."""
    norm_member = normalize_member(member)
    idx = count_images(folder) + 1
    while True:
        candidate = folder / f"{norm_member}_{label}_{idx:06d}{ext}"
        if not candidate.exists():
            return candidate
        idx += 1


def save_frame_image(
    frame: np.ndarray,
    *,
    raw_dir: Path,
    member: str,
    label: str,
    include_neutral: bool = False,
    neutral_dir: Optional[Path] = None,
) -> Path:
    """Persist one BGR frame cleanly using atomic exclusive file creation without overwriting."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Cannot save empty frame.")

    target_dir = resolve_target_dir(
        raw_dir=Path(raw_dir),
        member=member,
        label=label,
        include_neutral=include_neutral,
        neutral_dir=neutral_dir,
    )

    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError(f"Failed to encode frame as JPEG for {target_dir}")
    payload = encoded.tobytes()

    norm_member = normalize_member(member)
    with _SAVE_PATH_LOCK:
        target_dir.mkdir(parents=True, exist_ok=True)
        idx = count_images(target_dir) + 1
        while True:
            save_path = target_dir / f"{norm_member}_{label}_{idx:06d}.jpg"
            try:
                with open(save_path, "xb") as fh:
                    fh.write(payload)
                return save_path
            except FileExistsError:
                idx += 1


def run_collection_loop(
    *,
    member: str,
    raw_dir: Path = DEFAULT_RAW_DIR,
    camera_index: int = 0,
    include_neutral: bool = False,
    neutral_dir: Optional[Path] = None,
    max_frames: int = 0,
    show_window: bool = True,
) -> dict:
    """Open webcam, then initialize folders and run interactive dataset collection."""
    norm_member = normalize_member(member)
    if camera_index < 0:
        raise ValueError(f"camera_index must be >= 0, got {camera_index}")
    if max_frames < 0:
        raise ValueError(f"max_frames must be >= 0, got {max_frames}")

    cap = None
    loop_started = False
    saved_count = 0
    frames_processed = 0

    try:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open webcam index {camera_index}")

        # Create target directories only AFTER webcam opens cleanly.
        ensure_member_label_dirs(Path(raw_dir), norm_member)
        active_keymap = dict(KEY_MAP)
        if include_neutral:
            active_keymap[ord("n")] = NEUTRAL_LABEL
            resolve_target_dir(
                Path(raw_dir),
                norm_member,
                NEUTRAL_LABEL,
                include_neutral=True,
                neutral_dir=neutral_dir,
            ).mkdir(parents=True, exist_ok=True)

        current_label = DATASET_LABELS[0]

        print(f"===== COLLECTION GUIDE (Member {norm_member}) =====")
        print("SPACE: Capture | Q/ESC: Quit")
        loop_started = True

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            raw_frame = cv2.flip(frame, 1)
            folder = resolve_target_dir(
                Path(raw_dir),
                norm_member,
                current_label,
                include_neutral=include_neutral,
                neutral_dir=neutral_dir,
            )
            image_count = count_images(folder)
            frames_processed += 1

            if show_window:
                display_frame = raw_frame.copy()
                cv2.putText(
                    display_frame,
                    f"Member {norm_member} | Label: {current_label}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    display_frame,
                    f"Images: {image_count}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    display_frame,
                    "SPACE: Capture | Q: Quit",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow("Danh-model Dataset Collection", display_frame)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 255

            if key in active_keymap:
                current_label = active_keymap[key]
                print(f"Selected label: {current_label}")
            elif key == ord(" "):
                save_path = save_frame_image(
                    raw_frame,
                    raw_dir=Path(raw_dir),
                    member=norm_member,
                    label=current_label,
                    include_neutral=include_neutral,
                    neutral_dir=neutral_dir,
                )
                saved_count += 1
                print(f"Saved: {save_path}")
            elif key in (ord("q"), 27):
                break

            if max_frames > 0 and frames_processed >= max_frames:
                break
    finally:
        if cap is not None:
            cap.release()
        if show_window and loop_started:
            cv2.destroyAllWindows()

    return {
        "member": norm_member,
        "raw_dir": str(raw_dir),
        "frames_processed": frames_processed,
        "saved_count": saved_count,
    }


def main(argv: Optional[list[str]] = None) -> int:
    _configure_safe_stdio()
    parser = argparse.ArgumentParser(
        description="Collect gesture images into data/raw/<member>/<LABEL>/."
    )
    parser.add_argument(
        "--member",
        required=True,
        choices=list(VALID_MEMBERS),
        type=str.upper,
        help="Collector member identifier (A, B, C for Train/Val; D for Test).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Root raw dataset directory (default: data/raw).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (>= 0).",
    )
    parser.add_argument(
        "--include-neutral",
        action="store_true",
        help="Allow capturing NEUTRAL frames outside the 11-class dataset tree.",
    )
    parser.add_argument(
        "--neutral-dir",
        type=Path,
        default=None,
        help="Optional directory for NEUTRAL frames when --include-neutral is set.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional frame limit (0 = unlimited).",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="Run without OpenCV GUI window.",
    )
    args = parser.parse_args(argv)
    if args.camera < 0:
        parser.error(f"--camera must be >= 0, got {args.camera}")
    if args.max_frames < 0:
        parser.error(f"--max-frames must be >= 0, got {args.max_frames}")

    try:
        run_collection_loop(
            member=args.member,
            raw_dir=args.raw_dir,
            camera_index=args.camera,
            include_neutral=args.include_neutral,
            neutral_dir=args.neutral_dir,
            max_frames=args.max_frames,
            show_window=not args.no_window,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
