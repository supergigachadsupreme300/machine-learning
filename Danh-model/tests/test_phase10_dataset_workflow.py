"""Phase 10 tests for Danh-model/collect_dataset.py and Danh-model/split_dataset.py."""

from __future__ import annotations

import hashlib
import importlib
import io
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import CLASSES


def _sha256_tree(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def _make_dummy_bgr(color: int = 120) -> np.ndarray:
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    img[:, :] = (color, color // 2, 255 - color)
    return img


# --------------------------------------------------------------------------- #
# Phase 10.2 (QA-A04): Import safety + member-scoped collection + NEUTRAL rule
# --------------------------------------------------------------------------- #
def test_phase10_import_has_zero_filesystem_or_camera_side_effects(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)

    def boom_capture(*args, **kwargs):
        raise AssertionError("VideoCapture must not be called on module import!")

    monkeypatch.setattr(cv2, "VideoCapture", boom_capture)

    sys.modules.pop("collect_dataset", None)
    sys.modules.pop("split_dataset", None)
    importlib.import_module("collect_dataset")
    importlib.import_module("split_dataset")

    assert list(tmp_path.iterdir()) == []


def test_phase10_collect_writes_member_scoped_dirs_and_handles_neutral(tmp_path: Path) -> None:
    import collect_dataset

    raw_dir = tmp_path / "raw"
    neutral_dir = tmp_path / "neutral"
    frame = _make_dummy_bgr(80)

    # Member-scoped paths under raw/<member>/<LABEL>/ for all 11 dataset labels
    for label in CLASSES:
        saved = collect_dataset.save_frame_image(frame, raw_dir=raw_dir, member="a", label=label)
        assert saved.parent == raw_dir / "A" / label
        assert saved.is_file()

    # NEUTRAL rejected by default so 11-class contract is preserved
    with pytest.raises(ValueError, match="NEUTRAL"):
        collect_dataset.save_frame_image(frame, raw_dir=raw_dir, member="A", label="NEUTRAL")

    # Explicit opt-in saves NEUTRAL outside raw/<member>/
    saved_neutral = collect_dataset.save_frame_image(
        frame,
        raw_dir=raw_dir,
        member="A",
        label="NEUTRAL",
        include_neutral=True,
        neutral_dir=neutral_dir,
    )
    assert saved_neutral.parent == neutral_dir / "A" / "NEUTRAL"
    assert sorted(p.name for p in (raw_dir / "A").iterdir() if p.is_dir()) == sorted(CLASSES)


def test_phase10_collect_protects_existing_files_on_gaps(tmp_path: Path) -> None:
    import collect_dataset

    raw_dir = tmp_path / "raw"
    target = raw_dir / "B" / "CLICK"
    target.mkdir(parents=True)
    existing = target / "B_CLICK_000002.jpg"
    existing.write_bytes(b"original-protected-bytes")
    before_hash = hashlib.sha256(existing.read_bytes()).hexdigest()

    # count_images == 1, so naive count+1 == 2 would collide with B_CLICK_000002.jpg!
    saved = collect_dataset.save_frame_image(
        _make_dummy_bgr(100), raw_dir=raw_dir, member="B", label="CLICK"
    )
    assert saved != existing
    assert saved.name == "B_CLICK_000003.jpg"
    assert hashlib.sha256(existing.read_bytes()).hexdigest() == before_hash


# --------------------------------------------------------------------------- #
# Phase 10.3 (QA-A03) & 10.4 (QA-A05): Unicode cp1252 CLI + Clean Overwrite Refusal
# --------------------------------------------------------------------------- #
def _populate_synthetic_dataset(raw_dir: Path, neutral_dir: Path | None = None) -> dict[str, int]:
    import collect_dataset

    per_member_counts = {"A": 4, "B": 3, "C": 3, "D": 2}
    for idx_m, (member, n_imgs) in enumerate(per_member_counts.items()):
        for label in CLASSES:
            for k in range(n_imgs):
                collect_dataset.save_frame_image(
                    _make_dummy_bgr(20 + idx_m * 30 + k),
                    raw_dir=raw_dir,
                    member=member,
                    label=label,
                )
        if neutral_dir is not None:
            collect_dataset.save_frame_image(
                _make_dummy_bgr(200),
                raw_dir=raw_dir,
                member=member,
                label="NEUTRAL",
                include_neutral=True,
                neutral_dir=neutral_dir,
            )
    return per_member_counts


def _run_split_cli(
    args: list[str], *, encoding_env: str | None = None
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if encoding_env is None:
        env.pop("PYTHONIOENCODING", None)
    else:
        env["PYTHONIOENCODING"] = encoding_env
    return subprocess.run(
        [sys.executable, str(MODULE_DIR / "split_dataset.py"), *args],
        cwd=str(MODULE_DIR),
        capture_output=True,
        text=True,
        encoding=encoding_env or "utf-8",
        errors="replace",
        timeout=60,
        env=env,
    )


@pytest.mark.parametrize("io_enc", ["cp1252", "utf-8", None])
def test_phase10_split_cli_unicode_encodings_and_no_env_workaround(
    tmp_path: Path, io_enc: str | None
) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "split"
    _populate_synthetic_dataset(raw_dir)

    proc = _run_split_cli(
        ["--raw-dir", str(raw_dir), "--output-dir", str(out_dir)],
        encoding_env=io_enc,
    )
    assert proc.returncode == 0, proc.stderr
    assert "UnicodeEncodeError" not in proc.stderr
    assert "DATASET SPLITTING REPORT" in proc.stdout
    if io_enc == "utf-8":
        assert f"Đã xác nhận {len(CLASSES)} gesture:" in proc.stdout
        assert "Hoàn thành! Ảnh gốc trong raw vẫn được giữ nguyên." in proc.stdout


def test_phase10_split_clean_overwrite_refusal_preserves_hashes(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "split"
    _populate_synthetic_dataset(raw_dir)

    first = _run_split_cli(["--raw-dir", str(raw_dir), "--output-dir", str(out_dir)])
    assert first.returncode == 0, first.stderr
    hashes_before = _sha256_tree(out_dir)
    assert len(hashes_before) == len(CLASSES) * (4 + 3 + 3 + 2)

    # Second run must refuse cleanly with exit code 2, no raw traceback, identical hashes
    second = _run_split_cli(
        ["--raw-dir", str(raw_dir), "--output-dir", str(out_dir)],
        encoding_env="cp1252",
    )
    assert second.returncode == 2
    assert "Traceback" not in second.stderr
    assert "error:" in second.stderr.lower()
    assert _sha256_tree(out_dir) == hashes_before


def test_phase10_failed_validation_creates_zero_partial_output(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "split"
    # Create valid members except only 1 image total in A/B/C for CLICK (invalid < 2)
    for member in ("A", "B", "C", "D"):
        for label in CLASSES:
            (raw_dir / member / label).mkdir(parents=True)
    # Put 0 images so validation fails cleanly BEFORE creating out_dir
    proc = _run_split_cli(
        ["--raw-dir", str(raw_dir), "--output-dir", str(out_dir)],
        encoding_env="cp1252",
    )
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert not out_dir.exists()


def test_phase10_stream_encode_error_fallback_prints_without_partial_split(
    tmp_path: Path, monkeypatch
) -> None:
    import split_dataset

    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "split"
    _populate_synthetic_dataset(raw_dir)

    # Simulate a legacy Windows cp1252 stream WITHOUT .reconfigure()
    raw_buf = io.BytesIO()
    cp1252_stream = io.TextIOWrapper(raw_buf, encoding="cp1252", errors="strict")
    assert hasattr(cp1252_stream, "reconfigure")
    # Wrap so reconfigure raises OSError/AttributeError like custom wrapped stdout
    class _NoReconfigureStream:
        encoding = "cp1252"

        def write(self, s: str) -> int:
            s.encode("cp1252")  # strict cp1252! raises UnicodeEncodeError if unescaped
            return cp1252_stream.write(s)

        def flush(self) -> None:
            cp1252_stream.flush()

    monkeypatch.setattr(sys, "stdout", _NoReconfigureStream())
    result = split_dataset.split_dataset(raw_dir=raw_dir, output_dir=out_dir, verbose=True)
    n_cls = len(CLASSES)
    assert result["totals"] == {
        "train": 8 * n_cls,
        "val": 2 * n_cls,
        "test": 2 * n_cls,
        "total": 12 * n_cls,
    }


def test_phase10_cli_invalid_arguments_and_missing_camera_clean_exit(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_member = subprocess.run(
        [sys.executable, str(MODULE_DIR / "collect_dataset.py"), "--member", "Z", "--raw-dir", str(raw_dir)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert proc_member.returncode == 2
    assert "Traceback" not in proc_member.stderr
    assert not raw_dir.exists()

    proc_cam = subprocess.run(
        [
            sys.executable,
            str(MODULE_DIR / "collect_dataset.py"),
            "--member",
            "A",
            "--raw-dir",
            str(raw_dir),
            "--camera",
            "99",
            "--max-frames",
            "1",
            "--no-window",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert proc_cam.returncode == 2
    assert "Traceback" not in proc_cam.stderr
    assert "cannot open webcam" in proc_cam.stderr.lower()
    # Camera failure must NOT create raw/<member> directories beforehand
    assert not raw_dir.exists()

    proc_split_arg = _run_split_cli(["--raw-dir", str(tmp_path / "missing_raw")], encoding_env="cp1252")
    assert proc_split_arg.returncode == 2
    assert "Traceback" not in proc_split_arg.stderr


# --------------------------------------------------------------------------- #
# Phase 10.5: End-to-End synthetic workflow verification
# --------------------------------------------------------------------------- #
def test_phase10_end_to_end_collect_then_split_workflow(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    neutral_dir = tmp_path / "neutral"
    out_dir = tmp_path / "split"

    counts = _populate_synthetic_dataset(raw_dir, neutral_dir=neutral_dir)
    raw_hashes_before = _sha256_tree(raw_dir)
    abc_per_class = counts["A"] + counts["B"] + counts["C"]  # 10
    d_per_class = counts["D"]  # 2

    proc = _run_split_cli(
        ["--raw-dir", str(raw_dir), "--output-dir", str(out_dir)],
        encoding_env="cp1252",
    )
    assert proc.returncode == 0, proc.stderr

    # Verify split structure, prefixes, subject isolation, ratios, and NEUTRAL isolation
    for split_name in ("train", "val", "test"):
        split_classes = sorted(p.name for p in (out_dir / split_name).iterdir() if p.is_dir())
        assert split_classes == sorted(CLASSES)
        assert "NEUTRAL" not in split_classes

    expected_train = round(abc_per_class * 0.85)  # 8 (round(8.5) == 8)
    expected_val = abc_per_class - expected_train  # 2
    for label in CLASSES:
        tr_files = list((out_dir / "train" / label).iterdir())
        va_files = list((out_dir / "val" / label).iterdir())
        te_files = list((out_dir / "test" / label).iterdir())

        assert len(tr_files) == expected_train
        assert len(va_files) == expected_val
        assert len(te_files) == d_per_class

        assert all(p.name.startswith(("A__", "B__", "C__")) for p in tr_files + va_files)
        assert all(p.name.startswith("D__") for p in te_files)

    # Raw originals untouched & NEUTRAL samples intact separately
    assert _sha256_tree(raw_dir) == raw_hashes_before
    assert len(list(neutral_dir.rglob("*.jpg"))) == 4

    # Re-run must fail cleanly with hashes preserved
    out_hashes = _sha256_tree(out_dir)
    rerun = _run_split_cli(
        ["--raw-dir", str(raw_dir), "--output-dir", str(out_dir)],
        encoding_env="cp1252",
    )
    assert rerun.returncode == 2
    assert "Traceback" not in rerun.stderr
    assert _sha256_tree(out_dir) == out_hashes
