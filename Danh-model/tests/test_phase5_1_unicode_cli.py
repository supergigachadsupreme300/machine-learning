"""Regression tests for Phase 5.1 BUG-13 (Unicode CLI output on Windows)."""

from __future__ import annotations

import io
import json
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

from predict import format_json_for_stream


def _make_dummy_image_bytes() -> bytes:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :, 1] = 200
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.mark.parametrize("io_encoding", ["cp1252", "utf-8"])
def test_bug13_predict_cli_unicode_path_piped_encodings(
    tmp_path: Path, io_encoding: str
) -> None:
    img_path = tmp_path / "Thư mục cử chỉ" / "ảnh_cử_chỉ_tiếng_Việt.jpg"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(_make_dummy_image_bytes())

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = io_encoding

    proc = subprocess.run(
        [sys.executable, str(MODULE_DIR / "predict.py"), str(img_path)],
        capture_output=True,
        text=True,
        encoding=io_encoding,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert set(payload.keys()) == {
        "image",
        "status",
        "label",
        "raw_label",
        "confidence",
        "latency_ms",
    }
    assert payload["image"] == str(img_path)
    assert payload["status"] == "NO_HAND"


def test_bug13_predict_cli_redirected_output_on_cp1252(tmp_path: Path) -> None:
    img_path = tmp_path / "Thư mục test" / "ảnh đầu vào có dấu.jpg"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(_make_dummy_image_bytes())
    out_file = tmp_path / "redirected_output.json"

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "cp1252"

    with open(out_file, "w", encoding="cp1252") as f:
        proc = subprocess.run(
            [sys.executable, str(MODULE_DIR / "predict.py"), str(img_path)],
            stdout=f,
            stderr=subprocess.PIPE,
            text=True,
            encoding="cp1252",
            env=env,
        )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(out_file.read_text(encoding="cp1252"))
    assert parsed["image"] == str(img_path)


def test_bug13_format_json_stream_fallback_without_reconfigure() -> None:
    payload = {"image": "D:\\Thư mục\\ảnh_cử_chỉ.jpg", "status": "OK"}

    # Stream without reconfigure() locked to cp1252 -> lossless ASCII JSON
    raw_buf = io.BytesIO()
    cp1252_stream = io.TextIOWrapper(raw_buf, encoding="cp1252")
    formatted_cp = format_json_for_stream(payload, cp1252_stream)
    assert "\\u" in formatted_cp
    assert json.loads(formatted_cp) == payload

    # UTF-8 stream -> preserves literal UTF-8 characters
    utf8_buf = io.BytesIO()
    utf8_stream = io.TextIOWrapper(utf8_buf, encoding="utf-8")
    formatted_utf8 = format_json_for_stream(payload, utf8_stream)
    assert "ảnh_cử_chỉ.jpg" in formatted_utf8
    assert json.loads(formatted_utf8) == payload

    # Plain StringIO (no reconfigure method, encoding is None)
    sio = io.StringIO()
    formatted_sio = format_json_for_stream(payload, sio)
    assert json.loads(formatted_sio) == payload
