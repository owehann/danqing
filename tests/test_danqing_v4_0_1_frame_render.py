"""Danqing v4.0.1 tests for `render_1080p_slide_frame` & CLI subcommand."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import danqing
from danqing.cli import main as cli_main
from danqing.image_forensics import render_1080p_slide_frame


def test_v4_0_1_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert danqing.__version__ == "4.0.10"
    assert cli_main(["--contract-version"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["version"] == "4.0.10"
    assert payload["contract_major"] == 4


def test_render_1080p_flattens_alpha_and_preserves_aspect_ratio(tmp_path: Path) -> None:
    # 1000x500 (2:1) RGBA image with transparent border and solid blue center
    src = tmp_path / "wide_rgba.png"
    img = Image.new("RGBA", (1000, 500), (0, 0, 0, 0))
    for y in range(100, 400):
        for x in range(100, 900):
            img.putpixel((x, y), (43, 89, 195, 255))
    img.save(src)

    out = tmp_path / "frame_content.png"
    meta = render_1080p_slide_frame(src, out, is_cover=False)
    assert meta["out_size"] == [1920, 1080]
    assert meta["content_size"] == [1920, 960]
    assert meta["offset"] == [0, 60]
    assert meta["aspect_distortion"] < 0.001

    with Image.open(out) as im:
        assert im.mode == "RGB"
        assert im.size == (1920, 1080)
        arr = np.asarray(im)
        # Letterbox border & flattened alpha region MUST be pure white
        assert tuple(arr[10, 10]) == (255, 255, 255)
        assert tuple(arr[100, 20]) == (255, 255, 255)
        # Solid blue interior preserved
        assert tuple(arr[540, 960]) == (43, 89, 195)


def test_render_1080p_cover_mode_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "cover_16_9.png"
    Image.new("RGB", (1280, 720), (22, 33, 58)).save(src)
    out = tmp_path / "cover_out.png"
    rc = cli_main(["render-1080p-frame", str(src), "-o", str(out), "--cover", "--json"])
    assert rc == 0
    meta = json.loads(capsys.readouterr().out)
    assert meta["out_size"] == [1920, 1080]
    assert meta["content_size"] == [1920, 1080]
    assert meta["offset"] == [0, 0]
    assert meta["aspect_distortion"] == 0.0
    with Image.open(out) as im:
        assert im.mode == "RGB"
        assert im.size == (1920, 1080)
