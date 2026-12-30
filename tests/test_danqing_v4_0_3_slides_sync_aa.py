"""Unit tests for Danqing v4.0.3 verify-slides-sync Google Slides AA erosion & chroma-swap separation."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import danqing
from danqing.image_forensics import _shift_invariant_ink_diff, verify_slides_sync


def _make_rich_plate(width: int = 1200, height: int = 675) -> Image.Image:
    """Create a realistic high-contrast plate with thick colored bars, markers, and dark text boxes."""
    im = Image.new("RGB", (width, height), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    # Dark outer frame
    dr.rectangle([40, 40, width - 40, height - 40], outline=(30, 30, 30), width=4)
    # Thick blue bar (RGB 43, 89, 195 -> luminance ~ 88 < 200)
    dr.rectangle([120, 180, 340, 560], fill=(43, 89, 195), outline=(20, 20, 20), width=3)
    # Thick dark teal bar
    dr.rectangle([420, 240, 640, 560], fill=(32, 128, 114), outline=(20, 20, 20), width=3)
    # Thin diagonal anti-aliased strokes & axes
    dr.line([(100, 560), (1080, 560)], fill=(0, 0, 0), width=4)
    dr.line([(100, 120), (100, 560)], fill=(0, 0, 0), width=4)
    for x in range(150, 1050, 120):
        dr.line([(x, 560), (x, 574)], fill=(0, 0, 0), width=3)
        dr.line([(x, 480), (x + 80, 200)], fill=(43, 89, 195), width=3)
    # High-contrast legend swatches with sharp colored boundaries (triggers AA chroma edge noise at 1-px erosion)
    for i in range(6):
        y0 = 140 + i * 52
        dr.rectangle([760, y0, 820, y0 + 28], fill=(200, 50, 50) if i % 2 == 0 else (35, 80, 185), outline=(10, 10, 10), width=2)
        dr.rectangle([835, y0 + 6, 1020, y0 + 22], fill=(40, 40, 40))
    return im


def _embed_on_slide_with_footer(plate_im: Image.Image, target_size: tuple[int, int] = (1600, 900)) -> Image.Image:
    """Place a plate inside the slide body band above an 8% white footer band (matches Google Slides exports)."""
    sw, sh = target_size
    body_h = int(round(sh * 0.90))
    canvas = Image.new("RGB", (sw, sh), (255, 255, 255))
    resized = plate_im.resize((sw, body_h), Image.Resampling.BICUBIC)
    canvas.paste(resized, (0, 0))
    return canvas


def test_v4_0_3_version() -> None:
    assert danqing.__version__ == "5.2.1"


def test_aa_downsampled_identical_slide_passes_slides_synced(tmp_path: Path) -> None:
    plates = tmp_path / "plates"
    slides = tmp_path / "slides"
    plates.mkdir()
    slides.mkdir()

    plate_im = _make_rich_plate(3000, 1688)
    plate_im.save(plates / "slide_01.png")

    # Simulate Google Slides 1600x900 server-side anti-aliased recompression (JPEG-like + BICUBIC)
    aa_im = _embed_on_slide_with_footer(plate_im, (1600, 900))
    buf = io.BytesIO()
    aa_im.save(buf, format="JPEG", quality=88, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as j_im:
        j_im.convert("RGB").save(slides / "slide_01.png")

    rep = verify_slides_sync(slides, plates, max_chroma_swap_px=15)
    assert rep["passed"] is True, rep
    assert rep["status"] == "SLIDES-SYNCED"
    c0 = rep["comparisons"][0]
    assert c0["struct_only_slide_px"] == 0
    assert c0["struct_only_plate_px"] == 0
    assert c0["only_slide_px"] == 0
    assert c0["only_plate_px"] == 0
    assert c0["chroma_swap_px"] <= 25

    # Also verify direct full-frame diff (skip_footer_strip=True)
    with Image.open(slides / "slide_01.png") as sim:
        body_arr = np.asarray(sim.convert("RGB"))[: int(round(900 * 0.90))]
    direct = _shift_invariant_ink_diff(body_arr, np.asarray(plate_im), skip_footer_strip=True)
    assert direct["struct_only_slide_px"] == 0 and direct["struct_only_plate_px"] == 0
    assert direct["chroma_swap_px"] <= 25


def test_real_rb_interior_recolor_fails_with_separate_chroma_swap_px(tmp_path: Path) -> None:
    plates = tmp_path / "plates"
    slides = tmp_path / "slides"
    plates.mkdir()
    slides.mkdir()

    plate_im = _make_rich_plate(1200, 675)
    plate_im.save(plates / "slide_01.png")

    # Recolor the thick blue bar (43,89,195) -> isoluminant crimson (195,54,94) (BT.709 lum=86.87)
    arr = np.asarray(plate_im).copy()
    blue_mask = (arr[..., 0] == 43) & (arr[..., 1] == 89) & (arr[..., 2] == 195)
    arr[blue_mask] = (195, 54, 94)
    _embed_on_slide_with_footer(Image.fromarray(arr), (1200, 675)).save(slides / "slide_01.png")

    rep = verify_slides_sync(slides, plates, max_chroma_swap_px=15)
    assert rep["passed"] is False
    assert rep["status"] == "SLIDES-OUT-OF-SYNC"
    c0 = rep["comparisons"][0]
    assert c0["struct_only_slide_px"] == 0
    assert c0["struct_only_plate_px"] == 0
    # Must NOT blindly add chroma_swap_px to only_slide_px / only_plate_px
    assert c0["only_slide_px"] == 0
    assert c0["only_plate_px"] == 0
    assert c0["chroma_swap_px"] > 25
    f0 = rep["findings"][0]
    assert f0["rule_code"] == "STALE_LIVE_SLIDE_IMAGE"
    assert f0["chroma_swap_px"] == c0["chroma_swap_px"]
    assert f0["struct_only_slide_px"] == 0
    assert f0["struct_only_plate_px"] == 0


def test_real_whiteout_block_fails_structural_diff(tmp_path: Path) -> None:
    plates = tmp_path / "plates"
    slides = tmp_path / "slides"
    plates.mkdir()
    slides.mkdir()

    plate_im = _make_rich_plate(1200, 675)
    plate_im.save(plates / "slide_01.png")

    # Apply a 200x60 whiteout block right over the thick bars
    arr = np.asarray(plate_im).copy()
    arr[300:360, 130:330] = (255, 255, 255)
    _embed_on_slide_with_footer(Image.fromarray(arr), (1200, 675)).save(slides / "slide_01.png")

    rep = verify_slides_sync(slides, plates, max_chroma_swap_px=15)
    assert rep["passed"] is False
    assert rep["status"] == "SLIDES-OUT-OF-SYNC"
    c0 = rep["comparisons"][0]
    assert c0["struct_only_plate_px"] > 1000
    assert c0["only_plate_px"] == c0["struct_only_plate_px"]
    assert c0["total_ink_diff_px"] > 1000
