"""Unit tests for Danqing v4.0.4 text-edge luminance-gradient AA exclusion in verify-slides-sync."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import danqing
from danqing.image_forensics import verify_slides_sync


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(cand).is_file():
            return ImageFont.truetype(cand, size=size)
    return ImageFont.load_default()


def _make_tile_and_pill_plate(width: int = 3000, height: int = 1688) -> Image.Image:
    """Create a 3000x1688 plate with dense heatmap tiles and small status pills carrying white/black text."""
    im = Image.new("RGB", (width, height), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    f_tile = _load_font(42)
    f_pill = _load_font(34)

    # Outer frame & axes
    dr.rectangle([80, 80, width - 80, height - 80], outline=(30, 30, 30), width=6)

    # 4x4 colored heatmap grid with sharp white/black text directly inside colored tiles
    palette = [
        ((185, 48, 52), (255, 255, 255), "+2.4"),
        ((35, 86, 178), (255, 255, 255), "-2.1"),
        ((42, 138, 122), (255, 255, 255), "+1.3"),
        ((148, 52, 92), (255, 255, 255), "-1.8"),
    ]
    tx0, ty0, tw, th, gap = 220, 260, 360, 220, 14
    for r in range(4):
        for c in range(4):
            fill, fg, lbl = palette[(r * 3 + c) % len(palette)]
            x0 = tx0 + c * (tw + gap)
            y0 = ty0 + r * (th + gap)
            dr.rectangle([x0, y0, x0 + tw, y0 + th], fill=fill, outline=(25, 25, 25), width=3)
            dr.text((x0 + 110, y0 + 82), f"{lbl} ({r},{c})", fill=fg, font=f_tile)

    # Column of small colored status pills with white text (like S18 status badges)
    pill_specs = [
        ((34, 139, 94), "CONFIRMED"),
        ((196, 62, 58), "REFUTED"),
        ((43, 89, 195), "PRIMARY"),
        ((120, 74, 168), "PAIRED"),
    ]
    px0, py0, pw, ph = 1920, 320, 360, 96
    for i, (pfill, plbl) in enumerate(pill_specs):
        y0 = py0 + i * 160
        dr.rounded_rectangle([px0, y0, px0 + pw, y0 + ph], radius=22, fill=pfill, outline=(18, 18, 18), width=3)
        dr.text((px0 + 60, y0 + 28), plbl, fill=(255, 255, 255), font=f_pill)

    return im


def _simulate_gslides_export(plate_im: Image.Image, target_size: tuple[int, int] = (1600, 900)) -> Image.Image:
    sw, sh = target_size
    body_h = int(round(sh * 0.90))
    canvas = Image.new("RGB", (sw, sh), (255, 255, 255))
    resized = plate_im.resize((sw, body_h), Image.Resampling.BILINEAR)
    canvas.paste(resized, (0, 0))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=82, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as j_im:
        return j_im.convert("RGB")


def test_v4_0_4_version() -> None:
    assert danqing.__version__ == "4.0.10"


def test_text_inside_tiles_and_pills_passes_aa_sync(tmp_path: Path) -> None:
    plates = tmp_path / "plates"
    slides = tmp_path / "slides"
    plates.mkdir()
    slides.mkdir()

    plate = _make_tile_and_pill_plate()
    plate.save(plates / "slide_01.png")
    _simulate_gslides_export(plate).save(slides / "slide_01.png")

    rep = verify_slides_sync(slides, plates)
    assert rep["passed"] is True, rep
    assert rep["status"] == "SLIDES-SYNCED"
    assert rep["grad_thresh"] == 20.0
    assert rep["grad_dilate_px"] == 2
    c0 = rep["comparisons"][0]
    assert c0["struct_only_slide_px"] == 0
    assert c0["struct_only_plate_px"] == 0
    assert c0["chroma_swap_px"] <= 25


def test_single_heatmap_tile_red_to_blue_still_fails(tmp_path: Path) -> None:
    plates = tmp_path / "plates"
    slides = tmp_path / "slides"
    plates.mkdir()
    slides.mkdir()

    plate = _make_tile_and_pill_plate()
    plate.save(plates / "slide_01.png")

    # Recolor ONLY top-left heatmap tile (185,48,52) -> blue (35,86,178), preserving white text
    arr = np.asarray(plate).copy()
    tile = arr[260:480, 220:580]
    is_red = (tile[..., 0] > 140) & (tile[..., 1] < 90) & (tile[..., 2] < 90)
    tile[is_red] = (35, 86, 178)
    _simulate_gslides_export(Image.fromarray(arr)).save(slides / "slide_01.png")

    rep = verify_slides_sync(slides, plates)
    assert rep["passed"] is False, rep
    assert rep["status"] == "SLIDES-OUT-OF-SYNC"
    assert rep["comparisons"][0]["chroma_swap_px"] > 25


def test_single_status_pill_green_to_red_still_fails(tmp_path: Path) -> None:
    plates = tmp_path / "plates"
    slides = tmp_path / "slides"
    plates.mkdir()
    slides.mkdir()

    plate = _make_tile_and_pill_plate()
    plate.save(plates / "slide_01.png")

    # Recolor ONLY the first green pill (34,139,94) -> red (196,62,58), preserving white text
    arr = np.asarray(plate).copy()
    pill = arr[320:416, 1920:2280]
    is_green = (pill[..., 1] > 110) & (pill[..., 0] < 80)
    pill[is_green] = (196, 62, 58)
    _simulate_gslides_export(Image.fromarray(arr)).save(slides / "slide_01.png")

    rep = verify_slides_sync(slides, plates)
    assert rep["passed"] is False, rep
    assert rep["status"] == "SLIDES-OUT-OF-SYNC"
    assert rep["comparisons"][0]["chroma_swap_px"] > 25


def test_whiteout_still_fails_structural_diff(tmp_path: Path) -> None:
    plates = tmp_path / "plates"
    slides = tmp_path / "slides"
    plates.mkdir()
    slides.mkdir()

    plate = _make_tile_and_pill_plate(1200, 675)
    plate.save(plates / "slide_01.png")
    arr = np.asarray(plate).copy()
    arr[200:260, 200:400] = (255, 255, 255)
    Image.fromarray(arr).save(slides / "slide_01.png")

    rep = verify_slides_sync(slides, plates)
    assert rep["passed"] is False
    assert rep["comparisons"][0]["struct_only_plate_px"] > 1000
