"""Bidirectional TDD & adversarial mutation tests for Danqing v3.6.1 Triad integration contracts."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image, ImageDraw

import danqing
from danqing.anti_toy_gates import audit_anti_toy_slop, audit_svg_hollow_containers
from danqing.image_forensics import verify_pptx_media_sync, verify_slides_sync
from danqing.mpl import extract_figure_canvas_manifest, savefig_verified
from danqing.render_probes_v350 import scan_slide_pixel_sentinels
from danqing.svg_canvas_forensics import inspect_svg_canvas
from danqing.visual_hygiene import audit_plotting_script

REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_pptx_with_plate(out_pptx: Path, png_bytes: bytes, *, x_in: float, y_in: float, w_in: float, h_in: float) -> None:
    emu = 914400
    pres_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        f'<p:sldSz cx="{int(round(10.0 * emu))}" cy="{int(round(5.625 * emu))}"/>'
        "</p:presentation>"
    )
    slide_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<p:cSld><p:spTree><p:pic>"
        '<p:blipFill><a:blip r:embed="rId1"/></p:blipFill>'
        f'<p:spPr><a:xfrm><a:off x="{int(round(x_in * emu))}" y="{int(round(y_in * emu))}"/>'
        f'<a:ext cx="{int(round(w_in * emu))}" cy="{int(round(h_in * emu))}"/></a:xfrm></p:spPr>'
        "</p:pic></p:spTree></p:cSld></p:sld>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
        'Target="../media/image1.png"/>'
        "</Relationships>"
    )
    with zipfile.ZipFile(out_pptx, "w") as zf:
        zf.writestr("ppt/presentation.xml", pres_xml)
        zf.writestr("ppt/media/image1.png", png_bytes)
        zf.writestr("ppt/slides/slide1.xml", slide_xml)
        zf.writestr("ppt/slides/_rels/slide1.xml.rels", rels_xml)


def test_version_and_agents_budget_v361() -> None:
    assert danqing.__version__ == "4.0.10"
    assert json.loads((REPO_ROOT / "plugin.json").read_text(encoding="utf-8"))["version"] == "4.0.10"
    assert (REPO_ROOT / "rules" / "AGENTS.md").stat().st_size <= 3500


def test_scatter_combined_stats_over_5000_pts_and_overplot_dedup() -> None:
    rng = np.random.default_rng(42)
    # Layer 0 (5,200 background pts, truncated at 5,000 in JSON) + Layer 1 (473 foreground pts)
    x0 = rng.normal(0.0, 1.0, 5200)
    y0 = -0.15 * x0 + rng.normal(0.0, 1.0, 5200)
    x1 = rng.uniform(1.5, 4.0, 473)
    y1 = 1.2 * x1 + rng.normal(0.0, 0.3, 473)
    all_x = np.concatenate([x0, x1])
    all_y = np.concatenate([y0, y1])
    from scipy.stats import pearsonr, spearmanr
    exp_r = float(pearsonr(all_x, all_y)[0])
    exp_rho = float(spearmanr(all_x, all_y)[0])

    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    ax.scatter(x0, y0, s=4, c="#CBD5E1")
    ax.scatter(x1, y1, s=8, c="#D64045")
    # Exact-subset overplot highlight layer MUST be deduplicated, not double-counted
    ax.scatter(x1[:50], y1[:50], s=14, facecolors="none", edgecolors="#1E293B")
    man = extract_figure_canvas_manifest(fig, target_width_in=6.0)
    plt.close(fig)

    axg = man["axes_geometries"][0]
    assert axg["scatter_series"][0]["points_truncated"] is True
    assert len(axg["scatter_series"][0]["points"]) == 5000
    cs = axg["scatter_combined_stats"]
    assert cs is not None
    assert cs["n"] == 5673
    assert abs(cs["pearson_r"] - exp_r) < 1e-4
    assert abs(cs["spearman_rho"] - exp_rho) < 1e-4


def test_print_dense_cell_width_lock_in_mpl_and_svg(tmp_path: Path) -> None:
    # 1. Wide 16:9 PPT slide (9.32 in) attempting print_dense_cell -> MUST BLOCK!
    fig, ax = plt.subplots(figsize=(9.32, 5.2))
    ax.plot([1, 2, 3], [1, 2, 3])
    ax.set_xlabel("X", fontsize=6.2)
    ax.set_ylabel("Y", fontsize=6.2)
    ax.tick_params(labelsize=6.0)
    with pytest.raises(ValueError, match="PRINT_DENSE_MODE_ON_WIDE_SLIDE_FORBIDDEN"):
        savefig_verified(
            fig,
            tmp_path / "wide_cheat.png",
            target_width_in=9.32,
            typography_mode="print_dense_cell",
            strict=True,
        )
    plt.close(fig)

    # 2. Genuine 174 mm (6.85 in) Cell full-page print figure -> ALLOWED & stamped in canvas.json
    fig2, ax2 = plt.subplots(figsize=(6.85, 4.8))
    ax2.plot([1, 2, 3], [2, 3, 5])
    ax2.set_xlabel("X", fontsize=7.0)
    ax2.set_ylabel("Y", fontsize=7.0)
    ax2.tick_params(labelsize=6.2)
    man = savefig_verified(
        fig2,
        tmp_path / "cell_print.png",
        target_width_in=6.85,
        typography_mode="print_dense_cell",
        strict=True,
    )
    plt.close(fig2)
    assert man["typography_mode"] == "print_dense_cell"
    assert man["effective_font_floors_pt"] == {"min": 5.5, "median": 6.0}

    # 3. SVG inspect_svg_canvas also blocks print_dense_cell on wide slide > 7.25 in
    svg_p = tmp_path / "wide.svg"
    svg_p.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="671pt" height="360pt" viewBox="0 0 671 360">'
        '<text x="40" y="40" font-size="6.5">Label</text></svg>',
        encoding="utf-8",
    )
    srep = inspect_svg_canvas(svg_p, target_width_in=9.32, typography_mode="print_dense_cell")
    assert not srep["strict_passed"]
    assert any("PRINT_DENSE_MODE_ON_WIDE_SLIDE_FORBIDDEN" in e for e in srep["blocking_errors"])


def test_anti_toy_gates_fixes_and_pipeline_wiring(tmp_path: Path) -> None:
    # 1. Normal 2-panel Nature figure (Panel A 2 bars vs Panel B 10 bars) -> 0 false positives!
    fig_ok, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.6), gridspec_kw={"wspace": 0.35})
    ax1.bar(["Ctrl", "Drug"], [1.0, 2.5])
    ax1.set_title("Panel A", fontsize=9)
    ax2.bar([f"G{i}" for i in range(10)], np.linspace(1.0, 5.0, 10))
    ax2.set_title("Panel B", fontsize=9)
    rep_ok = audit_anti_toy_slop(fig_ok)
    assert rep_ok["passed"] is True, rep_ok
    plt.close(fig_ok)

    # 2. Tight stacked split-scale horizontal bars with fat-vs-skinny ratio > 1.20 -> CRITICAL & wired in mpl!
    fig_bad = plt.figure(figsize=(6.0, 4.0))
    gs = fig_bad.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.05)
    a_top = fig_bad.add_subplot(gs[0])
    a_bot = fig_bad.add_subplot(gs[1])
    a_top.barh(["Major"], [100], height=0.6)
    a_bot.barh([f"m{i}" for i in range(6)], [1, 2, 3, 4, 5, 6], height=0.6)
    man_bad = extract_figure_canvas_manifest(fig_bad, target_width_in=6.0)
    plt.close(fig_bad)
    assert any(h["rule_code"] == "INCONSISTENT_BAR_THICKNESS" for h in man_bad["anti_toy_hits"])

    # 3. UGLY_SCIENTIFIC_OFFSET_TEXT: ignores non-sci labels, catches real Matplotlib 1e8 offset text
    fig_off, ax_off = plt.subplots(figsize=(5.0, 3.5))
    ax_off.plot([1, 2, 3], [1, 2, 3])
    assert audit_anti_toy_slop(fig_off)["passed"] is True
    plt.close(fig_off)
    from danqing.anti_toy_gates import _SCI_OFFSET_RE
    assert not _SCI_OFFSET_RE.match("2026-10")
    assert not _SCI_OFFSET_RE.match("Dec")
    assert not _SCI_OFFSET_RE.match("mean")
    assert _SCI_OFFSET_RE.match("1e8")
    assert _SCI_OFFSET_RE.match("1e+07")
    fig_sci, ax_sci = plt.subplots(figsize=(5.0, 3.5))
    ax_sci.plot([1, 2, 3], [1e8, 2e8, 3e8])
    rep_off = audit_anti_toy_slop(fig_sci)
    plt.close(fig_sci)
    assert any(h["rule_code"] == "UGLY_SCIENTIFIC_OFFSET_TEXT" for h in rep_off["findings"])

    # 4. Generic nested <rect> hollow SVG (NO data-danqing-role!) caught by audit_svg_hollow_containers & inspect_svg_canvas
    hollow_svg = tmp_path / "hollow_rects.svg"
    hollow_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="400pt" height="300pt" viewBox="0 0 400 300">'
        '<g>'
        '<rect x="20" y="20" width="360" height="260" fill="none" stroke="#333"/>'
        '<rect x="50" y="50" width="300" height="200" fill="none" stroke="#555"/>'
        '<rect x="80" y="80" width="240" height="140" fill="none" stroke="#777"/>'
        '<text x="150" y="150" font-size="10">Empty Matryoshka Box</text>'
        '</g></svg>',
        encoding="utf-8",
    )
    hrep = audit_svg_hollow_containers(hollow_svg)
    assert not hrep["passed"] and hrep["findings"][0]["rule_code"] == "HOLLOW_CONTAINER_SLOP"
    irep = inspect_svg_canvas(hollow_svg, target_width_in=6.0)
    assert not irep["strict_passed"] and any("HOLLOW_CONTAINER_SLOP" in e for e in irep["blocking_errors"])

    # Adding an actual graphic primitive (<path>) inside clears hollow container slop
    rich_svg = tmp_path / "rich_rects.svg"
    rich_svg.write_text(
        hollow_svg.read_text(encoding="utf-8").replace("</g>", '<path d="M100,120 L130,110 L160,130 Z" fill="#D64045"/></g>'),
        encoding="utf-8",
    )
    assert audit_svg_hollow_containers(rich_svg)["passed"] is True


def test_pixel_sentinels_dark_cover_and_twotone_ribbon(tmp_path: Path) -> None:
    # 1. Dark full-bleed cover with centered white title -> 0 false positives
    dark_ok = Image.new("RGB", (400, 225), (22, 33, 58))
    ImageDraw.Draw(dark_ok).rectangle([100, 80, 300, 120], fill=(255, 255, 255))
    p_dark_ok = tmp_path / "slide_01.png"
    dark_ok.save(p_dark_ok)

    # 2. Dark cover with bright text clipped at top edge -> MUST catch LIVE_SLIDE_EDGE_CLIP!
    dark_clip = dark_ok.copy()
    ImageDraw.Draw(dark_clip).rectangle([100, 0, 220, 4], fill=(255, 255, 255))
    p_dark_clip = tmp_path / "slide_01_clip.png"
    dark_clip.save(p_dark_clip)

    # 3. Light slide with two-tone piecewise-constant top chrome bar (6px height) -> 0 false positives
    light_ok = Image.new("RGB", (400, 225), (255, 255, 255))
    dr = ImageDraw.Draw(light_ok)
    dr.rectangle([0, 0, 140, 5], fill=(0, 160, 135))   # teal left segment
    dr.rectangle([141, 0, 399, 5], fill=(22, 33, 58))  # navy right segment
    dr.rectangle([40, 50, 360, 190], fill=(70, 90, 120))  # interior plot content
    p_light_ok = tmp_path / "slide_02.png"
    light_ok.save(p_light_ok)

    # 4. Light slide with dark text clipped on right border -> MUST catch LIVE_SLIDE_EDGE_CLIP!
    light_clip = light_ok.copy()
    ImageDraw.Draw(light_clip).rectangle([398, 60, 399, 120], fill=(10, 10, 10))
    p_light_clip = tmp_path / "slide_02_clip.png"
    light_clip.save(p_light_clip)

    rep_clean = scan_slide_pixel_sentinels([p_dark_ok, p_light_ok])
    assert rep_clean["status"] == "SENTINELS-CLEAN", rep_clean

    rep_bad = scan_slide_pixel_sentinels([p_dark_clip, p_light_clip])
    assert rep_bad["status"] == "SENTINELS-FLAGGED"
    assert len(rep_bad["findings"]) == 2


def test_verify_pptx_media_sync_and_roi_slides_sync(tmp_path: Path) -> None:
    plates = tmp_path / "plates"
    slides = tmp_path / "slide_previews"
    plates.mkdir()
    slides.mkdir()

    # Build a 400x200 plate with crisp dark plot content
    plate_im = Image.new("RGB", (400, 200), (255, 255, 255))
    dr_p = ImageDraw.Draw(plate_im)
    dr_p.rectangle([40, 40, 180, 160], fill=(30, 50, 90))
    dr_p.ellipse([240, 50, 350, 150], fill=(200, 60, 60))
    plate_path = plates / "S01_demo.png"
    plate_im.save(plate_path)
    plate_bytes = plate_path.read_bytes()

    # Embed plate inside 10x5.625 in PPTX at (0.5, 1.1, 8.0, 4.0) (exact 2:1 aspect, <96% area)
    pptx_p = tmp_path / "deck.pptx"
    _build_pptx_with_plate(pptx_p, plate_bytes, x_in=0.5, y_in=1.1, w_in=8.0, h_in=4.0)

    # 1. verify_pptx_media_sync -> exact SHA-256 sync, uniform width = 8.0
    mrep = verify_pptx_media_sync(pptx_p, plates)
    assert mrep["status"] == "PPTX-MEDIA-SYNCED", mrep
    assert mrep["uniform_embedded_width_in"] == 8.0
    assert mrep["plate_embedded_widths"]["S01_demo.png"] == [8.0]

    # 2. Render a 1000x563 slide preview with native top header + bottom takeaway chrome + embedded plate at exact ROI
    slide_im = Image.new("RGB", (1000, 563), (255, 255, 255))
    dr_s = ImageDraw.Draw(slide_im)
    dr_s.rectangle([0, 0, 999, 60], fill=(22, 33, 58))        # native dark PPT header
    dr_s.rectangle([40, 520, 960, 555], fill=(230, 235, 240)) # native takeaway box
    # Paste resized plate into exact normalized box: x=[50..850], y=[110..510]
    resized_plate = plate_im.resize((800, 400), Image.Resampling.LANCZOS)
    slide_im.paste(resized_plate, (50, 110))
    slide_path = slides / "slide_01.png"
    slide_im.save(slide_path)

    # With pptx_path ROI crop -> 0 px ink diff (SLIDES-SYNCED)!
    srep_ok = verify_slides_sync(slides, plates, pptx_path=pptx_p, serial=True)
    assert srep_ok["status"] == "SLIDES-SYNCED", srep_ok
    assert srep_ok["comparisons"][0]["used_pptx_roi"] is True

    # Mutate slide inside ROI (stale chart bar) -> MUST fire CRITICAL STALE_LIVE_SLIDE_IMAGE!
    slide_bad = slide_im.copy()
    ImageDraw.Draw(slide_bad).rectangle([120, 200, 180, 260], fill=(10, 10, 10))
    slide_bad.save(slide_path)
    srep_bad = verify_slides_sync(slides, plates, pptx_path=pptx_p, serial=True)
    assert srep_bad["status"] == "SLIDES-OUT-OF-SYNC"
    assert any(f["rule_code"] == "STALE_LIVE_SLIDE_IMAGE" for f in srep_bad["findings"])


def test_lazy_get_ax_no_pollution_on_pptx_script(tmp_path: Path) -> None:
    pptx_script = tmp_path / "build_notes_and_pptx.py"
    pptx_script.write_text(
        "from pptx import Presentation\n"
        "def build():\n"
        "    tags = set(['a', 'b'])\n"
        "    hdr = 'hazard ratio overview'.title()\n"
        "    return hdr, tags\n",
        encoding="utf-8",
    )
    rep = audit_plotting_script(pptx_script, target_width_in=9.32)
    assert not any(f.get("rule_code") == "FOREST_MISSING_CI" for f in rep.get("findings") or [])
