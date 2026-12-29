"""Bidirectional TDD & regression tests for Danqing v3.6.2 (MASLD-HCC R33b 10-seat council fixes)."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageDraw
import pytest

import danqing
from danqing.image_forensics import verify_pptx_media_sync, verify_slides_sync
from danqing.mpl import extract_figure_canvas_manifest, savefig_verified
from danqing.visual_hygiene import (
    audit_plotting_script,
    audit_visual_bundle,
    check_figure_collisions,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_pptx_with_slide(
    pptx_path: Path,
    img_bytes: bytes,
    *,
    width_in: float = 9.2,
    height_in: float = 4.78,
    x_in: float = 0.4,
    y_in: float = 0.7,
    slide_title: str = "",
) -> None:
    emu = 914400
    cx = int(round(width_in * emu))
    cy = int(round(height_in * emu))
    ox = int(round(x_in * emu))
    oy = int(round(y_in * emu))
    title_xml = ""
    if slide_title:
        title_xml = (
            '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr/><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="365760" y="91440"/><a:ext cx="8400000" cy="400000"/></a:xfrm></p:spPr>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>{slide_title}</a:t></a:r></a:p></p:txBody></p:sp>'
        )
    with zipfile.ZipFile(pptx_path, "w") as zf:
        zf.writestr(
            "ppt/presentation.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            f'<p:sldSz cx="{int(10.0 * emu)}" cy="{int(5.625 * emu)}"/>'
            "</p:presentation>",
        )
        zf.writestr("ppt/media/image1.png", img_bytes)
        zf.writestr(
            "ppt/slides/_rels/slide1.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/image1.png"/>'
            "</Relationships>",
        )
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<p:cSld><p:spTree>{title_xml}<p:pic>"
            '<p:blipFill><a:blip r:embed="rId1"/></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{ox}" y="{oy}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm></p:spPr>'
            "</p:pic></p:spTree></p:cSld></p:sld>",
        )


def _draw_test_plate(w: int = 600, h: int = 312, bg=(255, 255, 255), extra_bar: bool = False) -> Image.Image:
    im = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(im)
    dr.rectangle([60, 50, 200, 260], fill=(78, 121, 167), outline=(0, 0, 0))
    dr.rectangle([260, 100, 400, 260], fill=(200, 90, 83), outline=(0, 0, 0))
    if extra_bar:
        dr.rectangle([440, 80, 540, 260], fill=(40, 40, 40), outline=(0, 0, 0))
    return im


def test_v362_version_metadata_synced():
    assert danqing.__version__ == "4.0.10"
    assert json.loads((REPO_ROOT / "plugin.json").read_text(encoding="utf-8"))["version"] == "4.0.10"
    assert 'version = "4.0.10"' in (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version: "4.0.10"' in (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")


# 1 & 4. [P0/FP] verify_pptx_media_sync unified contract + Google Slides 200-DPI pixel-resampling fallback
def test_verify_pptx_media_sync_contract_and_resampled_fallback(tmp_path: Path):
    plates = tmp_path / "plates"
    plates.mkdir()
    im_hi = _draw_test_plate(600, 312)
    plate_p = plates / "fig1.png"
    im_hi.save(plate_p)

    # Resample 600x312 -> 400x208 (simulating Google Slides 300->200 DPI recompression; different SHA-256!)
    buf_200 = io.BytesIO()
    im_hi.resize((400, 208), Image.Resampling.LANCZOS).save(buf_200, format="PNG")
    pptx_resamp = tmp_path / "combo_gslides.pptx"
    _make_pptx_with_slide(pptx_resamp, buf_200.getvalue(), width_in=8.5, height_in=4.42)

    rep_ok = verify_pptx_media_sync(pptx_resamp, plates)
    assert rep_ok["passed"] is True, rep_ok
    assert rep_ok["resampled_matched_count"] == 1
    assert rep_ok["global_min_embedded_width_in"] == pytest.approx(8.5, abs=1e-3)
    assert rep_ok["plate_min_embedded_width"]["fig1.png"] == pytest.approx(8.5, abs=1e-3)
    assert rep_ok["plate_embedded_widths"]["fig1.png"] == [8.5]

    # Truly stale image (extra bar) MUST still fail with CRITICAL STALE_PPTX_EMBEDDED_MEDIA
    buf_stale = io.BytesIO()
    _draw_test_plate(400, 208, extra_bar=True).save(buf_stale, format="PNG")
    pptx_stale = tmp_path / "stale.pptx"
    _make_pptx_with_slide(pptx_stale, buf_stale.getvalue(), width_in=8.5, height_in=4.42)
    rep_stale = verify_pptx_media_sync(pptx_stale, plates)
    assert rep_stale["passed"] is False
    assert any(f["rule_code"] == "STALE_PPTX_EMBEDDED_MEDIA" and f["severity"] == "CRITICAL" for f in rep_stale["findings"])


# 2. [P0] Warm-ivory #F6F5F1 background tolerance + S001.png naming + no silent positional fallback
def test_verify_slides_sync_warm_ivory_and_S001_naming(tmp_path: Path):
    plates = tmp_path / "plates"
    slides = tmp_path / "slides"
    plates.mkdir()
    slides.mkdir()

    # Local plate on white background
    im_plate = _draw_test_plate(600, 312, bg=(255, 255, 255))
    plate_p = plates / "M2_001.png"
    im_plate.save(plate_p)

    # Slide render on warm ivory #F6F5F1 (RGB 246,245,241; BT.709 lum = 244.9238 < 245.0!)
    slide_im = Image.new("RGB", (1000, 562), (246, 245, 241))
    # Embed plate at x=0.4..9.6 in (px 40..960), y=0.7..5.48 in (px 70..548)
    plate_res = im_plate.resize((920, 478), Image.Resampling.LANCZOS)
    slide_im.paste(plate_res, (40, 70))
    slide_im.save(slides / "S001.png")

    pptx_p = tmp_path / "main2.pptx"
    _make_pptx_with_slide(pptx_p, plate_p.read_bytes(), width_in=9.2, height_in=4.78, x_in=0.4, y_in=0.7)

    rep = verify_slides_sync(slides, plates, pptx_path=pptx_p)
    assert rep["passed"] is True, rep
    assert rep["slides_checked"] == 1
    assert rep["comparisons"][0]["slide_file"] == "S001.png"
    assert rep["comparisons"][0]["used_pptx_roi"] is True
    assert rep["max_observed_ink_diff_px"] == 0

    # Unmatched filename dir with pptx_path MUST fail explicitly with UNMATCHED_SLIDE_FILENAME_PATTERN (never silent positional fallback)
    bad_slides = tmp_path / "bad_slides"
    bad_slides.mkdir()
    slide_im.save(bad_slides / "weird_cover.png")
    rep_bad = verify_slides_sync(bad_slides, plates, pptx_path=pptx_p)
    assert rep_bad["passed"] is False
    assert any(f["rule_code"] == "UNMATCHED_SLIDE_FILENAME_PATTERN" for f in rep_bad["findings"])


# 3a. [P0] Zero-sample category drop + duplicate legend category color
def test_mpl_catches_zero_sample_category_and_duplicate_legend_color(tmp_path: Path):
    # Duplicate legend color (Subspace & infercnv both #4E79A7) + 0-height bar category
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.bar([0, 1], [50.0, 55.0], color="#4E79A7", label="Subspace")
    ax.bar([0, 1], [35.0, 35.0], bottom=[50.0, 55.0], color="#4E79A7", label="infercnv")
    ax.bar([0, 1], [0.0, 0.0], bottom=[85.0, 90.0], color="#C85A53", label="Oncogenic_Wnt_Clone")
    ax.set_ylabel("Cell Share (%)")
    ax.set_title("Zone 3 vs WNT Classes")
    ax.legend()
    man = extract_figure_canvas_manifest(fig)
    plt.close(fig)

    sg_rules = {h["rule_code"] for h in man.get("stat_graphics_hits") or []}
    rp_rules = {h["rule_code"] for h in man.get("render_probe_hits") or []}
    assert "DUPLICATE_LEGEND_CATEGORY_COLOR" in sg_rules
    assert "ZERO_SAMPLE_PLOTTED_CATEGORY" in rp_rules


# 3b & 3a(AST). Pre-plot np.clip without colorbar extend + CSV category key mismatch + FDR<0.05 without FDR col
def test_ast_catches_preplot_clip_category_mismatch_palette_collision_and_fake_fdr(tmp_path: Path):
    (tmp_path / "zone3.csv").write_text(
        "sample,cls,pct\nM1,Glul_Negative,50\nM1,Physiological_Zone3,30\nM1,Oncogenic_WNT_Program_Clone,20\n",
        encoding="utf-8",
    )
    (tmp_path / "stavag.tsv").write_text(
        "gene\tstavag_sps_blockperm\tscore\nG1\t0.0099\t2.1\nG2\t0.0198\t1.8\n",
        encoding="utf-8",
    )
    script = tmp_path / "bad_plot.py"
    script.write_text(
        """
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from danqing.mpl import savefig_verified

CNA_PAL = {"A": "#4E79A7", "B": "#5FA292", "C": "#E09F5A"}
GLUL_CLASSES = ["Glul_Negative", "Physiological_Zone3", "Oncogenic_Wnt_Clone"]

def render_all():
    df = pd.read_csv("zone3.csv")
    tvg = pd.read_csv("stavag.tsv", sep="\\t")
    fig, ax = plt.subplots()
    vals = np.clip(tvg["score"].to_numpy(), 0.0, 1.5)
    sc = ax.scatter([0, 1], [0, 1], c=vals)
    fig.colorbar(sc, ax=ax)
    col = CNA_PAL.get("Missing", "#4E79A7")
    ax.set_title("dTIB Margin TVGs (FDR<0.05, >=8/16)")
    ax.text(0.1, 0.1, "vs EX1 baseline Extended Data 2: check", color=col)
    savefig_verified(fig, "out.png")
""",
        encoding="utf-8",
    )
    rep = audit_plotting_script(script)
    codes = {f["rule_code"] for f in rep["findings"]}
    assert "COLORBAR_CLIPPING_WITHOUT_EXTEND" in codes
    assert "SILENT_PALETTE_DEFAULT_COLLISION" in codes
    assert "ZERO_SAMPLE_CATEGORY_KEY_MISMATCH" in codes
    assert "FDR_LABEL_WITHOUT_PASSING_FDR_DATA" in codes
    assert "INTERNAL_AUDIT_VOCABULARY_IN_PLOT" in codes

    # Clean counterpart with extend='max', exact CSV key, non-colliding default, real passing FDR -> 0 hits on those rules
    (tmp_path / "stavag_ok.tsv").write_text(
        "gene\tstavag_sps_blockperm\tfdr_bh\tscore\nG1\t0.001\t0.01\t2.1\nG2\t0.005\t0.02\t1.8\n",
        encoding="utf-8",
    )
    script_ok = tmp_path / "good_plot.py"
    script_ok.write_text(
        """
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from danqing.mpl import savefig_verified

CNA_PAL = {"A": "#4E79A7", "B": "#5FA292", "C": "#E09F5A"}
GLUL_CLASSES = ["Glul_Negative", "Physiological_Zone3", "Oncogenic_WNT_Program_Clone"]

def render_all():
    df = pd.read_csv("zone3.csv")
    tvg = pd.read_csv("stavag_ok.tsv", sep="\\t")
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    vals = np.clip(tvg["score"].to_numpy(), 0.0, 1.5)
    sc = ax.scatter([0, 1], [0, 1], c=vals)
    fig.colorbar(sc, ax=ax, extend="max")
    col = CNA_PAL.get("Missing", "#94A3B8")
    ax.set_title("dTIB Margin TVGs (FDR<0.05)", fontsize=10.0)
    ax.set_xlabel("X axis", fontsize=9.0)
    ax.set_ylabel("Y axis", fontsize=9.0)
    ax.tick_params(labelsize=8.5)
    savefig_verified(fig, "out.png")
""",
        encoding="utf-8",
    )
    rep_ok = audit_plotting_script(script_ok)
    codes_ok = {f["rule_code"] for f in rep_ok["findings"]}
    for banned in (
        "COLORBAR_CLIPPING_WITHOUT_EXTEND",
        "SILENT_PALETTE_DEFAULT_COLLISION",
        "ZERO_SAMPLE_CATEGORY_KEY_MISMATCH",
        "FDR_LABEL_WITHOUT_PASSING_FDR_DATA",
        "INTERNAL_AUDIT_VOCABULARY_IN_PLOT",
    ):
        assert banned not in codes_ok


# 3c & 3d. Sparse Rectangle-patch heatmap, leader-line-through-text, intra-figure polarity flip, volcano below FDR cutoff
def test_mpl_rect_sparse_leader_collision_polarity_flip_and_volcano_below_fdr():
    # 1. Sparse Rectangle-patch heatmap (6/9 = 66.7% hatched NA)
    fig1, ax1 = plt.subplots(figsize=(5.0, 4.0))
    for r in range(3):
        for c in range(3):
            is_na = (r * 3 + c) < 6
            ax1.add_patch(Rectangle((c, r), 1.0, 1.0, facecolor="#E2E8F0" if is_na else "#4E79A7", hatch="///" if is_na else None))
            if is_na:
                ax1.text(c + 0.5, r + 0.5, "NA", ha="center", va="center")
    ax1.set_xlim(0, 3)
    ax1.set_ylim(0, 3)
    man1 = extract_figure_canvas_manifest(fig1)
    plt.close(fig1)
    assert any(h["rule_code"] == "SPARSE_MAIN_DIRECTORY_PANEL" for h in man1["stat_graphics_hits"])

    # 2. Leader line cutting directly through unrelated Text bbox
    fig2, ax2 = plt.subplots(figsize=(6.0, 4.0))
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.text(5.0, 5.0, "App-Cd74", ha="center", va="center", fontsize=10)
    ax2.plot([1.0, 9.0], [1.0, 9.0], color="#475569", lw=1.0)
    col_rep = check_figure_collisions(fig2)
    plt.close(fig2)
    assert any((c.get("rule_code") or c.get("type")) == "LEADER_LINE_TEXT_COLLISION" for c in col_rep["collisions"])

    # 3. Intra-figure red polarity reversal (Panel a red=Negative vs Panel b red=Enriched)
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(8.0, 4.0))
    ax3a.scatter([1, 2], [1, 2], color="#D64045", label="Depleted (-)")
    ax3a.legend()
    ax3b.scatter([1, 2], [2, 1], color="#D64045", label="Enriched (+)")
    ax3b.legend()
    man3 = extract_figure_canvas_manifest(fig3)
    plt.close(fig3)
    assert any(h["rule_code"] == "INTRA_FIGURE_COLOR_POLARITY_REVERSAL" for h in man3["semantic_polarity_hits"])

    # 4. Volcano chromatic dots below BH-FDR=0.05 line (y=1.298 < 1.301)
    fig4, ax4 = plt.subplots(figsize=(5.5, 4.0))
    ax4.scatter([-1.5, -1.2, 1.3, 1.6], [1.297, 1.298, 1.298, 1.297], color="#D64045", label="Tum 7/7 (4)")
    ax4.axhline(-np.log10(0.05), ls="--", color="#333333")
    ax4.set_ylabel("-log10(Global BH-FDR)")
    ax4.legend()
    man4 = extract_figure_canvas_manifest(fig4)
    plt.close(fig4)
    assert any(h["rule_code"] == "VOLCANO_CHROMATIC_BELOW_FDR_CUTOFF" for h in man4["stat_graphics_hits"])


# 3e. audit_visual_bundle --pptx grounds projected width AND catches redundant inner English suptitle
def test_audit_visual_bundle_with_pptx_catches_shrink_and_redundant_suptitle(tmp_path: Path):
    fdir = tmp_path / "figures"
    fdir.mkdir()
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    ax.plot([1, 2, 3], [1, 4, 2], color="#4E79A7")
    ax.set_xlabel("X Metric", fontsize=8.0)
    ax.set_ylabel("Y Metric", fontsize=8.0)
    ax.tick_params(labelsize=7.8)
    fig.suptitle("Immune Barrier Remodeling Across Spatial Compartments", fontsize=11.0, fontweight="bold")
    plate_p = fdir / "fig_dup.png"
    savefig_verified(fig, plate_p, target_width_in=9.2, strict=False, write_manifest=True)
    plt.close(fig)

    pptx_p = tmp_path / "deck.pptx"
    _make_pptx_with_slide(
        pptx_p,
        plate_p.read_bytes(),
        width_in=7.2,  # shrunk from 9.2 -> 7.2 in (< 7.0 pt projected!)
        height_in=3.744,
        slide_title="Immune Barrier Remodeling Across Spatial Compartments in HCC",
    )
    rep = audit_visual_bundle(figures_dir=fdir, pptx_path=pptx_p, serial=True)
    codes = {f["rule_code"] for f in rep["findings"]}
    assert "EMBEDDED_WIDTH_SMALLER_THAN_DECLARED" in codes
    assert "PROJECTED_FONT_BELOW_7PT_IN_PPTX" in codes
    assert "REDUNDANT_INNER_SUPTITLE" in codes
