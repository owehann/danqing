"""Bidirectional TDD regression tests for Danqing v3.3.0 pixel/vector/sync gates and microscopy FP fix."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pikepdf
from PIL import Image, ImageDraw

import danqing
from danqing.cli import main as cli_main
from danqing.cross_modal_forensics import audit_pdf_fallback_fonts, audit_vector_cell_text_overflow
from danqing.evidence_shield import audit_vacuous_bind_claims
from danqing.image_forensics import verify_slides_sync
from danqing.mpl import bind_claim, extract_figure_canvas_manifest, savefig_verified
from danqing.visual_hygiene import (
    audit_microscopy_luminance,
    audit_plotting_script,
    check_figure_collisions,
)


def test_v3_3_0_version_sync():
    assert danqing.__version__ == "5.3.0"
    repo_root = Path(__file__).resolve().parents[1]
    assert json.loads((repo_root / "plugin.json").read_text(encoding="utf-8"))["version"] == "5.3.0"


def test_vector_cell_text_overflow_live_and_pdf(tmp_path: Path):
    # Bad heatmap: narrow cells (11 pt) with wide "Sep" text (~13.5 pt)
    fig, ax = plt.subplots(figsize=(2.2, 2.2), dpi=150)
    fig.subplots_adjust(left=0.45, right=0.80, bottom=0.25, top=0.88)
    mat = np.zeros((10, 5))
    ax.imshow(mat, aspect="auto", cmap="Blues")
    ax.set_xticks(range(5))
    ax.set_yticks(range(10))
    for i in range(10):
        for j in range(5):
            lbl = "Sep" if (i == 5 and j == 4) else "•"
            ax.text(j, i, lbl, ha="center", va="center", fontsize=8.0, color="#1E293B")
    rep = check_figure_collisions(fig)
    assert any(c["rule_code"] == "VECTOR_CELL_TEXT_OVERFLOW" for c in rep["collisions"])

    pdf_bad = tmp_path / "bad_heatmap.pdf"
    fig.savefig(pdf_bad)
    plt.close(fig)
    pdf_hits = audit_vector_cell_text_overflow(pdf_bad)
    assert any(h["rule_code"] == "VECTOR_CELL_TEXT_OVERFLOW" and h["text"] == "Sep" for h in pdf_hits)

    # Good heatmap: wide cells fitting "Sep" cleanly
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.0), dpi=150)
    ax2.imshow(np.zeros((4, 4)), aspect="auto", cmap="Blues")
    ax2.set_xticks(range(4))
    ax2.set_yticks(range(4))
    for i in range(4):
        for j in range(4):
            ax2.text(j, i, "Sep" if (i == 1 and j == 1) else "•", ha="center", va="center", fontsize=7.5)
    rep2 = check_figure_collisions(fig2)
    assert not any(c["rule_code"] == "VECTOR_CELL_TEXT_OVERFLOW" for c in rep2["collisions"])
    pdf_good = tmp_path / "good_heatmap.pdf"
    fig2.savefig(pdf_good)
    plt.close(fig2)
    assert audit_vector_cell_text_overflow(pdf_good) == []


def test_legend_data_curve_occlusion_and_spine_marker_bisection():
    # Bad: curve passes directly behind upper-right legend + marker sits on x=0 left spine
    fig, ax = plt.subplots(figsize=(4.0, 3.0), dpi=150)
    xs = np.linspace(0.0, 4.0, 40)
    ys = 2.0 * xs + 1.0
    ax.plot(xs, ys, label="Dual CF curve", color="#D64045", linewidth=2.0)
    ax.scatter([0.0, 2.0], [1.0, 5.0], s=40, color="#2B59C3", clip_on=False)
    ax.set_xlim(0.0, 4.0)
    ax.set_ylim(0.0, 10.0)
    ax.legend(loc="upper right", frameon=True)
    rep = check_figure_collisions(fig)
    plt.close(fig)
    rules = {c["rule_code"] for c in rep["collisions"]}
    assert "LEGEND_DATA_CURVE_OCCLUSION" in rules
    assert "SPINE_MARKER_BISECTION" in rules

    # Good: legend outside above plot + padded xlim/ylim
    fig2, ax2 = plt.subplots(figsize=(4.0, 3.0), dpi=150)
    ax2.plot(xs, ys, label="Dual CF curve", color="#D64045", linewidth=2.0)
    ax2.scatter([0.0, 2.0], [1.0, 5.0], s=40, color="#2B59C3")
    ax2.set_xlim(-0.4, 4.4)
    ax2.set_ylim(-0.8, 10.8)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.04), frameon=False)
    rep2 = check_figure_collisions(fig2)
    plt.close(fig2)
    rules2 = {c["rule_code"] for c in rep2["collisions"]}
    assert "LEGEND_DATA_CURVE_OCCLUSION" not in rules2
    assert "SPINE_MARKER_BISECTION" not in rules2


def test_legend_color_parity_blind_truncation_and_cjk_fallback_font(tmp_path: Path):
    # 1. Live legend color parity mismatch (plots red & blue bars, legend only shows red)
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(4.0, 3.0), dpi=150)
    ax.bar([0, 1], [3.0, 4.0], color=["#D64045", "#2B59C3"])
    ax.legend(handles=[Patch(facecolor="#D64045", label="Arm A/B")], loc="upper left")
    m = extract_figure_canvas_manifest(fig)
    plt.close(fig)
    assert any(h["rule_code"] == "LEGEND_COLOR_PARITY_MISMATCH" for h in m["stat_graphics_hits"])

    # Clean parity: both red and blue in legend
    fig2, ax2 = plt.subplots(figsize=(4.0, 3.0), dpi=150)
    ax2.bar([0, 1], [3.0, 4.0], color=["#D64045", "#2B59C3"])
    ax2.legend(
        handles=[Patch(facecolor="#D64045", label="Arm A"), Patch(facecolor="#2B59C3", label="Arm B")],
        loc="upper left",
    )
    m2 = extract_figure_canvas_manifest(fig2)
    plt.close(fig2)
    assert not any(h["rule_code"] == "LEGEND_COLOR_PARITY_MISMATCH" for h in m2["stat_graphics_hits"])

    # 2. Blind label slice truncation AST check
    bad_py = tmp_path / "trunc.py"
    bad_py.write_text(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(figsize=(5, 3))\n"
        "ax.bar([0, 1], [1, 2], label=str(g).replace('_', ' ')[:6].strip())\n"
        "ax.set_xticklabels([s[:6] for s in names])\n",
        encoding="utf-8",
    )
    rep_t = audit_plotting_script(bad_py)
    assert any(f["rule_code"] == "BLIND_LABEL_SLICE_TRUNCATION" for f in rep_t["findings"])

    good_py = tmp_path / "no_trunc.py"
    good_py.write_text(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(figsize=(5, 3))\n"
        "digest = sha256_hex[:8]\n"
        "ax.set_xticklabels([display_map.get(s, s) for s in names])\n",
        encoding="utf-8",
    )
    rep_g = audit_plotting_script(good_py)
    assert not any(f["rule_code"] == "BLIND_LABEL_SLICE_TRUNCATION" for f in rep_g["findings"])

    # 3. PDF CJK fallback font scanner (pikepdf synthetic font resource)
    bad_pdf = tmp_path / "cjk_font.pdf"
    with pikepdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(200, 200))
        font = pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"),
            Subtype=pikepdf.Name("/Type1"),
            BaseFont=pikepdf.Name("/PRIMAD+SIL-Hei-Med-Jian"),
        )
        page.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=font))
        pdf.save(bad_pdf)
    f_hits = audit_pdf_fallback_fonts(bad_pdf)
    assert any(h["rule_code"] == "CJK_OR_FALLBACK_FONT_ON_ENGLISH_CANVAS" for h in f_hits)

    good_pdf = tmp_path / "arial_font.pdf"
    with pikepdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(200, 200))
        font = pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"),
            Subtype=pikepdf.Name("/Type1"),
            BaseFont=pikepdf.Name("/FIMAFV+ArialMT"),
        )
        page.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=font))
        pdf.save(good_pdf)
    assert audit_pdf_fallback_fonts(good_pdf) == []


def test_vacuous_bind_claim_on_unplotted_entity():
    # Bad: plots CSF1/CSF1R only, silently binds unrelated GSE238264 null claim
    fig, ax = plt.subplots(figsize=(4.0, 3.0), dpi=150)
    ax.barh([0, 1], [0.4, 0.5], color="#2B59C3")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["CSF1", "CSF1R"])
    bind_claim(ax, "V15_FIG4A_GSE238264_BARRIER_NULL", metric="gse238264_barrier_g", value=-0.12)
    m = extract_figure_canvas_manifest(fig)
    plt.close(fig)
    assert any(h["rule_code"] == "VACUOUS_BIND_CLAIM_ON_UNPLOTTED_ENTITY" for h in m["semantic_polarity_hits"])

    # Good: GSE238264 is explicitly plotted and labeled
    fig2, ax2 = plt.subplots(figsize=(4.0, 3.0), dpi=150)
    ax2.barh([0, 1], [0.4, -0.12], color="#2B59C3")
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["CSF1", "GSE238264 Barrier"])
    bind_claim(ax2, "V15_FIG4A_GSE238264_BARRIER_NULL", metric="gse238264_barrier_g", value=-0.12)
    m2 = extract_figure_canvas_manifest(fig2)
    plt.close(fig2)
    assert not any(h["rule_code"] == "VACUOUS_BIND_CLAIM_ON_UNPLOTTED_ENTITY" for h in m2["semantic_polarity_hits"])


def test_verify_slides_sync_cli_zero_pixel_and_stale_detection(tmp_path: Path, capsys):
    slides_dir = tmp_path / "slides"
    plates_dir = tmp_path / "plates"
    slides_dir.mkdir()
    plates_dir.mkdir()

    # Create a clean 400x500 plate with dark text/boxes
    plate = Image.new("RGB", (400, 500), (255, 255, 255))
    dr = ImageDraw.Draw(plate)
    dr.rectangle([40, 40, 360, 120], fill=(30, 50, 90))
    dr.rectangle([40, 200, 220, 260], fill=(180, 40, 40))
    plate_p = plates_dir / "Main_Fig3.png"
    plate.save(plate_p)

    # Synced slide: downscaled plate embedded on white slide canvas + thin footer below gap
    slide_ok = Image.new("RGB", (300, 420), (255, 255, 255))
    resized = plate.resize((260, 325), Image.Resampling.LANCZOS)
    slide_ok.paste(resized, (20, 10))
    dr_f = ImageDraw.Draw(slide_ok)
    dr_f.rectangle([20, 400, 200, 406], fill=(120, 120, 120))  # footer below whitespace gap
    slide_ok.save(slides_dir / "slide_04.png")

    rep_ok = verify_slides_sync(slides_dir, plates_dir, allow_positional_fallback=True)
    assert rep_ok["passed"] is True
    assert rep_ok["comparisons"][0]["total_ink_diff_px"] == 0

    # Stale slide: add extra ink block (~100 px) mimicking stale "P=0.018" vs "P=0.02"
    slide_bad = slide_ok.copy()
    dr_b = ImageDraw.Draw(slide_bad)
    dr_b.rectangle([200, 180, 220, 195], fill=(20, 20, 20))
    slide_bad.save(slides_dir / "slide_04.png")

    rc = cli_main(
        [
            "verify-slides-sync",
            "--slides-dir", str(slides_dir),
            "--plates-dir", str(plates_dir),
            "--allow-positional-fallback",
            "--fail-on-anomaly",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert out["passed"] is False
    assert out["findings"][0]["rule_code"] == "STALE_LIVE_SLIDE_IMAGE"
    assert out["findings"][0]["total_ink_diff_px"] > 0


def test_microscopy_luminance_skips_heatmaps_and_keeps_brightfield(tmp_path: Path):
    # Two synthetic heatmaps/scorecards with high IQR and >22 luminance jump -> MUST be skipped (0 FP)
    hm1 = tmp_path / "ed7c_hcc_tissue_scorecard.png"
    hm2 = tmp_path / "ed8a_epv_sensitivity_matrix.png"
    arr1 = np.full((128, 128, 3), 255, dtype=np.uint8)
    arr1[16:112, 16:64] = (60, 90, 130)
    arr1[16:112, 64:112] = (180, 70, 65)
    Image.fromarray(arr1).save(hm1)

    arr2 = np.full((128, 128, 3), 255, dtype=np.uint8)
    arr2[16:112, 16:64] = (190, 210, 225)
    arr2[16:112, 64:112] = (230, 195, 160)
    Image.fromarray(arr2).save(hm2)

    rep_hm = audit_microscopy_luminance([hm1, hm2])
    assert rep_hm["passed"] is True
    assert all(e["skipped_non_photographic"] for e in rep_hm["evaluated_images"])

    # Two genuine textured brightfield H&E micrographs with big luminance jump -> MUST still flag
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:128, 0:128]
    tex = 14.0 * np.sin(xx / 4.0) * np.cos(yy / 5.0) + rng.normal(0.0, 9.0, (128, 128))
    he1 = tmp_path / "he_roi_a.png"
    he2 = tmp_path / "he_roi_b.png"
    img1 = np.clip(155.0 + tex, 0, 255).astype(np.uint8)
    img2 = np.clip(75.0 + tex, 0, 255).astype(np.uint8)
    Image.fromarray(np.stack([img1, img1, img1], axis=-1)).save(he1)
    Image.fromarray(np.stack([img2, img2, img2], axis=-1)).save(he2)

    rep_he = audit_microscopy_luminance([he1, he2])
    assert rep_he["passed"] is False
    codes = {f["rule_code"] for f in rep_he["findings"]}
    assert "MICROSCOPY_LUMINANCE_DISCONTINUITY" in codes
    assert "MICROSCOPY_LOW_LUMINANCE" in codes
