"""Real Matplotlib end-to-end integration tests for Danqing v5.10.0 (V4 P0-1/P0-2/P2-2/P2-3/P2-5 + 3 new zero-FP gates)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

import danqing  # noqa: E402
from danqing.mpl import savefig_verified  # noqa: E402
from danqing.rules import evaluate_scene_graph  # noqa: E402
from danqing.rules.geometry_physics_rules import (  # noqa: E402
    check_adjacent_xtick_fusion,
    check_arrow_occluded_by_text_bbox,
    check_collinear_leader_inflates_errorbar,
    check_cross_axes_xtick_title_collision,
    check_leader_crosses_whisker_tip,
    check_marker_occludes_adjacent_ci_whisker,
)
from danqing.rules.legend_alignment_rules import (  # noqa: E402
    check_legend_diamond_aspect_parity,
    check_legend_hatch_phase_invisible_swatch,
)
from danqing.scene_graph_v5 import extract_scene_graph_v1  # noqa: E402
from danqing.visual_hygiene import verify_figure_provenance_bundle  # noqa: E402


def test_version_5100():
    assert danqing.__version__ == "5.10.0"


def _export_real_sg(fig: plt.Figure, out_png: Path) -> tuple[dict, Path]:
    svg_p = out_png.with_suffix(".svg")
    fig.savefig(svg_p, format="svg")
    fig.savefig(out_png, dpi=150)
    sg = extract_scene_graph_v1(fig, output_file=str(out_png))
    sg["_svg_path"] = str(svg_p)
    sg["_file_name"] = out_png.name
    plt.close(fig)
    return sg, svg_p


def test_real_mpl_v4_p0_1_rotated_xtick_serialization_and_skip(tmp_path: Path):
    fig, ax = plt.subplots(figsize=(2.4, 2.0))
    ax.bar([0, 1, 2], [2, 4, 3], color="#2B59C3")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["LongCategoryAlpha", "LongCategoryBeta", "LongCategoryGamma"], rotation=45, ha="right", fontsize=8)
    fig.subplots_adjust(bottom=0.35)
    sg, _ = _export_real_sg(fig, tmp_path / "rot45.png")

    xts = [t for t in sg["axes"][0]["text_nodes"] if t["role"] == "xticklabel"]
    assert len(xts) == 3
    for t in xts:
        assert "rotation" in t and abs(t["rotation"] - 45.0) < 0.5
    assert check_adjacent_xtick_fusion(sg) == []


def test_real_mpl_v4_p0_2_alpha_zorder_leaders_and_arrow_occlusion(tmp_path: Path):
    # 1. Transparent ErrorbarContainer whiskers, invisible arrow, and arrow ABOVE text bbox MUST NOT fire
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    eb = ax.errorbar([1.0], [2.0], yerr=[0.8], fmt="o", color="#2B59C3", alpha=0.02)
    arr_inv = FancyArrowPatch((0.5, 1.0), (1.5, 3.0), arrowstyle="->", color="#D64045", alpha=0.02, zorder=1)
    ax.add_patch(arr_inv)
    ax.text(1.0, 2.0, "BG", bbox=dict(facecolor="#FFFFFF", alpha=1.0, edgecolor="#0F172A"), ha="center", va="center", zorder=1)
    arr_above = FancyArrowPatch((0.2, 2.0), (1.8, 2.0), arrowstyle="->", color="#2B59C3", alpha=1.0, zorder=10)
    ax.add_patch(arr_above)
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.5, 3.5)
    sg_clean, _ = _export_real_sg(fig, tmp_path / "p02_clean.png")

    assert all(w["alpha"] <= 0.05 and "zorder" in w for w in sg_clean["axes"][0]["whisker_segments_pt"])
    assert all("alpha" in a and "zorder" in a for a in sg_clean["axes"][0]["arrows"])
    assert check_collinear_leader_inflates_errorbar(sg_clean) == []
    assert check_arrow_occluded_by_text_bbox(sg_clean) == []

    # 2. Visible arrow drawn BELOW opaque text bbox MUST fire!
    fig2, ax2 = plt.subplots(figsize=(4.0, 2.8))
    arr_below = FancyArrowPatch((0.5, 2.0), (1.5, 2.0), arrowstyle="->", color="#2B59C3", alpha=1.0, zorder=1)
    ax2.add_patch(arr_below)
    ax2.text(1.0, 2.0, "COVER", bbox=dict(facecolor="#FFFFFF", alpha=1.0, edgecolor="#0F172A"), ha="center", va="center", zorder=6)
    ax2.set_xlim(0.0, 2.0)
    ax2.set_ylim(0.5, 3.5)
    sg_occ, _ = _export_real_sg(fig2, tmp_path / "p02_occ.png")
    occ_hits = check_arrow_occluded_by_text_bbox(sg_occ)
    assert len(occ_hits) == 1 and occ_hits[0]["rule_code"] == "ARROW_OCCLUDED_BY_TEXT_BBOX"

    # 3. Real Matplotlib vertical enclosing annotation_arrow leader over ErrorbarContainer whisker MUST fire!
    fig3, ax3 = plt.subplots(figsize=(3.5, 2.8))
    ax3.errorbar([1.0], [2.0], yerr=[0.4], fmt="none", ecolor="#2B59C3", elinewidth=1.5, alpha=1.0)
    ax3.annotate(
        "",
        xy=(1.0, 2.9),
        xytext=(1.0, 1.1),
        arrowprops=dict(arrowstyle="-", color="#2B59C3", lw=1.0),
    )
    ax3.set_xlim(0.0, 2.0)
    ax3.set_ylim(0.5, 3.5)
    sg_enc, _ = _export_real_sg(fig3, tmp_path / "p02_enclosing.png")
    assert any(ld.get("is_leader") is True and ld.get("role") == "leader" for ld in sg_enc["axes"][0]["leader_line_segments"])
    enc_hits = check_collinear_leader_inflates_errorbar(sg_enc)
    assert any(h["kind"] == "enclosing_leader_segment" for h in enc_hits)

    # 4. Real Matplotlib paired slopegraph connectors MUST be tagged role='connector', is_leader=False
    fig4, ax4 = plt.subplots(figsize=(3.5, 2.5))
    ax4.plot([0, 1], [1, 2], color="#2B59C3", lw=1.0)
    ax4.set_xlim(-0.5, 1.5)
    ax4.set_ylim(0.0, 3.0)
    sg_slope, _ = _export_real_sg(fig4, tmp_path / "p02_slope.png")
    lds_s = sg_slope["axes"][0]["leader_line_segments"]
    assert len(lds_s) == 1
    assert lds_s[0]["is_leader"] is False and lds_s[0]["role"] == "connector"
    assert check_leader_crosses_whisker_tip(sg_slope) == []


def test_real_mpl_cross_axes_xtick_ylabel_collision(tmp_path: Path):
    fig = plt.figure(figsize=(5.0, 2.6))
    ax0 = fig.add_axes([0.10, 0.25, 0.36, 0.35])
    ax0.plot([0, 1], [0, 1])
    ax0.set_xticks([0.0, 1.0])
    ax0.set_xticklabels(["−1.0", "−0.5"], fontsize=9)
    ax1 = fig.add_axes([0.54, 0.04, 0.38, 0.44])
    ax1.plot([0, 1], [0, 1])
    ax1.set_ylabel("Spearman ρ vs HLA-DR", fontsize=9)
    sg_hit, _ = _export_real_sg(fig, tmp_path / "cross_hit.png")
    hits = check_cross_axes_xtick_title_collision(sg_hit)
    assert any(h["rule_code"] == "CROSS_AXES_XTICK_TITLE_COLLISION" and h["target_role"] == "ylabel" for h in hits)

    # Spaced cleanly -> 0 FP
    fig_ok = plt.figure(figsize=(6.0, 2.6))
    axa = fig_ok.add_axes([0.10, 0.25, 0.30, 0.6])
    axa.plot([0, 1], [0, 1])
    axb = fig_ok.add_axes([0.58, 0.25, 0.30, 0.6])
    axb.plot([0, 1], [0, 1])
    axb.set_ylabel("Spearman ρ", fontsize=9)
    sg_ok, _ = _export_real_sg(fig_ok, tmp_path / "cross_ok.png")
    assert check_cross_axes_xtick_title_collision(sg_ok) == []


def test_real_mpl_marker_occludes_adjacent_ci_whisker(tmp_path: Path):
    # Bad: two close points with large marker radius occluding adjacent CI whisker
    fig, ax = plt.subplots(figsize=(3.0, 2.5))
    ax.plot([0.0, 0.0], [0.5, 2.5], color="#2B59C3", lw=1.5)
    ax.plot([0.05, 0.05], [0.6, 2.6], color="#D64045", lw=1.5)
    ax.scatter([0.0], [1.5], s=90, color="#2B59C3", edgecolor="#0F172A", zorder=4)
    ax.scatter([0.05], [1.6], s=60, color="#FFFFFF", edgecolor="#D64045", zorder=4)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(0.0, 3.0)
    sg_bad, _ = _export_real_sg(fig, tmp_path / "mw_bad.png")
    hits = check_marker_occludes_adjacent_ci_whisker(sg_bad)
    assert len(hits) >= 1 and all(h["rule_code"] == "MARKER_OCCLUDES_ADJACENT_CI_WHISKER" for h in hits)

    # Good: stacked beeswarm (>= 3 markers at same x) -> 0 FP!
    fig_sw, ax_sw = plt.subplots(figsize=(3.0, 2.5))
    ax_sw.plot([0.02, 0.02], [0.2, 2.8], color="#2B59C3", lw=1.2)
    ax_sw.scatter([0.0, 0.0, 0.0], [0.8, 1.5, 2.2], s=60, color="#2B59C3", zorder=4)
    ax_sw.set_xlim(-1.0, 1.0)
    ax_sw.set_ylim(0.0, 3.0)
    sg_sw, _ = _export_real_sg(fig_sw, tmp_path / "mw_swarm.png")
    assert check_marker_occludes_adjacent_ci_whisker(sg_sw) == []


def test_real_mpl_legend_hatch_phase_invisible_vs_visible(tmp_path: Path):
    # Render a real figure with a legend hatched patch, then verify phase-miss detection on SVG
    fig, ax = plt.subplots(figsize=(4.0, 2.5))
    ax.bar([0], [1], color="#FFFFFF", edgecolor="#0F172A", hatch="///", label="Hatched")
    ax.legend(loc="upper right", handlelength=0.8, handleheight=0.6)
    sg, svg_p = _export_real_sg(fig, tmp_path / "hatch_base.png")
    svg_txt = svg_p.read_text(encoding="utf-8")

    # Replace pattern lines inside the generated SVG so one test has 0 lines crossing swatch interior
    import re
    pat_m = re.search(r'<pattern id="([^"]+)"[^>]*>.*?<path d="([^"]+)"', svg_txt, re.DOTALL)
    assert pat_m is not None
    # Shift lines far out of tile -> blank swatch!
    svg_miss = svg_txt.replace(pat_m.group(2), "M -500 -500 L -490 -510")
    miss_p = tmp_path / "hatch_miss.svg"
    miss_p.write_text(svg_miss, encoding="utf-8")
    sg_miss = dict(sg, _svg_path=str(miss_p), _file_name="hatch_miss.svg")
    miss_hits = check_legend_hatch_phase_invisible_swatch(sg_miss)
    assert len(miss_hits) == 1 and miss_hits[0]["rule_code"] == "LEGEND_HATCH_PHASE_INVISIBLE_SWATCH"

    # Dense lines covering [0, 72]x[0, 72] -> visible -> 0 FP!
    dense_d = " ".join(f"M -36 {36 + k} L {36 + k} -36" for k in range(-72, 145, 3))
    svg_ok = svg_txt.replace(pat_m.group(2), dense_d)
    ok_p = tmp_path / "hatch_ok.svg"
    ok_p.write_text(svg_ok, encoding="utf-8")
    sg_ok = dict(sg, _svg_path=str(ok_p), _file_name="hatch_ok.svg")
    assert check_legend_hatch_phase_invisible_swatch(sg_ok) == []


def test_v4_p2_2_diamond_proximity_matching_not_index_slicing(tmp_path: Path):
    svg_p = tmp_path / "two_diamonds.svg"
    # First diamond in SVG is DISTORTED (W=10, H=4 -> AR=2.5) at y=10 (mpl y=90).
    # Second diamond in SVG is SQUARE (W=4, H=4 -> AR=1.0) at y=50 (mpl y=50).
    # Live checked handle matches ONLY the SECOND diamond -> index slicing would wrongly skip the distorted first diamond!
    svg_p.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<g id="axes_1"><g id="legend_1">'
        '<path d="M 20 8 L 25 10 L 20 12 L 15 10 Z"/>'
        '<path d="M 20 48 L 22 50 L 20 52 L 18 50 Z"/>'
        '</g></g></svg>',
        encoding="utf-8",
    )
    sg = {
        "_svg_path": str(svg_p),
        "axes": [{
            "axes_index": 0,
            "legend_handles": [{
                "label": "square_ok",
                "marker_aspect_ratio": 1.0,
                "diamond_bbox_pt": [18.0, 48.0, 22.0, 52.0],
            }],
        }],
    }
    hits = check_legend_diamond_aspect_parity(sg)
    assert len(hits) == 1 and hits[0]["rule_code"] == "LEGEND_DIAMOND_ASPECT_PARITY"
    assert abs(hits[0]["aspect_ratio"] - 2.5) < 0.05


def test_v4_p2_3_cert_child_canvas_sha_and_dict_validation(tmp_path: Path):
    fig_dir = tmp_path / "figs"
    fig_dir.mkdir()
    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    ax.plot([0, 1], [0, 1], color="#2B59C3")
    fig.subplots_adjust(left=0.22, bottom=0.24, right=0.95, top=0.92)
    png_p = fig_dir / "fig_a.png"
    savefig_verified(fig, png_p, strict=True)
    plt.close(fig)

    # Write child manifests referenced by .cert.json (remove direct .canvas.json so .cert.json is evaluated!)
    child_p = fig_dir / "child_bad.canvas.json"
    child_payload = {"output_file": "child.png", "strict_passed": True, "manifest_sha256": "0" * 64}
    child_p.write_text(json.dumps(child_payload), encoding="utf-8")

    child_list_p = fig_dir / "child_list.canvas.json"
    child_list_p.write_text("[]", encoding="utf-8")

    png_canvas_p = Path(f"{png_p}.canvas.json")
    if png_canvas_p.is_file():
        png_canvas_p.unlink()
    png_sha = hashlib.sha256(png_p.read_bytes()).hexdigest()
    cert_p = png_p.with_suffix(".cert.json")
    cert_p.write_text(json.dumps({
        "output_sha256": png_sha,
        "strict_passed": True,
        "inputs": [
            {"canvas_manifest": str(child_p)},
            {"canvas_manifest": str(child_list_p)},
        ],
    }), encoding="utf-8")

    rep = verify_figure_provenance_bundle(fig_dir)
    codes = {f["rule_code"] for f in rep["findings"]}
    assert "CANVAS_MANIFEST_SHA_MISMATCH" in codes
    assert "UNREADABLE_CHILD_CANVAS_MANIFEST" in codes
    assert rep["passed"] is False


def test_v4_p2_5_full_scene_graph_rule_registry_executes_new_rules(tmp_path: Path):
    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    ax.plot([0, 1], [0, 1])
    sg, _ = _export_real_sg(fig, tmp_path / "clean_reg.png")
    ev = evaluate_scene_graph(sg, file_name="clean_reg.png", svg_path=sg["_svg_path"])
    assert "CROSS_AXES_XTICK_TITLE_COLLISION" in ev["rules_executed"]
    assert "LEGEND_HATCH_PHASE_INVISIBLE_SWATCH" in ev["rules_executed"]
    assert "MARKER_OCCLUDES_ADJACENT_CI_WHISKER" in ev["rules_executed"]
    assert ev["passed"] is True
