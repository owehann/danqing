"""Danqing v6.0.0 Correct-by-Construction Primitives & R117 Seat V4 Closure Tests."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

CORE_DIR = Path(__file__).resolve().parent.parent / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import danqing  # noqa: E402
from danqing import (  # noqa: E402
    draw_callout_leader,
    draw_ci_whisker,
    draw_hatched_patch,
    draw_paired_transition,
)
from danqing.render_probes_v350 import audit_script_v350_anti_gaming, extract_render_truth_probes  # noqa: E402
from danqing.rules import run_registered_visual_rules  # noqa: E402
from danqing.rules.geometry_physics_rules import check_phantom_clip_footnote_glyph  # noqa: E402
from danqing.rules.legend_alignment_rules import (  # noqa: E402
    check_legend_artist_parity,
    check_legend_hatch_phase_invisible_swatch,
    check_legend_size_key_scale_mismatch,
)
from danqing.scene_graph_v5 import extract_scene_graph_v1 as extract_scene_graph  # noqa: E402


def test_primitives_v6_real_mpl_scene_graph_and_zero_occlusion() -> None:
    fig, ax = plt.subplots(figsize=(6.0, 3.5), dpi=150)
    draw_ci_whisker(ax, 1.0, 1.8, 1.2, 2.6, color="#2B59C3", label="Single CI")
    draw_paired_transition(
        ax,
        2.0,
        2.63,
        1.74,
        from_ci=(1.40, 4.90),
        to_ci=(0.82, 3.69),
        from_label="csHR",
        to_label="FG sHR",
    )
    ax.scatter([1.8], [1.0], s=18, color="#2B59C3", zorder=5)
    draw_callout_leader(ax, (1.8, 1.0), (2.9, 0.72), "Est. 1.8", claim_id="C1")
    hp = draw_hatched_patch("#DCE6F2", "#2B59C3", hatch="///", label="Hatched")
    ax.legend(handles=[hp], loc="upper right", fontsize=7.5)
    ax.set_xlim(0.5, 5.2)
    ax.set_ylim(0.3, 2.8)
    ax.set_title("Paired transition & leader")

    sg = extract_scene_graph(fig)
    ax_sg = sg["axes"][0]
    leaders = [ln for ln in (ax_sg.get("leader_line_segments") or []) if ln.get("is_leader") is True]
    assert len(leaders) >= 1, f"Expected dq:callout_leader -> is_leader=True, got {ax_sg.get('leader_line_segments')}"

    findings, _ = run_registered_visual_rules(sg, stage="scene_graph")
    codes = {f["rule_code"] for f in findings}
    assert "ARROW_MASKS_CI_WHISKER_BOUND" not in codes
    assert "COLLINEAR_WHISKER_CONTINUATION_INFLATES_CI" not in codes
    assert danqing.__version__ == "6.2.5"
    plt.close(fig)


def test_p0_2_render_probes_no_out_stem_or_string_literal_bypass(tmp_path: Path) -> None:
    import ast

    sc1 = tmp_path / "render_fig1.py"
    src1 = 'import matplotlib.pyplot as plt\nDANQING_OUT_STEM = "fig1"\nplt.savefig("fig1.png")\n'
    sc1.write_text(src1, encoding="utf-8")
    f1 = audit_script_v350_anti_gaming(src1, ast.parse(src1), sc1)
    assert any(x["rule_code"] == "BARE_SAVEFIG_WITHOUT_VERIFIED" for x in f1)

    sc2 = tmp_path / "render_fig2.py"
    src2 = 'import matplotlib.pyplot as plt\nDOC = "# DANQING_INTERNAL_ONLY: fake rationale inside string literal"\nplt.savefig("fig2.png")\n'
    sc2.write_text(src2, encoding="utf-8")
    f2 = audit_script_v350_anti_gaming(src2, ast.parse(src2), sc2)
    assert any(x["rule_code"] == "BARE_SAVEFIG_WITHOUT_VERIFIED" for x in f2)


def test_p1_11_paired_unchanged_lines_and_draw_exception() -> None:
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.set_title("Change (n=4 paired)")
    # 3 lines including 1 flat unchanged line (y1 == y0, x1 != x0)
    ax.plot([0, 1], [1.0, 1.5], color="#0F172A")
    ax.plot([0, 1], [2.0, 2.0], color="#0F172A")
    ax.plot([0, 1], [3.0, 2.5], color="#0F172A")
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(0.5, 3.5)
    rep = extract_render_truth_probes(fig, {})
    assert any(h["rule_code"] == "PLOTTED_N_VS_LABEL_MISMATCH" and "3 paired" in h["detail"] for h in rep["hits"])
    plt.close(fig)


def test_p1_12_phantom_clip_checks_clipped_axis_only() -> None:
    scene = {
        "_file_name": "test.scene_graph.v1.json",
        "figure_texts": [{"text": "† clipped at y=±5"}],
        "axes": [
            {
                "axes_index": 0,
                "xlabel": "Category index",
                "ylabel": "Delta† (clip±5)",
                "title": "Test",
                "xlim": [0, 6],
                "ylim": [-2, 2],
                # x_data=5 matches clip±5, but clipped axis is y where max |y| = 1.0!
                "plotted_points": [{"x_data": 5.0, "y_data": 1.0}],
                "text_nodes": [{"role": "ylabel", "text": "Delta† (clip±5)"}],
                "whisker_segments_pt": [],
                "bars_pt": [],
            }
        ],
    }
    hits = check_phantom_clip_footnote_glyph(scene)
    assert len(hits) == 1 and hits[0]["rule_code"] == "PHANTOM_CLIP_FOOTNOTE_GLYPH"


def test_p1_13_unlabeled_parity_min_size_ratio_and_svg_lowercase_hatch(tmp_path: Path) -> None:
    # Unlabeled artists mismatching legend color
    sc_par = {
        "_file_name": "p.json",
        "axes": [
            {
                "axes_index": 0,
                "chart_archetype": "scatter_or_contour",
                "legend_handles": [{"label": "Red group", "marker": "o", "facecolor_hex": "#D64045", "edgecolor_hex": "#0F172A", "hatch": ""}],
                "data_artist_styles": [{"label": "", "unlabeled": True, "marker": "o", "facecolor_hex": "#2B59C3", "edgecolor_hex": "#0F172A", "hatch": ""}],
                "plotted_points": [{"marker": "o", "facecolor_hex": "#2B59C3", "edgecolor_hex": "#0F172A"}],
            }
        ],
    }
    assert any(h["rule_code"] == "LEGEND_ARTIST_PARITY_MISMATCH" for h in check_legend_artist_parity(sc_par))

    # Min radius mismatch while max radius matches!
    sc_sz = {
        "_file_name": "sz.json",
        "axes": [
            {
                "axes_index": 0,
                "legend_handles": [
                    {"label": "size = 10%", "marker": "o", "radius_pt": 1.0},
                    {"label": "size = 80%", "marker": "o", "radius_pt": 6.0},
                ],
                "plotted_points": [{"r_pt": 3.0}, {"r_pt": 6.0}],
            }
        ],
    }
    sz_hits = check_legend_size_key_scale_mismatch(sc_sz)
    assert len(sz_hits) == 1 and sz_hits[0]["bound_checked"] == "min"

    # SVG lowercase m/l hatch pattern parser (line sits outside swatch inset -> caught!)
    svg_p = tmp_path / "hatch_lc.svg"
    svg_p.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<defs><pattern id="pat1" patternUnits="userSpaceOnUse" width="10" height="10">'
        '<path d="m 0 0 h 10 v 0.2"/></pattern></defs>'
        '<g id="axes_1"><g id="legend_1"><g id="patch_1">'
        '<path d="M 2 2 L 10 2 L 10 10 L 2 10 Z" style="fill: url(#pat1); stroke-width: 0.6;"/>'
        '</g></g></g></svg>',
        encoding="utf-8",
    )
    h_hits = check_legend_hatch_phase_invisible_swatch({"_file_name": "hatch_lc.svg", "_svg_path": str(svg_p)})
    assert len(h_hits) == 1 and h_hits[0]["rule_code"] == "LEGEND_HATCH_PHASE_INVISIBLE_SWATCH"


def test_archetype_classifier_vbar_stacked_and_onecol_heatmap() -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9, 3))
    # 1. Common-bottom vertical bar chart built with raw Rectangle patches
    ax1.add_patch(Rectangle((0.0, 0.0), 0.6, 2.0, facecolor="#2B59C3"))
    ax1.add_patch(Rectangle((1.0, 0.0), 0.6, 3.5, facecolor="#D64045"))
    ax1.set_xlim(-0.2, 2.0)
    ax1.set_ylim(0, 4.0)
    # 2. Stacked vertical bar chart built with raw Rectangle patches
    ax2.add_patch(Rectangle((0.0, 0.0), 0.6, 1.5, facecolor="#2B59C3"))
    ax2.add_patch(Rectangle((0.0, 1.5), 0.6, 1.0, facecolor="#D64045"))
    ax2.set_xlim(-0.2, 1.0)
    ax2.set_ylim(0, 3.0)
    # 3. 1-column heatmap built with raw Rectangle patches
    ax3.add_patch(Rectangle((0.0, 0.0), 0.8, 0.8, facecolor="#2B59C3"))
    ax3.add_patch(Rectangle((0.0, 1.0), 0.8, 0.8, facecolor="#D64045"))
    ax3.set_xlim(-0.2, 1.2)
    ax3.set_ylim(-0.2, 2.0)

    sg = extract_scene_graph(fig)
    assert sg["axes"][0]["chart_archetype"] == "vertical_bar_or_waterfall"
    assert sg["axes"][1]["chart_archetype"] == "vertical_bar_or_waterfall"
    assert sg["axes"][2]["chart_archetype"] == "heatmap_or_bubble"
    plt.close(fig)
