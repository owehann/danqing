"""Unit tests for Danqing v5.5.0 fixes (V4 P1-2, P1-3, P1-6, P1-9) & 5 new blind-spot gates."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

from danqing.image_forensics import verify_slides_sync
from danqing.rules.geometry_physics_rules import (
    check_leader_endpoint_text_center_collision,
    check_marker_apex_overlap,
    check_panel_spine_gutter_overflow,
    check_phantom_clip_footnote_glyph,
)
from danqing.rules.legend_alignment_rules import (
    check_legend_artist_parity,
    check_legend_diamond_aspect_parity,
    check_legend_marker_parity_mismatch,
    check_legend_size_key_scale_mismatch,
)
from danqing.scene_graph_v5 import extract_scene_graph_v1


def test_slides_sync_partial_blueprint_rejected(tmp_path: Path):
    sdir, pdir = tmp_path / "s", tmp_path / "p"
    sdir.mkdir()
    pdir.mkdir()
    Image.new("RGB", (32, 32), (255, 255, 255)).save(sdir / "slide_01.png")
    Image.new("RGB", (32, 32), (255, 255, 255)).save(pdir / "S01.png")
    bp = tmp_path / "bp.json"
    bp.write_text(json.dumps({"slides": [{"slide_num": 1, "figure_file": "S01.png"}, {"slide_num": 2, "figure_file": "S02.png"}]}), encoding="utf-8")
    rep = verify_slides_sync(sdir, pdir, blueprint_json=bp)
    assert rep["passed"] is False and rep["findings"][0]["rule_code"] == "SLIDE_SYNC_MISSING_EXPECTED_PAIR"


def test_legend_edgecolor_and_empty_data_styles():
    sc = {"axes": [{"axes_index": 0, "chart_archetype": "horizontal_forest_or_lollipop", "legend_handles": [{"label": "A", "marker": "o", "facecolor_hex": "#FFFFFF", "edgecolor_hex": "#BD493D", "hatch": ""}], "data_artist_styles": [{"label": "", "unlabeled": True, "marker": "o", "facecolor_hex": "#BD493D", "edgecolor_hex": "#03427F", "hatch": ""}], "plotted_points": []}]}
    assert any(h["mismatch_kind"] == "edgecolor_mismatch" for h in check_legend_marker_parity_mismatch(sc))
    sc_emp = {"axes": [{"axes_index": 0, "chart_archetype": "scatter_or_contour", "legend_handles": [{"label": "S1", "marker": "o", "facecolor_hex": "#000000", "edgecolor_hex": "#000000", "hatch": ""}], "data_artist_styles": []}]}
    assert check_legend_artist_parity(sc_emp)


def test_equal_zorder_sibling_axes_draw_order():
    fig = plt.figure(figsize=(4, 3), dpi=100)
    a0 = fig.add_axes([0.1, 0.1, 0.8, 0.8], zorder=1)
    a0.set_facecolor("#FFFFFF")
    a0.text(0.5, 0.5, "T0", color="#000000", transform=a0.transAxes, zorder=5)
    a1 = fig.add_axes([0.1, 0.1, 0.8, 0.8], zorder=1)
    a1.add_patch(mpatches.Rectangle((0, 0), 1, 1, transform=a1.transAxes, facecolor="#0F172A", zorder=1))
    sg = extract_scene_graph_v1(fig, output_file="z.png")
    plt.close(fig)
    t0 = [t for t in sg["axes"][0]["text_nodes"] if t["text"] == "T0"][0]
    assert t0["bg_hex"] == "#FFFFFF"


def test_v550_five_new_visual_gates_and_phantom_clip():
    # Phantom clip [lo, hi] + bars + vertical whisker
    ax = {"axes_index": 0, "axes_bbox_pt": [0, 0, 100, 100], "xlim": [-5, 5], "ylim": [-2, 6], "xlabel": "", "ylabel": "clipped [-1, 5]", "title": "", "text_nodes": [], "plotted_points": [], "whisker_segments_pt": [], "bars_pt": []}
    assert check_phantom_clip_footnote_glyph({"axes": [ax]})
    assert not check_phantom_clip_footnote_glyph({"axes": [dict(ax, bars_pt=[{"bbox_pt": [10, 25, 20, 87.5]}])]})

    # Size-key scale mismatch
    assert check_legend_size_key_scale_mismatch({"axes": [{"axes_index": 0, "legend_handles": [{"label": "|Δρ|=0.8", "marker": "o", "radius_pt": 2.9}], "plotted_points": [{"r_pt": 8.24}]}]})
    assert not check_legend_size_key_scale_mismatch({"axes": [{"axes_index": 0, "legend_handles": [{"label": "|Δρ|=0.8", "marker": "o", "radius_pt": 7.5}], "plotted_points": [{"r_pt": 8.24}]}]})

    # Leader endpoint text center collision
    assert check_leader_endpoint_text_center_collision({"axes": [{"axes_index": 0, "leader_line_segments": [{"p0_pt": [0, 0], "p1_pt": [50, 50]}], "annotation_arrows_pt": [], "text_nodes": [{"role": "axes_text", "text": "X", "bbox_pt": [30, 44, 70, 56], "has_bbox": False}]}]})
    assert not check_leader_endpoint_text_center_collision({"axes": [{"axes_index": 0, "leader_line_segments": [{"p0_pt": [0, 0], "p1_pt": [50, 50]}], "annotation_arrows_pt": [], "text_nodes": [{"role": "axes_text", "text": "X", "bbox_pt": [30, 44, 70, 56], "has_bbox": True}]}]})

    # Diamond aspect parity
    assert check_legend_diamond_aspect_parity({"axes": [], "figure_legends": [{"handles": [{"label": "D", "marker_aspect_ratio": 1.27}]}]})
    assert not check_legend_diamond_aspect_parity({"axes": [], "figure_legends": [{"handles": [{"label": "D", "marker_aspect_ratio": 1.0}]}]})

    # Gutter overflow > 1.0 pt
    assert check_panel_spine_gutter_overflow({"axes": [{"axes_index": 0, "axes_bbox_pt": [0, 0, 100, 100], "text_nodes": [{"role": "axes_text", "text": "A", "bbox_pt": [80, 10, 101.24, 20]}]}, {"axes_index": 1, "axes_bbox_pt": [120, 0, 220, 100], "text_nodes": []}]})
    assert not check_panel_spine_gutter_overflow({"axes": [{"axes_index": 0, "axes_bbox_pt": [0, 0, 100, 100], "text_nodes": [{"role": "axes_text", "text": "A", "bbox_pt": [80, 10, 100.8, 20]}]}, {"axes_index": 1, "axes_bbox_pt": [120, 0, 220, 100], "text_nodes": []}]})

    # Marker apex overlap
    assert check_marker_apex_overlap({"axes": [{"axes_index": 0, "chart_archetype": "horizontal_forest_or_lollipop", "plotted_points": [{"x_pt": 10, "y_pt": 10, "x_data": 1, "y_data": 1, "r_pt": 3.0, "style_key": "A", "marker": "^", "edgecolor_hex": "#111111"}, {"x_pt": 10, "y_pt": 15, "x_data": 1, "y_data": 2, "r_pt": 3.0, "style_key": "B", "marker": "v", "edgecolor_hex": "#BD493D"}]}]})
    assert not check_marker_apex_overlap({"axes": [{"axes_index": 0, "chart_archetype": "heatmap_or_bubble", "plotted_points": [{"x_pt": 10, "y_pt": 10, "x_data": 1, "y_data": 1, "r_pt": 3.0, "style_key": "A", "marker": "o", "edgecolor_hex": "#111111"}, {"x_pt": 10, "y_pt": 15, "x_data": 1, "y_data": 2, "r_pt": 3.0, "style_key": "B", "marker": "o", "edgecolor_hex": "#BD493D"}]}]})
