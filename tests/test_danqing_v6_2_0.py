"""Real Matplotlib regression tests for Danqing v6.2.0 (V6 P0-1/P1-1, V4 P1-7/P1-8, P2-6/7/8)."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pytest

from danqing import primitives_v6
from danqing.rules.geometry_physics_rules import (
    check_ci_whisker_buried_under_marker,
    check_leader_crosses_whisker_shaft,
    check_marker_occludes_adjacent_ci_whisker,
    check_text_halo_whisker_occlusion,
    check_text_or_halo_refline_or_whisker_occlusion,
    check_transition_arrow_inverted_or_collapsed,
)
from danqing.scene_graph_v5 import extract_scene_graph_v1
from danqing.visual_hygiene import audit_visual_bundle


def _parse_svg_arrow_vec(svg_text: str, gid: str) -> tuple[float, float, float, float]:
    """Extract rendered SVG shaft start/end `(x0, y0, x1, y1)` from `<g id="..."> <path d="M ... Q/L ..."/>`."""
    m_g = re.search(rf'<g id="{re.escape(gid)}">\s*<path d="([^"]+)"', svg_text)
    assert m_g, f"Missing SVG path for group {gid}"
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", m_g.group(1))]
    assert len(nums) >= 4, f"Unexpected SVG path numbers: {nums}"
    return nums[0], nums[1], nums[-2], nums[-1]


def test_post_layout_log_scale_paired_transition_forward_svg_and_detects_inversion() -> None:
    # 1. Exact V6 P0-1 scenario: draw_paired_transition FIRST, set_xlim(0.2, 10) AFTER on log axis, 2.07 -> 1.81!
    fig, ax = plt.subplots(figsize=(3.2, 2.2), dpi=100)
    ax.set_xscale("log")
    res = primitives_v6.draw_paired_transition(
        ax,
        y_center=1.0,
        x_from=2.07,
        x_to=1.81,
        from_ci=(1.5, 2.9),
        to_ci=(1.3, 2.5),
        stagger=0.06,
        claim_id="LOG_PAIR_OK",
    )
    ax.set_xlim(0.2, 10.0)
    ax.set_ylim(0.0, 2.0)

    # Non-finite zorder must raise ValueError (P2-6)
    with pytest.raises(ValueError):
        primitives_v6.draw_paired_transition(ax, 1.0, 1.5, 2.0, zorder=float("nan"))

    fig.canvas.draw()
    arr = res["arrow"]
    sp = ax.transData.transform((2.07, 1.06))
    ep = ax.transData.transform((1.81, 0.94))
    dist_pt = math.hypot(ep[0] - sp[0], ep[1] - sp[1]) * (72.0 / fig.dpi)
    assert arr.shrinkA + arr.shrinkB < 0.50 * dist_pt

    # Verify rendered SVG <path> shaft vector is strictly forward (cos > 0.99; flip SVG y sign!)
    buf = io.StringIO()
    fig.savefig(buf, format="svg")
    x0, y0, x1, y1 = _parse_svg_arrow_vec(buf.getvalue(), "dq:transition_arrow:LOG_PAIR_OK")
    ux, uy = float(ep[0] - sp[0]), -float(ep[1] - sp[1])
    rx, ry = x1 - x0, y1 - y0
    cos_svg = (ux * rx + uy * ry) / (math.hypot(ux, uy) * math.hypot(rx, ry))
    assert cos_svg > 0.99, f"SVG shaft not forward: cos={cos_svg}"

    sg = extract_scene_graph_v1(fig, output_file="log_pair.png")
    ar_sg = sg["axes"][0]["arrows"][0]
    assert ar_sg["shaft_cos"] > 0.99
    assert ar_sg["shaft_inverted_or_collapsed"] is False
    assert check_transition_arrow_inverted_or_collapsed(sg) == []
    plt.close(fig)

    # 2. Artificially over-shrunk/inverted transition arrow MUST be detected by scene_graph_v5!
    fig2, ax2 = plt.subplots(figsize=(3.2, 2.2), dpi=100)
    ax2.set_xscale("log")
    ax2.set_xlim(0.2, 10.0)
    ax2.set_ylim(0.0, 2.0)
    bad_arrow = mpatches.FancyArrowPatch(
        (2.07, 1.06),
        (1.81, 0.94),
        arrowstyle="-|>,head_length=3.6,head_width=2.2",
        shrinkA=8.0,
        shrinkB=8.0,
        mutation_scale=1.0,
    )
    bad_arrow.set_gid("dq:transition_arrow:BAD_INV")
    setattr(bad_arrow, "_danqing_role", "transition_arrow")
    ax2.add_patch(bad_arrow)
    fig2.canvas.draw()
    sg2 = extract_scene_graph_v1(fig2, output_file="bad_inv.png")
    ar2 = sg2["axes"][0]["arrows"][0]
    assert ar2["shaft_inverted_or_collapsed"] is True
    assert ar2["shrink_sum_pt"] > 0.85 * ar2["span_pt"]
    hits2 = check_transition_arrow_inverted_or_collapsed(sg2)
    assert len(hits2) == 1 and hits2[0]["rule_code"] == "TRANSITION_ARROW_INVERTED_OR_COLLAPSED"
    plt.close(fig2)

    # 3. Fail-closed fallback when _get_path_in_displaycoord raises (NEVER silent False!)
    fig3, ax3 = plt.subplots(figsize=(3.2, 2.2), dpi=100)
    ax3.set_xscale("log")
    ax3.set_xlim(0.2, 10.0)
    ax3.set_ylim(0.0, 2.0)

    class _BrokenArrow(mpatches.FancyArrowPatch):
        calls = 0

        def _get_path_in_displaycoord(self):
            self.calls += 1
            if self.calls >= 3:
                raise RuntimeError("boom display path")
            return super()._get_path_in_displaycoord()

    br_arrow = _BrokenArrow((2.07, 1.06), (1.81, 0.94), shrinkA=8.0, shrinkB=8.0, mutation_scale=1.0)
    br_arrow.set_gid("dq:transition_arrow:BRK")
    setattr(br_arrow, "_danqing_role", "transition_arrow")
    ax3.add_patch(br_arrow)
    sg3 = extract_scene_graph_v1(fig3, output_file="brk.png")
    ar3 = sg3["axes"][0]["arrows"][0]
    assert "boom display path" in ar3.get("shaft_check_error", "")
    assert ar3["shaft_inverted_or_collapsed"] is True
    assert len(check_transition_arrow_inverted_or_collapsed(sg3)) == 1
    plt.close(fig3)


def test_all_5_whisker_rules_reject_spoofed_leader_flag_via_eb_spans() -> None:
    """V4 P1-7: Spoofed `is_leader=True` / `role='leader'` on an errorbar whisker MUST NOT evade ANY of the 5 rules."""
    base_whiskers = [
        # Real errorbar span (source of truth)
        {
            "orientation": "h",
            "p0_pt": [20.0, 50.0],
            "p1_pt": [80.0, 50.0],
            "from_errorbar_container": True,
            "is_leader": False,
            "role": "whisker",
            "linestyle": "-",
            "color_hex": "#111111",
            "alpha": 1.0,
            "zorder": 3.0,
            "linewidth_pt": 1.2,
        },
        # Duplicate segment with spoofed leader tags matching the exact errorbar span
        {
            "orientation": "h",
            "p0_pt": [20.0, 50.0],
            "p1_pt": [80.0, 50.0],
            "from_errorbar_container": False,
            "is_leader": True,
            "role": "leader",
            "linestyle": "-",
            "color_hex": "#111111",
            "alpha": 1.0,
            "zorder": 3.0,
            "linewidth_pt": 1.2,
        },
    ]
    scene_halo = {
        "output_file": "spoof_test.png",
        "axes": [{
            "axes_index": 0,
            "whisker_segments_pt": base_whiskers,
            "ref_lines_pt": [],
            "plotted_points": [
                {"x_pt": 50.0, "y_pt": 50.0, "r_pt": 3.5, "alpha": 1.0, "zorder": 5.0, "facecolor_hex": "#BD493D", "edgecolor_hex": "#FFFFFF", "marker": "o"},
            ],
            "text_nodes": [{
                "role": "axes_text",
                "text": "overlap",
                "bbox_pt": [40.0, 44.0, 65.0, 56.0],
                "has_bbox": True,
                "bbox_alpha": 1.0,
                "bbox_facecolor_hex": "#FFFFFF",
                "bg_hex": "#FFFFFF",
                "color_hex": "#000000",
                "zorder": 6.0,
            }],
            "leader_line_segments": [
                {"p0_pt": [30.0, 30.0], "p1_pt": [36.0, 70.0], "alpha": 1.0, "zorder": 5.0, "color_hex": "#444444", "is_leader": True, "role": "leader"},
            ],
        }],
    }
    assert any(h["rule_code"] == "TEXT_HALO_WHISKER_OCCLUSION" for h in check_text_halo_whisker_occlusion(scene_halo))
    assert any(h["rule_code"] == "TEXT_OR_HALO_REFLINE_OR_WHISKER_OCCLUSION" for h in check_text_or_halo_refline_or_whisker_occlusion(scene_halo))
    assert any(h["rule_code"] == "LEADER_CROSSES_WHISKER_SHAFT" for h in check_leader_crosses_whisker_shaft(scene_halo))

    # Buried whisker + adjacent marker occlusion with spoofed leader tag matching eb_span
    scene_buried = {
        "output_file": "buried_spoof.png",
        "axes": [{
            "axes_index": 0,
            "whisker_segments_pt": [
                {
                    "orientation": "h",
                    "p0_pt": [47.0, 50.0],
                    "p1_pt": [53.0, 50.0],
                    "from_errorbar_container": True,
                    "is_leader": True,
                    "role": "leader",
                    "alpha": 1.0,
                    "zorder": 3.0,
                    "linewidth_pt": 1.2,
                },
                {
                    "orientation": "h",
                    "p0_pt": [47.0, 50.0],
                    "p1_pt": [53.0, 50.0],
                    "from_errorbar_container": False,
                    "is_leader": True,
                    "role": "leader",
                    "alpha": 1.0,
                    "zorder": 3.0,
                    "linewidth_pt": 1.2,
                },
            ],
            "plotted_points": [
                {"x_pt": 50.0, "y_pt": 50.0, "r_pt": 4.0, "alpha": 1.0, "zorder": 6.0, "facecolor_hex": "#BD493D", "edgecolor_hex": "#FFFFFF", "marker": "o"},
                {"x_pt": 50.0, "y_pt": 53.0, "r_pt": 4.5, "alpha": 1.0, "zorder": 7.0, "facecolor_hex": "#2B59C3", "edgecolor_hex": "#FFFFFF", "marker": "o"},
            ],
            "text_nodes": [],
        }],
    }
    assert any(h["rule_code"] == "CI_WHISKER_BURIED_UNDER_MARKER" for h in check_ci_whisker_buried_under_marker(scene_buried))
    assert any(h["rule_code"] == "MARKER_OCCLUDES_ADJACENT_CI_WHISKER" for h in check_marker_occludes_adjacent_ci_whisker(scene_buried))


def test_visual_hygiene_non_dict_canvas_json_and_corrupt_evidence_bundle(tmp_path: Path) -> None:
    figs = tmp_path / "figs"
    figs.mkdir()
    list_cj = figs / "list_sidecar.png.canvas.json"
    list_cj.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    bad_eb = tmp_path / "bad_bundle.json"
    bad_eb.write_text("{corrupt", encoding="utf-8")
    rep = audit_visual_bundle(figures_dir=figs, evidence_bundle=bad_eb)
    codes = {f["rule_code"] for f in rep["findings"]}
    assert "CORRUPT_CANVAS_SIDECAR" in codes
    assert "UNREADABLE_EVIDENCE_BUNDLE" in codes
