"""Unit & zero-FP tests for Danqing v5.9.0 (V4 P1-4/P2-8/P2-9 + 3 new zero-FP geometry gates)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

import danqing  # noqa: E402
from danqing.mpl import savefig_verified  # noqa: E402
from danqing.rules.geometry_physics_rules import (  # noqa: E402
    check_adjacent_xtick_fusion,
    check_arrow_occluded_by_text_bbox,
    check_collinear_leader_inflates_errorbar,
    check_leader_crosses_whisker_tip,
    check_legend_hatch_fill_parity_mismatch,
)
from danqing.rules.legend_alignment_rules import (  # noqa: E402
    check_legend_diamond_aspect_parity,
    check_legend_marker_parity_mismatch,
)
from danqing.visual_hygiene import verify_figure_provenance_bundle  # noqa: E402


def test_version_590():
    assert danqing.__version__ == "5.9.0"


def test_v4_p1_4_collinear_leader_alpha_empty_color_and_enclosing():
    # Transparent / empty-color segments MUST NOT fire
    sg_clean = {
        "axes": [{
            "axes_index": 0,
            "whisker_segments_pt": [
                {"p0_pt": [100.0, 10.0], "p1_pt": [100.0, 30.0], "color_hex": "", "alpha": 1.0},
                {"p0_pt": [100.0, 5.0], "p1_pt": [100.0, 40.0], "color_hex": "", "alpha": 1.0},
                {"p0_pt": [150.0, 10.0], "p1_pt": [150.0, 30.0], "color_hex": "#2B59C3", "alpha": 0.02},
                {"p0_pt": [150.0, 5.0], "p1_pt": [150.0, 40.0], "color_hex": "#2B59C3", "alpha": 0.02},
                # Nested CI (neither is leader) -> MUST NOT fire
                {"p0_pt": [200.0, 10.0], "p1_pt": [200.0, 30.0], "color_hex": "#2B59C3", "alpha": 1.0},
                {"p0_pt": [200.0, 5.0], "p1_pt": [200.0, 40.0], "color_hex": "#2B59C3", "alpha": 1.0},
            ],
        }]
    }
    assert check_collinear_leader_inflates_errorbar(sg_clean) == []

    # Longer enclosing collinear leader MUST fire!
    sg_bad = {
        "axes": [{
            "axes_index": 0,
            "whisker_segments_pt": [
                {"p0_pt": [200.0, 10.0], "p1_pt": [200.0, 30.0], "color_hex": "#2B59C3", "alpha": 1.0, "label": "ci"},
                {"p0_pt": [200.0, 5.0], "p1_pt": [200.0, 40.0], "color_hex": "#2B59C3", "alpha": 1.0, "is_leader": True, "label": "ldr"},
            ],
        }]
    }
    hits = check_collinear_leader_inflates_errorbar(sg_bad)
    assert len(hits) == 1
    assert hits[0]["kind"] == "enclosing_leader_segment"


def test_v4_p2_8_legend_edges_hatch_and_svg_hv_diamond(tmp_path: Path):
    # 1. figure_legends edgecolor parity for hollow 'o'
    sg_fig_o = {
        "axes": [{
            "axes_index": 0,
            "chart_archetype": "scatter_or_contour",
            "plotted_points": [{"marker": "o", "facecolor_hex": "#FFFFFF", "edgecolor_hex": "#0F172A"}],
        }],
        "figure_legends": [{
            "handles": [{"label": "NS", "marker": "o", "facecolor_hex": "NONE", "edgecolor_hex": "#D64045"}],
        }],
    }
    hits_o = check_legend_marker_parity_mismatch(sg_fig_o)
    assert any(h.get("mismatch_kind") == "figure_legend_edgecolor_mismatch" for h in hits_o)

    # 1b. Matching hollow diamond in a heatmap_or_bubble axes satisfies figure_legend (zero FP on S13!)
    sg_fig_hm = {
        "axes": [
            {
                "axes_index": 1,
                "chart_archetype": "heatmap_or_bubble",
                "plotted_points": [{"marker": "D", "facecolor_hex": "#FFFFFF", "edgecolor_hex": "#0F172A"}],
            },
            {
                "axes_index": 2,
                "chart_archetype": "scatter_or_contour",
                "plotted_points": [{"marker": "D", "facecolor_hex": "#FFFFFF", "edgecolor_hex": "#BD493D"}],
            },
        ],
        "figure_legends": [{
            "handles": [{"label": "ovlp", "marker": "D", "facecolor_hex": "#FFFFFF", "edgecolor_hex": "#0F172A"}],
        }],
    }
    assert check_legend_marker_parity_mismatch(sg_fig_hm) == []

    # 2. Reverse hatch parity on figure_legends + ANY matching artist (mixed-status stays clean!)
    sg_ht_bad = {
        "axes": [{
            "axes_index": 0,
            "data_artist_styles": [
                {"marker": "^", "facecolor_hex": "#2B59C3", "edgecolor_hex": "#0F172A", "hatch": ""},
                {"marker": "^", "facecolor_hex": "#2B59C3", "edgecolor_hex": "#0F172A", "hatch": "////"},
            ],
        }],
        "figure_legends": [{
            "handles": [{"label": "All", "marker": "^", "facecolor_hex": "#2B59C3", "edgecolor_hex": "#0F172A", "hatch": ""}],
        }],
    }
    assert len(check_legend_hatch_fill_parity_mismatch(sg_ht_bad)) == 1

    sg_ht_mixed_ok = {
        "axes": sg_ht_bad["axes"],
        "figure_legends": [{
            "handles": [
                {"label": "NS", "marker": "^", "facecolor_hex": "#2B59C3", "edgecolor_hex": "#0F172A", "hatch": ""},
                {"label": "Sig", "marker": "^", "facecolor_hex": "#2B59C3", "edgecolor_hex": "#0F172A", "hatch": "////"},
            ],
        }],
    }
    assert check_legend_hatch_fill_parity_mismatch(sg_ht_mixed_ok) == []

    # 3. Per-handle diamond check + SVG H/V command parsing
    svg_p = tmp_path / "diamonds.svg"
    svg_p.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><g id="axes_1"><g id="legend_1">'
        '<path d="M 10 0 L 14 4 L 10 8 L 6 4 Z"/>'
        '<path d="M 30 0 L 40 4 L 30 8 L 20 4 Z"/>'
        '<path d="M 60 0 H 68 V 8 H 60 Z"/>'
        '</g></g></svg>',
        encoding="utf-8",
    )
    sg_dia = {
        "_svg_path": str(svg_p),
        "axes": [{"axes_index": 0, "legend_handles": [{"label": "ok", "marker_aspect_ratio": 1.0}]}],
    }
    hits_dia = check_legend_diamond_aspect_parity(sg_dia)
    assert len(hits_dia) == 1
    assert hits_dia[0]["aspect_ratio"] > 2.0


def test_v4_p2_9_tampered_canvas_excluded_and_unreadable_child_flagged(tmp_path: Path):
    fdir = tmp_path / "plates"
    fdir.mkdir()
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    ax.plot(np.arange(4), np.arange(4), color="#2B59C3")
    png = fdir / "S01_tamp.png"
    savefig_verified(fig, png, target_width_in=10.0, strict=True, write_scene_graph=True)
    plt.close(fig)

    # 1. Tampered .canvas.json (png_ok == False) MUST NOT be appended to child_canvas_manifests!
    cj = Path(f"{png}.canvas.json")
    obj = json.loads(cj.read_text(encoding="utf-8"))
    obj["canvas_strings"] = ["FORGED"]
    cj.write_text(json.dumps(obj), encoding="utf-8")

    rep1 = verify_figure_provenance_bundle(fdir, serial=True)
    assert rep1["child_canvas_manifests_verified"] == 0
    assert any(f["rule_code"] == "CANVAS_MANIFEST_SHA_MISMATCH" for f in rep1["findings"])

    # 2. Corrupt child .canvas.json referenced by .cert.json MUST emit UNREADABLE_CHILD_CANVAS_MANIFEST!
    from danqing.certificate import build_fidelity_certificate

    fdir2 = tmp_path / "plates_cert"
    fdir2.mkdir()
    fig2, ax2 = plt.subplots(figsize=(10.0, 5.2))
    ax2.plot(np.arange(4), np.arange(4), color="#2B59C3")
    png2 = fdir2 / "S02_cert.png"
    savefig_verified(fig2, png2, target_width_in=10.0, strict=True, write_scene_graph=True)
    plt.close(fig2)
    Path(f"{png2}.canvas.json").unlink()
    bad_child = fdir2 / "corrupt_child.canvas.json"
    bad_child.write_text("{not valid json", encoding="utf-8")
    cert = build_fidelity_certificate(
        "figure",
        inputs=[{"path": str(bad_child), "canvas_manifest": str(bad_child)}],
        outputs=[str(png2)],
        gates={"g1": {"passed": True}},
        base_dir=fdir2,
    )
    Path(f"{png2}.cert.json").write_text(json.dumps(cert), encoding="utf-8")

    rep2 = verify_figure_provenance_bundle(fdir2, serial=True)
    assert any(f["rule_code"] == "UNREADABLE_CHILD_CANVAS_MANIFEST" for f in rep2["findings"])


def test_new_3_geometry_gates_catch_defects_and_pass_clean():
    # 1. LEADER_CROSSES_WHISKER_TIP
    sg_ldr = {
        "axes": [{
            "axes_index": 0,
            "leader_line_segments": [
                {"p0_pt": [150.22, 210.5], "p1_pt": [122.94, 263.5], "color_hex": "#8491A3"},
                # Same-point leader anchored near whisker -> MUST NOT fire
                {"p0_pt": [137.83, 200.0], "p1_pt": [160.0, 220.0], "color_hex": "#8491A3"},
            ],
            "whisker_segments_pt": [
                {"p0_pt": [137.83, 168.92], "p1_pt": [137.83, 234.62], "color_hex": "#8491A3"},
            ],
        }]
    }
    h_ldr = check_leader_crosses_whisker_tip(sg_ldr)
    assert len(h_ldr) == 1
    assert h_ldr[0]["distance_pt"] <= 0.5

    # 2. ADJACENT_XTICK_FUSION
    sg_xt = {
        "axes": [{
            "axes_index": 2,
            "text_nodes": [
                {"role": "xticklabel", "text": "CD14\nD12", "bbox_pt": [334.13, 57.45, 355.01, 75.7], "rotation": 0},
                {"role": "xticklabel", "text": "CD16\nD12", "bbox_pt": [355.54, 57.45, 376.42, 75.7], "rotation": 0},
                {"role": "xticklabel", "text": "CD14\nD28", "bbox_pt": [380.00, 57.45, 400.00, 75.7], "rotation": 0},
            ],
        }]
    }
    h_xt = check_adjacent_xtick_fusion(sg_xt)
    assert len(h_xt) == 1
    assert h_xt[0]["gap_pt"] < 1.2

    # 3. ARROW_OCCLUDED_BY_TEXT_BBOX
    sg_ar = {
        "axes": [{
            "axes_index": 0,
            "arrows": [
                {"start_pt": [100.0, 100.0], "end_pt": [150.0, 100.0], "label": "M-CSF"},
                # Tail-anchored arrow starting inside bbox -> MUST NOT fire
                {"start_pt": [110.0, 100.0], "end_pt": [150.0, 100.0], "label": "tail"},
            ],
            "text_nodes": [
                {"role": "axes_text", "text": "log2(TRAIL/M-CSF)", "has_bbox": True, "bbox_alpha": 0.92, "bbox_pt": [107.0, 95.0, 129.0, 105.0]},
            ],
        }]
    }
    h_ar = check_arrow_occluded_by_text_bbox(sg_ar)
    assert len(h_ar) == 1
    assert h_ar[0]["occluded_frac"] >= 0.25
