"""Unit & zero-FP tests for Danqing v5.8.0 (V4 P2-1/P2-2/P2-3/P2-4, V5 star serializer, Part B Gates 3 & 4)."""
from __future__ import annotations

import ast
import hashlib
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
    check_collinear_leader_inflates_errorbar,
    check_legend_hatch_fill_parity_mismatch,
    check_text_overhang_past_figure_rule,
)
from danqing.rules.legend_alignment_rules import (  # noqa: E402
    check_legend_diamond_aspect_parity,
    check_legend_marker_parity_mismatch,
)
from danqing.scene_graph_v5 import _extract_marker_from_path_collection  # noqa: E402
from danqing.visual_forensics_v321 import audit_script_v342_r27_iron_laws  # noqa: E402
from danqing.visual_hygiene import audit_visual_bundle  # noqa: E402


def test_version_580():
    assert danqing.__version__ == "5.8.0"


def test_v4_p2_1_canvas_manifest_tamper_and_images_audited_paths(tmp_path: Path):
    fdir = tmp_path / "plates"
    fdir.mkdir()
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    ax.plot(np.arange(5), np.arange(5), color="#2B59C3")
    ax.set_xlabel("X", fontsize=9)
    ax.set_ylabel("Y", fontsize=9)
    png = fdir / "S01_ok.png"
    savefig_verified(fig, png, target_width_in=10.0, strict=True, write_scene_graph=True)
    plt.close(fig)

    # Explicit images=... returns full normalized paths matching figures_dir mode
    rep_ok = audit_visual_bundle(images=[png], serial=True)
    assert rep_ok["images_audited"] == [str(png.resolve())]

    # Tamper canvas_strings & target_width_in WITHOUT recomputing manifest_sha256 -> MUST fail closed!
    cj = Path(f"{png}.canvas.json")
    obj = json.loads(cj.read_text(encoding="utf-8"))
    obj["canvas_strings"] = ["FORGED"]
    obj["target_width_in"] = 4.0
    cj.write_text(json.dumps(obj), encoding="utf-8")

    rep_bad = audit_visual_bundle(figures_dir=fdir, serial=True)
    assert any(h["rule_code"] == "CANVAS_MANIFEST_SHA_MISMATCH" and h["severity"] == "CRITICAL" for h in rep_bad["findings"])
    # Untrusted tampered target_width_in=4.0 must NOT be inferred!
    assert rep_bad["target_width_in"] != 4.0


def test_v4_p2_2_no_sibling_cbar_fallback_and_aliased_np_and_asarray(tmp_path: Path):
    src = (
        "import matplotlib.pyplot as plt\n"
        "import numpy as npy\n"
        "import pandas as pd\n"
        "def plot(raw_a, raw_b):\n"
        "    fig, (ax1, ax2) = plt.subplots(1, 2)\n"
        "    im1 = ax1.imshow(npy.clip(raw_a, -2, 2))\n"
        "    fig.colorbar(im1, ax=ax1, extend='both')\n"
        "    z = npy.asarray(pd.Series(npy.clip(raw_b, -2, 2)))\n"
        "    im2 = ax2.imshow(z)\n"
        "    fig.colorbar(im2, ax=ax2)\n"
    )
    p = tmp_path / "sib.py"
    p.write_text(src, encoding="utf-8")
    hits = audit_script_v342_r27_iron_laws(src, ast.parse(src), p)
    cb_hits = [h for h in hits if h["rule_code"] == "COLORBAR_CLIPPING_WITHOUT_EXTEND"]
    assert len(cb_hits) == 1
    assert cb_hits[0]["line"] == 9  # ax2.imshow line ONLY, not ax1!

    # Aliased npy.clip(prob, 0, 1) on bounded prob target stays clean
    src_ok = (
        "import matplotlib.pyplot as plt\n"
        "import numpy as npy\n"
        "def plot(prob):\n"
        "    fig, ax = plt.subplots()\n"
        "    sc = ax.scatter([0, 1], [0, 1], c=npy.clip(prob, 0, 1))\n"
        "    fig.colorbar(sc, ax=ax)\n"
    )
    assert not any(
        h["rule_code"] == "COLORBAR_CLIPPING_WITHOUT_EXTEND"
        for h in audit_script_v342_r27_iron_laws(src_ok, ast.parse(src_ok), p)
    )


def test_v4_p2_3_per_axes_diamond_fallback_and_lowercase_svg_commands(tmp_path: Path):
    svg = tmp_path / "two_legs.svg"
    svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<g id="axes_1"><g id="legend_1"><path d="M 10 10 L 11 11 L 10 12 L 9 11 z"/></g></g>'
        '<g id="axes_2"><g id="legend_2"><path d="m 10 10 l 6 1 l -6 1 l -6 -1 z"/></g></g>'
        '</svg>',
        encoding="utf-8",
    )
    # axes_0 has live marker_aspect_ratio=1.0; axes_1 lacks live aspect ratio -> MUST still run SVG fallback!
    scene = {
        "_svg_path": str(svg),
        "axes": [
            {"axes_index": 0, "legend_handles": [{"label": "ok", "marker_aspect_ratio": 1.0}]},
            {"axes_index": 1, "legend_handles": [{"label": "legacy_diamond"}]},
        ],
        "figure_legends": [],
    }
    hits = check_legend_diamond_aspect_parity(scene)
    assert len(hits) == 1
    assert hits[0]["axes_index"] == 1
    assert hits[0]["legend_id"] == "legend_2"


def test_v5_star_and_hexagon_marker_serializer():
    fig, ax = plt.subplots()
    sc_star = ax.scatter([0, 1], [0, 1], marker="*", s=40)
    sc_hex = ax.scatter([0, 1], [1, 0], marker="h", s=40)
    assert _extract_marker_from_path_collection(sc_star) == "*"
    assert _extract_marker_from_path_collection(sc_hex) == "h"
    plt.close(fig)


def test_v4_p2_4_safe_rotation_in_text_overhang():
    scene = {
        "figure_size_in": [10.0, 5.2],
        "scale_factor": 1.0,
        "figure_lines": [{"p0_pt": [10.0, 10.0], "p1_pt": [710.0, 10.0]}],
        "axes": [{
            "axes_index": 0,
            "text_nodes": [
                {"role": "axes_text", "text": "Vertical", "bbox_pt": [700.0, 50.0, 720.0, 90.0], "rotation": "vertical"},
                {"role": "axes_text", "text": "Horiz", "bbox_pt": [700.0, 50.0, 725.0, 60.0], "rotation": "horizontal"},
            ],
        }],
    }
    hits = check_text_overhang_past_figure_rule(scene)
    assert len(hits) == 1
    assert hits[0]["text"] == "Horiz"


def test_part_b_gate3_unlabeled_marker_hatch_and_figure_legend_edge_parity():
    # (a) S16-like missing 'h' marker shape with unlabeled 'o' points
    s16 = {
        "_file_name": "S16.png",
        "axes": [{
            "axes_index": 4,
            "chart_archetype": "scatter_or_contour",
            "legend_handles": [{"label": "PD-1", "marker": "h", "facecolor_hex": "#FFFFFF", "edgecolor_hex": "#0F172A"}],
            "plotted_points": [{"marker": "o", "facecolor_hex": "#BD493D", "edgecolor_hex": "#0F172A", "label": ""}],
            "data_artist_styles": [{"marker": "o", "unlabeled": True, "facecolor_hex": "#BD493D", "edgecolor_hex": "#0F172A"}],
        }],
    }
    hits_16 = check_legend_marker_parity_mismatch(s16)
    assert any(h["mismatch_kind"] == "missing_plotted_marker_shape" and h["marker"] == "h" for h in hits_16)

    # (b) S19-like legend '^' hatch='' vs plotted '^' hatch='////'
    s19 = {
        "_file_name": "S19.png",
        "axes": [{
            "axes_index": 0,
            "legend_handles": [{"label": "IFN pol.", "marker": "^", "facecolor_hex": "#FFFFFF", "edgecolor_hex": "#BD493D", "hatch": ""}],
            "data_artist_styles": [{"label": "", "unlabeled": True, "marker": "^", "facecolor_hex": "#FFFFFF", "edgecolor_hex": "#BD493D", "hatch": "////"}],
        }],
    }
    hits_19 = check_legend_hatch_fill_parity_mismatch(s19)
    assert any(h["mismatch_kind"] == "legend_missing_plotted_hatch" for h in hits_19)

    # (c) S10-like figure_legends edgecolor #FFFFFF vs plotted #0F172A; S02-like solid halo stays clean!
    s10 = {
        "_file_name": "S10.png",
        "figure_legends": [{"handles": [{"label": "Batch 1", "marker": "^", "facecolor_hex": "#03427F", "edgecolor_hex": "#FFFFFF"}]}],
        "axes": [{"axes_index": 0, "plotted_points": [{"marker": "^", "facecolor_hex": "#03427F", "edgecolor_hex": "#0F172A", "label": ""}]}],
    }
    hits_10 = check_legend_marker_parity_mismatch(s10)
    assert any(h["mismatch_kind"] == "figure_legend_edgecolor_mismatch" for h in hits_10)

    s02_halo = {
        "_file_name": "S02.png",
        "figure_legends": [{"handles": [{"label": "Death", "marker": "v", "facecolor_hex": "#BD493D", "edgecolor_hex": "#BD493D"}]}],
        "axes": [{"axes_index": 2, "plotted_points": [{"marker": "v", "facecolor_hex": "#BD493D", "edgecolor_hex": "#FFFFFF", "label": ""}]}],
    }
    assert not any(h.get("mismatch_kind") == "figure_legend_edgecolor_mismatch" for h in check_legend_marker_parity_mismatch(s02_halo))


def test_part_b_gate4_collinear_leader_inflates_errorbar():
    scene = {
        "_file_name": "S08.png",
        "axes": [{
            "axes_index": 0,
            "whisker_segments_pt": [
                {"p0_pt": [82.53, 135.82], "p1_pt": [82.53, 185.51], "color_hex": "#8491A3", "label": "w"},
                {"p0_pt": [82.53, 160.96], "p1_pt": [82.53, 192.71], "color_hex": "#8491A3", "label": "ldr"},
                # Contained segment (zero protrusion past longer whisker) MUST NOT fire
                {"p0_pt": [137.83, 168.92], "p1_pt": [137.83, 234.62], "color_hex": "#8491A3", "label": "w2"},
                {"p0_pt": [137.83, 201.30], "p1_pt": [137.83, 233.02], "color_hex": "#8491A3", "label": "ldr_in"},
            ],
        }],
    }
    hits = check_collinear_leader_inflates_errorbar(scene)
    assert len(hits) == 1
    assert hits[0]["rule_code"] == "COLLINEAR_LEADER_INFLATES_ERRORBAR"
    assert hits[0]["severity"] == "HIGH"
    assert abs(hits[0]["protrusion_pt"] - 7.20) <= 0.05
