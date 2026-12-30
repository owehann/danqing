"""Unit and non-FP tests for Danqing v5.6.0 (V4 P1-2, V4 P2-7, V7 r_pt, V6 leaders, Gates #3-#5)."""
from __future__ import annotations

import ast
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

import danqing  # noqa: E402
from danqing.mpl import savefig_verified  # noqa: E402
from danqing.rules.geometry_physics_rules import (  # noqa: E402
    check_ci_whisker_buried_under_marker,
    check_marker_apex_overlap,
)
from danqing.rules.legend_alignment_rules import (  # noqa: E402
    check_legend_diamond_aspect_parity,
    check_legend_size_key_scale_mismatch,
)
from danqing.scene_graph_v5 import extract_scene_graph_v1  # noqa: E402
from danqing.visual_forensics_v321 import audit_script_v342_r27_iron_laws  # noqa: E402
from danqing.visual_hygiene import audit_plotting_script  # noqa: E402


def test_version_560():
    assert danqing.__version__ == "5.6.0"


def test_clip_bool_mixed_args_and_target_allowlist(tmp_path: Path):
    # surv_arr clipped to [0, 1] MUST be caught (not probability allowlisted)
    bad1 = tmp_path / "bad_surv.py"
    bad1.write_text(
        "import matplotlib.pyplot as plt\nimport numpy as np\n"
        "def plot(surv_arr):\n"
        "    fig, ax = plt.subplots()\n"
        "    y = np.clip(surv_arr, 0, a_max=1)\n"
        "    sc = ax.scatter([0, 1], [0, 1], c=y)\n"
        "    fig.colorbar(sc)\n",
        encoding="utf-8",
    )
    s1 = bad1.read_text(encoding="utf-8")
    f1 = audit_script_v342_r27_iron_laws(s1, ast.parse(s1), bad1)
    assert any(h["rule_code"] == "COLORBAR_CLIPPING_WITHOUT_EXTEND" for h in f1)

    # bool kwarg (a_min=False, a_max=True) MUST NOT masquerade as numeric [0, 1]
    bad2 = tmp_path / "bad_bool.py"
    bad2.write_text(
        "import matplotlib.pyplot as plt\nimport numpy as np\n"
        "def plot(probs):\n"
        "    fig, ax = plt.subplots()\n"
        "    y = np.clip(probs, a_min=False, a_max=True)\n"
        "    sc = ax.scatter([0, 1], [0, 1], c=y)\n"
        "    fig.colorbar(sc)\n",
        encoding="utf-8",
    )
    s2 = bad2.read_text(encoding="utf-8")
    f2 = audit_script_v342_r27_iron_laws(s2, ast.parse(s2), bad2)
    assert any(h["rule_code"] == "COLORBAR_CLIPPING_WITHOUT_EXTEND" for h in f2)

    # Natural probability variable clipped to [0, 1] remains exempt (0 FP)
    good = tmp_path / "good_prob.py"
    good.write_text(
        "import matplotlib.pyplot as plt\nimport numpy as np\n"
        "def plot(probs):\n"
        "    fig, ax = plt.subplots()\n"
        "    y = np.clip(probs, 0, 1)\n"
        "    sc = ax.scatter([0, 1], [0, 1], c=y)\n"
        "    fig.colorbar(sc)\n",
        encoding="utf-8",
    )
    sg = good.read_text(encoding="utf-8")
    fg = audit_script_v342_r27_iron_laws(sg, ast.parse(sg), good)
    assert not any(h["rule_code"] == "COLORBAR_CLIPPING_WITHOUT_EXTEND" for h in fg)


def test_undisclosed_clipping_requires_scoped_plot_call(tmp_path: Path):
    # Unrelated string in another function must NOT suppress UNDISCLOSED_DATA_CLIPPING
    bad = tmp_path / "bad_scope.py"
    bad.write_text(
        "import numpy as np\nimport matplotlib.pyplot as plt\n"
        "def other():\n"
        "    return 'paperclip note'\n"
        "def plot(vals):\n"
        "    fig, ax = plt.subplots()\n"
        "    z = np.clip(vals, -2, 2)\n"
        "    ax.plot(z)\n"
        "    ax.set_title('Signal')\n",
        encoding="utf-8",
    )
    rep_bad = audit_plotting_script(bad)
    assert any(f["rule_code"] == "UNDISCLOSED_DATA_CLIPPING" for f in rep_bad["findings"])

    good = tmp_path / "good_scope.py"
    good.write_text(
        "import numpy as np\nimport matplotlib.pyplot as plt\n"
        "def plot(vals):\n"
        "    fig, ax = plt.subplots()\n"
        "    z = np.clip(vals, -2, 2)\n"
        "    ax.plot(z)\n"
        "    ax.set_title('Signal (clipped to [-2, 2])')\n",
        encoding="utf-8",
    )
    rep_good = audit_plotting_script(good)
    assert not any(f["rule_code"] == "UNDISCLOSED_DATA_CLIPPING" for f in rep_good["findings"])


def test_exact_mpl_radius_and_diamond_patches_and_leader_lines(tmp_path: Path):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.scatter([1, 2], [1, 2], s=[18.0, 36.0], label="pts")
    ax.add_patch(mpatches.Polygon([[1.0, 0.5], [1.5, 0.8], [2.0, 0.5], [1.5, 0.2]], closed=True, facecolor="#FFFFFF", edgecolor="#BD493D", lw=1.1))
    ax.annotate("Hit", xy=(1.0, 1.0), xytext=(1.4, 1.5), arrowprops={"arrowstyle": "->", "color": "#0F172A"}, fontsize=8.0)
    ax.legend(fontsize=8.0)
    ax.tick_params(labelsize=8.0)
    sg = extract_scene_graph_v1(fig, dpi=100, target_width_in=6.0)
    pts = sg["axes"][0]["plotted_points"]
    assert math.isclose(pts[0]["r_pt"], round(0.5 * math.sqrt(18.0), 2), abs_tol=0.02)
    assert math.isclose(pts[1]["r_pt"], round(0.5 * math.sqrt(36.0), 2), abs_tol=0.02)
    assert len(sg["axes"][0]["diamond_patches_pt"]) == 1
    out_png = tmp_path / "fig.png"
    man = savefig_verified(fig, out_png, target_width_in=6.0, strict=False)
    assert len(man.get("leader_line_segments") or []) >= 1
    plt.close(fig)


def test_diamond_aspect_relative_tolerance_svg(tmp_path: Path):
    # Tiny distorted diamond (w=1.8, h=1.2, aspect=1.50 > 1.15) caught via relative tolerance
    svg = tmp_path / "tiny_d.svg"
    svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="100pt" height="100pt" viewBox="0 0 100 100">'
        '<g id="legend_1">'
        '<path d="M 10.9 10.0 L 10.0 9.4 L 9.1 10.0 L 10.0 10.6 z" />'
        '</g></svg>',
        encoding="utf-8",
    )
    hits = check_legend_diamond_aspect_parity({"_svg_path": str(svg), "axes": [], "figure_legends": []})
    assert len(hits) == 1
    assert hits[0]["rule_code"] == "LEGEND_DIAMOND_ASPECT_PARITY"


def test_ci_whisker_buried_and_size_key_and_marker_apex_overlap():
    # Gate #3: CI_WHISKER_BURIED_UNDER_MARKER
    scene_ci = {
        "axes": [{
            "axes_index": 2,
            "plotted_points": [{"x_pt": 100.0, "y_pt": 50.0, "r_pt": 2.4}],
            "whisker_segments_pt": [{"orientation": "h", "p0_pt": [97.7, 50.0], "p1_pt": [102.3, 50.0]}],
            "text_nodes": [{"text": "Fut. C2->C4", "bbox_pt": [10, 46, 60, 54]}],
        }]
    }
    assert len(check_ci_whisker_buried_under_marker(scene_ci)) == 1
    scene_ci["axes"][0]["text_nodes"].append({"text": "[0.91, 1.13]", "bbox_pt": [120, 46, 160, 54]})
    assert check_ci_whisker_buried_under_marker(scene_ci) == []

    # Gate #4: qualitative (lg ~0.7) size-key legend
    scene_sz = {
        "axes": [{
            "axes_index": 0,
            "legend_handles": [
                {"label": "size=|ρ vs d| (sm)", "marker": "o", "radius_pt": 1.75},
                {"label": "(lg ~0.7)", "marker": "o", "radius_pt": 3.1},
            ],
            "plotted_points": [{"x_pt": 10, "y_pt": 10, "r_pt": 5.89}],
        }]
    }
    assert len(check_legend_size_key_scale_mismatch(scene_sz)) == 1
    scene_sz["axes"][0]["plotted_points"][0]["r_pt"] = 3.5
    assert check_legend_size_key_scale_mismatch(scene_sz) == []

    # Gate #5: diamond overlap + labeled small scatter overlap + discrete triangle near-weld
    scene_ov = {
        "axes": [
            {
                "axes_index": 0,
                "chart_archetype": "scatter_or_contour",
                "axes_bbox_pt": [0, 0, 200, 200],
                "plotted_points": [
                    {"x_pt": 50.0, "y_pt": 50.0, "x_data": 0.1, "y_data": 0.2, "r_pt": 4.2, "marker": "o", "style_key": "o|A|A|", "label": "CDKN1C%"},
                    {"x_pt": 57.5, "y_pt": 50.0, "x_data": 0.2, "y_data": 0.25, "r_pt": 4.2, "marker": "o", "style_key": "o|B|B|", "label": "MHC-II"},
                ],
                "diamond_patches_pt": [],
                "text_nodes": [],
            },
            {
                "axes_index": 4,
                "chart_archetype": "horizontal_forest_or_lollipop",
                "axes_bbox_pt": [0, 0, 200, 200],
                "plotted_points": [
                    {"x_pt": 100.0, "y_pt": 100.0, "x_data": 0.5, "y_data": 1.0, "r_pt": 2.12, "marker": "o", "edgecolor_hex": "#03427F", "style_key": "o|#03427F|#03427F|"},
                    {"x_pt": 120.0, "y_pt": 110.0, "x_data": 0.6, "y_data": 2.0, "r_pt": 2.12, "marker": "v", "edgecolor_hex": "#BD493D", "style_key": "v|#BD493D|#BD493D|", "linewidth_pt": 0.6},
                    {"x_pt": 121.0, "y_pt": 114.9, "x_data": 0.61, "y_data": 2.1, "r_pt": 2.12, "marker": "v", "edgecolor_hex": "#BD493D", "style_key": "v|#BD493D|#BD493D|", "linewidth_pt": 0.95},
                ],
                "diamond_patches_pt": [
                    {"vertices_pt": [[90.0, 97.5], [100.0, 99.0], [110.0, 97.5], [100.0, 96.0]], "linewidth_pt": 1.1},
                ],
                "text_nodes": [],
            },
        ]
    }
    ov_hits = check_marker_apex_overlap(scene_ov)
    kinds = {h["kind"] for h in ov_hits}
    assert {"labeled_bubble_overlap", "marker_diamond_overlap"} <= kinds
    assert any(h["kind"] in {"marker_overlap", "marker_near_weld"} for h in ov_hits)
