"""Unit and non-FP tests for Danqing v5.7.0 (V4 P1-6/P1-7/P2-7, Part B Gates 4-5, images_audited/target_width_in)."""
from __future__ import annotations

import ast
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
    check_intra_axes_text_spine_collision,
    check_text_overhang_past_figure_rule,
)
from danqing.rules.legend_alignment_rules import check_legend_diamond_aspect_parity  # noqa: E402
from danqing.visual_forensics_v321 import audit_script_v342_r27_iron_laws  # noqa: E402
from danqing.visual_hygiene import audit_plotting_script, audit_visual_bundle  # noqa: E402


def test_version_570():
    assert danqing.__version__ == "5.7.0"


def test_v4_p1_6_scoping_annassign_chain_and_unbounded_targets(tmp_path: Path):
    # Nested helper with extend="both" must NOT excuse outer unextended clipped colorbar; AnnAssign + .values chain
    bad1 = tmp_path / "nested_cb.py"
    bad1.write_text(
        "import matplotlib.pyplot as plt\nimport numpy as np\n"
        "def outer(df):\n"
        "    def _helper(ax2, a):\n"
        "        im2 = ax2.imshow(a)\n"
        "        plt.colorbar(im2, extend='both')\n"
        "    fig, ax = plt.subplots()\n"
        "    z: np.ndarray = df['val'].clip(0, 2).values.astype(float)\n"
        "    sc = ax.scatter([0, 1], [0, 1], c=z)\n"
        "    fig.colorbar(sc, ax=ax)\n",
        encoding="utf-8",
    )
    s1 = bad1.read_text(encoding="utf-8")
    f1 = audit_script_v342_r27_iron_laws(s1, ast.parse(s1), bad1)
    assert any(h["rule_code"] == "COLORBAR_CLIPPING_WITHOUT_EXTEND" for h in f1)

    # Unbounded targets with prob-like substrings MUST NOT be exempted as [0, 1] probabilities
    for tgt_nm in ("neg_log10_fdr", "norm_log_counts", "pct_change", "alpha_diversity", "weight_kg"):
        p = tmp_path / f"bad_{tgt_nm}.py"
        p.write_text(
            "import matplotlib.pyplot as plt\nimport numpy as np\n"
            f"def plot({tgt_nm}):\n"
            "    fig, ax = plt.subplots()\n"
            f"    v = np.clip({tgt_nm}, 0.0, 1.0)\n"
            "    sc = ax.scatter([0, 1], [0, 1], c=v)\n"
            "    fig.colorbar(sc)\n",
            encoding="utf-8",
        )
        src = p.read_text(encoding="utf-8")
        res = audit_script_v342_r27_iron_laws(src, ast.parse(src), p)
        assert any(h["rule_code"] == "COLORBAR_CLIPPING_WITHOUT_EXTEND" for h in res), f"Missed {tgt_nm}"


def test_v4_p1_7_df_clip_and_negated_disclosure(tmp_path: Path):
    for expr in ("df.clip(0, 5)", "s.clip(0, 5)", "arr.clip(0, 5)", "np.ma.clip(arr, 0, 5)", "npy.clip(arr, 0, 5)"):
        p = tmp_path / "clip_bad.py"
        p.write_text(
            "import numpy as npy\n"
            "def plot(ax, df, s, arr):\n"
            f"    y = {expr}\n"
            "    ax.set_title('Raw unclipped values; no clipping bias')\n"
            "    ax.plot(y)\n",
            encoding="utf-8",
        )
        rep = audit_plotting_script(p)
        assert any(h["rule_code"] == "UNDISCLOSED_DATA_CLIPPING" for h in rep["findings"]), f"Missed {expr}"

    good = tmp_path / "clip_good.py"
    good.write_text(
        "def plot(ax, df):\n"
        "    y = df.clip(0, 5)\n"
        "    ax.set_title('Values winsorized at 5')\n"
        "    ax.plot(y)\n",
        encoding="utf-8",
    )
    rep_g = audit_plotting_script(good)
    assert not any(h["rule_code"] == "UNDISCLOSED_DATA_CLIPPING" for h in rep_g["findings"])


def test_v4_p2_7_svg_5pt_closed_diamond(tmp_path: Path):
    svg = tmp_path / "d5.svg"
    svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><g id="legend_1">'
        '<path d="M 10 10 L 14 11 L 10 12 L 6 11 L 10 10 z"/>'
        '</g></svg>',
        encoding="utf-8",
    )
    hits = check_legend_diamond_aspect_parity({"_svg_path": str(svg), "axes": [], "figure_legends": []})
    assert len(hits) == 1
    assert hits[0]["rule_code"] == "LEGEND_DIAMOND_ASPECT_PARITY"


def test_part_b_gate4_intra_axes_text_spine_collision():
    bad_scene = {
        "_file_name": "S09.png",
        "axes": [{
            "axes_index": 2,
            "axes_bbox_pt": [311.04, 80.5, 501.12, 284.54],
            "visible_spines": ["bottom", "left"],
            "text_nodes": [
                {"role": "axes_text", "text": "+0.62\nqF=0.026", "bbox_pt": [310.1, 222.32, 347.3, 236.76]},
                {"role": "yticklabel", "text": "1.0", "bbox_pt": [295.0, 200.0, 312.5, 208.0]},
            ],
        }],
    }
    hits = check_intra_axes_text_spine_collision(bad_scene)
    assert len(hits) == 1
    assert hits[0]["rule_code"] == "INTRA_AXES_TEXT_SPINE_COLLISION"
    assert hits[0]["severity"] == "HIGH"


def test_part_b_gate5_text_overhang_past_figure_rule():
    scene = {
        "_file_name": "S19.png",
        "figure_size_in": [10.0, 5.2],
        "scale_factor": 1.0,
        "figure_lines": [
            {"p0_pt": [17.28, 342.95], "p1_pt": [702.72, 342.95]},
            {"p0_pt": [17.28, 14.6], "p1_pt": [702.72, 14.6]},
        ],
        "figure_texts": [],
        "axes": [{
            "axes_index": 3,
            "text_nodes": [
                {"role": "axes_text", "text": "Mouse log2FC (20/21g)", "bbox_pt": [629.28, 95.22, 716.16, 102.82], "rotation": 0.0},
                {"role": "xticklabel", "text": "1.0", "bbox_pt": [695.04, 134.81, 707.52, 142.71], "rotation": 0.0},
            ],
        }],
    }
    hits = check_text_overhang_past_figure_rule(scene)
    assert len(hits) == 1
    assert hits[0]["rule_code"] == "TEXT_OVERHANG_PAST_FIGURE_RULE"
    assert hits[0]["severity"] == "HIGH"


def test_audit_visual_figures_dir_populates_images_audited_and_infers_width(tmp_path: Path):
    fdir = tmp_path / "plates"
    fdir.mkdir()
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    ax.plot(np.arange(5), np.arange(5), color="#2B59C3")
    ax.set_xlabel("X axis", fontsize=9)
    ax.set_ylabel("Y axis", fontsize=9)
    out_png = fdir / "S01_test.png"
    savefig_verified(fig, out_png, target_width_in=10.0, strict=True, write_scene_graph=True)
    plt.close(fig)

    rep = audit_visual_bundle(figures_dir=fdir, serial=True)
    assert rep["target_width_in"] == 10.0
    assert len(rep["images_audited"]) == 1
    assert rep["images_audited"][0].endswith("S01_test.png")
