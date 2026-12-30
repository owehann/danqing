"""Danqing v5.0 unit tests: live Artist scene_graph.v1 + declarative rule registry (0 orphan rules)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from danqing.mpl import savefig_verified
from danqing.rules import (
    VISUAL_RULE_REGISTRY,
    evaluate_scene_graph,
    list_registered_visual_rules,
    load_all_visual_rule_modules,
)
from danqing.scene_graph_v5 import extract_scene_graph_v1
from danqing.visual_hygiene import audit_visual_bundle


def _clean_fig() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=150)
    ax.scatter([1.0, 2.0, 3.0], [1.5, 2.5, 3.2], s=36, color="#2B59C3", label="Discovery", zorder=3)
    ax.scatter([1.2, 2.4, 3.1], [1.1, 2.1, 2.9], s=36, color="#D64045", label="Validation", zorder=3)
    ax.set_xlim(0.2, 4.0)
    ax.set_ylim(0.2, 4.0)
    ax.set_xlabel("X metric", fontsize=9)
    ax.set_ylabel("Y metric", fontsize=9)
    ax.set_title("Clean v5 figure", fontsize=10, fontweight="bold")
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, loc="upper left")
    fig.subplots_adjust(left=0.18, right=0.95, bottom=0.18, top=0.86)
    return fig


def test_zero_orphan_registered_visual_rules(tmp_path: Path) -> None:
    load_all_visual_rule_modules()
    expected = {
        "INVISIBLE_SAME_COLOR_HATCH",
        "HEATMAP_MISSING_COLORBAR_WITH_CLIPPING",
        "CVD_DEUTAN_UNSAFE_PALETTE",
        "LEGEND_ARTIST_PARITY_MISMATCH",
        "YLABEL_ROW_CENTER_DRIFT",
        "SPINE_MARKER_BISECTION",
        "BOUND_FACT_UNPLOTTED",
    }
    registered = set(list_registered_visual_rules())
    assert expected.issubset(registered)
    rep = audit_visual_bundle(figures_dir=tmp_path)
    executed = set(rep["visual_rules_executed"])
    assert set(VISUAL_RULE_REGISTRY.keys()) == executed, "Found orphan/unwired registered visual rule(s)"


def test_clean_figure_zero_fp_and_emits_scene_graph(tmp_path: Path) -> None:
    fig = _clean_fig()
    out_png = tmp_path / "clean.png"
    try:
        sc_list = fig.axes[0].collections
        sc_list[0]._danqing_fact_id = "F_DISC"
        sc_list[1]._danqing_fact_id = "F_VAL"
        man = savefig_verified(
            fig,
            out_png,
            target_width_in=6.0,
            strict=True,
            bound_fact_ids=["F_DISC", "F_VAL"],
            dpi=150,
        )
    finally:
        plt.close(fig)
    sg_path = tmp_path / "clean.scene_graph.v1.json"
    assert sg_path.is_file()
    assert out_png.with_name("clean.png.canvas.json").is_file()
    assert man["scene_graph_v1"]["schema_version"] == "triad.scene_graph.v1"
    assert man["scene_graph_findings"] == []
    sg = json.loads(sg_path.read_text(encoding="utf-8"))
    assert sg["schema_version"] == "triad.scene_graph.v1"
    assert set(sg["plotted_fact_ids"]) == {"F_DISC", "F_VAL"}
    assert len(sg["scene_sha256"]) == 64
    ev = evaluate_scene_graph(sg, file_name=out_png.name)
    assert ev["passed"] is True
    assert ev["findings"] == []


def test_scene_graph_catches_all_7_defects(tmp_path: Path) -> None:
    # 1. White-on-white hatch
    fig1, ax1 = plt.subplots(figsize=(5, 3.5), dpi=120)
    ax1.bar([0], [1.0], facecolor="#FFFFFF", edgecolor="#FFFFFF", hatch="///")
    sg1 = extract_scene_graph_v1(fig1, output_file="hatch.png")
    plt.close(fig1)
    assert "INVISIBLE_SAME_COLOR_HATCH" in {f["rule_code"] for f in evaluate_scene_graph(sg1)["findings"]}

    # 2. Clipped heatmap without colorbar
    fig2, ax2 = plt.subplots(figsize=(5, 3.5), dpi=120)
    data = np.array([[-3.0, 0.0], [1.0, 4.0]])
    ax2.imshow(data, vmin=-1.0, vmax=1.0)
    sg2 = extract_scene_graph_v1(fig2, output_file="hm.png")
    plt.close(fig2)
    assert "HEATMAP_MISSING_COLORBAR_WITH_CLIPPING" in {f["rule_code"] for f in evaluate_scene_graph(sg2)["findings"]}

    # 3. CVD-unsafe red-green palette
    fig3, ax3 = plt.subplots(figsize=(5, 3.5), dpi=120)
    ax3.scatter([1, 2], [1, 2], color="#D62728", s=40, label="Arm A")
    ax3.scatter([1.5, 2.5], [1.5, 2.5], color="#2CA02C", s=40, label="Arm B")
    sg3 = extract_scene_graph_v1(fig3, output_file="cvd.png")
    plt.close(fig3)
    assert "CVD_DEUTAN_UNSAFE_PALETTE" in {f["rule_code"] for f in evaluate_scene_graph(sg3)["findings"]}

    # 4. Legend artist parity mismatch
    fig4, ax4 = plt.subplots(figsize=(5, 3.5), dpi=120)
    from matplotlib.lines import Line2D
    ax4.scatter([1, 2], [1, 2], color="#2B59C3", s=40, label="Group A")
    fake_handle = Line2D([0], [0], marker="s", color="none", markerfacecolor="#D64045", markeredgecolor="#D64045", markersize=7)
    ax4.legend([fake_handle], ["Group A"])
    sg4 = extract_scene_graph_v1(fig4, output_file="leg.png")
    plt.close(fig4)
    assert "LEGEND_ARTIST_PARITY_MISMATCH" in {f["rule_code"] for f in evaluate_scene_graph(sg4)["findings"]}

    # 5. Y-label row-center drift (bar at y=7.0, label shifted to y=7.24 -> >> 1.5 pt)
    fig5, ax5 = plt.subplots(figsize=(5, 3.5), dpi=120)
    ax5.barh([7.0], [3.0], height=0.6, color="#2B59C3")
    ax5.set_ylim(6.0, 8.0)
    ax5.set_yticks([7.24])
    ax5.set_yticklabels(["Shifted row"])
    sg5 = extract_scene_graph_v1(fig5, output_file="ydrift.png")
    plt.close(fig5)
    assert "YLABEL_ROW_CENTER_DRIFT" in {f["rule_code"] for f in evaluate_scene_graph(sg5)["findings"]}

    # 6. Spine marker bisection
    fig6, ax6 = plt.subplots(figsize=(5, 3.5), dpi=120)
    ax6.scatter([0.0, 1.0], [0.5, 0.5], s=144, color="#2B59C3")
    ax6.set_xlim(0.0, 2.0)
    ax6.set_ylim(0.0, 1.0)
    sg6 = extract_scene_graph_v1(fig6, output_file="spine.png")
    plt.close(fig6)
    assert "SPINE_MARKER_BISECTION" in {f["rule_code"] for f in evaluate_scene_graph(sg6)["findings"]}

    # 7. Bound fact unplotted
    fig7, ax7 = plt.subplots(figsize=(5, 3.5), dpi=120)
    sc7 = ax7.scatter([1, 2], [1, 2], color="#2B59C3", s=36)
    sc7._danqing_fact_id = "F_PRESENT"
    sg7 = extract_scene_graph_v1(fig7, bound_fact_ids=["F_PRESENT", "F_MISSING"], output_file="unplot.png")
    plt.close(fig7)
    assert "BOUND_FACT_UNPLOTTED" in {f["rule_code"] for f in evaluate_scene_graph(sg7)["findings"]}

    # Verify savefig_verified(strict=True) blocks unplotted bound fact!
    fig8, ax8 = plt.subplots(figsize=(6, 4), dpi=120)
    sc8 = ax8.scatter([1, 2], [1, 2], color="#2B59C3", s=36)
    sc8._danqing_fact_id = "F_ONLY_ONE"
    ax8.set_xlim(0, 3)
    ax8.set_ylim(0, 3)
    with pytest.raises(ValueError, match="BOUND_FACT_UNPLOTTED"):
        savefig_verified(fig8, tmp_path / "blocked.png", bound_fact_ids=["F_ONLY_ONE", "F_GHOST"], strict=True)
    plt.close(fig8)
