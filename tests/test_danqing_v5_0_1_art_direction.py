"""Danqing v5.1.0 unit tests: Visual Art-Direction & Anti-Monotony Gates."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pytest

import danqing
from danqing.cli import DANQING_VERSION, _build_parser, main as cli_main
from danqing.mpl import savefig_verified
from danqing.rules import (
    VISUAL_RULE_REGISTRY,
    evaluate_scene_graph,
    list_registered_visual_rules,
    load_all_visual_rule_modules,
)
from danqing.rules.art_direction_rules import audit_deck_diversity
from danqing.scene_graph_v5 import extract_scene_graph_v1
from danqing.triad_contract import CONTRACT_VERSION
from danqing.visual_hygiene import audit_visual_bundle


def _write_sg(path: Path, fig: plt.Figure, out_name: str) -> dict:
    sg = extract_scene_graph_v1(fig, output_file=out_name)
    plt.close(fig)
    path.write_text(json.dumps(sg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return sg


def _make_forest_fig(title: str = "Forest panel") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=120)
    ys = np.arange(5)
    lo = np.array([0.7, 0.9, 0.5, 1.1, 0.8])
    hi = np.array([1.3, 1.8, 0.95, 2.2, 1.5])
    est = 0.5 * (lo + hi)
    ax.hlines(ys, lo, hi, color="#2B59C3", linewidth=1.6)
    ax.scatter(est, ys, s=36, color="#D64045", zorder=3)
    ax.axvline(1.0, ls="--", color="#64748B", linewidth=0.9)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"Cohort {i+1}" for i in range(5)], fontsize=8)
    ax.set_xlabel("Hazard Ratio", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    return fig


def test_version_parity_and_zero_orphan_v5_0_1_rules(tmp_path: Path) -> None:
    assert danqing.__version__ == "5.2.0"
    assert DANQING_VERSION == "5.2.0"
    assert CONTRACT_VERSION == "5.2.0"

    parser = _build_parser()
    sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
    assert len(sub_actions[0].choices) == 20
    assert "audit-deck-diversity" in sub_actions[0].choices

    load_all_visual_rule_modules()
    expected = {
        "TEXT_BOX_MASQUERADING_AS_PANEL",
        "OVERDENSE_MICRO_GLYPH_TABLE",
        "DECK_CHART_MONOTONY",
    }
    assert expected.issubset(set(list_registered_visual_rules()))
    rep = audit_visual_bundle(figures_dir=tmp_path)
    assert set(VISUAL_RULE_REGISTRY.keys()) == set(rep["visual_rules_executed"])


def test_catches_s05_s13_s15_text_boxes_and_respects_exemptions(tmp_path: Path) -> None:
    # S05-like panel: hollow rounded boxes + arrows + 10 lines of prose, NOT marked role='schematic'
    fig_s05, ax_s05 = plt.subplots(figsize=(6.0, 4.0), dpi=120)
    ax_s05.axis("off")
    ax_s05.add_patch(FancyBboxPatch((0.05, 0.55), 0.38, 0.35, boxstyle="round,pad=0.02", facecolor="#F8FAFC", edgecolor="#94A3B8"))
    ax_s05.add_patch(FancyBboxPatch((0.55, 0.55), 0.38, 0.35, boxstyle="round,pad=0.02", facecolor="#F8FAFC", edgecolor="#94A3B8"))
    ax_s05.add_patch(FancyArrowPatch((0.44, 0.72), (0.54, 0.72), arrowstyle="->"))
    for i in range(9):
        ax_s05.text(0.08, 0.86 - i * 0.09, f"Pipeline note line {i + 1}: qualitative narrative prose", fontsize=8)
    sg_s05 = extract_scene_graph_v1(fig_s05, output_file="s05_prose_boxes.png")
    plt.close(fig_s05)
    assert sg_s05["axes"][0]["data_primitive_count"] == 0
    hits_s05 = evaluate_scene_graph(sg_s05)["findings"]
    assert any(h["rule_code"] == "TEXT_BOX_MASQUERADING_AS_PANEL" and h["severity"] == "HIGH" for h in hits_s05)

    # S13-like panel: giant centered bullet summary box with light card rectangle
    fig_s13, ax_s13 = plt.subplots(figsize=(6.0, 4.0), dpi=120)
    ax_s13.axis("off")
    ax_s13.add_patch(Rectangle((0.05, 0.08), 0.90, 0.84, facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax_s13.text(0.5, 0.80, "Competing-risk summary", ha="center", fontsize=11, fontweight="bold")
    bullets = [
        "• Primary event remains directionally concordant",
        "• Non-cancer deaths account for minor fraction",
        "• Fine-Gray model aligns with cause-specific Cox",
        "• Sensitivity window yields stable cumulative curve",
    ]
    for i, b in enumerate(bullets):
        ax_s13.text(0.12, 0.62 - i * 0.12, b, fontsize=8.5)
    sg_s13 = extract_scene_graph_v1(fig_s13, output_file="s13_bullets.png")
    plt.close(fig_s13)
    assert sg_s13["axes"][0]["data_primitive_count"] == 0
    assert sg_s13["axes"][0]["bullet_line_count"] >= 4
    hits_s13 = evaluate_scene_graph(sg_s13)["findings"]
    assert any(h["rule_code"] == "TEXT_BOX_MASQUERADING_AS_PANEL" and h["severity"] == "HIGH" for h in hits_s13)

    # savefig_verified(strict=True) must block giant unmarked bullet box
    fig_blk, ax_blk = plt.subplots(figsize=(6.0, 4.0), dpi=120)
    ax_blk.axis("off")
    ax_blk.text(0.1, 0.8, "• Bullet 1\n• Bullet 2\n• Bullet 3\n• Bullet 4", fontsize=9)
    with pytest.raises(ValueError, match="TEXT_BOX_MASQUERADING_AS_PANEL"):
        savefig_verified(fig_blk, tmp_path / "blocked_bullet.png", strict=True)
    plt.close(fig_blk)

    # S15-like panel: 2-column wall of prose with decorative horizontal rule
    fig_s15, ax_s15 = plt.subplots(figsize=(6.0, 4.0), dpi=120)
    ax_s15.axis("off")
    ax_s15.plot([0.05, 0.95], [0.85, 0.85], color="#CBD5E1", linewidth=1.0)
    for i in range(5):
        ax_s15.text(0.06, 0.75 - i * 0.12, f"Left column prose statement {i+1}", fontsize=8)
        ax_s15.text(0.52, 0.75 - i * 0.12, f"Right column prose statement {i+1}", fontsize=8)
    sg_s15 = extract_scene_graph_v1(fig_s15, output_file="s15_prose_wall.png")
    plt.close(fig_s15)
    assert sg_s15["axes"][0]["data_primitive_count"] == 0
    assert any(h["rule_code"] == "TEXT_BOX_MASQUERADING_AS_PANEL" for h in evaluate_scene_graph(sg_s15)["findings"])

    # Exemption 1: explicit role='schematic' -> 0 FP
    fig_ex = plt.figure(figsize=(6.0, 4.0), dpi=120)
    ax_ex = fig_ex.add_axes([0.1, 0.15, 0.8, 0.75])
    ax_ex.axis("off")
    ax_ex._danqing_role = "schematic"
    ax_ex.add_patch(FancyBboxPatch((0.05, 0.55), 0.38, 0.35, boxstyle="round,pad=0.02", facecolor="#F8FAFC", edgecolor="#94A3B8"))
    ax_ex.add_patch(FancyArrowPatch((0.44, 0.72), (0.54, 0.72), arrowstyle="->"))
    for i in range(8):
        ax_ex.text(0.08, 0.86 - i * 0.09, f"• Step {i+1} schematic label", fontsize=8)
    sg_ex = extract_scene_graph_v1(fig_ex, output_file="schematic_exempt.png")
    plt.close(fig_ex)
    assert sg_ex["axes"][0]["chart_archetype"] == "schematic_or_diagram"
    assert not any(h["rule_code"] == "TEXT_BOX_MASQUERADING_AS_PANEL" for h in evaluate_scene_graph(sg_ex)["findings"])

    # Exemption 2: explicit gid='role:legend' -> 0 FP
    fig_lg = plt.figure(figsize=(6.0, 4.0), dpi=120)
    ax_lg = fig_lg.add_axes([0.1, 0.15, 0.8, 0.75])
    ax_lg.axis("off")
    ax_lg.set_gid("role:legend")
    ax_lg.text(0.1, 0.7, "• Item A\n• Item B\n• Item C\n• Item D", fontsize=8)
    sg_lg = extract_scene_graph_v1(fig_lg, output_file="legend_exempt.png")
    plt.close(fig_lg)
    assert not any(h["rule_code"] == "TEXT_BOX_MASQUERADING_AS_PANEL" for h in evaluate_scene_graph(sg_lg)["findings"])

    # Exemption 3: compact footer/header axes (<12% canvas area) + suptitle -> 0 FP
    fig_ft = plt.figure(figsize=(6.0, 4.0), dpi=120)
    ax_data = fig_ft.add_axes([0.15, 0.22, 0.78, 0.65])
    ax_data.scatter([1, 2, 3], [2, 3, 4], color="#2B59C3", s=36)
    ax_footer = fig_ft.add_axes([0.05, 0.02, 0.90, 0.08])
    ax_footer.axis("off")
    ax_footer.text(0.0, 0.5, "• Footnote A\n• Footnote B\n• Footnote C", fontsize=7.5)
    fig_ft.suptitle("Clean figure with compact footer", fontsize=10, fontweight="bold")
    sg_ft = extract_scene_graph_v1(fig_ft, output_file="compact_footer.png")
    plt.close(fig_ft)
    assert not any(h["rule_code"] == "TEXT_BOX_MASQUERADING_AS_PANEL" for h in evaluate_scene_graph(sg_ft)["findings"])


def test_catches_s18_46row_micro_glyph_table_and_clean_zero_fp() -> None:
    # Synthetic S18 46-row micro-table with cryptic A U B P T R column headers
    fig_s18, ax_s18 = plt.subplots(figsize=(7.0, 4.5), dpi=120)
    ax_s18.axis("off")
    hdrs = ["Cohort", "A", "U", "B", "P", "T", "R"]
    xs = [0.02, 0.35, 0.46, 0.57, 0.68, 0.79, 0.90]
    for x, h in zip(xs, hdrs):
        ax_s18.text(x, 0.97, h, fontsize=6.5, fontweight="bold")
    ys = np.linspace(0.93, 0.02, 46)
    for r_i, y in enumerate(ys):
        ax_s18.text(xs[0], y, f"Cohort_{r_i + 1:02d}", fontsize=5.0)
        for c_i in range(1, 7):
            ax_s18.text(xs[c_i], y, f"{(r_i + c_i) % 9 / 10:.1f}", fontsize=5.0)
    sg_s18 = extract_scene_graph_v1(fig_s18, output_file="s18_46row.png")
    plt.close(fig_s18)
    ax0 = sg_s18["axes"][0]
    assert ax0["table_row_count"] >= 46
    assert ax0["short_header_tokens"] == ["A", "U", "B", "P", "T", "R"]
    hits_s18 = evaluate_scene_graph(sg_s18)["findings"]
    assert any(h["rule_code"] == "OVERDENSE_MICRO_GLYPH_TABLE" and h["severity"] == "HIGH" for h in hits_s18)

    # Synthetic 28-row matplotlib ax.table packed into axes height (tight spacing <9 pt) with full headers
    fig_t, ax_t = plt.subplots(figsize=(6.0, 3.0), dpi=120)
    ax_t.axis("off")
    cell_text = [[f"Row {i}", "0.72", "0.14", "0.61"] for i in range(28)]
    ax_t.table(cellText=cell_text, colLabels=["Cohort", "AUROC", "Brier", "Slope"], loc="center", bbox=[0.0, 0.0, 1.0, 1.0])
    sg_t = extract_scene_graph_v1(fig_t, output_file="tight_table.png")
    plt.close(fig_t)
    assert sg_t["axes"][0]["table_row_count"] >= 28
    assert sg_t["axes"][0]["row_spacing_pt"] < 9.0
    assert any(h["rule_code"] == "OVERDENSE_MICRO_GLYPH_TABLE" for h in evaluate_scene_graph(sg_t)["findings"])

    # Clean compact 8-row summary table with readable headers -> 0 FP
    fig_ok, ax_ok = plt.subplots(figsize=(6.0, 3.5), dpi=120)
    ax_ok.axis("off")
    ok_rows = [[f"Cohort {i}", "0.74", "0.12", "0.65"] for i in range(8)]
    ax_ok.table(cellText=ok_rows, colLabels=["Cohort", "AUROC", "Brier", "Slope"], loc="center")
    sg_ok = extract_scene_graph_v1(fig_ok, output_file="clean_compact_table.png")
    plt.close(fig_ok)
    assert not any(
        h["rule_code"] in ("OVERDENSE_MICRO_GLYPH_TABLE", "TEXT_BOX_MASQUERADING_AS_PANEL")
        for h in evaluate_scene_graph(sg_ok)["findings"]
    )


def test_monotonous_10plate_deck_vs_diverse_10plate_deck_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # A. Monotonous 10-plate deck (all horizontal forest plots)
    mono_dir = tmp_path / "monotonous_deck"
    mono_dir.mkdir()
    for i in range(10):
        fig = _make_forest_fig(title=f"Slide {i + 1} Forest")
        _write_sg(mono_dir / f"S{i + 1:02d}.scene_graph.v1.json", fig, f"S{i + 1:02d}.png")

    rc_fail = cli_main(["audit-deck-diversity", "--figures-dir", str(mono_dir), "--json", "--fail-on-anomaly"])
    out_mono = json.loads(capsys.readouterr().out)
    assert rc_fail == 1
    assert out_mono["verdict"] == "DECK-ART-DIRECTION-FINDINGS"
    assert out_mono["plate_count"] == 10
    assert out_mono["dominant_archetype"] == "horizontal_forest_or_lollipop"
    assert out_mono["dominant_share"] == 1.0
    assert any(f["rule_code"] == "DECK_CHART_MONOTONY" and f["severity"] == "WARNING" for f in out_mono["findings"])

    # Without --fail-on-anomaly exits 0
    rc_ok = cli_main(["audit-deck-diversity", "--figures-dir", str(mono_dir), "--json"])
    _ = capsys.readouterr()
    assert rc_ok == 0

    # audit_visual_bundle also surfaces DECK_CHART_MONOTONY
    bundle_rep = audit_visual_bundle(figures_dir=mono_dir)
    assert any(f["rule_code"] == "DECK_CHART_MONOTONY" for f in bundle_rep["findings"])

    # B. Diverse 10-plate deck -> 0 FP!
    div_dir = tmp_path / "diverse_deck"
    div_dir.mkdir()

    # 1. Oncoprint (grid of colored rectangles)
    fig1, ax1 = plt.subplots(figsize=(6.0, 3.6), dpi=120)
    palette_oc = ["#2B59C3", "#D64045", "#E9C46A", "#CBD5E1"]
    for r in range(4):
        for c in range(6):
            ax1.add_patch(Rectangle((c + 0.05, r + 0.05), 0.9, 0.9, facecolor=palette_oc[(r + c) % 4], edgecolor="white"))
    ax1.set_xlim(0, 6)
    ax1.set_ylim(0, 4)
    ax1.set_title("Oncoprint matrix")
    sg1 = _write_sg(div_dir / "P01_oncoprint.scene_graph.v1.json", fig1, "P01_oncoprint.png")
    assert sg1["axes"][0]["chart_archetype"] == "heatmap_or_bubble"

    # 2. Spline curve + CI band
    fig2, ax2 = plt.subplots(figsize=(6.0, 3.6), dpi=120)
    x = np.linspace(0, 5, 40)
    y = np.exp(-0.3 * x) + 0.2
    ax2.plot(x, y, color="#2B59C3", linewidth=2.0)
    ax2.fill_between(x, y - 0.1, y + 0.1, color="#2B59C3", alpha=0.2)
    ax2.set_title("Continuous spline hazard")
    sg2 = _write_sg(div_dir / "P02_spline.scene_graph.v1.json", fig2, "P02_spline.png")
    assert sg2["axes"][0]["chart_archetype"] == "curve_spline_or_km"

    # 3. Kaplan-Meier step curve
    fig3, ax3 = plt.subplots(figsize=(6.0, 3.6), dpi=120)
    ax3.step([0, 3, 6, 9, 12, 18], [1.0, 0.9, 0.78, 0.65, 0.55, 0.48], where="post", color="#D64045")
    ax3.step([0, 4, 8, 12, 16, 18], [1.0, 0.85, 0.62, 0.45, 0.30, 0.22], where="post", color="#2B59C3")
    ax3.set_title("Kaplan-Meier survival")
    sg3 = _write_sg(div_dir / "P03_km.scene_graph.v1.json", fig3, "P03_km.png")
    assert sg3["axes"][0]["chart_archetype"] == "curve_spline_or_km"

    # 4. Continuous scatter
    fig4, ax4 = plt.subplots(figsize=(6.0, 3.6), dpi=120)
    xs4 = np.linspace(-2.0, 2.0, 25)
    ys4 = 0.7 * xs4 + 0.15 * np.sin(xs4 * 3.0)
    ax4.scatter(xs4, ys4, s=28, color="#2A9D8F")
    ax4.set_xlabel("Log2 FC Cohort A")
    ax4.set_ylabel("Log2 FC Cohort B")
    ax4.set_title("Concordance scatter")
    sg4 = _write_sg(div_dir / "P04_scatter.scene_graph.v1.json", fig4, "P04_scatter.png")
    assert sg4["axes"][0]["chart_archetype"] == "scatter_or_contour"

    # 5. Butterfly mirrored horizontal bar
    fig5, ax5 = plt.subplots(figsize=(6.0, 3.6), dpi=120)
    yb = np.arange(5)
    ax5.barh(yb, [-1.2, -0.8, -1.5, -0.4, -0.9], color="#2B59C3", label="Responder")
    ax5.barh(yb, [0.9, 1.4, 0.6, 1.1, 0.7], color="#D64045", label="Non-responder")
    ax5.set_title("Butterfly comparison")
    sg5 = _write_sg(div_dir / "P05_butterfly.scene_graph.v1.json", fig5, "P05_butterfly.png")
    assert sg5["axes"][0]["chart_archetype"] == "butterfly_or_diverging"

    # 6. Heatmap with colorbar
    fig6, ax6 = plt.subplots(figsize=(6.0, 3.6), dpi=120)
    mat = np.linspace(-1.0, 1.0, 36).reshape(6, 6)
    im = ax6.imshow(mat, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
    fig6.colorbar(im, ax=ax6)
    ax6.set_title("Clustered heatmap")
    sg6 = _write_sg(div_dir / "P06_heatmap.scene_graph.v1.json", fig6, "P06_heatmap.png")
    assert sg6["axes"][0]["chart_archetype"] == "heatmap_or_bubble"

    # 7. Paired donor slope trajectory
    fig7, ax7 = plt.subplots(figsize=(6.0, 3.6), dpi=120)
    for pre, post in [(1.0, 1.8), (1.3, 2.2), (0.9, 1.5), (1.5, 2.5), (1.1, 1.4)]:
        ax7.plot([0, 1], [pre, post], marker="o", color="#7B2CBF")
    ax7.set_xticks([0, 1])
    ax7.set_xticklabels(["Pre", "Post"])
    ax7.set_title("Paired donor slope")
    sg7 = _write_sg(div_dir / "P07_slope.scene_graph.v1.json", fig7, "P07_slope.png")
    assert sg7["axes"][0]["chart_archetype"] == "slope_or_trajectory"

    # 8. Explicit schematic diagram
    fig8, ax8 = plt.subplots(figsize=(6.0, 3.6), dpi=120)
    ax8.axis("off")
    ax8._danqing_role = "schematic"
    ax8.add_patch(FancyBboxPatch((0.08, 0.35), 0.30, 0.30, boxstyle="round,pad=0.02", facecolor="#E2E8F0", edgecolor="#475569"))
    ax8.add_patch(FancyBboxPatch((0.60, 0.35), 0.30, 0.30, boxstyle="round,pad=0.02", facecolor="#E2E8F0", edgecolor="#475569"))
    ax8.add_patch(FancyArrowPatch((0.40, 0.50), (0.58, 0.50), arrowstyle="->"))
    ax8.text(0.23, 0.50, "Input", ha="center", va="center")
    ax8.text(0.75, 0.50, "Model", ha="center", va="center")
    sg8 = _write_sg(div_dir / "P08_schematic.scene_graph.v1.json", fig8, "P08_schematic.png")
    assert sg8["axes"][0]["chart_archetype"] == "schematic_or_diagram"

    # 9. UMAP embedding
    fig9, ax9 = plt.subplots(figsize=(6.0, 3.6), dpi=120)
    t = np.linspace(0, 2 * np.pi, 30)
    ax9.scatter(np.cos(t), np.sin(t), s=24, color="#E9C46A")
    ax9.set_xlabel("UMAP 1")
    ax9.set_ylabel("UMAP 2")
    ax9.set_title("CD8 T cell embedding")
    sg9 = _write_sg(div_dir / "P09_umap.scene_graph.v1.json", fig9, "P09_umap.png")
    assert sg9["axes"][0]["chart_archetype"] == "umap_or_embedding"

    # 10. Paired forest
    fig10 = _make_forest_fig(title="Dual-track paired forest")
    sg10 = _write_sg(div_dir / "P10_paired_forest.scene_graph.v1.json", fig10, "P10_paired_forest.png")
    assert sg10["axes"][0]["chart_archetype"] == "horizontal_forest_or_lollipop"

    rc_div = cli_main(["audit-deck-diversity", "--figures-dir", str(div_dir), "--json", "--fail-on-anomaly"])
    out_div = json.loads(capsys.readouterr().out)
    assert rc_div == 0, out_div
    assert out_div["verdict"] == "DECK-DIVERSE-CLEAN"
    assert out_div["findings"] == []
    assert len(out_div["distinct_archetypes"]) >= 7
    assert out_div["dominant_share"] < 0.30
    assert audit_deck_diversity(div_dir)["anomalies_detected"] is False
