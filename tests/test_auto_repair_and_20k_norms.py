"""Tests for Danqing GOLD_CLASSIC_20K 98,606-figure norms and iterative auto-repair engine."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from danqing.auto_repair import repair_figure_layout
from danqing.mpl import savefig_verified
from danqing.visual_kb import audit_figure_caption_norms_20k, load_gold_20k_figure_norms
from danqing.vlm_forensics import audit_png_pixel_geometry


def test_01_gold_20k_figure_norms_and_caption_audit() -> None:
    norms = load_gold_20k_figure_norms()
    assert norms["total_figures"] >= 90000
    for modality in ("spatial_tissue", "heatmap", "umap_tsne", "volcano", "kaplan_meier", "forest_plot"):
        assert modality in norms["by_modality"]
        assert norms["by_modality"][modality]["n_figures"] > 400

    bad_spatial = audit_figure_caption_norms_20k(
        "Representative H&E image showing immune infiltration.",
        "spatial_tissue",
        panel_count=2,
    )
    bad_codes = {a["rule_code"] for a in bad_spatial["advisories"]}
    assert "SPATIAL_CAPTION_MISSING_SCALE_BAR" in bad_codes
    assert "CAPTION_BELOW_P25_DEPTH" in bad_codes

    good_volcano = audit_figure_caption_norms_20k(
        "Volcano plot of differential gene expression comparing Combo vs IgG across N=8 biological replicates "
        "(n = 4 mice per arm; two-sided Wald test with Benjamini-Hochberg adjusted p < 0.05). Panel a shows "
        "log2 fold change versus -log10 FDR across 12,480 expressed genes; highlighted markers Spp1, Trem2, "
        "Cxcl9, Gpnmb, and Cd8a represent validated tumor-associated macrophage and effector T-cell state "
        "programs in liver, while Panel b summarizes sensitivity analysis and concordance across independent cohorts.",
        "volcano",
        panel_count=2,
    )
    assert good_volcano["status"] == "NORMS-ALIGNED"


def test_02_auto_repair_resolves_overlapping_volcano_labels_and_tiny_fonts(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=150)
    xs = [-2.1, -1.5, 0.2, 1.4, 1.5, 1.55, 2.3]
    ys = [1.2, 3.4, 0.8, 4.1, 4.2, 4.25, 5.1]
    ax.scatter(xs, ys, s=48, color="#4E79A7")
    # Deliberately collide 3 text labels at nearly identical coordinates with tiny 4.5 pt font
    ax.text(1.42, 4.12, "Spp1", fontsize=4.5)
    ax.text(1.45, 4.16, "Trem2", fontsize=4.5)
    ax.text(1.48, 4.20, "Gpnmb", fontsize=4.5)
    ax.set_title("Volcano DEG Screening", fontsize=5.5)
    ax.set_xlabel("log2 Fold Change", fontsize=5.0)
    ax.set_ylabel("-log10 FDR", fontsize=5.0)

    raw_png = tmp_path / "broken_volcano.png"
    with pytest.raises(ValueError, match="savefig_verified blocked"):
        savefig_verified(fig, raw_png, target_width_in=9.2, min_eff_pt=7.0, strict=True)

    fixed_png = tmp_path / "repaired_volcano.png"
    manifest = savefig_verified(
        fig,
        fixed_png,
        target_width_in=9.2,
        min_eff_pt=7.0,
        auto_repair=True,
        strict=True,
        dpi=150,
    )
    plt.close(fig)

    assert manifest["strict_passed"] is True
    assert manifest["collision_report"]["collision_count"] == 0
    assert manifest["min_eff_pt_observed"] >= 7.0
    assert manifest["auto_repair_report"]["before_collisions"] > 0
    assert manifest["auto_repair_report"]["after_collisions"] == 0

    px_audit = audit_png_pixel_geometry(fixed_png)
    assert px_audit == []


def test_03_auto_repair_fixes_clipped_margins_and_overlapping_ticks(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=150)
    cats = ["Hepatocyte_Periportal_Cyp2e1", "Macrophage_SPP1_TREM2", "Endothelial_LSEC_Clever1", "CD8_Effector_Gzmk"]
    ax.bar(range(len(cats)), [42, 68, 31, 55], color="#5FA292")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel("Cell Population Abundance (%)", fontsize=9.0)
    ax.set_title("Very Long Multi-Cohort Compartment Comparison Across Arms", fontsize=10.0)
    # Deliberately tight margins causing tick overlap and outer border clipping
    fig.subplots_adjust(left=0.04, right=0.99, bottom=0.04, top=0.98)

    fixed_png = tmp_path / "repaired_ticks_margins.png"
    manifest = savefig_verified(
        fig,
        fixed_png,
        target_width_in=8.0,
        min_eff_pt=7.0,
        auto_repair=True,
        strict=True,
        dpi=150,
    )
    plt.close(fig)

    assert manifest["strict_passed"] is True
    assert manifest["collision_report"]["collision_count"] == 0
    assert manifest["auto_repair_report"]["after_border_clips"] == 0

    px_audit = audit_png_pixel_geometry(fixed_png)
    assert px_audit == []


def test_04_auto_repair_fixes_multipanel_bar_labels_and_legend_collision(tmp_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=150)
    fig.subplots_adjust(wspace=0.26, right=0.98, top=0.94, bottom=0.14)

    # Panel A: overlapping bar labels + tiny fonts
    bars = ax1.bar([0, 1, 2], [20, 22, 21], width=0.55, color="#E09F5A")
    for b, lbl in zip(bars, ["20.4%", "22.1%", "21.0%"]):
        ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() - 1.5, lbl, ha="center", fontsize=4.5)
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(["Control", "DrugA", "Combo"], fontsize=4.5)
    ax1.set_title("Panel A: Bar Labels", fontsize=6.0)

    # Panel B: legend placed directly over high plotted curve
    x = [1, 2, 3, 4]
    ax2.plot(x, [10, 40, 80, 95], marker="o", color="#2B59C3", label="Combo Arm")
    ax2.plot(x, [10, 20, 35, 50], marker="s", color="#157F76", label="IgG Control")
    ax2.legend(loc="upper right", fontsize=5.0)
    ax2.set_title("Panel B: Survival Trend", fontsize=6.0)

    rep = repair_figure_layout(fig, target_width_in=9.2, min_eff_pt=7.0)
    out_png = tmp_path / "repaired_multipanel.png"
    manifest = savefig_verified(fig, out_png, target_width_in=9.2, min_eff_pt=7.0, strict=True, dpi=150)
    plt.close(fig)

    assert rep["repaired_clean"] is True
    assert manifest["strict_passed"] is True
    assert manifest["min_eff_pt_observed"] >= 7.0
    assert audit_png_pixel_geometry(out_png) == []


def test_05_auto_repair_dense_umap_scatter_and_forest_errorbar(tmp_path: Path) -> None:
    # 1) Dense UMAP/tSNE scatter cluster with colliding cluster annotations
    fig_u, ax_u = plt.subplots(figsize=(5.4, 4.2), dpi=150)
    xs = [-1.8 + 0.55 * (i % 8) for i in range(56)]
    ys = [-1.4 + 0.45 * (i // 8) for i in range(56)]
    ax_u.scatter(xs, ys, s=36, color="#5FA292")
    ax_u.text(-0.2, 0.0, "Mac_SPP1", fontsize=8.0)
    ax_u.text(-0.1, 0.05, "CD8_Tex", fontsize=8.0)
    ax_u.text(0.0, 0.1, "Treg_Ccr8", fontsize=8.0)
    ax_u.set_title("Dense UMAP Embedding", fontsize=9.0)
    ax_u.set_xlabel("UMAP_1", fontsize=8.0)
    ax_u.set_ylabel("UMAP_2", fontsize=8.0)

    umap_png = tmp_path / "repaired_umap.png"
    m_umap = savefig_verified(
        fig_u, umap_png, target_width_in=7.2, min_eff_pt=7.0, auto_repair=True, strict=True, dpi=150
    )
    plt.close(fig_u)
    assert m_umap["strict_passed"] is True
    assert m_umap["collision_report"]["collision_count"] == 0
    assert m_umap["auto_repair_report"]["after_collisions"] == 0
    assert audit_png_pixel_geometry(umap_png) == []

    # 2) Forest plot with HR labels colliding directly against horizontal errorbar LineCollection segments
    fig_f, ax_f = plt.subplots(figsize=(5.4, 3.8), dpi=150)
    hrs = [0.62, 0.78, 1.35]
    y_pos = [0, 1, 2]
    ax_f.errorbar(hrs, y_pos, xerr=[[0.15, 0.18, 0.22], [0.20, 0.21, 0.25]], fmt="o", color="#4E79A7", capsize=3)
    ax_f.axvline(1.0, linestyle="--", color="#555555")
    for hr_val, yp in zip(hrs, y_pos):
        ax_f.text(hr_val, yp, f"HR={hr_val:.2f}", fontsize=8.0)
    ax_f.set_yticks(y_pos)
    ax_f.set_yticklabels(["Combo", "DrugB", "DrugA"], fontsize=8.0)
    ax_f.set_ylim(-0.7, 2.7)
    ax_f.set_xlim(0.2, 1.9)
    ax_f.set_title("Cohort Forest Plot", fontsize=9.0)
    ax_f.set_xlabel("Hazard Ratio (95% CI)", fontsize=8.0)

    forest_png = tmp_path / "repaired_forest.png"
    m_forest = savefig_verified(
        fig_f, forest_png, target_width_in=7.2, min_eff_pt=7.0, auto_repair=True, strict=True, dpi=150
    )
    plt.close(fig_f)
    assert m_forest["strict_passed"] is True
    assert m_forest["collision_report"]["collision_count"] == 0
    assert m_forest["auto_repair_report"]["before_collisions"] > 0
    assert m_forest["auto_repair_report"]["after_collisions"] == 0
    assert audit_png_pixel_geometry(forest_png) == []
