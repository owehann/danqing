"""Tests for Danqing Phase P12 (`v2.1.1`) live canvas hardening fixes (`P12-1` to `P12-5`)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import danqing
from danqing.cli import _build_parser
from danqing.mpl import bind_claim, extract_figure_canvas_manifest, savefig_verified
from danqing.visual_hygiene import check_figure_collisions


def test_p12_version_schema_and_exact_10_cli_subcommands(tmp_path: Path) -> None:
    assert danqing.__version__ == "4.0.10"
    parser = _build_parser()
    subparsers_action = next(
        a for a in parser._actions if getattr(a, "choices", None) is not None and isinstance(a.choices, dict)
    )
    assert len(subparsers_action.choices) == 18

    fig, ax = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax.plot([0, 1, 2], [1.0, 2.0, 3.0])
    ax.set_title("Schema Version Check", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("X", fontsize=9.5)
    ax.set_ylabel("Y", fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    manifest = savefig_verified(fig, tmp_path / "p12_schema.png", target_width_in=9.2, strict=True)
    plt.close(fig)
    assert manifest["schema_version"] == "danqing.canvas_manifest.v2.0"
    assert manifest["tight_aspect_drift_pct"] == 0.0


def test_p12_1_text_or_legend_outside_canvas(tmp_path: Path) -> None:
    # Violation 1: Legend outside right canvas edge (> 3% aspect drift) -> blocked even with bbox_inches="tight"
    fig_leg, ax_leg = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_leg.plot([0, 1, 2], [1.0, 2.0, 1.5], color="#4E79A7", label="Treatment Arm Alpha Extended Label")
    ax_leg.plot([0, 1, 2], [1.2, 1.7, 2.2], color="#C85A53", label="Treatment Arm Beta Extended Label")
    ax_leg.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.5)
    ax_leg.set_title("Overflowing External Legend", fontsize=10.5, fontweight="bold")
    ax_leg.tick_params(labelsize=8.5)

    col_rep = check_figure_collisions(fig_leg, min_pad_px=2.0)
    ov_cols = [c for c in col_rep["collisions"] if c["rule_code"] == "TEXT_OR_LEGEND_OUTSIDE_CANVAS"]
    assert ov_cols and ov_cols[0]["severity"] == "CRITICAL"

    m_leg = extract_figure_canvas_manifest(fig_leg, target_width_in=9.2)
    ov_clips = [h for h in m_leg["clipping_hits"] if h.get("rule_code") == "TEXT_OR_LEGEND_OUTSIDE_CANVAS"]
    assert ov_clips and ov_clips[0]["severity"] == "CRITICAL"
    assert m_leg["tight_aspect_drift_pct"] > 3.0

    with pytest.raises(ValueError, match="TEXT_OR_LEGEND_OUTSIDE_CANVAS"):
        savefig_verified(fig_leg, tmp_path / "leg_out.png", target_width_in=9.2, strict=True)
    with pytest.raises(ValueError, match="TEXT_OR_LEGEND_OUTSIDE_CANVAS"):
        savefig_verified(fig_leg, tmp_path / "leg_out_tight.png", target_width_in=9.2, strict=True, bbox_inches="tight")
    plt.close(fig_leg)

    # Violation 2: Free text outside right canvas edge -> blocked
    fig_txt, ax_txt = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_txt.plot([0, 1, 2], [1.0, 2.0, 3.0])
    ax_txt.text(1.18, 0.5, "Overflowing Side Note Text", transform=ax_txt.transAxes, fontsize=9.5)
    ax_txt.set_title("Text Overflow", fontsize=10.5, fontweight="bold")
    ax_txt.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="TEXT_OR_LEGEND_OUTSIDE_CANVAS"):
        savefig_verified(fig_txt, tmp_path / "txt_out.png", target_width_in=9.2, strict=True)
    plt.close(fig_txt)

    # Clean control 1: Standard subplot with legend inside canvas and off-range pre-allocated ticks -> 0 FP
    fig_ok, ax_ok = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_ok.plot([0.0, 1.0, 2.0, 3.0], [1.0, 1.8, 1.4, 2.2], color="#4E79A7", label="Cohort A")
    ax_ok.set_xlim(0.0, 3.0)
    ax_ok.set_ylim(0.5, 2.8)
    ax_ok.legend(loc="upper left", fontsize=8.5)
    ax_ok.set_title("Clean Contained Layout", fontsize=10.5, fontweight="bold")
    ax_ok.set_xlabel("Time (months)", fontsize=9.5)
    ax_ok.set_ylabel("Score", fontsize=9.5)
    ax_ok.tick_params(labelsize=8.5)
    m_ok = savefig_verified(fig_ok, tmp_path / "contained_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_ok)
    assert not any(h.get("rule_code") == "TEXT_OR_LEGEND_OUTSIDE_CANVAS" for h in m_ok["clipping_hits"])
    assert m_ok["strict_passed"] is True

    # Clean control 2: Tiny ~5px canvas overflow (<= 3% aspect drift) blocked without tight, allowed with bbox_inches="tight"
    fig_tiny, ax_tiny = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_tiny.plot([0, 1, 2], [1.0, 2.0, 3.0])
    ax_tiny.set_title("Minor Margin Nudge", fontsize=10.5, fontweight="bold")
    ax_tiny.tick_params(labelsize=8.5)
    # Place text so its right edge extends just ~5 px past figure width (~0.5% aspect drift)
    fig_tiny.text(0.996, 0.5, "Tag", ha="left", va="center", fontsize=8.5)
    m_tiny = extract_figure_canvas_manifest(fig_tiny, target_width_in=9.2)
    assert any(h.get("rule_code") == "TEXT_OR_LEGEND_OUTSIDE_CANVAS" for h in m_tiny["clipping_hits"])
    assert 0.0 < m_tiny["tight_aspect_drift_pct"] <= 3.0
    with pytest.raises(ValueError, match="TEXT_OR_LEGEND_OUTSIDE_CANVAS"):
        savefig_verified(fig_tiny, tmp_path / "tiny_no_tight.png", target_width_in=9.2, strict=True)
    m_tiny_ok = savefig_verified(
        fig_tiny,
        tmp_path / "tiny_with_tight.png",
        target_width_in=9.2,
        strict=True,
        bbox_inches="tight",
    )
    plt.close(fig_tiny)
    assert m_tiny_ok["strict_passed"] is True


def test_p12_2_grouped_bar_clustering_and_alignment(tmp_path: Path) -> None:
    cats = ["Cat 1", "Cat 2", "Cat 3", "Cat 4", "Cat 5", "Cat 6"]
    xs = np.arange(len(cats), dtype=float)
    w = 0.25

    # Clean control 1: 6 categories x 3 grouped bars with all 6 centered labels -> passes cleanly
    fig_ok, ax_ok = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_ok.bar(xs - w, [1.2, 1.5, 1.8, 1.4, 2.0, 1.6], width=w, color="#4E79A7", label="Arm A")
    ax_ok.bar(xs, [1.4, 1.7, 1.6, 1.9, 2.2, 1.8], width=w, color="#5FA292", label="Arm B")
    ax_ok.bar(xs + w, [1.8, 2.1, 2.0, 2.3, 2.5, 2.1], width=w, color="#C85A53", label="Arm C")
    ax_ok.set_xticks(xs)
    ax_ok.set_xticklabels(cats)
    ax_ok.set_ylim(0, 3.3)
    ax_ok.legend(loc="upper left", ncol=3, fontsize=8.5)
    ax_ok.set_title("Grouped Bar Complete Labels", fontsize=10.5, fontweight="bold")
    ax_ok.set_ylabel("Expression", fontsize=9.5)
    ax_ok.tick_params(labelsize=8.5)
    m_ok = savefig_verified(fig_ok, tmp_path / "grouped_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_ok)
    assert m_ok["label_omission_hits"] == []

    # Clean control 2: Stacked bars (5 categories x 2 stacks) with all 5 labels -> passes cleanly
    fig_stk, ax_stk = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    s_cats = ["S1", "S2", "S3", "S4", "S5"]
    s_x = np.arange(len(s_cats), dtype=float)
    ax_stk.bar(s_x, [30.0, 40.0, 35.0, 45.0, 25.0], color="#4E79A7", label="Sub 1")
    ax_stk.bar(s_x, [20.0, 25.0, 30.0, 20.0, 35.0], bottom=[30.0, 40.0, 35.0, 45.0, 25.0], color="#E09F5A", label="Sub 2")
    ax_stk.set_xticks(s_x)
    ax_stk.set_xticklabels(s_cats)
    ax_stk.set_ylim(0, 90.0)
    ax_stk.legend(loc="upper right", fontsize=8.5)
    ax_stk.set_title("Stacked Bar Complete Labels", fontsize=10.5, fontweight="bold")
    ax_stk.set_ylabel("Count", fontsize=9.5)
    ax_stk.tick_params(labelsize=8.5)
    m_stk = savefig_verified(fig_stk, tmp_path / "stacked_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_stk)
    assert m_stk["label_omission_hits"] == []

    # Violation 1: Grouped bars (6 categories x 3 groups) with strided [::2] labels (3/6 = 50% < 75%) -> blocked
    fig_str, ax_str = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_str.bar(xs - w, [1.2, 1.5, 1.8, 1.4, 2.0, 1.6], width=w, color="#4E79A7", label="Arm A")
    ax_str.bar(xs, [1.4, 1.7, 1.6, 1.9, 2.2, 1.8], width=w, color="#5FA292", label="Arm B")
    ax_str.bar(xs + w, [1.8, 2.1, 2.0, 2.3, 2.5, 2.1], width=w, color="#C85A53", label="Arm C")
    ax_str.set_xticks(xs[::2])
    ax_str.set_xticklabels(cats[::2])
    ax_str.set_ylim(0, 3.3)
    ax_str.legend(loc="upper left", ncol=3, fontsize=8.5)
    ax_str.set_title("Grouped Bar Strided Labels", fontsize=10.5, fontweight="bold")
    ax_str.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="STRIDED_CATEGORY_LABEL_OMISSION"):
        savefig_verified(fig_str, tmp_path / "grouped_strided.png", target_width_in=9.2, strict=True)
    plt.close(fig_str)

    # Violation 2: Grouped bars with categorical ticks shifted completely off-cluster -> blocked
    fig_off, ax_off = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    x_wide = np.arange(6, dtype=float) * 2.0
    ax_off.bar(x_wide - 0.25, [1.2, 1.5, 1.8, 1.4, 2.0, 1.6], width=0.25, color="#4E79A7", label="Arm A")
    ax_off.bar(x_wide + 0.25, [1.8, 2.1, 2.0, 2.3, 2.5, 2.1], width=0.25, color="#C85A53", label="Arm B")
    ax_off.set_xlim(-1.0, 12.0)
    ax_off.set_xticks([1.0, 3.0, 5.0, 7.0, 9.0, 11.0])
    ax_off.set_xticklabels(cats)
    ax_off.set_ylim(0, 3.3)
    ax_off.legend(loc="upper left", ncol=2, fontsize=8.5)
    ax_off.set_title("Off-Cluster Grouped Bar Ticks", fontsize=10.5, fontweight="bold")
    ax_off.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="STRIDED_CATEGORY_LABEL_OMISSION"):
        savefig_verified(fig_off, tmp_path / "grouped_offcluster.png", target_width_in=9.2, strict=True)
    plt.close(fig_off)


def test_p12_3_left_right_titles_ci_phrase_and_signed_metrics(tmp_path: Path) -> None:
    rgb_img = np.full((48, 48, 3), 240, dtype=np.uint8)
    rgb_img[8:40, 8:40] = [180, 90, 130]

    # (a) Clean control: loc="left" title carries H&E microscopy exemption -> 0 RASTER_PLOT_BYPASS
    fig_he, ax_he = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_he.imshow(rgb_img)
    ax_he.set_title("a  H&E Tissue Section ROI", loc="left", fontsize=10.5, fontweight="bold")
    ax_he.tick_params(labelsize=8.5)
    m_he = savefig_verified(fig_he, tmp_path / "left_title_he.png", target_width_in=9.2, strict=True)
    plt.close(fig_he)
    assert m_he["raster_bypass_hits"] == []

    # (a) Violation: loc="left" title declares Hazard Ratio without CI -> caught by EFFECT_RATIO_WITHOUT_CI
    fig_hr, ax_hr = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_hr.scatter([0.7, 1.4, 1.9], [0, 1, 2], color="#4E79A7", s=45)
    ax_hr.set_yticks([0, 1, 2])
    ax_hr.set_yticklabels(["Model 1", "Model 2", "Model 3"])
    ax_hr.set_title("b  Hazard Ratio Estimates", loc="left", fontsize=10.5, fontweight="bold")
    ax_hr.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="EFFECT_RATIO_WITHOUT_CI"):
        savefig_verified(fig_hr, tmp_path / "left_title_hr_no_ci.png", target_width_in=9.2, strict=True)
    plt.close(fig_hr)

    # (b) & (c) Clean controls: "95% CI" and expanded signed metric keywords with negative limits -> 0 FP
    for idx, xlabel in enumerate(
        [
            "Score (95% CI)",
            "Beta (95% CI)",
            "NES (95% CI)",
            "Effect Size (95% CI)",
            "t-statistic",
            "Excess Score",
            "Alignment Index",
        ]
    ):
        fig_s, ax_s = plt.subplots(figsize=(9.2, 4.5), dpi=120)
        ax_s.scatter([-1.1, 0.4, 1.2], [0, 1, 2], color="#4E79A7", s=40)
        ax_s.set_xlim(-2.0, 2.0)
        ax_s.set_xlabel(xlabel, fontsize=9.5)
        ax_s.set_yticks([0, 1, 2])
        ax_s.set_yticklabels(["Row A", "Row B", "Row C"])
        ax_s.set_title(f"Signed Metric {idx}", fontsize=10.5, fontweight="bold")
        ax_s.tick_params(labelsize=8.5)
        m_s = savefig_verified(fig_s, tmp_path / f"signed_ok_{idx}.png", target_width_in=9.2, strict=True)
        plt.close(fig_s)
        assert not any(h["rule_code"] == "NEGATIVE_PROBABILITY_SURVIVAL_AXIS" for h in m_s["stat_graphics_hits"])

    # (b) Violation still caught: Survival Probability (95% CI) with negative ylim -> blocked
    fig_surv, ax_surv = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_surv.step([0, 6, 12, 24], [1.0, 0.8, 0.6, 0.4], where="post")
    ax_surv.set_ylabel("Survival Probability (95% CI)", fontsize=9.5)
    ax_surv.set_ylim(-0.18, 1.05)
    ax_surv.set_title("c  Kaplan-Meier Survival", loc="left", fontsize=10.5, fontweight="bold")
    ax_surv.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="NEGATIVE_PROBABILITY_SURVIVAL_AXIS"):
        savefig_verified(fig_surv, tmp_path / "surv_ci_neg.png", target_width_in=9.2, strict=True)
    plt.close(fig_surv)


def test_p12_4_relaxed_fdr_010_global_vs_row_binding(tmp_path: Path) -> None:
    # Violation 1: Global threshold ("FDR < 0.10") with mixed grey + chromatic bars -> blocked
    fig_g, ax_g = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_g.barh(["Path A", "Path B", "Path C"], [2.1, 1.3, 1.9], color=["#C85A53", "#888888", "#C85A53"])
    ax_g.set_title("Enriched Pathways (FDR < 0.10)", fontsize=10.5, fontweight="bold")
    ax_g.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="RELAXED_FDR_010_HIGHLIGHT"):
        savefig_verified(fig_g, tmp_path / "global_fdr010.png", target_width_in=9.2, strict=True)
    plt.close(fig_g)

    # Violation 2: Per-row borderline "FDR = 0.070" bound to a CHROMATIC bar -> blocked
    fig_rb, ax_rb = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_rb.barh([0, 1, 2], [2.2, 1.4, 1.9], color=["#C85A53", "#C85A53", "#C85A53"])
    ax_rb.set_xlim(0.0, 3.2)
    ax_rb.set_yticks([0, 1, 2])
    ax_rb.set_yticklabels(["Gene A", "Gene B", "Gene C"])
    ax_rb.text(2.35, 0, "FDR = 0.004", va="center", fontsize=8.5)
    ax_rb.text(1.55, 1, "FDR = 0.070", va="center", fontsize=8.5)
    ax_rb.text(2.05, 2, "FDR = 0.012", va="center", fontsize=8.5)
    ax_rb.set_title("Chromatic Borderline Row", fontsize=10.5, fontweight="bold")
    ax_rb.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="RELAXED_FDR_010_HIGHLIGHT"):
        savefig_verified(fig_rb, tmp_path / "row_borderline_bad.png", target_width_in=9.2, strict=True)
    plt.close(fig_rb)

    # Clean control 1: Mixed horizontal forest plot where FDR=0.070 row is NEUTRAL GREY while FDR<0.05 rows are chromatic
    fig_ok, ax_ok = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ys = [0, 1, 2]
    ests = [1.4, 0.55, 1.1]
    los = [0.8, 0.05, 0.6]
    his = [2.0, 1.05, 1.6]
    cols = ["#C85A53", "#888888", "#C85A53"]
    ax_ok.scatter(ests, ys, c=cols, s=55, zorder=3)
    for y_i, lo, hi, col in zip(ys, los, his, cols):
        ax_ok.plot([lo, hi], [y_i, y_i], color=col, lw=1.8, zorder=2)
    ax_ok.set_xlim(-0.2, 3.2)
    ax_ok.set_yticks(ys)
    ax_ok.set_yticklabels(["Feature A", "Feature B", "Feature C"])
    ax_ok.text(2.2, 0, "FDR = 0.004", va="center", fontsize=8.5)
    ax_ok.text(2.2, 1, "FDR = 0.070 (NS)", va="center", fontsize=8.5)
    ax_ok.text(2.2, 2, "FDR = 0.012", va="center", fontsize=8.5)
    ax_ok.set_xlabel("Effect Size (95% CI)", fontsize=9.5)
    ax_ok.set_title("Mixed Significance Forest Plot", fontsize=10.5, fontweight="bold")
    ax_ok.tick_params(labelsize=8.5)
    m_ok = savefig_verified(fig_ok, tmp_path / "row_borderline_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_ok)
    assert m_ok["stat_graphics_hits"] == []

    # Clean control 2: Mixed vertical bar plot where borderline bar is neutral grey -> passes cleanly
    fig_vok, ax_vok = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_vok.bar([0, 1, 2], [2.1, 1.4, 1.9], color=["#4E79A7", "#888888", "#4E79A7"])
    ax_vok.set_ylim(0, 2.8)
    ax_vok.set_xticks([0, 1, 2])
    ax_vok.set_xticklabels(["Arm A", "Arm B", "Arm C"])
    ax_vok.text(0, 2.25, "FDR = 0.006", ha="center", fontsize=8.5)
    ax_vok.text(1, 1.55, "q = 0.082", ha="center", fontsize=8.5)
    ax_vok.text(2, 2.05, "FDR = 0.011", ha="center", fontsize=8.5)
    ax_vok.set_title("Vertical Mixed Significance Bars", fontsize=10.5, fontweight="bold")
    ax_vok.tick_params(labelsize=8.5)
    m_vok = savefig_verified(fig_vok, tmp_path / "vbar_borderline_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_vok)
    assert m_vok["stat_graphics_hits"] == []


def test_p12_5_unadjusted_ci_without_fdr_disclosure(tmp_path: Path) -> None:
    ys = [0, 1, 2, 3, 4]
    ests = [1.45, 0.72, 1.15, 0.20, -0.15]
    los = [0.90, 0.12, 0.55, -0.30, -0.65]
    his = [2.00, 1.32, 1.75, 0.70, 0.35]
    labels = ["Marker 1", "Marker 2", "Marker 3", "Marker 4", "Marker 5"]

    # Violation 1 (Path A: ClaimHandle-grounded CRITICAL): FDR=0.082 row has solid chromatic marker + no row FDR/NS text
    fig_a, ax_a = plt.subplots(figsize=(9.2, 4.8), dpi=120)
    cols_a = ["#C85A53", "#C85A53", "#C85A53", "#888888", "#888888"]
    ax_a.scatter(ests, ys, c=cols_a, s=55, zorder=3)
    for y_i, lo, hi, col in zip(ys, los, his, cols_a):
        ax_a.plot([lo, hi], [y_i, y_i], color=col, lw=1.8, zorder=2)
    ax_a.axvline(0.0, linestyle="--", color="#666666", lw=1.0)
    ax_a.set_xlim(-1.0, 3.2)
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels(labels)
    ax_a.text(2.2, 0, "p = 0.001", va="center", fontsize=8.5)
    ax_a.text(2.2, 1, "p = 0.024", va="center", fontsize=8.5)
    ax_a.text(2.2, 2, "p = 0.003", va="center", fontsize=8.5)
    ax_a.set_xlabel("Beta (95% CI)", fontsize=9.5)
    ax_a.set_title("Cohort Effect Estimates", fontsize=10.5, fontweight="bold")
    ax_a.tick_params(labelsize=8.5)
    bind_claim(ax_a, "CLM_R0", value=1.45, p_value=0.001, fdr=0.004, ci_low=0.90, ci_high=2.00, null_value=0.0, row_index=0)
    bind_claim(ax_a, "CLM_R1", value=0.72, p_value=0.024, fdr=0.082, ci_low=0.12, ci_high=1.32, null_value=0.0, row_index=1)
    m_a = extract_figure_canvas_manifest(fig_a, target_width_in=9.2)
    hits_a = [h for h in m_a["stat_graphics_hits"] if h["rule_code"] == "UNADJUSTED_CI_WITHOUT_FDR_DISCLOSURE"]
    assert hits_a and hits_a[0]["severity"] == "CRITICAL"
    with pytest.raises(ValueError, match="UNADJUSTED_CI_WITHOUT_FDR_DISCLOSURE"):
        savefig_verified(fig_a, tmp_path / "unadj_path_a.png", target_width_in=9.2, strict=True)
    plt.close(fig_a)

    # Violation 2 (Path B: Geometry + text HIGH, no bind_claim): 5-row forest plot highlights non-crossing CIs with unadjusted p
    fig_b, ax_b = plt.subplots(figsize=(9.2, 4.8), dpi=120)
    cols_b = ["#C85A53", "#C85A53", "#C85A53", "#888888", "#888888"]
    ax_b.scatter(ests, ys, c=cols_b, s=55, zorder=3)
    for y_i, lo, hi, col in zip(ys, los, his, cols_b):
        ax_b.plot([lo, hi], [y_i, y_i], color=col, lw=1.8, zorder=2)
    ax_b.axvline(0.0, linestyle="--", color="#666666", lw=1.0)
    ax_b.set_xlim(-1.0, 3.2)
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels(labels)
    ax_b.text(2.2, 0, "p = 0.001", va="center", fontsize=8.5)
    ax_b.text(2.2, 1, "p = 0.024", va="center", fontsize=8.5)
    ax_b.text(2.2, 2, "p = 0.003", va="center", fontsize=8.5)
    ax_b.set_xlabel("Beta (95% CI)", fontsize=9.5)
    ax_b.set_title("Multi-Marker Forest Plot", fontsize=10.5, fontweight="bold")
    ax_b.tick_params(labelsize=8.5)
    m_b = extract_figure_canvas_manifest(fig_b, target_width_in=9.2)
    hits_b = [h for h in m_b["stat_graphics_hits"] if h["rule_code"] == "UNADJUSTED_CI_WITHOUT_FDR_DISCLOSURE"]
    assert hits_b and hits_b[0]["severity"] == "HIGH"
    with pytest.raises(ValueError, match="UNADJUSTED_CI_WITHOUT_FDR_DISCLOSURE"):
        savefig_verified(fig_b, tmp_path / "unadj_path_b.png", target_width_in=9.2, strict=True)
    plt.close(fig_b)

    # Clean control 1: Discloses FDR / NS on rows AND uses neutral grey for FDR >= 0.05 row -> passes cleanly
    fig_c1, ax_c1 = plt.subplots(figsize=(9.2, 4.8), dpi=120)
    cols_c1 = ["#C85A53", "#888888", "#C85A53", "#888888", "#888888"]
    ax_c1.scatter(ests, ys, c=cols_c1, s=55, zorder=3)
    for y_i, lo, hi, col in zip(ys, los, his, cols_c1):
        ax_c1.plot([lo, hi], [y_i, y_i], color=col, lw=1.8, zorder=2)
    ax_c1.axvline(0.0, linestyle="--", color="#666666", lw=1.0)
    ax_c1.set_xlim(-1.0, 3.4)
    ax_c1.set_yticks(ys)
    ax_c1.set_yticklabels(labels)
    ax_c1.text(2.15, 0, "FDR = 0.004", va="center", fontsize=8.5)
    ax_c1.text(2.15, 1, "FDR = 0.082 (NS)", va="center", fontsize=8.5)
    ax_c1.text(2.15, 2, "FDR = 0.011", va="center", fontsize=8.5)
    ax_c1.set_xlabel("Beta (95% CI)", fontsize=9.5)
    ax_c1.set_title("FDR-Disclosed Forest Plot", fontsize=10.5, fontweight="bold")
    ax_c1.tick_params(labelsize=8.5)
    bind_claim(ax_c1, "CLM_C1_0", value=1.45, p_value=0.001, fdr=0.004, ci_low=0.90, ci_high=2.00, null_value=0.0, row_index=0)
    bind_claim(ax_c1, "CLM_C1_1", value=0.72, p_value=0.024, fdr=0.082, ci_low=0.12, ci_high=1.32, null_value=0.0, row_index=1)
    m_c1 = savefig_verified(fig_c1, tmp_path / "unadj_clean_fdr.png", target_width_in=9.2, strict=True)
    plt.close(fig_c1)
    assert m_c1["stat_graphics_hits"] == []

    # Clean control 2: Hollow white-filled marker for FDR >= 0.05 non-crossing row, solid chromatic strictly for FDR < 0.05
    fig_c2, ax_c2 = plt.subplots(figsize=(9.2, 4.8), dpi=120)
    ax_c2.scatter([ests[0], ests[2]], [0, 2], facecolors="#C85A53", edgecolors="#C85A53", s=55, zorder=3, label="Significant")
    ax_c2.scatter([ests[1]], [1], facecolors="#FFFFFF", edgecolors="#C85A53", linewidths=1.6, s=55, zorder=3, label="Nominal only")
    ax_c2.scatter([ests[3], ests[4]], [3, 4], facecolors="#888888", edgecolors="#888888", s=55, zorder=3, label="Null")
    for y_i, lo, hi, col in zip(ys, los, his, ["#C85A53", "#888888", "#C85A53", "#888888", "#888888"]):
        ax_c2.plot([lo, hi], [y_i, y_i], color=col, lw=1.8, zorder=2)
    ax_c2.axvline(0.0, linestyle="--", color="#666666", lw=1.0)
    ax_c2.set_xlim(-1.0, 3.4)
    ax_c2.set_yticks(ys)
    ax_c2.set_yticklabels(labels)
    ax_c2.text(2.15, 0, "p = 0.001", va="center", fontsize=8.5)
    ax_c2.text(2.15, 1, "p = 0.024", va="center", fontsize=8.5)
    ax_c2.text(2.15, 2, "p = 0.003", va="center", fontsize=8.5)
    ax_c2.legend(loc="lower right", fontsize=8.5)
    ax_c2.set_xlabel("Beta (95% CI)", fontsize=9.5)
    ax_c2.set_title("Hollow vs Solid Marker Distinction", fontsize=10.5, fontweight="bold")
    ax_c2.tick_params(labelsize=8.5)
    bind_claim(ax_c2, "CLM_C2_0", value=1.45, p_value=0.001, fdr=0.004, ci_low=0.90, ci_high=2.00, null_value=0.0, row_index=0)
    bind_claim(ax_c2, "CLM_C2_1", value=0.72, p_value=0.024, fdr=0.082, ci_low=0.12, ci_high=1.32, null_value=0.0, row_index=1)
    m_c2 = savefig_verified(fig_c2, tmp_path / "unadj_clean_hollow.png", target_width_in=9.2, strict=True)
    plt.close(fig_c2)
    assert m_c2["stat_graphics_hits"] == []
