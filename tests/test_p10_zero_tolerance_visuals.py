"""Tests for Danqing Phase P10 (`SUITE_INTEROP_CONTRACT_v3` Protocol VII, v2.0.0) zero-tolerance gates."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import danqing
from danqing.cli import _build_parser
from danqing.mpl import bind_claim, extract_figure_canvas_manifest, savefig_verified
from danqing.visual_hygiene import (
    audit_plotting_script,
    audit_r_plotting_script,
    audit_visual_bundle,
)


def test_p10_version_manifest_header_and_exact_10_cli_subcommands(tmp_path: Path) -> None:
    major, minor = (int(x) for x in danqing.__version__.split(".")[:2])
    assert (major, minor) >= (2, 0)

    parser = _build_parser()
    subparsers_action = next(
        a for a in parser._actions if getattr(a, "choices", None) is not None and isinstance(a.choices, dict)
    )
    assert len(subparsers_action.choices) == 20

    fig, ax = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax.bar(["Arm A", "Arm B", "Arm C", "Arm D"], [1.2, 1.8, 2.1, 2.5])
    ax.set_title("Synthetic Cohort Summary", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Expression Score", fontsize=9.0)
    ax.tick_params(labelsize=8.5)
    handle = bind_claim(
        ax,
        "CLM_P10_01",
        metric="log2FC",
        value=1.2,
        p_value=0.004,
        label="Arm D vs Arm A",
        direction="positive",
        scale="log2fc",
        expected_zone="positive",
        min_cells=64,
        lopo_max_p=0.018,
    )
    assert handle["direction"] == "positive"
    assert handle["scale"] == "log2fc"
    assert handle["expected_zone"] == "positive"
    assert handle["min_cells"] == 64
    assert handle["lopo_max_p"] == pytest.approx(0.018)

    out_png = tmp_path / "p10_clean.png"
    manifest = savefig_verified(fig, out_png, target_width_in=9.2, strict=True)
    plt.close(fig)

    assert manifest["schema_version"] == "danqing.canvas_manifest.v2.0"
    assert manifest["interlock_level"] == "p10_zero_tolerance"
    for key in (
        "label_omission_hits",
        "raster_bypass_hits",
        "stat_graphics_hits",
        "quiver_hits",
        "panel_order_hits",
        "semantic_polarity_hits",
    ):
        assert manifest[key] == []

    saved = json.loads(Path(f"{out_png}.canvas.json").read_text(encoding="utf-8"))
    assert saved["schema_version"] == "danqing.canvas_manifest.v2.0"
    assert saved["interlock_level"] == "p10_zero_tolerance"


def test_p10_gate1_strided_category_label_omission_live(tmp_path: Path) -> None:
    # Violation A: alternating empty tick labels
    fig_alt, ax_alt = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    xs = np.arange(6)
    ax_alt.bar(xs, [10, 14, 12, 18, 15, 20])
    ax_alt.set_xticks(xs)
    ax_alt.set_xticklabels(["Type 1", "", "Type 3", "", "Type 5", ""])
    ax_alt.set_title("Strided Category Labels", fontsize=10.5, fontweight="bold")
    ax_alt.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="STRIDED_CATEGORY_LABEL_OMISSION"):
        savefig_verified(fig_alt, tmp_path / "strided_alt.png", target_width_in=9.2, strict=True)
    m_alt = extract_figure_canvas_manifest(fig_alt, target_width_in=9.2)
    plt.close(fig_alt)
    assert len(m_alt["label_omission_hits"]) == 1
    assert m_alt["label_omission_hits"][0]["rule_code"] == "STRIDED_CATEGORY_LABEL_OMISSION"

    # Violation B: strided tick positions on 6 categorical bars
    fig_pos, ax_pos = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_pos.bar(np.arange(6), [5, 7, 9, 11, 13, 15])
    ax_pos.set_xticks([0, 2, 4])
    ax_pos.set_xticklabels(["Cat A", "Cat C", "Cat E"])
    ax_pos.set_title("Thinned Bar Ticks", fontsize=10.5, fontweight="bold")
    ax_pos.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="STRIDED_CATEGORY_LABEL_OMISSION"):
        savefig_verified(fig_pos, tmp_path / "strided_pos.png", target_width_in=9.2, strict=True)
    plt.close(fig_pos)

    # Clean: continuous numeric scatter + histogram MUST NOT false-trigger
    fig_num, (ax_s, ax_h) = plt.subplots(1, 2, figsize=(9.2, 4.2), dpi=120)
    rng = np.random.default_rng(7)
    ax_s.scatter(rng.normal(size=40), rng.normal(size=40))
    ax_s.set_title("Continuous Scatter", fontsize=10.0, fontweight="bold")
    ax_s.tick_params(labelsize=8.5)
    ax_h.hist(rng.normal(size=200), bins=12)
    ax_h.set_title("Continuous Histogram", fontsize=10.0, fontweight="bold")
    ax_h.tick_params(labelsize=8.5)
    m_num = savefig_verified(fig_num, tmp_path / "clean_num.png", target_width_in=9.2, strict=True)
    plt.close(fig_num)
    assert m_num["label_omission_hits"] == []


def test_p10_gate2_raster_plot_bypass_and_microscopy_exemptions(tmp_path: Path) -> None:
    rgb_plot = np.full((64, 64, 3), 255, dtype=np.uint8)
    rgb_plot[10:50, 10:50] = [60, 110, 180]

    # Violation: non-microscopy RGB image pasted via imshow
    fig_bad, ax_bad = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_bad.imshow(rgb_plot)
    ax_bad.set_title("UMAP Embedding Summary", fontsize=10.5, fontweight="bold")
    ax_bad.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="RASTER_PLOT_BYPASS"):
        savefig_verified(fig_bad, tmp_path / "raster_bad.png", target_width_in=9.2, strict=True)
    m_bad = extract_figure_canvas_manifest(fig_bad, target_width_in=9.2)
    plt.close(fig_bad)
    assert len(m_bad["raster_bypass_hits"]) == 1
    assert m_bad["raster_bypass_hits"][0]["rule_code"] == "RASTER_PLOT_BYPASS"

    # Exemption 1: explicit _danqing_microscopy_ok tag
    fig_tag, ax_tag = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    im = ax_tag.imshow(rgb_plot)
    im._danqing_microscopy_ok = True  # type: ignore[attr-defined]
    ax_tag.set_title("Panel Overview", fontsize=10.5, fontweight="bold")
    ax_tag.tick_params(labelsize=8.5)
    m_tag = savefig_verified(fig_tag, tmp_path / "raster_ok_tag.png", target_width_in=9.2, strict=True)
    plt.close(fig_tag)
    assert m_tag["raster_bypass_hits"] == []

    # Exemption 2: H&E / histology title keyword
    fig_he, ax_he = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_he.imshow(rgb_plot)
    ax_he.set_title("H&E Tissue Section ROI", fontsize=10.5, fontweight="bold")
    ax_he.tick_params(labelsize=8.5)
    m_he = savefig_verified(fig_he, tmp_path / "raster_ok_he.png", target_width_in=9.2, strict=True)
    plt.close(fig_he)
    assert m_he["raster_bypass_hits"] == []

    # Exemption 3: 2D scalar matrix heatmap (with colorbar for P11 compliance)
    fig_hm, ax_hm = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    im_hm = ax_hm.imshow(np.arange(25, dtype=float).reshape(5, 5), cmap="viridis")
    cb_hm = fig_hm.colorbar(im_hm, ax=ax_hm)
    cb_hm.ax.tick_params(labelsize=8.5)
    ax_hm.set_title("Feature Matrix", fontsize=10.5, fontweight="bold")
    ax_hm.tick_params(labelsize=8.5)
    m_hm = savefig_verified(fig_hm, tmp_path / "raster_ok_2d.png", target_width_in=9.2, strict=True)
    plt.close(fig_hm)
    assert m_hm["raster_bypass_hits"] == []


def test_p10_gate3_stat_graphics_hits_live(tmp_path: Path) -> None:
    # 3a. Negative survival probability y-axis -> blocked
    fig_surv_bad, ax_sb = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_sb.step([0, 6, 12, 24], [1.0, 0.82, 0.61, 0.40], where="post")
    ax_sb.set_ylabel("Survival Probability", fontsize=9.5)
    ax_sb.set_ylim(-0.14, 1.05)
    ax_sb.set_title("Kaplan-Meier Curve", fontsize=10.5, fontweight="bold")
    ax_sb.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="NEGATIVE_PROBABILITY_SURVIVAL_AXIS"):
        savefig_verified(fig_surv_bad, tmp_path / "surv_neg.png", target_width_in=9.2, strict=True)
    plt.close(fig_surv_bad)

    # 3a clean: default matplotlib auto-margin (-0.05) on [0, 1] survival curve MUST NOT false-trigger
    fig_surv_ok, ax_so = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_so.step([0, 6, 12, 24], [1.0, 0.70, 0.35, 0.0], where="post")
    ax_so.set_ylabel("Survival Probability", fontsize=9.5)
    ax_so.set_title("Kaplan-Meier Auto-Margin", fontsize=10.5, fontweight="bold")
    ax_so.tick_params(labelsize=8.5)
    m_so = savefig_verified(fig_surv_ok, tmp_path / "surv_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_surv_ok)
    assert m_so["stat_graphics_hits"] == []

    # 3b. Overlapping stacked percentage sum > 100% -> blocked
    fig_stk, ax_stk = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_stk.bar(["Cohort A", "Cohort B"], [62.0, 55.0], label="Parent")
    ax_stk.bar(["Cohort A", "Cohort B"], [48.3, 40.0], bottom=[62.0, 55.0], label="Child")
    ax_stk.set_ylabel("Proportion (%)", fontsize=9.5)
    ax_stk.set_title("Stacked Composition", fontsize=10.5, fontweight="bold")
    ax_stk.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="OVERLAPPING_PERCENTAGE_SUM_GT_100"):
        savefig_verified(fig_stk, tmp_path / "pct_stack.png", target_width_in=9.2, strict=True)
    plt.close(fig_stk)

    # 3b. Single-cohort composition breakdown summing > 100% -> blocked
    fig_comp, ax_comp = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_comp.bar(["Sub A", "Sub B", "Sub C"], [48.0, 39.3, 23.0])
    ax_comp.set_ylabel("Share (% of total)", fontsize=9.5)
    ax_comp.set_title("Cohort Composition Breakdown", fontsize=10.5, fontweight="bold")
    ax_comp.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="OVERLAPPING_PERCENTAGE_SUM_GT_100"):
        savefig_verified(fig_comp, tmp_path / "pct_comp.png", target_width_in=9.2, strict=True)
    plt.close(fig_comp)

    # 3b clean: independent rates across 4 cohorts (each ~80%) MUST NOT false-trigger
    fig_ind, ax_ind = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_ind.bar(["Model 1", "Model 2", "Model 3", "Model 4"], [82.0, 86.0, 79.0, 91.0])
    ax_ind.set_ylabel("Accuracy (%)", fontsize=9.5)
    ax_ind.set_ylim(0, 100)
    ax_ind.set_title("Benchmark Accuracy", fontsize=10.5, fontweight="bold")
    ax_ind.tick_params(labelsize=8.5)
    m_ind = savefig_verified(fig_ind, tmp_path / "pct_ind_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_ind)
    assert m_ind["stat_graphics_hits"] == []

    # 3c. Zero-rounded p-value text -> blocked; "< 0.001" / scientific notation -> clean
    fig_zp, ax_zp = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_zp.plot([0, 1, 2], [1, 2, 3])
    ax_zp.text(0.5, 2.5, "p = 0.00", fontsize=9.0)
    ax_zp.set_title("Zero Rounded P", fontsize=10.5, fontweight="bold")
    ax_zp.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="ZERO_ROUNDED_PVALUE_TEXT"):
        savefig_verified(fig_zp, tmp_path / "zero_p.png", target_width_in=9.2, strict=True)
    plt.close(fig_zp)

    fig_p_ok, ax_p_ok = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_p_ok.plot([0, 1, 2], [1, 2, 3])
    ax_p_ok.text(0.2, 2.5, "p < 0.001; FDR = 1.00e-05", fontsize=9.0)
    ax_p_ok.set_title("Proper P Formatting", fontsize=10.5, fontweight="bold")
    ax_p_ok.tick_params(labelsize=8.5)
    m_pok = savefig_verified(fig_p_ok, tmp_path / "clean_p.png", target_width_in=9.2, strict=True)
    plt.close(fig_p_ok)
    assert m_pok["stat_graphics_hits"] == []


def test_p10_gate4_unphysical_quiver_harpoon_arrows(tmp_path: Path) -> None:
    gx, gy = np.meshgrid(np.linspace(0, 10, 5), np.linspace(0, 10, 5))

    # Violation A: giant harpoon vectors
    fig_bad, ax_bad = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_bad.quiver(gx, gy, np.full_like(gx, 9.0), np.full_like(gy, 9.0), angles="xy", scale_units="xy", scale=1)
    ax_bad.set_xlim(0, 10)
    ax_bad.set_ylim(0, 10)
    ax_bad.set_title("Velocity Harpoon Field", fontsize=10.5, fontweight="bold")
    ax_bad.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="UNPHYSICAL_QUIVER_HARPOON_ARROWS"):
        savefig_verified(fig_bad, tmp_path / "quiver_bad.png", target_width_in=9.2, strict=True)
    plt.close(fig_bad)

    # Violation B: non-finite vector component
    fig_nan, ax_nan = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    u_nan = np.ones_like(gx) * 0.4
    u_nan[0, 0] = np.nan
    ax_nan.quiver(gx, gy, u_nan, np.ones_like(gy) * 0.4)
    ax_nan.set_title("Non-Finite Velocity", fontsize=10.5, fontweight="bold")
    ax_nan.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="UNPHYSICAL_QUIVER_HARPOON_ARROWS"):
        savefig_verified(fig_nan, tmp_path / "quiver_nan.png", target_width_in=9.2, strict=True)
    plt.close(fig_nan)

    # Clean: normal scaled velocity field
    fig_ok, ax_ok = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_ok.quiver(gx, gy, np.ones_like(gx) * 0.5, np.ones_like(gy) * 0.4)
    ax_ok.set_title("Clean Velocity Field", fontsize=10.5, fontweight="bold")
    ax_ok.tick_params(labelsize=8.5)
    m_ok = savefig_verified(fig_ok, tmp_path / "quiver_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_ok)
    assert m_ok["quiver_hits"] == []


def test_p10_gate5_panel_order_and_missing_tag(tmp_path: Path) -> None:
    # Violation A: scrambled order (F above E)
    fig_scr, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(9.2, 6.0), dpi=120, constrained_layout=True)
    ax_top.plot([0, 1], [1, 2])
    ax_top.set_title("F", loc="left", fontsize=11, fontweight="bold")
    ax_top.tick_params(labelsize=8.5)
    ax_bot.plot([0, 1], [2, 3])
    ax_bot.set_title("E", loc="left", fontsize=11, fontweight="bold")
    ax_bot.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="PANEL_ORDER_OR_MISSING_TAG"):
        savefig_verified(fig_scr, tmp_path / "panel_scrambled.png", target_width_in=9.2, strict=True)
    plt.close(fig_scr)

    # Violation B: missing tag on second panel
    fig_miss, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.5), dpi=120, constrained_layout=True)
    ax1.plot([0, 1], [1, 2])
    ax1.set_title("A", loc="left", fontsize=11, fontweight="bold")
    ax1.tick_params(labelsize=8.5)
    ax2.plot([0, 1], [2, 3])
    ax2.set_title("Unlabeled Panel", fontsize=10, fontweight="bold")
    ax2.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="PANEL_ORDER_OR_MISSING_TAG"):
        savefig_verified(fig_miss, tmp_path / "panel_missing.png", target_width_in=9.2, strict=True)
    plt.close(fig_miss)

    # Clean A: properly ordered A, B, C, D 2x2 grid
    fig_ok, axs = plt.subplots(2, 2, figsize=(9.2, 6.0), dpi=120, constrained_layout=True)
    for ax_p, tag in zip(axs.ravel(), ["A", "B", "C", "D"]):
        ax_p.plot([0, 1], [1, 2])
        ax_p.set_title(tag, loc="left", fontsize=11, fontweight="bold")
        ax_p.tick_params(labelsize=8.5)
    m_ok = savefig_verified(fig_ok, tmp_path / "panel_abcd.png", target_width_in=9.2, strict=True)
    plt.close(fig_ok)
    assert m_ok["panel_order_hits"] == []

    # Clean B: untagged 2-panel exploratory figure MUST NOT false-trigger
    fig_untag, (u1, u2) = plt.subplots(1, 2, figsize=(9.2, 4.5), dpi=120, constrained_layout=True)
    u1.plot([0, 1], [1, 2])
    u1.set_title("Left View", fontsize=10, fontweight="bold")
    u1.tick_params(labelsize=8.5)
    u2.plot([0, 1], [2, 3])
    u2.set_title("Right View", fontsize=10, fontweight="bold")
    u2.tick_params(labelsize=8.5)
    m_untag = savefig_verified(fig_untag, tmp_path / "panel_untagged.png", target_width_in=9.2, strict=True)
    plt.close(fig_untag)
    assert m_untag["panel_order_hits"] == []


def test_p10_gate6_semantic_polarity_lopo_and_fc_conflation(tmp_path: Path) -> None:
    # 6a. LOPO failed in stable zone -> blocked
    fig_lopo, ax_l = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_l.bar(["Arm A", "Arm B"], [0.4, 0.8])
    ax_l.text(0.5, 0.72, "LOPO stable (p < 0.05)", fontsize=9.0, ha="center")
    ax_l.set_title("Leave-One-Patient-Out Stability", fontsize=10.5, fontweight="bold")
    ax_l.tick_params(labelsize=8.5)
    bind_claim(ax_l, "CLM_LOPO", metric="rho", value=0.62, p_value=0.02, lopo_max_p=0.14)
    with pytest.raises(ValueError, match="LOPO_FAILED_IN_STABLE_ZONE"):
        savefig_verified(fig_lopo, tmp_path / "lopo_bad.png", target_width_in=9.2, strict=True)
    plt.close(fig_lopo)

    # 6b. log2FC vs linear FC conflation -> blocked (both claim-bound and text-only)
    fig_fc, ax_fc = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_fc.bar(["Group A", "Group B"], [1.0, 4.09])
    ax_fc.set_ylim(0.0, 5.2)
    ax_fc.text(0.5, 4.55, "log2FC = +4.13", fontsize=9.0, ha="center")
    ax_fc.set_title("Enrichment Fold Change", fontsize=10.5, fontweight="bold")
    ax_fc.tick_params(labelsize=8.5)
    bind_claim(ax_fc, "CLM_FC", metric="linear_fc", value=4.09, scale="linear_fc")
    with pytest.raises(ValueError, match="LOG2FC_LINEAR_FC_CONFLATION"):
        savefig_verified(fig_fc, tmp_path / "fc_bad.png", target_width_in=9.2, strict=True)
    # v5.3.0: TIER1_HARD_BLOCK_PROVEN HIGH entries (like LOG2FC_LINEAR_FC_CONFLATION)
    # cannot be silenced even when allow_p10_warnings=True.
    with pytest.raises(ValueError, match="LOG2FC_LINEAR_FC_CONFLATION"):
        savefig_verified(
            fig_fc,
            tmp_path / "fc_override.png",
            target_width_in=9.2,
            strict=True,
            allow_p10_warnings=True,
        )
    m_over = savefig_verified(
        fig_fc,
        tmp_path / "fc_override_non_strict.png",
        target_width_in=9.2,
        strict=False,
        allow_p10_warnings=True,
    )
    plt.close(fig_fc)
    assert any(h["rule_code"] == "LOG2FC_LINEAR_FC_CONFLATION" for h in m_over["semantic_polarity_hits"])

    # 6b clean: consistent linear 4.09x and log2FC = +2.03
    fig_fc_ok, ax_fco = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_fco.bar(["Group A", "Group B"], [1.0, 2.03])
    ax_fco.set_ylim(0.0, 2.8)
    ax_fco.text(0.5, 2.35, "4.09x (log2FC = +2.03)", fontsize=9.0, ha="center")
    ax_fco.set_title("Consistent Fold Change", fontsize=10.5, fontweight="bold")
    ax_fco.tick_params(labelsize=8.5)
    bind_claim(ax_fco, "CLM_FC_OK", metric="linear_fc", value=4.09, scale="linear_fc")
    m_fco = savefig_verified(fig_fc_ok, tmp_path / "fc_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_fc_ok)
    assert m_fco["semantic_polarity_hits"] == []

    # 6c. Claim polarity inversion -> blocked
    fig_pol, ax_pol = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_pol.barh(["Feature 1"], [-1.85])
    ax_pol.set_xlim(-2.5, 2.5)
    ax_pol.set_title("Effect Polarity Check", fontsize=10.5, fontweight="bold")
    ax_pol.tick_params(labelsize=8.5)
    bind_claim(
        ax_pol,
        "CLM_POL",
        metric="log2FC",
        value=1.85,
        direction="positive",
        expected_zone="positive",
    )
    with pytest.raises(ValueError, match="CLAIM_POLARITY_INVERSION"):
        savefig_verified(fig_pol, tmp_path / "pol_bad.png", target_width_in=9.2, strict=True)
    plt.close(fig_pol)


def test_p10_python_ast_rules_violation_and_clean(tmp_path: Path) -> None:
    bad_py = tmp_path / "bad_p10.py"
    bad_py.write_text(
        "\n".join(
            [
                "import matplotlib.image as mpimg",
                "import matplotlib.pyplot as plt",
                "fig, ax = plt.subplots(figsize=(9.2, 4.5))",
                "jitter = (hash('sample_a') % 100) / 1000.0",
                "img = mpimg.imread('pre_rendered_umap.png')",
                "ax.imshow(img)",
                "cats = ['A', 'B', 'C', 'D', 'E', 'F']",
                "ax.set_xticks(range(0, len(cats), 2))",
                "ax.set_xticklabels(cats[::2])",
                "ax.set_ylabel('Survival Probability', fontsize=9.5)",
                "ax.set_ylim(-0.14, 1.05)",
                "p = 0.0002",
                "ax.text(0.5, 0.5, f'p = {p:.2f}', fontsize=8.5)",
                "ax.set_title('Cohort Run job_999999 S04_panel Guard R1-3', fontsize=10.5, fontweight='bold')",
            ]
        ),
        encoding="utf-8",
    )
    rep_bad = audit_plotting_script(bad_py, target_width_in=9.2)
    assert rep_bad["passed"] is False
    codes = {f["rule_code"] for f in rep_bad["findings"]}
    assert {
        "STRIDED_CATEGORY_LABEL_OMISSION",
        "RASTER_PLOT_BYPASS",
        "ZERO_ROUNDED_PVALUE_TEXT",
        "NEGATIVE_PROBABILITY_SURVIVAL_AXIS",
        "INTERNAL_JOBID_OR_SCRIPT_LEAK",
        "NON_DETERMINISTIC_PYTHON_HASH",
    }.issubset(codes)

    clean_py = tmp_path / "clean_p10.py"
    clean_py.write_text(
        "\n".join(
            [
                "import hashlib",
                "import matplotlib.image as mpimg",
                "import matplotlib.pyplot as plt",
                "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.5))",
                "seed = int(hashlib.sha256(b'sample_a').hexdigest()[:8], 16)",
                "he_img = mpimg.imread('tissue_he_roi.png')  # MICROSCOPY_IMAGE_VERIFIED:",
                "ax1.imshow(he_img)  # MICROSCOPY_IMAGE_VERIFIED:",
                "cats = ['Arm A', 'Arm B', 'Arm C', 'Arm D']",
                "ax2.set_xticks(range(len(cats)))",
                "ax2.set_xticklabels(cats)",
                "ax2.set_ylabel('Survival Probability', fontsize=9.5, fontweight='bold')",
                "ax2.set_ylim(0.0, 1.05)",
                "p = 0.0002",
                "lbl = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'",
                "ax2.text(0.5, 0.8, lbl, fontsize=8.5, fontweight='normal')",
                "ax2.tick_params(labelsize=8.5)",
                "ax2.set_title('Overall Survival by Treatment Arm', fontsize=10.5, fontweight='bold')",
            ]
        ),
        encoding="utf-8",
    )
    rep_clean = audit_plotting_script(clean_py, target_width_in=9.2)
    assert rep_clean["passed"] is True, rep_clean


def test_p10_r_ast_rules_violation_and_clean(tmp_path: Path) -> None:
    bad_r = tmp_path / "bad_p10.R"
    bad_r.write_text(
        "\n".join(
            [
                "library(ggplot2)",
                "library(grid)",
                "library(png)",
                'img_plot <- png::readPNG("umap_panel.png")',
                "g <- grid::rasterGrob(img_plot)",
                "p <- ggplot(df, aes(x = cluster, y = surv_prob)) +",
                "  geom_line() +",
                "  scale_x_discrete(breaks = cats[seq(1, length(cats), by = 2)]) +",
                "  coord_cartesian(ylim = c(-0.14, 1.05)) +",
                '  annotate("text", x = 1, y = 0.5, label = sprintf("p = %.2f", pval), size = 3.2) +',
                '  labs(title = "Survival Curve job_888888 Clean-7", y = "Survival Probability") +',
                "  theme_bw(base_size = 9.0)",
            ]
        ),
        encoding="utf-8",
    )
    rep_bad = audit_r_plotting_script(bad_r, target_width_in=9.2)
    assert rep_bad["passed"] is False
    codes = {f["rule_code"] for f in rep_bad["findings"]}
    assert {
        "STRIDED_CATEGORY_LABEL_OMISSION",
        "RASTER_PLOT_BYPASS",
        "ZERO_ROUNDED_PVALUE_TEXT",
        "NEGATIVE_PROBABILITY_SURVIVAL_AXIS",
        "INTERNAL_JOBID_OR_SCRIPT_LEAK",
    }.issubset(codes)

    # Also verify audit_visual_bundle dispatches .R scripts cleanly
    bundle_rep = audit_visual_bundle(scripts=[bad_r], target_width_in=9.2)
    assert bundle_rep["passed"] is False
    assert bundle_rep["verdict"] == "VISUAL-REJECTED"

    clean_r = tmp_path / "clean_p10.R"
    clean_r.write_text(
        "\n".join(
            [
                "library(ggplot2)",
                "library(grid)",
                "library(png)",
                'he_img <- png::readPNG("histology_roi.png")  # MICROSCOPY_IMAGE_VERIFIED:',
                "g <- grid::rasterGrob(he_img)  # MICROSCOPY_IMAGE_VERIFIED:",
                'lbl <- ifelse(pval < 0.001, "p < 0.001", sprintf("p = %.3f", pval))',
                "p <- ggplot(df, aes(x = arm, y = surv_prob)) +",
                "  geom_line() +",
                "  scale_x_discrete(breaks = cats) +",
                "  coord_cartesian(ylim = c(0.0, 1.05)) +",
                '  annotate("text", x = 1, y = 0.5, label = lbl, size = 3.2) +',
                '  labs(title = "Overall Survival by Cohort", y = "Survival Probability") +',
                "  theme_bw(base_size = 9.0)",
            ]
        ),
        encoding="utf-8",
    )
    rep_clean = audit_r_plotting_script(clean_r, target_width_in=9.2)
    assert rep_clean["passed"] is True, rep_clean
