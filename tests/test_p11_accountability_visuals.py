"""Tests for Danqing Phase P11 (`v2.1.0`) visual accountability fixes (#6-#10)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pytest

import danqing
from danqing.cli import _build_parser
from danqing.mpl import extract_figure_canvas_manifest, savefig_verified
from danqing.visual_hygiene import audit_plotting_script, check_figure_collisions


def test_p11_version_and_exact_10_cli_subcommands() -> None:
    assert tuple(int(x) for x in danqing.__version__.split(".")[:3]) >= (2, 1, 0)
    parser = _build_parser()
    subparsers_action = next(
        a for a in parser._actions if getattr(a, "choices", None) is not None and isinstance(a.choices, dict)
    )
    assert len(subparsers_action.choices) == 20


def test_p11_fix6_median_font_floor_and_bold_ratio_live(tmp_path: Path) -> None:
    # 1. min_eff_pt >= 7.0 (7.2 pt) but median_eff_pt = 7.2 < 7.6 -> blocked
    fig_med, ax_med = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_med.plot([0, 1, 2], [1.0, 2.0, 3.0])
    ax_med.set_title("Borderline Font Median", fontsize=7.5, fontweight="bold")
    ax_med.set_xlabel("Timepoint", fontsize=7.2)
    ax_med.set_ylabel("Signal", fontsize=7.2)
    ax_med.tick_params(labelsize=7.2)
    with pytest.raises(ValueError, match="PROJECTED_MEDIAN_FONT_BELOW_FLOOR"):
        savefig_verified(fig_med, tmp_path / "med_low.png", target_width_in=9.2, strict=True)
    m_med = extract_figure_canvas_manifest(fig_med, target_width_in=9.2)
    plt.close(fig_med)
    assert m_med["schema_version"] == "danqing.canvas_manifest.v2.0"
    assert m_med["min_eff_pt_observed"] >= 7.0
    assert m_med["median_eff_pt_observed"] < 7.6
    assert all("is_bold" in e for e in m_med["text_entries"])

    # 2. Bold ratio > 75% across >= 5 text artists -> blocked
    fig_bold, ax_bold = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_bold.plot([0, 1, 2], [1.0, 2.0, 3.0])
    ax_bold.set_title("Overly Bold Figure", fontsize=10.5, fontweight="bold")
    ax_bold.set_xlabel("Axis X", fontsize=9.5, fontweight="bold")
    ax_bold.set_ylabel("Axis Y", fontsize=9.5, fontweight=700)
    ax_bold.tick_params(labelsize=8.5)
    for lbl in list(ax_bold.get_xticklabels()) + list(ax_bold.get_yticklabels()):
        lbl.set_fontweight("bold")
    with pytest.raises(ValueError, match="BOLD_RATIO_OVERLOAD"):
        savefig_verified(fig_bold, tmp_path / "bold_overload.png", target_width_in=9.2, strict=True)
    m_bold = extract_figure_canvas_manifest(fig_bold, target_width_in=9.2)
    plt.close(fig_bold)
    assert m_bold["bold_ratio_observed"] > 0.75

    # 3. Clean compliant figure: selective Nature bold hierarchy & median >= 7.6 pt
    fig_ok, ax_ok = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_ok.plot([0, 1, 2], [1.0, 2.0, 3.0])
    ax_ok.set_title("Compliant Typography", fontsize=10.5, fontweight="bold")
    ax_ok.set_xlabel("Timepoint", fontsize=9.5, fontweight="bold")
    ax_ok.set_ylabel("Signal", fontsize=9.5, fontweight="bold")
    ax_ok.tick_params(labelsize=8.5)
    out_ok = tmp_path / "typo_ok.png"
    m_ok = savefig_verified(fig_ok, out_ok, target_width_in=9.2, strict=True)
    plt.close(fig_ok)
    assert m_ok["strict_passed"] is True
    assert m_ok["median_eff_pt_observed"] >= 7.6
    assert m_ok["bold_ratio_observed"] <= 0.75
    saved = json.loads(Path(f"{out_ok}.canvas.json").read_text(encoding="utf-8"))
    assert saved["bold_ratio_observed"] == m_ok["bold_ratio_observed"]


def test_p11_fix7a_relaxed_fdr_010_highlight_live_and_ast(tmp_path: Path) -> None:
    # Live violation 1: chromatic bars under BH-FDR < 0.10 label
    fig_b1, ax_b1 = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_b1.bar(["Arm A", "Arm B", "Arm C"], [1.2, 2.4, 1.8], color="#C85A53")
    ax_b1.set_title("Enriched Features (BH-FDR < 0.10)", fontsize=10.5, fontweight="bold")
    ax_b1.set_ylabel("Score", fontsize=9.5)
    ax_b1.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="RELAXED_FDR_010_HIGHLIGHT"):
        savefig_verified(fig_b1, tmp_path / "fdr010_bar.png", target_width_in=9.2, strict=True)
    plt.close(fig_b1)

    # Live violation 2: chromatic scatter with borderline q = 0.072 annotation
    fig_b2, ax_b2 = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_b2.scatter([1.0, 2.0, 3.0], [1.2, 2.5, 3.1], color="#2E86AB", s=45)
    ax_b2.text(1.2, 2.9, "q = 0.072", fontsize=8.5)
    ax_b2.set_title("Cohort Comparison", fontsize=10.5, fontweight="bold")
    ax_b2.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="RELAXED_FDR_010_HIGHLIGHT"):
        savefig_verified(fig_b2, tmp_path / "fdr010_sc.png", target_width_in=9.2, strict=True)
    plt.close(fig_b2)

    # Live clean control: neutral grey bars with borderline q = 0.082
    fig_grey, ax_g = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_g.bar(["Arm A", "Arm B", "Arm C"], [1.2, 1.5, 1.4], color="#888888")
    ax_g.text(1.0, 1.62, "q = 0.082 (NS)", fontsize=8.5, ha="center")
    ax_g.set_ylim(0, 1.9)
    ax_g.set_title("Neutral Non-Significant Trend", fontsize=10.5, fontweight="bold")
    ax_g.tick_params(labelsize=8.5)
    m_grey = savefig_verified(fig_grey, tmp_path / "fdr010_grey_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_grey)
    assert m_grey["stat_graphics_hits"] == []

    # AST violation vs declared exploratory trend clean control
    bad_py = tmp_path / "bad_fdr010.py"
    bad_py.write_text(
        "\n".join(
            [
                "import matplotlib.pyplot as plt",
                "fig, ax = plt.subplots(figsize=(9.2, 4.5))",
                "ax.bar(['A', 'B'], [1.0, 2.0], color='#C85A53')",
                "ax.set_title('Pathway Enrichment (q < 0.10)', fontsize=10.5, fontweight='bold')",
            ]
        ),
        encoding="utf-8",
    )
    rep_bad = audit_plotting_script(bad_py, target_width_in=9.2)
    assert "RELAXED_FDR_010_HIGHLIGHT" in {f["rule_code"] for f in rep_bad["findings"]}

    ok_py = tmp_path / "ok_fdr010.py"
    ok_py.write_text(
        "\n".join(
            [
                "import matplotlib.pyplot as plt",
                "fig, ax = plt.subplots(figsize=(9.2, 4.5))",
                "ax.bar(['A', 'B'], [1.0, 2.0], color='#888888')",
                "ax.set_title('Exploratory Screen (q < 0.10)', fontsize=10.5, fontweight='bold')  # EXPLORATORY_TREND_THRESHOLD_DECLARED:",
            ]
        ),
        encoding="utf-8",
    )
    rep_ok = audit_plotting_script(ok_py, target_width_in=9.2)
    assert "RELAXED_FDR_010_HIGHLIGHT" not in {f["rule_code"] for f in rep_ok["findings"]}


def test_p11_fix7b_naked_boxplot_no_points_live_and_ast(tmp_path: Path) -> None:
    data = [[1.0, 2.0, 2.5, 3.0, 4.0], [2.0, 3.0, 3.8, 4.5, 5.5]]

    # Live violation 1: patch_artist=True naked boxplot (even with showfliers=True)
    fig_bp1, ax_bp1 = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_bp1.boxplot(data, patch_artist=True, showfliers=True)
    ax_bp1.set_title("Naked Boxplot Patch", fontsize=10.5, fontweight="bold")
    ax_bp1.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="NAKED_BOXPLOT_NO_POINTS"):
        savefig_verified(fig_bp1, tmp_path / "naked_bp_patch.png", target_width_in=9.2, strict=True)
    plt.close(fig_bp1)

    # Live violation 2: patch_artist=False naked boxplot
    fig_bp2, ax_bp2 = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_bp2.boxplot(data, patch_artist=False, showfliers=True)
    ax_bp2.set_title("Naked Boxplot Lines", fontsize=10.5, fontweight="bold")
    ax_bp2.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="NAKED_BOXPLOT_NO_POINTS"):
        savefig_verified(fig_bp2, tmp_path / "naked_bp_lines.png", target_width_in=9.2, strict=True)
    plt.close(fig_bp2)

    # Live clean control: boxplot WITH overlaid individual scatter points
    fig_ok, ax_ok = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_ok.boxplot(data, patch_artist=True, showfliers=False, medianprops={"color": "#0F172A", "linewidth": 1.5})
    ax_ok.scatter([1] * len(data[0]) + [2] * len(data[1]), data[0] + data[1], color="#4E79A7", s=24, zorder=3)
    ax_ok.set_xticklabels(["Arm A", "Arm B"])
    ax_ok.set_title("Boxplot With Individual Observations", fontsize=10.5, fontweight="bold")
    ax_ok.tick_params(labelsize=8.5)
    m_ok = savefig_verified(fig_ok, tmp_path / "clean_bp.png", target_width_in=9.2, strict=True)
    plt.close(fig_ok)
    assert m_ok["stat_graphics_hits"] == []

    # AST violation (showfliers=True without scatter overlay)
    bad_bp_py = tmp_path / "bad_bp.py"
    bad_bp_py.write_text(
        "\n".join(
            [
                "import matplotlib.pyplot as plt",
                "fig, ax = plt.subplots(figsize=(9.2, 4.5))",
                "ax.boxplot(groups, showfliers=True)",
                "ax.set_title('Cohort Boxplot', fontsize=10.5, fontweight='bold')",
            ]
        ),
        encoding="utf-8",
    )
    rep_bp = audit_plotting_script(bad_bp_py, target_width_in=9.2)
    assert "NAKED_BOXPLOT_NO_POINTS" in {f["rule_code"] for f in rep_bp["findings"]}


def test_p11_fix7c_effect_ratio_without_ci_and_fix7d_hero_bar(tmp_path: Path) -> None:
    # 7c Live violation 1: Hazard Ratio scatter without CI
    fig_hr, ax_hr = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_hr.scatter([0.65, 1.42, 1.88], [0, 1, 2], color="#4E79A7", s=50)
    ax_hr.set_xlabel("Hazard Ratio", fontsize=9.5)
    ax_hr.set_yticks([0, 1, 2])
    ax_hr.set_yticklabels(["Model A", "Model B", "Model C"])
    ax_hr.set_title("Survival Model Estimates", fontsize=10.5, fontweight="bold")
    ax_hr.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="EFFECT_RATIO_WITHOUT_CI"):
        savefig_verified(fig_hr, tmp_path / "hr_no_ci.png", target_width_in=9.2, strict=True)
    plt.close(fig_hr)

    # 7c Live clean control: Hazard Ratio with 2-point horizontal CI whiskers
    fig_hr_ok, ax_hro = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    hrs = [0.65, 1.42, 1.88]
    los = [0.45, 1.05, 1.32]
    his = [0.92, 1.91, 2.55]
    ax_hro.scatter(hrs, [0, 1, 2], color="#4E79A7", s=50)
    for y_i, lo, hi in zip([0, 1, 2], los, his):
        ax_hro.plot([lo, hi], [y_i, y_i], color="#4E79A7", lw=1.6)
    ax_hro.set_xlabel("Hazard Ratio (95% CI)", fontsize=9.5)
    ax_hro.set_yticks([0, 1, 2])
    ax_hro.set_yticklabels(["Model A", "Model B", "Model C"])
    ax_hro.set_title("Survival Model Estimates", fontsize=10.5, fontweight="bold")
    ax_hro.tick_params(labelsize=8.5)
    m_hro = savefig_verified(fig_hr_ok, tmp_path / "hr_with_ci.png", target_width_in=9.2, strict=True)
    plt.close(fig_hr_ok)
    assert m_hro["stat_graphics_hits"] == []

    # 7c Clean control: English conjunction "or" in title MUST NOT false-trigger
    fig_conj, ax_conj = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_conj.scatter([1.0, 2.0, 3.0], [2.0, 4.0, 5.0], color="#4E79A7", s=40)
    ax_conj.set_title("Primary or Secondary Compartment Score", fontsize=10.5, fontweight="bold")
    ax_conj.set_xlabel("Compartment Index", fontsize=9.5)
    ax_conj.tick_params(labelsize=8.5)
    m_conj = savefig_verified(fig_conj, tmp_path / "conj_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_conj)
    assert m_conj["stat_graphics_hits"] == []

    # 7c AST violation: HR scatter without CI
    bad_hr_py = tmp_path / "bad_hr.py"
    bad_hr_py.write_text(
        "\n".join(
            [
                "import matplotlib.pyplot as plt",
                "fig, ax = plt.subplots(figsize=(9.2, 4.5))",
                "ax.scatter(est, y_pos)",
                "ax.set_xlabel('Hazard Ratio', fontsize=9.5)",
                "ax.set_title('Cohort HR Summary', fontsize=10.5, fontweight='bold')",
            ]
        ),
        encoding="utf-8",
    )
    rep_hr = audit_plotting_script(bad_hr_py, target_width_in=9.2)
    assert "EFFECT_RATIO_WITHOUT_CI" in {f["rule_code"] for f in rep_hr["findings"]}

    # 7d Live violation: large hero bar panel (>25% area) with trivial [179, 0] bars
    fig_hero, ax_hero = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_hero.bar(["Detected", "Absent"], [179.0, 0.0], color="#4E79A7")
    ax_hero.set_ylabel("Count", fontsize=9.5)
    ax_hero.set_title("Zero-Variance Split", fontsize=10.5, fontweight="bold")
    ax_hero.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="TRIVIAL_ZERO_VARIANCE_HERO_BAR"):
        savefig_verified(fig_hero, tmp_path / "trivial_hero.png", target_width_in=9.2, strict=True)
    plt.close(fig_hero)


def test_p11_fix8_refline_bracket_patch_clip_and_high_dpi_collisions(tmp_path: Path) -> None:
    # 8a Violation: axvline strikes unmasked text -> REF_LINE_TEXT_COLLISION
    fig_rl, ax_rl = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_rl.scatter([0.2, 0.4, 1.6, 1.8], [1.0, 2.0, 3.0, 4.0], color="#4E79A7", s=36)
    ax_rl.axvline(1.0, linestyle="--", color="#555555")
    ax_rl.text(1.0, 2.5, "Unmasked Strike Label", ha="center", va="center", fontsize=9.0)
    ax_rl.set_title("Reference Line Strike", fontsize=10.5, fontweight="bold")
    ax_rl.tick_params(labelsize=8.5)
    col_rl = check_figure_collisions(fig_rl, min_pad_px=2.0)
    assert any(c["rule_code"] == "REF_LINE_TEXT_COLLISION" for c in col_rl["collisions"])
    with pytest.raises(ValueError, match="REF_LINE_TEXT_COLLISION"):
        savefig_verified(fig_rl, tmp_path / "refline_hit.png", target_width_in=9.2, strict=True)
    plt.close(fig_rl)

    # 8a Clean exemption: REF_LINE_TEXT_COLLISION ignores haloed text, while v5.4.0 N2 blocks halo erasing refline!
    fig_rl_ok, ax_rlo = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_rlo.scatter([0.2, 0.4, 1.6, 1.8], [1.0, 2.0, 3.0, 4.0], color="#4E79A7", s=36)
    ax_rlo.axvline(1.0, linestyle="--", color="#555555")
    ax_rlo.text(
        1.0,
        2.5,
        "Masked Label",
        ha="center",
        va="center",
        fontsize=9.0,
        bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=1.0),
    )
    ax_rlo.set_title("Reference Line Masked", fontsize=10.5, fontweight="bold")
    ax_rlo.tick_params(labelsize=8.5)
    col_rl_ok = check_figure_collisions(fig_rl_ok, min_pad_px=2.0)
    assert not any(c["rule_code"] == "REF_LINE_TEXT_COLLISION" for c in col_rl_ok["collisions"])
    with pytest.raises(ValueError, match="TEXT_OR_HALO_REFLINE_OR_WHISKER_OCCLUSION"):
        savefig_verified(fig_rl_ok, tmp_path / "refline_halo_blocked.png", target_width_in=9.2, strict=True)
    plt.close(fig_rl_ok)

    # Properly offset label beside axvline passes strictly
    fig_rl_clean, ax_rlc = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_rlc.scatter([0.2, 0.4, 1.6, 1.8], [1.0, 2.0, 3.0, 4.0], color="#4E79A7", s=36)
    ax_rlc.axvline(1.0, linestyle="--", color="#555555")
    ax_rlc.text(1.06, 2.5, "Offset Label", ha="left", va="center", fontsize=9.0)
    ax_rlc.set_title("Reference Line Offset", fontsize=10.5, fontweight="bold")
    ax_rlc.tick_params(labelsize=8.5)
    m_rlo = savefig_verified(fig_rl_clean, tmp_path / "refline_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_rl_clean)
    assert m_rlo["strict_passed"] is True

    # 8a Violation 2: horizontal significance bracket collides with p-value text -> TEXT_BRACKET_COLLISION
    fig_br, ax_br = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_br.bar(["Group 1", "Group 2"], [1.2, 2.0], color="#5FA292")
    ax_br.set_ylim(0.0, 3.0)
    ax_br.plot([0.0, 1.0], [2.4, 2.4], color="#000000", lw=1.2)
    ax_br.text(0.5, 2.4, "**p = 0.0010", ha="center", va="center", fontsize=9.0)
    ax_br.set_title("Bracket Collision", fontsize=10.5, fontweight="bold")
    ax_br.tick_params(labelsize=8.5)
    col_br = check_figure_collisions(fig_br, min_pad_px=2.0)
    assert any(c["rule_code"] == "TEXT_BRACKET_COLLISION" for c in col_br["collisions"])
    with pytest.raises(ValueError, match="TEXT_BRACKET_COLLISION"):
        savefig_verified(fig_br, tmp_path / "bracket_hit.png", target_width_in=9.2, strict=True)
    plt.close(fig_br)

    # 8b Violation: FancyBboxPatch with boxstyle="round,pad=0.02" at x=0.0 pushes x0=-0.02 outside axes -> PATCH_BORDER_CLIPPED
    fig_pc, ax_pc = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_pc.axis("off")
    clipped_card = FancyBboxPatch(
        (0.0, 0.54),
        0.35,
        0.22,
        boxstyle="round,pad=0.02",
        transform=ax_pc.transAxes,
        facecolor="#F4F6F8",
        edgecolor="#334155",
    )
    ax_pc.add_patch(clipped_card)
    ax_pc.text(0.175, 0.65, "Stage A", transform=ax_pc.transAxes, ha="center", va="center", fontsize=9.5)
    col_pc = check_figure_collisions(fig_pc, min_pad_px=2.0)
    assert any(c["rule_code"] == "PATCH_BORDER_CLIPPED" for c in col_pc["collisions"])
    m_pc = extract_figure_canvas_manifest(fig_pc, target_width_in=9.2)
    assert any(h.get("rule_code") == "PATCH_BORDER_CLIPPED" for h in m_pc["clipping_hits"])
    with pytest.raises(ValueError, match="PATCH_BORDER_CLIPPED"):
        savefig_verified(fig_pc, tmp_path / "patch_clip.png", target_width_in=9.2, strict=True)
    plt.close(fig_pc)

    # 8b Clean control: FancyBboxPatch padded safely inside axes bounds
    fig_pc_ok, ax_pco = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_pco.axis("off")
    clean_card = FancyBboxPatch(
        (0.08, 0.54),
        0.35,
        0.22,
        boxstyle="round,pad=0.02",
        transform=ax_pco.transAxes,
        facecolor="#F4F6F8",
        edgecolor="#334155",
    )
    ax_pco.add_patch(clean_card)
    ax_pco.text(0.255, 0.65, "Stage A", transform=ax_pco.transAxes, ha="center", va="center", fontsize=9.5)
    m_pco = savefig_verified(fig_pc_ok, tmp_path / "patch_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_pc_ok)
    assert m_pco["strict_passed"] is True

    # 8c High-DPI Annotation vs Text collision caught when dpi=300 passed to savefig_verified
    fig_hi, ax_hi = plt.subplots(figsize=(9.2, 4.5), dpi=100)
    ax_hi.plot([0, 1, 2], [0.5, 1.0, 1.5])
    ax_hi.set_ylim(0.0, 3.0)
    ax_hi.annotate("**p = 0.0010", xy=(1.0, 1.0), xytext=(1.0, 2.30), ha="center", fontsize=9.0)
    ax_hi.text(1.0, 2.34, "*p = 0.037", ha="center", fontsize=9.0)
    ax_hi.set_title("High DPI Tight Labels", fontsize=10.5, fontweight="bold")
    ax_hi.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="TEXT_COLLISION"):
        savefig_verified(fig_hi, tmp_path / "hi_dpi_collide.png", target_width_in=9.2, strict=True, dpi=300)
    plt.close(fig_hi)


def test_p11_fix9_missing_colorbar_legend_chronology_and_truncated_ticks(tmp_path: Path) -> None:
    # 9a Violation 1: 2D heatmap without colorbar or key
    fig_hm, ax_hm = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_hm.imshow(np.arange(16, dtype=float).reshape(4, 4), cmap="viridis")
    ax_hm.set_title("Matrix Panel", fontsize=10.5, fontweight="bold")
    ax_hm.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="MISSING_COLORBAR_OR_LEGEND"):
        savefig_verified(fig_hm, tmp_path / "hm_no_cbar.png", target_width_in=9.2, strict=True)
    plt.close(fig_hm)

    # 9a Violation 2: colormapped scatter without colorbar
    fig_cs, ax_cs = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_cs.scatter([1, 2, 3, 4], [2, 3, 2.5, 4], c=[0.1, 0.4, 0.7, 0.9], cmap="coolwarm", s=45)
    ax_cs.set_title("Continuous Score Scatter", fontsize=10.5, fontweight="bold")
    ax_cs.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="MISSING_COLORBAR_OR_LEGEND"):
        savefig_verified(fig_cs, tmp_path / "sc_no_cbar.png", target_width_in=9.2, strict=True)
    plt.close(fig_cs)

    # 9a Violation 3: multi-color boxplot (with scatter points) lacking legend or color key
    fig_mb, ax_mb = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    bp = ax_mb.boxplot([[1, 2, 3, 4], [2, 3, 4, 5]], patch_artist=True, showfliers=False)
    for box, col in zip(bp["boxes"], ["#2E86AB", "#E07A5F"]):
        box.set_facecolor(col)
    ax_mb.scatter([1, 1, 1, 1, 2, 2, 2, 2], [1, 2, 3, 4, 2, 3, 4, 5], color="#333333", s=20, zorder=3)
    ax_mb.set_xticklabels(["Arm A", "Arm B"])
    ax_mb.set_title("Unexplained Two-Color Boxes", fontsize=10.5, fontweight="bold")
    ax_mb.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="MISSING_COLORBAR_OR_LEGEND"):
        savefig_verified(fig_mb, tmp_path / "mb_no_leg.png", target_width_in=9.2, strict=True)
    plt.close(fig_mb)

    # 9a Clean control: single-series categorical bar chart with distinct colors labeled on x-axis
    fig_cat, ax_cat = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_cat.bar(["Cohort A", "Cohort B", "Cohort C"], [12.0, 18.0, 15.0], color=["#4E79A7", "#5FA292", "#E09F5A"])
    ax_cat.set_ylabel("Rate (%)", fontsize=9.5)
    ax_cat.set_title("Directly Labeled Categories", fontsize=10.5, fontweight="bold")
    ax_cat.tick_params(labelsize=8.5)
    m_cat = savefig_verified(fig_cat, tmp_path / "cat_bar_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_cat)
    assert m_cat["stat_graphics_hits"] == []

    # 9b Violation: chronological order inversion (Post before Pre)
    fig_inv, ax_inv = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_inv.bar(["ArmA R Post", "ArmA R Pre", "ArmB NR Pre", "ArmB NR Post"], [2.1, 1.4, 1.2, 1.3], color="#4E79A7")
    ax_inv.set_title("Inverted Timepoints", fontsize=10.5, fontweight="bold")
    ax_inv.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="CHRONOLOGICAL_ORDER_INVERSION"):
        savefig_verified(fig_inv, tmp_path / "chrono_inv.png", target_width_in=9.2, strict=True)
    plt.close(fig_inv)

    # 9b Clean control: proper Pre -> Post chronological order
    fig_chr_ok, ax_co = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_co.bar(["ArmA R Pre", "ArmA R Post", "ArmB NR Pre", "ArmB NR Post"], [1.4, 2.1, 1.2, 1.3], color="#4E79A7")
    ax_co.set_title("Ordered Timepoints", fontsize=10.5, fontweight="bold")
    ax_co.tick_params(labelsize=8.5)
    m_co = savefig_verified(fig_chr_ok, tmp_path / "chrono_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_chr_ok)
    assert m_co["stat_graphics_hits"] == []

    # 9c Violation: truncated pathway tick labels
    fig_tr, ax_tr = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_tr.barh(["PI3K_Ak", "JAK_STA", "NFkB_"], [1.5, 2.1, 1.8], color="#5FA292")
    ax_tr.set_title("Pathway Scores", fontsize=10.5, fontweight="bold")
    ax_tr.tick_params(labelsize=8.5)
    with pytest.raises(ValueError, match="TRUNCATED_TICK_LABEL"):
        savefig_verified(fig_tr, tmp_path / "trunc_tick.png", target_width_in=9.2, strict=True)
    plt.close(fig_tr)

    # 9c Clean control: complete pathway labels
    fig_tr_ok, ax_tro = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_tro.barh(["PI3K_Akt", "JAK_STAT", "NFkB_Pathway"], [1.5, 2.1, 1.8], color="#5FA292")
    ax_tro.set_title("Complete Pathway Scores", fontsize=10.5, fontweight="bold")
    ax_tro.tick_params(labelsize=8.5)
    m_tro = savefig_verified(fig_tr_ok, tmp_path / "trunc_ok.png", target_width_in=9.2, strict=True)
    plt.close(fig_tr_ok)
    assert m_tro["stat_graphics_hits"] == []


def test_p11_fix10_synchronized_public_jargon_firewall_live_and_ast(tmp_path: Path) -> None:
    jargon_samples = [
        ("L0_L4_ARCH", "L0-L4 Pipeline Architecture"),
        ("DYNAMIC_CLAIMS", "Dynamic Claims Summary"),
        ("NULL_TAGGED_CLAIMS", "Null-Tagged Claims Overview"),
        ("NULL_TAGGED_CLAIMS", "42 Claims Verified"),
        ("LEDGER_VERIFIED", "Ledger-Verified Cohort Metrics"),
        ("BRACKET_RESOLVED", "Endpoint Check [DEF-09 RESOLVED]"),
        ("CLEAN_COHORT_INTERNAL", "Clean-7 Subset Summary"),
        ("WAVE_INTERNAL", "Wave 2 Release Summary"),
        ("SAP_VERSION_INTERNAL", "SAP v3.1 Primary Analysis"),
    ]

    for expected_tok, bad_title in jargon_samples:
        fig, ax = plt.subplots(figsize=(9.2, 4.5), dpi=120)
        ax.plot([0, 1], [1, 2])
        ax.set_title(bad_title, fontsize=10.5, fontweight="bold")
        ax.tick_params(labelsize=8.5)
        with pytest.raises(ValueError, match="Internal audit token leaked"):
            savefig_verified(fig, tmp_path / f"jargon_{expected_tok}.png", target_width_in=9.2, strict=True)
        m = extract_figure_canvas_manifest(fig, target_width_in=9.2)
        plt.close(fig)
        assert any(h["token"] == expected_tok for h in m["internal_jargon_hits"]), (expected_tok, bad_title, m["internal_jargon_hits"])

    # Mirror in Python AST audit_plotting_script
    bad_ast_py = tmp_path / "bad_p11_jargon.py"
    bad_ast_py.write_text(
        "\n".join(
            [
                "import matplotlib.pyplot as plt",
                "fig, ax = plt.subplots(figsize=(9.2, 4.5))",
                "ax.set_title('L0-L4 Dynamic Claims Wave 2 SAP v3.1 [ISSUE RESOLVED]', fontsize=10.5, fontweight='bold')",
                "ax.set_xlabel('Ledger-Verified Clean-7 Null-Tagged Claims', fontsize=9.5)",
            ]
        ),
        encoding="utf-8",
    )
    rep = audit_plotting_script(bad_ast_py, target_width_in=9.2)
    jargon_findings = [f for f in rep["findings"] if f["rule_code"] == "INTERNAL_AUDIT_VOCABULARY_IN_PLOT"]
    found_details = " ".join(f["detail"] for f in jargon_findings)
    for tok in (
        "L0_L4_ARCH",
        "DYNAMIC_CLAIMS",
        "WAVE_INTERNAL",
        "SAP_VERSION_INTERNAL",
        "BRACKET_RESOLVED",
        "LEDGER_VERIFIED",
        "CLEAN_COHORT_INTERNAL",
        "NULL_TAGGED_CLAIMS",
    ):
        assert tok in found_details, (tok, jargon_findings)
