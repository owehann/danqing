"""Bidirectional regression tests for Danqing v3.3.1 vector bold_ratio, recipe whitelist, and mixed-metric axis gates."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

import danqing
from danqing.mpl import extract_figure_canvas_manifest, savefig_verified
from danqing.nature_prior import extract_pdf_vector_physics
from danqing.recipe_router import audit_recipe_whitelist
from danqing.svg_canvas_forensics import inspect_svg_canvas
from danqing.visual_forensics_v321 import detect_mixed_metric_axis_label
from danqing.visual_hygiene import (
    audit_plotting_script,
    audit_r_plotting_script,
    audit_visual_bundle,
    measure_vector_bold_ratio,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_v3_3_1_version_and_agents_budget() -> None:
    assert danqing.__version__ == "4.0.10"
    pj = json.loads((REPO_ROOT / "plugin.json").read_text(encoding="utf-8"))
    assert pj["version"] == "4.0.10"
    agents_sz = (REPO_ROOT / "rules" / "AGENTS.md").stat().st_size
    assert agents_sz <= 3500, f"danqing AGENTS.md is {agents_sz} B (>3500 B)"


def test_vector_pdf_type0_and_svg_bold_ratio_nonzero(tmp_path: Path) -> None:
    # Render a real Matplotlib figure with fonttype=42 (Type0 CIDFont) mixing bold + regular text
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot([1, 2, 3], [2, 4, 3], color="#2B59C3")
    ax.set_title("Primary Tumor Immune Axis", fontsize=11, fontweight="bold")
    ax.set_xlabel("Timepoint (months)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Signature Z-score", fontsize=9.5, fontweight="normal")
    ax.text(1.5, 3.5, "Regular body annotation", fontsize=8.5, fontweight="normal")
    fig.tight_layout()

    pdf_p = tmp_path / "plate_fig1.pdf"
    svg_p = tmp_path / "plate_fig1.svg"
    png_p = tmp_path / "plate_fig1.png"
    fig.savefig(pdf_p)
    fig.savefig(svg_p)
    man = savefig_verified(fig, png_p, target_width_in=6.0, strict=False, dpi=150)
    plt.close(fig)

    # 1. PDF vector physics must detect non-zero bold fraction even on fonttype=42 Type0 CIDFonts
    phys = extract_pdf_vector_physics(pdf_p, max_pages=1)
    assert phys["bold_text_fraction"] is not None
    assert 0.05 < phys["bold_text_fraction"] < 0.75, f"Unexpected PDF bold_text_fraction={phys}"

    # 2. SVG canvas forensics must report non-zero bold_ratio_observed
    svg_man = inspect_svg_canvas(svg_p, target_width_in=6.0)
    assert svg_man["bold_ratio_observed"] is not None
    assert 0.05 < svg_man["bold_ratio_observed"] < 0.75, f"Unexpected SVG bold_ratio={svg_man['bold_ratio_observed']}"

    # 3. measure_vector_bold_ratio works for PDF, SVG, and PNG-with-sibling-vector
    m_pdf = measure_vector_bold_ratio(pdf_p)
    m_svg = measure_vector_bold_ratio(svg_p)
    m_png = measure_vector_bold_ratio(png_p)
    assert m_pdf["bold_ratio"] and m_pdf["bold_ratio"] > 0.05
    assert m_svg["bold_ratio"] and m_svg["bold_ratio"] > 0.05
    assert m_png["bold_ratio"] and m_png["bold_ratio"] > 0.05
    assert man["bold_ratio_observed"] is not None and man["bold_ratio_observed"] > 0.05

    # 4. audit_visual_bundle populates bold_ratio_summary and backfills scripts whose static bold_ratio was 0.0
    helper_py = tmp_path / "plate_fig1.py"
    helper_py.write_text(
        "import matplotlib.pyplot as plt\n"
        "def style_title(ax):\n"
        "    ax.set_title('Clean Title', fontsize=10)\n",
        encoding="utf-8",
    )
    bundle = audit_visual_bundle(scripts=[helper_py], figures_dir=tmp_path)
    assert bundle["bold_ratio_summary"]["measured_count"] >= 1
    assert bundle["bold_ratio_summary"]["median"] > 0.05
    assert bundle["scripts_audited"][0]["bold_ratio"] > 0.05


def test_r_script_bold_ratio_computed_not_none(tmp_path: Path) -> None:
    r_clean = tmp_path / "clean_plot.R"
    r_clean.write_text(
        "library(ggplot2)\n"
        "p <- ggplot(df, aes(x, y)) + geom_point() +\n"
        "  theme_classic(base_size = 9) +\n"
        "  theme(\n"
        "    plot.title = element_text(face = 'bold'),\n"
        "    axis.title = element_text(face = 'plain'),\n"
        "    axis.text = element_text(face = 'plain'),\n"
        "    legend.text = element_text(face = 'plain')\n"
        "  )\n",
        encoding="utf-8",
    )
    rep = audit_r_plotting_script(r_clean)
    assert rep["bold_ratio"] == pytest.approx(0.25, abs=1e-4)
    assert "BOLD_OVERLOAD" not in {f["rule_code"] for f in rep["findings"]}


def test_danqing_recipe_whitelist_nonzero_checked_and_blocks_unknown(tmp_path: Path) -> None:
    fig_dir = tmp_path / "figures"
    fig_dir.mkdir()
    (fig_dir / "fig1.meta.json").write_text(
        json.dumps({"recipe_id": "butterfly_mirrored_bar", "mode": "paper"}),
        encoding="utf-8",
    )
    bundle_p = tmp_path / "evidence_bundle.json"
    bundle_p.write_text(
        json.dumps({"visual_intent_hints": [{"recipe_id": "dual_track_paired_forest"}]}),
        encoding="utf-8",
    )
    script_p = tmp_path / "plot_valid.py"
    script_p.write_text("# uses recipes/distribution/raincloud_diff.py\n", encoding="utf-8")

    # Positive valid case: checked_count > 0, valid=True
    wl_ok = audit_recipe_whitelist(
        scan_paths=[script_p],
        figures_dir=fig_dir,
        evidence_bundle=bundle_p,
    )
    assert wl_ok["valid"] is True
    assert wl_ok["checked_count"] == 3
    assert set(wl_ok["found_ids"]) == {
        "butterfly_mirrored_bar",
        "dual_track_paired_forest",
        "raincloud_diff",
    }

    # Negative invalid case: unregistered recipe ID triggers UNKNOWN_DANQING_RECIPE_ID
    (fig_dir / "fig2.meta.json").write_text(
        json.dumps({"recipe_id": "forest_plot"}),
        encoding="utf-8",
    )
    wl_bad = audit_recipe_whitelist(scan_paths=[script_p], figures_dir=fig_dir, evidence_bundle=bundle_p)
    assert wl_bad["valid"] is False
    assert "forest_plot" in wl_bad["unknown_ids"]
    assert any(e["code"] == "UNKNOWN_DANQING_RECIPE_ID" for e in wl_bad["errors"])


def test_mixed_metric_on_same_axis_bidirectional(tmp_path: Path) -> None:
    # Unit-level detector: positive triggers
    assert detect_mixed_metric_axis_label("Cohen's d / Hedges' g") == ("COHENS_D", "HEDGES_G")
    assert detect_mixed_metric_axis_label("Effect size (blood d / tumor g)") == ("COHENS_D", "HEDGES_G")
    assert detect_mixed_metric_axis_label("Hedges' g / Spearman ρ") == ("HEDGES_G", "SPEARMAN_RHO")
    assert detect_mixed_metric_axis_label("OR / HR (95% CI)") == ("HAZARD_RATIO", "ODDS_RATIO")

    # Unit-level detector: negative (clean single-metric or biological labels must NOT trigger)
    assert detect_mixed_metric_axis_label("Hedges' g (95% CI)") is None
    assert detect_mixed_metric_axis_label("Cohen's d (blood vs tumor)") is None
    assert detect_mixed_metric_axis_label("Vitamin D / IgG concentration") is None
    assert detect_mixed_metric_axis_label("CD4 / CD8 T-cell ratio") is None
    assert detect_mixed_metric_axis_label("High or Low expression") is None
    assert detect_mixed_metric_axis_label("Stage D / Grade G score") is None

    # Live Matplotlib manifest blocks mixed metric axis label
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    ax.errorbar([0.4, -0.3], [0, 1], xerr=[0.1, 0.1], fmt="o")
    ax.set_xlabel("Effect size (blood d / tumor g)", fontsize=9)
    man = extract_figure_canvas_manifest(fig, target_width_in=5.5)
    plt.close(fig)
    assert any(h["rule_code"] == "MIXED_METRIC_ON_SAME_AXIS" for h in man["stat_graphics_hits"])

    # Static Python script audit catches mixed axis label and passes single-metric label
    bad_py = tmp_path / "bad_axis.py"
    bad_py.write_text(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "ax.errorbar([0.2, 0.5], [0, 1], xerr=[0.1, 0.1], fmt='o')\n"
        "ax.set_xlabel(\"Cohen's d / Hedges' g\", fontsize=9)\n",
        encoding="utf-8",
    )
    rep_bad = audit_plotting_script(bad_py, target_width_in=6.0)
    assert "MIXED_METRIC_ON_SAME_AXIS" in {f["rule_code"] for f in rep_bad["findings"]}

    good_py = tmp_path / "good_axis.py"
    good_py.write_text(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "ax.errorbar([0.2, 0.5], [0, 1], xerr=[0.1, 0.1], fmt='o')\n"
        "ax.set_xlabel(\"Hedges' g (95% CI)\", fontsize=9)\n",
        encoding="utf-8",
    )
    rep_good = audit_plotting_script(good_py, target_width_in=6.0)
    assert "MIXED_METRIC_ON_SAME_AXIS" not in {f["rule_code"] for f in rep_good["findings"]}

    # R script audit catches mixed axis label
    bad_r = tmp_path / "bad_axis.R"
    bad_r.write_text(
        "library(ggplot2)\n"
        "p <- ggplot(df, aes(x, y)) + geom_pointrange(aes(xmin=lo, xmax=hi)) + xlab('blood d / tumor g')\n",
        encoding="utf-8",
    )
    rep_r = audit_r_plotting_script(bad_r)
    assert "MIXED_METRIC_ON_SAME_AXIS" in {f["rule_code"] for f in rep_r["findings"]}
