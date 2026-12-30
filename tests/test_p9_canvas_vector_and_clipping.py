"""Tests for Danqing Phase P9 (`SUITE_INTEROP_CONTRACT_v2`, v1.5.0) canvas geometry & plotting forensics."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import danqing
from danqing.mpl import bind_claim, extract_figure_canvas_manifest, savefig_verified
from danqing.visual_hygiene import audit_plotting_script, audit_r_plotting_script


def test_version_bumped_to_1_5_0() -> None:
    major, minor = (int(x) for x in danqing.__version__.split(".")[:2])
    assert (major, minor) >= (1, 5)


def test_canvas_manifest_v2_geometries_bind_claim_and_transdata_guards(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=150)
    sc = ax.scatter([1.0, 2.0, 3.0], [10.0, 20.0, 30.0], color="#0072B2", label="Samples")
    ax.plot([1.0, 2.0, 3.0], [12.0, 18.0, 28.0], linestyle="--", marker="o", color="#E69F00", label="Trend")
    ax.bar([4.0, 5.0], [15.0, 25.0], yerr=[1.5, 2.0], color="#009E73", label="Means")

    # Reference/annotation artists that MUST NOT trigger clipping_hits
    ax.axhline(0.5, color="#888888", linestyle=":")
    ax.axvline(0.5, color="#888888", linestyle=":")
    ax.axhspan(-5.0, 0.0, alpha=0.1, color="#CCCCCC")
    ax.axvspan(-5.0, 0.0, alpha=0.1, color="#CCCCCC")
    ax.plot([0.0, 1.0], [0.5, 0.5], transform=ax.transAxes, color="#444444")
    ax.scatter([0.5], [0.95], transform=ax.transAxes, s=20)

    # Colorbar, invisible axis, and zoom inset MUST be skipped from axes_geometries
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Intensity", fontsize=8.5)
    ax_hidden = fig.add_axes([0.1, 0.1, 0.1, 0.1])
    ax_hidden.scatter([-999.0], [-999.0])
    ax_hidden.set_xlim(0, 1)
    ax_hidden.set_visible(False)

    ax_inset = ax.inset_axes([0.65, 0.65, 0.3, 0.3])
    ax_inset._danqing_zoom_inset = True  # type: ignore[attr-defined]
    ax_inset.scatter([-500.0, 500.0], [-500.0, 500.0])
    ax_inset.set_xlim(0.0, 1.0)
    ax_inset.set_ylim(0.0, 1.0)

    ax.set_xlim(0.5, 5.8)
    ax.set_ylim(0.0, 35.0)
    ax.set_title("Primary Geometry Panel", fontsize=11, fontweight="bold")
    ax.set_xlabel("X Value", fontsize=9.5)
    ax.set_ylabel("Y Value", fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    ax.legend(fontsize=8.0, loc="upper left")

    handle = bind_claim(ax, "CLM_01", metric="rho", value=0.91, p_value=0.002, label="Cohort Spearman")
    assert handle["claim_id"] == "CLM_01"
    assert ax._danqing_claim_handles == [handle]  # type: ignore[attr-defined]

    out_png = tmp_path / "geom_v2.png"
    manifest = savefig_verified(fig, out_png, target_width_in=9.2, slide_num=3, strict=True)
    plt.close(fig)

    assert manifest["schema_version"] == "danqing.canvas_manifest.v2.0"
    assert manifest["clipping_hits"] == []
    # Check v1.0 keys remain intact
    for v1_key in (
        "slide_num",
        "fig_width_in",
        "fig_height_in",
        "target_width_in",
        "scale_factor",
        "min_eff_pt_observed",
        "median_eff_pt_observed",
        "text_artist_count",
        "canvas_strings",
        "text_entries",
        "cjk_leaks",
        "internal_jargon_hits",
        "species_ortholog_hits",
        "collision_report",
        "manifest_sha256",
    ):
        assert v1_key in manifest

    assert len(manifest["axes_geometries"]) == 1
    g = manifest["axes_geometries"][0]
    assert g["ax_index"] == 0
    assert g["xscale"] == "linear"
    assert g["yscale"] == "linear"
    assert "Primary Geometry Panel" in g["ax_strings"]
    assert all("10" not in s and "20" not in s for s in g["ax_strings"])
    assert len(g["tick_labels"]["x"]) >= 1
    assert len(g["scatter_series"]) == 1
    assert g["scatter_series"][0]["n_points"] == 3
    assert g["scatter_series"][0]["points"] == [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]
    assert g["scatter_series"][0]["points_truncated"] is False
    assert len(g["line_series"]) == 1
    assert g["line_series"][0]["n_points"] == 3
    assert len(g["bar_series"]) == 1
    assert g["bar_series"][0]["has_errorbar"] is True
    assert g["bar_series"][0]["values"] == [15.0, 25.0]
    assert g["clipped_points_count"] == 0
    assert g["claim_handles"] == [handle]
    assert len(manifest["claim_handles"]) == 1
    assert manifest["claim_handles"][0]["claim_id"] == "CLM_01"

    saved = json.loads(Path(f"{out_png}.canvas.json").read_text(encoding="utf-8"))
    assert saved["schema_version"] == "danqing.canvas_manifest.v2.0"


def test_canvas_manifest_truncates_points_over_5000_and_blocks_silent_outlier_clipping(tmp_path: Path) -> None:
    fig_big, ax_big = plt.subplots(figsize=(8.0, 4.0), dpi=100)
    xs = np.linspace(0.0, 10.0, 5200)
    ys = np.sin(xs)
    ax_big.scatter(xs, ys, s=4)
    m_big = extract_figure_canvas_manifest(fig_big, target_width_in=8.0)
    plt.close(fig_big)
    sc_big = m_big["axes_geometries"][0]["scatter_series"][0]
    assert sc_big["n_points"] == 5200
    assert len(sc_big["points"]) == 5000
    assert sc_big["points_truncated"] is True

    # Clipping outlier -4.2535 via set_ylim(-3.6, 4.9) MUST block savefig_verified
    fig_clip, ax_clip = plt.subplots(figsize=(9.2, 4.5), dpi=120)
    ax_clip.scatter([1.0, 2.0, 3.0, 4.0], [-4.2535, 0.5, 1.8, 3.2])
    ax_clip.set_ylim(-3.6, 4.9)
    ax_clip.set_title("Cohort Outlier Check", fontsize=10, fontweight="bold")
    ax_clip.tick_params(labelsize=8.0)

    out_blocked = tmp_path / "clipped.png"
    with pytest.raises(ValueError, match="SILENT_OUTLIER_CLIPPING"):
        savefig_verified(fig_clip, out_blocked, target_width_in=9.2, strict=True)
    assert not out_blocked.exists()

    # allow_axis_clipping=True explicitly overrides the clipping dead-bolt
    m_allowed = savefig_verified(
        fig_clip,
        out_blocked,
        target_width_in=9.2,
        strict=True,
        allow_axis_clipping=True,
    )
    plt.close(fig_clip)
    assert out_blocked.exists()
    assert len(m_allowed["clipping_hits"]) == 1
    assert m_allowed["clipping_hits"][0]["clipped_points_count"] == 1


def test_python_p9_statistical_plotting_honesty_gates_and_clean(tmp_path: Path) -> None:
    bad_py = tmp_path / "bad_p9.py"
    bad_py.write_text(
        "\n".join(
            [
                "import matplotlib.pyplot as plt",
                "fig, ax = plt.subplots(figsize=(9.2, 4.5))",
                "hrs = [2.4287, 1.8215, 2.0650, 2.2780, 0.5617]",
                "p = 0.08",
                "sig_color = '#C85A53' if p < 0.10 else '#888888'",
                "ax.boxplot([[1.0, 2.0, 3.0, 4.0, 12.0]], showfliers=False)",
                "ax.set_yticklabels(['GeneSet A (NES = 2.14)', 'GeneSet B (t-stat = 3.42)'])",
                "ax.set_title('Cohort Stats', fontsize=10, fontweight='bold')",
            ]
        ),
        encoding="utf-8",
    )
    rep = audit_plotting_script(bad_py, target_width_in=9.2)
    assert rep["passed"] is False
    codes = {f["rule_code"] for f in rep["findings"]}
    assert {
        "HARDCODED_PLOT_STAT_ARRAY",
        "RELAXED_PVAL_SIGNIFICANCE_COLORING",
        "SILENT_BOXPLOT_FLIER_CLIPPING",
        "MIXED_INCOMPATIBLE_STAT_AXIS",
    }.issubset(codes)

    clean_py = tmp_path / "clean_p9.py"
    clean_py.write_text(
        "\n".join(
            [
                "import csv",
                "import matplotlib.pyplot as plt",
                "with open('metrics.csv') as f:",
                "    rows = list(csv.DictReader(f))",
                "vals = [float(r['val']) for r in rows]",
                "p = float(rows[0]['pval'])",
                "sig_color = '#C85A53' if p < 0.05 else '#888888'",
                "fig, ax = plt.subplots(figsize=(9.2, 4.5))",
                "ax.boxplot([vals], showfliers=False)",
                "ax.scatter([1] * len(vals), vals, color=(0.25, 0.45, 0.65), s=18)",
                "ax.set_xlabel('AUROC', fontsize=9.5, fontweight='bold')",
                "ax.set_ylabel('Spearman rho', fontsize=9.5, fontweight='bold')",
                "ax.tick_params(labelsize=8.5)",
                "ax.text(1.05, 0.5, 'p = 0.03', fontsize=8.3, fontweight='normal')",
                "ax.set_title('Empirical Metrics', fontsize=10.5, fontweight='bold')",
            ]
        ),
        encoding="utf-8",
    )
    rep_clean = audit_plotting_script(clean_py, target_width_in=9.2)
    assert rep_clean["passed"] is True, rep_clean


def test_r_p9_statistical_plotting_honesty_gates_and_clean(tmp_path: Path) -> None:
    bad_r = tmp_path / "bad_p9.R"
    bad_r.write_text(
        "\n".join(
            [
                "library(ggplot2)",
                "hrs <- c(2.4287, 1.8215, 2.0650, 2.2780, 0.5617)",
                'df$sig <- ifelse(df$p < 0.10, "sig", "NS")',
                "p <- ggplot(df, aes(x=arm, y=score)) +",
                "  geom_boxplot(outlier.shape = NA) +",
                '  scale_x_discrete(labels = c("A (NES = 2.1)", "B (HR = 1.8)")) +',
                "  theme_bw(base_size = 9.0)",
            ]
        ),
        encoding="utf-8",
    )
    rep_r = audit_r_plotting_script(bad_r, target_width_in=9.2)
    assert rep_r["passed"] is False
    codes_r = {f["rule_code"] for f in rep_r["findings"]}
    assert {
        "HARDCODED_PLOT_STAT_ARRAY",
        "RELAXED_PVAL_SIGNIFICANCE_COLORING",
        "SILENT_BOXPLOT_FLIER_CLIPPING",
        "MIXED_INCOMPATIBLE_STAT_AXIS",
    }.issubset(codes_r)

    clean_r = tmp_path / "clean_p9.R"
    clean_r.write_text(
        "\n".join(
            [
                "library(ggplot2)",
                'df <- read.csv("cohort_summary.csv")',
                'df$sig <- ifelse(df$padj < 0.05, "sig", "NS")',
                "p <- ggplot(df, aes(x=arm, y=score)) +",
                "  geom_boxplot(outlier.shape = NA) +",
                "  geom_jitter(width = 0.15) +",
                '  labs(x = "AUROC", y = "Spearman rho") +',
                "  theme_bw(base_size = 9.0)",
            ]
        ),
        encoding="utf-8",
    )
    rep_r_clean = audit_r_plotting_script(clean_r, target_width_in=9.2)
    assert rep_r_clean["passed"] is True, rep_r_clean
