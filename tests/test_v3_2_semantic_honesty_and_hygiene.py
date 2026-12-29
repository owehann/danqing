"""Bidirectional regression tests for Danqing v3.2.0 semantic honesty and visual hygiene gates."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import danqing
from danqing.cross_modal_forensics import audit_cross_panel_canvas_manifests
from danqing.evidence_shield import (
    audit_cutpoint_consistency,
    audit_table_polarity_and_control_honesty,
)
from danqing.mpl import bind_claim, extract_figure_canvas_manifest, savefig_verified
from danqing.visual_hygiene import audit_plotting_script, verify_figure_provenance_bundle


def test_v3_2_version_and_table_polarity_and_control_harking() -> None:
    assert danqing.__version__ == "4.0.10"

    rows = [
        {
            "Feature": "CSF1R_Axis",
            "Expected_Sign": -1,
            "Pooled_Hedges_g": 2.18,
            "Sign_Match": "FALSE",
            "Verdict": "REFUTED_OPPOSITE_SIGNIFICANT",
            "Role": "Primary",
        },
        {
            "Feature": "ZNF74",
            "Expected_Sign": 1,
            "Pooled_Hedges_g": -0.45,
            "Sign_Match": "FALSE",
            "Verdict": "REFUTED_OPPOSITE_SIGN",
            "Role": "Family_A",
        },
    ]
    hits = audit_table_polarity_and_control_honesty(
        rows,
        plot_labels={"CSF1R_Axis": "Confirmed", "ZNF74": "ZNF74 (ctrl)"},
        plot_colors={"CSF1R_Axis": "#009E73"},
        source_name="scorecard.tsv",
    )
    codes = {h["rule_code"] for h in hits}
    assert "OPPOSITE_POLARITY_PAINTED_AS_CONFIRMED" in codes
    assert "RETROACTIVE_CONTROL_HARKING" in codes

    # Clean honest labels pass
    hits_ok = audit_table_polarity_and_control_honesty(
        rows,
        plot_labels={"CSF1R_Axis": "CSF1R (opp.)", "ZNF74": "ZNF74 (refuted opp.)"},
        plot_colors={"CSF1R_Axis": "#D64045"},
        source_name="scorecard.tsv",
    )
    assert hits_ok == []


def test_v3_2_live_canvas_polarity_harking_mixed_metric_and_purity() -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.barh([0, 1], [2.18, 0.36])
    bind_claim(
        ax,
        "CL_OPP",
        metric="hedges_g",
        test_type="hedges_g",
        value=2.18,
        discovery_direction="negative",
        status_label="Confirmed",
        label="CSF1R Confirmed",
    )
    bind_claim(
        ax,
        "CL_HARK",
        metric="spearman_rho",
        test_type="spearman_rho",
        value=0.36,
        ci_low=-0.48,
        ci_high=1.20,
        preregistered_role="Family_A",
        label="ZNF74 (ctrl)",
    )
    bind_claim(
        ax,
        "CL_PURITY",
        source_entity="B_Mem_Mixed_IgM_IgG",
        entity_label="IgM/IgD Mem.",
    )
    man = extract_figure_canvas_manifest(fig)
    plt.close(fig)

    pol_codes = {h["rule_code"] for h in man["semantic_polarity_hits"]}
    stat_codes = {h["rule_code"] for h in man["stat_graphics_hits"]}
    assert "OPPOSITE_POLARITY_PAINTED_AS_CONFIRMED" in pol_codes
    assert "RETROACTIVE_CONTROL_HARKING" in pol_codes
    assert "LABEL_ENTITY_PURITY_MISMATCH" in pol_codes
    assert "MIXED_METRIC_ON_SAME_AXIS" in stat_codes
    assert "panel_layout" in man and len(man["panel_layout"]) == 1
    assert "axes_centers" in man and len(man["axes_centers"]) == 1


def test_v3_2_cross_panel_cutpoint_switch_and_bundle_audit(tmp_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.6))
    ax1.plot([0, 1, 2], [1.0, 0.8, 0.5])
    ax2.plot([0, 1, 2], [1.0, 0.9, 0.6])
    bind_claim(
        ax1,
        "CP_A",
        cohort="HCC_26",
        metric="Post_Coupling",
        cutpoint_id="Med_x_Med_-0.68",
        subject_group_map_sha256="aaaa1111",
    )
    bind_claim(
        ax2,
        "CP_B",
        cohort="HCC_26",
        metric="Post_Coupling",
        cutpoint_id="KDE_-0.95",
        subject_group_map_sha256="bbbb2222",
    )
    man = extract_figure_canvas_manifest(fig)
    plt.close(fig)
    assert any(h["rule_code"] == "UNDISCLOSED_CROSS_PANEL_CUTPOINT_SWITCH" for h in man["stat_graphics_hits"])
    assert len(man["cutpoint_records"]) == 2
    assert len(man["panel_layout"]) == 2

    # Clean disclosed switch passes
    clean_cp = [
        {"panel_tag": "A", "cohort": "HCC_26", "metric": "Post_Coupling", "cutpoint_id": "Med", "subject_group_map_sha256": "aa", "disclosed": True},
        {"panel_tag": "B", "cohort": "HCC_26", "metric": "Post_Coupling", "cutpoint_id": "KDE", "subject_group_map_sha256": "bb", "disclosed": True},
    ]
    assert audit_cutpoint_consistency(clean_cp) == []

    # Cross-figure .canvas.json audit via cross_modal_forensics
    cm_res = audit_cross_panel_canvas_manifests(
        [
            {"output_file": "fig5b.png", "cutpoint_records": [{"panel_tag": "5b", "cohort": "C1", "metric": "M1", "cutpoint_id": "Med", "subject_group_map_sha256": "111"}]},
            {"output_file": "fig5d.png", "cutpoint_records": [{"panel_tag": "5d", "cohort": "C1", "metric": "M1", "cutpoint_id": "KDE", "subject_group_map_sha256": "222"}]},
        ]
    )
    assert not cm_res["passed"]
    assert cm_res["findings"][0]["rule_code"] == "UNDISCLOSED_CROSS_PANEL_CUTPOINT_SWITCH"


def test_v3_2_legend_count_colorbar_direction_and_sparse_matrix() -> None:
    # 1. Legend count mismatch: 3 green dots vs "Core pass (2/5)"
    fig1, ax1 = plt.subplots(figsize=(5.5, 4.0))
    ax1.scatter([1, 2, 3], [0.2, 0.5, 0.8], color="#009E73", label="Core pass (2/5)")
    ax1.legend()
    man1 = extract_figure_canvas_manifest(fig1)
    plt.close(fig1)
    assert any(
        h["rule_code"] == "LEGEND_COUNT_VS_PLOTTED_MARKERS_MISMATCH" and h["severity"] == "HIGH"
        for h in man1["stat_graphics_hits"]
    )

    # Clean matching legend count passes
    fig1_ok, ax1_ok = plt.subplots(figsize=(5.5, 4.0))
    ax1_ok.scatter([1, 2], [0.2, 0.5], color="#009E73", label="Core pass (2/5)")
    ax1_ok.legend()
    man1_ok = extract_figure_canvas_manifest(fig1_ok)
    plt.close(fig1_ok)
    assert not any(h["rule_code"] == "LEGEND_COUNT_VS_PLOTTED_MARKERS_MISMATCH" for h in man1_ok["stat_graphics_hits"])

    # 2. Colorbar axis direction mismatch (column normalization labeled Row Z-score) + Sparse matrix (>40% NaN)
    fig2, ax2 = plt.subplots(figsize=(5.5, 4.0))
    mat = np.full((6, 6), np.nan)
    mat[:3, :4] = np.linspace(-1.0, 1.0, 12).reshape(3, 4)  # 24/36 = 66.7% blank
    im = ax2.imshow(mat, vmin=-1.5, vmax=1.5)
    cb = fig2.colorbar(im, ax=ax2)
    cb.set_label("Row Z-score")
    bind_claim(ax2, "HM_1", normalization_axis="column")
    man2 = extract_figure_canvas_manifest(fig2)
    plt.close(fig2)
    codes2 = {h["rule_code"] for h in man2["stat_graphics_hits"]}
    assert "COLORBAR_AXIS_DIRECTION_MISMATCH" in codes2
    assert "SPARSE_MAIN_DIRECTORY_PANEL" in codes2


def test_v3_2_static_ast_synthetic_se_purity_and_colorbar_mismatch(tmp_path: Path) -> None:
    bad_py = tmp_path / "plot_bad.py"
    bad_py.write_text(
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "LABEL_MAP = {'B_Mem_Mixed_IgM_IgG': 'IgM/IgD Mem.'}\n"
        "g = 1.2\n"
        "se = np.sqrt(0.20 + g**2 / 36)\n"
        "z = (arr - arr.mean(axis=0)) / arr.std(axis=0)\n"
        "fig, ax = plt.subplots(figsize=(9.2, 5.2))\n"
        "ax.set_xlabel('Row Z-score')\n",
        encoding="utf-8",
    )
    res = audit_plotting_script(bad_py)
    codes = {f["rule_code"] for f in res["findings"]}
    assert "HARDCODED_SYNTHETIC_SE_FORMULA" in codes
    assert "LABEL_ENTITY_PURITY_MISMATCH" in codes
    assert "COLORBAR_AXIS_DIRECTION_MISMATCH" in codes

    # Clean script with empirical N1/N2 SE and honest Mixed label passes
    good_py = tmp_path / "plot_good.py"
    good_py.write_text(
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "LABEL_MAP = {'B_Mem_Mixed_IgM_IgG': 'IgM/IgG Mixed Mem.'}\n"
        "se = np.sqrt(1.0 / n1 + 1.0 / n2 + g**2 / (2.0 * (n1 + n2)))\n"
        "z = (arr - arr.mean(axis=0)) / arr.std(axis=0)\n"
        "fig, ax = plt.subplots(figsize=(9.2, 5.2))\n"
        "ax.set_xlabel('Column Z-score')\n",
        encoding="utf-8",
    )
    res_ok = audit_plotting_script(good_py)
    codes_ok = {f["rule_code"] for f in res_ok["findings"]}
    assert "HARDCODED_SYNTHETIC_SE_FORMULA" not in codes_ok
    assert "LABEL_ENTITY_PURITY_MISMATCH" not in codes_ok
    assert "COLORBAR_AXIS_DIRECTION_MISMATCH" not in codes_ok
