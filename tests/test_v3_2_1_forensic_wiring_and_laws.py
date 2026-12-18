"""Bidirectional regression tests for Danqing v3.2.1 visual forensics, TSV resolution & Option B+ laws."""
from __future__ import annotations

import json
from pathlib import Path

import danqing
from danqing.visual_hygiene import audit_plotting_script, audit_visual_bundle


def test_version_3_2_1() -> None:
    assert danqing.__version__ == "3.2.1"


def test_tsv_aware_opposite_polarity_harking_sparse_and_small_n(tmp_path: Path) -> None:
    proj = tmp_path / "study"
    (proj / "00_governance").mkdir(parents=True)
    res_dir = proj / "results"
    scr_dir = proj / "figures" / "scripts"
    res_dir.mkdir(parents=True)
    scr_dir.mkdir(parents=True)

    (res_dir / "EXT_REML_META.tsv").write_text(
        "Stratum\tFeature\tExpected_Sign\tPooled_Hedges_g_R_vs_NR\tP_Pooled\tSign_Match\n"
        "Spatial_Visium_2Cohorts_Secondary\tCSF1\t-1\t2.1778\t0.00028\tFALSE\n"
        "Spatial_Visium_2Cohorts_Secondary\tZNF74\t1\t0.1773\t0.7124\tTRUE\n",
        encoding="utf-8",
    )
    (res_dir / "EXT_SCORECARD.tsv").write_text(
        "Hypothesis_Family\tFeature\tAnalysis_Status\tSAP_v1_1_Verdict\n"
        "Family_A_Biomarker\tCSF1\tPRE_SPECIFIED\tREFUTED_OPPOSITE_SIGNIFICANT\n"
        "Family_A_Biomarker\tZNF74\tPRE_SPECIFIED\tREFUTED_OPPOSITE_SIGN\n",
        encoding="utf-8",
    )
    script = scr_dir / "build_fig6_plate.py"
    script.write_text(
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "META = 'EXT_REML_META.tsv'\n"
        "SCORE = 'EXT_SCORECARD.tsv'\n"
        "def build_panel_a(ax):\n"
        "    cohorts = [\n"
        "        ('Visium Meta (2)', {0: ('Confirmed', '#4F9A8A', 'CSF1')}),\n"
        "        ('Cohort B', {0: ('OK', '#4F9A8A')}),\n"
        "        ('Cohort C', {1: ('OK', '#4F9A8A')}),\n"
        "        ('Cohort D', {2: ('OK', '#4F9A8A')}),\n"
        "        ('Cohort E', {3: ('OK', '#4F9A8A')}),\n"
        "    ]\n"
        "    ax.set_title('Spatial_Visium_2Cohorts_Secondary CSF1')\n"
        "    return cohorts\n"
        "def build_panel_b(ax, g):\n"
        "    se_g = float(np.sqrt(1.0 / 8.0 + (g ** 2) / 16.0))\n"
        "    lo, hi = g - 1.96 * se_g, g + 1.96 * se_g\n"
        "    lbl = 'ZNF74 (ctrl)'\n"
        "    ax.set_title('Macrophage axis governs survival')\n"
        "    bind_claim(ax, 'C1', value=2.18)\n"
        "    return lo, hi, lbl\n",
        encoding="utf-8",
    )
    rep = audit_plotting_script(script, allowed_claim_scope="ASSOCIATIVE")
    rules = {f["rule_code"] for f in rep["findings"]}
    assert "OPPOSITE_POLARITY_PAINTED_AS_CONFIRMED" in rules
    assert "RETROACTIVE_CONTROL_HARKING" in rules
    assert "HARDCODED_SYNTHETIC_SE_FORMULA" in rules
    assert "SMALL_N_NORMAL_Z_CI" in rules
    assert "SPARSE_MAIN_DIRECTORY_PANEL" in rules
    assert "HARDCODED_LITERAL_IN_BIND_CLAIM" in rules
    assert "OBSERVATIONAL_CAUSAL_OVERCLAIM" in rules


def test_mixed_metric_legend_colorbar_offset_polarity_ci_and_actions(tmp_path: Path) -> None:
    proj = tmp_path / "study2"
    (proj / "00_governance").mkdir(parents=True)
    res_dir = proj / "results"
    scr_dir = proj / "scripts"
    res_dir.mkdir(parents=True)
    scr_dir.mkdir(parents=True)

    (res_dir / "trb_conv.tsv").write_text(
        "Metric\tTest_Type\tEffect_Size\tP_Raw\n"
        "m1\tDISC8_vs_COUP18\t-0.788\t0.0221\n"
        "m2\tCorr_Delta_Coupling\t0.363\t0.0680\n",
        encoding="utf-8",
    )
    (res_dir / "cite.tsv").write_text(
        "Marker\tIs_Core_Functional\tBH_FDR\n"
        "IgD_All\tTRUE\t0.033\n"
        "IgM_Gated\tTRUE\t0.001\n"
        "IgD_Gated\tTRUE\t0.001\n",
        encoding="utf-8",
    )
    (res_dir / "arcs.tsv").write_text(
        "Edge\tPartial_Rank_r\nE1\t-0.765\nE2\t-0.573\n",
        encoding="utf-8",
    )

    script = scr_dir / "build_ed_all.py"
    script.write_text(
        "import numpy as np\n"
        "def p_mixed(df, ax):\n"
        "    fn = 'trb_conv.tsv'\n"
        "    sub = df[df['Test_Type'].astype(str).str.contains('COUP|DISC|MWU', case=False)]\n"
        "    se = float(np.sqrt(26.0 / (18.0 * 8.0) + (g ** 2) / 52.0))\n"
        "    sig = float(r.P_Raw) < 0.05\n"
        "    ax.plot([g - 1.96 * se, g + 1.96 * se], [0, 0])\n"
        "def p_leg(ax):\n"
        "    fn = 'cite.tsv'\n"
        "    ax.scatter([1], [1], label='Core pass (2/5)')\n"
        "def p_cbar(cb, r):\n"
        "    v = r['ZScore_Mean_Across_States']\n"
        "    cb.set_label('Row Z-score')\n"
        "def p_off(ax, ys, y_all, yv):\n"
        "    ax.barh(ys + 0.18, y_all)\n"
        "    ax.scatter([min(yv + 5.0, 97.0)], [0.18])\n"
        "def p_bar_pol(ax, lfc, up, dn):\n"
        "    col = '#4A749F' if up > dn else '#C25B50'\n"
        "    ax.barh(0, lfc, color=col)\n"
        "def p_arc_pol(ax, r):\n"
        "    fn = 'arcs.tsv'\n"
        "    norm = TwoSlopeNorm(-0.3, 0.0, 0.3)\n"
        "    rv = abs(float(r.Partial_Rank_r))\n"
        "    ax.plot([0, 1], [0, 1], color='#B94A48')\n"
        "def p_action(ax):\n"
        "    ax.text(0, 0, 'Ask: 0-cost EHR (Dr. Smith)')\n"
        "    ax.text(0, 1, 'demoted from Fig. 2f')\n",
        encoding="utf-8",
    )
    rep = audit_plotting_script(script)
    rules = {f["rule_code"] for f in rep["findings"]}
    assert "MIXED_METRIC_ON_SAME_AXIS" in rules
    assert "CI_SPANS_NULL_COLORED_SIGNIFICANT" in rules
    assert "LEGEND_COUNT_VS_PLOTTED_MARKERS_MISMATCH" in rules
    assert "COLORBAR_AXIS_DIRECTION_MISMATCH" in rules
    assert "SYNTHETIC_BAR_OFFSET_DISTORTION" in rules
    assert "INVERTED_DUAL_COLOR_POLARITY" in rules
    assert "INTERNAL_ACTION_ITEM_ON_FIGURE" in rules


def test_cross_script_cutpoint_switch_and_clean_control(tmp_path: Path) -> None:
    s1 = tmp_path / "fig5.py"
    s2 = tmp_path / "fig7.py"
    s1.write_text("def panel_b():\n    grp = 'Med_TwoHit_Tier'\n", encoding="utf-8")
    s2.write_text("def panel_a():\n    thr_x = -0.95\n    grp = 'DISC8'\n", encoding="utf-8")
    rep = audit_visual_bundle(scripts=[s1, s2])
    assert "UNDISCLOSED_CROSS_PANEL_CUTPOINT_SWITCH" in {f["rule_code"] for f in rep["findings"]}

    clean = tmp_path / "clean.py"
    clean.write_text(
        "import matplotlib.pyplot as plt\n"
        "def render(val, ci_lo, ci_hi):\n"
        "    fig, ax = plt.subplots(figsize=(6.0, 4.0))\n"
        "    ax.errorbar([0], [val], yerr=[[val - ci_lo], [ci_hi - val]], fmt='o')\n"
        "    ax.set_xlabel('Effect size', fontsize=9.0)\n"
        "    ax.set_ylabel('Feature', fontsize=9.0)\n"
        "    ax.set_title('Cohort association summary', fontsize=10.0)\n"
        "    bind_claim(ax, 'C1', value=val)\n",
        encoding="utf-8",
    )
    rep_ok = audit_plotting_script(clean, allowed_claim_scope="ASSOCIATIVE")
    assert rep_ok["passed"] is True, rep_ok["findings"]


def test_nested_design_constraints_scope_and_svg_cert_manifest_resolution(tmp_path: Path) -> None:
    import hashlib
    from danqing.visual_hygiene import verify_figure_provenance_bundle

    # 1. Nested design_constraints.allowed_claim_scope == ASSOCIATIVE
    eb = tmp_path / "evidence_bundle.json"
    eb.write_text(
        json.dumps({"schema_version": "gewu.evidence_bundle.v1.0", "design_constraints": {"allowed_claim_scope": "ASSOCIATIVE"}}),
        encoding="utf-8",
    )
    sc = tmp_path / "fig_causal.py"
    sc.write_text("import matplotlib.pyplot as plt\nax.set_title('Hub-4 governs early survival')\n", encoding="utf-8")
    rep_b = audit_visual_bundle(scripts=[sc], evidence_bundle=eb)
    assert "OBSERVATIONAL_CAUSAL_OVERCLAIM" in {f["rule_code"] for f in rep_b["findings"]}

    # 2. Typst .cert.json -> inputs[].path ending in .svg resolves sibling .png.canvas.json
    plates = tmp_path / "plates"
    panels = tmp_path / "panels" / "fig5"
    plates.mkdir(parents=True)
    panels.mkdir(parents=True)
    plate_png = plates / "Main_Fig5.png"
    plate_png.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    plate_sha = hashlib.sha256(plate_png.read_bytes()).hexdigest()
    (panels / "fig5a.svg").write_text("<svg/>", encoding="utf-8")
    (panels / "fig5b.svg").write_text("<svg/>", encoding="utf-8")
    (panels / "fig5a.png.canvas.json").write_text(
        json.dumps({"canvas_strings": ["Med x Med tier (-0.68)"], "cutpoint_records": []}),
        encoding="utf-8",
    )
    (panels / "fig5b.png.canvas.json").write_text(
        json.dumps({"canvas_strings": ["Tail <-0.95 (DISC8)"], "cutpoint_records": []}),
        encoding="utf-8",
    )
    (plates / "Main_Fig5.cert.json").write_text(
        json.dumps({
            "output_sha256": plate_sha,
            "passed": True,
            "inputs": [
                {"role": "input", "path": "../panels/fig5/fig5a.svg"},
                {"role": "input", "path": "../panels/fig5/fig5b.svg"},
            ],
        }),
        encoding="utf-8",
    )
    prov = verify_figure_provenance_bundle(plates)
    assert prov["child_canvas_manifests_verified"] == 2
    assert "UNDISCLOSED_CROSS_PANEL_CUTPOINT_SWITCH" in {f["rule_code"] for f in prov["findings"]}


def test_wave2_cloud_qa_small_n_boundary_and_complement_bar_clean_control(tmp_path: Path) -> None:
    s15 = tmp_path / "fig_n15.py"
    s15.write_text("def p(ax, g, se_g):\n    n_sub = 15\n    ax.errorbar([0], [g], xerr=1.96 * se_g)\n", encoding="utf-8")
    assert "SMALL_N_NORMAL_Z_CI" in {f["rule_code"] for f in audit_plotting_script(s15)["findings"]}

    s16 = tmp_path / "fig_n16.py"
    s16.write_text("def p(ax, g, se_g):\n    n_sub = 16\n    ax.errorbar([0], [g], xerr=1.96 * se_g)\n", encoding="utf-8")
    assert "SMALL_N_NORMAL_Z_CI" not in {f["rule_code"] for f in audit_plotting_script(s16)["findings"]}

    s_comp = tmp_path / "fig_comp.py"
    s_comp.write_text("def p(ax, ys, pct):\n    ax.barh(ys, 100.0 - pct)\n", encoding="utf-8")
    assert "SYNTHETIC_BAR_OFFSET_DISTORTION" not in {f["rule_code"] for f in audit_plotting_script(s_comp)["findings"]}
