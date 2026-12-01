"""Comprehensive v4.0 ("Universal Manuscript Gatekeeper & Wild Metascience") test suite.

Verifies all Danqing v4.0 / v1.0.0 extensions using deterministic real fixtures (zero randomness):
  1. 4x4 pt micro-aperture scatter fibers & G6 geometry invariance on multi-cluster PDF and SVG.
  2. Theorem 4b joint k-item subscale Analytic-GRIMMER inference vs hard-infeasible anomalies.
  3. JPEG 4:2:0 (Q=75) chroma-bleed decoupling + burned-in white scalebar on Rank-2 O7 fluorescence vs 3-ch DAPI.
  4. LaTeX tabular & JATS-XML cross-modal table-figure triangulation + len >= 3 substring guard.
  5. Native Matplotlib (`danqing.mpl`) & R `ggplot2` export hook.
  6. Whole-manuscript Gatekeeper (Passes M1-M5), CLI subcommands (`audit-manuscript`, `verify-cert`), and portability.
  7. FastAPI Web Studio v4.0 endpoints (`/api/v2/manuscript/audit`, `/api/v2/psychophysics/*`).
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import danqing.mpl as dqmpl
from danqing.certificate import verify_fidelity_certificate
from danqing.cli import main as cli_main
from danqing.cross_modal_forensics import (
    audit_cross_modal_bundle,
    extract_manuscript_figure_table_pairs,
    parse_jats_xml_tables,
    parse_latex_tabular_to_grid,
)
from danqing.evidence_shield import (
    apply_bijective_fluorescence_lut,
    test_fluorescence_bijective_identifiability as check_fl_identifiability,
)
from danqing.external_oracles import verify_fluorescence_colocalization_oracle
from danqing.manuscript_gatekeeper import audit_manuscript_bundle
from danqing.pdf_engine import export_recolored_pdf, parse_pdf_scene, render_pdf_page_to_pil, render_preview_png
from danqing.solver import solve_scene_colors_v2_manifold
from danqing.svg_engine import export_recolored_svg, parse_svg_scene, render_svg_preview_png
from danqing.table_gates import audit_source_free_published_table, infer_joint_subscale_k

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_micro_aperture_fibers_and_g6_invariance() -> None:
    # Real high-cardinality vector UMAP corpus PDF (22 clusters > k*_sRGB = 8)
    c_umap = REPO_ROOT / "bench" / "corpus" / "c09_mpl_umap_22clusters.pdf"
    sc_pdf = parse_pdf_scene(c_umap.read_bytes(), c_umap.name, "umap22", 0)
    sr_pdf = solve_scene_colors_v2_manifold(sc_pdf, style_id="cns_harmony_lineage", collision_scope="panel_scoped")
    assert float(sr_pdf.diagnostics["g3_apca_min_lc"]) >= 45.0
    assert any(str(v).startswith("micro_") for v in sr_pdf.group_pattern_map.values())

    # Deterministic 12-cluster scatter PDF (> k*_sRGB = 8) passes all 5 axes with micro-aperture fibers
    fig12, ax12 = plt.subplots(figsize=(5.5, 4.2))
    cols12 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#393b79", "#637939"]
    t12 = np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False)
    for idx, col in enumerate(cols12):
        ang = t12 + idx * 0.2
        ax12.scatter(
            3.0 * np.cos(2.0 * np.pi * idx / len(cols12)) + 0.35 * np.cos(ang),
            3.0 * np.sin(2.0 * np.pi * idx / len(cols12)) + 0.35 * np.sin(ang),
            s=60,
            color=col,
            label=f"C{idx + 1}",
        )
    ax12.legend(ncol=3, fontsize=8)
    buf12 = io.BytesIO()
    fig12.savefig(buf12, format="pdf")
    plt.close(fig12)
    sc12 = parse_pdf_scene(buf12.getvalue(), "k12.pdf", "k12", 0)
    sr12 = solve_scene_colors_v2_manifold(sc12, style_id="cns_harmony_lineage", collision_scope="panel_scoped")
    assert float(sr12.diagnostics["g3_apca_min_lc"]) >= 45.0
    assert sr12.diagnostics["fiber_bundle_5axis_pass"] is True
    assert any(str(v).startswith("micro_") for v in sr12.group_pattern_map.values())

    # Ensure 4x4 pt micro-aperture / pattern assignments + G6 invariance + Preview==Export on PDF
    area_or_pt_gids = [gid for gid, cg in sc_pdf.color_groups.items() if cg.role == "fill"]
    assert area_or_pt_gids
    micro_names = ("micro_ring", "micro_split_v", "micro_split_h", "micro_check", "micro_plus")
    pat_map = {gid: micro_names[i % len(micro_names)] for i, gid in enumerate(area_or_pt_gids[:10])}
    out_pdf, aud_pdf = export_recolored_pdf(
        sc_pdf,
        sr_pdf.group_hex,
        sr_pdf.scale_stops,
        verify=True,
        group_pattern_map=pat_map,
    )
    assert aud_pdf["g6_geometry_identical"] is True
    assert b"/DqPT" in out_pdf

    prev_im = Image.open(io.BytesIO(render_preview_png(sc_pdf, sr_pdf.group_hex, sr_pdf.scale_stops, scale=1.5, group_pattern_map=pat_map))).convert("RGB")
    exp_im = render_pdf_page_to_pil(out_pdf, 0, scale=1.5).convert("RGB")
    assert int(np.abs(np.asarray(prev_im, dtype=np.int16) - np.asarray(exp_im, dtype=np.int16)).max()) == 0

    # Deterministic multi-cluster scatter SVG exercising micro_* pattern emission and G6 invariance
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    palette_init = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
    t = np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False)
    for idx, col in enumerate(palette_init):
        ang = t + idx * 0.25
        cx, cy = 2.0 * np.cos(t[idx]), 2.0 * np.sin(t[idx])
        ax.scatter(cx + 0.35 * np.cos(ang), cy + 0.35 * np.sin(ang), s=48, color=col, label=f"Cluster_{idx + 1}")
    ax.legend(ncol=2, fontsize=8)
    buf_svg = io.BytesIO()
    fig.savefig(buf_svg, format="svg")
    plt.close(fig)

    sc_svg = parse_svg_scene(buf_svg.getvalue(), "clusters.svg", "clusters")
    svg_fills = [gid for gid, cg in sc_svg.color_groups.items() if cg.role == "fill"]
    assert len(svg_fills) >= 5
    svg_pats = {gid: micro_names[i % len(micro_names)] for i, gid in enumerate(svg_fills)}
    gh_svg = {gid: cg.original_hex for gid, cg in sc_svg.color_groups.items()}
    out_svg, aud_svg = export_recolored_svg(sc_svg, gh_svg, {}, group_pattern_map=svg_pats)
    assert aud_svg["g6_geometry_identical"] is True
    assert b"data-danqing-pattern" in out_svg
    prev_svg_png = render_svg_preview_png(sc_svg, gh_svg, {}, group_pattern_map=svg_pats)
    assert len(prev_svg_png) > 1000


def test_theorem4b_joint_subscale_agrimmer() -> None:
    # Deterministic 4-item Likert subscale across n=12 subjects per arm: mean=2.77±0.36 & 3.23±0.23
    arm_cells = [("2.77", "0.36", 12), ("3.23", "0.23", 12)]
    k_inferred = infer_joint_subscale_k(arm_cells, max_k=8)
    assert k_inferred == 4

    # Hard-infeasible SD for integer scores at n=5 across all candidate k in [2..8]
    assert infer_joint_subscale_k([("2.00", "0.21", 5), ("3.00", "0.21", 5)], max_k=8) is None

    res = audit_source_free_published_table(
        ["Domain", "Control (n=12)", "Treated (n=12)"],
        [
            ["Anxiety subscale score", "2.77 ± 0.36", "3.23 ± 0.23"],
            ["Hard infeasible (n=5) score", "2.00 ± 0.21", "3.00 ± 0.21"],
        ],
    )
    assert res["agrimmer_checked"] == 4
    assert res["agrimmer_subscale_rationalized_count"] == 2
    assert res["agrimmer_hard_infeasible_all_k"] == 2
    assert res["source_free_clean"] is False


def test_jpeg420_white_scalebar_fluorescence_o7() -> None:
    h, w = 160, 160
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    red_emitter = 0.88 * np.exp(-((xx + 0.15) ** 2 + (yy + 0.10) ** 2) / 0.12)
    green_emitter = 0.84 * np.exp(-((xx - 0.12) ** 2 + (yy - 0.08) ** 2) / 0.12)

    # Pure 2-ch darkfield fluorescence + crisp burned-in white scalebar (< 3% pixels)
    img_2ch = np.stack([red_emitter, green_emitter, np.zeros_like(red_emitter)], axis=-1)
    img_2ch_sb = img_2ch.copy()
    img_2ch_sb[138:143, 105:148, :] = 1.0

    buf_jpg = io.BytesIO()
    Image.fromarray(np.clip(np.round(img_2ch_sb * 255.0), 0, 255).astype(np.uint8)).save(
        buf_jpg, format="JPEG", quality=75, subsampling="4:2:0"
    )
    dec_2ch_jpg = np.asarray(Image.open(io.BytesIO(buf_jpg.getvalue())).convert("RGB"), dtype=np.float64) / 255.0
    chk_2ch = check_fl_identifiability(dec_2ch_jpg)
    assert chk_2ch["identifiable"] is True

    # 3-channel control with genuine DAPI nuclear blue stain under identical JPEG 4:2:0 Q=75 must remain locked
    blue_dapi = 0.80 * np.exp(-((xx + 0.10) ** 2 + (yy - 0.45) ** 2) / 0.05)
    img_3ch = np.stack([red_emitter, green_emitter, blue_dapi], axis=-1)
    buf_3ch = io.BytesIO()
    Image.fromarray(np.clip(np.round(img_3ch * 255.0), 0, 255).astype(np.uint8)).save(
        buf_3ch, format="JPEG", quality=75, subsampling="4:2:0"
    )
    dec_3ch_jpg = np.asarray(Image.open(io.BytesIO(buf_3ch.getvalue())).convert("RGB"), dtype=np.float64) / 255.0
    chk_3ch = check_fl_identifiability(dec_3ch_jpg)
    assert chk_3ch["identifiable"] is False

    # O7 Colocalization Exactness under apply_bijective_fluorescence_lut
    remapped = apply_bijective_fluorescence_lut(img_2ch)
    o7 = verify_fluorescence_colocalization_oracle(img_2ch, remapped)
    assert o7["colocalization_exact"] is True
    assert float(o7["pearson_abs_drift"]) < 1e-6
    assert float(o7["manders_m1_drift"]) < 1e-6
    assert float(o7["manders_m2_drift"]) < 1e-6
    assert float(o7["deutan_pole_de00_after"]) > float(o7["deutan_pole_de00_before"]) + 20.0


def test_latex_and_jats_cross_modal_forensics(tmp_path: Path) -> None:
    tex_tbl = r"""
\begin{table}[htbp]
\caption{Biomarker concentration across treatment arms.}
\begin{tabular}{lrr}
\toprule
Group & N & Mean $\pm$ SD \\
\midrule
Vehicle & 6 & 10.00 $\pm$ 1.20 \\
DrugA & 6 & 20.00 $\pm$ 1.50 \\
\bottomrule
\end{tabular}
\end{table}
"""
    hdrs, rows, cap = parse_latex_tabular_to_grid(tex_tbl)
    assert hdrs == ["Group", "N", "Mean +/- SD"] or hdrs == ["Group", "N", "Mean ± SD"]
    assert len(rows) == 2 and "Biomarker" in cap

    jats_xml = b"""
<article><body><sec><title>Results</title></sec></body><back>
<table-wrap id="T1">
  <caption><p>Serum ALT levels across cohorts.</p></caption>
  <table><thead><tr><th>Cohort</th><th>N</th><th>Mean</th></tr></thead>
  <tbody><tr><td>Control</td><td>8</td><td>12.50</td></tr></tbody></table>
</table-wrap>
</back></article>
"""
    parsed_jats = parse_jats_xml_tables(jats_xml)
    assert len(parsed_jats) == 1
    assert parsed_jats[0]["table_id"] == "T1" and parsed_jats[0]["body"][0] == ["Control", "8", "12.50"]

    # Build paired LaTeX bundle + vector PDF bar chart
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.bar([0, 1], [10.0, 20.0], width=0.5, color=["#5B7FA6", "#C85A53"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Vehicle", "DrugA"])
    ax.set_ylim(0, 28)
    ax.set_ylabel("Concentration")
    fig_p = tmp_path / "fig_bars.pdf"
    fig.savefig(fig_p, format="pdf")
    plt.close(fig)

    (tmp_path / "paper.tex").write_text(
        r"""\documentclass{article}
\begin{document}
\begin{figure}[htbp]
\includegraphics[width=\textwidth]{fig_bars.pdf}
\caption{Serum biomarker concentration across Vehicle and DrugA arms.}
\end{figure}
"""
        + tex_tbl
        + "\n\\end{document}\n",
        encoding="utf-8",
    )

    pairs = extract_manuscript_figure_table_pairs(tmp_path)
    assert len(pairs) == 1
    pr = pairs[0]
    cm_clean = audit_cross_modal_bundle(pr["figure_bytes"], pr["figure_name"], pr["headers"], pr["body"], pr["caption_text"])
    assert cm_clean["cross_modal_clean"] is True
    assert cm_clean["n_checks_executed"] >= 2

    # Inject a quantitative CM2 discrepancy (report DrugA = 8.0 instead of 20.0)
    bad_rows = [pr["body"][0], ["DrugA", "6", "8.00 ± 1.50"]]
    cm_bad = audit_cross_modal_bundle(pr["figure_bytes"], pr["figure_name"], pr["headers"], bad_rows, pr["caption_text"])
    assert cm_bad["cross_modal_clean"] is False
    assert any(c["rule"] == "CM2" for c in cm_bad["contradictions"])

    # Guard against 1-character substring collision ("r" matching "Oracle")
    guard_res = audit_cross_modal_bundle(
        pr["figure_bytes"],
        pr["figure_name"],
        ["Metric", "Oracle", "Value"],
        [["r", "99.0", "1.0"]],
        "",
    )
    assert guard_res["n_checks_executed"] == 0

    # Multi-panel regression: Panel a (Vehicle=10, DrugA=20 on 0..28) + Panel b (unrelated line on 0..5) + Panel c (Alpha=3, Beta=4 on 0..6)
    fig_mp, axes_mp = plt.subplots(1, 3, figsize=(10.4, 3.6))
    axes_mp[0].bar([0, 1], [10.0, 20.0], width=0.5, color=["#5B7FA6", "#C85A53"])
    axes_mp[0].set_xticks([0, 1])
    axes_mp[0].set_xticklabels(["Vehicle", "DrugA"])
    axes_mp[0].set_ylim(0, 28)
    axes_mp[1].plot([1, 2, 3, 4], [1.0, 2.2, 3.4, 4.5], "-o", color="#5FA292")
    axes_mp[1].set_ylim(0, 5.5)
    axes_mp[2].bar([0, 1], [3.0, 4.2], width=0.5, color=["#8F72B5", "#E09F5A"])
    axes_mp[2].set_xticks([0, 1])
    axes_mp[2].set_xticklabels(["Alpha", "Beta"])
    axes_mp[2].set_ylim(0, 6)
    fig_mp.tight_layout()
    buf_mp = io.BytesIO()
    fig_mp.savefig(buf_mp, format="pdf")
    plt.close(fig_mp)

    mp_clean = audit_cross_modal_bundle(buf_mp.getvalue(), "multipanel.pdf", hdrs, rows, "")
    assert mp_clean["cross_modal_clean"] is True
    assert mp_clean["n_checks_executed"] == 2
    mp_bad = audit_cross_modal_bundle(buf_mp.getvalue(), "multipanel.pdf", hdrs, bad_rows, "")
    assert mp_bad["cross_modal_clean"] is False
    assert any(c["rule"] == "CM2" for c in mp_bad["contradictions"])


def test_danqing_mpl_and_r_hook(tmp_path: Path) -> None:
    rc = dqmpl.get_rcparams(preset="cns_clean", column="single", min_font_pt=6.5)
    assert rc["savefig.facecolor"] == "#FFFFFF"
    assert rc["pdf.fonttype"] == 42
    assert rc["axes.edgecolor"] == "#000000"
    assert rc["xtick.labelsize"] >= 6.5

    applied = dqmpl.use(preset="okabe_ito", column="double", min_font_pt=7.0)
    assert matplotlib.rcParams["pdf.fonttype"] == 42
    assert applied["figure.figsize"][0] > 7.0

    hook_p = tmp_path / "danqing_hook.R"
    r_code = dqmpl.export_r_ggplot_hook(hook_p, preset="cns_clean")
    assert hook_p.is_file()
    assert "theme_danqing_cns" in r_code and "scale_color_danqing" in r_code and "scale_fill_danqing" in r_code


def test_manuscript_gatekeeper_passes_m1_to_m5_cli_and_portable_cert(tmp_path: Path) -> None:
    ms_dir = tmp_path / "mini_ms"
    ms_dir.mkdir()

    # Figure 1: Vehicle=#5B7FA6, DrugX=#C85A53 with tiny font text crashed by width=0.25\textwidth
    fig1, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.bar([0, 1], [10.0, 22.0], color=["#5B7FA6", "#C85A53"])
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Vehicle", "DrugX"], fontsize=8)
    ax1.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, facecolor="#5B7FA6", label="Vehicle"),
            plt.Rectangle((0, 0), 1, 1, facecolor="#C85A53", label="DrugX"),
        ]
    )
    fig1.savefig(ms_dir / "fig1.pdf", format="pdf")
    plt.close(fig1)

    # Figure 2: SAME label "DrugX" drifts sharply to blue/ochre (#1F77B4 / #E09F5A)
    fig2, ax2 = plt.subplots(figsize=(7.5, 4.5))
    ax2.bar([0, 1], [12.0, 25.0], color=["#5B7FA6", "#2CA02C"])
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Vehicle", "DrugX"], fontsize=10)
    ax2.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, facecolor="#5B7FA6", label="Vehicle"),
            plt.Rectangle((0, 0), 1, 1, facecolor="#2CA02C", label="DrugX"),
        ]
    )
    fig2.savefig(ms_dir / "fig2.pdf", format="pdf")
    plt.close(fig2)

    (ms_dir / "paper.tex").write_text(
        r"""\documentclass{article}
\begin{document}
\begin{figure}[htbp]
\includegraphics[width=0.25\textwidth]{fig1.pdf}
\caption{Cohort response in Fig 1.}
\end{figure}
\begin{figure}[htbp]
\includegraphics[width=\textwidth]{fig2.pdf}
\caption{Cohort response in Fig 2.}
\end{figure}
\end{document}
""",
        encoding="utf-8",
    )

    out_audit = ms_dir / "audit_out"
    res = audit_manuscript_bundle(ms_dir, output_dir=out_audit, compile_fixes=False)
    assert res["pass_m1_cross_figure_homology"]["passed"] is False
    assert "drugx" in res["pass_m1_cross_figure_homology"]["shared_entity_labels"]
    assert res["pass_m2_typography"]["passed"] is False
    assert res["pass_m2_typography"]["collapsed_count"] >= 1
    assert "fig1.pdf" in res["pass_m2_typography"]["patch_text"]

    html_p = Path(res["referee_report_html_path"])
    cert_p = Path(res["passport_certificate_path"])
    summary_p = out_audit / "manuscript_audit_summary.json"
    assert html_p.is_file() and cert_p.is_file() and summary_p.is_file()
    assert "/Users/" not in cert_p.read_text("utf-8")
    assert "/Users/" not in summary_p.read_text("utf-8")

    ver_passport = verify_fidelity_certificate(json.loads(cert_p.read_text("utf-8")), base_dir=out_audit, check_files=True)
    # Failing M1/M2 manuscript keeps valid signature & file hashes while reporting all_gates_passed=False
    assert ver_passport["signature_valid"] is True and ver_passport["files_verified"] is True and ver_passport["all_gates_passed"] is False

    # Harmonize cross-figure palette drift cleanly with compile_fixes=True
    out_comp = ms_dir / "compiled_out"
    rc_comp = cli_main(["compile-manuscript", str(ms_dir), "-o", str(out_comp)])
    assert rc_comp == 0
    comp_summary = json.loads((out_comp / "manuscript_audit_summary.json").read_text("utf-8"))
    assert comp_summary["pass_m1_cross_figure_homology"]["passed"] is True
    assert (out_comp / "compiled_figures" / "fig1.pdf").is_file()
    ver_comp = verify_fidelity_certificate(
        json.loads((out_comp / "manuscript_passport.cert.json").read_text("utf-8")),
        base_dir=out_comp,
        check_files=True,
    )
    assert ver_comp["signature_valid"] is True and ver_comp["files_verified"] is True

    # Build a clean compliant bundle and verify CLI audit-manuscript --fail-on-anomaly + verify-cert both return 0
    clean_dir = tmp_path / "clean_ms"
    clean_dir.mkdir()
    fig_ok, ax_ok = plt.subplots(figsize=(6.0, 4.0))
    ax_ok.bar([0, 1], [6.0, 14.0], color=["#163554", "#C85A53"])
    ax_ok.set_xticks([0, 1])
    ax_ok.set_xticklabels(["Ctrl", "Tx"], fontsize=10)
    fig_ok.savefig(clean_dir / "fig_ok.pdf", format="pdf")
    plt.close(fig_ok)
    (clean_dir / "main.tex").write_text(
        r"\documentclass{article}\begin{document}\begin{figure}\includegraphics[width=\textwidth]{fig_ok.pdf}\caption{Clean.}\end{figure}\end{document}" + "\n",
        encoding="utf-8",
    )
    clean_out = clean_dir / "self_audit"
    assert cli_main(["audit-manuscript", str(clean_dir), "-o", str(clean_out), "--fail-on-anomaly"]) == 0
    assert cli_main(["verify-cert", str(clean_out / "manuscript_passport.cert.json")]) == 0


def test_fastapi_v4_manuscript_and_psychophysics_routes() -> None:
    from web.backend.app import app

    client = TestClient(app)

    # 1. POST /api/v2/manuscript/audit with in-memory zipped mini LaTeX bundle (distinguishable colors + readable ticks)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.bar([0, 1], [5.0, 11.0], color=["#163554", "#E09F5A"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Ctrl", "Tx"], fontsize=10)
    buf_fig = io.BytesIO()
    fig.savefig(buf_fig, format="pdf")
    plt.close(fig)

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("fig_a.pdf", buf_fig.getvalue())
        zf.writestr(
            "main.tex",
            r"""\documentclass{article}
\begin{document}
\begin{figure}\includegraphics[width=\textwidth]{fig_a.pdf}\caption{Arm counts.}\end{figure}
\end{document}
""",
        )

    r_aud = client.post(
        "/api/v2/manuscript/audit",
        files={"file": ("bundle.zip", zbuf.getvalue(), "application/zip")},
        data={"compile_fixes": "true", "palette_id": "cns_harmony_lineage"},
    )
    assert r_aud.status_code == 200
    j_aud = r_aud.json()
    assert "report" in j_aud and "referee_report_html" in j_aud and "passport_certificate" in j_aud
    assert j_aud["report"]["pass_m3_figures"]["passed"] is True

    # 2. GET /api/v2/psychophysics/trials & POST /api/v2/psychophysics/evaluate
    stim_key = REPO_ROOT / "paper" / "results" / "human_study_stimuli" / "stimuli_decoding_key.csv"
    r_tr = client.get("/api/v2/psychophysics/trials")
    if stim_key.is_file():
        assert r_tr.status_code == 200
        trials = r_tr.json()["trials"]
        assert len(trials) == 25
        assert "blinded_order" not in json.dumps(trials)

        sample_resp = {tr["trial_id"]: "A" for tr in trials[:4]}
        r_ev = client.post("/api/v2/psychophysics/evaluate", json={"responses": sample_resp})
        assert r_ev.status_code == 200
        j_ev = r_ev.json()
        assert j_ev["n_answered"] == 4
        assert 0.0 <= float(j_ev["exact_binomial_p"]) <= 1.0
    else:
        assert r_tr.status_code == 404
