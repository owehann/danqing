"""Comprehensive v3.0 Abyssal Foundations test suite.

Covers all 6 Danqing v3.0 frontiers + FastAPI Web Studio v3 routes:
  1. Fiber-Bundle Product Capacity (/DqPT* PDF & SVG <pattern>, G6 invariance, APCA >= 45 across K).
  2. Retinal Spatial-Frequency castleCSF, Porter-Duff Alpha Anti-Illusion, Polarity, and Schloss Affinity.
  3. Rank-2 Bijective Fluorescence Theorem + External Oracle O7 (Pearson r & Manders M1/M2 exact invariance).
  4. Analytic-GRIMMER Variance Parity & Bhatia-Davis Bounded Variance Checks.
  5. Cross-Modal Figure-Table-Text Triangulation Forensics (CM1, CM2, CM3 on PDF and SVG).
  6. FastAPI Web Studio endpoints (`set_fluorescence_lut`, patterned preview/export, `/api/v2/tables/cross-modal-audit`).
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pikepdf
import pytest
import resvg_py
from fastapi.testclient import TestClient
from PIL import Image

from danqing.color_science import (
    apca_contrast,
    ciede2000_matrix,
    compute_semantic_color_affinity,
    evaluate_alpha_anti_illusion,
    evaluate_figure_ground_polarity,
    hex_to_srgb01,
    porter_duff_over_srgb,
    retinal_csf_ciede2000_matrix,
)
from danqing.cross_modal_forensics import audit_cross_modal_bundle
from danqing.evidence_shield import (
    apply_bijective_fluorescence_lut,
    test_fluorescence_bijective_identifiability as check_fl_identifiability,
)
from danqing.external_oracles import verify_fluorescence_colocalization_oracle
from danqing.pdf_engine import _decode_pdf_image_rgb01, export_recolored_pdf, parse_pdf_scene, render_preview_png
from danqing.solver import solve_scene_colors_v2_manifold
from danqing.svg_engine import export_recolored_svg, parse_svg_scene, render_svg_preview_png
from danqing.table_gates import (
    audit_source_free_published_table,
    check_agrimmer_sd_granularity,
    check_bhatia_davis_bound,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_retinal_csf_alpha_polarity_and_semantic_affinity() -> None:
    red_blue = np.array([[0.85, 0.22, 0.22], [0.22, 0.45, 0.85]], dtype=np.float64)
    d_swatch = float(retinal_csf_ciede2000_matrix(red_blue, mark_mm_a=np.array([6.0, 6.0]))[0, 1])
    d_hairline = float(retinal_csf_ciede2000_matrix(red_blue, mark_mm_a=np.array([0.30, 0.30]))[0, 1])
    assert d_hairline < d_swatch * 0.88

    # Porter-Duff alpha overlap false-category illusion detection
    c_tri = np.array([[0.80, 0.20, 0.20], [0.20, 0.30, 0.85], [0.75, 0.65, 0.78]], dtype=np.float64)
    ov_res = evaluate_alpha_anti_illusion(c_tri, np.array([0.45, 0.45, 1.0]), illusion_de_threshold=20.0)
    assert ov_res["n_translucent"] == 2
    assert ov_res["n_false_category_illusions"] >= 1

    # White-paper Dark-is-More polarity check
    bad_ramp = np.stack([hex_to_srgb01("#163554"), hex_to_srgb01("#68B0AB"), hex_to_srgb01("#F2F6F7")], axis=0)
    good_ramp = bad_ramp[::-1]
    assert evaluate_figure_ground_polarity(bad_ramp, bg_lstar=100.0)["aligned"] is False
    assert evaluate_figure_ground_polarity(good_ramp, bg_lstar=100.0)["aligned"] is True

    # Schloss semantic affinity
    cands = np.stack([hex_to_srgb01("#C85A53"), hex_to_srgb01("#4E79A7"), hex_to_srgb01("#5FA292")], axis=0)
    aff_cd8 = compute_semantic_color_affinity("CD8_T_cell", cands)
    aff_ctrl = compute_semantic_color_affinity("Control_Veh", cands)
    assert float(aff_cd8.max()) >= 0.0
    assert aff_ctrl.shape == (3,)


def test_fiber_bundle_pdf_and_svg_patterns_preview_equals_export() -> None:
    p_bar = REPO_ROOT / "bench" / "corpus" / "c05_mpl_grouped_bar.pdf"
    sc_bar = parse_pdf_scene(p_bar.read_bytes(), p_bar.name, p_bar.stem, 0)
    area_gids = [gid for gid, cg in sc_bar.color_groups.items() if cg.role == "fill" and cg.mark_kind == "area"]
    assert area_gids
    pat_map = {gid: ["diag_pos", "diag_neg", "cross", "horiz"][i % 4] for i, gid in enumerate(area_gids)}
    gh_bar = {gid: cg.original_hex for gid, cg in sc_bar.color_groups.items()}
    prev_png = render_preview_png(sc_bar, gh_bar, {}, scale=1.5, group_pattern_map=pat_map)
    exp_pdf, aud = export_recolored_pdf(sc_bar, gh_bar, {}, verify=True, group_pattern_map=pat_map)
    assert aud["g6_geometry_identical"] is True
    assert b"/DqPT" in exp_pdf

    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(exp_pdf)
    exp_bmp = doc[0].render(scale=1.5).to_pil().convert("RGB")
    doc.close()
    prev_im = Image.open(io.BytesIO(prev_png)).convert("RGB")
    assert int(np.abs(np.asarray(exp_bmp, dtype=int) - np.asarray(prev_im, dtype=int)).max()) == 0

    svg_p = REPO_ROOT / "bench" / "layout_panels" / "P06_HCV_AST_GroupedBar.svg"
    sc_svg = parse_svg_scene(svg_p.read_bytes(), svg_p.name, svg_p.stem)
    svg_gids = [gid for gid, cg in sc_svg.color_groups.items() if cg.role == "fill"]
    svg_pat = {gid: ["diag_pos", "cross"][i % 2] for i, gid in enumerate(svg_gids)}
    gh_svg = {gid: cg.original_hex for gid, cg in sc_svg.color_groups.items()}
    exp_svg, aud_svg = export_recolored_svg(sc_svg, gh_svg, {}, group_pattern_map=svg_pat)
    assert aud_svg["g6_geometry_identical"] is True
    assert b"data-danqing-pattern" in exp_svg
    png_exp = resvg_py.svg_to_bytes(svg_string=exp_svg.decode("utf-8"))
    png_prev = render_svg_preview_png(sc_svg, gh_svg, {}, group_pattern_map=svg_pat)
    assert len(png_exp) > 1000 and len(png_prev) > 1000

    # Verify super-critical APCA >= 45 strict enforcement
    c16 = REPO_ROOT / "bench" / "corpus" / "c09_mpl_umap_22clusters.pdf"
    sc16 = parse_pdf_scene(c16.read_bytes(), c16.name, c16.stem, 0)
    sr16 = solve_scene_colors_v2_manifold(sc16, style_id="cns_harmony_lineage")
    assert float(sr16.diagnostics["g3_apca_min_lc"]) >= 45.0


def test_rank2_fluorescence_theorem_and_oracle_o7() -> None:
    p_c03 = REPO_ROOT / "bench" / "corpus" / "c03_composite_wb_he_if_diverging.pdf"
    sc = parse_pdf_scene(p_c03.read_bytes(), p_c03.name, p_c03.stem, 0)
    sr = solve_scene_colors_v2_manifold(sc, style_id="cns_harmony_lineage")

    out_pdf, aud = export_recolored_pdf(
        sc,
        sr.group_hex,
        sr.scale_stops,
        verify=True,
        allow_fluorescence_safe_lut=True,
    )
    assert aud["g0_evidence_bit_identical"] is True
    assert aud["g6_geometry_identical"] is True
    assert aud["remapped_fluorescence_xobjects"] == ["/ImIF"]
    locked_names = {d["xobject"] for d in aud["g0_locked_objects"]}
    assert "/ImWB" in locked_names and "/ImHE" in locked_names

    with pikepdf.open(io.BytesIO(p_c03.read_bytes())) as d0, pikepdf.open(io.BytesIO(out_pdf)) as d1:
        rgb0 = _decode_pdf_image_rgb01(d0.pages[0].Resources.XObject["/ImIF"])
        rgb1 = _decode_pdf_image_rgb01(d1.pages[0].Resources.XObject["/ImIF"])
        assert rgb0 is not None and rgb1 is not None
        o7 = verify_fluorescence_colocalization_oracle(rgb0, rgb1)
        assert o7["colocalization_exact"] is True
        assert o7["pearson_abs_drift"] < 1e-6
        assert o7["manders_m1_drift"] < 1e-6
        assert o7["manders_m2_drift"] < 1e-6
        assert o7["deutan_pole_de00_after"] > o7["deutan_pole_de00_before"] + 25.0

    # Strict rejection on 3-channel RGB (DAPI + Red + Green)
    nat_pdf = REPO_ROOT / "paper" / "corpus" / "raw" / "life_medicine" / "life_medicine__natcomm__s41467-024-45766-2.pdf"
    if nat_pdf.is_file():
        with pikepdf.open(nat_pdf) as d_nat:
            rgb_3ch = _decode_pdf_image_rgb01(d_nat.pages[3].Resources.XObject["/Im4"])
            assert rgb_3ch is not None
            chk = check_fl_identifiability(rgb_3ch)
            assert chk["identifiable"] is False


def test_agrimmer_and_bhatia_davis_table_gates() -> None:
    assert check_agrimmer_sd_granularity("3.00", "1.58", 5)["consistent"] is True
    assert check_agrimmer_sd_granularity("3.00", "1.59", 5)["consistent"] is False
    assert check_agrimmer_sd_granularity("1.67", "0.50", 6)["consistent"] is False

    assert check_bhatia_davis_bound(80.0, 35.0, 0.0, 100.0, n_sample=20)["consistent"] is True
    assert check_bhatia_davis_bound(80.0, 48.0, 0.0, 100.0, n_sample=20)["consistent"] is False

    tbl = audit_source_free_published_table(
        ["Endpoint", "Value (n=10, Mean ± SD)"],
        [
            ["Likert score", "3.10 ± 0.89"],
            ["Response rate (%)", "80.00 ± 48.00%"],
        ],
    )
    assert tbl["agrimmer_checked"] == 1
    assert len(tbl["agrimmer_inconsistencies"]) == 1
    assert tbl["bhatia_davis_checked"] == 1
    assert len(tbl["bhatia_davis_inconsistencies"]) == 1
    assert tbl["source_free_clean"] is False


def test_cross_modal_bundle_pdf_svg_and_web_api() -> None:
    g1 = np.array([10, 12, 11, 13, 9, 10, 12, 11], dtype=float)
    g2 = np.array([22, 24, 25, 21, 23, 26, 24, 25], dtype=float)
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.bar([0, 1], [g1.mean(), g2.mean()], width=0.5, color=["#5B7FA6", "#C85A53"])
    ax.scatter(np.full(len(g1), 0.0), g1, s=18, color="#111111")
    ax.scatter(np.full(len(g2), 1.0), g2, s=18, color="#111111")
    ax.plot([0, 0, 1, 1], [28.0, 29.2, 29.2, 28.0], color="#000000", lw=1.0)
    ax.text(0.5, 29.6, "***", ha="center", va="bottom", fontsize=11)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Control", "Treated"])
    ax.set_ylim(0, 35)
    buf_pdf = io.BytesIO()
    fig.savefig(buf_pdf, format="pdf")
    buf_svg = io.BytesIO()
    fig.savefig(buf_svg, format="svg")
    plt.close(fig)

    hdrs = ["Group", "N", "Mean ± SD", "P-value"]
    clean_rows = [
        ["Control", "8", f"{g1.mean():.2f} ± {g1.std(ddof=1):.2f}", "1.000"],
        ["Treated", "8", f"{g2.mean():.2f} ± {g2.std(ddof=1):.2f}", "<0.0001"],
    ]
    bad_rows = [
        ["Control", "12", f"{g1.mean():.2f} ± {g1.std(ddof=1):.2f}", "1.000"],
        ["Treated", "8", "14.00 ± 2.00", "0.210"],
    ]
    cm_pdf_ok = audit_cross_modal_bundle(buf_pdf.getvalue(), "chart.pdf", hdrs, clean_rows, "Control vs Treated: P = 0.0001")
    cm_svg_ok = audit_cross_modal_bundle(buf_svg.getvalue(), "chart.svg", hdrs, clean_rows, "Control vs Treated: P = 0.0001")
    assert cm_pdf_ok["cross_modal_clean"] is True and cm_pdf_ok["n_checks_executed"] == 5
    assert cm_svg_ok["cross_modal_clean"] is True and cm_svg_ok["n_checks_executed"] == 5

    cm_bad = audit_cross_modal_bundle(buf_pdf.getvalue(), "chart.pdf", hdrs, bad_rows, "Control vs Treated: P = 0.210")
    assert cm_bad["cross_modal_clean"] is False
    assert {c["rule"] for c in cm_bad["contradictions"]} == {"CM1", "CM2", "CM3"}

    # Web Studio v3 FastAPI TestClient verification
    from web.backend.app import app

    client = TestClient(app)
    r_cm = client.post(
        "/api/v2/tables/cross-modal-audit",
        files={"figure_file": ("chart.pdf", buf_pdf.getvalue(), "application/pdf")},
        data={
            "headers_json": json.dumps(hdrs),
            "body_json": json.dumps(bad_rows),
            "caption_text": "Control vs Treated: P = 0.210",
        },
    )
    assert r_cm.status_code == 200
    assert r_cm.json()["cross_modal"]["n_contradictions"] == 3

    p_c03 = REPO_ROOT / "bench" / "corpus" / "c03_composite_wb_he_if_diverging.pdf"
    r_up = client.post("/api/v2/figures?sync=true", files={"file": ("c03.pdf", p_c03.read_bytes(), "application/pdf")})
    assert r_up.status_code == 200
    fig_id = r_up.json()["figure_id"]
    r_fl = client.patch(
        f"/api/v2/figures/{fig_id}/state",
        json={"action": "set_fluorescence_lut", "allow_fluorescence_lut": True},
    )
    assert r_fl.status_code == 200
    assert r_fl.json()["allow_fluorescence_lut"] is True
    r_chk = client.post(f"/api/v2/figures/{fig_id}/export/verify", json={"format": "pdf"})
    assert r_chk.status_code == 200
    assert r_chk.json()["checks"]["remapped_fluorescence_xobjects"] == ["/ImIF"]
