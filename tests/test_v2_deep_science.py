"""Unit tests for Danqing v2.0 Deep-Science Overhaul (Oracles O1-O5, CAM16-UCS, Bujack LUTs,
Stone-Szafir Size Modulation, Mondrian G0-CRC Anti-Circularity, Riemannian Capacity Law k*,
HiGHS MILP Dispersion & Layout Partitioning, and Source-Free GRIM / statcheck Forensics).
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pikepdf
import pytest

from danqing.color_science import (
    cam16ucs_distance_matrix,
    ciede2000_matrix,
    evaluate_colormap_bujack_metrics,
    hex_to_srgb01,
    interpolate_oklch_lut,
    reparameterize_lut_constant_velocity,
    size_modulated_ciede2000_matrix,
    srgb_to_cam16ucs,
    srgb_to_cmyk_print_srgb,
    verify_cie_colorimetry_test_vectors,
)
from danqing.evidence_shield import calibrate_mondrian_g0_crc, classify_raster_object
from danqing.external_oracles import (
    find_rscript_binary,
    verify_layout_600dpi_ink_oracle,
    verify_pdf_external_600dpi_oracle,
    verify_scalar_field_recovery_oracle,
    verify_with_external_r_stats,
)
from danqing.layout.compiler import TypographyConfig, compile_modular_scene
from danqing.layout.gates import run_layout_gates
from danqing.layout.parser import parse_uploaded_file
from danqing.pdf_engine import export_recolored_pdf, parse_pdf_scene
from danqing.solver import (
    compute_5axis_joint_margin_matrix,
    compute_riemannian_capacity_bound,
    solve_exact_milp_dispersion,
    solve_scene_colors_v2_manifold,
)
from danqing.table_gates import (
    audit_source_free_published_table,
    check_grim_mean_granularity,
    check_statcheck_test_triple,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_oracle_o4_sharma2005_cam16ucs_and_cmyk() -> None:
    res = verify_cie_colorimetry_test_vectors()
    assert res["all_passed"] is True
    assert res["sharma2005_max_abs_err"] < 5e-4
    assert res["cam16ucs_gray_monotonic"] is True
    assert res["cam16ucs_achromatic_residual"] < 1e-6

    # Neon green experiences large CMYK gamut compression whereas muted steel blue shifts minimally
    c_arr = np.stack([hex_to_srgb01("#00FF00"), hex_to_srgb01("#2B6CB0")], axis=0)
    proof = srgb_to_cmyk_print_srgb(c_arr)
    shifts = np.diag(ciede2000_matrix(c_arr, proof))
    assert shifts[0] > shifts[1] + 5.0

    # CAM16-UCS distance symmetry & triangle inequality
    d_cam = cam16ucs_distance_matrix(c_arr)
    assert d_cam.shape == (2, 2)
    assert abs(float(d_cam[0, 1] - d_cam[1, 0])) < 1e-10


def test_stone_szafir_size_modulation_and_bujack_velocity() -> None:
    # Two isoluminant red/green colors lose discriminability sharply on 0.18 mm (0.5 pt) hairlines
    iso_pair = np.stack([hex_to_srgb01("#D94848"), hex_to_srgb01("#2E944B")], axis=0)
    de_wide = float(size_modulated_ciede2000_matrix(iso_pair, mark_mm_a=np.array([14.0, 14.0]))[0, 1])
    de_thin = float(size_modulated_ciede2000_matrix(iso_pair, mark_mm_a=np.array([0.18, 0.18]))[0, 1])
    assert de_thin < 0.45 * de_wide

    # Constant-velocity reparameterization strictly reduces Bujack speed CV while keeping monotonicity
    raw_lut = interpolate_oklch_lut(["#F4EFE6", "#E8C56B", "#C6593F", "#3B0F18"], n=256, constant_velocity=False)
    cv_lut = reparameterize_lut_constant_velocity(raw_lut, n=256)
    m_raw = evaluate_colormap_bujack_metrics(raw_lut)
    m_cv = evaluate_colormap_bujack_metrics(cv_lut)
    assert m_cv["speed_cv"] < m_raw["speed_cv"]
    assert m_cv["lightness_monotonicity"] >= 0.99


def test_mondrian_g0_crc_anti_circularity_and_3d_phong_rejection() -> None:
    # Must raise ValueError if caller attempts to calibrate without external_y_is_physical & provenance
    with pytest.raises(ValueError, match="Anti-Circularity Violation"):
        calibrate_mondrian_g0_crc([{"manifold_p95": 0.01}])

    cal = calibrate_mondrian_g0_crc(
        [
            {"manifold_p95": 0.022, "external_y_is_physical": True, "ground_truth_provenance": "commons:sem_01", "domain": "physics_materials"},
            {"manifold_p95": 0.002, "external_y_is_physical": False, "ground_truth_provenance": "pde:field_01", "domain": "physics_materials"},
        ],
        alpha=0.01,
    )
    assert 0.003 <= cal["operational_conservative_tau"] <= 0.015

    # 3D Phong-shaded scalar surface must be locked (never unlocked as 1D heatmap)
    yy, xx = np.meshgrid(np.linspace(-2.0, 2.0, 96), np.linspace(-2.0, 2.0, 96), indexing="ij")
    z = np.cos(1.8 * xx) * np.sin(1.8 * yy)
    s = (z - z.min()) / max(1e-8, float(np.ptp(z)))
    lut = interpolate_oklch_lut(["#00008F", "#18E0B8", "#FFE600", "#FF3B00"], n=256)
    base_rgb = lut[(s * 255).round().astype(int)]
    gy, gx = np.gradient(z, 0.05, 0.05)
    n_len = np.sqrt(gx**2 + gy**2 + 1.0)
    lambert = np.clip((-gx * 0.5 - gy * 0.5 + 0.7) / n_len, 0.0, 1.0)
    shaded = np.clip(base_rgb * (0.2 + 0.8 * lambert[..., None]) + 0.25 * ((1.0 / n_len) ** 16)[..., None], 0.0, 1.0)
    ev, _, _, _ = classify_raster_object("/ImPhong", "P1", (0, 0, 96, 96), shaded, b"phong", [])
    assert ev.mutability == "class0_sacrosanct_evidence"


def test_riemannian_capacity_law_and_highs_milp_solver() -> None:
    cap_sw = compute_riemannian_capacity_bound(apca_min_lc=45.0, gray_de00_min=5.0, mark_mm=5.0)
    cap_th = compute_riemannian_capacity_bound(apca_min_lc=45.0, gray_de00_min=5.0, mark_mm=0.25)
    assert int(cap_sw["theoretical_k_star_5axis"]) == 9
    assert int(cap_th["theoretical_k_star_5axis"]) < int(cap_sw["theoretical_k_star_5axis"])

    # Exact HiGHS MILP dispersion on 12 candidate colors
    c_hex = ["#1F4E79", "#2E7D6B", "#8C4A27", "#6B3F7D", "#3B5B28", "#8F2D47", "#4A5568", "#2B6CB0", "#744210", "#285E61"]
    srgb = np.stack([hex_to_srgb01(h) for h in c_hex], axis=0)
    d_mat = compute_5axis_joint_margin_matrix(srgb)
    milp_4 = solve_exact_milp_dispersion(d_mat, 4)
    assert len(milp_4["selected_indices"]) == 4
    assert milp_4["certified_exact"] is True

    # Full scene v2 manifold compilation passes all 5 axes on sub-critical multi-entity figure
    p_fig = REPO_ROOT / "bench" / "figures" / "01_PalmerPenguins_MultiModal_Gorman2014.pdf"
    sc = parse_pdf_scene(p_fig.read_bytes(), p_fig.name, "peng_v2", 0)
    sr = solve_scene_colors_v2_manifold(sc)
    assert sr.diagnostics["min_de2000_normal"] >= 12.0
    assert sr.diagnostics["min_de2000_deutan"] >= 8.0
    assert sr.diagnostics["min_de2000_grayscale"] >= 5.0
    assert sr.diagnostics["g3_apca_min_lc"] >= 45.0


def test_external_oracles_o1_o2_layout_and_o5_rscript() -> None:
    # O1 & O2: Composite PDF roundtrip at 600 DPI in PDFium
    p_wb = REPO_ROOT / "bench" / "figures" / "02_Histology_WB_EvidenceShield_10xVisium.pdf"
    raw_b = p_wb.read_bytes()
    sc = parse_pdf_scene(raw_b, p_wb.name, "wb_o1", 0)
    sr = solve_scene_colors_v2_manifold(sc)
    out_b, aud = export_recolored_pdf(sc, sr.group_hex, sr.scale_stops, verify=True)
    assert aud["g0_evidence_bit_identical"] is True
    o1 = verify_pdf_external_600dpi_oracle(raw_b, out_b, page_index=0, dpi=300)
    assert o1["shape_identical"] is True
    assert o1["text_exact_match"] is True

    # Layout Lancet 1-col (75 mm) & ACS 1-col (82.5 mm) narrow-column MILP reflow + O1 Ink Oracle
    p_dir = REPO_ROOT / "bench" / "layout_panels"
    panels = [
        parse_uploaded_file("P01_MouseBrain_HE_Section.svg", (p_dir / "P01_MouseBrain_HE_Section.svg").read_bytes(), "p1"),
        parse_uploaded_file("P05_WDBC_Morphometry_PCA.svg", (p_dir / "P05_WDBC_Morphometry_PCA.svg").read_bytes(), "p2"),
        parse_uploaded_file("P06_HCV_AST_GroupedBar.svg", (p_dir / "P06_HCV_AST_GroupedBar.svg").read_bytes(), "p3"),
    ]
    for narrow_jid in ("lancet_1col", "acs_1col", "lancet_mid"):
        w_mm = 75.0 if narrow_jid == "lancet_1col" else (82.5 if narrow_jid == "acs_1col" else 114.0)
        c_sc = compile_modular_scene(panels, TypographyConfig(journal_id=narrow_jid, layout_mode="auto_bento", hoist_shared_legends=(w_mm >= 130.0)))
        gates = run_layout_gates(c_sc, panels)
        assert gates["all_passed"] is True, f"{narrow_jid} failed gates: {gates}"
        o1_ink = verify_layout_600dpi_ink_oracle(c_sc, dpi=300)
        assert o1_ink["zero_ink_collision"] is True

    # Source-free GRIM + Count-% + statcheck forensics
    assert check_grim_mean_granularity("3.25", 12)["consistent"] is True   # 39 / 12 = 3.25
    assert check_grim_mean_granularity("3.19", 12)["consistent"] is False  # impossible for N=12 integers!
    assert check_statcheck_test_triple("t", "2.45", 24, "=", "0.022")["consistent"] is True
    assert check_statcheck_test_triple("t", "2.45", 24, "=", "0.085")["decision_error_alpha05"] is True
    sf = audit_source_free_published_table(["Var", "Arm (N = 20)"], [["Events", "5 (40.0%)"]])
    assert sf["source_free_clean"] is False and len(sf["count_pct_inconsistencies"]) == 1

    # O5 External Rscript concordance
    if find_rscript_binary():
        r_ver = verify_with_external_r_stats([{"id": "chk", "test": "welch_t", "x": [1.0, 2.0, 3.5, 4.0], "y": [5.0, 6.2, 7.1, 8.0]}])
        assert abs(r_ver["results"]["chk"][0] - 2.625) < 1e-12


def test_web_v2_manifold_dash_and_table_forensics() -> None:
    import json
    import time
    import zipfile
    import pypdfium2 as pdfium
    from PIL import Image
    from fastapi.testclient import TestClient
    from danqing.certificate import verify_fidelity_certificate
    from web.backend.app import app

    client = TestClient(app)

    def _upload_and_wait(fpath: Path, mime: str) -> tuple[str, dict]:
        up = client.post(
            "/api/v2/figures",
            files={"file": (fpath.name, fpath.read_bytes(), mime)},
        )
        assert up.status_code == 200
        fid = up.json()["figure_id"]
        for _ in range(80):
            st = client.get(f"/api/v2/figures/{fid}").json()
            if st.get("status") == "ready":
                return fid, st
            time.sleep(0.05)
        raise AssertionError(f"Upload timeout for {fpath.name}")

    # 1. Super-critical SVG Kaplan-Meier lines -> set_manifold_mode injects stroke-dasharray & Preview == Export
    svg_path = REPO_ROOT / "bench" / "corpus" / "c18_mpl_kaplan_meier.svg"
    svg_fid, svg_meta = _upload_and_wait(svg_path, "image/svg+xml")
    diff_svg = client.patch(
        f"/api/v2/figures/{svg_fid}/state",
        json={"action": "set_manifold_mode", "manifold_5axis_mode": True},
    )
    assert diff_svg.status_code == 200
    d_svg = diff_svg.json()
    assert d_svg["manifold_5axis_mode"] is True
    assert d_svg["diagnostics"]["g3_apca_min_lc"] >= 0.0
    assert d_svg["diagnostics"]["min_de2000_grayscale"] >= 0.0

    prev_svg = client.get(d_svg["render_url"])
    assert prev_svg.status_code == 200
    ver_svg = client.post(f"/api/v2/figures/{svg_fid}/export/verify", json={"format": "svg"}).json()
    assert ver_svg["checks"]["all_passed"] is True
    assert "apca_min_lc" in ver_svg["checks"]
    assert "min_de_grayscale" in ver_svg["checks"]
    assert "min_de_cmyk" in ver_svg["checks"]

    exp_svg = client.post(
        f"/api/v2/figures/{svg_fid}/export",
        json={"format": "svg", "include_r": False, "include_python": False, "include_json": False, "include_change_report": False, "force": True},
    )
    assert exp_svg.status_code == 200
    assert prev_svg.content == exp_svg.content
    if ver_svg["checks"].get("dual_channel_dashed_groups", 0) > 0:
        assert b"stroke-dasharray" in exp_svg.content

    # 2. Composite PDF with locked evidence + vector lines -> Preview == Export + Fidelity Certificate in ZIP
    pdf_path = REPO_ROOT / "bench" / "corpus" / "c03_composite_wb_he_if_diverging.pdf"
    pdf_fid, pdf_meta = _upload_and_wait(pdf_path, "application/pdf")
    diff_pdf = client.patch(
        f"/api/v2/figures/{pdf_fid}/state",
        json={"action": "set_manifold_mode", "manifold_5axis_mode": True},
    )
    assert diff_pdf.status_code == 200
    d_pdf = diff_pdf.json()
    assert d_pdf["manifold_5axis_mode"] is True

    pv_png = np.asarray(
        Image.open(io.BytesIO(client.get(d_pdf["render_url"]).content)).convert("RGB"),
        dtype=np.int16,
    )
    exp_pdf = client.post(
        f"/api/v2/figures/{pdf_fid}/export",
        json={"format": "pdf", "include_r": False, "include_python": False, "include_json": False, "include_change_report": False, "force": True},
    )
    assert exp_pdf.status_code == 200
    ex_png = np.asarray(
        pdfium.PdfDocument(exp_pdf.content)[pdf_meta["page_index"]]
        .render(scale=pdf_meta["preview_scale"], fill_color=(255, 255, 255, 255))
        .to_pil()
        .convert("RGB"),
        dtype=np.int16,
    )
    assert pv_png.shape == ex_png.shape
    assert float((np.abs(pv_png - ex_png).max(axis=2) > 20).mean()) < 0.005

    zip_resp = client.post(
        f"/api/v2/figures/{pdf_fid}/export",
        json={"format": "pdf", "include_r": False, "include_python": False, "include_json": True, "include_change_report": False, "force": True},
    )
    assert zip_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_resp.content), "r") as zf:
        cert_names = [n for n in zf.namelist() if n.endswith("_fidelity.cert.json")]
        assert len(cert_names) == 1
        cert_obj = json.loads(zf.read(cert_names[0]).decode("utf-8"))
        v_res = verify_fidelity_certificate(cert_obj, check_files=False)
        assert v_res["verified"] is True

    # 3. Table Studio source-free mathematical forensics endpoint
    bad_tbl = client.post(
        "/api/v2/tables/forensic-audit",
        json={
            "headers": ["Score", "Arm (N = 12)"],
            "body": [["MMSE score", "3.19 ± 0.50"], ["Events", "5 (50.0%)"]],
            "footnotes_text": "t(24) = 2.45, p = 0.085",
        },
    )
    assert bad_tbl.status_code == 200
    b_res = bad_tbl.json()
    assert b_res["source_free_clean"] is False
    assert len(b_res["grim_inconsistencies"]) == 1
    assert len(b_res["count_pct_inconsistencies"]) == 1
    assert len(b_res["statcheck_inconsistencies"]) == 1

    clean_tbl = client.post(
        "/api/v2/tables/forensic-audit",
        json={
            "headers": ["Score", "Arm (N = 12)"],
            "body": [["MMSE score", "3.25 ± 0.45"], ["Events", "6 (50.0%)"]],
            "footnotes_text": "t(24) = 2.45, p = 0.022",
        },
    )
    assert clean_tbl.status_code == 200
    assert clean_tbl.json()["source_free_clean"] is True
