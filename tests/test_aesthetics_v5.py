"""Tests for Danqing v5.0 Digital Aesthetics & Art-to-Science Optimal Transport (`danqing.aesthetics`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from danqing.aesthetics import (
    AESTHETIC_DIMENSIONS,
    compute_scene_aesthetic_dna,
    compute_theme_oklch_features,
    extract_artwork_aesthetic_dna,
    extract_canvas_oklch_metrics,
    transport_solve_with_aesthetic_dna,
)
from danqing.certificate import build_fidelity_certificate, verify_fidelity_certificate
from danqing.pdf_engine import export_recolored_pdf, parse_pdf_scene
from danqing.solver import solve_scene_colors
from danqing.style_engine import get_style, list_styles, register_custom_style

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_extract_artwork_dna_from_real_cc0_song_celadon_and_transport_pdf(tmp_path: Path) -> None:
    celadon_jpg = REPO_ROOT / "web" / "frontend" / "public" / "artifacts" / "east_ru_celadon.jpg"
    sample_pdf = REPO_ROOT / "bench" / "figures" / "02_Histology_WB_EvidenceShield_10xVisium.pdf"
    assert celadon_jpg.is_file()
    assert sample_pdf.is_file()

    dna = extract_artwork_aesthetic_dna(
        celadon_jpg.read_bytes(),
        style_id="test_song_ru_dna",
        name_en="Northern Song Ru Celadon",
        name_zh="北宋汝窑天青",
    )
    assert dna.style_id == "test_song_ru_dna"
    assert len(dna.hue_anchors) >= 1
    assert len(dna.seq_stops) == 5
    assert len(dna.div_stops) == 5
    radar = dna.canvas_metrics.to_radar_dict()
    assert set(radar.keys()) == set(AESTHETIC_DIMENSIONS)
    assert all(0.0 <= v <= 100.0 for v in radar.values())

    profile = dna.to_style_profile()
    register_custom_style(profile)
    assert get_style("test_song_ru_dna").id == "test_song_ru_dna"
    assert any(st.id == "test_song_ru_dna" for st in list_styles(include_custom=True))

    scene = parse_pdf_scene(sample_pdf.read_bytes())
    pre_dna = compute_scene_aesthetic_dna(scene)
    assert pre_dna["n_entities"] >= 1
    assert 0.0 <= pre_dna["phi_score"] <= 100.0

    solved = solve_scene_colors(
        scene.entities,
        scene.continuous_scales,
        scene.evidence_regions,
        style_id="east_ru_celadon",
        collision_scope="panel_scoped",
    )
    transported = transport_solve_with_aesthetic_dna(scene, solved, dna, pareto_lambda=0.75)
    post_dna = compute_scene_aesthetic_dna(
        scene,
        entity_hex=transported.entity_hex,
        scale_stops=transported.scale_stops,
    )
    assert len(post_dna["chroma_area_points"]) == pre_dna["n_entities"]

    out_pdf, audit = export_recolored_pdf(
        scene,
        transported.group_hex,
        transported.scale_stops,
        verify=True,
    )
    assert audit["g0_evidence_bit_identical"] is True
    assert audit["g6_geometry_identical"] is True

    in_p = tmp_path / "in.pdf"
    out_p = tmp_path / "out.pdf"
    in_p.write_bytes(sample_pdf.read_bytes())
    out_p.write_bytes(out_pdf)
    cert = build_fidelity_certificate(
        "figure",
        inputs=[in_p],
        outputs=[out_p],
        gates={
            "g0_evidence_lock": {"passed": audit["g0_evidence_bit_identical"]},
            "g6_geometry_lock": {"passed": audit["g6_geometry_identical"]},
        },
        aesthetic_dna_manifest={
            "reference_style_id": dna.style_id,
            "reference_sha256": dna.source_sha256,
            "pre_phi_score": pre_dna["phi_score"],
            "post_phi_score": post_dna["phi_score"],
            "pareto_lambda": 0.75,
        },
        base_dir=tmp_path,
    )
    assert cert["c2pa_claim_generator"].startswith("danqing/")
    ver = verify_fidelity_certificate(cert, base_dir=tmp_path, check_files=True)
    assert ver["verified"] is True


def test_canvas_metrics_and_theme_feature_extractor() -> None:
    danqing_jpg = REPO_ROOT / "web" / "frontend" / "public" / "artifacts" / "east_blue_green_landscape.jpg"
    m = extract_canvas_oklch_metrics(danqing_jpg.read_bytes())
    assert 0.0 <= m.phi_equal_raw <= 1.0
    assert m.salience_bias_ratio >= 1.0

    # Pure deterministic sRGB 5-swatch array check (Museum-inspired calm vs clipped primary)
    themes = np.array(
        [
            [
                [0.36, 0.51, 0.53],
                [0.48, 0.62, 0.61],
                [0.64, 0.75, 0.72],
                [0.78, 0.76, 0.66],
                [0.24, 0.36, 0.42],
            ],
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
            ],
        ],
        dtype=np.float64,
    )
    feats, names = compute_theme_oklch_features(themes)
    assert feats.shape == (2, len(names))
    # Neon clipped row must register neon_fraction == 1.0 and much higher max_C
    neon_idx = names.index("neon_fraction")
    max_c_idx = names.index("max_C")
    assert feats[0, neon_idx] == 0.0
    assert feats[1, neon_idx] == 1.0
    assert feats[1, max_c_idx] > feats[0, max_c_idx]


def test_fastapi_v5_aesthetic_dna_routes() -> None:
    from fastapi.testclient import TestClient
    from web.backend.app import app

    client = TestClient(app)
    r_open = client.post("/api/v2/figures?sync=true", data={"preset_id": "penguins_multimodal"})
    assert r_open.status_code == 200

    # 1. GET live Before vs After Digital Aesthetic DNA metrics
    r_aes = client.get("/api/v2/figures/penguins_multimodal/aesthetics")
    assert r_aes.status_code == 200
    aes_body = r_aes.json()
    assert aes_body["c2pa_claim_generator"].startswith("danqing/")
    assert len(aes_body["before"]["radar_6d"]) == 6

    # 2. Extract reference DNA from real CC0 Song Ru Celadon preset & apply to figure
    r_ext = client.post(
        "/api/v2/aesthetics/extract-reference",
        data={
            "preset_artifact": "east_ru_celadon",
            "figure_id": "penguins_multimodal",
            "pareto_lambda": "0.75",
            "apply_now": "true",
        },
    )
    assert r_ext.status_code == 200
    ext_body = r_ext.json()
    assert ext_body["dna"]["style_id"] == "custom_art_east_ru_celadon"
    assert ext_body["figure"]["aesthetic_style"] == "custom_art_east_ru_celadon"
    assert ext_body["figure_aesthetics"]["after"]["n_entities"] >= 2

    # 3. Extract from raw uploaded image bytes
    art_bytes = (REPO_ROOT / "web" / "frontend" / "public" / "artifacts" / "east_blue_green_landscape.jpg").read_bytes()
    r_up = client.post(
        "/api/v2/aesthetics/extract-reference",
        files={"file": ("danqing_scroll.jpg", art_bytes, "image/jpeg")},
        data={"figure_id": "penguins_multimodal", "apply_now": "true"},
    )
    assert r_up.status_code == 200
    up_body = r_up.json()
    assert up_body["dna"]["style_id"].startswith("custom_art_")
    assert any(s["id"] == up_body["dna"]["style_id"] for s in client.get("/api/v2/styles").json()["styles"])

    # 4. Reviewer integrity summary & Methods disclosure verification
    rev = up_body["figure_aesthetics"]["reviewer_integrity_summary"]
    assert rev["auditable_vector_source"] is True
    assert rev["geometry_drift_px"] == 0.0
    assert "0.0 px" in rev["disclosure_en"]
    assert "0.0 px" in rev["disclosure_zh"]


def test_reviewer_integrity_summary_withholds_certificate_on_flattened_raster() -> None:
    from types import SimpleNamespace
    from web.backend.aesthetic_routes import build_reviewer_integrity_summary

    empty_parsed = SimpleNamespace(entities={}, color_groups={}, continuous_scales={})
    flattened_sess = SimpleNamespace(parsed=empty_parsed, is_original_mode=False)
    summary = build_reviewer_integrity_summary(
        flattened_sess,
        active_style_id="east_ru_celadon",
        dna_obj=None,
        protected_evidence_count=0,
    )
    assert summary["auditable_vector_source"] is False
    assert "withheld" in summary["disclosure_en"].lower()
    assert "拒绝签发" in summary["disclosure_zh"]


