"""Unit tests for WP03: Domain-agnostic Gate G0 Conformal-ready Shield, CMYK ink protection, and colorbar-free 1D vector manifold clustering."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pikepdf

from danqing.color_science import interpolate_oklch_lut
from danqing.evidence_shield import classify_raster_object
from danqing.pdf_engine import export_recolored_pdf, parse_pdf_scene
from danqing.solver import solve_scene_colors

CORPUS_DIR = Path(__file__).resolve().parents[1] / "bench" / "corpus"


def test_g0_micro_raster_short_circuit_and_speed() -> None:
    """Micro-rasters (<24 px or <625 px^2) must be byte-locked immediately without OKLab/PCA overhead."""
    dims = [(3, 3), (16, 17), (17, 17), (20, 20)]
    payloads = [(np.full((h, w, 3), 0.4, dtype=np.float64), f"{w}x{h}".encode()) for h, w in dims]

    t0 = time.perf_counter()
    for i in range(500):
        arr, raw = payloads[i % len(payloads)]
        h, w, _ = arr.shape
        ev, lut, is_div, _ = classify_raster_object(
            f"/Im{i}",
            "Panel A",
            (10.0, 10.0, 10.0 + float(w), 10.0 + float(h)),
            arr,
            raw,
            [],
        )
        assert ev.mutability == "class0_sacrosanct_evidence"
        assert ev.physical_class == "micro_raster_fragment"
        assert ev.subtype_label == "micro_raster_fragment"
        assert lut is None
        assert is_div is False
        assert ev.g0_features["conformal_nonconformity"] == 1.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"500 micro-raster calls took {elapsed_ms:.2f} ms (expected < 50 ms)"


def test_g0_domain_agnostic_physical_classes() -> None:
    """Verify domain-agnostic Gate G0 separation across EM/gel, dark-field, 2D multi-hue photo, and 1D heatmap."""
    # 1. Constant uniform patch must never emit divide-by-zero warnings
    const_img = np.full((48, 48, 3), [0.35, 0.55, 0.72], dtype=np.float64)
    ev_const, _, _, _ = classify_raster_object("/ImConst", "Panel A", (0, 0, 48, 48), const_img, b"const", [])
    assert ev_const.mutability == "class0_sacrosanct_evidence"

    # 2. Achromatic SEM micrograph (no biomedical keywords -> domain-agnostic physical class)
    yy, xx = np.meshgrid(np.linspace(0.15, 0.85, 64), np.linspace(0.20, 0.80, 64), indexing="ij")
    sem_gray = np.stack([0.5 * (xx + yy)] * 3, axis=-1)
    ev_sem, _, _, _ = classify_raster_object("/ImSEM", "Panel A", (0, 0, 120, 120), sem_gray, b"sem", ["SEM 500 nm"])
    assert ev_sem.mutability == "class0_sacrosanct_evidence"
    assert ev_sem.physical_class == "achromatic_micrograph_or_gel"
    assert ev_sem.subtype_label == "achromatic_micrograph_or_gel"

    # 3. Western blot with kDa cue still refines user-facing subtype_label cleanly
    ev_wb, _, _, _ = classify_raster_object("/ImWB", "Panel A", (0, 0, 120, 60), sem_gray, b"wb", ["75 kDa", "GAPDH"])
    assert ev_wb.mutability == "class0_sacrosanct_evidence"
    assert ev_wb.physical_class == "achromatic_micrograph_or_gel"
    assert ev_wb.subtype_label == "western_blot_or_gel"

    # 4. Dark-field multi-channel image (non-biomedical optical/astronomy context)
    df_img = np.zeros((64, 64, 3), dtype=np.float64)
    df_img[20:32, 20:32, 0] = 0.90  # bright red object on dark field
    df_img[34:46, 34:46, 1] = 0.85  # bright green object on dark field
    ev_df, _, _, _ = classify_raster_object("/ImDF", "Panel B", (0, 0, 100, 100), df_img, b"df", ["Nebula emission"])
    assert ev_df.mutability == "class1_fluorescence_lut"
    assert ev_df.physical_class == "darkfield_multichannel_imagery"
    assert ev_df.subtype_label == "darkfield_multichannel_imagery"
    assert ev_df.can_linear_cvd_lut is True

    # 5. True 2D multi-hue chromatic specimen / satellite photo -> Fail-Closed Class 0
    photo_img = np.zeros((64, 64, 3), dtype=np.float64)
    u = np.linspace(0.05, 0.95, 64)[None, :]
    v = np.linspace(0.05, 0.95, 64)[:, None]
    photo_img[..., 0] = u
    photo_img[..., 1] = v
    photo_img[..., 2] = 1.0 - 0.5 * (u + v)
    ev_photo, _, _, _ = classify_raster_object(
        "/ImSat", "Panel C", (0, 0, 120, 120), photo_img, b"sat", ["Landsat false-color"]
    )
    assert ev_photo.mutability == "class0_sacrosanct_evidence"
    assert ev_photo.physical_class == "natural_or_multistain_image"
    assert ev_photo.subtype_label == "natural_or_multistain_image"

    # 6. Genuine 64x64 1D-manifold quantitative heatmap paired with colorbar strip -> Class 3 mutable
    lut = interpolate_oklch_lut(["#440154", "#31688E", "#35B779", "#FDE725"], n=256)
    cb_img = np.repeat(lut[::-1, None, :], 8, axis=1)
    ev_cb, cb_lut, _, _ = classify_raster_object(
        "/ImCB", "Panel D", (140, 10, 152, 130), cb_img, b"cb", ["Intensity"]
    )
    assert ev_cb.physical_class == "colorbar_strip"
    assert cb_lut is not None

    t_field = np.clip(0.5 * (u + v), 0.0, 1.0)
    idx_grid = np.round(t_field * 255.0).astype(np.int32)
    hm_img = lut[idx_grid]
    ev_hm, hm_lut, _, _ = classify_raster_object(
        "/ImHM",
        "Panel D",
        (10, 10, 130, 130),
        hm_img,
        b"hm",
        ["Density"],
        known_colorbar_luts=[cb_lut],
    )
    assert ev_hm.mutability == "class3_symbolic_mutable"
    assert ev_hm.physical_class == "quantitative_heatmap_1d"
    assert ev_hm.subtype_label == "heatmap_raster_1d"
    assert hm_lut is not None


def test_colorbar_free_vector_manifold_collapses_jet_preserves_umap() -> None:
    """32-stop colorbar-free vector gradient must collapse to 1 ContinuousScale while 22-cluster UMAP stays discrete."""
    # Build synthetic 32-stop Jet-like vector contour PDF without any raster colorbar
    jet_lut = interpolate_oklch_lut(["#00008F", "#0060FF", "#18E0B8", "#FFE600", "#FF3B00"], n=32)
    ops = []
    for i, rgb in enumerate(jet_lut):
        x = 30.0 + i * 10.0
        ops.append(f"{rgb[0]:.4f} {rgb[1]:.4f} {rgb[2]:.4f} rg {x:.1f} 40 9 120 re f")
    # Add 1 discrete categorical marker curve outside the jet manifold
    ops.append("0.42 0.16 0.58 rg 30 190 24 16 re f")

    pdf = pikepdf.Pdf.new()
    pg = pdf.add_blank_page(page_size=(400, 240))
    pg.Contents = pdf.make_stream("\n".join(ops).encode("ascii"))
    buf = io.BytesIO()
    pdf.save(buf)

    sc = parse_pdf_scene(buf.getvalue(), "jet_contour.pdf", "jet_vec", 0)
    assert len(sc.continuous_scales) == 1, f"Expected 1 collapsed ContinuousScale, got {len(sc.continuous_scales)}"
    assert len(sc.entities) <= 2, f"Expected <= 2 remaining discrete entities, got {len(sc.entities)}"

    sr = solve_scene_colors(sc.entities, sc.continuous_scales, sc.evidence_regions, style_id="petroff10")
    out_pdf, aud = export_recolored_pdf(sc, sr.group_hex, sr.scale_stops, verify=True)
    assert aud["g6_geometry_identical"] is True
    assert len(out_pdf) > 0

    # Verify discrete 22-cluster UMAP benchmark is NOT falsely absorbed as a continuous manifold
    umap_pdf = CORPUS_DIR / "c09_mpl_umap_22clusters.pdf"
    sc_umap = parse_pdf_scene(umap_pdf.read_bytes(), umap_pdf.name, "umap_22", 0)
    assert len(sc_umap.continuous_scales) == 0
    assert len(sc_umap.entities) == 22


def test_cmyk_rich_black_ink_protected_while_data_colors_stay_mutable() -> None:
    """Rich-black / charcoal structural ink (#050100, #231916, #272727) must remain immutable while data hues stay editable."""
    pdf = pikepdf.Pdf.new()
    pg = pdf.add_blank_page(page_size=(320, 200))
    stream = "\n".join(
        [
            "0.020 0.004 0.000 rg 20 20 80 4 re f",   # #050100 rich black axis line
            "0.137 0.098 0.086 rg 20 30 80 4 re f",   # #231916 CMYK warm dark charcoal
            "0.153 0.153 0.153 rg 20 40 80 4 re f",   # #272727 neutral charcoal
            "0.086 0.208 0.329 rg 40 60 30 60 re f",  # #163554 deep data navy
            "0.788 0.839 0.875 rg 90 60 30 60 re f",  # #C9D6DF mist-slate data fill
        ]
    ).encode("ascii")
    pg.Contents = pdf.make_stream(stream)
    buf = io.BytesIO()
    pdf.save(buf)

    sc = parse_pdf_scene(buf.getvalue(), "cmyk_ink.pdf", "cmyk_ink", 0)
    hexes = {cg.original_hex.upper() for cg in sc.color_groups.values()}
    assert "#050100" not in hexes
    assert "#231916" not in hexes
    assert "#272727" not in hexes
    assert "#163554" in hexes
    assert "#C9D6DF" in hexes


def test_multipage_dct_unfilterable_colorbar_cloning() -> None:
    """Cloning a /DCTDecode continuous colorbar on multi-page PDFs must not raise pikepdf unfilterable read_bytes."""
    from PIL import Image

    w, h = 12, 128
    ramp_t = np.linspace(0.0, 1.0, h)[:, None]
    rgb = np.stack(
        [
            0.2 + 0.7 * ramp_t,
            0.15 + 0.55 * (1.0 - np.abs(2.0 * ramp_t - 1.0)),
            0.85 - 0.65 * ramp_t,
        ],
        axis=-1,
    )
    arr_u8 = np.broadcast_to((rgb * 255.0).round().astype(np.uint8), (h, w, 3)).copy()
    jpg_buf = io.BytesIO()
    Image.fromarray(arr_u8).save(jpg_buf, format="JPEG", quality=95)
    jpg_bytes = jpg_buf.getvalue()

    pdf = pikepdf.Pdf.new()
    for p_idx in range(2):
        page = pikepdf.Page(
            pikepdf.Dictionary(
                Type=pikepdf.Name("/Page"),
                MediaBox=pikepdf.Array([0, 0, 300, 220]),
            )
        )
        img_stream = pdf.make_stream(jpg_bytes)
        img_stream["/Type"] = pikepdf.Name("/XObject")
        img_stream["/Subtype"] = pikepdf.Name("/Image")
        img_stream["/Width"] = w
        img_stream["/Height"] = h
        img_stream["/ColorSpace"] = pikepdf.Name("/DeviceRGB")
        img_stream["/BitsPerComponent"] = 8
        img_stream["/Filter"] = pikepdf.Name("/DCTDecode")
        page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(ImCB=img_stream))
        stream = (
            "q 0.90 0.25 0.20 rg 40 40 30 90 re f Q\n"
            "q 0.20 0.45 0.85 rg 85 40 30 110 re f Q\n"
            f"q 12 0 0 128 240 40 cm /ImCB Do Q\n"
        )
        page.Contents = pdf.make_stream(stream.encode("ascii"))
        pdf.pages.append(page)

    buf = io.BytesIO()
    pdf.save(buf)
    sc = parse_pdf_scene(buf.getvalue(), "dct_multipage.pdf", "dct_test", page_index=0)
    solved = solve_scene_colors(sc.entities, sc.continuous_scales, sc.evidence_regions, style_id="okabe_ito")
    out_bytes, audit = export_recolored_pdf(sc, solved.group_hex, solved.scale_stops, verify=True)
    assert out_bytes.startswith(b"%PDF-")
    assert audit["g0_evidence_bit_identical"] is True
    assert audit["g6_geometry_identical"] is True


def test_project_colors_onto_lut_fast_exact_dedup() -> None:
    """8-bit deduplicated cKDTree LUT projection must match small-batch exact distances on 100k pixels."""
    from danqing.color_science import project_colors_onto_lut

    base = np.linspace(0.0, 1.0, 256)[:, None]
    lut = np.column_stack([base, 0.5 * (1.0 - base), base[::-1]])
    vals_i = np.tile(np.arange(256, dtype=np.int32), 400)[:102400]
    pts = np.stack([vals_i, 255 - vals_i, (vals_i * 3) % 256], axis=-1).astype(np.float64) / 255.0

    t0 = time.perf_counter()
    t_fast, r_fast = project_colors_onto_lut(pts, lut)
    elapsed = time.perf_counter() - t0
    t_ref, r_ref = project_colors_onto_lut(pts[:256], lut)

    assert elapsed < 0.5
    assert float(np.max(np.abs(t_fast[:256] - t_ref))) < 1e-12
    assert float(np.max(np.abs(r_fast[:256] - r_ref))) < 1e-12
