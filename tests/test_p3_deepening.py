"""Comprehensive Phase P3 Deepening test suite (`P3-1` .. `P3-4` + 8-subcommand CLI parity)."""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pikepdf
from PIL import Image

from danqing.certificate import (
    ALLOWED_DEFECT_CATEGORIES,
    DEFECT_TICKET_SCHEMA_VERSION,
    build_defect_ticket_bundle,
    canonical_payload_sha256,
)
from danqing.cli import _build_parser, main as cli_main
from danqing.cross_modal_forensics import audit_source_data_figure_roundtrip
from danqing.external_oracles import compile_layout_typst_adapter, verify_pdf_preflight_oracle
from danqing.image_forensics import DIHEDRAL_TRANSFORMS, apply_dihedral, audit_image_duplications
from danqing.layout.compiler import TypographyConfig, compile_modular_scene
from danqing.layout.parser import parse_uploaded_file
from danqing.manuscript_gatekeeper import audit_manuscript_bundle
from danqing.table_gates import audit_source_free_published_table, check_sprite_feasibility


def _make_textured_blot(seed: int, h: int = 96, w: int = 128) -> np.ndarray:
    """Create a deterministic realistic 2D multi-lane Western blot / micrograph texture."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = 0.85 - 0.08 * np.sin(xx * 0.11 + seed) * np.cos(yy * 0.09)
    for lane_x in np.linspace(w * 0.18, w * 0.82, 4):
        band_y = h * (0.28 + 0.42 * rng.random())
        amp = 0.45 + 0.25 * rng.random()
        img -= amp * np.exp(-(((xx - lane_x) ** 2) / (2 * 6.5**2) + ((yy - band_y) ** 2) / (2 * 4.5**2)))
    img += rng.normal(0.0, 0.035, size=(h, w))
    return np.clip(img, 0.0, 1.0)


def _embed_rasters_into_pdf(path: Path, pages_of_arrays: list[list[np.ndarray]]) -> None:
    """Write a multi-page PDF embedding explicit 2D raster XObjects cleanly."""
    doc = pikepdf.Pdf.new()
    for p_arrs in pages_of_arrays:
        w_pt, h_pt = 420.0, 320.0
        xobj_dict = pikepdf.Dictionary()
        streams: list[bytes] = []
        for idx, arr in enumerate(p_arrs):
            u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
            if u8.ndim == 2:
                rgb = np.stack([u8, u8, u8], axis=-1)
            else:
                rgb = u8
            ih, iw, _ = rgb.shape
            im_stream = doc.make_stream(rgb.tobytes())
            im_stream["/Type"] = pikepdf.Name("/XObject")
            im_stream["/Subtype"] = pikepdf.Name("/Image")
            im_stream["/Width"] = iw
            im_stream["/Height"] = ih
            im_stream["/ColorSpace"] = pikepdf.Name("/DeviceRGB")
            im_stream["/BitsPerComponent"] = 8
            name = f"/Im{idx + 1}"
            xobj_dict[name] = im_stream
            x_off = 20.0 + (idx % 2) * 180.0
            y_off = 170.0 - (idx // 2) * 130.0
            streams.append(f"q 140 0 0 100 {x_off} {y_off} cm {name} Do Q\n".encode("ascii"))
        page_dict = pikepdf.Dictionary(
            Type=pikepdf.Name("/Page"),
            MediaBox=[0, 0, w_pt, h_pt],
            Resources=pikepdf.Dictionary(XObject=xobj_dict),
            Contents=doc.make_stream(b"".join(streams)),
        )
        doc.pages.append(pikepdf.Page(page_dict))
    doc.save(path)
    doc.close()


# ---------------------------------------------------------------------------
# P3-1: Local Offline Image Duplication & Splice Forensics
# ---------------------------------------------------------------------------


def test_p3_1_image_forensics_exact_dihedral_crop_and_filters(tmp_path: Path, capsys) -> None:
    blot_a = _make_textured_blot(101, 128, 128)
    blot_b = _make_textured_blot(202, 128, 128)
    solid_bar = np.full((96, 48), 0.35, dtype=np.float64)
    tiny_icon = _make_textured_blot(303, 24, 24)
    colorbar_1d = np.tile(np.linspace(0.0, 1.0, 128), (48, 1))

    # 1. Clean distinct images + solid bar + tiny icon + 1D colorbar -> ZERO false positives
    clean_pdf = tmp_path / "clean_blots.pdf"
    _embed_rasters_into_pdf(clean_pdf, [[blot_a, blot_b, solid_bar, tiny_icon, colorbar_1d]])
    res_clean = audit_image_duplications(clean_pdf, page_index=0)
    assert res_clean["status"] == "CLEAN"
    assert res_clean["rasters_filtered_out"] == 3
    assert res_clean["rasters_eligible"] == 2
    assert res_clean["n_findings"] == 0

    # 2. Exact duplication across PDF pages (page 0 vs page 1)
    dup_pages_pdf = tmp_path / "dup_pages.pdf"
    _embed_rasters_into_pdf(dup_pages_pdf, [[blot_a], [blot_b, blot_a]])
    res_single = audit_image_duplications(dup_pages_pdf, page_index=0)
    assert res_single["n_findings"] == 0
    res_all = audit_image_duplications(dup_pages_pdf, page_index=-1)
    assert res_all["pages_scanned"] == 2
    assert res_all["n_findings"] == 1
    f_ex = res_all["findings"][0]
    assert f_ex["rule_code"] == "IMAGE_DUPLICATION_EXACT"
    assert f_ex["page_a"] == 0 and f_ex["page_b"] == 1
    assert f_ex["zncc"] >= 0.99

    # 3. All 8 dihedral transforms detected cleanly
    for tr in DIHEDRAL_TRANSFORMS:
        if tr == "id":
            continue
        p1 = tmp_path / f"orig_{tr}.png"
        p2 = tmp_path / f"tr_{tr}.png"
        Image.fromarray(np.clip(np.rint(blot_a * 255), 0, 255).astype(np.uint8)).save(p1)
        Image.fromarray(np.clip(np.rint(apply_dihedral(blot_a, tr) * 255), 0, 255).astype(np.uint8)).save(p2)
        res_tr = audit_image_duplications([p1, p2])
        assert res_tr["n_findings"] == 1, f"Failed dihedral transform: {tr}"
        assert res_tr["findings"][0]["rule_code"] == "IMAGE_DUPLICATION_ROTATED_OR_FLIPPED"
        assert res_tr["findings"][0]["zncc"] >= 0.92

    # 4. Unaligned cropped partial-overlap AND shifted equal-size partial-overlap duplication
    big_field = _make_textured_blot(505, 160, 160)
    crop_patch = big_field[23:103, 31:119].copy()  # arbitrary non-grid-aligned 80x88 crop
    crop_pdf = tmp_path / "crop_dup.pdf"
    _embed_rasters_into_pdf(crop_pdf, [[big_field, crop_patch]])
    res_crop = audit_image_duplications(crop_pdf, page_index=0)
    assert res_crop["n_findings"] == 1
    assert res_crop["findings"][0]["rule_code"] == "IMAGE_DUPLICATION_PARTIAL_OVERLAP"
    assert res_crop["findings"][0]["zncc"] >= 0.92

    # Equal-size shifted partial overlap (bottom-right of A == top-left of B)
    shift_a = big_field[0:128, 0:128].copy()
    shift_b = big_field[32:160, 32:160].copy()
    shift_pdf = tmp_path / "shift_dup.pdf"
    _embed_rasters_into_pdf(shift_pdf, [[shift_a, shift_b]])
    res_shift = audit_image_duplications(shift_pdf, page_index=0)
    assert res_shift["n_findings"] == 1
    assert res_shift["findings"][0]["rule_code"] == "IMAGE_DUPLICATION_PARTIAL_OVERLAP"
    assert res_shift["findings"][0]["zncc"] >= 0.92

    # 5. CLI inspect --audit-images --all-pages --json + Gatekeeper integration
    rc = cli_main(["inspect", str(dup_pages_pdf), "--audit-images", "--all-pages", "--json"])
    assert rc == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["image_forensics"]["n_findings"] == 1

    ms_dir = tmp_path / "ms_img_dup"
    ms_dir.mkdir()
    shutil.copy2(dup_pages_pdf, ms_dir / "fig_blots.pdf")
    (ms_dir / "main.tex").write_text(
        r"\documentclass{article}\begin{document}\begin{figure}\includegraphics[width=\textwidth]{fig_blots.pdf}\caption{Blots.}\end{figure}\end{document}",
        encoding="utf-8",
    )
    ms_res = audit_manuscript_bundle(ms_dir, output_dir=ms_dir / "audit_out")
    assert ms_res["pass_m3_figures"]["passed"] is False
    assert ms_res["pass_m3_figures"]["image_forensics"]["n_findings"] == 1
    assert ms_res["all_passes_clean"] is False


def test_p3_d1_rejects_false_positives_smooth_gradients_flat_diagrams_and_brightfield_merge(tmp_path: Path) -> None:
    """P3-D1: 0 false positives on smooth gradients, vector-to-raster diagrams, white-corner tiles, & BF-vs-Merge."""
    # 1. Smooth 2D radial gradient (low Laplacian) + white-background line schematic (high flat_ratio)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float64)
    smooth_grad_a = 0.2 + 0.6 * np.exp(-((xx - 64) ** 2 + (yy - 64) ** 2) / (2 * 42.0**2))
    smooth_grad_b = smooth_grad_a.copy()

    schematic_a = np.ones((128, 128), dtype=np.float64)
    schematic_a[20:22, 20:108] = 0.0
    schematic_a[20:108, 20:22] = 0.0
    schematic_b = schematic_a.copy()

    # Two distinct textured micrographs with large pure-white corners (must NOT false-match white corners)
    tex_a = _make_textured_blot(601, 160, 160)
    tex_b = _make_textured_blot(702, 160, 160)
    tex_a[:96, :96] = 1.0
    tex_b[:96, :96] = 1.0

    # Same-FOV Brightfield (grayscale) vs Fluorescence Merge (grayscale base + green/magenta overlay)
    bf_base = _make_textured_blot(808, 128, 128)
    bf_rgb = np.stack([bf_base, bf_base, bf_base], axis=-1)
    merge_rgb = bf_rgb.copy()
    mask_spot = ((xx - 64) ** 2 + (yy - 64) ** 2) < 28**2
    merge_rgb[mask_spot, 0] = np.clip(bf_base[mask_spot] * 0.25, 0.0, 1.0)
    merge_rgb[mask_spot, 1] = np.clip(bf_base[mask_spot] * 0.3 + 0.65, 0.0, 1.0)
    merge_rgb[mask_spot, 2] = np.clip(bf_base[mask_spot] * 0.25, 0.0, 1.0)

    fp_guard_pdf = tmp_path / "fp_guard.pdf"
    _embed_rasters_into_pdf(
        fp_guard_pdf,
        [[smooth_grad_a, smooth_grad_b, schematic_a, schematic_b], [tex_a, tex_b, bf_rgb, merge_rgb]],
    )
    res_fp = audit_image_duplications(fp_guard_pdf, page_index=-1)
    assert res_fp["n_findings"] == 0, f"Unexpected false positive: {res_fp['findings']}"
    assert res_fp["status"] == "CLEAN"

    # 2. Verify real textured duplication + rotation + flip + textured crop STILL 100% detected alongside BF-vs-Merge
    real_dup_pdf = tmp_path / "real_dup_still_caught.pdf"
    blot_real = _make_textured_blot(919, 128, 128)
    _embed_rasters_into_pdf(
        real_dup_pdf,
        [[bf_rgb, merge_rgb, blot_real], [np.rot90(blot_real, 1), np.fliplr(blot_real), blot_real[16:96, 16:96]]],
    )
    res_real = audit_image_duplications(real_dup_pdf, page_index=-1)
    rules = {f["rule_code"] for f in res_real["findings"]}
    assert "IMAGE_DUPLICATION_ROTATED_OR_FLIPPED" in rules
    assert "IMAGE_DUPLICATION_PARTIAL_OVERLAP" in rules
    # Brightfield (p0:/Im1#1) vs Fluorescence Merge (p0:/Im2#2) must never be flagged
    for f in res_real["findings"]:
        pair_objs = {f["object_a"].split(":", 1)[1], f["object_b"].split(":", 1)[1]}
        assert pair_objs != {"p0:/Im1#1", "p0:/Im2#2"}


# ---------------------------------------------------------------------------
# P3-2: Multi-Chart Source Data (.xlsx/.csv/.zip) <-> Multi-Page PDF (CM4)
# ---------------------------------------------------------------------------


def test_p3_2_source_data_cm4_roundtrip_xlsx_zip_and_not_evaluable(tmp_path: Path, capsys) -> None:
    # Build a 2-page PDF: Page 0 = Boxplots, Page 1 = Bar chart + KM step curve
    from matplotlib.backends.backend_pdf import PdfPages

    ctrl_box = [10.0, 12.0, 14.0, 15.0, 18.0, 20.0]
    tx_box = [28.0, 30.0, 34.0, 36.0, 40.0, 44.0]
    bar_vals = [12.0, 35.0]
    km_days = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    km_surv = [1.0, 0.9, 0.75, 0.6, 0.45, 0.35]

    fig_pdf = tmp_path / "multi_page_figs.pdf"
    with PdfPages(fig_pdf) as pp:
        # Page 0: Boxplot
        f0, a0 = plt.subplots(figsize=(5.0, 3.8))
        a0.boxplot([ctrl_box, tx_box], tick_labels=["Ctrl", "DrugA"], patch_artist=True)
        a0.set_ylim(0, 55)
        a0.set_title("Fig1A Boxplot")
        pp.savefig(f0)
        plt.close(f0)

        # Page 1: Bar + KM step curve
        f1, (ax_b, ax_km) = plt.subplots(1, 2, figsize=(8.2, 3.6))
        ax_b.bar([0, 1], bar_vals, tick_label=["Veh", "Combo"], color=["#4E79A7", "#C85A53"])
        ax_b.set_ylim(0, 45)
        ax_b.set_title("Fig1B Bars")

        ax_km.step(km_days, km_surv, where="post", color="#2F7D6D", linewidth=2.0)
        ax_km.set_ylim(0.0, 1.1)
        ax_km.set_xlim(0.0, 26.0)
        ax_km.set_title("Fig1C Survival")
        pp.savefig(f1)
        plt.close(f1)

    # Build a realistic messy Nature/eLife multi-sheet .xlsx workbook (title lines + blank separators + super-header)
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Fig1A Boxplot"
    ws1.append(["Source Data for Figure 1A - Tumor Burden"])
    ws1.append([])
    ws1.append(["Replicate", "Ctrl", "DrugA"])
    for idx in range(len(ctrl_box)):
        ws1.append([f"M{idx + 1}", ctrl_box[idx], tx_box[idx]])

    ws2 = wb.create_sheet("Fig1B Bars")
    ws2.append(["Figure 1B Summary"])
    ws2.append(["Group", "Mean_Score"])
    for r in range(4):
        ws2.append(["Veh", bar_vals[0] - 1.5 + r])
        ws2.append(["Combo", bar_vals[1] - 1.5 + r])

    ws3 = wb.create_sheet("Fig1C Survival")
    ws3.append(["Time", "KM_Arm"])
    for d, s in zip(km_days, km_surv):
        ws3.append([d, s])

    xlsx_path = tmp_path / "Source_Data.xlsx"
    wb.save(xlsx_path)

    # Also pack into a .zip archive
    zip_path = tmp_path / "Source_Data_Bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(xlsx_path, arcname="Source_Data.xlsx")

    res_ok = audit_source_data_figure_roundtrip(fig_pdf, zip_path, page_index=-1)
    assert res_ok["status"] == "CLEAN"
    assert res_ok["sheets_parsed"] == 3
    assert res_ok["pages_scanned"] == 2
    assert res_ok["axis_calibration_count"] >= 3
    assert res_ok["matched_checks"] >= 4
    assert res_ok["n_contradictions"] == 0

    # Tampered Source Data workbook -> deterministic CM4 contradiction
    wb_bad = openpyxl.load_workbook(xlsx_path)
    ws1_bad = wb_bad["Fig1A Boxplot"]
    for row_i in range(4, 10):
        ws1_bad.cell(row=row_i, column=3, value=5.0)  # DrugA median ~5 instead of 35
    bad_xlsx = tmp_path / "Source_Data_Tampered.xlsx"
    wb_bad.save(bad_xlsx)

    res_bad = audit_source_data_figure_roundtrip(fig_pdf, bad_xlsx, page_index=-1)
    assert res_bad["status"] == "CONTRADICTIONS_DETECTED"
    assert res_bad["n_contradictions"] >= 1
    assert any(c["rule"] == "CM4" and c["kind"] == "boxplot_summary_mismatch" for c in res_bad["contradictions"])

    # Raster-only PDF -> honest NOT_EVALUABLE (zero fabricated matches)
    raster_pdf = tmp_path / "raster_only.pdf"
    _embed_rasters_into_pdf(raster_pdf, [[_make_textured_blot(77)]])
    res_ne = audit_source_data_figure_roundtrip(raster_pdf, xlsx_path, page_index=-1)
    assert res_ne["status"] == "NOT_EVALUABLE"
    assert res_ne["matched_checks"] == 0
    assert res_ne["not_evaluable_reasons"]

    # CLI wiring: audit-cross-modal --source-data-mode --all-pages --json
    rc_cm = cli_main(["audit-cross-modal", str(fig_pdf), str(zip_path), "--source-data-mode", "--all-pages", "--json"])
    assert rc_cm == 0
    cm_out = json.loads(capsys.readouterr().out)
    assert cm_out["status"] == "CLEAN"

    # Scatter plot CM4 round-trip (clean + tampered)
    xs_sc = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ys_sc = [12.0, 19.0, 27.0, 31.0, 44.0, 52.0]
    sc_pdf = tmp_path / "scatter_fig.pdf"
    f_sc, a_sc = plt.subplots(figsize=(4.5, 3.5))
    a_sc.scatter(xs_sc, ys_sc, s=36, color="#4E79A7")
    a_sc.set_xlim(0.0, 7.0)
    a_sc.set_ylim(0.0, 60.0)
    f_sc.savefig(sc_pdf, format="pdf")
    plt.close(f_sc)

    sc_csv = tmp_path / "scatter_sd.csv"
    sc_csv.write_text(
        "Time,Signal\n" + "\n".join(f"{x},{y}" for x, y in zip(xs_sc, ys_sc)) + "\n",
        encoding="utf-8",
    )
    res_sc_ok = audit_source_data_figure_roundtrip(sc_pdf, sc_csv, page_index=-1)
    assert res_sc_ok["status"] == "CLEAN"
    assert res_sc_ok["matched_checks"] >= 1

    sc_csv_bad = tmp_path / "scatter_sd_bad.csv"
    sc_csv_bad.write_text(
        "Time,Signal\n" + "\n".join(f"{x},{y * 0.25}" for x, y in zip(xs_sc, ys_sc)) + "\n",
        encoding="utf-8",
    )
    res_sc_bad = audit_source_data_figure_roundtrip(sc_pdf, sc_csv_bad, page_index=-1)
    assert res_sc_bad["status"] == "CONTRADICTIONS_DETECTED"
    assert any(c["kind"] == "scatter_source_data_mismatch" for c in res_sc_bad["contradictions"])

    # CLI --emit-defect-tickets on audit-cross-modal
    tkt_cm = tmp_path / "cm_tickets.json"
    rc_cm_bad = cli_main(
        ["audit-cross-modal", str(sc_pdf), str(sc_csv_bad), "--source-data-mode", "--emit-defect-tickets", str(tkt_cm), "--fail-on-anomaly"]
    )
    assert rc_cm_bad == 1
    capsys.readouterr()
    j_cm_tkt = json.loads(tkt_cm.read_text("utf-8"))
    assert j_cm_tkt["schema_version"] == DEFECT_TICKET_SCHEMA_VERSION
    assert j_cm_tkt["ticket_bundle_sha256"] == canonical_payload_sha256(j_cm_tkt)
    assert j_cm_tkt["tickets"][0]["category"] == "SOURCE_DATA_MISMATCH"


def test_p3_d2_multipage_index_cols_and_unlabeled_blind_match_guard(tmp_path: Path) -> None:
    """P3-D2: Multi-page PDF + monotonic +1 Amino acid index & unrelated labels -> NOT_EVALUABLE (0 false contradictions)."""
    from matplotlib.backends.backend_pdf import PdfPages

    mp_pdf = tmp_path / "paper_multi.pdf"
    with PdfPages(mp_pdf) as pp:
        # Page 0: Figure 1 with unlabeled bars (bar heights ~ 10, 20)
        f0, a0 = plt.subplots(figsize=(5.0, 3.6))
        a0.bar([0, 1], [10.0, 20.0], color=["#4E79A7", "#C85A53"])
        a0.set_xticks([0, 1])
        a0.set_xticklabels(["1", "2"])
        a0.set_ylim(0, 30)
        a0.set_title("Figure 1")
        pp.savefig(f0)
        plt.close(f0)

        # Page 1: Figure 2 - figure supplement 1 with unrelated bar heights
        f1, a1 = plt.subplots(figsize=(5.0, 3.6))
        a1.bar([0, 1], [5.0, 8.0], color=["#5FA292", "#E09F5A"])
        a1.set_xticks([0, 1])
        a1.set_xticklabels(["Alpha", "Beta"])
        a1.set_ylim(0, 12)
        a1.set_title("Figure 2 - figure supplement 1")
        pp.savefig(f1)
        plt.close(f1)

    # Source Data has an Amino acid 370..379 (+1 step) column AND an unrelated single column with no matching labels
    wb_idx = openpyxl.Workbook()
    ws = wb_idx.active
    ws.title = "Conservation"
    ws.append(["Amino acid", "SeqIndex", "Unrelated_Metric"])
    for k in range(10):
        ws.append([370 + k, 100 + k, 1.0 + 0.1 * k])
    sd_idx = tmp_path / "fig2-figsupp1-data1.xlsx"
    wb_idx.save(sd_idx)

    res_ne = audit_source_data_figure_roundtrip(mp_pdf, sd_idx, page_index=-1)
    assert res_ne["status"] == "NOT_EVALUABLE"
    assert res_ne["numeric_groups_extracted"] == 1  # Amino acid + SeqIndex (+1 step) filtered out!
    assert res_ne["matched_checks"] == 0
    assert res_ne["n_contradictions"] == 0

    # Now supply a matching-label sheet for Figure 2 - figure supplement 1 with tampered Beta mean -> contradiction caught!
    wb_match = openpyxl.Workbook()
    ws_m = wb_match.active
    ws_m.title = "Panel"
    ws_m.append(["Replicate", "Alpha", "Beta"])
    for k in range(4):
        ws_m.append([k + 1, 5.0, 1.5])  # Beta is 1.5 in Source Data vs 8.0 in Figure 2 - figure supplement 1
    sd_match = tmp_path / "fig2-figsupp1-data2.xlsx"
    wb_match.save(sd_match)

    res_bad = audit_source_data_figure_roundtrip(mp_pdf, sd_match, page_index=-1)
    assert res_bad["status"] == "CONTRADICTIONS_DETECTED"
    assert res_bad["n_contradictions"] == 1
    assert res_bad["contradictions"][0]["page"] == 1
    assert res_bad["contradictions"][0]["group"] == "Beta"


# ---------------------------------------------------------------------------
# P3-3: Seeded SPRITE Distribution Feasibility Check
# ---------------------------------------------------------------------------


def test_p3_3_sprite_feasibility_and_table_integration() -> None:
    # 1. Valid bounded integer dataset: feasible=True
    rng = np.random.default_rng(7)
    arr = rng.integers(1, 6, size=14)
    m_rep = round(float(np.mean(arr)), 2)
    sd_rep = round(float(np.std(arr, ddof=1)), 2)
    ok_res = check_sprite_feasibility(14, m_rep, sd_rep, 1, 5, decimals_mean=2, decimals_sd=2, seed=42)
    assert ok_res["applicable"] is True
    assert ok_res["feasible"] is True
    assert ok_res["reason"] is None

    # 2. Mathematically impossible on integers [1, 5]: n=10, mean=4.70 (S=47), sd=0.82
    #    (Passes GRIM, passes Analytic-GRIMMER S2=227, passes Bhatia-Davis max_sd=1.11, FAILS SPRITE!)
    bad_res = check_sprite_feasibility(10, 4.70, 0.82, 1, 5, decimals_mean=2, decimals_sd=2, seed=42)
    assert bad_res["applicable"] is True
    assert bad_res["feasible"] is False
    assert bad_res["reason"] == "SPRITE_INFEASIBLE"

    # Deterministic repeat check with same seed
    bad_res_2 = check_sprite_feasibility(10, 4.70, 0.82, 1, 5, decimals_mean=2, decimals_sd=2, seed=42)
    assert bad_res_2 == bad_res

    # 3. Integrated into audit_source_free_published_table(...)
    tbl = audit_source_free_published_table(
        ["Measure", "Treatment (n = 10)"],
        [["Likert score (1-5)", "4.70 ± 0.82"]],
    )
    assert tbl["sprite_checked"] == 1
    assert len(tbl["sprite_inconsistencies"]) == 1
    assert tbl["sprite_inconsistencies"][0]["rule"] == "SPRITE_INFEASIBLE"
    assert tbl["total_anomalies"] >= 1
    assert tbl["source_free_clean"] is False


# ---------------------------------------------------------------------------
# P3-4: Preflight Oracle, Typst Adapter, Contract E Tickets, & 8-Subcommand CLI
# ---------------------------------------------------------------------------


def test_p3_4_preflight_typst_defect_tickets_and_cli_parity(tmp_path: Path, capsys) -> None:
    # 1. Preflight Oracle: embedded fonts + hairline stroke (< 0.25 pt) detection + veraPDF ADAPTER_MISSING
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot([0, 1, 2], [1, 3, 2], linewidth=0.15, color="#163554")
    ax.set_xlabel("Time")
    hair_pdf = tmp_path / "hairline.pdf"
    fig.savefig(hair_pdf, format="pdf")
    plt.close(fig)

    pre = verify_pdf_preflight_oracle(hair_pdf)
    assert pre["page_count"] == 1
    assert pre["min_stroke_pt"] is not None and pre["min_stroke_pt"] < 0.25
    assert pre["has_hairlines_lt_025pt"] is True
    assert "DeviceRGB" in pre["color_spaces"] or "DeviceGray" in pre["color_spaces"]
    if shutil.which("verapdf") is None:
        assert pre["verapdf_status"] == "ADAPTER_MISSING"

    # 2. Typst Adapter + compile-layout --backend typst
    p1 = tmp_path / "panel_a.pdf"
    p2 = tmp_path / "panel_b.pdf"
    for p, title in ((p1, "Panel A"), (p2, "Panel B")):
        f, a = plt.subplots(figsize=(3.5, 2.8))
        a.bar([0, 1], [3, 7], color=["#163554", "#C85A53"])
        a.set_title(title)
        f.savefig(p, format="pdf")
        plt.close(f)

    panels = [
        parse_uploaded_file(p1.name, p1.read_bytes(), "panel_1"),
        parse_uploaded_file(p2.name, p2.read_bytes(), "panel_2"),
    ]
    cscene = compile_modular_scene(panels, TypographyConfig(journal_id="nature_double", layout_mode="auto_bento"))
    typ_out = tmp_path / "layout_typst.pdf"
    typ_res = compile_layout_typst_adapter(cscene, typ_out, panel_paths=[p1, p2])
    assert Path(typ_res["typ_preview_path"]).is_file()
    if shutil.which("typst") is None:
        assert typ_res["status"] == "ADAPTER_MISSING"

    cli_typ_out = tmp_path / "cli_layout_typst.pdf"
    assert cli_main(["compile-layout", str(p1), str(p2), "-o", str(cli_typ_out), "--backend", "typst"]) == 0
    cli_typ_json = json.loads(capsys.readouterr().out)
    assert cli_typ_json["backend"] == "typst"
    assert Path(cli_typ_json["typst_adapter"]["typ_preview_path"]).is_file()

    # 3. Contract E (`suite.defect_ticket.v1.1`) builder & SHA-256 verification
    bundle = build_defect_ticket_bundle(
        "proj_p3_test",
        [
            {
                "category": "IMAGE_DUPLICATION",
                "severity": "CRITICAL",
                "detail": "Exact Western blot duplication across Fig 1 and Fig 2",
            },
            {
                "category": "SOURCE_DATA_MISMATCH",
                "severity": "HIGH",
                "claim_id": "CLM-001",
                "detail": "Boxplot median mismatch",
            },
        ],
        tmp_path / "figures" / "fig1.pdf",
    )
    assert bundle["schema_version"] == DEFECT_TICKET_SCHEMA_VERSION == "suite.defect_ticket.v1.1"
    assert bundle["ticket_bundle_sha256"] == canonical_payload_sha256(bundle)
    assert "/Users/" not in json.dumps(bundle)
    for tkt in bundle["tickets"]:
        assert tkt["category"] in ALLOWED_DEFECT_CATEGORIES
        assert tkt["source_pillar"] == "danqing"
        assert tkt["status"] == "OPEN"

    # Wire --emit-defect-tickets on inspect, audit-table, audit-cross-modal, audit-manuscript
    bad_csv = tmp_path / "bad_sprite.csv"
    bad_csv.write_text("Measure,Treatment (n = 10)\nLikert score (1-5),4.70 ± 0.82\n", encoding="utf-8")
    tkt_tbl = tmp_path / "tbl_tickets.json"
    rc_tbl = cli_main(["audit-table", str(bad_csv), "--emit-defect-tickets", str(tkt_tbl), "--fail-on-anomaly"])
    assert rc_tbl == 1
    capsys.readouterr()
    j_tkt = json.loads(tkt_tbl.read_text("utf-8"))
    assert j_tkt["schema_version"] == "suite.defect_ticket.v1.1"
    assert j_tkt["ticket_bundle_sha256"] == canonical_payload_sha256(j_tkt)
    assert len(j_tkt["tickets"]) >= 1
    assert j_tkt["tickets"][0]["category"] == "SOURCE_DATA_MISMATCH"

    # --emit-defect-tickets on inspect & audit-manuscript
    dup_pdf = tmp_path / "dup_for_tkt.pdf"
    blot = _make_textured_blot(909, 96, 96)
    _embed_rasters_into_pdf(dup_pdf, [[blot, np.rot90(blot, 2)]])
    tkt_insp = tmp_path / "insp_tickets.json"
    assert cli_main(["inspect", str(dup_pdf), "--audit-images", "--emit-defect-tickets", str(tkt_insp), "--json"]) == 0
    capsys.readouterr()
    j_insp_tkt = json.loads(tkt_insp.read_text("utf-8"))
    assert j_insp_tkt["ticket_bundle_sha256"] == canonical_payload_sha256(j_insp_tkt)
    assert j_insp_tkt["tickets"][0]["category"] == "IMAGE_DUPLICATION"

    ms_tkt_dir = tmp_path / "ms_tkt"
    ms_tkt_dir.mkdir()
    (ms_tkt_dir / "fig_dup.pdf").write_bytes(dup_pdf.read_bytes())
    tkt_ms = tmp_path / "ms_tickets.json"
    assert cli_main(["audit-manuscript", str(ms_tkt_dir), "--emit-defect-tickets", str(tkt_ms), "--fail-on-anomaly"]) == 1
    capsys.readouterr()
    j_ms_tkt = json.loads(tkt_ms.read_text("utf-8"))
    assert j_ms_tkt["ticket_bundle_sha256"] == canonical_payload_sha256(j_ms_tkt)
    assert any(t["category"] == "IMAGE_DUPLICATION" for t in j_ms_tkt["tickets"])

    # 4. Exact 10-subcommand CLI parity check (P3 8 + P5 audit-visual + P5 audit-vlm)
    parser = _build_parser()
    subparsers_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
    assert len(subparsers_actions) == 1
    sub_names = list(subparsers_actions[0].choices.keys())
    assert len(sub_names) == 20
    assert sub_names == [
        "verify-cert",
        "inspect",
        "recolor",
        "compile-layout",
        "audit-table",
        "audit-cross-modal",
        "audit-manuscript",
        "compile-manuscript",
        "audit-visual",
        "audit-vlm",
        "recipes",
        "plot",
        "verify-slides-sync",
        "verify-pptx-media",
        "audit-alignment",
        "audit-pdf-collisions",
        "council-visual-check",
        "render-1080p-frame",
        "scan-slide-sentinels",
        "audit-deck-diversity",
    ]
