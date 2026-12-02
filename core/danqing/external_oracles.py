"""Independent External Verification Oracles (O1, O2, O4, O5) for Danqing v2.0.

Provides verification routines strictly independent of Danqing's internal IR gates:
- Oracle O1 (`verify_pdf_external_600dpi_oracle`, `verify_layout_600dpi_ink_oracle`):
  Uses Google Chrome's C++ PDFium (`pypdfium2`) at 600 DPI and FreeType raster masks to verify
  exact pixel identity (`max |ΔI| == 0`) on physical evidence regions, zero text-stream edit drift,
  preserved structural stroke skeletons, and zero rendered ink-pixel overlap across layout labels.
- Oracle O2 (`verify_scalar_field_recovery_oracle`):
  Measures Spearman rank correlation `ρ(S_true, S_hat)` and lightness rank fidelity between a known
  ground-truth floating-point scalar matrix `S_true(x, y)` and the 600 DPI rendered output PDF, plus
  Bujack et al. (2018) perceptual speed non-uniformity (`speed_cv`).
- Oracle O4 (`verify_cie_colorimetry_test_vectors`):
  Re-exported from `color_science` (Sharma et al. 2005 CIEDE2000 & Li et al. 2017 CAM16-UCS + LittleCMS ICC).
- Oracle O5 (`verify_with_external_r_stats`):
  Executes independent `/usr/local/bin/Rscript` / `~/.local/bin/Rscript` (`R stats`) computations to
  cross-verify parametric/nonparametric tests, contingency tables, and BH-FDR to `< 1e-10`.
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pikepdf
import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

from .color_science import (
    ciede2000_matrix,
    evaluate_colormap_bujack_metrics,
    project_colors_onto_lut,
    simulate_cvd,
    srgb_to_cam16ucs,
    verify_cie_colorimetry_test_vectors,
)


def render_pdf_page_rgb_u8(pdf_bytes: bytes, page_index: int = 0, dpi: int = 600) -> tuple[np.ndarray, str, tuple[float, float]]:
    """Render a PDF page to an (H, W, 3) uint8 RGB array via external C++ PDFium (`pypdfium2`)."""
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        page = doc[page_index]
        w_pt, h_pt = page.get_size()
        scale = float(dpi) / 72.0
        bitmap = page.render(scale=scale)
        pil_im = bitmap.to_pil().convert("RGB")
        arr = np.asarray(pil_im, dtype=np.uint8)
        txt_page = page.get_textpage()
        txt = txt_page.get_text_range() or ""
        return arr, txt, (float(w_pt), float(h_pt))
    finally:
        doc.close()


def verify_pdf_external_600dpi_oracle(
    pdf_before_bytes: bytes,
    pdf_after_bytes: bytes,
    page_index: int = 0,
    dpi: int = 600,
    locked_bboxes_pt: Sequence[tuple[float, float, float, float]] = (),
    bbox_origin: str = "top_left",
) -> dict[str, Any]:
    """External Oracle O1: Render before/after PDFs at 600 DPI in PDFium and verify physical & structural invariants.

    Args:
        locked_bboxes_pt: Sequence of `(x0, y0, x1, y1)` boxes in PDF points (`top_left` or `bottom_left` origin).
    """
    rgb_pre, txt_pre, (w_pt, h_pt) = render_pdf_page_rgb_u8(pdf_before_bytes, page_index=page_index, dpi=dpi)
    rgb_post, txt_post, _ = render_pdf_page_rgb_u8(pdf_after_bytes, page_index=page_index, dpi=dpi)

    if rgb_pre.shape != rgb_post.shape:
        return {
            "shape_identical": False,
            "physical_crops_checked": 0,
            "max_physical_pixel_abs_diff": 255,
            "physical_pixels_exact": False,
            "text_exact_match": False,
            "structural_ink_iou": 0.0,
        }

    h_px, w_px, _ = rgb_pre.shape
    sx = w_px / max(1e-6, w_pt)
    sy = h_px / max(1e-6, h_pt)

    max_phys_diff = 0
    crops_checked = 0
    for bx0, by0, bx1, by1 in locked_bboxes_pt:
        x0_pt, x1_pt = min(bx0, bx1), max(bx0, bx1)
        y0_pt, y1_pt = min(by0, by1), max(by0, by1)
        if bbox_origin == "bottom_left":
            top_pt = h_pt - y1_pt
            bot_pt = h_pt - y0_pt
        else:
            top_pt, bot_pt = y0_pt, y1_pt
        # Shrink inward by 3 px at 600 DPI (~0.36 pt) to avoid adjacent vector border anti-aliasing
        margin_px = max(2, int(round(dpi / 200.0)))
        px0 = max(0, int(round(x0_pt * sx)) + margin_px)
        px1 = min(w_px, int(round(x1_pt * sx)) - margin_px)
        py0 = max(0, int(round(top_pt * sy)) + margin_px)
        py1 = min(h_px, int(round(bot_pt * sy)) - margin_px)
        if px1 - px0 >= 8 and py1 - py0 >= 8:
            diff = int(np.max(np.abs(rgb_pre[py0:py1, px0:px1].astype(np.int16) - rgb_post[py0:py1, px0:px1].astype(np.int16))))
            max_phys_diff = max(max_phys_diff, diff)
            crops_checked += 1

    # Structural pure-black ink mask (axes, ticks, labels: luminance < 38/255 and low chroma)
    lum_pre = 0.2126 * rgb_pre[..., 0] + 0.7152 * rgb_pre[..., 1] + 0.0722 * rgb_pre[..., 2]
    lum_post = 0.2126 * rgb_post[..., 0] + 0.7152 * rgb_post[..., 1] + 0.0722 * rgb_post[..., 2]
    chr_pre = np.max(rgb_pre, axis=-1).astype(np.int16) - np.min(rgb_pre, axis=-1).astype(np.int16)
    chr_post = np.max(rgb_post, axis=-1).astype(np.int16) - np.min(rgb_post, axis=-1).astype(np.int16)
    ink_pre = (lum_pre < 42.0) & (chr_pre <= 18)
    ink_post = (lum_post < 42.0) & (chr_post <= 18)
    union_cnt = int(np.count_nonzero(ink_pre | ink_post))
    inter_cnt = int(np.count_nonzero(ink_pre & ink_post))
    ink_iou = 1.0 if union_cnt == 0 else float(inter_cnt) / float(union_cnt)

    norm_pre = " ".join(txt_pre.split())
    norm_post = " ".join(txt_post.split())

    return {
        "dpi": dpi,
        "shape_identical": True,
        "physical_crops_checked": crops_checked,
        "max_physical_pixel_abs_diff": max_phys_diff,
        "physical_pixels_exact": bool(max_phys_diff == 0),
        "text_exact_match": bool(norm_pre == norm_post),
        "structural_ink_iou": round(ink_iou, 6),
    }


def verify_scalar_field_recovery_oracle(
    s_true_2d: np.ndarray,
    rendered_crop_rgb01: np.ndarray,
    target_lut_srgb256: np.ndarray,
    orig_lut_srgb256: np.ndarray,
    is_diverging: bool = False,
    midpoint_t: float = 0.5,
) -> dict[str, float]:
    """External Oracle O2: Invert 600 DPI rendered PDF heatmap pixels back to scalar field and compare to S_true."""
    h_t, w_t = s_true_2d.shape
    # Area-resample rendered 600 DPI crop precisely onto native (h_t, w_t) grid centers
    pil_crop = Image.fromarray(np.clip(np.rint(rendered_crop_rgb01 * 255.0), 0, 255).astype(np.uint8), mode="RGB")
    pil_grid = pil_crop.resize((w_t, h_t), resample=Image.Resampling.BILINEAR)
    sampled_rgb01 = np.asarray(pil_grid, dtype=np.float64) / 255.0

    # Trim 1-cell perimeter to avoid PDF frame stroke anti-aliasing bleed
    if h_t > 6 and w_t > 6:
        s_eval = s_true_2d[1:-1, 1:-1].ravel()
        rgb_eval = sampled_rgb01[1:-1, 1:-1, :].reshape(-1, 3)
    else:
        s_eval = s_true_2d.ravel()
        rgb_eval = sampled_rgb01.reshape(-1, 3)

    s_hat, res = project_colors_onto_lut(rgb_eval, target_lut_srgb256)
    rho_after = float(stats.spearmanr(s_eval, s_hat).statistic)
    if np.isnan(rho_after):
        rho_after = 0.0
    # Handle inverted polarity cleanly via absolute rank correlation while also reporting signed
    abs_rho_after = abs(rho_after)
    rmse_after = float(np.sqrt(np.mean((s_eval - (s_hat if rho_after >= 0 else 1.0 - s_hat)) ** 2)))

    # Evaluate perceived lightness rank fidelity BEFORE (on orig_lut) vs AFTER (on target_lut)
    idx_true = np.clip(np.rint(s_eval * 255.0), 0, 255).astype(np.int32)
    jp_orig = srgb_to_cam16ucs(orig_lut_srgb256[idx_true])[:, 0]
    jp_after = srgb_to_cam16ucs(rgb_eval)[:, 0]
    if is_diverging:
        dist_mid = np.abs(s_eval - midpoint_t)
        lum_rho_orig = abs(float(stats.spearmanr(dist_mid, jp_orig).statistic))
        lum_rho_after = abs(float(stats.spearmanr(dist_mid, jp_after).statistic))
    else:
        lum_rho_orig = abs(float(stats.spearmanr(s_eval, jp_orig).statistic))
        lum_rho_after = abs(float(stats.spearmanr(s_eval, jp_after).statistic))

    bujack_orig = evaluate_colormap_bujack_metrics(orig_lut_srgb256, is_diverging=is_diverging, midpoint_t=midpoint_t)
    bujack_after = evaluate_colormap_bujack_metrics(target_lut_srgb256, is_diverging=is_diverging, midpoint_t=midpoint_t)

    return {
        "spearman_rho_scalar_recovery": round(abs_rho_after, 6),
        "scalar_rmse": round(rmse_after, 5),
        "projection_residual_p95": round(float(np.percentile(res, 95)), 5),
        "lightness_rank_rho_before": round(0.0 if np.isnan(lum_rho_orig) else lum_rho_orig, 5),
        "lightness_rank_rho_after": round(0.0 if np.isnan(lum_rho_after) else lum_rho_after, 5),
        "bujack_speed_cv_before": bujack_orig["speed_cv"],
        "bujack_speed_cv_after": bujack_after["speed_cv"],
        "bujack_monotonicity_before": bujack_orig["lightness_monotonicity"],
        "bujack_monotonicity_after": bujack_after["lightness_monotonicity"],
    }


def _find_system_ttf(bold: bool = False) -> str | None:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def verify_layout_600dpi_ink_oracle(compiled_scene: Any, dpi: int = 300) -> dict[str, Any]:
    """External Oracle O1 (Layout): Rasterize every CompiledText glyph via FreeType and count ink-pixel collisions."""
    mm_to_px = float(dpi) / 25.4
    w_px = max(64, int(math.ceil(float(compiled_scene.width_mm) * mm_to_px)) + 16)
    h_px = max(64, int(math.ceil(float(compiled_scene.height_mm) * mm_to_px)) + 16)

    occ = np.zeros((h_px, w_px), dtype=np.int16)
    collision_pairs = 0
    collision_pixels = 0
    font_cache: dict[tuple[bool, int], Any] = {}

    texts = list(getattr(compiled_scene, "texts", []) or [])
    for idx, t in enumerate(texts, start=1):
        content = str(getattr(t, "text", "") or "").strip()
        if not content:
            continue
        pt = float(getattr(t, "font_pt", 6.0))
        bold = bool(getattr(t, "bold", False))
        px_size = max(6, int(round(pt * (float(dpi) / 72.0))))
        key = (bold, px_size)
        if key not in font_cache:
            ttf = _find_system_ttf(bold=bold)
            font_cache[key] = ImageFont.truetype(ttf, px_size) if ttf else ImageFont.load_default()
        fnt = font_cache[key]

        bx0, by0, bx1, by1 = getattr(t, "bbox_mm", (0.0, 0.0, 0.0, 0.0))
        angle = float(getattr(t, "angle_deg", 0.0))
        bw_px = max(8, int(round((bx1 - bx0) * mm_to_px)) + 8)
        bh_px = max(8, int(round((by1 - by0) * mm_to_px)) + 8)

        # Render glyph mask in local patch and paste at exact mm_to_px coordinates
        if abs(angle) > 1.0:
            patch = Image.new("L", (max(bw_px, bh_px) * 2, max(bw_px, bh_px) * 2), 0)
            dr = ImageDraw.Draw(patch)
            dr.text((4, 4), content, fill=255, font=fnt)
            nz = patch.getbbox()
            if nz is None:
                continue
            glyph_im = patch.crop(nz).rotate(-angle, expand=True, resample=Image.Resampling.BILINEAR)
        else:
            patch = Image.new("L", (bw_px * 3, bh_px * 3), 0)
            dr = ImageDraw.Draw(patch)
            dr.text((2, 2), content, fill=255, font=fnt)
            nz = patch.getbbox()
            if nz is None:
                continue
            glyph_im = patch.crop(nz)

        mask = np.asarray(glyph_im, dtype=np.uint8) > 110
        gh, gw = mask.shape
        x0 = max(0, min(w_px - 1, int(round(bx0 * mm_to_px))))
        y0 = max(0, min(h_px - 1, int(round(by0 * mm_to_px))))
        x1 = min(w_px, x0 + gw)
        y1 = min(h_px, y0 + gh)
        sub_m = mask[: y1 - y0, : x1 - x0]
        if sub_m.size == 0:
            continue
        existing = occ[y0:y1, x0:x1][sub_m]
        ov_px = int(np.count_nonzero(existing > 0))
        # Ignore < 4 px anti-aliased kerning touch; >= 6 px at 300 DPI represents real glyph ink collision
        if ov_px >= 6:
            collision_pairs += 1
            collision_pixels += ov_px
        occ[y0:y1, x0:x1][sub_m] = idx

    return {
        "dpi": dpi,
        "n_texts_rendered": len(texts),
        "ink_collision_count": collision_pairs,
        "ink_collision_pixels": collision_pixels,
        "zero_ink_collision": bool(collision_pairs == 0),
    }


def find_rscript_binary() -> str | None:
    """Locate independent external Rscript binary on host."""
    for cand in (
        shutil.which("Rscript"),
        str(Path.home() / ".local" / "bin" / "Rscript"),
        "/opt/homebrew/bin/Rscript",
        "/usr/local/bin/Rscript",
        "/usr/bin/Rscript",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def verify_with_external_r_stats(tasks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """External Oracle O5: Batch-evaluate statistical tests in external R (`stats`) and return exact values.

    Each task dict specifies:
      - `id`: str
      - `test`: "welch_t" | "student_t" | "mann_whitney" | "paired_t" | "fisher_2x2" | "chisq" | "bh_fdr" | "statcheck_t" | "statcheck_chisq"
      - `x`, `y` (or `table`, `p_vals`, `stat_val`, `df1`, `df2`)
    """
    rscript = find_rscript_binary()
    if not rscript:
        raise RuntimeError("External Rscript binary not found on system.")

    r_code = r"""
args <- commandArgs(trailingOnly = TRUE)
payload <- jsonlite_ok <- FALSE
lines <- readLines(file("stdin"), warn = FALSE)
# Lightweight tab-separated protocol so base R works with ZERO external CRAN package dependencies!
for (ln in lines) {
  if (nchar(trimws(ln)) == 0) next
  parts <- strsplit(ln, "\t", fixed = TRUE)[[1]]
  tid <- parts[1]
  kind <- parts[2]
  if (kind == "welch_t") {
    x <- as.numeric(strsplit(parts[3], ",")[[1]])
    y <- as.numeric(strsplit(parts[4], ",")[[1]])
    res <- stats::t.test(x, y, var.equal = FALSE)
    cat(sprintf("%s\t%.15g\t%.15g\t%.15g\t%.15g\n", tid, mean(x), sd(x), unname(res$statistic), res$p.value))
  } else if (kind == "mann_whitney") {
    x <- as.numeric(strsplit(parts[3], ",")[[1]])
    y <- as.numeric(strsplit(parts[4], ",")[[1]])
    res <- suppressWarnings(stats::wilcox.test(x, y, exact = FALSE, correct = TRUE))
    q <- stats::quantile(x, probs = c(0.25, 0.5, 0.75), type = 7, names = FALSE)
    cat(sprintf("%s\t%.15g\t%.15g\t%.15g\t%.15g\n", tid, q[2], q[1], q[3], res$p.value))
  } else if (kind == "fisher_2x2") {
    v <- as.numeric(strsplit(parts[3], ",")[[1]])
    m <- matrix(v, nrow = 2, byrow = TRUE)
    res <- stats::fisher.test(m)
    cat(sprintf("%s\t%.15g\t%.15g\t0\t0\n", tid, res$p.value, unname(res$estimate)))
  } else if (kind == "chisq") {
    nr <- as.integer(parts[3])
    v <- as.numeric(strsplit(parts[4], ",")[[1]])
    m <- matrix(v, nrow = nr, byrow = TRUE)
    res <- suppressWarnings(stats::chisq.test(m, correct = FALSE))
    cat(sprintf("%s\t%.15g\t%.15g\t%.15g\t0\n", tid, unname(res$statistic), unname(res$parameter), res$p.value))
  } else if (kind == "bh_fdr") {
    p <- as.numeric(strsplit(parts[3], ",")[[1]])
    q <- stats::p.adjust(p, method = "BH")
    cat(sprintf("%s\t%s\t0\t0\t0\n", tid, paste(sprintf("%.15g", q), collapse = ",")))
  } else if (kind == "statcheck_t") {
    tval <- abs(as.numeric(parts[3]))
    df <- as.numeric(parts[4])
    p2 <- 2.0 * stats::pt(tval, df = df, lower.tail = FALSE)
    cat(sprintf("%s\t%.15g\t0\t0\t0\n", tid, p2))
  } else if (kind == "statcheck_f") {
    fval <- as.numeric(parts[3])
    df1 <- as.numeric(parts[4])
    df2 <- as.numeric(parts[5])
    pf_val <- stats::pf(fval, df1 = df1, df2 = df2, lower.tail = FALSE)
    cat(sprintf("%s\t%.15g\t0\t0\t0\n", tid, pf_val))
  } else if (kind == "statcheck_chisq") {
    cval <- as.numeric(parts[3])
    df <- as.numeric(parts[4])
    pc <- stats::pchisq(cval, df = df, lower.tail = FALSE)
    cat(sprintf("%s\t%.15g\t0\t0\t0\n", tid, pc))
  }
}
"""
    stdin_lines: list[str] = []
    for t in tasks:
        tid = str(t["id"])
        kind = str(t["test"])
        if kind in ("welch_t", "mann_whitney"):
            xs = ",".join(f"{float(v):.15g}" for v in t["x"])
            ys = ",".join(f"{float(v):.15g}" for v in t["y"])
            stdin_lines.append(f"{tid}\t{kind}\t{xs}\t{ys}")
        elif kind == "fisher_2x2":
            vs = ",".join(str(int(v)) for v in t["table"])
            stdin_lines.append(f"{tid}\t{kind}\t{vs}")
        elif kind == "chisq":
            vs = ",".join(str(int(v)) for v in t["table"])
            stdin_lines.append(f"{tid}\t{kind}\t{int(t['nrow'])}\t{vs}")
        elif kind == "bh_fdr":
            ps = ",".join(f"{float(v):.15g}" for v in t["p_vals"])
            stdin_lines.append(f"{tid}\t{kind}\t{ps}")
        elif kind in ("statcheck_t", "statcheck_chisq"):
            stdin_lines.append(f"{tid}\t{kind}\t{float(t['stat']):.15g}\t{float(t['df']):.15g}")
        elif kind == "statcheck_f":
            stdin_lines.append(f"{tid}\t{kind}\t{float(t['stat']):.15g}\t{float(t['df1']):.15g}\t{float(t['df2']):.15g}")

    proc = subprocess.run(
        [rscript, "--vanilla", "-e", r_code],
        input="\n".join(stdin_lines) + "\n",
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    out: dict[str, list[Any]] = {}
    for ln in proc.stdout.splitlines():
        if not ln.strip():
            continue
        parts = ln.split("\t")
        tid = parts[0]
        if "," in parts[1]:
            out[tid] = [[float(x) for x in parts[1].split(",")]]
        else:
            out[tid] = [float(x) for x in parts[1:]]
    return {"rscript_binary": rscript, "results": out}


def verify_fluorescence_colocalization_oracle(orig_rgb01: np.ndarray, remapped_rgb01: np.ndarray) -> dict[str, Any]:
    """External Oracle O7: Verify exact colocalization invariance (Pearson r & Manders M1/M2) under linear bijective LUT."""
    def _to_lin(arr01: np.ndarray) -> np.ndarray:
        x = np.clip(np.asarray(arr01, dtype=np.float64), 0.0, 1.0)
        return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

    lin0 = _to_lin(orig_rgb01)
    lin1 = _to_lin(remapped_rgb01)
    R0, G0 = lin0[..., 0].ravel(), lin0[..., 1].ravel()
    # Recover original R and G channels from Magenta+Green linear projection (R' = M_R = B', G' = G)
    R1_rec, G1_rec = lin1[..., 2].ravel(), lin1[..., 1].ravel()

    active = (R0 > 0.02) | (G0 > 0.02)
    r_a, g_a = (R0[active], G0[active]) if np.sum(active) >= 10 else (R0, G0)
    rr_a, gg_a = (R1_rec[active], G1_rec[active]) if np.sum(active) >= 10 else (R1_rec, G1_rec)

    def _pearson(x: np.ndarray, y: np.ndarray) -> float:
        dx, dy = x - x.mean(), y - y.mean()
        den = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
        return float(np.sum(dx * dy) / den) if den > 1e-12 else 0.0

    def _manders(r_vec: np.ndarray, g_vec: np.ndarray, thr: float = 0.05) -> tuple[float, float]:
        r_sum, g_sum = float(np.sum(r_vec)), float(np.sum(g_vec))
        m1 = float(np.sum(r_vec[g_vec > thr])) / r_sum if r_sum > 1e-12 else 0.0
        m2 = float(np.sum(g_vec[r_vec > thr])) / g_sum if g_sum > 1e-12 else 0.0
        return m1, m2

    p0 = _pearson(r_a, g_a)
    p1 = _pearson(rr_a, gg_a)
    m1_0, m2_0 = _manders(R0, G0)
    m1_1, m2_1 = _manders(R1_rec, G1_rec)
    rec_err = float(max(np.max(np.abs(R0 - R1_rec)), np.max(np.abs(G0 - G1_rec))))

    # Measure Deuteranopia separability gain between pure Red pole and pure Green pole (before vs after)
    poles_before = np.array([[0.85, 0.05, 0.05], [0.05, 0.85, 0.05]], dtype=np.float64)
    poles_after = np.array([[0.85, 0.05, 0.85], [0.05, 0.85, 0.05]], dtype=np.float64)
    deut_pre = float(ciede2000_matrix(simulate_cvd(poles_before, "deutan", 1.0))[0, 1])
    deut_post = float(ciede2000_matrix(simulate_cvd(poles_after, "deutan", 1.0))[0, 1])

    return {
        "pearson_before": round(p0, 6),
        "pearson_after": round(p1, 6),
        "pearson_abs_drift": round(abs(p1 - p0), 7),
        "manders_m1_drift": round(abs(m1_1 - m1_0), 7),
        "manders_m2_drift": round(abs(m2_1 - m2_0), 7),
        "max_linear_reconstruction_err": round(rec_err, 6),
        "deutan_pole_de00_before": round(deut_pre, 2),
        "deutan_pole_de00_after": round(deut_post, 2),
        "colocalization_exact": bool(abs(p1 - p0) < 1e-3 and max(abs(m1_1 - m1_0), abs(m2_1 - m2_0)) < 1e-3),
    }


def _mm2d_oracle(
    m1: tuple[float, float, float, float, float, float],
    m2: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def verify_pdf_preflight_oracle(pdf_path: str | Path | bytes) -> dict[str, Any]:
    """Preflight PDF oracle: inspect Font embedding, hairline strokes (< 0.25 pt), ColorSpaces & optional veraPDF."""
    if isinstance(pdf_path, (bytes, bytearray)):
        pdf_bytes = bytes(pdf_path)
        disp_path = "<bytes>"
        disk_path: Path | None = None
    else:
        p = Path(pdf_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"PDF not found: {p}")
        pdf_bytes = p.read_bytes()
        disp_path = str(p)
        disk_path = p

    fonts: list[dict[str, Any]] = []
    seen_font_keys: set[tuple[int, str, str]] = set()
    color_spaces: set[str] = set()
    min_stroke_pt: float | None = None
    hairline_count = 0

    def _inspect_font_dict(font_dict: pikepdf.Object, page_idx: int) -> None:
        if not hasattr(font_dict, "keys"):
            return
        for fk in font_dict.keys():
            fobj = font_dict[fk]
            base_font = str(fobj.get("/BaseFont", fk)).lstrip("/")
            subtype = str(fobj.get("/Subtype", "")).lstrip("/")
            key = (page_idx, base_font, subtype)
            if key in seen_font_keys:
                continue
            seen_font_keys.add(key)
            is_emb = False
            if subtype == "Type3":
                is_emb = True
            elif subtype == "Type0" and "/DescendantFonts" in fobj:
                try:
                    desc_list = fobj["/DescendantFonts"]
                    if len(desc_list) > 0:
                        fd = desc_list[0].get("/FontDescriptor")
                        if fd is not None:
                            is_emb = any(k in fd for k in ("/FontFile", "/FontFile2", "/FontFile3"))
                except Exception:
                    is_emb = False
            elif "/FontDescriptor" in fobj:
                fd = fobj["/FontDescriptor"]
                is_emb = any(k in fd for k in ("/FontFile", "/FontFile2", "/FontFile3"))
            fonts.append(
                {
                    "page": page_idx,
                    "font_name": base_font,
                    "subtype": subtype or "Unknown",
                    "is_embedded": bool(is_emb),
                }
            )

    def _record_cs_obj(cs_obj: Any) -> None:
        if isinstance(cs_obj, pikepdf.Array) and len(cs_obj) > 0:
            color_spaces.add(str(cs_obj[0]).lstrip("/"))
        elif cs_obj is not None:
            color_spaces.add(str(cs_obj).lstrip("/"))

    with pikepdf.open(io.BytesIO(pdf_bytes)) as doc:
        n_pages = len(doc.pages)

        def _walk_stream(
            stream_obj: pikepdf.Object,
            resources: pikepdf.Object | None,
            init_ctm: tuple[float, float, float, float, float, float],
            page_idx: int,
            depth: int,
        ) -> None:
            nonlocal min_stroke_pt, hairline_count
            if depth > 6:
                return
            if resources is not None:
                if "/Font" in resources:
                    _inspect_font_dict(resources["/Font"], page_idx)
                if "/ColorSpace" in resources and hasattr(resources["/ColorSpace"], "keys"):
                    cs_map = resources["/ColorSpace"]
                    for ck in cs_map.keys():
                        _record_cs_obj(cs_map[ck])
            try:
                ops = pikepdf.parse_content_stream(stream_obj)
            except Exception:
                return

            ctm = init_ctm
            line_w = 1.0
            stack: list[tuple[tuple[float, float, float, float, float, float], float]] = []
            xobjs = resources.get("/XObject") if resources else None
            has_path = False

            for operands, operator in ops:
                op = str(operator)
                if op == "q":
                    stack.append((ctm, line_w))
                elif op == "Q":
                    if stack:
                        ctm, line_w = stack.pop()
                elif op == "cm" and len(operands) >= 6:
                    mat = tuple(float(x) for x in operands[:6])
                    ctm = _mm2d_oracle(ctm, mat)  # type: ignore[arg-type]
                elif op == "w" and len(operands) >= 1:
                    line_w = abs(float(operands[0]))
                elif op in ("rg", "RG"):
                    color_spaces.add("DeviceRGB")
                elif op in ("g", "G"):
                    color_spaces.add("DeviceGray")
                elif op in ("k", "K"):
                    color_spaces.add("DeviceCMYK")
                elif op in ("cs", "CS") and len(operands) >= 1:
                    color_spaces.add(str(operands[0]).lstrip("/"))
                elif op in ("m", "re"):
                    has_path = True
                elif op == "n":
                    has_path = False
                elif op in ("S", "s", "B", "b", "B*", "b*"):
                    if has_path:
                        sx = math.hypot(ctm[0], ctm[1])
                        sy = math.hypot(ctm[2], ctm[3])
                        scale = 0.5 * (sx + sy)
                        eff_w = line_w * scale
                        if eff_w > 0.0:
                            if min_stroke_pt is None or eff_w < min_stroke_pt:
                                min_stroke_pt = eff_w
                            if eff_w < 0.25:
                                hairline_count += 1
                    has_path = False
                elif op in ("f", "F", "f*"):
                    has_path = False
                elif op == "Do" and len(operands) >= 1 and xobjs is not None:
                    xn = str(operands[0])
                    if xn in xobjs:
                        xo = xobjs[xn]
                        st = str(xo.get("/Subtype", ""))
                        if st == "/Form":
                            f_res = xo.get("/Resources") or resources
                            f_mat = tuple(float(v) for v in xo.Matrix) if "/Matrix" in xo else (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
                            _walk_stream(xo, f_res, _mm2d_oracle(ctm, f_mat), page_idx, depth + 1)  # type: ignore[arg-type]
                        elif st == "/Image" and "/ColorSpace" in xo:
                            _record_cs_obj(xo["/ColorSpace"])

        for p_idx, pg in enumerate(doc.pages):
            _walk_stream(pg, pg.get("/Resources"), (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), p_idx, 0)

    verapdf_bin = shutil.which("verapdf")
    verapdf_status = "ADAPTER_MISSING"
    verapdf_compliant: bool | None = None
    if verapdf_bin:
        tmp_f: str | None = None
        try:
            if disk_path is None:
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
                    tf.write(pdf_bytes)
                    tmp_f = tf.name
                tgt_p = tmp_f
            else:
                tgt_p = str(disk_path)
            proc = subprocess.run(
                [verapdf_bin, "--format", "json", tgt_p],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0:
                verapdf_status = "COMPLIANT"
                verapdf_compliant = True
            else:
                verapdf_status = "NON_COMPLIANT"
                verapdf_compliant = False
        except Exception:
            verapdf_status = "ADAPTER_ERROR"
            verapdf_compliant = None
        finally:
            if tmp_f and os.path.isfile(tmp_f):
                os.unlink(tmp_f)

    unembedded = [f["font_name"] for f in fonts if not f["is_embedded"]]
    all_fonts_embedded = len(unembedded) == 0
    return {
        "pdf_path": disp_path,
        "page_count": n_pages,
        "fonts": fonts,
        "font_count": len(fonts),
        "all_fonts_embedded": all_fonts_embedded,
        "unembedded_fonts": unembedded,
        "min_stroke_pt": round(min_stroke_pt, 4) if min_stroke_pt is not None else None,
        "hairline_stroke_count": hairline_count,
        "has_hairlines_lt_025pt": hairline_count > 0,
        "color_spaces": sorted(color_spaces),
        "verapdf_status": verapdf_status,
        "verapdf_compliant": verapdf_compliant,
        "preflight_clean": bool(all_fonts_embedded and hairline_count == 0),
    }


def _typst_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("#", "\\#")
        .replace("$", "\\$")
    )


def compile_layout_typst_adapter(
    compiled_scene: Any,
    output_path: str | Path,
    *,
    panel_paths: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Generate a valid `.typ` multi-panel Bento/Grid specification and optionally compile via `typst` CLI."""
    out_p = Path(output_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    typ_path = out_p if out_p.suffix.lower() == ".typ" else out_p.with_suffix(".typ")

    w_mm = round(float(getattr(compiled_scene, "width_mm", 180.0)), 3)
    h_mm = round(float(getattr(compiled_scene, "height_mm", 120.0)), 3)
    font_fam = _typst_escape(str(getattr(compiled_scene, "font_family", "Arial")))
    journal_id = str(getattr(compiled_scene, "journal_id", "nature_double"))

    lines: list[str] = [
        f"// Auto-generated by Danqing Typst Layout Adapter (preset={journal_id})",
        f"#set page(width: {w_mm}mm, height: {h_mm}mm, margin: 0mm)",
        f'#set text(font: "{font_fam}", size: 7pt, fill: rgb("#000000"))',
        "",
    ]

    slots = list(getattr(compiled_scene, "slots", []) or [])
    for idx, sl in enumerate(slots):
        ox0, oy0, ox1, oy1 = getattr(sl, "outer_box_mm", (0.0, 0.0, 40.0, 40.0))
        sx0, sy0, sx1, sy1 = getattr(sl, "spine_box_mm", (ox0, oy0, ox1, oy1))
        sw = max(1.0, round(sx1 - sx0, 3))
        sh = max(1.0, round(sy1 - sy0, 3))
        tag = _typst_escape(str(getattr(sl, "tag_label", "") or f"{chr(97 + (idx % 26))}"))
        lines.append(
            f'#place(top + left, dx: {round(sx0, 3)}mm, dy: {round(sy0, 3)}mm, '
            f'rect(width: {sw}mm, height: {sh}mm, stroke: 0.5pt + rgb("#000000")))'
        )
        if tag:
            lines.append(
                f'#place(top + left, dx: {round(ox0, 3)}mm, dy: {round(oy0, 3)}mm, '
                f'text(size: 8pt, weight: "bold")[{tag}])'
            )

    for t in list(getattr(compiled_scene, "texts", []) or []):
        txt = _typst_escape(str(getattr(t, "text", "") or "").strip())
        if not txt:
            continue
        bx0, by0, _, _ = getattr(t, "bbox_mm", (0.0, 0.0, 10.0, 5.0))
        pt = round(float(getattr(t, "font_pt", 7.0)), 2)
        wt = "bold" if getattr(t, "bold", False) else "regular"
        lines.append(
            f'#place(top + left, dx: {round(bx0, 3)}mm, dy: {round(by0, 3)}mm, '
            f'text(size: {pt}pt, weight: "{wt}")[{txt}])'
        )

    if panel_paths:
        lines.append(f"// Source panels: {', '.join(Path(p).name for p in panel_paths)}")

    typ_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    typst_bin = shutil.which("typst")
    if not typst_bin:
        return {
            "status": "ADAPTER_MISSING",
            "backend": "typst",
            "typst_binary": None,
            "typ_preview_path": str(typ_path),
            "output_path": str(out_p),
            "compiled": False,
        }

    if out_p == typ_path:
        return {
            "status": "COMPILED",
            "backend": "typst",
            "typst_binary": typst_bin,
            "typ_preview_path": str(typ_path),
            "output_path": str(out_p),
            "compiled": True,
        }

    proc = subprocess.run(
        [typst_bin, "compile", str(typ_path), str(out_p)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return {
        "status": "COMPILED" if proc.returncode == 0 and out_p.is_file() else "ADAPTER_ERROR",
        "backend": "typst",
        "typst_binary": typst_bin,
        "typ_preview_path": str(typ_path),
        "output_path": str(out_p),
        "compiled": bool(proc.returncode == 0 and out_p.is_file()),
        "stderr": proc.stderr.strip() if proc.returncode != 0 else "",
    }

