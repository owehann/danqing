"""Empirical Nature/Cell Vector-PDF Physics Prior & Visual Saliency Audit (`danqing.nature_prior`).

100% Apache-2.0 clean: built strictly on `pikepdf` (MPL-2.0), `pypdfium2` (Apache-2.0/BSD),
`danqing.pdf_engine`, `danqing.color_science` (OKLCH), NumPy, SciPy, and Pillow — zero GPL/AGPL code.

Provides:
1. `extract_pdf_vector_physics(pdf_path)`: Extracts 12 objective vector-stream & print-physics
   observables directly from published Nature/Cell PDFs or Danqing-generated PDFs.
2. `compute_saliency_focus_score(png_path)`: Pure NumPy/SciPy Hou & Zhang (2007) Spectral Residual
   Visual Saliency to verify visual salience lands on data rather than outer chrome/titles.
3. `audit_pdf_against_journal_prior(pdf_path, profile="nature")`: Quantifies exact 12-D distance
   and 0–100 Publication Vector Physics Score against the distilled real-journal vector manifold.
"""

from __future__ import annotations

import decimal
import io
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pikepdf
import pypdfium2 as pdfium
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter

from .color_science import hex_to_oklch, srgb01_to_hex
from .pdf_engine import PDFIUM_LOCK, render_pdf_page_to_pil

PT_TO_MM = 25.4 / 72.0
DATA_DIR = Path(__file__).resolve().parent / "data"

_EDITORIAL_SANS_RE = re.compile(
    r"(?:helvetica|arial|harding|myriad|univers|frutiger|calibri|liberation|nimbus|inter|sourcesans|ibmplex|sfpro|avenir|gill|futura|proxima|roboto|open\s*sans)",
    re.IGNORECASE,
)
_DEJAVU_RE = re.compile(r"dejavu", re.IGNORECASE)
_BOLD_FONT_RE = re.compile(r"(?:bold|semibold|demi|heavy|black|medium|bd\b|[-_]b\b)", re.IGNORECASE)
_ITALIC_FONT_RE = re.compile(r"(?:italic|oblique|slant|[-_]it\b|[-_]i\b|mathit)", re.IGNORECASE)
_SYMBOL_FONT_RE = re.compile(r"(?:symbol|zapf|dingbat|cmmi|cmsy|cmex|stix|cambria\s*math)", re.IGNORECASE)

_E_NOTATION_RE = re.compile(r"\b\d+(?:\.\d+)?[eE][-+]0?\d+\b")
_SNAKE_CASE_RE = re.compile(r"\b([A-Za-z]{2,}_[a-z][A-Za-z0-9_]*)\b")
_ALLOWED_SNAKE_PREFIXES = (
    "go_",
    "kegg_",
    "hallmark_",
    "reactome_",
    "hla_",
    "il_",
    "cd_",
    "ifn_",
    "tnf_",
    "tgf_",
    "mt_",
    "rpl_",
    "rps_",
)

# Conservative fallback bounds used only if distilled JSON prior is absent
_FALLBACK_PRIOR: dict[str, Any] = {
    "profile": "nature",
    "n_pdfs": 0,
    "source": "fallback_editorial_spec",
    "font_size_pt": {"p25": 5.5, "p50": 7.0, "p75": 8.5, "iqr": 3.0},
    "bold_text_fraction": {"p25": 0.02, "p50": 0.10, "p75": 0.22, "iqr": 0.20},
    "italic_text_fraction": {"p25": 0.01, "p50": 0.06, "p75": 0.18, "iqr": 0.17},
    "stroke_width_pt": {"p25": 0.25, "p50": 0.42, "p75": 0.65, "iqr": 0.40},
    "fill_oklch_chroma_median": {"p25": 0.06, "p50": 0.105, "p75": 0.145, "iqr": 0.085},
    "chroma_area_product_p90": {"p25": 0.03, "p50": 0.065, "p75": 0.115, "iqr": 0.085},
    "whitespace_fraction": {"p25": 0.60, "p50": 0.78, "p75": 0.90, "iqr": 0.30},
}


def _strip_subset_prefix(basefont: str) -> str:
    s = str(basefont or "").lstrip("/")
    if "+" in s and len(s.split("+", 1)[0]) == 6:
        return s.split("+", 1)[1]
    return s


def _cmyk_to_rgb01(c: float, m: float, y: float, k: float) -> tuple[float, float, float]:
    r = max(0.0, min(1.0, (1.0 - c) * (1.0 - k)))
    g = max(0.0, min(1.0, (1.0 - m) * (1.0 - k)))
    b = max(0.0, min(1.0, (1.0 - y) * (1.0 - k)))
    return (r, g, b)


def _mul_ctm(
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


def _ctm_scale(m: tuple[float, float, float, float, float, float]) -> float:
    a, b, c, d, _, _ = m
    sx = math.hypot(a, b)
    sy = math.hypot(c, d)
    if sx <= 1e-9 or sy <= 1e-9:
        return max(sx, sy, 1.0)
    return math.sqrt(sx * sy)


def _collect_font_table(
    resources: Any,
    out_fonts: dict[str, dict[str, Any]],
) -> None:
    if not resources or "/Font" not in resources:
        return
    try:
        font_dict = resources["/Font"]
        for k, f_obj in font_dict.items():
            key = str(k)
            try:
                subtype = str(f_obj.get("/Subtype", "")).lstrip("/")
                basefont = _strip_subset_prefix(str(f_obj.get("/BaseFont", "")))
                fd = f_obj.get("/FontDescriptor")
                desc_basefont = ""
                desc_fd = None
                is_cid_2byte = False
                if subtype.lower() == "type0":
                    enc = str(f_obj.get("/Encoding", "")).lower()
                    if "identity" in enc or "utf" in enc or "ucs" in enc:
                        is_cid_2byte = True
                    desc_arr = f_obj.get("/DescendantFonts")
                    if desc_arr and len(desc_arr) > 0:
                        try:
                            desc = desc_arr[0]
                            desc_basefont = _strip_subset_prefix(str(desc.get("/BaseFont", "")))
                            desc_fd = desc.get("/FontDescriptor")
                        except (AttributeError, KeyError, TypeError, ValueError, pikepdf.PdfError):
                            pass
                eff_fd = fd or desc_fd
                font_name = _strip_subset_prefix(str(eff_fd.get("/FontName", ""))) if eff_fd else ""
                full_name = basefont or desc_basefont or font_name or key
                combined_name = " ".join(s for s in (basefont, desc_basefont, font_name) if s) or full_name
                flags = int(eff_fd.get("/Flags", 0)) if (eff_fd and "/Flags" in eff_fd) else 0
                has_explicit_weight = bool(eff_fd and "/FontWeight" in eff_fd)
                weight = float(eff_fd.get("/FontWeight", 400)) if has_explicit_weight else 400.0
                stem_v = float(eff_fd.get("/StemV", 0)) if (eff_fd and "/StemV" in eff_fd) else 0.0
                force_bold_flag = bool(flags & (1 << 18))
                is_italic = bool((flags & 64) or _ITALIC_FONT_RE.search(combined_name))
                name_is_bold = bool(_BOLD_FONT_RE.search(combined_name))
                stem_is_bold = (stem_v >= 120.0) and (not has_explicit_weight or weight >= 600.0)
                is_bold = bool((weight >= 600.0) or force_bold_flag or name_is_bold or stem_is_bold)
                is_editorial_sans = bool(_EDITORIAL_SANS_RE.search(combined_name))
                is_dejavu = bool(_DEJAVU_RE.search(combined_name))
                is_symbol = bool(_SYMBOL_FONT_RE.search(combined_name))
                out_fonts[key] = {
                    "name": full_name,
                    "subtype": subtype,
                    "is_type3": subtype.lower() == "type3",
                    "is_cid_2byte": is_cid_2byte,
                    "is_bold": is_bold,
                    "is_italic": is_italic,
                    "is_editorial_sans": is_editorial_sans,
                    "is_dejavu": is_dejavu,
                    "is_symbol": is_symbol,
                }
            except (AttributeError, KeyError, TypeError, ValueError, pikepdf.PdfError):
                continue
    except Exception:
        return


def _extract_visible_text_hygiene(pdf_bytes: bytes, page_index: int = 0) -> dict[str, Any]:
    e_leaks: list[str] = []
    snake_leaks: list[str] = []
    char_count = 0
    with PDFIUM_LOCK:
        doc = pdfium.PdfDocument(pdf_bytes)
        try:
            if page_index < 0 or page_index >= len(doc):
                return {"char_count": 0, "e_notation_leaks": [], "raw_snake_case_leaks": []}
            page = doc[page_index]
            tp = page.get_textpage()
            try:
                txt = tp.get_text_bounded() or ""
            finally:
                tp.close()
                page.close()
        finally:
            doc.close()

    char_count = len(txt.strip())
    for m in _E_NOTATION_RE.finditer(txt):
        tok = m.group(0)
        if tok not in e_leaks:
            e_leaks.append(tok)
    for m in _SNAKE_CASE_RE.finditer(txt):
        tok = m.group(1)
        low = tok.lower()
        if any(low.startswith(pref) for pref in _ALLOWED_SNAKE_PREFIXES):
            continue
        if len(tok) <= 4:
            continue
        if tok not in snake_leaks:
            snake_leaks.append(tok)
    return {
        "char_count": char_count,
        "e_notation_leaks": e_leaks[:12],
        "raw_snake_case_leaks": snake_leaks[:12],
    }


def _analyze_single_pdf_page(
    pdf: pikepdf.Pdf,
    pdf_bytes: bytes,
    page_index: int,
) -> dict[str, Any]:
    page = pdf.pages[page_index]
    mb = [float(v) for v in page.MediaBox]
    page_w = max(1.0, abs(mb[2] - mb[0]))
    page_h = max(1.0, abs(mb[3] - mb[1]))
    page_area = page_w * page_h

    font_catalog: dict[str, dict[str, Any]] = {}
    _collect_font_table(page.obj.get("/Resources"), font_catalog)

    font_sizes: list[float] = []
    bold_chars = 0
    italic_chars = 0
    editorial_sans_chars = 0
    dejavu_chars = 0
    total_text_chars = 0
    stroke_widths: list[float] = []
    colored_fill_chromas: list[float] = []
    colored_fill_lightness: list[float] = []
    chroma_area_vals: list[float] = []
    achromatic_ink_area = 0.0
    total_ink_area = 0.0
    vector_ops = 0

    def _walk_stream(
        stream_obj: Any,
        resources: Any,
        init_ctm: tuple[float, float, float, float, float, float],
        depth: int = 0,
    ) -> None:
        nonlocal bold_chars, italic_chars, editorial_sans_chars, dejavu_chars, total_text_chars
        nonlocal achromatic_ink_area, total_ink_area, vector_ops

        if depth > 8:
            return
        local_fonts = dict(font_catalog)
        _collect_font_table(resources, local_fonts)
        font_catalog.update(local_fonts)

        try:
            instructions = pikepdf.parse_content_stream(stream_obj)
        except Exception:
            return

        ctm = init_ctm
        lw = 1.0
        fill_rgb = (0.0, 0.0, 0.0)
        stroke_rgb = (0.0, 0.0, 0.0)
        cur_font_key = ""
        cur_font_size = 0.0
        text_render_mode = 0
        tm_scale = 1.0
        stack: list[tuple[tuple[float, float, float, float, float, float], float, tuple[float, float, float], tuple[float, float, float], str, float, int]] = []
        path_pts: list[tuple[float, float]] = []
        rect_areas: list[float] = []

        def _record_fill(area_pt2: float) -> None:
            nonlocal achromatic_ink_area, total_ink_area
            if area_pt2 <= 0.01:
                return
            r, g, b = fill_rgb
            if r > 0.985 and g > 0.985 and b > 0.985:
                return  # white canvas / hollow fill
            norm_a = min(1.0, area_pt2 / page_area)
            if norm_a > 0.88:
                return  # full-page background rect
            hx = srgb01_to_hex((r, g, b))
            L, C, _ = hex_to_oklch(hx)
            total_ink_area += norm_a
            if C < 0.04:
                achromatic_ink_area += norm_a
            else:
                colored_fill_chromas.append(float(C))
                colored_fill_lightness.append(float(L))
                chroma_area_vals.append(float(C) * (max(norm_a, 1e-6) ** 0.22))

        for operands, operator in instructions:
            op = str(operator)
            if op == "q":
                stack.append((ctm, lw, fill_rgb, stroke_rgb, cur_font_key, cur_font_size, text_render_mode))
            elif op == "Q":
                if stack:
                    ctm, lw, fill_rgb, stroke_rgb, cur_font_key, cur_font_size, text_render_mode = stack.pop()
            elif op == "cm" and len(operands) == 6:
                try:
                    m2 = tuple(float(x) for x in operands)
                    ctm = _mul_ctm(ctm, m2)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    pass
            elif op == "w" and len(operands) >= 1:
                try:
                    lw = max(0.0, float(operands[0]))
                except (TypeError, ValueError, IndexError):
                    pass
            elif op == "rg" and len(operands) == 3:
                try:
                    fill_rgb = tuple(max(0.0, min(1.0, float(x))) for x in operands)  # type: ignore[assignment]
                except (TypeError, ValueError):
                    pass
            elif op == "RG" and len(operands) == 3:
                try:
                    stroke_rgb = tuple(max(0.0, min(1.0, float(x))) for x in operands)  # type: ignore[assignment]
                except (TypeError, ValueError):
                    pass
            elif op == "g" and len(operands) == 1:
                try:
                    gv = max(0.0, min(1.0, float(operands[0])))
                    fill_rgb = (gv, gv, gv)
                except (TypeError, ValueError, IndexError):
                    pass
            elif op == "G" and len(operands) == 1:
                try:
                    gv = max(0.0, min(1.0, float(operands[0])))
                    stroke_rgb = (gv, gv, gv)
                except (TypeError, ValueError, IndexError):
                    pass
            elif op == "k" and len(operands) == 4:
                try:
                    fill_rgb = _cmyk_to_rgb01(*(float(x) for x in operands))
                except (TypeError, ValueError):
                    pass
            elif op == "K" and len(operands) == 4:
                try:
                    stroke_rgb = _cmyk_to_rgb01(*(float(x) for x in operands))
                except (TypeError, ValueError):
                    pass
            elif op in ("sc", "scn"):
                nums = [float(x) for x in operands if isinstance(x, (int, float, decimal.Decimal))]
                if len(nums) == 3:
                    fill_rgb = tuple(max(0.0, min(1.0, v)) for v in nums)  # type: ignore[assignment]
                elif len(nums) == 4:
                    fill_rgb = _cmyk_to_rgb01(*nums)
                elif len(nums) == 1:
                    gv = max(0.0, min(1.0, nums[0]))
                    fill_rgb = (gv, gv, gv)
            elif op == "re" and len(operands) == 4:
                try:
                    x, y, rw, rh = (float(v) for v in operands)
                    sc = _ctm_scale(ctm)
                    rect_areas.append(abs(rw * rh) * (sc * sc))
                except (TypeError, ValueError):
                    pass
            elif op in ("m", "l") and len(operands) == 2:
                try:
                    path_pts.append((float(operands[0]), float(operands[1])))
                except (TypeError, ValueError, IndexError):
                    pass
            elif op == "c" and len(operands) == 6:
                try:
                    path_pts.append((float(operands[4]), float(operands[5])))
                except (TypeError, ValueError, IndexError):
                    pass
            elif op in ("S", "s", "B", "B*", "b", "b*", "f", "F", "f*"):
                vector_ops += 1
                eff_w = lw * _ctm_scale(ctm)
                if op in ("S", "s", "B", "B*", "b", "b*") and 0.05 <= eff_w <= 6.0:
                    stroke_widths.append(float(eff_w))
                if op in ("f", "F", "f*", "B", "B*", "b", "b*"):
                    if rect_areas:
                        for ra in rect_areas:
                            _record_fill(ra)
                    elif len(path_pts) >= 3:
                        xs = [p[0] for p in path_pts]
                        ys = [p[1] for p in path_pts]
                        sc = _ctm_scale(ctm)
                        bb_a = max(0.0, (max(xs) - min(xs)) * (max(ys) - min(ys))) * (sc * sc) * 0.65
                        _record_fill(bb_a)
                path_pts.clear()
                rect_areas.clear()
            elif op == "n":
                path_pts.clear()
                rect_areas.clear()
            elif op == "BT":
                tm_scale = 1.0
            elif op == "Tm" and len(operands) == 6:
                try:
                    a, b, c, d = (float(operands[i]) for i in range(4))
                    tm_scale = math.sqrt(max(1e-9, math.hypot(a, b) * math.hypot(c, d)))
                except Exception:
                    tm_scale = 1.0
            elif op == "Tf" and len(operands) == 2:
                cur_font_key = str(operands[0])
                try:
                    cur_font_size = abs(float(operands[1]))
                except Exception:
                    cur_font_size = 0.0
            elif op == "Tr" and len(operands) >= 1:
                try:
                    text_render_mode = int(operands[0])
                except Exception:
                    text_render_mode = 0
            elif op in ("Tj", "TJ", "'", '"'):
                n_ch = 0
                if op == "TJ" and operands and isinstance(operands[0], pikepdf.Array):
                    for item in operands[0]:
                        if isinstance(item, pikepdf.String):
                            n_ch += len(bytes(item))
                elif operands and isinstance(operands[0], pikepdf.String):
                    n_ch = len(bytes(operands[0]))
                fmeta = local_fonts.get(cur_font_key, {})
                if fmeta.get("is_cid_2byte", False) and n_ch >= 2:
                    n_ch = max(1, n_ch // 2)
                n_ch = max(1, min(n_ch, 400))
                eff_pt = cur_font_size * tm_scale * _ctm_scale(ctm)
                if 1.5 <= eff_pt <= 72.0 and not fmeta.get("is_symbol", False):
                    font_sizes.append(float(eff_pt))
                    total_text_chars += n_ch
                    if fmeta.get("is_bold", False) or text_render_mode == 2:
                        bold_chars += n_ch
                    if fmeta.get("is_italic", False):
                        italic_chars += n_ch
                    if fmeta.get("is_editorial_sans", False):
                        editorial_sans_chars += n_ch
                    if fmeta.get("is_dejavu", False):
                        dejavu_chars += n_ch
            elif op == "Do" and operands and resources and "/XObject" in resources:
                try:
                    x_key = str(operands[0])
                    xo = resources["/XObject"].get(x_key)
                    if xo is not None and str(xo.get("/Subtype", "")) == "/Form":
                        fm = xo.get("/Matrix")
                        form_ctm = ctm
                        if fm and len(fm) == 6:
                            form_ctm = _mul_ctm(ctm, tuple(float(v) for v in fm))  # type: ignore[arg-type]
                        _walk_stream(xo, xo.get("/Resources") or resources, form_ctm, depth + 1)
                except (AttributeError, KeyError, TypeError, ValueError, pikepdf.PdfError):
                    pass

    _walk_stream(page, page.obj.get("/Resources"), (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), 0)

    # Whitespace fraction from PDFium 1.25x render
    whitespace_frac = float("nan")
    try:
        pil = render_pdf_page_to_pil(pdf_bytes, page_index=page_index, scale=1.25)
        arr = np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0
        lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        whitespace_frac = float(np.mean(lum > 0.97))
    except Exception:
        whitespace_frac = 0.75

    hygiene = _extract_visible_text_hygiene(pdf_bytes, page_index=page_index)
    type3_fonts = [v["name"] for v in font_catalog.values() if v.get("is_type3")]
    unique_fonts = sorted({v["name"] for v in font_catalog.values() if v.get("name")})

    def _pcts(vals: list[float]) -> dict[str, float | None]:
        if not vals:
            return {"p10": None, "p50": None, "p90": None}
        a = np.asarray(vals, dtype=float)
        return {
            "p10": round(float(np.percentile(a, 10)), 4),
            "p50": round(float(np.percentile(a, 50)), 4),
            "p90": round(float(np.percentile(a, 90)), 4),
        }

    return {
        "page_index": page_index,
        "media_width_mm": round(page_w * PT_TO_MM, 2),
        "media_height_mm": round(page_h * PT_TO_MM, 2),
        "vector_ops": vector_ops,
        "text_chars_stream": total_text_chars,
        "total_text_chars": total_text_chars,
        "bold_chars": bold_chars,
        "font_families": unique_fonts,
        "type3_font_count": len(type3_fonts),
        "editorial_sans_fraction": round(editorial_sans_chars / max(1, total_text_chars), 4),
        "dejavu_fraction": round(dejavu_chars / max(1, total_text_chars), 4),
        "font_size_pt": _pcts(font_sizes),
        "bold_text_fraction": round(bold_chars / max(1, total_text_chars), 4),
        "italic_text_fraction": round(italic_chars / max(1, total_text_chars), 4),
        "stroke_width_pt": _pcts(stroke_widths),
        "fill_oklch_chroma": _pcts(colored_fill_chromas),
        "fill_oklch_lightness": _pcts(colored_fill_lightness),
        "chroma_area_product": _pcts(chroma_area_vals),
        "achromatic_area_fraction": round(achromatic_ink_area / max(1e-9, total_ink_area), 4)
        if total_ink_area > 0
        else 1.0,
        "whitespace_fraction": round(whitespace_frac, 4),
        "e_notation_leaks": hygiene["e_notation_leaks"],
        "raw_snake_case_leaks": hygiene["raw_snake_case_leaks"],
        "colored_fill_count": len(colored_fill_chromas),
    }


def extract_pdf_vector_physics(
    pdf_path: str | Path,
    *,
    max_pages: int = 8,
    min_vector_ops_for_multipage: int = 40,
) -> dict[str, Any]:
    """Extract 12-D vector physics from a single-page figure PDF or figure-rich journal PDF."""
    p = Path(pdf_path)
    pdf_bytes = p.read_bytes()
    with pikepdf.open(io.BytesIO(pdf_bytes)) as pdf:
        n_pages = len(pdf.pages)
        if n_pages == 1:
            page_stats = [_analyze_single_pdf_page(pdf, pdf_bytes, 0)]
        else:
            # Sample pages (skip page 0 title page if multi-page article; sample evenly up to max_pages)
            cand_idxs = list(range(1, n_pages)) if n_pages > 2 else list(range(n_pages))
            if len(cand_idxs) > max_pages:
                step = max(1, len(cand_idxs) // max_pages)
                cand_idxs = cand_idxs[::step][:max_pages]
            page_stats = []
            for idx in cand_idxs:
                st = _analyze_single_pdf_page(pdf, pdf_bytes, idx)
                if st["vector_ops"] >= min_vector_ops_for_multipage:
                    page_stats.append(st)
            if not page_stats:
                page_stats = [_analyze_single_pdf_page(pdf, pdf_bytes, min(1, n_pages - 1))]

    # Pick the most vector-rich page for single-page telemetry while aggregating across vector pages
    primary = max(page_stats, key=lambda d: d["vector_ops"])
    def _med_key(getter: Any) -> float | None:
        vals = [getter(s) for s in page_stats]
        vals = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
        return round(float(np.median(vals)), 4) if vals else None

    return {
        "pdf_path": str(p),
        "n_pages_total": n_pages,
        "n_vector_pages_analyzed": len(page_stats),
        "media_width_mm": primary["media_width_mm"],
        "media_height_mm": primary["media_height_mm"],
        "vector_ops": int(sum(s["vector_ops"] for s in page_stats)),
        "text_chars_stream": int(sum(int(s.get("text_chars_stream") or 0) for s in page_stats)),
        "total_text_chars": int(sum(int(s.get("total_text_chars") or s.get("text_chars_stream") or 0) for s in page_stats)),
        "bold_chars": int(sum(int(s.get("bold_chars") or 0) for s in page_stats)),
        "font_families": sorted({f for s in page_stats for f in s["font_families"]}),
        "type3_font_count": int(sum(s["type3_font_count"] for s in page_stats)),
        "editorial_sans_fraction": _med_key(lambda s: s["editorial_sans_fraction"]) or 0.0,
        "dejavu_fraction": _med_key(lambda s: s["dejavu_fraction"]) or 0.0,
        "font_size_pt_median": _med_key(lambda s: s["font_size_pt"]["p50"]),
        "font_size_pt_p10": _med_key(lambda s: s["font_size_pt"]["p10"]),
        "font_size_pt_p90": _med_key(lambda s: s["font_size_pt"]["p90"]),
        "bold_text_fraction": _med_key(lambda s: s["bold_text_fraction"]) or 0.0,
        "italic_text_fraction": _med_key(lambda s: s["italic_text_fraction"]) or 0.0,
        "stroke_width_pt_median": _med_key(lambda s: s["stroke_width_pt"]["p50"]),
        "stroke_width_pt_p90": _med_key(lambda s: s["stroke_width_pt"]["p90"]),
        "fill_oklch_chroma_median": _med_key(lambda s: s["fill_oklch_chroma"]["p50"]),
        "fill_oklch_chroma_p90": _med_key(lambda s: s["fill_oklch_chroma"]["p90"]),
        "fill_oklch_lightness_median": _med_key(lambda s: s["fill_oklch_lightness"]["p50"]),
        "chroma_area_product_p90": _med_key(lambda s: s["chroma_area_product"]["p90"]),
        "achromatic_area_fraction": _med_key(lambda s: s["achromatic_area_fraction"]) or 0.0,
        "whitespace_fraction": _med_key(lambda s: s["whitespace_fraction"]) or 0.0,
        "e_notation_leaks": sorted({x for s in page_stats for x in s["e_notation_leaks"]})[:12],
        "raw_snake_case_leaks": sorted({x for s in page_stats for x in s["raw_snake_case_leaks"]})[:12],
        "colored_fill_count": int(sum(s["colored_fill_count"] for s in page_stats)),
    }


def compute_saliency_focus_score(png_path: str | Path) -> dict[str, Any]:
    """Hou & Zhang (CVPR 2007) Spectral Residual Visual Saliency on a rendered scientific figure."""
    p = Path(png_path)
    with Image.open(p) as im:
        gray = np.asarray(im.convert("L").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0

    fft = np.fft.fft2(gray)
    amp = np.abs(fft)
    phase = np.angle(fft)
    log_amp = np.log(amp + 1e-8)
    spectral_residual = log_amp - uniform_filter(log_amp, size=3)
    saliency = np.abs(np.fft.ifft2(np.exp(spectral_residual + 1j * phase))) ** 2
    saliency = gaussian_filter(saliency, sigma=5.0)
    smax = float(np.max(saliency))
    if smax > 1e-12:
        saliency = saliency / smax

    thresh = float(np.percentile(saliency, 85))
    top_mask = saliency >= thresh
    sal_top = saliency * top_mask
    total_top = float(np.sum(sal_top)) + 1e-12

    h, w = saliency.shape
    y0, y1 = int(h * 0.11), int(h * 0.90)
    x0, x1 = int(w * 0.10), int(w * 0.92)
    inner_share = float(np.sum(sal_top[y0:y1, x0:x1])) / total_top
    top_title_share = float(np.sum(sal_top[: int(h * 0.11), :])) / total_top

    prob = saliency / (float(np.sum(saliency)) + 1e-12)
    ent = float(-np.sum(prob * np.log2(prob + 1e-12)) / math.log2(h * w))
    return {
        "png_path": str(p),
        "data_region_saliency_share": round(inner_share, 4),
        "top_chrome_saliency_share": round(top_title_share, 4),
        "normalized_saliency_entropy": round(ent, 4),
        "focus_verdict": "DATA-FOCUSED" if (inner_share >= 0.72 and top_title_share <= 0.14) else "CHROME-DISTRACTED",
    }


def load_journal_vector_prior(profile: str = "nature") -> dict[str, Any]:
    key = str(profile or "nature").lower().strip()
    valid = {
        "nature": "nature_vector_prior.json",
        "cell": "cell_vector_prior.json",
        "science": "science_vector_prior.json",
        "clinical": "clinical_vector_prior.json",
    }
    fname = valid.get(key, "nature_vector_prior.json")
    p = DATA_DIR / fname
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    return dict(_FALLBACK_PRIOR, profile=key)


def _band_deviation(val: float | None, band: dict[str, Any]) -> float:
    """Normalized distance outside [p25, p75] in IQR units (0.0 if inside real-journal IQR)."""
    if val is None or math.isnan(float(val)):
        return 0.0
    p25 = float(band.get("p25", 0.0))
    p75 = float(band.get("p75", 1.0))
    iqr = max(float(band.get("iqr", p75 - p25)), 1e-3)
    if p25 <= val <= p75:
        return 0.0
    if val < p25:
        return (p25 - val) / iqr
    return (val - p75) / iqr


def audit_pdf_against_journal_prior(
    pdf_path: str | Path,
    *,
    profile: str = "nature",
    png_path: str | Path | None = None,
) -> dict[str, Any]:
    """Score any PDF against the empirical real Nature/Cell vector-PDF manifold (zero LLM)."""
    prior = load_journal_vector_prior(profile)
    m = extract_pdf_vector_physics(pdf_path, max_pages=1)

    findings: list[dict[str, Any]] = []
    score = 100.0
    devs: dict[str, float] = {}

    # 1. Editorial font compliance (Helvetica/Arial vs DejaVu Matplotlib default)
    if m["dejavu_fraction"] > 0.25:
        pen = min(22.0, 22.0 * m["dejavu_fraction"])
        score -= pen
        findings.append(
            {
                "rule": "DEJAVU_DEFAULT_FONT",
                "severity": "HIGH",
                "detail": f"DejaVu Sans accounts for {m['dejavu_fraction']*100:.1f}% of text; use Helvetica Neue / Arial.",
            }
        )
    elif m["editorial_sans_fraction"] < 0.50 and m["font_families"]:
        score -= 8.0
        findings.append(
            {
                "rule": "NON_EDITORIAL_FONT_FAMILY",
                "severity": "MEDIUM",
                "detail": f"Editorial sans fraction={m['editorial_sans_fraction']:.2f}; fonts={m['font_families'][:5]}",
            }
        )

    # 2. Preflight Type-3 fonts
    if m["type3_font_count"] > 0:
        score -= 15.0
        findings.append(
            {
                "rule": "TYPE3_BITMAP_FONT_DETECTED",
                "severity": "HIGH",
                "detail": f"Found {m['type3_font_count']} Type-3 fonts (uneditable in Illustrator).",
            }
        )

    # 3. Font size band (calibrated against empirical real-journal figure typography)
    fs_band = prior.get("font_size_pt", _FALLBACK_PRIOR["font_size_pt"])
    d_fs = _band_deviation(m["font_size_pt_median"], fs_band)
    devs["font_size_pt"] = round(d_fs, 3)
    if d_fs > 0.5:
        score -= min(14.0, d_fs * 6.0)
        findings.append(
            {
                "rule": "FONT_SIZE_OFF_MANIFOLD",
                "severity": "MEDIUM",
                "detail": f"Median font {m['font_size_pt_median']} pt outside {profile} IQR [{fs_band['p25']}, {fs_band['p75']}] pt.",
            }
        )

    # 4. Bold restraint (real Nature figures keep bold <= ~22%, regular axis titles!)
    b_band = prior.get("bold_text_fraction", _FALLBACK_PRIOR["bold_text_fraction"])
    b_ceil = max(0.24, float(b_band.get("p75", 0.22)) + 0.05)
    d_bold = max(0.0, (m["bold_text_fraction"] - b_ceil) / 0.15)
    devs["bold_text_fraction"] = round(d_bold, 3)
    if m["bold_text_fraction"] > b_ceil:
        score -= min(15.0, d_bold * 8.0)
        findings.append(
            {
                "rule": "EXCESSIVE_BOLD_TYPOGRAPHY",
                "severity": "HIGH",
                "detail": f"Bold text fraction={m['bold_text_fraction']*100:.1f}% exceeds {profile} editorial ceiling ({b_ceil*100:.0f}%).",
            }
        )

    # 5. Stroke hairline band
    sw_band = prior.get("stroke_width_pt", _FALLBACK_PRIOR["stroke_width_pt"])
    d_sw = _band_deviation(m["stroke_width_pt_median"], sw_band)
    devs["stroke_width_pt"] = round(d_sw, 3)
    if d_sw > 0.5:
        score -= min(10.0, d_sw * 5.0)
        findings.append(
            {
                "rule": "STROKE_WEIGHT_OFF_MANIFOLD",
                "severity": "MEDIUM",
                "detail": f"Median stroke {m['stroke_width_pt_median']} pt outside {profile} IQR [{sw_band['p25']}, {sw_band['p75']}] pt.",
            }
        )

    # 6. OKLCH Fill Chroma Restraint
    ch_band = prior.get("fill_oklch_chroma_median", _FALLBACK_PRIOR["fill_oklch_chroma_median"])
    d_ch = _band_deviation(m["fill_oklch_chroma_median"], ch_band)
    devs["fill_oklch_chroma"] = round(d_ch, 3)
    if m["fill_oklch_chroma_median"] is not None and m["fill_oklch_chroma_median"] > max(0.15, float(ch_band.get("p75", 0.145))):
        score -= min(12.0, d_ch * 6.0)
        findings.append(
            {
                "rule": "OVER_SATURATED_FILL_CHROMA",
                "severity": "MEDIUM",
                "detail": f"Median fill OKLCH chroma={m['fill_oklch_chroma_median']:.3f} exceeds {profile} editorial restraint.",
            }
        )

    # 7. Chroma-Area Law (C_i * A_i^0.22)
    ca_band = prior.get("chroma_area_product_p90", _FALLBACK_PRIOR["chroma_area_product_p90"])
    d_ca = _band_deviation(m["chroma_area_product_p90"], ca_band)
    devs["chroma_area_p90"] = round(d_ca, 3)
    if d_ca > 0.6 and (m["chroma_area_product_p90"] or 0.0) > float(ca_band.get("p75", 0.115)):
        score -= min(10.0, d_ca * 5.0)
        findings.append(
            {
                "rule": "CHROMA_AREA_ENVELOPE_EXCEEDED",
                "severity": "MEDIUM",
                "detail": f"Chroma-Area p90={m['chroma_area_product_p90']:.3f} exceeds {profile} ceiling ({ca_band['p75']:.3f}).",
            }
        )

    # 8. Whitespace balance
    ws_band = prior.get("whitespace_fraction", _FALLBACK_PRIOR["whitespace_fraction"])
    d_ws = _band_deviation(m["whitespace_fraction"], ws_band)
    devs["whitespace_fraction"] = round(d_ws, 3)
    if d_ws > 0.8:
        score -= min(8.0, d_ws * 4.0)

    # 9. Programmer E-notation leaks (e.g. 2.4e-04 instead of 2.4 × 10⁻⁴)
    if m["e_notation_leaks"]:
        score -= min(12.0, 6.0 * len(m["e_notation_leaks"]))
        findings.append(
            {
                "rule": "PROGRAMMER_E_NOTATION_LEAK",
                "severity": "HIGH",
                "detail": f"Found programmer E-notation {m['e_notation_leaks'][:4]}; render as '× 10⁻ⁿ'.",
            }
        )

    # 10. Raw snake_case DataFrame column leaks
    if m["raw_snake_case_leaks"]:
        score -= min(10.0, 5.0 * len(m["raw_snake_case_leaks"]))
        findings.append(
            {
                "rule": "RAW_SNAKE_CASE_AXIS_LEAK",
                "severity": "MEDIUM",
                "detail": f"Raw DataFrame identifier(s) leaked onto figure: {m['raw_snake_case_leaks'][:4]}",
            }
        )

    # Optional saliency focus telemetry
    saliency = compute_saliency_focus_score(png_path) if (png_path and Path(png_path).exists()) else None
    if saliency and saliency["top_chrome_saliency_share"] > 0.18:
        score -= 6.0
        findings.append(
            {
                "rule": "TOP_TITLE_CHROME_SALIENCY_LEAK",
                "severity": "MEDIUM",
                "detail": f"Top title strip absorbs {saliency['top_chrome_saliency_share']*100:.1f}% of top visual saliency.",
            }
        )

    mean_dist = float(np.mean(list(devs.values()))) if devs else 0.0
    final_score = round(max(0.0, min(100.0, score)), 1)
    return {
        "pdf_path": str(pdf_path),
        "profile": profile,
        "publication_physics_score": final_score,
        "manifold_distance": round(mean_dist, 3),
        "dimension_deviations": devs,
        "metrics": m,
        "saliency": saliency,
        "finding_count": len(findings),
        "findings": findings,
        "prior_n_pdfs": int(prior.get("n_pdfs", 0)),
    }
