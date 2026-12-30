"""Cross-Language SVG Canvas Forensics (`danqing.svg_canvas_forensics`).

Parses vector `.svg` files emitted by R (`ggplot2` / `svglite` / `grDevices::svg` /
`ComplexHeatmap` / `patchwork`) or Python (`matplotlib` with `svg.fonttype = 'none'`)
into Danqing's unified `danqing.canvas_manifest.v1.0` schema:
  - Projected typography floor (`min_eff_pt_observed >= min_eff_pt`)
  - `<text>` vs `<text>` collisions & `<text>` vs foreground mark (`<path>/<rect>/<circle>/<line>/<polyline>`) collisions
  - Outer canvas `viewBox` border ink clipping
  - CJK leak, internal audit jargon, and `check_publication_nomenclature()` firewall
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from .mpl import find_internal_jargon_hits
from .visual_hygiene import check_publication_nomenclature

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_UNIT_NUM_RE = re.compile(r"^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*([a-z%]*)\s*$")
_TRANSFORM_CMD_RE = re.compile(r"(matrix|translate|scale|rotate)\s*\(([^)]*)\)")
_CSS_RULE_RE = re.compile(r"([^{]+)\{([^}]+)\}")
_NUM_PAIR_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _to_pt(raw: str | None, default_pt: float = 0.0) -> float:
    if not raw:
        return default_pt
    m = _UNIT_NUM_RE.match(str(raw))
    if not m:
        return default_pt
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "pt":
        return val
    if unit in ("", "px"):
        return val * 0.75  # 96 px/in -> 72 pt/in (or viewBox user units normalized later)
    if unit == "in":
        return val * 72.0
    if unit == "mm":
        return val * (72.0 / 25.4)
    if unit == "cm":
        return val * (72.0 / 2.54)
    return val


def _mat_mul(m1: tuple[float, ...], m2: tuple[float, ...]) -> tuple[float, ...]:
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


def _parse_transform(expr: str | None) -> tuple[float, float, float, float, float, float]:
    mat: tuple[float, float, float, float, float, float] = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    if not expr:
        return mat
    for cmd, args_str in _TRANSFORM_CMD_RE.findall(expr):
        nums = [float(x) for x in _NUM_PAIR_RE.findall(args_str)]
        if cmd == "matrix" and len(nums) >= 6:
            m = (nums[0], nums[1], nums[2], nums[3], nums[4], nums[5])
        elif cmd == "translate" and len(nums) >= 1:
            tx = nums[0]
            ty = nums[1] if len(nums) >= 2 else 0.0
            m = (1.0, 0.0, 0.0, 1.0, tx, ty)
        elif cmd == "scale" and len(nums) >= 1:
            sx = nums[0]
            sy = nums[1] if len(nums) >= 2 else sx
            m = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif cmd == "rotate" and len(nums) >= 1:
            ang = math.radians(nums[0])
            ca, sa = math.cos(ang), math.sin(ang)
            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                m1 = (1.0, 0.0, 0.0, 1.0, cx, cy)
                mr = (ca, sa, -sa, ca, 0.0, 0.0)
                m2 = (1.0, 0.0, 0.0, 1.0, -cx, -cy)
                m = _mat_mul(_mat_mul(m1, mr), m2)
            else:
                m = (ca, sa, -sa, ca, 0.0, 0.0)
        else:
            continue
        mat = _mat_mul(mat, m)
    return mat


def _apply_mat(mat: tuple[float, float, float, float, float, float], x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = mat
    return (a * x + c * y + e, b * x + d * y + f)


def _transform_bbox(mat: tuple[float, ...], x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, float, float]:
    pts = [
        _apply_mat(mat, x0, y0),
        _apply_mat(mat, x1, y0),
        _apply_mat(mat, x1, y1),
        _apply_mat(mat, x0, y1),
    ]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _segment_intersects_box(
    p0: tuple[float, float],
    p1: tuple[float, float],
    box: tuple[float, float, float, float],
    pad: float = 0.0,
) -> bool:
    """Exact Liang-Barsky test: does line segment p0->p1 intersect padded AABB `box`?"""
    xmin, ymin, xmax, ymax = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, p0[0] - xmin),
        (dx, xmax - p0[0]),
        (-dy, p0[1] - ymin),
        (dy, ymax - p0[1]),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _parse_style_dict(style_str: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not style_str:
        return out
    for part in style_str.split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip().lower()] = v.strip()
    return out


_BOLD_SVG_FAMILY_RE = re.compile(r"(?i)(?:bold|semibold|demibold|demi|heavy|black|[-_]bd\b)")


def _parse_font_weight_bold(raw_weight: str | None) -> bool | None:
    if not raw_weight:
        return None
    ws = str(raw_weight).strip().lower()
    if ws in {"bold", "bolder", "semibold", "demibold", "demi", "heavy", "black", "extrabold", "ultrabold"}:
        return True
    if ws in {"normal", "regular", "lighter", "light", "book", "medium"}:
        return False
    try:
        return float(ws) >= 600.0
    except ValueError:
        return None


def _extract_is_bold(elem: ET.Element, inherited_bold: bool, css_default_bold: bool) -> bool:
    st = _parse_style_dict(elem.attrib.get("style"))
    raw_fw = elem.attrib.get("font-weight") or st.get("font-weight")
    parsed_fw = _parse_font_weight_bold(raw_fw)
    if parsed_fw is not None:
        return parsed_fw
    if "font" in st:
        f_shorthand = st["font"].lower()
        if re.search(r"\b(?:bold|bolder|600|700|800|900)\b", f_shorthand):
            return True
        if re.search(r"\b(?:normal|400|300|500)\b", f_shorthand):
            return False
    raw_fam = elem.attrib.get("font-family") or st.get("font-family") or ""
    if raw_fam and _BOLD_SVG_FAMILY_RE.search(raw_fam):
        return True
    return inherited_bold if inherited_bold is not None else css_default_bold


def _extract_font_size_pt(elem: ET.Element, inherited_pt: float, css_text_pt: float, user_to_pt: float) -> float:
    st = _parse_style_dict(elem.attrib.get("style"))
    raw_fs = elem.attrib.get("font-size") or st.get("font-size")
    if not raw_fs and "font" in st:
        m = re.search(r"(\d*\.?\d+)\s*(pt|px|mm|in)?", st["font"])
        if m:
            raw_fs = m.group(0)
    if raw_fs:
        m = _UNIT_NUM_RE.match(raw_fs)
        if m:
            val = float(m.group(1))
            unit = m.group(2).lower()
            if unit == "pt":
                return val
            if unit == "mm":
                return val * (72.0 / 25.4)
            if unit == "in":
                return val * 72.0
            return val * user_to_pt
    return inherited_pt if inherited_pt > 0 else css_text_pt


def _parse_user_dim(raw: str | None, ref_span: float, user_to_pt: float) -> float:
    if not raw:
        return 0.0
    m = _UNIT_NUM_RE.match(str(raw))
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "%":
        return (val / 100.0) * ref_span
    if unit == "pt":
        return val / max(1e-6, user_to_pt)
    if unit == "mm":
        return (val * (72.0 / 25.4)) / max(1e-6, user_to_pt)
    if unit == "in":
        return (val * 72.0) / max(1e-6, user_to_pt)
    if unit == "cm":
        return (val * (72.0 / 2.54)) / max(1e-6, user_to_pt)
    return val


def _overlap_boxes(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float) -> bool:
    return (min(a[2], b[2]) - max(a[0], b[0]) > -pad) and (min(a[3], b[3]) - max(a[1], b[1]) > -pad)


def _is_light_neutral_stroke_or_fill(color_str: str) -> bool:
    s = color_str.strip().lower().replace(" ", "")
    if not s or s == "none":
        return False
    if s in ("#ffffff", "white", "#ebebeb", "#f0f0f0", "#f2f2f2", "#e5e5e5", "#d9d9d9"):
        return True
    if s.startswith("rgb(") and s.endswith(")"):
        parts = s[4:-1].split(",")
        if len(parts) == 3:
            vals: list[float] = []
            for pt in parts:
                try:
                    if pt.endswith("%"):
                        vals.append(float(pt[:-1]) / 100.0)
                    else:
                        vals.append(float(pt) / 255.0)
                except ValueError:
                    return False
            if min(vals) >= 0.85 and (max(vals) - min(vals)) <= 0.05:
                return True
    return False


def _extract_companion_pdf_text_records(
    pdf_path: Path,
    *,
    svg_w_pt: float,
    svg_h_pt: float,
    scale_factor: float,
    meta_base_pt: float | None = None,
) -> list[dict[str, Any]]:
    try:
        import pypdfium2 as pdfium
        from .pdf_engine import PDFIUM_LOCK
    except Exception:
        return []

    pdf_bytes = pdf_path.read_bytes()
    records: list[dict[str, Any]] = []
    with PDFIUM_LOCK:
        doc = pdfium.PdfDocument(pdf_bytes)
        try:
            if len(doc) == 0:
                return []
            page = doc[0]
            try:
                page_w, page_h = page.get_size()
                sx = (svg_w_pt / page_w) if (page_w > 0 and svg_w_pt > 0) else 1.0
                sy = (svg_h_pt / page_h) if (page_h > 0 and svg_h_pt > 0) else 1.0
                tp = page.get_textpage()
                try:
                    char_cache: list[tuple[str, float, float, float, float]] | None = None

                    def _split_wide_obj(
                        raw_txt: str,
                        o_left: float,
                        o_bottom: float,
                        o_right: float,
                        o_top: float,
                        est_pt: float,
                    ) -> list[tuple[str, float, float, float, float]]:
                        nonlocal char_cache
                        if " " not in raw_txt or (o_right - o_left) * sx <= max(36.0, 0.38 * len(raw_txt) * est_pt):
                            return [(raw_txt, o_left, o_bottom, o_right, o_top)]
                        if char_cache is None:
                            char_cache = []
                            n_ch = tp.count_chars()
                            for ci in range(n_ch):
                                ch_s = tp.get_text_range(ci, 1)
                                cl, cb, cr, ct = tp.get_charbox(ci)
                                char_cache.append((ch_s, cl, cb, cr, ct))
                        sub_chars = [
                            c for c in char_cache
                            if c[0] and not c[0].isspace()
                            and (0.5 * (c[1] + c[3]) >= o_left - 1.5)
                            and (0.5 * (c[1] + c[3]) <= o_right + 1.5)
                            and (0.5 * (c[2] + c[4]) >= o_bottom - 1.5)
                            and (0.5 * (c[2] + c[4]) <= o_top + 1.5)
                        ]
                        sub_chars.sort(key=lambda c: c[1])
                        if not sub_chars:
                            return [(raw_txt, o_left, o_bottom, o_right, o_top)]
                        groups: list[list[tuple[str, float, float, float, float]]] = [[sub_chars[0]]]
                        gap_thresh = max(4.8, 0.68 * est_pt) / max(1e-6, sx)
                        space_thresh = max(1.2, 0.18 * est_pt) / max(1e-6, sx)
                        for ch_tup in sub_chars[1:]:
                            if (ch_tup[1] - groups[-1][-1][3]) > gap_thresh:
                                groups.append([ch_tup])
                            else:
                                groups[-1].append(ch_tup)
                        out_parts: list[tuple[str, float, float, float, float]] = []
                        for grp in groups:
                            buf: list[str] = [grp[0][0]]
                            for prev_c, cur_c in zip(grp, grp[1:]):
                                if (cur_c[1] - prev_c[3]) > space_thresh:
                                    buf.append(" ")
                                buf.append(cur_c[0])
                            gtxt = "".join(buf).strip()
                            if not gtxt:
                                continue
                            out_parts.append((
                                gtxt,
                                min(g[1] for g in grp),
                                min(g[2] for g in grp),
                                max(g[3] for g in grp),
                                max(g[4] for g in grp),
                            ))
                        return out_parts or [(raw_txt, o_left, o_bottom, o_right, o_top)]

                    for obj in page.get_objects(filter=[1]):  # FPDF_PAGEOBJ_TEXT = 1
                        left, bottom, right, top = obj.get_bounds()
                        txt = re.sub(r"\s+", " ", tp.get_text_bounded(left, bottom, right, top) or "").strip()
                        if not txt:
                            continue
                        try:
                            mat = obj.get_matrix()
                            mat_scale = math.hypot(float(mat.c), float(mat.d))
                            raw_pt = round(float(obj.get_font_size()) * max(mat_scale, 0.1) * sy, 3)
                        except Exception:
                            bw = max(0.5, (max(left, right) - min(left, right)) * sx)
                            bh = max(0.5, (max(top, bottom) - min(top, bottom)) * sy)
                            is_vertical = (bh > 2.2 * bw) and (len(txt) >= 3)
                            raw_pt = round((bw if is_vertical else bh) * 1.15, 3)
                        if meta_base_pt and raw_pt < 2.0:
                            raw_pt = float(meta_base_pt)
                        eff_pt = round(raw_pt * scale_factor, 3)
                        for p_txt, p_l, p_b, p_r, p_t in _split_wide_obj(txt, left, bottom, right, top, raw_pt):
                            x0 = min(p_l, p_r) * sx
                            x1 = max(p_l, p_r) * sx
                            y0 = min(page_h - p_t, page_h - p_b) * sy
                            y1 = max(page_h - p_t, page_h - p_b) * sy
                            records.append({
                                "text": p_txt,
                                "raw_pt": raw_pt,
                                "eff_pt": eff_pt,
                                "bbox_pt": (x0, y0, x1, y1),
                            })
                finally:
                    tp.close()
            finally:
                page.close()
        finally:
            doc.close()

    # Merge horizontally adjacent words on the same baseline (sorted by vertical center yc)
    # so punctuation like '=' and multi-word phrases stay intact for nomenclature checks.
    records.sort(key=lambda r: (round(0.5 * (r["bbox_pt"][1] + r["bbox_pt"][3]) / 4.0), r["bbox_pt"][0]))
    merged: list[dict[str, Any]] = []
    for rec in records:
        if not merged:
            merged.append(rec)
            continue
        prev = merged[-1]
        px0, py0, px1, py1 = prev["bbox_pt"]
        rx0, ry0, rx1, ry1 = rec["bbox_pt"]
        pyc = 0.5 * (py0 + py1)
        ryc = 0.5 * (ry0 + ry1)
        same_line = abs(ryc - pyc) <= max(3.0, 0.48 * prev["raw_pt"])
        same_font = abs(rec["raw_pt"] - prev["raw_pt"]) <= 0.6
        gap = rx0 - px1
        is_horiz = (py1 - py0) <= 2.2 * max(1.0, px1 - px0)
        word_gap_limit = max(3.2, 0.52 * prev["raw_pt"])
        if is_horiz and same_line and same_font and (-1.5 <= gap <= word_gap_limit):
            prev["text"] = f"{prev['text']} {rec['text']}".strip()
            prev["bbox_pt"] = (min(px0, rx0), min(py0, ry0), max(px1, rx1), max(py1, ry1))
        else:
            merged.append(rec)
    return merged


def _strip_ns(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _shape_local_bbox_u(elem: ET.Element, vw: float, vh: float, user_to_pt: float) -> tuple[float, float, float, float] | None:
    tag = _strip_ns(elem.tag).lower()
    mat = _parse_transform(elem.attrib.get("transform"))
    if tag == "rect":
        rx = _parse_user_dim(elem.attrib.get("x"), vw, user_to_pt)
        ry = _parse_user_dim(elem.attrib.get("y"), vh, user_to_pt)
        rw = _parse_user_dim(elem.attrib.get("width"), vw, user_to_pt)
        rh = _parse_user_dim(elem.attrib.get("height"), vh, user_to_pt)
        if rw > 0 and rh > 0:
            return _transform_bbox(mat, rx, ry, rx + rw, ry + rh)
        return None
    if tag == "circle":
        cx = _parse_user_dim(elem.attrib.get("cx"), vw, user_to_pt)
        cy = _parse_user_dim(elem.attrib.get("cy"), vh, user_to_pt)
        cr = _parse_user_dim(elem.attrib.get("r"), min(vw, vh), user_to_pt)
        if cr > 0.2:
            return _transform_bbox(mat, cx - cr, cy - cr, cx + cr, cy + cr)
        return None
    if tag == "line":
        pts = [
            (_parse_user_dim(elem.attrib.get("x1"), vw, user_to_pt), _parse_user_dim(elem.attrib.get("y1"), vh, user_to_pt)),
            (_parse_user_dim(elem.attrib.get("x2"), vw, user_to_pt), _parse_user_dim(elem.attrib.get("y2"), vh, user_to_pt)),
        ]
    elif tag in ("polyline", "polygon"):
        raw_n = [float(x) for x in _NUM_PAIR_RE.findall(elem.attrib.get("points", ""))]
        pts = [(raw_n[i], raw_n[i + 1]) for i in range(0, len(raw_n) - 1, 2)]
    elif tag == "path":
        d_str = elem.attrib.get("d", "")
        raw_n = [float(x) for x in _NUM_PAIR_RE.findall(d_str)] if len(d_str) < 2000 else []
        pts = [(raw_n[i], raw_n[i + 1]) for i in range(0, min(len(raw_n) - 1, 80), 2)]
    else:
        return None
    if len(pts) < 2:
        return None
    xs = [pt[0] for pt in pts]
    ys = [pt[1] for pt in pts]
    return _transform_bbox(mat, min(xs), min(ys), max(xs), max(ys))


def _normalize_svg_color(raw: str | None) -> str:
    """Normalize SVG hex / rgb() / common named colors to lowercase #rrggbb (or '' for none/transparent)."""
    s = str(raw or "").strip().lower()
    if not s or s in {"none", "transparent"} or s.startswith("url("):
        return ""
    named = {"white": "#ffffff", "black": "#000000", "red": "#ff0000", "blue": "#0000ff", "green": "#008000"}
    if s in named:
        return named[s]
    m3 = re.match(r"^#([0-9a-f]{3})$", s)
    if m3:
        h = m3.group(1)
        return f"#{h[0]*2}{h[1]*2}{h[2]*2}"
    m6 = re.match(r"^#([0-9a-f]{6})$", s)
    if m6:
        return f"#{m6.group(1)}"
    m8 = re.match(r"^#([0-9a-f]{8})$", s)
    if m8:
        return f"#{m8.group(1)[:6]}"
    mr = re.match(r"^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9.]+))?\s*\)$", s)
    if mr:
        if mr.group(4) is not None and float(mr.group(4)) <= 0.05:
            return ""
        return f"#{int(mr.group(1)):02x}{int(mr.group(2)):02x}{int(mr.group(3)):02x}"
    return s


def _svg_style_prop(elem: ET.Element, prop: str) -> str:
    val = elem.attrib.get(prop)
    if val:
        return val.strip()
    st = elem.attrib.get("style") or ""
    m = re.search(rf"(?:^|;)\s*{re.escape(prop)}\s*:\s*([^;]+)", st, re.I)
    return m.group(1).strip() if m else ""


def audit_svg_invisible_same_color_hatch(svg_path: str | Path) -> list[dict[str, Any]]:
    """Detect SVG `<pattern>` hatches where background fill == hatch stroke (e.g. white-on-white S13 diamonds)."""
    p = Path(svg_path).expanduser().resolve()
    try:
        root = ET.fromstring(p.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ET.ParseError):
        return []
    bad_patterns: dict[str, str] = {}
    for elem in root.iter():
        if _strip_ns(elem.tag).lower() != "pattern":
            continue
        pid = str(elem.attrib.get("id") or "").strip()
        if not pid:
            continue
        bg_colors: set[str] = set()
        stroke_colors: set[str] = set()
        for ch in elem.iter():
            tag = _strip_ns(ch.tag).lower()
            if tag == "rect":
                fc = _normalize_svg_color(_svg_style_prop(ch, "fill"))
                if fc:
                    bg_colors.add(fc)
            elif tag in {"path", "line", "polyline"}:
                sc = _normalize_svg_color(_svg_style_prop(ch, "stroke"))
                if sc:
                    stroke_colors.add(sc)
        if bg_colors and stroke_colors and stroke_colors.issubset(bg_colors):
            bad_patterns[pid] = sorted(stroke_colors)[0]
    if not bad_patterns:
        return []
    hits: list[dict[str, Any]] = []
    seen_pid: set[str] = set()
    for elem in root.iter():
        tag = _strip_ns(elem.tag).lower()
        if tag not in {"path", "rect", "polygon", "circle", "ellipse"}:
            continue
        fv = _svg_style_prop(elem, "fill")
        m_u = re.match(r"url\(#([^)\s]+)\)", fv, re.I)
        if not m_u:
            continue
        pid = m_u.group(1)
        if pid in bad_patterns and pid not in seen_pid:
            seen_pid.add(pid)
            col_h = bad_patterns[pid]
            hits.append(
                {
                    "rule_code": "INVISIBLE_SAME_COLOR_HATCH",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": p.name,
                    "pattern_id": pid,
                    "color_hex": col_h,
                    "detail": (
                        f"SVG hatch pattern '{pid}' uses identical fill and stroke color ({col_h}), "
                        "rendering hatching completely invisible."
                    ),
                }
            )
    return hits


_ELBOW_EXCLUDED_COLORS = frozenset({
    "#000000", "#0f172a", "#1e293b", "#334155", "#475569", "#64748b",
    "#94a3b8", "#cbd5e1", "#e2e8f0", "#e8edf2", "#f1f5f9", "#d1d5db", "#ffffff",
})
_TICK_OR_SPINE_GROUP_RE = re.compile(r"^(?:[xy]tick(?:_\d+)?|spines?|gridlines?|matplotlib\.axis_\d+)$", re.IGNORECASE)


def _is_elbow_spine_or_grid_color(norm_col: str) -> bool:
    if not norm_col or norm_col in _ELBOW_EXCLUDED_COLORS:
        return True
    if len(norm_col) == 7 and norm_col.startswith("#"):
        try:
            r = int(norm_col[1:3], 16) / 255.0
            g = int(norm_col[3:5], 16) / 255.0
            b = int(norm_col[5:7], 16) / 255.0
            if min(r, g, b) >= 0.72 and (max(r, g, b) - min(r, g, b)) <= 0.08:
                return True
        except ValueError:
            return False
    return False


def _svg_matmul(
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


def _parse_svg_transform(raw: str) -> tuple[float, float, float, float, float, float]:
    import math as _math

    mat = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    if not raw:
        return mat
    for fn, args_s in re.findall(r"(matrix|translate|scale|rotate)\s*\(([^)]*)\)", raw, flags=re.IGNORECASE):
        vals = [float(x) for x in re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", args_s)]
        fl = fn.lower()
        cur = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        if fl == "matrix" and len(vals) == 6:
            cur = (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])
        elif fl == "translate" and len(vals) >= 1:
            cur = (1.0, 0.0, 0.0, 1.0, vals[0], vals[1] if len(vals) >= 2 else 0.0)
        elif fl == "scale" and len(vals) >= 1:
            cur = (vals[0], 0.0, 0.0, vals[1] if len(vals) >= 2 else vals[0], 0.0, 0.0)
        elif fl == "rotate" and len(vals) >= 1:
            rad = _math.radians(vals[0])
            cs, sn = _math.cos(rad), _math.sin(rad)
            rot_m = (cs, sn, -sn, cs, 0.0, 0.0)
            if len(vals) >= 3:
                cx, cy = vals[1], vals[2]
                cur = _svg_matmul(_svg_matmul((1.0, 0.0, 0.0, 1.0, cx, cy), rot_m), (1.0, 0.0, 0.0, 1.0, -cx, -cy))
            else:
                cur = rot_m
        mat = _svg_matmul(mat, cur)
    return mat


def _apply_svg_mat(
    mat: tuple[float, float, float, float, float, float], x: float, y: float, scale_pt: float
) -> tuple[float, float]:
    a, b, c, d, e, f = mat
    return ((a * x + c * y + e) * scale_pt, (b * x + d * y + f) * scale_pt)


def _parse_svg_path_segments(d_str: str) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Parse straight SVG path commands (M/m, L/l, H/h, V/v) into point-pair segments (skips curves/closed shapes)."""
    if not d_str or any(ch in d_str for ch in ("C", "c", "Q", "q", "S", "s", "A", "a", "Z", "z")):
        return []
    tokens = re.findall(r"[MLHVmlhv]|[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", d_str)
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    idx = 0
    cmd = ""
    cx = cy = 0.0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in "MLHVmlhv":
            cmd = tok
            idx += 1
            continue
        if cmd in ("M", "m") and idx + 1 < len(tokens):
            nx, ny = float(tokens[idx]), float(tokens[idx + 1])
            idx += 2
            if cmd == "m":
                cx, cy = cx + nx, cy + ny
                cmd = "l"
            else:
                cx, cy = nx, ny
                cmd = "L"
        elif cmd in ("L", "l") and idx + 1 < len(tokens):
            nx, ny = float(tokens[idx]), float(tokens[idx + 1])
            idx += 2
            px, py = (cx + nx, cy + ny) if cmd == "l" else (nx, ny)
            segs.append(((cx, cy), (px, py)))
            cx, cy = px, py
        elif cmd in ("H", "h"):
            nx = float(tokens[idx])
            idx += 1
            px = cx + nx if cmd == "h" else nx
            segs.append(((cx, cy), (px, cy)))
            cx = px
        elif cmd in ("V", "v"):
            ny = float(tokens[idx])
            idx += 1
            py = cy + ny if cmd == "v" else ny
            segs.append(((cx, cy), (cx, py)))
            cy = py
        else:
            break
    return segs


def audit_svg_elbow_corner_discontinuity(svg_path: str | Path) -> list[dict[str, Any]]:
    """Detect matching-color non-spine/non-grid orthogonal SVG schematic elbow corners separated by a 1.0–4.0 pt gap."""
    import math as _math

    p = Path(svg_path)
    if not p.is_file():
        return []
    try:
        root = ET.fromstring(p.read_text(encoding="utf-8", errors="replace"))
    except ET.ParseError:
        return []

    vb_nums = [float(x) for x in _NUM_PAIR_RE.findall(str(root.attrib.get("viewBox") or root.attrib.get("viewbox") or ""))]
    user_to_pt = 1.0
    if len(vb_nums) >= 4:
        try:
            vw = float(vb_nums[2])
            raw_w = str(root.attrib.get("width") or "").strip()
            if vw > 0 and raw_w:
                w_pt = _to_pt(raw_w, default_pt=vw)
                if w_pt > 0:
                    user_to_pt = w_pt / vw
        except ValueError:
            user_to_pt = 1.0

    segs: list[tuple[tuple[float, float], tuple[float, float], str]] = []

    def _collect(
        elem: ET.Element,
        in_tick_or_spine: bool,
        ctm: tuple[float, float, float, float, float, float],
        inherited_stroke: str,
    ) -> None:
        tag = _strip_ns(elem.tag)
        gid = str(elem.attrib.get("id") or "").strip()
        cur_skip = in_tick_or_spine or bool(_TICK_OR_SPINE_GROUP_RE.match(gid))
        if cur_skip:
            return
        local_t = _parse_svg_transform(str(elem.attrib.get("transform") or ""))
        eff_ctm = _svg_matmul(ctm, local_t)
        raw_st = _svg_style_prop(elem, "stroke")
        eff_stroke = raw_st if raw_st else inherited_stroke
        if tag == "line":
            col = _normalize_svg_color(eff_stroke)
            if not _is_elbow_spine_or_grid_color(col):
                try:
                    p0 = _apply_svg_mat(eff_ctm, float(elem.attrib["x1"]), float(elem.attrib["y1"]), user_to_pt)
                    p1 = _apply_svg_mat(eff_ctm, float(elem.attrib["x2"]), float(elem.attrib["y2"]), user_to_pt)
                    segs.append((p0, p1, col))
                except (KeyError, ValueError):
                    pass
        elif tag == "polyline":
            col = _normalize_svg_color(eff_stroke)
            if not _is_elbow_spine_or_grid_color(col):
                nums = [float(x) for x in re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", str(elem.attrib.get("points") or ""))]
                pts = [
                    _apply_svg_mat(eff_ctm, nums[i], nums[i + 1], user_to_pt)
                    for i in range(0, len(nums) - 1, 2)
                ]
                for i in range(len(pts) - 1):
                    segs.append((pts[i], pts[i + 1], col))
        elif tag == "path":
            col = _normalize_svg_color(eff_stroke)
            if not _is_elbow_spine_or_grid_color(col):
                d_str = str(elem.attrib.get("d") or "").strip()
                for q0, q1 in _parse_svg_path_segments(d_str):
                    p0 = _apply_svg_mat(eff_ctm, q0[0], q0[1], user_to_pt)
                    p1 = _apply_svg_mat(eff_ctm, q1[0], q1[1], user_to_pt)
                    segs.append((p0, p1, col))
        for ch in elem:
            _collect(ch, cur_skip, eff_ctm, eff_stroke)

    _collect(root, False, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), "")

    # Keep only meaningful schematic/arrow orthogonal arms (8..200 pt) to exclude ticks and frame borders
    ortho_h: list[tuple[tuple[float, float], tuple[float, float], str]] = []
    ortho_v: list[tuple[tuple[float, float], tuple[float, float], str]] = []
    for p0, p1, col in segs:
        dx, dy = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])
        if dy <= 0.4 and 8.0 <= dx <= 200.0:
            ortho_h.append((p0, p1, col))
        elif dx <= 0.4 and 8.0 <= dy <= 200.0:
            ortho_v.append((p0, p1, col))

    hits: list[dict[str, Any]] = []
    seen_gaps: set[tuple[int, int, str]] = set()
    for hp0, hp1, hcol in ortho_h:
        for vp0, vp1, vcol in ortho_v:
            if hcol != vcol:
                continue
            best_d = 999.0
            best_pt = (0.0, 0.0)
            for a in (hp0, hp1):
                for b in (vp0, vp1):
                    d = _math.hypot(a[0] - b[0], a[1] - b[1])
                    if d < best_d:
                        best_d = d
                        best_pt = a
            if 0.95 <= best_d <= 4.0:
                gk = (int(round(best_pt[0])), int(round(best_pt[1])), hcol)
                if gk in seen_gaps:
                    continue
                seen_gaps.add(gk)
                hits.append(
                    {
                        "rule_code": "SVG_ELBOW_CORNER_DISCONTINUITY",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": p.name,
                        "color_hex": hcol,
                        "gap_pt": round(best_d, 2),
                        "corner_pt": [round(best_pt[0], 2), round(best_pt[1], 2)],
                        "detail": (
                            f"SVG '{p.name}' {hcol} orthogonal elbow corner near ({best_pt[0]:.1f}, {best_pt[1]:.1f}) pt "
                            f"has a {best_d:.2f} pt disconnect gap (1.0–4.0 pt break)."
                        ),
                    }
                )
                if len(hits) >= 5:
                    return hits
    return hits


def inspect_svg_canvas(
    svg_path: str | Path,
    *,
    target_width_in: float = 9.2,
    min_eff_pt: float = 7.0,
    min_pad_pt: float = 1.5,
    border_pad_pt: float = 2.0,
    nomenclature_profile: str = "P3_JOURNAL_PRINT_FIG",
    glossary: dict[str, str] | str | Path | None = None,
    typography_mode: str = "standard",
) -> dict[str, Any]:
    """Audit any R or Python .svg DOM into `danqing.canvas_manifest.v1.0`.

    `typography_mode`:
      - `"standard"` (default): enforces `min_eff_pt` verbatim (backward-compatible 7.0 pt floor).
      - `"print_dense_cell"`: 174 mm Cell/Nature dense vector architecture mode (micro-callout floor
        5.5 pt when `min_eff_pt` is left at default 7.0, while still enforcing median >= 6.0 pt,
        p75 >= 7.0 pt, zero collisions, and zero CJK/jargon leaks).
      - `"slide_ppt"`: enforces strict slide floor `min_eff_pt >= 7.0`, `median >= 7.6`, `bold_ratio <= 0.75`.
    """
    p = Path(svg_path).expanduser().resolve()
    t_mode = str(typography_mode or "standard").strip().lower()
    if t_mode not in ("standard", "print_dense_cell", "slide_ppt"):
        raise ValueError(f"Unknown typography_mode {typography_mode!r}; expected standard | print_dense_cell | slide_ppt")
    eff_min_floor = 5.5 if (t_mode == "print_dense_cell" and abs(float(min_eff_pt) - 7.0) < 1e-6) else float(min_eff_pt)
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.fromstring(p.read_text(encoding="utf-8", errors="replace"), parser=parser)

    # Parse canvas dimensions & user-unit to pt factor
    vb_raw = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    vb_nums = [float(x) for x in _NUM_PAIR_RE.findall(vb_raw)] if vb_raw else []
    w_attr = root.attrib.get("width")
    h_attr = root.attrib.get("height")
    w_pt = _to_pt(w_attr, 0.0)
    h_pt = _to_pt(h_attr, 0.0)
    if len(vb_nums) >= 4:
        vx0, vy0, vw, vh = vb_nums[:4]
        if w_pt <= 0:
            w_pt = vw * 0.75
        if h_pt <= 0:
            h_pt = vh * 0.75
    else:
        vx0, vy0 = 0.0, 0.0
        vw = w_pt / 0.75 if w_pt > 0 else 600.0
        vh = h_pt / 0.75 if h_pt > 0 else 400.0

    user_to_pt = (w_pt / max(1e-6, vw)) if w_pt > 0 else 0.75
    fig_w_in = w_pt / 72.0 if w_pt > 0 else (vw * user_to_pt / 72.0)
    fig_h_in = h_pt / 72.0 if h_pt > 0 else (vh * user_to_pt / 72.0)
    scale_factor = float(target_width_in) / max(0.25, fig_w_in)

    # Extract default CSS text font-size & font-weight (e.g. `.svglite text { font-size: 7.50pt; }`)
    css_default_pt = 9.0
    css_default_bold = False
    for elem in root.iter():
        if _strip_ns(elem.tag) == "style" and elem.text:
            for sel, body in _CSS_RULE_RE.findall(elem.text):
                if "text" in sel.lower():
                    m_fs = re.search(r"font-size\s*:\s*([^;]+)", body, re.I)
                    if m_fs:
                        css_default_pt = _to_pt(m_fs.group(1), css_default_pt)
                    m_fw = re.search(r"font-weight\s*:\s*([^;]+)", body, re.I)
                    if m_fw:
                        fw_b = _parse_font_weight_bold(m_fw.group(1))
                        if fw_b is not None:
                            css_default_bold = fw_b
                    if m_fs or m_fw:
                        break

    text_records: list[dict[str, Any]] = []
    outlined_text_records: list[dict[str, Any]] = []
    geom_obstacles: list[tuple[str, tuple[float, float, float, float]]] = []
    line_obstacles: list[tuple[tuple[float, float], tuple[float, float]]] = []
    axis_spines: list[tuple[float, float, float, float]] = []
    canvas_area = max(1.0, vw * vh)

    # Index <defs> geometry & translucent fading backdrop gradients (e.g. Cell Press radial glow auras)
    defs_shapes: dict[str, tuple[float, float, float, float]] = {}
    soft_halo_gradient_ids: set[str] = set()
    for elem in root.iter():
        if _strip_ns(elem.tag).lower() == "defs":
            for dch in elem:
                dtag = _strip_ns(dch.tag).lower()
                did = dch.attrib.get("id")
                if not did:
                    continue
                if dtag in ("radialgradient", "lineargradient"):
                    stop_ops: list[float] = []
                    for st_el in dch:
                        if _strip_ns(st_el.tag).lower() == "stop":
                            st_css = _parse_style_dict(st_el.attrib.get("style"))
                            raw_op = st_el.attrib.get("stop-opacity") or st_css.get("stop-opacity")
                            if raw_op is not None:
                                try:
                                    stop_ops.append(float(raw_op))
                                except ValueError:
                                    pass
                    if dtag == "radialgradient" and stop_ops and min(stop_ops) <= 0.15:
                        soft_halo_gradient_ids.add(did)
                    elif dtag == "lineargradient" and stop_ops and min(stop_ops) <= 0.10:
                        soft_halo_gradient_ids.add(did)
                    continue
                if did.startswith(("DejaVu", "Arial", "Helvetica", "CM", "STIX", "glyph")):
                    continue
                bb_u = _shape_local_bbox_u(dch, vw, vh, user_to_pt)
                if bb_u is not None:
                    defs_shapes[did] = bb_u

    def _walk(
        node: ET.Element,
        cur_mat: tuple[float, ...],
        inh_fs_pt: float,
        context_id: str = "",
        inh_bold: bool = False,
    ) -> None:
        if not isinstance(node.tag, str):
            return
        tag = _strip_ns(node.tag).lower()
        if tag in ("defs", "clippath", "mask", "symbol", "metadata", "title", "desc"):
            return
        nid = node.attrib.get("id") or context_id
        mat = _mat_mul(cur_mat, _parse_transform(node.attrib.get("transform")))
        st = _parse_style_dict(node.attrib.get("style"))
        if st.get("display") == "none" or st.get("visibility") == "hidden":
            return

        node_fs = _extract_font_size_pt(node, inh_fs_pt, css_default_pt, user_to_pt)
        node_bold = _extract_is_bold(node, inh_bold, css_default_bold)

        # Matplotlib svg.fonttype='path' outlined text group (<g id="text_N"><!-- Label --><g transform="translate(tx,ty) ... scale(sx, -sy)">...)
        if tag == "g" and re.match(r"^text_\d+$", node.attrib.get("id", "")):
            has_text_child = any(_strip_ns(ch.tag).lower() == "text" for ch in node.iter())
            if not has_text_child:
                comment_txt = ""
                g_child_mat: tuple[float, ...] | None = None
                use_hrefs: list[str] = []
                for ch in node:
                    if not isinstance(ch.tag, str):
                        c_s = re.sub(r"\s+", " ", (ch.text or "")).strip()
                        if c_s:
                            comment_txt = c_s
                    elif _strip_ns(ch.tag).lower() == "g" and g_child_mat is None:
                        g_child_mat = _parse_transform(ch.attrib.get("transform"))
                for sub_el in node.iter():
                    if isinstance(sub_el.tag, str) and _strip_ns(sub_el.tag).lower() == "use":
                        uh = (
                            sub_el.attrib.get("{http://www.w3.org/1999/xlink}href")
                            or sub_el.attrib.get("href")
                            or ""
                        )
                        if uh:
                            use_hrefs.append(uh)
                outlined_bold = node_bold or any(bool(_BOLD_SVG_FAMILY_RE.search(uh)) for uh in use_hrefs)
                if comment_txt and g_child_mat is not None:
                    raw_pt = round(math.hypot(g_child_mat[2], g_child_mat[3]) * 100.0 * user_to_pt, 3)
                    if raw_pt > 0.5:
                        # Local unscaled box starts at x=0, rises above baseline up to 85 units (scale(0.01*raw_pt, -0.01*raw_pt))
                        full_mat = _mat_mul(mat, g_child_mat)
                        # In pre-transform coords of g_child (where scale is raw_pt/100): baseline is y=0, ascender~78, width~56*len
                        w_loc = len(comment_txt) * 56.0
                        bx0, by0, bx1, by1 = _transform_bbox(full_mat, 0.0, -18.0, w_loc, 82.0)
                        bbox_pt = (
                            (bx0 - vx0) * user_to_pt,
                            (by0 - vy0) * user_to_pt,
                            (bx1 - vx0) * user_to_pt,
                            (by1 - vy0) * user_to_pt,
                        )
                        outlined_text_records.append({
                            "text": comment_txt,
                            "raw_pt": raw_pt,
                            "eff_pt": round(raw_pt * scale_factor, 3),
                            "bbox_pt": bbox_pt,
                            "is_bold": bool(outlined_bold),
                        })
                        return

        if tag == "use":
            if nid.startswith(("text_", "xtick_", "ytick_")):
                return
            href = (
                node.attrib.get("{http://www.w3.org/1999/xlink}href")
                or node.attrib.get("href")
                or ""
            ).lstrip("#")
            if href and href in defs_shapes:
                ux = _parse_user_dim(node.attrib.get("x"), vw, user_to_pt)
                uy = _parse_user_dim(node.attrib.get("y"), vh, user_to_pt)
                lx0, ly0, lx1, ly1 = defs_shapes[href]
                bx0, by0, bx1, by1 = _transform_bbox(mat, lx0 + ux, ly0 + uy, lx1 + ux, ly1 + uy)
                bw, bh = bx1 - bx0, by1 - by0
                is_1d_tick = (bw < 0.8 and bh <= 6.0) or (bh < 0.8 and bw <= 6.0)
                if not is_1d_tick and (bw > 0.8 or bh > 0.8):
                    geom_obstacles.append((
                        "use",
                        ((bx0 - vx0) * user_to_pt, (by0 - vy0) * user_to_pt, (bx1 - vx0) * user_to_pt, (by1 - vy0) * user_to_pt),
                    ))
            return

        if tag == "text":
            base_x = float(_NUM_PAIR_RE.findall(node.attrib.get("x", "0"))[0]) if _NUM_PAIR_RE.findall(node.attrib.get("x", "")) else 0.0
            base_y = float(_NUM_PAIR_RE.findall(node.attrib.get("y", "0"))[0]) if _NUM_PAIR_RE.findall(node.attrib.get("y", "")) else 0.0
            base_anchor = (node.attrib.get("text-anchor") or st.get("text-anchor") or "start").lower()

            def _emit_text_span(
                span_txt: str,
                sx: float,
                sy: float,
                fs_pt: float,
                anchor_mode: str,
                tl_val: str | None,
                is_bold_flag: bool = False,
            ) -> None:
                clean_txt = re.sub(r"\s+", " ", span_txt).strip()
                if not clean_txt:
                    return
                w_u = float(tl_val) if tl_val and _NUM_PAIR_RE.match(tl_val) else (len(clean_txt) * 0.56 * (fs_pt / max(1e-6, user_to_pt)))
                h_u = 1.05 * (fs_pt / max(1e-6, user_to_pt))
                if anchor_mode == "middle":
                    x0_u, x1_u = sx - 0.5 * w_u, sx + 0.5 * w_u
                elif anchor_mode == "end":
                    x0_u, x1_u = sx - w_u, sx
                else:
                    x0_u, x1_u = sx, sx + w_u
                y0_u, y1_u = sy - 0.82 * h_u, sy + 0.18 * h_u
                bx0, by0, bx1, by1 = _transform_bbox(mat, x0_u, y0_u, x1_u, y1_u)
                bbox_pt = (
                    (bx0 - vx0) * user_to_pt,
                    (by0 - vy0) * user_to_pt,
                    (bx1 - vx0) * user_to_pt,
                    (by1 - vy0) * user_to_pt,
                )
                eff_pt = round(fs_pt * scale_factor, 3)
                text_records.append({
                    "text": clean_txt,
                    "raw_pt": round(fs_pt, 3),
                    "eff_pt": eff_pt,
                    "bbox_pt": bbox_pt,
                    "is_bold": bool(is_bold_flag),
                })

            tspans = [ch for ch in node if _strip_ns(ch.tag).lower() == "tspan"]
            emitted_any_tspan = False
            if tspans:
                # Separate inline styled spans (superscripts, subscripts, small-caps, bold runs on the
                # SAME baseline) from genuine multiline tspans (explicit x/y or vertical dy >= 0.65*fs).
                node_fs_u = node_fs / max(1e-6, user_to_pt)
                line_runs: list[dict[str, Any]] = []
                cur_x, cur_y = base_x, base_y
                cur_run: dict[str, Any] = {
                    "x": base_x,
                    "y": base_y,
                    "anchor": base_anchor,
                    "base_fs_pt": node_fs,
                    "is_bold": node_bold,
                    "parts": [],
                    "width_u": 0.0,
                    "textLength": node.attrib.get("textLength"),
                }

                def _append_part(run: dict[str, Any], seg_txt: str, seg_fs_pt: float, seg_bold: bool) -> None:
                    if not seg_txt:
                        return
                    run["parts"].append(seg_txt)
                    run["width_u"] += len(seg_txt) * 0.56 * (seg_fs_pt / max(1e-6, user_to_pt))
                    if seg_bold:
                        run["is_bold"] = True

                if node.text:
                    _append_part(cur_run, node.text, node_fs, node_bold)

                for ts in tspans:
                    ts_st = _parse_style_dict(ts.attrib.get("style"))
                    ts_fs = _extract_font_size_pt(ts, node_fs, css_default_pt, user_to_pt)
                    ts_bold = _extract_is_bold(ts, node_bold, css_default_bold)
                    ts_anchor = (ts.attrib.get("text-anchor") or ts_st.get("text-anchor") or base_anchor).lower()
                    x_nums = _NUM_PAIR_RE.findall(ts.attrib.get("x", ""))
                    y_nums = _NUM_PAIR_RE.findall(ts.attrib.get("y", ""))
                    dx_nums = _NUM_PAIR_RE.findall(ts.attrib.get("dx", ""))
                    dy_nums = _NUM_PAIR_RE.findall(ts.attrib.get("dy", ""))
                    dy_val = float(dy_nums[0]) if dy_nums else 0.0
                    is_new_line = bool(x_nums or y_nums or abs(dy_val) >= 0.65 * node_fs_u)
                    ts_inner = "".join(ts.itertext())
                    if is_new_line:
                        if "".join(cur_run["parts"]).strip():
                            line_runs.append(cur_run)
                        if x_nums:
                            cur_x = float(x_nums[0])
                        elif dx_nums:
                            cur_x += float(dx_nums[0])
                        if y_nums:
                            cur_y = float(y_nums[0])
                        elif dy_nums:
                            cur_y += dy_val
                        cur_run = {
                            "x": cur_x,
                            "y": cur_y,
                            "anchor": ts_anchor,
                            "base_fs_pt": ts_fs,
                            "is_bold": ts_bold,
                            "parts": [],
                            "width_u": 0.0,
                            "textLength": ts.attrib.get("textLength"),
                        }
                        if ts_inner:
                            _append_part(cur_run, ts_inner, ts_fs, ts_bold)
                    else:
                        if ts_inner:
                            _append_part(cur_run, ts_inner, ts_fs, ts_bold)
                    if ts.tail:
                        _append_part(cur_run, ts.tail, node_fs, node_bold)

                if "".join(cur_run["parts"]).strip():
                    line_runs.append(cur_run)

                for run in line_runs:
                    combined = re.sub(r"\s+", " ", "".join(run["parts"])).strip()
                    if not combined:
                        continue
                    tl_override = run["textLength"] if run["textLength"] else f"{run['width_u']:.3f}"
                    _emit_text_span(
                        combined,
                        run["x"],
                        run["y"],
                        run["base_fs_pt"],
                        run["anchor"],
                        tl_override,
                        run["is_bold"],
                    )
                    emitted_any_tspan = True
            if not emitted_any_tspan:
                txt = "".join(node.itertext()).strip()
                _emit_text_span(txt, base_x, base_y, node_fs, base_anchor, node.attrib.get("textLength"), node_bold)
            return

        if tag == "rect":
            rx = _parse_user_dim(node.attrib.get("x"), vw, user_to_pt)
            ry = _parse_user_dim(node.attrib.get("y"), vh, user_to_pt)
            rw = _parse_user_dim(node.attrib.get("width"), vw, user_to_pt)
            rh = _parse_user_dim(node.attrib.get("height"), vh, user_to_pt)
            if rw > 0 and rh > 0:
                bx0, by0, bx1, by1 = _transform_bbox(mat, rx, ry, rx + rw, ry + rh)
                area = abs((bx1 - bx0) * (by1 - by0))
                fill = (node.attrib.get("fill") or st.get("fill") or "").lower()
                stroke = (node.attrib.get("stroke") or st.get("stroke") or "").lower()
                role_tag = (node.attrib.get("data-danqing-role") or node.attrib.get("data-role") or "").lower()
                is_bg = (
                    (area > 0.35 * canvas_area)
                    or fill == "none"
                    or _is_light_neutral_stroke_or_fill(fill)
                    or (role_tag in ("container", "backdrop", "decorative-halo") and stroke in ("", "none"))
                )
                if not is_bg and area > 2.0:
                    geom_obstacles.append((
                        "rect",
                        ((bx0 - vx0) * user_to_pt, (by0 - vy0) * user_to_pt, (bx1 - vx0) * user_to_pt, (by1 - vy0) * user_to_pt),
                    ))
        elif tag == "circle":
            cx = _parse_user_dim(node.attrib.get("cx"), vw, user_to_pt)
            cy = _parse_user_dim(node.attrib.get("cy"), vh, user_to_pt)
            cr = _parse_user_dim(node.attrib.get("r"), min(vw, vh), user_to_pt)
            fill_raw = (node.attrib.get("fill") or st.get("fill") or "").strip()
            stroke_raw = (node.attrib.get("stroke") or st.get("stroke") or "").strip().lower()
            m_grad = re.match(r"^url\(#([^)]+)\)$", fill_raw, re.I)
            is_soft_halo = False
            if stroke_raw in ("", "none"):
                if m_grad and m_grad.group(1) in soft_halo_gradient_ids:
                    is_soft_halo = True
                elif (node.attrib.get("data-danqing-role") or node.attrib.get("data-role") or "").lower() in ("decorative-halo", "backdrop"):
                    is_soft_halo = True
                else:
                    raw_op = node.attrib.get("opacity") or st.get("opacity") or node.attrib.get("fill-opacity") or st.get("fill-opacity")
                    try:
                        if raw_op is not None and float(raw_op) <= 0.35 and cr >= 24.0:
                            is_soft_halo = True
                    except ValueError:
                        pass
            if cr > 0.4 and not is_soft_halo:
                bx0, by0, bx1, by1 = _transform_bbox(mat, cx - cr, cy - cr, cx + cr, cy + cr)
                geom_obstacles.append((
                    "circle",
                    ((bx0 - vx0) * user_to_pt, (by0 - vy0) * user_to_pt, (bx1 - vx0) * user_to_pt, (by1 - vy0) * user_to_pt),
                ))
        elif tag in ("line", "polyline", "polygon", "path"):
            stroke = (node.attrib.get("stroke") or st.get("stroke") or "").lower()
            fill = (node.attrib.get("fill") or st.get("fill") or "").lower()
            if (not fill or fill == "none") and _is_light_neutral_stroke_or_fill(stroke):
                return
            if tag == "line":
                pts = [
                    (_parse_user_dim(node.attrib.get("x1"), vw, user_to_pt), _parse_user_dim(node.attrib.get("y1"), vh, user_to_pt)),
                    (_parse_user_dim(node.attrib.get("x2"), vw, user_to_pt), _parse_user_dim(node.attrib.get("y2"), vh, user_to_pt)),
                ]
            elif tag in ("polyline", "polygon"):
                raw_n = [float(x) for x in _NUM_PAIR_RE.findall(node.attrib.get("points", ""))]
                pts = [(raw_n[i], raw_n[i + 1]) for i in range(0, len(raw_n) - 1, 2)]
            else:
                d_str = node.attrib.get("d", "")
                raw_n = [float(x) for x in _NUM_PAIR_RE.findall(d_str)] if len(d_str) < 2000 else []
                pts = [(raw_n[i], raw_n[i + 1]) for i in range(0, min(len(raw_n) - 1, 60), 2)]
            if len(pts) >= 2:
                xs = [pt[0] for pt in pts]
                ys = [pt[1] for pt in pts]
                bx0, by0, bx1, by1 = _transform_bbox(mat, min(xs), min(ys), max(xs), max(ys))
                bw, bh = bx1 - bx0, by1 - by0
                is_tiny_tick = (bw <= 6.0 and bh <= 6.0)
                is_axis_spine = (bw > 0.45 * vw and bh < 2.5) or (bh > 0.45 * vh and bw < 2.5)
                role_tag = (node.attrib.get("data-danqing-role") or node.attrib.get("data-role") or "").lower()
                raw_op_s = node.attrib.get("fill-opacity") or st.get("fill-opacity") or node.attrib.get("opacity") or st.get("opacity")
                is_translucent_halo = False
                if tag in ("polygon", "path") and role_tag in ("backdrop", "decorative-halo"):
                    try:
                        if raw_op_s is not None and float(raw_op_s) <= 0.35:
                            is_translucent_halo = True
                    except ValueError:
                        pass
                is_panel_frame_or_bg = (
                    (bw * bh > 0.35 * canvas_area)
                    or is_translucent_halo
                    or (role_tag in ("container", "backdrop", "decorative-halo") and stroke in ("", "none"))
                    or (
                        _is_light_neutral_stroke_or_fill(fill)
                        and (not stroke or stroke == "none" or _is_light_neutral_stroke_or_fill(stroke))
                    )
                )
                sp_bbox = ((bx0 - vx0) * user_to_pt, (by0 - vy0) * user_to_pt, (bx1 - vx0) * user_to_pt, (by1 - vy0) * user_to_pt)
                if is_axis_spine and not is_panel_frame_or_bg:
                    axis_spines.append(sp_bbox)
                elif not is_tiny_tick and not is_axis_spine and not is_panel_frame_or_bg and (bw > 1.0 or bh > 1.0):
                    if tag == "line" and len(pts) == 2:
                        lp0 = _apply_mat(mat, pts[0][0], pts[0][1])
                        lp1 = _apply_mat(mat, pts[1][0], pts[1][1])
                        line_obstacles.append((
                            ((lp0[0] - vx0) * user_to_pt, (lp0[1] - vy0) * user_to_pt),
                            ((lp1[0] - vx0) * user_to_pt, (lp1[1] - vy0) * user_to_pt),
                        ))
                    else:
                        geom_obstacles.append((tag, sp_bbox))

        for child in node:
            _walk(child, mat, node_fs, nid, node_bold)

    _walk(root, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), css_default_pt, "", css_default_bold)

    max_w_pt = vw * user_to_pt
    max_h_pt = vh * user_to_pt
    glyph_source = "svg_text_dom"
    meta_path = p.with_suffix(".meta.json")
    meta_base_pt: float | None = None
    if meta_path.is_file():
        try:
            _meta_tmp = json.loads(meta_path.read_text(encoding="utf-8"))
            if _meta_tmp.get("base_pt") is not None:
                meta_base_pt = float(_meta_tmp["base_pt"])
        except Exception:
            meta_base_pt = None

    # Fallback BEFORE collision checks when fonts were outlined (Matplotlib path or Cairo grDevices::svg)
    if not text_records and outlined_text_records:
        text_records = outlined_text_records
        glyph_source = "svg_outlined_comment_bbox"

    if not text_records:
        pdf_path = p.with_suffix(".pdf")
        if pdf_path.is_file():
            pdf_records = _extract_companion_pdf_text_records(
                pdf_path,
                svg_w_pt=max_w_pt,
                svg_h_pt=max_h_pt,
                scale_factor=scale_factor,
                meta_base_pt=meta_base_pt,
            )
            if pdf_records:
                text_records = pdf_records
                glyph_source = "companion_pdf_text_bbox"

    if not text_records and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            m_strings = [str(s) for s in (meta.get("canvas_strings") or []) if str(s).strip()]
            m_base_pt = float(meta.get("base_pt") or 7.5)
            if m_strings:
                text_records = [
                    {"text": s, "raw_pt": m_base_pt, "eff_pt": round(m_base_pt * scale_factor, 3), "bbox_pt": (0.0, 0.0, 0.0, 0.0)}
                    for s in m_strings
                ]
                glyph_source = "r_meta_json_fallback"
        except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError):
            pass

    collisions: list[dict[str, Any]] = []
    # Skip bbox geometric checks only when falling back to boxless .meta.json
    has_real_boxes = glyph_source != "r_meta_json_fallback"
    if has_real_boxes:
        tt_pad = min(min_pad_pt, 0.1) if glyph_source == "companion_pdf_text_bbox" else min_pad_pt
        # 1. Text vs Text overlaps
        for i in range(len(text_records)):
            for j in range(i + 1, len(text_records)):
                if _overlap_boxes(text_records[i]["bbox_pt"], text_records[j]["bbox_pt"], pad=tt_pad):
                    collisions.append({
                        "rule": "SVG_TEXT_TEXT_COLLISION",
                        "severity": "HIGH",
                        "detail": f"SVG texts overlap: {text_records[i]['text']!r} vs {text_records[j]['text']!r}",
                    })

        # 2. Text vs foreground data mark overlaps + border clipping
        for tr in text_records:
            bb = tr["bbox_pt"]
            if (
                bb[0] < -border_pad_pt
                or bb[1] < -border_pad_pt
                or bb[2] > max_w_pt + border_pad_pt
                or bb[3] > max_h_pt + border_pad_pt
            ):
                collisions.append({
                    "rule": "SVG_BORDER_CLIPPING",
                    "severity": "HIGH",
                    "detail": f"SVG text {tr['text']!r} clips outside canvas bounds ({max_w_pt:.1f}x{max_h_pt:.1f} pt)",
                })
            hit_geom = False
            for kind, ob in geom_obstacles:
                enclosing = (ob[0] <= bb[0] and bb[2] <= ob[2] and ob[1] <= bb[1] and bb[3] <= ob[3])
                if not enclosing and _overlap_boxes(bb, ob, pad=min_pad_pt):
                    collisions.append({
                        "rule": "SVG_TEXT_GEOMETRY_COLLISION",
                        "severity": "HIGH",
                        "detail": f"SVG text {tr['text']!r} collides with {kind} mark.",
                    })
                    hit_geom = True
                    break
            if not hit_geom:
                for lp0, lp1 in line_obstacles:
                    if _segment_intersects_box(lp0, lp1, bb, pad=min_pad_pt):
                        collisions.append({
                            "rule": "SVG_TEXT_GEOMETRY_COLLISION",
                            "severity": "HIGH",
                            "detail": f"SVG text {tr['text']!r} collides with line mark.",
                        })
                        hit_geom = True
                        break
            if not hit_geom:
                # Flag text straddling cleanly across an axis spine (crosses plot border/spine)
                for sp in axis_spines:
                    sw, sh = sp[2] - sp[0], sp[3] - sp[1]
                    is_vert = (sw < 2.5 and sh > 20.0)
                    is_horiz = (sh < 2.5 and sw > 20.0)
                    if is_vert:
                        straddles_x = (bb[0] < sp[0] - 0.8) and (bb[2] > sp[2] + 0.8)
                        overlaps_y = min(bb[3], sp[3]) > max(bb[1], sp[1])
                        if straddles_x and overlaps_y:
                            collisions.append({
                                "rule": "SVG_TEXT_GEOMETRY_COLLISION",
                                "severity": "HIGH",
                                "detail": f"SVG text {tr['text']!r} crosses vertical axis spine.",
                            })
                            break
                    elif is_horiz:
                        straddles_y = (bb[1] < sp[1] - 0.8) and (bb[3] > sp[3] + 0.8)
                        overlaps_x = min(bb[2], sp[2]) > max(bb[0], sp[0])
                        if straddles_y and overlaps_x:
                            collisions.append({
                                "rule": "SVG_TEXT_GEOMETRY_COLLISION",
                                "severity": "HIGH",
                                "detail": f"SVG text {tr['text']!r} crosses horizontal axis spine.",
                            })
                            break

    eff_pts = [tr["eff_pt"] for tr in text_records if tr["eff_pt"] > 0]
    strings = [tr["text"] for tr in text_records]

    min_obs = round(min(eff_pts), 3) if eff_pts else None
    med_obs = round(statistics.median(eff_pts), 3) if eff_pts else None
    bold_obs: float | None = None
    bold_flagged = [r for r in text_records if "is_bold" in r]
    if bold_flagged:
        bold_obs = round(sum(1 for r in bold_flagged if r.get("is_bold")) / len(bold_flagged), 4)
    if bold_obs is None or (bold_obs == 0.0 and glyph_source in ("companion_pdf_text_bbox", "r_meta_json_fallback")):
        pdf_comp = p.with_suffix(".pdf")
        if pdf_comp.is_file():
            try:
                from .nature_prior import extract_pdf_vector_physics

                phys = extract_pdf_vector_physics(pdf_comp, max_pages=1)
                bf = phys.get("bold_text_fraction")
                if bf is not None and int(phys.get("text_chars_stream") or phys.get("total_text_chars") or 0) > 0:
                    bold_obs = round(float(bf), 4)
            except (OSError, ValueError, TypeError, KeyError):
                pass
    cjk_leaks = [
        {"role": "svg_text", "text": s, "char": m.group(0)}
        for s in strings
        for m in [_CJK_RE.search(s)]
        if m
    ]
    internal_jargon_hits = find_internal_jargon_hits(strings)
    nomenclature_report = check_publication_nomenclature(
        strings,
        glossary=glossary,
        profile=nomenclature_profile,
        file_name=p.name,
    )

    from .anti_toy_gates import audit_svg_hollow_containers
    from .visual_forensics_v321 import (
        audit_canvas_footnote_and_inference_labels,
        audit_xtick_label_collisions,
    )

    hollow_report = audit_svg_hollow_containers(p)
    invisible_hatch_hits = audit_svg_invisible_same_color_hatch(p)
    advisory_warnings = audit_canvas_footnote_and_inference_labels(
        text_records,
        max_h_pt=max_h_pt,
        file_name=p.name,
    )
    advisory_warnings.extend(
        audit_xtick_label_collisions(
            svg_path=p,
            text_records=text_records,
            file_name=p.name,
        )
    )

    blocking: list[str] = []
    if t_mode == "print_dense_cell" and float(target_width_in) > 7.25 + 1e-6:
        blocking.append(
            f"PRINT_DENSE_MODE_ON_WIDE_SLIDE_FORBIDDEN: typography_mode='print_dense_cell' is restricted to "
            f"journal print figures (target_width_in <= 7.25 in), got {float(target_width_in):.2f} in."
        )
    if cjk_leaks:
        blocking.append(f"CJK characters on SVG canvas: {cjk_leaks[0]['char']!r}")
    if internal_jargon_hits:
        blocking.append(f"Internal audit token leaked: {internal_jargon_hits[0]['token']!r}")
    if collisions:
        blocking.append(f"SVG collision ({collisions[0]['rule']}): {collisions[0]['detail']}")
    for h_f in hollow_report.get("findings") or []:
        blocking.append(f"{h_f['rule_code']}: {h_f['detail']}")
    for ih_f in invisible_hatch_hits:
        blocking.append(f"{ih_f['rule_code']}: {ih_f['detail']}")
    if min_obs is not None and min_obs < eff_min_floor - 1e-6:
        blocking.append(f"SVG projected font below floor: min_eff_pt={min_obs:.2f} < {eff_min_floor:.2f} pt")
    if t_mode == "print_dense_cell" and med_obs is not None and med_obs < 6.0 - 1e-6:
        blocking.append(f"SVG print_dense_cell median font below floor: median_eff_pt={med_obs:.2f} < 6.00 pt")
    if t_mode == "slide_ppt":
        if med_obs is not None and med_obs < 7.6 - 1e-6:
            blocking.append(f"SVG slide_ppt median font below floor: median_eff_pt={med_obs:.2f} < 7.60 pt")
        if bold_obs is not None and bold_obs > 0.75 + 1e-6:
            blocking.append(f"SVG slide_ppt bold ratio exceeded: bold_ratio={bold_obs:.2f} > 0.75")
    if nomenclature_report.get("enforced") and any(f.get("severity") in ("CRITICAL", "HIGH") for f in nomenclature_report.get("findings", [])):
        first_n = nomenclature_report["findings"][0]
        blocking.append(f"Nomenclature defect ({first_n['rule_code']}): {first_n['detail']}")

    manifest: dict[str, Any] = {
        "schema_version": "danqing.canvas_manifest.v1.0",
        "source_backend": "svg_dom",
        "glyph_extraction_source": glyph_source,
        "typography_mode": t_mode,
        "effective_font_floors_pt": {
            "min": float(eff_min_floor),
            "median": 6.0 if t_mode == "print_dense_cell" else 7.6,
        },
        "svg_file": p.name,
        "fig_width_in": round(fig_w_in, 4),
        "fig_height_in": round(fig_h_in, 4),
        "target_width_in": round(float(target_width_in), 4),
        "scale_factor": round(scale_factor, 4),
        "min_eff_pt_observed": min_obs,
        "median_eff_pt_observed": med_obs,
        "bold_ratio_observed": bold_obs,
        "text_artist_count": len(text_records),
        "canvas_strings": strings,
        "text_entries": [
            {"text": r["text"], "raw_pt": r["raw_pt"], "eff_pt": r["eff_pt"], "is_bold": bool(r.get("is_bold", False))}
            for r in text_records
        ],
        "cjk_leaks": cjk_leaks,
        "internal_jargon_hits": internal_jargon_hits,
        "collision_report": {
            "collision_count": len(collisions),
            "collisions": collisions,
        },
        "hollow_container_report": hollow_report,
        "invisible_hatch_hits": invisible_hatch_hits,
        "nomenclature_report": nomenclature_report,
        "advisory_warnings": advisory_warnings,
        "strict_passed": len(blocking) == 0,
        "blocking_errors": blocking,
    }
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    return manifest
