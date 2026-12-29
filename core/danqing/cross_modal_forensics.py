"""Cross-Modal Figure-Table-Text Triangulation Forensics (`CM1`-`CM4`) for Danqing v3.0 / P3.

Verifies quantitative conservation across vector figure geometry (PDF / SVG), companion
summary tables (`Mean +/- SD`, `n`, `P`-value), raw Nature/eLife `Source Data` workbooks
(`.xlsx`/`.csv`/`.tsv`/`.zip`), and manuscript captions:
  - CM1 (`sample_size_dot_conservation`): Replicate dot markers per group vs reported group N.
  - CM2 (`bar_magnitude_axis_conservation`): Least-squares Y-axis tick calibration vs bar heights & table means.
  - CM3 (`significance_bracket_p_conservation`): Figure bracket stars/annotations (`*..****`, `ns`, `P`) vs table P-values.
  - CM4 (`source_data_figure_roundtrip`): Multi-sheet Source Data tables vs multi-page PDF/SVG boxplots,
    bars, scatter points, and line / Kaplan-Meier polylines.
"""

from __future__ import annotations

import csv
import io
import math
import re
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pikepdf
from lxml import etree

from .pdf_engine import _extract_text_items, parse_pdf_scene
from .svg_engine import _local_shape_bbox, _mat_mul2d, _parse_svg_transform, _xform_bbox, parse_svg_scene
from .triad_contract import load_merged_domain_pack_lists

_PVAL_TOKEN_RE = re.compile(
    r"(?:^|[\s_\-/(\[])(?:p(?:[-_\s]?val(?:ue)?|[-_\s]?adj)?|padj|adj[-_\s]?p|adjusted[-_\s]?p|fdr|bh[-_\s]?fdr|fdr[-_\s]?bh|q[-_\s]?val(?:ue)?|pvalue)(?:$|[\s_\-/)\]:])",
    re.IGNORECASE,
)
_NON_PVAL_HEADERS_FALLBACK = frozenset(
    {
        "ppm_value", "protein_value", "peptide_value", "tpm_value", "fpkm_value",
        "rpkm_value", "cp_value", "intensity_value", "lfq_value", "tmt_value",
        "rt_value", "mz_value",
    }
)


def _is_pvalue_header(header_lower: str) -> bool:
    """Strict token-boundary P-value header classifier excluding proteomics/omics value columns."""
    hl = (header_lower or "").strip().lower()
    if not hl:
        return False
    norm_us = re.sub(r"[\s\-]+", "_", hl)
    domain_non_p = set(load_merged_domain_pack_lists().get("non_pvalue_numeric_headers") or ()) | _NON_PVAL_HEADERS_FALLBACK
    if hl in domain_non_p or norm_us in domain_non_p:
        return False
    if re.search(
        r"(?:^|_)(?:ppm|protein|peptide|tpm|fpkm|rpkm|cp|intensity|lfq|tmt|rt|mz|ibaq|log2fc|fc|fold|auc|ic50|score|count|mean|median|sd|se)(?:_?value|_?val)?(?:$|_)",
        norm_us,
    ) and not re.search(r"(?:^|_)(?:p_?val|p_?value|p_?adj|padj|adj_?p|fdr|q_?val|q_?value)(?:$|_)", norm_us):
        return False
    return bool(_PVAL_TOKEN_RE.search(hl))

_NUM_TICK_RE = re.compile(r"^[-+\u2212]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?$")
_STAR_SIG_RE = re.compile(r"^([*\u2217]{1,4}|n\.?s\.?)$", re.IGNORECASE)
_INLINE_P_RE = re.compile(r"\b[pP](?:\s*-?\s*adj(?:usted)?|\s*value)?\s*([=<>≤≥])\s*(0?\.\d+|1\.0+|[1-9](?:\.\d+)?[eE][-+]?\d+)")
_MEAN_CELL_RE = re.compile(r"^\s*([-+\u2212]?\d+(?:\.\d+)?)(?:\s*(?:±|\+/-|\+/−|\()\s*\d+(?:\.\d+)?\s*\)?)?\s*%?\s*$")
_N_PAIR_RE = re.compile(r"([A-Za-z0-9_.\-/ ]{2,32}?)\s*\(\s*[nN]\s*=\s*(\d+)\s*\)")
_P_TOK_RE = re.compile(r"^\s*([<>=≤≥]?)\s*(0?\.\d+|1(?:\.0+)?|[1-9](?:\.\d+)?[eE][-+]?\d+)\s*([*\u2020\u2021]*)\s*$")


def _normalize_label(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _parse_float_safe(s: str) -> float | None:
    try:
        cleaned = str(s).strip().replace("\u2212", "-").replace(",", "")
        val = float(cleaned)
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _extract_pdf_primitives(pdf_bytes: bytes, page_index: int = 0) -> dict[str, Any]:
    """Extract top-left page-space texts, vector bar rects, scatter points, and line segments from PDF."""
    with pikepdf.open(io.BytesIO(pdf_bytes)) as pdf:
        page = pdf.pages[page_index]
        mbox = [float(x) for x in page.MediaBox]
        page_w = float(mbox[2] - mbox[0])
        page_h = float(mbox[3] - mbox[1])

        raw_texts = _extract_text_items(pdf_bytes, page_h=page_h, page_index=page_index)
        texts: list[dict[str, Any]] = []
        for t in raw_texts:
            x0, y0, x1, y1 = t.bbox
            texts.append(
                {
                    "text": t.text.strip(),
                    "bbox": (x0, y0, x1, y1),
                    "cx": 0.5 * (x0 + x1),
                    "cy": 0.5 * (y0 + y1),
                }
            )

        bars: list[dict[str, Any]] = []
        points: list[dict[str, Any]] = []
        lines: list[tuple[float, float, float, float]] = []
        rect_boxes: list[dict[str, Any]] = []
        h_segments: list[tuple[float, float, float]] = []
        v_segments: list[tuple[float, float, float]] = []
        polylines: list[list[tuple[float, float]]] = []

        def _mm(m1: tuple[float, float, float, float, float, float], m2: tuple[float, float, float, float, float, float]) -> tuple[float, float, float, float, float, float]:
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

        def _pt(ctm: tuple[float, float, float, float, float, float], x: float, y: float) -> tuple[float, float]:
            px = ctm[0] * x + ctm[2] * y + ctm[4]
            py = ctm[1] * x + ctm[3] * y + ctm[5]
            return (px - mbox[0], page_h - (py - mbox[1]))

        def _walk_stream(stream_obj: pikepdf.Object, resources: pikepdf.Object | None, init_ctm: tuple[float, float, float, float, float, float], depth: int) -> None:
            if depth > 6:
                return
            try:
                ops = pikepdf.parse_content_stream(stream_obj)
            except Exception:
                return
            ctm = init_ctm
            fill_rgb = (0.0, 0.0, 0.0)
            stack: list[tuple[tuple[float, float, float, float, float, float], tuple[float, float, float]]] = []
            subpaths: list[list[tuple[float, float, bool]]] = []
            cur_sub: list[tuple[float, float, bool]] = []
            clip_pending = False
            xobjs = resources.get("/XObject") if resources else None

            def _flush_sub(closed: bool = False) -> None:
                nonlocal cur_sub
                if cur_sub:
                    if closed:
                        cur_sub[-1] = (cur_sub[-1][0], cur_sub[-1][1], True)
                    subpaths.append(cur_sub)
                    cur_sub = []

            for operands, operator in ops:
                op = str(operator)
                if op == "q":
                    stack.append((ctm, fill_rgb))
                elif op == "Q":
                    if stack:
                        ctm, fill_rgb = stack.pop()
                elif op == "cm" and len(operands) >= 6:
                    mat = tuple(float(x) for x in operands[:6])
                    ctm = _mm(ctm, mat)  # type: ignore[arg-type]
                elif op == "rg" and len(operands) >= 3:
                    fill_rgb = (float(operands[0]), float(operands[1]), float(operands[2]))
                elif op == "g" and len(operands) >= 1:
                    g = float(operands[0])
                    fill_rgb = (g, g, g)
                elif op == "k" and len(operands) >= 4:
                    c, m, y_k, k_v = [float(x) for x in operands[:4]]
                    fill_rgb = ((1.0 - c) * (1.0 - k_v), (1.0 - m) * (1.0 - k_v), (1.0 - y_k) * (1.0 - k_v))
                elif op == "m" and len(operands) >= 2:
                    _flush_sub(False)
                    cur_sub = [(*_pt(ctm, float(operands[0]), float(operands[1])), False)]
                elif op == "l" and len(operands) >= 2:
                    cur_sub.append((*_pt(ctm, float(operands[0]), float(operands[1])), False))
                elif op in ("c", "v", "y") and len(operands) >= 4:
                    for k_i in range(0, len(operands) - 1, 2):
                        cur_sub.append((*_pt(ctm, float(operands[k_i]), float(operands[k_i + 1])), False))
                elif op == "h":
                    _flush_sub(True)
                elif op == "re" and len(operands) >= 4:
                    _flush_sub(False)
                    rx, ry, rw, rh = [float(x) for x in operands[:4]]
                    p1 = _pt(ctm, rx, ry)
                    p2 = _pt(ctm, rx + rw, ry)
                    p3 = _pt(ctm, rx + rw, ry + rh)
                    p4 = _pt(ctm, rx, ry + rh)
                    subpaths.append([(p1[0], p1[1], False), (p2[0], p2[1], False), (p3[0], p3[1], False), (p4[0], p4[1], True)])
                elif op in ("W", "W*"):
                    clip_pending = True
                elif op == "n":
                    subpaths.clear()
                    cur_sub = []
                    clip_pending = False
                elif op in ("f", "F", "f*", "S", "s", "B", "b", "B*", "b*"):
                    _flush_sub(False)
                    is_fill = op in ("f", "F", "f*", "B", "b", "B*", "b*")
                    is_stroke = op in ("S", "s", "B", "b", "B*", "b*")
                    is_near_white = is_fill and not is_stroke and (min(fill_rgb) > 0.965)
                    if not clip_pending:
                        for sp in subpaths:
                            xs = [p[0] for p in sp]
                            ys = [p[1] for p in sp]
                            x0, x1 = min(xs), max(xs)
                            y0, y1 = min(ys), max(ys)
                            w, h = x1 - x0, y1 - y0
                            if w > 0.72 * page_w and h > 0.72 * page_h:
                                continue
                            # Check pure 2-point horizontal / vertical stroke segments
                            if len(sp) <= 4 and is_stroke and not is_fill:
                                if w >= 3.0 and h <= 1.5 and len(sp) == 2:
                                    h_segments.append((x0, 0.5 * (y0 + y1), x1))
                                if h >= 3.0 and w <= 1.5 and len(sp) == 2:
                                    v_segments.append((0.5 * (x0 + x1), y0, y1))
                                if w >= 8.0 and h <= 2.0:
                                    lines.append((x0, 0.5 * (y0 + y1), x1, 0.5 * (y0 + y1)))
                                elif len(sp) >= 3 and w >= 8.0 and h <= 24.0:
                                    # Check top horizontal span of U/bracket polyline `[down, right, down]`
                                    ys_round = [round(y, 1) for y in ys]
                                    if len(set(ys_round)) == 2 and ys_round.count(min(ys_round)) >= 2:
                                        top_y = min(ys)
                                        top_xs = [px for px, py, _ in sp if abs(py - top_y) <= 1.2]
                                        if len(top_xs) >= 2 and (max(top_xs) - min(top_xs)) >= 6.0:
                                            lines.append((min(top_xs), top_y, max(top_xs), top_y))

                            # Capture stroked data / KM polylines (exclude closed 4-corner frames)
                            if is_stroke and not is_fill and len(sp) >= 3:
                                uniq_x_sp = len({round(x, 1) for x in xs})
                                uniq_y_sp = len({round(y, 1) for y in ys})
                                is_closed_rect = bool(sp[-1][2]) and len(sp) in (4, 5) and uniq_x_sp <= 3 and uniq_y_sp <= 3
                                if not is_closed_rect and w >= 12.0 and (uniq_x_sp >= 3 or len(sp) >= 5):
                                    polylines.append([(float(p[0]), float(p[1])) for p in sp])

                            if is_near_white:
                                continue
                            # Compact scatter marker / dot detection
                            if 1.1 <= w <= 14.0 and 1.1 <= h <= 14.0 and 0.55 <= (w / max(h, 1e-6)) <= 1.85 and len(sp) >= 4:
                                # Exclude tall narrow bars if height >> bar dot radius, keep circular / small square markers
                                is_axis_box_frame = (len(sp) == 4 and w >= 11.0 and h >= 11.0 and not any(len(sp) > 6 for _ in [0]))
                                if len(sp) >= 6 or (max(w, h) <= 10.5 and not is_axis_box_frame):
                                    points.append({"cx": 0.5 * (x0 + x1), "cy": 0.5 * (y0 + y1), "r": 0.25 * (w + h), "bbox": (x0, y0, x1, y1)})
                                    continue
                            # Rectangular box / bar candidate (filled or stroked rectangle inside page)
                            if w >= 4.0 and h >= 1.5 and w <= 0.45 * page_w and h <= 0.85 * page_h:
                                uniq_x = len({round(x, 1) for x in xs})
                                uniq_y = len({round(y, 1) for y in ys})
                                if uniq_x <= 3 and uniq_y <= 3 and len(sp) in (4, 5):
                                    rect_rec = {
                                        "bbox": (x0, y0, x1, y1),
                                        "cx": 0.5 * (x0 + x1),
                                        "y0": y0,
                                        "y1": y1,
                                        "w": w,
                                        "h": h,
                                        "is_fill": is_fill,
                                        "is_stroke": is_stroke,
                                    }
                                    rect_boxes.append(rect_rec)
                                    if is_fill and w >= 5.0 and h >= 2.0:
                                        bars.append({"bbox": (x0, y0, x1, y1), "cx": 0.5 * (x0 + x1), "y0": y0, "y1": y1, "w": w, "h": h})
                    subpaths.clear()
                    cur_sub = []
                    clip_pending = False
                elif op == "Do" and len(operands) >= 1 and xobjs is not None:
                    x_name = str(operands[0])
                    if x_name in xobjs:
                        xo = xobjs[x_name]
                        if str(xo.get("/Subtype", "")) == "/Form":
                            f_res = xo.get("/Resources") or resources
                            f_mat = tuple(float(v) for v in xo.Matrix) if "/Matrix" in xo else (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
                            _walk_stream(xo, f_res, _mm(ctm, f_mat), depth + 1)  # type: ignore[arg-type]

        _walk_stream(page, page.get("/Resources"), (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), 0)
        return {
            "page_index": page_index,
            "page_width": page_w,
            "page_height": page_h,
            "texts": texts,
            "bars": bars,
            "points": points,
            "lines": lines,
            "rect_boxes": rect_boxes,
            "h_segments": h_segments,
            "v_segments": v_segments,
            "polylines": polylines,
        }


def _extract_svg_primitives(svg_bytes: bytes, filename: str) -> dict[str, Any]:
    """Extract screen-space texts, vector bar rects, scatter points, and bracket lines from SVG."""
    sc = parse_svg_scene(svg_bytes, filename, scene_id=filename)
    parser = etree.XMLParser(remove_blank_text=False, recover=True)
    root = etree.fromstring(svg_bytes, parser=parser)
    defs_by_id: dict[str, etree._Element] = {
        str(e.get("id")): e for e in root.iter() if isinstance(e.tag, str) and e.get("id")
    }
    texts: list[dict[str, Any]] = []
    bars: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    lines: list[tuple[float, float, float, float]] = []
    rect_boxes: list[dict[str, Any]] = []
    h_segments: list[tuple[float, float, float]] = []
    v_segments: list[tuple[float, float, float]] = []
    polylines: list[list[tuple[float, float]]] = []

    def _walk(el: etree._Element, mat: tuple[float, float, float, float, float, float]) -> None:
        if not isinstance(el.tag, str):
            return
        local_m = _parse_svg_transform(el.attrib.get("transform"))
        cur_m = _mat_mul2d(mat, local_m)
        tag = etree.QName(el.tag).localname.lower()
        if tag in ("defs", "clippath", "mask", "pattern", "metadata"):
            return
        if tag == "g" and re.match(r"^text_\d+$", el.get("id") or ""):
            has_text_tag = any(isinstance(d.tag, str) and etree.QName(d).localname == "text" for d in el.iter())
            if not has_text_tag:
                comments = [(c.text or "").strip() for c in el if isinstance(c, etree._Comment) and (c.text or "").strip()]
                c_txt = " ".join(" ".join(comments).split()).strip()
                if c_txt:
                    loc_tb = _local_shape_bbox(el, defs_by_id, sc.width, sc.height)
                    if loc_tb is not None:
                        x0, y0, x1, y1 = _xform_bbox(cur_m, *loc_tb)
                        texts.append({"text": c_txt, "bbox": (x0, y0, x1, y1), "cx": 0.5 * (x0 + x1), "cy": 0.5 * (y0 + y1)})
                return
        if tag == "text":
            txt = " ".join("".join(el.itertext()).split()).strip()
            if txt:
                x = float(_parse_float_safe(el.attrib.get("x", "0")) or 0.0)
                y = float(_parse_float_safe(el.attrib.get("y", "0")) or 0.0)
                fs_raw = el.attrib["font-size"] if "font-size" in el.attrib else "10"
                fs = float(_parse_float_safe(fs_raw) or 10.0)
                x0, y0, x1, y1 = _xform_bbox(cur_m, x, y - fs, x + max(4.0, 0.55 * fs * len(txt)), y)
                texts.append({"text": txt, "bbox": (x0, y0, x1, y1), "cx": 0.5 * (x0 + x1), "cy": 0.5 * (y0 + y1)})
            return

        if tag in ("line", "polyline", "path"):
            loc_bb = _local_shape_bbox(el, defs_by_id, sc.width, sc.height)
            if loc_bb is not None:
                x0, y0, x1, y1 = _xform_bbox(cur_m, *loc_bb)
                w, h = x1 - x0, y1 - y0
                if w >= 8.0 and h <= 24.0:
                    lines.append((x0, y0, x1, y0))
                if w >= 3.0 and h <= 1.5:
                    h_segments.append((x0, 0.5 * (y0 + y1), x1))
                if h >= 3.0 and w <= 1.5:
                    v_segments.append((0.5 * (x0 + x1), y0, y1))
        for child in el:
            _walk(child, cur_m)

    _walk(root, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0))

    for inst in sc.paint_instances.values():
        if inst.is_bg_white or inst.in_axis_group:
            continue
        x0, y0, x1, y1 = inst.bbox
        w, h = x1 - x0, y1 - y0
        if w > 0.72 * sc.width and h > 0.72 * sc.height:
            continue
        if inst.use_ref_id is not None or (
            1.1 <= w <= 14.0 and 1.1 <= h <= 14.0 and 0.55 <= (w / max(h, 1e-6)) <= 1.85 and not inst.is_line_only
        ):
            points.append({"cx": 0.5 * (x0 + x1), "cy": 0.5 * (y0 + y1), "r": 0.25 * (w + h), "bbox": (x0, y0, x1, y1)})
        elif inst.fill_hex and not inst.is_line_only and w >= 5.0 and h >= 2.0 and w <= 0.45 * sc.width:
            bar_rec = {"bbox": (x0, y0, x1, y1), "cx": 0.5 * (x0 + x1), "y0": y0, "y1": y1, "w": w, "h": h}
            bars.append(bar_rec)
            rect_boxes.append({**bar_rec, "is_fill": True, "is_stroke": bool(inst.stroke_hex)})

    return {
        "page_index": 0,
        "page_width": sc.width,
        "page_height": sc.height,
        "texts": texts,
        "bars": bars,
        "points": points,
        "lines": lines,
        "rect_boxes": rect_boxes,
        "h_segments": h_segments,
        "v_segments": v_segments,
        "polylines": polylines,
    }


def _calibrate_all_yaxis_clusters(texts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Identify all linear vertical Y-axis tick clusters across single- or multi-panel figures."""
    num_items: list[dict[str, Any]] = []
    for t in texts:
        tok = t["text"].strip()
        if not _NUM_TICK_RE.match(tok):
            continue
        v = _parse_float_safe(tok)
        if v is None:
            continue
        num_items.append({**t, "val": v})
    if len(num_items) < 3:
        return []

    num_items.sort(key=lambda it: it["bbox"][2])
    raw_clusters: list[dict[str, Any]] = []
    for anchor in num_items:
        xr = anchor["bbox"][2]
        cand = sorted(
            [it for it in num_items if abs(it["bbox"][2] - xr) <= 14.0],
            key=lambda c: c["cy"],
        )
        dedup_ticks: list[dict[str, Any]] = []
        for it in cand:
            if dedup_ticks and abs(it["cy"] - dedup_ticks[-1]["cy"]) <= 2.0:
                if abs(it["bbox"][2] - xr) < abs(dedup_ticks[-1]["bbox"][2] - xr):
                    dedup_ticks[-1] = it
                continue
            dedup_ticks.append(it)
        if len(dedup_ticks) < 3:
            continue

        # Split at vertical subplot boundaries where tick values reset upward (v_next > v_prev)
        segments: list[list[dict[str, Any]]] = [[dedup_ticks[0]]]
        for nxt in dedup_ticks[1:]:
            if nxt["val"] > segments[-1][-1]["val"] + 1e-9:
                segments.append([nxt])
            else:
                segments[-1].append(nxt)

        for seg in segments:
            if len(seg) < 3:
                continue
            ys = np.array([c["cy"] for c in seg], dtype=np.float64)
            vs = np.array([c["val"] for c in seg], dtype=np.float64)
            if np.ptp(ys) < 25.0 or np.ptp(vs) <= 1e-9:
                continue
            diffs_v = np.diff(vs)
            if not np.all(diffs_v <= 1e-9):
                continue
            A = np.column_stack([ys, np.ones_like(ys)])
            coef, *_ = np.linalg.lstsq(A, vs, rcond=None)
            pred = A @ coef
            ss_res = float(np.sum((vs - pred) ** 2))
            ss_tot = float(np.sum((vs - np.mean(vs)) ** 2))
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0
            if r2 < 0.995:
                continue
            a, b = np.polyfit(ys, vs, 1)
            pred_poly = a * ys + b
            r2_poly = 1.0 - float(np.sum((vs - pred_poly) ** 2)) / max(1e-12, float(np.sum((vs - np.mean(vs)) ** 2)))
            raw_clusters.append(
                {
                    "a": float(a),
                    "b": float(b),
                    "r2": round(r2_poly, 6),
                    "axis_x_right": max(c["bbox"][2] for c in seg),
                    "min_val": float(np.min(vs)),
                    "max_val": float(np.max(vs)),
                    "y_min": float(np.min(ys)),
                    "y_max": float(np.max(ys)),
                    "n_ticks": len(seg),
                    "axis_rank": len(seg) * 10.0 + r2,
                }
            )

    deduped: list[dict[str, Any]] = []
    for cl in sorted(raw_clusters, key=lambda c: (-c["axis_rank"], c["axis_x_right"])):
        overlaps = any(
            abs(cl["axis_x_right"] - ex["axis_x_right"]) <= 16.0
            and min(cl["y_max"], ex["y_max"]) > max(cl["y_min"], ex["y_min"]) - 5.0
            for ex in deduped
        )
        if not overlaps:
            deduped.append(cl)
    return deduped


def _calibrate_yaxis_ticks(texts: list[dict[str, Any]], bars: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Fit least-squares linear mapping value = a * cy + b across aligned Y-axis numeric tick labels."""
    clusters = _calibrate_all_yaxis_clusters(texts)
    if not clusters:
        return None
    min_bar_x = min((b["bbox"][0] for b in bars), default=None)
    best_cl = max(
        clusters,
        key=lambda c: c["axis_rank"] + (15.0 if min_bar_x is not None and c["axis_x_right"] <= min_bar_x + 4.0 else 0.0),
    )
    return best_cl


def _deduplicate_bars(
    bars: list[dict[str, Any]],
    axis_info: dict[str, Any] | None,
    x_max_bound: float | None = None,
) -> list[dict[str, Any]]:
    """Collapse stroked+filled duplicate bar paths and retain genuine baseline-anchored plot bars."""
    if not bars:
        return []
    # Filter to bars strictly to the right of y-axis ticks and overlapping y-axis vertical range
    cand = list(bars)
    if axis_info is not None:
        cand = [
            b
            for b in cand
            if b["bbox"][0] >= axis_info["axis_x_right"] - 4.0
            and (x_max_bound is None or b["bbox"][2] <= x_max_bound)
            and b["y1"] >= axis_info["y_min"] - 10.0
            and b["y0"] <= axis_info["y_max"] + 15.0
        ]
    if not cand:
        return []
    # Deduplicate concentric rects at nearly identical center x and height
    dedup: list[dict[str, Any]] = []
    for b in sorted(cand, key=lambda x: (-x["w"], -x["h"])):
        if any(abs(b["cx"] - d["cx"]) <= 2.5 and abs(b["y0"] - d["y0"]) <= 2.5 and abs(b["y1"] - d["y1"]) <= 2.5 for d in dedup):
            continue
        dedup.append(b)
    # Identify dominant baseline y1 (modal bar bottom within 3 pt) if >= 2 bars
    if len(dedup) >= 2:
        y1_vals = sorted(d["y1"] for d in dedup)
        best_base = max(y1_vals, key=lambda yv: sum(1 for y2 in y1_vals if abs(y2 - yv) <= 3.0))
        aligned = [d for d in dedup if abs(d["y1"] - best_base) <= 4.0 and d["w"] <= 140.0]
        if len(aligned) >= 2:
            dedup = aligned
    dedup.sort(key=lambda b: b["cx"])
    return dedup


def _extract_group_labels_for_bars(bars: list[dict[str, Any]], texts: list[dict[str, Any]]) -> list[str]:
    """Match each bar column center to the nearest x-tick label strictly beneath the bar baseline."""
    if not bars:
        return []
    base_y = max(b["y1"] for b in bars)
    below_texts = [
        t for t in texts
        if base_y - 2.0 <= t["bbox"][1] <= base_y + 42.0
        and not _NUM_TICK_RE.match(t["text"])
        and not _STAR_SIG_RE.match(t["text"])
    ]
    labels: list[str] = []
    for idx, b in enumerate(bars):
        cand = sorted(below_texts, key=lambda t: abs(t["cx"] - b["cx"]) + 0.35 * max(0.0, t["bbox"][1] - base_y))
        if cand and abs(cand[0]["cx"] - b["cx"]) <= max(28.0, b["w"] * 1.1):
            labels.append(cand[0]["text"])
        else:
            labels.append(f"Group_{idx + 1}")
    return labels


def _extract_table_group_specs(
    table_headers: list[str],
    table_body: list[list[str]],
    caption_or_text: str,
) -> tuple[dict[str, int], list[dict[str, Any]], dict[str, float]]:
    """Extract normalized table group sample sizes N, reported means, and pairwise/group P-values."""
    n_by_group: dict[str, int] = {}
    means_list: list[dict[str, Any]] = []
    pvals_by_key: dict[str, float] = {}

    # Sample sizes from caption `(GroupA, n=12)` or `n = 12 per group`
    for m_np in _N_PAIR_RE.finditer(caption_or_text or ""):
        n_by_group[_normalize_label(m_np.group(1))] = int(m_np.group(2))
    m_per = re.search(r"\bn\s*=\s*(\d+)\s*(?:per\s+(?:group|arm)|mice|samples|replicates)?", caption_or_text or "", re.IGNORECASE)
    cap_uniform_n: int | None = int(m_per.group(1)) if (m_per and not n_by_group) else None

    hdr_lows = [str(h).strip().lower() for h in table_headers]
    n_col_idx: int | None = None
    mean_col_idxs: list[int] = []
    p_col_idxs: list[int] = []
    for ci, hl in enumerate(hdr_lows):
        if ci == 0:
            continue
        if hl in ("n", "no.", "sample size", "replicates", "dots"):
            n_col_idx = ci
        elif _is_pvalue_header(hl):
            p_col_idxs.append(ci)
        elif any(k in hl for k in ("mean", "value", "level", "expr", "conc", "score", "rate", "height", "magnitude")) or ("±" in hl):
            mean_col_idxs.append(ci)
        elif _N_PAIR_RE.search(str(table_headers[ci])):
            m_hn = _N_PAIR_RE.search(str(table_headers[ci]))
            if m_hn:
                n_by_group[_normalize_label(m_hn.group(1))] = int(m_hn.group(2))
                mean_col_idxs.append(ci)

    # Fallback: if no dedicated mean header keyword matched, check first non-N non-P numeric summary column
    if not mean_col_idxs:
        for ci in range(1, len(table_headers)):
            if ci != n_col_idx and ci not in p_col_idxs:
                mean_col_idxs.append(ci)

    # Row-major group tables: Row label = group name
    for r_i, row in enumerate(table_body):
        if not row:
            continue
        r_lbl_raw = str(row[0]).strip()
        r_key = _normalize_label(r_lbl_raw)
        if not r_key:
            continue
        if n_col_idx is not None and n_col_idx < len(row):
            n_v = _parse_float_safe(row[n_col_idx])
            if n_v is not None and 1 <= int(round(n_v)) <= 500:
                n_by_group[r_key] = int(round(n_v))
        elif cap_uniform_n is not None and r_key not in n_by_group:
            n_by_group[r_key] = cap_uniform_n

        # Check mean columns
        for ci in mean_col_idxs:
            if ci >= len(row):
                continue
            cell = str(row[ci]).strip()
            m_mc = _MEAN_CELL_RE.match(cell)
            if m_mc:
                mv = _parse_float_safe(m_mc.group(1))
                if mv is not None:
                    dec = len(m_mc.group(1).split(".")[1]) if "." in m_mc.group(1) else 1
                    col_lbl = _normalize_label(table_headers[ci]) if ci < len(table_headers) else ""
                    means_list.append(
                        {
                            "row": r_i,
                            "col": ci,
                            "label": r_lbl_raw,
                            "norm_label": r_key,
                            "col_norm_label": col_lbl,
                            "mean": mv,
                            "decimals": dec,
                        }
                    )
                    break

        # Check P-value columns
        for ci in p_col_idxs:
            if ci >= len(row):
                continue
            m_pv = _P_TOK_RE.match(str(row[ci]))
            if m_pv:
                pv = _parse_float_safe(m_pv.group(2))
                if pv is not None:
                    pvals_by_key[r_key] = pv

    # Scan caption for explicit inline `GroupA vs GroupB: P = ...` or `P = ...`
    if caption_or_text:
        cap_p_re = re.compile(
            r"([A-Za-z0-9_.\-/ ]{2,42}?)\s*[:(]\s*[pP](?:\s*-?\s*adj(?:usted)?|\s*value)?\s*([=<>≤≥])\s*(0?\.\d+|1(?:\.0+)?|[1-9](?:\.\d+)?[eE][-+]?\d+)"
        )
        for m_cp in cap_p_re.finditer(caption_or_text):
            pv = _parse_float_safe(m_cp.group(3))
            if pv is not None:
                pvals_by_key[_normalize_label(m_cp.group(1))] = pv

    return n_by_group, means_list, pvals_by_key


def audit_cross_modal_bundle(
    figure_bytes: bytes,
    filename: str,
    table_headers: list[str],
    table_body: list[list[str]],
    caption_or_text: str = "",
    page_index: int = 0,
) -> dict[str, Any]:
    """Verify CM1 (sample-size dots), CM2 (axis-calibrated bars), and CM3 (significance vs P) cross-modally."""
    fname = (filename or "figure.pdf").lower()
    if fname.endswith(".svg") or figure_bytes.lstrip().startswith((b"<svg", b"<?xml")):
        geom = _extract_svg_primitives(figure_bytes, filename)
    else:
        geom = _extract_pdf_primitives(figure_bytes, page_index=page_index)

    texts = geom["texts"]
    n_by_group, means_list, pvals_by_key = _extract_table_group_specs(table_headers, table_body, caption_or_text)
    known_labels = {m["norm_label"] for m in means_list if m["norm_label"]} | {k for k in n_by_group if k}
    for pk in pvals_by_key:
        for part in pk.split(" vs "):
            if part.strip():
                known_labels.add(part.strip())

    def _lbl_matches_known(nl: str) -> bool:
        if not nl:
            return False
        return any(
            kl == nl or (len(nl) >= 3 and len(kl) >= 3 and (nl in kl or kl in nl))
            for kl in known_labels
        )

    axis_clusters = _calibrate_all_yaxis_clusters(texts)
    axis_info: dict[str, Any] | None = None
    bars: list[dict[str, Any]] = []
    bar_labels: list[str] = []
    if axis_clusters:
        best_tuple: tuple[int, int, float] | None = None
        for ax_c in axis_clusters:
            x_max_b = min(
                (
                    o["axis_x_right"] - 10.0
                    for o in axis_clusters
                    if o["axis_x_right"] > ax_c["axis_x_right"] + 25.0
                    and min(ax_c["y_max"], o["y_max"]) > max(ax_c["y_min"], o["y_min"]) - 15.0
                ),
                default=geom["page_width"] + 10.0,
            )
            c_bars = _deduplicate_bars(geom["bars"], ax_c, x_max_bound=x_max_b)
            c_lbls = _extract_group_labels_for_bars(c_bars, texts)
            matched_lbls = len({_normalize_label(lb) for lb in c_lbls if _lbl_matches_known(_normalize_label(lb))})
            min_bx = min((b["bbox"][0] for b in c_bars), default=None)
            eff_rank = ax_c["axis_rank"] + (15.0 if min_bx is not None and ax_c["axis_x_right"] <= min_bx + 4.0 else 0.0)
            cand_key = (matched_lbls, 1 if c_bars else 0, eff_rank)
            if best_tuple is None or cand_key > best_tuple:
                best_tuple = cand_key
                axis_info = ax_c
                bars = c_bars
                bar_labels = c_lbls
    else:
        bars = _deduplicate_bars(geom["bars"], None)
        bar_labels = _extract_group_labels_for_bars(bars, texts)

    contradictions: list[dict[str, Any]] = []
    cm1_checked = 0
    cm2_checked = 0
    cm3_checked = 0

    # --- CM2: Bar magnitude vs fitted y-axis regression ---
    matched_bar_means: list[dict[str, Any]] = []
    if axis_info is not None and bars:
        a, b_int = axis_info["a"], axis_info["b"]
        span_v = max(1e-6, abs(axis_info["max_val"] - axis_info["min_val"]))
        # Determine whether y=0 baseline lies on the axis
        has_zero = (axis_info["min_val"] - 0.05 * span_v) <= 0.0 <= (axis_info["max_val"] + 0.05 * span_v)
        all_unlabeled_pos = all(lb.startswith("Group_") for lb in bar_labels)
        grouped_by_row: dict[int, tuple[dict[str, Any], list[tuple[str, float]]]] = {}
        for idx, (bar, lbl) in enumerate(zip(bars, bar_labels)):
            val_top = a * bar["y0"] + b_int
            val_bot = a * bar["y1"] + b_int
            fig_val = val_top if has_zero else abs(val_top - val_bot)
            n_lbl = _normalize_label(lbl)

            # Match against table means by exact normalized label, >=3-char substring, or unlabeled positional order
            m_row = next(
                (
                    m for m in means_list
                    if m["norm_label"] == n_lbl
                    or (len(n_lbl) >= 3 and len(m["norm_label"]) >= 3 and (n_lbl in m["norm_label"] or m["norm_label"] in n_lbl))
                ),
                None,
            )
            if m_row is None and all_unlabeled_pos and len(bars) == len(means_list) and idx < len(means_list):
                m_row = means_list[idx]
            if m_row is not None:
                rk = int(m_row["row"])
                if rk not in grouped_by_row:
                    grouped_by_row[rk] = (m_row, [])
                grouped_by_row[rk][1].append((lbl, float(fig_val)))

        for rk in sorted(grouped_by_row):
            m_row, fvals = grouped_by_row[rk]
            cm2_checked += 1
            rep_m = float(m_row["mean"])
            dec = int(m_row["decimals"])
            tol = abs(a) * 1.2 + 0.5 * (10.0 ** (-dec)) + 0.03 * max(abs(rep_m), span_v * 0.08, 1.0)
            best_lbl, best_fv = min(fvals, key=lambda pair: abs(pair[1] - rep_m))
            diff = abs(best_fv - rep_m)
            matched_bar_means.append({"group": best_lbl, "figure_val": round(best_fv, 3), "table_val": rep_m, "diff": round(diff, 3)})
            if diff > tol:
                contradictions.append(
                    {
                        "rule": "CM2",
                        "kind": "bar_magnitude_mismatch",
                        "group": best_lbl,
                        "table_label": m_row["label"],
                        "figure_calibrated_value": round(best_fv, 3),
                        "table_reported_mean": rep_m,
                        "tolerance": round(tol, 3),
                    }
                )

    # --- CM1: Replicate dot count vs reported N ---
    if bars and geom["points"] and n_by_group:
        base_y = max(b["y1"] for b in bars)
        top_bound = min(b["y0"] for b in bars) - 0.35 * geom["page_height"]
        if axis_info is not None:
            top_bound = min(top_bound, axis_info["y_min"] - 10.0)
        for idx, (bar, lbl) in enumerate(zip(bars, bar_labels)):
            n_lbl = _normalize_label(lbl)
            rep_n: int | None = None
            for gk, gv in n_by_group.items():
                if gk == n_lbl or (len(n_lbl) >= 3 and len(gk) >= 3 and (n_lbl in gk or gk in n_lbl)):
                    rep_n = gv
                    break
            if rep_n is None and len(n_by_group) == 1:
                rep_n = next(iter(n_by_group.values()))
            if rep_n is None or rep_n < 3:
                continue
            half_w = max(14.0, 0.72 * bar["w"])
            pts_in_col = [
                p for p in geom["points"]
                if abs(p["cx"] - bar["cx"]) <= half_w and top_bound <= p["cy"] <= base_y + 4.0
            ]
            if len(pts_in_col) >= max(3, int(0.4 * rep_n)):
                cm1_checked += 1
                if len(pts_in_col) != rep_n:
                    contradictions.append(
                        {
                            "rule": "CM1",
                            "kind": "sample_size_dot_mismatch",
                            "group": lbl,
                            "plotted_dots": len(pts_in_col),
                            "reported_n": rep_n,
                        }
                    )

    # --- CM3: Significance stars / brackets vs table P-values ---
    if pvals_by_key and (bars or len(pvals_by_key) == 1):
        sig_texts = [t for t in texts if _STAR_SIG_RE.match(t["text"].strip())]
        for st in sig_texts:
            tok = st["text"].strip().lower().replace("\u2217", "*")
            # Find horizontal bracket line directly under the star/ns label
            near_lines = [
                ln for ln in geom["lines"]
                if ln[1] >= st["cy"] - 2.0
                and ln[1] <= st["cy"] + 26.0
                and (ln[0] - 10.0) <= st["cx"] <= (ln[2] + 10.0)
                and (ln[2] - ln[0]) >= 10.0
            ]
            target_keys: list[str] = []
            if near_lines and len(bars) >= 2:
                br = min(near_lines, key=lambda ln: abs(0.5 * (ln[0] + ln[2]) - st["cx"]) + max(0.0, ln[1] - st["cy"]))
                b_l = min(range(len(bars)), key=lambda i: abs(bars[i]["cx"] - br[0]))
                b_r = min(range(len(bars)), key=lambda i: abs(bars[i]["cx"] - br[2]))
                kl = _normalize_label(bar_labels[b_l])
                kr = _normalize_label(bar_labels[b_r])
                target_keys.extend([f"{kl} vs {kr}", f"{kr} vs {kl}", kr, kl])
            elif bars:
                b_near = min(range(len(bars)), key=lambda i: abs(bars[i]["cx"] - st["cx"]))
                if abs(bars[b_near]["cx"] - st["cx"]) <= max(28.0, bars[b_near]["w"]):
                    target_keys.append(_normalize_label(bar_labels[b_near]))

            rep_p: float | None = None
            matched_k: str | None = None
            # Pass 1: exact normalized key match (e.g. "control vs treated")
            for tk in target_keys:
                if tk and tk in pvals_by_key:
                    rep_p = pvals_by_key[tk]
                    matched_k = tk
                    break
            # Pass 2: ordered containment match when no exact match exists
            if rep_p is None:
                for tk in target_keys:
                    if not tk:
                        continue
                    for pk, pv in pvals_by_key.items():
                        if len(pk) >= 2 and (tk in pk or pk in tk):
                            rep_p = pv
                            matched_k = pk
                            break
                    if rep_p is not None:
                        break
            if rep_p is None and len(pvals_by_key) == 1 and len(sig_texts) == 1:
                matched_k, rep_p = next(iter(pvals_by_key.items()))

            if rep_p is not None:
                cm3_checked += 1
                is_ns = tok.startswith("ns") or tok.startswith("n.s")
                contradiction_reason: str | None = None
                if is_ns and rep_p < 0.045:
                    contradiction_reason = "figure_ns_vs_significant_table_p"
                elif not is_ns:
                    stars = len(tok)
                    if rep_p >= 0.055:
                        contradiction_reason = "figure_significant_star_vs_nonsig_table_p"
                    elif stars >= 3 and rep_p >= 0.005:
                        contradiction_reason = "figure_triple_star_tier_mismatch"
                    elif stars == 2 and rep_p >= 0.025:
                        contradiction_reason = "figure_double_star_tier_mismatch"
                if contradiction_reason is not None:
                    contradictions.append(
                        {
                            "rule": "CM3",
                            "kind": contradiction_reason,
                            "figure_annotation": st["text"].strip(),
                            "matched_key": matched_k,
                            "table_reported_p": rep_p,
                        }
                    )

    n_checks_executed = cm1_checked + cm2_checked + cm3_checked
    return {
        "cross_modal_clean": bool(len(contradictions) == 0),
        "n_checks_executed": n_checks_executed,
        "cm1_checked": cm1_checked,
        "cm2_checked": cm2_checked,
        "cm3_checked": cm3_checked,
        "n_contradictions": len(contradictions),
        "contradictions": contradictions,
        "axis_calibration_r2": axis_info["r2"] if axis_info is not None else None,
        "matched_bars": matched_bar_means,
    }


def _strip_latex_markup(s: str) -> str:
    """Convert common inline LaTeX commands inside table cells and captions into clean plain text."""
    t = re.sub(r"(?<!\\)%.*$", "", s, flags=re.M).strip()
    t = t.replace(r"\%", "%").replace(r"\_", "_").replace(r"\&", "&")
    t = t.replace(r"\pm", "±").replace(r"$\pm$", "±").replace(r"\times", "×").replace(r"$\times$", "×")
    t = t.replace(r"\le", "<=").replace(r"\ge", ">=").replace(r"\approx", "~")
    # Expand \multicolumn{k}{align}{content} preserving span hint
    t = re.sub(r"\\multicolumn\s*\{(\d+)\}\s*\{[^}]*\}\s*\{([^{}]*)\}", r"\2", t)
    for _ in range(4):
        t = re.sub(r"\\(?:textbf|textit|emph|mathrm|mathbf|mathit|text|textrm|mathsf|mathbf|tiny|small|scriptsize)\s*\{([^{}]*)\}", r"\1", t)
    t = t.replace("$", "")
    t = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", t)
    t = t.replace("{", "").replace("}", "")
    return " ".join(t.split()).strip()


def _extract_balanced_brace_arg(txt: str, start_idx: int) -> tuple[str, int]:
    """Extract balanced `{...}` content starting cleanly at or right after `start_idx`."""
    pos = txt.find("{", start_idx)
    if pos < 0:
        return "", start_idx
    depth = 0
    buf: list[str] = []
    for i in range(pos, len(txt)):
        ch = txt[i]
        if ch == "{":
            if depth > 0:
                buf.append(ch)
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(buf), i + 1
            buf.append(ch)
        elif depth > 0:
            buf.append(ch)
    return "".join(buf), len(txt)


def parse_latex_tabular_to_grid(tex_table_str: str) -> tuple[list[str], list[list[str]], str]:
    """Parse a LaTeX `table`/`tabular` block into `(headers, body_rows, caption_text)`."""
    caption_text = ""
    m_cap = re.search(r"\\caption\*?(?:\[[^\]]*\])?\s*\{", tex_table_str)
    if m_cap:
        raw_cap, _ = _extract_balanced_brace_arg(tex_table_str, m_cap.end() - 1)
        caption_text = _strip_latex_markup(raw_cap)

    m_tab = re.search(
        r"\\begin\{(?:tabular\*?|longtable|tabularx)\}(?:\[[^\]]*\])?(?:\{[^}]*\})*([\s\S]*?)\\end\{(?:tabular\*?|longtable|tabularx)\}",
        tex_table_str,
    )
    body_tex = m_tab.group(1) if m_tab else tex_table_str
    body_tex = re.sub(r"(?<!\\)%.*$", "", body_tex, flags=re.M)
    lines_raw = re.split(r"\\\\(?:\[[^\]]*\])?", body_tex)

    has_explicit_midrule = bool(re.search(r"\\(?:midrule|hline)\b", body_tex))
    header_rows: list[list[str]] = []
    data_rows: list[list[str]] = []
    seen_midrule = False

    for raw_ln in lines_raw:
        ln = raw_ln.strip()
        if not ln:
            continue
        has_midrule_start = bool(re.match(r"^(?:\\(?:midrule|hline|cmidrule(?:\([^)]*\))?\{[^}]*\}|cline\{[^}]*\})\s*)+", ln))
        has_toprule_only = bool(re.match(r"^(?:\\toprule\s*)+", ln))
        has_rule_break = bool(re.search(r"\\(?:midrule|hline)\b", ln))
        ln_clean = re.sub(r"\\(?:toprule|midrule|bottomrule|hline|cline\{[^}]*\}|cmidrule(?:\([^)]*\))?\{[^}]*\}|addlinespace(?:\[[^\]]*\])?)", " ", ln).strip()
        if not ln_clean or "&" not in ln_clean:
            if has_rule_break and header_rows:
                seen_midrule = True
            continue
        cells_raw = re.split(r"(?<!\\)&", ln_clean)
        cells = [_strip_latex_markup(c) for c in cells_raw]
        if all(not c for c in cells):
            continue
        if has_midrule_start and header_rows:
            seen_midrule = True
            data_rows.append(cells)
        elif not seen_midrule and (not header_rows or (has_explicit_midrule and not has_toprule_only and len(header_rows) < 2)):
            header_rows.append(cells)
        else:
            seen_midrule = True
            data_rows.append(cells)

    if not header_rows and data_rows:
        header_rows.append(data_rows.pop(0))
    headers = header_rows[-1] if header_rows else []
    n_cols = max([len(headers), *(len(r) for r in data_rows)] or [0])
    if n_cols == 0:
        return [], [], caption_text
    headers = headers + [""] * (n_cols - len(headers))
    norm_body = [r + [""] * (n_cols - len(r)) for r in data_rows]
    return headers, norm_body, caption_text


def parse_jats_xml_tables(xml_bytes: bytes) -> list[dict[str, Any]]:
    """Extract tables `(table_id, headers, body, caption, footnotes)` from a JATS/PMC XML document."""
    root = etree.fromstring(xml_bytes, parser=etree.XMLParser(recover=True, remove_comments=True))
    out: list[dict[str, Any]] = []
    for idx, tw in enumerate(root.iter()):
        if not isinstance(tw.tag, str) or etree.QName(tw).localname != "table-wrap":
            continue
        tid = tw.get("id") or f"T{idx + 1}"
        cap = ""
        foot = ""
        headers: list[str] = []
        body: list[list[str]] = []
        for sub in tw:
            if not isinstance(sub.tag, str):
                continue
            lname = etree.QName(sub).localname
            if lname == "caption":
                cap = " ".join("".join(sub.itertext()).split()).strip()
            elif lname == "table-wrap-foot":
                foot = " ".join("".join(sub.itertext()).split()).strip()
            elif lname == "table":
                for sec in sub:
                    if not isinstance(sec.tag, str):
                        continue
                    sname = etree.QName(sec).localname
                    if sname == "thead":
                        for tr in sec:
                            if isinstance(tr.tag, str) and etree.QName(tr).localname == "tr":
                                row = [" ".join("".join(c.itertext()).split()).strip() for c in tr if isinstance(c.tag, str) and etree.QName(c).localname in ("th", "td")]
                                if row:
                                    headers = row
                    elif sname == "tbody":
                        for tr in sec:
                            if isinstance(tr.tag, str) and etree.QName(tr).localname == "tr":
                                row = [" ".join("".join(c.itertext()).split()).strip() for c in tr if isinstance(c.tag, str) and etree.QName(c).localname in ("th", "td")]
                                if row:
                                    body.append(row)
        if not headers and body:
            headers = body.pop(0)
        if headers and body:
            ncols = max(len(headers), max(len(r) for r in body))
            headers = headers + [""] * (ncols - len(headers))
            body = [r + [""] * (ncols - len(r)) for r in body]
            out.append(
                {
                    "table_id": tid,
                    "headers": headers,
                    "body": body,
                    "caption": cap,
                    "footnotes": foot,
                }
            )
    return out


def _is_excluded_path(p: Path, exclude_dirs: tuple[Path, ...]) -> bool:
    s = str(p)
    if "__MACOSX" in s or "danqing_manuscript_audit" in s or "manuscript_fixes" in s:
        return True
    rp = p.resolve()
    return any(rp == ex or ex in rp.parents for ex in exclude_dirs)


def _extract_tex_figures_and_tables(
    root_dir: Path,
    exclude_dirs: tuple[Path, ...] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    r"""Scan all `.tex` files in `root_dir` for `\includegraphics` references, `\begin{table}` blocks, and prose."""
    fig_refs: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    prose_chunks: list[str] = []

    tex_files = [p for p in sorted(root_dir.rglob("*.tex")) if not _is_excluded_path(p, exclude_dirs)]
    fig_env_re = re.compile(r"\\begin\{figure\*?\}[\s\S]*?\\end\{figure\*?\}")
    inc_re = re.compile(r"\\includegraphics(?:\s*\[([^\]]*)\])?\s*\{([^}]+)\}")
    tbl_env_re = re.compile(r"\\begin\{(?:table|sidewaystable)\*?\}[\s\S]*?\\end\{(?:table|sidewaystable)\*?\}|(?<!\\)\\begin\{(?:tabular\*?|longtable)\}[\s\S]*?\\end\{(?:tabular\*?|longtable)\}")

    for tf in tex_files:
        txt = tf.read_text("utf-8", errors="ignore")
        prose_chunks.append(_strip_latex_markup(txt))
        for m_fe in fig_env_re.finditer(txt):
            block = m_fe.group(0)
            cap_txt = ""
            mc = re.search(r"\\caption\*?(?:\[[^\]]*\])?\s*\{", block)
            if mc:
                rc, _ = _extract_balanced_brace_arg(block, mc.end() - 1)
                cap_txt = _strip_latex_markup(rc)
            for mi in inc_re.finditer(block):
                fig_refs.append(
                    {
                        "tex_file": tf,
                        "spec": (mi.group(1) or "").strip(),
                        "target": mi.group(2).strip(),
                        "caption": cap_txt,
                    }
                )
        for tidx, m_te in enumerate(tbl_env_re.finditer(txt)):
            hdrs, rows, cap = parse_latex_tabular_to_grid(m_te.group(0))
            if hdrs and rows:
                tables.append(
                    {
                        "table_id": f"{tf.stem}_T{tidx + 1}",
                        "headers": hdrs,
                        "body": rows,
                        "caption": cap,
                        "footnotes": "",
                    }
                )
    return fig_refs, tables, "\n".join(prose_chunks)


def extract_manuscript_figure_table_pairs(
    bundle_path: Path | str,
    *,
    exclude_dirs: tuple[Path | str, ...] = (),
) -> list[dict[str, Any]]:
    """Extract real `(figure_bytes, filename, table_headers, table_body, caption_text)` pairs from a TeX/XML/dir bundle."""
    bp = Path(bundle_path)
    ex_tuple = tuple(Path(x).expanduser().resolve() for x in exclude_dirs)
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    work_dir = bp
    if bp.is_file():
        tmp_ctx = tempfile.TemporaryDirectory()
        work_dir = Path(tmp_ctx.name)
        if bp.suffix.lower() == ".zip":
            with zipfile.ZipFile(bp, "r") as zf:
                zf.extractall(work_dir)
        elif bp.name.lower().endswith((".tar.gz", ".tgz")):
            with tarfile.open(bp, "r:gz") as tf:
                try:
                    tf.extractall(work_dir, filter="data")
                except TypeError:
                    tf.extractall(work_dir)

    try:
        vec_files = sorted(
            p for p in work_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in (".pdf", ".svg") and not _is_excluded_path(p, ex_tuple)
        )
        # Prefer standalone assets inside figures/ or referenced by LaTeX over whole main compiled PDF
        fig_refs, tables, prose_all = _extract_tex_figures_and_tables(work_dir, ex_tuple)

        for xml_p in sorted(work_dir.rglob("*.xml")):
            if _is_excluded_path(xml_p, ex_tuple):
                continue
            tables.extend(parse_jats_xml_tables(xml_p.read_bytes()))

        for csv_p in sorted(list(work_dir.rglob("*.csv")) + list(work_dir.rglob("*.tsv"))):
            if _is_excluded_path(csv_p, ex_tuple):
                continue
            delim = "\t" if csv_p.suffix.lower() == ".tsv" else ","
            with csv_p.open("r", encoding="utf-8", errors="ignore") as fh:
                r_all = list(csv.reader(fh, delimiter=delim))
            if len(r_all) >= 2 and len(r_all[0]) >= 2:
                tables.append({"table_id": csv_p.stem, "headers": r_all[0], "body": r_all[1:], "caption": "", "footnotes": ""})

        # Match TeX `\includegraphics` references onto concrete `.pdf`/`.svg` files on disk
        matched_figs: list[dict[str, Any]] = []
        seen_paths: set[Path] = set()
        for ref in fig_refs:
            tgt = ref["target"]
            cand: Path | None = None
            for ext in ("", ".pdf", ".svg"):
                direct = (ref["tex_file"].parent / f"{tgt}{ext}").resolve()
                if direct.is_file() and direct.suffix.lower() in (".pdf", ".svg"):
                    cand = direct
                    break
            if cand is None:
                tgt_stem = Path(tgt).stem.lower()
                for vf in vec_files:
                    if vf.stem.lower() == tgt_stem:
                        cand = vf.resolve()
                        break
            if cand is not None and cand not in seen_paths:
                seen_paths.add(cand)
                matched_figs.append({"path": cand, "caption": ref["caption"], "tex_spec": ref["spec"]})

        if not matched_figs:
            # Exclude obvious compiled manuscript PDF if sibling figures exist
            non_main = [p for p in vec_files if p.stem.lower() not in ("main", "paper", "manuscript", "supplementary_information")]
            use_vecs = non_main if non_main else vec_files
            for vf in use_vecs:
                matched_figs.append({"path": vf.resolve(), "caption": "", "tex_spec": ""})

        if not matched_figs or not tables:
            return []

        pairs: list[dict[str, Any]] = []
        tbl_tok_sets = [
            set(re.findall(r"[a-z0-9]{3,}", f"{t['caption']} {' '.join(t['headers'])} {' '.join(str(r[0]) for r in t['body'] if r)}".lower()))
            for t in tables
        ]

        for f_rec in matched_figs:
            f_path = f_rec["path"]
            f_toks = set(re.findall(r"[a-z0-9]{3,}", f"{f_path.stem} {f_rec['caption']}".lower()))
            best_t = max(
                range(len(tables)),
                key=lambda ti: len(f_toks & tbl_tok_sets[ti]),
            )
            tbl = tables[best_t]
            pairs.append(
                {
                    "figure_path": str(f_path),
                    "figure_name": f_path.name,
                    "figure_bytes": f_path.read_bytes(),
                    "table_id": tbl["table_id"],
                    "headers": tbl["headers"],
                    "body": tbl["body"],
                    "caption_text": " ".join(x for x in (f_rec["caption"], tbl["caption"], tbl["footnotes"]) if x).strip() or prose_all[:2000],
                    "tex_width_spec": f_rec["tex_spec"],
                }
            )
        return pairs
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# ---------------------------------------------------------------------------
# P3-2: CM4 Multi-Chart Source Data (.xlsx/.csv/.tsv/.zip) <-> PDF Round-Trip
# ---------------------------------------------------------------------------

_NON_DATA_COL_NAMES = {
    "id",
    "sample",
    "sample id",
    "replicate",
    "rep",
    "subject",
    "mouse",
    "patient",
    "index",
    "row",
    "no",
    "no.",
    "n",
    "amino acid",
    "residue",
    "position",
    "coord",
    "coordinate",
    "coordinates",
    "genomic",
    "locus",
    "bin",
    "rank",
    "site",
    "pos",
}
_NON_DATA_TOKEN_WORDS = {
    "amino",
    "residue",
    "position",
    "coord",
    "coordinate",
    "coordinates",
    "genomic",
    "locus",
    "bin",
    "index",
    "rank",
    "id",
    "replicate",
    "sample",
}


def _is_non_data_index_column(col_name: str, vals: list[float] | None = None) -> bool:
    """Reject site/coordinate/index columns and strictly monotonic +1 integer sequences."""
    cn_norm = _normalize_label(col_name)
    if cn_norm in _NON_DATA_COL_NAMES:
        return True
    toks = set(cn_norm.split())
    if toks & _NON_DATA_TOKEN_WORDS:
        return True
    if any(kw in cn_norm for kw in ("amino acid", "residue", "position", "coord", "genomic", "locus")):
        return True
    if vals is not None and len(vals) >= 5:
        arr = np.asarray(vals, dtype=np.float64)
        if np.all(np.abs(arr - np.rint(arr)) < 1e-9):
            diffs = np.diff(np.rint(arr).astype(np.int64))
            if diffs.size >= 4 and bool(np.all(diffs == 1)):
                return True
    return False
_X_AXIS_COL_NAMES = {
    "x",
    "time",
    "day",
    "days",
    "hour",
    "hours",
    "hr",
    "hrs",
    "min",
    "minute",
    "minutes",
    "week",
    "weeks",
    "month",
    "months",
    "year",
    "years",
    "dose",
    "conc",
    "concentration",
}


def _cell_to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    s = str(val).strip()
    if not s or s.lower() in ("na", "nan", "null", "none", "-", "nd", "n/a"):
        return None
    return _parse_float_safe(s)


def _extract_groups_from_sheet_rows(
    raw_rows: list[list[Any]],
    sheet_name: str,
    source_name: str,
) -> list[dict[str, Any]]:
    """Scan messy Nature/eLife Source Data sheet rows to locate headers and extract numeric groups."""
    if not raw_rows:
        return []

    # Split sheet into contiguous non-empty row blocks (handles stacked sub-tables & blank separators)
    blocks: list[list[list[Any]]] = []
    cur_blk: list[list[Any]] = []
    for row in raw_rows:
        has_content = any(c is not None and str(c).strip() != "" for c in row)
        if has_content:
            cur_blk.append(list(row))
        elif cur_blk:
            blocks.append(cur_blk)
            cur_blk = []
    if cur_blk:
        blocks.append(cur_blk)

    groups: list[dict[str, Any]] = []
    for blk in blocks:
        if len(blk) < 2:
            continue
        max_cols = max(len(r) for r in blk)
        if max_cols == 0:
            continue
        norm_blk = [r + [None] * (max_cols - len(r)) for r in blk]

        # Locate the header row: earliest row in top 15 with non-numeric header labels above >=2 numeric rows
        header_idx: int | None = None
        for r_i in range(min(len(norm_blk) - 1, 15)):
            row = norm_blk[r_i]
            non_empty = [c for c in row if c is not None and str(c).strip() != ""]
            if len(non_empty) < 1:
                continue
            # Check if this row has text labels (not purely numeric)
            text_cols = [
                c_i for c_i, c in enumerate(row)
                if c is not None and str(c).strip() != "" and _cell_to_float(c) is None
            ]
            if not text_cols:
                continue
            # Look at remaining rows below r_i: count columns with >= 2 numeric entries
            data_below = norm_blk[r_i + 1 :]
            num_cols_below = 0
            for c_i in range(max_cols):
                n_nums = sum(1 for dr in data_below if _cell_to_float(dr[c_i]) is not None)
                if n_nums >= 2:
                    num_cols_below += 1
            if num_cols_below >= 1:
                # Prefer a row with >=2 filled cells over a single-cell merged title banner
                if len(non_empty) == 1 and r_i + 2 < len(norm_blk):
                    nxt_non_empty = [c for c in norm_blk[r_i + 1] if c is not None and str(c).strip() != ""]
                    if len(nxt_non_empty) >= 2:
                        continue
                header_idx = r_i
                break

        if header_idx is None:
            continue

        hdr_row = norm_blk[header_idx]
        # Combine optional super-header row directly above header_idx (forward-filling merged group labels)
        super_labels: list[str] = [""] * max_cols
        if header_idx > 0:
            above = norm_blk[header_idx - 1]
            above_non_empty = [c for c in above if c is not None and str(c).strip() != ""]
            if len(above_non_empty) >= 2 and all(_cell_to_float(c) is None for c in above_non_empty):
                last_lbl = ""
                for c_i in range(max_cols):
                    v_ab = str(above[c_i]).strip() if above[c_i] is not None else ""
                    if v_ab:
                        last_lbl = v_ab
                    super_labels[c_i] = last_lbl

        col_names: list[str] = []
        for c_i in range(max_cols):
            h_txt = str(hdr_row[c_i]).strip() if hdr_row[c_i] is not None else ""
            sup = super_labels[c_i]
            if sup and h_txt and sup.lower() != h_txt.lower():
                col_names.append(f"{sup} {h_txt}".strip())
            else:
                col_names.append(h_txt or sup or f"Col_{c_i + 1}")

        data_rows = norm_blk[header_idx + 1 :]

        # Detect optional X-axis column (e.g. Time/Day/Concentration)
        x_col_idx: int | None = None
        x_col_vals: list[float] | None = None
        for c_i, cname in enumerate(col_names):
            cn_norm = _normalize_label(cname)
            if cn_norm in _X_AXIS_COL_NAMES:
                c_nums = [_cell_to_float(r[c_i]) for r in data_rows]
                if sum(1 for v in c_nums if v is not None) >= 2:
                    x_col_idx = c_i
                    x_col_vals = [v for v in c_nums if v is not None]
                    break

        # Detect tidy/long format: categorical grouping column with repeated labels + numeric column(s)
        tidy_cat_col: int | None = None
        for c_i, cname in enumerate(col_names):
            if _is_non_data_index_column(cname) or c_i == x_col_idx:
                continue
            str_vals = [str(r[c_i]).strip() for r in data_rows if r[c_i] is not None and str(r[c_i]).strip() != ""]
            if len(str_vals) >= 4 and all(_cell_to_float(sv) is None for sv in str_vals):
                uniq = set(str_vals)
                if 2 <= len(uniq) <= min(20, len(str_vals) // 2):
                    tidy_cat_col = c_i
                    break

        def _make_group_rec(grp_name: str, vals: list[float], x_vals: list[float] | None = None) -> dict[str, Any]:
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "sheet": sheet_name,
                "norm_sheet": _normalize_label(sheet_name),
                "source_file": source_name,
                "group": grp_name,
                "norm_group": _normalize_label(grp_name),
                "n": int(arr.size),
                "min": float(np.min(arr)),
                "q1": float(np.percentile(arr, 25)),
                "median": float(np.median(arr)),
                "q3": float(np.percentile(arr, 75)),
                "max": float(np.max(arr)),
                "mean": float(np.mean(arr)),
                "sd": float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0,
                "values": [float(v) for v in arr],
                "x_values": x_vals,
            }

        if tidy_cat_col is not None:
            for c_i, cname in enumerate(col_names):
                if c_i == tidy_cat_col or c_i == x_col_idx or _is_non_data_index_column(cname):
                    continue
                by_cat: dict[str, list[float]] = {}
                by_cat_x: dict[str, list[float]] = {}
                for dr in data_rows:
                    cat = str(dr[tidy_cat_col]).strip() if dr[tidy_cat_col] is not None else ""
                    fv = _cell_to_float(dr[c_i])
                    if cat and fv is not None:
                        by_cat.setdefault(cat, []).append(fv)
                        if x_col_idx is not None:
                            xv = _cell_to_float(dr[x_col_idx])
                            if xv is not None:
                                by_cat_x.setdefault(cat, []).append(xv)
                for cat, vals in by_cat.items():
                    if len(vals) >= 2 and not _is_non_data_index_column(cname, vals):
                        xv_list = by_cat_x.get(cat) if x_col_idx is not None and len(by_cat_x.get(cat, [])) == len(vals) else None
                        groups.append(_make_group_rec(cat, vals, xv_list))
            continue

        # Wide format: each numeric column is a series/group
        for c_i, cname in enumerate(col_names):
            if c_i == x_col_idx:
                continue
            if _is_non_data_index_column(cname):
                continue
            vals: list[float] = []
            paired_x: list[float] = []
            for dr in data_rows:
                fv = _cell_to_float(dr[c_i])
                if fv is not None:
                    vals.append(fv)
                    if x_col_idx is not None:
                        xv = _cell_to_float(dr[x_col_idx])
                        if xv is not None:
                            paired_x.append(xv)
            if len(vals) >= 2 and not _is_non_data_index_column(cname, vals):
                xv_use = paired_x if (x_col_idx is not None and len(paired_x) == len(vals)) else (x_col_vals if x_col_vals and len(x_col_vals) == len(vals) else None)
                groups.append(_make_group_rec(cname, vals, xv_use))

    return groups


def _parse_source_data_tables(raw_bytes: bytes, filename: str) -> tuple[int, list[dict[str, Any]]]:
    """Ingest `.xlsx`, `.csv`, `.tsv`, or `.zip` Nature/eLife Source Data workbooks."""
    fname_low = (filename or "").lower()
    sheets_parsed = 0
    all_groups: list[dict[str, Any]] = []

    if fname_low.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                if info.is_dir():
                    continue
                bn = Path(info.filename).name
                if "__MACOSX" in info.filename or bn.startswith("._"):
                    continue
                low_m = bn.lower()
                if low_m.endswith((".xlsx", ".xlsm", ".csv", ".tsv")):
                    s_n, grps = _parse_source_data_tables(zf.read(info.filename), bn)
                    sheets_parsed += s_n
                    all_groups.extend(grps)
        return sheets_parsed, all_groups

    if fname_low.endswith((".xlsx", ".xlsm")):
        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=True)
        try:
            for sname in wb.sheetnames:
                ws = wb[sname]
                rows = [list(r) for r in ws.iter_rows(values_only=True)]
                sheets_parsed += 1
                all_groups.extend(_extract_groups_from_sheet_rows(rows, str(sname), filename))
        finally:
            wb.close()
        return sheets_parsed, all_groups

    if fname_low.endswith((".csv", ".tsv")):
        delim = "\t" if fname_low.endswith(".tsv") else ","
        text = raw_bytes.decode("utf-8", errors="ignore")
        rows_c = list(csv.reader(io.StringIO(text), delimiter=delim))
        sheets_parsed = 1
        stem = Path(filename).stem
        all_groups.extend(_extract_groups_from_sheet_rows(rows_c, stem, filename))
        return sheets_parsed, all_groups

    raise ValueError(f"Unsupported Source Data format: {filename!r}")


def _calibrate_all_xaxis_clusters(texts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Identify all linear horizontal X-axis tick clusters across single- or multi-panel figures."""
    num_items: list[dict[str, Any]] = []
    for t in texts:
        tok = t["text"].strip()
        if not _NUM_TICK_RE.match(tok):
            continue
        v = _parse_float_safe(tok)
        if v is None:
            continue
        num_items.append({**t, "val": v})
    if len(num_items) < 3:
        return []

    num_items.sort(key=lambda it: it["cy"])
    raw_clusters: list[dict[str, Any]] = []
    for anchor in num_items:
        yc = anchor["cy"]
        cand = sorted(
            [it for it in num_items if abs(it["cy"] - yc) <= 8.0],
            key=lambda c: c["cx"],
        )
        dedup_ticks: list[dict[str, Any]] = []
        for it in cand:
            if dedup_ticks and abs(it["cx"] - dedup_ticks[-1]["cx"]) <= 4.0:
                if abs(it["cy"] - yc) < abs(dedup_ticks[-1]["cy"] - yc):
                    dedup_ticks[-1] = it
                continue
            dedup_ticks.append(it)
        if len(dedup_ticks) < 3:
            continue

        # Split at horizontal subplot boundaries where tick values drop sharply (v_next < v_prev)
        segments: list[list[dict[str, Any]]] = [[dedup_ticks[0]]]
        for nxt in dedup_ticks[1:]:
            if nxt["val"] < segments[-1][-1]["val"] - 1e-9:
                segments.append([nxt])
            else:
                segments[-1].append(nxt)

        for seg in segments:
            if len(seg) < 3:
                continue
            xs = np.array([c["cx"] for c in seg], dtype=np.float64)
            vs = np.array([c["val"] for c in seg], dtype=np.float64)
            if np.ptp(xs) < 25.0 or np.ptp(vs) <= 1e-9:
                continue
            if not np.all(np.diff(vs) >= -1e-9):
                continue
            a, b = np.polyfit(xs, vs, 1)
            pred = a * xs + b
            ss_tot = float(np.sum((vs - np.mean(vs)) ** 2))
            r2 = 1.0 - float(np.sum((vs - pred) ** 2)) / max(1e-12, ss_tot)
            if r2 < 0.995:
                continue
            raw_clusters.append(
                {
                    "a": float(a),
                    "b": float(b),
                    "r2": round(r2, 6),
                    "axis_y_top": min(c["bbox"][1] for c in seg),
                    "min_val": float(np.min(vs)),
                    "max_val": float(np.max(vs)),
                    "x_min": float(np.min(xs)),
                    "x_max": float(np.max(xs)),
                    "n_ticks": len(seg),
                    "axis_rank": len(seg) * 10.0 + r2,
                }
            )

    deduped: list[dict[str, Any]] = []
    for cl in sorted(raw_clusters, key=lambda c: (-c["axis_rank"], c["axis_y_top"])):
        overlaps = any(
            abs(cl["axis_y_top"] - ex["axis_y_top"]) <= 14.0
            and min(cl["x_max"], ex["x_max"]) > max(cl["x_min"], ex["x_min"]) - 5.0
            for ex in deduped
        )
        if not overlaps:
            deduped.append(cl)
    return deduped


def _extract_panel_calibrated_primitives(
    geom: dict[str, Any],
    ax_y: dict[str, Any],
    x_max_b: float,
    ax_x: dict[str, Any] | None,
) -> dict[str, Any]:
    """Extract calibrated boxplots, bars, scatter groups, and line/KM polylines for one panel axis."""
    a_y, b_y = ax_y["a"], ax_y["b"]
    x_lo = ax_y["axis_x_right"] - 4.0
    x_hi = x_max_b
    y_lo = ax_y["y_min"] - 18.0
    y_hi = ax_y["y_max"] + 18.0

    texts = geom["texts"]
    h_segs = geom.get("h_segments") or []
    v_segs = geom.get("v_segments") or []
    rect_boxes = [
        r for r in (geom.get("rect_boxes") or [])
        if r["bbox"][0] >= x_lo and r["bbox"][2] <= x_hi and r["y1"] >= y_lo and r["y0"] <= y_hi
    ]

    # Deduplicate overlapping fill+stroke rects at the same location
    dedup_rects: list[dict[str, Any]] = []
    for r in sorted(rect_boxes, key=lambda it: (not it.get("is_fill", False), -it["w"], -it["h"])):
        if any(
            abs(r["cx"] - ex["cx"]) <= 2.5 and abs(r["y0"] - ex["y0"]) <= 2.5 and abs(r["y1"] - ex["y1"]) <= 2.5
            for ex in dedup_rects
        ):
            continue
        dedup_rects.append(r)

    # 1. Detect boxplot glyphs (box rect + interior median line and/or vertical whiskers)
    boxplots: list[dict[str, Any]] = []
    used_box_keys: set[tuple[float, float, float]] = set()
    for r in dedup_rects:
        bx0, by0, bx1, by1 = r["bbox"]
        bw = r["w"]
        med_cands = [
            hs for hs in h_segs
            if hs[0] <= bx0 + 0.35 * bw
            and hs[2] >= bx1 - 0.35 * bw
            and (hs[2] - hs[0]) >= 0.55 * bw
            and (hs[2] - hs[0]) <= bw + 8.0
            and (by0 + 0.5) <= hs[1] <= (by1 - 0.5)
        ]
        # Allow median line near top/bottom edge only if vertical whiskers are also attached
        edge_med_cands = [
            hs for hs in h_segs
            if hs[0] <= bx0 + 0.35 * bw
            and hs[2] >= bx1 - 0.35 * bw
            and (hs[2] - hs[0]) >= 0.55 * bw
            and (hs[2] - hs[0]) <= bw + 8.0
            and (by0 - 0.5) <= hs[1] <= (by1 + 0.5)
        ]
        up_whiskers = [
            vs for vs in v_segs
            if abs(vs[0] - r["cx"]) <= max(3.5, 0.28 * bw)
            and vs[2] >= by0 - 2.5
            and vs[1] < by0 - 0.8
        ]
        lo_whiskers = [
            vs for vs in v_segs
            if abs(vs[0] - r["cx"]) <= max(3.5, 0.28 * bw)
            and vs[1] <= by1 + 2.5
            and vs[2] > by1 + 0.8
        ]
        has_whiskers = bool(up_whiskers or lo_whiskers)
        if not med_cands and not (has_whiskers and edge_med_cands) and not (up_whiskers and lo_whiskers):
            continue

        used_box_keys.add((round(r["cx"], 1), round(by0, 1), round(by1, 1)))
        y_med = med_cands[0][1] if med_cands else (edge_med_cands[0][1] if edge_med_cands else 0.5 * (by0 + by1))
        y_w_top = min((w[1] for w in up_whiskers), default=by0)
        y_w_bot = max((w[2] for w in lo_whiskers), default=by1)

        q_a = a_y * by0 + b_y
        q_b = a_y * by1 + b_y
        q1_v, q3_v = min(q_a, q_b), max(q_a, q_b)
        med_v = a_y * y_med + b_y
        w_a = a_y * y_w_top + b_y
        w_b = a_y * y_w_bot + b_y
        w_min_v, w_max_v = min(w_a, w_b, q1_v), max(w_a, w_b, q3_v)

        boxplots.append(
            {
                "cx": r["cx"],
                "y0": by0,
                "y1": by1,
                "w": bw,
                "q1": float(q1_v),
                "median": float(med_v),
                "q3": float(q3_v),
                "whisker_min": float(w_min_v),
                "whisker_max": float(w_max_v),
            }
        )
    boxplots.sort(key=lambda bp: bp["cx"])

    # Assign X-axis labels to boxplots (anchor at X-axis bottom `ax_y["y_max"]`, not box Q1 `bp["y1"]`)
    if boxplots:
        bp_axis_y = max(ax_y["y_max"], max(bp["y1"] for bp in boxplots))
        bp_labels = _extract_group_labels_for_bars(
            [{"cx": bp["cx"], "y0": bp["y0"], "y1": bp_axis_y, "w": bp["w"]} for bp in boxplots],
            [t for t in texts if t["cx"] >= x_lo - 10.0 and t["cx"] <= x_hi + 10.0 and t["cy"] >= bp_axis_y - 6.0],
        )
        for bp, lbl in zip(boxplots, bp_labels):
            bp["label"] = lbl
            bp["norm_label"] = _normalize_label(lbl)

    # 2. Extract bars (excluding rects already classified as boxplots)
    cand_bars = [
        b for b in _deduplicate_bars(geom["bars"], ax_y, x_max_bound=x_hi)
        if (round(b["cx"], 1), round(b["y0"], 1), round(b["y1"], 1)) not in used_box_keys
    ]
    span_v = max(1e-6, abs(ax_y["max_val"] - ax_y["min_val"]))
    has_zero = (ax_y["min_val"] - 0.05 * span_v) <= 0.0 <= (ax_y["max_val"] + 0.05 * span_v)
    bar_lbls = _extract_group_labels_for_bars(cand_bars, texts)
    calibrated_bars: list[dict[str, Any]] = []
    for b, lbl in zip(cand_bars, bar_lbls):
        v_top = a_y * b["y0"] + b_y
        v_bot = a_y * b["y1"] + b_y
        fv = v_top if has_zero else abs(v_top - v_bot)
        calibrated_bars.append(
            {
                "cx": b["cx"],
                "w": b["w"],
                "value": float(fv),
                "label": lbl,
                "norm_label": _normalize_label(lbl),
            }
        )

    # 3. Extract scatter points in panel
    panel_pts = [
        p for p in geom["points"]
        if x_lo <= p["cx"] <= x_hi and y_lo <= p["cy"] <= y_hi
    ]
    calibrated_scatters: list[dict[str, Any]] = []
    if panel_pts:
        y_vals = [float(a_y * p["cy"] + b_y) for p in panel_pts]
        x_vals = [float(ax_x["a"] * p["cx"] + ax_x["b"]) for p in panel_pts] if ax_x is not None else None
        calibrated_scatters.append(
            {
                "n": len(panel_pts),
                "y_min": float(min(y_vals)),
                "y_max": float(max(y_vals)),
                "y_mean": float(np.mean(y_vals)),
                "y_median": float(np.median(y_vals)),
                "x_min": float(min(x_vals)) if x_vals else None,
                "x_max": float(max(x_vals)) if x_vals else None,
                "x_mean": float(np.mean(x_vals)) if x_vals else None,
                "points": panel_pts,
            }
        )

    # 4. Extract line / step (Kaplan-Meier) polylines in panel
    calibrated_polylines: list[dict[str, Any]] = []
    for pl in geom.get("polylines") or []:
        in_pts = [(px, py) for px, py in pl if x_lo <= px <= x_hi and y_lo <= py <= y_hi]
        if len(in_pts) < 3:
            continue
        xs_pl = [p[0] for p in in_pts]
        if (max(xs_pl) - min(xs_pl)) < 12.0:
            continue
        yv = [float(a_y * p[1] + b_y) for p in in_pts]
        xv = [float(ax_x["a"] * p[0] + ax_x["b"]) for p in in_pts] if ax_x is not None else None
        is_step = all(abs(in_pts[k + 1][0] - in_pts[k][0]) <= 0.8 or abs(in_pts[k + 1][1] - in_pts[k][1]) <= 0.8 for k in range(len(in_pts) - 1))
        calibrated_polylines.append(
            {
                "n_vertices": len(in_pts),
                "is_step_curve": is_step,
                "y_min": float(min(yv)),
                "y_max": float(max(yv)),
                "y_start": float(yv[0]),
                "y_end": float(yv[-1]),
                "y_mean": float(np.mean(yv)),
                "y_values": yv,
                "x_values": xv,
            }
        )

    # Nearby panel texts (for matching sheet/panel names)
    panel_texts = [
        t["text"] for t in texts
        if (x_lo - 35.0) <= t["cx"] <= (x_hi + 20.0) and (y_lo - 25.0) <= t["cy"] <= (y_hi + 30.0)
        and not _NUM_TICK_RE.match(t["text"].strip())
    ]

    return {
        "page_index": int(geom.get("page_index", 0)),
        "ax_y": ax_y,
        "ax_x": ax_x,
        "boxplots": boxplots,
        "bars": calibrated_bars,
        "scatters": calibrated_scatters,
        "polylines": calibrated_polylines,
        "panel_text_blob": _normalize_label(" ".join(panel_texts)),
    }


def audit_source_data_figure_roundtrip(
    figure_input: str | Path | bytes,
    source_data_input: str | Path | bytes,
    *,
    filename: str = "",
    source_filename: str = "",
    page_index: int = -1,
) -> dict[str, Any]:
    """CM4: Multi-sheet Source Data (.xlsx/.csv/.tsv/.zip) <-> multi-page PDF/SVG round-trip verification."""
    if isinstance(figure_input, (bytes, bytearray)):
        fig_bytes = bytes(figure_input)
        fig_name = filename or "figure.pdf"
    else:
        fp = Path(figure_input).expanduser().resolve()
        if not fp.is_file():
            raise FileNotFoundError(f"Figure not found: {fp}")
        fig_bytes = fp.read_bytes()
        fig_name = filename or fp.name

    if isinstance(source_data_input, (bytes, bytearray)):
        sd_bytes = bytes(source_data_input)
        sd_name = source_filename or "source_data.xlsx"
    else:
        sp = Path(source_data_input).expanduser().resolve()
        if not sp.is_file():
            raise FileNotFoundError(f"Source Data file not found: {sp}")
        sd_bytes = sp.read_bytes()
        sd_name = source_filename or sp.name

    sheets_parsed, source_groups = _parse_source_data_tables(sd_bytes, sd_name)

    # Extract geometry across single or all pages
    pages_geom: list[dict[str, Any]] = []
    if fig_name.lower().endswith(".svg") or fig_bytes.lstrip().startswith((b"<svg", b"<?xml")):
        pages_geom.append(_extract_svg_primitives(fig_bytes, fig_name))
    else:
        with pikepdf.open(io.BytesIO(fig_bytes)) as pdf:
            n_pages = len(pdf.pages)
        p_indices = list(range(n_pages)) if page_index < 0 else ([page_index] if 0 <= page_index < n_pages else [])
        for p_idx in p_indices:
            pages_geom.append(_extract_pdf_primitives(fig_bytes, page_index=p_idx))

    pages_scanned = len(pages_geom)
    multi_page_strict = bool(pages_scanned > 1 and page_index < 0)

    # In multi-page PDF mode, restrict evaluation to pages matching Figure X / figure supplement Y in `sd_name`
    pages_eval = pages_geom
    if multi_page_strict and sd_name:
        m_fig_id = re.search(
            r"fig(?:ure)?[\s._-]*(\d+)(?:[\s._-]*fig(?:ure)?[\s._-]*supp(?:lement)?[\s._-]*(\d+)|[\s._-]*s(\d+))?",
            sd_name,
            re.I,
        )
        if m_fig_id:
            fig_num = m_fig_id.group(1)
            supp_num = m_fig_id.group(2) or m_fig_id.group(3)
            matched_pages: list[dict[str, Any]] = []
            for pg in pages_geom:
                pg_txt = " ".join(str(t.get("text") or "") for t in pg["texts"])
                if supp_num:
                    if re.search(
                        rf"\bfig(?:ure)?\.?\s*{re.escape(fig_num)}\b[^\n]{{0,60}}\bsupp(?:lement)?\s*{re.escape(supp_num)}\b",
                        pg_txt,
                        re.I,
                    ):
                        matched_pages.append(pg)
                else:
                    if re.search(rf"\bfig(?:ure)?\.?\s*{re.escape(fig_num)}\b", pg_txt, re.I) and not re.search(
                        rf"\bfig(?:ure)?\.?\s*{re.escape(fig_num)}\b[^\n]{{0,40}}\bsupp(?:lement)?\b",
                        pg_txt,
                        re.I,
                    ):
                        matched_pages.append(pg)
            if matched_pages:
                pages_eval = matched_pages

    panels: list[dict[str, Any]] = []
    for pg in pages_eval:
        y_clusters = _calibrate_all_yaxis_clusters(pg["texts"])
        x_clusters = _calibrate_all_xaxis_clusters(pg["texts"])
        for ax_y in y_clusters:
            x_max_b = min(
                (
                    o["axis_x_right"] - 10.0
                    for o in y_clusters
                    if o["axis_x_right"] > ax_y["axis_x_right"] + 25.0
                    and min(ax_y["y_max"], o["y_max"]) > max(ax_y["y_min"], o["y_min"]) - 15.0
                ),
                default=pg["page_width"] + 10.0,
            )
            # Match nearest X-axis cluster under/overlapping this panel
            ax_x = None
            cand_xs = [
                xc for xc in x_clusters
                if xc["x_max"] >= ax_y["axis_x_right"] and xc["x_min"] <= x_max_b and xc["axis_y_top"] >= ax_y["y_max"] - 20.0
            ]
            if cand_xs:
                ax_x = min(cand_xs, key=lambda xc: abs(xc["axis_y_top"] - ax_y["y_max"]))
            panels.append(_extract_panel_calibrated_primitives(pg, ax_y, x_max_b, ax_x))

    not_evaluable_reasons: list[str] = []
    if not source_groups:
        not_evaluable_reasons.append("no_numeric_source_data_groups_extracted")
    if not panels:
        not_evaluable_reasons.append("no_calibrated_vector_axes_detected_or_raster_only_pdf")

    total_boxplots = sum(len(p["boxplots"]) for p in panels)
    total_bars = sum(len(p["bars"]) for p in panels)
    total_scatters = sum(len(p["scatters"]) for p in panels)
    total_polylines = sum(len(p["polylines"]) for p in panels)

    if not_evaluable_reasons:
        return {
            "status": "NOT_EVALUABLE",
            "cross_modal_clean": True,
            "sheets_parsed": sheets_parsed,
            "numeric_groups_extracted": len(source_groups),
            "pages_scanned": pages_scanned,
            "axis_calibration_count": len(panels),
            "matched_checks": 0,
            "n_contradictions": 0,
            "contradictions": [],
            "not_evaluable_reasons": not_evaluable_reasons,
            "matched_details": [],
            "primitives_summary": {
                "boxplots": total_boxplots,
                "bars": total_bars,
                "scatters": total_scatters,
                "polylines": total_polylines,
            },
        }

    # Group Source Data series by sheet for panel-level matching
    groups_by_sheet: dict[str, list[dict[str, Any]]] = {}
    for g in source_groups:
        groups_by_sheet.setdefault(g["sheet"], []).append(g)

    def _lbl_match(a: str, b: str) -> bool:
        if not a or not b or a.startswith("group ") or b.startswith("group "):
            return False
        return a == b or (len(a) >= 3 and len(b) >= 3 and (a in b or b in a))

    matched_checks = 0
    contradictions: list[dict[str, Any]] = []
    matched_details: list[dict[str, Any]] = []

    for panel in panels:
        ax_y = panel["ax_y"]
        span_v = max(1e-6, abs(ax_y["max_val"] - ax_y["min_val"]))
        tol = abs(ax_y["a"]) * 2.5 + 0.035 * span_v + 1e-6

        # Rank sheets matching this panel's labels / text
        best_sheet_name: str | None = None
        best_score = 0
        p_lbls = {bp["norm_label"] for bp in panel["boxplots"]} | {br["norm_label"] for br in panel["bars"]}
        p_blob = panel["panel_text_blob"]
        if not multi_page_strict and len(groups_by_sheet) == 1:
            best_sheet_name = next(iter(groups_by_sheet))
            best_score = 1
        else:
            for sname, sgrps in groups_by_sheet.items():
                sc = 0
                nsn = _normalize_label(sname)
                if nsn and len(nsn) >= 3 and nsn in p_blob:
                    sc += 5
                for g in sgrps:
                    if any(_lbl_match(g["norm_group"], pl) for pl in p_lbls):
                        sc += 3
                    elif g["norm_group"] and len(g["norm_group"]) >= 3 and g["norm_group"] in p_blob:
                        sc += 1
                if sc > best_score:
                    best_score = sc
                    best_sheet_name = sname
            if best_score <= 0:
                best_sheet_name = None

        cand_groups = groups_by_sheet.get(best_sheet_name, []) if best_sheet_name else ([] if multi_page_strict else source_groups)

        # A. Boxplot round-trip reconciliation
        if panel["boxplots"] and cand_groups:
            all_unlabeled = all(bp["label"].startswith("Group_") for bp in panel["boxplots"])
            for idx_b, bp in enumerate(panel["boxplots"]):
                grp = next((g for g in cand_groups if _lbl_match(g["norm_group"], bp["norm_label"])), None)
                if grp is None and (not multi_page_strict) and all_unlabeled and len(panel["boxplots"]) == len(cand_groups):
                    grp = cand_groups[idx_b]
                if grp is None:
                    continue
                matched_checks += 1
                d_med = abs(bp["median"] - grp["median"])
                d_q1 = abs(bp["q1"] - grp["q1"])
                d_q3 = abs(bp["q3"] - grp["q3"])
                max_d = max(d_med, d_q1, d_q3)
                matched_details.append(
                    {
                        "kind": "boxplot",
                        "page": panel["page_index"],
                        "sheet": grp["sheet"],
                        "group": grp["group"],
                        "fig_q1_med_q3": [round(bp["q1"], 3), round(bp["median"], 3), round(bp["q3"], 3)],
                        "sd_q1_med_q3": [round(grp["q1"], 3), round(grp["median"], 3), round(grp["q3"], 3)],
                        "max_diff": round(max_d, 3),
                        "tolerance": round(tol, 3),
                    }
                )
                if max_d > tol:
                    contradictions.append(
                        {
                            "rule": "CM4",
                            "kind": "boxplot_summary_mismatch",
                            "page": panel["page_index"],
                            "sheet": grp["sheet"],
                            "group": grp["group"],
                            "figure_q1_median_q3": [round(bp["q1"], 3), round(bp["median"], 3), round(bp["q3"], 3)],
                            "source_data_q1_median_q3": [round(grp["q1"], 3), round(grp["median"], 3), round(grp["q3"], 3)],
                            "max_diff": round(max_d, 3),
                            "tolerance": round(tol, 3),
                        }
                    )

        # B. Bar round-trip reconciliation
        if panel["bars"] and cand_groups:
            all_unlabeled = all(br["label"].startswith("Group_") for br in panel["bars"])
            for idx_b, br in enumerate(panel["bars"]):
                grp = next((g for g in cand_groups if _lbl_match(g["norm_group"], br["norm_label"])), None)
                if grp is None and (not multi_page_strict) and all_unlabeled and len(panel["bars"]) == len(cand_groups):
                    grp = cand_groups[idx_b]
                if grp is None:
                    continue
                matched_checks += 1
                diff_mean = abs(br["value"] - grp["mean"])
                matched_details.append(
                    {
                        "kind": "bar",
                        "page": panel["page_index"],
                        "sheet": grp["sheet"],
                        "group": grp["group"],
                        "figure_val": round(br["value"], 3),
                        "source_data_mean": round(grp["mean"], 3),
                        "diff": round(diff_mean, 3),
                        "tolerance": round(tol, 3),
                    }
                )
                if diff_mean > tol:
                    contradictions.append(
                        {
                            "rule": "CM4",
                            "kind": "bar_source_data_mismatch",
                            "page": panel["page_index"],
                            "sheet": grp["sheet"],
                            "group": grp["group"],
                            "figure_val": round(br["value"], 3),
                            "source_data_mean": round(grp["mean"], 3),
                            "tolerance": round(tol, 3),
                        }
                    )

        # C. Line / step (Kaplan-Meier) polyline reconciliation
        if panel["polylines"] and cand_groups:
            line_cands = [g for g in cand_groups]
            named = [
                g for g in line_cands
                if (g["norm_group"] and len(g["norm_group"]) >= 3 and g["norm_group"] in panel["panel_text_blob"])
                or (g["norm_sheet"] and len(g["norm_sheet"]) >= 3 and g["norm_sheet"] in panel["panel_text_blob"])
            ]
            for idx_pl, pl in enumerate(panel["polylines"]):
                grp: dict[str, Any] | None = None
                if len(named) == len(panel["polylines"]):
                    grp = named[idx_pl]
                elif len(named) == 1 and len(panel["polylines"]) == 1:
                    grp = named[0]
                elif not multi_page_strict:
                    if len(panel["polylines"]) == len(line_cands):
                        grp = line_cands[idx_pl]
                    elif len(line_cands) == 1 and len(panel["polylines"]) == 1:
                        grp = line_cands[0]
                if grp is None:
                    continue
                matched_checks += 1
                d_min = abs(pl["y_min"] - grp["min"])
                d_max = abs(pl["y_max"] - grp["max"])
                d_end = abs(pl["y_end"] - grp["values"][-1])
                max_d = max(d_min, d_max, d_end)
                matched_details.append(
                    {
                        "kind": "km_step" if pl["is_step_curve"] else "polyline",
                        "page": panel["page_index"],
                        "sheet": grp["sheet"],
                        "group": grp["group"],
                        "fig_range": [round(pl["y_min"], 3), round(pl["y_max"], 3)],
                        "sd_range": [round(grp["min"], 3), round(grp["max"], 3)],
                        "max_diff": round(max_d, 3),
                        "tolerance": round(tol, 3),
                    }
                )
                if max_d > tol:
                    contradictions.append(
                        {
                            "rule": "CM4",
                            "kind": "line_curve_source_data_mismatch",
                            "page": panel["page_index"],
                            "sheet": grp["sheet"],
                            "group": grp["group"],
                            "figure_y_range": [round(pl["y_min"], 3), round(pl["y_max"], 3)],
                            "source_data_y_range": [round(grp["min"], 3), round(grp["max"], 3)],
                            "figure_y_end": round(pl["y_end"], 3),
                            "source_data_y_end": round(grp["values"][-1], 3),
                            "tolerance": round(tol, 3),
                        }
                    )

        # D. Scatter plot reconciliation (only when panel is a scatter-dominant chart without bars/boxplots/lines)
        if panel["scatters"] and cand_groups and not panel["boxplots"] and not panel["bars"] and not panel["polylines"]:
            sc_obj = panel["scatters"][0]
            sc_cands = [g for g in cand_groups if g["x_values"] is not None] or cand_groups
            sc_named = [
                g for g in sc_cands
                if (g["norm_group"] and len(g["norm_group"]) >= 3 and g["norm_group"] in panel["panel_text_blob"])
                or (g["norm_sheet"] and len(g["norm_sheet"]) >= 3 and g["norm_sheet"] in panel["panel_text_blob"])
            ]
            if len(sc_cands) == 1 and (not multi_page_strict or len(sc_named) == 1):
                grp = sc_cands[0]
                matched_checks += 1
                d_min = abs(sc_obj["y_min"] - grp["min"])
                d_max = abs(sc_obj["y_max"] - grp["max"])
                d_mean = abs(sc_obj["y_mean"] - grp["mean"])
                max_d = max(d_min, d_max, d_mean)
                matched_details.append(
                    {
                        "kind": "scatter",
                        "page": panel["page_index"],
                        "sheet": grp["sheet"],
                        "group": grp["group"],
                        "fig_n": sc_obj["n"],
                        "sd_n": grp["n"],
                        "fig_y_mean": round(sc_obj["y_mean"], 3),
                        "sd_y_mean": round(grp["mean"], 3),
                        "max_diff": round(max_d, 3),
                    }
                )
                if max_d > tol or abs(sc_obj["n"] - grp["n"]) > max(1, int(0.15 * grp["n"])):
                    contradictions.append(
                        {
                            "rule": "CM4",
                            "kind": "scatter_source_data_mismatch",
                            "page": panel["page_index"],
                            "sheet": grp["sheet"],
                            "group": grp["group"],
                            "figure_n": sc_obj["n"],
                            "source_data_n": grp["n"],
                            "figure_y_mean": round(sc_obj["y_mean"], 3),
                            "source_data_y_mean": round(grp["mean"], 3),
                            "tolerance": round(tol, 3),
                        }
                    )

    if matched_checks == 0:
        not_evaluable_reasons.append("no_source_data_groups_matched_calibrated_panels")
        status = "NOT_EVALUABLE"
    elif contradictions:
        status = "CONTRADICTIONS_DETECTED"
    else:
        status = "CLEAN"

    return {
        "status": status,
        "cross_modal_clean": bool(len(contradictions) == 0),
        "sheets_parsed": sheets_parsed,
        "numeric_groups_extracted": len(source_groups),
        "pages_scanned": len(pages_geom),
        "axis_calibration_count": len(panels),
        "matched_checks": matched_checks,
        "n_contradictions": len(contradictions),
        "contradictions": contradictions,
        "not_evaluable_reasons": not_evaluable_reasons,
        "matched_details": matched_details,
        "primitives_summary": {
            "boxplots": total_boxplots,
            "bars": total_bars,
            "scatters": total_scatters,
            "polylines": total_polylines,
        },
    }


def audit_cross_panel_canvas_manifests(
    canvas_manifests: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Cross-panel & cross-figure audit over Danqing .canvas.json manifests (v3.2.1)."""
    from .evidence_shield import audit_cutpoint_consistency

    all_cp: list[dict[str, Any]] = []
    inferred_regimes: list[tuple[str, str, str]] = []
    for idx, m in enumerate(canvas_manifests):
        if not isinstance(m, dict):
            continue
        src = str(m.get("output_file") or f"figure_{idx + 1}")
        for rec in m.get("cutpoint_records") or []:
            if isinstance(rec, dict):
                all_cp.append({**rec, "file": rec.get("file") or src})
        blob = " ".join(str(s) for s in (m.get("canvas_strings") or []))
        if re.search(r"(?i)(?:Med\s*[×x]\s*Med|Median\s*[×x]\s*Median|Med_TwoHit)", blob):
            inferred_regimes.append((src, "median_x_median", "MedxMed"))
        if re.search(r"(?i)(?:COUP18|DISC8|Tail\s*<\s*-?0\.95|Coupling\s*<\s*-?0\.95)", blob):
            inferred_regimes.append((src, "tail_threshold_095", "Tail<-0.95/DISC8"))
    hits = list(audit_cutpoint_consistency(all_cp, source_name="cross_panel_canvas_bundle"))
    if not hits and inferred_regimes:
        regimes_seen = {r[1] for r in inferred_regimes}
        if len(regimes_seen) >= 2:
            files_a = sorted({r[0] for r in inferred_regimes if r[1] == "median_x_median"})
            files_b = sorted({r[0] for r in inferred_regimes if r[1] == "tail_threshold_095"})
            if files_a and files_b and set(files_a) != set(files_b):
                hits.append(
                    {
                        "rule_code": "UNDISCLOSED_CROSS_PANEL_CUTPOINT_SWITCH",
                        "severity": "CRITICAL",
                        "file": files_b[0],
                        "detail": (
                            f"Cross-panel cutpoint switch detected across canvas manifests without reconciliation: "
                            f"{files_a[0]} uses MedxMed stratification while {files_b[0]} switches to Tail<-0.95/DISC8."
                        ),
                    }
                )
    return {
        "status": "CLEAN" if not hits else "CONTRADICTIONS_DETECTED",
        "passed": len(hits) == 0,
        "cutpoint_records_checked": len(all_cp),
        "manifests_checked": len(canvas_manifests),
        "findings": hits,
    }


# ---------------------------------------------------------------------------
# v3.3.0: Vector PDF/SVG Cell Text Overflow & CJK/Fallback Font Scanners
# (100% Apache-2.0 stack: pikepdf + pypdfium2 under PDFIUM_LOCK + stdlib ET)
# ---------------------------------------------------------------------------

_CJK_FALLBACK_FONT_RE = re.compile(
    r"(?i)(?:SIL-Hei|Heiti|PingFang|Songti|STHeiti|STSong|STFangsong|STKaiti|"
    r"SimSun|SimHei|MicrosoftYaHei|NotoSansCJK|NotoSerifCJK|SourceHan|"
    r"DroidSansFallback|Hiragino|YuGothic|Meiryo|AppleGothic|Malgun|"
    r"WenQuanYi|ARPL|KaiTi|FangSong|GB18030|CNS1|Japan1|Korea1)"
)


def audit_pdf_fallback_fonts(pdf_path: str | Path) -> list[dict[str, Any]]:
    """Recursively audit PDF page and Form XObject fonts for CJK/fallback fonts on English canvases."""
    p = Path(pdf_path)
    findings: list[dict[str, Any]] = []
    if not p.is_file() or p.suffix.lower() != ".pdf":
        return findings
    try:
        import pikepdf
    except Exception:
        return findings

    bad_fonts: set[str] = set()

    def _walk_resources(res: Any, visited: set[int]) -> None:
        if not res or not hasattr(res, "get"):
            return
        try:
            obj_id = id(res)
            if obj_id in visited:
                return
            visited.add(obj_id)
        except (TypeError, ValueError):
            pass
        fdict = res.get("/Font")
        if fdict and hasattr(fdict, "items"):
            for _, fobj in fdict.items():
                try:
                    bf = str(fobj.get("/BaseFont", ""))
                    if bf and _CJK_FALLBACK_FONT_RE.search(bf):
                        bad_fonts.add(bf.lstrip("/"))
                    desc = fobj.get("/DescendantFonts")
                    if desc:
                        for df in desc:
                            dbf = str(df.get("/BaseFont", ""))
                            if dbf and _CJK_FALLBACK_FONT_RE.search(dbf):
                                bad_fonts.add(dbf.lstrip("/"))
                except (AttributeError, KeyError, TypeError, ValueError, pikepdf.PdfError):
                    continue
        xdict = res.get("/XObject")
        if xdict and hasattr(xdict, "items"):
            for _, xobj in xdict.items():
                try:
                    if str(xobj.get("/Subtype", "")) == "/Form":
                        _walk_resources(xobj.get("/Resources"), visited)
                except (AttributeError, KeyError, TypeError, ValueError, pikepdf.PdfError):
                    continue

    try:
        with pikepdf.open(p) as pdf:
            visited: set[int] = set()
            for page in pdf.pages:
                _walk_resources(page.get("/Resources"), visited)
    except Exception:
        return findings

    for bf in sorted(bad_fonts):
        findings.append(
            {
                "rule_code": "CJK_OR_FALLBACK_FONT_ON_ENGLISH_CANVAS",
                "severity": "CRITICAL",
                "line": 1,
                "file": p.name,
                "font": bf,
                "detail": (
                    f"Vector PDF '{p.name}' embeds CJK/system fallback font '{bf}' on an English canvas "
                    "(replace glyph/symbol so Arial/Helvetica/DejaVu Sans renders cleanly)."
                ),
            }
        )
    return findings


def _cluster_1d_positions(vals: Sequence[float], tol: float = 2.0) -> list[float]:
    if not vals:
        return []
    s = sorted(vals)
    groups: list[list[float]] = [[s[0]]]
    for v in s[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [sum(g) / float(len(g)) for g in groups]


def audit_vector_cell_text_overflow(
    path: str | Path,
    *,
    tol_pt: float = 0.5,
) -> list[dict[str, Any]]:
    """Detect heatmap/matrix cell text labels overflowing enclosing cell boundaries (> tol_pt)."""
    p = Path(path)
    findings: list[dict[str, Any]] = []
    if not p.is_file():
        return findings

    suf = p.suffix.lower()
    if suf == ".pdf":
        try:
            import pypdfium2
            from .pdf_engine import PDFIUM_LOCK
        except Exception:
            return findings

        seen_hits: set[tuple[str, int]] = set()
        with PDFIUM_LOCK:
            try:
                doc = pypdfium2.PdfDocument(str(p))
            except Exception:
                return findings
            try:
                for page_idx in range(len(doc)):
                    page = doc[page_idx]
                    tp = page.get_textpage()
                    n_chars = int(tp.count_chars())
                    if n_chars <= 0:
                        continue
                    # Group contiguous non-whitespace characters by exact PDFium char index (0..count_chars-1)
                    tokens: list[dict[str, Any]] = []
                    cur_chars: list[str] = []
                    cur_boxes: list[tuple[float, float, float, float]] = []

                    def _flush_tok() -> None:
                        if not cur_chars:
                            return
                        x0 = min(b[0] for b in cur_boxes)
                        y0 = min(b[1] for b in cur_boxes)
                        x1 = max(b[2] for b in cur_boxes)
                        y1 = max(b[3] for b in cur_boxes)
                        tokens.append({"text": "".join(cur_chars), "bbox": (x0, y0, x1, y1)})
                        cur_chars.clear()
                        cur_boxes.clear()

                    for ci in range(n_chars):
                        ch = tp.get_text_range(ci, 1)
                        if not ch or ch.isspace():
                            _flush_tok()
                            continue
                        try:
                            cb = tp.get_charbox(ci)
                        except Exception:
                            cb = None
                        if cb is None or (cb[2] <= cb[0] and cb[3] <= cb[1]):
                            continue
                        b_t = (float(cb[0]), float(cb[1]), float(cb[2]), float(cb[3]))
                        if ch in "•·●○*†‡":
                            _flush_tok()
                            tokens.append({"text": ch, "bbox": b_t})
                            continue
                        if cur_boxes and (abs(b_t[1] - cur_boxes[-1][1]) > 3.5 or (b_t[0] - cur_boxes[-1][2]) > 1.8):
                            _flush_tok()
                        cur_chars.append(ch)
                        cur_boxes.append(b_t)
                    _flush_tok()

                    # 1. Check imshow/raster heatmap panels (FPDF_PAGEOBJ_IMAGE == 3)
                    img_boxes: list[tuple[float, float, float, float]] = []
                    rect_cells: list[tuple[float, float, float, float]] = []
                    for obj in page.get_objects(max_depth=8):
                        try:
                            b = tuple(float(v) for v in obj.get_bounds())
                        except (AttributeError, TypeError, ValueError, RuntimeError):
                            continue
                        w, h = b[2] - b[0], b[3] - b[1]
                        if obj.type == 3 and w >= 18.0 and h >= 18.0:
                            img_boxes.append(b)
                        elif obj.type == 2 and 4.0 <= w <= 80.0 and 4.0 <= h <= 80.0:
                            rect_cells.append(b)

                    for ib in img_boxes:
                        ix0, iy0, ix1, iy1 = ib
                        iw, ih = ix1 - ix0, iy1 - iy0
                        in_toks = [
                            t for t in tokens
                            if ix0 - 1.5 <= 0.5 * (t["bbox"][0] + t["bbox"][2]) <= ix1 + 1.5
                            and iy0 - 1.5 <= 0.5 * (t["bbox"][1] + t["bbox"][3]) <= iy1 + 1.5
                        ]
                        if len(in_toks) < 4:
                            continue
                        x_centers = _cluster_1d_positions([0.5 * (t["bbox"][0] + t["bbox"][2]) for t in in_toks], tol=2.2)
                        if len(x_centers) < 2:
                            continue
                        steps = [x_centers[k + 1] - x_centers[k] for k in range(len(x_centers) - 1) if (x_centers[k + 1] - x_centers[k]) > 3.0]
                        if not steps:
                            continue
                        med_step = sorted(steps)[len(steps) // 2]
                        # Verify regular column lattice (steps consistent and matches image width / n_cols)
                        n_cols = max(2, int(round(iw / med_step)))
                        cell_w = iw / float(n_cols)
                        if abs(cell_w - med_step) > max(2.0, 0.20 * cell_w):
                            continue
                        for t in in_toks:
                            tx0, ty0, tx1, ty1 = t["bbox"]
                            tw = tx1 - tx0
                            tcx = 0.5 * (tx0 + tx1)
                            col_i = max(0, min(n_cols - 1, int((tcx - ix0) / cell_w)))
                            cx0 = ix0 + col_i * cell_w
                            cx1 = cx0 + cell_w
                            ov_w = max(tw - cell_w, cx0 - tx0, tx1 - cx1)
                            if ov_w > float(tol_pt):
                                key = (t["text"], page_idx)
                                if key not in seen_hits:
                                    seen_hits.add(key)
                                    findings.append(
                                        {
                                            "rule_code": "VECTOR_CELL_TEXT_OVERFLOW",
                                            "severity": "CRITICAL",
                                            "line": page_idx + 1,
                                            "file": p.name,
                                            "text": t["text"],
                                            "text_width_pt": round(tw, 2),
                                            "cell_width_pt": round(cell_w, 2),
                                            "overflow_pt": round(ov_w, 2),
                                            "detail": (
                                                f"Cell label '{t['text']}' (width {tw:.2f} pt) overflows heatmap cell "
                                                f"width {cell_w:.2f} pt by {ov_w:.2f} pt (> {tol_pt:.1f} pt) in '{p.name}'."
                                            ),
                                        }
                                    )

                    # 2. Check regular rectangular vector cell grids (pcolormesh / Rectangle patches)
                    if len(rect_cells) >= 4:
                        by_size: dict[tuple[int, int], list[tuple[float, float, float, float]]] = {}
                        for rb in rect_cells:
                            rk = (int(round((rb[2] - rb[0]) * 2.0)), int(round((rb[3] - rb[1]) * 2.0)))
                            by_size.setdefault(rk, []).append(rb)
                        for rk, cells in by_size.items():
                            if len(cells) < 4:
                                continue
                            # Deduplicate overlapping identical rects
                            uniq_cells: list[tuple[float, float, float, float]] = []
                            for c in cells:
                                if not any(abs(c[0] - u[0]) < 0.5 and abs(c[1] - u[1]) < 0.5 for u in uniq_cells):
                                    uniq_cells.append(c)
                            if len(uniq_cells) < 4:
                                continue
                            for t in tokens:
                                tx0, ty0, tx1, ty1 = t["bbox"]
                                tcx, tcy = 0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)
                                for cx0, cy0, cx1, cy1 in uniq_cells:
                                    if cx0 <= tcx <= cx1 and cy0 <= tcy <= cy1:
                                        cw, ch = cx1 - cx0, cy1 - cy0
                                        ov = max(cx0 - tx0, tx1 - cx1, cy0 - ty0, ty1 - cy1)
                                        if ov > float(tol_pt):
                                            key = (t["text"], page_idx)
                                            if key not in seen_hits:
                                                seen_hits.add(key)
                                                findings.append(
                                                    {
                                                        "rule_code": "VECTOR_CELL_TEXT_OVERFLOW",
                                                        "severity": "CRITICAL",
                                                        "line": page_idx + 1,
                                                        "file": p.name,
                                                        "text": t["text"],
                                                        "text_width_pt": round(tx1 - tx0, 2),
                                                        "cell_width_pt": round(cw, 2),
                                                        "overflow_pt": round(ov, 2),
                                                        "detail": (
                                                            f"Cell label '{t['text']}' ({tx1 - tx0:.2f}x{ty1 - ty0:.2f} pt) "
                                                            f"overflows cell ({cw:.2f}x{ch:.2f} pt) by {ov:.2f} pt (> {tol_pt:.1f} pt) in '{p.name}'."
                                                        ),
                                                    }
                                                )
                                        break
            finally:
                doc.close()
        return findings

    if suf == ".svg":
        import json
        import xml.etree.ElementTree as ET

        # Use companion .canvas.json (for exact axes/grid width) + SVG <text> items
        c_cand = p.with_suffix(".png.canvas.json")
        if not c_cand.is_file():
            c_cand = Path(f"{p}.canvas.json")
        if not c_cand.is_file():
            return findings
        try:
            cm = json.loads(c_cand.read_text(encoding="utf-8"))
            fig_w_pt = float(cm.get("fig_width_in") or 0.0) * 72.0
            fig_h_pt = float(cm.get("fig_height_in") or 0.0) * 72.0
            svg_raw = p.read_text(encoding="utf-8", errors="replace")
            root_el = ET.fromstring(svg_raw)
        except Exception:
            return findings
        if fig_w_pt <= 0 or fig_h_pt <= 0:
            return findings
        # Only inspect SVGs that actually render a heatmap (<image> or >=4 <rect> cell patches)
        has_heatmap_elem = ("<image" in svg_raw) or (svg_raw.count("<rect") >= 8)
        if not has_heatmap_elem:
            return findings
        # Check heatmap axes in canvas manifest (xlim=[-0.5, n-0.5] with n xticks and >=2 yticks, no line/bar/scatter series)
        for ag in cm.get("axes_geometries") or []:
            if ag.get("line_series") or ag.get("bar_series") or ag.get("scatter_series"):
                continue
            xlim = ag.get("xlim") or []
            ylim = ag.get("ylim") or []
            ticks_x = (ag.get("tick_labels") or {}).get("x") or []
            ticks_y = (ag.get("tick_labels") or {}).get("y") or []
            bbox = ag.get("bbox") or []
            if len(xlim) != 2 or len(ylim) != 2 or len(bbox) != 4 or len(ticks_x) < 2 or len(ticks_y) < 2:
                continue
            span_x = abs(float(xlim[1]) - float(xlim[0]))
            if abs(span_x - float(len(ticks_x))) > 0.6:
                continue
            cell_w_pt = (fig_w_pt * float(bbox[2])) / float(len(ticks_x))
            if cell_w_pt <= 2.0 or cell_w_pt > 60.0:
                continue
            ax_x0_pt = fig_w_pt * float(bbox[0])
            ax_x1_pt = fig_w_pt * (float(bbox[0]) + float(bbox[2]))
            # SVG y=0 is top; Matplotlib bbox y0 is bottom
            ax_y_top_pt = fig_h_pt * (1.0 - (float(bbox[1]) + float(bbox[3])))
            ax_y_bot_pt = fig_h_pt * (1.0 - float(bbox[1]))
            seen_svg: set[str] = set()
            for el in root_el.iter():
                if not el.tag.endswith("text"):
                    continue
                txt = "".join(el.itertext()).strip()
                if not txt or len(txt) <= 1 or len(txt) > 16 or txt in seen_svg:
                    continue
                style = el.attrib.get("style", "")
                if "text-anchor: middle" not in style and el.attrib.get("text-anchor") != "middle":
                    continue
                x_attr = el.attrib.get("x")
                y_attr = el.attrib.get("y")
                if x_attr is not None:
                    try:
                        xv = float(x_attr)
                        if xv < ax_x0_pt - 2.0 or xv > ax_x1_pt + 2.0:
                            continue
                    except ValueError:
                        pass
                if y_attr is not None:
                    try:
                        yv = float(y_attr)
                        if yv < ax_y_top_pt - 2.0 or yv > ax_y_bot_pt + 2.0:
                            continue
                    except ValueError:
                        pass
                # Skip tick labels and axis titles (usually outside cell set)
                if txt in ticks_x or txt in ((ag.get("tick_labels") or {}).get("y") or []):
                    continue
                m_fs = re.search(r"font-size:\s*([0-9.]+)", style)
                fs_pt = float(m_fs.group(1)) if m_fs else 8.0
                # Conservative proportional width estimate (~0.56 * fs * len for Arial/DejaVu)
                est_w_pt = fs_pt * 0.56 * len(txt)
                if est_w_pt > cell_w_pt + float(tol_pt):
                    seen_svg.add(txt)
                    findings.append(
                        {
                            "rule_code": "VECTOR_CELL_TEXT_OVERFLOW",
                            "severity": "CRITICAL",
                            "line": 1,
                            "file": p.name,
                            "text": txt,
                            "text_width_pt": round(est_w_pt, 2),
                            "cell_width_pt": round(cell_w_pt, 2),
                            "overflow_pt": round(est_w_pt - cell_w_pt, 2),
                            "detail": (
                                f"SVG cell label '{txt}' (est. width {est_w_pt:.2f} pt at {fs_pt:.1f} pt) "
                                f"overflows heatmap cell width {cell_w_pt:.2f} pt (> {tol_pt:.1f} pt) in '{p.name}'."
                            ),
                        }
                    )
    return findings


