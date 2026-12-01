"""Cross-Modal Figure-Table-Text Triangulation Forensics (`CM1`-`CM3`) for Danqing v3.0.

Verifies quantitative conservation across vector figure geometry (PDF / SVG), companion
summary tables (`Mean +/- SD`, `n`, `P`-value), and manuscript captions:
  - CM1 (`sample_size_dot_conservation`): Replicate dot markers per group vs reported group N.
  - CM2 (`bar_magnitude_axis_conservation`): Least-squares Y-axis tick calibration vs bar heights & table means.
  - CM3 (`significance_bracket_p_conservation`): Figure bracket stars/annotations (`*..****`, `ns`, `P`) vs table P-values.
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
import pikepdf
from lxml import etree

from .pdf_engine import _extract_text_items, parse_pdf_scene
from .svg_engine import _local_shape_bbox, _mat_mul2d, _parse_svg_transform, _xform_bbox, parse_svg_scene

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
                            if is_near_white:
                                continue
                            # Compact scatter marker / dot detection
                            if 1.1 <= w <= 14.0 and 1.1 <= h <= 14.0 and 0.55 <= (w / max(h, 1e-6)) <= 1.85 and len(sp) >= 4:
                                # Exclude tall narrow bars if height >> bar dot radius, keep circular / small square markers
                                is_axis_box_frame = (len(sp) == 4 and w >= 11.0 and h >= 11.0 and not any(len(sp) > 6 for _ in [0]))
                                if len(sp) >= 6 or (max(w, h) <= 10.5 and not is_axis_box_frame):
                                    points.append({"cx": 0.5 * (x0 + x1), "cy": 0.5 * (y0 + y1), "r": 0.25 * (w + h), "bbox": (x0, y0, x1, y1)})
                                    continue
                            # Rectangular bar candidate (filled rectangle inside page)
                            if is_fill and w >= 5.0 and h >= 2.0 and w <= 0.45 * page_w and h <= 0.85 * page_h:
                                uniq_x = len({round(x, 1) for x in xs})
                                uniq_y = len({round(y, 1) for y in ys})
                                if uniq_x <= 3 and uniq_y <= 3:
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
        return {"page_width": page_w, "page_height": page_h, "texts": texts, "bars": bars, "points": points, "lines": lines}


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
            bars.append({"bbox": (x0, y0, x1, y1), "cx": 0.5 * (x0 + x1), "y0": y0, "y1": y1, "w": w, "h": h})

    return {"page_width": sc.width, "page_height": sc.height, "texts": texts, "bars": bars, "points": points, "lines": lines}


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
        elif "p" in hl and ("val" in hl or hl in ("p", "p-value", "pval", "fdr", "padj", "adjusted p")):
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
