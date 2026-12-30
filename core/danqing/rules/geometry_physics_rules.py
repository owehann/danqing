"""Full-canvas vector geometry physics & matrix/ratio/contrast integrity rules (Danqing v5.5.0)."""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from ..color_science import srgb_to_oklab
from . import register_visual_rule

_DOUBLE_GLYPH_RE = re.compile(r"^\s*([●○■□◆◇▲△▼▽★☆▪▸•])\s+\S")
_RATIO_AXIS_RE = re.compile(
    r"(?i)(?<!log\s)(?<!log2\()(?<!log_2\()(?<!log10\()(?<!log\()(?<!ln\()"
    r"\b(?:a?s?HR|hazard\s+ratio|odds\s+ratio|relative\s+risk|rate\s+ratio|subdistribution\s+hr)\b"
)
_LOG_RATIO_EXEMPT_RE = re.compile(r"(?i)\b(?:log[_\s]?2|log[_\s]?10|log|ln)\s*\(?\s*(?:a?s?HR|hazard|odds|rr|or)\b")
_ND_TOKENS = frozenset({"nd", "n/d", "not done", "no data", "n/a", "na", "not eval", "not evaluable"})
_EMPTY_MATRIX_TOKENS = _ND_TOKENS | {"-", "—", "–", "·", "0/0"}
_RISK_TABLE_KW_RE = re.compile(r"(?i)\b(?:at\s*risk|risk\s*table|no\.\s*at\s*risk|number\s*at\s*risk|survival|km|kaplan)\b")

WCAG_MIN_CONTRAST = 4.5
SUBPANEL_ALIGN_TOL_PT = 1.5
PAIRED_ROW_DRIFT_TOL_PT = 1.5
KM_RISK_X_DRIFT_TOL_PT = 2.0
HEADER_GUTTER_MIN_PT = 5.0
FOOTER_RIGHT_MARGIN_MIN_PT = 4.0


def _hex_to_rgb01(hx: str) -> List[float]:
    s = str(hx or "").strip().lstrip("#")
    if len(s) != 6:
        return [1.0, 1.0, 1.0]
    try:
        return [int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0]
    except ValueError:
        return [1.0, 1.0, 1.0]


def _delta_e_oklab_hex(hex_a: str, hex_b: str) -> float:
    import numpy as np

    a_up = str(hex_a or "").strip().upper()
    b_up = str(hex_b or "").strip().upper()
    if a_up in ("", "NONE", "TRANSPARENT"):
        a_up = "#FFFFFF"
    if b_up in ("", "NONE", "TRANSPARENT"):
        b_up = "#FFFFFF"
    la = srgb_to_oklab(np.array(_hex_to_rgb01(a_up), dtype=np.float64))
    lb = srgb_to_oklab(np.array(_hex_to_rgb01(b_up), dtype=np.float64))
    return float(100.0 * np.linalg.norm(la - lb))


def _bbox_valid(bb: Any) -> bool:
    if not isinstance(bb, (list, tuple)) or len(bb) != 4:
        return False
    return float(bb[2]) > float(bb[0]) + 0.1 and float(bb[3]) > float(bb[1]) + 0.1


def _overlap_dims(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    ox = min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0]))
    oy = min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1]))
    return ox, oy


def _point_in_bbox(px: float, py: float, bb: Sequence[float], pad: float = 0.0) -> bool:
    return (float(bb[0]) - pad <= px <= float(bb[2]) + pad) and (float(bb[1]) - pad <= py <= float(bb[3]) + pad)


def _orient(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _on_seg(ax: float, ay: float, bx: float, by: float, px: float, py: float) -> bool:
    return min(ax, bx) - 1e-6 <= px <= max(ax, bx) + 1e-6 and min(ay, by) - 1e-6 <= py <= max(ay, by) + 1e-6


def _segments_intersect(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    q0: Tuple[float, float],
    q1: Tuple[float, float],
) -> bool:
    ax, ay = p0
    bx, by = p1
    cx, cy = q0
    dx, dy = q1
    o1 = _orient(ax, ay, bx, by, cx, cy)
    o2 = _orient(ax, ay, bx, by, dx, dy)
    o3 = _orient(cx, cy, dx, dy, ax, ay)
    o4 = _orient(cx, cy, dx, dy, bx, by)
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    if abs(o1) < 1e-6 and _on_seg(ax, ay, bx, by, cx, cy):
        return True
    if abs(o2) < 1e-6 and _on_seg(ax, ay, bx, by, dx, dy):
        return True
    if abs(o3) < 1e-6 and _on_seg(cx, cy, dx, dy, ax, ay):
        return True
    if abs(o4) < 1e-6 and _on_seg(cx, cy, dx, dy, bx, by):
        return True
    return False


def _segment_intersects_bbox(p0: Tuple[float, float], p1: Tuple[float, float], bb: Sequence[float], shrink: float = 0.0) -> bool:
    x0, y0, x1, y1 = float(bb[0]) + shrink, float(bb[1]) + shrink, float(bb[2]) - shrink, float(bb[3]) - shrink
    if x1 <= x0 or y1 <= y0:
        return False
    if _point_in_bbox(p0[0], p0[1], [x0, y0, x1, y1]) or _point_in_bbox(p1[0], p1[1], [x0, y0, x1, y1]):
        return True
    edges = [
        ((x0, y0), (x1, y0)),
        ((x1, y0), (x1, y1)),
        ((x1, y1), (x0, y1)),
        ((x0, y1), (x0, y0)),
    ]
    return any(_segments_intersect(p0, p1, e0, e1) for e0, e1 in edges)


def _x_data_to_pt(x_val: float, bbox_pt: Sequence[float], xlim: Sequence[float], xscale: str) -> float | None:
    x0_pt, x1_pt = float(bbox_pt[0]), float(bbox_pt[2])
    d0, d1 = float(xlim[0]), float(xlim[1])
    if abs(d1 - d0) < 1e-12:
        return None
    if str(xscale or "linear").lower() == "log":
        if d0 <= 0 or d1 <= 0 or x_val <= 0:
            return None
        frac = (math.log10(x_val) - math.log10(d0)) / (math.log10(d1) - math.log10(d0))
    else:
        frac = (x_val - d0) / (d1 - d0)
    return x0_pt + frac * (x1_pt - x0_pt)


@register_visual_rule(
    "CROSS_PANEL_TEXT_OR_SPINE_INTRUSION",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag text bounding boxes intruding >2.0 pt into a sibling data Axes, straddling ANY visible spine (incl. left/right/top/bottom & titles), or overflowing canvas margin.",
)
def check_cross_panel_text_or_spine_intrusion(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    axes = list(scene.get("axes") or [])
    fsize = scene.get("figure_size_in") or []
    scale = float(scene.get("scale_factor") or 1.0)
    fig_w_pt = float(fsize[0]) * 72.0 * scale if len(fsize) == 2 else 0.0
    fig_h_pt = float(fsize[1]) * 72.0 * scale if len(fsize) == 2 else 0.0
    seen_keys: set[Tuple[int, str, str]] = set()

    for i, ax in enumerate(axes):
        ax_idx = int(ax.get("axes_index") if ax.get("axes_index") is not None else i)
        ax_bb = ax.get("axes_bbox_pt") or []
        if not _bbox_valid(ax_bb):
            continue
        raw_vis_spines = ax.get("visible_spines")
        has_vis_spines = isinstance(raw_vis_spines, list)
        vis_spines = {str(s).lower() for s in raw_vis_spines} if has_vis_spines else set()
        for tn in ax.get("text_nodes") or []:
            txt = str(tn.get("text") or "").strip()
            if not txt:
                continue
            role = str(tn.get("role") or "")
            t_bb = tn.get("bbox_pt") or []
            if not _bbox_valid(t_bb):
                continue

            # 1. Canvas margin overflow (> 2.5 pt)
            if fig_w_pt > 10.0 and fig_h_pt > 10.0:
                if (
                    float(t_bb[0]) < -2.5
                    or float(t_bb[1]) < -2.5
                    or float(t_bb[2]) > fig_w_pt + 2.5
                    or float(t_bb[3]) > fig_h_pt + 2.5
                ):
                    key = (ax_idx, "canvas", txt[:32])
                    if key not in seen_keys:
                        seen_keys.add(key)
                        hits.append({
                            "rule_code": "CROSS_PANEL_TEXT_OR_SPINE_INTRUSION",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": ax_idx,
                            "kind": "canvas_overflow",
                            "text": txt[:60],
                            "bbox_pt": list(t_bb),
                            "detail": (
                                f"Axes[{ax_idx}] text {txt[:40]!r} bbox {t_bb} overflows canvas "
                                f"[0, 0, {fig_w_pt:.1f}, {fig_h_pt:.1f}] pt by >2.5 pt."
                            ),
                        })

            # 2. Intrusion into a disjoint sibling data Axes (> 2.0 pt) — includes title role!
            if role in {"axes_text", "title", "yticklabel", "xticklabel", "ylabel", "xlabel"}:
                for j, sib in enumerate(axes):
                    if i == j:
                        continue
                    sib_bb = sib.get("axes_bbox_pt") or []
                    if not _bbox_valid(sib_bb):
                        continue
                    if int(sib.get("data_primitive_count") or 0) <= 0:
                        continue
                    if str(sib.get("axes_role") or "").lower() in {"legend", "cover"}:
                        continue
                    ax_ox, ax_oy = _overlap_dims(ax_bb, sib_bb)
                    if ax_ox > 2.0 and ax_oy > 2.0:
                        continue
                    tx_ox, tx_oy = _overlap_dims(t_bb, sib_bb)
                    if tx_ox > 2.0 and tx_oy > 2.0:
                        sib_idx = int(sib.get("axes_index") if sib.get("axes_index") is not None else j)
                        key = (ax_idx, f"sib_{sib_idx}", txt[:32])
                        if key not in seen_keys:
                            seen_keys.add(key)
                            hits.append({
                                "rule_code": "CROSS_PANEL_TEXT_OR_SPINE_INTRUSION",
                                "severity": "HIGH",
                                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                                "line": 1,
                                "file": fname,
                                "axes_index": ax_idx,
                                "sibling_axes_index": sib_idx,
                                "kind": "sibling_intrusion",
                                "overlap_pt": round(min(tx_ox, tx_oy), 2),
                                "text": txt[:60],
                                "detail": (
                                    f"Axes[{ax_idx}] {role} {txt[:40]!r} intrudes "
                                    f"{tx_ox:.1f}x{tx_oy:.1f} pt into sibling data Axes[{sib_idx}]."
                                ),
                            })

            # 3. ALL axes_text annotations straddling visible left/right/top/bottom spines
            if role == "axes_text":
                vert_inside = float(t_bb[3]) > float(ax_bb[1]) + 1.0 and float(t_bb[1]) < float(ax_bb[3]) - 1.0
                horiz_inside = float(t_bb[2]) > float(ax_bb[0]) + 1.0 and float(t_bb[0]) < float(ax_bb[2]) - 1.0
                if vert_inside:
                    for side, s_x in (("left", float(ax_bb[0])), ("right", float(ax_bb[2]))):
                        if has_vis_spines and side not in vis_spines:
                            continue
                        crosses = (float(t_bb[0]) < s_x - 2.0) and (float(t_bb[2]) > s_x + 2.0)
                        if crosses:
                            spill = (s_x - float(t_bb[0])) if side == "left" else (float(t_bb[2]) - s_x)
                            key = (ax_idx, f"spine_{side}", txt[:32])
                            if key not in seen_keys:
                                seen_keys.add(key)
                                hits.append({
                                    "rule_code": "CROSS_PANEL_TEXT_OR_SPINE_INTRUSION",
                                    "severity": "HIGH",
                                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                                    "line": 1,
                                    "file": fname,
                                    "axes_index": ax_idx,
                                    "kind": f"spine_cross_{side}",
                                    "spill_pt": round(spill, 2),
                                    "text": txt[:60],
                                    "detail": (
                                        f"Axes[{ax_idx}] text {txt[:40]!r} crosses visible {side} spine "
                                        f"by {spill:.2f} pt (>2.0 pt)."
                                    ),
                                })
                if horiz_inside:
                    for side, s_y in (("bottom", float(ax_bb[1])), ("top", float(ax_bb[3]))):
                        if has_vis_spines and side not in vis_spines:
                            continue
                        crosses = (float(t_bb[1]) < s_y - 2.0) and (float(t_bb[3]) > s_y + 2.0)
                        if crosses:
                            spill = (s_y - float(t_bb[1])) if side == "bottom" else (float(t_bb[3]) - s_y)
                            key = (ax_idx, f"spine_{side}", txt[:32])
                            if key not in seen_keys:
                                seen_keys.add(key)
                                hits.append({
                                    "rule_code": "CROSS_PANEL_TEXT_OR_SPINE_INTRUSION",
                                    "severity": "HIGH",
                                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                                    "line": 1,
                                    "file": fname,
                                    "axes_index": ax_idx,
                                    "kind": f"spine_cross_{side}",
                                    "spill_pt": round(spill, 2),
                                    "text": txt[:60],
                                    "detail": (
                                        f"Axes[{ax_idx}] text {txt[:40]!r} crosses visible {side} spine "
                                        f"by {spill:.2f} pt (>2.0 pt)."
                                    ),
                                })
    return hits


@register_visual_rule(
    "DATA_MARKER_COLLISION_OR_OCCLUSION",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="O(N) spatial-grid check flagging overlapping labeled, categorical/paired/dumbbell/forest, or small-summary markers when dist < 0.70*(r1+r2), excluding dense unlabeled 2D continuous scatter clouds.",
)
def check_data_marker_collision(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    cat_archetypes = {"horizontal_forest_or_lollipop", "vertical_bar_or_waterfall", "butterfly_or_diverging"}
    for ax in scene.get("axes") or []:
        arch = str(ax.get("chart_archetype") or "")
        if arch == "umap_or_embedding":
            continue
        ax_idx = int(ax.get("axes_index") or 0)
        pts = [p for p in (ax.get("plotted_points") or []) if float(p.get("r_pt") or 0.0) > 0.2]
        if len(pts) < 2:
            continue
        n_pts = len(pts)
        is_cat_arch = arch in cat_archetypes
        is_small_summary = n_pts <= 15
        has_any_lbl = any(
            str(p.get("label") or "").strip() and not str(p.get("label") or "").strip().startswith("_")
            for p in pts
        )
        # Fast-skip large unlabeled continuous / strip clouds (>25 markers) outside categorical archetypes
        if n_pts > 25 and not has_any_lbl and not is_cat_arch:
            continue
        max_r = max(float(p.get("r_pt") or 0.5) for p in pts)
        cell_sz = max(2.0 * max_r, 1.0)
        grid: Dict[Tuple[int, int], List[int]] = {}
        emitted_ax = 0
        for i, p1 in enumerate(pts):
            x1, y1, r1 = float(p1["x_pt"]), float(p1["y_pt"]), float(p1.get("r_pt") or 0.0)
            gx, gy = int(math.floor(x1 / cell_sz)), int(math.floor(y1 / cell_sz))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in grid.get((gx + dx, gy + dy), ()):
                        p2 = pts[j]
                        l1_raw = str(p1.get("label") or "").strip()
                        l2_raw = str(p2.get("label") or "").strip()
                        l1 = "" if l1_raw.startswith("_") else l1_raw
                        l2 = "" if l2_raw.startswith("_") else l2_raw
                        if l1 and l2 and l1 == l2:
                            continue
                        pair_labeled = bool(l1 or l2)
                        x2, y2, r2 = float(p2["x_pt"]), float(p2["y_pt"]), float(p2.get("r_pt") or 0.0)
                        dx_pt = abs(x1 - x2)
                        dy_pt = abs(y1 - y2)
                        # Exclude dense unlabeled 2D continuous scatter clouds
                        if (
                            arch == "scatter_or_contour"
                            and n_pts >= 16
                            and not pair_labeled
                            and dx_pt > 0.2
                            and dy_pt > 0.2
                        ):
                            continue
                        # Keep labeled markers, categorical/paired/forest/strip archetypes,
                        # small summary sets (<=15), or shared x/y row/column pairs (<=25 pts).
                        shared_row_or_col = n_pts <= 25 and (dx_pt <= 1.0 or dy_pt <= 1.0)
                        if not (pair_labeled or is_cat_arch or is_small_summary or shared_row_or_col):
                            continue
                        dist = math.hypot(x1 - x2, y1 - y2)
                        # Connected line series sharing an identical baseline/origin vertex (e.g. t=0 curves)
                        if (
                            bool(p1.get("from_curve"))
                            and bool(p2.get("from_curve"))
                            and str(p1.get("style_key") or "") != str(p2.get("style_key") or "")
                            and dist < 0.05
                        ):
                            continue
                        thresh = 0.70 * (r1 + r2)
                        if dist < thresh:
                            hits.append({
                                "rule_code": "DATA_MARKER_COLLISION_OR_OCCLUSION",
                                "severity": "HIGH",
                                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                                "line": 1,
                                "file": fname,
                                "axes_index": ax_idx,
                                "labels": [l1 or f"pt_{j}", l2 or f"pt_{i}"],
                                "distance_pt": round(dist, 2),
                                "threshold_pt": round(thresh, 2),
                                "detail": (
                                    f"Axes[{ax_idx}] markers {l1 or f'pt_{j}'!r} and {l2 or f'pt_{i}'!r} overlap >30%: "
                                    f"center distance {dist:.2f} pt < 0.70*(r1+r2)={thresh:.2f} pt."
                                ),
                            })
                            emitted_ax += 1
                            if emitted_ax >= 8:
                                break
                    if emitted_ax >= 8:
                        break
                if emitted_ax >= 8:
                    break
            if emitted_ax >= 8:
                break
            grid.setdefault((gx, gy), []).append(i)
    return hits


@register_visual_rule(
    "SCHEMATIC_ARROW_PIERCES_BOX",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag FancyArrowPatch tips penetrating >3.0 pt deep into the interior of a non-transparent box patch.",
)
def check_schematic_arrow_pierces_box(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        arrows = list(ax.get("arrows") or [])
        boxes = list(ax.get("boxes") or [])
        if not arrows or not boxes:
            continue
        for ar in arrows:
            sp = ar.get("start_pt")
            ep = ar.get("end_pt")
            if not (isinstance(sp, (list, tuple)) and len(sp) == 2 and isinstance(ep, (list, tuple)) and len(ep) == 2):
                continue
            sx, sy = float(sp[0]), float(sp[1])
            ex, ey = float(ep[0]), float(ep[1])
            for bx in boxes:
                bb = bx.get("bbox_pt") or []
                if not _bbox_valid(bb):
                    continue
                if float(bx.get("alpha") or 0.0) <= 0.05 or str(bx.get("facecolor_hex") or "NONE") == "NONE":
                    continue
                x0, y0, x1, y1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
                if (x0 <= sx <= x1) and (y0 <= sy <= y1):
                    continue
                if (x0 + 3.0 < ex < x1 - 3.0) and (y0 + 3.0 < ey < y1 - 3.0):
                    depth = min(ex - x0, x1 - ex, ey - y0, y1 - ey)
                    hits.append({
                        "rule_code": "SCHEMATIC_ARROW_PIERCES_BOX",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "penetration_pt": round(depth, 2),
                        "box_label": str(bx.get("label") or ""),
                        "end_pt": [round(ex, 2), round(ey, 2)],
                        "box_bbox_pt": list(bb),
                        "detail": (
                            f"Axes[{ax_idx}] arrow tip ({ex:.1f}, {ey:.1f}) pt pierces "
                            f"{depth:.2f} pt (>3.0 pt) inside box {bx.get('label') or bb}."
                        ),
                    })
    return hits


@register_visual_rule(
    "SUBPANEL_X_OR_EDGE_ALIGNMENT_DRIFT",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag vertically stacked companion axes whose x-unit mapping drifts >6.0 pt, or side-by-side main panels misaligned >1.5 pt at top/bottom edge.",
)
def check_subpanel_x_or_edge_alignment_drift(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    axes = [
        ax for ax in (scene.get("axes") or [])
        if _bbox_valid(ax.get("axes_bbox_pt")) and float(ax.get("axes_area_frac") or 0.0) >= 0.02
        and str(ax.get("axes_role") or "").lower() not in {"legend", "cover"}
    ]
    for i in range(len(axes)):
        a = axes[i]
        abb = a["axes_bbox_pt"]
        aw = float(abb[2]) - float(abb[0])
        ah = float(abb[3]) - float(abb[1])
        a_idx = int(a.get("axes_index") or i)
        for j in range(i + 1, len(axes)):
            b = axes[j]
            bbb = b["axes_bbox_pt"]
            bw = float(bbb[2]) - float(bbb[0])
            bh = float(bbb[3]) - float(bbb[1])
            b_idx = int(b.get("axes_index") or j)
            ox, oy = _overlap_dims(abb, bbb)
            if ox > 2.0 and oy > 2.0:
                continue

            # Case A: Vertically stacked companion axes sharing x-axis
            if ox >= 0.60 * min(aw, bw):
                v_gap = max(float(abb[1]) - float(bbb[3]), float(bbb[1]) - float(abb[3]))
                a_xl = a.get("xlim")
                b_xl = b.get("xlim")
                if 0.0 <= v_gap <= 60.0 and isinstance(a_xl, list) and isinstance(b_xl, list) and len(a_xl) == 2 and len(b_xl) == 2:
                    a_txt = f"{a.get('title', '')} {a.get('xlabel', '')} {a.get('axes_role', '')}"
                    b_txt = f"{b.get('title', '')} {b.get('xlabel', '')} {b.get('axes_role', '')}"
                    is_companion = (
                        bool(_RISK_TABLE_KW_RE.search(a_txt + " " + b_txt))
                        or (abs(float(abb[0]) - float(bbb[0])) <= 8.0 and abs(float(abb[2]) - float(bbb[2])) <= 8.0)
                    )
                    if is_companion and str(a.get("xscale") or "linear") == str(b.get("xscale") or "linear"):
                        if float(a_xl[0]) <= 0.0 <= float(a_xl[1]) and float(b_xl[0]) <= 0.0 <= float(b_xl[1]):
                            xref = 0.0
                        else:
                            xref = max(float(min(a_xl)), float(min(b_xl)))
                        in_both = (min(a_xl) - 1e-6 <= xref <= max(a_xl) + 1e-6) and (min(b_xl) - 1e-6 <= xref <= max(b_xl) + 1e-6)
                        if in_both:
                            ax_pt = _x_data_to_pt(xref, abb, a_xl, str(a.get("xscale") or "linear"))
                            bx_pt = _x_data_to_pt(xref, bbb, b_xl, str(b.get("xscale") or "linear"))
                            if ax_pt is not None and bx_pt is not None and abs(ax_pt - bx_pt) > 6.0:
                                hits.append({
                                    "rule_code": "SUBPANEL_X_OR_EDGE_ALIGNMENT_DRIFT",
                                    "severity": "HIGH",
                                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                                    "line": 1,
                                    "file": fname,
                                    "axes_pair": [a_idx, b_idx],
                                    "kind": "stacked_x_drift",
                                    "x_ref": xref,
                                    "drift_pt": round(abs(ax_pt - bx_pt), 2),
                                    "detail": (
                                        f"Stacked companion Axes[{a_idx}] (xlim={a_xl}) and Axes[{b_idx}] (xlim={b_xl}) "
                                        f"shift x={xref:g} by {abs(ax_pt - bx_pt):.2f} pt (>6.0 pt)."
                                    ),
                                })

            # Case B: Side-by-side main panels with top or bottom edge misalignment (> 1.5 pt).
            # For intentional multi-row splits (abs(h1 - h2) > 25 pt, e.g. 1 tall left vs 2 stacked right),
            # compare ONLY edges intended to align (1.5 pt < diff <= 25.0 pt).
            if (
                float(a.get("axes_area_frac") or 0.0) >= 0.08
                and float(b.get("axes_area_frac") or 0.0) >= 0.08
                and oy >= 0.60 * min(ah, bh)
            ):
                top_diff = abs(float(abb[3]) - float(bbb[3]))
                bot_diff = abs(float(abb[1]) - float(bbb[1]))
                is_multi_row_split = abs(ah - bh) > 25.0
                top_intended = (not is_multi_row_split) or (top_diff <= 25.0)
                bot_intended = (not is_multi_row_split) or (bot_diff <= 25.0)
                if top_intended and top_diff > SUBPANEL_ALIGN_TOL_PT:
                    hits.append({
                        "rule_code": "SUBPANEL_X_OR_EDGE_ALIGNMENT_DRIFT",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_pair": [a_idx, b_idx],
                        "kind": "side_by_side_top_drift",
                        "drift_pt": round(top_diff, 2),
                        "detail": (
                            f"Side-by-side main Axes[{a_idx}] and Axes[{b_idx}] top edges drift "
                            f"by {top_diff:.2f} pt (>{SUBPANEL_ALIGN_TOL_PT:.1f} pt)."
                        ),
                    })
                elif bot_intended and bot_diff > SUBPANEL_ALIGN_TOL_PT:
                    hits.append({
                        "rule_code": "SUBPANEL_X_OR_EDGE_ALIGNMENT_DRIFT",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_pair": [a_idx, b_idx],
                        "kind": "side_by_side_bottom_drift",
                        "drift_pt": round(bot_diff, 2),
                        "detail": (
                            f"Side-by-side main Axes[{a_idx}] and Axes[{b_idx}] bottom edges drift "
                            f"by {bot_diff:.2f} pt (>{SUBPANEL_ALIGN_TOL_PT:.1f} pt)."
                        ),
                    })
    return hits


@register_visual_rule(
    "BIDIRECTIONAL_LEGEND_COMPLETENESS",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag orphan legends with 0 data styles, missing categorical plotted styles in legend, and literal double-glyph legend labels.",
)
def check_bidirectional_legend_completeness(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        leg_handles = list(ax.get("legend_handles") or [])
        data_styles = list(ax.get("data_artist_styles") or [])
        if not leg_handles:
            continue
        if not data_styles and int(ax.get("data_primitive_count") or 0) == 0 and str(ax.get("axes_role") or "").lower() not in {"legend", "schematic"}:
            hits.append({
                "rule_code": "BIDIRECTIONAL_LEGEND_COMPLETENESS",
                "severity": "HIGH",
                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                "line": 1,
                "file": fname,
                "axes_index": ax_idx,
                "kind": "orphan_legend_zero_data",
                "detail": f"Axes[{ax_idx}] renders a legend ({len(leg_handles)} handle(s)) with 0 data artists.",
            })
        leg_labels = {str(lh.get("label") or "").strip() for lh in leg_handles if str(lh.get("label") or "").strip()}
        for lh in leg_handles:
            lbl = str(lh.get("label") or "").strip()
            mk = str(lh.get("marker") or "").strip().lower()
            if mk not in ("", "none", "line") and _DOUBLE_GLYPH_RE.match(lbl):
                hits.append({
                    "rule_code": "BIDIRECTIONAL_LEGEND_COMPLETENESS",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "kind": "double_glyph_legend_label",
                    "label": lbl,
                    "detail": (
                        f"Axes[{ax_idx}] legend label {lbl!r} starts with a literal symbol next to "
                        f"marker handle {mk!r} (duplicate double-glyph legend)."
                    ),
                })
        if data_styles and len(leg_handles) >= 1:
            missing_lbls: List[str] = []
            seen_m: set[str] = set()
            for ds in data_styles:
                dlbl = str(ds.get("label") or "").strip()
                if not dlbl or dlbl.startswith("_") or int(ds.get("n_points") or 0) <= 0:
                    continue
                if dlbl not in leg_labels and dlbl not in seen_m:
                    seen_m.add(dlbl)
                    missing_lbls.append(dlbl)
            if missing_lbls:
                hits.append({
                    "rule_code": "BIDIRECTIONAL_LEGEND_COMPLETENESS",
                    "severity": "WARNING",
                    "evidence_tier": "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "kind": "plotted_style_missing_from_legend",
                    "missing_labels": missing_lbls,
                    "detail": (
                        f"Axes[{ax_idx}] plots labeled style(s) {missing_lbls} absent from its legend "
                        f"{sorted(leg_labels)}."
                    ),
                })
    return hits


@register_visual_rule(
    "ND_CELL_INDISTINGUISHABLE_FROM_NULL_FILL",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag matrix/heatmap cells labeled ND/N/D whose background fill is perceptually indistinguishable from white null fill (deltaE_oklab < 8.0).",
)
def check_nd_cell_indistinguishable(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        bad_cells: List[str] = []
        for cell in ax.get("heatmap_cells") or []:
            txt = str(cell.get("text") or "").strip()
            if txt.lower() not in {"nd", "n/d", "not done", "no data"}:
                continue
            de = _delta_e_oklab_hex(str(cell.get("fill_hex") or "#FFFFFF"), "#FFFFFF")
            if de < 8.0:
                bad_cells.append(f"r{cell.get('row')}c{cell.get('col')}:{txt}({cell.get('fill_hex')})")
        if bad_cells:
            hits.append({
                "rule_code": "ND_CELL_INDISTINGUISHABLE_FROM_NULL_FILL",
                "severity": "HIGH",
                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                "line": 1,
                "file": fname,
                "axes_index": ax_idx,
                "cells": bad_cells[:16],
                "detail": (
                    f"Axes[{ax_idx}] has {len(bad_cells)} ND cell(s) visually indistinguishable from "
                    f"white null fill (deltaE_oklab < 8.0): {bad_cells[:8]}."
                ),
            })
    return hits


@register_visual_rule(
    "EMPTY_MATRIX_COLUMN",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag matrix/heatmap columns with >=3 rows where 0/N cells contain measured values (fail-closed when has_measured_value missing).",
)
def check_empty_matrix_column(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        cells = list(ax.get("heatmap_cells") or [])
        if not cells:
            continue
        by_col: Dict[int, List[Mapping[str, Any]]] = {}
        for c in cells:
            col_i = c.get("col")
            if col_i is None:
                continue
            by_col.setdefault(int(col_i), []).append(c)
        for col_i, c_list in sorted(by_col.items()):
            if len(c_list) < 3:
                continue
            all_empty = all(
                bool(c.get("is_nd"))
                or (not bool(c.get("has_measured_value", False)))
                or str(c.get("text") or "").strip().lower() in _EMPTY_MATRIX_TOKENS
                for c in c_list
            )
            if all_empty:
                col_lbl = str(c_list[0].get("col_label") or f"col_{col_i}")
                hits.append({
                    "rule_code": "EMPTY_MATRIX_COLUMN",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "column_index": col_i,
                    "column_label": col_lbl,
                    "row_count": len(c_list),
                    "detail": (
                        f"Axes[{ax_idx}] matrix column {col_lbl!r} (index={col_i}) is completely empty "
                        f"(0/{len(c_list)} measured cells)."
                    ),
                })
    return hits


@register_visual_rule(
    "LINEAR_ZERO_BAR_FOR_RATIO_OR_HR",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag linear-scale vertical (bar) or horizontal (barh) bars anchored at 0 representing multiplicative ratios (HR/sHR/OR/RR).",
)
def check_linear_zero_bar_for_ratio_or_hr(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        label_txt = f"{ax.get('title') or ''} {ax.get('ylabel') or ''} {ax.get('xlabel') or ''}"
        if _LOG_RATIO_EXEMPT_RE.search(label_txt):
            continue
        m = _RATIO_AXIS_RE.search(label_txt)
        if not m:
            continue
        ax_idx = int(ax.get("axes_index") or 0)
        if bool(ax.get("has_barv")) and str(ax.get("yscale") or "linear").lower() == "linear":
            yl = ax.get("ylim")
            if isinstance(yl, list) and len(yl) == 2 and abs(float(yl[0])) <= 1e-6:
                hits.append({
                    "rule_code": "LINEAR_ZERO_BAR_FOR_RATIO_OR_HR",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "orientation": "vertical",
                    "matched_term": m.group(0),
                    "ylim": list(yl),
                    "detail": (
                        f"Axes[{ax_idx}] renders vertical bars on linear y-axis starting at 0 ({yl}) "
                        f"for multiplicative ratio {m.group(0)!r}; use log-scale forest/lollipop centered at 1.0."
                    ),
                })
        if bool(ax.get("has_barh")) and str(ax.get("xscale") or "linear").lower() == "linear":
            xl = ax.get("xlim")
            if isinstance(xl, list) and len(xl) == 2 and abs(float(xl[0])) <= 1e-6:
                hits.append({
                    "rule_code": "LINEAR_ZERO_BAR_FOR_RATIO_OR_HR",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "orientation": "horizontal",
                    "matched_term": m.group(0),
                    "xlim": list(xl),
                    "detail": (
                        f"Axes[{ax_idx}] renders horizontal bars on linear x-axis starting at 0 ({xl}) "
                        f"for multiplicative ratio {m.group(0)!r}; use log-scale forest/lollipop centered at 1.0."
                    ),
                })
    return hits


# --- 6 NEW v5.2.0 TIER1_HARD_BLOCK_PROVEN Visual Physics Rules ---

@register_visual_rule(
    "WCAG_TEXT_CONTRAST_FAILURE",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag any heatmap cell text OR colored data label whose WCAG 2.1 contrast ratio against its rendered background is < 4.5:1.",
)
def check_wcag_text_contrast_failure(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        seen_c: set[Tuple[str, str, str]] = set()
        for item in list(ax.get("heatmap_cell_text_contrasts") or []) + list(ax.get("colored_text_contrasts") or []):
            cr = item.get("contrast_ratio")
            if not isinstance(cr, (int, float)) or float(cr) >= WCAG_MIN_CONTRAST:
                continue
            txt = str(item.get("text") or "").strip()
            fg = str(item.get("text_hex") or "")
            bg = str(item.get("bg_hex") or "")
            key = (txt[:30], fg, bg)
            if key in seen_c:
                continue
            seen_c.add(key)
            hits.append({
                "rule_code": "WCAG_TEXT_CONTRAST_FAILURE",
                "severity": "HIGH",
                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                "line": 1,
                "file": fname,
                "axes_index": ax_idx,
                "text": txt[:40],
                "text_hex": fg,
                "bg_hex": bg,
                "contrast_ratio": round(float(cr), 2),
                "detail": (
                    f"Axes[{ax_idx}] text {txt[:32]!r} ({fg} on {bg}) has WCAG contrast "
                    f"{float(cr):.2f}:1 < {WCAG_MIN_CONTRAST:.1f}:1."
                ),
            })
    return hits


@register_visual_rule(
    "PAIRED_SUBPANEL_ROW_DRIFT",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag side-by-side paired axes/text columns drifting >1.5 pt in row centers, OR stacked KM/risk-table columns drifting >2.0 pt at matching x-ticks.",
)
def check_paired_subpanel_row_drift(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    axes = [
        ax for ax in (scene.get("axes") or [])
        if _bbox_valid(ax.get("axes_bbox_pt")) and str(ax.get("axes_role") or "").lower() not in {"legend", "cover"}
    ]
    for i in range(len(axes)):
        a = axes[i]
        abb = a["axes_bbox_pt"]
        ah = float(abb[3]) - float(abb[1])
        aw = float(abb[2]) - float(abb[0])
        a_idx = int(a.get("axes_index") or i)
        a_rows = sorted(float(y) for y in (a.get("y_row_centers_pt") or []))
        a_ticks = list(a.get("x_tick_positions_pt") or [])
        for j in range(i + 1, len(axes)):
            b = axes[j]
            bbb = b["axes_bbox_pt"]
            bh = float(bbb[3]) - float(bbb[1])
            bw = float(bbb[2]) - float(bbb[0])
            b_idx = int(b.get("axes_index") or j)
            ox, oy = _overlap_dims(abb, bbb)
            if ox > 2.0 and oy > 2.0:
                continue

            # Case 1: Side-by-side paired axes / text-column axes with identical row count
            # Only treat as paired rows when >=1 axis is categorical/text-column OR sharey (matching ylim),
            # never two unrelated numeric plots that merely share the same auto-tick count.
            b_rows = sorted(float(y) for y in (b.get("y_row_centers_pt") or []))
            def _is_paired_row_axis(ax_obj: Mapping[str, Any]) -> bool:
                if int(ax_obj.get("data_primitive_count") or 0) == 0:
                    return True
                yt_txts = [str(tn.get("text") or "").strip() for tn in (ax_obj.get("text_nodes") or []) if tn.get("role") == "yticklabel"]
                if yt_txts:
                    for yt in yt_txts:
                        try:
                            float(yt.replace("\u2212", "-").replace("%", ""))
                        except ValueError:
                            return True
                return False

            a_yl, b_yl = a.get("ylim"), b.get("ylim")
            same_ylim = (
                isinstance(a_yl, list) and isinstance(b_yl, list) and len(a_yl) == 2 and len(b_yl) == 2
                and abs(float(a_yl[0]) - float(b_yl[0])) <= 1e-3 and abs(float(a_yl[1]) - float(b_yl[1])) <= 1e-3
            )
            a_lbl_s = str(a.get("ylabel") or "").strip().lower()
            b_lbl_s = str(b.get("ylabel") or "").strip().lower()
            share_y_intent = same_ylim and bool((a_lbl_s and a_lbl_s == b_lbl_s) or (not a_lbl_s and not b_lbl_s and (not a.get("title") or not b.get("title"))))
            if (
                oy >= 0.65 * min(ah, bh)
                and abs(max(float(abb[0]) - float(bbb[2]), float(bbb[0]) - float(abb[2]))) <= 80.0
                and len(a_rows) >= 3
                and len(a_rows) == len(b_rows)
                and (_is_paired_row_axis(a) or _is_paired_row_axis(b) or share_y_intent)
            ):
                max_drift = max(abs(ya - yb) for ya, yb in zip(a_rows, b_rows))
                if max_drift > PAIRED_ROW_DRIFT_TOL_PT:
                    hits.append({
                        "rule_code": "PAIRED_SUBPANEL_ROW_DRIFT",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_pair": [a_idx, b_idx],
                        "kind": "row_center_drift",
                        "drift_pt": round(max_drift, 2),
                        "detail": (
                            f"Side-by-side paired Axes[{a_idx}] and Axes[{b_idx}] ({len(a_rows)} rows) "
                            f"drift up to {max_drift:.2f} pt (>{PAIRED_ROW_DRIFT_TOL_PT:.1f} pt)."
                        ),
                    })

            # Case 2: Stacked KM/risk-table matching x-tick horizontal alignment
            b_ticks = list(b.get("x_tick_positions_pt") or [])
            if ox >= 0.60 * min(aw, bw) and a_ticks and b_ticks:
                v_gap = max(float(abb[1]) - float(bbb[3]), float(bbb[1]) - float(abb[3]))
                if 0.0 <= v_gap <= 65.0:
                    b_map = {round(float(t["x_data"]), 4): float(t["x_pt"]) for t in b_ticks if "x_data" in t and "x_pt" in t}
                    worst_dx = 0.0
                    worst_xd = None
                    for ta in a_ticks:
                        if "x_data" not in ta or "x_pt" not in ta:
                            continue
                        xk = round(float(ta["x_data"]), 4)
                        if xk in b_map:
                            dx = abs(float(ta["x_pt"]) - b_map[xk])
                            if dx > worst_dx:
                                worst_dx = dx
                                worst_xd = xk
                    if worst_xd is not None and worst_dx > KM_RISK_X_DRIFT_TOL_PT:
                        hits.append({
                            "rule_code": "PAIRED_SUBPANEL_ROW_DRIFT",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_pair": [a_idx, b_idx],
                            "kind": "stacked_xtick_drift",
                            "x_tick": worst_xd,
                            "drift_pt": round(worst_dx, 2),
                            "detail": (
                                f"Stacked companion Axes[{a_idx}] and Axes[{b_idx}] drift "
                                f"{worst_dx:.2f} pt at x={worst_xd:g} (>{KM_RISK_X_DRIFT_TOL_PT:.1f} pt)."
                            ),
                        })
    return hits


@register_visual_rule(
    "LABEL_OR_LEGEND_CURVE_RUG_OCCLUSION",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag (a) opaque text bboxes occluding >=2 consecutive vertices of a data curve or CI whisker, (b) annotation arrows intersecting their own text bbox, or (c) legend bboxes intersecting rug ticks.",
)
def check_label_or_legend_curve_rug_occlusion(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        curves = list(ax.get("curve_polylines_pt") or [])
        whiskers = list(ax.get("whisker_segments_pt") or [])
        rugs = list(ax.get("rug_ticks_pt") or [])
        leg_bbs = list(ax.get("legend_bboxes_pt") or [])
        ann_arrows = list(ax.get("annotation_arrows_pt") or [])

        # (a) Opaque axes_text bbox occluding >=2 consecutive vertices of a curve or overlapping CI whisker
        for tn in ax.get("text_nodes") or []:
            if str(tn.get("role") or "") != "axes_text":
                continue
            if not bool(tn.get("has_bbox")):
                continue
            if float(tn.get("bbox_alpha", 1.0)) <= 0.15:
                continue
            t_bb = tn.get("bbox_pt") or []
            if not _bbox_valid(t_bb):
                continue
            txt = str(tn.get("text") or "").strip()[:40]
            for cv in curves:
                pts = cv.get("points_pt") or []
                consec = 0
                max_consec = 0
                for xy in pts:
                    if len(xy) == 2 and _point_in_bbox(float(xy[0]), float(xy[1]), t_bb, pad=0.0):
                        consec += 1
                        if consec > max_consec:
                            max_consec = consec
                    else:
                        consec = 0
                if max_consec >= 2:
                    hits.append({
                        "rule_code": "LABEL_OR_LEGEND_CURVE_RUG_OCCLUSION",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "kind": "text_bbox_occludes_curve",
                        "text": txt,
                        "occluded_vertices": max_consec,
                        "detail": (
                            f"Axes[{ax_idx}] opaque text box {txt!r} occludes {max_consec} consecutive "
                            f"vertices of curve {cv.get('label') or '<curve>'}."
                        ),
                    })
                    break
            for ws in whiskers:
                p0 = ws.get("p0_pt") or []
                p1 = ws.get("p1_pt") or []
                if len(p0) == 2 and len(p1) == 2:
                    if _segment_intersects_bbox((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])), t_bb, shrink=0.5):
                        hits.append({
                            "rule_code": "LABEL_OR_LEGEND_CURVE_RUG_OCCLUSION",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": ax_idx,
                            "kind": "text_bbox_occludes_whisker",
                            "text": txt,
                            "detail": (
                                f"Axes[{ax_idx}] opaque text box {txt!r} overlaps a CI/errorbar whisker segment."
                            ),
                        })
                        break

        # (b) Annotation arrow shaft passing through its OWN text bbox interior
        for aa in ann_arrows:
            tail = aa.get("tail_pt") or []
            head = aa.get("head_pt") or []
            abb = aa.get("bbox_pt") or []
            if len(tail) == 2 and len(head) == 2 and _bbox_valid(abb):
                # Shrink slightly so normal tip-anchored start at the border edge is allowed
                if _segment_intersects_bbox((float(tail[0]), float(tail[1])), (float(head[0]), float(head[1])), abb, shrink=1.2):
                    # Ensure arrow doesn't merely begin just outside and exit cleanly; check interior penetration
                    tx0, ty0 = float(tail[0]), float(tail[1])
                    hx0, hy0 = float(head[0]), float(head[1])
                    # Sample 11 points strictly inside (0.15..0.95) along the shaft
                    interior_hits = sum(
                        1 for k in range(1, 10)
                        if _point_in_bbox(
                            tx0 + (k / 10.0) * (hx0 - tx0),
                            ty0 + (k / 10.0) * (hy0 - ty0),
                            abb,
                            pad=-0.8,
                        )
                    )
                    if interior_hits >= 1:
                        hits.append({
                            "rule_code": "LABEL_OR_LEGEND_CURVE_RUG_OCCLUSION",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": ax_idx,
                            "kind": "arrow_pierces_own_text",
                            "text": str(aa.get("text") or "")[:40],
                            "detail": (
                                f"Axes[{ax_idx}] annotation arrow shaft cuts across its own text "
                                f"label {str(aa.get('text') or '')[:32]!r}."
                            ),
                        })

        # (c) Legend bbox intersecting plotted rug ticks
        if rugs and leg_bbs:
            for lbb in leg_bbs:
                if not _bbox_valid(lbb):
                    continue
                n_hit = 0
                for rg in rugs:
                    rp0, rp1 = rg.get("p0_pt") or [], rg.get("p1_pt") or []
                    if len(rp0) == 2 and len(rp1) == 2:
                        if _segment_intersects_bbox((float(rp0[0]), float(rp0[1])), (float(rp1[0]), float(rp1[1])), lbb):
                            n_hit += 1
                if n_hit >= 1:
                    hits.append({
                        "rule_code": "LABEL_OR_LEGEND_CURVE_RUG_OCCLUSION",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "kind": "legend_occludes_rug",
                        "occluded_rug_ticks": n_hit,
                        "detail": (
                            f"Axes[{ax_idx}] legend bounding box intersects {n_hit} marginal rug tick(s)."
                        ),
                    })
    return hits


def _is_active_whisker_seg(ws: Any, errorbar_spans: Sequence[Tuple[float, float, float, float]] = ()) -> bool:
    """Exclude transparent (alpha <= 0.05) and genuine callout leaders — NEVER spoofed errorbar segments."""
    if not isinstance(ws, Mapping):
        return False
    raw_wa = ws.get("alpha")
    if isinstance(raw_wa, (int, float)) and not isinstance(raw_wa, bool) and float(raw_wa) <= 0.05:
        return False
    if bool(ws.get("from_errorbar_container")):
        return True
    p0 = ws.get("p0_pt") or ()
    p1 = ws.get("p1_pt") or ()
    if errorbar_spans and len(p0) == 2 and len(p1) == 2:
        try:
            wx0, wy0, wx1, wy1 = float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])
            for ex0, ey0, ex1, ey1 in errorbar_spans:
                if (abs(wx0 - ex0) <= 0.5 and abs(wy0 - ey0) <= 0.5 and abs(wx1 - ex1) <= 0.5 and abs(wy1 - ey1) <= 0.5) or (
                    abs(wx0 - ex1) <= 0.5 and abs(wy0 - ey1) <= 0.5 and abs(wx1 - ex0) <= 0.5 and abs(wy1 - ey0) <= 0.5
                ):
                    return True
        except (TypeError, ValueError):
            return True
    if bool(ws.get("is_leader")) or str(ws.get("role") or "").strip().lower() == "leader":
        return False
    return True


def _collect_errorbar_spans(ax: Mapping[str, Any]) -> List[Tuple[float, float, float, float]]:
    spans: List[Tuple[float, float, float, float]] = []
    for w in ax.get("whisker_segments_pt") or []:
        if not isinstance(w, Mapping) or not bool(w.get("from_errorbar_container")):
            continue
        p0 = w.get("p0_pt") or ()
        p1 = w.get("p1_pt") or ()
        if len(p0) == 2 and len(p1) == 2:
            try:
                spans.append((float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])))
            except (TypeError, ValueError):
                continue
    return spans


@register_visual_rule(
    "TRANSITION_ARROW_INVERTED_OR_COLLAPSED",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag dq:transition_arrow shafts whose rendered length collapses <0.5 pt or inverts against (posA -> posB).",
)
def check_transition_arrow_inverted_or_collapsed(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        for a_i, ar in enumerate(ax.get("arrows") or []):
            if not isinstance(ar, Mapping):
                continue
            if str(ar.get("role") or "") != "transition_arrow" and not str(ar.get("gid") or "").startswith("dq:transition_arrow"):
                continue
            missing_verif = ("shaft_inverted_or_collapsed" not in ar) or (ar.get("shaft_inverted_or_collapsed") is not False)
            if missing_verif or bool(ar.get("shaft_check_error")):
                err_txt = str(ar.get("shaft_check_error") or "").strip()
                if not err_txt:
                    if "shaft_inverted_or_collapsed" not in ar:
                        err_txt = "MISSING_SHAFT_VERIFICATION"
                    elif not isinstance(ar.get("shaft_inverted_or_collapsed"), bool):
                        err_txt = "NON_BOOLEAN_SHAFT_FLAG"
                err_clause = f", shaft_check_error={err_txt!r}" if err_txt else ""
                hit_obj: Dict[str, Any] = {
                    "rule_code": "TRANSITION_ARROW_INVERTED_OR_COLLAPSED",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "arrow_index": a_i,
                    "rendered_length_pt": ar.get("rendered_length_pt"),
                    "detail": (
                        f"Axes[{ax_idx}] transition arrow[{a_i}] shaft collapsed, inverted, or unverified "
                        f"(rendered_length_pt={ar.get('rendered_length_pt')}{err_clause})."
                    ),
                }
                if err_txt:
                    hit_obj["shaft_check_error"] = err_txt
                hits.append(hit_obj)
    return hits


@register_visual_rule(
    "ERRORBAR_OR_WHISKER_SPINE_CLIPPING",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag errorbar / CI whiskers that hit or cross xlim/ylim spine boundaries without an axis-break or clipping disclosure.",
)
def check_errorbar_or_whisker_spine_clipping(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        if bool(ax.get("clipping_disclosed")):
            continue
        eb_spans = _collect_errorbar_spans(ax)
        clipped = [w for w in (ax.get("whisker_segments_pt") or []) if _is_active_whisker_seg(w, eb_spans) and bool(w.get("hits_spine_lim"))]
        if clipped:
            sides = sorted({str(w.get("side") or "edge") for w in clipped})
            hits.append({
                "rule_code": "ERRORBAR_OR_WHISKER_SPINE_CLIPPING",
                "severity": "HIGH",
                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                "line": 1,
                "file": fname,
                "axes_index": ax_idx,
                "clipped_count": len(clipped),
                "sides": sides,
                "detail": (
                    f"Axes[{ax_idx}] has {len(clipped)} CI/errorbar whisker(s) hitting or crossing "
                    f"spine limit(s) {sides} without clipping disclosure or axis arrow break."
                ),
            })
    return hits


@register_visual_rule(
    "PANEL_HEADER_OR_FOOTER_MARGIN_COLLISION",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag sibling panel headers with horizontal gutter <5.0 pt OR figure footer right-edge margin <4.0 pt.",
)
def check_panel_header_or_footer_margin_collision(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    headers = [h for h in (scene.get("panel_header_boxes_pt") or []) if _bbox_valid(h.get("bbox_pt"))]
    for i in range(len(headers)):
        ha = headers[i]
        abb = ha["bbox_pt"]
        for j in range(i + 1, len(headers)):
            hb = headers[j]
            bbb = hb["bbox_pt"]
            # Check vertical overlap on same horizontal band
            oy = min(float(abb[3]), float(bbb[3])) - max(float(abb[1]), float(bbb[1]))
            if oy <= 2.0:
                continue
            gutter = max(float(abb[0]) - float(bbb[2]), float(bbb[0]) - float(abb[2]))
            if gutter < HEADER_GUTTER_MIN_PT:
                hits.append({
                    "rule_code": "PANEL_HEADER_OR_FOOTER_MARGIN_COLLISION",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "kind": "header_gutter_collision",
                    "gutter_pt": round(gutter, 2),
                    "headers": [str(ha.get("text") or "")[:30], str(hb.get("text") or "")[:30]],
                    "detail": (
                        f"Panel headers {str(ha.get('text') or '')[:24]!r} and "
                        f"{str(hb.get('text') or '')[:24]!r} have horizontal gutter "
                        f"{gutter:.2f} pt (< {HEADER_GUTTER_MIN_PT:.1f} pt)."
                    ),
                })

    rmargin = scene.get("figure_footer_right_margin_pt")
    if isinstance(rmargin, (int, float)) and float(rmargin) < FOOTER_RIGHT_MARGIN_MIN_PT:
        hits.append({
            "rule_code": "PANEL_HEADER_OR_FOOTER_MARGIN_COLLISION",
            "severity": "HIGH",
            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
            "line": 1,
            "file": fname,
            "kind": "footer_right_margin_tight",
            "right_margin_pt": round(float(rmargin), 2),
            "detail": (
                f"Figure footer right-edge margin is {float(rmargin):.2f} pt "
                f"(< {FOOTER_RIGHT_MARGIN_MIN_PT:.1f} pt safe margin)."
            ),
        })
    return hits


@register_visual_rule(
    "SVG_ELBOW_CORNER_DISCONTINUITY",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag orthogonal connected Line2D / FancyArrowPatch elbow segments with a 1.0–4.0 pt corner disconnect gap.",
)
def check_svg_elbow_corner_discontinuity(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        segs: List[Tuple[Tuple[float, float], Tuple[float, float], str, str]] = []
        for ar in ax.get("arrows") or []:
            sp, ep = ar.get("start_pt"), ar.get("end_pt")
            if isinstance(sp, (list, tuple)) and len(sp) == 2 and isinstance(ep, (list, tuple)) and len(ep) == 2:
                segs.append(((float(sp[0]), float(sp[1])), (float(ep[0]), float(ep[1])), "arrow", str(ar.get("color_hex") or "").upper()))
        for el in ax.get("elbow_segments_pt") or []:
            sp, ep = el.get("p0_pt"), el.get("p1_pt")
            if isinstance(sp, (list, tuple)) and len(sp) == 2 and isinstance(ep, (list, tuple)) and len(ep) == 2:
                segs.append(((float(sp[0]), float(sp[1])), (float(ep[0]), float(ep[1])), str(el.get("kind") or "line"), str(el.get("color_hex") or "").upper()))
        if len(segs) < 2:
            continue
        emitted = 0
        for i in range(len(segs)):
            p0, p1, k1, c1 = segs[i]
            dx1, dy1 = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])
            is_h1, is_v1 = (dy1 <= 0.6 and dx1 >= 3.0), (dx1 <= 0.6 and dy1 >= 3.0)
            if not (is_h1 or is_v1):
                continue
            for j in range(i + 1, len(segs)):
                q0, q1, k2, c2 = segs[j]
                if c1 and c2 and c1 != c2:
                    continue
                dx2, dy2 = abs(q1[0] - q0[0]), abs(q1[1] - q0[1])
                is_h2, is_v2 = (dy2 <= 0.6 and dx2 >= 3.0), (dx2 <= 0.6 and dy2 >= 3.0)
                if not ((is_h1 and is_v2) or (is_v1 and is_h2)):
                    continue
                min_gap = min(
                    math.hypot(a[0] - b[0], a[1] - b[1])
                    for a in (p0, p1)
                    for b in (q0, q1)
                )
                if 0.9 <= min_gap <= 4.0:
                    hits.append({
                        "rule_code": "SVG_ELBOW_CORNER_DISCONTINUITY",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "color_hex": c1 or c2 or "UNSPECIFIED",
                        "gap_pt": round(min_gap, 2),
                        "detail": (
                            f"Axes[{ax_idx}] orthogonal {k1}-{k2} elbow corner has a "
                            f"{min_gap:.2f} pt disconnect gap (1.0–4.0 pt break)."
                        ),
                    })
                    emitted += 1
                    break
            if emitted >= 5:
                break
    return hits


# --- v5.3.0 R97 Blindspot Gates (N1, N2, N3, N5) ---

def _is_white_or_near_white(hx: str) -> bool:
    s = str(hx or "").strip().upper()
    if s in ("", "NONE", "TRANSPARENT"):
        return False
    if s == "#FFFFFF":
        return True
    if len(s) == 7 and s.startswith("#"):
        try:
            r, g, b = int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16)
            return min(r, g, b) >= 242
        except ValueError:
            return False
    return False


@register_visual_rule(
    "STACKED_BAR_ON_LOG_SCALE",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag stacked bar segments (BarContainer or Rectangle boxes sharing the same categorical bin with non-zero stacking offset) rendered on a log-scale axis.",
)
def check_stacked_bar_on_log_scale(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        y_is_log = str(ax.get("yscale") or "linear").lower() == "log"
        x_is_log = str(ax.get("xscale") or "linear").lower() == "log"
        if not (y_is_log or x_is_log):
            continue
        # [P0-4 v5.4.0]: Inspect ONLY true bar patches (`bars_pt` from BarContainer or bar-role rectangles);
        # never mix non-bar annotation/legend/card `boxes`. Detect stacked bars even with thin white edge gaps (<= 4.5 pt).
        rects = [
            r for r in list(ax.get("bars_pt") or [])
            if _bbox_valid(r.get("bbox_pt")) and float(r.get("alpha", 1.0)) > 0.05
        ]
        if len(rects) < 2:
            continue
        if y_is_log:
            # Group rects sharing >=60% horizontal overlap (same x categorical bar)
            cols: List[List[Mapping[str, Any]]] = []
            for r in rects:
                x0, y0, x1, y1 = (float(v) for v in r["bbox_pt"])
                rw = max(x1 - x0, 1e-6)
                placed = False
                for grp in cols:
                    gx0, _gy0, gx1, _gy1 = (float(v) for v in grp[0]["bbox_pt"])
                    gw = max(gx1 - gx0, 1e-6)
                    ox = min(x1, gx1) - max(x0, gx0)
                    if ox >= 0.60 * min(rw, gw):
                        grp.append(r)
                        placed = True
                        break
                if not placed:
                    cols.append([r])
            for grp in cols:
                if len(grp) < 2:
                    continue
                grp_s = sorted(grp, key=lambda it: float(it["bbox_pt"][1]))
                y0_first = float(grp_s[0]["bbox_pt"][1])
                stacked_pairs = 0
                for k in range(1, len(grp_s)):
                    prev_y1 = float(grp_s[k - 1]["bbox_pt"][3])
                    cur_y0 = float(grp_s[k]["bbox_pt"][1])
                    if cur_y0 >= y0_first + 1.0 and -1.0 <= (cur_y0 - prev_y1) <= 4.5:
                        stacked_pairs += 1
                if stacked_pairs >= 1:
                    hits.append({
                        "rule_code": "STACKED_BAR_ON_LOG_SCALE",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "axis": "y",
                        "stacked_segments": len(grp_s),
                        "detail": (
                            f"Axes[{ax_idx}] renders {len(grp_s)} stacked vertical bar segments "
                            f"on a log y-axis (distorts additive proportions on log scale)."
                        ),
                    })
                    break
        if x_is_log:
            rows: List[List[Mapping[str, Any]]] = []
            for r in rects:
                x0, y0, x1, y1 = (float(v) for v in r["bbox_pt"])
                rh = max(y1 - y0, 1e-6)
                placed = False
                for grp in rows:
                    _gx0, gy0, _gx1, gy1 = (float(v) for v in grp[0]["bbox_pt"])
                    gh = max(gy1 - gy0, 1e-6)
                    oy = min(y1, gy1) - max(y0, gy0)
                    if oy >= 0.60 * min(rh, gh):
                        grp.append(r)
                        placed = True
                        break
                if not placed:
                    rows.append([r])
            for grp in rows:
                if len(grp) < 2:
                    continue
                grp_s = sorted(grp, key=lambda it: float(it["bbox_pt"][0]))
                x0_first = float(grp_s[0]["bbox_pt"][0])
                stacked_pairs = 0
                for k in range(1, len(grp_s)):
                    prev_x1 = float(grp_s[k - 1]["bbox_pt"][2])
                    cur_x0 = float(grp_s[k]["bbox_pt"][0])
                    if cur_x0 >= x0_first + 1.0 and -1.0 <= (cur_x0 - prev_x1) <= 4.5:
                        stacked_pairs += 1
                if stacked_pairs >= 1:
                    hits.append({
                        "rule_code": "STACKED_BAR_ON_LOG_SCALE",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "axis": "x",
                        "stacked_segments": len(grp_s),
                        "detail": (
                            f"Axes[{ax_idx}] renders {len(grp_s)} stacked horizontal bar segments "
                            f"on a log x-axis (distorts additive proportions on log scale)."
                        ),
                    })
                    break
    return hits


@register_visual_rule(
    "CROSS_AXES_XTICK_TITLE_COLLISION",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag when any axis's xticklabel, yticklabel, or xlabel bbox overlaps (>0.5 pt in both X and Y) a sibling axis's title, axes_text, ylabel, or xlabel bbox.",
)
def check_cross_axes_xtick_title_collision(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    axes = list(scene.get("axes") or [])
    seen: set[Tuple[int, int, str, str]] = set()
    for i, ax_a in enumerate(axes):
        a_idx = int(ax_a.get("axes_index") if ax_a.get("axes_index") is not None else i)
        x_nodes = [
            tn for tn in (ax_a.get("text_nodes") or [])
            if str(tn.get("role") or "") in {"xticklabel", "yticklabel", "xlabel"}
            and str(tn.get("text") or "").strip()
            and _bbox_valid(tn.get("bbox_pt"))
        ]
        if not x_nodes:
            continue
        for j, ax_b in enumerate(axes):
            if i == j:
                continue
            # [P1-7 v5.4.0]: Skip intentional overlapping inset / legend / colorbar axes
            role_a = str(ax_a.get("axes_role") or "").lower()
            role_b = str(ax_b.get("axes_role") or "").lower()
            if any(k in role_a or k in role_b for k in ("legend", "inset", "colorbar")):
                continue
            abb_a = ax_a.get("axes_bbox_pt") or []
            abb_b = ax_b.get("axes_bbox_pt") or []
            if _bbox_valid(abb_a) and _bbox_valid(abb_b):
                ox_ax, oy_ax = _overlap_dims(abb_a, abb_b)
                if ox_ax > 0 and oy_ax > 0:
                    inter_a = ox_ax * oy_ax
                    area_a = max(1e-6, (float(abb_a[2]) - float(abb_a[0])) * (float(abb_a[3]) - float(abb_a[1])))
                    area_b = max(1e-6, (float(abb_b[2]) - float(abb_b[0])) * (float(abb_b[3]) - float(abb_b[1])))
                    if inter_a >= 0.30 * min(area_a, area_b):
                        continue
            b_idx = int(ax_b.get("axes_index") if ax_b.get("axes_index") is not None else j)
            b_targets = [
                tn for tn in (ax_b.get("text_nodes") or [])
                if str(tn.get("role") or "") in {"title", "axes_text", "ylabel", "xlabel"}
                and str(tn.get("text") or "").strip()
                and _bbox_valid(tn.get("bbox_pt"))
            ]
            for xn in x_nodes:
                xt_txt = str(xn.get("text") or "").strip()
                xt_role = str(xn.get("role") or "")
                xbb = xn["bbox_pt"]
                for bt in b_targets:
                    bt_txt = str(bt.get("text") or "").strip()
                    bt_role = str(bt.get("role") or "")
                    if xt_role == "xlabel" and bt_role == "xlabel" and i > j:
                        continue
                    bbb = bt["bbox_pt"]
                    ox, oy = _overlap_dims(xbb, bbb)
                    if ox > 0.5 and oy > 0.5:
                        key = (a_idx, b_idx, xt_txt[:24], bt_txt[:24])
                        if key in seen:
                            continue
                        seen.add(key)
                        hits.append({
                            "rule_code": "CROSS_AXES_XTICK_TITLE_COLLISION",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": a_idx,
                            "sibling_axes_index": b_idx,
                            "xtick_role": xt_role,
                            "xtick_text": xt_txt[:40],
                            "target_role": bt_role,
                            "target_text": bt_txt[:50],
                            "overlap_x_pt": round(ox, 2),
                            "overlap_y_pt": round(oy, 2),
                            "detail": (
                                f"Axes[{a_idx}] {xt_role} {xt_txt!r} collides with sibling "
                                f"Axes[{b_idx}] {bt_role} {bt_txt!r} (overlap {ox:.2f}x{oy:.2f} pt > 0.5 pt)."
                            ),
                        })
    return hits


@register_visual_rule(
    "FOOTER_LINE_STRIKETHROUGH",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag horizontal figure-level divider lines (fig.lines) slicing through the vertical interior of any figure text/footer bbox.",
)
def check_footer_line_strikethrough(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    fig_lines = list(scene.get("figure_lines") or [])
    fig_texts = list(scene.get("figure_texts") or [])
    if not fig_lines or not fig_texts:
        return []
    for fl in fig_lines:
        if float(fl.get("alpha", 1.0)) <= 0.01:
            continue
        p0 = fl.get("p0_pt") or []
        p1 = fl.get("p1_pt") or []
        if len(p0) != 2 or len(p1) != 2:
            continue
        x0_l, y0_l = float(p0[0]), float(p0[1])
        x1_l, y1_l = float(p1[0]), float(p1[1])
        if abs(y1_l - y0_l) > 0.8 or abs(x1_l - x0_l) < 10.0:
            continue
        y_line = 0.5 * (y0_l + y1_l)
        lx_lo, lx_hi = min(x0_l, x1_l), max(x0_l, x1_l)
        for ft in fig_texts:
            fbb = ft.get("bbox_pt") or []
            if not _bbox_valid(fbb):
                continue
            tx0, ty0, tx1, ty1 = (float(v) for v in fbb)
            th = ty1 - ty0
            ox = min(lx_hi, tx1) - max(lx_lo, tx0)
            if ox > 2.0 and (ty0 + 0.10 * th < y_line < ty1 - 0.10 * th):
                txt_s = str(ft.get("text") or "").strip()[:60]
                hits.append({
                    "rule_code": "FOOTER_LINE_STRIKETHROUGH",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "line_y_pt": round(y_line, 2),
                    "text_bbox_pt": [round(v, 2) for v in fbb],
                    "text": txt_s,
                    "detail": (
                        f"Figure divider line at y={y_line:.2f} pt strikes through the vertical interior "
                        f"of figure text {txt_s!r} bbox [{ty0:.2f}, {ty1:.2f}] pt."
                    ),
                })
    return hits


@register_visual_rule(
    "WCAG_NONTEXT_STROKE_CONTRAST_LOW",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag thin colored non-text strokes/markers with WCAG contrast < 3.0:1 against background (HIGH < 2.6, WARNING 2.6-3.0).",
)
def check_wcag_nontext_stroke_contrast_low(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        seen_nt: set[Tuple[str, str, str]] = set()
        for item in ax.get("nontext_stroke_contrasts") or []:
            cr = item.get("contrast_ratio")
            if not isinstance(cr, (int, float)) or float(cr) >= 3.0:
                continue
            cr_f = float(cr)
            shx = str(item.get("stroke_hex") or "")
            bg = str(item.get("bg_hex") or "#FFFFFF")
            kind = str(item.get("kind") or "stroke")
            key = (kind, shx, bg)
            if key in seen_nt:
                continue
            seen_nt.add(key)
            is_high = cr_f < 2.6
            hits.append({
                "rule_code": "WCAG_NONTEXT_STROKE_CONTRAST_LOW",
                "severity": "HIGH" if is_high else "WARNING",
                "evidence_tier": (
                    "TIER1_HARD_BLOCK_PROVEN"
                    if is_high
                    else "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT"
                ),
                "line": 1,
                "file": fname,
                "axes_index": ax_idx,
                "kind": kind,
                "stroke_hex": shx,
                "bg_hex": bg,
                "contrast_ratio": round(cr_f, 2),
                "detail": (
                    f"Axes[{ax_idx}] non-text {kind} stroke ({shx} on {bg}) has WCAG contrast "
                    f"{cr_f:.2f}:1 < 3.0:1 ({'HIGH <2.6' if is_high else 'WARN 2.6-3.0'})."
                ),
            })
    return hits


@register_visual_rule(
    "TEXT_HALO_WHISKER_OCCLUSION",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag opaque white-halo text bboxes overlapping CI/errorbar whisker segments.",
)
def check_text_halo_whisker_occlusion(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        eb_spans = _collect_errorbar_spans(ax)
        whiskers = [w for w in (ax.get("whisker_segments_pt") or []) if _is_active_whisker_seg(w, eb_spans)]
        if not whiskers:
            continue
        for tn in ax.get("text_nodes") or []:
            if str(tn.get("role") or "") != "axes_text":
                continue
            if not bool(tn.get("has_bbox")) or float(tn.get("bbox_alpha", 0.0)) <= 0.15:
                continue
            bfc = str(tn.get("bbox_facecolor_hex") or tn.get("bg_hex") or "")
            if not _is_white_or_near_white(bfc):
                continue
            t_bb = tn.get("bbox_pt") or []
            if not _bbox_valid(t_bb):
                continue
            txt = str(tn.get("text") or "").strip()[:40]
            for ws in whiskers:
                p0 = ws.get("p0_pt") or []
                p1 = ws.get("p1_pt") or []
                if len(p0) == 2 and len(p1) == 2:
                    if _segment_intersects_bbox((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])), t_bb, shrink=0.3):
                        hits.append({
                            "rule_code": "TEXT_HALO_WHISKER_OCCLUSION",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": ax_idx,
                            "text": txt,
                            "bbox_facecolor_hex": bfc,
                            "detail": (
                                f"Axes[{ax_idx}] opaque white-halo text box {txt!r} ({bfc}) "
                                f"slices across a CI/errorbar whisker segment."
                            ),
                        })
                        break
    return hits


# --- v5.4.0 R99 Blindspot Gates (N1, N2, N3, N4) ---

def _hex_lum01(hx: str) -> float:
    rgb = _hex_to_rgb01(hx)
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


@register_visual_rule(
    "LEGEND_REFERENCE_LINE_COLLISION",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag axes reference lines (axhline/axvline) cutting through a transparent legend bbox or any legend text bbox.",
)
def check_legend_reference_line_collision(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        ref_lines = list(ax.get("ref_lines_pt") or [])
        if not ref_lines:
            continue
        lmeta_list = list(ax.get("legend_meta") or [])
        # Fallback for legacy scene graphs without legend_meta
        if not lmeta_list and ax.get("legend_bboxes_pt"):
            lmeta_list = [{"bbox_pt": bb, "frame_opaque": False, "text_bboxes_pt": []} for bb in ax["legend_bboxes_pt"]]
        for lm in lmeta_list:
            lbb = lm.get("bbox_pt") or []
            frame_opaque = bool(lm.get("frame_opaque", False))
            txt_bbs = [tb for tb in (lm.get("text_bboxes_pt") or []) if _bbox_valid(tb)]
            target_bbs: List[Tuple[str, Sequence[float]]] = []
            for tb in txt_bbs:
                target_bbs.append(("legend_text", tb))
            if not frame_opaque and _bbox_valid(lbb):
                target_bbs.append(("transparent_legend_box", lbb))
            for rl in ref_lines:
                if float(rl.get("alpha", 1.0)) <= 0.05:
                    continue
                p0 = rl.get("p0_pt") or []
                p1 = rl.get("p1_pt") or []
                if len(p0) != 2 or len(p1) != 2:
                    continue
                q0 = (float(p0[0]), float(p0[1]))
                q1 = (float(p1[0]), float(p1[1]))
                for kind_t, tbb in target_bbs:
                    if _segment_intersects_bbox(q0, q1, tbb, shrink=0.25):
                        hits.append({
                            "rule_code": "LEGEND_REFERENCE_LINE_COLLISION",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": ax_idx,
                            "collision_target": kind_t,
                            "ref_line_label": str(rl.get("label") or ""),
                            "ref_line_color": str(rl.get("color_hex") or ""),
                            "detail": (
                                f"Axes[{ax_idx}] reference line {rl.get('label') or rl.get('color_hex') or '<ref>'} "
                                f"({rl.get('linestyle', '-')}) cuts through {kind_t} bbox."
                            ),
                        })
                        break
    return hits


@register_visual_rule(
    "TEXT_OR_HALO_REFLINE_OR_WHISKER_OCCLUSION",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag (a) opaque white-halo text boxes slicing across solid/dashed/dotted CI whiskers or reference lines, and (b) unboxed dark whiskers piercing directly into axes_text glyph bboxes (>=2.0 pt overlap).",
)
def check_text_or_halo_refline_or_whisker_occlusion(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        eb_spans = _collect_errorbar_spans(ax)
        whiskers = list(ax.get("whisker_segments_pt") or [])
        ref_lines = list(ax.get("ref_lines_pt") or [])
        if not (whiskers or ref_lines):
            continue
        for tn in ax.get("text_nodes") or []:
            if str(tn.get("role") or "") != "axes_text":
                continue
            t_bb = tn.get("bbox_pt") or []
            if not _bbox_valid(t_bb):
                continue
            bx0, by0, bx1, by1 = (float(v) for v in t_bb)
            txt = str(tn.get("text") or "").strip()[:40]
            has_halo = (
                bool(tn.get("has_bbox"))
                and float(tn.get("bbox_alpha", 0.0)) > 0.15
                and _is_white_or_near_white(str(tn.get("bbox_facecolor_hex") or tn.get("bg_hex") or ""))
            )
            if has_halo:
                # (a1) Halo slicing reference lines (e.g. Q95 lines, dotted cohort dividers)
                matched_ref = False
                for rl in ref_lines:
                    if float(rl.get("alpha", 1.0)) <= 0.05:
                        continue
                    p0, p1 = rl.get("p0_pt") or [], rl.get("p1_pt") or []
                    if len(p0) == 2 and len(p1) == 2:
                        if _segment_intersects_bbox((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])), t_bb, shrink=0.25):
                            hits.append({
                                "rule_code": "TEXT_OR_HALO_REFLINE_OR_WHISKER_OCCLUSION",
                                "severity": "HIGH",
                                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                                "line": 1,
                                "file": fname,
                                "axes_index": ax_idx,
                                "kind": "halo_erases_refline",
                                "text": txt,
                                "ref_line_label": str(rl.get("label") or ""),
                                "detail": (
                                    f"Axes[{ax_idx}] opaque white-halo box {txt!r} erases reference line "
                                    f"{rl.get('label') or rl.get('linestyle') or '<ref>'}."
                                ),
                            })
                            matched_ref = True
                            break
                # (a2) Halo slicing dashed/dotted CI whiskers (solid already covered by TEXT_HALO_WHISKER_OCCLUSION, also catch here)
                for ws in whiskers:
                    if not _is_active_whisker_seg(ws, eb_spans):
                        continue
                    ls_w = str(ws.get("linestyle") or "-")
                    if matched_ref and ls_w == "-":
                        continue
                    p0, p1 = ws.get("p0_pt") or [], ws.get("p1_pt") or []
                    if len(p0) == 2 and len(p1) == 2:
                        if _segment_intersects_bbox((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])), t_bb, shrink=0.25):
                            hits.append({
                                "rule_code": "TEXT_OR_HALO_REFLINE_OR_WHISKER_OCCLUSION",
                                "severity": "HIGH",
                                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                                "line": 1,
                                "file": fname,
                                "axes_index": ax_idx,
                                "kind": "halo_erases_dashed_whisker" if ls_w != "-" else "halo_erases_whisker",
                                "text": txt,
                                "linestyle": ls_w,
                                "detail": (
                                    f"Axes[{ax_idx}] opaque white-halo box {txt!r} slices across "
                                    f"CI whisker (ls={ls_w!r})."
                                ),
                            })
                            break
            else:
                # (b) Unboxed dark/chromatic whisker piercing directly into dark/chromatic axes_text glyph bbox (>= 2.0 pt)
                t_col = str(tn.get("color_hex") or "#000000")
                if _hex_lum01(t_col) > 0.55:
                    continue
                for ws in whiskers:
                    if not _is_active_whisker_seg(ws, eb_spans):
                        continue
                    if float(ws.get("alpha", 1.0)) <= 0.15:
                        continue
                    w_col = str(ws.get("color_hex") or "#000000")
                    if w_col == "NONE" or _hex_lum01(w_col) > 0.45:
                        continue
                    p0, p1 = ws.get("p0_pt") or [], ws.get("p1_pt") or []
                    if len(p0) != 2 or len(p1) != 2:
                        continue
                    x0_w, y0_w = float(p0[0]), float(p0[1])
                    x1_w, y1_w = float(p1[0]), float(p1[1])
                    orient_w = str(ws.get("orientation") or "")
                    pierced = False
                    if orient_w == "v" or abs(x1_w - x0_w) <= 0.8:
                        xw = 0.5 * (x0_w + x1_w)
                        y_ov = min(max(y0_w, y1_w), by1) - max(min(y0_w, y1_w), by0)
                        if (bx0 + 0.5 <= xw <= bx1 - 0.5) and y_ov >= 2.0:
                            pierced = True
                    elif orient_w == "h" or abs(y1_w - y0_w) <= 0.8:
                        yw = 0.5 * (y0_w + y1_w)
                        x_ov = min(max(x0_w, x1_w), bx1) - max(min(x0_w, x1_w), bx0)
                        if (by0 + 0.5 <= yw <= by1 - 0.5) and x_ov >= 2.0:
                            pierced = True
                    if pierced:
                        hits.append({
                            "rule_code": "TEXT_OR_HALO_REFLINE_OR_WHISKER_OCCLUSION",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": ax_idx,
                            "kind": "unboxed_whisker_pierces_text",
                            "text": txt,
                            "whisker_color": w_col,
                            "detail": (
                                f"Axes[{ax_idx}] unboxed dark whisker ({w_col}) pierces directly through "
                                f"text glyph bbox {txt!r} (>= 2.0 pt overlap)."
                            ),
                        })
                        break
    return hits


@register_visual_rule(
    "LEGEND_HATCH_FILL_PARITY_MISMATCH",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag legend hatched swatches whose facecolor, edgecolor, or overlay cross disagrees with plotted hatched patches sharing the same hatch pattern.",
)
def check_legend_hatch_fill_parity_mismatch(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")

    def _norm_hx(val: Any) -> str:
        s = str(val or "").strip().upper()
        return "NONE" if s in ("", "NONE", "TRANSPARENT") else s

    def _norm_ht(val: Any) -> str:
        return "".join(sorted(set(str(val or "").strip())))

    all_plotted: List[Mapping[str, Any]] = []
    for ax in scene.get("axes") or []:
        all_plotted.extend(ax.get("hatched_patches") or [])

    plotted_by_hatch: Dict[str, List[Mapping[str, Any]]] = {}
    for hp in all_plotted:
        ht = _norm_ht(hp.get("hatch"))
        if ht:
            plotted_by_hatch.setdefault(ht, []).append(hp)

    sources: List[Tuple[int, List[Mapping[str, Any]]]] = []
    for ax in scene.get("axes") or []:
        if ax.get("legend_handles"):
            sources.append((int(ax.get("axes_index") or 0), list(ax["legend_handles"])))
    for fl in scene.get("figure_legends") or []:
        if fl.get("handles"):
            sources.append((-1, list(fl["handles"])))

    seen_keys: set[Tuple[int, str, str]] = set()
    if plotted_by_hatch:
        for ax_idx, handles in sources:
            for lh in handles:
                ht = _norm_ht(lh.get("hatch"))
                if not ht or ht not in plotted_by_hatch:
                    continue
                l_fc = _norm_hx(lh.get("facecolor_hex"))
                l_ec = _norm_hx(lh.get("edgecolor_hex"))
                l_cross = bool(lh.get("has_overlay_cross", False))
                p_list = plotted_by_hatch[ht]
                matched_fc_ec = any(
                    _norm_hx(pp.get("facecolor_hex")) == l_fc
                    and (_norm_hx(pp.get("edgecolor_hex")) == l_ec or l_ec == "NONE" or _norm_hx(pp.get("edgecolor_hex")) == "NONE")
                    for pp in p_list
                )
                if l_cross or not matched_fc_ec:
                    lbl = str(lh.get("label") or "").strip()
                    key = (ax_idx, lbl, ht)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    p0 = p_list[0]
                    hits.append({
                        "rule_code": "LEGEND_HATCH_FILL_PARITY_MISMATCH",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "label": lbl,
                        "hatch": str(lh.get("hatch") or ""),
                        "legend_facecolor_hex": l_fc,
                        "plotted_facecolor_hex": _norm_hx(p0.get("facecolor_hex")),
                        "legend_has_overlay_cross": l_cross,
                        "detail": (
                            f"Legend hatched swatch {lbl!r} (fc={l_fc}, ec={l_ec}, hatch={lh.get('hatch')!r}, cross={l_cross}) "
                            f"mismatches plotted hatch patch (fc={_norm_hx(p0.get('facecolor_hex'))}, ec={_norm_hx(p0.get('edgecolor_hex'))})."
                        ),
                    })

    # [v5.8.0 / V7 P1-2; v5.9.0 / V4 P2-8]: Reverse direction — check BOTH axes legends and figure_legends;
    # flag explicit marker shape ('h','^','D','s','v','*') with empty hatch='' when ANY matching
    # (marker, fc, ec) plotted data_artist_styles (incl. label=='') carries hatch AND no sibling
    # legend handle with the same (marker, fc, ec) accounts for that hatch (keeps intentional mixed-status legends clean!).
    _EXP_MK_HATCH = frozenset({"h", "^", "d", "s", "v", "*"})
    fig_das_all: List[Mapping[str, Any]] = []
    for ax in scene.get("axes") or []:
        fig_das_all.extend(ax.get("data_artist_styles") or [])
    rev_sources: List[Tuple[int, List[Mapping[str, Any]], List[Mapping[str, Any]]]] = []
    for ax in scene.get("axes") or []:
        ax_idx_r = int(ax.get("axes_index") or 0)
        if ax.get("legend_handles") and ax.get("data_artist_styles"):
            rev_sources.append((ax_idx_r, list(ax["legend_handles"]), list(ax["data_artist_styles"])))
    for fl in scene.get("figure_legends") or []:
        if fl.get("handles") and fig_das_all:
            rev_sources.append((-1, list(fl["handles"]), fig_das_all))
    for ax_idx, handles, das in rev_sources:
        declared_hatches_by_mfe: Dict[Tuple[str, str, str], set[str]] = {}
        for lh in handles:
            mk_d = str(lh.get("marker") or "").strip().lower()
            fc_d = _norm_hx(lh.get("facecolor_hex"))
            ec_d = _norm_hx(lh.get("edgecolor_hex"))
            ht_d = _norm_ht(lh.get("hatch"))
            if ht_d:
                declared_hatches_by_mfe.setdefault((mk_d, fc_d, ec_d), set()).add(ht_d)
        for lh in handles:
            ht_l = _norm_ht(lh.get("hatch"))
            mk_l = str(lh.get("marker") or "").strip().lower()
            if ht_l or mk_l not in _EXP_MK_HATCH:
                continue
            l_fc = _norm_hx(lh.get("facecolor_hex"))
            l_ec = _norm_hx(lh.get("edgecolor_hex"))
            same_mfe = [
                d for d in das
                if str(d.get("marker") or "").strip().lower() == mk_l
                and _norm_hx(d.get("facecolor_hex")) == l_fc
                and _norm_hx(d.get("edgecolor_hex")) == l_ec
            ]
            hatched_matches = [d for d in same_mfe if _norm_ht(d.get("hatch"))]
            if not hatched_matches:
                continue
            covered_ht = declared_hatches_by_mfe.get((mk_l, l_fc, l_ec), set())
            uncovered = [d for d in hatched_matches if _norm_ht(d.get("hatch")) not in covered_ht]
            if uncovered:
                lbl = str(lh.get("label") or "").strip()
                p_ht = str(uncovered[0].get("hatch") or "")
                key_r = (ax_idx, lbl, p_ht)
                if key_r in seen_keys:
                    continue
                seen_keys.add(key_r)
                hits.append({
                    "rule_code": "LEGEND_HATCH_FILL_PARITY_MISMATCH",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "label": lbl,
                    "marker": str(lh.get("marker") or ""),
                    "hatch": "",
                    "plotted_hatch": p_ht,
                    "mismatch_kind": "legend_missing_plotted_hatch",
                    "detail": (
                        f"Axes[{ax_idx}] legend handle {lbl!r} ('{lh.get('marker')}', fc={l_fc}, ec={l_ec}, hatch='') "
                        f"omits hatch {p_ht!r} carried by matching plotted artists."
                    ),
                })
    return hits


@register_visual_rule(
    "PANEL_SPINE_GUTTER_OVERFLOW",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag axes_text protruding > 1.0 pt past its own panel right spine into an adjacent sibling panel's inter-panel gutter.",
)
def check_panel_spine_gutter_overflow(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    axes = list(scene.get("axes") or [])
    if len(axes) < 2:
        return []
    for i, ax in enumerate(axes):
        abb = ax.get("axes_bbox_pt") or []
        if not _bbox_valid(abb):
            continue
        ax_idx = int(ax.get("axes_index") if ax.get("axes_index") is not None else i)
        ax_x0, ax_y0, ax_x1, ax_y1 = (float(v) for v in abb)
        ax_h = max(ax_y1 - ax_y0, 1.0)
        # Find right-hand sibling panels sharing >=20% vertical overlap
        right_sibs = []
        for j, sib in enumerate(axes):
            if i == j:
                continue
            sbb = sib.get("axes_bbox_pt") or []
            if not _bbox_valid(sbb):
                continue
            sx0, sy0, _sx1, sy1 = (float(v) for v in sbb)
            oy = min(ax_y1, sy1) - max(ax_y0, sy0)
            if oy >= 0.20 * min(ax_h, max(sy1 - sy0, 1.0)) and sx0 >= ax_x1 - 2.0:
                right_sibs.append((sx0, sib))
        if not right_sibs:
            continue
        for tn in ax.get("text_nodes") or []:
            if str(tn.get("role") or "") != "axes_text":
                continue
            tbb = tn.get("bbox_pt") or []
            if not _bbox_valid(tbb):
                continue
            over_pt = float(tbb[2]) - ax_x1
            if over_pt > 1.0:
                txt = str(tn.get("text") or "").strip()[:40]
                hits.append({
                    "rule_code": "PANEL_SPINE_GUTTER_OVERFLOW",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "text": txt,
                    "overflow_pt": round(over_pt, 2),
                    "detail": (
                        f"Axes[{ax_idx}] axes_text {txt!r} protrudes {over_pt:.2f} pt (> 1.0 pt) "
                        f"past right spine ({ax_x1:.2f} pt) into the sibling inter-panel gutter."
                    ),
                })
    return hits


_CLIP_FOOTNOTE_RE = re.compile(
    r"(†|‡|§)?\s*clip(?:ped)?\s*(?:(?:at|to)\s*)?(?:(±|\+/-)\s*(\d+(?:\.\d+)?)|\[\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\])",
    re.IGNORECASE,
)


@register_visual_rule(
    "PHANTOM_CLIP_FOOTNOTE_GLYPH",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag †/‡/§ clip±X or clip [lo, hi] annotations that either lack a footnote definition or claim clipping when zero plotted markers/bars/whiskers reach the stated clip bound.",
)
def check_phantom_clip_footnote_glyph(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    fig_txts = [str(ft.get("text") or "") for ft in (scene.get("figure_texts") or [])]
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        labels = [
            str(ax.get("xlabel") or ""),
            str(ax.get("ylabel") or ""),
            str(ax.get("title") or ""),
            *[str(tn.get("text") or "") for tn in (ax.get("text_nodes") or []) if tn.get("role") in ("xlabel", "ylabel", "title", "axes_text")],
        ]
        for lbl in labels:
            m = _CLIP_FOOTNOTE_RE.search(lbl)
            if not m:
                continue
            glyph = str(m.group(1) or "")
            if m.group(3) is not None:
                b_val = float(m.group(3))
                if b_val <= 0.0:
                    continue
                lo_bound, hi_bound = -b_val, b_val
                bound_desc = f"±{b_val:g}"
            else:
                lo_bound = float(m.group(4))
                hi_bound = float(m.group(5))
                if hi_bound <= lo_bound:
                    continue
                bound_desc = f"[{lo_bound:g}, {hi_bound:g}]"
            has_def = False
            if glyph:
                def_pat = re.compile(rf"(?:^|[;\s·|]){re.escape(glyph)}\s*(?:[:=]|[A-Za-z\u4e00-\u9fff]{{2,}})")
                has_def = any(def_pat.search(ft) for ft in fig_txts)

            def _hits_bound(val: float) -> bool:
                return val <= lo_bound + 0.05 or val >= hi_bound - 0.05

            # [P1-12 v6.0.0]: Check strictly on the clipped data axis (not categorical x-index matching a y-clip value!)
            axis_roles = [str(tn.get("role") or "") for tn in (ax.get("text_nodes") or []) if lbl in str(tn.get("text") or "")]
            if lbl == str(ax.get("xlabel") or "") or ("xlabel" in axis_roles and "ylabel" not in axis_roles):
                clip_axis = "x"
            elif lbl == str(ax.get("ylabel") or "") or ("ylabel" in axis_roles and "xlabel" not in axis_roles):
                clip_axis = "y"
            else:
                clip_axis = "both"
                m_ax_hint = re.search(r"(?:^|\b)(x|y)[\s_-]*(?:axis|val|limit|clip)", lbl, re.IGNORECASE)
                if m_ax_hint:
                    clip_axis = m_ax_hint.group(1).lower()

            reaches_bound = False
            for pt in ax.get("plotted_points") or []:
                xd = pt.get("x_data")
                yd = pt.get("y_data")
                hit_x = clip_axis in ("x", "both") and isinstance(xd, (int, float)) and _hits_bound(float(xd))
                hit_y = clip_axis in ("y", "both") and isinstance(yd, (int, float)) and _hits_bound(float(yd))
                if hit_x or hit_y:
                    reaches_bound = True
                    break
            if not reaches_bound:
                abb = ax.get("axes_bbox_pt") or []
                xlim = ax.get("xlim") or []
                ylim = ax.get("ylim") or []
                if _bbox_valid(abb) and len(xlim) == 2 and len(ylim) == 2:
                    dx = float(xlim[1]) - float(xlim[0])
                    dy = float(ylim[1]) - float(ylim[0])
                    aw = max(float(abb[2]) - float(abb[0]), 1.0)
                    ah = max(float(abb[3]) - float(abb[1]), 1.0)
                    for ws in ax.get("whisker_segments_pt") or []:
                        for pk in ("p0_pt", "p1_pt"):
                            pv = ws.get(pk) or []
                            if len(pv) == 2:
                                if clip_axis in ("x", "both") and abs(dx) > 1e-9:
                                    x_est = float(xlim[0]) + (float(pv[0]) - float(abb[0])) / aw * dx
                                    if _hits_bound(x_est):
                                        reaches_bound = True
                                        break
                                if clip_axis in ("y", "both") and abs(dy) > 1e-9:
                                    y_est = float(ylim[0]) + (float(pv[1]) - float(abb[1])) / ah * dy
                                    if _hits_bound(y_est):
                                        reaches_bound = True
                                        break
                        if reaches_bound:
                            break
                    if not reaches_bound:
                        for bar in ax.get("bars_pt") or []:
                            bbb = bar.get("bbox_pt") or []
                            if not _bbox_valid(bbb):
                                continue
                            if clip_axis in ("x", "both") and abs(dx) > 1e-9:
                                for bx in (float(bbb[0]), float(bbb[2])):
                                    x_est_b = float(xlim[0]) + (bx - float(abb[0])) / aw * dx
                                    if _hits_bound(x_est_b):
                                        reaches_bound = True
                                        break
                            if not reaches_bound and clip_axis in ("y", "both") and abs(dy) > 1e-9:
                                for by in (float(bbb[1]), float(bbb[3])):
                                    y_est_b = float(ylim[0]) + (by - float(abb[1])) / ah * dy
                                    if _hits_bound(y_est_b):
                                        reaches_bound = True
                                        break
                            if reaches_bound:
                                break
            if (glyph and not has_def) or (not reaches_bound):
                reasons = []
                if glyph and not has_def:
                    reasons.append(f"glyph {glyph!r} undefined in footer")
                if not reaches_bound:
                    reasons.append(f"zero plotted points/bars/whiskers reach {bound_desc}")
                hits.append({
                    "rule_code": "PHANTOM_CLIP_FOOTNOTE_GLYPH",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "glyph": glyph,
                    "clip_bound": [lo_bound, hi_bound] if m.group(4) is not None else hi_bound,
                    "label": lbl[:80],
                    "detail": f"Axes[{ax_idx}] clip annotation {lbl!r} is unsubstantiated ({'; '.join(reasons)}).",
                })
                break
    return hits


_BROKEN_AXIS_DISCLOSE_RE = re.compile(r"\b(?:expanded|rescaled|zoomed?|scale\s*(?:break|jump|change)|broken\s*axis|axis\s*break)\b", re.IGNORECASE)


@register_visual_rule(
    "BROKEN_AXIS_UNDISCLOSED_SCALE_DISTORTION",
    tier="TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT",
    stage="scene_graph",
    description="Flag adjacent split-axis pairs (same y span, gap < 15 pt, non-overlapping xlim) whose pt/data_unit ratio differs by > 2.0x without explicit scale/expanded disclosure.",
)
def check_broken_axis_undisclosed_scale_distortion(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    axes = list(scene.get("axes") or [])
    if len(axes) < 2:
        return []
    text_blob = " ".join(str(ft.get("text") or "") for ft in (scene.get("figure_texts") or []))
    for i in range(len(axes)):
        a = axes[i]
        abb = a.get("axes_bbox_pt") or []
        axlim = a.get("xlim") or []
        if not _bbox_valid(abb) or len(axlim) != 2:
            continue
        if str(a.get("xscale") or "linear").lower() != "linear":
            continue
        ax0, ay0, ax1, ay1 = (float(v) for v in abb)
        aspan = abs(float(axlim[1]) - float(axlim[0]))
        if aspan <= 1e-9 or (ax1 - ax0) <= 5.0:
            continue
        aratio = (ax1 - ax0) / aspan
        for j in range(i + 1, len(axes)):
            b = axes[j]
            bbb = b.get("axes_bbox_pt") or []
            bxlim = b.get("xlim") or []
            if not _bbox_valid(bbb) or len(bxlim) != 2:
                continue
            if str(b.get("xscale") or "linear").lower() != "linear":
                continue
            bx0, by0, bx1, by1 = (float(v) for v in bbb)
            if abs(by0 - ay0) > 4.0 or abs(by1 - ay1) > 4.0:
                continue
            left_x1, right_x0 = (ax1, bx0) if ax1 <= bx0 + 2.0 else (bx1, ax0)
            gap = right_x0 - left_x1
            if not (-2.0 <= gap < 15.0):
                continue
            # Check non-overlapping xlim ranges
            alo, ahi = min(float(axlim[0]), float(axlim[1])), max(float(axlim[0]), float(axlim[1]))
            blo, bhi = min(float(bxlim[0]), float(bxlim[1])), max(float(bxlim[0]), float(bxlim[1]))
            if min(ahi, bhi) > max(alo, blo) + 1e-6:
                continue
            bspan = abs(bhi - blo)
            if bspan <= 1e-9 or (bx1 - bx0) <= 5.0:
                continue
            bratio = (bx1 - bx0) / bspan
            jump = max(aratio, bratio) / max(min(aratio, bratio), 1e-9)
            if jump <= 2.0:
                continue
            local_txt = " ".join([
                text_blob,
                str(a.get("title") or ""), str(a.get("xlabel") or ""),
                str(b.get("title") or ""), str(b.get("xlabel") or ""),
                *[str(tn.get("text") or "") for tn in (a.get("text_nodes") or []) if tn.get("role") == "axes_text"],
                *[str(tn.get("text") or "") for tn in (b.get("text_nodes") or []) if tn.get("role") == "axes_text"],
            ])
            if _BROKEN_AXIS_DISCLOSE_RE.search(local_txt):
                continue
            is_high = jump > 2.5
            hits.append({
                "rule_code": "BROKEN_AXIS_UNDISCLOSED_SCALE_DISTORTION",
                "severity": "HIGH" if is_high else "WARNING",
                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN" if is_high else "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT",
                "line": 1,
                "file": fname,
                "axes_pair": [int(a.get("axes_index") or i), int(b.get("axes_index") or j)],
                "scale_ratio_jump": round(jump, 2),
                "gap_pt": round(gap, 2),
                "detail": (
                    f"Split-axis pair Axes[{a.get('axes_index', i)}]/[{b.get('axes_index', j)}] "
                    f"(gap={gap:.1f} pt) changes pt/unit scale by {jump:.2f}× (> 2.0×) without "
                    "'expanded'/'scale' disclosure."
                ),
            })
    return hits


@register_visual_rule(
    "LEADER_ENDPOINT_TEXT_CENTER_COLLISION",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag annotation arrows or leader line segments whose path enters the inner 60% core of an unboxed text label bbox.",
)
def check_leader_endpoint_text_center_collision(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        segs: List[Tuple[Tuple[float, float], Tuple[float, float], str]] = []
        for ls in ax.get("leader_line_segments") or []:
            p0 = ls.get("p0_pt") or []
            p1 = ls.get("p1_pt") or []
            if len(p0) == 2 and len(p1) == 2:
                segs.append(((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])), str(ls.get("label") or "")))
        for ar in ax.get("annotation_arrows_pt") or []:
            p0 = ar.get("tail_pt") or []
            p1 = ar.get("head_pt") or []
            if len(p0) == 2 and len(p1) == 2:
                segs.append(((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])), str(ar.get("text") or "")))
        if not segs:
            continue
        unboxed_texts = [
            tn for tn in (ax.get("text_nodes") or [])
            if str(tn.get("role") or "") == "axes_text"
            and not bool(tn.get("has_bbox"))
            and not bool(tn.get("has_opaque_box"))
            and _bbox_valid(tn.get("bbox_pt") or [])
        ]
        seen_pairs: set[Tuple[int, str]] = set()
        for p0, p1, seg_lbl in segs:
            for tn in unboxed_texts:
                tbb = [float(v) for v in tn["bbox_pt"]]
                w_t = tbb[2] - tbb[0]
                h_t = tbb[3] - tbb[1]
                core_bb = [tbb[0] + 0.20 * w_t, tbb[1] + 0.20 * h_t, tbb[2] - 0.20 * w_t, tbb[3] - 0.20 * h_t]
                if _segment_intersects_bbox(p0, p1, core_bb):
                    txt = str(tn.get("text") or "").strip()[:40]
                    key = (ax_idx, txt)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    hits.append({
                        "rule_code": "LEADER_ENDPOINT_TEXT_CENTER_COLLISION",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "text": txt,
                        "leader_label": seg_lbl[:40],
                        "detail": (
                            f"Axes[{ax_idx}] leader/arrow segment ({seg_lbl!r}) enters the inner 60% core "
                            f"of unboxed label {txt!r} instead of terminating at its outer margin."
                        ),
                    })
    return hits


def _is_discrete_axis_values(vals: List[float]) -> bool:
    uniq = sorted({round(v, 3) for v in vals if math.isfinite(v)})
    if len(uniq) < 1:
        return False
    # Reused categorical positions (e.g. rank 1, 2 with multiple series points per position)
    if len(uniq) <= 4 and len(vals) > len(uniq):
        return True
    # Uniformly spaced discrete comparative rows (e.g. step 0.22 across subgroup blocks)
    if 2 <= len(uniq) <= 12:
        diffs = [round(uniq[k + 1] - uniq[k], 3) for k in range(len(uniq) - 1) if uniq[k + 1] - uniq[k] > 1e-4]
        if diffs:
            counts: Dict[float, int] = {}
            for d in diffs:
                matched = False
                for dk in counts:
                    if abs(d - dk) <= 0.02 * max(abs(dk), 1.0):
                        counts[dk] += 1
                        matched = True
                        break
                if not matched:
                    counts[d] = 1
            if max(counts.values()) >= max(2, int(math.ceil(0.60 * len(diffs)))):
                return True
    return False


def _is_flat_horiz_triangle(mk: str) -> bool:
    return str(mk or "").strip() in ("v", "^")


def _point_in_poly_2d(px: float, py: float, verts: Sequence[Sequence[float]]) -> bool:
    inside = False
    n = len(verts)
    j = n - 1
    for i in range(n):
        xi, yi = float(verts[i][0]), float(verts[i][1])
        xj, yj = float(verts[j][0]), float(verts[j][1])
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _point_to_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _signed_point_to_poly_dist(px: float, py: float, verts: Sequence[Sequence[float]]) -> float:
    if len(verts) < 3:
        return 1e9
    n = len(verts)
    md = min(
        _point_to_seg_dist(px, py, float(verts[i][0]), float(verts[i][1]), float(verts[(i + 1) % n][0]), float(verts[(i + 1) % n][1]))
        for i in range(n)
    )
    return -md if _point_in_poly_2d(px, py, verts) else md


def _parse_svg_stroke_width(style_s: str) -> float:
    m = re.search(r"stroke-width\s*:\s*([0-9.]+)", str(style_s or ""))
    if not m:
        return 0.0
    try:
        return float(m.group(1))
    except ValueError:
        return 0.0


def _load_svg_axes_diamonds_and_lws(svg_path: str, ax_idx: int, ax_bb_pt: Sequence[float]) -> Tuple[List[Dict[str, Any]], List[Tuple[float, float, float]]]:
    """Fallback for scene_graphs emitted prior to diamond_patches_pt export."""
    if not svg_path:
        return [], []
    from pathlib import Path
    import xml.etree.ElementTree as ET

    sp = Path(svg_path)
    if not sp.is_file():
        return [], []
    try:
        root = ET.fromstring(sp.read_bytes())
    except (OSError, ET.ParseError):
        return [], []
    h_raw = str(root.attrib.get("height") or "").replace("pt", "").strip()
    vb = str(root.attrib.get("viewBox") or "").split()
    try:
        h_pt = float(h_raw) if h_raw else (float(vb[3]) if len(vb) == 4 else 0.0)
    except ValueError:
        h_pt = 0.0
    if h_pt <= 0.0:
        return [], []
    ax_gid = f"axes_{ax_idx + 1}"
    ax_w = float(ax_bb_pt[2]) - float(ax_bb_pt[0]) if _bbox_valid(ax_bb_pt) else 0.0
    ax_h = float(ax_bb_pt[3]) - float(ax_bb_pt[1]) if _bbox_valid(ax_bb_pt) else 0.0
    diamonds: List[Dict[str, Any]] = []
    marker_lws: List[Tuple[float, float, float]] = []
    for el in root.iter():
        if not el.tag.endswith("g") or str(el.attrib.get("id") or "") != ax_gid:
            continue
        for ch in el.iter():
            tag = ch.tag.split("}", 1)[-1]
            if tag == "path":
                d_s = ch.attrib.get("d") or ""
                if "C" in d_s or "c" in d_s:
                    continue
                pts = [(float(x), h_pt - float(y)) for x, y in re.findall(r"[ML]\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)", d_s)]
                if len(pts) >= 5 and abs(pts[0][0] - pts[-1][0]) < 1e-4 and abs(pts[0][1] - pts[-1][1]) < 1e-4:
                    pts = pts[:-1]
                if len(pts) != 4:
                    continue
                xs_d = [p[0] for p in pts]
                ys_d = [p[1] for p in pts]
                w_d = max(xs_d) - min(xs_d)
                h_d = max(ys_d) - min(ys_d)
                if w_d <= 0.8 or h_d <= 0.8:
                    continue
                if ax_w > 0 and ax_h > 0 and w_d >= 0.85 * ax_w and h_d >= 0.85 * ax_h:
                    continue
                mx_d = 0.5 * (max(xs_d) + min(xs_d))
                my_d = 0.5 * (max(ys_d) + min(ys_d))
                nv_d = sum(1 for x, y in pts if abs(x - mx_d) < 0.15 * w_d and abs(y - my_d) > 0.35 * h_d)
                nh_d = sum(1 for x, y in pts if abs(y - my_d) < 0.15 * h_d and abs(x - mx_d) > 0.35 * w_d)
                if nv_d == 2 and nh_d == 2:
                    lw_d = _parse_svg_stroke_width(ch.attrib.get("style") or "")
                    diamonds.append({
                        "vertices_pt": [[round(x, 3), round(y, 3)] for x, y in pts],
                        "bbox_pt": [round(min(xs_d), 3), round(min(ys_d), 3), round(max(xs_d), 3), round(max(ys_d), 3)],
                        "linewidth_pt": round(lw_d, 3),
                        "source": "svg_fallback",
                    })
            elif tag == "use":
                try:
                    ux = float(ch.attrib.get("x") or 0.0)
                    uy = h_pt - float(ch.attrib.get("y") or 0.0)
                except ValueError:
                    continue
                lw_u = _parse_svg_stroke_width(ch.attrib.get("style") or "")
                if lw_u > 0.0:
                    marker_lws.append((ux, uy, lw_u))
        break
    return diamonds, marker_lws


def _lookup_marker_lw(px: float, py: float, pt_obj: Mapping[str, Any], svg_lws: Sequence[Tuple[float, float, float]]) -> float:
    raw = pt_obj.get("linewidth_pt")
    if isinstance(raw, (int, float)) and float(raw) > 0.0:
        return float(raw)
    best_lw = 0.0
    best_d = 0.8
    for ux, uy, lw_u in svg_lws:
        d = math.hypot(ux - px, uy - py)
        if d < best_d:
            best_d = d
            best_lw = lw_u
    return best_lw if best_lw > 0.0 else 0.6


_CI_BRACKET_TEXT_RE = re.compile(r"\[\s*[+−\-]?\d+(?:\.\d+)?\s*,\s*[+−\-]?\d+(?:\.\d+)?\s*\]")


@register_visual_rule(
    "CI_WHISKER_BURIED_UNDER_MARKER",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="On forest/errorbar panels, flag horizontal CI whiskers whose total span <= marker diameter (2*r_pt, 0 pt visible protrusion) with no numeric CI bracket [lo, hi] on the same row.",
)
def check_ci_whisker_buried_under_marker(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        pts = [
            p for p in (ax.get("plotted_points") or [])
            if not p.get("from_curve") and isinstance(p.get("r_pt"), (int, float)) and float(p["r_pt"]) > 0.2
        ]
        eb_spans = _collect_errorbar_spans(ax)
        h_ws = [
            w for w in (ax.get("whisker_segments_pt") or [])
            if _is_active_whisker_seg(w, eb_spans)
            and str(w.get("orientation") or "") == "h"
            and isinstance(w.get("p0_pt"), (list, tuple)) and len(w["p0_pt"]) == 2
            and isinstance(w.get("p1_pt"), (list, tuple)) and len(w["p1_pt"]) == 2
        ]
        if not pts or not h_ws:
            continue
        t_nodes = list(ax.get("text_nodes") or [])
        seen_rows: set[Tuple[int, int]] = set()
        for p in pts:
            px, py, r_pt = float(p["x_pt"]), float(p["y_pt"]), float(p["r_pt"])
            diam_pt = 2.0 * r_pt
            for w in h_ws:
                wx0 = min(float(w["p0_pt"][0]), float(w["p1_pt"][0]))
                wx1 = max(float(w["p0_pt"][0]), float(w["p1_pt"][0]))
                wy = 0.5 * (float(w["p0_pt"][1]) + float(w["p1_pt"][1]))
                span = wx1 - wx0
                if span < 0.2 or abs(wy - py) > 0.8:
                    continue
                if not (wx0 - 0.5 <= px <= wx1 + 0.5):
                    continue
                if span <= diam_pt + 1e-6:
                    has_row_bracket = False
                    for tn in t_nodes:
                        bb = tn.get("bbox_pt") or []
                        if not _bbox_valid(bb):
                            continue
                        ty_c = 0.5 * (float(bb[1]) + float(bb[3]))
                        if abs(ty_c - py) <= 4.5 and _CI_BRACKET_TEXT_RE.search(str(tn.get("text") or "")):
                            has_row_bracket = True
                            break
                    if not has_row_bracket:
                        rk = (ax_idx, int(round(py * 2)))
                        if rk in seen_rows:
                            continue
                        seen_rows.add(rk)
                        hits.append({
                            "rule_code": "CI_WHISKER_BURIED_UNDER_MARKER",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": ax_idx,
                            "whisker_span_pt": round(span, 2),
                            "marker_diameter_pt": round(diam_pt, 2),
                            "y_pt": round(py, 2),
                            "detail": (
                                f"Axes[{ax_idx}] horizontal CI whisker at y={py:.2f} pt spans {span:.2f} pt "
                                f"<= marker diameter {diam_pt:.2f} pt (0 pt visible protrusion) with no numeric [lo, hi] label."
                            ),
                        })
    return hits


@register_visual_rule(
    "MARKER_APEX_OVERLAP",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="On discrete comparative/forest or small labeled scatter panels (<=16 pts), flag marker-vs-diamond overlaps (<0 pt), distinct-series marker near-welds (<0.15 pt), and overlapping labeled bubbles (<0 pt).",
)
def check_marker_apex_overlap(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    svg_path = str(scene.get("_svg_path") or "")
    for ax in scene.get("axes") or []:
        arch = str(ax.get("chart_archetype") or "").strip().lower()
        if arch in ("heatmap_or_bubble", "umap_or_embedding"):
            continue
        ax_idx = int(ax.get("axes_index") or 0)
        ax_bb = ax.get("axes_bbox_pt") or []
        pts = [
            p for p in (ax.get("plotted_points") or [])
            if not p.get("from_curve") and isinstance(p.get("r_pt"), (int, float)) and float(p["r_pt"]) > 0.2
        ]
        if len(pts) < 2 or len(pts) > 40:
            continue
        by_series: Dict[str, List[Mapping[str, Any]]] = {}
        for p in pts:
            sk = str(p.get("style_key") or f"{p.get('marker')}|{p.get('facecolor_hex')}|{p.get('edgecolor_hex')}")
            by_series.setdefault(sk, []).append(p)
        if any(len(v) > 40 for v in by_series.values()):
            continue
        xs = [float(p["x_data"]) for p in pts if isinstance(p.get("x_data"), (int, float))]
        ys = [float(p["y_data"]) for p in pts if isinstance(p.get("y_data"), (int, float))]
        is_discrete_comp = (
            arch == "horizontal_forest_or_lollipop"
            or _is_discrete_axis_values(xs)
            or _is_discrete_axis_values(ys)
        )
        # Small labeled scatter panel detection (<= 16 points with per-point labels or >= 50% axes_text labels)
        n_explicit_lbl = sum(1 for p in pts if str(p.get("label") or "").strip() and not str(p.get("label") or "").startswith("_"))
        n_ax_lbl = sum(
            1 for tn in (ax.get("text_nodes") or [])
            if str(tn.get("role") or "") == "axes_text" and str(tn.get("text") or "").strip()
        )
        is_small_labeled_scatter = (
            len(pts) <= 16
            and (n_explicit_lbl >= max(2, int(math.ceil(0.5 * len(pts)))) or n_ax_lbl >= max(3, int(math.ceil(0.5 * len(pts)))))
        )
        if not (is_discrete_comp or is_small_labeled_scatter):
            continue

        diamonds = list(ax.get("diamond_patches_pt") or [])
        svg_lws: List[Tuple[float, float, float]] = []
        if not diamonds or svg_path:
            svg_diamonds, svg_lws = _load_svg_axes_diamonds_and_lws(svg_path, ax_idx, ax_bb)
            if not diamonds:
                diamonds = svg_diamonds

        emitted = 0
        # (a) Marker vs REML / summary diamond patch overlaps (< 0.0 pt clearance)
        for p in pts:
            if emitted >= 8:
                break
            px, py, rp = float(p["x_pt"]), float(p["y_pt"]), float(p["r_pt"])
            pt_lw = _lookup_marker_lw(px, py, p, svg_lws)
            for dm in diamonds:
                verts = dm.get("vertices_pt") or []
                if len(verts) < 3:
                    continue
                d_lw = float(dm.get("linewidth_pt") or 0.0)
                s_dist = _signed_point_to_poly_dist(px, py, verts)
                clearance = s_dist - (rp + 0.5 * pt_lw + 0.5 * d_lw)
                if clearance < 0.0:
                    hits.append({
                        "rule_code": "MARKER_APEX_OVERLAP",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "kind": "marker_diamond_overlap",
                        "clearance_pt": round(clearance, 3),
                        "marker": f"{p.get('marker')}({p.get('edgecolor_hex')})",
                        "detail": (
                            f"Axes[{ax_idx}] marker {p.get('marker')} ({p.get('edgecolor_hex')}) overlaps "
                            f"diamond patch with clearance {clearance:.3f} pt (< 0.0 pt)."
                        ),
                    })
                    emitted += 1
                    break

        # (b) Distinct-series marker near-welds (< 0.15 pt) on discrete comparative panels &
        # (c) Overlapping labeled bubbles (< 0.0 pt) on small labeled scatter panels (<= 16 pts)
        for i in range(len(pts)):
            if emitted >= 8:
                break
            pi = pts[i]
            ski = str(pi.get("style_key") or f"{pi.get('marker')}|{pi.get('facecolor_hex')}|{pi.get('edgecolor_hex')}")
            xi, yi, ri = float(pi["x_pt"]), float(pi["y_pt"]), float(pi["r_pt"])
            mki = str(pi.get("marker") or "")
            lwi = _lookup_marker_lw(xi, yi, pi, svg_lws) if is_discrete_comp else 0.0
            for j in range(i + 1, len(pts)):
                pj = pts[j]
                skj = str(pj.get("style_key") or f"{pj.get('marker')}|{pj.get('facecolor_hex')}|{pj.get('edgecolor_hex')}")
                xj, yj, rj = float(pj["x_pt"]), float(pj["y_pt"]), float(pj["r_pt"])
                mkj = str(pj.get("marker") or "")
                lwj = _lookup_marker_lw(xj, yj, pj, svg_lws) if is_discrete_comp else 0.0
                # Distinct series if style_key differs OR distinct stroked vs unstroked series (e.g. PD-1 vs GSE202069)
                is_distinct_series = (ski != skj) or (abs(lwi - lwj) > 0.15)
                if not is_distinct_series and not is_small_labeled_scatter:
                    continue
                dist = math.hypot(xi - xj, yi - yj)
                if is_discrete_comp and is_distinct_series:
                    stroke_pad = 0.5 * (lwi + lwj)
                    rad_clr = dist - (ri + rj)
                    # Flat-top/apex triangle pairs stacked vertically collide across dx <= max(ri, rj)
                    tri_clr = rad_clr
                    if _is_flat_horiz_triangle(mki) and _is_flat_horiz_triangle(mkj) and abs(xi - xj) <= max(ri, rj):
                        tri_clr = abs(yi - yj) - (ri + rj + stroke_pad)
                    eff_clr = min(rad_clr, tri_clr)
                    if eff_clr < 0.15:
                        hits.append({
                            "rule_code": "MARKER_APEX_OVERLAP",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": ax_idx,
                            "kind": "marker_near_weld" if eff_clr >= -0.1 else "marker_overlap",
                            "distance_pt": round(dist, 3),
                            "clearance_pt": round(eff_clr, 3),
                            "markers": [f"{mki}({pi.get('edgecolor_hex')})", f"{mkj}({pj.get('edgecolor_hex')})"],
                            "detail": (
                                f"Axes[{ax_idx}] distinct markers {mki} ({pi.get('edgecolor_hex')}) and "
                                f"{mkj} ({pj.get('edgecolor_hex')}) collide/near-weld with clearance {eff_clr:.3f} pt "
                                f"(< 0.15 pt; center_dist={dist:.2f} pt)."
                            ),
                        })
                        emitted += 1
                        if emitted >= 8:
                            break
                elif is_small_labeled_scatter:
                    clearance = dist - (ri + rj)
                    if clearance < 0.0:
                        hits.append({
                            "rule_code": "MARKER_APEX_OVERLAP",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": ax_idx,
                            "kind": "labeled_bubble_overlap",
                            "distance_pt": round(dist, 3),
                            "clearance_pt": round(clearance, 3),
                            "markers": [f"{mki}({pi.get('edgecolor_hex')})", f"{mkj}({pj.get('edgecolor_hex')})"],
                            "detail": (
                                f"Axes[{ax_idx}] labeled scatter bubbles overlap with clearance {clearance:.2f} pt "
                                f"(center_dist={dist:.2f} pt < r1+r2={ri + rj:.2f} pt)."
                            ),
                        })
                        emitted += 1
                        if emitted >= 8:
                            break
    return hits


@register_visual_rule(
    "INTRA_AXES_TEXT_SPINE_COLLISION",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag internal axes_text annotations whose y center sits inside the data panel and whose left edge crosses the visible left y-spine by > 0.5 pt.",
)
def check_intra_axes_text_spine_collision(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for i, ax in enumerate(scene.get("axes") or []):
        ax_idx = int(ax.get("axes_index") if ax.get("axes_index") is not None else i)
        ax_bb = ax.get("axes_bbox_pt") or []
        if not _bbox_valid(ax_bb):
            continue
        raw_vis = ax.get("visible_spines")
        if isinstance(raw_vis, list) and "left" not in {str(s).lower() for s in raw_vis}:
            continue
        left_x = float(ax_bb[0])
        y_lo, y_hi = float(ax_bb[1]), float(ax_bb[3])
        for tn in ax.get("text_nodes") or []:
            if str(tn.get("role") or "") != "axes_text":
                continue
            txt = str(tn.get("text") or "").strip()
            t_bb = tn.get("bbox_pt") or []
            if not txt or not _bbox_valid(t_bb):
                continue
            yc = 0.5 * (float(t_bb[1]) + float(t_bb[3]))
            if y_lo <= yc <= y_hi and float(t_bb[0]) < left_x - 0.5 and float(t_bb[2]) > left_x + 1.0:
                spill = left_x - float(t_bb[0])
                hits.append({
                    "rule_code": "INTRA_AXES_TEXT_SPINE_COLLISION",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "spill_pt": round(spill, 3),
                    "spine_x_pt": round(left_x, 2),
                    "text": txt[:60],
                    "bbox_pt": list(t_bb),
                    "detail": (
                        f"Axes[{ax_idx}] axes_text {txt[:40]!r} straddles the left visible spine "
                        f"(x_min={float(t_bb[0]):.2f} pt < spine={left_x:.2f} pt by {spill:.2f} pt > 0.5 pt)."
                    ),
                })
    return hits


@register_visual_rule(
    "TEXT_OVERHANG_PAST_FIGURE_RULE",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag non-rotated, non-tick text extending > 3.0 pt past horizontal framing divider rules spanning > 75% of figure width.",
)
def check_text_overhang_past_figure_rule(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    fsize = scene.get("figure_size_in") or []
    scale = float(scene.get("scale_factor") or 1.0)
    fig_w_pt = float(fsize[0]) * 72.0 * scale if len(fsize) == 2 else 720.0
    horiz_rule_xmax: List[float] = []
    for ln in scene.get("figure_lines") or []:
        if not isinstance(ln, Mapping):
            continue
        p0 = ln.get("p0_pt")
        p1 = ln.get("p1_pt")
        if isinstance(p0, (list, tuple)) and isinstance(p1, (list, tuple)) and len(p0) == 2 and len(p1) == 2:
            if abs(float(p1[1]) - float(p0[1])) < 2.0 and abs(float(p1[0]) - float(p0[0])) > 0.75 * fig_w_pt:
                horiz_rule_xmax.append(max(float(p0[0]), float(p1[0])))
        elif all(k in ln for k in ("x0_pt", "x1_pt", "y0_pt", "y1_pt")):
            if abs(float(ln["y1_pt"]) - float(ln["y0_pt"])) < 2.0 and abs(float(ln["x1_pt"]) - float(ln["x0_pt"])) > 0.75 * fig_w_pt:
                horiz_rule_xmax.append(max(float(ln["x0_pt"]), float(ln["x1_pt"])))
    if not horiz_rule_xmax:
        return hits
    rule_x_max = max(horiz_rule_xmax)
    tick_roles = {"xticklabel", "yticklabel"}

    def _scan_node(node: Mapping[str, Any], scope: str, ax_idx: int) -> None:
        role = str(node.get("role") or "")
        if role in tick_roles:
            return
        raw_rot = node.get("rotation")
        rot_val = 0.0
        if isinstance(raw_rot, (int, float)) and not isinstance(raw_rot, bool):
            rot_val = float(raw_rot)
        elif isinstance(raw_rot, str):
            r_low = raw_rot.strip().lower()
            if r_low == "vertical":
                rot_val = 90.0
            elif r_low in ("", "horizontal", "none"):
                rot_val = 0.0
            else:
                try:
                    rot_val = float(r_low)
                except ValueError:
                    rot_val = 0.0
        if abs(rot_val) >= 5.0:
            return
        txt = str(node.get("text") or "").strip()
        t_bb = node.get("bbox_pt") or []
        if not txt or not _bbox_valid(t_bb):
            return
        if float(t_bb[2]) > rule_x_max + 3.0:
            overhang = float(t_bb[2]) - rule_x_max
            hits.append({
                "rule_code": "TEXT_OVERHANG_PAST_FIGURE_RULE",
                "severity": "HIGH",
                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                "line": 1,
                "file": fname,
                "axes_index": ax_idx,
                "scope": scope,
                "role": role,
                "overhang_pt": round(overhang, 2),
                "rule_x_max_pt": round(rule_x_max, 2),
                "text": txt[:60],
                "bbox_pt": list(t_bb),
                "detail": (
                    f"{scope} {role or 'text'} {txt[:40]!r} right edge ({float(t_bb[2]):.2f} pt) overhangs "
                    f"framing rule ({rule_x_max:.2f} pt) by +{overhang:.2f} pt (> 3.0 pt)."
                ),
            })

    for ft in scene.get("figure_texts") or []:
        if isinstance(ft, Mapping):
            _scan_node(ft, "figure", -1)
    for i, ax in enumerate(scene.get("axes") or []):
        ax_idx = int(ax.get("axes_index") if ax.get("axes_index") is not None else i)
        for tn in ax.get("text_nodes") or []:
            if isinstance(tn, Mapping):
                _scan_node(tn, f"Axes[{ax_idx}]", ax_idx)
    return hits


@register_visual_rule(
    "COLLINEAR_LEADER_INFLATES_ERRORBAR",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag collinear vertical segments overlapping a whisker/errorbar at the same x (<= 1.0 pt) and opaque non-empty stroke color that extend > 2.0 pt past the longer whisker endpoint, or enclosing collinear leader segments.",
)
def check_collinear_leader_inflates_errorbar(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    _leader_roles = frozenset({"leader", "leader_line", "callout_leader"})
    for i, ax in enumerate(scene.get("axes") or []):
        ax_idx = int(ax.get("axes_index") if ax.get("axes_index") is not None else i)
        vsegs: List[Tuple[float, float, float, str, str, bool]] = []
        seen_seg_keys: set[Tuple[float, float, float, str, bool]] = set()
        raw_sources = list(ax.get("whisker_segments_pt") or [])
        for ld_seg in ax.get("leader_line_segments") or []:
            if not isinstance(ld_seg, Mapping):
                continue
            ld_is_ldr = bool(ld_seg.get("is_leader")) or (
                str(ld_seg.get("role") or ld_seg.get("kind") or "").strip().lower() in _leader_roles
            )
            if ld_is_ldr:
                raw_sources.append(ld_seg)
        for ws in raw_sources:
            if not isinstance(ws, Mapping):
                continue
            # [V4 P1-4 v5.9.0]: Skip transparent (alpha <= 0.05) and colorless segments.
            raw_alpha = ws.get("alpha")
            if isinstance(raw_alpha, (int, float)) and not isinstance(raw_alpha, bool) and float(raw_alpha) <= 0.05:
                continue
            col_s = str(ws.get("color_hex") or "").strip().upper()
            if col_s in ("", "NONE", "TRANSPARENT"):
                continue
            p0 = ws.get("p0_pt")
            p1 = ws.get("p1_pt")
            if isinstance(p0, (list, tuple)) and isinstance(p1, (list, tuple)) and len(p0) == 2 and len(p1) == 2:
                x0, y0 = float(p0[0]), float(p0[1])
                x1, y1 = float(p1[0]), float(p1[1])
            elif all(k in ws for k in ("x0_pt", "x1_pt", "y0_pt", "y1_pt")):
                x0, y0 = float(ws["x0_pt"]), float(ws["y0_pt"])
                x1, y1 = float(ws["x1_pt"]), float(ws["y1_pt"])
            else:
                continue
            is_ldr = bool(ws.get("is_leader")) or (
                str(ws.get("role") or ws.get("kind") or "").strip().lower() in _leader_roles
            )
            if abs(x1 - x0) <= 0.5 and abs(y1 - y0) > 0.5:
                xm = round(0.5 * (x0 + x1), 2)
                ym0, ym1 = round(min(y0, y1), 2), round(max(y0, y1), 2)
                skey = (xm, ym0, ym1, col_s, is_ldr)
                if skey in seen_seg_keys:
                    continue
                seen_seg_keys.add(skey)
                vsegs.append((
                    0.5 * (x0 + x1),
                    min(y0, y1),
                    max(y0, y1),
                    col_s,
                    str(ws.get("label") or ""),
                    is_ldr,
                ))
        seen_pairs: set[Tuple[int, int]] = set()
        for a_i in range(len(vsegs)):
            ax_x, ay0, ay1, acol, albl, a_ldr = vsegs[a_i]
            for b_i in range(a_i + 1, len(vsegs)):
                bx_x, by0, by1, bcol, blbl, b_ldr = vsegs[b_i]
                if abs(ax_x - bx_x) > 1.0 or acol != bcol:
                    continue
                if min(ay1, by1) <= max(ay0, by0):
                    continue
                len_a, len_b = ay1 - ay0, by1 - by0
                if len_a >= len_b:
                    lng0, lng1, sh0, sh1, lng_ldr, sh_ldr = ay0, ay1, by0, by1, a_ldr, b_ldr
                else:
                    lng0, lng1, sh0, sh1, lng_ldr, sh_ldr = by0, by1, ay0, ay1, b_ldr, a_ldr
                prot_lo = lng0 - sh0
                prot_hi = sh1 - lng1
                protrusion = max(prot_lo, prot_hi)
                # [V4 P1-4 v5.9.0]: Also catch longer enclosing collinear leader (leader role enclosing non-leader whisker by > 2.0 pt)
                enclose_lo = sh0 - lng0
                enclose_hi = lng1 - sh1
                is_enclosing_leader = (
                    lng_ldr and not sh_ldr and max(enclose_lo, enclose_hi) > 2.0
                )
                if (protrusion > 2.0 or is_enclosing_leader) and (a_i, b_i) not in seen_pairs:
                    seen_pairs.add((a_i, b_i))
                    if protrusion > 2.0:
                        eff_ext = protrusion
                        signed_ext = -prot_lo if prot_lo >= prot_hi else prot_hi
                        kind_s = "partial_overlap_protrusion"
                    else:
                        eff_ext = max(enclose_lo, enclose_hi)
                        signed_ext = -enclose_lo if enclose_lo >= enclose_hi else enclose_hi
                        kind_s = "enclosing_leader_segment"
                    hits.append({
                        "rule_code": "COLLINEAR_LEADER_INFLATES_ERRORBAR",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "x_pt": round(0.5 * (ax_x + bx_x), 2),
                        "color_hex": acol,
                        "kind": kind_s,
                        "protrusion_pt": round(eff_ext, 2),
                        "signed_extension_pt": round(signed_ext, 2),
                        "segments": [albl, blbl],
                        "detail": (
                            f"Axes[{ax_idx}] collinear vertical segment at x={0.5*(ax_x+bx_x):.2f} pt "
                            f"(color={acol}, {albl or 'seg'} vs {blbl or 'seg'}, {kind_s}) overlaps whisker and extends "
                            f"{signed_ext:+.2f} pt (> 2.0 pt)."
                        ),
                    })
    return hits


def _pt_to_seg_dist_and_t(
    px: float, py: float, x0: float, y0: float, x1: float, y1: float
) -> Tuple[float, float]:
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - x0, py - y0), 0.0
    t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
    return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy)), t


def _safe_rot_deg(raw_rot: Any) -> float:
    if isinstance(raw_rot, (int, float)) and not isinstance(raw_rot, bool):
        return float(raw_rot)
    if isinstance(raw_rot, str):
        rl = raw_rot.strip().lower()
        if rl == "vertical":
            return 90.0
        if rl in ("", "horizontal", "none"):
            return 0.0
        try:
            return float(rl)
        except ValueError:
            return 0.0
    return 0.0


def _liang_barsky_clip(
    x0: float, y0: float, x1: float, y1: float, bb: Sequence[float]
) -> Tuple[float, float] | None:
    dx, dy = x1 - x0, y1 - y0
    p_arr = (-dx, dx, -dy, dy)
    q_arr = (x0 - float(bb[0]), float(bb[2]) - x0, y0 - float(bb[1]), float(bb[3]) - y0)
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p_arr, q_arr):
        if abs(pi) < 1e-12:
            if qi < 0.0:
                return None
        else:
            r = qi / pi
            if pi < 0.0:
                if r > u2:
                    return None
                if r > u1:
                    u1 = r
            else:
                if r < u1:
                    return None
                if r < u2:
                    u2 = r
    return (u1, u2) if u2 > u1 else None


@register_visual_rule(
    "LEADER_CROSSES_WHISKER_TIP",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag non-vertical leader line segments passing within <= 0.5 pt of a different data point's vertical whisker endpoint with identical stroke color.",
)
def check_leader_crosses_whisker_tip(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for i, ax in enumerate(scene.get("axes") or []):
        ax_idx = int(ax.get("axes_index") if ax.get("axes_index") is not None else i)
        leaders = list(ax.get("leader_line_segments") or [])
        whiskers = list(ax.get("whisker_segments_pt") or [])
        if not leaders or not whiskers:
            continue
        seen_pairs: set[Tuple[int, int, str]] = set()
        for l_i, ld in enumerate(leaders):
            if not isinstance(ld, Mapping):
                continue
            raw_la = ld.get("alpha")
            if isinstance(raw_la, (int, float)) and not isinstance(raw_la, bool) and float(raw_la) <= 0.05:
                continue
            if str(ld.get("role") or "").strip().lower() == "connector" and ld.get("is_leader") is False:
                continue
            lp0 = ld.get("p0_pt")
            lp1 = ld.get("p1_pt")
            if not (isinstance(lp0, (list, tuple)) and isinstance(lp1, (list, tuple)) and len(lp0) == 2 and len(lp1) == 2):
                continue
            lx0, ly0 = float(lp0[0]), float(lp0[1])
            lx1, ly1 = float(lp1[0]), float(lp1[1])
            if abs(lx1 - lx0) <= 0.5:
                continue
            lcol = str(ld.get("color_hex") or "").strip().upper()
            if lcol in ("", "NONE", "TRANSPARENT"):
                continue
            for w_i, ws in enumerate(whiskers):
                if not isinstance(ws, Mapping):
                    continue
                raw_wa = ws.get("alpha")
                if isinstance(raw_wa, (int, float)) and not isinstance(raw_wa, bool) and float(raw_wa) <= 0.05:
                    continue
                wp0 = ws.get("p0_pt")
                wp1 = ws.get("p1_pt")
                if not (isinstance(wp0, (list, tuple)) and isinstance(wp1, (list, tuple)) and len(wp0) == 2 and len(wp1) == 2):
                    continue
                wx0, wy0 = float(wp0[0]), float(wp0[1])
                wx1, wy1 = float(wp1[0]), float(wp1[1])
                if abs(wx1 - wx0) > 0.5 or abs(wy1 - wy0) <= 0.5:
                    continue
                wcol = str(ws.get("color_hex") or "").strip().upper()
                if wcol != lcol:
                    continue
                # Exclude leaders anchored to the same data point's whisker
                d_lp0_w, _ = _pt_to_seg_dist_and_t(lx0, ly0, wx0, wy0, wx1, wy1)
                d_lp1_w, _ = _pt_to_seg_dist_and_t(lx1, ly1, wx0, wy0, wx1, wy1)
                if d_lp0_w <= 2.0 or d_lp1_w <= 2.0:
                    continue
                for end_lbl, (ex, ey) in (("p0", (wx0, wy0)), ("p1", (wx1, wy1))):
                    d_tip, t_on_ld = _pt_to_seg_dist_and_t(ex, ey, lx0, ly0, lx1, ly1)
                    if d_tip <= 0.5 and 0.02 < t_on_ld < 0.98:
                        pk = (l_i, w_i, end_lbl)
                        if pk in seen_pairs:
                            continue
                        seen_pairs.add(pk)
                        hits.append({
                            "rule_code": "LEADER_CROSSES_WHISKER_TIP",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": ax_idx,
                            "leader_index": l_i,
                            "whisker_index": w_i,
                            "whisker_endpoint": end_lbl,
                            "distance_pt": round(d_tip, 3),
                            "color_hex": lcol,
                            "detail": (
                                f"Axes[{ax_idx}] non-vertical leader[{l_i}] ({lcol}) passes "
                                f"{d_tip:.3f} pt (<= 0.5 pt) from whisker[{w_i}] {end_lbl} tip ({ex:.2f}, {ey:.2f}) pt."
                            ),
                        })
    return hits


@register_visual_rule(
    "ADJACENT_XTICK_FUSION",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag adjacent horizontal x-tick labels in the same axes whose bounding boxes overlap vertically with horizontal gap < 1.2 pt.",
)
def check_adjacent_xtick_fusion(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for i, ax in enumerate(scene.get("axes") or []):
        ax_idx = int(ax.get("axes_index") if ax.get("axes_index") is not None else i)
        xts = [
            t for t in (ax.get("text_nodes") or [])
            if isinstance(t, Mapping)
            and str(t.get("role") or "") == "xticklabel"
            and str(t.get("text") or "").strip()
            and _bbox_valid(t.get("bbox_pt"))
            and abs(_safe_rot_deg(t.get("rotation"))) < 5.0
        ]
        if len(xts) < 2:
            continue
        xts.sort(key=lambda t: float(t["bbox_pt"][0]))
        for idx_x in range(len(xts) - 1):
            a, b = xts[idx_x], xts[idx_x + 1]
            ab, bb = a["bbox_pt"], b["bbox_pt"]
            oy = min(float(ab[3]), float(bb[3])) - max(float(ab[1]), float(bb[1]))
            gap_x = float(bb[0]) - float(ab[2])
            if oy > 0.0 and gap_x < 1.2:
                ta = str(a.get("text") or "").replace("\n", " ").strip()
                tb = str(b.get("text") or "").replace("\n", " ").strip()
                hits.append({
                    "rule_code": "ADJACENT_XTICK_FUSION",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "labels": [ta, tb],
                    "gap_pt": round(gap_x, 3),
                    "vertical_overlap_pt": round(oy, 2),
                    "detail": (
                        f"Axes[{ax_idx}] adjacent horizontal x-tick labels {ta!r} and {tb!r} "
                        f"have gap {gap_x:.2f} pt (< 1.2 pt; vertical overlap {oy:.2f} pt)."
                    ),
                })
    return hits


@register_visual_rule(
    "ARROW_OCCLUDED_BY_TEXT_BBOX",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag arrows (length >= 10 pt) passing through an opaque axes text bbox (has_bbox=True, bbox_alpha >= 0.7) that occludes >= 25% of the shaft with exposed segments on both sides.",
)
def check_arrow_occluded_by_text_bbox(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for i, ax in enumerate(scene.get("axes") or []):
        ax_idx = int(ax.get("axes_index") if ax.get("axes_index") is not None else i)
        arrows = list(ax.get("arrows") or [])
        if not arrows:
            continue
        opaque_tns = []
        for tn in ax.get("text_nodes") or []:
            if not isinstance(tn, Mapping) or not bool(tn.get("has_bbox")):
                continue
            bb = tn.get("bbox_pt")
            if not _bbox_valid(bb):
                continue
            raw_ba = tn.get("bbox_alpha")
            ba_val = float(raw_ba) if isinstance(raw_ba, (int, float)) and not isinstance(raw_ba, bool) else (1.0 if raw_ba is None else 0.0)
            if ba_val >= 0.7:
                opaque_tns.append((tn, bb, ba_val))
        if not opaque_tns:
            continue
        for ar_i, ar in enumerate(arrows):
            if not isinstance(ar, Mapping):
                continue
            # [V4 P0-2 v5.10.0]: Skip invisible arrows (alpha <= 0.05) and arrows drawn ABOVE the text bbox
            raw_aa = ar.get("alpha")
            if isinstance(raw_aa, (int, float)) and not isinstance(raw_aa, bool) and float(raw_aa) <= 0.05:
                continue
            raw_az = ar.get("zorder")
            ar_z = float(raw_az) if isinstance(raw_az, (int, float)) and not isinstance(raw_az, bool) else None
            sp, ep = ar.get("start_pt"), ar.get("end_pt")
            if not (isinstance(sp, (list, tuple)) and isinstance(ep, (list, tuple)) and len(sp) == 2 and len(ep) == 2):
                continue
            x0, y0, x1, y1 = float(sp[0]), float(sp[1]), float(ep[0]), float(ep[1])
            seg_len = math.hypot(x1 - x0, y1 - y0)
            if seg_len < 10.0:
                continue
            for tn, t_bb, ba_val in opaque_tns:
                raw_tz = tn.get("zorder") if tn.get("zorder") is not None else tn.get("bbox_zorder")
                tn_z = float(raw_tz) if isinstance(raw_tz, (int, float)) and not isinstance(raw_tz, bool) else None
                if ar_z is not None and tn_z is not None and ar_z > tn_z:
                    continue
                clipped = _liang_barsky_clip(x0, y0, x1, y1, t_bb)
                if clipped is None:
                    continue
                u1, u2 = clipped
                occl_frac = u2 - u1
                # Require strict interior crossing (exposed shaft on BOTH sides of bbox) so label anchored at arrow tail is excluded
                if occl_frac >= 0.25 and u1 > 0.02 and u2 < 0.98:
                    txt_s = str(tn.get("text") or "").replace("\n", " ").strip()
                    hits.append({
                        "rule_code": "ARROW_OCCLUDED_BY_TEXT_BBOX",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "arrow_index": ar_i,
                        "arrow_length_pt": round(seg_len, 2),
                        "occluded_frac": round(occl_frac, 3),
                        "text": txt_s[:60],
                        "bbox_alpha": round(ba_val, 3),
                        "detail": (
                            f"Axes[{ax_idx}] arrow[{ar_i}] (len={seg_len:.1f} pt) is occluded "
                            f"{100.0*occl_frac:.1f}% (>= 25%) by opaque text bbox {txt_s[:40]!r} (alpha={ba_val:.2f})."
                        ),
                    })
    return hits


def _load_svg_line_widths(svg_path: str) -> Tuple[float, List[Tuple[float, float, float, float, float]]]:
    """Return `(vb_h_pt, [(x0_svg, y0_svg, x1_svg, y1_svg, stroke_width_pt), ...])` for legacy scene graphs."""
    from pathlib import Path
    import xml.etree.ElementTree as ET

    if not svg_path:
        return 0.0, []
    sp = Path(svg_path)
    if not sp.is_file():
        return 0.0, []
    try:
        root = ET.fromstring(sp.read_bytes())
    except (OSError, ET.ParseError):
        return 0.0, []
    vb_parts = str(root.get("viewBox") or "").split()
    vb_h = float(vb_parts[3]) if len(vb_parts) == 4 else 0.0
    segs: List[Tuple[float, float, float, float, float]] = []
    for el in root.iter():
        if el.tag.split("}", 1)[-1] != "path":
            continue
        d_s = str(el.get("d") or "")
        st = str(el.get("style") or "")
        msw = re.search(r"stroke-width:\s*([0-9.]+)", st)
        if not msw:
            continue
        m_ln = re.fullmatch(
            r"\s*M\s*(-?[0-9.]+)\s+(-?[0-9.]+)\s*L\s*(-?[0-9.]+)\s+(-?[0-9.]+)\s*",
            d_s,
        )
        if not m_ln:
            continue
        segs.append((
            float(m_ln.group(1)),
            float(m_ln.group(2)),
            float(m_ln.group(3)),
            float(m_ln.group(4)),
            float(msw.group(1)),
        ))
    return vb_h, segs


@register_visual_rule(
    "MARKER_OCCLUDES_ADJACENT_CI_WHISKER",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag opaque/edged point markers (r_pt >= 1.5 pt) intruding > 0.5 pt into a different data point's CI whisker (excluding shared-axis stacked dotplots/beeswarms).",
)
def check_marker_occludes_adjacent_ci_whisker(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    svg_vb_h = 0.0
    svg_segs: Optional[List[Tuple[float, float, float, float, float]]] = None

    def _lookup_w_lw(ws: Mapping[str, Any]) -> float:
        nonlocal svg_vb_h, svg_segs
        raw_lw = ws.get("linewidth_pt")
        if isinstance(raw_lw, (int, float)) and not isinstance(raw_lw, bool) and float(raw_lw) > 0.0:
            return float(raw_lw)
        if svg_segs is None:
            svg_vb_h, svg_segs = _load_svg_line_widths(str(scene.get("_svg_path") or ""))
        if not svg_segs or svg_vb_h <= 0.0:
            return 0.0
        p0, p1 = ws["p0_pt"], ws["p1_pt"]
        sx0, sy0 = float(p0[0]), svg_vb_h - float(p0[1])
        sx1, sy1 = float(p1[0]), svg_vb_h - float(p1[1])
        for ax0, ay0, ax1, ay1, sw in svg_segs:
            d_fwd = max(abs(ax0 - sx0), abs(ay0 - sy0), abs(ax1 - sx1), abs(ay1 - sy1))
            d_rev = max(abs(ax1 - sx0), abs(ay1 - sy0), abs(ax0 - sx1), abs(ay0 - sy1))
            if min(d_fwd, d_rev) <= 0.35:
                return sw
        return 0.0

    for i, ax in enumerate(scene.get("axes") or []):
        ax_idx = int(ax.get("axes_index") if ax.get("axes_index") is not None else i)
        whiskers_raw = list(ax.get("whisker_segments_pt") or [])
        pts_raw = list(ax.get("plotted_points") or [])
        if not whiskers_raw or not pts_raw:
            continue
        eb_spans = _collect_errorbar_spans(ax)
        whiskers = []
        for w_i, ws in enumerate(whiskers_raw):
            if not _is_active_whisker_seg(ws, eb_spans):
                continue
            p0, p1 = ws.get("p0_pt"), ws.get("p1_pt")
            if not (isinstance(p0, (list, tuple)) and isinstance(p1, (list, tuple)) and len(p0) == 2 and len(p1) == 2):
                continue
            whiskers.append((w_i, ws, float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])))
        if not whiskers:
            continue
        pts_valid = []
        for pt in pts_raw:
            if not isinstance(pt, Mapping):
                continue
            if bool(pt.get("from_curve")) or str(pt.get("marker") or "") in ("|", "_"):
                continue
            raw_pa = pt.get("alpha")
            if isinstance(raw_pa, (int, float)) and not isinstance(raw_pa, bool) and float(raw_pa) <= 0.05:
                continue
            fc = str(pt.get("facecolor_hex") or "NONE").strip().upper()
            ec = str(pt.get("edgecolor_hex") or "NONE").strip().upper()
            if fc in ("", "NONE", "TRANSPARENT") and ec in ("", "NONE", "TRANSPARENT"):
                continue
            r_pt = float(pt.get("r_pt") or 0.0)
            if r_pt < 1.5:
                continue
            pts_valid.append(pt)
        if not pts_valid:
            continue
        for pt in pts_valid:
            cx, cy, r_pt = float(pt["x_pt"]), float(pt["y_pt"]), float(pt["r_pt"])
            raw_pz = pt.get("zorder")
            pt_z = float(raw_pz) if isinstance(raw_pz, (int, float)) and not isinstance(raw_pz, bool) else None
            # Detect shared-axis stacked dotplot / beeswarm (>= 3 markers sharing same x or y)
            n_shared_x = sum(1 for o in pts_valid if abs(float(o["x_pt"]) - cx) <= 1.0)
            n_shared_y = sum(1 for o in pts_valid if abs(float(o["y_pt"]) - cy) <= 1.0)
            for w_i, ws, x0, y0, x1, y1 in whiskers:
                raw_wz = ws.get("zorder")
                w_z = float(raw_wz) if isinstance(raw_wz, (int, float)) and not isinstance(raw_wz, bool) else None
                if pt_z is not None and w_z is not None and pt_z < w_z:
                    continue
                ori = str(ws.get("orientation") or "")
                is_v = ori == "v" or (ori != "h" and abs(x1 - x0) <= 0.8 and abs(y1 - y0) > 1.0)
                is_h = ori == "h" or (ori != "v" and abs(y1 - y0) <= 0.8 and abs(x1 - x0) > 1.0)
                if is_v:
                    if n_shared_x >= 3:
                        continue
                    wx = 0.5 * (x0 + x1)
                    wy0, wy1 = min(y0, y1), max(y0, y1)
                    d_perp = abs(cx - wx)
                    w_half = 0.5 * _lookup_w_lw(ws)
                    breach = (r_pt + w_half) - d_perp
                    if d_perp > 0.5 and breach > 0.5 and (wy0 - r_pt + 0.5) <= cy <= (wy1 + r_pt - 0.5):
                        hits.append({
                            "rule_code": "MARKER_OCCLUDES_ADJACENT_CI_WHISKER",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": ax_idx,
                            "whisker_index": w_i,
                            "orientation": "v",
                            "marker_pt": [round(cx, 2), round(cy, 2)],
                            "marker_radius_pt": round(r_pt, 2),
                            "whisker_x_pt": round(wx, 2),
                            "distance_perp_pt": round(d_perp, 2),
                            "breach_pt": round(breach, 2),
                            "detail": (
                                f"Axes[{ax_idx}] marker at ({cx:.2f}, {cy:.2f}) pt (r={r_pt:.2f} pt) "
                                f"occludes adjacent vertical whisker[{w_i}] at x={wx:.2f} pt "
                                f"(clearance breach={breach:.2f} pt > 0.5 pt)."
                            ),
                        })
                elif is_h:
                    if n_shared_y >= 3:
                        continue
                    wy = 0.5 * (y0 + y1)
                    wx0, wx1 = min(x0, x1), max(x0, x1)
                    d_perp = abs(cy - wy)
                    w_half = 0.5 * _lookup_w_lw(ws)
                    breach = (r_pt + w_half) - d_perp
                    if d_perp > 0.5 and breach > 0.5 and (wx0 - r_pt + 0.5) <= cx <= (wx1 + r_pt - 0.5):
                        hits.append({
                            "rule_code": "MARKER_OCCLUDES_ADJACENT_CI_WHISKER",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": ax_idx,
                            "whisker_index": w_i,
                            "orientation": "h",
                            "marker_pt": [round(cx, 2), round(cy, 2)],
                            "marker_radius_pt": round(r_pt, 2),
                            "whisker_y_pt": round(wy, 2),
                            "distance_perp_pt": round(d_perp, 2),
                            "breach_pt": round(breach, 2),
                            "detail": (
                                f"Axes[{ax_idx}] marker at ({cx:.2f}, {cy:.2f}) pt (r={r_pt:.2f} pt) "
                                f"occludes adjacent horizontal whisker[{w_i}] at y={wy:.2f} pt "
                                f"(clearance breach={breach:.2f} pt > 0.5 pt)."
                            ),
                        })
    return hits


def _svg_text_bbox_pt(t_el: Any, text_path_cls: Any = None, font_props_cls: Any = None) -> List[float] | None:
    """Compute tight SVG text bbox (y-down pt) using Matplotlib TextPath when available."""
    txt = str(t_el.text or "").strip()
    if not txt:
        return None
    style_s = str(t_el.attrib.get("style") or "")
    st: Dict[str, str] = {}
    for part in style_s.split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            st[k.strip().lower()] = v.strip()
    if st.get("display", "").lower() == "none" or st.get("visibility", "").lower() == "hidden":
        return None
    op_raw = st.get("opacity")
    if op_raw is not None:
        try:
            if float(op_raw) <= 0.05:
                return None
        except ValueError:
            pass
    fs_m = re.search(r"([0-9.]+)", st.get("font-size", "8"))
    fs = float(fs_m.group(1)) if fs_m else 8.0
    wt = st.get("font-weight", "normal")
    anchor = st.get("text-anchor", "start")
    try:
        x = float(t_el.attrib.get("x") or 0.0)
        y = float(t_el.attrib.get("y") or 0.0)
    except ValueError:
        return None
    tr = str(t_el.attrib.get("transform") or "")
    tx = ty = 0.0
    m_tr = re.search(r"translate\(\s*([+-]?[0-9.eE+-]+)[\s,]+([+-]?[0-9.eE+-]+)\s*\)", tr)
    if m_tr:
        tx, ty = float(m_tr.group(1)), float(m_tr.group(2))
    deg = 0.0
    rcx, rcy = x, y
    m_rot = re.search(
        r"rotate\(\s*([+-]?[0-9.eE+-]+)(?:[\s,]+([+-]?[0-9.eE+-]+)[\s,]+([+-]?[0-9.eE+-]+))?\s*\)",
        tr,
    )
    if m_rot:
        deg = float(m_rot.group(1))
        if m_rot.group(2) is not None and m_rot.group(3) is not None:
            rcx, rcy = float(m_rot.group(2)), float(m_rot.group(3))
    if text_path_cls is not None and font_props_cls is not None:
        try:
            fp = font_props_cls(family=["DejaVu Sans", "Arial", "Helvetica"], weight=wt)
            ext = text_path_cls((0.0, 0.0), txt, size=fs, prop=fp).get_extents()
            bw = float(ext.width)
            bx0_r, bx1_r = float(ext.x0), float(ext.x1)
            by0_r, by1_r = float(ext.y0), float(ext.y1)
        except (RuntimeError, ValueError):
            bw = 0.58 * fs * len(txt)
            bx0_r, bx1_r, by0_r, by1_r = 0.0, bw, -0.18 * fs, 0.78 * fs
    else:
        bw = 0.58 * fs * len(txt)
        bx0_r, bx1_r, by0_r, by1_r = 0.0, bw, -0.18 * fs, 0.78 * fs
    if anchor == "middle":
        x0, x1 = x - 0.5 * bw, x + 0.5 * bw
    elif anchor == "end":
        x0, x1 = x - bw, x
    else:
        x0, x1 = x + bx0_r, x + bx1_r
    y0, y1 = y - by1_r, y - by0_r
    if abs(deg) > 0.1:
        rad = math.radians(deg)
        cs, sn = math.cos(rad), math.sin(rad)
        corners = []
        for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            dx, dy = px - rcx, py - rcy
            corners.append((rcx + dx * cs - dy * sn + tx, rcy + dx * sn + dy * cs + ty))
        return [min(p[0] for p in corners), min(p[1] for p in corners), max(p[0] for p in corners), max(p[1] for p in corners)]
    return [x0 + tx, y0 + ty, x1 + tx, y1 + ty]


def _load_svg_colorbar_axes_fallback(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Lazy SVG fallback extracting colorbar title/tick bboxes for legacy scene graphs lacking `colorbar_axes`."""
    svg_path = str(scene.get("_svg_path") or "")
    if not svg_path:
        return []
    from pathlib import Path
    import xml.etree.ElementTree as ET

    sp = Path(svg_path)
    if not sp.is_file():
        return []
    try:
        root = ET.fromstring(sp.read_bytes())
    except (OSError, ET.ParseError):
        return []
    try:
        from matplotlib.font_manager import FontProperties as _MplFP
        from matplotlib.textpath import TextPath as _MplTP
    except ImportError:
        _MplFP = None
        _MplTP = None

    vb_parts = str(root.attrib.get("viewBox") or "").split()
    vb_w = float(vb_parts[2]) if len(vb_parts) == 4 else 0.0
    _tw_in = scene.get("target_width_in")
    if isinstance(_tw_in, (int, float)) and not isinstance(_tw_in, bool) and float(_tw_in) > 0.0 and vb_w > 0.0:
        svg_scale = (float(_tw_in) * 72.0) / vb_w
    else:
        _sf = scene.get("scale_factor")
        svg_scale = float(_sf) if isinstance(_sf, (int, float)) and not isinstance(_sf, bool) and float(_sf) > 0.0 else 1.0

    sg_idxs = {int(a.get("axes_index")) for a in (scene.get("axes") or []) if a.get("axes_index") is not None}
    pmap = {c: p for p in root.iter() for c in p}
    out: List[Dict[str, Any]] = []
    for el in root.iter():
        if el.tag.split("}", 1)[-1] != "g":
            continue
        gid = str(el.attrib.get("id") or "")
        m_ax = re.fullmatch(r"axes_(\d+)", gid)
        if not m_ax:
            continue
        ai = int(m_ax.group(1)) - 1
        if ai in sg_idxs:
            continue
        has_cb_artist = False
        n_xticks = 0
        n_yticks = 0
        titles: List[Dict[str, Any]] = []
        tick_labels: List[Dict[str, Any]] = []
        for sub in el.iter():
            sid = str(sub.attrib.get("id") or "")
            if sid.startswith(("QuadMesh_", "image", "PatchCollection_")):
                has_cb_artist = True
            elif sid.startswith("xtick_"):
                n_yticks += 0
                n_xticks += 1
            elif sid.startswith("ytick_"):
                n_yticks += 1
            if sub.tag.split("}", 1)[-1] == "text":
                cur = sub
                in_tick = False
                while cur is not el and cur in pmap:
                    cid = str(pmap[cur].attrib.get("id") or "")
                    if cid.startswith(("xtick_", "ytick_")):
                        in_tick = True
                        break
                    cur = pmap[cur]
                bb = _svg_text_bbox_pt(sub, _MplTP, _MplFP)
                if bb is None:
                    continue
                bb_sc = [round(v * svg_scale, 2) for v in bb]
                rec = {"text": str(sub.text or "").strip(), "bbox_pt": bb_sc, "role": "tick" if in_tick else "colorbar_title"}
                if in_tick:
                    tick_labels.append(rec)
                else:
                    titles.append(rec)
        # Require colorbar signature: mappable artist AND ticks on only one axis (or both lists populated on excluded axes)
        if has_cb_artist and ((n_xticks == 0) != (n_yticks == 0)) and titles and tick_labels:
            out.append({"axes_index": ai, "axes_gid": gid, "titles": titles, "tick_labels": tick_labels, "source": "svg_fallback"})
    return out


@register_visual_rule(
    "COLORBAR_TITLE_TICK_COLLISION",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag colorbar title/label/header text bboxes overlapping their own tick-label bboxes by > 0.5 pt in both X and Y.",
)
def check_colorbar_title_tick_collision(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    if "colorbar_axes" in scene and isinstance(scene.get("colorbar_axes"), list):
        cb_axes = list(scene.get("colorbar_axes") or [])
    else:
        cb_axes = _load_svg_colorbar_axes_fallback(scene)
    for cb in cb_axes:
        if not isinstance(cb, Mapping):
            continue
        ai = int(cb.get("axes_index") or 0)
        cb_gid = str(cb.get("axes_gid") or f"axes_{ai + 1}")
        titles = list(cb.get("titles") or [])
        ticks = list(cb.get("tick_labels") or [])
        seen_pairs: set[Tuple[str, str]] = set()
        for t_node in titles:
            t_bb = t_node.get("bbox_pt") or []
            t_txt = str(t_node.get("text") or "").strip()
            if not t_txt or not _bbox_valid(t_bb):
                continue
            for k_node in ticks:
                k_bb = k_node.get("bbox_pt") or []
                k_txt = str(k_node.get("text") or "").strip()
                if not k_txt or not _bbox_valid(k_bb):
                    continue
                ox, oy = _overlap_dims(t_bb, k_bb)
                if ox > 0.5 and oy > 0.5:
                    pk = (t_txt, k_txt)
                    if pk in seen_pairs:
                        continue
                    seen_pairs.add(pk)
                    hits.append({
                        "rule_code": "COLORBAR_TITLE_TICK_COLLISION",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ai,
                        "axes_gid": cb_gid,
                        "title_text": t_txt[:60],
                        "tick_text": k_txt[:60],
                        "overlap_x_pt": round(ox, 2),
                        "overlap_y_pt": round(oy, 2),
                        "source": str(cb.get("source") or "live_scene_graph"),
                        "detail": (
                            f"Colorbar {cb_gid} title {t_txt!r} collides with tick label {k_txt!r} "
                            f"(overlap {ox:.2f} x {oy:.2f} pt > 0.5 pt)."
                        ),
                    })
    return hits


def _strict_seg_intersect_params(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    q0: Tuple[float, float],
    q1: Tuple[float, float],
) -> Tuple[float, float, float, float] | None:
    """Return `(t_p, t_q, ix, iy)` when segments strictly cross at `0.05 < t_p, t_q < 0.95`."""
    dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
    dx2, dy2 = q1[0] - q0[0], q1[1] - q0[1]
    det = dx1 * dy2 - dy1 * dx2
    if abs(det) < 1e-9:
        return None
    rx, ry = q0[0] - p0[0], q0[1] - p0[1]
    tp = (rx * dy2 - ry * dx2) / det
    tq = (rx * dy1 - ry * dx1) / det
    if 0.05 < tp < 0.95 and 0.05 < tq < 0.95:
        return tp, tq, p0[0] + tp * dx1, p0[1] + tp * dy1
    return None


def _pt_to_bbox_dist(px: float, py: float, bb: Sequence[float]) -> float:
    dx = max(float(bb[0]) - px, 0.0, px - float(bb[2]))
    dy = max(float(bb[1]) - py, 0.0, py - float(bb[3]))
    return math.hypot(dx, dy)


@register_visual_rule(
    "LEADER_CROSSES_WHISKER_SHAFT",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag diagonal callout leader segments strictly crossing the interior shaft of a different point's opaque CI whisker.",
)
def check_leader_crosses_whisker_shaft(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for i, ax in enumerate(scene.get("axes") or []):
        ax_idx = int(ax.get("axes_index") if ax.get("axes_index") is not None else i)
        eb_spans = _collect_errorbar_spans(ax)
        whiskers = [w for w in (ax.get("whisker_segments_pt") or []) if _is_active_whisker_seg(w, eb_spans)]
        raw_ldrs = list(ax.get("leader_line_segments") or [])
        if not whiskers or not raw_ldrs:
            continue
        diag_ldrs: List[Tuple[int, Mapping[str, Any], float, float, float, float, bool]] = []
        for l_i, ld in enumerate(raw_ldrs):
            if not isinstance(ld, Mapping):
                continue
            raw_la = ld.get("alpha")
            if isinstance(raw_la, (int, float)) and not isinstance(raw_la, bool) and float(raw_la) <= 0.05:
                continue
            lp0, lp1 = ld.get("p0_pt"), ld.get("p1_pt")
            if not (isinstance(lp0, (list, tuple)) and isinstance(lp1, (list, tuple)) and len(lp0) == 2 and len(lp1) == 2):
                continue
            lx0, ly0, lx1, ly1 = float(lp0[0]), float(lp0[1]), float(lp1[0]), float(lp1[1])
            if abs(lx1 - lx0) <= 1.5 or abs(ly1 - ly0) <= 1.5:
                continue
            if math.hypot(lx1 - lx0, ly1 - ly0) < 8.0:
                continue
            explicit_ldr = bool(ld.get("is_leader")) or str(ld.get("role") or "").strip().lower() == "leader"
            diag_ldrs.append((l_i, ld, lx0, ly0, lx1, ly1, explicit_ldr))
        if not diag_ldrs:
            continue
        has_explicit = any(t[6] for t in diag_ldrs)
        # Skip dense paired-patient slopegraphs when segments are not explicitly tagged as leaders
        if len(diag_ldrs) > 15 and not has_explicit:
            continue
        pts_non_curve = [
            p for p in (ax.get("plotted_points") or [])
            if isinstance(p, Mapping) and not bool(p.get("from_curve"))
            and isinstance(p.get("x_pt"), (int, float)) and isinstance(p.get("y_pt"), (int, float))
        ]
        ax_text_bbs = [
            t["bbox_pt"] for t in (ax.get("text_nodes") or [])
            if isinstance(t, Mapping) and str(t.get("role") or "") == "axes_text" and _bbox_valid(t.get("bbox_pt"))
        ]
        for l_i, ld, lx0, ly0, lx1, ly1, explicit_ldr in diag_ldrs:
            d0p = min((math.hypot(lx0 - float(p["x_pt"]), ly0 - float(p["y_pt"])) for p in pts_non_curve), default=1e9)
            d1p = min((math.hypot(lx1 - float(p["x_pt"]), ly1 - float(p["y_pt"])) for p in pts_non_curve), default=1e9)
            d0t = min((_pt_to_bbox_dist(lx0, ly0, bb) for bb in ax_text_bbs), default=1e9)
            d1t = min((_pt_to_bbox_dist(lx1, ly1, bb) for bb in ax_text_bbs), default=1e9)
            is_point_to_text = (d0p <= 6.0 and d1t <= 12.0) or (d1p <= 6.0 and d0t <= 12.0)
            is_trajectory_pair = d0p <= 3.0 and d1p <= 3.0
            if explicit_ldr:
                if is_trajectory_pair and not (d0t <= 12.0 or d1t <= 12.0):
                    continue
            else:
                if is_trajectory_pair or not is_point_to_text:
                    continue
            for w_i, ws in enumerate(whiskers):
                wp0, wp1 = ws.get("p0_pt"), ws.get("p1_pt")
                if not (isinstance(wp0, (list, tuple)) and isinstance(wp1, (list, tuple)) and len(wp0) == 2 and len(wp1) == 2):
                    continue
                wx0, wy0, wx1, wy1 = float(wp0[0]), float(wp0[1]), float(wp1[0]), float(wp1[1])
                if not (abs(wx1 - wx0) <= 0.8 or abs(wy1 - wy0) <= 0.8):
                    continue
                ix = _strict_seg_intersect_params((lx0, ly0), (lx1, ly1), (wx0, wy0), (wx1, wy1))
                if ix is None:
                    continue
                t_ldr, t_w, ix_x, ix_y = ix
                end_dist_min = min(
                    _point_to_seg_dist(lx0, ly0, wx0, wy0, wx1, wy1),
                    _point_to_seg_dist(lx1, ly1, wx0, wy0, wx1, wy1),
                )
                if end_dist_min <= 2.5:
                    continue
                hits.append({
                    "rule_code": "LEADER_CROSSES_WHISKER_SHAFT",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "leader_index": l_i,
                    "whisker_index": w_i,
                    "t_leader": round(t_ldr, 3),
                    "t_whisker": round(t_w, 3),
                    "intersection_pt": [round(ix_x, 2), round(ix_y, 2)],
                    "leader_color_hex": str(ld.get("color_hex") or ""),
                    "whisker_color_hex": str(ws.get("color_hex") or ""),
                    "detail": (
                        f"Axes[{ax_idx}] callout leader[{l_i}] ({lx0:.2f}, {ly0:.2f})->({lx1:.2f}, {ly1:.2f}) "
                        f"strictly crosses whisker[{w_i}] shaft at ({ix_x:.2f}, {ix_y:.2f}) pt "
                        f"(t_ldr={t_ldr:.3f}, t_w={t_w:.3f})."
                    ),
                })
    return hits


_SOLID_LS_TOKENS = frozenset({"-", "solid", ""})


def _seg_endpoints(seg: Mapping[str, Any]) -> Tuple[float, float, float, float] | None:
    p0, p1 = seg.get("p0_pt"), seg.get("p1_pt")
    if isinstance(p0, (list, tuple)) and isinstance(p1, (list, tuple)) and len(p0) == 2 and len(p1) == 2:
        return float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])
    if all(k in seg for k in ("x0_pt", "y0_pt", "x1_pt", "y1_pt")):
        return float(seg["x0_pt"]), float(seg["y0_pt"]), float(seg["x1_pt"]), float(seg["y1_pt"])
    return None


@register_visual_rule(
    "COLLINEAR_WHISKER_CONTINUATION_INFLATES_CI",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag short vertical/horizontal segments abutting a same-hue CI whisker endpoint (regardless of role/is_leader) that extend collinearly >= 2.0 pt beyond the tip into an orthogonal elbow or text label.",
)
def check_collinear_whisker_continuation_inflates_ci(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    svg_vb_h = 0.0
    svg_segs: Optional[List[Tuple[float, float, float, float, float]]] = None

    def _get_lw(seg: Mapping[str, Any], coords: Tuple[float, float, float, float]) -> float:
        nonlocal svg_vb_h, svg_segs
        raw_lw = seg.get("linewidth_pt")
        if isinstance(raw_lw, (int, float)) and not isinstance(raw_lw, bool) and float(raw_lw) > 0.0:
            return float(raw_lw)
        if svg_segs is None:
            svg_vb_h, svg_segs = _load_svg_line_widths(str(scene.get("_svg_path") or ""))
        if not svg_segs or svg_vb_h <= 0.0:
            return 0.0
        x0, y0, x1, y1 = coords
        sx0, sy0 = x0, svg_vb_h - y0
        sx1, sy1 = x1, svg_vb_h - y1
        for ax0, ay0, ax1, ay1, sw in svg_segs:
            d_fwd = max(abs(ax0 - sx0), abs(ay0 - sy0), abs(ax1 - sx1), abs(ay1 - sy1))
            d_rev = max(abs(ax1 - sx0), abs(ay1 - sy0), abs(ax0 - sx1), abs(ay0 - sy1))
            if min(d_fwd, d_rev) <= 0.35:
                return sw
        return 0.0

    for i, ax in enumerate(scene.get("axes") or []):
        ax_idx = int(ax.get("axes_index") if ax.get("axes_index") is not None else i)
        raw_segs: List[Mapping[str, Any]] = list(ax.get("whisker_segments_pt") or [])
        for ld in ax.get("leader_line_segments") or []:
            if isinstance(ld, Mapping):
                raw_segs.append(ld)
        if len(raw_segs) < 2:
            continue
        ax_text_bbs = [
            t["bbox_pt"] for t in (ax.get("text_nodes") or [])
            if isinstance(t, Mapping) and str(t.get("role") or "") == "axes_text" and _bbox_valid(t.get("bbox_pt"))
        ]
        # Build orthogonal segment pool for elbow detection
        ortho_pool: List[Tuple[str, float, float, float, float, str]] = []
        hv_segs: List[Tuple[int, Mapping[str, Any], str, Tuple[float, float, float, float], str, float, bool]] = []
        for s_i, seg in enumerate(raw_segs):
            if not isinstance(seg, Mapping):
                continue
            raw_a = seg.get("alpha")
            if isinstance(raw_a, (int, float)) and not isinstance(raw_a, bool) and float(raw_a) <= 0.05:
                continue
            col_s = str(seg.get("color_hex") or "").strip().upper()
            if col_s in ("", "NONE", "TRANSPARENT"):
                continue
            coords = _seg_endpoints(seg)
            if coords is None:
                continue
            x0, y0, x1, y1 = coords
            dx, dy = abs(x1 - x0), abs(y1 - y0)
            if dx <= 0.8 and dy >= 1.5:
                ori = "v"
            elif dy <= 0.8 and dx >= 1.5:
                ori = "h"
            else:
                continue
            ortho_pool.append((ori, x0, y0, x1, y1, col_s))
            lw = _get_lw(seg, coords)
            ls = str(seg.get("linestyle") or "-").strip().lower()
            is_ci_candidate = (
                ls in _SOLID_LS_TOKENS
                and not bool(seg.get("is_leader"))
                and str(seg.get("role") or "").strip().lower() != "leader"
                and math.hypot(dx, dy) >= 6.0
            )
            hv_segs.append((s_i, seg, ori, coords, col_s, lw, is_ci_candidate))
        for es in ax.get("elbow_segments_pt") or []:
            if not isinstance(es, Mapping):
                continue
            ec_s = str(es.get("color_hex") or "").strip().upper()
            ec = _seg_endpoints(es)
            if ec is None or ec_s in ("", "NONE", "TRANSPARENT"):
                continue
            ex0, ey0, ex1, ey1 = ec
            if abs(ex1 - ex0) <= 0.8 and abs(ey1 - ey0) >= 1.5:
                ortho_pool.append(("v", ex0, ey0, ex1, ey1, ec_s))
            elif abs(ey1 - ey0) <= 0.8 and abs(ex1 - ex0) >= 1.5:
                ortho_pool.append(("h", ex0, ey0, ex1, ey1, ec_s))

        seen_pairs: set[Tuple[int, int]] = set()
        for m_i, m_seg, m_ori, m_c, m_col, m_lw, m_is_ci in hv_segs:
            if not m_is_ci:
                continue
            mx0, my0, mx1, my1 = m_c
            m_perp = 0.5 * (mx0 + mx1) if m_ori == "v" else 0.5 * (my0 + my1)
            m_lo = min(my0, my1) if m_ori == "v" else min(mx0, mx1)
            m_hi = max(my0, my1) if m_ori == "v" else max(mx0, mx1)
            for e_i, e_seg, e_ori, e_c, e_col, e_lw, _e_is_ci in hv_segs:
                if e_i == m_i or e_ori != m_ori:
                    continue
                if (m_i, e_i) in seen_pairs or (e_i, m_i) in seen_pairs:
                    continue
                if _delta_e_oklab_hex(m_col, e_col) >= 15.0:
                    continue
                if m_lw > 0.0 and e_lw > 0.0 and e_lw > m_lw + 0.05:
                    continue
                ex0, ey0, ex1, ey1 = e_c
                e_perp = 0.5 * (ex0 + ex1) if e_ori == "v" else 0.5 * (ey0 + ey1)
                if abs(m_perp - e_perp) > 1.0:
                    continue
                e_lo = min(ey0, ey1) if e_ori == "v" else min(ex0, ex1)
                e_hi = max(ey0, ey1) if e_ori == "v" else max(ex0, ex1)
                # Extension must abut one whisker tip and extend strictly outward >= 2.0 pt
                ext_pt = 0.0
                far_pt: Tuple[float, float] | None = None
                if abs(e_hi - m_lo) <= 1.5 and (m_lo - e_lo) >= 2.0:
                    ext_pt = m_lo - e_lo
                    far_pt = (e_perp, e_lo) if e_ori == "v" else (e_lo, e_perp)
                elif abs(e_lo - m_hi) <= 1.5 and (e_hi - m_hi) >= 2.0:
                    ext_pt = e_hi - m_hi
                    far_pt = (e_perp, e_hi) if e_ori == "v" else (e_hi, e_perp)
                if far_pt is None or ext_pt < 2.0:
                    continue
                fx, fy = far_pt
                want_ortho = "h" if e_ori == "v" else "v"
                has_elbow = any(
                    o_ori == want_ortho
                    and _delta_e_oklab_hex(e_col, o_col) < 15.0
                    and (
                        (abs(ox0 - fx) <= 1.5 and abs(oy0 - fy) <= 1.5)
                        or (abs(ox1 - fx) <= 1.5 and abs(oy1 - fy) <= 1.5)
                    )
                    for (o_ori, ox0, oy0, ox1, oy1, o_col) in ortho_pool
                )
                near_text = any(_pt_to_bbox_dist(fx, fy, bb) <= 12.0 for bb in ax_text_bbs)
                if not (has_elbow or near_text):
                    continue
                seen_pairs.add((m_i, e_i))
                hits.append({
                    "rule_code": "COLLINEAR_WHISKER_CONTINUATION_INFLATES_CI",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "orientation": m_ori,
                    "whisker_label": str(m_seg.get("label") or ""),
                    "continuation_label": str(e_seg.get("label") or ""),
                    "extension_pt": round(ext_pt, 2),
                    "has_orthogonal_elbow": bool(has_elbow),
                    "near_text_label": bool(near_text),
                    "color_hex": e_col,
                    "detail": (
                        f"Axes[{ax_idx}] {m_ori}-segment {e_seg.get('label') or e_i!r} attaches collinearly "
                        f"to whisker {m_seg.get('label') or m_i!r} (color={e_col}, lw={e_lw:.2f} vs {m_lw:.2f} pt) "
                        f"and extends {ext_pt:.2f} pt (>=2.0 pt) past the CI bound into "
                        f"{'an orthogonal elbow' if has_elbow else 'a text label'}."
                    ),
                })
    return hits


@register_visual_rule(
    "ARROW_MASKS_CI_WHISKER_BOUND",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag axis-aligned arrows sharing the same coordinate and hue (deltaE < 18) as a solid CI whisker that extend >= 2.5 pt past either whisker endpoint without an orthogonal endcap.",
)
def check_arrow_masks_ci_whisker_bound(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for i, ax in enumerate(scene.get("axes") or []):
        ax_idx = int(ax.get("axes_index") if ax.get("axes_index") is not None else i)
        arrows = list(ax.get("arrows") or [])
        raw_whiskers = list(ax.get("whisker_segments_pt") or [])
        if not arrows or not raw_whiskers:
            continue
        solid_whiskers: List[Tuple[int, Mapping[str, Any], str, float, float, float, str]] = []
        endcaps: List[Tuple[str, float, float, float]] = []
        eb_spans = _collect_errorbar_spans(ax)
        for w_i, ws in enumerate(raw_whiskers):
            if not _is_active_whisker_seg(ws, eb_spans):
                continue
            coords = _seg_endpoints(ws)
            if coords is None:
                continue
            x0, y0, x1, y1 = coords
            dx, dy = abs(x1 - x0), abs(y1 - y0)
            if dy <= 0.8 and dx >= 1.5:
                ori = "h"
                endcaps.append(("h", 0.5 * (y0 + y1), min(x0, x1), max(x0, x1)))
            elif dx <= 0.8 and dy >= 1.5:
                ori = "v"
                endcaps.append(("v", 0.5 * (x0 + x1), min(y0, y1), max(y0, y1)))
            else:
                continue
            raw_wa = ws.get("alpha")
            wa = float(raw_wa) if isinstance(raw_wa, (int, float)) and not isinstance(raw_wa, bool) else 1.0
            ls = str(ws.get("linestyle") or "-").strip().lower()
            w_col = str(ws.get("color_hex") or "").strip().upper()
            if ls not in _SOLID_LS_TOKENS or wa <= 0.25 or w_col in ("", "NONE", "TRANSPARENT"):
                continue
            perp = 0.5 * (y0 + y1) if ori == "h" else 0.5 * (x0 + x1)
            lo = min(x0, x1) if ori == "h" else min(y0, y1)
            hi = max(x0, x1) if ori == "h" else max(y0, y1)
            if hi - lo >= 4.0:
                solid_whiskers.append((w_i, ws, ori, perp, lo, hi, w_col))
        if not solid_whiskers:
            continue
        for a_i, ar in enumerate(arrows):
            if not isinstance(ar, Mapping):
                continue
            raw_aa = ar.get("alpha")
            if isinstance(raw_aa, (int, float)) and not isinstance(raw_aa, bool) and float(raw_aa) <= 0.05:
                continue
            a_col = str(ar.get("color_hex") or "").strip().upper()
            if a_col in ("", "NONE", "TRANSPARENT"):
                continue
            sp, ep = ar.get("start_pt"), ar.get("end_pt")
            if not (isinstance(sp, (list, tuple)) and isinstance(ep, (list, tuple)) and len(sp) == 2 and len(ep) == 2):
                continue
            sx, sy, ex, ey = float(sp[0]), float(sp[1]), float(ep[0]), float(ep[1])
            dx, dy = abs(ex - sx), abs(ey - sy)
            if dy <= 1.0 and dx >= 4.0:
                a_ori = "h"
                a_perp = 0.5 * (sy + ey)
                a_lo, a_hi = min(sx, ex), max(sx, ex)
            elif dx <= 1.0 and dy >= 4.0:
                a_ori = "v"
                a_perp = 0.5 * (sx + ex)
                a_lo, a_hi = min(sy, ey), max(sy, ey)
            else:
                continue
            cap_ori = "v" if a_ori == "h" else "h"
            for w_i, ws, w_ori, w_perp, w_lo, w_hi, w_col in solid_whiskers:
                if w_ori != a_ori or abs(a_perp - w_perp) > 1.5:
                    continue
                if _delta_e_oklab_hex(a_col, w_col) >= 18.0:
                    continue
                if min(a_hi, w_hi) <= max(a_lo, w_lo):
                    continue
                prot_lo = w_lo - a_lo
                prot_hi = a_hi - w_hi
                if max(prot_lo, prot_hi) < 2.5:
                    continue
                side = "lo" if prot_lo >= prot_hi else "hi"
                bound_pos = w_lo if side == "lo" else w_hi
                prot_val = prot_lo if side == "lo" else prot_hi
                has_endcap = any(
                    c_ori == cap_ori
                    and abs(c_perp - bound_pos) <= 1.0
                    and c_lo <= w_perp - 1.5
                    and c_hi >= w_perp + 1.5
                    for (c_ori, c_perp, c_lo, c_hi) in endcaps
                )
                if has_endcap:
                    continue
                hits.append({
                    "rule_code": "ARROW_MASKS_CI_WHISKER_BOUND",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "arrow_index": a_i,
                    "whisker_index": w_i,
                    "orientation": a_ori,
                    "protruded_side": side,
                    "protrusion_pt": round(prot_val, 2),
                    "arrow_color_hex": a_col,
                    "whisker_color_hex": w_col,
                    "detail": (
                        f"Axes[{ax_idx}] {a_ori}-arrow[{a_i}] ({a_lo:.2f}..{a_hi:.2f}, color={a_col}) "
                        f"masks solid CI whisker[{w_i}] ({w_lo:.2f}..{w_hi:.2f}, color={w_col}) by "
                        f"extending {prot_val:.2f} pt past the {side} CI bound without an orthogonal endcap."
                    ),
                })
    return hits


@register_visual_rule(
    "LEADER_PIERCES_DATA_MARKER",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag explicit annotation/leader segments pointing to a text label that pierce any non-endpoint scatter marker (dist < 0.70 * r_pt).",
)
def check_leader_pierces_data_marker(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for i, ax in enumerate(scene.get("axes") or []):
        ax_idx = int(ax.get("axes_index") if ax.get("axes_index") is not None else i)
        raw_ldrs = list(ax.get("leader_line_segments") or [])
        pts_non_curve = [
            p for p in (ax.get("plotted_points") or [])
            if isinstance(p, Mapping)
            and not bool(p.get("from_curve"))
            and float(p.get("r_pt") or 0.0) > 0.2
            and not (isinstance(p.get("alpha"), (int, float)) and not isinstance(p.get("alpha"), bool) and float(p["alpha"]) <= 0.05)
            and isinstance(p.get("x_pt"), (int, float))
            and isinstance(p.get("y_pt"), (int, float))
        ]
        if not raw_ldrs or not pts_non_curve:
            continue
        ax_text_bbs = [
            t["bbox_pt"] for t in (ax.get("text_nodes") or [])
            if isinstance(t, Mapping) and str(t.get("role") or "") == "axes_text" and _bbox_valid(t.get("bbox_pt"))
        ]
        if not ax_text_bbs:
            continue
        diag_ldrs: List[Tuple[int, Mapping[str, Any], float, float, float, float, bool]] = []
        for l_i, ld in enumerate(raw_ldrs):
            if not isinstance(ld, Mapping):
                continue
            raw_la = ld.get("alpha")
            if isinstance(raw_la, (int, float)) and not isinstance(raw_la, bool) and float(raw_la) <= 0.05:
                continue
            coords = _seg_endpoints(ld)
            if coords is None:
                continue
            lx0, ly0, lx1, ly1 = coords
            if math.hypot(lx1 - lx0, ly1 - ly0) < 8.0:
                continue
            explicit_ldr = bool(ld.get("is_leader")) or str(ld.get("role") or "").strip().lower() == "leader"
            if not explicit_ldr and (abs(lx1 - lx0) <= 1.5 or abs(ly1 - ly0) <= 1.5):
                continue
            diag_ldrs.append((l_i, ld, lx0, ly0, lx1, ly1, explicit_ldr))
        if not diag_ldrs:
            continue
        has_explicit = any(t[6] for t in diag_ldrs)
        if len(diag_ldrs) > 15 and not has_explicit:
            continue
        for l_i, ld, lx0, ly0, lx1, ly1, explicit_ldr in diag_ldrs:
            d0p = min((math.hypot(lx0 - float(p["x_pt"]), ly0 - float(p["y_pt"])) for p in pts_non_curve), default=1e9)
            d1p = min((math.hypot(lx1 - float(p["x_pt"]), ly1 - float(p["y_pt"])) for p in pts_non_curve), default=1e9)
            d0t = min((_pt_to_bbox_dist(lx0, ly0, bb) for bb in ax_text_bbs), default=1e9)
            d1t = min((_pt_to_bbox_dist(lx1, ly1, bb) for bb in ax_text_bbs), default=1e9)
            is_point_to_text = (d0p <= 6.0 and d1t <= 12.0) or (d1p <= 6.0 and d0t <= 12.0)
            is_trajectory_pair = d0p <= 3.0 and d1p <= 3.0
            if explicit_ldr:
                if not (d0t <= 12.0 or d1t <= 12.0):
                    continue
                if is_trajectory_pair and not (d0t <= 6.0 or d1t <= 6.0):
                    continue
            else:
                if is_trajectory_pair or not is_point_to_text:
                    continue
            pierced: List[Dict[str, Any]] = []
            for p_idx, p in enumerate(pts_non_curve):
                px, py, r_pt = float(p["x_pt"]), float(p["y_pt"]), float(p["r_pt"])
                excl_r = max(2.2 * r_pt, 3.5)
                if math.hypot(px - lx0, py - ly0) <= excl_r or math.hypot(px - lx1, py - ly1) <= excl_r:
                    continue
                dist = _point_to_seg_dist(px, py, lx0, ly0, lx1, ly1)
                if dist < 0.70 * r_pt:
                    pierced.append({
                        "point_index": p_idx,
                        "pt": [round(px, 2), round(py, 2)],
                        "r_pt": round(r_pt, 2),
                        "dist_pt": round(dist, 3),
                        "label": str(p.get("label") or ""),
                    })
            if pierced:
                hits.append({
                    "rule_code": "LEADER_PIERCES_DATA_MARKER",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "leader_index": l_i,
                    "leader_label": str(ld.get("label") or ""),
                    "pierced_count": len(pierced),
                    "pierced_markers": pierced[:10],
                    "detail": (
                        f"Axes[{ax_idx}] callout leader[{l_i}] ({lx0:.2f}, {ly0:.2f})->({lx1:.2f}, {ly1:.2f}) "
                        f"pierces {len(pierced)} non-endpoint scatter marker(s) (min dist={min(m['dist_pt'] for m in pierced):.2f} pt < 0.70*r_pt)."
                    ),
                })
    return hits


__all__ = [
    "check_adjacent_xtick_fusion",
    "check_arrow_masks_ci_whisker_bound",
    "check_arrow_occluded_by_text_bbox",
    "check_bidirectional_legend_completeness",
    "check_broken_axis_undisclosed_scale_distortion",
    "check_ci_whisker_buried_under_marker",
    "check_collinear_leader_inflates_errorbar",
    "check_collinear_whisker_continuation_inflates_ci",
    "check_colorbar_title_tick_collision",
    "check_cross_axes_xtick_title_collision",
    "check_cross_panel_text_or_spine_intrusion",
    "check_data_marker_collision",
    "check_empty_matrix_column",
    "check_errorbar_or_whisker_spine_clipping",
    "check_footer_line_strikethrough",
    "check_intra_axes_text_spine_collision",
    "check_label_or_legend_curve_rug_occlusion",
    "check_leader_crosses_whisker_shaft",
    "check_leader_crosses_whisker_tip",
    "check_leader_endpoint_text_center_collision",
    "check_leader_pierces_data_marker",
    "check_legend_hatch_fill_parity_mismatch",
    "check_legend_reference_line_collision",
    "check_linear_zero_bar_for_ratio_or_hr",
    "check_marker_apex_overlap",
    "check_marker_occludes_adjacent_ci_whisker",
    "check_nd_cell_indistinguishable",
    "check_paired_subpanel_row_drift",
    "check_panel_header_or_footer_margin_collision",
    "check_panel_spine_gutter_overflow",
    "check_phantom_clip_footnote_glyph",
    "check_schematic_arrow_pierces_box",
    "check_stacked_bar_on_log_scale",
    "check_subpanel_x_or_edge_alignment_drift",
    "check_svg_elbow_corner_discontinuity",
    "check_text_halo_whisker_occlusion",
    "check_text_or_halo_refline_or_whisker_occlusion",
    "check_text_overhang_past_figure_rule",
    "check_wcag_nontext_stroke_contrast_low",
    "check_wcag_text_contrast_failure",
]
