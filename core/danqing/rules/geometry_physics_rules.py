"""Full-canvas vector geometry physics & matrix/ratio integrity rules (Danqing v5.1.0)."""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Tuple

from ..color_science import srgb_to_oklab
from . import register_visual_rule

_DOUBLE_GLYPH_RE = re.compile(r"^\s*([●○■□◆◇▲△▼▽★☆▪▸•])\s+\S")
_RATIO_AXIS_RE = re.compile(
    r"(?i)(?<!log\s)(?<!log2\()(?<!log10\()(?<!log\()(?<!ln\()"
    r"\b(?:a?s?HR|hazard\s+ratio|odds\s+ratio|relative\s+risk|rate\s+ratio|subdistribution\s+hr)\b"
)
_LOG_RATIO_EXEMPT_RE = re.compile(r"(?i)\b(?:log2?|log10|ln)\s*\(?\s*(?:a?s?HR|hazard|odds|rr|or)\b")
_ND_TOKENS = frozenset({"nd", "n/d", "not done", "no data", "n/a", "na", "not eval", "not evaluable"})
_EMPTY_MATRIX_TOKENS = _ND_TOKENS | {"-", "—", "–", "·", "0/0"}
_RISK_TABLE_KW_RE = re.compile(r"(?i)\b(?:at\s*risk|risk\s*table|no\.\s*at\s*risk|number\s*at\s*risk|survival|km|kaplan)\b")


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
    description="Flag text bounding boxes intruding >2.0 pt into a sibling data Axes, straddling their own spine, or overflowing canvas margin.",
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
        vis_spines = set(str(s).lower() for s in (ax.get("visible_spines") or []))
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

            # 2. Intrusion into a disjoint sibling data Axes (> 2.0 pt)
            if role in {"axes_text", "yticklabel", "xticklabel", "ylabel", "xlabel"}:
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
                        # Overlapping / twin / inset axes intentionally share space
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

            # 3. Free axes_text straddling its own visible left/right spine unexpectedly
            if role == "axes_text" and (not tn.get("has_bbox", False)):
                vert_inside = float(t_bb[3]) > float(ax_bb[1]) + 1.5 and float(t_bb[1]) < float(ax_bb[3]) - 1.5
                if vert_inside:
                    for side, s_x in (("left", float(ax_bb[0])), ("right", float(ax_bb[2]))):
                        if vis_spines and side not in vis_spines:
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
    return hits


@register_visual_rule(
    "DATA_MARKER_COLLISION_OR_OCCLUSION",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag distinct labeled points/markers in the same Axes (<=25 labeled points, non-UMAP) whose centers are <0.70*(r1+r2) apart.",
)
def check_data_marker_collision(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        if str(ax.get("chart_archetype") or "") == "umap_or_embedding":
            continue
        ax_idx = int(ax.get("axes_index") or 0)
        pts = list(ax.get("plotted_points") or [])
        labeled = [
            p for p in pts
            if str(p.get("label") or "").strip() and not str(p.get("label") or "").strip().startswith("_")
        ]
        if len(labeled) < 2 or len(labeled) > 25:
            continue
        for i in range(len(labeled)):
            p1 = labeled[i]
            r1 = float(p1.get("r_pt") or 0.0)
            if r1 <= 0.2:
                continue
            for j in range(i + 1, len(labeled)):
                p2 = labeled[j]
                if str(p1.get("label")).strip() == str(p2.get("label")).strip():
                    continue
                r2 = float(p2.get("r_pt") or 0.0)
                if r2 <= 0.2:
                    continue
                dist = math.hypot(float(p1["x_pt"]) - float(p2["x_pt"]), float(p1["y_pt"]) - float(p2["y_pt"]))
                thresh = 0.70 * (r1 + r2)
                if dist < thresh:
                    sev = "HIGH" if dist < 0.40 * (r1 + r2) else "WARNING"
                    hits.append({
                        "rule_code": "DATA_MARKER_COLLISION_OR_OCCLUSION",
                        "severity": sev,
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN" if sev == "HIGH" else "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "labels": [str(p1.get("label")), str(p2.get("label"))],
                        "distance_pt": round(dist, 2),
                        "threshold_pt": round(thresh, 2),
                        "detail": (
                            f"Axes[{ax_idx}] markers {p1.get('label')!r} and {p2.get('label')!r} collide: "
                            f"center distance {dist:.2f} pt < 0.70*(r1+r2)={thresh:.2f} pt."
                        ),
                    })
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
                # Skip container boxes enclosing the arrow start as well
                start_inside = (x0 <= sx <= x1) and (y0 <= sy <= y1)
                if start_inside:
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
    description="Flag vertically stacked companion axes whose x-unit mapping drifts >6.0 pt, or side-by-side main panels misaligned >5.0 pt.",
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

            # Case B: Side-by-side main panels with subtle top-edge misalignment
            if (
                float(a.get("axes_area_frac") or 0.0) >= 0.08
                and float(b.get("axes_area_frac") or 0.0) >= 0.08
                and oy >= 0.60 * min(ah, bh)
            ):
                top_diff = abs(float(abb[3]) - float(bbb[3]))
                if 5.0 < top_diff <= 25.0:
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
                            f"by {top_diff:.2f} pt (>5.0 pt)."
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
        # 1. Orphan legend with zero plotted styles/primitives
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
        # 2. Double-glyph legend label (e.g. "● BH q<0.05" next to ● marker handle)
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
        # 3. Distinct labeled plotted categorical style missing from legend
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
    description="Flag matrix/heatmap columns with >=3 rows where 0/N cells contain measured values.",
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
                or (not bool(c.get("has_measured_value", True)))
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
    description="Flag linear-scale vertical bars anchored at y=0 representing multiplicative ratios (HR/sHR/OR/RR).",
)
def check_linear_zero_bar_for_ratio_or_hr(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        if not bool(ax.get("has_barv")):
            continue
        if str(ax.get("yscale") or "linear").lower() != "linear":
            continue
        yl = ax.get("ylim")
        if not isinstance(yl, list) or len(yl) != 2:
            continue
        if abs(float(yl[0])) > 1e-6:
            continue
        label_txt = f"{ax.get('title') or ''} {ax.get('ylabel') or ''} {ax.get('xlabel') or ''}"
        if _LOG_RATIO_EXEMPT_RE.search(label_txt):
            continue
        m = _RATIO_AXIS_RE.search(label_txt)
        if m:
            ax_idx = int(ax.get("axes_index") or 0)
            hits.append({
                "rule_code": "LINEAR_ZERO_BAR_FOR_RATIO_OR_HR",
                "severity": "HIGH",
                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                "line": 1,
                "file": fname,
                "axes_index": ax_idx,
                "matched_term": m.group(0),
                "ylim": list(yl),
                "detail": (
                    f"Axes[{ax_idx}] renders vertical bars on linear y-axis starting at 0 ({yl}) "
                    f"for multiplicative ratio {m.group(0)!r}; use log-scale forest/lollipop centered at 1.0."
                ),
            })
    return hits


__all__ = [
    "check_bidirectional_legend_completeness",
    "check_cross_panel_text_or_spine_intrusion",
    "check_data_marker_collision",
    "check_empty_matrix_column",
    "check_linear_zero_bar_for_ratio_or_hr",
    "check_nd_cell_indistinguishable",
    "check_schematic_arrow_pierces_box",
    "check_subpanel_x_or_edge_alignment_drift",
]
