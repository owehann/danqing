"""Legend-artist parity, y-label row-center drift, and spine-marker clearance rules (Danqing v5.0)."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Tuple

from . import register_visual_rule

MAX_ROW_CENTER_DRIFT_PT = 1.5


def _norm_style_color(val: Any) -> str:
    s = str(val or "").strip().upper()
    if s in ("", "NONE", "TRANSPARENT"):
        return "NONE"
    return s


def _norm_marker(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s in ("", "none", " ", "patch"):
        return "patch"
    return s


@register_visual_rule(
    "LEGEND_ARTIST_PARITY_MISMATCH",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Verify legend handles match plotted data artists in (marker, facecolor, edgecolor, hatch).",
)
def check_legend_artist_parity(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        leg_handles = list(ax.get("legend_handles") or [])
        data_styles = list(ax.get("data_artist_styles") or [])
        if not leg_handles or not data_styles:
            continue
        by_label: Dict[str, List[Mapping[str, Any]]] = {}
        for ds in data_styles:
            lbl = str(ds.get("label") or "").strip()
            if lbl and not lbl.startswith("_"):
                by_label.setdefault(lbl, []).append(ds)
        for lh in leg_handles:
            lbl = str(lh.get("label") or "").strip()
            if not lbl or lbl.startswith("_"):
                continue
            matched = by_label.get(lbl)
            if not matched:
                # Legend item with zero matching labeled plotted artist
                hits.append(
                    {
                        "rule_code": "LEGEND_ARTIST_PARITY_MISMATCH",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "label": lbl,
                        "detail": f"Axes[{ax_idx}] legend handle {lbl!r} has no matching plotted data artist.",
                    }
                )
                continue
            l_fc = _norm_style_color(lh.get("facecolor_hex"))
            l_ec = _norm_style_color(lh.get("edgecolor_hex"))
            l_mk = _norm_marker(lh.get("marker"))
            l_ht = str(lh.get("hatch") or "").strip()
            l_sig: Tuple[str, str, str, str] = (l_mk, l_fc, l_ec, l_ht)
            ok = False
            for ds in matched:
                d_sig = (
                    _norm_marker(ds.get("marker")),
                    _norm_style_color(ds.get("facecolor_hex")),
                    _norm_style_color(ds.get("edgecolor_hex")),
                    str(ds.get("hatch") or "").strip(),
                )
                # Treat patch vs bar/hist rectangle flexibly if colors & hatch match
                if l_sig == d_sig:
                    ok = True
                    break
                if (l_fc == d_sig[1] and l_ec == d_sig[2] and l_ht == d_sig[3]) and ("patch" in (l_mk, d_sig[0])):
                    ok = True
                    break
            if not ok:
                d0 = matched[0]
                hits.append(
                    {
                        "rule_code": "LEGEND_ARTIST_PARITY_MISMATCH",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "label": lbl,
                        "legend_style": {"marker": l_mk, "facecolor_hex": l_fc, "edgecolor_hex": l_ec, "hatch": l_ht},
                        "data_style": {
                            "marker": _norm_marker(d0.get("marker")),
                            "facecolor_hex": _norm_style_color(d0.get("facecolor_hex")),
                            "edgecolor_hex": _norm_style_color(d0.get("edgecolor_hex")),
                            "hatch": str(d0.get("hatch") or "").strip(),
                        },
                        "detail": (
                            f"Axes[{ax_idx}] legend handle {lbl!r} style (marker={l_mk}, fc={l_fc}, ec={l_ec}, hatch={l_ht!r}) "
                            f"mismatches plotted artist (marker={_norm_marker(d0.get('marker'))}, "
                            f"fc={_norm_style_color(d0.get('facecolor_hex'))}, ec={_norm_style_color(d0.get('edgecolor_hex'))}, "
                            f"hatch={str(d0.get('hatch') or '').strip()!r})."
                        ),
                    }
                )
    return hits


@register_visual_rule(
    "YLABEL_ROW_CENTER_DRIFT",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag y-axis/row labels shifted > 1.5 pt from their paired plotted row center.",
)
def check_ylabel_row_center_drift(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        for rc in ax.get("row_centers") or []:
            drift = abs(float(rc.get("drift_pt") or 0.0))
            if drift > MAX_ROW_CENTER_DRIFT_PT + 1e-6:
                hits.append(
                    {
                        "rule_code": "YLABEL_ROW_CENTER_DRIFT",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "row_index": int(rc.get("row_index") or 0),
                        "label": str(rc.get("label") or ""),
                        "drift_pt": round(drift, 2),
                        "detail": (
                            f"Axes[{ax_idx}] row label {rc.get('label')!r} center "
                            f"({float(rc.get('label_y_pt') or 0.0):.2f} pt) drifts {drift:.2f} pt "
                            f"from data row center ({float(rc.get('data_y_pt') or 0.0):.2f} pt; limit {MAX_ROW_CENTER_DRIFT_PT:.1f} pt)."
                        ),
                    }
                )
    return hits


@register_visual_rule(
    "SPINE_MARKER_BISECTION",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag plotted markers whose center-to-spine clearance is < 0.85 * r OR edge-to-spine clearance is < 0.8 pt.",
)
def check_spine_marker_bisection(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        for sc in ax.get("spine_clearances") or []:
            cl = float(sc.get("min_clearance_pt") or 0.0)
            mr = float(sc.get("marker_radius_pt") or 0.0)
            edge_gap = cl - mr
            if bool(sc.get("bisected")) or (mr > 0.2 and edge_gap < 0.8):
                hits.append(
                    {
                        "rule_code": "SPINE_MARKER_BISECTION",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "side": str(sc.get("side") or ""),
                        "min_clearance_pt": round(cl, 2),
                        "edge_clearance_pt": round(edge_gap, 2),
                        "marker_radius_pt": round(mr, 2),
                        "detail": (
                            f"Axes[{ax_idx}] marker bisects/grazes {sc.get('side')} spine "
                            f"(center_clearance={cl:.2f} pt, edge_gap={edge_gap:.2f} pt, r={mr:.2f} pt)."
                        ),
                    }
                )
    return hits
