"""Legend-artist parity, marker fill parity, y-label row-center drift, and spine-marker clearance rules (Danqing v5.3.0)."""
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


def _is_hollow_fill(fc: str) -> bool:
    return fc in ("NONE", "#FFFFFF", "#FDFDFD", "#FEFEFE")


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
        unlabeled_styles: List[Mapping[str, Any]] = []
        for ds in data_styles:
            lbl = str(ds.get("label") or "").strip()
            if lbl and not lbl.startswith("_") and not bool(ds.get("unlabeled", False)):
                by_label.setdefault(lbl, []).append(ds)
            elif bool(ds.get("unlabeled", False)) or not lbl:
                unlabeled_styles.append(ds)
        # Skip strict by-label check when axes relies solely on custom proxy legend + unlabeled scatter/lines
        if by_label:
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
    "LEGEND_MARKER_PARITY_MISMATCH",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag solid-filled plotted scatter/line markers whose marker shape appears ONLY as hollow handles in the legend (proxy-legend solid vs hollow mismatch).",
)
def check_legend_marker_parity_mismatch(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        leg_handles = list(ax.get("legend_handles") or [])
        if not leg_handles:
            continue
        # Only inspect point markers (skip pure lines/patches)
        point_legs = [
            lh for lh in leg_handles
            if _norm_marker(lh.get("marker")) not in ("patch", "line", "|", "_")
        ]
        if not point_legs:
            continue
        arch = str(ax.get("chart_archetype") or "")
        # Group legend handles by (marker, edgecolor_hex) so distinct hollow outlines (e.g. dotplot '0% expr.'
        # ec=#94A3B8 vs continuous colormap bubbles ec=#0F172A) never false-positive.
        leg_by_mk_ec: Dict[Tuple[str, str], List[Mapping[str, Any]]] = {}
        for lh in point_legs:
            leg_by_mk_ec.setdefault(
                (_norm_marker(lh.get("marker")), _norm_style_color(lh.get("edgecolor_hex"))),
                [],
            ).append(lh)

        # Gather plotted point marker styles from data_artist_styles (incl. unlabeled) AND plotted_points
        seen_styles: set[Tuple[str, str, str]] = set()
        candidates: List[Tuple[str, str, str]] = []
        for ds in ax.get("data_artist_styles") or []:
            mk = _norm_marker(ds.get("marker"))
            if mk in ("patch", "line", "|", "_"):
                continue
            fc = _norm_style_color(ds.get("facecolor_hex"))
            ec = _norm_style_color(ds.get("edgecolor_hex"))
            sig = (mk, fc, ec)
            if sig not in seen_styles:
                seen_styles.add(sig)
                candidates.append(sig)
        for pt in ax.get("plotted_points") or []:
            mk = _norm_marker(pt.get("marker"))
            if mk in ("patch", "line", "|", "_"):
                continue
            fc = _norm_style_color(pt.get("facecolor_hex"))
            ec = _norm_style_color(pt.get("edgecolor_hex"))
            sig = (mk, fc, ec)
            if sig not in seen_styles:
                seen_styles.add(sig)
                candidates.append(sig)

        # Skip continuous colormap dotplots whose fills vary widely across >=5 shades with a different edge color
        distinct_fcs_by_ec: Dict[str, set[str]] = {}
        for _mk_c, fc_c, ec_c in candidates:
            if not _is_hollow_fill(fc_c):
                distinct_fcs_by_ec.setdefault(ec_c, set()).add(fc_c)

        emitted: set[Tuple[int, str, str]] = set()
        for mk, fc, ec in candidates:
            if _is_hollow_fill(fc):
                continue
            if arch == "heatmap_or_bubble" and len(distinct_fcs_by_ec.get(ec, ())) >= 5 and fc != ec:
                continue
            matching_legs = leg_by_mk_ec.get((mk, ec))
            if not matching_legs:
                continue
            # Check if ANY legend handle for this (marker, edgecolor) matches filled facecolor (or is non-hollow)
            has_filled_leg = any(
                not _is_hollow_fill(_norm_style_color(lh.get("facecolor_hex")))
                and (
                    _norm_style_color(lh.get("facecolor_hex")) == fc
                    or arch == "heatmap_or_bubble"
                )
                for lh in matching_legs
            )
            if has_filled_leg:
                continue
            has_any_nonhollow = any(not _is_hollow_fill(_norm_style_color(lh.get("facecolor_hex"))) for lh in matching_legs)
            mismatch_kind = "fill_color_mismatch" if has_any_nonhollow else "solid_vs_hollow_mismatch"
            key = (ax_idx, mk, ec)
            if key in emitted:
                continue
            emitted.add(key)
            hits.append(
                {
                    "rule_code": "LEGEND_MARKER_PARITY_MISMATCH",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "marker": mk,
                    "mismatch_kind": mismatch_kind,
                    "plotted_facecolor_hex": fc,
                    "plotted_edgecolor_hex": ec,
                    "legend_handles": [
                        {"label": str(lh.get("label") or ""), "fc": _norm_style_color(lh.get("facecolor_hex")), "ec": _norm_style_color(lh.get("edgecolor_hex"))}
                        for lh in matching_legs
                    ],
                    "detail": (
                        f"Axes[{ax_idx}] plots solid filled marker '{mk}' (fc={fc}, ec={ec}), "
                        f"but matching legend handle(s) for ('{mk}', ec={ec}) disagree in fill ({mismatch_kind})."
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
