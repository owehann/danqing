"""Legend-artist parity, marker fill/edge parity, size-key scale parity, diamond aspect parity, y-label row-center drift, and spine-marker clearance rules (Danqing v5.6.0)."""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple
import xml.etree.ElementTree as ET

from . import register_visual_rule

MAX_ROW_CENTER_DRIFT_PT = 1.5
_SIZE_KEY_LABEL_RE = re.compile(
    r"(?:\|Δ[^|]*\||Δρ|size)\s*=\s*(?:\d|\||ρ|\|ρ)|\(\s*(?:sm|small|lg|large)(?:\s*~|\s*[\d.]|\s*\))|\b\d+(?:\.\d+)?\s*%",
    re.IGNORECASE,
)
_SVG_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"


def _svg_tag(el: ET.Element) -> str:
    return el.tag.split("}", 1)[-1]


def _iter_svg_desc(el: ET.Element):
    for ch in el:
        yield ch
        yield from _iter_svg_desc(ch)


def _svg_load_root(svg_path: str) -> Optional[ET.Element]:
    if not svg_path:
        return None
    sp = Path(svg_path)
    if not sp.is_file():
        return None
    try:
        return ET.fromstring(sp.read_bytes())
    except (OSError, ET.ParseError):
        return None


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
        if not leg_handles:
            continue
        if not data_styles:
            arch = str(ax.get("chart_archetype") or "").strip().lower()
            ax_role = str(ax.get("axes_role") or "").strip().lower()
            if arch in ("schematic_or_diagram", "text_or_table_only") or ax_role in ("legend", "colorbar", "schematic"):
                continue
            has_nonstyle_artists = bool(
                (ax.get("bars_pt") or [])
                or (ax.get("heatmap_cells") or [])
                or (ax.get("curve_polylines_pt") or [])
                or (ax.get("hatched_patches") or [])
            )
            if has_nonstyle_artists:
                continue
            non_empty_labels = [
                str(lh.get("label") or "").strip()
                for lh in leg_handles
                if str(lh.get("label") or "").strip() and not str(lh.get("label") or "").strip().startswith("_")
            ]
            if non_empty_labels:
                hits.append(
                    {
                        "rule_code": "LEGEND_ARTIST_PARITY_MISMATCH",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "labels": non_empty_labels,
                        "detail": (
                            f"Axes[{ax_idx}] declares legend handle(s) {non_empty_labels[:5]} "
                            "with zero recorded plotted data_artist_styles."
                        ),
                    }
                )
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

        # [v5.8.0 / V7 P1-1]: Verify explicit non-default legend marker shapes ('h','^','D','s','v','*')
        # exist among ALL plotted points in the owning axes (including label == "" unlabeled points).
        _EXPLICIT_SHAPES = frozenset({"h", "^", "d", "s", "v", "*"})
        ax_role_l = str(ax.get("axes_role") or "").strip().lower()
        has_any_plotted_data = bool(
            (ax.get("plotted_points") or [])
            or (ax.get("data_artist_styles") or [])
            or (ax.get("diamond_patches_pt") or [])
        )
        if (
            has_any_plotted_data
            and arch not in ("schematic_or_diagram", "text_or_table_only")
            and ax_role_l not in ("legend", "colorbar", "schematic")
        ):
            plotted_mks: set[str] = {_norm_marker(ds.get("marker")) for ds in (ax.get("data_artist_styles") or [])}
            plotted_mks.update(_norm_marker(pt.get("marker")) for pt in (ax.get("plotted_points") or []))
            if ax.get("diamond_patches_pt"):
                plotted_mks.add("d")
            seen_missing_mk: set[Tuple[int, str, str]] = set()
            for lh in point_legs:
                mk_l = _norm_marker(lh.get("marker"))
                lbl_l = str(lh.get("label") or "").strip()
                if mk_l in _EXPLICIT_SHAPES and mk_l not in plotted_mks:
                    k_mm = (ax_idx, mk_l, lbl_l)
                    if k_mm not in seen_missing_mk:
                        seen_missing_mk.add(k_mm)
                        hits.append(
                            {
                                "rule_code": "LEGEND_MARKER_PARITY_MISMATCH",
                                "severity": "HIGH",
                                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                                "line": 1,
                                "file": fname,
                                "axes_index": ax_idx,
                                "marker": str(lh.get("marker") or ""),
                                "label": lbl_l,
                                "mismatch_kind": "missing_plotted_marker_shape",
                                "plotted_markers": sorted(m for m in plotted_mks if m not in ("patch", "line")),
                                "detail": (
                                    f"Axes[{ax_idx}] legend handle {lbl_l!r} specifies explicit marker "
                                    f"'{lh.get('marker')}', but no plotted point or artist in this axes uses that shape "
                                    f"(found: {sorted(m for m in plotted_mks if m not in ('patch', 'line'))})."
                                ),
                            }
                        )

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
                # [V4 P1-3]: Also flag distinct edgecolor mismatch when legend declares the same marker shape
                # with a conflicting border color (e.g. solid/hollow colored-border encoding), excluding continuous dotplots.
                same_mk_legs = [lh for lh in point_legs if _norm_marker(lh.get("marker")) == mk]
                conflicting_ec_legs = [
                    lh for lh in same_mk_legs
                    if _norm_style_color(lh.get("edgecolor_hex")) != ec
                    and (
                        _norm_style_color(lh.get("facecolor_hex")) == fc
                        or (_is_hollow_fill(_norm_style_color(lh.get("facecolor_hex"))) and ec not in ("NONE", "#0F172A", "#000000"))
                    )
                ]
                if arch != "heatmap_or_bubble" and conflicting_ec_legs:
                    key_ec = (ax_idx, mk, ec)
                    if key_ec not in emitted:
                        emitted.add(key_ec)
                        hits.append(
                            {
                                "rule_code": "LEGEND_MARKER_PARITY_MISMATCH",
                                "severity": "HIGH",
                                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                                "line": 1,
                                "file": fname,
                                "axes_index": ax_idx,
                                "marker": mk,
                                "mismatch_kind": "edgecolor_mismatch",
                                "plotted_facecolor_hex": fc,
                                "plotted_edgecolor_hex": ec,
                                "legend_handles": [
                                    {"label": str(lh.get("label") or ""), "fc": _norm_style_color(lh.get("facecolor_hex")), "ec": _norm_style_color(lh.get("edgecolor_hex"))}
                                    for lh in conflicting_ec_legs
                                ],
                                "detail": (
                                    f"Axes[{ax_idx}] plots marker '{mk}' (fc={fc}, ec={ec}), "
                                    f"but legend handle(s) for '{mk}' carry conflicting edgecolor(s): "
                                    f"{[_norm_style_color(lh.get('edgecolor_hex')) for lh in conflicting_ec_legs]}."
                                ),
                            }
                        )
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
    # [v5.8.0 / V6 P1-2; v5.9.0 / V4 P2-8]: Check figure_legends handles (incl. hollow points & 'o')
    # matching plotted (marker, facecolor_hex) across ALL figure axes (do NOT skip heatmap_or_bubble axes,
    # since figure legends intentionally summarize markers plotted in matrix panels such as S13!).
    _DARK_OUTLINES = frozenset({"#0F172A", "#000000", "#111827", "#18181B", "#1E293B"})
    _EXPLICIT_SHAPES_FL = frozenset({"h", "^", "d", "s", "v", "*", "o"})
    fig_pts_by_mf: Dict[Tuple[str, str], set[str]] = {}
    for ax in scene.get("axes") or []:
        ax_arch = str(ax.get("chart_archetype") or "")
        for src_lst in (ax.get("plotted_points") or [], ax.get("data_artist_styles") or []):
            for item in src_lst:
                mk_i = _norm_marker(item.get("marker"))
                if mk_i not in _EXPLICIT_SHAPES_FL:
                    continue
                if mk_i == "o" and ax_arch == "heatmap_or_bubble":
                    continue
                fc_i = _norm_style_color(item.get("facecolor_hex"))
                ec_i = _norm_style_color(item.get("edgecolor_hex"))
                fc_key = "HOLLOW" if _is_hollow_fill(fc_i) else fc_i
                fig_pts_by_mf.setdefault((mk_i, fc_key), set()).add(ec_i)
    seen_fl_ec: set[Tuple[int, str, str, str]] = set()
    for fl_i, fl in enumerate(scene.get("figure_legends") or []):
        for lh in fl.get("handles") or []:
            mk_l = _norm_marker(lh.get("marker"))
            if mk_l not in _EXPLICIT_SHAPES_FL:
                continue
            fc_l = _norm_style_color(lh.get("facecolor_hex"))
            ec_l = _norm_style_color(lh.get("edgecolor_hex"))
            fc_key_l = "HOLLOW" if _is_hollow_fill(fc_l) else fc_l
            plotted_ecs = fig_pts_by_mf.get((mk_l, fc_key_l))
            if not plotted_ecs or ec_l in plotted_ecs:
                continue
            # Ignore harmless white anti-overlap halo on solid borderless markers (leg_ec == leg_fc)
            is_harmless_halo = (fc_key_l != "HOLLOW" and ec_l == fc_l and plotted_ecs <= {"#FFFFFF", "NONE"})
            has_dark_conflict = (ec_l in _DARK_OUTLINES) != any(pe in _DARK_OUTLINES for pe in plotted_ecs)
            if is_harmless_halo and not has_dark_conflict:
                continue
            k_fl = (fl_i, mk_l, fc_l, ec_l)
            if k_fl in seen_fl_ec:
                continue
            seen_fl_ec.add(k_fl)
            hits.append(
                {
                    "rule_code": "LEGEND_MARKER_PARITY_MISMATCH",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": -1,
                    "figure_legend_index": fl_i,
                    "marker": str(lh.get("marker") or ""),
                    "label": str(lh.get("label") or ""),
                    "mismatch_kind": "figure_legend_edgecolor_mismatch",
                    "legend_facecolor_hex": fc_l,
                    "legend_edgecolor_hex": ec_l,
                    "plotted_edgecolors": sorted(plotted_ecs),
                    "detail": (
                        f"figure_legend[{fl_i}] handle {lh.get('label')!r} ('{lh.get('marker')}', fc={fc_l}, ec={ec_l}) "
                        f"contradicts plotted points' edgecolor(s): {sorted(plotted_ecs)}."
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


@register_visual_rule(
    "LEGEND_SIZE_KEY_SCALE_MISMATCH",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag numeric bubble/marker size-key legends whose max legend marker radius diverges > 1.6x (area > 2.5x) from plotted scatter radii.",
)
def check_legend_size_key_scale_mismatch(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    live_checked_axes: set[int] = set()
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        leg_handles = list(ax.get("legend_handles") or [])
        size_legs = [
            lh for lh in leg_handles
            if _SIZE_KEY_LABEL_RE.search(str(lh.get("label") or ""))
            and _norm_marker(lh.get("marker")) not in ("patch", "line", "|", "_")
        ]
        if not size_legs:
            continue
        leg_radii = []
        for lh in size_legs:
            rv = lh.get("radius_pt")
            if rv is None and lh.get("markersize_pt") is not None:
                rv = 0.5 * float(lh["markersize_pt"])
            if isinstance(rv, (int, float)) and float(rv) > 0.0:
                leg_radii.append(float(rv))
        plotted_radii = [
            float(p["r_pt"]) for p in (ax.get("plotted_points") or [])
            if not p.get("from_curve") and isinstance(p.get("r_pt"), (int, float)) and float(p["r_pt"]) > 0.0
        ]
        if not plotted_radii:
            sr = ax.get("plotted_size_range_pt") or []
            if len(sr) == 2 and all(isinstance(v, (int, float)) and float(v) > 0.0 for v in sr):
                plotted_radii = [float(sr[0]), float(sr[1])]
        if leg_radii and plotted_radii:
            live_checked_axes.add(ax_idx)
            max_leg_r = max(leg_radii)
            max_plt_r = max(plotted_radii)
            r_ratio = max(max_plt_r / max_leg_r, max_leg_r / max_plt_r)
            if r_ratio > 1.6:
                hits.append({
                    "rule_code": "LEGEND_SIZE_KEY_SCALE_MISMATCH",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "max_legend_r_pt": round(max_leg_r, 2),
                    "max_plotted_r_pt": round(max_plt_r, 2),
                    "radius_ratio": round(r_ratio, 2),
                    "area_ratio": round(r_ratio * r_ratio, 2),
                    "detail": (
                        f"Axes[{ax_idx}] numeric size-key legend max radius ({max_leg_r:.2f} pt) "
                        f"diverges {r_ratio:.2f}x ({r_ratio * r_ratio:.2f}x area) from plotted max radius ({max_plt_r:.2f} pt)."
                    ),
                })

    # SVG fallback for legacy scene_graphs lacking radius_pt / plotted_points.r_pt
    svg_root = _svg_load_root(str(scene.get("_svg_path") or ""))
    if svg_root is not None:
        def_r: Dict[str, float] = {}
        for el in _iter_svg_desc(svg_root):
            if _svg_tag(el) == "path" and el.get("id"):
                m_c = re.match(r"^\s*M\s+0\s+([0-9.]+)\s+C\s", el.get("d") or "")
                if m_c:
                    def_r[str(el.get("id"))] = float(m_c.group(1))
        if def_r:
            for ax_el in _iter_svg_desc(svg_root):
                agid = str(ax_el.get("id") or "")
                if _svg_tag(ax_el) != "g" or not agid.startswith("axes_"):
                    continue
                try:
                    svg_ax_idx = int(agid.split("_", 1)[1]) - 1
                except ValueError:
                    svg_ax_idx = 0
                if svg_ax_idx in live_checked_axes:
                    continue
                pc_rs: List[float] = []
                for el in _iter_svg_desc(ax_el):
                    if _svg_tag(el) == "g" and str(el.get("id") or "").startswith("PathCollection_"):
                        for p in _iter_svg_desc(el):
                            if _svg_tag(p) == "path":
                                d_s = p.get("d") or ""
                                if "C" in d_s:
                                    coords = [(float(x), float(y)) for x, y in re.findall(r"([0-9.eE+-]+)\s+([0-9.eE+-]+)", d_s)]
                                    if coords:
                                        xs_c = [c[0] for c in coords]
                                        ys_c = [c[1] for c in coords]
                                        r_c = 0.25 * ((max(xs_c) - min(xs_c)) + (max(ys_c) - min(ys_c)))
                                        if r_c > 0.2:
                                            pc_rs.append(r_c)
                if not pc_rs:
                    continue
                for leg in _iter_svg_desc(ax_el):
                    lgid = str(leg.get("id") or "")
                    if _svg_tag(leg) != "g" or not lgid.startswith("legend_"):
                        continue
                    l_txt = " ".join((t.text or "").strip() for t in _iter_svg_desc(leg) if _svg_tag(t) == "text" and (t.text or "").strip())
                    if not _SIZE_KEY_LABEL_RE.search(l_txt):
                        continue
                    l_rs = [
                        def_r[(u.get(_SVG_XLINK_HREF) or u.get("href") or "").lstrip("#")]
                        for u in _iter_svg_desc(leg)
                        if _svg_tag(u) == "use" and (u.get(_SVG_XLINK_HREF) or u.get("href") or "").lstrip("#") in def_r
                    ]
                    if not l_rs:
                        continue
                    max_leg_r = max(l_rs)
                    max_plt_r = max(pc_rs)
                    r_ratio = max(max_plt_r / max_leg_r, max_leg_r / max_plt_r)
                    if r_ratio > 1.6:
                        hits.append({
                            "rule_code": "LEGEND_SIZE_KEY_SCALE_MISMATCH",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": svg_ax_idx,
                            "legend_id": lgid,
                            "max_legend_r_pt": round(max_leg_r, 2),
                            "max_plotted_r_pt": round(max_plt_r, 2),
                            "radius_ratio": round(r_ratio, 2),
                            "area_ratio": round(r_ratio * r_ratio, 2),
                            "detail": (
                                f"Axes[{svg_ax_idx}] {lgid} numeric size-key max radius ({max_leg_r:.2f} pt) "
                                f"diverges {r_ratio:.2f}x ({r_ratio * r_ratio:.2f}x area) from plotted max radius ({max_plt_r:.2f} pt)."
                            ),
                        })
    return hits


@register_visual_rule(
    "LEGEND_DIAMOND_ASPECT_PARITY",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag legend diamond markers whose rendered W/H aspect ratio deviates from 1.0 by > 15% (> 1.15 or < 0.87).",
)
def check_legend_diamond_aspect_parity(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    live_checked_count_by_ax: Dict[int, int] = {}
    live_fig_checked_count = 0

    def _check_handles(handles: List[Mapping[str, Any]], scope: str, ax_idx: int) -> int:
        checked_n = 0
        for lh in handles:
            ar = lh.get("marker_aspect_ratio")
            if isinstance(ar, (int, float)) and not isinstance(ar, bool):
                checked_n += 1
                ar_f = float(ar)
                if ar_f > 1.15 or ar_f < 0.87:
                    hits.append({
                        "rule_code": "LEGEND_DIAMOND_ASPECT_PARITY",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "scope": scope,
                        "label": str(lh.get("label") or ""),
                        "aspect_ratio": round(ar_f, 3),
                        "detail": (
                            f"{scope} diamond handle {lh.get('label')!r} has distorted aspect ratio "
                            f"W/H={ar_f:.3f} (allowed [0.87, 1.15])."
                        ),
                    })
        return checked_n

    for ax in scene.get("axes") or []:
        ax_idx_d = int(ax.get("axes_index") or 0)
        cn = _check_handles(list(ax.get("legend_handles") or []), f"Axes[{ax_idx_d}]", ax_idx_d)
        if cn > 0:
            live_checked_count_by_ax[ax_idx_d] = live_checked_count_by_ax.get(ax_idx_d, 0) + cn
    for fl_i, fl in enumerate(scene.get("figure_legends") or []):
        live_fig_checked_count += _check_handles(list(fl.get("handles") or []), f"figure_legend[{fl_i}]", -1)

    def _parse_svg_poly_pts(d_s: str) -> List[Tuple[float, float]]:
        pts: List[Tuple[float, float]] = []
        cx, cy = 0.0, 0.0
        for m_cmd in re.finditer(
            r"([MLHVmlhv])\s*(-?[0-9.eE+-]+)(?:[\s,]+(-?[0-9.eE+-]+))?",
            d_s,
        ):
            cmd = m_cmd.group(1)
            v1 = float(m_cmd.group(2))
            v2_s = m_cmd.group(3)
            if cmd in ("H", "h"):
                cx = (cx + v1) if cmd == "h" else v1
                pts.append((cx, cy))
            elif cmd in ("V", "v"):
                cy = (cy + v1) if cmd == "v" else v1
                pts.append((cx, cy))
            elif v2_s is not None:
                vy = float(v2_s)
                if cmd in ("m", "l") and pts:
                    cx += v1
                    cy += vy
                else:
                    cx, cy = v1, vy
                pts.append((cx, cy))
        return pts

    svg_root = _svg_load_root(str(scene.get("_svg_path") or ""))
    if svg_root is not None:
        owner_map: Dict[int, int] = {}
        for ax_el in _iter_svg_desc(svg_root):
            agid = str(ax_el.get("id") or "")
            if _svg_tag(ax_el) == "g" and agid.startswith("axes_"):
                try:
                    svg_ax_i = int(agid.split("_", 1)[1]) - 1
                except ValueError:
                    svg_ax_i = 0
                for sub_el in _iter_svg_desc(ax_el):
                    if _svg_tag(sub_el) == "g" and str(sub_el.get("id") or "").startswith("legend_"):
                        owner_map[id(sub_el)] = svg_ax_i
        # [V4 P2-8 v5.9.0]: Track per-handle SVG diamond count vs live checked count so 1 live handle never masks an unchecked SVG diamond!
        svg_seen_by_ax: Dict[int, int] = {}
        svg_seen_fig = 0
        for el in _iter_svg_desc(svg_root):
            lgid = str(el.get("id") or "")
            if _svg_tag(el) != "g" or not lgid.startswith("legend_"):
                continue
            own_ax = owner_map.get(id(el), -1)
            for ch in _iter_svg_desc(el):
                if _svg_tag(ch) != "path":
                    continue
                d_s = ch.get("d") or ""
                if "C" in d_s or "c" in d_s:
                    continue
                pts = _parse_svg_poly_pts(d_s)
                if len(pts) >= 5 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
                    pts = pts[:-1]
                if len(pts) != 4:
                    continue
                xs_d, ys_d = [p[0] for p in pts], [p[1] for p in pts]
                w_d, h_d = max(xs_d) - min(xs_d), max(ys_d) - min(ys_d)
                if w_d <= 0.8 or h_d <= 0.8:
                    continue
                mx_d, my_d = 0.5 * (max(xs_d) + min(xs_d)), 0.5 * (max(ys_d) + min(ys_d))
                nv_d = sum(1 for x, y in pts if abs(x - mx_d) < 0.15 * w_d and abs(y - my_d) > 0.35 * h_d)
                nh_d = sum(1 for x, y in pts if abs(y - my_d) < 0.15 * h_d and abs(x - mx_d) > 0.35 * w_d)
                if nv_d == 2 and nh_d == 2:
                    if own_ax >= 0:
                        idx_svg_d = svg_seen_by_ax.get(own_ax, 0)
                        svg_seen_by_ax[own_ax] = idx_svg_d + 1
                        if idx_svg_d < live_checked_count_by_ax.get(own_ax, 0):
                            continue
                    else:
                        idx_svg_d = svg_seen_fig
                        svg_seen_fig += 1
                        if idx_svg_d < live_fig_checked_count:
                            continue
                    ar_f = w_d / h_d
                    if ar_f > 1.15 or ar_f < 0.87:
                        hits.append({
                            "rule_code": "LEGEND_DIAMOND_ASPECT_PARITY",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": own_ax,
                            "legend_id": lgid,
                            "aspect_ratio": round(ar_f, 3),
                            "width_pt": round(w_d, 3),
                            "height_pt": round(h_d, 3),
                            "detail": (
                                f"{lgid} diamond patch has distorted aspect ratio "
                                f"W/H={ar_f:.3f} (W={w_d:.2f} pt, H={h_d:.2f} pt; allowed [0.87, 1.15])."
                            ),
                        })
    return hits
