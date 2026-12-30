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
        # [P1-13 v6.0.0]: Audit legend entries even when plotted artists are unlabeled!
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
        elif unlabeled_styles and str(ax.get("chart_archetype") or "").strip().lower() not in ("heatmap_or_bubble", "schematic_or_diagram", "text_or_table_only"):
            ul_sigs = [
                (
                    _norm_marker(ds.get("marker")),
                    _norm_style_color(ds.get("facecolor_hex")),
                    _norm_style_color(ds.get("edgecolor_hex")),
                    str(ds.get("hatch") or "").strip(),
                )
                for ds in unlabeled_styles
            ]
            # Also accept raw plotted_points styles when scatter calls are unlabeled
            for pt in (ax.get("plotted_points") or []):
                ul_sigs.append(
                    (
                        _norm_marker(pt.get("marker")),
                        _norm_style_color(pt.get("facecolor_hex")),
                        _norm_style_color(pt.get("edgecolor_hex")),
                        "",
                    )
                )
            _NEUTRAL_KEY_INKS = frozenset({"#0F172A", "#000000", "#111827", "#18181B", "#1E293B", "#334155", "#4F545C", "#475569"})
            has_hollow_leg_by_mk = {
                _norm_marker(lh2.get("marker"))
                for lh2 in leg_handles
                if _is_hollow_fill(_norm_style_color(lh2.get("facecolor_hex")))
            }
            for lh in leg_handles:
                lbl = str(lh.get("label") or "").strip()
                if not lbl or lbl.startswith("_"):
                    continue
                l_fc = _norm_style_color(lh.get("facecolor_hex"))
                l_ec = _norm_style_color(lh.get("edgecolor_hex"))
                l_mk = _norm_marker(lh.get("marker"))
                l_ht = str(lh.get("hatch") or "").strip()
                # Ignore size-key / hatch-only / reference-line proxy keys without solid color encoding
                if _SIZE_KEY_LABEL_RE.search(lbl) or l_mk in ("line", "|", "_"):
                    continue
                # Allow orthogonal filled-vs-open fill-state key (neutral dark ink paired with hollow legend handle
                # when plotted data actually contains BOTH filled and hollow markers of the same shape).
                if (
                    l_fc in _NEUTRAL_KEY_INKS
                    and l_mk in has_hollow_leg_by_mk
                    and any(ds_s[0] == l_mk and not _is_hollow_fill(ds_s[1]) and ds_s[1] != "NONE" for ds_s in ul_sigs)
                    and any(ds_s[0] == l_mk and _is_hollow_fill(ds_s[1]) for ds_s in ul_sigs)
                ):
                    continue
                l_sig_u = (l_mk, l_fc, l_ec, l_ht)
                matched_u = any(
                    l_sig_u == ds_s
                    or (l_fc == ds_s[1] and l_ec == ds_s[2] and l_ht == ds_s[3] and "patch" in (l_mk, ds_s[0]))
                    for ds_s in ul_sigs
                )
                if not matched_u and l_fc != "NONE" and not _is_hollow_fill(l_fc):
                    # Allow match when at least one unlabeled artist shares marker + facecolor
                    if not any(ds_s[0] == l_mk and ds_s[1] == l_fc for ds_s in ul_sigs):
                        hits.append(
                            {
                                "rule_code": "LEGEND_ARTIST_PARITY_MISMATCH",
                                "severity": "HIGH",
                                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                                "line": 1,
                                "file": fname,
                                "axes_index": ax_idx,
                                "label": lbl,
                                "detail": (
                                    f"Axes[{ax_idx}] legend handle {lbl!r} (marker={l_mk}, fc={l_fc}, ec={l_ec}) "
                                    "matches zero unlabeled plotted data artists."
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
            min_leg_r, max_leg_r = min(leg_radii), max(leg_radii)
            min_plt_r, max_plt_r = min(plotted_radii), max(plotted_radii)
            max_ratio = max(max_plt_r / max_leg_r, max_leg_r / max_plt_r)
            min_ratio = max(min_plt_r / min_leg_r, min_leg_r / min_plt_r)
            r_ratio = max(max_ratio, min_ratio)
            if r_ratio > 1.6:
                bound_lbl = "min" if min_ratio > max_ratio else "max"
                leg_ref = min_leg_r if bound_lbl == "min" else max_leg_r
                plt_ref = min_plt_r if bound_lbl == "min" else max_plt_r
                hits.append({
                    "rule_code": "LEGEND_SIZE_KEY_SCALE_MISMATCH",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "bound_checked": bound_lbl,
                    "min_legend_r_pt": round(min_leg_r, 2),
                    "max_legend_r_pt": round(max_leg_r, 2),
                    "min_plotted_r_pt": round(min_plt_r, 2),
                    "max_plotted_r_pt": round(max_plt_r, 2),
                    "radius_ratio": round(r_ratio, 2),
                    "area_ratio": round(r_ratio * r_ratio, 2),
                    "detail": (
                        f"Axes[{ax_idx}] numeric size-key legend {bound_lbl} radius ({leg_ref:.2f} pt) "
                        f"diverges {r_ratio:.2f}x ({r_ratio * r_ratio:.2f}x area) from plotted {bound_lbl} radius ({plt_ref:.2f} pt)."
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
                    min_leg_r, max_leg_r = min(l_rs), max(l_rs)
                    min_plt_r, max_plt_r = min(pc_rs), max(pc_rs)
                    max_ratio = max(max_plt_r / max_leg_r, max_leg_r / max_plt_r)
                    min_ratio = max(min_plt_r / min_leg_r, min_leg_r / min_plt_r)
                    r_ratio = max(max_ratio, min_ratio)
                    if r_ratio > 1.6:
                        bound_lbl = "min" if min_ratio > max_ratio else "max"
                        leg_ref = min_leg_r if bound_lbl == "min" else max_leg_r
                        plt_ref = min_plt_r if bound_lbl == "min" else max_plt_r
                        hits.append({
                            "rule_code": "LEGEND_SIZE_KEY_SCALE_MISMATCH",
                            "severity": "HIGH",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": fname,
                            "axes_index": svg_ax_idx,
                            "legend_id": lgid,
                            "bound_checked": bound_lbl,
                            "min_legend_r_pt": round(min_leg_r, 2),
                            "max_legend_r_pt": round(max_leg_r, 2),
                            "min_plotted_r_pt": round(min_plt_r, 2),
                            "max_plotted_r_pt": round(max_plt_r, 2),
                            "radius_ratio": round(r_ratio, 2),
                            "area_ratio": round(r_ratio * r_ratio, 2),
                            "detail": (
                                f"Axes[{svg_ax_idx}] {lgid} numeric size-key {bound_lbl} radius ({leg_ref:.2f} pt) "
                                f"diverges {r_ratio:.2f}x ({r_ratio * r_ratio:.2f}x area) from plotted {bound_lbl} radius ({plt_ref:.2f} pt)."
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
    live_checked_bboxes_by_ax: Dict[int, List[Tuple[float, float]]] = {}
    live_fig_checked_bboxes: List[Tuple[float, float]] = []

    def _check_handles(handles: List[Mapping[str, Any]], scope: str, ax_idx: int) -> List[Tuple[float, float]]:
        checked_centers: List[Tuple[float, float]] = []
        for lh in handles:
            ar = lh.get("marker_aspect_ratio")
            if isinstance(ar, (int, float)) and not isinstance(ar, bool):
                dbb = lh.get("diamond_bbox_pt")
                if isinstance(dbb, (list, tuple)) and len(dbb) == 4:
                    checked_centers.append((0.5 * (float(dbb[0]) + float(dbb[2])), 0.5 * (float(dbb[1]) + float(dbb[3]))))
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
        return checked_centers

    for ax in scene.get("axes") or []:
        ax_idx_d = int(ax.get("axes_index") or 0)
        cc = _check_handles(list(ax.get("legend_handles") or []), f"Axes[{ax_idx_d}]", ax_idx_d)
        if cc:
            live_checked_bboxes_by_ax.setdefault(ax_idx_d, []).extend(cc)
    for fl_i, fl in enumerate(scene.get("figure_legends") or []):
        live_fig_checked_bboxes.extend(_check_handles(list(fl.get("handles") or []), f"figure_legend[{fl_i}]", -1))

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
        vb_parts = str(svg_root.get("viewBox") or "").split()
        vb_w = float(vb_parts[2]) if len(vb_parts) == 4 else 0.0
        vb_h = float(vb_parts[3]) if len(vb_parts) == 4 else 0.0
        _tw_in = scene.get("target_width_in")
        if isinstance(_tw_in, (int, float)) and not isinstance(_tw_in, bool) and float(_tw_in) > 0.0 and vb_w > 0.0:
            svg_scale = (float(_tw_in) * 72.0) / vb_w
        else:
            _sf = scene.get("scale_factor")
            svg_scale = float(_sf) if isinstance(_sf, (int, float)) and not isinstance(_sf, bool) and float(_sf) > 0.0 else 1.0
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
        # [V4 P2-2 v5.10.0]: Match SVG diamonds against live-checked handles strictly by bbox/centroid proximity (never blind index slicing!)
        used_ax_live: Dict[int, set[int]] = {}
        used_fig_live: set[int] = set()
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
                    cx_mpl = mx_d * svg_scale
                    cy_mpl = ((vb_h - my_d) if vb_h > 0.0 else my_d) * svg_scale
                    if own_ax >= 0:
                        live_list = live_checked_bboxes_by_ax.get(own_ax, [])
                        used_set = used_ax_live.setdefault(own_ax, set())
                    else:
                        live_list = live_fig_checked_bboxes
                        used_set = used_fig_live
                    matched_idx = None
                    for li, (lx, ly) in enumerate(live_list):
                        if li in used_set:
                            continue
                        if math.hypot(lx - cx_mpl, ly - cy_mpl) <= 2.5:
                            matched_idx = li
                            break
                    if matched_idx is not None:
                        used_set.add(matched_idx)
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
                            "width_pt": round(w_d * svg_scale, 3),
                            "height_pt": round(h_d * svg_scale, 3),
                            "detail": (
                                f"{lgid} diamond patch has distorted aspect ratio "
                                f"W/H={ar_f:.3f} (W={w_d * svg_scale:.2f} pt, H={h_d * svg_scale:.2f} pt; allowed [0.87, 1.15])."
                            ),
                        })
    return hits


def _sample_svg_path_poly_dense(d_s: str) -> List[Tuple[float, float]]:
    tokens = re.findall(r"[MLHVCZmlhvcz]|-?[0-9.eE+-]+", d_s)
    pts: List[Tuple[float, float]] = []
    idx = 0
    cmd = ""
    cx = cy = sx = sy = 0.0
    while idx < len(tokens):
        if tokens[idx].isalpha():
            cmd = tokens[idx]
            idx += 1
            if cmd in ("Z", "z"):
                cx, cy = sx, sy
            continue
        if cmd in ("M", "L") and idx + 1 < len(tokens):
            cx, cy = float(tokens[idx]), float(tokens[idx + 1])
            idx += 2
            if cmd == "M":
                sx, sy = cx, cy
                cmd = "L"
            pts.append((cx, cy))
        elif cmd in ("m", "l") and idx + 1 < len(tokens):
            cx += float(tokens[idx])
            cy += float(tokens[idx + 1])
            idx += 2
            if cmd == "m":
                sx, sy = cx, cy
                cmd = "l"
            pts.append((cx, cy))
        elif cmd in ("H", "h"):
            v = float(tokens[idx])
            idx += 1
            cx = (cx + v) if cmd == "h" else v
            pts.append((cx, cy))
        elif cmd in ("V", "v"):
            v = float(tokens[idx])
            idx += 1
            cy = (cy + v) if cmd == "v" else v
            pts.append((cx, cy))
        elif cmd in ("C", "c") and idx + 5 < len(tokens):
            vals = [float(tokens[idx + k]) for k in range(6)]
            idx += 6
            if cmd == "c":
                x1, y1, x2, y2, x3, y3 = cx + vals[0], cy + vals[1], cx + vals[2], cy + vals[3], cx + vals[4], cy + vals[5]
            else:
                x1, y1, x2, y2, x3, y3 = vals
            for step in range(1, 6):
                t = step / 5.0
                mt = 1.0 - t
                pts.append((
                    mt**3 * cx + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x3,
                    mt**3 * cy + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y3,
                ))
            cx, cy = x3, y3
        else:
            idx += 1
    dedup: List[Tuple[float, float]] = []
    for px, py in pts:
        if not dedup or math.hypot(px - dedup[-1][0], py - dedup[-1][1]) > 1e-6:
            dedup.append((px, py))
    if len(dedup) >= 2 and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) <= 1e-6:
        dedup.pop()
    return dedup


def _is_convex_poly(poly: List[Tuple[float, float]]) -> bool:
    n = len(poly)
    if n < 3:
        return False
    sign = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        x2, y2 = poly[(i + 2) % n]
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if abs(cross) <= 1e-7:
            continue
        if sign == 0.0:
            sign = 1.0 if cross > 0.0 else -1.0
        elif (cross > 0.0) != (sign > 0.0):
            return False
    return sign != 0.0


def _clipped_inset_poly_area(poly: List[Tuple[float, float]], planes: List[Tuple[float, float, float]]) -> float:
    """Clip polygon against inward half-planes (nx*x + ny*y >= c) and return shoelace area."""
    pts = list(poly)
    for nx, ny, c in planes:
        if len(pts) < 3:
            return 0.0
        out: List[Tuple[float, float]] = []
        n = len(pts)
        for i in range(n):
            ax, ay = pts[i]
            bx, by = pts[(i + 1) % n]
            da = nx * ax + ny * ay - c
            db = nx * bx + ny * by - c
            in_a = da >= -1e-9
            in_b = db >= -1e-9
            if in_a and in_b:
                out.append((bx, by))
            elif in_a and not in_b:
                den = da - db
                if abs(den) > 1e-12:
                    t = max(0.0, min(1.0, da / den))
                    out.append((ax + t * (bx - ax), ay + t * (by - ay)))
            elif not in_a and in_b:
                den = da - db
                if abs(den) > 1e-12:
                    t = max(0.0, min(1.0, da / den))
                    out.append((ax + t * (bx - ax), ay + t * (by - ay)))
                out.append((bx, by))
        pts = out
    if len(pts) < 3:
        return 0.0
    m = len(pts)
    return 0.5 * abs(sum(pts[i][0] * pts[(i + 1) % m][1] - pts[(i + 1) % m][0] * pts[i][1] for i in range(m)))


def _inset_convex_half_planes(poly: List[Tuple[float, float]], inset: float) -> List[Tuple[float, float, float]]:
    n = len(poly)
    area2 = sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n))
    sgn = 1.0 if area2 >= 0.0 else -1.0
    planes: List[Tuple[float, float, float]] = []
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        dx, dy = x1 - x0, y1 - y0
        ln = math.hypot(dx, dy)
        if ln < 1e-9:
            continue
        nx, ny = sgn * (-dy / ln), sgn * (dx / ln)
        planes.append((nx, ny, nx * x0 + ny * y0 + inset))
    return planes


def _seg_len_in_half_planes(x0: float, y0: float, x1: float, y1: float, planes: List[Tuple[float, float, float]]) -> float:
    dx, dy = x1 - x0, y1 - y0
    ln = math.hypot(dx, dy)
    if ln < 1e-9:
        return 0.0
    t0, t1 = 0.0, 1.0
    for nx, ny, c in planes:
        num = c - (nx * x0 + ny * y0)
        den = nx * dx + ny * dy
        if abs(den) < 1e-12:
            if num > 0.0:
                return 0.0
        elif den > 0.0:
            t0 = max(t0, num / den)
        else:
            t1 = min(t1, num / den)
        if t0 > t1:
            return 0.0
    return (t1 - t0) * ln


@register_visual_rule(
    "LEGEND_HATCH_PHASE_INVISIBLE_SWATCH",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag hatched legend swatches filled with userSpaceOnUse SVG line patterns where 0 interior hatch lines cross the swatch interior inset by border half-width + 0.5 pt.",
)
def check_legend_hatch_phase_invisible_swatch(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    svg_root = _svg_load_root(str(scene.get("_svg_path") or ""))
    if svg_root is None:
        return hits

    patterns: Dict[str, Tuple[float, float, List[Tuple[float, float, float, float]]]] = {}
    for el in _iter_svg_desc(svg_root):
        if _svg_tag(el) == "pattern" and el.get("patternUnits") == "userSpaceOnUse":
            pid = str(el.get("id") or "")
            if not pid:
                continue
            try:
                pw = float(el.get("width") or 0.0)
                ph = float(el.get("height") or 0.0)
            except ValueError:
                continue
            if pw <= 0.0 or ph <= 0.0:
                continue
            psegs: List[Tuple[float, float, float, float]] = []
            for ch in _iter_svg_desc(el):
                if _svg_tag(ch) == "path":
                    d_p = str(ch.get("d") or "")
                    # [P1-13 v6.0.0]: Parse uppercase/lowercase M/m, L/l, H/h, V/v SVG path commands!
                    toks_p = re.findall(r"[MmLlHhVvZz]|-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", d_p)
                    ti = 0
                    cmd_cur = ""
                    cx = cy = sx = sy = 0.0
                    while ti < len(toks_p):
                        tk = toks_p[ti]
                        if tk.isalpha():
                            cmd_cur = tk
                            ti += 1
                            if cmd_cur in ("Z", "z"):
                                if math.hypot(sx - cx, sy - cy) > 1e-6:
                                    psegs.append((cx, cy, sx, sy))
                                cx, cy = sx, sy
                            continue
                        if cmd_cur in ("M", "m") and ti + 1 < len(toks_p):
                            nx, ny = float(toks_p[ti]), float(toks_p[ti + 1])
                            ti += 2
                            if cmd_cur == "m":
                                nx, ny = cx + nx, cy + ny
                            cx, cy = nx, ny
                            sx, sy = cx, cy
                            cmd_cur = "l" if cmd_cur == "m" else "L"
                        elif cmd_cur in ("L", "l") and ti + 1 < len(toks_p):
                            nx, ny = float(toks_p[ti]), float(toks_p[ti + 1])
                            ti += 2
                            if cmd_cur == "l":
                                nx, ny = cx + nx, cy + ny
                            psegs.append((cx, cy, nx, ny))
                            cx, cy = nx, ny
                        elif cmd_cur in ("H", "h"):
                            nv = float(toks_p[ti])
                            ti += 1
                            nx = cx + nv if cmd_cur == "h" else nv
                            psegs.append((cx, cy, nx, cy))
                            cx = nx
                        elif cmd_cur in ("V", "v"):
                            nv = float(toks_p[ti])
                            ti += 1
                            ny = cy + nv if cmd_cur == "v" else nv
                            psegs.append((cx, cy, cx, ny))
                            cy = ny
                        else:
                            ti += 1
            if psegs:
                patterns[pid] = (pw, ph, psegs)
    if not patterns:
        return hits

    parent_map = {c: p for p in svg_root.iter() for c in p}
    for el in _iter_svg_desc(svg_root):
        if _svg_tag(el) != "path":
            continue
        style = str(el.get("style") or "")
        m_url = re.search(r"url\(#([^)]+)\)", style)
        if not m_url or m_url.group(1) not in patterns:
            continue
        cur = el
        leg_id = ""
        ax_idx = -1
        while cur in parent_map:
            cur = parent_map[cur]
            gid = str(cur.get("id") or "")
            if not leg_id and gid.startswith("legend_"):
                leg_id = gid
            if gid.startswith("axes_"):
                try:
                    ax_idx = int(gid.split("_", 1)[1]) - 1
                except ValueError:
                    ax_idx = 0
                break
        if not leg_id:
            continue
        pid = m_url.group(1)
        pw, ph, psegs = patterns[pid]
        poly = _sample_svg_path_poly_dense(str(el.get("d") or ""))
        if len(poly) < 3:
            continue
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        w_s, h_s = max(xs) - min(xs), max(ys) - min(ys)
        if w_s > 24.0 or h_s > 24.0 or min(w_s, h_s) < 1.0:
            continue
        msw = re.search(r"stroke-width:\s*([0-9.]+)", style)
        sw = float(msw.group(1)) if msw else 0.5
        if min(w_s, h_s) <= sw + 1.2:
            continue
        if not _is_convex_poly(poly):
            continue
        planes = _inset_convex_half_planes(poly, 0.5 * sw + 0.5)
        if _clipped_inset_poly_area(poly, planes) <= 1e-3:
            continue
        k0x, k1x = int(math.floor(min(xs) / pw)), int(math.floor(max(xs) / pw))
        k0y, k1y = int(math.floor(min(ys) / ph)), int(math.floor(max(ys) / ph))
        n_hits = 0
        tot_len = 0.0
        for kx in range(k0x, k1x + 1):
            ox = kx * pw
            for ky in range(k0y, k1y + 1):
                oy = ky * ph
                for sx0, sy0, sx1, sy1 in psegs:
                    ln_in = _seg_len_in_half_planes(sx0 + ox, sy0 + oy, sx1 + ox, sy1 + oy, planes)
                    if ln_in > 0.0:
                        n_hits += 1
                        tot_len += ln_in
        if n_hits == 0:
            patch_gid = str(parent_map.get(el, el).get("id") or "")
            hits.append({
                "rule_code": "LEGEND_HATCH_PHASE_INVISIBLE_SWATCH",
                "severity": "HIGH",
                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                "line": 1,
                "file": fname,
                "axes_index": ax_idx,
                "legend_id": leg_id,
                "patch_id": patch_gid,
                "pattern_id": pid,
                "swatch_bbox_svg_pt": [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)],
                "stroke_width_pt": round(sw, 3),
                "interior_hatch_lines": 0,
                "interior_hatch_len_pt": round(tot_len, 3),
                "detail": (
                    f"{leg_id} {patch_gid or 'swatch'} (pattern={pid}, {w_s:.2f}x{h_s:.2f} pt, sw={sw:.2f} pt) "
                    f"shows 0 interior userSpaceOnUse hatch lines inside border inset."
                ),
            })
    return hits
