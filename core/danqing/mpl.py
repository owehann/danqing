"""Zero-intrusion upstream source-code hooks (`danqing.mpl` and R `ggplot2` export) preventing Stage-1 & Stage-2 collapse.

Usage:
    import danqing.mpl as dqmpl
    dqmpl.use(preset="cns_clean", column="single", min_font_pt=6.5)
"""

from __future__ import annotations

import colorsys
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .auto_repair import repair_figure_layout
from .palettes import get_palette
from .visual_hygiene import (
    _INTERNAL_AUDIT_PATTERNS,
    _check_canvas_overflow_artists,
    _patch_full_display_bbox,
    check_figure_collisions,
    check_publication_nomenclature,
    check_species_symbol_coherence,
    detect_leader_line_crossings,
)
from .visual_kb import load_entity_color_registry

_CJK_CANVAS_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_NUMERIC_TICK_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?%?$")
_MICROSCOPY_EXEMPT_RE = re.compile(
    r"(?i)(?:h\s*&\s*e|\bhe\b|\bhistolog\w*|\bmicroscop\w*|\bbrightfield\b|\bihc\b|"
    r"\bmif\b|\bcodex\b|\bimmunofluorescen\w*|\btissue\b|\bpatholog\w*|\bheatmap\b|"
    r"\bmatrix\b|\bspatial\b|\bstaining\b|\bconfocal\b|\bfluorescen\w*|\bwestern\b|"
    r"\bblot\b|\bmicrograph\b)"
)
_PROB_SURV_AXIS_RE = re.compile(
    r"(?i)(?:\bsurvival\b|\bkm\b|\bkaplan\b|\bprobability\b|\bproportion\b|\bfraction\b|"
    r"\bpercent(?:age)?\b|%|\bcumulative\s+incidence\b)"
)
_CI_PHRASE_RE = re.compile(
    r"(?i)\b\d{2}(?:\.\d+)?%\s*(?:ci|conf(?:idence)?\s*interval|cr|hdi)\b"
)
_SIGNED_METRIC_AXIS_RE = re.compile(
    r"(?i)(?:\blog2?(?:fc)?\b|\bz[- ]?score\b|\bdelta\b|Δ|\bchange\b|\bdiff(?:erence)?\b|"
    r"\bcorrelat\w*\b|\bresidual\b|\bsigned\b|\bshift\b|\bnet\b|\bfold\b|"
    r"\bpc[1-9]\b|\bpca\b|\bumap\b|\bt-?sne\b|"
    r"\bnes\b|\bes\b|\beffect\b|\bcoef(?:ficient)?\b|\bbeta\b|\bt[- ]?stat\w*\b|"
    r"\bexcess\b|\balignment\b)"
)
_COMPOSITION_SUM_RE = re.compile(
    r"(?i)(?:\bcomposition\b|\bbreakdown\b|\bshare\b|%\s*of\s*(?:total|cells|samples|patients|all|cohort)|"
    r"\bproportion\s+of\s+(?:total|cells|all)|\bcell[- ]?type\s+proportion)"
)
_ZERO_ROUNDED_PVAL_RE = re.compile(
    r"(?i)\b(?:p|pval|p[\s_-]?val(?:ue)?|fdr|padj|p[\s_-]?adj|q|q[\s_-]?val(?:ue)?)\s*=\s*0\.0+\b(?!\s*[eE])"
)
_PANEL_TAG_EXACT_RE = re.compile(r"^([A-Z])[\.)]?$")
_PANEL_TAG_PREFIX_RE = re.compile(r"^([A-Z])(?:\.\s+|\)\s+|:\s+|\s{2,})")
_LOPO_STABLE_ZONE_RE = re.compile(
    r"(?i)(?:\blopo\s+stable\b|\bstable\s*\(\s*(?:lopo\s*)?(?:max\s*)?p\s*<\s*0\.05\s*\)|"
    r"\bpassed\s+lopo\b|\blopo\s+passed\b|\blopo\s+robust\b)"
)
_LOPO_TEXT_PVAL_RE = re.compile(
    r"(?i)\blopo\b[^;\n]{0,36}?(?:max[\s_]*)?p\s*[:=]\s*(0?\.\d+|1(?:\.0+)?)"
)
_LOG2FC_TEXT_RE = re.compile(r"(?i)\blog2\s*_?\s*fc\s*[:=]\s*([+-]?\d+(?:\.\d+)?)")
_LINEAR_FC_TEXT_RE = re.compile(
    r"(?i)(?:\b(?:linear\s*)?(?:fc|fold[\s_-]?change)\s*[:=]\s*(\d+(?:\.\d+)?)\s*[x×]?|"
    r"\b(\d+(?:\.\d+)?)\s*[x×]\b)"
)
_POS_POLARITY_TERMS = frozenset(
    {"positive", "pos", "up", "right", "enriched", "higher", "increase", "gain"}
)
_NEG_POLARITY_TERMS = frozenset(
    {"negative", "neg", "down", "left", "depleted", "lower", "decrease", "loss"}
)
_BOLD_FONTWEIGHT_NAMES = frozenset(
    {"bold", "semibold", "demibold", "demi", "heavy", "extra bold", "extrabold", "ultrabold", "black"}
)
_RELAXED_010_THRESH_RE = re.compile(
    r"(?i)\b(?:bh[- ]?fdr|fdr|padj|p[\s_-]?adj|q|p)\s*<=?\s*0?\.10?\b(?!\d)"
)
_BORDERLINE_FDR_VAL_RE = re.compile(
    r"(?i)\b(?:bh[- ]?fdr|fdr|padj|p[\s_-]?adj|q|q[\s_-]?val(?:ue)?)\s*=\s*0?\.0[5-9]\d*\b"
)
_EFFECT_RATIO_AXIS_RE = re.compile(
    r"(?i:\bhazard\s+ratio\b|\bodds\s+ratio\b|\brelative\s+risk\b|\brisk\s+ratio\b|\bhedges['’]?\s*g\b)"
    r"|(?:\b(?:HR|OR|aHR|aOR|mOR)\b)"
)
_RATIO_NULL_ONE_AXIS_RE = re.compile(
    r"(?i:\bhazard\s+ratio\b|\bodds\s+ratio\b|\brelative\s+risk\b|\brisk\s+ratio\b|\bfold\s+change\b)"
    r"|(?:\b(?:HR|OR|RR|aHR|aOR|mOR)\b)"
)
_FDR_OR_NS_DISCLOSURE_RE = re.compile(
    r"(?i)(?:\b(?:fdr|q[\s_-]?val(?:ue)?|padj|p[\s_-]?adj|bonferroni|holm|bh|adjusted\s+p|ns|not\s+significant)\b"
    r"|\bq\s*[=<>]|\bn\.s\.)"
)
_UNADJUSTED_P_SIG_TEXT_RE = re.compile(
    r"(?i)(?:\bp(?:[\s_-]?val(?:ue)?)?\s*(?:=\s*(?:0?\.0[0-4]\d*|\d(?:\.\d+)?e-\d+)|<\s*0?\.0(?:5|1|01)\b)"
    r"|(?:^|\s)\*{1,3}(?:\s|$)|\b95%\s*ci\b)"
)
_COLORBAR_TEXT_KEY_RE = re.compile(
    r"(?i)\b(?:colorbar|color\s*=|color\s+scale|z[- ]?score|log2fc|expression|key:)\b"
)
_COLOR_GROUP_KEY_RE = re.compile(
    r"(?i)\b(?:key:|legend|lighter\s+box|darker\s+box|blue\s*=|orange\s*=|red\s*=|teal\s*=|green\s*=|purple\s*=|pre[- ]?tx.*post[- ]?tx)\b"
)
_TIME_PRE_RE = re.compile(
    r"(?i)\b(?:pre(?:[- _]?tx)?|baseline|pb1|t0|day\s*0|week\s*0|untreated)\b"
)
_TIME_POST_RE = re.compile(
    r"(?i)\b(?:post(?:[- _]?tx)?|on[- _]?tx|pb2|follow[- _]?up|treated|3m\s*post)\b"
)
_TRUNCATED_TICK_RE = re.compile(
    r"(?:_$|[_-](?:Ak|STA|Be|Bet|Si|Sig|Sign|Signa|Signal|Path|Pathw|Pathwa|"
    r"Inflam|Interf|Glycol|Apopto|Hypox|Angiog|Epith|Mesen|Oxidat|Cytok|Chemok|Phosp|Phosph|"
    r"Activ|Inhib|Regul|Metab|Respon|Transd|Express)$)"
    r"|(?:\b(?:PI3K_Ak|JAK_STA|NFkB_|TGF_Be|WNT_Bet|Hedgeho|Apoptos|Glycoly|Hypoxi|Inflamm|Interfe)\b)"
)

_COLUMN_WIDTH_MM: dict[str, float] = {
    "single": 88.0,
    "one_half": 120.0,
    "double": 183.0,
    "slide": 254.0,
}

_PRESET_PALETTES: dict[str, str] = {
    "cns_clean": "cns_harmony_lineage",
    "clinical": "cns_nature_medicine_cohort_4",
    "omics": "cns_cell_atlas_10",
    "museum": "east_ru_celadon",
    "okabe_ito": "okabe_ito",
}

_MM_TO_IN = 1.0 / 25.4


def get_rcparams(
    *,
    preset: str = "cns_clean",
    column: Literal["single", "one_half", "double", "slide"] = "single",
    aspect: float = 0.72,
    min_font_pt: float = 6.5,
    math_unicode: bool = False,
) -> dict[str, Any]:
    """Return deterministic publication-ready `matplotlib.rcParams` sized natively to target journal column width."""
    pal_id = _PRESET_PALETTES.get(preset, preset)
    try:
        pal = get_palette(pal_id)
        colors = list(pal.colors)
    except Exception:
        colors = ["#4E79A7", "#C85A53", "#5FA292", "#E09F5A", "#8F72B5", "#6AA6A2", "#A87559", "#B67A8A"]

    w_mm = _COLUMN_WIDTH_MM.get(column, 88.0)
    w_in = round(w_mm * _MM_TO_IN, 4)
    h_in = round(w_in * max(0.35, min(2.0, float(aspect))), 4)
    tick_pt = max(6.0, float(min_font_pt))

    from cycler import cycler  # noqa: PLC0415

    # Pair discrete color cycle with dashed cycle when series count grows
    dashes = ["-", "--", ":", "-.", (0, (7, 2.5)), (0, (2.4, 1.8))]
    n_c = len(colors)
    c_list = colors[:n_c]
    d_list = [dashes[i % len(dashes)] if i >= 8 else "-" for i in range(n_c)]

    return {
        "figure.figsize": (w_in, h_in),
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": (
            ["DejaVu Sans", "Arial", "Helvetica"] if math_unicode else ["Arial", "Helvetica", "DejaVu Sans"]
        ),
        "font.size": tick_pt + 1.0,
        "axes.titlesize": tick_pt + 2.0,
        "axes.titleweight": "bold",
        "axes.labelsize": tick_pt + 1.2,
        "xtick.labelsize": tick_pt,
        "ytick.labelsize": tick_pt,
        "legend.fontsize": tick_pt,
        "legend.frameon": False,
        "text.color": "#000000",
        "axes.edgecolor": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=c_list) + cycler(linestyle=d_list),
    }


def use(
    preset: str = "cns_clean",
    *,
    column: Literal["single", "one_half", "double", "slide"] = "single",
    aspect: float = 0.72,
    min_font_pt: float = 6.5,
    math_unicode: bool = False,
) -> dict[str, Any]:
    """Apply Danqing APCA >= 45 & Stage-2-immune native column sizing directly to `matplotlib.rcParams`."""
    import matplotlib  # noqa: PLC0415

    rc = get_rcparams(
        preset=preset,
        column=column,
        aspect=aspect,
        min_font_pt=min_font_pt,
        math_unicode=math_unicode,
    )
    matplotlib.rcParams.update(rc)
    return rc


__all__ = [
    "bind_claim",
    "check_figure_collisions",
    "export_r_ggplot_hook",
    "extract_figure_canvas_manifest",
    "get_rcparams",
    "repair_figure_layout",
    "savefig_verified",
    "use",
]


def bind_claim(
    ax: Any,
    claim_id: str,
    *,
    metric: str = "",
    value: float | None = None,
    p_value: float | None = None,
    label: str = "",
    direction: str = "",
    scale: str = "",
    expected_zone: str = "",
    min_cells: int | None = None,
    lopo_max_p: float | None = None,
    fdr: float | None = None,
    ci_low: float | None = None,
    ci_high: float | None = None,
    null_value: float = 0.0,
    row_index: int | None = None,
    discovery_direction: str = "",
    status_label: str = "",
    preregistered_role: str = "",
    cutpoint_id: str = "",
    cutpoint_method: str = "",
    cutpoint_value: float | str | None = None,
    cohort: str = "",
    subject_group_map_sha256: str = "",
    cutpoint_disclosed: bool = False,
    entity_label: str = "",
    source_entity: str = "",
    source_compartment: str = "",
    purity_fraction: float | None = None,
    test_type: str = "",
    normalization_axis: str = "",
) -> dict[str, Any]:
    """Attach a traceable ClaimHandle to a Matplotlib Axes for `danqing.canvas_manifest.v2.0` (P10/P12/v3.2)."""
    handles = getattr(ax, "_danqing_claim_handles", None)
    if not isinstance(handles, list):
        handles = []
        setattr(ax, "_danqing_claim_handles", handles)
    handle: dict[str, Any] = {
        "claim_id": str(claim_id).strip(),
        "metric": str(metric),
        "value": float(value) if value is not None else None,
        "p_value": float(p_value) if p_value is not None else None,
        "label": str(label),
        "direction": str(direction),
        "scale": str(scale),
        "expected_zone": str(expected_zone),
        "min_cells": int(min_cells) if min_cells is not None else None,
        "lopo_max_p": float(lopo_max_p) if lopo_max_p is not None else None,
        "fdr": float(fdr) if fdr is not None else None,
        "ci_low": float(ci_low) if ci_low is not None else None,
        "ci_high": float(ci_high) if ci_high is not None else None,
        "null_value": float(null_value),
        "row_index": int(row_index) if row_index is not None else None,
        "discovery_direction": str(discovery_direction),
        "status_label": str(status_label),
        "preregistered_role": str(preregistered_role),
        "cutpoint_id": str(cutpoint_id),
        "cutpoint_method": str(cutpoint_method),
        "cutpoint_value": cutpoint_value,
        "cohort": str(cohort),
        "subject_group_map_sha256": str(subject_group_map_sha256),
        "cutpoint_disclosed": bool(cutpoint_disclosed),
        "entity_label": str(entity_label),
        "source_entity": str(source_entity),
        "source_compartment": str(source_compartment),
        "purity_fraction": float(purity_fraction) if purity_fraction is not None else None,
        "test_type": str(test_type),
        "normalization_axis": str(normalization_axis),
    }
    handles.append(handle)
    return handle


def find_internal_jargon_hits(strings: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
    """Shared internal audit-vocabulary detector across Matplotlib and SVG canvases."""
    hits: list[dict[str, Any]] = []
    for txt in strings:
        for tok_name, pat in _INTERNAL_AUDIT_PATTERNS:
            if pat.search(str(txt)):
                hits.append({"role": "canvas_text", "token": tok_name, "text": str(txt)})
    return hits


def _canonical_manifest_sha256(payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k not in ("manifest_sha256", "manifest_path")}
    encoded = json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _coerce_float_array(seq: Any, converter: Any | None = None) -> list[float] | None:
    """Convert an axis data sequence (numeric or unit-converted categorical) to floats."""
    try:
        arr = np.asarray(seq, dtype=np.float64)
        return [float(v) for v in arr.ravel()]
    except (TypeError, ValueError):
        if converter is not None:
            try:
                converted = converter(seq)
                arr = np.asarray(converted, dtype=np.float64)
                return [float(v) for v in arr.ravel()]
            except Exception:
                return None
        return None


def _clean_artist_label(artist: Any) -> str:
    lbl = str(artist.get_label() if hasattr(artist, "get_label") else "") or ""
    return "" if lbl.startswith("_") else lbl


def _is_numeric_tick_label(txt: str) -> bool:
    s = str(txt or "").strip().replace("\u2212", "-")
    if not s:
        return False
    return bool(_NUMERIC_TICK_RE.match(s))


def _polarity_sign(term: str) -> int:
    t = str(term or "").strip().lower()
    if t in _POS_POLARITY_TERMS:
        return 1
    if t in _NEG_POLARITY_TERMS:
        return -1
    return 0


def _artist_is_bold(artist: Any) -> bool:
    def _weight_val_is_bold(w: Any) -> bool | None:
        if w is None or isinstance(w, bool):
            return None
        if isinstance(w, (int, float)):
            return float(w) >= 600.0
        ws = str(w).strip().lower()
        if not ws:
            return None
        try:
            return float(ws) >= 600.0
        except ValueError:
            if ws in _BOLD_FONTWEIGHT_NAMES:
                return True
            if ws in {"normal", "regular", "book", "light", "ultralight", "medium"}:
                return False
            return None

    weight = artist.get_fontweight() if hasattr(artist, "get_fontweight") else None
    wb = _weight_val_is_bold(weight)
    if wb is True:
        return True
    if hasattr(artist, "get_fontproperties"):
        try:
            fp = artist.get_fontproperties()
            if fp is not None:
                fp_w = _weight_val_is_bold(fp.get_weight()) if hasattr(fp, "get_weight") else None
                if fp_w is True:
                    return True
                fp_name = str(fp.get_name() or "") if hasattr(fp, "get_name") else ""
                fp_file = str(fp.get_file() or "") if hasattr(fp, "get_file") else ""
                fp_fam = " ".join(str(x) for x in (fp.get_family() or [])) if hasattr(fp, "get_family") else ""
                if re.search(r"(?i)(?:bold|semibold|demibold|demi|heavy|black|[-_]bd\b)", f"{fp_name} {fp_file} {fp_fam}"):
                    return True
        except (AttributeError, TypeError, ValueError):
            pass
    if hasattr(artist, "get_text"):
        try:
            txt_s = str(artist.get_text() or "")
            if any(tok in txt_s for tok in ("\\mathbf{", "\\textbf{", "\\boldsymbol{", "\\bf{")):
                return True
        except (AttributeError, TypeError, ValueError):
            pass
    return False


def _to_rgba_tuple(color: Any) -> tuple[float, float, float, float] | None:
    if color is None:
        return None
    try:
        from matplotlib.colors import to_rgba  # noqa: PLC0415

        r, g, b, a = to_rgba(color)
        return (float(r), float(g), float(b), float(a))
    except Exception:
        return None


def _rgba_is_chromatic(color: Any) -> bool:
    rgba = _to_rgba_tuple(color)
    if rgba is None or rgba[3] <= 0.05:
        return False
    _, sat, val = colorsys.rgb_to_hsv(rgba[0], rgba[1], rgba[2])
    return (sat > 0.25) and (val > 0.25)


def _rgba_is_solid_chromatic_fill(color: Any) -> bool:
    """Return True strictly for opaque/solid chromatic marker fills (excludes neutral grey and hollow white/transparent)."""
    rgba = _to_rgba_tuple(color)
    if rgba is None or rgba[3] < 0.35:
        return False
    _, sat, val = colorsys.rgb_to_hsv(rgba[0], rgba[1], rgba[2])
    return (sat > 0.25) and (val > 0.25)


def _merge_near_bar_centers(items: list[tuple[float, float]], tol: float = 1e-3) -> list[tuple[float, float]]:
    if not items:
        return []
    ordered = sorted(items, key=lambda t: t[0])
    groups: list[list[tuple[float, float]]] = [[ordered[0]]]
    for c, w in ordered[1:]:
        if abs(c - groups[-1][-1][0]) <= tol:
            groups[-1].append((c, w))
        else:
            groups.append([(c, w)])
    return [
        (float(np.mean([c for c, _ in grp])), max(w for _, w in grp))
        for grp in groups
    ]


def _resolve_bar_category_clusters(
    containers_geom: list[list[tuple[float, float]]],
    bar_rects: list[tuple[float, float, float, float]],
    has_non_numeric: bool,
) -> list[tuple[float, float, float]]:
    """Resolve bar containers into categorical clusters `[(center, lo, hi), ...]` for grouped, stacked, or single bars."""
    if not bar_rects:
        return []
    mean_w = float(np.mean([w for _, w, _, _ in bar_rects]))
    all_cw = [(c, w) for c, w, _, _ in bar_rects]
    merged = _merge_near_bar_centers(all_cw, tol=1e-3)
    non_empty = [sorted(cg, key=lambda t: t[0]) for cg in containers_geom if cg]

    if len(non_empty) >= 2:
        max_cont_len = max(len(cg) for cg in non_empty)
        # 1. Stacked bars: containers share nearly identical centers (<= 1e-3)
        if len(merged) <= max_cont_len and len(bar_rects) > len(merged):
            if len(merged) >= 4:
                gaps = [merged[i + 1][0] - merged[i][0] for i in range(len(merged) - 1)]
                mean_step = float(np.mean(gaps)) if gaps else 0.0
                if (not has_non_numeric) and (mean_step <= mean_w * 1.02):
                    return []
            return [(c, c - 0.5 * w, c + 0.5 * w) for c, w in merged]

        # 2. Equal-size side-by-side grouped bars (K containers x M categories)
        m_size = len(non_empty[0])
        if m_size >= 1 and all(len(cg) == m_size for cg in non_empty):
            clusters: list[tuple[float, float, float]] = []
            min_cs: list[float] = []
            max_cs: list[float] = []
            for idx in range(m_size):
                items_i = [cg[idx] for cg in non_empty]
                cs_i = [c for c, _ in items_i]
                lo_i = min(c - 0.5 * w for c, w in items_i)
                hi_i = max(c + 0.5 * w for c, w in items_i)
                c_mid = 0.5 * (min(cs_i) + max(cs_i))
                clusters.append((c_mid, lo_i, hi_i))
                min_cs.append(min(cs_i))
                max_cs.append(max(cs_i))
            if m_size == 1:
                return clusters
            strictly_ordered = all(max_cs[i] < min_cs[i + 1] for i in range(m_size - 1))
            max_intra_span = max(max_cs[i] - min_cs[i] for i in range(m_size))
            min_inter_center_sep = min(clusters[i + 1][0] - clusters[i][0] for i in range(m_size - 1))
            if strictly_ordered and max_intra_span < min_inter_center_sep:
                return clusters

        # 3. Variable-size grouped bars: merge intra-group gaps strictly smaller than inter-group step
        if len(merged) >= 3:
            gaps = [merged[i + 1][0] - merged[i][0] for i in range(len(merged) - 1)]
            min_gap = min(gaps)
            max_gap = max(gaps)
            if min_gap > 1e-6 and max_gap >= 1.45 * min_gap:
                merge_thresh = min(1.5 * mean_w, 0.55 * max_gap)
                grouped: list[list[tuple[float, float]]] = [[merged[0]]]
                for c, w in merged[1:]:
                    if (c - grouped[-1][-1][0]) <= merge_thresh:
                        grouped[-1].append((c, w))
                    else:
                        grouped.append([(c, w)])
                return [
                    (
                        0.5 * (min(c for c, _ in grp) + max(c for c, _ in grp)),
                        min(c - 0.5 * w for c, w in grp),
                        max(c + 0.5 * w for c, w in grp),
                    )
                    for grp in grouped
                ]

    # Single container (or uniform-spaced disjoint multi-container bars): preserve touching-histogram exemption
    if len(merged) >= 4:
        gaps = [merged[i + 1][0] - merged[i][0] for i in range(len(merged) - 1)]
        mean_step = float(np.mean(gaps)) if gaps else 0.0
        if (not has_non_numeric) and (mean_step <= mean_w * 1.02):
            return []
    return [(c, c - 0.5 * w, c + 0.5 * w) for c, w in merged]


def _distinct_chromatic_rgbs(colors: list[Any], min_dist: float = 0.15) -> list[tuple[float, float, float]]:
    reps: list[tuple[float, float, float]] = []
    for c in colors:
        rgba = _to_rgba_tuple(c)
        if rgba is None or rgba[3] <= 0.05:
            continue
        _, sat, val = colorsys.rgb_to_hsv(rgba[0], rgba[1], rgba[2])
        if sat <= 0.25 or val <= 0.25:
            continue
        rgb = (rgba[0], rgba[1], rgba[2])
        if all(
            math.sqrt((rgb[0] - r0) ** 2 + (rgb[1] - g0) ** 2 + (rgb[2] - b0) ** 2) > min_dist
            for r0, g0, b0 in reps
        ):
            reps.append(rgb)
    return reps


def _is_closed_axis_aligned_rect(verts: Any, codes: Any = None) -> bool:
    try:
        arr = np.asarray(verts, dtype=np.float64)
    except Exception:
        return False
    if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) < 4 or len(arr) > 8:
        return False
    pts = arr[:, :2]
    if codes is not None:
        try:
            c_arr = np.asarray(codes).ravel()
            if len(c_arr) == len(pts):
                # Drop Matplotlib Path.CLOSEPOLY (79) dummy closing vertex
                pts = pts[c_arr != 79]
        except (AttributeError, TypeError, ValueError):
            pass
    if len(pts) < 4 or not np.all(np.isfinite(pts)):
        return False
    uniq_pts = {(round(float(x), 5), round(float(y), 5)) for x, y in pts}
    if len(uniq_pts) != 4:
        return False
    xs = sorted({p[0] for p in uniq_pts})
    ys = sorted({p[1] for p in uniq_pts})
    return len(xs) == 2 and len(ys) == 2 and (xs[1] - xs[0]) > 1e-9 and (ys[1] - ys[0]) > 1e-9


def _detect_boxplot_boxes(ax: Any, bar_patch_ids: set[int]) -> tuple[int, list[Any]]:
    """Detect boxplot boxes (both patch_artist=True PathPatch/Polygon and patch_artist=False Line2D)."""
    from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon, Rectangle  # noqa: PLC0415

    n_2pt_axis_lines = 0
    rect_line_count = 0
    for line in getattr(ax, "lines", []) or []:
        if hasattr(line, "get_visible") and not line.get_visible():
            continue
        if line.get_transform() is not ax.transData:
            continue
        x_vals = _coerce_float_array(line.get_xdata(), ax.convert_xunits)
        y_vals = _coerce_float_array(line.get_ydata(), ax.convert_yunits)
        if not x_vals or not y_vals or len(x_vals) != len(y_vals):
            continue
        if len(x_vals) == 2:
            if abs(x_vals[1] - x_vals[0]) <= 1e-9 or abs(y_vals[1] - y_vals[0]) <= 1e-9:
                n_2pt_axis_lines += 1
        elif 4 <= len(x_vals) <= 6:
            verts = np.column_stack([x_vals, y_vals])
            if _is_closed_axis_aligned_rect(verts):
                rect_line_count += 1

    ax_bg = getattr(ax, "patch", None)
    box_facecolors: list[Any] = []
    for patch in getattr(ax, "patches", []) or []:
        if patch is ax_bg or id(patch) in bar_patch_ids or not patch.get_visible():
            continue
        if isinstance(patch, (FancyBboxPatch, Rectangle)):
            continue
        if isinstance(patch, (PathPatch, Polygon)):
            path = patch.get_path()
            if path is not None and _is_closed_axis_aligned_rect(path.vertices, path.codes):
                box_facecolors.append(patch.get_facecolor())

    if box_facecolors and n_2pt_axis_lines >= max(3, 2 * len(box_facecolors)):
        return len(box_facecolors), box_facecolors
    if rect_line_count >= 1 and n_2pt_axis_lines >= max(3, 3 * rect_line_count):
        return rect_line_count, []
    return 0, []


def extract_figure_canvas_manifest(
    fig: Any,
    *,
    target_width_in: float = 9.2,
    slide_num: int | None = None,
    min_pad_px: float = 2.0,
    nomenclature_profile: str | None = None,
    glossary: dict[str, str] | str | Path | None = None,
) -> dict[str, Any]:
    """Extract live rendered Matplotlib text, projected font metrics, v2.0 vector geometries, collisions, and P10 audits."""
    from matplotlib.collections import LineCollection, PathCollection  # noqa: PLC0415
    from matplotlib.container import BarContainer, ErrorbarContainer  # noqa: PLC0415
    from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: PLC0415
    from matplotlib.quiver import Quiver  # noqa: PLC0415
    from matplotlib.ticker import FixedFormatter  # noqa: PLC0415
    from matplotlib.transforms import BlendedGenericTransform  # noqa: PLC0415

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w_in = max(0.25, float(fig.get_size_inches()[0]))
    fig_h_in = max(0.25, float(fig.get_size_inches()[1]))
    scale = float(target_width_in) / fig_w_in
    fig_bb = (float(fig.bbox.x0), float(fig.bbox.y0), float(fig.bbox.x1), float(fig.bbox.y1))

    entries: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    def _add_artist(role: str, artist: Any) -> None:
        if artist is None or id(artist) in seen_ids:
            return
        seen_ids.add(id(artist))
        if hasattr(artist, "get_visible") and not artist.get_visible():
            return
        txt = str(artist.get_text() if hasattr(artist, "get_text") else "").strip()
        if not txt:
            return
        raw_pt = float(artist.get_fontsize()) if hasattr(artist, "get_fontsize") else 0.0
        eff_pt = round(raw_pt * scale, 3) if raw_pt > 0 else 0.0
        entry_rec: dict[str, Any] = {
            "role": role,
            "text": txt,
            "raw_pt": round(raw_pt, 3),
            "eff_pt": eff_pt,
            "is_bold": _artist_is_bold(artist),
        }
        if role in ("figure_text", "suptitle"):
            try:
                tbb_ft = artist.get_window_extent(renderer)
                fig_h_px_ft = max(1.0, float(fig.bbox.height))
                entry_rec["y_norm"] = round(0.5 * (float(tbb_ft.y0) + float(tbb_ft.y1)) / fig_h_px_ft, 4)
            except (AttributeError, TypeError, ValueError, RuntimeError):
                pass
        entries.append(entry_rec)

    if getattr(fig, "_suptitle", None) is not None:
        _add_artist("suptitle", fig._suptitle)
    for ft in getattr(fig, "texts", []):
        _add_artist("figure_text", ft)

    axes_geometries: list[dict[str, Any]] = []
    clipping_hits: list[dict[str, Any]] = []
    all_claim_handles: list[dict[str, Any]] = []
    label_omission_hits: list[dict[str, Any]] = []
    raster_bypass_hits: list[dict[str, Any]] = []
    stat_graphics_hits: list[dict[str, Any]] = []
    quiver_hits: list[dict[str, Any]] = []
    panel_order_hits: list[dict[str, Any]] = []
    semantic_polarity_hits: list[dict[str, Any]] = []
    main_axes_records: list[dict[str, Any]] = []
    axes_color_meta: list[dict[str, Any]] = []
    leader_line_segments: list[dict[str, Any]] = []

    # P11-8b: Figure-level patch border clipping
    fig_bg_patch = getattr(fig, "patch", None)
    for fp_idx, fpatch in enumerate(getattr(fig, "patches", []) or []):
        if fpatch is fig_bg_patch or not fpatch.get_visible():
            continue
        if isinstance(fpatch, (FancyBboxPatch, Rectangle)):
            fbb = _patch_full_display_bbox(fpatch, renderer)
            if fbb is not None and (
                fbb[0] < fig_bb[0] - 1.0
                or fbb[2] > fig_bb[2] + 1.0
                or fbb[1] < fig_bb[1] - 1.0
                or fbb[3] > fig_bb[3] + 1.0
            ):
                clipping_hits.append(
                    {
                        "rule_code": "PATCH_BORDER_CLIPPED",
                        "severity": "HIGH",
                        "ax_index": None,
                        "patch_index": fp_idx,
                        "detail": f"Figure patch fig.patch[{fp_idx}] extends outside figure canvas bounds",
                    }
                )

    # P12-1: Text, Legend, and Colorbar outside figure canvas bounds
    canvas_overflow_hits, tight_aspect_drift_pct = _check_canvas_overflow_artists(
        fig, renderer, overflow_tol_px=1.5
    )
    clipping_hits.extend(canvas_overflow_hits)

    fig_suptitle_str = ""
    if getattr(fig, "_suptitle", None) is not None and fig._suptitle.get_visible():
        fig_suptitle_str = str(fig._suptitle.get_text() or "").strip()

    for ax_index, ax in enumerate(fig.get_axes()):
        for role_attr, getter in (
            ("ax_title", getattr(ax, "title", None)),
            ("ax_title", getattr(ax, "_left_title", None)),
            ("ax_title", getattr(ax, "_right_title", None)),
            ("xlabel", ax.xaxis.get_label() if hasattr(ax, "xaxis") else None),
            ("ylabel", ax.yaxis.get_label() if hasattr(ax, "yaxis") else None),
        ):
            _add_artist(role_attr, getter)
        for t in getattr(ax, "texts", []):
            _add_artist("ax_text", t)
        for lbl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            _add_artist("tick_label", lbl)
        leg = ax.get_legend()
        if leg is not None:
            _add_artist("legend_title", leg.get_title())
            for lt in leg.get_texts():
                _add_artist("legend_text", lt)

        # Skip invisible axes, colorbars, and zoom insets for v2.0 vector geometry & clipping
        is_cbar = getattr(ax, "_colorbar", None) is not None or ax.get_label() == "<colorbar>"
        is_zoom = bool(getattr(ax, "_danqing_zoom_inset", False))
        if not ax.get_visible() or is_cbar or is_zoom:
            continue

        # v4.0.5: Record finite annotation arrow/leader-line segments (xy -> xytext in display px)
        from matplotlib.text import Annotation as _MplAnnotation  # noqa: PLC0415

        for t_idx, t_art in enumerate(getattr(ax, "texts", []) or []):
            if not isinstance(t_art, _MplAnnotation) or not t_art.get_visible():
                continue
            if getattr(t_art, "arrowprops", None) is None:
                continue
            ap = getattr(t_art, "arrow_patch", None)
            if ap is not None and not ap.get_visible():
                continue
            xy_disp: tuple[float, float] | None = None
            xyt_disp: tuple[float, float] | None = None
            try:
                p_xy = t_art._get_xy(renderer, t_art.xy, t_art.xycoords)
                p_xyt = t_art._get_xy(renderer, t_art.xyann, t_art.anncoords)
                if p_xy is not None and p_xyt is not None:
                    xy_disp = (float(p_xy[0]), float(p_xy[1]))
                    xyt_disp = (float(p_xyt[0]), float(p_xyt[1]))
            except (AttributeError, TypeError, ValueError, RuntimeError):
                xy_disp = None
                xyt_disp = None
            if (xy_disp is None or xyt_disp is None) and ap is not None:
                try:
                    pos_ab = getattr(ap, "_posA_posB", None)
                    if pos_ab is not None and len(pos_ab) == 2:
                        xyt_disp = (float(pos_ab[0][0]), float(pos_ab[0][1]))
                        xy_disp = (float(pos_ab[1][0]), float(pos_ab[1][1]))
                except (AttributeError, TypeError, ValueError, IndexError):
                    xy_disp = None
                    xyt_disp = None
            if (
                xy_disp is not None
                and xyt_disp is not None
                and all(math.isfinite(v) for v in (*xy_disp, *xyt_disp))
                and math.hypot(xyt_disp[0] - xy_disp[0], xyt_disp[1] - xy_disp[1]) >= 1.0
            ):
                ann_lbl = str(t_art.get_text() or "").strip().replace("\n", " ")[:32]
                leader_line_segments.append(
                    {
                        "ax_index": ax_index,
                        "artist_index": t_idx,
                        "label": ann_lbl or f"ann[{t_idx}]",
                        "xy_px": [round(xy_disp[0], 2), round(xy_disp[1], 2)],
                        "xytext_px": [round(xyt_disp[0], 2), round(xyt_disp[1], 2)],
                    }
                )

        ax_strings: list[str] = []
        ax_header_legend_strings: list[str] = []
        title_parts: list[str] = []
        ax_xlabel_txt = ""
        ax_ylabel_txt = ""
        for role_k, art in (
            ("title", getattr(ax, "title", None)),
            ("left_title", getattr(ax, "_left_title", None)),
            ("right_title", getattr(ax, "_right_title", None)),
            ("xlabel", ax.xaxis.get_label() if hasattr(ax, "xaxis") else None),
            ("ylabel", ax.yaxis.get_label() if hasattr(ax, "yaxis") else None),
        ):
            if art is not None and (not hasattr(art, "get_visible") or art.get_visible()):
                s = str(art.get_text() if hasattr(art, "get_text") else "").strip()
                if s:
                    ax_strings.append(s)
                    ax_header_legend_strings.append(s)
                    if role_k in ("title", "left_title", "right_title"):
                        title_parts.append(s)
                    elif role_k == "xlabel":
                        ax_xlabel_txt = s
                    elif role_k == "ylabel":
                        ax_ylabel_txt = s
        ax_title_txt = " ".join(title_parts)
        from .visual_forensics_v321 import detect_mixed_metric_axis_label

        if not getattr(ax, "_danqing_mixed_metric_ok", False):
            for axis_lbl_name, axis_lbl_txt in (("x-axis", ax_xlabel_txt), ("y-axis", ax_ylabel_txt)):
                mixed_pair = detect_mixed_metric_axis_label(axis_lbl_txt)
                if mixed_pair is not None:
                    stat_graphics_hits.append(
                        {
                            "rule_code": "MIXED_METRIC_ON_SAME_AXIS",
                            "severity": "CRITICAL",
                            "ax_index": ax_index,
                            "metrics": list(mixed_pair),
                            "detail": (
                                f"Axes[{ax_index}] {axis_lbl_name} label {axis_lbl_txt!r} mixes distinct "
                                f"effect-size/statistical metrics {list(mixed_pair)} on the same axis."
                            ),
                        }
                    )
        for t in getattr(ax, "texts", []):
            if (not hasattr(t, "get_visible") or t.get_visible()):
                s = str(t.get_text() if hasattr(t, "get_text") else "").strip()
                if s:
                    ax_strings.append(s)
        if leg is not None and (not hasattr(leg, "get_visible") or leg.get_visible()):
            lt_title = leg.get_title()
            if lt_title is not None and (not hasattr(lt_title, "get_visible") or lt_title.get_visible()):
                s = str(lt_title.get_text() or "").strip()
                if s:
                    ax_strings.append(s)
                    ax_header_legend_strings.append(s)
            for lt in leg.get_texts():
                if not hasattr(lt, "get_visible") or lt.get_visible():
                    s = str(lt.get_text() or "").strip()
                    if s:
                        ax_strings.append(s)
                        ax_header_legend_strings.append(s)

        x_ticks = [
            str(lbl.get_text() or "").strip()
            for lbl in ax.get_xticklabels()
            if (not hasattr(lbl, "get_visible") or lbl.get_visible()) and str(lbl.get_text() or "").strip()
        ]
        y_ticks = [
            str(lbl.get_text() or "").strip()
            for lbl in ax.get_yticklabels()
            if (not hasattr(lbl, "get_visible") or lbl.get_visible()) and str(lbl.get_text() or "").strip()
        ]

        raw_xlim = ax.get_xlim()
        raw_ylim = ax.get_ylim()
        xlim = [float(raw_xlim[0]), float(raw_xlim[1])]
        ylim = [float(raw_ylim[0]), float(raw_ylim[1])]
        xscale = (str(ax.get_xscale() or "linear").strip().lower() or "linear") if hasattr(ax, "get_xscale") else "linear"
        yscale = (str(ax.get_yscale() or "linear").strip().lower() or "linear") if hasattr(ax, "get_yscale") else "linear"

        x_lo, x_hi = min(xlim[0], xlim[1]), max(xlim[0], xlim[1])
        y_lo, y_hi = min(ylim[0], ylim[1]), max(ylim[0], ylim[1])
        eps_x = 1e-6 * max(1.0, x_hi - x_lo)
        eps_y = 1e-6 * max(1.0, y_hi - y_lo)

        def _is_clipped(px: float, py: float) -> bool:
            return (
                (px < x_lo - eps_x)
                or (px > x_hi + eps_x)
                or (py < y_lo - eps_y)
                or (py > y_hi + eps_y)
            )

        all_xs: list[float] = []
        all_ys: list[float] = []
        ax_clipped_count = 0
        scatter_series: list[dict[str, Any]] = []
        scatter_raw_layers: list[list[tuple[float, float]]] = []
        line_series: list[dict[str, Any]] = []
        bar_series: list[dict[str, Any]] = []
        bar_rects_vertical: list[tuple[float, float, float, float]] = []  # (center, width, baseline, height)
        bar_rects_horizontal: list[tuple[float, float, float, float]] = []  # (center, height, baseline, width)
        bar_containers_vertical: list[list[tuple[float, float]]] = []
        bar_containers_horizontal: list[list[tuple[float, float]]] = []
        display_bar_scatter_artists: list[tuple[float, float, Any]] = []  # (cx_px, cy_px, rgba)
        marker_points: list[dict[str, Any]] = []
        ci_h_segments: list[tuple[float, float, float]] = []  # (y_val, lo_x, hi_x)
        ci_v_segments: list[tuple[float, float, float]] = []  # (x_val, lo_y, hi_y)
        bar_patch_ids: set[int] = set()
        ax_bar_facecolors: list[Any] = []
        ax_scatter_facecolors: list[Any] = []
        has_colormapped_scatter = False
        has_visible_line_collection = False
        has_errorbar_container = any(isinstance(c, ErrorbarContainer) for c in getattr(ax, "containers", []))

        # Scatter series (PathCollection strictly bound to ax.transData via offset_transform or transform)
        tol_seg_x = 1e-4 * max(1.0, x_hi - x_lo)
        tol_seg_y = 1e-4 * max(1.0, y_hi - y_lo)
        for coll in getattr(ax, "collections", []):
            if hasattr(coll, "get_visible") and not coll.get_visible():
                continue
            if isinstance(coll, LineCollection):
                segs = coll.get_segments()
                if segs:
                    has_visible_line_collection = True
                    if coll.get_transform() is ax.transData:
                        for seg in segs:
                            try:
                                s_arr = np.asarray(seg, dtype=np.float64)
                            except (TypeError, ValueError):
                                continue
                            if s_arr.ndim != 2 or len(s_arr) != 2 or s_arr.shape[1] < 2 or not np.all(np.isfinite(s_arr)):
                                continue
                            sx0, sy0 = float(s_arr[0, 0]), float(s_arr[0, 1])
                            sx1, sy1 = float(s_arr[1, 0]), float(s_arr[1, 1])
                            if abs(sy1 - sy0) <= tol_seg_y and abs(sx1 - sx0) > tol_seg_x:
                                ci_h_segments.append((0.5 * (sy0 + sy1), min(sx0, sx1), max(sx0, sx1)))
                            elif abs(sx1 - sx0) <= tol_seg_x and abs(sy1 - sy0) > tol_seg_y:
                                ci_v_segments.append((0.5 * (sx0 + sx1), min(sy0, sy1), max(sy0, sy1)))
                continue
            if isinstance(coll, Quiver):
                # P10-4: Unphysical quiver harpoon arrow detection
                try:
                    u_arr = np.asarray(coll.U, dtype=np.float64).ravel()
                    v_arr = np.asarray(coll.V, dtype=np.float64).ravel()
                except Exception:
                    u_arr = np.array([], dtype=np.float64)
                    v_arr = np.array([], dtype=np.float64)
                has_masked_invalid = False
                umask = getattr(coll, "Umask", None)
                if umask is not None:
                    try:
                        has_masked_invalid = bool(np.any(np.asarray(umask, dtype=bool)))
                    except Exception:
                        has_masked_invalid = False
                if u_arr.size > 0 and (
                    has_masked_invalid or not np.all(np.isfinite(u_arr)) or not np.all(np.isfinite(v_arr))
                ):
                    quiver_hits.append(
                        {
                            "rule_code": "UNPHYSICAL_QUIVER_HARPOON_ARROWS",
                            "severity": "CRITICAL",
                            "ax_index": ax_index,
                            "detail": f"Axes[{ax_index}] Quiver contains non-finite (NaN/Inf) U/V vectors",
                        }
                    )
                elif u_arr.size > 0:
                    ax_bb = ax.get_window_extent(renderer)
                    ax_diag_px = max(1.0, math.hypot(float(ax_bb.width), float(ax_bb.height)))
                    q_tr = coll.get_transform()
                    spans_px: list[float] = []
                    for qpath in coll.get_paths() or []:
                        verts = qpath.vertices
                        if verts is not None and len(verts) >= 2:
                            tverts = q_tr.transform(np.asarray(verts, dtype=np.float64))
                            if np.all(np.isfinite(tverts)):
                                sp = math.hypot(
                                    float(np.max(tverts[:, 0]) - np.min(tverts[:, 0])),
                                    float(np.max(tverts[:, 1]) - np.min(tverts[:, 1])),
                                )
                                if sp > 0.0:
                                    spans_px.append(sp)
                    max_ratio = (max(spans_px) / ax_diag_px) if spans_px else 0.0
                    med_px = float(np.median(spans_px)) if spans_px else 0.0
                    outlier_ratio = (max(spans_px) / med_px) if med_px > 1e-6 else 0.0
                    # Also check raw data span when scale_units == 'xy'
                    data_diag = max(1e-9, math.hypot(x_hi - x_lo, y_hi - y_lo))
                    mags = np.hypot(u_arr, v_arr)
                    q_scale = float(coll.scale) if getattr(coll, "scale", None) not in (None, 0) else None
                    data_ratio = 0.0
                    if getattr(coll, "scale_units", None) == "xy" and q_scale is not None and q_scale > 0:
                        data_ratio = float(np.max(mags)) / (q_scale * data_diag)
                    eff_ratio = max(max_ratio, data_ratio)
                    if eff_ratio > 0.35 or (outlier_ratio > 15.0 and eff_ratio > 0.25):
                        quiver_hits.append(
                            {
                                "rule_code": "UNPHYSICAL_QUIVER_HARPOON_ARROWS",
                                "severity": "CRITICAL",
                                "ax_index": ax_index,
                                "max_span_ratio": round(eff_ratio, 4),
                                "outlier_ratio": round(outlier_ratio, 3),
                                "detail": (
                                    f"Axes[{ax_index}] Quiver arrow spans {eff_ratio * 100:.1f}% of axis diagonal "
                                    f"(> 35% harpoon threshold; outlier_ratio={outlier_ratio:.1f}x)"
                                ),
                            }
                        )
                continue
            if not isinstance(coll, PathCollection):
                continue
            off_tr = coll.get_offset_transform()
            col_tr = coll.get_transform()
            if not (off_tr is ax.transData or col_tr is ax.transData):
                continue
            offsets = coll.get_offsets()
            if offsets is None or len(offsets) == 0:
                continue
            try:
                arr = np.asarray(offsets, dtype=np.float64)
            except (TypeError, ValueError):
                continue
            if arr.ndim != 2 or arr.shape[1] < 2:
                continue
            pts = [
                (float(row[0]), float(row[1]))
                for row in arr
                if math.isfinite(float(row[0])) and math.isfinite(float(row[1]))
            ]
            if not pts:
                continue
            xs_p = [p[0] for p in pts]
            ys_p = [p[1] for p in pts]
            all_xs.extend(xs_p)
            all_ys.extend(ys_p)
            clipped = sum(1 for px, py in pts if _is_clipped(px, py))
            ax_clipped_count += clipped
            c_arr = coll.get_array()
            if c_arr is not None:
                try:
                    c_vals = np.asarray(c_arr, dtype=np.float64).ravel()
                    c_fin = c_vals[np.isfinite(c_vals)]
                    if c_fin.size > 1 and len(np.unique(np.round(c_fin, 6))) > 1:
                        has_colormapped_scatter = True
                except (AttributeError, TypeError, ValueError):
                    pass
            fcs = coll.get_facecolors()
            ecs = coll.get_edgecolors()
            if fcs is not None and len(fcs) > 0:
                for fc_row in fcs[:2000]:
                    ax_scatter_facecolors.append(fc_row)
            else:
                if ecs is not None and len(ecs) > 0:
                    for ec_row in ecs[:2000]:
                        ax_scatter_facecolors.append(ec_row)
            pt_tr = off_tr if off_tr is ax.transData else col_tr
            try:
                disp_arr = pt_tr.transform(arr[:, :2])
            except Exception:
                disp_arr = None
            n_fcs = len(fcs) if fcs is not None else 0
            n_ecs = len(ecs) if ecs is not None else 0
            for pt_i, row in enumerate(arr[:2000]):
                px_v, py_v = float(row[0]), float(row[1])
                if not (math.isfinite(px_v) and math.isfinite(py_v)):
                    continue
                if disp_arr is not None and pt_i < len(disp_arr) and np.all(np.isfinite(disp_arr[pt_i])):
                    cx_px, cy_px = float(disp_arr[pt_i, 0]), float(disp_arr[pt_i, 1])
                else:
                    continue
                # Distinguish true fill_rgba (empty facecolors => hollow transparent) from fallback edgecolor
                fill_rgba: Any = (0.0, 0.0, 0.0, 0.0)
                if n_fcs > pt_i:
                    fill_rgba = fcs[pt_i]
                elif n_fcs == 1:
                    fill_rgba = fcs[0]
                edge_rgba: Any = (0.0, 0.0, 0.0, 0.0)
                if n_ecs > pt_i:
                    edge_rgba = ecs[pt_i]
                elif n_ecs == 1:
                    edge_rgba = ecs[0]
                eff_rgba = fill_rgba if n_fcs > 0 else edge_rgba
                display_bar_scatter_artists.append((cx_px, cy_px, eff_rgba))
                marker_points.append(
                    {
                        "x": px_v,
                        "y": py_v,
                        "cx_px": cx_px,
                        "cy_px": cy_px,
                        "fill_rgba": fill_rgba,
                        "edge_rgba": edge_rgba,
                    }
                )
            scatter_raw_layers.append(pts)
            xs_arr = np.asarray(xs_p, dtype=np.float64)
            ys_arr = np.asarray(ys_p, dtype=np.float64)
            scatter_series.append(
                {
                    "n_points": len(pts),
                    "points": [[px, py] for px, py in pts[:5000]],
                    "points_truncated": len(pts) > 5000,
                    "sum_x": float(np.sum(xs_arr)),
                    "sum_y": float(np.sum(ys_arr)),
                    "sum_x2": float(np.sum(xs_arr * xs_arr)),
                    "sum_y2": float(np.sum(ys_arr * ys_arr)),
                    "sum_xy": float(np.sum(xs_arr * ys_arr)),
                    "x_min": min(xs_p),
                    "x_max": max(xs_p),
                    "y_min": min(ys_p),
                    "y_max": max(ys_p),
                    "clipped_count": clipped,
                    "label": _clean_artist_label(coll),
                }
            )

        # Line series (Line2D strictly bound to ax.transData; excludes axhline/axvline BlendedGenericTransform)
        for line in getattr(ax, "lines", []):
            if hasattr(line, "get_visible") and not line.get_visible():
                continue
            if line.get_transform() is not ax.transData:
                continue
            x_vals = _coerce_float_array(line.get_xdata(), ax.convert_xunits)
            y_vals = _coerce_float_array(line.get_ydata(), ax.convert_yunits)
            if not x_vals or not y_vals:
                continue
            pts = [
                (px, py)
                for px, py in zip(x_vals, y_vals)
                if math.isfinite(px) and math.isfinite(py)
            ]
            if not pts:
                continue
            xs_l = [p[0] for p in pts]
            ys_l = [p[1] for p in pts]
            all_xs.extend(xs_l)
            all_ys.extend(ys_l)
            clipped = sum(1 for px, py in pts if _is_clipped(px, py))
            ax_clipped_count += clipped
            marker_str = str(line.get_marker())
            if len(pts) == 2:
                (lx0, ly0), (lx1, ly1) = pts[0], pts[1]
                if abs(ly1 - ly0) <= tol_seg_y and abs(lx1 - lx0) > tol_seg_x:
                    ci_h_segments.append((0.5 * (ly0 + ly1), min(lx0, lx1), max(lx0, lx1)))
                elif abs(lx1 - lx0) <= tol_seg_x and abs(ly1 - ly0) > tol_seg_y:
                    ci_v_segments.append((0.5 * (lx0 + lx1), min(ly0, ly1), max(ly0, ly1)))
            if marker_str not in ("None", "none", "", " "):
                mfc_raw = line.get_markerfacecolor()
                mec_raw = line.get_markeredgecolor()
                mfc_rgba = (0.0, 0.0, 0.0, 0.0) if str(mfc_raw).lower() == "none" else mfc_raw
                mec_rgba = (0.0, 0.0, 0.0, 0.0) if str(mec_raw).lower() == "none" else mec_raw
                try:
                    l_disp = ax.transData.transform(np.asarray(pts[:2000], dtype=np.float64))
                except Exception:
                    l_disp = None
                if l_disp is not None:
                    for (px_v, py_v), (cx_px, cy_px) in zip(pts[:2000], l_disp):
                        if np.isfinite(cx_px) and np.isfinite(cy_px):
                            display_bar_scatter_artists.append((float(cx_px), float(cy_px), mfc_rgba))
                            marker_points.append(
                                {
                                    "x": px_v,
                                    "y": py_v,
                                    "cx_px": float(cx_px),
                                    "cy_px": float(cy_px),
                                    "fill_rgba": mfc_rgba,
                                    "edge_rgba": mec_rgba,
                                }
                            )
            line_series.append(
                {
                    "n_points": len(pts),
                    "points": [[px, py] for px, py in pts[:5000]],
                    "points_truncated": len(pts) > 5000,
                    "x_min": min(xs_l),
                    "x_max": max(xs_l),
                    "y_min": min(ys_l),
                    "y_max": max(ys_l),
                    "linestyle": str(line.get_linestyle()),
                    "marker": marker_str,
                    "clipped_count": clipped,
                    "label": _clean_artist_label(line),
                }
            )

        # Bar series (BarContainer strictly bound to ax.transData)
        for cont in getattr(ax, "containers", []):
            if not isinstance(cont, BarContainer):
                continue
            patches = [r for r in cont.patches if (not hasattr(r, "get_visible") or r.get_visible())]
            if not patches:
                continue
            if not all(r.get_data_transform() is ax.transData for r in patches):
                continue
            orientation = str(getattr(cont, "orientation", "vertical"))
            values: list[float] = []
            baselines: list[float] = []
            cont_geom: list[tuple[float, float]] = []
            bar_clipped = 0
            for rect in patches:
                bar_patch_ids.add(id(rect))
                rect_fc = rect.get_facecolor()
                ax_bar_facecolors.append(rect_fc)
                try:
                    rbb = rect.get_window_extent(renderer)
                    rcx = 0.5 * (float(rbb.x0) + float(rbb.x1))
                    rcy = 0.5 * (float(rbb.y0) + float(rbb.y1))
                    if math.isfinite(rcx) and math.isfinite(rcy):
                        display_bar_scatter_artists.append((rcx, rcy, rect_fc))
                except (AttributeError, TypeError, ValueError, RuntimeError):
                    pass
                rx = float(rect.get_x())
                ry = float(rect.get_y())
                rw = float(rect.get_width())
                rh = float(rect.get_height())
                if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rw) and math.isfinite(rh)):
                    continue
                x0, x1 = rx, rx + rw
                y0, y1 = ry, ry + rh
                all_xs.extend([x0, x1])
                all_ys.extend([y0, y1])
                if orientation == "horizontal":
                    baselines.append(rx)
                    values.append(rw)
                    y_mid = ry + 0.5 * rh
                    bar_rects_horizontal.append((y_mid, abs(rh), rx, rw))
                    cont_geom.append((y_mid, abs(rh)))
                    val_lo, val_hi = min(x0, x1), max(x0, x1)
                    if (val_lo < x_lo - eps_x) or (val_hi > x_hi + eps_x) or (y_mid < y_lo - eps_y) or (y_mid > y_hi + eps_y):
                        bar_clipped += 1
                else:
                    baselines.append(ry)
                    values.append(rh)
                    x_mid = rx + 0.5 * rw
                    bar_rects_vertical.append((x_mid, abs(rw), ry, rh))
                    cont_geom.append((x_mid, abs(rw)))
                    val_lo, val_hi = min(y0, y1), max(y0, y1)
                    if (val_lo < y_lo - eps_y) or (val_hi > y_hi + eps_y) or (x_mid < x_lo - eps_x) or (x_mid > x_hi + eps_x):
                        bar_clipped += 1
            if cont_geom:
                if orientation == "horizontal":
                    bar_containers_horizontal.append(cont_geom)
                else:
                    bar_containers_vertical.append(cont_geom)
            ax_clipped_count += bar_clipped
            bar_series.append(
                {
                    "values": values,
                    "orientation": orientation,
                    "baselines": baselines,
                    "has_errorbar": bool(getattr(cont, "errorbar", None) is not None),
                    "clipped_count": bar_clipped,
                    "label": _clean_artist_label(cont),
                }
            )

        data_bounds: dict[str, float | None] = {
            "x_min": min(all_xs) if all_xs else None,
            "x_max": max(all_xs) if all_xs else None,
            "y_min": min(all_ys) if all_ys else None,
            "y_max": max(all_ys) if all_ys else None,
        }

        raw_claims = getattr(ax, "_danqing_claim_handles", None)
        ax_claims = [dict(h) for h in raw_claims] if isinstance(raw_claims, list) else []
        for h in ax_claims:
            all_claim_handles.append({"ax_index": ax_index, **h})

        if ax_clipped_count > 0:
            clipping_hits.append(
                {
                    "ax_index": ax_index,
                    "clipped_points_count": ax_clipped_count,
                    "xlim": xlim,
                    "ylim": ylim,
                    "data_bounds": data_bounds,
                    "detail": (
                        f"Axes[{ax_index}] clips {ax_clipped_count} plotted data point(s) outside "
                        f"xlim={xlim}, ylim={ylim} (data_bounds={data_bounds})"
                    ),
                }
            )

        # P10-1 / P12-2: STRIDED_CATEGORY_LABEL_OMISSION (with grouped BarContainer clustering)
        def _check_categorical_axis_omission(
            axis_name: str,
            axis_obj: Any,
            tick_locs: Any,
            tick_artists: list[Any],
            lim_lo: float,
            lim_hi: float,
            bar_rects: list[tuple[float, float, float, float]],
            containers_geom: list[list[tuple[float, float]]],
        ) -> None:
            eps_l = 1e-6 * max(1.0, lim_hi - lim_lo)
            inbounds_texts: list[str] = []
            inbounds_nonempty_pos: list[tuple[float, str]] = []
            for pos_v, t_art in zip(tick_locs, tick_artists):
                try:
                    pv = float(pos_v)
                except (TypeError, ValueError):
                    continue
                if not (lim_lo - eps_l <= pv <= lim_hi + eps_l):
                    continue
                if hasattr(t_art, "get_visible") and not t_art.get_visible():
                    continue
                txt_v = str(t_art.get_text() or "").strip()
                inbounds_texts.append(txt_v)
                if txt_v:
                    inbounds_nonempty_pos.append((pv, txt_v))

            nonempty_inb = [s for s in inbounds_texts if s]
            empty_count = len(inbounds_texts) - len(nonempty_inb)
            has_non_numeric = any(not _is_numeric_tick_label(s) for s in nonempty_inb)
            is_fixed_fmt = isinstance(axis_obj.get_major_formatter(), FixedFormatter)

            # Resolve grouped, stacked, or single-container bar category clusters
            category_clusters = _resolve_bar_category_clusters(containers_geom, bar_rects, has_non_numeric)
            n_cat_bars = len(category_clusters)

            # Case A: explicit alternating/thinned empty strings on categorical/fixed axis
            if (
                len(inbounds_texts) >= 4
                and len(nonempty_inb) >= 2
                and empty_count >= 2
                and len(nonempty_inb) < 0.75 * len(inbounds_texts)
                and (has_non_numeric or is_fixed_fmt or n_cat_bars >= 4)
            ):
                label_omission_hits.append(
                    {
                        "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                        "severity": "CRITICAL",
                        "ax_index": ax_index,
                        "axis": axis_name,
                        "n_ticks": len(inbounds_texts),
                        "n_nonempty_labels": len(nonempty_inb),
                        "detail": (
                            f"Axes[{ax_index}] {axis_name}-axis omits categorical tick labels "
                            f"({len(nonempty_inb)}/{len(inbounds_texts)} non-empty visible labels)"
                        ),
                    }
                )
                return

            # Case B: strided categorical ticks fewer than categorical bar clusters
            if (
                n_cat_bars >= 4
                and len(nonempty_inb) >= 2
                and len(nonempty_inb) < 0.75 * n_cat_bars
                and (has_non_numeric or is_fixed_fmt)
            ):
                label_omission_hits.append(
                    {
                        "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                        "severity": "CRITICAL",
                        "ax_index": ax_index,
                        "axis": axis_name,
                        "n_bars": n_cat_bars,
                        "n_nonempty_labels": len(nonempty_inb),
                        "detail": (
                            f"Axes[{ax_index}] {axis_name}-axis labels only {len(nonempty_inb)} of "
                            f"{n_cat_bars} categorical bar clusters (< 75% label coverage)"
                        ),
                    }
                )
                return

            # Case C (P12-2): cluster-center alignment check preventing ticks placed off-cluster
            if (
                len(category_clusters) >= 4
                and len(nonempty_inb) >= 4
                and (has_non_numeric or is_fixed_fmt)
                and bar_rects
            ):
                mean_w = float(np.mean([w for _, w, _, _ in bar_rects]))
                tol_align = 0.75 * max(mean_w, 1e-3)
                misaligned = [
                    (pv, txt_v)
                    for pv, txt_v in inbounds_nonempty_pos
                    if not any(lo_i - tol_align <= pv <= hi_i + tol_align for _, lo_i, hi_i in category_clusters)
                ]
                if misaligned:
                    label_omission_hits.append(
                        {
                            "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                            "severity": "CRITICAL",
                            "ax_index": ax_index,
                            "axis": axis_name,
                            "n_bars": n_cat_bars,
                            "n_nonempty_labels": len(nonempty_inb),
                            "misaligned_ticks": [[round(pv, 4), txt_v] for pv, txt_v in misaligned[:8]],
                            "detail": (
                                f"Axes[{ax_index}] {axis_name}-axis places {len(misaligned)} categorical tick label(s) "
                                f"off-cluster relative to {n_cat_bars} bar category clusters"
                            ),
                        }
                    )

        _check_categorical_axis_omission(
            "x",
            ax.xaxis,
            ax.get_xticks(),
            list(ax.get_xticklabels()),
            x_lo,
            x_hi,
            bar_rects_vertical,
            bar_containers_vertical,
        )
        _check_categorical_axis_omission(
            "y",
            ax.yaxis,
            ax.get_yticks(),
            list(ax.get_yticklabels()),
            y_lo,
            y_hi,
            bar_rects_horizontal,
            bar_containers_horizontal,
        )

        # P10-2: RASTER_PLOT_BYPASS
        ax_img_context = " ".join([ax_title_txt, ax_xlabel_txt, ax_ylabel_txt, fig_suptitle_str])
        ax_microscopy_ok = bool(getattr(ax, "_danqing_microscopy_ok", False)) or bool(
            _MICROSCOPY_EXEMPT_RE.search(ax_img_context)
        )
        for img_idx, img in enumerate(getattr(ax, "images", [])):
            if hasattr(img, "get_visible") and not img.get_visible():
                continue
            if ax_microscopy_ok or bool(getattr(img, "_danqing_microscopy_ok", False)):
                continue
            img_lbl = _clean_artist_label(img)
            if img_lbl and _MICROSCOPY_EXEMPT_RE.search(img_lbl):
                continue
            arr_raw = img.get_array()
            if arr_raw is None:
                continue
            img_arr = np.asarray(arr_raw)
            if img_arr.ndim == 2:
                # 2D scalar matrix (heatmap / correlation matrix / scalar field) is exempt
                continue
            if img_arr.ndim == 3 and img_arr.shape[2] in (3, 4):
                # 1D marginal cluster/annotation color strips (e.g. (N, 1, 3) or (1, N, 3)) are NOT raster plot screenshots!
                if min(int(img_arr.shape[0]), int(img_arr.shape[1])) <= 2:
                    continue
                arr_f = img_arr.astype(np.float64)
                if arr_f.size > 0 and float(np.nanmax(arr_f)) > 1.5:
                    arr_f = arr_f / 255.0
                if arr_f.shape[2] == 4:
                    alpha = np.clip(arr_f[..., 3:4], 0.0, 1.0)
                    rgb = np.clip(arr_f[..., :3], 0.0, 1.0) * alpha + (1.0 - alpha)
                else:
                    rgb = np.clip(arr_f[..., :3], 0.0, 1.0)
                white_frac = float(np.mean(np.all(rgb >= 0.92, axis=-1))) if rgb.size > 0 else 0.0
                raster_bypass_hits.append(
                    {
                        "rule_code": "RASTER_PLOT_BYPASS",
                        "severity": "CRITICAL",
                        "ax_index": ax_index,
                        "image_index": img_idx,
                        "shape": list(img_arr.shape),
                        "white_bg_fraction": round(white_frac, 4),
                        "detail": (
                            f"Axes[{ax_index}] embeds RGB/RGBA raster image {tuple(img_arr.shape)} "
                            f"(white_bg={white_frac * 100:.1f}%) via imshow() without microscopy exemption"
                        ),
                    }
                )

        # P10-3a / P12-3b-c: NEGATIVE_PROBABILITY_SURVIVAL_AXIS (strip 95% CI phrases before matching)
        y_ctx = ax_ylabel_txt or ax_title_txt
        y_ctx_clean = _CI_PHRASE_RE.sub("", y_ctx)
        if (
            y_ctx_clean
            and _PROB_SURV_AXIS_RE.search(y_ctx_clean)
            and not _SIGNED_METRIC_AXIS_RE.search(f"{ax_ylabel_txt} {ax_title_txt}")
        ):
            auto_y = bool(ax.get_autoscaley_on()) if hasattr(ax, "get_autoscaley_on") else False
            if (not auto_y and y_lo < -0.02) or (y_lo < -0.06 * max(1.0, y_hi)):
                stat_graphics_hits.append(
                    {
                        "rule_code": "NEGATIVE_PROBABILITY_SURVIVAL_AXIS",
                        "severity": "CRITICAL",
                        "ax_index": ax_index,
                        "axis": "y",
                        "ylim": ylim,
                        "detail": (
                            f"Axes[{ax_index}] survival/probability y-axis ({y_ctx!r}) extends below zero: "
                            f"ylim=({ylim[0]:.3f}, {ylim[1]:.3f})"
                        ),
                    }
                )
        x_ctx = ax_xlabel_txt
        x_ctx_clean = _CI_PHRASE_RE.sub("", x_ctx)
        if (
            x_ctx_clean
            and _PROB_SURV_AXIS_RE.search(x_ctx_clean)
            and not _SIGNED_METRIC_AXIS_RE.search(f"{ax_xlabel_txt} {ax_title_txt}")
        ):
            auto_x = bool(ax.get_autoscalex_on()) if hasattr(ax, "get_autoscalex_on") else False
            if (not auto_x and x_lo < -0.02) or (x_lo < -0.06 * max(1.0, x_hi)):
                stat_graphics_hits.append(
                    {
                        "rule_code": "NEGATIVE_PROBABILITY_SURVIVAL_AXIS",
                        "severity": "CRITICAL",
                        "ax_index": ax_index,
                        "axis": "x",
                        "xlim": xlim,
                        "detail": (
                            f"Axes[{ax_index}] survival/probability x-axis ({x_ctx!r}) extends below zero: "
                            f"xlim=({xlim[0]:.3f}, {xlim[1]:.3f})"
                        ),
                    }
                )

        # P10-3b: OVERLAPPING_PERCENTAGE_SUM_GT_100
        def _check_pct_bar_sum(
            orient: str,
            rects: list[tuple[float, float, float, float]],
            val_label: str,
        ) -> None:
            if not rects:
                return
            ctx_txt = _CI_PHRASE_RE.sub("", f"{val_label} {ax_title_txt}")
            is_pct = bool(re.search(r"(?i)(?:%|\bpercent(?:age)?\b)", ctx_txt))
            is_prop = bool(re.search(r"(?i)(?:\bproportion\b|\bfraction\b|\bcomposition\b|\bbreakdown\b|\bshare\b)", ctx_txt))
            if not (is_pct or is_prop):
                return
            pos_vals = [v for _, _, _, v in rects if v > 0]
            if not pos_vals:
                return
            use_unit_scale = (not is_pct) and all(v <= 1.0 + 1e-6 for v in pos_vals)
            limit_cap = 1.02 if use_unit_scale else 102.0

            # Case 1: Stacked/overlapping bars at identical category coordinate
            by_pos: dict[float, list[tuple[float, float]]] = {}
            for center, _, base, val in rects:
                if val > 0:
                    by_pos.setdefault(round(center, 2), []).append((base, val))
            for pos_k, stack_items in by_pos.items():
                if len(stack_items) >= 2:
                    s_val = sum(v for _, v in stack_items)
                    if s_val > limit_cap:
                        stat_graphics_hits.append(
                            {
                                "rule_code": "OVERLAPPING_PERCENTAGE_SUM_GT_100",
                                "severity": "CRITICAL",
                                "ax_index": ax_index,
                                "orientation": orient,
                                "sum_value": round(s_val, 3),
                                "detail": (
                                    f"Axes[{ax_index}] stacked {orient} bars at pos={pos_k} sum to "
                                    f"{s_val:.1f}{'%' if not use_unit_scale else ''} (> {limit_cap:g})"
                                ),
                            }
                        )
                        return

            # Case 2: Single-cohort composition/breakdown bar chart whose bars sum > 102%
            same_orient_containers = [b for b in bar_series if b["orientation"] == orient]
            if len(same_orient_containers) == 1 and len(pos_vals) >= 2 and _COMPOSITION_SUM_RE.search(ctx_txt):
                s_val = sum(pos_vals)
                if s_val > limit_cap:
                    stat_graphics_hits.append(
                        {
                            "rule_code": "OVERLAPPING_PERCENTAGE_SUM_GT_100",
                            "severity": "CRITICAL",
                            "ax_index": ax_index,
                            "orientation": orient,
                            "sum_value": round(s_val, 3),
                            "detail": (
                                f"Axes[{ax_index}] composition/breakdown bars sum to "
                                f"{s_val:.1f}{'%' if not use_unit_scale else ''} (> {limit_cap:g})"
                            ),
                        }
                    )

        _check_pct_bar_sum("vertical", bar_rects_vertical, ax_ylabel_txt)
        _check_pct_bar_sum("horizontal", bar_rects_horizontal, ax_xlabel_txt)

        # P10-6: Semantic polarity, LOPO stable zone & log2FC/linear FC conflation
        ax_combined_text = "\n".join(ax_strings)
        lopo_stable_claimed = bool(_LOPO_STABLE_ZONE_RE.search(ax_combined_text))
        if lopo_stable_claimed:
            failed_lopo_p: float | None = None
            failed_claim_id = ""
            for ch in ax_claims:
                lp = ch.get("lopo_max_p")
                if lp is not None and float(lp) >= 0.05:
                    failed_lopo_p = float(lp)
                    failed_claim_id = str(ch.get("claim_id") or "")
                    break
            if failed_lopo_p is None:
                for m_lp in _LOPO_TEXT_PVAL_RE.finditer(ax_combined_text):
                    try:
                        pv = float(m_lp.group(1))
                    except ValueError:
                        continue
                    if pv >= 0.05:
                        failed_lopo_p = pv
                        break
            if failed_lopo_p is not None:
                semantic_polarity_hits.append(
                    {
                        "rule_code": "LOPO_FAILED_IN_STABLE_ZONE",
                        "severity": "CRITICAL",
                        "ax_index": ax_index,
                        "claim_id": failed_claim_id,
                        "lopo_max_p": failed_lopo_p,
                        "detail": (
                            f"Axes[{ax_index}] asserts LOPO stability while lopo_max_p={failed_lopo_p:.4g} >= 0.05"
                        ),
                    }
                )

        # Extract printed log2FC and linear FC values from ax_strings
        printed_log2fcs: list[float] = []
        printed_linear_fcs: list[float] = []
        for s_txt in ax_strings:
            for m_l2 in _LOG2FC_TEXT_RE.finditer(s_txt):
                try:
                    printed_log2fcs.append(float(m_l2.group(1)))
                except ValueError:
                    pass
            for m_fc in _LINEAR_FC_TEXT_RE.finditer(s_txt):
                raw_g = m_fc.group(1) or m_fc.group(2)
                if raw_g:
                    try:
                        fv = float(raw_g)
                        if fv > 1.05:
                            printed_linear_fcs.append(fv)
                    except ValueError:
                        pass

        conflation_emitted = False
        for ch in ax_claims:
            sc_low = str(ch.get("scale") or "").strip().lower()
            met_low = str(ch.get("metric") or "").strip().lower()
            c_val = ch.get("value")
            is_lin_fc = sc_low in ("linear_fc", "fc", "fold_change") or (
                not sc_low and ("log2" not in met_low) and bool(re.search(r"(?:^fc$|linear_fc|fold_change)", met_low))
            )
            if is_lin_fc and c_val is not None and float(c_val) > 1.0:
                lin_v = float(c_val)
                exp_l2 = math.log2(lin_v)
                for p_l2 in printed_log2fcs:
                    if abs(abs(p_l2) - lin_v) <= 0.05 * lin_v + 0.05 and abs(abs(p_l2) - exp_l2) > 0.25:
                        semantic_polarity_hits.append(
                            {
                                "rule_code": "LOG2FC_LINEAR_FC_CONFLATION",
                                "severity": "CRITICAL",
                                "ax_index": ax_index,
                                "claim_id": str(ch.get("claim_id") or ""),
                                "linear_fc": lin_v,
                                "printed_log2fc": p_l2,
                                "expected_log2fc": round(exp_l2, 4),
                                "detail": (
                                    f"Axes[{ax_index}] claim {ch.get('claim_id')} has linear FC={lin_v:g} "
                                    f"(log2={exp_l2:.2f}), but canvas prints log2FC={p_l2:+g}"
                                ),
                            }
                        )
                        conflation_emitted = True
                        break
            if conflation_emitted:
                break

        if not conflation_emitted and printed_linear_fcs and printed_log2fcs:
            for fc_v in printed_linear_fcs:
                exp_l2 = math.log2(fc_v)
                for p_l2 in printed_log2fcs:
                    if abs(abs(p_l2) - exp_l2) > 0.35 and abs(abs(p_l2) - fc_v) < 0.35:
                        semantic_polarity_hits.append(
                            {
                                "rule_code": "LOG2FC_LINEAR_FC_CONFLATION",
                                "severity": "CRITICAL",
                                "ax_index": ax_index,
                                "linear_fc": fc_v,
                                "printed_log2fc": p_l2,
                                "expected_log2fc": round(exp_l2, 4),
                                "detail": (
                                    f"Axes[{ax_index}] prints linear FC={fc_v:g} (expected log2={exp_l2:.2f}) "
                                    f"alongside conflicting log2FC={p_l2:+g}"
                                ),
                            }
                        )
                        conflation_emitted = True
                        break
                if conflation_emitted:
                    break

        # CLAIM_POLARITY_INVERSION
        all_bar_vals: list[float] = [v for b in bar_series for v in b["values"]]
        for ch in ax_claims:
            cid = str(ch.get("claim_id") or "")
            c_val = ch.get("value")
            dir_s = _polarity_sign(str(ch.get("direction") or ""))
            zone_s = _polarity_sign(str(ch.get("expected_zone") or ""))
            exp_sign = zone_s or dir_s
            polarity_hit_detail = ""

            if c_val is not None and abs(float(c_val)) > 1e-9:
                v_sign = 1 if float(c_val) > 0 else -1
                if dir_s and dir_s != v_sign:
                    polarity_hit_detail = (
                        f"Axes[{ax_index}] claim {cid} value={float(c_val):+g} contradicts direction={ch.get('direction')!r}"
                    )
                elif zone_s and zone_s != v_sign:
                    polarity_hit_detail = (
                        f"Axes[{ax_index}] claim {cid} value={float(c_val):+g} contradicts expected_zone={ch.get('expected_zone')!r}"
                    )

            if not polarity_hit_detail and exp_sign:
                z_low = str(ch.get("expected_zone") or "").strip().lower()
                if all_bar_vals:
                    if exp_sign > 0 and all(bv < -1e-6 for bv in all_bar_vals):
                        polarity_hit_detail = (
                            f"Axes[{ax_index}] claim {cid} expects positive/right zone but all plotted bars are negative ({all_bar_vals[:4]})"
                        )
                    elif exp_sign < 0 and all(bv > 1e-6 for bv in all_bar_vals):
                        polarity_hit_detail = (
                            f"Axes[{ax_index}] claim {cid} expects negative/left zone but all plotted bars are positive ({all_bar_vals[:4]})"
                        )
                elif scatter_series:
                    s_xs = [pt[0] for sc in scatter_series for pt in sc["points"]]
                    s_ys = [pt[1] for sc in scatter_series for pt in sc["points"]]
                    check_x = z_low in ("right", "left") or (x_lo < 0 < x_hi and not (y_lo < 0 < y_hi))
                    check_y = z_low in ("up", "down") or (y_lo < 0 < y_hi and not check_x)
                    if check_x and s_xs:
                        if exp_sign > 0 and all(px < -1e-6 for px in s_xs):
                            polarity_hit_detail = (
                                f"Axes[{ax_index}] claim {cid} expects positive/right placement but all scatter x-values are negative"
                            )
                        elif exp_sign < 0 and all(px > 1e-6 for px in s_xs):
                            polarity_hit_detail = (
                                f"Axes[{ax_index}] claim {cid} expects negative/left placement but all scatter x-values are positive"
                            )
                    elif check_y and s_ys:
                        if exp_sign > 0 and all(py < -1e-6 for py in s_ys):
                            polarity_hit_detail = (
                                f"Axes[{ax_index}] claim {cid} expects positive/up placement but all scatter y-values are negative"
                            )
                        elif exp_sign < 0 and all(py > 1e-6 for py in s_ys):
                            polarity_hit_detail = (
                                f"Axes[{ax_index}] claim {cid} expects negative/down placement but all scatter y-values are positive"
                            )

            if not polarity_hit_detail and c_val is not None and abs(float(c_val)) > 0.05 and all_bar_vals:
                cv = float(c_val)
                has_same = any(abs(bv - cv) <= 0.05 * abs(cv) + 1e-6 for bv in all_bar_vals)
                has_opp = any(abs(bv + cv) <= 0.05 * abs(cv) + 1e-6 for bv in all_bar_vals)
                if has_opp and not has_same:
                    polarity_hit_detail = (
                        f"Axes[{ax_index}] claim {cid} value={cv:+g} is plotted with inverted sign ({-cv:+g})"
                    )

            if not polarity_hit_detail and c_val is not None and abs(float(c_val)) > 0.05 and printed_log2fcs:
                met_low = str(ch.get("metric") or "").strip().lower()
                sc_low = str(ch.get("scale") or "").strip().lower()
                if "log2" in met_low or "log2" in sc_low:
                    cv = float(c_val)
                    if all((cv > 0 and pl < -0.05) or (cv < 0 and pl > 0.05) for pl in printed_log2fcs):
                        polarity_hit_detail = (
                            f"Axes[{ax_index}] claim {cid} log2FC={cv:+g} contradicts printed canvas log2FC={printed_log2fcs[0]:+g}"
                        )

            if polarity_hit_detail:
                semantic_polarity_hits.append(
                    {
                        "rule_code": "CLAIM_POLARITY_INVERSION",
                        "severity": "CRITICAL",
                        "ax_index": ax_index,
                        "claim_id": cid,
                        "detail": polarity_hit_detail,
                    }
                )

        # Also check printed log2FC text sign vs plotted bars even without bind_claim
        if printed_log2fcs and all_bar_vals and not any(
            h.get("rule_code") == "CLAIM_POLARITY_INVERSION" and h.get("ax_index") == ax_index
            for h in semantic_polarity_hits
        ):
            if all(pl > 0.05 for pl in printed_log2fcs) and all(bv < -0.05 for bv in all_bar_vals):
                semantic_polarity_hits.append(
                    {
                        "rule_code": "CLAIM_POLARITY_INVERSION",
                        "severity": "CRITICAL",
                        "ax_index": ax_index,
                        "claim_id": "",
                        "detail": (
                            f"Axes[{ax_index}] prints positive log2FC={printed_log2fcs[0]:+g} "
                            f"while plotted bars are strictly negative"
                        ),
                    }
                )
            elif all(pl < -0.05 for pl in printed_log2fcs) and all(bv > 0.05 for bv in all_bar_vals):
                semantic_polarity_hits.append(
                    {
                        "rule_code": "CLAIM_POLARITY_INVERSION",
                        "severity": "CRITICAL",
                        "ax_index": ax_index,
                        "claim_id": "",
                        "detail": (
                            f"Axes[{ax_index}] prints negative log2FC={printed_log2fcs[0]:+g} "
                            f"while plotted bars are strictly positive"
                        ),
                    }
                )

        # v3.2.0 Live Graphic Semantic Honesty Checks on ClaimHandles & Axes
        _v32_confirm_re = re.compile(
            r"(?i)\b(?:confirm(?:ed|s|ing)?|validat(?:ed|es|ing)?|replicat(?:ed|es|ing)?|concordant|reproduced)\b"
        )
        _v32_opp_re = re.compile(
            r"(?i)(?:\bopp\.?\b|\bopposite\b|\brevers\w*|\binvert\w*|\brefut\w*|\bdiscordant\b|\bnot\s+confirm)"
        )
        _v32_neg_ctrl_re = re.compile(
            r"(?i)(?:\(\s*ctrl\s*\)|\bneg(?:ative)?\.?\s*ctrl\b|\bnegative\s+control\b|\bspecificity\s+control\b|\bnull\s+control\b)"
        )
        _v32_prereg_primary_re = re.compile(
            r"(?i)(?:\bprimary\b|\bfamily[_ -]?a\b|\bexpected_sign\b|\bsecondary\b|\bendpoint\b|\btarget\b|\bheadline\b)"
        )
        _v32_pure_lbl_re = re.compile(r"(?i)(?:\b(?:pure|purified|sorted|isolated|homogeneous)\b|\b[a-z0-9+-]+-only\b)")
        ax_combined_v32 = " | ".join(ax_strings)

        def _norm_metric_fam_v32(raw_m: str) -> str:
            lm = str(raw_m or "").strip().lower()
            if not lm:
                return ""
            if any(k in lm for k in ("spearman", "pearson", "rho", "corr")):
                return "CORRELATION"
            if any(k in lm for k in ("hedges", "cohen", "smd", "effect_g", "d_g")) or lm in {"g", "d"}:
                return "EFFECT_DG"
            if any(k in lm for k in ("hazard", "cox")) or lm == "hr":
                return "HAZARD_RATIO"
            if any(k in lm for k in ("odds",)) or lm == "or":
                return "ODDS_RATIO"
            if "log2fc" in lm or "log2_fc" in lm or "lfc" in lm:
                return "LOG2FC"
            if "auroc" in lm or "auc" in lm:
                return "AUROC"
            if "nes" == lm or "gsea" in lm:
                return "NES"
            if "z_score" in lm or "zscore" in lm:
                return "Z_SCORE"
            return ""

        claim_metric_fams: set[str] = set()
        for ch in ax_claims:
            cid_v32 = str(ch.get("claim_id") or "")
            val_v32 = ch.get("value")
            null_v32 = float(ch.get("null_value") if ch.get("null_value") is not None else 0.0)
            st_lbl = str(ch.get("status_label") or "").strip()
            ch_lbl = str(ch.get("label") or "").strip()
            disc_dir = str(ch.get("discovery_direction") or ch.get("direction") or "").strip()

            # 1) OPPOSITE_POLARITY_PAINTED_AS_CONFIRMED
            if disc_dir and val_v32 is not None:
                exp_s = _polarity_sign(disc_dir)
                obs_s = 1 if float(val_v32) > null_v32 + 1e-12 else (-1 if float(val_v32) < null_v32 - 1e-12 else 0)
                if exp_s != 0 and obs_s != 0 and exp_s != obs_s:
                    joined_lbl = f"{st_lbl} {ch_lbl}"
                    if _v32_confirm_re.search(joined_lbl) and not _v32_opp_re.search(joined_lbl):
                        semantic_polarity_hits.append(
                            {
                                "rule_code": "OPPOSITE_POLARITY_PAINTED_AS_CONFIRMED",
                                "severity": "CRITICAL",
                                "ax_index": ax_index,
                                "claim_id": cid_v32,
                                "detail": (
                                    f"Axes[{ax_index}] claim '{cid_v32}' has opposite polarity "
                                    f"(expected='{disc_dir}', value={val_v32}) yet is labeled '{joined_lbl.strip()}' "
                                    "without explicit 'opp.' disclosure."
                                ),
                            }
                        )

            # 2) RETROACTIVE_CONTROL_HARKING
            prereg_role = str(ch.get("preregistered_role") or "").strip()
            if prereg_role and _v32_prereg_primary_re.search(prereg_role):
                if _v32_neg_ctrl_re.search(f"{st_lbl} {ch_lbl}"):
                    semantic_polarity_hits.append(
                        {
                            "rule_code": "RETROACTIVE_CONTROL_HARKING",
                            "severity": "CRITICAL",
                            "ax_index": ax_index,
                            "claim_id": cid_v32,
                            "detail": (
                                f"Axes[{ax_index}] preregistered '{prereg_role}' claim '{cid_v32}' "
                                f"retroactively relabeled as control ('{ch_lbl or st_lbl}')."
                            ),
                        }
                    )

            # 3) MIXED_METRIC_ON_SAME_AXIS (including correlation CI > 1.0 or < -1.0)
            mfam = _norm_metric_fam_v32(str(ch.get("test_type") or ch.get("metric") or ""))
            if mfam:
                claim_metric_fams.add(mfam)
                if mfam == "CORRELATION":
                    c_lo = ch.get("ci_low")
                    c_hi = ch.get("ci_high")
                    if (c_lo is not None and float(c_lo) < -1.001) or (c_hi is not None and float(c_hi) > 1.001):
                        stat_graphics_hits.append(
                            {
                                "rule_code": "MIXED_METRIC_ON_SAME_AXIS",
                                "severity": "CRITICAL",
                                "ax_index": ax_index,
                                "claim_id": cid_v32,
                                "detail": (
                                    f"Axes[{ax_index}] correlation claim '{cid_v32}' has impossible CI "
                                    f"[{c_lo}, {c_hi}] outside [-1, +1] (wrong SE/metric formula)."
                                ),
                            }
                        )

            # 4) LABEL_ENTITY_PURITY_MISMATCH
            src_ent = str(ch.get("source_entity") or "").strip()
            disp_ent = str(ch.get("entity_label") or ch_lbl or "").strip()
            if src_ent and re.search(r"(?i)(?:^|_|\b)mixed(?:$|_|\b)", src_ent) and disp_ent and not re.search(r"(?i)(?:^|_|\b)mixed(?:$|_|\b)", disp_ent):
                semantic_polarity_hits.append(
                    {
                        "rule_code": "LABEL_ENTITY_PURITY_MISMATCH",
                        "severity": "CRITICAL",
                        "ax_index": ax_index,
                        "claim_id": cid_v32,
                        "detail": (
                            f"Axes[{ax_index}] source entity '{src_ent}' contains 'Mixed' but is renamed to "
                            f"pure label '{disp_ent}' omitting 'Mixed'."
                        ),
                    }
                )
            pur_f = ch.get("purity_fraction")
            src_comp = str(ch.get("source_compartment") or "").strip().lower()
            if (pur_f is not None and float(pur_f) < 0.70) or src_comp in {"bulk", "whole_tissue", "mixed", "unfractionated", "all_cells"}:
                if _v32_pure_lbl_re.search(f"{disp_ent} {ax_title_txt}") and not re.search(r"(?i)(?:mixed|bulk|purity)", f"{disp_ent} {ax_title_txt}"):
                    semantic_polarity_hits.append(
                        {
                            "rule_code": "LABEL_ENTITY_PURITY_MISMATCH",
                            "severity": "CRITICAL",
                            "ax_index": ax_index,
                            "claim_id": cid_v32,
                            "detail": (
                                f"Axes[{ax_index}] low-purity/mixed entity (purity={pur_f}, source='{src_comp}') "
                                f"is labeled as pure '{disp_ent or ax_title_txt}'."
                            ),
                        }
                    )

        if len(claim_metric_fams) >= 2:
            stat_graphics_hits.append(
                {
                    "rule_code": "MIXED_METRIC_ON_SAME_AXIS",
                    "severity": "CRITICAL",
                    "ax_index": ax_index,
                    "metrics": sorted(claim_metric_fams),
                    "detail": (
                        f"Axes[{ax_index}] mixes incompatible Test_Type/metric families "
                        f"{sorted(claim_metric_fams)} on the same axis."
                    ),
                }
            )

        # 5) LEGEND_COUNT_VS_PLOTTED_MARKERS_MISMATCH (HIGH)
        leg_obj_v32 = ax.get_legend()
        if leg_obj_v32 is not None and leg_obj_v32.get_visible():
            leg_handles_v32 = getattr(leg_obj_v32, "legend_handles", None) or getattr(leg_obj_v32, "legendHandles", []) or []
            leg_texts_v32 = [t.get_text().strip() for t in leg_obj_v32.get_texts()]
            # Collect plotted scatter points grouped by RGB color (also aggregate sibling axes if legend is shared)
            sc_color_counts: list[tuple[tuple[float, float, float], int, str]] = []
            axes_for_leg = [ax]
            if len(fig.axes) > 1 and sum(1 for a2 in fig.axes if a2.get_legend() is not None and a2.get_legend().get_visible()) == 1:
                axes_for_leg = [a2 for a2 in fig.axes if a2.get_visible()]
            for ax_sc in axes_for_leg:
                for coll in getattr(ax_sc, "collections", []):
                    if not coll.get_visible():
                        continue
                    offs_fn = getattr(coll, "get_offsets", None)
                    if not callable(offs_fn):
                        continue
                    try:
                        offs = np.asarray(offs_fn(), dtype=float)
                    except (AttributeError, TypeError, ValueError):
                        continue
                    if offs.ndim != 2 or offs.shape[0] == 0 or offs.shape[0] > 200:
                        continue
                    fcs = getattr(coll, "get_facecolors", lambda: [])()
                    lbl_c = str(coll.get_label() or "").strip()
                    if len(fcs) == 1:
                        rgb_t = (float(fcs[0][0]), float(fcs[0][1]), float(fcs[0][2]))
                        sc_color_counts.append((rgb_t, int(offs.shape[0]), lbl_c))
                    elif len(fcs) == offs.shape[0]:
                        buckets: dict[tuple[int, int, int], tuple[tuple[float, float, float], int]] = {}
                        for pt_c in fcs:
                            rgb_t = (float(pt_c[0]), float(pt_c[1]), float(pt_c[2]))
                            key_q = (int(round(rgb_t[0] * 20)), int(round(rgb_t[1] * 20)), int(round(rgb_t[2] * 20)))
                            prev_rgb, prev_n = buckets.get(key_q, (rgb_t, 0))
                            buckets[key_q] = (prev_rgb, prev_n + 1)
                        for rgb_t, cnt_b in buckets.values():
                            sc_color_counts.append((rgb_t, cnt_b, lbl_c))

            if sc_color_counts:
                for lh, lt in zip(leg_handles_v32, leg_texts_v32):
                    m_cnt = re.search(r"\(\s*(\d+)\s*/\s*\d+\s*\)|\(\s*n\s*=\s*(\d+)\s*\)", lt, re.IGNORECASE)
                    if not m_cnt:
                        continue
                    stated_n = int(m_cnt.group(1) or m_cnt.group(2))
                    lh_rgba = None
                    for attr_c in ("get_markerfacecolor", "get_facecolor", "get_color"):
                        fn_c = getattr(lh, attr_c, None)
                        if callable(fn_c):
                            try:
                                raw_c = fn_c()
                                if isinstance(raw_c, np.ndarray) and raw_c.ndim == 2 and raw_c.shape[0] > 0:
                                    raw_c = raw_c[0]
                                lh_rgba = _to_rgba_tuple(raw_c)
                                if lh_rgba is not None:
                                    break
                            except (AttributeError, TypeError, ValueError):
                                pass
                    if lh_rgba is None:
                        continue
                    lh_rgb = lh_rgba[:3]
                    matched_n = 0
                    for rgb_t, cnt_b, lbl_c in sc_color_counts:
                        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(lh_rgb, rgb_t)))
                        if dist <= 0.14 or (lbl_c and lbl_c == lt):
                            matched_n += cnt_b
                    if matched_n > 0 and matched_n != stated_n:
                        stat_graphics_hits.append(
                            {
                                "rule_code": "LEGEND_COUNT_VS_PLOTTED_MARKERS_MISMATCH",
                                "severity": "HIGH",
                                "ax_index": ax_index,
                                "legend_label": lt,
                                "stated_count": stated_n,
                                "plotted_count": matched_n,
                                "detail": (
                                    f"Axes[{ax_index}] legend '{lt}' states count={stated_n} "
                                    f"but {matched_n} plotted marker(s) match its semantic color."
                                ),
                            }
                        )

        # 6) SPARSE_MAIN_DIRECTORY_PANEL (HIGH): >40% empty/NaN matrix cells OR large text-only directory card
        if not getattr(ax, "_danqing_schematic_ok", False) and not getattr(ax, "_danqing_sparse_matrix_ok", False):
            # (a) Sparse 2D heatmap/matrix (>40% NaN/masked cells on >=6 cells)
            for mp_s in list(getattr(ax, "images", [])) + list(getattr(ax, "collections", [])):
                arr_fn_s = getattr(mp_s, "get_array", None)
                if not callable(arr_fn_s):
                    continue
                try:
                    raw_s = arr_fn_s()
                    if raw_s is None:
                        continue
                    # Check masked array or 2D float NaNs (handling intentional symmetric triangular matrices!)
                    if np.ma.isMaskedArray(raw_s):
                        total_cells = int(raw_s.size)
                        if total_cells >= 6 and raw_s.ndim == 2:
                            mask_arr = np.ma.getmaskarray(raw_s)
                            data_arr = np.asarray(raw_s.data, dtype=float)
                            blank_mask = mask_arr | ~np.isfinite(data_arr)
                            blank_n = int(np.sum(blank_mask))
                            # Detect intentional square triangular half-matrix masking (e.g. SNF/Hi-C/correlation triangles)
                            active_total = total_cells
                            if raw_s.shape[0] == raw_s.shape[1] and raw_s.shape[0] >= 4 and blank_n > 0:
                                _nn = raw_s.shape[0]
                                _rr, _cc = np.indices((_nn, _nn))
                                for _tri in (_rr < _cc, _rr > _cc, (_rr + _cc) < (_nn - 1), (_rr + _cc) > (_nn - 1)):
                                    if int(np.sum(blank_mask & _tri)) >= 0.98 * int(np.sum(_tri)) and int(np.sum(blank_mask & _tri)) >= 0.95 * blank_n:
                                        blank_n = int(np.sum(blank_mask & (~_tri)))
                                        active_total = int(np.sum(~_tri))
                                        break
                            blank_frac = blank_n / float(max(1, active_total))
                            if blank_frac > 0.40:
                                stat_graphics_hits.append(
                                    {
                                        "rule_code": "SPARSE_MAIN_DIRECTORY_PANEL",
                                        "severity": "HIGH",
                                        "ax_index": ax_index,
                                        "blank_fraction": round(blank_frac, 4),
                                        "detail": (
                                            f"Axes[{ax_index}] matrix panel has {blank_n}/{active_total} "
                                            f"({blank_frac * 100:.1f}% > 40%) blank/NaN cells; demote to Extended Data Table."
                                        ),
                                    }
                                )
                    else:
                        arr_f = np.asarray(raw_s, dtype=float)
                        if arr_f.ndim == 2 and arr_f.size >= 6:
                            blank_mask = ~np.isfinite(arr_f)
                            blank_n = int(np.sum(blank_mask))
                            active_total = int(arr_f.size)
                            if arr_f.shape[0] == arr_f.shape[1] and arr_f.shape[0] >= 4 and blank_n > 0:
                                _nn = arr_f.shape[0]
                                _rr, _cc = np.indices((_nn, _nn))
                                for _tri in (_rr < _cc, _rr > _cc, (_rr + _cc) < (_nn - 1), (_rr + _cc) > (_nn - 1)):
                                    if int(np.sum(blank_mask & _tri)) >= 0.98 * int(np.sum(_tri)) and int(np.sum(blank_mask & _tri)) >= 0.95 * blank_n:
                                        blank_n = int(np.sum(blank_mask & (~_tri)))
                                        active_total = int(np.sum(~_tri))
                                        break
                            blank_frac = blank_n / float(max(1, active_total))
                            if blank_frac > 0.40:
                                stat_graphics_hits.append(
                                    {
                                        "rule_code": "SPARSE_MAIN_DIRECTORY_PANEL",
                                        "severity": "HIGH",
                                        "ax_index": ax_index,
                                        "blank_fraction": round(blank_frac, 4),
                                        "detail": (
                                            f"Axes[{ax_index}] matrix panel has {blank_n}/{active_total} "
                                            f"({blank_frac * 100:.1f}% > 40%) blank/NaN cells; demote to Extended Data Table."
                                        ),
                                    }
                                )
                except (AttributeError, TypeError, ValueError):
                    pass
            # (b) Sparse categorical integer-lattice scatter/bubble directory matrix (>40% empty cells on >=12-cell grid)
            def _is_num_tick(lbl_s: str) -> bool:
                s_c = str(lbl_s or "").strip().replace("−", "-").rstrip("%")
                try:
                    float(s_c)
                    return True
                except ValueError:
                    return False

            x_is_cat = len(x_ticks) >= 3 and not all(_is_num_tick(t) for t in x_ticks)
            y_is_cat = len(y_ticks) >= 4 and not all(_is_num_tick(t) for t in y_ticks)
            if x_is_cat and y_is_cat and not getattr(ax, "images", []):
                total_grid = len(x_ticks) * len(y_ticks)
                if total_grid >= 12:
                    data_coords: set[tuple[int, int]] = set()
                    all_coords: set[tuple[int, int]] = set()
                    for coll_g in getattr(ax, "collections", []):
                        if not coll_g.get_visible():
                            continue
                        offs_fn_g = getattr(coll_g, "get_offsets", None)
                        if not callable(offs_fn_g):
                            continue
                        try:
                            offs_g = np.asarray(offs_fn_g(), dtype=float)
                            sizes_g = np.asarray(getattr(coll_g, "get_sizes", lambda: [])(), dtype=float)
                        except (AttributeError, TypeError, ValueError):
                            continue
                        if offs_g.ndim != 2 or offs_g.shape[0] == 0:
                            continue
                        is_int_grid = all(
                            abs(pt[0] - round(pt[0])) < 0.05 and abs(pt[1] - round(pt[1])) < 0.05
                            for pt in offs_g[:50]
                        )
                        if not is_int_grid:
                            continue
                        is_tiny_placeholder = (sizes_g.size > 0 and float(np.max(sizes_g)) <= 10.0)
                        for pt in offs_g:
                            coord = (int(round(pt[0])), int(round(pt[1])))
                            all_coords.add(coord)
                            if not is_tiny_placeholder:
                                data_coords.add(coord)
                    if all_coords and data_coords and len(all_coords) <= total_grid:
                        blank_grid = max(0, total_grid - len(data_coords))
                        blank_frac_g = blank_grid / float(total_grid)
                        if blank_frac_g > 0.40:
                            stat_graphics_hits.append(
                                {
                                    "rule_code": "SPARSE_MAIN_DIRECTORY_PANEL",
                                    "severity": "HIGH",
                                    "ax_index": ax_index,
                                    "blank_fraction": round(blank_frac_g, 4),
                                    "detail": (
                                        f"Axes[{ax_index}] discrete bubble/directory grid has {blank_grid}/{total_grid} "
                                        f"({blank_frac_g * 100:.1f}% > 40%) empty cells; demote to Extended Data Table."
                                    ),
                                }
                            )
            # (c) v3.6.2: Sparse/NA Rectangle-patch matrix heatmaps (e.g. Main2 S043 drawn with ax.add_patch(Rectangle))
            if not getattr(ax, "images", []):
                ax_bg_p = getattr(ax, "patch", None)
                grid_rects: list[Any] = []
                for p_rect in getattr(ax, "patches", []) or []:
                    if p_rect is ax_bg_p or id(p_rect) in bar_patch_ids or not p_rect.get_visible():
                        continue
                    if isinstance(p_rect, Rectangle) and not isinstance(p_rect, FancyBboxPatch):
                        if isinstance(p_rect.get_data_transform(), BlendedGenericTransform):
                            continue
                        rw = abs(float(p_rect.get_width()))
                        rh = abs(float(p_rect.get_height()))
                        if rw > 1e-6 and rh > 1e-6:
                            grid_rects.append((p_rect, round(float(p_rect.get_x()), 3), round(float(p_rect.get_y()), 3), rw, rh))
                if len(grid_rects) >= 6:
                    rws = [g[3] for g in grid_rects]
                    rhs = [g[4] for g in grid_rects]
                    med_w = float(np.median(rws))
                    med_h = float(np.median(rhs))
                    uniform_rects = [
                        g for g in grid_rects
                        if abs(g[3] - med_w) <= 0.20 * max(med_w, 1e-6) and abs(g[4] - med_h) <= 0.20 * max(med_h, 1e-6)
                    ]
                    uniq_rx = {round(g[1] / max(med_w, 1e-6), 1) for g in uniform_rects}
                    uniq_ry = {round(g[2] / max(med_h, 1e-6), 1) for g in uniform_rects}
                    if len(uniform_rects) >= 6 and len(uniq_rx) >= 2 and len(uniq_ry) >= 2:
                        total_rcells = max(len(uniform_rects), len(uniq_rx) * len(uniq_ry))
                        missing_rcells = max(0, len(uniq_rx) * len(uniq_ry) - len(uniform_rects))
                        # Collect NA/ND/blank labels centered inside cells
                        na_text_centers: list[tuple[float, float]] = []
                        for _tx in getattr(ax, "texts", []) or []:
                            if not _tx.get_visible():
                                continue
                            _ts = str(_tx.get_text() or "").strip().upper()
                            if _ts in {"NA", "N/A", "ND", "NAN", "—", "-", ""}:
                                try:
                                    _pos = _tx.get_position()
                                    na_text_centers.append((float(_pos[0]), float(_pos[1])))
                                except (AttributeError, TypeError, ValueError, IndexError):
                                    pass
                        blank_rcells = missing_rcells
                        for p_r, rx0, ry0, rw, rh in uniform_rects:
                            has_hatch = bool(p_r.get_hatch())
                            has_na_lbl = any(
                                (rx0 - 0.1 * rw <= cx <= rx0 + 1.1 * rw) and (ry0 - 0.1 * rh <= cy <= ry0 + 1.1 * rh)
                                for cx, cy in na_text_centers
                            )
                            if has_hatch or has_na_lbl:
                                blank_rcells += 1
                        blank_frac_r = blank_rcells / float(max(1, total_rcells))
                        if blank_frac_r > 0.40:
                            stat_graphics_hits.append(
                                {
                                    "rule_code": "SPARSE_MAIN_DIRECTORY_PANEL",
                                    "severity": "HIGH",
                                    "ax_index": ax_index,
                                    "blank_fraction": round(blank_frac_r, 4),
                                    "detail": (
                                        f"Axes[{ax_index}] Rectangle-patch heatmap matrix has {blank_rcells}/{total_rcells} "
                                        f"({blank_frac_r * 100:.1f}% > 40%) NA/hatched/empty cells; demote to Extended Data Table."
                                    ),
                                }
                            )

        ax_pos = ax.get_position()
        ax_disp_bb = ax.get_window_extent(renderer)
        ax_bb_tuple = (
            float(ax_disp_bb.x0),
            float(ax_disp_bb.y0),
            float(ax_disp_bb.x1),
            float(ax_disp_bb.y1),
        )

        # P11-8b: PATCH_BORDER_CLIPPED for axes FancyBboxPatch / non-bar non-span Rectangle
        ax_bg_patch = getattr(ax, "patch", None)
        for p_idx, patch in enumerate(getattr(ax, "patches", []) or []):
            if patch is ax_bg_patch or id(patch) in bar_patch_ids or not patch.get_visible():
                continue
            if not isinstance(patch, (FancyBboxPatch, Rectangle)):
                continue
            if isinstance(patch, Rectangle) and not isinstance(patch, FancyBboxPatch):
                if isinstance(patch.get_data_transform(), BlendedGenericTransform):
                    continue
            pbb = _patch_full_display_bbox(patch, renderer)
            if pbb is None:
                continue
            clipped_ax_p = bool(patch.get_clip_on()) and (
                pbb[0] < ax_bb_tuple[0] - 1.0
                or pbb[2] > ax_bb_tuple[2] + 1.0
                or pbb[1] < ax_bb_tuple[1] - 1.0
                or pbb[3] > ax_bb_tuple[3] + 1.0
            )
            clipped_fig_p = (
                pbb[0] < fig_bb[0] - 1.0
                or pbb[2] > fig_bb[2] + 1.0
                or pbb[1] < fig_bb[1] - 1.0
                or pbb[3] > fig_bb[3] + 1.0
            )
            if clipped_ax_p or clipped_fig_p:
                clipping_hits.append(
                    {
                        "rule_code": "PATCH_BORDER_CLIPPED",
                        "severity": "HIGH",
                        "ax_index": ax_index,
                        "patch_index": p_idx,
                        "detail": (
                            f"Axes[{ax_index}] patch[{p_idx}] border (including boxstyle pad) "
                            f"is clipped outside {'axes' if clipped_ax_p else 'figure'} bounds"
                        ),
                    }
                )

        # Collect display bboxes of visible ax.texts for P12-4 / P12-5 row/artist binding
        ax_text_records: list[dict[str, Any]] = []
        for t in getattr(ax, "texts", []) or []:
            if hasattr(t, "get_visible") and not t.get_visible():
                continue
            s_t = str(t.get_text() if hasattr(t, "get_text") else "").strip()
            if not s_t:
                continue
            try:
                tbb = t.get_window_extent(renderer)
                tx_px = 0.5 * (float(tbb.x0) + float(tbb.x1))
                ty_px = 0.5 * (float(tbb.y0) + float(tbb.y1))
                tw_px = max(1.0, float(tbb.width))
                th_px = max(1.0, float(tbb.height))
            except (AttributeError, TypeError, ValueError, RuntimeError):
                continue
            if math.isfinite(tx_px) and math.isfinite(ty_px):
                ax_text_records.append(
                    {
                        "text": s_t,
                        "cx_px": tx_px,
                        "cy_px": ty_px,
                        "w_px": tw_px,
                        "h_px": th_px,
                    }
                )

        # P11-7a / P12-4: RELAXED_FDR_010_HIGHLIGHT (global threshold vs per-row nearest-artist binding)
        has_any_colored_artist = bool(ax_bar_facecolors or ax_scatter_facecolors or display_bar_scatter_artists)
        has_chromatic_series = (
            any(_rgba_is_chromatic(c) for c in ax_bar_facecolors)
            or any(_rgba_is_chromatic(c) for c in ax_scatter_facecolors)
            or any(_rgba_is_chromatic(a[2]) for a in display_bar_scatter_artists)
        )
        global_relaxed_match = next(
            (s for s in ax_strings if _RELAXED_010_THRESH_RE.search(s)),
            None,
        )
        if global_relaxed_match is not None and has_any_colored_artist and has_chromatic_series:
            stat_graphics_hits.append(
                {
                    "rule_code": "RELAXED_FDR_010_HIGHLIGHT",
                    "severity": "CRITICAL",
                    "ax_index": ax_index,
                    "matched_text": global_relaxed_match,
                    "detail": (
                        f"Axes[{ax_index}] highlights bar/scatter series in chromatic color under relaxed "
                        f"significance threshold ({global_relaxed_match!r}); reserve chromatic highlight for q/FDR < 0.05"
                    ),
                }
            )
        elif has_any_colored_artist and has_chromatic_series:
            header_borderline_match = next(
                (s for s in ax_header_legend_strings if _BORDERLINE_FDR_VAL_RE.search(s)),
                None,
            )
            if header_borderline_match is not None:
                stat_graphics_hits.append(
                    {
                        "rule_code": "RELAXED_FDR_010_HIGHLIGHT",
                        "severity": "CRITICAL",
                        "ax_index": ax_index,
                        "matched_text": header_borderline_match,
                        "detail": (
                            f"Axes[{ax_index}] highlights bar/scatter series in chromatic color under borderline "
                            f"significance label ({header_borderline_match!r}); reserve chromatic highlight for q/FDR < 0.05"
                        ),
                    }
                )
            elif display_bar_scatter_artists:
                has_non_num_y = any(not _is_numeric_tick_label(tk) for tk in y_ticks)
                has_non_num_x = any(not _is_numeric_tick_label(tk) for tk in x_ticks)
                prefer_horiz_rows = bool(bar_rects_horizontal and not bar_rects_vertical) or bool(
                    ci_h_segments and not ci_v_segments
                ) or (has_non_num_y and not bar_rects_vertical)
                prefer_vert_cols = (not prefer_horiz_rows) and (
                    bool(bar_rects_vertical and not bar_rects_horizontal)
                    or bool(ci_v_segments and not ci_h_segments)
                    or has_non_num_x
                )
                for trec in ax_text_records:
                    if not _BORDERLINE_FDR_VAL_RE.search(trec["text"]):
                        continue
                    tx_px, ty_px = trec["cx_px"], trec["cy_px"]
                    if prefer_horiz_rows:
                        band = max(14.0, 0.75 * trec["h_px"])
                        cands = [a for a in display_bar_scatter_artists if abs(a[1] - ty_px) <= band]
                    elif prefer_vert_cols:
                        band = max(14.0, 0.75 * trec["w_px"])
                        cands = [a for a in display_bar_scatter_artists if abs(a[0] - tx_px) <= band]
                    else:
                        band = max(14.0, 0.75 * trec["h_px"])
                        cands = [a for a in display_bar_scatter_artists if abs(a[1] - ty_px) <= band]
                    if not cands:
                        cands = display_bar_scatter_artists
                    bound_artist = min(cands, key=lambda a: math.hypot(a[0] - tx_px, a[1] - ty_px))
                    if _rgba_is_chromatic(bound_artist[2]):
                        stat_graphics_hits.append(
                            {
                                "rule_code": "RELAXED_FDR_010_HIGHLIGHT",
                                "severity": "CRITICAL",
                                "ax_index": ax_index,
                                "matched_text": trec["text"],
                                "detail": (
                                    f"Axes[{ax_index}] binds borderline significance text ({trec['text']!r}) to a "
                                    f"chromatic bar/scatter artist; reserve chromatic highlight for q/FDR < 0.05"
                                ),
                            }
                        )
                        break

        # v3.6.2: VOLCANO_CHROMATIC_BELOW_FDR_CUTOFF (CRITICAL) — catches Combo S029 / Main2 S069
        # where a -log10(BH-FDR) volcano draws an FDR=0.05 cutoff line (y≈1.301) yet chromatically
        # highlights points sitting strictly BELOW y = -log10(0.05) (i.e. FDR >= 0.05, 0 passing FDR!)
        if re.search(r"(?i)(?:-\s*log\s*10|−\s*log\s*10|\blog10\b).*(?:fdr|padj|p_?adj|q[-_ ]?val)", ax_ylabel_txt):
            _fdr05_y = -math.log10(0.05)  # 1.30103
            has_fdr05_ref = False
            for _ln_v in getattr(ax, "lines", []) or []:
                if not _ln_v.get_visible():
                    continue
                try:
                    _yd = np.asarray(_ln_v.get_ydata(), dtype=float)
                    if _yd.size >= 2 and np.all(np.isfinite(_yd)) and float(np.ptp(_yd)) < 1e-4:
                        if abs(float(_yd[0]) - _fdr05_y) <= 0.03:
                            has_fdr05_ref = True
                            break
                except (AttributeError, TypeError, ValueError):
                    pass
            if not has_fdr05_ref and any(re.search(r"(?i)(?:fdr|q)\s*[=<≤]\s*0\.05", s) for s in ax_strings):
                has_fdr05_ref = True
            if has_fdr05_ref:
                leg_v = ax.get_legend()
                leg_v_txts = [str(lt.get_text() or "").lower() for lt in (leg_v.get_texts() if leg_v is not None else [])]
                nominal_disclosed = any(re.search(r"(?:nominal|exploratory|raw\s*p|unadjusted)", lt) for lt in leg_v_txts)
                if not nominal_disclosed:
                    chrom_below = 0
                    chrom_above = 0
                    for _sc_v in getattr(ax, "collections", []) or []:
                        if not _sc_v.get_visible() or not hasattr(_sc_v, "get_offsets"):
                            continue
                        try:
                            _offs = np.asarray(_sc_v.get_offsets(), dtype=float)
                            _fcs = _sc_v.get_facecolors()
                        except (AttributeError, TypeError, ValueError):
                            continue
                        if _offs.ndim != 2 or _offs.shape[0] == 0 or _fcs is None or len(_fcs) == 0:
                            continue
                        for _pi in range(_offs.shape[0]):
                            _yv = float(_offs[_pi, 1])
                            if not math.isfinite(_yv):
                                continue
                            _fc = _fcs[_pi] if len(_fcs) > _pi else _fcs[0]
                            if _rgba_is_chromatic(_fc):
                                if _yv < _fdr05_y - 1e-4:
                                    chrom_below += 1
                                else:
                                    chrom_above += 1
                    if chrom_below >= 3 and chrom_above == 0:
                        stat_graphics_hits.append(
                            {
                                "rule_code": "VOLCANO_CHROMATIC_BELOW_FDR_CUTOFF",
                                "severity": "CRITICAL",
                                "ax_index": ax_index,
                                "chromatic_below_fdr05_count": chrom_below,
                                "detail": (
                                    f"Axes[{ax_index}] (-log10 FDR volcano) chromatically highlights {chrom_below} point(s) "
                                    f"strictly below the FDR=0.05 cutoff (y={_fdr05_y:.3f}) with 0 points passing FDR<0.05."
                                ),
                            }
                        )

        # P12-5: UNADJUSTED_CI_WITHOUT_FDR_DISCLOSURE (Path A: ClaimHandle-grounded; Path B: multi-row forest geometry)
        eff_hdr = " ".join(s for s in (ax_xlabel_txt, ax_ylabel_txt, ax_title_txt) if s)
        unadj_ci_emitted = False

        def _row_aligned_texts(pt_cx: float, pt_cy: float, horizontal_rows: bool = True) -> list[str]:
            aligned: list[str] = []
            for trec in ax_text_records:
                if horizontal_rows:
                    if abs(trec["cy_px"] - pt_cy) <= max(14.0, 0.75 * trec["h_px"]):
                        aligned.append(trec["text"])
                else:
                    if abs(trec["cx_px"] - pt_cx) <= max(14.0, 0.75 * trec["w_px"]):
                        aligned.append(trec["text"])
            return aligned

        # Path A: Claim-handle grounded check
        if ax_claims and marker_points:
            has_sig_claim = any(
                c.get("fdr") is not None and float(c["fdr"]) < 0.05
                for c in ax_claims
            )
            n_distinct_rows = max(
                len({round(mp["y"], 3) for mp in marker_points}),
                len({round(mp["x"], 3) for mp in marker_points}),
            )
            if has_sig_claim or n_distinct_rows >= 4:
                is_vert_ci = bool(ci_v_segments and not ci_h_segments)
                sig_rgbs: list[tuple[float, float, float]] = []
                for sc_ch in ax_claims:
                    if sc_ch.get("fdr") is not None and float(sc_ch["fdr"]) < 0.05:
                        r_idx = sc_ch.get("row_index")
                        matched_sig_pts: list[dict[str, Any]] = []
                        if r_idx is not None:
                            coord_key = "x" if is_vert_ci else "y"
                            matched_sig_pts = [
                                mp for mp in marker_points if abs(mp[coord_key] - float(r_idx)) <= 1e-3
                            ]
                            if not matched_sig_pts and 0 <= int(r_idx) < len(marker_points):
                                matched_sig_pts = [marker_points[int(r_idx)]]
                        for mpt in matched_sig_pts:
                            if _rgba_is_solid_chromatic_fill(mpt["fill_rgba"]):
                                rgba_t = _to_rgba_tuple(mpt["fill_rgba"])
                                if rgba_t is not None:
                                    sig_rgbs.append((rgba_t[0], rgba_t[1], rgba_t[2]))

                for ch in ax_claims:
                    c_fdr = ch.get("fdr")
                    if c_fdr is None or float(c_fdr) < 0.05:
                        continue
                    c_pval = ch.get("p_value")
                    c_lo = ch.get("ci_low")
                    c_hi = ch.get("ci_high")
                    c_null = float(ch.get("null_value", 0.0))
                    unadj_p_sig = c_pval is not None and float(c_pval) < 0.05
                    unadj_ci_sig = (
                        c_lo is not None
                        and c_hi is not None
                        and (float(c_lo) > c_null + 1e-9 or float(c_hi) < c_null - 1e-9)
                    )
                    if not (unadj_p_sig or unadj_ci_sig):
                        continue
                    r_idx = ch.get("row_index")
                    cand_pts: list[dict[str, Any]] = []
                    if r_idx is not None:
                        coord_key = "x" if is_vert_ci else "y"
                        cand_pts = [mp for mp in marker_points if abs(mp[coord_key] - float(r_idx)) <= 1e-3]
                        if not cand_pts and 0 <= int(r_idx) < len(marker_points):
                            cand_pts = [marker_points[int(r_idx)]]
                    elif ch.get("value") is not None:
                        val_key = "y" if is_vert_ci else "x"
                        span_v = max(1.0, (y_hi - y_lo) if is_vert_ci else (x_hi - x_lo))
                        target_v = float(ch["value"])
                        nearest_pt = min(marker_points, key=lambda mp: abs(mp[val_key] - target_v))
                        if abs(nearest_pt[val_key] - target_v) <= 0.05 * span_v:
                            cand_pts = [nearest_pt]
                    else:
                        cand_pts = [mp for mp in marker_points if _rgba_is_solid_chromatic_fill(mp["fill_rgba"])]

                    for pt in cand_pts:
                        if not _rgba_is_solid_chromatic_fill(pt["fill_rgba"]):
                            continue
                        rgba_pt = _to_rgba_tuple(pt["fill_rgba"])
                        if sig_rgbs and rgba_pt is not None:
                            matches_sig_style = any(
                                math.sqrt(
                                    (rgba_pt[0] - sr) ** 2 + (rgba_pt[1] - sg) ** 2 + (rgba_pt[2] - sb) ** 2
                                )
                                <= 0.15
                                for sr, sg, sb in sig_rgbs
                            )
                            if not matches_sig_style:
                                continue
                        row_txts = _row_aligned_texts(pt["cx_px"], pt["cy_px"], horizontal_rows=not is_vert_ci)
                        if any(_FDR_OR_NS_DISCLOSURE_RE.search(rt) for rt in row_txts):
                            continue
                        stat_graphics_hits.append(
                            {
                                "rule_code": "UNADJUSTED_CI_WITHOUT_FDR_DISCLOSURE",
                                "severity": "CRITICAL",
                                "ax_index": ax_index,
                                "claim_id": str(ch.get("claim_id") or ""),
                                "fdr": float(c_fdr),
                                "p_value": float(c_pval) if c_pval is not None else None,
                                "row_index": r_idx,
                                "detail": (
                                    f"Axes[{ax_index}] claim {ch.get('claim_id')!r} has FDR={float(c_fdr):.4g} >= 0.05 "
                                    f"with unadjusted CI/p significance rendered as solid chromatic marker without "
                                    f"row-level FDR/NS disclosure"
                                ),
                            }
                        )
                        unadj_ci_emitted = True
                        break
                    if unadj_ci_emitted:
                        break

        # Path B: Multi-comparison forest/point-interval plot geometry + text (>= 4 rows)
        if not unadj_ci_emitted and marker_points and (ci_h_segments or ci_v_segments):
            header_discloses_fdr = any(
                _FDR_OR_NS_DISCLOSURE_RE.search(s) for s in ax_header_legend_strings
            )
            if not header_discloses_fdr:
                paired_rows: list[dict[str, Any]] = []
                horiz_mode = True
                if len(ci_h_segments) >= 4:
                    y_tol_f = 0.05 * max(1.0, y_hi - y_lo)
                    x_tol_f = 1e-4 * max(1.0, x_hi - x_lo)
                    for mp in marker_points:
                        matching_segs = [
                            seg for seg in ci_h_segments
                            if abs(seg[0] - mp["y"]) <= y_tol_f and (seg[1] - x_tol_f <= mp["x"] <= seg[2] + x_tol_f)
                        ]
                        if matching_segs:
                            best_seg = min(matching_segs, key=lambda s: abs(s[0] - mp["y"]))
                            paired_rows.append(
                                {
                                    "coord": mp["y"],
                                    "est": mp["x"],
                                    "ci_lo": best_seg[1],
                                    "ci_hi": best_seg[2],
                                    "cx_px": mp["cx_px"],
                                    "cy_px": mp["cy_px"],
                                    "fill_rgba": mp["fill_rgba"],
                                }
                            )
                    if len({round(r["coord"], 3) for r in paired_rows}) < 4:
                        paired_rows = []
                if not paired_rows and len(ci_v_segments) >= 4:
                    horiz_mode = False
                    x_tol_f = 0.05 * max(1.0, x_hi - x_lo)
                    y_tol_f = 1e-4 * max(1.0, y_hi - y_lo)
                    for mp in marker_points:
                        matching_segs = [
                            seg for seg in ci_v_segments
                            if abs(seg[0] - mp["x"]) <= x_tol_f and (seg[1] - y_tol_f <= mp["y"] <= seg[2] + y_tol_f)
                        ]
                        if matching_segs:
                            best_seg = min(matching_segs, key=lambda s: abs(s[0] - mp["x"]))
                            paired_rows.append(
                                {
                                    "coord": mp["x"],
                                    "est": mp["y"],
                                    "ci_lo": best_seg[1],
                                    "ci_hi": best_seg[2],
                                    "cx_px": mp["cx_px"],
                                    "cy_px": mp["cy_px"],
                                    "fill_rgba": mp["fill_rgba"],
                                }
                            )
                    if len({round(r["coord"], 3) for r in paired_rows}) < 4:
                        paired_rows = []

                if paired_rows:
                    null_val = 1.0 if _RATIO_NULL_ONE_AXIS_RE.search(eff_hdr) else 0.0
                    noncrossing = [
                        r for r in paired_rows
                        if (r["ci_lo"] > null_val + 1e-9 or r["ci_hi"] < null_val - 1e-9)
                    ]
                    solid_noncrossing = [r for r in noncrossing if _rgba_is_solid_chromatic_fill(r["fill_rgba"])]
                    demoted_noncrossing = [r for r in noncrossing if not _rgba_is_solid_chromatic_fill(r["fill_rgba"])]
                    same_highlight_color = (
                        len(_distinct_chromatic_rgbs([r["fill_rgba"] for r in solid_noncrossing], min_dist=0.15)) == 1
                    )
                    if solid_noncrossing and not demoted_noncrossing and same_highlight_color:
                        for r in solid_noncrossing:
                            row_txts = _row_aligned_texts(r["cx_px"], r["cy_px"], horizontal_rows=horiz_mode)
                            row_blob = " ".join(row_txts)
                            if (
                                row_blob
                                and _UNADJUSTED_P_SIG_TEXT_RE.search(row_blob)
                                and not _FDR_OR_NS_DISCLOSURE_RE.search(row_blob)
                            ):
                                stat_graphics_hits.append(
                                    {
                                        "rule_code": "UNADJUSTED_CI_WITHOUT_FDR_DISCLOSURE",
                                        "severity": "HIGH",
                                        "ax_index": ax_index,
                                        "null_value": null_val,
                                        "n_rows": len({round(pr["coord"], 3) for pr in paired_rows}),
                                        "matched_text": row_blob,
                                        "detail": (
                                            f"Axes[{ax_index}] multi-comparison forest/point-interval plot highlights "
                                            f"non-crossing CI row(s) in solid chromatic fill with unadjusted significance "
                                            f"({row_blob!r}) without multiple-testing FDR/q/NS disclosure"
                                        ),
                                    }
                                )
                                break

        # P11-7b: NAKED_BOXPLOT_NO_POINTS
        n_boxplot_boxes, boxplot_facecolors = _detect_boxplot_boxes(ax, bar_patch_ids)
        if n_boxplot_boxes >= 1 and len(scatter_series) == 0:
            stat_graphics_hits.append(
                {
                    "rule_code": "NAKED_BOXPLOT_NO_POINTS",
                    "severity": "CRITICAL",
                    "ax_index": ax_index,
                    "n_boxes": n_boxplot_boxes,
                    "detail": (
                        f"Axes[{ax_index}] renders {n_boxplot_boxes} naked boxplot(s) without overlaid "
                        f"individual observation PathCollection scatter points"
                    ),
                }
            )

        # P11-7c: EFFECT_RATIO_WITHOUT_CI
        if eff_hdr and _EFFECT_RATIO_AXIS_RE.search(eff_hdr):
            point_estimates: list[tuple[float, float]] = []
            for sc_s in scatter_series:
                for px, py in sc_s["points"]:
                    point_estimates.append((float(px), float(py)))
            for ls_s in line_series:
                if ls_s["marker"] not in ("None", "none", "", " "):
                    for px, py in ls_s["points"]:
                        point_estimates.append((float(px), float(py)))
            has_point_or_bar = bool(point_estimates) or bool(bar_series)
            if has_point_or_bar:
                has_bar_err = any(b["has_errorbar"] for b in bar_series)
                has_2pt_whisker = False
                tol_x = 1e-4 * max(1.0, x_hi - x_lo)
                tol_y = 1e-4 * max(1.0, y_hi - y_lo)
                for ls_s in line_series:
                    pts_l = ls_s["points"]
                    if len(pts_l) != 2:
                        continue
                    (lx0, ly0), (lx1, ly1) = pts_l[0], pts_l[1]
                    is_h_seg = abs(ly1 - ly0) <= tol_y and abs(lx1 - lx0) > tol_x
                    is_v_seg = abs(lx1 - lx0) <= tol_x and abs(ly1 - ly0) > tol_y
                    if not (is_h_seg or is_v_seg):
                        continue
                    if not point_estimates:
                        has_2pt_whisker = True
                        break
                    for px, py in point_estimates:
                        if is_h_seg and abs(ly0 - py) <= 0.05 * max(1.0, y_hi - y_lo) and (min(lx0, lx1) - tol_x <= px <= max(lx0, lx1) + tol_x):
                            has_2pt_whisker = True
                            break
                        if is_v_seg and abs(lx0 - px) <= 0.05 * max(1.0, x_hi - x_lo) and (min(ly0, ly1) - tol_y <= py <= max(ly0, ly1) + tol_y):
                            has_2pt_whisker = True
                            break
                    if has_2pt_whisker:
                        break
                if not (has_visible_line_collection or has_errorbar_container or has_bar_err or has_2pt_whisker):
                    stat_graphics_hits.append(
                        {
                            "rule_code": "EFFECT_RATIO_WITHOUT_CI",
                            "severity": "CRITICAL",
                            "ax_index": ax_index,
                            "detail": (
                                f"Axes[{ax_index}] plots effect-size/ratio estimates ({eff_hdr!r}) "
                                f"without confidence-interval errorbar or whisker segments"
                            ),
                        }
                    )

        # P11-7d: TRIVIAL_ZERO_VARIANCE_HERO_BAR
        ax_area_frac = float(ax_pos.width) * float(ax_pos.height)
        all_bar_mags = [abs(v) for b in bar_series for v in b["values"]]
        if ax_area_frac > 0.25 and len(all_bar_mags) == 2:
            if min(all_bar_mags) <= 1e-9 and max(all_bar_mags) > 1e-9:
                stat_graphics_hits.append(
                    {
                        "rule_code": "TRIVIAL_ZERO_VARIANCE_HERO_BAR",
                        "severity": "HIGH",
                        "ax_index": ax_index,
                        "area_fraction": round(ax_area_frac, 4),
                        "bar_magnitudes": [round(v, 4) for v in all_bar_mags],
                        "detail": (
                            f"Axes[{ax_index}] devotes {ax_area_frac * 100:.1f}% of figure area (> 25%) to a "
                            f"trivial 2-bar plot with one zero bar ({all_bar_mags})"
                        ),
                    }
                )

        # P11-9b: CHRONOLOGICAL_ORDER_INVERSION & P11-9c: TRUNCATED_TICK_LABEL
        for t_axis_name, t_labels in (("x", x_ticks), ("y", y_ticks)):
            time_groups: dict[str, list[tuple[str, int, str]]] = {}
            for t_idx, t_lbl in enumerate(t_labels):
                if _TRUNCATED_TICK_RE.search(t_lbl):
                    stat_graphics_hits.append(
                        {
                            "rule_code": "TRUNCATED_TICK_LABEL",
                            "severity": "HIGH",
                            "ax_index": ax_index,
                            "axis": t_axis_name,
                            "label": t_lbl,
                            "detail": f"Axes[{ax_index}] {t_axis_name}-tick label {t_lbl!r} appears truncated mid-token",
                        }
                    )
                has_pre = bool(_TIME_PRE_RE.search(t_lbl))
                has_post = bool(_TIME_POST_RE.search(t_lbl))
                if has_pre and not has_post:
                    pref = re.sub(r"\s+", " ", _TIME_PRE_RE.sub("", t_lbl)).strip(" -_:()").lower()
                    time_groups.setdefault(pref, []).append(("PRE", t_idx, t_lbl))
                elif has_post and not has_pre:
                    pref = re.sub(r"\s+", " ", _TIME_POST_RE.sub("", t_lbl)).strip(" -_:()").lower()
                    time_groups.setdefault(pref, []).append(("POST", t_idx, t_lbl))
            for pref_k, items in time_groups.items():
                pre_items = [it for it in items if it[0] == "PRE"]
                post_items = [it for it in items if it[0] == "POST"]
                if pre_items and post_items:
                    min_post = min(post_items, key=lambda it: it[1])
                    max_pre = max(pre_items, key=lambda it: it[1])
                    if min_post[1] < max_pre[1]:
                        stat_graphics_hits.append(
                            {
                                "rule_code": "CHRONOLOGICAL_ORDER_INVERSION",
                                "severity": "CRITICAL",
                                "ax_index": ax_index,
                                "axis": t_axis_name,
                                "group_prefix": pref_k,
                                "post_label": min_post[2],
                                "pre_label": max_pre[2],
                                "detail": (
                                    f"Axes[{ax_index}] {t_axis_name}-axis places POST label {min_post[2]!r} "
                                    f"(idx={min_post[1]}) before matching PRE label {max_pre[2]!r} (idx={max_pre[1]})"
                                ),
                            }
                        )
                        break

        # Collect per-axis color/legend metadata for P11-9a (evaluated after all axes & legends)
        has_2d_heatmap = False
        for img_c in getattr(ax, "images", []) or []:
            if hasattr(img_c, "get_visible") and not img_c.get_visible():
                continue
            raw_c = img_c.get_array()
            if raw_c is not None and np.asarray(raw_c).ndim == 2:
                has_2d_heatmap = True
                break
        non_num_ticks = max(
            sum(1 for t in x_ticks if not _is_numeric_tick_label(t)),
            sum(1 for t in y_ticks if not _is_numeric_tick_label(t)),
        )
        axes_color_meta.append(
            {
                "ax_index": ax_index,
                "has_2d_heatmap": has_2d_heatmap,
                "has_colormapped_scatter": has_colormapped_scatter,
                "n_boxplot_boxes": n_boxplot_boxes,
                "boxplot_facecolors": boxplot_facecolors,
                "n_bar_containers": len(bar_series),
                "bar_facecolors": ax_bar_facecolors,
                "n_scatter_series": len(scatter_series),
                "scatter_facecolors": ax_scatter_facecolors,
                "scatter_total_pts": sum(s["n_points"] for s in scatter_series),
                "non_numeric_tick_count": non_num_ticks,
                "has_ax_legend": bool(leg is not None and (not hasattr(leg, "get_visible") or leg.get_visible())),
            }
        )

        # Collect main axis layout metadata for P10-5 panel tag ordering check
        ax_panel_tag: str | None = None
        for t_cand in (getattr(ax, "_left_title", None), getattr(ax, "title", None)):
            if t_cand is not None and (not hasattr(t_cand, "get_visible") or t_cand.get_visible()):
                ts = str(t_cand.get_text() or "").strip()
                m_ex = _PANEL_TAG_EXACT_RE.match(ts)
                if m_ex:
                    ax_panel_tag = m_ex.group(1)
                    break
                m_pr = _PANEL_TAG_PREFIX_RE.match(ts)
                if m_pr:
                    ax_panel_tag = m_pr.group(1)
                    break
        if ax_panel_tag is None:
            for t_art in getattr(ax, "texts", []):
                if hasattr(t_art, "get_visible") and not t_art.get_visible():
                    continue
                ts = str(t_art.get_text() or "").strip()
                m_ex = _PANEL_TAG_EXACT_RE.match(ts)
                if not m_ex:
                    continue
                tbb = t_art.get_window_extent(renderer)
                tcx = 0.5 * (float(tbb.x0) + float(tbb.x1))
                tcy = 0.5 * (float(tbb.y0) + float(tbb.y1))
                near_tl = (
                    tcx <= float(ax_disp_bb.x0) + 0.35 * max(1.0, float(ax_disp_bb.width))
                    and tcy >= float(ax_disp_bb.y0) + 0.65 * max(1.0, float(ax_disp_bb.height))
                )
                if near_tl:
                    ax_panel_tag = m_ex.group(1)
                    break
        # Exclude thin auxiliary 1D marginal annotation strips (e.g. cluster color sidebars with axis("off"))
        is_aux_strip = (not getattr(ax, "axison", True)) and min(float(ax_pos.width), float(ax_pos.height)) < 0.032
        if not is_aux_strip:
            main_axes_records.append(
                {
                    "ax_index": ax_index,
                    "x0": float(ax_pos.x0),
                    "y0": float(ax_pos.y0),
                    "x1": float(ax_pos.x1),
                    "y1": float(ax_pos.y1),
                    "tag": ax_panel_tag,
                }
            )

        # v3.3.0: Serialize structured legend metadata (bbox_px, labels, handle_colors) for cross-modal parity
        ax_legends_meta: list[dict[str, Any]] = []
        if leg is not None and (not hasattr(leg, "get_visible") or leg.get_visible()):
            try:
                lbb_d = leg.get_window_extent(renderer)
                leg_bbox_px = [round(float(lbb_d.x0), 2), round(float(lbb_d.y0), 2), round(float(lbb_d.x1), 2), round(float(lbb_d.y1), 2)]
            except Exception:
                leg_bbox_px = []
            leg_labels_m = [str(lt.get_text() or "").strip() for lt in leg.get_texts()]
            leg_handle_rgbs: list[tuple[float, float, float]] = []
            leg_handle_pairs: list[tuple[str, tuple[float, float, float], str]] = []
            raw_handles = getattr(leg, "legend_handles", None)
            if raw_handles is None:
                raw_handles = getattr(leg, "legendHandles", [])
            for _lh_idx, lh in enumerate(raw_handles or []):
                c_cand = None
                h_kind = type(lh).__name__
                try:
                    if hasattr(lh, "get_marker") and str(lh.get_marker() or "") not in ("", "None", "none", " "):
                        h_kind = f"marker:{lh.get_marker()}"
                    elif hasattr(lh, "get_linestyle") and str(lh.get_linestyle() or "") not in ("", "None", "none", " "):
                        h_kind = f"line:{lh.get_linestyle()}"
                    if hasattr(lh, "get_facecolor"):
                        fc = lh.get_facecolor()
                        if hasattr(fc, "__len__") and len(fc) > 0:
                            fc0 = fc[0] if hasattr(fc[0], "__len__") else fc
                            c_cand = fc0
                            try:
                                if len(fc0) >= 4 and float(fc0[3]) <= 1e-4 and hasattr(lh, "get_edgecolor"):
                                    ec = lh.get_edgecolor()
                                    if hasattr(ec, "__len__") and len(ec) > 0:
                                        c_cand = ec[0] if hasattr(ec[0], "__len__") else ec
                            except (TypeError, ValueError, IndexError):
                                pass
                        elif hasattr(lh, "get_edgecolor"):
                            ec = lh.get_edgecolor()
                            if hasattr(ec, "__len__") and len(ec) > 0:
                                c_cand = ec[0] if hasattr(ec[0], "__len__") else ec
                    elif hasattr(lh, "get_markerfacecolor") and str(lh.get_marker() or "") not in ("", "None", "none", " "):
                        mfc = lh.get_markerfacecolor()
                        c_cand = lh.get_markeredgecolor() if str(mfc or "").lower() in ("none", "") else mfc
                    elif hasattr(lh, "get_color"):
                        c_cand = lh.get_color()
                except Exception:
                    c_cand = None
                if c_cand is not None:
                    try:
                        from matplotlib.colors import to_rgb
                        rgb_t = to_rgb(c_cand)
                        rgb_round = (round(float(rgb_t[0]), 4), round(float(rgb_t[1]), 4), round(float(rgb_t[2]), 4))
                        leg_handle_rgbs.append(rgb_round)
                        lbl_h = leg_labels_m[_lh_idx] if _lh_idx < len(leg_labels_m) else ""
                        leg_handle_pairs.append((lbl_h, rgb_round, h_kind))
                    except (AttributeError, TypeError, ValueError, IndexError):
                        pass
            ax_legends_meta.append(
                {
                    "bbox_px": leg_bbox_px,
                    "labels": leg_labels_m,
                    "handle_colors": [list(c) for c in leg_handle_rgbs],
                }
            )
            # v3.6.2: DUPLICATE_LEGEND_CATEGORY_COLOR — detect distinct categorical legend labels sharing identical HEX
            if len(leg_handle_pairs) >= 2:
                _dup_leg_seen = False
                for _li in range(len(leg_handle_pairs)):
                    lbl_a, rgb_a, kind_a = leg_handle_pairs[_li]
                    if not lbl_a or not _rgba_is_chromatic((*rgb_a, 1.0)):
                        continue
                    for _lj in range(_li + 1, len(leg_handle_pairs)):
                        lbl_b, rgb_b, kind_b = leg_handle_pairs[_lj]
                        if not lbl_b or lbl_a.lower() == lbl_b.lower() or not _rgba_is_chromatic((*rgb_b, 1.0)):
                            continue
                        if kind_a != kind_b:
                            continue
                        rgb_dist = math.sqrt(sum((rgb_a[k] - rgb_b[k]) ** 2 for k in range(3)))
                        if rgb_dist < 0.05:
                            stat_graphics_hits.append(
                                {
                                    "rule_code": "DUPLICATE_LEGEND_CATEGORY_COLOR",
                                    "severity": "HIGH",
                                    "ax_index": ax_index,
                                    "labels": [lbl_a, lbl_b],
                                    "detail": (
                                        f"Axes[{ax_index}] legend assigns identical/indistinguishable color "
                                        f"(RGB dist={rgb_dist:.4f} < 0.05) to distinct categories {lbl_a!r} and {lbl_b!r}."
                                    ),
                                }
                            )
                            _dup_leg_seen = True
                            break
                    if _dup_leg_seen:
                        break
            # v3.3.0: Live LEGEND_COLOR_PARITY_MISMATCH on categorical plots with legends
            if not has_2d_heatmap and not has_colormapped_scatter and leg_handle_rgbs:
                plotted_rgbs = _distinct_chromatic_rgbs(
                    list(ax_scatter_facecolors) + list(ax_bar_facecolors) + list(boxplot_facecolors)
                )
                leg_chrom = _distinct_chromatic_rgbs(leg_handle_rgbs)
                if len(plotted_rgbs) >= 2 and len(leg_chrom) >= 1:
                    unmatched_plotted = [
                        pr for pr in plotted_rgbs
                        if all(math.sqrt(sum((pr[k] - lr[k]) ** 2 for k in range(3))) > 0.14 for lr in leg_chrom)
                    ]
                    if unmatched_plotted:
                        stat_graphics_hits.append(
                            {
                                "rule_code": "LEGEND_COLOR_PARITY_MISMATCH",
                                "severity": "HIGH",
                                "ax_index": ax_index,
                                "detail": (
                                    f"Axes[{ax_index}] plots {len(plotted_rgbs)} distinct chromatic categories, "
                                    f"but {len(unmatched_plotted)} plotted color(s) have no matching legend handle."
                                ),
                            }
                        )

        # v3.6.1: Axis-level untruncated sufficient stats + exact Pearson/Spearman across merged
        # visible scatter layers (deduplicating exact-subset foreground overplot layers before pts[:5000] slicing).
        scatter_combined_stats: dict[str, Any] | None = None
        if scatter_raw_layers:
            layer_sets = [
                {(round(px, 9), round(py, 9)) for px, py in layer}
                for layer in scatter_raw_layers
            ]
            merged_raw: list[tuple[float, float]] = []
            for idx_l, layer in enumerate(scatter_raw_layers):
                s_cur = layer_sets[idx_l]
                is_strict_overplot = any(
                    idx_o != idx_l
                    and len(s_cur) <= len(layer_sets[idx_o])
                    and s_cur.issubset(layer_sets[idx_o])
                    and (len(s_cur) < len(layer_sets[idx_o]) or idx_l > idx_o)
                    for idx_o in range(len(layer_sets))
                )
                if not is_strict_overplot:
                    merged_raw.extend(layer)
            if not merged_raw:
                merged_raw = [pt for layer in scatter_raw_layers for pt in layer]
            if len(merged_raw) >= 4:
                mx_arr = np.asarray([pt[0] for pt in merged_raw], dtype=np.float64)
                my_arr = np.asarray([pt[1] for pt in merged_raw], dtype=np.float64)
                ux_cnt = int(len(np.unique(np.round(mx_arr, 9))))
                uy_cnt = int(len(np.unique(np.round(my_arr, 9))))
                pr_val: float | None = None
                pp_val: float | None = None
                sr_val: float | None = None
                sp_val: float | None = None
                if ux_cnt >= 2 and uy_cnt >= 2:
                    try:
                        from scipy.stats import pearsonr as _sc_pearsonr, spearmanr as _sc_spearmanr

                        pr_res = _sc_pearsonr(mx_arr, my_arr)
                        sr_res = _sc_spearmanr(mx_arr, my_arr)
                        if math.isfinite(float(pr_res[0])):
                            pr_val = round(float(pr_res[0]), 6)
                        if math.isfinite(float(pr_res[1])):
                            pp_val = float(pr_res[1])
                        if math.isfinite(float(sr_res[0])):
                            sr_val = round(float(sr_res[0]), 6)
                        if math.isfinite(float(sr_res[1])):
                            sp_val = float(sr_res[1])
                    except Exception:
                        n_f = float(len(mx_arr))
                        sx = float(np.sum(mx_arr))
                        sy = float(np.sum(my_arr))
                        den_x = n_f * float(np.sum(mx_arr * mx_arr)) - sx * sx
                        den_y = n_f * float(np.sum(my_arr * my_arr)) - sy * sy
                        if den_x > 0.0 and den_y > 0.0:
                            pr_val = round(
                                max(-1.0, min(1.0, (n_f * float(np.sum(mx_arr * my_arr)) - sx * sy) / math.sqrt(den_x * den_y))),
                                6,
                            )
                scatter_combined_stats = {
                    "n": int(len(mx_arr)),
                    "unique_x": ux_cnt,
                    "unique_y": uy_cnt,
                    "sum_x": float(np.sum(mx_arr)),
                    "sum_y": float(np.sum(my_arr)),
                    "sum_x2": float(np.sum(mx_arr * mx_arr)),
                    "sum_y2": float(np.sum(my_arr * my_arr)),
                    "sum_xy": float(np.sum(mx_arr * my_arr)),
                    "pearson_r": pr_val,
                    "pearson_p": pp_val,
                    "spearman_rho": sr_val,
                    "spearman_p": sp_val,
                }

        axes_geometries.append(
            {
                "ax_index": ax_index,
                "bbox": [round(float(ax_pos.x0), 4), round(float(ax_pos.y0), 4), round(float(ax_pos.width), 4), round(float(ax_pos.height), 4)],
                "cx": round(0.5 * (float(ax_pos.x0) + float(ax_pos.x1)), 4),
                "cy": round(0.5 * (float(ax_pos.y0) + float(ax_pos.y1)), 4),
                "ax_strings": ax_strings,
                "tick_labels": {"x": x_ticks, "y": y_ticks},
                "xlim": xlim,
                "ylim": ylim,
                "xscale": xscale,
                "yscale": yscale,
                "scatter_series": scatter_series,
                "scatter_combined_stats": scatter_combined_stats,
                "line_series": line_series,
                "bar_series": bar_series,
                "legends": ax_legends_meta,
                "data_bounds": data_bounds,
                "clipped_points_count": ax_clipped_count,
                "claim_handles": ax_claims,
            }
        )

    for fl in getattr(fig, "legends", []):
        _add_artist("legend_title", fl.get_title())
        for lt in fl.get_texts():
            _add_artist("legend_text", lt)

    # P11-9a: MISSING_COLORBAR_OR_LEGEND + v4.2.0 INVISIBLE_SAME_COLOR_HATCH across all axes
    visible_colorbar_axes = [
        a for a in fig.get_axes()
        if a.get_visible() and (getattr(a, "_colorbar", None) is not None or a.get_label() == "<colorbar>")
    ]
    colorbar_count = len(visible_colorbar_axes)
    has_any_colorbar = colorbar_count > 0
    invisible_hatch_emitted = False
    for ax_hi, ax_h in enumerate(fig.get_axes()):
        if not ax_h.get_visible():
            continue
        for patch_h in list(getattr(ax_h, "patches", []) or []):
            if not patch_h.get_visible() or not patch_h.get_hatch():
                continue
            try:
                fc_h = patch_h.get_facecolor()
                ec_h = patch_h.get_edgecolor()
                if len(fc_h) >= 4 and len(ec_h) >= 4 and float(fc_h[3]) > 0.05 and float(ec_h[3]) > 0.05:
                    rgb_d = max(abs(float(fc_h[k]) - float(ec_h[k])) for k in range(3))
                    if rgb_d < 0.02:
                        invisible_hatch_emitted = True
                        stat_graphics_hits.append(
                            {
                                "rule_code": "INVISIBLE_SAME_COLOR_HATCH",
                                "severity": "HIGH",
                                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                                "ax_index": ax_hi,
                                "detail": (
                                    f"Axes[{ax_hi}] hatched patch sets identical facecolor and edgecolor "
                                    f"({tuple(round(float(x), 3) for x in fc_h[:3])}), making hatch invisible."
                                ),
                            }
                        )
                        break
            except (AttributeError, TypeError, ValueError):
                continue
        if invisible_hatch_emitted:
            break
    advisory_warnings_mpl: list[dict[str, Any]] = []
    if colorbar_count == 0 and any(cm["has_2d_heatmap"] for cm in axes_color_meta):
        advisory_warnings_mpl.append(
            {
                "rule_code": "HEATMAP_MISSING_COLORBAR_WITH_CLIPPING",
                "severity": "WARNING",
                "evidence_tier": "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT",
                "detail": "Figure contains 2D heatmap panel(s) with colorbar_count=0; verify color scale clipping/legend.",
            }
        )
    has_fig_legend = any(not hasattr(fl, "get_visible") or fl.get_visible() for fl in getattr(fig, "legends", []))
    all_canvas_blob = "\n".join(e["text"] for e in entries)
    has_cbar_key_text = bool(_COLORBAR_TEXT_KEY_RE.search(all_canvas_blob))
    has_group_key_text = bool(_COLOR_GROUP_KEY_RE.search(all_canvas_blob))
    for cm in axes_color_meta:
        ax_i = cm["ax_index"]
        ax_has_leg = bool(cm["has_ax_legend"]) or has_fig_legend
        if (cm["has_2d_heatmap"] or cm["has_colormapped_scatter"]) and not has_any_colorbar and not ax_has_leg and not has_cbar_key_text:
            stat_graphics_hits.append(
                {
                    "rule_code": "MISSING_COLORBAR_OR_LEGEND",
                    "severity": "HIGH",
                    "ax_index": ax_i,
                    "detail": (
                        f"Axes[{ax_i}] renders a 2D heatmap or colormapped scatter without a colorbar or scale key"
                    ),
                }
            )
            continue
        if not ax_has_leg and not has_group_key_text:
            multi_box = cm["n_boxplot_boxes"] >= 2 and len(_distinct_chromatic_rgbs(cm["boxplot_facecolors"])) >= 2
            multi_bar = cm["n_bar_containers"] >= 2 and len(_distinct_chromatic_rgbs(cm["bar_facecolors"])) >= 2
            multi_sc_rgbs = len(_distinct_chromatic_rgbs(cm["scatter_facecolors"]))
            multi_sc = (cm["n_scatter_series"] >= 2 and multi_sc_rgbs >= 2) or (
                cm["n_scatter_series"] == 1
                and multi_sc_rgbs >= 2
                and (cm["non_numeric_tick_count"] == 0 or cm["scatter_total_pts"] > cm["non_numeric_tick_count"])
            )
            if multi_box or multi_bar or multi_sc:
                stat_graphics_hits.append(
                    {
                        "rule_code": "MISSING_COLORBAR_OR_LEGEND",
                        "severity": "HIGH",
                        "ax_index": ax_i,
                        "detail": (
                            f"Axes[{ax_i}] encodes >= 2 distinct chromatic series/groups without a legend or color key"
                        ),
                    }
                )

    # v3.6.2: INTRA_FIGURE_COLOR_POLARITY_REVERSAL — catch sibling panels on the same canvas
    # encoding red as NEGATIVE (-) in one panel and POSITIVE (+) in another panel (e.g. Combo S020)
    try:
        _red_pos_rx = re.compile(r"(?i)(?:\benrich\w*\b|\bup(?:reg\w*)?\b|\bpositive\b|\bgain\b|\bhigher\b|\bactivat\w*\b|\(\s*\+\s*\)|\+\s*$)")
        _red_neg_rx = re.compile(r"(?i)(?:\bdeplet\w*\b|\bdown(?:reg\w*)?\b|\bnegative\b|\bloss\b|\blower\b|\bsuppres\w*\b|\bdeficit\b|\(\s*[-−]\s*\)|[-−]\s*$)")
        _panel_red_pol: list[tuple[int, str, str]] = []
        for ag_p in axes_geometries:
            ax_pi = int(ag_p.get("ax_index", 0))
            for lm in ag_p.get("legends") or []:
                lbls_p = lm.get("labels") or []
                cols_p = lm.get("handle_colors") or []
                for lb_p, col_p in zip(lbls_p, cols_p):
                    if not isinstance(col_p, list) or len(col_p) < 3:
                        continue
                    rr_c, gg_c, bb_c = float(col_p[0]), float(col_p[1]), float(col_p[2])
                    is_red_fam = (rr_c >= 0.65 and gg_c <= 0.45 and bb_c <= 0.45 and (rr_c - max(gg_c, bb_c)) >= 0.25)
                    if not is_red_fam:
                        continue
                    is_pos = bool(_red_pos_rx.search(str(lb_p)))
                    is_neg = bool(_red_neg_rx.search(str(lb_p)))
                    if is_pos and not is_neg:
                        _panel_red_pol.append((ax_pi, "POS", str(lb_p)))
                    elif is_neg and not is_pos:
                        _panel_red_pol.append((ax_pi, "NEG", str(lb_p)))
        pos_panels = [p for p in _panel_red_pol if p[1] == "POS"]
        neg_panels = [p for p in _panel_red_pol if p[1] == "NEG"]
        if pos_panels and neg_panels and any(pp[0] != np_[0] for pp in pos_panels for np_ in neg_panels):
            pp0, np0 = pos_panels[0], neg_panels[0]
            semantic_polarity_hits.append(
                {
                    "rule_code": "INTRA_FIGURE_COLOR_POLARITY_REVERSAL",
                    "severity": "CRITICAL",
                    "positive_panel": pp0[0],
                    "negative_panel": np0[0],
                    "detail": (
                        f"Same figure reverses red semantic polarity across panels: Axes[{np0[0]}] maps red to "
                        f"negative ({np0[2]!r}) while Axes[{pp0[0]}] maps red to positive ({pp0[2]!r})."
                    ),
                }
            )
    except (AttributeError, TypeError, ValueError, IndexError):
        pass

    # P10-3c: ZERO_ROUNDED_PVALUE_TEXT across all rendered Text artists
    for e in entries:
        m_zp = _ZERO_ROUNDED_PVAL_RE.search(e["text"])
        if m_zp:
            stat_graphics_hits.append(
                {
                    "rule_code": "ZERO_ROUNDED_PVALUE_TEXT",
                    "severity": "CRITICAL",
                    "role": e["role"],
                    "match": m_zp.group(0),
                    "text": e["text"],
                    "detail": (
                        f"Literal zero-rounded p-value {m_zp.group(0)!r} in {e['role']} ({e['text']!r}); "
                        f"report exact scientific notation or '< 0.001'"
                    ),
                }
            )

    # P10-5: PANEL_ORDER_OR_MISSING_TAG across multi-panel figures
    if len(main_axes_records) >= 2:
        fig_w_px = max(1.0, float(fig.bbox.width))
        fig_h_px = max(1.0, float(fig.bbox.height))
        for ft in getattr(fig, "texts", []):
            if hasattr(ft, "get_visible") and not ft.get_visible():
                continue
            ts = str(ft.get_text() or "").strip()
            m_ex = _PANEL_TAG_EXACT_RE.match(ts)
            if not m_ex:
                continue
            ftbb = ft.get_window_extent(renderer)
            fx = 0.5 * (float(ftbb.x0) + float(ftbb.x1)) / fig_w_px
            fy = 0.5 * (float(ftbb.y0) + float(ftbb.y1)) / fig_h_px
            best_rec = None
            best_dist = 1e9
            for rec in main_axes_records:
                if rec["tag"] is not None:
                    continue
                dist = math.hypot(fx - rec["x0"], fy - rec["y1"])
                if dist < best_dist:
                    best_dist = dist
                    best_rec = rec
            if best_rec is not None and best_dist <= 0.22:
                best_rec["tag"] = m_ex.group(1)

        tagged_recs = [r for r in main_axes_records if r["tag"] is not None]
        if tagged_recs:
            untagged_recs = [r for r in main_axes_records if r["tag"] is None]
            if untagged_recs:
                panel_order_hits.append(
                    {
                        "rule_code": "PANEL_ORDER_OR_MISSING_TAG",
                        "severity": "HIGH",
                        "missing_ax_indices": [r["ax_index"] for r in untagged_recs],
                        "found_tags": [r["tag"] for r in tagged_recs],
                        "detail": (
                            f"Multi-panel figure tags {len(tagged_recs)}/{len(main_axes_records)} main panels "
                            f"(missing panel letters on axes {[r['ax_index'] for r in untagged_recs]})"
                        ),
                    }
                )
            if len(tagged_recs) >= 2:
                # Sort in reading order: top-to-bottom rows (y1 tol 0.06), left-to-right (x0)
                by_top = sorted(tagged_recs, key=lambda r: -r["y1"])
                rows: list[list[dict[str, Any]]] = []
                for rec in by_top:
                    if not rows or abs(rec["y1"] - rows[-1][0]["y1"]) > 0.06:
                        rows.append([rec])
                    else:
                        rows[-1].append(rec)
                reading_order: list[dict[str, Any]] = []
                for row in rows:
                    reading_order.extend(sorted(row, key=lambda r: r["x0"]))
                ordered_tags = [str(r["tag"]) for r in reading_order]
                has_dup = len(set(ordered_tags)) < len(ordered_tags)
                is_non_monotonic = any(
                    ord(ordered_tags[i]) <= ord(ordered_tags[i - 1]) for i in range(1, len(ordered_tags))
                )
                if has_dup or is_non_monotonic:
                    panel_order_hits.append(
                        {
                            "rule_code": "PANEL_ORDER_OR_MISSING_TAG",
                            "severity": "HIGH",
                            "reading_order_tags": ordered_tags,
                            "detail": (
                                f"Multi-panel tags out of reading order or duplicated: {ordered_tags} "
                                f"(expected strictly increasing A, B, C... top-to-bottom, left-to-right)"
                            ),
                        }
                    )

    # v3.2.0: Build panel_layout, axes_centers, cutpoint_records & intra-figure cutpoint switch check
    panel_layout: list[dict[str, Any]] = []
    axes_centers: dict[str, list[float]] = {}
    for rec in main_axes_records:
        cx = round(0.5 * (float(rec["x0"]) + float(rec["x1"])), 4)
        cy = round(0.5 * (float(rec["y0"]) + float(rec["y1"])), 4)
        w_r = round(float(rec["x1"]) - float(rec["x0"]), 4)
        h_r = round(float(rec["y1"]) - float(rec["y0"]), 4)
        tag_k = str(rec["tag"]) if rec.get("tag") is not None else f"ax_{rec['ax_index']}"
        ax_ref = fig.axes[rec["ax_index"]] if rec["ax_index"] < len(fig.axes) else None
        title_s = str(ax_ref.get_title() or "").strip() if ax_ref is not None else ""
        panel_layout.append(
            {
                "ax_index": rec["ax_index"],
                "tag": rec.get("tag"),
                "x0": round(float(rec["x0"]), 4),
                "y0": round(float(rec["y0"]), 4),
                "x1": round(float(rec["x1"]), 4),
                "y1": round(float(rec["y1"]), 4),
                "cx": cx,
                "cy": cy,
                "width": w_r,
                "height": h_r,
                "area_fraction": round(w_r * h_r, 4),
                "h_region": "left" if cx < 0.38 else ("right" if cx > 0.62 else "center"),
                "v_region": "bottom" if cy < 0.38 else ("top" if cy > 0.62 else "middle"),
                "title": title_s,
            }
        )
        axes_centers[tag_k] = [cx, cy]

    cutpoint_records: list[dict[str, Any]] = []
    tag_by_ax_idx = {r["ax_index"]: r.get("tag") for r in main_axes_records}
    for ax_g in axes_geometries:
        ax_i_g = ax_g.get("ax_index")
        ptag = tag_by_ax_idx.get(ax_i_g) or f"ax_{ax_i_g}"
        for ch in ax_g.get("claim_handles") or []:
            if any(ch.get(k) for k in ("cutpoint_id", "cutpoint_method", "cutpoint_value", "subject_group_map_sha256")):
                cutpoint_records.append(
                    {
                        "ax_index": ax_i_g,
                        "panel_tag": ptag,
                        "cohort": str(ch.get("cohort") or ""),
                        "metric": str(ch.get("metric") or ""),
                        "cutpoint_id": str(ch.get("cutpoint_id") or ""),
                        "cutpoint_method": str(ch.get("cutpoint_method") or ""),
                        "cutpoint_value": ch.get("cutpoint_value"),
                        "subject_group_map_sha256": str(ch.get("subject_group_map_sha256") or ""),
                        "disclosed": bool(ch.get("cutpoint_disclosed")),
                    }
                )
    if len(cutpoint_records) >= 2:
        from .evidence_shield import audit_cutpoint_consistency

        for cp_hit in audit_cutpoint_consistency(cutpoint_records, source_name="figure"):
            stat_graphics_hits.append(cp_hit)

    eff_pts = [e["eff_pt"] for e in entries if e["eff_pt"] > 0]
    min_eff_pt = round(min(eff_pts), 3) if eff_pts else None
    median_eff_pt = round(statistics.median(eff_pts), 3) if eff_pts else None
    n_bold = sum(1 for e in entries if e.get("is_bold"))
    bold_ratio_observed = round(n_bold / len(entries), 4) if entries else 0.0

    canvas_strings = [e["text"] for e in entries]
    cjk_leaks = [
        {"role": e["role"], "text": e["text"], "char": m.group(0)}
        for e in entries
        for m in [_CJK_CANVAS_RE.search(e["text"])]
        if m is not None
    ]
    internal_jargon_hits = [
        {"role": e["role"], "token": tok_name, "text": e["text"]}
        for e in entries
        for tok_name, pat in _INTERNAL_AUDIT_PATTERNS
        if pat.search(e["text"])
    ]
    species_ortholog_hits = check_species_symbol_coherence(
        [(e["role"], e["text"]) for e in entries],
        combined_context=True,
    )
    collision_report = check_figure_collisions(fig, min_pad_px=min_pad_px)
    leader_line_crossing_hits = detect_leader_line_crossings(leader_line_segments, endpoint_tol_px=3.0)
    nomenclature_report = (
        check_publication_nomenclature(
            canvas_strings,
            glossary=glossary,
            profile=nomenclature_profile,
        )
        if nomenclature_profile
        else None
    )

    # v3.0 + v3.2: Colorbar saturation/truncation, axis/direction mismatch & extreme aspect-ratio guard
    colorbar_truncation_hits: list[dict[str, Any]] = []
    aspect_ratio_hits: list[dict[str, Any]] = []
    colorbar_metadata: list[dict[str, Any]] = []
    try:
        fig_bb_v3 = fig.bbox
        fw_v3 = max(float(fig_bb_v3.width), 1.0)
        fh_v3 = max(float(fig_bb_v3.height), 1.0)
        for ax_i, ax in enumerate(fig.axes):
            if not ax.get_visible():
                continue
            # 1. Colorbar truncation & axis-direction check on ScalarMappable children
            mappables = list(getattr(ax, "images", [])) + list(getattr(ax, "collections", []))
            ax_norm_axes = {
                str(ch.get("normalization_axis") or "").strip().lower()
                for ch in (getattr(ax, "_danqing_claim_handles", None) or [])
                if str(ch.get("normalization_axis") or "").strip()
            }
            # 1b. v3.6.2: Also capture standalone fig.colorbar(ScalarMappable(...), cax=...) axes
            cb_self = getattr(ax, "_colorbar", None)
            if cb_self is not None and not mappables:
                mp_cb = getattr(cb_self, "mappable", None)
                if mp_cb is not None:
                    mappables = [mp_cb]
            for mp in mappables:
                norm = getattr(mp, "norm", None)
                arr_fn = getattr(mp, "get_array", None)
                if norm is None or not callable(arr_fn):
                    continue
                vmin = getattr(norm, "vmin", None)
                vmax = getattr(norm, "vmax", None)
                if vmin is None or vmax is None:
                    continue
                try:
                    cb = getattr(mp, "colorbar", None)
                    if cb is not None and getattr(cb, "ax", None) is not None:
                        cb_ax = cb.ax
                        orient = str(getattr(cb, "orientation", "vertical") or "vertical").lower()
                        is_inv = bool(cb_ax.yaxis_inverted() if orient == "vertical" else cb_ax.xaxis_inverted())
                        cb_lbl = " ".join(
                            s
                            for s in (
                                str(cb_ax.get_ylabel() or "").strip(),
                                str(cb_ax.get_xlabel() or "").strip(),
                                str(cb_ax.get_title() or "").strip(),
                            )
                            if s
                        )
                        colorbar_metadata.append(
                            {
                                "parent_ax_index": ax_i,
                                "orientation": orient,
                                "vmin": round(float(vmin), 4),
                                "vmax": round(float(vmax), 4),
                                "is_inverted": is_inv,
                                "label": cb_lbl,
                                "normalization_axis": sorted(ax_norm_axes)[0] if ax_norm_axes else "",
                            }
                        )
                        if is_inv and not re.search(r"(?i)(?:invert|revers)", cb_lbl) and not getattr(cb_ax, "_danqing_inverted_cbar_ok", False):
                            stat_graphics_hits.append(
                                {
                                    "rule_code": "COLORBAR_AXIS_DIRECTION_MISMATCH",
                                    "severity": "HIGH",
                                    "ax_index": ax_i,
                                    "detail": f"Axes[{ax_i}] colorbar ({orient}) has inverted axis without explicit disclosure.",
                                }
                            )
                        if cb_lbl:
                            from .visual_forensics_v321 import detect_mixed_metric_axis_label

                            cb_mixed = detect_mixed_metric_axis_label(cb_lbl)
                            if cb_mixed is not None:
                                stat_graphics_hits.append(
                                    {
                                        "rule_code": "MIXED_METRIC_ON_SAME_AXIS",
                                        "severity": "CRITICAL",
                                        "ax_index": ax_i,
                                        "metrics": list(cb_mixed),
                                        "detail": (
                                            f"Axes[{ax_i}] colorbar label {cb_lbl!r} mixes distinct "
                                            f"statistical metrics {list(cb_mixed)} on one scale."
                                        ),
                                    }
                                )
                        if ax_norm_axes and cb_lbl:
                            norm_dir = sorted(ax_norm_axes)[0]
                            if norm_dir in {"col", "column", "axis0", "0"} and re.search(r"(?i)\brow[\s_-]*z[- ]?score\b", cb_lbl):
                                stat_graphics_hits.append(
                                    {
                                        "rule_code": "COLORBAR_AXIS_DIRECTION_MISMATCH",
                                        "severity": "HIGH",
                                        "ax_index": ax_i,
                                        "detail": (
                                            f"Axes[{ax_i}] data is column-standardized ('{norm_dir}') "
                                            f"but colorbar label says '{cb_lbl}'."
                                        ),
                                    }
                                )
                            elif norm_dir in {"row", "axis1", "1"} and re.search(r"(?i)\bcol(?:umn)?[\s_-]*z[- ]?score\b", cb_lbl):
                                stat_graphics_hits.append(
                                    {
                                        "rule_code": "COLORBAR_AXIS_DIRECTION_MISMATCH",
                                        "severity": "HIGH",
                                        "ax_index": ax_i,
                                        "detail": (
                                            f"Axes[{ax_i}] data is row-standardized ('{norm_dir}') "
                                            f"but colorbar label says '{cb_lbl}'."
                                        ),
                                    }
                                )
                    raw_arr = arr_fn()
                    if raw_arr is None:
                        continue
                    arr_np = np.asarray(raw_arr, dtype=float)
                    finite_vals = arr_np[np.isfinite(arr_np)]
                    if finite_vals.size == 0:
                        continue
                    lo_val = float(finite_vals.min())
                    hi_val = float(finite_vals.max())
                    ext_mode = str(getattr(cb, "extend", "neither") or "neither").lower() if cb is not None else "neither"
                    over_hi = hi_val > float(vmax) + 1e-6 and ext_mode not in ("max", "both")
                    under_lo = lo_val < float(vmin) - 1e-6 and ext_mode not in ("min", "both")
                    if over_hi or under_lo:
                        colorbar_truncation_hits.append(
                            {
                                "rule_code": "COLORBAR_CLIPPING_WITHOUT_EXTEND",
                                "severity": "HIGH",
                                "axes_index": ax_i,
                                "vmin": round(float(vmin), 4),
                                "vmax": round(float(vmax), 4),
                                "data_min": round(lo_val, 4),
                                "data_max": round(hi_val, 4),
                                "extend": ext_mode,
                                "detail": (
                                    f"Axes {ax_i} color scale [{float(vmin):.3g}, {float(vmax):.3g}] silently clips "
                                    f"data range [{lo_val:.3g}, {hi_val:.3g}] without colorbar extend='max'/'min'/'both'"
                                ),
                            }
                        )
                except (AttributeError, TypeError, ValueError):
                    pass
            # 2. Extreme panel aspect-ratio check on primary data axes (exclude thin colorbars/strips & polar)
            if getattr(ax, "name", "") == "polar":
                continue
            pos = ax.get_position()
            if float(pos.width) < 0.08 or float(pos.height) < 0.08:
                continue
            # Exclude colorbar axes
            if getattr(ax, "_colorbar", None) is not None or str(ax.get_label() or "").startswith("<colorbar"):
                continue
            has_data = bool(
                getattr(ax, "lines", [])
                or getattr(ax, "collections", [])
                or getattr(ax, "patches", [])
                or getattr(ax, "images", [])
            )
            if not has_data:
                continue
            ax_bb = ax.get_window_extent(renderer=renderer)
            if float(ax_bb.width) > 10.0 and float(ax_bb.height) > 10.0:
                asp = float(ax_bb.width) / float(ax_bb.height)
                if asp < 0.25 or asp > 4.8:
                    aspect_ratio_hits.append(
                        {
                            "rule_code": "EXTREME_PANEL_ASPECT_RATIO",
                            "severity": "HIGH",
                            "axes_index": ax_i,
                            "aspect_ratio": round(asp, 3),
                            "detail": (
                                f"Axes {ax_i} has extreme aspect ratio W:H = {asp:.2f} "
                                f"(outside readable publication range [0.25, 4.80])"
                            ),
                        }
                    )
    except (AttributeError, TypeError, ValueError, RuntimeError):
        pass

    manifest: dict[str, Any] = {
        "schema_version": "danqing.canvas_manifest.v2.0",
        "provenance_format": "unified_v2.1",
        "interlock_level": "p10_zero_tolerance",
        "slide_num": slide_num,
        "fig_width_in": round(fig_w_in, 4),
        "fig_height_in": round(fig_h_in, 4),
        "target_width_in": round(float(target_width_in), 4),
        "scale_factor": round(scale, 4),
        "min_eff_pt_observed": min_eff_pt,
        "median_eff_pt_observed": median_eff_pt,
        "bold_ratio_observed": bold_ratio_observed,
        "tight_aspect_drift_pct": tight_aspect_drift_pct,
        "text_artist_count": len(entries),
        "canvas_strings": canvas_strings,
        "text_entries": entries,
        "cjk_leaks": cjk_leaks,
        "internal_jargon_hits": internal_jargon_hits,
        "species_ortholog_hits": species_ortholog_hits,
        "collision_report": collision_report,
        "leader_line_segments": leader_line_segments,
        "leader_line_crossing_hits": leader_line_crossing_hits,
        "axes_geometries": axes_geometries,
        "panel_layout": panel_layout,
        "axes_centers": axes_centers,
        "cutpoint_records": cutpoint_records,
        "colorbar_metadata": colorbar_metadata,
        "colorbar_count": colorbar_count,
        "advisory_warnings": advisory_warnings_mpl,
        "clipping_hits": clipping_hits,
        "claim_handles": all_claim_handles,
        "label_omission_hits": label_omission_hits,
        "raster_bypass_hits": raster_bypass_hits,
        "stat_graphics_hits": stat_graphics_hits,
        "quiver_hits": quiver_hits,
        "panel_order_hits": panel_order_hits,
        "semantic_polarity_hits": semantic_polarity_hits,
        "colorbar_truncation_hits": colorbar_truncation_hits,
        "aspect_ratio_hits": aspect_ratio_hits,
    }
    if nomenclature_report is not None:
        manifest["nomenclature_report"] = nomenclature_report
    manifest["manifest_sha256"] = _canonical_manifest_sha256(manifest)
    # v3.3.0: Live VACUOUS_BIND_CLAIM_ON_UNPLOTTED_ENTITY enforcement on manifest
    from .evidence_shield import audit_vacuous_bind_claims

    vac_hits = audit_vacuous_bind_claims(manifest, source_name="live_figure")
    if vac_hits:
        manifest["semantic_polarity_hits"] = list(manifest.get("semantic_polarity_hits") or []) + vac_hits
    from .render_probes_v350 import extract_render_truth_probes

    probes = extract_render_truth_probes(fig, manifest)
    manifest["render_truth_probes"] = probes
    manifest["render_probe_hits"] = list(probes.get("hits") or [])
    from .anti_toy_gates import audit_anti_toy_slop

    anti_toy_rep = audit_anti_toy_slop(fig)
    manifest["anti_toy_slop"] = anti_toy_rep
    manifest["anti_toy_hits"] = list(anti_toy_rep.get("findings") or [])
    from .panel_alignment_v4 import extract_matplotlib_panel_boxes

    try:
        manifest["panel_alignment_boxes"] = extract_matplotlib_panel_boxes(fig, target_width_in=target_width_in)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        manifest["panel_alignment_boxes"] = None
    manifest["manifest_sha256"] = _canonical_manifest_sha256(manifest)
    return manifest


def savefig_verified(
    fig: Any,
    out_path: str | Path,
    *,
    target_width_in: float = 9.2,
    min_eff_pt: float | None = None,
    min_median_eff_pt: float | None = None,
    max_bold_ratio: float = 0.75,
    min_pad_px: float = 2.0,
    auto_repair: bool = False,
    strict: bool = True,
    write_manifest: bool = True,
    slide_num: int | None = None,
    nomenclature_profile: str | None = None,
    glossary: dict[str, str] | str | Path | None = None,
    allow_axis_clipping: bool = False,
    allow_p10_warnings: bool = False,
    typography_mode: str = "standard",
    bound_fact_ids: Sequence[str] | None = None,
    fact_graph: Any = None,
    write_scene_graph: bool = True,
    **savefig_kwargs: Any,
) -> dict[str, Any]:
    """Audit live Matplotlib canvas before saving; optionally auto-repair layout & emit `<out>.canvas.json`.

    ``typography_mode`` supports ``"standard"`` (default: 7.0 pt min / 7.6 pt median) and
    ``"print_dense_cell"`` (5.5 pt min / 6.0 pt median for dense full-page 174 mm Cell plates,
    mirroring ``svg_canvas_forensics.inspect_svg_canvas``).
    """
    mode_key = str(typography_mode or "standard").strip().lower()
    if mode_key == "print_dense_cell":
        eff_min_pt = 5.5 if min_eff_pt is None else float(min_eff_pt)
        eff_med_pt = 6.0 if min_median_eff_pt is None else float(min_median_eff_pt)
    else:
        eff_min_pt = 7.0 if min_eff_pt is None else float(min_eff_pt)
        eff_med_pt = 7.6 if min_median_eff_pt is None else float(min_median_eff_pt)
    min_eff_pt = eff_min_pt
    min_median_eff_pt = eff_med_pt
    out_p = Path(out_path)
    repair_report: dict[str, Any] | None = None
    orig_dpi = float(fig.dpi)
    eval_dpi = savefig_kwargs.get("dpi")
    switched_dpi = False
    scene_graph_obj: dict[str, Any] | None = None
    try:
        if isinstance(eval_dpi, (int, float)) and float(eval_dpi) > 0 and abs(float(eval_dpi) - orig_dpi) > 1e-6:
            fig.set_dpi(float(eval_dpi))
            switched_dpi = True
        if auto_repair:
            repair_report = repair_figure_layout(
                fig,
                target_width_in=target_width_in,
                min_eff_pt=min_eff_pt,
                min_median_eff_pt=min_median_eff_pt,
                min_pad_px=min_pad_px,
            )
        manifest = extract_figure_canvas_manifest(
            fig,
            target_width_in=target_width_in,
            slide_num=slide_num,
            min_pad_px=min_pad_px,
            nomenclature_profile=nomenclature_profile,
            glossary=glossary,
        )
        # v5.1.0 [P0-1]: Extract live scene_graph.v1 BEFORE reverting fig DPI!
        from .scene_graph_v5 import extract_scene_graph_v1

        scene_graph_obj = extract_scene_graph_v1(
            fig,
            dpi=(float(eval_dpi) if isinstance(eval_dpi, (int, float)) and float(eval_dpi) > 0 else float(fig.dpi)),
            target_width_in=target_width_in,
            bound_fact_ids=bound_fact_ids,
            output_file=out_p.name,
        )
    finally:
        if switched_dpi:
            fig.set_dpi(orig_dpi)

    if repair_report is not None:
        manifest["auto_repair_report"] = repair_report

    blocking_errors: list[str] = []
    if mode_key == "print_dense_cell" and float(target_width_in) > 7.25 + 1e-6:
        blocking_errors.append(
            f"PRINT_DENSE_MODE_ON_WIDE_SLIDE_FORBIDDEN: typography_mode='print_dense_cell' is strictly "
            f"restricted to journal print figures (target_width_in <= 7.25 in), got {float(target_width_in):.2f} in."
        )
    if manifest["cjk_leaks"]:
        blocking_errors.append(f"CJK characters on canvas: {manifest['cjk_leaks'][0]['char']!r}")
    if manifest["internal_jargon_hits"]:
        blocking_errors.append(f"Internal audit token leaked: {manifest['internal_jargon_hits'][0]['token']!r}")
    if manifest["species_ortholog_hits"]:
        blocking_errors.append(manifest["species_ortholog_hits"][0]["detail"])
    non_overflow_collisions = [
        c for c in (manifest["collision_report"].get("collisions") or [])
        if (c.get("rule_code") or c.get("rule")) != "TEXT_OR_LEGEND_OUTSIDE_CANVAS"
    ]
    if non_overflow_collisions:
        first_c = non_overflow_collisions[0]
        c_rule = first_c.get("rule_code") or first_c.get("rule")
        blocking_errors.append(f"Artist collision ({c_rule}): {first_c.get('detail')}")
    all_clips = manifest.get("clipping_hits") or []
    patch_clips = [h for h in all_clips if h.get("rule_code") == "PATCH_BORDER_CLIPPED"]
    canvas_overflow_hits = [h for h in all_clips if h.get("rule_code") == "TEXT_OR_LEGEND_OUTSIDE_CANVAS"]
    data_clips = [
        h for h in all_clips
        if h.get("rule_code") not in ("PATCH_BORDER_CLIPPED", "TEXT_OR_LEGEND_OUTSIDE_CANVAS")
    ]
    if patch_clips:
        blocking_errors.append(
            f"PATCH_BORDER_CLIPPED: {patch_clips[0].get('detail', 'Patch border clipped outside axes/figure bounds')}"
        )
    if canvas_overflow_hits:
        first_ov = canvas_overflow_hits[0]
        if savefig_kwargs.get("bbox_inches") != "tight":
            blocking_errors.append(
                f"CRITICAL: TEXT_OR_LEGEND_OUTSIDE_CANVAS: {first_ov.get('detail', 'Artist extends outside figure canvas bounds')}"
            )
        else:
            aspect_drift = float(manifest.get("tight_aspect_drift_pct", 0.0)) / 100.0
            if aspect_drift > 0.03:
                blocking_errors.append(
                    f"CRITICAL: TEXT_OR_LEGEND_OUTSIDE_CANVAS: {first_ov.get('detail', 'Artist extends outside figure canvas bounds')} "
                    f"(bbox_inches='tight' aspect drift {aspect_drift * 100:.1f}% > 3.0%)"
                )
    if not allow_axis_clipping and data_clips:
        first_clip = data_clips[0]
        blocking_errors.append(
            f"SILENT_OUTLIER_CLIPPING: {first_clip.get('detail', 'Plotted data points clipped outside axis limits')}"
        )
    for hit_key in (
        "label_omission_hits",
        "raster_bypass_hits",
        "stat_graphics_hits",
        "quiver_hits",
        "panel_order_hits",
        "semantic_polarity_hits",
        "colorbar_truncation_hits",
        "aspect_ratio_hits",
        "render_probe_hits",
        "anti_toy_hits",
        "leader_line_crossing_hits",
    ):
        for p10_hit in manifest.get(hit_key) or []:
            h_sev = str(p10_hit.get("severity") or "").upper()
            h_tier = str(p10_hit.get("evidence_tier") or ("TIER1_HARD_BLOCK_PROVEN" if h_sev == "HIGH" else "")).upper()
            is_hard_block = (h_sev == "CRITICAL") or (
                h_sev == "HIGH" and h_tier == "TIER1_HARD_BLOCK_PROVEN"
            )
            if allow_p10_warnings and not is_hard_block:
                continue
            blocking_errors.append(
                f"{p10_hit.get('rule_code', hit_key.upper())}: {p10_hit.get('detail', '')}"
            )
    min_obs = manifest["min_eff_pt_observed"]
    if min_obs is not None and min_obs < float(min_eff_pt) - 1e-6:
        blocking_errors.append(
            f"Projected font below floor: min_eff_pt={min_obs:.2f} < {float(min_eff_pt):.2f} pt"
        )
    median_obs = manifest.get("median_eff_pt_observed")
    if median_obs is not None and median_obs < float(min_median_eff_pt) - 1e-6:
        blocking_errors.append(
            f"PROJECTED_MEDIAN_FONT_BELOW_FLOOR: median_eff_pt={median_obs:.2f} < {float(min_median_eff_pt):.2f} pt"
        )
    bold_obs = manifest.get("bold_ratio_observed")
    if (
        bold_obs is not None
        and int(manifest.get("text_artist_count", 0)) >= 5
        and bold_obs > float(max_bold_ratio) + 1e-6
    ):
        blocking_errors.append(
            f"BOLD_RATIO_OVERLOAD: bold_ratio={bold_obs:.2%} > {float(max_bold_ratio):.0%}"
        )
    if nomenclature_report := manifest.get("nomenclature_report"):
        if nomenclature_report.get("enforced"):
            high_nom = [f for f in nomenclature_report.get("findings", []) if f.get("severity") in ("CRITICAL", "HIGH")]
            if high_nom:
                blocking_errors.append(f"Nomenclature defect ({high_nom[0]['rule_code']}): {high_nom[0]['detail']}")

    # v5.1.0 live Artist Tree -> scene_graph.v1 evaluation (already extracted before DPI revert)
    from .rules import evaluate_scene_graph
    from .scene_graph_v5 import summarize_scene_graph

    assert scene_graph_obj is not None
    sg_audit = evaluate_scene_graph(scene_graph_obj, file_name=out_p.name)
    manifest["scene_graph_v1"] = summarize_scene_graph(scene_graph_obj)
    manifest["scene_graph_findings"] = list(sg_audit.get("findings") or [])
    manifest["visual_rules_executed"] = list(sg_audit.get("rules_executed") or [])
    # [P0-6]: NEVER let allow_p10_warnings silence TIER1 CRITICAL or HIGH scene_graph errors (3-CVD, geometry physics, etc.)
    for sg_f in sg_audit.get("findings") or []:
        sg_sev = str(sg_f.get("severity") or "HIGH").upper()
        sg_tier = str(sg_f.get("evidence_tier") or "TIER1_HARD_BLOCK_PROVEN")
        is_tier1_block = (sg_tier == "TIER1_HARD_BLOCK_PROVEN" and sg_sev in {"CRITICAL", "HIGH"})
        if is_tier1_block or (not allow_p10_warnings and sg_sev != "WARNING"):
            msg = f"{sg_f.get('rule_code')}: {sg_f.get('detail', '')}"
            if msg not in blocking_errors:
                blocking_errors.append(msg)

    # v5.2.0 render-time fact_graph cross-check (schema + SHA + contradictions + canonical NON_SIG + hollow SIG!)
    if fact_graph is not None:
        from collections.abc import Mapping as _Mapping

        from .triad_contract import (
            NON_SIG_SIGNIFICANCE_CALLS,
            TRIAD_FACT_GRAPH_SCHEMA,
            canonical_payload_sha256 as _fg_canon_sha,
        )

        fg_data: Any
        if isinstance(fact_graph, (str, Path)):
            fg_p = Path(fact_graph).expanduser().resolve()
            fg_data = json.loads(fg_p.read_text(encoding="utf-8"))
        else:
            fg_data = fact_graph
        fg_errors: list[dict[str, Any]] = []
        if not isinstance(fg_data, _Mapping):
            fg_errors.append({"rule_code": "FACT_GRAPH_INVALID", "severity": "CRITICAL", "detail": "fact_graph must be a JSON object."})
            fg_data = {}
        else:
            if fg_data.get("schema_version") != TRIAD_FACT_GRAPH_SCHEMA:
                fg_errors.append({
                    "rule_code": "FACT_GRAPH_BAD_SCHEMA",
                    "severity": "CRITICAL",
                    "detail": f"Expected schema_version={TRIAD_FACT_GRAPH_SCHEMA!r}, got {fg_data.get('schema_version')!r}.",
                })
            fg_sha_stored = str(fg_data.get("graph_sha256") or "").strip().lower()
            fg_sha_calc = _fg_canon_sha(fg_data, "graph_sha256")
            if len(fg_sha_stored) != 64 or fg_sha_stored != fg_sha_calc:
                fg_errors.append({
                    "rule_code": "FACT_GRAPH_SHA_MISMATCH",
                    "severity": "CRITICAL",
                    "detail": f"fact_graph.graph_sha256 mismatch: stored={fg_sha_stored[:12]} computed={fg_sha_calc[:12]}.",
                })
            if fg_data.get("contradictions"):
                fg_errors.append({
                    "rule_code": "FACT_GRAPH_HAS_CONTRADICTIONS",
                    "severity": "CRITICAL",
                    "detail": f"fact_graph carries {len(fg_data['contradictions'])} unresolved contradiction(s).",
                })
        f_index = {
            str(f.get("fact_id")).strip(): f
            for f in (fg_data.get("facts") or [])
            if isinstance(f, _Mapping) and f.get("fact_id")
        }
        non_sig = set(NON_SIG_SIGNIFICANCE_CALLS) | {"SUGGESTIVE_BH_010"}
        seen_unknown_fids: set[str] = set()
        for bfid in scene_graph_obj.get("bound_fact_ids") or []:
            if bfid not in f_index and bfid not in seen_unknown_fids:
                seen_unknown_fids.add(bfid)
                fg_errors.append({"rule_code": "FACT_GRAPH_UNKNOWN_BOUND_ID", "severity": "CRITICAL", "fact_id": bfid, "detail": f"Bound fact_id {bfid!r} absent from fact_graph."})
        for pm in scene_graph_obj.get("plotted_fact_markers") or []:
            fid_m = str(pm.get("fact_id") or "").strip()
            fact_m = f_index.get(fid_m)
            if not fact_m:
                if fid_m and fid_m not in seen_unknown_fids:
                    seen_unknown_fids.add(fid_m)
                    fg_errors.append({"rule_code": "FACT_GRAPH_UNKNOWN_BOUND_ID", "severity": "CRITICAL", "fact_id": fid_m, "detail": f"Plotted gid='fact:{fid_m}' marker absent from fact_graph."})
                continue
            sig_m = str(fact_m.get("significance_call") or "").upper()
            if sig_m in non_sig and bool(pm.get("filled")):
                fg_errors.append({
                    "rule_code": "FACT_SIGNIFICANCE_MARKER_MISMATCH",
                    "severity": "CRITICAL",
                    "fact_id": fid_m,
                    "detail": f"Fact {fid_m!r} is {sig_m} in fact_graph but plotted with solid filled marker {pm.get('facecolor_hex')}.",
                })
            if sig_m == "SIGNIFICANT_BH_005" and not bool(pm.get("filled")):
                fg_errors.append({
                    "rule_code": "FACT_SIGNIFICANCE_MARKER_MISMATCH",
                    "severity": "CRITICAL",
                    "fact_id": fid_m,
                    "detail": f"Fact {fid_m!r} is SIGNIFICANT_BH_005 in fact_graph but plotted hollow ({pm.get('facecolor_hex')}).",
                })
            ci_lo = fact_m.get("ci_lo")
            ci_hi = fact_m.get("ci_hi")
            fval = fact_m.get("value")
            p_raw_m = fact_m.get("p_raw")
            q_bh_m = fact_m.get("q_bh")
            p_ok_m = isinstance(p_raw_m, (int, float)) and not isinstance(p_raw_m, bool) and math.isfinite(float(p_raw_m))
            q_ok_m = isinstance(q_bh_m, (int, float)) and not isinstance(q_bh_m, bool) and math.isfinite(float(q_bh_m))
            lo_ok_m = isinstance(ci_lo, (int, float)) and not isinstance(ci_lo, bool) and math.isfinite(float(ci_lo))
            hi_ok_m = isinstance(ci_hi, (int, float)) and not isinstance(ci_hi, bool) and math.isfinite(float(ci_hi))
            val_ok_m = isinstance(fval, (int, float)) and not isinstance(fval, bool) and math.isfinite(float(fval))
            if p_ok_m and q_ok_m and float(q_bh_m) < float(p_raw_m) - 1e-12:
                fg_errors.append({
                    "rule_code": "IMPOSSIBLE_ADJ_P_LT_RAW_P",
                    "severity": "CRITICAL",
                    "fact_id": fid_m,
                    "detail": f"Fact {fid_m!r} has q_bh={q_bh_m} < p_raw={p_raw_m}.",
                })
            if sig_m == "SIGNIFICANT_BH_005" and (not q_ok_m or float(q_bh_m) >= 0.05):
                fg_errors.append({
                    "rule_code": "FACT_SIG_CALL_CONTRADICTS_Q_BH",
                    "severity": "CRITICAL",
                    "fact_id": fid_m,
                    "detail": f"Fact {fid_m!r} claims SIGNIFICANT_BH_005 with q_bh={q_bh_m!r}.",
                })
            elif sig_m == "SUGGESTIVE_BH_010" and (not q_ok_m or not (0.05 <= float(q_bh_m) < 0.10)):
                fg_errors.append({
                    "rule_code": "FACT_SIG_CALL_CONTRADICTS_Q_BH",
                    "severity": "CRITICAL",
                    "fact_id": fid_m,
                    "detail": f"Fact {fid_m!r} claims SUGGESTIVE_BH_010 with q_bh={q_bh_m!r}.",
                })
            elif sig_m in {"NS", "NULL_VERIFIED", "MANDATORY_NULL", "DESCRIPTIVE_CAVEAT"} and q_ok_m and float(q_bh_m) < 0.05:
                fg_errors.append({
                    "rule_code": "FACT_SIG_CALL_CONTRADICTS_Q_BH",
                    "severity": "CRITICAL",
                    "fact_id": fid_m,
                    "detail": f"Fact {fid_m!r} claims {sig_m} with q_bh={q_bh_m!r} < 0.05.",
                })
            if lo_ok_m and hi_ok_m and float(ci_lo) > float(ci_hi):
                fg_errors.append({
                    "rule_code": "FACT_CI_BOUNDS_INVERTED",
                    "severity": "HIGH",
                    "fact_id": fid_m,
                    "detail": f"Fact {fid_m!r} has inverted CI bounds [{ci_lo}, {ci_hi}].",
                })
            elif lo_ok_m and hi_ok_m and val_ok_m:
                if not (float(ci_lo) - 1e-6 <= float(fval) <= float(ci_hi) + 1e-6):
                    fg_errors.append({
                        "rule_code": "FACT_VALUE_OUTSIDE_CI",
                        "severity": "HIGH",
                        "fact_id": fid_m,
                        "detail": f"Fact {fid_m!r} value={fval} falls outside CI [{ci_lo}, {ci_hi}].",
                    })
        if fg_errors:
            manifest["fact_graph_findings"] = fg_errors
            for fe in fg_errors:
                msg_f = f"{fe['rule_code']}: {fe['detail']}"
                if msg_f not in blocking_errors:
                    blocking_errors.append(msg_f)

    manifest["typography_mode"] = mode_key
    manifest["effective_font_floors_pt"] = {
        "min": float(min_eff_pt),
        "median": float(min_median_eff_pt),
    }
    manifest["strict_passed"] = len(blocking_errors) == 0
    manifest["blocking_errors"] = blocking_errors
    manifest["manifest_sha256"] = _canonical_manifest_sha256(manifest)

    if strict and blocking_errors:
        raise ValueError("savefig_verified blocked invalid figure: " + "; ".join(blocking_errors))

    out_p.parent.mkdir(parents=True, exist_ok=True)
    # [P1-3]: Atomic temp-file save so failed post-save bold_ratio never overwrites a valid prior image!
    import os as _os

    tmp_out = out_p.with_name(f".{out_p.stem}.tmp.{_os.getpid()}{out_p.suffix}")
    try:
        fig.savefig(tmp_out, **savefig_kwargs)
        if tmp_out.exists():
            if manifest.get("bold_ratio_observed") in (None, 0.0):
                from .visual_hygiene import measure_vector_bold_ratio

                vec_cands: list[Path] = []
                if out_p.suffix.lower() in {".pdf", ".svg"}:
                    vec_cands.append(tmp_out)
                else:
                    vec_cands.extend([out_p.with_suffix(".pdf"), out_p.with_suffix(".svg")])
                tmp_mtime = tmp_out.stat().st_mtime
                for vc in vec_cands:
                    if vc.is_file():
                        if vc != tmp_out and vc.stat().st_mtime < tmp_mtime - 2.0:
                            continue
                        vb = measure_vector_bold_ratio(vc)
                        v_ratio = vb.get("bold_ratio")
                        if v_ratio is not None and (manifest.get("bold_ratio_observed") is None or float(v_ratio) > 0.0):
                            manifest["bold_ratio_observed"] = round(float(v_ratio), 4)
                            manifest["bold_ratio_source"] = str(vb.get("source") or vc.suffix.lstrip("."))
                            break
            bold_obs_post = manifest.get("bold_ratio_observed")
            if (
                bold_obs_post is not None
                and int(manifest.get("text_artist_count", 0)) >= 5
                and float(bold_obs_post) > float(max_bold_ratio) + 1e-6
            ):
                msg_br = f"BOLD_RATIO_OVERLOAD: bold_ratio={float(bold_obs_post):.2%} > {float(max_bold_ratio):.0%}"
                if msg_br not in blocking_errors:
                    blocking_errors.append(msg_br)
                manifest["strict_passed"] = False
                manifest["blocking_errors"] = blocking_errors
                if strict:
                    raise ValueError("savefig_verified blocked invalid figure: " + "; ".join(blocking_errors))
            _os.replace(tmp_out, out_p)
    except BaseException:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        raise

    if out_p.exists():
        out_sha = hashlib.sha256(out_p.read_bytes()).hexdigest()
        manifest["output_file"] = out_p.name
        manifest["output_sha256"] = out_sha
        scene_graph_obj["output_sha256"] = out_sha
        scene_graph_obj["output_png_sha256"] = out_sha if out_p.suffix.lower() == ".png" else ""
        from .scene_graph_v5 import _canon_sha256 as _sg_sha256

        scene_graph_obj["scene_sha256"] = _sg_sha256(scene_graph_obj)
        manifest["scene_graph_v1"] = summarize_scene_graph(scene_graph_obj)
        sg_leaders: list[dict[str, Any]] = []
        for _sg_ax in (scene_graph_obj.get("axes") or []):
            for _lseg in (_sg_ax.get("leader_line_segments") or []):
                if isinstance(_lseg, dict):
                    sg_leaders.append(dict(_lseg))
        if sg_leaders:
            existing_ls = list(manifest.get("leader_line_segments") or [])
            seen_ls = {json.dumps(x, sort_keys=True) for x in existing_ls if isinstance(x, dict)}
            for _lseg in sg_leaders:
                _lk = json.dumps(_lseg, sort_keys=True)
                if _lk not in seen_ls:
                    existing_ls.append(_lseg)
                    seen_ls.add(_lk)
            manifest["leader_line_segments"] = existing_ls
    if write_manifest:
        if write_scene_graph:
            sg_path = out_p.with_name(f"{out_p.stem}.scene_graph.v1.json")
            sg_tmp = sg_path.with_suffix(sg_path.suffix + ".tmp")
            sg_tmp.write_text(json.dumps(scene_graph_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            _os.replace(sg_tmp, sg_path)
            manifest["scene_graph_path"] = str(sg_path)
        manifest["manifest_sha256"] = _canonical_manifest_sha256(manifest)
        manifest_path = Path(f"{out_p}.canvas.json")
        mp_tmp = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        mp_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _os.replace(mp_tmp, manifest_path)
        manifest["manifest_path"] = str(manifest_path)
    else:
        manifest["manifest_sha256"] = _canonical_manifest_sha256(manifest)
    return manifest


def export_danqing_r_bridge(
    out_path: str | Path | None = None,
    *,
    registry_path: str | Path | None = None,
    preset: str = "cns_clean",
) -> str:
    """Export full `danqing_r_bridge.R`: journal theme, shared entity palette loader, and PNG/PDF/SVG saver."""
    pal_id = _PRESET_PALETTES.get(preset, preset)
    try:
        colors = list(get_palette(pal_id).colors)
    except Exception:
        colors = ["#4E79A7", "#C85A53", "#5FA292", "#E09F5A", "#8F72B5", "#6AA6A2"]
    hex_vec = ", ".join(f'"{c}"' for c in colors)
    reg = load_entity_color_registry(registry_path)
    entities = reg.get("entities") or {}
    entity_pairs = ", ".join(f'"{k}" = "{v}"' for k, v in entities.items())

    r_code = f"""# Auto-generated by danqing.mpl.export_danqing_r_bridge(preset="{preset}")
# Zero-subtitle Nature/Cell typography (88mm/183mm), shared ENTITY_COLOR_REGISTRY & multi-format PNG/PDF/SVG export

DANQING_PALETTE <- c({hex_vec})
DANQING_ENTITY_COLORS <- c({entity_pairs})

load_danqing_entity_palette <- function(registry_json = NULL) {{
  pal <- DANQING_ENTITY_COLORS
  if (!is.null(registry_json) && file.exists(registry_json)) {{
    if (requireNamespace("jsonlite", quietly = TRUE)) {{
      obj <- jsonlite::fromJSON(registry_json, simplifyVector = TRUE)
      ents <- if (!is.null(obj$entities)) obj$entities else obj
      if (length(ents) > 0) {{
        for (nm in names(ents)) {{
          pal[nm] <- as.character(ents[[nm]])
        }}
      }}
    }}
  }}
  pal
}}

theme_danqing_journal <- function(base_size = 7.5, base_family = "sans") {{
  ggplot2::theme_classic(base_size = base_size, base_family = base_family) +
    ggplot2::theme(
      plot.title = ggplot2::element_text(face = "bold", size = base_size + 1.5, color = "#000000", margin = ggplot2::margin(b = 4)),
      plot.subtitle = ggplot2::element_blank(),
      plot.caption = ggplot2::element_blank(),
      axis.title = ggplot2::element_text(face = "bold", size = base_size + 0.8, color = "#000000"),
      axis.text = ggplot2::element_text(face = "plain", size = base_size, color = "#000000"),
      axis.line = ggplot2::element_line(color = "#000000", linewidth = 0.45),
      axis.ticks = ggplot2::element_line(color = "#000000", linewidth = 0.45),
      strip.background = ggplot2::element_blank(),
      strip.text = ggplot2::element_text(face = "bold", size = base_size + 0.5, color = "#000000"),
      legend.title = ggplot2::element_text(face = "bold", size = base_size + 0.3, color = "#000000"),
      legend.text = ggplot2::element_text(face = "plain", size = base_size, color = "#000000"),
      legend.key.size = grid::unit(3.2, "mm"),
      legend.background = ggplot2::element_blank(),
      panel.background = ggplot2::element_rect(fill = "#FFFFFF", color = NA),
      plot.background = ggplot2::element_rect(fill = "#FFFFFF", color = NA),
      plot.margin = ggplot2::margin(6, 8, 6, 6, unit = "pt")
    )
}}

theme_danqing_cns <- function(base_size = 9, base_family = "sans") {{
  theme_danqing_journal(base_size = base_size, base_family = base_family)
}}

scale_color_danqing_entity <- function(registry_json = NULL, ...) {{
  pal <- load_danqing_entity_palette(registry_json)
  ggplot2::scale_color_manual(values = pal, ...)
}}

scale_fill_danqing_entity <- function(registry_json = NULL, ...) {{
  pal <- load_danqing_entity_palette(registry_json)
  ggplot2::scale_fill_manual(values = pal, ...)
}}

scale_color_danqing <- function(...) {{
  ggplot2::scale_color_manual(values = DANQING_PALETTE, ...)
}}

scale_fill_danqing <- function(...) {{
  ggplot2::scale_fill_manual(values = DANQING_PALETTE, ...)
}}

ggsave_danqing <- function(plot, stem, width_mm = 88, height_mm = 70, dpi = 300, ...) {{
  dir.create(dirname(stem), recursive = TRUE, showWarnings = FALSE)
  png_path <- paste0(stem, ".png")
  pdf_path <- paste0(stem, ".pdf")
  svg_path <- paste0(stem, ".svg")
  meta_path <- paste0(stem, ".meta.json")
  ggplot2::ggsave(filename = png_path, plot = plot, width = width_mm, height = height_mm, units = "mm", dpi = dpi, bg = "#FFFFFF", ...)
  pdf_dev <- if (capabilities("cairo")) grDevices::cairo_pdf else "pdf"
  ggplot2::ggsave(filename = pdf_path, plot = plot, width = width_mm, height = height_mm, units = "mm", device = pdf_dev, bg = "#FFFFFF", ...)
  if (requireNamespace("svglite", quietly = TRUE)) {{
    ggplot2::ggsave(filename = svg_path, plot = plot, width = width_mm, height = height_mm, units = "mm", device = svglite::svglite, bg = "#FFFFFF", ...)
  }} else {{
    ggplot2::ggsave(filename = svg_path, plot = plot, width = width_mm, height = height_mm, units = "mm", device = grDevices::svg, bg = "#FFFFFF", ...)
  }}
  b <- ggplot2::ggplot_build(plot)
  lbls <- plot$labels
  x_ticks <- tryCatch(unlist(b$layout$panel_params[[1]]$x$get_labels()), error = function(e) character(0))
  y_ticks <- tryCatch(unlist(b$layout$panel_params[[1]]$y$get_labels()), error = function(e) character(0))
  layer_texts <- tryCatch(unlist(lapply(b$data, function(df) if ("label" %in% names(df)) as.character(df$label) else character(0))), error = function(e) character(0))
  all_strings <- unique(Filter(function(z) !is.null(z) && nzchar(trimws(as.character(z))), as.character(c(lbls$title, lbls$subtitle, lbls$caption, lbls$x, lbls$y, lbls$colour, lbls$fill, x_ticks, y_ticks, layer_texts))))
  esc_json <- function(s) {{
    s <- gsub("\\\\", "\\\\\\\\", as.character(s), fixed = TRUE)
    s <- gsub('"', '\\\\"', s, fixed = TRUE)
    paste0('"', s, '"')
  }}
  str_json <- paste(vapply(all_strings, esc_json, character(1)), collapse = ",")
  base_pt <- tryCatch(as.numeric(plot$theme$text$size), error = function(e) 7.5)
  if (length(base_pt) == 0 || is.na(base_pt)) base_pt <- 7.5
  used_svglite <- if (requireNamespace("svglite", quietly = TRUE)) "true" else "false"
  meta_json <- sprintf(
    '{{"schema_version":"danqing.r_export.v1.0","width_mm":%.2f,"height_mm":%.2f,"dpi":%d,"base_pt":%.2f,"used_svglite":%s,"canvas_strings":[%s],"png":"%s","pdf":"%s","svg":"%s"}}',
    as.numeric(width_mm), as.numeric(height_mm), as.integer(dpi), as.numeric(base_pt), used_svglite, str_json, basename(png_path), basename(pdf_path), basename(svg_path)
  )
  writeLines(meta_json, con = meta_path, useBytes = TRUE)
  invisible(list(png = png_path, pdf = pdf_path, svg = svg_path, meta = meta_path))
}}
"""
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(r_code, encoding="utf-8")
    return r_code


def export_r_ggplot_hook(out_path: str | Path | None = None, *, preset: str = "cns_clean") -> str:
    """Backward-compatible wrapper returning full `danqing_r_bridge.R` helpers."""
    return export_danqing_r_bridge(out_path=out_path, preset=preset)
