"""Correct-by-Construction Semantic Plotting Primitives (Danqing v6.0.0).

Pillar 2 architectural primitives that make common geometric/encoding defects
impossible at render time AND stamp deterministic `gid="dq:..."` tags honored
by `scene_graph_v5.py`:
  - `draw_ci_whisker`: CI whisker with mandatory crisp end-caps (`gid="dq:ci_whisker"`).
  - `draw_paired_transition`: Staggered paired dumbbell (`from ●` at `y + stagger`,
    `to ◇` at `y - stagger`, neutral diagonal transition arrow `gid="dq:transition_arrow"`),
    making `ARROW_MASKS_CI_WHISKER_BOUND` geometrically impossible.
  - `draw_callout_leader`: Neutral annotation leader with enforced whitespace gap
    (`shrinkA >= 4.0 pt`, `gid="dq:callout_leader"` → `is_leader=True` guaranteed).
  - `draw_hatched_patch`: Validated physical hatch swatch patch with visible contrast.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

from matplotlib.colors import to_rgba
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import numpy as np

GID_CI_WHISKER = "dq:ci_whisker"
GID_TRANSITION_ARROW = "dq:transition_arrow"
GID_CALLOUT_LEADER = "dq:callout_leader"
GID_HATCHED_PATCH = "dq:hatched_patch"


def _require_finite(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite real number, got bool {val!r}.")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number, got {val!r}.") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite (NaN/Inf forbidden), got {val!r}.")
    return fv


def _check_log_axis_pos(ax: Any, x_val: Optional[float], y_val: Optional[float], label: str) -> None:
    if x_val is not None and str(getattr(ax, "get_xscale", lambda: "linear")() or "linear").lower() == "log" and x_val <= 0.0:
        raise ValueError(f"{label} x={x_val} must be strictly > 0 on a log-scaled x-axis.")
    if y_val is not None and str(getattr(ax, "get_yscale", lambda: "linear")() or "linear").lower() == "log" and y_val <= 0.0:
        raise ValueError(f"{label} y={y_val} must be strictly > 0 on a log-scaled y-axis.")


def _color_luminance(color_spec: Any) -> float:
    """Resolve any Matplotlib color (named, RGB/RGBA tuple, 3/4/6/8-digit hex) to WCAG luminance over white."""
    r, g, b, a = to_rgba(color_spec)
    # Composite alpha over white canvas
    rc = a * r + (1.0 - a) * 1.0
    gc = a * g + (1.0 - a) * 1.0
    bc = a * b + (1.0 - a) * 1.0

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(rc) + 0.7152 * _lin(gc) + 0.0722 * _lin(bc)


def _contrast_ratio(c1: Any, c2: Any) -> float:
    l1, l2 = _color_luminance(c1), _color_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _data_dist_pt(ax: Any, p0: Tuple[float, float], p1: Tuple[float, float]) -> float:
    """Estimate rendered point distance between two data coordinates (safe pre-draw fallback)."""
    try:
        fig = ax.get_figure()
        dpi = float(fig.get_dpi() or 72.0)
        d0 = ax.transData.transform(p0)
        d1 = ax.transData.transform(p1)
        px_dist = math.hypot(float(d1[0]) - float(d0[0]), float(d1[1]) - float(d0[1]))
        if math.isfinite(px_dist):
            return px_dist * (72.0 / max(dpi, 1.0))
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return 12.0
    return 12.0


def _stamp_artist(artist: Any, gid: str, role: str, claim_id: Optional[str] = None) -> None:
    if artist is None:
        return
    try:
        artist.set_gid(f"{gid}:{claim_id}" if claim_id else gid)
    except (AttributeError, TypeError):
        pass
    try:
        setattr(artist, "_danqing_role", role)
    except (AttributeError, TypeError):
        pass


def draw_ci_whisker(
    ax: Any,
    pos: float,
    est: float,
    ci_lo: float,
    ci_hi: float,
    *,
    orientation: str = "h",
    color: str = "#0F172A",
    marker: str = "o",
    markersize: float = 4.6,
    mfc: Optional[str] = None,
    mec: Optional[str] = None,
    mew: float = 0.9,
    lw: float = 1.2,
    linestyle: str = "-",
    capsize: float = 2.8,
    capthick: float = 0.9,
    zorder: float = 4.0,
    label: Optional[str] = None,
    claim_id: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Render a confidence-interval whisker with mandatory crisp end-caps and `gid='dq:ci_whisker'`."""
    orient = str(orientation or "h").strip().lower()
    if orient not in ("h", "v"):
        raise ValueError(f"orientation must be 'h' or 'v', got {orientation!r}")
    pos_f = _require_finite(pos, "pos")
    lo_f = _require_finite(ci_lo, "ci_lo")
    est_f = _require_finite(est, "est")
    hi_f = _require_finite(ci_hi, "ci_hi")
    capsize_f = _require_finite(capsize, "capsize")
    capthick_f = _require_finite(capthick, "capthick")
    lw_f = _require_finite(lw, "lw")
    if lw_f <= 0.0:
        raise ValueError(f"draw_ci_whisker requires lw > 0, got {lw_f!r}.")
    ms_f = _require_finite(markersize, "markersize")
    if ms_f <= 0.0:
        raise ValueError(f"draw_ci_whisker requires markersize > 0, got {ms_f!r}.")
    mew_f = _require_finite(mew, "mew")
    if mew_f < 0.0:
        raise ValueError(f"draw_ci_whisker requires mew >= 0, got {mew_f!r}.")
    zorder_f = _require_finite(zorder, "zorder")
    if orient == "h":
        _check_log_axis_pos(ax, lo_f, pos_f, "draw_ci_whisker")
        _check_log_axis_pos(ax, est_f, pos_f, "draw_ci_whisker")
        _check_log_axis_pos(ax, hi_f, pos_f, "draw_ci_whisker")
    else:
        _check_log_axis_pos(ax, pos_f, lo_f, "draw_ci_whisker")
        _check_log_axis_pos(ax, pos_f, est_f, "draw_ci_whisker")
        _check_log_axis_pos(ax, pos_f, hi_f, "draw_ci_whisker")
    if lo_f > hi_f:
        raise ValueError(f"Inverted CI bounds: ci_lo={lo_f} > ci_hi={hi_f}")
    if est_f < lo_f - 1e-9 or est_f > hi_f + 1e-9:
        raise ValueError(f"Point estimate est={est_f} lies outside CI [{lo_f}, {hi_f}]")
    eff_capsize = max(capsize_f, 2.0)
    eff_capthick = max(capthick_f, 0.7)
    err_lo = max(0.0, est_f - lo_f)
    err_hi = max(0.0, hi_f - est_f)

    eb_kwargs: Dict[str, Any] = dict(kwargs)
    eb_kwargs.update(
        fmt=marker,
        color=color,
        ecolor=color,
        elinewidth=lw_f,
        capsize=eff_capsize,
        capthick=eff_capthick,
        markersize=ms_f,
        markerfacecolor=color if mfc is None else mfc,
        markeredgecolor=color if mec is None else mec,
        markeredgewidth=mew_f,
        zorder=zorder_f,
        label=label,
    )
    if orient == "h":
        container = ax.errorbar([est_f], [pos_f], xerr=[[err_lo], [err_hi]], **eb_kwargs)
    else:
        container = ax.errorbar([pos_f], [est_f], yerr=[[err_lo], [err_hi]], **eb_kwargs)

    data_line, cap_lines, bar_colls = container
    _stamp_artist(data_line, GID_CI_WHISKER, "whisker", claim_id)
    for cl in cap_lines:
        _stamp_artist(cl, GID_CI_WHISKER, "whisker_cap", claim_id)
    for bc in bar_colls:
        if linestyle and linestyle != "-":
            bc.set_linestyle(linestyle)
        _stamp_artist(bc, GID_CI_WHISKER, "whisker", claim_id)
    return {"container": container, "marker": data_line, "caps": list(cap_lines), "bars": list(bar_colls)}


class _AdaptiveTransitionArrow(mpatches.FancyArrowPatch):
    """FancyArrowPatch that recomputes shrinkA/shrinkB/mutation_scale at draw time from post-layout coordinates."""

    def __init__(
        self,
        posA: Tuple[float, float],
        posB: Tuple[float, float],
        *,
        base_shrink_a: float = 4.2,
        base_shrink_b: float = 4.2,
        base_mutation_scale: float = 8.0,
        **kwargs: Any,
    ) -> None:
        self._base_shrink_a = _require_finite(base_shrink_a, "base_shrink_a")
        self._base_shrink_b = _require_finite(base_shrink_b, "base_shrink_b")
        self._base_mutation_scale = _require_finite(base_mutation_scale, "base_mutation_scale")
        if self._base_shrink_a < 0.0 or self._base_shrink_b < 0.0 or self._base_mutation_scale < 0.0:
            raise ValueError(
                f"Adaptive arrow geometry parameters must be >= 0 "
                f"(shrinkA={self._base_shrink_a}, shrinkB={self._base_shrink_b}, mutation_scale={self._base_mutation_scale})."
            )
        kwargs.setdefault("arrowstyle", "-|>,head_length=0.45,head_width=0.28")
        kwargs["shrinkA"] = self._base_shrink_a
        kwargs["shrinkB"] = self._base_shrink_b
        kwargs["mutation_scale"] = self._base_mutation_scale
        super().__init__(posA, posB, **kwargs)

    def _recompute_adaptive_geometry(self) -> float:
        ax = self.axes
        fig = self.figure
        if ax is None or fig is None or self._posA_posB is None:
            return 12.0
        pA, pB = self._posA_posB
        try:
            d0 = ax.transData.transform(pA)
            d1 = ax.transData.transform(pB)
            dpi = float(fig.dpi or 72.0)
            dist_pt = math.hypot(float(d1[0]) - float(d0[0]), float(d1[1]) - float(d0[1])) * (72.0 / max(dpi, 1.0))
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return 12.0
        if not math.isfinite(dist_pt) or dist_pt <= 0.0:
            self.shrinkA = 0.0
            self.shrinkB = 0.0
            self.set_mutation_scale(0.0)
            return 0.0
        # Guarantee shrinkA + shrinkB <= 0.44 * dist_pt (< 0.50 * dist_pt), leaving >= 56% forward shaft.
        eff_a = min(self._base_shrink_a, max(0.4, 0.22 * dist_pt))
        eff_b = min(self._base_shrink_b, max(0.4, 0.22 * dist_pt))
        if eff_a + eff_b > 0.44 * dist_pt:
            cap = 0.22 * dist_pt
            eff_a = min(eff_a, cap)
            eff_b = min(eff_b, cap)
        self.shrinkA = eff_a
        self.shrinkB = eff_b
        ms_val = min(self._base_mutation_scale, max(3.5, 0.45 * dist_pt))
        # Ensure arrowhead length (0.45 * mutation_scale) never exceeds remaining shaft length.
        rem_shaft = max(0.0, dist_pt - (eff_a + eff_b))
        if 0.45 * ms_val > 0.70 * rem_shaft and rem_shaft > 0.0:
            ms_val = max(1.0, (0.70 * rem_shaft) / 0.45)
        self.set_mutation_scale(ms_val)
        return dist_pt

    def _get_path_in_displaycoord(self):  # type: ignore[override]
        self._recompute_adaptive_geometry()
        return super()._get_path_in_displaycoord()

    def draw(self, renderer: Any) -> None:
        self._recompute_adaptive_geometry()
        super().draw(renderer)


def draw_paired_transition(
    ax: Any,
    y_center: float,
    x_from: float,
    x_to: float,
    *,
    from_ci: Optional[Tuple[float, float]] = None,
    to_ci: Optional[Tuple[float, float]] = None,
    stagger: float = 0.08,
    from_color: str = "#BD493D",
    to_color: str = "#BD493D",
    arrow_color: str = "#4F545C",
    capsize: float = 2.6,
    lw: float = 1.2,
    arrow_lw: float = 0.9,
    from_marker: str = "o",
    to_marker: str = "D",
    markersize: float = 4.6,
    from_label: Optional[str] = None,
    to_label: Optional[str] = None,
    claim_id: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Correct-by-Construction paired dumbbell (`csHR ●` → `FG sHR ◇`) preventing arrow-over-CI occlusion & shaft inversion."""
    yc_f = _require_finite(y_center, "y_center")
    eff_stagger = max(abs(_require_finite(stagger, "stagger")), 0.05)
    y_from = yc_f + eff_stagger
    y_to = yc_f - eff_stagger
    xf = _require_finite(x_from, "x_from")
    xt = _require_finite(x_to, "x_to")
    ms_f = _require_finite(markersize, "markersize")
    if ms_f <= 0.0:
        raise ValueError(f"draw_paired_transition requires markersize > 0, got {ms_f!r}.")
    _check_log_axis_pos(ax, xf, y_from, "draw_paired_transition(from)")
    _check_log_axis_pos(ax, xt, y_to, "draw_paired_transition(to)")
    if from_ci is not None:
        if len(from_ci) != 2:
            raise ValueError(f"from_ci must be a 2-tuple (lo, hi), got length {len(from_ci)}.")
        from_ci = (_require_finite(from_ci[0], "from_ci[0]"), _require_finite(from_ci[1], "from_ci[1]"))
    if to_ci is not None:
        if len(to_ci) != 2:
            raise ValueError(f"to_ci must be a 2-tuple (lo, hi), got length {len(to_ci)}.")
        to_ci = (_require_finite(to_ci[0], "to_ci[0]"), _require_finite(to_ci[1], "to_ci[1]"))

    base_marker_z = 4.0
    base_arrow_z = max(_require_finite(kwargs.pop("zorder", base_marker_z + 2.0), "zorder"), base_marker_z + 1.5)

    if from_ci is not None:
        from_art = draw_ci_whisker(
            ax,
            y_from,
            xf,
            from_ci[0],
            from_ci[1],
            orientation="h",
            color=from_color,
            marker=from_marker,
            markersize=ms_f,
            mfc=from_color,
            mec="#FFFFFF",
            mew=0.6,
            lw=lw,
            linestyle="-",
            capsize=capsize,
            zorder=base_marker_z,
            label=from_label,
            claim_id=claim_id,
        )
    else:
        (ln_f,) = ax.plot([xf], [y_from], marker=from_marker, color=from_color, mfc=from_color, mec="#FFFFFF", mew=0.6, ms=ms_f, ls="none", label=from_label, zorder=base_marker_z)
        _stamp_artist(ln_f, GID_CI_WHISKER, "whisker", claim_id)
        from_art = {"marker": ln_f, "caps": [], "bars": []}

    if to_ci is not None:
        to_art = draw_ci_whisker(
            ax,
            y_to,
            xt,
            to_ci[0],
            to_ci[1],
            orientation="h",
            color=to_color,
            marker=to_marker,
            markersize=ms_f,
            mfc="#FFFFFF",
            mec=to_color,
            mew=1.0,
            lw=lw,
            linestyle=":",
            capsize=capsize,
            zorder=base_marker_z,
            label=to_label,
            claim_id=claim_id,
        )
    else:
        (ln_t,) = ax.plot([xt], [y_to], marker=to_marker, color=to_color, mfc="#FFFFFF", mec=to_color, mew=1.0, ms=ms_f, ls="none", label=to_label, zorder=base_marker_z)
        _stamp_artist(ln_t, GID_CI_WHISKER, "whisker", claim_id)
        to_art = {"marker": ln_t, "caps": [], "bars": []}

    # Post-layout adaptive FancyArrowPatch recomputes shrinkA/shrinkB/mutation_scale at draw time
    # so even if set_xlim()/set_xscale() runs AFTER draw_paired_transition(), shrinkA+shrinkB < 0.50*dist_pt.
    arrow_lw_f = _require_finite(arrow_lw, "arrow_lw")
    if arrow_lw_f <= 0.0:
        raise ValueError(f"draw_paired_transition requires arrow_lw > 0, got {arrow_lw_f!r}.")
    dist_pt = _data_dist_pt(ax, (xf, y_from), (xt, y_to))
    eff_shrink = min(4.2, 0.22 * dist_pt) if dist_pt > 0.0 else 0.0

    arrow_kwargs: Dict[str, Any] = dict(kwargs)
    arrow_patch = _AdaptiveTransitionArrow(
        (xf, y_from),
        (xt, y_to),
        base_shrink_a=4.2,
        base_shrink_b=4.2,
        base_mutation_scale=8.0,
        color=arrow_color,
        linewidth=arrow_lw_f,
        zorder=base_arrow_z,
        **arrow_kwargs,
    )
    _stamp_artist(arrow_patch, GID_TRANSITION_ARROW, "transition_arrow", claim_id)
    ax.add_patch(arrow_patch)
    return {"from": from_art, "to": to_art, "arrow": arrow_patch, "y_from": y_from, "y_to": y_to, "shrink_pt": eff_shrink}


def draw_callout_leader(
    ax: Any,
    xy_data: Tuple[float, float],
    xy_text: Tuple[float, float],
    text: str,
    *,
    color: str = "#8491A3",
    shrinkA: float = 4.0,
    shrinkB: float = 2.0,
    lw: float = 0.65,
    fontsize: float = 7.6,
    text_color: str = "#0F172A",
    claim_id: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    """Correct-by-Construction annotation leader guaranteed `is_leader=True` in `scene_graph_v5`."""
    xd = _require_finite(xy_data[0], "xy_data[0]")
    yd = _require_finite(xy_data[1], "xy_data[1]")
    xt = _require_finite(xy_text[0], "xy_text[0]")
    yt = _require_finite(xy_text[1], "xy_text[1]")
    _check_log_axis_pos(ax, xd, yd, "draw_callout_leader(xy_data)")
    _check_log_axis_pos(ax, xt, yt, "draw_callout_leader(xy_text)")
    lw_f = _require_finite(lw, "lw")
    if lw_f <= 0.0:
        raise ValueError(f"draw_callout_leader requires lw > 0, got {lw_f!r}.")
    fs_f = _require_finite(fontsize, "fontsize")
    if fs_f <= 0.0:
        raise ValueError(f"draw_callout_leader requires fontsize > 0, got {fs_f!r}.")
    eff_shrink_a = max(_require_finite(shrinkA, "shrinkA"), 4.0)
    eff_shrink_b = max(_require_finite(shrinkB, "shrinkB"), 2.0)
    ann_kwargs: Dict[str, Any] = dict(kwargs)
    arrowprops = dict(ann_kwargs.pop("arrowprops", {}) or {})
    arrowprops.setdefault("arrowstyle", "-")
    arrowprops.setdefault("color", color)
    if "linewidth" in arrowprops:
        ap_lwidth_f = _require_finite(arrowprops["linewidth"], "linewidth")
        if ap_lwidth_f <= 0.0:
            raise ValueError(f"draw_callout_leader requires arrowprops['linewidth'] > 0, got {ap_lwidth_f!r}.")
        arrowprops["linewidth"] = ap_lwidth_f
    if "lw" in arrowprops:
        ap_lw_f = _require_finite(arrowprops["lw"], "lw")
        if ap_lw_f <= 0.0:
            raise ValueError(f"draw_callout_leader requires arrowprops['lw'] > 0, got {ap_lw_f!r}.")
        arrowprops["lw"] = ap_lw_f
    elif "linewidth" not in arrowprops:
        arrowprops["lw"] = lw_f
    arrowprops["shrinkA"] = max(_require_finite(arrowprops.get("shrinkA", eff_shrink_a), "shrinkA"), 4.0)
    arrowprops["shrinkB"] = max(_require_finite(arrowprops.get("shrinkB", eff_shrink_b), "shrinkB"), 2.0)
    ann = ax.annotate(
        str(text),
        xy=(xd, yd),
        xytext=(xt, yt),
        color=text_color,
        fontsize=fs_f,
        arrowprops=arrowprops,
        **ann_kwargs,
    )
    _stamp_artist(ann, GID_CALLOUT_LEADER, "leader", claim_id)
    if getattr(ann, "arrow_patch", None) is not None:
        _stamp_artist(ann.arrow_patch, GID_CALLOUT_LEADER, "leader", claim_id)
    return ann


def draw_hatched_patch(
    facecolor: str,
    edgecolor: str,
    hatch: str = "///",
    label: str = "",
    lw: float = 0.75,
    *,
    min_contrast: float = 1.6,
) -> mpatches.Patch:
    """Build a legend/swatch patch verifying visible hatch token and edgecolor/facecolor contrast."""
    h_tok = str(hatch or "").strip()
    if not h_tok:
        raise ValueError("draw_hatched_patch requires a non-empty hatch pattern token (e.g. '///').")
    lw_f = _require_finite(lw, "lw")
    if lw_f <= 0.0:
        raise ValueError(f"draw_hatched_patch requires lw > 0, got {lw}.")
    min_cr = _require_finite(min_contrast, "min_contrast")
    fc_rgba = to_rgba(facecolor)
    ec_rgba = to_rgba(edgecolor)
    cr = _contrast_ratio(fc_rgba, ec_rgba)
    if cr < min_cr:
        raise ValueError(
            f"Hatched patch contrast too low (facecolor={facecolor!r}, edgecolor={edgecolor!r}, ratio={cr:.2f} < {min_cr:.2f})."
        )
    patch = mpatches.Patch(
        facecolor=facecolor,
        edgecolor=edgecolor,
        hatch=h_tok,
        linewidth=lw_f,
        label=str(label),
    )
    _stamp_artist(patch, GID_HATCHED_PATCH, "hatched_patch")
    return patch


__all__ = [
    "GID_CALLOUT_LEADER",
    "GID_CI_WHISKER",
    "GID_HATCHED_PATCH",
    "GID_TRANSITION_ARROW",
    "draw_callout_leader",
    "draw_ci_whisker",
    "draw_hatched_patch",
    "draw_paired_transition",
]
