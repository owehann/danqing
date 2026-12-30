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

from typing import Any, Dict, Optional, Tuple

import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import numpy as np

GID_CI_WHISKER = "dq:ci_whisker"
GID_TRANSITION_ARROW = "dq:transition_arrow"
GID_CALLOUT_LEADER = "dq:callout_leader"
GID_HATCHED_PATCH = "dq:hatched_patch"


def _hex_luminance(hex_color: str) -> float:
    s = str(hex_color or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return 0.5
    try:
        r, g, b = int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0
    except ValueError:
        return 0.5

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def _contrast_ratio(c1: str, c2: str) -> float:
    l1, l2 = _hex_luminance(c1), _hex_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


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
    lo_f, est_f, hi_f = float(ci_lo), float(est), float(ci_hi)
    if lo_f > hi_f:
        raise ValueError(f"Inverted CI bounds: ci_lo={lo_f} > ci_hi={hi_f}")
    if est_f < lo_f - 1e-9 or est_f > hi_f + 1e-9:
        raise ValueError(f"Point estimate est={est_f} lies outside CI [{lo_f}, {hi_f}]")
    eff_capsize = max(float(capsize), 2.0)
    eff_capthick = max(float(capthick), 0.7)
    err_lo = max(0.0, est_f - lo_f)
    err_hi = max(0.0, hi_f - est_f)

    eb_kwargs: Dict[str, Any] = dict(kwargs)
    eb_kwargs.update(
        fmt=marker,
        color=color,
        ecolor=color,
        elinewidth=float(lw),
        capsize=eff_capsize,
        capthick=eff_capthick,
        markersize=float(markersize),
        markerfacecolor=color if mfc is None else mfc,
        markeredgecolor=color if mec is None else mec,
        markeredgewidth=float(mew),
        zorder=float(zorder),
        label=label,
    )
    if orient == "h":
        container = ax.errorbar([est_f], [float(pos)], xerr=[[err_lo], [err_hi]], **eb_kwargs)
    else:
        container = ax.errorbar([float(pos)], [est_f], yerr=[[err_lo], [err_hi]], **eb_kwargs)

    data_line, cap_lines, bar_colls = container
    _stamp_artist(data_line, GID_CI_WHISKER, "whisker", claim_id)
    for cl in cap_lines:
        _stamp_artist(cl, GID_CI_WHISKER, "whisker_cap", claim_id)
    for bc in bar_colls:
        if linestyle and linestyle != "-":
            bc.set_linestyle(linestyle)
        _stamp_artist(bc, GID_CI_WHISKER, "whisker", claim_id)
    return {"container": container, "marker": data_line, "caps": list(cap_lines), "bars": list(bar_colls)}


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
    """Correct-by-Construction paired dumbbell (`csHR ●` → `FG sHR ◇`) preventing arrow-over-CI occlusion."""
    eff_stagger = max(abs(float(stagger)), 0.05)
    y_from = float(y_center) + eff_stagger
    y_to = float(y_center) - eff_stagger
    xf, xt = float(x_from), float(x_to)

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
            markersize=markersize,
            mfc=from_color,
            mec="#FFFFFF",
            mew=0.6,
            lw=lw,
            linestyle="-",
            capsize=capsize,
            label=from_label,
            claim_id=claim_id,
        )
    else:
        (ln_f,) = ax.plot([xf], [y_from], marker=from_marker, color=from_color, mfc=from_color, mec="#FFFFFF", mew=0.6, ms=markersize, ls="none", label=from_label, zorder=4.0)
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
            markersize=markersize,
            mfc="#FFFFFF",
            mec=to_color,
            mew=1.0,
            lw=lw,
            linestyle=":",
            capsize=capsize,
            label=to_label,
            claim_id=claim_id,
        )
    else:
        (ln_t,) = ax.plot([xt], [y_to], marker=to_marker, color=to_color, mfc="#FFFFFF", mec=to_color, mew=1.0, ms=markersize, ls="none", label=to_label, zorder=4.0)
        _stamp_artist(ln_t, GID_CI_WHISKER, "whisker", claim_id)
        to_art = {"marker": ln_t, "caps": [], "bars": []}

    arrow_kwargs: Dict[str, Any] = dict(kwargs)
    arrow_patch = mpatches.FancyArrowPatch(
        (xf, y_from),
        (xt, y_to),
        arrowstyle="-|>,head_length=3.6,head_width=2.2",
        color=arrow_color,
        linewidth=float(arrow_lw),
        shrinkA=4.2,
        shrinkB=4.2,
        mutation_scale=1.0,
        zorder=3.2,
        **arrow_kwargs,
    )
    _stamp_artist(arrow_patch, GID_TRANSITION_ARROW, "transition_arrow", claim_id)
    ax.add_patch(arrow_patch)
    return {"from": from_art, "to": to_art, "arrow": arrow_patch, "y_from": y_from, "y_to": y_to}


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
    eff_shrink_a = max(float(shrinkA), 4.0)
    eff_shrink_b = max(float(shrinkB), 2.0)
    ann_kwargs: Dict[str, Any] = dict(kwargs)
    arrowprops = dict(ann_kwargs.pop("arrowprops", {}) or {})
    arrowprops.setdefault("arrowstyle", "-")
    arrowprops.setdefault("color", color)
    arrowprops.setdefault("lw", float(lw))
    arrowprops["shrinkA"] = max(float(arrowprops.get("shrinkA", eff_shrink_a)), 4.0)
    arrowprops["shrinkB"] = max(float(arrowprops.get("shrinkB", eff_shrink_b)), 2.0)
    ann = ax.annotate(
        str(text),
        xy=(float(xy_data[0]), float(xy_data[1])),
        xytext=(float(xy_text[0]), float(xy_text[1])),
        color=text_color,
        fontsize=float(fontsize),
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
    if float(lw) <= 0.0:
        raise ValueError(f"draw_hatched_patch requires lw > 0, got {lw}.")
    fc_s = str(facecolor or "").strip()
    ec_s = str(edgecolor or "").strip()
    if fc_s.startswith("#") and ec_s.startswith("#"):
        cr = _contrast_ratio(fc_s, ec_s)
        if cr < float(min_contrast):
            raise ValueError(
                f"Hatched patch contrast too low (facecolor={fc_s}, edgecolor={ec_s}, ratio={cr:.2f} < {min_contrast:.2f})."
            )
    patch = mpatches.Patch(
        facecolor=fc_s,
        edgecolor=ec_s,
        hatch=h_tok,
        linewidth=float(lw),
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
