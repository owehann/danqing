#!/usr/bin/env python3
"""Danqing Cell 2026 Recipe: Broken-Axis Log-Log Scaling Law (`broken_axis_scaling_law`).

Faithfully engineered from the design logic of State (Adduri et al., Cell 189, 5914-5931, Sep 17, 2026) Fig. 1D:
  - Compact broken-y upper strip (~18% height) isolating degenerate/outlier baseline curves with
    explicit formatted scientific tick labels (`1.42×10¹`, `1.46×10¹`, `1.5×10¹`, zero dangling offset text),
    light-gray facing seam borders, and crisp 45-degree black `//` break slashes on BOTH left and right spines.
  - High-resolution log-log convergence lower panel with dense beaded linear-step checkpoint curves,
    major + minor dashed gridlines, and semantic luminance-ordered color families (gray -> blue -> green -> orange).
  - Clean frameless right-hand legend with line+dot handles and crisp left-aligned title.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
    export_recipe_outputs,
    get_profile_cycle,
    get_profile_palette,
    humanize_label,
    load_table_and_config,
    mm_to_in,
    parse_aspect,
    resolve_column,
    wrap_label,
)

# Authentic State (Cell 2026) Fig 1D semantic luminance-ordered 4-family palette:
# Gray (degenerate) -> Blue (small/mid scale) -> Green (ablation family) -> Orange (large optimal sets)
_STATE_FAMILY_CYCLE = [
    "#636363",  # dark charcoal (size=1)
    "#B4B4B4",  # silver gray (size=16)
    "#0D7DB3",  # deep ocean blue (32)
    "#54A1CD",  # cerulean blue (64)
    "#8EC3DD",  # sky blue (128)
    "#129653",  # deep forest green (256)
    "#63BC73",  # medium leaf green (256 masked)
    "#96D59A",  # pale mint green (256 pseudobulk)
    "#E65519",  # burnt orange-red (512)
    "#FB7D24",  # vibrant tangerine (768)
    "#FCA876",  # soft peach-orange (1024)
]


def _fmt_sci_mathtext(v: float) -> str:
    """Format positive number cleanly as e.g. 1.46×10¹ (zero dangling Matplotlib offset text)."""
    if v <= 0:
        return "0"
    exp = int(math.floor(math.log10(abs(v))))
    mant = v / (10.0 ** exp)
    if abs(mant - round(mant, 1)) < 1e-3:
        m_str = f"{mant:.1f}"
    else:
        m_str = f"{mant:.2f}"
    return rf"${m_str}{{\times}}10^{{{exp}}}$"


def render_broken_axis_scaling_law(
    data_path: str | Path,
    out_prefix: str | Path,
    *,
    config_path: str | Path | None = None,
    mode: str = "paper",
    profile: str = "semantic",
    transparent: bool = False,
    title: str | None = None,
    panel_tag: str | None = None,
    subtitle: str | None = None,
    dpi: int = 300,
) -> dict:
    spec = apply_danqing_theme(mode, profile=profile)
    pal = get_profile_palette(profile)
    df, cfg = load_table_and_config(data_path, config_path)
    is_editorial = str(profile).lower() in ("nature", "cell")

    c_series = resolve_column(df, cfg, "series", ["series", "model", "cell_set_size", "group"])
    c_x = resolve_column(df, cfg, "x", ["x", "flops", "compute", "step", "n_cells"])
    c_y = resolve_column(df, cfg, "y", ["y", "loss", "val_loss", "error", "metric"])
    c_band = resolve_column(df, cfg, "y_band", ["y_band", "panel_band", "axis_band"], required=False)

    work = df.copy()
    work[c_x] = pd.to_numeric(work[c_x], errors="coerce")
    work[c_y] = pd.to_numeric(work[c_y], errors="coerce")
    work = work.dropna(subset=[c_series, c_x, c_y]).reset_index(drop=True)
    work = work[(work[c_x] > 0) & (work[c_y] > 0)].copy()

    # Determine upper outlier band vs main lower convergence panel
    if c_band:
        upper_mask = work[c_band].astype(str).str.lower().isin({"top", "upper", "outlier", "high"})
    else:
        split_thresh = float(cfg.get("break_y_threshold", float(work[c_y].quantile(0.88)) * 3.0))
        upper_mask = work[c_y] >= split_thresh
        if not upper_mask.any() or upper_mask.all():
            max_y, med_y = float(work[c_y].max()), float(work[c_y].median())
            upper_mask = work[c_y] >= (med_y * 4.0) if max_y > med_y * 4.0 else pd.Series(False, index=work.index)

    has_break = bool(upper_mask.any() and (~upper_mask).any())

    # Exact physical-mm layout matching State (Cell 2026) Fig 1D crisp proportions!
    left_mm = 25.5
    plot_w_mm = 84.0
    right_leg_mm = 38.5
    top_mm = 10.5
    bot_mm = 13.5
    plot_h_mm = 57.0
    gap_mm = 2.0 if has_break else 0.0
    top_h_mm = 8.4 if has_break else 0.0
    bot_h_mm = plot_h_mm - top_h_mm - gap_mm

    total_w_mm = left_mm + plot_w_mm + right_leg_mm
    total_h_mm = top_mm + plot_h_mm + bot_mm

    default_size = mm_to_in(total_w_mm, total_h_mm) if mode == "paper" else (10.0, 5.625)
    figsize = parse_aspect(cfg.get("aspect", {}).get(mode, ""), default_size)
    fig = plt.figure(figsize=figsize, dpi=dpi)

    eff_title = title if title is not None else cfg.get("title")
    subtitle_suppressed = bool(mode == "paper" and (subtitle or cfg.get("subtitle")))

    x0_f = left_mm / total_w_mm
    pw_f = plot_w_mm / total_w_mm
    y_bot_f = bot_mm / total_h_mm
    h_bot_f = bot_h_mm / total_h_mm

    if has_break:
        y_top_f = (bot_mm + bot_h_mm + gap_mm) / total_h_mm
        h_top_f = top_h_mm / total_h_mm
        ax_top = fig.add_axes([x0_f, y_top_f, pw_f, h_top_f])
        ax_bot = fig.add_axes([x0_f, y_bot_f, pw_f, h_bot_f], sharex=ax_top)
        axes_list = [ax_top, ax_bot]
    else:
        ax_top = None
        ax_bot = fig.add_axes([x0_f, y_bot_f, pw_f, h_bot_f])
        axes_list = [ax_bot]

    if eff_title:
        fig.text(
            x0_f - 0.04,
            0.962,
            str(eff_title).strip(),
            fontsize=max(8.4, min(spec["title"], 9.1)),
            fontweight="normal" if is_editorial else "bold",
            color=spec["ink"],
            ha="left",
            va="top",
        )
    if panel_tag or cfg.get("panel_tag"):
        fig.text(
            0.018, 0.965, str(panel_tag or cfg.get("panel_tag")),
            fontsize=spec["panel_tag"], fontweight="bold", color="#000000", ha="left", va="top",
        )

    series_order = list(dict.fromkeys(work[c_series].astype(str).tolist()))
    custom_colors = cfg.get("series_colors") or {}
    cyc = _STATE_FAMILY_CYCLE if is_editorial else list(get_profile_cycle(profile)) + _STATE_FAMILY_CYCLE
    color_map = {s: str(custom_colors.get(s) or cyc[i % len(cyc)]) for i, s in enumerate(series_order)}
    ref_line_y = cfg.get("reference_band_y")
    ref_line_lbl = str(cfg.get("reference_band_label") or "Reference baseline")

    # Plot series in exact legend order; capture handles explicitly for ordered unified legend
    ordered_handles = []
    ordered_labels = []
    for s in series_order:
        sub = work[work[c_series].astype(str) == s].sort_values(c_x)
        col = color_map[s]
        n_pts = len(sub)
        ms_val = 2.4 if n_pts >= 35 else 3.0
        lw_val = 1.15
        if has_break and ax_top is not None and bool(upper_mask.loc[sub.index].all()):
            (ln,) = ax_top.plot(
                sub[c_x], sub[c_y], color=col, lw=lw_val,
                marker="o", ms=ms_val, markeredgewidth=0.0, label=s, zorder=3,
            )
        else:
            (ln,) = ax_bot.plot(
                sub[c_x], sub[c_y], color=col, lw=lw_val,
                marker="o", ms=ms_val, markeredgewidth=0.0, label=s, zorder=3,
            )
        ordered_handles.append(ln)
        ordered_labels.append(wrap_label(s, max_chars=18, max_lines=2))

    if ref_line_y is not None:
        ref_ln = ax_bot.axhline(float(ref_line_y), color=pal["accent_1"], lw=2.4, alpha=0.75, label=ref_line_lbl, zorder=2)
        ordered_handles.append(ref_ln)
        ordered_labels.append(wrap_label(ref_line_lbl, max_chars=18, max_lines=2))

    tick_fs = max(6.8, min(spec["tick"], 7.6))
    ax_title_fs = max(7.4, min(spec["axis_title"], 8.2))

    xmin = float(work[c_x].min())
    xmax = float(work[c_x].max())
    x_lo = xmin * 0.92
    x_hi = max(xmax * 1.45, 10.0 ** math.ceil(math.log10(xmax)))

    for ax in axes_list:
        ax.set_xscale("log")
        ax.set_xlim(x_lo, x_hi)
        ax.grid(True, which="major", linestyle="--", linewidth=0.50, color="#C7CDD6", alpha=0.90, zorder=0)
        ax.grid(True, which="minor", linestyle="--", linewidth=0.35, color="#D8DDE4", alpha=0.80, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", which="major", colors=spec["ink"], labelsize=tick_fs, length=2.5, width=0.60, pad=2.5)
        ax.tick_params(axis="both", which="minor", colors=spec["ink"], length=1.4, width=0.45)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#222222")
            sp.set_linewidth(0.65)

    ax_bot.set_yscale("log")
    b_vals = work.loc[~upper_mask, c_y] if has_break else work[c_y]
    b_lo = float(b_vals.min()) * 0.92
    b_hi = max(float(b_vals.max()) * 1.65, 1.45)
    ax_bot.set_ylim(b_lo, b_hi)
    ax_bot.xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=6))
    ax_bot.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=24))
    ax_bot.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=5))
    ax_bot.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=24))
    ax_bot.yaxis.set_minor_formatter(mticker.NullFormatter())

    if has_break and ax_top is not None:
        u_vals = work.loc[upper_mask, c_y]
        u_med = float(u_vals.median())
        u_span = max(float(u_vals.max()) - float(u_vals.min()), u_med * 0.055)
        # Choose 3 ultra-clean round ticks around upper band (e.g. 1.42x10^1, 1.46x10^1, 1.5x10^1)
        exp_u = int(math.floor(math.log10(u_med)))
        scale_u = 10.0 ** exp_u
        m_hi = math.ceil((float(u_vals.max()) / scale_u) * 20.0) / 20.0
        step_m = 0.04 if (u_span / scale_u) <= 0.12 else round(max(0.05, (u_span / scale_u) / 1.8), 2)
        u_ticks = [round((m_hi - 2 * step_m) * scale_u, 6), round((m_hi - step_m) * scale_u, 6), round(m_hi * scale_u, 6)]
        ax_top.set_ylim(u_ticks[0] - 0.12 * step_m * scale_u, u_ticks[-1] + 0.12 * step_m * scale_u)
        ax_top.set_yticks(u_ticks)
        ax_top.set_yticklabels([_fmt_sci_mathtext(v) for v in u_ticks], fontsize=tick_fs, color=spec["ink"])
        ax_top.yaxis.get_offset_text().set_visible(False)
        ax_top.yaxis.set_minor_locator(mticker.NullLocator())

        # Crisp light-gray facing break seam borders matching State Fig 1D!
        ax_top.spines["bottom"].set_edgecolor("#C7CDD6")
        ax_top.spines["bottom"].set_linewidth(0.60)
        ax_bot.spines["top"].set_edgecolor("#C7CDD6")
        ax_bot.spines["top"].set_linewidth(0.60)
        ax_top.tick_params(axis="x", which="both", bottom=True, top=False, labelbottom=False, length=1.6, width=0.45, color="#555555")
        ax_bot.tick_params(axis="x", which="both", top=False)

        # Diagonal 45-degree black // break slashes strictly on left & right spines (physical pt-calibrated!)
        dx_f = 0.0085
        dy_top = dx_f * (plot_w_mm / top_h_mm)
        dy_bot = dx_f * (plot_w_mm / bot_h_mm)
        kw_t = dict(transform=ax_top.transAxes, color="#141414", clip_on=False, lw=0.90, zorder=10)
        ax_top.plot((-dx_f, +dx_f), (-dy_top, +dy_top), **kw_t)
        ax_top.plot((1.0 - dx_f, 1.0 + dx_f), (-dy_top, +dy_top), **kw_t)
        kw_b = dict(transform=ax_bot.transAxes, color="#141414", clip_on=False, lw=0.90, zorder=10)
        ax_bot.plot((-dx_f, +dx_f), (1.0 - dy_bot, 1.0 + dy_bot), **kw_b)
        ax_bot.plot((1.0 - dx_f, 1.0 + dx_f), (1.0 - dy_bot, 1.0 + dy_bot), **kw_b)

    ax_bot.set_xlabel(humanize_label(cfg.get("xlabel", "Cumulative FLOPs")), fontsize=ax_title_fs, color=spec["ink"], labelpad=4.0)
    y_center_f = (bot_mm + plot_h_mm * 0.5) / total_h_mm
    fig.text(
        0.042, y_center_f,
        humanize_label(cfg.get("ylabel", "Validation loss")),
        rotation=90, va="center", ha="center",
        fontsize=ax_title_fs, color=spec["ink"],
    )

    leg_title = humanize_label(cfg.get("legend_title", "Series"))
    leg_fs = max(6.8, min(spec["legend"], 7.5))
    leg = fig.legend(
        ordered_handles, ordered_labels,
        title=leg_title,
        loc="upper left",
        bbox_to_anchor=(x0_f + pw_f + 0.018, (bot_mm + plot_h_mm) / total_h_mm + 0.015),
        frameon=False,
        fontsize=leg_fs,
        title_fontsize=ax_title_fs,
        handlelength=1.55,
        handletextpad=0.55,
        labelspacing=0.38,
        borderaxespad=0.0,
    )
    if leg._legend_box is not None:
        leg._legend_box.align = "left"

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="broken_axis_scaling_law",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"series": c_series, "x": c_x, "y": c_y, "y_band": c_band},
        n_rows=len(work),
        semantic_colors_used=["down_highlight", "up_highlight", "accent_1", "accent_2"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"profile": profile, "has_broken_y_axis": has_break, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "broken_axis_scaling_law",
        "Log-log scaling law with crisp broken-y-axis isolating degenerate baselines (Cell 2026 P10 State Fig 1D).",
    )
    ns = parser.parse_args()
    render_broken_axis_scaling_law(
        ns.data, ns.out_prefix, config_path=ns.config, mode=ns.mode, profile=ns.profile,
        transparent=ns.transparent, title=ns.title, panel_tag=ns.panel_tag, subtitle=ns.subtitle, dpi=ns.dpi,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
