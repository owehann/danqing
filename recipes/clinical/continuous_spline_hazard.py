#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: Cutpoint-Free Continuous Spline Hazard (`continuous_spline_hazard`).

NEJM / Nature Medicine dose-response hazard curve eliminating arbitrary cutpoint p-hacking:
Top panel: continuous hazard ratio spline + 95% CI ribbon + HR=1.0 reference + exact P annotation.
Bottom panel (sharex): aligned biomarker density distribution + observed event rug ticks.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
    export_recipe_outputs,
    format_pvalue,
    format_sci_pvalue,
    get_profile_palette,
    humanize_label,
    load_table_and_config,
    mm_to_in,
    parse_aspect,
    resolve_column,
    set_figure_titles,
)


def render_continuous_spline_hazard(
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
    df, cfg = load_table_and_config(data_path, config_path)
    pal = get_profile_palette(profile)
    is_editorial = str(profile).lower() in ("nature", "cell")

    c_x = resolve_column(df, cfg, "biomarker", ["biomarker", "x", "score", "exposure"])
    c_hr = resolve_column(df, cfg, "hr", ["hr", "hazard_ratio", "estimate"])
    c_lo = resolve_column(df, cfg, "ci_low", ["ci_low", "lower", "hr_low"])
    c_hi = resolve_column(df, cfg, "ci_high", ["ci_high", "upper", "hr_high"])
    c_dens = resolve_column(df, cfg, "density", ["density", "freq"], required=False)
    c_ev = resolve_column(df, cfg, "event_flag", ["event_flag", "event"], required=False)
    c_po = resolve_column(df, cfg, "p_overall", ["p_overall", "pval"], required=False)
    c_pn = resolve_column(df, cfg, "p_nonlinear", ["p_nonlinear"], required=False)

    work = df.dropna(subset=[c_x, c_hr, c_lo, c_hi]).copy()
    for col in (c_x, c_hr, c_lo, c_hi):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=[c_x, c_hr, c_lo, c_hi]).sort_values(c_x).reset_index(drop=True)

    xv = work[c_x].to_numpy(dtype=float)
    hr = np.clip(work[c_hr].to_numpy(dtype=float), 1e-3, None)
    lo = np.clip(work[c_lo].to_numpy(dtype=float), 1e-3, None)
    hi = np.clip(work[c_hi].to_numpy(dtype=float), 1e-3, None)

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(92.0, 68.0)
    else:
        default_size = (7.2, 5.0) if mode == "paper" else (10.0, 5.625)
    figsize = parse_aspect(cfg.get("aspect", {}).get(mode, ""), default_size)
    fig = plt.figure(figsize=figsize, dpi=dpi)

    eff_title = None if (is_editorial and mode == "paper" and not title) else (title or cfg.get("title"))
    top_margin, subtitle_suppressed = set_figure_titles(
        fig,
        mode,
        title=eff_title,
        subtitle=subtitle or cfg.get("subtitle"),
        spec=spec,
        panel_tag=panel_tag or cfg.get("panel_tag"),
    )
    gs = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[3.2, 1.0],
        hspace=0.14,
        left=0.16 if is_editorial else (0.14 if mode == "paper" else 0.12),
        right=0.96,
        bottom=0.15 if mode == "paper" else 0.16,
        top=min(top_margin - 0.04, 0.92 if (is_editorial and not eff_title) else (0.88 if mode == "paper" else 0.80)),
    )

    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)

    # Top panel: Continuous HR curve + 95% CI ribbon (log Y scale for symmetric ratios)
    ax_top.axhline(1.0, color=pal["secondary_axis"], linestyle="--", linewidth=0.60 if is_editorial else 0.9, zorder=1)
    ax_top.fill_between(xv, lo, hi, color=pal["up_highlight"], alpha=0.20, edgecolor="none", zorder=2, label="95% CI")
    ax_top.plot(xv, hr, color=pal["up_highlight"], linewidth=1.45 if is_editorial else 2.0, zorder=3, label="Continuous hazard ratio")

    ax_top.set_yscale("log")
    y_min = max(0.15, float(np.nanmin(lo)) * 0.82)
    y_max = float(np.nanmax(hi)) * 1.18
    ax_top.set_ylim(y_min, y_max)
    cand_ticks = [t for t in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0] if y_min * 1.05 <= t <= y_max * 0.95]
    if cand_ticks:
        ax_top.set_yticks(cand_ticks)
        ax_top.set_yticklabels([f"{t:g}" for t in cand_ticks], fontsize=spec["tick"], fontweight="normal")
        ax_top.yaxis.set_minor_locator(plt.NullLocator())
    ax_top.set_ylabel(
        humanize_label(cfg.get("ylabel", "Hazard ratio (95% CI)")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )
    plt.setp(ax_top.get_xticklabels(), visible=False)
    ax_top.tick_params(axis="x", length=0)

    # Exact continuous P-value disclosure
    p_lines = []
    if c_po and work[c_po].notna().any():
        pv0 = float(work[c_po].dropna().iloc[0])
        p_lines.append(f"Overall {format_sci_pvalue(pv0, use_mathtext=is_editorial) if is_editorial else format_pvalue(pv0)}")
    if c_pn and work[c_pn].notna().any():
        pv1 = float(work[c_pn].dropna().iloc[0])
        p_lines.append(f"Non-linearity {format_sci_pvalue(pv1, use_mathtext=is_editorial) if is_editorial else format_pvalue(pv1)}")
    if p_lines:
        ax_top.text(
            0.03,
            0.94,
            "\n".join(p_lines),
            transform=ax_top.transAxes,
            ha="left",
            va="top",
            fontsize=spec["annotation"],
            color=spec["ink"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": pal["neutral_bg"], "linewidth": 0.45, "alpha": 0.92},
            zorder=5,
        )
    ax_top.legend(loc="upper right", fontsize=spec["legend"], frameon=False)

    # Bottom panel: Biomarker distribution + event rug
    if c_dens and work[c_dens].notna().any():
        dv = pd.to_numeric(work[c_dens], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        dv = np.ones_like(xv)
    ax_bot.fill_between(xv, 0.0, dv, color=pal["down_highlight"], alpha=0.28, zorder=2)
    ax_bot.plot(xv, dv, color=pal["down_highlight"], linewidth=0.80 if is_editorial else 1.0, zorder=3)
    dmax = max(float(np.nanmax(dv)), 1e-6)
    if c_ev and work[c_ev].notna().any():
        ev_mask = pd.to_numeric(work[c_ev], errors="coerce").fillna(0).to_numpy() > 0
        if np.any(ev_mask):
            ax_bot.vlines(xv[ev_mask], 0.0, dmax * 0.22, color=pal["up_highlight"], linewidth=0.70 if is_editorial else 0.9, zorder=4)
    ax_bot.set_ylim(0.0, dmax * 1.18)
    ax_bot.set_yticks([])
    ax_bot.set_ylabel("Density", fontsize=spec["annotation"], fontweight="normal" if mode == "paper" else "bold")
    ax_bot.set_xlabel(
        humanize_label(cfg.get("xlabel", "Continuous biomarker score (z-score)")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="continuous_spline_hazard",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"biomarker": c_x, "hr": c_hr, "ci_low": c_lo, "ci_high": c_hi, "density": c_dens, "event_flag": c_ev},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"cutpoint_policy": "cutpoint_free_continuous", "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "continuous_spline_hazard",
        "Cutpoint-free continuous dose-response hazard spline with 95% CI ribbon and aligned density rug.",
    )
    ns = parser.parse_args()
    render_continuous_spline_hazard(
        ns.data,
        ns.out_prefix,
        config_path=ns.config,
        mode=ns.mode,
        profile=ns.profile,
        transparent=ns.transparent,
        title=ns.title,
        panel_tag=ns.panel_tag,
        subtitle=ns.subtitle,
        dpi=ns.dpi,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
