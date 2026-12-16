#!/usr/bin/env python3
"""Danqing P1 Recipe: FC-FC Diagonal Confidence Band Scatter (`fc_fc_diagonal_band`).

Compares two log2FC contrasts (e.g. Tumor vs Peripheral Blood compartmental inversion):
L1 diagonal concordance band -> L2 dashed zero crosshairs -> L3 quadrant-colored scatter
-> L4 four corner quadrant count badges -> L5 repelled top target annotations.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
    editorial_fill_stroke,
    export_recipe_outputs,
    get_profile_palette,
    humanize_label,
    load_table_and_config,
    mm_to_in,
    parse_aspect,
    repel_labels,
    resolve_column,
    set_figure_titles,
    wrap_label,
)


def render_fc_fc_diagonal_band(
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

    c_gene = resolve_column(df, cfg, "gene", ["gene", "feature", "symbol"])
    c_fx = resolve_column(df, cfg, "fc_x", ["fc_x", "log2fc_x", "contrast_a"])
    c_fy = resolve_column(df, cfg, "fc_y", ["fc_y", "log2fc_y", "contrast_b"])

    work = df.dropna(subset=[c_gene, c_fx, c_fy]).copy()
    work[c_fx] = pd.to_numeric(work[c_fx], errors="coerce")
    work[c_fy] = pd.to_numeric(work[c_fy], errors="coerce")
    work = work.dropna(subset=[c_fx, c_fy]).reset_index(drop=True)

    band = float(cfg.get("diagonal_band", 0.6))
    fc_cut = float(cfg.get("fc_cutoff", 0.5))
    top_k = int(cfg.get("top_k", 8))

    xv = work[c_fx].to_numpy(dtype=float)
    yv = work[c_fy].to_numpy(dtype=float)
    lim = max(float(np.nanmax(np.abs(np.concatenate([xv, yv])))) if len(work) else 2.0, fc_cut * 2.0, 1.5) * 1.12

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(94.0, 82.0)
    else:
        default_size = (6.6, 5.4) if mode == "paper" else (10.0, 5.625)
    figsize = parse_aspect(cfg.get("aspect", {}).get(mode, ""), default_size)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    eff_title = None if (is_editorial and mode == "paper" and not title) else (title or cfg.get("title"))
    top_margin, subtitle_suppressed = set_figure_titles(
        fig,
        mode,
        title=eff_title,
        subtitle=subtitle or cfg.get("subtitle"),
        spec=spec,
        panel_tag=panel_tag or cfg.get("panel_tag"),
    )
    fig.subplots_adjust(
        left=0.16 if is_editorial else (0.14 if mode == "paper" else 0.12),
        right=0.95,
        bottom=0.15 if mode == "paper" else 0.16,
        top=min(top_margin - 0.04, 0.92 if (is_editorial and not eff_title) else (0.88 if mode == "paper" else 0.80)),
    )

    # L1: Diagonal confidence band
    diag_x = np.linspace(-lim, lim, 120)
    ax.fill_between(
        diag_x,
        diag_x - band,
        diag_x + band,
        color=pal["neutral_bg"],
        alpha=0.28,
        zorder=0,
    )
    ax.plot(diag_x, diag_x, color=pal["secondary_axis"], linestyle=":", linewidth=0.55 if is_editorial else 0.8, zorder=1)

    # L2: Zero crosshairs
    ax.axhline(0.0, color=pal["secondary_axis"], linestyle="--", linewidth=0.50 if is_editorial else 0.7, zorder=1)
    ax.axvline(0.0, color=pal["secondary_axis"], linestyle="--", linewidth=0.50 if is_editorial else 0.7, zorder=1)

    # L3: Quadrant-colored points
    q_up_up = (xv >= fc_cut) & (yv >= fc_cut)
    q_dn_dn = (xv <= -fc_cut) & (yv <= -fc_cut)
    q_inv_a = (xv >= fc_cut) & (yv <= -fc_cut)
    q_inv_b = (xv <= -fc_cut) & (yv >= fc_cut)
    neutral = ~(q_up_up | q_dn_dn | q_inv_a | q_inv_b)

    pt_s = (11 if is_editorial else 16) if mode == "paper" else 28
    ec_col = "#FFFFFF" if is_editorial else spec["ink"]
    ax.scatter(xv[neutral], yv[neutral], s=pt_s * 0.72, color=pal["neutral_bg"], alpha=0.45, linewidths=0, zorder=2)
    ax.scatter(xv[q_up_up], yv[q_up_up], s=pt_s, color=pal["up_highlight"], alpha=0.86, linewidths=0.35, edgecolors=ec_col, zorder=3)
    ax.scatter(xv[q_dn_dn], yv[q_dn_dn], s=pt_s, color=pal["down_highlight"], alpha=0.86, linewidths=0.35, edgecolors=ec_col, zorder=3)
    ax.scatter(xv[q_inv_a], yv[q_inv_a], s=pt_s, color=pal["accent_1"], alpha=0.88, linewidths=0.35, edgecolors=ec_col, zorder=3)
    ax.scatter(xv[q_inv_b], yv[q_inv_b], s=pt_s, color=pal["accent_3"], alpha=0.88, linewidths=0.35, edgecolors=ec_col, zorder=3)

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim * 1.15, lim * 1.22)

    # L4: Four corner quadrant counts (frameless editorial typography in Nature/Cell; crisp pills in semantic)
    in_bounds = (np.abs(xv) <= lim) & (np.abs(yv) <= lim * 1.15)
    badges = [
        (0.97, 0.96, "right", "top", f"Concordant up (n = {int((q_up_up & in_bounds).sum())})", pal["up_highlight"]),
        (0.03, 0.04, "left", "bottom", f"Concordant down (n = {int((q_dn_dn & in_bounds).sum())})", pal["down_highlight"]),
        (0.97, 0.04, "right", "bottom", f"Inverted +/- (n = {int((q_inv_a & in_bounds).sum())})", pal["accent_1"]),
        (0.03, 0.96, "left", "top", f"Inverted -/+ (n = {int((q_inv_b & in_bounds).sum())})", pal["accent_3"]),
    ]
    for bx, by, ha, va, btxt, bcol in badges:
        bfill, bstroke = editorial_fill_stroke(bcol, style="wash" if is_editorial else "solid")
        if is_editorial:
            ax.text(
                bx,
                by,
                btxt,
                transform=ax.transAxes,
                ha=ha,
                va=va,
                fontsize=max(7.0, spec["annotation"]),
                fontweight="normal",
                color=bstroke,
                zorder=7,
            )
        else:
            ax.text(
                bx,
                by,
                btxt,
                transform=ax.transAxes,
                ha=ha,
                va=va,
                fontsize=spec["annotation"],
                color="#FFFFFF",
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": bcol,
                    "edgecolor": "none",
                    "linewidth": 0.0,
                    "alpha": 0.92,
                },
                zorder=7,
            )

    # L5: Repelled top discordant / extreme targets (keep clear of corner quadrant badges)
    work["_score"] = np.hypot(xv, yv) + 0.6 * np.abs(xv - yv)
    in_safe_zone = (np.abs(yv) < lim * 0.72) & (np.abs(xv) < lim * 0.90)
    cand_df = work.loc[(~neutral) & in_safe_zone]
    if len(cand_df) < 3:
        cand_df = work.loc[~neutral]
    top_df = cand_df.sort_values("_score", ascending=False).drop_duplicates(subset=[c_gene]).head(min(top_k, 6))
    items = [
        {
            "x": float(r[c_fx]),
            "y": float(r[c_fy]),
            "text": wrap_label(r[c_gene], max_chars=18, max_lines=1),
        }
        for _, r in top_df.iterrows()
    ]
    repel_labels(ax, items, fontsize=spec["annotation"], color=spec["ink"])

    ax.set_xlabel(
        humanize_label(cfg.get("xlabel", "Contrast A (log2 fold change)")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )
    ax.set_ylabel(
        humanize_label(cfg.get("ylabel", "Contrast B (log2 fold change)")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="fc_fc_diagonal_band",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"gene": c_gene, "fc_x": c_fx, "fc_y": c_fy},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_3", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "fc_fc_diagonal_band",
        "FC-FC scatter plot with diagonal concordance band, quadrant count badges, and repelled labels.",
    )
    ns = parser.parse_args()
    render_fc_fc_diagonal_band(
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
