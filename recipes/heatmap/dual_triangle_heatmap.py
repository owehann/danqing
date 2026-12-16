#!/usr/bin/env python3
"""Danqing P0 Recipe: Dual-Triangle Orthogonal Heatmap (`dual_triangle_heatmap`).

Splits a symmetric square matrix along the main diagonal:
L1 upper-left triangle (diverging scale) -> L2 lower-right triangle (orthogonal sequential scale)
-> L3 crisp gridlines -> L4 in-cell significance stars -> L5 stacked dual right-hand colorbars.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
    export_recipe_outputs,
    get_profile_palette,
    humanize_label,
    load_table_and_config,
    mm_to_in,
    p_to_stars,
    parse_aspect,
    resolve_column,
    set_figure_titles,
    wrap_label,
)


def render_dual_triangle_heatmap(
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

    c_row = resolve_column(df, cfg, "row_var", ["row_var", "var1", "row", "feature_a"])
    c_col = resolve_column(df, cfg, "col_var", ["col_var", "var2", "col", "feature_b"])
    c_up = resolve_column(df, cfg, "upper_val", ["upper_val", "rho", "metric_a"])
    c_lo = resolve_column(df, cfg, "lower_val", ["lower_val", "neg_log10_p", "metric_b"])
    c_pup = resolve_column(df, cfg, "upper_pval", ["upper_pval", "pval_a", "pval"], required=False)
    c_plo = resolve_column(df, cfg, "lower_pval", ["lower_pval", "pval_b"], required=False)

    vars_order = list(dict.fromkeys(df[c_row].astype(str).tolist() + df[c_col].astype(str).tolist()))
    n = len(vars_order)
    v_idx = {v: i for i, v in enumerate(vars_order)}

    upper_mat = np.full((n, n), np.nan, dtype=float)
    lower_mat = np.full((n, n), np.nan, dtype=float)
    upper_p = np.full((n, n), np.nan, dtype=float)
    lower_p = np.full((n, n), np.nan, dtype=float)

    for _, row in df.iterrows():
        i = v_idx[str(row[c_row])]
        j = v_idx[str(row[c_col])]
        uv = pd.to_numeric(row[c_up], errors="coerce")
        lv = pd.to_numeric(row[c_lo], errors="coerce")
        upper_mat[i, j] = uv
        lower_mat[i, j] = lv
        if c_pup:
            upper_p[i, j] = pd.to_numeric(row[c_pup], errors="coerce")
        if c_plo:
            lower_p[i, j] = pd.to_numeric(row[c_plo], errors="coerce")

    # Build harmonious orthogonal colormaps (editorial slate-indigo sequential avoids muddy green-brown clash)
    cmap_up = mcolors.LinearSegmentedColormap.from_list(
        "danqing_diverging",
        [pal["down_highlight"], "#FFFFFF", pal["up_highlight"]],
    )
    cmap_lo = mcolors.LinearSegmentedColormap.from_list(
        "danqing_sequential",
        ["#F8FAFC", "#C9CBE0", "#5C5B8F"] if is_editorial else ["#F8FAFC", pal["accent_2"], pal["accent_1"]],
    )

    up_vals = upper_mat[np.triu_indices(n, k=1)]
    lo_vals = lower_mat[np.tril_indices(n, k=-1)]
    up_lim = max(float(np.nanmax(np.abs(up_vals))) if np.any(np.isfinite(up_vals)) else 1.0, 0.2)
    lo_min = float(np.nanmin(lo_vals)) if np.any(np.isfinite(lo_vals)) else 0.0
    lo_max = float(np.nanmax(lo_vals)) if np.any(np.isfinite(lo_vals)) else 1.0
    if lo_max <= lo_min:
        lo_max = lo_min + 1.0

    norm_up = mcolors.TwoSlopeNorm(vmin=-up_lim, vcenter=0.0, vmax=up_lim)
    norm_lo = mcolors.Normalize(vmin=lo_min, vmax=lo_max)

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(106.0, 86.0)
    else:
        default_size = (7.6, 6.0) if mode == "paper" else (10.0, 5.625)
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
        2,
        figure=fig,
        width_ratios=[1.0, 0.06],
        height_ratios=[1.0, 1.0],
        wspace=0.14,
        hspace=0.28,
        left=0.26 if is_editorial else (0.24 if mode == "paper" else 0.27),
        right=0.84 if is_editorial else 0.86,
        bottom=0.22 if mode == "paper" else 0.22,
        top=min(top_margin - 0.04, 0.92 if (is_editorial and not eff_title) else (0.88 if mode == "paper" else 0.80)),
    )

    ax = fig.add_subplot(gs[:, 0])
    cax_up = fig.add_subplot(gs[0, 1])
    cax_lo = fig.add_subplot(gs[1, 1])

    # Render each cell as crisp vector rectangle for lossless SVG/PDF recoloring
    for i in range(n):
        for j in range(n):
            if i == j:
                ax.add_patch(
                    mpatches.Rectangle(
                        (j - 0.5, i - 0.5),
                        1.0,
                        1.0,
                        facecolor=pal["zebra_band"],
                        edgecolor="#FFFFFF",
                        linewidth=0.6 if is_editorial else 0.9,
                        zorder=2,
                    )
                )
            elif i < j:
                val = upper_mat[i, j]
                col = cmap_up(norm_up(val)) if np.isfinite(val) else pal["neutral_bg"]
                ax.add_patch(
                    mpatches.Rectangle(
                        (j - 0.5, i - 0.5),
                        1.0,
                        1.0,
                        facecolor=col,
                        edgecolor="#FFFFFF",
                        linewidth=0.6 if is_editorial else 0.9,
                        zorder=2,
                    )
                )
                stars = p_to_stars(upper_p[i, j])
                if stars:
                    star_col = "#FFFFFF" if (np.isfinite(val) and abs(val) > 0.62 * up_lim) else spec["ink"]
                    ax.text(j, i, stars, ha="center", va="center", fontsize=spec["annotation"], color=star_col, zorder=4)
            else:
                val = lower_mat[i, j]
                col = cmap_lo(norm_lo(val)) if np.isfinite(val) else pal["neutral_bg"]
                ax.add_patch(
                    mpatches.Rectangle(
                        (j - 0.5, i - 0.5),
                        1.0,
                        1.0,
                        facecolor=col,
                        edgecolor="#FFFFFF",
                        linewidth=0.6 if is_editorial else 0.9,
                        zorder=2,
                    )
                )
                stars = p_to_stars(lower_p[i, j])
                if stars:
                    frac = (val - lo_min) / max(lo_max - lo_min, 1e-6) if np.isfinite(val) else 0.0
                    star_col = "#FFFFFF" if frac > 0.72 else spec["ink"]
                    ax.text(j, i, stars, ha="center", va="center", fontsize=spec["annotation"], color=star_col, zorder=4)

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    x_labels = [wrap_label(v, max_chars=22, max_lines=1) for v in vars_order]
    y_labels = [wrap_label(v, max_chars=22, max_lines=2) for v in vars_order]
    ax.set_xticklabels(x_labels, rotation=38, ha="right", fontsize=spec["tick"])
    ax.set_yticklabels(y_labels, fontsize=spec["tick"])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(pal["secondary_axis"])
        sp.set_linewidth(0.45 if is_editorial else 0.5)

    sm_up = plt.cm.ScalarMappable(cmap=cmap_up, norm=norm_up)
    sm_up.set_array([])
    cb_up = fig.colorbar(sm_up, cax=cax_up)
    cb_up.set_label(
        humanize_label(cfg.get("upper_label", "Upper: Spearman r")),
        fontsize=spec["legend"],
        fontweight="normal" if mode == "paper" else "bold",
    )
    cb_up.ax.tick_params(labelsize=spec["tick"])
    cb_up.outline.set_linewidth(0.45 if is_editorial else 0.6)

    sm_lo = plt.cm.ScalarMappable(cmap=cmap_lo, norm=norm_lo)
    sm_lo.set_array([])
    cb_lo = fig.colorbar(sm_lo, cax=cax_lo)
    cb_lo.set_label(
        humanize_label(cfg.get("lower_label", "Lower: -log10(P)")),
        fontsize=spec["legend"],
        fontweight="normal" if mode == "paper" else "bold",
    )
    cb_lo.ax.tick_params(labelsize=spec["tick"])
    cb_lo.outline.set_linewidth(0.45 if is_editorial else 0.6)

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="dual_triangle_heatmap",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={
            "row_var": c_row,
            "col_var": c_col,
            "upper_val": c_up,
            "lower_val": c_lo,
            "upper_pval": c_pup,
            "lower_pval": c_plo,
        },
        n_rows=len(df),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_variables": n, "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "dual_triangle_heatmap",
        "Dual-triangle orthogonal color-scale heatmap with stacked independent colorbars.",
    )
    ns = parser.parse_args()
    render_dual_triangle_heatmap(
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
