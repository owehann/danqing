#!/usr/bin/env python3
"""Danqing P1 Recipe: Faceted Bubble Correlation Matrix (`faceted_bubble_corr`).

Displays pathway-by-cohort associations across facets:
circle area encodes -log10(P), fill encodes Spearman rho (diverging semantic palette),
thin ink outline, in-bubble stars for significant terms, and 45-degree rotated X labels.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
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


def render_faceted_bubble_corr(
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

    c_facet = resolve_column(df, cfg, "facet", ["facet", "cohort_group", "panel"])
    c_row = resolve_column(df, cfg, "row_var", ["row_var", "pathway", "feature"])
    c_col = resolve_column(df, cfg, "col_var", ["col_var", "cohort", "condition"])
    c_rho = resolve_column(df, cfg, "rho", ["rho", "corr", "r", "effect"])
    c_p = resolve_column(df, cfg, "pval", ["fdr", "padj", "pval"])

    work = df.dropna(subset=[c_facet, c_row, c_col, c_rho]).copy()
    work[c_rho] = pd.to_numeric(work[c_rho], errors="coerce")
    work[c_p] = pd.to_numeric(work[c_p], errors="coerce").fillna(1.0)
    work = work.dropna(subset=[c_rho]).reset_index(drop=True)

    facets = list(dict.fromkeys(work[c_facet].astype(str).tolist()))
    rows = list(dict.fromkeys(work[c_row].astype(str).tolist()))
    r_to_y = {r: i for i, r in enumerate(rows)}
    n_r = len(rows)

    col_counts = [max(1, work.loc[work[c_facet].astype(str) == f, c_col].nunique()) for f in facets]
    widths = [float(c) for c in col_counts] + [0.35]

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(132.0, 78.0)
    else:
        default_size = (8.4, 5.2) if mode == "paper" else (10.0, 5.625)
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
        1,
        len(facets) + 1,
        figure=fig,
        width_ratios=widths,
        wspace=0.14,
        left=0.28 if is_editorial else (0.25 if mode == "paper" else 0.28),
        right=0.90 if is_editorial else 0.91,
        bottom=0.25 if mode == "paper" else 0.24,
        top=min(top_margin - 0.05, 0.89 if (is_editorial and not eff_title) else (0.85 if mode == "paper" else 0.78)),
    )

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "danqing_corr_div",
        [pal["down_highlight"], "#FFFFFF", pal["up_highlight"]],
    )
    cbar_lbl_raw = str(cfg.get("cbar_label", "Spearman r"))
    is_corr_metric = (
        c_rho.lower() in ("r", "rho", "corr", "correlation", "spearman_r", "pearson_r")
        or "corr" in c_rho.lower()
        or "rho" in c_rho.lower()
        or any(tok in cbar_lbl_raw.lower() for tok in ("spearman", "pearson", "corr", " r"))
    )
    if is_corr_metric:
        work[c_rho] = work[c_rho].clip(-1.0, 1.0)
    r_lim = max(float(np.nanmax(np.abs(work[c_rho].to_numpy(dtype=float)))) if len(work) else 1.0, 0.25)
    if is_corr_metric:
        r_lim = min(1.0, r_lim)
    norm = mcolors.TwoSlopeNorm(vmin=-r_lim, vcenter=0.0, vmax=r_lim)
    max_nlp = max(float(np.nanmax(-np.log10(np.clip(work[c_p].to_numpy(dtype=float), 1e-12, 1.0)))), 1.5)

    axes = []
    last_sc = None
    for f_idx, f_name in enumerate(facets):
        ax = fig.add_subplot(gs[0, f_idx], sharey=axes[0] if axes else None)
        axes.append(ax)
        sub = work[work[c_facet].astype(str) == f_name]
        cols = list(dict.fromkeys(sub[c_col].astype(str).tolist()))
        c_to_x = {c: i for i, c in enumerate(cols)}

        for ri in range(n_r):
            ax.axhline(ri, color=pal["zebra_band"], linewidth=0.55 if is_editorial else 0.7, zorder=0)
        for ci in range(len(cols)):
            ax.axvline(ci, color=pal["zebra_band"], linewidth=0.55 if is_editorial else 0.7, zorder=0)

        xs = [c_to_x[str(c)] for c in sub[c_col]]
        ys = [r_to_y[str(r)] for r in sub[c_row]]
        pvals = np.clip(sub[c_p].to_numpy(dtype=float), 1e-12, 1.0)
        nlps = -np.log10(pvals)
        sizes = (30.0 + 150.0 * (nlps / max_nlp)) * (0.76 if is_editorial else (0.88 if mode == "paper" else 1.15))
        min_sig_sz = 62.0 if mode == "paper" else 96.0
        sizes = np.where(pvals < 0.05, np.maximum(sizes, min_sig_sz), sizes)
        rhos = sub[c_rho].to_numpy(dtype=float)

        last_sc = ax.scatter(
            xs,
            ys,
            s=sizes,
            c=rhos,
            cmap=cmap,
            norm=norm,
            edgecolors=spec["ink"],
            linewidths=0.42 if is_editorial else 0.5,
            zorder=3,
        )
        for x_i, y_i, rv, pv in zip(xs, ys, rhos, pvals):
            st = p_to_stars(pv)
            if st:
                scol = "#FFFFFF" if abs(rv) > 0.58 * r_lim else spec["ink"]
                ax.text(x_i, y_i - 0.02, st, ha="center", va="center", fontsize=max(7.0, spec["annotation"] - 0.3), color=scol, zorder=5)

        ax.set_xlim(-0.55, len(cols) - 0.45)
        ax.set_ylim(n_r - 0.5, -0.5)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(
            [wrap_label(c, max_chars=14, max_lines=1) for c in cols],
            rotation=42,
            ha="right",
            fontsize=spec["tick"],
        )
        ax.set_title(
            wrap_label(f_name, max_chars=18, max_lines=1),
            fontsize=spec["axis_title"],
            fontweight="normal" if (mode == "paper" and is_editorial) else "bold",
            pad=5,
        )
        if f_idx == 0:
            ax.set_yticks(range(n_r))
            ax.set_yticklabels([wrap_label(r, max_chars=24, max_lines=2) for r in rows], fontsize=spec["tick"])
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis="y", length=0)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(pal["secondary_axis"])
            sp.set_linewidth(0.45 if is_editorial else 0.5)

    cax = fig.add_subplot(gs[0, -1])
    if last_sc is not None:
        cb = fig.colorbar(last_sc, cax=cax)
        cb.set_label(
            humanize_label(cfg.get("cbar_label", "Spearman r")),
            fontsize=spec["legend"],
            fontweight="normal" if mode == "paper" else "bold",
        )
        cb.ax.tick_params(labelsize=spec["tick"])
        cb.outline.set_linewidth(0.45 if is_editorial else 0.6)

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="faceted_bubble_corr",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"facet": c_facet, "row_var": c_row, "col_var": c_col, "rho": c_rho, "pval": c_p},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_facets": len(facets), "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "faceted_bubble_corr",
        "Faceted bubble correlation matrix mapping size to -log10(P) and color to Spearman rho.",
    )
    ns = parser.parse_args()
    render_faceted_bubble_corr(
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
