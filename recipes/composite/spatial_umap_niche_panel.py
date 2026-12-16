#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: Spatial / UMAP Niche Embedding + Ranked Abundance Strip (`spatial_umap_niche_panel`).

Nature / Cell single-cell & spatial transcriptomics plate:
Left track (66%): High-density spatial/UMAP embedding (auto-rasterized >2,000 pts to preserve lean PDF)
+ crisp vector 2D KDE contour hulls + repelled direct cluster labels + clean physical scale bar;
Right track (34%): Aligned horizontal niche proportion or mean-score bar/lollipop strip with direct values.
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
from scipy import stats

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
    editorial_fill_stroke,
    export_recipe_outputs,
    get_profile_cycle,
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


def render_spatial_umap_niche_panel(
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
    cycle = get_profile_cycle(profile)
    is_editorial = str(profile).lower() in ("nature", "cell")

    c_x = resolve_column(df, cfg, "x", ["x", "umap_1", "spatial_x", "x_um"])
    c_y = resolve_column(df, cfg, "y", ["y", "umap_2", "spatial_y", "y_um"])
    c_cl = resolve_column(df, cfg, "cluster", ["cluster", "niche", "cell_type", "domain"])
    c_sc = resolve_column(df, cfg, "score", ["score", "signature", "enrichment"], required=False)

    work = df.dropna(subset=[c_x, c_y, c_cl]).copy()
    work[c_x] = pd.to_numeric(work[c_x], errors="coerce")
    work[c_y] = pd.to_numeric(work[c_y], errors="coerce")
    work = work.dropna(subset=[c_x, c_y]).reset_index(drop=True)

    counts = work[c_cl].astype(str).value_counts()
    clusters = counts.index.tolist()
    n_cl = len(clusters)
    cl_colors = {c: cycle[i % len(cycle)] for i, c in enumerate(clusters)}

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(146.0, 74.0)
    else:
        default_size = (8.4, 4.8) if mode == "paper" else (10.0, 5.625)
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
        2,
        figure=fig,
        width_ratios=[1.48, 0.92],
        wspace=0.58 if mode == "paper" else 0.66,
        left=0.04,
        right=0.96,
        bottom=0.14 if mode == "paper" else 0.16,
        top=min(top_margin - 0.04, 0.91 if (is_editorial and not eff_title) else (0.87 if mode == "paper" else 0.78)),
    )
    ax_emb = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])

    xv = work[c_x].to_numpy(dtype=float)
    yv = work[c_y].to_numpy(dtype=float)
    x_span = max(float(np.nanmax(xv) - np.nanmin(xv)), 1e-6)
    y_span = max(float(np.nanmax(yv) - np.nanmin(yv)), 1e-6)
    raster_pts = len(work) > 2000
    pt_s = (5.0 if len(work) > 800 else 10.0) if mode == "paper" else (10.0 if len(work) > 800 else 18.0)

    label_items: list[dict] = []
    for cl in clusters:
        sub = work[work[c_cl].astype(str) == cl]
        sx = sub[c_x].to_numpy(dtype=float)
        sy = sub[c_y].to_numpy(dtype=float)
        col = cl_colors[cl]
        fill_col, stroke_col = editorial_fill_stroke(col, style="wash" if is_editorial else "solid")

        ax_emb.scatter(
            sx,
            sy,
            s=pt_s,
            color=col,
            alpha=0.68 if is_editorial else 0.72,
            linewidths=0.0,
            rasterized=raster_pts,
            zorder=2,
        )
        # Vector KDE 75% contour hull for clean spatial domain delineation
        if len(sx) >= 12 and np.nanstd(sx) > 1e-6 and np.nanstd(sy) > 1e-6:
            try:
                kde = stats.gaussian_kde(np.vstack([sx, sy]))
                gx = np.linspace(float(np.min(sx)) - 0.12 * x_span, float(np.max(sx)) + 0.12 * x_span, 42)
                gy = np.linspace(float(np.min(sy)) - 0.12 * y_span, float(np.max(sy)) + 0.12 * y_span, 42)
                X, Y = np.meshgrid(gx, gy)
                Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
                lvl = float(np.quantile(Z[Z > 0], 0.72)) if np.any(Z > 0) else 0.0
                if lvl > 0:
                    ax_emb.contour(X, Y, Z, levels=[lvl], colors=[stroke_col if is_editorial else col], linewidths=0.75, alpha=0.85, zorder=3)
            except Exception:
                pass
        label_items.append(
            {
                "x": float(np.nanmedian(sx)),
                "y": float(np.nanmedian(sy)),
                "text": wrap_label(cl, max_chars=15, max_lines=1),
                "dx_pt": 0.0,
                "dy_pt": 0.0,
            }
        )

    ax_emb.set_xlim(float(np.nanmin(xv)) - 0.12 * x_span, float(np.nanmax(xv)) + 0.12 * x_span)
    ax_emb.set_ylim(float(np.nanmin(yv)) - 0.22 * y_span, float(np.nanmax(yv)) + 0.12 * y_span)
    ax_emb.set_xticks([])
    ax_emb.set_yticks([])
    for sp in ax_emb.spines.values():
        sp.set_visible(False)

    # Clean bottom-left coordinate / physical scale bar well below scatter points
    x0_lim, x1_lim = ax_emb.get_xlim()
    y0_lim, y1_lim = ax_emb.get_ylim()
    sb_len = (x1_lim - x0_lim) * 0.20
    sb_x = x0_lim + (x1_lim - x0_lim) * 0.04
    sb_y = y0_lim + (y1_lim - y0_lim) * 0.04
    ax_emb.plot([sb_x, sb_x + sb_len], [sb_y, sb_y], color=spec["ink"], linewidth=1.2, zorder=6)
    sb_lbl = str(cfg.get("scale_bar_label", "500 µm" if "um" in c_x.lower() or "spatial" in c_x.lower() else "UMAP 1"))
    ax_emb.text(sb_x + 0.5 * sb_len, sb_y + (y1_lim - y0_lim) * 0.015, sb_lbl, ha="center", va="bottom", fontsize=spec["annotation"], color=spec["ink"], zorder=6)

    repel_labels(ax_emb, label_items, fontsize=spec["annotation"], color=spec["ink"], draw_leaders=False)

    # Right track: Ranked niche proportion (%) or mean signature score
    y_pos = np.arange(n_cl)
    if c_sc and work[c_sc].notna().any():
        vals = np.array([float(pd.to_numeric(work.loc[work[c_cl].astype(str) == cl, c_sc], errors="coerce").mean()) for cl in clusters], dtype=float)
        x_lbl = humanize_label(cfg.get("score_label", "Mean signature score"))
        fmt = lambda v: f"{v:.2f}"
        span_v = max(float(np.nanmax(vals) - np.nanmin(vals)), 0.5)
        lo_x = min(0.0, float(np.nanmin(vals)) - span_v * (0.48 if mode == "ppt" else 0.36))
        hi_x = max(float(np.nanmax(vals)) + span_v * (0.34 if mode == "ppt" else 0.28), 0.25)
    else:
        total_n = max(len(work), 1)
        vals = np.array([100.0 * float(counts[cl]) / total_n for cl in clusters], dtype=float)
        x_lbl = "Proportion (%)"
        fmt = lambda v: f"{v:.1f}%"
        lo_x = 0.0
        hi_x = min(100.0, max(float(np.nanmax(vals)) * 1.32, 10.0))

    for idx, cl in enumerate(clusters):
        col = cl_colors[cl]
        bfill, bstroke = editorial_fill_stroke(col, style="wash" if is_editorial else "solid")
        ax_bar.barh(
            idx,
            vals[idx],
            height=0.60,
            color=bfill if is_editorial else col,
            edgecolor=bstroke if is_editorial else "none",
            linewidth=0.50 if is_editorial else 0.0,
            zorder=2,
        )
        txt_x = vals[idx] + (hi_x - lo_x) * 0.03 if vals[idx] >= 0 else vals[idx] - (hi_x - lo_x) * 0.03
        ax_bar.text(
            txt_x,
            idx,
            fmt(vals[idx]),
            ha="left" if vals[idx] >= 0 else "right",
            va="center",
            fontsize=spec["annotation"],
            color=spec["ink"],
            zorder=4,
        )

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([wrap_label(cl, max_chars=16, max_lines=2) for cl in clusters], fontsize=spec["tick"])
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(lo_x, hi_x)
    ax_bar.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax_bar.set_xlabel(x_lbl, fontsize=spec["axis_title"], fontweight="normal" if mode == "paper" else "bold")
    if lo_x < 0:
        ax_bar.axvline(0.0, color=pal["secondary_axis"], linewidth=0.5)

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="spatial_umap_niche_panel",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"x": c_x, "y": c_y, "cluster": c_cl, "score": c_sc},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "accent_3", "accent_4"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_clusters": n_cl, "rasterized_points": raster_pts, "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "spatial_umap_niche_panel",
        "Spatial/UMAP niche embedding with vector KDE contour hulls paired with ranked abundance/score strip.",
    )
    ns = parser.parse_args()
    render_spatial_umap_niche_panel(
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
