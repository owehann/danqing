#!/usr/bin/env python3
"""Danqing P1 Recipe: 2D KDE Density Contour Scatter (`density_contour_scatter`, V-Deep Print Physics).

Resolves overplotted scatter clouds (up to 100k+ points via selective background rasterization)
with Crameri perceptual 2D KDE contours, dashed zero crosshairs, crisp focal outliers, and
humanized editorial axis labels.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

try:
    import cmcrameri.cm as cmc
except Exception:
    cmc = None

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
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


def render_density_contour_scatter(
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

    c_x = resolve_column(df, cfg, "x", ["x", "dim1", "score_x"])
    c_y = resolve_column(df, cfg, "y", ["y", "dim2", "score_y"])
    c_lbl = resolve_column(df, cfg, "label", ["label", "gene", "feature"], required=False)
    c_out = resolve_column(df, cfg, "is_outlier", ["is_outlier", "highlight"], required=False)

    work = df.dropna(subset=[c_x, c_y]).copy()
    work[c_x] = pd.to_numeric(work[c_x], errors="coerce")
    work[c_y] = pd.to_numeric(work[c_y], errors="coerce")
    work = work.dropna(subset=[c_x, c_y]).reset_index(drop=True)

    xv = work[c_x].to_numpy(dtype=float)
    yv = work[c_y].to_numpy(dtype=float)
    n_pts = len(work)

    default_size = mm_to_in(89.0, 74.0) if (mode == "paper" and is_editorial) else ((6.6, 5.0) if mode == "paper" else (10.0, 5.625))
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
        left=0.17 if is_editorial else 0.13,
        right=0.96,
        bottom=0.16 if mode == "paper" else 0.16,
        top=min(top_margin - 0.04, 0.90 if (is_editorial and not eff_title) else (0.88 if mode == "paper" else 0.80)),
    )

    x_span = float(np.max(xv)) - float(np.min(xv))
    y_span = float(np.max(yv)) - float(np.min(yv))
    x_pad = max(x_span * 0.16, 1e-6)
    y_pad = max(y_span * 0.16, 1e-6)
    xmin, xmax = float(np.min(xv)) - x_pad, float(np.max(xv)) + x_pad
    ymin, ymax = float(np.min(yv)) - y_pad, float(np.max(yv)) + y_pad

    # Subtle zero crosshairs if origin lies inside plot bounds
    if xmin < 0.0 < xmax:
        ax.axvline(0.0, color=pal["neutral_bg"], linestyle="--", linewidth=0.45, zorder=0)
    if ymin < 0.0 < ymax:
        ax.axhline(0.0, color=pal["neutral_bg"], linestyle="--", linewidth=0.45, zorder=0)

    # Evaluate 2D Gaussian KDE on grid (deterministic subsample > 12k pts for fast smooth KDE)
    if is_editorial and cmc is not None:
        kde_cmap = cmc.devon_r
    else:
        kde_cmap = mcolors.LinearSegmentedColormap.from_list(
            "danqing_kde",
            ["#FFFFFF", "#E6EFF5", "#9EC4D4", pal["accent_1"], pal["down_highlight"]],
        )
    if n_pts >= 6 and np.std(xv) > 1e-8 and np.std(yv) > 1e-8:
        if n_pts > 12000:
            step = max(1, n_pts // 12000)
            kx, ky = xv[::step], yv[::step]
        else:
            kx, ky = xv, yv
        kde = stats.gaussian_kde(np.vstack([kx, ky]))
        gx, gy = np.mgrid[xmin:xmax:96j, ymin:ymax:96j]
        zz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
        levels = np.linspace(float(np.percentile(zz, 48 if is_editorial else 35)), float(np.max(zz)), 6 if is_editorial else 7)
        if levels[-1] > levels[0]:
            ax.contourf(gx, gy, zz, levels=levels, cmap=kde_cmap, alpha=0.36 if is_editorial else 0.60, zorder=1)
            ax.contour(
                gx,
                gy,
                zz,
                levels=levels[1:],
                colors=pal["down_highlight"],
                linewidths=0.48 if is_editorial else 0.65,
                alpha=0.72,
                zorder=2,
            )

    if c_out:
        out_mask = work[c_out].astype(bool).to_numpy()
    else:
        z_dist = np.hypot((xv - np.median(xv)) / max(np.std(xv), 1e-6), (yv - np.median(yv)) / max(np.std(yv), 1e-6))
        pct_cut = 99.6 if n_pts > 5000 else 94.0
        out_mask = z_dist >= float(np.percentile(z_dist, pct_cut))

    pt_s = (5 if n_pts > 5000 else 10) if mode == "paper" else 20
    rast_bg = bool(n_pts > 5000)
    ax.scatter(
        xv[~out_mask],
        yv[~out_mask],
        s=pt_s * 0.6,
        color=pal["down_highlight"] if is_editorial else pal["neutral_bg"],
        alpha=0.14 if n_pts > 5000 else 0.38,
        linewidths=0,
        rasterized=rast_bg,
        zorder=2,
        label=f"Core density (n = {n_pts:,})" if is_editorial else "Core density",
    )
    ax.scatter(
        xv[out_mask],
        yv[out_mask],
        s=max(9, pt_s * 1.45),
        color=pal["up_highlight"],
        edgecolors="#FFFFFF" if is_editorial else spec["ink"],
        linewidths=0.48 if is_editorial else 0.35,
        alpha=0.90,
        zorder=4,
        label="Extreme outliers" if is_editorial else "Outlier targets",
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set_xlabel(humanize_label(cfg.get("xlabel", "Component 1")), fontsize=spec["axis_title"], fontweight="normal" if mode == "paper" else "bold")
    ax.set_ylabel(humanize_label(cfg.get("ylabel", "Component 2")), fontsize=spec["axis_title"], fontweight="normal" if mode == "paper" else "bold")
    # Place legend cleanly above the top spine so it never collides with upper-right outlier labels
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.015),
        ncol=2,
        fontsize=spec["legend"],
        frameon=False,
        handletextpad=0.3,
        columnspacing=0.9,
    )

    if c_lbl:
        out_df = work.loc[out_mask].dropna(subset=[c_lbl]).copy()
        out_df["_rad"] = np.hypot(out_df[c_x] - np.median(xv), out_df[c_y] - np.median(yv))
        out_df["_lbl_clean"] = out_df[c_lbl].astype(str).str.strip()
        top_out = (
            out_df.sort_values("_rad", ascending=False)
            .drop_duplicates(subset=["_lbl_clean"])
            .head(int(cfg.get("top_k", 8)))
        )
        items = [
            {"x": float(r[c_x]), "y": float(r[c_y]), "text": wrap_label(r["_lbl_clean"], max_chars=18, max_lines=1)}
            for _, r in top_out.iterrows()
        ]
        repel_labels(ax, items, fontsize=spec["annotation"], color=spec["ink"])

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="density_contour_scatter",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"x": c_x, "y": c_y, "label": c_lbl, "is_outlier": c_out},
        n_rows=n_pts,
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_outliers": int(out_mask.sum()), "profile": profile, "rasterized_background": rast_bg, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "density_contour_scatter",
        "2D KDE density contour scatter with crisp focal outliers and Crameri perceptual palette.",
    )
    ns = parser.parse_args()
    render_density_contour_scatter(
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
