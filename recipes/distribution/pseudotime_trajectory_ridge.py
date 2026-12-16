#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: Pseudotime / Spatial-Margin Trajectory Curves + Wave Heatmap (`pseudotime_trajectory_ridge`).

Nature / Cell differentiation & spatial-margin progression plate (e.g. HuBMAP Nature 2023 Fig. 6):
  L1: Top smooth binned mean +/- 95% SEM trajectory ribbons across pseudotime or physical margin distance (um)
  L2: Bottom aligned row-z-scored feature/gene wave heatmap ordered by peak pseudotime (`sharex=True`).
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
    editorial_fill_stroke,
    export_recipe_outputs,
    get_profile_cycle,
    get_profile_palette,
    humanize_label,
    load_table_and_config,
    mm_to_in,
    parse_aspect,
    resolve_column,
    set_figure_titles,
    wrap_label,
)


def render_pseudotime_trajectory_ridge(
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

    c_pt = resolve_column(df, cfg, "pseudotime", ["pseudotime", "distance_um", "time", "stage_pos"])
    c_feat = resolve_column(df, cfg, "feature", ["feature", "gene", "program", "peak"])
    c_val = resolve_column(df, cfg, "value", ["value", "expression", "accessibility", "score"])
    c_grp = resolve_column(df, cfg, "group", ["group", "region", "compartment", "lineage"], required=False)

    work = df.dropna(subset=[c_pt, c_feat, c_val]).copy()
    work[c_pt] = pd.to_numeric(work[c_pt], errors="coerce")
    work[c_val] = pd.to_numeric(work[c_val], errors="coerce")
    work = work.dropna(subset=[c_pt, c_val]).reset_index(drop=True)

    pt_min = float(work[c_pt].min())
    pt_max = float(work[c_pt].max())
    if pt_max <= pt_min:
        pt_max = pt_min + 1.0
    n_bins = int(cfg.get("n_bins", 18))
    edges = np.linspace(pt_min, pt_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    work["_bin"] = np.clip(np.digitize(work[c_pt].to_numpy(dtype=float), edges) - 1, 0, n_bins - 1)

    # Top trajectory curves: group by `group` if present (2..6 curves), else top 4 highest-variance features
    if c_grp and work[c_grp].nunique() >= 2:
        curve_col = c_grp
        curves = list(dict.fromkeys(work[c_grp].astype(str).tolist()))[:6]
    else:
        curve_col = c_feat
        f_var = work.groupby(c_feat)[c_val].std().fillna(0.0).sort_values(ascending=False)
        curves = f_var.head(4).index.astype(str).tolist()

    # Bottom wave heatmap features: top `max_wave_features` ordered by peak pseudotime bin
    n_uniq_feats = work[c_feat].nunique()
    has_wave = n_uniq_feats >= 4
    max_wf = int(cfg.get("max_wave_features", 14 if mode == "paper" else 7))

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(132.0, 96.0 if has_wave else 68.0)
    else:
        default_size = (7.6, 5.4) if mode == "paper" else (10.0, 5.625)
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

    if has_wave:
        gs = gridspec.GridSpec(
            2,
            2,
            figure=fig,
            height_ratios=[1.0, 1.35],
            width_ratios=[1.0, 0.04],
            hspace=0.08 if mode == "paper" else 0.12,
            wspace=0.05,
            left=0.20 if mode == "paper" else 0.20,
            right=0.87,
            bottom=0.13 if mode == "paper" else 0.16,
            top=min(top_margin - 0.04, 0.89 if (is_editorial and not eff_title) else (0.85 if mode == "paper" else 0.77)),
        )
        ax_top = fig.add_subplot(gs[0, 0])
        ax_hm = fig.add_subplot(gs[1, 0], sharex=ax_top)
        cax = fig.add_subplot(gs[1, 1])
    else:
        gs = gridspec.GridSpec(
            1,
            1,
            figure=fig,
            left=0.16,
            right=0.95,
            bottom=0.16,
            top=min(top_margin - 0.04, 0.88 if (is_editorial and not eff_title) else (0.84 if mode == "paper" else 0.77)),
        )
        ax_top = fig.add_subplot(gs[0, 0])
        ax_hm = None
        cax = None

    # L1: Smooth binned mean ± 95% SEM trajectory curves
    for ci, cname in enumerate(curves):
        sub = work[work[curve_col].astype(str) == cname]
        agg = (
            sub.groupby("_bin")[c_val]
            .agg(mean="mean", sem=lambda s: float(np.nanstd(s, ddof=1) / np.sqrt(max(len(s), 1))) if len(s) > 1 else 0.0)
            .reindex(range(n_bins))
            .interpolate(method="linear", limit_direction="both")
        )
        ys = agg["mean"].to_numpy(dtype=float)
        se = agg["sem"].fillna(0.0).to_numpy(dtype=float)
        col = cycle[ci % len(cycle)]
        fill_c, stroke_c = editorial_fill_stroke(col, style="wash" if is_editorial else "solid")
        if np.any(se > 0):
            ax_top.fill_between(
                centers,
                ys - 1.96 * se,
                ys + 1.96 * se,
                color=fill_c if is_editorial else col,
                alpha=0.35 if is_editorial else 0.16,
                edgecolor="none",
                zorder=2,
            )
        ax_top.plot(
            centers,
            ys,
            color=stroke_c if is_editorial else col,
            linewidth=1.45 if is_editorial else 1.9,
            label=wrap_label(cname, max_chars=18, max_lines=1),
            zorder=4,
        )

    ax_top.set_ylabel(
        wrap_label(humanize_label(cfg.get("ylabel", "Normalized activity")), max_chars=14 if mode == "ppt" else 24, max_lines=2),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
        labelpad=7,
    )
    ax_top.yaxis.set_major_locator(plt.MaxNLocator(4))
    ylo, yhi = ax_top.get_ylim()
    ax_top.set_ylim(ylo, yhi + max(yhi - ylo, 1e-6) * 0.36)
    ax_top.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=min(len(curves), 4 if mode == "paper" else 2),
        fontsize=max(7.0, spec["annotation"]),
        frameon=False,
        handlelength=1.2,
        columnspacing=0.8,
    )

    # L2: Bottom aligned wave heatmap ordered by peak pseudotime
    if ax_hm is not None:
        plt.setp(ax_top.get_xticklabels(), visible=False)
        ax_top.tick_params(axis="x", length=0)
        piv = work.pivot_table(index=c_feat, columns="_bin", values=c_val, aggfunc="mean").reindex(columns=range(n_bins))
        piv = piv.interpolate(axis=1, limit_direction="both")
        if len(piv) > max_wf:
            keep = piv.std(axis=1).sort_values(ascending=False).head(max_wf).index
            piv = piv.loc[keep]
        # Row-wise z-score
        arr = piv.to_numpy(dtype=float)
        mu = np.nanmean(arr, axis=1, keepdims=True)
        sd = np.nanstd(arr, axis=1, keepdims=True)
        sd = np.where(sd < 1e-8, 1.0, sd)
        z_arr = np.clip((arr - mu) / sd, -2.5, 2.5)
        peak_bin = np.argmax(z_arr, axis=1)
        order = np.argsort(peak_bin)
        z_ord = z_arr[order]
        feat_ord = [str(piv.index[i]) for i in order]

        cmap = mcolors.LinearSegmentedColormap.from_list("danqing_wave_div", [pal["down_highlight"], "#F8FAFC", pal["up_highlight"]])
        im = ax_hm.imshow(
            z_ord,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            vmin=-2.2,
            vmax=2.2,
            extent=[pt_min, pt_max, len(feat_ord) - 0.5, -0.5],
        )
        if len(feat_ord) <= 18:
            ax_hm.set_yticks(range(len(feat_ord)))
            ax_hm.set_yticklabels(
                [wrap_label(f, max_chars=16, max_lines=1) for f in feat_ord],
                fontsize=max(7.0, spec["annotation"] - (0.3 if len(feat_ord) > 12 else 0.0)),
            )
        else:
            ax_hm.set_yticks([])
            ax_hm.set_ylabel(f"Features (n = {len(feat_ord)})", fontsize=spec["axis_title"])
        for sp in ("top", "right"):
            ax_hm.spines[sp].set_visible(False)

        cb = fig.colorbar(im, cax=cax)
        cb.set_label(humanize_label(cfg.get("cbar_label", "Row z-score")), fontsize=max(7.0, spec["legend"]), fontweight="normal")
        cb.ax.tick_params(labelsize=max(7.0, spec["tick"]))
        cb.outline.set_linewidth(0.45)
        bottom_ax = ax_hm
    else:
        bottom_ax = ax_top

    bottom_ax.set_xlim(pt_min, pt_max)
    bottom_ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    bottom_ax.set_xlabel(
        humanize_label(cfg.get("xlabel", "Pseudotime")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="pseudotime_trajectory_ridge",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"pseudotime": c_pt, "feature": c_feat, "value": c_val, "group": c_grp},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_curves": len(curves), "has_wave": has_wave, "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "pseudotime_trajectory_ridge",
        "Pseudotime or spatial-margin trajectory ribbons (+/- 95% SEM) + peak-ordered wave heatmap.",
    )
    ns = parser.parse_args()
    render_pseudotime_trajectory_ridge(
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
