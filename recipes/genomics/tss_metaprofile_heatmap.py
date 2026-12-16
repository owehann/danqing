#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: TSS / Motif Footprinting Metaprofile + Aligned Signal Heatmap (`tss_metaprofile_heatmap`).

Nature / Cell epigenomics validation plate (e.g. ENCODE ChIP-seq + snATAC-seq + CUT&RUN around TSS/motif):
  L1: Top smooth multi-condition mean ± 95% SEM/CI signal ribbons centered on TSS / motif center (0 kb)
  L2: Bottom aligned locus-sorted signal heatmap (`sharex=True`) with restrained single-hue print ramp.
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


def render_tss_metaprofile_heatmap(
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

    c_track = resolve_column(df, cfg, "track", ["track", "assay", "condition", "modality"])
    c_pos = resolve_column(df, cfg, "rel_pos_bp", ["rel_pos_bp", "position", "dist_tss", "pos"])
    c_sig = resolve_column(df, cfg, "signal", ["signal", "coverage", "value", "score"])
    c_feat = resolve_column(df, cfg, "feature_id", ["feature_id", "locus", "gene", "peak_id"], required=False)

    work = df.dropna(subset=[c_track, c_pos, c_sig]).copy()
    work[c_pos] = pd.to_numeric(work[c_pos], errors="coerce")
    work[c_sig] = pd.to_numeric(work[c_sig], errors="coerce")
    work = work.dropna(subset=[c_pos, c_sig]).reset_index(drop=True)

    tracks = list(dict.fromkeys(work[c_track].astype(str).tolist()))
    has_loci = bool(c_feat and work[c_feat].nunique() >= 4)

    pos_abs_max = max(float(np.nanmax(np.abs(work[c_pos].to_numpy(dtype=float)))), 500.0)
    use_kb = pos_abs_max >= 1000.0
    pos_div = 1000.0 if use_kb else 1.0
    pos_unit = "kb" if use_kb else "bp"
    center_lbl = str(cfg.get("center_label", "TSS"))

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(112.0, 96.0 if has_loci else 74.0)
    else:
        default_size = (6.8, 5.6) if mode == "paper" else (10.0, 5.625)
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

    if has_loci:
        gs = gridspec.GridSpec(
            2,
            2,
            figure=fig,
            height_ratios=[1.0, 1.35],
            width_ratios=[1.0, 0.045],
            hspace=0.14 if mode == "paper" else 0.22,
            wspace=0.06,
            left=0.16 if mode == "paper" else 0.14,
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

    # L1: Top metaprofile mean ± 95% SEM ribbons
    ax_top.axvline(0.0, color=pal["secondary_axis"], linestyle="--", linewidth=0.60, zorder=1)
    for ti, tname in enumerate(tracks):
        sub = work[work[c_track].astype(str) == tname]
        agg = (
            sub.groupby(c_pos)[c_sig]
            .agg(mean="mean", sem=lambda s: float(np.nanstd(s, ddof=1) / np.sqrt(max(len(s), 1))) if len(s) > 1 else 0.0)
            .reset_index()
            .sort_values(c_pos)
        )
        xs = agg[c_pos].to_numpy(dtype=float) / pos_div
        ys = agg["mean"].to_numpy(dtype=float)
        se = agg["sem"].to_numpy(dtype=float)
        col = cycle[ti % len(cycle)]
        fill_c, stroke_c = editorial_fill_stroke(col, style="wash" if is_editorial else "solid")
        if np.any(se > 0):
            ax_top.fill_between(
                xs,
                np.maximum(0.0, ys - 1.96 * se),
                ys + 1.96 * se,
                color=fill_c if is_editorial else col,
                alpha=0.38 if is_editorial else 0.18,
                edgecolor="none",
                zorder=2,
            )
        ax_top.plot(
            xs,
            ys,
            color=stroke_c if is_editorial else col,
            linewidth=1.35 if is_editorial else 1.8,
            label=wrap_label(tname, max_chars=22, max_lines=1),
            zorder=4,
        )

    ax_top.set_ylabel(
        humanize_label(cfg.get("ylabel", "Normalized signal")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )
    ax_top.legend(loc="upper right", fontsize=max(7.0, spec["legend"]), frameon=False, handlelength=1.4)
    ax_top.yaxis.set_major_locator(plt.MaxNLocator(4))

    xmin = float(work[c_pos].min()) / pos_div
    xmax = float(work[c_pos].max()) / pos_div

    # L2: Bottom aligned locus-sorted heatmap (primary track)
    if ax_hm is not None and c_feat is not None:
        plt.setp(ax_top.get_xticklabels(), visible=False)
        ax_top.tick_params(axis="x", length=0)
        hm_track = str(cfg.get("heatmap_track", tracks[0]))
        sub_hm = work[work[c_track].astype(str) == hm_track]
        piv = sub_hm.pivot_table(index=c_feat, columns=c_pos, values=c_sig, aggfunc="mean")
        # Sort loci descending by central peak intensity around 0
        cols_arr = np.asarray(piv.columns, dtype=float)
        center_cols = piv.columns[np.abs(cols_arr) <= max(pos_abs_max * 0.25, 250.0)]
        order_idx = piv[center_cols if len(center_cols) else piv.columns].mean(axis=1).sort_values(ascending=False).index
        piv = piv.reindex(index=order_idx).sort_index(axis=1)
        mat = piv.to_numpy(dtype=float)
        vmax = max(float(np.nanpercentile(mat[np.isfinite(mat)], 98)) if np.any(np.isfinite(mat)) else 1.0, 0.1)
        cmap = mcolors.LinearSegmentedColormap.from_list("danqing_tss_seq", ["#F8FAFC", "#F3C6B8", pal["up_highlight"]])
        im = ax_hm.imshow(
            mat,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            vmin=0.0,
            vmax=vmax,
            extent=[xmin, xmax, mat.shape[0], 0],
        )
        ax_hm.axvline(0.0, color="#FFFFFF", linestyle="--", linewidth=0.65, alpha=0.85, zorder=3)
        ax_hm.set_ylabel(
            f"{wrap_label(hm_track, max_chars=16, max_lines=1)}\n(n = {mat.shape[0]} loci)",
            fontsize=spec["axis_title"],
            fontweight="normal" if mode == "paper" else "bold",
        )
        ax_hm.set_yticks([])
        for sp in ("top", "right"):
            ax_hm.spines[sp].set_visible(False)

        cb = fig.colorbar(im, cax=cax)
        cb.set_label(humanize_label(cfg.get("cbar_label", "Signal")), fontsize=max(7.0, spec["legend"]), fontweight="normal")
        cb.ax.tick_params(labelsize=max(7.0, spec["tick"]))
        cb.outline.set_linewidth(0.45)
        bottom_ax = ax_hm
    else:
        bottom_ax = ax_top

    bottom_ax.set_xlim(xmin, xmax)
    xticks = [xmin, 0.0, xmax]
    xtick_lbls = [f"{xmin:+.1f} {pos_unit}" if use_kb else f"{int(xmin)}", center_lbl, f"{xmax:+.1f} {pos_unit}" if use_kb else f"{int(xmax)}"]
    bottom_ax.set_xticks(xticks)
    bottom_ax.set_xticklabels(xtick_lbls, fontsize=spec["tick"])
    bottom_ax.set_xlabel(
        humanize_label(cfg.get("xlabel", f"Distance from {center_lbl}")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="tss_metaprofile_heatmap",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"track": c_track, "rel_pos_bp": c_pos, "signal": c_sig, "feature_id": c_feat},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_tracks": len(tracks), "has_heatmap": has_loci, "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "tss_metaprofile_heatmap",
        "TSS/motif footprinting metaprofile (mean +/- 95% SEM ribbons) + aligned locus-sorted signal heatmap.",
    )
    ns = parser.parse_args()
    render_tss_metaprofile_heatmap(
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
