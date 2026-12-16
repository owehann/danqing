#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: Multi-Track Chromatin Coverage + Enhancer-Promoter Arcs (`genomic_track_enhancer_arcs`).

Nature / Cell epigenomics locus plate (e.g. snATAC-seq + ChIP-seq + enhancer-promoter CRE links):
  L1: Stacked normalized accessibility/signal coverage tracks (fill_between + crisp stroke)
  L2: Enhancer-to-promoter Bezier loop arcs colored by linkage score/zscore (highlighted GeneHancer links)
  L3: Exon-intron gene structure track with strand arrow & genomic coordinate axis (Mb / kb).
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
import matplotlib.path as mpath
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
    resolve_column,
    set_figure_titles,
    wrap_label,
)


def render_genomic_track_enhancer_arcs(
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

    c_rtype = resolve_column(df, cfg, "row_type", ["row_type", "type", "layer"])
    c_track = resolve_column(df, cfg, "track", ["track", "group", "cancer", "assay"])
    c_start = resolve_column(df, cfg, "start_bp", ["start_bp", "start", "pos_bp"])
    c_end = resolve_column(df, cfg, "end_bp", ["end_bp", "end", "target_bp"])
    c_val = resolve_column(df, cfg, "value", ["value", "signal", "score", "zscore"])
    c_lbl = resolve_column(df, cfg, "label", ["label", "gene", "name"], required=False)
    c_hi = resolve_column(df, cfg, "highlight", ["highlight", "validated", "in_genehancer"], required=False)
    c_strand = resolve_column(df, cfg, "strand", ["strand", "direction"], required=False)

    work = df.dropna(subset=[c_rtype, c_start, c_end]).copy()
    work[c_rtype] = work[c_rtype].astype(str).str.lower().str.strip()
    work[c_start] = pd.to_numeric(work[c_start], errors="coerce")
    work[c_end] = pd.to_numeric(work[c_end], errors="coerce")
    work[c_val] = pd.to_numeric(work[c_val], errors="coerce").fillna(0.0)
    work = work.dropna(subset=[c_start, c_end]).reset_index(drop=True)

    sig_df = work[work[c_rtype] == "signal"].copy()
    arc_df = work[work[c_rtype] == "arc"].copy()
    gene_df = work[work[c_rtype] == "gene"].copy()
    hi_reg_df = work[work[c_rtype] == "highlight"].copy()
    comp_df = work[work[c_rtype] == "companion"].copy()
    if len(comp_df) == 0 and cfg.get("companion_csv"):
        cp = Path(str(cfg["companion_csv"]))
        if cp.exists():
            comp_df = pd.read_csv(cp)
            if c_track not in comp_df.columns and "track" in comp_df.columns:
                comp_df[c_track] = comp_df["track"]
            if c_val not in comp_df.columns and "value" in comp_df.columns:
                comp_df[c_val] = comp_df["value"]
    has_companion = len(comp_df) > 0

    tracks = list(dict.fromkeys(sig_df[c_track].astype(str).tolist()))
    n_tracks = max(len(tracks), 1)

    all_coords = np.concatenate([work[c_start].to_numpy(dtype=float), work[c_end].to_numpy(dtype=float)])
    xmin = float(np.nanmin(all_coords))
    xmax = float(np.nanmax(all_coords))
    span = max(xmax - xmin, 1000.0)
    xmin_pad = xmin - span * 0.03
    xmax_pad = xmax + span * 0.03

    use_mb = span >= 200_000.0 or xmax >= 1_000_000.0
    scale_div = 1e6 if use_mb else 1e3
    unit_str = "Mb" if use_mb else "kb"
    chrom_lbl = str(cfg.get("chrom", "Chr."))

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(162.0, 56.0 + n_tracks * 13.0)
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

    has_arcs = len(arc_df) > 0
    has_genes = len(gene_df) > 0
    row_ratios = [1.0] * n_tracks
    if has_arcs:
        row_ratios.append(1.15)
    if has_genes:
        row_ratios.append(0.62)

    w_ratios = [1.0, 0.22, 0.032] if has_companion else [1.0, 0.032]
    gs = gridspec.GridSpec(
        len(row_ratios),
        len(w_ratios),
        figure=fig,
        height_ratios=row_ratios,
        width_ratios=w_ratios,
        hspace=0.14 if mode == "paper" else 0.22,
        wspace=0.07 if has_companion else 0.05,
        left=0.15 if mode == "paper" else 0.17,
        right=0.90 if (has_arcs or has_companion) else 0.96,
        bottom=0.14 if mode == "paper" else 0.16,
        top=min(top_margin - 0.04, 0.90 if (is_editorial and not eff_title) else (0.86 if mode == "paper" else 0.78)),
    )

    # Global y max across signal tracks (or per-track if strongly heterogeneous)
    sig_axes: list[plt.Axes] = []
    shared_ax: plt.Axes | None = None
    for ti, tname in enumerate(tracks if tracks else ["Signal"]):
        ax = fig.add_subplot(gs[ti, 0], sharex=shared_ax)
        if shared_ax is None:
            shared_ax = ax
        sig_axes.append(ax)
        sub = sig_df[sig_df[c_track].astype(str) == tname].sort_values(c_start)
        col = cycle[ti % len(cycle)]
        fill_c, stroke_c = editorial_fill_stroke(col, style="wash" if is_editorial else "solid")
        if len(sub) > 0:
            # Render discrete peaks or continuous binned profile cleanly
            starts = sub[c_start].to_numpy(dtype=float) / scale_div
            ends = sub[c_end].to_numpy(dtype=float) / scale_div
            vals = sub[c_val].to_numpy(dtype=float)
            widths = np.maximum(ends - starts, (span / scale_div) * 0.0055)
            if len(sub) > 40 and float(np.median(ends - starts)) < (span / len(sub)) * 1.6:
                mids = 0.5 * (starts + ends)
                ax.fill_between(mids, 0.0, vals, color=fill_c if is_editorial else col, alpha=0.82 if is_editorial else 0.45, zorder=2)
                ax.plot(mids, vals, color=stroke_c if is_editorial else col, linewidth=0.85 if is_editorial else 1.2, zorder=3)
            else:
                ax.bar(
                    0.5 * (starts + ends),
                    vals,
                    width=widths,
                    color=stroke_c if is_editorial else col,
                    edgecolor=stroke_c if is_editorial else col,
                    linewidth=0.35,
                    alpha=0.88,
                    zorder=3,
                )
            ymax = max(float(np.nanmax(vals)) * 1.18, 1.0)
        else:
            ymax = 1.0
        ax.set_ylim(0.0, ymax)
        # Optional translucent vertical enhancer highlight stripes (Nature Fig 5c EpiMap style)
        for _, hr in hi_reg_df.iterrows():
            hs = float(hr[c_start]) / scale_div
            he = max(float(hr[c_end]) / scale_div, hs + (span / scale_div) * 0.004)
            ax.axvspan(hs, he, facecolor="#F472B6" if is_editorial else pal["accent_4"], alpha=0.22, edgecolor="none", zorder=1)
        ax.set_yticks([0.0, round(ymax * 0.85, 1)])
        ax.set_ylabel(
            wrap_label(tname, max_chars=12, max_lines=2),
            rotation=0,
            ha="right",
            va="center",
            fontsize=spec["tick"],
            color=spec["ink"],
            labelpad=6,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=max(7.0, spec["annotation"] - 0.2))
        if ti < len(row_ratios) - 1:
            plt.setp(ax.get_xticklabels(), visible=False)
            ax.tick_params(axis="x", length=0)

        # Optional paired right-side horizontal KDE expression violin per track (Nature Fig 5c cross-modal motif)
        if has_companion:
            ax_v = fig.add_subplot(gs[ti, 1])
            csub = pd.to_numeric(comp_df.loc[comp_df[c_track].astype(str) == tname, c_val], errors="coerce").dropna().to_numpy(dtype=float)
            c_all = pd.to_numeric(comp_df[c_val], errors="coerce").dropna().to_numpy(dtype=float)
            c_lo = float(np.nanmin(c_all)) if len(c_all) else 0.0
            c_hi = max(float(np.nanmax(c_all)), c_lo + 0.5) if len(c_all) else 1.0
            if len(csub) >= 3 and np.nanstd(csub) > 1e-6:
                gx = np.linspace(c_lo, c_hi, 80)
                kde_v = stats.gaussian_kde(csub)(gx)
                kde_v = kde_v / max(float(np.max(kde_v)), 1e-9) * 0.42
                ax_v.fill_between(gx, -kde_v, kde_v, facecolor=fill_c if is_editorial else col, edgecolor=stroke_c, linewidth=0.55, alpha=0.88, zorder=3)
                ax_v.plot([float(np.median(csub))] * 2, [-0.30, 0.30], color=spec["ink"], linewidth=0.95, zorder=4)
            ax_v.set_xlim(c_lo - 0.05 * (c_hi - c_lo), c_hi + 0.05 * (c_hi - c_lo))
            ax_v.set_ylim(-0.52, 0.52)
            ax_v.set_yticks([])
            for sp in ("top", "right", "left"):
                ax_v.spines[sp].set_visible(False)
            if ti == 0:
                ax_v.set_title(humanize_label(cfg.get("companion_title", "Expression")), fontsize=max(7.0, spec["annotation"]), fontstyle="italic", pad=3)
            if ti < n_tracks - 1:
                plt.setp(ax_v.get_xticklabels(), visible=False)
                ax_v.tick_params(axis="x", length=0)
                ax_v.spines["bottom"].set_visible(False)
            else:
                ax_v.xaxis.set_major_locator(plt.MaxNLocator(3))
                ax_v.tick_params(axis="x", labelsize=max(7.0, spec["annotation"] - 0.2))
                ax_v.set_xlabel(humanize_label(cfg.get("companion_xlabel", "Norm. expr.")), fontsize=max(7.0, spec["annotation"]))

    row_cursor = n_tracks

    # L2: Enhancer-promoter Bezier loop arcs
    if has_arcs:
        ax_arc = fig.add_subplot(gs[row_cursor, 0], sharex=shared_ax)
        cax = fig.add_subplot(gs[row_cursor, -1])
        arc_vals = arc_df[c_val].to_numpy(dtype=float)
        vmin = max(0.0, float(np.nanmin(arc_vals)))
        vmax = max(float(np.nanmax(arc_vals)), vmin + 0.1)
        cmap = mcolors.LinearSegmentedColormap.from_list("danqing_arcs", ["#94A3B8", "#E09F5A", pal["up_highlight"]])
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

        hi_flags = (
            arc_df[c_hi].astype(str).str.lower().isin(("true", "1", "yes", "genehancer"))
            if c_hi
            else pd.Series([False] * len(arc_df))
        )
        # Draw lower-score arcs first so strongest links render on top
        arc_df = arc_df.copy()
        arc_df["_hi"] = hi_flags.values
        arc_df = arc_df.sort_values(c_val, ascending=True)
        for _, r in arc_df.iterrows():
            x0 = float(r[c_start]) / scale_div
            x1 = float(r[c_end]) / scale_div
            if abs(x1 - x0) < 1e-9:
                continue
            v = float(r[c_val])
            frac = (v - vmin) / max(vmax - vmin, 1e-6)
            depth = 0.22 + 0.72 * (abs(x1 - x0) / max(span / scale_div, 1e-6)) ** 0.55
            xm = 0.5 * (x0 + x1)
            verts = [(x0, 1.0), (xm, 1.0 - depth), (x1, 1.0)]
            codes = [mpath.Path.MOVETO, mpath.Path.CURVE3, mpath.Path.CURVE3]
            path = mpath.Path(verts, codes)
            col_a = cmap(norm(v))
            lw = (0.75 + 1.15 * frac) if is_editorial else (0.95 + 1.4 * frac)
            is_hi = bool(r["_hi"])
            ax_arc.add_patch(
                mpatches.PathPatch(
                    path,
                    facecolor="none",
                    edgecolor=col_a,
                    linewidth=lw * (1.25 if is_hi else 1.0),
                    alpha=0.92 if is_hi else 0.68,
                    zorder=4 if is_hi else 2,
                )
            )
        ax_arc.axhline(1.0, color=pal["secondary_axis"], linewidth=0.45, zorder=1)
        ax_arc.set_ylim(0.0, 1.04)
        ax_arc.set_yticks([])
        ax_arc.set_ylabel(
            humanize_label(cfg.get("arc_ylabel", "CRE links")),
            rotation=0,
            ha="right",
            va="center",
            fontsize=spec["tick"],
            color=spec["ink"],
            labelpad=6,
        )
        for sp in ("top", "right", "left", "bottom"):
            ax_arc.spines[sp].set_visible(False)
        if has_genes:
            plt.setp(ax_arc.get_xticklabels(), visible=False)
            ax_arc.tick_params(axis="x", length=0)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label(humanize_label(cfg.get("arc_cbar_label", "Link score")), fontsize=max(7.0, spec["annotation"]), fontweight="normal")
        cb.ax.tick_params(labelsize=max(7.0, spec["annotation"]))
        cb.outline.set_linewidth(0.45)
        row_cursor += 1
        bottom_ax = ax_arc
    else:
        bottom_ax = sig_axes[-1]

    # L3: Exon-intron gene structure track
    if has_genes:
        ax_g = fig.add_subplot(gs[row_cursor, 0], sharex=shared_ax)
        uniq_genes = list(dict.fromkeys(gene_df[c_lbl].astype(str).tolist())) if c_lbl else ["Gene"]
        n_g = max(len(uniq_genes), 1)
        for gi, gname in enumerate(uniq_genes[:4]):
            gsub = gene_df[gene_df[c_lbl].astype(str) == gname] if c_lbl else gene_df
            g_lo = float(gsub[c_start].min()) / scale_div
            g_hi = float(gsub[c_end].max()) / scale_div
            y_row = float(min(n_g, 4) - 1 - gi)
            ax_g.plot([g_lo, g_hi], [y_row, y_row], color=pal["down_highlight"], linewidth=0.95, zorder=2)
            # Strand-aware intron chevrons when strand column is supplied
            if c_strand and c_strand in gsub.columns and (g_hi - g_lo) > (span / scale_div) * 0.04:
                st_val = str(gsub[c_strand].iloc[0]).strip()
                mk = ">" if st_val != "-" else "<"
                xs_arr = np.linspace(g_lo + 0.15 * (g_hi - g_lo), g_hi - 0.15 * (g_hi - g_lo), 4)
                ax_g.scatter(xs_arr, [y_row] * len(xs_arr), marker=mk, s=9, color=pal["down_highlight"], zorder=2.5)
            for _, er in gsub.iterrows():
                ex0 = float(er[c_start]) / scale_div
                ex1 = float(er[c_end]) / scale_div
                ew = max(ex1 - ex0, (span / scale_div) * 0.008)
                ax_g.add_patch(
                    mpatches.Rectangle(
                        (ex0, y_row - 0.24),
                        ew,
                        0.48,
                        facecolor=pal["down_highlight"],
                        edgecolor=spec["ink"],
                        linewidth=0.35,
                        zorder=3,
                    )
                )
            ax_g.text(
                0.5 * (g_lo + g_hi),
                y_row - 0.38,
                gname,
                ha="center",
                va="top",
                fontsize=max(7.0, spec["annotation"]),
                fontstyle="italic",
                color=spec["ink"],
            )
        ax_g.set_ylim(-0.95, n_g - 0.35)
        ax_g.set_yticks([])
        ax_g.set_ylabel("Genes", rotation=0, ha="right", va="center", fontsize=spec["tick"], color=spec["ink"], labelpad=6)
        for sp in ("top", "right", "left"):
            ax_g.spines[sp].set_visible(False)
        bottom_ax = ax_g

    all_track_axes = list(sig_axes)
    if has_arcs:
        all_track_axes.append(ax_arc)
    if has_genes:
        all_track_axes.append(ax_g)
    fig.align_ylabels(all_track_axes)

    bottom_ax.set_xlim(xmin_pad / scale_div, xmax_pad / scale_div)
    bottom_ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    bottom_ax.set_xlabel(
        f"{chrom_lbl} position ({unit_str})",
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="genomic_track_enhancer_arcs",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"row_type": c_rtype, "track": c_track, "start_bp": c_start, "end_bp": c_end, "value": c_val},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_tracks": n_tracks, "n_arcs": len(arc_df), "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "genomic_track_enhancer_arcs",
        "Multi-track chromatin coverage + enhancer-promoter Bezier arcs + exon-intron gene structure.",
    )
    ns = parser.parse_args()
    render_genomic_track_enhancer_arcs(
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
