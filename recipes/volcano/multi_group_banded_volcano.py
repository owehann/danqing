#!/usr/bin/env python3
"""Danqing P0 Recipe: Multi-Group Banded Volcano (`multi_group_banded_volcano`).

Replaces single-panel volcano plots with a multi-cluster banded differential expression panel:
L1 alternating vertical group background strips -> L2 jittered scatter (neutral receding,
significant up/down highlighted) -> L3 central horizontal cluster ribbon -> L4 repelled Top-K labels.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
    deterministic_jitter,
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


def render_multi_group_banded_volcano(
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

    c_grp = resolve_column(df, cfg, "group", ["group", "cluster", "cell_type", "condition"])
    c_gene = resolve_column(df, cfg, "gene", ["gene", "feature", "symbol"])
    c_fc = resolve_column(df, cfg, "log2fc", ["log2fc", "log2FC", "avg_log2FC", "fc"])
    c_p = resolve_column(df, cfg, "pval", ["padj", "fdr", "pval", "p_val_adj"])

    fc_cut = float(cfg.get("fc_cutoff", 0.5))
    p_cut = float(cfg.get("p_cutoff", 0.05))
    top_k = int(cfg.get("top_k", 2))

    work = df.dropna(subset=[c_grp, c_gene, c_fc, c_p]).copy()
    work[c_fc] = pd.to_numeric(work[c_fc], errors="coerce")
    work[c_p] = pd.to_numeric(work[c_p], errors="coerce")
    work = work.dropna(subset=[c_fc, c_p]).reset_index(drop=True)

    groups = list(dict.fromkeys(work[c_grp].astype(str).tolist()))
    n_grp = len(groups)
    grp_to_x = {g: float(i) for i, g in enumerate(groups)}

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(max(118.0, min(176.0, 26.0 * n_grp + 22.0)), 76.0)
    else:
        default_size = (8.0, 5.0) if mode == "paper" else (10.0, 5.625)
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
    ribbon_style = str(cfg.get("ribbon_style", "top_strip" if is_editorial else "center")).lower().strip()
    use_top_strip = ribbon_style in ("top_strip", "top", "nature", "clean")
    long_hdr = use_top_strip and n_grp <= 6 and max((len(g) for g in groups), default=0) > 18

    fig.subplots_adjust(
        left=0.11 if is_editorial else 0.10,
        right=0.97,
        bottom=0.11 if is_editorial else 0.12,
        top=min(
            top_margin - (0.16 if long_hdr else (0.10 if use_top_strip else 0.04)),
            (0.76 if long_hdr else (0.83 if use_top_strip else 0.89))
            if (is_editorial and not eff_title)
            else (0.74 if long_hdr else (0.80 if mode == "paper" else 0.72)),
        ),
    )

    y_vals = work[c_fc].to_numpy(dtype=float)
    y_abs_max = max(float(np.nanpercentile(np.abs(y_vals), 99.5)) if len(y_vals) else 2.0, 0.12)
    y_max_true = max(float(np.nanmax(np.abs(y_vals))) if len(y_vals) else 2.0, y_abs_max)
    ribbon_half = 0.0 if use_top_strip else max(y_abs_max * 0.18, 0.04)
    y_lim = max(y_max_true * 1.16, y_abs_max * 1.28) if use_top_strip else (y_max_true * 1.32 + ribbon_half)

    # L1: Alternating vertical background strips
    for i, g in enumerate(groups):
        sub_y = work.loc[work[c_grp].astype(str) == g, c_fc].to_numpy(dtype=float)
        if len(sub_y) == 0:
            continue
        if use_top_strip:
            band_fc = "#F8FAFC" if (i % 2 == 0) else "#FFFFFF"
            ax.axvspan(i - 0.48, i + 0.48, facecolor=band_fc, edgecolor="none", zorder=0)
            if i > 0:
                ax.axvline(i - 0.50, color="#E2E8F0", linewidth=0.40, zorder=0)
        else:
            hi = max(float(np.nanmax(sub_y)) + ribbon_half, ribbon_half * 1.6)
            lo = min(float(np.nanmin(sub_y)) - ribbon_half, -ribbon_half * 1.6)
            ax.add_patch(
                mpatches.Rectangle(
                    (i - 0.42, lo),
                    0.84,
                    hi - lo,
                    facecolor=pal["zebra_band"],
                    edgecolor="none",
                    alpha=0.85 if (i % 2 == 0) else 0.45,
                    zorder=0,
                )
            )

    # Shift points outside central ribbon only in legacy center-ribbon mode; zero occlusion in top_strip mode
    x_pos = np.array([grp_to_x[str(g)] for g in work[c_grp]], dtype=float)
    jitter = deterministic_jitter(
        [f"{g}:{gene}" for g, gene in zip(work[c_grp], work[c_gene])],
        half_width=0.30 if use_top_strip else 0.32,
    )
    x_plot = x_pos + jitter
    if use_top_strip:
        y_plot = y_vals.copy()
        ax.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=0.50, zorder=1)
    else:
        y_plot = np.where(y_vals >= 0, y_vals + ribbon_half, y_vals - ribbon_half)

    sig_up = (work[c_p] < p_cut) & (work[c_fc] >= fc_cut)
    sig_dn = (work[c_p] < p_cut) & (work[c_fc] <= -fc_cut)
    nonsig = ~(sig_up | sig_dn)

    pt_s = (8.5 if is_editorial else 12) if mode == "paper" else 20
    # L2: Jittered scatter layers
    ax.scatter(
        x_plot[nonsig],
        y_plot[nonsig],
        s=pt_s * 0.72,
        color=pal["neutral_bg"],
        alpha=0.45 if is_editorial else 0.48,
        linewidths=0.0,
        zorder=2,
        label="Not significant",
    )
    ax.scatter(
        x_plot[sig_up],
        y_plot[sig_up],
        s=pt_s,
        color=pal["up_highlight"],
        alpha=0.86,
        linewidths=0.0,
        zorder=3,
        label=f"Up (FDR < {p_cut:g})",
    )
    ax.scatter(
        x_plot[sig_dn],
        y_plot[sig_dn],
        s=pt_s,
        color=pal["down_highlight"],
        alpha=0.86,
        linewidths=0.0,
        zorder=3,
        label=f"Down (FDR < {p_cut:g})",
    )

    # L3: Nature top-strip group headers strictly ABOVE axes box (mathematically zero label collision)
    if use_top_strip:
        bar_y = y_lim * 1.11
        header_y = y_lim * 1.15
        hdr_max_chars = 16 if long_hdr else (18 if n_grp <= 6 else 12)
        hdr_lines = 3 if long_hdr else (2 if n_grp <= 6 else 1)
        for i, g in enumerate(groups):
            bar_col = "#334155" if (i % 2 == 0) else "#64748B"
            ax.plot([i - 0.40, i + 0.40], [bar_y, bar_y], color=bar_col, linewidth=1.35, clip_on=False, zorder=5)
            ax.text(
                i,
                header_y,
                wrap_label(g, max_chars=hdr_max_chars, max_lines=hdr_lines),
                ha="center",
                va="bottom",
                fontsize=max(7.0, spec["annotation"] - (0.5 if hdr_lines >= 2 else 0.0)),
                fontweight="normal",
                color=spec["ink"],
                clip_on=False,
                zorder=6,
            )
        ax.set_xlim(-0.56, n_grp - 0.44)
        ax.set_ylim(-y_lim * 1.06, y_lim * 1.06)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.spines["bottom"].set_linewidth(0.45)
        ax.legend(
            loc="lower right",
            ncol=3,
            bbox_to_anchor=(1.0, -0.15 if mode == "paper" else -0.17),
            fontsize=spec["legend"],
            handletextpad=0.3,
            columnspacing=0.9,
            markerscale=1.05,
            frameon=False,
        )
    else:
        ribbon_colors = [cycle[i % len(cycle)] for i in range(n_grp)]
        for i, g in enumerate(groups):
            r_fill, r_stroke = editorial_fill_stroke(ribbon_colors[i], style="wash" if is_editorial else "solid")
            ax.add_patch(
                mpatches.Rectangle(
                    (i - 0.46, -ribbon_half),
                    0.92,
                    2.0 * ribbon_half,
                    facecolor=r_fill if is_editorial else ribbon_colors[i],
                    edgecolor=r_stroke if is_editorial else "#FFFFFF",
                    linewidth=0.55 if is_editorial else 0.8,
                    zorder=5,
                )
            )
            txt_col = spec["ink"] if is_editorial else ("#000000" if ribbon_colors[i] == pal["accent_2"] else "#FFFFFF")
            ax.text(
                i,
                0.0,
                wrap_label(g, max_chars=14, max_lines=2),
                ha="center",
                va="center",
                fontsize=spec["annotation"],
                fontweight="normal",
                color=txt_col,
                zorder=6,
            )
        ax.set_xlim(-0.58, n_grp - 0.42)
        ax.set_ylim(-y_lim, y_lim)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.legend(
            loc="upper right",
            ncol=3,
            bbox_to_anchor=(1.0, 1.07),
            fontsize=spec["legend"],
            handletextpad=0.3,
            columnspacing=0.9,
            markerscale=1.1,
        )
    ax.set_ylabel(
        humanize_label(cfg.get("ylabel", "Log2 fold change")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )

    # L4: Repelled Top-K up & down gene labels per group
    label_items: list[dict] = []
    work_idx = work.copy()
    work_idx["_xp"] = x_plot
    work_idx["_yp"] = y_plot
    for i, g in enumerate(groups):
        sub = work_idx[work_idx[c_grp].astype(str) == g]
        up_sub = sub[(sub[c_p] < p_cut) & (sub[c_fc] >= fc_cut)].sort_values(c_fc, ascending=False).head(top_k)
        dn_sub = sub[(sub[c_p] < p_cut) & (sub[c_fc] <= -fc_cut)].sort_values(c_fc, ascending=True).head(top_k)
        for rank_i, (_, row) in enumerate(up_sub.iterrows()):
            yp_i = float(row["_yp"])
            near_top = use_top_strip and (yp_i > y_lim * 0.72)
            label_items.append(
                {
                    "x": float(row["_xp"]),
                    "y": yp_i,
                    "text": wrap_label(row[c_gene], max_chars=14, max_lines=1),
                    "dx_pt": 14.0 if (near_top and i == 0) else (0.0 if not near_top else -14.0),
                    "dy_pt": -(10.5 + rank_i * 9.0) if near_top else (9.5 + rank_i * 11.0),
                }
            )
        for rank_i, (_, row) in enumerate(dn_sub.iterrows()):
            label_items.append(
                {
                    "x": float(row["_xp"]),
                    "y": float(row["_yp"]),
                    "text": wrap_label(row[c_gene], max_chars=14, max_lines=1),
                    "dy_pt": -(9.5 + rank_i * 11.5),
                }
            )

    repel_labels(ax, label_items, fontsize=spec["annotation"], color=spec["ink"])

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="multi_group_banded_volcano",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"group": c_grp, "gene": c_gene, "log2fc": c_fc, "pval": c_p},
        n_rows=len(work),
        semantic_colors_used=[
            "up_highlight",
            "down_highlight",
            "neutral_bg",
            "accent_1",
            "accent_2",
            "accent_3",
            "accent_4",
        ],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "multi_group_banded_volcano",
        "Multi-group banded volcano plot with central cluster ribbon and non-overlapping gene labels.",
    )
    ns = parser.parse_args()
    render_multi_group_banded_volcano(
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
