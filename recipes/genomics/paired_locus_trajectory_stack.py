#!/usr/bin/env python3
"""Danqing V5 Flagship Recipe #27: Multi-Compartment / Multi-Assay Stacked Trajectory Dynamics (`paired_locus_trajectory_stack`).

Matches Nature multi-compartment locus peak & orthogonal assay validation stacks:
  - HuBMAP Nature 2023 Fig 6e: 6 linked ETV6 peaks stacked across Duodenum / Jejunum / Ileum / Colon along pseudotime
  - Ding Lab Nature 2023 Fig 3e: ENCODE ChIP-seq / snATAC-seq / CUT&RUN stacked around TSS
Features:
  - Tightly stacked rows sharing ONE bottom X-axis and ONE unified left `fig.supylabel(...)`
  - Crisp right-side compartment/assay strip labels + clean frameless single-column legend on the far right
  - Optional rolling/lowess smoothing and SEM confidence ribbons when replicates exist.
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


def render_paired_locus_trajectory_stack(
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
    is_editorial = str(profile).lower() in ("nature", "cell", "replicate")
    is_replicate = str(profile).lower() == "replicate"

    c_x = resolve_column(df, cfg, "x", ["x", "pseudotime", "distance_bp", "position", "time"])
    c_tr = resolve_column(df, cfg, "track", ["track", "region", "compartment", "assay", "facet"])
    c_ser = resolve_column(df, cfg, "series", ["series", "peak", "element", "feature", "group"])
    c_val = resolve_column(df, cfg, "value", ["value", "accessibility", "signal", "expression", "score"])
    c_lo = resolve_column(df, cfg, "ci_low", ["ci_low", "lower"], required=False)
    c_hi = resolve_column(df, cfg, "ci_high", ["ci_high", "upper"], required=False)

    work = df.dropna(subset=[c_x, c_tr, c_ser, c_val]).copy()
    work[c_x] = pd.to_numeric(work[c_x], errors="coerce")
    work[c_val] = pd.to_numeric(work[c_val], errors="coerce")
    work = work.dropna(subset=[c_x, c_val]).reset_index(drop=True)

    tracks = list(dict.fromkeys(work[c_tr].astype(str).tolist()))
    series_list = list(dict.fromkeys(work[c_ser].astype(str).tolist()))
    n_tr = max(len(tracks), 1)
    smooth_win = int(cfg.get("smooth_window", 5))
    share_y = bool(cfg.get("share_y", True))
    vref = cfg.get("vline_x")

    qual_editorial = [
        "#C83E37", "#2B6CB0", "#2E8B7A", "#7A5699", "#D97706", "#C2185B",
        "#0E7490", "#5E8C4A",
    ]
    custom_sc = {str(k): str(v) for k, v in cfg.get("series_colors", {}).items()}
    ser_color = {
        s: custom_sc.get(s, qual_editorial[i % len(qual_editorial)] if is_editorial else cycle[i % len(cycle)])
        for i, s in enumerate(series_list)
    }
    legend_marker = str(cfg.get("legend_marker", "line")).lower()
    track_rot = float(cfg.get("track_label_rotation", 0))

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(106.0, 20.0 + n_tr * 15.5)
    else:
        default_size = (7.2, 4.8) if mode == "paper" else (10.0, 5.625)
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

    show_legend = len(series_list) > 1
    gs = gridspec.GridSpec(
        n_tr,
        1,
        figure=fig,
        hspace=0.12 if mode == "paper" else 0.16,
        left=0.14 if mode == "paper" else 0.14,
        right=0.65 if show_legend else 0.84,
        bottom=0.14 if mode == "paper" else 0.16,
        top=min(top_margin - 0.04, 0.91 if (is_editorial and not eff_title) else (0.86 if mode == "paper" else 0.77)),
    )

    g_ymin = float(work[c_val].min()) if len(work) else 0.0
    g_ymax = float(work[c_val].max()) if len(work) else 1.0
    g_pad = max((g_ymax - g_ymin) * 0.08, 0.04)

    axes: list[plt.Axes] = []
    shared_x: plt.Axes | None = None
    legend_handles = []
    for ti, tname in enumerate(tracks):
        ax = fig.add_subplot(gs[ti, 0], sharex=shared_x)
        if shared_x is None:
            shared_x = ax
        axes.append(ax)
        tsub = work[work[c_tr].astype(str) == tname]

        if vref is not None:
            ax.axvline(float(vref), color=pal["secondary_axis"], linestyle="--", linewidth=0.55, zorder=1)

        for si, sname in enumerate(series_list):
            ssub = tsub[tsub[c_ser].astype(str) == sname].sort_values(c_x)
            if len(ssub) == 0:
                continue
            # Aggregate repeated x into mean ± SEM if present
            if ssub[c_x].duplicated().any():
                agg = ssub.groupby(c_x)[c_val].agg(["mean", "sem"]).reset_index()
                xs = agg[c_x].to_numpy(dtype=float)
                ys = agg["mean"].to_numpy(dtype=float)
                se = agg["sem"].fillna(0.0).to_numpy(dtype=float)
                lo_v, hi_v = ys - 1.96 * se, ys + 1.96 * se
            else:
                xs = ssub[c_x].to_numpy(dtype=float)
                ys = ssub[c_val].to_numpy(dtype=float)
                if smooth_win > 1 and len(ys) >= smooth_win * 2:
                    ys = pd.Series(ys).rolling(smooth_win, center=True, min_periods=1).mean().to_numpy(dtype=float)
                lo_v = pd.to_numeric(ssub[c_lo], errors="coerce").to_numpy(dtype=float) if c_lo else None
                hi_v = pd.to_numeric(ssub[c_hi], errors="coerce").to_numpy(dtype=float) if c_hi else None

            col = ser_color[sname]
            use_exact_col = is_replicate or (sname in custom_sc)
            fill_c, stroke_c = (col, col) if use_exact_col else editorial_fill_stroke(col, style="wash" if is_editorial else "solid")
            if lo_v is not None and hi_v is not None and np.any(np.isfinite(lo_v)) and np.any(hi_v > lo_v):
                ax.fill_between(xs, lo_v, hi_v, color=fill_c if is_editorial else col, alpha=0.30 if is_editorial else 0.18, edgecolor="none", zorder=2)
            ln, = ax.plot(
                xs,
                ys,
                color=stroke_c if is_editorial else col,
                linewidth=1.15 if is_editorial else 1.45,
                alpha=0.95 if use_exact_col else 0.92,
                zorder=3 + si * 0.05,
                label=wrap_label(sname, max_chars=18, max_lines=1),
            )
            if ti == 0:
                if legend_marker == "circle":
                    from matplotlib.lines import Line2D
                    legend_handles.append(
                        Line2D([0], [0], marker="o", linestyle="none", markersize=5.5, markerfacecolor=stroke_c if is_editorial else col, markeredgecolor="none", label=wrap_label(sname, max_chars=18, max_lines=1))
                    )
                else:
                    legend_handles.append(ln)

        if share_y:
            ax.set_ylim(g_ymin - g_pad * 0.5, g_ymax + g_pad)
        else:
            lo_t = float(tsub[c_val].min()) if len(tsub) else 0.0
            hi_t = float(tsub[c_val].max()) if len(tsub) else 1.0
            ax.set_ylim(lo_t - 0.06 * max(hi_t - lo_t, 0.1), hi_t + 0.10 * max(hi_t - lo_t, 0.1))

        custom_yt = cfg.get("yticks")
        if isinstance(custom_yt, (list, tuple)) and len(custom_yt) >= 2:
            ax.set_yticks([float(v) for v in custom_yt])
            ax.set_yticklabels([f"{int(v)}" if abs(float(v) - round(float(v))) < 1e-6 else f"{float(v):g}" for v in custom_yt])
        else:
            ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax.tick_params(axis="y", labelsize=max(7.0, spec["annotation"] - 0.1))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # Right-side compartment label (horizontal default; 270/90 allowed for 1:1 Nature replication)
        ax.text(
            1.03 if track_rot == 0 else 1.04,
            0.5,
            wrap_label(tname, max_chars=14, max_lines=1),
            transform=ax.transAxes,
            ha="left" if track_rot == 0 else "center",
            va="center",
            rotation=track_rot,
            fontsize=max(7.0, spec["tick"] - 0.2),
            color=spec["ink"],
        )
        if ti < n_tr - 1:
            plt.setp(ax.get_xticklabels(), visible=False)
            ax.tick_params(axis="x", length=0)

    if bool(cfg.get("hide_x_ticks", False)):
        axes[-1].set_xticks([])
        axes[-1].tick_params(axis="x", length=0, labelbottom=False)
    else:
        axes[-1].xaxis.set_major_locator(plt.MaxNLocator(5))
        axes[-1].tick_params(axis="x", labelsize=max(7.0, spec["tick"] - 0.1))
    axes[-1].set_xlabel(
        humanize_label(cfg.get("xlabel", "Differentiation pseudotime")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )

    fig.supylabel(
        humanize_label(cfg.get("ylabel", "Normalized accessibility")),
        x=0.025,
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
        color=spec["ink"],
    )

    if show_legend and legend_handles:
        fig.legend(
            handles=legend_handles[:8],
            title=humanize_label(cfg.get("legend_title", "Linked peaks")),
            loc="center left",
            bbox_to_anchor=(0.79, 0.52),
            fontsize=max(7.0, spec["annotation"]),
            title_fontsize=max(7.0, spec["legend"]),
            frameon=False,
            handlelength=1.1,
            handletextpad=0.45,
            labelspacing=0.5,
        )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="paired_locus_trajectory_stack",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"x": c_x, "track": c_tr, "series": c_ser, "value": c_val},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "accent_3"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_tracks": n_tr, "n_series": len(series_list), "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "paired_locus_trajectory_stack",
        "Vertically stacked multi-compartment or multi-assay linked-peak trajectory dynamics sharing a single X-axis and unified Y-axis label.",
    )
    ns = parser.parse_args()
    render_paired_locus_trajectory_stack(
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
