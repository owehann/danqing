#!/usr/bin/env python3
"""Danqing P0 Recipe: Mirrored Butterfly Bar (`butterfly_mirrored_bar`, V-Deep Print Physics).

Replaces plain grouped bar charts with a central-label mirrored bidirectional layout:
L1 subtle zebra bands -> L2 outward mirrored bars (OKLCH wash/solid + crisp stroke) ->
L3 direct tabular value + star labels -> L4 opposing top arm headers.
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


def render_butterfly_mirrored_bar(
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

    c_cat = resolve_column(df, cfg, "category", ["category", "pathway", "feature", "label"])
    c_left = resolve_column(df, cfg, "value_left", ["value_left", "left_val", "score_left"])
    c_right = resolve_column(df, cfg, "value_right", ["value_right", "right_val", "score_right"])
    c_pleft = resolve_column(df, cfg, "pval_left", ["pval_left", "p_left", "fdr_left"], required=False)
    c_pright = resolve_column(df, cfg, "pval_right", ["pval_right", "p_right", "fdr_right"], required=False)

    work = df.copy()
    work[c_left] = pd.to_numeric(work[c_left], errors="coerce").fillna(0.0).abs()
    work[c_right] = pd.to_numeric(work[c_right], errors="coerce").fillna(0.0).abs()
    work = work.dropna(subset=[c_cat]).reset_index(drop=True)

    max_rows = int(cfg.get("max_rows", 12))
    if len(work) > max_rows:
        work["_mag"] = work[c_left] + work[c_right]
        work = work.sort_values("_mag", ascending=False).head(max_rows).drop(columns=["_mag"])
    work = work.iloc[::-1].reset_index(drop=True)

    n_rows = len(work)
    y = np.arange(n_rows, dtype=float)
    left_vals = work[c_left].to_numpy(dtype=float)
    right_vals = work[c_right].to_numpy(dtype=float)

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(135.0, max(56.0, 9.0 * n_rows + 22.0))
    else:
        default_size = (7.2, max(4.1, 0.40 * n_rows + 1.4)) if mode == "paper" else (10.0, 5.625)
    figsize = parse_aspect(cfg.get("aspect", {}).get(mode, ""), default_size)
    fig = plt.figure(figsize=figsize, dpi=dpi)

    left_label = humanize_label(cfg.get("left_title") or cfg.get("left_label") or "Control / Downregulated Arm", max_chars=34)
    right_label = humanize_label(cfg.get("right_title") or cfg.get("right_label") or "Treatment / Enriched Arm", max_chars=34)
    x_label_l = humanize_label(cfg.get("left_xlabel", "Magnitude"), max_chars=28)
    x_label_r = humanize_label(cfg.get("right_xlabel", "Magnitude"), max_chars=28)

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
        3,
        figure=fig,
        width_ratios=[1.0, 0.96 if mode == "paper" else 0.98, 1.0],
        wspace=0.04,
        left=0.05,
        right=0.95,
        bottom=0.16 if mode == "paper" else 0.15,
        top=min(top_margin - (0.09 if (panel_tag or cfg.get("panel_tag")) else 0.05), 0.83 if (is_editorial and not eff_title) else (0.82 if mode == "paper" else 0.78)),
    )

    ax_l = fig.add_subplot(gs[0, 0])
    ax_c = fig.add_subplot(gs[0, 1], sharey=ax_l)
    ax_r = fig.add_subplot(gs[0, 2], sharey=ax_l)

    max_v = max(float(np.nanmax(left_vals)) if n_rows else 1.0, float(np.nanmax(right_vals)) if n_rows else 1.0, 1e-6)
    xlim_max = max_v * 1.26

    # L1: Subtle alternating zebra stripes across all 3 tracks
    for idx in range(n_rows):
        if idx % 2 == 1:
            for ax in (ax_l, ax_c, ax_r):
                ax.axhspan(idx - 0.48, idx + 0.48, color=pal["zebra_band"], zorder=0)

    # L2: Outward mirrored bars (hollow/wash editorial fill + crisp stroke in nature/cell profile)
    bar_h = 0.56 if is_editorial else 0.62
    l_fill, l_edge = editorial_fill_stroke(pal["down_highlight"], style="wash" if is_editorial else "solid")
    r_fill, r_edge = editorial_fill_stroke(pal["up_highlight"], style="wash" if is_editorial else "solid")
    ax_l.barh(
        y,
        left_vals,
        height=bar_h,
        color=l_fill if is_editorial else pal["down_highlight"],
        edgecolor=l_edge if is_editorial else "none",
        linewidth=0.65 if is_editorial else 0.0,
        zorder=2,
    )
    ax_r.barh(
        y,
        right_vals,
        height=bar_h,
        color=r_fill if is_editorial else pal["up_highlight"],
        edgecolor=r_edge if is_editorial else "none",
        linewidth=0.65 if is_editorial else 0.0,
        zorder=2,
    )

    ax_l.set_xlim(xlim_max, 0.0)
    ax_r.set_xlim(0.0, xlim_max)
    ax_l.set_ylim(-0.6, n_rows - 0.4)

    for ax in (ax_l, ax_r):
        ax.spines["top"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.set_visible(False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax_l.spines["right"].set_visible(True)
    ax_l.spines["right"].set_color(pal["secondary_axis"])
    ax_r.spines["left"].set_visible(True)
    ax_r.spines["left"].set_color(pal["secondary_axis"])

    ax_c.set_xlim(0.0, 1.0)
    ax_c.axis("off")
    max_ch = 24 if mode == "paper" else 20
    for idx, raw_cat in enumerate(work[c_cat].tolist()):
        ax_c.text(
            0.5,
            idx,
            wrap_label(raw_cat, max_chars=max_ch, max_lines=2),
            ha="center",
            va="center",
            fontsize=spec["annotation"],
            fontweight="normal",
            color=spec["ink"],
            zorder=4,
        )

    offset = xlim_max * 0.035
    fmt_num = (lambda v: f"{v:.2f}") if max_v < 1.0 else (lambda v: f"{v:.1f}")
    for idx in range(n_rows):
        lv = left_vals[idx]
        rv = right_vals[idx]
        sl = p_to_stars(work[c_pleft].iloc[idx]) if c_pleft else ""
        sr = p_to_stars(work[c_pright].iloc[idx]) if c_pright else ""
        txt_l = f"{sl} {fmt_num(lv)}".strip() if lv > 0 else "0"
        txt_r = f"{fmt_num(rv)} {sr}".strip() if rv > 0 else "0"
        ax_l.text(lv + offset, idx, txt_l, ha="right", va="center", fontsize=spec["annotation"], fontweight="normal", color=spec["ink"], zorder=5)
        ax_r.text(rv + offset, idx, txt_r, ha="left", va="center", fontsize=spec["annotation"], fontweight="normal", color=spec["ink"], zorder=5)

    ax_l.set_title(left_label, fontsize=spec["axis_title"], fontweight="normal" if is_editorial else "bold", color=l_edge, pad=7)
    ax_r.set_title(right_label, fontsize=spec["axis_title"], fontweight="normal" if is_editorial else "bold", color=r_edge, pad=7)
    if x_label_l == x_label_r and x_label_l:
        fig.text(
            0.5,
            0.025,
            x_label_l,
            ha="center",
            va="bottom",
            fontsize=spec["axis_title"],
            fontweight="normal" if mode == "paper" else "bold",
            color=spec["ink"],
        )
    else:
        ax_l.set_xlabel(x_label_l, fontsize=spec["axis_title"], fontweight="normal" if mode == "paper" else "bold")
        ax_r.set_xlabel(x_label_r, fontsize=spec["axis_title"], fontweight="normal" if mode == "paper" else "bold")

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="butterfly_mirrored_bar",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={
            "category": c_cat,
            "value_left": c_left,
            "value_right": c_right,
            "pval_left": c_pleft,
            "pval_right": c_pright,
        },
        n_rows=n_rows,
        semantic_colors_used=["up_highlight", "down_highlight", "neutral_bg", "zebra_band"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "butterfly_mirrored_bar",
        "Symmetric bidirectional butterfly bar plot replacing plain grouped bars.",
    )
    ns = parser.parse_args()
    render_butterfly_mirrored_bar(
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
