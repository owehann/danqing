#!/usr/bin/env python3
"""Danqing P0 Recipe: Multi-Track Aligned Composite (`multi_track_aligned_composite`).

Locks identical discrete Y-axis ordering & row centers across 4 horizontally fused tracks:
[Track 1: Category ribbon 5%] + [Track 2: Main bubble matrix 53%]
+ [Track 3: Horizontal gene/sample count bars 20%] + [Track 4: Effect-size lollipop + CI 22%].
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


def render_multi_track_aligned_composite(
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

    c_feat = resolve_column(df, cfg, "feature", ["feature", "pathway", "term"])
    c_cat = resolve_column(df, cfg, "category", ["category", "class", "module"])
    c_grp = resolve_column(df, cfg, "group", ["group", "cohort", "arm"])
    c_score = resolve_column(df, cfg, "score", ["score", "nes", "zscore"])
    c_pval = resolve_column(df, cfg, "pval", ["pval", "padj", "fdr"])
    c_cnt = resolve_column(df, cfg, "count", ["count", "n_genes", "n_samples"])
    c_eff = resolve_column(df, cfg, "effect", ["effect", "beta", "log_hr"])
    c_lo = resolve_column(df, cfg, "ci_low", ["ci_low", "lower"], required=False)
    c_hi = resolve_column(df, cfg, "ci_high", ["ci_high", "upper"], required=False)

    work = df.dropna(subset=[c_feat, c_cat, c_grp, c_score]).copy()
    for col in (c_score, c_pval, c_cnt, c_eff):
        work[col] = pd.to_numeric(work[col], errors="coerce")

    # Feature-level summary (optionally preserve input order for cross-panel alignment)
    feat_order = list(dict.fromkeys(work[c_feat].astype(str).tolist()))
    feat_df = (
        work.groupby(c_feat, as_index=False, sort=False)
        .agg(
            cat=(c_cat, "first"),
            cnt=(c_cnt, "mean"),
            eff=(c_eff, "mean"),
            lo=(c_lo, "mean") if c_lo else (c_eff, "mean"),
            hi=(c_hi, "mean") if c_hi else (c_eff, "mean"),
        )
    )
    if bool(cfg.get("preserve_order", False)):
        feat_df["_ord"] = feat_df[c_feat].astype(str).map({f: i for i, f in enumerate(feat_order)})
        feat_df = feat_df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    else:
        feat_df = feat_df.sort_values(["cat", "eff"], ascending=[True, False]).reset_index(drop=True)
    max_feats = int(cfg.get("max_features", 10))
    if len(feat_df) > max_feats:
        feat_df = feat_df.head(max_feats).reset_index(drop=True)

    features = feat_df[c_feat].astype(str).tolist()
    groups = list(dict.fromkeys(work[c_grp].astype(str).tolist()))
    categories = list(dict.fromkeys(feat_df["cat"].astype(str).tolist()))
    # Use orthogonal accent palette so Tier/Class blocks never visually collide with the red/blue diverging dotplot
    ortho_cycle = [pal["accent_1"], pal["accent_2"], pal["accent_3"], pal["accent_4"]]
    cat_color = {c: ortho_cycle[i % len(ortho_cycle)] for i, c in enumerate(categories)}

    f_to_y = {f: i for i, f in enumerate(features)}
    g_to_x = {g: i for i, g in enumerate(groups)}
    n_f = len(features)

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(146.0, max(68.0, 8.2 * n_f + 22.0))
    else:
        default_size = (8.6, 5.2) if mode == "paper" else (10.0, 5.625)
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
        5,
        figure=fig,
        width_ratios=[0.06, 0.50, 0.19, 0.21, 0.04],
        wspace=0.14,
        left=0.24 if is_editorial else (0.25 if mode == "paper" else 0.28),
        right=0.91 if is_editorial else 0.92,
        bottom=0.26 if mode == "paper" else 0.24,
        top=min(top_margin - 0.05, 0.89 if (is_editorial and not eff_title) else (0.85 if mode == "paper" else 0.78)),
    )

    ax_cat = fig.add_subplot(gs[0, 0])
    ax_bub = fig.add_subplot(gs[0, 1], sharey=ax_cat)
    ax_bar = fig.add_subplot(gs[0, 2], sharey=ax_cat)
    ax_eff = fig.add_subplot(gs[0, 3], sharey=ax_cat)
    cax = fig.add_subplot(gs[0, 4])

    # Track 1: Category color ribbon (holds shared Y feature labels on the left)
    for i, row in feat_df.iterrows():
        ax_cat.add_patch(
            mpatches.Rectangle(
                (0.0, i - 0.44),
                1.0,
                0.88,
                facecolor=cat_color[str(row["cat"])],
                edgecolor="#FFFFFF",
                linewidth=0.6,
            )
        )
    ax_cat.set_xlim(0.0, 1.0)
    ax_cat.set_ylim(n_f - 0.5, -0.5)
    ax_cat.set_yticks(range(n_f))
    ax_cat.set_yticklabels(
        [wrap_label(f, max_chars=24, max_lines=2) for f in features],
        fontsize=spec["tick"],
        fontweight="normal",
    )
    ax_cat.set_xticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax_cat.spines[sp].set_visible(False)
    ax_cat.tick_params(axis="y", length=0, pad=5)
    ax_cat.set_title(str(cfg.get("class_title", "Tier")), fontsize=max(7.0, spec["annotation"]), fontweight="normal", pad=6)
    if len(categories) >= 2:
        cat_handles = [
            mpatches.Patch(facecolor=cat_color[c], edgecolor="none", label=wrap_label(c, max_chars=20, max_lines=1))
            for c in categories
        ]
        fig.legend(
            handles=cat_handles,
            loc="lower left",
            bbox_to_anchor=(0.02, 0.01),
            ncol=min(len(categories), 3),
            fontsize=max(7.0, spec["annotation"]),
            frameon=False,
            handlelength=0.9,
            handletextpad=0.4,
            columnspacing=0.9,
        )

    # Track 2: Main bubble / dot matrix
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "danqing_bubble_div",
        [pal["down_highlight"], "#F8FAFC", pal["up_highlight"]],
    )
    sc_vals = work[c_score].to_numpy(dtype=float)
    s_lim = max(float(np.nanmax(np.abs(sc_vals))) if np.any(np.isfinite(sc_vals)) else 1.5, 0.5)
    norm = mcolors.TwoSlopeNorm(vmin=-s_lim, vcenter=0.0, vmax=s_lim)

    sub_w = work[work[c_feat].astype(str).isin(f_to_y)].copy()
    bx = [g_to_x[str(g)] for g in sub_w[c_grp]]
    by = [f_to_y[str(f)] for f in sub_w[c_feat]]
    bp = np.clip(sub_w[c_pval].fillna(1.0).to_numpy(dtype=float), 1e-12, 1.0)
    neg_lp = -np.log10(bp)
    max_nlp = max(float(np.nanmax(neg_lp)) if len(neg_lp) else 2.0, 1.0)
    sizes = (28.0 + 145.0 * (neg_lp / max_nlp)) * (0.72 if is_editorial else (0.85 if mode == "paper" else 1.15))
    sc = ax_bub.scatter(
        bx,
        by,
        s=sizes,
        c=sub_w[c_score].to_numpy(dtype=float),
        cmap=cmap,
        norm=norm,
        edgecolors=spec["ink"],
        linewidths=0.40 if is_editorial else 0.45,
        zorder=3,
    )
    for row_i in range(n_f):
        ax_bub.axhline(row_i, color=pal["zebra_band"], linewidth=0.55 if is_editorial else 0.7, zorder=0)
    ax_bub.set_xlim(-0.6, len(groups) - 0.4)
    ax_bub.set_xticks(range(len(groups)))
    ax_bub.set_xticklabels(
        [wrap_label(g, max_chars=16, max_lines=1) for g in groups],
        rotation=30,
        ha="right",
        fontsize=spec["tick"],
        fontweight="normal",
    )
    ax_bub.set_title(
        humanize_label(cfg.get("main_track_title", "Enrichment Activity")),
        fontsize=spec["axis_title"],
        fontweight="normal" if (mode == "paper" and is_editorial) else "bold",
        pad=5,
    )

    # Track 3: Horizontal gene/sample count bars
    cnt_vals = feat_df["cnt"].fillna(0.0).to_numpy(dtype=float)
    cnt_max = max(float(np.nanmax(cnt_vals)) if n_f else 1.0, 1.0)
    b_fill, b_stroke = editorial_fill_stroke(pal["down_highlight"], style="wash" if is_editorial else "solid")
    ax_bar.barh(
        np.arange(n_f),
        cnt_vals,
        height=0.58,
        color=b_fill if is_editorial else pal["neutral_bg"],
        edgecolor=b_stroke if is_editorial else "none",
        linewidth=0.45 if is_editorial else 0.0,
        zorder=2,
    )
    for idx, val in enumerate(cnt_vals):
        ax_bar.text(
            val + cnt_max * 0.04,
            idx,
            f"{int(round(val))}",
            ha="left",
            va="center",
            fontsize=spec["annotation"],
            fontweight="normal",
            color=spec["ink"],
            zorder=4,
        )
    ax_bar.set_xlim(0.0, cnt_max * 1.42)
    ax_bar.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax_bar.set_xlabel(humanize_label(cfg.get("count_xlabel") or cfg.get("count_label") or "Count"), fontsize=spec["axis_title"], fontweight="normal")
    ax_bar.set_title(humanize_label(cfg.get("count_title", "Size")), fontsize=spec["axis_title"], fontweight="normal" if (mode == "paper" and is_editorial) else "bold", pad=5)

    # Track 4: Effect-size lollipop + 95% CI error bars
    eff_series = feat_df["eff"].fillna(0.0)
    eff_vals = eff_series.to_numpy(dtype=float)
    lo_vals = feat_df["lo"].fillna(eff_series).to_numpy(dtype=float)
    hi_vals = feat_df["hi"].fillna(eff_series).to_numpy(dtype=float)
    ax_eff.axvline(0.0, color=pal["secondary_axis"], linestyle="--", linewidth=0.55 if is_editorial else 0.75, zorder=1)
    for idx in range(n_f):
        ev = eff_vals[idx]
        col = pal["up_highlight"] if ev >= 0 else pal["down_highlight"]
        ax_eff.hlines(idx, 0.0, ev, color=col, linewidth=0.9 if is_editorial else 1.2, alpha=0.65, zorder=2)
        if c_lo and c_hi and hi_vals[idx] > lo_vals[idx]:
            ax_eff.plot([lo_vals[idx], hi_vals[idx]], [idx, idx], color=spec["ink"], linewidth=0.7 if is_editorial else 0.9, zorder=3)
        ax_eff.scatter([ev], [idx], s=(24 if is_editorial else 34) if mode == "paper" else 48, color=col, edgecolor=spec["ink"], linewidths=0.40, zorder=4)
    e_min = min(float(np.nanmin(lo_vals)), -0.3)
    e_max = max(float(np.nanmax(hi_vals)), 0.3)
    pad = (e_max - e_min) * 0.16
    ax_eff.set_xlim(e_min - pad, e_max + pad)
    ax_eff.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax_eff.set_xlabel(humanize_label(cfg.get("effect_xlabel") or cfg.get("effect_label") or "Effect (95% CI)"), fontsize=spec["axis_title"], fontweight="normal")
    ax_eff.set_title(humanize_label(cfg.get("effect_title", "Effect Size")), fontsize=spec["axis_title"], fontweight="normal" if (mode == "paper" and is_editorial) else "bold", pad=5)

    # Hide redundant internal Y ticks/labels on tracks 2-4
    for ax in (ax_bub, ax_bar, ax_eff):
        plt.setp(ax.get_yticklabels(), visible=False)
        ax.tick_params(axis="y", length=0)

    cb = fig.colorbar(sc, cax=cax)
    cb.set_label(humanize_label(cfg.get("cbar_label") or cfg.get("score_label") or "Score"), fontsize=spec["legend"], fontweight="normal")
    cb.ax.tick_params(labelsize=spec["tick"])
    cb.outline.set_linewidth(0.45 if is_editorial else 0.6)

    # Explicit compact dot-size legend (-log10 P) at bottom-right clear of x-ticks
    sz_vals = [max(1.0, round(max_nlp * f)) for f in (0.25, 0.60, 1.0)]
    sz_vals = sorted(set(int(v) for v in sz_vals))
    if len(sz_vals) >= 2:
        scale_fac = 0.72 if is_editorial else (0.85 if mode == "paper" else 1.15)
        sz_handles = [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                markersize=float(np.sqrt((28.0 + 145.0 * (v / max_nlp)) * scale_fac)),
                markerfacecolor="#E2E8F0",
                markeredgecolor=spec["ink"],
                markeredgewidth=0.45,
                label=f"{v}",
            )
            for v in sz_vals
        ]
        fig.legend(
            handles=sz_handles,
            title="−log10 P:",
            loc="lower right",
            bbox_to_anchor=(0.98, 0.008),
            ncol=len(sz_handles),
            fontsize=max(7.0, spec["annotation"]),
            title_fontsize=max(7.0, spec["annotation"]),
            frameon=False,
            handletextpad=0.25,
            columnspacing=0.65,
            borderaxespad=0.0,
        )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="multi_track_aligned_composite",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={
            "feature": c_feat,
            "category": c_cat,
            "group": c_grp,
            "score": c_score,
            "pval": c_pval,
            "count": c_cnt,
            "effect": c_eff,
            "ci_low": c_lo,
            "ci_high": c_hi,
        },
        n_rows=len(sub_w),
        semantic_colors_used=["up_highlight", "down_highlight", "neutral_bg", "accent_1", "accent_2", "accent_3"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_features": n_f, "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "multi_track_aligned_composite",
        "4-track pixel-aligned composite (category ribbon + bubble matrix + count bar + effect CI).",
    )
    ns = parser.parse_args()
    render_multi_track_aligned_composite(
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
