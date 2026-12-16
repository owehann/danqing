#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: Multi-Modal UpSet Intersection Diagram (`upset_multimodal_overlap`).

Modern Nature replacement for overcrowded 4-6-set Venn diagrams (assay overlap, shared peaks, multi-cohort DEGs):
  L1: Top vertical intersection-size bars with direct integer counts (sorted descending)
  L2: Bottom pixel-aligned dot-and-connecting-line membership matrix (`sharex=True`)
  L3: Left horizontal set-size bars (`sharey=True`) with direct totals.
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
    parse_aspect,
    resolve_column,
    set_figure_titles,
    wrap_label,
)


def _extract_intersections(df: pd.DataFrame, cfg: dict) -> tuple[list[str], list[tuple[tuple[str, ...], int]], dict[str, int]]:
    """Support BOTH pre-aggregated (`sets`, `count`) AND long membership (`item_id`, `set_name`, `present`)."""
    cols_low = {c.lower(): c for c in df.columns}
    if "sets" in cols_low and ("count" in cols_low or "size" in cols_low):
        c_sets = cols_low["sets"]
        c_cnt = cols_low.get("count") or cols_low["size"]
        inter_map: dict[tuple[str, ...], int] = {}
        set_totals: dict[str, int] = {}
        for _, r in df.dropna(subset=[c_sets, c_cnt]).iterrows():
            cnt = int(round(float(r[c_cnt])))
            if cnt <= 0:
                continue
            members = tuple(sorted({s.strip() for s in str(r[c_sets]).replace("&", "|").replace(";", "|").split("|") if s.strip()}))
            if not members:
                continue
            inter_map[members] = inter_map.get(members, 0) + cnt
            for m in members:
                set_totals[m] = set_totals.get(m, 0) + cnt
        set_names = sorted(set_totals.keys(), key=lambda s: set_totals[s], reverse=True)
        inters = sorted(inter_map.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
        return set_names, inters, set_totals

    c_item = resolve_column(df, cfg, "item_id", ["item_id", "sample_id", "piece_id", "gene", "id"])
    c_set = resolve_column(df, cfg, "set_name", ["set_name", "assay", "modality", "cohort", "set"])
    c_pres = resolve_column(df, cfg, "present", ["present", "member", "value", "has_assay"], required=False)

    work = df.dropna(subset=[c_item, c_set]).copy()
    if c_pres:
        mask = work[c_pres].astype(str).str.strip().str.lower().isin(("1", "1.0", "true", "yes", "y"))
        work = work[mask]

    set_totals = work.groupby(c_set)[c_item].nunique().to_dict()
    set_names = sorted([str(k) for k in set_totals.keys()], key=lambda s: set_totals[s], reverse=True)
    by_item = work.groupby(c_item)[c_set].apply(lambda s: tuple(sorted({str(x) for x in s})))
    inter_counts = by_item.value_counts().to_dict()
    inters = sorted([(k, int(v)) for k, v in inter_counts.items() if len(k) > 0], key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    return set_names, inters, {str(k): int(v) for k, v in set_totals.items()}


def render_upset_multimodal_overlap(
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

    set_names, inters, set_totals = _extract_intersections(df, cfg)
    max_inter = int(cfg.get("max_intersections", 10))
    inters = inters[:max_inter]
    n_sets = max(len(set_names), 1)
    n_int = max(len(inters), 1)

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(142.0, 74.0 + max(0, n_sets - 4) * 5.0)
    else:
        default_size = (8.0, 4.8) if mode == "paper" else (10.0, 5.625)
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
        2,
        2,
        figure=fig,
        height_ratios=[1.55, max(0.75, 0.22 * n_sets)],
        width_ratios=[0.36, 1.0],
        hspace=0.08,
        wspace=0.28 if mode == "paper" else 0.30,
        left=0.06,
        right=0.97,
        bottom=0.14 if mode == "paper" else 0.16,
        top=min(top_margin - 0.04, 0.90 if (is_editorial and not eff_title) else (0.85 if mode == "paper" else 0.77)),
    )
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_mat = fig.add_subplot(gs[1, 1], sharex=ax_bar)
    ax_set = fig.add_subplot(gs[1, 0], sharey=ax_mat)

    # L1: Top intersection vertical bars
    counts = [c for _, c in inters]
    max_c = max(counts) if counts else 1
    bar_fill, bar_edge = editorial_fill_stroke(pal["down_highlight"], style="wash" if is_editorial else "solid")
    hi_fill, hi_edge = editorial_fill_stroke(pal["up_highlight"], style="wash" if is_editorial else "solid")
    # Highlight the full-intersection (all sets) bar in up_highlight crimson if present
    xs = np.arange(n_int)
    for xi, (members, cnt) in enumerate(inters):
        is_all = len(members) == n_sets
        ax_bar.bar(
            xi,
            cnt,
            width=0.60,
            color=(hi_fill if is_editorial else pal["up_highlight"]) if is_all else (bar_fill if is_editorial else pal["down_highlight"]),
            edgecolor=(hi_edge if is_all else bar_edge) if is_editorial else "none",
            linewidth=0.65 if is_editorial else 0.0,
            zorder=3,
        )
        ax_bar.text(
            xi,
            cnt + max_c * 0.035,
            str(cnt),
            ha="center",
            va="bottom",
            fontsize=max(7.0, spec["annotation"]),
            color=spec["ink"],
            zorder=5,
        )
    ax_bar.set_ylim(0.0, max_c * 1.24)
    ax_bar.set_xlim(-0.6, n_int - 0.4)
    ax_bar.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax_bar.set_ylabel(
        humanize_label(cfg.get("inter_ylabel", "Intersection size")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )
    plt.setp(ax_bar.get_xticklabels(), visible=False)
    ax_bar.tick_params(axis="x", length=0)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # L2: Bottom dot-and-connecting-line intersection matrix
    for si in range(n_sets):
        if si % 2 == 1:
            ax_mat.axhspan(si - 0.46, si + 0.46, color=pal["zebra_band"], zorder=0)
    dot_s = 34 if mode == "paper" else 56
    for xi, (members, _) in enumerate(inters):
        m_set = set(members)
        is_all = len(members) == n_sets
        act_y = [si for si, sname in enumerate(set_names) if sname in m_set]
        inact_y = [si for si, sname in enumerate(set_names) if sname not in m_set]
        if inact_y:
            ax_mat.scatter([xi] * len(inact_y), inact_y, s=dot_s * 0.72, color="#CBD5E1", edgecolor="none", zorder=2)
        if len(act_y) >= 2:
            ax_mat.plot(
                [xi, xi],
                [min(act_y), max(act_y)],
                color=hi_edge if is_all else spec["ink"],
                linewidth=1.3 if mode == "paper" else 1.8,
                zorder=3,
            )
        if act_y:
            ax_mat.scatter(
                [xi] * len(act_y),
                act_y,
                s=dot_s,
                color=hi_edge if is_all else spec["ink"],
                edgecolor="none",
                zorder=4,
            )
    ax_mat.set_ylim(n_sets - 0.5, -0.5)
    ax_mat.set_yticks(range(n_sets))
    ax_mat.set_yticklabels([wrap_label(s, max_chars=16, max_lines=1) for s in set_names], fontsize=spec["tick"])
    ax_mat.tick_params(axis="y", length=0, pad=5)
    ax_mat.set_xticks([])
    for sp in ax_mat.spines.values():
        sp.set_visible(False)

    # L3: Left horizontal set-size bars (inverted x-axis pointing left toward matrix labels)
    tot_vals = [set_totals[s] for s in set_names]
    max_t = max(tot_vals) if tot_vals else 1
    set_fill, set_edge = editorial_fill_stroke(pal["accent_1"], style="wash" if is_editorial else "solid")
    ax_set.barh(
        np.arange(n_sets),
        tot_vals,
        height=0.56,
        color=set_fill if is_editorial else pal["accent_1"],
        edgecolor=set_edge if is_editorial else "none",
        linewidth=0.55 if is_editorial else 0.0,
        zorder=2,
    )
    for si, tv in enumerate(tot_vals):
        ax_set.text(tv + max_t * 0.05, si, str(tv), ha="right", va="center", fontsize=max(7.0, spec["annotation"]), color=spec["ink"])
    ax_set.set_xlim(max_t * 1.38, 0.0)
    ax_set.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax_set.set_xlabel(humanize_label(cfg.get("set_xlabel", "Set size")), fontsize=spec["axis_title"], fontweight="normal" if mode == "paper" else "bold")
    plt.setp(ax_set.get_yticklabels(), visible=False)
    ax_set.tick_params(axis="y", length=0)
    ax_set.spines["top"].set_visible(False)
    ax_set.spines["left"].set_visible(False)
    ax_set.spines["right"].set_visible(True)
    ax_set.spines["right"].set_color(pal["secondary_axis"])

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="upset_multimodal_overlap",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"sets": set_names, "n_intersections": n_int},
        n_rows=len(df),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_sets": n_sets, "n_intersections": n_int, "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "upset_multimodal_overlap",
        "Publication-grade UpSet intersection chart for multi-omic assays, peaks, or DEG overlaps.",
    )
    ns = parser.parse_args()
    render_upset_multimodal_overlap(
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
