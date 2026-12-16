#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: Block-Grouped / Clustered Annotated Multi-Omics Heatmap (`clustered_annotated_heatmap`).

Nature / Cell high-density atlas plate (e.g. Ding Lab Nature 2023 Fig. 3a 11-cancer x prioritized regulons):
  L1: Optional top per-column numeric bar track (e.g. log2[target genes] or sample size)
  L2: Central diverging/sequential heatmap with optional hierarchical clustering (`scipy.cluster.hierarchy`)
      and clean white block dividers across `col_group` / `row_group`
  L3: Bottom discrete column annotation strip (`col_ann`, e.g. Cancer-specific vs Tissue-specific)
      + optional right row annotation strip (`row_ann`) + right-side colorbar & high-contrast swatch legends.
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
from scipy.cluster.hierarchy import leaves_list, linkage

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


def _cluster_order(mat: np.ndarray, labels: list[str]) -> list[str]:
    if len(labels) < 3:
        return labels
    clean = np.nan_to_num(mat, nan=0.0)
    if float(np.std(clean)) < 1e-12:
        return labels
    try:
        z = linkage(clean, method="average", metric="euclidean")
        return [labels[i] for i in leaves_list(z)]
    except Exception:
        return labels


def render_clustered_annotated_heatmap(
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

    c_row = resolve_column(df, cfg, "row_id", ["row_id", "cancer", "row_var", "sample_group"])
    c_col = resolve_column(df, cfg, "col_id", ["col_id", "regulon", "feature", "gene"])
    c_val = resolve_column(df, cfg, "value", ["value", "zscore", "score", "auc_scaled"])
    c_rg = resolve_column(df, cfg, "row_group", ["row_group", "row_block"], required=False)
    c_cg = resolve_column(df, cfg, "col_group", ["col_group", "col_block"], required=False)
    c_tbar = resolve_column(df, cfg, "top_bar", ["top_bar", "log2_targets", "n_targets"], required=False)
    c_cann = resolve_column(df, cfg, "col_ann", ["col_ann", "regulon_type", "col_class"], required=False)
    c_rann = resolve_column(df, cfg, "row_ann", ["row_ann", "row_class", "compartment"], required=False)

    work = df.dropna(subset=[c_row, c_col, c_val]).copy()
    work[c_val] = pd.to_numeric(work[c_val], errors="coerce")
    work = work.dropna(subset=[c_val]).reset_index(drop=True)

    piv = work.pivot_table(index=c_row, columns=c_col, values=c_val, aggfunc="mean")
    row_meta = work.groupby(c_row, as_index=True, sort=False).first()
    col_meta = work.groupby(c_col, as_index=True, sort=False).first()

    # Order rows (within row_group if given, else cluster or preserve)
    do_cluster_rows = bool(cfg.get("cluster_rows", True))
    do_cluster_cols = bool(cfg.get("cluster_cols", True))

    if c_rg and c_rg in row_meta.columns:
        row_order: list[str] = []
        row_breaks: list[int] = []
        for rg in dict.fromkeys(row_meta[c_rg].astype(str).tolist()):
            members = [str(r) for r in piv.index if str(row_meta.loc[r, c_rg]) == rg]
            if do_cluster_rows and len(members) >= 3:
                members = _cluster_order(piv.loc[members].to_numpy(dtype=float), members)
            row_order.extend(members)
            row_breaks.append(len(row_order))
        row_breaks = row_breaks[:-1]
    else:
        row_order = [str(r) for r in piv.index]
        if do_cluster_rows:
            row_order = _cluster_order(piv.to_numpy(dtype=float), row_order)
        row_breaks = []

    if c_cg and c_cg in col_meta.columns:
        col_order: list[str] = []
        col_breaks: list[int] = []
        for cg in dict.fromkeys(col_meta[c_cg].astype(str).tolist()):
            members = [str(c) for c in piv.columns if str(col_meta.loc[c, c_cg]) == cg]
            if do_cluster_cols and len(members) >= 3:
                members = _cluster_order(piv[members].T.to_numpy(dtype=float), members)
            col_order.extend(members)
            col_breaks.append(len(col_order))
        col_breaks = col_breaks[:-1]
    else:
        col_order = [str(c) for c in piv.columns]
        if do_cluster_cols:
            col_order = _cluster_order(piv.T.to_numpy(dtype=float), col_order)
        col_breaks = []

    piv = piv.reindex(index=row_order, columns=col_order)
    n_r, n_c = piv.shape
    has_tbar = bool(c_tbar and c_tbar in col_meta.columns)
    has_cann = bool(c_cann and c_cann in col_meta.columns)
    has_rann = bool(c_rann and c_rann in row_meta.columns)

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(176.0, max(78.0, 5.2 * n_r + 38.0))
    else:
        default_size = (8.8, 5.4) if mode == "paper" else (10.0, 5.625)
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

    h_ratios = []
    if has_tbar:
        h_ratios.append(0.32)
    h_ratios.append(1.0)
    if has_cann:
        h_ratios.append(0.11)

    w_ratios = [1.0]
    if has_rann:
        w_ratios.append(0.045)
    w_ratios.append(0.032)

    rot = 90 if n_c >= 18 else 42
    has_bottom_leg = has_cann or has_rann
    gs = gridspec.GridSpec(
        len(h_ratios),
        len(w_ratios),
        figure=fig,
        height_ratios=h_ratios,
        width_ratios=w_ratios,
        hspace=0.06,
        wspace=0.05,
        left=0.14 if is_editorial else 0.16,
        right=0.84 if (has_cann or has_rann) else 0.88,
        bottom=0.30 if (rot == 90 and has_bottom_leg) else (0.26 if has_bottom_leg else 0.20),
        top=min(top_margin - 0.04, 0.90 if (is_editorial and not eff_title) else (0.85 if mode == "paper" else 0.77)),
    )

    r_idx = 0
    ax_tbar = None
    if has_tbar:
        ax_tbar = fig.add_subplot(gs[r_idx, 0])
        r_idx += 1
    ax_hm = fig.add_subplot(gs[r_idx, 0], sharex=ax_tbar)
    ax_rann = fig.add_subplot(gs[r_idx, 1], sharey=ax_hm) if has_rann else None
    cax = fig.add_subplot(gs[r_idx, -1])
    hm_row_idx = r_idx
    r_idx += 1
    ax_cann = fig.add_subplot(gs[r_idx, 0], sharex=ax_hm) if has_cann else None

    qual_editorial = [
        "#2E8B7A", "#C83E37", "#3B719F", "#D48A2C", "#7A5699", "#C26685",
        "#5E8C4A", "#A86442", "#4A7B9D", "#64748B",
    ]

    # L1: Top numeric bar track
    if ax_tbar is not None and c_tbar is not None:
        tb_vals = pd.to_numeric(col_meta.reindex(col_order)[c_tbar], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        tb_fill, tb_stroke = editorial_fill_stroke(spec["ink"] if is_editorial else pal["accent_1"], style="solid")
        ax_tbar.bar(np.arange(n_c), tb_vals, width=0.76, color="#334155" if is_editorial else tb_fill, edgecolor="none", zorder=2)
        ax_tbar.set_ylabel(
            humanize_label(cfg.get("top_bar_ylabel", c_tbar), max_chars=16),
            fontsize=max(7.0, spec["annotation"]),
            fontweight="normal",
        )
        ax_tbar.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax_tbar.tick_params(axis="y", labelsize=max(7.0, spec["annotation"]))
        plt.setp(ax_tbar.get_xticklabels(), visible=False)
        ax_tbar.tick_params(axis="x", length=0)
        for sp in ("top", "right"):
            ax_tbar.spines[sp].set_visible(False)

    # L2: Main matrix (vector rectangles when <= 1200 cells for lossless SVG recolor, else crisp pcolormesh)
    mat = piv.to_numpy(dtype=float)
    finite = mat[np.isfinite(mat)]
    is_nonneg = bool(len(finite) > 0 and float(np.nanmin(finite)) >= 0.0)
    if is_nonneg and not bool(cfg.get("force_diverging", False)):
        cmap = mcolors.LinearSegmentedColormap.from_list("danqing_chm_seq", ["#F8FAFC", "#F3C6B8", pal["up_highlight"]])
        v_hi = max(float(np.nanpercentile(finite, 98)), 0.2)
        norm = mcolors.Normalize(vmin=0.0, vmax=v_hi)
    else:
        cmap = mcolors.LinearSegmentedColormap.from_list("danqing_chm_div", [pal["down_highlight"], "#F8FAFC", pal["up_highlight"]])
        v_lim = max(float(np.nanpercentile(np.abs(finite), 98)) if len(finite) else 1.5, 0.5)
        norm = mcolors.TwoSlopeNorm(vmin=-v_lim, vcenter=0.0, vmax=v_lim)

    if n_r * n_c <= 1400:
        for ri in range(n_r):
            for ci in range(n_c):
                val = mat[ri, ci]
                col = cmap(norm(val)) if np.isfinite(val) else pal["neutral_bg"]
                ax_hm.add_patch(
                    mpatches.Rectangle(
                        (ci - 0.5, ri - 0.5),
                        1.0,
                        1.0,
                        facecolor=col,
                        edgecolor="#FFFFFF",
                        linewidth=0.22 if n_c > 24 else 0.40,
                    )
                )
    else:
        ax_hm.imshow(mat, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)

    for rb in row_breaks:
        ax_hm.axhline(rb - 0.5, color="#FFFFFF", linewidth=1.6, zorder=5)
    for cb_pos in col_breaks:
        ax_hm.axvline(cb_pos - 0.5, color="#FFFFFF", linewidth=1.4, zorder=5)
        if ax_tbar is not None:
            ax_tbar.axvline(cb_pos - 0.5, color="#CBD5E1", linewidth=0.55, linestyle="--", zorder=1)

    ax_hm.set_xlim(-0.5, n_c - 0.5)
    ax_hm.set_ylim(n_r - 0.5, -0.5)
    ax_hm.set_yticks(range(n_r))
    ax_hm.set_yticklabels([wrap_label(r, max_chars=18, max_lines=1) for r in row_order], fontsize=max(7.0, spec["tick"] - (0.3 if n_r > 12 else 0.0)))
    for sp in ax_hm.spines.values():
        sp.set_visible(False)

    # Column tick labels on bottom-most track (either ax_cann or ax_hm)
    x_tick_ax = ax_cann if ax_cann is not None else ax_hm
    if ax_cann is not None:
        plt.setp(ax_hm.get_xticklabels(), visible=False)
        ax_hm.tick_params(axis="x", length=0)

    # L3: Bottom column categorical annotation strip
    legend_blocks: list[tuple[str, list[mpatches.Patch]]] = []
    if ax_cann is not None and c_cann is not None:
        cvals = col_meta.reindex(col_order)[c_cann].fillna("NA").astype(str).tolist()
        cuniq = list(dict.fromkeys(cvals))
        ccol_map = {u: (pal["neutral_bg"] if u == "NA" else qual_editorial[ui % len(qual_editorial)]) for ui, u in enumerate(cuniq)}
        for ci, v in enumerate(cvals):
            ax_cann.add_patch(mpatches.Rectangle((ci - 0.5, -0.45), 1.0, 0.90, facecolor=ccol_map[v], edgecolor="#FFFFFF", linewidth=0.25))
        for cb_pos in col_breaks:
            ax_cann.axvline(cb_pos - 0.5, color="#FFFFFF", linewidth=1.4, zorder=5)
        ax_cann.set_ylim(-0.5, 0.5)
        ax_cann.set_yticks([0.0])
        ax_cann.set_yticklabels([wrap_label(str(cfg.get("col_ann_label", humanize_label(c_cann))), max_chars=14, max_lines=1)], fontsize=max(7.0, spec["annotation"]))
        ax_cann.tick_params(axis="y", length=0, pad=4)
        for sp in ax_cann.spines.values():
            sp.set_visible(False)
        legend_blocks.append((
            str(cfg.get("col_ann_label", humanize_label(c_cann))),
            [mpatches.Patch(facecolor=ccol_map[u], edgecolor="none", label=wrap_label(u, max_chars=15, max_lines=1)) for u in cuniq[:6]],
        ))

    # Optional right row categorical strip
    if ax_rann is not None and c_rann is not None:
        rvals = row_meta.reindex(row_order)[c_rann].fillna("NA").astype(str).tolist()
        runiq = list(dict.fromkeys(rvals))
        rcol_map = {u: (pal["neutral_bg"] if u == "NA" else qual_editorial[(ui + 3) % len(qual_editorial)]) for ui, u in enumerate(runiq)}
        for ri, v in enumerate(rvals):
            ax_rann.add_patch(mpatches.Rectangle((-0.45, ri - 0.5), 0.90, 1.0, facecolor=rcol_map[v], edgecolor="#FFFFFF", linewidth=0.3))
        ax_rann.set_xlim(-0.5, 0.5)
        ax_rann.set_xticks([])
        plt.setp(ax_rann.get_yticklabels(), visible=False)
        ax_rann.tick_params(axis="y", length=0)
        for sp in ax_rann.spines.values():
            sp.set_visible(False)
        legend_blocks.append((
            str(cfg.get("row_ann_label", humanize_label(c_rann))),
            [mpatches.Patch(facecolor=rcol_map[u], edgecolor="none", label=wrap_label(u, max_chars=14, max_lines=1)) for u in runiq[:8]],
        ))

    # Crisp column ticks (every column up to 36; readable 90-deg or 45-deg rotation)
    x_tick_ax.set_xticks(range(n_c))
    x_tick_ax.set_xticklabels(
        [wrap_label(c, max_chars=14, max_lines=1) for c in col_order],
        rotation=rot,
        ha="center" if rot == 90 else "right",
        fontsize=max(7.0, spec["tick"] - (0.4 if n_c > 22 else 0.0)),
    )
    x_tick_ax.tick_params(axis="x", length=2.0, pad=2.5)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(humanize_label(cfg.get("cbar_label", "Scaled score")), fontsize=max(7.0, spec["legend"]), fontweight="normal")
    cb.ax.tick_params(labelsize=max(7.0, spec["tick"]))
    cb.outline.set_linewidth(0.45)

    # Place compact categorical annotation legends neatly at bottom-left / top-right with zero overlap
    if legend_blocks:
        t_lbl, handles = legend_blocks[0]
        fig.legend(
            handles=handles,
            title=f"{t_lbl}:",
            loc="lower left",
            bbox_to_anchor=(0.02, 0.01),
            ncol=min(len(handles), 4),
            fontsize=max(7.0, spec["annotation"]),
            title_fontsize=max(7.0, spec["annotation"]),
            frameon=False,
            handlelength=0.9,
            handletextpad=0.35,
            columnspacing=0.75,
            borderaxespad=0.0,
        )
        if len(legend_blocks) >= 2:
            t_lbl2, handles2 = legend_blocks[1]
            fig.legend(
                handles=handles2,
                title=f"{t_lbl2}:",
                loc="lower right",
                bbox_to_anchor=(0.98, 0.01),
                ncol=min(len(handles2), 4),
                fontsize=max(7.0, spec["annotation"]),
                title_fontsize=max(7.0, spec["annotation"]),
                frameon=False,
                handlelength=0.9,
                handletextpad=0.35,
                columnspacing=0.75,
                borderaxespad=0.0,
            )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="clustered_annotated_heatmap",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"row_id": c_row, "col_id": c_col, "value": c_val, "top_bar": c_tbar, "col_ann": c_cann, "row_ann": c_rann},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "accent_3", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_rows_mat": n_r, "n_cols_mat": n_c, "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "clustered_annotated_heatmap",
        "Block-grouped/clustered multi-omics heatmap with top numeric bar and discrete categorical annotation strips.",
    )
    ns = parser.parse_args()
    render_clustered_annotated_heatmap(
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
