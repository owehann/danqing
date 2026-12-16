#!/usr/bin/env python3
"""Danqing V5 Flagship Recipe #25: Ultra-High-Density Rasterized Multi-Omics Matrix + Vector Callouts (`high_density_raster_heatmap`).

Matches Nature / Cell atlas heatmaps (e.g. HuBMAP 67-TF x 360-bin / 40k-peak trajectory heatmaps,
Li Ding Lab 22-stratum Normal/Tumour x 52-TF pan-cancer regulon atlas):
  L0: Optional top numeric bar track (e.g. log2 target count / TF SD)
  L1: 600 DPI rasterized matrix body inside a 100% vector outer frame with crisp white block splitters
  L2: Optional row annotation strip (e.g. Normal vs Tumour grey/black, or D/J/I/C compartment)
      + optional bottom column annotation strip (e.g. Cancer specific vs Tissue specific)
  L3: Optional right-side repelled vector gene/feature callout column with horizontal leader ticks
      for dense matrices (n_rows > 28 or explicit callout_rows).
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
    get_profile_palette,
    humanize_label,
    load_table_and_config,
    mm_to_in,
    parse_aspect,
    resolve_column,
    set_figure_titles,
    wrap_label,
)


def _load_matrix_table(data_path: str | Path, config_path: str | Path | None) -> tuple[pd.DataFrame, dict]:
    p = Path(data_path)
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
        cfg: dict = {}
        if config_path:
            import json
            cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return df, cfg
    return load_table_and_config(data_path, config_path)


def _repel_1d(targets: list[float], lo: float, hi: float, min_gap: float) -> list[float]:
    """Deterministic 1D non-overlapping repulsion for dense gene callout labels."""
    if not targets:
        return []
    n = len(targets)
    order = np.argsort(targets)
    ys = np.array([targets[i] for i in order], dtype=float)
    span = max(hi - lo, 1.0)
    eff_gap = min(min_gap, span / max(n, 1) * 0.92)
    for _ in range(120):
        moved = False
        for k in range(1, n):
            diff = ys[k] - ys[k - 1]
            if diff < eff_gap:
                push = 0.5 * (eff_gap - diff)
                ys[k - 1] -= push
                ys[k] += push
                moved = True
        ys = np.clip(ys, lo, hi)
        if not moved:
            break
    out = [0.0] * n
    for pos, orig_idx in enumerate(order):
        out[orig_idx] = float(ys[pos])
    return out


def render_high_density_raster_heatmap(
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
    df, cfg = _load_matrix_table(data_path, config_path)
    pal = get_profile_palette(profile)
    is_editorial = str(profile).lower() in ("nature", "cell", "replicate")
    is_replicate = str(profile).lower() == "replicate"

    c_row = resolve_column(df, cfg, "row_id", ["row_id", "row", "feature", "gene", "cancer", "sample"], required=False)
    c_col = resolve_column(df, cfg, "col_id", ["col_id", "col", "tf", "regulon", "bin", "pseudotime_bin"], required=False)
    c_val = resolve_column(df, cfg, "value", ["value", "zscore", "score", "auc", "activity"], required=False)
    c_rg = resolve_column(df, cfg, "row_group", ["row_group", "row_ann", "row_class", "region", "state"], required=False)
    c_cg = resolve_column(df, cfg, "col_group", ["col_group", "col_ann", "col_class", "compartment"], required=False)
    c_tbar = resolve_column(df, cfg, "top_bar", ["top_bar", "target_count", "col_metric"], required=False)
    c_hl = resolve_column(df, cfg, "highlight_row", ["highlight_row", "callout", "is_callout"], required=False)
    c_cblk = resolve_column(df, cfg, "col_block", ["col_block", "cancer_block", "module_block"], required=False)

    is_wide = (str(cfg.get("matrix_format", "")).lower() == "wide") or (c_col is None or c_val is None)

    row_groups_map: dict[str, str] = {}
    col_groups_map: dict[str, str] = {}
    col_blocks_map: dict[str, str] = {str(k): str(v) for k, v in cfg.get("col_blocks", {}).items()}
    top_bar_map: dict[str, float] = {}
    callout_set: set[str] = set(str(x) for x in cfg.get("callout_rows", []))

    if is_wide:
        id_col = c_row or df.columns[0]
        meta_cols = {id_col}
        if c_rg and c_rg in df.columns:
            meta_cols.add(c_rg)
        if c_hl and c_hl in df.columns:
            meta_cols.add(c_hl)
        val_cols = [c for c in df.columns if c not in meta_cols]
        work = df.dropna(subset=[id_col]).copy()
        work[id_col] = work[id_col].astype(str)
        work = work.drop_duplicates(subset=[id_col]).reset_index(drop=True)
        row_order = work[id_col].tolist()
        col_order = [str(c) for c in val_cols]
        piv = work.set_index(id_col)[val_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        piv.columns = col_order
        if c_rg and c_rg in work.columns:
            row_groups_map = dict(zip(work[id_col], work[c_rg].astype(str)))
        if c_hl and c_hl in work.columns:
            for _, rr in work.iterrows():
                if str(rr[c_hl]).strip().lower() in ("1", "true", "yes"):
                    callout_set.add(str(rr[id_col]))
        # Optional col_group encoded as "Group|ColName"
        if all("|" in c for c in col_order):
            col_groups_map = {c: c.split("|", 1)[0] for c in col_order}
        n_rows_input = len(work) * len(col_order)
    else:
        work = df.dropna(subset=[c_row, c_col, c_val]).copy()
        work[c_row] = work[c_row].astype(str)
        work[c_col] = work[c_col].astype(str)
        work[c_val] = pd.to_numeric(work[c_val], errors="coerce")
        work = work.dropna(subset=[c_val]).reset_index(drop=True)
        n_rows_input = len(work)

        piv = work.pivot_table(index=c_row, columns=c_col, values=c_val, aggfunc="mean").fillna(0.0)
        preserve_rows = bool(cfg.get("preserve_row_order", True))
        preserve_cols = bool(cfg.get("preserve_col_order", True))

        if c_rg:
            rm = work.drop_duplicates(subset=[c_row]).set_index(c_row)[c_rg].astype(str)
            row_groups_map = rm.to_dict()
        if c_cg:
            cm = work.drop_duplicates(subset=[c_col]).set_index(c_col)[c_cg].astype(str)
            col_groups_map = cm.to_dict()
        if c_cblk:
            bm = work.drop_duplicates(subset=[c_col]).set_index(c_col)[c_cblk].astype(str)
            col_blocks_map = bm.to_dict()
        if c_tbar:
            tm = work.groupby(c_col)[c_tbar].first()
            top_bar_map = {str(k): float(v) for k, v in tm.items() if pd.notna(v)}
        if c_hl:
            hm = work.groupby(c_row)[c_hl].first()
            for k, v in hm.items():
                if str(v).strip().lower() in ("1", "true", "yes"):
                    callout_set.add(str(k))

        if preserve_rows:
            row_order = [r for r in dict.fromkeys(work[c_row].tolist()) if r in piv.index]
        elif bool(cfg.get("cluster_rows", False)) and len(piv.index) >= 3:
            row_order = [piv.index[i] for i in leaves_list(linkage(piv.to_numpy(dtype=float), method="average"))]
        else:
            row_order = list(piv.index)

        if preserve_cols:
            col_order = [c for c in dict.fromkeys(work[c_col].tolist()) if c in piv.columns]
        elif bool(cfg.get("cluster_cols", False)) and len(piv.columns) >= 3:
            col_order = [piv.columns[i] for i in leaves_list(linkage(piv.to_numpy(dtype=float).T, method="average"))]
        else:
            col_order = list(piv.columns)

        piv = piv.reindex(index=row_order, columns=col_order).fillna(0.0)

    n_r, n_c = piv.shape
    mat = piv.to_numpy(dtype=float)

    if bool(cfg.get("row_zscore", False)) and n_c >= 3:
        mu = np.nanmean(mat, axis=1, keepdims=True)
        sd = np.nanstd(mat, axis=1, keepdims=True)
        sd[sd < 1e-8] = 1.0
        mat = (mat - mu) / sd

    has_tbar = len(top_bar_map) > 0
    has_rg = len(row_groups_map) > 0
    has_cg = len(col_groups_map) > 0
    show_row_ticks = bool(cfg.get("show_row_labels", n_r <= 28))
    show_col_ticks = bool(cfg.get("show_col_labels", n_c <= 56))
    use_callouts = (not show_row_ticks) and (len(callout_set) > 0 or bool(cfg.get("auto_callouts", True)))
    if use_callouts and len(callout_set) == 0 and n_r > 0:
        # Deterministically highlight top-variance rows for dense matrices
        row_var = np.nanvar(mat, axis=1)
        top_n = min(int(cfg.get("max_callouts", 10 if mode == "paper" else 7)), n_r)
        top_idx = np.argsort(row_var)[::-1][:top_n]
        callout_set = {row_order[i] for i in top_idx}

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(176.0, 82.0 if (has_tbar or has_cg) else 72.0)
    else:
        default_size = (8.8, 5.2) if mode == "paper" else (10.0, 5.625)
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

    row_labels_side = str(cfg.get("row_labels_side", "left")).lower()
    colorbar_side = str(cfg.get("colorbar_side", "right")).lower()
    legend_side = str(cfg.get("legend_position", "top")).lower()

    h_ratios: list[float] = []
    if has_tbar:
        h_ratios.append(float(cfg.get("top_bar_height_ratio", 0.24)))
    h_ratios.append(1.0)
    if has_cg:
        h_ratios.append(float(cfg.get("col_strip_height_ratio", 0.075)))

    w_ratios: list[float] = []
    if colorbar_side == "left":
        w_ratios.append(0.022)
        w_ratios.append(0.032)  # spacer between left colorbar and heatmap
    w_ratios.append(1.0)
    if has_rg:
        w_ratios.append(0.024 if row_labels_side == "right" else 0.032)
    if use_callouts:
        call_mc = int(cfg.get("callout_max_chars", 14))
        w_ratios.append((0.27 if call_mc > 14 else 0.18) if mode == "paper" else 0.24)
    if colorbar_side != "left":
        w_ratios.append(0.026)

    has_leg_top = (has_rg or has_cg) and (legend_side == "top")
    bottom_pad = float(cfg.get("bottom_pad", 0.23 if show_col_ticks else 0.10))
    top_pad = min(
        top_margin - (0.065 if has_leg_top else 0.03),
        (0.86 if has_leg_top else 0.94) if (is_editorial and not eff_title) else (0.81 if mode == "paper" else 0.74),
    )

    left_pad = float(cfg.get("left_pad", 0.06 if (row_labels_side == "right" or not show_row_ticks) else 0.14))
    right_pad = float(cfg.get("right_pad", 0.85 if row_labels_side == "right" else 0.91))

    gs = gridspec.GridSpec(
        len(h_ratios),
        len(w_ratios),
        figure=fig,
        height_ratios=h_ratios,
        width_ratios=w_ratios,
        hspace=0.04,
        wspace=0.025 if row_labels_side == "right" else 0.035,
        left=left_pad,
        right=right_pad,
        bottom=bottom_pad,
        top=top_pad,
    )

    hm_col = 2 if colorbar_side == "left" else 0
    r_idx = 0
    ax_tbar = fig.add_subplot(gs[r_idx, hm_col]) if has_tbar else None
    if has_tbar:
        r_idx += 1
    ax_hm = fig.add_subplot(gs[r_idx, hm_col], sharex=ax_tbar)

    c_cursor = hm_col + 1
    # Avoid sharey when placing paired row labels strictly on right of ax_rg so ax_hm keeps zero left ticks
    ax_rg = (
        fig.add_subplot(gs[r_idx, c_cursor])
        if (has_rg and row_labels_side == "right")
        else (fig.add_subplot(gs[r_idx, c_cursor], sharey=ax_hm) if has_rg else None)
    )
    if has_rg:
        c_cursor += 1
    ax_call = fig.add_subplot(gs[r_idx, c_cursor], sharey=ax_hm) if use_callouts else None
    if use_callouts:
        c_cursor += 1
    if colorbar_side == "left":
        cax = fig.add_subplot(gs[r_idx, 0])
    else:
        cax = fig.add_subplot(gs[r_idx, c_cursor])

    r_idx += 1
    ax_cg = fig.add_subplot(gs[r_idx, hm_col], sharex=ax_hm) if has_cg else None

    # Editorial qualitative strip palette (supports semantic Normal/Tumour grayscale automatically!)
    qual_editorial = [
        "#2E8B7A", "#C83E37", "#3B719F", "#D48A2C", "#7A5699", "#C26685",
        "#5E8C4A", "#A86442", "#4A7B9D", "#64748B",
    ]
    custom_colors = {str(k): str(v) for k, v in cfg.get("group_colors", {}).items()}
    custom_col_colors = {str(k): str(v) for k, v in cfg.get("col_group_colors", {}).items()}
    custom_colors.update(custom_col_colors)

    def _color_for(label: str, idx: int) -> str:
        if label in custom_colors:
            return custom_colors[label]
        low = label.lower()
        if low in ("normal", "normal cnc", "cnc", "healthy"):
            return "#CCCCCC" if is_replicate else ("#94A3B8" if is_editorial else pal["neutral_bg"])
        if low in ("tumor", "tumour", "cancer"):
            return "#111111" if is_replicate else ("#1E293B" if is_editorial else pal["up_highlight"])
        if is_editorial:
            return qual_editorial[idx % len(qual_editorial)]
        sem_cyc = [pal["accent_1"], pal["up_highlight"], pal["down_highlight"], pal["accent_2"], pal["accent_3"], pal["accent_4"]]
        return sem_cyc[idx % len(sem_cyc)]

    # L0: Top numeric bar track
    if ax_tbar is not None:
        tb_vals = np.array([top_bar_map.get(c, 0.0) for c in col_order], dtype=float)
        tb_fill, _ = editorial_fill_stroke(spec["ink"] if is_editorial else pal["accent_1"], style="solid")
        tbar_col = str(cfg.get("top_bar_color", "#000000" if is_replicate else ("#1E293B" if is_editorial else tb_fill)))
        ax_tbar.bar(np.arange(n_c), tb_vals, width=0.72, color=tbar_col, edgecolor="none", zorder=2)
        ax_tbar.set_ylabel(
            humanize_label(cfg.get("top_bar_ylabel", "log2(targets)"), max_chars=18),
            fontsize=max(7.0, spec["annotation"] - 0.2),
            fontweight="normal",
        )
        ax_tbar.yaxis.set_major_locator(plt.MaxNLocator(2))
        ax_tbar.tick_params(axis="y", labelsize=max(7.0, spec["annotation"] - 0.3))
        plt.setp(ax_tbar.get_xticklabels(), visible=False)
        ax_tbar.tick_params(axis="x", length=0)
        for sp in ("top", "right"):
            ax_tbar.spines[sp].set_visible(False)

    # L1: 600 DPI rasterized matrix body inside 100% vector outer frame
    vlim = float(cfg.get("vlim", 0.0))
    if vlim <= 0:
        finite = mat[np.isfinite(mat)]
        vlim = max(float(np.nanpercentile(np.abs(finite), 98)) if len(finite) else 2.0, 0.5)
    cmap_scheme = str(cfg.get("cmap", "diverging")).lower()
    if cmap_scheme == "viridis_editorial":
        cmap = mcolors.LinearSegmentedColormap.from_list("danqing_hd_seq", ["#1E3A5F", "#2E8B7A", "#E9C46A", "#F4E285"])
        norm = mcolors.Normalize(vmin=float(np.nanpercentile(mat, 2)), vmax=float(np.nanpercentile(mat, 98)))
    elif cmap_scheme == "nature_rdbu":
        cmap = mcolors.LinearSegmentedColormap.from_list("danqing_nature_rdbu", ["#2166AC", "#92C5DE", "#F7F7F7", "#F4A582", "#D73027"])
        norm = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)
    elif cmap_scheme in plt.colormaps():
        cmap = plt.get_cmap(cmap_scheme)
        norm = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)
    else:
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "danqing_hd_div",
            [pal["down_highlight"], "#F8FAFC", pal["up_highlight"]],
        )
        norm = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)

    im = ax_hm.imshow(
        mat,
        aspect="auto",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        rasterized=True,
        zorder=2,
    )
    ax_hm.set_xlim(-0.5, n_c - 0.5)
    ax_hm.set_ylim(n_r - 0.5, -0.5)

    # Crisp white block dividers for row_group and col_group transitions
    row_block_bounds: list[tuple[int, int, str]] = []
    if has_rg:
        rvals = [row_groups_map.get(r, "NA") for r in row_order]
        start_i = 0
        for ri in range(1, n_r):
            if rvals[ri] != rvals[ri - 1]:
                row_block_bounds.append((start_i, ri - 1, rvals[ri - 1]))
                if bool(cfg.get("draw_row_splits", True)):
                    ax_hm.axhline(ri - 0.5, color="#FFFFFF", linewidth=0.75, zorder=4)
                start_i = ri
        row_block_bounds.append((start_i, n_r - 1, rvals[-1]))

    col_block_bounds: list[tuple[int, int, str]] = []
    if col_blocks_map:
        bvals = [col_blocks_map.get(c, "NA") for c in col_order]
        start_j = 0
        for ci in range(1, n_c):
            if bvals[ci] != bvals[ci - 1]:
                col_block_bounds.append((start_j, ci - 1, bvals[ci - 1]))
                ax_hm.axvline(ci - 0.5, color="#FFFFFF", linewidth=1.65, zorder=5)
                if ax_tbar is not None:
                    ax_tbar.axvline(ci - 0.5, color="#000000", linewidth=0.65, zorder=4)
                start_j = ci
        col_block_bounds.append((start_j, n_c - 1, bvals[-1]))
    elif has_cg:
        cvals = [col_groups_map.get(c, "NA") for c in col_order]
        start_j = 0
        for ci in range(1, n_c):
            if cvals[ci] != cvals[ci - 1]:
                col_block_bounds.append((start_j, ci - 1, cvals[ci - 1]))
                ax_hm.axvline(ci - 0.5, color="#FFFFFF", linewidth=0.95, zorder=4)
                if ax_tbar is not None:
                    ax_tbar.axvline(ci - 0.5, color="#CBD5E1", linewidth=0.55, linestyle="--", zorder=3)
                start_j = ci
        col_block_bounds.append((start_j, n_c - 1, cvals[-1]))

    # Row ticks or paired group labels (Nature Fig 3a: 1 centered label per Normal/Tumour cancer pair!)
    paired_lbls = bool(cfg.get("paired_row_labels", False))
    if show_row_ticks and paired_lbls and (n_r % 2 == 0) and n_r >= 4:
        pair_pos = [i + 0.5 for i in range(0, n_r, 2)]
        pair_names = [row_order[i].replace(" (N)", "").replace(" (T)", "").strip() for i in range(0, n_r, 2)]
        for i in range(2, n_r, 2):
            ax_hm.axhline(i - 0.5, color="#FFFFFF", linewidth=1.65 if is_replicate else 0.95, zorder=5)
        if row_labels_side == "right" and ax_rg is not None:
            ax_hm.set_yticks([])
            if cfg.get("row_ylabel"):
                # Place row_ylabel strictly in upper-left margin when lower-left colorbar is present (zero collision!)
                if colorbar_side == "left":
                    fig.text(
                        max(left_pad * 0.28, 0.014),
                        bottom_pad + (top_pad - bottom_pad) * 0.58,
                        humanize_label(str(cfg["row_ylabel"])),
                        rotation=90,
                        ha="center",
                        va="center",
                        fontsize=spec["axis_title"],
                        fontweight="normal",
                        color=spec["ink"],
                    )
                else:
                    ax_hm.set_ylabel(humanize_label(str(cfg["row_ylabel"])), fontsize=spec["axis_title"], fontweight="normal", labelpad=4)
        else:
            ax_hm.set_yticks(pair_pos)
            ax_hm.set_yticklabels(
                [wrap_label(r, max_chars=20, max_lines=1) for r in pair_names],
                fontsize=max(7.0, spec["tick"]),
                fontweight="normal",
            )
            ax_hm.tick_params(axis="y", length=2.0, pad=2.5)
    elif show_row_ticks:
        ax_hm.set_yticks(range(n_r))
        ax_hm.set_yticklabels(
            [wrap_label(r, max_chars=22, max_lines=1) for r in row_order],
            fontsize=max(7.0, spec["tick"] - (0.6 if n_r > 20 else 0.0)),
            fontweight="normal",
        )
        ax_hm.tick_params(axis="y", length=2.0, pad=2.5)
    else:
        ax_hm.set_yticks([])
        ax_hm.set_ylabel(
            humanize_label(cfg.get("row_ylabel", f"Features (n = {n_r})")),
            fontsize=spec["axis_title"],
            fontweight="normal",
            labelpad=6,
        )

    for sp in ("top", "right", "bottom", "left"):
        ax_hm.spines[sp].set_visible(True)
        ax_hm.spines[sp].set_color("#334155")
        ax_hm.spines[sp].set_linewidth(0.45)

    # L2a: Right row annotation strip
    top_legend_handles: list[mpatches.Patch] = []
    if ax_rg is not None:
        rvals = [row_groups_map.get(r, "NA") for r in row_order]
        runiq = list(dict.fromkeys(rvals))
        rcol_map = {u: _color_for(u, ui) for ui, u in enumerate(runiq)}
        # Render strip as crisp rasterized RGB array when n_r > 60 else vector rectangles
        if n_r > 60:
            rgb_strip = np.array([mcolors.to_rgb(rcol_map[v]) for v in rvals], dtype=float)[:, None, :]
            ax_rg.imshow(rgb_strip, aspect="auto", interpolation="nearest", rasterized=True, extent=(-0.5, 0.5, n_r - 0.5, -0.5))
        else:
            for ri, v in enumerate(rvals):
                ax_rg.add_patch(mpatches.Rectangle((-0.46, ri - 0.5), 0.92, 1.0, facecolor=rcol_map[v], edgecolor="#FFFFFF", linewidth=0.25))
        ax_rg.set_xlim(-0.5, 0.5)
        ax_rg.set_ylim(n_r - 0.5, -0.5)
        ax_rg.set_xticks([])
        if show_row_ticks and paired_lbls and row_labels_side == "right" and (n_r % 2 == 0) and n_r >= 4:
            pair_pos = [i + 0.5 for i in range(0, n_r, 2)]
            pair_names = [row_order[i].replace(" (N)", "").replace(" (T)", "").strip() for i in range(0, n_r, 2)]
            ax_rg.yaxis.tick_right()
            ax_rg.set_yticks(pair_pos)
            ax_rg.set_yticklabels(
                [wrap_label(r, max_chars=18, max_lines=2) for r in pair_names],
                fontsize=max(6.4, spec["annotation"] - 0.3),
                fontweight="normal",
                color=spec["ink"],
            )
            ax_rg.tick_params(axis="y", length=0, pad=3.0, right=False, labelright=True, left=False, labelleft=False)
        else:
            plt.setp(ax_rg.get_yticklabels(), visible=False)
            ax_rg.tick_params(axis="y", length=0)
        for sp in ax_rg.spines.values():
            sp.set_visible(False)
        rg_legend_handles: list[mpatches.Patch] = []
        for u in runiq[:6]:
            h = mpatches.Patch(facecolor=rcol_map[u], edgecolor="#94A3B8" if rcol_map[u] in ("#CBD5E1", "#CCCCCC") else "none", linewidth=0.35, label=wrap_label(u, max_chars=16, max_lines=1))
            top_legend_handles.append(h)
            rg_legend_handles.append(h)

    # L2b: Bottom column annotation strip
    if ax_cg is not None:
        cvals = [col_groups_map.get(c, "NA") for c in col_order]
        cuniq = list(dict.fromkeys(cvals))
        ccol_map = {u: _color_for(u, ci + 2) for ci, u in enumerate(cuniq)}
        inline_cg_lbls = bool(cfg.get("col_strip_inline_labels", n_c > 120))
        if inline_cg_lbls:
            rgb_c = np.array([mcolors.to_rgb(ccol_map[v]) for v in cvals], dtype=float)[None, :, :]
            ax_cg.imshow(rgb_c, aspect="auto", interpolation="nearest", rasterized=True, extent=(-0.5, n_c - 0.5, 0.5, -0.5))
            # Direct centered block labels on dense col_group strip (e.g. D | J | I | C)
            for b0, b1, bname in col_block_bounds:
                ax_cg.axvline(b0 - 0.5, color="#FFFFFF", linewidth=0.9)
                ax_cg.text(0.5 * (b0 + b1), 0.0, wrap_label(bname, max_chars=14, max_lines=1), ha="center", va="center", fontsize=max(7.0, spec["annotation"]), color="#FFFFFF", fontweight="normal")
        else:
            for ci, v in enumerate(cvals):
                ax_cg.add_patch(mpatches.Rectangle((ci - 0.5, -0.45), 1.0, 0.90, facecolor=ccol_map[v], edgecolor="#FFFFFF", linewidth=0.25))
            if col_blocks_map:
                bvals = [col_blocks_map.get(c, "NA") for c in col_order]
                for ci in range(1, n_c):
                    if bvals[ci] != bvals[ci - 1]:
                        ax_cg.axvline(ci - 0.5, color="#FFFFFF", linewidth=1.10, zorder=4)
            cg_legend_handles: list[mpatches.Patch] = []
            for u in cuniq[:6]:
                lbl_u = wrap_label(u, max_chars=10, max_lines=2) if legend_side == "right" else wrap_label(u, max_chars=16, max_lines=1)
                h = mpatches.Patch(facecolor=ccol_map[u], edgecolor="none", label=lbl_u)
                cg_legend_handles.append(h)
                if u not in [x.get_label() for x in top_legend_handles]:
                    top_legend_handles.append(h)
        ax_cg.set_ylim(-0.5, 0.5)
        if row_labels_side == "right":
            ax_cg.set_yticks([])
            ax_cg.tick_params(axis="y", length=0)
        else:
            ax_cg.set_yticks([0.0])
            ax_cg.set_yticklabels([humanize_label(cfg.get("col_ann_label", "Group"), max_chars=14)], fontsize=max(7.0, spec["annotation"] - 0.2), fontweight="normal")
            ax_cg.tick_params(axis="y", length=0, pad=3)
        for sp in ax_cg.spines.values():
            sp.set_visible(False)
        plt.setp(ax_hm.get_xticklabels(), visible=False)
        ax_hm.tick_params(axis="x", length=0)
        x_tick_ax = ax_cg
    else:
        x_tick_ax = ax_hm

    if show_col_ticks:
        x_tick_ax.set_xticks(range(n_c))
        rot = 90 if n_c >= 16 else 42
        clean_cols = [c.split("|", 1)[-1] for c in col_order]
        bold_set = {str(b).strip().upper() for b in cfg.get("bold_col_labels", [])}
        col_fs = float(cfg.get("col_label_fontsize", 0.0))
        if col_fs <= 0:
            col_fs = max(5.2 if n_c > 60 else 7.0, spec["tick"] - (1.6 if n_c > 60 else (0.8 if n_c > 32 else 0.3)))
        x_tick_ax.set_xticklabels(
            [wrap_label(c, max_chars=14, max_lines=1) for c in clean_cols],
            rotation=rot,
            ha="center" if rot == 90 else "right",
            fontsize=col_fs,
        )
        if bold_set:
            for lbl in x_tick_ax.get_xticklabels():
                if lbl.get_text().strip().upper() in bold_set:
                    lbl.set_fontweight("bold")
        x_tick_ax.tick_params(axis="x", length=1.6 if n_c > 60 else 2.0, pad=1.5 if n_c > 60 else 2.0)
    else:
        x_tick_ax.set_xticks([])
        if cfg.get("xlabel"):
            x_tick_ax.set_xlabel(humanize_label(str(cfg["xlabel"]), max_chars=72), fontsize=spec["axis_title"], fontweight="normal", labelpad=5)

    # L3: Right-side repelled vector gene/feature callout column (HuBMAP Fig 6c style!)
    if ax_call is not None:
        ax_call.set_xlim(0.0, 1.0)
        ax_call.axis("off")
        hit_indices = [i for i, r in enumerate(row_order) if r in callout_set]
        max_c = int(cfg.get("max_callouts", 12 if mode == "paper" else 8))
        hit_indices = hit_indices[:max_c]
        if hit_indices:
            min_gap = max(n_r / max(max_c + 1.5, 4.0), 1.0)
            placed_y = _repel_1d([float(i) for i in hit_indices], 0.5, max(n_r - 1.5, 1.0), min_gap=min_gap)
            call_mc = int(cfg.get("callout_max_chars", 14))
            call_style = "italic" if bool(cfg.get("callout_italic", True)) else "normal"
            for orig_i, py in zip(hit_indices, placed_y):
                ax_call.plot([0.0, 0.12, 0.21], [float(orig_i), py, py], color="#475569", linewidth=0.55, clip_on=False)
                ax_call.text(
                    0.24,
                    py,
                    wrap_label(row_order[orig_i], max_chars=call_mc, max_lines=1),
                    ha="left",
                    va="center",
                    fontsize=max(7.0, spec["annotation"] - 0.1),
                    fontstyle=call_style,
                    color=spec["ink"],
                )

    # Colorbar
    cb = fig.colorbar(im, cax=cax)
    if colorbar_side == "left":
        cax_pos = cax.get_position()
        cax.set_position([cax_pos.x0, cax_pos.y0, cax_pos.width, cax_pos.height * 0.42])
        cax.yaxis.tick_left()
        cax.yaxis.set_label_position("left")
        cax.set_title(humanize_label(cfg.get("cbar_label", "AUC, scaled")), fontsize=max(6.2, spec["annotation"] - 0.3), pad=4, fontweight="normal")
        cb.ax.tick_params(labelsize=max(6.2, spec["annotation"] - 0.4), length=2.0, pad=2)
    else:
        cb.set_label(humanize_label(cfg.get("cbar_label", "Row z-score")), fontsize=max(7.0, spec["legend"]), fontweight="normal")
        cb.ax.tick_params(labelsize=max(7.0, spec["tick"] - 0.3))
    cb.outline.set_linewidth(0.45)

    # Compact inline top-right OR right-stacked legend (Nature Fig 3a right-side Cell type + Regulon type!)
    if not bool(cfg.get("suppress_legend", False)):
        if legend_side == "right":
            leg_x_r = float(cfg.get("right_legend_x", min(right_pad + 0.095, 0.895)))
            if has_rg and "rg_legend_handles" in locals() and rg_legend_handles:
                fig.legend(
                    handles=rg_legend_handles,
                    title=str(cfg.get("row_legend_title", "Cell type")),
                    loc="upper left",
                    bbox_to_anchor=(leg_x_r, min(top_pad + 0.02, 0.98)),
                    fontsize=max(6.4, spec["annotation"] - 0.3),
                    title_fontsize=max(6.6, spec["annotation"] - 0.1),
                    frameon=False,
                    handlelength=0.9,
                    handletextpad=0.35,
                    labelspacing=0.3,
                )
            if has_cg and "cg_legend_handles" in locals() and cg_legend_handles:
                fig.legend(
                    handles=cg_legend_handles,
                    title=str(cfg.get("col_ann_label", "Regulon type")),
                    loc="lower left",
                    bbox_to_anchor=(leg_x_r, max(bottom_pad - 0.04, 0.04)),
                    fontsize=max(6.2, spec["annotation"] - 0.4),
                    title_fontsize=max(6.4, spec["annotation"] - 0.2),
                    frameon=False,
                    handlelength=0.85,
                    handletextpad=0.35,
                    labelspacing=0.32,
                )
        elif top_legend_handles:
            fig.legend(
                handles=top_legend_handles[:8],
                loc="upper right",
                bbox_to_anchor=(right_pad, min(top_pad + 0.072, 0.985)),
                ncol=min(len(top_legend_handles[:8]), 8),
                fontsize=max(7.0, spec["annotation"] - 0.1),
                frameon=False,
                handlelength=0.85,
                handletextpad=0.35,
                columnspacing=0.8,
                borderaxespad=0.0,
            )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="high_density_raster_heatmap",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"row_id": c_row, "col_id": c_col, "value": c_val, "row_group": c_rg, "col_group": c_cg},
        n_rows=n_rows_input,
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "accent_3", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_rows_mat": n_r, "n_cols_mat": n_c, "rasterized_body": True, "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "high_density_raster_heatmap",
        "Ultra-high-density 600 DPI rasterized multi-omics matrix inside a 100% vector frame with block splitters and repelled gene callouts.",
    )
    ns = parser.parse_args()
    render_high_density_raster_heatmap(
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
