#!/usr/bin/env python3
"""Danqing V5 Flagship Recipe #26: Single-Cell / Spatial Multi-Panel Embedding Atlas (`single_cell_embedding_atlas`).

Nature / Cell single-cell & spatial embedding figure (5,000 - 500,000 cells):
  - Accepts `.csv`, `.parquet`, or `.h5ad` (lazy `anndata` import).
  - L1: 600 DPI rasterized high-density point cloud with automatic density-scaled marker size.
  - L2: Minimal bottom-left L-shaped inset axis arrows (UMAP 1 / UMAP 2 or Spatial X / Y) — zero boxy frames.
  - L3: White-haloed repelled vector cluster centroid labels (zero overlap).
  - L4: Optional paired right-hand continuous overlay panel (pseudotime / gene expression + slim vertical colorbar)
        + optional compact stacked cluster composition bar strip.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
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


def _load_embedding_data(data_path: str | Path, config_path: str | Path | None) -> tuple[pd.DataFrame, dict]:
    p = Path(data_path)
    cfg: dict = {}
    if config_path:
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    suf = p.suffix.lower()
    if suf == ".parquet":
        return pd.read_parquet(p), cfg
    if suf == ".h5ad":
        try:
            import anndata as ad  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Reading `.h5ad` requires `anndata` installed in the active environment; alternatively pass `.parquet` or `.csv`.") from exc
        adata = ad.read_h5ad(p, backed="r")
        obsm_key = str(cfg.get("obsm_key", "X_umap"))
        if obsm_key not in adata.obsm:
            obsm_key = next(iter(adata.obsm.keys()))
        coords = np.asarray(adata.obsm[obsm_key][:, :2], dtype=float)
        out = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1]})
        cl_col = str(cfg.get("cluster", "cell_type"))
        if cl_col not in adata.obs.columns:
            cl_col = str(adata.obs.columns[0])
        out["cluster"] = adata.obs[cl_col].astype(str).to_numpy()
        cont_col = cfg.get("continuous_value")
        if cont_col and cont_col in adata.obs.columns:
            out["continuous_value"] = pd.to_numeric(adata.obs[cont_col], errors="coerce").to_numpy()
        return out, cfg
    return load_table_and_config(data_path, config_path)


def _draw_inset_axes_arrows(ax: plt.Axes, xlabel: str, ylabel: str, *, fontsize: float, ink: str) -> None:
    """Draw minimal Nature-style L-shaped UMAP1 / UMAP2 coordinate arrows at bottom-left."""
    x0, y0 = 0.05, 0.06
    dx, dy = 0.16, 0.18
    ax.annotate(
        "",
        xy=(x0 + dx, y0),
        xytext=(x0, y0),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "color": ink, "lw": 0.75, "mutation_scale": 7},
        zorder=8,
    )
    ax.annotate(
        "",
        xy=(x0, y0 + dy),
        xytext=(x0, y0),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "color": ink, "lw": 0.75, "mutation_scale": 7},
        zorder=8,
    )
    ax.text(x0 + dx * 0.60, y0 - 0.035, xlabel, transform=ax.transAxes, ha="center", va="top", fontsize=max(7.0, fontsize), color=ink, zorder=8)
    ax.text(x0 - 0.035, y0 + dy * 0.60, ylabel, transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=max(7.0, fontsize), color=ink, zorder=8)


def _repel_centroids(ax: plt.Axes, centroids: list[tuple[float, float, str]], *, fontsize: float, ink: str) -> None:
    if not centroids:
        return
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    ax_bb = ax.get_window_extent(renderer=renderer)
    pad_px = 7.0

    pos_disp = [np.array(ax.transData.transform((cx, cy)), dtype=float) for cx, cy, _ in centroids]
    artists = []
    sizes = []
    for (cx, cy, lbl) in centroids:
        t = ax.text(
            cx,
            cy,
            lbl,
            ha="center",
            va="center",
            fontsize=max(7.0, fontsize),
            fontweight="normal",
            color=ink,
            zorder=9,
            path_effects=[pe.withStroke(linewidth=2.3, foreground="#FFFFFF", alpha=0.92)],
        )
        artists.append(t)
    fig.canvas.draw()
    for t in artists:
        bb = t.get_window_extent(renderer=renderer)
        sizes.append((bb.width + pad_px, bb.height + pad_px))

    n = len(pos_disp)
    for _ in range(120):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                dx = pos_disp[j][0] - pos_disp[i][0]
                dy = pos_disp[j][1] - pos_disp[i][1]
                req_x = 0.5 * (sizes[i][0] + sizes[j][0])
                req_y = 0.5 * (sizes[i][1] + sizes[j][1])
                if abs(dx) < req_x and abs(dy) < req_y:
                    ox = req_x - abs(dx)
                    oy = req_y - abs(dy)
                    if oy <= ox:
                        s = 1.0 if dy >= 0 else -1.0
                        pos_disp[i][1] -= 0.52 * oy * s
                        pos_disp[j][1] += 0.52 * oy * s
                    else:
                        s = 1.0 if dx >= 0 else -1.0
                        pos_disp[i][0] -= 0.52 * ox * s
                        pos_disp[j][0] += 0.52 * ox * s
                    moved = True
        for i in range(n):
            hw, hh = 0.5 * sizes[i][0], 0.5 * sizes[i][1]
            pos_disp[i][0] = np.clip(pos_disp[i][0], ax_bb.x0 + hw + 3, ax_bb.x1 - hw - 3)
            pos_disp[i][1] = np.clip(pos_disp[i][1], ax_bb.y0 + hh + 3, ax_bb.y1 - hh - 3)
        if not moved:
            break

    for t, pd_xy in zip(artists, pos_disp):
        dx_d, dy_d = inv.transform(pd_xy)
        t.set_position((float(dx_d), float(dy_d)))


def render_single_cell_embedding_atlas(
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
    df, cfg = _load_embedding_data(data_path, config_path)
    pal = get_profile_palette(profile)
    cycle = get_profile_cycle(profile)
    is_editorial = str(profile).lower() in ("nature", "cell")

    c_x = resolve_column(df, cfg, "x", ["x", "umap_1", "UMAP_1", "umap1", "spatial_x"])
    c_y = resolve_column(df, cfg, "y", ["y", "umap_2", "UMAP_2", "umap2", "spatial_y"])
    c_cl = resolve_column(df, cfg, "cluster", ["cluster", "cell_type", "lineage", "annotation", "state"])
    c_cont = resolve_column(df, cfg, "continuous_value", ["continuous_value", "pseudotime", "expression", "score"], required=False)

    work = df.dropna(subset=[c_x, c_y, c_cl]).copy()
    work[c_x] = pd.to_numeric(work[c_x], errors="coerce")
    work[c_y] = pd.to_numeric(work[c_y], errors="coerce")
    work = work.dropna(subset=[c_x, c_y]).reset_index(drop=True)
    if c_cont:
        work[c_cont] = pd.to_numeric(work[c_cont], errors="coerce")
    has_cont = c_cont is not None and work[c_cont].notna().sum() >= 10
    show_comp = bool(cfg.get("show_composition", True))

    clusters = work[c_cl].astype(str).value_counts().index.tolist()
    qual_editorial = [
        "#3B719F", "#C83E37", "#2E8B7A", "#D48A2C", "#7A5699", "#C26685",
        "#5E8C4A", "#A86442", "#4A7B9D", "#64748B",
    ]
    cl_color = {cl: (qual_editorial[i % len(qual_editorial)] if is_editorial else cycle[i % len(cycle)]) for i, cl in enumerate(clusters)}

    n_pts = len(work)
    pt_size = float(np.clip(4200.0 / max(n_pts, 120), 0.75 if mode == "paper" else 1.4, 8.5 if mode == "paper" else 14.0))

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(172.0 if has_cont else 110.0, 68.0)
    else:
        default_size = (8.8 if has_cont else 6.0, 4.6) if mode == "paper" else (10.0, 5.625)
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

    if has_cont and show_comp:
        # Extra invisible spacer column (0.28) between colorbar and composition bar prevents y-tick overlap!
        w_ratios = [1.0, 1.0, 0.04, 0.36, 0.42]
    elif has_cont:
        w_ratios = [1.0, 1.0, 0.045]
    elif show_comp:
        w_ratios = [1.0, 0.24, 0.48]
    else:
        w_ratios = [1.0]

    gs = gridspec.GridSpec(
        1,
        len(w_ratios),
        figure=fig,
        width_ratios=w_ratios,
        wspace=0.14 if has_cont else 0.16,
        left=0.06,
        right=0.96,
        bottom=0.11 if mode == "paper" else 0.13,
        top=min(top_margin - 0.04, 0.89 if (is_editorial and not eff_title) else (0.85 if mode == "paper" else 0.77)),
    )

    ax_cl = fig.add_subplot(gs[0, 0])
    xv = work[c_x].to_numpy(dtype=float)
    yv = work[c_y].to_numpy(dtype=float)
    xr = max(float(np.nanmax(xv) - np.nanmin(xv)), 1e-3)
    yr = max(float(np.nanmax(yv) - np.nanmin(yv)), 1e-3)
    xlim = (float(np.nanmin(xv)) - 0.08 * xr, float(np.nanmax(xv)) + 0.08 * xr)
    ylim = (float(np.nanmin(yv)) - 0.12 * yr, float(np.nanmax(yv)) + 0.08 * yr)

    # Deterministic shuffled draw order so no cluster artificially dominates foreground
    rng = np.random.default_rng(42)
    draw_ord = rng.permutation(n_pts)
    col_arr = [cl_color[str(c)] for c in work[c_cl].iloc[draw_ord]]
    ax_cl.scatter(
        xv[draw_ord],
        yv[draw_ord],
        c=col_arr,
        s=pt_size,
        alpha=0.82,
        linewidths=0.0,
        rasterized=True,
        zorder=2,
    )
    ax_cl.set_xlim(*xlim)
    ax_cl.set_ylim(*ylim)
    ax_cl.set_xticks([])
    ax_cl.set_yticks([])
    for sp in ax_cl.spines.values():
        sp.set_visible(False)
    ax_cl.set_title(
        humanize_label(cfg.get("left_title", f"Cell states (n = {n_pts:,})")),
        fontsize=spec["axis_title"],
        fontweight="normal" if (mode == "paper" and is_editorial) else "bold",
        pad=4,
    )
    _draw_inset_axes_arrows(
        ax_cl,
        str(cfg.get("xlabel", "UMAP 1")),
        str(cfg.get("ylabel", "UMAP 2")),
        fontsize=max(7.0, spec["annotation"] - 0.2),
        ink=spec["ink"],
    )

    centroids: list[tuple[float, float, str]] = []
    for cl in clusters[:12]:
        sub = work[work[c_cl].astype(str) == cl]
        if len(sub) >= 3:
            centroids.append((float(sub[c_x].median()), float(sub[c_y].median()), wrap_label(cl, max_chars=20, max_lines=1)))
    _repel_centroids(ax_cl, centroids, fontsize=max(7.0, spec["annotation"]), ink=spec["ink"])

    col_idx = 1
    if has_cont:
        ax_ct = fig.add_subplot(gs[0, col_idx])
        cax = fig.add_subplot(gs[0, col_idx + 1])
        col_idx += 2
        cv = work[c_cont].to_numpy(dtype=float)
        # Plot NaN cells in recessive light grey underneath, finite cells ordered low -> high on top
        na_mask = ~np.isfinite(cv)
        if np.any(na_mask):
            ax_ct.scatter(xv[na_mask], yv[na_mask], c="#E2E8F0", s=pt_size * 0.85, alpha=0.55, linewidths=0.0, rasterized=True, zorder=1)
        fin_idx = np.where(~na_mask)[0]
        fin_idx = fin_idx[np.argsort(cv[fin_idx])]
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "danqing_pt_ramp",
            ["#1D3557", "#3B719F", "#2E8B7A", "#E9C46A", "#C83E37"] if is_editorial else [pal["down_highlight"], pal["accent_1"], pal["accent_2"], pal["up_highlight"]],
        )
        vmin = float(np.nanpercentile(cv[fin_idx], 2))
        vmax = max(float(np.nanpercentile(cv[fin_idx], 98)), vmin + 1e-6)
        sc = ax_ct.scatter(
            xv[fin_idx],
            yv[fin_idx],
            c=cv[fin_idx],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            s=pt_size,
            alpha=0.88,
            linewidths=0.0,
            rasterized=True,
            zorder=2,
        )
        ax_ct.set_xlim(*xlim)
        ax_ct.set_ylim(*ylim)
        ax_ct.set_xticks([])
        ax_ct.set_yticks([])
        for sp in ax_ct.spines.values():
            sp.set_visible(False)
        ax_ct.set_title(
            humanize_label(cfg.get("right_title", humanize_label(c_cont))),
            fontsize=spec["axis_title"],
            fontweight="normal" if (mode == "paper" and is_editorial) else "bold",
            pad=4,
        )
        _draw_inset_axes_arrows(
            ax_ct,
            str(cfg.get("xlabel", "UMAP 1")),
            str(cfg.get("ylabel", "UMAP 2")),
            fontsize=max(7.0, spec["annotation"] - 0.2),
            ink=spec["ink"],
        )
        cb = fig.colorbar(sc, cax=cax)
        cb.set_label(humanize_label(cfg.get("cbar_label", humanize_label(c_cont))), fontsize=max(7.0, spec["legend"]), fontweight="normal")
        cb.ax.tick_params(labelsize=max(7.0, spec["tick"] - 0.3))
        cb.outline.set_linewidth(0.45)

    if show_comp:
        ax_bar = fig.add_subplot(gs[0, -1])
        vc = work[c_cl].astype(str).value_counts().reindex(clusters[:10]).fillna(0)
        pcts = (vc / max(n_pts, 1)) * 100.0
        y_pos = np.arange(len(pcts))
        ax_bar.barh(
            y_pos,
            pcts.to_numpy(dtype=float),
            height=0.64,
            color=[cl_color[c] for c in pcts.index],
            edgecolor="none",
            alpha=0.88,
        )
        for yi, pv in enumerate(pcts.to_numpy(dtype=float)):
            ax_bar.text(pv + 1.2, yi, f"{pv:.1f}%", ha="left", va="center", fontsize=max(7.0, spec["annotation"] - 0.2), color=spec["ink"])
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels([wrap_label(c, max_chars=20, max_lines=1) for c in pcts.index], fontsize=max(7.0, spec["annotation"] - 0.1))
        ax_bar.invert_yaxis()
        ax_bar.set_xlim(0.0, float(pcts.max()) * 1.38 if len(pcts) else 100.0)
        ax_bar.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax_bar.set_xlabel("Share (%)", fontsize=max(7.0, spec["annotation"]), fontweight="normal")
        ax_bar.set_title("Composition", fontsize=spec["axis_title"], fontweight="normal" if (mode == "paper" and is_editorial) else "bold", pad=4)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        ax_bar.tick_params(axis="x", labelsize=max(7.0, spec["annotation"] - 0.2))

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="single_cell_embedding_atlas",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"x": c_x, "y": c_y, "cluster": c_cl, "continuous_value": c_cont},
        n_rows=n_pts,
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "accent_3", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_cells": n_pts, "n_clusters": len(clusters), "rasterized_points": True, "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "single_cell_embedding_atlas",
        "High-density 600 DPI rasterized single-cell/spatial embedding atlas with L-shaped inset axes, repelled white-halo centroid labels, continuous overlay, and composition strip.",
    )
    ns = parser.parse_args()
    render_single_cell_embedding_atlas(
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
