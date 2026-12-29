#!/usr/bin/env python3
"""Danqing Cell 2026 Recipe: Detached-Zero Log10 Matrix Heatmap (`detached_zero_log_heatmap`).

Faithfully engineered from the design logic of scBaseCount (Arc Institute, Cell 189, 5932-5944,
Sep 17, 2026) Fig. 3B, hardened via Cold Visual Critic side-by-side audits:
  - Strict 1:1 square matrix tiles (`aspect="equal"`) sized analytically in physical millimeters.
  - Pure monochrome royal-cobalt/navy log10 ramp (`#FFFFFF -> #D0E5F5 -> #5CA4D4 -> #1464AC -> #072A64`)
    paired with mid-tone cool neutral gray (`#A6ACAC`) for exact zeros so true absence stands cleanly
    apart from rare low-positive near-white counts (`10^0 - 10^1`).
  - Bold title centered directly over the heatmap grid with snug 8 pt clearance.
  - Collision-free 45-degree rotated x-axis labels (single-line up to 24 chars, ultra-tight leading
    0.82 on rare wrapped labels with clean diagonal anchoring).
  - Clean colorbar free of minor-tick stubble + vertically centered, exact-width detached gray `0`
    tile whose `"0"` label aligns strictly along the same column as `10^0..10^n`.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
    export_recipe_outputs,
    humanize_label,
    load_table_and_config,
    mm_to_in,
    parse_aspect,
    resolve_column,
    wrap_label,
)

# Exact scBaseCount Fig 3B monochrome royal-cobalt/navy LUT (rich mid-tones against #A6ACAC gray zeros)
_CELL_BLUE_STOPS = (
    (0.00, "#FFFFFF"),
    (0.15, "#DCECF8"),
    (0.32, "#8AC0E2"),
    (0.52, "#3890C8"),
    (0.75, "#115EA8"),
    (1.00, "#072860"),
)


def _build_cell_log_cmap(cmap_name: str | None, zero_hex: str) -> mcolors.Colormap:
    if cmap_name and cmap_name.lower() not in ("cell_blue", "default", "scbasecount"):
        return plt.get_cmap(cmap_name).with_extremes(bad=zero_hex)
    cm = mcolors.LinearSegmentedColormap.from_list("danqing_cell_blue", list(_CELL_BLUE_STOPS), N=256)
    return cm.with_extremes(bad=zero_hex)


def render_detached_zero_log_heatmap(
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
    is_editorial = str(profile).lower() in ("nature", "cell")

    c_row = resolve_column(df, cfg, "row_var", ["row_var", "tissue", "row", "feature"])
    c_col = resolve_column(df, cfg, "col_var", ["col_var", "cell_type", "col", "organ"])
    c_val = resolve_column(df, cfg, "value", ["value", "count", "n_cells", "score"])

    work = df.copy()
    work[c_val] = pd.to_numeric(work[c_val], errors="coerce").fillna(0.0).clip(lower=0.0)

    row_order = list(cfg.get("row_order") or dict.fromkeys(work[c_row].astype(str).tolist()))
    col_order = list(cfg.get("col_order") or dict.fromkeys(work[c_col].astype(str).tolist()))
    piv = work.pivot_table(index=c_row, columns=c_col, values=c_val, aggfunc="sum", fill_value=0.0)
    piv = piv.reindex(
        index=[r for r in row_order if r in piv.index],
        columns=[c for c in col_order if c in piv.columns],
        fill_value=0.0,
    )
    mat = piv.to_numpy(dtype=float)
    n_rows, n_cols = mat.shape

    pos = mat[mat > 0.0]
    vmin_raw = float(pos.min()) if len(pos) else 1.0
    vmax_raw = float(pos.max()) if len(pos) else 10.0
    vmin = float(cfg.get("vmin", 1.0 if vmin_raw >= 1.0 else vmin_raw))
    vmax = float(cfg.get("vmax", max(vmax_raw, vmin * 10.0)))

    masked = np.ma.masked_where(mat <= 0.0, mat)
    zero_hex = str(cfg.get("zero_color") or "#A6ACAC")
    cmap = _build_cell_log_cmap(cfg.get("cmap"), zero_hex)

    # Exact physical-millimeter layout guaranteeing STRICT 1:1 SQUARE tiles + crisp balanced margins!
    # cell_mm >= 5.3 ensures perpendicular 45-deg column lane >= 10.6 pt so even wrapped 2-line
    # x-labels sit cleanly between neighbors with symmetric whitespace on both left and right.
    cell_mm = 5.3 if max(n_rows, n_cols) >= 14 else 6.4
    hm_w_mm = n_cols * cell_mm
    hm_h_mm = n_rows * cell_mm
    left_mm = 26.5
    gap_cb_mm = 4.0
    cb_w_mm = 4.4
    right_mm = 16.0
    top_mm = 10.5
    bottom_mm = 29.5

    total_w_mm = left_mm + hm_w_mm + gap_cb_mm + cb_w_mm + right_mm
    total_h_mm = top_mm + hm_h_mm + bottom_mm

    default_size = mm_to_in(total_w_mm, total_h_mm)
    figsize = parse_aspect(cfg.get("aspect", {}).get(mode, ""), default_size)
    fig = plt.figure(figsize=figsize, dpi=dpi)

    # Exact axes boxes in figure fractions (1:1 square heatmap + symmetrically centered colorbar + detached 0 box)
    ax_x0 = left_mm / total_w_mm
    ax_y0 = bottom_mm / total_h_mm
    ax_w = hm_w_mm / total_w_mm
    ax_h = hm_h_mm / total_h_mm
    ax = fig.add_axes([ax_x0, ax_y0, ax_w, ax_h])

    cb_x0 = (left_mm + hm_w_mm + gap_cb_mm) / total_w_mm
    cb_wf = cb_w_mm / total_w_mm
    z_h_mm = cb_w_mm * 0.62          # sleek 1:1.6 detached 0 rectangle matching P20 Fig 3B
    z_gap_mm = 3.2
    cb_block_mm = hm_h_mm * 0.86
    cb_h_mm = max(20.0, cb_block_mm - z_gap_mm - z_h_mm)
    cb_top_pad_mm = (hm_h_mm - cb_block_mm) / 2.0
    z_y0_mm = bottom_mm + cb_top_pad_mm
    cb_y0_mm = z_y0_mm + z_h_mm + z_gap_mm

    cax = fig.add_axes([cb_x0, cb_y0_mm / total_h_mm, cb_wf, cb_h_mm / total_h_mm])
    zax = fig.add_axes([cb_x0, z_y0_mm / total_h_mm, cb_wf, z_h_mm / total_h_mm])

    im = ax.imshow(
        masked, aspect="equal", cmap=cmap,
        norm=mcolors.LogNorm(vmin=vmin, vmax=vmax),
        interpolation="nearest",
    )

    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))

    # Keep <= 22-char labels single-line (matching P20 Fig 3B: "Natural killer cell", "Progenitor/stem cell");
    # wrap only ultra-long names (>22 chars) with tight 0.82 leading.
    # CRITICAL 45-DEG GEOMETRY INVARIANT: ALL x-tick labels (1-line AND 2-line) MUST share uniform
    # va="center", multialignment="right", rotation_mode="anchor" with a uniform small downward offset
    # so every label's perpendicular midline aligns cleanly with its tick lane (mixing va="top" on 1-line
    # with va="center" on 2-line shifts line 1 leftward into the preceding column!).
    x_labels = [wrap_label(str(c), max_chars=22, max_lines=2) for c in piv.columns]
    y_labels = [wrap_label(str(r), max_chars=24, max_lines=1) for r in piv.index]
    tick_fs = max(6.3, min(spec["tick"], 7.4 if n_rows <= 16 else 6.7))
    ax.set_xticklabels(
        x_labels, rotation=45, ha="right", va="center", rotation_mode="anchor",
        multialignment="right", fontsize=tick_fs, color=spec["ink"], linespacing=0.84,
    )
    ax.set_yticklabels(y_labels, fontsize=tick_fs, color=spec["ink"])
    # IMPORTANT: call tick_params BEFORE applying per-label ScaledTranslation, because
    # tick_params resets tick label transforms!
    ax.tick_params(axis="both", which="major", length=2.0, width=0.50, color="#333333", pad=2.2)
    shift_x_lbl = mtransforms.ScaledTranslation(0.5 / 72.0, -3.0 / 72.0, fig.dpi_scale_trans)
    # For 2-line labels, slide purely ALONG the 45-deg text axis (-d, -d) so perpendicular lane
    # clearance against left/right neighbors changes by EXACTLY 0.0 pt while top ascenders clear the spine!
    shift_2line_along = mtransforms.ScaledTranslation((0.5 - 2.4) / 72.0, (-3.0 - 2.4) / 72.0, fig.dpi_scale_trans)
    for lbl_obj, lbl_str in zip(ax.get_xticklabels(), x_labels):
        lbl_obj.set_transform(lbl_obj.get_transform() + (shift_2line_along if "\n" in lbl_str else shift_x_lbl))

    # Subtle 0.45 pt interior white gridlines (drawn cleanly INSIDE frame so zero corner notches!)
    for xi in np.arange(0.5, n_cols - 0.5, 1.0):
        ax.axvline(xi, color="#FFFFFF", linewidth=0.50, zorder=3)
    for yi in np.arange(0.5, n_rows - 0.5, 1.0):
        ax.axhline(yi, color="#FFFFFF", linewidth=0.50, zorder=3)

    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#333333")
        sp.set_linewidth(0.60)
        sp.set_zorder(5)

    # Bold centered title snugly directly over the heatmap grid (NOT floating over left y-labels!)
    eff_title = title if title is not None else cfg.get("title")
    subtitle_suppressed = bool(mode == "paper" and (subtitle or cfg.get("subtitle")))
    if eff_title:
        ax.set_title(
            humanize_label(eff_title),
            fontsize=max(8.2, min(spec["title"], 9.2)),
            fontweight="bold",
            color=spec["ink"],
            loc="center",
            pad=8.5,
        )
    if panel_tag or cfg.get("panel_tag"):
        fig.text(
            0.02, 0.96, str(panel_tag or cfg.get("panel_tag")),
            fontsize=spec["panel_tag"], fontweight="bold", color="#000000", ha="left", va="top",
        )

    # Clean colorbar (ZERO dense minor-tick stubble!)
    cb = fig.colorbar(im, cax=cax)
    cb.locator = mticker.LogLocator(base=10.0, numticks=9)
    cb.update_ticks()
    cb.ax.minorticks_off()
    cb.set_label(humanize_label(cfg.get("cbar_label", "Cell count")), fontsize=max(7.2, tick_fs + 0.5), color=spec["ink"], labelpad=5.0)
    cb_tick_len = 2.0
    cb_tick_pad = 3.0
    cb.ax.tick_params(which="major", labelsize=tick_fs, length=cb_tick_len, width=0.50, pad=cb_tick_pad, colors=spec["ink"])
    cb.outline.set_edgecolor("#333333")
    cb.outline.set_linewidth(0.55)

    # Physically detached exact-width "0" tile whose label aligns strictly along the 10^0..10^n text column!
    zax.set_facecolor(zero_hex)
    zax.set_xticks([])
    zax.yaxis.tick_right()
    zax.set_yticks([0.5])
    zax.set_yticklabels([str(cfg.get("zero_label") or "0")], fontsize=tick_fs, color=spec["ink"])
    zax.set_ylim(0.0, 1.0)
    zax.tick_params(axis="y", which="major", right=True, length=0.0, pad=cb_tick_len + cb_tick_pad)
    for sp in zax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#333333")
        sp.set_linewidth(0.55)

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="detached_zero_log_heatmap",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"row_var": c_row, "col_var": c_col, "value": c_val},
        n_rows=len(work),
        semantic_colors_used=["down_highlight", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={
            "profile": profile,
            "matrix_shape": [n_rows, n_cols],
            "zero_cell_count": int(np.sum(mat <= 0.0)),
            "zero_color": zero_hex,
            "subtitle_suppressed_in_paper": subtitle_suppressed,
        },
    )


def main() -> int:
    parser = build_recipe_argparser(
        "detached_zero_log_heatmap",
        "High-density square-cell monochrome log10 matrix heatmap with mid-gray detached zero tile (Cell 2026 P20 Fig 3B).",
    )
    ns = parser.parse_args()
    render_detached_zero_log_heatmap(
        ns.data, ns.out_prefix, config_path=ns.config, mode=ns.mode, profile=ns.profile,
        transparent=ns.transparent, title=ns.title, panel_tag=ns.panel_tag, subtitle=ns.subtitle, dpi=ns.dpi,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
