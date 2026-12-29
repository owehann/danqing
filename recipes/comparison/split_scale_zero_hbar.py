#!/usr/bin/env python3
"""Danqing Cell 2026 Recipe: Split-Scale Zero-Baseline Horizontal Bars (`split_scale_zero_hbar`).

Faithfully engineered from the design logic of scBaseCount (Arc Institute, Cell 189, 5932-5944,
Sep 17, 2026) Fig. 1B-C, hardened via Cold Visual Critic side-by-side audits:
  - Physical-millimeter exact `add_axes` geometry guaranteeing 100.0% identical per-row physical
    bar height (`row_mm`) across Major and Minor panels, slender Cell vertical column aspect ratio,
    and symmetric top/bottom inner padding.
  - Generous inter-panel whitespace with top-mounted x-axes (`0, 100, 200, 300` / `0, 2, 4, 6, 8`)
    and subtle minor vertical gridlines so values are readable at a glance with zero `1e8` clutter.
  - Delicate 0.45-0.55 pt dark-charcoal hairlines on bars, frames, and ticks (zero heavy toy ink).
  - Flush right-aligned bold column header (`Organism` / `Tissue`) aligned on the top tick baseline,
    italic scientific binomials, and clean frameless legend.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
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

_BINOMIAL_RE = re.compile(r"^[A-Z]\.\s+[a-z][a-z\-]+$|^[A-Z][a-z]+\s+[a-z]{3,}$")


def _choose_unit_divisor(max_val: float, cfg_unit: str | None = None) -> tuple[float, str]:
    if cfg_unit:
        u = cfg_unit.strip().lower()
        if u in ("millions", "million", "m"):
            return 1e6, "millions"
        if u in ("thousands", "thousand", "k"):
            return 1e3, "thousands"
        if u in ("raw", "none", "1"):
            return 1.0, ""
    if max_val >= 2e6:
        return 1e6, "millions"
    if max_val >= 5e3:
        return 1e3, "thousands"
    return 1.0, ""


def _nice_axis_ticks(vmax: float) -> tuple[float, list[float], list[float]]:
    """Compute crisp Cell-style major ticks (4-5 intervals, e.g. 0,100,200,300 or 0,2,4,6,8) + half-step minor grid."""
    if vmax <= 0:
        return 1.0, [0.0, 0.5, 1.0], [0.25, 0.75]
    raw_step = vmax / 4.1
    mag = 10.0 ** np.floor(np.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.2:
        step = 1.0 * mag
    elif norm <= 2.3:
        step = 2.0 * mag
    elif norm <= 3.5:
        step = 2.5 * mag
    elif norm <= 6.5:
        step = 5.0 * mag
    else:
        step = 10.0 * mag

    # Include major ticks up to vmax (cleanly matching 0,2,4,6,8 for vmax=9.2 and 0,100,200,300 for vmax=298)
    n_major = int(np.floor((vmax * 1.02) / step))
    if n_major < 3:
        step /= 2.0
        n_major = int(np.floor((vmax * 1.02) / step))
    if n_major > 5:
        step *= 2.0
        n_major = int(np.floor((vmax * 1.02) / step))
    majors = [float(i * step) for i in range(n_major + 1)]
    xmax = max(vmax * 1.06, majors[-1] + 0.35 * step)
    minors = [float((i + 0.5) * step) for i in range(n_major + 1) if (i + 0.5) * step < xmax]
    return float(xmax), majors, minors


def _fmt_tick(v: float) -> str:
    if abs(v) < 1e-9:
        return "0"
    if abs(v - round(v)) < 1e-6:
        return f"{int(round(v))}"
    return f"{v:.1f}"


def render_split_scale_zero_hbar(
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

    c_cat = resolve_column(df, cfg, "category", ["category", "organism", "tissue", "label"])
    c_val = resolve_column(df, cfg, "value", ["value", "count", "n_cells", "primary_value"])
    c_ref = resolve_column(df, cfg, "value_ref", ["value_ref", "ref_value", "baseline", "comparator"], required=False)
    c_tier = resolve_column(df, cfg, "scale_tier", ["scale_tier", "tier", "group"], required=False)

    work = df.copy()
    work[c_val] = pd.to_numeric(work[c_val], errors="coerce").fillna(0.0).clip(lower=0.0)
    if c_ref:
        work[c_ref] = pd.to_numeric(work[c_ref], errors="coerce").fillna(0.0).clip(lower=0.0)
    work = work.dropna(subset=[c_cat]).reset_index(drop=True)

    sort_key = work[c_val] if not c_ref else np.maximum(work[c_val], work[c_ref])
    work = work.assign(_sort=sort_key).sort_values("_sort", ascending=False).drop(columns=["_sort"]).reset_index(drop=True)

    if c_tier:
        maj = work[work[c_tier].astype(str).str.lower().isin({"major", "primary", "high"})].copy()
        min_df = work[~work.index.isin(maj.index)].copy()
    else:
        cut = float(cfg.get("major_threshold", float(sort_key.max()) * 0.15))
        maj = work[sort_key >= cut].copy()
        min_df = work[sort_key < cut].copy()
    if maj.empty or min_df.empty:
        mid = max(1, min(3, len(work) // 3))
        maj = work.iloc[:mid].copy()
        min_df = work.iloc[mid:].copy()

    maj = maj.iloc[::-1].reset_index(drop=True)
    min_df = min_df.iloc[::-1].reset_index(drop=True)
    n_maj, n_min = len(maj), len(min_df)

    all_max = float(work[c_val].max()) if not c_ref else float(max(work[c_val].max(), work[c_ref].max()))
    divisor, unit_lbl = _choose_unit_divisor(all_max, cfg.get("unit_scale"))
    base_xlabel = humanize_label(cfg.get("xlabel", "Cell count"))
    full_xlabel = f"{base_xlabel} ({unit_lbl})" if (unit_lbl and unit_lbl not in base_xlabel.lower()) else base_xlabel

    # Exact physical-millimeter layout matching Cell 2026 scBaseCount Fig 1B slender vertical column!
    # CRITICAL INVARIANT: box height in mm MUST be strictly proportional to exact data ylim span
    # so physical per-bar thickness ratio between Major and Minor panels is mathematically 1.0000x!
    half_pair = 0.36 if c_ref else 0.28
    pad_rows = 0.26
    y_span_maj = (n_maj - 1.0) + 2.0 * (half_pair + pad_rows)
    y_span_min = (n_min - 1.0) + 2.0 * (half_pair + pad_rows)
    row_mm = 4.2 if (n_maj + n_min) >= 14 else 5.4
    maj_box_mm = y_span_maj * row_mm
    min_box_mm = y_span_min * row_mm

    eff_title = None if (is_editorial and mode == "paper" and not title) else (title or cfg.get("title"))
    top_title_mm = (11.5 if (eff_title and len(str(eff_title)) > 26) else 8.0) if eff_title else 1.2
    top_axis_hdr_mm = 8.6      # crisp tight room for "Cell count (millions)" + top ticks
    inter_gap_mm = 9.4         # cohesive Cell split-panel gap (~15 px clear whitespace below upper spine!)
    bottom_mm = 2.6

    total_h_mm = top_title_mm + top_axis_hdr_mm + maj_box_mm + inter_gap_mm + min_box_mm + bottom_mm
    left_lbl_mm = float(cfg.get("label_width_mm", 30.5))
    plot_w_mm = float(cfg.get("plot_width_mm", 30.0 if mode == "paper" else 52.0))
    right_mm = 3.5
    total_w_mm = left_lbl_mm + plot_w_mm + right_mm

    default_size = mm_to_in(total_w_mm, total_h_mm)
    figsize = parse_aspect(cfg.get("aspect", {}).get(mode, ""), default_size)
    fig = plt.figure(figsize=figsize, dpi=dpi)

    _, subtitle_suppressed = set_figure_titles(
        fig, mode, title=eff_title, subtitle=subtitle or cfg.get("subtitle"),
        spec=spec, panel_tag=panel_tag or cfg.get("panel_tag"),
    )

    # Exact fractional coordinates from physical mm budget -> 100.00% identical bar thickness across panels!
    x0_f = left_lbl_mm / total_w_mm
    pw_f = plot_w_mm / total_w_mm
    y_min_bot_f = bottom_mm / total_h_mm
    h_min_f = min_box_mm / total_h_mm
    y_maj_bot_f = (bottom_mm + min_box_mm + inter_gap_mm) / total_h_mm
    h_maj_f = maj_box_mm / total_h_mm

    ax_maj = fig.add_axes([x0_f, y_maj_bot_f, pw_f, h_maj_f])
    ax_min = fig.add_axes([x0_f, y_min_bot_f, pw_f, h_min_f])

    col_primary = "#54B4EC" if is_editorial else pal["down_highlight"]
    col_ref = "#DC6464" if is_editorial else pal["up_highlight"]
    edge_col = "#2E2E2E"
    frame_col = "#5A5A5A"

    primary_name = str(cfg.get("primary_label") or "Primary")
    ref_name = str(cfg.get("ref_label") or "Comparator")
    cat_header = humanize_label(cfg.get("category_header") or c_cat.replace("_", " ").title())
    italic_auto = cfg.get("italic_categories")

    def _is_italic_label(s: str) -> bool:
        if italic_auto is not None:
            return bool(italic_auto)
        return bool(_BINOMIAL_RE.match(s.strip()))

    tick_fs = max(6.6, min(spec["tick"], 7.6))
    hdr_fs = max(7.0, min(spec["axis_title"], 8.2))

    for p_idx, (ax, sub) in enumerate([(ax_maj, maj), (ax_min, min_df)]):
        n_r = len(sub)
        ys = np.arange(n_r, dtype=float)
        v_prim = sub[c_val].to_numpy(dtype=float) / divisor
        v_ref = (sub[c_ref].to_numpy(dtype=float) / divisor) if c_ref else None

        vmax_panel = float(v_prim.max()) if v_ref is None else float(max(v_prim.max(), v_ref.max()))
        xlim_hi, xticks, xminors = _nice_axis_ticks(vmax_panel)

        if v_ref is not None:
            bh = 0.36
            ax.barh(
                ys + bh / 2.0, v_ref, height=bh,
                color=col_ref, edgecolor=edge_col, linewidth=0.45,
                label=ref_name if p_idx == 0 else None, zorder=3,
            )
            ax.barh(
                ys - bh / 2.0, v_prim, height=bh,
                color=col_primary, edgecolor=edge_col, linewidth=0.45,
                label=primary_name if p_idx == 0 else None, zorder=3,
            )
        else:
            bh = 0.56
            ax.barh(
                ys, v_prim, height=bh,
                color=col_primary, edgecolor=edge_col, linewidth=0.45,
                label=primary_name if p_idx == 0 else None, zorder=3,
            )

        ax.set_xlim(-xlim_hi * 0.045, xlim_hi)
        # Strict symmetric centering using exact same half_pair + pad_rows as box height math -> 1.0000x bar invariance!
        ax.set_ylim(-half_pair - pad_rows, (n_r - 1.0) + half_pair + pad_rows)
        ax.set_xticks(xticks)
        ax.set_xticklabels([_fmt_tick(t) for t in xticks], fontsize=tick_fs, color=spec["ink"])
        ax.set_xticks(xminors, minor=True)
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel(full_xlabel, fontsize=hdr_fs, color=spec["ink"], labelpad=2.0)

        ax.set_yticks(ys)
        y_labels = [wrap_label(str(c), max_chars=24, max_lines=1) for c in sub[c_cat].tolist()]
        ax.set_yticklabels(y_labels, fontsize=tick_fs, color=spec["ink"])
        for tick_lbl, raw_s in zip(ax.get_yticklabels(), sub[c_cat].astype(str).tolist()):
            if _is_italic_label(raw_s):
                tick_lbl.set_fontstyle("italic")

        # Ultra-delicate Cell interior gridlines (major + minor vertical + row horizontal)
        ax.xaxis.grid(True, which="major", color="#EBEBEB", linewidth=0.45, zorder=0)
        ax.xaxis.grid(True, which="minor", color="#F4F4F4", linewidth=0.35, zorder=0)
        ax.yaxis.grid(True, which="major", color="#F2F2F2", linewidth=0.40, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", which="major", top=True, bottom=False, length=2.0, width=0.50, color=frame_col, pad=2.0)
        ax.tick_params(axis="x", which="minor", top=False, bottom=False, length=0)
        ax.tick_params(axis="y", which="major", left=True, right=False, length=2.0, width=0.50, color=frame_col, pad=2.5)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(frame_col)
            sp.set_linewidth(0.55)

        # Bold column header ("Organism" / "Tissue") flush right-aligned directly above the y-tick species edge!
        if p_idx == 0:
            ax.annotate(
                cat_header,
                xy=(0.0, 1.0), xycoords="axes fraction",
                xytext=(-4.5, 4.0), textcoords="offset points",
                ha="right", va="bottom",
                fontsize=hdr_fs, fontweight="bold", color=spec["ink"],
                annotation_clip=False,
            )

    if c_ref:
        handles, labels = ax_maj.get_legend_handles_labels()
        if len(handles) == 2:
            handles, labels = [handles[1], handles[0]], [labels[1], labels[0]]
        ax_min.legend(
            handles, labels,
            loc="lower right", bbox_to_anchor=(0.97, 0.02),
            frameon=True, facecolor="#FFFFFF", edgecolor="none", framealpha=0.96,
            fontsize=max(6.4, tick_fs - 0.2),
            handlelength=0.95, handleheight=0.85, labelspacing=0.35, borderpad=0.25,
        )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="split_scale_zero_hbar",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"category": c_cat, "value": c_val, "value_ref": c_ref, "scale_tier": c_tier},
        n_rows=len(work),
        semantic_colors_used=["down_highlight", "up_highlight"] if c_ref else ["down_highlight"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={
            "profile": profile,
            "major_count": n_maj,
            "minor_count": n_min,
            "unit_scale": unit_lbl or "raw",
            "subtitle_suppressed_in_paper": subtitle_suppressed,
        },
    )


def main() -> int:
    parser = build_recipe_argparser(
        "split_scale_zero_hbar",
        "Vertically stacked equal-row-height split-scale zero-baseline horizontal bars (Cell 2026 P20 Fig 1B-C).",
    )
    ns = parser.parse_args()
    render_split_scale_zero_hbar(
        ns.data, ns.out_prefix, config_path=ns.config, mode=ns.mode, profile=ns.profile,
        transparent=ns.transparent, title=ns.title, panel_tag=ns.panel_tag, subtitle=ns.subtitle, dpi=ns.dpi,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
