#!/usr/bin/env python3
"""Danqing P0 Recipe: Raincloud Distribution Comparison (`raincloud_diff`, V-Deep Print Physics).

Replaces naked boxplots and plain violins with a 4-layer publication raincloud stack:
L1 right half-violin KDE (hollow or OKLCH low-chroma wash + crisp stroke) ->
L2 central narrow capless box + crisp median ->
L3 left jittered individual sample points -> L4 floating italic P brackets (`× 10⁻ⁿ`).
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
from scipy import stats

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
    deterministic_jitter,
    editorial_fill_stroke,
    export_recipe_outputs,
    format_sci_pvalue,
    get_profile_cycle,
    humanize_label,
    load_table_and_config,
    mm_to_in,
    parse_aspect,
    resolve_column,
    set_figure_titles,
    wrap_label,
)


def _parse_bounds(raw: object) -> tuple[float, float] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        lo, hi = float(raw[0]), float(raw[1])
        return (lo, hi) if lo < hi else None
    s = str(raw).strip()
    if not s or "," not in s:
        return None
    parts = [p.strip() for p in s.split(",", 1)]
    lo, hi = float(parts[0]), float(parts[1])
    return (lo, hi) if lo < hi else None


def _auto_detect_bounds(ylabel: str, all_vals: np.ndarray) -> tuple[float, float] | None:
    if len(all_vals) == 0:
        return None
    lo_d, hi_d = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
    low = str(ylabel or "").lower()
    if ("(r)" in low or "correlation" in low or "spearman" in low or "pearson" in low) and (-1.0001 <= lo_d and hi_d <= 1.0001):
        return (-1.0, 1.0)
    if ("(%)" in low or "percent" in low or "percentage" in low) and (-0.001 <= lo_d and hi_d <= 100.001):
        return (0.0, 100.0)
    if any(k in low for k in ("proportion", "fraction", "probability", "auc", "auroc", "auprc")) and (-0.001 <= lo_d and hi_d <= 1.0001):
        return (0.0, 1.0)
    return None


def render_raincloud_diff(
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
    bounds: tuple[float, float] | str | None = None,
    dpi: int = 300,
) -> dict:
    spec = apply_danqing_theme(mode, profile=profile)
    df, cfg = load_table_and_config(data_path, config_path)
    is_editorial = str(profile).lower() in ("nature", "cell", "replicate")
    is_replicate = str(profile).lower() == "replicate"
    layout_style = str(cfg.get("layout_style", "raincloud")).lower()
    use_violin_box = layout_style in ("nature_violin_box", "violin_box", "violin")

    c_grp = resolve_column(df, cfg, "group", ["group", "arm", "cohort", "condition"])
    c_val = resolve_column(df, cfg, "value", ["value", "score", "expression", "metric"])

    work = df.dropna(subset=[c_grp, c_val]).copy()
    work[c_val] = pd.to_numeric(work[c_val], errors="coerce")
    work = work.dropna(subset=[c_val]).reset_index(drop=True)

    groups = list(dict.fromkeys(work[c_grp].astype(str).tolist()))
    n_grp = len(groups)
    cycle = get_profile_cycle(profile)
    custom_gc = {str(k): str(v) for k, v in cfg.get("group_colors", {}).items()}
    grp_colors = [custom_gc.get(g, cycle[i % len(cycle)]) for i, g in enumerate(groups)]

    if mode == "paper" and is_editorial:
        w_mm = max(72.0, min(140.0, 22.0 * n_grp + 24.0))
        default_size = mm_to_in(w_mm, 64.0)
    else:
        default_size = (6.6, 4.4) if mode == "paper" else (10.0, 5.625)
    figsize = parse_aspect(cfg.get("aspect", {}).get(mode, ""), default_size)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    eff_title = title or cfg.get("title") if (is_replicate or not (is_editorial and mode == "paper")) else (title if title else None)
    use_ax_title = bool(cfg.get("title_in_axes", use_violin_box and is_replicate))
    top_margin, subtitle_suppressed = set_figure_titles(
        fig,
        mode,
        title=None if use_ax_title else eff_title,
        subtitle=subtitle or cfg.get("subtitle"),
        spec=spec,
        panel_tag=panel_tag or cfg.get("panel_tag"),
    )
    fig.subplots_adjust(
        left=0.22 if (use_violin_box and is_replicate) else (0.16 if is_editorial else 0.14),
        right=0.97,
        bottom=0.20 if mode == "paper" else 0.19,
        top=min(top_margin - (0.09 if use_ax_title else 0.03), 0.84 if use_ax_title else (0.92 if (is_editorial and not eff_title) else (0.88 if mode == "paper" else 0.80))),
    )
    if use_ax_title and eff_title:
        ax.set_title(
            str(eff_title),
            loc=str(cfg.get("title_align", "center")),
            fontsize=spec["axis_title"],
            fontweight=str(cfg.get("title_weight", "normal")),
            color=spec["ink"],
            pad=7,
        )

    all_vals_raw = work[c_val].to_numpy(dtype=float)
    raw_ylabel = str(cfg.get("ylabel", "Measured score"))
    ylabel_clean = "\n".join(humanize_label(ln) for ln in raw_ylabel.split("\n"))
    eff_bounds = _parse_bounds(bounds if bounds is not None else cfg.get("bounds"))
    if eff_bounds is None and cfg.get("auto_bounds", True):
        eff_bounds = _auto_detect_bounds(ylabel_clean, all_vals_raw)

    # Auto-detect extreme multi-order positive skew (e.g. viral titers 1e1..1e9) -> log10 display
    use_log10 = False
    pos_nonzero = all_vals_raw[all_vals_raw > 0]
    if (
        eff_bounds is None
        and len(all_vals_raw) >= 6
        and float(np.nanmin(all_vals_raw)) >= 0.0
        and len(pos_nonzero) >= 6
        and float(np.nanmax(all_vals_raw)) / max(float(np.nanmedian(pos_nonzero)), 1e-12) > 60.0
    ):
        use_log10 = True
        work[c_val] = np.log10(np.maximum(all_vals_raw, 0.0) + 1.0)
        ylabel_clean = f"log10({ylabel_clean} + 1)"

    all_vals = work[c_val].to_numpy(dtype=float)
    y_min = float(np.nanmin(all_vals)) if len(all_vals) else 0.0
    y_max = float(np.nanmax(all_vals)) if len(all_vals) else 1.0
    y_span = max(y_max - y_min, 1e-6)
    nonneg_lower = (eff_bounds is None) and (y_min >= 0.0)

    group_arrays: list[np.ndarray] = []
    kde_hi_bound = y_max
    kde_lo_bound = y_min
    for i, g in enumerate(groups):
        vals = work.loc[work[c_grp].astype(str) == g, c_val].to_numpy(dtype=float)
        group_arrays.append(vals)
        col = grp_colors[i]
        fill_col, stroke_col = editorial_fill_stroke(col, style="wash" if is_editorial else "solid")

        # L1: Right-side half-violin KDE OR full symmetric Nature violin+boxplot
        if len(vals) >= 3 and np.nanstd(vals) > 1e-9:
            base_kde = stats.gaussian_kde(vals)
            bw = float(base_kde.factor * np.nanstd(vals))
            y_lo_k = float(np.min(vals)) - 1.05 * bw
            y_hi_k = float(np.max(vals)) + 1.05 * bw
            hit_lo = False
            hit_hi = False
            if eff_bounds is not None:
                b_lo, b_hi = eff_bounds
                if y_lo_k < b_lo:
                    y_lo_k = b_lo
                    hit_lo = True
                if y_hi_k > b_hi:
                    y_hi_k = b_hi
                    hit_hi = True
                reflected = np.concatenate([vals, 2.0 * b_lo - vals, 2.0 * b_hi - vals])
                kde = stats.gaussian_kde(reflected, bw_method=base_kde.factor)
            elif nonneg_lower and y_lo_k < 0.0:
                y_lo_k = 0.0
                hit_lo = True
                reflected = np.concatenate([vals, -vals])
                kde = stats.gaussian_kde(reflected, bw_method=base_kde.factor)
            else:
                kde = base_kde
            grid_y = np.linspace(y_lo_k, y_hi_k, 160)
            dens = kde(grid_y)
            taper = np.ones_like(dens)
            k_edge = 24
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, k_edge)))
            if not hit_lo:
                taper[:k_edge] = ramp
            else:
                taper[0] = 0.0
            if not hit_hi:
                taper[-k_edge:] = ramp[::-1]
            else:
                taper[-1] = 0.0
            dens = dens * taper
            max_w = 0.34 if use_violin_box else 0.28
            dens_norm = dens / max(float(np.max(dens)), 1e-9) * max_w
            kde_lo_bound = min(kde_lo_bound, y_lo_k)
            kde_hi_bound = max(kde_hi_bound, y_hi_k)
            if use_violin_box:
                ax.fill_betweenx(
                    grid_y,
                    i - dens_norm,
                    i + dens_norm,
                    facecolor=col,
                    edgecolor="none",
                    alpha=0.88,
                    zorder=2,
                )
            else:
                ax.fill_betweenx(
                    grid_y,
                    i + 0.07,
                    i + 0.07 + dens_norm,
                    facecolor=fill_col if is_editorial else col,
                    edgecolor=stroke_col,
                    linewidth=0.65 if is_editorial else 0.7,
                    alpha=0.88 if is_editorial else 0.45,
                    zorder=2,
                )

        # L2: Central narrow capless box + median bar (placed above scatter dots in nature_violin_box!)
        if len(vals) >= 1:
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            iqr = q3 - q1
            lo_w = float(np.min(vals[vals >= q1 - 1.5 * iqr])) if len(vals) else q1
            hi_w = float(np.max(vals[vals <= q3 + 1.5 * iqr])) if len(vals) else q3
            bx_col = "#1A1A1A" if use_violin_box else (stroke_col if is_editorial else spec["ink"])
            bx_lw = 0.75 if use_violin_box else (0.65 if is_editorial else 0.85)
            bx_c = float(i) if use_violin_box else (i - 0.03)
            bx_hw = 0.068 if use_violin_box else 0.044
            ax.plot([bx_c, bx_c], [lo_w, q1], color=bx_col, linewidth=bx_lw, zorder=5 if use_violin_box else 3)
            ax.plot([bx_c, bx_c], [q3, hi_w], color=bx_col, linewidth=bx_lw, zorder=5 if use_violin_box else 3)
            ax.add_patch(
                mpatches.Rectangle(
                    (bx_c - bx_hw, q1),
                    2.0 * bx_hw,
                    max(q3 - q1, y_span * 0.005),
                    facecolor="#333333" if use_violin_box else "#FFFFFF",
                    edgecolor=bx_col,
                    linewidth=bx_lw,
                    zorder=6 if use_violin_box else 4,
                )
            )
            ax.plot(
                [bx_c - bx_hw, bx_c + bx_hw],
                [med, med],
                color="#FFFFFF" if use_violin_box else bx_col,
                linewidth=1.5 if use_violin_box else (1.35 if is_editorial else 1.7),
                zorder=7 if use_violin_box else 5,
            )

        # L3: Jittered individual points (solid wider dots behind dark boxplot in nature_violin_box)
        jit = deterministic_jitter([f"{g}:{k}:{v:.5g}" for k, v in enumerate(vals)], half_width=0.14 if use_violin_box else 0.065)
        if use_violin_box:
            pt_s = 3.6 if len(vals) > 100 else 7.5
            ax.scatter(
                i + jit,
                vals,
                s=pt_s,
                color="#000000",
                edgecolors="none",
                alpha=0.88 if len(vals) > 100 else 0.92,
                zorder=3,
            )
        else:
            ax.scatter(
                i - 0.25 + jit,
                vals,
                s=(8.5 if mode == "paper" else 22) if is_editorial else (12 if mode == "paper" else 24),
                color=stroke_col if is_editorial else col,
                edgecolors="#FFFFFF" if is_editorial else spec["ink"],
                linewidths=0.40 if is_editorial else 0.35,
                alpha=0.78 if is_editorial else 0.72,
                zorder=4,
            )

    # L4: Top pairwise Mann-Whitney U significance brackets (up to 3 key pairs)
    pairs: list[tuple[int, int]] = []
    if n_grp >= 2:
        for j in range(1, min(n_grp, 4)):
            pairs.append((0, j))
    bracket_top = kde_hi_bound
    step_h = y_span * 0.155
    for p_idx, (a, b) in enumerate(pairs):
        va, vb = group_arrays[a], group_arrays[b]
        if len(va) < 2 or len(vb) < 2:
            continue
        _, pval = stats.mannwhitneyu(va, vb, alternative="two-sided")
        by = kde_hi_bound + step_h * (p_idx + 0.52)
        h_tip = 0.0 if (not bool(cfg.get("bracket_ticks", not (use_violin_box and is_replicate)))) else (y_span * 0.022)
        if h_tip > 0.0:
            ax.plot([a, a, b, b], [by - h_tip, by, by, by - h_tip], color=spec["ink"], linewidth=0.50 if is_editorial else 0.65, zorder=5)
        else:
            ax.plot([a, b], [by, by], color=spec["ink"], linewidth=0.55, zorder=5)
        ax.text(
            0.5 * (a + b),
            by + y_span * 0.020,
            format_sci_pvalue(float(pval), use_mathtext=is_editorial),
            ha="center",
            va="bottom",
            fontsize=spec["annotation"],
            fontweight="normal",
            color=spec["ink"],
            zorder=6,
        )
        bracket_top = by + y_span * 0.16

    ax.set_xlim(-0.52, n_grp - 0.42)
    ax.set_ylim(kde_lo_bound - y_span * 0.06, bracket_top + y_span * 0.04)
    yt_step = float(cfg.get("ytick_step", 0.0))
    if yt_step > 0:
        lo_t = 0.0 if kde_lo_bound >= -1e-6 else np.floor(kde_lo_bound / yt_step) * yt_step
        hi_t = np.floor((bracket_top + y_span * 0.02) / yt_step) * yt_step
        ax.set_yticks(np.arange(lo_t, hi_t + 1e-9, yt_step))
    else:
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    # Cap displayed y-ticks strictly within bounded domain (brackets may sit above domain top)
    if eff_bounds is not None:
        b_lo, b_hi = eff_bounds
        raw_ticks = [float(t) for t in ax.get_yticks() if (b_lo - 1e-6) <= float(t) <= (b_hi + 1e-6)]
        if len(raw_ticks) >= 2:
            ax.set_yticks(raw_ticks)
    ax.set_xticks(range(n_grp))
    show_n = bool(cfg.get("show_group_n", not use_violin_box))
    x_labels = [
        f"{wrap_label(g, max_chars=15, max_lines=2)}\n(n = {len(group_arrays[i])})" if show_n else wrap_label(g, max_chars=16, max_lines=2)
        for i, g in enumerate(groups)
    ]
    ax.set_xticklabels(x_labels, fontsize=spec["tick"])
    ax.set_ylabel(
        ylabel_clean,
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
        labelpad=7,
    )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="raincloud_diff",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"group": c_grp, "value": c_val},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={
            "n_groups": n_grp,
            "profile": profile,
            "bounds_applied": list(eff_bounds) if eff_bounds is not None else None,
            "subtitle_suppressed_in_paper": subtitle_suppressed,
        },
    )


def main() -> int:
    parser = build_recipe_argparser(
        "raincloud_diff",
        "Raincloud comparison combining half-violin KDE, narrow capless boxplot, jittered points, and exact P brackets.",
    )
    parser.add_argument("--bounds", default=None, help="Optional finite support bounds 'lo,hi' for reflection KDE (e.g. '-1,1' or '0,100').")
    ns = parser.parse_args()
    render_raincloud_diff(
        ns.data,
        ns.out_prefix,
        config_path=ns.config,
        mode=ns.mode,
        profile=ns.profile,
        transparent=ns.transparent,
        title=ns.title,
        panel_tag=ns.panel_tag,
        subtitle=ns.subtitle,
        bounds=ns.bounds,
        dpi=ns.dpi,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
