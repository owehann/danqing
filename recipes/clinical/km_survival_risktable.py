#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: Kaplan-Meier Survival + Numbers-at-Risk Table (`km_survival_risktable`).

Nature Medicine / NEJM survival plate with exact step Kaplan-Meier estimator, Greenwood 95% CI
ribbons, vertical censoring ticks, exact multi-group Mantel-Haenszel log-rank P (`P = a x 10^-n`),
median survival drop-lines, and a pixel-aligned bottom Numbers-at-Risk table (`sharex=True`).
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
from scipy import stats

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
    editorial_fill_stroke,
    export_recipe_outputs,
    format_pvalue,
    format_sci_pvalue,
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


def _kaplan_meier(times: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Kaplan-Meier curve with Greenwood 95% CI and censoring coordinates."""
    order = np.argsort(times)
    t_s = times[order]
    e_s = events[order]
    uniq_t = np.unique(t_s[e_s > 0])

    x_out = [0.0]
    s_out = [1.0]
    lo_out = [1.0]
    hi_out = [1.0]

    surv = 1.0
    var_sum = 0.0
    for ut in uniq_t:
        at_risk = float(np.sum(t_s >= ut))
        d_i = float(np.sum((t_s == ut) & (e_s > 0)))
        if at_risk <= 0:
            continue
        surv *= (1.0 - d_i / at_risk)
        if at_risk > d_i:
            var_sum += d_i / (at_risk * (at_risk - d_i))
        se = surv * np.sqrt(max(var_sum, 0.0))
        x_out.append(float(ut))
        s_out.append(float(np.clip(surv, 0.0, 1.0)))
        lo_out.append(float(np.clip(surv - 1.96 * se, 0.0, 1.0)))
        hi_out.append(float(np.clip(surv + 1.96 * se, 0.0, 1.0)))

    max_t = float(np.max(t_s)) if len(t_s) else 1.0
    if x_out[-1] < max_t:
        x_out.append(max_t)
        s_out.append(s_out[-1])
        lo_out.append(lo_out[-1])
        hi_out.append(hi_out[-1])

    # Censoring coordinates
    cens_t = t_s[e_s == 0]
    x_arr = np.asarray(x_out, dtype=float)
    s_arr = np.asarray(s_out, dtype=float)
    cens_s = np.array([s_arr[max(0, int(np.searchsorted(x_arr, ct, side="right")) - 1)] for ct in cens_t], dtype=float)
    return x_arr, s_arr, np.asarray(lo_out, dtype=float), np.asarray(hi_out, dtype=float), np.column_stack([cens_t, cens_s]) if len(cens_t) else np.empty((0, 2))


def _mantel_haenszel_logrank(times: np.ndarray, events: np.ndarray, groups: np.ndarray, uniq_groups: list[str]) -> float:
    """Exact K-group Mantel-Haenszel log-rank test p-value via chi-square distribution."""
    k = len(uniq_groups)
    if k < 2:
        return 1.0
    ev_times = np.unique(times[events > 0])
    if len(ev_times) == 0:
        return 1.0
    O_minus_E = np.zeros(k, dtype=float)
    V = np.zeros((k, k), dtype=float)
    for ut in ev_times:
        at_risk_mask = times >= ut
        n_tot = float(np.sum(at_risk_mask))
        d_tot = float(np.sum((times == ut) & (events > 0)))
        if n_tot <= 1.0 or d_tot <= 0.0:
            continue
        n_g = np.array([float(np.sum(at_risk_mask & (groups == g))) for g in uniq_groups], dtype=float)
        d_g = np.array([float(np.sum((times == ut) & (events > 0) & (groups == g))) for g in uniq_groups], dtype=float)
        e_g = n_g * (d_tot / n_tot)
        O_minus_E += (d_g - e_g)
        factor = d_tot * (n_tot - d_tot) / (n_tot * n_tot * (n_tot - 1.0))
        for a in range(k):
            for b in range(k):
                if a == b:
                    V[a, b] += factor * n_g[a] * (n_tot - n_g[a])
                else:
                    V[a, b] -= factor * n_g[a] * n_g[b]
    # Reduce to k-1 independent dimensions
    u = O_minus_E[:-1]
    cov = V[:-1, :-1]
    try:
        stat = float(u.T @ np.linalg.pinv(cov) @ u)
        return float(np.clip(stats.chi2.sf(max(stat, 0.0), df=k - 1), 1e-300, 1.0))
    except Exception:
        return 1.0


def render_km_survival_risktable(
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
    show_risk_table = bool(cfg.get("show_risk_table", True))
    show_median_lines = bool(cfg.get("show_median_lines", show_risk_table))
    p_in_legend = bool(cfg.get("p_in_legend", False))
    raw_cc = cfg.get("curve_colors")
    curve_color_map: dict[str, str] = {}
    if isinstance(raw_cc, dict):
        curve_color_map = {str(k): str(v) for k, v in raw_cc.items()}
    elif isinstance(raw_cc, (list, tuple)):
        curve_color_map = {str(groups[i]): str(raw_cc[i % len(raw_cc)]) for i in range(len(groups))} if "groups" in locals() else {}

    c_time = resolve_column(df, cfg, "time", ["time", "os_months", "pfs_months", "duration", "followup"])
    c_ev = resolve_column(df, cfg, "event", ["event", "status", "os_event", "death"])
    c_grp = resolve_column(df, cfg, "group", ["group", "arm", "stratum", "risk_group"])

    work = df.dropna(subset=[c_time, c_ev, c_grp]).copy()
    work[c_time] = pd.to_numeric(work[c_time], errors="coerce")
    work[c_ev] = pd.to_numeric(work[c_ev], errors="coerce")
    work = work.dropna(subset=[c_time, c_ev]).copy()
    work = work[work[c_time] >= 0.0].reset_index(drop=True)

    groups = list(dict.fromkeys(work[c_grp].astype(str).tolist()))
    n_grp = len(groups)
    if isinstance(raw_cc, (list, tuple)) and len(raw_cc) > 0:
        curve_color_map = {str(g): str(raw_cc[i % len(raw_cc)]) for i, g in enumerate(groups)}
    t_all = work[c_time].to_numpy(dtype=float)
    e_all = (work[c_ev].to_numpy(dtype=float) > 0).astype(int)
    g_all = work[c_grp].astype(str).to_numpy()
    t_max = float(cfg.get("xlim_max", 0.0)) or max(float(np.nanmax(t_all)) if len(t_all) else 12.0, 1.0)

    logrank_p = _mantel_haenszel_logrank(t_all, e_all, g_all, groups)

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(72.0, 56.0) if not show_risk_table else mm_to_in(108.0, 82.0 + max(0, n_grp - 2) * 5.0)
    else:
        default_size = (7.4, 5.4) if mode == "paper" else (10.0, 5.625)
    figsize = parse_aspect(cfg.get("aspect", {}).get(mode, ""), default_size)
    fig = plt.figure(figsize=figsize, dpi=dpi)

    eff_title = title or cfg.get("title") if (is_replicate or not (is_editorial and mode == "paper")) else (title if title else None)
    use_ax_title = bool(cfg.get("title_in_axes", is_replicate and not show_risk_table))
    top_margin, subtitle_suppressed = set_figure_titles(
        fig,
        mode,
        title=None if use_ax_title else eff_title,
        subtitle=subtitle or cfg.get("subtitle"),
        spec=spec,
        panel_tag=panel_tag or cfg.get("panel_tag"),
    )

    if show_risk_table:
        risk_h = max(0.28 if mode == "paper" else 0.42, (0.095 if mode == "paper" else 0.13) * n_grp + 0.08)
        gs = gridspec.GridSpec(
            2,
            1,
            figure=fig,
            height_ratios=[1.0, risk_h],
            hspace=0.46 if mode == "paper" else 0.56,
            left=0.20 if is_editorial else (0.19 if mode == "paper" else 0.24),
            right=0.96,
            bottom=0.06,
            top=min(top_margin - 0.04, 0.91 if (is_editorial and not eff_title) else (0.88 if mode == "paper" else 0.78)),
        )
        ax = fig.add_subplot(gs[0, 0])
        ax_rt = fig.add_subplot(gs[1, 0], sharex=ax)
    else:
        gs = gridspec.GridSpec(
            1,
            1,
            figure=fig,
            left=0.22 if mode == "paper" else 0.18,
            right=0.96,
            bottom=0.18 if mode == "paper" else 0.16,
            top=min(top_margin - (0.12 if use_ax_title else 0.04), 0.78 if use_ax_title else (0.84 if eff_title else 0.92)),
        )
        ax = fig.add_subplot(gs[0, 0])
        ax_rt = None
        if use_ax_title and eff_title:
            ax.set_title(
                str(eff_title),
                loc=str(cfg.get("title_align", "left")),
                fontsize=spec["axis_title"],
                fontweight=str(cfg.get("title_weight", "normal")),
                color=spec["ink"],
                pad=6,
            )

    # Reference median line (optional; omitted in compact Nature KM mode)
    if show_median_lines:
        ax.axhline(0.5, color=pal["neutral_bg"], linestyle=":", linewidth=0.65, zorder=1)

    group_medians: dict[str, float | None] = {}
    for i, g in enumerate(groups):
        mask = g_all == g
        tg = t_all[mask]
        eg = e_all[mask]
        col = curve_color_map.get(g, cycle[i % len(cycle)])
        use_exact = is_replicate or (g in curve_color_map)
        fill_col, stroke_col = (col, col) if use_exact else editorial_fill_stroke(col, style="wash" if is_editorial else "solid")
        xk, sk, lok, hik, cens = _kaplan_meier(tg, eg)

        ax.fill_between(
            xk,
            lok,
            hik,
            step="post",
            color=fill_col if is_editorial else col,
            alpha=0.28 if use_exact else (0.35 if is_editorial else 0.16),
            edgecolor="none",
            zorder=2,
        )
        med_t = None
        below = np.where(sk <= 0.5)[0]
        if len(below) > 0:
            med_t = float(xk[below[0]])
            if show_median_lines:
                ax.plot([med_t, med_t], [0.0, 0.5], color=stroke_col, linestyle="--", linewidth=0.45, alpha=0.55, zorder=2)
        group_medians[g] = med_t

        lbl = f"{wrap_label(g, max_chars=26, max_lines=2)} (n = {int(mask.sum())})" if is_replicate else f"{wrap_label(g, max_chars=26, max_lines=2)} (n={int(mask.sum())})"
        ax.step(
            xk,
            sk,
            where="post",
            color=stroke_col if is_editorial else col,
            linewidth=1.35 if is_editorial else 1.8,
            label=lbl,
            zorder=4,
        )
        if len(cens) > 0:
            ax.scatter(
                cens[:, 0],
                cens[:, 1],
                marker="|",
                s=18 if mode == "paper" else 32,
                color=stroke_col if is_editorial else col,
                linewidths=0.75 if is_editorial else 1.0,
                zorder=5,
            )

    # Strictly bounded [0, 1] survival probability axis (never negative!)
    ax.set_xlim(0.0, t_max * 1.04)
    ax.set_ylim(0.0, 1.04)
    yt_step = float(cfg.get("ytick_step", 0.25))
    if abs(yt_step - 0.5) < 1e-6:
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_yticklabels(["0.0", "0.5", "1.0"], fontsize=spec["tick"])
    else:
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"], fontsize=spec["tick"])
    ax.set_ylabel(
        humanize_label(cfg.get("ylabel", "Survival probability")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )
    ax.set_xlabel(
        humanize_label(cfg.get("xlabel", "Time (months)")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
        labelpad=2.5,
    )

    p_fmt = str(cfg.get("p_format", "sci")).lower()
    if p_fmt == "decimal" and logrank_p is not None and 1e-5 <= float(logrank_p) < 0.01:
        p_str = f"$\\mathit{{P}}$ = {float(logrank_p):.5f}".rstrip("0") if is_editorial else f"P = {float(logrank_p):.5f}".rstrip("0")
    else:
        p_str = format_sci_pvalue(logrank_p, use_mathtext=is_editorial) if is_editorial else format_pvalue(logrank_p)
    leg_title = cfg.get("legend_title")
    if is_replicate:
        from matplotlib.lines import Line2D
        leg_handles = [
            Line2D(
                [0], [0],
                color=curve_color_map.get(g, cycle[i % len(cycle)]),
                linewidth=1.35,
                marker="+",
                markersize=5.5,
                markeredgewidth=0.9,
                label=f"{wrap_label(g, max_chars=26, max_lines=2)} (n = {int((g_all == g).sum())})",
            )
            for i, g in enumerate(groups)
        ]
        leg = ax.legend(
            handles=leg_handles,
            loc="upper right",
            title=str(leg_title) if leg_title else None,
            fontsize=spec["legend"],
            title_fontsize=spec["legend"],
            frameon=False,
            handlelength=1.2,
        )
    else:
        leg = ax.legend(
            loc="upper right",
            title=str(leg_title) if leg_title else None,
            fontsize=spec["legend"],
            title_fontsize=spec["legend"],
            frameon=False,
            handlelength=1.2,
        )
    if leg_title and leg.get_title() is not None:
        leg._legend_box.align = "left"
    fig.canvas.draw()
    leg_bb = leg.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
    p_prefix = "" if p_in_legend else "Log-rank "
    if leg_bb.y0 >= 0.28:
        p_x = max(leg_bb.x0 + 0.01, 0.52) if p_in_legend else 0.97
        p_y = leg_bb.y0 - 0.035
        p_ha, p_va = ("left" if p_in_legend else "right"), "top"
    else:
        p_x, p_y, p_ha, p_va = 0.03, 0.06, "left", "bottom"
    ax.text(
        p_x,
        p_y,
        f"{p_prefix}{p_str}",
        transform=ax.transAxes,
        ha=p_ha,
        va=p_va,
        fontsize=spec["annotation"],
        fontweight="normal",
        color=spec["ink"],
        bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.82},
        zorder=7,
    )

    # Pixel-aligned Numbers-at-Risk table on identical major x ticks (when show_risk_table=True)
    xt_step = float(cfg.get("xtick_step", 0.0))
    if xt_step > 0:
        xticks = list(np.arange(0.0, t_max + 1e-6, xt_step))
        ax.set_xticks(xticks)
        if abs(xt_step - round(xt_step)) < 1e-6:
            ax.set_xticklabels([f"{int(round(t))}" for t in xticks], fontsize=spec["tick"])
    else:
        ax.xaxis.set_major_locator(plt.MaxNLocator(5, min_n_ticks=4))
        fig.canvas.draw()
        xticks = [float(t) for t in ax.get_xticks() if 0.0 <= float(t) <= t_max * 1.02]
        if len(xticks) < 2:
            xticks = list(np.linspace(0.0, t_max, 5))
        ax.set_xticks(xticks)

    if ax_rt is not None:
        ax_rt.set_ylim(n_grp - 0.45, -0.75)
        ax_rt.set_yticks(range(n_grp))
        ax_rt.set_yticklabels([wrap_label(g, max_chars=22 if mode == "paper" else 18, max_lines=1) for g in groups], fontsize=spec["annotation"])
        ax_rt.tick_params(axis="y", length=0, pad=14 if mode == "ppt" else 8)
        ax_rt.tick_params(axis="x", bottom=False, labelbottom=False)
        for sp in ax_rt.spines.values():
            sp.set_visible(False)
        ax_rt.text(
            0.0,
            1.03,
            "Number at risk",
            transform=ax_rt.transAxes,
            ha="left",
            va="bottom",
            fontsize=spec["annotation"],
            fontweight="normal" if is_editorial else "bold",
            color=spec["ink"],
        )
        for gi, g in enumerate(groups):
            tg = t_all[g_all == g]
            col = curve_color_map.get(g, cycle[gi % len(cycle)])
            _, stroke_col = editorial_fill_stroke(col, style="wash" if is_editorial else "solid")
            for x_i, xt in enumerate(xticks):
                n_at_risk = int(np.sum(tg >= xt - 1e-9))
                ax_rt.text(
                    xt,
                    gi,
                    str(n_at_risk),
                    ha="left" if x_i == 0 else "center",
                    va="center",
                    fontsize=spec["annotation"],
                    color=stroke_col if is_editorial else spec["ink"],
                )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="km_survival_risktable",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"time": c_time, "event": c_ev, "group": c_grp},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={
            "n_groups": n_grp,
            "logrank_p": logrank_p,
            "group_medians": group_medians,
            "profile": profile,
            "subtitle_suppressed_in_paper": subtitle_suppressed,
        },
    )


def main() -> int:
    parser = build_recipe_argparser(
        "km_survival_risktable",
        "Kaplan-Meier survival curve with Greenwood 95% CI, log-rank P, and aligned Numbers-at-Risk table.",
    )
    ns = parser.parse_args()
    render_km_survival_risktable(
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
