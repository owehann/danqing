#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: Multivariate Clinical Forest & Confounder Ablation (`multivariate_forest_ablation`).

Lancet / Journal of Hepatology aligned clinical model table + log-scale paired forest plot:
Left panel displays Model, N, Events, Adjusted HR (95% CI), and exact P value;
Right panel overlays Unadjusted (square) vs SOC-Adjusted (diamond) estimates with 95% CI bars
and an explicit missing-SOC covariate disclosure banner whenever SOC adjustment is incomplete.
"""

from __future__ import annotations

import re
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
    export_recipe_outputs,
    format_pvalue,
    format_sci_pvalue,
    get_profile_palette,
    humanize_label,
    load_table_and_config,
    mm_to_in,
    parse_aspect,
    resolve_column,
    set_figure_titles,
    wrap_label,
)


def render_multivariate_forest_ablation(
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

    c_mod = resolve_column(df, cfg, "model", ["model", "covariate_set", "endpoint"])
    c_n = resolve_column(df, cfg, "n_patients", ["n_patients", "n"])
    c_ev = resolve_column(df, cfg, "events", ["events", "n_events"])
    c_hu = resolve_column(df, cfg, "hr_unadj", ["hr_unadj", "hr_crude"])
    c_lu = resolve_column(df, cfg, "ci_low_unadj", ["ci_low_unadj", "lower_unadj"])
    c_hiu = resolve_column(df, cfg, "ci_high_unadj", ["ci_high_unadj", "upper_unadj"])
    c_ha = resolve_column(df, cfg, "hr_adj", ["hr_adj", "hr_multivar"])
    c_la = resolve_column(df, cfg, "ci_low_adj", ["ci_low_adj", "lower_adj"])
    c_hia = resolve_column(df, cfg, "ci_high_adj", ["ci_high_adj", "upper_adj"])
    c_pa = resolve_column(df, cfg, "pval_adj", ["pval_adj", "p_adj", "pval"])
    c_soc = resolve_column(df, cfg, "soc_complete", ["soc_complete"], required=False)
    c_miss = resolve_column(df, cfg, "missing_covariates", ["missing_covariates"], required=False)

    work = df.dropna(subset=[c_mod, c_ha, c_la, c_hia]).copy()
    for col in (c_n, c_ev, c_hu, c_lu, c_hiu, c_ha, c_la, c_hia, c_pa):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=[c_ha, c_la, c_hia]).reset_index(drop=True)
    n_rows = len(work)

    soc_incomplete_note = ""
    if c_soc and (work[c_soc].astype(str).str.lower().isin({"false", "0", "no"})).any():
        miss_vals: list[str] = []
        if c_miss:
            for raw_v in work[c_miss].dropna().unique():
                for tok in re.split(r"[;,]+", str(raw_v)):
                    tok_s = tok.strip()
                    if tok_s and tok_s.lower() != "none" and tok_s not in miss_vals:
                        miss_vals.append(tok_s)
        soc_incomplete_note = (
            f"Note: incomplete clinical covariates ({', '.join(miss_vals)})"
            if miss_vals
            else "Note: clinical SOC covariates incomplete"
        )

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(166.0, max(62.0, 9.2 * n_rows + 24.0))
    else:
        default_size = (8.8, max(4.5, 0.55 * n_rows + 1.8)) if mode == "paper" else (10.0, 5.625)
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
        2,
        figure=fig,
        width_ratios=[1.88, 0.78],
        wspace=0.05,
        left=0.02 if is_editorial else 0.02,
        right=0.97,
        bottom=0.18 if mode == "paper" else 0.19,
        top=min(top_margin - 0.08, 0.85 if (is_editorial and not eff_title) else (0.82 if mode == "paper" else 0.76)),
    )

    ax_tbl = fig.add_subplot(gs[0, 0])
    ax_for = fig.add_subplot(gs[0, 1], sharey=ax_tbl)

    # Zebra row shading across both table and forest tracks
    for idx in range(n_rows):
        if idx % 2 == 1:
            ax_tbl.axhspan(idx - 0.48, idx + 0.48, color=pal["zebra_band"], zorder=0)
            ax_for.axhspan(idx - 0.48, idx + 0.48, color=pal["zebra_band"], zorder=0)

    # Left tabular column headers & entries
    ax_tbl.set_xlim(0.0, 1.18)
    ax_tbl.set_ylim(n_rows - 0.4, -1.05)
    ax_tbl.axis("off")
    col_x = {"model": 0.005, "ne": 0.41, "hr": 0.55, "p": 0.90}
    header_y = -0.78
    hdr_wt = "bold" if not is_editorial else "normal"
    ax_tbl.text(col_x["model"], header_y, str(cfg.get("model_col_header", "Model")), ha="left", va="center", fontsize=spec["annotation"], fontweight=hdr_wt, color=spec["ink"])
    ax_tbl.text(col_x["ne"], header_y, "N (Ev.)", ha="center", va="center", fontsize=spec["annotation"], fontweight=hdr_wt, color=spec["ink"])
    ax_tbl.text(col_x["hr"], header_y, str(cfg.get("hr_col_header", "Adj. HR (95% CI)")), ha="left", va="center", fontsize=spec["annotation"], fontweight=hdr_wt, color=spec["ink"])
    ax_tbl.text(col_x["p"], header_y, str(cfg.get("p_col_header", "Adj. P")), ha="left", va="center", fontsize=spec["annotation"], fontweight=hdr_wt, color=spec["ink"])
    ax_tbl.axhline(-0.46, color=spec["ink"], linewidth=0.60 if is_editorial else 0.85)

    for idx, row in work.iterrows():
        n_str = f"{int(row[c_n])} ({int(row[c_ev])})" if np.isfinite(row[c_n]) and np.isfinite(row[c_ev]) else "NA"
        hr_str = f"{row[c_ha]:.2f} ({row[c_la]:.2f}–{row[c_hia]:.2f})"
        pv_num = float(row[c_pa])
        if is_editorial:
            if not np.isfinite(pv_num):
                p_str = "NA"
            elif pv_num < 0.001:
                m_s, e_s = f"{pv_num:.1e}".split("e")
                p_str = f"{m_s}×10$^{{{int(e_s)}}}$"
            else:
                p_str = f"{pv_num:.3f}" if pv_num < 0.01 else f"{pv_num:.2f}"
        else:
            p_str = re.sub(r"^\s*P?\s*=\s*", "", format_pvalue(row[c_pa], prefix="")).strip()
        ax_tbl.text(col_x["model"], idx, wrap_label(row[c_mod], max_chars=21, max_lines=2), ha="left", va="center", fontsize=spec["annotation"], fontweight="normal", color=spec["ink"])
        ax_tbl.text(col_x["ne"], idx, n_str, ha="center", va="center", fontsize=spec["annotation"], fontweight="normal", color=spec["ink"])
        ax_tbl.text(col_x["hr"], idx, hr_str, ha="left", va="center", fontsize=spec["annotation"], fontweight="normal", color=spec["ink"])
        ax_tbl.text(col_x["p"], idx, p_str, ha="left", va="center", fontsize=spec["annotation"], fontweight="normal", color=spec["ink"])

    # Right log-scale forest plot (Unadjusted square vs SOC-Adjusted diamond)
    ax_for.axvline(1.0, color=pal["secondary_axis"], linestyle="--", linewidth=0.55 if is_editorial else 0.85, zorder=1)
    ax_for.axhline(-0.46, color=spec["ink"], linewidth=0.60 if is_editorial else 0.85)

    all_lo = np.concatenate([work[c_lu].dropna().to_numpy(dtype=float), work[c_la].dropna().to_numpy(dtype=float)])
    all_hi = np.concatenate([work[c_hiu].dropna().to_numpy(dtype=float), work[c_hia].dropna().to_numpy(dtype=float)])
    xmin = max(0.05, float(np.nanmin(all_lo)) * 0.72)
    xmax = float(np.nanmax(all_hi)) * 1.32

    dy = 0.16
    ms = (22 if is_editorial else 36) if mode == "paper" else 52
    for idx, row in work.iterrows():
        if np.isfinite(row[c_hu]) and np.isfinite(row[c_lu]) and np.isfinite(row[c_hiu]):
            ax_for.plot([row[c_lu], row[c_hiu]], [idx - dy, idx - dy], color=pal["down_highlight"], linewidth=0.80 if is_editorial else 1.1, zorder=2)
            ax_for.scatter(
                [row[c_hu]],
                [idx - dy],
                s=ms * 0.85,
                marker="s",
                color=pal["down_highlight"],
                edgecolors=spec["ink"],
                linewidths=0.40,
                zorder=4,
                label=str(cfg.get("unadj_label", "Unadjusted")) if idx == 0 else None,
            )
        ax_for.plot([row[c_la], row[c_hia]], [idx + dy, idx + dy], color=pal["up_highlight"], linewidth=0.95 if is_editorial else 1.3, zorder=3)
        ax_for.scatter(
            [row[c_ha]],
            [idx + dy],
            s=ms,
            marker="D",
            color=pal["up_highlight"],
            edgecolors=spec["ink"],
            linewidths=0.40,
            zorder=5,
            label=str(cfg.get("adj_label", "SOC-Adjusted")) if idx == 0 else None,
        )

    ax_for.set_xscale("log")
    ax_for.set_xlim(xmin, xmax)
    cand_x = [t for t in [0.1, 0.25, 0.5, 1.0, 2.0, 4.0] if xmin * 1.05 <= t <= xmax * 0.95]
    if cand_x:
        ax_for.set_xticks(cand_x)
        ax_for.set_xticklabels([f"{t:g}" for t in cand_x], fontsize=spec["tick"], fontweight="normal")
        ax_for.xaxis.set_minor_locator(plt.NullLocator())
    ax_for.spines["left"].set_visible(False)
    ax_for.yaxis.set_visible(False)
    ax_for.set_xlabel(
        humanize_label(cfg.get("xlabel", "Hazard ratio (95% CI, log scale)")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )
    ax_for.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, fontsize=spec["legend"], frameon=False, handletextpad=0.3, columnspacing=0.8)

    if soc_incomplete_note:
        fig.text(
            0.03,
            0.025,
            soc_incomplete_note,
            ha="left",
            va="bottom",
            fontsize=spec["annotation"],
            color=pal["secondary_axis"],
        )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="multivariate_forest_ablation",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={
            "model": c_mod,
            "n_patients": c_n,
            "events": c_ev,
            "hr_unadj": c_hu,
            "hr_adj": c_ha,
            "pval_adj": c_pa,
        },
        n_rows=n_rows,
        semantic_colors_used=["up_highlight", "down_highlight", "neutral_bg", "accent_2"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={
            "soc_incomplete_disclosed": bool(soc_incomplete_note),
            "profile": profile,
            "subtitle_suppressed_in_paper": subtitle_suppressed,
        },
    )


def main() -> int:
    parser = build_recipe_argparser(
        "multivariate_forest_ablation",
        "Aligned clinical multivariable regression table + log-scale unadjusted vs SOC-adjusted forest plot.",
    )
    ns = parser.parse_args()
    render_multivariate_forest_ablation(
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
