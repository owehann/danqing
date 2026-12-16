#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: Paired Donor Slope + Delta Composite (`paired_donor_slope_trajectory`).

Left panel: paired Pre -> Post donor trajectories colored by shift direction + crisp median bridge.
Right panel: paired Delta (Post - Pre) OKLCH-wash half-violin + individual points + zero line + exact paired P.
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
    deterministic_jitter,
    editorial_fill_stroke,
    export_recipe_outputs,
    format_sci_pvalue,
    get_profile_palette,
    humanize_label,
    load_table_and_config,
    mm_to_in,
    parse_aspect,
    resolve_column,
    set_figure_titles,
)


def render_paired_donor_slope_trajectory(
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

    c_id = resolve_column(df, cfg, "donor_id", ["donor_id", "patient_id", "sample_id"])
    c_pre = resolve_column(df, cfg, "pre_value", ["pre_value", "baseline", "pre"])
    c_post = resolve_column(df, cfg, "post_value", ["post_value", "on_tx", "post"])

    work = df.dropna(subset=[c_id, c_pre, c_post]).copy()
    work[c_pre] = pd.to_numeric(work[c_pre], errors="coerce")
    work[c_post] = pd.to_numeric(work[c_post], errors="coerce")
    work = work.dropna(subset=[c_pre, c_post]).reset_index(drop=True)

    pre_v = work[c_pre].to_numpy(dtype=float)
    post_v = work[c_post].to_numpy(dtype=float)
    delta = post_v - pre_v
    n_pairs = len(work)

    if n_pairs >= 2 and np.any(delta != 0):
        _, p_paired = stats.wilcoxon(pre_v, post_v, zero_method="wilcox")
    else:
        p_paired = float("nan")

    default_size = mm_to_in(118.0, 62.0) if (mode == "paper" and is_editorial) else ((7.2, 4.4) if mode == "paper" else (10.0, 5.625))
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
        width_ratios=[1.45, 1.0],
        wspace=0.34,
        left=0.12,
        right=0.96,
        bottom=0.16 if mode == "paper" else 0.17,
        top=min(top_margin - 0.04, 0.88 if (is_editorial and not eff_title) else (0.85 if mode == "paper" else 0.78)),
    )

    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])

    # Left panel: paired Pre -> Post slope lines
    pt_s = (13 if mode == "paper" else 30) if is_editorial else (20 if mode == "paper" else 34)
    for i in range(n_pairs):
        col = pal["up_highlight"] if delta[i] >= 0 else pal["down_highlight"]
        ax_l.plot([0, 1], [pre_v[i], post_v[i]], color=col, linewidth=0.70 if is_editorial else 0.95, alpha=0.48, zorder=2)
        ax_l.scatter(
            [0, 1],
            [pre_v[i], post_v[i]],
            s=pt_s,
            color="#FFFFFF" if is_editorial else col,
            edgecolors=col if is_editorial else spec["ink"],
            linewidths=0.65 if is_editorial else 0.35,
            alpha=0.90,
            zorder=3,
        )

    med_pre, med_post = float(np.median(pre_v)), float(np.median(post_v))
    ax_l.plot([0, 1], [med_pre, med_post], color=spec["ink"], linewidth=1.6 if is_editorial else 2.2, zorder=5)
    ax_l.scatter([0, 1], [med_pre, med_post], s=pt_s * 1.4, color=spec["ink"], zorder=6)

    y_all = np.concatenate([pre_v, post_v])
    yspan = max(float(np.max(y_all) - np.min(y_all)), 1e-6)
    ax_l.set_xlim(-0.32, 1.32)
    ax_l.set_ylim(float(np.min(y_all)) - yspan * 0.12, float(np.max(y_all)) + yspan * 0.28)
    ax_l.yaxis.set_major_locator(plt.MaxNLocator(5))
    ax_l.set_xticks([0, 1])
    pre_lbl = humanize_label(cfg.get("pre_label", "Pre-Tx"), max_chars=18)
    post_lbl = humanize_label(cfg.get("post_label", "Post-Tx"), max_chars=18)
    ax_l.set_xticklabels([pre_lbl, post_lbl], fontsize=spec["tick"], fontweight="normal")
    if is_editorial:
        tks = ax_l.get_xticklabels()
        if len(tks) == 2:
            tks[0].set_color(pal["down_highlight"])
            tks[1].set_color(pal["up_highlight"])
    ax_l.set_ylabel(humanize_label(cfg.get("ylabel", "Paired score")), fontsize=spec["axis_title"], fontweight="normal" if mode == "paper" else "bold")
    ax_l.set_title(f"Paired samples (n = {n_pairs})", fontsize=spec["axis_title"], fontweight="normal" if is_editorial else "bold", pad=6)

    n_up = int(np.sum(delta >= 0))
    n_dn = int(np.sum(delta < 0))
    ax_l.text(
        0.52,
        0.97,
        f"Wilcoxon {format_sci_pvalue(float(p_paired), use_mathtext=is_editorial)}\n(up {n_up}, down {n_dn})",
        transform=ax_l.transAxes,
        ha="center",
        va="top",
        fontsize=spec["annotation"],
        fontweight="normal",
        color=spec["ink"],
    )

    # Right panel: Delta half-violin + individual jittered points
    ax_r.axhline(0.0, color=pal["secondary_axis"], linestyle=":", linewidth=0.7, zorder=1)
    if n_pairs >= 3 and np.std(delta) > 1e-9:
        kde = stats.gaussian_kde(delta)
        gy = np.linspace(float(np.min(delta)), float(np.max(delta)), 120)
        dens = kde(gy)
        dn = dens / max(float(np.max(dens)), 1e-9) * 0.34
        v_fill, v_edge = editorial_fill_stroke(pal["accent_1"], style="wash" if is_editorial else "solid")
        ax_r.fill_betweenx(
            gy,
            0.05,
            0.05 + dn,
            facecolor=v_fill if is_editorial else pal["accent_1"],
            edgecolor=v_edge,
            linewidth=0.65,
            alpha=0.88 if is_editorial else 0.45,
            zorder=2,
        )

    jit = deterministic_jitter([f"{did}:{d:.4g}" for did, d in zip(work[c_id], delta)], half_width=0.10)
    pt_cols = [pal["up_highlight"] if d >= 0 else pal["down_highlight"] for d in delta]
    ax_r.scatter(-0.15 + jit, delta, s=pt_s, c=pt_cols, edgecolors="#FFFFFF" if is_editorial else spec["ink"], linewidths=0.35, alpha=0.86, zorder=4)
    med_d = float(np.median(delta))
    ax_r.plot([-0.26, 0.24], [med_d, med_d], color=spec["ink"], linewidth=1.4 if is_editorial else 1.8, zorder=5)

    dspan = max(float(np.max(delta) - np.min(delta)), 1e-6)
    ax_r.set_xlim(-0.42, 0.48)
    ax_r.set_ylim(float(np.min(delta)) - dspan * 0.14, float(np.max(delta)) + dspan * 0.18)
    ax_r.yaxis.set_major_locator(plt.MaxNLocator(5))
    ax_r.set_xticks([0.0])
    ax_r.set_xticklabels([f"Median Δ = {med_d:+.2f}"], fontsize=spec["tick"], fontweight="normal")
    ax_r.set_ylabel("Paired shift (Post − Pre)", fontsize=spec["axis_title"], fontweight="normal")
    ax_r.set_title("Shift distribution", fontsize=spec["axis_title"], fontweight="normal" if is_editorial else "bold", pad=5)

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="paired_donor_slope_trajectory",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"donor_id": c_id, "pre_value": c_pre, "post_value": c_post},
        n_rows=n_pairs,
        semantic_colors_used=["up_highlight", "down_highlight", "neutral_bg", "accent_1"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"paired_wilcoxon_p": None if np.isnan(p_paired) else float(p_paired), "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "paired_donor_slope_trajectory",
        "Paired Pre -> Post donor slope plot fused with aligned Delta shift distribution.",
    )
    ns = parser.parse_args()
    render_paired_donor_slope_trajectory(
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
