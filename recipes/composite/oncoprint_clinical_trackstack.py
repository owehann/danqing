#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: OncoPrint Clinical TrackStack (`oncoprint_clinical_trackstack`).

Ding Lab CPTAC / HTAN multi-omic cohort layout with pixel-locked column alignment:
Top clinical annotation tracks (Response, Stage, Arm) -> Central sample-by-feature
heatmap matrix -> Right feature prevalence/effect bar -> Bottom continuous signature bar.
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


def render_oncoprint_clinical_trackstack(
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

    c_samp = resolve_column(df, cfg, "sample_id", ["sample_id", "patient_id", "donor_id"])
    c_feat = resolve_column(df, cfg, "feature", ["feature", "gene", "pathway"])
    c_val = resolve_column(df, cfg, "value", ["value", "zscore", "score"])
    c_resp = resolve_column(df, cfg, "response", ["response", "outcome"], required=False)
    c_stage = resolve_column(df, cfg, "stage", ["stage", "albi_grade", "bclc"], required=False)
    c_arm = resolve_column(df, cfg, "arm", ["arm", "treatment"], required=False)
    c_bot = resolve_column(df, cfg, "score_bottom", ["score_bottom", "coupling_score", "tmb"], required=False)

    work = df.dropna(subset=[c_samp, c_feat, c_val]).copy()
    work[c_val] = pd.to_numeric(work[c_val], errors="coerce")

    piv = work.pivot_table(index=c_feat, columns=c_samp, values=c_val, aggfunc="mean")
    # Order samples by bottom continuous score if available, else column mean
    sample_meta = work.groupby(c_samp, as_index=True).first()
    if c_bot and c_bot in sample_meta.columns:
        s_score = pd.to_numeric(sample_meta[c_bot], errors="coerce").reindex(piv.columns).fillna(0.0)
    else:
        s_score = piv.mean(axis=0).fillna(0.0)
    samples = s_score.sort_values(ascending=False).index.astype(str).tolist()
    piv = piv.reindex(columns=samples)

    # Order features by mean absolute activation
    features = piv.abs().mean(axis=1).sort_values(ascending=False).index.astype(str).tolist()
    piv = piv.reindex(index=features)
    n_f, n_s = piv.shape

    ann_cols = [c for c in (c_resp, c_stage, c_arm) if c and c in sample_meta.columns]
    n_ann = len(ann_cols)

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(152.0, 90.0)
    else:
        default_size = (8.8, 5.8) if mode == "paper" else (10.0, 5.625)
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
    height_ratios = [0.16 * max(n_ann, 1), 1.0, 0.28] if n_ann > 0 else [0.05, 1.0, 0.28]
    gs = gridspec.GridSpec(
        3,
        3,
        figure=fig,
        width_ratios=[1.0, 0.22, 0.04],
        height_ratios=height_ratios,
        wspace=0.06,
        hspace=0.16,
        left=0.27 if is_editorial else (0.25 if mode == "paper" else 0.28),
        right=0.90 if is_editorial else 0.91,
        bottom=0.12 if is_editorial else 0.11,
        top=min(top_margin - (0.14 if n_ann >= 2 else (0.09 if n_ann == 1 else 0.04)), (0.76 if n_ann >= 2 else (0.82 if n_ann == 1 else 0.91)) if (is_editorial and not eff_title) else (0.75 if mode == "paper" else 0.72)),
    )

    ax_top = fig.add_subplot(gs[0, 0])
    ax_mat = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_bot = fig.add_subplot(gs[2, 0], sharex=ax_top)
    ax_rt = fig.add_subplot(gs[1, 1], sharey=ax_mat)
    cax = fig.add_subplot(gs[1, 2])

    # Top clinical annotation tracks (high-contrast restrained editorial qualitative palette + explicit legends)
    if n_ann > 0:
        track_lbl_map = cfg.get("track_labels") if isinstance(cfg.get("track_labels"), dict) else {}
        qual_editorial = [
            "#3B719F", "#C83E37", "#2E8B7A", "#D48A2C", "#7A5699", "#C26685",
            "#5E8C4A", "#4A7B9D", "#A86442", "#64748B", "#B5535B", "#3E8E9E",
        ]
        ext_cycle = qual_editorial if is_editorial else list(cycle) + qual_editorial
        track_legends: list[tuple[str, list[tuple[str, str]]]] = []
        for row_i, col_name in enumerate(ann_cols):
            vals = sample_meta.reindex(samples)[col_name].fillna("NA").astype(str).tolist()
            uniq = list(dict.fromkeys(vals))
            col_map = {}
            for ui, u in enumerate(uniq):
                if u == "NA":
                    col_map[u] = pal["neutral_bg"]
                else:
                    col_map[u] = ext_cycle[(row_i * 2 + ui) % len(ext_cycle)]
            for s_i, v in enumerate(vals):
                ax_top.add_patch(
                    mpatches.Rectangle(
                        (s_i - 0.48, row_i - 0.44),
                        0.96,
                        0.88,
                        facecolor=col_map[v],
                        edgecolor="#FFFFFF",
                        linewidth=0.5,
                    )
                )
            nice_name = str(track_lbl_map.get(col_name, humanize_label(col_name)))
            track_legends.append((nice_name, [(u, col_map[u]) for u in uniq[:8]]))
        ax_top.set_ylim(n_ann - 0.5, -0.5)
        ax_top.set_yticks(range(n_ann))
        ax_top.set_yticklabels(
            [wrap_label(str(track_lbl_map.get(c, humanize_label(c))), max_chars=16, max_lines=1) for c in ann_cols],
            fontsize=spec["annotation"],
        )
        ax_top.tick_params(axis="x", bottom=False, labelbottom=False)
        ax_top.tick_params(axis="y", length=0, pad=4)
        for sp in ax_top.spines.values():
            sp.set_visible(False)
        # Render explicit horizontal swatch legend rows neatly above ax_top (zero overlap with panel tag or each other)
        leg_y_start = 0.985 if (is_editorial and not eff_title) else (top_margin - 0.01)
        leg_step = 0.095 if mode == "paper" else 0.085
        for t_idx, (t_name, items) in enumerate(track_legends[:2]):
            handles = [
                mpatches.Patch(facecolor=c_hex, edgecolor="#94A3B8", linewidth=0.35, label=wrap_label(lbl, max_chars=12, max_lines=1))
                for lbl, c_hex in items
            ]
            fig.legend(
                handles=handles,
                title=f"{t_name}:",
                loc="upper left",
                bbox_to_anchor=(0.14, leg_y_start - t_idx * leg_step),
                ncol=min(len(handles), 8),
                fontsize=max(7.0, spec["annotation"] - 0.2),
                title_fontsize=max(7.0, spec["annotation"] - 0.2),
                frameon=False,
                handlelength=0.85,
                handletextpad=0.3,
                columnspacing=0.65,
                borderaxespad=0.0,
                alignment="left",
            )
    else:
        ax_top.axis("off")

    # Central feature-by-sample matrix (discrete categorical hues when value_labels provided, else continuous vector)
    arr = piv.to_numpy(dtype=float)
    finite_arr = arr[np.isfinite(arr)]
    val_lbls = cfg.get("value_labels")
    is_categorical_mode = isinstance(val_lbls, dict) and len(val_lbls) > 0
    is_nonneg = bool(len(finite_arr) > 0 and float(np.nanmin(finite_arr)) >= 0.0)

    cat_color_map: dict[float, str] = {}
    if is_categorical_mode:
        default_cat_hues = ["#F1F5F9", "#3B719F", "#D98A32", "#C83E37", "#7B4B94", "#2E8B7A", "#C26685"]
        custom_vc = cfg.get("value_colors") if isinstance(cfg.get("value_colors"), dict) else {}
        sorted_codes = sorted(float(k) for k in val_lbls.keys())
        for ci, code in enumerate(sorted_codes):
            k_str = str(code) if str(code) in custom_vc else str(int(code)) if float(int(code)) == code and str(int(code)) in custom_vc else ""
            cat_color_map[code] = str(custom_vc[k_str]) if k_str else default_cat_hues[ci % len(default_cat_hues)]
        cmap = None
        norm = None
        v_lim = max(sorted_codes) if sorted_codes else 1.0
    elif is_nonneg:
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "danqing_onco_seq",
            ["#F8FAFC", "#F1C4BC", pal["up_highlight"]],
        )
        v_lim = max(float(np.nanpercentile(finite_arr, 99)), 0.5)
        norm = mcolors.Normalize(vmin=0.0, vmax=v_lim)
    else:
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "danqing_onco_div",
            [pal["down_highlight"], "#FFFFFF", pal["up_highlight"]],
        )
        v_lim = max(float(np.nanpercentile(np.abs(finite_arr), 98)) if len(finite_arr) else 2.0, 0.5)
        norm = mcolors.TwoSlopeNorm(vmin=-v_lim, vcenter=0.0, vmax=v_lim)

    for fi in range(n_f):
        for si in range(n_s):
            val = arr[fi, si]
            if not np.isfinite(val):
                col = pal["neutral_bg"]
            elif is_categorical_mode:
                nearest = min(cat_color_map.keys(), key=lambda c: abs(c - val))
                col = cat_color_map[nearest]
            else:
                v_clip = np.clip(val, 0.0, v_lim) if is_nonneg else np.clip(val, -v_lim, v_lim)
                col = cmap(norm(v_clip))
            ax_mat.add_patch(
                mpatches.Rectangle(
                    (si - 0.48, fi - 0.45),
                    0.96,
                    0.90,
                    facecolor=col,
                    edgecolor="#FFFFFF",
                    linewidth=0.35 if is_editorial else 0.45,
                )
            )
    ax_mat.set_xlim(-0.5, n_s - 0.5)
    ax_mat.set_ylim(n_f - 0.5, -0.5)
    ax_mat.set_yticks(range(n_f))
    ax_mat.set_yticklabels([wrap_label(f, max_chars=24, max_lines=1) for f in features], fontsize=spec["tick"], fontweight="normal")
    ax_mat.tick_params(axis="x", bottom=False, labelbottom=False)
    for sp in ax_mat.spines.values():
        sp.set_visible(False)

    # Right prevalence / high-activation percentage bar track
    prev = np.nanmean(arr > 0.5, axis=1) * 100.0
    p_fill, p_stroke = editorial_fill_stroke(pal["accent_1"], style="wash" if is_editorial else "solid")
    ax_rt.barh(
        np.arange(n_f),
        prev,
        height=0.62,
        color=p_fill if is_editorial else pal["accent_1"],
        edgecolor=p_stroke if is_editorial else "none",
        linewidth=0.45 if is_editorial else 0.0,
    )
    for fi, pv in enumerate(prev):
        ax_rt.text(pv + 3.0, fi, f"{pv:.0f}%", ha="left", va="center", fontsize=spec["annotation"], color=spec["ink"])
    ax_rt.set_xlim(0.0, 132.0)
    ax_rt.set_xticks([0, 50, 100])
    ax_rt.set_xlabel(humanize_label(cfg.get("right_xlabel", "High (%)")), fontsize=spec["axis_title"], fontweight="normal" if mode == "paper" else "bold")
    plt.setp(ax_rt.get_yticklabels(), visible=False)
    ax_rt.tick_params(axis="y", length=0)

    # Bottom continuous signature score bar track
    b_vals = s_score.reindex(samples).to_numpy(dtype=float)
    b_cols = [pal["up_highlight"] if v >= 0 else pal["down_highlight"] for v in b_vals]
    ax_bot.bar(np.arange(n_s), b_vals, width=0.82, color=b_cols, edgecolor="none")
    ax_bot.axhline(0.0, color=pal["secondary_axis"], linewidth=0.50 if is_editorial else 0.7)
    ax_bot.set_ylabel(humanize_label(cfg.get("bottom_ylabel") or cfg.get("bottom_label") or "Score"), fontsize=spec["annotation"], fontweight="normal" if mode == "paper" else "bold", labelpad=5)
    ax_bot.set_xlabel(
        humanize_label(cfg.get("bottom_xlabel", f"Patients (n = {n_s}, ordered by signature)")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )
    ax_bot.spines["left"].set_visible(True)
    ax_bot.spines["left"].set_color(spec["ink"])
    ax_bot.spines["left"].set_linewidth(0.55 if is_editorial else 0.75)
    ax_bot.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax_bot.set_xticks([])
    fig.align_ylabels([ax_mat, ax_bot])

    if is_categorical_mode:
        cax.axis("off")
        sorted_codes = sorted(cat_color_map.keys())
        cat_handles = [
            mpatches.Patch(
                facecolor=cat_color_map[c],
                edgecolor="#94A3B8" if c == 0.0 else "none",
                linewidth=0.45,
                label=str(val_lbls[str(c) if str(c) in val_lbls else str(int(c))]),
            )
            for c in reversed(sorted_codes)
        ]
        cax.legend(
            handles=cat_handles,
            title=humanize_label(cfg.get("cbar_label", "Alteration")),
            loc="center left",
            bbox_to_anchor=(-0.25, 0.5),
            fontsize=max(7.0, spec["tick"]),
            title_fontsize=max(7.0, spec["legend"]),
            frameon=False,
            handlelength=0.95,
            handletextpad=0.45,
            labelspacing=0.65,
            alignment="left",
        )
    else:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label(humanize_label(cfg.get("cbar_label", "Z-score")), fontsize=spec["legend"], fontweight="normal" if mode == "paper" else "bold")
        cb.ax.tick_params(labelsize=spec["tick"])
        cb.outline.set_linewidth(0.45 if is_editorial else 0.6)

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="oncoprint_clinical_trackstack",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={
            "sample_id": c_samp,
            "feature": c_feat,
            "value": c_val,
            "clinical_tracks": ann_cols,
            "score_bottom": c_bot,
        },
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "accent_3", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_samples": n_s, "n_features": n_f, "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "oncoprint_clinical_trackstack",
        "Multi-omic clinical trackstack aligning top clinical covariates, central matrix, right prevalence, and bottom score.",
    )
    ns = parser.parse_args()
    render_oncoprint_clinical_trackstack(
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
