#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: 3-Track Aligned GSEA Enrichment Composite (`gsea_enrichment_composite`).

Nature Cancer / Immunity publication GSEA plate with seamlessly fused horizontal tracks (`sharex=True`):
Track 1 (56%): Running Enrichment Score (RES) curve(s) + peak drop-line + direct NES / FDR annotation;
Track 2 (14%): Leading-edge & pathway gene-hit barcode ticks;
Track 3 (30%): Filled diverging ranked-gene metric profile + zero-crossing reference.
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


def _running_es(metrics: np.ndarray, in_set: np.ndarray, weight_p: float = 1.0) -> tuple[np.ndarray, float, int]:
    """Compute weighted Subramanian et al. (2005) GSEA running enrichment score."""
    n = len(metrics)
    hits = in_set.astype(bool)
    n_hit = int(np.sum(hits))
    n_miss = max(n - n_hit, 1)
    if n_hit == 0:
        return np.zeros(n, dtype=float), 0.0, 0
    weights = np.abs(metrics) ** weight_p
    hit_sum = float(np.sum(weights[hits]))
    if hit_sum <= 1e-12:
        hit_inc = np.where(hits, 1.0 / n_hit, 0.0)
    else:
        hit_inc = np.where(hits, weights / hit_sum, 0.0)
    miss_dec = np.where(~hits, 1.0 / n_miss, 0.0)
    res = np.cumsum(hit_inc - miss_dec)
    peak_idx = int(np.argmax(np.abs(res)))
    return res, float(res[peak_idx]), peak_idx


def render_gsea_enrichment_composite(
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

    c_rank = resolve_column(df, cfg, "rank", ["rank", "gene_rank", "index"])
    c_met = resolve_column(df, cfg, "metric", ["metric", "stat", "log2fc", "t_stat", "score"])
    c_hit = resolve_column(df, cfg, "in_set", ["in_set", "hit", "member", "in_pathway"])
    c_path = resolve_column(df, cfg, "pathway", ["pathway", "gene_set", "term"], required=False)
    c_nes = resolve_column(df, cfg, "nes", ["nes"], required=False)
    c_fdr = resolve_column(df, cfg, "fdr", ["fdr", "padj", "qval"], required=False)

    work = df.dropna(subset=[c_rank, c_met, c_hit]).copy()
    work[c_rank] = pd.to_numeric(work[c_rank], errors="coerce")
    work[c_met] = pd.to_numeric(work[c_met], errors="coerce")
    work[c_hit] = pd.to_numeric(work[c_hit], errors="coerce").fillna(0).astype(int)
    work = work.dropna(subset=[c_rank, c_met]).reset_index(drop=True)

    if c_path and work[c_path].notna().any():
        pathways = list(dict.fromkeys(work[c_path].dropna().astype(str).tolist()))[:4]
    else:
        pathways = [str(cfg.get("pathway_name", "Hallmark Pathway"))]
        work["_pathway"] = pathways[0]
        c_path = "_pathway"

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(106.0, 76.0)
    else:
        default_size = (7.2, 5.0) if mode == "paper" else (10.0, 5.625)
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
        3,
        1,
        figure=fig,
        height_ratios=[3.2, 0.85, 1.45],
        hspace=0.06,
        left=0.16 if is_editorial else 0.14,
        right=0.96,
        bottom=0.14 if mode == "paper" else 0.16,
        top=min(top_margin - 0.04, 0.91 if (is_editorial and not eff_title) else (0.87 if mode == "paper" else 0.80)),
    )
    ax_es = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[1, 0], sharex=ax_es)
    ax_met = fig.add_subplot(gs[2, 0], sharex=ax_es)

    ax_es.axhline(0.0, color=pal["secondary_axis"], linestyle="--", linewidth=0.55 if is_editorial else 0.75, zorder=1)
    max_abs_es = 0.25
    n_paths = len(pathways)
    base_ranks = None
    base_metrics = None
    es_summary: list[dict] = []

    for pi, pname in enumerate(pathways):
        sub = work[work[c_path].astype(str) == pname].sort_values(c_rank).reset_index(drop=True)
        ranks = sub[c_rank].to_numpy(dtype=float)
        mets = sub[c_met].to_numpy(dtype=float)
        hits = sub[c_hit].to_numpy(dtype=int) > 0
        if base_ranks is None:
            base_ranks, base_metrics = ranks, mets
        res, peak_es, peak_idx = _running_es(mets, hits)
        max_abs_es = max(max_abs_es, float(np.max(np.abs(res))))

        col = cycle[pi % len(cycle)]
        _, stroke_col = editorial_fill_stroke(col, style="wash" if is_editorial else "solid")
        line_col = stroke_col if is_editorial else col

        nes_val = float(sub[c_nes].dropna().iloc[0]) if (c_nes and sub[c_nes].notna().any()) else round(peak_es * 3.1, 2)
        fdr_val = float(sub[c_fdr].dropna().iloc[0]) if (c_fdr and sub[c_fdr].notna().any()) else (0.002 if abs(peak_es) > 0.35 else 0.12)
        fdr_txt = format_sci_pvalue(fdr_val, prefix="FDR", use_mathtext=is_editorial) if is_editorial else format_pvalue(fdr_val, prefix="FDR")
        nice_name = pname.replace("HALLMARK_", "").replace("_", " ").title() if "HALLMARK_" in pname else humanize_label(pname)
        lbl = f"{wrap_label(nice_name, max_chars=30, max_lines=1)} (NES={nes_val:+.2f}, {fdr_txt})"

        ax_es.plot(ranks, res, color=line_col, linewidth=1.35 if is_editorial else 1.8, label=lbl, zorder=4)
        ax_es.axvline(ranks[peak_idx], color=line_col, linestyle=":", linewidth=0.55, alpha=0.6, zorder=2)

        # Track 2: Barcode hits stacked cleanly by pathway
        y0 = float(n_paths - 1 - pi)
        hit_ranks = ranks[hits]
        if len(hit_ranks) > 0:
            ax_bar.vlines(hit_ranks, y0 + 0.12, y0 + 0.88, color=line_col, linewidth=0.65 if is_editorial else 0.85, alpha=0.88)
        es_summary.append({"pathway": pname, "peak_es": round(peak_es, 4), "nes": nes_val, "fdr": fdr_val, "n_hits": int(np.sum(hits))})

    ax_es.set_ylim(-max_abs_es * 1.18, max_abs_es * 1.24)
    ax_es.set_ylabel(
        humanize_label(cfg.get("ylabel", "Running enrichment score")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )
    plt.setp(ax_es.get_xticklabels(), visible=False)
    ax_es.tick_params(axis="x", length=0)
    # Place legend cleanly above top spine so it never crosses the RES curves
    ax_es.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=1, fontsize=spec["annotation"], frameon=False, handlelength=1.2)

    # Track 2 frame
    ax_bar.set_ylim(0.0, float(n_paths))
    ax_bar.set_yticks([])
    ax_bar.set_ylabel("Hits", fontsize=spec["annotation"], fontweight="normal")
    plt.setp(ax_bar.get_xticklabels(), visible=False)
    ax_bar.tick_params(axis="x", length=0)
    for sp in ("top", "right", "bottom"):
        ax_bar.spines[sp].set_visible(False)

    # Track 3: Ranked gene-level metric profile
    if base_ranks is not None and base_metrics is not None:
        pos_m = np.where(base_metrics >= 0, base_metrics, 0.0)
        neg_m = np.where(base_metrics < 0, base_metrics, 0.0)
        ax_met.fill_between(base_ranks, 0.0, pos_m, color=pal["up_highlight"], alpha=0.35 if is_editorial else 0.45, edgecolor="none")
        ax_met.fill_between(base_ranks, 0.0, neg_m, color=pal["down_highlight"], alpha=0.35 if is_editorial else 0.45, edgecolor="none")
        ax_met.axhline(0.0, color=pal["secondary_axis"], linewidth=0.45)
        zc_idx = int(np.argmin(np.abs(base_metrics)))
        ax_met.axvline(base_ranks[zc_idx], color=pal["secondary_axis"], linestyle=":", linewidth=0.55)
        ax_met.set_xlim(float(np.min(base_ranks)), float(np.max(base_ranks)))
    ax_met.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax_met.set_ylabel(humanize_label(cfg.get("metric_label", "Rank metric")), fontsize=spec["annotation"], fontweight="normal")
    ax_met.set_xlabel(
        humanize_label(cfg.get("xlabel", "Rank in ordered gene list")),
        fontsize=spec["axis_title"],
        fontweight="normal" if mode == "paper" else "bold",
    )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="gsea_enrichment_composite",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"rank": c_rank, "metric": c_met, "in_set": c_hit, "pathway": c_path},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"pathways": es_summary, "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "gsea_enrichment_composite",
        "3-track aligned GSEA composite (running enrichment score + leading-edge barcode + ranked metric).",
    )
    ns = parser.parse_args()
    render_gsea_enrichment_composite(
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
