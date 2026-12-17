#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: Dual-Track Paired Forest / Dumbbell Plot (`dual_track_paired_forest`).

Compares Track A (e.g. Unadjusted / No-Mitotic) vs Track B (e.g. Mediator-Adjusted / With-Mitotic)
side-by-side per feature/pair with horizontal 95% CI bars, vertical null line (x = 0),
filled markers for significant (FDR < 0.05) vs hollow white-filled markers for NS,
explicit HKSJ small-k badge/square marker, and an aligned right-hand numeric callout panel.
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
    export_recipe_outputs,
    get_profile_palette,
    load_table_and_config,
    parse_aspect,
    resolve_column,
    set_figure_titles,
    wrap_label,
)


def _fmt_fdr(v: float) -> str:
    if not np.isfinite(v):
        return "NA"
    if v < 1e-3:
        return f"{v:.1e}"
    return f"{v:.3f}"


def render_dual_track_paired_forest(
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

    c_lbl = resolve_column(df, cfg, "label", ["label", "feature", "pair", "endpoint"])
    c_ea = resolve_column(df, cfg, "est_a", ["est_a", "r_tracka", "beta_a", "est_unadj"])
    c_la = resolve_column(df, cfg, "ci_low_a", ["ci_low_a", "lower_a"])
    c_ha = resolve_column(df, cfg, "ci_high_a", ["ci_high_a", "upper_a"])
    c_fa = resolve_column(df, cfg, "fdr_a", ["fdr_a", "bh_fdr_a", "padj_a"])
    c_eb = resolve_column(df, cfg, "est_b", ["est_b", "r_trackb", "beta_b", "est_adj"])
    c_lb = resolve_column(df, cfg, "ci_low_b", ["ci_low_b", "lower_b"])
    c_hb = resolve_column(df, cfg, "ci_high_b", ["ci_high_b", "upper_b"])
    c_fb = resolve_column(df, cfg, "fdr_b", ["fdr_b", "bh_fdr_b", "padj_b"])
    c_hksj = resolve_column(df, cfg, "hksj_flag", ["hksj_flag", "small_k_hksj_required", "hksj"], required=False)
    c_n = resolve_column(df, cfg, "n_units", ["n_units", "n", "n_donors"], required=False)

    work = df.dropna(subset=[c_lbl, c_ea, c_eb]).copy()
    for col in (c_ea, c_la, c_ha, c_fa, c_eb, c_lb, c_hb, c_fb):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=[c_ea, c_eb]).reset_index(drop=True)
    n_rows = len(work)

    default_size = (8.8, max(4.6, 0.52 * n_rows + 1.8)) if mode == "paper" else (10.0, 5.625)
    asp_raw = cfg.get("aspect", {}).get(mode, "") if isinstance(cfg.get("aspect"), dict) else str(cfg.get("aspect", ""))
    figsize = parse_aspect(asp_raw, default_size)
    fig = plt.figure(figsize=figsize, dpi=dpi)

    top_margin, subtitle_suppressed = set_figure_titles(
        fig,
        mode,
        title=title or cfg.get("title", "Dual-Track Paired Forest Comparison"),
        subtitle=subtitle if subtitle is not None else cfg.get("subtitle"),
        spec=spec,
        panel_tag=panel_tag or cfg.get("panel_tag"),
    )
    gs = gridspec.GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.18, 1.18],
        wspace=0.05,
        left=0.31,
        right=0.99,
        top=min(top_margin - 0.08, 0.78 if mode == "paper" else 0.72),
        bottom=0.14,
    )
    ax = fig.add_subplot(gs[0, 0])
    ax_tbl = fig.add_subplot(gs[0, 1], sharey=ax)

    col_a = pal["up_highlight"]
    col_b = pal["down_highlight"]
    ink = pal["ink_paper"] if mode == "paper" else pal["ink_ppt"]
    sec = pal["secondary_axis"]

    y_pos = np.arange(n_rows, dtype=float)
    off = 0.16

    track_a_name = str(cfg.get("track_a_label", "Track A (No-Mitotic)"))
    track_b_name = str(cfg.get("track_b_label", "Track B (With-Mitotic)"))
    null_val = float(cfg.get("null_value", 0.0))

    for i in range(n_rows):
        if i % 2 == 0:
            ax.axhspan(i - 0.44, i + 0.44, color=pal["zebra_band"], zorder=0)
            ax_tbl.axhspan(i - 0.44, i + 0.44, color=pal["zebra_band"], zorder=0)

    ax.axvline(null_val, color=sec, linestyle="--", linewidth=0.9, zorder=1)

    all_x: list[float] = [null_val]
    display_labels: list[str] = []
    fs_tbl = min(spec["annotation"], 8.8) if mode == "ppt" else max(7.2, spec["annotation"])
    for i, row in work.iterrows():
        ea, la, ha, fa = float(row[c_ea]), float(row[c_la]), float(row[c_ha]), float(row[c_fa])
        eb, lb, hb, fb = float(row[c_eb]), float(row[c_lb]), float(row[c_hb]), float(row[c_fb])
        is_hksj = bool(c_hksj and str(row[c_hksj]).strip().lower() in {"true", "1", "yes"})
        sig_a = np.isfinite(fa) and fa < 0.05
        sig_b = np.isfinite(fb) and fb < 0.05

        for v in (ea, la, ha, eb, lb, hb):
            if np.isfinite(v):
                all_x.append(v)

        ax.plot([ea, eb], [i - off, i + off], color="#CBD5E1", linewidth=0.9, zorder=2)

        m_shape_a = "s" if is_hksj else "o"
        if np.isfinite(la) and np.isfinite(ha):
            ax.plot([la, ha], [i - off, i - off], color=col_a, linewidth=1.4, zorder=3)
        ax.scatter(
            [ea],
            [i - off],
            s=42 if mode == "paper" else 64,
            marker=m_shape_a,
            facecolor=col_a if sig_a else "#FFFFFF",
            edgecolor=col_a,
            linewidth=1.4,
            zorder=4,
        )

        m_shape_b = "s" if is_hksj else "D"
        if np.isfinite(lb) and np.isfinite(hb):
            ax.plot([lb, hb], [i + off, i + off], color=col_b, linewidth=1.4, zorder=3)
        ax.scatter(
            [eb],
            [i + off],
            s=38 if mode == "paper" else 58,
            marker=m_shape_b,
            facecolor=col_b if sig_b else "#FFFFFF",
            edgecolor=col_b,
            linewidth=1.4,
            zorder=4,
        )

        hksj_tag = " [HKSJ]" if is_hksj else ""
        n_tag = f" (n={int(float(row[c_n]))})" if (c_n and pd.notna(row[c_n])) else ""
        display_labels.append(wrap_label(f"{row[c_lbl]}{n_tag}", 30))

        ax_tbl.text(0.01, i, f"{ea:+.2f} ({_fmt_fdr(fa)})", va="center", ha="left", fontsize=fs_tbl, color=col_a if sig_a else ink, fontweight="normal")
        ax_tbl.text(0.52, i, f"{eb:+.2f} ({_fmt_fdr(fb)}){hksj_tag}", va="center", ha="left", fontsize=fs_tbl, color=col_b if sig_b else ink, fontweight="normal")

    span = max(0.25, max(all_x) - min(all_x))
    ax.set_xlim(min(all_x) - 0.14 * span, max(all_x) + 0.14 * span)
    ax.set_ylim(-0.68, n_rows - 0.35)
    ax.invert_yaxis()

    ax.set_yticks(y_pos)
    ax.set_yticklabels(display_labels, fontsize=min(spec["tick"], 9.2) if mode == "ppt" else spec["tick"], color=ink, fontweight="normal")
    ax.set_xlabel(str(cfg.get("xlabel", "Effect size (95% CI)")), fontsize=spec["axis_title"], color=ink, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.45)

    ax_tbl.set_xlim(0.0, 1.0)
    ax_tbl.axis("off")
    fs_hdr = min(spec["tick"], 9.0) if mode == "ppt" else max(7.6, spec["tick"])
    ax_tbl.text(0.01, -0.62, f"{track_a_name}\nest (FDR)", va="bottom", ha="left", fontsize=fs_hdr, color=col_a, fontweight="bold")
    ax_tbl.text(0.52, -0.62, f"{track_b_name}\nest (FDR)", va="bottom", ha="left", fontsize=fs_hdr, color=col_b, fontweight="bold")

    handles = [
        plt.Line2D([0], [0], marker="o", color=col_a, markerfacecolor=col_a, markersize=5.5, lw=1.3, label="Track A (FDR<0.05)"),
        plt.Line2D([0], [0], marker="o", color=col_a, markerfacecolor="#FFFFFF", markersize=5.5, lw=1.3, label="NS (hollow)"),
        plt.Line2D([0], [0], marker="D", color=col_b, markerfacecolor=col_b, markersize=5.0, lw=1.3, label="Track B (FDR<0.05)"),
        plt.Line2D([0], [0], marker="s", color=ink, markerfacecolor="#FFFFFF", markersize=5.0, lw=0, label="HKSJ"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=2,
        frameon=False,
        fontsize=min(spec["legend"], 8.6) if mode == "ppt" else spec["legend"],
        columnspacing=0.9,
        handletextpad=0.4,
    )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="dual_track_paired_forest",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={
            "label": c_lbl,
            "est_a": c_ea,
            "fdr_a": c_fa,
            "est_b": c_eb,
            "fdr_b": c_fb,
        },
        n_rows=n_rows,
        semantic_colors_used=["up_highlight", "down_highlight", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={
            "track_a_label": track_a_name,
            "track_b_label": track_b_name,
            "profile": profile,
            "subtitle_suppressed_in_paper": subtitle_suppressed,
            "strict_no_glyph_fallback": True,
        },
    )


def main() -> int:
    parser = build_recipe_argparser(
        "dual_track_paired_forest",
        "Dual-track paired forest/dumbbell plot with 95% CI, filled/hollow FDR markers, HKSJ badges, and numeric callout panel.",
    )
    ns = parser.parse_args()
    render_dual_track_paired_forest(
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
