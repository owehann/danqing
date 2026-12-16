#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: Dual-Panel ROC + Precision-Recall Evaluation (`roc_pr_calibration_dca`).

Nature Medicine / Lancet Digital Health multi-model biomarker validation plate:
Left panel = exact step ROC curves + stratified bootstrap 95% CI ribbons + AUC (95% CI) legend;
Right panel = exact Precision-Recall curves + prevalence baseline + AP legend.
Strictly enforces unit [0, 1] probability axes with zero overshoot.
"""

from __future__ import annotations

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
    editorial_fill_stroke,
    export_recipe_outputs,
    get_profile_cycle,
    get_profile_palette,
    load_table_and_config,
    mm_to_in,
    parse_aspect,
    resolve_column,
    set_figure_titles,
    wrap_label,
)


def _compute_roc(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    n_pos = max(float(np.sum(yt == 1)), 1.0)
    n_neg = max(float(np.sum(yt == 0)), 1.0)
    tps = np.cumsum(yt == 1)
    fps = np.cumsum(yt == 0)
    tpr = np.concatenate([[0.0], tps / n_pos, [1.0]])
    fpr = np.concatenate([[0.0], fps / n_neg, [1.0]])
    auc_val = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr, tpr, auc_val


def _compute_pr(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    n_pos = max(float(np.sum(yt == 1)), 1.0)
    tps = np.cumsum(yt == 1)
    fps = np.cumsum(yt == 0)
    rec = tps / n_pos
    prec = tps / np.maximum(tps + fps, 1.0)
    rec_full = np.concatenate([[0.0], rec])
    prec_full = np.concatenate([[1.0], prec])
    # Exact average precision (step integral)
    ap = float(np.sum(np.diff(rec_full) * prec))
    return rec_full, prec_full, ap


def _bootstrap_roc_ci(y_true: np.ndarray, y_score: np.ndarray, grid_fpr: np.ndarray, n_boot: int = 200) -> tuple[np.ndarray, np.ndarray, float, float]:
    rng = np.random.default_rng(42)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        fpr, tpr, auc0 = _compute_roc(y_true, y_score)
        interp = np.interp(grid_fpr, fpr, tpr)
        return interp, interp, auc0, auc0
    tprs = np.empty((n_boot, len(grid_fpr)), dtype=float)
    aucs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), replace=True), rng.choice(neg_idx, len(neg_idx), replace=True)])
        bfpr, btpr, bauc = _compute_roc(y_true[idx], y_score[idx])
        tprs[b] = np.interp(grid_fpr, bfpr, btpr)
        aucs[b] = bauc
    lo_curve = np.clip(np.percentile(tprs, 2.5, axis=0), 0.0, 1.0)
    hi_curve = np.clip(np.percentile(tprs, 97.5, axis=0), 0.0, 1.0)
    return lo_curve, hi_curve, float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def render_roc_pr_calibration_dca(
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

    c_y = resolve_column(df, cfg, "y_true", ["y_true", "label", "outcome", "status"])
    c_s = resolve_column(df, cfg, "y_score", ["y_score", "prob", "score", "prediction"])
    c_m = resolve_column(df, cfg, "model", ["model", "classifier", "signature", "method"])

    work = df.dropna(subset=[c_y, c_s, c_m]).copy()
    work[c_y] = (pd.to_numeric(work[c_y], errors="coerce").fillna(0) > 0).astype(int)
    work[c_s] = pd.to_numeric(work[c_s], errors="coerce")
    work = work.dropna(subset=[c_s]).reset_index(drop=True)

    models = list(dict.fromkeys(work[c_m].astype(str).tolist()))
    prevalence = float(work[c_y].mean()) if len(work) else 0.5

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(142.0, 66.0)
    else:
        default_size = (8.6, 4.4) if mode == "paper" else (10.0, 5.625)
    figsize = parse_aspect(cfg.get("aspect", {}).get(mode, ""), default_size)
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=figsize, dpi=dpi)

    eff_title = None if (is_editorial and mode == "paper" and not title) else (title or cfg.get("title"))
    top_margin, subtitle_suppressed = set_figure_titles(
        fig,
        mode,
        title=eff_title,
        subtitle=subtitle or cfg.get("subtitle"),
        spec=spec,
        panel_tag=panel_tag or cfg.get("panel_tag"),
    )
    fig.subplots_adjust(
        left=0.09 if is_editorial else (0.08 if mode == "paper" else 0.10),
        right=0.97,
        wspace=0.28 if mode == "paper" else 0.36,
        bottom=0.17 if mode == "paper" else 0.19,
        top=min(top_margin - 0.05, 0.90 if (is_editorial and not eff_title) else (0.85 if mode == "paper" else 0.75)),
    )

    ax_roc.plot([0.0, 1.0], [0.0, 1.0], color=pal["secondary_axis"], linestyle="--", linewidth=0.55 if is_editorial else 0.75, zorder=1)
    ax_pr.axhline(prevalence, color=pal["secondary_axis"], linestyle="--", linewidth=0.55 if is_editorial else 0.75, zorder=1)

    grid_fpr = np.linspace(0.0, 1.0, 120)
    model_metrics: list[dict] = []
    for mi, mname in enumerate(models):
        sub = work[work[c_m].astype(str) == mname]
        yt = sub[c_y].to_numpy(dtype=int)
        ys = sub[c_s].to_numpy(dtype=float)
        col = cycle[mi % len(cycle)]
        fill_col, stroke_col = editorial_fill_stroke(col, style="wash" if is_editorial else "solid")
        line_col = stroke_col if is_editorial else col

        fpr, tpr, auc_v = _compute_roc(yt, ys)
        lo_c, hi_c, auc_lo, auc_hi = _bootstrap_roc_ci(yt, ys, grid_fpr, n_boot=200)
        rec, prec, ap_v = _compute_pr(yt, ys)

        short_m = wrap_label(mname, max_chars=24 if mode == "paper" else 18, max_lines=1)
        ax_roc.fill_between(grid_fpr, lo_c, hi_c, color=fill_col if is_editorial else col, alpha=0.30 if is_editorial else 0.14, edgecolor="none", zorder=2)
        ax_roc.plot(fpr, tpr, color=line_col, linewidth=1.35 if is_editorial else 1.8, label=f"{short_m} ({auc_v:.2f}, {auc_lo:.2f}–{auc_hi:.2f})", zorder=4)
        ax_pr.step(rec, prec, where="post", color=line_col, linewidth=1.35 if is_editorial else 1.8, label=f"{short_m} (AP={ap_v:.2f})", zorder=4)
        model_metrics.append({"model": mname, "auroc": round(auc_v, 4), "ci_low": round(auc_lo, 4), "ci_high": round(auc_hi, 4), "ap": round(ap_v, 4)})

    tick_vals = [0.0, 0.25, 0.50, 0.75, 1.00] if mode == "paper" else [0.0, 0.5, 1.0]
    tick_lbls = [f"{t:.2f}" for t in tick_vals] if mode == "paper" else ["0", "0.5", "1"]
    for ax_i, xl, yl, ttl in (
        (ax_roc, "1 - Specificity (FPR)", "Sensitivity (TPR)", "ROC curve"),
        (ax_pr, "Recall (Sensitivity)", "Precision (PPV)", "Precision-Recall curve"),
    ):
        ax_i.set_xlim(0.0, 1.0)
        ax_i.set_ylim(0.0, 1.02)
        ax_i.set_xticks(tick_vals)
        ax_i.set_yticks(tick_vals)
        ax_i.set_xticklabels(tick_lbls, fontsize=spec["tick"])
        ax_i.set_yticklabels(tick_lbls, fontsize=spec["tick"])
        ax_i.tick_params(axis="both", pad=6 if mode == "ppt" else 3.5)
        ax_i.set_xlabel(xl, fontsize=spec["axis_title"], fontweight="normal" if mode == "paper" else "bold")
        ax_i.set_ylabel(yl, fontsize=spec["axis_title"], fontweight="normal" if mode == "paper" else "bold")
        ax_i.set_title(ttl, fontsize=spec["axis_title"], fontweight="normal" if (mode == "paper" and is_editorial) else "bold", pad=5)
        ax_i.legend(loc="lower right" if ax_i is ax_roc else "lower left", fontsize=spec["annotation"], frameon=False, handlelength=1.1)

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="roc_pr_calibration_dca",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"y_true": c_y, "y_score": c_s, "model": c_m},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"models": model_metrics, "prevalence": round(prevalence, 4), "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "roc_pr_calibration_dca",
        "Dual-panel ROC (with bootstrap 95% CI) and Precision-Recall multi-model biomarker validation.",
    )
    ns = parser.parse_args()
    render_roc_pr_calibration_dca(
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
