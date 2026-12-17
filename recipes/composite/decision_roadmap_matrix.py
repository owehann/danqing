#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: Pure-Vector Experimental Decision Roadmap Matrix (`decision_roadmap_matrix`).

Renders a crisp, 100% vector two-arm / multi-arm experimental bifurcation decision matrix
using FancyBboxPatch containers and FancyArrowPatch connectors (zero raster or degraded glyph fallback).
Columns: Arm / Stage -> Model System & Perturbation -> Primary Readout -> Falsification Gate -> Priority.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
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


def render_decision_roadmap_matrix(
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

    c_arm = resolve_column(df, cfg, "arm", ["arm", "track", "branch"])
    c_stg = resolve_column(df, cfg, "stage", ["stage", "phase", "step"])
    c_mod = resolve_column(df, cfg, "model_system", ["model_system", "model", "experimental_model"])
    c_asy = resolve_column(df, cfg, "assay", ["assay", "perturbation", "proposed_assay"])
    c_rdo = resolve_column(df, cfg, "primary_readout", ["primary_readout", "readout", "endpoint"])
    c_dec = resolve_column(df, cfg, "decision_rule", ["decision_rule", "falsification_gate", "go_nogo"])
    c_pri = resolve_column(df, cfg, "priority", ["priority", "tier"], required=False)

    work = df.dropna(subset=[c_arm, c_mod, c_asy, c_rdo, c_dec]).reset_index(drop=True)
    n_rows = len(work)

    default_size = (9.6, max(4.6, 1.05 * n_rows + 1.6)) if mode == "paper" else (10.0, 5.4)
    asp_raw = cfg.get("aspect", {}).get(mode, "") if isinstance(cfg.get("aspect"), dict) else str(cfg.get("aspect", ""))
    figsize = parse_aspect(asp_raw, default_size)
    fig = plt.figure(figsize=figsize, dpi=dpi)

    top_margin, subtitle_suppressed = set_figure_titles(
        fig,
        mode,
        title=title or cfg.get("title", "Two-Arm Experimental Decision Roadmap"),
        subtitle=subtitle if subtitle is not None else cfg.get("subtitle"),
        spec=spec,
        panel_tag=panel_tag or cfg.get("panel_tag"),
    )
    ax = fig.add_axes([0.02, 0.04, 0.96, min(top_margin - 0.08, 0.80)])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, max(1.0, float(n_rows) + 0.72))
    ax.invert_yaxis()
    ax.axis("off")

    ink = pal["ink_paper"] if mode == "paper" else pal["ink_ppt"]
    arm_palette = [pal["down_highlight"], pal["up_highlight"], pal["accent_1"], pal["accent_3"]]
    unique_arms = list(dict.fromkeys(str(x) for x in work[c_arm].tolist()))
    arm_colors = {a: arm_palette[idx % len(arm_palette)] for idx, a in enumerate(unique_arms)}

    cols_geom = [
        (0.5, 16.5, "Arm & Stage"),
        (19.0, 22.0, "Model & Perturbation"),
        (43.0, 22.0, "Primary Readout"),
        (67.0, 23.0, "Falsification / Go-NoGo Gate"),
        (91.5, 8.0, "Priority"),
    ]

    fs_hdr = max(8.0, spec["axis_title"])
    fs_body = max(7.2, spec["tick"])

    for x0, w, htxt in cols_geom:
        hdr_box = mpatches.FancyBboxPatch(
            (x0, 0.05),
            w,
            0.42,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor="#1E293B",
            edgecolor="#1E293B",
            linewidth=0.8,
        )
        ax.add_patch(hdr_box)
        ax.text(
            x0 + w / 2.0,
            0.26,
            htxt,
            ha="center",
            va="center",
            fontsize=fs_hdr,
            color="#FFFFFF",
            fontweight="bold",
        )

    for idx, row in work.iterrows():
        y_top = 0.62 + idx * 1.0
        box_h = 0.80
        arm_str = str(row[c_arm]).strip()
        acol = arm_colors[arm_str]

        cells_text = [
            f"{wrap_label(arm_str, 18)}\n[{wrap_label(str(row[c_stg]), 18)}]",
            f"{wrap_label(str(row[c_mod]), 24)}\n{wrap_label(str(row[c_asy]), 24)}",
            wrap_label(str(row[c_rdo]), 24),
            wrap_label(str(row[c_dec]), 25),
            wrap_label(str(row[c_pri]), 10) if (c_pri and pd.notna(row[c_pri])) else "Core",
        ]

        for ci, ((x0, w, _), ctxt) in enumerate(zip(cols_geom, cells_text)):
            if ci == 0:
                fc, ec, tc, fw = acol, acol, "#FFFFFF", "bold"
            elif ci == 4:
                pri_low = ctxt.lower()
                fc = "#FEF2F2" if "high" in pri_low or "p0" in pri_low else "#F1F5F9"
                ec = pal["up_highlight"] if "high" in pri_low or "p0" in pri_low else "#94A3B8"
                tc, fw = ink, "normal"
            else:
                fc, ec, tc, fw = "#FFFFFF", "#CBD5E1", ink, "normal"

            patch = mpatches.FancyBboxPatch(
                (x0, y_top),
                w,
                box_h,
                boxstyle="round,pad=0.03,rounding_size=0.10",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.1 if ci == 0 else 0.85,
            )
            ax.add_patch(patch)
            ax.text(
                x0 + w / 2.0,
                y_top + box_h / 2.0,
                ctxt,
                ha="center",
                va="center",
                fontsize=fs_body,
                color=tc,
                fontweight=fw,
            )

            if ci in (0, 1, 2):
                x_next = cols_geom[ci + 1][0]
                arr = mpatches.FancyArrowPatch(
                    (x0 + w + 0.2, y_top + box_h / 2.0),
                    (x_next - 0.2, y_top + box_h / 2.0),
                    arrowstyle="-|>,head_length=4.5,head_width=2.8",
                    color=acol if ci == 0 else "#64748B",
                    linewidth=1.1,
                )
                ax.add_patch(arr)

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="decision_roadmap_matrix",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={
            "arm": c_arm,
            "stage": c_stg,
            "model_system": c_mod,
            "assay": c_asy,
            "primary_readout": c_rdo,
            "decision_rule": c_dec,
        },
        n_rows=n_rows,
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_3"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={
            "arms": unique_arms,
            "profile": profile,
            "subtitle_suppressed_in_paper": subtitle_suppressed,
            "strict_no_glyph_fallback": True,
            "degraded_glyph": False,
        },
    )


def main() -> int:
    parser = build_recipe_argparser(
        "decision_roadmap_matrix",
        "Pure-vector multi-arm experimental decision & falsification roadmap matrix (strict_no_glyph_fallback=True).",
    )
    ns = parser.parse_args()
    render_decision_roadmap_matrix(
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
