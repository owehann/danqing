#!/usr/bin/env python3
"""Danqing P1 Recipe: Circular Grouped Polar Bar (`circular_grouped_bar`).

Replaces overcrowded horizontal bar charts with a polar grouped ring:
explicit angular inter-group gaps, explicit rlim + r=0 reference ring,
group color inner arcs, central summary, and upright auto-flipped tangential labels.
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


def render_circular_grouped_bar(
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

    c_grp = resolve_column(df, cfg, "group", ["group", "lineage", "module"])
    c_cat = resolve_column(df, cfg, "category", ["category", "feature", "label"])
    c_val = resolve_column(df, cfg, "value", ["value", "score", "enrichment"])

    work = df.dropna(subset=[c_grp, c_cat, c_val]).copy()
    work[c_val] = pd.to_numeric(work[c_val], errors="coerce").fillna(0.0).clip(lower=0.0)
    groups = list(dict.fromkeys(work[c_grp].astype(str).tolist()))
    gap_slots = int(cfg.get("gap_slots", 2))

    # Build angular slots with inter-group gaps
    ordered_rows: list[dict] = []
    group_spans: list[tuple[str, int, int, str]] = []
    slot = 0
    for gi, g in enumerate(groups):
        sub = work[work[c_grp].astype(str) == g].sort_values(c_val, ascending=False)
        col = cycle[gi % len(cycle)]
        start_slot = slot
        for _, r in sub.iterrows():
            ordered_rows.append(
                {
                    "slot": slot,
                    "group": g,
                    "category": str(r[c_cat]),
                    "value": float(r[c_val]),
                    "color": col,
                }
            )
            slot += 1
        end_slot = max(start_slot, slot - 1)
        group_spans.append((g, start_slot, end_slot, col))
        slot += gap_slots

    total_slots = max(slot, 1)
    bar_width = (2.0 * np.pi / total_slots) * 0.78

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(106.0, 96.0)
    else:
        default_size = (6.8, 6.4) if mode == "paper" else (10.0, 5.625)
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
    ax = fig.add_axes(
        [0.12, 0.09, 0.62, min(top_margin - 0.14, 0.78 if (is_editorial and not eff_title) else (0.74 if mode == "paper" else 0.70))],
        projection="polar",
    )
    ax.set_theta_offset(np.pi / 2.0)
    ax.set_theta_direction(-1)

    max_v = max((r["value"] for r in ordered_rows), default=1.0)
    inner_r = max_v * 0.72
    outer_r = max_v * 1.78
    ax.set_rlim(-inner_r, outer_r)

    # Explicit r = 0 reference ring (Danqing polar graphics honesty rule)
    theta_ring = np.linspace(0.0, 2.0 * np.pi, 240)
    ax.plot(theta_ring, np.zeros_like(theta_ring), color=pal["secondary_axis"], linewidth=0.55 if is_editorial else 0.75, zorder=3)

    for item in ordered_rows:
        theta = 2.0 * np.pi * (item["slot"] / total_slots)
        val = item["value"]
        bfill, bstroke = editorial_fill_stroke(item["color"], style="wash" if is_editorial else "solid")
        ax.bar(
            theta,
            val,
            width=bar_width,
            bottom=0.0,
            color=bfill if is_editorial else item["color"],
            edgecolor=bstroke if is_editorial else "#FFFFFF",
            linewidth=0.55 if is_editorial else 0.5,
            zorder=2,
        )
        # Auto-flip tangential labels on the left hemisphere so zero text is upside-down
        deg = np.degrees(theta) % 360.0
        if 180.0 < deg < 360.0:
            rot = 90.0 - deg
            ha = "right"
        else:
            rot = 90.0 - deg
            ha = "left"
        if rot < -90.0:
            rot += 180.0
        elif rot > 90.0:
            rot -= 180.0
        ax.text(
            theta,
            val + max_v * 0.07,
            wrap_label(item["category"], max_chars=15, max_lines=1),
            rotation=rot,
            rotation_mode="anchor",
            ha=ha,
            va="center",
            fontsize=spec["annotation"],
            color=spec["ink"],
            zorder=5,
        )

    # Inner group arcs and central summary
    for g, s0, s1, col in group_spans:
        t0 = 2.0 * np.pi * ((s0 - 0.35) / total_slots)
        t1 = 2.0 * np.pi * ((s1 + 0.35) / total_slots)
        arc_t = np.linspace(t0, t1, 40)
        ax.plot(arc_t, np.full_like(arc_t, -inner_r * 0.14), color=col, linewidth=2.6, solid_capstyle="round", zorder=4)

    center_txt = str(cfg.get("center_label", f"{len(ordered_rows)} Features\n{len(groups)} Groups"))
    ax.text(
        0.0,
        -inner_r,
        center_txt,
        ha="center",
        va="center",
        fontsize=max(7.0, spec["annotation"]),
        fontweight="normal" if is_editorial else "bold",
        color=spec["ink"],
        zorder=6,
    )

    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["polar"].set_visible(False)

    # Group legend at right
    handles = [
        plt.Line2D([0], [0], color=col, lw=4.0, label=wrap_label(g, max_chars=14, max_lines=1))
        for g, _, _, col in group_spans
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.06, 0.96),
        fontsize=spec["legend"],
        frameon=False,
    )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="circular_grouped_bar",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"group": c_grp, "category": c_cat, "value": c_val},
        n_rows=len(ordered_rows),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "accent_3"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_groups": len(groups), "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "circular_grouped_bar",
        "Polar grouped bar chart with inter-group gaps, r=0 ring, and upright tangential labels.",
    )
    ns = parser.parse_args()
    render_circular_grouped_bar(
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
