#!/usr/bin/env python3
"""Danqing P1 Recipe: Mantel Bezier Network + Upper-Right Correlation Heatmap (`mantel_network_heatmap`).

Upper-right triangle renders size- and color-encoded correlation squares; lower-left area
renders focal biological nodes connected to diagonal matrix anchors via quadratic Bezier arcs
encoding Mantel |r| (line width) and significance tier (line color).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
    export_recipe_outputs,
    get_profile_palette,
    load_table_and_config,
    mm_to_in,
    p_to_stars,
    parse_aspect,
    resolve_column,
    set_figure_titles,
    wrap_label,
)


def render_mantel_network_heatmap(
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

    c_type = resolve_column(df, cfg, "record_type", ["record_type", "edge_type", "kind"])
    c_src = resolve_column(df, cfg, "source", ["source", "var1", "from"])
    c_tgt = resolve_column(df, cfg, "target", ["target", "var2", "to"])
    c_r = resolve_column(df, cfg, "r_value", ["r_value", "r", "rho", "cor"])
    c_p = resolve_column(df, cfg, "pval", ["pval", "p", "fdr"])

    work = df.dropna(subset=[c_type, c_src, c_tgt, c_r]).copy()
    work[c_r] = pd.to_numeric(work[c_r], errors="coerce").fillna(0.0)
    work[c_p] = pd.to_numeric(work[c_p], errors="coerce").fillna(1.0)

    corr_df = work[work[c_type].astype(str).str.lower() == "corr"]
    link_df = work[work[c_type].astype(str).str.lower() == "mantel"]

    matrix_vars = list(dict.fromkeys(corr_df[c_src].astype(str).tolist() + corr_df[c_tgt].astype(str).tolist()))
    focal_nodes = list(dict.fromkeys(link_df[c_src].astype(str).tolist()))
    n = len(matrix_vars)
    v_idx = {v: i for i, v in enumerate(matrix_vars)}

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "danqing_mantel_div",
        [pal["down_highlight"], "#FFFFFF", pal["up_highlight"]],
    )
    norm = mcolors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(118.0, 86.0)
    else:
        default_size = (8.0, 6.0) if mode == "paper" else (10.0, 5.625)
    figsize = parse_aspect(cfg.get("aspect", {}).get(mode, ""), default_size)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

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
        left=0.06,
        right=0.83,
        bottom=0.08,
        top=min(top_margin - 0.04, 0.92 if (is_editorial and not eff_title) else (0.88 if mode == "paper" else 0.80)),
    )

    # Coordinate frame: x in [-2.8, n + 0.8], y in [-0.8, n + 1.0] (y inverted so row 0 at top)
    # Upper-right heatmap cells for i <= j
    corr_lookup: dict[tuple[int, int], tuple[float, float]] = {}
    for _, r in corr_df.iterrows():
        i = v_idx[str(r[c_src])]
        j = v_idx[str(r[c_tgt])]
        a, b = (i, j) if i <= j else (j, i)
        corr_lookup[(a, b)] = (float(r[c_r]), float(r[c_p]))

    for i in range(n):
        for j in range(i, n):
            # Cell background frame
            ax.add_patch(
                mpatches.Rectangle(
                    (j - 0.5, i - 0.5),
                    1.0,
                    1.0,
                    facecolor="#FFFFFF",
                    edgecolor=pal["neutral_bg"],
                    linewidth=0.45 if is_editorial else 0.6,
                    zorder=1,
                )
            )
            if i == j:
                ax.add_patch(
                    mpatches.Circle(
                        (j, i),
                        radius=0.14,
                        facecolor=spec["ink"],
                        edgecolor="#FFFFFF",
                        linewidth=0.8,
                        zorder=4,
                    )
                )
                continue
            rv, pv = corr_lookup.get((i, j), (0.0, 1.0))
            side = 0.25 + 0.65 * min(abs(rv), 1.0)
            ax.add_patch(
                mpatches.Rectangle(
                    (j - 0.5 * side, i - 0.5 * side),
                    side,
                    side,
                    facecolor=cmap(norm(np.clip(rv, -1.0, 1.0))),
                    edgecolor="none",
                    zorder=2,
                )
            )
            stars = p_to_stars(pv)
            if stars:
                scol = "#FFFFFF" if abs(rv) > 0.62 else spec["ink"]
                ax.text(j, i, stars, ha="center", va="center", fontsize=spec["annotation"], color=scol, zorder=3)

    # Top column labels & right row labels
    for i, v in enumerate(matrix_vars):
        ax.text(
            i,
            -0.75,
            wrap_label(v, max_chars=14, max_lines=1),
            ha="left",
            va="bottom",
            rotation=32,
            fontsize=spec["tick"],
            color=spec["ink"],
        )
        ax.text(
            n - 0.35,
            i,
            wrap_label(v, max_chars=18, max_lines=1),
            ha="left",
            va="center",
            fontsize=spec["tick"],
            color=spec["ink"],
        )

    # Lower-left focal nodes & quadratic Bezier arcs to diagonal (k, k)
    n_foc = max(len(focal_nodes), 1)
    y_nodes = np.linspace(max(1.0, n * 0.28), max(1.5, n - 0.8), n_foc)
    node_pos = {fn: (-2.1, float(y_nodes[idx])) for idx, fn in enumerate(focal_nodes)}

    for _, r in link_df.iterrows():
        src = str(r[c_src])
        tgt = str(r[c_tgt])
        if src not in node_pos or tgt not in v_idx:
            continue
        x0, y0 = node_pos[src]
        k = float(v_idx[tgt])
        x1, y1 = k - 0.35, k + 0.25
        rv = abs(float(r[c_r]))
        pv = float(r[c_p])
        if pv < 0.01:
            lcol = pal["up_highlight"]
        elif pv < 0.05:
            lcol = pal["down_highlight"] if is_editorial else pal["accent_1"]
        else:
            lcol = pal["neutral_bg"]
        lw = (0.65 + 2.1 * min(rv, 1.0)) if is_editorial else (0.8 + 2.8 * min(rv, 1.0))
        ctrl_x = 0.5 * (x0 + x1) - 0.35
        ctrl_y = max(y0, y1) + 0.55
        verts = [(x0, y0), (ctrl_x, ctrl_y), (x1, y1)]
        codes = [mpath.Path.MOVETO, mpath.Path.CURVE3, mpath.Path.CURVE3]
        patch = mpatches.PathPatch(
            mpath.Path(verts, codes),
            facecolor="none",
            edgecolor=lcol,
            linewidth=lw,
            alpha=0.86 if pv < 0.05 else 0.50,
            zorder=3,
        )
        ax.add_patch(patch)

    for fn, (nx, ny) in node_pos.items():
        ax.scatter(
            [nx],
            [ny],
            s=(38 if is_editorial else 60) if mode == "paper" else 90,
            color=pal["down_highlight"],
            edgecolors=spec["ink"],
            linewidths=0.55 if is_editorial else 0.7,
            zorder=5,
        )
        ax.text(
            nx - 0.22,
            ny,
            wrap_label(fn, max_chars=16, max_lines=2),
            ha="right",
            va="center",
            fontsize=spec["annotation"],
            fontweight="normal" if (mode == "paper" and is_editorial) else "bold",
            color=spec["ink"],
            zorder=6,
        )

    ax.set_xlim(-4.3, n + 2.0)
    ax.set_ylim(n + 0.3, -2.0)
    ax.axis("off")

    # Colorbar & Mantel significance legend
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.86, 0.45, 0.024, 0.34])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("Spearman r", fontsize=spec["legend"], fontweight="normal" if mode == "paper" else "bold")
    cb.ax.tick_params(labelsize=spec["tick"])
    cb.outline.set_linewidth(0.45 if is_editorial else 0.6)

    leg_handles = [
        plt.Line2D([0], [0], color=pal["up_highlight"], lw=2.0 if is_editorial else 2.4, label="Mantel P < 0.01"),
        plt.Line2D([0], [0], color=pal["down_highlight"] if is_editorial else pal["accent_1"], lw=1.4 if is_editorial else 1.8, label="Mantel P < 0.05"),
        plt.Line2D([0], [0], color=pal["neutral_bg"], lw=0.9 if is_editorial else 1.1, label="Mantel NS"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="lower right",
        bbox_to_anchor=(0.98, 0.08),
        fontsize=spec["legend"],
        frameon=False,
    )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="mantel_network_heatmap",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"record_type": c_type, "source": c_src, "target": c_tgt, "r_value": c_r, "pval": c_p},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "neutral_bg"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_matrix_vars": n, "n_focal_nodes": len(focal_nodes), "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "mantel_network_heatmap",
        "Upper-right correlation heatmap linked to lower-left focal nodes via Bezier Mantel arcs.",
    )
    ns = parser.parse_args()
    render_mantel_network_heatmap(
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
