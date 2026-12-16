#!/usr/bin/env python3
"""Danqing P1-CNS Flagship Recipe: Cell-Cell Communication / L-R Chord Diagram (`cellchat_chord_circos`).

Nature / Cell single-cell & spatial TME signaling plate (CellChat / COMMOT / LIANA / NicheNet):
  L1: Outer proportional circular lineage sector arcs with inter-sector gaps & upright tangential labels
  L2: Inner quadratic Bezier ribbons connecting sender -> receiver with width proportional to interaction weight
      and slight target-end radial inset to indicate signaling direction
  L3: Right-side concise top signaling-pair summary table/legend.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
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


def _arc_points(r: float, t0: float, t1: float, n: int = 24) -> list[tuple[float, float]]:
    ts = np.linspace(t0, t1, max(n, 4))
    return [(float(r * np.cos(t)), float(r * np.sin(t))) for t in ts]


def _make_chord_patch(
    r_src: float,
    r_dst: float,
    a0: float,
    a1: float,
    b0: float,
    b1: float,
    color: str,
    alpha: float = 0.54,
) -> mpatches.PathPatch:
    p_a = _arc_points(r_src, a0, a1, n=14)
    # Directional pointed chevron on receiver end visually marks sender -> receiver polarity
    b_mid = 0.5 * (b0 + b1)
    r_tip = r_src - 0.004
    p_b0 = (r_dst * np.cos(b0), r_dst * np.sin(b0))
    p_btip = (r_tip * np.cos(b_mid), r_tip * np.sin(b_mid))
    p_b1 = (r_dst * np.cos(b1), r_dst * np.sin(b1))
    verts: list[tuple[float, float]] = [p_a[0]]
    codes: list[int] = [mpath.Path.MOVETO]
    for pt in p_a[1:]:
        verts.append(pt)
        codes.append(mpath.Path.LINETO)
    # Bezier curve through origin (0, 0) from end of source arc to pointed receiver tip
    verts.extend([(0.0, 0.0), p_b0, p_btip, p_b1])
    codes.extend([mpath.Path.CURVE3, mpath.Path.CURVE3, mpath.Path.LINETO, mpath.Path.LINETO])
    verts.extend([(0.0, 0.0), p_a[0]])
    codes.extend([mpath.Path.CURVE3, mpath.Path.CURVE3])
    verts.append(p_a[0])
    codes.append(mpath.Path.CLOSEPOLY)
    return mpatches.PathPatch(
        mpath.Path(verts, codes),
        facecolor=color,
        edgecolor=color,
        linewidth=0.35,
        alpha=alpha,
        zorder=2,
    )


def render_cellchat_chord_circos(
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

    c_src = resolve_column(df, cfg, "source", ["source", "sender", "from_cell", "ligand_cell"])
    c_dst = resolve_column(df, cfg, "target", ["target", "receiver", "to_cell", "receptor_cell"])
    c_w = resolve_column(df, cfg, "weight", ["weight", "prob", "strength", "score", "n_interactions"])
    c_path = resolve_column(df, cfg, "pathway", ["pathway", "lr_pair", "signaling"], required=False)

    work = df.dropna(subset=[c_src, c_dst, c_w]).copy()
    work[c_w] = pd.to_numeric(work[c_w], errors="coerce").fillna(0.0).clip(lower=0.0)
    work = work[work[c_w] > 0.0].reset_index(drop=True)

    # Aggregate directed source -> target weights
    agg_cols = {c_w: "sum"}
    if c_path:
        top_pw = work.sort_values(c_w, ascending=False).groupby([c_src, c_dst])[c_path].first()
    else:
        top_pw = None
    edges = work.groupby([c_src, c_dst], as_index=False)[c_w].sum().sort_values(c_w, ascending=False).reset_index(drop=True)
    max_edges = int(cfg.get("max_edges", 28))
    if len(edges) > max_edges:
        edges = edges.head(max_edges).reset_index(drop=True)

    nodes = list(dict.fromkeys(edges[c_src].astype(str).tolist() + edges[c_dst].astype(str).tolist()))
    n_nodes = max(len(nodes), 1)
    # Total flux (out + in) per node determines sector arc angle
    flux = {nd: 0.0 for nd in nodes}
    for _, r in edges.iterrows():
        s, t, w = str(r[c_src]), str(r[c_dst]), float(r[c_w])
        flux[s] += w
        flux[t] += w
    nodes = sorted(nodes, key=lambda nd: flux[nd], reverse=True)
    tot_flux = max(sum(flux.values()), 1e-9)

    qual_editorial = [
        "#3B719F", "#C83E37", "#2E8B7A", "#D48A2C", "#7A5699", "#C26685",
        "#5E8C4A", "#A86442", "#4A7B9D", "#64748B",
    ]
    node_col = {nd: (qual_editorial[i % len(qual_editorial)] if is_editorial else cycle[i % len(cycle)]) for i, nd in enumerate(nodes)}

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(136.0, 96.0)
    else:
        default_size = (7.8, 5.6) if mode == "paper" else (10.0, 5.625)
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

    ax = fig.add_axes([0.02, 0.05, 0.56, min(top_margin - 0.08, 0.86 if not eff_title else 0.78)])
    ax_leg = fig.add_axes([0.60, 0.08, 0.38, min(top_margin - 0.14, 0.78)])
    ax_leg.axis("off")

    gap_rad = np.deg2rad(5.5 if n_nodes <= 8 else 3.5)
    avail_rad = max(2.0 * np.pi - n_nodes * gap_rad, np.pi)
    r_outer = 1.00
    r_inner = 0.87
    r_src = 0.855
    r_dst = 0.805  # slight inward gap on receiver side visually marks direction

    # Compute angular span for each node
    spans: dict[str, tuple[float, float]] = {}
    cur = np.pi / 2.0
    for nd in nodes:
        ang = avail_rad * (flux[nd] / tot_flux)
        spans[nd] = (cur, cur + ang)
        cur += ang + gap_rad

    # Draw outer sector arcs & upright labels
    for nd in nodes:
        t0, t1 = spans[nd]
        p_out = _arc_points(r_outer, t0, t1, n=28)
        p_in = list(reversed(_arc_points(r_inner, t0, t1, n=28)))
        poly = mpatches.Polygon(p_out + p_in, closed=True, facecolor=node_col[nd], edgecolor="#FFFFFF", linewidth=0.7, zorder=4)
        ax.add_patch(poly)

        tm = 0.5 * (t0 + t1)
        deg = float(np.degrees(tm) % 360.0)
        lx, ly = 1.07 * np.cos(tm), 1.07 * np.sin(tm)
        if 90.0 < deg < 270.0:
            rot = deg - 180.0
            ha = "right"
        else:
            rot = deg
            ha = "left"
        ax.text(
            lx,
            ly,
            wrap_label(nd, max_chars=14, max_lines=1),
            rotation=rot,
            rotation_mode="anchor",
            ha=ha,
            va="center",
            fontsize=max(7.0, spec["tick"]),
            color=spec["ink"],
            zorder=6,
        )

    # Track consumed angle along each sector for outgoing & incoming chords
    cursor_ang = {nd: spans[nd][0] for nd in nodes}
    # Draw weaker chords first, strongest on top
    for _, r in edges.iloc[::-1].iterrows():
        s, t, w = str(r[c_src]), str(r[c_dst]), float(r[c_w])
        da = avail_rad * (w / tot_flux)
        a0 = cursor_ang[s]
        a1 = a0 + da
        cursor_ang[s] = a1
        if s == t:
            b0, b1 = a0, a1
        else:
            b0 = cursor_ang[t]
            b1 = b0 + da
            cursor_ang[t] = b1
        ax.add_patch(_make_chord_patch(r_src, r_dst, a0, a1, b0, b1, node_col[s], alpha=0.50 if is_editorial else 0.56))

    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(-1.42, 1.42)
    ax.set_aspect("equal")
    ax.axis("off")

    # Right-side top directed signaling summary (clean, zero overlap)
    ax_leg.set_xlim(0.0, 1.0)
    ax_leg.set_ylim(0.0, 1.0)
    ax_leg.text(0.0, 0.96, humanize_label(cfg.get("legend_title", "Top signaling axes")), fontsize=max(7.2, spec["axis_title"]), fontweight="normal" if is_editorial else "bold", color=spec["ink"], va="top")
    ax_leg.text(0.0, 0.89, "Color = sender · pointed tip = receiver", fontsize=max(7.0, spec["annotation"] - 0.2), color=pal["secondary_axis"], va="top")
    top_n = min(len(edges), 7)
    for idx in range(top_n):
        row = edges.iloc[idx]
        s, t, w = str(row[c_src]), str(row[c_dst]), float(row[c_w])
        pw = f" [{top_pw.loc[(s, t)]}]" if (top_pw is not None and (s, t) in top_pw.index) else ""
        y_pos = 0.78 - idx * 0.105
        # Dual-swatch sender -> receiver glyph unambiguously encodes both endpoints
        ax_leg.add_patch(mpatches.Rectangle((0.0, y_pos - 0.025), 0.045, 0.050, facecolor=node_col[s], edgecolor="none"))
        ax_leg.annotate(
            "",
            xy=(0.088, y_pos),
            xytext=(0.050, y_pos),
            arrowprops={"arrowstyle": "->", "color": pal["secondary_axis"], "lw": 0.75, "shrinkA": 0, "shrinkB": 0},
        )
        ax_leg.add_patch(mpatches.Rectangle((0.092, y_pos - 0.025), 0.045, 0.050, facecolor=node_col[t], edgecolor="none"))
        lbl_str = wrap_label(f"{s} -> {t}{pw}", max_chars=36, max_lines=1)
        ax_leg.text(0.16, y_pos, f"{lbl_str} ({w:.2g})", fontsize=max(7.0, spec["annotation"]), color=spec["ink"], va="center", ha="left")

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="cellchat_chord_circos",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"source": c_src, "target": c_dst, "weight": c_w, "pathway": c_path},
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2", "accent_3"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"n_nodes": n_nodes, "n_edges": len(edges), "profile": profile, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "cellchat_chord_circos",
        "Directional CellChat/COMMOT ligand-receptor chord diagram with proportional outer sectors and Bezier ribbons.",
    )
    ns = parser.parse_args()
    render_cellchat_chord_circos(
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
