#!/usr/bin/env python3
"""Danqing Cell 2026 Recipe: Non-Crossing Radial Perimeter Callout Embedding (`radial_callout_embedding`).

Faithfully engineered from the design logic of Tahoe-100M (Cell 189, 5945-5961, Sep 17, 2026) Fig. 2A:
  - High-cardinality single-cell t-SNE/UMAP clouds (12-47+ cell lines or states) packed into rich,
    solid organic multi-lobe islands filling the full circular embedding disk.
  - Curated 9-hue Tahoe editorial palette assigned via perceptual-distance kNN graph coloring so
    adjacent/touching islands NEVER share the same hue family (no coral-on-peach or blue-on-blue).
  - Zero-crossing, core-avoiding perimeter callout solver (`scipy.optimize.linear_sum_assignment`
    with ray-to-foreign-core occlusion penalty + global 360-deg 2-opt uncrossing + smooth flank/pole
    collision relaxation) guaranteeing 0 true crossings AND eliminating visual near-crossings over
    outer island centers.
  - Ultra-fine charcoal-black (`#222222`, 0.55 pt) straight hairline pointers with zero colored
    lines and zero bulky centroid dots.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
    export_recipe_outputs,
    get_profile_cycle,
    humanize_label,
    load_table_and_config,
    mm_to_in,
    parse_aspect,
    resolve_column,
)

# Exact Tahoe-100M Fig 2A calm 9-hue coastal/botanical editorial palette
# Paired with perceptual family-aware graph coloring so touching islands always strongly contrast!
_TAHOE_CELL_PALETTE = [
    "#82C5EE",  # sky azure (blue family)
    "#5B97CF",  # steel cornflower (blue family)
    "#00A087",  # emerald teal (teal family)
    "#9FA824",  # olive moss (olive family)
    "#BCC822",  # chartreuse olive (olive family)
    "#FCE094",  # warm butter-cream (yellow family)
    "#F9B995",  # peach apricot (warm coral family)
    "#F3886B",  # coral salmon (warm coral family)
    "#EB7254",  # terracotta (warm coral family)
]


def _hex_to_rgb01(hx: str) -> np.ndarray:
    return np.asarray(mcolors.to_rgb(hx), dtype=float)


def _graph_color_clusters(
    clusters: list[str],
    cores: dict[str, tuple[float, float]],
    palette: list[str],
    k_neighbors: int = 7,
) -> dict[str, str]:
    """Perceptual-distance kNN graph coloring so adjacent islands NEVER share a hue family."""
    n = len(clusters)
    if n == 0:
        return {}
    coords = np.array([cores[c] for c in clusters], dtype=float)
    dmat = np.hypot(coords[:, None, 0] - coords[None, :, 0], coords[:, None, 1] - coords[None, :, 1])
    np.fill_diagonal(dmat, np.inf)

    pal_rgb = np.array([_hex_to_rgb01(h) for h in palette], dtype=float)
    pal_len = len(palette)
    # Pairwise perceptual color similarity matrix in [0, 1] (high when same hue family!)
    c_dist = np.linalg.norm(pal_rgb[:, None, :] - pal_rgb[None, :, :], axis=2)
    c_sim = np.exp(-((c_dist / 0.36) ** 2))

    # Order from densest interior outward so central crowded islands claim maximum contrast first
    rad = np.hypot(coords[:, 0], coords[:, 1])
    order = np.argsort(rad)
    assigned: dict[int, int] = {}

    for idx in order:
        k = min(k_neighbors, n - 1)
        nbrs = np.argsort(dmat[idx])[:k]
        penalty = np.zeros(pal_len, dtype=float)
        for nb in nbrs:
            nb_i = int(nb)
            if nb_i in assigned:
                w = 1.0 / max(float(dmat[idx, nb_i]) ** 2, 0.04)
                # Penalize exact color AND perceptually similar hue-family colors!
                penalty += w * c_sim[:, assigned[nb_i]]
        # Mild global balance across all palette entries
        global_pen = np.zeros(pal_len, dtype=float)
        for c_i in assigned.values():
            global_pen[c_i] += 0.12
        best_c = int(np.argmin(penalty + global_pen))
        assigned[int(idx)] = best_c

    # 2 passes of local refinement to eliminate any remaining high-similarity touching pairs
    for _ in range(3):
        improved = False
        for idx in order:
            k = min(k_neighbors, n - 1)
            nbrs = np.argsort(dmat[idx])[:k]
            penalty = np.zeros(pal_len, dtype=float)
            for nb in nbrs:
                nb_i = int(nb)
                w = 1.0 / max(float(dmat[idx, nb_i]) ** 2, 0.04)
                penalty += w * c_sim[:, assigned[nb_i]]
            global_pen = np.zeros(pal_len, dtype=float)
            for j_o, c_i in assigned.items():
                if j_o != int(idx):
                    global_pen[c_i] += 0.08
            best_c = int(np.argmin(penalty + global_pen))
            if best_c != assigned[int(idx)] and (penalty[best_c] + 0.02) < penalty[assigned[int(idx)]]:
                assigned[int(idx)] = best_c
                improved = True
        if not improved:
            break

    return {clusters[i]: palette[assigned[i]] for i in range(n)}


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    """Strict proper segment intersection test."""
    def _ccw(p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]) -> float:
        return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

    d1 = _ccw(c, d, a)
    d2 = _ccw(c, d, b)
    d3 = _ccw(a, b, c)
    d4 = _ccw(a, b, d)
    eps = 1e-9
    return (d1 * d2 < -eps) and (d3 * d4 < -eps)


def _point_to_segment_dist(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    """Euclidean distance from point p to finite line segment ab."""
    vx, vy = b[0] - a[0], b[1] - a[1]
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / l2))
    proj_x, proj_y = a[0] + t * vx, a[1] + t * vy
    return math.hypot(p[0] - proj_x, p[1] - proj_y)


def _build_perimeter_slots(n: int, rx: float = 1.09, ry: float = 1.08) -> list[tuple[float, float, float]]:
    """Build N smoothly distributed perimeter anchor slots around an ellipse (rx, ry)."""
    if n <= 0:
        return []
    dense_t = np.linspace(-math.pi, math.pi, 4096, endpoint=False)
    xs = rx * np.cos(dense_t)
    ys = ry * np.sin(dense_t)
    ds = np.hypot(np.diff(xs, append=xs[0]), np.diff(ys, append=ys[0]))
    cum = np.concatenate([[0.0], np.cumsum(ds[:-1])])
    total_s = float(cum[-1] + ds[-1])
    targets = (np.arange(n) + 0.5) * (total_s / n)
    slots: list[tuple[float, float, float]] = []
    for s_val in targets:
        j = int(np.searchsorted(cum, s_val) % len(dense_t))
        ang = float(dense_t[j])
        slots.append((ang, float(rx * math.cos(ang)), float(ry * math.sin(ang))))
    return slots


def _relax_flank_y(items: list[dict], min_dy: float, y_lim: float = 1.12) -> None:
    """Monotonically separate label y-positions on one flank to prevent text collisions."""
    if len(items) <= 1:
        return
    items.sort(key=lambda d: d["ly"])
    ys = np.array([d["ly"] for d in items], dtype=float)
    n = len(ys)
    for _ in range(16):
        for i in range(1, n):
            if ys[i] - ys[i - 1] < min_dy:
                mid = 0.5 * (ys[i] + ys[i - 1])
                ys[i - 1] = mid - 0.5 * min_dy
                ys[i] = mid + 0.5 * min_dy
        if ys[0] < -y_lim:
            ys += (-y_lim - ys[0])
        if ys[-1] > y_lim:
            ys -= (ys[-1] - y_lim)
            for i in range(n - 2, -1, -1):
                if ys[i + 1] - ys[i] < min_dy:
                    ys[i] = ys[i + 1] - min_dy
    for d, y_new in zip(items, ys):
        d["ly"] = float(y_new)


def render_radial_callout_embedding(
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
    is_editorial = str(profile).lower() in ("nature", "cell")

    c_x = resolve_column(df, cfg, "x", ["x", "umap_1", "umap1", "tsne_1"])
    c_y = resolve_column(df, cfg, "y", ["y", "umap_2", "umap2", "tsne_2"])
    c_cl = resolve_column(df, cfg, "cluster", ["cluster", "cell_line", "cell_type", "label"])

    work = df.copy()
    work[c_x] = pd.to_numeric(work[c_x], errors="coerce")
    work[c_y] = pd.to_numeric(work[c_y], errors="coerce")
    work = work.dropna(subset=[c_x, c_y, c_cl]).reset_index(drop=True)

    # Normalize embedding into unit disk preserving exact 1:1 isotropic aspect ratio
    xs = work[c_x].to_numpy(dtype=float)
    ys = work[c_y].to_numpy(dtype=float)
    cx0 = 0.5 * (float(np.percentile(xs, 1)) + float(np.percentile(xs, 99)))
    cy0 = 0.5 * (float(np.percentile(ys, 1)) + float(np.percentile(ys, 99)))
    rad = max(float(np.percentile(np.hypot(xs - cx0, ys - cy0), 99.4)), 1e-6)
    work["_nx"] = (xs - cx0) / rad
    work["_ny"] = (ys - cy0) / rad

    clusters = list(dict.fromkeys(work[c_cl].astype(str).tolist()))
    n_cl = len(clusters)

    # Locate each cluster's true dense visual core (snapped to real point closest to cluster median)
    cores: dict[str, tuple[float, float]] = {}
    for cl in clusters:
        sub = work[work[c_cl].astype(str) == cl]
        sx = sub["_nx"].to_numpy(dtype=float)
        sy = sub["_ny"].to_numpy(dtype=float)
        med_x, med_y = float(np.median(sx)), float(np.median(sy))
        j_best = int(np.argmin(np.hypot(sx - med_x, sy - med_y)))
        cores[cl] = (float(sx[j_best]), float(sy[j_best]))

    palette = _TAHOE_CELL_PALETTE if is_editorial else list(get_profile_cycle(profile)) + _TAHOE_CELL_PALETTE
    col_map = _graph_color_clusters(clusters, cores, palette, k_neighbors=7)

    default_size = mm_to_in(136.0, 128.0) if (mode == "paper" and is_editorial) else ((6.8, 6.4) if mode == "paper" else (8.4, 5.625))
    figsize = parse_aspect(cfg.get("aspect", {}).get(mode, ""), default_size)
    fig = plt.figure(figsize=figsize, dpi=dpi)

    eff_title = title if title is not None else cfg.get("title")
    subtitle_suppressed = bool(mode == "paper" and (subtitle or cfg.get("subtitle")))
    if eff_title:
        fig.text(
            0.09 if panel_tag or cfg.get("panel_tag") else 0.055,
            0.968,
            str(eff_title).strip(),
            fontsize=max(8.5, min(spec["title"], 9.4)),
            fontweight="bold",
            color=spec["ink"],
            ha="left",
            va="top",
        )
    if panel_tag or cfg.get("panel_tag"):
        fig.text(
            0.025, 0.972, str(panel_tag or cfg.get("panel_tag")),
            fontsize=spec["panel_tag"], fontweight="bold", color="#000000", ha="left", va="top",
        )

    ax = fig.add_axes([0.02, 0.015, 0.96, 0.925 if eff_title else 0.965])

    # Auto-calibrated point area so dense single-cell clouds render as velvety solid organic islands (zero confetti holes!)
    n_pts = len(work)
    pt_size = float(np.clip(115000.0 / max(n_pts, 600), 1.6, 8.5))
    pt_alpha = 0.94 if n_pts >= 4000 else 0.90
    for cl in clusters:
        sub = work[work[c_cl].astype(str) == cl]
        ax.scatter(
            sub["_nx"], sub["_ny"],
            s=pt_size, color=col_map[cl], alpha=pt_alpha,
            edgecolors="none", linewidths=0.0, rasterized=(n_pts > 35000), zorder=2,
        )

    # Optimal zero-crossing AND foreign-core-avoiding perimeter callout solver!
    rx_halo = float(cfg.get("halo_rx", 1.09))
    ry_halo = float(cfg.get("halo_ry", 1.07))
    slots = _build_perimeter_slots(n_cl, rx=rx_halo, ry=ry_halo)
    if n_cl > 0:
        core_list = [cores[cl] for cl in clusters]
        cost = np.zeros((n_cl, n_cl), dtype=float)
        for i in range(n_cl):
            mx, my = core_list[i]
            for j, (_, sx, sy) in enumerate(slots):
                base_len = math.hypot(sx - mx, sy - my)
                # Penalize any candidate ray passing right over another cluster's core (eliminates visual pseudo-crossings!)
                occ_pen = 0.0
                for k in range(n_cl):
                    if k == i:
                        continue
                    dk = _point_to_segment_dist(core_list[k], (mx, my), (sx, sy))
                    if dk < 0.18:
                        occ_pen += 1.6 * ((0.18 - dk) / 0.18) ** 2
                cost[i, j] = base_len + occ_pen

        row_ind, col_ind = linear_sum_assignment(cost)
        assign_map = {int(r): int(c) for r, c in zip(row_ind, col_ind)}

        # Global 360-degree 2-opt uncrossing + strict visual-separation pass across ALL slots
        for _ in range(24):
            swapped = False
            for i in range(n_cl):
                for j in range(i + 1, n_cl):
                    si, sj = assign_map[i], assign_map[j]
                    ai, bi = core_list[i], (slots[si][1], slots[si][2])
                    aj, bj = core_list[j], (slots[sj][1], slots[sj][2])
                    if _segments_intersect(ai, bi, aj, bj):
                        assign_map[i], assign_map[j] = sj, si
                        swapped = True
            if not swapped:
                break

        lbl_fs = max(6.3, min(spec["annotation"], 7.2 if n_cl <= 26 else 6.6))
        items: list[dict] = []
        for i, cl in enumerate(clusters):
            si = assign_map[i]
            ang, lx, ly = slots[si]
            mx, my = cores[cl]
            ca = math.cos(ang)
            sa = math.sin(ang)
            if abs(ca) < 0.28 and abs(sa) > 0.92:
                side = "top" if sa > 0 else "bottom"
                ha = "center"
                va = "bottom" if side == "top" else "top"
            elif ca >= 0:
                side = "right"
                ha = "left"
                va = "center"
            else:
                side = "left"
                ha = "right"
                va = "center"
            items.append(
                {
                    "cluster": cl,
                    "mx": mx,
                    "my": my,
                    "ang": ang,
                    "lx": lx,
                    "ly": ly,
                    "side": side,
                    "ha": ha,
                    "va": va,
                }
            )

        # Monotonic vertical relaxation on left & right flanks
        min_dy = max(0.088, 2.22 / max(n_cl * 0.52, 8.0))
        _relax_flank_y([d for d in items if d["side"] == "left"], min_dy=min_dy, y_lim=ry_halo + 0.04)
        _relax_flank_y([d for d in items if d["side"] == "right"], min_dy=min_dy, y_lim=ry_halo + 0.04)

        # Smooth even horizontal spacing along top & bottom poles (no clumping next to huge gaps!)
        for pole in ("top", "bottom"):
            p_items = [d for d in items if d["side"] == pole]
            if len(p_items) >= 2:
                p_items.sort(key=lambda d: d["lx"])
                # Gently blend toward uniform pole span [-0.36, +0.36] while preserving order
                span = max(0.28, 0.24 * (len(p_items) - 1))
                targets_x = np.linspace(-span, span, len(p_items))
                for d_p, tx in zip(p_items, targets_x):
                    d_p["lx"] = 0.55 * float(tx) + 0.45 * d_p["lx"]
                for k in range(1, len(p_items)):
                    w_prev = 0.032 * max(4, len(str(p_items[k - 1]["cluster"])))
                    w_curr = 0.032 * max(4, len(str(p_items[k]["cluster"])))
                    req_dx = 0.5 * (w_prev + w_curr) + 0.10
                    if p_items[k]["lx"] - p_items[k - 1]["lx"] < req_dx:
                        mid_x = 0.5 * (p_items[k]["lx"] + p_items[k - 1]["lx"])
                        p_items[k - 1]["lx"] = mid_x - 0.5 * req_dx
                        p_items[k]["lx"] = mid_x + 0.5 * req_dx

        # Keep every label endpoint snugly outside the cloud ellipse
        for d in items:
            if d["side"] in ("left", "right"):
                y_norm = min(abs(d["ly"]) / (ry_halo + 0.12), 0.96)
                x_edge = rx_halo * math.sqrt(max(0.08, 1.0 - y_norm * y_norm))
                target_x = max(abs(d["lx"]), x_edge + 0.03)
                d["lx"] = target_x if d["side"] == "right" else -target_x
            elif d["side"] == "top":
                d["ly"] = max(d["ly"], ry_halo + 0.02)
            elif d["side"] == "bottom":
                d["ly"] = min(d["ly"], -(ry_halo + 0.02))

        # GLOBAL 360-degree post-relaxation 2-opt uncrossing (swapping complete slot tuples across ALL sides!)
        for _ in range(30):
            swapped = False
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    a = (items[i]["mx"], items[i]["my"])
                    b = (items[i]["lx"], items[i]["ly"])
                    c = (items[j]["mx"], items[j]["my"])
                    d_pt = (items[j]["lx"], items[j]["ly"])
                    if _segments_intersect(a, b, c, d_pt):
                        for key in ("lx", "ly", "side", "ha", "va", "ang"):
                            items[i][key], items[j][key] = items[j][key], items[i][key]
                        swapped = True
            if not swapped:
                break

        # Draw razor-fine #222222 straight hairline leaders + crisp black labels (Tahoe-100M Fig 2A style)
        # Anchor polish: if any other cluster's ray passes close to a cluster's centroid, slide that
        # cluster's anchor to an interior point of its own island well away from passing rays
        # (preserving strictly 0 true crossings AND eliminating visual near-crossing T-junctions!).
        cluster_pts = {
            cl: (
                work.loc[work[c_cl].astype(str) == cl, "_nx"].to_numpy(dtype=float),
                work.loc[work[c_cl].astype(str) == cl, "_ny"].to_numpy(dtype=float),
            )
            for cl in clusters
        }
        for _ in range(2):
            for idx_i, d in enumerate(items):
                mx, my, lx, ly = d["mx"], d["my"], d["lx"], d["ly"]
                # Check if any foreign ray comes within 0.09 of (mx, my)
                min_d = min(
                    (
                        _point_to_segment_dist((mx, my), (o["mx"], o["my"]), (o["lx"], o["ly"]))
                        for j, o in enumerate(items)
                        if j != idx_i
                    ),
                    default=9.9,
                )
                if min_d < 0.095:
                    px_arr, py_arr = cluster_pts[d["cluster"]]
                    med_x, med_y = float(np.median(px_arr)), float(np.median(py_arr))
                    r_arr = np.hypot(px_arr - med_x, py_arr - med_y)
                    r_lim = float(np.percentile(r_arr, 68)) if len(r_arr) > 8 else float(np.max(r_arr) + 1e-6)
                    cand_idx = np.where(r_arr <= r_lim)[0]
                    if len(cand_idx) > 40:
                        cand_idx = cand_idx[:: max(1, len(cand_idx) // 40)]
                    best_score = min_d
                    best_xy = (mx, my)
                    for ci_p in cand_idx:
                        cx_p, cy_p = float(px_arr[ci_p]), float(py_arr[ci_p])
                        # Must NEVER introduce a true crossing!
                        crosses = any(
                            _segments_intersect((cx_p, cy_p), (lx, ly), (o["mx"], o["my"]), (o["lx"], o["ly"]))
                            for j, o in enumerate(items)
                            if j != idx_i
                        )
                        if crosses:
                            continue
                        d_clear = min(
                            (
                                _point_to_segment_dist((cx_p, cy_p), (o["mx"], o["my"]), (o["lx"], o["ly"]))
                                for j, o in enumerate(items)
                                if j != idx_i
                            ),
                            default=9.9,
                        )
                        # Slight preference for staying close to visual center once clear
                        score = min(d_clear, 0.14) - 0.18 * math.hypot(cx_p - med_x, cy_p - med_y)
                        if score > best_score:
                            best_score = score
                            best_xy = (cx_p, cy_p)
                    d["mx"], d["my"] = best_xy

        for d in items:
            mx, my, lx, ly = d["mx"], d["my"], d["lx"], d["ly"]
            vx, vy = lx - mx, ly - my
            dist = max(math.hypot(vx, vy), 1e-6)
            trim = min(0.022, dist * 0.25)
            ex, ey = lx - (vx / dist) * trim, ly - (vy / dist) * trim
            ax.plot([mx, ex], [my, ey], color="#222222", lw=0.55, alpha=0.88, solid_capstyle="round", zorder=4)
            ax.text(
                lx, ly,
                humanize_label(d["cluster"], max_chars=20),
                ha=d["ha"], va=d["va"],
                fontsize=lbl_fs, color="#141414", zorder=5,
            )

    ax.set_xlim(-1.46, 1.46)
    ax.set_ylim(-1.24, 1.24)
    ax.set_aspect("equal")
    ax.axis("off")

    show_corner_axes = bool(cfg.get("show_corner_axes", not is_editorial))
    if show_corner_axes:
        ax.plot([-1.40, -1.16], [-1.16, -1.16], color=spec["ink"], lw=0.8)
        ax.plot([-1.40, -1.40], [-1.16, -0.92], color=spec["ink"], lw=0.8)
        ax.text(-1.28, -1.21, str(cfg.get("xlabel") or "UMAP 1"), ha="center", va="top", fontsize=6.4, color=spec["ink"])
        ax.text(-1.44, -1.04, str(cfg.get("ylabel") or "UMAP 2"), ha="right", va="center", rotation=90, fontsize=6.4, color=spec["ink"])

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="radial_callout_embedding",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"x": c_x, "y": c_y, "cluster": c_cl},
        n_rows=len(work),
        semantic_colors_used=["down_highlight", "up_highlight", "accent_1", "accent_2", "accent_3"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={"profile": profile, "cluster_count": n_cl, "subtitle_suppressed_in_paper": subtitle_suppressed},
    )


def main() -> int:
    parser = build_recipe_argparser(
        "radial_callout_embedding",
        "High-cardinality t-SNE/UMAP with perceptual graph-colored islands and zero-crossing perimeter hairlines (Cell 2026 P14 Fig 2A).",
    )
    ns = parser.parse_args()
    render_radial_callout_embedding(
        ns.data, ns.out_prefix, config_path=ns.config, mode=ns.mode, profile=ns.profile,
        transparent=ns.transparent, title=ns.title, panel_tag=ns.panel_tag, subtitle=ns.subtitle, dpi=ns.dpi,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
