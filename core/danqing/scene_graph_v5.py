"""Live Matplotlib Artist Tree -> `triad.scene_graph.v1` extractor (Danqing v5.0).

Introspects the real Matplotlib Figure/Axes/Artist tree right BEFORE saving PNG/PDF/SVG,
producing deterministic geometry, style, hatch, ScalarMappable, legend, row-center,
spine-clearance, and bound-fact metadata — replacing lossy post-hoc regex/pixel guessing.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .color_science import srgb_to_oklab

SCENE_GRAPH_SCHEMA = "triad.scene_graph.v1"


def _canon_sha256(obj: Mapping[str, Any], exclude_key: str = "scene_sha256") -> str:
    clone = {k: v for k, v in obj.items() if k != exclude_key}
    enc = json.dumps(clone, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(enc).hexdigest()


def _rgba_to_hex(color: Any) -> Tuple[str, float]:
    """Convert Matplotlib color spec to ('#RRGGBB' or 'NONE', alpha)."""
    try:
        from matplotlib.colors import to_rgba

        if color is None:
            return "NONE", 0.0
        if isinstance(color, str) and color.strip().lower() in ("", "none"):
            return "NONE", 0.0
        r, g, b, a = to_rgba(color)
        if float(a) <= 1e-4:
            return "NONE", 0.0
        return f"#{int(round(r * 255)):02X}{int(round(g * 255)):02X}{int(round(b * 255)):02X}", float(a)
    except (ValueError, TypeError):
        return "NONE", 0.0


def _first_color_hex(arr_or_color: Any) -> Tuple[str, float]:
    if arr_or_color is None:
        return "NONE", 0.0
    if isinstance(arr_or_color, str):
        return _rgba_to_hex(arr_or_color)
    try:
        arr = np.asarray(arr_or_color, dtype=float)
    except (ValueError, TypeError):
        return "NONE", 0.0
    if arr.size == 0:
        return "NONE", 0.0
    if arr.ndim == 2:
        row = arr[0]
    else:
        row = arr
    if row.size >= 4:
        r, g, b, a = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        if a <= 1e-4:
            return "NONE", 0.0
        return f"#{int(round(np.clip(r, 0, 1) * 255)):02X}{int(round(np.clip(g, 0, 1) * 255)):02X}{int(round(np.clip(b, 0, 1) * 255)):02X}", a
    if row.size >= 3:
        r, g, b = float(row[0]), float(row[1]), float(row[2])
        return f"#{int(round(np.clip(r, 0, 1) * 255)):02X}{int(round(np.clip(g, 0, 1) * 255)):02X}{int(round(np.clip(b, 0, 1) * 255)):02X}", 1.0
    return "NONE", 0.0


def _hex_to_rgb01(hx: str) -> np.ndarray:
    s = hx.strip().lstrip("#")
    return np.array([int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0], dtype=np.float64)


def _delta_e_oklab(hex_a: str, hex_b: str) -> float:
    """Perceptual OKLab Euclidean deltaE scaled to [0, 100]."""
    if hex_a == "NONE" or hex_b == "NONE":
        return 100.0 if hex_a != hex_b else 0.0
    la = srgb_to_oklab(_hex_to_rgb01(hex_a))
    lb = srgb_to_oklab(_hex_to_rgb01(hex_b))
    return float(100.0 * np.linalg.norm(la - lb))


def _is_chromatic_hex(hx: str) -> bool:
    if not hx or hx == "NONE" or len(hx) != 7:
        return False
    rgb = _hex_to_rgb01(hx)
    return float(rgb.max() - rgb.min()) >= 0.08


def _ensure_renderer(fig: Any) -> Any:
    try:
        canvas = fig.canvas
        if canvas is None or not hasattr(canvas, "get_renderer"):
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            canvas = FigureCanvasAgg(fig)
        canvas.draw()
        return canvas.get_renderer()
    except (RuntimeError, AttributeError, ValueError):
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        return canvas.get_renderer()


def _colorbar_lookup(fig: Any) -> Dict[int, str]:
    """Map `id(mappable)` -> colorbar extend string across all figure axes."""
    cb_map: Dict[int, str] = {}
    for ax_c in getattr(fig, "axes", ()):
        cb = getattr(ax_c, "_colorbar", None)
        if cb is not None:
            mapp = getattr(cb, "mappable", None)
            if mapp is not None:
                cb_map[id(mapp)] = str(getattr(cb, "extend", "neither") or "neither")
    return cb_map


def _artist_fact_ids(artist: Any) -> List[str]:
    out: List[str] = []
    f_single = getattr(artist, "_danqing_fact_id", None)
    if f_single:
        out.append(str(f_single).strip())
    f_multi = getattr(artist, "_danqing_fact_ids", None)
    if isinstance(f_multi, (list, tuple, set)):
        for x in f_multi:
            if str(x).strip():
                out.append(str(x).strip())
    gid = getattr(artist, "get_gid", lambda: None)()
    if isinstance(gid, str) and gid.startswith("fact:"):
        tok = gid[5:].strip()
        if tok:
            out.append(tok)
    return out


def _is_filled_marker(fc_hex: str, fc_alpha: float) -> bool:
    if fc_hex == "NONE" or fc_alpha <= 0.05:
        return False
    # Treat pure white interior on scatter markers as hollow
    rgb = _hex_to_rgb01(fc_hex)
    if float(rgb.min()) >= 0.97:
        return False
    return True


def _extract_marker_from_path_collection(coll: Any) -> str:
    mk = getattr(coll, "_danqing_marker", None)
    if mk:
        return str(mk)
    paths = coll.get_paths() if hasattr(coll, "get_paths") else []
    if paths:
        n_v = len(paths[0].vertices)
        if n_v >= 12:
            return "o"
        if n_v == 5:
            return "s"
        if n_v == 4:
            return "^"
    return "o"


def _extract_row_centers_for_ax(ax: Any, renderer: Any, px_to_pt: float) -> List[Dict[str, Any]]:
    """Measure rendered y-tick label centers vs actual plotted horizontal row centers."""
    row_centers: List[Dict[str, Any]] = []
    yticks = list(ax.get_yticks())
    ylabels = list(ax.get_yticklabels())
    if not yticks or not ylabels:
        return row_centers

    # Check if there are explicit plotted row positions (horizontal bars, scatter rows, or heatmap extent)
    data_y_positions: List[float] = []
    # 1. Explicit horizontal BarContainer patches (skip vertical bars whose heights happen to be <= 1.2!)
    try:
        from matplotlib.container import BarContainer
    except ImportError:
        BarContainer = tuple()  # type: ignore[assignment,misc]
    barh_ys: List[float] = []
    for cont in getattr(ax, "containers", ()):
        if BarContainer and isinstance(cont, BarContainer) and getattr(cont, "orientation", "") == "horizontal":
            for p in cont:
                try:
                    h = float(p.get_height())
                    yc = float(p.get_y()) + 0.5 * h
                    if math.isfinite(yc) and h > 0:
                        barh_ys.append(yc)
                except (TypeError, ValueError):
                    continue
    if barh_ys:
        data_y_positions = sorted({round(y, 6) for y in barh_ys})
    # 2. Heatmap / AxesImage rows (strictly categorical row-labeled heatmaps, NOT numeric pixel axes!)
    def _all_numeric_labels(lbls: Sequence[Any]) -> bool:
        vals_ok = 0
        for lb in lbls:
            t = str(lb.get_text() or "").strip().replace("\u2212", "-")
            if not t:
                continue
            try:
                float(t)
                vals_ok += 1
            except ValueError:
                return False
        return vals_ok > 0

    is_numeric_axis = _all_numeric_labels(ylabels)
    if not data_y_positions and ax.images and not is_numeric_axis:
        img = ax.images[0]
        arr = img.get_array()
        if arr is not None and getattr(arr, "ndim", 0) >= 2:
            n_rows = int(arr.shape[0])
            ext = img.get_extent()
            y0, y1 = float(ext[2]), float(ext[3])
            if n_rows == len(yticks) and n_rows > 0 and abs(y1 - y0) > 1e-6:
                lo_y, hi_y = min(y0, y1), max(y0, y1)
                step = (hi_y - lo_y) / n_rows
                data_y_positions = [lo_y + (i + 0.5) * step for i in range(n_rows)]
    # 3. Scatter / dot rows with discrete categorical y coords matching ytick count
    if (
        not data_y_positions
        and not is_numeric_axis
        and not any(BarContainer and isinstance(c, BarContainer) for c in getattr(ax, "containers", ()))
    ):
        from matplotlib.collections import PathCollection

        ys_sc: List[float] = []
        for col in ax.collections:
            if not isinstance(col, PathCollection):
                continue
            offs = col.get_offsets() if hasattr(col, "get_offsets") else np.empty((0, 2))
            if offs is not None and len(offs) > 0:
                ys_sc.extend(float(v) for v in offs[:, 1] if math.isfinite(float(v)))
        uniq_y = sorted({round(v, 5) for v in ys_sc})
        if 0 < len(uniq_y) == len(yticks):
            data_y_positions = uniq_y

    if not data_y_positions:
        return row_centers

    trans = ax.transData
    n_pairs = min(len(yticks), len(ylabels), len(data_y_positions))
    for i in range(n_pairs):
        t_obj = ylabels[i]
        t_str = str(t_obj.get_text() or "").strip()
        if not t_str:
            continue
        dy = float(data_y_positions[i])
        yt = float(yticks[i])
        # Compute rendered screen center of the tick label (including vertical offset / custom shift)
        _, disp_y_data = trans.transform((0.0, dy))
        try:
            bb = t_obj.get_window_extent(renderer=renderer)
            disp_y_lbl = 0.5 * (float(bb.y0) + float(bb.y1))
        except (RuntimeError, ValueError):
            _, disp_y_lbl = trans.transform((0.0, yt))
        data_y_pt = float(disp_y_data) * px_to_pt
        label_y_pt = float(disp_y_lbl) * px_to_pt
        drift_pt = label_y_pt - data_y_pt
        row_centers.append(
            {
                "row_index": i,
                "label": t_str,
                "data_y_center": round(dy, 4),
                "data_y_pt": round(data_y_pt, 3),
                "label_y_pt": round(label_y_pt, 3),
                "drift_pt": round(drift_pt, 3),
            }
        )
    return row_centers


def _extract_spine_clearances(ax: Any, renderer: Any, px_to_pt: float) -> List[Dict[str, Any]]:
    """Measure clearance in points between plotted markers and visible axes spines."""
    clearances: List[Dict[str, Any]] = []
    try:
        ax_bb = ax.get_window_extent(renderer=renderer)
    except (RuntimeError, ValueError):
        return clearances
    x0_pt, y0_pt = float(ax_bb.x0) * px_to_pt, float(ax_bb.y0) * px_to_pt
    x1_pt, y1_pt = float(ax_bb.x1) * px_to_pt, float(ax_bb.y1) * px_to_pt
    # Collect markers (x_pt, y_pt, r_pt, pt_idx)
    pts: List[Tuple[float, float, float, int]] = []
    trans = ax.transData
    idx_counter = 0
    from matplotlib.collections import PathCollection

    for col in ax.collections:
        if not isinstance(col, PathCollection):
            continue
        if not hasattr(col, "get_offsets"):
            continue
        col_tr = getattr(col, "get_offset_transform", lambda: None)()
        # Skip non-data coordinate overlays (e.g., scatter(..., transform=ax.transAxes))
        if col_tr is not None and col_tr is not ax.transData:
            continue
        offs = col.get_offsets()
        if offs is None or len(offs) == 0:
            continue
        sizes = col.get_sizes() if hasattr(col, "get_sizes") else np.array([36.0])
        for row_i, xy in enumerate(offs):
            x_d, y_d = float(xy[0]), float(xy[1])
            if not (math.isfinite(x_d) and math.isfinite(y_d)):
                continue
            xp, yp = trans.transform((x_d, y_d))
            s_val = float(sizes[row_i]) if len(sizes) > row_i else (float(sizes[0]) if len(sizes) else 36.0)
            r_pt = math.sqrt(max(s_val, 0.0) / math.pi) if s_val > 0 else 0.0
            # Note: Matplotlib scatter 's' is marker area in pt^2 -> radius = sqrt(s/pi) or ~sqrt(s)/2 for square
            r_pt = max(r_pt, 0.5 * math.sqrt(max(s_val, 0.0)) * 0.9)
            pts.append((float(xp) * px_to_pt, float(yp) * px_to_pt, r_pt, idx_counter))
            idx_counter += 1
    for ln in ax.lines:
        mk = str(ln.get_marker() or "None")
        if mk in ("None", "none", "", " "):
            continue
        ms = float(ln.get_markersize() or 0.0)
        if ms <= 0:
            continue
        r_pt = 0.5 * ms
        xd, yd = ln.get_xdata(), ln.get_ydata()
        for x_d, y_d in zip(xd, yd):
            try:
                xf, yf = float(x_d), float(y_d)
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(xf) and math.isfinite(yf)):
                continue
            xp, yp = trans.transform((xf, yf))
            pts.append((float(xp) * px_to_pt, float(yp) * px_to_pt, r_pt, idx_counter))
            idx_counter += 1

    if not pts:
        return clearances

    visible_spines = {side for side, sp in ax.spines.items() if sp.get_visible() and side in ("left", "right", "top", "bottom")}
    for side in ("left", "right", "top", "bottom"):
        if side not in visible_spines:
            continue
        worst_clear = float("inf")
        worst_r = 0.0
        worst_idx: Optional[int] = None
        for xp, yp, r_pt, pidx in pts:
            if side == "left":
                cl = xp - x0_pt
            elif side == "right":
                cl = x1_pt - xp
            elif side == "bottom":
                cl = yp - y0_pt
            else:
                cl = y1_pt - yp
            if cl < -2.0 * max(r_pt, 1.0):
                # Completely outside axes (handled by clipping gate)
                continue
            if cl < worst_clear:
                worst_clear = cl
                worst_r = r_pt
                worst_idx = pidx
        if worst_idx is not None and math.isfinite(worst_clear):
            bisected = worst_clear < 0.85 * worst_r
            clearances.append(
                {
                    "side": side,
                    "min_clearance_pt": round(worst_clear, 3),
                    "marker_radius_pt": round(worst_r, 3),
                    "bisected": bool(bisected),
                    "point_index": worst_idx,
                }
            )
    return clearances


def _extract_legend_style(handle: Any) -> Dict[str, Any]:
    """Normalize a Matplotlib Legend handle to `(marker, facecolor_hex, edgecolor_hex, hatch)`."""
    hatch = str(getattr(handle, "get_hatch", lambda: "")() or "").strip()
    marker = "patch"
    fc_hex, ec_hex = "NONE", "NONE"
    cls_name = handle.__class__.__name__
    if "Line2D" in cls_name:
        mk = str(handle.get_marker() or "None")
        marker = "line" if mk in ("None", "none", "", " ") else mk
        if marker == "line":
            fc_hex, _ = _rgba_to_hex(handle.get_color())
            ec_hex = fc_hex
        else:
            fc_hex, _ = _rgba_to_hex(handle.get_markerfacecolor())
            ec_hex, _ = _rgba_to_hex(handle.get_markeredgecolor())
    elif "PathCollection" in cls_name:
        marker = _extract_marker_from_path_collection(handle)
        fc_hex, _ = _first_color_hex(handle.get_facecolors())
        ec_hex, _ = _first_color_hex(handle.get_edgecolors())
    else:
        if hasattr(handle, "get_facecolor"):
            fc_hex, _ = _rgba_to_hex(handle.get_facecolor())
        if hasattr(handle, "get_edgecolor"):
            ec_hex, _ = _rgba_to_hex(handle.get_edgecolor())
    return {
        "marker": marker,
        "facecolor_hex": fc_hex,
        "edgecolor_hex": ec_hex,
        "hatch": hatch,
    }


def extract_scene_graph_v1(
    fig: Any,
    *,
    dpi: float | None = None,
    target_width_in: float | None = None,
    bound_fact_ids: Optional[Sequence[str]] = None,
    output_png_sha256: str = "",
    output_file: str = "",
    contract_version: str = "5.0.0",
) -> Dict[str, Any]:
    """Introspect a live Matplotlib Figure and emit a validated `triad.scene_graph.v1` dict."""
    renderer = _ensure_renderer(fig)
    fig_w, fig_h = (float(x) for x in fig.get_size_inches())
    eff_dpi = float(dpi if (dpi and dpi > 0) else fig.dpi)
    scale = (float(target_width_in) / fig_w) if (target_width_in and fig_w > 0) else 1.0
    px_to_pt = (72.0 / float(fig.dpi)) * scale

    cb_lookup = _colorbar_lookup(fig)
    bound_set: List[str] = []
    seen_b: set[str] = set()
    for src in (*(bound_fact_ids or ()), *(getattr(fig, "_danqing_bound_fact_ids", ()) or ())):
        tok = str(src or "").strip()
        if tok and tok not in seen_b:
            seen_b.add(tok)
            bound_set.append(tok)

    plotted_fact_ids: List[str] = []
    seen_pf: set[str] = set()
    plotted_fact_markers: List[Dict[str, Any]] = []
    semantic_hexes: List[str] = []
    seen_hx: set[str] = set()

    def _add_palette(hx: str) -> None:
        if _is_chromatic_hex(hx) and hx not in seen_hx:
            seen_hx.add(hx)
            semantic_hexes.append(hx)

    axes_payload: List[Dict[str, Any]] = []
    for ax_idx, ax in enumerate(getattr(fig, "axes", ())):
        # Skip pure colorbar axes, hidden axes, and zoom insets as primary data panels
        if getattr(ax, "_colorbar", None) is not None:
            continue
        if not ax.get_visible() or getattr(ax, "_danqing_zoom_inset", False):
            continue
        try:
            ax_bb = ax.get_window_extent(renderer=renderer)
            bbox_pt = [
                round(float(ax_bb.x0) * px_to_pt, 2),
                round(float(ax_bb.y0) * px_to_pt, 2),
                round(float(ax_bb.x1) * px_to_pt, 2),
                round(float(ax_bb.y1) * px_to_pt, 2),
            ]
        except (RuntimeError, ValueError):
            bbox_pt = [0.0, 0.0, 0.0, 0.0]

        hatched_patches: List[Dict[str, Any]] = []
        scalar_mappables: List[Dict[str, Any]] = []
        data_artist_styles: List[Dict[str, Any]] = []
        text_nodes: List[Dict[str, Any]] = []

        # Collect fact ids attached at axes level
        for fid in _artist_fact_ids(ax):
            if fid not in seen_pf:
                seen_pf.add(fid)
                plotted_fact_ids.append(fid)

        # 1. Patches (bars, boxes, polygons)
        for p in ax.patches:
            fc_hex, fc_a = _rgba_to_hex(p.get_facecolor())
            ec_hex, ec_a = _rgba_to_hex(p.get_edgecolor())
            hatch = str(p.get_hatch() or "").strip()
            lbl = str(p.get_label() or "").strip()
            _add_palette(fc_hex)
            if hatch:
                eff_fc = "#FFFFFF" if fc_hex == "NONE" else fc_hex
                eff_ec = ec_hex
                hatched_patches.append(
                    {
                        "facecolor_hex": eff_fc,
                        "edgecolor_hex": eff_ec,
                        "hatch": hatch,
                        "deltaE_oklab": round(_delta_e_oklab(eff_fc, eff_ec), 2),
                        "label": lbl,
                    }
                )
            if lbl and not lbl.startswith("_"):
                data_artist_styles.append(
                    {
                        "label": lbl,
                        "marker": "patch",
                        "facecolor_hex": fc_hex,
                        "edgecolor_hex": ec_hex,
                        "hatch": hatch,
                        "n_points": 1,
                    }
                )
            for fid in _artist_fact_ids(p):
                if fid not in seen_pf:
                    seen_pf.add(fid)
                    plotted_fact_ids.append(fid)
                plotted_fact_markers.append(
                    {
                        "fact_id": fid,
                        "filled": _is_filled_marker(fc_hex, fc_a),
                        "marker": "patch",
                        "facecolor_hex": fc_hex,
                        "edgecolor_hex": ec_hex,
                    }
                )

        # 2. BarContainer labels (Matplotlib assigns label to container, not individual Rectangle!)
        for cont in getattr(ax, "containers", ()):
            clbl = str(cont.get_label() or "").strip()
            if clbl and not clbl.startswith("_") and len(cont) > 0:
                p0 = cont[0]
                if hasattr(p0, "get_facecolor"):
                    fc0, _ = _rgba_to_hex(p0.get_facecolor())
                    ec0, _ = _rgba_to_hex(p0.get_edgecolor())
                    ht0 = str(p0.get_hatch() or "").strip()
                    data_artist_styles.append(
                        {
                            "label": clbl,
                            "marker": "patch",
                            "facecolor_hex": fc0,
                            "edgecolor_hex": ec0,
                            "hatch": ht0,
                            "n_points": len(cont),
                        }
                    )

        # 3. Collections (scatter, pcolormesh, PolyCollection)
        for col in ax.collections:
            fc_hex, fc_a = _first_color_hex(col.get_facecolors())
            ec_hex, ec_a = _first_color_hex(col.get_edgecolors())
            hatch = str(getattr(col, "get_hatch", lambda: "")() or "").strip()
            lbl = str(col.get_label() or "").strip()
            _add_palette(fc_hex)
            if hatch:
                eff_fc = "#FFFFFF" if fc_hex == "NONE" else fc_hex
                hatched_patches.append(
                    {
                        "facecolor_hex": eff_fc,
                        "edgecolor_hex": ec_hex,
                        "hatch": hatch,
                        "deltaE_oklab": round(_delta_e_oklab(eff_fc, ec_hex), 2),
                        "label": lbl,
                    }
                )
            arr = col.get_array() if hasattr(col, "get_array") else None
            if arr is not None and np.size(arr) > 0:
                vals = np.asarray(arr, dtype=float)
                finite_vals = vals[np.isfinite(vals)]
                if finite_vals.size > 0:
                    dmin, dmax = float(np.min(finite_vals)), float(np.max(finite_vals))
                    vmin, vmax = col.get_clim()
                    vfmin = float(vmin) if vmin is not None and math.isfinite(float(vmin)) else None
                    vfmax = float(vmax) if vmax is not None and math.isfinite(float(vmax)) else None
                    cl_lo = (vfmin is not None) and (dmin < vfmin - 1e-9)
                    cl_hi = (vfmax is not None) and (dmax > vfmax + 1e-9)
                    scalar_mappables.append(
                        {
                            "artist_type": col.__class__.__name__,
                            "vmin": vfmin,
                            "vmax": vfmax,
                            "data_min": dmin,
                            "data_max": dmax,
                            "clipped_low": bool(cl_lo),
                            "clipped_high": bool(cl_hi),
                            "has_colorbar": id(col) in cb_lookup,
                            "colorbar_extend": cb_lookup.get(id(col), "neither"),
                            "norm_type": col.norm.__class__.__name__ if getattr(col, "norm", None) is not None else "None",
                        }
                    )
            if lbl and not lbl.startswith("_"):
                n_pts = len(col.get_offsets()) if hasattr(col, "get_offsets") else 1
                data_artist_styles.append(
                    {
                        "label": lbl,
                        "marker": _extract_marker_from_path_collection(col),
                        "facecolor_hex": fc_hex,
                        "edgecolor_hex": ec_hex,
                        "hatch": hatch,
                        "n_points": int(n_pts),
                    }
                )
            for fid in _artist_fact_ids(col):
                if fid not in seen_pf:
                    seen_pf.add(fid)
                    plotted_fact_ids.append(fid)
                plotted_fact_markers.append(
                    {
                        "fact_id": fid,
                        "filled": _is_filled_marker(fc_hex, fc_a),
                        "marker": _extract_marker_from_path_collection(col),
                        "facecolor_hex": fc_hex,
                        "edgecolor_hex": ec_hex,
                    }
                )

        # 4. Images (imshow heatmaps)
        for img in ax.images:
            arr = img.get_array()
            if arr is not None and np.size(arr) > 0:
                vals = np.asarray(arr, dtype=float)
                finite_vals = vals[np.isfinite(vals)]
                if finite_vals.size > 0:
                    dmin, dmax = float(np.min(finite_vals)), float(np.max(finite_vals))
                    vmin, vmax = img.get_clim()
                    vfmin = float(vmin) if vmin is not None and math.isfinite(float(vmin)) else None
                    vfmax = float(vmax) if vmax is not None and math.isfinite(float(vmax)) else None
                    cl_lo = (vfmin is not None) and (dmin < vfmin - 1e-9)
                    cl_hi = (vfmax is not None) and (dmax > vfmax + 1e-9)
                    scalar_mappables.append(
                        {
                            "artist_type": img.__class__.__name__,
                            "vmin": vfmin,
                            "vmax": vfmax,
                            "data_min": dmin,
                            "data_max": dmax,
                            "clipped_low": bool(cl_lo),
                            "clipped_high": bool(cl_hi),
                            "has_colorbar": id(img) in cb_lookup,
                            "colorbar_extend": cb_lookup.get(id(img), "neither"),
                            "norm_type": img.norm.__class__.__name__ if getattr(img, "norm", None) is not None else "None",
                        }
                    )

        # 5. Lines
        for ln in ax.lines:
            lbl = str(ln.get_label() or "").strip()
            mk = str(ln.get_marker() or "None")
            if mk in ("None", "none", "", " "):
                lc_hex, lc_a = _rgba_to_hex(ln.get_color())
                fc_hex, ec_hex, m_norm = lc_hex, lc_hex, "line"
                _add_palette(lc_hex)
            else:
                fc_hex, fc_a = _rgba_to_hex(ln.get_markerfacecolor())
                ec_hex, ec_a = _rgba_to_hex(ln.get_markeredgecolor())
                lc_a = fc_a
                m_norm = mk
                _add_palette(fc_hex)
                _add_palette(ec_hex)
            if lbl and not lbl.startswith("_"):
                data_artist_styles.append(
                    {
                        "label": lbl,
                        "marker": m_norm,
                        "facecolor_hex": fc_hex,
                        "edgecolor_hex": ec_hex,
                        "hatch": "",
                        "n_points": len(ln.get_xdata()),
                    }
                )
            for fid in _artist_fact_ids(ln):
                if fid not in seen_pf:
                    seen_pf.add(fid)
                    plotted_fact_ids.append(fid)
                plotted_fact_markers.append(
                    {
                        "fact_id": fid,
                        "filled": _is_filled_marker(fc_hex, lc_a),
                        "marker": m_norm,
                        "facecolor_hex": fc_hex,
                        "edgecolor_hex": ec_hex,
                    }
                )

        # 6. Legend handles
        legend_handles: List[Dict[str, Any]] = []
        leg = ax.get_legend()
        if leg is not None:
            raw_handles = getattr(leg, "legend_handles", None)
            if raw_handles is None:
                raw_handles = getattr(leg, "legendHandles", [])
            raw_texts = leg.get_texts()
            for hd, tx in zip(raw_handles, raw_texts):
                st = _extract_legend_style(hd)
                legend_handles.append(
                    {
                        "label": str(tx.get_text() or "").strip(),
                        **st,
                    }
                )

        # 7. Text nodes
        ax_bg_hex, _ = _rgba_to_hex(ax.get_facecolor())
        if ax_bg_hex == "NONE":
            ax_bg_hex = "#FFFFFF"
        text_pairs: List[Tuple[str, Any]] = [
            ("title", ax.title),
            ("xlabel", ax.xaxis.label),
            ("ylabel", ax.yaxis.label),
        ]
        for tx in ax.get_xticklabels():
            text_pairs.append(("xticklabel", tx))
        for tx in ax.get_yticklabels():
            text_pairs.append(("yticklabel", tx))
        for tx in ax.texts:
            text_pairs.append(("axes_text", tx))
        for role, tx in text_pairs:
            t_str = str(tx.get_text() or "").strip()
            if not t_str:
                continue
            try:
                bb = tx.get_window_extent(renderer=renderer)
                bx0, by0, bx1, by1 = float(bb.x0) * px_to_pt, float(bb.y0) * px_to_pt, float(bb.x1) * px_to_pt, float(bb.y1) * px_to_pt
            except (RuntimeError, ValueError):
                bx0 = by0 = bx1 = by1 = 0.0
            yc_pt = 0.5 * (by0 + by1)
            yc_data: Optional[float] = None
            if role == "yticklabel":
                try:
                    pos = tx.get_position()
                    yc_data = float(pos[1])
                except (TypeError, ValueError, IndexError):
                    yc_data = None
            text_nodes.append(
                {
                    "role": role,
                    "text": t_str,
                    "x_pt": round(bx0, 2),
                    "y_pt": round(by0, 2),
                    "y_center_data": round(yc_data, 4) if yc_data is not None else None,
                    "y_center_pt": round(yc_pt, 2),
                    "bbox_pt": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
                    "eff_font_pt": round(float(tx.get_fontsize() or 0.0) * scale, 2),
                    "weight": str(tx.get_fontweight() or "normal"),
                    "bg_hex": ax_bg_hex,
                }
            )

        row_centers = _extract_row_centers_for_ax(ax, renderer, px_to_pt)
        spine_clearances = _extract_spine_clearances(ax, renderer, px_to_pt)

        axes_payload.append(
            {
                "axes_index": ax_idx,
                "title": str(ax.get_title() or ""),
                "axes_bbox_pt": bbox_pt,
                "hatched_patches": hatched_patches,
                "scalar_mappables": scalar_mappables,
                "legend_handles": legend_handles,
                "data_artist_styles": data_artist_styles,
                "text_nodes": text_nodes,
                "row_centers": row_centers,
                "spine_clearances": spine_clearances,
            }
        )

    scene: Dict[str, Any] = {
        "schema_version": SCENE_GRAPH_SCHEMA,
        "producer": "danqing",
        "contract_version": contract_version,
        "output_file": output_file,
        "output_png_sha256": output_png_sha256,
        "figure_size_in": [round(fig_w, 4), round(fig_h, 4)],
        "dpi": round(eff_dpi, 2),
        "bound_fact_ids": bound_set,
        "plotted_fact_ids": plotted_fact_ids,
        "plotted_fact_markers": plotted_fact_markers,
        "semantic_palette_hexes": semantic_hexes,
        "axes": axes_payload,
    }
    scene["scene_sha256"] = _canon_sha256(scene)
    return scene


def summarize_scene_graph(scene: Mapping[str, Any]) -> Dict[str, Any]:
    """Compact summary embedded directly inside `.canvas.json`."""
    axes = scene.get("axes") or []
    return {
        "schema_version": SCENE_GRAPH_SCHEMA,
        "scene_sha256": str(scene.get("scene_sha256") or ""),
        "axes_count": len(axes),
        "hatched_patch_count": sum(len(a.get("hatched_patches") or []) for a in axes),
        "scalar_mappable_count": sum(len(a.get("scalar_mappables") or []) for a in axes),
        "legend_handle_count": sum(len(a.get("legend_handles") or []) for a in axes),
        "row_center_count": sum(len(a.get("row_centers") or []) for a in axes),
        "spine_bisection_count": sum(
            sum(1 for sc in (a.get("spine_clearances") or []) if sc.get("bisected")) for a in axes
        ),
        "bound_fact_count": len(scene.get("bound_fact_ids") or []),
        "plotted_fact_count": len(scene.get("plotted_fact_ids") or []),
        "semantic_palette_count": len(scene.get("semantic_palette_hexes") or []),
    }


__all__ = [
    "SCENE_GRAPH_SCHEMA",
    "extract_scene_graph_v1",
    "summarize_scene_graph",
]
