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
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .color_science import srgb_to_oklab

SCENE_GRAPH_SCHEMA = "triad.scene_graph.v1"

CHART_ARCHETYPES: Tuple[str, ...] = (
    "horizontal_forest_or_lollipop",
    "vertical_bar_or_waterfall",
    "heatmap_or_bubble",
    "scatter_or_contour",
    "umap_or_embedding",
    "curve_spline_or_km",
    "slope_or_trajectory",
    "butterfly_or_diverging",
    "schematic_or_diagram",
    "text_or_table_only",
)

_DECORATIVE_PATCH_CLASSES = frozenset(
    {"FancyBboxPatch", "FancyArrowPatch", "ConnectionPatch", "Arrow", "FancyArrow", "AnnotationBbox"}
)
_BULLET_LINE_RE = re.compile(
    r"^\s*(?:[•·▪▸●○■□◆◇✓✔✗✘➤►→]\s*\S|[-*–—]\s+[A-Za-z\u4e00-\u9fff(]|\d+[.)]\s+[A-Za-z\u4e00-\u9fff])"
)
_SHORT_HDR_STOPWORDS = frozenset(
    {"of", "in", "to", "at", "by", "on", "as", "an", "is", "or", "it", "we", "no", "vs", "if", "so", "be"}
)
_SHORT_HDR_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]?$")
_EMBEDDING_TEXT_RE = re.compile(
    r"\b(?:umap|t-?sne|pca|phate|embedding|mds|diffmap|wnn|pc[12]|umap\s*_?[12]|tsne\s*_?[12])\b",
    re.IGNORECASE,
)
_MULTI_COL_SEP_RE = re.compile(r"(?:\t|\||\s{2,})")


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


def _to_masked_nan_float(arr: Any) -> np.ndarray:
    """Convert raw or MaskedArray values to float64 with masked entries mapped to NaN (no 1e20 fill-value leaks)."""
    if np.ma.isMaskedArray(arr):
        return np.asarray(np.ma.filled(arr, np.nan), dtype=float)
    return np.asarray(arr, dtype=float)


def _resolve_line2d_marker_color(raw_color: Any, line_color: Any) -> Tuple[str, float]:
    """Resolve Matplotlib Line2D 'auto' markerfacecolor/markeredgecolor to the line color."""
    if isinstance(raw_color, str) and raw_color.strip().lower() == "auto":
        return _rgba_to_hex(line_color)
    return _rgba_to_hex(raw_color)


def _hex_from_cmap_norm(mappable: Any, val: float) -> str:
    try:
        rgba = mappable.cmap(mappable.norm(val))
        hx, _ = _rgba_to_hex(rgba)
        return hx
    except (AttributeError, TypeError, ValueError):
        return "NONE"


def _wcag_srgb_lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _wcag_rel_luminance(hx: str) -> float:
    if not hx or hx == "NONE" or len(hx) != 7:
        return 1.0
    rgb = _hex_to_rgb01(hx)
    return 0.2126 * _wcag_srgb_lin(float(rgb[0])) + 0.7152 * _wcag_srgb_lin(float(rgb[1])) + 0.0722 * _wcag_srgb_lin(float(rgb[2]))


def _wcag_contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    l1 = _wcag_rel_luminance(fg_hex)
    l2 = _wcag_rel_luminance(bg_hex)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def _alpha_composite_hex(fg_hex: str, alpha: float, bg_hex: str) -> str:
    """Alpha-composite sRGB `fg_hex` over opaque `bg_hex`."""
    if not fg_hex or fg_hex == "NONE" or len(fg_hex) != 7:
        return bg_hex if (bg_hex and bg_hex != "NONE" and len(bg_hex) == 7) else "#FFFFFF"
    a = max(0.0, min(1.0, float(alpha)))
    if a >= 0.999:
        return fg_hex.upper()
    if a <= 0.001:
        return bg_hex.upper() if (bg_hex and bg_hex != "NONE" and len(bg_hex) == 7) else "#FFFFFF"
    eff_bg = bg_hex if (bg_hex and bg_hex != "NONE" and len(bg_hex) == 7) else "#FFFFFF"
    fg = _hex_to_rgb01(fg_hex)
    bg = _hex_to_rgb01(eff_bg)
    comp = np.clip(a * fg + (1.0 - a) * bg, 0.0, 1.0)
    return f"#{int(round(float(comp[0]) * 255)):02X}{int(round(float(comp[1]) * 255)):02X}{int(round(float(comp[2]) * 255)):02X}"


def _is_neutral_dark_hex(hx: str) -> bool:
    if not hx or hx == "NONE" or len(hx) != 7:
        return True
    rgb = _hex_to_rgb01(hx)
    sat = float(rgb.max() - rgb.min())
    lum = float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])
    # [P0-3 v5.4.0]: Strictly <= 0.16 so light/mid neutral grays (#767676..#9E9E9E) are audited against 4.5:1!
    return sat < 0.08 and lum <= 0.16


def verify_scene_graph_integrity(
    scene: Mapping[str, Any],
    *,
    require_art_keys: bool = True,
    output_path: str | Path | None = None,
) -> List[str]:
    """Verify `scene_sha256`, required schema keys, and optional rendered output file SHA-256."""
    errs: List[str] = []
    if not isinstance(scene, Mapping):
        return ["SCENE_GRAPH_NOT_OBJECT"]
    if scene.get("schema_version") != SCENE_GRAPH_SCHEMA:
        errs.append(f"SCENE_GRAPH_BAD_SCHEMA: {scene.get('schema_version')!r}")
    stored = str(scene.get("scene_sha256") or "").strip().lower()
    if len(stored) != 64:
        errs.append("SCENE_GRAPH_MISSING_OR_INVALID_SHA256")
    else:
        calc = _canon_sha256(scene)
        if calc != stored:
            errs.append(f"SCENE_GRAPH_SHA256_MISMATCH: stored={stored[:12]} computed={calc[:12]}")
    if output_path is not None:
        op = Path(output_path).expanduser().resolve()
        exp_out_sha = str(scene.get("output_sha256") or scene.get("output_png_sha256") or "").strip().lower()
        if not op.is_file():
            errs.append(f"SCENE_GRAPH_OUTPUT_MISSING: {op}")
        elif len(exp_out_sha) == 64:
            act_sha = hashlib.sha256(op.read_bytes()).hexdigest()
            if act_sha != exp_out_sha:
                errs.append(
                    f"SCENE_GRAPH_OUTPUT_SHA_MISMATCH: expected={exp_out_sha[:12]} actual={act_sha[:12]}"
                )
    axes = scene.get("axes")
    if not isinstance(axes, list):
        errs.append("SCENE_GRAPH_MISSING_AXES")
        return errs
    if require_art_keys:
        for i, ax in enumerate(axes):
            if not isinstance(ax, Mapping):
                errs.append(f"SCENE_GRAPH_BAD_AXIS[{i}]")
                continue
            for rk in ("data_primitive_count", "table_row_count"):
                if rk not in ax:
                    errs.append(f"SCENE_GRAPH_MISSING_REQUIRED_KEY: axes[{i}].{rk}")
    return errs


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


def _eff_artist_alpha(artist: Any, rgba_alpha: float) -> float:
    raw_a = getattr(artist, "get_alpha", lambda: None)()
    return float(rgba_alpha) * (float(raw_a) if raw_a is not None else 1.0)


_LEADER_ROLE_TOKENS = frozenset({"leader", "leader_line", "callout_leader", "dq:callout_leader"})


def _parse_dq_gid_role(artist: Any) -> Tuple[bool, str]:
    """Honor Danqing v6.0.0 `dq:` gid prefixes emitted by `primitives_v6.py`."""
    explicit_role = str(getattr(artist, "_danqing_role", "") or "").strip().lower()
    gid_raw = str(getattr(artist, "get_gid", lambda: "")() or "").strip().lower()
    gid_base = gid_raw.split(":", 2)[:2]
    gid_prefix = ":".join(gid_base) if len(gid_base) == 2 and gid_base[0] == "dq" else gid_raw
    if gid_prefix == "dq:callout_leader" or explicit_role in _LEADER_ROLE_TOKENS or gid_raw in _LEADER_ROLE_TOKENS:
        return True, "leader"
    if gid_prefix == "dq:transition_arrow" or explicit_role == "transition_arrow":
        return False, "transition_arrow"
    if gid_prefix == "dq:ci_whisker" or explicit_role in ("whisker", "whisker_cap"):
        return False, "whisker"
    return False, ""


def _colorbar_lookup(fig: Any) -> Dict[int, str]:
    """Map `id(mappable)` -> colorbar extend string across all figure axes."""
    cb_map: Dict[int, str] = {}
    for ax_c in getattr(fig, "axes", ()):
        cb = getattr(ax_c, "_colorbar", None)
        if cb is not None:
            mapp = getattr(cb, "mappable", None)
            if mapp is not None:
                cb_map[id(mapp)] = str(getattr(cb, "extend", "neither") or "neither")
        elif str(getattr(ax_c, "get_label", lambda: "")() or "") == "<colorbar>":
            # Fallback when Matplotlib creates labeled colorbar axes without _colorbar attribute
            for col_c in getattr(ax_c, "collections", ()):
                cb_map.setdefault(id(col_c), "neither")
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
    if isinstance(gid, str):
        gs = gid.strip()
        if gs.startswith("fact:"):
            tok = gs[5:].strip()
            if tok:
                out.append(tok)
        elif gs.startswith("dq:"):
            parts = gs.split(":", 2)
            if len(parts) == 3 and parts[2].strip():
                out.append(parts[2].strip())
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
        verts = np.asarray(paths[0].vertices, dtype=float)
        n_v = len(verts)
        if n_v >= 12:
            return "o"
        if n_v == 11:
            # 5-pointed star ('*'): 10 alternating outer/inner vertices + closing vertex
            pts10 = verts[:10]
            cx_s, cy_s = float(pts10[:, 0].mean()), float(pts10[:, 1].mean())
            rs = np.hypot(pts10[:, 0] - cx_s, pts10[:, 1] - cy_s)
            r_max = float(rs.max())
            r_min = float(rs.min())
            if r_max > 1e-9 and r_min / r_max < 0.65:
                even_m = float(rs[0::2].mean())
                odd_m = float(rs[1::2].mean())
                if min(even_m, odd_m) / max(even_m, odd_m, 1e-9) < 0.65:
                    return "*"
            return "o"
        if n_v == 7:
            # Regular hexagon ('h'/'H'): 6 roughly equal radii + closing vertex
            pts6 = verts[:6]
            cx_h, cy_h = float(pts6[:, 0].mean()), float(pts6[:, 1].mean())
            rh = np.hypot(pts6[:, 0] - cx_h, pts6[:, 1] - cy_h)
            if float(rh.max()) > 1e-9 and float(rh.min()) / float(rh.max()) > 0.85:
                return "h"
        if n_v == 5:
            # Distinguish rotated diamond ('D'/'d') from axis-aligned square ('s')
            xs = verts[:4, 0]
            ys = verts[:4, 1]
            cx, cy = float(xs.mean()), float(ys.mean())
            dx = np.abs(xs - cx)
            dy = np.abs(ys - cy)
            span = max(float(dx.max()), float(dy.max()), 1e-9)
            near_axis = int(np.sum((dx < 0.08 * span) | (dy < 0.08 * span)))
            return "D" if near_axis >= 3 else "s"
        if n_v == 4:
            # Distinguish '^', 'v', '>', '<' from base pair vs single apex among the 3 triangle vertices
            tri = verts[:3]
            xs = tri[:, 0]
            ys = tri[:, 1]
            y_lo, y_hi = float(ys.min()), float(ys.max())
            x_lo, x_hi = float(xs.min()), float(xs.max())
            if int(np.sum(np.isclose(ys, y_lo, atol=1e-4))) == 2 and int(np.sum(np.isclose(ys, y_hi, atol=1e-4))) == 1:
                return "^"
            if int(np.sum(np.isclose(ys, y_hi, atol=1e-4))) == 2 and int(np.sum(np.isclose(ys, y_lo, atol=1e-4))) == 1:
                return "v"
            if int(np.sum(np.isclose(xs, x_lo, atol=1e-4))) == 2 and int(np.sum(np.isclose(xs, x_hi, atol=1e-4))) == 1:
                return ">"
            if int(np.sum(np.isclose(xs, x_hi, atol=1e-4))) == 2 and int(np.sum(np.isclose(xs, x_lo, atol=1e-4))) == 1:
                return "<"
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


def _extract_rendered_legend_entries(leg: Any, renderer: Any, px_to_pt: float) -> Tuple[List[Dict[str, Any]], List[List[float]], bool]:
    """Introspect rendered Legend row artists (incl. custom HandlerBase swatches) & text bboxes."""
    from matplotlib.lines import Line2D as _MplL2D
    from matplotlib.patches import Patch as _MplPatch

    raw_handles = getattr(leg, "legend_handles", None)
    if raw_handles is None:
        raw_handles = getattr(leg, "legendHandles", [])
    raw_texts = leg.get_texts()

    # Walk OffsetBox rows to recover rendered DrawingArea swatches for custom handlers (e.g. X-cross overlays)
    rendered_das: List[Any] = []
    hbox = getattr(leg, "_legend_handle_box", None)
    if hbox is not None:
        def _collect_das(box: Any) -> None:
            cls_n = box.__class__.__name__
            if cls_n == "DrawingArea":
                rendered_das.append(box)
                return
            for ch in (box.get_children() if hasattr(box, "get_children") else ()):
                _collect_das(ch)
        _collect_das(hbox)

    out_handles: List[Dict[str, Any]] = []
    for idx_h, (hd, tx) in enumerate(zip(raw_handles, raw_texts)):
        st = _extract_legend_style(hd)
        has_overlay_cross = False
        if idx_h < len(rendered_das):
            da = rendered_das[idx_h]
            da_artists = list(da.get_children() if hasattr(da, "get_children") else ())
            da_patches = [a for a in da_artists if isinstance(a, _MplPatch) and a.get_visible()]
            da_lines = [a for a in da_artists if isinstance(a, _MplL2D) and a.get_visible()]
            if da_patches:
                rp = da_patches[0]
                if st.get("marker") == "patch":
                    rfc, rfa = _rgba_to_hex(rp.get_facecolor())
                    rec, _ = _rgba_to_hex(rp.get_edgecolor())
                    rht = str(getattr(rp, "get_hatch", lambda: "")() or "").strip()
                    if rfc != "NONE" and rfa > 0.05:
                        st["facecolor_hex"] = rfc
                    if rec != "NONE":
                        st["edgecolor_hex"] = rec
                    if rht:
                        st["hatch"] = rht
                # Detect rotated 4-vertex diamond patch aspect ratio in rendered display points
                try:
                    p_path = rp.get_path()
                    p_tr = rp.get_transform()
                    verts_raw = np.asarray(p_path.vertices, dtype=float)
                    if len(verts_raw) >= 5 and np.allclose(verts_raw[0], verts_raw[-1]):
                        verts_raw = verts_raw[:-1]
                    if len(verts_raw) == 4:
                        v_disp = p_tr.transform(verts_raw) * px_to_pt
                        xs_d, ys_d = v_disp[:, 0], v_disp[:, 1]
                        w_d, h_d = float(xs_d.max() - xs_d.min()), float(ys_d.max() - ys_d.min())
                        if w_d > 0.8 and h_d > 0.8:
                            mx_d, my_d = 0.5 * (xs_d.max() + xs_d.min()), 0.5 * (ys_d.max() + ys_d.min())
                            nv_d = int(np.sum((np.abs(xs_d - mx_d) < 0.15 * w_d) & (np.abs(ys_d - my_d) > 0.35 * h_d)))
                            nh_d = int(np.sum((np.abs(ys_d - my_d) < 0.15 * h_d) & (np.abs(xs_d - mx_d) > 0.35 * w_d)))
                            if nv_d == 2 and nh_d == 2:
                                st["marker"] = "D"
                                st["marker_aspect_ratio"] = round(w_d / h_d, 3)
                                st["diamond_bbox_pt"] = [
                                    round(float(xs_d.min()), 2),
                                    round(float(ys_d.min()), 2),
                                    round(float(xs_d.max()), 2),
                                    round(float(ys_d.max()), 2),
                                ]
                except (AttributeError, TypeError, ValueError, RuntimeError):
                    pass
            # Detect opposite-slope diagonal overlay lines forming an 'X' cross inside a swatch
            diag_slopes: List[float] = []
            for dl in da_lines:
                xd = dl.get_xdata()
                yd = dl.get_ydata()
                if len(xd) >= 2 and len(yd) >= 2:
                    try:
                        dx = float(xd[-1]) - float(xd[0])
                        dy = float(yd[-1]) - float(yd[0])
                    except (TypeError, ValueError):
                        continue
                    if abs(dx) > 1e-6 and abs(dy) > 1e-6:
                        diag_slopes.append(dy / dx)
            if any(s > 0.2 for s in diag_slopes) and any(s < -0.2 for s in diag_slopes):
                has_overlay_cross = True
        entry: Dict[str, Any] = {"label": str(tx.get_text() or "").strip(), **st}
        if has_overlay_cross:
            entry["has_overlay_cross"] = True
        out_handles.append(entry)

    txt_bbs: List[List[float]] = []
    for tx in raw_texts:
        if not tx.get_visible() or not str(tx.get_text() or "").strip():
            continue
        try:
            tbb = tx.get_window_extent(renderer=renderer)
            txt_bbs.append([
                round(float(tbb.x0) * px_to_pt, 2),
                round(float(tbb.y0) * px_to_pt, 2),
                round(float(tbb.x1) * px_to_pt, 2),
                round(float(tbb.y1) * px_to_pt, 2),
            ])
        except (RuntimeError, ValueError):
            continue

    frame_opaque = False
    try:
        fp = leg.get_frame()
        if fp is not None and fp.get_visible():
            ff_hex, ff_a = _rgba_to_hex(fp.get_facecolor())
            l_a = leg.get_alpha()
            eff_fa = float(ff_a) * (float(l_a) if l_a is not None else 1.0)
            frame_opaque = (ff_hex != "NONE" and eff_fa >= 0.70)
    except (AttributeError, TypeError, ValueError):
        frame_opaque = False
    return out_handles, txt_bbs, frame_opaque


def _extract_legend_style(handle: Any) -> Dict[str, Any]:
    """Normalize a Matplotlib Legend handle to `(marker, facecolor_hex, edgecolor_hex, hatch)` + size/radius."""
    hatch = str(getattr(handle, "get_hatch", lambda: "")() or "").strip()
    marker = "patch"
    fc_hex, ec_hex = "NONE", "NONE"
    radius_pt: Optional[float] = None
    markersize_pt: Optional[float] = None
    cls_name = handle.__class__.__name__
    if "Line2D" in cls_name:
        mk = str(handle.get_marker() or "None")
        marker = "line" if mk in ("None", "none", "", " ") else mk
        if marker == "line":
            fc_hex, _ = _rgba_to_hex(handle.get_color())
            ec_hex = fc_hex
        else:
            fc_hex, _ = _resolve_line2d_marker_color(handle.get_markerfacecolor(), handle.get_color())
            ec_hex, _ = _resolve_line2d_marker_color(handle.get_markeredgecolor(), handle.get_color())
            try:
                ms_val = float(handle.get_markersize() or 0.0)
                if math.isfinite(ms_val) and ms_val > 0.0:
                    markersize_pt = round(ms_val, 3)
                    radius_pt = round(0.5 * ms_val, 3)
            except (TypeError, ValueError):
                pass
    elif "PathCollection" in cls_name or "CircleCollection" in cls_name or "EllipseCollection" in cls_name:
        marker = _extract_marker_from_path_collection(handle) if hasattr(handle, "get_paths") else "o"
        fc_hex, _ = _first_color_hex(handle.get_facecolors())
        ec_hex, _ = _first_color_hex(handle.get_edgecolors())
        if hasattr(handle, "get_sizes"):
            try:
                szs = handle.get_sizes()
                if szs is not None and len(szs) > 0 and float(szs[0]) > 0.0:
                    s0 = float(szs[0])
                    radius_pt = round(0.5 * math.sqrt(s0), 3)
                    markersize_pt = round(2.0 * radius_pt, 3)
            except (TypeError, ValueError, IndexError):
                pass
    else:
        if hasattr(handle, "get_facecolor"):
            fc_hex, _ = _rgba_to_hex(handle.get_facecolor())
        if hasattr(handle, "get_edgecolor"):
            ec_hex, _ = _rgba_to_hex(handle.get_edgecolor())
    out: Dict[str, Any] = {
        "marker": marker,
        "facecolor_hex": fc_hex,
        "edgecolor_hex": ec_hex,
        "hatch": hatch,
    }
    if radius_pt is not None:
        out["radius_pt"] = radius_pt
    if markersize_pt is not None:
        out["markersize_pt"] = markersize_pt
    return out


def _detect_axes_role(ax: Any) -> str:
    role = getattr(ax, "_danqing_role", None)
    if role:
        return str(role).strip().lower()
    gid = getattr(ax, "get_gid", lambda: None)()
    if isinstance(gid, str) and gid.strip().lower().startswith("role:"):
        return gid.strip().split(":", 1)[1].strip().lower()
    return ""


def _hex_luminance(hx: str) -> float:
    if not hx or hx == "NONE" or len(hx) != 7:
        return 1.0
    rgb = _hex_to_rgb01(hx)
    return float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])


def _is_short_header_token(tok: str) -> bool:
    t = str(tok or "").strip(" :;,()[]{}/")
    if not t or len(t) > 2:
        return False
    if t.lower() in _SHORT_HDR_STOPWORDS:
        return False
    if not _SHORT_HDR_TOKEN_RE.match(t):
        return False
    # Single lowercase letter usually is prose ("a") unless paired with uppercase header runs
    return True


def _longest_short_header_run(tokens: Sequence[str]) -> List[str]:
    best: List[str] = []
    cur: List[str] = []
    for raw in tokens:
        t = str(raw or "").strip(" :;,()[]{}/")
        if _is_short_header_token(t):
            cur.append(t)
        else:
            if len(cur) > len(best):
                best = cur
            cur = []
    if len(cur) > len(best):
        best = cur
    # Reject single lowercase prose runs if no uppercase or digit-bearing token is present
    if best and not any(any(ch.isupper() or ch.isdigit() for ch in tok) for tok in best):
        return []
    return best


def _cluster_y_positions(items: Sequence[Tuple[float, float, float, str]], tol_pt: float = 2.5) -> List[List[Tuple[float, float, float, str]]]:
    """Group `(y_pt, x0_pt, x1_pt, text)` items into horizontal rows within `tol_pt`."""
    if not items:
        return []
    ordered = sorted(items, key=lambda it: -it[0])  # top -> bottom
    rows: List[List[Tuple[float, float, float, str]]] = [[ordered[0]]]
    row_means: List[float] = [ordered[0][0]]
    for it in ordered[1:]:
        if abs(it[0] - row_means[-1]) <= tol_pt:
            rows[-1].append(it)
            row_means[-1] = sum(r[0] for r in rows[-1]) / len(rows[-1])
        else:
            rows.append([it])
            row_means.append(it[0])
    return rows


def _extract_art_direction_for_ax(
    ax: Any,
    renderer: Any,
    px_to_pt: float,
    ax_bb: Any,
    fig_area_pt2: float,
) -> Dict[str, Any]:
    """Extract deterministic artist counts, text/table density, header runs, and chart archetype."""
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection, QuadMesh
    from matplotlib.container import BarContainer
    from matplotlib.patches import Rectangle

    axes_role = _detect_axes_role(ax)
    ax_w_px = max(0.0, float(getattr(ax_bb, "width", 0.0) or 0.0))
    ax_h_px = max(0.0, float(getattr(ax_bb, "height", 0.0) or 0.0))
    ax_area_pt2 = (ax_w_px * px_to_pt) * (ax_h_px * px_to_pt)
    axes_area_frac = (ax_area_pt2 / fig_area_pt2) if fig_area_pt2 > 1e-6 else 0.0

    # Collect BarContainer patches so real bars are never misclassified as decorative frames
    bar_patches: set[int] = set()
    has_barh = False
    has_barv = False
    barh_neg = False
    barh_pos = False
    bar_data_count = 0
    for cont in getattr(ax, "containers", ()):
        if isinstance(cont, BarContainer):
            orient = str(getattr(cont, "orientation", "") or "")
            if orient == "horizontal":
                has_barh = True
            elif orient == "vertical":
                has_barv = True
            for p in cont:
                bar_patches.add(id(p))
                if not p.get_visible():
                    continue
                try:
                    x0 = float(p.get_x())
                    w = float(p.get_width())
                    h = float(p.get_height())
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(x0) and math.isfinite(w) and math.isfinite(h)):
                    continue
                if abs(w) > 0 or abs(h) > 0:
                    bar_data_count += 1
                    if orient == "horizontal":
                        if min(x0, x0 + w) < -1e-6:
                            barh_neg = True
                        if max(x0, x0 + w) > 1e-6:
                            barh_pos = True

    fancy_box_count = 0
    fancy_arrow_count = 0
    nonbar_rect_centers: List[Tuple[float, float]] = []
    nonbar_rect_boxes: List[Tuple[float, float, float, float]] = []
    other_data_patches = 0
    for p in ax.patches:
        if id(p) in bar_patches or not p.get_visible():
            continue
        cls_name = p.__class__.__name__
        if cls_name in _DECORATIVE_PATCH_CLASSES:
            if "Arrow" in cls_name or "Connection" in cls_name:
                fancy_arrow_count += 1
            else:
                fancy_box_count += 1
            continue
        fc_hex, _ = _rgba_to_hex(p.get_facecolor())
        # Measure rendered patch fraction against axes bbox
        w_frac = h_frac = area_frac_ax = 0.0
        try:
            pbb = p.get_window_extent(renderer=renderer)
            if ax_w_px > 1e-6 and ax_h_px > 1e-6:
                w_frac = max(0.0, float(pbb.width)) / ax_w_px
                h_frac = max(0.0, float(pbb.height)) / ax_h_px
                area_frac_ax = w_frac * h_frac
        except (AttributeError, RuntimeError, ValueError, TypeError) as exc_art_p:
            sys.stderr.write(f"[danqing.scene_graph_v5] art-direction patch extent failed ({cls_name}): {exc_art_p}\n")
        if isinstance(p, Rectangle):
            if w_frac >= 0.85 and h_frac >= 0.85:
                continue
            if area_frac_ax >= 0.40 and (fc_hex == "NONE" or _hex_luminance(fc_hex) >= 0.88 or not ax.axison):
                continue
            if min(w_frac, h_frac) <= 0.015 and max(w_frac, h_frac) >= 0.50:
                continue
            try:
                xc = float(p.get_x()) + 0.5 * float(p.get_width())
                yc = float(p.get_y()) + 0.5 * float(p.get_height())
                if math.isfinite(xc) and math.isfinite(yc):
                    nonbar_rect_centers.append((round(xc, 4), round(yc, 4)))
                    nonbar_rect_boxes.append((round(float(p.get_x()), 4), round(float(p.get_y()), 4), round(float(p.get_width()), 4), round(float(p.get_height()), 4)))
            except (TypeError, ValueError):
                pass
            other_data_patches += 1
        else:
            if (not ax.axison) and fc_hex == "NONE" and area_frac_ax >= 0.40:
                continue
            other_data_patches += 1

    # Images & QuadMeshes
    data_images = 0
    for img in ax.images:
        if not img.get_visible():
            continue
        arr = img.get_array()
        if arr is not None and np.size(arr) > 0:
            data_images += 1

    # Collections
    data_collections = 0
    has_quadmesh = False
    has_poly_collection = False
    scatter_point_count = 0
    scatter_xy: List[Tuple[float, float]] = []
    scatter_size_var = False
    has_horiz_segments = False
    has_diag_segments = False
    for col in ax.collections:
        if not col.get_visible():
            continue
        if isinstance(col, QuadMesh):
            arr = col.get_array()
            if arr is not None and np.size(arr) > 0:
                data_collections += 1
                has_quadmesh = True
        elif isinstance(col, PathCollection):
            offs = col.get_offsets() if hasattr(col, "get_offsets") else np.empty((0, 2))
            if offs is not None and len(offs) > 0:
                col_tr = getattr(col, "get_offset_transform", lambda: None)()
                if col_tr is not None and col_tr is not ax.transData:
                    continue
                data_collections += 1
                scatter_point_count += len(offs)
                for xy in offs[:200]:
                    xf, yf = float(xy[0]), float(xy[1])
                    if math.isfinite(xf) and math.isfinite(yf):
                        scatter_xy.append((xf, yf))
                sizes = col.get_sizes() if hasattr(col, "get_sizes") else np.array([])
                if len(sizes) >= 2 and float(np.ptp(sizes)) > 1.0:
                    scatter_size_var = True
        elif isinstance(col, LineCollection):
            segs = col.get_segments() if hasattr(col, "get_segments") else []
            if len(segs) > 0:
                data_collections += 1
                for seg in segs:
                    if len(seg) >= 2:
                        dx = abs(float(seg[-1][0]) - float(seg[0][0]))
                        dy = abs(float(seg[-1][1]) - float(seg[0][1]))
                        if dy <= 1e-6 and dx > 1e-6:
                            has_horiz_segments = True
                        elif dx > 1e-6 and dy > 1e-6:
                            has_diag_segments = True
        elif isinstance(col, PolyCollection):
            paths = col.get_paths() if hasattr(col, "get_paths") else []
            if len(paths) > 0:
                data_collections += 1
                has_poly_collection = True
        else:
            # Generic non-empty collection (e.g. contour sets)
            data_collections += 1

    # Lines (excluding gridlines, hidden lines, and decorative dividers/reflines)
    grid_ids = {id(g) for g in ax.get_xgridlines()} | {id(g) for g in ax.get_ygridlines()}
    frameless = (not ax.axison) or (not any(sp.get_visible() for sp in ax.spines.values()))
    x0_lim, x1_lim = ax.get_xlim()
    y0_lim, y1_lim = ax.get_ylim()
    x_span = max(abs(float(x1_lim) - float(x0_lim)), 1e-9)
    y_span = max(abs(float(y1_lim) - float(y0_lim)), 1e-9)

    data_lines = 0
    has_step_line = False
    has_smooth_curve = False
    has_ci_curve = False
    has_horiz_whisker_line = False
    slope_line_count = 0
    marker_only_lines = 0
    for ln in ax.lines:
        if id(ln) in grid_ids or not ln.get_visible():
            continue
        lc_hex, lc_a = _rgba_to_hex(ln.get_color())
        mk = str(ln.get_marker() or "None")
        has_marker = mk not in ("None", "none", "", " ")
        if lc_hex == "NONE" and not has_marker:
            continue
        xd_raw = ln.get_xdata()
        yd_raw = ln.get_ydata()
        pts: List[Tuple[float, float]] = []
        for xv, yv in zip(xd_raw, yd_raw):
            try:
                xf, yf = float(xv), float(yv)
            except (TypeError, ValueError):
                continue
            if math.isfinite(xf) and math.isfinite(yf):
                pts.append((xf, yf))
        if not pts:
            continue
        ls = str(ln.get_linestyle() or "-").strip()
        is_flat_h = all(abs(p[1] - pts[0][1]) <= 1e-7 * y_span for p in pts)
        is_flat_v = all(abs(p[0] - pts[0][0]) <= 1e-7 * x_span for p in pts)
        if not has_marker and len(pts) == 2:
            if frameless and (is_flat_h or is_flat_v):
                continue
            if ls in ("--", ":", "-.") and (
                (is_flat_h and abs(pts[1][0] - pts[0][0]) >= 0.85 * x_span)
                or (is_flat_v and abs(pts[1][1] - pts[0][1]) >= 0.85 * y_span)
            ):
                continue
        data_lines += 1
        ds = str(ln.get_drawstyle() or "default")
        if ds.startswith("steps"):
            has_step_line = True
        if ls not in ("None", "none", "", " "):
            if len(pts) >= 15 and not is_flat_h and not is_flat_v:
                has_smooth_curve = True
            if has_poly_collection and len(pts) >= 8 and not is_flat_h and not is_flat_v:
                has_ci_curve = True
            if len(pts) == 2 and is_flat_h and abs(pts[1][0] - pts[0][0]) > 1e-6:
                has_horiz_whisker_line = True
            if 2 <= len(pts) <= 10 and not is_flat_h and not is_flat_v:
                slope_line_count += 1
        elif has_marker:
            marker_only_lines += 1

    data_primitive_count = bar_data_count + other_data_patches + data_images + data_collections + data_lines

    # Text, bullet & tabular row forensics
    text_line_count = 0
    bullet_line_count = 0
    text_line_items: List[Tuple[float, float, float, str]] = []
    for tx in ax.texts:
        if not tx.get_visible():
            continue
        raw_s = str(tx.get_text() or "")
        lines = [ln.strip() for ln in raw_s.splitlines() if ln.strip()]
        if not lines:
            continue
        text_line_count += len(lines)
        for ln_str in lines:
            if _BULLET_LINE_RE.match(ln_str):
                bullet_line_count += 1
        try:
            bb = tx.get_window_extent(renderer=renderer)
            bx0, by0, bx1, by1 = float(bb.x0) * px_to_pt, float(bb.y0) * px_to_pt, float(bb.x1) * px_to_pt, float(bb.y1) * px_to_pt
        except (RuntimeError, ValueError):
            bx0 = by0 = bx1 = by1 = 0.0
        n_l = len(lines)
        for li, ln_str in enumerate(lines):
            # Spread multi-line text vertically across its rendered bounding box (top -> bottom)
            frac = (li + 0.5) / n_l
            y_pt = by1 - frac * (by1 - by0)
            text_line_items.append((y_pt, bx0, bx1, ln_str))

    # Matplotlib ax.table(...) support
    tbl_obj_rows = 0
    tbl_row_ys: List[float] = []
    tbl_hdr_tokens: List[str] = []
    for tbl in getattr(ax, "tables", ()):
        if not tbl.get_visible():
            continue
        cells = tbl.get_celld() or {}
        row_ids = sorted({int(k[0]) for k in cells.keys()})
        if len(row_ids) > tbl_obj_rows:
            tbl_obj_rows = len(row_ids)
        hdr_r = row_ids[0] if row_ids else 0
        hdr_cells = sorted((k[1], cells[k]) for k in cells.keys() if k[0] == hdr_r)
        hdr_toks = [str(c.get_text().get_text() or "").strip() for _, c in hdr_cells]
        run_t = _longest_short_header_run(hdr_toks)
        if len(run_t) > len(tbl_hdr_tokens):
            tbl_hdr_tokens = run_t
        for r_i in row_ids:
            row_cells = [cells[k] for k in cells.keys() if k[0] == r_i]
            for c_obj in row_cells:
                ctxt = str(c_obj.get_text().get_text() or "").strip()
                if ctxt:
                    clines = [ln.strip() for ln in ctxt.splitlines() if ln.strip()]
                    bullet_line_count += sum(1 for ln_str in clines if _BULLET_LINE_RE.match(ln_str))
            if row_cells:
                try:
                    rbb = row_cells[0].get_window_extent(renderer=renderer)
                    tbl_row_ys.append(0.5 * (float(rbb.y0) + float(rbb.y1)) * px_to_pt)
                except (RuntimeError, ValueError):
                    pass

    # Cluster axes_text lines into horizontal rows
    row_clusters = _cluster_y_positions(text_line_items, tol_pt=2.5)
    multi_col_clusters = [rc for rc in row_clusters if len(rc) >= 2 or _MULTI_COL_SEP_RE.search(rc[0][3])]
    # Detect left/right-aligned single-column stacks (>= 10 rows sharing similar x anchor)
    single_col_stack_ys: List[float] = []
    if len(row_clusters) >= 10:
        left_xs = [round(rc[0][1] / 6.0) for rc in row_clusters if len(rc) == 1]
        if left_xs:
            best_bin = max(set(left_xs), key=left_xs.count)
            if left_xs.count(best_bin) >= 10:
                single_col_stack_ys = [
                    sum(it[0] for it in rc) / len(rc)
                    for rc in row_clusters
                    if len(rc) == 1 and abs(round(rc[0][1] / 6.0) - best_bin) <= 0
                ]

    aligned_row_ys: List[float] = []
    if len(multi_col_clusters) >= len(single_col_stack_ys):
        aligned_row_ys = [sum(it[0] for it in rc) / len(rc) for rc in multi_col_clusters]
    else:
        aligned_row_ys = single_col_stack_ys

    # Check yticklabels matrix/table case (e.g., 46 cohort row labels paired with >=25 text cells)
    ytick_objs = [t for t in ax.get_yticklabels() if str(t.get_text() or "").strip()]
    ytick_row_ys: List[float] = []
    if len(ytick_objs) >= 25 and text_line_count >= 25:
        for t_obj in ytick_objs:
            try:
                tbb = t_obj.get_window_extent(renderer=renderer)
                ytick_row_ys.append(0.5 * (float(tbb.y0) + float(tbb.y1)) * px_to_pt)
            except (RuntimeError, ValueError):
                pass

    table_row_count = max(tbl_obj_rows, len(aligned_row_ys), len(ytick_row_ys))
    best_ys: List[float] = []
    if table_row_count == tbl_obj_rows and len(tbl_row_ys) >= 2:
        best_ys = tbl_row_ys
    elif table_row_count == len(aligned_row_ys) and len(aligned_row_ys) >= 2:
        best_ys = aligned_row_ys
    elif table_row_count == len(ytick_row_ys) and len(ytick_row_ys) >= 2:
        best_ys = ytick_row_ys

    row_spacing_pt: Optional[float] = None
    if len(best_ys) >= 2:
        ys_sorted = sorted(best_ys)
        diffs = [ys_sorted[i + 1] - ys_sorted[i] for i in range(len(ys_sorted) - 1) if (ys_sorted[i + 1] - ys_sorted[i]) > 0.1]
        if diffs:
            diffs_sorted = sorted(diffs)
            mid = len(diffs_sorted) // 2
            row_spacing_pt = round(
                diffs_sorted[mid] if len(diffs_sorted) % 2 == 1 else 0.5 * (diffs_sorted[mid - 1] + diffs_sorted[mid]),
                2,
            )

    # Detect short cryptic column-header runs (top 3 clusters, ax.table row 0, or xticklabels)
    short_header_tokens = list(tbl_hdr_tokens)
    for rc in row_clusters[:3]:
        ordered_rc = sorted(rc, key=lambda it: it[1])
        tokens_flat: List[str] = []
        for it in ordered_rc:
            parts = re.split(r"[\s|]+", it[3].strip())
            tokens_flat.extend(p for p in parts if p)
        run = _longest_short_header_run(tokens_flat)
        if len(run) > len(short_header_tokens):
            short_header_tokens = run
    xt_toks = [str(t.get_text() or "").strip() for t in ax.get_xticklabels() if str(t.get_text() or "").strip()]
    if len(xt_toks) >= 4:
        run_xt = _longest_short_header_run(xt_toks)
        if len(run_xt) > len(short_header_tokens):
            short_header_tokens = run_xt
    if len(short_header_tokens) < 4 and table_row_count < 10:
        short_header_tokens = []

    # Deterministic chart_archetype inference
    meta_text = f"{ax.get_title() or ''} {ax.get_xlabel() or ''} {ax.get_ylabel() or ''}"
    uniq_sc_x = len({round(p[0], 3) for p in scatter_xy})
    uniq_sc_y = len({round(p[1], 3) for p in scatter_xy})
    uniq_rect_x = len({p[0] for p in nonbar_rect_centers})
    uniq_rect_y = len({p[1] for p in nonbar_rect_centers})
    # [V7 P2-7 v6.0.0]: Detect common-bottom vertical bars & stacked bars BEFORE oncoprint/1-col heatmap!
    _vbar_bottoms = [b[1] for b in nonbar_rect_boxes if b[3] > 1e-6 and b[2] > 1e-6]
    _has_common_bottom_vbar = len(nonbar_rect_boxes) >= 2 and len({round(y0, 3) for y0 in _vbar_bottoms}) == 1 and len({round(b[0], 3) for b in nonbar_rect_boxes}) >= 2
    _by_x_col: Dict[float, List[Tuple[float, float]]] = {}
    for _bx, _by, _bw, _bh in nonbar_rect_boxes:
        if _bw > 1e-6 and _bh > 1e-6:
            _by_x_col.setdefault(round(_bx, 3), []).append((_by, _by + _bh))
    _has_stacked_vbar = len(_by_x_col) >= 1 and any(
        len(ys) >= 2 and all(abs(sorted(ys)[k][1] - sorted(ys)[k + 1][0]) <= 0.05 for k in range(len(ys) - 1))
        for ys in _by_x_col.values()
    )
    if (not has_barv and not has_barh) and (_has_common_bottom_vbar or _has_stacked_vbar):
        has_barv = True
    is_oncoprint = (not has_barv and not has_barh) and len(nonbar_rect_centers) >= 6 and uniq_rect_x >= 2 and uniq_rect_y >= 2
    is_onecol_heatmap = (not has_barv and not has_barh) and len(nonbar_rect_centers) >= 2 and uniq_rect_x == 1 and uniq_rect_y >= 2
    def _is_numeric_tok(s: str) -> bool:
        try:
            float(s.replace("\u2212", "-"))
            return True
        except ValueError:
            return False

    non_num_xt = [t for t in xt_toks if not _is_numeric_tok(t)]
    non_num_yt = [str(t.get_text() or "").strip() for t in ytick_objs if not _is_numeric_tok(str(t.get_text() or "").strip())]
    is_bubble_grid = (
        not has_barv
        and not has_barh
        and scatter_point_count >= 9
        and 3 <= uniq_sc_x <= 30
        and 3 <= uniq_sc_y <= 30
        and scatter_point_count >= 2 * max(uniq_sc_x, uniq_sc_y)
        and scatter_point_count <= uniq_sc_x * uniq_sc_y + 1
        and (scatter_size_var or (len(non_num_xt) >= 3 and len(non_num_yt) >= 3))
    )

    if axes_role == "schematic":
        chart_archetype = "schematic_or_diagram"
    elif data_primitive_count == 0:
        if fancy_box_count >= 2 or fancy_arrow_count >= 1:
            chart_archetype = "schematic_or_diagram"
        else:
            chart_archetype = "text_or_table_only"
    elif data_images > 0 or has_quadmesh or is_oncoprint or is_onecol_heatmap or is_bubble_grid:
        chart_archetype = "heatmap_or_bubble"
    elif has_barh:
        chart_archetype = "butterfly_or_diverging" if (barh_neg and barh_pos) else "horizontal_forest_or_lollipop"
    elif has_barv:
        chart_archetype = "vertical_bar_or_waterfall"
    elif has_step_line or has_smooth_curve or has_ci_curve:
        chart_archetype = "curve_spline_or_km"
    elif _EMBEDDING_TEXT_RE.search(meta_text) and (scatter_point_count >= 5 or marker_only_lines > 0):
        chart_archetype = "umap_or_embedding"
    elif has_horiz_whisker_line or has_horiz_segments:
        chart_archetype = "horizontal_forest_or_lollipop"
    elif slope_line_count >= 2 or has_diag_segments:
        chart_archetype = "slope_or_trajectory"
    elif scatter_point_count > 0 or marker_only_lines > 0 or has_poly_collection:
        chart_archetype = "scatter_or_contour"
    else:
        chart_archetype = "scatter_or_contour"

    return {
        "axes_role": axes_role,
        "axes_area_frac": round(axes_area_frac, 4),
        "chart_archetype": chart_archetype,
        "data_primitive_count": int(data_primitive_count),
        "text_line_count": int(text_line_count),
        "bullet_line_count": int(bullet_line_count),
        "table_row_count": int(table_row_count),
        "row_spacing_pt": row_spacing_pt,
        "short_header_tokens": short_header_tokens,
        "has_barv": bool(has_barv),
        "has_barh": bool(has_barh),
    }


def _extract_colorbar_entry(ax: Any, ax_idx: int, renderer: Any, px_to_pt: float, scale: float) -> Dict[str, Any]:
    """Capture colorbar title/label/text and tick-label bboxes without polluting primary panel alignment."""
    try:
        cb_bb = ax.get_window_extent(renderer=renderer)
        cb_w_px = max(0.0, float(cb_bb.width))
        cb_h_px = max(0.0, float(cb_bb.height))
        cb_bb_pt = [
            round(float(cb_bb.x0) * px_to_pt, 2),
            round(float(cb_bb.y0) * px_to_pt, 2),
            round(float(cb_bb.x1) * px_to_pt, 2),
            round(float(cb_bb.y1) * px_to_pt, 2),
        ]
    except (RuntimeError, ValueError):
        cb_w_px = cb_h_px = 0.0
        cb_bb_pt = [0.0, 0.0, 0.0, 0.0]

    def _text_entries(tx: Any, role: str) -> List[Dict[str, Any]]:
        if tx is None or not tx.get_visible():
            return []
        raw_t = str(tx.get_text() or "").strip()
        if not raw_t:
            return []
        rot = round(float(tx.get_rotation() or 0.0), 2)
        fs = float(tx.get_fontsize() or 0.0)
        eff_pt = round(fs * scale, 2)
        try:
            bb = tx.get_window_extent(renderer=renderer)
            bx0, by0, bx1, by1 = float(bb.x0) * px_to_pt, float(bb.y0) * px_to_pt, float(bb.x1) * px_to_pt, float(bb.y1) * px_to_pt
        except (RuntimeError, ValueError):
            return []
        lines = [ln for ln in raw_t.splitlines() if ln.strip()]
        if len(lines) <= 1 or abs(rot) >= 1.0:
            return [{
                "role": role,
                "text": raw_t,
                "rotation": rot,
                "eff_font_pt": eff_pt,
                "bbox_pt": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
            }]
        # Per-line tight horizontal bboxes for multi-line unrotated colorbar headers (e.g. "Δρ\n(±0.85)")
        from matplotlib.textpath import TextPath as _MplTextPath

        fp = tx.get_fontproperties()
        ha = str(tx.get_horizontalalignment() or "left").lower()
        line_h = max(0.5, (by1 - by0) / float(len(lines)))
        out_rows: List[Dict[str, Any]] = []
        for li, ltxt in enumerate(lines):
            ly1 = by1 - li * line_h
            ly0 = by1 - (li + 1) * line_h
            try:
                l_w = float(_MplTextPath((0.0, 0.0), ltxt, size=max(fs * scale, 0.5), prop=fp).get_extents().width)
            except (RuntimeError, ValueError):
                l_w = bx1 - bx0
            l_w = max(0.5, min(l_w, bx1 - bx0))
            if ha == "center":
                lx0 = 0.5 * (bx0 + bx1) - 0.5 * l_w
                lx1 = lx0 + l_w
            elif ha == "right":
                lx1 = bx1
                lx0 = lx1 - l_w
            else:
                lx0 = bx0
                lx1 = lx0 + l_w
            out_rows.append({
                "role": role,
                "text": ltxt,
                "rotation": rot,
                "eff_font_pt": eff_pt,
                "bbox_pt": [round(lx0, 2), round(ly0, 2), round(lx1, 2), round(ly1, 2)],
            })
        return out_rows

    titles: List[Dict[str, Any]] = []
    titles.extend(_text_entries(getattr(ax, "title", None), "colorbar_title"))
    if getattr(ax, "xaxis", None) is not None:
        titles.extend(_text_entries(getattr(ax.xaxis, "label", None), "colorbar_xlabel"))
    if getattr(ax, "yaxis", None) is not None:
        titles.extend(_text_entries(getattr(ax.yaxis, "label", None), "colorbar_ylabel"))
    for tx_extra in getattr(ax, "texts", ()):
        titles.extend(_text_entries(tx_extra, "colorbar_text"))

    tick_labels: List[Dict[str, Any]] = []
    for tl in ax.get_xticklabels():
        tick_labels.extend(_text_entries(tl, "xticklabel"))
    for tl in ax.get_yticklabels():
        tick_labels.extend(_text_entries(tl, "yticklabel"))

    return {
        "axes_index": ax_idx,
        "axes_bbox_pt": cb_bb_pt,
        "orientation": "horizontal" if cb_w_px >= cb_h_px else "vertical",
        "titles": titles,
        "tick_labels": tick_labels,
    }


def extract_scene_graph_v1(
    fig: Any,
    *,
    dpi: float | None = None,
    target_width_in: float | None = None,
    bound_fact_ids: Optional[Sequence[str]] = None,
    output_sha256: str = "",
    output_png_sha256: str = "",
    output_file: str = "",
    contract_version: str = "5.1.0",
) -> Dict[str, Any]:
    """Introspect a live Matplotlib Figure and emit a validated `triad.scene_graph.v1` dict."""
    from matplotlib.collections import PathCollection, QuadMesh
    from matplotlib.container import BarContainer, ErrorbarContainer
    from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

    renderer = _ensure_renderer(fig)
    fig_w, fig_h = (float(x) for x in fig.get_size_inches())
    eff_dpi = float(dpi if (dpi and dpi > 0) else fig.dpi)
    scale = (float(target_width_in) / fig_w) if (target_width_in and fig_w > 0) else 1.0
    px_to_pt = (72.0 / float(fig.dpi)) * scale
    fig_area_pt2 = max(1e-6, (fig_w * scale * 72.0) * (fig_h * scale * 72.0))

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

    def _add_cmap_stops(mappable: Any) -> None:
        cmap = getattr(mappable, "cmap", None)
        if cmap is None:
            return
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            try:
                hx, _ = _rgba_to_hex(cmap(frac))
                _add_palette(hx)
            except (TypeError, ValueError):
                continue

    # [P0-3 v5.4.0]: Collect figure-level background patches before iterating axes
    fig_bg_patches: List[Tuple[float, float, int, List[float], str, float]] = []
    _global_bg_ord = 0
    for fp in getattr(fig, "patches", ()):
        if not fp.get_visible():
            continue
        pfc_f, pfa_f = _rgba_to_hex(fp.get_facecolor())
        if pfc_f == "NONE" or pfa_f <= 0.05:
            continue
        try:
            fbb_f = fp.get_window_extent(renderer=renderer)
            if (float(fbb_f.width) * float(fbb_f.height) * (px_to_pt ** 2)) >= 0.96 * fig_area_pt2 and pfc_f == "#FFFFFF":
                continue
            f_bb_pt = [
                round(float(fbb_f.x0) * px_to_pt, 2),
                round(float(fbb_f.y0) * px_to_pt, 2),
                round(float(fbb_f.x1) * px_to_pt, 2),
                round(float(fbb_f.y1) * px_to_pt, 2),
            ]
            fig_bg_patches.append((-1e9, float(fp.get_zorder() or 0.0), _global_bg_ord, f_bb_pt, pfc_f, float(pfa_f)))
            _global_bg_ord += 1
        except (RuntimeError, ValueError):
            continue

    all_ax_bg_entries: Dict[int, List[Tuple[float, float, int, List[float], str, float]]] = {}
    ax_text_meta_by_idx: Dict[int, List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], float, float, float, str, float, float, str]]] = {}
    axes_payload: List[Dict[str, Any]] = []
    colorbar_axes: List[Dict[str, Any]] = []
    panel_header_boxes_pt: List[Dict[str, Any]] = []
    for ax_idx, ax in enumerate(getattr(fig, "axes", ())):
        # Keep pure colorbar axes excluded from primary data panels, but record title/tick geometry separately
        if getattr(ax, "_colorbar", None) is not None or str(ax.get_label() or "") == "<colorbar>":
            colorbar_axes.append(_extract_colorbar_entry(ax, ax_idx, renderer, px_to_pt, scale))
            continue
        if not ax.get_visible() or getattr(ax, "_danqing_zoom_inset", False):
            continue
        try:
            ax_bb = ax.get_window_extent(renderer=renderer)
            ax_w_px = max(0.0, float(ax_bb.width))
            ax_h_px = max(0.0, float(ax_bb.height))
            bbox_pt = [
                round(float(ax_bb.x0) * px_to_pt, 2),
                round(float(ax_bb.y0) * px_to_pt, 2),
                round(float(ax_bb.x1) * px_to_pt, 2),
                round(float(ax_bb.y1) * px_to_pt, 2),
            ]
        except (RuntimeError, ValueError):
            ax_w_px = ax_h_px = 0.0
            bbox_pt = [0.0, 0.0, 0.0, 0.0]

        hatched_patches: List[Dict[str, Any]] = []
        scalar_mappables: List[Dict[str, Any]] = []
        data_artist_styles: List[Dict[str, Any]] = []
        text_nodes: List[Dict[str, Any]] = []
        plotted_points: List[Dict[str, Any]] = []
        arrows: List[Dict[str, Any]] = []
        annotation_arrows_pt: List[Dict[str, Any]] = []
        boxes: List[Dict[str, Any]] = []
        bars_pt: List[Dict[str, Any]] = []
        bg_patches: List[Tuple[float, int, List[float], str, float]] = []
        _bg_order = 0
        heatmap_cells: List[Dict[str, Any]] = []
        heatmap_cell_text_contrasts: List[Dict[str, Any]] = []
        colored_text_contrasts: List[Dict[str, Any]] = []
        nontext_stroke_contrasts: List[Dict[str, Any]] = []
        curve_polylines_pt: List[Dict[str, Any]] = []
        whisker_segments_pt: List[Dict[str, Any]] = []
        diamond_patches_pt: List[Dict[str, Any]] = []
        ref_lines_pt: List[Dict[str, Any]] = []
        leader_line_segments: List[Dict[str, Any]] = []
        elbow_segments_pt: List[Dict[str, Any]] = []
        rug_ticks_pt: List[Dict[str, Any]] = []
        legend_bboxes_pt: List[List[float]] = []
        legend_meta: List[Dict[str, Any]] = []
        errorbars: List[Dict[str, Any]] = []
        _seen_unlabeled_das: set[Tuple[str, str, str, str]] = set()

        xl0_lim, xl1_lim = ax.get_xlim()
        yl0_lim, yl1_lim = ax.get_ylim()
        x_span_lim = max(abs(float(xl1_lim) - float(xl0_lim)), 1e-9)
        y_span_lim = max(abs(float(yl1_lim) - float(yl0_lim)), 1e-9)
        x_min_lim, x_max_lim = min(float(xl0_lim), float(xl1_lim)), max(float(xl0_lim), float(xl1_lim))
        y_min_lim, y_max_lim = min(float(yl0_lim), float(yl1_lim)), max(float(yl0_lim), float(yl1_lim))
        ax_x0_pt, ax_y0_pt, ax_x1_pt, ax_y1_pt = bbox_pt
        ax_w_pt = max(ax_x1_pt - ax_x0_pt, 1.0)
        ax_h_pt = max(ax_y1_pt - ax_y0_pt, 1.0)

        def _check_spine_hit(px0: float, py0: float, px1: float, py1: float, orient: str) -> Tuple[bool, str]:
            # Flag whisker hitting/crossing the visible axes edge (only when endpoints span significant length)
            if orient == "h" and abs(px1 - px0) >= 1.5:
                if min(px0, px1) <= ax_x0_pt + 0.6 and max(px0, px1) > ax_x0_pt + 1.5:
                    return True, "left"
                if max(px0, px1) >= ax_x1_pt - 0.6 and min(px0, px1) < ax_x1_pt - 1.5:
                    return True, "right"
            if orient == "v" and abs(py1 - py0) >= 1.5:
                if min(py0, py1) <= ax_y0_pt + 0.6 and max(py0, py1) > ax_y0_pt + 1.5:
                    return True, "bottom"
                if max(py0, py1) >= ax_y1_pt - 0.6 and min(py0, py1) < ax_y1_pt - 1.5:
                    return True, "top"
            return False, ""

        bar_patch_ids: set[int] = set()
        for cont in getattr(ax, "containers", ()):
            if isinstance(cont, BarContainer):
                for bp in cont:
                    bar_patch_ids.add(id(bp))

        # Collect fact ids attached at axes level
        for fid in _artist_fact_ids(ax):
            if fid not in seen_pf:
                seen_pf.add(fid)
                plotted_fact_ids.append(fid)

        # 1. Patches (bars, boxes, arrows, polygons)
        for p in ax.patches:
            if not p.get_visible():
                continue
            fc_hex, fc_a = _rgba_to_hex(p.get_facecolor())
            ec_hex, ec_a = _rgba_to_hex(p.get_edgecolor())
            hatch = str(p.get_hatch() or "").strip()
            lbl = str(p.get_label() or "").strip()
            _add_palette(fc_hex)
            if hatch:
                eff_fc = "#FFFFFF" if fc_hex == "NONE" else fc_hex
                # edgecolor='none' or alpha=0 renders invisible hatch strokes!
                de_h = 0.0 if (ec_hex == "NONE" or ec_a <= 1e-4) else _delta_e_oklab(eff_fc, ec_hex)
                hatched_patches.append(
                    {
                        "facecolor_hex": eff_fc,
                        "edgecolor_hex": ec_hex,
                        "hatch": hatch,
                        "deltaE_oklab": round(de_h, 2),
                        "label": lbl,
                    }
                )
            if isinstance(p, (FancyArrowPatch, ConnectionPatch)):
                p_gid = ""
                p_role = ""
                p_dq_role = ""
                try:
                    p_gid = str(p.get_gid() or "").strip()
                    p_role = str(getattr(p, "_danqing_role", "") or "").strip()
                    p_is_ldr, p_dq_role = _parse_dq_gid_role(p)
                    if p_dq_role:
                        p_role = p_dq_role
                    tr_p = p.get_transform()
                    if hasattr(p, "_posA_posB") and p._posA_posB is not None:
                        pA, pB = p._posA_posB
                        sp_disp = tr_p.transform(pA)
                        ep_disp = tr_p.transform(pB)
                    else:
                        path_obj_p = p.get_path()
                        path_verts_p = path_obj_p.vertices if path_obj_p is not None else None
                        if path_verts_p is not None and len(path_verts_p) >= 2:
                            sp_disp = tr_p.transform(path_verts_p[0])
                            ep_disp = tr_p.transform(path_verts_p[-1])
                        else:
                            if isinstance(p, FancyArrowPatch) and (p_role == "transition_arrow" or p_gid.startswith("dq:transition_arrow")):
                                arrows.append({
                                    "role": "transition_arrow",
                                    "gid": p_gid,
                                    "rendered_length_pt": None,
                                    "shaft_cos": None,
                                    "shaft_check_error": "EMPTY_DISPLAY_PATH",
                                    "shaft_inverted_or_collapsed": True,
                                })
                            continue
                    sp_x, sp_y = float(sp_disp[0]), float(sp_disp[1])
                    ep_x, ep_y = float(ep_disp[0]), float(ep_disp[1])
                    sp_x_pt, sp_y_pt = sp_x * px_to_pt, sp_y * px_to_pt
                    ep_x_pt, ep_y_pt = ep_x * px_to_pt, ep_y * px_to_pt
                    disp_finite = all(
                        math.isfinite(v)
                        for v in (sp_x, sp_y, ep_x, ep_y, sp_x_pt, sp_y_pt, ep_x_pt, ep_y_pt)
                    )
                    a_col_p, a_ca_p = _rgba_to_hex(p.get_edgecolor())
                    eff_ap_p = _eff_artist_alpha(p, a_ca_p)
                    ar_entry: Dict[str, Any] = {
                        "start_pt": [round(sp_x_pt, 2), round(sp_y_pt, 2)] if disp_finite else None,
                        "end_pt": [round(ep_x_pt, 2), round(ep_y_pt, 2)] if disp_finite else None,
                        "label": lbl,
                        "color_hex": a_col_p,
                        "alpha": round(eff_ap_p, 3),
                        "zorder": round(float(p.get_zorder() or 0.0), 2),
                        "gid": p_gid,
                        "role": p_role or ("leader" if p_is_ldr else "arrow"),
                        "is_leader": bool(p_is_ldr),
                    }
                    # Check shaft inversion / collapse for FancyArrowPatch transitions using rendered post-shrink path + shrink bounds
                    if isinstance(p, FancyArrowPatch) and (p_role == "transition_arrow" or p_gid.startswith("dq:transition_arrow")):
                        ux = ep_x - sp_x
                        uy = ep_y - sp_y
                        fig_dpi = float(getattr(fig, "dpi", 72.0) or 72.0)
                        raw_dist_pt = math.hypot(ux, uy) * (72.0 / max(fig_dpi, 1.0)) if disp_finite else float("nan")
                        shrink_sum_pt = float(getattr(p, "shrinkA", 0.0) or 0.0) + float(getattr(p, "shrinkB", 0.0) or 0.0)
                        if not (disp_finite and math.isfinite(raw_dist_pt) and math.isfinite(shrink_sum_pt)):
                            ar_entry["span_pt"] = None
                            ar_entry["shrink_sum_pt"] = None
                            ar_entry["rendered_length_pt"] = None
                            ar_entry["shaft_cos"] = None
                            ar_entry["shaft_check_error"] = "NON_FINITE_COORDS"
                            ar_entry["shaft_inverted_or_collapsed"] = True
                        else:
                            shrink_exceeds = (raw_dist_pt <= 1e-6) or (shrink_sum_pt >= 0.85 * raw_dist_pt)
                            ar_entry["span_pt"] = round(raw_dist_pt, 3)
                            ar_entry["shrink_sum_pt"] = round(shrink_sum_pt, 3)
                            try:
                                path_fn = getattr(p, "_get_path_in_displaycoord", None) or getattr(p, "get_path_in_displaycoord", None)
                                if path_fn is None:
                                    raise AttributeError("FancyArrowPatch missing _get_path_in_displaycoord")
                                res_disp = path_fn()
                                dp_obj = res_disp[0] if isinstance(res_disp, tuple) else res_disp
                                # Matplotlib 3.x returns (list[Path], list[bool]) where subpath[0] is the shaft.
                                if isinstance(dp_obj, (list, tuple)):
                                    shaft_path = dp_obj[0] if dp_obj else None
                                else:
                                    shaft_path = dp_obj
                                dv = shaft_path.vertices if shaft_path is not None else None
                                if dv is not None and len(dv) >= 2:
                                    rx = float(dv[-1][0]) - float(dv[0][0])
                                    ry = float(dv[-1][1]) - float(dv[0][1])
                                    r_len_pt = math.hypot(rx, ry) * px_to_pt
                                    dot = ux * rx + uy * ry
                                    u_norm = math.hypot(ux, uy)
                                    r_norm = math.hypot(rx, ry)
                                    cos_val = (dot / (u_norm * r_norm)) if (u_norm > 1e-9 and r_norm > 1e-9) else -1.0
                                    coords_finite = (
                                        math.isfinite(r_len_pt)
                                        and math.isfinite(dot)
                                        and math.isfinite(cos_val)
                                    )
                                    sub_inverted = False
                                    for k in range(len(dv) - 1):
                                        kx0, ky0 = float(dv[k][0]), float(dv[k][1])
                                        kx1, ky1 = float(dv[k + 1][0]), float(dv[k + 1][1])
                                        skx = kx1 - kx0
                                        sky = ky1 - ky0
                                        if not (
                                            math.isfinite(kx0)
                                            and math.isfinite(ky0)
                                            and math.isfinite(kx1)
                                            and math.isfinite(ky1)
                                            and math.isfinite(skx)
                                            and math.isfinite(sky)
                                        ):
                                            coords_finite = False
                                            break
                                        if (ux * skx + uy * sky) < -1e-6:
                                            sub_inverted = True
                                            break
                                    if not coords_finite:
                                        ar_entry["rendered_length_pt"] = None
                                        ar_entry["shaft_cos"] = None
                                        ar_entry["shaft_check_error"] = "NON_FINITE_COORDS"
                                        ar_entry["shaft_inverted_or_collapsed"] = True
                                    else:
                                        ar_entry["rendered_length_pt"] = round(r_len_pt, 3)
                                        ar_entry["shaft_cos"] = round(cos_val, 4)
                                        ar_entry["shaft_inverted_or_collapsed"] = bool(
                                            shrink_exceeds or sub_inverted or (r_len_pt < 0.5) or (dot < -1e-6)
                                        )
                                else:
                                    ar_entry["rendered_length_pt"] = None
                                    ar_entry["shaft_cos"] = None
                                    ar_entry["shaft_check_error"] = "EMPTY_DISPLAY_PATH"
                                    ar_entry["shaft_inverted_or_collapsed"] = True
                            except (AttributeError, TypeError, ValueError, RuntimeError) as exc_ar:
                                ar_entry["rendered_length_pt"] = None
                                ar_entry["shaft_cos"] = None
                                ar_entry["shaft_check_error"] = str(exc_ar)
                                ar_entry["shaft_inverted_or_collapsed"] = True
                    arrows.append(ar_entry)
                except (AttributeError, RuntimeError, ValueError, TypeError, IndexError) as exc_outer_ar:
                    if not p_gid:
                        try:
                            p_gid = str(p.get_gid() or "").strip()
                        except (AttributeError, TypeError):
                            p_gid = ""
                    if not p_role:
                        try:
                            p_role = str(getattr(p, "_danqing_role", "") or "").strip()
                        except (AttributeError, TypeError):
                            p_role = ""
                    sys.stderr.write(
                        f"[danqing.scene_graph_v5] arrow extraction failed (gid={p_gid!r}): {exc_outer_ar}\n"
                    )
                    if p_role == "transition_arrow" or p_dq_role == "transition_arrow" or p_gid.startswith("dq:transition_arrow"):
                        arrows.append({
                            "role": "transition_arrow",
                            "gid": p_gid,
                            "rendered_length_pt": None,
                            "shaft_cos": None,
                            "shaft_check_error": str(exc_outer_ar),
                            "shaft_inverted_or_collapsed": True,
                        })
            elif isinstance(p, (FancyBboxPatch, Rectangle, Polygon)):
                try:
                    pbb = p.get_window_extent(renderer=renderer)
                    pw_frac = float(pbb.width) / max(ax_w_px, 1e-6)
                    ph_frac = float(pbb.height) / max(ax_h_px, 1e-6)
                    p_bb_pt = [
                        round(float(pbb.x0) * px_to_pt, 2),
                        round(float(pbb.y0) * px_to_pt, 2),
                        round(float(pbb.x1) * px_to_pt, 2),
                        round(float(pbb.y1) * px_to_pt, 2),
                    ]
                    p_z = float(p.get_zorder() or 0.0)
                    if fc_hex != "NONE" and fc_a > 0.05:
                        bg_patches.append((p_z, _bg_order, p_bb_pt, fc_hex, float(fc_a)))
                        _bg_order += 1
                    if id(p) in bar_patch_ids or str(getattr(p, "_danqing_role", "") or "").lower() == "bar" or str(p.get_gid() or "").lower() == "bar":
                        bars_pt.append(
                            {
                                "bbox_pt": p_bb_pt,
                                "facecolor_hex": fc_hex,
                                "edgecolor_hex": ec_hex,
                                "alpha": round(fc_a, 3),
                                "zorder": round(p_z, 2),
                                "label": lbl,
                            }
                        )
                    elif isinstance(p, (FancyBboxPatch, Rectangle)) and not (pw_frac >= 0.85 and ph_frac >= 0.85) and fc_hex != "NONE" and fc_a > 0.05:
                        boxes.append(
                            {
                                "bbox_pt": p_bb_pt,
                                "facecolor_hex": fc_hex,
                                "alpha": round(fc_a, 3),
                                "zorder": round(p_z, 2),
                                "label": lbl,
                            }
                        )
                    elif isinstance(p, Polygon):
                        try:
                            verts_raw = np.asarray(p.get_xy(), dtype=float)
                            if len(verts_raw) >= 5 and np.allclose(verts_raw[0], verts_raw[-1]):
                                verts_raw = verts_raw[:-1]
                            if len(verts_raw) == 4:
                                v_disp = p.get_transform().transform(verts_raw) * px_to_pt
                                xs_d, ys_d = v_disp[:, 0], v_disp[:, 1]
                                w_d, h_d = float(xs_d.max() - xs_d.min()), float(ys_d.max() - ys_d.min())
                                if w_d > 0.8 and h_d > 0.8 and not (pw_frac >= 0.85 and ph_frac >= 0.85):
                                    mx_d, my_d = 0.5 * (xs_d.max() + xs_d.min()), 0.5 * (ys_d.max() + ys_d.min())
                                    nv_d = int(np.sum((np.abs(xs_d - mx_d) < 0.15 * w_d) & (np.abs(ys_d - my_d) > 0.35 * h_d)))
                                    nh_d = int(np.sum((np.abs(ys_d - my_d) < 0.15 * h_d) & (np.abs(xs_d - mx_d) > 0.35 * w_d)))
                                    if nv_d == 2 and nh_d == 2:
                                        lw_d = float(getattr(p, "get_linewidth", lambda: 0.0)() or 0.0)
                                        diamond_patches_pt.append(
                                            {
                                                "vertices_pt": [[round(float(vx), 3), round(float(vy), 3)] for vx, vy in v_disp],
                                                "bbox_pt": [round(float(xs_d.min()), 3), round(float(ys_d.min()), 3), round(float(xs_d.max()), 3), round(float(ys_d.max()), 3)],
                                                "linewidth_pt": round(lw_d, 3),
                                                "facecolor_hex": fc_hex,
                                                "edgecolor_hex": ec_hex,
                                                "label": lbl,
                                            }
                                        )
                        except (AttributeError, TypeError, ValueError, RuntimeError):
                            pass
                except (RuntimeError, ValueError):
                    pass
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

        # 2. BarContainer & ErrorbarContainer
        eb_lc_ids: set[int] = set()
        for cont in getattr(ax, "containers", ()):
            clbl = str(cont.get_label() or "").strip()
            if isinstance(cont, ErrorbarContainer):
                dline, caplines, barlinecols = cont.lines
                n_pts_eb = len(dline.get_xdata()) if dline is not None and hasattr(dline, "get_xdata") else 0
                has_caps = bool(caplines)
                errorbars.append(
                    {
                        "label": clbl,
                        "n_points": int(n_pts_eb),
                        "has_caps": has_caps,
                        "n_barlinecols": len(barlinecols or ()),
                    }
                )
                for blc in (barlinecols or ()):
                    eb_lc_ids.add(id(blc))
                    lc_hex_eb, lc_ca_eb = _first_color_hex(blc.get_colors()) if hasattr(blc, "get_colors") else ("NONE", 0.0)
                    eff_eb_a = _eff_artist_alpha(blc, lc_ca_eb)
                    eb_z = float(blc.get_zorder() or 0.0)
                    eb_lws = blc.get_linewidths() if hasattr(blc, "get_linewidths") else ()
                    eb_lw_pt = round(float(eb_lws[0]), 3) if len(eb_lws) > 0 else 0.0
                    for seg in (blc.get_segments() if hasattr(blc, "get_segments") else ()):
                        if len(seg) < 2:
                            continue
                        try:
                            sp0 = ax.transData.transform((float(seg[0][0]), float(seg[0][1])))
                            sp1 = ax.transData.transform((float(seg[-1][0]), float(seg[-1][1])))
                        except (TypeError, ValueError):
                            continue
                        px0, py0 = float(sp0[0]) * px_to_pt, float(sp0[1]) * px_to_pt
                        px1, py1 = float(sp1[0]) * px_to_pt, float(sp1[1]) * px_to_pt
                        orient = "h" if abs(py1 - py0) <= 0.8 else ("v" if abs(px1 - px0) <= 0.8 else "d")
                        if orient in ("h", "v"):
                            hit, hside = _check_spine_hit(px0, py0, px1, py1, orient)
                            whisker_segments_pt.append({
                                "orientation": orient,
                                "p0_pt": [round(px0, 2), round(py0, 2)],
                                "p1_pt": [round(px1, 2), round(py1, 2)],
                                "hits_spine_lim": bool(hit),
                                "side": hside,
                                "label": clbl,
                                "color_hex": lc_hex_eb,
                                "alpha": round(eff_eb_a, 3),
                                "zorder": round(eb_z, 2),
                                "linewidth_pt": eb_lw_pt,
                                "is_leader": False,
                                "role": "whisker",
                                "from_errorbar_container": True,
                            })
                continue
            if clbl and not clbl.startswith("_") and len(cont) > 0:
                p0 = next((pp for pp in cont if hasattr(pp, "get_visible") and pp.get_visible()), cont[0])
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
                            "n_points": sum(1 for pp in cont if not hasattr(pp, "get_visible") or pp.get_visible()),
                        }
                    )

        # 3. Collections (scatter, pcolormesh, PolyCollection)
        for col in ax.collections:
            if not col.get_visible():
                continue
            fc_hex, fc_a = _first_color_hex(col.get_facecolors())
            ec_hex, ec_a = _first_color_hex(col.get_edgecolors())
            hatch = str(getattr(col, "get_hatch", lambda: "")() or "").strip()
            lbl = str(col.get_label() or "").strip()
            _add_palette(fc_hex)
            if hatch:
                eff_fc = "#FFFFFF" if fc_hex == "NONE" else fc_hex
                de_h = 0.0 if (ec_hex == "NONE" or ec_a <= 1e-4) else _delta_e_oklab(eff_fc, ec_hex)
                hatched_patches.append(
                    {
                        "facecolor_hex": eff_fc,
                        "edgecolor_hex": ec_hex,
                        "hatch": hatch,
                        "deltaE_oklab": round(de_h, 2),
                        "label": lbl,
                    }
                )
            arr = col.get_array() if hasattr(col, "get_array") else None
            if arr is not None and np.size(arr) > 0:
                vals = _to_masked_nan_float(arr)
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
                    _add_cmap_stops(col)
            mk_col = _extract_marker_from_path_collection(col) if isinstance(col, PathCollection) else "collection"
            from matplotlib.collections import LineCollection as _LC

            if isinstance(col, _LC) and id(col) not in eb_lc_ids:
                lc_hex_c, _ = _first_color_hex(col.get_colors()) if hasattr(col, "get_colors") else ("NONE", 0.0)
                segs_c = col.get_segments() if hasattr(col, "get_segments") else []
                short_edge_ticks: List[Dict[str, Any]] = []
                for seg in segs_c:
                    if len(seg) < 2:
                        continue
                    try:
                        sp0 = ax.transData.transform((float(seg[0][0]), float(seg[0][1])))
                        sp1 = ax.transData.transform((float(seg[-1][0]), float(seg[-1][1])))
                    except (TypeError, ValueError):
                        continue
                    px0, py0 = float(sp0[0]) * px_to_pt, float(sp0[1]) * px_to_pt
                    px1, py1 = float(sp1[0]) * px_to_pt, float(sp1[1]) * px_to_pt
                    seg_len = math.hypot(px1 - px0, py1 - py0)
                    orient = "h" if abs(py1 - py0) <= 0.8 else ("v" if abs(px1 - px0) <= 0.8 else "d")
                    if orient in ("h", "v") and seg_len >= 1.5:
                        near_bot = max(py0, py1) <= ax_y0_pt + 0.22 * ax_h_pt
                        near_top = min(py0, py1) >= ax_y1_pt - 0.22 * ax_h_pt
                        near_left = max(px0, px1) <= ax_x0_pt + 0.22 * ax_w_pt
                        if seg_len <= 14.0 and ((orient == "v" and (near_bot or near_top)) or (orient == "h" and near_left)):
                            short_edge_ticks.append({
                                "p0_pt": [round(px0, 2), round(py0, 2)],
                                "p1_pt": [round(px1, 2), round(py1, 2)],
                                "label": lbl,
                            })
                        elif seg_len >= 6.0:
                            elbow_segments_pt.append({
                                "p0_pt": [round(px0, 2), round(py0, 2)],
                                "p1_pt": [round(px1, 2), round(py1, 2)],
                                "kind": "lc",
                                "color_hex": lc_hex_c,
                            })
                if len(short_edge_ticks) >= 3:
                    rug_ticks_pt.extend(short_edge_ticks)
            if isinstance(col, PathCollection) or col.__class__.__name__ in ("CircleCollection", "EllipseCollection"):
                col_tr = getattr(col, "get_offset_transform", lambda: None)()
                offs = col.get_offsets() if hasattr(col, "get_offsets") else np.empty((0, 2))
                # [P1-7 v5.4.0]: Always sample multi-color PathCollection palettes even when len(offs) > 400
                if offs is not None and len(offs) > 400:
                    fcs_big = col.get_facecolors()
                    ecs_big = col.get_edgecolors()
                    step_fc = max(1, len(fcs_big) // 160) if len(fcs_big) else 1
                    for bi in range(0, len(fcs_big), step_fc):
                        bfc, _ = _first_color_hex(fcs_big[bi : bi + 1])
                        _add_palette(bfc)
                    step_ec = max(1, len(ecs_big) // 160) if len(ecs_big) else 1
                    for bi in range(0, len(ecs_big), step_ec):
                        bec, _ = _first_color_hex(ecs_big[bi : bi + 1])
                        _add_palette(bec)
                if offs is not None and len(offs) > 0 and (col_tr is None or col_tr is ax.transData) and len(offs) <= 400:
                    sizes = col.get_sizes() if hasattr(col, "get_sizes") else np.array([])
                    col_trs = col.get_transforms() if hasattr(col, "get_transforms") else ()
                    col_paths = col.get_paths() if hasattr(col, "get_paths") else ()
                    fcs_arr = col.get_facecolors()
                    ecs_arr = col.get_edgecolors()
                    pt_labels = getattr(col, "_danqing_point_labels", None)
                    for row_i, xy in enumerate(offs):
                        xf, yf = float(xy[0]), float(xy[1])
                        if not (math.isfinite(xf) and math.isfinite(yf)):
                            continue
                        xp, yp = ax.transData.transform((xf, yf))
                        s_val = float(sizes[row_i]) if len(sizes) > row_i else (float(sizes[0]) if len(sizes) else 0.0)
                        if s_val > 0.0:
                            r_pt = 0.5 * math.sqrt(s_val)
                        elif len(col_paths) > 0:
                            try:
                                p_obj = col_paths[row_i] if len(col_paths) > row_i else col_paths[0]
                                vs = np.asarray(p_obj.vertices, dtype=float)
                                if len(col_trs) > 0:
                                    t_mat = np.asarray(col_trs[row_i] if len(col_trs) > row_i else col_trs[0], dtype=float)
                                    hom = np.column_stack([vs, np.ones(len(vs))])
                                    v_px = (hom @ t_mat.T)[:, :2]
                                    r_pt = 0.25 * ((float(v_px[:, 0].max() - v_px[:, 0].min())) + (float(v_px[:, 1].max() - v_px[:, 1].min()))) * px_to_pt
                                else:
                                    r_pt = 0.25 * ((float(vs[:, 0].max() - vs[:, 0].min())) + (float(vs[:, 1].max() - vs[:, 1].min())))
                            except (TypeError, ValueError, IndexError):
                                r_pt = 0.0
                        else:
                            r_pt = 0.0
                        p_fc, p_fca = _first_color_hex(fcs_arr[row_i : row_i + 1]) if len(fcs_arr) > row_i else (fc_hex, fc_a)
                        p_ec, p_eca = _first_color_hex(ecs_arr[row_i : row_i + 1]) if len(ecs_arr) > row_i else (ec_hex, ec_a)
                        eff_pt_a = _eff_artist_alpha(col, max(float(p_fca), float(p_eca)))
                        col_lws = col.get_linewidths() if hasattr(col, "get_linewidths") else ()
                        pt_lw = float(col_lws[row_i]) if len(col_lws) > row_i else (float(col_lws[0]) if len(col_lws) else 0.0)
                        _add_palette(p_fc)
                        p_lbl = ""
                        if isinstance(pt_labels, (list, tuple)) and row_i < len(pt_labels):
                            p_lbl = str(pt_labels[row_i] or "").strip()
                        elif lbl and not lbl.startswith("_") and len(offs) == 1:
                            p_lbl = lbl
                        plotted_points.append(
                            {
                                "x_pt": round(float(xp) * px_to_pt, 2),
                                "y_pt": round(float(yp) * px_to_pt, 2),
                                "x_data": round(xf, 4),
                                "y_data": round(yf, 4),
                                "r_pt": round(r_pt, 2),
                                "style_key": f"{mk_col}|{p_fc}|{p_ec}|{hatch}",
                                "label": p_lbl,
                                "marker": mk_col,
                                "facecolor_hex": p_fc,
                                "edgecolor_hex": p_ec,
                                "alpha": round(eff_pt_a, 3),
                                "zorder": round(float(col.get_zorder() or 0.0), 2),
                                "linewidth_pt": round(pt_lw, 3),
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
            elif isinstance(col, PathCollection):
                offs_u = col.get_offsets() if hasattr(col, "get_offsets") else np.empty((0, 2))
                fcs_u = col.get_facecolors()
                ecs_u = col.get_edgecolors()
                for ui in range(len(offs_u)):
                    ufc, _ = _first_color_hex(fcs_u[ui : ui + 1]) if len(fcs_u) > ui else (fc_hex, fc_a)
                    uec, _ = _first_color_hex(ecs_u[ui : ui + 1]) if len(ecs_u) > ui else (ec_hex, ec_a)
                    usig = (mk_col, ufc, uec, hatch)
                    if usig not in _seen_unlabeled_das:
                        _seen_unlabeled_das.add(usig)
                        data_artist_styles.append(
                            {
                                "label": "",
                                "unlabeled": True,
                                "marker": mk_col,
                                "facecolor_hex": ufc,
                                "edgecolor_hex": uec,
                                "hatch": hatch,
                                "n_points": 1,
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

        # 4. Images (imshow heatmaps) + matrix cell fills
        xt_lbls = [str(t.get_text() or "").strip() for t in ax.get_xticklabels()]
        for img in ax.images:
            if not img.get_visible():
                continue
            arr = img.get_array()
            if arr is not None and np.size(arr) > 0:
                vals = _to_masked_nan_float(arr)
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
                    _add_cmap_stops(img)
                if vals.ndim >= 2 and vals.shape[0] <= 40 and vals.shape[1] <= 30:
                    nrows_m, ncols_m = int(vals.shape[0]), int(vals.shape[1])
                    ext = img.get_extent()
                    x0_e, x1_e, y0_e, y1_e = float(ext[0]), float(ext[1]), float(ext[2]), float(ext[3])
                    dx_c = (x1_e - x0_e) / max(ncols_m, 1)
                    # [V6 P1-10 FIX]: Respect AxesImage.origin ('upper' vs 'lower') AND ax.invert_yaxis()!
                    # In Matplotlib, origin='upper' places vals[0, :] adjacent to y1_e (-0.5) stepping toward y0_e (nrows-0.5),
                    # whereas origin='lower' places vals[0, :] adjacent to y0_e stepping toward y1_e.
                    img_origin = str(getattr(img, "origin", "upper") or "upper").lower()
                    y_arr0 = y1_e if img_origin == "upper" else y0_e
                    y_arr1 = y0_e if img_origin == "upper" else y1_e
                    dy_arr = (y_arr1 - y_arr0) / max(nrows_m, 1)
                    # Build lookup of cell texts + text colors positioned inside each cell
                    cell_tx_map: Dict[Tuple[int, int], Tuple[str, str, float, List[float]]] = {}
                    for tx in ax.texts:
                        if not tx.get_visible():
                            continue
                        try:
                            px_d, py_d = tx.get_position()
                            ci = int(math.floor((float(px_d) - x0_e) / dx_c)) if abs(dx_c) > 1e-9 else -1
                            ri = int(math.floor((float(py_d) - y_arr0) / dy_arr)) if abs(dy_arr) > 1e-9 else -1
                            if 0 <= ri < nrows_m and 0 <= ci < ncols_m:
                                t_hx, _ = _rgba_to_hex(tx.get_color())
                                if t_hx == "NONE":
                                    t_hx = "#000000"
                                try:
                                    tbb_c = tx.get_window_extent(renderer=renderer)
                                    tbb_pt_c = [
                                        round(float(tbb_c.x0) * px_to_pt, 2),
                                        round(float(tbb_c.y0) * px_to_pt, 2),
                                        round(float(tbb_c.x1) * px_to_pt, 2),
                                        round(float(tbb_c.y1) * px_to_pt, 2),
                                    ]
                                except (RuntimeError, ValueError):
                                    tbb_pt_c = [0.0, 0.0, 0.0, 0.0]
                                cell_tx_map[(ri, ci)] = (
                                    str(tx.get_text() or "").strip(),
                                    t_hx,
                                    round(float(tx.get_fontsize() or 0.0) * scale, 2),
                                    tbb_pt_c,
                                )
                        except (TypeError, ValueError):
                            continue
                    for ri in range(nrows_m):
                        for ci in range(ncols_m):
                            cell_v = float(vals[ri, ci]) if vals.ndim == 2 else float("nan")
                            if vals.ndim == 3 and vals.shape[2] >= 3:
                                rgb_raw = vals[ri, ci, :3]
                                if np.all(np.isfinite(rgb_raw)):
                                    sc_r = 255.0 if float(np.max(rgb_raw)) > 1.0 else 1.0
                                    fill_hx = f"#{int(round(np.clip(rgb_raw[0] / sc_r, 0, 1) * 255)):02X}{int(round(np.clip(rgb_raw[1] / sc_r, 0, 1) * 255)):02X}{int(round(np.clip(rgb_raw[2] / sc_r, 0, 1) * 255)):02X}"
                                else:
                                    fill_hx = "#FFFFFF"
                            elif math.isfinite(cell_v):
                                fill_hx = _hex_from_cmap_norm(img, cell_v)
                            else:
                                fill_hx = "#FFFFFF"
                            if fill_hx == "NONE":
                                fill_hx = "#FFFFFF"
                            tx_info = cell_tx_map.get((ri, ci))
                            txt_c = tx_info[0] if tx_info else ""
                            is_nd = (not math.isfinite(cell_v) and vals.ndim == 2) or (txt_c.lower() in {"nd", "n/d", "not done", "no data", "na", "n/a"})
                            cx0_p, cy0_p = ax.transData.transform((x0_e + ci * dx_c, y_arr0 + ri * dy_arr))
                            cx1_p, cy1_p = ax.transData.transform((x0_e + (ci + 1) * dx_c, y_arr0 + (ri + 1) * dy_arr))
                            c_bb_pt = [
                                round(min(float(cx0_p), float(cx1_p)) * px_to_pt, 2),
                                round(min(float(cy0_p), float(cy1_p)) * px_to_pt, 2),
                                round(max(float(cx0_p), float(cx1_p)) * px_to_pt, 2),
                                round(max(float(cy0_p), float(cy1_p)) * px_to_pt, 2),
                            ]
                            col_lbl = xt_lbls[ci] if ci < len(xt_lbls) else f"col_{ci}"
                            heatmap_cells.append(
                                {
                                    "row": ri,
                                    "col": ci,
                                    "col_label": col_lbl,
                                    "text": txt_c,
                                    "fill_hex": fill_hx,
                                    "zorder": round(float(img.get_zorder() or 0.0), 2),
                                    "is_nd": bool(is_nd),
                                    "has_measured_value": bool(math.isfinite(cell_v)) if vals.ndim == 2 else bool(np.all(np.isfinite(vals[ri, ci, :3]))),
                                    "bbox_pt": c_bb_pt,
                                }
                            )
                            bg_patches.append((float(img.get_zorder() or 0.0), _bg_order, c_bb_pt, fill_hx, 1.0))
                            _bg_order += 1
                            if tx_info and txt_c:
                                heatmap_cell_text_contrasts.append(
                                    {
                                        "row": ri,
                                        "col": ci,
                                        "text": txt_c,
                                        "text_hex": tx_info[1],
                                        "bg_hex": fill_hx,
                                        "contrast_ratio": round(_wcag_contrast_ratio(tx_info[1], fill_hx), 2),
                                        "eff_font_pt": tx_info[2],
                                        "bbox_pt": tx_info[3],
                                    }
                                )

        # Also harvest grid-aligned Rectangle patch heatmaps when ax.images is empty
        if not heatmap_cells and boxes:
            # Group boxes sharing grid coordinates
            xs_u = sorted({round(0.5 * (b["bbox_pt"][0] + b["bbox_pt"][2]), 1) for b in boxes})
            ys_u = sorted({round(0.5 * (b["bbox_pt"][1] + b["bbox_pt"][3]), 1) for b in boxes})
            if len(boxes) >= 6 and 2 <= len(xs_u) <= 30 and 2 <= len(ys_u) <= 40 and len(boxes) >= int(0.7 * len(xs_u) * len(ys_u)):
                for b in boxes:
                    bx0, by0, bx1, by1 = b["bbox_pt"]
                    xc_b, yc_b = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
                    ci = min(range(len(xs_u)), key=lambda k: abs(xs_u[k] - xc_b))
                    ri = min(range(len(ys_u)), key=lambda k: abs(ys_u[k] - yc_b))
                    txt_c = ""
                    tx_c_hex = "#000000"
                    tx_c_pt = 0.0
                    tx_c_bb: List[float] = [0.0, 0.0, 0.0, 0.0]
                    for tx in ax.texts:
                        if not tx.get_visible():
                            continue
                        try:
                            tbb = tx.get_window_extent(renderer=renderer)
                            txc = 0.5 * (float(tbb.x0) + float(tbb.x1)) * px_to_pt
                            tyc = 0.5 * (float(tbb.y0) + float(tbb.y1)) * px_to_pt
                            if bx0 - 1.0 <= txc <= bx1 + 1.0 and by0 - 1.0 <= tyc <= by1 + 1.0:
                                txt_c = str(tx.get_text() or "").strip()
                                th, _ = _rgba_to_hex(tx.get_color())
                                tx_c_hex = "#000000" if th == "NONE" else th
                                tx_c_pt = round(float(tx.get_fontsize() or 0.0) * scale, 2)
                                tx_c_bb = [
                                    round(float(tbb.x0) * px_to_pt, 2),
                                    round(float(tbb.y0) * px_to_pt, 2),
                                    round(float(tbb.x1) * px_to_pt, 2),
                                    round(float(tbb.y1) * px_to_pt, 2),
                                ]
                                break
                        except (RuntimeError, ValueError):
                            continue
                    col_lbl = xt_lbls[ci] if ci < len(xt_lbls) else f"col_{ci}"
                    heatmap_cells.append(
                        {
                            "row": ri,
                            "col": ci,
                            "col_label": col_lbl,
                            "text": txt_c,
                            "fill_hex": b["facecolor_hex"],
                            "is_nd": txt_c.lower() in {"nd", "n/d", "not done", "no data", "na", "n/a"},
                            "has_measured_value": (txt_c.lower() not in {"nd", "n/d", "not done", "no data", "na", "n/a", "-", "—", "–", "·", "0/0"}) and (b["facecolor_hex"] not in ("NONE", "#FFFFFF") or bool(txt_c)),
                            "bbox_pt": list(b["bbox_pt"]),
                        }
                    )
                    if txt_c and b["facecolor_hex"] not in ("NONE",):
                        heatmap_cell_text_contrasts.append(
                            {
                                "row": ri,
                                "col": ci,
                                "text": txt_c,
                                "text_hex": tx_c_hex,
                                "bg_hex": b["facecolor_hex"],
                                "contrast_ratio": round(_wcag_contrast_ratio(tx_c_hex, b["facecolor_hex"]), 2),
                                "eff_font_pt": tx_c_pt,
                                "bbox_pt": tx_c_bb,
                            }
                        )

        # 5. Lines (visibility-checked + 'auto' marker color + curve polylines + whiskers + rug ticks + elbows)
        grid_line_ids = {id(g) for g in ax.get_xgridlines()} | {id(g) for g in ax.get_ygridlines()}
        for ln in ax.lines:
            if not ln.get_visible() or id(ln) in grid_line_ids:
                continue
            lbl = str(ln.get_label() or "").strip()
            mk = str(ln.get_marker() or "None")
            ls_ln = str(ln.get_linestyle() or "-").strip()
            xd_ln_all, yd_ln_all = ln.get_xdata(), ln.get_ydata()
            ln_tr = ln.get_transform()
            if ln_tr is ax.transData and len(xd_ln_all) >= 2:
                pts_pt_ln: List[List[float]] = []
                pts_d_ln: List[Tuple[float, float]] = []
                for xv, yv in zip(xd_ln_all, yd_ln_all):
                    try:
                        xf, yf = float(xv), float(yv)
                    except (TypeError, ValueError):
                        continue
                    if not (math.isfinite(xf) and math.isfinite(yf)):
                        continue
                    xp, yp = ax.transData.transform((xf, yf))
                    pts_pt_ln.append([round(float(xp) * px_to_pt, 2), round(float(yp) * px_to_pt, 2)])
                    pts_d_ln.append((xf, yf))
                lc_hex_p, _ = _rgba_to_hex(ln.get_color())
                if len(pts_pt_ln) >= 3 and ls_ln not in ("None", "none", "", " "):
                    curve_polylines_pt.append({
                        "label": lbl,
                        "points_pt": pts_pt_ln[:250],
                        "points_total_count": len(pts_pt_ln),
                        "points_truncated": len(pts_pt_ln) > 250,
                        "color_hex": lc_hex_p,
                        "linestyle": ls_ln,
                    })
                elif len(pts_pt_ln) == 2 and ls_ln not in ("None", "none", "", " "):
                    (px0, py0), (px1, py1) = pts_pt_ln[0], pts_pt_ln[1]
                    (dx0, dy0), (dx1, dy1) = pts_d_ln[0], pts_d_ln[1]
                    is_h_ln = abs(py1 - py0) <= 0.8 and abs(px1 - px0) >= 1.5
                    is_v_ln = abs(px1 - px0) <= 0.8 and abs(py1 - py0) >= 1.5
                    span_frac_h = abs(px1 - px0) / max(ax_w_pt, 1.0) if is_h_ln else 0.0
                    span_frac_v = abs(py1 - py0) / max(ax_h_pt, 1.0) if is_v_ln else 0.0
                    _, ln_ca = _rgba_to_hex(ln.get_color())
                    ln_alpha_raw = ln.get_alpha()
                    eff_ln_a = float(ln_ca) * (float(ln_alpha_raw) if ln_alpha_raw is not None else 1.0)
                    # [N1 v5.4.0]: Capture axes reference lines (axhline/axvline spanning >=75% width/height)
                    is_ref_line = (is_h_ln and span_frac_h >= 0.75) or (is_v_ln and span_frac_v >= 0.75)
                    if is_ref_line and eff_ln_a > 0.05:
                        ref_lines_pt.append({
                            "orientation": "h" if is_h_ln else "v",
                            "p0_pt": [px0, py0],
                            "p1_pt": [px1, py1],
                            "color_hex": lc_hex_p,
                            "linestyle": ls_ln,
                            "alpha": round(eff_ln_a, 3),
                            "span_frac": round(max(span_frac_h, span_frac_v), 3),
                            "label": lbl,
                        })
                    elif not is_ref_line and (is_h_ln or is_v_ln):
                        orient_ln = "h" if is_h_ln else "v"
                        seg_len_ln = math.hypot(px1 - px0, py1 - py0)
                        if seg_len_ln >= 6.0 and ls_ln == "-":
                            elbow_segments_pt.append({
                                "p0_pt": [px0, py0],
                                "p1_pt": [px1, py1],
                                "kind": "line2d",
                                "color_hex": lc_hex_p,
                            })
                        # [N2 v5.4.0; V4 P0-2 v5.10.0]: Capture BOTH solid AND dashed/dotted unmarked 2-pt data whiskers (incl. Fine-Gray CI!) with zorder, linewidth & explicit role
                        ln_is_ldr, ln_dq_role = _parse_dq_gid_role(ln)
                        ln_z = float(ln.get_zorder() or 0.0)
                        ln_lw_pt = float(ln.get_linewidth() or 0.0)
                        if mk in ("None", "none", "", " ") and ls_ln in ("-", "--", ":", "-.") and seg_len_ln >= 2.0 and span_frac_h < 0.75 and span_frac_v < 0.75 and eff_ln_a > 0.05:
                            hit_w, hside_w = _check_spine_hit(px0, py0, px1, py1, orient_ln)
                            whisker_segments_pt.append({
                                "orientation": orient_ln,
                                "p0_pt": [px0, py0],
                                "p1_pt": [px1, py1],
                                "hits_spine_lim": bool(hit_w),
                                "side": hside_w,
                                "label": lbl,
                                "color_hex": lc_hex_p,
                                "linestyle": ls_ln,
                                "alpha": round(eff_ln_a, 3),
                                "zorder": round(ln_z, 2),
                                "linewidth_pt": round(ln_lw_pt, 3),
                                "is_leader": bool(ln_is_ldr),
                                "role": "leader" if ln_is_ldr else (ln_dq_role or "whisker"),
                            })
                    elif not is_ref_line and ls_ln not in ("None", "none", "", " "):
                        ln_is_ldr, ln_dq_role = _parse_dq_gid_role(ln)
                        leader_line_segments.append({
                            "p0_pt": [px0, py0],
                            "p1_pt": [px1, py1],
                            "color_hex": lc_hex_p,
                            "label": lbl,
                            "alpha": round(eff_ln_a, 3),
                            "zorder": round(float(ln.get_zorder() or 0.0), 2),
                            "is_leader": bool(ln_is_ldr),
                            "role": "leader" if ln_is_ldr else (ln_dq_role or "connector"),
                        })
                # Detect marginal rug ticks plotted via Line2D marker='|' or '_'
                if mk in ("|", "_") and len(pts_pt_ln) >= 3:
                    ms_rug = max(2.0, 0.5 * float(ln.get_markersize() or 6.0))
                    for rx, ry in pts_pt_ln:
                        near_edge = (ry <= ax_y0_pt + 0.22 * ax_h_pt) or (ry >= ax_y1_pt - 0.22 * ax_h_pt) or (rx <= ax_x0_pt + 0.22 * ax_w_pt)
                        if near_edge:
                            if mk == "|":
                                rug_ticks_pt.append({"p0_pt": [rx, round(ry - ms_rug, 2)], "p1_pt": [rx, round(ry + ms_rug, 2)], "label": lbl})
                            else:
                                rug_ticks_pt.append({"p0_pt": [round(rx - ms_rug, 2), ry], "p1_pt": [round(rx + ms_rug, 2), ry], "label": lbl})
            elif len(xd_ln_all) == 2 and len(yd_ln_all) == 2 and ls_ln not in ("None", "none", "", " "):
                # Handle axhline / axvline blended transforms (get_xdata_transform / get_yaxis_transform)!
                try:
                    p0_b = ln_tr.transform((float(xd_ln_all[0]), float(yd_ln_all[0])))
                    p1_b = ln_tr.transform((float(xd_ln_all[1]), float(yd_ln_all[1])))
                    px0_b, py0_b = round(float(p0_b[0]) * px_to_pt, 2), round(float(p0_b[1]) * px_to_pt, 2)
                    px1_b, py1_b = round(float(p1_b[0]) * px_to_pt, 2), round(float(p1_b[1]) * px_to_pt, 2)
                    is_hb = abs(py1_b - py0_b) <= 0.8 and abs(px1_b - px0_b) >= 0.75 * ax_w_pt
                    is_vb = abs(px1_b - px0_b) <= 0.8 and abs(py1_b - py0_b) >= 0.75 * ax_h_pt
                    if is_hb or is_vb:
                        lc_hx_b, lc_a_b = _rgba_to_hex(ln.get_color())
                        la_raw_b = ln.get_alpha()
                        eff_ab = float(lc_a_b) * (float(la_raw_b) if la_raw_b is not None else 1.0)
                        if eff_ab > 0.05:
                            ref_lines_pt.append({
                                "orientation": "h" if is_hb else "v",
                                "p0_pt": [px0_b, py0_b],
                                "p1_pt": [px1_b, py1_b],
                                "color_hex": lc_hx_b,
                                "linestyle": ls_ln,
                                "alpha": round(eff_ab, 3),
                                "span_frac": round(max(abs(px1_b - px0_b) / ax_w_pt, abs(py1_b - py0_b) / ax_h_pt), 3),
                                "label": lbl,
                            })
                except (TypeError, ValueError, RuntimeError):
                    pass
            if mk in ("None", "none", "", " "):
                lc_hex, lc_a = _rgba_to_hex(ln.get_color())
                fc_hex, ec_hex, m_norm = lc_hex, lc_hex, "line"
                _add_palette(lc_hex)
            else:
                fc_hex, fc_a = _resolve_line2d_marker_color(ln.get_markerfacecolor(), ln.get_color())
                ec_hex, ec_a = _resolve_line2d_marker_color(ln.get_markeredgecolor(), ln.get_color())
                lc_a = fc_a
                m_norm = mk
                _add_palette(fc_hex)
                _add_palette(ec_hex)
                xd_ln, yd_ln = xd_ln_all, yd_ln_all
                if mk not in ("|", "_") and len(xd_ln) <= 120:
                    r_pt_ln = 0.5 * float(ln.get_markersize() or 0.0)
                    for xv, yv in zip(xd_ln, yd_ln):
                        try:
                            xf, yf = float(xv), float(yv)
                        except (TypeError, ValueError):
                            continue
                        if not (math.isfinite(xf) and math.isfinite(yf)):
                            continue
                        xp, yp = ax.transData.transform((xf, yf))
                        plotted_points.append(
                            {
                                "x_pt": round(float(xp) * px_to_pt, 2),
                                "y_pt": round(float(yp) * px_to_pt, 2),
                                "x_data": round(xf, 4),
                                "y_data": round(yf, 4),
                                "r_pt": round(r_pt_ln, 2),
                                "style_key": f"{m_norm}|{fc_hex}|{ec_hex}|",
                                "label": lbl if (lbl and not lbl.startswith("_") and len(xd_ln) == 1) else "",
                                "marker": m_norm,
                                "facecolor_hex": fc_hex,
                                "edgecolor_hex": ec_hex,
                                "alpha": round(_eff_artist_alpha(ln, max(float(fc_a), float(ec_a))), 3),
                                "zorder": round(float(ln.get_zorder() or 0.0), 2),
                                "linewidth_pt": round(float(ln.get_markeredgewidth() or 0.0), 3),
                                "from_curve": bool(len(xd_ln) >= 2 and ls_ln not in ("None", "none", "", " ")),
                            }
                        )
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
            elif mk not in ("None", "none", "", " ", "|", "_"):
                usig_ln = (m_norm, fc_hex, ec_hex, "")
                if usig_ln not in _seen_unlabeled_das:
                    _seen_unlabeled_das.add(usig_ln)
                    data_artist_styles.append(
                        {
                            "label": "",
                            "unlabeled": True,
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

        # 6. Legend handles & rendered bbox (+ custom HandlerBase swatch introspection & N1 frame/text bboxes)
        legend_handles: List[Dict[str, Any]] = []
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            lbb_pt: List[float] = []
            try:
                lbb = leg.get_window_extent(renderer=renderer)
                lbb_pt = [
                    round(float(lbb.x0) * px_to_pt, 2),
                    round(float(lbb.y0) * px_to_pt, 2),
                    round(float(lbb.x1) * px_to_pt, 2),
                    round(float(lbb.y1) * px_to_pt, 2),
                ]
                legend_bboxes_pt.append(lbb_pt)
            except (RuntimeError, ValueError):
                pass
            legend_handles, l_txt_bbs, l_frame_opaque = _extract_rendered_legend_entries(leg, renderer, px_to_pt)
            legend_meta.append({
                "bbox_pt": lbb_pt,
                "frame_opaque": l_frame_opaque,
                "text_bboxes_pt": l_txt_bbs,
            })

        # 7. Text nodes & Annotation arrow_patch
        ax_bg_hex, ax_bg_a = _rgba_to_hex(ax.get_facecolor())
        if ax_bg_hex == "NONE":
            ax_bg_hex = "#FFFFFF"
            ax_bg_a = 0.0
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
            if not tx.get_visible():
                continue
            text_pairs.append(("axes_text", tx))
            ap = getattr(tx, "arrow_patch", None)
            if ap is not None and ap.get_visible():
                try:
                    if hasattr(ap, "_posA_posB") and ap._posA_posB is not None:
                        pA, pB = ap._posA_posB
                        tr_a = ap.get_transform()
                        sp_d = tr_a.transform(pA)
                        ep_d = tr_a.transform(pB)
                    else:
                        tr_a = ap.get_transform()
                        vp = ap.get_path().vertices
                        sp_d = tr_a.transform(vp[0])
                        ep_d = tr_a.transform(vp[-1])
                    a_col_ap, a_ca_ap = _rgba_to_hex(ap.get_edgecolor())
                    eff_ap_a = _eff_artist_alpha(ap, a_ca_ap)
                    ap_z = float(ap.get_zorder() or 0.0)
                    ap_is_ldr, ap_dq_role = _parse_dq_gid_role(ap)
                    sp_x_pt = float(sp_d[0]) * px_to_pt
                    sp_y_pt = float(sp_d[1]) * px_to_pt
                    ep_x_pt = float(ep_d[0]) * px_to_pt
                    ep_y_pt = float(ep_d[1]) * px_to_pt
                    if not all(math.isfinite(v) for v in (sp_x_pt, sp_y_pt, ep_x_pt, ep_y_pt)):
                        raise ValueError("NON_FINITE_COORDS")
                    sp_pt_a = [round(sp_x_pt, 2), round(sp_y_pt, 2)]
                    ep_pt_a = [round(ep_x_pt, 2), round(ep_y_pt, 2)]
                    arrows.append(
                        {
                            "start_pt": sp_pt_a,
                            "end_pt": ep_pt_a,
                            "label": str(tx.get_text() or "")[:40],
                            "color_hex": a_col_ap,
                            "alpha": round(eff_ap_a, 3),
                            "zorder": round(ap_z, 2),
                            "gid": str(ap.get_gid() or "").strip(),
                            "role": ap_dq_role or ("leader" if ap_is_ldr else "annotation_arrow"),
                            "is_leader": bool(ap_is_ldr or True),
                        }
                    )
                    try:
                        tx_bb_a = tx.get_window_extent(renderer=renderer)
                        tx_bb_raw = (
                            float(tx_bb_a.x0) * px_to_pt,
                            float(tx_bb_a.y0) * px_to_pt,
                            float(tx_bb_a.x1) * px_to_pt,
                            float(tx_bb_a.y1) * px_to_pt,
                        )
                        if not all(math.isfinite(v) for v in tx_bb_raw):
                            raise ValueError("NON_FINITE_COORDS")
                        tx_bb_pt_a = [round(v, 2) for v in tx_bb_raw]
                        annotation_arrows_pt.append({
                            "text": str(tx.get_text() or "").strip()[:60],
                            "tail_pt": sp_pt_a,
                            "head_pt": ep_pt_a,
                            "bbox_pt": tx_bb_pt_a,
                            "has_bbox": tx.get_bbox_patch() is not None,
                            "color_hex": a_col_ap,
                            "alpha": round(eff_ap_a, 3),
                            "zorder": round(ap_z, 2),
                        })
                        leader_line_segments.append({
                            "p0_pt": sp_pt_a,
                            "p1_pt": ep_pt_a,
                            "color_hex": a_col_ap,
                            "label": str(tx.get_text() or "").strip()[:40],
                            "kind": "annotation_arrow",
                            "is_leader": True,
                            "role": "leader",
                            "alpha": round(eff_ap_a, 3),
                            "zorder": round(ap_z, 2),
                        })
                        if abs(ep_pt_a[0] - sp_pt_a[0]) <= 0.5 and abs(ep_pt_a[1] - sp_pt_a[1]) > 0.5 and eff_ap_a > 0.05:
                            whisker_segments_pt.append({
                                "orientation": "v",
                                "p0_pt": sp_pt_a,
                                "p1_pt": ep_pt_a,
                                "hits_spine_lim": False,
                                "side": "",
                                "label": str(tx.get_text() or "").strip()[:40],
                                "color_hex": a_col_ap,
                                "alpha": round(eff_ap_a, 3),
                                "zorder": round(ap_z, 2),
                                "is_leader": True,
                                "role": "leader",
                            })
                    except (RuntimeError, ValueError):
                        pass
                except (RuntimeError, ValueError, TypeError, IndexError):
                    pass

        xl0_c, xl1_c = ax.get_xlim()
        yl0_c, yl1_c = ax.get_ylim()
        x_lo_c, x_hi_c = min(float(xl0_c), float(xl1_c)), max(float(xl0_c), float(xl1_c))
        y_lo_c, y_hi_c = min(float(yl0_c), float(yl1_c)), max(float(yl0_c), float(yl1_c))
        for role, tx in text_pairs:
            if not tx.get_visible():
                continue
            t_str = str(tx.get_text() or "").strip()
            if not t_str:
                continue
            # Skip out-of-range auto-ticks clipped invisible by Matplotlib at draw time
            if role == "xticklabel":
                try:
                    tpx = float(tx.get_position()[0])
                    if math.isfinite(tpx) and (tpx < x_lo_c - 1e-6 or tpx > x_hi_c + 1e-6):
                        continue
                except (TypeError, ValueError, IndexError):
                    pass
            elif role == "yticklabel":
                try:
                    tpy = float(tx.get_position()[1])
                    if math.isfinite(tpy) and (tpy < y_lo_c - 1e-6 or tpy > y_hi_c + 1e-6):
                        continue
                except (TypeError, ValueError, IndexError):
                    pass
            try:
                bb = tx.get_window_extent(renderer=renderer)
                bx0, by0, bx1, by1 = float(bb.x0) * px_to_pt, float(bb.y0) * px_to_pt, float(bb.x1) * px_to_pt, float(bb.y1) * px_to_pt
                if not all(math.isfinite(v) for v in (bx0, by0, bx1, by1)):
                    bx0 = by0 = bx1 = by1 = 0.0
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
            bbox_patch_tx = tx.get_bbox_patch()
            if bbox_patch_tx is not None and not bbox_patch_tx.get_visible():
                bbox_patch_tx = None
            bbox_alpha_tx = 0.0
            bbox_fc_hex = "NONE"
            tx_xc = 0.5 * (bx0 + bx1)
            tx_z = float(tx.get_zorder() or 0.0)
            # Composite all containing background patches with zorder <= tx_z over ax_bg_hex
            under_bg = ax_bg_hex
            containing = [
                (pz, pord, pfc, pa)
                for (pz, pord, pbb, pfc, pa) in bg_patches
                if pz <= tx_z and len(pbb) == 4 and pbb[0] <= tx_xc <= pbb[2] and pbb[1] <= yc_pt <= pbb[3]
            ]
            containing.sort(key=lambda item: (item[0], item[1]))
            for _pz, _pord, pfc, pa in containing:
                under_bg = _alpha_composite_hex(pfc, pa, under_bg)
            local_bg_hex = under_bg
            bbox_zorder_tx = tx_z
            if bbox_patch_tx is not None:
                bp_fc, bp_a = _rgba_to_hex(bbox_patch_tx.get_facecolor())
                bbox_alpha_tx = _eff_artist_alpha(bbox_patch_tx, bp_a)
                bbox_fc_hex = bp_fc
                # Matplotlib renders Text._bbox_patch inside Text.draw(), so its effective z-order is always tx.get_zorder().
                bbox_zorder_tx = tx_z
                if bp_fc != "NONE" and bbox_alpha_tx > 0.15:
                    local_bg_hex = _alpha_composite_hex(bp_fc, bbox_alpha_tx, under_bg)
            tx_col_hex, tx_col_a = _rgba_to_hex(tx.get_color())
            if tx_col_hex == "NONE":
                tx_col_hex = "#000000"
            tx_obj_alpha = tx.get_alpha()
            eff_tx_a = float(tx_col_a) * (float(tx_obj_alpha) if tx_obj_alpha is not None else 1.0)
            eff_tx_col_hex = _alpha_composite_hex(tx_col_hex, eff_tx_a, local_bg_hex)
            if role == "title" and (bx1 > bx0 + 1.0):
                panel_header_boxes_pt.append({
                    "axes_index": ax_idx,
                    "text": t_str[:80],
                    "bbox_pt": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
                })
            # Record colored or light text WCAG contrast against alpha-composited local background
            ct_entry: Optional[Dict[str, Any]] = None
            if (not _is_neutral_dark_hex(eff_tx_col_hex)) or (_wcag_rel_luminance(local_bg_hex) < 0.4):
                ct_entry = {
                    "role": role,
                    "text": t_str[:60],
                    "text_hex": eff_tx_col_hex,
                    "bg_hex": local_bg_hex,
                    "contrast_ratio": round(_wcag_contrast_ratio(eff_tx_col_hex, local_bg_hex), 2),
                    "eff_font_pt": round(float(tx.get_fontsize() or 0.0) * scale, 2),
                    "bbox_pt": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
                }
                colored_text_contrasts.append(ct_entry)
            tn_entry = {
                "role": role,
                "text": t_str,
                "x_pt": round(bx0, 2),
                "y_pt": round(by0, 2),
                "y_center_data": round(yc_data, 4) if yc_data is not None else None,
                "y_center_pt": round(yc_pt, 2),
                "bbox_pt": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
                "eff_font_pt": round(float(tx.get_fontsize() or 0.0) * scale, 2),
                "weight": str(tx.get_fontweight() or "normal"),
                "rotation": round(float(tx.get_rotation() or 0.0), 2),
                "alpha": round(eff_tx_a, 3),
                "zorder": round(tx_z, 2),
                "color_hex": eff_tx_col_hex,
                "bg_hex": local_bg_hex,
                "has_bbox": bbox_patch_tx is not None,
                "bbox_alpha": round(bbox_alpha_tx, 3),
                "bbox_zorder": round(bbox_zorder_tx, 2),
                "bbox_facecolor_hex": bbox_fc_hex,
            }
            text_nodes.append(tn_entry)
            ax_text_meta_by_idx.setdefault(ax_idx, []).append(
                (tn_entry, ct_entry, tx_xc, yc_pt, tx_z, tx_col_hex, eff_tx_a, bbox_alpha_tx, bbox_fc_hex)
            )

        # Collect non-text graphical stroke contrast items (markers, whiskers, thin colored lines) against ax_bg_hex
        _seen_nt: set[Tuple[str, str]] = set()
        for ln in ax.lines:
            if not ln.get_visible() or id(ln) in grid_line_ids:
                continue
            lw_ln = float(ln.get_linewidth() or 0.0)
            ls_ln = str(ln.get_linestyle() or "-").strip()
            mk_ln = str(ln.get_marker() or "None")
            if mk_ln in ("None", "none", "", " ") and (lw_ln <= 0.6 or ls_ln in ("None", "none", "", " ")):
                continue
            if mk_ln in ("None", "none", "", " "):
                s_hex_raw, s_a = _rgba_to_hex(ln.get_color())
                ln_a_obj = ln.get_alpha()
                eff_sa = float(s_a) * (float(ln_a_obj) if ln_a_obj is not None else 1.0)
                if s_hex_raw == "NONE" or eff_sa <= 0.10 or not _is_chromatic_hex(s_hex_raw):
                    continue
                s_hex = _alpha_composite_hex(s_hex_raw, eff_sa, ax_bg_hex)
                kind_nt = "line"
            else:
                s_hex_raw, s_a = _resolve_line2d_marker_color(ln.get_markeredgecolor(), ln.get_color())
                ln_a_obj = ln.get_alpha()
                eff_sa = float(s_a) * (float(ln_a_obj) if ln_a_obj is not None else 1.0)
                if s_hex_raw == "NONE" or eff_sa <= 0.10 or not _is_chromatic_hex(s_hex_raw):
                    continue
                s_hex = _alpha_composite_hex(s_hex_raw, eff_sa, ax_bg_hex)
                kind_nt = "marker_edge"
            key_nt = (kind_nt, s_hex)
            if key_nt in _seen_nt:
                continue
            _seen_nt.add(key_nt)
            nontext_stroke_contrasts.append({
                "kind": kind_nt,
                "label": str(ln.get_label() or "")[:40],
                "stroke_hex": s_hex,
                "bg_hex": ax_bg_hex,
                "contrast_ratio": round(_wcag_contrast_ratio(s_hex, ax_bg_hex), 2),
                "linewidth_pt": round(lw_ln, 2),
            })

        # Compute y_row_centers_pt (from yticklabels OR single-column stacked axes_text), x_col_centers_pt & x_tick_positions_pt
        y_row_centers_pt = sorted(
            float(tn["y_center_pt"]) for tn in text_nodes if tn.get("role") == "yticklabel" and tn.get("y_center_pt") is not None
        )
        if not y_row_centers_pt:
            at_ys = [tn for tn in text_nodes if tn.get("role") == "axes_text" and tn.get("y_center_pt") is not None]
            if len(at_ys) >= 3:
                # Only treat as a single-column row table when x centers cluster tightly (<= 25 pt spread)
                x_mids = [0.5 * (float(t["bbox_pt"][0]) + float(t["bbox_pt"][2])) for t in at_ys]
                if max(x_mids) - min(x_mids) <= 25.0:
                    y_row_centers_pt = sorted(float(t["y_center_pt"]) for t in at_ys)
        x_col_centers_pt = sorted(
            round(0.5 * (float(tn["bbox_pt"][0]) + float(tn["bbox_pt"][2])), 2)
            for tn in text_nodes if tn.get("role") == "xticklabel"
        )
        x_tick_positions_pt: List[Dict[str, float]] = []
        for xtv in ax.get_xticks():
            try:
                xf_t = float(xtv)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(xf_t) or xf_t < x_min_lim - 1e-6 or xf_t > x_max_lim + 1e-6:
                continue
            xpt_t, _ = ax.transData.transform((xf_t, 0.5 * (y_min_lim + y_max_lim)))
            x_tick_positions_pt.append({"x_data": round(xf_t, 4), "x_pt": round(float(xpt_t) * px_to_pt, 2)})

        row_centers = _extract_row_centers_for_ax(ax, renderer, px_to_pt)
        spine_clearances = _extract_spine_clearances(ax, renderer, px_to_pt)
        art_metrics = _extract_art_direction_for_ax(ax, renderer, px_to_pt, ax_bb, fig_area_pt2)
        xl0, xl1 = ax.get_xlim()
        yl0, yl1 = ax.get_ylim()
        vis_spines = sorted(s for s, sp in ax.spines.items() if sp.get_visible())

        ax_zorder = float(ax.get_zorder() or 0.0)
        all_ax_bg_entries[ax_idx] = [
            (ax_zorder, float(pz), int(pord), pbb, pfc, float(pa))
            for (pz, pord, pbb, pfc, pa) in bg_patches
        ]
        _pos_radii = [float(p["r_pt"]) for p in plotted_points if float(p.get("r_pt") or 0.0) > 0.0 and not p.get("from_curve")]
        plotted_size_range_pt = [round(min(_pos_radii), 3), round(max(_pos_radii), 3)] if _pos_radii else []
        axes_payload.append(
            {
                "axes_index": ax_idx,
                "axes_zorder": round(ax_zorder, 2),
                "axes_bg_hex": ax_bg_hex,
                "axes_bg_alpha": round(float(ax_bg_a), 3),
                "title": str(ax.get_title() or ""),
                "xlabel": str(ax.get_xlabel() or ""),
                "ylabel": str(ax.get_ylabel() or ""),
                "xlim": [round(float(xl0), 5), round(float(xl1), 5)],
                "ylim": [round(float(yl0), 5), round(float(yl1), 5)],
                "xscale": str(ax.get_xscale() or "linear"),
                "yscale": str(ax.get_yscale() or "linear"),
                "visible_spines": vis_spines,
                "axes_bbox_pt": bbox_pt,
                "plotted_size_range_pt": plotted_size_range_pt,
                "hatched_patches": hatched_patches,
                "scalar_mappables": scalar_mappables,
                "legend_handles": legend_handles,
                "legend_bboxes_pt": legend_bboxes_pt,
                "legend_meta": legend_meta,
                "data_artist_styles": data_artist_styles,
                "plotted_points": plotted_points,
                "arrows": arrows,
                "annotation_arrows_pt": annotation_arrows_pt,
                "boxes": boxes,
                "bars_pt": bars_pt,
                "heatmap_cells": heatmap_cells,
                "heatmap_cell_text_contrasts": heatmap_cell_text_contrasts,
                "colored_text_contrasts": colored_text_contrasts,
                "nontext_stroke_contrasts": nontext_stroke_contrasts,
                "curve_polylines_pt": curve_polylines_pt,
                "whisker_segments_pt": whisker_segments_pt,
                "diamond_patches_pt": diamond_patches_pt,
                "ref_lines_pt": ref_lines_pt,
                "leader_line_segments": leader_line_segments,
                "elbow_segments_pt": elbow_segments_pt,
                "rug_ticks_pt": rug_ticks_pt,
                "errorbars": errorbars,
                "text_nodes": text_nodes,
                "row_centers": row_centers,
                "y_row_centers_pt": [round(v, 2) for v in y_row_centers_pt],
                "x_col_centers_pt": x_col_centers_pt,
                "x_tick_positions_pt": x_tick_positions_pt,
                "spine_clearances": spine_clearances,
                **art_metrics,
            }
        )

    # Figure-level texts & legends
    figure_texts: List[Dict[str, Any]] = []
    for ftx in getattr(fig, "texts", ()):
        if not ftx.get_visible():
            continue
        t_s = str(ftx.get_text() or "").strip()
        if not t_s:
            continue
        try:
            fbb = ftx.get_window_extent(renderer=renderer)
            fb_pt = [
                round(float(fbb.x0) * px_to_pt, 2),
                round(float(fbb.y0) * px_to_pt, 2),
                round(float(fbb.x1) * px_to_pt, 2),
                round(float(fbb.y1) * px_to_pt, 2),
            ]
        except (RuntimeError, ValueError):
            fb_pt = [0.0, 0.0, 0.0, 0.0]
        figure_texts.append(
            {
                "text": t_s,
                "bbox_pt": fb_pt,
                "eff_font_pt": round(float(ftx.get_fontsize() or 0.0) * scale, 2),
                "weight": str(ftx.get_fontweight() or "normal"),
                "rotation": round(float(ftx.get_rotation() or 0.0), 2),
            }
        )

    # Figure-level divider lines (`fig.lines` AND Line2D added via `fig.add_artist(...)`)
    from matplotlib.lines import Line2D as _MplLine2D

    figure_lines: List[Dict[str, Any]] = []
    _seen_fig_ln_ids: set[int] = set()
    for fln in (*getattr(fig, "lines", ()), *(a for a in getattr(fig, "artists", ()) if isinstance(a, _MplLine2D))):
        if id(fln) in _seen_fig_ln_ids or not fln.get_visible():
            continue
        _seen_fig_ln_ids.add(id(fln))
        xd_f = fln.get_xdata()
        yd_f = fln.get_ydata()
        if len(xd_f) < 2 or len(yd_f) < 2:
            continue
        try:
            tr_f = fln.get_transform()
            p0_d = tr_f.transform((float(xd_f[0]), float(yd_f[0])))
            p1_d = tr_f.transform((float(xd_f[-1]), float(yd_f[-1])))
            fl_hex, fl_a = _rgba_to_hex(fln.get_color())
            figure_lines.append({
                "p0_pt": [round(float(p0_d[0]) * px_to_pt, 2), round(float(p0_d[1]) * px_to_pt, 2)],
                "p1_pt": [round(float(p1_d[0]) * px_to_pt, 2), round(float(p1_d[1]) * px_to_pt, 2)],
                "color_hex": fl_hex,
                "alpha": round(float(fl_a), 3),
                "linewidth_pt": round(float(fln.get_linewidth() or 0.0), 2),
                "linestyle": str(fln.get_linestyle() or "-"),
            })
        except (TypeError, ValueError, RuntimeError):
            continue

    # [P0-3 v5.4.0; P1-9 v5.12.0]: Painter's-order background compositing:
    # opaque ax.patch occludes fig_bg_patches and earlier sibling axes patches underneath it!
    if fig_bg_patches or len(all_ax_bg_entries) > 1:
        for ax_obj in axes_payload:
            ai = int(ax_obj["axes_index"])
            az = float(ax_obj.get("axes_zorder") or 0.0)
            base_bg = str(ax_obj.get("axes_bg_hex") or "#FFFFFF")
            ax_a_val = float(ax_obj.get("axes_bg_alpha") if ax_obj.get("axes_bg_alpha") is not None else 1.0)
            ax_is_opaque = ax_a_val >= 0.99
            ct_list = ax_obj.setdefault("colored_text_contrasts", [])
            for (tn_entry, ct_entry, txc, tyc, tz, raw_col, eff_a, bp_a, bp_fc) in ax_text_meta_by_idx.get(ai, ()):
                behind_cands: List[Tuple[float, float, int, str, float]] = []
                own_cands: List[Tuple[float, float, int, str, float]] = []
                if not ax_is_opaque:
                    for (fz0, pz0, ord0, pbb0, pfc0, pa0) in fig_bg_patches:
                        if len(pbb0) == 4 and pbb0[0] <= txc <= pbb0[2] and pbb0[1] <= tyc <= pbb0[3]:
                            behind_cands.append((fz0, pz0, ord0, pfc0, pa0))
                for sib_i, sib_list in all_ax_bg_entries.items():
                    for (sz, spz, sord, spbb, spfc, spa) in sib_list:
                        if sib_i == ai:
                            if spz <= tz and len(spbb) == 4 and spbb[0] <= txc <= spbb[2] and spbb[1] <= tyc <= spbb[3]:
                                own_cands.append((sz, spz, sib_i * 100000 + sord, spfc, spa))
                        elif not ax_is_opaque:
                            # Equal-zorder sibling axes respect Matplotlib draw order: sib_i < ai lies behind ai.
                            if (sz < az or (sz == az and sib_i < ai)) and len(spbb) == 4 and spbb[0] <= txc <= spbb[2] and spbb[1] <= tyc <= spbb[3]:
                                behind_cands.append((sz, spz, sib_i * 100000 + sord, spfc, spa))
                if ax_is_opaque:
                    eff_under = base_bg
                else:
                    behind_cands.sort(key=lambda it: (it[0], it[1], it[2]))
                    eff_under = "#FFFFFF"
                    for _z1, _z2, _o, pfc_c, pa_c in behind_cands:
                        eff_under = _alpha_composite_hex(pfc_c, pa_c, eff_under)
                    if ax_a_val > 0.001:
                        eff_under = _alpha_composite_hex(base_bg, ax_a_val, eff_under)
                own_cands.sort(key=lambda it: (it[0], it[1], it[2]))
                for _z1, _z2, _o, pfc_c, pa_c in own_cands:
                    eff_under = _alpha_composite_hex(pfc_c, pa_c, eff_under)
                if bp_fc not in ("", "NONE") and bp_a > 0.15:
                    eff_local = _alpha_composite_hex(bp_fc, bp_a, eff_under)
                else:
                    eff_local = eff_under
                new_tx_hex = _alpha_composite_hex(raw_col, eff_a, eff_local)
                tn_entry["bg_hex"] = eff_local
                tn_entry["color_hex"] = new_tx_hex
                new_cr = round(_wcag_contrast_ratio(new_tx_hex, eff_local), 2)
                if ct_entry is not None:
                    ct_entry["bg_hex"] = eff_local
                    ct_entry["text_hex"] = new_tx_hex
                    ct_entry["contrast_ratio"] = new_cr
                elif (not _is_neutral_dark_hex(new_tx_hex)) or (_wcag_rel_luminance(eff_local) < 0.4):
                    ct_list.append({
                        "role": tn_entry["role"],
                        "text": str(tn_entry["text"])[:60],
                        "text_hex": new_tx_hex,
                        "bg_hex": eff_local,
                        "contrast_ratio": new_cr,
                        "eff_font_pt": tn_entry["eff_font_pt"],
                        "bbox_pt": tn_entry["bbox_pt"],
                    })

    figure_legends: List[Dict[str, Any]] = []
    for fleg in getattr(fig, "legends", ()):
        if not fleg.get_visible():
            continue
        handles_l, f_txt_bbs, f_frame_opaque = _extract_rendered_legend_entries(fleg, renderer, px_to_pt)
        figure_legends.append({
            "handles": handles_l,
            "frame_opaque": f_frame_opaque,
            "text_bboxes_pt": f_txt_bbs,
        })

    eff_out_sha = output_sha256 or output_png_sha256
    fig_w_pt = fig_w * scale * 72.0
    fig_h_pt = fig_h * scale * 72.0
    footer_margins: List[float] = []
    for ft_it in figure_texts:
        fbb_i = ft_it.get("bbox_pt") or []
        if len(fbb_i) == 4 and fbb_i[2] > fbb_i[0] + 1.0:
            # Bottom-band footer text (lowest 12% of figure height)
            if float(fbb_i[1]) <= 0.12 * fig_h_pt:
                footer_margins.append(fig_w_pt - float(fbb_i[2]))
    fig_footer_rmargin_pt: Optional[float] = round(min(footer_margins), 2) if footer_margins else None

    scene: Dict[str, Any] = {
        "schema_version": SCENE_GRAPH_SCHEMA,
        "producer": "danqing",
        "contract_version": contract_version,
        "output_file": output_file,
        "output_sha256": eff_out_sha,
        "output_png_sha256": output_png_sha256,
        "figure_size_in": [round(fig_w, 4), round(fig_h, 4)],
        "scale_factor": round(scale, 4),
        "dpi": round(eff_dpi, 2),
        "bound_fact_ids": bound_set,
        "plotted_fact_ids": plotted_fact_ids,
        "plotted_fact_markers": plotted_fact_markers,
        "semantic_palette_hexes": semantic_hexes,
        "figure_texts": figure_texts,
        "figure_lines": figure_lines,
        "figure_legends": figure_legends,
        "figure_footer_right_margin_pt": fig_footer_rmargin_pt,
        "panel_header_boxes_pt": panel_header_boxes_pt,
        "colorbar_axes": colorbar_axes,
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
        "chart_archetypes": [str(a.get("chart_archetype") or "") for a in axes if a.get("chart_archetype")],
    }


__all__ = [
    "CHART_ARCHETYPES",
    "SCENE_GRAPH_SCHEMA",
    "extract_scene_graph_v1",
    "summarize_scene_graph",
    "verify_scene_graph_integrity",
]
