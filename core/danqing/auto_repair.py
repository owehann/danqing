"""Iterative Matplotlib Layout & Typography Auto-Repair Engine (`danqing.auto_repair`).

Transforms Danqing from passive rejection into deterministic, closed-loop repair:
  1. Projected typography floor elevation (`eff_pt >= min_eff_pt`) across titles, axes, ticks, annotations, legends.
  2. Tick overlap remediation (categorical label rotation / numeric locator thinning + margin expansion).
  3. Legend-data / legend-text separation (vertical headroom expansion or outside-axes anchor).
  4. Iterative pixel-space repulsion for overlapping labels (`ax.texts`) against each other, scatter dots, and bars.
  5. Border-clipping margin adjustment ensuring zero visible ink touches the outer raster frame.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .visual_hygiene import _clip_segment_to_bbox, _line_display_points, check_figure_collisions


def _bbox_tuple(bbox: Any) -> tuple[float, float, float, float]:
    return (float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1))


def _bbox_valid(b: tuple[float, float, float, float]) -> bool:
    return (b[2] - b[0]) > 0.5 and (b[3] - b[1]) > 0.5 and all(math.isfinite(x) for x in b)


def _overlap_boxes(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    pad_px: float = 2.0,
) -> bool:
    ox = min(a[2], b[2]) - max(a[0], b[0])
    oy = min(a[3], b[3]) - max(a[1], b[1])
    return (ox > -pad_px) and (oy > -pad_px)


def _measure_border_clips(
    fig: Any,
    renderer: Any,
    border_pad_px: float = 6.0,
) -> dict[str, Any]:
    fig_w_px = float(fig.get_size_inches()[0]) * float(fig.dpi)
    fig_h_px = float(fig.get_size_inches()[1]) * float(fig.dpi)

    min_x, min_y = fig_w_px, fig_h_px
    max_x, max_y = 0.0, 0.0
    clips: list[str] = []

    def _inspect_box(label: str, bb: tuple[float, float, float, float]) -> None:
        nonlocal min_x, min_y, max_x, max_y
        if not _bbox_valid(bb):
            return
        min_x = min(min_x, bb[0])
        min_y = min(min_y, bb[1])
        max_x = max(max_x, bb[2])
        max_y = max(max_y, bb[3])
        if bb[0] < border_pad_px:
            clips.append(f"{label}:left({bb[0]:.1f}<{border_pad_px})")
        if bb[2] > fig_w_px - border_pad_px:
            clips.append(f"{label}:right({bb[2]:.1f}>{fig_w_px - border_pad_px:.1f})")
        if bb[1] < border_pad_px:
            clips.append(f"{label}:bottom({bb[1]:.1f}<{border_pad_px})")
        if bb[3] > fig_h_px - border_pad_px:
            clips.append(f"{label}:top({bb[3]:.1f}>{fig_h_px - border_pad_px:.1f})")

    for i, t in enumerate(getattr(fig, "texts", []) or []):
        if t.get_visible() and str(t.get_text() or "").strip():
            _inspect_box(f"fig.text[{i}]", _bbox_tuple(t.get_window_extent(renderer)))
    if getattr(fig, "_suptitle", None) is not None and fig._suptitle.get_visible():
        _inspect_box("suptitle", _bbox_tuple(fig._suptitle.get_window_extent(renderer)))

    for i, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        tbb = ax.get_tightbbox(renderer)
        if tbb is not None:
            _inspect_box(f"ax[{i}]", _bbox_tuple(tbb))
        for j, t in enumerate(ax.texts):
            if t.get_visible() and str(t.get_text() or "").strip():
                _inspect_box(f"ax[{i}].text[{j}]", _bbox_tuple(t.get_window_extent(renderer)))
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            _inspect_box(f"ax[{i}].legend", _bbox_tuple(leg.get_window_extent(renderer)))

    return {
        "fig_w_px": fig_w_px,
        "fig_h_px": fig_h_px,
        "over_left_px": max(0.0, border_pad_px - min_x),
        "over_right_px": max(0.0, max_x - (fig_w_px - border_pad_px)),
        "over_bottom_px": max(0.0, border_pad_px - min_y),
        "over_top_px": max(0.0, max_y - (fig_h_px - border_pad_px)),
        "clips": clips,
    }


def _lift_typography_floor(
    fig: Any,
    target_width_in: float,
    min_eff_pt: float,
    min_median_eff_pt: float = 7.6,
) -> list[str]:
    fig_w_in = max(0.25, float(fig.get_size_inches()[0]))
    scale = float(target_width_in) / fig_w_in
    target_floor = max(float(min_eff_pt), float(min_median_eff_pt))
    req_raw = (target_floor + 0.15) / max(0.1, scale)
    lifted = 0

    def _lift(art: Any, extra: float = 0.0) -> None:
        nonlocal lifted
        if art is None or not hasattr(art, "get_fontsize"):
            return
        if hasattr(art, "get_visible") and not art.get_visible():
            return
        if hasattr(art, "get_text") and not str(art.get_text() or "").strip():
            return
        cur = float(art.get_fontsize())
        floor_pt = req_raw + extra
        if cur < floor_pt:
            art.set_fontsize(round(floor_pt, 2))
            lifted += 1

    for ft in getattr(fig, "texts", []) or []:
        _lift(ft, 0.0)
    if getattr(fig, "_suptitle", None) is not None:
        _lift(fig._suptitle, 1.5)
    for fl in getattr(fig, "legends", []) or []:
        _lift(fl.get_title(), 0.2)
        for lt in fl.get_texts():
            _lift(lt, 0.0)

    for ax in fig.axes:
        if not ax.get_visible():
            continue
        _lift(getattr(ax, "title", None), 1.5)
        _lift(getattr(ax, "_left_title", None), 1.0)
        _lift(getattr(ax, "_right_title", None), 1.0)
        _lift(ax.xaxis.label, 0.6)
        _lift(ax.yaxis.label, 0.6)
        for tk in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            _lift(tk, 0.0)
        for txt in ax.texts:
            _lift(txt, 0.0)
        leg = ax.get_legend()
        if leg is not None:
            _lift(leg.get_title(), 0.2)
            for lt in leg.get_texts():
                _lift(lt, 0.0)

    return [f"Lifted {lifted} text artists to >= {req_raw:.2f} raw pt (eff >= {min_eff_pt:.1f} pt)"] if lifted else []


def _nudge_text_artist(t: Any, ax: Any, dx_px: float, dy_px: float, fig_dpi: float) -> None:
    if hasattr(t, "xyann") and hasattr(t, "textcoords"):
        tc = str(getattr(t, "textcoords", "data") or "data")
        if tc == "offset points":
            scale_pt = 72.0 / max(72.0, float(fig_dpi))
            ox, oy = t.xyann
            t.xyann = (float(ox) + dx_px * scale_pt, float(oy) + dy_px * scale_pt)
            return
        if tc == "offset pixels":
            ox, oy = t.xyann
            t.xyann = (float(ox) + dx_px, float(oy) + dy_px)
            return

    tr = t.get_transform()
    x, y = t.get_position()
    disp = tr.transform((float(x), float(y)))
    new_disp = (float(disp[0]) + dx_px, float(disp[1]) + dy_px)
    new_pos = tr.inverted().transform(new_disp)
    t.set_position((float(new_pos[0]), float(new_pos[1])))


def _has_x_tick_overlap(ax: Any, renderer: Any, pad_px: float = 1.5) -> bool:
    xticks = [
        _bbox_tuple(tk.get_window_extent(renderer))
        for tk in ax.xaxis.get_ticklabels()
        if tk.get_visible() and str(tk.get_text() or "").strip()
    ]
    xticks = [b for b in xticks if _bbox_valid(b)]
    return any(_overlap_boxes(xticks[i], xticks[i + 1], pad_px=pad_px) for i in range(len(xticks) - 1))


def _resolve_ticks(fig: Any, renderer: Any) -> list[str]:
    from matplotlib.ticker import FixedFormatter, MaxNLocator  # noqa: PLC0415

    actions: list[str] = []
    for ax_idx, ax in enumerate(fig.axes):
        if not ax.get_visible() or ax.name == "polar":
            continue
        is_cbar = getattr(ax, "_colorbar", None) is not None or ax.get_label() == "<colorbar>"
        if is_cbar:
            continue
        if not _has_x_tick_overlap(ax, renderer, pad_px=1.5):
            continue

        labels_txt = [str(tk.get_text() or "").strip() for tk in ax.xaxis.get_ticklabels() if tk.get_visible()]
        all_numeric = len(labels_txt) >= 5 and all(re_num(s) for s in labels_txt)
        if all_numeric:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            actions.append(f"Thinned dense numeric x-ticks on ax[{ax_idx}]")
            continue

        # Wrap long underscore-joined categorical labels via FixedFormatter regardless of FuncFormatter wrapper
        if any(len(s) > 16 and "_" in s and "\n" not in s for s in labels_txt):
            wrapped = [s.replace("_", "\n") if (len(s) > 16 and "_" in s and "\n" not in s) else s for s in labels_txt]
            ax.xaxis.set_major_formatter(FixedFormatter(wrapped))

        # Escalate persistent rotation on Tick artists until AABB bboxes separate cleanly
        for deg, ha in ((0, "center"), (40, "right"), (70, "right"), (90, "center")):
            ax.tick_params(axis="x", labelrotation=deg)
            for tick in ax.xaxis.get_major_ticks():
                tick.label1.set_rotation(deg)
                tick.label1.set_horizontalalignment(ha)
            fig.canvas.draw()
            if not _has_x_tick_overlap(ax, fig.canvas.get_renderer(), pad_px=1.5):
                actions.append(f"Formatted/rotated overlapping x-ticks {deg}deg on ax[{ax_idx}]")
                break
        else:
            actions.append(f"Rotated x-ticks 90deg on ax[{ax_idx}]")
    return actions


def re_num(s: str) -> bool:
    try:
        float(s.replace(",", "").replace("−", "-").rstrip("%"))
        return True
    except ValueError:
        return False


def _resolve_legends(fig: Any, renderer: Any, pad_px: float) -> list[str]:
    from matplotlib.collections import LineCollection, PathCollection  # noqa: PLC0415
    from matplotlib.container import BarContainer  # noqa: PLC0415

    actions: list[str] = []
    for ax_idx, ax in enumerate(fig.axes):
        leg = ax.get_legend()
        if leg is None or not leg.get_visible() or ax.name == "polar":
            continue
        lbb = _bbox_tuple(leg.get_window_extent(renderer))
        if not _bbox_valid(lbb):
            continue

        obstacles: list[tuple[float, float, float, float]] = []
        for t in ax.texts:
            if t.get_visible() and str(t.get_text() or "").strip():
                tb = _bbox_tuple(t.get_window_extent(renderer))
                if _bbox_valid(tb):
                    obstacles.append(tb)
        for cont in ax.containers:
            if isinstance(cont, BarContainer):
                for rect in cont.patches:
                    if rect.get_visible():
                        rb = _bbox_tuple(rect.get_window_extent(renderer))
                        if _bbox_valid(rb):
                            obstacles.append(rb)
        for col in ax.collections:
            if isinstance(col, (PathCollection, LineCollection)) and col.get_visible():
                cb = _bbox_tuple(col.get_window_extent(renderer))
                if _bbox_valid(cb):
                    obstacles.append(cb)
        for ln in ax.get_lines():
            if ln.get_visible():
                lb = _bbox_tuple(ln.get_window_extent(renderer))
                if _bbox_valid(lb):
                    obstacles.append(lb)

        colliding = any(_overlap_boxes(lbb, ob, pad_px=pad_px) for ob in obstacles)
        if colliding:
            # First move legend cleanly outside top-right of the axes + give modest margin
            leg.set_bbox_to_anchor((1.02, 1.0), transform=ax.transAxes)
            leg._set_loc(2)  # upper left relative to (1.02, 1.0)
            y0, y1 = ax.get_ylim()
            if math.isfinite(y0) and math.isfinite(y1) and y1 > y0:
                ax.set_ylim(y0, y1 + 0.10 * (y1 - y0))
            actions.append(f"Relocated colliding legend on ax[{ax_idx}] outside upper-right")
    return actions


def _resolve_text_collisions(fig: Any, renderer: Any, pad_px: float) -> int:
    from matplotlib.collections import LineCollection, PathCollection  # noqa: PLC0415
    from matplotlib.container import BarContainer  # noqa: PLC0415
    from matplotlib.patches import FancyBboxPatch  # noqa: PLC0415

    moved = 0
    dpi = float(fig.dpi)
    fig_w_px = float(fig.get_size_inches()[0]) * dpi
    fig_h_px = float(fig.get_size_inches()[1]) * dpi
    edge_margin = 10.0
    eff_pad = float(pad_px) * max(1.0, dpi / 100.0)
    check_pad = eff_pad + 1.5

    angles_deg = (
        90.0, 45.0, 135.0, -90.0, -45.0, -135.0, 0.0, 180.0,
        22.5, 67.5, 112.5, 157.5, -22.5, -67.5, -112.5, -157.5,
    )
    radii_px = (8.0, 14.0, 22.0, 32.0, 44.0, 58.0, 74.0, 94.0, 118.0)

    for ax in fig.axes:
        if not ax.get_visible() or ax.name == "polar":
            continue
        is_cbar = getattr(ax, "_colorbar", None) is not None or ax.get_label() == "<colorbar>"
        if is_cbar:
            continue
        visible_texts = [t for t in ax.texts if t.get_visible() and str(t.get_text() or "").strip()]
        if not visible_texts:
            continue

        ax_bb = _bbox_tuple(ax.get_window_extent(renderer))
        ax_area = max(1.0, (ax_bb[2] - ax_bb[0]) * (ax_bb[3] - ax_bb[1]))
        fixed_obstacles: list[tuple[str, tuple[float, float, float, float]]] = []
        for t_art in (
            getattr(ax, "title", None),
            getattr(ax, "_left_title", None),
            getattr(ax, "_right_title", None),
            ax.xaxis.label,
            ax.yaxis.label,
        ):
            if t_art is not None and t_art.get_visible() and str(t_art.get_text() or "").strip():
                tb = _bbox_tuple(t_art.get_window_extent(renderer))
                if _bbox_valid(tb):
                    fixed_obstacles.append(("title", tb))
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            lbb = _bbox_tuple(leg.get_window_extent(renderer))
            if _bbox_valid(lbb):
                fixed_obstacles.append(("legend", lbb))
        for cont in ax.containers:
            if isinstance(cont, BarContainer):
                for rect in cont.patches:
                    if rect.get_visible():
                        rb = _bbox_tuple(rect.get_window_extent(renderer))
                        if _bbox_valid(rb):
                            fixed_obstacles.append(("bar", rb))
        for patch in ax.patches:
            if isinstance(patch, FancyBboxPatch) and patch.get_visible():
                pbb = _bbox_tuple(patch.get_window_extent(renderer))
                if _bbox_valid(pbb):
                    p_area = (pbb[2] - pbb[0]) * (pbb[3] - pbb[1])
                    if p_area < 0.60 * ax_area:
                        fixed_obstacles.append(("card", pbb))
        for col in ax.collections:
            if not col.get_visible():
                continue
            if isinstance(col, PathCollection):
                offsets = col.get_offsets()
                if offsets is not None and len(offsets) > 0:
                    disp = col.get_offset_transform().transform(np.asarray(offsets, dtype=np.float64))
                    sizes = col.get_sizes()
                    if sizes is None or len(sizes) == 0:
                        radii = np.full(len(disp), 3.0)
                    else:
                        s_arr = np.asarray(sizes, dtype=np.float64)
                        r_arr = np.sqrt(np.maximum(s_arr, 1.0) / np.pi) * (dpi / 72.0)
                        radii = np.resize(r_arr, len(disp))
                    for (cx, cy), rr in zip(disp, radii):
                        if np.isfinite(cx) and np.isfinite(cy):
                            fixed_obstacles.append(("dot", (float(cx - rr), float(cy - rr), float(cx + rr), float(cy + rr))))
            elif isinstance(col, LineCollection):
                tr_col = col.get_transform()
                for seg in col.get_segments():
                    arr = np.asarray(seg, dtype=np.float64)
                    if arr.ndim != 2 or len(arr) < 2:
                        continue
                    disp_seg = tr_col.transform(arr)
                    if not np.all(np.isfinite(disp_seg)):
                        continue
                    x0 = float(np.min(disp_seg[:, 0]))
                    y0 = float(np.min(disp_seg[:, 1]))
                    x1 = float(np.max(disp_seg[:, 0]))
                    y1 = float(np.max(disp_seg[:, 1]))
                    fixed_obstacles.append(("errbar", (x0 - 0.5, y0 - 0.5, x1 + 0.5, y1 + 0.5)))

        for line in getattr(ax, "lines", []) or []:
            if not line.get_visible():
                continue
            ls_str = str(line.get_linestyle() or "")
            if ls_str in ("None", "none", "", " "):
                continue
            if line.get_transform() is not ax.transData:
                disp_ln = _line_display_points(line, ax)
                if disp_ln is not None and len(disp_ln) >= 2:
                    for k_seg in range(len(disp_ln) - 1):
                        p0 = (float(disp_ln[k_seg, 0]), float(disp_ln[k_seg, 1]))
                        p1 = (float(disp_ln[k_seg + 1, 0]), float(disp_ln[k_seg + 1, 1]))
                        clipped = _clip_segment_to_bbox(p0, p1, ax_bb) if line.get_clip_on() else (p0, p1)
                        if clipped is not None:
                            lx0 = min(clipped[0][0], clipped[1][0])
                            ly0 = min(clipped[0][1], clipped[1][1])
                            lx1 = max(clipped[0][0], clipped[1][0])
                            ly1 = max(clipped[0][1], clipped[1][1])
                            fixed_obstacles.append(("refline", (lx0 - 0.5, ly0 - 0.5, lx1 + 0.5, ly1 + 0.5)))

        tick_obstacles: list[tuple[float, float, float, float]] = []
        for tk in list(ax.xaxis.get_ticklabels()) + list(ax.yaxis.get_ticklabels()):
            if tk.get_visible() and str(tk.get_text() or "").strip():
                tkb = _bbox_tuple(tk.get_window_extent(renderer))
                if _bbox_valid(tkb):
                    tick_obstacles.append(tkb)

        text_boxes = [_bbox_tuple(t.get_window_extent(renderer)) for t in visible_texts]
        need_top_headroom = False

        for idx, t in enumerate(visible_texts):
            ba = text_boxes[idx]
            if not _bbox_valid(ba):
                continue

            colliding_bars = [ob for kind, ob in fixed_obstacles if kind == "bar" and _overlap_boxes(ba, ob, pad_px=eff_pad)]
            colliding_errs = [ob for kind, ob in fixed_obstacles if kind == "errbar" and _overlap_boxes(ba, ob, pad_px=eff_pad)]
            has_text_hit = any(
                jdx != idx and _bbox_valid(bb) and _overlap_boxes(ba, bb, pad_px=eff_pad)
                for jdx, bb in enumerate(text_boxes)
            )
            has_obs_hit = any(_overlap_boxes(ba, ob, pad_px=eff_pad) for _, ob in fixed_obstacles)
            if not has_text_hit and not has_obs_hit:
                continue

            candidates: list[tuple[float, float]] = []
            if colliding_bars:
                bar_up = max((ob[3] + check_pad + 3.0) - ba[1] for ob in colliding_bars)
                candidates.extend([(0.0, bar_up), (-10.0, bar_up), (10.0, bar_up)])
            if colliding_errs:
                err_up = max((ob[3] + check_pad + 3.0) - ba[1] for ob in colliding_errs)
                err_down = min((ob[1] - check_pad - 3.0) - ba[3] for ob in colliding_errs)
                candidates.extend([
                    (0.0, err_up), (0.0, err_down),
                    (-14.0, err_up), (14.0, err_up),
                    (-14.0, err_down), (14.0, err_down),
                ])

            # Rotate starting angle order slightly per label index to break ties symmetrically
            rot_shift = idx % 4
            ordered_angles = angles_deg[rot_shift:] + angles_deg[:rot_shift]
            for rad in radii_px:
                for deg in ordered_angles:
                    ang = math.radians(deg)
                    candidates.append((rad * math.cos(ang), rad * math.sin(ang)))

            best_clean: tuple[float, float, float] | None = None
            best_fallback: tuple[float, float, float] | None = None

            for dx, dy in candidates:
                cand_bb = (ba[0] + dx, ba[1] + dy, ba[2] + dx, ba[3] + dy)
                if (
                    cand_bb[0] < edge_margin
                    or cand_bb[2] > fig_w_px - edge_margin
                    or cand_bb[1] < edge_margin
                    or cand_bb[3] > fig_h_px - edge_margin
                ):
                    continue

                hits_obs = 0
                overlap_area = 0.0
                for jdx, bb in enumerate(text_boxes):
                    if jdx == idx or not _bbox_valid(bb):
                        continue
                    if _overlap_boxes(cand_bb, bb, pad_px=check_pad):
                        hits_obs += 1
                        ox = max(0.0, min(cand_bb[2], bb[2]) - max(cand_bb[0], bb[0]) + check_pad)
                        oy = max(0.0, min(cand_bb[3], bb[3]) - max(cand_bb[1], bb[1]) + check_pad)
                        overlap_area += ox * oy
                for _, ob in fixed_obstacles:
                    if _overlap_boxes(cand_bb, ob, pad_px=check_pad):
                        hits_obs += 1
                        ox = max(0.0, min(cand_bb[2], ob[2]) - max(cand_bb[0], ob[0]) + check_pad)
                        oy = max(0.0, min(cand_bb[3], ob[3]) - max(cand_bb[1], ob[1]) + check_pad)
                        overlap_area += ox * oy

                out_ax_penalty = 0.0
                if (
                    cand_bb[0] < ax_bb[0] + 2.0
                    or cand_bb[2] > ax_bb[2] - 2.0
                    or cand_bb[1] < ax_bb[1] + 2.0
                    or cand_bb[3] > ax_bb[3] - 2.0
                ):
                    out_ax_penalty = 250.0

                tick_penalty = 80.0 if any(_overlap_boxes(cand_bb, tkb, pad_px=1.5) for tkb in tick_obstacles) else 0.0
                dist = math.hypot(dx, dy)

                if hits_obs == 0:
                    score = dist + out_ax_penalty + tick_penalty
                    if best_clean is None or score < best_clean[0]:
                        best_clean = (score, dx, dy)
                        if out_ax_penalty == 0.0 and tick_penalty == 0.0 and dist <= 24.0:
                            break
                else:
                    fb_score = hits_obs * 10000.0 + overlap_area + out_ax_penalty + tick_penalty + 0.1 * dist
                    if best_fallback is None or fb_score < best_fallback[0]:
                        best_fallback = (fb_score, dx, dy)

            chosen = best_clean if best_clean is not None else best_fallback
            if chosen is not None:
                _, best_dx, best_dy = chosen
                new_bb = (ba[0] + best_dx, ba[1] + best_dy, ba[2] + best_dx, ba[3] + best_dy)
                if new_bb[3] > ax_bb[3] - 4.0:
                    need_top_headroom = True
                _nudge_text_artist(t, ax, best_dx, best_dy, dpi)
                text_boxes[idx] = new_bb
                moved += 1

        if need_top_headroom:
            y0, y1 = ax.get_ylim()
            if math.isfinite(y0) and math.isfinite(y1) and y1 > y0:
                ax.set_ylim(y0, y1 + 0.12 * (y1 - y0))
    return moved


def _adjust_margins_and_spacing(
    fig: Any,
    renderer: Any,
    collisions: list[dict[str, Any]],
    border_pad_px: float,
) -> list[str]:
    actions: list[str] = []
    clip_info = _measure_border_clips(fig, renderer, border_pad_px=border_pad_px)
    sp = fig.subplotpars
    left, right, bottom, top = float(sp.left), float(sp.right), float(sp.bottom), float(sp.top)
    wspace, hspace = float(sp.wspace), float(sp.hspace)
    changed = False

    w_px = clip_info["fig_w_px"]
    h_px = clip_info["fig_h_px"]
    if clip_info["over_left_px"] > 0.5:
        left = min(0.36, left + clip_info["over_left_px"] / w_px + 0.02)
        changed = True
    if clip_info["over_right_px"] > 0.5:
        right = max(0.60, right - clip_info["over_right_px"] / w_px - 0.02)
        changed = True
    if clip_info["over_bottom_px"] > 0.5:
        bottom = min(0.50, bottom + clip_info["over_bottom_px"] / h_px + 0.03)
        changed = True
    if clip_info["over_top_px"] > 0.5:
        top = max(0.62, top - clip_info["over_top_px"] / h_px - 0.03)
        changed = True

    if any(c.get("rule_code") == "TITLE_LABEL_COLLISION" for c in collisions):
        if len(fig.axes) > 1:
            wspace = min(0.65, wspace + 0.12)
            hspace = min(0.65, hspace + 0.12)
            changed = True

    if changed and left < right - 0.15 and bottom < top - 0.15:
        fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=wspace, hspace=hspace)
        actions.append(
            f"Adjusted margins (L={left:.2f}, R={right:.2f}, B={bottom:.2f}, T={top:.2f}, ws={wspace:.2f}, hs={hspace:.2f})"
        )
    return actions


def repair_figure_layout(
    fig: Any,
    *,
    target_width_in: float = 9.2,
    min_eff_pt: float = 7.0,
    min_median_eff_pt: float = 7.6,
    min_pad_px: float = 2.0,
    border_pad_px: float = 6.0,
    max_iters: int = 12,
) -> dict[str, Any]:
    """Deterministically auto-repair font floor, collisions, tick overlaps, legends, and border clipping."""
    fig.canvas.draw()
    before_col = check_figure_collisions(fig, min_pad_px=min_pad_px)
    before_clip = _measure_border_clips(fig, fig.canvas.get_renderer(), border_pad_px=border_pad_px)
    actions: list[str] = []

    actions.extend(
        _lift_typography_floor(
            fig,
            target_width_in=target_width_in,
            min_eff_pt=min_eff_pt,
            min_median_eff_pt=min_median_eff_pt,
        )
    )
    fig.canvas.draw()
    actions.extend(_resolve_ticks(fig, fig.canvas.get_renderer()))
    fig.canvas.draw()
    actions.extend(_resolve_legends(fig, fig.canvas.get_renderer(), pad_px=min_pad_px))

    for it in range(1, max(1, int(max_iters)) + 1):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        col_rep = check_figure_collisions(fig, min_pad_px=min_pad_px)
        clip_rep = _measure_border_clips(fig, renderer, border_pad_px=border_pad_px)
        if col_rep["collision_count"] == 0 and len(clip_rep["clips"]) == 0:
            break

        did_work = False
        t_actions = _resolve_ticks(fig, renderer)
        if t_actions:
            actions.extend(t_actions)
            did_work = True
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()

        m_actions = _adjust_margins_and_spacing(fig, renderer, col_rep["collisions"], border_pad_px=border_pad_px)
        if m_actions:
            actions.extend(m_actions)
            did_work = True

        fig.canvas.draw()
        moved = _resolve_text_collisions(fig, fig.canvas.get_renderer(), pad_px=min_pad_px)
        if moved > 0:
            actions.append(f"Iter {it}: repelled {moved} overlapping text labels")
            did_work = True

        if not did_work:
            break

    fig.canvas.draw()
    after_col = check_figure_collisions(fig, min_pad_px=min_pad_px)
    after_clip = _measure_border_clips(fig, fig.canvas.get_renderer(), border_pad_px=border_pad_px)
    return {
        "schema_version": "danqing.auto_repair.v1.0",
        "before_collisions": int(before_col["collision_count"]),
        "after_collisions": int(after_col["collision_count"]),
        "before_border_clips": len(before_clip["clips"]),
        "after_border_clips": len(after_clip["clips"]),
        "repaired_clean": (after_col["collision_count"] == 0 and len(after_clip["clips"]) == 0),
        "actions_taken": actions,
    }
