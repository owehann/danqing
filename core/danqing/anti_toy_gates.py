"""Anti-Toy-Slop Quantitative Visual Forensics Gates (`danqing.anti_toy_gates`).

Deterministic checks catching lazy/toy visual regressions discovered during real Cell Press 2026
side-by-side audits:
  1. `INCONSISTENT_BAR_THICKNESS`: Split-scale multi-axes bar charts whose rendered physical bar
     thickness differs by >20% across sub-axes (e.g. chunky fat major bars beside skinny minor bars).
  2. `UGLY_SCIENTIFIC_OFFSET_TEXT`: Raw Matplotlib scientific offset text (`1e8`, `1e6`, `1e+07`)
     dangling at the corner of an axis instead of normalizing values into clean axis-title units.
  3. `SYNTHETIC_DONUT_EMBEDDING`: Artificial hollow-ring synthetic embeddings where >=8 clusters
     sit on a near-exact circle (`CV(radius) < 0.08`) with zero interior density.
  4. `HOLLOW_CONTAINER_SLOP`: Nested SVG schematic containers (>=3 concentric shells) that hold
     only bare text labels and zero non-text graphical/biological primitives inside.

License: Apache-2.0
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

_SCI_OFFSET_RE = re.compile(
    r"^\s*(?:[+-]?(?:1e[+-]?\d+|×\s*10(?:\^|\^{)?[+-]?\d+}?|10\^\{?[+-]?\d+\}?)|"
    r"\$?\\times\s*10\^\{?[+-]?\d+\}?\$?)\s*$",
    re.I,
)


def _are_split_scale_bar_pair(ax_a: Any, ax_b: Any, orientation: str) -> bool:
    """Return True only when two bar axes form a tight split-scale sub-axis pair,
    never for unrelated multi-panel figures (e.g. Panel A 2-bar vs Panel B 10-bar)."""
    pos_a = ax_a.get_position()
    pos_b = ax_b.get_position()
    title_a = (ax_a.get_title() or "").strip()
    title_b = (ax_b.get_title() or "").strip()
    if title_a and title_b and title_a != title_b:
        return False
    if orientation == "horizontal":
        # Vertically stacked split-scale horizontal bars: strong x-span overlap + tight vertical gap
        ov_x = max(0.0, min(pos_a.x1, pos_b.x1) - max(pos_a.x0, pos_b.x0))
        min_w = max(1e-6, min(pos_a.width, pos_b.width))
        gap_y = max(pos_b.y0 - pos_a.y1, pos_a.y0 - pos_b.y1, 0.0)
        if (ov_x / min_w >= 0.70) and (gap_y <= 0.08):
            return True
        # Side-by-side equal-height untitled split-scale horizontal bar sub-axes
        same_y_band = abs(pos_a.y0 - pos_b.y0) <= 0.02 and abs(pos_a.y1 - pos_b.y1) <= 0.02
        return same_y_band and not (title_a or title_b)
    # Side-by-side split-scale vertical bars: strong y-span overlap + very tight horizontal gap
    ov_y = max(0.0, min(pos_a.y1, pos_b.y1) - max(pos_a.y0, pos_b.y0))
    min_h = max(1e-6, min(pos_a.height, pos_b.height))
    gap_x = max(pos_b.x0 - pos_a.x1, pos_a.x0 - pos_b.x1, 0.0)
    return (ov_y / min_h >= 0.70) and (gap_x <= 0.04)


def audit_anti_toy_slop(
    fig: Any,
    *,
    max_bar_thickness_ratio: float = 1.20,
) -> dict[str, Any]:
    """Audit a live Matplotlib Figure for toy/slop visual regressions."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    findings: list[dict[str, Any]] = []

    # 1. UGLY_SCIENTIFIC_OFFSET_TEXT: raw dangling 1e8 / 1e6 offset text (strict sci regex only)
    for ax_idx, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        for axis_name, axis_obj in (("x", ax.xaxis), ("y", ax.yaxis)):
            off_txt = axis_obj.get_offset_text()
            if off_txt is not None and off_txt.get_visible():
                raw = (off_txt.get_text() or "").strip()
                if raw and _SCI_OFFSET_RE.match(raw):
                    findings.append(
                        {
                            "rule_code": "UGLY_SCIENTIFIC_OFFSET_TEXT",
                            "severity": "HIGH",
                            "axes_index": ax_idx,
                            "axis": axis_name,
                            "offset_text": raw,
                            "detail": (
                                f"Axes[{ax_idx}] {axis_name}-axis shows raw Matplotlib offset text {raw!r}; "
                                "normalize values into clean axis-title units (e.g. 'millions')."
                            ),
                        }
                    )

    # 2. INCONSISTENT_BAR_THICKNESS: physical bar pixel thickness strictly within aligned split-scale pairs
    grouped_thickness: dict[tuple[str, str], list[tuple[int, Any, float]]] = {}
    for ax_idx, ax in enumerate(fig.axes):
        if not ax.get_visible() or not ax.containers:
            continue
        h_conts = [c for c in ax.containers if getattr(c, "orientation", None) == "horizontal" and getattr(c, "patches", None)]
        v_conts = [c for c in ax.containers if getattr(c, "orientation", None) == "vertical" and getattr(c, "patches", None)]
        for kind, conts in (("horizontal", h_conts), ("vertical", v_conts)):
            if not conts:
                continue
            px_vals: list[float] = []
            bar_mode = "single"
            if len(conts) >= 2:
                all_c = [
                    [
                        float(p.get_y() + p.get_height() / 2.0) if kind == "horizontal" else float(p.get_x() + p.get_width() / 2.0)
                        for p in ct.patches
                    ]
                    for ct in conts
                ]
                has_dodge = False
                for ci in range(len(all_c)):
                    for cj in range(ci + 1, len(all_c)):
                        n_cmp = min(len(all_c[ci]), len(all_c[cj]))
                        if n_cmp > 0 and float(np.median([abs(all_c[ci][k] - all_c[cj][k]) for k in range(n_cmp)])) > 1e-3:
                            has_dodge = True
                            break
                    if has_dodge:
                        break
                bar_mode = "dodged" if has_dodge else "stacked"
            for cont in conts:
                for ptch in cont.patches:
                    if not ptch.get_visible():
                        continue
                    bb = ptch.get_window_extent(renderer=renderer)
                    if bb.width <= 0.5 or bb.height <= 0.5:
                        continue
                    px_vals.append(float(bb.height if kind == "horizontal" else bb.width))
            if px_vals:
                grouped_thickness.setdefault((kind, bar_mode), []).append((ax_idx, ax, float(np.median(px_vals))))

    for (kind, bar_mode), records in grouped_thickness.items():
        if len(records) < 2:
            continue
        # Compare ONLY split-scale aligned pairs (never unrelated panels with different bar counts)
        worst_pair: tuple[float, list[tuple[int, float]]] | None = None
        for i in range(len(records)):
            idx_i, ax_i, v_i = records[i]
            if v_i <= 0.5:
                continue
            for j in range(i + 1, len(records)):
                idx_j, ax_j, v_j = records[j]
                if v_j <= 0.5:
                    continue
                if not _are_split_scale_bar_pair(ax_i, ax_j, kind):
                    continue
                ratio = max(v_i, v_j) / min(v_i, v_j)
                if ratio > float(max_bar_thickness_ratio):
                    if worst_pair is None or ratio > worst_pair[0]:
                        worst_pair = (ratio, [(idx_i, v_i), (idx_j, v_j)])
        if worst_pair is not None:
            ratio, pair_recs = worst_pair
            findings.append(
                {
                    "rule_code": "INCONSISTENT_BAR_THICKNESS",
                    "severity": "CRITICAL",
                    "orientation": kind,
                    "bar_mode": bar_mode,
                    "thickness_px_by_axes": {str(i): round(v, 2) for i, v in pair_recs},
                    "ratio": round(ratio, 3),
                    "detail": (
                        f"Split {kind} ({bar_mode}) bar axes have inconsistent physical bar thickness "
                        f"(ratio={ratio:.2f}x > {max_bar_thickness_ratio:.2f}x: "
                        f"{[round(v, 1) for _, v in pair_recs]} px); stack vertically with proportional height_ratios."
                    ),
                }
            )

    return {
        "schema_version": "danqing.anti_toy_slop.v1.0",
        "passed": len(findings) == 0,
        "finding_count": len(findings),
        "findings": findings,
    }


def check_synthetic_donut_embedding(
    xs: Any,
    ys: Any,
    clusters: Any,
    *,
    min_clusters: int = 8,
    max_radius_cv: float = 0.08,
) -> dict[str, Any]:
    """Detect fake hollow-ring synthetic embeddings where all cluster centroids sit on one exact circle."""
    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)
    cl_arr = np.asarray(clusters)
    uniq = list(dict.fromkeys(cl_arr.tolist()))
    if len(uniq) < int(min_clusters):
        return {"is_synthetic_donut": False, "cluster_count": len(uniq), "radius_cv": None, "interior_fraction": None}

    cx_list, cy_list = [], []
    for cl in uniq:
        m = cl_arr == cl
        cx_list.append(float(np.median(x_arr[m])))
        cy_list.append(float(np.median(y_arr[m])))
    cx = np.asarray(cx_list)
    cy = np.asarray(cy_list)
    mx, my = float(np.mean(cx)), float(np.mean(cy))
    radii = np.hypot(cx - mx, cy - my)
    mean_r = float(np.mean(radii))
    cv_r = float(np.std(radii) / max(mean_r, 1e-9))
    # Interior points within 45% of centroid ring radius
    pt_r = np.hypot(x_arr - mx, y_arr - my)
    interior_frac = float(np.mean(pt_r < 0.45 * mean_r))
    is_donut = bool(cv_r < float(max_radius_cv) and interior_frac < 0.02)
    return {
        "is_synthetic_donut": is_donut,
        "rule_code": "SYNTHETIC_DONUT_EMBEDDING" if is_donut else None,
        "cluster_count": len(uniq),
        "radius_cv": round(cv_r, 4),
        "interior_fraction": round(interior_frac, 4),
    }


def _svg_num(raw: str | None) -> float | None:
    if not raw:
        return None
    m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)", str(raw))
    return float(m.group(1)) if m else None


def _shape_bbox(el: ET.Element, tag: str) -> tuple[float, float, float, float] | None:
    if tag == "rect":
        x = _svg_num(el.attrib.get("x")) or 0.0
        y = _svg_num(el.attrib.get("y")) or 0.0
        w = _svg_num(el.attrib.get("width"))
        h = _svg_num(el.attrib.get("height"))
        if w is not None and h is not None and w > 4.0 and h > 4.0:
            return (x, y, x + w, y + h)
    elif tag == "ellipse":
        cx = _svg_num(el.attrib.get("cx"))
        cy = _svg_num(el.attrib.get("cy"))
        rx = _svg_num(el.attrib.get("rx"))
        ry = _svg_num(el.attrib.get("ry"))
        if None not in (cx, cy, rx, ry) and rx > 4.0 and ry > 4.0:
            return (cx - rx, cy - ry, cx + rx, cy + ry)
    elif tag == "circle":
        cx = _svg_num(el.attrib.get("cx"))
        cy = _svg_num(el.attrib.get("cy"))
        r = _svg_num(el.attrib.get("r"))
        if None not in (cx, cy, r) and r > 4.0:
            return (cx - r, cy - r, cx + r, cy + r)
    return None


def _bbox_strictly_contains(outer: tuple[float, float, float, float], inner: tuple[float, float, float, float]) -> bool:
    ox0, oy0, ox1, oy1 = outer
    ix0, iy0, ix1, iy1 = inner
    oa = max(1e-6, (ox1 - ox0) * (oy1 - oy0))
    ia = max(1e-6, (ix1 - ix0) * (iy1 - iy0))
    return (ix0 >= ox0 - 1.0) and (iy0 >= oy0 - 1.0) and (ix1 <= ox1 + 1.0) and (iy1 <= oy1 + 1.0) and (ia < 0.92 * oa)


def audit_svg_hollow_containers(svg_path: str | Path) -> dict[str, Any]:
    """Detect hollow concentric SVG shell stacks (>=3 nested ellipses/circles/rects containing only text, zero icons)."""
    p = Path(svg_path).expanduser().resolve()
    root = ET.fromstring(p.read_text(encoding="utf-8", errors="replace"))
    findings: list[dict[str, Any]] = []

    def _tag(el: ET.Element) -> str:
        return el.tag.split("}", 1)[-1].lower() if isinstance(el.tag, str) else ""

    # Collect all geometric shapes & rich graphic primitives across groups and root
    containers_to_check: list[ET.Element] = [root] + [g for g in root.iter() if _tag(g) == "g"]
    reported_outer_keys: set[tuple[int, int, int, int]] = set()

    for scope_el in containers_to_check:
        cls = (scope_el.attrib.get("class") or "").lower()
        # Direct + nested shell shapes inside this group (rect / ellipse / circle with non-tiny area)
        shapes: list[tuple[ET.Element, str, tuple[float, float, float, float], float]] = []
        rich_primitives: list[ET.Element] = []
        for ch in scope_el.iter():
            if ch is scope_el:
                continue
            tg = _tag(ch)
            if tg in ("path", "polygon", "polyline", "line"):
                rich_primitives.append(ch)
            elif tg in ("rect", "ellipse", "circle"):
                bb = _shape_bbox(ch, tg)
                if bb is not None:
                    area = (bb[2] - bb[0]) * (bb[3] - bb[1])
                    shapes.append((ch, tg, bb, area))

        if len(shapes) < 3:
            continue

        # Sort descending by area and find longest strict nesting chain (>= 3 concentric shells)
        shapes.sort(key=lambda item: item[3], reverse=True)
        n_sh = len(shapes)
        # Skip huge full-canvas background rect (> 85% of largest shape if scope is root)
        dp_len = [1] * n_sh
        dp_prev = [-1] * n_sh
        for i in range(n_sh):
            for j in range(i):
                if _bbox_strictly_contains(shapes[j][2], shapes[i][2]) and dp_len[j] + 1 > dp_len[i]:
                    dp_len[i] = dp_len[j] + 1
                    dp_prev[i] = j
        best_end = max(range(n_sh), key=lambda k: dp_len[k])
        if dp_len[best_end] < 3:
            continue

        chain_idx: list[int] = []
        cur = best_end
        while cur != -1:
            chain_idx.append(cur)
            cur = dp_prev[cur]
        chain_idx.reverse()
        shell_els = {shapes[k][0] for k in chain_idx}
        outer_bb = shapes[chain_idx[0]][2]
        outer_key = tuple(int(round(v)) for v in outer_bb)
        if outer_key in reported_outer_keys:
            continue

        # Check if any non-shell graphic exists inside this scope (rich primitives or small non-shell shapes inside outer_bb)
        non_shell_graphics = [
            el for el in rich_primitives
            if el.attrib.get("data-danqing-role") != "container"
        ]
        for sh_el, _tg, sh_bb, _area in shapes:
            if sh_el not in shell_els and sh_el.attrib.get("data-danqing-role") != "container":
                if _bbox_strictly_contains(outer_bb, sh_bb):
                    non_shell_graphics.append(sh_el)

        if len(non_shell_graphics) == 0:
            reported_outer_keys.add(outer_key)
            findings.append(
                {
                    "rule_code": "HOLLOW_CONTAINER_SLOP",
                    "severity": "HIGH",
                    "class": cls,
                    "shell_count": len(chain_idx),
                    "shell_tags": sorted({shapes[k][1] for k in chain_idx}),
                    "detail": (
                        f"Nested container group ({cls or 'unnamed'}, {len(chain_idx)} concentric shells) "
                        "contains only bare text with zero graphical/biological primitives inside."
                    ),
                }
            )

    return {
        "schema_version": "danqing.hollow_container_audit.v1.1",
        "passed": len(findings) == 0,
        "finding_count": len(findings),
        "findings": findings,
    }


def validate_visual_design_brief(brief: dict[str, Any]) -> dict[str, Any]:
    """Validate a 4-question First-Principles VisualDesignBrief before writing plotting code.

    Forces explicit pre-code scientific visual reasoning instead of rushing into toy templates:
      1. `data_pathology`: what quantitative/structural bottleneck breaks a naive chart here.
      2. `orthogonal_encoding`: how visual channels (position, luminance, hue, separation) stay orthogonal.
      3. `physical_geometry_and_ink`: exact mm proportions, hairline weights, label corridors & typography mode.
      4. `anti_slop_guards`: concrete list (>=2) of toy/misleading failure modes guarded against.
    """
    findings: list[dict[str, Any]] = []
    if not isinstance(brief, dict):
        return {
            "schema_version": "danqing.visual_design_brief.v1.0",
            "passed": False,
            "finding_count": 1,
            "findings": [{"rule_code": "INVALID_DESIGN_BRIEF_TYPE", "severity": "CRITICAL", "detail": "brief must be a dict"}],
        }

    req_prose = (
        ("data_pathology", 16),
        ("orthogonal_encoding", 16),
        ("physical_geometry_and_ink", 16),
    )
    for field, min_len in req_prose:
        val = str(brief.get(field) or "").strip()
        if len(val) < min_len:
            findings.append(
                {
                    "rule_code": "INCOMPLETE_VISUAL_DESIGN_BRIEF",
                    "severity": "HIGH",
                    "field": field,
                    "detail": f"VisualDesignBrief.{field} missing or too short (<{min_len} chars); reason through the visual logic before coding.",
                }
            )

    guards = brief.get("anti_slop_guards")
    if not isinstance(guards, (list, tuple)) or len([g for g in guards if str(g).strip()]) < 2:
        findings.append(
            {
                "rule_code": "MISSING_ANTI_SLOP_GUARDS",
                "severity": "HIGH",
                "field": "anti_slop_guards",
                "detail": "VisualDesignBrief.anti_slop_guards must list >=2 explicit toy/failure modes to guard against.",
            }
        )

    return {
        "schema_version": "danqing.visual_design_brief.v1.0",
        "passed": len(findings) == 0,
        "finding_count": len(findings),
        "findings": findings,
    }
