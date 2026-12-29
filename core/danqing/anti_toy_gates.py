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

_SCI_OFFSET_RE = re.compile(r"^[+-]?(?:1e[+-]?\d+|×?10[+-]?\d+|10\^)", re.I)


def audit_anti_toy_slop(
    fig: Any,
    *,
    max_bar_thickness_ratio: float = 1.08,
) -> dict[str, Any]:
    """Audit a live Matplotlib Figure for toy/slop visual regressions."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    findings: list[dict[str, Any]] = []

    # 1. UGLY_SCIENTIFIC_OFFSET_TEXT: raw dangling 1e8 / 1e6 offset text
    for ax_idx, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        for axis_name, axis_obj in (("x", ax.xaxis), ("y", ax.yaxis)):
            off_txt = axis_obj.get_offset_text()
            if off_txt is not None and off_txt.get_visible():
                raw = (off_txt.get_text() or "").strip()
                if raw and (_SCI_OFFSET_RE.search(raw) or "e" in raw.lower() or "10" in raw):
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

    # 2. INCONSISTENT_BAR_THICKNESS: physical bar pixel height/width across split bar sub-axes
    # Group by (orientation, bar_mode) so legitimate stacked-above-dodged multi-assay panels (e.g.
    # WES stacked bars above paired Normal/Cancer dodged bars) don't false-positive, while fat-vs-skinny
    # split-scale bar charts with identical layout mode are 100% caught!
    grouped_thickness: dict[tuple[str, str], list[tuple[int, float]]] = {}
    for ax_idx, ax in enumerate(fig.axes):
        if not ax.get_visible() or not ax.containers:
            continue
        h_conts = [c for c in ax.containers if getattr(c, "orientation", None) == "horizontal" and getattr(c, "patches", None)]
        v_conts = [c for c in ax.containers if getattr(c, "orientation", None) == "vertical" and getattr(c, "patches", None)]
        for kind, conts in (("horizontal", h_conts), ("vertical", v_conts)):
            if not conts:
                continue
            px_vals: list[float] = []
            # Detect whether multiple containers are dodged side-by-side (any distinct sub-bar centers) vs stacked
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
                grouped_thickness.setdefault((kind, bar_mode), []).append((ax_idx, float(np.median(px_vals))))

    for (kind, bar_mode), records in grouped_thickness.items():
        if len(records) >= 2:
            vals = [v for _, v in records if v > 0.5]
            if len(vals) >= 2:
                ratio = max(vals) / min(vals)
                if ratio > float(max_bar_thickness_ratio):
                    findings.append(
                        {
                            "rule_code": "INCONSISTENT_BAR_THICKNESS",
                            "severity": "CRITICAL",
                            "orientation": kind,
                            "bar_mode": bar_mode,
                            "thickness_px_by_axes": {str(i): round(v, 2) for i, v in records},
                            "ratio": round(ratio, 3),
                            "detail": (
                                f"Split {kind} ({bar_mode}) bar axes have inconsistent physical bar thickness "
                                f"(ratio={ratio:.2f}x > {max_bar_thickness_ratio:.2f}x: "
                                f"{[round(v, 1) for _, v in records]} px); stack vertically with proportional height_ratios."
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


def audit_svg_hollow_containers(svg_path: str | Path) -> dict[str, Any]:
    """Detect hollow concentric SVG shell stacks (>=3 nested ellipses/rects containing only text, zero icons)."""
    p = Path(svg_path).expanduser().resolve()
    root = ET.fromstring(p.read_text(encoding="utf-8", errors="replace"))
    findings: list[dict[str, Any]] = []

    def _tag(el: ET.Element) -> str:
        return el.tag.split("}", 1)[-1].lower() if isinstance(el.tag, str) else ""

    for g in root.iter():
        if _tag(g) != "g":
            continue
        cls = (g.attrib.get("class") or "").lower()
        ellipses = [ch for ch in g if _tag(ch) in ("ellipse", "circle") and (ch.attrib.get("data-danqing-role") == "container" or "matryoshka" in cls)]
        if len(ellipses) >= 3:
            # Count any inner graphical icons (paths, polygons, polylines, nested icon <g>, small shapes)
            non_shell_graphics = [
                el
                for el in g.iter()
                if el is not g
                and el not in ellipses
                and _tag(el) in ("path", "polygon", "polyline", "rect", "circle", "ellipse", "line")
                and el.attrib.get("data-danqing-role") != "container"
            ]
            if len(non_shell_graphics) == 0:
                findings.append(
                    {
                        "rule_code": "HOLLOW_CONTAINER_SLOP",
                        "severity": "HIGH",
                        "class": cls,
                        "shell_count": len(ellipses),
                        "detail": (
                            f"Nested container group ({cls or 'unnamed'}, {len(ellipses)} shells) contains "
                            "only bare text with zero graphical/biological primitives inside."
                        ),
                    }
                )

    return {
        "schema_version": "danqing.hollow_container_audit.v1.0",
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
