"""Physical 1.5 pt multi-panel alignment gate (`danqing.panel_alignment_v4`).

Supports both:
  1. Matplotlib figures (`extract_matplotlib_panel_boxes`) and Danqing `.canvas.json` manifests.
  2. Backend-neutral JSON layout manifests (e.g. R/patchwork or SVG panel grids) in `pt`, `mm`, `cm`, or `in`.

Infers horizontal rows, vertical columns, and structured unequal-span grids (e.g. two stacked
panels beside one panel spanning both rows) and enforces a default `1.5 pt` physical tolerance
on shared edges, equal-span widths/heights, repeated gutters, and panel-label anchors.
Intentional exceptions require a recorded exemption with a non-empty `reason`; global tolerance
is never weakened silently.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

PANEL_ALIGNMENT_SCHEMA = "danqing.panel_alignment.v1.0"
DEFAULT_TOLERANCE_PT = 1.5

_UNIT_TO_PT: dict[str, float] = {
    "pt": 1.0,
    "in": 72.0,
    "inch": 72.0,
    "inches": 72.0,
    "mm": 72.0 / 25.4,
    "cm": 72.0 / 2.54,
}


def _to_pt(value: float, unit: str) -> float:
    u = str(unit or "pt").strip().lower()
    if u not in _UNIT_TO_PT:
        raise ValueError(f"Unsupported panel alignment unit {unit!r}; expected one of {sorted(_UNIT_TO_PT)}")
    return float(value) * _UNIT_TO_PT[u]


def _normalize_panel_record(raw: Mapping[str, Any], idx: int, unit: str) -> dict[str, Any] | None:
    pid = str(raw.get("id") or raw.get("panel_id") or raw.get("label") or f"panel_{idx + 1}").strip()
    if raw.get("exclude") or raw.get("is_colorbar") or raw.get("is_inset"):
        return None
    if all(k in raw for k in ("x", "y", "width", "height")):
        x0 = _to_pt(float(raw["x"]), unit)
        y0 = _to_pt(float(raw["y"]), unit)
        w = _to_pt(float(raw["width"]), unit)
        h = _to_pt(float(raw["height"]), unit)
        x1, y1 = x0 + w, y0 + h
    elif all(k in raw for k in ("x0", "y0", "x1", "y1")):
        x0 = _to_pt(float(raw["x0"]), unit)
        y0 = _to_pt(float(raw["y0"]), unit)
        x1 = _to_pt(float(raw["x1"]), unit)
        y1 = _to_pt(float(raw["y1"]), unit)
        w, h = x1 - x0, y1 - y0
    elif isinstance(raw.get("bbox"), (list, tuple)) and len(raw["bbox"]) == 4:
        b0, b1, b2, b3 = (float(v) for v in raw["bbox"])
        x0, y0, x1, y1 = _to_pt(b0, unit), _to_pt(b1, unit), _to_pt(b2, unit), _to_pt(b3, unit)
        w, h = x1 - x0, y1 - y0
    else:
        return None

    if w <= 0.5 or h <= 0.5:
        return None

    label_anchor: tuple[float, float] | None = None
    la = raw.get("label_anchor")
    if isinstance(la, Mapping) and "x" in la and "y" in la:
        label_anchor = (_to_pt(float(la["x"]), unit), _to_pt(float(la["y"]), unit))
    elif isinstance(la, (list, tuple)) and len(la) == 2:
        label_anchor = (_to_pt(float(la[0]), unit), _to_pt(float(la[1]), unit))

    rec: dict[str, Any] = {
        "id": pid,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "w": w,
        "h": h,
        "cx": 0.5 * (x0 + x1),
        "cy": 0.5 * (y0 + y1),
        "group": str(raw.get("group") or raw.get("comparable_group") or "default").strip(),
        "row": int(raw["row"]) if raw.get("row") is not None else None,
        "col": int(raw["col"]) if raw.get("col") is not None else None,
        "row_span": int(raw.get("row_span") or 1),
        "col_span": int(raw.get("col_span") or 1),
        "label_anchor": label_anchor,
    }
    return rec


def _panels_from_canvas_manifest(obj: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert Danqing `.canvas.json` `axes_geometries` to top-down physical pt boxes."""
    fig_w_in = float(obj.get("fig_width_in") or 0.0)
    fig_h_in = float(obj.get("fig_height_in") or 0.0)
    target_w_in = float(obj.get("target_width_in") or fig_w_in or 0.0)
    if fig_w_in <= 0.0 or fig_h_in <= 0.0:
        return [], []
    scale = (target_w_in / fig_w_in) if (target_w_in > 0.0) else 1.0
    w_pt = fig_w_in * 72.0 * scale
    h_pt = fig_h_in * 72.0 * scale

    panels: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for idx, ag in enumerate(obj.get("axes_geometries") or []):
        if not isinstance(ag, Mapping):
            continue
        lbl = str(ag.get("label") or ag.get("title") or f"ax_{idx}")
        if ag.get("is_colorbar") or "colorbar" in lbl.lower():
            skipped.append({"id": lbl, "reason": "colorbar"})
            continue
        if ag.get("is_inset"):
            skipped.append({"id": lbl, "reason": "inset"})
            continue
        pos = ag.get("position_fig_frac") or ag.get("bbox_norm") or ag.get("rect_frac")
        if isinstance(pos, (list, tuple)) and len(pos) == 4:
            fx0, fy0, fw, fh = (float(v) for v in pos)
            # matplotlib figure fraction origin is bottom-left; convert to top-down pt
            x0 = fx0 * w_pt
            w = fw * w_pt
            h = fh * h_pt
            y1 = (1.0 - fy0) * h_pt
            y0 = y1 - h
            norm = _normalize_panel_record(
                {"id": lbl, "x": x0, "y": y0, "width": w, "height": h}, idx, "pt"
            )
            if norm is not None:
                panels.append(norm)
        elif isinstance(ag.get("bbox_pt"), (list, tuple)) and len(ag["bbox_pt"]) == 4:
            bx0, by0, bx1, by1 = (float(v) * scale for v in ag["bbox_pt"])
            norm = _normalize_panel_record(
                {"id": lbl, "x0": bx0, "y0": by0, "x1": bx1, "y1": by1}, idx, "pt"
            )
            if norm is not None:
                panels.append(norm)
    return panels, skipped


def extract_matplotlib_panel_boxes(fig: Any, *, target_width_in: float | None = None) -> dict[str, Any]:
    """Measure final rendered Matplotlib axes plot-area rectangles in physical `pt` (top-down)."""
    fig.canvas.draw()
    fig_w_in, fig_h_in = (float(v) for v in fig.get_size_inches())
    scale = (float(target_width_in) / fig_w_in) if (target_width_in and fig_w_in > 0.0) else 1.0
    w_pt = fig_w_in * 72.0 * scale
    h_pt = fig_h_in * 72.0 * scale

    panels: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    for idx, ax in enumerate(getattr(fig, "axes", [])):
        if not ax.get_visible():
            continue
        lbl = str(ax.get_label() or "").strip()
        if getattr(ax, "_colorbar", None) is not None or "colorbar" in lbl.lower():
            excluded.append({"id": lbl or f"ax_{idx}", "reason": "colorbar"})
            continue
        pos = ax.get_position()
        x0 = float(pos.x0) * w_pt
        x1 = float(pos.x1) * w_pt
        y0 = (1.0 - float(pos.y1)) * h_pt
        y1 = (1.0 - float(pos.y0)) * h_pt
        panel_entry: dict[str, Any] = {
            "id": str(ax.get_title() or lbl or f"panel_{idx + 1}").strip() or f"panel_{idx + 1}",
            "x": round(x0, 3),
            "y": round(y0, 3),
            "width": round(x1 - x0, 3),
            "height": round(y1 - y0, 3),
        }
        # Detect top-left panel tag (1-2 chars like 'a', 'b', 'A', 'B')
        for t in getattr(ax, "texts", []):
            txt = str(t.get_text() or "").strip()
            if 1 <= len(txt) <= 2 and txt.isalpha():
                try:
                    tx_disp, ty_disp = t.get_transform().transform(t.get_position())
                    fx = float(tx_disp) / max(float(fig.bbox.width), 1.0)
                    fy = float(ty_disp) / max(float(fig.bbox.height), 1.0)
                    lx = fx * w_pt
                    ly = (1.0 - fy) * h_pt
                    if lx <= x0 + 20.0 and ly <= y0 + 20.0:
                        panel_entry["label_anchor"] = [round(lx, 3), round(ly, 3)]
                        panel_entry["id"] = txt
                        break
                except (AttributeError, TypeError, ValueError):
                    continue
        panels.append(panel_entry)
    return {
        "schema_version": PANEL_ALIGNMENT_SCHEMA,
        "unit": "pt",
        "fig_width_pt": round(w_pt, 3),
        "fig_height_pt": round(h_pt, 3),
        "panels": panels,
        "excluded": excluded,
    }


def _cluster_centers(values: Sequence[float], tol: float) -> list[list[int]]:
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    clusters: list[list[int]] = []
    anchors: list[float] = []
    for idx, val in indexed:
        if clusters and abs(val - anchors[-1]) <= tol:
            clusters[-1].append(idx)
            anchors[-1] = statistics.mean(values[i] for i in clusters[-1])
        else:
            clusters.append([idx])
            anchors.append(val)
    return clusters


def _is_exempted(
    exemptions: Sequence[Mapping[str, Any]],
    rule_code: str,
    panel_ids: Sequence[str],
    applied: list[dict[str, Any]],
) -> bool:
    rc_low = rule_code.lower()
    pids_low = {p.lower() for p in panel_ids}
    rule_aliases = {rc_low}
    if "WIDTH" in rule_code:
        rule_aliases.add("panel-width")
    if "HEIGHT" in rule_code:
        rule_aliases.add("panel-height")
    if "GUTTER" in rule_code:
        rule_aliases.add("gutter")
    if "EDGE" in rule_code:
        rule_aliases.add("edge")
    if "LABEL_ANCHOR" in rule_code:
        rule_aliases.add("label-anchor")

    for ex in exemptions:
        reason = str(ex.get("reason") or "").strip()
        if len(reason) < 4:
            continue
        ex_rule = str(ex.get("rule") or "").strip().lower()
        ex_panel = str(ex.get("panel_id") or ex.get("panel") or "").strip().lower()
        rule_ok = (not ex_rule) or (ex_rule in rule_aliases) or (ex_rule == "*")
        panel_ok = (not ex_panel) or (ex_panel in pids_low)
        if rule_ok and panel_ok:
            applied.append({"rule_code": rule_code, "panel_ids": list(panel_ids), "reason": reason})
            return True
    return False


def _overlap_1d(a0: float, a1: float, b0: float, b1: float) -> float:
    return min(a1, b1) - max(a0, b0)


def audit_panel_alignment(
    spec_or_path: Mapping[str, Any] | str | Path,
    *,
    tolerance_pt: float = DEFAULT_TOLERANCE_PT,
    exemptions: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Audit multi-panel physical edge, size, gutter, and label-anchor alignment at `1.5 pt` tolerance."""
    tol = float(tolerance_pt)
    if tol <= 0.0:
        raise ValueError("tolerance_pt must be positive")

    src_name = "<memory>"
    if isinstance(spec_or_path, (str, Path)):
        p = Path(spec_or_path).expanduser().resolve()
        src_name = p.name
        if not p.is_file():
            return {
                "schema_version": PANEL_ALIGNMENT_SCHEMA,
                "status": "NOT AUDITABLE",
                "verdict": "NOT AUDITABLE",
                "passed": False,
                "exit_code": 2,
                "tolerance_pt": tol,
                "panel_count": 0,
                "reason": f"Alignment manifest not found: {p.name}",
                "findings": [],
                "exemptions_applied": [],
            }
        obj = json.loads(p.read_text(encoding="utf-8"))
    else:
        obj = dict(spec_or_path)

    unit = str(obj.get("unit") or "pt")
    ex_list: list[Mapping[str, Any]] = list(obj.get("exemptions") or [])
    if exemptions:
        ex_list.extend(exemptions)

    skipped: list[dict[str, Any]] = list(obj.get("excluded") or [])
    if "panels" in obj and isinstance(obj["panels"], list):
        panels: list[dict[str, Any]] = []
        for idx, raw_p in enumerate(obj["panels"]):
            if isinstance(raw_p, Mapping):
                norm = _normalize_panel_record(raw_p, idx, unit)
                if norm is not None:
                    panels.append(norm)
                else:
                    skipped.append({"id": str(raw_p.get("id") or f"panel_{idx}"), "reason": "excluded_or_invalid"})
    elif "axes_geometries" in obj and isinstance(obj["axes_geometries"], list):
        panels, cv_skip = _panels_from_canvas_manifest(obj)
        skipped.extend(cv_skip)
    else:
        return {
            "schema_version": PANEL_ALIGNMENT_SCHEMA,
            "status": "NOT AUDITABLE",
            "verdict": "NOT AUDITABLE",
            "passed": False,
            "exit_code": 2,
            "tolerance_pt": tol,
            "panel_count": 0,
            "reason": "Input lacks 'panels' or 'axes_geometries' bounding boxes",
            "findings": [],
            "exemptions_applied": [],
        }

    if len(panels) < 2:
        return {
            "schema_version": PANEL_ALIGNMENT_SCHEMA,
            "status": "NOT AUDITABLE",
            "verdict": "NOT AUDITABLE",
            "passed": False,
            "exit_code": 2,
            "tolerance_pt": tol,
            "panel_count": len(panels),
            "skipped": skipped,
            "reason": f"Need >= 2 comparable panels for alignment check, found {len(panels)}",
            "findings": [],
            "exemptions_applied": [],
        }

    findings: list[dict[str, Any]] = []
    applied_exemptions: list[dict[str, Any]] = []
    comparable_groups: dict[str, list[str]] = {}
    for p in panels:
        comparable_groups.setdefault(p["group"], []).append(p["id"])

    for grp_name, p_ids in comparable_groups.items():
        grp = [p for p in panels if p["group"] == grp_name]
        if len(grp) < 2:
            continue

        # 1. Structured grid boundary inference via shared top/bottom/left/right tracks
        # Equal-row checks: panels sharing substantially overlapping y-ranges (non-spanning peers)
        visited_row_pairs: set[tuple[str, str]] = set()
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                a, b = grp[i], grp[j]
                same_explicit_row = (a["row"] is not None and a["row"] == b["row"] and a["row_span"] == b["row_span"])
                y_ov = _overlap_1d(a["y0"], a["y1"], b["y0"], b["y1"])
                x_ov = _overlap_1d(a["x0"], a["x1"], b["x0"], b["x1"])
                min_h = min(a["h"], b["h"])
                min_w = min(a["w"], b["w"])

                # Same horizontal row (non-stacked side-by-side panels)
                if same_explicit_row or (x_ov <= tol and y_ov > 0.65 * min_h):
                    # Determine whether one is a structured multi-row span beside stacked panels
                    a_is_span = a["h"] > 1.35 * b["h"] or a["row_span"] > b["row_span"]
                    b_is_span = b["h"] > 1.35 * a["h"] or b["row_span"] > a["row_span"]
                    if not (a_is_span or b_is_span):
                        dy0 = abs(a["y0"] - b["y0"])
                        dy1 = abs(a["y1"] - b["y1"])
                        if dy0 > tol or dy1 > tol:
                            if not _is_exempted(ex_list, "PANEL_ROW_EDGE_MISALIGNED", [a["id"], b["id"]], applied_exemptions):
                                findings.append({
                                    "rule_code": "PANEL_ROW_EDGE_MISALIGNED",
                                    "severity": "CRITICAL",
                                    "file": src_name,
                                    "panels": [a["id"], b["id"]],
                                    "delta_top_pt": round(dy0, 3),
                                    "delta_bottom_pt": round(dy1, 3),
                                    "detail": (
                                        f"Same-row panels '{a['id']}' and '{b['id']}' edges diverge "
                                        f"(Δtop={dy0:.2f} pt, Δbottom={dy1:.2f} pt > {tol:.2f} pt)."
                                    ),
                                })
                        # Equal width check only when explicit col_span matches & neither explicitly unequal
                        if a["col_span"] == b["col_span"]:
                            dw = abs(a["w"] - b["w"])
                            if dw > tol:
                                if not _is_exempted(ex_list, "PANEL_ROW_WIDTH_UNEQUAL", [a["id"], b["id"]], applied_exemptions):
                                    findings.append({
                                        "rule_code": "PANEL_ROW_WIDTH_UNEQUAL",
                                        "severity": "HIGH",
                                        "file": src_name,
                                        "panels": [a["id"], b["id"]],
                                        "delta_width_pt": round(dw, 3),
                                        "detail": (
                                            f"Equal-span row panels '{a['id']}' ({a['w']:.2f} pt) and '{b['id']}' "
                                            f"({b['w']:.2f} pt) differ in width by {dw:.2f} pt (> {tol:.2f} pt)."
                                        ),
                                    })
                        visited_row_pairs.add((a["id"], b["id"]))

                # Same vertical column (stacked panels sharing horizontal span)
                same_explicit_col = (a["col"] is not None and a["col"] == b["col"] and a["col_span"] == b["col_span"])
                if same_explicit_col or (y_ov <= tol and x_ov > 0.65 * min_w):
                    a_is_wspan = a["w"] > 1.35 * b["w"] or a["col_span"] > b["col_span"]
                    b_is_wspan = b["w"] > 1.35 * a["w"] or b["col_span"] > a["col_span"]
                    if not (a_is_wspan or b_is_wspan):
                        dx0 = abs(a["x0"] - b["x0"])
                        dx1 = abs(a["x1"] - b["x1"])
                        if dx0 > tol or dx1 > tol:
                            if not _is_exempted(ex_list, "PANEL_COL_EDGE_MISALIGNED", [a["id"], b["id"]], applied_exemptions):
                                findings.append({
                                    "rule_code": "PANEL_COL_EDGE_MISALIGNED",
                                    "severity": "CRITICAL",
                                    "file": src_name,
                                    "panels": [a["id"], b["id"]],
                                    "delta_left_pt": round(dx0, 3),
                                    "delta_right_pt": round(dx1, 3),
                                    "detail": (
                                        f"Same-column panels '{a['id']}' and '{b['id']}' edges diverge "
                                        f"(Δleft={dx0:.2f} pt, Δright={dx1:.2f} pt > {tol:.2f} pt)."
                                    ),
                                })
                        if a["row_span"] == b["row_span"]:
                            dh = abs(a["h"] - b["h"])
                            if dh > tol:
                                if not _is_exempted(ex_list, "PANEL_COL_HEIGHT_UNEQUAL", [a["id"], b["id"]], applied_exemptions):
                                    findings.append({
                                        "rule_code": "PANEL_COL_HEIGHT_UNEQUAL",
                                        "severity": "HIGH",
                                        "file": src_name,
                                        "panels": [a["id"], b["id"]],
                                        "delta_height_pt": round(dh, 3),
                                        "detail": (
                                            f"Equal-span column panels '{a['id']}' ({a['h']:.2f} pt) and '{b['id']}' "
                                            f"({b['h']:.2f} pt) differ in height by {dh:.2f} pt (> {tol:.2f} pt)."
                                        ),
                                    })

        # 2. Structured unequal-span boundary alignment (e.g., 2 stacked left panels vs 1 tall right panel)
        for tall in grp:
            neighbors = [
                p for p in grp
                if p["id"] != tall["id"]
                and _overlap_1d(tall["x0"], tall["x1"], p["x0"], p["x1"]) <= tol
                and _overlap_1d(tall["y0"], tall["y1"], p["y0"], p["y1"]) > 0.5 * min(tall["h"], p["h"])
                and p["h"] * 1.35 < tall["h"]
            ]
            if len(neighbors) >= 2:
                top_n = min(neighbors, key=lambda p: p["y0"])
                bot_n = max(neighbors, key=lambda p: p["y1"])
                d_top = abs(top_n["y0"] - tall["y0"])
                d_bot = abs(bot_n["y1"] - tall["y1"])
                if d_top > tol or d_bot > tol:
                    if not _is_exempted(
                        ex_list,
                        "PANEL_ROW_EDGE_MISALIGNED",
                        [tall["id"], top_n["id"], bot_n["id"]],
                        applied_exemptions,
                    ):
                        findings.append({
                            "rule_code": "PANEL_ROW_EDGE_MISALIGNED",
                            "severity": "CRITICAL",
                            "file": src_name,
                            "panels": [tall["id"], top_n["id"], bot_n["id"]],
                            "delta_top_pt": round(d_top, 3),
                            "delta_bottom_pt": round(d_bot, 3),
                            "detail": (
                                f"Spanning panel '{tall['id']}' outer vertical bounds diverge from stacked peers "
                                f"'{top_n['id']}'..'{bot_n['id']}' (Δtop={d_top:.2f} pt, Δbottom={d_bot:.2f} pt > {tol:.2f} pt)."
                            ),
                        })

        # 3. Repeated horizontal gutters within each row band
        row_clusters = _cluster_centers([p["cy"] for p in grp], tol=max(tol * 2.0, 6.0))
        for rc in row_clusters:
            if len(rc) < 3:
                continue
            r_sorted = sorted((grp[idx] for idx in rc), key=lambda p: p["x0"])
            gutters = [r_sorted[k + 1]["x0"] - r_sorted[k]["x1"] for k in range(len(r_sorted) - 1)]
            if gutters and (max(gutters) - min(gutters)) > tol:
                r_ids = [p["id"] for p in r_sorted]
                if not _is_exempted(ex_list, "PANEL_GUTTER_UNEQUAL", r_ids, applied_exemptions):
                    findings.append({
                        "rule_code": "PANEL_GUTTER_UNEQUAL",
                        "severity": "HIGH",
                        "file": src_name,
                        "panels": r_ids,
                        "gutters_pt": [round(g, 3) for g in gutters],
                        "spread_pt": round(max(gutters) - min(gutters), 3),
                        "detail": (
                            f"Horizontal gutters across row {r_ids} vary by {max(gutters) - min(gutters):.2f} pt "
                            f"({[round(g, 2) for g in gutters]}, tolerance {tol:.2f} pt)."
                        ),
                    })

        # 4. Panel-label anchor alignment across same-row panels
        for rc in row_clusters:
            with_la = [grp[idx] for idx in rc if grp[idx]["label_anchor"] is not None]
            if len(with_la) < 2:
                continue
            dys = [p["label_anchor"][1] - p["y0"] for p in with_la]
            if max(dys) - min(dys) > tol:
                l_ids = [p["id"] for p in with_la]
                if not _is_exempted(ex_list, "PANEL_LABEL_ANCHOR_MISALIGNED", l_ids, applied_exemptions):
                    findings.append({
                        "rule_code": "PANEL_LABEL_ANCHOR_MISALIGNED",
                        "severity": "HIGH",
                        "file": src_name,
                        "panels": l_ids,
                        "delta_y_pt": round(max(dys) - min(dys), 3),
                        "detail": (
                            f"Panel-label vertical anchors across {l_ids} vary by {max(dys) - min(dys):.2f} pt "
                            f"(> {tol:.2f} pt)."
                        ),
                    })

    passed = len(findings) == 0
    return {
        "schema_version": PANEL_ALIGNMENT_SCHEMA,
        "status": "ALIGNMENT-CLEAN" if passed else "FIX BEFORE DELIVERY",
        "verdict": "ALIGNMENT-CLEAN" if passed else "FIX BEFORE DELIVERY",
        "passed": passed,
        "exit_code": 0 if passed else 1,
        "tolerance_pt": tol,
        "panel_count": len(panels),
        "skipped": skipped,
        "comparable_groups": comparable_groups,
        "exemptions_applied": applied_exemptions,
        "findings": findings,
    }
