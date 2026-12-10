"""Hybrid Mechanism Schematic Engine (`danqing.schematic_engine`).

Separates causal biological topology & deterministic vector typography from optional
AI-generated zero-text entity sprites (`gemini-nano-banana-3` / `gemini-3-pro-image`):
1. `validate_mechanism_graph()` verifies node/edge topology, nomenclature cleanliness,
   zero internal-audit jargon, and binds entity colors from `ENTITY_COLOR_REGISTRY.json`.
2. `generate_entity_sprite()` produces either a zero-text white-background PNG sprite
   via Gemini Image API (or mock hook) or a clean deterministic biological vector icon.
3. `render_mechanism_schematic_svg()` composes an editable layered compartment SVG with
   collision-free Bezier/orthogonal causal edges (`activates`, `inhibits`, `recruits`,
   `transforms`, `hypothesis`), `>= 7.5 pt` Sans typography, and mandatory
   `inspect_svg_canvas()` verification.
"""
from __future__ import annotations

import base64
import html
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from .color_science import optimal_cell_text_hex
from .mpl import find_internal_jargon_hits
from .svg_canvas_forensics import inspect_svg_canvas
from .visual_hygiene import check_publication_nomenclature
from .visual_kb import load_entity_color_registry
from .vlm_forensics import _get_blocked_gcp_projects, _resolve_gcp_project, _resolve_gemini_api_key

_VALID_RELATIONS = {"activates", "inhibits", "recruits", "transforms", "hypothesis"}


def _pick_entity_color(label: str, entity_type: str, reg_entities: dict[str, str], default_hex: str = "#4E79A7") -> str:
    for probe in (label, entity_type):
        if probe in reg_entities:
            return reg_entities[probe]
    low = f"{label} {entity_type}".lower()
    for ent_k, hex_v in reg_entities.items():
        if ent_k.lower() in low or any(tok in low for tok in ent_k.lower().split() if len(tok) >= 4):
            return hex_v
    return default_hex


def validate_mechanism_graph(
    graph_spec: dict[str, Any],
    *,
    registry_path: str | Path | None = None,
    nomenclature_profile: str = "P3_JOURNAL_PRINT_FIG",
) -> dict[str, Any]:
    """Validate mechanism schematic topology, nomenclature hygiene, and entity colors."""
    reg = load_entity_color_registry(registry_path)
    reg_entities = dict(reg.get("entities") or {})

    raw_nodes = list(graph_spec.get("nodes") or [])
    raw_edges = list(graph_spec.get("edges") or [])
    errors: list[str] = []
    node_ids: set[str] = set()
    normalized_nodes: list[dict[str, Any]] = []
    canvas_strings: list[str] = []

    title = str(graph_spec.get("title") or "").strip()
    if title:
        canvas_strings.append(title)

    for idx, nd in enumerate(raw_nodes):
        if not isinstance(nd, dict):
            errors.append(f"Node index {idx} must be a dict")
            continue
        nid = str(nd.get("id") or "").strip()
        label = str(nd.get("label") or "").strip()
        if not nid or not label:
            errors.append(f"Node index {idx} missing required 'id' or 'label'")
            continue
        if nid in node_ids:
            errors.append(f"Duplicate node id {nid!r}")
            continue
        node_ids.add(nid)
        etype = str(nd.get("entity_type") or "Cell").strip()
        compartment = str(nd.get("compartment") or nd.get("layer") or "Microenvironment").strip()
        tier = int(nd.get("tier") if nd.get("tier") is not None else min(idx, 3))
        color = str(nd.get("color") or _pick_entity_color(label, etype, reg_entities))
        normalized_nodes.append({
            "id": nid,
            "label": label,
            "entity_type": etype,
            "compartment": compartment,
            "tier": max(0, tier),
            "color": color,
            "claim_id": str(nd.get("claim_id") or "").strip(),
            "sprite_prompt": str(nd.get("sprite_prompt") or f"{label} ({etype})").strip(),
        })
        canvas_strings.append(label)
        canvas_strings.append(compartment)

    normalized_edges: list[dict[str, Any]] = []
    for idx, ed in enumerate(raw_edges):
        if not isinstance(ed, dict):
            errors.append(f"Edge index {idx} must be a dict")
            continue
        src = str(ed.get("source") or "").strip()
        dst = str(ed.get("target") or "").strip()
        rel = str(ed.get("relation") or "activates").strip().lower()
        if src not in node_ids or dst not in node_ids:
            errors.append(f"Edge {idx} references unknown node ({src!r} -> {dst!r})")
            continue
        if rel not in _VALID_RELATIONS:
            errors.append(f"Edge {idx} invalid relation {rel!r}; allowed: {sorted(_VALID_RELATIONS)}")
            continue
        elabel = str(ed.get("label") or "").strip()
        if elabel:
            canvas_strings.append(elabel)
        normalized_edges.append({
            "source": src,
            "target": dst,
            "relation": rel,
            "label": elabel,
            "claim_id": str(ed.get("claim_id") or "").strip(),
        })

    nom = check_publication_nomenclature(canvas_strings, profile=nomenclature_profile, file_name="schematic.svg")
    jargon = find_internal_jargon_hits(canvas_strings)
    if not nom.get("passed", True):
        for f in nom.get("findings") or []:
            if f.get("severity") in ("CRITICAL", "HIGH"):
                errors.append(f"Nomenclature ({f['rule_code']}): {f['detail']}")
    if jargon:
        errors.append(f"Internal jargon leaked in schematic: {jargon[0]['token']!r}")

    return {
        "schema_version": "danqing.mechanism_graph.v1.0",
        "passed": len(errors) == 0,
        "errors": errors,
        "title": title,
        "nodes": normalized_nodes,
        "edges": normalized_edges,
        "nomenclature_report": nom,
        "internal_jargon_hits": jargon,
    }


def _deterministic_vector_sprite_svg(entity_type: str, color: str, cx: float, cy: float, r: float = 11.0) -> str:
    """Emit crisp zero-text biological vector glyph centered at (cx, cy) fitting inside radius r."""
    et = entity_type.lower()
    if "macrophage" in et or "monocyte" in et:
        return (
            f'<g class="sprite-glyph" data-kind="myeloid">'
            f'<path d="M {cx-r:.2f} {cy:.2f} C {cx-r:.2f} {cy-0.9*r:.2f}, {cx+0.8*r:.2f} {cy-r:.2f}, '
            f'{cx+r:.2f} {cy-0.1*r:.2f} C {cx+0.9*r:.2f} {cy+r:.2f}, {cx-0.8*r:.2f} {cy+0.9*r:.2f}, {cx-r:.2f} {cy:.2f} Z" '
            f'fill="{color}" fill-opacity="0.18" stroke="{color}" stroke-width="1.3"/>'
            f'<ellipse cx="{cx-0.15*r:.2f}" cy="{cy+0.05*r:.2f}" rx="{0.42*r:.2f}" ry="{0.32*r:.2f}" fill="{color}" fill-opacity="0.72"/>'
            f'</g>'
        )
    if "ligand" in et or "cytokine" in et or "signal" in et or "molecule" in et:
        pts = [
            (cx - 0.45 * r, cy - 0.25 * r),
            (cx + 0.40 * r, cy - 0.35 * r),
            (cx + 0.15 * r, cy + 0.42 * r),
        ]
        circles = "".join(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{0.26*r:.2f}" fill="{color}" fill-opacity="0.82"/>'
            for px, py in pts
        )
        return f'<g class="sprite-glyph" data-kind="signal">{circles}</g>'
    if "receptor" in et or "checkpoint" in et:
        return (
            f'<g class="sprite-glyph" data-kind="receptor">'
            f'<line x1="{cx:.2f}" y1="{cy+0.7*r:.2f}" x2="{cx:.2f}" y2="{cy-0.05*r:.2f}" stroke="{color}" stroke-width="1.6"/>'
            f'<line x1="{cx:.2f}" y1="{cy-0.05*r:.2f}" x2="{cx-0.55*r:.2f}" y2="{cy-0.65*r:.2f}" stroke="{color}" stroke-width="1.6"/>'
            f'<line x1="{cx:.2f}" y1="{cy-0.05*r:.2f}" x2="{cx+0.55*r:.2f}" y2="{cy-0.65*r:.2f}" stroke="{color}" stroke-width="1.6"/>'
            f'</g>'
        )
    # Default eukaryotic cell with nucleus
    return (
        f'<g class="sprite-glyph" data-kind="cell">'
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{0.82*r:.2f}" fill="{color}" fill-opacity="0.16" stroke="{color}" stroke-width="1.3"/>'
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{0.36*r:.2f}" fill="{color}" fill-opacity="0.75"/>'
        f'</g>'
    )


def generate_entity_sprite(
    entity_label: str,
    *,
    entity_type: str = "Cell",
    color: str = "#4E79A7",
    output_dir: str | Path | None = None,
    model: str = "gemini-nano-banana-3",
    transport: str = "off",
    mock_image_fn: Callable[[str, str], bytes] | None = None,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    """Generate a pure-white-background zero-text PNG sprite via Gemini Image API or deterministic SVG fallback."""
    strict_prompt = (
        f"Isolated scientific flat-vector-style biological icon of {entity_label} ({entity_type}), "
        f"primary accent hex {color}, centered on a pure solid white #FFFFFF background. "
        "STRICT RULES: ZERO text, ZERO letters, ZERO words, ZERO numbers, ZERO labels, ZERO arrows."
    )
    slug = re.sub(r"[^A-Za-z0-9]+", "_", entity_label).strip("_").lower() or "entity"

    raw_bytes: bytes | None = None
    source_kind = "deterministic_vector_glyph"
    status = "OK_VECTOR"

    if mock_image_fn is not None:
        raw_bytes = mock_image_fn(entity_label, strict_prompt)
        source_kind = "mock_png_sprite"
        status = "OK"
    elif transport != "off":
        gcp_proj = _resolve_gcp_project()
        api_key = _resolve_gemini_api_key()
        if gcp_proj in _get_blocked_gcp_projects() and not api_key:
            status = "SKIPPED_SUSPENDED_GCP"
        elif api_key:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            payload = {
                "contents": [{"role": "user", "parts": [{"text": strict_prompt}]}],
                "generationConfig": {"responseModalities": ["IMAGE"]},
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                for cand in body.get("candidates") or []:
                    for pt in (cand.get("content") or {}).get("parts") or []:
                        inline = pt.get("inlineData") or pt.get("inline_data")
                        if isinstance(inline, dict) and inline.get("data"):
                            raw_bytes = base64.b64decode(inline["data"])
                            source_kind = f"gemini_image:{model}"
                            status = "OK"
                            break
                    if raw_bytes:
                        break
            except urllib.error.HTTPError as exc:
                status = f"HTTP_ERROR_{exc.code}"
            except Exception as exc:
                status = f"ERROR:{type(exc).__name__}"

    png_path: str | None = None
    if raw_bytes and output_dir is not None:
        out_d = Path(output_dir).expanduser().resolve()
        out_d.mkdir(parents=True, exist_ok=True)
        out_p = out_d / f"{slug}_sprite.png"
        out_p.write_bytes(raw_bytes)
        png_path = str(out_p)

    return {
        "entity_label": entity_label,
        "entity_type": entity_type,
        "source_kind": source_kind,
        "status": status,
        "png_path": png_path,
        "png_base64": base64.b64encode(raw_bytes).decode("ascii") if raw_bytes else None,
        "vector_svg_fn": lambda cx, cy, r=11.0: _deterministic_vector_sprite_svg(entity_type, color, cx, cy, r),
    }


def render_mechanism_schematic_svg(
    graph_spec: dict[str, Any],
    output_svg_path: str | Path,
    *,
    width_in: float = 7.2,
    height_in: float | None = None,
    font_pt: float = 7.5,
    registry_path: str | Path | None = None,
    sprites: dict[str, dict[str, Any]] | None = None,
    nomenclature_profile: str = "P3_JOURNAL_PRINT_FIG",
) -> dict[str, Any]:
    """Compose an editable vector mechanism schematic SVG with zero-collision geometry and audit it."""
    validated = validate_mechanism_graph(
        graph_spec,
        registry_path=registry_path,
        nomenclature_profile=nomenclature_profile,
    )
    if not validated["passed"]:
        return {
            "schema_version": "danqing.schematic_render.v1.0",
            "strict_passed": False,
            "validation": validated,
            "svg_manifest": None,
        }

    nodes = validated["nodes"]
    edges = validated["edges"]
    tiers = sorted({nd["tier"] for nd in nodes}) or [0]
    by_tier: dict[int, list[dict[str, Any]]] = {t: [] for t in tiers}
    for nd in nodes:
        by_tier[nd["tier"]].append(nd)

    max_rows = max((len(v) for v in by_tier.values()), default=1)
    w_pt = float(width_in) * 72.0
    if height_in is None:
        h_pt = max(210.0, 74.0 + max_rows * 86.0)
        height_in = h_pt / 72.0
    else:
        h_pt = float(height_in) * 72.0

    pad_x = 10.0
    top_title_h = 34.0 if validated["title"] else 14.0
    bottom_pad = 16.0
    usable_w = w_pt - 2.0 * pad_x
    usable_h = h_pt - top_title_h - bottom_pad

    n_tiers = len(tiers)
    card_h = 62.0

    # Compute per-node horizontal box width with generous breathing room, then balance inter-tier arrow gutters
    node_want_w: dict[str, float] = {}
    col_w: dict[int, float] = {}
    for t_val in tiers:
        max_w_t = 122.0
        for nd in by_tier[t_val]:
            want_w = max(122.0, len(nd["label"]) * 7.2 + 28.0)
            node_want_w[nd["id"]] = want_w
            if want_w > max_w_t:
                max_w_t = want_w
        col_w[t_val] = max_w_t

    min_gutter = 48.0 if n_tiers > 1 else 0.0
    if n_tiers > 1:
        max_box_total = max(82.0 * n_tiers, usable_w - min_gutter * (n_tiers - 1))
        total_col_w = sum(col_w.values())
        if total_col_w > max_box_total and total_col_w > 0.0:
            scale_f = max_box_total / total_col_w
            col_w = {t_val: max(82.0, col_w[t_val] * scale_f) for t_val in tiers}
        gutter = max(16.0, (usable_w - sum(col_w.values())) / float(n_tiers - 1))
    else:
        col_w[tiers[0]] = min(col_w[tiers[0]], usable_w)
        gutter = 0.0

    # Place nodes inside variable-width tier columns
    pos_map: dict[str, dict[str, float]] = {}
    compartments_by_tier: dict[int, str] = {}
    tier_cx: dict[int, float] = {}
    cursor_x = pad_x if n_tiers > 1 else pad_x + 0.5 * max(0.0, usable_w - col_w[tiers[0]])
    for t_val in tiers:
        col_nodes = by_tier[t_val]
        cw_t = col_w[t_val]
        cx_col = cursor_x + 0.5 * cw_t
        tier_cx[t_val] = cx_col
        compartments_by_tier[t_val] = col_nodes[0]["compartment"]
        for r_idx, nd in enumerate(col_nodes):
            cy_row = top_title_h + 18.0 + (r_idx + 0.5) * (usable_h - 18.0) / max(1, len(col_nodes))
            eff_cw = min(node_want_w[nd["id"]], cw_t)
            x0 = cx_col - 0.5 * eff_cw
            y0 = cy_row - 0.5 * card_h
            pos_map[nd["id"]] = {
                "cx": cx_col,
                "cy": cy_row,
                "x0": x0,
                "y0": y0,
                "x1": x0 + eff_cw,
                "y1": y0 + card_h,
                "w": eff_cw,
                "h": card_h,
            }
        cursor_x += cw_t + gutter

    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_pt:.2f}pt" height="{h_pt:.2f}pt" viewBox="0 0 {w_pt:.2f} {h_pt:.2f}">',
        '<defs>'
        '<marker id="arrow-act" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        '<path d="M 0 1 L 9 5 L 0 9 z" fill="#1F2937"/>'
        '</marker>'
        '<marker id="arrow-hyp" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        '<path d="M 0 1 L 9 5 L 0 9 z" fill="#64748B"/>'
        '</marker>'
        '<marker id="arrow-inh" viewBox="0 0 8 10" refX="7" refY="5" markerWidth="6" markerHeight="8" orient="auto">'
        '<line x1="7" y1="1" x2="7" y2="9" stroke="#C85A53" stroke-width="2.2"/>'
        '</marker>'
        '</defs>',
        f'<rect x="0" y="0" width="{w_pt:.2f}" height="{h_pt:.2f}" fill="#FFFFFF"/>',
    ]

    if validated["title"]:
        svg_parts.append(
            f'<text x="{w_pt/2:.2f}" y="20.0" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{font_pt + 2.5:.1f}pt" font-weight="bold" fill="#000000" text-anchor="middle">'
            f'{html.escape(validated["title"])}</text>'
        )

    # Tier / Compartment header captions strictly above node cards
    for t_val in tiers:
        cx_col = tier_cx[t_val]
        comp_lbl = compartments_by_tier[t_val]
        svg_parts.append(
            f'<text x="{cx_col:.2f}" y="{top_title_h + 10.0:.2f}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{font_pt:.1f}pt" font-weight="bold" fill="#475569" text-anchor="middle">'
            f'{html.escape(comp_lbl)}</text>'
        )

    # Render nodes (upper sprite icon + lower text label cleanly enclosed inside border rect)
    for nd in nodes:
        p = pos_map[nd["id"]]
        col = nd["color"]
        svg_parts.append(
            f'<rect x="{p["x0"]:.2f}" y="{p["y0"]:.2f}" width="{p["w"]:.2f}" height="{p["h"]:.2f}" '
            f'rx="6" fill="#FFFFFF" stroke="{col}" stroke-width="1.35"/>'
        )
        # Upper sprite center at y0 + 21 (completely clear of lower label baseline at y0 + 49)
        sp_cx = p["cx"]
        sp_cy = p["y0"] + 21.0
        sp_info = (sprites or {}).get(nd["id"]) or (sprites or {}).get(nd["label"])
        if sp_info and sp_info.get("png_base64"):
            svg_parts.append(
                f'<image x="{sp_cx-12:.2f}" y="{sp_cy-12:.2f}" width="24" height="24" '
                f'href="data:image/png;base64,{sp_info["png_base64"]}"/>'
            )
        else:
            svg_parts.append(_deterministic_vector_sprite_svg(nd["entity_type"], col, sp_cx, sp_cy, r=10.5))

        lbl_y = p["y0"] + 48.0
        svg_parts.append(
            f'<text x="{p["cx"]:.2f}" y="{lbl_y:.2f}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{font_pt:.1f}pt" font-weight="normal" fill="#000000" text-anchor="middle">'
            f'{html.escape(nd["label"])}</text>'
        )

    # Render causal edges strictly in inter-card gutter with optional label cleanly offset above the curve
    for e_idx, ed in enumerate(edges):
        sp = pos_map[ed["source"]]
        dp = pos_map[ed["target"]]
        rel = ed["relation"]
        if sp["cx"] < dp["cx"] - 5.0:
            sx, sy = sp["x1"] + 2.0, sp["cy"]
            dx, dy = dp["x0"] - 3.0, dp["cy"]
        elif sp["cx"] > dp["cx"] + 5.0:
            sx, sy = sp["x0"] - 2.0, sp["cy"]
            dx, dy = dp["x1"] + 3.0, dp["cy"]
        else:
            # Same tier vertical arrow on the right edge
            sx, sy = sp["x1"] - 12.0, sp["y1"] + 2.0 if sp["cy"] < dp["cy"] else sp["y0"] - 2.0
            dx, dy = dp["x1"] - 12.0, dp["y0"] - 3.0 if sp["cy"] < dp["cy"] else dp["y1"] + 3.0

        mx = 0.5 * (sx + dx)
        my = 0.5 * (sy + dy)
        stroke = "#C85A53" if rel == "inhibits" else ("#64748B" if rel == "hypothesis" else "#1F2937")
        dash = ' stroke-dasharray="4,3"' if rel == "hypothesis" else ""
        marker = "url(#arrow-inh)" if rel == "inhibits" else ("url(#arrow-hyp)" if rel == "hypothesis" else "url(#arrow-act)")
        svg_parts.append(
            f'<path d="M {sx:.2f} {sy:.2f} C {mx:.2f} {sy:.2f}, {mx:.2f} {dy:.2f}, {dx:.2f} {dy:.2f}" '
            f'fill="none" stroke="{stroke}" stroke-width="1.35"{dash} marker-end="{marker}"/>'
        )
        if ed["label"]:
            # Offset edge label safely clear of arrow path
            ly = my - 8.5 if (e_idx % 2 == 0) else my + 13.5
            svg_parts.append(
                f'<text x="{mx:.2f}" y="{ly:.2f}" font-family="Arial, Helvetica, sans-serif" '
                f'font-size="{font_pt:.1f}pt" fill="{stroke}" text-anchor="middle">'
                f'{html.escape(ed["label"])}</text>'
            )

    svg_parts.append("</svg>")
    out_p = Path(output_svg_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(svg_parts), encoding="utf-8")

    manifest = inspect_svg_canvas(
        out_p,
        target_width_in=width_in,
        min_eff_pt=min(7.0, font_pt),
        nomenclature_profile=nomenclature_profile,
    )
    return {
        "schema_version": "danqing.schematic_render.v1.0",
        "svg_path": str(out_p),
        "strict_passed": bool(manifest.get("strict_passed")),
        "validation": validated,
        "svg_manifest": manifest,
    }
