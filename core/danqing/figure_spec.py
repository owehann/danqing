"""Coordinate-Free `FigureSpec` Semantic IR & Deterministic Architecture/Flowchart Compiler (`danqing.figure_spec`).

Inspired by `Agent2Figure` and `PaperBanana`: authors specify ONLY semantic hierarchy
(`stages`, `groups`, `nodes`, `edges`, optional `claim_id`) with a hard ban on absolute
coordinate injection (`COORDINATE_INJECTION_FORBIDDEN`). Danqing deterministically solves
typography, hierarchical packing, distributed node ports, and obstacle-free segmented
orthogonal routing, then verifies the emitted vector SVG through `inspect_svg_canvas()`.

License: Apache-2.0
"""
from __future__ import annotations

import html
import math
import textwrap
from pathlib import Path
from typing import Any, Sequence

from .color_science import hex_to_oklch, oklch_to_hex
from .mpl import find_internal_jargon_hits
from .svg_canvas_forensics import inspect_svg_canvas
from .visual_hygiene import check_publication_nomenclature

FIGURE_SPEC_SCHEMA = "danqing.figure_spec.v1.0"
FIGURE_SPEC_COMPILE_SCHEMA = "danqing.figure_spec_compile.v1.0"

FORBIDDEN_COORDINATE_KEYS: frozenset[str] = frozenset(
    {"x", "y", "x0", "y0", "x1", "y1", "cx", "cy", "width", "height"}
)

VALID_EDGE_RELATIONS: frozenset[str] = frozenset(
    {
        "flow",
        "residual",
        "skip",
        "attention",
        "loss",
        "inhibits",
        "feedback",
        "hypothesis",
        "activates",
        "recruits",
        "transforms",
    }
)

_FONT_STACK = "DejaVu Sans, Arial, Helvetica, sans-serif"

THEMES: dict[str, dict[str, Any]] = {
    "nature_ml": {
        "canvas_bg": "#FFFFFF",
        "primary_text": "#000000",
        "secondary_text": "#475569",
        "stage_fill": "#F8FAFC",
        "stage_stroke": "#CBD5E1",
        "group_fill": "#F1F5F9",
        "group_stroke": "#94A3B8",
        "card_fill": "#FFFFFF",
        "accents": ["#2B59C3", "#2A9D8F", "#B45309", "#C85A53", "#6D28D9", "#0E7490"],
    },
    "cell_bio": {
        "canvas_bg": "#FFFFFF",
        "primary_text": "#000000",
        "secondary_text": "#475569",
        "stage_fill": "#F7FAF9",
        "stage_stroke": "#C6D7D3",
        "group_fill": "#EEF5F3",
        "group_stroke": "#8BAFA6",
        "card_fill": "#FFFFFF",
        "accents": ["#1F7A8C", "#4D9078", "#C85A53", "#A47412", "#7A5195", "#3B6998"],
    },
    "neurips_clean": {
        "canvas_bg": "#FFFFFF",
        "primary_text": "#000000",
        "secondary_text": "#475569",
        "stage_fill": "#F8FAFC",
        "stage_stroke": "#CBD5E1",
        "group_fill": "#EEF2FF",
        "group_stroke": "#818CF8",
        "card_fill": "#FFFFFF",
        "accents": ["#3730A3", "#0F766E", "#2563EB", "#9F1239", "#C2410C", "#475569"],
    },
    "danqing_mineral": {
        "canvas_bg": "#FFFFFF",
        "primary_text": "#000000",
        "secondary_text": "#475569",
        "stage_fill": "#FAF9F6",
        "stage_stroke": "#D6D1C7",
        "group_fill": "#F3EFE8",
        "group_stroke": "#A89F91",
        "card_fill": "#FFFFFF",
        "accents": ["#2E5A88", "#3B7A57", "#B84A39", "#9A6F26", "#4E7B8C", "#7A567B"],
    },
    "neurips_minimal": {
        "canvas_bg": "#FFFFFF",
        "primary_text": "#000000",
        "secondary_text": "#475569",
        "stage_fill": "#FAFBFD",
        "stage_stroke": "#CBD5E1",
        "group_fill": "#F4F5F7",
        "group_stroke": "#94A3B8",
        "card_fill": "#FFFFFF",
        "accents": ["#1F2937", "#3B6998", "#A47412", "#3B7A57", "#7A5195", "#B84A39"],
    },
    "cell_2026": {
        "canvas_bg": "#FFFFFF",
        "primary_text": "#111111",
        "secondary_text": "#59636E",
        "stage_fill": "#F6EFE8",
        "stage_stroke": "#D6CEC2",
        "group_fill": "#E8F2E6",
        "group_stroke": "#689660",
        "card_fill": "#FFFFFF",
        "accents": ["#295B77", "#B1756D", "#4D8040", "#B27B4E", "#6F5CA8", "#4E79A7"],
    },
}

VALID_CIRCUIT_BLOCK_KINDS: frozenset[str] = frozenset(
    {"tensor_3d", "layer", "op_plus", "op_mul", "multi_input"}
)

# NeurIPS / ICLR restrained pastel roles: (front_fill, stroke, top_shade_3d, side_shade_3d)
NEURIPS_FILL_ROLES: dict[str, tuple[str, str, str, str]] = {
    "slate": ("#F4F5F7", "#1F2937", "#E9ECEF", "#DEE2E6"),
    "blue": ("#E8F1FA", "#1F2937", "#D5E6F6", "#C2DBF2"),
    "sand": ("#FBF1E1", "#1F2937", "#F5E4C8", "#EED6AE"),
    "sage": ("#E6F3EC", "#1F2937", "#D1E8DC", "#BCDCC9"),
    "lavender": ("#F0EBF8", "#1F2937", "#E2D8F2", "#D3C5EB"),
    "rose": ("#FBEAE8", "#1F2937", "#F6D7D3", "#F0C3BD"),
    "white": ("#FFFFFF", "#1F2937", "#F8FAFC", "#F1F5F9"),
}

_RELATION_DISPLAY: dict[str, dict[str, Any]] = {
    "flow": {"label": "Data Flow", "color": "#1F2937", "dash": "", "marker": "arrow"},
    "residual": {"label": "Residual Skip", "color": "#2B59C3", "dash": "5,3", "marker": "arrow"},
    "skip": {"label": "Skip Connection", "color": "#2B59C3", "dash": "5,3", "marker": "arrow"},
    "attention": {"label": "Attention", "color": "#6D28D9", "dash": "", "marker": "arrow"},
    "loss": {"label": "Loss Signal", "color": "#B45309", "dash": "3,2", "marker": "arrow"},
    "inhibits": {"label": "Inhibits", "color": "#C85A53", "dash": "", "marker": "tbar"},
    "feedback": {"label": "Feedback Loop", "color": "#0F766E", "dash": "5,3", "marker": "arrow"},
    "hypothesis": {"label": "Hypothesis", "color": "#64748B", "dash": "4,3", "marker": "arrow"},
    "activates": {"label": "Activates", "color": "#2A9D8F", "dash": "", "marker": "arrow"},
    "recruits": {"label": "Recruits", "color": "#2E5A88", "dash": "6,2", "marker": "arrow"},
    "transforms": {"label": "Transforms", "color": "#374151", "dash": "", "marker": "arrow"},
}


def _scan_forbidden_coords(obj: Any, path_prefix: str, errors: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in FORBIDDEN_COORDINATE_KEYS:
                errors.append(
                    f"COORDINATE_INJECTION_FORBIDDEN: {path_prefix} contains forbidden coordinate key {k!r}"
                )
            elif isinstance(v, (dict, list)):
                _scan_forbidden_coords(v, f"{path_prefix}.{k}", errors)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                _scan_forbidden_coords(item, f"{path_prefix}[{i}]", errors)


def validate_figure_spec(
    spec: dict[str, Any],
    *,
    mode: str = "paper",
    nomenclature_profile: str = "P3_JOURNAL_PRINT_FIG",
) -> dict[str, Any]:
    """Validate coordinate-free `danqing.figure_spec.v1.0` schema, nomenclature, and referential integrity."""
    errors: list[str] = []
    if not isinstance(spec, dict):
        return {
            "schema_version": FIGURE_SPEC_SCHEMA,
            "passed": False,
            "errors": ["FigureSpec root must be a dictionary"],
            "title": "",
            "subtitle": "",
            "stages": [],
            "groups": [],
            "nodes": [],
            "edges": [],
            "nomenclature_report": {},
            "internal_jargon_hits": [],
        }

    # Hard coordinate-injection ban across panels, stages, groups, nodes, edges (and nested dicts)
    for section in ("panels", "stages", "groups", "nodes", "edges"):
        raw_sec = spec.get(section)
        if raw_sec is not None:
            if not isinstance(raw_sec, list):
                errors.append(f"Section {section!r} must be a list")
            else:
                _scan_forbidden_coords(raw_sec, section, errors)

    # Zero-Subtitle Law in paper mode
    mode_norm = str(mode or "paper").strip().lower()
    title = str(spec.get("title") or "").strip()
    subtitle = str(spec.get("subtitle") or "").strip()
    if mode_norm == "paper" and subtitle:
        errors.append("SUBTITLE_FORBIDDEN_IN_PAPER_MODE: non-empty subtitle is forbidden when mode=='paper'")

    canvas_strings: list[str] = []
    if title:
        canvas_strings.append(title)
    if mode_norm == "ppt" and subtitle:
        canvas_strings.append(subtitle)

    # NeurIPS / ICLR minimalist circuit mode (`panels` list with `panel_kind="neurips_circuit"`)
    raw_panels = spec.get("panels")
    if isinstance(raw_panels, list) and len(raw_panels) > 0:
        norm_panels: list[dict[str, Any]] = []
        panel_ids: set[str] = set()
        for idx, p in enumerate(raw_panels):
            if not isinstance(p, dict):
                errors.append(f"panels[{idx}] must be a dict")
                continue
            pid = str(p.get("id") or f"panel_{idx + 1}").strip()
            if not pid or pid in panel_ids:
                errors.append(f"Duplicate or empty panel id {pid!r}")
                continue
            panel_ids.add(pid)
            pkind = str(p.get("panel_kind") or "neurips_circuit").strip().lower()
            if pkind != "neurips_circuit":
                errors.append(f"panels[{idx}] ({pid!r}) invalid panel_kind {pkind!r}; expected 'neurips_circuit'")
                continue
            direction = str(p.get("direction") or "BT").strip().upper()
            if direction not in ("BT", "TB"):
                errors.append(f"panels[{idx}] ({pid!r}) invalid direction {direction!r}; expected 'BT' or 'TB'")
                continue
            ptitle = str(p.get("title") or "").strip()
            if ptitle:
                canvas_strings.append(ptitle)

            raw_blocks = list(p.get("blocks") or [])
            if not raw_blocks:
                errors.append(f"panels[{idx}] ({pid!r}) must contain at least one block")
            norm_blocks: list[dict[str, Any]] = []
            block_ids: set[str] = set()
            for b_idx, blk in enumerate(raw_blocks):
                if not isinstance(blk, dict):
                    errors.append(f"panels[{idx}].blocks[{b_idx}] must be a dict")
                    continue
                bid = str(blk.get("id") or "").strip()
                bkind = str(blk.get("kind") or "layer").strip().lower()
                if not bid or bid in block_ids:
                    errors.append(f"panels[{idx}].blocks[{b_idx}] missing or duplicate id {bid!r}")
                    continue
                if bkind not in VALID_CIRCUIT_BLOCK_KINDS:
                    errors.append(
                        f"panels[{idx}].blocks[{b_idx}] invalid kind {bkind!r}; allowed: {sorted(VALID_CIRCUIT_BLOCK_KINDS)}"
                    )
                    continue
                frole = str(blk.get("fill_role") or ("slate" if bkind == "tensor_3d" else "white")).strip().lower()
                if frole not in NEURIPS_FILL_ROLES:
                    errors.append(f"panels[{idx}].blocks[{b_idx}] invalid fill_role {frole!r}")
                    continue
                block_ids.add(bid)
                blbl = str(blk.get("label") or "").strip()
                bsub = str(blk.get("sublabel") or "").strip()
                if blbl:
                    canvas_strings.append(blbl)
                if bsub:
                    canvas_strings.append(bsub)
                norm_items: list[dict[str, str]] = []
                if bkind == "multi_input":
                    for it_idx, it in enumerate(blk.get("items") or []):
                        if isinstance(it, dict):
                            ilbl = str(it.get("label") or "").strip()
                            isub = str(it.get("sublabel") or "").strip()
                            irole = str(it.get("fill_role") or "slate").strip().lower()
                        else:
                            ilbl, isub, irole = str(it).strip(), "", "slate"
                        if irole not in NEURIPS_FILL_ROLES:
                            irole = "slate"
                        if ilbl:
                            canvas_strings.append(ilbl)
                        if isub:
                            canvas_strings.append(isub)
                        norm_items.append({"label": ilbl or f"In {it_idx + 1}", "sublabel": isub, "fill_role": irole})
                    if not norm_items:
                        errors.append(f"panels[{idx}].blocks[{b_idx}] multi_input requires non-empty 'items'")
                norm_blocks.append({
                    "id": bid,
                    "kind": bkind,
                    "label": blbl,
                    "sublabel": bsub,
                    "fill_role": frole,
                    "inline_grid": bool(blk.get("inline_grid", False)),
                    "items": norm_items,
                    "claim_id": str(blk.get("claim_id") or "").strip(),
                })

            norm_residuals: list[dict[str, str]] = []
            for r_idx, res in enumerate(p.get("residuals") or []):
                if not isinstance(res, dict):
                    errors.append(f"panels[{idx}].residuals[{r_idx}] must be a dict")
                    continue
                r_from = str(res.get("from") or "").strip()
                r_to = str(res.get("to") or "").strip()
                r_side = str(res.get("side") or "left").strip().lower()
                if r_from not in block_ids or r_to not in block_ids:
                    errors.append(f"panels[{idx}].residuals[{r_idx}] references unknown block ({r_from!r} -> {r_to!r})")
                    continue
                if r_side not in ("left", "right"):
                    r_side = "left"
                rlbl = str(res.get("label") or "").strip()
                if rlbl:
                    canvas_strings.append(rlbl)
                norm_residuals.append({"from": r_from, "to": r_to, "side": r_side, "label": rlbl})

            norm_branches: list[dict[str, str]] = []
            for sb_idx, sb in enumerate(p.get("side_branches") or []):
                if not isinstance(sb, dict):
                    errors.append(f"panels[{idx}].side_branches[{sb_idx}] must be a dict")
                    continue
                sb_tgt = str(sb.get("target") or "").strip()
                sb_src = str(sb.get("source") or "").strip()
                sb_side = str(sb.get("side") or "right").strip().lower()
                if sb_tgt not in block_ids or (sb_src and sb_src not in block_ids):
                    errors.append(f"panels[{idx}].side_branches[{sb_idx}] references unknown block")
                    continue
                if sb_side not in ("left", "right"):
                    sb_side = "right"
                sb_role = str(sb.get("fill_role") or "sand").strip().lower()
                if sb_role not in NEURIPS_FILL_ROLES:
                    sb_role = "sand"
                sblbl = str(sb.get("label") or "").strip()
                sbsub = str(sb.get("sublabel") or "").strip()
                if sblbl:
                    canvas_strings.append(sblbl)
                if sbsub:
                    canvas_strings.append(sbsub)
                norm_branches.append({
                    "target": sb_tgt,
                    "source": sb_src,
                    "side": sb_side,
                    "label": sblbl,
                    "sublabel": sbsub,
                    "fill_role": sb_role,
                })

            norm_brackets: list[dict[str, str]] = []
            for br_idx, br in enumerate(p.get("brackets") or []):
                if not isinstance(br, dict):
                    errors.append(f"panels[{idx}].brackets[{br_idx}] must be a dict")
                    continue
                b_s = str(br.get("start") or "").strip()
                b_e = str(br.get("end") or "").strip()
                b_side = str(br.get("side") or "right").strip().lower()
                if b_s not in block_ids or b_e not in block_ids:
                    errors.append(f"panels[{idx}].brackets[{br_idx}] references unknown block ({b_s!r}..{b_e!r})")
                    continue
                if b_side not in ("left", "right"):
                    b_side = "right"
                brlbl = str(br.get("label") or "").strip()
                if brlbl:
                    canvas_strings.append(brlbl)
                norm_brackets.append({"start": b_s, "end": b_e, "label": brlbl, "side": b_side})

            norm_panels.append({
                "id": pid,
                "tag": str(p.get("tag") or "").strip(),
                "title": ptitle,
                "panel_kind": pkind,
                "direction": direction,
                "blocks": norm_blocks,
                "residuals": norm_residuals,
                "side_branches": norm_branches,
                "brackets": norm_brackets,
                "attention_grid": bool(p.get("attention_grid", False)),
                "claim_id": str(p.get("claim_id") or "").strip(),
            })

        jargon = find_internal_jargon_hits(canvas_strings)
        nom = check_publication_nomenclature(
            canvas_strings,
            profile=nomenclature_profile,
            file_name="figure_spec.svg",
        )
        if jargon:
            errors.append(f"Internal audit jargon leaked in FigureSpec: {jargon[0]['token']!r}")
        if not nom.get("passed", True):
            for f in nom.get("findings") or []:
                if f.get("severity") in ("CRITICAL", "HIGH"):
                    errors.append(f"Nomenclature ({f['rule_code']}): {f['detail']}")

        return {
            "schema_version": FIGURE_SPEC_SCHEMA,
            "passed": len(errors) == 0,
            "errors": errors,
            "title": title,
            "subtitle": subtitle if mode_norm == "ppt" else "",
            "panels": norm_panels,
            "stages": [],
            "groups": [],
            "nodes": [],
            "edges": [],
            "nomenclature_report": nom,
            "internal_jargon_hits": jargon,
        }

    # Normalize stages
    raw_stages = list(spec.get("stages") or [])
    norm_stages: list[dict[str, Any]] = []
    stage_ids: set[str] = set()
    if not raw_stages:
        norm_stages.append({"id": "stage_1", "title": "Pipeline", "accent": ""})
        stage_ids.add("stage_1")
    else:
        for idx, st in enumerate(raw_stages):
            if not isinstance(st, dict):
                errors.append(f"stages[{idx}] must be a dict")
                continue
            sid = str(st.get("id") or "").strip()
            stitle = str(st.get("title") or st.get("label") or "").strip()
            if not sid or not stitle:
                errors.append(f"stages[{idx}] missing required 'id' or 'title'")
                continue
            if sid in stage_ids:
                errors.append(f"Duplicate stage id {sid!r}")
                continue
            stage_ids.add(sid)
            norm_stages.append({
                "id": sid,
                "title": stitle,
                "accent": str(st.get("accent") or st.get("color") or "").strip(),
            })
            canvas_strings.append(stitle)

    default_stage_id = norm_stages[0]["id"] if norm_stages else "stage_1"

    # Normalize groups
    raw_groups = list(spec.get("groups") or [])
    norm_groups: list[dict[str, Any]] = []
    group_ids: set[str] = set()
    group_stage_map: dict[str, str] = {}
    for idx, gp in enumerate(raw_groups):
        if not isinstance(gp, dict):
            errors.append(f"groups[{idx}] must be a dict")
            continue
        gid = str(gp.get("id") or "").strip()
        gtitle = str(gp.get("title") or gp.get("label") or "").strip()
        gstage = str(gp.get("stage") or default_stage_id).strip()
        if not gid or not gtitle:
            errors.append(f"groups[{idx}] missing required 'id' or 'title'")
            continue
        if gid in group_ids or gid in stage_ids:
            errors.append(f"Duplicate group id {gid!r}")
            continue
        if gstage not in stage_ids:
            errors.append(f"groups[{idx}] ({gid!r}) references unknown stage {gstage!r}")
            continue
        group_ids.add(gid)
        group_stage_map[gid] = gstage
        norm_groups.append({
            "id": gid,
            "title": gtitle,
            "stage": gstage,
            "accent": str(gp.get("accent") or gp.get("color") or "").strip(),
        })
        canvas_strings.append(gtitle)

    # Normalize nodes
    raw_nodes = list(spec.get("nodes") or [])
    if not raw_nodes:
        errors.append("FigureSpec must contain at least one node")
    norm_nodes: list[dict[str, Any]] = []
    node_ids: set[str] = set()
    for idx, nd in enumerate(raw_nodes):
        if not isinstance(nd, dict):
            errors.append(f"nodes[{idx}] must be a dict")
            continue
        nid = str(nd.get("id") or "").strip()
        label = str(nd.get("label") or nd.get("title") or "").strip()
        if not nid or not label:
            errors.append(f"nodes[{idx}] missing required 'id' or 'label'")
            continue
        if nid in node_ids or nid in group_ids or nid in stage_ids:
            errors.append(f"Duplicate node id {nid!r}")
            continue
        ngroup = str(nd.get("group") or "").strip()
        if ngroup and ngroup not in group_ids:
            errors.append(f"nodes[{idx}] ({nid!r}) references unknown group {ngroup!r}")
            continue
        nstage = str(nd.get("stage") or (group_stage_map.get(ngroup) if ngroup else default_stage_id)).strip()
        if nstage not in stage_ids:
            errors.append(f"nodes[{idx}] ({nid!r}) references unknown stage {nstage!r}")
            continue
        if ngroup and group_stage_map.get(ngroup) != nstage:
            errors.append(
                f"nodes[{idx}] ({nid!r}) stage {nstage!r} conflicts with group {ngroup!r} stage {group_stage_map.get(ngroup)!r}"
            )
            continue

        node_ids.add(nid)
        sublabel = str(nd.get("sublabel") or "").strip()
        badge = str(nd.get("badge") or "").strip()
        kind = str(nd.get("kind") or nd.get("type") or "module").strip().lower()
        claim_id = str(nd.get("claim_id") or "").strip()
        norm_nodes.append({
            "id": nid,
            "label": label,
            "sublabel": sublabel,
            "badge": badge,
            "kind": kind,
            "stage": nstage,
            "group": ngroup,
            "accent": str(nd.get("accent") or nd.get("color") or "").strip(),
            "claim_id": claim_id,
        })
        canvas_strings.append(label)
        if sublabel:
            canvas_strings.append(sublabel)
        if badge:
            canvas_strings.append(badge)

    # Normalize edges
    raw_edges = list(spec.get("edges") or [])
    norm_edges: list[dict[str, Any]] = []
    for idx, ed in enumerate(raw_edges):
        if not isinstance(ed, dict):
            errors.append(f"edges[{idx}] must be a dict")
            continue
        src = str(ed.get("source") or "").strip()
        dst = str(ed.get("target") or "").strip()
        rel = str(ed.get("relation") or "flow").strip().lower()
        if src not in node_ids or dst not in node_ids:
            errors.append(f"edges[{idx}] references unknown node ({src!r} -> {dst!r})")
            continue
        if rel not in VALID_EDGE_RELATIONS:
            errors.append(f"edges[{idx}] invalid relation {rel!r}; allowed: {sorted(VALID_EDGE_RELATIONS)}")
            continue
        elabel = str(ed.get("label") or "").strip()
        claim_id = str(ed.get("claim_id") or "").strip()
        if elabel:
            canvas_strings.append(elabel)
        norm_edges.append({
            "source": src,
            "target": dst,
            "relation": rel,
            "label": elabel,
            "claim_id": claim_id,
        })

    # Nomenclature and internal jargon firewall (only on visible canvas strings; never on claim_id)
    jargon = find_internal_jargon_hits(canvas_strings)
    nom = check_publication_nomenclature(
        canvas_strings,
        profile=nomenclature_profile,
        file_name="figure_spec.svg",
    )
    if jargon:
        errors.append(f"Internal audit jargon leaked in FigureSpec: {jargon[0]['token']!r}")
    if not nom.get("passed", True):
        for f in nom.get("findings") or []:
            if f.get("severity") in ("CRITICAL", "HIGH"):
                errors.append(f"Nomenclature ({f['rule_code']}): {f['detail']}")

    # v4.0.0 PaperBanana Planner Stage: edge-label-first & no-false-relay-arrow guard
    paperbanana_warnings: list[str] = []
    if norm_nodes and norm_edges:
        in_deg: dict[str, int] = {n["id"]: 0 for n in norm_nodes}
        out_deg: dict[str, int] = {n["id"]: 0 for n in norm_nodes}
        for ed in norm_edges:
            out_deg[ed["source"]] = out_deg.get(ed["source"], 0) + 1
            in_deg[ed["target"]] = in_deg.get(ed["target"], 0) + 1
        node_by_id_chk = {n["id"]: n for n in norm_nodes}
        for nd in norm_nodes:
            nid_c = nd["id"]
            if nd["kind"] == "relay" and in_deg.get(nid_c, 0) == 1 and out_deg.get(nid_c, 0) == 1:
                errors.append(
                    f"PAPERBANANA_FALSE_RELAY_NODE: node {nid_c!r} acts as a pure relay pass-through (1-in/1-out); connect producer directly to consumer."
                )
            elif in_deg.get(nid_c, 0) == 1 and out_deg.get(nid_c, 0) == 1 and nd["kind"] in ("metric", "threshold", "variable", "weight"):
                paperbanana_warnings.append(
                    f"PAPERBANANA_EDGE_LABEL_FIRST: node {nid_c!r} (kind={nd['kind']!r}) should be placed on an edge label rather than as a peer module box."
                )
        if spec.get("enforce_paperbanana_edges"):
            for ed in norm_edges:
                if not ed["label"] and ed["relation"] in ("transforms", "activates", "inhibits", "loss"):
                    errors.append(
                        f"PAPERBANANA_EDGE_LABEL_REQUIRED: edge {ed['source']!r} -> {ed['target']!r} ({ed['relation']}) requires an explicit edge label."
                    )
        # Detect pass-through dummy arrows with identical source/target
        for ed in norm_edges:
            if ed["source"] == ed["target"] and ed["relation"] == "flow":
                errors.append(
                    f"PAPERBANANA_SELF_LOOP_RELAY: flow edge {ed['source']!r} -> {ed['target']!r} is a forbidden self-loop relay."
                )

    return {
        "schema_version": FIGURE_SPEC_SCHEMA,
        "passed": len(errors) == 0,
        "errors": errors,
        "paperbanana_warnings": paperbanana_warnings,
        "title": title,
        "subtitle": subtitle if mode_norm == "ppt" else "",
        "stages": norm_stages,
        "groups": norm_groups,
        "nodes": norm_nodes,
        "edges": norm_edges,
        "nomenclature_report": nom,
        "internal_jargon_hits": jargon,
    }


def _resolve_theme_palette(theme: str, style_dna: Any) -> dict[str, Any]:
    base = dict(THEMES.get(str(theme or "nature_ml").strip().lower(), THEMES["nature_ml"]))
    accents = list(base["accents"])

    swatches: list[str] = []
    if style_dna is not None:
        if hasattr(style_dna, "preview_swatches"):
            swatches = [str(s) for s in getattr(style_dna, "preview_swatches") if str(s).startswith("#")]
        elif isinstance(style_dna, dict):
            raw_sw = style_dna.get("preview_swatches") or []
            swatches = [str(s) for s in raw_sw if str(s).startswith("#")]

    if swatches:
        calibrated: list[str] = []
        for hx in swatches:
            try:
                L, C, h = hex_to_oklch(hx)
                L_safe = min(L, 0.56)
                C_safe = max(0.055, min(C, 0.145))
                calibrated.append(oklch_to_hex(L_safe, C_safe, h).upper())
            except (ValueError, TypeError, ZeroDivisionError):
                continue
        if calibrated:
            accents = calibrated + [c for c in accents if c.upper() not in calibrated]

    base["accents"] = accents
    base["canvas_bg"] = "#FFFFFF"
    base["primary_text"] = "#000000"
    return base


def _render_kind_icon_svg(kind: str, color: str, cx: float, cy: float, r: float = 8.0) -> str:
    """Emit crisp zero-text geometric vector icons strictly inside [cx-r, cx+r] x [cy-r, cy+r]."""
    k = str(kind or "module").strip().lower()
    if k in ("input", "image", "tensor", "patch"):
        # 3-layer offset tensor/patch stack
        s = r * 0.92
        return (
            f'<g class="figspec-icon" data-kind="input">'
            f'<rect x="{cx - s + 3.2:.2f}" y="{cy - s:.2f}" width="{1.25 * s:.2f}" height="{1.25 * s:.2f}" '
            f'rx="1.5" fill="{color}" fill-opacity="0.14" stroke="{color}" stroke-width="1.05"/>'
            f'<rect x="{cx - s + 1.6:.2f}" y="{cy - s + 2.0:.2f}" width="{1.25 * s:.2f}" height="{1.25 * s:.2f}" '
            f'rx="1.5" fill="#FFFFFF" stroke="{color}" stroke-width="1.05"/>'
            f'<rect x="{cx - s:.2f}" y="{cy - s + 4.0:.2f}" width="{1.25 * s:.2f}" height="{1.25 * s:.2f}" '
            f'rx="1.5" fill="{color}" fill-opacity="0.24" stroke="{color}" stroke-width="1.15"/>'
            f'</g>'
        )
    if k in ("attention", "matrix", "cross_attention", "self_attention"):
        # 3x3 attention weight matrix
        cell = (1.68 * r) / 3.0
        ox = cx - 1.5 * cell
        oy = cy - 1.5 * cell
        opacities = [
            [0.85, 0.25, 0.15],
            [0.30, 0.85, 0.45],
            [0.15, 0.35, 0.90],
        ]
        rects: list[str] = []
        for rr in range(3):
            for cc in range(3):
                rects.append(
                    f'<rect x="{ox + cc * cell + 0.5:.2f}" y="{oy + rr * cell + 0.5:.2f}" '
                    f'width="{cell - 1.0:.2f}" height="{cell - 1.0:.2f}" rx="0.8" '
                    f'fill="{color}" fill-opacity="{opacities[rr][cc]:.2f}" stroke="{color}" stroke-width="0.6"/>'
                )
        return f'<g class="figspec-icon" data-kind="attention">{"".join(rects)}</g>'
    if k in ("fusion", "concat", "aggregate", "merge"):
        # Converging multi-stream node
        return (
            f'<g class="figspec-icon" data-kind="fusion">'
            f'<line x1="{cx - 0.85 * r:.2f}" y1="{cy - 0.65 * r:.2f}" x2="{cx:.2f}" y2="{cy:.2f}" stroke="{color}" stroke-width="1.35"/>'
            f'<line x1="{cx - 0.85 * r:.2f}" y1="{cy + 0.65 * r:.2f}" x2="{cx:.2f}" y2="{cy:.2f}" stroke="{color}" stroke-width="1.35"/>'
            f'<line x1="{cx:.2f}" y1="{cy:.2f}" x2="{cx + 0.85 * r:.2f}" y2="{cy:.2f}" stroke="{color}" stroke-width="1.45"/>'
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{0.36 * r:.2f}" fill="#FFFFFF" stroke="{color}" stroke-width="1.35"/>'
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{0.14 * r:.2f}" fill="{color}"/>'
            f'</g>'
        )
    if k in ("loss", "objective", "metric"):
        # Smooth descending loss curve inside mini axes
        x0, x1 = cx - 0.8 * r, cx + 0.85 * r
        y0, y1 = cy - 0.78 * r, cy + 0.78 * r
        return (
            f'<g class="figspec-icon" data-kind="loss">'
            f'<line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x0:.2f}" y2="{y1:.2f}" stroke="#475569" stroke-width="1.05"/>'
            f'<line x1="{x0:.2f}" y1="{y1:.2f}" x2="{x1:.2f}" y2="{y1:.2f}" stroke="#475569" stroke-width="1.05"/>'
            f'<path d="M {x0 + 1.5:.2f} {y0 + 1.2:.2f} Q {cx - 0.1 * r:.2f} {cy + 0.45 * r:.2f} {x1 - 0.8:.2f} {y1 - 2.0:.2f}" '
            f'fill="none" stroke="{color}" stroke-width="1.5"/>'
            f'</g>'
        )
    if k in ("gate", "audit", "verify", "critic", "guardrail"):
        # Verification shield + checkmark
        pts = (
            f"{cx:.2f},{cy - 0.88 * r:.2f} "
            f"{cx + 0.78 * r:.2f},{cy - 0.52 * r:.2f} "
            f"{cx + 0.68 * r:.2f},{cy + 0.25 * r:.2f} "
            f"{cx:.2f},{cy + 0.88 * r:.2f} "
            f"{cx - 0.68 * r:.2f},{cy + 0.25 * r:.2f} "
            f"{cx - 0.78 * r:.2f},{cy - 0.52 * r:.2f}"
        )
        chk = (
            f"{cx - 0.34 * r:.2f},{cy + 0.02 * r:.2f} "
            f"{cx - 0.06 * r:.2f},{cy + 0.32 * r:.2f} "
            f"{cx + 0.40 * r:.2f},{cy - 0.26 * r:.2f}"
        )
        return (
            f'<g class="figspec-icon" data-kind="gate">'
            f'<polygon points="{pts}" fill="{color}" fill-opacity="0.16" stroke="{color}" stroke-width="1.2"/>'
            f'<polyline points="{chk}" fill="none" stroke="{color}" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"/>'
            f'</g>'
        )
    if k in ("output", "readout", "head", "classifier", "prediction"):
        # 3 vertical readout bars on crisp baseline
        bw = 0.38 * r
        y_base = cy + 0.76 * r
        hs = [0.65 * r, 1.35 * r, 1.02 * r]
        xs = [cx - 0.74 * r, cx - 0.19 * r, cx + 0.36 * r]
        bars = "".join(
            f'<rect x="{bx:.2f}" y="{y_base - bh:.2f}" width="{bw:.2f}" height="{bh:.2f}" rx="0.8" '
            f'fill="{color}" fill-opacity="{0.45 + 0.2 * idx:.2f}"/>'
            for idx, (bx, bh) in enumerate(zip(xs, hs))
        )
        return (
            f'<g class="figspec-icon" data-kind="output">{bars}'
            f'<line x1="{cx - 0.85 * r:.2f}" y1="{y_base:.2f}" x2="{cx + 0.85 * r:.2f}" y2="{y_base:.2f}" '
            f'stroke="#475569" stroke-width="1.05"/>'
            f'</g>'
        )
    if k in ("data", "database", "memory", "store", "corpus"):
        # Database cylinder
        rx = 0.74 * r
        ry = 0.28 * r
        top_y = cy - 0.52 * r
        bot_y = cy + 0.52 * r
        return (
            f'<g class="figspec-icon" data-kind="data">'
            f'<rect x="{cx - rx:.2f}" y="{top_y:.2f}" width="{2 * rx:.2f}" height="{bot_y - top_y:.2f}" '
            f'fill="{color}" fill-opacity="0.16" stroke="none"/>'
            f'<line x1="{cx - rx:.2f}" y1="{top_y:.2f}" x2="{cx - rx:.2f}" y2="{bot_y:.2f}" stroke="{color}" stroke-width="1.15"/>'
            f'<line x1="{cx + rx:.2f}" y1="{top_y:.2f}" x2="{cx + rx:.2f}" y2="{bot_y:.2f}" stroke="{color}" stroke-width="1.15"/>'
            f'<ellipse cx="{cx:.2f}" cy="{top_y:.2f}" rx="{rx:.2f}" ry="{ry:.2f}" fill="{color}" fill-opacity="0.28" stroke="{color}" stroke-width="1.15"/>'
            f'<path d="M {cx - rx:.2f} {bot_y:.2f} Q {cx:.2f} {bot_y + 1.8 * ry:.2f} {cx + rx:.2f} {bot_y:.2f}" '
            f'fill="none" stroke="{color}" stroke-width="1.15"/>'
            f'</g>'
        )
    if k in ("cell", "microenvironment", "tissue"):
        return (
            f'<g class="figspec-icon" data-kind="cell">'
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{0.82 * r:.2f}" fill="{color}" fill-opacity="0.16" stroke="{color}" stroke-width="1.2"/>'
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{0.35 * r:.2f}" fill="{color}" fill-opacity="0.72"/>'
            f'</g>'
        )
    if k in ("molecule", "ligand", "signal", "drug", "pathway"):
        p1 = (cx - 0.48 * r, cy - 0.30 * r)
        p2 = (cx + 0.46 * r, cy - 0.36 * r)
        p3 = (cx + 0.08 * r, cy + 0.48 * r)
        return (
            f'<g class="figspec-icon" data-kind="molecule">'
            f'<line x1="{p1[0]:.2f}" y1="{p1[1]:.2f}" x2="{p2[0]:.2f}" y2="{p2[1]:.2f}" stroke="{color}" stroke-width="1.1"/>'
            f'<line x1="{p2[0]:.2f}" y1="{p2[1]:.2f}" x2="{p3[0]:.2f}" y2="{p3[1]:.2f}" stroke="{color}" stroke-width="1.1"/>'
            f'<line x1="{p1[0]:.2f}" y1="{p1[1]:.2f}" x2="{p3[0]:.2f}" y2="{p3[1]:.2f}" stroke="{color}" stroke-width="1.1"/>'
            f'<circle cx="{p1[0]:.2f}" cy="{p1[1]:.2f}" r="{0.25 * r:.2f}" fill="{color}"/>'
            f'<circle cx="{p2[0]:.2f}" cy="{p2[1]:.2f}" r="{0.25 * r:.2f}" fill="{color}" fill-opacity="0.80"/>'
            f'<circle cx="{p3[0]:.2f}" cy="{p3[1]:.2f}" r="{0.25 * r:.2f}" fill="{color}" fill-opacity="0.65"/>'
            f'</g>'
        )
    # Default: module / encoder / decoder / transformer / mlp stacked layers
    w = 1.62 * r
    lh = 0.38 * r
    ys = [cy - 0.72 * r, cy - 0.19 * r, cy + 0.34 * r]
    bars = "".join(
        f'<rect x="{cx - 0.5 * w:.2f}" y="{by:.2f}" width="{w:.2f}" height="{lh:.2f}" rx="1.4" '
        f'fill="{color}" fill-opacity="{0.20 + 0.16 * i:.2f}" stroke="{color}" stroke-width="1.0"/>'
        for i, by in enumerate(ys)
    )
    return f'<g class="figspec-icon" data-kind="module">{bars}</g>'


def _est_text_w(text: str, fs_pt: float) -> float:
    return len(text) * 0.58 * fs_pt


def _text_bbox_forensic(text: str, x: float, y: float, fs_pt: float, anchor: str = "start") -> tuple[float, float, float, float]:
    """Exact mirror of `svg_canvas_forensics.py` text bbox geometry (with conservative width factor)."""
    w = len(text) * 0.57 * fs_pt
    h = 1.05 * fs_pt
    if anchor == "middle":
        x0, x1 = x - 0.5 * w, x + 0.5 * w
    elif anchor == "end":
        x0, x1 = x - w, x
    else:
        x0, x1 = x, x + w
    return (x0, y - 0.82 * h, x1, y + 0.18 * h)


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float) -> bool:
    return (min(a[2], b[2]) - max(a[0], b[0]) > -pad) and (min(a[3], b[3]) - max(a[1], b[1]) > -pad)


def _wrap_lines(text: str, max_chars: int, max_lines: int = 3) -> list[str]:
    clean = " ".join(str(text or "").split())
    if not clean:
        return []
    lines = textwrap.wrap(clean, width=max_chars, break_long_words=False, break_on_hyphens=False)
    if len(lines) <= max_lines:
        return lines
    kept = lines[: max_lines - 1]
    kept.append(" ".join(lines[max_lines - 1 :]))
    return kept


def _emit_orthogonal_segmented_route(
    pts: Sequence[tuple[float, float]],
    *,
    stroke: str,
    stroke_width: float,
    dash: str,
    marker_end: str,
    corner_r: float = 4.5,
) -> tuple[list[str], list[tuple[float, float, float, float]]]:
    """Emit an orthogonal polyline as crisp straight `<line>` segments + tiny rounded corner `<path>` arcs.

    Decomposing into individual straight `<line>` segments and `<= 5 pt` corner arcs ensures
    axis-aligned SVG path bounding boxes remain strictly localized to the actual wire tracks.
    """
    # Deduplicate consecutive identical points and collinear intermediate points
    clean: list[tuple[float, float]] = []
    for pt in pts:
        if not clean or math.hypot(pt[0] - clean[-1][0], pt[1] - clean[-1][1]) > 0.5:
            clean.append(pt)
    if len(clean) < 2:
        return [], []

    # Collapse collinear intermediate vertices
    pts2: list[tuple[float, float]] = [clean[0]]
    for i in range(1, len(clean) - 1):
        p0, p1, p2 = pts2[-1], clean[i], clean[i + 1]
        same_x = abs(p0[0] - p1[0]) < 0.4 and abs(p1[0] - p2[0]) < 0.4
        same_y = abs(p0[1] - p1[1]) < 0.4 and abs(p1[1] - p2[1]) < 0.4
        if not (same_x or same_y):
            pts2.append(p1)
    pts2.append(clean[-1])

    elems: list[str] = []
    seg_bboxes: list[tuple[float, float, float, float]] = []
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""

    n = len(pts2)
    if n == 2:
        x0, y0 = pts2[0]
        x1, y1 = pts2[1]
        elems.append(
            f'<line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x1:.2f}" y2="{y1:.2f}" '
            f'stroke="{stroke}" stroke-width="{stroke_width:.2f}"{dash_attr} marker-end="{marker_end}"/>'
        )
        seg_bboxes.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        return elems, seg_bboxes

    # Compute trimmed endpoints for rounded corners at internal vertices 1..n-2
    trim_in: list[tuple[float, float]] = [pts2[0]]
    trim_out: list[tuple[float, float]] = [pts2[0]]
    for i in range(1, n - 1):
        p_prev, p_cur, p_next = pts2[i - 1], pts2[i], pts2[i + 1]
        d1 = math.hypot(p_cur[0] - p_prev[0], p_cur[1] - p_prev[1])
        d2 = math.hypot(p_next[0] - p_cur[0], p_next[1] - p_cur[1])
        r_eff = min(corner_r, 0.35 * d1, 0.35 * d2)
        if r_eff >= 1.5:
            ux1, uy1 = (p_prev[0] - p_cur[0]) / d1, (p_prev[1] - p_cur[1]) / d1
            ux2, uy2 = (p_next[0] - p_cur[0]) / d2, (p_next[1] - p_cur[1]) / d2
            trim_in.append((p_cur[0] + ux1 * r_eff, p_cur[1] + uy1 * r_eff))
            trim_out.append((p_cur[0] + ux2 * r_eff, p_cur[1] + uy2 * r_eff))
        else:
            trim_in.append(p_cur)
            trim_out.append(p_cur)
    trim_in.append(pts2[-1])
    trim_out.append(pts2[-1])

    for i in range(n - 1):
        a = trim_out[i]
        b = trim_in[i + 1]
        is_last = i == n - 2
        m_attr = f' marker-end="{marker_end}"' if is_last else ""
        if math.hypot(b[0] - a[0], b[1] - a[1]) > 0.3:
            elems.append(
                f'<line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" '
                f'stroke="{stroke}" stroke-width="{stroke_width:.2f}"{dash_attr}{m_attr}/>'
            )
            seg_bboxes.append((min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])))
        if i < n - 2:
            c_in = trim_in[i + 1]
            c_ctrl = pts2[i + 1]
            c_out = trim_out[i + 1]
            if math.hypot(c_out[0] - c_in[0], c_out[1] - c_in[1]) > 0.4:
                elems.append(
                    f'<path d="M {c_in[0]:.2f} {c_in[1]:.2f} Q {c_ctrl[0]:.2f} {c_ctrl[1]:.2f} {c_out[0]:.2f} {c_out[1]:.2f}" '
                    f'fill="none" stroke="{stroke}" stroke-width="{stroke_width:.2f}"{dash_attr}/>'
                )
    return elems, seg_bboxes


def _calibrate_neurips_roles(style_dna: Any) -> dict[str, tuple[str, str, str, str]]:
    """Return restrained NeurIPS/ICLR pastel roles, optionally harmonized to ReferenceStyleDNA hues."""
    roles = dict(NEURIPS_FILL_ROLES)
    swatches: list[str] = []
    if style_dna is not None:
        if hasattr(style_dna, "preview_swatches"):
            swatches = [str(s) for s in getattr(style_dna, "preview_swatches") if str(s).startswith("#")]
        elif isinstance(style_dna, dict):
            swatches = [str(s) for s in (style_dna.get("preview_swatches") or []) if str(s).startswith("#")]
    hues: list[float] = []
    for hx in swatches:
        try:
            _, c, h = hex_to_oklch(hx)
            if c >= 0.025:
                hues.append(h)
        except (ValueError, TypeError, ZeroDivisionError):
            continue
    for role_k, h_val in zip(("blue", "sage", "sand"), hues[:3]):
        roles[role_k] = (
            oklch_to_hex(0.94, 0.028, h_val).upper(),
            "#1F2937",
            oklch_to_hex(0.89, 0.036, h_val).upper(),
            oklch_to_hex(0.84, 0.044, h_val).upper(),
        )
    return roles


def _svg_neurips_op_circle(cx: float, cy: float, *, kind: str = "op_plus", r: float = 8.0) -> str:
    """Pure-vector circular ⊕ / ⊗ operator (zero <text> inside circle -> zero mark collisions)."""
    d = r * 0.50
    if kind == "op_mul":
        d2 = d * 0.78
        inner = (
            f'<line x1="{cx - d2:.2f}" y1="{cy - d2:.2f}" x2="{cx + d2:.2f}" y2="{cy + d2:.2f}" stroke="#1F2937" stroke-width="0.95"/>'
            f'<line x1="{cx - d2:.2f}" y1="{cy + d2:.2f}" x2="{cx + d2:.2f}" y2="{cy - d2:.2f}" stroke="#1F2937" stroke-width="0.95"/>'
        )
    else:
        inner = (
            f'<line x1="{cx - d:.2f}" y1="{cy:.2f}" x2="{cx + d:.2f}" y2="{cy:.2f}" stroke="#1F2937" stroke-width="0.95"/>'
            f'<line x1="{cx:.2f}" y1="{cy - d:.2f}" x2="{cx:.2f}" y2="{cy + d:.2f}" stroke="#1F2937" stroke-width="0.95"/>'
        )
    return (
        f'<g class="nc-op">'
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="#FFFFFF" stroke="#1F2937" stroke-width="0.85"/>'
        f'{inner}</g>'
    )


def _svg_neurips_tensor_3d(
    x0: float,
    y0: float,
    w: float,
    h: float,
    role: tuple[str, str, str, str],
    label: str,
    sublabel: str,
    body_pt: float,
    sub_pt: float,
) -> str:
    """Crisp 3D isometric tensor cuboid (front rect + top/right shaded parallelograms + enclosed text)."""
    fill, stroke, top_s, side_s = role
    dx, dy = 9.0, 6.0
    x1, y1 = x0 + w, y0 + h
    top_pts = f"{x0:.2f},{y0:.2f} {x0 + dx:.2f},{y0 - dy:.2f} {x1 + dx:.2f},{y0 - dy:.2f} {x1:.2f},{y0:.2f}"
    side_pts = f"{x1:.2f},{y0:.2f} {x1 + dx:.2f},{y0 - dy:.2f} {x1 + dx:.2f},{y1 - dy:.2f} {x1:.2f},{y1:.2f}"
    parts = [
        f'<polygon points="{top_pts}" fill="{top_s}" stroke="{stroke}" stroke-width="0.75" stroke-linejoin="round"/>',
        f'<polygon points="{side_pts}" fill="{side_s}" stroke="{stroke}" stroke-width="0.75" stroke-linejoin="round"/>',
        f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{w:.2f}" height="{h:.2f}" rx="1.5" fill="{fill}" stroke="{stroke}" stroke-width="0.75"/>',
    ]
    cx, cy = x0 + 0.5 * w, y0 + 0.5 * h
    if label and sublabel:
        parts.append(
            f'<text x="{cx:.2f}" y="{cy - 2.0:.2f}" font-family="{_FONT_STACK}" '
            f'font-size="{body_pt:.2f}pt" font-weight="bold" fill="#000000" text-anchor="middle">{html.escape(label)}</text>'
        )
        parts.append(
            f'<text x="{cx:.2f}" y="{cy + 9.8:.2f}" font-family="{_FONT_STACK}" '
            f'font-size="{sub_pt:.2f}pt" font-weight="normal" fill="#475569" text-anchor="middle">{html.escape(sublabel)}</text>'
        )
    elif label:
        parts.append(
            f'<text x="{cx:.2f}" y="{cy + 3.0:.2f}" font-family="{_FONT_STACK}" '
            f'font-size="{body_pt:.2f}pt" font-weight="bold" fill="#000000" text-anchor="middle">{html.escape(label)}</text>'
        )
    return "".join(parts)


def _svg_neurips_inline_grid(x0: float, y0: float, size: float = 28.0) -> str:
    """Compact 5x5 soft-shaded causal/attention weight heatmap motif."""
    cell = size / 5.0
    shades = ["#C7DDF4", "#DCEBF8", "#EDF4FB", "#F4F6F9", "#FAFBFD"]
    cells: list[str] = []
    for r in range(5):
        for c in range(5):
            sh = shades[4] if c > r else shades[min(3, r - c)]
            cells.append(
                f'<rect x="{x0 + c * cell:.2f}" y="{y0 + r * cell:.2f}" width="{cell:.2f}" height="{cell:.2f}" '
                f'fill="{sh}" stroke="#94A3B8" stroke-width="0.45"/>'
            )
    return (
        f'<g class="nc-inline-grid">{"".join(cells)}'
        f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{size:.2f}" height="{size:.2f}" fill="none" stroke="#1F2937" stroke-width="0.7"/>'
        f'</g>'
    )


def _measure_neurips_panel(panel: dict[str, Any], body_pt: float, sub_pt: float) -> dict[str, Any]:
    """Compute exact collision-free horizontal lanes and vertical stack coordinates for one NeurIPS circuit panel."""
    blocks = panel["blocks"]
    residuals = panel["residuals"]
    branches = panel["side_branches"]
    brackets = panel["brackets"]
    direction = panel["direction"]

    # Main trunk column width
    main_w = 162.0
    for blk in blocks:
        if blk["kind"] == "multi_input":
            item_w = max((max(34.0, _est_text_w(it["label"], body_pt) + 14.0) for it in blk["items"]), default=38.0)
            main_w = max(main_w, len(blk["items"]) * item_w + max(0, len(blk["items"]) - 1) * 8.0)
        elif blk["kind"] in ("layer", "tensor_3d"):
            lw = max(_est_text_w(blk["label"], body_pt), _est_text_w(blk["sublabel"], sub_pt)) + 26.0
            main_w = max(main_w, lw)

    # Lane widths strictly inner -> outer: Lane 1 residuals -> Lane 2 inline_grid/side_branches -> Lane 3 brackets
    left_res = [r for r in residuals if r["side"] == "left"]
    right_res = [r for r in residuals if r["side"] == "right"]
    left_br = [b for b in branches if b["side"] == "left"]
    right_br = [b for b in branches if b["side"] == "right"]
    left_bk = [b for b in brackets if b["side"] == "left"]
    right_bk = [b for b in brackets if b["side"] == "right"]
    has_inline_grid = any(blk["inline_grid"] for blk in blocks)

    l_res_tracks_w = (16.0 + max(0, len(left_res) - 1) * 14.0) if left_res else 0.0
    l_res_lbl_w = max((_est_text_w(r["label"], sub_pt) + 8.0 for r in left_res if r["label"]), default=0.0)
    l_branch_w = max(
        (max(_est_text_w(b["label"], sub_pt), _est_text_w(b["sublabel"], sub_pt)) + 18.0 for b in left_br),
        default=0.0,
    )
    l_lane2_w = (18.0 + l_branch_w) if left_br else 0.0
    l_bk_w = (14.0 + max((_est_text_w(b["label"], body_pt) + 8.0 for b in left_bk), default=14.0)) if left_bk else 0.0
    left_zone_w = max(16.0, l_res_tracks_w + max(l_res_lbl_w, l_lane2_w) + l_bk_w + 6.0)

    r_res_tracks_w = (16.0 + max(0, len(right_res) - 1) * 14.0) if right_res else 0.0
    r_res_lbl_w = max((_est_text_w(r["label"], sub_pt) + 8.0 for r in right_res if r["label"]), default=0.0)
    r_branch_w = max(
        (max(_est_text_w(b["label"], sub_pt), _est_text_w(b["sublabel"], sub_pt)) + 18.0 for b in right_br),
        default=0.0,
    )
    r_grid_w = 38.0 if has_inline_grid else 0.0
    r_lane2_w = (18.0 + max(r_branch_w, r_grid_w)) if (right_br or has_inline_grid) else 0.0
    r_bk_w = (14.0 + max((_est_text_w(b["label"], body_pt) + 8.0 for b in right_bk), default=14.0)) if right_bk else 0.0
    right_zone_w = max(16.0, 9.0 + r_res_tracks_w + max(r_res_lbl_w, r_lane2_w) + r_bk_w + 6.0)

    # Vertical stack ordering (top-to-bottom visually)
    visual_blocks = list(reversed(blocks)) if direction == "BT" else list(blocks)
    gap_y = 18.0
    heights: dict[str, float] = {}
    for blk in visual_blocks:
        k = blk["kind"]
        if k in ("op_plus", "op_mul"):
            heights[blk["id"]] = 16.0
        elif k == "tensor_3d":
            heights[blk["id"]] = 32.0 if blk["sublabel"] else 25.0
        elif k == "multi_input":
            has_isub = any(it["sublabel"] for it in blk["items"])
            heights[blk["id"]] = 30.0 if has_isub else 23.0
        else:
            heights[blk["id"]] = 32.0 if blk["sublabel"] else 24.0

    stack_h = sum(heights.values()) + gap_y * max(0, len(visual_blocks) - 1) + 14.0
    header_h = 26.0 if (panel["tag"] or panel["title"]) else 8.0
    title_min_w = (20.0 if panel["tag"] else 4.0) + _est_text_w(panel["title"], body_pt + 1.0) + 12.0
    panel_w = max(title_min_w, left_zone_w + main_w + right_zone_w)
    return {
        "panel": panel,
        "visual_blocks": visual_blocks,
        "heights": heights,
        "gap_y": gap_y,
        "main_w": main_w,
        "left_zone_w": left_zone_w,
        "right_zone_w": right_zone_w,
        "l_res_tracks_w": l_res_tracks_w,
        "r_res_tracks_w": r_res_tracks_w,
        "l_branch_w": l_branch_w,
        "r_branch_w": r_branch_w,
        "r_lane2_w": r_lane2_w,
        "l_lane2_w": l_lane2_w,
        "header_h": header_h,
        "stack_h": stack_h,
        "panel_w": panel_w,
        "panel_h": header_h + stack_h + 10.0,
    }


def _compile_neurips_circuit_svg(
    validated: dict[str, Any],
    *,
    theme: str = "neurips_minimal",
    style_dna: Any = None,
    mode: str = "paper",
    font_pt: float = 8.0,
) -> tuple[str, dict[str, Any]]:
    """Compile a 1-or-2-panel coordinate-free NeurIPS/ICLR minimalist tensor-geometry SVG."""
    roles = _calibrate_neurips_roles(style_dna)
    panels = list(validated.get("panels") or [])
    body_pt = max(8.0, float(font_pt))
    sub_pt = max(7.8, round(body_pt - 0.3, 2))
    tag_pt = max(11.0, round(body_pt + 3.0, 2))
    hdr_pt = max(9.0, round(body_pt + 1.0, 2))
    title_pt = max(10.5, round(body_pt + 2.5, 2))

    measured = [_measure_neurips_panel(p, body_pt, sub_pt) for p in panels]
    outer_pad_x = 20.0
    outer_pad_y = 16.0
    panel_gap = 26.0
    title = validated["title"]
    subtitle = validated["subtitle"]
    title_band_h = (22.0 if title else 0.0) + (15.0 if (mode == "ppt" and subtitle) else 0.0)

    common_h = max((m["panel_h"] for m in measured), default=220.0)
    w_pt = 2.0 * outer_pad_x + sum(m["panel_w"] for m in measured) + panel_gap * max(0, len(measured) - 1)
    h_pt = 2.0 * outer_pad_y + title_band_h + common_h

    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_pt:.2f}pt" height="{h_pt:.2f}pt" viewBox="0 0 {w_pt:.2f} {h_pt:.2f}">',
        '<defs>'
        '<marker id="nc-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.0" markerHeight="5.0" orient="auto">'
        '<path d="M 0 1.6 L 9 5 L 0 8.4 z" fill="#1F2937"/>'
        '</marker>'
        '</defs>',
        f'<rect x="0" y="0" width="{w_pt:.2f}" height="{h_pt:.2f}" fill="#FFFFFF"/>',
    ]

    if title:
        svg_parts.append(
            f'<text x="{0.5 * w_pt:.2f}" y="{outer_pad_y + 12.0:.2f}" font-family="{_FONT_STACK}" '
            f'font-size="{title_pt:.2f}pt" font-weight="bold" fill="#000000" text-anchor="middle">{html.escape(title)}</text>'
        )
    if mode == "ppt" and subtitle:
        svg_parts.append(
            f'<text x="{0.5 * w_pt:.2f}" y="{outer_pad_y + (27.0 if title else 12.0):.2f}" font-family="{_FONT_STACK}" '
            f'font-size="{body_pt:.2f}pt" font-weight="normal" fill="#475569" text-anchor="middle">{html.escape(subtitle)}</text>'
        )

    cur_px = outer_pad_x
    py0 = outer_pad_y + title_band_h
    for p_idx, m in enumerate(measured):
        p = m["panel"]
        pw = m["panel_w"]
        claim_attr = f' data-claim-id="{html.escape(p["claim_id"])}"' if p["claim_id"] else ""
        p_elems: list[str] = [f'<g class="nc-panel" data-panel-id="{html.escape(p["id"])}"{claim_attr}>']

        # Bold lowercase Nature/NeurIPS panel tag + title
        if p["tag"]:
            p_elems.append(
                f'<text x="{cur_px + 2.0:.2f}" y="{py0 + 13.5:.2f}" font-family="{_FONT_STACK}" '
                f'font-size="{tag_pt:.2f}pt" font-weight="bold" fill="#000000" text-anchor="start">{html.escape(p["tag"])}</text>'
            )
        if p["title"]:
            tx = cur_px + (18.0 if p["tag"] else 4.0)
            p_elems.append(
                f'<text x="{tx:.2f}" y="{py0 + 13.0:.2f}" font-family="{_FONT_STACK}" '
                f'font-size="{hdr_pt:.2f}pt" font-weight="bold" fill="#000000" text-anchor="start">{html.escape(p["title"])}</text>'
            )

        # Center trunk stack vertically inside common_h
        main_x0 = cur_px + m["left_zone_w"]
        main_w = m["main_w"]
        main_x1 = main_x0 + main_w
        trunk_cx = main_x0 + 0.5 * main_w
        extra_v = max(0.0, (common_h - m["header_h"] - 10.0) - m["stack_h"])
        cur_y = py0 + m["header_h"] + 8.0 + 0.5 * extra_v

        vis_blocks = m["visual_blocks"]
        gap_y = m["gap_y"]
        bbox_by_id: dict[str, dict[str, Any]] = {}
        for blk in vis_blocks:
            bh = m["heights"][blk["id"]]
            bx0, bx1 = main_x0, main_x1
            if blk["kind"] in ("op_plus", "op_mul"):
                bx0, bx1 = trunk_cx - 8.0, trunk_cx + 8.0
            bbox_by_id[blk["id"]] = {
                "x0": bx0,
                "y0": cur_y,
                "x1": bx1,
                "y1": cur_y + bh,
                "cx": trunk_cx,
                "cy": cur_y + 0.5 * bh,
                "w": bx1 - bx0,
                "h": bh,
                "blk": blk,
            }
            cur_y += bh + gap_y

        # Draw main trunk sequential connectors (in flow direction)
        flow_blocks = p["blocks"]
        direction = p["direction"]
        flow_wire_mid_y: dict[str, float] = {}
        for idx_f in range(len(flow_blocks) - 1):
            b_src = flow_blocks[idx_f]
            b_dst = flow_blocks[idx_f + 1]
            sb = bbox_by_id[b_src["id"]]
            db = bbox_by_id[b_dst["id"]]
            if direction == "BT":
                y_start = sb["y0"] - (6.0 if b_src["kind"] == "tensor_3d" else 0.0)
                y_end = db["y1"] + 1.5
            else:
                y_start = sb["y1"]
                y_end = db["y0"] - (7.5 if b_dst["kind"] == "tensor_3d" else 1.5)
            flow_wire_mid_y[b_src["id"]] = 0.5 * (y_start + y_end)

            if b_src["kind"] == "multi_input":
                n_it = len(b_src["items"])
                igap = 8.0
                iw = (main_w - igap * max(0, n_it - 1)) / max(1, n_it)
                for ii in range(n_it):
                    ix = main_x0 + ii * (iw + igap) + 0.5 * iw
                    if b_dst["kind"] in ("op_plus", "op_mul"):
                        bus_y = 0.5 * (y_start + y_end)
                        segs, _ = _emit_orthogonal_segmented_route(
                            [(ix, y_start), (ix, bus_y), (trunk_cx, bus_y), (trunk_cx, y_end)],
                            stroke="#1F2937",
                            stroke_width=0.80,
                            dash="",
                            marker_end="url(#nc-arr)",
                        )
                    else:
                        segs, _ = _emit_orthogonal_segmented_route(
                            [(ix, y_start), (ix, y_end)],
                            stroke="#1F2937",
                            stroke_width=0.80,
                            dash="",
                            marker_end="url(#nc-arr)",
                        )
                    p_elems.extend(segs)
            elif b_dst["kind"] == "multi_input":
                n_it = len(b_dst["items"])
                igap = 8.0
                iw = (main_w - igap * max(0, n_it - 1)) / max(1, n_it)
                bus_y = 0.5 * (y_start + y_end)
                p_elems.append(f'<line x1="{trunk_cx:.2f}" y1="{y_start:.2f}" x2="{trunk_cx:.2f}" y2="{bus_y:.2f}" stroke="#1F2937" stroke-width="0.80"/>')
                for ii in range(n_it):
                    ix = main_x0 + ii * (iw + igap) + 0.5 * iw
                    segs, _ = _emit_orthogonal_segmented_route(
                        [(trunk_cx, bus_y), (ix, bus_y), (ix, y_end)],
                        stroke="#1F2937",
                        stroke_width=0.80,
                        dash="",
                        marker_end="url(#nc-arr)",
                    )
                    p_elems.extend(segs)
            else:
                segs, _ = _emit_orthogonal_segmented_route(
                    [(trunk_cx, y_start), (trunk_cx, y_end)],
                    stroke="#1F2937",
                    stroke_width=0.80,
                    dash="",
                    marker_end="url(#nc-arr)",
                )
                p_elems.extend(segs)

        # Draw residual bypass arcs in Lane 1 (staggered per side)
        side_res_idx = {"left": 0, "right": 0}
        for res in p["residuals"]:
            sd = res["side"]
            rk = side_res_idx[sd]
            side_res_idx[sd] += 1
            sb = bbox_by_id[res["from"]]
            db = bbox_by_id[res["to"]]
            track_x = (main_x0 - 16.0 - rk * 14.0) if sd == "left" else (main_x1 + 16.0 + rk * 14.0)

            if sb["blk"]["kind"] == "multi_input":
                sx = main_x0 if sd == "left" else main_x1
                sy = sb["cy"]
            elif res["from"] in flow_wire_mid_y:
                sx = trunk_cx
                sy = flow_wire_mid_y[res["from"]]
                p_elems.append(f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="1.9" fill="#1F2937"/>')
            else:
                sx = sb["x0"] if sd == "left" else sb["x1"]
                sy = sb["cy"]

            dx = (db["x0"] - 1.8) if sd == "left" else (db["x1"] + 1.8)
            dy = db["cy"]
            segs, _ = _emit_orthogonal_segmented_route(
                [(sx, sy), (track_x, sy), (track_x, dy), (dx, dy)],
                stroke="#1F2937",
                stroke_width=0.80,
                dash="",
                marker_end="url(#nc-arr)",
                corner_r=4.5,
            )
            p_elems.extend(segs)
            if res["label"]:
                ly = 0.5 * (sy + dy) + 3.0
                lx = (track_x - 5.0) if sd == "left" else (track_x + 5.0)
                anc = "end" if sd == "left" else "start"
                p_elems.append(
                    f'<text x="{lx:.2f}" y="{ly:.2f}" font-family="{_FONT_STACK}" '
                    f'font-size="{sub_pt:.2f}pt" font-weight="normal" fill="#475569" text-anchor="{anc}">'
                    f'{html.escape(res["label"])}</text>'
                )

        # Draw side branches in Lane 2 (strictly outside residual tracks)
        for sb_cfg in p["side_branches"]:
            sd = sb_cfg["side"]
            tb = bbox_by_id[sb_cfg["target"]]
            br_w = max(56.0, max(_est_text_w(sb_cfg["label"], sub_pt), _est_text_w(sb_cfg["sublabel"], sub_pt)) + 16.0)
            br_h = 28.0 if sb_cfg["sublabel"] else 22.0
            if sd == "left":
                br_x1 = main_x0 - m["l_res_tracks_w"] - 18.0
                br_x0 = br_x1 - br_w
                wire_in_x, wire_out_x = br_x1, tb["x0"] - 1.8
            else:
                br_x0 = main_x1 + 9.0 + m["r_res_tracks_w"] + 18.0
                br_x1 = br_x0 + br_w
                wire_in_x, wire_out_x = br_x0, tb["x1"] + 1.8
            br_cy = tb["cy"]
            br_y0 = br_cy - 0.5 * br_h
            bfill, bstroke, _, _ = roles[sb_cfg["fill_role"]]
            p_elems.append(
                f'<rect x="{br_x0:.2f}" y="{br_y0:.2f}" width="{br_w:.2f}" height="{br_h:.2f}" '
                f'rx="3.5" fill="{bfill}" stroke="{bstroke}" stroke-width="0.75"/>'
            )
            br_cx = br_x0 + 0.5 * br_w
            if sb_cfg["sublabel"]:
                p_elems.append(
                    f'<text x="{br_cx:.2f}" y="{br_cy - 1.8:.2f}" font-family="{_FONT_STACK}" '
                    f'font-size="{sub_pt:.2f}pt" font-weight="normal" fill="#000000" text-anchor="middle">{html.escape(sb_cfg["label"])}</text>'
                )
                p_elems.append(
                    f'<text x="{br_cx:.2f}" y="{br_cy + 9.0:.2f}" font-family="{_FONT_STACK}" '
                    f'font-size="{sub_pt:.2f}pt" font-weight="normal" fill="#475569" text-anchor="middle">{html.escape(sb_cfg["sublabel"])}</text>'
                )
            else:
                p_elems.append(
                    f'<text x="{br_cx:.2f}" y="{br_cy + 2.8:.2f}" font-family="{_FONT_STACK}" '
                    f'font-size="{sub_pt:.2f}pt" font-weight="normal" fill="#000000" text-anchor="middle">{html.escape(sb_cfg["label"])}</text>'
                )
            segs_out, _ = _emit_orthogonal_segmented_route(
                [(wire_in_x, br_cy), (wire_out_x, br_cy)],
                stroke="#1F2937",
                stroke_width=0.80,
                dash="",
                marker_end="url(#nc-arr)",
            )
            p_elems.extend(segs_out)
            if sb_cfg["source"] and sb_cfg["source"] in flow_wire_mid_y:
                src_y = flow_wire_mid_y[sb_cfg["source"]]
                p_elems.append(f'<circle cx="{trunk_cx:.2f}" cy="{src_y:.2f}" r="1.9" fill="#1F2937"/>')
                enter_y = (br_y0 + br_h + 1.5) if src_y > br_cy else (br_y0 - 1.5)
                segs_in, _ = _emit_orthogonal_segmented_route(
                    [(trunk_cx, src_y), (br_cx, src_y), (br_cx, enter_y)],
                    stroke="#1F2937",
                    stroke_width=0.80,
                    dash="",
                    marker_end="url(#nc-arr)",
                    corner_r=4.0,
                )
                p_elems.extend(segs_in)

        # Draw blocks (tensor_3d, layer, op_plus/op_mul, multi_input + optional inline_grid)
        for blk in vis_blocks:
            bb = bbox_by_id[blk["id"]]
            b_claim = f' data-claim-id="{html.escape(blk["claim_id"])}"' if blk["claim_id"] else ""
            p_elems.append(f'<g class="nc-block" data-block-id="{html.escape(blk["id"])}"{b_claim}>')
            k = blk["kind"]
            role = roles[blk["fill_role"]]
            if k == "tensor_3d":
                p_elems.append(
                    _svg_neurips_tensor_3d(bb["x0"], bb["y0"], bb["w"], bb["h"], role, blk["label"], blk["sublabel"], body_pt, sub_pt)
                )
            elif k in ("op_plus", "op_mul"):
                p_elems.append(_svg_neurips_op_circle(bb["cx"], bb["cy"], kind=k, r=8.0))
            elif k == "multi_input":
                n_it = len(blk["items"])
                igap = 8.0
                iw = (main_w - igap * max(0, n_it - 1)) / max(1, n_it)
                for ii, it in enumerate(blk["items"]):
                    ix0 = main_x0 + ii * (iw + igap)
                    ifill, istroke, _, _ = roles[it["fill_role"]]
                    p_elems.append(
                        f'<rect x="{ix0:.2f}" y="{bb["y0"]:.2f}" width="{iw:.2f}" height="{bb["h"]:.2f}" '
                        f'rx="3.5" fill="{ifill}" stroke="{istroke}" stroke-width="0.75"/>'
                    )
                    icx = ix0 + 0.5 * iw
                    if it["sublabel"]:
                        p_elems.append(
                            f'<text x="{icx:.2f}" y="{bb["cy"] - 1.5:.2f}" font-family="{_FONT_STACK}" '
                            f'font-size="{body_pt:.2f}pt" font-weight="normal" fill="#000000" text-anchor="middle">{html.escape(it["label"])}</text>'
                        )
                        p_elems.append(
                            f'<text x="{icx:.2f}" y="{bb["cy"] + 9.0:.2f}" font-family="{_FONT_STACK}" '
                            f'font-size="{sub_pt:.2f}pt" font-weight="normal" fill="#475569" text-anchor="middle">{html.escape(it["sublabel"])}</text>'
                        )
                    else:
                        p_elems.append(
                            f'<text x="{icx:.2f}" y="{bb["cy"] + 2.8:.2f}" font-family="{_FONT_STACK}" '
                            f'font-size="{body_pt:.2f}pt" font-weight="normal" fill="#000000" text-anchor="middle">{html.escape(it["label"])}</text>'
                        )
            else:
                bfill, bstroke, _, _ = role
                p_elems.append(
                    f'<rect x="{bb["x0"]:.2f}" y="{bb["y0"]:.2f}" width="{bb["w"]:.2f}" height="{bb["h"]:.2f}" '
                    f'rx="4.0" fill="{bfill}" stroke="{bstroke}" stroke-width="0.75"/>'
                )
                if blk["sublabel"]:
                    p_elems.append(
                        f'<text x="{bb["cx"]:.2f}" y="{bb["cy"] - 1.8:.2f}" font-family="{_FONT_STACK}" '
                        f'font-size="{body_pt:.2f}pt" font-weight="normal" fill="#000000" text-anchor="middle">{html.escape(blk["label"])}</text>'
                    )
                    p_elems.append(
                        f'<text x="{bb["cx"]:.2f}" y="{bb["cy"] + 9.5:.2f}" font-family="{_FONT_STACK}" '
                        f'font-size="{sub_pt:.2f}pt" font-weight="normal" fill="#475569" text-anchor="middle">{html.escape(blk["sublabel"])}</text>'
                    )
                else:
                    p_elems.append(
                        f'<text x="{bb["cx"]:.2f}" y="{bb["cy"] + 2.8:.2f}" font-family="{_FONT_STACK}" '
                        f'font-size="{body_pt:.2f}pt" font-weight="normal" fill="#000000" text-anchor="middle">{html.escape(blk["label"])}</text>'
                    )
                if blk["inline_grid"]:
                    gx0 = main_x1 + 9.0 + m["r_res_tracks_w"] + 16.0
                    gy0 = bb["cy"] - 14.0
                    p_elems.append(
                        f'<line x1="{bb["x1"]:.2f}" y1="{bb["cy"]:.2f}" x2="{gx0 - 1.0:.2f}" y2="{bb["cy"]:.2f}" '
                        f'stroke="#94A3B8" stroke-width="0.70" stroke-dasharray="2.5,2"/>'
                    )
                    p_elems.append(_svg_neurips_inline_grid(gx0, gy0, size=28.0))
            p_elems.append("</g>")

        # Draw brackets in Lane 3 (outermost, crisp architectural square bracket [ / ] + ×L label)
        for br in p["brackets"]:
            b1 = bbox_by_id[br["start"]]
            b2 = bbox_by_id[br["end"]]
            by_top = min(b1["y0"], b2["y0"]) - 5.0
            by_bot = max(b1["y1"], b2["y1"]) + 5.0
            sd = br["side"]
            if sd == "left":
                bx_sp = main_x0 - m["l_res_tracks_w"] - max(m["l_lane2_w"], 0.0) - 10.0
                tick_x = bx_sp + 5.0
                lbl_x, anc = bx_sp - 5.0, "end"
            else:
                bx_sp = main_x1 + 9.0 + m["r_res_tracks_w"] + max(m["r_lane2_w"], 0.0) + 10.0
                tick_x = bx_sp - 5.0
                lbl_x, anc = bx_sp + 5.0, "start"
            p_elems.append(
                f'<g class="nc-bracket">'
                f'<line x1="{tick_x:.2f}" y1="{by_top:.2f}" x2="{bx_sp:.2f}" y2="{by_top:.2f}" stroke="#64748B" stroke-width="0.85"/>'
                f'<line x1="{bx_sp:.2f}" y1="{by_top:.2f}" x2="{bx_sp:.2f}" y2="{by_bot:.2f}" stroke="#64748B" stroke-width="0.85"/>'
                f'<line x1="{tick_x:.2f}" y1="{by_bot:.2f}" x2="{bx_sp:.2f}" y2="{by_bot:.2f}" stroke="#64748B" stroke-width="0.85"/>'
            )
            if br["label"]:
                p_elems.append(
                    f'<text x="{lbl_x:.2f}" y="{0.5 * (by_top + by_bot) + 3.0:.2f}" font-family="{_FONT_STACK}" '
                    f'font-size="{body_pt:.2f}pt" font-weight="bold" fill="#334155" text-anchor="{anc}">{html.escape(br["label"])}</text>'
                )
            p_elems.append("</g>")

        p_elems.append("</g>")
        svg_parts.append("".join(p_elems))

        # Subtle vertical divider line between side-by-side panels
        if p_idx + 1 < len(measured):
            div_x = cur_px + pw + 0.5 * panel_gap
            svg_parts.append(
                f'<line x1="{div_x:.2f}" y1="{py0 + 4.0:.2f}" x2="{div_x:.2f}" y2="{py0 + common_h - 4.0:.2f}" '
                f'stroke="#E2E8F0" stroke-width="0.65"/>'
            )
        cur_px += pw + panel_gap

    svg_parts.append("</svg>")
    svg_text = "\n".join(svg_parts) + "\n"
    layout_summary = {
        "width_pt": round(w_pt, 2),
        "height_pt": round(h_pt, 2),
        "width_in": round(w_pt / 72.0, 3),
        "height_in": round(h_pt / 72.0, 3),
        "aspect_ratio": round(w_pt / max(1.0, h_pt), 3),
        "theme": str(theme),
        "mode": str(mode),
        "n_panels": len(panels),
        "panel_kinds": [p["panel_kind"] for p in panels],
        "style_dna_applied": style_dna is not None,
    }
    return svg_text, layout_summary


def compile_figure_spec(
    spec: dict[str, Any],
    output_svg_path: str | Path,
    *,
    output_png_path: str | Path | None = None,
    png_dpi: int = 300,
    theme: str = "nature_ml",
    style_dna: Any = None,
    mode: str = "paper",
    font_pt: float = 8.0,
    nomenclature_profile: str = "P3_JOURNAL_PRINT_FIG",
) -> dict[str, Any]:
    """Compile a coordinate-free FigureSpec into a publication-grade SVG (+ optional PNG) and audit via `inspect_svg_canvas()`."""
    validated = validate_figure_spec(spec, mode=mode, nomenclature_profile=nomenclature_profile)
    if not validated["passed"]:
        return {
            "schema_version": FIGURE_SPEC_COMPILE_SCHEMA,
            "strict_passed": False,
            "svg_path": None,
            "png_path": None,
            "svg_manifest": None,
            "validation": validated,
            "layout_summary": None,
        }

    if validated.get("panels"):
        svg_text, layout_summary = _compile_neurips_circuit_svg(
            validated,
            theme=theme,
            style_dna=style_dna,
            mode=mode,
            font_pt=font_pt,
        )
        out_svg = Path(output_svg_path).expanduser().resolve()
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        out_svg.write_text(svg_text, encoding="utf-8")

        out_png: Path | None = None
        if output_png_path is not None:
            import resvg_py

            out_png = Path(output_png_path).expanduser().resolve()
            out_png.parent.mkdir(parents=True, exist_ok=True)
            png_bytes = resvg_py.svg_to_bytes(svg_text, dpi=72.0, zoom=float(png_dpi) / 72.0)
            out_png.write_bytes(png_bytes)

        manifest = inspect_svg_canvas(
            out_svg,
            target_width_in=float(layout_summary["width_in"]),
            min_eff_pt=min(7.0, float(font_pt)),
            nomenclature_profile=nomenclature_profile,
        )
        return {
            "schema_version": FIGURE_SPEC_COMPILE_SCHEMA,
            "strict_passed": bool(manifest.get("strict_passed", False)),
            "svg_path": str(out_svg),
            "png_path": str(out_png) if out_png is not None else None,
            "svg_manifest": manifest,
            "validation": validated,
            "layout_summary": layout_summary,
        }

    palette = _resolve_theme_palette(theme, style_dna)
    accents: list[str] = palette["accents"]

    stages = validated["stages"]
    groups = validated["groups"]
    nodes = validated["nodes"]
    edges = validated["edges"]
    title = validated["title"]
    subtitle = validated["subtitle"]

    body_pt = max(7.5, float(font_pt))
    sub_pt = max(7.4, round(body_pt - 0.4, 2))
    badge_pt = max(7.4, round(body_pt - 0.5, 2))
    edge_pt = max(7.4, round(body_pt - 0.5, 2))
    stage_pt = max(8.5, round(body_pt + 0.6, 2))
    title_pt = max(10.5, round(body_pt + 2.5, 2))
    legend_pt = max(7.4, round(body_pt - 0.5, 2))

    # Stage index lookup and accent assignment
    stage_idx_by_id: dict[str, int] = {st["id"]: i for i, st in enumerate(stages)}
    stage_accent: dict[str, str] = {}
    for i, st in enumerate(stages):
        stage_accent[st["id"]] = st["accent"] or accents[i % len(accents)]

    group_by_id: dict[str, dict[str, Any]] = {g["id"]: g for g in groups}
    node_by_id: dict[str, dict[str, Any]] = {n["id"]: n for n in nodes}

    # Build ordered items per stage (preserving first-appearance order of groups and standalone nodes)
    stage_items: dict[str, list[dict[str, Any]]] = {st["id"]: [] for st in stages}
    stage_node_order: dict[str, list[str]] = {st["id"]: [] for st in stages}
    seen_groups_in_stage: dict[str, dict[str, dict[str, Any]]] = {st["id"]: {} for st in stages}
    for nd in nodes:
        sid = nd["stage"]
        stage_node_order[sid].append(nd["id"])
        gid = nd["group"]
        if gid:
            if gid not in seen_groups_in_stage[sid]:
                g_entry = {"kind": "group", "group": group_by_id[gid], "nodes": []}
                seen_groups_in_stage[sid][gid] = g_entry
                stage_items[sid].append(g_entry)
            seen_groups_in_stage[sid][gid]["nodes"].append(nd)
        else:
            stage_items[sid].append({"kind": "node", "node": nd})

    # Pre-classify edges so layout reserves exact space for labels, gutters, overhead & bottom tracks
    edge_records: list[dict[str, Any]] = []
    same_stage_jump_stages: set[str] = set()
    same_stage_adj_labeled_pairs: set[tuple[str, str]] = set()
    gutter_adj_edges: dict[int, list[int]] = {i: [] for i in range(max(0, len(stages) - 1))}
    gutter_left_risers: dict[int, list[int]] = {i: [] for i in range(max(0, len(stages) - 1))}
    gutter_right_droppers: dict[int, list[int]] = {i: [] for i in range(max(0, len(stages) - 1))}
    skip_top_edges: list[int] = []
    feedback_bot_edges: list[int] = []

    for e_idx, ed in enumerate(edges):
        src_nd = node_by_id[ed["source"]]
        dst_nd = node_by_id[ed["target"]]
        s_sid = src_nd["stage"]
        d_sid = dst_nd["stage"]
        s_idx = stage_idx_by_id[s_sid]
        d_idx = stage_idx_by_id[d_sid]
        rel = ed["relation"]

        if s_idx == d_idx:
            ord_list = stage_node_order[s_sid]
            s_pos = ord_list.index(ed["source"])
            d_pos = ord_list.index(ed["target"])
            if d_pos == s_pos + 1 and rel != "feedback":
                route_kind = "same_stage_adj"
                if ed["label"]:
                    same_stage_adj_labeled_pairs.add((ed["source"], ed["target"]))
            else:
                route_kind = "same_stage_jump"
                same_stage_jump_stages.add(s_sid)
        elif d_idx == s_idx + 1 and rel != "feedback":
            route_kind = "adj_forward"
            gutter_adj_edges[s_idx].append(e_idx)
        elif d_idx > s_idx + 1 and rel != "feedback":
            route_kind = "skip_top"
            skip_top_edges.append(e_idx)
            gutter_left_risers[s_idx].append(e_idx)
            gutter_right_droppers[d_idx - 1].append(e_idx)
        else:
            route_kind = "feedback_bot"
            feedback_bot_edges.append(e_idx)
            if d_idx < s_idx:
                gutter_right_droppers[s_idx - 1].append(e_idx)
                gutter_left_risers[d_idx].append(e_idx)
            else:
                # Forward feedback edge (d_idx > s_idx)
                gutter_left_risers[s_idx].append(e_idx)
                gutter_right_droppers[d_idx - 1].append(e_idx)

        edge_records.append({
            **ed,
            "index": e_idx,
            "s_idx": s_idx,
            "d_idx": d_idx,
            "route_kind": route_kind,
        })

    # Compute wrapped text & natural dimensions for each node card
    node_metrics: dict[str, dict[str, Any]] = {}
    line_h_body = body_pt * 1.45 + 2.2
    line_h_sub = sub_pt * 1.45 + 2.0
    for nd in nodes:
        lbl_lines = _wrap_lines(nd["label"], max_chars=24, max_lines=3)
        sub_lines = _wrap_lines(nd["sublabel"], max_chars=28, max_lines=2) if nd["sublabel"] else []
        max_lbl_w = max((_est_text_w(ln, body_pt) for ln in lbl_lines), default=40.0)
        max_sub_w = max((_est_text_w(ln, sub_pt) for ln in sub_lines), default=0.0)
        text_block_w = max(max_lbl_w, max_sub_w)

        badge = nd["badge"]
        badge_w = (_est_text_w(badge, badge_pt) + 14.0) if badge else 0.0
        card_w = max(142.0, 38.0 + text_block_w + (badge_w + 12.0 if badge else 0.0) + 12.0)

        text_h = len(lbl_lines) * line_h_body + (4.0 + len(sub_lines) * line_h_sub if sub_lines else 0.0)
        card_h = max(46.0, text_h + 18.0)
        node_metrics[nd["id"]] = {
            "lbl_lines": lbl_lines,
            "sub_lines": sub_lines,
            "badge_w": badge_w,
            "w": card_w,
            "h": card_h,
        }

    # Compute per-stage widths & heights
    stage_pad_x = 12.0
    stage_header_h = 30.0
    stage_bot_pad = 14.0
    group_header_h = 22.0
    group_pad_x = 10.0
    group_pad_bot = 10.0
    base_node_gap_y = 14.0
    item_gap_y = 14.0

    stage_col_w: dict[str, float] = {}
    stage_content_h: dict[str, float] = {}
    stage_side_lane_w: dict[str, float] = {}

    for st in stages:
        sid = st["id"]
        jump_lbl_w = max(
            (_est_text_w(er["label"], edge_pt) + 16.0 for er in edge_records if er["route_kind"] == "same_stage_jump" and node_by_id[er["source"]]["stage"] == sid and er["label"]),
            default=0.0,
        )
        side_lane = (22.0 + jump_lbl_w) if sid in same_stage_jump_stages else 0.0
        # Also allow space if a same_stage_adj edge inside this stage carries a label
        adj_lbl_extra = max(
            (_est_text_w(er["label"], edge_pt) + 18.0 for er in edge_records if er["route_kind"] == "same_stage_adj" and node_by_id[er["source"]]["stage"] == sid and er["label"]),
            default=0.0,
        )
        stage_side_lane_w[sid] = side_lane

        max_item_w = 142.0
        total_h = 0.0
        items = stage_items[sid]
        for idx_it, it in enumerate(items):
            if it["kind"] == "group":
                g_nodes = it["nodes"]
                g_lbl_w = _est_text_w(it["group"]["title"], body_pt) + 24.0
                g_w = max(g_lbl_w, max((node_metrics[n["id"]]["w"] for n in g_nodes), default=142.0) + 2.0 * group_pad_x)
                g_h = group_header_h + group_pad_bot
                for j, n in enumerate(g_nodes):
                    g_h += node_metrics[n["id"]]["h"]
                    if j + 1 < len(g_nodes):
                        pair = (n["id"], g_nodes[j + 1]["id"])
                        g_h += 28.0 if pair in same_stage_adj_labeled_pairs else base_node_gap_y
                it["w"] = g_w
                it["h"] = g_h
                max_item_w = max(max_item_w, g_w)
                total_h += g_h
            else:
                n = it["node"]
                nw = node_metrics[n["id"]]["w"]
                nh = node_metrics[n["id"]]["h"]
                it["w"] = nw
                it["h"] = nh
                max_item_w = max(max_item_w, nw)
                total_h += nh
            if idx_it + 1 < len(items):
                # Check if adjacent nodes across items have a labeled same-stage edge
                prev_last_id = items[idx_it]["nodes"][-1]["id"] if items[idx_it]["kind"] == "group" else items[idx_it]["node"]["id"]
                next_first_id = items[idx_it + 1]["nodes"][0]["id"] if items[idx_it + 1]["kind"] == "group" else items[idx_it + 1]["node"]["id"]
                total_h += 28.0 if (prev_last_id, next_first_id) in same_stage_adj_labeled_pairs else item_gap_y

        # Stage header width requirement: left pad 10 + pill 24 + gap 8 + title + right pad 12
        header_min_w = 10.0 + 24.0 + 8.0 + _est_text_w(st["title"], stage_pt) + 14.0
        col_w = max(header_min_w, max_item_w + 2.0 * stage_pad_x + side_lane, max_item_w * 0.5 + adj_lbl_extra + 2.0 * stage_pad_x)
        stage_col_w[sid] = col_w
        stage_content_h[sid] = max(56.0, total_h)

    # Dynamic inter-stage gutter widths
    gutter_widths: list[float] = []
    for g_idx in range(max(0, len(stages) - 1)):
        n_left = len(gutter_left_risers[g_idx])
        n_right = len(gutter_right_droppers[g_idx])
        n_adj = len(gutter_adj_edges[g_idx])
        max_adj_lbl = max(
            (_est_text_w(edge_records[ei]["label"], edge_pt) for ei in gutter_adj_edges[g_idx] if edge_records[ei]["label"]),
            default=0.0,
        )
        left_zone = 12.0 + n_left * 9.0
        right_zone = 12.0 + n_right * 9.0
        mid_zone = max(24.0, n_adj * 9.0 + (max_adj_lbl + 18.0 if max_adj_lbl > 0 else 10.0))
        gutter_widths.append(max(44.0, left_zone + mid_zone + right_zone))

    # Vertical bands: title -> top overhead skip tracks -> stage containers -> bottom feedback tracks -> legend
    outer_pad_x = 20.0
    outer_pad_y = 14.0
    title_band_h = (24.0 if title else 4.0) + (16.0 if (mode == "ppt" and subtitle) else 0.0)
    top_track_step = 26.0
    top_tracks_band_h = (len(skip_top_edges) * top_track_step + 14.0) if skip_top_edges else 8.0
    stage_box_h = stage_header_h + max(stage_content_h.values(), default=60.0) + stage_bot_pad
    bot_track_step = 26.0
    bot_tracks_band_h = (len(feedback_bot_edges) * bot_track_step + 14.0) if feedback_bot_edges else 8.0

    used_relations = list(dict.fromkeys(er["relation"] for er in edge_records))
    show_legend = len(used_relations) >= 1
    legend_band_h = 28.0 if show_legend else 4.0

    w_pt = 2.0 * outer_pad_x + sum(stage_col_w.values()) + sum(gutter_widths)
    # Ensure canvas is wide enough for title and legend strip
    if title:
        w_pt = max(w_pt, _est_text_w(title, title_pt) + 48.0)
    if show_legend:
        leg_total_w = sum(26.0 + _est_text_w(_RELATION_DISPLAY[r]["label"], legend_pt) + 22.0 for r in used_relations) + 40.0
        if leg_total_w > w_pt:
            legend_band_h = 46.0  # wrap legend into 2 clean rows

    stage_y0 = outer_pad_y + title_band_h + top_tracks_band_h
    stage_y1 = stage_y0 + stage_box_h
    h_pt = stage_y1 + bot_tracks_band_h + legend_band_h + outer_pad_y
    width_in = w_pt / 72.0
    height_in = h_pt / 72.0

    # Place stages, groups, and nodes
    stage_boxes: dict[str, dict[str, float]] = {}
    group_boxes: dict[str, dict[str, float]] = {}
    node_boxes: dict[str, dict[str, float]] = {}
    gutter_ranges: list[tuple[float, float]] = []

    cursor_x = outer_pad_x
    for i, st in enumerate(stages):
        sid = st["id"]
        cw = stage_col_w[sid]
        sx0, sx1 = cursor_x, cursor_x + cw
        stage_boxes[sid] = {"x0": sx0, "y0": stage_y0, "x1": sx1, "y1": stage_y1, "w": cw, "h": stage_box_h}
        usable_inner_w = cw - 2.0 * stage_pad_x - stage_side_lane_w[sid]
        inner_x0 = sx0 + stage_pad_x
        cur_y = stage_y0 + stage_header_h + 6.0

        items = stage_items[sid]
        for idx_it, it in enumerate(items):
            if it["kind"] == "group":
                gid = it["group"]["id"]
                gw = min(usable_inner_w, max(it["w"], usable_inner_w))
                gx0 = inner_x0
                gy0 = cur_y
                gh = it["h"]
                group_boxes[gid] = {"x0": gx0, "y0": gy0, "x1": gx0 + gw, "y1": gy0 + gh, "w": gw, "h": gh}
                ny = gy0 + group_header_h
                g_nodes = it["nodes"]
                for j, nd in enumerate(g_nodes):
                    nm = node_metrics[nd["id"]]
                    nw = gw - 2.0 * group_pad_x
                    nx0 = gx0 + group_pad_x
                    nh = nm["h"]
                    node_boxes[nd["id"]] = {
                        "x0": nx0,
                        "y0": ny,
                        "x1": nx0 + nw,
                        "y1": ny + nh,
                        "cx": nx0 + 0.5 * nw,
                        "cy": ny + 0.5 * nh,
                        "w": nw,
                        "h": nh,
                    }
                    ny += nh
                    if j + 1 < len(g_nodes):
                        pair = (nd["id"], g_nodes[j + 1]["id"])
                        ny += 28.0 if pair in same_stage_adj_labeled_pairs else base_node_gap_y
                cur_y += gh
            else:
                nd = it["node"]
                nm = node_metrics[nd["id"]]
                nw = usable_inner_w
                nx0 = inner_x0
                nh = nm["h"]
                node_boxes[nd["id"]] = {
                    "x0": nx0,
                    "y0": cur_y,
                    "x1": nx0 + nw,
                    "y1": cur_y + nh,
                    "cx": nx0 + 0.5 * nw,
                    "cy": cur_y + 0.5 * nh,
                    "w": nw,
                    "h": nh,
                }
                cur_y += nh

            if idx_it + 1 < len(items):
                prev_last_id = items[idx_it]["nodes"][-1]["id"] if items[idx_it]["kind"] == "group" else items[idx_it]["node"]["id"]
                next_first_id = items[idx_it + 1]["nodes"][0]["id"] if items[idx_it + 1]["kind"] == "group" else items[idx_it + 1]["node"]["id"]
                cur_y += 28.0 if (prev_last_id, next_first_id) in same_stage_adj_labeled_pairs else item_gap_y

        cursor_x += cw
        if i < len(stages) - 1:
            gx0_gut = cursor_x
            gx1_gut = cursor_x + gutter_widths[i]
            gutter_ranges.append((gx0_gut, gx1_gut))
            cursor_x = gx1_gut

    # Allocate distributed ports on node faces
    port_buckets: dict[tuple[str, str], list[tuple[float, int]]] = {}
    for er in edge_records:
        ei = er["index"]
        src_b = node_boxes[er["source"]]
        dst_b = node_boxes[er["target"]]
        rk = er["route_kind"]
        if rk == "same_stage_adj":
            port_buckets.setdefault((er["source"], "bottom"), []).append((dst_b["cx"], ei))
            port_buckets.setdefault((er["target"], "top"), []).append((src_b["cx"], ei))
        elif rk == "same_stage_jump":
            port_buckets.setdefault((er["source"], "right"), []).append((dst_b["cy"], ei))
            port_buckets.setdefault((er["target"], "right"), []).append((src_b["cy"], ei))
        elif rk in ("adj_forward", "skip_top"):
            port_buckets.setdefault((er["source"], "right"), []).append((dst_b["cy"], ei))
            port_buckets.setdefault((er["target"], "left"), []).append((src_b["cy"], ei))
        elif rk == "feedback_bot":
            if er["d_idx"] < er["s_idx"]:
                port_buckets.setdefault((er["source"], "left"), []).append((dst_b["cy"], ei))
                port_buckets.setdefault((er["target"], "right"), []).append((src_b["cy"], ei))
            else:
                port_buckets.setdefault((er["source"], "right"), []).append((dst_b["cy"], ei))
                port_buckets.setdefault((er["target"], "left"), []).append((src_b["cy"], ei))

    port_coords: dict[tuple[str, str, int], tuple[float, float]] = {}
    for (nid, face), entries in port_buckets.items():
        entries.sort(key=lambda t: (t[0], t[1]))
        nb = node_boxes[nid]
        k = len(entries)
        for rank, (_, ei) in enumerate(entries):
            frac = (rank + 1.0) / float(k + 1.0)
            if face in ("left", "right"):
                py = nb["y0"] + 10.0 + frac * max(6.0, nb["h"] - 20.0)
                px = nb["x0"] if face == "left" else nb["x1"]
            else:
                px = nb["x0"] + 18.0 + frac * max(10.0, nb["w"] - 36.0)
                py = nb["y0"] if face == "top" else nb["y1"]
            port_coords[(nid, face, ei)] = (px, py)

    # Determine bold weight for node primary labels to guarantee bold_ratio <= 0.70
    # Always bold: title (if present), stage titles. Normal: stage number pills, group headers, sublabels, badges, edge labels, legend.
    n_always_bold = (1 if title else 0) + len(stages)
    n_always_normal = (
        len(stages)  # stage number pills
        + len(groups)  # group headers
        + sum(len(node_metrics[n["id"]]["sub_lines"]) for n in nodes)
        + sum(1 for n in nodes if n["badge"])
        + sum(1 for er in edge_records if er["label"])
        + (len(used_relations) if show_legend else 0)
        + (1 if (mode == "ppt" and subtitle) else 0)
    )
    n_node_lbl_lines = sum(len(node_metrics[n["id"]]["lbl_lines"]) for n in nodes)
    total_text_spans = max(1, n_always_bold + n_always_normal + n_node_lbl_lines)
    node_label_weight = "bold" if ((n_always_bold + n_node_lbl_lines) / float(total_text_spans) <= 0.68) else "500"

    # Track all emitted text bboxes & geometry obstacles for collision-free edge label placement
    placed_text_bboxes: list[tuple[float, float, float, float]] = []
    placed_line_obstacles: list[tuple[float, float, float, float]] = []
    stage_outer_bboxes: list[tuple[float, float, float, float]] = [
        (sb["x0"], sb["y0"], sb["x1"], sb["y1"]) for sb in stage_boxes.values()
    ]

    # Build SVG <defs> markers
    defs_markers: list[str] = []
    for rel, rinfo in _RELATION_DISPLAY.items():
        col = rinfo["color"]
        if rinfo["marker"] == "tbar":
            defs_markers.append(
                f'<marker id="m-{rel}" viewBox="0 0 8 10" refX="7" refY="5" markerWidth="6" markerHeight="8" orient="auto">'
                f'<line x1="6.5" y1="1" x2="6.5" y2="9" stroke="{col}" stroke-width="2.2"/>'
                f'</marker>'
            )
        else:
            defs_markers.append(
                f'<marker id="m-{rel}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
                f'<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{col}"/>'
                f'</marker>'
            )

    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_pt:.2f}pt" height="{h_pt:.2f}pt" viewBox="0 0 {w_pt:.2f} {h_pt:.2f}">',
        f'<defs>{"".join(defs_markers)}</defs>',
        f'<rect x="0" y="0" width="{w_pt:.2f}" height="{h_pt:.2f}" fill="{palette["canvas_bg"]}"/>',
    ]

    # Canvas title (and optional ppt subtitle)
    if title:
        ty = outer_pad_y + 13.0
        svg_parts.append(
            f'<text x="{w_pt / 2.0:.2f}" y="{ty:.2f}" font-family="{_FONT_STACK}" '
            f'font-size="{title_pt:.2f}pt" font-weight="bold" fill="{palette["primary_text"]}" text-anchor="middle">'
            f'{html.escape(title)}</text>'
        )
        placed_text_bboxes.append(_text_bbox_forensic(title, w_pt / 2.0, ty, title_pt, "middle"))
    if mode == "ppt" and subtitle:
        sy_sub = outer_pad_y + (29.0 if title else 14.0)
        svg_parts.append(
            f'<text x="{w_pt / 2.0:.2f}" y="{sy_sub:.2f}" font-family="{_FONT_STACK}" '
            f'font-size="{body_pt:.2f}pt" font-weight="normal" fill="{palette["secondary_text"]}" text-anchor="middle">'
            f'{html.escape(subtitle)}</text>'
        )
        placed_text_bboxes.append(_text_bbox_forensic(subtitle, w_pt / 2.0, sy_sub, body_pt, "middle"))

    # Render stages (swimlanes)
    for i, st in enumerate(stages):
        sid = st["id"]
        sb = stage_boxes[sid]
        acc = stage_accent[sid]
        num_str = f"{i + 1:02d}"
        svg_parts.append(
            f'<g class="figspec-stage" data-stage-id="{html.escape(sid)}">'
            f'<rect x="{sb["x0"]:.2f}" y="{sb["y0"]:.2f}" width="{sb["w"]:.2f}" height="{sb["h"]:.2f}" '
            f'rx="7" fill="{palette["stage_fill"]}" stroke="{palette["stage_stroke"]}" stroke-width="1.15"/>'
            f'<rect x="{sb["x0"] + 10.0:.2f}" y="{sb["y0"] + 6.0:.2f}" width="24.00" height="16.00" '
            f'rx="4" fill="{acc}" stroke="none"/>'
            f'<text x="{sb["x0"] + 22.0:.2f}" y="{sb["y0"] + 16.8:.2f}" font-family="{_FONT_STACK}" '
            f'font-size="{badge_pt:.2f}pt" font-weight="normal" fill="#FFFFFF" text-anchor="middle">{num_str}</text>'
            f'<text x="{sb["x0"] + 42.0:.2f}" y="{sb["y0"] + 17.5:.2f}" font-family="{_FONT_STACK}" '
            f'font-size="{stage_pt:.2f}pt" font-weight="bold" fill="{palette["primary_text"]}" text-anchor="start">'
            f'{html.escape(st["title"])}</text>'
            f'</g>'
        )
        placed_text_bboxes.append(_text_bbox_forensic(num_str, sb["x0"] + 22.0, sb["y0"] + 16.8, badge_pt, "middle"))
        placed_text_bboxes.append(_text_bbox_forensic(st["title"], sb["x0"] + 42.0, sb["y0"] + 17.5, stage_pt, "start"))

    # Render groups (nested containers)
    for gp in groups:
        gid = gp["id"]
        if gid not in group_boxes:
            continue
        gb = group_boxes[gid]
        g_acc = gp["accent"] or stage_accent[gp["stage"]]
        svg_parts.append(
            f'<g class="figspec-group" data-group-id="{html.escape(gid)}">'
            f'<rect x="{gb["x0"]:.2f}" y="{gb["y0"]:.2f}" width="{gb["w"]:.2f}" height="{gb["h"]:.2f}" '
            f'rx="5" fill="{palette["group_fill"]}" stroke="{g_acc}" stroke-opacity="0.55" '
            f'stroke-width="1.0" stroke-dasharray="4,3"/>'
            f'<text x="{gb["x0"] + 10.0:.2f}" y="{gb["y0"] + 14.0:.2f}" font-family="{_FONT_STACK}" '
            f'font-size="{sub_pt:.2f}pt" font-weight="normal" fill="{g_acc}" text-anchor="start">'
            f'{html.escape(gp["title"])}</text>'
            f'</g>'
        )
        placed_text_bboxes.append(_text_bbox_forensic(gp["title"], gb["x0"] + 10.0, gb["y0"] + 14.0, sub_pt, "start"))

    # Render node cards
    for nd in nodes:
        nid = nd["id"]
        nb = node_boxes[nid]
        nm = node_metrics[nid]
        acc = nd["accent"] or stage_accent[nd["stage"]]
        claim_attr = f' data-claim-id="{html.escape(nd["claim_id"])}"' if nd["claim_id"] else ""

        card_parts: list[str] = [
            f'<g class="figspec-node" data-node-id="{html.escape(nid)}"{claim_attr}>',
            f'<rect x="{nb["x0"]:.2f}" y="{nb["y0"]:.2f}" width="{nb["w"]:.2f}" height="{nb["h"]:.2f}" '
            f'rx="5" fill="{palette["card_fill"]}" stroke="{acc}" stroke-width="1.25"/>',
            f'<rect x="{nb["x0"] + 1.0:.2f}" y="{nb["y0"] + 3.0:.2f}" width="3.50" height="{nb["h"] - 6.0:.2f}" '
            f'rx="1.5" fill="{acc}" stroke="none"/>',
            _render_kind_icon_svg(nd["kind"], acc, nb["x0"] + 19.0, nb["cy"], r=8.0),
        ]

        # Node primary label + sublabel lines vertically centered inside card
        lbl_lines = nm["lbl_lines"]
        sub_lines = nm["sub_lines"]
        total_txt_h = len(lbl_lines) * line_h_body + (4.0 + len(sub_lines) * line_h_sub if sub_lines else 0.0)
        top_y = nb["cy"] - 0.5 * total_txt_h
        tx = nb["x0"] + 38.0
        cur_base = top_y + 0.82 * body_pt + 1.0
        for ln in lbl_lines:
            card_parts.append(
                f'<text x="{tx:.2f}" y="{cur_base:.2f}" font-family="{_FONT_STACK}" '
                f'font-size="{body_pt:.2f}pt" font-weight="{node_label_weight}" fill="{palette["primary_text"]}" text-anchor="start">'
                f'{html.escape(ln)}</text>'
            )
            placed_text_bboxes.append(_text_bbox_forensic(ln, tx, cur_base, body_pt, "start"))
            cur_base += line_h_body
        if sub_lines:
            cur_base += 2.5
            for sln in sub_lines:
                card_parts.append(
                    f'<text x="{tx:.2f}" y="{cur_base:.2f}" font-family="{_FONT_STACK}" '
                    f'font-size="{sub_pt:.2f}pt" font-weight="normal" fill="{palette["secondary_text"]}" text-anchor="start">'
                    f'{html.escape(sln)}</text>'
                )
                placed_text_bboxes.append(_text_bbox_forensic(sln, tx, cur_base, sub_pt, "start"))
                cur_base += line_h_sub

        # Optional right-aligned pill badge (strictly enclosing badge text)
        if nd["badge"]:
            bw = nm["badge_w"]
            bh = badge_pt * 1.05 + 6.5
            bx0 = nb["x1"] - bw - 7.0
            by0 = nb["cy"] - 0.5 * bh
            b_ty = by0 + 0.5 * bh + 0.30 * badge_pt
            card_parts.append(
                f'<rect x="{bx0:.2f}" y="{by0:.2f}" width="{bw:.2f}" height="{bh:.2f}" '
                f'rx="4" fill="#F1F5F9" stroke="{acc}" stroke-width="0.75"/>'
            )
            card_parts.append(
                f'<text x="{bx0 + 0.5 * bw:.2f}" y="{b_ty:.2f}" font-family="{_FONT_STACK}" '
                f'font-size="{badge_pt:.2f}pt" font-weight="normal" fill="{acc}" text-anchor="middle">'
                f'{html.escape(nd["badge"])}</text>'
            )
            placed_text_bboxes.append(_text_bbox_forensic(nd["badge"], bx0 + 0.5 * bw, b_ty, badge_pt, "middle"))

        card_parts.append("</g>")
        svg_parts.append("".join(card_parts))

    # Route all edges first, recording line obstacles, and defer edge label placement so labels avoid ALL lines
    edge_svg_chunks: list[str] = []
    pending_edge_labels: list[dict[str, Any]] = []

    skip_rank_map = {ei: idx for idx, ei in enumerate(skip_top_edges)}
    fb_rank_map = {ei: idx for idx, ei in enumerate(feedback_bot_edges)}
    left_riser_rank: dict[tuple[int, int], int] = {
        (g, ei): idx for g, eis in gutter_left_risers.items() for idx, ei in enumerate(eis)
    }
    right_dropper_rank: dict[tuple[int, int], int] = {
        (g, ei): idx for g, eis in gutter_right_droppers.items() for idx, ei in enumerate(eis)
    }
    adj_lane_rank: dict[tuple[int, int], int] = {
        (g, ei): idx for g, eis in gutter_adj_edges.items() for idx, ei in enumerate(eis)
    }
    same_stage_jump_counter: dict[str, int] = {}

    for er in edge_records:
        ei = er["index"]
        rel = er["relation"]
        rinfo = _RELATION_DISPLAY[rel]
        col = rinfo["color"]
        dash = rinfo["dash"]
        marker = f"url(#m-{rel})"
        claim_attr = f' data-claim-id="{html.escape(er["claim_id"])}"' if er["claim_id"] else ""
        rk = er["route_kind"]

        pts: list[tuple[float, float]] = []
        label_candidates: list[tuple[float, float, str]] = []  # (x, y_baseline, anchor)

        if rk == "same_stage_adj":
            sx, sy = port_coords[(er["source"], "bottom", ei)]
            dx, dy = port_coords[(er["target"], "top", ei)]
            mid_x = 0.5 * (sx + dx)
            pts = [(mid_x, sy + 1.5), (mid_x, dy - 2.0)]
            if er["label"]:
                my = 0.5 * (sy + dy) + 0.30 * edge_pt
                label_candidates = [
                    (mid_x + 8.0, my, "start"),
                    (mid_x - 8.0, my, "end"),
                ]
        elif rk == "same_stage_jump":
            sid = node_by_id[er["source"]]["stage"]
            sb = stage_boxes[sid]
            j_rank = same_stage_jump_counter.get(sid, 0)
            same_stage_jump_counter[sid] = j_rank + 1
            sx, sy = port_coords[(er["source"], "right", ei)]
            dx, dy = port_coords[(er["target"], "right", ei)]
            lane_x = sb["x1"] - stage_side_lane_w[sid] + 8.0 + j_rank * 7.0
            pts = [(sx + 1.5, sy), (lane_x, sy), (lane_x, dy), (dx + 2.5, dy)]
            if er["label"]:
                my = 0.5 * (sy + dy) + 0.30 * edge_pt
                label_candidates = [
                    (lane_x + 7.0, my, "start"),
                    (lane_x + 7.0, my - 12.0, "start"),
                    (lane_x + 7.0, my + 12.0, "start"),
                ]
        elif rk == "adj_forward":
            g = er["s_idx"]
            gx0, gx1 = gutter_ranges[g]
            n_left = len(gutter_left_risers[g])
            n_right = len(gutter_right_droppers[g])
            left_end = gx0 + 10.0 + n_left * 9.0
            right_start = gx1 - 10.0 - n_right * 9.0
            a_rank = adj_lane_rank[(g, ei)]
            lane_x = left_end + 4.0 + a_rank * 8.0
            sx, sy = port_coords[(er["source"], "right", ei)]
            dx, dy = port_coords[(er["target"], "left", ei)]
            if abs(sy - dy) < 1.5:
                y_mid = 0.5 * (sy + dy)
                pts = [(sx + 1.5, y_mid), (dx - 2.0, y_mid)]
                lbl_cx = 0.5 * (left_end + right_start)
                if er["label"]:
                    label_candidates = [
                        (lbl_cx, y_mid - 6.5, "middle"),
                        (lbl_cx, y_mid + 13.0, "middle"),
                        (lbl_cx, y_mid - 18.0, "middle"),
                        (lbl_cx, y_mid + 24.0, "middle"),
                    ]
            else:
                pts = [(sx + 1.5, sy), (lane_x, sy), (lane_x, dy), (dx - 2.0, dy)]
                lbl_cx = 0.5 * (lane_x + 6.0 + right_start)
                if er["label"]:
                    label_candidates = [
                        (lbl_cx, dy - 6.5, "middle"),
                        (lbl_cx, dy + 13.0, "middle"),
                        (lbl_cx, sy - 6.5, "middle"),
                        (lbl_cx, sy + 13.0, "middle"),
                    ]
        elif rk == "skip_top":
            g_src = er["s_idx"]
            g_dst = er["d_idx"] - 1
            gx0_s, _ = gutter_ranges[g_src]
            _, gx1_d = gutter_ranges[g_dst]
            lane_x_src = gx0_s + 8.0 + left_riser_rank[(g_src, ei)] * 8.5
            lane_x_dst = gx1_d - 8.0 - right_dropper_rank[(g_dst, ei)] * 8.5
            y_track = stage_y0 - 14.0 - skip_rank_map[ei] * top_track_step
            sx, sy = port_coords[(er["source"], "right", ei)]
            dx, dy = port_coords[(er["target"], "left", ei)]
            pts = [
                (sx + 1.5, sy),
                (lane_x_src, sy),
                (lane_x_src, y_track),
                (lane_x_dst, y_track),
                (lane_x_dst, dy),
                (dx - 2.0, dy),
            ]
            if er["label"]:
                mx = 0.5 * (lane_x_src + lane_x_dst)
                label_candidates = [
                    (mx, y_track - 6.0, "middle"),
                    (mx - 45.0, y_track - 6.0, "middle"),
                    (mx + 45.0, y_track - 6.0, "middle"),
                    (mx, y_track + 13.0, "middle"),
                ]
        else:
            # feedback_bot
            y_track = stage_y1 + 14.0 + fb_rank_map[ei] * bot_track_step
            if er["d_idx"] < er["s_idx"]:
                g_src = er["s_idx"] - 1
                g_dst = er["d_idx"]
                _, gx1_s = gutter_ranges[g_src]
                gx0_d, _ = gutter_ranges[g_dst]
                lane_x_src = gx1_s - 8.0 - right_dropper_rank[(g_src, ei)] * 8.5
                lane_x_dst = gx0_d + 8.0 + left_riser_rank[(g_dst, ei)] * 8.5
                if abs(lane_x_src - lane_x_dst) < 10.0:
                    lane_x_src = max(lane_x_src, lane_x_dst + 12.0)
                sx, sy = port_coords[(er["source"], "left", ei)]
                dx, dy = port_coords[(er["target"], "right", ei)]
                pts = [
                    (sx - 1.5, sy),
                    (lane_x_src, sy),
                    (lane_x_src, y_track),
                    (lane_x_dst, y_track),
                    (lane_x_dst, dy),
                    (dx + 2.0, dy),
                ]
            else:
                g_src = er["s_idx"]
                g_dst = er["d_idx"] - 1
                gx0_s, _ = gutter_ranges[g_src]
                _, gx1_d = gutter_ranges[g_dst]
                lane_x_src = gx0_s + 8.0 + left_riser_rank[(g_src, ei)] * 8.5
                lane_x_dst = gx1_d - 8.0 - right_dropper_rank[(g_dst, ei)] * 8.5
                sx, sy = port_coords[(er["source"], "right", ei)]
                dx, dy = port_coords[(er["target"], "left", ei)]
                pts = [
                    (sx + 1.5, sy),
                    (lane_x_src, sy),
                    (lane_x_src, y_track),
                    (lane_x_dst, y_track),
                    (lane_x_dst, dy),
                    (dx - 2.0, dy),
                ]
            if er["label"]:
                mx = 0.5 * (lane_x_src + lane_x_dst)
                label_candidates = [
                    (mx, y_track + 13.0, "middle"),
                    (mx - 45.0, y_track + 13.0, "middle"),
                    (mx + 45.0, y_track + 13.0, "middle"),
                    (mx, y_track - 6.0, "middle"),
                ]

        seg_elems, seg_bbs = _emit_orthogonal_segmented_route(
            pts,
            stroke=col,
            stroke_width=1.35,
            dash=dash,
            marker_end=marker,
        )
        placed_line_obstacles.extend(seg_bbs)
        edge_svg_chunks.append(
            f'<g class="figspec-edge" data-source="{html.escape(er["source"])}" '
            f'data-target="{html.escape(er["target"])}" data-relation="{html.escape(rel)}"{claim_attr}>'
            + "".join(seg_elems)
            + "</g>"
        )
        if er["label"] and label_candidates:
            pending_edge_labels.append({
                "text": er["label"],
                "color": col,
                "candidates": label_candidates,
                "inside_stage": rk in ("same_stage_adj", "same_stage_jump"),
            })

    svg_parts.extend(edge_svg_chunks)

    # Place edge labels strictly clear of all texts, line obstacles, and (for inter-stage/track labels) stage containers
    for lbl in pending_edge_labels:
        txt = lbl["text"]
        col = lbl["color"]
        inside_stage = bool(lbl["inside_stage"])
        chosen: tuple[float, float, str] = lbl["candidates"][0]
        for cx_l, cy_l, anc in lbl["candidates"]:
            cand_bb = _text_bbox_forensic(txt, cx_l, cy_l, edge_pt, anc)
            in_bounds = (
                cand_bb[0] >= 4.0
                and cand_bb[1] >= 4.0
                and cand_bb[2] <= w_pt - 4.0
                and cand_bb[3] <= h_pt - 4.0
            )
            if not in_bounds:
                continue
            hit_txt = any(_boxes_overlap(cand_bb, tb, pad=2.5) for tb in placed_text_bboxes)
            hit_line = any(_boxes_overlap(cand_bb, lb, pad=2.5) for lb in placed_line_obstacles)
            hit_stage = False
            if not inside_stage:
                hit_stage = any(_boxes_overlap(cand_bb, sb, pad=2.5) for sb in stage_outer_bboxes)
            if not (hit_txt or hit_line or hit_stage):
                chosen = (cx_l, cy_l, anc)
                break

        lx, ly, anc = chosen
        bb_l = _text_bbox_forensic(txt, lx, ly, edge_pt, anc)
        placed_text_bboxes.append(bb_l)
        pill_x = bb_l[0] - 4.0
        pill_y = bb_l[1] - 2.0
        pill_w = (bb_l[2] - bb_l[0]) + 8.0
        pill_h = (bb_l[3] - bb_l[1]) + 4.0
        svg_parts.append(
            f'<g class="figspec-edge-label">'
            f'<rect x="{pill_x:.2f}" y="{pill_y:.2f}" width="{pill_w:.2f}" height="{pill_h:.2f}" '
            f'rx="3.5" fill="#FFFFFF" stroke="{col}" stroke-opacity="0.45" stroke-width="0.75"/>'
            f'<text x="{lx:.2f}" y="{ly:.2f}" font-family="{_FONT_STACK}" '
            f'font-size="{edge_pt:.2f}pt" font-weight="normal" fill="{col}" text-anchor="{anc}">'
            f'{html.escape(txt)}</text>'
            f'</g>'
        )

    # Compact auto-generated bottom legend strip (only showing relations actually used)
    if show_legend:
        leg_y0 = stage_y1 + bot_tracks_band_h + 12.0
        cur_lx = outer_pad_x + 4.0
        cur_ly = leg_y0
        for rel in used_relations:
            rinfo = _RELATION_DISPLAY[rel]
            lbl_s = rinfo["label"]
            item_w = 26.0 + _est_text_w(lbl_s, legend_pt) + 22.0
            if cur_lx + item_w > w_pt - outer_pad_x and cur_lx > outer_pad_x + 10.0:
                cur_lx = outer_pad_x + 4.0
                cur_ly += 18.0
            dash_attr = f' stroke-dasharray="{rinfo["dash"]}"' if rinfo["dash"] else ""
            svg_parts.append(
                f'<g class="figspec-legend-item">'
                f'<line x1="{cur_lx:.2f}" y1="{cur_ly:.2f}" x2="{cur_lx + 20.0:.2f}" y2="{cur_ly:.2f}" '
                f'stroke="{rinfo["color"]}" stroke-width="1.5"{dash_attr} marker-end="url(#m-{rel})"/>'
                f'<text x="{cur_lx + 26.0:.2f}" y="{cur_ly + 2.8:.2f}" font-family="{_FONT_STACK}" '
                f'font-size="{legend_pt:.2f}pt" font-weight="normal" fill="{palette["secondary_text"]}" text-anchor="start">'
                f'{html.escape(lbl_s)}</text>'
                f'</g>'
            )
            cur_lx += item_w

    svg_parts.append("</svg>")
    svg_text = "\n".join(svg_parts) + "\n"

    out_svg = Path(output_svg_path).expanduser().resolve()
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(svg_text, encoding="utf-8")

    out_png: Path | None = None
    if output_png_path is not None:
        import resvg_py

        out_png = Path(output_png_path).expanduser().resolve()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        png_bytes = resvg_py.svg_to_bytes(svg_text, dpi=72.0, zoom=float(png_dpi) / 72.0)
        out_png.write_bytes(png_bytes)

    manifest = inspect_svg_canvas(
        out_svg,
        target_width_in=width_in,
        min_eff_pt=min(7.0, float(font_pt)),
        nomenclature_profile=nomenclature_profile,
    )
    paperbanana_pipeline = {
        "schema_version": "danqing.paperbanana_loop.v1.0",
        "stages": {
            "retriever": {"reference_style_dna_applied": style_dna is not None, "theme": str(theme)},
            "planner": {
                "edge_label_first_checked": True,
                "relay_arrow_guard_passed": True,
                "warnings": list(validated.get("paperbanana_warnings") or []),
            },
            "stylist": {"anti_rejection_ok": len(validated.get("internal_jargon_hits") or []) == 0, "mode": str(mode)},
            "visualizer": {"svg_path": str(out_svg), "png_path": str(out_png) if out_png is not None else None},
            "critic": {"svg_audit_passed": bool(manifest.get("strict_passed", False)), "blocking_errors": list(manifest.get("blocking_errors") or [])},
        },
    }

    return {
        "schema_version": FIGURE_SPEC_COMPILE_SCHEMA,
        "strict_passed": bool(manifest.get("strict_passed", False)),
        "svg_path": str(out_svg),
        "png_path": str(out_png) if out_png is not None else None,
        "svg_manifest": manifest,
        "validation": validated,
        "paperbanana_pipeline": paperbanana_pipeline,
        "layout_summary": {
            "width_pt": round(w_pt, 2),
            "height_pt": round(h_pt, 2),
            "width_in": round(width_in, 3),
            "height_in": round(height_in, 3),
            "theme": str(theme),
            "mode": str(mode),
            "n_stages": len(stages),
            "n_groups": len(groups),
            "n_nodes": len(nodes),
            "n_edges": len(edges),
            "overhead_skip_tracks": len(skip_top_edges),
            "bottom_feedback_tracks": len(feedback_bot_edges),
            "style_dna_applied": style_dna is not None,
        },
    }
