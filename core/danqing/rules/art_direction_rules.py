"""Art-direction & anti-monotony visual invariant rules (Danqing v5.0.1).

Deterministic checks derived from live Matplotlib `scene_graph.v1` artist trees:
  1. `TEXT_BOX_MASQUERADING_AS_PANEL` (`stage='scene_graph'`, `HIGH`)
  2. `OVERDENSE_MICRO_GLYPH_TABLE` (`stage='scene_graph'`, `WARNING` / `HIGH`)
  3. `DECK_CHART_MONOTONY` (`stage='deck'`, `WARNING`)
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from . import register_visual_rule

EXEMPT_AXES_ROLES = frozenset({"schematic", "legend", "cover"})
MIN_TEXTBOX_AREA_FRAC = 0.12
MIN_TEXTBOX_BULLETS = 3
MIN_TEXTBOX_LINES = 8
MIN_OVERDENSE_TABLE_ROWS = 25
MIN_CRYPTIC_HEADER_RUN = 4
OVERDENSE_ROW_SPACING_WARN_PT = 9.0
OVERDENSE_ROW_SPACING_HIGH_PT = 7.0
MONOTONY_MIN_PLATES = 6
MONOTONY_MAX_SHARE = 0.45
MONOTONY_MIN_PLATES_FOR_DIVERSITY = 10
MONOTONY_MIN_DISTINCT_ARCHETYPES = 4

RECOMMENDED_CNS_RECIPES = (
    "continuous_spline_hazard",
    "km_survival_risktable",
    "paired_donor_slope_trajectory",
    "butterfly_mirrored_bar",
    "density_contour_scatter",
    "fc_fc_diagonal_band",
    "clustered_annotated_heatmap",
    "dual_track_paired_forest",
    "bio_primitives/FigureSpec",
)


def _axes_area_fraction(ax: Mapping[str, Any], scene: Mapping[str, Any]) -> float:
    raw = ax.get("axes_area_frac")
    if raw is not None:
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            pass
    bb = ax.get("axes_bbox_pt") or []
    fsize = scene.get("figure_size_in") or []
    if len(bb) == 4 and len(fsize) == 2:
        try:
            ax_w = max(0.0, float(bb[2]) - float(bb[0]))
            ax_h = max(0.0, float(bb[3]) - float(bb[1]))
            fig_area = max(1e-6, (float(fsize[0]) * 72.0) * (float(fsize[1]) * 72.0))
            return (ax_w * ax_h) / fig_area
        except (TypeError, ValueError):
            return 0.0
    return 0.0


@register_visual_rule(
    "TEXT_BOX_MASQUERADING_AS_PANEL",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag non-exempt data axes with 0 statistical primitives and dense prose/bullets covering >=12% of canvas area.",
)
def check_text_box_masquerading_as_panel(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        if "data_primitive_count" not in ax:
            continue
        role = str(ax.get("axes_role") or "").strip().lower()
        if role in EXEMPT_AXES_ROLES:
            continue
        data_prims = int(ax.get("data_primitive_count") or 0)
        if data_prims > 0:
            continue
        bullet_lines = int(ax.get("bullet_line_count") or 0)
        text_lines = int(ax.get("text_line_count") or 0)
        area_frac = _axes_area_fraction(ax, scene)
        if area_frac < MIN_TEXTBOX_AREA_FRAC:
            continue
        if bullet_lines >= MIN_TEXTBOX_BULLETS or text_lines >= MIN_TEXTBOX_LINES:
            ax_idx = int(ax.get("axes_index") or 0)
            hits.append(
                {
                    "rule_code": "TEXT_BOX_MASQUERADING_AS_PANEL",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": fname,
                    "axes_index": ax_idx,
                    "chart_archetype": str(ax.get("chart_archetype") or "text_or_table_only"),
                    "data_primitive_count": data_prims,
                    "text_line_count": text_lines,
                    "bullet_line_count": bullet_lines,
                    "axes_area_frac": round(area_frac, 4),
                    "detail": (
                        f"Axes[{ax_idx}] occupies {area_frac * 100:.1f}% of the canvas with 0 statistical data primitives "
                        f"and {text_lines} text line(s) ({bullet_lines} bullet line(s)); convert to real quantitative "
                        "visuals or mark explicit role='schematic'/'legend'/'cover'."
                    ),
                }
            )
    return hits


@register_visual_rule(
    "OVERDENSE_MICRO_GLYPH_TABLE",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag panels cramming >=25 tabular rows with cryptic 1-2 char header runs (>=4) or <9 pt row spacing.",
)
def check_overdense_micro_glyph_table(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        if "table_row_count" not in ax:
            continue
        n_rows = int(ax.get("table_row_count") or 0)
        if n_rows < MIN_OVERDENSE_TABLE_ROWS:
            continue
        short_hdr = [str(t) for t in (ax.get("short_header_tokens") or []) if str(t).strip()]
        spacing_raw = ax.get("row_spacing_pt")
        spacing_pt: float | None = None
        if spacing_raw is not None:
            try:
                spacing_pt = float(spacing_raw)
            except (TypeError, ValueError):
                spacing_pt = None
        has_cryptic_hdr = len(short_hdr) >= MIN_CRYPTIC_HEADER_RUN
        tight_spacing = spacing_pt is not None and spacing_pt < OVERDENSE_ROW_SPACING_WARN_PT
        if not (has_cryptic_hdr or tight_spacing):
            continue
        severity = (
            "HIGH"
            if (has_cryptic_hdr or (spacing_pt is not None and spacing_pt < OVERDENSE_ROW_SPACING_HIGH_PT))
            else "WARNING"
        )
        reasons: List[str] = []
        if has_cryptic_hdr:
            reasons.append(f"cryptic header run {short_hdr}")
        if tight_spacing and spacing_pt is not None:
            reasons.append(f"effective row spacing {spacing_pt:.2f} pt < {OVERDENSE_ROW_SPACING_WARN_PT:.1f} pt")
        ax_idx = int(ax.get("axes_index") or 0)
        hits.append(
            {
                "rule_code": "OVERDENSE_MICRO_GLYPH_TABLE",
                "severity": severity,
                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                "line": 1,
                "file": fname,
                "axes_index": ax_idx,
                "table_row_count": n_rows,
                "short_header_tokens": short_hdr,
                "row_spacing_pt": round(spacing_pt, 2) if spacing_pt is not None else None,
                "detail": (
                    f"Axes[{ax_idx}] packs {n_rows} tabular rows with " + " and ".join(reasons)
                    + "; split into a compact summary heatmap/forest or paginated Supplementary Table."
                ),
            }
        )
    return hits


@register_visual_rule(
    "DECK_CHART_MONOTONY",
    tier="TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT",
    stage="deck",
    description="Flag multi-slide decks (>=6 plates) where >=45% of data panels share one chart archetype or >=10 plates use <4 archetypes.",
)
def check_deck_chart_monotony(deck_ctx: Mapping[str, Any]) -> List[Dict[str, Any]]:
    plate_count = int(deck_ctx.get("plate_count") or 0)
    if plate_count < MONOTONY_MIN_PLATES:
        return []
    archetypes = [
        str(a).strip()
        for a in (deck_ctx.get("data_panel_archetypes") or [])
        if str(a).strip() and str(a).strip() not in ("schematic_or_diagram", "text_or_table_only")
    ]
    if not archetypes:
        return []
    counts = Counter(archetypes)
    total = len(archetypes)
    dom_arch, dom_cnt = counts.most_common(1)[0]
    dom_share = dom_cnt / total
    distinct_all = {
        str(a).strip()
        for a in (deck_ctx.get("all_panel_archetypes") or archetypes)
        if str(a).strip() and str(a).strip() != "text_or_table_only"
    }
    distinct_cnt = len(distinct_all)
    share_hit = dom_share >= MONOTONY_MAX_SHARE
    diversity_hit = (plate_count >= MONOTONY_MIN_PLATES_FOR_DIVERSITY) and (distinct_cnt < MONOTONY_MIN_DISTINCT_ARCHETYPES)
    if not (share_hit or diversity_hit):
        return []
    reasons: List[str] = []
    if share_hit:
        reasons.append(f"{dom_arch}={dom_cnt}/{total} ({dom_share * 100:.1f}% >= {MONOTONY_MAX_SHARE * 100:.0f}%)")
    if diversity_hit:
        reasons.append(f"only {distinct_cnt} distinct archetype(s) across {plate_count} plates (< {MONOTONY_MIN_DISTINCT_ARCHETYPES})")
    return [
        {
            "rule_code": "DECK_CHART_MONOTONY",
            "severity": "WARNING",
            "evidence_tier": "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT",
            "line": 1,
            "file": str(deck_ctx.get("figures_dir") or "<deck>"),
            "plate_count": plate_count,
            "data_panel_count": total,
            "distinct_archetypes": sorted(distinct_all),
            "dominant_archetype": dom_arch,
            "dominant_share": round(dom_share, 4),
            "archetype_counts": dict(sorted(counts.items())),
            "detail": (
                f"Deck visual monotony detected across {plate_count} plates: " + "; ".join(reasons)
                + f". Diversify with Danqing CNS recipes ({', '.join(RECOMMENDED_CNS_RECIPES[:6])}, ...)."
            ),
        }
    ]


def collect_deck_diversity_metrics(
    scene_graphs: Sequence[Mapping[str, Any]],
    *,
    figures_dir: str = "",
) -> Dict[str, Any]:
    """Aggregate panel chart archetypes across multiple `scene_graph.v1` dicts."""
    data_panel_archetypes: List[str] = []
    all_panel_archetypes: List[str] = []
    per_plate: List[Dict[str, Any]] = []
    for sg in scene_graphs:
        out_file = str(sg.get("output_file") or "<scene_graph>")
        plate_archs: List[str] = []
        for ax in sg.get("axes") or []:
            arch = str(ax.get("chart_archetype") or "").strip()
            if not arch:
                continue
            plate_archs.append(arch)
            all_panel_archetypes.append(arch)
            if arch not in ("schematic_or_diagram", "text_or_table_only"):
                data_panel_archetypes.append(arch)
        per_plate.append(
            {
                "file": out_file,
                "panel_count": len(sg.get("axes") or []),
                "archetypes": plate_archs,
            }
        )
    counts = Counter(data_panel_archetypes)
    dom_arch, dom_cnt = (counts.most_common(1)[0] if counts else ("", 0))
    dom_share = (dom_cnt / len(data_panel_archetypes)) if data_panel_archetypes else 0.0
    distinct_all = sorted({a for a in all_panel_archetypes if a != "text_or_table_only"})
    return {
        "figures_dir": figures_dir,
        "plate_count": len(scene_graphs),
        "data_panel_count": len(data_panel_archetypes),
        "data_panel_archetypes": data_panel_archetypes,
        "all_panel_archetypes": all_panel_archetypes,
        "distinct_archetypes": distinct_all,
        "dominant_archetype": dom_arch,
        "dominant_share": round(dom_share, 4),
        "archetype_counts": dict(sorted(counts.items())),
        "per_plate": per_plate,
    }


def audit_deck_diversity(figures_dir: str | Path) -> Dict[str, Any]:
    """Scan `<figures_dir>` for `*.scene_graph.v1.json` and run art-direction + monotony gates."""
    from . import evaluate_deck_scene_graphs, evaluate_scene_graph

    raw_arg = str(figures_dir or "").strip()
    dirs: List[Path] = []
    if "," in raw_arg and not Path(raw_arg).expanduser().exists():
        dirs = [Path(tok.strip()).expanduser().resolve() for tok in raw_arg.split(",") if tok.strip()]
    elif raw_arg:
        dirs = [Path(raw_arg).expanduser().resolve()]

    seen_paths: set[Path] = set()
    scene_graphs: List[Dict[str, Any]] = []
    scene_files: List[str] = []
    findings: List[Dict[str, Any]] = []
    from ..scene_graph_v5 import verify_scene_graph_integrity

    if not dirs:
        findings.append({
            "rule_code": "MISSING_OR_EMPTY_FIGURES_DIR",
            "severity": "CRITICAL",
            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
            "line": 1,
            "file": raw_arg or "<figures_dir>",
            "detail": "No figures_dir provided to audit_deck_diversity.",
        })
    for d in dirs:
        if not d.exists() or not d.is_dir():
            findings.append({
                "rule_code": "MISSING_OR_EMPTY_FIGURES_DIR",
                "severity": "CRITICAL",
                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                "line": 1,
                "file": str(d),
                "detail": f"Figures directory does not exist or is not a directory: {d}",
            })
            continue
        for sg_p in sorted(d.rglob("*.scene_graph.v1.json")):
            rp = sg_p.resolve()
            if rp in seen_paths or not sg_p.is_file():
                continue
            seen_paths.add(rp)
            try:
                data = json.loads(sg_p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                findings.append({
                    "rule_code": "SCENE_GRAPH_CORRUPT_OR_INVALID",
                    "severity": "CRITICAL",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": sg_p.name,
                    "detail": f"Corrupted or unreadable scene_graph '{sg_p.name}': {exc}",
                })
                continue
            if not isinstance(data, dict):
                findings.append({
                    "rule_code": "SCENE_GRAPH_CORRUPT_OR_INVALID",
                    "severity": "CRITICAL",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": sg_p.name,
                    "detail": f"Scene graph '{sg_p.name}' must be a JSON object.",
                })
                continue
            sg_errs = verify_scene_graph_integrity(data, require_art_keys=True)
            if sg_errs:
                findings.append({
                    "rule_code": "SCENE_GRAPH_INTEGRITY_FAILED",
                    "severity": "CRITICAL",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": sg_p.name,
                    "detail": f"Scene graph '{sg_p.name}' failed integrity check: {'; '.join(sg_errs)}",
                })
                continue
            data.setdefault("output_file", sg_p.name)
            scene_graphs.append(data)
            scene_files.append(sg_p.name)

    rules_executed: set[str] = set()

    # 1. Per-plate art-direction checks (TEXT_BOX_MASQUERADING_AS_PANEL, OVERDENSE_MICRO_GLYPH_TABLE, etc.)
    art_rule_codes = {"TEXT_BOX_MASQUERADING_AS_PANEL", "OVERDENSE_MICRO_GLYPH_TABLE"}
    for sg in scene_graphs:
        sg_rep = evaluate_scene_graph(sg, file_name=str(sg.get("output_file") or "<scene_graph>"))
        rules_executed.update(r for r in (sg_rep.get("rules_executed") or []) if r in art_rule_codes)
        for f in sg_rep.get("findings") or []:
            if str(f.get("rule_code") or "") in art_rule_codes:
                findings.append(f)

    # 2. Deck-wide chart monotony check
    deck_rep = evaluate_deck_scene_graphs(scene_graphs, figures_dir=raw_arg)
    rules_executed.update(deck_rep.get("rules_executed") or [])
    findings.extend(deck_rep.get("findings") or [])

    if int(deck_rep.get("plate_count") or 0) == 0 and not any(
        f.get("rule_code") == "MISSING_OR_EMPTY_FIGURES_DIR" for f in findings
    ):
        findings.append({
            "rule_code": "MISSING_OR_EMPTY_FIGURES_DIR",
            "severity": "CRITICAL",
            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
            "line": 1,
            "file": raw_arg or "<figures_dir>",
            "detail": f"No valid *.scene_graph.v1.json plates found under figures_dir '{raw_arg}' (plate_count=0).",
        })

    blocking = [f for f in findings if str(f.get("severity") or "HIGH").upper() != "WARNING"]
    warnings = [f for f in findings if str(f.get("severity") or "HIGH").upper() == "WARNING"]
    has_missing_or_empty = any(f.get("rule_code") == "MISSING_OR_EMPTY_FIGURES_DIR" for f in findings)
    verdict_d = (
        "DECK-DIVERSITY-UNVERIFIED"
        if has_missing_or_empty
        else ("DECK-DIVERSE-CLEAN" if not findings else "DECK-ART-DIRECTION-FINDINGS")
    )
    return {
        "schema_version": "danqing.deck_diversity_audit.v1",
        "verdict": verdict_d,
        "passed": len(blocking) == 0 and int(deck_rep.get("plate_count") or 0) > 0,
        "anomalies_detected": len(findings) > 0,
        "figures_dir": raw_arg,
        "scene_graph_files": scene_files,
        "plate_count": deck_rep["plate_count"],
        "data_panel_count": deck_rep["data_panel_count"],
        "distinct_archetypes": deck_rep["distinct_archetypes"],
        "dominant_archetype": deck_rep["dominant_archetype"],
        "dominant_share": deck_rep["dominant_share"],
        "archetype_counts": deck_rep["archetype_counts"],
        "per_plate": deck_rep["per_plate"],
        "rules_executed": sorted(rules_executed),
        "blocking_count": len(blocking),
        "warning_count": len(warnings),
        "findings": findings,
    }


__all__ = [
    "EXEMPT_AXES_ROLES",
    "RECOMMENDED_CNS_RECIPES",
    "audit_deck_diversity",
    "check_deck_chart_monotony",
    "check_overdense_micro_glyph_table",
    "check_text_box_masquerading_as_panel",
    "collect_deck_diversity_metrics",
]
