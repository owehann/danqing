"""Declarative visual rule registry for Danqing v5.0 (zero orphan/unwired rules)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

VisualRuleFn = Callable[[Mapping[str, Any]], List[Dict[str, Any]]]


@dataclass(frozen=True)
class RegisteredVisualRule:
    rule_id: str
    tier: str
    stage: str
    description: str
    fn: VisualRuleFn


VISUAL_RULE_REGISTRY: Dict[str, RegisteredVisualRule] = {}


def register_visual_rule(
    rule_id: str,
    *,
    tier: str = "TIER1_HARD_BLOCK_PROVEN",
    stage: str = "scene_graph",
    description: str = "",
) -> Callable[[VisualRuleFn], VisualRuleFn]:
    """Register a cohesive visual invariant rule into the global Danqing v5.0 registry."""
    rid = str(rule_id).strip().upper()

    def _decorator(fn: VisualRuleFn) -> VisualRuleFn:
        VISUAL_RULE_REGISTRY[rid] = RegisteredVisualRule(
            rule_id=rid,
            tier=tier,
            stage=stage,
            description=description or (fn.__doc__ or "").strip().splitlines()[0] if (description or fn.__doc__) else rid,
            fn=fn,
        )
        return fn

    return _decorator


def load_all_visual_rule_modules() -> None:
    """Import all declarative visual rule modules so every rule is deterministically registered."""
    from . import art_direction_rules  # noqa: F401
    from . import cvd_rules  # noqa: F401
    from . import geometry_physics_rules  # noqa: F401
    from . import hatch_colorbar_rules  # noqa: F401
    from . import legend_alignment_rules  # noqa: F401
    from . import scene_graph_rules  # noqa: F401


def list_registered_visual_rules(*, stage: str | None = None) -> List[str]:
    load_all_visual_rule_modules()
    return sorted(
        rid for rid, spec in VISUAL_RULE_REGISTRY.items()
        if stage is None or spec.stage == stage
    )


def run_registered_visual_rules(
    context: Mapping[str, Any],
    *,
    stage: str = "scene_graph",
) -> Tuple[List[Dict[str, Any]], List[str]]:
    load_all_visual_rule_modules()
    findings: List[Dict[str, Any]] = []
    executed: List[str] = []
    for rid in sorted(VISUAL_RULE_REGISTRY):
        spec = VISUAL_RULE_REGISTRY[rid]
        if spec.stage != stage:
            continue
        executed.append(rid)
        hits = spec.fn(context)
        if hits:
            findings.extend(hits)
    return findings, executed


def evaluate_scene_graph(
    scene_graph: Mapping[str, Any],
    *,
    file_name: str = "",
    svg_path: str = "",
) -> Dict[str, Any]:
    """Evaluate all registered `stage='scene_graph'` visual invariant rules on a `scene_graph.v1` dict."""
    ctx = dict(scene_graph)
    if file_name:
        ctx["_file_name"] = file_name
    if svg_path:
        ctx["_svg_path"] = svg_path
    findings, executed = run_registered_visual_rules(ctx, stage="scene_graph")
    blocking = [f for f in findings if str(f.get("severity") or "HIGH").upper() != "WARNING"]
    return {
        "schema_version": "danqing.scene_graph_audit.v1",
        "passed": len(blocking) == 0,
        "rules_executed": executed,
        "blocking_count": len(blocking),
        "warning_count": len(findings) - len(blocking),
        "findings": findings,
    }


def evaluate_deck_scene_graphs(
    scene_graphs: Sequence[Mapping[str, Any]],
    *,
    figures_dir: str = "",
) -> Dict[str, Any]:
    """Evaluate all registered `stage='deck'` visual diversity rules across multiple `scene_graph.v1` dicts."""
    from .art_direction_rules import collect_deck_diversity_metrics

    ctx = collect_deck_diversity_metrics(scene_graphs, figures_dir=figures_dir)
    findings, executed = run_registered_visual_rules(ctx, stage="deck")
    blocking = [f for f in findings if str(f.get("severity") or "HIGH").upper() != "WARNING"]
    return {
        "schema_version": "danqing.deck_diversity_eval.v1",
        "passed": len(blocking) == 0,
        "rules_executed": executed,
        "plate_count": ctx["plate_count"],
        "data_panel_count": ctx["data_panel_count"],
        "distinct_archetypes": ctx["distinct_archetypes"],
        "dominant_archetype": ctx["dominant_archetype"],
        "dominant_share": ctx["dominant_share"],
        "archetype_counts": ctx["archetype_counts"],
        "per_plate": ctx["per_plate"],
        "blocking_count": len(blocking),
        "warning_count": len(findings) - len(blocking),
        "findings": findings,
    }


__all__ = [
    "RegisteredVisualRule",
    "VISUAL_RULE_REGISTRY",
    "evaluate_deck_scene_graphs",
    "evaluate_scene_graph",
    "list_registered_visual_rules",
    "load_all_visual_rule_modules",
    "register_visual_rule",
    "run_registered_visual_rules",
]
