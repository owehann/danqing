"""Bound-fact completeness rule (Danqing v5.0 scene_graph.v1)."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping

from . import register_visual_rule


@register_visual_rule(
    "BOUND_FACT_UNPLOTTED",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag any declared bound_fact_id missing from plotted_fact_ids in scene_graph.v1.",
)
def check_bound_fact_unplotted(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    bound = {str(x).strip() for x in (scene.get("bound_fact_ids") or []) if str(x).strip()}
    plotted = {str(x).strip() for x in (scene.get("plotted_fact_ids") or []) if str(x).strip()}
    missing = sorted(bound - plotted)
    if not missing:
        return []
    return [
        {
            "rule_code": "BOUND_FACT_UNPLOTTED",
            "severity": "CRITICAL",
            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
            "line": 1,
            "file": fname,
            "missing_fact_ids": missing,
            "detail": (
                f"Figure declares {len(bound)} bound fact_id(s) but {len(missing)} were never plotted "
                f"in live artist tree: {missing}."
            ),
        }
    ]
