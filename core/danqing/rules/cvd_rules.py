"""Machado 3-CVD semantic palette evaluation rule (Danqing v5.0)."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping

import numpy as np

from ..color_science import ciede2000_matrix, hex_to_srgb01, simulate_cvd
from . import register_visual_rule

CVD_DEUTAN_MIN_DE2000 = 7.0


def _is_chromatic(hex_c: str) -> bool:
    try:
        rgb = hex_to_srgb01(hex_c)
    except ValueError:
        return False
    # Filter neutral white/black/grays (chroma < 0.08)
    return float(rgb.max() - rgb.min()) >= 0.08


@register_visual_rule(
    "CVD_DEUTAN_UNSAFE_PALETTE",
    tier="TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT",
    stage="scene_graph",
    description="Evaluate plotted semantic palette hexes under Machado deuteranopia simulation (min CIEDE2000 < 7.0).",
)
def check_cvd_deutan_unsafe_palette(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    raw_hexes = scene.get("semantic_palette_hexes") or []
    uniq: List[str] = []
    seen: set[str] = set()
    for hx in raw_hexes:
        s = str(hx or "").strip().upper()
        if not s.startswith("#") or len(s) != 7 or s in seen:
            continue
        if not _is_chromatic(s):
            continue
        seen.add(s)
        uniq.append(s)
    if len(uniq) < 2:
        return []
    srgb = np.vstack([hex_to_srgb01(h) for h in uniq])
    # First ensure the pair is actually intended to be distinct in normal vision (dE00 >= 12)
    de_norm = ciede2000_matrix(srgb)
    cvd_srgb = simulate_cvd(srgb, "deutan", severity=1.0)
    de_deut = ciede2000_matrix(cvd_srgb)
    worst_de = 999.0
    worst_pair = ("", "")
    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            if float(de_norm[i, j]) < 12.0:
                continue
            val = float(de_deut[i, j])
            if val < worst_de:
                worst_de = val
                worst_pair = (uniq[i], uniq[j])
    if worst_pair[0] and worst_de < CVD_DEUTAN_MIN_DE2000:
        return [
            {
                "rule_code": "CVD_DEUTAN_UNSAFE_PALETTE",
                "severity": "WARNING",
                "evidence_tier": "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT",
                "line": 1,
                "file": fname,
                "min_de2000_deutan": round(worst_de, 2),
                "conflicting_pair": list(worst_pair),
                "detail": (
                    f"Plotted palette fails Machado deuteranopia safety: {worst_pair[0]} vs {worst_pair[1]} "
                    f"collapses to CIEDE2000={worst_de:.2f} < {CVD_DEUTAN_MIN_DE2000:.1f}."
                ),
            }
        ]
    return []
