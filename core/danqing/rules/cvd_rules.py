"""Machado 3-CVD (deutan + protan + tritan) hard-blocking semantic palette rule (Danqing v5.2.0)."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Tuple

import numpy as np

from ..color_science import ciede2000_matrix, hex_to_srgb01, simulate_cvd
from . import register_visual_rule

CVD_MIN_DE2000 = 7.0
CVD_MODES: Tuple[str, ...] = ("deutan", "protan", "tritan")


def _is_chromatic(hex_c: str) -> bool:
    try:
        rgb = hex_to_srgb01(hex_c)
    except ValueError:
        return False
    return float(rgb.max() - rgb.min()) >= 0.08


@register_visual_rule(
    "CVD_DEUTAN_UNSAFE_PALETTE",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Hard gate evaluating plotted semantic palette hexes under all 3 Machado CVD matrices (deutan/protan/tritan; HIGH when min CIEDE2000 < 7.0).",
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
    de_norm = ciede2000_matrix(srgb)

    per_mode_min: Dict[str, float] = {}
    worst_de = 999.0
    worst_mode = ""
    worst_pair = ("", "")
    for mode in CVD_MODES:
        cvd_srgb = simulate_cvd(srgb, mode, severity=1.0)  # type: ignore[arg-type]
        de_sim = ciede2000_matrix(cvd_srgb)
        mode_min = 999.0
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                if float(de_norm[i, j]) < 12.0:
                    continue
                val = float(de_sim[i, j])
                if val < mode_min:
                    mode_min = val
                if val < worst_de:
                    worst_de = val
                    worst_mode = mode
                    worst_pair = (uniq[i], uniq[j])
        if mode_min < 999.0:
            per_mode_min[mode] = round(mode_min, 2)

    if worst_pair[0] and worst_de < CVD_MIN_DE2000:
        return [
            {
                "rule_code": "CVD_DEUTAN_UNSAFE_PALETTE",
                "severity": "HIGH",
                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                "line": 1,
                "file": fname,
                "worst_cvd_mode": worst_mode,
                "min_de2000": round(worst_de, 2),
                "min_de2000_deutan": per_mode_min.get("deutan"),
                "min_de2000_protan": per_mode_min.get("protan"),
                "min_de2000_tritan": per_mode_min.get("tritan"),
                "conflicting_pair": list(worst_pair),
                "detail": (
                    f"Plotted palette fails Machado 3-CVD safety ({worst_mode}): "
                    f"{worst_pair[0]} vs {worst_pair[1]} collapses to CIEDE2000={worst_de:.2f} "
                    f"< {CVD_MIN_DE2000:.1f} (deutan={per_mode_min.get('deutan')}, "
                    f"protan={per_mode_min.get('protan')}, tritan={per_mode_min.get('tritan')})."
                ),
            }
        ]
    return []
