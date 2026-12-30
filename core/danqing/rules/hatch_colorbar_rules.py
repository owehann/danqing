"""Hatch contrast & ScalarMappable colorbar clipping rules (Danqing v5.0)."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping

from . import register_visual_rule

MIN_HATCH_DELTA_E_OKLAB = 12.0


@register_visual_rule(
    "INVISIBLE_SAME_COLOR_HATCH",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag hatched patches/collections where edgecolor is perceptually indistinguishable from facecolor (deltaE_oklab < 12.0).",
)
def check_invisible_same_color_hatch(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        for hp in ax.get("hatched_patches") or []:
            hatch = str(hp.get("hatch") or "").strip()
            if not hatch:
                continue
            de = float(hp.get("deltaE_oklab") if hp.get("deltaE_oklab") is not None else 999.0)
            if de < MIN_HATCH_DELTA_E_OKLAB:
                hits.append(
                    {
                        "rule_code": "INVISIBLE_SAME_COLOR_HATCH",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "facecolor_hex": str(hp.get("facecolor_hex") or ""),
                        "edgecolor_hex": str(hp.get("edgecolor_hex") or ""),
                        "hatch": hatch,
                        "deltaE_oklab": round(de, 2),
                        "detail": (
                            f"Axes[{ax_idx}] hatched artist ({hatch!r}) has facecolor={hp.get('facecolor_hex')} "
                            f"vs edgecolor={hp.get('edgecolor_hex')} (deltaE_oklab={de:.2f} < {MIN_HATCH_DELTA_E_OKLAB:.1f})."
                        ),
                    }
                )
    return hits


@register_visual_rule(
    "HEATMAP_MISSING_COLORBAR_WITH_CLIPPING",
    tier="TIER1_HARD_BLOCK_PROVEN",
    stage="scene_graph",
    description="Flag ScalarMappables whose data exceed vmin/vmax without a colorbar and matching extend indicator.",
)
def check_heatmap_missing_colorbar_with_clipping(scene: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    fname = str(scene.get("_file_name") or scene.get("output_file") or "<scene_graph>")
    for ax in scene.get("axes") or []:
        ax_idx = int(ax.get("axes_index") or 0)
        for sm in ax.get("scalar_mappables") or []:
            cl_lo = bool(sm.get("clipped_low"))
            cl_hi = bool(sm.get("clipped_high"))
            if not (cl_lo or cl_hi):
                continue
            has_cb = bool(sm.get("has_colorbar"))
            ext = str(sm.get("colorbar_extend") or "neither").strip().lower()
            ext_ok = (
                (not cl_lo and not cl_hi)
                or (cl_lo and cl_hi and ext == "both")
                or (cl_lo and not cl_hi and ext in ("min", "both"))
                or (cl_hi and not cl_lo and ext in ("max", "both"))
            )
            if (not has_cb) or (not ext_ok):
                reason = "missing colorbar" if not has_cb else f"colorbar extend={ext!r} omits clipped tail"
                hits.append(
                    {
                        "rule_code": "HEATMAP_MISSING_COLORBAR_WITH_CLIPPING",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": fname,
                        "axes_index": ax_idx,
                        "vmin": sm.get("vmin"),
                        "vmax": sm.get("vmax"),
                        "data_min": sm.get("data_min"),
                        "data_max": sm.get("data_max"),
                        "has_colorbar": has_cb,
                        "colorbar_extend": ext,
                        "detail": (
                            f"Axes[{ax_idx}] {sm.get('artist_type', 'ScalarMappable')} clips data "
                            f"[{sm.get('data_min')}, {sm.get('data_max')}] to [{sm.get('vmin')}, {sm.get('vmax')}] "
                            f"with {reason}."
                        ),
                    }
                )
    return hits
