"""Danqing (丹青) — Semantic & Artifact-Inspired Color Engine for Scientific Figures.

License: Apache-2.0
"""

from .aesthetics import (
    AESTHETIC_DIMENSIONS,
    ArtworkAestheticDNA,
    CanvasAestheticMetrics,
    compute_scene_aesthetic_dna,
    compute_theme_oklch_features,
    extract_artwork_aesthetic_dna,
    extract_canvas_oklch_metrics,
    transport_solve_with_aesthetic_dna,
)
from .certificate import build_fidelity_certificate, verify_fidelity_certificate
from .style_engine import (
    CUSTOM_STYLE_PROFILES,
    STYLE_PROFILES,
    StyleProfile,
    StyleSculptResult,
    apply_style_to_solve_result,
    export_styled_figure,
    extract_style_profile,
    get_style,
    list_styles,
    register_custom_style,
    sculpt_continuous_stops,
    sculpt_scene_style,
)
from .table_gates import run_table_gates

__version__ = "1.5.0"

__all__ = [
    "AESTHETIC_DIMENSIONS",
    "CUSTOM_STYLE_PROFILES",
    "STYLE_PROFILES",
    "ArtworkAestheticDNA",
    "CanvasAestheticMetrics",
    "StyleProfile",
    "StyleSculptResult",
    "__version__",
    "apply_style_to_solve_result",
    "build_fidelity_certificate",
    "compute_scene_aesthetic_dna",
    "compute_theme_oklch_features",
    "export_styled_figure",
    "extract_artwork_aesthetic_dna",
    "extract_canvas_oklch_metrics",
    "extract_style_profile",
    "get_style",
    "list_styles",
    "register_custom_style",
    "run_table_gates",
    "sculpt_continuous_stops",
    "sculpt_scene_style",
    "transport_solve_with_aesthetic_dna",
    "verify_fidelity_certificate",
]
