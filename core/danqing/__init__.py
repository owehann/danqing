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
from .figure_spec import compile_figure_spec, validate_figure_spec
from .render_probes_v350 import (
    build_live_sweep_contact_sheets,
    export_figure_spec_to_drawio,
    extract_render_truth_probes,
    scan_slide_pixel_sentinels,
)
from .reference_mimic import (
    PreferenceStore,
    ReferenceStyleDNA,
    export_reference_bundle,
    extract_reference_style_dna,
    load_reference_gallery_index,
    plan_mimic_with_guardrails,
    query_reference_candidates,
)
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

__version__ = "3.5.0"

__all__ = [
    "AESTHETIC_DIMENSIONS",
    "CUSTOM_STYLE_PROFILES",
    "STYLE_PROFILES",
    "ArtworkAestheticDNA",
    "CanvasAestheticMetrics",
    "PreferenceStore",
    "ReferenceStyleDNA",
    "StyleProfile",
    "StyleSculptResult",
    "__version__",
    "apply_style_to_solve_result",
    "build_fidelity_certificate",
    "build_live_sweep_contact_sheets",
    "compile_figure_spec",
    "compute_scene_aesthetic_dna",
    "compute_theme_oklch_features",
    "export_figure_spec_to_drawio",
    "export_reference_bundle",
    "export_styled_figure",
    "extract_artwork_aesthetic_dna",
    "extract_canvas_oklch_metrics",
    "extract_reference_style_dna",
    "extract_render_truth_probes",
    "extract_style_profile",
    "get_style",
    "list_styles",
    "load_reference_gallery_index",
    "plan_mimic_with_guardrails",
    "query_reference_candidates",
    "register_custom_style",
    "run_table_gates",
    "scan_slide_pixel_sentinels",
    "sculpt_continuous_stops",
    "sculpt_scene_style",
    "transport_solve_with_aesthetic_dna",
    "validate_figure_spec",
    "verify_fidelity_certificate",
]
