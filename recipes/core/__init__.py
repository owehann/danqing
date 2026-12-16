"""Danqing upstream CNS visual recipe core utilities."""

from .theme_danqing import (
    MODE_SPECS,
    SEMANTIC_PALETTE,
    apply_danqing_theme,
    build_recipe_argparser,
    compute_figure_typography_stats,
    export_recipe_outputs,
    format_pvalue,
    load_table_and_config,
    p_to_stars,
    parse_aspect,
    repel_labels,
    resolve_column,
    set_figure_titles,
    wrap_label,
)

__all__ = [
    "MODE_SPECS",
    "SEMANTIC_PALETTE",
    "apply_danqing_theme",
    "build_recipe_argparser",
    "compute_figure_typography_stats",
    "export_recipe_outputs",
    "format_pvalue",
    "load_table_and_config",
    "p_to_stars",
    "parse_aspect",
    "repel_labels",
    "resolve_column",
    "set_figure_titles",
    "wrap_label",
]
