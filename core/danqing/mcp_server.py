"""Model Context Protocol (MCP) stdio server & Antigravity MCP App for Danqing (`python -m danqing.mcp_server`).

Exposes lossless vector PDF/SVG inspection, manuscript-level comfortable palette matching,
Gate G0/G6 verified figure recoloring + R/Python code generation, and an interactive
Antigravity MCP App (`ui://danqing/studio.html`) with live Before/After preview in the
conversation, side pane (`aux_pane`), or full-page sidebar (`global`).
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

from PIL import Image

from .certificate import build_fidelity_certificate, verify_fidelity_certificate
from .cross_modal_forensics import audit_cross_modal_bundle, audit_source_data_figure_roundtrip
from .exporter import (
    generate_change_report_csv,
    generate_python_mpl_snippet,
    generate_r_ggplot_snippet,
)
from .external_oracles import compile_layout_typst_adapter
from .image_forensics import audit_image_duplications
from .layout.compiler import TypographyConfig, compile_modular_scene
from .layout.exporter import render_scene_pdf, render_scene_svg
from .layout.gates import run_layout_gates
from .layout.parser import parse_uploaded_file
from .layout.specs import JOURNAL_SPECS, get_font_metrics_backend
from .manuscript_gatekeeper import audit_manuscript_bundle
from .manuscript_matcher import match_manuscript_palettes
from .palettes import get_palette, list_palettes
from .pdf_engine import export_recolored_pdf, parse_pdf_scene, render_preview_png
from .solver import SolveResult, evaluate_gates, solve_scene_colors, solve_scene_colors_v2_manifold
from .style_engine import STYLE_PROFILES, apply_style_to_solve_result, list_styles, sculpt_scene_style
from .svg_engine import export_recolored_svg, parse_svg_scene, render_svg_preview_png
from .table_compute import _safe_float, compute_statistical_table
from .table_gates import audit_source_free_published_table, run_table_gates
from .table_studio import export_styled_docx, export_styled_xlsx, parse_tabular_bytes

SERVER_INFO = {
    "name": "danqing_mcp",
    "version": "1.1.0",
}

APP_RESOURCE_URI = "ui://danqing/studio.html"
APP_MIME_TYPE = "text/html;profile=mcp-app"

APP_META_INLINE: dict[str, Any] = {
    "ui": {"resourceUri": APP_RESOURCE_URI},
}

APP_META_PANE: dict[str, Any] = {
    "ui": {"resourceUri": APP_RESOURCE_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Danqing Studio"},
            {"type": "global", "title": "Danqing Studio"},
        ]
    },
}

APP_META_ONLY: dict[str, Any] = {
    "ui": {"visibility": ["app"]},
}

# Small in-memory LRU cache for parsed scenes and original preview PNGs so
# interactive palette switching inside the MCP App responds instantly.
_SCENE_CACHE: OrderedDict[tuple[str, int, int], tuple[str, Any, str | None]] = OrderedDict()
_SCENE_CACHE_MAX = 6

_FEATURED_PALETTE_IDS = (
    "cns_harmony_lineage",
    "cns_nature_immunology_8",
    "cns_cell_atlas_10",
    "cns_clinical_survival_4",
    "npg",
    "okabe_ito",
    "tol_muted",
    "lancet",
    "nejm",
    "east_ru_celadon",
    "east_dunhuang_mineral",
    "cns_ramp_teal_navy_7",
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "danqing_open_studio",
        "title": "Danqing Studio",
        "description": (
            "Open the interactive Danqing Studio UI in the side pane or sidebar to inspect "
            "scientific PDF/SVG figures, run Gemini Manuscript Match, browse 3,434 verified "
            "palettes with live Before/After previews, and export lossless recolored figures + R/Python code."
        ),
        "_meta": APP_META_PANE,
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Optional path to a .pdf or .svg figure to load immediately.",
                },
                "palette_id": {
                    "type": "string",
                    "description": "Optional initial palette ID (default 'cns_harmony_lineage').",
                },
                "aesthetic_style": {
                    "type": "string",
                    "enum": list(STYLE_PROFILES.keys()),
                    "description": "Optional OKLCH aesthetic style profile.",
                },
                "preset": {
                    "type": "string",
                    "enum": [
                        "cns_clean",
                        "clinical",
                        "omics",
                        "museum",
                        "physics_materials",
                        "chemistry",
                        "earth_climate",
                        "cs_engineering",
                    ],
                    "description": "Optional Manuscript Match preset.",
                },
                "brief": {
                    "type": "string",
                    "description": "Optional journal or study brief for Manuscript Match.",
                },
                "page_index": {
                    "type": "integer",
                    "description": "Zero-based page index for multi-page PDFs (default 0).",
                    "default": 0,
                },
            },
        },
    },
    {
        "name": "danqing_inspect_figure",
        "description": (
            "Inspect a vector scientific figure (.pdf or .svg): list panels, discrete color groups, "
            "continuous colorbars, protected raw experimental images (Western blots, H&E, microscopy), "
            "and current deuteranopia/protanopia accessibility diagnostics."
        ),
        "_meta": APP_META_INLINE,
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Absolute or relative path to the input .pdf or .svg figure.",
                },
                "page_index": {
                    "type": "integer",
                    "description": "Zero-based page index for multi-page PDFs (default 0).",
                    "default": 0,
                },
                "audit_images": {
                    "type": "boolean",
                    "description": "If true, run P3-1 micrograph/blot duplication & partial-overlap forensics.",
                    "default": False,
                },
                "all_pages": {
                    "type": "boolean",
                    "description": "If true, audit embedded rasters across all pages of a multi-page PDF.",
                    "default": False,
                },
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "danqing_match_manuscript_palettes",
        "description": (
            "Recommend the 3 most comfortable, harmonious, reviewer-safe palettes for a figure or "
            "manuscript brief (e.g. 'Nature Medicine tumor immunology', 'NEJM clinical trial', "
            "'single-cell UMAP', or preset 'cns_clean' / 'clinical' / 'omics' / 'museum')."
        ),
        "_meta": APP_META_INLINE,
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Optional path to a .pdf or .svg figure to inspect group counts automatically.",
                },
                "brief": {
                    "type": "string",
                    "description": "Target journal, scientific field, or desired aesthetic mood.",
                    "default": "",
                },
                "preset": {
                    "type": "string",
                    "enum": [
                        "cns_clean",
                        "clinical",
                        "omics",
                        "museum",
                        "physics_materials",
                        "chemistry",
                        "earth_climate",
                        "cs_engineering",
                    ],
                    "description": "Optional one-click scholarly preset.",
                },
                "required_colors": {
                    "type": "integer",
                    "description": "Number of discrete groups if file_path is omitted (default 4).",
                    "default": 4,
                },
            },
        },
    },
    {
        "name": "danqing_recolor_figure",
        "description": (
            "Losslessly recolor a vector .pdf or .svg figure using one of Danqing's 3,434 verified palettes "
            "(with homologous paired sequential/diverging ramps) while guaranteeing bit-identical geometry, text, "
            "and raw experimental images (Western blots, H&E). Optionally writes reusable R (ggplot2) and Python (matplotlib) palette snippets."
        ),
        "_meta": APP_META_INLINE,
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {
                    "type": "string",
                    "description": "Path to the source .pdf or .svg file.",
                },
                "output_path": {
                    "type": "string",
                    "description": "Destination path for the recolored .pdf or .svg file.",
                },
                "palette_id": {
                    "type": "string",
                    "description": "Palette ID (e.g. 'cns_harmony_lineage', 'npg', 'okabe_ito', 'east_ru_celadon').",
                    "default": "cns_harmony_lineage",
                },
                "page_index": {
                    "type": "integer",
                    "description": "Zero-based page index for PDFs (default 0).",
                    "default": 0,
                },
                "cross_panel_rule": {
                    "type": "string",
                    "enum": ["same_name", "unique"],
                    "description": "'same_name' keeps matching labels identical across panels; 'unique' assigns every element a distinct color.",
                    "default": "same_name",
                },
                "vibrancy": {
                    "type": "string",
                    "enum": ["muted", "standard", "vivid"],
                    "default": "standard",
                },
                "aesthetic_style": {
                    "type": "string",
                    "enum": list(STYLE_PROFILES.keys()),
                    "description": (
                        "Optional post-palette OKLCH aesthetic style sculpting envelope "
                        "(e.g. 'aegean_blue_white', 'qingbai_porcelain', 'warm_terracotta', "
                        "'bauhaus_airy', 'ink_vermilion', 'vermeer_jewel', 'twilight_indigo', 'kyoto_moss')."
                    ),
                },
                "write_code_snippets": {
                    "type": "boolean",
                    "description": "If true, writes companion .R, .py, and .csv mapping files next to output_path.",
                    "default": True,
                },
                "write_certificate": {
                    "type": "boolean",
                    "description": "If true, writes a tamper-evident .cert.json Danqing Fidelity Certificate next to output_path.",
                    "default": True,
                },
                "preserve_exact_palette": {
                    "type": "boolean",
                    "description": "If true, preserves exact seed swatches without v2.0 5-axis APCA/grayscale manifold optimization.",
                    "default": False,
                },
                "allow_fluorescence_safe_lut": {
                    "type": "boolean",
                    "description": (
                        "If true, permits Rank-2 bijective RGB->RGB fluorescence LUT remapping "
                        "(Red+Green -> Magenta+Green) ONLY on verified 2-channel darkfield micrographs, "
                        "preserving brightfield/H&E/Western blots bit-identically."
                    ),
                    "default": False,
                },
            },
            "required": ["input_path", "output_path"],
        },
    },
    {
        "name": "danqing_compile_layout",
        "description": (
            "Compile multiple .pdf/.svg/.png/.tiff panels into a journal-compliant multi-panel figure "
            "(.pdf or .svg) verified against deterministic Layout Gates L0-L8 using TrueType FreeType metrics, "
            "with a tamper-evident Danqing Fidelity Certificate."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "panel_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ordered list of input panel files (.pdf, .svg, .png, .jpg, .tif).",
                },
                "output_path": {
                    "type": "string",
                    "description": "Destination .pdf or .svg composite figure path.",
                },
                "journal_id": {
                    "type": "string",
                    "enum": sorted(JOURNAL_SPECS.keys()),
                    "default": "nature_double",
                },
                "layout_mode": {
                    "type": "string",
                    "enum": ["auto_bento", "uniform_grid"],
                    "default": "auto_bento",
                },
                "backend": {
                    "type": "string",
                    "enum": ["pdf", "typst"],
                    "default": "pdf",
                },
                "write_certificate": {"type": "boolean", "default": True},
            },
            "required": ["panel_paths", "output_path"],
        },
    },
    {
        "name": "danqing_audit_layout",
        "description": "Audit panel files against a target journal specification (Gates L0-L8) without writing output.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "panel_paths": {"type": "array", "items": {"type": "string"}},
                "journal_id": {"type": "string", "enum": sorted(JOURNAL_SPECS.keys()), "default": "nature_double"},
            },
            "required": ["panel_paths"],
        },
    },
    {
        "name": "danqing_compile_table",
        "description": (
            "Deterministically compile a raw CSV/TSV/XLSX table into publication-ready summary statistics "
            "(subject_table1, replicate_collapse, or benchmark_ablation) gated by Conservation Gates T0-T5, "
            "exporting .xlsx, .docx, or .json with a Danqing Fidelity Certificate."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Path to raw .csv, .tsv, .txt, or .xlsx table."},
                "output_path": {"type": "string", "description": "Destination .xlsx, .docx, or .json file."},
                "mode": {
                    "type": "string",
                    "enum": ["subject_table1", "replicate_collapse", "benchmark_ablation"],
                    "default": "subject_table1",
                },
                "options": {"type": "object", "default": {}},
                "preset": {"type": "string", "default": "cns_three_line"},
                "lang": {"type": "string", "enum": ["en", "zh"], "default": "en"},
                "write_certificate": {"type": "boolean", "default": True},
            },
            "required": ["input_path", "output_path"],
        },
    },
    {
        "name": "danqing_audit_table",
        "description": "Audit a compiled or passthrough table against deterministic Conservation Gates T0-T5.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "raw_path": {"type": "string", "description": "Path to immutable raw CSV/TSV/XLSX source table."},
                "compiled_headers": {"type": "array", "items": {"type": "string"}},
                "compiled_body": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                "spanners": {"type": "array", "items": {"type": "object"}, "default": []},
                "recompute_checks": {"type": "object", "default": {}},
                "mode": {"type": "string", "default": "passthrough"},
            },
            "required": ["raw_path", "compiled_headers", "compiled_body"],
        },
    },
    {
        "name": "danqing_verify_certificate",
        "description": "Cryptographically and deterministically verify a Danqing Fidelity Certificate (*.cert.json).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "certificate_path": {"type": "string", "description": "Path to *.cert.json file."},
                "check_files": {"type": "boolean", "default": True},
            },
            "required": ["certificate_path"],
        },
    },
    {
        "name": "danqing_list_styles",
        "description": (
            "List Danqing's palette-independent OKLCH aesthetic style sculpting profiles "
            "(applied optionally after palette selection to harmonize discrete groups and continuous scales)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "danqing_list_palettes",
        "description": "Search and filter Danqing's 3,434 verified palettes (including homologous paired gradient stops) by collection, minimum colors, or color-blind safety.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "collection": {
                    "type": "string",
                    "enum": ["accessible", "journal", "museum", "eastern", "many", "continuous", "convention"],
                },
                "query": {"type": "string", "default": ""},
                "colorblind_safe_only": {"type": "boolean", "default": False},
                "min_colors": {"type": "integer", "default": 1},
                "limit": {"type": "integer", "default": 20},
            },
        },
    },
    # App-only tools (hidden from the model; called directly by the MCP App UI)
    {
        "name": "danqing_app_preview",
        "description": "Render compact Before/After PNG previews, swatch mappings, and R/Python snippets for the Danqing MCP App.",
        "_meta": APP_META_ONLY,
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "palette_id": {"type": "string", "default": "cns_harmony_lineage"},
                "aesthetic_style": {"type": "string"},
                "vibrancy": {"type": "string", "enum": ["muted", "standard", "vivid"], "default": "standard"},
                "cross_panel_rule": {"type": "string", "enum": ["same_name", "unique"], "default": "same_name"},
                "page_index": {"type": "integer", "default": 0},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "danqing_app_export",
        "description": "Export a losslessly recolored PDF/SVG figure and optional R/Python snippets from the Danqing MCP App.",
        "_meta": APP_META_ONLY,
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string"},
                "output_path": {"type": "string"},
                "palette_id": {"type": "string", "default": "cns_harmony_lineage"},
                "aesthetic_style": {"type": "string"},
                "vibrancy": {"type": "string", "enum": ["muted", "standard", "vivid"], "default": "standard"},
                "cross_panel_rule": {"type": "string", "enum": ["same_name", "unique"], "default": "same_name"},
                "page_index": {"type": "integer", "default": 0},
                "write_code_snippets": {"type": "boolean", "default": True},
            },
            "required": ["input_path", "output_path"],
        },
    },
    {
        "name": "danqing_audit_cross_modal",
        "description": (
            "Run Cross-Modal Figure-Table-Text Forensics (CM1 group count consistency, CM2 numeric scale "
            "concordance via vector Y-axis tick regression, and CM3 sample-size/p-value checks) on a paired figure and table."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "figure_path": {"type": "string", "description": "Path to vector .pdf or .svg figure."},
                "table_path": {"type": "string", "description": "Path to .csv, .tsv, or .xlsx published table."},
                "caption_text": {"type": "string", "default": ""},
                "page_index": {"type": "integer", "default": 0},
                "source_data_mode": {"type": "boolean", "default": False},
                "all_pages": {"type": "boolean", "default": False},
            },
            "required": ["figure_path", "table_path"],
        },
    },
    {
        "name": "danqing_audit_manuscript",
        "description": (
            "Run the Universal Manuscript Gatekeeper (Passes M1-M5: cross-figure semantic homology, Stage-2 "
            "LaTeX typography collapse check, per-figure G0/G6/APCA/5-axis fiber verification, all-table GRIM/"
            "Analytic-GRIMMER/Bhatia-Davis/statcheck forensics, and CM1-CM3 triangulation) on a manuscript directory or .zip/.tar.gz archive."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_path": {"type": "string", "description": "Path to manuscript directory, .zip, or .tar.gz."},
                "output_dir": {"type": "string", "description": "Optional directory for HTML referee report, TeX patch, and Manuscript Passport."},
                "palette_id": {"type": "string", "default": "cns_harmony_lineage"},
                "allow_fluorescence_lut": {"type": "boolean", "default": False},
            },
            "required": ["target_path"],
        },
    },
    {
        "name": "danqing_compile_manuscript",
        "description": (
            "Audit AND losslessly compile all figures in a manuscript directory or .zip/.tar.gz archive across "
            "Passes M1-M5 with cross-figure joint palette & 5-axis fiber consistency, emitting HTML referee report, "
            "LaTeX fix patch, compiled PDF/SVG figures, and a Manuscript Passport certificate."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_path": {"type": "string", "description": "Path to manuscript directory, .zip, or .tar.gz."},
                "output_dir": {"type": "string", "description": "Optional output directory."},
                "palette_id": {"type": "string", "default": "cns_harmony_lineage"},
                "allow_fluorescence_lut": {"type": "boolean", "default": False},
            },
            "required": ["target_path"],
        },
    },
    {
        "name": "danqing_recipes",
        "description": (
            "List, validate, or recommend Danqing's 29 verified upstream CNS publication plotting recipes "
            "from tabular data columns (CSV/TSV/XLSX/Parquet) or biological intent."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "recommend", "validate"], "default": "list"},
                "data_path": {"type": "string", "description": "Optional CSV/TSV/XLSX/Parquet path for action='recommend'."},
                "intent": {"type": "string", "default": ""},
                "category": {"type": "string", "default": ""},
                "mode": {"type": "string", "enum": ["paper", "ppt"], "default": "paper"},
                "top_k": {"type": "integer", "default": 6},
            },
        },
    },
    {
        "name": "danqing_plot",
        "description": (
            "Render a publication-grade vector figure (PDF, SVG, 300 DPI PNG, .meta.json, and SHA-256 .canvas.json) "
            "directly from CSV, TSV, XLSX, or Parquet using Danqing's 29 upstream CNS recipes, with optional Stage-2 recolor."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "data_path": {"type": "string", "description": "Input CSV, TSV, XLSX, or Parquet file path."},
                "out_prefix": {"type": "string", "description": "Output prefix path (without extension)."},
                "recipe_id": {"type": "string", "default": "auto"},
                "mode": {"type": "string", "enum": ["paper", "ppt"], "default": "paper"},
                "profile": {"type": "string", "enum": ["nature", "cell", "replicate", "semantic"], "default": "nature"},
                "palette_id": {"type": "string", "default": ""},
                "column_mapping": {"type": "object", "default": {}},
                "title": {"type": "string", "default": ""},
                "panel_tag": {"type": "string", "default": ""},
                "transparent": {"type": "boolean", "default": False},
                "auto_adapt": {"type": "boolean", "default": True},
            },
            "required": ["data_path", "out_prefix"],
        },
    },
    {
        "name": "danqing_audit_visual",
        "description": (
            "Run Danqing v3.0 visual hygiene, AST plotting audit (.py/.R), raster margin/luminance check, "
            "and optional 100%% PNG .canvas.json SHA-256 provenance verification."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "scripts": {"type": "array", "items": {"type": "string"}, "default": []},
                "images": {"type": "array", "items": {"type": "string"}, "default": []},
                "figures_dir": {"type": "string", "default": ""},
                "target_width_in": {"type": "number", "default": 9.2},
                "deliverable_profile": {"type": "string", "default": ""},
            },
        },
    },
    {
        "name": "danqing_verify_bundle",
        "description": (
            "Verify that every PNG figure in a figures directory has a valid, untampered Danqing .canvas.json "
            "whose output_sha256 matches the exact PNG bytes on disk (blocks PIL.paste spoofing and unverified plots)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "figures_dir": {"type": "string", "description": "Directory containing rendered PNG figures and .canvas.json manifests."},
                "require_all": {"type": "boolean", "default": True},
            },
            "required": ["figures_dir"],
        },
    },
]


def _load_dotenv_gemini_key() -> str:
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    home_env = Path.home() / ".env"
    if home_env.is_file():
        try:
            for line in home_env.read_text("utf-8").splitlines():
                s = line.strip()
                if s.startswith("GEMINI_API_KEY="):
                    return s.split("=", 1)[1].strip().strip("\"'")
        except OSError:
            pass
    return ""


def _parse_any_scene(path: Path, page_index: int = 0) -> tuple[str, Any]:
    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    cache_key = (str(resolved), stat.st_mtime_ns, int(page_index))
    cached = _SCENE_CACHE.get(cache_key)
    if cached is not None:
        _SCENE_CACHE.move_to_end(cache_key)
        return cached[0], cached[1]

    raw = resolved.read_bytes()
    ext = resolved.suffix.lower()
    if ext == ".pdf":
        kind, scene = "pdf", parse_pdf_scene(raw, resolved.name, "mcp_fig", page_index=page_index)
    elif ext == ".svg":
        kind, scene = "svg", parse_svg_scene(raw, resolved.name, "mcp_fig")
    else:
        raise ValueError(f"Unsupported format {ext!r}; expected .pdf or .svg")

    _SCENE_CACHE[cache_key] = (kind, scene, None)
    while len(_SCENE_CACHE) > _SCENE_CACHE_MAX:
        _SCENE_CACHE.popitem(last=False)
    return kind, scene


def _png_bytes_to_compact_data_uri(png_bytes: bytes, max_width: int = 880) -> str:
    im = Image.open(io.BytesIO(png_bytes))
    if im.width > max_width:
        ratio = max_width / float(im.width)
        new_h = max(1, int(round(im.height * ratio)))
        im = im.resize((max_width, new_h), Image.Resampling.LANCZOS)
    if im.mode not in ("RGB", "RGBA"):
        im = im.convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _render_scene_data_uri(
    kind: str,
    scene: Any,
    group_hex: dict[str, str],
    scale_stops: dict[str, list[str]],
    max_width: int = 880,
    group_dash_map: dict[str, str] | None = None,
    group_pattern_map: dict[str, str] | None = None,
) -> str:
    if kind == "pdf":
        png_bytes = render_preview_png(
            scene,
            group_hex,
            scale_stops,
            group_dash_map=group_dash_map,
            group_pattern_map=group_pattern_map,
        )
    else:
        png_bytes = render_svg_preview_png(
            scene,
            group_hex,
            scale_stops,
            group_dash_map=group_dash_map,
            group_pattern_map=group_pattern_map,
        )
    return _png_bytes_to_compact_data_uri(png_bytes, max_width=max_width)


def _solve_for_scene(
    scene: Any,
    pal_id: str,
    aesthetic_style: str | None,
    rule: str,
    vib: str,
    use_v2_manifold_milp: bool = False,
) -> SolveResult:
    if pal_id.lower() in ("", "original", "none"):
        if aesthetic_style:
            sc_res = sculpt_scene_style(scene, aesthetic_style, collision_scope=rule)  # type: ignore[arg-type]
            return SolveResult(
                palette_id="original",
                collision_scope=rule,  # type: ignore[arg-type]
                vibrancy=vib,  # type: ignore[arg-type]
                entity_hex=sc_res.entity_hex,
                group_hex=sc_res.group_hex,
                scale_stops=sc_res.scale_stops,
                entity_swatches={},
                inspector_swatches={},
                diagnostics=sc_res.diagnostics,
            )
        orig_ent = {eid: ent.original_hex for eid, ent in scene.entities.items()}
        orig_grp = {gid: cg.original_hex for gid, cg in scene.color_groups.items()}
        orig_sc = {sid: list(cs.original_stops_hex) for sid, cs in scene.continuous_scales.items()}
        return SolveResult(
            palette_id="original",
            collision_scope=rule,  # type: ignore[arg-type]
            vibrancy=vib,  # type: ignore[arg-type]
            entity_hex=orig_ent,
            group_hex=orig_grp,
            scale_stops=orig_sc,
            entity_swatches={},
            inspector_swatches={},
            diagnostics=evaluate_gates(scene.entities, orig_ent, rule, color_groups=getattr(scene, "color_groups", None)),  # type: ignore[arg-type]
        )

    if use_v2_manifold_milp and not aesthetic_style:
        return solve_scene_colors_v2_manifold(
            scene,
            style_id=pal_id,
            collision_scope=rule,  # type: ignore[arg-type]
        )

    solved = solve_scene_colors(
        scene.entities,
        scene.continuous_scales,
        scene.evidence_regions,
        style_id=pal_id,
        collision_scope=rule,  # type: ignore[arg-type]
        vibrancy=vib,  # type: ignore[arg-type]
    )
    if aesthetic_style:
        solved = apply_style_to_solve_result(scene, solved, aesthetic_style)
    return solved


def _serialize_palette_summary(p: Any) -> dict[str, Any]:
    return {
        "id": p.id,
        "name_en": p.name_en,
        "name_zh": p.name_zh,
        "collection": p.collection,
        "kind": p.kind,
        "colors": list(p.colors[:8]),
        "partners": {
            "sequential": p.partner_sequential,
            "diverging": p.partner_diverging,
            "paired_sequential_stops": list(p.paired_sequential_stops),
            "paired_diverging_stops": list(p.paired_diverging_stops),
        },
        "colorblind_safe": bool(p.qc.get("colorblind_safe")),
    }


def _featured_palettes() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for pid in _FEATURED_PALETTE_IDS:
        try:
            out.append(_serialize_palette_summary(get_palette(pid)))
        except KeyError:
            continue
    return out


def _inspect_figure_dict(
    path: Path,
    page_index: int = 0,
    *,
    audit_images: bool = False,
    all_pages: bool = False,
) -> dict[str, Any]:
    p = path.expanduser().resolve()
    ext = p.suffix.lower()
    if ext not in (".pdf", ".svg") and audit_images:
        img_aud = audit_image_duplications(p, page_index=-1 if all_pages else page_index)
        return {
            "file_path": str(p),
            "filename": p.name,
            "kind": ext.lstrip(".") or "raster",
            "page_index": page_index,
            "panels": [],
            "element_count": 0,
            "elements": [],
            "continuous_scale_count": 0,
            "protected_raw_image_count": img_aud["rasters_scanned"],
            "diagnostics": {
                "colorblind_deutan_safe": True,
                "colorblind_protan_safe": True,
                "colorblind_tritan_safe": True,
                "colorblind_3cvd_safe": True,
                "min_de2000_deutan": 99.0,
                "min_de2000_protan": 99.0,
                "min_de2000_tritan": 99.0,
            },
            "image_forensics": img_aud,
        }

    eff_page = 0 if page_index < 0 else page_index
    kind, scene = _parse_any_scene(p, eff_page)
    orig_map = {eid: ent.original_hex for eid, ent in scene.entities.items()}
    gates = evaluate_gates(scene.entities, orig_map, "panel_scoped")
    out: dict[str, Any] = {
        "file_path": str(p),
        "filename": p.name,
        "kind": kind,
        "page_index": eff_page,
        "panels": [pb.panel_id for pb in scene.panels],
        "element_count": len(scene.entities),
        "elements": [
            {
                "entity_id": ent.entity_id,
                "label": ent.label,
                "original_hex": ent.original_hex,
                "panels": list(ent.panels),
            }
            for ent in scene.entities.values()
        ],
        "continuous_scale_count": len(scene.continuous_scales),
        "protected_raw_image_count": len(scene.evidence_regions),
        "diagnostics": {
            "colorblind_deutan_safe": bool(gates.get("colorblind_deutan_safe", True)),
            "colorblind_protan_safe": bool(gates.get("colorblind_protan_safe", True)),
            "colorblind_tritan_safe": bool(gates.get("colorblind_tritan_safe", True)),
            "colorblind_3cvd_safe": bool(gates.get("colorblind_3cvd_safe", True)),
            "min_de2000_deutan": round(float(gates.get("min_de2000_deutan", 99.0)), 2),
            "min_de2000_protan": round(float(gates.get("min_de2000_protan", 99.0)), 2),
            "min_de2000_tritan": round(float(gates.get("min_de2000_tritan", 99.0)), 2),
        },
    }
    if audit_images:
        img_page = -1 if (all_pages or page_index < 0) else page_index
        out["image_forensics"] = audit_image_duplications(p, page_index=img_page)
    return out


def _computed_table_to_export_payload(
    comp_res: dict[str, Any],
    raw_grid: list[list[str]],
    *,
    filename_stem: str,
    preset: str = "cns_three_line",
) -> dict[str, Any]:
    snap = comp_res["snapshot"]
    struct = comp_res["structure"]
    grid = snap["grid"]
    hdr_labels = [str(c) for c in grid[0]] if grid else []
    body_rows = grid[1:] if len(grid) > 1 else []
    indents = struct.get("rowIndents") or {}

    best_coords: set[tuple[int, int]] = set()
    hi = struct.get("highlightCells") or {}
    for item in hi.get("best") or []:
        best_coords.add((int(item["row"]), int(item["col"])))

    headers_spec = []
    for c_i, lbl in enumerate(hdr_labels):
        headers_spec.append(
            {
                "label": lbl,
                "align": "left" if c_i == 0 else "right",
            }
        )

    spanners_out: list[dict[str, Any]] = []
    for sp in struct.get("spanners") or []:
        cids = sp.get("columnIds") or []
        cols = [int(cid[1:]) for cid in cids if str(cid).startswith("c") and str(cid)[1:].isdigit()]
        if cols:
            spanners_out.append(
                {
                    "label": str(sp.get("label") or ""),
                    "start_col": min(cols),
                    "end_col": max(cols),
                }
            )

    rows_out: list[list[dict[str, Any]]] = []
    for r_i, row in enumerate(body_rows):
        ind_lvl = int(indents.get(str(r_i), 0))
        cells: list[dict[str, Any]] = []
        for c_i, cell_val in enumerate(row):
            txt = str(cell_val)
            raw_num = None if c_i == 0 else _safe_float(txt, False)
            if raw_num is not None and (txt.endswith("%") or txt.startswith(("+", "<", ">"))):
                raw_num = None
            cells.append(
                {
                    "text": txt,
                    "raw_number": raw_num,
                    "bold": (r_i, c_i) in best_coords,
                    "align": "left" if c_i == 0 else "right",
                    "indent": ind_lvl if c_i == 0 else 0,
                }
            )
        rows_out.append(cells)

    raw_sheet = (
        {"headers": [str(h) for h in raw_grid[0]], "rows": raw_grid[1:]}
        if len(raw_grid) >= 2
        else None
    )
    return {
        "filename_stem": filename_stem,
        "title": str(struct.get("title") or "Table 1"),
        "subtitle": str(struct.get("subtitle") or ""),
        "preset": preset,
        "spanners": spanners_out,
        "headers": headers_spec,
        "blocks": [{"part_name": "", "rows": rows_out}],
        "footnotes": [
            {"symbol": str(fn.get("symbol") or ""), "text": str(fn.get("text") or "")}
            for fn in (struct.get("footnotes") or [])
        ],
        "raw_data_sheet": raw_sheet,
    }


def _load_app_html() -> str:
    override = os.environ.get("DANQING_APP_HTML", "").strip()
    if override:
        p = Path(override).expanduser().resolve()
        if p.is_file():
            return p.read_text("utf-8")
    bundled = Path(__file__).resolve().parent / "mcp_app" / "studio.html"
    if bundled.is_file():
        return bundled.read_text("utf-8")
    raise FileNotFoundError(
        f"Danqing MCP App bundle not found at {bundled}. Run `cd web/mcp-app && pnpm build`."
    )


def execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "danqing_open_studio":
        fp = str(args.get("file_path") or "").strip()
        pal_id = str(args.get("palette_id") or "cns_harmony_lineage").strip()
        aesthetic_style = str(args.get("aesthetic_style") or "").strip().lower() or None
        preset = args.get("preset")
        brief = str(args.get("brief") or "").strip()
        page_index = int(args.get("page_index", 0))

        payload: dict[str, Any] = {
            "view": "studio",
            "file_path": "",
            "palette_id": pal_id,
            "aesthetic_style": aesthetic_style,
            "preset": preset,
            "brief": brief,
            "page_index": page_index,
            "featured_palettes": _featured_palettes(),
            "styles": [s.to_api_dict() for s in list_styles()],
        }
        if fp:
            inspected = _inspect_figure_dict(Path(fp), page_index=page_index)
            payload["file_path"] = inspected["file_path"]
            payload["figure"] = inspected
        return payload

    if name == "danqing_inspect_figure":
        p = Path(str(args["file_path"])).expanduser().resolve()
        res = _inspect_figure_dict(
            p,
            int(args.get("page_index", 0)),
            audit_images=bool(args.get("audit_images", False)),
            all_pages=bool(args.get("all_pages", False)),
        )
        res["view"] = "inspect"
        return res

    if name == "danqing_match_manuscript_palettes":
        req_k = int(args.get("required_colors", 4))
        has_cont = False
        has_div = False
        labels: list[str] = []
        fp = str(args.get("file_path") or "").strip()
        resolved_fp = ""
        if fp:
            p = Path(fp).expanduser().resolve()
            resolved_fp = str(p)
            _, scene = _parse_any_scene(p, 0)
            req_k = max(1, sum(1 for e in scene.entities.values() if e.tier != "background"))
            has_cont = len(scene.continuous_scales) > 0
            has_div = any(s.kind == "continuous_diverging" for s in scene.continuous_scales.values())
            labels = [e.label for e in scene.entities.values()]
        res = match_manuscript_palettes(
            required_k=req_k,
            has_continuous=has_cont,
            has_diverging=has_div,
            element_labels=labels,
            preset=args.get("preset"),
            brief=str(args.get("brief", "")),
            gemini_api_key=_load_dotenv_gemini_key(),
        )
        enriched = []
        for rec in res["recommendations"]:
            pal = get_palette(rec["palette_id"])
            enriched.append(
                {
                    "palette_id": pal.id,
                    "name_en": pal.name_en,
                    "name_zh": pal.name_zh,
                    "collection": pal.collection,
                    "colors": list(pal.colors[:10]),
                    "partners": {
                        "sequential": pal.partner_sequential,
                        "diverging": pal.partner_diverging,
                        "paired_sequential_stops": list(pal.paired_sequential_stops),
                        "paired_diverging_stops": list(pal.paired_diverging_stops),
                    },
                    "colorblind_safe": bool(pal.qc.get("colorblind_safe")),
                    "reason": rec["reason"],
                }
            )
        return {
            "view": "match",
            "file_path": resolved_fp,
            "preset": args.get("preset"),
            "brief": str(args.get("brief", "")),
            "engine": res["engine"],
            "recommendations": enriched,
        }

    if name in ("danqing_recolor_figure", "danqing_app_export"):
        in_p = Path(str(args["input_path"])).expanduser().resolve()
        out_p = Path(str(args["output_path"])).expanduser().resolve()
        pal_id = str(args.get("palette_id", "cns_harmony_lineage")).strip()
        aesthetic_style = str(args.get("aesthetic_style") or "").strip().lower() or None
        rule = "global_strict" if args.get("cross_panel_rule") == "unique" else "panel_scoped"
        vib = str(args.get("vibrancy", "standard"))
        page_index = int(args.get("page_index", 0))
        kind, scene = _parse_any_scene(in_p, page_index)
        preserve_exact = bool(args.get("preserve_exact_palette", False))
        use_v2 = bool(args.get("use_v2_manifold_milp", not preserve_exact))
        solved = _solve_for_scene(scene, pal_id, aesthetic_style, rule, vib, use_v2_manifold_milp=use_v2)

        out_p.parent.mkdir(parents=True, exist_ok=True)
        allow_fl = bool(args.get("allow_fluorescence_safe_lut", False))
        if kind == "pdf":
            out_bytes, audit = export_recolored_pdf(
                scene,
                solved.group_hex,
                solved.scale_stops,
                verify=True,
                group_dash_map=solved.group_dash_map,
                group_pattern_map=solved.group_pattern_map,
                allow_fluorescence_safe_lut=allow_fl,
            )
        else:
            out_bytes, audit = export_recolored_svg(
                scene,
                solved.group_hex,
                solved.scale_stops,
                group_dash_map=solved.group_dash_map,
                group_pattern_map=solved.group_pattern_map,
            )
        out_p.write_bytes(out_bytes)

        snip_tag = f"{pal_id}+{aesthetic_style}" if aesthetic_style else pal_id
        written_files = [str(out_p)]
        if args.get("write_code_snippets", True):
            r_path = out_p.with_suffix(".palette.R")
            py_path = out_p.with_suffix(".palette.py")
            csv_path = out_p.with_suffix(".changes.csv")
            r_path.write_text(
                generate_r_ggplot_snippet(
                    snip_tag,
                    scene.entities,
                    solved.entity_hex,
                    scene.continuous_scales,
                    solved.scale_stops,
                ),
                "utf-8",
            )
            py_path.write_text(
                generate_python_mpl_snippet(
                    snip_tag,
                    scene.entities,
                    solved.entity_hex,
                    scene.continuous_scales,
                    solved.scale_stops,
                ),
                "utf-8",
            )
            csv_path.write_text(generate_change_report_csv(scene.entities, solved.entity_hex), "utf-8")
            written_files.extend([str(r_path), str(py_path), str(csv_path)])

        diag = solved.diagnostics or evaluate_gates(scene.entities, solved.entity_hex, rule)
        g0_ok = bool(audit.get("g0_evidence_bit_identical", True))
        g6_ok = bool(audit.get("g6_geometry_identical", True))
        fig_gates = {
            "G0_raw_evidence_shield": {"passed": g0_ok},
            "G6_geometry_text_identical": {"passed": g6_ok},
        }
        cert = build_fidelity_certificate(
            "figure_recolor",
            inputs=[{"role": "source_figure", "path": str(in_p)}],
            outputs=[{"role": "recolored_figure", "path": str(out_p)}],
            gates=fig_gates,
            diagnostics={
                "palette_id": pal_id,
                "aesthetic_style": aesthetic_style,
                "min_de2000_normal": diag.get("min_de2000_normal"),
                "min_de2000_deutan": diag.get("min_de2000_deutan"),
                "min_de2000_protan": diag.get("min_de2000_protan"),
                "min_de2000_tritan": diag.get("min_de2000_tritan"),
                "min_de2000_grayscale": diag.get("min_de2000_grayscale"),
                "visual_comfort_index": diag.get("visual_comfort_index"),
                "protected_raw_image_count": len(scene.evidence_regions),
            },
            danqing_version=SERVER_INFO["version"],
            base_dir=out_p.parent,
        )
        cert_path_str = ""
        if name == "danqing_recolor_figure" and args.get("write_certificate", True):
            cert_p = Path(f"{out_p}.cert.json")
            cert_p.write_text(json.dumps(cert, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            cert_path_str = str(cert_p)
            written_files.append(cert_path_str)

        return {
            "view": "recolor",
            "file_path": str(in_p),
            "output_path": str(out_p),
            "certificate_path": cert_path_str,
            "palette_id": pal_id,
            "aesthetic_style": aesthetic_style,
            "written_files": written_files,
            "integrity_audit": {
                "geometry_and_text_identical": g6_ok,
                "raw_experimental_images_identical": g0_ok,
            },
            "fidelity_certificate": cert,
        }

    if name == "danqing_app_preview":
        in_p = Path(str(args["file_path"])).expanduser().resolve()
        pal_id = str(args.get("palette_id") or "cns_harmony_lineage").strip()
        aesthetic_style = str(args.get("aesthetic_style") or "").strip().lower() or None
        rule = "global_strict" if args.get("cross_panel_rule") == "unique" else "panel_scoped"
        vib = str(args.get("vibrancy", "standard"))
        page_index = int(args.get("page_index", 0))

        kind, scene = _parse_any_scene(in_p, page_index)
        stat = in_p.stat()
        cache_key = (str(in_p), stat.st_mtime_ns, page_index)
        cached = _SCENE_CACHE.get(cache_key)
        orig_uri = cached[2] if cached is not None else None
        if orig_uri is None:
            orig_grp = {gid: cg.original_hex for gid, cg in scene.color_groups.items()}
            orig_sc = {sid: list(cs.original_stops_hex) for sid, cs in scene.continuous_scales.items()}
            orig_uri = _render_scene_data_uri(kind, scene, orig_grp, orig_sc, max_width=880)
            _SCENE_CACHE[cache_key] = (kind, scene, orig_uri)

        preserve_exact = bool(args.get("preserve_exact_palette", False))
        use_v2 = bool(args.get("use_v2_manifold_milp", not preserve_exact))
        solved = _solve_for_scene(scene, pal_id, aesthetic_style, rule, vib, use_v2_manifold_milp=use_v2)
        recolored_uri = _render_scene_data_uri(
            kind,
            scene,
            solved.group_hex,
            solved.scale_stops,
            max_width=880,
            group_dash_map=solved.group_dash_map,
            group_pattern_map=solved.group_pattern_map,
        )

        orig_ent = {eid: ent.original_hex for eid, ent in scene.entities.items()}
        orig_gates = evaluate_gates(scene.entities, orig_ent, rule)
        new_gates = solved.diagnostics or evaluate_gates(scene.entities, solved.entity_hex, rule)

        pal_name = pal_id
        if pal_id.lower() not in ("", "original", "none"):
            try:
                pal_obj = get_palette(pal_id)
                pal_name = f"{pal_obj.name_en} ({pal_obj.name_zh})" if pal_obj.name_zh else pal_obj.name_en
            except KeyError:
                pal_name = pal_id

        snip_tag = f"{pal_id}+{aesthetic_style}" if aesthetic_style else pal_id
        r_snip = generate_r_ggplot_snippet(
            snip_tag, scene.entities, solved.entity_hex, scene.continuous_scales, solved.scale_stops
        )
        py_snip = generate_python_mpl_snippet(
            snip_tag, scene.entities, solved.entity_hex, scene.continuous_scales, solved.scale_stops
        )

        return {
            "file_path": str(in_p),
            "filename": in_p.name,
            "kind": kind,
            "page_index": page_index,
            "palette_id": pal_id,
            "palette_name": pal_name,
            "aesthetic_style": aesthetic_style,
            "vibrancy": vib,
            "cross_panel_rule": "unique" if rule == "global_strict" else "same_name",
            "panels": [pb.panel_id for pb in scene.panels],
            "continuous_scale_count": len(scene.continuous_scales),
            "protected_raw_image_count": len(scene.evidence_regions),
            "diagnostics": {
                "colorblind_deutan_safe": bool(new_gates.get("colorblind_deutan_safe", True)),
                "colorblind_protan_safe": bool(new_gates.get("colorblind_protan_safe", True)),
                "colorblind_tritan_safe": bool(new_gates.get("colorblind_tritan_safe", True)),
                "colorblind_3cvd_safe": bool(new_gates.get("colorblind_3cvd_safe", True)),
                "min_de2000_deutan": round(float(new_gates.get("min_de2000_deutan", 99.0)), 2),
                "min_de2000_protan": round(float(new_gates.get("min_de2000_protan", 99.0)), 2),
                "min_de2000_tritan": round(float(new_gates.get("min_de2000_tritan", 99.0)), 2),
                "orig_min_de2000_deutan": round(float(orig_gates.get("min_de2000_deutan", 99.0)), 2),
            },
            "swatches": [
                {
                    "entity_id": ent.entity_id,
                    "label": ent.label,
                    "original_hex": ent.original_hex,
                    "new_hex": solved.entity_hex.get(ent.entity_id, ent.original_hex),
                    "panels": list(ent.panels),
                }
                for ent in scene.entities.values()
            ],
            "original_preview_uri": orig_uri,
            "recolored_preview_uri": recolored_uri,
            "snippets": {
                "r_ggplot": r_snip,
                "py_matplotlib": py_snip,
            },
        }

    if name in ("danqing_compile_layout", "danqing_audit_layout"):
        raw_paths = [Path(str(p)).expanduser().resolve() for p in args.get("panel_paths") or []]
        if not raw_paths:
            raise ValueError("panel_paths must contain at least one panel path")
        journal_id = str(args.get("journal_id") or "nature_double")
        layout_mode = str(args.get("layout_mode") or "auto_bento")
        panels = []
        for idx, pp in enumerate(raw_paths):
            panels.append(parse_uploaded_file(pp.name, pp.read_bytes(), f"panel_{idx + 1}"))
        cfg = TypographyConfig(journal_id=journal_id, layout_mode=layout_mode)
        compiled_scene = compile_modular_scene(panels, cfg)
        gates_res = run_layout_gates(compiled_scene, panels)

        if name == "danqing_audit_layout":
            return {
                "view": "layout_audit",
                "journal_id": journal_id,
                "panel_count": len(panels),
                "font_metrics_backend": get_font_metrics_backend(),
                "layout_gates": gates_res,
            }

        out_p = Path(str(args["output_path"])).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        backend = str(args.get("backend") or "pdf").lower()
        typst_info: dict[str, Any] | None = None
        if backend == "typst":
            typst_info = compile_layout_typst_adapter(compiled_scene, out_p, panel_paths=raw_paths)
            cert_out_target = out_p if typst_info.get("compiled") else Path(typst_info["typ_preview_path"])
            written_files = [str(cert_out_target)]
            if typst_info.get("compiled") and typst_info["typ_preview_path"] != str(out_p):
                written_files.append(str(typst_info["typ_preview_path"]))
            cert_outputs = [{"role": "compiled_layout" if typst_info.get("compiled") else "typst_source", "path": str(cert_out_target)}]
        else:
            if out_p.suffix.lower() == ".svg":
                out_p.write_text(render_scene_svg(compiled_scene), encoding="utf-8")
            else:
                out_p.write_bytes(render_scene_pdf(compiled_scene))
            written_files = [str(out_p)]
            cert_outputs = [{"role": "compiled_layout", "path": str(out_p)}]

        gate_map = {
            f"{g['id']}_{g['name'].replace(' ', '_')}": {"passed": bool(g["passed"]), "metric": g["metric"]}
            for g in gates_res.get("gates") or []
        }
        cert = build_fidelity_certificate(
            "layout_compose",
            inputs=[{"role": f"panel_{i + 1}", "path": str(pp)} for i, pp in enumerate(raw_paths)],
            outputs=cert_outputs,
            gates=gate_map,
            diagnostics={
                "journal_id": journal_id,
                "layout_mode": layout_mode,
                "backend": backend,
                "font_metrics_backend": get_font_metrics_backend(),
                "width_mm": compiled_scene.width_mm,
                "height_mm": compiled_scene.height_mm,
                "all_passed": gates_res["all_passed"],
            },
            danqing_version=SERVER_INFO["version"],
            base_dir=out_p.parent,
        )
        cert_path_str = ""
        if args.get("write_certificate", True):
            cert_p = Path(f"{out_p}.cert.json")
            cert_p.write_text(json.dumps(cert, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            cert_path_str = str(cert_p)
            written_files.append(cert_path_str)

        res_payload: dict[str, Any] = {
            "view": "layout_compile",
            "journal_id": journal_id,
            "backend": backend,
            "output_path": str(out_p),
            "certificate_path": cert_path_str,
            "written_files": written_files,
            "font_metrics_backend": get_font_metrics_backend(),
            "layout_gates": gates_res,
            "fidelity_certificate": cert,
        }
        if typst_info is not None:
            res_payload["typst_adapter"] = typst_info
        return res_payload

    if name == "danqing_compile_table":
        in_p = Path(str(args["input_path"])).expanduser().resolve()
        out_p = Path(str(args["output_path"])).expanduser().resolve()
        mode = str(args.get("mode") or "subject_table1")
        options = dict(args.get("options") or {})
        preset = str(args.get("preset") or "cns_three_line")
        lang = str(args.get("lang") or "en")

        snap = parse_tabular_bytes(in_p.read_bytes(), filename=in_p.name)
        sugg = snap.suggestions
        h_rows = tuple(sugg.get("header_rows") or [0, 0])
        b_range = tuple(sugg.get("body_range") or [1, max(1, len(snap.grid) - 1)])
        comp = compute_statistical_table(
            snap.grid,
            header_rows=(int(h_rows[0]), int(h_rows[1])),
            body_range=(int(b_range[0]), int(b_range[1])),
            decimal_comma=bool(sugg.get("decimal_comma", False)),
            source_meta=snap.source,
            mode=mode,  # type: ignore[arg-type]
            options=options,
            lang="zh" if lang == "zh" else "en",
        )
        out_p.parent.mkdir(parents=True, exist_ok=True)
        exp_payload = _computed_table_to_export_payload(
            comp, snap.grid, filename_stem=out_p.stem, preset=preset
        )
        ext = out_p.suffix.lower()
        if ext == ".docx":
            out_p.write_bytes(export_styled_docx(exp_payload))
        elif ext == ".json":
            out_p.write_text(json.dumps(comp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        else:
            out_p.write_bytes(export_styled_xlsx(exp_payload))

        tg = comp["table_gates"]
        cert = build_fidelity_certificate(
            "table_compile",
            inputs=[{"role": "raw_table", "path": str(in_p)}],
            outputs=[{"role": "compiled_table", "path": str(out_p)}],
            gates=tg["gates"],
            diagnostics={
                "mode": mode,
                "source_sha256": tg["source_sha256"],
                "compiled_sha256": tg["compiled_sha256"],
                "overall_pass": tg["overall_pass"],
                "violations": tg["violations"],
            },
            danqing_version=SERVER_INFO["version"],
            base_dir=out_p.parent,
        )
        written_files = [str(out_p)]
        cert_path_str = ""
        if args.get("write_certificate", True):
            cert_p = Path(f"{out_p}.cert.json")
            cert_p.write_text(json.dumps(cert, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            cert_path_str = str(cert_p)
            written_files.append(cert_path_str)

        return {
            "view": "table_compile",
            "mode": mode,
            "input_path": str(in_p),
            "output_path": str(out_p),
            "certificate_path": cert_path_str,
            "written_files": written_files,
            "table_gates": tg,
            "fidelity_certificate": cert,
        }

    if name == "danqing_audit_table":
        raw_p = Path(str(args["raw_path"])).expanduser().resolve()
        snap = parse_tabular_bytes(raw_p.read_bytes(), filename=raw_p.name)
        report = run_table_gates(
            snap.grid,
            [str(h) for h in args["compiled_headers"]],
            [[str(c) for c in row] for row in args["compiled_body"]],
            raw_source_sha256=str(snap.source.get("sha256") or ""),
            spanners=args.get("spanners"),
            recompute_checks=args.get("recompute_checks"),
            mode=str(args.get("mode") or "passthrough"),
        )
        return {"view": "table_audit", "raw_path": str(raw_p), "table_gates": report}

    if name == "danqing_verify_certificate":
        cert_p = Path(str(args["certificate_path"])).expanduser().resolve()
        return verify_fidelity_certificate(cert_p, check_files=bool(args.get("check_files", True)))

    if name == "danqing_list_styles":
        return {"count": len(STYLE_PROFILES), "styles": [s.to_api_dict() for s in list_styles()]}

    if name == "danqing_list_palettes":
        col = args.get("collection")
        q = str(args.get("query", "")).strip().lower()
        cb_only = bool(args.get("colorblind_safe_only", False))
        min_c = int(args.get("min_colors", 1))
        lim = max(1, min(60, int(args.get("limit", 20))))
        items = []
        for p in list_palettes():
            if col and p.collection != col:
                continue
            if cb_only and not p.qc.get("colorblind_safe"):
                continue
            max_c = int(p.qc.get("max_colors", len(p.colors)))
            if not p.dynamic_generator and max_c < min_c:
                continue
            if q:
                hay = f"{p.id} {p.name_en} {p.name_zh} {p.source.get('author', '')}".lower()
                if q not in hay:
                    continue
            items.append(_serialize_palette_summary(p))
            if len(items) >= lim:
                break
        return {"count": len(items), "palettes": items}

    if name == "danqing_audit_cross_modal":
        fig_p = Path(str(args["figure_path"])).expanduser().resolve()
        tbl_p = Path(str(args["table_path"])).expanduser().resolve()
        if not fig_p.is_file():
            raise FileNotFoundError(f"Figure not found: {fig_p}")
        if not tbl_p.is_file():
            raise FileNotFoundError(f"Table not found: {tbl_p}")
        all_pages = bool(args.get("all_pages", False))
        p_idx = -1 if all_pages else int(args.get("page_index", 0))
        if bool(args.get("source_data_mode", False)) or tbl_p.suffix.lower() == ".zip":
            return audit_source_data_figure_roundtrip(fig_p, tbl_p, page_index=p_idx)
        snap = parse_tabular_bytes(tbl_p.read_bytes(), tbl_p.name)
        headers = [str(c) for c in (snap.grid[0] if snap.grid else [])]
        body = [[str(c) for c in row] for row in snap.grid[1:]] if len(snap.grid) >= 2 else []
        return audit_cross_modal_bundle(
            fig_p.read_bytes(),
            fig_p.name,
            headers,
            body,
            caption_or_text=str(args.get("caption_text") or ""),
            page_index=0 if p_idx < 0 else p_idx,
        )

    if name in ("danqing_audit_manuscript", "danqing_compile_manuscript"):
        return audit_manuscript_bundle(
            str(args["target_path"]),
            output_dir=args.get("output_dir") or None,
            compile_fixes=(name == "danqing_compile_manuscript"),
            palette_id=str(args.get("palette_id") or "cns_harmony_lineage"),
            allow_fluorescence_lut=bool(args.get("allow_fluorescence_lut", False)),
        )

    if name == "danqing_recipes":
        from .recipe_router import get_recipes_dir, load_recipe_index, route_recipes, validate_recipe_ids, validate_recipe_index
        from .recipe_runner import inspect_tabular_file, list_recipes_catalog

        action = str(args.get("action") or "list").strip().lower()
        rdir = get_recipes_dir()
        if action == "check_ids":
            rids = [str(x) for x in (args.get("recipe_ids") or [])]
            return validate_recipe_ids(rids, recipes_dir=rdir)
        if action == "validate":
            idx = load_recipe_index(rdir)
            errs = validate_recipe_index(idx, recipes_dir=rdir, check_scripts_exist=True)
            return {"status": "VALID" if not errs else "INVALID", "recipe_count": len(idx.get("recipes", [])), "errors": errs}
        if action == "recommend":
            dp = str(args.get("data_path") or "").strip()
            if dp:
                return inspect_tabular_file(
                    dp,
                    intent=str(args.get("intent") or ""),
                    mode=str(args.get("mode") or "paper"),
                    top_k=int(args.get("top_k", 6)),
                    recipes_dir=rdir,
                )
            return {
                "recommendations": route_recipes(
                    intent=str(args.get("intent") or ""),
                    mode=str(args.get("mode") or "paper"),
                    top_k=int(args.get("top_k", 6)),
                    recipes_dir=rdir,
                )
            }
        items = list_recipes_catalog(
            category=str(args.get("category") or ""),
            search=str(args.get("intent") or ""),
            recipes_dir=rdir,
        )
        return {"count": len(items), "recipes": items}

    if name == "danqing_plot":
        from .recipe_runner import run_recipe

        return run_recipe(
            data_path=str(args["data_path"]),
            out_prefix=str(args["out_prefix"]),
            recipe_id=str(args.get("recipe_id") or "auto"),
            mode=str(args.get("mode") or "paper"),
            profile=str(args.get("profile") or "nature"),
            palette_id=str(args.get("palette_id") or "") or None,
            column_mapping=args.get("column_mapping") or None,
            title=str(args.get("title") or "") or None,
            panel_tag=str(args.get("panel_tag") or "") or None,
            transparent=bool(args.get("transparent", False)),
            auto_adapt=bool(args.get("auto_adapt", True)),
        )

    if name == "danqing_audit_visual":
        from .deliverable_router import route_deliverable_profile
        from .visual_hygiene import audit_visual_bundle

        dp = str(args.get("deliverable_profile") or "").strip()
        prof_obj = route_deliverable_profile("", explicit_profile=dp) if dp else None
        tw = float(args["target_width_in"]) if "target_width_in" in args else (float(prof_obj["target_width_in"]) if prof_obj else 9.2)
        out = audit_visual_bundle(
            scripts=list(args.get("scripts") or []),
            images=list(args.get("images") or []),
            figures_dir=str(args.get("figures_dir") or "") or None,
            target_width_in=tw,
        )
        if prof_obj is not None:
            out["deliverable_profile"] = prof_obj
            out["workflow_mode"] = (
                "EXPLORATION_UNSEALED"
                if prof_obj["profile_id"] == "P5_FAST_EXPLORATION"
                else "FREEZE"
            )
        return out

    if name == "danqing_verify_bundle":
        from .visual_hygiene import verify_figure_provenance_bundle

        return verify_figure_provenance_bundle(
            str(args["figures_dir"]),
            require_all=bool(args.get("require_all", True)),
        )

    raise ValueError(f"Unknown tool: {name}")


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method", "")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if msg_id is None:
        # Notification (e.g. notifications/initialized)
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": SERVER_INFO,
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

    if method == "resources/list":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "resources": [
                    {
                        "uri": APP_RESOURCE_URI,
                        "name": "Danqing Studio",
                        "description": "Interactive lossless scientific figure recoloring studio",
                        "mimeType": APP_MIME_TYPE,
                        "_meta": {"ui": {"prefersBorder": False}},
                    }
                ]
            },
        }

    if method == "resources/read":
        uri = str(params.get("uri", ""))
        if uri != APP_RESOURCE_URI:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32002, "message": f"Resource not found: {uri}"},
            }
        try:
            html_text = _load_app_html()
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "contents": [
                        {
                            "uri": APP_RESOURCE_URI,
                            "mimeType": APP_MIME_TYPE,
                            "text": html_text,
                            "_meta": {"ui": {"prefersBorder": False}},
                        }
                    ]
                },
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32603, "message": f"Failed to load MCP App HTML: {exc}"},
            }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        t_name = str(params.get("name", ""))
        t_args = params.get("arguments") or {}
        try:
            res = execute_tool(t_name, t_args)
            text_payload = res
            if t_name == "danqing_app_preview":
                # Keep text summary compact (images live in structuredContent for the UI)
                text_payload = {
                    k: v
                    for k, v in res.items()
                    if k not in ("original_preview_uri", "recolored_preview_uri")
                }
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [
                        {"type": "text", "text": json.dumps(text_payload, ensure_ascii=False, indent=2)}
                    ],
                    "structuredContent": res,
                    "isError": False,
                },
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
