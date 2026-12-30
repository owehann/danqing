"""Command-line interface for Danqing (`recipes`, `plot`, `verify-cert`, `inspect`, `recolor`, `compile-layout`, `audit-table`, `audit-cross-modal`, `audit-manuscript`, `compile-manuscript`, `audit-visual`, `audit-vlm`)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence

from .certificate import (
    build_defect_ticket_bundle,
    extract_defect_findings_from_report,
    verify_fidelity_certificate,
)
from .deliverable_router import DELIVERABLE_PROFILES, route_deliverable_profile
from .mcp_server import execute_tool
from .recipe_router import get_recipes_dir, load_recipe_index, route_recipes, validate_recipe_index
from .recipe_runner import (
    RecipeRunError,
    inspect_tabular_file,
    list_recipes_catalog,
    run_recipe,
)
from .table_gates import audit_source_free_published_table
from .table_studio import parse_tabular_bytes
from .triad_contract import (
    TRIAD_PPTX_MEDIA_SYNC_SCHEMA,
    TRIAD_SEAT_RECEIPT_V2_SCHEMA,
    TRIAD_SEAT_RECEIPT_V3_SCHEMA,
    build_capabilities_payload,
    build_envelope,
    contract_version_payload,
    write_contract_out,
)
from .visual_hygiene import audit_visual_bundle
from .visual_kb import load_domain_knowledge_context
from .vlm_forensics import audit_vlm_bundle

DANQING_VERSION = "6.2.2"
DANQING_SUPPORTED_SCHEMAS = (
    "triad.envelope.v1",
    "triad.finding.v1",
    "triad.alert_candidate.v1",
    "triad.seat_receipt.v2",
    "triad.seat_receipt.v3",
    "triad.pptx_media_sync.v1",
    "danqing.fidelity_certificate.v1.0",
    "danqing.canvas_manifest.v2.0",
    "danqing.figure_spec.v1.0",
    "danqing.panel_alignment.v1.0",
    "danqing.pdf_collision_audit.v1.0",
)


def _maybe_emit_defect_tickets(
    ticket_out_path: str,
    *,
    command: str,
    report: dict,
    evidence_path: str | Path,
    project_id: str = "",
) -> None:
    if not ticket_out_path:
        return
    out_p = Path(ticket_out_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ev_p = Path(evidence_path)
    proj = project_id or ev_p.stem or "danqing_project"
    findings = extract_defect_findings_from_report(command, report, ev_p)
    bundle = build_defect_ticket_bundle(proj, findings, ev_p, base_dir=out_p.parent)
    out_p.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="danqing",
        description="Danqing Scientific Visualization & Manuscript Gatekeeper CLI",
    )
    parser.add_argument("--version", action="version", version=DANQING_VERSION)
    parser.add_argument(
        "--contract-version",
        action="store_true",
        dest="contract_version",
        help="Print Triad v4/v5 contract handshake JSON and exit",
    )
    parser.add_argument(
        "--capabilities-json",
        action="store_true",
        dest="capabilities_json",
        help="Print live registered CLI capabilities JSON and exit",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    p_ver = sub.add_parser("verify-cert", help="Verify a Danqing Fidelity Certificate (.cert.json)")
    p_ver.add_argument("certificate", type=str, help="Path to *.cert.json certificate")
    p_ver.add_argument(
        "--no-file-check",
        action="store_true",
        help="Verify certificate digest and gates without hashing input/output files on disk",
    )
    p_ver.add_argument("--contract-out", default="", dest="contract_out", help="Write triad.envelope.v1 JSON output")
    p_ver.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    p_insp = sub.add_parser("inspect", help="Inspect a vector PDF/SVG figure without mutating it")
    p_insp.add_argument("file_path", type=str, help="Path to .pdf, .svg, or raster image")
    p_insp.add_argument("--page-index", type=int, default=0, help="Zero-based page index for PDFs")
    p_insp.add_argument("--audit-images", action="store_true", help="Run P3-1 micrograph/blot duplication forensics")
    p_insp.add_argument("--all-pages", action="store_true", help="Scan all PDF pages during image duplication audit")
    p_insp.add_argument("--emit-defect-tickets", default="", dest="emit_defect_tickets", help="Write Contract E suite.defect_ticket.v1.1 JSON")
    p_insp.add_argument("--emit-triad-findings", default="", dest="emit_triad_findings", help="Write unified triad.finding.v1 JSON")
    p_insp.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    p_rec = sub.add_parser("recolor", help="Losslessly recolor a PDF/SVG figure + emit fidelity certificate")
    p_rec.add_argument("input_path", type=str, help="Source .pdf or .svg file")
    p_rec.add_argument("output_path", type=str, help="Destination .pdf or .svg file")
    p_rec.add_argument("--palette", default="cns_harmony_lineage", help="Palette ID (default: cns_harmony_lineage)")
    p_rec.add_argument("--style", default="", help="Optional OKLCH aesthetic style profile")
    p_rec.add_argument("--page-index", type=int, default=0, help="Zero-based page index for PDFs")
    p_rec.add_argument("--no-snippets", action="store_true", help="Skip writing R/Python/CSV companion files")
    p_rec.add_argument("--no-cert", action="store_true", help="Skip writing *.cert.json")
    p_rec.add_argument(
        "--exact-palette",
        action="store_true",
        help="Preserve exact seed swatches instead of running the v2.0 5-axis manifold MILP compiler",
    )
    p_rec.add_argument(
        "--allow-fluorescence-lut",
        action="store_true",
        help="Permit Rank-2 bijective Red+Green -> Magenta+Green remapping on verified 2-channel darkfield micrographs",
    )

    p_lay = sub.add_parser("compile-layout", help="Compile multiple panels into a Layout-Gated multi-panel figure or compile a coordinate-free FigureSpec")
    p_lay.add_argument("panel_paths", nargs="*", help="Ordered panel files (.pdf, .svg, .png, .tif)")
    p_lay.add_argument("-o", "--output", required=True, dest="output_path", help="Destination .pdf, .svg, or .typ file")
    p_lay.add_argument("--journal", default="nature_double", help="Journal preset (default: nature_double)")
    p_lay.add_argument("--layout-mode", default="auto_bento", choices=["auto_bento", "uniform_grid"])
    p_lay.add_argument("--backend", default="pdf", choices=["pdf", "typst"], help="Rendering backend (pdf or optional typst adapter)")
    p_lay.add_argument("--figure-spec", default="", dest="figure_spec", help="Path to coordinate-free danqing.figure_spec.v1.0 JSON")
    p_lay.add_argument("--theme", default="nature_ml", help="FigureSpec publication theme (nature_ml, cell_bio, neurips_clean, danqing_mineral)")
    p_lay.add_argument("--style-dna", default="", dest="style_dna", help="Optional ReferenceStyleDNA JSON or reference image path")
    p_lay.add_argument("--png-out", default="", dest="png_out", help="Optional 300-DPI raster PNG output path when using --figure-spec")
    p_lay.add_argument("--mode", default="paper", choices=["paper", "ppt"], help="FigureSpec editorial mode (default: paper)")
    p_lay.add_argument("--no-cert", action="store_true")

    p_tbl = sub.add_parser("audit-table", help="Audit a published table (GRIM, k-item Analytic-GRIMMER, SPRITE, Bhatia-Davis, statcheck)")
    p_tbl.add_argument("table_path", type=str, help="Path to published .csv, .tsv, or .xlsx table")
    p_tbl.add_argument("--raw-path", default="", help="Optional raw source table for T0-T5 conservation checks")
    p_tbl.add_argument("--footnotes", default="", help="Optional caption/footnote prose for statcheck")
    p_tbl.add_argument("--emit-defect-tickets", default="", dest="emit_defect_tickets", help="Write Contract E suite.defect_ticket.v1.1 JSON")
    p_tbl.add_argument("--fail-on-anomaly", action="store_true", help="Exit non-zero if anomalies are detected")

    p_cm = sub.add_parser("audit-cross-modal", help="Audit figure-table-text consistency (CM1-CM4)")
    p_cm.add_argument("figure_path", type=str, help="Path to .pdf or .svg figure")
    p_cm.add_argument("table_path", type=str, help="Path to .csv, .tsv, .xlsx, or .zip Source Data table")
    p_cm.add_argument("--caption", default="", help="Optional figure/table caption prose")
    p_cm.add_argument("--page-index", type=int, default=0)
    p_cm.add_argument("--source-data-mode", action="store_true", help="Run P3-2 CM4 Source Data round-trip verification")
    p_cm.add_argument("--all-pages", action="store_true", help="Scan all pages of multi-page PDFs")
    p_cm.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p_cm.add_argument("--emit-defect-tickets", default="", dest="emit_defect_tickets", help="Write Contract E suite.defect_ticket.v1.1 JSON")
    p_cm.add_argument("--fail-on-anomaly", action="store_true", help="Exit non-zero if contradictions are detected")

    p_ms = sub.add_parser("audit-manuscript", help="Audit a manuscript directory or .zip/.tar.gz archive (Passes M1-M5)")
    p_ms.add_argument("target_path", type=str, help="Path to manuscript directory, .zip, or .tar.gz")
    p_ms.add_argument("-o", "--output", default="", dest="output_dir", help="Output directory for report, patch & passport")
    p_ms.add_argument("--palette", default="cns_harmony_lineage")
    p_ms.add_argument("--allow-fluorescence-lut", action="store_true")
    p_ms.add_argument("--emit-defect-tickets", default="", dest="emit_defect_tickets", help="Write Contract E suite.defect_ticket.v1.1 JSON")
    p_ms.add_argument("--fail-on-anomaly", action="store_true", help="Exit non-zero if any gate M1-M5 fails")

    p_msc = sub.add_parser("compile-manuscript", help="Audit + losslessly compile all figures in a manuscript bundle")
    p_msc.add_argument("target_path", type=str, help="Path to manuscript directory, .zip, or .tar.gz")
    p_msc.add_argument("-o", "--output", default="", dest="output_dir", help="Output directory for report, compiled figures & passport")
    p_msc.add_argument("--palette", default="cns_harmony_lineage")
    p_msc.add_argument("--allow-fluorescence-lut", action="store_true")
    p_msc.add_argument("--fail-on-anomaly", action="store_true", help="Exit non-zero if any gate M1-M5 fails")

    p_vis = sub.add_parser("audit-visual", help="Run P5 + v3.0 publication visual, typography & provenance gates")
    p_vis.add_argument("--scripts", nargs="*", default=[], help="Plotting scripts (.py, .R) to audit")
    p_vis.add_argument("--images", nargs="*", default=[], help="Raster images (.png, .tif, .jpg) to audit")
    p_vis.add_argument("--figures-dir", default="", dest="figures_dir", help="Figures directory (or comma-separated multi-dir list) to enforce 100%% Danqing .canvas.json SHA-256 provenance")
    p_vis.add_argument("--pptx", default="", dest="pptx_path", help="Optional .pptx deck path to ground target_width_in to real embedded widths and detect redundant inner titles")
    p_vis.add_argument("--target-width-in", type=float, default=None, help="Target layout width in inches (default: 9.2 or profile width)")
    p_vis.add_argument(
        "--deliverable-profile",
        default="",
        dest="deliverable_profile",
        help="Optional PLAYBOOK_04 deliverable profile (P1..P5 or P1_REPRO_AUDIT..P5_FAST_EXPLORATION)",
    )
    p_vis.add_argument("--min-l", type=float, default=95.0, help="Minimum brightfield foreground luminance (default: 95.0)")
    p_vis.add_argument("--max-delta-l", type=float, default=22.0, help="Maximum adjacent luminance jump (default: 22.0)")
    p_vis.add_argument("--max-blank-frac", type=float, default=0.35, help="Maximum lateral blank margin fraction (default: 0.35)")
    p_vis.add_argument("--evidence-bundle", default="", dest="evidence_bundle", help="Optional read-only gewu evidence_bundle.json or domain_knowledge_context.json to verify grounding integrity")
    p_vis.add_argument("-o", "--output", default="", dest="output_path", help="Optional JSON report destination path")
    p_vis.add_argument("--emit-defect-tickets", default="", dest="emit_defect_tickets", help="Write Contract E suite.defect_ticket.v1.1 JSON")
    p_vis.add_argument("--emit-triad-findings", default="", dest="emit_triad_findings", help="Write unified triad.finding.v1 JSON")
    p_vis.add_argument("--contract-out", default="", dest="contract_out", help="Write triad.envelope.v1 JSON output")
    p_vis.add_argument("--serial", action="store_true", help="Disable parallel plate/script auditing (debug mode)")
    p_vis.add_argument("--workers", type=int, default=0, help="Max parallel workers (0=auto)")
    p_vis.add_argument("--fail-on-anomaly", action="store_true", help="Exit non-zero when verdict is VISUAL-REJECTED (default in v4.0.2)")
    p_vis.add_argument("--no-fail-on-anomaly", action="store_true", dest="no_fail_on_anomaly", help="Return exit 0 even when verdict is VISUAL-REJECTED")

    p_vlm = sub.add_parser("audit-vlm", help="Audit rendered PNG/JPG figures via pixel geometry + Dual-Transport VLM")
    p_vlm.add_argument("--images", nargs="+", required=True, help="Raster images (.png, .jpg) to audit")
    p_vlm.add_argument("--caption", default="", help="Optional companion caption/text applied to all images")
    p_vlm.add_argument("--notes-file", default="", dest="notes_file", help="Optional text file or JSON map ({filename: text})")
    p_vlm.add_argument("--transport", default="auto", choices=["auto", "vertex", "gemini_api", "off"], help="VLM backend transport (default: auto)")
    p_vlm.add_argument("--model", default="gemini-4-hydrogen", help="Gemini model ID (default: gemini-4-hydrogen)")
    p_vlm.add_argument("--max-calls", type=int, default=120, dest="max_calls", help="Circuit breaker max VLM calls")
    p_vlm.add_argument("--max-usd", type=float, default=2.0, dest="max_usd", help="Circuit breaker max estimated USD")
    p_vlm.add_argument("--deliverable-profile", default="", dest="deliverable_profile", help="Optional P1-P5 deliverable profile")
    p_vlm.add_argument("-o", "--output", default="", dest="output_path", help="Optional JSON report path")
    p_vlm.add_argument("--emit-defect-tickets", default="", dest="emit_defect_tickets", help="Write Contract E suite.defect_ticket.v1.1 JSON")
    p_vlm.add_argument("--fail-on-anomaly", action="store_true", help="Exit non-zero when verdict is VISUAL-REJECTED")

    p_rec_cat = sub.add_parser("recipes", help="List, validate, or recommend upstream CNS publication plotting recipes")
    p_rec_cat.add_argument("--list", action="store_true", help="List all registered recipes (default)")
    p_rec_cat.add_argument("--validate", action="store_true", help="Validate recipes/index.json and verify all scripts exist")
    p_rec_cat.add_argument("--check-ids", nargs="+", default=None, dest="check_ids", help="Fail-closed whitelist check that every recipe_id exists in recipes/index.json")
    p_rec_cat.add_argument("--recommend", default="", dest="recommend_path", help="Inspect a CSV/TSV/XLSX/Parquet file and rank matching recipes")
    p_rec_cat.add_argument("--query", "--intent", default="", dest="intent", help="Free-text biological intent or chart goal")
    p_rec_cat.add_argument("--category", default="", help="Filter by category (comparison, volcano, heatmap, composite, distribution, clinical, genomics, spatial)")
    p_rec_cat.add_argument("--tier", default="", help="Filter by tier (P0, P1, P1-CNS)")
    p_rec_cat.add_argument("--mode", default="paper", choices=["paper", "ppt"], help="Target mode for recommendation (default: paper)")
    p_rec_cat.add_argument("--deliverable-profile", default="", dest="deliverable_profile", help="Optional P1-P5 deliverable profile")
    p_rec_cat.add_argument("--top-k", type=int, default=6, dest="top_k", help="Number of recommended recipes to return (default: 6)")
    p_rec_cat.add_argument("--reference-gallery", default="", dest="reference_gallery", help="External reference gallery root or manifest JSON (or 'builtin')")
    p_rec_cat.add_argument("--prefer", action="append", default=[], dest="prefer", metavar="CANDIDATE_ID=ACTION", help="Record preference action (like, reject, select, global_like, global_reject)")
    p_rec_cat.add_argument("--prefs-file", default="", dest="prefs_file", help="Path to persistent danqing.visual_preferences.v1.0 JSON store")
    p_rec_cat.add_argument("--extract-style-dna", nargs="+", default=None, dest="extract_style_dna", help="Extract OKLCH ReferenceStyleDNA from 1-3 reference image paths")
    p_rec_cat.add_argument("--export-bundle", default="", dest="export_bundle", help="Export sanitized danqing.reference_bundle.v1.0 JSON to path")
    p_rec_cat.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    p_plot = sub.add_parser("plot", help="Render a publication-grade figure directly from CSV, TSV, XLSX, or Parquet data")
    p_plot.add_argument("data_path", type=str, help="Input data file (.csv, .tsv, .txt, .xlsx, .xls, .parquet)")
    p_plot.add_argument("--recipe", default="auto", help="Recipe ID from `danqing recipes --list`, or 'auto' (default: auto)")
    p_plot.add_argument("--config", default="", help="Optional JSON column/parameter mapping file")
    p_plot.add_argument(
        "--map",
        action="append",
        default=[],
        dest="column_maps",
        metavar="KEY=COLUMN",
        help="Map a recipe logical column to a column name in your data (repeatable, e.g. --map group=Treatment --map value=Score)",
    )
    p_plot.add_argument("--mode", default="paper", choices=["paper", "ppt"], help="Typography & aspect mode (default: paper)")
    p_plot.add_argument(
        "--profile",
        default="nature",
        choices=["nature", "cell", "replicate", "semantic"],
        help="Editorial profile: nature (default), cell, replicate (strict 1:1), or semantic (for Stage-2 recolor)",
    )
    p_plot.add_argument("--deliverable-profile", default="", dest="deliverable_profile", help="Optional P1-P5 deliverable profile (PLAYBOOK_04)")
    p_plot.add_argument("--recolor", default="", dest="palette_id", help="Optional Stage-2 Danqing palette ID for lossless vector recoloring (e.g. okabe_ito, npg, east_ru_celadon)")
    p_plot.add_argument("--no-auto-adapt", action="store_true", dest="no_auto_adapt", help="Disable automatic wide/messy table adaptation when --recipe auto")
    p_plot.add_argument("--intent", default="", help="Optional biological intent hint when --recipe auto")
    p_plot.add_argument("--title", default="", help="Optional main figure title override")
    p_plot.add_argument("--subtitle", default="", help="Optional statistical subtitle (rendered in --mode ppt only)")
    p_plot.add_argument("--panel-tag", default="", dest="panel_tag", help="Optional lowercase Nature panel tag (e.g. a, b)")
    p_plot.add_argument("--transparent", action="store_true", help="Export transparent-background PNG when --mode ppt")
    p_plot.add_argument("--dpi", type=int, default=300, help="Raster PNG export DPI (default: 300)")
    p_plot.add_argument("-o", "--out-prefix", default="", dest="out_prefix", help="Output path prefix (writes .pdf, .svg, .png, .meta.json)")
    p_plot.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    p_sync = sub.add_parser("verify-slides-sync", help="Verify zero shift-invariant ink diff between live slide renders and local 300-DPI plates")
    p_sync.add_argument("--slides-dir", required=True, dest="slides_dir", help="Directory containing exported live slide render PNGs")
    p_sync.add_argument("--plates-dir", required=True, dest="plates_dir", help="Directory containing local 300-DPI plate PNGs")
    p_sync.add_argument("--blueprint", default="", dest="blueprint_json", help="Optional deck blueprint JSON mapping slide_num -> plate_file")
    p_sync.add_argument("--pptx", default="", dest="pptx_path", help="Optional .pptx path to extract exact embedded plate ROIs before 0-px sync")
    p_sync.add_argument("--dilate-px", type=int, default=3, dest="dilate_px", help="Shift-invariant morphological dilation radius in px (default: 3)")
    p_sync.add_argument("--ink-thresh", type=float, default=200.0, dest="ink_thresh", help="Dark ink luminance threshold (default: 200)")
    p_sync.add_argument("--tol-thresh", type=float, default=235.0, dest="tol_thresh", help="Tolerance band luminance threshold (default: 235)")
    p_sync.add_argument("--max-ink-diff-px", type=int, default=0, dest="max_ink_diff_px", help="Maximum allowed shift-invariant ink diff pixels (default: 0)")
    p_sync.add_argument("--max-chroma-swap-px", type=int, default=10, dest="max_chroma_swap_px", help="Maximum allowed eroded interior chroma-swap pixels (default: 10)")
    p_sync.add_argument("--grad-thresh", type=float, default=20.0, dest="grad_thresh", help="Luminance gradient threshold excluding text-to-tile AA halos from chroma check (default: 20.0; 0 disables)")
    p_sync.add_argument("--grad-dilate-px", type=int, default=1, dest="grad_dilate_px", help="Dilation radius in px around high-luminance-gradient transitions (default: 1)")
    p_sync.add_argument("--skip-footer-strip", action="store_true", dest="skip_footer_strip", help="Compare full-canvas slide thumbnails directly without footer-band stripping")
    p_sync.add_argument("--allow-positional-fallback", action="store_true", dest="allow_positional_fallback", help="Explicit opt-in for positional zip pairing when slide/plate filenames share zero keys (default: fail-closed)")
    p_sync.add_argument("-o", "--output", default="", dest="output_path", help="Optional JSON report destination path")
    p_sync.add_argument("--emit-defect-tickets", default="", dest="emit_defect_tickets", help="Write Contract E suite.defect_ticket.v1.1 JSON")
    p_sync.add_argument("--serial", action="store_true", help="Disable parallel slide sync comparison (debug mode)")
    p_sync.add_argument("--workers", type=int, default=0, help="Max parallel workers (0=auto)")
    p_sync.add_argument("--fail-on-anomaly", action="store_true", help="Exit non-zero when any slide diverges (default in v4.0.0)")
    p_sync.add_argument("--no-fail-on-anomaly", action="store_true", dest="no_fail_on_anomaly", help="Return exit 0 even when status != SLIDES-SYNCED")
    p_sync.add_argument("--contract-out", default="", dest="contract_out", help="Write triad.envelope.v1 JSON output")
    p_sync.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    p_pptx = sub.add_parser("verify-pptx-media", help="Authoritative PPTX OOXML media sync inspector (triad.pptx_media_sync.v1)")
    p_pptx.add_argument("pptx_path", type=str, help="Path to .pptx deck")
    p_pptx.add_argument("--plates-dir", default="", dest="plates_dir", help="Local plates directory (or comma-separated list)")
    p_pptx.add_argument("--max-aspect-distortion", type=float, default=0.02, dest="max_aspect_distortion")
    p_pptx.add_argument("--max-resample-ink-diff-px", type=int, default=0, dest="max_resample_ink_diff_px")
    p_pptx.add_argument("-o", "--output", default="", dest="output_path")
    p_pptx.add_argument("--contract-out", default="", dest="contract_out", help="Write triad.envelope.v1 JSON output")
    p_pptx.add_argument("--no-fail-on-anomaly", action="store_true", dest="no_fail_on_anomaly")
    p_pptx.add_argument("--json", action="store_true")

    p_align = sub.add_parser("audit-alignment", help="Audit 1.5 pt physical multi-panel alignment (canvas.json or layout JSON)")
    p_align.add_argument("layout_path", type=str, help="Path to layout JSON or Danqing .canvas.json")
    p_align.add_argument("--tolerance-pt", type=float, default=1.5, dest="tolerance_pt")
    p_align.add_argument("-o", "--output", default="", dest="output_path")
    p_align.add_argument("--contract-out", default="", dest="contract_out")
    p_align.add_argument("--fail-on-anomaly", action="store_true")

    p_pcol = sub.add_parser("audit-pdf-collisions", help="Audit exported PDF text/box/leader-line collisions via PyMuPDF")
    p_pcol.add_argument("pdf_path", type=str, help="Path to exported .pdf figure")
    p_pcol.add_argument("--min-overlap-pt", type=float, default=0.8, dest="min_overlap_pt")
    p_pcol.add_argument("--extract-text", action="store_true", dest="extract_text", help="Also run untruncated PDF text extraction cascade")
    p_pcol.add_argument("-o", "--output", default="", dest="output_path")
    p_pcol.add_argument("--contract-out", default="", dest="contract_out")
    p_pcol.add_argument("--fail-on-anomaly", action="store_true")

    p_cvc = sub.add_parser("council-visual-check", help="Run V5-V7 visual checks and emit triad.seat_receipt.v2/v3 JSON with visual_pixel_anchor")
    p_cvc.add_argument("--input", required=True, dest="input_path", help="SVG/PNG figure file to inspect")
    p_cvc.add_argument("--seat-id", default="V5", dest="seat_id", help="Triad seat ID (V5, V6, or V7)")
    p_cvc.add_argument("--chunk-id", default="", dest="chunk_id", help="Surface manifest chunk ID")
    p_cvc.add_argument("--bound-arrows-json", default="", dest="bound_arrows_json", help="Optional JSON list of bound arrow values for BS-08 audit")
    p_cvc.add_argument("--author-session-fp", default="", dest="author_session_fp", help="Optional author session fingerprint (enables v3 receipt)")
    p_cvc.add_argument("--reviewer-session-fp", default="", dest="reviewer_session_fp", help="Optional reviewer session fingerprint (enables v3 receipt)")
    p_cvc.add_argument("-o", "--output", default="", dest="output_path", help="Optional triad.seat_receipt output path")
    p_cvc.add_argument("--json", action="store_true", help="Emit JSON output")

    p_r1080 = sub.add_parser(
        "render-1080p-frame",
        help="Render a distortion-free 1920x1080 pure-white-flattened RGB PNG frame for slide/video preview",
    )
    p_r1080.add_argument("src_png", type=str, help="Source PNG/RGBA slide or plate image")
    p_r1080.add_argument("-o", "--output", required=True, dest="output_path", help="Destination 1920x1080 RGB PNG path")
    p_r1080.add_argument("--cover", action="store_true", help="Cover-frame mode (edge-to-edge fill when aspect matches within 1%%)")
    p_r1080.add_argument("--width", type=int, default=1920)
    p_r1080.add_argument("--height", type=int, default=1080)
    p_r1080.add_argument("--json", action="store_true", help="Emit JSON metadata")

    p_sss = sub.add_parser(
        "scan-slide-sentinels",
        help="Run deterministic EDGE_CLIP & HOLLOW_SLIDE pixel sentinels on live slide render PNGs",
    )
    p_sss.add_argument("--project-dir", default="", dest="project_dir", help="Project root scanned for live slide render directories")
    p_sss.add_argument("--images", nargs="*", default=[], help="Explicit live slide PNG path(s)")
    p_sss.add_argument("--edge-clip-thresh", type=int, default=18, dest="edge_clip_thresh")
    p_sss.add_argument("--hollow-white-pct", type=float, default=96.5, dest="hollow_white_pct")
    p_sss.add_argument("-o", "--output", default="", dest="output_path")
    p_sss.add_argument("--contract-out", default="", dest="contract_out", help="Write triad.envelope.v1 JSON output")
    p_sss.add_argument("--fail-on-anomaly", action="store_true", dest="fail_on_anomaly")
    p_sss.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    p_ddd = sub.add_parser(
        "audit-deck-diversity",
        help="Audit multi-slide deck scene_graph.v1 chart diversity, prose-box panels, and micro-glyph tables",
    )
    p_ddd.add_argument(
        "--figures-dir",
        required=True,
        dest="figures_dir",
        help="Directory (or comma-separated directories) containing *.scene_graph.v1.json files",
    )
    p_ddd.add_argument("-o", "--output", default="", dest="output_path", help="Optional JSON report destination path")
    p_ddd.add_argument("--contract-out", default="", dest="contract_out", help="Write triad.envelope.v1 JSON output")
    p_ddd.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p_ddd.add_argument("--fail-on-anomaly", action="store_true", dest="fail_on_anomaly", help="Exit non-zero if any art-direction or monotony finding is detected")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    ns = parser.parse_args(argv)

    if getattr(ns, "capabilities_json", False):
        print(
            json.dumps(
                build_capabilities_payload("danqing", DANQING_VERSION, parser, DANQING_SUPPORTED_SCHEMAS),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if getattr(ns, "contract_version", False):
        print(json.dumps(contract_version_payload("danqing", DANQING_VERSION, DANQING_SUPPORTED_SCHEMAS), ensure_ascii=False, indent=2))
        return 0
    if not ns.command:
        parser.error("a subcommand is required unless --version, --contract-version, or --capabilities-json is given")

    if ns.command == "verify-cert":
        report = verify_fidelity_certificate(
            Path(ns.certificate),
            check_files=not bool(ns.no_file_check),
        )
        if getattr(ns, "contract_out", ""):
            env = build_envelope(
                producer="danqing",
                producer_version=DANQING_VERSION,
                command="verify-cert",
                ok=bool(report.get("verified")),
                status="VERIFIED" if report.get("verified") else "FAILED",
                exit_reason="OK" if report.get("verified") else "CERT_VERIFICATION_FAILED",
                payload=report,
                errors=list(report.get("errors") or []),
            )
            write_contract_out(ns.contract_out, env)
        if ns.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            status = "VERIFIED" if report["verified"] else "FAILED"
            print(
                f"[{status}] modality={report['modality']} sig={report['signature_valid']} "
                f"gates={report['all_gates_passed']} files={report['files_verified']} "
                f"({report['checked_file_count']} checked)"
            )
            for err in report["errors"]:
                print(f"  - {err}", file=sys.stderr)
        return 0 if report["verified"] else 1

    if ns.command == "inspect":
        res = execute_tool(
            "danqing_inspect_figure",
            {
                "file_path": ns.file_path,
                "page_index": ns.page_index,
                "audit_images": bool(ns.audit_images),
                "all_pages": bool(ns.all_pages),
            },
        )
        _maybe_emit_defect_tickets(
            ns.emit_defect_tickets,
            command="inspect",
            report=res,
            evidence_path=ns.file_path,
        )
        if getattr(ns, "emit_triad_findings", ""):
            from .triad_contract import emit_triad_findings

            insp_findings = list(res.get("findings") or [])
            diag_i = res.get("diagnostics") or {}
            if diag_i.get("colorblind_3cvd_safe") is False or diag_i.get("colorblind_deutan_safe") is False:
                insp_findings.append(
                    {
                        "rule_code": "COLORBLIND_DEUTAN_UNSAFE",
                        "severity": "HIGH",
                        "file": str(ns.file_path),
                        "detail": (
                            f"min_de2000_deutan={diag_i.get('min_de2000_deutan')}, "
                            f"protan={diag_i.get('min_de2000_protan')}, "
                            f"tritan={diag_i.get('min_de2000_tritan')}"
                        ),
                    }
                )
            emit_triad_findings(
                ns.emit_triad_findings,
                command="inspect",
                raw_findings=insp_findings,
                source_report_path=str(ns.file_path),
            )
        if ns.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            diag = res["diagnostics"]
            extra = ""
            if "image_forensics" in res:
                imf = res["image_forensics"]
                extra = f" image_audit={imf['status']} dup_findings={imf['n_findings']}"
            print(
                f"{res['filename']} | panels={len(res['panels'])} elements={res['element_count']} "
                f"scales={res['continuous_scale_count']} protected_rasters={res['protected_raw_image_count']} "
                f"deutan_safe={diag['colorblind_deutan_safe']} min_de_deutan={diag['min_de2000_deutan']}{extra}"
            )
        return 0

    if ns.command == "recolor":
        res = execute_tool(
            "danqing_recolor_figure",
            {
                "input_path": ns.input_path,
                "output_path": ns.output_path,
                "palette_id": ns.palette,
                "aesthetic_style": ns.style or None,
                "page_index": ns.page_index,
                "write_code_snippets": not bool(ns.no_snippets),
                "write_certificate": not bool(ns.no_cert),
                "use_v2_manifold_milp": not bool(ns.exact_palette),
                "allow_fluorescence_safe_lut": bool(ns.allow_fluorescence_lut),
            },
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if ns.command == "compile-layout":
        if ns.figure_spec:
            from .figure_spec import compile_figure_spec
            from .reference_mimic import extract_reference_style_dna

            spec_p = Path(ns.figure_spec).expanduser().resolve()
            spec_obj = json.loads(spec_p.read_text(encoding="utf-8"))
            dna_obj = None
            if ns.style_dna:
                dna_p = Path(ns.style_dna).expanduser().resolve()
                if dna_p.suffix.lower() == ".json":
                    dna_obj = json.loads(dna_p.read_text(encoding="utf-8"))
                else:
                    dna_obj = extract_reference_style_dna([dna_p])
            res = compile_figure_spec(
                spec_obj,
                ns.output_path,
                output_png_path=ns.png_out or None,
                theme=ns.theme,
                style_dna=dna_obj,
                mode=ns.mode,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res.get("strict_passed", False) else 1

        if not ns.panel_paths:
            parser.error("compile-layout requires either panel_paths or --figure-spec")

        res = execute_tool(
            "danqing_compile_layout",
            {
                "panel_paths": ns.panel_paths,
                "output_path": ns.output_path,
                "journal_id": ns.journal,
                "layout_mode": ns.layout_mode,
                "backend": ns.backend,
                "write_certificate": not bool(ns.no_cert),
            },
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if ns.command == "audit-table":
        tbl_p = Path(ns.table_path).expanduser().resolve()
        if ns.raw_path:
            snap = parse_tabular_bytes(tbl_p.read_bytes(), tbl_p.name)
            headers = [str(c) for c in (snap.grid[0] if snap.grid else [])]
            body = [[str(c) for c in row] for row in snap.grid[1:]] if len(snap.grid) >= 2 else []
            res = execute_tool(
                "danqing_audit_table",
                {
                    "raw_path": ns.raw_path,
                    "compiled_headers": headers,
                    "compiled_body": body,
                },
            )
            _maybe_emit_defect_tickets(
                ns.emit_defect_tickets,
                command="audit-table",
                report=res,
                evidence_path=tbl_p,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            if ns.fail_on_anomaly and not res.get("all_passed", True):
                return 1
            return 0

        if tbl_p.suffix.lower() in (".csv", ".tsv"):
            delim = "\t" if tbl_p.suffix.lower() == ".tsv" else ","
            with tbl_p.open("r", encoding="utf-8", errors="ignore") as fh:
                rows = list(csv.reader(fh, delimiter=delim))
        else:
            snap = parse_tabular_bytes(tbl_p.read_bytes(), tbl_p.name)
            rows = [[str(c) for c in r] for r in snap.grid]
        headers = rows[0] if rows else []
        body = rows[1:] if len(rows) >= 2 else []
        res = audit_source_free_published_table(headers, body, ns.footnotes)
        _maybe_emit_defect_tickets(
            ns.emit_defect_tickets,
            command="audit-table",
            report=res,
            evidence_path=tbl_p,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if ns.fail_on_anomaly and int(res["total_anomalies"]) > 0:
            return 1
        return 0

    if ns.command == "audit-cross-modal":
        res = execute_tool(
            "danqing_audit_cross_modal",
            {
                "figure_path": ns.figure_path,
                "table_path": ns.table_path,
                "caption_text": ns.caption,
                "page_index": ns.page_index,
                "source_data_mode": bool(ns.source_data_mode),
                "all_pages": bool(ns.all_pages),
            },
        )
        _maybe_emit_defect_tickets(
            ns.emit_defect_tickets,
            command="audit-cross-modal",
            report=res,
            evidence_path=ns.figure_path,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if ns.fail_on_anomaly and not res.get("cross_modal_clean", True):
            return 1
        return 0

    if ns.command in ("audit-manuscript", "compile-manuscript"):
        tool = "danqing_compile_manuscript" if ns.command == "compile-manuscript" else "danqing_audit_manuscript"
        res = execute_tool(
            tool,
            {
                "target_path": ns.target_path,
                "output_dir": ns.output_dir or None,
                "palette_id": ns.palette,
                "allow_fluorescence_lut": bool(ns.allow_fluorescence_lut),
            },
        )
        if ns.command == "audit-manuscript":
            _maybe_emit_defect_tickets(
                ns.emit_defect_tickets,
                command="audit-manuscript",
                report=res,
                evidence_path=ns.target_path,
            )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if ns.fail_on_anomaly and not res.get("all_passes_clean", False):
            return 1
        return 0

    if ns.command == "audit-visual":
        prof_obj = (
            route_deliverable_profile("", explicit_profile=ns.deliverable_profile)
            if getattr(ns, "deliverable_profile", "")
            else None
        )
        eff_width = (
            float(ns.target_width_in)
            if ns.target_width_in is not None
            else (float(prof_obj["target_width_in"]) if prof_obj else None)
        )
        res = audit_visual_bundle(
            scripts=ns.scripts,
            images=ns.images,
            figures_dir=ns.figures_dir or None,
            pptx_path=(getattr(ns, "pptx_path", "") or None),
            evidence_bundle=ns.evidence_bundle or None,
            target_width_in=eff_width,
            min_l=ns.min_l,
            max_delta_l=ns.max_delta_l,
            max_blank_frac=ns.max_blank_frac,
            serial=bool(ns.serial),
            max_workers=(int(ns.workers) if int(ns.workers) > 0 else None),
        )
        if prof_obj is not None:
            res["deliverable_profile"] = prof_obj
            res["workflow_mode"] = (
                "EXPLORATION_UNSEALED"
                if prof_obj["profile_id"] == "P5_FAST_EXPLORATION"
                else "FREEZE"
            )
            if prof_obj["profile_id"] == "P5_FAST_EXPLORATION":
                # P5 fast exploration relaxes nomenclature & 7.0pt publication floor (6.0pt / 0.90 bold)
                relaxed_codes = {"INTERNAL_JARGON_ON_PUBLIC_CANVAS", "INTERNAL_ACTION_ITEM_ON_FIGURE"}
                filtered = []
                for f in res.get("findings") or []:
                    rc = str(f.get("rule_code") or "")
                    if rc in relaxed_codes and not prof_obj.get("nomenclature_enforced", True):
                        continue
                    filtered.append(f)
                res["findings"] = filtered
                res["total_findings"] = len(filtered)
                has_crit = any(str(f.get("severity") or "").upper() == "CRITICAL" for f in filtered)
                res["passed"] = not has_crit
                res["verdict"] = "EXPLORATION-VISUAL-OK" if res["passed"] else "VISUAL-REJECTED"
        if ns.evidence_bundle:
            kb_res = load_domain_knowledge_context(ns.evidence_bundle)
            ctx_obj = kb_res.get("context") or {}
            res["domain_knowledge_grounding"] = {
                "verified": kb_res["verified"],
                "source_schema": kb_res["source_schema"],
                "errors": kb_res["errors"],
                "domains_covered": list(ctx_obj.get("domains_covered") or []),
                "falsified_priors_count": len(ctx_obj.get("falsified_priors") or []),
            }
            if not kb_res["verified"]:
                res["findings"].append(
                    {
                        "rule_code": "DOMAIN_KB_CONTEXT_TAMPERED",
                        "severity": "HIGH",
                        "line": 1,
                        "file": Path(ns.evidence_bundle).name,
                        "detail": "; ".join(kb_res["errors"]),
                    }
                )
                res["total_findings"] = len(res["findings"])
                res["passed"] = False
                res["verdict"] = "VISUAL-REJECTED"
        if ns.output_path:
            out_p = Path(ns.output_path).expanduser().resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        ev_src = (
            ns.scripts[0]
            if ns.scripts
            else (ns.images[0] if ns.images else (ns.evidence_bundle or "visual_audit_bundle"))
        )
        _maybe_emit_defect_tickets(
            ns.emit_defect_tickets,
            command="audit-visual",
            report=res,
            evidence_path=ev_src,
        )
        if getattr(ns, "emit_triad_findings", ""):
            from .triad_contract import emit_triad_findings

            emit_triad_findings(
                ns.emit_triad_findings,
                command="audit-visual",
                raw_findings=list(res.get("findings") or []),
                source_report_path=str(ns.output_path or ev_src),
            )
        if getattr(ns, "contract_out", ""):
            env = build_envelope(
                producer="danqing",
                producer_version=DANQING_VERSION,
                command="audit-visual",
                ok=bool(res.get("passed", False)),
                status=str(res.get("verdict") or ("VISUAL-CLEAN" if res.get("passed") else "VISUAL-REJECTED")),
                payload=res,
                findings=list(res.get("findings") or []),
            )
            write_contract_out(ns.contract_out, env)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        is_rejected = (str(res.get("verdict") or "") == "VISUAL-REJECTED") or (not bool(res.get("passed", False)))
        if is_rejected and not bool(getattr(ns, "no_fail_on_anomaly", False)):
            return 1
        return 0

    if ns.command == "verify-slides-sync":
        from .image_forensics import verify_slides_sync

        res = verify_slides_sync(
            ns.slides_dir,
            ns.plates_dir,
            blueprint_json=ns.blueprint_json or None,
            pptx_path=ns.pptx_path or None,
            dilate_px=int(ns.dilate_px),
            ink_thresh=float(ns.ink_thresh),
            tol_thresh=float(ns.tol_thresh),
            max_ink_diff_px=int(ns.max_ink_diff_px),
            max_chroma_swap_px=int(ns.max_chroma_swap_px),
            grad_thresh=float(ns.grad_thresh),
            grad_dilate_px=int(ns.grad_dilate_px),
            skip_footer_strip=bool(getattr(ns, "skip_footer_strip", False)),
            allow_positional_fallback=bool(getattr(ns, "allow_positional_fallback", False)),
            serial=bool(ns.serial),
            max_workers=(int(ns.workers) if int(ns.workers) > 0 else None),
        )
        if ns.output_path:
            out_p = Path(ns.output_path).expanduser().resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _maybe_emit_defect_tickets(
            ns.emit_defect_tickets,
            command="verify-slides-sync",
            report=res,
            evidence_path=ns.slides_dir,
        )
        if getattr(ns, "contract_out", ""):
            env = build_envelope(
                producer="danqing",
                producer_version=DANQING_VERSION,
                command="verify-slides-sync",
                ok=str(res.get("status") or "") == "SLIDES-SYNCED",
                status=str(res.get("status") or "SLIDES-OUT-OF-SYNC"),
                payload=res,
                findings=list(res.get("findings") or []),
            )
            write_contract_out(ns.contract_out, env)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if str(res.get("status") or "") != "SLIDES-SYNCED" and not bool(getattr(ns, "no_fail_on_anomaly", False)):
            return 1
        return 0

    if ns.command == "verify-pptx-media":
        from .image_forensics import verify_pptx_media_sync

        plates_arg = ns.plates_dir.strip() if ns.plates_dir else ""
        plates_val = [p.strip() for p in plates_arg.split(",") if p.strip()] if ("," in plates_arg and not Path(plates_arg).exists()) else (plates_arg or None)
        raw_res = verify_pptx_media_sync(
            ns.pptx_path,
            plates_val,
            max_aspect_distortion=float(ns.max_aspect_distortion),
            max_resample_ink_diff_px=int(ns.max_resample_ink_diff_px),
        )
        synced = bool(raw_res.get("passed", False))
        # Normalized Triad v4.0.0 schema payload (`triad.pptx_media_sync.v1`)
        res = {
            "schema_version": TRIAD_PPTX_MEDIA_SYNC_SCHEMA,
            "producer": "danqing",
            "slide_count": len(raw_res.get("slide_roi_by_num") or {}),
            **raw_res,
            "status": "SLIDES-SYNCED" if synced else str(raw_res.get("status") or "PPTX-MEDIA-OUT-OF-SYNC"),
        }
        if ns.output_path:
            out_p = Path(ns.output_path).expanduser().resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if getattr(ns, "contract_out", ""):
            env = build_envelope(
                producer="danqing",
                producer_version=DANQING_VERSION,
                command="verify-pptx-media",
                ok=synced,
                status=res["status"],
                payload=res,
                findings=list(res.get("findings") or []),
            )
            write_contract_out(ns.contract_out, env)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if not synced and not bool(getattr(ns, "no_fail_on_anomaly", False)):
            return 1
        return 0

    if ns.command == "audit-alignment":
        from .panel_alignment_v4 import audit_panel_alignment

        res = audit_panel_alignment(ns.layout_path, tolerance_pt=float(ns.tolerance_pt))
        if ns.output_path:
            out_p = Path(ns.output_path).expanduser().resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if getattr(ns, "contract_out", ""):
            env = build_envelope(
                producer="danqing",
                producer_version=DANQING_VERSION,
                command="audit-alignment",
                ok=bool(res.get("passed", False)),
                status=str(res.get("status") or "NOT AUDITABLE"),
                payload=res,
                findings=list(res.get("findings") or []),
            )
            write_contract_out(ns.contract_out, env)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if ns.fail_on_anomaly:
            return int(res.get("exit_code", 1 if not res.get("passed") else 0))
        return 0

    if ns.command == "audit-pdf-collisions":
        from .pdf_collision_forensics_v4 import audit_pdf_collisions, extract_pdf_text_untruncated

        res = audit_pdf_collisions(ns.pdf_path, min_overlap_pt=float(ns.min_overlap_pt))
        if getattr(ns, "extract_text", False):
            res["text_extraction"] = extract_pdf_text_untruncated(ns.pdf_path)
        if ns.output_path:
            out_p = Path(ns.output_path).expanduser().resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if getattr(ns, "contract_out", ""):
            env = build_envelope(
                producer="danqing",
                producer_version=DANQING_VERSION,
                command="audit-pdf-collisions",
                ok=bool(res.get("passed", False)),
                status=str(res.get("status") or "UNVERIFIED_ENV"),
                payload=res,
                findings=list(res.get("findings") or []),
            )
            write_contract_out(ns.contract_out, env)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if ns.fail_on_anomaly:
            return int(res.get("exit_code", 1 if not res.get("passed") else 0))
        return 0

    if ns.command == "council-visual-check":
        import hashlib as _hl
        from .svg_engine import audit_svg_arrows_fidelity
        from .triad_contract import build_visual_seat_receipt

        ip = Path(ns.input_path).expanduser().resolve()
        raw_b = ip.read_bytes()
        sha_pref = _hl.sha256(raw_b).hexdigest()[:12]
        findings_vc: list[dict] = []
        measured: dict = {"file_name": ip.name, "size_bytes": len(raw_b)}
        if ip.suffix.lower() == ".svg":
            insp = execute_tool("danqing_inspect_figure", {"file_path": str(ip), "page_index": 0})
            diag = insp.get("diagnostics") or {}
            measured.update(
                {
                    "panel_count": len(insp.get("panels") or []),
                    "element_count": int(insp.get("element_count") or 0),
                    "continuous_scale_count": int(insp.get("continuous_scale_count") or 0),
                    "min_de2000_deutan": diag.get("min_de2000_deutan"),
                    "min_de2000_protan": diag.get("min_de2000_protan"),
                    "min_de2000_tritan": diag.get("min_de2000_tritan"),
                    "colorblind_deutan_safe": diag.get("colorblind_deutan_safe"),
                    "colorblind_protan_safe": diag.get("colorblind_protan_safe"),
                    "colorblind_tritan_safe": diag.get("colorblind_tritan_safe"),
                    "colorblind_3cvd_safe": diag.get("colorblind_3cvd_safe"),
                    "g3_apca_min_lc": diag.get("g3_apca_min_lc"),
                }
            )
            if diag.get("colorblind_3cvd_safe") is False or diag.get("colorblind_deutan_safe") is False:
                findings_vc.append(
                    {
                        "severity": "HIGH",
                        "rule_code": "COLORBLIND_DEUTAN_UNSAFE",
                        "file_line": ip.name,
                        "summary": (
                            f"Panel 3-CVD min_de2000: deutan={diag.get('min_de2000_deutan')}, "
                            f"protan={diag.get('min_de2000_protan')}, tritan={diag.get('min_de2000_tritan')} (< 8.0)"
                        ),
                        "evidence_quote": (
                            f"deutan={diag.get('min_de2000_deutan')}, "
                            f"protan={diag.get('min_de2000_protan')}, tritan={diag.get('min_de2000_tritan')}"
                        ),
                        "falsification_test": f"danqing inspect --json {ip.name}",
                    }
                )
            b_arrows = []
            if ns.bound_arrows_json and Path(ns.bound_arrows_json).is_file():
                b_arrows = json.loads(Path(ns.bound_arrows_json).read_text(encoding="utf-8"))
            arrow_hits = audit_svg_arrows_fidelity(raw_b, bound_values=b_arrows)
            measured["arrow_fidelity_hits"] = len(arrow_hits)
            for ah in arrow_hits:
                findings_vc.append(
                    {
                        "severity": ah["severity"],
                        "rule_code": ah["rule_code"],
                        "file_line": f"{ip.name}:{ah.get('patch_id', 'svg')}",
                        "summary": ah["detail"],
                        "evidence_quote": ah["detail"],
                        "falsification_test": f"Inspect SVG arrow {ah.get('patch_id', '')} geometry in {ip.name}",
                    }
                )
        cid = ns.chunk_id or f"{ip.name}#BIN"
        afp = str(getattr(ns, "author_session_fp", "") or "").strip()
        rfp = str(getattr(ns, "reviewer_session_fp", "") or "").strip()
        rec_schema = TRIAD_SEAT_RECEIPT_V3_SCHEMA if (afp and rfp) else TRIAD_SEAT_RECEIPT_V2_SCHEMA
        rec = build_visual_seat_receipt(
            seat_id=ns.seat_id,
            chunk_attestations=[
                {
                    "chunk_id": cid,
                    "status": "DEFECT_FOUND" if findings_vc else "VERIFIED_CLEAN",
                    "anchor_type": "visual_pixel_anchor",
                    "anchor_proof": f"sha256:{sha_pref}",
                    "observed_sha256_prefix": sha_pref,
                    "measured_features": measured,
                }
            ],
            findings=findings_vc,
            author_session_fp=afp,
            reviewer_session_fp=rfp,
            schema_version=rec_schema,
        )
        if ns.output_path:
            op = Path(ns.output_path).expanduser().resolve()
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(rec, ensure_ascii=False, indent=2))
        return 0

    if ns.command == "render-1080p-frame":
        from .image_forensics import render_1080p_slide_frame

        info = render_1080p_slide_frame(
            ns.src_png,
            ns.output_path,
            is_cover=bool(ns.cover),
            canvas_size=(int(ns.width), int(ns.height)),
        )
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    if ns.command == "scan-slide-sentinels":
        from .render_probes_v350 import scan_slide_pixel_sentinels

        live_imgs: list[Path] = [Path(x).expanduser().resolve() for x in (ns.images or []) if Path(x).expanduser().is_file()]
        if getattr(ns, "project_dir", ""):
            proj_r = Path(ns.project_dir).expanduser().resolve()
            _skip_seg = {
                ".git", ".venv", "__pycache__", ".pytest_cache", "node_modules",
                "99_archive_superseded", "archive", "01_archive_legacy", "01_yajing_handoff_ro",
                "raw_data", "legacy", "tmp",
            }
            _live_dir_names = {"live_thumbnails", "live_renders", "slide_previews", "rendered_slides"}
            if proj_r.is_dir():
                for cand in sorted(proj_r.rglob("*.png")):
                    if not cand.is_file() or cand.name.lower().startswith("contact_sheet"):
                        continue
                    rel_parts = cand.relative_to(proj_r).parts[:-1]
                    if any(
                        sg.lower() in _skip_seg
                        or sg.lower().startswith(("legacy_", "archive_", "_archive"))
                        or sg.lower().endswith(("_handoff_ro", "_ro"))
                        or sg.startswith(".")
                        for sg in rel_parts
                    ):
                        continue
                    if any(sg in _live_dir_names for sg in rel_parts):
                        live_imgs.append(cand.resolve())
        seen_li: set[Path] = set()
        uniq_imgs: list[Path] = []
        for lp in live_imgs:
            if lp not in seen_li:
                seen_li.add(lp)
                uniq_imgs.append(lp)
        res_s = scan_slide_pixel_sentinels(
            uniq_imgs,
            edge_clip_dark_px_threshold=int(ns.edge_clip_thresh),
            hollow_white_pct_threshold=float(ns.hollow_white_pct),
        )
        if ns.output_path:
            out_s = Path(ns.output_path).expanduser().resolve()
            out_s.parent.mkdir(parents=True, exist_ok=True)
            out_s.write_text(json.dumps(res_s, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if getattr(ns, "contract_out", ""):
            env_s = build_envelope(
                producer="danqing",
                producer_version=DANQING_VERSION,
                command="scan-slide-sentinels",
                ok=(str(res_s.get("status") or "") == "SENTINELS-CLEAN"),
                status=str(res_s.get("status") or "SENTINELS-CLEAN"),
                payload=res_s,
                findings=list(res_s.get("findings") or []),
            )
            write_contract_out(ns.contract_out, env_s)
        print(json.dumps(res_s, ensure_ascii=False, indent=2))
        if bool(getattr(ns, "fail_on_anomaly", False)) and res_s.get("findings"):
            return 1
        return 0

    if ns.command == "audit-deck-diversity":
        from .rules.art_direction_rules import audit_deck_diversity

        res_d = audit_deck_diversity(ns.figures_dir)
        if ns.output_path:
            out_d = Path(ns.output_path).expanduser().resolve()
            out_d.parent.mkdir(parents=True, exist_ok=True)
            out_d.write_text(json.dumps(res_d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if getattr(ns, "contract_out", ""):
            env_d = build_envelope(
                producer="danqing",
                producer_version=DANQING_VERSION,
                command="audit-deck-diversity",
                ok=(not bool(res_d.get("anomalies_detected", False))),
                status=str(res_d.get("verdict") or "DECK-DIVERSE-CLEAN"),
                payload=res_d,
                findings=list(res_d.get("findings") or []),
            )
            write_contract_out(ns.contract_out, env_d)
        if ns.json or not ns.output_path:
            print(json.dumps(res_d, ensure_ascii=False, indent=2))
        else:
            print(
                f"[{res_d['verdict']}] plates={res_d['plate_count']} data_panels={res_d['data_panel_count']} "
                f"distinct={len(res_d['distinct_archetypes'])} dominant={res_d['dominant_archetype']} "
                f"({res_d['dominant_share'] * 100:.1f}%) findings={len(res_d['findings'])}"
            )
        if not bool(res_d.get("passed", False)):
            return 1
        if bool(getattr(ns, "fail_on_anomaly", False)) and bool(res_d.get("anomalies_detected", False)):
            return 1
        return 0

    if ns.command == "audit-vlm":
        comp_map: dict[str, str] = {}
        if ns.notes_file:
            np_path = Path(ns.notes_file).expanduser().resolve()
            if np_path.is_file():
                raw_txt = np_path.read_text(encoding="utf-8", errors="replace")
                if np_path.suffix.lower() == ".json":
                    loaded = json.loads(raw_txt)
                    if isinstance(loaded, dict):
                        comp_map = {str(k): str(v) for k, v in loaded.items()}
                else:
                    for im in ns.images:
                        comp_map[Path(im).name] = raw_txt
        if ns.caption:
            for im in ns.images:
                comp_map.setdefault(Path(im).name, ns.caption)
        res = audit_vlm_bundle(
            ns.images,
            companion_text_by_name=comp_map,
            transport=ns.transport,
            model=ns.model,
            max_calls=ns.max_calls,
            max_est_usd=ns.max_usd,
        )
        if ns.output_path:
            out_p = Path(ns.output_path).expanduser().resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _maybe_emit_defect_tickets(
            ns.emit_defect_tickets,
            command="audit-visual",
            report=res,
            evidence_path=ns.images[0],
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        is_rejected = (str(res.get("verdict") or "") == "VISUAL-REJECTED") or (not bool(res.get("passed", False)))
        if is_rejected and not bool(getattr(ns, "no_fail_on_anomaly", False)):
            return 1
        return 0

    if ns.command == "recipes":
        rdir = get_recipes_dir()
        if any(
            [
                bool(getattr(ns, "reference_gallery", "")),
                bool(getattr(ns, "prefer", None)),
                bool(getattr(ns, "extract_style_dna", None)),
                bool(getattr(ns, "export_bundle", "")),
            ]
        ):
            from .reference_mimic import (
                PreferenceStore,
                export_reference_bundle,
                extract_reference_style_dna,
                load_reference_gallery_index,
                query_reference_candidates,
            )

            prefs_path = ns.prefs_file or None
            store = PreferenceStore(prefs_path).load()
            recorded_events: list[dict] = []
            for pref_spec in ns.prefer or []:
                sep = "=" if "=" in pref_spec else (":" if ":" in pref_spec else "")
                if not sep:
                    msg = f"Invalid --prefer entry {pref_spec!r}; expected CANDIDATE_ID=ACTION"
                    print(json.dumps({"ok": False, "detail": msg}) if ns.json else msg, file=sys.stderr)
                    return 1
                cid_raw, act_raw = pref_spec.split(sep, 1)
                recorded_events.append(store.record_preference(cid_raw.strip(), act_raw.strip()))

            dna_obj = None
            if ns.extract_style_dna:
                dna_obj = extract_reference_style_dna(ns.extract_style_dna)
                store.register_style_dna(dna_obj)

            if prefs_path and (recorded_events or dna_obj is not None):
                store.save()

            gal_arg = ns.reference_gallery.strip()
            gal_root = None if gal_arg in ("", "auto", "builtin") else gal_arg
            gal_idx = load_reference_gallery_index(gal_root, include_builtin_recipes=True)
            matched = query_reference_candidates(
                gal_idx,
                plot_type=ns.category,
                query=ns.intent,
                preferences=store,
                top_k=ns.top_k,
            )
            bundle = None
            if ns.export_bundle:
                bundle = export_reference_bundle(
                    matched,
                    style_dna=dna_obj,
                    output_path=ns.export_bundle,
                )

            payload = {
                "sources": gal_idx["sources"],
                "candidate_count": len(matched),
                "candidates": matched,
                "recorded_preferences": recorded_events,
                "style_dna": dna_obj.to_dict() if dna_obj is not None else None,
                "bundle": bundle,
            }
            if ns.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(f"Reference Gallery ({len(matched)} candidates; sources={', '.join(gal_idx['sources'])})")
                for c in matched:
                    print(f"  - {c['candidate_id']:40s} [{c['plot_type']:12s}] score={c.get('total_score', 0.0)}")
                if dna_obj is not None:
                    print(f"  StyleDNA: {dna_obj.style_id} | palette={dna_obj.matched_palette_id} | whitespace={dna_obj.whitespace_ratio:.2%}")
                if bundle is not None:
                    print(f"  Bundle exported: {ns.export_bundle} (sha256={bundle['bundle_sha256'][:12]})")
            return 0

        if getattr(ns, "check_ids", None):
            from .recipe_router import validate_recipe_ids

            chk = validate_recipe_ids(ns.check_ids, recipes_dir=rdir)
            if ns.json:
                print(json.dumps(chk, ensure_ascii=False, indent=2))
            else:
                print(f"[{'VALID' if chk['valid'] else 'INVALID'}] checked {len(ns.check_ids)} recipe_id(s)")
                for err in chk["errors"]:
                    print(f"  - {err['code']}: {err['detail']}", file=sys.stderr)
            return 0 if chk["valid"] else 1
        if ns.validate:
            idx = load_recipe_index(rdir)
            errs = validate_recipe_index(idx, recipes_dir=rdir, check_scripts_exist=True)
            out = {
                "status": "VALID" if not errs else "INVALID",
                "recipes_dir": str(rdir),
                "recipe_count": len(idx.get("recipes", [])),
                "errors": errs,
            }
            if ns.json:
                print(json.dumps(out, ensure_ascii=False, indent=2))
            else:
                print(f"[{out['status']}] {out['recipe_count']} recipes ({out['recipes_dir']})")
                for err in errs:
                    print(f"  - {err}", file=sys.stderr)
            return 0 if not errs else 1

        if ns.recommend_path:
            try:
                info = inspect_tabular_file(
                    ns.recommend_path,
                    intent=ns.intent,
                    mode=ns.mode,
                    top_k=ns.top_k,
                    recipes_dir=rdir,
                )
            except RecipeRunError as exc:
                if ns.json:
                    print(json.dumps({"ok": False, "error_code": exc.code, "detail": exc.detail}, ensure_ascii=False, indent=2))
                else:
                    print(f"Error [{exc.code}]: {exc.detail}", file=sys.stderr)
                return 1
            if ns.json:
                print(json.dumps(info, ensure_ascii=False, indent=2))
            else:
                print(f"{info['filename']} | {info['row_count']} rows x {len(info['columns'])} cols")
                for rec in info["recommendations"]:
                    cov_pct = int(round(float(rec.get("coverage", 0.0)) * 100))
                    print(f"  - {rec['recipe_id']:38s} [{rec['category']:12s}] match={cov_pct:3d}%  {rec['title']}")
            return 0

        if ns.intent and not ns.list:
            matches = route_recipes(intent=ns.intent, mode=ns.mode, top_k=ns.top_k, recipes_dir=rdir)
            if ns.json:
                print(json.dumps(matches, ensure_ascii=False, indent=2))
            else:
                for rec in matches:
                    print(f"  - {rec['recipe_id']:38s} [{rec['category']:12s}] score={rec['score']}  {rec['title']}")
            return 0

        items = list_recipes_catalog(category=ns.category, tier=ns.tier, search=ns.intent, recipes_dir=rdir)
        if ns.json:
            print(json.dumps({"count": len(items), "recipes": items}, ensure_ascii=False, indent=2))
        else:
            print(f"Danqing Upstream CNS Recipes ({len(items)} verified):")
            for r in items:
                req = ", ".join(r.get("required_columns", []))
                print(f"  - {r['recipe_id']:38s} [{r['category']:12s} | {r['tier']:6s}] cols: {req}")
        return 0

    if ns.command == "plot":
        col_mapping: dict[str, str] = {}
        for item in ns.column_maps or []:
            if "=" not in item:
                msg = f"Invalid --map specification '{item}'. Expected KEY=COLUMN."
                if ns.json:
                    print(json.dumps({"ok": False, "error_code": "INVALID_MAP", "detail": msg}, ensure_ascii=False, indent=2))
                else:
                    print(f"Error [INVALID_MAP]: {msg}", file=sys.stderr)
                return 1
            k, v = item.split("=", 1)
            k, v = k.strip(), v.strip()
            if k and v:
                col_mapping[k] = v

        data_p = Path(ns.data_path).expanduser().resolve()
        out_pref = ns.out_prefix.strip()
        if not out_pref:
            slug = ns.recipe if ns.recipe != "auto" else "auto"
            out_pref = str(Path.cwd() / "danqing_out" / f"{data_p.stem}_{slug}")

        try:
            res = run_recipe(
                data_path=data_p,
                out_prefix=out_pref,
                recipe_id=ns.recipe,
                mode=ns.mode,
                profile=ns.profile,
                config_path=ns.config or None,
                column_mapping=col_mapping or None,
                palette_id=ns.palette_id or None,
                title=ns.title or None,
                subtitle=ns.subtitle or None,
                panel_tag=ns.panel_tag or None,
                transparent=bool(ns.transparent),
                dpi=ns.dpi,
                auto_adapt=not bool(ns.no_auto_adapt),
                intent=ns.intent,
            )
        except RecipeRunError as exc:
            if ns.json:
                print(json.dumps({"ok": False, "error_code": exc.code, "detail": exc.detail}, ensure_ascii=False, indent=2))
            else:
                print(f"Error [{exc.code}]: {exc.detail}", file=sys.stderr)
            return 1

        if ns.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            meta = res.get("meta") or {}
            arts = res.get("artifacts") or {}
            recolor_note = f" | recolor={res['palette_id']}" if res.get("palette_id") else ""
            coll = meta.get("text_collision_count", "n/a")
            clip = meta.get("clipped_text_count", "n/a")
            print(
                f"[PLOT-OK] recipe={res['recipe_id']} mode={res['mode']} profile={res['profile']}{recolor_note} "
                f"collisions={coll} clipped={clip}"
            )
            print(f"  PDF:  {arts.get('pdf', '')}")
            print(f"  SVG:  {arts.get('svg', '')}")
            print(f"  PNG:  {arts.get('png', '')}")
            print(f"  META: {arts.get('meta', '')}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
