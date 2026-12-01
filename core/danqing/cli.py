"""Command-line interface for Danqing (`verify-cert`, `inspect`, `recolor`, `compile-layout`, `audit-table`, `audit-cross-modal`, `audit-manuscript`, `compile-manuscript`)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence

from .certificate import verify_fidelity_certificate
from .mcp_server import execute_tool
from .table_gates import audit_source_free_published_table
from .table_studio import parse_tabular_bytes


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="danqing",
        description="Danqing Scientific Visualization & Manuscript Gatekeeper CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify-cert", help="Verify a Danqing Fidelity Certificate (.cert.json)")
    p_ver.add_argument("certificate", type=str, help="Path to *.cert.json certificate")
    p_ver.add_argument(
        "--no-file-check",
        action="store_true",
        help="Verify certificate digest and gates without hashing input/output files on disk",
    )
    p_ver.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    p_insp = sub.add_parser("inspect", help="Inspect a vector PDF/SVG figure without mutating it")
    p_insp.add_argument("file_path", type=str, help="Path to .pdf or .svg figure")
    p_insp.add_argument("--page-index", type=int, default=0, help="Zero-based page index for PDFs")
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

    p_lay = sub.add_parser("compile-layout", help="Compile multiple panels into a Layout-Gated multi-panel figure")
    p_lay.add_argument("panel_paths", nargs="+", help="Ordered panel files (.pdf, .svg, .png, .tif)")
    p_lay.add_argument("-o", "--output", required=True, dest="output_path", help="Destination .pdf or .svg file")
    p_lay.add_argument("--journal", default="nature_double", help="Journal preset (default: nature_double)")
    p_lay.add_argument("--layout-mode", default="auto_bento", choices=["auto_bento", "uniform_grid"])
    p_lay.add_argument("--no-cert", action="store_true")

    p_tbl = sub.add_parser("audit-table", help="Audit a published table (GRIM, k-item Analytic-GRIMMER, Bhatia-Davis, statcheck)")
    p_tbl.add_argument("table_path", type=str, help="Path to published .csv, .tsv, or .xlsx table")
    p_tbl.add_argument("--raw-path", default="", help="Optional raw source table for T0-T5 conservation checks")
    p_tbl.add_argument("--footnotes", default="", help="Optional caption/footnote prose for statcheck")
    p_tbl.add_argument("--fail-on-anomaly", action="store_true", help="Exit non-zero if anomalies are detected")

    p_cm = sub.add_parser("audit-cross-modal", help="Audit figure-table-text consistency (CM1-CM3)")
    p_cm.add_argument("figure_path", type=str, help="Path to .pdf or .svg figure")
    p_cm.add_argument("table_path", type=str, help="Path to .csv, .tsv, or .xlsx table")
    p_cm.add_argument("--caption", default="", help="Optional figure/table caption prose")
    p_cm.add_argument("--page-index", type=int, default=0)
    p_cm.add_argument("--fail-on-anomaly", action="store_true", help="Exit non-zero if contradictions are detected")

    p_ms = sub.add_parser("audit-manuscript", help="Audit a manuscript directory or .zip/.tar.gz archive (Passes M1-M5)")
    p_ms.add_argument("target_path", type=str, help="Path to manuscript directory, .zip, or .tar.gz")
    p_ms.add_argument("-o", "--output", default="", dest="output_dir", help="Output directory for report, patch & passport")
    p_ms.add_argument("--palette", default="cns_harmony_lineage")
    p_ms.add_argument("--allow-fluorescence-lut", action="store_true")
    p_ms.add_argument("--fail-on-anomaly", action="store_true", help="Exit non-zero if any gate M1-M5 fails")

    p_msc = sub.add_parser("compile-manuscript", help="Audit + losslessly compile all figures in a manuscript bundle")
    p_msc.add_argument("target_path", type=str, help="Path to manuscript directory, .zip, or .tar.gz")
    p_msc.add_argument("-o", "--output", default="", dest="output_dir", help="Output directory for report, compiled figures & passport")
    p_msc.add_argument("--palette", default="cns_harmony_lineage")
    p_msc.add_argument("--allow-fluorescence-lut", action="store_true")
    p_msc.add_argument("--fail-on-anomaly", action="store_true", help="Exit non-zero if any gate M1-M5 fails")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    ns = parser.parse_args(argv)

    if ns.command == "verify-cert":
        report = verify_fidelity_certificate(
            Path(ns.certificate),
            check_files=not bool(ns.no_file_check),
        )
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
            {"file_path": ns.file_path, "page_index": ns.page_index},
        )
        if ns.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            diag = res["diagnostics"]
            print(
                f"{res['filename']} | panels={len(res['panels'])} elements={res['element_count']} "
                f"scales={res['continuous_scale_count']} protected_rasters={res['protected_raw_image_count']} "
                f"deutan_safe={diag['colorblind_deutan_safe']} min_de_deutan={diag['min_de2000_deutan']}"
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
        res = execute_tool(
            "danqing_compile_layout",
            {
                "panel_paths": ns.panel_paths,
                "output_path": ns.output_path,
                "journal_id": ns.journal,
                "layout_mode": ns.layout_mode,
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
            },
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
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if ns.fail_on_anomaly and not res.get("all_passes_clean", False):
            return 1
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
