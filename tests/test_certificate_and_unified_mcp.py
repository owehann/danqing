"""WP07 Verification: Unified 3-Studio MCP Server, Danqing Fidelity Certificate & CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from danqing.certificate import SCHEMA_VERSION, verify_fidelity_certificate
from danqing.cli import main as cli_main
from danqing.mcp_server import execute_tool, handle_jsonrpc_message

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDF = REPO_ROOT / "bench" / "figures" / "01_PalmerPenguins_MultiModal_Gorman2014.pdf"
SHIELD_PDF = REPO_ROOT / "bench" / "figures" / "02_Histology_WB_EvidenceShield_10xVisium.pdf"
CORPUS_PANEL_PDF = REPO_ROOT / "bench" / "corpus" / "c07_mpl_boxplot_arms.pdf"
LAYOUT_PANELS_DIR = REPO_ROOT / "bench" / "layout_panels"
TABLE_OUT_DIR = REPO_ROOT / "bench" / "tables" / "out"


def test_mcp_tool_registry_unites_all_three_studios() -> None:
    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 10, "method": "tools/list"})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    expected = {
        "danqing_open_studio",
        "danqing_inspect_figure",
        "danqing_match_manuscript_palettes",
        "danqing_recolor_figure",
        "danqing_list_styles",
        "danqing_list_palettes",
        "danqing_compile_layout",
        "danqing_audit_layout",
        "danqing_compile_table",
        "danqing_audit_table",
        "danqing_verify_certificate",
    }
    assert expected.issubset(names)


def test_figure_recolor_and_certificate_tamper_detection(tmp_path: Path) -> None:
    out_pdf = tmp_path / "penguins_recolored.pdf"
    res = execute_tool(
        "danqing_recolor_figure",
        {
            "input_path": str(SHIELD_PDF),
            "output_path": str(out_pdf),
            "palette_id": "okabe_ito",
            "write_code_snippets": False,
            "write_certificate": True,
        },
    )
    cert_path = Path(res["certificate_path"])
    assert out_pdf.is_file() and cert_path.is_file()
    cert = res["fidelity_certificate"]
    assert cert["schema_version"] == SCHEMA_VERSION
    assert cert["modality"] == "figure_recolor"
    assert cert["all_gates_passed"] is True

    ver_ok = execute_tool("danqing_verify_certificate", {"certificate_path": str(cert_path), "check_files": True})
    assert ver_ok["verified"] is True
    assert ver_ok["checked_file_count"] == 2
    assert cli_main(["verify-cert", str(cert_path), "--json"]) == 0

    # Tamper certificate JSON field directly -> digest check must fail
    tampered_cert = tmp_path / "tampered.cert.json"
    bad_obj = json.loads(cert_path.read_text("utf-8"))
    bad_obj["diagnostics"]["min_de2000_deutan"] = 999.0
    tampered_cert.write_text(json.dumps(bad_obj), "utf-8")
    ver_bad_json = verify_fidelity_certificate(tampered_cert)
    assert ver_bad_json["verified"] is False
    assert ver_bad_json["signature_valid"] is False
    assert cli_main(["verify-cert", str(tampered_cert)]) == 1

    # Tamper output file on disk -> artifact hash check must fail
    out_pdf.write_bytes(out_pdf.read_bytes() + b"\n%tampered")
    ver_bad_file = verify_fidelity_certificate(cert_path, check_files=True)
    assert ver_bad_file["verified"] is False
    assert ver_bad_file["files_verified"] is False
    assert cli_main(["verify-cert", str(cert_path)]) == 1


def test_mcp_layout_studio_compile_and_audit(tmp_path: Path) -> None:
    manifest = json.loads((LAYOUT_PANELS_DIR / "MANIFEST.json").read_text("utf-8"))
    panel_files = [str(LAYOUT_PANELS_DIR / m["filename"]) for m in manifest[:2]]
    if CORPUS_PANEL_PDF.is_file():
        panel_files.append(str(CORPUS_PANEL_PDF))

    aud = execute_tool(
        "danqing_audit_layout",
        {"panel_paths": panel_files, "journal_id": "ieee_2col"},
    )
    assert aud["font_metrics_backend"] == "truetype_freetype"
    assert aud["layout_gates"]["all_passed"] is True

    out_pdf = tmp_path / "composite_ieee.pdf"
    comp = execute_tool(
        "danqing_compile_layout",
        {
            "panel_paths": panel_files,
            "output_path": str(out_pdf),
            "journal_id": "ieee_2col",
            "write_certificate": True,
        },
    )
    assert out_pdf.is_file()
    cert_p = Path(comp["certificate_path"])
    assert cert_p.is_file()
    assert comp["fidelity_certificate"]["modality"] == "layout_compose"
    assert comp["fidelity_certificate"]["diagnostics"]["width_mm"] == 181.6
    assert verify_fidelity_certificate(cert_p)["verified"] is True


def test_mcp_table_studio_compile_audit_and_cli_subprocess(tmp_path: Path) -> None:
    raw_csv = TABLE_OUT_DIR / "cleveland_patients_raw.csv"
    out_xlsx = tmp_path / "table1_cleveland.xlsx"
    comp_x = execute_tool(
        "danqing_compile_table",
        {
            "input_path": str(raw_csv),
            "output_path": str(out_xlsx),
            "mode": "subject_table1",
            "options": {"group_col": 1, "adjust_p": True},
            "lang": "en",
            "write_certificate": True,
        },
    )
    assert out_xlsx.is_file() and out_xlsx.stat().st_size > 1000
    assert comp_x["table_gates"]["overall_pass"] is True
    assert verify_fidelity_certificate(comp_x["certificate_path"])["verified"] is True

    # Benchmark/ablation table -> .docx + .json + verify via python -m danqing.cli
    ab_tsv = tmp_path / "ablation.tsv"
    ab_tsv.write_text(
        "Method\tSeed\tAccuracy\tRMSE\n"
        "Baseline\t1\t0.810\t0.320\n"
        "Baseline\t2\t0.820\t0.310\n"
        "Baseline\t3\t0.815\t0.315\n"
        "Danqing\t1\t0.920\t0.140\n"
        "Danqing\t2\t0.930\t0.130\n"
        "Danqing\t3\t0.925\t0.135\n",
        encoding="utf-8",
    )
    out_docx = tmp_path / "ablation.docx"
    comp_d = execute_tool(
        "danqing_compile_table",
        {
            "input_path": str(ab_tsv),
            "output_path": str(out_docx),
            "mode": "benchmark_ablation",
            "options": {"baseline_method": "Baseline"},
            "write_certificate": True,
        },
    )
    assert out_docx.is_file() and out_docx.stat().st_size > 1000
    assert comp_d["table_gates"]["overall_pass"] is True

    proc = subprocess.run(
        [sys.executable, "-m", "danqing.cli", "verify-cert", comp_d["certificate_path"], "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_report = json.loads(proc.stdout)
    assert cli_report["verified"] is True

    # danqing_audit_table passthrough verification + corruption catch
    aud_ok = execute_tool(
        "danqing_audit_table",
        {
            "raw_path": str(ab_tsv),
            "compiled_headers": ["Method", "Seed", "Accuracy", "RMSE"],
            "compiled_body": [
                ["Baseline", "1", "0.810", "0.320"],
                ["Baseline", "2", "0.820", "0.310"],
                ["Baseline", "3", "0.815", "0.315"],
                ["Danqing", "1", "0.920", "0.140"],
                ["Danqing", "2", "0.930", "0.130"],
                ["Danqing", "3", "0.925", "0.135"],
            ],
        },
    )
    assert aud_ok["table_gates"]["overall_pass"] is True

    aud_tampered = execute_tool(
        "danqing_audit_table",
        {
            "raw_path": str(ab_tsv),
            "compiled_headers": ["Method", "Seed", "Accuracy", "RMSE"],
            "compiled_body": [
                ["Baseline", "1", "0.810", "0.320"],
                ["Baseline", "2", "0.820", "0.310"],
                ["Baseline", "3", "0.815", "0.315"],
                ["Danqing", "1", "0.990", "0.140"],
                ["Danqing", "2", "0.930", "0.130"],
                ["Danqing", "3", "0.925", "0.135"],
            ],
        },
    )
    assert aud_tampered["table_gates"]["overall_pass"] is False
    assert aud_tampered["table_gates"]["gates"]["T1_numerical_conservation"]["passed"] is False
