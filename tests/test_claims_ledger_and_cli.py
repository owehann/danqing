"""Tests for Danqing CLI subcommands (`inspect`, `recolor`, `verify-cert`) and Claims Ledger verification."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from danqing.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDF = REPO_ROOT / "bench" / "figures" / "01_PalmerPenguins_MultiModal_Gorman2014.pdf"
SHIELD_PDF = REPO_ROOT / "bench" / "figures" / "02_Histology_WB_EvidenceShield_10xVisium.pdf"
CLAIMS_SCRIPT = REPO_ROOT / "paper" / "results" / "compile_claims_ledger.py"


def test_danqing_cli_inspect_recolor_and_verify_cert(tmp_path: Path, capsys) -> None:
    assert cli_main(["inspect", str(SHIELD_PDF), "--json"]) == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["protected_raw_image_count"] >= 1

    out_pdf = tmp_path / "cli_out.pdf"
    assert (
        cli_main(
            [
                "recolor",
                str(SAMPLE_PDF),
                str(out_pdf),
                "--palette",
                "okabe_ito",
                "--no-snippets",
            ]
        )
        == 0
    )
    recol = json.loads(capsys.readouterr().out)
    assert recol["integrity_audit"]["geometry_and_text_identical"] is True
    assert recol["integrity_audit"]["raw_experimental_images_identical"] is True
    cert_p = Path(recol["certificate_path"])
    assert out_pdf.is_file() and cert_p.is_file()

    assert cli_main(["verify-cert", str(cert_p), "--json"]) == 0
    ver = json.loads(capsys.readouterr().out)
    assert ver["verified"] is True


def test_claims_ledger_zero_drift_verification() -> None:
    if not CLAIMS_SCRIPT.is_file():
        return
    proc = subprocess.run(
        [sys.executable, str(CLAIMS_SCRIPT), "--verify"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "0 failures" in proc.stdout or "FAIL=0" in proc.stdout
