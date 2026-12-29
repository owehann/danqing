"""Bidirectional regression tests for Danqing v4.0.2 fail-closed CLI & hollow-marker precision."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import danqing
from danqing.cli import main as danqing_main
from danqing.visual_forensics_v321 import audit_script_v321_semantics as audit_script_v321_forensics

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_danqing_v4_0_2_version_and_contract_compat() -> None:
    assert danqing.__version__ == "4.0.10"
    assert json.loads((REPO_ROOT / "plugin.json").read_text(encoding="utf-8"))["version"] == "4.0.10"
    assert 'version = "4.0.10"' in (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version: "4.0.10"' in (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")


def test_audit_visual_cli_fail_closed_by_default(tmp_path: Path, capsys) -> None:
    bad_py = tmp_path / "bad_plot.py"
    bad_py.write_text(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(figsize=(9.2, 4.0))\n"
        "ax.bar([0, 1], [10, 20])\n"
        "ax.set_ylim(5, 25)\n",
        encoding="utf-8",
    )
    # Without --fail-on-anomaly, VISUAL-REJECTED MUST exit 1 by default
    rc_default = danqing_main(["audit-visual", "--scripts", str(bad_py)])
    rep = json.loads(capsys.readouterr().out)
    assert rep["verdict"] == "VISUAL-REJECTED"
    assert rep["passed"] is False
    assert rc_default == 1

    # Explicit --no-fail-on-anomaly opts out to exit 0
    rc_opt = danqing_main(["audit-visual", "--scripts", str(bad_py), "--no-fail-on-anomaly"])
    capsys.readouterr()
    assert rc_opt == 0

    # Clean script exits 0
    ok_py = tmp_path / "ok_plot.py"
    ok_py.write_text(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(figsize=(9.2, 4.0))\n"
        "ax.set_title('Clean', fontsize=10, fontweight='bold')\n",
        encoding="utf-8",
    )
    rc_ok = danqing_main(["audit-visual", "--scripts", str(ok_py)])
    rep_ok = json.loads(capsys.readouterr().out)
    assert rep_ok["verdict"] == "VISUAL-CLEAN"
    assert rc_ok == 0


def test_solid_marker_on_non_fdr_q_hollow_vs_solid(tmp_path: Path) -> None:
    # Negative (FP guard): all hollow marker forms labeled q>=0.05 / NS MUST NOT trigger
    hollow_py = tmp_path / "hollow.py"
    hollow_src = (
        "import matplotlib.pyplot as plt, matplotlib.lines as mlines\n"
        "fig, ax = plt.subplots()\n"
        "h = [\n"
        "    mlines.Line2D([], [], marker='o', ls='none', mfc='#FFFFFF', mec='#64748B', label='q≥0.05 (NS)'),\n"
        "    mlines.Line2D([], [], marker='o', ls='none', markerfacecolor='none', mec='#111111', label='Open: q≥0.05'),\n"
        "    mlines.Line2D([], [], marker='D', ls='none', fillstyle='none', mec='#334155', label='REML (q≥0.05)'),\n"
        "]\n"
        "ax.scatter([1], [2], facecolor='none', edgecolor='#C85A53', label='Unfilled q=0.20')\n"
        "ax.scatter([1], [2], facecolors='none', edgecolors='#2B59C3', label='NS q>=0.05')\n"
        "ax.scatter([1], [2], facecolor='white', edgecolor='#C85A53', label='White-edge q=0.18')\n"
    )
    hollow_py.write_text(hollow_src, encoding="utf-8")
    hits_ok = audit_script_v321_forensics(hollow_src, ast.parse(hollow_src), hollow_py, [])
    assert not [h for h in hits_ok if h["rule_code"] == "SOLID_MARKER_ON_NON_FDR_Q"]

    # Positive: solid filled markers labeled q>=0.05 / q=0.20 / q<0.20 without disclosure MUST trigger
    solid_py = tmp_path / "solid.py"
    solid_src = (
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.scatter([1], [2], facecolor='#C85A53', label='Hit q=0.20')\n"
        "ax.scatter([1], [2], color='#2B59C3', label='Suggestive q<0.20')\n"
        "ax.scatter([1], [2], facecolor='#2A9D8F', label='Group q>=0.05')\n"
    )
    solid_py.write_text(solid_src, encoding="utf-8")
    hits_bad = audit_script_v321_forensics(solid_src, ast.parse(solid_src), solid_py, [])
    sm_hits = [h for h in hits_bad if h["rule_code"] == "SOLID_MARKER_ON_NON_FDR_Q"]
    assert len(sm_hits) == 3
