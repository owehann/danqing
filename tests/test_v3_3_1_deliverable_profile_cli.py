"""Bidirectional tests for Danqing P1-P5 `--deliverable-profile` CLI & MCP wiring."""
from __future__ import annotations

import json
from pathlib import Path

from danqing.cli import _build_parser, main as danqing_main
from danqing.mcp_server import execute_tool


def test_danqing_subcommands_locked_at_13_and_no_plot_profile_collision() -> None:
    parser = _build_parser()
    sub_actions = [a for a in parser._actions if getattr(a, "choices", None) and isinstance(a.choices, dict)]
    assert len(sub_actions[0].choices) == 13
    # plot --profile nature must still parse alongside --deliverable-profile P3
    ns = parser.parse_args(["plot", "data.csv", "--profile", "nature", "--deliverable-profile", "P3"])
    assert ns.profile == "nature"
    assert ns.deliverable_profile == "P3"


def test_audit_visual_deliverable_profile_p5_vs_p2(tmp_path: Path, capsys) -> None:
    # Script containing internal jargon token '(Honest)' — blocked in P2/FREEZE, relaxed in P5_FAST_EXPLORATION
    scr = tmp_path / "plot_demo.py"
    scr.write_text(
        'import matplotlib.pyplot as plt\n'
        'fig, ax = plt.subplots(figsize=(6, 4))\n'
        'ax.set_title("Quick Check (Honest)")\n',
        encoding="utf-8",
    )

    rc_p2 = danqing_main([
        "audit-visual", "--scripts", str(scr),
        "--deliverable-profile", "P2", "--fail-on-anomaly",
    ])
    out_p2 = json.loads(capsys.readouterr().out)
    assert out_p2["deliverable_profile"]["profile_id"] == "P2_EXECUTIVE_KEYNOTE"
    assert out_p2["workflow_mode"] == "FREEZE"
    assert rc_p2 == 1

    rc_p5 = danqing_main([
        "audit-visual", "--scripts", str(scr),
        "--deliverable-profile", "P5_FAST_EXPLORATION", "--fail-on-anomaly",
    ])
    out_p5 = json.loads(capsys.readouterr().out)
    assert out_p5["deliverable_profile"]["profile_id"] == "P5_FAST_EXPLORATION"
    assert out_p5["workflow_mode"] == "EXPLORATION_UNSEALED"
    assert rc_p5 == 0

    # MCP danqing_audit_visual wiring
    mcp_res = execute_tool(
        "danqing_audit_visual",
        {"scripts": [str(scr)], "deliverable_profile": "P3_JOURNAL_PRINT_FIG"},
    )
    assert mcp_res["deliverable_profile"]["profile_id"] == "P3_JOURNAL_PRINT_FIG"
    assert mcp_res["workflow_mode"] == "FREEZE"
