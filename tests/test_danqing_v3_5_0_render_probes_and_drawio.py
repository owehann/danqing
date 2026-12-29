"""Bidirectional TDD + Mutant Smoke Test suite for Danqing v3.5.0 Render-Time Truth Probes & Draw.io Export."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest

import danqing
from danqing.cli import _build_parser
from danqing.mpl import bind_claim, extract_figure_canvas_manifest, savefig_verified
from danqing.render_probes_v350 import (
    build_live_sweep_contact_sheets,
    export_figure_spec_to_drawio,
    scan_slide_pixel_sentinels,
)
from danqing.visual_hygiene import audit_plotting_script


def test_version_subcommands_and_resources() -> None:
    repo = Path(__file__).resolve().parent.parent
    assert danqing.__version__ == "4.0.10"
    assert json.loads((repo / "plugin.json").read_text(encoding="utf-8"))["version"] == "4.0.10"
    assert (repo / "resources" / "topconf_25_reject_rules.md").is_file()
    assert len((repo / "rules" / "AGENTS.md").read_bytes()) <= 3500
    parser = _build_parser()
    sub_actions = [a for a in parser._actions if getattr(a, "choices", None) and isinstance(a.choices, dict)]
    assert len(sub_actions[0].choices) == 18


def test_per_call_bare_savefig_mixed_bypass_and_clipping_opt_out(tmp_path: Path) -> None:
    # V06e mixed bypass: calls savefig_verified on PDF, but bare fig.savefig on PNG!
    mixed_bypass = tmp_path / "render_mixed.py"
    mixed_bypass.write_text(
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "from danqing.mpl import savefig_verified\n"
        "df = pd.read_csv('stats.tsv', sep='\\t')\n"
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "ax.plot([0, 1], [1, 2], label='CAD (Late G2 +0.02, NS)')\n"
        "savefig_verified(fig, 'out.pdf', allow_axis_clipping=True)\n"
        "fig.savefig('out.png', dpi=300)\n",
        encoding="utf-8",
    )
    rep = audit_plotting_script(mixed_bypass)
    rules = {f["rule_code"] for f in rep["findings"]}
    assert "BARE_SAVEFIG_WITHOUT_VERIFIED" in rules
    assert "CLIPPING_GATE_DISABLED" in rules
    assert "HARDCODED_STAT_LITERAL_IN_PLOT" in rules

    # Clean dynamic script -> 0 hits on these rules
    clean_scr = tmp_path / "render_clean.py"
    clean_scr.write_text(
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "from danqing.mpl import savefig_verified\n"
        "df = pd.read_csv('stats.tsv', sep='\\t')\n"
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "lbl = f\"CAD (Late G2 {df['diff'].iloc[0]:+.2f})\"\n"
        "ax.plot([0, 1], [1, 2], label=lbl)\n"
        "savefig_verified(fig, 'out.pdf')\n"
        "savefig_verified(fig, 'out.png', dpi=300)\n",
        encoding="utf-8",
    )
    rep_ok = audit_plotting_script(clean_scr)
    rules_ok = {f["rule_code"] for f in rep_ok["findings"]}
    assert not (rules_ok & {"BARE_SAVEFIG_WITHOUT_VERIFIED", "CLIPPING_GATE_DISABLED", "HARDCODED_STAT_LITERAL_IN_PLOT"})


def test_render_probes_blank_panel_n_mismatch_nan_heatmap_scalebar_and_hollow_claim(tmp_path: Path) -> None:
    # 1. BLANK_DATA_PANEL_DETECTED (Main2 S052 pattern)
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.set_title("Subclone Proportions")
    ax1.set_xlabel("Group")
    ax1.set_ylabel("Share (%)")
    m1 = extract_figure_canvas_manifest(fig1)
    assert any(h["rule_code"] == "BLANK_DATA_PANEL_DETECTED" for h in m1["render_probe_hits"])
    with pytest.raises(ValueError, match="BLANK_DATA_PANEL_DETECTED"):
        savefig_verified(fig1, tmp_path / "blank.png", strict=True)
    plt.close(fig1)

    # 2. PLOTTED_N_VS_LABEL_MISMATCH (EPHB4 S05: 9 paired lines labeled n=8)
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    for i in range(9):
        ax2.plot([0, 1], [1.0 + 0.1 * i, 2.5 + 0.15 * i], marker="o")
    ax2.set_title("GSE149614 Endo vs Hep (n = 8 paired)")
    ax2.set_xlabel("Compartment")
    m2 = extract_figure_canvas_manifest(fig2)
    assert any(h["rule_code"] == "PLOTTED_N_VS_LABEL_MISMATCH" for h in m2["render_probe_hits"])
    plt.close(fig2)

    # Negative control: 8 paired lines labeled n=8 -> 0 mismatch
    fig2_ok, ax2_ok = plt.subplots(figsize=(6, 4))
    for i in range(8):
        ax2_ok.plot([0, 1], [1.0 + 0.1 * i, 2.5 + 0.15 * i], marker="o")
    ax2_ok.set_title("GSE149614 Endo vs Hep (n = 8 paired)")
    m2_ok = extract_figure_canvas_manifest(fig2_ok)
    assert not any(h["rule_code"] == "PLOTTED_N_VS_LABEL_MISMATCH" for h in m2_ok["render_probe_hits"])
    plt.close(fig2_ok)

    # 3. UNLABELED_NAN_CELLS_ON_DIVERGING_HEATMAP (EPHB4 S10)
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    mat = np.array([[0.2, np.nan], [-0.3, 0.4]])
    ax3.imshow(mat, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    ax3.set_title("DepMap Correlations")
    m3 = extract_figure_canvas_manifest(fig3)
    assert any(h["rule_code"] == "UNLABELED_NAN_CELLS_ON_DIVERGING_HEATMAP" for h in m3["render_probe_hits"])
    # Add explicit ND annotation -> clears
    ax3.text(1, 0, "ND", ha="center", va="center")
    m3_ok = extract_figure_canvas_manifest(fig3)
    assert not any(h["rule_code"] == "UNLABELED_NAN_CELLS_ON_DIVERGING_HEATMAP" for h in m3_ok["render_probe_hits"])
    plt.close(fig3)

    # 4. SCALEBAR_TEXT_CLIPPED_OUTSIDE_AXES (EX1 S029 '25 um' -> '5 um')
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    ax4.imshow(np.ones((20, 20, 3)))
    ax4.text(1.01, 0.05, "25 µm", transform=ax4.transAxes, ha="left")
    m4 = extract_figure_canvas_manifest(fig4)
    assert any(h["rule_code"] == "SCALEBAR_TEXT_CLIPPED_OUTSIDE_AXES" for h in m4["render_probe_hits"])
    plt.close(fig4)

    # 5. HOLLOW_CLAIM_BINDING (EPHB4 73/73 all-null bind_claim)
    fig5, ax5 = plt.subplots(figsize=(6, 4))
    ax5.bar(["A", "B"], [1.2, 2.4])
    bind_claim(ax5, "CLM_HOLLOW")
    m5 = extract_figure_canvas_manifest(fig5)
    assert any(h["rule_code"] == "HOLLOW_CLAIM_BINDING" for h in m5["render_probe_hits"])
    plt.close(fig5)


def test_live_pixel_sentinels_contact_sheet_and_drawio_export(tmp_path: Path) -> None:
    # Hollow slide (>=96.5% white)
    hollow_p = tmp_path / "slide_01_hollow.png"
    Image.fromarray(np.full((180, 320, 3), 255, dtype=np.uint8)).save(hollow_p)

    # Edge-clipped slide (dark ink along left 2-px border)
    clip_arr = np.full((180, 320, 3), 250, dtype=np.uint8)
    clip_arr[20:140, 100:220] = 60  # body ink so not hollow
    clip_arr[40:90, :2] = 20  # 100 dark border px
    clip_p = tmp_path / "slide_02_clip.png"
    Image.fromarray(clip_arr).save(clip_p)

    # Clean slide
    clean_arr = np.full((180, 320, 3), 255, dtype=np.uint8)
    clean_arr[30:150, 40:280] = 120
    clean_p = tmp_path / "slide_03_clean.png"
    Image.fromarray(clean_arr).save(clean_p)

    sres = scan_slide_pixel_sentinels([hollow_p, clip_p, clean_p])
    assert sres["status"] == "SENTINELS-FLAGGED"
    rules = {(f["file"], f["rule_code"]) for f in sres["findings"]}
    assert ("slide_01_hollow.png", "LIVE_SLIDE_HOLLOW_CANVAS") in rules
    assert ("slide_02_clip.png", "LIVE_SLIDE_EDGE_CLIP") in rules
    assert all(f["file"] != "slide_03_clean.png" for f in sres["findings"])

    sheets = build_live_sweep_contact_sheets([hollow_p, clip_p, clean_p], tmp_path / "sheets", tile_w=320, tile_h=180, header_h=24)
    assert len(sheets) == 1
    assert Image.open(sheets[0]).size == (640, 408)

    # Editable .drawio mxGraph XML export
    spec = {
        "schema_version": "danqing.figure_spec.v1.0",
        "title": "Single-Source Triangle",
        "zones": [{"id": "z1", "label": "Compute"}, {"id": "z2", "label": "Compile"}],
        "nodes": [
            {"id": "n1", "zone": "z1", "label": "Fact Store"},
            {"id": "n2", "zone": "z2", "label": "Danqing + Wenshu"},
        ],
        "edges": [{"source": "n1", "target": "n2", "label": "SHA-256"}],
    }
    dio = export_figure_spec_to_drawio(spec, tmp_path / "arch.drawio")
    assert dio.is_file()
    root = ET.parse(dio).getroot()
    assert root.tag == "mxfile"
    cells = root.findall(".//mxCell")
    assert len(cells) >= 7
