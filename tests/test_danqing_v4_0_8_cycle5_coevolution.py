"""Triad v4.0.8 Cycle-5 Co-Evolution Regression Tests (`danqing`)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import danqing
from danqing.image_forensics import verify_slides_sync
from danqing.mpl import savefig_verified
from danqing.visual_forensics_v321 import audit_script_v342_r27_iron_laws
from danqing.visual_hygiene import audit_visual_bundle


def test_v4_0_8_version_consistency() -> None:
    root = Path(__file__).resolve().parent.parent
    assert danqing.__version__ == "4.0.10"
    assert json.loads((root / "plugin.json").read_text(encoding="utf-8"))["version"] == "4.0.10"
    assert 'version = "4.0.10"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version: "4.0.10"' in (root / "CITATION.cff").read_text(encoding="utf-8")


def test_verify_slides_sync_machine_readable_lock_receipt(tmp_path: Path) -> None:
    slides_dir = tmp_path / "slides"
    plates_dir = tmp_path / "plates"
    slides_dir.mkdir()
    plates_dir.mkdir()

    arr = np.full((120, 200, 3), 255, dtype=np.uint8)
    arr[20:40, 30:170] = [43, 89, 195]
    arr[60:80, 50:120] = [214, 64, 69]
    Image.fromarray(arr).save(plates_dir / "S02_plate.png")
    Image.fromarray(arr).save(slides_dir / "slide_02.png")

    res_ok = verify_slides_sync(slides_dir, plates_dir)
    assert res_ok["status"] == "SLIDES-SYNCED"
    assert res_ok["slide_sync_status"] == "SLIDES-SYNCED"
    assert res_ok["sync_verified_zero_ink_diff"] is True
    assert res_ok["zero_ink_diff_slides"] == 1
    assert res_ok["slides_synced_count"] == 1

    # Small drift within max_ink_diff_px tolerance passes sync, yet zero_ink_diff MUST be False
    arr_mod = arr.copy()
    arr_mod[96:104, 130:138] = [0, 0, 0]
    Image.fromarray(arr_mod).save(slides_dir / "slide_02.png")
    res_tol = verify_slides_sync(slides_dir, plates_dir, max_ink_diff_px=5000)
    assert res_tol["slide_sync_status"] == "SLIDES-SYNCED", res_tol
    assert res_tol["max_observed_ink_diff_px"] > 0
    assert res_tol["sync_verified_zero_ink_diff"] is False
    assert res_tol["zero_ink_diff_slides"] == 0

    # Strict 0 px threshold fails sync and marks both lock flags non-clean
    res_bad = verify_slides_sync(slides_dir, plates_dir, max_ink_diff_px=0)
    assert res_bad["slide_sync_status"] == "SLIDES-OUT-OF-SYNC"
    assert res_bad["sync_verified_zero_ink_diff"] is False
    assert res_bad["slides_synced_count"] == 0


def test_paired_dual_metric_lollipop_passes_while_mixed_single_axis_fails(tmp_path: Path) -> None:
    # 1. S11-style dual-axis paired lollipop: SEPARATE left/right subplots sharing y-axis (`sharey=True`)
    labels = ["Raw log2", "Median norm", "PC1 resid", "Ratio pair"]
    pc1_r2 = [0.68, 0.42, 0.14, 0.03]
    icc_vals = [0.31, 0.52, 0.74, 0.89]
    y = np.arange(len(labels))

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    ax_l.hlines(y, 0, pc1_r2, color="#2B59C3", linewidth=1.6)
    ax_l.scatter(pc1_r2, y, color="#2B59C3", s=28, zorder=3)
    ax_l.set_yticks(y)
    ax_l.set_yticklabels(labels)
    ax_l.set_xlim(0, 0.85)
    ax_l.set_xlabel("PC1 R² (variance explained)", fontsize=8.5)
    ax_l.set_title("Dilution PC1", fontsize=9.2, fontweight="bold")

    ax_r.hlines(y, 0, icc_vals, color="#D64045", linewidth=1.6)
    ax_r.scatter(icc_vals, y, color="#D64045", s=28, zorder=3)
    ax_r.set_xlim(0, 1.0)
    ax_r.set_xlabel("ICC (replicate stability)", fontsize=8.5)
    ax_r.set_title("Replicate ICC", fontsize=9.2, fontweight="bold")
    fig.subplots_adjust(left=0.18, right=0.97, top=0.84, bottom=0.22, wspace=0.16)

    out_png = tmp_path / "S11_paired_dual_metric_lollipop.png"
    savefig_verified(fig, out_png, target_width_in=7.0, dpi=150, strict=True)
    plt.close(fig)

    vis_rep = audit_visual_bundle(figures_dir=tmp_path, serial=True)
    assert vis_rep["verdict"] == "VISUAL-CLEAN", f"Unexpected visual findings: {vis_rep}"

    good_script = tmp_path / "render_s11_ok.py"
    good_src = (
        "import matplotlib.pyplot as plt\n"
        "from danqing.mpl import savefig_verified\n"
        "fig, (ax_l, ax_r) = plt.subplots(1, 2, sharey=True)\n"
        "ax_l.set_xlabel('PC1 R²')\n"
        "ax_r.set_xlabel('ICC')\n"
        "savefig_verified(fig, 'out.png', strict=True)\n"
    )
    good_script.write_text(good_src, encoding="utf-8")
    good_findings = audit_script_v342_r27_iron_laws(good_src, ast.parse(good_src), good_script)
    assert [f for f in good_findings if f["rule_code"] == "MIXED_UNIT_SINGLE_AXIS"] == []

    # 2. Negative control: mixing PC1 R² and ICC onto a SINGLE axis MUST trigger CRITICAL MIXED_UNIT_SINGLE_AXIS
    bad_script = tmp_path / "render_s11_mixed_bad.py"
    bad_src = (
        "import matplotlib.pyplot as plt\n"
        "from danqing.mpl import savefig_verified\n"
        "fig, ax = plt.subplots()\n"
        "ax.set_xlabel('PC1 R² / ICC score')\n"
        "savefig_verified(fig, 'out.png', strict=True)\n"
    )
    bad_script.write_text(bad_src, encoding="utf-8")
    bad_findings = audit_script_v342_r27_iron_laws(bad_src, ast.parse(bad_src), bad_script)
    mixed_hits = [f for f in bad_findings if f["rule_code"] == "MIXED_UNIT_SINGLE_AXIS"]
    assert len(mixed_hits) == 1 and mixed_hits[0]["severity"] == "CRITICAL"
