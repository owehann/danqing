from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from danqing.mpl import extract_figure_canvas_manifest, savefig_verified
from danqing.visual_hygiene import audit_plotting_script, check_species_symbol_coherence


def test_savefig_verified_writes_canvas_manifest_for_clean_figure(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=150)
    ax.plot([0, 1, 2], [1.0, 2.0, 3.0], label="FCGR3A / FCGR3B")
    ax.set_title("Human TCGA-LIHC Cohort Validation", fontsize=11, fontweight="bold")
    ax.set_xlabel("Distance (um)", fontsize=9.5)
    ax.set_ylabel("Expression", fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    ax.legend(fontsize=8.5)

    out_png = tmp_path / "clean_slide.png"
    manifest = savefig_verified(fig, out_png, target_width_in=9.2, slide_num=12)
    plt.close(fig)

    assert out_png.exists()
    manifest_file = tmp_path / "clean_slide.png.canvas.json"
    assert manifest_file.exists()
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "danqing.canvas_manifest.v1.0"
    assert loaded["slide_num"] == 12
    assert loaded["strict_passed"] is True
    assert "Human TCGA-LIHC Cohort Validation" in loaded["canvas_strings"]
    assert manifest["min_eff_pt_observed"] >= 7.0


def test_savefig_verified_blocks_mouse_gene_in_human_figure(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=150)
    ax.bar(["FCGR4", "HAVCR2"], [1.2, 0.8])
    ax.set_title("Human HCC GSE202069 Cohort", fontsize=11, fontweight="bold")
    ax.tick_params(labelsize=8.5)

    out_png = tmp_path / "bad_species.png"
    with pytest.raises(ValueError, match="SPECIES_ORTHOLOG_MISMATCH|FCGR4"):
        savefig_verified(fig, out_png, target_width_in=9.2, strict=True)
    plt.close(fig)
    assert not out_png.exists()


def test_savefig_verified_blocks_small_projected_font_and_cjk(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.0, 5.2), dpi=150)
    ax.text(0.5, 0.5, "Tiny text", fontsize=5.0)
    ax.set_title("Valid Title", fontsize=11)
    out_png = tmp_path / "tiny_font.png"
    with pytest.raises(ValueError, match="Projected font below floor"):
        savefig_verified(fig, out_png, target_width_in=9.2, min_eff_pt=7.0, strict=True)
    plt.close(fig)
    assert not out_png.exists()

    fig2, ax2 = plt.subplots(figsize=(10.0, 5.2), dpi=150)
    ax2.set_title("中文漏出标题", fontsize=11)
    out_png2 = tmp_path / "cjk.png"
    with pytest.raises(ValueError, match="CJK"):
        savefig_verified(fig2, out_png2, target_width_in=9.2, strict=True)
    plt.close(fig2)


def test_species_coherence_allows_explicit_ortholog_comparison() -> None:
    hits = check_species_symbol_coherence(
        [("title", "Mouse Fcgr4 <-> Human FCGR3A/FCGR3B Ortholog Validation (TCGA-LIHC)")],
        combined_context=True,
    )
    assert hits == []


def test_multi_function_axis_name_isolation(tmp_path: Path) -> None:
    script = tmp_path / "multi_slide_render.py"
    script.write_text(
        "\n".join(
            [
                "import matplotlib.pyplot as plt",
                "def render_slide1():",
                "    fig, axB = plt.subplots(figsize=(10.0, 5.2))",
                "    axB.barh([0, 1], [10.0, 20.0])",
                "    axB.set_xlim(0.0, 25.0)",
                "def render_slide2():",
                "    fig, axB = plt.subplots(figsize=(10.0, 5.2))",
                "    axB.scatter([1.0, 2.0], [3.0, 4.0])",
                "    axB.set_xlim(0.45, 2.6)",
                "def render_slide91():",
                "    fig, ax_f = plt.subplots(figsize=(10.0, 5.2))",
                "    ax_f.barh([0, 1], [42.0, 61.0])",
                "    ax_f.set_xlim(35.0, 67.5)",
            ]
        ),
        encoding="utf-8",
    )
    res = audit_plotting_script(script, target_width_in=9.2)
    bar_traps = [f for f in res["findings"] if f.get("rule_code") == "NONZERO_BAR_BASELINE_TRAP"]
    assert len(bar_traps) == 1
    assert "render_slide91" in bar_traps[0]["detail"]
    assert "ax_f.barh" in bar_traps[0]["detail"]
