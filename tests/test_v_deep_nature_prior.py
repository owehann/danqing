"""Tests for Danqing V-Deep empirical Nature/Cell vector-PDF physics priors & visual kernel."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from danqing.nature_prior import (
    audit_pdf_against_journal_prior,
    compute_saliency_focus_score,
    load_journal_vector_prior,
)
from recipes.core.theme_danqing import format_sci_pvalue, humanize_label
from recipes.distribution.raincloud_diff import render_raincloud_diff


def test_distilled_nature_and_cell_priors_loaded() -> None:
    nat = load_journal_vector_prior("nature")
    cell = load_journal_vector_prior("cell")
    assert nat["n_pdfs"] >= 15
    assert cell["n_pdfs"] >= 8
    assert nat["editorial_sans_fraction"]["p50"] >= 0.80
    assert 0.25 <= nat["stroke_width_pt"]["p50"] <= 0.70
    assert nat["bold_text_fraction"]["p50"] <= 0.15


def test_scientific_typography_formatters() -> None:
    p_tiny = format_sci_pvalue(3.26e-8)
    assert "e-" not in p_tiny.lower()
    assert "× 10" in p_tiny
    assert humanize_label("Vertex_cognition") == "Vertex cognition"
    assert humanize_label("Num. Lesions") == "No. Lesions"


def test_vector_physics_audit_separates_amateur_from_vdeep_nature(tmp_path: Path) -> None:
    # 1. Build an intentionally amateur Matplotlib PDF (DejaVu Sans, bold axes, thick 1.8pt lines, e-04, snake_case)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "axes.linewidth": 1.8,
            "pdf.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(8.0, 5.5), dpi=150)
    ax.bar(["Group_A", "Group_B"], [1.2, 2.8], color=["#FF0000", "#0000FF"])
    ax.set_xlabel("raw_group_name", fontweight="bold", fontsize=12)
    ax.set_ylabel("raw_metric_value", fontweight="bold", fontsize=12)
    ax.set_title("Giant Bold Title (P = 2.4e-04)", fontweight="bold", fontsize=15)
    amateur_pdf = tmp_path / "amateur.pdf"
    amateur_png = tmp_path / "amateur.png"
    fig.savefig(amateur_pdf)
    fig.savefig(amateur_png, dpi=150)
    plt.close(fig)

    # 2. Build a V-Deep Nature-profile Danqing PDF
    csv_p = tmp_path / "demo.csv"
    rng = np.random.default_rng(42)
    pd.DataFrame(
        {
            "group": ["Control"] * 12 + ["Treated"] * 12,
            "value": np.concatenate([rng.normal(0.3, 0.15, 12), rng.normal(0.75, 0.15, 12)]),
        }
    ).to_csv(csv_p, index=False)
    vdeep_pref = tmp_path / "vdeep_raincloud"
    render_raincloud_diff(csv_p, vdeep_pref, mode="paper", profile="nature", panel_tag="a")

    am_res = audit_pdf_against_journal_prior(amateur_pdf, profile="nature", png_path=amateur_png)
    vd_res = audit_pdf_against_journal_prior(
        vdeep_pref.with_suffix(".pdf"), profile="nature", png_path=vdeep_pref.with_suffix(".png")
    )

    assert am_res["metrics"]["dejavu_fraction"] > 0.5
    assert len(am_res["metrics"]["e_notation_leaks"]) >= 1
    assert len(am_res["metrics"]["raw_snake_case_leaks"]) >= 1
    assert vd_res["metrics"]["dejavu_fraction"] < 0.1
    assert len(vd_res["metrics"]["e_notation_leaks"]) == 0
    assert vd_res["publication_physics_score"] > am_res["publication_physics_score"] + 15.0

    sal = compute_saliency_focus_score(vdeep_pref.with_suffix(".png"))
    assert 0.0 <= sal["data_region_saliency_share"] <= 1.0


def test_plate_composer_4modality_vector_svgs_and_typst(tmp_path: Path) -> None:
    import shutil
    from danqing.plate_composer import (
        compose_typst_plate,
        render_biorender_workflow_svg,
        render_cv_pipeline_svg,
        render_euler_venn_svg,
        render_neural_multimodal_svg,
    )

    s_b = render_euler_venn_svg(tmp_path / "b.svg")
    s_e = render_neural_multimodal_svg(tmp_path / "e.svg")
    s_f = render_cv_pipeline_svg(tmp_path / "f.svg")
    s_w = render_biorender_workflow_svg(tmp_path / "w.svg", kind="bottom_facs_rnaseq")
    for p in (s_b, s_e, s_f, s_w):
        txt = p.read_text(encoding="utf-8")
        assert "<svg" in txt and len(txt) > 500

    if shutil.which("typst"):
        res = compose_typst_plate(
            '#stack(dir: ttb, spacing: 2mm, image("b.svg", width: 54mm), image("f.svg", width: 62mm))',
            tmp_path / "plate.pdf",
            tmp_path / "plate.png",
            work_dir=tmp_path,
            width_mm=180.0,
            height_mm=140.0,
            dpi=150,
        )
        assert Path(res["pdf"]).exists() and Path(res["pdf"]).stat().st_size > 2000
        assert Path(res["png"]).exists() and Path(res["png"]).stat().st_size > 2000
