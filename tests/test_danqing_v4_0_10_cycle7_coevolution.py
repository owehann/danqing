"""Danqing v4.0.10 Cycle-7 Visual Forensics Tests."""
from __future__ import annotations

import json
from pathlib import Path

import danqing
from danqing.svg_canvas_forensics import inspect_svg_canvas
from danqing.triad_contract import CONTRACT_VERSION
from danqing.visual_forensics_v321 import audit_canvas_footnote_and_inference_labels
from danqing.visual_hygiene import audit_visual_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_v4_0_10_version_and_contract() -> None:
    assert danqing.__version__ == "5.4.0"
    assert json.loads((REPO_ROOT / "plugin.json").read_text(encoding="utf-8"))["version"] == "5.4.0"
    assert 'version = "5.4.0"' in (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version: "5.4.0"' in (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert CONTRACT_VERSION == "5.4.0"


def test_undefined_footnote_glyph_positive_and_negative(tmp_path: Path) -> None:
    # v5.4.0 N3: Missing footnote definition -> HIGH TIER1_HARD_BLOCK_PROVEN
    svg_bad = tmp_path / "missing_fn.svg"
    svg_bad.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="400pt" height="200pt" viewBox="0 0 400 200">'
        '<text x="20" y="50" font-size="10">Cohort A†</text>'
        '<text x="20" y="80" font-size="10">Cohort B‡</text>'
        '<text x="20" y="110" font-size="10">Subgroup C§</text>'
        "</svg>",
        encoding="utf-8",
    )
    man_bad = inspect_svg_canvas(svg_bad, target_width_in=5.5)
    warns_bad = man_bad["advisory_warnings"]
    assert {w["glyph"] for w in warns_bad if w["rule_code"] == "UNDEFINED_FOOTNOTE_GLYPH"} == {"†", "‡", "§"}
    assert all(w["severity"] == "HIGH" for w in warns_bad if w["rule_code"] == "UNDEFINED_FOOTNOTE_GLYPH")
    assert all(w["evidence_tier"] == "TIER1_HARD_BLOCK_PROVEN" for w in warns_bad if w["rule_code"] == "UNDEFINED_FOOTNOTE_GLYPH")

    # Defined footnotes -> 0 UNDEFINED_FOOTNOTE_GLYPH warnings
    svg_ok = tmp_path / "defined_fn.svg"
    svg_ok.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="400pt" height="200pt" viewBox="0 0 400 200">'
        '<text x="20" y="50" font-size="10">Cohort A†</text>'
        '<text x="20" y="80" font-size="10">Cohort B‡</text>'
        '<text x="20" y="110" font-size="10">Subgroup C§</text>'
        '<text x="20" y="160" font-size="8">† Adjusted for baseline age</text>'
        '<text x="20" y="175" font-size="8">Note: ‡ exploratory; § pooled estimate</text>'
        "</svg>",
        encoding="utf-8",
    )
    man_ok = inspect_svg_canvas(svg_ok, target_width_in=5.5)
    assert not [w for w in man_ok["advisory_warnings"] if w["rule_code"] == "UNDEFINED_FOOTNOTE_GLYPH"]


def test_mixed_inference_level_ci_vs_p_positive_and_negative() -> None:
    bad_labels = [
        "HR 1.84 [1.12–3.05], P=0.18",
        "OR 0.45 [0.22-0.90], P=0.57",
        "1.84 [1.12–3.05], p=0.32",
    ]
    for lbl in bad_labels:
        hits = audit_canvas_footnote_and_inference_labels([lbl], file_name="slide.svg")
        m_hits = [h for h in hits if h["rule_code"] == "MIXED_INFERENCE_LEVEL_CI_VS_P"]
        assert m_hits, f"Expected MIXED_INFERENCE_LEVEL_CI_VS_P for {lbl!r}"
        assert m_hits[0]["severity"] == "WARNING"
        assert m_hits[0]["evidence_tier"] == "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT"

    ok_labels = [
        "HR 1.84 [1.12–3.05], P=0.18 (clone-level vs patient-level)",
        "HR 1.84 [1.12–3.05], P=0.01",
        "HR 1.12 [0.96–1.30], P=0.18",
        "AUROC 0.72 [0.61–0.83], P=0.45",
        "Spearman ρ 0.42 [0.15–0.64], P=0.22",
        "Cohort mean diff 0.30 [0.10–0.50], P=0.40",
    ]
    for lbl in ok_labels:
        hits = audit_canvas_footnote_and_inference_labels([lbl], file_name="slide.svg")
        assert not [h for h in hits if h["rule_code"] == "MIXED_INFERENCE_LEVEL_CI_VS_P"], (
            f"Unexpected FP for {lbl!r}: {hits}"
        )


def test_audit_visual_bundle_surfaces_advisory_warnings_non_blocking(tmp_path: Path) -> None:
    figs = tmp_path / "figs"
    figs.mkdir()
    (figs / "panel.canvas.json").write_text(
        json.dumps(
            {
                "output_file": "panel.png",
                "fig_height_in": 4.0,
                "canvas_strings": ["Arm A†", "HR 2.1 [1.2–3.8], P=0.24"],
            }
        ),
        encoding="utf-8",
    )
    rep = audit_visual_bundle(scripts=[], images=[], figures_dir=figs, serial=True)
    warn_codes = {w["rule_code"] for w in rep["advisory_warnings"]}
    assert "UNDEFINED_FOOTNOTE_GLYPH" in warn_codes
    assert "MIXED_INFERENCE_LEVEL_CI_VS_P" in warn_codes
    assert rep["warning_count"] == 2
    # v5.4.0 N3: UNDEFINED_FOOTNOTE_GLYPH is now HIGH/TIER1 so undefined '†' rejects the bundle
    assert rep["passed"] is False
    assert rep["verdict"] == "VISUAL-REJECTED"
