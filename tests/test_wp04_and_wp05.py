"""Unit tests for WP04 (5-axis perceptual/print/comfort color compiler & manuscript bundle) and WP05 (TrueType glyph metrics & IEEE/ACS/APS/AGU specs)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from danqing.color_science import ciede2000_matrix, hex_to_srgb01, simulate_cvd
from danqing.ir import ContinuousScale, EvidenceRegion, SemanticEntity
from danqing.layout.compiler import TypographyConfig, compile_modular_scene
from danqing.layout.gates import run_layout_gates
from danqing.layout.ir import ROIOverlaySpec
from danqing.layout.parser import parse_svg_panel
from danqing.layout.specs import JOURNAL_FAMILIES, JOURNAL_SPECS, get_font_metrics_backend, measure_text_mm
from danqing.manuscript_matcher import match_manuscript_palettes
from danqing.palettes import expand_glasbey_in_hull, get_palette
from danqing.solver import evaluate_gates, solve_manuscript_bundle, solve_scene_colors

REPO_ROOT = Path(__file__).resolve().parents[1]
PANELS_DIR = REPO_ROOT / "bench" / "layout_panels"


@dataclass
class _MockScene:
    entities: dict[str, SemanticEntity]
    continuous_scales: dict[str, ContinuousScale] = field(default_factory=dict)
    evidence_regions: list[EvidenceRegion] = field(default_factory=list)


def _load_layout_panels():
    manifest = json.loads((PANELS_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    out = []
    for m in manifest:
        roi = ROIOverlaySpec(**m["default_roi"]) if m.get("default_roi") else None
        out.append(
            parse_svg_panel(
                (PANELS_DIR / m["filename"]).read_bytes(),
                panel_id=m["panel_id"],
                title_hint=m["title"],
                category_badge=m["category"],
                source_citation=m["source"],
                force_locked_special=m["locked_special"],
                default_roi=roi,
            )
        )
    return out


@pytest.mark.parametrize("total_k", [16, 24])
def test_multiaxis_expand_glasbey_in_hull(total_k: int) -> None:
    """5-axis hull expansion preserves normal, CVD (deutan/protan/tritan), and monochrome print separation."""
    seeds = list(get_palette("petroff10").colors)
    expanded = expand_glasbey_in_hull(seeds, total_k)
    assert len(expanded) == total_k
    assert len(set(expanded)) == total_k

    arr = np.stack([hex_to_srgb01(h) for h in expanded], axis=0)
    triu = np.triu_indices(total_k, k=1)

    m_norm = ciede2000_matrix(arr)[triu]
    m_deut = ciede2000_matrix(simulate_cvd(arr, "deutan", 1.0))[triu]
    m_prot = ciede2000_matrix(simulate_cvd(arr, "protan", 1.0))[triu]
    m_gray_full = ciede2000_matrix(simulate_cvd(arr, "grayscale", 1.0))

    assert float(m_norm.min()) >= 10.0
    assert float(m_deut.min()) >= 5.0
    assert float(m_prot.min()) >= 5.0
    # Newly expanded colors (indices >= len(seeds)) must maintain non-trivial monochrome luminance separation
    n_seed = len(seeds)
    added_gray = np.concatenate(
        [
            m_gray_full[n_seed:, :n_seed].ravel(),
            m_gray_full[n_seed:, n_seed:][np.triu_indices(total_k - n_seed, k=1)],
        ]
    )
    assert float(added_gray.min()) >= 0.4


def test_evaluate_gates_multiaxis_fields() -> None:
    """evaluate_gates exposes grayscale print ΔE, visual comfort index, and scale-vs-category separation."""
    ents = {
        "e1": SemanticEntity("e1", "Control", "Panel A", ["Panel A"], ["g1"], "#4E79A7", "#4E79A7"),
        "e2": SemanticEntity("e2", "Treated", "Panel A", ["Panel A"], ["g2"], "#C85A53", "#C85A53"),
    }
    calm_diag = evaluate_gates(
        ents,
        {"e1": "#4E79A7", "e2": "#C85A53"},
        "panel_scoped",
        scale_stops={"s1": ["#F2F6F7", "#2E6F95", "#163554"]},
    )
    assert "min_de2000_grayscale" in calm_diag
    assert calm_diag["min_de2000_grayscale"] > 0.0
    assert 80.0 <= calm_diag["visual_comfort_index"] <= 100.0
    assert calm_diag["scale_vs_category_min_de"] is not None
    assert calm_diag["scale_vs_category_min_de"] > 5.0

    # Harsh neon colors must score strictly lower on visual_comfort_index
    neon_diag = evaluate_gates(ents, {"e1": "#00FF00", "e2": "#FF00FF"}, "panel_scoped")
    assert neon_diag["visual_comfort_index"] < calm_diag["visual_comfort_index"] - 10.0


def test_solve_manuscript_bundle_cross_figure_consistency() -> None:
    """solve_manuscript_bundle enforces 100% identical hexes for shared semantic factors across figures."""
    fig1 = _MockScene(
        entities={
            "f1_a": SemanticEntity("f1_a", "Vehicle", "Panel A", ["Panel A"], ["g1"], "#1F77B4", "#1F77B4"),
            "f1_b": SemanticEntity("f1_b", "Drug_X", "Panel A", ["Panel A"], ["g2"], "#FF7F0E", "#FF7F0E"),
            "f1_c": SemanticEntity("f1_c", "Biomarker_1", "Panel B", ["Panel B"], ["g3"], "#2CA02C", "#2CA02C"),
        }
    )
    fig2 = _MockScene(
        entities={
            "f2_a": SemanticEntity("f2_a", "Drug_X", "Panel A", ["Panel A"], ["g4"], "#9467BD", "#9467BD"),
            "f2_b": SemanticEntity("f2_b", "Vehicle", "Panel A", ["Panel A"], ["g5"], "#8C564B", "#8C564B"),
            "f2_c": SemanticEntity("f2_c", "Cohort_B", "Panel A", ["Panel A"], ["g6"], "#E377C2", "#E377C2"),
        }
    )

    bundle = solve_manuscript_bundle({"fig1": fig1, "fig2": fig2}, style_id="okabe_ito")
    md = bundle["manuscript_diagnostics"]
    assert md["figure_count"] == 2
    assert md["shared_factor_count"] == 2
    assert md["cross_figure_consistency_rate"] == 1.0

    r1 = bundle["per_figure"]["fig1"]
    r2 = bundle["per_figure"]["fig2"]
    assert r1.entity_hex["f1_a"] == r2.entity_hex["f2_b"]  # Vehicle identical across figures
    assert r1.entity_hex["f1_b"] == r2.entity_hex["f2_a"]  # Drug_X identical across figures
    assert r2.entity_hex["f2_c"] not in (r2.entity_hex["f2_a"], r2.entity_hex["f2_b"])


@pytest.mark.parametrize(
    "preset,brief",
    [
        ("physics_materials", "Condensed matter XRD spectra and SEM phase diagram"),
        ("chemistry", "Catalysis NMR reaction kinetics ACS"),
        ("earth_climate", "Global surface temperature anomaly EGU"),
        ("cs_engineering", "Transformer ablation benchmark IEEE CVPR"),
    ],
)
def test_multidisciplinary_manuscript_matcher_presets(preset: str, brief: str) -> None:
    """New non-biomedical presets and domain briefs return 3 valid distinct recommendations."""
    res = match_manuscript_palettes(required_k=5, has_continuous=True, preset=preset, brief=brief)
    recs = res["recommendations"]
    assert len(recs) == 3
    ids = [r["palette_id"] for r in recs]
    assert len(set(ids)) == 3


def test_truetype_glyph_metrics_backend_and_ordering() -> None:
    """Layout specs must use real TrueType font metrics with accurate physical glyph widths."""
    assert get_font_metrics_backend("Arial", bold=False) == "truetype_freetype"
    w_empty, h_empty = measure_text_mm("", 10.0, font_family="Arial")
    w_i, h_i = measure_text_mm("i", 10.0, font_family="Arial")
    w_w, h_w = measure_text_mm("W", 10.0, font_family="Arial")
    w_reg, _ = measure_text_mm("Nature Communications", 10.0, bold=False, font_family="Arial")
    w_bold, _ = measure_text_mm("Nature Communications", 10.0, bold=True, font_family="Arial")

    assert w_empty == 0.0
    assert w_w > w_i > 0.0
    assert w_bold >= w_reg > 10.0
    assert 1.8 <= h_w <= 3.2


@pytest.mark.parametrize(
    "journal_id,panel_count",
    [
        ("ieee_1col", 3),
        ("ieee_2col", 9),
        ("acs_1col", 3),
        ("acs_2col", 9),
        ("aps_1col", 3),
        ("aps_2col", 9),
        ("agu_1col", 3),
        ("agu_full", 9),
    ],
)
def test_multidisciplinary_journal_specs_pass_all_gates(journal_id: str, panel_count: int) -> None:
    """All 4 new IEEE/ACS/APS/AGU journal families pass all 9 deterministic L0-L8 gates."""
    fam_ids = {f["family_id"] for f in JOURNAL_FAMILIES}
    assert {"ieee", "acs", "aps", "agu"}.issubset(fam_ids)

    panels = _load_layout_panels()[:panel_count]
    cfg = TypographyConfig(journal_id=journal_id, layout_mode="auto_bento")
    scene = compile_modular_scene(panels, cfg)
    assert abs(scene.width_mm - JOURNAL_SPECS[journal_id].width_mm) < 1e-3
    audit = run_layout_gates(scene, panels)
    assert audit["all_passed"], f"Failed gates for {journal_id}: {audit['gates']}"
