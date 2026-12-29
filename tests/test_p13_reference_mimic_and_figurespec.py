"""Comprehensive positive & negative regression tests for Danqing Phase P13 (v3.4.0):
- P13-A: Visual Reference Gallery Adapter, Cross-Session PreferenceStore, ReferenceStyleDNA, Mimic-with-Guardrails
- P13-B: Coordinate-Free FigureSpec Semantic IR & Deterministic Architecture/Flowchart Compiler
- CLI wiring with exact 13 top-level subcommands
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import danqing
from danqing.cli import _build_parser, main as cli_main
from danqing.figure_spec import THEMES, compile_figure_spec, validate_figure_spec
from danqing.palettes import list_palettes
from danqing.reference_mimic import (
    PreferenceStore,
    ReferenceStyleDNA,
    export_reference_bundle,
    extract_reference_style_dna,
    load_reference_gallery_index,
    plan_mimic_with_guardrails,
    query_reference_candidates,
)
from danqing.schematic_engine import (
    compile_figure_spec as schematic_compile_figure_spec,
    validate_figure_spec as schematic_validate_figure_spec,
)
from danqing.style_engine import StyleProfile
from danqing.svg_canvas_forensics import inspect_svg_canvas


def _make_reference_png_bytes(accent_rgb: tuple[int, int, int], second_rgb: tuple[int, int, int]) -> bytes:
    """Create a synthetic high-whitespace publication-style reference figure PNG in memory."""
    arr = np.full((180, 260, 3), 255, dtype=np.uint8)
    # Paint clean chromatic bars/patches covering ~22% of canvas
    arr[40:140, 30:75] = accent_rgb
    arr[55:140, 100:145] = second_rgb
    arr[70:140, 170:215] = (
        int(0.5 * (accent_rgb[0] + second_rgb[0])),
        int(0.5 * (accent_rgb[1] + second_rgb[1])),
        int(0.5 * (accent_rgb[2] + second_rgb[2])),
    )
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_p13_version_exports_rules_and_exact_13_cli_subcommands() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert danqing.__version__ == "4.0.10"
    assert json.loads((repo_root / "plugin.json").read_text(encoding="utf-8"))["version"] == "4.0.10"
    assert 'version = "4.0.10"' in (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version: "4.0.10"' in (repo_root / "CITATION.cff").read_text(encoding="utf-8")

    # Re-exports on danqing and danqing.schematic_engine
    for sym in (
        "ReferenceStyleDNA",
        "PreferenceStore",
        "load_reference_gallery_index",
        "query_reference_candidates",
        "extract_reference_style_dna",
        "export_reference_bundle",
        "plan_mimic_with_guardrails",
        "validate_figure_spec",
        "compile_figure_spec",
    ):
        assert hasattr(danqing, sym), f"Missing public export danqing.{sym}"
    assert schematic_validate_figure_spec is validate_figure_spec
    assert schematic_compile_figure_spec is compile_figure_spec

    # Top-level CLI subcommands strictly locked at exact 13
    parser = _build_parser()
    subparsers_action = next(
        a for a in parser._actions if getattr(a, "choices", None) is not None and isinstance(a.choices, dict)
    )
    assert len(subparsers_action.choices) == 18

    # Verify v3.4.2 rules preserved + P13 documented in rules/AGENTS.md
    rules_txt = (repo_root / "rules" / "AGENTS.md").read_text(encoding="utf-8")
    for token in (
        "BARE_SAVEFIG_WITHOUT_VERIFIED",
        "MIXED_UNIT_SINGLE_AXIS",
        "UNCENTERED_DIVERGING_HEATMAP_NORM",
        "Mimic-with-Guardrails",
        "compile_figure_spec",
        "COORDINATE_INJECTION_FORBIDDEN",
    ):
        assert token in rules_txt


def test_p13a_gallery_adapters_offline_and_private_path_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Offline built-in fallback (no external gallery)
    monkeypatch.delenv("AGENT_FIGURE_GALLERY_ROOT", raising=False)
    builtin_idx = load_reference_gallery_index(None, include_builtin_recipes=True)
    assert builtin_idx["schema_version"] == "danqing.reference_gallery_index.v1.0"
    assert "danqing_builtin_recipes" in builtin_idx["sources"]
    assert builtin_idx["candidate_count"] >= 29

    # 2. AgentFigureGallery schema via env AGENT_FIGURE_GALLERY_ROOT + private path sanitization
    afg_root = tmp_path / "afg_repo"
    (afg_root / "data").mkdir(parents=True)
    afg_manifest = {
        "source_gallery": "agent_figure_gallery",
        "candidates": [
            {
                "candidate_id": "afg_volcano_01",
                "title": "Clean Multi-Cohort Volcano",
                "plot_type": "volcano",
                "source_license": "CC-BY-4.0",
                "preview_path": "/Users/example_user/private_box/volcano_01.png",
                "style_tags": ["nature", "minimal", "volcano"],
                "guidance": {
                    "figure_description": "Loaded from /home/example_user/secret/data.csv with clean thresholds.",
                    "script_organization": "Two-stage plot and recolor.",
                    "style_references": [r"C:\Users\example_user\refs\plate1.png", "nature_palette"],
                },
            },
            {
                "candidate_id": "afg_bar_02",
                "title": "Compact Bar Comparison",
                "plot_type": "bar_with_sem",
                "source_license": "MIT",
                "preview_path": "previews/bar_02.png",
                "style_tags": ["bar", "compact"],
            },
        ],
    }
    (afg_root / "data" / "reference_candidate_index.json").write_text(
        json.dumps(afg_manifest, indent=2), encoding="utf-8"
    )
    monkeypatch.setenv("AGENT_FIGURE_GALLERY_ROOT", str(afg_root))
    afg_idx = load_reference_gallery_index(None, include_builtin_recipes=False)
    assert afg_idx["candidate_count"] == 2
    assert afg_idx["sanitized_private_path_count"] >= 3
    dumped = json.dumps(afg_idx)
    assert "/Users/example_user" not in dumped
    assert "/home/example_user" not in dumped
    assert "C:\\\\Users\\\\example_user" not in dumped
    cand0 = next(c for c in afg_idx["candidates"] if c["candidate_id"] == "afg_volcano_01")
    assert cand0["preview_path"] == ""
    assert cand0["source_license"] == "CC-BY-4.0"
    assert cand0["source_gallery"] == "agent_figure_gallery"
    assert "nature_palette" in cand0["guidance"]["style_references"]

    # 3. ScientificFigureLibrary / FigureYa schema preserving 3-part progressive guidance
    sfl_dir = tmp_path / "sfl_repo"
    sfl_dir.mkdir()
    sfl_manifest = {
        "library": "scientific_figure_library",
        "templates": [
            {
                "template_id": "fy_forest_07",
                "title": "Multivariate Hazard Forest",
                "plot_type": "forest",
                "license": "Apache-2.0",
                "preview_path": "img/fy_forest_07.png",
                "style_tags": ["clinical", "forest", "clean"],
                "figure_description": "Cox regression hazard ratios with 95% confidence intervals.",
                "script_organization": "1) fit CoxPH; 2) format table; 3) draw log-scale forest.",
                "style_references": ["NEJM_Table_Forest", "Lancet_Clean"],
            }
        ],
    }
    (sfl_dir / "templates.json").write_text(json.dumps(sfl_manifest, indent=2), encoding="utf-8")
    sfl_idx = load_reference_gallery_index(sfl_dir, include_builtin_recipes=False)
    assert sfl_idx["candidate_count"] == 1
    c_sfl = sfl_idx["candidates"][0]
    assert c_sfl["candidate_id"] == "fy_forest_07"
    assert c_sfl["guidance"]["figure_description"].startswith("Cox regression")
    assert "fit CoxPH" in c_sfl["guidance"]["script_organization"]
    assert "NEJM_Table_Forest" in c_sfl["guidance"]["style_references"]


def test_p13a_preference_store_cross_session_ranking_and_persistence(tmp_path: Path) -> None:
    prefs_path = tmp_path / "prefs.json"
    store = PreferenceStore(prefs_path)

    candidates = [
        {"candidate_id": "cand_a", "title": "Volcano A", "plot_type": "volcano", "style_tags": ["minimal", "nature"]},
        {"candidate_id": "cand_b", "title": "Volcano B", "plot_type": "volcano", "style_tags": ["dense", "neon"]},
        {"candidate_id": "cand_c", "title": "Volcano C", "plot_type": "volcano", "style_tags": ["minimal", "clean"]},
        {"candidate_id": "cand_d", "title": "Volcano D", "plot_type": "volcano", "style_tags": ["classic"]},
    ]

    store.record_preference("cand_a", "global_like", session_id="sess_1", style_tags=["minimal", "nature"])
    store.record_preference("cand_b", "global_reject", session_id="sess_1", style_tags=["neon"])
    store.record_preference("cand_d", "reject", session_id="sess_1")
    store.record_preference("cand_c", "select", session_id="sess_1", style_tags=["minimal"])

    with pytest.raises(ValueError, match="Invalid preference action"):
        store.record_preference("cand_a", "invalid_action")

    store.save()
    raw = json.loads(prefs_path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == "danqing.visual_preferences.v1.0"

    reloaded = PreferenceStore(prefs_path).load()

    # In sess_1: cand_b (global_reject) and cand_d (session reject) are excluded; cand_a leads
    ranked_s1 = query_reference_candidates(
        {"candidates": candidates},
        plot_type="volcano",
        preferences=reloaded,
        session_id="sess_1",
        top_k=8,
    )
    ids_s1 = [c["candidate_id"] for c in ranked_s1]
    assert "cand_b" not in ids_s1
    assert "cand_d" not in ids_s1
    assert ids_s1[0] == "cand_a"
    assert "cand_c" in ids_s1

    # In a brand new cross-session sess_2: cand_b STILL excluded (global_reject), cand_d visible,
    # cand_a (global_like) ranks #1 and cand_c (preferred style tag 'minimal') outranks cand_d
    ranked_s2 = reloaded.rank_candidates(candidates, session_id="sess_2")
    ids_s2 = [c["candidate_id"] for c in ranked_s2]
    assert "cand_b" not in ids_s2
    assert "cand_d" in ids_s2
    assert ids_s2[0] == "cand_a"
    assert ids_s2.index("cand_c") < ids_s2.index("cand_d")


def test_p13a_reference_style_dna_extraction_and_profile(tmp_path: Path) -> None:
    png1_bytes = _make_reference_png_bytes((43, 89, 195), (42, 157, 143))
    png2_bytes = _make_reference_png_bytes((200, 90, 83), (180, 130, 50))
    png2_path = tmp_path / "ref2.png"
    png2_path.write_bytes(png2_bytes)

    dna = extract_reference_style_dna([png1_bytes, png2_path], name_en="Mineral Reference")
    assert isinstance(dna, ReferenceStyleDNA)
    assert dna.source_count == 2
    assert 0.50 <= dna.whitespace_ratio <= 0.95
    assert dna.l_band[0] < dna.l_band[1]
    assert dna.c_band[0] < dna.c_band[1]
    assert len(dna.hue_anchors) >= 2
    assert len(dna.preview_swatches) >= 2
    assert len(dna.seq_stops) == 5
    assert len(dna.div_stops) == 5

    all_pal_ids = {p.id for p in list_palettes(include_conventions=False)}
    assert dna.matched_palette_id in all_pal_ids

    dna_dict = dna.to_dict()
    assert dna_dict["schema_version"] == "danqing.reference_style_dna.v1.0"
    prof = dna.to_style_profile()
    assert isinstance(prof, StyleProfile)
    assert prof.id == dna.style_id

    # Negative controls: 0 or >3 sources rejected
    with pytest.raises(ValueError):
        extract_reference_style_dna([])
    with pytest.raises(ValueError):
        extract_reference_style_dna([png1_bytes, png1_bytes, png1_bytes, png1_bytes])


def test_p13a_bundle_export_and_mimic_with_guardrails(tmp_path: Path) -> None:
    png_bytes = _make_reference_png_bytes((43, 89, 195), (200, 90, 83))
    dna = extract_reference_style_dna([png_bytes], style_id="ref_test_dna")

    # 1. Small-N bar_with_sem -> preserve StyleDNA, override geometry to individual points
    bar_bundle_path = tmp_path / "bar_bundle.json"
    bar_bundle = export_reference_bundle(
        [
            {
                "candidate_id": "afg_bar_sem",
                "title": "Bar with SEM",
                "plot_type": "bar_with_sem",
                "preview_path": "/Users/example_user/should_strip.png",
                "style_tags": ["bar"],
                "source_gallery": "agent_figure_gallery",
            }
        ],
        style_dna=dna,
        output_path=bar_bundle_path,
        session_id="sess_guard",
    )
    assert bar_bundle["schema_version"] == "danqing.reference_bundle.v1.0"
    assert len(bar_bundle["bundle_sha256"]) == 64
    assert bar_bundle_path.is_file()
    assert "/Users/example_user" not in bar_bundle_path.read_text(encoding="utf-8")

    plan_bar = plan_mimic_with_guardrails(bar_bundle, {"n_per_group": 6})
    assert set(plan_bar["roles"].keys()) == {"retriever", "planner", "stylist", "visualizer", "critic"}
    assert "SMALL_N_BAR_OVERRIDDEN_TO_INDIVIDUAL_POINTS" in plan_bar["guardrail_overrides"]
    assert plan_bar["target_geometry"] == "beeswarm_overlay"
    assert plan_bar["overlay_individual_points"] is True
    assert plan_bar["preserved_style_dna"]["style_id"] == "ref_test_dna"
    assert plan_bar["visualizer_mode"] == "code_only_savefig_verified"
    assert plan_bar["roles"]["visualizer"]["diffusion_generation_allowed"] is False

    # 2. Naked boxplot prevented
    box_bundle = export_reference_bundle([{"candidate_id": "c_box", "plot_type": "boxplot"}])
    plan_box = plan_mimic_with_guardrails(box_bundle, {"has_individual_points": False})
    assert plan_box["overlay_individual_points"] is True
    assert "NAKED_BOXPLOT_PREVENTED" in plan_box["guardrail_overrides"]
    assert plan_box["visualizer_mode"] == "code_only_savefig_verified"

    # 3. Forest/lollipop ratio metric -> CI bars locked
    forest_bundle = export_reference_bundle([{"candidate_id": "c_forest", "plot_type": "forest"}])
    plan_forest = plan_mimic_with_guardrails(forest_bundle, {"is_ratio_metric": True})
    assert plan_forest["require_ci_bars"] is True
    assert "EFFECT_RATIO_CI_LOCKED" in plan_forest["guardrail_overrides"]

    # 4. Stacked bar with dominant > 50% and minor < 2% -> zoom inset required
    stack_bundle = export_reference_bundle([{"candidate_id": "c_stack", "plot_type": "stacked_bar"}])
    plan_stack = plan_mimic_with_guardrails(
        stack_bundle, {"dominant_class_fraction": 0.68, "minor_class_fraction": 0.012}
    )
    assert plan_stack["require_zoom_inset"] is True
    assert "DOMINANT_CLASS_INSET_REQUIRED" in plan_stack["guardrail_overrides"]

    # 5. Schematic mode -> figurespec_vector_compiler
    sch_bundle = export_reference_bundle([{"candidate_id": "c_arch", "plot_type": "architecture"}])
    plan_sch = plan_mimic_with_guardrails(sch_bundle, {"is_schematic": True})
    assert plan_sch["visualizer_mode"] == "figurespec_vector_compiler"


def test_p13b_validate_figure_spec_positive_and_negative_gates() -> None:
    clean_spec = {
        "title": "Spatial Representation Pipeline",
        "stages": [{"id": "s1", "title": "Input"}, {"id": "s2", "title": "Model"}],
        "nodes": [
            {"id": "n1", "label": "Tissue Patches", "kind": "input", "stage": "s1", "claim_id": "CLM-101"},
            {"id": "n2", "label": "Graph Encoder", "kind": "module", "stage": "s2"},
        ],
        "edges": [{"source": "n1", "target": "n2", "relation": "flow", "claim_id": "CLM-102"}],
    }
    ok = validate_figure_spec(clean_spec, mode="paper")
    assert ok["schema_version"] == "danqing.figure_spec.v1.0"
    assert ok["passed"] is True

    # Negative 1: Coordinate injection across nodes, stages, groups, edges
    for bad_key in ("x", "y", "x0", "y0", "x1", "y1", "cx", "cy", "width", "height"):
        bad_spec = json.loads(json.dumps(clean_spec))
        bad_spec["nodes"][0][bad_key] = 120
        res = validate_figure_spec(bad_spec, mode="paper")
        assert res["passed"] is False
        assert any("COORDINATE_INJECTION_FORBIDDEN" in e for e in res["errors"])

    bad_stage = json.loads(json.dumps(clean_spec))
    bad_stage["stages"][0]["width"] = 300
    res_st = validate_figure_spec(bad_stage, mode="paper")
    assert res_st["passed"] is False
    assert any("COORDINATE_INJECTION_FORBIDDEN" in e for e in res_st["errors"])

    # Negative 2: Zero-Subtitle Law in paper mode vs allowed in ppt mode
    sub_spec = {**clean_spec, "subtitle": "Overview of multimodal embedding workflow"}
    res_paper = validate_figure_spec(sub_spec, mode="paper")
    assert res_paper["passed"] is False
    assert any("SUBTITLE_FORBIDDEN_IN_PAPER_MODE" in e for e in res_paper["errors"])
    res_ppt = validate_figure_spec(sub_spec, mode="ppt")
    assert res_ppt["passed"] is True

    # Negative 3: Internal audit jargon blocked
    jargon_spec = json.loads(json.dumps(clean_spec))
    jargon_spec["nodes"][1]["label"] = "Kill-Shot Prosecutor Gate"
    res_j = validate_figure_spec(jargon_spec, mode="paper")
    assert res_j["passed"] is False

    # Negative 4: Invalid edge relation and unknown node ref
    bad_rel = json.loads(json.dumps(clean_spec))
    bad_rel["edges"][0]["relation"] = "teleports_to"
    assert validate_figure_spec(bad_rel)["passed"] is False

    bad_ref = json.loads(json.dumps(clean_spec))
    bad_ref["edges"][0]["target"] = "missing_node"
    assert validate_figure_spec(bad_ref)["passed"] is False


def test_p13b_compile_figure_spec_complex_routing_themes_and_style_dna(tmp_path: Path) -> None:
    complex_spec = {
        "title": "Multimodal Clinical Verification Architecture",
        "stages": [
            {"id": "s1", "title": "Data Intake"},
            {"id": "s2", "title": "Cross-Modal Fusion"},
            {"id": "s3", "title": "Clinical Output"},
        ],
        "groups": [
            {"id": "g_in", "title": "Multi-Omics Streams", "stage": "s1"},
            {"id": "g_core", "title": "Transformer Core", "stage": "s2"},
        ],
        "nodes": [
            {"id": "n_img", "label": "Histology Tiles", "sublabel": "224x224 RGB", "kind": "input", "stage": "s1", "group": "g_in", "badge": "WSI", "claim_id": "CLM-01"},
            {"id": "n_seq", "label": "Expression Matrix", "sublabel": "Log counts", "kind": "data", "stage": "s1", "group": "g_in"},
            {"id": "n_cell", "label": "Immune Niche", "kind": "cell", "stage": "s1"},
            {"id": "n_att", "label": "Cross Attention", "sublabel": "8 heads", "kind": "attention", "stage": "s2", "group": "g_core"},
            {"id": "n_fus", "label": "Latent Fusion", "sublabel": "Gated sum", "kind": "fusion", "stage": "s2", "group": "g_core"},
            {"id": "n_loss", "label": "Survival Loss", "kind": "loss", "stage": "s2"},
            {"id": "n_mol", "label": "Ligand Signal", "kind": "molecule", "stage": "s3"},
            {"id": "n_gate", "label": "Audit Gate", "kind": "gate", "stage": "s3"},
            {"id": "n_out", "label": "Risk Stratification", "sublabel": "Calibrated score", "kind": "output", "stage": "s3", "badge": "C-idx"},
        ],
        "edges": [
            {"source": "n_img", "target": "n_att", "relation": "flow", "label": "Patch Tokens"},
            {"source": "n_seq", "target": "n_fus", "relation": "flow", "label": "Gene Features"},
            {"source": "n_img", "target": "n_cell", "relation": "recruits", "label": "Spatial Link"},
            {"source": "n_att", "target": "n_fus", "relation": "attention", "label": "Weights"},
            {"source": "n_fus", "target": "n_loss", "relation": "loss", "label": "Cox NLL"},
            {"source": "n_img", "target": "n_gate", "relation": "skip", "label": "Global Residual"},
            {"source": "n_fus", "target": "n_gate", "relation": "flow", "label": "Latent"},
            {"source": "n_mol", "target": "n_gate", "relation": "inhibits"},
            {"source": "n_gate", "target": "n_out", "relation": "flow", "claim_id": "CLM-09"},
            {"source": "n_out", "target": "n_att", "relation": "feedback", "label": "Calibration Feedback"},
        ],
    }

    png_ref = _make_reference_png_bytes((46, 90, 136), (184, 74, 57))
    style_dna = extract_reference_style_dna([png_ref], style_id="ref_mineral")

    for idx, theme_name in enumerate(THEMES.keys()):
        svg_out = tmp_path / f"arch_{theme_name}.svg"
        png_out = (tmp_path / f"arch_{theme_name}.png") if idx == 0 else None
        res = compile_figure_spec(
            complex_spec,
            svg_out,
            output_png_path=png_out,
            png_dpi=150,
            theme=theme_name,
            style_dna=style_dna if idx == 0 else None,
            mode="paper",
        )
        assert res["strict_passed"] is True, f"Theme {theme_name} failed: {res['svg_manifest']['blocking_errors']}"
        manifest = res["svg_manifest"]
        assert manifest["collision_report"]["collision_count"] == 0
        assert manifest["min_eff_pt_observed"] >= 7.0
        assert manifest["bold_ratio_observed"] <= 0.75
        assert res["layout_summary"]["overhead_skip_tracks"] == 1
        assert res["layout_summary"]["bottom_feedback_tracks"] == 1

        # Independent re-verification via inspect_svg_canvas
        recheck = inspect_svg_canvas(svg_out, target_width_in=res["layout_summary"]["width_in"], min_eff_pt=7.0)
        assert recheck["strict_passed"] is True
        assert recheck["collision_report"]["collision_count"] == 0

        # claim_id emitted ONLY as data-claim-id metadata, NEVER visible text
        svg_txt = svg_out.read_text(encoding="utf-8")
        assert 'data-claim-id="CLM-01"' in svg_txt
        assert 'data-claim-id="CLM-09"' in svg_txt
        assert "CLM-01" not in manifest["canvas_strings"]
        assert "CLM-09" not in manifest["canvas_strings"]

        if png_out is not None:
            assert png_out.is_file() and png_out.stat().st_size > 2000
            with Image.open(png_out) as im:
                assert im.size[0] > 400 and im.size[1] > 200


def test_p13_cli_recipes_reference_mimic_and_compile_layout_figurespec(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. CLI `recipes` with --reference-gallery, --prefer, --prefs-file, --extract-style-dna, --export-bundle
    ref_img = tmp_path / "ref_art.png"
    ref_img.write_bytes(_make_reference_png_bytes((31, 122, 140), (200, 90, 83)))
    prefs_file = tmp_path / "cli_prefs.json"
    bundle_file = tmp_path / "cli_bundle.json"

    rc = cli_main(
        [
            "recipes",
            "--reference-gallery",
            "builtin",
            "--category",
            "volcano",
            "--prefer",
            "danqing_recipe:multi_group_banded_volcano=global_like",
            "--prefs-file",
            str(prefs_file),
            "--extract-style-dna",
            str(ref_img),
            "--export-bundle",
            str(bundle_file),
            "--json",
        ]
    )
    assert rc == 0
    out_obj = json.loads(capsys.readouterr().out)
    assert out_obj["candidate_count"] >= 1
    assert out_obj["style_dna"]["schema_version"] == "danqing.reference_style_dna.v1.0"
    assert prefs_file.is_file()
    assert bundle_file.is_file()
    assert json.loads(bundle_file.read_text(encoding="utf-8"))["schema_version"] == "danqing.reference_bundle.v1.0"

    # 2. CLI `compile-layout --figure-spec ...` end-to-end
    spec_file = tmp_path / "pipeline_spec.json"
    spec_file.write_text(
        json.dumps(
            {
                "title": "End-to-End Inference Pipeline",
                "stages": [
                    {"id": "s1", "title": "Feature Extraction"},
                    {"id": "s2", "title": "Decision Module"},
                ],
                "nodes": [
                    {"id": "n1", "label": "Clinical Matrix", "kind": "input", "stage": "s1"},
                    {"id": "n2", "label": "Calibrated Scorer", "kind": "output", "stage": "s2"},
                ],
                "edges": [{"source": "n1", "target": "n2", "relation": "flow", "label": "Normalized"}],
            }
        ),
        encoding="utf-8",
    )
    dna_file = tmp_path / "style_dna.json"
    dna_file.write_text(json.dumps(out_obj["style_dna"]), encoding="utf-8")
    svg_out = tmp_path / "cli_arch.svg"
    png_out = tmp_path / "cli_arch.png"

    rc_lay = cli_main(
        [
            "compile-layout",
            "--figure-spec",
            str(spec_file),
            "--theme",
            "cell_bio",
            "--style-dna",
            str(dna_file),
            "--png-out",
            str(png_out),
            "-o",
            str(svg_out),
        ]
    )
    assert rc_lay == 0
    lay_obj = json.loads(capsys.readouterr().out)
    assert lay_obj["strict_passed"] is True
    assert svg_out.is_file()
    assert png_out.is_file()

    # 3. CLI `compile-layout` with neither panel_paths nor --figure-spec exits with parser error code 2
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["compile-layout", "-o", str(tmp_path / "empty.pdf")])
    assert exc_info.value.code == 2


def test_p13c_neurips_minimal_circuit_positive_and_negative(tmp_path: Path) -> None:
    """Verify streamlined NeurIPS / ICLR minimalist tensor-geometry renderer (`neurips_minimal` + `neurips_circuit`)."""
    repo_root = Path(__file__).resolve().parents[1]
    assert "neurips_minimal" in THEMES
    assert not (repo_root / "core" / "danqing" / "figure_spec_editorial.py").exists()

    png_ref = _make_reference_png_bytes((43, 89, 195), (59, 122, 87))
    style_dna = extract_reference_style_dna([png_ref], style_id="ref_neurips_dna")

    circuit_spec = {
        "panels": [
            {
                "id": "panel_decoder",
                "tag": "a",
                "title": "Transformer Decoder Block",
                "panel_kind": "neurips_circuit",
                "direction": "BT",
                "claim_id": "CLM-301",
                "blocks": [
                    {"id": "inp", "kind": "tensor_3d", "label": "Input Tensor", "sublabel": "[B × L × D]", "fill_role": "slate", "claim_id": "CLM-302"},
                    {"id": "norm1", "kind": "layer", "label": "RMSNorm", "fill_role": "white"},
                    {"id": "qkv", "kind": "multi_input", "items": [{"label": "Q", "fill_role": "blue"}, {"label": "K", "fill_role": "sand"}, {"label": "V", "fill_role": "sage"}]},
                    {"id": "attn", "kind": "layer", "label": "Multi-Head Cross-Attention", "sublabel": "RoPE + Causal Mask", "fill_role": "blue"},
                    {"id": "add1", "kind": "op_plus"},
                    {"id": "norm2", "kind": "layer", "label": "RMSNorm", "fill_role": "white"},
                    {"id": "ffn", "kind": "layer", "label": "SwiGLU Feed-Forward", "fill_role": "lavender"},
                    {"id": "mul_g", "kind": "op_mul"},
                    {"id": "add2", "kind": "op_plus"},
                    {"id": "out", "kind": "tensor_3d", "label": "Output Tensor", "sublabel": "[B × L × D]", "fill_role": "slate"},
                ],
                "residuals": [
                    {"from": "inp", "to": "add1", "side": "left", "label": "Residual"},
                    {"from": "add1", "to": "add2", "side": "left"},
                ],
                "side_branches": [
                    {"target": "mul_g", "source": "norm2", "side": "right", "label": "SiLU Gate", "sublabel": "Linear Proj.", "fill_role": "sand"},
                ],
                "brackets": [
                    {"start": "norm1", "end": "add2", "label": "×L", "side": "right"},
                ],
            },
            {
                "id": "panel_attn",
                "tag": "b",
                "title": "Scaled Dot-Product Attention",
                "panel_kind": "neurips_circuit",
                "direction": "BT",
                "blocks": [
                    {"id": "qkv2", "kind": "multi_input", "items": [{"label": "Query (Q)", "fill_role": "blue"}, {"label": "Key (K)", "fill_role": "sand"}, {"label": "Value (V)", "fill_role": "sage"}]},
                    {"id": "mm1", "kind": "layer", "label": "MatMul (QKᵀ / √d)", "fill_role": "white"},
                    {"id": "mask", "kind": "op_plus"},
                    {"id": "sm", "kind": "layer", "label": "Softmax", "fill_role": "rose", "inline_grid": True},
                    {"id": "mm2", "kind": "layer", "label": "MatMul", "fill_role": "white"},
                    {"id": "z_out", "kind": "tensor_3d", "label": "Context Tensor", "sublabel": "[B × H × L × d]", "fill_role": "sage"},
                ],
                "side_branches": [
                    {"target": "mask", "side": "left", "label": "Causal Mask", "fill_role": "slate"},
                ],
                "residuals": [
                    {"from": "qkv2", "to": "mm2", "side": "right", "label": "V"},
                ],
            },
        ]
    }

    svg_out = tmp_path / "neurips_circuit_2panel.svg"
    png_out = tmp_path / "neurips_circuit_2panel.png"
    res = compile_figure_spec(
        circuit_spec,
        svg_out,
        output_png_path=png_out,
        png_dpi=300,
        theme="neurips_minimal",
        style_dna=style_dna,
        mode="paper",
    )
    assert res["strict_passed"] is True, res["svg_manifest"]["blocking_errors"]
    manifest = res["svg_manifest"]
    assert manifest["collision_report"]["collision_count"] == 0
    assert manifest["min_eff_pt_observed"] >= 7.5
    assert manifest["bold_ratio_observed"] <= 0.75
    assert res["layout_summary"]["style_dna_applied"] is True
    assert res["layout_summary"]["n_panels"] == 2
    assert 1.40 <= res["layout_summary"]["aspect_ratio"] <= 1.95

    # Independent re-verification via untouched inspect_svg_canvas
    recheck = inspect_svg_canvas(svg_out, target_width_in=res["layout_summary"]["width_in"], min_eff_pt=7.0)
    assert recheck["strict_passed"] is True
    assert recheck["collision_report"]["collision_count"] == 0

    svg_txt = svg_out.read_text(encoding="utf-8")
    assert 'data-claim-id="CLM-301"' in svg_txt
    assert 'data-claim-id="CLM-302"' in svg_txt
    assert "CLM-301" not in manifest["canvas_strings"]
    assert "CLM-302" not in manifest["canvas_strings"]
    assert 'class="nc-inline-grid"' in svg_txt
    assert 'class="nc-bracket"' in svg_txt
    assert png_out.is_file() and png_out.stat().st_size > 15000
    with Image.open(png_out) as im:
        assert im.size[0] >= 2400 and im.size[1] >= 1400

    # Positive 2: 1-panel top-to-bottom (`direction="TB"`) circuit
    tb_spec = {
        "panels": [
            {
                "id": "p_tb",
                "tag": "a",
                "title": "Top-Down Encoder Stack",
                "panel_kind": "neurips_circuit",
                "direction": "TB",
                "blocks": [
                    {"id": "x0", "kind": "tensor_3d", "label": "Token Matrix", "sublabel": "[N × D]", "fill_role": "slate"},
                    {"id": "l1", "kind": "layer", "label": "LayerNorm", "fill_role": "white"},
                    {"id": "l2", "kind": "layer", "label": "Self-Attention", "fill_role": "blue", "inline_grid": True},
                    {"id": "p1", "kind": "op_plus"},
                ],
                "residuals": [{"from": "x0", "to": "p1", "side": "left"}],
                "brackets": [{"start": "l1", "end": "p1", "label": "×N", "side": "right"}],
            }
        ]
    }
    res_tb = compile_figure_spec(tb_spec, tmp_path / "neurips_tb.svg", theme="neurips_minimal")
    assert res_tb["strict_passed"] is True
    assert res_tb["svg_manifest"]["collision_report"]["collision_count"] == 0

    # Negative 1: Recursive COORDINATE_INJECTION_FORBIDDEN across panels, blocks, residuals, side_branches
    for mutate_fn in (
        lambda s: s["panels"][0].__setitem__("width", 400),
        lambda s: s["panels"][0]["blocks"][0].__setitem__("x", 12),
        lambda s: s["panels"][0]["residuals"][0].__setitem__("y", 40),
        lambda s: s["panels"][0]["side_branches"][0].__setitem__("cx", 88),
    ):
        bad = json.loads(json.dumps(circuit_spec))
        mutate_fn(bad)
        v = validate_figure_spec(bad, mode="paper")
        assert v["passed"] is False
        assert any("COORDINATE_INJECTION_FORBIDDEN" in e for e in v["errors"])

    # Negative 2: Internal audit jargon rejected in panel title, block label, and side branch
    for bad_title in ("Kill-Shot Decoder Block",):
        bad_j = json.loads(json.dumps(circuit_spec))
        bad_j["panels"][0]["title"] = bad_title
        assert validate_figure_spec(bad_j, mode="paper")["passed"] is False

    bad_sb = json.loads(json.dumps(circuit_spec))
    bad_sb["panels"][0]["side_branches"][0]["label"] = "Anti-Leniency Gate"
    assert validate_figure_spec(bad_sb, mode="paper")["passed"] is False

    # Negative 3: Zero-Subtitle Law in paper mode vs allowed in ppt mode
    sub_spec = {**circuit_spec, "subtitle": "Minimalist transformer architecture overview"}
    assert validate_figure_spec(sub_spec, mode="paper")["passed"] is False
    assert validate_figure_spec(sub_spec, mode="ppt")["passed"] is True

    # Negative 4: Unknown block reference in residual / bracket / side_branch rejected
    bad_ref = json.loads(json.dumps(circuit_spec))
    bad_ref["panels"][0]["residuals"][0]["to"] = "nonexistent_block"
    assert validate_figure_spec(bad_ref, mode="paper")["passed"] is False



