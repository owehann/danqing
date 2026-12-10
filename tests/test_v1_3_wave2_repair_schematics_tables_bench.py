"""Tests for Danqing v1.3.0 Wave 2: script planner & repair loop, schematic engine, micro-graphics tables, P1-P5 router & 3-slide gate."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from docx import Document

from danqing.deliverable_router import (
    DELIVERABLE_PROFILES,
    enforce_prototype_3slide_gate,
    route_deliverable_profile,
)
from danqing.mpl import export_danqing_r_bridge
from danqing.schematic_engine import (
    generate_entity_sprite,
    render_mechanism_schematic_svg,
    validate_mechanism_graph,
)
from danqing.script_repair import plan_figure_encoding, repair_plot_script_loop
from danqing.svg_canvas_forensics import inspect_svg_canvas
from danqing.table_micrographics import (
    export_micrographic_table_docx,
    export_micrographic_table_latex,
    render_micrographic_table_svg,
)
from danqing.table_studio import render_micrographic_table_svg as reexported_svg_fn
from danqing.visual_kb import load_entity_color_registry


def test_01_plan_figure_encoding_from_evidence_bundle(tmp_path: Path) -> None:
    bundle = {
        "bundle_id": "test_cohort_n8",
        "n_units": 8,
        "unit_of_inference": "mouse",
        "claims": [
            {
                "claim_id": "CLM_001",
                "statement": "Responder mice expand effector T cells relative to Non-Responder.",
                "entities": ["Responder", "Non-Responder", "CD8+ GZMB+ Tem"],
                "direction": "up",
            },
            {
                "claim_id": "CLM_002",
                "statement": "Treg compartment difference remains non-significant across paired mice.",
                "entities": ["Treg"],
                "direction": "null",
                "mandatory_disclosure": True,
            },
        ],
    }
    bp = tmp_path / "evidence_bundle.json"
    bp.write_text(json.dumps(bundle), encoding="utf-8")

    plan = plan_figure_encoding(
        bp,
        modality_hint="small N<=50 cohort comparison",
        target_profile="P3_JOURNAL_PRINT_FIG",
        transport="off",
        mock_llm_fn=lambda b, p: {"status": "MOCK_OK", "data": {"grid": "1x2", "notes": "show all N=8 mice"}, "est_call_usd": 0.002},
    )
    assert plan["schema_version"] == "danqing.figure_plan.v1.0"
    assert plan["n_units"] == 8
    assert plan["small_n_individual_points_required"] is True
    assert "VP_12_PAIRED_SLOPE_RAINCLOUD" in plan["selected_patterns"]
    assert plan["entity_colors"]["Responder"] == "#2A7B6F"
    assert plan["entity_colors"]["Non-Responder"] == "#C85A53"
    assert len(plan["honest_null_annotations"]) == 1
    assert plan["llm_refinement"]["grid"] == "1x2"


def test_02_repair_plot_script_loop_r_ggplot2_and_python_matplotlib(tmp_path: Path) -> None:
    # Part A: Broken Python matplotlib script (ant-font 5pt, raw snake_case, colliding annotation)
    py_stem = tmp_path / "py_out" / "fig_py"
    py_script = tmp_path / "plot_broken.py"
    py_script.write_text(
        f'''import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

vals = [1.2, 1.8, 2.4, 3.1]
fig, ax = plt.subplots(figsize=(3.5, 2.8), dpi=150)
ax.scatter([1, 2, 3, 4], vals, s=55, color="#4E79A7")
ax.text(2.0, 1.8, "Mac_SPP1 Pre->Post p_adj=0.004*", fontsize=5.0)
ax.set_title("Stage 1B Controls: CD8_Tem_GZMB", fontsize=5.5)
ax.set_xlabel("Cohort Arm", fontsize=6.0)
ax.set_ylabel("Fraction (%)", fontsize=6.0)
fig.savefig("{py_stem.as_posix()}.png", dpi=150)
fig.savefig("{py_stem.as_posix()}.svg")
plt.close(fig)
''',
        encoding="utf-8",
    )
    py_rep = repair_plot_script_loop(
        py_script,
        output_stem=py_stem,
        language="python",
        max_rounds=3,
        target_width_in=3.465,
        min_eff_pt=7.0,
    )
    assert py_rep["initial_audit"]["strict_passed"] is False
    assert py_rep["initial_audit"]["collision_count"] >= 1
    assert py_rep["converged"] is True, py_rep
    assert py_rep["final_audit"]["strict_passed"] is True
    assert py_rep["final_audit"]["collision_count"] == 0
    assert py_rep["final_audit"]["nomenclature_finding_count"] == 0
    assert py_rep["final_audit"]["min_eff_pt_observed"] >= 7.0

    # Part B: Broken R ggplot2 script (if Rscript + ggplot2 available)
    rscript = shutil.which("Rscript") or (
        str(Path.home() / ".local" / "bin" / "Rscript") if (Path.home() / ".local" / "bin" / "Rscript").exists() else None
    )
    if rscript:
        has_gg = subprocess.run([rscript, "-e", "cat(requireNamespace('ggplot2', quietly=TRUE))"], capture_output=True, text=True)
        if has_gg.returncode == 0 and has_gg.stdout.strip() == "TRUE":
            reg_p = tmp_path / "reg.json"
            reg_p.write_text(json.dumps(load_entity_color_registry()), encoding="utf-8")
            bridge_p = tmp_path / "danqing_r_bridge.R"
            export_danqing_r_bridge(bridge_p, registry_path=reg_p)

            r_stem = tmp_path / "r_out" / "fig_bio1"
            r_script = tmp_path / "plot_bio1.R"
            r_script.write_text(
                f'''source("{bridge_p.as_posix()}")
df <- data.frame(
  arm = rep(c("Responder", "Non-Responder"), each = 5),
  val = c(11, 13, 14, 16, 18, 4, 5, 6, 7, 8)
)
p <- ggplot2::ggplot(df, ggplot2::aes(x = arm, y = val, fill = arm)) +
  ggplot2::geom_boxplot(width = 0.55) +
  ggplot2::annotate("text", x = 2, y = 13.5, label = "CD8_Tem_GZMB p_adj=0.004*", size = 2.8) +
  scale_fill_danqing_entity("{reg_p.as_posix()}") +
  theme_danqing_journal(base_size = 8.0) +
  ggplot2::labs(title = "Stage 1B Controls: Cohort Response", x = "Arm", y = "Cell Fraction (%)")
ggsave_danqing(p, "{r_stem.as_posix()}", width_mm = 88, height_mm = 68, dpi = 300)
''',
                encoding="utf-8",
            )
            r_rep = repair_plot_script_loop(
                r_script,
                output_stem=r_stem,
                language="r",
                max_rounds=3,
                target_width_in=88.0 / 25.4,
                min_eff_pt=7.0,
            )
            assert r_rep["initial_audit"]["strict_passed"] is False
            assert r_rep["initial_audit"]["collision_count"] >= 1
            assert r_rep["converged"] is True, r_rep
            assert r_rep["final_audit"]["strict_passed"] is True
            assert r_rep["final_audit"]["collision_count"] == 0
            assert r_rep["final_audit"]["nomenclature_finding_count"] == 0


def test_03_hybrid_mechanism_schematic_engine(tmp_path: Path) -> None:
    graph_spec = {
        "title": "Myeloid-CD8 T-Cell Checkpoint Circuit",
        "nodes": [
            {"id": "mac", "label": "SPP1+ macrophage", "entity_type": "Macrophage", "compartment": "Tumor Core", "tier": 0, "claim_id": "CLM_001"},
            {"id": "cd8", "label": "CD8+ GZMB+ Tem", "entity_type": "CD8+ T", "compartment": "Invasive Margin", "tier": 1, "claim_id": "CLM_002"},
            {"id": "resp", "label": "Responder", "entity_type": "Response", "compartment": "Clinical Outcome", "tier": 2, "claim_id": "CLM_003"},
        ],
        "edges": [
            {"source": "mac", "target": "cd8", "relation": "inhibits", "label": "SPP1-CD44", "claim_id": "CLM_001"},
            {"source": "cd8", "target": "resp", "relation": "activates", "label": "Cytolysis", "claim_id": "CLM_002"},
        ],
    }
    val = validate_mechanism_graph(graph_spec)
    assert val["passed"] is True, val["errors"]
    assert val["nodes"][0]["color"] == "#4F9D8D"
    assert val["nodes"][2]["color"] == "#2A7B6F"

    sp = generate_entity_sprite("SPP1+ macrophage", entity_type="Macrophage", color="#4F9D8D", transport="off")
    assert sp["source_kind"] == "deterministic_vector_glyph"

    svg_p = tmp_path / "mechanism_circuit.svg"
    res = render_mechanism_schematic_svg(graph_spec, svg_p, width_in=7.2, font_pt=7.5)
    assert res["strict_passed"] is True, res["svg_manifest"]["blocking_errors"]
    assert res["svg_manifest"]["collision_report"]["collision_count"] == 0
    assert res["svg_manifest"]["min_eff_pt_observed"] >= 7.0

    # Reject internal jargon / raw snake_case inside schematics
    bad_val = validate_mechanism_graph({
        "title": "Stage 1B Controls: Bad Graph",
        "nodes": [{"id": "a", "label": "CD8_Tem_GZMB", "entity_type": "T cell", "tier": 0}],
        "edges": [],
    })
    assert bad_val["passed"] is False


def test_04_table_studio_v2_micrographics_svg_latex_and_docx(tmp_path: Path) -> None:
    assert reexported_svg_fn is render_micrographic_table_svg
    table_spec = {
        "title": "Treatment Response Predictors Across Discovery Cohort",
        "footnote": "Adjusted models stratified by biological replicate (N = 8 mice).",
        "columns": [
            {"key": "feature", "header": "Biomarker Feature", "type": "text", "width_weight": 1.4},
            {"key": "hr_ci", "header": "Odds Ratio (95% CI)", "type": "ci_forest", "null_value": 1.0, "color": "#2A7B6F", "width_weight": 2.0},
            {"key": "importance", "header": "Score", "type": "progress_bar", "color": "#4E79A7", "min_val": 0.0, "max_val": 100.0, "width_weight": 1.5},
            {"key": "effect", "header": "Effect", "type": "quantile_heatcell", "min_val": 0.0, "max_val": 1.0, "width_weight": 0.9},
        ],
        "rows": [
            {"feature": "CD8+ GZMB+ Tem", "hr_ci": {"mean": 1.84, "low": 1.32, "high": 2.45}, "importance": 88.4, "effect": 0.89},
            {"feature": "SPP1+ macrophage", "hr_ci": {"mean": 0.68, "low": 0.45, "high": 0.96}, "importance": 64.2, "effect": 0.54},
            {"feature": "CCR8+ Treg", "hr_ci": {"mean": 0.95, "low": 0.72, "high": 1.24}, "importance": 29.5, "effect": 0.18},
        ],
    }

    svg_p = tmp_path / "table_micro.svg"
    svg_res = render_micrographic_table_svg(table_spec, svg_p, width_in=7.2, font_pt=7.5)
    assert svg_res["strict_passed"] is True, svg_res["svg_manifest"]["blocking_errors"]
    assert svg_res["svg_manifest"]["collision_report"]["collision_count"] == 0

    tex_str = export_micrographic_table_latex(table_spec)
    assert "\\toprule" in tex_str and "\\bottomrule" in tex_str and "\\tikz" in tex_str

    docx_p = tmp_path / "table_micro.docx"
    export_micrographic_table_docx(table_spec, docx_p)
    assert docx_p.is_file()
    doc = Document(str(docx_p))
    assert len(doc.tables) == 1
    assert len(doc.tables[0].rows) == 4


def test_05_deliverable_router_p1_to_p5_and_3slide_prototype_gate() -> None:
    assert set(DELIVERABLE_PROFILES) == {
        "P1_REPRO_AUDIT",
        "P2_EXECUTIVE_KEYNOTE",
        "P3_JOURNAL_PRINT_FIG",
        "P4_FULL_MANUSCRIPT",
        "P5_FAST_EXPLORATION",
    }
    assert route_deliverable_profile("Build 16:9 PI keynote deck showcase")["profile_id"] == "P2_EXECUTIVE_KEYNOTE"
    assert route_deliverable_profile("Compile Nature manuscript docx submission")["profile_id"] == "P4_FULL_MANUSCRIPT"
    assert route_deliverable_profile("Quick internal EDA scatter draft")["profile_id"] == "P5_FAST_EXPLORATION"

    # Cloned 3x 4-card template + ant font + hollow card + jargon -> REJECTED
    bad_proto = [
        {"slide_id": "S1", "layout_template": "four_card_bottom", "min_eff_pt": 5.8, "bold_ratio": 0.9, "hollow_area_frac": 0.91, "canvas_strings": ["Title (Honest)"]},
        {"slide_id": "S2", "layout_template": "four_card_bottom", "min_eff_pt": 7.8, "bold_ratio": 0.5, "hollow_area_frac": 0.40},
        {"slide_id": "S3", "layout_template": "four_card_bottom", "min_eff_pt": 7.8, "bold_ratio": 0.5, "hollow_area_frac": 0.40},
    ]
    rej = enforce_prototype_3slide_gate(bad_proto)
    assert rej["approved"] is False
    assert rej["gate_status"] == "PROTOTYPE-REJECTED"
    assert len(rej["blocking_reasons"]) >= 4

    # Diverse 3-slide prototype passing Nature typography & ink density -> APPROVED
    good_proto = [
        {"slide_id": "S1", "layout_template": "hero_two_column_boxplot", "min_eff_pt": 7.8, "bold_ratio": 0.48, "hollow_area_frac": 0.42, "vlm_score": 8.9, "canvas_strings": ["Effector T-Cell Remodeling"]},
        {"slide_id": "S2", "layout_template": "hybrid_mechanism_circuit", "min_eff_pt": 7.6, "bold_ratio": 0.40, "hollow_area_frac": 0.35, "vlm_score": 9.1, "canvas_strings": ["Myeloid Checkpoint Axis"]},
        {"slide_id": "S3", "layout_template": "micrographic_table_forest", "min_eff_pt": 7.5, "bold_ratio": 0.44, "hollow_area_frac": 0.38, "vlm_score": 8.8, "canvas_strings": ["Discovery Cohort Effect Sizes"]},
    ]
    app = enforce_prototype_3slide_gate(good_proto)
    assert app["approved"] is True, app["blocking_reasons"]
    assert app["gate_status"] == "PROTOTYPE-APPROVED"


def test_vlm_client_retries_transient_502_and_eof(tmp_path: Path, monkeypatch) -> None:
    import io
    import urllib.error
    import urllib.request
    from PIL import Image
    from danqing import vlm_forensics

    img_p = tmp_path / "dummy.png"
    Image.new("RGB", (64, 64), (245, 247, 250)).save(img_p)

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-retry")
    sleeps: list[float] = []
    monkeypatch.setattr(vlm_forensics.time, "sleep", lambda s: sleeps.append(float(s)))

    client = vlm_forensics.DualTransportVisionClient(
        transport="gemini_api",
        model="gemini-4-neon",
        gcp_project="test-offline",
        max_calls=2,
    )
    attempts = {"n": 0}

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=90.0):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 502, "Bad Gateway", {}, io.BytesIO(b"upstream 502"))
        if attempts["n"] == 2:
            raise OSError("EOF occurred in violation of protocol")
        payload = json.dumps({
            "candidates": [{"content": {"parts": [{"text": '{"before_score": 3.0, "after_score": 9.0}'}]}}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 50},
        }).encode("utf-8")
        return _FakeResp(payload)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    res = client.analyze_images([img_p], "Rate this chart.")
    assert res["status"] == "OK", res
    assert attempts["n"] == 3
    assert sleeps == [1.5, 3.0]
    assert res["data"]["after_score"] == 9.0
