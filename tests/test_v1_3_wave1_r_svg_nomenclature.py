"""Tests for Danqing v1.3.0 Wave 1: R bridge, SVG DOM forensics, nomenclature gate, VP_12-VP_18, and VLM multi-image."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
from unittest import mock

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from danqing.mpl import export_danqing_r_bridge, savefig_verified
from danqing.svg_canvas_forensics import inspect_svg_canvas
from danqing.visual_hygiene import check_publication_nomenclature
from danqing.visual_kb import (
    VISUAL_INSIGHT_CATALOG,
    load_entity_color_registry,
    query_visual_insights,
    validate_cross_panel_entity_colors,
)
from danqing.vlm_forensics import DualTransportVisionClient, audit_vlm_comparative


def test_01_publication_nomenclature_firewall_and_glossary() -> None:
    bad_strings = [
        "Stage 1B Controls: CD8_Tem_GZMB vs Mono_ISG",
        "Bio-1: Pre->Post p_adj=0.094*",
        "B_Mem_Switched abundance",
    ]
    res = check_publication_nomenclature(bad_strings, profile="P3_JOURNAL_PRINT_FIG", file_name="fig_bio1.svg")
    assert res["enforced"] is True
    assert res["passed"] is False
    codes = {f["rule_code"] for f in res["findings"]}
    assert {
        "NOMENCLATURE_RAW_SNAKE_CASE",
        "NOMENCLATURE_PIPELINE_STAGE_PREFIX",
        "NOMENCLATURE_ASCII_OPERATOR",
        "NOMENCLATURE_RAW_PVALUE_SYNTAX",
    }.issubset(codes)
    cd8_hits = [f for f in res["findings"] if f.get("token") == "CD8_Tem_GZMB"]
    assert cd8_hits and cd8_hits[0]["suggested_replacement"] == "CD8+ GZMB+ Tem"

    # Exploratory profile disables strict journal blocking
    exp = check_publication_nomenclature(bad_strings, profile="P1_EXPLORATORY")
    assert exp["enforced"] is False and exp["passed"] is True

    # Clean publication strings pass zero findings (including Padj glossary output)
    clean = check_publication_nomenclature(
        ["Circadian T-cell Clonal Expansion", "CD8+ GZMB+ Tem (%)", "Pre → Post", "Responder (N = 28)", "Padj = 0.002"],
        profile="P4_FULL_MANUSCRIPT",
    )
    assert clean["passed"] is True and clean["finding_count"] == 0
    padj_hits = [f for f in res["findings"] if f.get("token") == "p_adj=0.094"]
    assert padj_hits and "_" not in padj_hits[0]["suggested_replacement"]


def test_02_vp12_to_vp18_and_entity_color_registry() -> None:
    assert len(VISUAL_INSIGHT_CATALOG) == 18
    q12 = query_visual_insights("paired slope raincloud N<=50 before_after", limit=3)
    assert q12 and q12[0]["problem_id"] == "VP_12_PAIRED_SLOPE_RAINCLOUD"
    q16 = query_visual_insights("kaplan_meier survival risk_table logrank hr", limit=3)
    assert q16 and q16[0]["problem_id"] == "VP_16_KAPLAN_MEIER_ALIGNED_RISK_TABLE"

    reg = load_entity_color_registry()
    assert reg["entities"]["Responder"] == "#2A7B6F"
    assert reg["entities"]["Non-Responder"] == "#C85A53"

    drift = validate_cross_panel_entity_colors({
        "Panel_A": {"Responder": "#2A7B6F", "Non-Responder": "#C85A53"},
        "Panel_B": {"Responder": "#1B9E77", "Non-Responder": "#D95F02"},
    })
    assert drift["passed"] is False
    assert {d["rule_code"] for d in drift["drifts"]} >= {
        "ENTITY_COLOR_REGISTRY_MISMATCH",
        "CROSS_PANEL_COLOR_IDENTITY_DRIFT",
    }

    clean = validate_cross_panel_entity_colors({
        "Panel_A": {"Responder": "#2A7B6F", "Non-Responder": "#C85A53"},
        "Panel_B": {"Responder": "#2A7B6F", "Non-Responder": "#C85A53"},
    })
    assert clean["passed"] is True


def test_03_svg_canvas_forensics_catches_r_like_overlap_clip_and_passes_clean(tmp_path: Path) -> None:
    # Broken R/svglite-like SVG: colliding labels, whisker overlap, tiny font, snake_case
    broken_svg = tmp_path / "broken_r.svg"
    broken_svg.write_text(
        """<svg xmlns="http://www.w3.org/2000/svg" width="249.45pt" height="198.43pt" viewBox="0 0 249.45 198.43">
  <style>.svglite text { font-family: sans; font-size: 7.50pt; }</style>
  <rect width="100%" height="100%" fill="#FFFFFF"/>
  <g transform="translate(0, 0)">
    <line x1="80" y1="60" x2="80" y2="120" stroke="#000000" stroke-width="1"/>
    <text x="72" y="88" font-size="4.5pt" text-anchor="middle">Descriptive LOPO 3/4</text>
    <text x="75" y="90" font-size="7.5pt" text-anchor="start">CD8_Tem_GZMB p_adj=0.094</text>
    <text x="242" y="18" font-size="8pt" text-anchor="start">Stage 1B Controls: ClippedTitle</text>
  </g>
</svg>
""",
        encoding="utf-8",
    )
    rep_bad = inspect_svg_canvas(broken_svg, target_width_in=3.465, min_eff_pt=7.0, nomenclature_profile="P3_JOURNAL_PRINT_FIG")
    assert rep_bad["strict_passed"] is False
    col_rules = {c["rule"] for c in rep_bad["collision_report"]["collisions"]}
    assert {"SVG_TEXT_TEXT_COLLISION", "SVG_TEXT_GEOMETRY_COLLISION", "SVG_BORDER_CLIPPING"}.issubset(col_rules)
    assert rep_bad["min_eff_pt_observed"] < 5.0
    assert rep_bad["nomenclature_report"]["passed"] is False

    # Clean Python Matplotlib SVG with svg.fonttype='none'
    clean_svg = tmp_path / "clean_py.svg"
    with plt.rc_context({"svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(5.5, 4.0), dpi=150)
        ax.scatter([1, 2, 3, 4], [2.1, 3.4, 2.8, 4.2], s=40, color="#2A7B6F")
        ax.set_title("Effector T-Cell Expansion Across Responders", fontsize=11.0)
        ax.set_xlabel("Baseline Clonotype Frequency (%)", fontsize=10.0)
        ax.set_ylabel("Post-Treatment Expansion (%)", fontsize=10.0)
        savefig_verified(
            fig,
            clean_svg,
            target_width_in=6.0,
            min_eff_pt=7.0,
            auto_repair=True,
            strict=True,
            nomenclature_profile="P3_JOURNAL_PRINT_FIG",
        )
        plt.close(fig)

    rep_clean = inspect_svg_canvas(clean_svg, target_width_in=6.0, min_eff_pt=7.0, nomenclature_profile="P3_JOURNAL_PRINT_FIG")
    assert rep_clean["strict_passed"] is True, rep_clean
    assert rep_clean["collision_report"]["collision_count"] == 0
    assert rep_clean["nomenclature_report"]["passed"] is True


def test_04_danqing_r_bridge_export_and_optional_rscript_roundtrip(tmp_path: Path) -> None:
    reg_p = tmp_path / "ENTITY_COLOR_REGISTRY.json"
    reg_p.write_text(json.dumps(load_entity_color_registry()), encoding="utf-8")
    bridge_p = tmp_path / "danqing_r_bridge.R"
    r_code = export_danqing_r_bridge(bridge_p, registry_path=reg_p)
    assert "theme_danqing_journal" in r_code
    assert "scale_color_danqing_entity" in r_code
    assert "ggsave_danqing" in r_code

    rscript = shutil.which("Rscript") or (
        str(Path.home() / ".local" / "bin" / "Rscript") if (Path.home() / ".local" / "bin" / "Rscript").exists() else None
    )
    if rscript:
        has_gg = subprocess.run(
            [rscript, "-e", "cat(requireNamespace('ggplot2', quietly=TRUE))"],
            capture_output=True,
            text=True,
        )
        if has_gg.returncode == 0 and has_gg.stdout.strip() == "TRUE":
            r_test = tmp_path / "run_plot.R"
            stem = tmp_path / "r_out" / "fig_r_bridge"
            r_test.write_text(
                f'source("{bridge_p.as_posix()}")\n'
                f'df <- data.frame(arm = c("Responder", "Non-Responder"), val = c(12, 5))\n'
                f'p <- ggplot2::ggplot(df, ggplot2::aes(x = arm, y = val, fill = arm)) +\n'
                f'  ggplot2::geom_col(width = 0.55) +\n'
                f'  scale_fill_danqing_entity("{reg_p.as_posix()}") +\n'
                f'  theme_danqing_journal(base_size = 8.0) +\n'
                f'  ggplot2::labs(title = "Treatment Response Rate", x = "Cohort Arm", y = "Fraction (%)")\n'
                f'ggsave_danqing(p, "{stem.as_posix()}", width_mm = 88, height_mm = 68, dpi = 300)\n',
                encoding="utf-8",
            )
            proc = subprocess.run([rscript, str(r_test)], capture_output=True, text=True)
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert Path(f"{stem}.png").is_file()
            assert Path(f"{stem}.pdf").is_file()
            assert Path(f"{stem}.svg").is_file()
            assert Path(f"{stem}.meta.json").is_file()
            r_manifest = inspect_svg_canvas(f"{stem}.svg", target_width_in=88.0 / 25.4, min_eff_pt=7.0)
            assert r_manifest["strict_passed"] is True, r_manifest
            assert any("Treatment Response Rate" in s for s in r_manifest["canvas_strings"])
            assert r_manifest["min_eff_pt_observed"] is not None and r_manifest["min_eff_pt_observed"] >= 7.0

            # Deliberately colliding R ggplot2 boxplot annotation MUST fail via companion_pdf_text_bbox even without svglite
            stem_bad = tmp_path / "r_out" / "fig_r_colliding_box"
            r_bad = tmp_path / "run_plot_bad.R"
            r_bad.write_text(
                f'source("{bridge_p.as_posix()}")\n'
                f'df <- data.frame(arm = rep(c("Responder", "Non-Responder"), each = 6), '
                f'val = c(10, 12, 13, 15, 16, 18, 4, 5, 6, 7, 8, 9))\n'
                f'p <- ggplot2::ggplot(df, ggplot2::aes(x = arm, y = val, fill = arm)) +\n'
                f'  ggplot2::geom_boxplot(width = 0.55) +\n'
                f'  ggplot2::annotate("text", x = 2, y = 13.5, label = "CollidingLabel", size = 3.2) +\n'
                f'  scale_fill_danqing_entity("{reg_p.as_posix()}") +\n'
                f'  theme_danqing_journal(base_size = 8.0) +\n'
                f'  ggplot2::labs(title = "Boxplot Whisker Overlap", x = "Cohort Arm", y = "Score")\n'
                f'ggsave_danqing(p, "{stem_bad.as_posix()}", width_mm = 88, height_mm = 68, dpi = 300)\n',
                encoding="utf-8",
            )
            proc_bad = subprocess.run([rscript, str(r_bad)], capture_output=True, text=True)
            assert proc_bad.returncode == 0, proc_bad.stdout + proc_bad.stderr
            bad_r_manifest = inspect_svg_canvas(f"{stem_bad}.svg", target_width_in=88.0 / 25.4, min_eff_pt=7.0)
            assert bad_r_manifest["glyph_extraction_source"] == "companion_pdf_text_bbox"
            assert bad_r_manifest["strict_passed"] is False
            assert bad_r_manifest["collision_report"]["collision_count"] >= 1


def test_06_svg_multi_tspan_collision_detection(tmp_path: Path) -> None:
    tspan_svg = tmp_path / "tspan_collide.svg"
    tspan_svg.write_text(
        """<svg xmlns="http://www.w3.org/2000/svg" width="240pt" height="160pt" viewBox="0 0 240 160">
  <rect width="100%" height="100%" fill="#FFFFFF"/>
  <rect x="60" y="60" width="80" height="30" fill="#2A7B6F"/>
  <text x="65" y="45" font-size="8pt">
    <tspan x="65" y="45">Line One Clean</tspan>
    <tspan x="65" y="75">Line Two Hits Box</tspan>
  </text>
</svg>
""",
        encoding="utf-8",
    )
    rep = inspect_svg_canvas(tspan_svg, target_width_in=3.33, min_eff_pt=7.0)
    assert rep["strict_passed"] is False
    assert any(c["rule"] == "SVG_TEXT_GEOMETRY_COLLISION" for c in rep["collision_report"]["collisions"])


def test_05_vlm_forensics_gemini4_rates_suspended_gcp_guard_and_analyze_images(tmp_path: Path) -> None:
    c_carbon = DualTransportVisionClient(transport="gemini_api", model="gemini-4-carbon", gcp_project="clean-proj")
    cost_c = c_carbon._estimate_call_cost({"promptTokenCount": 1_000_000, "candidatesTokenCount": 1_000_000})
    assert abs(cost_c - 14.0) < 1e-6

    c_neon = DualTransportVisionClient(transport="gemini_api", model="gemini-4-neon", gcp_project="clean-proj")
    cost_n = c_neon._estimate_call_cost({"promptTokenCount": 1_000_000, "candidatesTokenCount": 1_000_000})
    assert abs(cost_n - 11.25) < 1e-6

    c_hyd = DualTransportVisionClient(transport="gemini_api", model="gemini-4-hydrogen", gcp_project="clean-proj")
    cost_h = c_hyd._estimate_call_cost({"promptTokenCount": 1_000_000, "candidatesTokenCount": 1_000_000})
    assert abs(cost_h - 2.85) < 1e-6

    # Auto transport guard: when gcloud points to a blocked GCP project and GEMINI_API_KEY exists, use gemini_api ONLY
    with mock.patch.dict(
        os.environ,
        {"GEMINI_API_KEY": "AIza_TEST_KEY_REDACTED", "DANQING_BLOCKED_GCP_PROJECTS": "suspended-demo-proj"},
        clear=False,
    ):
        c_auto = DualTransportVisionClient(transport="auto", model="gemini-4-neon", gcp_project="suspended-demo-proj")
        assert c_auto._resolve_order() == ["gemini_api"]

    # Multi-image payload test (exemplar + target) via mocked urlopen
    ex_png = tmp_path / "exemplar.png"
    tg_png = tmp_path / "target.png"
    for p, col in ((ex_png, "#2A7B6F"), (tg_png, "#C85A53")):
        f, a = plt.subplots(figsize=(3.0, 2.5), dpi=100)
        a.plot([0, 1], [0, 1], color=col)
        f.savefig(p)
        plt.close(f)

    captured_payload: dict = {}

    class _FakeResp:
        def read(self) -> bytes:
            return json.dumps({
                "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 100},
                "candidates": [{"content": {"parts": [{"text": json.dumps({"issues": []})}]}}],
            }).encode("utf-8")

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: object, timeout: float = 60.0) -> _FakeResp:
        captured_payload.update(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    with mock.patch.dict(
        os.environ,
        {"GEMINI_API_KEY": "AIza_TEST_KEY_REDACTED", "DANQING_BLOCKED_GCP_PROJECTS": "suspended-demo-proj"},
        clear=False,
    ):
        with mock.patch("danqing.vlm_forensics.urllib.request.urlopen", side_effect=_fake_urlopen):
            client = DualTransportVisionClient(transport="auto", model="gemini-4-neon", gcp_project="suspended-demo-proj")
            cmp_res = audit_vlm_comparative([tg_png], exemplar_images=[ex_png], client=client)
            assert cmp_res["passed"] is True
            assert cmp_res["images_sent"] == 2
            parts = captured_payload["contents"][0]["parts"]
            assert sum(1 for pt in parts if "inlineData" in pt) == 2
