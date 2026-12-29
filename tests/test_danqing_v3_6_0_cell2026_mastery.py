"""Comprehensive positive & negative regression tests for Danqing v3.6.0 Cell Press 2026 Mastery Upgrade.

Covers:
1. `svg_canvas_forensics.py` 3 real blind-spot fixes:
   - Inline `<tspan>` superscript/small-caps horizontal merge (0 fake self-collisions, tail text preserved)
   - Translucent fading `radialGradient` decorative halo exemption (solid markers still strictly blocked!)
   - Dual typography modes: `standard` (7.0 pt floor preserved) vs `print_dense_cell` (5.5 pt micro-callout + 6.0 pt median) vs `slide_ppt` (7.0 pt min + 7.6 pt median + <= 75% bold)
2. `reference_mimic.evaluate_mimic_reproduction()` quantitative IoU/luminance/MAE + comparison/zoom QA plates + SVG audit
3. `bio_primitives.py` & `math_svg.py` pure-vector primitives, SVG2 `href` normalization (zero `xlink` crash), and `visual_equation_strip()`
4. `style_engine.py` `cell_2026_research` & `cell_2026_editorial` OKLCH profiles + `figure_spec.py` `cell_2026` theme
5. `manuscript_matcher.py` `build_visual_lexicon()` & `validate_visual_lexicon()` (catches entity color drift & diverging colormap collision)
6. All 4 new Cell Press 2026 data recipes (`broken_axis_scaling_law`, `split_scale_zero_hbar`, `detached_zero_log_heatmap`, `radial_callout_embedding`)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "core") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "core"))

import danqing as dq
from danqing.figure_spec import compile_figure_spec
from danqing.manuscript_matcher import build_visual_lexicon, validate_visual_lexicon
from danqing.reference_mimic import evaluate_mimic_reproduction
from danqing.schematic_engine import _deterministic_vector_sprite_svg
from danqing.style_engine import get_style
from danqing.svg_canvas_forensics import inspect_svg_canvas


def test_svg_forensics_inline_tspan_no_fake_collision_and_preserves_tail(tmp_path: Path) -> None:
    svg_p = tmp_path / "inline_tspan.svg"
    svg_p.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="240" viewBox="0 0 600 240">\n'
        '  <rect x="0" y="0" width="600" height="240" fill="#FFFFFF"/>\n'
        '  <text x="120" y="60" font-size="14" fill="#111111">Train S<tspan font-size="11">TATE</tspan> model</text>\n'
        '  <text x="120" y="140" font-size="14" fill="#111111">10<tspan dy="-4" font-size="9">18</tspan></text>\n'
        '</svg>\n',
        encoding="utf-8",
    )
    res = inspect_svg_canvas(svg_p, target_width_in=6.25, typography_mode="standard")
    assert res["strict_passed"] is True, f"Unexpected failures: {res['blocking_errors']}"
    assert "Train STATE model" in res["canvas_strings"]
    assert "1018" in res["canvas_strings"]
    assert res["collision_report"]["collision_count"] == 0


def test_svg_forensics_radial_halo_exempt_but_solid_circle_still_blocks(tmp_path: Path) -> None:
    # Positive: soft fading radialGradient halo behind text -> PASS
    ok_svg = tmp_path / "soft_halo.svg"
    ok_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="500" height="240" viewBox="0 0 500 240">\n'
        '  <defs><radialGradient id="glow" cx="50%" cy="50%" r="50%">'
        '    <stop offset="0%" stop-color="#EBD3C4" stop-opacity="0.8"/>'
        '    <stop offset="100%" stop-color="#FFFFFF" stop-opacity="0.0"/>'
        '  </radialGradient></defs>\n'
        '  <rect x="0" y="0" width="500" height="240" fill="#FFFFFF"/>\n'
        '  <circle cx="250" cy="120" r="65" fill="url(#glow)"/>\n'
        '  <text x="250" y="125" text-anchor="middle" font-size="14" fill="#111111">Cell State B</text>\n'
        '</svg>\n',
        encoding="utf-8",
    )
    res_ok = inspect_svg_canvas(ok_svg, target_width_in=5.2)
    assert res_ok["strict_passed"] is True, res_ok["blocking_errors"]

    # Negative: solid scatter circle colliding with text -> MUST BLOCK
    bad_svg = tmp_path / "solid_circle.svg"
    bad_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="500" height="240" viewBox="0 0 500 240">\n'
        '  <rect x="0" y="0" width="500" height="240" fill="#FFFFFF"/>\n'
        '  <circle cx="250" cy="120" r="14" fill="#C85A53" stroke="#111111" stroke-width="1"/>\n'
        '  <text x="250" y="124" text-anchor="middle" font-size="14" fill="#111111">Overlap</text>\n'
        '</svg>\n',
        encoding="utf-8",
    )
    res_bad = inspect_svg_canvas(bad_svg, target_width_in=5.2)
    assert res_bad["strict_passed"] is False
    assert any("SVG_TEXT_GEOMETRY_COLLISION" in e for e in res_bad["blocking_errors"])


def test_svg_forensics_dual_typography_modes(tmp_path: Path) -> None:
    # 6.0 pt micro-callout + 9.0 pt labels at 1:1 scale
    svg_p = tmp_path / "dense_cell.svg"
    svg_p.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="662.4pt" height="300pt" viewBox="0 0 662.4 300">\n'
        '  <rect x="0" y="0" width="662.4" height="300" fill="#FFFFFF"/>\n'
        '  <text x="60" y="50" font-size="6.0pt" fill="#111111">Micro note</text>\n'
        '  <text x="60" y="110" font-size="8.0pt" fill="#111111">Primary label</text>\n'
        '  <text x="60" y="170" font-size="9.0pt" font-weight="bold" fill="#111111">Panel title</text>\n'
        '</svg>\n',
        encoding="utf-8",
    )
    # standard mode strictly rejects 6.0 < 7.0 pt
    r_std = inspect_svg_canvas(svg_p, target_width_in=9.2, typography_mode="standard")
    assert r_std["strict_passed"] is False
    assert any("below floor" in e for e in r_std["blocking_errors"])

    # print_dense_cell accepts 6.0 pt micro-callout with 8.0 pt median on 174mm (6.85 in) Cell print width
    svg_cell_p = tmp_path / "dense_cell_174mm.svg"
    svg_cell_p.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="493.2pt" height="300pt" viewBox="0 0 493.2 300">\n'
        '  <rect x="0" y="0" width="493.2" height="300" fill="#FFFFFF"/>\n'
        '  <text x="60" y="50" font-size="6.0pt" fill="#111111">Micro note</text>\n'
        '  <text x="60" y="110" font-size="8.0pt" fill="#111111">Primary label</text>\n'
        '  <text x="60" y="170" font-size="9.0pt" font-weight="bold" fill="#111111">Panel title</text>\n'
        '</svg>\n',
        encoding="utf-8",
    )
    r_cell = inspect_svg_canvas(svg_cell_p, target_width_in=6.85, typography_mode="print_dense_cell")
    assert r_cell["strict_passed"] is True, r_cell["blocking_errors"]
    assert r_cell["typography_mode"] == "print_dense_cell"
    # Wide 9.2 in slide attempting print_dense_cell is blocked
    r_wide_bad = inspect_svg_canvas(svg_p, target_width_in=9.2, typography_mode="print_dense_cell")
    assert r_wide_bad["strict_passed"] is False
    assert any("PRINT_DENSE_MODE_ON_WIDE_SLIDE_FORBIDDEN" in e for e in r_wide_bad["blocking_errors"])

    # slide_ppt strictly rejects both min < 7.0 and excessive bold ratio
    r_ppt = inspect_svg_canvas(svg_p, target_width_in=9.2, typography_mode="slide_ppt")
    assert r_ppt["strict_passed"] is False


def test_evaluate_mimic_reproduction_metrics_and_plates(tmp_path: Path) -> None:
    arr1 = np.full((120, 200, 3), 255, dtype=np.uint8)
    arr1[20:100, 30:170] = [180, 211, 233]
    arr2 = arr1.copy()
    arr2[20:100, 34:170] = [180, 211, 233]
    p1 = tmp_path / "orig.png"
    p2 = tmp_path / "repro.png"
    Image.fromarray(arr1).save(p1)
    Image.fromarray(arr2).save(p2)

    qa = evaluate_mimic_reproduction(
        p1,
        p2,
        core_zones=[(25, 15, 175, 105)],
        panel_crops={"Zone A": (0, 0, 200, 120)},
        out_dir=tmp_path / "qa_out",
    )
    assert qa["schema_version"] == "danqing.mimic_qa_report.v1.0"
    assert qa["visual_metrics"]["core_zones_iou"] > 0.90
    assert qa["visual_metrics"]["luminance_r"] > 0.90
    assert Path(qa["comparison_plate_path"]).is_file()
    assert len(qa["zoom_sheet_paths"]) == 1 and Path(qa["zoom_sheet_paths"][0]).is_file()
    assert len(qa["report_sha256"]) == 64


def test_bio_primitives_math_svg_and_cell2026_styles(tmp_path: Path) -> None:
    # Styles exist and stay in low-saturation Cell 2026 OKLCH band
    s_res = get_style("cell_2026_research")
    s_ed = get_style("cell_2026_editorial")
    assert s_res.c_band[1] <= 0.125 and s_ed.l_band[0] >= 0.60

    # MathSvgBank emits pure SVG2 (zero xlink:) + Visual Equation Strip renders cleanly
    mb = dq.MathSvgBank("tst")
    eq_svg = dq.visual_equation_strip(
        10, 40, 440, 240,
        header="Observed Perturbed State",
        peak_xy=(320, 24),
        math_bank=mb,
        terms=[
            {"title_lines": ["Direct", "effect"], "vignette_svg": dq.basal_cell_svg(82, 165, r=16), "tex": r"\tilde{T}_p"},
            {"title_lines": ["Noise"], "vignette_svg": dq.spiky_cell_svg(320, 165, r=16), "tex": r"\mathcal{E}"},
        ],
    )
    assert "xlink:href" not in mb.defs_xml()
    assert "xlink:href" not in eq_svg
    assert "danqing-visual-equation-strip" in eq_svg

    # Verify new computational/bio primitives and upgraded schematic sprite dispatch
    man_defs, man_svg = dq.shaded_3d_manifold_svg(0, 0, 300, 200)
    assert "dq-3d-manifold" in man_svg and "linearGradient" in man_defs
    assert "dq-robot-agent" in _deterministic_vector_sprite_svg("Supervisor Agent", "#295B77", 20, 20)
    assert "dq-pixel-badge" in _deterministic_vector_sprite_svg("State Transition Model", "#354D00", 20, 20)
    assert "dq-spiky-cell" in _deterministic_vector_sprite_svg("Activated Fibroblast", "#B1756D", 20, 20)

    # Verify FigureSpec accepts the new `cell_2026` theme cleanly
    spec = {
        "title": "Cell 2026 Virtual Cell Pipeline",
        "theme": "cell_2026",
        "stages": [{"id": "s1", "label": "Input"}, {"id": "s2", "label": "Model"}],
        "nodes": [
            {"id": "n1", "stage": "s1", "label": "Basal Cells"},
            {"id": "n2", "stage": "s2", "label": "State Transition"},
        ],
        "edges": [{"source": "n1", "target": "n2", "relation": "transforms"}],
    }
    comp = compile_figure_spec(spec, tmp_path / "cell_theme.svg", theme="cell_2026", mode="paper")
    assert comp["strict_passed"] is True, comp


def test_visual_lexicon_lock_positive_and_negative() -> None:
    lex = build_visual_lexicon(
        entity_colors={"Basal Cell": "#B4D3E9", "Perturbed Cell": "#EECCC6"},
        diverging_locks={"log2fc": "RdBu_r", "pearson_r": "PRGn"},
        manuscript_id="Cell_2026_Study",
        max_delta_e=8.0,
    )
    # Positive: consistent across Fig1 and Fig2
    ok = validate_visual_lexicon(
        lex,
        [
            {"figure_id": "Fig1", "entity_colors": {"Basal Cell": "#B4D3E9"}, "diverging_metrics": {"log2fc": "RdBu_r"}},
            {"figure_id": "Fig2", "entity_colors": {"Basal Cell": "#B6D4EA", "Perturbed Cell": "#EECCC6"}, "diverging_metrics": {"log2fc": "RdBu_r", "pearson_r": "PRGn"}},
        ],
    )
    assert ok["passed"] is True and ok["finding_count"] == 0

    # Negative: color drift + diverging ramp collision MUST fail
    bad = validate_visual_lexicon(
        lex,
        [
            {"figure_id": "Fig3", "entity_colors": {"Basal Cell": "#D64045"}, "diverging_metrics": {"log2fc": "PRGn", "pearson_r": "PRGn"}},
        ],
    )
    assert bad["passed"] is False
    codes = {f["rule_code"] for f in bad["findings"]}
    assert "LEXICON_ENTITY_COLOR_DRIFT" in codes
    assert "LEXICON_DIVERGING_SCALE_CONFLICT" in codes


def test_four_new_cell2026_recipes_render_cleanly(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt
    from recipes.comparison.broken_axis_scaling_law import render_broken_axis_scaling_law
    from recipes.comparison.split_scale_zero_hbar import render_split_scale_zero_hbar
    from recipes.heatmap.detached_zero_log_heatmap import render_detached_zero_log_heatmap
    from recipes.spatial.radial_callout_embedding import render_radial_callout_embedding
    from recipes.tests.generate_synthetic_data import generate_all_stress_datasets

    manifest = generate_all_stress_datasets(tmp_path / "syn")
    with plt.rc_context():
        for rid, fn in [
            ("broken_axis_scaling_law", render_broken_axis_scaling_law),
            ("split_scale_zero_hbar", render_split_scale_zero_hbar),
            ("detached_zero_log_heatmap", render_detached_zero_log_heatmap),
            ("radial_callout_embedding", render_radial_callout_embedding),
        ]:
            rec = manifest[rid]
            out_pref = tmp_path / f"out_{rid}"
            res = fn(rec["data"], out_pref, config_path=rec["config"], mode="paper", profile="cell", dpi=150)
            assert Path(str(out_pref) + ".png").is_file()
            assert Path(str(out_pref) + ".svg").is_file()
            assert Path(str(out_pref) + ".pdf").is_file()
            assert res["recipe_id"] == rid


def test_forest_missing_ci_not_triggered_on_pure_python_pptx_script(tmp_path: Path) -> None:
    """Negative test: pure python-pptx scripts using .set() / .title() & mentioning HR/OR must NOT trigger FOREST_MISSING_CI."""
    from danqing.visual_hygiene import audit_plotting_script

    pptx_script = tmp_path / "build_deck.py"
    pptx_script.write_text(
        "from pptx import Presentation\n"
        "from pptx.oxml import parse_xml\n\n"
        "def make_slide():\n"
        "    prs = Presentation()\n"
        "    slide = prs.slides.add_slide(prs.slide_layouts[5])\n"
        "    slide.shapes.title.text = 'Cox Hazard Ratio Forest Plot Summary'\n"
        "    el = parse_xml('<a:srgbClr xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\"/>')\n"
        "    el.set('val', 'FFFFFF')\n"
        "    label = 'Odds Ratio and Hazard Ratio summary table'.title()\n"
        "    return slide, label\n",
        encoding="utf-8",
    )
    res_pptx = audit_plotting_script(pptx_script)
    codes_pptx = [f["rule_code"] for f in res_pptx["findings"]]
    assert "FOREST_MISSING_CI" not in codes_pptx, f"False positive on pure python-pptx script: {res_pptx['findings']}"

    # Positive control: real matplotlib HR forest plot missing CI MUST still trigger FOREST_MISSING_CI
    bad_plot = tmp_path / "bad_forest.py"
    bad_plot.write_text(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.scatter([1.4, 2.1], [0, 1])\n"
        "ax.set_xlabel('Hazard Ratio')\n"
        "fig.savefig('forest.png')\n",
        encoding="utf-8",
    )
    res_bad = audit_plotting_script(bad_plot)
    codes_bad = [f["rule_code"] for f in res_bad["findings"]]
    assert "FOREST_MISSING_CI" in codes_bad, f"Real matplotlib HR forest without CI missed: {res_bad['findings']}"


def test_anti_toy_slop_catches_bad_split_bars_and_offset_text_and_passes_p20_recipes(tmp_path: Path) -> None:
    """Verify deterministic Anti-Toy-Slop forensics catch toy regressions and pass reworked P20 recipes."""
    import matplotlib.pyplot as plt
    import recipes.comparison.split_scale_zero_hbar as m_hbar
    import recipes.heatmap.detached_zero_log_heatmap as m_hm
    import recipes.core.theme_danqing as td
    from recipes.tests.generate_synthetic_data import generate_all_stress_datasets

    # Negative 1: side-by-side equal-height axes with 2 fat bars vs 14 skinny bars -> INCONSISTENT_BAR_THICKNESS
    with plt.rc_context():
        fig_bad, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.0, 3.0), dpi=150)
        ax1.barh([0, 1], [3.0e8, 1.6e8], height=0.6)
        ax2.barh(np.arange(14), np.linspace(9e6, 0.2e6, 14), height=0.6)
        res_bad = dq.audit_anti_toy_slop(fig_bad, max_bar_thickness_ratio=1.08)
        plt.close(fig_bad)
    bad_codes = {f["rule_code"] for f in res_bad["findings"]}
    assert res_bad["passed"] is False
    assert "INCONSISTENT_BAR_THICKNESS" in bad_codes
    assert "UGLY_SCIENTIFIC_OFFSET_TEXT" in bad_codes

    # Positive: live reworked P20 recipes (split_scale_zero_hbar & detached_zero_log_heatmap) MUST pass cleanly
    manifest = generate_all_stress_datasets(tmp_path / "syn_p20")
    live_checks: dict[str, dict] = {}
    orig_export = td.export_recipe_outputs

    def _capture_export(fig, out_prefix, *args, **kwargs):
        rid = kwargs.get("recipe_id", "unknown")
        res = dq.audit_anti_toy_slop(fig, max_bar_thickness_ratio=1.08)
        if rid == "detached_zero_log_heatmap":
            fig.canvas.draw()
            ren = fig.canvas.get_renderer()
            ax0 = fig.axes[0]
            spine_y0 = ax0.get_window_extent(renderer=ren).y0
            min_clear = min(spine_y0 - t.get_window_extent(renderer=ren).y1 for t in ax0.get_xticklabels())
            res["min_xtick_spine_clearance_px"] = float(min_clear)
        live_checks[rid] = res
        return orig_export(fig, out_prefix, *args, **kwargs)

    m_hbar.export_recipe_outputs = _capture_export
    m_hm.export_recipe_outputs = _capture_export
    try:
        with plt.rc_context():
            m_hbar.render_split_scale_zero_hbar(
                manifest["split_scale_zero_hbar"]["data"],
                tmp_path / "p20_1b",
                config_path=manifest["split_scale_zero_hbar"]["config"],
                mode="paper",
                profile="cell",
                dpi=150,
            )
            m_hm.render_detached_zero_log_heatmap(
                manifest["detached_zero_log_heatmap"]["data"],
                tmp_path / "p20_3b",
                config_path=manifest["detached_zero_log_heatmap"]["config"],
                mode="paper",
                profile="cell",
                dpi=150,
            )
    finally:
        m_hbar.export_recipe_outputs = orig_export
        m_hm.export_recipe_outputs = orig_export

    assert live_checks["split_scale_zero_hbar"]["passed"] is True, live_checks["split_scale_zero_hbar"]
    assert live_checks["detached_zero_log_heatmap"]["passed"] is True, live_checks["detached_zero_log_heatmap"]
    assert live_checks["detached_zero_log_heatmap"]["min_xtick_spine_clearance_px"] >= 4.0


def test_anti_toy_donut_embedding_and_hollow_containers(tmp_path: Path) -> None:
    """Verify SYNTHETIC_DONUT_EMBEDDING and HOLLOW_CONTAINER_SLOP positive & negative controls."""
    rng = np.random.default_rng(42)

    # Negative: 10 clusters pinned to an exact circle of radius 6.0 with empty center
    angles = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    xs_bad, ys_bad, cl_bad = [], [], []
    for i, a in enumerate(angles):
        xs_bad.extend(6.0 * np.cos(a) + rng.normal(0, 0.25, 40))
        ys_bad.extend(6.0 * np.sin(a) + rng.normal(0, 0.25, 40))
        cl_bad.extend([f"C{i}"] * 40)
    r_donut = dq.check_synthetic_donut_embedding(xs_bad, ys_bad, cl_bad)
    assert r_donut["is_synthetic_donut"] is True
    assert r_donut["rule_code"] == "SYNTHETIC_DONUT_EMBEDDING"

    # Positive: realistic multi-manifold layout with dense interior clusters
    centers = [(-4, -3), (-2, 1), (0, 0), (0.5, -1.2), (2.2, 0.8), (4.5, -2.5), (-3.8, 3.2), (1.1, 3.5), (3.8, 2.7), (-0.8, -3.5)]
    xs_ok, ys_ok, cl_ok = [], [], []
    for i, (cx, cy) in enumerate(centers):
        xs_ok.extend(cx + rng.normal(0, 0.6, 40))
        ys_ok.extend(cy + rng.normal(0, 0.6, 40))
        cl_ok.extend([f"C{i}"] * 40)
    r_real = dq.check_synthetic_donut_embedding(xs_ok, ys_ok, cl_ok)
    assert r_real["is_synthetic_donut"] is False

    # Negative SVG: 3 concentric container shells holding only text, zero biological primitives
    hollow_svg = tmp_path / "hollow.svg"
    hollow_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300">\n'
        '  <g class="matryoshka-shells">\n'
        '    <ellipse cx="200" cy="150" rx="140" ry="100" data-danqing-role="container" fill="#EEF"/>\n'
        '    <ellipse cx="200" cy="150" rx="100" ry="70" data-danqing-role="container" fill="#DDE"/>\n'
        '    <ellipse cx="200" cy="150" rx="60" ry="40" data-danqing-role="container" fill="#CCD"/>\n'
        '    <text x="200" y="150">Bare text only</text>\n'
        '  </g>\n'
        '</svg>\n',
        encoding="utf-8",
    )
    r_hollow = dq.audit_svg_hollow_containers(hollow_svg)
    assert r_hollow["passed"] is False
    assert r_hollow["findings"][0]["rule_code"] == "HOLLOW_CONTAINER_SLOP"

    # Positive SVG: nested shells populated with graphical primitives inside
    rich_svg = tmp_path / "rich.svg"
    rich_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300">\n'
        '  <g class="matryoshka-shells">\n'
        '    <ellipse cx="200" cy="150" rx="140" ry="100" data-danqing-role="container" fill="#EEF"/>\n'
        '    <ellipse cx="200" cy="150" rx="100" ry="70" data-danqing-role="container" fill="#DDE"/>\n'
        '    <ellipse cx="200" cy="150" rx="60" ry="40" data-danqing-role="container" fill="#CCD"/>\n'
        '    <path d="M180 150 Q200 130 220 150" stroke="#111" fill="none"/>\n'
        '  </g>\n'
        '</svg>\n',
        encoding="utf-8",
    )
    r_rich = dq.audit_svg_hollow_containers(rich_svg)
    assert r_rich["passed"] is True


def test_rework_r2_r3_recipes_primitives_and_design_brief(tmp_path: Path) -> None:
    """Verify Rework R2 (radial callout zero-crossing + broken-axis scaling), R3 rebuilt bio_primitives,
    stacked-vs-dodged anti-toy exemption, and VisualDesignBrief validator."""
    import matplotlib.pyplot as plt
    import pandas as pd
    import recipes.comparison.broken_axis_scaling_law as m_brk
    import recipes.core.theme_danqing as td
    import recipes.genomics.multi_assay_mutation_trackstack as m_mut
    import recipes.spatial.radial_callout_embedding as m_rad
    from recipes.tests.generate_synthetic_data import generate_all_stress_datasets

    # 1. VisualDesignBrief positive & negative validation
    bad_brief = dq.validate_visual_design_brief({"data_pathology": "short", "anti_slop_guards": ["only one"]})
    assert bad_brief["passed"] is False
    assert any(f["rule_code"] == "INCOMPLETE_VISUAL_DESIGN_BRIEF" for f in bad_brief["findings"])
    assert any(f["rule_code"] == "MISSING_ANTI_SLOP_GUARDS" for f in bad_brief["findings"])

    good_brief = dq.validate_visual_design_brief(
        {
            "data_pathology": "36 overlapping cell-line clusters filling full t-SNE disk with 300x dynamic counts.",
            "orthogonal_encoding": "Perceptual kNN 9-hue palette for local figure-ground contrast + straight black hairlines.",
            "physical_geometry_and_ink": "136x128 mm plate, 0.55 pt hairlines, zero-crossing linear assignment + flank relaxation.",
            "anti_slop_guards": ["Zero synthetic donut hollow center", "Zero crossing leader rays or T-junctions"],
        }
    )
    assert good_brief["passed"] is True and good_brief["finding_count"] == 0

    # 2. Rework R2 live checks: radial_callout_embedding (non-donut, 0 crossings, 0 anti-toy) & broken_axis_scaling_law (0 anti-toy)
    manifest = generate_all_stress_datasets(tmp_path / "syn_r2")
    df_rad = pd.read_csv(manifest["radial_callout_embedding"]["data"])
    assert dq.check_synthetic_donut_embedding(df_rad["x"], df_rad["y"], df_rad["cluster"])["is_synthetic_donut"] is False

    captured: dict[str, dict] = {}
    orig_export = td.export_recipe_outputs

    def _cap(fig, out_prefix, *args, **kwargs):
        rid = kwargs.get("recipe_id", "unknown")
        res = dq.audit_anti_toy_slop(fig, max_bar_thickness_ratio=1.08)
        if rid == "radial_callout_embedding":
            ax = fig.axes[0]
            segs = [((float(ln.get_xdata()[0]), float(ln.get_ydata()[0])), (float(ln.get_xdata()[1]), float(ln.get_ydata()[1]))) for ln in ax.lines if len(ln.get_xdata()) == 2]
            cross = sum(
                1
                for i in range(len(segs))
                for j in range(i + 1, len(segs))
                if m_rad._segments_intersect(segs[i][0], segs[i][1], segs[j][0], segs[j][1])
            )
            res["crossings"] = cross
            res["n_segments"] = len(segs)
        captured[rid] = res
        return orig_export(fig, out_prefix, *args, **kwargs)

    m_rad.export_recipe_outputs = _cap
    m_brk.export_recipe_outputs = _cap
    m_mut.export_recipe_outputs = _cap
    try:
        with plt.rc_context():
            m_rad.render_radial_callout_embedding(
                manifest["radial_callout_embedding"]["data"], tmp_path / "r_rad",
                config_path=manifest["radial_callout_embedding"]["config"], mode="paper", profile="cell", dpi=150,
            )
            m_brk.render_broken_axis_scaling_law(
                manifest["broken_axis_scaling_law"]["data"], tmp_path / "r_brk",
                config_path=manifest["broken_axis_scaling_law"]["config"], mode="paper", profile="cell", dpi=150,
            )
            m_mut.render_multi_assay_mutation_trackstack(
                manifest["multi_assay_mutation_trackstack"]["data"], tmp_path / "r_mut",
                config_path=manifest["multi_assay_mutation_trackstack"]["config"], mode="paper", profile="semantic", dpi=150,
            )
    finally:
        m_rad.export_recipe_outputs = orig_export
        m_brk.export_recipe_outputs = orig_export
        m_mut.export_recipe_outputs = orig_export

    assert captured["radial_callout_embedding"]["passed"] is True
    assert captured["radial_callout_embedding"]["n_segments"] >= 30
    assert captured["radial_callout_embedding"]["crossings"] == 0
    assert captured["broken_axis_scaling_law"]["passed"] is True
    assert captured["multi_assay_mutation_trackstack"]["passed"] is True

    # 3. Rework R3 rebuilt bio_primitives: non-hollow Matryoshka staircase, sculpted 3D manifold, visor agent, circle DAG
    shells = [
        {"label": "Phenotype FM", "rx": 360, "ry": 130, "fill": "#EAE6F3", "stroke": "#A99BC8", "icon": "organism"},
        {"label": "Organ FM", "rx": 280, "ry": 110, "fill": "#EBF4F7", "stroke": "#97C2CE", "icon": "organ"},
        {"label": "Cell FM", "rx": 180, "ry": 85, "fill": "#FBF0EA", "stroke": "#DBA68E", "icon": "cell"},
        {"label": "Molecule FM", "rx": 100, "ry": 60, "fill": "#EDF5FC", "stroke": "#89B4DC", "icon": "molecule"},
    ]
    mat_svg_p = tmp_path / "matryoshka_rebuilt.svg"
    mat_svg_p.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="320">{dq.matryoshka_nested_shells_svg(400, 160, shells)}</svg>',
        encoding="utf-8",
    )
    assert dq.audit_svg_hollow_containers(mat_svg_p)["passed"] is True
    assert "dq-organ-heart" in mat_svg_p.read_text(encoding="utf-8")
    assert "dq-organism-silhouette" in mat_svg_p.read_text(encoding="utf-8")

    dag_xml = dq.runtime_scaled_dag_svg(
        0, 0, 600,
        [
            {"id": "r", "name": "root workflow", "duration_sec": 60.0, "tier": 0, "category": "workflow"},
            {"id": "a", "name": "worker agent", "duration_sec": 20.0, "tier": 1, "category": "agent", "parent": "r"},
            {"id": "t", "name": "esearch", "duration_sec": 1.5, "tier": 2, "category": "entrez", "parent": "a"},
        ],
    )
    assert "<circle " in dag_xml and "dq-runtime-dag" in dag_xml
    bot_xml = dq.robot_agent_node_svg(50, 50, role="supervisor")
    assert "dq-robot-agent" in bot_xml and "<ellipse " in bot_xml





def test_boss_stress_test_core_fixes_mpl_and_svg(tmp_path: Path) -> None:
    """Positive & negative regressions for the 5 real core bugs exposed during full-page Cell 2026 Boss tests."""
    import xml.etree.ElementTree as ET
    import matplotlib.pyplot as plt
    from danqing import bio_primitives as bp
    from danqing.mpl import extract_figure_canvas_manifest, savefig_verified
    from danqing.svg_canvas_forensics import inspect_svg_canvas

    # 1. RASTER_PLOT_BYPASS + SPARSE_MAIN_DIRECTORY_PANEL + PANEL_ORDER + TICKLABEL_COLLISION on triangular matrix + 1D strip
    with plt.rc_context():
        fig = plt.figure(figsize=(6.4, 3.8), dpi=150)
        n = 40
        rng = np.random.default_rng(7)
        mat = rng.uniform(0.1, 0.9, size=(n, n))
        rr, cc = np.indices((n, n))
        tri_mat = np.ma.masked_where((rr + cc) < (n - 1), mat)

        ax_tri = fig.add_axes([0.10, 0.22, 0.42, 0.65])
        ax_tri.imshow(tri_mat, cmap="viridis", vmin=0, vmax=1, aspect="equal")
        ax_tri.axis("off")

        # Thin 1D RGB cluster marginal strip ((n, 1, 3)) with axis("off") -> must NOT trigger RASTER_PLOT_BYPASS / PANEL_ORDER / TICKLABEL
        ax_strip = fig.add_axes([0.53, 0.22, 0.015, 0.65])
        strip_rgb = np.zeros((n, 1, 3), dtype=float)
        strip_rgb[:20, 0, :] = [0.2, 0.5, 0.8]
        strip_rgb[20:, 0, :] = [0.85, 0.35, 0.25]
        ax_strip.imshow(strip_rgb, aspect="auto")
        ax_strip.axis("off")

        ax_b = fig.add_axes([0.65, 0.22, 0.30, 0.65])
        ax_b.plot([0, 1, 2], [1.0, 2.0, 1.5], color="#2B59C3")
        ax_b.set_xlabel("X", fontsize=8)
        ax_b.set_ylabel("Y", fontsize=8)
        fig.text(0.06, 0.92, "A", fontsize=11, fontweight="bold")
        fig.text(0.60, 0.92, "B", fontsize=11, fontweight="bold")

        man_ok = extract_figure_canvas_manifest(fig, target_width_in=6.4)
        assert not man_ok["raster_bypass_hits"], f"1D strip false-flagged: {man_ok['raster_bypass_hits']}"
        assert not any(h.get("rule_code") == "SPARSE_MAIN_DIRECTORY_PANEL" for h in man_ok["stat_graphics_hits"])
        assert not man_ok["panel_order_hits"], f"Thin axis-off strip false-flagged: {man_ok['panel_order_hits']}"
        assert man_ok["collision_report"]["collision_count"] == 0

        # Negative control 1A: Genuine 2D RGB screenshot (40, 40, 3) MUST STILL trigger RASTER_PLOT_BYPASS!
        fig_rgb = plt.figure(figsize=(4.0, 3.0), dpi=120)
        ax_rgb = fig_rgb.add_subplot(111)
        ax_rgb.imshow(rng.uniform(0, 1, size=(40, 40, 3)))
        man_rgb = extract_figure_canvas_manifest(fig_rgb, target_width_in=4.0)
        assert any(h.get("rule_code") == "RASTER_PLOT_BYPASS" for h in man_rgb["raster_bypass_hits"])
        plt.close(fig_rgb)

        # Negative control 1B: Non-triangular random 65% NaN heatmap MUST STILL trigger SPARSE_MAIN_DIRECTORY_PANEL!
        fig_sp = plt.figure(figsize=(4.0, 3.0), dpi=120)
        ax_sp = fig_sp.add_subplot(111)
        sparse_m = rng.uniform(0, 1, size=(20, 20))
        sparse_m[rng.uniform(0, 1, size=(20, 20)) < 0.65] = np.nan
        ax_sp.imshow(sparse_m, cmap="viridis", vmin=0, vmax=1)
        man_sp = extract_figure_canvas_manifest(fig_sp, target_width_in=4.0)
        assert any(h.get("rule_code") == "SPARSE_MAIN_DIRECTORY_PANEL" for h in man_sp["stat_graphics_hits"])
        plt.close(fig_sp)

        # 2. typography_mode="standard" blocks 6.2 pt; typography_mode="print_dense_cell" passes 6.2 pt and still blocks 4.8 pt
        fig_t = plt.figure(figsize=(4.0, 3.0), dpi=150)
        ax_t = fig_t.add_subplot(111)
        ax_t.plot([0, 1], [0, 1], color="#2B59C3")
        ax_t.set_xlabel("X", fontsize=6.2)
        ax_t.set_ylabel("Y", fontsize=6.2)
        ax_t.tick_params(labelsize=6.2)
        try:
            savefig_verified(fig_t, tmp_path / "std_fail.png", target_width_in=4.0, strict=True)
            raise AssertionError("Default standard typography_mode must block 6.2 pt text!")
        except ValueError as exc:
            assert "min_eff_pt" in str(exc)
        res_cell = savefig_verified(
            fig_t, tmp_path / "cell_ok.png", target_width_in=4.0, typography_mode="print_dense_cell", strict=True
        )
        assert res_cell["strict_passed"] is True
        assert res_cell["typography_mode"] == "print_dense_cell"
        plt.close(fig_t)
        plt.close(fig)

    # 3. svg_canvas_forensics: Liang-Barsky exact diagonal <line> + translucent decorative-halo polygon
    svg_clean = tmp_path / "diag_clean.svg"
    svg_clean.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="500" height="300" viewBox="0 0 500 300">\n'
        '  <polygon points="300,20 150,150 300,280" fill="#E2E8F0" fill-opacity="0.22" stroke="#94A3B8" stroke-width="1" data-danqing-role="decorative-halo"/>\n'
        '  <line x1="150" y1="150" x2="300" y2="280" stroke="#182230" stroke-width="1.2"/>\n'
        '  <text x="165" y="255" font-size="14" fill="#182230">Clean air</text>\n'
        '</svg>\n',
        encoding="utf-8",
    )
    f_clean = inspect_svg_canvas(svg_clean, target_width_in=6.0, typography_mode="print_dense_cell")
    assert f_clean["collision_report"]["collision_count"] == 0, f_clean["collision_report"]

    # Negative control: diagonal <line> that ACTUALLY cuts through text MUST still trigger SVG_TEXT_GEOMETRY_COLLISION!
    svg_cross = tmp_path / "diag_cross.svg"
    svg_cross.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="500" height="300" viewBox="0 0 500 300">\n'
        '  <line x1="150" y1="150" x2="300" y2="280" stroke="#182230" stroke-width="1.2"/>\n'
        '  <text x="200" y="215" font-size="14" fill="#182230">Crossed text</text>\n'
        '</svg>\n',
        encoding="utf-8",
    )
    f_cross = inspect_svg_canvas(svg_cross, target_width_in=6.0, typography_mode="print_dense_cell")
    assert any(c["rule"] == "SVG_TEXT_GEOMETRY_COLLISION" for c in f_cross["collision_report"]["collisions"])

    # 4. Five new P02 Fig 3 multimodal architecture primitives compile to valid non-hollow SVG
    arch_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="460" viewBox="0 0 1200 460">\n'
        f'  <defs>{bp.arrow_marker_def("arr_t", "#182230", 0.9)}</defs>\n'
        + bp.rna_strand_icon_svg(40, 40)
        + bp.modality_trapezoid_bank_svg(20, 20, 360, direction="encode")
        + bp.modality_trapezoid_bank_svg(960, 20, 360, direction="decode")
        + bp.gnn_interactome_card_svg(250, 30, 140, 150, title="Interactome G\\nGNN")
        + bp.gnn_interactome_card_svg(410, 30, 150, 150, title="Genetic\\nperturbation a_t", perturbation="genetic")
        + bp.gnn_interactome_card_svg(580, 30, 150, 150, title="Chemical\\nperturbation a_t", perturbation="chemical")
        + bp.transformer_bipartite_card_svg(250, 200, 140, 150, title="Transformer")
        + bp.diffusion_flow_card_svg(410, 200, 180, 150, arrow_marker_id="arr_t")
        + "</svg>"
    )
    arch_p = tmp_path / "new_multimodal_prims.svg"
    arch_p.write_text(arch_svg, encoding="utf-8")
    ET.fromstring(arch_svg)
    assert dq.audit_svg_hollow_containers(arch_p)["passed"] is True
