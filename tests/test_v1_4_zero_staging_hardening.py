"""Tests for Danqing v1.4.0 Zero-Staging Hardening (`Builder != Prosecutor`)."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from danqing.schematic_engine import (
    _clean_and_matte_sprite_png,
    auto_normalize_mechanism_graph,
    generate_entity_sprite,
    render_mechanism_schematic_svg,
)
from danqing.script_repair import (
    _verify_data_preservation,
    compile_figure_script_from_bundle,
    repair_plot_script_loop,
)
from danqing.table_micrographics import (
    normalize_raw_table_to_micrographic_spec,
    render_micrographic_table_svg,
)
from danqing.visual_hygiene import audit_plotting_script, audit_r_plotting_script
from danqing.visual_kb import load_entity_color_registry


def test_audit_r_plotting_script_all_five_honesty_violations_and_clean(tmp_path: Path) -> None:
    csv_p = tmp_path / "cohort.csv"
    csv_p.write_text("arm,val\nA,10\nB,12\nC,15\n", encoding="utf-8")

    # 1. Small-N naked bar + truncated non-zero baseline
    bad_bar = tmp_path / "bad_bar.R"
    bad_bar.write_text(
        f'library(ggplot2)\ndf <- read.csv("{csv_p}")\n'
        'p <- ggplot(df, aes(x=arm, y=val)) + geom_col() + coord_cartesian(ylim=c(5, 20)) + theme_bw(base_size=8.5)\n',
        encoding="utf-8",
    )
    res_bar = audit_r_plotting_script(bad_bar)
    rules_bar = {f["rule_code"] for f in res_bar["findings"]}
    assert "SMALL_N_NAKED_BAR" in rules_bar
    assert "NONZERO_BAR_BASELINE_TRAP" in rules_bar
    assert res_bar["passed"] is False

    # 2. Dominant >50% crushing <5% minor class
    bad_dom = tmp_path / "bad_dom.R"
    bad_dom.write_text(
        'library(ggplot2)\ndf <- data.frame(g=c("Major","Sub","Minor"), pct=c(78.0, 19.5, 1.2))\n'
        'p <- ggplot(df, aes(x=g, y=pct)) + geom_col() + theme_bw(base_size=8.5)\n',
        encoding="utf-8",
    )
    res_dom = audit_r_plotting_script(bad_dom)
    assert "DOMINANT_CLASS_CRUSH" in {f["rule_code"] for f in res_dom["findings"]}

    # 3. Dual y-axis sec_axis trap
    bad_sec = tmp_path / "bad_sec.R"
    bad_sec.write_text(
        'library(ggplot2)\np <- ggplot(mtcars, aes(x=wt, y=mpg)) + geom_line() + scale_y_continuous(sec.axis = sec_axis(~.*2)) + theme_bw(base_size=8.5)\n',
        encoding="utf-8",
    )
    assert "DUAL_Y_AXIS_TRAP" in {f["rule_code"] for f in audit_r_plotting_script(bad_sec)["findings"]}

    # 4. Forest OR missing CI geoms
    bad_for = tmp_path / "bad_for.R"
    bad_for.write_text(
        'library(ggplot2)\ndf <- data.frame(feat=c("A","B"), OR=c(1.8, 0.7))\n'
        'p <- ggplot(df, aes(x=OR, y=feat)) + geom_vline(xintercept=1) + geom_point() + labs(x="Odds Ratio") + theme_bw(base_size=8.5)\n',
        encoding="utf-8",
    )
    assert "FOREST_MISSING_CI" in {f["rule_code"] for f in audit_r_plotting_script(bad_for)["findings"]}

    # 5. Clean R forest with CI geom passes
    clean_r = tmp_path / "clean.R"
    clean_r.write_text(
        'library(ggplot2)\ndf <- data.frame(feat=c("A","B"), OR=c(1.8, 0.7), lo=c(1.2, 0.4), hi=c(2.4, 0.95))\n'
        'p <- ggplot(df, aes(x=OR, y=feat)) + geom_vline(xintercept=1) + geom_errorbarh(aes(xmin=lo, xmax=hi)) + geom_point() + labs(x="Odds Ratio") + theme_bw(base_size=8.5)\n',
        encoding="utf-8",
    )
    assert audit_r_plotting_script(clean_r)["passed"] is True


def test_python_audit_detects_honesty_extensions(tmp_path: Path) -> None:
    csv_p = tmp_path / "mice.csv"
    csv_p.write_text("arm,burden\nCtrl,65\nTx,30\n", encoding="utf-8")

    py_bad = tmp_path / "bad_py_honesty.py"
    py_bad.write_text(
        f'import matplotlib.pyplot as plt\nfig, ax = plt.subplots(figsize=(6, 4))\n'
        f'ax.bar(["Ctrl", "Tx"], [65.0, 3.2])\n'
        f'ax2 = ax.twinx()\n'
        f'ax2.plot([0, 1], [10, 20])\n'
        f'_src = "{csv_p}"\n',
        encoding="utf-8",
    )
    rep = audit_plotting_script(py_bad, target_width_in=6.0)
    codes = {f["rule_code"] for f in rep["findings"]}
    assert "DUAL_Y_AXIS_TRAP" in codes
    assert "DOMINANT_CLASS_CRUSH" in codes
    assert "SMALL_N_NAKED_BAR" in codes

    py_for = tmp_path / "bad_forest.py"
    py_for.write_text(
        'import matplotlib.pyplot as plt\nfig, ax = plt.subplots(figsize=(6, 4))\n'
        'ax.scatter([1.8, 0.7], [0, 1])\nax.axvline(1.0)\nax.set_xlabel("Odds Ratio")\n',
        encoding="utf-8",
    )
    assert "FOREST_MISSING_CI" in {f["rule_code"] for f in audit_plotting_script(py_for)["findings"]}


def test_data_preservation_guard_and_multimodal_rollback(tmp_path: Path, monkeypatch) -> None:
    orig = (
        'import os, csv, matplotlib.pyplot as plt\n'
        'with open("cohort_data.csv") as f: rows = list(csv.DictReader(f))\n'
        'out_stem = os.environ["DANQING_OUT_STEM"]\n'
    )
    good_cand = (
        'import os, csv, matplotlib.pyplot as plt\n'
        'plt.rcParams["svg.fonttype"] = "none"\n'
        'with open("cohort_data.csv") as f: rows = list(csv.DictReader(f))\n'
        'out_stem = os.environ["DANQING_OUT_STEM"]\n'
    )
    ok_g, reasons_g = _verify_data_preservation(orig, good_cand, "python")
    assert ok_g is True, reasons_g

    bad_rng = good_cand + "\nvals = np.random.normal(0, 1, 10)\n"
    ok_r, reasons_r = _verify_data_preservation(orig, bad_rng, "python")
    assert ok_r is False and any("RNG" in r for r in reasons_r)

    bad_drop = good_cand.replace("cohort_data.csv", "synthetic_other.csv")
    ok_d, reasons_d = _verify_data_preservation(orig, bad_drop, "python")
    assert ok_d is False and any("Dropped" in r for r in reasons_d)

    # Multimodal patcher + rollback integration inside repair_plot_script_loop
    from danqing import vlm_forensics

    data_csv = tmp_path / "pairs.csv"
    data_csv.write_text("arm,val\nResponder,60\nNon-Responder,25\n", encoding="utf-8")
    src_py = tmp_path / "flawed.py"
    src_py.write_text(
        f'import csv, os\nimport matplotlib\nmatplotlib.use("Agg")\nimport matplotlib.pyplot as plt\n'
        f'with open("{data_csv}", "r") as f: rows = list(csv.DictReader(f))\n'
        f'fig, ax = plt.subplots(figsize=(5.0, 3.4), dpi=180)\n'
        f'ax.bar([r["arm"] for r in rows], [float(r["val"]) for r in rows])\n'
        f'ax.set_ylim(10, 80)\n'
        f'out = os.environ["DANQING_OUT_STEM"]\n'
        f'fig.savefig(f"{{out}}.svg"); fig.savefig(f"{{out}}.png")\n',
        encoding="utf-8",
    )

    calls = {"n": 0}
    clean_fixed = (
        f'import csv, os\nimport matplotlib\nmatplotlib.use("Agg")\nimport matplotlib.pyplot as plt\n'
        f'plt.rcParams["svg.fonttype"] = "none"\n'
        f'with open("{data_csv}", "r") as f: rows = list(csv.DictReader(f))\n'
        f'fig, ax = plt.subplots(figsize=(5.0, 3.4), dpi=220)\n'
        f'ax.scatter(range(len(rows)), [float(r["val"]) for r in rows], color=["#2A7B6F", "#C85A53"], s=65)\n'
        f'ax.set_xticks(range(len(rows)))\nax.set_xticklabels([r["arm"] for r in rows], fontsize=8.5)\n'
        f'ax.set_ylabel("Response (%)", fontsize=9.0, fontweight="bold")\n'
        f'ax.set_title("Cohort Summary", fontsize=10.0, fontweight="bold")\n'
        f'out = os.environ["DANQING_OUT_STEM"]\n'
        f'fig.savefig(f"{{out}}.svg", bbox_inches="tight")\nfig.savefig(f"{{out}}.png", dpi=220, bbox_inches="tight")\n'
    )

    def _fake_analyze(self, image_paths, prompt, **kwargs):
        calls["n"] += 1
        assert len(image_paths) >= 1 and Path(image_paths[0]).is_file()
        if "Blind" in prompt or "STRICT reviewer" in prompt or "overall visual readiness" in prompt.lower():
            return {"status": "OK", "est_call_usd": 0.002, "data": {"score": 9.1, "passed": True, "issues": []}}
        if calls["n"] == 1:
            # First patch tries forbidden RNG -> data guard must reject and keep working script
            return {"status": "OK", "est_call_usd": 0.002, "data": {"full_script": clean_fixed + "\nx = np.random.normal(size=3)\n"}}
        return {"status": "OK", "est_call_usd": 0.002, "data": {"full_script": clean_fixed}}

    monkeypatch.setenv("GEMINI_API_KEY", "test-mm-key")
    monkeypatch.setattr(vlm_forensics.DualTransportVisionClient, "analyze_images", _fake_analyze)

    rep = repair_plot_script_loop(
        src_py,
        output_stem=tmp_path / "repaired_out",
        language="python",
        max_rounds=3,
        target_width_in=5.0,
        transport="gemini_api",
        model="gemini-4-neon",
    )
    assert rep["rollback_count"] >= 1
    assert rep["converged"] is True
    assert rep["final_audit"]["honesty_finding_count"] == 0


def test_compile_figure_script_from_bundle_offline(tmp_path: Path) -> None:
    data_csv = tmp_path / "arm_summary.csv"
    data_csv.write_text("arm,val\nResponder,8.2\nNon-Responder,3.4\n", encoding="utf-8")
    bundle = {
        "bundle_id": "test_bundle",
        "n_units": 12,
        "unit_of_inference": "patient",
        "claims": [{"claim_id": "CLM_001", "statement": "Responder expansion exceeds Non-Responder", "entities": ["Responder", "Non-Responder"]}],
    }
    res = compile_figure_script_from_bundle(
        bundle,
        data_files=[data_csv],
        output_stem=tmp_path / "compiled_fig",
        language="python",
        transport="off",
    )
    assert Path(res["compiled_script_path"]).is_file()
    assert res["repair_result"]["converged"] is True
    assert (tmp_path / "compiled_fig.svg").is_file()


def test_sprite_matting_zero_text_retry_and_graph_table_normalizers(tmp_path: Path) -> None:
    # 1. White-bg icon -> alpha-matted 256x256 RGBA with transparent corners
    im = Image.new("RGB", (120, 120), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    dr.ellipse((28, 28, 92, 92), fill=(78, 121, 167))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    matted = _clean_and_matte_sprite_png(buf.getvalue(), target_size=256)
    with Image.open(io.BytesIO(matted)) as out_im:
        assert out_im.size == (256, 256)
        assert out_im.mode == "RGBA"
        assert out_im.getpixel((0, 0))[3] == 0
        assert out_im.getpixel((128, 128))[3] > 200

    # 2. Zero-text gate triggers retry once and accepts clean second try
    ver_calls = {"n": 0}
    def _mock_ver(_bytes):
        ver_calls["n"] += 1
        return {"has_text": ver_calls["n"] == 1, "detected_text": "MAC" if ver_calls["n"] == 1 else ""}

    sp = generate_entity_sprite(
        "Macrophage",
        entity_type="Macrophage",
        color="#4F9D8D",
        output_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        mock_image_fn=lambda _lbl, _p: buf.getvalue(),
        mock_verify_fn=_mock_ver,
    )
    assert ver_calls["n"] == 2
    assert sp["verified_zero_text"] is True
    assert sp["png_path"] and Path(sp["png_path"]).is_file()

    # 3. Auto-normalize raw graph & raw table -> zero-collision SVG
    norm_g = auto_normalize_mechanism_graph({
        "title": "Stage 1: myeloid_checkpoint_axis",
        "nodes": [
            {"id": "mac", "label": "Mac_SPP1", "entity_type": "Macrophage", "compartment": "Stroma_Niche", "tier": 0, "color": "#FF00FF"},
            {"id": "cd8", "label": "CD8_Tem_GZMB", "entity_type": "CD8+ T", "compartment": "Effector_Pool", "tier": 1, "color": "#00FF00"},
        ],
        "edges": [{"source": "mac", "target": "cd8", "relation": "inhibits", "label": "Signal -> Exhaustion"}],
    })
    assert norm_g["nodes"][0]["color"] == "#4F9D8D"
    assert "Stage 1" not in norm_g["title"]
    assert "→" in norm_g["edges"][0]["label"]
    sc_res = render_mechanism_schematic_svg(norm_g, tmp_path / "norm_schem.svg", width_in=7.2, sprites={"mac": sp})
    assert sc_res["strict_passed"] is True

    norm_t = normalize_raw_table_to_micrographic_spec({
        "title": "Stage 1B: multivariable_predictor_metrics",
        "footnote": "p_adj=0.004*",
        "rows": [
            {"biomarker_name": "CD8_Tem_GZMB", "odds_ratio": 1.84, "ci_low": 1.32, "ci_high": 2.45, "score_pct": 88.4, "effect_delta": 0.89},
            {"biomarker_name": "Mac_SPP1", "odds_ratio": 0.68, "ci_low": 0.45, "ci_high": 0.96, "score_pct": 64.2, "effect_delta": 0.54},
        ],
    })
    assert any(c["type"] == "ci_forest" for c in norm_t["columns"])
    assert any(c["type"] == "progress_bar" for c in norm_t["columns"])
    tbl_res = render_micrographic_table_svg(norm_t, tmp_path / "norm_tbl.svg", width_in=7.2)
    assert tbl_res["strict_passed"] is True


def test_evaluate_case_deterministically_and_gold_20k_verifier(tmp_path: Path) -> None:
    bench_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    gold_dir = bench_dir / "gold_classic_20k"
    sys.path.insert(0, str(bench_dir))
    sys.path.insert(0, str(gold_dir))
    try:
        from scitruth_visual_bench_20 import evaluate_case_deterministically
        from verify_gold_classic_20k import verify_gold_classic_20k
    finally:
        sys.path.pop(0)
        sys.path.pop(0)

    # Harsh RGB SVG should fail entity_color_apca45 deterministically
    bad_svg = tmp_path / "harsh.svg"
    bad_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="360pt" height="180pt" viewBox="0 0 360 180">'
        '<rect x="0" y="0" width="360" height="180" fill="#FFFFFF"/>'
        '<rect x="20" y="40" width="40" height="80" fill="#FF00FF"/>'
        '<text x="40" y="30" font-size="9pt" fill="#000000">Clean Title</text></svg>',
        encoding="utf-8",
    )
    bad_png = tmp_path / "harsh.png"
    Image.new("RGB", (360, 180), (255, 255, 255)).save(bad_png)
    reg = dict(load_entity_color_registry().get("entities") or {})
    ev = evaluate_case_deterministically(
        svg_path=bad_svg, png_path=bad_png, script_path=None, language="schematic",
        target_width_in=5.0, entity_registry=reg,
    )
    assert ev["entity_color_apca45"] is False

    gold_rep = verify_gold_classic_20k()
    assert gold_rep["passed"] is True, gold_rep["errors"]
    assert gold_rep["manifest"]["unique_pmcids"] == 20000
    assert gold_rep["manifest"]["min_cited_by"] >= 137
    assert gold_rep["figure_norms"]["total_figures"] == 98606
