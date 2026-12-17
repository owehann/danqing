"""v3.0 tests for unified Danqing provenance (.canvas.json SHA-256), visual oracles, +4 MCP tools, and skill budget."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest

from danqing.cli import main as cli_main
from danqing.mcp_server import TOOLS, execute_tool
from danqing.mpl import extract_figure_canvas_manifest, savefig_verified
from danqing.recipe_runner import ensure_sample_dataset, run_recipe
from danqing.schematic_engine import generate_entity_sprite
from danqing.visual_hygiene import audit_plotting_script, verify_figure_provenance_bundle


def test_v3_recipe_and_mpl_emit_sha256_canvas_manifest_and_catch_pil_paste(tmp_path: Path) -> None:
    csv_p, _ = ensure_sample_dataset("butterfly_mirrored_bar")
    out_pref = tmp_path / "figs" / "fig1_bf"
    res = run_recipe(
        data_path=csv_p,
        out_prefix=out_pref,
        recipe_id="butterfly_mirrored_bar",
        mode="paper",
        profile="nature",
    )
    png_p = Path(res["artifacts"]["png"])
    canvas_p = Path(f"{png_p}.canvas.json")
    assert canvas_p.exists()
    cdata = json.loads(canvas_p.read_text(encoding="utf-8"))
    assert cdata["schema_version"] == "danqing.canvas_manifest.v2.0"
    assert cdata["provenance_format"] == "unified_v2.1"
    assert len(cdata["output_sha256"]) == 64

    # Clean directory passes provenance verification
    ver_ok = verify_figure_provenance_bundle(png_p.parent)
    assert ver_ok["passed"] is True
    assert ver_ok["status"] == "PROVENANCE-VERIFIED"

    # Tamper 1 pixel via PIL (simulating PIL.paste bypass) -> immediately blocked!
    img = Image.open(png_p).convert("RGB")
    px = img.load()
    r, g, b = px[0, 0]
    px[0, 0] = ((r + 17) % 256, g, b)
    img.save(png_p)

    ver_bad = verify_figure_provenance_bundle(png_p.parent)
    assert ver_bad["passed"] is False
    assert any(f["rule_code"] == "CANVAS_PNG_TAMPERED_OR_PIL_PASTE_BYPASS" for f in ver_bad["findings"])

    # CLI audit-visual --figures-dir --fail-on-anomaly must return 1
    rc = cli_main(["audit-visual", "--figures-dir", str(png_p.parent), "--fail-on-anomaly"])
    assert rc == 1

    # Raw unverified PNG without .canvas.json is blocked
    raw_dir = tmp_path / "raw_figs"
    raw_dir.mkdir()
    Image.new("RGB", (64, 64), (255, 255, 255)).save(raw_dir / "unverified.png")
    ver_missing = verify_figure_provenance_bundle(raw_dir)
    assert ver_missing["passed"] is False
    assert any(f["rule_code"] == "MISSING_DANQING_CANVAS_MANIFEST" for f in ver_missing["findings"])


def test_v3_visual_oracles_colorbar_extend_aspect_and_np_clip(tmp_path: Path) -> None:
    # 1. Colorbar truncation without extend
    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=120)
    mat = np.array([[0.0, 2.0], [3.5, 6.8]])
    im = ax.imshow(mat, vmin=0.0, vmax=4.0)
    fig.colorbar(im, ax=ax)  # default extend='neither' clips 6.8 silently
    ax.set_title("Clipped Heatmap", fontsize=10.0, fontweight="bold")
    m_cb = extract_figure_canvas_manifest(fig, target_width_in=6.0)
    plt.close(fig)
    assert any(h["rule_code"] == "COLORBAR_CLIPPING_WITHOUT_EXTEND" for h in m_cb["colorbar_truncation_hits"])

    # Fixed with extend='max' -> 0 truncation hits
    fig2, ax2 = plt.subplots(figsize=(6.0, 4.5), dpi=120)
    im2 = ax2.imshow(mat, vmin=0.0, vmax=4.0)
    fig2.colorbar(im2, ax=ax2, extend="max")
    m_cb2 = extract_figure_canvas_manifest(fig2, target_width_in=6.0)
    plt.close(fig2)
    assert m_cb2["colorbar_truncation_hits"] == []

    # 2. Extreme aspect ratio (spaghetti / toothpick panel)
    fig3, ax3 = plt.subplots(figsize=(10.0, 1.5), dpi=120)
    ax3.plot([0, 1, 2], [1, 2, 3])
    m_asp = extract_figure_canvas_manifest(fig3, target_width_in=9.0)
    plt.close(fig3)
    assert any(h["rule_code"] == "EXTREME_PANEL_ASPECT_RATIO" for h in m_asp["aspect_ratio_hits"])

    # 3. savefig_verified writes output_sha256
    fig4, ax4 = plt.subplots(figsize=(6.0, 4.5), dpi=120)
    ax4.plot([0, 1, 2], [1, 2, 3])
    ax4.set_title("Clean Curve", fontsize=11.0, fontweight="bold")
    ax4.set_xlabel("Time", fontsize=9.5)
    ax4.set_ylabel("Signal", fontsize=9.5)
    ax4.tick_params(labelsize=8.5)
    out4 = tmp_path / "clean_curve.png"
    m4 = savefig_verified(fig4, out4, target_width_in=6.0, strict=True)
    plt.close(fig4)
    assert len(m4["output_sha256"]) == 64
    assert verify_figure_provenance_bundle(tmp_path)["passed"] is True

    # 4. AST undisclosed np.clip() detection
    bad_script = tmp_path / "plot_clip.py"
    bad_script.write_text(
        "import numpy as np\nimport matplotlib.pyplot as plt\nx = np.clip([1, 5, 10], 0, 4)\nplt.plot(x)\n",
        encoding="utf-8",
    )
    rep = audit_plotting_script(bad_script)
    assert any(f["rule_code"] == "UNDISCLOSED_DATA_CLIPPING" for f in rep["findings"])

    good_script = tmp_path / "plot_clip_ok.py"
    good_script.write_text(
        "import numpy as np\nimport matplotlib.pyplot as plt\n"
        "x = np.clip([1, 5, 10], 0, 4)\nplt.title('Values clipped at [0, 4]')\nplt.plot(x)\n",
        encoding="utf-8",
    )
    rep_ok = audit_plotting_script(good_script)
    assert not any(f["rule_code"] == "UNDISCLOSED_DATA_CLIPPING" for f in rep_ok["findings"])


def test_v3_mcp_tools_schematic_flag_and_skill_budget(tmp_path: Path) -> None:
    tool_names = {t["name"] for t in TOOLS}
    for req in ("danqing_recipes", "danqing_plot", "danqing_audit_visual", "danqing_verify_bundle"):
        assert req in tool_names

    rec_res = execute_tool("danqing_recipes", {"action": "validate"})
    assert rec_res["status"] == "VALID"
    assert rec_res["recipe_count"] == 31

    # v3.1 UNKNOWN_DANQING_RECIPE_ID whitelist guard (CLI, runner, MCP)
    chk_bad = execute_tool("danqing_recipes", {"action": "check_ids", "recipe_ids": ["forest_plot", "dual_track_paired_forest"]})
    assert chk_bad["valid"] is False
    assert chk_bad["unknown_ids"] == ["forest_plot"]
    assert chk_bad["errors"][0]["code"] == "UNKNOWN_DANQING_RECIPE_ID"

    from danqing.cli import main as danqing_cli_main
    from danqing.recipe_runner import RecipeRunError, run_recipe

    assert danqing_cli_main(["recipes", "--check-ids", "forest_plot", "--json"]) == 1
    assert danqing_cli_main(["recipes", "--check-ids", "dual_track_paired_forest", "decision_roadmap_matrix", "--json"]) == 0

    csv_p, _ = ensure_sample_dataset("raincloud_diff")
    with pytest.raises(RecipeRunError) as exc_info:
        run_recipe(data_path=csv_p, out_prefix=tmp_path / "bad_rec", recipe_id="forest_plot")
    assert exc_info.value.code == "UNKNOWN_DANQING_RECIPE_ID"

    # v3.1 New recipes render cleanly in paper & ppt modes with intact SHA-256 provenance and pass audit-visual
    for new_rid in ("dual_track_paired_forest", "decision_roadmap_matrix"):
        s_csv, s_cfg = ensure_sample_dataset(new_rid)
        for m in ("paper", "ppt"):
            sub_dir = tmp_path / f"{new_rid}_{m}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            res_new = run_recipe(
                data_path=s_csv,
                config_path=s_cfg,
                out_prefix=sub_dir / new_rid,
                recipe_id=new_rid,
                mode=m,
            )
            assert res_new["ok"] is True
            prov = verify_figure_provenance_bundle(sub_dir)
            assert prov["passed"] is True, prov
            from danqing.visual_hygiene import audit_visual_bundle

            av_new = audit_visual_bundle(figures_dir=str(sub_dir))
            assert av_new["passed"] is True, av_new

    plot_res = execute_tool(
        "danqing_plot",
        {"data_path": str(csv_p), "out_prefix": str(tmp_path / "mcp_rc"), "recipe_id": "raincloud_diff"},
    )
    assert plot_res["ok"] is True
    ver_res = execute_tool("danqing_verify_bundle", {"figures_dir": str(tmp_path)})
    assert ver_res["passed"] is True

    # Schematic explicit degradation flag + strict block
    sp = generate_entity_sprite("CD8 T cell", transport="off")
    assert sp["degraded_glyph"] is True
    with pytest.raises(RuntimeError, match="GLYPH_FALLBACK_BLOCKED_IN_STRICT_MODE"):
        generate_entity_sprite("CD8 T cell", transport="off", strict_no_glyph_fallback=True)

    # Skill & rule context-budget diet check (prevents eviction from <skills>)
    repo = Path(__file__).resolve().parents[1]
    assert (repo / "skills" / "danqing" / "SKILL.md").stat().st_size <= 3500
    assert (repo / "rules" / "AGENTS.md").stat().st_size <= 3500
