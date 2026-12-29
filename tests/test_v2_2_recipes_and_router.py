"""Tests for Danqing v3.2.0 upstream CNS visual recipe registry, router, and downstream recolor round-trip."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from danqing import __version__
from danqing.mcp_server import execute_tool
from danqing.recipe_router import (
    load_recipe_index,
    recommend_recipe_for_stat_type,
    route_recipes,
    validate_recipe_index,
)
from recipes.tests.generate_synthetic_data import generate_all_stress_datasets


def test_version_is_2_2_0() -> None:
    assert __version__ == "4.0.10"


def test_recipe_index_schema_and_14_recipes_valid() -> None:
    idx = load_recipe_index(ROOT / "recipes")
    errs = validate_recipe_index(idx, recipes_dir=ROOT / "recipes", check_scripts_exist=True)
    assert errs == [], f"Invalid recipes/index.json: {errs}"
    recipes = idx["recipes"]
    assert len(recipes) >= 14
    tiers = {r["tier"] for r in recipes}
    assert {"P0", "P1", "P1-CNS"}.issubset(tiers)
    assert all(r["verified"] is True for r in recipes)


def test_route_recipes_and_stat_type_mapping() -> None:
    hits_bf = route_recipes(intent="两组对称对比 opposing pathway enrichment", replaces_hint="bar plot", mode="ppt")
    assert hits_bf and hits_bf[0]["recipe_id"] == "butterfly_mirrored_bar"

    hits_spl = recommend_recipe_for_stat_type("continuous_survival", recipes_dir=ROOT / "recipes")
    assert hits_spl["recipe_id"] == "continuous_spline_hazard"

    hits_for = recommend_recipe_for_stat_type("multivariate_clinical_cox", recipes_dir=ROOT / "recipes")
    assert hits_for["recipe_id"] == "multivariate_forest_ablation"


def test_recipe_cli_and_downstream_recolor_roundtrip(tmp_path: Path) -> None:
    manifest = generate_all_stress_datasets(tmp_path / "inputs")
    ds = manifest["butterfly_mirrored_bar"]
    out_prefix = tmp_path / "out" / "bf_paper"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "recipes/comparison/butterfly_mirrored_bar.py"),
            "--data",
            ds["data"],
            "--config",
            ds["config"],
            "--mode",
            "paper",
            "--out-prefix",
            str(out_prefix),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    for suffix in (".pdf", ".svg", ".png", ".meta.json"):
        fp = Path(f"{out_prefix}{suffix}")
        assert fp.exists() and fp.stat().st_size > 0

    meta = json.loads(Path(f"{out_prefix}.meta.json").read_text(encoding="utf-8"))
    assert meta["font_sizes_pt"]["min"] >= 7.0
    assert meta["bold_ratio_observed"] <= 0.75
    assert meta["text_collision_count"] == 0
    assert meta["clipped_text_count"] == 0

    # Lossless Stage-2 downstream recolor integration
    recolored = tmp_path / "out" / "bf_recolored.svg"
    res = execute_tool(
        "danqing_recolor_figure",
        {
            "input_path": f"{out_prefix}.svg",
            "output_path": str(recolored),
            "palette_id": "cns_harmony_lineage",
            "write_code_snippets": False,
            "write_certificate": True,
        },
    )
    assert recolored.exists() and recolored.stat().st_size > 0
    assert Path(res["certificate_path"]).exists()


def test_data_adapter_separate_col_grim_and_console_jargon(tmp_path: Path) -> None:
    from danqing.data_adapter import adapt_table_for_danqing
    from danqing.table_gates import audit_source_free_published_table
    from danqing.visual_hygiene import audit_visual_bundle

    # 1. Data adapter: wide 2-arm table -> butterfly_mirrored_bar without manual mapping
    wide_csv = tmp_path / "wide_two_arm.csv"
    wide_csv.write_text(
        "Experiment,Arm_A_Signal,Arm_B_Signal\nPathway_1,1.2,3.4\nPathway_2,2.5,0.9\nPathway_3,4.1,2.2\n",
        encoding="utf-8",
    )
    ad = adapt_table_for_danqing(wide_csv, tmp_path / "adapted")
    assert ad["adapted_ok"] is True
    assert ad["recipe_id"] == "butterfly_mirrored_bar"

    # 2. Separate-column N/Mean/SD GRIM catches impossible N=10, Mean=3.14 and passes N=20, Mean=3.15
    bad_res = audit_source_free_published_table(
        ["Characteristic", "N", "Mean", "SD"],
        [["Symptom Score (0-10 integer)", "10", "3.14", "0.85"]],
    )
    assert len(bad_res["grim_inconsistencies"]) >= 1

    good_res = audit_source_free_published_table(
        ["Characteristic", "N", "Mean", "SD"],
        [["Symptom Score (0-10 integer)", "20", "3.15", "1.18"]],
    )
    assert len(good_res["grim_inconsistencies"]) == 0

    # 3. Console jargon AST catches Palantir/Firth/Tobit on plot axes
    bad_plot = tmp_path / "plot_console_jargon.py"
    bad_plot.write_text(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "ax.set_xlabel('Palantir pseudotime (CLR)')\n"
        "ax.set_ylabel('Firth HR (Plate-2 Tobit)')\n",
        encoding="utf-8",
    )
    vis = audit_visual_bundle(scripts=[bad_plot], images=[])
    assert vis["verdict"] == "VISUAL-REJECTED"
    assert any(f["rule_code"] == "MAIN_FIGURE_CONSOLE_JARGON" for f in vis["findings"])

