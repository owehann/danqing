"""End-to-end tests for Danqing `recipes` & `plot` CLI subcommands and `/api/v2/recipes` FastAPI routes."""

from __future__ import annotations

import json
from pathlib import Path

import openpyxl
import pytest
from fastapi.testclient import TestClient

from danqing.cli import main as cli_main
from danqing.recipe_runner import ensure_sample_dataset
from web.backend.app import app


def test_cli_recipes_list_and_validate(capsys: pytest.CaptureFixture[str]) -> None:
    rc_val = cli_main(["recipes", "--validate", "--json"])
    assert rc_val == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["status"] == "VALID"
    assert val_out["recipe_count"] == 31
    assert val_out["errors"] == []

    rc_list = cli_main(["recipes", "--list", "--json"])
    assert rc_list == 0
    list_out = json.loads(capsys.readouterr().out)
    assert list_out["count"] == 31
    ids = {r["recipe_id"] for r in list_out["recipes"]}
    assert "butterfly_mirrored_bar" in ids
    assert "multi_assay_mutation_trackstack" in ids
    assert "stacked_compartment_trajectory_heatmap" in ids


def test_cli_recipes_recommend_and_plot_butterfly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path, _ = ensure_sample_dataset("butterfly_mirrored_bar")

    rc_rec = cli_main(["recipes", "--recommend", str(csv_path), "--json"])
    assert rc_rec == 0
    rec_out = json.loads(capsys.readouterr().out)
    assert rec_out["row_count"] >= 4
    assert rec_out["recommendations"][0]["recipe_id"] == "butterfly_mirrored_bar"
    assert rec_out["recommendations"][0]["coverage"] == 1.0

    out_prefix = tmp_path / "bf_nature"
    rc_plot = cli_main(
        [
            "plot",
            str(csv_path),
            "--recipe",
            "butterfly_mirrored_bar",
            "--mode",
            "paper",
            "--profile",
            "nature",
            "--title",
            "Pathway Enrichment Test",
            "-o",
            str(out_prefix),
            "--json",
        ]
    )
    assert rc_plot == 0
    plot_out = json.loads(capsys.readouterr().out)
    assert plot_out["ok"] is True
    assert plot_out["recipe_id"] == "butterfly_mirrored_bar"
    assert plot_out["meta"]["text_collision_count"] == 0
    for key in ("pdf", "svg", "png", "meta"):
        p = Path(plot_out["artifacts"][key])
        assert p.exists() and p.stat().st_size > 100


def test_cli_plot_column_remap_and_stage2_recolor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Build a CSV with custom non-default column names to verify --map + --recolor
    custom_csv = tmp_path / "custom_groups.csv"
    rows = ["Treatment,Metric"]
    for idx in range(12):
        rows.append(f"Control,{2.1 + (idx % 4) * 0.25:.3f}")
        rows.append(f"Treated,{4.8 + (idx % 5) * 0.31:.3f}")
    custom_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    out_prefix = tmp_path / "rc_recolored"
    rc = cli_main(
        [
            "plot",
            str(custom_csv),
            "--recipe",
            "raincloud_diff",
            "--map",
            "group=Treatment",
            "--map",
            "value=Metric",
            "--recolor",
            "okabe_ito",
            "-o",
            str(out_prefix),
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["recipe_id"] == "raincloud_diff"
    assert out["palette_id"] == "okabe_ito"
    assert out["recolor_summary"]["pdf_ok"] is True
    assert out["recolor_summary"]["svg_ok"] is True
    assert out["recolor_summary"]["png_ok"] is True
    assert Path(out["artifacts"]["pdf"]).read_bytes().startswith(b"%PDF")
    assert Path(out["artifacts"]["png"]).read_bytes().startswith(b"\x89PNG")
    assert b"<svg" in Path(out["artifacts"]["svg"]).read_bytes()


def test_cli_plot_xlsx_auto_adapt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Wide multi-group Excel workbook with no explicit recipe -> triggers data_adapter
    xlsx_path = tmp_path / "wide_cohort.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "CohortScores"
    ws.append(["Vehicle", "Anti_TIM3", "Combo"])
    for i in range(10):
        ws.append([1.2 + i * 0.08, 2.1 + i * 0.11, 3.8 + i * 0.14])
    wb.save(xlsx_path)

    out_prefix = tmp_path / "xlsx_auto"
    rc = cli_main(
        [
            "plot",
            str(xlsx_path),
            "--recipe",
            "auto",
            "-o",
            str(out_prefix),
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["adapted_info"] is not None
    assert out["adapted_info"]["adapted_ok"] is True
    assert out["recipe_id"] == "raincloud_diff"
    assert Path(out["artifacts"]["pdf"]).exists()
    assert Path(out["artifacts"]["svg"]).exists()
    assert Path(out["artifacts"]["png"]).exists()


def test_api_recipes_catalog_inspect_render_and_security(tmp_path: Path) -> None:
    client = TestClient(app)

    # 1. Catalog
    r_cat = client.get("/api/v2/recipes")
    assert r_cat.status_code == 200
    cat_body = r_cat.json()
    assert cat_body["count"] == 31
    assert len(cat_body["recipes"]) == 31
    assert "comparison" in cat_body["categories"]

    # 2. Inspect sample dataset
    r_insp_sample = client.post(
        "/api/v2/recipes/inspect-data",
        data={"sample_recipe_id": "butterfly_mirrored_bar", "mode": "paper"},
    )
    assert r_insp_sample.status_code == 200
    insp_s = r_insp_sample.json()
    assert "category" in insp_s["columns"]
    assert insp_s["recommendations"][0]["recipe_id"] == "butterfly_mirrored_bar"

    # 3. Inspect uploaded CSV
    csv_bytes = b"group,value\nCtrl,1.2\nCtrl,1.5\nCtrl,1.7\nCtrl,1.4\nDrug,3.1\nDrug,3.4\nDrug,3.8\nDrug,3.5\n"
    r_insp_up = client.post(
        "/api/v2/recipes/inspect-data",
        files={"file": ("cohort.csv", csv_bytes, "text/csv")},
        data={"mode": "paper"},
    )
    assert r_insp_up.status_code == 200
    insp_u = r_insp_up.json()
    assert insp_u["columns"] == ["group", "value"]
    assert insp_u["row_count"] == 8

    # 4. Render 1-click sample + Stage-2 recolor
    r_ren = client.post(
        "/api/v2/recipes/render",
        data={
            "sample_recipe_id": "raincloud_diff",
            "recipe_id": "raincloud_diff",
            "mode": "paper",
            "profile": "nature",
            "palette_id": "okabe_ito",
        },
    )
    assert r_ren.status_code == 200
    ren = r_ren.json()
    assert ren["ok"] is True
    assert ren["palette_id"] == "okabe_ito"
    job_id = ren["job_id"]

    # 5. Fetch all 4 artifacts and check magic bytes
    r_png = client.get(f"/api/v2/recipes/jobs/{job_id}/png")
    assert r_png.status_code == 200
    assert r_png.content.startswith(b"\x89PNG")

    r_pdf = client.get(f"/api/v2/recipes/jobs/{job_id}/pdf?download=1")
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF")
    assert "attachment" in r_pdf.headers.get("content-disposition", "")

    r_svg = client.get(f"/api/v2/recipes/jobs/{job_id}/svg")
    assert r_svg.status_code == 200
    assert b"<svg" in r_svg.content

    r_meta = client.get(f"/api/v2/recipes/jobs/{job_id}/meta")
    assert r_meta.status_code == 200
    assert r_meta.json()["recipe_id"] == "raincloud_diff"

    # 6. Render real uploaded CSV
    r_ren_up = client.post(
        "/api/v2/recipes/render",
        files={"file": ("cohort.csv", csv_bytes, "text/csv")},
        data={"recipe_id": "raincloud_diff", "mode": "ppt", "profile": "nature"},
    )
    assert r_ren_up.status_code == 200
    assert r_ren_up.json()["mode"] == "ppt"

    # 7. Security: invalid recipe_id and path traversal job_id rejected
    r_bad_rec = client.post(
        "/api/v2/recipes/render",
        data={"sample_recipe_id": "../etc/passwd", "recipe_id": "../etc/passwd"},
    )
    assert r_bad_rec.status_code in (400, 422)

    r_bad_job = client.get("/api/v2/recipes/jobs/../../etc/passwd/png")
    assert r_bad_job.status_code in (400, 404)

    r_bad_job2 = client.get("/api/v2/recipes/jobs/not_a_hex_id/png")
    assert r_bad_job2.status_code == 404
