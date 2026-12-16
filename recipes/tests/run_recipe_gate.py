#!/usr/bin/env python3
"""Automated QA Gate for Danqing Upstream Visual Recipe Layer (`recipes/`).

Verifies:
1. `recipes/index.json` passes `recipe_router.validate_recipe_index()`.
2. All 14 recipes execute cleanly in BOTH `--mode paper` and `--mode ppt` (with `--transparent` on ppt)
   on extreme synthetic stress data (30+ char labels, skew, NaN, dense overlaps).
3. Every render emits 4 valid artifacts (.pdf, .svg, .png, .meta.json), editable vector text,
   semantic placeholder hexes, `min_font_pt >= 7.0` (`paper`) / `>= 10.0` (`ppt`),
   `bold_ratio_observed <= 0.75`, `text_collision_count == 0`, and `clipped_text_count == 0`.
4. Live round-trip integration with downstream `danqing_recolor_figure` on all 5 P0 + 2 P1-CNS SVGs.
5. `danqing audit-visual` AST hygiene check across all 14 recipe scripts + `theme_danqing.py`.
6. R visual foundation (`recipes/core/theme_danqing.R`) smoke test via `Rscript`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CORE_DIR = ROOT / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from danqing.mcp_server import execute_tool
from danqing.recipe_router import load_recipe_index, validate_recipe_index
from danqing.visual_hygiene import audit_visual_bundle
from recipes.core.theme_danqing import SEMANTIC_PALETTE
from recipes.tests.generate_synthetic_data import generate_all_stress_datasets

RECOLOR_ROUNDTRIP_IDS = [
    "butterfly_mirrored_bar",
    "multi_group_banded_volcano",
    "dual_triangle_heatmap",
    "multi_track_aligned_composite",
    "raincloud_diff",
    "oncoprint_clinical_trackstack",
    "multivariate_forest_ablation",
    "km_survival_risktable",
    "gsea_enrichment_composite",
    "upset_multimodal_overlap",
    "clustered_annotated_heatmap",
    "cellchat_chord_circos",
    "paired_locus_trajectory_stack",
    "genomic_track_enhancer_arcs",
    "tss_metaprofile_heatmap",
    "multi_assay_mutation_trackstack",
    "stacked_compartment_trajectory_heatmap",
]


def _run_r_theme_smoke(work_dir: Path) -> dict:
    r_theme = ROOT / "recipes" / "core" / "theme_danqing.R"
    r_out_dir = work_dir / "r_smoke"
    r_out_dir.mkdir(parents=True, exist_ok=True)
    r_code = f"""
source("{r_theme.as_posix()}")
library(ggplot2)
df <- data.frame(
  group = factor(c("Control", "Treatment", "Combo"), levels = c("Control", "Treatment", "Combo")),
  val = c(1.2, 2.4, 3.7)
)
p_paper <- ggplot(df, aes(group, val, fill = group)) +
  geom_col(width = 0.6) +
  scale_fill_danqing_semantic() +
  labs(title = "R Theme Smoke Test", x = "Arm", y = "Score") +
  theme_danqing("paper")
export_danqing_recipe(p_paper, "{(r_out_dir / 'smoke_paper').as_posix()}", mode = "paper", recipe_id = "r_theme_smoke")

p_ppt <- ggplot(df, aes(group, val, fill = group)) +
  geom_col(width = 0.6) +
  scale_fill_danqing_semantic() +
  labs(title = "R Theme PPT Smoke", subtitle = "n = 3 groups", x = "Arm", y = "Score") +
  theme_danqing("ppt")
export_danqing_recipe(p_ppt, "{(r_out_dir / 'smoke_ppt').as_posix()}", mode = "ppt", transparent = TRUE, recipe_id = "r_theme_smoke")
"""
    proc = subprocess.run(["Rscript", "-e", r_code], capture_output=True, text=True)
    if proc.returncode != 0:
        return {"passed": False, "stderr": proc.stderr.strip(), "stdout": proc.stdout.strip()}
    missing = []
    for mode_tag in ("smoke_paper", "smoke_ppt"):
        for ext in (".pdf", ".svg", ".png", ".meta.json"):
            fp = r_out_dir / f"{mode_tag}{ext}"
            if not fp.exists() or fp.stat().st_size == 0:
                missing.append(str(fp))
    return {"passed": len(missing) == 0, "missing": missing}


def run_gate(keep_dir: Path | None = None) -> dict:
    if keep_dir is not None:
        keep_dir.mkdir(parents=True, exist_ok=True)
        return _execute_gate_in_dir(keep_dir)
    with tempfile.TemporaryDirectory(prefix="danqing_recipe_gate_") as td:
        return _execute_gate_in_dir(Path(td))


def _execute_gate_in_dir(work_dir: Path) -> dict:
    idx = load_recipe_index(ROOT / "recipes")
    val_errs = validate_recipe_index(idx, recipes_dir=ROOT / "recipes", check_scripts_exist=True)
    failures: list[str] = []
    if val_errs:
        failures.extend([f"INDEX_SCHEMA: {e}" for e in val_errs])

    inputs_dir = work_dir / "inputs"
    renders_dir = work_dir / "renders"
    recolor_dir = work_dir / "recolored"
    renders_dir.mkdir(parents=True, exist_ok=True)
    recolor_dir.mkdir(parents=True, exist_ok=True)

    manifest = generate_all_stress_datasets(inputs_dir)
    render_results: list[dict] = []
    recipe_scripts: list[Path] = [ROOT / "recipes" / "core" / "theme_danqing.py"]

    for rec in idx.get("recipes", []):
        rid = rec["recipe_id"]
        spath = ROOT / rec["script_path"]
        recipe_scripts.append(spath)
        ds = manifest.get(rid)
        if not ds:
            failures.append(f"{rid}: missing synthetic stress dataset")
            continue

        for mode in ("paper", "ppt"):
            out_prefix = renders_dir / f"{rid}_{mode}"
            cmd = [
                sys.executable,
                str(spath),
                "--data",
                ds["data"],
                "--config",
                ds["config"],
                "--mode",
                mode,
                "--out-prefix",
                str(out_prefix),
            ]
            if mode == "ppt":
                cmd.append("--transparent")
            proc = subprocess.run(cmd, capture_output=True, text=True)
            row_rep = {
                "recipe_id": rid,
                "tier": rec["tier"],
                "mode": mode,
                "returncode": proc.returncode,
                "errors": [],
            }
            if proc.returncode != 0:
                row_rep["errors"].append(f"CLI exit {proc.returncode}: {proc.stderr.strip()[:300]}")
                failures.append(f"{rid}[{mode}]: {row_rep['errors'][-1]}")
                render_results.append(row_rep)
                continue

            pdf_p = out_prefix.with_suffix(".pdf")
            svg_p = out_prefix.with_suffix(".svg")
            png_p = out_prefix.with_suffix(".png")
            meta_p = Path(f"{out_prefix}.meta.json")

            for fp in (pdf_p, svg_p, png_p, meta_p):
                if not fp.exists() or fp.stat().st_size == 0:
                    row_rep["errors"].append(f"Missing or empty artifact: {fp.name}")

            if pdf_p.exists():
                head = pdf_p.read_bytes()[:8]
                if not head.startswith(b"%PDF-"):
                    row_rep["errors"].append("Invalid PDF header")

            if svg_p.exists():
                svg_txt = svg_p.read_text(encoding="utf-8", errors="ignore")
                if "<text" not in svg_txt:
                    row_rep["errors"].append("SVG missing editable <text> nodes")
                expected_hexes = [
                    SEMANTIC_PALETTE[k].lower()
                    for k in rec["semantic_colors_used"]
                    if k in SEMANTIC_PALETTE
                ]
                svg_low = svg_txt.lower()
                if not any(hx in svg_low for hx in expected_hexes):
                    row_rep["errors"].append(f"SVG missing semantic placeholder hexes from {expected_hexes}")

            if meta_p.exists():
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                fstats = meta.get("font_sizes_pt", {})
                min_pt = float(fstats.get("min", 0.0))
                bold_ratio = float(meta.get("bold_ratio_observed", 1.0))
                coll = int(meta.get("text_collision_count", 0))
                clipped = int(meta.get("clipped_text_count", 0))
                row_rep.update(
                    {
                        "min_font_pt": min_pt,
                        "median_font_pt": float(fstats.get("median", 0.0)),
                        "bold_ratio": bold_ratio,
                        "text_collisions": coll,
                        "clipped_texts": clipped,
                    }
                )
                floor_pt = 7.0 if mode == "paper" else 10.0
                if min_pt < floor_pt:
                    row_rep["errors"].append(f"min_font_pt {min_pt} < {floor_pt}")
                if bold_ratio > 0.75:
                    row_rep["errors"].append(f"bold_ratio {bold_ratio} > 0.75")
                if coll > 0:
                    row_rep["errors"].append(f"text_collision_count={coll} > 0")
                if clipped > 0:
                    row_rep["errors"].append(f"clipped_text_count={clipped} > 0")

            if row_rep["errors"]:
                failures.extend([f"{rid}[{mode}]: {e}" for e in row_rep["errors"]])
            render_results.append(row_rep)

    # Downstream Danqing recolor live integration test on 5 P0 + 2 P1-CNS SVGs
    recolor_results: list[dict] = []
    for rid in RECOLOR_ROUNDTRIP_IDS:
        src_svg = renders_dir / f"{rid}_paper.svg"
        dst_svg = recolor_dir / f"{rid}_recolored.svg"
        if not src_svg.exists():
            failures.append(f"recolor[{rid}]: missing source SVG")
            continue
        try:
            res = execute_tool(
                "danqing_recolor_figure",
                {
                    "input_path": str(src_svg),
                    "output_path": str(dst_svg),
                    "palette_id": "cns_harmony_lineage",
                    "write_code_snippets": False,
                    "write_certificate": True,
                },
            )
            ok = dst_svg.exists() and dst_svg.stat().st_size > 0
            cert_path = res.get("certificate_path", "")
            cert_ok = bool(cert_path and Path(cert_path).exists())
            recolor_results.append(
                {
                    "recipe_id": rid,
                    "passed": ok and cert_ok,
                    "output_svg": dst_svg.name,
                    "certificate": Path(cert_path).name if cert_path else "",
                    "palette": "cns_harmony_lineage",
                }
            )
            if not (ok and cert_ok):
                failures.append(f"recolor[{rid}]: output or certificate missing")
        except Exception as exc:
            recolor_results.append({"recipe_id": rid, "passed": False, "error": str(exc)})
            failures.append(f"recolor[{rid}]: {exc}")

    # Danqing audit-visual AST check across all 14 recipe scripts + theme_danqing.py
    vis_report = audit_visual_bundle(scripts=recipe_scripts, images=[], target_width_in=9.2)
    vis_verdict = vis_report.get("verdict", "UNKNOWN")
    if vis_verdict != "VISUAL-CLEAN":
        failures.append(f"audit-visual verdict={vis_verdict}: {vis_report.get('findings', [])[:5]}")

    # R foundation smoke test
    r_smoke = _run_r_theme_smoke(work_dir)
    if not r_smoke.get("passed"):
        failures.append(f"R theme_danqing.R smoke failed: {r_smoke}")

    passed_renders = sum(1 for r in render_results if not r["errors"])
    report = {
        "status": "GATE-PASSED" if not failures else "GATE-FAILED",
        "total_recipes": len(idx.get("recipes", [])),
        "renders_passed": passed_renders,
        "renders_total": len(render_results),
        "recolor_roundtrip_passed": sum(1 for r in recolor_results if r.get("passed")),
        "recolor_roundtrip_total": len(recolor_results),
        "audit_visual_verdict": vis_verdict,
        "r_theme_smoke_passed": bool(r_smoke.get("passed")),
        "failures": failures,
        "render_results": render_results,
        "recolor_results": recolor_results,
    }
    (work_dir / "gate_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full Danqing upstream recipe QA gate.")
    parser.add_argument("--keep-dir", default=None, help="Optional directory to preserve rendered previews & report")
    ns = parser.parse_args()
    rep = run_gate(Path(ns.keep_dir) if ns.keep_dir else None)
    summary = {k: v for k, v in rep.items() if k not in {"render_results"}}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if rep["status"] == "GATE-PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
