"""Deterministic upstream CNS visual recipe registry validator & router for Danqing.

Zero external dependencies (stdlib only) so `danqing`, `gewu`, and `wenshu` can share
one canonical recipe catalog without pulling heavy runtime dependencies.

CLI usage:
    python -m danqing.recipe_router --list
    python -m danqing.recipe_router --validate
    python -m danqing.recipe_router --intent "two-arm opposing pathway comparison" --mode ppt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Sequence

STAT_TYPE_TO_RECIPE: dict[str, str] = {
    "two_arm_opposing": "butterfly_mirrored_bar",
    "opposing_enrichment": "butterfly_mirrored_bar",
    "multi_group_de": "multi_group_banded_volcano",
    "multi_cluster_volcano": "multi_group_banded_volcano",
    "dual_matrix": "dual_triangle_heatmap",
    "dual_metric_corr": "dual_triangle_heatmap",
    "multitrack_cohort": "multi_track_aligned_composite",
    "pathway_multitrack": "multi_track_aligned_composite",
    "group_distribution": "raincloud_diff",
    "two_group_diff": "raincloud_diff",
    "multi_cohort_corr": "faceted_bubble_corr",
    "external_validation_matrix": "faceted_bubble_corr",
    "compartment_fc_fc": "fc_fc_diagonal_band",
    "fc_fc_comparison": "fc_fc_diagonal_band",
    "circular_grouped": "circular_grouped_bar",
    "many_category_bar": "circular_grouped_bar",
    "mantel_network": "mantel_network_heatmap",
    "ligand_receptor_corr": "mantel_network_heatmap",
    "dense_scatter": "density_contour_scatter",
    "outlier_density": "density_contour_scatter",
    "oncoprint_multimodal": "oncoprint_clinical_trackstack",
    "clinical_trackstack": "oncoprint_clinical_trackstack",
    "continuous_survival": "continuous_spline_hazard",
    "dose_response_hazard": "continuous_spline_hazard",
    "paired_pre_post": "paired_donor_slope_trajectory",
    "donor_trajectory": "paired_donor_slope_trajectory",
    "multivariate_clinical_cox": "multivariate_forest_ablation",
    "soc_confounder_forest": "multivariate_forest_ablation",
    "kaplan_meier": "km_survival_risktable",
    "survival_km": "km_survival_risktable",
    "gsea_enrichment": "gsea_enrichment_composite",
    "pathway_gsea": "gsea_enrichment_composite",
    "roc_pr_biomarker": "roc_pr_calibration_dca",
    "clinical_roc_dca": "roc_pr_calibration_dca",
    "spatial_umap_niche": "spatial_umap_niche_panel",
    "single_cell_spatial_niche": "spatial_umap_niche_panel",
    "genomic_track_arcs": "genomic_track_enhancer_arcs",
    "enhancer_promoter_loops": "genomic_track_enhancer_arcs",
    "tss_footprinting": "tss_metaprofile_heatmap",
    "chip_atac_metaprofile": "tss_metaprofile_heatmap",
    "clustered_multiomics_heatmap": "clustered_annotated_heatmap",
    "annotated_atlas_heatmap": "clustered_annotated_heatmap",
    "cellchat_signaling": "cellchat_chord_circos",
    "ligand_receptor_chord": "cellchat_chord_circos",
    "multimodal_overlap": "upset_multimodal_overlap",
    "upset_intersection": "upset_multimodal_overlap",
    "pseudotime_trajectory": "pseudotime_trajectory_ridge",
    "spatial_margin_wave": "pseudotime_trajectory_ridge",
    "high_density_atlas_heatmap": "high_density_raster_heatmap",
    "peak_gene_raster_heatmap": "high_density_raster_heatmap",
    "single_cell_embedding": "single_cell_embedding_atlas",
    "umap_pseudotime_atlas": "single_cell_embedding_atlas",
    "paired_locus_trajectory": "paired_locus_trajectory_stack",
    "compartment_peak_stack": "paired_locus_trajectory_stack",
    "multi_assay_mutation_validation": "multi_assay_mutation_trackstack",
    "bulk_sc_allele_trackstack": "multi_assay_mutation_trackstack",
    "stacked_compartment_trajectory": "stacked_compartment_trajectory_heatmap",
    "multi_region_pseudotime_bands": "stacked_compartment_trajectory_heatmap",
    "dual_track_forest": "dual_track_paired_forest",
    "paired_forest_ablation": "dual_track_paired_forest",
    "decision_roadmap": "decision_roadmap_matrix",
    "wetlab_decision_matrix": "decision_roadmap_matrix",
}

_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_RECIPE_ID_RE = re.compile(r"^[a-z][a-z0-9_]+$")
_ASPECT_RE = re.compile(r"^[0-9.]+x[0-9.]+$")
_VALID_TIERS = frozenset({"P0", "P1", "P1-CNS"})
_VALID_CATEGORIES = frozenset(
    {"comparison", "volcano", "heatmap", "composite", "distribution", "clinical", "genomics", "spatial"}
)
_VALID_SEMANTIC_KEYS = frozenset(
    {
        "up_highlight",
        "down_highlight",
        "neutral_bg",
        "accent_1",
        "accent_2",
        "accent_3",
        "accent_4",
    }
)
_VALID_POST_STEPS = frozenset({"recolor", "compile-layout", "audit"})


def get_recipes_dir() -> Path:
    """Resolve the canonical `recipes/` directory (env override -> repo root -> plugin copy)."""
    env_dir = os.environ.get("DANQING_RECIPES_DIR", "").strip()
    if env_dir:
        env_candidate = Path(env_dir).expanduser().resolve()
        if (env_candidate / "index.json").exists():
            return env_candidate
    repo_candidate = Path(__file__).resolve().parents[2] / "recipes"
    if (repo_candidate / "index.json").exists():
        return repo_candidate
    plugin_candidate = Path.home() / ".gemini" / "config" / "plugins" / "danqing" / "recipes"
    if (plugin_candidate / "index.json").exists():
        return plugin_candidate
    return repo_candidate


def validate_recipe_ids(
    recipe_ids: Sequence[str],
    *,
    recipes_dir: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed whitelist check that every recipe_id exists in recipes/index.json."""
    import difflib

    idx = load_recipe_index(recipes_dir)
    valid_ids = sorted(str(r["recipe_id"]) for r in idx.get("recipes", []) if r.get("recipe_id"))
    valid_set = set(valid_ids)
    unknown: list[str] = []
    suggestions: dict[str, list[str]] = {}
    errors: list[dict[str, Any]] = []

    for raw in recipe_ids:
        rid = str(raw or "").strip()
        if not rid or rid == "auto":
            continue
        if rid not in valid_set:
            unknown.append(rid)
            close = difflib.get_close_matches(rid, valid_ids, n=3, cutoff=0.35)
            if not close:
                toks = [t for t in rid.lower().split("_") if len(t) >= 3]
                close = [v for v in valid_ids if any(t in v.lower() for t in toks)][:3]
            suggestions[rid] = close
            hint = f" Closest valid IDs: {close}" if close else ""
            errors.append(
                {
                    "code": "UNKNOWN_DANQING_RECIPE_ID",
                    "severity": "CRITICAL",
                    "recipe_id": rid,
                    "suggestions": close,
                    "detail": f"Recipe ID '{rid}' is not registered in recipes/index.json.{hint}",
                }
            )
    return {
        "valid": len(unknown) == 0,
        "checked_count": len([r for r in recipe_ids if str(r or "").strip()]),
        "registered_count": len(valid_ids),
        "unknown_ids": unknown,
        "suggestions": suggestions,
        "errors": errors,
    }


_RECIPE_TEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"""["'](?:recipe_id|recommended_recipe|primary_recipe|danqing_recipe)["']\s*[:=]\s*["']([a-zA-Z0-9_-]+)["']"""),
    re.compile(r"""danqing\s+plot[^\n]*?--recipe(?:=|\s+)["']?([a-zA-Z0-9_-]+)["']?"""),
    re.compile(r"""--recipe(?:=|\s+)["']?([a-zA-Z0-9_-]+)["']?"""),
    re.compile(r"""\brun_recipe\s*\(\s*["']([a-zA-Z0-9_-]+)["']"""),
    re.compile(r"""recipes/[a-z_]+/([a-z][a-z0-9_]+)\.(?:py|R)\b"""),
    re.compile(r"""\brecipe\s*=\s*["']([a-z][a-z0-9_]+)["']"""),
)
_RECIPE_JSON_KEYS = frozenset({"recipe_id", "recommended_recipe", "primary_recipe", "danqing_recipe"})
_RECIPE_SCAN_EXTS = frozenset({".py", ".r", ".md", ".txt", ".json"})


def _extract_recipe_ids_from_json_obj(obj: Any, out: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in _RECIPE_JSON_KEYS and isinstance(v, str) and v.strip():
                out.append(v.strip())
            elif kl == "visual_intent_hints" and isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        for rk in ("recipe_id", "recommended_recipe", "recipe"):
                            rv = item.get(rk)
                            if isinstance(rv, str) and rv.strip():
                                out.append(rv.strip())
                    elif isinstance(item, str) and _RECIPE_ID_RE.match(item.strip()):
                        out.append(item.strip())
            else:
                _extract_recipe_ids_from_json_obj(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _extract_recipe_ids_from_json_obj(item, out)


def discover_recipe_ids_in_paths(
    scan_paths: Sequence[str | Path] = (),
    *,
    figures_dir: str | Path | None = None,
    evidence_bundle: str | Path | None = None,
) -> dict[str, Any]:
    """Discover all Danqing recipe_ids referenced across scripts, manifests, figures_dir, and evidence_bundle."""
    files_to_scan: list[Path] = []
    seen_files: set[Path] = set()

    def _add_path(raw_p: str | Path | None) -> None:
        if not raw_p:
            return
        p = Path(raw_p)
        if not p.exists():
            return
        if p.is_file():
            rp = p.resolve()
            if rp not in seen_files:
                seen_files.add(rp)
                files_to_scan.append(rp)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if not child.is_file():
                    continue
                if any(part.startswith(".") or part in {"__pycache__", ".venv", "99_archive_superseded"} for part in child.parts):
                    continue
                if child.suffix.lower() in _RECIPE_SCAN_EXTS:
                    rp = child.resolve()
                    if rp not in seen_files:
                        seen_files.add(rp)
                        files_to_scan.append(rp)

    for sp in scan_paths:
        _add_path(sp)
    _add_path(figures_dir)
    _add_path(evidence_bundle)

    found_ids: list[str] = []
    sources: dict[str, list[str]] = {}
    custom_verified_plates = 0

    for fp in files_to_scan:
        low_name = fp.name.lower()
        file_ids: list[str] = []
        if low_name.endswith(".json"):
            try:
                obj = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
                _extract_recipe_ids_from_json_obj(obj, file_ids)
            except (OSError, json.JSONDecodeError, ValueError):
                pass
            if not file_ids and (low_name.endswith(".canvas.json") or low_name.endswith(".cert.json")):
                custom_verified_plates += 1
        else:
            try:
                txt = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                txt = ""
            for pat in _RECIPE_TEXT_PATTERNS:
                for m in pat.finditer(txt):
                    rid = m.group(1).strip()
                    if rid:
                        file_ids.append(rid)
        for rid in file_ids:
            if rid == "auto":
                continue
            found_ids.append(rid)
            sources.setdefault(rid, [])
            if fp.name not in sources[rid]:
                sources[rid].append(fp.name)

    unique_ids = sorted(set(found_ids))
    return {
        "found_ids": unique_ids,
        "occurrence_count": len(found_ids),
        "sources": sources,
        "scanned_files_count": len(files_to_scan),
        "custom_verified_plates_count": custom_verified_plates,
    }


def audit_recipe_whitelist(
    scan_paths: Sequence[str | Path] = (),
    *,
    figures_dir: str | Path | None = None,
    evidence_bundle: str | Path | None = None,
    recipes_dir: Path | None = None,
) -> dict[str, Any]:
    """Discover recipe IDs across scripts/manifests/figures_dir/evidence_bundle and enforce whitelist."""
    disc = discover_recipe_ids_in_paths(
        scan_paths,
        figures_dir=figures_dir,
        evidence_bundle=evidence_bundle,
    )
    res = validate_recipe_ids(disc["found_ids"], recipes_dir=recipes_dir)
    res["found_ids"] = disc["found_ids"]
    res["sources"] = disc["sources"]
    res["scanned_files_count"] = disc["scanned_files_count"]
    res["custom_verified_plates_count"] = disc["custom_verified_plates_count"]
    return res


def load_recipe_index(recipes_dir: Path | None = None) -> dict[str, Any]:
    """Load `recipes/index.json` as a parsed dictionary."""
    rdir = Path(recipes_dir) if recipes_dir else get_recipes_dir()
    idx_path = rdir / "index.json"
    if not idx_path.exists():
        raise FileNotFoundError(f"Danqing recipe index not found: {idx_path}")
    return json.loads(idx_path.read_text(encoding="utf-8"))


def validate_recipe_index(
    index_data: dict[str, Any],
    recipes_dir: Path | None = None,
    check_scripts_exist: bool = True,
) -> list[str]:
    """Validate `recipes/index.json` strictly without external `jsonschema` dependency."""
    errors: list[str] = []
    if not isinstance(index_data, dict):
        return ["Root index.json must be a JSON object."]

    if index_data.get("schema_version") != "danqing.recipe_index.v1.0":
        errors.append("schema_version must equal 'danqing.recipe_index.v1.0'.")

    pal = index_data.get("semantic_placeholder_palette")
    req_pal_keys = {
        "up_highlight",
        "down_highlight",
        "neutral_bg",
        "accent_1",
        "accent_2",
        "accent_3",
        "accent_4",
        "ink_paper",
        "ink_ppt",
        "secondary_axis",
    }
    if not isinstance(pal, dict):
        errors.append("semantic_placeholder_palette must be an object.")
    else:
        missing_pk = sorted(req_pal_keys - set(pal.keys()))
        if missing_pk:
            errors.append(f"semantic_placeholder_palette missing keys: {missing_pk}")
        for k, v in pal.items():
            if not isinstance(v, str) or not _HEX_RE.match(v):
                errors.append(f"semantic_placeholder_palette[{k}] invalid hex: {v!r}")

    recipes = index_data.get("recipes")
    if not isinstance(recipes, list) or not recipes:
        errors.append("recipes must be a non-empty list.")
        return errors

    repo_root = (Path(recipes_dir) if recipes_dir else get_recipes_dir()).parent
    seen_ids: set[str] = set()
    req_fields = (
        "recipe_id",
        "title",
        "tier",
        "category",
        "replaces",
        "triggers",
        "statistical_intents",
        "required_columns",
        "optional_columns",
        "language",
        "script_path",
        "supported_modes",
        "default_aspect",
        "semantic_colors_used",
        "danqing_post_pipeline",
        "verified",
    )
    for idx, rec in enumerate(recipes):
        prefix = f"recipes[{idx}]"
        if not isinstance(rec, dict):
            errors.append(f"{prefix}: entry must be an object.")
            continue
        for f in req_fields:
            if f not in rec:
                errors.append(f"{prefix}: missing required field '{f}'.")
        rid = str(rec.get("recipe_id", ""))
        if not _RECIPE_ID_RE.match(rid):
            errors.append(f"{prefix}: invalid recipe_id '{rid}'.")
        elif rid in seen_ids:
            errors.append(f"{prefix}: duplicate recipe_id '{rid}'.")
        seen_ids.add(rid)

        if rec.get("tier") not in _VALID_TIERS:
            errors.append(f"{prefix} ({rid}): invalid tier {rec.get('tier')!r}.")
        if rec.get("category") not in _VALID_CATEGORIES:
            errors.append(f"{prefix} ({rid}): invalid category {rec.get('category')!r}.")
        if rec.get("language") not in {"python", "r"}:
            errors.append(f"{prefix} ({rid}): invalid language {rec.get('language')!r}.")

        for list_f in ("replaces", "triggers", "statistical_intents", "required_columns"):
            val = rec.get(list_f)
            if not isinstance(val, list) or not val or not all(isinstance(x, str) for x in val):
                errors.append(f"{prefix} ({rid}): '{list_f}' must be a non-empty string array.")
        if not isinstance(rec.get("optional_columns"), list):
            errors.append(f"{prefix} ({rid}): 'optional_columns' must be an array.")

        modes = rec.get("supported_modes")
        if not isinstance(modes, list) or not set(modes).issubset({"paper", "ppt"}) or not modes:
            errors.append(f"{prefix} ({rid}): invalid supported_modes {modes!r}.")

        aspect = rec.get("default_aspect")
        if not isinstance(aspect, dict) or not {"paper", "ppt"}.issubset(aspect.keys()):
            errors.append(f"{prefix} ({rid}): default_aspect must have 'paper' and 'ppt'.")
        else:
            for mk in ("paper", "ppt"):
                if not _ASPECT_RE.match(str(aspect.get(mk, ""))):
                    errors.append(f"{prefix} ({rid}): invalid default_aspect[{mk}]={aspect.get(mk)!r}.")

        scols = rec.get("semantic_colors_used")
        if not isinstance(scols, list) or not scols or not set(scols).issubset(_VALID_SEMANTIC_KEYS):
            errors.append(f"{prefix} ({rid}): invalid semantic_colors_used {scols!r}.")

        post = rec.get("danqing_post_pipeline")
        if not isinstance(post, list) or not post or not set(post).issubset(_VALID_POST_STEPS):
            errors.append(f"{prefix} ({rid}): invalid danqing_post_pipeline {post!r}.")

        if not isinstance(rec.get("verified"), bool):
            errors.append(f"{prefix} ({rid}): 'verified' must be boolean.")

        spath = str(rec.get("script_path", ""))
        if not spath.startswith("recipes/"):
            errors.append(f"{prefix} ({rid}): script_path must start with 'recipes/': {spath!r}")
        elif check_scripts_exist and not (repo_root / spath).exists():
            errors.append(f"{prefix} ({rid}): script_path does not exist on disk: {repo_root / spath}")

    return errors


def _tokenize(text: str) -> set[str]:
    low = text.lower()
    latin = set(re.findall(r"[a-z0-9_]+", low))
    cjk = set(re.findall(r"[\u4e00-\u9fff]{2,}", text))
    # Also add 2-char CJK bigrams for Chinese trigger matching
    for chunk in list(cjk):
        for i in range(len(chunk) - 1):
            cjk.add(chunk[i : i + 2])
    return latin | cjk


def route_recipes(
    intent: str = "",
    columns: Sequence[str] | None = None,
    replaces_hint: str = "",
    mode: str = "paper",
    top_k: int = 3,
    recipes_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Rank Danqing upstream CNS recipes by intent, replaces alias, and available columns."""
    idx = load_recipe_index(recipes_dir)
    recipes = idx.get("recipes", [])
    q_text = f"{intent} {replaces_hint}".strip()
    q_low = q_text.lower()
    q_tokens = _tokenize(q_text)
    col_set = {c.strip().lower() for c in (columns or []) if c.strip()}

    scored: list[tuple[float, dict[str, Any]]] = []
    for rec in recipes:
        if mode not in rec.get("supported_modes", []):
            continue
        score = 0.0
        reasons: list[str] = []

        rid = str(rec["recipe_id"])
        if rid in q_low:
            score += 12.0
            reasons.append(f"direct recipe_id match '{rid}'")

        for st in rec.get("statistical_intents", []):
            if st.lower() in q_low:
                score += 8.0
                reasons.append(f"statistical_intent '{st}'")

        for rep in rec.get("replaces", []):
            if rep.lower() in q_low:
                score += 5.0
                reasons.append(f"upgrades '{rep}'")

        for trig in rec.get("triggers", []):
            t_low = trig.lower()
            if t_low in q_low:
                score += 6.0
                reasons.append(f"trigger '{trig}'")
            else:
                overlap = q_tokens & _tokenize(trig)
                if overlap:
                    score += 1.5 * min(len(overlap), 3)

        title_overlap = q_tokens & _tokenize(str(rec.get("title", "")))
        if title_overlap:
            score += 1.2 * min(len(title_overlap), 3)

        if col_set:
            req_cols = [c.lower() for c in rec.get("required_columns", [])]
            matched_req = [c for c in req_cols if c in col_set]
            if req_cols:
                cov = len(matched_req) / len(req_cols)
                score += 6.0 * cov
                if matched_req:
                    reasons.append(f"columns {matched_req}")

        # Slight tie-break preference for verified P0/P1-CNS recipes
        if rec.get("verified"):
            score += 0.2
        if rec.get("tier") == "P0":
            score += 0.15

        if score > 0.35 or not q_text and not col_set:
            cmd = (
                f"python {rec['script_path']} --data input.csv --mode {mode} "
                f"--out-prefix output/{rid}"
            )
            scored.append(
                (
                    round(score, 3),
                    {
                        "recipe_id": rid,
                        "title": rec["title"],
                        "tier": rec["tier"],
                        "category": rec["category"],
                        "score": round(score, 3),
                        "reasons": reasons[:4],
                        "script_path": rec["script_path"],
                        "required_columns": rec["required_columns"],
                        "replaces": rec["replaces"],
                        "cli_template": cmd,
                    },
                )
            )

    scored.sort(key=lambda item: (-item[0], item[1]["recipe_id"]))
    return [item[1] for item in scored[: max(1, int(top_k))]]


def recommend_recipe_for_stat_type(
    stat_type: str, recipes_dir: Path | None = None
) -> dict[str, Any]:
    """Map a statistical structure identifier (used by Gewu/Wenshu) to a Danqing recipe."""
    key = str(stat_type or "").strip().lower()
    idx = load_recipe_index(recipes_dir)
    by_id = {r["recipe_id"]: r for r in idx.get("recipes", [])}
    rid = STAT_TYPE_TO_RECIPE.get(key)
    if rid and rid in by_id:
        rec = by_id[rid]
        return {
            "stat_type": key,
            "recipe_id": rid,
            "title": rec["title"],
            "tier": rec["tier"],
            "script_path": rec["script_path"],
            "required_columns": rec["required_columns"],
            "danqing_post_pipeline": rec["danqing_post_pipeline"],
        }
    ranked = route_recipes(intent=key, top_k=1, recipes_dir=recipes_dir)
    if ranked:
        top = ranked[0]
        return {
            "stat_type": key,
            "recipe_id": top["recipe_id"],
            "title": top["title"],
            "tier": top["tier"],
            "script_path": top["script_path"],
            "required_columns": top["required_columns"],
            "danqing_post_pipeline": ["recolor", "compile-layout", "audit"],
        }
    return {
        "stat_type": key,
        "recipe_id": "multi_track_aligned_composite",
        "title": by_id.get("multi_track_aligned_composite", {}).get("title", "Multi-Track Aligned Composite"),
        "tier": "P0",
        "script_path": "recipes/composite/multi_track_aligned_composite.py",
        "required_columns": ["feature", "group", "score", "pval"],
        "danqing_post_pipeline": ["recolor", "compile-layout", "audit"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m danqing.recipe_router",
        description="Danqing upstream CNS visual recipe catalog validator & router",
    )
    parser.add_argument("--list", action="store_true", help="List all registered recipes")
    parser.add_argument("--validate", action="store_true", help="Validate recipes/index.json")
    parser.add_argument("--intent", default="", help="Free-text plot intent or biological goal")
    parser.add_argument("--replaces", default="", help="Basic chart type to upgrade (e.g. bar plot)")
    parser.add_argument("--columns", default="", help="Comma-separated available data columns")
    parser.add_argument("--stat-type", default="", help="Canonical Gewu/Wenshu stat_type key")
    parser.add_argument("--adapt", action="store_true", help="Auto-adapt wide/messy CSV/TSV/XLSX table via danqing.data_adapter")
    parser.add_argument("--data", default="", help="Input table path for --adapt")
    parser.add_argument("--out-dir", default="", help="Output directory for --adapt")
    parser.add_argument("--mode", choices=["paper", "ppt"], default="paper")
    parser.add_argument("--top-k", type=int, default=3)
    ns = parser.parse_args(argv)

    rdir = get_recipes_dir()
    if ns.validate:
        idx = load_recipe_index(rdir)
        errs = validate_recipe_index(idx, recipes_dir=rdir, check_scripts_exist=True)
        out = {
            "status": "VALID" if not errs else "INVALID",
            "recipes_dir": str(rdir),
            "recipe_count": len(idx.get("recipes", [])),
            "errors": errs,
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if not errs else 1

    if ns.adapt:
        if not ns.data or not ns.out_dir:
            print(json.dumps({"error": "--adapt requires both --data and --out-dir"}))
            return 1
        from .data_adapter import adapt_table_for_danqing

        res = adapt_table_for_danqing(ns.data, ns.out_dir, caption=ns.intent)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("adapted_ok") else 1

    if ns.stat_type:
        res = recommend_recipe_for_stat_type(ns.stat_type, recipes_dir=rdir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if ns.list:
        idx = load_recipe_index(rdir)
        rows = [
            {
                "recipe_id": r["recipe_id"],
                "tier": r["tier"],
                "category": r["category"],
                "title": r["title"],
                "verified": r["verified"],
            }
            for r in idx.get("recipes", [])
        ]
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0

    cols = [c.strip() for c in ns.columns.split(",") if c.strip()] if ns.columns else None
    matches = route_recipes(
        intent=ns.intent,
        columns=cols,
        replaces_hint=ns.replaces,
        mode=ns.mode,
        top_k=ns.top_k,
        recipes_dir=rdir,
    )
    print(json.dumps(matches, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
