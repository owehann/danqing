"""Shared upstream CNS recipe execution engine for Danqing CLI (`danqing plot`) and Web Studio.

Design invariants:
- Zero top-level imports of heavy plotting libraries (`matplotlib`, `pandas`, `pyarrow`) so
  core CLI startup and `DANQING_LOW_MEMORY=1` web servers remain lightweight.
- All recipe rendering and sample dataset generation execute in isolated short-lived subprocesses
  (`sys.executable`) so OS memory is reclaimed immediately on exit.
- Strict whitelist resolution of `recipe_id` against `recipes/index.json` (zero path traversal).
- Seamless Stage-2 handoff into lossless `danqing_recolor_figure` when a target `palette_id` is supplied.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .recipe_router import get_recipes_dir, load_recipe_index, route_recipes
from .table_studio import TableParseError, parse_tabular_bytes

SUPPORTED_DATA_EXTENSIONS = frozenset({".csv", ".tsv", ".txt", ".xlsx", ".xls", ".parquet"})
VALID_MODES = frozenset({"paper", "ppt"})
VALID_PROFILES = frozenset({"semantic", "nature", "cell", "replicate"})


class RecipeRunError(RuntimeError):
    """Structured error raised when recipe validation, adaptation, or rendering fails."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


def _repo_root_for(recipes_dir: Path | None = None) -> tuple[Path, Path]:
    rdir = Path(recipes_dir).resolve() if recipes_dir else get_recipes_dir().resolve()
    return rdir, rdir.parent


def list_recipes_catalog(
    *,
    category: str = "",
    tier: str = "",
    search: str = "",
    recipes_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Return recipe entries from `recipes/index.json` with optional filtering."""
    idx = load_recipe_index(recipes_dir)
    cat_f = category.strip().lower()
    tier_f = tier.strip().lower()
    q_f = search.strip().lower()
    out: list[dict[str, Any]] = []
    for rec in idx.get("recipes", []):
        if cat_f and str(rec.get("category", "")).lower() != cat_f:
            continue
        if tier_f and str(rec.get("tier", "")).lower() != tier_f:
            continue
        if q_f:
            hay = " ".join(
                [
                    str(rec.get("recipe_id", "")),
                    str(rec.get("title", "")),
                    str(rec.get("category", "")),
                    " ".join(str(x) for x in rec.get("replaces", [])),
                    " ".join(str(x) for x in rec.get("triggers", [])),
                    " ".join(str(x) for x in rec.get("required_columns", [])),
                ]
            ).lower()
            if q_f not in hay:
                continue
        out.append(dict(rec))
    return out


def _read_tabular_preview(
    data_path: Path,
    *,
    max_preview_rows: int = 8,
    max_preview_cols: int = 12,
) -> tuple[list[str], int, list[list[str]]]:
    """Read columns, row count, and preview rows without importing matplotlib."""
    ext = data_path.suffix.lower()
    if ext not in SUPPORTED_DATA_EXTENSIONS:
        raise RecipeRunError(
            "UNSUPPORTED_FORMAT",
            f"Unsupported data format '{ext}'. Supported: CSV, TSV, TXT, XLSX, XLS, Parquet.",
        )

    if ext == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-untyped]

            tbl = pq.read_table(data_path)
            cols = [str(c) for c in tbl.column_names]
            n_rows = int(tbl.num_rows)
            head_tbl = tbl.slice(0, max_preview_rows)
            col_names_cut = cols[:max_preview_cols]
            col_lists = [head_tbl[c].to_pylist() for c in col_names_cut]
            preview_rows = [
                ["" if col_lists[ci][ri] is None else str(col_lists[ci][ri]) for ci in range(len(col_names_cut))]
                for ri in range(len(col_lists[0]) if col_lists else 0)
            ]
            return cols, n_rows, preview_rows
        except ImportError:
            try:
                import pandas as pd  # type: ignore[import-untyped]

                df = pd.read_parquet(data_path)
                cols = [str(c) for c in df.columns]
                n_rows = int(len(df))
                head_df = df.iloc[:max_preview_rows, :max_preview_cols]
                preview_rows = [
                    ["" if (v is None or (isinstance(v, float) and v != v)) else str(v) for v in row]
                    for row in head_df.itertuples(index=False, name=None)
                ]
                return cols, n_rows, preview_rows
            except Exception as exc:
                raise RecipeRunError(
                    "PARQUET_READ_FAILED",
                    f"Parquet reading requires pyarrow (`pip install \"danqing[recipes]\"`): {exc}",
                ) from exc
        except Exception as exc:
            raise RecipeRunError("PARQUET_READ_FAILED", f"Failed to read parquet file: {exc}") from exc

    raw_bytes = data_path.read_bytes()
    if not raw_bytes.strip():
        raise RecipeRunError("EMPTY_FILE", "Input data file is empty.")

    try:
        snap = parse_tabular_bytes(raw_bytes, filename=data_path.name)
    except TableParseError as exc:
        raise RecipeRunError("PARSE_FAILED", f"Could not parse tabular file: {exc.detail}") from exc
    except Exception as exc:
        raise RecipeRunError("PARSE_FAILED", f"Could not parse tabular file: {exc}") from exc

    if not snap.grid or not snap.grid[0]:
        raise RecipeRunError("EMPTY_TABLE", "No header or data rows found in input table.")

    sugg = snap.suggestions if isinstance(snap.suggestions, dict) else {}
    h_rows = sugg.get("header_rows")
    b_range = sugg.get("body_range")
    hdr_idx = int(h_rows[1]) if isinstance(h_rows, (list, tuple)) and len(h_rows) == 2 else 0
    hdr_idx = max(0, min(hdr_idx, len(snap.grid) - 1))
    cols = [str(c).strip() for c in snap.grid[hdr_idx]]
    body_start = max(
        hdr_idx + 1,
        int(b_range[0]) if isinstance(b_range, (list, tuple)) and len(b_range) >= 1 else hdr_idx + 1,
    )
    body = snap.grid[body_start:] if body_start < len(snap.grid) else snap.grid[hdr_idx + 1 :]
    preview_rows = [[str(v) for v in row[:max_preview_cols]] for row in body[:max_preview_rows]]
    return cols, len(body), preview_rows


def _column_coverage(required_cols: list[str], available_cols: list[str]) -> tuple[list[str], list[str], float]:
    avail_low = {c.strip().lower(): c for c in available_cols if c.strip()}
    matched: list[str] = []
    missing: list[str] = []
    for req in required_cols:
        if req.strip().lower() in avail_low:
            matched.append(req)
        else:
            missing.append(req)
    cov = (len(matched) / len(required_cols)) if required_cols else 1.0
    return matched, missing, round(cov, 3)


def inspect_tabular_file(
    data_path: str | Path,
    *,
    intent: str = "",
    mode: str = "paper",
    top_k: int = 6,
    max_preview_rows: int = 8,
    max_preview_cols: int = 12,
    recipes_dir: Path | None = None,
) -> dict[str, Any]:
    """Inspect a CSV/TSV/XLSX/Parquet file and rank matching Danqing recipes."""
    dp = Path(data_path).expanduser().resolve()
    if not dp.exists():
        raise RecipeRunError("FILE_NOT_FOUND", f"Input data file not found: {dp}")

    cols, row_count, preview_rows = _read_tabular_preview(
        dp,
        max_preview_rows=max_preview_rows,
        max_preview_cols=max_preview_cols,
    )
    eff_mode = mode if mode in VALID_MODES else "paper"
    idx = load_recipe_index(recipes_dir)
    by_id = {str(r["recipe_id"]): r for r in idx.get("recipes", [])}

    ranked = route_recipes(
        intent=intent,
        columns=cols,
        mode=eff_mode,
        top_k=max(1, int(top_k)),
        recipes_dir=recipes_dir,
    )
    recs: list[dict[str, Any]] = []
    for item in ranked:
        rid = str(item["recipe_id"])
        full = by_id.get(rid, {})
        req_cols = list(full.get("required_columns", item.get("required_columns", [])))
        opt_cols = list(full.get("optional_columns", []))
        matched, missing, cov = _column_coverage(req_cols, cols)
        recs.append(
            {
                **item,
                "optional_columns": opt_cols,
                "matched_required": matched,
                "missing_required": missing,
                "coverage": cov,
            }
        )

    return {
        "filename": dp.name,
        "columns": cols,
        "row_count": row_count,
        "preview_rows": preview_rows,
        "recommendations": recs,
    }


def normalize_data_to_csv(data_path: str | Path, work_dir: Path) -> Path:
    """Normalize CSV/TSV/TXT/XLSX/XLS/Parquet into a clean CSV/TSV readable by all recipes."""
    dp = Path(data_path).expanduser().resolve()
    if not dp.exists():
        raise RecipeRunError("FILE_NOT_FOUND", f"Input data file not found: {dp}")

    ext = dp.suffix.lower()
    if ext not in SUPPORTED_DATA_EXTENSIONS:
        raise RecipeRunError(
            "UNSUPPORTED_FORMAT",
            f"Unsupported data format '{ext}'. Supported: CSV, TSV, TXT, XLSX, XLS, Parquet.",
        )

    if ext in {".csv", ".tsv", ".txt"}:
        return dp

    work_dir.mkdir(parents=True, exist_ok=True)
    out_csv = work_dir / "input_normalized.csv"

    if ext in {".xlsx", ".xls"}:
        try:
            snap = parse_tabular_bytes(dp.read_bytes(), filename=dp.name)
        except TableParseError as exc:
            raise RecipeRunError("PARSE_FAILED", f"Failed to parse Excel workbook: {exc.detail}") from exc
        if not snap.grid:
            raise RecipeRunError("EMPTY_TABLE", "Excel sheet contains no rows.")
        sugg = snap.suggestions if isinstance(snap.suggestions, dict) else {}
        h_rows = sugg.get("header_rows")
        hdr_idx = int(h_rows[1]) if isinstance(h_rows, (list, tuple)) and len(h_rows) == 2 else 0
        hdr_idx = max(0, min(hdr_idx, len(snap.grid) - 1))
        rows = snap.grid[hdr_idx:]
        with out_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            for row in rows:
                writer.writerow([str(c) for c in row])
        return out_csv

    # Parquet -> CSV via lazy pyarrow/pandas
    try:
        import pyarrow.csv as pacsv  # type: ignore[import-untyped]
        import pyarrow.parquet as pq  # type: ignore[import-untyped]

        tbl = pq.read_table(dp)
        pacsv.write_csv(tbl, out_csv)
        return out_csv
    except ImportError:
        try:
            import pandas as pd  # type: ignore[import-untyped]

            pd.read_parquet(dp).to_csv(out_csv, index=False)
            return out_csv
        except Exception as exc:
            raise RecipeRunError(
                "PARQUET_READ_FAILED",
                f"Parquet conversion requires pyarrow (`pip install \"danqing[recipes]\"`): {exc}",
            ) from exc
    except Exception as exc:
        raise RecipeRunError("PARQUET_READ_FAILED", f"Failed to convert parquet to CSV: {exc}") from exc


def _subprocess_env(repo_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    core_dir = str(repo_root / "core")
    root_str = str(repo_root)
    existing = env.get("PYTHONPATH", "")
    parts = [core_dir, root_str] + ([existing] if existing else [])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["MPLBACKEND"] = "Agg"
    return env


def ensure_sample_dataset(
    recipe_id: str,
    *,
    cache_dir: Path | None = None,
    recipes_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Ensure deterministic sample CSV + config JSON exist for a verified recipe."""
    rdir, repo_root = _repo_root_for(recipes_dir)
    idx = load_recipe_index(rdir)
    valid_ids = {str(r["recipe_id"]) for r in idx.get("recipes", [])}
    if recipe_id not in valid_ids:
        raise RecipeRunError(
            "INVALID_RECIPE",
            f"Unknown recipe_id '{recipe_id}'. Run `danqing recipes --list` to see valid recipes.",
        )

    cdir = Path(cache_dir) if cache_dir else (Path(tempfile.gettempdir()) / "danqing_recipe_samples_v1")
    cdir.mkdir(parents=True, exist_ok=True)
    csv_p = cdir / f"{recipe_id}.csv"
    cfg_p = cdir / f"{recipe_id}.config.json"

    if not (csv_p.exists() and cfg_p.exists()):
        gen_script = rdir / "tests" / "generate_synthetic_data.py"
        if not gen_script.exists():
            raise RecipeRunError("MISSING_SAMPLE_GENERATOR", f"Sample generator not found: {gen_script}")
        proc = subprocess.run(
            [sys.executable, str(gen_script), "--out-dir", str(cdir)],
            capture_output=True,
            text=True,
            timeout=90,
            env=_subprocess_env(repo_root),
            check=False,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-600:]
            raise RecipeRunError("SAMPLE_GENERATION_FAILED", f"Failed to generate sample datasets: {tail}")

    if not csv_p.exists():
        raise RecipeRunError("SAMPLE_MISSING", f"Sample dataset missing for recipe '{recipe_id}'.")
    return csv_p, cfg_p


def _run_subprocess_adapt(
    source_path: Path,
    adapt_dir: Path,
    *,
    intent: str,
    repo_root: Path,
    timeout_sec: int = 45,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "danqing.recipe_router",
        "--adapt",
        "--data",
        str(source_path),
        "--out-dir",
        str(adapt_dir),
    ]
    if intent:
        cmd.extend(["--intent", intent])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        env=_subprocess_env(repo_root),
        check=False,
    )
    stdout = (proc.stdout or "").strip()
    if not stdout:
        return {"adapted_ok": False, "status": "ADAPT_NO_OUTPUT", "reason": (proc.stderr or "").strip()[-300:]}
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        return {"adapted_ok": False, "status": "ADAPT_INVALID_JSON", "reason": stdout[-300:]}


def _apply_stage2_recolor(
    *,
    svg_path: Path,
    pdf_path: Path,
    out_prefix: Path,
    palette_id: str,
    dpi: int,
) -> tuple[Path, Path, Path, dict[str, Any]]:
    """Run lossless Stage-2 `danqing_recolor_figure` on generated SVG and PDF, re-rendering PNG."""
    from .mcp_server import execute_tool
    from .pdf_engine import render_pdf_page_to_pil

    recolored_svg = out_prefix.parent / f"{out_prefix.name}_recolored.svg"
    recolored_pdf = out_prefix.parent / f"{out_prefix.name}_recolored.pdf"
    recolored_png = out_prefix.parent / f"{out_prefix.name}_recolored.png"

    svg_res = execute_tool(
        "danqing_recolor_figure",
        {
            "input_path": str(svg_path),
            "output_path": str(recolored_svg),
            "palette_id": palette_id,
            "write_code_snippets": False,
            "write_certificate": False,
        },
    )
    pdf_res = execute_tool(
        "danqing_recolor_figure",
        {
            "input_path": str(pdf_path),
            "output_path": str(recolored_pdf),
            "palette_id": palette_id,
            "write_code_snippets": False,
            "write_certificate": False,
        },
    )

    scale = max(1.0, float(dpi) / 72.0)
    pil_img = render_pdf_page_to_pil(recolored_pdf.read_bytes(), page_index=0, scale=scale)
    pil_img.save(recolored_png, format="PNG", dpi=(dpi, dpi))

    summary = {
        "palette_id": palette_id,
        "svg_ok": recolored_svg.exists(),
        "pdf_ok": recolored_pdf.exists(),
        "png_ok": recolored_png.exists(),
        "pdf_diagnostics": pdf_res.get("diagnostics", {}),
        "svg_diagnostics": svg_res.get("diagnostics", {}),
    }
    return recolored_pdf, recolored_svg, recolored_png, summary


def run_recipe(
    *,
    data_path: str | Path,
    out_prefix: str | Path,
    recipe_id: str = "auto",
    mode: str = "paper",
    profile: str = "nature",
    config_path: str | Path | None = None,
    column_mapping: dict[str, str] | None = None,
    palette_id: str | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    panel_tag: str | None = None,
    transparent: bool = False,
    dpi: int = 300,
    auto_adapt: bool = True,
    intent: str = "",
    timeout_sec: int = 90,
    recipes_dir: Path | None = None,
) -> dict[str, Any]:
    """Render a publication-grade figure from tabular data using Danqing's 29 CNS recipes."""
    if mode not in VALID_MODES:
        raise RecipeRunError("INVALID_MODE", f"Unsupported mode '{mode}'. Choose 'paper' or 'ppt'.")
    if profile not in VALID_PROFILES:
        raise RecipeRunError(
            "INVALID_PROFILE",
            f"Unsupported profile '{profile}'. Choose one of: {sorted(VALID_PROFILES)}.",
        )

    src_path = Path(data_path).expanduser().resolve()
    if not src_path.exists():
        raise RecipeRunError("FILE_NOT_FOUND", f"Input data file not found: {src_path}")

    rdir, repo_root = _repo_root_for(recipes_dir)
    idx = load_recipe_index(rdir)
    by_id = {str(r["recipe_id"]): r for r in idx.get("recipes", [])}

    out_pref = Path(out_prefix).expanduser().resolve()
    out_pref.parent.mkdir(parents=True, exist_ok=True)

    clean_palette = (palette_id or "").strip()
    if clean_palette.lower() in {"", "none", "null"}:
        clean_palette = ""

    adapted_info: dict[str, Any] | None = None
    work_dir = Path(tempfile.mkdtemp(prefix="dq_recipe_run_"))
    try:
        effective_recipe_id = recipe_id.strip() if recipe_id else "auto"
        effective_csv: Path | None = None
        adapted_cfg_path: Path | None = None

        if effective_recipe_id != "auto":
            if effective_recipe_id not in by_id:
                raise RecipeRunError(
                    "UNKNOWN_DANQING_RECIPE_ID",
                    f"UNKNOWN_DANQING_RECIPE_ID: '{effective_recipe_id}' is not registered in recipes/index.json. "
                    f"Run `danqing recipes --list` to see valid recipes.",
                )
            effective_csv = normalize_data_to_csv(src_path, work_dir)
        else:
            # Inspect columns first to see if table already matches a verified recipe directly
            info = inspect_tabular_file(
                src_path,
                intent=intent,
                mode=mode,
                top_k=5,
                recipes_dir=rdir,
            )
            recs = info.get("recommendations", [])
            exact_hit = next((r for r in recs if float(r.get("coverage", 0.0)) >= 1.0), None)
            if exact_hit is not None:
                effective_recipe_id = str(exact_hit["recipe_id"])
                effective_csv = normalize_data_to_csv(src_path, work_dir)
            elif auto_adapt:
                # Try schema-aware adapter in isolated subprocess (handles wide/messy Excel/CSV workbooks)
                adapt_src = src_path
                if src_path.suffix.lower() == ".parquet":
                    adapt_src = normalize_data_to_csv(src_path, work_dir)
                adapt_dir = work_dir / "adapted"
                ad = _run_subprocess_adapt(adapt_src, adapt_dir, intent=intent, repo_root=repo_root)
                adapted_info = ad
                if ad.get("adapted_ok") and ad.get("recipe_id") in by_id:
                    effective_recipe_id = str(ad["recipe_id"])
                    effective_csv = Path(ad["adapted_csv"])
                    if ad.get("config_json") and Path(ad["config_json"]).exists():
                        adapted_cfg_path = Path(ad["config_json"])
                elif recs:
                    effective_recipe_id = str(recs[0]["recipe_id"])
                    effective_csv = normalize_data_to_csv(src_path, work_dir)
                else:
                    raise RecipeRunError(
                        "NO_MATCHING_RECIPE",
                        ad.get("reason")
                        or "Could not automatically match input columns to a Danqing recipe. Pass --recipe and --map.",
                    )
            elif recs:
                effective_recipe_id = str(recs[0]["recipe_id"])
                effective_csv = normalize_data_to_csv(src_path, work_dir)
            else:
                raise RecipeRunError(
                    "NO_MATCHING_RECIPE",
                    "Could not automatically match input columns to a Danqing recipe. Pass --recipe and --map.",
                )

        rec_meta = by_id[effective_recipe_id]
        script_rel = str(rec_meta["script_path"])
        if not script_rel.startswith("recipes/"):
            raise RecipeRunError("INVALID_RECIPE_SCRIPT", f"Unsafe script_path in index: {script_rel}")
        script_abs = (repo_root / script_rel).resolve()
        if not script_abs.exists():
            raise RecipeRunError("MISSING_RECIPE_SCRIPT", f"Recipe script not found on disk: {script_abs}")

        # Merge config sources: adapted config -> user config -> explicit column_mapping
        merged_cfg: dict[str, Any] = {}
        if adapted_cfg_path and adapted_cfg_path.exists():
            loaded = json.loads(adapted_cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                merged_cfg.update(loaded)
        if config_path:
            cp = Path(config_path).expanduser().resolve()
            if not cp.exists():
                raise RecipeRunError("CONFIG_NOT_FOUND", f"Config JSON not found: {cp}")
            loaded_u = json.loads(cp.read_text(encoding="utf-8"))
            if not isinstance(loaded_u, dict):
                raise RecipeRunError("INVALID_CONFIG", "Mapping config JSON must be an object.")
            merged_cfg.update(loaded_u)
        if column_mapping:
            existing_cols = merged_cfg.get("columns")
            cols_dict = dict(existing_cols) if isinstance(existing_cols, dict) else {}
            for k, v in column_mapping.items():
                if k and v:
                    cols_dict[str(k)] = str(v)
            merged_cfg["columns"] = cols_dict

        merged_cfg_path: Path | None = None
        if merged_cfg:
            merged_cfg_path = work_dir / "merged_config.json"
            merged_cfg_path.write_text(json.dumps(merged_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        effective_profile = profile
        if clean_palette and profile != "replicate":
            effective_profile = "semantic"

        assert effective_csv is not None
        cmd = [
            sys.executable,
            str(script_abs),
            "--data",
            str(effective_csv),
            "--mode",
            mode,
            "--profile",
            effective_profile,
            "--out-prefix",
            str(out_pref),
            "--dpi",
            str(int(dpi)),
        ]
        if merged_cfg_path is not None:
            cmd.extend(["--config", str(merged_cfg_path)])
        if title:
            cmd.extend(["--title", title])
        if subtitle:
            cmd.extend(["--subtitle", subtitle])
        if panel_tag:
            cmd.extend(["--panel-tag", panel_tag])
        if transparent and mode == "ppt":
            cmd.append("--transparent")

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=_subprocess_env(repo_root),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RecipeRunError(
                "RECIPE_TIMEOUT",
                f"Recipe '{effective_recipe_id}' exceeded timeout of {timeout_sec}s.",
            ) from exc

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "Unknown recipe execution error").strip()
            lines = [ln for ln in err_tail.splitlines() if ln.strip()]
            concise = " | ".join(lines[-4:]) if lines else err_tail[-500:]
            raise RecipeRunError("RECIPE_EXECUTION_FAILED", concise)

        pdf_p = out_pref.with_suffix(".pdf")
        svg_p = out_pref.with_suffix(".svg")
        png_p = out_pref.with_suffix(".png")
        meta_p = Path(f"{out_pref}.meta.json")
        for req_p in (pdf_p, svg_p, png_p, meta_p):
            if not req_p.exists():
                raise RecipeRunError("MISSING_OUTPUT_ARTIFACT", f"Expected artifact not generated: {req_p.name}")

        meta_data = json.loads(meta_p.read_text(encoding="utf-8"))
        recolor_summary: dict[str, Any] | None = None
        final_pdf, final_svg, final_png = pdf_p, svg_p, png_p

        if clean_palette:
            try:
                final_pdf, final_svg, final_png, recolor_summary = _apply_stage2_recolor(
                    svg_path=svg_p,
                    pdf_path=pdf_p,
                    out_prefix=out_pref,
                    palette_id=clean_palette,
                    dpi=int(dpi),
                )
            except Exception as exc:
                raise RecipeRunError(
                    "STAGE2_RECOLOR_FAILED",
                    f"Stage-2 palette recoloring ('{clean_palette}') failed: {exc}",
                ) from exc

        return {
            "ok": True,
            "recipe_id": effective_recipe_id,
            "recipe_title": str(rec_meta.get("title", effective_recipe_id)),
            "category": str(rec_meta.get("category", "")),
            "tier": str(rec_meta.get("tier", "")),
            "mode": mode,
            "profile": effective_profile,
            "palette_id": clean_palette or None,
            "adapted_info": adapted_info,
            "meta": meta_data,
            "recolor_summary": recolor_summary,
            "artifacts": {
                "pdf": str(final_pdf),
                "svg": str(final_svg),
                "png": str(final_png),
                "meta": str(meta_p),
            },
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
