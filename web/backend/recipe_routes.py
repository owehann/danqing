"""FastAPI router for Danqing Upstream Plot Studio (`/api/v2/recipes`).

Provides stateless/ephemeral tabular inspection, recipe recommendation, 1-click sample rendering,
custom CSV/TSV/XLSX/Parquet rendering via Danqing's 29 CNS recipes, optional Stage-2 lossless
recoloring, and lossless PDF/SVG/PNG/JSON artifact downloads.

Memory-safe for `DANQING_LOW_MEMORY=1` (Render 512 MB free tier): zero top-level matplotlib/pandas
imports; all heavy rendering runs in isolated short-lived subprocesses via `danqing.recipe_runner`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.responses import JSONResponse

from danqing.recipe_runner import (
    SUPPORTED_DATA_EXTENSIONS,
    RecipeRunError,
    ensure_sample_dataset,
    inspect_tabular_file,
    list_recipes_catalog,
    run_recipe,
)

recipe_router = APIRouter(prefix="/api/v2/recipes", tags=["recipes"])

LOW_MEMORY_MODE = os.environ.get("DANQING_LOW_MEMORY", "0").strip().lower() in ("1", "true", "yes")
MAX_RECIPE_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_RECIPE_JOBS = 12 if LOW_MEMORY_MODE else 40
JOB_TTL_SEC = 900.0 if LOW_MEMORY_MODE else 1800.0

_JOB_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_SAFE_NAME_RE = re.compile(r"[^\w\-.]+")
_KIND_MEDIA: dict[str, tuple[str, str]] = {
    "png": ("image/png", "png"),
    "pdf": ("application/pdf", "pdf"),
    "svg": ("image/svg+xml", "svg"),
    "meta": ("application/json", "meta.json"),
}


@dataclass
class RecipeJob:
    job_id: str
    recipe_id: str
    workdir: Path
    artifacts: dict[str, Path]
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)


_JOBS_LOCK = threading.Lock()
RECIPE_JOBS: dict[str, RecipeJob] = {}


def _cleanup_expired_jobs_locked() -> None:
    now = time.time()
    for jid, job in list(RECIPE_JOBS.items()):
        if (now - job.last_accessed) > JOB_TTL_SEC:
            RECIPE_JOBS.pop(jid, None)
            shutil.rmtree(job.workdir, ignore_errors=True)
    if len(RECIPE_JOBS) > MAX_RECIPE_JOBS:
        oldest = sorted(RECIPE_JOBS.values(), key=lambda j: j.last_accessed)
        for job in oldest[: len(RECIPE_JOBS) - MAX_RECIPE_JOBS]:
            RECIPE_JOBS.pop(job.job_id, None)
            shutil.rmtree(job.workdir, ignore_errors=True)


def _register_job(job: RecipeJob) -> None:
    with _JOBS_LOCK:
        _cleanup_expired_jobs_locked()
        RECIPE_JOBS[job.job_id] = job
        _cleanup_expired_jobs_locked()


def _get_job(job_id: str) -> RecipeJob | None:
    if not _JOB_ID_RE.match(job_id):
        return None
    with _JOBS_LOCK:
        _cleanup_expired_jobs_locked()
        job = RECIPE_JOBS.get(job_id)
        if job is not None:
            job.last_accessed = time.time()
        return job


def _safe_upload_name(filename: str | None) -> str:
    base = Path(filename or "uploaded_data.csv").name
    stem = _SAFE_NAME_RE.sub("_", Path(base).stem).strip("._") or "uploaded_data"
    ext = Path(base).suffix.lower()
    if ext not in SUPPORTED_DATA_EXTENSIONS:
        ext = ".csv"
    return f"{stem}{ext}"


def _content_disposition(stem: str, ext: str) -> str:
    clean = _SAFE_NAME_RE.sub("_", stem).strip("._") or "danqing_figure"
    full = f"{clean}.{ext.lstrip('.')}"
    return f'attachment; filename="{full}"; filename*=UTF-8\'\'{quote(full)}'


@recipe_router.get("")
def list_v2_recipes(
    category: str = Query(default=""),
    tier: str = Query(default=""),
    search: str = Query(default=""),
) -> dict[str, Any]:
    recipes = list_recipes_catalog(category=category, tier=tier, search=search)
    all_recipes = list_recipes_catalog()
    categories = sorted({str(r.get("category", "")) for r in all_recipes if r.get("category")})
    return {
        "count": len(recipes),
        "categories": categories,
        "recipes": [
            {
                "recipe_id": r["recipe_id"],
                "title": r["title"],
                "tier": r["tier"],
                "category": r["category"],
                "replaces": r.get("replaces", []),
                "triggers": r.get("triggers", []),
                "required_columns": r.get("required_columns", []),
                "optional_columns": r.get("optional_columns", []),
                "supported_modes": r.get("supported_modes", ["paper", "ppt"]),
                "default_aspect": r.get("default_aspect", {}),
                "verified": bool(r.get("verified", False)),
            }
            for r in recipes
        ],
    }


@recipe_router.post("/inspect-data")
async def inspect_v2_recipe_data(
    file: UploadFile | None = File(default=None),
    sample_recipe_id: str | None = Form(default=None),
    intent: str = Form(default=""),
    mode: str = Form(default="paper"),
) -> Response:
    try:
        if sample_recipe_id and sample_recipe_id.strip():
            csv_p, _ = ensure_sample_dataset(sample_recipe_id.strip())
            info = inspect_tabular_file(csv_p, intent=intent, mode=mode, top_k=8)
            info["sample_recipe_id"] = sample_recipe_id.strip()
            return JSONResponse(content=info)

        if file is None:
            return JSONResponse(
                status_code=400,
                content={"error_code": "MISSING_INPUT", "detail": "Provide a tabular file or sample_recipe_id."},
            )

        raw = await file.read(MAX_RECIPE_UPLOAD_BYTES + 1)
        if not raw:
            return JSONResponse(
                status_code=400,
                content={"error_code": "EMPTY_FILE", "detail": "Uploaded file is empty."},
            )
        if len(raw) > MAX_RECIPE_UPLOAD_BYTES:
            return JSONResponse(
                status_code=413,
                content={"error_code": "FILE_TOO_LARGE", "detail": "File exceeds the 20 MB limit."},
            )

        ext = Path(file.filename or "").suffix.lower()
        if ext and ext not in SUPPORTED_DATA_EXTENSIONS:
            return JSONResponse(
                status_code=422,
                content={
                    "error_code": "UNSUPPORTED_FORMAT",
                    "detail": f"Unsupported format '{ext}'. Upload CSV, TSV, TXT, XLSX, or Parquet.",
                },
            )

        with tempfile.TemporaryDirectory(prefix="dq_inspect_") as td:
            tmp_path = Path(td) / _safe_upload_name(file.filename)
            tmp_path.write_bytes(raw)
            info = inspect_tabular_file(tmp_path, intent=intent, mode=mode, top_k=8)
            info["filename"] = Path(file.filename or tmp_path.name).name
            return JSONResponse(content=info)
    except RecipeRunError as exc:
        status = 400 if exc.code in {"INVALID_RECIPE", "INVALID_MODE"} else 422
        return JSONResponse(status_code=status, content={"error_code": exc.code, "detail": exc.detail})
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"error_code": "INSPECT_ERROR", "detail": f"Failed to inspect data: {exc}"},
        )


@recipe_router.post("/render")
async def render_v2_recipe(
    file: UploadFile | None = File(default=None),
    sample_recipe_id: str | None = Form(default=None),
    recipe_id: str = Form(default="auto"),
    mode: str = Form(default="paper"),
    profile: str = Form(default="nature"),
    palette_id: str = Form(default=""),
    column_mapping: str = Form(default="{}"),
    title: str = Form(default=""),
    subtitle: str = Form(default=""),
    panel_tag: str = Form(default=""),
    transparent: bool = Form(default=False),
    auto_adapt: bool = Form(default=True),
    intent: str = Form(default=""),
) -> Response:
    try:
        col_map_raw = json.loads(column_mapping) if (column_mapping and column_mapping.strip()) else {}
        if not isinstance(col_map_raw, dict):
            return JSONResponse(
                status_code=400,
                content={"error_code": "INVALID_MAPPING", "detail": "column_mapping must be a JSON object."},
            )
        col_map = {str(k): str(v) for k, v in col_map_raw.items() if str(k).strip() and str(v).strip()}
    except json.JSONDecodeError as exc:
        return JSONResponse(
            status_code=400,
            content={"error_code": "INVALID_MAPPING", "detail": f"Invalid column_mapping JSON: {exc}"},
        )

    workdir = Path(tempfile.mkdtemp(prefix="dq_recipe_job_"))
    try:
        config_path: Path | None = None
        if sample_recipe_id and sample_recipe_id.strip():
            sample_rid = sample_recipe_id.strip()
            data_path, config_path = ensure_sample_dataset(sample_rid)
            eff_recipe_id = recipe_id.strip() if (recipe_id and recipe_id.strip() != "auto") else sample_rid
        elif file is not None:
            raw = await file.read(MAX_RECIPE_UPLOAD_BYTES + 1)
            if not raw:
                shutil.rmtree(workdir, ignore_errors=True)
                return JSONResponse(
                    status_code=400,
                    content={"error_code": "EMPTY_FILE", "detail": "Uploaded file is empty."},
                )
            if len(raw) > MAX_RECIPE_UPLOAD_BYTES:
                shutil.rmtree(workdir, ignore_errors=True)
                return JSONResponse(
                    status_code=413,
                    content={"error_code": "FILE_TOO_LARGE", "detail": "File exceeds the 20 MB limit."},
                )
            ext = Path(file.filename or "").suffix.lower()
            if ext and ext not in SUPPORTED_DATA_EXTENSIONS:
                shutil.rmtree(workdir, ignore_errors=True)
                return JSONResponse(
                    status_code=422,
                    content={
                        "error_code": "UNSUPPORTED_FORMAT",
                        "detail": f"Unsupported format '{ext}'. Upload CSV, TSV, TXT, XLSX, or Parquet.",
                    },
                )
            data_path = workdir / _safe_upload_name(file.filename)
            data_path.write_bytes(raw)
            eff_recipe_id = recipe_id.strip() or "auto"
        else:
            shutil.rmtree(workdir, ignore_errors=True)
            return JSONResponse(
                status_code=400,
                content={"error_code": "MISSING_INPUT", "detail": "Upload a data file or provide sample_recipe_id."},
            )

        out_prefix = workdir / "out" / "figure"
        res = run_recipe(
            data_path=data_path,
            out_prefix=out_prefix,
            recipe_id=eff_recipe_id,
            mode=mode.strip() or "paper",
            profile=profile.strip() or "nature",
            config_path=config_path,
            column_mapping=col_map or None,
            palette_id=palette_id.strip() or None,
            title=title.strip() or None,
            subtitle=subtitle.strip() or None,
            panel_tag=panel_tag.strip() or None,
            transparent=bool(transparent),
            auto_adapt=bool(auto_adapt),
            intent=intent.strip(),
        )

        job_id = uuid.uuid4().hex
        art_paths = {k: Path(v) for k, v in res["artifacts"].items()}
        _register_job(
            RecipeJob(
                job_id=job_id,
                recipe_id=str(res["recipe_id"]),
                workdir=workdir,
                artifacts=art_paths,
            )
        )

        return JSONResponse(
            content={
                "ok": True,
                "job_id": job_id,
                "recipe_id": res["recipe_id"],
                "recipe_title": res["recipe_title"],
                "category": res["category"],
                "tier": res["tier"],
                "mode": res["mode"],
                "profile": res["profile"],
                "palette_id": res["palette_id"],
                "adapted_info": res["adapted_info"],
                "meta": res["meta"],
                "recolor_summary": res["recolor_summary"],
                "artifacts": {
                    "png": f"/api/v2/recipes/jobs/{job_id}/png",
                    "pdf": f"/api/v2/recipes/jobs/{job_id}/pdf",
                    "svg": f"/api/v2/recipes/jobs/{job_id}/svg",
                    "meta": f"/api/v2/recipes/jobs/{job_id}/meta",
                },
            }
        )
    except RecipeRunError as exc:
        shutil.rmtree(workdir, ignore_errors=True)
        status = 400 if exc.code in {"INVALID_RECIPE", "INVALID_MODE", "INVALID_PROFILE"} else 422
        return JSONResponse(status_code=status, content={"error_code": exc.code, "detail": exc.detail})
    except Exception as exc:
        shutil.rmtree(workdir, ignore_errors=True)
        return JSONResponse(
            status_code=500,
            content={"error_code": "RENDER_ERROR", "detail": f"Recipe rendering error: {exc}"},
        )


@recipe_router.get("/jobs/{job_id}/{kind}")
def get_v2_recipe_job_artifact(
    job_id: str,
    kind: str,
    download: int = Query(default=0),
) -> Response:
    if kind not in _KIND_MEDIA:
        raise HTTPException(status_code=404, detail="Unknown artifact kind")
    job = _get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Recipe job not found or expired")
    target = job.artifacts.get(kind)
    if target is None or not target.exists():
        raise HTTPException(status_code=404, detail="Artifact file missing")

    media_type, ext = _KIND_MEDIA[kind]
    headers: dict[str, str] = {"Cache-Control": "private, max-age=300"}
    if download:
        headers["Content-Disposition"] = _content_disposition(f"danqing_{job.recipe_id}", ext)
    return Response(content=target.read_bytes(), media_type=media_type, headers=headers)
