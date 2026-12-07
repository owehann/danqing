"""FastAPI router for Danqing Table Studio v2 (samples, RawSnapshot parsing, .xlsx/.docx/.zip exports)."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import pikepdf
from fastapi import APIRouter, File, Form, Response, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from danqing.certificate import build_defect_ticket_bundle, extract_defect_findings_from_report
from danqing.cross_modal_forensics import audit_cross_modal_bundle, audit_source_data_figure_roundtrip
from danqing.table_compute import compute_statistical_table
from danqing.table_gates import audit_source_free_published_table, run_table_gates
from danqing.table_studio import (
    TableParseError,
    export_rule_bundle_zip,
    export_styled_docx,
    export_styled_xlsx,
    parse_tabular_bytes,
    parse_tabular_paste,
)

table_router = APIRouter(prefix="/api/v2/tables", tags=["tables"])

MAX_TABLE_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB stateless memory guard
REPO_ROOT = Path(__file__).resolve().parents[2]
TABLES_BENCH_DIR = REPO_ROOT / "bench" / "tables"
MANIFEST_PATH = TABLES_BENCH_DIR / "MANIFEST.json"
OUT_DIR = TABLES_BENCH_DIR / "out"

# Cached sample preview thumbnails (first 6 rows x 5 cols of raw grid)
_SAMPLES_CACHE: list[dict[str, Any]] | None = None


class TableExportPayload(BaseModel):
    filename_stem: str = "danqing_table"
    title: str = "Table 1"
    subtitle: str = ""
    preset: str = "cns_three_line"
    spanners: list[dict[str, Any]] = Field(default_factory=list)
    headers: list[dict[str, Any]] = Field(default_factory=list)
    blocks: list[dict[str, Any]] = Field(default_factory=list)
    footnotes: list[dict[str, Any]] = Field(default_factory=list)
    raw_data_sheet: dict[str, Any] | None = None
    source_data_sheet: dict[str, Any] | None = None


class TableZipExportPayload(BaseModel):
    filename_stem: str = "danqing_table_bundle"
    table_json: dict[str, Any] = Field(default_factory=dict)
    csv_headers: list[str] = Field(default_factory=list)
    csv_rows: list[list[Any]] = Field(default_factory=list)
    gt_meta: dict[str, Any] = Field(default_factory=dict)
    source_data_sheet: dict[str, Any] | None = None


class TableComputePayload(BaseModel):
    grid: list[list[str]] = Field(default_factory=list)
    header_rows: tuple[int, int] = (0, 0)
    body_range: tuple[int, int] = (1, 1)
    decimal_comma: bool = False
    source: dict[str, Any] = Field(default_factory=dict)
    mode: Literal["subject_table1", "replicate_collapse", "benchmark_ablation"] = "subject_table1"
    options: dict[str, Any] = Field(default_factory=dict)
    lang: Literal["en", "zh"] = "zh"


def _safe_disposition_filename(stem: str, ext: str) -> str:
    cleaned = re.sub(r"[^\w\-. \u4e00-\u9fff]+", "_", stem.strip()).strip(" ._") or "danqing_table"
    full = f"{cleaned}.{ext.lstrip('.')}"
    ascii_fallback = re.sub(r"[^\x20-\x7E]+", "_", full) or f"danqing_table.{ext.lstrip('.')}"
    encoded = quote(full)
    return f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{encoded}'


def _load_samples_catalog() -> list[dict[str, Any]]:
    global _SAMPLES_CACHE
    if _SAMPLES_CACHE is not None:
        return _SAMPLES_CACHE
    if not MANIFEST_PATH.exists():
        return []
    manifest = json.loads(MANIFEST_PATH.read_text("utf-8"))
    catalog: list[dict[str, Any]] = []
    for item in manifest.get("samples", []):
        out_path = OUT_DIR / item["filename"]
        preview_grid: list[list[str]] = []
        if out_path.exists():
            snap = parse_tabular_bytes(
                out_path.read_bytes(), filename=item["filename"], kind_override="sample"
            )
            preview_grid = [row[:5] for row in snap.grid[:6]]
        catalog.append({**item, "preview_grid": preview_grid})
    _SAMPLES_CACHE = catalog
    return catalog


@table_router.get("/samples")
def list_v2_table_samples() -> dict[str, Any]:
    return {"samples": _load_samples_catalog()}


@table_router.get("/samples/{sample_id}")
def get_v2_table_sample(sample_id: str) -> Response:
    catalog = _load_samples_catalog()
    match = next((s for s in catalog if s["id"] == sample_id), None)
    if match is None:
        return JSONResponse(
            status_code=404,
            content={"error_key": "tableStudio.errors.unsupported"},
        )
    out_path = OUT_DIR / match["filename"]
    if not out_path.exists():
        return JSONResponse(
            status_code=404,
            content={"error_key": "tableStudio.errors.noDataRows"},
        )
    snap = parse_tabular_bytes(
        out_path.read_bytes(), filename=match["filename"], kind_override="sample"
    )
    body = snap.to_dict()
    body["sample_id"] = sample_id
    return JSONResponse(content=body)


@table_router.post("/parse")
async def parse_v2_table(
    file: UploadFile | None = File(default=None),
    pasted_text: str | None = Form(default=None),
    pasted_html: str | None = Form(default=None),
    sheet_name: str | None = Form(default=None),
) -> Response:
    try:
        if file is not None:
            fname = file.filename or "uploaded_table.csv"
            raw = await file.read(MAX_TABLE_UPLOAD_BYTES + 1)
            if len(raw) > MAX_TABLE_UPLOAD_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={"error_key": "tableStudio.errors.tooLarge"},
                )
            parsed = parse_tabular_bytes(raw, filename=fname, sheet_name=sheet_name)
            return JSONResponse(content=parsed.to_dict())

        if (pasted_html and pasted_html.strip()) or (pasted_text and pasted_text.strip()):
            parsed = parse_tabular_paste(
                pasted_text=pasted_text,
                pasted_html=pasted_html,
                filename="pasted_table.tsv",
            )
            return JSONResponse(content=parsed.to_dict())

        return JSONResponse(
            status_code=400,
            content={"error_key": "tableStudio.errors.emptyFile"},
        )
    except TableParseError as exc:
        return JSONResponse(
            status_code=422,
            content={"error_key": exc.error_key, "detail": exc.detail},
        )
    except Exception:
        return JSONResponse(
            status_code=422,
            content={"error_key": "tableStudio.errors.decodeFailed"},
        )


@table_router.post("/compute")
def compute_v2_statistical_table(payload: TableComputePayload) -> Response:
    if len(payload.grid) < 2 or not payload.grid[0]:
        return JSONResponse(
            status_code=422,
            content={"error_key": "tableStudio.errors.noDataRows"},
        )
    try:
        result = compute_statistical_table(
            raw_grid=payload.grid,
            header_rows=payload.header_rows,
            body_range=payload.body_range,
            decimal_comma=payload.decimal_comma,
            source_meta=payload.source,
            mode=payload.mode,
            options=payload.options,
            lang=payload.lang,
        )
        return JSONResponse(content=result)
    except Exception as exc:
        return JSONResponse(
            status_code=422,
            content={"error_key": "tableStudio.errors.decodeFailed", "detail": str(exc)},
        )


class TableAuditPayload(BaseModel):
    raw_grid: list[list[str]] = Field(default_factory=list)
    compiled_headers: list[str] = Field(default_factory=list)
    compiled_body: list[list[str]] = Field(default_factory=list)
    raw_source_sha256: str = ""
    spanners: list[dict[str, Any]] = Field(default_factory=list)
    recompute_checks: dict[str, Any] = Field(default_factory=dict)
    mode: str = "passthrough"


@table_router.post("/audit")
def audit_v2_table_gates(payload: TableAuditPayload) -> Response:
    report = run_table_gates(
        payload.raw_grid,
        payload.compiled_headers,
        payload.compiled_body,
        raw_source_sha256=payload.raw_source_sha256,
        spanners=payload.spanners,
        recompute_checks=payload.recompute_checks,
        mode=payload.mode,
    )
    report["source_free_forensics"] = audit_source_free_published_table(
        payload.compiled_headers,
        payload.compiled_body,
    )
    return JSONResponse(content=report)


class TableForensicPayload(BaseModel):
    headers: list[str] = Field(default_factory=list)
    body: list[list[str]] = Field(default_factory=list)
    footnotes_text: str = ""


@table_router.post("/forensic-audit")
def forensic_audit_v2_published_table(payload: TableForensicPayload) -> Response:
    report = audit_source_free_published_table(
        payload.headers,
        payload.body,
        payload.footnotes_text,
    )
    findings = extract_defect_findings_from_report("audit-table", report, "published_table.csv")
    report["defect_tickets"] = build_defect_ticket_bundle(
        "table_forensics",
        findings,
        "published_table.csv",
    )
    return JSONResponse(content=report)


@table_router.post("/cross-modal-audit")
async def cross_modal_audit_v2_bundle(
    figure_file: UploadFile = File(...),
    headers_json: str = Form("[]"),
    body_json: str = Form("[]"),
    caption_text: str = Form(""),
    footnotes_text: str = Form(""),
    all_pages: bool = Form(False),
) -> Response:
    raw = await figure_file.read()
    if len(raw) > MAX_TABLE_UPLOAD_BYTES:
        return JSONResponse(
            status_code=413,
            content={"error_key": "tableStudio.errors.tooLarge"},
        )
    try:
        headers = json.loads(headers_json or "[]")
        body = json.loads(body_json or "[]")
    except Exception:
        return JSONResponse(status_code=400, content={"error": "invalid_table_json"})

    fig_name = figure_file.filename or "figure.pdf"
    if all_pages and fig_name.lower().endswith(".pdf"):
        try:
            with pikepdf.open(io.BytesIO(raw)) as doc:
                n_pages = min(len(doc.pages), 24)
        except Exception:
            n_pages = 1
        page_reports = [
            audit_cross_modal_bundle(
                raw,
                fig_name,
                headers,
                body,
                caption_or_text=caption_text,
                page_index=p_i,
            )
            for p_i in range(max(1, n_pages))
        ]
        all_contras: list[dict[str, Any]] = []
        tot_checks = 0
        for p_i, pr in enumerate(page_reports):
            tot_checks += int(pr.get("n_checks_executed", 0))
            for c in pr.get("contradictions") or []:
                all_contras.append({**c, "page_index": p_i})
        cm = {
            **(page_reports[0] if page_reports else {}),
            "pages_scanned": max(1, n_pages),
            "n_checks_executed": tot_checks,
            "n_contradictions": len(all_contras),
            "contradictions": all_contras,
            "cross_modal_clean": len(all_contras) == 0,
        }
    else:
        cm = audit_cross_modal_bundle(
            raw,
            fig_name,
            headers,
            body,
            caption_or_text=caption_text,
        )
        cm["pages_scanned"] = 1

    sf = audit_source_free_published_table(headers, body, footnotes_text)
    cm_findings = extract_defect_findings_from_report("audit-cross-modal", cm, fig_name)
    defect_tickets = build_defect_ticket_bundle("cross_modal_audit", cm_findings, fig_name)
    return JSONResponse(
        content={
            "cross_modal": cm,
            "source_free_forensics": sf,
            "defect_tickets": defect_tickets,
        }
    )


@table_router.post("/source-data-audit")
async def source_data_roundtrip_audit_v2(
    figure_file: UploadFile = File(...),
    source_data_file: UploadFile | None = File(default=None),
    fallback_headers_json: str = Form("[]"),
    fallback_body_json: str = Form("[]"),
    all_pages: bool = Form(True),
) -> Response:
    """Run P3-2 CM4 multi-sheet Source Data (.xlsx/.csv/.tsv/.zip) <-> multi-page PDF/SVG verification."""
    fig_bytes = await figure_file.read(MAX_TABLE_UPLOAD_BYTES + 1)
    if len(fig_bytes) > MAX_TABLE_UPLOAD_BYTES:
        return JSONResponse(
            status_code=413,
            content={"error_key": "tableStudio.errors.tooLarge"},
        )
    fig_name = figure_file.filename or "figure.pdf"

    if source_data_file is not None and (source_data_file.filename or "").strip():
        sd_bytes = await source_data_file.read(MAX_TABLE_UPLOAD_BYTES + 1)
        if len(sd_bytes) > MAX_TABLE_UPLOAD_BYTES:
            return JSONResponse(
                status_code=413,
                content={"error_key": "tableStudio.errors.tooLarge"},
            )
        sd_name = source_data_file.filename or "source_data.xlsx"
    else:
        try:
            fb_headers = json.loads(fallback_headers_json or "[]")
            fb_body = json.loads(fallback_body_json or "[]")
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid_table_json"})
        sio = io.StringIO()
        writer = csv.writer(sio)
        if fb_headers:
            writer.writerow([str(h) for h in fb_headers])
        for r in fb_body:
            if isinstance(r, list):
                writer.writerow([str(c) for c in r])
        sd_bytes = sio.getvalue().encode("utf-8")
        sd_name = "active_studio_table.csv"

    try:
        cm4 = audit_source_data_figure_roundtrip(
            fig_bytes,
            sd_bytes,
            filename=fig_name,
            source_filename=sd_name,
            page_index=(-1 if all_pages else 0),
        )
    except Exception as exc:
        return JSONResponse(
            status_code=422,
            content={"error_key": "tableStudio.errors.decodeFailed", "detail": str(exc)},
        )

    findings = extract_defect_findings_from_report("audit-cross-modal", cm4, fig_name)
    tickets = build_defect_ticket_bundle("source_data_cm4", findings, fig_name)
    return JSONResponse(content={"cm4_report": cm4, "defect_tickets": tickets})


@table_router.post("/export/xlsx")
def export_v2_table_xlsx(payload: TableExportPayload) -> Response:
    try:
        xlsx_bytes = export_styled_xlsx(payload.model_dump())
    except Exception:
        return JSONResponse(
            status_code=500,
            content={"error_key": "tableStudio.errors.exportFailed"},
        )
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": _safe_disposition_filename(payload.filename_stem, "xlsx"),
            "Cache-Control": "no-store",
        },
    )


@table_router.post("/export/docx")
def export_v2_table_docx(payload: TableExportPayload) -> Response:
    try:
        docx_bytes = export_styled_docx(payload.model_dump())
    except Exception:
        return JSONResponse(
            status_code=500,
            content={"error_key": "tableStudio.errors.exportFailed"},
        )
    return Response(
        content=docx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={
            "Content-Disposition": _safe_disposition_filename(payload.filename_stem, "docx"),
            "Cache-Control": "no-store",
        },
    )


@table_router.post("/export/zip")
def export_v2_table_zip(payload: TableZipExportPayload) -> Response:
    try:
        zip_bytes = export_rule_bundle_zip(payload.model_dump())
    except Exception:
        return JSONResponse(
            status_code=500,
            content={"error_key": "tableStudio.errors.exportFailed"},
        )
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": _safe_disposition_filename(payload.filename_stem, "zip"),
            "Cache-Control": "no-store",
        },
    )
