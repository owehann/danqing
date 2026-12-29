"""Exported PDF collision forensics & untruncated text extraction (`danqing.pdf_collision_forensics_v4`).

1. `extract_pdf_text_untruncated(pdf_path)`:
   - Detects heavy Form XObject counts (`> 5000`, where `pypdf` silently truncates text extraction).
   - Cascades cleanly: PyMuPDF (`fitz`) -> `pdftotext` -> `pypdf` (with explicit truncation flag).
   - If NO backend is installed, returns `status="UNVERIFIED_ENV"` honestly (never fake empty clean).

2. `audit_pdf_collisions(pdf_path)`:
   - Audits exported PDF geometry via PyMuPDF (`fitz`) for:
     - `PDF_TEXT_TEXT_OVERLAP` (CRITICAL)
     - `PDF_TEXT_CLIPPED_OUTSIDE_PAGE` (CRITICAL)
     - `PDF_TEXT_BORDER_CROSSING` (HIGH)
     - `PDF_LEADER_LINE_TEXT_COLLISION` (HIGH)
   - When `fitz` is unavailable, returns `status="UNVERIFIED_ENV"`, `verdict="NOT AUDITABLE"`,
     `clean=False`, `passed=False`, `exit_code=2` (never claims clean when skipping!).
"""
from __future__ import annotations

import importlib
import shutil
import subprocess
from pathlib import Path
from typing import Any

PDF_COLLISION_SCHEMA = "danqing.pdf_collision_audit.v1.0"
PDF_TEXT_EXTRACT_SCHEMA = "danqing.pdf_text_extract.v1.0"
DEFAULT_FORM_XOBJECT_WARN_THRESHOLD = 5000


def _load_optional_module(name: str) -> Any | None:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _load_pymupdf_module() -> Any | None:
    """Prefer `pymupdf` (avoids PyMuPDF 1.28+ `fitz` stdout deprecation warning)."""
    mod = _load_optional_module("pymupdf")
    if mod is not None:
        return mod
    return _load_optional_module("fitz")


def _count_pdf_form_xobjects(pdf_path: Path) -> int:
    """Count Form XObjects using `pikepdf` (handles compressed object streams)."""
    try:
        import pikepdf
    except ImportError:
        return 0
    try:
        count = 0
        with pikepdf.open(str(pdf_path)) as doc:
            for obj in doc.objects:
                if isinstance(obj, pikepdf.Stream) and str(obj.get("/Subtype", "")) == "/Form":
                    count += 1
        return count
    except (OSError, ValueError, RuntimeError, pikepdf.PdfError):
        return 0


def extract_pdf_text_untruncated(
    pdf_path: str | Path,
    *,
    form_xobject_warn_threshold: int = DEFAULT_FORM_XOBJECT_WARN_THRESHOLD,
    fitz_module: Any | None = None,
    pypdf_module: Any | None = None,
    pdftotext_bin: str | None = None,
) -> dict[str, Any]:
    """Extract full PDF text while guarding against `pypdf` >5,000 Form XObject silent truncation."""
    p = Path(pdf_path).expanduser().resolve()
    if not p.is_file():
        return {
            "schema_version": PDF_TEXT_EXTRACT_SCHEMA,
            "status": "NOT_FOUND",
            "backend": "none",
            "truncated": True,
            "form_xobject_count": 0,
            "page_count": 0,
            "text": "",
            "warnings": [f"PDF file not found: {p.name}"],
        }

    form_n = _count_pdf_form_xobjects(p)
    warnings: list[str] = []
    if form_n > int(form_xobject_warn_threshold):
        warnings.append(
            f"PDF contains {form_n} Form XObjects (> {form_xobject_warn_threshold}); pypdf may truncate text extraction."
        )

    fitz_mod = fitz_module if fitz_module is not None else _load_pymupdf_module()
    if fitz_mod is not None:
        doc = fitz_mod.open(str(p))
        try:
            chunks = [str(page.get_text("text") or "") for page in doc]
            return {
                "schema_version": PDF_TEXT_EXTRACT_SCHEMA,
                "status": "OK",
                "backend": "pymupdf",
                "truncated": False,
                "form_xobject_count": form_n,
                "page_count": len(chunks),
                "text": "\n".join(chunks),
                "warnings": warnings,
            }
        finally:
            if hasattr(doc, "close"):
                doc.close()

    ptt = pdftotext_bin if pdftotext_bin is not None else shutil.which("pdftotext")
    if ptt:
        proc = subprocess.run(
            [ptt, "-layout", str(p), "-"],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        if proc.returncode == 0:
            pages_est = proc.stdout.count("\f") + (1 if proc.stdout else 0)
            return {
                "schema_version": PDF_TEXT_EXTRACT_SCHEMA,
                "status": "OK",
                "backend": "pdftotext",
                "truncated": False,
                "form_xobject_count": form_n,
                "page_count": pages_est,
                "text": proc.stdout,
                "warnings": warnings,
            }
        warnings.append(f"pdftotext failed with exit {proc.returncode}: {proc.stderr.strip()[:200]}")

    pypdf_mod = pypdf_module if pypdf_module is not None else _load_optional_module("pypdf")
    if pypdf_mod is not None:
        reader = pypdf_mod.PdfReader(str(p))
        chunks = [str(pg.extract_text() or "") for pg in reader.pages]
        trunc = form_n > int(form_xobject_warn_threshold)
        return {
            "schema_version": PDF_TEXT_EXTRACT_SCHEMA,
            "status": "TRUNCATED_RISK" if trunc else "OK",
            "backend": "pypdf",
            "truncated": trunc,
            "form_xobject_count": form_n,
            "page_count": len(chunks),
            "text": "\n".join(chunks),
            "warnings": warnings,
        }

    warnings.append("No PDF text extraction backend installed (requires fitz/PyMuPDF, pdftotext, or pypdf).")
    return {
        "schema_version": PDF_TEXT_EXTRACT_SCHEMA,
        "status": "UNVERIFIED_ENV",
        "backend": "none",
        "truncated": True,
        "form_xobject_count": form_n,
        "page_count": 0,
        "text": "",
        "warnings": warnings,
    }


def _segment_intersects_aabb(
    x1: float, y1: float, x2: float, y2: float, rx0: float, ry0: float, rx1: float, ry1: float
) -> bool:
    """Liang-Barsky segment vs axis-aligned bounding box intersection."""
    dx = x2 - x1
    dy = y2 - y1
    t0, t1 = 0.0, 1.0
    for p_val, q_val in ((-dx, x1 - rx0), (dx, rx1 - x1), (-dy, y1 - ry0), (dy, ry1 - y1)):
        if abs(p_val) < 1e-12:
            if q_val < 0.0:
                return False
        else:
            r = q_val / p_val
            if p_val < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def audit_pdf_collisions(
    pdf_path: str | Path,
    *,
    min_overlap_pt: float = 0.8,
    min_overlap_ratio: float = 0.15,
    page_margin_tol_pt: float = 1.0,
    fitz_module: Any | None = None,
) -> dict[str, Any]:
    """Audit exported PDF pages for text/text, text/page-edge, text/box-border & leader-line collisions."""
    p = Path(pdf_path).expanduser().resolve()
    if not p.is_file():
        return {
            "schema_version": PDF_COLLISION_SCHEMA,
            "status": "NOT AUDITABLE",
            "verdict": "NOT AUDITABLE",
            "clean": False,
            "passed": False,
            "exit_code": 2,
            "backend": "none",
            "unverified_env_count": 0,
            "pdf_path": str(p),
            "pages_audited": 0,
            "findings": [
                {
                    "rule_code": "PDF_NOT_FOUND",
                    "severity": "CRITICAL",
                    "line": 1,
                    "file": p.name,
                    "detail": f"PDF file not found: {p.name}",
                }
            ],
        }

    fitz_mod = fitz_module if fitz_module is not None else _load_pymupdf_module()
    if fitz_mod is None:
        return {
            "schema_version": PDF_COLLISION_SCHEMA,
            "status": "UNVERIFIED_ENV",
            "verdict": "NOT AUDITABLE",
            "clean": False,
            "passed": False,
            "exit_code": 2,
            "backend": "none",
            "unverified_env_count": 1,
            "pdf_path": str(p),
            "pages_audited": 0,
            "findings": [
                {
                    "rule_code": "PDF_COLLISION_BACKEND_MISSING",
                    "severity": "MEDIUM",
                    "line": 1,
                    "file": p.name,
                    "detail": (
                        "PyMuPDF (fitz) is not installed; PDF text/box/leader-line collision audit "
                        "could not execute (UNVERIFIED_ENV)."
                    ),
                }
            ],
        }

    doc = fitz_mod.open(str(p))
    findings: list[dict[str, Any]] = []
    pages_audited = 0
    try:
        for page_idx, page in enumerate(doc):
            pages_audited += 1
            pr = page.rect
            px0, py0, px1, py1 = float(pr.x0), float(pr.y0), float(pr.x1), float(pr.y1)
            td = page.get_text("dict") or {}
            spans: list[dict[str, Any]] = []
            for blk in td.get("blocks") or []:
                for ln in blk.get("lines") or []:
                    for sp in ln.get("spans") or []:
                        txt = str(sp.get("text") or "").strip()
                        bb = sp.get("bbox")
                        if not txt or not bb or len(bb) != 4:
                            continue
                        x0, y0, x1, y1 = (float(v) for v in bb)
                        if x1 - x0 <= 0.2 or y1 - y0 <= 0.2:
                            continue
                        spans.append({"text": txt, "bbox": (x0, y0, x1, y1), "area": (x1 - x0) * (y1 - y0)})

            # 1. Text clipped outside page bounds
            for sp in spans:
                x0, y0, x1, y1 = sp["bbox"]
                if (
                    x0 < px0 - page_margin_tol_pt
                    or y0 < py0 - page_margin_tol_pt
                    or x1 > px1 + page_margin_tol_pt
                    or y1 > py1 + page_margin_tol_pt
                ):
                    findings.append({
                        "rule_code": "PDF_TEXT_CLIPPED_OUTSIDE_PAGE",
                        "severity": "CRITICAL",
                        "line": page_idx + 1,
                        "file": p.name,
                        "text": sp["text"][:60],
                        "detail": (
                            f"Page {page_idx + 1} text {sp['text'][:40]!r} extends outside page bounds "
                            f"({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}) vs ({px0:.1f},{py0:.1f},{px1:.1f},{py1:.1f})."
                        ),
                    })

            # 2. Pairwise text-text overlaps
            for i in range(len(spans)):
                sa = spans[i]
                ax0, ay0, ax1, ay1 = sa["bbox"]
                for j in range(i + 1, len(spans)):
                    sb = spans[j]
                    bx0, by0, bx1, by1 = sb["bbox"]
                    ix = min(ax1, bx1) - max(ax0, bx0)
                    iy = min(ay1, by1) - max(ay0, by0)
                    if ix < min_overlap_pt or iy < min_overlap_pt:
                        continue
                    # Ignore exact duplicate shadow layer at identical coordinates
                    if sa["text"] == sb["text"] and abs(ax0 - bx0) < 0.8 and abs(ay0 - by0) < 0.8:
                        continue
                    ov_ratio = (ix * iy) / max(1e-9, min(sa["area"], sb["area"]))
                    if ov_ratio >= min_overlap_ratio:
                        findings.append({
                            "rule_code": "PDF_TEXT_TEXT_OVERLAP",
                            "severity": "CRITICAL",
                            "line": page_idx + 1,
                            "file": p.name,
                            "texts": [sa["text"][:40], sb["text"][:40]],
                            "overlap_ratio": round(ov_ratio, 3),
                            "detail": (
                                f"Page {page_idx + 1} text overlap ({ov_ratio:.0%}) between "
                                f"{sa['text'][:30]!r} and {sb['text'][:30]!r}."
                            ),
                        })

            # 3. Drawing box-border crossings & leader-line text collisions
            drawings = page.get_drawings() if hasattr(page, "get_drawings") else []
            for dr in drawings or []:
                items = dr.get("items") or []
                for it in items:
                    if not it:
                        continue
                    op = it[0]
                    if op == "re" and len(it) >= 2:
                        rr = it[1]
                        rx0, ry0, rx1, ry1 = float(rr.x0), float(rr.y0), float(rr.x1), float(rr.y1)
                        if (rx1 - rx0) < 10.0 or (ry1 - ry0) < 8.0:
                            continue
                        for sp in spans:
                            sx0, sy0, sx1, sy1 = sp["bbox"]
                            fully_in = (sx0 >= rx0 - 0.3 and sx1 <= rx1 + 0.3 and sy0 >= ry0 - 0.3 and sy1 <= ry1 + 0.3)
                            fully_out = (sx1 <= rx0 + 0.3 or sx0 >= rx1 - 0.3 or sy1 <= ry0 + 0.3 or sy0 >= ry1 - 0.3)
                            if not fully_in and not fully_out:
                                ix = min(sx1, rx1) - max(sx0, rx0)
                                iy = min(sy1, ry1) - max(sy0, ry0)
                                if ix >= min_overlap_pt and iy >= min_overlap_pt:
                                    findings.append({
                                        "rule_code": "PDF_TEXT_BORDER_CROSSING",
                                        "severity": "HIGH",
                                        "line": page_idx + 1,
                                        "file": p.name,
                                        "text": sp["text"][:40],
                                        "detail": (
                                            f"Page {page_idx + 1} text {sp['text'][:30]!r} crosses rectangle border "
                                            f"({rx0:.1f},{ry0:.1f},{rx1:.1f},{ry1:.1f})."
                                        ),
                                    })
                    elif op == "l" and len(it) >= 3:
                        p1, p2 = it[1], it[2]
                        lx1, ly1, lx2, ly2 = float(p1.x), float(p1.y), float(p2.x), float(p2.y)
                        seg_len = ((lx2 - lx1) ** 2 + (ly2 - ly1) ** 2) ** 0.5
                        if seg_len < 6.0:
                            continue
                        for sp in spans:
                            sx0, sy0, sx1, sy1 = sp["bbox"]
                            # Inset slightly so flush underlines or adjacent axes ticks do not false-trigger
                            if (sx1 - sx0) > 2.0 and (sy1 - sy0) > 2.0:
                                if _segment_intersects_aabb(
                                    lx1, ly1, lx2, ly2, sx0 + 0.5, sy0 + 0.8, sx1 - 0.5, sy1 - 0.8
                                ):
                                    findings.append({
                                        "rule_code": "PDF_LEADER_LINE_TEXT_COLLISION",
                                        "severity": "HIGH",
                                        "line": page_idx + 1,
                                        "file": p.name,
                                        "text": sp["text"][:40],
                                        "detail": (
                                            f"Page {page_idx + 1} line segment crosses text body {sp['text'][:30]!r}."
                                        ),
                                    })
    finally:
        if hasattr(doc, "close"):
            doc.close()

    passed = len(findings) == 0
    return {
        "schema_version": PDF_COLLISION_SCHEMA,
        "status": "COLLISIONS-CLEAN" if passed else "FIX BEFORE DELIVERY",
        "verdict": "COLLISIONS-CLEAN" if passed else "FIX BEFORE DELIVERY",
        "clean": passed,
        "passed": passed,
        "exit_code": 0 if passed else 1,
        "backend": "fitz",
        "unverified_env_count": 0,
        "pdf_path": str(p),
        "pages_audited": pages_audited,
        "findings": findings,
    }
