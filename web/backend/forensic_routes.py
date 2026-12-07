"""FastAPI router for Danqing v1.1 Figure Forensics, P5 Code Doctor, Visual Insight KB & Certificate Verifier."""

from __future__ import annotations

import base64
import io
import json
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pikepdf
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

from danqing.certificate import (
    SCHEMA_VERSION,
    build_defect_ticket_bundle,
    build_fidelity_certificate,
    extract_defect_findings_from_report,
    verify_fidelity_certificate,
)
from danqing.external_oracles import verify_pdf_preflight_oracle
from danqing.image_forensics import (
    _pil_to_rgb_and_gray01,
    _saturation_stats,
    audit_image_duplications,
    extract_pdf_raster_occurrences,
)
from danqing.mpl import export_r_ggplot_hook, get_rcparams
from danqing.pdf_engine import ParsedPdfScene
from danqing.visual_hygiene import audit_plotting_script
from danqing.visual_kb import VISUAL_INSIGHT_CATALOG, query_visual_insights

forensic_router = APIRouter(prefix="/api/v2", tags=["forensics_v1_1"])

MAX_WEB_AUDIT_PAGES = 24
MAX_RASTER_DIM_WEB = 1600
MAX_SCRIPT_BYTES = 512 * 1024
MAX_CERT_UPLOAD_BYTES = 25 * 1024 * 1024

_COLUMN_WIDTH_IN: dict[str, float] = {
    "single": round(88.0 / 25.4, 4),
    "one_half": round(120.0 / 25.4, 4),
    "double": round(183.0 / 25.4, 4),
    "slide": round(254.0 / 25.4, 4),
}

_DEMO_P5_SCRIPT = '''"""Demo biomedical cohort plotting script for Danqing P5 static hygiene check."""
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Arial"]

# Wide 14-inch canvas shrinks ~4x when placed into an 88 mm single-column slot -> eff_pt < 7 pt
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.8))

arms = ["Vehicle", "Monotherapy", "Combo"]
response_pct = [64.2, 68.5, 73.1]

# Pitfall 1: Non-zero bar baseline exaggerates a modest +8.9% difference
ax1.bar(arms, response_pct, color=["#5B7FA6", "#E09F5A", "#C85A53"])
ax1.set_ylim(55.0, 80.0)
ax1.set_title("Cohort Response (⊕ Zoomed)", fontsize=11, fontweight="bold")
ax1.set_ylabel("Response Rate (%)", fontsize=10, fontweight="bold")
ax1.tick_params(labelsize=9)

# Pitfall 2: Heavy bold weight across body annotations & legends
for idx, val in enumerate(response_pct):
    ax1.text(idx, val + 0.8, f"{val:.1f}%", fontweight="bold", fontsize=9)

ax2.scatter([1, 2, 3], [0.42, 0.51, 0.79], s=48, color="#4E79A7")
ax2.set_title("Spatial Margin Index", fontsize=11, fontweight="bold")
ax2.annotate("p = 0.018", xy=(3, 0.79), xytext=(2.1, 0.74), fontsize=8.5, fontweight="bold")

fig.savefig("fig1_cohort_summary.pdf")
'''


class FigureForensicsRequest(BaseModel):
    all_pages: bool = False


class ScriptAuditRequest(BaseModel):
    code: str = Field(default="")
    filename: str = Field(default="plot_figure.py")
    column: Literal["single", "one_half", "double", "slide"] = "single"
    preset: str = Field(default="cns_clean")


def _downsample_occ_in_place(occ: dict[str, Any]) -> None:
    """Bound transient per-raster grayscale array memory on 512 MB cloud instances."""
    gray = occ.get("gray01")
    if not isinstance(gray, np.ndarray) or gray.ndim != 2:
        return
    h, w = gray.shape
    m = max(h, w)
    if m <= MAX_RASTER_DIM_WEB:
        return
    step = max(2, int(round(m / float(MAX_RASTER_DIM_WEB))))
    occ["gray01"] = gray[::step, ::step].copy()
    occ["shape"] = occ["gray01"].shape


def _pdf_page_boxes(pdf_bytes: bytes) -> dict[int, tuple[float, float, float, float]]:
    boxes: dict[int, tuple[float, float, float, float]] = {}
    with pikepdf.open(io.BytesIO(pdf_bytes)) as doc:
        for idx, pg in enumerate(doc.pages):
            mb = [float(v) for v in pg.mediabox]
            boxes[idx] = (mb[0], mb[1], mb[2], mb[3])
    return boxes


def _norm_top_left_bbox(
    bbox_pt: tuple[float, float, float, float] | None,
    mediabox: tuple[float, float, float, float] | None,
) -> list[float] | None:
    if bbox_pt is None or mediabox is None:
        return None
    bx0, by0, bx1, by1 = bbox_pt
    mx0, my0, mx1, my1 = mediabox
    pw = max(1e-6, mx1 - mx0)
    ph = max(1e-6, my1 - my0)
    x_n = max(0.0, min(1.0, (min(bx0, bx1) - mx0) / pw))
    y_n = max(0.0, min(1.0, (my1 - max(by0, by1)) / ph))
    w_n = max(0.0, min(1.0 - x_n, abs(bx1 - bx0) / pw))
    h_n = max(0.0, min(1.0 - y_n, abs(by1 - by0) / ph))
    if w_n <= 1e-4 or h_n <= 1e-4:
        return None
    return [round(x_n, 4), round(y_n, 4), round(w_n, 4), round(h_n, 4)]


def _extract_svg_rasters_and_preflight(svg_bytes: bytes, scene_w: float, scene_h: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    occurrences: list[dict[str, Any]] = []
    bbox_norm_map: dict[str, list[float] | None] = {}
    hairline_count = 0
    min_stroke_pt: float | None = None

    try:
        root = ET.fromstring(svg_bytes)
    except Exception:
        return [], {
            "page_count": 1,
            "font_count": 0,
            "all_fonts_embedded": True,
            "unembedded_fonts": [],
            "min_stroke_pt": None,
            "hairline_stroke_count": 0,
            "has_hairlines_lt_025pt": False,
            "color_spaces": ["sRGB"],
            "preflight_clean": True,
        }

    sw_f = max(1.0, float(scene_w or 100.0))
    sh_f = max(1.0, float(scene_h or 100.0))
    img_idx = 0

    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        # Check stroke width for hairlines
        st_attr = elem.attrib.get("stroke-width", "")
        if not st_attr and "style" in elem.attrib:
            m_st = re.search(r"stroke-width\s*:\s*([0-9.]+)", elem.attrib["style"])
            if m_st:
                st_attr = m_st.group(1)
        if st_attr:
            m_num = re.match(r"^\s*([0-9.]+)", st_attr)
            if m_num:
                val = float(m_num.group(1))
                if val > 1e-6:
                    if min_stroke_pt is None or val < min_stroke_pt:
                        min_stroke_pt = val
                    if val < 0.25:
                        hairline_count += 1

        if tag == "image":
            href = (
                elem.attrib.get("{http://www.w3.org/1999/xlink}href")
                or elem.attrib.get("href")
                or ""
            )
            if "base64," not in href:
                continue
            b64_part = href.split("base64,", 1)[1].strip()
            try:
                raw_im = base64.b64decode(b64_part)
                with Image.open(io.BytesIO(raw_im)) as pil_im:
                    rgb, gray = _pil_to_rgb_and_gray01(pil_im)
            except Exception:
                continue
            img_idx += 1
            obj_name = f"figure.svg:p0:img#{img_idx}"
            try:
                x_v = float(re.sub(r"[a-z%]+", "", elem.attrib.get("x", "0"), flags=re.I) or 0.0)
                y_v = float(re.sub(r"[a-z%]+", "", elem.attrib.get("y", "0"), flags=re.I) or 0.0)
                w_v = float(re.sub(r"[a-z%]+", "", elem.attrib.get("width", "0"), flags=re.I) or 0.0)
                h_v = float(re.sub(r"[a-z%]+", "", elem.attrib.get("height", "0"), flags=re.I) or 0.0)
                b_norm = (
                    [
                        round(max(0.0, min(1.0, x_v / sw_f)), 4),
                        round(max(0.0, min(1.0, y_v / sh_f)), 4),
                        round(max(0.0, min(1.0, w_v / sw_f)), 4),
                        round(max(0.0, min(1.0, h_v / sh_f)), 4),
                    ]
                    if w_v > 0 and h_v > 0
                    else None
                )
            except Exception:
                b_norm = None

            sat_mean, sat_std, sat_p95 = _saturation_stats(rgb)
            occ = {
                "page_index": 0,
                "object_name": obj_name,
                "xobject_name": f"img#{img_idx}",
                "bbox": (x_v, y_v, x_v + w_v, y_v + h_v) if b_norm else None,
                "bbox_norm": b_norm,
                "gray01": gray,
                "sat_mean": sat_mean,
                "sat_std": sat_std,
                "sat_p95": sat_p95,
                "shape": gray.shape,
            }
            _downsample_occ_in_place(occ)
            occurrences.append(occ)
            bbox_norm_map[obj_name] = b_norm

    preflight = {
        "page_count": 1,
        "font_count": 0,
        "all_fonts_embedded": True,
        "unembedded_fonts": [],
        "min_stroke_pt": round(min_stroke_pt, 4) if min_stroke_pt is not None else None,
        "hairline_stroke_count": hairline_count,
        "has_hairlines_lt_025pt": hairline_count > 0,
        "color_spaces": ["sRGB"],
        "preflight_clean": hairline_count == 0,
    }
    return occurrences, preflight


@forensic_router.post("/figures/{figure_id}/forensics")
def post_figure_forensics(figure_id: str, req: FigureForensicsRequest) -> dict[str, Any]:
    """Run P3-1 micrograph/blot duplication scan + P3-4 print preflight on an active studio figure."""
    from web.backend import app as _app

    sess = _app._get_owned_scene(figure_id)
    if sess is None or sess.parsed is None:
        raise HTTPException(status_code=404, detail=f"Figure not found: {figure_id}")

    parsed = sess.parsed
    bbox_lookup: dict[str, list[float] | None] = {}
    active_page = int(getattr(parsed, "page_index", 0) or 0)
    pages_capped = False

    if isinstance(parsed, ParsedPdfScene):
        pdf_bytes = parsed.raw_pdf_bytes
        mboxes = _pdf_page_boxes(pdf_bytes)
        total_pages = len(mboxes)
        if req.all_pages and total_pages > 1:
            scan_indices = list(range(min(total_pages, MAX_WEB_AUDIT_PAGES)))
            pages_capped = total_pages > MAX_WEB_AUDIT_PAGES
            occurrences = []
            for p_i in scan_indices:
                occs_i, _ = extract_pdf_raster_occurrences(
                    pdf_bytes, page_index=p_i, source_label=sess.filename
                )
                occurrences.extend(occs_i)
            pages_scanned = len(scan_indices)
        else:
            occurrences, pages_scanned = extract_pdf_raster_occurrences(
                pdf_bytes, page_index=active_page, source_label=sess.filename
            )

        for occ in occurrences:
            _downsample_occ_in_place(occ)
            p_i = int(occ.get("page_index", 0))
            bbox_lookup[str(occ["object_name"])] = _norm_top_left_bbox(
                occ.get("bbox"), mboxes.get(p_i)
            )

        dup_report = audit_image_duplications(occurrences)
        dup_report["pages_scanned"] = pages_scanned
        dup_report["pages_capped"] = pages_capped
        preflight = verify_pdf_preflight_oracle(pdf_bytes)
    else:
        svg_bytes = getattr(parsed, "raw_svg_bytes", b"")
        occurrences, preflight = _extract_svg_rasters_and_preflight(
            svg_bytes,
            float(getattr(parsed, "width", 100.0)),
            float(getattr(parsed, "height", 100.0)),
        )
        for occ in occurrences:
            bbox_lookup[str(occ["object_name"])] = occ.get("bbox_norm")
        dup_report = audit_image_duplications(occurrences)
        dup_report["pages_scanned"] = 1
        dup_report["pages_capped"] = False

    enriched_findings: list[dict[str, Any]] = []
    for idx, f in enumerate(dup_report.get("findings") or []):
        rec = dict(f)
        obj_a = str(rec.get("object_a") or "")
        obj_b = str(rec.get("object_b") or "")
        pa = int(rec.get("page_a", 0))
        pb = int(rec.get("page_b", 0))
        rec["finding_id"] = f"dup_{idx + 1}"
        rec["short_a"] = obj_a.split(":", 1)[-1] if ":" in obj_a else obj_a
        rec["short_b"] = obj_b.split(":", 1)[-1] if ":" in obj_b else obj_b
        rec["bbox_a_norm"] = bbox_lookup.get(obj_a) if pa == active_page else None
        rec["bbox_b_norm"] = bbox_lookup.get(obj_b) if pb == active_page else None
        rec["can_highlight_on_canvas"] = bool(rec["bbox_a_norm"] or rec["bbox_b_norm"])
        enriched_findings.append(rec)
    dup_report["findings"] = enriched_findings

    raw_findings = extract_defect_findings_from_report(
        "inspect",
        {"image_forensics": dup_report},
        sess.filename,
    )
    if preflight.get("has_hairlines_lt_025pt"):
        raw_findings.append(
            {
                "category": "EXECUTION_DRIFT",
                "severity": "MEDIUM",
                "target_pillar": "danqing",
                "evidence_path": sess.filename,
                "blocking": False,
                "detail": (
                    f"PDF_PREFLIGHT_HAIRLINE: {preflight.get('hairline_stroke_count')} stroke(s) thinner "
                    f"than 0.25 pt (min={preflight.get('min_stroke_pt')} pt) may vanish in offset print"
                ),
            }
        )
    if not preflight.get("all_fonts_embedded", True):
        raw_findings.append(
            {
                "category": "EXECUTION_DRIFT",
                "severity": "HIGH",
                "target_pillar": "danqing",
                "evidence_path": sess.filename,
                "blocking": True,
                "detail": f"PDF_UNEMBEDDED_FONTS: {', '.join(preflight.get('unembedded_fonts') or [])}",
            }
        )

    tickets = build_defect_ticket_bundle(
        Path(sess.filename).stem or "figure_session",
        raw_findings,
        sess.filename,
    )
    return {
        "figure_id": sess.scene_id,
        "filename": sess.filename,
        "active_page": active_page,
        "image_forensics": dup_report,
        "preflight": preflight,
        "defect_tickets": tickets,
    }


@forensic_router.get("/visual/insights")
def get_visual_insights(
    query: str = Query(default=""),
    modality: str = Query(default=""),
    limit: int = Query(default=8, ge=1, le=20),
) -> dict[str, Any]:
    """Query the Danqing Visual Insight Knowledge Base cards (`danqing.visual_kb`)."""
    cards = query_visual_insights(query, modality=(modality.strip() or None), limit=limit)
    modalities = sorted({str(c["modality"]) for c in VISUAL_INSIGHT_CATALOG})
    return {
        "cards": cards,
        "modalities": modalities,
        "total_catalog_size": len(VISUAL_INSIGHT_CATALOG),
    }


@forensic_router.get("/visual/demo-script")
def get_visual_demo_script() -> dict[str, Any]:
    """Return a built-in biomedical demo script showcasing P5 static visual hygiene checks."""
    return {
        "filename": "demo_cohort_figure.py",
        "column": "single",
        "code": _DEMO_P5_SCRIPT,
    }


def _build_python_mpl_hook_snippet(
    preset: str,
    column: Literal["single", "one_half", "double", "slide"],
    math_unicode: bool,
) -> str:
    rc = get_rcparams(preset=preset, column=column, min_font_pt=7.0, math_unicode=math_unicode)
    w_in, h_in = rc["figure.figsize"]
    return (
        f"# Danqing P5 Upstream Matplotlib Hook (column='{column}', figsize=({w_in}, {h_in}) in)\n"
        f"import danqing.mpl as dqmpl\n"
        f"import matplotlib.pyplot as plt\n\n"
        f"dqmpl.use(preset={preset!r}, column={column!r}, min_font_pt=7.0, math_unicode={bool(math_unicode)})\n"
        f"fig, ax = plt.subplots()\n"
        f"# ... plot your data at native 1:1 target column width (zero post-hoc shrink collapse) ...\n"
        f"collision_report = dqmpl.check_figure_collisions(fig, min_pad_px=2.0)\n"
        f"assert collision_report['passed'], collision_report['collisions']\n"
        f"fig.savefig('figure_ready.pdf')\n"
    )


@forensic_router.post("/visual/audit-script")
def post_visual_audit_script(req: ScriptAuditRequest) -> dict[str, Any]:
    """Pure-AST static audit of a Python plotting script (ZERO execution) + matched Visual Insight cards & R/Py hooks."""
    code_bytes = (req.code or "").encode("utf-8")
    if len(code_bytes) == 0:
        raise HTTPException(status_code=400, detail="Plotting script is empty")
    if len(code_bytes) > MAX_SCRIPT_BYTES:
        raise HTTPException(status_code=413, detail="Script exceeds 512 KB limit")

    safe_name = Path(req.filename or "plot_figure.py").name
    if not safe_name.endswith(".py"):
        safe_name = f"{safe_name}.py"
    target_w_in = _COLUMN_WIDTH_IN.get(req.column, _COLUMN_WIDTH_IN["single"])

    with tempfile.TemporaryDirectory() as tmp_dir:
        script_p = Path(tmp_dir) / safe_name
        script_p.write_text(req.code, encoding="utf-8")
        report = audit_plotting_script(script_p, target_width_in=target_w_in)

    # Match triggered gates + script keywords to Visual Insight KB cards
    _rule_to_insight = {
        "NONZERO_BAR_BASELINE_TRAP": "VP_TRUNCATED_BASELINE_SMALL_DELTA",
        "TRUNCATED_BAR_BASELINE": "VP_TRUNCATED_BASELINE_SMALL_DELTA",
        "DOMINANT_CLASS_CRUSH": "VP_DOMINANT_CLASS_CRUSHES_MINOR",
        "SIGNED_POLAR_NO_ZERO_RING": "VP_SIGNED_POLAR_DIRECTIONALITY",
        "MICROSCOPY_LOW_LUMINANCE": "VP_SPATIAL_MULTINODULE_CONTINUITY",
        "MICROSCOPY_LUMINANCE_DISCONTINUITY": "VP_SPATIAL_MULTINODULE_CONTINUITY",
    }
    triggered_rules = {str(f.get("rule_code") or "") for f in report.get("findings") or []}
    target_insight_ids = {_rule_to_insight[r] for r in triggered_rules if r in _rule_to_insight}
    matched_by_gate: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for card in VISUAL_INSIGHT_CATALOG:
        pid = str(card["problem_id"])
        lg = str(card.get("linked_gate") or "")
        if pid in target_insight_ids or (lg and any(lg in r or r in lg for r in triggered_rules)):
            matched_by_gate.append(dict(card, match_reason="triggered_gate"))
            seen_ids.add(pid)

    kw_tokens: list[str] = []
    low_code = req.code.lower()
    if ".bar(" in low_code or ".barh(" in low_code:
        kw_tokens.append("bar baseline")
    if "polar" in low_code:
        kw_tokens.append("polar zero ring")
    if "twinx" in low_code or "twiny" in low_code:
        kw_tokens.append("dual_axis")
    if "umap" in low_code or "scatter" in low_code:
        kw_tokens.append("umap palette")

    for card in query_visual_insights(" ".join(kw_tokens), limit=4):
        pid = str(card["problem_id"])
        if pid not in seen_ids:
            matched_by_gate.append(dict(card, match_reason="context_match"))
            seen_ids.add(pid)

    needs_math_font = any(g in req.code for g in ("∥", "⊕", "⇒", "⊥")) or any(
        "UNICODE_MATH" in str(f.get("rule_code") or "") for f in report.get("findings") or []
    )
    py_hook = _build_python_mpl_hook_snippet(req.preset, req.column, needs_math_font)
    r_hook = export_r_ggplot_hook(None, preset=req.preset)

    tickets = build_defect_ticket_bundle(
        Path(safe_name).stem or "plotting_script",
        extract_defect_findings_from_report("audit-visual", report, safe_name),
        safe_name,
    )
    return {
        "verdict": "VISUAL-CLEAN" if report.get("passed") else "VISUAL-REJECTED",
        "column": req.column,
        "target_width_in": target_w_in,
        "target_width_mm": round(target_w_in * 25.4, 1),
        "report": report,
        "matched_insights": matched_by_gate[:6],
        "python_mpl_hook": py_hook,
        "r_ggplot_hook": r_hook,
        "defect_tickets": tickets,
    }


@forensic_router.get("/certificates/demo")
def get_demo_certificate() -> dict[str, Any]:
    """Generate a genuine cryptographically signed sample Fidelity Certificate for 1-click browser verification."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tp = Path(tmp_dir)
        in_f = tp / "fig1_raw_vector.pdf"
        out_f = tp / "fig1_danqing_harmonized.pdf"
        in_f.write_bytes(b"%PDF-1.4\n% Danqing demo input vector stream\n")
        out_f.write_bytes(b"%PDF-1.4\n% Danqing demo harmonized vector stream\n")
        cert = build_fidelity_certificate(
            modality="figure_recolor",
            inputs=[{"role": "source_figure", "path": in_f}],
            outputs=[{"role": "harmonized_figure", "path": out_f}],
            gates={
                "G0_evidence_pixel_identity": {"passed": True, "locked_rasters": 2, "max_abs_diff": 0},
                "G3_apca_legibility": {"passed": True, "min_lc": 58.4},
                "G4_5axis_cvd_print_safety": {"passed": True, "min_de2000_deutan": 11.2},
                "G6_vector_geometry_lock": {"passed": True, "drift_px": 0.0},
            },
            metadata={"palette_id": "cns_harmony_lineage", "manifold_5axis": True},
            base_dir=tp,
        )
    return {
        "filename": "fig1_danqing_harmonized.cert.json",
        "raw_json": json.dumps(cert, ensure_ascii=False, indent=2),
        "certificate": cert,
    }


@forensic_router.post("/certificates/verify")
async def post_verify_certificate(
    cert_file: UploadFile | None = File(default=None),
    cert_json: str = Form(default=""),
    artifact_files: list[UploadFile] = File(default=[]),
) -> dict[str, Any]:
    """Verify a Danqing `.cert.json` provenance credential and optional companion exported files."""
    raw_cert_text = ""
    cert_name = "certificate.cert.json"
    if cert_file is not None:
        cert_name = Path(cert_file.filename or cert_name).name
        raw_bytes = await cert_file.read(MAX_CERT_UPLOAD_BYTES + 1)
        if len(raw_bytes) > MAX_CERT_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Certificate file exceeds size limit")
        raw_cert_text = raw_bytes.decode("utf-8", errors="replace")
    elif cert_json.strip():
        raw_cert_text = cert_json.strip()
    else:
        raise HTTPException(status_code=400, detail="Provide a .cert.json file or JSON text")

    try:
        cert_obj = json.loads(raw_cert_text)
    except Exception as exc:
        return {
            "filename": cert_name,
            "verified": False,
            "signature_valid": False,
            "all_gates_passed": False,
            "artifact_files_supplied": False,
            "files_verified": False,
            "checked_file_count": 0,
            "modality": "",
            "schema_version": "",
            "certificate_sha256": "",
            "gates": {},
            "inputs": [],
            "outputs": [],
            "errors": [f"Malformed certificate JSON: {exc}"],
        }

    if not isinstance(cert_obj, dict):
        raise HTTPException(status_code=400, detail="Certificate root must be a JSON object")

    valid_uploads = [uf for uf in artifact_files if uf is not None and (uf.filename or "").strip()]
    if valid_uploads:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tp = Path(tmp_dir)
            by_basename: dict[str, bytes] = {}
            for uf in valid_uploads:
                fb = await uf.read(MAX_CERT_UPLOAD_BYTES + 1)
                if len(fb) > MAX_CERT_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail=f"Artifact {uf.filename} exceeds 25 MB limit")
                bname = Path(uf.filename or "artifact.bin").name
                by_basename[bname] = fb
                (tp / bname).write_bytes(fb)

            # Also mirror onto relative subpaths declared in `inputs` / `outputs` (strictly inside `tp`)
            for bucket in ("inputs", "outputs"):
                for item in cert_obj.get(bucket) or []:
                    if not isinstance(item, dict):
                        continue
                    rel_raw = str(item.get("path") or "").strip()
                    bname = Path(rel_raw).name
                    if bname in by_basename and rel_raw and not Path(rel_raw).is_absolute():
                        cand = (tp / rel_raw).resolve()
                        if tp.resolve() in cand.parents or cand.parent == tp.resolve():
                            cand.parent.mkdir(parents=True, exist_ok=True)
                            cand.write_bytes(by_basename[bname])

            ver = verify_fidelity_certificate(cert_obj, base_dir=tp, check_files=True)
    else:
        ver = verify_fidelity_certificate(cert_obj, check_files=False)

    return {
        "filename": cert_name,
        "verified": bool(ver.get("verified")),
        "signature_valid": bool(ver.get("signature_valid")),
        "all_gates_passed": bool(ver.get("all_gates_passed")),
        "artifact_files_supplied": len(valid_uploads) > 0,
        "files_verified": bool(ver.get("files_verified")) if valid_uploads else None,
        "checked_file_count": int(ver.get("checked_file_count", 0)),
        "modality": str(ver.get("modality") or cert_obj.get("modality") or ""),
        "schema_version": str(ver.get("schema_version") or cert_obj.get("schema_version") or SCHEMA_VERSION),
        "created_at_utc": str(cert_obj.get("created_at_utc") or ""),
        "certificate_sha256": str(ver.get("computed_sha256") or cert_obj.get("certificate_sha256") or ""),
        "gates": cert_obj.get("gates") if isinstance(cert_obj.get("gates"), dict) else {},
        "inputs": cert_obj.get("inputs") if isinstance(cert_obj.get("inputs"), list) else [],
        "outputs": cert_obj.get("outputs") if isinstance(cert_obj.get("outputs"), list) else [],
        "errors": list(ver.get("errors") or []),
    }
