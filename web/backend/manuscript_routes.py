"""FastAPI router for Danqing v4.0 Whole-Manuscript Gatekeeper & O6 Psychophysics Lab."""

from __future__ import annotations

import csv
import json
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field
from scipy.stats import binomtest

from danqing.certificate import build_defect_ticket_bundle, extract_defect_findings_from_report
from danqing.manuscript_gatekeeper import audit_manuscript_bundle
from danqing.visual_kb import load_domain_knowledge_context

manuscript_router = APIRouter(prefix="/api/v2", tags=["manuscript_v4"])

REPO_ROOT = Path(__file__).resolve().parents[2]
STIMULI_DIR = REPO_ROOT / "paper" / "results" / "human_study_stimuli"
STIMULI_KEY_CSV = STIMULI_DIR / "stimuli_decoding_key.csv"
SELF_MANUSCRIPT_DIR = REPO_ROOT / "paper" / "manuscript" / "latex"
MAX_ARCHIVE_BYTES = 50 * 1024 * 1024
_STIM_FILE_RE = re.compile(r"^TRIAL_\d{2}_[AB]\.png$")


class PsychophysicsEvaluateRequest(BaseModel):
    responses: dict[str, Literal["A", "B"]] = Field(default_factory=dict)


@manuscript_router.post("/manuscript/audit")
async def post_manuscript_audit(
    file: UploadFile | None = File(default=None),
    evidence_file: UploadFile | None = File(default=None),
    sample: str = Form(default=""),
    compile_fixes: bool = Form(default=False),
    palette_id: str = Form(default="cns_harmony_lineage"),
) -> dict[str, Any]:
    """Audit a manuscript .zip/.tar.gz archive or bundled sample across Gates M1-M5 (+ optional Gewu grounding)."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_p = Path(tmp_dir)
        out_dir = tmp_p / "audit_out"

        if sample == "self_manuscript":
            if not SELF_MANUSCRIPT_DIR.is_dir():
                raise HTTPException(status_code=404, detail="Self manuscript LaTeX bundle is not present on server")
            target_p = SELF_MANUSCRIPT_DIR
        elif file is not None:
            fname = Path(file.filename or "manuscript.zip").name
            low = fname.lower()
            if not (low.endswith(".zip") or low.endswith(".tar.gz") or low.endswith(".tgz")):
                raise HTTPException(status_code=400, detail="Upload a .zip or .tar.gz manuscript bundle")
            raw = await file.read()
            if len(raw) == 0:
                raise HTTPException(status_code=400, detail="Uploaded archive is empty")
            if len(raw) > MAX_ARCHIVE_BYTES:
                raise HTTPException(status_code=413, detail="Manuscript archive exceeds 50 MB limit")
            target_p = tmp_p / fname
            target_p.write_bytes(raw)
        else:
            raise HTTPException(status_code=400, detail="Provide either an uploaded manuscript archive or sample='self_manuscript'")

        report = audit_manuscript_bundle(
            target_p,
            output_dir=out_dir,
            compile_fixes=compile_fixes,
            palette_id=palette_id or "cns_harmony_lineage",
        )

        grounding_info: dict[str, Any] | None = None
        if evidence_file is not None and (evidence_file.filename or "").strip():
            ev_bytes = await evidence_file.read(10 * 1024 * 1024 + 1)
            if len(ev_bytes) > 10 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="Evidence bundle JSON exceeds 10 MB limit")
            ev_p = tmp_p / Path(evidence_file.filename or "evidence_bundle.json").name
            ev_p.write_bytes(ev_bytes)
            kb_res = load_domain_knowledge_context(ev_p)
            ctx_obj = kb_res.get("context") or {}
            grounding_info = {
                "filename": ev_p.name,
                "verified": bool(kb_res.get("verified")),
                "source_schema": str(kb_res.get("source_schema") or ""),
                "errors": list(kb_res.get("errors") or []),
                "domains_covered": list(ctx_obj.get("domains_covered") or []),
                "open_problems_count": len(ctx_obj.get("open_problems") or []),
                "falsified_priors_count": len(ctx_obj.get("falsified_priors") or []),
                "verified_dois_count": len(ctx_obj.get("verified_dois") or []),
            }
            if not kb_res.get("verified"):
                report["all_passes_clean"] = False

        raw_findings = extract_defect_findings_from_report(
            "audit-manuscript",
            report,
            target_p.name,
        )
        if grounding_info and not grounding_info["verified"]:
            raw_findings.append(
                {
                    "category": "SOURCE_DATA_MISMATCH",
                    "severity": "HIGH",
                    "target_pillar": "gewu",
                    "evidence_path": grounding_info["filename"],
                    "blocking": True,
                    "detail": "; ".join(grounding_info["errors"]),
                }
            )
        defect_tickets = build_defect_ticket_bundle(
            str(report.get("target_name") or "manuscript_bundle"),
            raw_findings,
            target_p.name,
        )

        html_p = Path(report["referee_report_html_path"])
        cert_p = Path(report["passport_certificate_path"])
        patch_p = Path(report["pass_m2_typography"]["patch_path"])
        return {
            "report": report,
            "domain_knowledge_grounding": grounding_info,
            "defect_tickets": defect_tickets,
            "referee_report_html": html_p.read_text("utf-8") if html_p.is_file() else "",
            "patch_text": patch_p.read_text("utf-8") if patch_p.is_file() else "",
            "passport_certificate": json.loads(cert_p.read_text("utf-8")) if cert_p.is_file() else {},
        }


@manuscript_router.get("/psychophysics/trials")
def get_psychophysics_trials() -> dict[str, Any]:
    """Serve blinded O6 human-observer A/B trials (without exposing ground-truth order)."""
    if not STIMULI_KEY_CSV.is_file():
        raise HTTPException(status_code=404, detail="Psychophysics stimuli pack has not been built")
    trials: list[dict[str, Any]] = []
    with STIMULI_KEY_CSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            fa = row.get("file_a", "")
            fb = row.get("file_b", "")
            if not (STIMULI_DIR / fa).is_file() or not (STIMULI_DIR / fb).is_file():
                continue
            trials.append(
                {
                    "trial_id": row["trial_id"],
                    "domain": row["domain"],
                    "n_entities": int(float(row.get("n_entities") or 0)),
                    "n_evidence_regions": int(float(row.get("n_evidence_regions") or 0)),
                    "has_fiber_patterns": row.get("has_fiber_patterns") == "True",
                    "fluorescence_remapped": row.get("fluorescence_remapped") == "True",
                    "image_a_url": f"/api/v2/psychophysics/stimuli/{fa}",
                    "image_b_url": f"/api/v2/psychophysics/stimuli/{fb}",
                }
            )
    return {"n_trials": len(trials), "trials": trials}


@manuscript_router.get("/psychophysics/stimuli/{filename}")
def get_psychophysics_stimulus(filename: str) -> Response:
    if not _STIM_FILE_RE.fullmatch(filename):
        raise HTTPException(status_code=400, detail="Invalid stimulus filename")
    img_p = (STIMULI_DIR / filename).resolve()
    if img_p.parent != STIMULI_DIR.resolve() or not img_p.is_file():
        raise HTTPException(status_code=404, detail="Stimulus not found")
    return Response(content=img_p.read_bytes(), media_type="image/png")


@manuscript_router.post("/psychophysics/evaluate")
def post_psychophysics_evaluate(req: PsychophysicsEvaluateRequest) -> dict[str, Any]:
    """Unblind submitted O6 choices and compute exact two-sided binomial p-value."""
    if not STIMULI_KEY_CSV.is_file():
        raise HTTPException(status_code=404, detail="Psychophysics stimuli pack has not been built")

    key_map: dict[str, dict[str, str]] = {}
    with STIMULI_KEY_CSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key_map[row["trial_id"]] = row

    answered = 0
    prefer_danqing = 0
    per_domain_tot: dict[str, int] = defaultdict(int)
    per_domain_win: dict[str, int] = defaultdict(int)
    revealed: list[dict[str, Any]] = []

    for tid, choice in sorted(req.responses.items()):
        row = key_map.get(tid)
        if row is None:
            continue
        order = row.get("blinded_order", "")
        danqing_side = "B" if "B=Danqing" in order else "A"
        picked_danqing = choice == danqing_side
        dom = row.get("domain", "unknown")
        answered += 1
        per_domain_tot[dom] += 1
        if picked_danqing:
            prefer_danqing += 1
            per_domain_win[dom] += 1
        revealed.append(
            {
                "trial_id": tid,
                "domain": dom,
                "choice": choice,
                "danqing_side": danqing_side,
                "picked_danqing": picked_danqing,
                "paper_id": row.get("paper_id", ""),
            }
        )

    p_val = float(binomtest(prefer_danqing, answered, 0.5).pvalue) if answered > 0 else 1.0
    return {
        "n_answered": answered,
        "n_prefer_danqing": prefer_danqing,
        "preference_rate": round(prefer_danqing / answered, 4) if answered > 0 else 0.0,
        "exact_binomial_p": p_val,
        "per_domain": {
            dom: {
                "answered": per_domain_tot[dom],
                "prefer_danqing": per_domain_win[dom],
                "rate": round(per_domain_win[dom] / per_domain_tot[dom], 4),
            }
            for dom in sorted(per_domain_tot)
        },
        "revealed_trials": revealed,
    }
