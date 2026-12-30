"""Danqing Fidelity Certificate — Cross-Studio Tamper-Evident Cryptographic Receipt (WP07 / U5)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "danqing.fidelity_certificate.v1.0"
DEFECT_TICKET_SCHEMA_VERSION = "suite.defect_ticket.v1.1"
ALLOWED_DEFECT_CATEGORIES = (
    "EXECUTION_DRIFT",
    "IMAGE_DUPLICATION",
    "SOURCE_DATA_MISMATCH",
    "CITATION_ENTAILMENT",
    "EQUATOR_OMISSION",
    "STEALTH_FILLER",
    "OVERCLAIM",
    "RETRACTION_ALERT",
    "REBUTTAL_EXPERIMENT_REQUIRED",
)
ALLOWED_PILLARS = ("gewu", "danqing", "wenshu", "steward", "research_world")
ALLOWED_SEVERITIES = ("CRITICAL", "HIGH", "WARNING")
ALLOWED_TICKET_STATUSES = ("OPEN", "MITIGATED", "CLOSED_VERIFIED", "WONTFIX_DISCLOSED")


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    p = Path(path).expanduser().resolve()
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_payload_sha256(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 over certificate or defect-ticket bundle contents."""
    clean = {k: v for k, v in payload.items() if k not in ("certificate_sha256", "ticket_bundle_sha256")}
    encoded = json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_artifacts(
    items: list[dict[str, Any] | str | Path],
    *,
    default_role: str,
    base_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    base_r = Path(base_dir).expanduser().resolve() if base_dir is not None else None
    out: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, (str, Path)):
            p = Path(item).expanduser().resolve()
            disp_p = os.path.relpath(p, base_r) if base_r is not None else str(p)
            out.append(
                {
                    "role": default_role,
                    "path": disp_p,
                    "sha256": sha256_file(p) if p.is_file() else "",
                    "bytes": p.stat().st_size if p.is_file() else 0,
                }
            )
            continue
        rec = dict(item)
        raw_path = str(rec.get("path") or "")
        if raw_path and not rec.get("sha256"):
            p = Path(raw_path).expanduser().resolve()
            if p.is_file():
                rec["path"] = os.path.relpath(p, base_r) if base_r is not None else str(p)
                rec["sha256"] = sha256_file(p)
                rec["bytes"] = p.stat().st_size
        out.append(
            {
                "role": str(rec.get("role") or default_role),
                "path": str(rec.get("path") or ""),
                "sha256": str(rec.get("sha256") or "").lower(),
                "bytes": int(rec.get("bytes") or 0),
            }
        )
    return out


def _evaluate_gate_map(gates: dict[str, Any]) -> bool:
    if not gates:
        return False
    for val in gates.values():
        if isinstance(val, dict):
            if "passed" in val and not bool(val["passed"]):
                return False
            if "overall_pass" in val and not bool(val["overall_pass"]):
                return False
            if "all_passed" in val and not bool(val["all_passed"]):
                return False
        elif not bool(val):
            return False
    return True


def build_fidelity_certificate(
    modality: str,
    *,
    inputs: list[dict[str, Any] | str | Path],
    outputs: list[dict[str, Any] | str | Path],
    gates: dict[str, Any],
    diagnostics: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    aesthetic_dna_manifest: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
    danqing_version: str = "5.12.0",
) -> dict[str, Any]:
    """Build a self-verifying Danqing Fidelity Certificate across Figure, Layout, Table, or Bundle."""
    norm_inputs = _normalize_artifacts(inputs, default_role="input", base_dir=base_dir)
    norm_outputs = _normalize_artifacts(outputs, default_role="output", base_dir=base_dir)
    all_gates_passed = _evaluate_gate_map(gates)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "danqing_version": str(danqing_version),
        "c2pa_claim_generator": f"danqing/{danqing_version} (white-box-nullspace-ot)",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "modality": str(modality),
        "inputs": norm_inputs,
        "outputs": norm_outputs,
        "gates": gates,
        "all_gates_passed": all_gates_passed,
        "diagnostics": diagnostics or {},
        "metadata": metadata or {},
    }
    if aesthetic_dna_manifest is not None:
        payload["aesthetic_dna_manifest"] = dict(aesthetic_dna_manifest)
    payload["certificate_sha256"] = canonical_payload_sha256(payload)
    return payload


def verify_fidelity_certificate(
    cert_or_path: dict[str, Any] | str | Path,
    *,
    base_dir: str | Path | None = None,
    check_files: bool = True,
) -> dict[str, Any]:
    """Verify canonical integrity, deterministic gate passes, and optional on-disk artifact hashes."""
    errors: list[str] = []
    if isinstance(cert_or_path, (str, Path)):
        cp = Path(cert_or_path).expanduser().resolve()
        if not cp.is_file():
            return {
                "verified": False,
                "signature_valid": False,
                "all_gates_passed": False,
                "files_verified": False,
                "errors": [f"Certificate file not found: {cp}"],
                "modality": "",
                "schema_version": "",
            }
        try:
            cert = json.loads(cp.read_text("utf-8"))
        except Exception as exc:  # noqa: BLE001
            return {
                "verified": False,
                "signature_valid": False,
                "all_gates_passed": False,
                "files_verified": False,
                "errors": [f"Malformed certificate JSON: {exc}"],
                "modality": "",
                "schema_version": "",
            }
        eff_base = Path(base_dir).expanduser().resolve() if base_dir else cp.parent
    else:
        cert = dict(cert_or_path)
        eff_base = Path(base_dir).expanduser().resolve() if base_dir else Path.cwd()

    schema_ver = str(cert.get("schema_version") or "")
    modality = str(cert.get("modality") or "")
    if schema_ver != SCHEMA_VERSION:
        errors.append(f"Unsupported schema_version: {schema_ver!r}")

    claimed_sha = str(cert.get("certificate_sha256") or "").strip().lower()
    computed_sha = canonical_payload_sha256(cert)
    signature_valid = bool(claimed_sha) and claimed_sha == computed_sha
    if not signature_valid:
        errors.append(
            f"Certificate digest mismatch: claimed={claimed_sha or '<missing>'} vs computed={computed_sha}"
        )

    gates = cert.get("gates") if isinstance(cert.get("gates"), dict) else {}
    computed_gates_ok = _evaluate_gate_map(gates)
    claimed_gates_ok = bool(cert.get("all_gates_passed", False))
    all_gates_passed = computed_gates_ok and claimed_gates_ok
    if not computed_gates_ok:
        failing = [
            gk
            for gk, gv in gates.items()
            if (isinstance(gv, dict) and (not gv.get("passed", True) or not gv.get("overall_pass", True) or not gv.get("all_passed", True)))
            or (not isinstance(gv, dict) and not bool(gv))
        ]
        errors.append(f"One or more verification gates failed: {failing}")
    elif not claimed_gates_ok:
        errors.append("Certificate marks all_gates_passed=False")

    files_verified = True
    checked_count = 0
    inputs_list = list(cert.get("inputs") or [])
    outputs_list = list(cert.get("outputs") or [])
    if not inputs_list and not outputs_list:
        files_verified = False
        errors.append("CERTIFICATE_VACUOUS_EMPTY_ARTIFACTS: certificate declares empty inputs=[] and outputs=[].")
    if check_files:
        for bucket in ("inputs", "outputs"):
            for item in cert.get(bucket) or []:
                raw_p = str(item.get("path") or "").strip()
                exp_sha = str(item.get("sha256") or "").strip().lower()
                if not raw_p or not exp_sha:
                    files_verified = False
                    errors.append(f"Artifact entry in {bucket} missing path or sha256")
                    continue
                fp = Path(raw_p)
                if not fp.is_absolute():
                    fp = (eff_base / fp).resolve()
                if not fp.is_file():
                    files_verified = False
                    errors.append(f"Missing artifact file ({bucket}): {fp}")
                    continue
                actual_sha = sha256_file(fp)
                checked_count += 1
                if actual_sha != exp_sha:
                    files_verified = False
                    errors.append(
                        f"Artifact modified after issuance ({bucket} {fp.name}): expected={exp_sha[:12]}... actual={actual_sha[:12]}..."
                    )

    verified = bool(not errors and signature_valid and all_gates_passed and (files_verified if check_files else True))
    return {
        "verified": verified,
        "signature_valid": signature_valid,
        "all_gates_passed": all_gates_passed,
        "files_verified": files_verified,
        "checked_file_count": checked_count,
        "modality": modality,
        "schema_version": schema_ver,
        "certificate_sha256": computed_sha,
        "errors": errors,
    }


def _sanitize_relative_evidence_path(raw_path: str | Path, base_dir: str | Path | None = None) -> str:
    """Convert any path into a clean relative path with zero absolute home/root directory leaks."""
    s = str(raw_path or "").strip()
    if not s:
        return "artifact"
    p = Path(s)
    if not p.is_absolute() and not s.startswith(("/Users/", "/home/", "C:\\", "\\\\")):
        return s
    if base_dir is not None:
        try:
            rel = os.path.relpath(p.expanduser().resolve(), Path(base_dir).expanduser().resolve())
            if not rel.startswith("..") and not os.path.isabs(rel):
                return rel
        except (OSError, ValueError):
            pass
    try:
        rel_cwd = os.path.relpath(p.expanduser().resolve(), Path.cwd().resolve())
        if not rel_cwd.startswith("..") and not os.path.isabs(rel_cwd):
            return rel_cwd
    except (OSError, ValueError):
        pass
    return p.name or "artifact"


def _map_finding_category(raw_cat: str) -> str:
    uc = str(raw_cat or "").strip().upper()
    if uc in ALLOWED_DEFECT_CATEGORIES:
        return uc
    if "IMAGE_DUPLICATION" in uc or "IMAGE" in uc or "DUPLICATION" in uc:
        return "IMAGE_DUPLICATION"
    if any(k in uc for k in ("CM1", "CM2", "CM3", "CM4", "SOURCE_DATA", "SPRITE", "GRIM", "BHATIA", "STATCHECK", "COUNT_PCT", "TABLE")):
        return "SOURCE_DATA_MISMATCH"
    if "OVERCLAIM" in uc:
        return "OVERCLAIM"
    if "CITATION" in uc:
        return "CITATION_ENTAILMENT"
    if "EQUATOR" in uc:
        return "EQUATOR_OMISSION"
    if "STEALTH" in uc:
        return "STEALTH_FILLER"
    if "RETRACT" in uc:
        return "RETRACTION_ALERT"
    if "REBUTTAL" in uc:
        return "REBUTTAL_EXPERIMENT_REQUIRED"
    return "EXECUTION_DRIFT"


def build_defect_ticket_bundle(
    project_id: str,
    findings: list[dict[str, Any]],
    evidence_path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Contract E (`suite.defect_ticket.v1.1`) reverse defect-ticket exporter."""
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    date_tag = now_utc.strftime("%Y%m%d")
    default_rel_ev = _sanitize_relative_evidence_path(evidence_path, base_dir=base_dir)

    tickets: list[dict[str, Any]] = []
    for idx, f in enumerate(findings or [], start=1):
        rec = dict(f)
        raw_cat = str(rec.get("category") or rec.get("rule_code") or rec.get("rule") or rec.get("kind") or "EXECUTION_DRIFT")
        category = _map_finding_category(raw_cat)

        sev = str(rec.get("severity") or ("CRITICAL" if category in ("IMAGE_DUPLICATION", "SOURCE_DATA_MISMATCH") else "HIGH")).upper()
        if sev not in ALLOWED_SEVERITIES:
            sev = "HIGH"

        src_p = str(rec.get("source_pillar") or "danqing").lower()
        if src_p not in ("gewu", "danqing", "wenshu", "steward"):
            src_p = "danqing"
        tgt_p = str(rec.get("target_pillar") or ("gewu" if category == "SOURCE_DATA_MISMATCH" else "danqing")).lower()
        if tgt_p not in ("gewu", "danqing", "wenshu", "research_world"):
            tgt_p = "gewu"

        status = str(rec.get("status") or "OPEN").upper()
        if status not in ALLOWED_TICKET_STATUSES:
            status = "OPEN"

        ev_p = _sanitize_relative_evidence_path(rec.get("evidence_path") or default_rel_ev, base_dir=base_dir)
        claim_id = rec.get("claim_id")
        claim_id_str = str(claim_id) if claim_id is not None and str(claim_id).strip() else None
        blocking = bool(rec.get("blocking", sev in ("CRITICAL", "HIGH")))
        detail = str(rec.get("detail") or rec.get("reason") or rec.get("kind") or raw_cat).strip()

        tickets.append(
            {
                "ticket_id": str(rec.get("ticket_id") or f"TKT-{date_tag}-{idx:03d}"),
                "source_pillar": src_p,
                "target_pillar": tgt_p,
                "severity": sev,
                "category": category,
                "claim_id": claim_id_str,
                "evidence_path": ev_p,
                "blocking": blocking,
                "status": status,
                "created_at_utc": str(rec.get("created_at_utc") or now_iso),
                "detail": detail,
            }
        )

    bundle: dict[str, Any] = {
        "schema_version": DEFECT_TICKET_SCHEMA_VERSION,
        "created_at_utc": now_iso,
        "project_id": str(project_id or "danqing_project"),
        "tickets": tickets,
    }
    bundle["ticket_bundle_sha256"] = canonical_payload_sha256(bundle)
    return bundle


def extract_defect_findings_from_report(
    command: str,
    report: dict[str, Any],
    default_evidence_path: str | Path,
) -> list[dict[str, Any]]:
    """Convert Danqing CLI audit report dictionaries into Contract E defect findings."""
    findings: list[dict[str, Any]] = []
    ev_name = _sanitize_relative_evidence_path(default_evidence_path)

    if command == "inspect":
        img_aud = report.get("image_forensics") or {}
        for f in img_aud.get("findings") or []:
            findings.append(
                {
                    "category": "IMAGE_DUPLICATION",
                    "severity": "CRITICAL",
                    "target_pillar": "danqing",
                    "evidence_path": ev_name,
                    "blocking": True,
                    "detail": (
                        f"{f.get('rule_code')}: {f.get('object_a')} vs {f.get('object_b')} "
                        f"(transform={f.get('transform')}, zncc={f.get('zncc')}, hd={f.get('hamming_distance')})"
                    ),
                }
            )
    elif command == "audit-table":
        for key, label in (
            ("grim_inconsistencies", "GRIM"),
            ("agrimmer_inconsistencies", "Analytic-GRIMMER"),
            ("bhatia_davis_inconsistencies", "Bhatia-Davis"),
            ("sprite_inconsistencies", "SPRITE_INFEASIBLE"),
            ("count_pct_inconsistencies", "Count-%"),
            ("statcheck_inconsistencies", "statcheck"),
        ):
            for item in report.get(key) or []:
                findings.append(
                    {
                        "category": "SOURCE_DATA_MISMATCH",
                        "severity": "CRITICAL",
                        "target_pillar": "gewu",
                        "evidence_path": ev_name,
                        "blocking": True,
                        "detail": f"{label}: {json.dumps(item, ensure_ascii=False, sort_keys=True)[:220]}",
                    }
                )
        tg = report.get("table_gates") or report
        for viol in tg.get("violations") or []:
            findings.append(
                {
                    "category": "SOURCE_DATA_MISMATCH",
                    "severity": "CRITICAL",
                    "target_pillar": "gewu",
                    "evidence_path": ev_name,
                    "blocking": True,
                    "detail": f"TableGate: {viol}",
                }
            )
    elif command == "audit-cross-modal":
        for c in report.get("contradictions") or []:
            findings.append(
                {
                    "category": "SOURCE_DATA_MISMATCH",
                    "severity": "CRITICAL",
                    "target_pillar": "gewu",
                    "evidence_path": ev_name,
                    "blocking": True,
                    "detail": f"{c.get('rule', 'CM')}:{c.get('kind', 'mismatch')} ({json.dumps(c, ensure_ascii=False, sort_keys=True)[:200]})",
                }
            )
    elif command in ("audit-manuscript", "compile-manuscript"):
        m1 = report.get("pass_m1_cross_figure_homology") or {}
        for item in m1.get("cross_figure_inconsistent_entities") or []:
            findings.append(
                {
                    "category": "EXECUTION_DRIFT",
                    "severity": "HIGH",
                    "target_pillar": "danqing",
                    "evidence_path": ev_name,
                    "blocking": True,
                    "detail": f"M1 palette drift on label {item.get('label')}: max_de00={item.get('max_de00')}",
                }
            )
        m2 = report.get("pass_m2_typography") or {}
        if not m2.get("passed", True):
            findings.append(
                {
                    "category": "EXECUTION_DRIFT",
                    "severity": "HIGH",
                    "target_pillar": "wenshu",
                    "evidence_path": ev_name,
                    "blocking": True,
                    "detail": f"M2 LaTeX typography collapse (<5pt): {m2.get('collapsed_count')} figure(s)",
                }
            )
        m3 = report.get("pass_m3_figures") or {}
        img_aud = m3.get("image_forensics") or report.get("image_forensics") or {}
        for f in img_aud.get("findings") or []:
            findings.append(
                {
                    "category": "IMAGE_DUPLICATION",
                    "severity": "CRITICAL",
                    "target_pillar": "danqing",
                    "evidence_path": ev_name,
                    "blocking": True,
                    "detail": f"{f.get('rule_code')}: {f.get('object_a')} vs {f.get('object_b')} (zncc={f.get('zncc')})",
                }
            )
        m4 = report.get("pass_m4_tables_and_prose") or {}
        if int(m4.get("total_anomalies", 0)) > 0:
            findings.append(
                {
                    "category": "SOURCE_DATA_MISMATCH",
                    "severity": "CRITICAL",
                    "target_pillar": "gewu",
                    "evidence_path": ev_name,
                    "blocking": True,
                    "detail": f"M4 table/prose statistical anomalies detected: count={m4.get('total_anomalies')}",
                }
            )
        m5 = report.get("pass_m5_cross_modal") or {}
        for pr in m5.get("pairs") or []:
            for c in pr.get("contradictions") or []:
                findings.append(
                    {
                        "category": "SOURCE_DATA_MISMATCH",
                        "severity": "CRITICAL",
                        "target_pillar": "gewu",
                        "evidence_path": str(pr.get("figure_name") or ev_name),
                        "blocking": True,
                        "detail": f"M5 {c.get('rule', 'CM')}:{c.get('kind')} in {pr.get('figure_name')}",
                    }
                )
    elif command in ("audit-visual", "verify-slides-sync"):
        for f in report.get("findings") or []:
            sev = str(f.get("severity") or "HIGH").upper()
            if sev not in ALLOWED_SEVERITIES:
                sev = "HIGH"
            rule_code = str(f.get("rule_code") or "EXECUTION_DRIFT")
            line_no = f.get("line")
            loc_suffix = f" (line {line_no})" if line_no else ""
            findings.append(
                {
                    "category": "EXECUTION_DRIFT",
                    "severity": sev,
                    "target_pillar": "danqing",
                    "evidence_path": str(f.get("file") or ev_name),
                    "blocking": sev in ("CRITICAL", "HIGH"),
                    "detail": f"{rule_code}{loc_suffix}: {f.get('detail', '')}",
                }
            )
    return findings

