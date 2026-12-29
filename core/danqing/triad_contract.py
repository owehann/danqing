"""Independent Danqing v3.7.0 adapter for Triad contracts (`triad.finding.v1` & `triad.seat_receipt.v2`)."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

TRIAD_FINDING_SCHEMA = "triad.finding.v1"
TRIAD_SEAT_RECEIPT_SCHEMA = "triad.seat_receipt.v2"


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _norm_sev(raw: Any) -> str:
    sv = str(raw or "MEDIUM").strip().upper()
    if sv in {"ERROR", "FATAL", "BLOCK", "FAIL"}:
        return "CRITICAL"
    if sv in {"WARN", "WARNING"}:
        return "HIGH"
    return sv if sv in {"CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"} else "MEDIUM"


def _infer_layer(rc: str, fl: str) -> str:
    rcu = rc.upper()
    if any(k in rcu for k in ("SLIDE", "PPTX", "SYNC", "ROI")) or fl.lower().endswith(".pptx"):
        return "L5_SLIDES_SYNC"
    return "L3_FIGURES"


def emit_triad_findings(
    out_path: str | Path,
    *,
    command: str,
    raw_findings: Sequence[dict[str, Any]],
    producer_version: str = "3.7.0",
    source_report_path: str = "",
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    sev_counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0, "INFO": 0}
    for idx, f in enumerate(raw_findings, 1):
        if not isinstance(f, dict):
            continue
        rc = str(f.get("rule_code") or f.get("rule") or f.get("gate") or "VISUAL_RULE").strip()
        sev = _norm_sev(f.get("severity"))
        f_raw = str(f.get("file_line") or f.get("file") or source_report_path or "<unknown>").strip()
        ln = f.get("line")
        fl = f"{f_raw}:L{ln}" if (ln and f":L{ln}" not in f_raw and f":{ln}" not in f_raw) else f_raw
        summary = str(f.get("summary") or f.get("detail") or rc).strip()
        ev = str(f.get("evidence_quote") or f.get("detail") or summary).strip()
        fid = f"DANQING-{hashlib.sha256(f'{rc}|{fl}|{idx}'.encode('utf-8', 'replace')).hexdigest()[:10]}"
        sev_counts[sev] = sev_counts.get(sev, 0) + 1
        items.append(
            {
                "finding_id": fid,
                "producer": "danqing",
                "rule_code": rc,
                "severity": sev,
                "layer": _infer_layer(rc, fl),
                "entity": str(f.get("entity") or f.get("claim_id") or f.get("column") or "").strip(),
                "polarity": str(f.get("polarity") or "DEFECT_OR_CHALLENGE").strip(),
                "file_line": fl,
                "summary": summary,
                "evidence_quote": ev,
                "falsification_test": str(f.get("falsification_test") or f"Re-run danqing {command} on {fl}").strip(),
                "metadata": {k: v for k, v in f.items() if k not in {"rule_code", "severity", "detail", "file", "line"} and isinstance(v, (str, int, float, bool, list, dict, type(None)))},
            }
        )
    env = {
        "schema_version": TRIAD_FINDING_SCHEMA,
        "producer": "danqing",
        "producer_version": producer_version,
        "command": command,
        "generated_at_utc": _utc_now(),
        "source_report_path": str(source_report_path),
        "total_findings": len(items),
        "severity_counts": sev_counts,
        "findings": items,
    }
    p = Path(out_path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(env, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return env


def build_visual_seat_receipt(
    *,
    seat_id: str,
    chunk_attestations: Sequence[dict[str, Any]],
    findings: Sequence[dict[str, Any]],
    tool_checks_executed: Sequence[str] = ("danqing council-visual-check",),
    model_tier: str = "pro",
) -> dict[str, Any]:
    return {
        "schema_version": TRIAD_SEAT_RECEIPT_SCHEMA,
        "seat_id": seat_id,
        "plugin": "danqing",
        "chamber": "forensic",
        "model_tier": model_tier,
        "chunk_attestations": list(chunk_attestations),
        "tool_checks_executed": list(tool_checks_executed),
        "recomputations": [],
        "findings": list(findings),
    }
