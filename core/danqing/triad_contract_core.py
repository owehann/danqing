#!/usr/bin/env python3
"""Canonical Triad v6.2.7 shared contract core (zero third-party deps).

GENERATED / SYNCED from `triad-bench-30/spec/triad_contract_core.py`.
DO NOT EDIT copies inside individual repositories — edit canonical spec and run:
    python3 <triad-bench-30>/spec/sync_and_verify_contracts.py --sync
"""
from __future__ import annotations

from dataclasses import dataclass, field
import datetime as _dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SPEC_SHA256 = "1a5033654333195326e9f981141b9bb487d4fc195a6daffd6cdf62bebc7bb909"
CONTRACT_VERSION = "6.2.7"
CONTRACT_MAJOR = 6
SUPPORTED_CONTRACT_VERSIONS: Tuple[str, ...] = ("4.0.0", "5.0.0", "5.1.0", "5.2.0", "5.2.1", "5.3.0", "5.4.0", "5.5.0", "5.5.1", "5.6.0", "5.7.0", "5.8.0", "5.9.0", "5.10.0", "5.11.0", "5.12.0", "6.0.0", "6.1.0", "6.2.0", "6.2.1", "6.2.2", "6.2.3", "6.2.4", "6.2.5", "6.2.6", "6.2.7")
MIN_COMPAT_CONTRACT_MAJOR = 4

TRIAD_ENVELOPE_V1_SCHEMA = "triad.envelope.v1"
TRIAD_ENVELOPE_V2_SCHEMA = "triad.envelope.v2"
TRIAD_ENVELOPE_SCHEMA = TRIAD_ENVELOPE_V1_SCHEMA  # backward-compatible wire default
SUPPORTED_ENVELOPE_SCHEMAS: Tuple[str, ...] = (
    TRIAD_ENVELOPE_V1_SCHEMA,
    TRIAD_ENVELOPE_V2_SCHEMA,
)
TRIAD_FINDING_SCHEMA = "triad.finding.v1"
TRIAD_ALERT_CANDIDATE_SCHEMA = "triad.alert_candidate.v1"
TRIAD_SEAT_RECEIPT_V2_SCHEMA = "triad.seat_receipt.v2"
TRIAD_SEAT_RECEIPT_V3_SCHEMA = "triad.seat_receipt.v3"
TRIAD_SEAT_RECEIPT_SCHEMA = TRIAD_SEAT_RECEIPT_V2_SCHEMA
TRIAD_MULTIVIEW_MANIFEST_SCHEMA = "triad.multiview_manifest.v2"
TRIAD_FALSIFICATION_RECEIPT_SCHEMA = "triad.falsification_receipt.v2"
TRIAD_PPTX_MEDIA_SYNC_SCHEMA = "triad.pptx_media_sync.v1"
TRIAD_FACT_GRAPH_SCHEMA = "triad.fact_graph.v1"
TRIAD_SCENE_GRAPH_SCHEMA = "triad.scene_graph.v1"
TRIAD_RUN_RECEIPT_SCHEMA = "triad.run_receipt.v1"
TRIAD_CLEANROOM_SIGNOFF_SCHEMA = "triad.cleanroom_signoff.v1"
TRIAD_METRIC_ONTOLOGY_SCHEMA = "triad.metric_ontology.v1"
TRIAD_CLI_CAPABILITIES_SCHEMA = "triad.cli_capabilities.v1"

SUPPORTED_EVIDENCE_BUNDLE_SCHEMAS: Tuple[str, ...] = (
    "gewu.evidence_bundle.v1.0",
    "gewu.evidence_bundle.v1.1",
    "gewu.evidence_bundle.v2.0",
)
SUPPORTED_COMPILE_MANIFEST_SCHEMAS: Tuple[str, ...] = (
    "wenshu.compile_manifest.v1.0",
    "wenshu.compile_manifest.v2.0",
)
FIDELITY_CERTIFICATE_SCHEMA = "danqing.fidelity_certificate.v1.0"
SHIP_GATE_SCHEMA = "wenshu.ship_gate.v1.0"

CANVAS_HIT_ARRAY_KEYS: Tuple[str, ...] = (
    "label_omission_hits",
    "raster_bypass_hits",
    "stat_graphics_hits",
    "quiver_hits",
    "panel_order_hits",
    "semantic_polarity_hits",
    "render_probe_hits",
    "anti_toy_hits",
    "colorbar_truncation_hits",
    "aspect_ratio_hits",
)

TIER1_HARD_BLOCK = "TIER1_HARD_BLOCK_PROVEN"
TIER2_CONTEXTUAL = "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT"
TIER3_EXEMPTED = "TIER3_VERIFIED_EXEMPTION"
VALID_EVIDENCE_TIERS = frozenset({TIER1_HARD_BLOCK, TIER2_CONTEXTUAL, TIER3_EXEMPTED})

VALID_PRODUCERS = frozenset({"gewu", "danqing", "wenshu"})
VALID_SEVERITIES = frozenset({"CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"})
VALID_ANCHOR_TYPES = frozenset({"text_tail_anchor", "visual_pixel_anchor", "bib_claim_anchor"})
VALID_ATTESTATION_STATUSES = frozenset({"VERIFIED_CLEAN", "DEFECT_FOUND", "NOT_APPLICABLE_WITH_REASON"})

VALID_SIGNIFICANCE_CALLS = frozenset({
    "SIGNIFICANT_BH_005",
    "SUGGESTIVE_BH_010",
    "NS",
    "DESCRIPTIVE",
    "DESCRIPTIVE_CAVEAT",
    "EXPLORATORY_NOMINAL",
    "MANDATORY_NULL",
    "NULL_VERIFIED",
    "PH_VIOLATED_RMST",
    "NOT_EVALUABLE",
})

NON_SIG_SIGNIFICANCE_CALLS = frozenset({
    "NS",
    "NULL_VERIFIED",
    "MANDATORY_NULL",
    "DESCRIPTIVE_CAVEAT",
    "PH_VIOLATED_RMST",
    "NOT_EVALUABLE",
})

_FORENSIC_SEATS = frozenset({f"V{i}" for i in range(1, 11)})
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

SYMMETRIC_433_SEAT_PLUGIN: Dict[str, str] = {
    "V1": "gewu",
    "V2": "gewu",
    "V3": "gewu",
    "V4": "gewu",
    "V5": "danqing",
    "V6": "danqing",
    "V7": "danqing",
    "V8": "wenshu",
    "V9": "wenshu",
    "V10": "wenshu",
}

TIER2_CONTEXTUAL_RULES = frozenset({
    "FILLNA_FALSE_ON_CONTROL_MASK",
    "POST_SELECTION_FILTER_BEFORE_BH",
    "RAW_P_RESCUES_FAILED_FDR",
    "OBSERVATIONAL_CAUSAL_OVERCLAIM",
    "TRANS_LIGAND_SAME_CELL_MISINTERPRETATION",
    "CROSS_FILE_VERSION_DRIFT",
    "HARDCODED_STAT_LITERAL",
    "HARDCODED_STAT_LITERAL_IN_PLOT",
    "ZERO_SAMPLE_CATEGORY_KEY_MISMATCH",
    "POLARITY_CONFLICT_FREE_TEXT",
    "NOTES_POLARITY_AMBIGUOUS",
    "POSSIBLE_DATA_LEAKAGE_CONTEXTUAL",
})

EMPTY_LINE_SHA8 = hashlib.sha256(b"").hexdigest()[:8]  # "e3b0c442"
_HEX_FP_RE = re.compile(r"^[0-9a-f]{12,64}$", re.IGNORECASE)
_UUID_FP_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
_PLACEHOLDER_FP_TOKENS = frozenset({
    "todo", "tbd", "none", "null", "na", "n/a", "test", "reviewer", "placeholder", "unknown", "self", "xxx",
})


class ContractViolationError(ValueError):
    """Raised when a cross-plugin payload or CLI capability violates Triad v4/v5 invariants."""


def utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def canonical_payload_sha256(payload: Mapping[str, Any], exclude_key: str = "") -> str:
    excluded = {exclude_key} if exclude_key else set()
    clone = {k: v for k, v in payload.items() if k not in excluded}
    encoded = json.dumps(clone, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: str | Path) -> str:
    p = Path(path).expanduser().resolve()
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            blk = fh.read(65536)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def line_sha8(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()[:8]


def normalize_rel_path(path: str | Path, project_root: Optional[str | Path] = None) -> str:
    """Normalize a file path to a canonical POSIX relative path for strict file-scoped matching."""
    raw = str(path or "").strip().replace("\\", "/")
    if not raw:
        return ""
    p = Path(raw)
    if project_root is not None and p.is_absolute():
        try:
            root_r = Path(project_root).expanduser().resolve()
            rel = p.resolve().relative_to(root_r).as_posix()
            return rel.lstrip("./")
        except (OSError, ValueError):
            pass
    norm = p.as_posix()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/") if not p.is_absolute() else norm


def is_valid_hex_reviewer_fp(rfp: str) -> bool:
    s = str(rfp or "").strip()
    if not s:
        return False
    return bool(_HEX_FP_RE.match(s) or _UUID_FP_RE.match(s))


def is_placeholder_reviewer_fp(rfp: str) -> bool:
    s = str(rfp or "").strip().lower()
    return (not s) or (s in _PLACEHOLDER_FP_TOKENS) or len(s) < 6


def is_compatible_contract_version(ver: str) -> bool:
    """Return True if `ver` is a supported Triad wire contract version (4.x, 5.x, or 6.x)."""
    s = str(ver or "").strip()
    if not s:
        return False
    parts = s.split(".")
    if not parts or not parts[0].isdigit():
        return False
    return int(parts[0]) in (4, 5, 6)


def normalize_severity(raw: Any) -> str:
    sv = str(raw or "MEDIUM").strip().upper()
    if sv in {"ERROR", "FATAL", "BLOCK", "BLOCKER", "FAIL"}:
        return "CRITICAL"
    if sv in {"WARN", "WARNING"}:
        return "HIGH"
    if sv in VALID_SEVERITIES:
        return sv
    return "MEDIUM"


def infer_layer(rule_code: str, file_line: str = "") -> str:
    rc = (rule_code or "").upper()
    fl = (file_line or "").lower()
    if any(k in rc for k in ("SLIDE", "PPTX", "SYNC", "MARGIN", "ROI")) or fl.endswith(".pptx"):
        return "L5_SLIDES_SYNC"
    if any(k in rc for k in ("NOTES", "BIB", "CITATION", "JARGON", "META_PROSE", "ACRONYM", "GLOSSARY", "CAUSAL", "MULTIPLICITY", "BOILERPLATE", "HERO_METRIC", "REBUTTAL", "FACT_")):
        return "L4_NOTES_TEXT"
    if any(k in rc for k in ("ARROW", "COLORBAR", "CVD", "HATCH", "LEGEND", "MARKER", "PALETTE", "FONT", "CLIP", "SAVEFIG", "PLOT", "BLANK_DATA", "SCALEBAR", "HARDCODED_STAT", "LABEL_ENTITY", "TAXONOMY", "PANEL_ALIGN", "COLLISION", "APCA", "YLABEL", "SPINE", "UNPLOTTED", "SCENE_GRAPH")) or fl.endswith((".svg", ".png", ".pdf")):
        return "L3_FIGURES"
    if any(k in rc for k in ("TABLE", "FDR", "BH_", "STANDARD_ERROR", "LEDGER", "TOLERANCE", "VERDICT_COUNT", "VARIANCE", "RECEIPT")) or fl.endswith((".tsv", ".csv")):
        return "L2_TABLES_LEDGER"
    if any(k in rc for k in ("BUNDLE", "SEAL", "LEGACY", "FROZEN", "DAG", "SHA", "PRIVACY", "BYPASS", "CONTRACT", "SHIP_GATE", "CAPABILITY", "CLEANROOM", "SIGNOFF")):
        return "GOVERNANCE"
    return "L1_CODE_STATS"


def classify_evidence_tier(rule_code: str, *, explicit_tier: str = "", exempted: bool = False) -> str:
    if exempted:
        return TIER3_EXEMPTED
    if explicit_tier in VALID_EVIDENCE_TIERS:
        return explicit_tier
    if (rule_code or "").strip().upper() in TIER2_CONTEXTUAL_RULES:
        return TIER2_CONTEXTUAL
    return TIER1_HARD_BLOCK


def _require_str(obj: Mapping[str, Any], key: str, ctx: str) -> str:
    if key not in obj or not isinstance(obj[key], str):
        raise ContractViolationError(f"{ctx}.{key}: expected str, got {type(obj.get(key)).__name__}")
    return obj[key]


def _require_bool(obj: Mapping[str, Any], key: str, ctx: str) -> bool:
    if key not in obj or not isinstance(obj[key], bool):
        raise ContractViolationError(f"{ctx}.{key}: expected bool, got {type(obj.get(key)).__name__}")
    return obj[key]


def _require_int(obj: Mapping[str, Any], key: str, ctx: str) -> int:
    val = obj.get(key)
    if key not in obj or isinstance(val, bool) or not isinstance(val, int):
        raise ContractViolationError(f"{ctx}.{key}: expected int, got {type(val).__name__}")
    return val


def _require_list(obj: Mapping[str, Any], key: str, ctx: str) -> List[Any]:
    val = obj.get(key)
    if key not in obj or not isinstance(val, list):
        raise ContractViolationError(f"{ctx}.{key}: expected list, got {type(val).__name__}")
    return val


def _require_dict(obj: Mapping[str, Any], key: str, ctx: str) -> Dict[str, Any]:
    val = obj.get(key)
    if key not in obj or not isinstance(val, dict):
        raise ContractViolationError(f"{ctx}.{key}: expected dict, got {type(val).__name__}")
    return val


@dataclass(frozen=True)
class TriadEnvelopeV1:
    schema_version: str
    producer: str
    producer_version: str
    contract_version: str
    command: str
    ok: bool
    status: str
    exit_reason: str
    generated_at_utc: str
    payload: Dict[str, Any]
    findings: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    spec_sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "schema_version": self.schema_version,
            "producer": self.producer,
            "producer_version": self.producer_version,
            "contract_version": self.contract_version,
            "command": self.command,
            "ok": self.ok,
            "status": self.status,
            "exit_reason": self.exit_reason,
            "generated_at_utc": self.generated_at_utc,
            "payload": self.payload,
            "findings": self.findings,
            "errors": self.errors,
        }
        if self.spec_sha256:
            out["spec_sha256"] = self.spec_sha256
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TriadEnvelopeV1":
        if not isinstance(raw, Mapping):
            raise ContractViolationError("triad.envelope: expected object")
        sv = _require_str(raw, "schema_version", "envelope")
        if sv not in SUPPORTED_ENVELOPE_SCHEMAS:
            raise ContractViolationError(
                f"envelope.schema_version: expected one of {SUPPORTED_ENVELOPE_SCHEMAS!r}, got {sv!r}"
            )
        producer = _require_str(raw, "producer", "envelope")
        if producer not in VALID_PRODUCERS:
            raise ContractViolationError(f"envelope.producer: invalid producer {producer!r}")
        cv = _require_str(raw, "contract_version", "envelope")
        if not is_compatible_contract_version(cv):
            raise ContractViolationError(
                f"envelope.contract_version: unsupported {cv!r} (supported: {SUPPORTED_CONTRACT_VERSIONS!r})"
            )
        return cls(
            schema_version=sv,
            producer=producer,
            producer_version=_require_str(raw, "producer_version", "envelope"),
            contract_version=cv,
            command=_require_str(raw, "command", "envelope"),
            ok=_require_bool(raw, "ok", "envelope"),
            status=_require_str(raw, "status", "envelope"),
            exit_reason=_require_str(raw, "exit_reason", "envelope"),
            generated_at_utc=_require_str(raw, "generated_at_utc", "envelope"),
            payload=_require_dict(raw, "payload", "envelope"),
            findings=_require_list(raw, "findings", "envelope"),
            errors=[str(e) for e in _require_list(raw, "errors", "envelope")],
            spec_sha256=str(raw.get("spec_sha256") or ""),
        )


TriadEnvelopeV2 = TriadEnvelopeV1


@dataclass(frozen=True)
class FidelityCertificateV1:
    schema_version: str
    certificate_sha256: str
    all_gates_passed: bool
    outputs: List[Dict[str, Any]]
    inputs: List[Dict[str, Any]]
    modality: str = ""

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, verify_signature: bool = True) -> "FidelityCertificateV1":
        if not isinstance(raw, Mapping):
            raise ContractViolationError("fidelity_certificate: expected object")
        sv = _require_str(raw, "schema_version", "cert")
        if sv != FIDELITY_CERTIFICATE_SCHEMA:
            raise ContractViolationError(f"cert.schema_version: expected {FIDELITY_CERTIFICATE_SCHEMA!r}, got {sv!r}")
        cert_sha = _require_str(raw, "certificate_sha256", "cert").strip().lower()
        if not cert_sha:
            raise ContractViolationError("cert.certificate_sha256: empty signature")
        if verify_signature:
            calc = canonical_payload_sha256(raw, "certificate_sha256")
            if calc != cert_sha:
                raise ContractViolationError(
                    f"cert.certificate_sha256 mismatch: expected {cert_sha[:12]}, computed {calc[:12]}"
                )
        outputs = _require_list(raw, "outputs", "cert")
        inputs = raw.get("inputs") if isinstance(raw.get("inputs"), list) else []
        for idx, out_it in enumerate(outputs):
            if not isinstance(out_it, Mapping) or not isinstance(out_it.get("sha256"), str):
                raise ContractViolationError(f"cert.outputs[{idx}].sha256: expected str")
        return cls(
            schema_version=sv,
            certificate_sha256=cert_sha,
            all_gates_passed=_require_bool(raw, "all_gates_passed", "cert"),
            outputs=list(outputs),
            inputs=list(inputs),
            modality=str(raw.get("modality") or ""),
        )


@dataclass(frozen=True)
class CanvasManifestV2:
    output_sha256: str
    manifest_sha256: str
    strict_passed: bool
    canvas_strings: List[str]
    hit_arrays: Dict[str, List[Any]]
    typography_mode: str = ""
    target_width_in: Optional[float] = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CanvasManifestV2":
        if not isinstance(raw, Mapping):
            raise ContractViolationError("canvas_manifest: expected object")
        out_sha = str(raw.get("output_sha256") or "").strip().lower()
        man_sha = str(raw.get("manifest_sha256") or "").strip().lower()
        if "strict_passed" in raw:
            strict_ok = raw.get("strict_passed") is True
        elif "passed" in raw:
            strict_ok = raw.get("passed") is True
        else:
            strict_ok = False
        c_strs_raw = raw.get("canvas_strings")
        if c_strs_raw is None:
            c_strs_raw = raw.get("text_strings")
        if c_strs_raw is None:
            c_strs: List[str] = []
        elif isinstance(c_strs_raw, list):
            c_strs = [str(x) for x in c_strs_raw if isinstance(x, (str, int, float))]
        else:
            raise ContractViolationError(f"canvas_manifest.canvas_strings: expected list, got {type(c_strs_raw).__name__}")
        hit_map: Dict[str, List[Any]] = {}
        for hk in CANVAS_HIT_ARRAY_KEYS:
            hv = raw.get(hk)
            if hv is None:
                hit_map[hk] = []
            elif isinstance(hv, list):
                hit_map[hk] = list(hv)
            else:
                raise ContractViolationError(f"canvas_manifest.{hk}: expected list, got {type(hv).__name__}")
        tw_val: Optional[float] = None
        if raw.get("target_width_in") is not None:
            tw_raw = raw["target_width_in"]
            if isinstance(tw_raw, bool) or not isinstance(tw_raw, (int, float)):
                raise ContractViolationError(f"canvas_manifest.target_width_in: expected number, got {type(tw_raw).__name__}")
            tw_val = float(tw_raw)
        return cls(
            output_sha256=out_sha,
            manifest_sha256=man_sha,
            strict_passed=strict_ok,
            canvas_strings=c_strs,
            hit_arrays=hit_map,
            typography_mode=str(raw.get("typography_mode") or ""),
            target_width_in=tw_val,
        )


@dataclass(frozen=True)
class PptxMediaSyncV1:
    status: str
    passed: bool
    plate_embedded_widths: Dict[str, float]
    findings: List[Dict[str, Any]]
    slide_count: int = 0
    media_count: int = 0

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PptxMediaSyncV1":
        if not isinstance(raw, Mapping):
            raise ContractViolationError("pptx_media_sync: expected object")
        status = _require_str(raw, "status", "pptx_media_sync")
        status_up = status.strip().upper()
        fail_statuses = {"SLIDES-OUT-OF-SYNC", "PPTX-MEDIA-OUT-OF-SYNC", "PPTX-NOT-FOUND", "SYNC-REJECTED", "REJECTED", "FAILED"}
        if status_up in fail_statuses:
            passed = False
        elif isinstance(raw.get("passed"), bool):
            passed = bool(raw["passed"])
        else:
            passed = status_up in {"SLIDES-SYNCED", "PPTX-MEDIA-SYNCED"}
        pew_raw = raw.get("plate_embedded_widths") or {}
        if not isinstance(pew_raw, Mapping):
            raise ContractViolationError(
                f"pptx_media_sync.plate_embedded_widths: expected dict, got {type(pew_raw).__name__}"
            )
        pew: Dict[str, float] = {}
        for k, v in pew_raw.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                pew[str(k)] = float(v)
            elif isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
                pew[str(k)] = float(min(v))
            else:
                raise ContractViolationError(
                    f"pptx_media_sync.plate_embedded_widths[{k!r}]: expected float or list[float], got {type(v).__name__}"
                )
        findings = raw.get("findings") or []
        if not isinstance(findings, list):
            raise ContractViolationError("pptx_media_sync.findings: expected list")
        return cls(
            status=status,
            passed=passed,
            plate_embedded_widths=pew,
            findings=list(findings),
            slide_count=int(raw.get("slide_count") or 0),
            media_count=int(raw.get("media_count") or 0),
        )


@dataclass(frozen=True)
class ShipGateV1:
    schema_version: str
    passed: bool
    stages_all_passed: bool
    release_seal_eligible: bool
    critical_count: int
    high_count: int
    report_sha256: str

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ShipGateV1":
        sv = _require_str(raw, "schema_version", "ship_gate")
        if sv != SHIP_GATE_SCHEMA:
            raise ContractViolationError(f"ship_gate.schema_version: expected {SHIP_GATE_SCHEMA!r}, got {sv!r}")
        passed = _require_bool(raw, "passed", "ship_gate")
        stages_ok = raw["stages_all_passed"] if isinstance(raw.get("stages_all_passed"), bool) else passed
        seal_ok = raw["release_seal_eligible"] if isinstance(raw.get("release_seal_eligible"), bool) else (passed and stages_ok)
        rep_sha = _require_str(raw, "report_sha256", "ship_gate").strip().lower()
        if not rep_sha:
            raise ContractViolationError("ship_gate.report_sha256: empty signature")
        return cls(
            schema_version=sv,
            passed=passed,
            stages_all_passed=stages_ok,
            release_seal_eligible=seal_ok,
            critical_count=_require_int(raw, "critical_count", "ship_gate"),
            high_count=_require_int(raw, "high_count", "ship_gate"),
            report_sha256=rep_sha,
        )


def build_envelope(
    *,
    producer: str,
    producer_version: str,
    command: str,
    ok: bool,
    status: str,
    exit_reason: str = "",
    payload: Optional[Dict[str, Any]] = None,
    findings: Optional[Sequence[Dict[str, Any]]] = None,
    errors: Optional[Sequence[str]] = None,
    schema_version: str = TRIAD_ENVELOPE_SCHEMA,
    contract_version: str = CONTRACT_VERSION,
) -> Dict[str, Any]:
    if producer not in VALID_PRODUCERS:
        raise ContractViolationError(f"Unsupported producer: {producer!r}")
    if schema_version not in SUPPORTED_ENVELOPE_SCHEMAS:
        raise ContractViolationError(f"Unsupported envelope schema: {schema_version!r}")
    env = TriadEnvelopeV1(
        schema_version=schema_version,
        producer=producer,
        producer_version=str(producer_version),
        contract_version=str(contract_version),
        command=str(command),
        ok=bool(ok),
        status=str(status),
        exit_reason=str(exit_reason or ("OK" if ok else status)),
        generated_at_utc=utc_now_iso(),
        payload=dict(payload or {}),
        findings=list(findings or []),
        errors=[str(e) for e in (errors or [])],
        spec_sha256=SPEC_SHA256,
    )
    return env.to_dict()


def write_contract_out(path: str | Path, envelope: Mapping[str, Any]) -> Dict[str, Any]:
    validated = TriadEnvelopeV1.from_dict(envelope)
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(validated.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(p)
    return validated.to_dict()


def contract_version_payload(plugin: str, version: str, supported_schemas: Sequence[str]) -> Dict[str, Any]:
    return {
        "plugin": plugin,
        "version": str(version),
        "contract_version": CONTRACT_VERSION,
        "contract_major": CONTRACT_MAJOR,
        "supported_contract_versions": list(SUPPORTED_CONTRACT_VERSIONS),
        "spec_sha256": SPEC_SHA256,
        "supported_schemas": list(supported_schemas),
        "supported_evidence_bundle_schemas": list(SUPPORTED_EVIDENCE_BUNDLE_SCHEMAS),
        "supported_compile_manifest_schemas": list(SUPPORTED_COMPILE_MANIFEST_SCHEMAS),
        "canvas_hit_array_keys": list(CANVAS_HIT_ARRAY_KEYS),
    }


def _collect_argparse_flags(parser: Any) -> List[str]:
    flags: set[str] = set()
    for action in getattr(parser, "_actions", ()):
        for opt in getattr(action, "option_strings", ()):
            flags.add(str(opt))
    return sorted(flags)


def build_capabilities_payload(
    plugin: str,
    version: str,
    parser: Any,
    supported_schemas: Sequence[str],
) -> Dict[str, Any]:
    """Dynamically introspect a real argparse.ArgumentParser to emit CLI capabilities JSON."""
    subcommands: Dict[str, Dict[str, Any]] = {}
    for action in getattr(parser, "_actions", ()):
        choices = getattr(action, "choices", None)
        if isinstance(choices, dict) and action.__class__.__name__ == "_SubParsersAction":
            for cmd_name, sub_p in sorted(choices.items()):
                subcommands[str(cmd_name)] = {
                    "flags": _collect_argparse_flags(sub_p),
                    "help": str(getattr(sub_p, "description", "") or ""),
                }
    return {
        "schema_version": TRIAD_CLI_CAPABILITIES_SCHEMA,
        "plugin": plugin,
        "version": str(version),
        "contract_version": CONTRACT_VERSION,
        "contract_major": CONTRACT_MAJOR,
        "supported_contract_versions": list(SUPPORTED_CONTRACT_VERSIONS),
        "spec_sha256": SPEC_SHA256,
        "top_level_flags": _collect_argparse_flags(parser),
        "supported_schemas": list(supported_schemas),
        "subcommands": subcommands,
    }


def resolve_plugin_bin(plugin: str, explicit_bin: Optional[str] = None) -> Optional[Path]:
    """Declarative CLI Locator (ZERO cross-plugin Python import, ZERO caller sys.executable)."""
    pl = plugin.strip().lower()
    if pl not in VALID_PRODUCERS:
        raise ContractViolationError(f"Unknown Triad plugin: {plugin!r}")
    if explicit_bin:
        cand_exp = Path(explicit_bin).expanduser()
        return cand_exp.resolve() if (cand_exp.is_file() and os.access(cand_exp, os.X_OK)) else None
    env_val = os.environ.get(f"TRIAD_{pl.upper()}_BIN", "").strip()
    if env_val:
        cand_env = Path(env_val).expanduser()
        return cand_env.resolve() if (cand_env.is_file() and os.access(cand_env, os.X_OK)) else None
    cands: List[Path] = [Path.home() / ".local" / "bin" / pl]
    if pl == "danqing":
        cands.append(Path.home() / "miniforge3" / "envs" / "danqing" / "bin" / "danqing")
    else:
        cands.append(Path.home() / ".gemini" / "config" / "plugins" / pl / ".venv" / "bin" / pl)
    which_hit = shutil.which(pl)
    if which_hit:
        cands.append(Path(which_hit))
    for cand in cands:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    return None


def load_cli_capabilities_spec(search_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """Dynamically load `cli_capabilities.v1.json` from the nearest repo `schemas/` or `spec/` dir."""
    cands: List[Path] = []
    if search_dir is not None:
        sd = Path(search_dir).expanduser().resolve()
        cands.extend([sd / "cli_capabilities.v1.json", sd / "schemas" / "cli_capabilities.v1.json"])
    here = Path(__file__).resolve().parent
    for anc in (here, here.parent, here.parent.parent):
        cands.append(anc / "cli_capabilities.v1.json")
        cands.append(anc / "schemas" / "cli_capabilities.v1.json")
    for cp in cands:
        if cp.is_file():
            data = json.loads(cp.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("schema_version") == TRIAD_CLI_CAPABILITIES_SCHEMA:
                return data
    return {}


def probe_plugin_contract(
    plugin: str,
    *,
    explicit_bin: Optional[str] = None,
    min_contract_major: int = MIN_COMPAT_CONTRACT_MAJOR,
    require_spec_sha_parity: bool = False,
    timeout_s: int = 10,
) -> Dict[str, Any]:
    bin_p = resolve_plugin_bin(plugin, explicit_bin=explicit_bin)
    if bin_p is None:
        return {
            "ok": False,
            "plugin": plugin,
            "bin": "",
            "error": f"CONTRACT_LOCATOR_NOT_FOUND: could not locate executable for '{plugin}' (set TRIAD_{plugin.upper()}_BIN).",
        }
    try:
        proc = subprocess.run(
            [str(bin_p), "--contract-version"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "plugin": plugin, "bin": str(bin_p), "error": f"CONTRACT_HANDSHAKE_FAILED: {exc}"}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "ok": False,
            "plugin": plugin,
            "bin": str(bin_p),
            "error": f"CONTRACT_HANDSHAKE_EXIT_{proc.returncode}: {(proc.stderr or proc.stdout).strip()[:300]}",
        }
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {"ok": False, "plugin": plugin, "bin": str(bin_p), "error": f"CONTRACT_HANDSHAKE_BAD_JSON: {exc}"}
    c_major = data.get("contract_major")
    rem_sha = str(data.get("spec_sha256") or "")
    major_ok = isinstance(c_major, int) and c_major in (4, 5, 6) and c_major >= min_contract_major
    sha_mismatch = (
        require_spec_sha_parity
        and c_major in (5, 6)
        and bool(re.fullmatch(r"[0-9a-f]{64}", SPEC_SHA256))
        and (
            not rem_sha
            or not bool(re.fullmatch(r"[0-9a-f]{64}", rem_sha))
            or rem_sha != SPEC_SHA256
        )
    )
    ok = major_ok and not sha_mismatch
    if not major_ok:
        err_msg = f"CONTRACT_MAJOR_INCOMPATIBLE: got {c_major!r}, need in (4, 5, 6) and >= {min_contract_major}"
    elif sha_mismatch:
        if not rem_sha or not re.fullmatch(r"[0-9a-f]{64}", rem_sha):
            err_msg = f"CONTRACT_SPEC_SHA_MISSING_OR_INVALID: remote={rem_sha!r}"
        else:
            err_msg = f"CONTRACT_SPEC_SHA_MISMATCH: remote={rem_sha[:12]} local={SPEC_SHA256[:12]}"
    else:
        err_msg = ""
    return {
        "ok": ok,
        "plugin": plugin,
        "bin": str(bin_p),
        "version": str(data.get("version") or ""),
        "contract_version": str(data.get("contract_version") or ""),
        "contract_major": c_major,
        "supported_contract_versions": list(data.get("supported_contract_versions") or []),
        "spec_sha256": rem_sha,
        "supported_schemas": list(data.get("supported_schemas") or []),
        "error": err_msg,
    }


def probe_plugin_capabilities(
    plugin: str,
    *,
    explicit_bin: Optional[str] = None,
    timeout_s: int = 10,
) -> Dict[str, Any]:
    """Invoke `<plugin> --capabilities-json` and return its live registered CLI capability table."""
    bin_p = resolve_plugin_bin(plugin, explicit_bin=explicit_bin)
    if bin_p is None:
        return {
            "ok": False,
            "plugin": plugin,
            "bin": "",
            "subcommands": {},
            "error": f"UNDECLARED_CLI_CAPABILITY: could not locate executable for '{plugin}'",
        }
    try:
        proc = subprocess.run(
            [str(bin_p), "--capabilities-json"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "ok": False,
            "plugin": plugin,
            "bin": str(bin_p),
            "subcommands": {},
            "error": f"UNDECLARED_CLI_CAPABILITY: subprocess failure probing '{plugin}': {exc}",
        }
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "ok": False,
            "plugin": plugin,
            "bin": str(bin_p),
            "subcommands": {},
            "error": (
                f"UNDECLARED_CLI_CAPABILITY: '{plugin} --capabilities-json' exited {proc.returncode}: "
                f"{(proc.stderr or proc.stdout).strip()[:240]}"
            ),
        }
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "plugin": plugin,
            "bin": str(bin_p),
            "subcommands": {},
            "error": f"UNDECLARED_CLI_CAPABILITY: invalid JSON from '{plugin} --capabilities-json': {exc}",
        }
    if not isinstance(data, dict) or not isinstance(data.get("subcommands"), dict):
        return {
            "ok": False,
            "plugin": plugin,
            "bin": str(bin_p),
            "subcommands": {},
            "error": f"UNDECLARED_CLI_CAPABILITY: '{plugin} --capabilities-json' missing 'subcommands' dict",
        }
    return {
        "ok": True,
        "plugin": str(data.get("plugin") or plugin),
        "bin": str(bin_p),
        "version": str(data.get("version") or ""),
        "contract_version": str(data.get("contract_version") or ""),
        "supported_contract_versions": list(data.get("supported_contract_versions") or []),
        "spec_sha256": str(data.get("spec_sha256") or ""),
        "top_level_flags": list(data.get("top_level_flags") or []),
        "subcommands": dict(data["subcommands"]),
        "error": "",
    }


def assert_cli_capability(
    plugin: str,
    subcommand: str,
    required_flags: Sequence[str] = (),
    *,
    explicit_bin: Optional[str] = None,
    capabilities_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    timeout_s: int = 10,
) -> Dict[str, Any]:
    """Fail-closed check ensuring `<plugin> <subcommand> [required_flags]` truly exists."""
    cache_key = f"{plugin}:{explicit_bin or ''}"
    caps: Optional[Dict[str, Any]] = None
    if capabilities_cache is not None and cache_key in capabilities_cache:
        caps = capabilities_cache[cache_key]
    else:
        caps = probe_plugin_capabilities(plugin, explicit_bin=explicit_bin, timeout_s=timeout_s)
        if capabilities_cache is not None:
            capabilities_cache[cache_key] = caps
    if not caps.get("ok"):
        raise ContractViolationError(str(caps.get("error") or f"UNDECLARED_CLI_CAPABILITY: {plugin}:{subcommand}"))
    sub_map = caps.get("subcommands") or {}
    if subcommand not in sub_map:
        raise ContractViolationError(
            f"UNDECLARED_CLI_CAPABILITY: {plugin}:{subcommand} is not registered in live CLI capabilities "
            f"(available: {sorted(sub_map.keys())})"
        )
    sub_info = sub_map[subcommand] or {}
    avail_flags = set(str(f) for f in (sub_info.get("flags") or []))
    missing_flags = [str(fl) for fl in required_flags if str(fl) not in avail_flags]
    if missing_flags:
        raise ContractViolationError(
            f"UNDECLARED_CLI_CAPABILITY: {plugin}:{subcommand} missing required flag(s) {missing_flags}"
        )
    return {"ok": True, "plugin": plugin, "subcommand": subcommand, "missing_flags": []}


def invoke_plugin_cli(
    plugin: str,
    args: Sequence[str],
    *,
    explicit_bin: Optional[str] = None,
    timeout_s: int = 120,
    require_contract_handshake: bool = False,
) -> Tuple[int, Optional[Dict[str, Any]], str, str]:
    """Execute another Triad plugin exclusively over its isolated CLI subprocess."""
    bin_p = resolve_plugin_bin(plugin, explicit_bin=explicit_bin)
    if bin_p is None:
        return 127, None, "", f"CONTRACT_LOCATOR_NOT_FOUND: {plugin}"
    if require_contract_handshake:
        hs = probe_plugin_contract(plugin, explicit_bin=str(bin_p))
        if not hs.get("ok"):
            return 126, None, "", str(hs.get("error") or "CONTRACT_HANDSHAKE_FAILED")
    try:
        proc = subprocess.run(
            [str(bin_p), *args],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 125, None, "", f"SUBPROCESS_CONTRACT_FAILURE: {exc}"
    parsed: Optional[Dict[str, Any]] = None
    if proc.stdout.strip():
        try:
            obj = json.loads(proc.stdout)
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = None
    return proc.returncode, parsed, proc.stdout, proc.stderr


def validate_exemptions_5tuple(
    project_root: str | Path,
) -> Tuple[Dict[Tuple[str, str, str, str, str], Dict[str, Any]], List[Dict[str, Any]]]:
    """Validate strict 5-tuple scoped exemptions:
    `(rule_code, rel_path, line_sha8, non_empty_guard, decision_ref)`.

    Rejects vacuous empty-line hash `e3b0c442`, missing `file` scope, missing/empty
    `non_empty_guard`, missing `decision_ref`, and placeholder `reviewer_fp`.
    """
    p = Path(project_root).expanduser().resolve() / "00_governance" / "EXEMPTIONS.json"
    if not p.is_file():
        return {}, []
    raw = json.loads(p.read_text(encoding="utf-8"))
    entries = raw.get("exemptions") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ContractViolationError("EXEMPTIONS.json: expected list under 'exemptions'")
    idx5: Dict[Tuple[str, str, str, str, str], Dict[str, Any]] = {}
    warnings: List[Dict[str, Any]] = []
    for pos, item in enumerate(entries):
        if not isinstance(item, dict):
            continue
        rule = str(item.get("rule_code") or "").strip().upper()
        lsha = str(item.get("line_sha8") or "").strip().lower()
        ref = str(item.get("decision_id") or item.get("decision_ref") or item.get("ref") or "").strip()
        rfp = str(item.get("reviewer_fp") or "").strip()
        raw_file = str(item.get("file") or item.get("rel_path") or "").strip()
        norm_file = normalize_rel_path(raw_file, project_root)
        # Backward-compat: derive non_empty_guard from line_text/reason/non_empty_guard if present
        guard_tok = str(
            item.get("non_empty_guard")
            if item.get("non_empty_guard") is not None
            else (item.get("line_text") or item.get("reason") or "")
        ).strip()
        if not (rule and len(lsha) == 8 and ref and rfp):
            continue
        if lsha == EMPTY_LINE_SHA8:
            warnings.append(
                {
                    "rule": "EXEMPTION_EMPTY_LINE_HASH_INVALID",
                    "severity": "HIGH",
                    "evidence_tier": TIER1_HARD_BLOCK,
                    "file": norm_file or "00_governance/EXEMPTIONS.json",
                    "line": int(item.get("line") or 1),
                    "exemption_index": pos,
                    "decision_id": ref,
                    "detail": (
                        f"Exemption '{ref}' for rule '{rule}' uses vacuous empty-line hash "
                        f"'{EMPTY_LINE_SHA8}' (SHA-256 of empty string); rejected."
                    ),
                }
            )
            continue
        if not guard_tok:
            warnings.append(
                {
                    "rule": "EXEMPTION_EMPTY_GUARD_INVALID",
                    "severity": "HIGH",
                    "evidence_tier": TIER1_HARD_BLOCK,
                    "file": norm_file or "00_governance/EXEMPTIONS.json",
                    "line": int(item.get("line") or 1),
                    "exemption_index": pos,
                    "decision_id": ref,
                    "detail": f"Exemption '{ref}' for rule '{rule}' has empty non_empty_guard; rejected.",
                }
            )
            continue
        if not norm_file:
            warnings.append(
                {
                    "rule": "EXEMPTION_MISSING_FILE_SCOPE",
                    "severity": "HIGH",
                    "evidence_tier": TIER1_HARD_BLOCK,
                    "file": "00_governance/EXEMPTIONS.json",
                    "line": int(item.get("line") or 1),
                    "exemption_index": pos,
                    "decision_id": ref,
                    "detail": (
                        f"Exemption '{ref}' for rule '{rule}' (line_sha8={lsha}) omits required 'file' "
                        "scope; cross-file wildcard exemptions are forbidden."
                    ),
                }
            )
            continue
        if is_placeholder_reviewer_fp(rfp):
            warnings.append(
                {
                    "rule": "EXEMPTION_PLACEHOLDER_REVIEWER_FP",
                    "severity": "HIGH",
                    "evidence_tier": TIER1_HARD_BLOCK,
                    "file": norm_file,
                    "line": int(item.get("line") or 1),
                    "exemption_index": pos,
                    "decision_id": ref,
                    "detail": f"Exemption '{ref}' uses placeholder reviewer_fp='{rfp}'; rejected.",
                }
            )
            continue
        entry_copy = dict(item)
        entry_copy["normalized_file"] = norm_file
        entry_copy["non_empty_guard"] = guard_tok
        entry_copy["decision_ref"] = ref
        if not is_valid_hex_reviewer_fp(rfp):
            entry_copy["reviewer_fp_warning"] = (
                f"Non-hex reviewer_fp '{rfp}' (expected >=12 hex chars or UUID session fingerprint)"
            )
            warnings.append(
                {
                    "rule": "EXEMPTION_NON_HEX_REVIEWER_FP",
                    "severity": "MEDIUM",
                    "evidence_tier": TIER2_CONTEXTUAL,
                    "file": norm_file,
                    "line": int(item.get("line") or 1),
                    "exemption_index": pos,
                    "decision_id": ref,
                    "detail": (
                        f"Exemption '{ref}' for rule '{rule}' uses non-hex reviewer_fp='{rfp}'; "
                        "prefer >=12 hex/UUID session fingerprint."
                    ),
                }
            )
        idx5[(rule, norm_file, lsha, guard_tok, ref)] = entry_copy
    return idx5, warnings


def validate_exemptions(
    project_root: str | Path,
) -> Tuple[Dict[Tuple[str, str, str], Dict[str, Any]], List[Dict[str, Any]]]:
    """Backward-compatible 3-tuple view `(rule_code, norm_rel_path, line_sha8)` backed by 5-tuple validator."""
    idx5, warnings = validate_exemptions_5tuple(project_root)
    idx3: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for (rule, norm_file, lsha, _guard, _ref), entry in idx5.items():
        idx3[(rule, norm_file, lsha)] = entry
    return idx3, warnings


def load_verified_exemptions(project_root: str | Path) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    idx, _warnings = validate_exemptions(project_root)
    return idx


def load_domain_packs(packs_dir: str | Path, pack_ids: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Any]]:
    pdir = Path(packs_dir).expanduser().resolve()
    if not pdir.is_dir():
        return {}
    wanted = {x.strip().lower() for x in pack_ids} if pack_ids else None
    out: Dict[str, Dict[str, Any]] = {}
    for jf in sorted(pdir.glob("*.json")):
        obj = json.loads(jf.read_text(encoding="utf-8"))
        pid = str(obj.get("pack_id") or jf.stem).strip().lower()
        if wanted is None or pid in wanted:
            out[pid] = obj
    return out


def _make_finding_id(producer: str, rule_code: str, file_line: str, idx: int) -> str:
    raw = f"{producer}|{rule_code}|{file_line}|{idx}".encode("utf-8", errors="replace")
    return f"{producer.upper()}-{hashlib.sha256(raw).hexdigest()[:10]}"


def normalize_finding_item(
    raw: Mapping[str, Any],
    *,
    producer: str,
    idx: int = 0,
    default_file: str = "",
) -> Dict[str, Any]:
    rule_code = str(
        raw.get("rule_code") or raw.get("rule") or raw.get("gate") or raw.get("code") or "UNKNOWN_RULE"
    ).strip()
    severity = normalize_severity(raw.get("severity"))
    f_raw = str(raw.get("file_line") or raw.get("file") or raw.get("table") or raw.get("location") or default_file).strip()
    ln = raw.get("line")
    if ln and f":{ln}" not in f_raw and f":L{ln}" not in f_raw:
        file_line = f"{f_raw}:L{ln}"
    else:
        file_line = f_raw or default_file or "<unknown>"
    summary = str(raw.get("summary") or raw.get("detail") or raw.get("error") or raw.get("message") or rule_code).strip()
    evidence = str(raw.get("evidence_quote") or raw.get("detail") or raw.get("error") or summary).strip()
    falsif = str(raw.get("falsification_test") or f"Re-run {producer} rule '{rule_code}' on {file_line}").strip()
    entity = str(raw.get("entity") or raw.get("claim_id") or raw.get("column") or raw.get("metric") or raw.get("citekey") or "").strip()
    polarity = str(raw.get("polarity") or "DEFECT_OR_CHALLENGE").strip()
    ev_tier = classify_evidence_tier(
        rule_code,
        explicit_tier=str(raw.get("evidence_tier") or ""),
        exempted=bool(raw.get("exemption_ref")),
    )
    meta = {
        k: v
        for k, v in raw.items()
        if k not in {
            "finding_id", "producer", "rule_code", "rule", "gate", "severity",
            "evidence_tier", "file_line", "summary", "evidence_quote",
            "falsification_test", "entity", "polarity", "exemption_ref", "context_card",
        }
        and isinstance(v, (str, int, float, bool, list, dict, type(None)))
    }
    item: Dict[str, Any] = {
        "finding_id": str(raw.get("finding_id") or _make_finding_id(producer, rule_code, file_line, idx)),
        "producer": producer,
        "rule_code": rule_code,
        "severity": severity,
        "evidence_tier": ev_tier,
        "layer": str(raw.get("layer") or infer_layer(rule_code, file_line)),
        "entity": entity,
        "polarity": polarity,
        "file_line": file_line,
        "summary": summary,
        "evidence_quote": evidence,
        "falsification_test": falsif,
        "metadata": meta,
    }
    if raw.get("exemption_ref"):
        item["exemption_ref"] = str(raw["exemption_ref"])
    if isinstance(raw.get("context_card"), dict):
        item["context_card"] = raw["context_card"]
    return item


def build_alert_candidate(
    *,
    producer: str,
    rule_code: str,
    severity: str,
    file_line: str,
    line_text: str,
    summary: str,
    ast_scope: str,
    falsification_question: str,
    target_seat: str = "",
    evidence_tier: str = "",
    exemption_ref: str = "",
    reviewer_fp: str = "",
    context_snippet: str = "",
) -> Dict[str, Any]:
    lsha = line_sha8(line_text)
    tier = classify_evidence_tier(rule_code, explicit_tier=evidence_tier, exempted=bool(exemption_ref))
    cid = f"CAND-{hashlib.sha256(f'{producer}|{rule_code}|{file_line}|{lsha}'.encode('utf-8')).hexdigest()[:10]}"
    return {
        "schema_version": TRIAD_ALERT_CANDIDATE_SCHEMA,
        "candidate_id": cid,
        "producer": producer,
        "rule_code": rule_code,
        "evidence_tier": tier,
        "severity": normalize_severity(severity),
        "file_line": file_line,
        "line_sha8": lsha,
        "summary": summary,
        "ast_scope": ast_scope or "module",
        "context_snippet": context_snippet[:400],
        "falsification_question": falsification_question,
        "target_seat": target_seat,
        "exemption_ref": exemption_ref,
        "reviewer_fp": reviewer_fp,
        "seat_verdict": "VERIFIED_EXEMPTION" if tier == TIER3_EXEMPTED else "PENDING",
    }


def build_triad_findings_envelope(
    *,
    producer: str,
    producer_version: str,
    command: str,
    raw_findings: Sequence[Mapping[str, Any]],
    source_report_path: str = "",
) -> Dict[str, Any]:
    if producer not in VALID_PRODUCERS:
        raise ContractViolationError(f"Unsupported Triad producer: {producer}")
    items = [
        normalize_finding_item(f, producer=producer, idx=i, default_file=source_report_path)
        for i, f in enumerate(raw_findings, 1)
        if isinstance(f, Mapping)
    ]
    sev_counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0, "INFO": 0}
    tier_counts = {TIER1_HARD_BLOCK: 0, TIER2_CONTEXTUAL: 0, TIER3_EXEMPTED: 0}
    for it in items:
        sev_counts[it["severity"]] = sev_counts.get(it["severity"], 0) + 1
        tier_counts[it["evidence_tier"]] = tier_counts.get(it["evidence_tier"], 0) + 1
    return {
        "schema_version": TRIAD_FINDING_SCHEMA,
        "producer": producer,
        "producer_version": str(producer_version),
        "contract_version": CONTRACT_VERSION,
        "spec_sha256": SPEC_SHA256,
        "command": str(command),
        "generated_at_utc": utc_now_iso(),
        "source_report_path": str(source_report_path),
        "total_findings": len(items),
        "severity_counts": sev_counts,
        "tier_counts": tier_counts,
        "findings": items,
    }


def emit_triad_findings(
    out_path: str | Path,
    *,
    producer: str,
    producer_version: str,
    command: str,
    raw_findings: Sequence[Mapping[str, Any]],
    source_report_path: str = "",
) -> Dict[str, Any]:
    env = build_triad_findings_envelope(
        producer=producer,
        producer_version=producer_version,
        command=command,
        raw_findings=raw_findings,
        source_report_path=source_report_path,
    )
    p = Path(out_path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(env, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(p)
    return env


def validate_triad_findings_envelope(obj: Any) -> Tuple[bool, List[str]]:
    errs: List[str] = []
    if not isinstance(obj, dict):
        return False, ["envelope must be a JSON object"]
    if obj.get("schema_version") != TRIAD_FINDING_SCHEMA:
        errs.append(f"schema_version must be '{TRIAD_FINDING_SCHEMA}', got {obj.get('schema_version')!r}")
    if obj.get("producer") not in VALID_PRODUCERS:
        errs.append(f"invalid producer: {obj.get('producer')!r}")
    findings = obj.get("findings")
    if not isinstance(findings, list):
        errs.append("findings must be a list")
        return False, errs
    if obj.get("total_findings") != len(findings):
        errs.append(f"total_findings={obj.get('total_findings')} != len(findings)={len(findings)}")
    for i, it in enumerate(findings):
        if not isinstance(it, dict):
            errs.append(f"findings[{i}] must be a dict")
            continue
        for req in ("finding_id", "producer", "rule_code", "severity", "file_line", "summary", "evidence_quote"):
            if req not in it or str(it.get(req) or "").strip() == "":
                errs.append(f"findings[{i}] missing non-empty '{req}'")
        if it.get("severity") not in VALID_SEVERITIES:
            errs.append(f"findings[{i}] invalid severity {it.get('severity')!r}")
        if "evidence_tier" in it and it["evidence_tier"] not in VALID_EVIDENCE_TIERS:
            errs.append(f"findings[{i}] invalid evidence_tier {it['evidence_tier']!r}")
    return len(errs) == 0, errs


def validate_triad_seat_receipt(obj: Any, *, require_session_isolation: bool = False) -> Tuple[bool, List[str]]:
    """Validate `triad.seat_receipt.v2` and `triad.seat_receipt.v3` receipts."""
    errs: List[str] = []
    if not isinstance(obj, dict):
        return False, ["receipt must be a JSON object"]
    sv = obj.get("schema_version")
    if sv not in (TRIAD_SEAT_RECEIPT_V2_SCHEMA, TRIAD_SEAT_RECEIPT_V3_SCHEMA):
        errs.append(f"schema_version must be v2 or v3, got {sv!r}")
    for req in ("seat_id", "plugin", "chamber", "model_tier", "chunk_attestations", "tool_checks_executed", "findings"):
        if req not in obj:
            errs.append(f"missing required key '{req}'")
    if obj.get("plugin") not in VALID_PRODUCERS:
        errs.append(f"invalid plugin: {obj.get('plugin')!r}")
    if obj.get("chamber") not in {"forensic", "frontier"}:
        errs.append(f"invalid chamber: {obj.get('chamber')!r}")
    if sv == TRIAD_SEAT_RECEIPT_V3_SCHEMA or require_session_isolation:
        a_fp = str(obj.get("author_session_fp") or "").strip()
        r_fp = str(obj.get("reviewer_session_fp") or "").strip()
        if not a_fp or not r_fp:
            errs.append("v3 receipt requires non-empty author_session_fp and reviewer_session_fp")
        elif a_fp == r_fp:
            errs.append(f"SELF_REVIEW_VIOLATION: author_session_fp == reviewer_session_fp ({a_fp})")
        if str(obj.get("model_tier") or "").strip().lower() != "pro":
            errs.append(f"model_tier must be 'pro' for v3 receipts, got {obj.get('model_tier')!r}")
    atts = obj.get("chunk_attestations")
    if isinstance(atts, list):
        for i, a in enumerate(atts):
            if not isinstance(a, dict):
                errs.append(f"chunk_attestations[{i}] must be a dict")
                continue
            if a.get("status") not in VALID_ATTESTATION_STATUSES:
                errs.append(f"chunk_attestations[{i}] invalid status {a.get('status')!r}")
            at = a.get("anchor_type")
            if at not in VALID_ANCHOR_TYPES:
                errs.append(f"chunk_attestations[{i}] invalid anchor_type {at!r}")
            if at == "visual_pixel_anchor":
                mf = a.get("measured_features")
                if not isinstance(mf, dict) or len(mf) == 0:
                    errs.append(f"chunk_attestations[{i}] visual_pixel_anchor requires non-empty measured_features dict")
    else:
        errs.append("chunk_attestations must be a list")
    return len(errs) == 0, errs


def evaluate_cleanroom_model_diversity(seats: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Evaluate model family diversity and pro-tier compliance across clean-room tribunal seats."""
    families: Dict[str, int] = {}
    non_pro: List[str] = []
    invalid_seats: List[int] = []
    for idx, s in enumerate(seats):
        if not isinstance(s, Mapping):
            invalid_seats.append(idx)
            non_pro.append(f"INVALID_SEAT_OBJECT[{idx}]")
            continue
        sid = str(s.get("seat_id") or "").strip().upper()
        tier = str(s.get("model_tier") or "").strip().lower()
        fam = str(s.get("model_family") or s.get("model") or "").strip().lower() or "unknown"
        families[fam] = families.get(fam, 0) + 1
        if sid in _FORENSIC_SEATS and tier != "pro":
            non_pro.append(f"{sid}:{tier or 'missing'}")
    n_distinct = len([k for k in families if k != "unknown"])
    monoculture = (len(seats) >= 2) and (n_distinct <= 1)
    return {
        "total_seats": len(seats),
        "model_family_counts": families,
        "distinct_known_families": n_distinct,
        "monoculture_detected": monoculture,
        "non_pro_forensic_seats": non_pro,
        "invalid_seat_indices": invalid_seats,
    }


def has_meaningful_monoculture_disclosure(disclosure_note: Any, decision_ref: Any = "") -> bool:
    """Require substantive monoculture disclosure (>=20 chars) or explicit decision_ref."""
    note_s = str(disclosure_note or "").strip()
    ref_s = str(decision_ref or "").strip()
    return len(note_s) >= 20 or len(ref_s) >= 3


def validate_falsification_receipt_file(fr_path_str: str | Path) -> Tuple[str, List[str]]:
    """Fail-closed validation of an on-disk `triad.falsification_receipt.v2` JSON file."""
    errs: List[str] = []
    raw_s = str(fr_path_str or "").strip()
    if not raw_s:
        return "0" * 64, ["FALSIFICATION_RECEIPT_MISSING: empty falsification_receipt_path"]
    fr_p = Path(raw_s).expanduser().resolve()
    if not fr_p.is_file():
        return "0" * 64, [f"FALSIFICATION_RECEIPT_MISSING: {fr_p}"]
    try:
        fr_obj = json.loads(fr_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return "0" * 64, [f"FALSIFICATION_RECEIPT_UNREADABLE: {exc}"]
    if not isinstance(fr_obj, Mapping):
        return "0" * 64, ["FALSIFICATION_RECEIPT_INVALID: root must be a JSON object"]
    if fr_obj.get("schema_version") != TRIAD_FALSIFICATION_RECEIPT_SCHEMA:
        errs.append(
            f"FALSIFICATION_RECEIPT_BAD_SCHEMA: expected {TRIAD_FALSIFICATION_RECEIPT_SCHEMA!r}, "
            f"got {fr_obj.get('schema_version')!r}"
        )
    fr_sha = str(fr_obj.get("receipt_sha256") or "").strip().lower()
    if not _HEX64_RE.match(fr_sha) or fr_sha == "0" * 64:
        errs.append("FALSIFICATION_RECEIPT_MISSING_OR_INVALID_SHA256")
        fr_sha = "0" * 64
    else:
        calc_fr = canonical_payload_sha256(fr_obj, "receipt_sha256")
        if calc_fr != fr_sha:
            errs.append(f"FALSIFICATION_RECEIPT_TAMPERED: stored={fr_sha[:12]} computed={calc_fr[:12]}")
    if fr_obj.get("all_passed") is not True:
        errs.append(f"FALSIFICATION_RECEIPT_NOT_PASSED: all_passed={fr_obj.get('all_passed')!r}")
    if fr_obj.get("readonly_verified") is not True:
        errs.append(f"FALSIFICATION_RECEIPT_NOT_READONLY: readonly_verified={fr_obj.get('readonly_verified')!r}")
    t_chk = fr_obj.get("total_checks")
    p_chk = fr_obj.get("passed_checks")
    f_chk = fr_obj.get("failed_checks")
    if isinstance(t_chk, bool) or not isinstance(t_chk, int) or t_chk <= 0:
        errs.append(f"FALSIFICATION_RECEIPT_EMPTY_CHECKS: total_checks={t_chk!r}")
    if isinstance(f_chk, bool) or not isinstance(f_chk, int) or f_chk != 0:
        errs.append(f"FALSIFICATION_RECEIPT_FAILED_CHECKS: failed_checks={f_chk!r}")
    if isinstance(p_chk, bool) or not isinstance(p_chk, int) or (isinstance(t_chk, int) and not isinstance(t_chk, bool) and p_chk != t_chk):
        errs.append(f"FALSIFICATION_RECEIPT_PASSED_COUNT_MISMATCH: passed_checks={p_chk!r} total_checks={t_chk!r}")
    if fr_obj.get("verdict") != "STAGE15-CLEAN":
        errs.append(f"FALSIFICATION_RECEIPT_BAD_VERDICT: verdict={fr_obj.get('verdict')!r}")
    return fr_sha, errs


def verify_cleanroom_signoff_payload(
    signoff_or_path: Mapping[str, Any] | str | Path,
) -> Dict[str, Any]:
    """Single-source fail-closed verifier shared by `gewu` and `wenshu ship-gate`."""
    if isinstance(signoff_or_path, (str, Path)):
        sp = Path(signoff_or_path).expanduser().resolve()
        if not sp.is_file():
            return {"ok": False, "errors": [f"CLEANROOM_SIGNOFF_MISSING: {sp}"], "signoff_sha256": "", "verdict": None}
        try:
            obj = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {"ok": False, "errors": [f"CLEANROOM_SIGNOFF_UNREADABLE: {exc}"], "signoff_sha256": "", "verdict": None}
    elif isinstance(signoff_or_path, Mapping):
        obj = dict(signoff_or_path)
    else:
        return {"ok": False, "errors": ["CLEANROOM_SIGNOFF_NOT_OBJECT"], "signoff_sha256": "", "verdict": None}

    errs: List[str] = []
    if obj.get("schema_version") != TRIAD_CLEANROOM_SIGNOFF_SCHEMA:
        errs.append(f"BAD_SCHEMA: expected {TRIAD_CLEANROOM_SIGNOFF_SCHEMA!r}, got {obj.get('schema_version')!r}")
    stored_sha = str(obj.get("signoff_sha256") or "").strip().lower()
    calc_sha = canonical_payload_sha256(obj, "signoff_sha256")
    if not _HEX64_RE.match(stored_sha) or stored_sha != calc_sha:
        errs.append(f"SIGNOFF_SHA_TAMPERED: stored={stored_sha[:12]} computed={calc_sha[:12]}")
    ht = obj.get("history_turns")
    if type(ht) is not int or ht != 0:
        errs.append(f"NONZERO_HISTORY_TURNS: {ht!r}")
    if obj.get("parent_swarm_id") is not None:
        errs.append(f"NON_NULL_PARENT_SWARM_ID: {obj.get('parent_swarm_id')!r}")
    a_fp = str(obj.get("author_session_fp") or "").strip()
    r_fp = str(obj.get("reviewer_session_fp") or "").strip()
    if is_placeholder_reviewer_fp(a_fp) or is_placeholder_reviewer_fp(r_fp):
        errs.append(f"PLACEHOLDER_OR_SHORT_FINGERPRINT: author={a_fp!r} reviewer={r_fp!r}")
    elif a_fp == r_fp:
        errs.append(f"SELF_REVIEW_VIOLATION: author={a_fp!r} reviewer={r_fp!r}")
    seats = obj.get("seats")
    if not isinstance(seats, list) or len(seats) < 1:
        errs.append("EMPTY_SEATS_LIST: at least 1 tribunal seat is required")
    else:
        div = evaluate_cleanroom_model_diversity(seats)
        if div["invalid_seat_indices"]:
            errs.append(f"INVALID_SEAT_OBJECTS: indices={div['invalid_seat_indices']}")
        if div["non_pro_forensic_seats"]:
            errs.append(f"NON_PRO_FORENSIC_SEAT: {div['non_pro_forensic_seats']}")
        dec_ref = obj.get("decision_ref") or obj.get("disclosure_decision_ref") or ""
        if div["monoculture_detected"] and not has_meaningful_monoculture_disclosure(obj.get("disclosure_note"), dec_ref):
            errs.append(
                "UNDISCLOSED_MODEL_MONOCULTURE: <=1 model family requires disclosure_note (>=20 chars) or explicit decision_ref"
            )
    fr_sha = str(obj.get("falsification_receipt_sha256") or "").strip().lower()
    if not _HEX64_RE.match(fr_sha) or fr_sha == "0" * 64:
        errs.append(f"INVALID_FALSIFICATION_RECEIPT_SHA256: {fr_sha!r}")
    fr_p = str(obj.get("falsification_receipt_path") or "").strip()
    if not fr_p:
        errs.append("FALSIFICATION_RECEIPT_MISSING: falsification_receipt_path is required")
    else:
        actual_fr_sha, fr_errs = validate_falsification_receipt_file(fr_p)
        errs.extend(fr_errs)
        if actual_fr_sha != "0" * 64 and _HEX64_RE.match(fr_sha) and actual_fr_sha != fr_sha:
            errs.append(f"FALSIFICATION_RECEIPT_SHA_DRIFT: signoff={fr_sha[:12]} file={actual_fr_sha[:12]}")
    if obj.get("clean_room_verified") is not True or obj.get("verdict") != "CLEANROOM-SIGNED-OFF":
        errs.append(f"SIGNOFF_NOT_APPROVED: verdict={obj.get('verdict')!r} reasons={obj.get('blocking_reasons')}")
    return {"ok": len(errs) == 0, "errors": errs, "signoff_sha256": stored_sha, "verdict": obj.get("verdict")}
