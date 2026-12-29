#!/usr/bin/env python3
"""Shared Triad v4.0.0 Contract-First cross-plugin helpers (zero third-party deps).

Provides:
  - Unified envelope `triad.envelope.v1`, finding `triad.finding.v1`, 3-tier alert `triad.alert_candidate.v1`
  - Strict dataclass boundary validators (eliminates bare `dict.get()` TypeErrors)
  - Declarative CLI Locator (`TRIAD_{GEWU,DANQING,WENSHU}_BIN` -> `~/.local/bin/<plugin>` -> PATH)
    with `--contract-version` handshake (ZERO cross-plugin Python imports!)
  - Unified v1.0/v1.1/v2.0 compatibility constants + all 10 Danqing `.canvas.json` hit arrays
  - `load_domain_packs()` + `load_verified_exemptions()` + `classify_evidence_tier()`
"""
from __future__ import annotations

from dataclasses import dataclass, field
import datetime as _dt
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

CONTRACT_VERSION = "4.0.0"
CONTRACT_MAJOR = 4

TRIAD_ENVELOPE_SCHEMA = "triad.envelope.v1"
TRIAD_FINDING_SCHEMA = "triad.finding.v1"
TRIAD_ALERT_CANDIDATE_SCHEMA = "triad.alert_candidate.v1"
TRIAD_SEAT_RECEIPT_V2_SCHEMA = "triad.seat_receipt.v2"
TRIAD_SEAT_RECEIPT_V3_SCHEMA = "triad.seat_receipt.v3"
TRIAD_SEAT_RECEIPT_SCHEMA = TRIAD_SEAT_RECEIPT_V2_SCHEMA  # backward-compat alias
TRIAD_MULTIVIEW_MANIFEST_SCHEMA = "triad.multiview_manifest.v2"
TRIAD_FALSIFICATION_RECEIPT_SCHEMA = "triad.falsification_receipt.v2"
TRIAD_PPTX_MEDIA_SYNC_SCHEMA = "triad.pptx_media_sync.v1"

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

# Symmetric 4-3-3 All-pro Forensic Verification Chamber mapping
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


class ContractViolationError(ValueError):
    """Raised when a cross-plugin payload violates Triad v4.0.0 schema or type invariants."""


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
    if any(k in rc for k in ("NOTES", "BIB", "CITATION", "JARGON", "META_PROSE", "ACRONYM", "GLOSSARY", "CAUSAL", "MULTIPLICITY", "BOILERPLATE", "HERO_METRIC", "REBUTTAL")):
        return "L4_NOTES_TEXT"
    if any(k in rc for k in ("ARROW", "COLORBAR", "CVD", "LEGEND", "MARKER", "PALETTE", "FONT", "CLIP", "SAVEFIG", "PLOT", "BLANK_DATA", "SCALEBAR", "HARDCODED_STAT", "LABEL_ENTITY", "TAXONOMY", "PANEL_ALIGN", "COLLISION", "APCA")) or fl.endswith((".svg", ".png", ".pdf")):
        return "L3_FIGURES"
    if any(k in rc for k in ("TABLE", "FDR", "BH_", "STANDARD_ERROR", "LEDGER", "TOLERANCE", "VERDICT_COUNT", "VARIANCE")) or fl.endswith((".tsv", ".csv")):
        return "L2_TABLES_LEDGER"
    if any(k in rc for k in ("BUNDLE", "SEAL", "LEGACY", "FROZEN", "DAG", "SHA", "PRIVACY", "BYPASS", "CONTRACT", "SHIP_GATE")):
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

    def to_dict(self) -> Dict[str, Any]:
        return {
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

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TriadEnvelopeV1":
        if not isinstance(raw, Mapping):
            raise ContractViolationError("triad.envelope.v1: expected object")
        sv = _require_str(raw, "schema_version", "envelope")
        if sv != TRIAD_ENVELOPE_SCHEMA:
            raise ContractViolationError(f"envelope.schema_version: expected {TRIAD_ENVELOPE_SCHEMA!r}, got {sv!r}")
        producer = _require_str(raw, "producer", "envelope")
        if producer not in VALID_PRODUCERS:
            raise ContractViolationError(f"envelope.producer: invalid producer {producer!r}")
        return cls(
            schema_version=sv,
            producer=producer,
            producer_version=_require_str(raw, "producer_version", "envelope"),
            contract_version=_require_str(raw, "contract_version", "envelope"),
            command=_require_str(raw, "command", "envelope"),
            ok=_require_bool(raw, "ok", "envelope"),
            status=_require_str(raw, "status", "envelope"),
            exit_reason=_require_str(raw, "exit_reason", "envelope"),
            generated_at_utc=_require_str(raw, "generated_at_utc", "envelope"),
            payload=_require_dict(raw, "payload", "envelope"),
            findings=_require_list(raw, "findings", "envelope"),
            errors=[str(e) for e in _require_list(raw, "errors", "envelope")],
        )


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
                raise ContractViolationError(f"cert.certificate_sha256 mismatch: expected {cert_sha[:12]}, computed {calc[:12]}")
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
        if raw.get("strict_passed") is False or raw.get("passed") is False:
            strict_ok = False
        else:
            strict_ok = True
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
        passed = bool(raw.get("passed")) if isinstance(raw.get("passed"), bool) else (status == "SLIDES-SYNCED")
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
        return cls(
            schema_version=sv,
            passed=passed,
            stages_all_passed=stages_ok,
            release_seal_eligible=seal_ok,
            critical_count=_require_int(raw, "critical_count", "ship_gate"),
            high_count=_require_int(raw, "high_count", "ship_gate"),
            report_sha256=_require_str(raw, "report_sha256", "ship_gate"),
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
) -> Dict[str, Any]:
    if producer not in VALID_PRODUCERS:
        raise ContractViolationError(f"Unsupported producer: {producer!r}")
    env = TriadEnvelopeV1(
        schema_version=TRIAD_ENVELOPE_SCHEMA,
        producer=producer,
        producer_version=str(producer_version),
        contract_version=CONTRACT_VERSION,
        command=str(command),
        ok=bool(ok),
        status=str(status),
        exit_reason=str(exit_reason or ("OK" if ok else status)),
        generated_at_utc=utc_now_iso(),
        payload=dict(payload or {}),
        findings=list(findings or []),
        errors=[str(e) for e in (errors or [])],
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
        "supported_schemas": list(supported_schemas),
        "supported_evidence_bundle_schemas": list(SUPPORTED_EVIDENCE_BUNDLE_SCHEMAS),
        "supported_compile_manifest_schemas": list(SUPPORTED_COMPILE_MANIFEST_SCHEMAS),
        "canvas_hit_array_keys": list(CANVAS_HIT_ARRAY_KEYS),
    }


def resolve_plugin_bin(plugin: str, explicit_bin: Optional[str] = None) -> Optional[Path]:
    """Declarative CLI Locator (ZERO cross-plugin Python import, ZERO caller sys.executable)."""
    pl = plugin.strip().lower()
    if pl not in VALID_PRODUCERS:
        raise ContractViolationError(f"Unknown Triad plugin: {plugin!r}")
    cands: List[Path] = []
    if explicit_bin:
        cand_exp = Path(explicit_bin).expanduser()
        return cand_exp.resolve() if (cand_exp.is_file() and os.access(cand_exp, os.X_OK)) else None
    env_val = os.environ.get(f"TRIAD_{pl.upper()}_BIN", "").strip()
    if env_val:
        cand_env = Path(env_val).expanduser()
        return cand_env.resolve() if (cand_env.is_file() and os.access(cand_env, os.X_OK)) else None
    cands.append(Path.home() / ".local" / "bin" / pl)
    # Registry-installed venv wrapper fallback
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


def probe_plugin_contract(
    plugin: str,
    *,
    explicit_bin: Optional[str] = None,
    min_contract_major: int = CONTRACT_MAJOR,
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
    ok = isinstance(c_major, int) and c_major >= min_contract_major
    return {
        "ok": ok,
        "plugin": plugin,
        "bin": str(bin_p),
        "version": str(data.get("version") or ""),
        "contract_version": str(data.get("contract_version") or ""),
        "contract_major": c_major,
        "supported_schemas": list(data.get("supported_schemas") or []),
        "error": "" if ok else f"CONTRACT_MAJOR_INCOMPATIBLE: got {c_major!r}, need >= {min_contract_major}",
    }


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


def load_verified_exemptions(project_root: str | Path) -> Dict[str, Dict[str, Any]]:
    """Load row-level SHA-bound exemptions from `00_governance/EXEMPTIONS.json` (Tier 3)."""
    p = Path(project_root).expanduser().resolve() / "00_governance" / "EXEMPTIONS.json"
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    entries = raw.get("exemptions") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ContractViolationError("EXEMPTIONS.json: expected list under 'exemptions'")
    idx: Dict[str, Dict[str, Any]] = {}
    for item in entries:
        if not isinstance(item, dict):
            continue
        rule = str(item.get("rule_code") or "").strip().upper()
        lsha = str(item.get("line_sha8") or "").strip().lower()
        ref = str(item.get("decision_id") or item.get("ref") or "").strip()
        rfp = str(item.get("reviewer_fp") or "").strip()
        if rule and len(lsha) == 8 and ref and rfp:
            idx[f"{rule}:{lsha}"] = item
    return idx


def default_domain_packs_dir() -> Path:
    """Return canonical Danqing `resources/domain_packs` directory path."""
    return Path(__file__).resolve().parents[2] / "resources" / "domain_packs"


def load_domain_packs(packs_dir: str | Path | None = None, pack_ids: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Any]]:
    pdir = (Path(packs_dir) if packs_dir is not None else default_domain_packs_dir()).expanduser().resolve()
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


@lru_cache(maxsize=8)
def _load_merged_domain_pack_lists_cached(packs_dir_str: str) -> Dict[str, Tuple[str, ...]]:
    packs = load_domain_packs(packs_dir_str)
    non_p: set[str] = set()
    diag_p: set[str] = set()
    short_ex: set[str] = set()
    aliases: set[str] = set()
    legacy_terms: set[str] = set()
    for p_obj in packs.values():
        for h in p_obj.get("non_pvalue_numeric_headers") or []:
            if isinstance(h, str) and h.strip():
                non_p.add(h.strip().lower())
        for d in p_obj.get("diagnostic_pvalue_columns") or []:
            if isinstance(d, str) and d.strip():
                diag_p.add(d.strip().lower())
        for s in p_obj.get("canvas_short_label_exemptions") or []:
            if isinstance(s, str) and s.strip():
                short_ex.add(s.strip().lower())
        for a in p_obj.get("entity_aliases") or []:
            if isinstance(a, str) and a.strip():
                aliases.add(a.strip())
        for t in p_obj.get("domain_terms_legacy_migrated") or []:
            if isinstance(t, str) and t.strip():
                legacy_terms.add(t.strip())
    return {
        "non_pvalue_numeric_headers": tuple(sorted(non_p)),
        "diagnostic_pvalue_columns": tuple(sorted(diag_p)),
        "canvas_short_label_exemptions": tuple(sorted(short_ex)),
        "entity_aliases": tuple(sorted(aliases)),
        "domain_terms_legacy_migrated": tuple(sorted(legacy_terms)),
    }


def load_merged_domain_pack_lists(packs_dir: str | Path | None = None) -> Dict[str, Tuple[str, ...]]:
    """Return merged immutable vocabularies from all `resources/domain_packs/*.json` packs."""
    pdir = (Path(packs_dir) if packs_dir is not None else default_domain_packs_dir()).expanduser().resolve()
    return _load_merged_domain_pack_lists_cached(str(pdir))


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
        if k not in {"finding_id", "producer", "rule_code", "rule", "gate", "severity", "evidence_tier", "file_line", "summary", "evidence_quote", "falsification_test", "entity", "polarity", "exemption_ref", "context_card"}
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
    producer: str = "danqing",
    producer_version: str = CONTRACT_VERSION,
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


def emit_danqing_findings(
    out_path: str | Path,
    *,
    command: str,
    raw_findings: Sequence[Mapping[str, Any]],
    producer_version: str = CONTRACT_VERSION,
    source_report_path: str = "",
) -> Dict[str, Any]:
    return emit_triad_findings(
        out_path,
        producer="danqing",
        producer_version=producer_version,
        command=command,
        raw_findings=raw_findings,
        source_report_path=source_report_path,
    )


def build_visual_seat_receipt(
    *,
    seat_id: str,
    chunk_attestations: Sequence[Dict[str, Any]],
    findings: Sequence[Dict[str, Any]],
    tool_checks_executed: Sequence[str] = ("danqing council-visual-check",),
    model_tier: str = "pro",
    author_session_fp: str = "",
    reviewer_session_fp: str = "",
    schema_version: str = TRIAD_SEAT_RECEIPT_V3_SCHEMA,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "schema_version": schema_version,
        "seat_id": seat_id,
        "plugin": "danqing",
        "chamber": "frontier" if seat_id.startswith("F") else "forensic",
        "model_tier": model_tier,
        "chunk_attestations": list(chunk_attestations),
        "tool_checks_executed": list(tool_checks_executed),
        "recomputations": [],
        "findings": list(findings),
    }
    if author_session_fp or reviewer_session_fp or schema_version == TRIAD_SEAT_RECEIPT_V3_SCHEMA:
        out["author_session_fp"] = author_session_fp
        out["reviewer_session_fp"] = reviewer_session_fp
    return out
