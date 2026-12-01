"""Danqing Fidelity Certificate — Cross-Studio Tamper-Evident Cryptographic Receipt (WP07 / U5)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "danqing.fidelity_certificate.v1.0"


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
    """Compute canonical SHA-256 over certificate contents (excluding `certificate_sha256`)."""
    clean = {k: v for k, v in payload.items() if k != "certificate_sha256"}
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
    danqing_version: str = "1.0.0",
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
