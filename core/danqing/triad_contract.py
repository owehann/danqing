#!/usr/bin/env python3
"""Danqing thin wrapper re-exporting canonical synced `triad_contract_core` + Danqing helpers."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .triad_contract_core import *  # noqa: F401,F403
from .triad_contract_core import (
    CONTRACT_VERSION,
    TRIAD_SEAT_RECEIPT_V3_SCHEMA,
    emit_triad_findings,
    load_domain_packs as _core_load_domain_packs,
)


def default_domain_packs_dir() -> Path:
    """Return canonical Danqing `resources/domain_packs` directory path."""
    return Path(__file__).resolve().parents[2] / "resources" / "domain_packs"


def load_domain_packs(
    packs_dir: str | Path | None = None,
    pack_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    pdir = (Path(packs_dir) if packs_dir is not None else default_domain_packs_dir()).expanduser().resolve()
    return _core_load_domain_packs(pdir, pack_ids=pack_ids)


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
