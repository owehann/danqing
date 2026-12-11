#!/usr/bin/env python3
"""Deterministic verification of the Gold Classic 20K open-access manifest & figure norms."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _default_manifest_path() -> Path:
    return Path(__file__).resolve().parent / "manifest_gold_classic_20000.tsv.gz"


def _default_norms_path() -> Path:
    return Path(__file__).resolve().parents[2] / "core" / "danqing" / "data" / "gold_classic_20k_figure_norms.json"


def _check_quantiles_monotonic(block: dict[str, Any], label: str) -> list[str]:
    errs: list[str] = []
    mn, p25, p50, p75 = block.get("min"), block.get("p25"), block.get("p50"), block.get("p75")
    if None in (mn, p25, p50, p75):
        return [f"{label}: missing quantile field"]
    if not (float(mn) <= float(p25) <= float(p50) <= float(p75)):
        errs.append(f"{label}: non-monotonic quantiles min={mn}, p25={p25}, p50={p50}, p75={p75}")
    return errs


def verify_gold_classic_20k(
    manifest_path: str | Path | None = None,
    norms_path: str | Path | None = None,
) -> dict[str, Any]:
    m_path = Path(manifest_path) if manifest_path else _default_manifest_path()
    n_path = Path(norms_path) if norms_path else _default_norms_path()

    errors: list[str] = []
    opener = gzip.open if str(m_path).endswith(".gz") else open
    with opener(m_path, "rt", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    pmcids = [str(r.get("pmcid") or "").strip() for r in rows]
    unique_pmcids = set(pmcids)
    dois = {str(r.get("doi") or "").strip() for r in rows if str(r.get("doi") or "").strip()}
    cites = [int(float(r["cited_by"])) for r in rows]
    years = [int(float(r["pub_year"])) for r in rows]
    journals = {str(r.get("journal") or "").strip() for r in rows if str(r.get("journal") or "").strip()}
    tcga_papers = sum(1 for r in rows if str(r.get("is_tcga") or "0").strip() in ("1", "true", "True"))

    by_split: dict[str, set[str]] = {}
    split_counts: Counter[str] = Counter()
    for r in rows:
        sp = str(r.get("split") or "").strip()
        split_counts[sp] += 1
        by_split.setdefault(sp, set()).add(str(r.get("pmcid") or "").strip())

    if len(rows) != 20000:
        errors.append(f"Expected 20000 manifest rows, got {len(rows)}")
    if len(unique_pmcids) != 20000:
        errors.append(f"Expected 20000 unique PMCIDs, got {len(unique_pmcids)}")
    if min(cites) < 137:
        errors.append(f"Minimum citation count {min(cites)} < 137 threshold")

    overlaps: dict[str, int] = {}
    split_keys = sorted(by_split.keys())
    for i, k1 in enumerate(split_keys):
        for k2 in split_keys[i + 1:]:
            ov = len(by_split[k1] & by_split[k2])
            overlaps[f"{k1}__vs__{k2}"] = ov
            if ov != 0:
                errors.append(f"Non-zero split overlap between {k1} and {k2}: {ov}")

    norms = json.loads(n_path.read_text(encoding="utf-8"))
    total_figures = int(norms.get("total_figures") or 0)
    tcga_figures = int(norms.get("tcga_figures") or 0)
    if total_figures <= 0:
        errors.append("total_figures must be > 0")
    overall = dict(norms.get("overall") or {})
    if int(overall.get("n_figures") or 0) != total_figures:
        errors.append("overall.n_figures != total_figures")
    tcga_sub = dict(norms.get("tcga_subset") or {})
    if int(tcga_sub.get("n_figures") or 0) != tcga_figures:
        errors.append("tcga_subset.n_figures != tcga_figures")

    for section_name, section in [("overall", overall), ("tcga_subset", tcga_sub)]:
        for metric in ("panel_count", "caption_words"):
            errors.extend(_check_quantiles_monotonic(dict(section.get(metric) or {}), f"{section_name}.{metric}"))
        for rate_k in ("scale_bar_mention_rate", "pvalue_mention_rate", "sample_n_mention_rate"):
            rv = float(section.get(rate_k, -1.0))
            if not (0.0 <= rv <= 1.0):
                errors.append(f"{section_name}.{rate_k}={rv} out of [0, 1]")

    for mod_k, mod_block in (norms.get("by_modality") or {}).items():
        for metric in ("panel_count", "caption_words"):
            errors.extend(_check_quantiles_monotonic(dict(mod_block.get(metric) or {}), f"by_modality.{mod_k}.{metric}"))

    for arch_k, arch_block in (norms.get("by_archetype") or {}).items():
        for metric in ("panel_count", "caption_words"):
            errors.extend(_check_quantiles_monotonic(dict(arch_block.get(metric) or {}), f"by_archetype.{arch_k}.{metric}"))

    return {
        "schema_version": "danqing.gold_classic_20k_verification.v1.0",
        "passed": len(errors) == 0,
        "errors": errors,
        "manifest": {
            "path": str(m_path.name),
            "rows": len(rows),
            "unique_pmcids": len(unique_pmcids),
            "unique_dois": len(dois),
            "journals_covered": len(journals),
            "min_pub_year": min(years),
            "max_pub_year": max(years),
            "min_cited_by": min(cites),
            "max_cited_by": max(cites),
            "tcga_papers_in_manifest": tcga_papers,
            "splits": dict(split_counts),
            "split_overlaps": overlaps,
        },
        "figure_norms": {
            "path": str(n_path.name),
            "total_figures": total_figures,
            "tcga_figures": tcga_figures,
            "panel_count_p25_p50_p75": [
                overall.get("panel_count", {}).get("p25"),
                overall.get("panel_count", {}).get("p50"),
                overall.get("panel_count", {}).get("p75"),
            ],
            "caption_words_p25_p50_p75": [
                overall.get("caption_words", {}).get("p25"),
                overall.get("caption_words", {}).get("p50"),
                overall.get("caption_words", {}).get("p75"),
            ],
            "modalities": sorted((norms.get("by_modality") or {}).keys()),
            "archetypes": sorted((norms.get("by_archetype") or {}).keys()),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Gold Classic 20K manifest and empirical figure norms.")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--norms", default=None)
    args = parser.parse_args()
    report = verify_gold_classic_20k(args.manifest, args.norms)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
