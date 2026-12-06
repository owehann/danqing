"""Tests for Danqing Visual Insight KB and read-only Gewu domain_knowledge_context grounding."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = REPO_ROOT / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from danqing.cli import main as danqing_main  # noqa: E402
from danqing.visual_kb import (  # noqa: E402
    build_figure_grounding_brief,
    load_domain_knowledge_context,
    query_visual_insights,
)


def _sign(payload: dict, exclude_key: str) -> dict:
    doc = dict(payload)
    clean = {k: v for k, v in doc.items() if k != exclude_key}
    encoded = json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    doc[exclude_key] = hashlib.sha256(encoded).hexdigest()
    return doc


def _sample_context() -> dict:
    return _sign(
        {
            "schema_version": "gewu.domain_knowledge_context.v1.0",
            "created_at_utc": "2026-12-06T12:00:00Z",
            "domains_covered": ["spatial_oncology"],
            "open_problems": [
                {
                    "problem_id": "PROB_SPATIAL_01",
                    "domain": "spatial_oncology",
                    "statement": "Batch collinearity confounds cross-arm spatial comparisons",
                    "scope": "n=2 per arm",
                    "status": "OPEN",
                    "source_origin": "biomedical_curated",
                    "source_dois": ["10.1038/s41586-024-00001-1"],
                }
            ],
            "prior_insights": [
                {
                    "insight_id": "INS_EXT_01",
                    "domain": "spatial_oncology",
                    "problem_id": "PROB_SPATIAL_01",
                    "claim_text": "Block-diagonal spatial graphs avoid island leakage",
                    "applicability_boundary": "Multi-piece arrays",
                    "evidence_tier": "UNVERIFIED_EXTERNAL_PRIOR",
                    "confounder_risks": "External prior unverified locally",
                    "source_dois": ["10.1000/ext.1"],
                    "cite_check_verified": False,
                    "source_origin": "insightpro_external",
                    "local_replication_status": "PENDING",
                    "linked_claim_id": "",
                }
            ],
            "falsified_priors": [
                {
                    "insight_id": "INS_FAIL_01",
                    "domain": "spatial_oncology",
                    "claim_text": "Synthetic null prior failed permutation gate",
                    "replication_notes": "FDR=0.50",
                    "linked_claim_id": "CLM_NULL_01",
                    "source_dois": ["10.1038/s41586-024-00002-2"],
                }
            ],
            "verified_dois": ["10.1038/s41586-024-00002-2"],
            "external_adapters_used": ["biomedical_curated", "insightpro_external"],
        },
        "kb_sha256",
    )


def test_query_visual_insights_matches_key_problems() -> None:
    trunc = query_visual_insights("truncated baseline small delta bar", limit=3)
    assert trunc and trunc[0]["problem_id"] == "VP_TRUNCATED_BASELINE_SMALL_DELTA"

    dom = query_visual_insights("dominant class minor rare inset", limit=3)
    assert dom and dom[0]["problem_id"] == "VP_DOMINANT_CLASS_CRUSHES_MINOR"

    spat = query_visual_insights("brightfield luminance scalebar spatial", limit=3)
    assert spat and spat[0]["problem_id"] == "VP_SPATIAL_MULTINODULE_CONTINUITY"

    gap = query_visual_insights("figure1 framework gap schematic", modality="framework_schematic", limit=3)
    assert gap and gap[0]["problem_id"] == "VP_MULTIMODAL_GAP_SCHEMATIC"


def test_load_context_and_brief_from_standalone_and_bundle(tmp_path: Path) -> None:
    ctx = _sample_context()
    ctx_path = tmp_path / "domain_knowledge_context.json"
    ctx_path.write_text(json.dumps(ctx), encoding="utf-8")

    loaded_ctx = load_domain_knowledge_context(ctx_path)
    assert loaded_ctx["verified"] is True
    assert loaded_ctx["source_schema"] == "gewu.domain_knowledge_context.v1.0"

    brief = build_figure_grounding_brief(ctx_path, visual_query="framework schematic gap", limit=2)
    assert brief["status"] == "GROUNDING-READY"
    assert brief["scientific_anchors"]["domains_covered"] == ["spatial_oncology"]
    assert brief["scientific_anchors"]["unverified_external_prior_ids"] == ["INS_EXT_01"]
    assert len(brief["scientific_anchors"]["falsified_priors"]) == 1
    assert brief["visual_insights"][0]["problem_id"] == "VP_MULTIMODAL_GAP_SCHEMATIC"

    bundle = _sign(
        {
            "schema_version": "gewu.evidence_bundle.v1.1",
            "created_at_utc": "2026-12-06T12:00:00Z",
            "project_id": "test_proj",
            "domain_knowledge_context": ctx,
        },
        "bundle_sha256",
    )
    bundle_path = tmp_path / "evidence_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

    loaded_bundle = load_domain_knowledge_context(bundle_path)
    assert loaded_bundle["verified"] is True
    assert loaded_bundle["source_schema"] == "gewu.evidence_bundle.v1.1"

    # Tampered kb_sha256 must fail cryptographically
    tampered = dict(bundle)
    tampered_ctx = dict(ctx)
    tampered_ctx["domains_covered"] = ["tampered_domain"]
    tampered["domain_knowledge_context"] = tampered_ctx
    tampered = _sign(tampered, "bundle_sha256")
    tampered_path = tmp_path / "tampered_bundle.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")

    bad_loaded = load_domain_knowledge_context(tampered_path)
    assert bad_loaded["verified"] is False
    assert any("kb_sha256" in err for err in bad_loaded["errors"])


def test_audit_visual_cli_with_evidence_bundle(tmp_path: Path, capsys) -> None:
    clean_script = tmp_path / "clean_plot.py"
    clean_script.write_text(
        "import matplotlib.pyplot as plt\n"
        "plt.rcParams['font.weight'] = 'normal'\n"
        "fig, ax = plt.subplots(figsize=(6.0, 4.0))\n"
        "ax.scatter([1, 2, 3], [0.2, 0.4, 0.6], label='Cohort A')\n"
        "ax.tick_params(labelsize=8.0)\n"
        "ax.text(1.0, 0.25, 'n=3 units', fontsize=8.3, fontweight='normal')\n"
        "ax.text(2.0, 0.45, 'p=0.04', fontsize=8.3, fontweight='normal')\n"
        "ax.legend(fontsize=8.0)\n"
        "ax.set_xlabel('Group', fontsize=9.0, fontweight='bold')\n"
        "ax.set_ylabel('Score', fontsize=9.0, fontweight='bold')\n"
        "ax.set_title('Synthetic Cohort Response', fontsize=10.5, fontweight='bold')\n",
        encoding="utf-8",
    )

    bundle = _sign(
        {
            "schema_version": "gewu.evidence_bundle.v1.1",
            "domain_knowledge_context": _sample_context(),
        },
        "bundle_sha256",
    )
    bundle_path = tmp_path / "evidence_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

    rc_ok = danqing_main(
        [
            "audit-visual",
            "--scripts",
            str(clean_script),
            "--target-width-in",
            "6.0",
            "--evidence-bundle",
            str(bundle_path),
            "--fail-on-anomaly",
        ]
    )
    assert rc_ok == 0
    rep_ok = json.loads(capsys.readouterr().out)
    assert rep_ok["verdict"] == "VISUAL-CLEAN"
    assert rep_ok["domain_knowledge_grounding"]["verified"] is True

    # Tamper bundle_sha256
    bad_bundle = dict(bundle)
    bad_bundle["bundle_sha256"] = "0" * 64
    bad_path = tmp_path / "bad_bundle.json"
    bad_path.write_text(json.dumps(bad_bundle), encoding="utf-8")

    rc_bad = danqing_main(
        [
            "audit-visual",
            "--scripts",
            str(clean_script),
            "--target-width-in",
            "6.0",
            "--evidence-bundle",
            str(bad_path),
            "--fail-on-anomaly",
        ]
    )
    assert rc_bad == 1
    rep_bad = json.loads(capsys.readouterr().out)
    assert rep_bad["verdict"] == "VISUAL-REJECTED"
    assert rep_bad["domain_knowledge_grounding"]["verified"] is False
    assert any(f["rule_code"] == "DOMAIN_KB_CONTEXT_TAMPERED" for f in rep_bad["findings"])
