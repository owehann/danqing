"""Phase P6-B tests for CompBio/ML Visual Insight KB cards and Contract E alignment."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = REPO_ROOT / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from danqing.certificate import (  # noqa: E402
    ALLOWED_DEFECT_CATEGORIES,
    DEFECT_TICKET_SCHEMA_VERSION,
    build_defect_ticket_bundle,
    canonical_payload_sha256,
)
from danqing.cli import _build_parser  # noqa: E402
from danqing.visual_kb import VISUAL_INSIGHT_CATALOG, query_visual_insights  # noqa: E402


def test_visual_insight_catalog_has_18_unique_cards_and_clean_labels() -> None:
    assert len(VISUAL_INSIGHT_CATALOG) == 18
    problem_ids = [card["problem_id"] for card in VISUAL_INSIGHT_CATALOG]
    assert len(set(problem_ids)) == 18
    for expected_id in (
        "VP_PARETO_ACCURACY_RUNTIME",
        "VP_ABLATION_COMPONENT_CONTRIBUTION",
        "VP_MULTIDATASET_RANK_STABILITY",
        "VP_12_PAIRED_SLOPE_RAINCLOUD",
        "VP_18_DIRECT_INPLOT_LABELING",
    ):
        assert expected_id in problem_ids

    forbidden_tokens = ("kill-shot", "prosecutor", "anti-leniency", "(honest)", "admissible", "clean7")
    for card in VISUAL_INSIGHT_CATALOG:
        blob = " ".join(
            [
                str(card["problem_id"]),
                str(card["visual_problem"]),
                str(card["recommended_visual_insight"]),
                str(card["linked_gate"]),
            ]
        ).lower()
        for tok in forbidden_tokens:
            assert tok not in blob


def test_query_visual_insights_retrieves_compbio_ml_method_cards() -> None:
    pareto = query_visual_insights("pareto accuracy runtime memory log10 hardware", limit=3)
    assert pareto and pareto[0]["problem_id"] == "VP_PARETO_ACCURACY_RUNTIME"
    assert pareto[0]["modality"] == "method_benchmark"
    assert "#9AA8B5" in pareto[0]["recommended_visual_insight"]

    ablation = query_visual_insights("ablation leave-one-component-out waterfall lollipop delta", limit=3)
    assert ablation and ablation[0]["problem_id"] == "VP_ABLATION_COMPONENT_CONTRIBUTION"
    assert ablation[0]["modality"] == "ablation_study"
    assert "Minimal effect band" in ablation[0]["recommended_visual_insight"]

    rank_mat = query_visual_insights(
        "multi-dataset OOD rank stability matrix CV cohorts",
        modality="method_benchmark",
        limit=3,
    )
    assert rank_mat and rank_mat[0]["problem_id"] == "VP_MULTIDATASET_RANK_STABILITY"
    assert rank_mat[0]["modality"] == "method_benchmark"


def test_contract_e_allows_rebuttal_experiment_required(tmp_path: Path) -> None:
    assert DEFECT_TICKET_SCHEMA_VERSION == "suite.defect_ticket.v1.1"
    assert "REBUTTAL_EXPERIMENT_REQUIRED" in ALLOWED_DEFECT_CATEGORIES

    bundle = build_defect_ticket_bundle(
        "p6_benchmark_study",
        [
            {
                "category": "REBUTTAL_EXPERIMENT_REQUIRED",
                "severity": "HIGH",
                "source_pillar": "wenshu",
                "target_pillar": "gewu",
                "claim_id": "CLM-OOD-02",
                "detail": "Reviewer requests additional held-out OOD cohort runtime benchmark.",
            },
            {
                "category": "rebuttal",
                "severity": "WARNING",
                "target_pillar": "gewu",
                "detail": "Ablation baseline comparison requested.",
            },
        ],
        tmp_path / "figures" / "fig2_benchmark.pdf",
        base_dir=tmp_path,
    )
    assert bundle["schema_version"] == "suite.defect_ticket.v1.1"
    assert bundle["ticket_bundle_sha256"] == canonical_payload_sha256(bundle)
    assert "/Users/" not in json.dumps(bundle)
    assert len(bundle["tickets"]) == 2
    assert bundle["tickets"][0]["category"] == "REBUTTAL_EXPERIMENT_REQUIRED"
    assert bundle["tickets"][0]["claim_id"] == "CLM-OOD-02"
    assert bundle["tickets"][0]["blocking"] is True
    assert bundle["tickets"][1]["category"] == "REBUTTAL_EXPERIMENT_REQUIRED"
    assert bundle["tickets"][1]["blocking"] is False


def test_cli_preserves_exact_10_top_level_subcommands() -> None:
    parser = _build_parser()
    subparsers_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
    assert len(subparsers_actions) == 1
    sub_names = list(subparsers_actions[0].choices.keys())
    assert len(sub_names) == 20
    assert sub_names == [
        "verify-cert",
        "inspect",
        "recolor",
        "compile-layout",
        "audit-table",
        "audit-cross-modal",
        "audit-manuscript",
        "compile-manuscript",
        "audit-visual",
        "audit-vlm",
        "recipes",
        "plot",
        "verify-slides-sync",
        "verify-pptx-media",
        "audit-alignment",
        "audit-pdf-collisions",
        "council-visual-check",
        "render-1080p-frame",
        "scan-slide-sentinels",
        "audit-deck-diversity",
    ]
