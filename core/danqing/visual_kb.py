"""Danqing Visual Insight Knowledge Base & Read-Only Gewu Domain Grounding (Phase 3)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .triad_contract import SUPPORTED_EVIDENCE_BUNDLE_SCHEMAS

VISUAL_INSIGHT_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "problem_id": "VP_TRUNCATED_BASELINE_SMALL_DELTA",
        "modality": "statistical_comparison",
        "visual_problem": (
            "Bar charts with non-zero truncated baselines exaggerate small positive differences across "
            "experimental groups and fail visual honesty review."
        ),
        "recommended_visual_insight": (
            "Replace bars with a Cleveland dot plot or point-interval plot (mean/median plus 95% CI or IQR), "
            "or restore a strict zero baseline when total magnitude matters."
        ),
        "linked_gate": "TRUNCATED_BAR_BASELINE",
        "tags": ("bar", "baseline", "truncated", "zoom", "delta", "cleveland", "point-interval"),
    },
    {
        "problem_id": "VP_DOMINANT_CLASS_CRUSHES_MINOR",
        "modality": "composition",
        "visual_problem": (
            "One dominant population (>50%) compresses rare biologically critical subpopulations (<2%) into "
            "unreadable thin slivers."
        ),
        "recommended_visual_insight": (
            "Split the scale cleanly or add an aligned zoomed-in inset panel with an explicit magnification "
            "ratio and minor-class labels."
        ),
        "linked_gate": "DOMINANT_CLASS_CRUSH",
        "tags": ("proportion", "stacked", "dominant", "minor", "rare", "inset", "split"),
    },
    {
        "problem_id": "VP_SMALL_N_DISTRIBUTION_OVERCLAIM",
        "modality": "small_n_cohort",
        "visual_problem": (
            "Bar + SEM plots obscure sample discreteness and within-arm spread when biological unit n <= 3 per arm."
        ),
        "recommended_visual_insight": (
            "Overlay individual biological-unit points (beeswarm/strip) directly on median/IQR summary markers "
            "and annotate exact unit-level N per group."
        ),
        "linked_gate": "STATISTICAL_HONESTY",
        "tags": ("small_n", "beeswarm", "strip", "distribution", "unit", "mouse", "sem"),
    },
    {
        "problem_id": "VP_SPATIAL_MULTINODULE_CONTINUITY",
        "modality": "spatial_microscopy",
        "visual_problem": (
            "Multi-sample brightfield H&E or spatial ROIs show jarring luminance jumps, inconsistent crop "
            "footprints, or missing physical micron scale bars."
        ),
        "recommended_visual_insight": (
            "Normalize brightfield foreground luminance (L >= 95, adjacent |delta_L| <= 22 gated by IQR >= 12), "
            "unify ROI aspect/micron footprint, and stamp crisp micron scale bars."
        ),
        "linked_gate": "BRIGHTFIELD_LUMINANCE_CONTINUITY",
        "tags": ("spatial", "microscopy", "he", "brightfield", "luminance", "roi", "scalebar"),
    },
    {
        "problem_id": "VP_SIGNED_POLAR_DIRECTIONALITY",
        "modality": "directional_polar",
        "visual_problem": (
            "Signed radial or polar plots lack an explicit radial zero ring, making positive vs negative "
            "shifts indistinguishable."
        ),
        "recommended_visual_insight": (
            "Set explicit symmetric radial bounds via set_rlim and draw a high-contrast dashed r = 0 reference ring."
        ),
        "linked_gate": "SIGNED_POLAR_NO_ZERO_RING",
        "tags": ("polar", "radar", "signed", "radial", "zero", "ring"),
    },
    {
        "problem_id": "VP_HIGH_DIM_PALETTE_FATIGUE",
        "modality": "multiclass_embedding",
        "visual_problem": (
            "Dense UMAP/spatial plots with saturated inferno/magma blobs or competing rainbow hues cause "
            "visual fatigue and obscure focal states."
        ),
        "recommended_visual_insight": (
            "Apply Danqing OKLCH iso-chroma palettes: map background/majority cells to recessive mist-slate "
            "(#C9D6DF), reserve saturated semantic hues for focal states, and enforce APCA >= 45 label contrast."
        ),
        "linked_gate": "APCA_ISOCHROMA_HARMONY",
        "tags": ("palette", "umap", "color", "oklch", "inferno", "magma", "apca", "contrast"),
    },
    {
        "problem_id": "VP_DUAL_AXIS_CONFUSION",
        "modality": "paired_series",
        "visual_problem": (
            "Dual y-axes with mismatched units invite false visual intersections and misreading of effect magnitude."
        ),
        "recommended_visual_insight": (
            "Decompose into vertically stacked, x-aligned panels sharing horizontal grid guides so each "
            "physical unit retains an independent undistorted axis."
        ),
        "linked_gate": "DUAL_AXIS_DECOMPOSITION",
        "tags": ("dual_axis", "timeseries", "stacked", "aligned", "units"),
    },
    {
        "problem_id": "VP_MULTIMODAL_GAP_SCHEMATIC",
        "modality": "framework_schematic",
        "visual_problem": (
            "Overview/Figure 1 framework diagrams make broad gap claims ('current methods fail') without "
            "anchoring them to verified prior DOIs, applicability boundaries, or local null results."
        ),
        "recommended_visual_insight": (
            "Build a Problem-vs-Mechanism schematic whose callout nodes bind read-only to Gewu "
            "domain_knowledge_context: pair verified open problems with prior boundary limits and "
            "explicitly note locally falsified priors alongside supporting {{CLAIM:ID}} anchors."
        ),
        "linked_gate": "DOMAIN_KB_GROUNDING",
        "tags": ("figure1", "framework", "schematic", "gap", "mechanism", "knowledge", "overview"),
    },
    {
        "problem_id": "VP_PARETO_ACCURACY_RUNTIME",
        "modality": "method_benchmark",
        "visual_problem": (
            "Disconnected accuracy-only bar charts and separate runtime tables obscure accuracy-vs-compute "
            "trade-offs, dominated baselines, and scaling assumptions."
        ),
        "recommended_visual_insight": (
            "Plot accuracy against a log10 wall-time or peak RAM x-axis, highlight the Pareto frontier hull, "
            "recede dominated baselines in muted neutral slate (#9AA8B5), and annotate sample/cell count N "
            "plus hardware tags."
        ),
        "linked_gate": "PARETO_FRONTIER_TRADEOFF",
        "tags": ("pareto", "accuracy", "runtime", "memory", "ram", "log10", "benchmark", "frontier", "hardware", "tradeoff"),
    },
    {
        "problem_id": "VP_ABLATION_COMPONENT_CONTRIBUTION",
        "modality": "ablation_study",
        "visual_problem": (
            "Flat ablation tables or unanchored bar charts obscure each module's marginal contribution "
            "relative to the full model and blur positive vs negligible or negative component deltas."
        ),
        "recommended_visual_insight": (
            "Use a full-model anchored waterfall or signed lollipop delta plot for leave-one-component-out "
            "ablations, distinguishing positive vs negligible/negative impact with a neutral 'Minimal effect band'."
        ),
        "linked_gate": "ABLATION_DELTA_CLARITY",
        "tags": ("ablation", "component", "contribution", "waterfall", "lollipop", "delta", "minimal_effect_band"),
    },
    {
        "problem_id": "VP_MULTIDATASET_RANK_STABILITY",
        "modality": "method_benchmark",
        "visual_problem": (
            "Cherry-picked single-dataset bar charts mask rank reversals across cohorts and conflate "
            "in-distribution cross-validation with out-of-distribution (OOD) generalization."
        ),
        "recommended_visual_insight": (
            "Display a rank-stability summary matrix ordering methods by mean rank, separating columns into "
            "grouped CV vs OOD cohorts, encoding cell metric values plus ranks, and pairing summary marginals."
        ),
        "linked_gate": "MULTIDATASET_RANK_STABILITY",
        "tags": ("multidataset", "dataset", "ood", "generalization", "rank", "stability", "matrix", "cv", "benchmark"),
    },
    {
        "problem_id": "VP_12_PAIRED_SLOPE_RAINCLOUD",
        "modality": "paired_cohort",
        "visual_problem": (
            "Naked mean-only bar charts obscure individual paired trajectories and distributional spread for "
            "small-to-moderate paired cohorts (N <= 50)."
        ),
        "recommended_visual_insight": (
            "Render semi-transparent paired slope lines or raincloud half-violins overlaid with individual points "
            "and median/95% CI summary intervals rather than naked delta bars."
        ),
        "linked_gate": "PAIRED_COHORT_DISTRIBUTION",
        "tags": ("paired", "slope", "raincloud", "before_after", "delta", "ci", "n<=50", "trajectory"),
    },
    {
        "problem_id": "VP_13_FOREST_EFFECT_SIZE_CI_TABLE",
        "modality": "forest_effect_size",
        "visual_problem": (
            "Detached hazard-ratio or odds-ratio plots without aligned numerical CI and P_adj columns make "
            "exact effect sizes unreadable during peer review."
        ),
        "recommended_visual_insight": (
            "Use a forest point-estimate + 95% CI whisker plot anchored at null reference (HR/OR = 1 or delta = 0) "
            "with pixel-aligned numerical Effect [95% CI] and P_adj table columns on the right."
        ),
        "linked_gate": "FOREST_ALIGNMENT_PRECISION",
        "tags": ("forest", "hazard_ratio", "odds_ratio", "ci", "effect_size", "whisker", "table"),
    },
    {
        "problem_id": "VP_14_DOT_HEATMAP_SIGNIFICANCE_MATRIX",
        "modality": "dot_heatmap",
        "visual_problem": (
            "Dense rectangular heatmaps fail to convey both signed effect magnitude and statistical confidence "
            "simultaneously across gene/cell matrices."
        ),
        "recommended_visual_insight": (
            "Encode signed effect size in continuous diverging color fill, statistical significance -log10(FDR) "
            "in dot area, and crisp black outer rings around FDR-significant cells."
        ),
        "linked_gate": "DOT_HEATMAP_DUAL_ENCODING",
        "tags": ("heatmap", "dotplot", "matrix", "fdr", "significance", "ring", "immune", "regulon"),
    },
    {
        "problem_id": "VP_15_CIRCADIAN_PHASE_RIBBON_POLAR",
        "modality": "circadian_rhythm",
        "visual_problem": (
            "Discrete timepoint bar charts distort continuous circadian/oscillatory phase continuity and omit "
            "cosinor fit uncertainty."
        ),
        "recommended_visual_insight": (
            "Plot a fitted cosinor curve with a 95% confidence ribbon alongside a compact polar acrophase inset "
            "showing peak phase angle and amplitude."
        ),
        "linked_gate": "CIRCADIAN_PHASE_CONTINUITY",
        "tags": ("circadian", "polar", "acrophase", "cosinor", "ribbon", "rhythm", "oscillation"),
    },
    {
        "problem_id": "VP_16_KAPLAN_MEIER_ALIGNED_RISK_TABLE",
        "modality": "survival_analysis",
        "visual_problem": (
            "Kaplan-Meier survival curves lacking an x-aligned number-at-risk table or HR [95% CI] callout "
            "fail clinical biostatistics reporting checklists."
        ),
        "recommended_visual_insight": (
            "Attach a strictly x-axis-aligned Number at Risk table beneath the Kaplan-Meier step curves and "
            "place HR [95% CI] with two-sided log-rank P directly inside open plot whitespace."
        ),
        "linked_gate": "SURVIVAL_RISK_TABLE_ALIGNMENT",
        "tags": ("kaplan_meier", "survival", "risk_table", "logrank", "hr", "cox", "clinical"),
    },
    {
        "problem_id": "VP_17_CLONAL_TRACKING_SCATTER_ALLUVIAL",
        "modality": "clonal_tracking",
        "visual_problem": (
            "Unordered clonotype bar plots fail to visualize baseline-to-post-treatment clonal expansion and "
            "rank shifting across compartments."
        ),
        "recommended_visual_insight": (
            "Use a log-frequency diagonal scatter with an explicit expansion threshold band or an alluvial rank-shift "
            "flow diagram connecting shared clones across timepoints or tissues."
        ),
        "linked_gate": "CLONAL_EXPANSION_TRACKING",
        "tags": ("tcr", "clonal", "clonotype", "alluvial", "scatter", "expansion", "repertoire"),
    },
    {
        "problem_id": "VP_18_DIRECT_INPLOT_LABELING",
        "modality": "legend_ergonomics",
        "visual_problem": (
            "Bulky boxed legends beneath or beside compact panels waste 20-30% of journal column width and force "
            "readers into repetitive eye saccades."
        ),
        "recommended_visual_insight": (
            "When experimental groups <= 4, replace external boxed legends with collision-free direct endpoint or "
            "centroid text labels matching entity colors (via ggrepel or auto_repair)."
        ),
        "linked_gate": "DIRECT_LABEL_COMPACTNESS",
        "tags": ("legend", "direct_label", "inplot", "ggrepel", "compact", "curve", "cluster"),
    },
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+")


def _canonical_sha256_excluding(payload: dict[str, Any], exclude_key: str) -> str:
    clean = {k: v for k, v in payload.items() if k != exclude_key}
    encoded = json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(str(text or "").lower()))


def query_visual_insights(
    query: str = "",
    *,
    modality: str | None = None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Rank Visual Insight KB cards by keyword token overlap and optional modality filter."""
    q_tokens = _tokenize(query)
    mod_filter = str(modality or "").strip().lower()
    scored: list[tuple[int, int, dict[str, Any]]] = []

    for idx, card in enumerate(VISUAL_INSIGHT_CATALOG):
        if mod_filter and str(card["modality"]).lower() != mod_filter:
            continue
        haystack_tokens = (
            _tokenize(card["problem_id"])
            | _tokenize(card["modality"])
            | _tokenize(card["visual_problem"])
            | _tokenize(card["recommended_visual_insight"])
            | _tokenize(" ".join(card["tags"]))
        )
        overlap = len(q_tokens & haystack_tokens) if q_tokens else 1
        if q_tokens and overlap == 0:
            continue
        scored.append((overlap, -idx, dict(card, match_score=overlap)))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[: max(1, int(limit))]]


def _verify_context_block(ctx: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(ctx, dict):
        return ["domain_knowledge_context must be a JSON object"]
    schema = str(ctx.get("schema_version") or "").strip()
    if schema and schema != "gewu.domain_knowledge_context.v1.0":
        errors.append(f"Unexpected domain_knowledge_context schema_version '{schema}'")
    for key in ("domains_covered", "open_problems", "prior_insights", "falsified_priors", "verified_dois"):
        if key not in ctx or not isinstance(ctx.get(key), list):
            errors.append(f"domain_knowledge_context missing required list '{key}'")
    kb_sha = str(ctx.get("kb_sha256") or "").strip().lower()
    if not kb_sha or not re.fullmatch(r"[0-9a-f]{64}", kb_sha):
        errors.append("domain_knowledge_context missing valid 64-hex kb_sha256")
    elif _canonical_sha256_excluding(ctx, "kb_sha256") != kb_sha:
        errors.append("domain_knowledge_context failed canonical kb_sha256 verification")
    return errors


def load_domain_knowledge_context(path: str | Path) -> dict[str, Any]:
    """Read-only loader and cryptographic verifier for Gewu evidence_bundle.v1.1 or domain_knowledge_context.json."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        return {
            "verified": False,
            "source_schema": "",
            "context": None,
            "errors": [f"Input JSON not found: {p.name}"],
        }
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "verified": False,
            "source_schema": "",
            "context": None,
            "errors": [f"Malformed JSON in {p.name}: {exc}"],
        }
    if not isinstance(raw, dict):
        return {
            "verified": False,
            "source_schema": "",
            "context": None,
            "errors": ["Top-level JSON must be an object"],
        }

    schema = str(raw.get("schema_version") or "").strip()
    errors: list[str] = []
    ctx: dict[str, Any] | None = None

    if schema in SUPPORTED_EVIDENCE_BUNDLE_SCHEMAS:
        b_sha = str(raw.get("bundle_sha256") or "").strip().lower()
        if not b_sha or _canonical_sha256_excluding(raw, "bundle_sha256") != b_sha:
            errors.append("evidence_bundle.json failed canonical bundle_sha256 verification")
        if "domain_knowledge_context" in raw and raw["domain_knowledge_context"] is not None:
            ctx = raw["domain_knowledge_context"]
            errors.extend(_verify_context_block(ctx))
    elif schema == "gewu.domain_knowledge_context.v1.0" or "kb_sha256" in raw:
        ctx = raw
        errors.extend(_verify_context_block(ctx))
    else:
        errors.append(f"Unrecognized schema_version '{schema or 'missing'}'")

    return {
        "verified": len(errors) == 0,
        "source_schema": schema,
        "context": ctx if isinstance(ctx, dict) else None,
        "errors": errors,
    }


def build_figure_grounding_brief(
    context_path: str | Path,
    *,
    visual_query: str = "",
    modality: str | None = None,
    limit: int = 4,
) -> dict[str, Any]:
    """Combine read-only verified Gewu scientific context with matched Danqing Visual Insight cards."""
    loaded = load_domain_knowledge_context(context_path)
    matched_cards = query_visual_insights(visual_query, modality=modality, limit=limit)
    if not loaded["verified"]:
        return {
            "status": "REJECTED",
            "verified": False,
            "source_schema": loaded["source_schema"],
            "errors": loaded["errors"],
            "scientific_anchors": None,
            "visual_insights": matched_cards,
        }

    ctx = loaded["context"] or {}
    unverified_ids = [
        str(ins.get("insight_id") or "")
        for ins in (ctx.get("prior_insights") or [])
        if isinstance(ins, dict)
        and str(ins.get("evidence_tier") or "") == "UNVERIFIED_EXTERNAL_PRIOR"
        and str(ins.get("insight_id") or "")
    ]
    anchors = {
        "domains_covered": list(ctx.get("domains_covered") or []),
        "open_problems_count": len(ctx.get("open_problems") or []),
        "open_problems": list(ctx.get("open_problems") or []),
        "falsified_priors": list(ctx.get("falsified_priors") or []),
        "verified_dois": list(ctx.get("verified_dois") or []),
        "unverified_external_prior_ids": unverified_ids,
        "kb_sha256": str(ctx.get("kb_sha256") or ""),
    }
    return {
        "status": "GROUNDING-READY",
        "verified": True,
        "source_schema": loaded["source_schema"],
        "errors": [],
        "scientific_anchors": anchors,
        "visual_insights": matched_cards,
    }


DEFAULT_GOLD_20K_FIGURE_NORMS_PATH = (
    Path(__file__).resolve().parent / "data" / "gold_classic_20k_figure_norms.json"
)
DEFAULT_ENTITY_COLOR_REGISTRY_PATH = (
    Path(__file__).resolve().parent / "data" / "entity_color_registry_default.json"
)


def load_entity_color_registry(registry_path: str | Path | None = None) -> dict[str, Any]:
    """Load shared manuscript-wide ENTITY_COLOR_REGISTRY.json (custom override or shipped default)."""
    target = Path(registry_path) if registry_path is not None else DEFAULT_ENTITY_COLOR_REGISTRY_PATH
    if not target.exists():
        return {"schema_version": "danqing.entity_color_registry.v1.0", "apca_floor": 45, "entities": {}}
    return json.loads(target.read_text(encoding="utf-8"))


def validate_cross_panel_entity_colors(
    panel_entity_colors: dict[str, dict[str, str]],
    *,
    registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify identical biological entities retain one consistent hex color across panels/figures."""
    reg = load_entity_color_registry(registry_path)
    canonical = {k: str(v).strip().upper() for k, v in (reg.get("entities") or {}).items()}
    seen_per_entity: dict[str, dict[str, str]] = {}
    drifts: list[dict[str, Any]] = []

    for panel_id, mapping in sorted(panel_entity_colors.items()):
        for entity, raw_hex in (mapping or {}).items():
            hx = str(raw_hex).strip().upper()
            seen_per_entity.setdefault(entity, {})[panel_id] = hx
            if entity in canonical and hx != canonical[entity]:
                drifts.append({
                    "rule_code": "ENTITY_COLOR_REGISTRY_MISMATCH",
                    "severity": "HIGH",
                    "entity": entity,
                    "panel": panel_id,
                    "expected_hex": canonical[entity],
                    "observed_hex": hx,
                    "detail": (
                        f"Entity '{entity}' in '{panel_id}' uses {hx} instead of canonical registry "
                        f"color {canonical[entity]}."
                    ),
                })

    for entity, panel_hexes in sorted(seen_per_entity.items()):
        uniq = sorted(set(panel_hexes.values()))
        if len(uniq) > 1:
            drifts.append({
                "rule_code": "CROSS_PANEL_COLOR_IDENTITY_DRIFT",
                "severity": "CRITICAL",
                "entity": entity,
                "panel": ",".join(sorted(panel_hexes)),
                "expected_hex": canonical.get(entity, uniq[0]),
                "observed_hex": ",".join(uniq),
                "detail": (
                    f"Entity '{entity}' drifted across panels ({panel_hexes}); lock to one canonical hex."
                ),
            })

    return {
        "schema_version": "danqing.entity_color_audit.v1.0",
        "passed": len(drifts) == 0,
        "entities_checked": len(seen_per_entity),
        "drift_count": len(drifts),
        "drifts": drifts,
    }


def load_gold_20k_figure_norms(norms_path: str | Path | None = None) -> dict[str, Any]:
    """Load modality-stratified empirical norms distilled from 98,606 GOLD_CLASSIC_20K figures."""
    target = Path(norms_path) if norms_path is not None else DEFAULT_GOLD_20K_FIGURE_NORMS_PATH
    if not target.exists():
        return {}
    return json.loads(target.read_text(encoding="utf-8"))


def audit_figure_caption_norms_20k(
    caption: str,
    modality: str,
    *,
    panel_count: int = 1,
    norms: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit a figure caption and panel count against GOLD_CLASSIC_20K empirical modality norms."""
    loaded = norms if norms is not None else load_gold_20k_figure_norms()
    mod_norms = (loaded.get("by_modality") or {}).get(modality) or loaded.get("overall") or {}
    clean = re.sub(r"\s+", " ", (caption or "")).strip()
    cap_words = len(clean.split()) if clean else 0
    has_scale_bar = bool(re.search(r"scale\s+bar|\b(?:µm|um|mm|nm)\b", clean, re.I))
    has_pvalue = bool(re.search(r"\b(?:p\s*[<=>]|fdr|q\s*[<=>]|adjusted\s+p|log-rank)\b", clean, re.I))
    has_sample_n = bool(re.search(r"\bn\s*=\s*\d+", clean, re.I))

    advisories: list[dict[str, str]] = []
    cap_p25 = float((mod_norms.get("caption_words") or {}).get("p25") or 60.0)
    if cap_words < 0.4 * cap_p25:
        advisories.append({
            "rule_code": "CAPTION_BELOW_P25_DEPTH",
            "severity": "MEDIUM",
            "detail": (
                f"Figure caption ({cap_words} words) is shorter than GOLD_CLASSIC_20K P25 ({cap_p25:.0f} words) "
                f"for modality '{modality}'."
            ),
        })
    if modality == "spatial_tissue" and not has_scale_bar:
        sb_rate = float(mod_norms.get("scale_bar_mention_rate") or 0.35)
        advisories.append({
            "rule_code": "SPATIAL_CAPTION_MISSING_SCALE_BAR",
            "severity": "HIGH",
            "detail": (
                f"Spatial/microscopy figure caption lacks explicit micron/mm scale-bar disclosure "
                f"(reported in {round(sb_rate * 100, 1)}% of comparable classic figures)."
            ),
        })
    if modality in ("volcano", "kaplan_meier", "boxplot_violin", "forest_plot", "barplot"):
        if not has_sample_n:
            advisories.append({
                "rule_code": "STAT_CAPTION_MISSING_SAMPLE_N",
                "severity": "MEDIUM",
                "detail": f"Quantitative '{modality}' figure caption lacks explicit experimental-unit sample size (n=...).",
            })
        if not has_pvalue:
            advisories.append({
                "rule_code": "STAT_CAPTION_MISSING_PVALUE",
                "severity": "MEDIUM",
                "detail": f"Quantitative '{modality}' figure caption lacks explicit statistical test/P-value or FDR disclosure.",
            })

    return {
        "schema_version": "danqing.figure_norms_audit_20k.v1.0",
        "norms_total_figures": int(loaded.get("total_figures") or 0),
        "modality": modality,
        "observed": {
            "panel_count": int(panel_count),
            "caption_words": cap_words,
            "has_scale_bar": has_scale_bar,
            "has_pvalue": has_pvalue,
            "has_sample_n": has_sample_n,
        },
        "reference_envelope": mod_norms,
        "advisories": advisories,
        "status": "ADVISORIES_FOUND" if advisories else "NORMS-ALIGNED",
    }
