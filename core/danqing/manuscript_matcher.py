"""Manuscript-level comfort & journal-tone palette recommender (Gemini + Deterministic Perceptual Ranker).

Helps researchers stop wasting hours tweaking hex codes by matching finished figures or whole
manuscript figure sets to comfortable, harmonious, reviewer-safe palettes in one step.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

import numpy as np

from .color_science import ciede2000_matrix, hex_to_oklch, hex_to_srgb01
from .palettes import PaletteDefinition, get_palette, list_palettes

PRESET_BRIEFS: dict[str, str] = {
    "cns_clean": "Nature / Cell / Science multidisciplinary manuscript, crisp white background, low visual fatigue, balanced medium chroma",
    "clinical": "NEJM / Lancet / JAMA clinical cohort & translational medicine manuscript, calm authoritative contrast, grayscale & colorblind safe",
    "omics": "Single-cell / spatial transcriptomics / multi-omics atlas with clear cluster separation and harmonious continuous partner ramps",
    "museum": "Warm museum & Song-porcelain mineral aesthetic, gentle eye-soothing scholarly palette with high perceptual distinction",
    "physics_materials": "Physics, optics, condensed matter & materials science manuscript, crisp high-contrast spectra/phase curves and perceptually uniform sequential/diverging ramps",
    "chemistry": "Chemistry & catalysis (ACS / RSC) manuscript, clean white-paper spectra & reaction coordinate series with balanced chromatic clarity",
    "earth_climate": "Earth, atmospheric, climate & planetary science (AGU / EGU) manuscript, zero-anchored diverging anomaly maps and Crameri scientific colormaps",
    "cs_engineering": "Computer science, ML ablations & engineering (IEEE / ACM) manuscript, grayscale-print-safe and CVD-safe multi-model benchmark palettes",
}

CURATED_ANCHORS: dict[str, tuple[str, ...]] = {
    "cns_clean": (
        "cns_nature_immunology_8",
        "cns_cell_atlas_10",
        "cns_science_translational_6",
        "cns_cancer_discovery_8",
        "cns_nature_medicine_cohort_4",
        "cns_nature_genetics_6",
        "cns_spatial_niche_9",
        "cns_scRNA_broad_12",
        "cns_harmony_lineage",
        "cns_nature_biotech_6",
        "cns_cell_metabolism_6",
        "cns_nature_cancer_stroma_7",
        "npg",
        "petroff8",
        "okabe_ito",
        "tol_muted",
        "aaas",
        "cns_ramp_teal_navy_7",
        "cns_ramp_terracotta_7",
        "cns_ramp_plum_gold_7",
        "cns_div_slate_terracotta_7",
        "cns_div_teal_amber_7",
        "cns_div_indigo_ochre_7",
    ),
    "clinical": (
        "cns_clinical_survival_4",
        "cns_nature_medicine_cohort_4",
        "cns_paired_treatment_2x2",
        "lancet",
        "nejm",
        "jama",
        "jco",
        "bmj",
        "ibm_cbs",
        "cns_ramp_teal_navy_7",
        "cns_div_slate_terracotta_7",
    ),
    "omics": (
        "cns_scRNA_broad_12",
        "cns_cell_atlas_10",
        "cns_spatial_niche_9",
        "cns_harmony_lineage",
        "cns_immunity_myeloid_8",
        "cns_epigenomics_chromatin_6",
        "scanpy_vega10",
        "petroff10",
        "polychrome_36",
        "scanpy_zeileis28",
        "kelly22",
        "cns_ramp_terracotta_7",
        "cns_ramp_teal_navy_7",
        "cns_div_teal_amber_7",
    ),
    "museum": (
        "east_ru_celadon",
        "met_hiroshige",
        "east_blue_green_landscape",
        "met_hokusai2",
        "sanzo_wada_121",
        "pnw_bay",
    ),
    "physics_materials": (
        "petroff8",
        "petroff10",
        "okabe_ito",
        "tol_vibrant",
        "tol_bright",
        "cns_science_translational_6",
        "batlow",
        "vik",
        "lipari",
    ),
    "chemistry": (
        "okabe_ito",
        "petroff6",
        "tol_muted",
        "cns_nature_biotech_6",
        "cns_cell_metabolism_6",
        "cns_ramp_teal_navy_7",
    ),
    "earth_climate": (
        "tol_muted",
        "okabe_ito",
        "petroff8",
        "vik",
        "roma",
        "bam",
        "batlow",
        "navia",
        "cns_div_slate_terracotta_7",
    ),
    "cs_engineering": (
        "petroff10",
        "okabe_ito",
        "ibm_cbs",
        "observable10",
        "tol_bright",
        "cns_nature_genetics_6",
    ),
}

KEYWORD_BOOSTS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"nature\s*immun|免疫|immun|myeloid|髓系|t\s*cell", re.I), ("cns_nature_immunology_8", "cns_immunity_myeloid_8", "cns_harmony_lineage", "npg")),
    (re.compile(r"nature\s*med|cohort|四臂|2x2|factorial", re.I), ("cns_nature_medicine_cohort_4", "cns_paired_treatment_2x2", "cns_clinical_survival_4")),
    (re.compile(r"nature\s*genet|epigen|chromatin|atac|chip|表观|染色质", re.I), ("cns_nature_genetics_6", "cns_epigenomics_chromatin_6", "locuszoom")),
    (re.compile(r"nature\s*biotech|biotech|proteom|蛋白", re.I), ("cns_nature_biotech_6", "cns_proteomics_volcano_4", "cns_science_translational_6")),
    (re.compile(r"nature|npg|顶刊|自然", re.I), ("cns_nature_immunology_8", "cns_nature_genetics_6", "npg", "cns_harmony_lineage", "petroff8")),
    (re.compile(r"science|aaas|translational|转化|科学", re.I), ("cns_science_translational_6", "aaas", "petroff6", "okabe_ito")),
    (re.compile(r"cancer\s*discovery|stroma|tme|微环境|肿瘤", re.I), ("cns_cancer_discovery_8", "cns_nature_cancer_stroma_7", "cns_spatial_niche_9", "cns_harmony_lineage")),
    (re.compile(r"cell\s*metab|metabol|代谢|hepat|liver|zonation|肝|gastro|胃肠", re.I), ("cns_cell_metabolism_6", "cns_hepatology_zonation_5", "cns_gastroenterology_6")),
    (re.compile(r"neuro|glia|brain|神经|胶质|脑", re.I), ("cns_neuro_glia_6", "cns_cell_atlas_10", "okabe_ito")),
    (re.compile(r"microbiom|taxa|gut|菌群|微生物", re.I), ("cns_microbiome_taxa_10", "cns_gastroenterology_6", "cns_cell_atlas_10")),
    (re.compile(r"vascul|endothel|血管|内皮", re.I), ("cns_vascular_endothelium_5", "cns_nature_cancer_stroma_7")),
    (re.compile(r"nejm|新英格兰|临床|clinical|trial|生存|kaplan|survival", re.I), ("cns_clinical_survival_4", "cns_nature_medicine_cohort_4", "nejm", "lancet", "jama", "jco")),
    (re.compile(r"lancet|柳叶刀", re.I), ("lancet", "cns_clinical_survival_4", "bmj", "nejm")),
    (re.compile(r"jama", re.I), ("jama", "jco", "uchicago")),
    (re.compile(r"gwas|manhattan|genetics|遗传|基因组", re.I), ("cns_nature_genetics_6", "locuszoom", "chrom_alternating", "okabe_ito")),
    (re.compile(r"single[-\s]?cell|scrna|umap|tsne|visium|spatial|niche|单细胞|空间|生态位|多簇|组学|omics|cell\s*atlas", re.I), ("cns_cell_atlas_10", "cns_spatial_niche_9", "cns_scRNA_broad_12", "cns_harmony_lineage", "scanpy_vega10", "polychrome_36")),
    (re.compile(r"volcano|deg|火山|差异表达", re.I), ("cns_proteomics_volcano_4", "volcano_deg3", "npg", "tol_vibrant")),
    (re.compile(r"宋|汝|青瓷|东方|古风|国风|和田三造|sanzo|wada|mineral|celadon|porcelain|eastern|dunhuang|唐卡", re.I), ("east_ru_celadon", "east_blue_green_landscape", "east_ming_blue_white", "sanzo_wada_121")),
    (re.compile(r"museum|art|馆藏|名画|莫奈|浮世绘|hiroshige|hokusai", re.I), ("met_hiroshige", "met_hokusai2", "east_hokusai_red_fuji", "moma_picasso")),
    (re.compile(r"柔和|护眼|舒适|清淡|低饱和|nordic|slate|muted|soft|calm|gentle|pastel", re.I), ("cns_nordic_slate_5", "tol_muted", "east_ru_celadon", "cns_harmony_lineage", "seaborn_muted")),
    (re.compile(r"色盲|无障碍|accessible|colorblind|cvd|deutan", re.I), ("okabe_ito", "petroff8", "cns_science_translational_6", "tol_bright", "ibm_cbs", "carto_safe")),
    (re.compile(r"热图|连续|发散|heatmap|continuous|gradient|diverging", re.I), ("cns_ramp_teal_navy_7", "cns_ramp_terracotta_7", "cns_div_slate_terracotta_7", "cns_div_teal_amber_7", "cns_div_indigo_ochre_7", "cns_ramp_plum_gold_7", "batlow", "vik")),
    (re.compile(r"sem|tem|afm|xrd|raman|optics|quantum|materials|physics|condensed|物理|材料|光谱|衍射", re.I), ("petroff8", "petroff10", "okabe_ito", "tol_vibrant", "batlow", "vik", "lipari")),
    (re.compile(r"nmr|catalys|chemistry|jacs|molecule|synthesis|acs|rsc|化学|催化", re.I), ("okabe_ito", "petroff6", "tol_muted", "cns_nature_biotech_6", "cns_ramp_teal_navy_7")),
    (re.compile(r"climate|earth|atmos|ocean|geophys|satellite|astro|exoplanet|agu|egu|气候|地球|大气|遥感|天文", re.I), ("tol_muted", "okabe_ito", "petroff8", "vik", "roma", "bam", "batlow", "navia", "cns_div_slate_terracotta_7")),
    (re.compile(r"benchmark|ablation|transformer|neural|ieee|acm|cvpr|neurips|robotics|circuit|机器学习|消融|工程", re.I), ("petroff10", "okabe_ito", "ibm_cbs", "observable10", "tol_bright", "cns_nature_genetics_6")),
)


def _visual_comfort_score(pal: PaletteDefinition) -> float:
    """Measure eye-comfort on white paper: penalize harsh neon chroma or ultra-dark muddy fills."""
    if not pal.colors:
        return 0.0
    sample = pal.colors[: min(8, len(pal.colors))]
    l_vals: list[float] = []
    c_vals: list[float] = []
    for hx in sample:
        l_ch, c_ch, _ = hex_to_oklch(hx)
        l_vals.append(l_ch)
        c_vals.append(c_ch)
    mean_c = sum(c_vals) / len(c_vals)
    mean_l = sum(l_vals) / len(l_vals)
    # Ideal scholarly comfort band: OKLCH L in [0.48, 0.72], C in [0.075, 0.155]
    c_penalty = max(0.0, mean_c - 0.165) * 45.0 + max(0.0, 0.055 - mean_c) * 20.0
    l_penalty = max(0.0, 0.42 - mean_l) * 35.0 + max(0.0, mean_l - 0.80) * 35.0
    return max(0.0, 18.0 - c_penalty - l_penalty)


def _cap_en(s: str) -> str:
    return s[0].upper() + s[1:] if s else s


def _default_reason(pal: PaletteDefinition, required_k: int, has_continuous: bool) -> dict[str, str]:
    cb_zh = "通过色盲区分检验，" if pal.qc.get("colorblind_safe") else ""
    cb_en = "Color-blind safe; " if pal.qc.get("colorblind_safe") else ""
    if pal.collection == "eastern":
        return {
            "zh": f"{cb_zh}源自馆藏矿物釉彩，明度温润克制，长时间审阅不刺眼（覆盖 {required_k} 组数据）。",
            "en": _cap_en(f"{cb_en}drawn from museum mineral glazes with calm, low-fatigue contrast across {required_k} groups."),
        }
    if pal.collection == "journal":
        if has_continuous and (
            pal.partner_sequential.startswith("cns_") or len(pal.paired_sequential_stops) >= 5
        ):
            return {
                "zh": f"{cb_zh}契合顶刊白底排版语境，并配齐同源连续/发散渐变，离散分栏与热图色调和谐统一。",
                "en": _cap_en(f"{cb_en}tailored for white-page CNS layouts with homologous continuous/diverging ramps for unified multi-panel figures."),
            }
        return {
            "zh": f"{cb_zh}契合主流期刊白底排版语境，层次利落，免去反复微调色号。",
            "en": _cap_en(f"{cb_en}tailored for white-page journal layouts with clean hierarchy and zero hex-tweaking."),
        }
    if pal.collection == "accessible":
        return {
            "zh": f"{cb_zh}国际学术无障碍标准色板，审稿人色觉友好且黑白打印清晰。",
            "en": _cap_en(f"{cb_en}benchmark accessible palette built for universal reviewer legibility and print clarity."),
        }
    if pal.collection == "many":
        return {
            "zh": f"专为 {required_k} 组以上高维多簇图表设计，相邻类别易于分辨。",
            "en": f"Engineered for high-cardinality ({required_k}+) clusters with reliable visual separation.",
        }
    if pal.collection == "continuous" or has_continuous:
        return {
            "zh": f"{cb_zh}感知均匀连续色阶，亮暗过渡平滑自然，忠实呈现数值梯度。",
            "en": _cap_en(f"{cb_en}perceptually uniform ramp that preserves smooth data gradients without distortion."),
        }
    return {
        "zh": f"{cb_zh}馆藏级色彩比例均衡耐看，适合整篇论文多图统一设色。",
        "en": _cap_en(f"{cb_en}balanced museum-grade harmony suited for consistent multi-figure manuscripts."),
    }


def _rank_deterministic(
    *,
    required_k: int,
    has_continuous: bool,
    has_diverging: bool,
    element_labels: list[str],
    preset: str | None,
    brief: str,
) -> list[tuple[PaletteDefinition, float]]:
    all_pals = list_palettes()
    combined_text = f"{brief} {' '.join(element_labels[:24])}".strip()

    anchor_ids: list[str] = []
    if preset and preset in CURATED_ANCHORS:
        anchor_ids.extend(CURATED_ANCHORS[preset])
    for rx, pids in KEYWORD_BOOSTS:
        if rx.search(combined_text):
            for pid in pids:
                if pid not in anchor_ids:
                    anchor_ids.append(pid)

    only_continuous = required_k <= 1 and has_continuous
    eligible_pals: list[PaletteDefinition] = []
    for pal in all_pals:
        if only_continuous:
            if pal.kind == "qualitative":
                continue
            if has_diverging and pal.kind != "diverging":
                continue
        else:
            if pal.kind != "qualitative":
                continue
            max_c = int(pal.qc.get("max_colors", len(pal.colors)))
            if not pal.dynamic_generator and max_c < required_k:
                continue
        eligible_pals.append(pal)

    eligible_ids = {p.id for p in eligible_pals}
    eligible_anchors = [aid for aid in anchor_ids if aid in eligible_ids]
    anchor_rank = {aid: idx for idx, aid in enumerate(eligible_anchors)}

    scored: list[tuple[PaletteDefinition, float]] = []
    for pal in eligible_pals:
        score = _visual_comfort_score(pal)
        if pal.qc.get("colorblind_safe"):
            score += 14.0
        if pal.qc.get("print_friendly"):
            score += 6.0
        min_de = float(pal.qc.get("min_de2000_first6") or 18.0)
        score += min(12.0, min_de * 0.35)

        if has_continuous and not only_continuous:
            if pal.partner_sequential.startswith("cns_") or pal.partner_diverging.startswith("cns_"):
                score += 9.0
            elif len(pal.paired_sequential_stops) >= 5:
                score += 3.0

        if required_k >= 11 and (pal.collection == "many" or len(pal.colors) >= required_k):
            score += 12.0
        elif required_k <= 8 and pal.collection in ("journal", "accessible", "eastern", "museum"):
            score += 6.0

        if pal.id in anchor_rank:
            rank_pos = anchor_rank[pal.id]
            score += max(20.0, 44.0 - rank_pos * 2.5)

        scored.append((pal, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def _try_gemini_selection(
    *,
    api_key: str,
    candidates: list[PaletteDefinition],
    required_k: int,
    has_continuous: bool,
    element_labels: list[str],
    brief: str,
) -> list[dict[str, Any]] | None:
    """Ask Gemini 4 Hydrogen to pick the 3 most comfortable, fitting palettes from verified candidates."""
    if not api_key or not candidates:
        return None

    shortlist = [
        {
            "id": p.id,
            "name_en": p.name_en,
            "name_zh": p.name_zh,
            "collection": p.collection,
            "colors": list(p.colors[:8]),
            "paired_sequential": p.partner_sequential,
            "paired_diverging": p.partner_diverging,
            "colorblind_safe": bool(p.qc.get("colorblind_safe")),
        }
        for p in candidates[:24]
    ]

    prompt = (
        "You are an expert scientific visualization art director for Nature, Science, Cell, NEJM, and Lancet.\n"
        "Select the 3 most visually comfortable, harmonious, publication-appropriate palettes from CANDIDATES "
        "for the researcher's manuscript so they do not waste time tweaking hex codes.\n"
        f"- Manuscript / style brief: {brief or 'General peer-reviewed scientific manuscript, clean and comfortable'}\n"
        f"- Discrete groups required: {required_k}\n"
        f"- Has continuous heatmap/scale: {has_continuous}\n"
        f"- Figure group labels (context only): {element_labels[:16]}\n"
        f"- CANDIDATES (JSON): {json.dumps(shortlist, ensure_ascii=False)}\n\n"
        "Return ONLY valid JSON matching this exact schema (no exclamation marks, no emojis, concise 1-sentence reasons):\n"
        '{"recommendations":[{"palette_id":"string","reason_en":"string","reason_zh":"string"}]}'
    )

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-4-hydrogen:generateContent?key={api_key}"
    )
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 600,
                "responseMimeType": "application/json",
            },
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        text = (
            payload.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
        )
        parsed = json.loads(text)
        recs = parsed.get("recommendations", [])
        valid_ids = {p.id for p in candidates}
        cleaned: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in recs:
            pid = str(item.get("palette_id", "")).strip()
            if pid in valid_ids and pid not in seen:
                seen.add(pid)
                pal = get_palette(pid)
                r_en = str(item.get("reason_en", "")).replace("!", ".").replace("！", "。").strip()
                r_zh = str(item.get("reason_zh", "")).replace("!", "。").replace("！", "。").strip()
                fallback = _default_reason(pal, required_k, has_continuous)
                cleaned.append(
                    {
                        "palette_id": pid,
                        "paired_sequential": pal.partner_sequential,
                        "paired_diverging": pal.partner_diverging,
                        "paired_sequential_stops": list(pal.paired_sequential_stops),
                        "paired_diverging_stops": list(pal.paired_diverging_stops),
                        "reason": {
                            "en": r_en or fallback["en"],
                            "zh": r_zh or fallback["zh"],
                        },
                    }
                )
            if len(cleaned) >= 3:
                break
        return cleaned if len(cleaned) >= 2 else None
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError):
        return None


def match_manuscript_palettes(
    *,
    required_k: int = 4,
    has_continuous: bool = False,
    has_diverging: bool = False,
    element_labels: list[str] | None = None,
    preset: str | None = None,
    brief: str = "",
    gemini_api_key: str | None = None,
) -> dict[str, Any]:
    """Return top 3 comfortable manuscript palette matches using Gemini (if configured) or deterministic ranker."""
    labels = element_labels or []
    preset_key = (preset or "").strip().lower() or None
    effective_brief = brief.strip()
    if preset_key in PRESET_BRIEFS:
        effective_brief = (
            f"{PRESET_BRIEFS[preset_key]}. {effective_brief}".strip()
            if effective_brief
            else PRESET_BRIEFS[preset_key]
        )

    ranked = _rank_deterministic(
        required_k=max(1, int(required_k)),
        has_continuous=has_continuous,
        has_diverging=has_diverging,
        element_labels=labels,
        preset=preset_key,
        brief=effective_brief,
    )
    candidates = [p for p, _ in ranked]

    resolved_key = (gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    gemini_picks = _try_gemini_selection(
        api_key=resolved_key,
        candidates=candidates,
        required_k=max(1, int(required_k)),
        has_continuous=has_continuous,
        element_labels=labels,
        brief=effective_brief,
    )

    if gemini_picks:
        return {
            "engine": "gemini",
            "recommendations": gemini_picks,
        }

    # Preserve curated preset/anchor purity when explicit anchors match; diversify collections otherwise
    anchor_pool = set(CURATED_ANCHORS.get(preset_key or "", ()))
    chosen: list[PaletteDefinition] = []
    used_collections: set[str] = set()
    for pal in candidates:
        is_preset_anchor = pal.id in anchor_pool or pal.id.startswith("cns_")
        if (
            len(chosen) == 0
            or is_preset_anchor
            or pal.collection not in used_collections
            or len(candidates) <= 4
        ):
            chosen.append(pal)
            used_collections.add(pal.collection)
        if len(chosen) >= 3:
            break
    for pal in candidates:
        if len(chosen) >= 3:
            break
        if pal not in chosen:
            chosen.append(pal)

    return {
        "engine": "perceptual",
        "recommendations": [
            {
                "palette_id": p.id,
                "paired_sequential": p.partner_sequential,
                "paired_diverging": p.partner_diverging,
                "paired_sequential_stops": list(p.paired_sequential_stops),
                "paired_diverging_stops": list(p.paired_diverging_stops),
                "reason": _default_reason(p, max(1, int(required_k)), has_continuous),
            }
            for p in chosen[:3]
        ],
    }


VISUAL_LEXICON_SCHEMA = "danqing.visual_lexicon.v1.0"


def build_visual_lexicon(
    *,
    entity_colors: dict[str, str],
    diverging_locks: dict[str, str] | None = None,
    sequential_locks: dict[str, str] | None = None,
    manuscript_id: str = "manuscript",
    max_delta_e: float = 8.0,
) -> dict[str, Any]:
    """Create a Cell Press Cross-Figure Visual Lexicon Lock (`danqing.visual_lexicon.v1.0`).

    Locks per-entity canonical `#RRGGBB` colors and orthogonal diverging/sequential colormaps
    across all figures in a manuscript (e.g. `log2fc -> RdBu_r`, `pearson_r -> PRGn`).
    """
    norm_entities = {str(k).strip(): str(v).strip().upper() for k, v in entity_colors.items() if str(k).strip() and str(v).strip()}
    norm_div = {str(k).strip().lower(): str(v).strip() for k, v in (diverging_locks or {}).items() if str(k).strip() and str(v).strip()}
    norm_seq = {str(k).strip().lower(): str(v).strip() for k, v in (sequential_locks or {}).items() if str(k).strip() and str(v).strip()}
    return {
        "schema_version": VISUAL_LEXICON_SCHEMA,
        "manuscript_id": str(manuscript_id or "manuscript"),
        "max_delta_e": float(max_delta_e),
        "entity_colors": norm_entities,
        "diverging_locks": norm_div,
        "sequential_locks": norm_seq,
    }


def validate_visual_lexicon(
    lexicon: dict[str, Any],
    figure_usages: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit a set of manuscript figures against a locked `VisualLexiconLock`.

    Each entry in `figure_usages` is a dict:
      - `figure_id`: str (e.g. "Fig1", "Fig4")
      - `entity_colors`: dict[str, str] (observed `#RRGGBB` per entity in that figure)
      - `diverging_metrics`: optional dict[str, str] (observed metric -> cmap name, e.g. {"log2fc": "RdBu_r"})
    Flags:
      - `LEXICON_ENTITY_COLOR_DRIFT` (`HIGH`): entity drifted by CIEDE2000 deltaE > `max_delta_e`
      - `LEXICON_DIVERGING_SCALE_CONFLICT` (`CRITICAL`): locked metric switched cmap OR two distinct
        metrics within a figure share the same diverging ramp when locks separate them.
    """
    locked_ent = {str(k).strip().lower(): (str(k).strip(), str(v).strip().upper()) for k, v in (lexicon.get("entity_colors") or {}).items()}
    locked_div = {str(k).strip().lower(): str(v).strip().lower() for k, v in (lexicon.get("diverging_locks") or {}).items()}
    max_de = float(lexicon.get("max_delta_e") or 8.0)

    findings: list[dict[str, Any]] = []
    checked_entities = 0
    checked_metrics = 0

    for fig in figure_usages:
        fid = str(fig.get("figure_id") or "unknown_figure")
        obs_ent = fig.get("entity_colors") or {}
        for raw_k, raw_hex in obs_ent.items():
            lk = str(raw_k).strip().lower()
            if lk not in locked_ent:
                continue
            checked_entities += 1
            canon_name, canon_hex = locked_ent[lk]
            obs_hex = str(raw_hex).strip().upper()
            try:
                rgb_a = np.asarray([hex_to_srgb01(canon_hex)], dtype=float)
                rgb_b = np.asarray([hex_to_srgb01(obs_hex)], dtype=float)
                de = float(ciede2000_matrix(rgb_a, rgb_b)[0, 0])
            except Exception:
                de = 0.0 if canon_hex == obs_hex else 100.0
            if de > max_de + 1e-6:
                findings.append({
                    "rule_code": "LEXICON_ENTITY_COLOR_DRIFT",
                    "severity": "HIGH",
                    "figure_id": fid,
                    "entity": canon_name,
                    "expected_hex": canon_hex,
                    "observed_hex": obs_hex,
                    "delta_e": round(de, 2),
                    "detail": f"{fid}: entity {canon_name!r} drifted from {canon_hex} to {obs_hex} (CIEDE2000={de:.2f} > {max_de:.1f})",
                })

        obs_div = fig.get("diverging_metrics") or {}
        used_ramps: dict[str, str] = {}
        for raw_m, raw_cmap in obs_div.items():
            mk = str(raw_m).strip().lower()
            ck = str(raw_cmap).strip().lower()
            checked_metrics += 1
            if mk in locked_div and locked_div[mk] != ck:
                findings.append({
                    "rule_code": "LEXICON_DIVERGING_SCALE_CONFLICT",
                    "severity": "CRITICAL",
                    "figure_id": fid,
                    "metric": mk,
                    "expected_cmap": locked_div[mk],
                    "observed_cmap": ck,
                    "detail": f"{fid}: metric {mk!r} switched diverging colormap from {locked_div[mk]!r} to {ck!r}",
                })
            if ck in used_ramps and used_ramps[ck] != mk:
                findings.append({
                    "rule_code": "LEXICON_DIVERGING_SCALE_CONFLICT",
                    "severity": "CRITICAL",
                    "figure_id": fid,
                    "metric": mk,
                    "observed_cmap": ck,
                    "detail": f"{fid}: distinct diverging metrics {used_ramps[ck]!r} and {mk!r} collide on the same ramp {ck!r}",
                })
            else:
                used_ramps[ck] = mk

    return {
        "schema_version": "danqing.visual_lexicon_audit.v1.0",
        "manuscript_id": str(lexicon.get("manuscript_id") or "manuscript"),
        "figures_checked": len(figure_usages),
        "entities_checked": checked_entities,
        "diverging_metrics_checked": checked_metrics,
        "finding_count": len(findings),
        "passed": len(findings) == 0,
        "findings": findings,
    }
