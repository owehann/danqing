# Danqing Visual Insight Knowledge Base (`visual_kb.py`)

`danqing.visual_kb` adapts the condensed **Problem → Insight → Linked Gate** knowledge pattern for publication figure architecture while strictly honoring `SUITE_INTEROP_CONTRACT_v1` (Danqing never generates scientific hypotheses or mutates upstream statistical claims).

## 1. Curated CNS Visual Problem -> Visual Insight Catalog

| `problem_id` | Modality | Recommended Visual Insight | Linked Gate |
| :--- | :--- | :--- | :--- |
| `VP_TRUNCATED_BASELINE_SMALL_DELTA` | `statistical_comparison` | Use Cleveland dot or point-interval plots (mean/median + 95% CI/IQR) instead of truncated-baseline bars | `TRUNCATED_BAR_BASELINE` |
| `VP_DOMINANT_CLASS_CRUSHES_MINOR` | `composition` | Split axis or add zoomed inset panel when `>50%` populations compress `<2%` minor classes | `DOMINANT_CLASS_CRUSH` |
| `VP_SMALL_N_DISTRIBUTION_OVERCLAIM` | `small_n_cohort` | Overlay biological-unit beeswarm/strip points on median/IQR when `n <= 3` per arm | `STATISTICAL_HONESTY` |
| `VP_SPATIAL_MULTINODULE_CONTINUITY` | `spatial_microscopy` | Enforce brightfield `L >= 95`, adjacent `|delta_L| <= 22` (`IQR >= 12`), unified ROI footprint & scale bar | `BRIGHTFIELD_LUMINANCE_CONTINUITY` |
| `VP_SIGNED_POLAR_DIRECTIONALITY` | `directional_polar` | Declare `set_rlim` and draw an explicit high-contrast `r = 0` reference ring | `SIGNED_POLAR_NO_ZERO_RING` |
| `VP_HIGH_DIM_PALETTE_FATIGUE` | `multiclass_embedding` | Use OKLCH iso-chroma recessive `#C9D6DF` mist background with selective semantic accents (`APCA >= 45`) | `APCA_ISOCHROMA_HARMONY` |
| `VP_DUAL_AXIS_CONFUSION` | `paired_series` | Replace dual y-axes with vertically stacked x-aligned panels | `DUAL_AXIS_DECOMPOSITION` |
| `VP_MULTIMODAL_GAP_SCHEMATIC` | `framework_schematic` | Ground Figure 1 problem-vs-mechanism schematics read-only in Gewu `domain_knowledge_context` | `DOMAIN_KB_GROUNDING` |

## 2. Read-Only Gewu Domain Grounding (`evidence_bundle.v1.1` / `domain_knowledge_context.v1.0`)

```python
from danqing.visual_kb import build_figure_grounding_brief, query_visual_insights

cards = query_visual_insights("truncated baseline small delta", limit=3)
brief = build_figure_grounding_brief(
    "00_governance/evidence_bundle.json",
    visual_query="figure1 framework gap schematic",
)
```

Verify bundle/context integrity via CLI without adding new subcommands:

```bash
danqing audit-visual --scripts plot_fig1.py --evidence-bundle 00_governance/evidence_bundle.json --fail-on-anomaly
```
