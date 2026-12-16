---
name: danqing
description: >-
  Losslessly recolor finished scientific vector figures (.pdf or .svg from R/ggplot2,
  Python/matplotlib/scanpy, GraphPad Prism, or Illustrator), audit visual/typography
  hygiene (`audit-visual`), detect micrograph duplications, verify tables/Source Data
  (SPRITE, GRIM, CM1-CM4), and compile publication-ready manuscript bundles. Includes
  3,434 verified palettes, OKLCH Style Engine, Manuscript Match, 16-tool MCP server
  (`danqing_mcp`), 10-subcommand CLI, P10/P11 zero-tolerance canvas gates, and interactive Web Studio.
---

# Danqing (丹青) — Scientific Figure, Forensics & Visual Hygiene Skill

**Author**: Xinyin Han (`@owehann`) · **License**: Apache-2.0

Use this skill whenever a researcher wants to:
1. **Match & unify manuscript palettes (`Manuscript Match`)**: Recommend 3 eye-friendly, reviewer-safe palettes tailored to a target journal, enforce `same_name` color homology across figures, and export `.R` / `.py` code.
2. **Recolor finished PDF or SVG figures losslessly**: Replace vector colors across multi-panel figures while keeping raw experimental rasters (Western blots, H&E, microscopy) bit-identical (`G0` + `G6`).
3. **Audit publication visuals, tables & cross-modal evidence**: Catch projected font collapse, artist collisions, deceptive bars, micrograph duplications, `SPRITE`/`GRIM` anomalies, and `CM4` Source Data drift before submission.

## 1. MCP Tools (`danqing_mcp`, 16 Tools)

When `danqing_mcp` is enabled (`danqing-mcp` or `python -m danqing.mcp_server`), prefer its deterministic tools:
- **Figure & Style Engine**: `danqing_open_studio`, `danqing_inspect_figure`, `danqing_match_manuscript_palettes`, `danqing_recolor_figure` (`APCA >= 45`, `/DqPT*`/`/DqDS*`/`4 x 4 pt` scatter micro-apertures, gated Rank-2 `O7` fluorescence LUT, `aesthetic_style`), `danqing_list_palettes`, `danqing_list_styles`, `danqing_app_preview`, `danqing_app_export`.
- **Layout & Table Forensics**: `danqing_compile_layout`, `danqing_audit_layout`, `danqing_compile_table`, `danqing_audit_table` (`GRIM`, `k`-item `Analytic-GRIMMER`, `SPRITE`, `Bhatia-Davis`, `statcheck`).
- **Cross-Modal & Manuscript Gatekeeper**: `danqing_audit_cross_modal`, `danqing_audit_manuscript` (`M1` homology, `M2` typography shrinkage, `M3` `G0–G6`/5-axis + `image_forensics`, `M4` table/prose forensics, `M5` `CM1–CM4`), `danqing_compile_manuscript`, `danqing_verify_certificate`.

## 2. CLI (`10` Subcommands) & P3/P5/P10/P11 Forensics

- **Subcommands**: `danqing {inspect, recolor, compile-layout, audit-table, audit-cross-modal, audit-manuscript, compile-manuscript, verify-cert, audit-visual, audit-vlm}`
- **Image Duplication Gate (`P3-1`)**: `danqing inspect FIG.pdf --audit-images --all-pages` runs offline `8x8` DCT `pHash` + 8-dihedral `ZNCC` + gradient-structure splice forensics (`image_forensics`).
- **CM4 Source Data Round-Trip (`P3-2`)**: `danqing audit-cross-modal FIG.pdf SOURCE.xlsx --source-data-mode --all-pages` verifies multi-sheet `.xlsx`/`.zip` Source Data against rendered boxplots/bars.
- **Table & Typst/VeraPDF Preflight (`P3-3/P3-4`)**: `audit-table` runs `SPRITE` + `GRIM` + `Analytic-GRIMMER` + `Bhatia-Davis` + `statcheck`; `compile-layout --backend typst` emits Typst layouts; `verify_pdf_preflight_oracle` checks embedded fonts, hairlines (`< 0.25 pt`), and optional `verapdf` PDF/A compliance.
- **Contract E Defect Tickets**: Pass `--emit-defect-tickets tickets.json` on `inspect`, `audit-table`, `audit-cross-modal`, `audit-manuscript`, or `audit-visual` to emit signed `suite.defect_ticket.v1.1` JSON bundles.
- **P5 Publication Visual & Typography Hygiene (`audit-visual`)**:
  ```bash
  danqing audit-visual --scripts plot_fig1.py --images roi_a.png roi_b.png --target-width-in 9.2 --emit-defect-tickets tickets.json --fail-on-anomaly
  ```
  Returns tiered verdict `VISUAL-CLEAN` or `VISUAL-REJECTED`. See [references/publication_visual_gates.md](skills/danqing/references/publication_visual_gates.md) for all P5 rules (`eff_pt`, `bold_ratio`, statistical graphics honesty, `DejaVu Sans` math fallback, `IQR >= 12` microscopy guard, and blank-margin crop limits).
- **Visual Insight KB & Read-Only Domain Grounding (`danqing.visual_kb`)**: Pass `--evidence-bundle evidence_bundle.json` (or `domain_knowledge_context.json`) to `audit-visual` to verify canonical `bundle_sha256` / `kb_sha256` integrity, and call `query_visual_insights()` / `build_figure_grounding_brief()` across the 11 curated cards (including CompBio/ML Pareto trade-offs, component ablations, and multi-dataset rank-stability benchmarks) to map plotting challenges to CNS-grade visual solutions without mutating claims. See [references/visual_insight_kb.md](skills/danqing/references/visual_insight_kb.md).

## 3. Native Python Hooks, v2.0 Canvas Manifest & Clipping Dead-Bolt

- **Pre-`savefig` v2.0 Canvas Manifest & Clipping Dead-Bolt (`danqing.mpl`)**:
  ```python
  import danqing.mpl as dqmpl

  dqmpl.use(preset="cns_clean", column="single", min_font_pt=7.0, math_unicode=True)
  # ... build figure ...
  dqmpl.bind_claim(ax, "C01", metric="log2FC", value=2.03, p_value=0.004, label="Cohort A", direction="positive", scale="log2fc", expected_zone="positive", min_cells=50, lopo_max_p=0.012)
  manifest = dqmpl.savefig_verified(fig, "fig1.pdf", target_width_in=9.2, strict=True)
  # Emits fig1.pdf.canvas.json (`danqing.canvas_manifest.v2.0`) with `bold_ratio_observed`,
  # `min_median_eff_pt >= 7.6`, `max_bold_ratio <= 0.75`, `axes_geometries[]`, `claim_handles[]`,
  # `SILENT_OUTLIER_CLIPPING`, `PATCH_BORDER_CLIPPED`, `REF_LINE_TEXT_COLLISION`, `TEXT_BRACKET_COLLISION`,
  # and P10/P11 hit arrays (`label_omission_hits`, `raster_bypass_hits`, `stat_graphics_hits` including
  # `RELAXED_FDR_010_HIGHLIGHT`, `NAKED_BOXPLOT_NO_POINTS`, `EFFECT_RATIO_WITHOUT_CI`,
  # `TRIVIAL_ZERO_VARIANCE_HERO_BAR`, `MISSING_COLORBAR_OR_LEGEND`, `CHRONOLOGICAL_ORDER_INVERSION`,
  # `TRUNCATED_TICK_LABEL`; `quiver_hits`, `panel_order_hits`, `semantic_polarity_hits`).
  dqmpl.export_r_ggplot_hook("danqing_theme_hook.R")
  ```
  `audit-visual` also enforces P9/P10/P11 Python & R plotting AST rules (`HARDCODED_PLOT_STAT_ARRAY`, `RELAXED_PVAL_SIGNIFICANCE_COLORING`, `RELAXED_FDR_010_HIGHLIGHT`, `SILENT_BOXPLOT_FLIER_CLIPPING`, `NAKED_BOXPLOT_NO_POINTS`, `EFFECT_RATIO_WITHOUT_CI`, `MIXED_INCOMPATIBLE_STAT_AXIS`, `STRIDED_CATEGORY_LABEL_OMISSION`, `RASTER_PLOT_BYPASS`, `ZERO_ROUNDED_PVALUE_TEXT`, `NEGATIVE_PROBABILITY_SURVIVAL_AXIS`, `INTERNAL_JOBID_OR_SCRIPT_LEAK`, `NON_DETERMINISTIC_PYTHON_HASH`) and the synchronized P11 public-jargon firewall (`L0_L4_ARCH`, `DYNAMIC_CLAIMS`, `NULL_TAGGED_CLAIMS`, `LEDGER_VERIFIED`, `BRACKET_RESOLVED`, `CLEAN_COHORT_INTERNAL`, `WAVE_INTERNAL`, `SAP_VERSION_INTERNAL`).

- **Studio**: Cloud `https://danqing.onrender.com` · Local `./scripts/start_studio.sh --restart` (`lsof -tiTCP:8765 -sTCP:LISTEN` safe cleanup only).
- **CI Action**: `uses: owehann/danqing@v1` (`action.yml`).

## 4. Upstream CNS High-Order Visual Recipe Layer & 2-Stage Pipeline (`v2.2.0`)

Before writing plotting code for raw data, **forbid defaulting to plain bar charts, naked boxplots, or single-panel volcanos**. Execute the mandatory 2-stage upstream-to-downstream pipeline:

1. **Stage 0 · Pre-Plot Interception & Routing (`recipes/index.json`)**:
   - Query the canonical 14-recipe registry deterministically:
     ```bash
     python -m danqing.recipe_router --intent "<biological goal>" --columns "col1,col2,..." --mode paper
     ```
   - **If matched**: Recommend the top `recipe_id` and explain its structural advantage before rendering.
   - **If unmatched**: Present **2 elevated CNS structural design options** (specifying coordinate topology, multi-track alignment, and direct labeling) for confirmation before coding.
2. **Stage 1 · Upstream High-Order Render (`recipes/`)**:
   - Execute the recipe CLI with `--data`, optional `--config`, `--mode paper|ppt` (optional `--transparent` in `ppt`), and `--out-prefix` to emit 4 lossless outputs: `.pdf` (`fonttype=42`), `.svg` (`fonttype=none`), `300 DPI .png`, and `.meta.json` using the 7 fixed semantic placeholder HEXes (`#D64045`, `#2B59C3`, `#CBD5E1`, `#2A9D8F`, `#E9C46A`, `#7B2CBF`, `#F4A261`).
   - Dual-mode rules: `--mode paper` enforces `min_eff_pt >= 7.0 pt` (`>= 7.6 pt` median) and **zero subtitle**; `--mode ppt` uses `16:9` widescreen typography (`10.5–15.5 pt`) with optional `--subtitle` (sample size `n` & statistical metric) and `--transparent`.
3. **Stage 2 · Downstream Danqing Precision Pipeline (Unchanged)**:
   - Losslessly remap semantic placeholders to the target journal palette via `danqing_recolor_figure` (`danqing recolor`) -> assemble multi-panel figures via `danqing_compile_layout` -> verify typography, collisions & provenance via `danqing audit-visual` / `danqing_inspect_figure`.

| Tier | `recipe_id` | Replaces | Best Scientific Use |
| :--- | :--- | :--- | :--- |
| **P0** | `butterfly_mirrored_bar` | Grouped bar | Opposing pathway enrichment / bidirectional two-arm contrast |
| **P0** | `multi_group_banded_volcano` | Single volcano | Multi-cluster DE across cell states in one compact panel |
| **P0** | `dual_triangle_heatmap` | Square heatmap | Orthogonal upper/lower matrix metrics (`rho` vs `-log10 P` or Pre vs Post) |
| **P0** | `multi_track_aligned_composite` | Separate dot+bar plots | Ding Lab pixel-locked `[Class Ribbon + Bubbles + Count + Effect CI]` |
| **P0** | `raincloud_diff` | Boxplot / violin | Half-violin KDE + narrow capless box + jittered points + exact `P` |
| **P1** | `faceted_bubble_corr` | Plain corr heatmap | Multi-cohort / external validation faceted bubble matrix |
| **P1** | `fc_fc_diagonal_band` | 2D scatter | Two-contrast `log2FC` concordance & compartmental inversion |
| **P1** | `circular_grouped_bar` | Crowded long bar | Radial polar grouped bars with inter-group gaps & upright labels |
| **P1** | `mantel_network_heatmap` | Isolated heatmap+net | Upper-right corr squares + lower-left Bezier Mantel links |
| **P1** | `density_contour_scatter` | Overplotted scatter | 2D Gaussian KDE contours + crisp outlier target callouts |
| **P1-CNS** | `oncoprint_clinical_trackstack` | Plain patient heatmap | Multi-omic clinical tracks + patient matrix + prevalence + score bar |
| **P1-CNS** | `continuous_spline_hazard` | Hard-cutpoint KM | Cutpoint-free continuous HR spline + 95% CI + aligned density rug |
| **P1-CNS** | `paired_donor_slope_trajectory` | Unpaired pre-post bar | Paired `Pre -> Post` donor slopes + aligned `Delta` shift half-violin |
| **P1-CNS** | `multivariate_forest_ablation` | Single-factor forest | Aligned regression table + Unadjusted vs SOC-Adjusted log-scale forest |

## 5. `/learn-figure` — 6-Step Visual Reference Learning Engine

Whenever a user supplies a CNS paper figure or visual reference screenshot and invokes `/learn-figure`, execute all **6 mandatory steps** (no hardcoded shortcuts, no skipping gates):

1. **Step 1 · Visual Deconstruction**: Output a structured YAML/Markdown breakdown separating **Kept Skeleton** (coordinate topology, multi-track ratios, layer stack `L1 -> Ln`, channel encodings, anti-overlap/direct-label strategy) from **Stripped Content** (hardcoded palette colors, dataset-specific gene/group names, watermarks/decorations).
2. **Step 2 · Generalization & Deduplication**: Define generic `required_columns` / `optional_columns` and tunable parameters; inspect `recipes/index.json` first—if an existing recipe shares the topology, extend it as a config variant instead of duplicating.
3. **Step 3 · Standardized Implementation**: Inherit `recipes/core/theme_danqing.py` (or `theme_danqing.R`), use only the 7 semantic placeholder HEXes, honor `--mode paper|ppt` typography and lossless vector export, and write to `recipes/<category>/<recipe_id>.(py|R)`.
4. **Step 4 · Extreme Synthetic Stress-Test**: Add a boundary case to `recipes/tests/generate_synthetic_data.py` containing **30+ char labels, skewed distributions, explicit `NaN` values, and dense point overlaps**, and run both `--mode paper` and `--mode ppt`.
5. **Step 5 · Automated & Visual Gate (Hard Block)**: Run `recipes/tests/run_recipe_gate.py` (verifying zero clipping, zero text collisions, pixel-aligned shared axes, editable `<text>` in SVG/PDF, semantic placeholder presence, `danqing_recolor_figure` round-trip, and `audit-visual` `VISUAL-CLEAN`) AND visually inspect the rendered PNG. **Any failure blocks registry commit** until fixed and re-verified.
6. **Step 6 · Registry Commit & Report**: Append the validated entry to `recipes/index.json` (`"verified": true`) and report the structural summary, stress-test preview, new `recipe_id`, and CLI invocation.

---

## V-Deep Print Physics & 4-Modality `180 mm` Multi-Panel Plate Engine

For submission-grade *Nature / Cell / Science* multi-panel figures (`89 / 120 / 180 mm` physical print grid, `Helvetica Neue` / `Arial`, Regular axis titles, `0.45 pt` hairlines, OKLCH fill-stroke decoupling, italic *P* `× 10⁻ⁿ`), combine **all 4 modalities** via `danqing.plate_composer` (`Typst`) and audit against real-journal vector PDFs via `danqing.nature_prior.audit_pdf_against_journal_prior()`:

1. **Modality 1 · Quantitative Data Panels**: Route full-cohort genomic/clinical matrices to R `ComplexHeatmap` + `circlize` (`recipes/genomics/oncoprint_clinical_trackstack.R`), statistical multi-panel plates to R `ggplot2` + `patchwork` (`recipes/core/theme_danqing.R`), and Python-native scRNA/spatial plots to `--profile nature|cell` (`recipes/core/theme_danqing.py`).
2. **Modality 2 · Programmatic Vector Diagrams**: Generate Euler/Venn cohorts (`render_euler_venn_svg`), multimodal AI architectures (`render_neural_multimodal_svg`), and cross-validation pipelines (`render_cv_pipeline_svg`) as 100% editable vector SVGs.
3. **Modality 3 · BioRender-Style Biological Workflows**: Embed pure-vector CC-0 **Bioicons** SVGs (`mouse`, `dna`, `cell_group`, `tube`, `facs`) or zero-text isolated biological sprites (`schematic_engine.py` / `biorender-illustration`) inside `render_biorender_workflow_svg` with crisp vector arrows & Helvetica typography (never let diffusion models render text or data axes).
4. **Modality 4 · Gate G0 Evidence Shield**: Embed real user microscopy/CT/pathology TIFF/PNG assets only; when raw experimental images are absent, render honest dashed schematic/evidence slots — never fabricate patient scans or microscopy.
5. **180 mm Spine-Locked Assembly**: Compose all panels via `compose_typst_plate()` into a lossless vector PDF + 300-DPI PNG, then run `audit_pdf_against_journal_prior(pdf_path, profile="nature"|"cell")` + `compute_saliency_focus_score(png_path)`.

---

## Dual-Capability Law: Autonomous Editorial Redesign vs Strict 1:1 Replication (`v2.2.0`, 29 Recipes)

Danqing natively executes **two distinct, explicitly separated production modes** so editorial creativity never masks technical blind spots:

1. **Mode A · Autonomous Editorial Redesign (`--profile nature` / `cell`, default on raw user tables)**:
   - When given raw multi-omics/clinical tables without a mandatory published template, route via `recipes/index.json` (`29` verified CNS recipes), optimize statistical clarity, OKLCH color restraint, and 180 mm plate hierarchy, and assemble via `compose_nature_plate`.
2. **Mode B · Strict 1:1 Source-Data Replication (`--profile replicate`, Zero-Substitution Law)**:
   - Mandatory whenever the user provides a published reference figure and its primary source data and requests **1:1 replication**.
   - **Strict Invariants**:
     - **Zero Chart-Type Substitution**: Never swap a target trackstack, horizontal compartment heatmap, compact KM curve, or symmetric violin for a different recipe.
     - **Zero Axis Transposition & Zero Silent Subsampling**: Preserve exact orientation (`stacked_compartment_trajectory_heatmap` for horizontal `D/J/I/C × N_TFs` bands), exact feature/sample counts (e.g., all 87 regulons, all 67 TFs, all 25 TERTp tumors), exact bolded focal labels, and exact target color channels via config overrides (`cmap`, `group_colors`, `series_colors`, `curve_colors`, `bold_col_labels`, `bold_features`).
     - **Honest Data-Boundary Disclosure**: If a specific sub-panel or track (e.g., raw `.bw` ChIP-seq signal, single-cell `.h5ad` coordinates, or an unpublished RNA track) is absent from the source tables, report the missing input explicitly rather than fabricating coordinates or silently swapping in another table.
