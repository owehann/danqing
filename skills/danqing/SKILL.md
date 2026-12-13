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
  Returns tiered verdict `VISUAL-CLEAN` or `VISUAL-REJECTED`. See [references/publication_visual_gates.md](references/publication_visual_gates.md) for all P5 rules (`eff_pt`, `bold_ratio`, statistical graphics honesty, `DejaVu Sans` math fallback, `IQR >= 12` microscopy guard, and blank-margin crop limits).
- **Visual Insight KB & Read-Only Domain Grounding (`danqing.visual_kb`)**: Pass `--evidence-bundle evidence_bundle.json` (or `domain_knowledge_context.json`) to `audit-visual` to verify canonical `bundle_sha256` / `kb_sha256` integrity, and call `query_visual_insights()` / `build_figure_grounding_brief()` across the 11 curated cards (including CompBio/ML Pareto trade-offs, component ablations, and multi-dataset rank-stability benchmarks) to map plotting challenges to CNS-grade visual solutions without mutating claims. See [references/visual_insight_kb.md](references/visual_insight_kb.md).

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
