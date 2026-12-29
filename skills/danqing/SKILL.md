---
name: danqing
description: >-
  Generate publication-ready scientific figures from raw data via 35 CNS visual recipes
  (`danqing recipes`, `danqing plot`, Web Plot Studio) & Cell 2026 bio-computational vector
  primitives (`bio_primitives`, `math_svg`, `FigureSpec`), losslessly recolor vector PDF/SVG,
  audit visual/typography/lexicon/data-integrity hygiene (`audit-visual`, SHA-256 provenance),
  and compile layouts or manuscript bundles via 20 MCP tools and 13 CLI subcommands.
---

# Danqing (丹青) — Scientific Figure & Visual Forensics Skill (v3.6)

**Author**: Xinyin Han (`@owehann`) · **License**: Apache-2.0

## 1. Two-Stage Plotting & Cell 2026 Craft
1. **Stage 1 — Plot (`danqing recipes` / `danqing plot` / Plot Studio)**:
   - Never default to plain bars, naked boxplots, or `PIL.paste`. Discover via `danqing recipes --query "<intent>"` -> `danqing plot <recipe_id> --data INPUT.csv --mode paper|ppt --out-prefix OUT` (35 recipes, incl. `broken_axis_scaling_law`, `split_scale_zero_hbar`, `detached_zero_log_heatmap`, `radial_callout_embedding`).
   - Emit `.pdf` (`fonttype=42`), `.svg` (`fonttype=none`), 300 DPI `.png`, `.meta.json`, SHA-256 `.canvas.json`. Custom Matplotlib uses `savefig_verified(..., strict=True)` + `bind_claim(ax, ...)`.
   - **Design Brief & Anti-Toy Craft**: Lock 4-question `VisualDesignBrief` (`validate_visual_design_brief`); inspect 4× refs & gate via `audit_anti_toy_slop`, `audit_svg_hollow_containers`, Cold Critic (`0 CRIT/0 HIGH`). Use `bio_primitives` (Matryoshka staircase, 3D manifolds, visor agents, latency DAG), `math_svg`, `validate_visual_lexicon`.
2. **Stage 2 — Recolor, Layout & Hard Gate**:
   - Losslessly recolor (`danqing_match_manuscript_palettes` -> `danqing_recolor_figure`), compile grids (`danqing_compile_layout`), and run `danqing audit-visual --scripts ... --figures-dir ... --fail-on-anomaly` + `verify-slides-sync`. Missing/tampered `.canvas.json` fails closed (`MISSING_DANQING_PROVENANCE` / `CANVAS_PNG_TAMPERED_OR_PIL_PASTE_BYPASS`).

## 2. Parallel Execution DAG
- **Triad DAG**: Stage A (5-way read-only ∥ incl. `audit-visual`) → Stage B (`freeze → evidence_bundle`) → Stage C (3-way ∥) → Stage D (`wenshu ship-gate`).
- `audit-visual` (`ProcessPool`/`ThreadPool`) and `verify-slides-sync` run parallel by default (`--serial` debug); render multi-plate decks in parallel.

## 3. MCP Tools (`danqing_mcp`, 20) & CLI (13)
- **Plot & Audit**: `danqing_recipes`, `danqing_plot`, `danqing_audit_visual`, `danqing_verify_bundle`, `danqing_inspect_figure`.
- **Style & Recolor**: `danqing_open_studio`, `danqing_match_manuscript_palettes`, `danqing_recolor_figure`, `danqing_list_palettes`, `danqing_list_styles`.
- **Layout & Tables**: `danqing_compile_layout`, `danqing_audit_layout`, `danqing_compile_table`, `danqing_audit_table`, `danqing_audit_cross_modal`, `danqing_audit_manuscript`, `danqing_compile_manuscript`, `danqing_verify_certificate`.

## 4. Red-Lines & Guides
- `eff_pt >= 7.0 pt` (`median >= 7.6 pt`, or `typography_mode="print_dense_cell"` for 174 mm Cell/Nature schematics), `bold_ratio <= 75%`, zero collisions/overflow, `strict_no_glyph_fallback=True`, zero internal jargon.
- Guides: [references/RECIPE_AND_LEARN_GUIDE.md](references/RECIPE_AND_LEARN_GUIDE.md) | [references/publication_visual_gates.md](references/publication_visual_gates.md) | [references/visual_insight_kb.md](references/visual_insight_kb.md)
