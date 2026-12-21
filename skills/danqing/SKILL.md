---
name: danqing
description: >-
  Generate publication-ready scientific figures from raw data via 29 CNS visual recipes
  (`danqing recipes`, `danqing plot`, Web Plot Studio), losslessly recolor vector PDF/SVG,
  audit visual/typography/data-integrity hygiene (`audit-visual`, SHA-256 provenance lock),
  and compile multi-panel layouts or manuscript bundles via 20 MCP tools and 12 CLI subcommands.
---

# Danqing (丹青) — Scientific Figure & Visual Forensics Skill (v3.3)

**Author**: Xinyin Han (`@owehann`) · **License**: Apache-2.0

## 1. Two-Stage Plotting Workflow (Mandatory)
1. **Stage 1 — Plot from Data (`danqing recipes` / `danqing plot` / Plot Studio)**:
   - Never default to plain grouped bars, naked boxplots, or `PIL.paste` stitches.
   - Discover & render via `danqing recipes --query "<intent>"` -> `danqing plot <recipe_id> --data INPUT.csv --mode paper|ppt --out-prefix OUT` (or MCP `danqing_recipes` -> `danqing_plot`).
   - Emit `.pdf` (`fonttype=42`), `.svg` (`fonttype=none`), 300 DPI `.png`, `.meta.json`, AND SHA-256-sealed `<out>.png.canvas.json`.
   - Custom Matplotlib: export via `danqing.mpl.savefig_verified(fig, path, target_w_in=..., strict=True)` + `bind_claim(ax, ...)`.
2. **Stage 2 — Recolor, Layout & Hard Gate**:
   - Losslessly recolor (`danqing_match_manuscript_palettes` -> `danqing_recolor_figure`), compile grids (`danqing_compile_layout`), and run `danqing audit-visual --scripts ... --figures-dir ... --fail-on-anomaly` + `verify-slides-sync`. Missing/tampered `.canvas.json` fails closed (`MISSING_DANQING_PROVENANCE` / `CANVAS_PNG_TAMPERED_OR_PIL_PASTE_BYPASS`).

## 2. Parallel Execution DAG & Multi-Plate Rendering
- **Triad DAG**: Stage A (5-way read-only ∥ incl. `audit-visual`) → Stage B (serial `freeze → evidence_bundle`) → Stage C (3-way ∥) → Stage D (last-write `wenshu ship-gate`).
- **Concurrency Rules**: `audit-visual` (`ProcessPool` for PDFium vectors + `ThreadPool` for scripts/PNGs) and `verify-slides-sync` run parallel by default (`--serial` debug), sorted deterministically. Render multi-plate decks in parallel (CPU-core throttled); ban serial single-thread render loops.

## 3. MCP Tools (`danqing_mcp`, 20) & CLI
- **Data-to-Figure**: `danqing_recipes`, `danqing_plot`, `danqing_audit_visual`, `danqing_verify_bundle`.
- **Style & Recolor**: `danqing_open_studio`, `danqing_inspect_figure`, `danqing_match_manuscript_palettes`, `danqing_recolor_figure`, `danqing_list_palettes`, `danqing_list_styles`.
- **Layout, Tables & Forensics**: `danqing_compile_layout`, `danqing_audit_layout`, `danqing_compile_table`, `danqing_audit_table`, `danqing_audit_cross_modal`, `danqing_audit_manuscript`, `danqing_compile_manuscript`, `danqing_verify_certificate`.

## 4. Visual Integrity Red-Lines & Guides
- `eff_pt >= 7.0 pt` (`median >= 7.6 pt`), `bold_ratio <= 75%`, zero collisions/overflow, `strict_no_glyph_fallback=True`, zero internal audit jargon on canvases.
- Recipes & `/learn-figure`: [references/RECIPE_AND_LEARN_GUIDE.md](references/RECIPE_AND_LEARN_GUIDE.md) | Gates: [references/publication_visual_gates.md](references/publication_visual_gates.md) | KB: [references/visual_insight_kb.md](references/visual_insight_kb.md)
