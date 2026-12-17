---
name: danqing
description: >-
  Generate publication-ready scientific figures from raw data via 29 CNS visual recipes
  (`danqing recipes`, `danqing plot`, Web Plot Studio), losslessly recolor vector PDF/SVG,
  audit visual/typography/data-integrity hygiene (`audit-visual`, SHA-256 provenance lock),
  and compile multi-panel layouts or manuscript bundles via 20 MCP tools and 12 CLI subcommands.
---

# Danqing (丹青) — Scientific Figure & Visual Forensics Skill (v3.0)

**Author**: Xinyin Han (`@owehann`) · **License**: Apache-2.0

## 1. Two-Stage Plotting Workflow (Mandatory)
1. **Stage 1 — Plot from Data (`danqing recipes` / `danqing plot` / Web Plot Studio)**:
   - Never default to plain grouped bars, naked boxplots, or `PIL.paste` stitch scripts.
   - Discover & render via `danqing recipes --query "<intent>"` -> `danqing plot <recipe_id> --data INPUT.csv --mode paper|ppt --out-prefix OUT`, or MCP `danqing_recipes` -> `danqing_plot`.
   - Every recipe emits `.pdf` (`fonttype=42`), `.svg` (`fonttype=none`), 300 DPI `.png`, `.meta.json`, AND a SHA-256-sealed `<out>.png.canvas.json` (`unified_v2.1`).
   - For custom Matplotlib figures, always export via `danqing.mpl.savefig_verified(fig, path, target_w_in=..., strict=True)` with `bind_claim(ax, ...)` so `output_sha256` and live vector checks are sealed.
2. **Stage 2 — Recolor, Layout & Hard Gate**:
   - Losslessly apply verified journal palettes (`danqing_match_manuscript_palettes` -> `danqing_recolor_figure`), compile multi-panel grids (`danqing_compile_layout`), and run `danqing audit-visual --scripts ... --figures-dir ... --fail-on-anomaly` (or MCP `danqing_audit_visual` / `danqing_verify_bundle`).
   - Any PNG lacking a matching SHA-256 `.canvas.json` fails closed (`MISSING_DANQING_PROVENANCE` / `CANVAS_PNG_TAMPERED_OR_PIL_PASTE_BYPASS`).

## 2. MCP Tools (`danqing_mcp`, 20) & CLI (`12`)
- **Data-to-Figure**: `danqing_recipes`, `danqing_plot`, `danqing_audit_visual`, `danqing_verify_bundle`.
- **Style & Recolor**: `danqing_open_studio`, `danqing_inspect_figure`, `danqing_match_manuscript_palettes`, `danqing_recolor_figure`, `danqing_list_palettes`, `danqing_list_styles`.
- **Layout, Tables & Forensics**: `danqing_compile_layout`, `danqing_audit_layout`, `danqing_compile_table`, `danqing_audit_table`, `danqing_audit_cross_modal`, `danqing_audit_manuscript`, `danqing_compile_manuscript`, `danqing_verify_certificate`.
- **CLI**: `danqing {recipes, plot, inspect, recolor, compile-layout, audit-table, audit-cross-modal, audit-manuscript, compile-manuscript, verify-cert, audit-visual, audit-vlm}`.

## 3. Visual Integrity Red-Lines
- Projected font floor `>= 7.0 pt` (`median >= 7.6 pt`), `bold_ratio <= 75%`, zero text/artist collisions, zero `COLORBAR_CLIPPING_WITHOUT_EXTEND`, zero `EXTREME_PANEL_ASPECT_RATIO`, zero `UNDISCLOSED_DATA_CLIPPING`.
- Schematics: `generate_entity_sprite(..., strict_no_glyph_fallback=True)` blocks silent fallback glyphs; never present degraded glyph placeholders as BioRender art.
- Zero internal audit jargon on canvases.

## 5. Extended Guides (Read On Demand)
- Full 29-recipe routing, `/learn-figure` 6-step protocol & semantic color table: [RECIPE_AND_LEARN_GUIDE.md](skills/danqing/references/RECIPE_AND_LEARN_GUIDE.md)
- Detailed typography, collision & statistical graphics rules: [publication_visual_gates.md](skills/danqing/references/publication_visual_gates.md)
- Visual Insight KB cards: [visual_insight_kb.md](skills/danqing/references/visual_insight_kb.md)
