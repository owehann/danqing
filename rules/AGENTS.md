# Danqing Rules & Publication Visual Red-Lines (v3.6.0)

## 1. Port Safety
- **Never** run `lsof -ti :8765 | xargs kill -9`; use `./scripts/start_studio.sh --restart` or `lsof -tiTCP:8765 -sTCP:LISTEN | xargs kill -9 2>/dev/null || true`.

## 2. Provenance, Probes, Sync & Parallelism (v3.6.0)
- **No Raw Matplotlib / `PIL.paste`**: Render via `danqing plot` (35 recipes, Cell 2026) or `savefig_verified(..., strict=True)` sealed with `<out>.canvas.json` (`output_sha256`, `panel_layout`, `axes_centers`, `cutpoint_records`, `legends`, `render_truth_probes`). AST blocks `BARE_SAVEFIG_WITHOUT_VERIFIED`, `CLIPPING_GATE_DISABLED`, `HARDCODED_STAT_LITERAL_IN_PLOT`, `MISSING_DANQING_PROVENANCE`, `CANVAS_PNG_TAMPERED_OR_PIL_PASTE_BYPASS`.
- **Probes & Sync**: Block `BLANK_DATA_PANEL_DETECTED`, `PLOTTED_N_VS_LABEL_MISMATCH`, `UNLABELED_NAN_CELLS_ON_DIVERGING_HEATMAP`, `SCALEBAR_TEXT_CLIPPED_OUTSIDE_AXES`, `HOLLOW_CLAIM_BINDING`, vacuous M4/M5; `verify-slides-sync` `0 px` (`STALE_LIVE_SLIDE_IMAGE`) + `scan_slide_pixel_sentinels` (`EDGE_CLIP`/`HOLLOW_SLIDE`) + `2x2` sheets.
- **Parallel DAG**: A ∥ (`audit-visual`) → B (`freeze`) → C ∥ → D (`ship-gate`).

## 3. Typography, Geometry & Statistical Honesty (v3.6.0)
- **Typography**: `eff_pt >= 7.0 pt` min, `median >= 7.6 pt`, `bold_ratio <= 75%`; `DejaVu Sans` first (`∥, ⊕, ⇒, ⊥`); block `CJK_OR_FALLBACK_FONT_ON_ENGLISH_CANVAS`.
- **Recipe & Geometry**: Audit `danqing_recipe_whitelist` (`UNKNOWN_DANQING_RECIPE_ID`); block `VECTOR_CELL_TEXT_OVERFLOW` (`>0.5 pt`), `LEGEND_DATA_CURVE_OCCLUSION`, `SPINE_MARKER_BISECTION` (`<0.85*r`), `LEGEND_COLOR_PARITY_MISMATCH`, `BLIND_LABEL_SLICE_TRUNCATION`, `VACUOUS_BIND_CLAIM_ON_UNPLOTTED_ENTITY`.
- **Statistical Integrity**: Zero non-zero bar baselines; `% <= 100%`; signed polar `r = 0`; block `RELAXED_FDR_010_HIGHLIGHT`, `ZERO_ROUNDED_PVALUE_TEXT`, `COLORBAR_CLIPPING_WITHOUT_EXTEND`, `EXTREME_PANEL_ASPECT_RATIO`, `UNDISCLOSED_DATA_CLIPPING`, `OPPOSITE_POLARITY_PAINTED_AS_CONFIRMED`, `RETROACTIVE_CONTROL_HARKING`, `MIXED_METRIC_ON_SAME_AXIS`, `MIXED_UNIT_SINGLE_AXIS`, `UNCENTERED_DIVERGING_HEATMAP_NORM`, `HARDCODED_SYNTHETIC_SE_FORMULA`, `UNDISCLOSED_CROSS_PANEL_CUTPOINT_SWITCH`, `LABEL_ENTITY_PURITY_MISMATCH`, `LEGEND_COUNT_VS_PLOTTED_MARKERS_MISMATCH`, `COLORBAR_AXIS_DIRECTION_MISMATCH`, `SPARSE_MAIN_DIRECTORY_PANEL`.

## 4. 2-Stage Contract, Mimic, `FigureSpec`, Anti-Toy & Voice
- **Stage 1→2**: Emit `.pdf` (`fonttype=42`), `.svg` (`fonttype=none`), 300-DPI `.png`, `.meta.json`, `.canvas.json` with semantic HEXes (`#D64045`, `#2B59C3`, `#CBD5E1`, `#2A9D8F`, `#E9C46A`, `#7B2CBF`, `#F4A261`) → `danqing_recolor_figure` → `danqing_compile_layout` → `audit-visual`.
- **Design Brief, Anti-Toy & Cell 2026**: Validate `VisualDesignBrief`; enforce `audit_anti_toy_slop`, `audit_svg_hollow_containers` + Cold Visual Critic (`0 CRIT/0 HIGH`); use `reference_mimic` (`Mimic-with-Guardrails`, `evaluate_mimic_reproduction`), `bio_primitives`+`math_svg`, `validate_visual_lexicon`, `FigureSpec` (`compile_figure_spec`, `export_figure_spec_to_drawio`, `COORDINATE_INJECTION_FORBIDDEN`, `inspect_svg_canvas`).
- **Dual Mode & Voice**: `paper` zero subtitle + `eff_pt>=7.0`; `ppt` subtitle + `--transparent`; ban `>1` Main-Fig UMAP+DotPlot & text-card Figs; `strict_no_glyph_fallback=True`; ban `(Honest)`, `Kill-Shot`, `Prosecutor`, `Anti-Leniency`, `Clean7`, `Admissible`, `Wave`, `SAP v*`, `L0-L4`, `Ledger-Verified`.
