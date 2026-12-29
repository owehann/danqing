# Danqing Rules & Visual Red-Lines (v3.7.0)

## 1. Port Safety
- **Never** run `lsof -ti :8765 | xargs kill -9`; use `./scripts/start_studio.sh --restart` or `lsof -tiTCP:8765 -sTCP:LISTEN | xargs kill -9 2>/dev/null || true`.

## 2. Provenance, Probes, Sync & Parallelism (v3.6.2)
- **No Raw Matplotlib / `PIL.paste`**: Render via `danqing plot` (35 recipes) or `savefig_verified(..., strict=True)` sealed with `.canvas.json` (`output_sha256`, `panel_layout`, `axes_centers`, `scatter_combined_stats`, `typography_mode`, `render_truth_probes`, `anti_toy_slop`). Block `BARE_SAVEFIG_WITHOUT_VERIFIED`, `CLIPPING_GATE_DISABLED`, `HARDCODED_STAT_LITERAL_IN_PLOT`, `MISSING_DANQING_PROVENANCE`, `CANVAS_PNG_TAMPERED_OR_PIL_PASTE_BYPASS`.
- **Probes & Sync**: Block `BLANK_DATA_PANEL_DETECTED`, `PLOTTED_N_VS_LABEL_MISMATCH`, `UNLABELED_NAN_CELLS_ON_DIVERGING_HEATMAP`, `SCALEBAR_TEXT_CLIPPED_OUTSIDE_AXES`, `HOLLOW_CLAIM_BINDING`, vacuous M4/M5; `verify_pptx_media_sync` (`STALE_PPTX_EMBEDDED_MEDIA`) + `verify-slides-sync --pptx` `0 px` ROI + `scan_slide_pixel_sentinels` (dark invert + piecewise-constant strip) + `2x2` sheets.
- **Parallel DAG**: A ∥ (`audit-visual`) → B (`freeze`) → C ∥ → D (`ship-gate`).

## 3. Typography, Geometry & Statistical Honesty (v3.6.2)
- **Typography**: `eff_pt >= 7.0 pt` min, `median >= 7.6 pt`, `bold_ratio <= 75%`; `print_dense_cell` (`5.5/6.0 pt`) strictly gated to `target_width_in <= 7.25 in` (`PRINT_DENSE_MODE_ON_WIDE_SLIDE_FORBIDDEN`); `DejaVu Sans` first (`∥, ⊕, ⇒, ⊥`); block `CJK_OR_FALLBACK_FONT_ON_ENGLISH_CANVAS`.
- **Recipe & Geometry**: Audit `danqing_recipe_whitelist` (`UNKNOWN_DANQING_RECIPE_ID`); block `VECTOR_CELL_TEXT_OVERFLOW` (`>0.5 pt`), `LEGEND_DATA_CURVE_OCCLUSION`, `SPINE_MARKER_BISECTION` (`<0.85*r`), `LEGEND_COLOR_PARITY_MISMATCH`, `BLIND_LABEL_SLICE_TRUNCATION`, `VACUOUS_BIND_CLAIM_ON_UNPLOTTED_ENTITY`.
- **Statistical Integrity**: Zero non-zero bar baselines; `% <= 100%`; signed polar `r = 0`; block `RELAXED_FDR_010_HIGHLIGHT`, `ZERO_ROUNDED_PVALUE_TEXT`, `COLORBAR_CLIPPING_WITHOUT_EXTEND`, `EXTREME_PANEL_ASPECT_RATIO`, `UNDISCLOSED_DATA_CLIPPING`, `OPPOSITE_POLARITY_PAINTED_AS_CONFIRMED`, `RETROACTIVE_CONTROL_HARKING`, `MIXED_METRIC_ON_SAME_AXIS`, `MIXED_UNIT_SINGLE_AXIS`, `UNCENTERED_DIVERGING_HEATMAP_NORM`, `HARDCODED_SYNTHETIC_SE_FORMULA`, `UNDISCLOSED_CROSS_PANEL_CUTPOINT_SWITCH`, `LABEL_ENTITY_PURITY_MISMATCH`, `LEGEND_COUNT_VS_PLOTTED_MARKERS_MISMATCH`, `COLORBAR_AXIS_DIRECTION_MISMATCH`, `SPARSE_MAIN_DIRECTORY_PANEL`.

## 4. 2-Stage Contract, Anti-Toy, `FigureSpec` & Voice
- **Stage 1→2**: Emit `.pdf` (`fonttype=42`), `.svg` (`fonttype=none`), 300-DPI `.png`, `.meta.json`, `.canvas.json` with semantic HEXes (`#D64045`, `#2B59C3`, `#CBD5E1`, `#2A9D8F`, `#E9C46A`, `#7B2CBF`, `#F4A261`) → `recolor` → `compile-layout` → `audit-visual`.
- **Anti-Toy & Cell 2026**: `audit_anti_toy_slop` wired in `mpl.py` (`>1.20x` split-bar, strict sci offset), `audit_svg_hollow_containers` wired in `inspect_svg_canvas`; `VisualDesignBrief`, `Mimic-with-Guardrails`, `bio_primitives`+`math_svg`, `compile_figure_spec`, `export_figure_spec_to_drawio`, `COORDINATE_INJECTION_FORBIDDEN`.
- **Voice**: `paper` zero subtitle; `ppt` subtitle+`--transparent`; ban `>1` Main UMAP+DotPlot; `strict_no_glyph_fallback=True`; ban `(Honest)`, `Kill-Shot`, `Prosecutor`, `Anti-Leniency`, `Clean7`, `Admissible`, `Wave`, `SAP v*`, `L0-L4`, `Ledger-Verified`.
