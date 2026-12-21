# Danqing Rules & Publication Visual Red-Lines (v3.3.1)

## 1. Local Server Port Safety (Mandatory)
- **Never** run `lsof -ti :8765 | xargs kill -9`; restart Studio via `./scripts/start_studio.sh --restart` or `lsof -tiTCP:8765 -sTCP:LISTEN | xargs kill -9 2>/dev/null || true`.

## 2. Provenance, Integrity, Sync & Parallelism (v3.3.1)
- **No Raw Matplotlib / `PIL.paste` Bypass**: Render via `danqing plot` (31 recipes) or `savefig_verified(..., strict=True)` sealed with `<out>.canvas.json` (`output_sha256`, `panel_layout`, `axes_centers`, `cutpoint_records`, `legends`). Post-save edits, unverified PNGs, or duplicate hashes fail `audit-visual` (`MISSING_DANQING_PROVENANCE`, `CANVAS_PNG_TAMPERED_OR_PIL_PASTE_BYPASS`).
- **Live Slides Sync (`verify-slides-sync`)**: Shift-invariant ink diff vs 300-DPI plates must be `0 px` (`STALE_LIVE_SLIDE_IMAGE`).
- **Parallel DAG**: Stage A ∥ (`audit-visual`) → Stage B (`freeze`) → Stage C ∥ → Stage D (`ship-gate`). Audit plates in parallel (`ProcessPool` PDFium vectors, `ThreadPool` raster/SHA/AST, `--serial` debug) & render multi-plate decks in parallel (CPU-throttled, sorted merge).

## 3. Projected Typography, Geometry & Statistical Honesty (v3.3.1)
- **Typography**: `eff_pt >= 7.0 pt` min, `median >= 7.6 pt`, `bold_ratio <= 75%` (vector PDF/SVG/canvas); `DejaVu Sans` first for math (`∥, ⊕, ⇒, ⊥`); block CJK fallback (`CJK_OR_FALLBACK_FONT_ON_ENGLISH_CANVAS`).
- **Recipe & Geometry**: Audit `danqing_recipe_whitelist` (`UNKNOWN_DANQING_RECIPE_ID`); block `VECTOR_CELL_TEXT_OVERFLOW` (`>0.5 pt`), `LEGEND_DATA_CURVE_OCCLUSION`, `SPINE_MARKER_BISECTION` (`<0.85*r`), `LEGEND_COLOR_PARITY_MISMATCH`, `BLIND_LABEL_SLICE_TRUNCATION`, `VACUOUS_BIND_CLAIM_ON_UNPLOTTED_ENTITY`.
- **Statistical Integrity**:
  - Zero non-zero bar baselines; `% <= 100%`; signed polar `r = 0` ring; block `RELAXED_FDR_010_HIGHLIGHT`, `ZERO_ROUNDED_PVALUE_TEXT`, `COLORBAR_CLIPPING_WITHOUT_EXTEND`, `EXTREME_PANEL_ASPECT_RATIO`, `UNDISCLOSED_DATA_CLIPPING`.
  - Block `OPPOSITE_POLARITY_PAINTED_AS_CONFIRMED`, `RETROACTIVE_CONTROL_HARKING`, `MIXED_METRIC_ON_SAME_AXIS` (incl. dual-metric labels e.g. `"Cohen's d / Hedges' g"`), `HARDCODED_SYNTHETIC_SE_FORMULA`, `UNDISCLOSED_CROSS_PANEL_CUTPOINT_SWITCH`, `LABEL_ENTITY_PURITY_MISMATCH`, `LEGEND_COUNT_VS_PLOTTED_MARKERS_MISMATCH`, `COLORBAR_AXIS_DIRECTION_MISMATCH`, `SPARSE_MAIN_DIRECTORY_PANEL`.
  - Use `bind_claim(ax, ...)`, `check_figure_collisions(fig)`, zero overflow (`>1.5 px`), brightfield `L >= 95` / `|ΔL| <= 22` (skip charts/heatmaps).

## 4. 2-Stage Contract, Schematics & Public Voice
- **Stage 1 -> 2**: Emit `.pdf` (`fonttype=42`), `.svg` (`fonttype=none`), 300 DPI `.png`, `.meta.json`, `.canvas.json` with semantic HEXes (`#D64045`, `#2B59C3`, `#CBD5E1`, `#2A9D8F`, `#E9C46A`, `#7B2CBF`, `#F4A261`) -> `danqing_recolor_figure` -> `danqing_compile_layout` -> `audit-visual`.
- **Dual Mode**: `paper` zero subtitle + `eff_pt >= 7.0`; `ppt` concise subtitle + `--transparent`. Ban `>1` Main-Fig UMAP+DotPlot & text-card Main Figs.
- **Schematics & Voice**: `strict_no_glyph_fallback=True`; ban internal tokens (`(Honest)`, `Kill-Shot`, `Prosecutor`, `Anti-Leniency`, `Clean7`, `Admissible`, `Wave`, `SAP v*`, `L0-L4`, `Ledger-Verified`).
