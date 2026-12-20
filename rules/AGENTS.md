# Danqing Rules & Publication Visual Red-Lines (v3.3)

## 1. Local Server Port Safety (Mandatory)
- **Never** run `lsof -ti :8765 | xargs kill -9` (kills client IPC sockets).
- Restart Studio via `./scripts/start_studio.sh --restart` or `lsof -tiTCP:8765 -sTCP:LISTEN | xargs kill -9 2>/dev/null || true`.

## 2. Provenance, Vector/Pixel Integrity & Sync Lock (v3.3)
- **No Raw Matplotlib / `PIL.paste` Bypass**: Generate manuscript/slide figures via `danqing plot` (31 recipes) or `danqing.mpl.savefig_verified(..., strict=True)` sealed with `<out>.canvas.json` (`output_sha256`, `panel_layout`, `axes_centers`, `cutpoint_records`, `legends`).
- Post-save edits (`PIL.Image.paste`), unverified PNGs, or duplicate heatmap hashes fail `audit-visual --figures-dir` and `danqing_verify_bundle` (`MISSING_DANQING_PROVENANCE`, `CANVAS_PNG_TAMPERED_OR_PIL_PASTE_BYPASS`).
- **Live Slides Zero-Pixel Sync (`danqing verify-slides-sync`)**: Shift-invariant ink diff vs local 300-DPI plates must be `0 px` (`STALE_LIVE_SLIDE_IMAGE`).

## 3. Projected Typography, Pixel Geometry & Statistical Honesty (v3.3)
- **Font Floor & Selective Bold**: `eff_pt >= 7.0 pt` min, `median >= 7.6 pt`, `bold_ratio <= 75%`; `DejaVu Sans` first for Unicode math (`∥, ⊕, ⇒, ⊥`); block CJK fallback fonts on English PDFs (`CJK_OR_FALLBACK_FONT_ON_ENGLISH_CANVAS`).
- **Vector/Pixel Geometry Locks**: Block `VECTOR_CELL_TEXT_OVERFLOW` (`> 0.5 pt`), `LEGEND_DATA_CURVE_OCCLUSION`, `SPINE_MARKER_BISECTION` (`< 0.85 * r`), `LEGEND_COLOR_PARITY_MISMATCH`, `BLIND_LABEL_SLICE_TRUNCATION`, `VACUOUS_BIND_CLAIM_ON_UNPLOTTED_ENTITY`.
- **Statistical & Semantic Integrity**:
  - Zero non-zero bar baselines; `%` axes `<= 100%`; signed polar plots need `r = 0` ring; block `RELAXED_FDR_010_HIGHLIGHT`, `ZERO_ROUNDED_PVALUE_TEXT`, `COLORBAR_CLIPPING_WITHOUT_EXTEND`, `EXTREME_PANEL_ASPECT_RATIO`, `UNDISCLOSED_DATA_CLIPPING`.
  - Block semantic violations: `OPPOSITE_POLARITY_PAINTED_AS_CONFIRMED`, `RETROACTIVE_CONTROL_HARKING`, `MIXED_METRIC_ON_SAME_AXIS`, `HARDCODED_SYNTHETIC_SE_FORMULA`, `UNDISCLOSED_CROSS_PANEL_CUTPOINT_SWITCH`, `LABEL_ENTITY_PURITY_MISMATCH`, `LEGEND_COUNT_VS_PLOTTED_MARKERS_MISMATCH`, `COLORBAR_AXIS_DIRECTION_MISMATCH`, `SPARSE_MAIN_DIRECTORY_PANEL`.
  - Bind claims via `bind_claim(ax, claim_id, ...)`; run `check_figure_collisions(fig)`; enforce zero overflow (`> 1.5 px`) and brightfield microscopy luminance continuity (`L >= 95`, `|ΔL| <= 22`, skipping heatmaps/scorecards/vector charts).

## 4. 2-Stage Semantic Contract, Schematics & Public Voice
- **Stage 1 -> Stage 2**: Recipes emit `.pdf` (`fonttype=42`), `.svg` (`fonttype=none`), 300 DPI `.png`, `.meta.json`, `.canvas.json` using semantic HEXes (`#D64045`, `#2B59C3`, `#CBD5E1`, `#2A9D8F`, `#E9C46A`, `#7B2CBF`, `#F4A261`) for lossless `danqing_recolor_figure` -> `danqing_compile_layout` -> `audit-visual`.
- **Dual Mode**: `paper` enforces zero subtitle and `eff_pt >= 7.0`; `ppt` permits concise statistical subtitle + `--transparent` PNG. Ban `> 1` Main-Figure UMAP+DotPlot catalog dump and text-card pseudo-Main-Figures.
- **Schematics**: Never mask degraded glyph fallback (`strict_no_glyph_fallback=True` -> `GLYPH_FALLBACK_BLOCKED_IN_STRICT_MODE`).
- **Public Voice Firewall**: Never print internal audit tokens (`(Honest)`, `Kill-Shot`, `Prosecutor`, `Anti-Leniency`, `Clean7`, `Admissible`, `Wave`, `SAP v*`, `L0-L4`, `Ledger-Verified`) on rendered figures.
