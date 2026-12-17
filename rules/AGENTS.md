# Danqing Rules & Publication Visual Red-Lines (v3.0)

## 1. Local Server Port Safety (Mandatory)
- **Never** run `lsof -ti :8765 | xargs kill -9` (kills client IPC sockets).
- Restart Studio strictly via `./scripts/start_studio.sh --restart` or `lsof -tiTCP:8765 -sTCP:LISTEN | xargs kill -9 2>/dev/null || true`.

## 2. Mandatory Danqing Provenance & Anti-Bypass Lock (v3.0)
- **No Raw Matplotlib / `PIL.paste` Bypass**: All manuscript and slide figures must be generated via `danqing plot` (29 recipes) or `danqing.mpl.savefig_verified(..., strict=True)` and sealed with `<out>.canvas.json` (`output_sha256`).
- Post-save pixel edits (`PIL.Image.paste`), unverified PNGs, or duplicated heatmap row-label hashes fail `audit-visual --figures-dir` and `danqing_verify_bundle` with `MISSING_DANQING_PROVENANCE` or `CANVAS_PNG_TAMPERED_OR_PIL_PASTE_BYPASS`.
- Prefer `danqing recipes` / `danqing plot` (or MCP `danqing_recipes` / `danqing_plot`) over plain grouped bars, naked boxplots, or single-panel volcanos.

## 3. Projected Typography & Statistical Graphics Honesty
- **Font Floor & Selective Bold**: `eff_pt >= 7.0 pt` minimum, `median >= 7.6 pt`, `bold_ratio <= 75%` (bold for panel tags, axis titles, hero KPIs; regular for ticks, data labels, legends, body text). Put `DejaVu Sans` first when rendering Unicode math (`∥, ⊕, ⇒, ⊥`).
- **Statistical & Visual Integrity**:
  - Zero truncated non-zero linear bar baselines; `%` axes `<= 100%`; signed polar plots require explicit `r = 0` ring; never highlight borderline `FDR > 0.05` (`RELAXED_FDR_010_HIGHLIGHT`); no `p = 0.000` (`ZERO_ROUNDED_PVALUE_TEXT`); no naked boxplots or ratios without CI.
  - Zero `COLORBAR_CLIPPING_WITHOUT_EXTEND` (saturated heatmaps must pass `extend="both"` / `"max"` / `"min"`), zero `EXTREME_PANEL_ASPECT_RATIO` (`> 8:1` or `< 1:8`), and zero `UNDISCLOSED_DATA_CLIPPING` (`np.clip` must disclose saturation bounds).
  - Bind quantitative claims with `bind_claim(ax, claim_id, ...)` to prevent silent outlier clipping, polarity inversion, or `log2FC`/linear-FC conflation.
  - Run `check_figure_collisions(fig)` before saving; enforce zero canvas overflow (`> 1.5 px`), zero `REF_LINE_TEXT_COLLISION` or `TEXT_BRACKET_COLLISION`, and brightfield microscopy luminance continuity (`L >= 95`, `|ΔL| <= 22`, `IQR >= 12`).

## 4. 2-Stage Semantic Contract, Schematics & Public Voice
- **Stage 1 -> Stage 2**: Recipes emit `.pdf` (`fonttype=42`), `.svg` (`fonttype=none`), 300 DPI `.png`, `.meta.json`, and `.canvas.json` using semantic HEXes (`#D64045`, `#2B59C3`, `#CBD5E1`, `#2A9D8F`, `#E9C46A`, `#7B2CBF`, `#F4A261`) for lossless `danqing_recolor_figure` -> `danqing_compile_layout` -> `audit-visual`.
- **Dual Mode**: `paper` enforces zero subtitle and `eff_pt >= 7.0`; `ppt` permits concise statistical subtitle + `--transparent` PNG. Ban `> 1` Main-Figure UMAP+DotPlot catalog dump (non-atlas) and text-card pseudo-Main-Figures.
- **Schematics**: Never mask degraded glyph fallback as BioRender illustration (`strict_no_glyph_fallback=True` raises `GLYPH_FALLBACK_BLOCKED_IN_STRICT_MODE`).
- **Public Voice Firewall**: Never print internal audit tokens (`(Honest)`, `Kill-Shot`, `Prosecutor`, `Anti-Leniency`, `Clean7`, `Admissible`, `Wave`, `SAP v*`, `L0-L4`, `Ledger-Verified`) on rendered figures.
