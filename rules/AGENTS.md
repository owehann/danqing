# Danqing Rules & Publication Visual Red-Lines

## 1. Local Server Restart & Port Safety Law (Mandatory)
- **Never run `lsof -ti :8765 | xargs kill -9`** (or any `lsof -ti :<PORT> | xargs kill` without `-sTCP:LISTEN`).
  - Without `-sTCP:LISTEN`, `lsof` returns client sockets connected to `127.0.0.1:8765` (including editor `NetworkService` helpers and browsers), severing host IPC (`"Lost connection to language server"`).
- **Always restart Danqing Studio safely** via:
  - `./scripts/start_studio.sh --restart`, or
  - `lsof -tiTCP:8765 -sTCP:LISTEN | xargs kill -9 2>/dev/null || true`

## 2. Publication Visual & Projected Typography Red-Lines (P5)
- **Projected Font Floor & Selective *Nature* Bold Hierarchy**:
  - Enforce `eff_pt = raw_pt * (target_w_in / fig_w_in) >= 7.0 pt` minimum (`>= 7.6 pt` median body).
  - Keep `bold_ratio <= 75%`: bold strictly for panel headers, axis titles, and hero KPIs; use regular (`normal`) weight for tick labels, data labels, legends, and table/card body text.
- **Statistical Graphics Honesty**:
  - Zero truncated non-zero bar baselines (`ax.bar`/`ax.barh` with `ylim/xlim` starting `> 0` on linear positive ranges); use Cleveland dot or point-interval plots for zoomed positive scales.
  - Percentage (`%`) axes must stay strictly `<= 100%` (unit `[0, 1]` axes `<= 1.0`) unless ticks are explicitly capped.
  - Split or add an inset when dominant classes (`> 50%`) crush minor classes (`< 2%`).
  - Signed polar plots (`projection="polar"`) require explicit `set_rlim` and an `r = 0` reference ring.
- **Full-Artist Zero Collision & v2.0 Live Vector Dead-Bolt**:
  - Run `danqing.mpl.check_figure_collisions(fig)` before `savefig` to verify zero overlaps across `Text`, `Legend`, `FancyBboxPatch` card borders (overflow), `PathCollection` dots, `BarContainer` bars, `LineCollection` errorbars, `Colorbar`, and `PolarAxes` titles.
  - Export via `danqing.mpl.savefig_verified(...)` (`danqing.canvas_manifest.v2.0`) with `danqing.mpl.bind_claim(ax, ...)` so plotted `transData` vectors and limits are sealed against silent outlier clipping (`SILENT_OUTLIER_CLIPPING`), hardcoded stat vectors, relaxed `p < 0.10` significance coloring, unoverlaid `showfliers=False` boxplots, and mixed stat-metric axes.
- **Glyph Fallback, Anti-Shrink-Pasting, Zero Audit-Jargon & Luminance Continuity**:
  - Put `DejaVu Sans` first in `font.sans-serif` when rendering Unicode math glyphs (`∥, ⊕, ⇒, ⊥`) to prevent `Arial` tofu boxes.
  - Never shrink-paste whole uncropped multi-panel rasters (`lateral_blank_frac <= 0.35`).
  - Never print internal audit tokens (`(Honest)`, `Honest Limitations`, `Kill-Shot`, `Prosecutor`, `Anti-Leniency`, `Clean7`, `Admissible`) on figure canvases.
  - Enforce brightfield microscopy foreground luminance (`L >= 95`, adjacent `|ΔL| <= 22`) gated by `IQR >= 12` so flat vector fills never false-trigger.

## 3. Phase P10–P12 Zero-Tolerance & Accountability Interlock (`SUITE_INTEROP_CONTRACT_v3`, v2.1.1)
- **Live Canvas & `savefig_verified(..., strict=True)` Blocking Gates (`danqing.canvas_manifest.v2.0`)**:
  - Enforce live `min_eff_pt >= 7.0 pt`, `min_median_eff_pt >= 7.6 pt` (`PROJECTED_MEDIAN_FONT_BELOW_FLOOR`), and `max_bold_ratio <= 75%` (`BOLD_RATIO_OVERLOAD`, emitting per-artist `is_bold` and `bold_ratio_observed`).
  - Fail closed on 6 live hit arrays: `label_omission_hits` (`STRIDED_CATEGORY_LABEL_OMISSION`, including grouped/stacked `BarContainer` clustering and off-cluster tick alignment), `raster_bypass_hits` (`RASTER_PLOT_BYPASS` on non-microscopy RGB/RGBA `ax.imshow`), `stat_graphics_hits` (`NEGATIVE_PROBABILITY_SURVIVAL_AXIS`, `OVERLAPPING_PERCENTAGE_SUM_GT_100`, `ZERO_ROUNDED_PVALUE_TEXT`, `RELAXED_FDR_010_HIGHLIGHT` with global threshold vs nearest-artist binding for row-level borderline `FDR` labels, `UNADJUSTED_CI_WITHOUT_FDR_DISCLOSURE`, `NAKED_BOXPLOT_NO_POINTS`, `EFFECT_RATIO_WITHOUT_CI`, `TRIVIAL_ZERO_VARIANCE_HERO_BAR`, `MISSING_COLORBAR_OR_LEGEND`, `CHRONOLOGICAL_ORDER_INVERSION`, `TRUNCATED_TICK_LABEL`), `quiver_hits` (`UNPHYSICAL_QUIVER_HARPOON_ARROWS`), `panel_order_hits` (`PANEL_ORDER_OR_MISSING_TAG`), and `semantic_polarity_hits` (`LOPO_FAILED_IN_STABLE_ZONE`, `LOG2FC_LINEAR_FC_CONFLATION`, `CLAIM_POLARITY_INVERSION`).
  - Close geometry/collision & canvas-clipping blind spots (`TEXT_OR_LEGEND_OUTSIDE_CANVAS` on `> 1.5 px` overflow or `> 3%` `bbox_inches="tight"` aspect drift, `REF_LINE_TEXT_COLLISION` on `axvline`/`axhline`/spans unless masked by opaque bbox, `TEXT_BRACKET_COLLISION`, `PATCH_BORDER_CLIPPED` including `FancyBboxPatch` `pad`, and DPI-faithful collision clearance).
  - Bind semantic claim metadata via `bind_claim(ax, claim_id, *, metric="", value=None, p_value=None, label="", direction="", scale="", expected_zone="", min_cells=None, lopo_max_p=None, fdr=None, ci_low=None, ci_high=None, null_value=0.0, row_index=None)`.
- **Mirrored Python & R Plotting AST Gates & Synchronized Public Jargon Firewall (`visual_hygiene.py`)**:
  - Block `STRIDED_CATEGORY_LABEL_OMISSION`, `RASTER_PLOT_BYPASS`, `ZERO_ROUNDED_PVALUE_TEXT`, `NEGATIVE_PROBABILITY_SURVIVAL_AXIS`, `INTERNAL_JOBID_OR_SCRIPT_LEAK`, `NON_DETERMINISTIC_PYTHON_HASH` (use `hashlib`), `RELAXED_FDR_010_HIGHLIGHT`, `NAKED_BOXPLOT_NO_POINTS`, and `EFFECT_RATIO_WITHOUT_CI`.
  - Synchronize `_INTERNAL_AUDIT_PATTERNS` with Gewu P11 public-jargon firewall (`L0_L4_ARCH`, `DYNAMIC_CLAIMS`, `NULL_TAGGED_CLAIMS`, `LEDGER_VERIFIED`, `BRACKET_RESOLVED`, `CLEAN_COHORT_INTERNAL`, `WAVE_INTERNAL`, `SAP_VERSION_INTERNAL`).

## 4. Upstream CNS High-Order Visual Recipes & Anti-Catalog Law (v2.2.0)
- **No Plain Default Plots**: Before drawing raw data, route via `recipes/index.json` (`python -m danqing.recipe_router`); forbid defaulting to plain grouped bars, naked boxplots, or single-panel volcanos when an upstream CNS recipe applies.
- **2-Stage Semantic Contract**: Stage-1 recipes emit `.pdf` (`fonttype=42`), `.svg` (`fonttype=none`), 300 DPI `.png`, and `.meta.json` using fixed semantic placeholder HEXes (`#D64045`, `#2B59C3`, `#CBD5E1`, `#2A9D8F`, `#E9C46A`, `#7B2CBF`, `#F4A261`) for lossless Stage-2 `danqing_recolor_figure` -> `danqing_compile_layout` -> `audit-visual`.
- **Dual Mode & Anti-Catalog**: Enforce `paper` `min_eff_pt >= 7.0` with zero subtitle; allow optional statistical subtitle + `--transparent` PNG strictly in `ppt` mode; ban >1 Main-Figure UMAP+DotPlot catalog dump (non-atlas) and text-card pseudo-Main-Figures.
