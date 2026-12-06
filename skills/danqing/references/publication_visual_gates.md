# Publication Visual & Projected Typography Gates (`audit-visual`)

Deterministic pre-submission checks preventing projected typography collapse, deceptive statistical graphics, artist collisions, glyph tofu, uncropped raster shrink-pasting, internal audit vocabulary leakage, and brightfield luminance jumps.

---

## 1. Projected Typography & *Nature* Bold Hierarchy
- **Effective Projected Font Size**:
  $$\text{eff\_pt} = \text{raw\_pt} \times \frac{\text{target\_w\_in}}{\text{fig\_w\_in}}$$
  - Minimum projected font floor: `eff_pt >= 7.0 pt` across all labels, ticks, legends, and annotations (`< 7.0 pt` triggers `PROJECTED_FONT_FLOOR`).
  - Median body effective size: `>= 7.6 pt` across ticks, legends, and annotations (`PROJECTED_MEDIAN_BODY_FONT`).
- **Selective *Nature* Bold Hierarchy (`bold_ratio <= 75%`)**:
  - Reserve bold weight strictly for **panel headers**, **axis titles**, and **hero KPIs**.
  - Keep tick labels, data annotations, legends, and table/card body text in regular (`normal`) weight (`bold_ratio > 0.75` or global `font.weight = "bold"` triggers `BOLD_OVERLOAD`).

## 2. Statistical Graphics Honesty
- **Zero Truncated Non-Zero Bar Baselines (`NONZERO_BAR_BASELINE_TRAP`)**:
  - `ax.bar` / `ax.barh` encode magnitude by bar length from zero; pairing them with `set_ylim(y0 > 0, ...)` or `set_xlim(x0 > 0, ...)` on linear positive ranges exaggerates relative differences. Use Cleveland dot plots or point-interval plots when zooming into a non-zero positive band.
- **Bounded Percentage & Unit Axes (`IMPOSSIBLE_PERCENT_AXIS_BOUND`)**:
  - Axes labeled `%` (or `percent`) must not exceed `100` (`set_ylim(..., >100)` / `set_xlim(..., >100)`) unless ticks are explicitly capped at `<= 100`. Similarly, explicit `[0, 1]` proportion axes must stay `<= 1.0`.
- **Dominant vs. Minor Class Readability**:
  - When dominant categories exceed `50%` and minor categories fall below `2%`, split panels or add a zoomed inset rather than crushing minor bars into hairline slivers.
- **Signed Polar Plots (`POLAR_SIGNED_RADIUS_INVERSION`)**:
  - Any `projection="polar"` plot must explicitly call `set_rlim(...)` and draw an `r = 0` reference ring when signed radial values exist so negative magnitudes do not invert through the origin.

## 3. Full-Artist Zero Collision (`danqing.mpl.check_figure_collisions`)
Run `danqing.mpl.check_figure_collisions(fig, min_pad_px=2.0)` after layout (`tight_layout` / `constrained_layout`) and before `savefig`. Inspects `get_window_extent(renderer)` across:
- `Text` vs. `Text` (`ax.texts`, `fig.texts`, `ax.title`, axes labels)
- `Text` containment inside enclosing `FancyBboxPatch` card borders (`CARD_TEXT_OVERFLOW`)
- `Legend` vs. `Text`, `PathCollection` dots, `BarContainer` bars, `LineCollection` errorbars, and `Colorbar`
- `Text` vs. `PathCollection` dots, `BarContainer` bars, and `LineCollection` segments
- Adjacent ticklabel overlaps (`TICKLABEL_COLLISION`) and `PolarAxes` title vs. radial/angular tick labels

## 4. Glyph Fallback, Raster Margins, Public Vocabulary & Microscopy Luminance
- **Unicode Math Fallback (`ARIAL_FIRST_MATH_TOFU_TRAP`, `CRITICAL`)**:
  - `Arial`-first `font.sans-serif` lists miss Unicode math operators (`∥`, `⊕`, `⇒`, `⊥`), rendering tofu boxes. Place `"DejaVu Sans"` first in `font.sans-serif` (or pass `math_unicode=True` to `danqing.mpl.use(...)`).
- **Anti-Uncropped Multi-Panel Raster Shrink-Pasting (`UNCROPPED_MULTIPANEL_RASTER`)**:
  - Raster crops with `> 35%` lateral near-white blank columns (`lateral_blank_frac > 0.35`) indicate uncropped multi-panel screenshots or un-trimmed canvas margins that waste figure budget and shrink content.
- **Zero Internal-Audit Vocabulary (`INTERNAL_AUDIT_VOCABULARY_IN_PLOT`)**:
  - Forbid internal QA/audit tokens (`(Honest)`, `Honest Limitations`, `slide-floor honesty`, `Kill-Shot`, `Prosecutor`, `Anti-Leniency`, `Clean7`, `Admissible`) inside rendered plot strings; standard scientific tokens (`H0/H1`, `M1/M2`, `C1q`, `D1`) are preserved.
- **Brightfield Microscopy Luminance Continuity (`MICROSCOPY_LOW_LUMINANCE`, `MICROSCOPY_LUMINANCE_DISCONTINUITY`)**:
  - Evaluated **only** on genuine photographic images passing luminance texture guard `IQR >= 12.0` (so flat solid vector swatches such as `#8F72B5` never false-trigger).
  - Enforces foreground tissue luminance `L >= 95.0` (0–255 ITU-R BT.709 scale) and adjacent panel continuity `|ΔL| <= 22.0`.
