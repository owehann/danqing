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
