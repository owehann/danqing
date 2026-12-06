# Danqing Workspace Agent Rules

## Local Server Restart & Port Safety Law (Mandatory)
- **Never run `lsof -ti :8765 | xargs kill -9`** (or any `lsof -ti :<PORT> | xargs kill` without `-sTCP:LISTEN`).
  - Without `-sTCP:LISTEN`, `lsof` returns client processes connected to `127.0.0.1:8765` (such as editor `NetworkService` helpers and browsers), which drops the language server connection (`"Lost connection to language server"`).
- **Always restart Danqing Studio safely** via:
  - `./scripts/start_studio.sh --restart` (built-in listener-only cleanup), or
  - `lsof -tiTCP:8765 -sTCP:LISTEN | xargs kill -9 2>/dev/null || true`

## Publication Visual & Projected Typography Red-Lines (`rules/AGENTS.md`)
- **Projected Typography**: `eff_pt = raw_pt * (target_w_in / fig_w_in) >= 7.0 pt` min (`>= 7.6 pt` median body); selective *Nature* bold hierarchy (`bold_ratio <= 75%`: bold strictly for panel headers, axis titles, hero KPIs; regular for ticks, data labels, legends, card/table body).
- **Statistical Graphics Honesty**: Zero truncated non-zero bar baselines (use dot/point-interval plots for zoomed positive scales); `%` axes `<= 100%` (`[0, 1]` axes `<= 1.0`); split/inset when dominant classes (`> 50%`) crush minor classes (`< 2%`); explicit `set_rlim` + `r = 0` ring for signed polar plots.
- **Full-Artist Zero Collision**: Verify zero overlaps across `Text`, `Legend`, `FancyBboxPatch` card borders, `PathCollection` dots, `BarContainer` bars, `LineCollection` errorbars, `Colorbar`, and `PolarAxes` titles via `danqing.mpl.check_figure_collisions(fig)`.
- **Glyphs, Crops, Vocabulary & Microscopy**: Use `DejaVu Sans`-first fallback for Unicode math (`∥, ⊕, ⇒, ⊥`); forbid uncropped multi-panel raster shrink-pasting (`<= 35%` lateral blank margin) and internal audit tokens (`(Honest)`, `Honest Limitations`, `Kill-Shot`, `Prosecutor`, `Anti-Leniency`, `Clean7`, `Admissible`) on canvases; enforce brightfield luminance (`L >= 95`, `|ΔL| <= 22`) only when photographic `IQR >= 12`.
- **Gate Check**: Run `danqing audit-visual --scripts ... --images ...` to obtain tiered verdict `VISUAL-CLEAN` / `VISUAL-REJECTED`.
