---
name: danqing
description: >-
  Losslessly recolor finished scientific vector figures (.pdf or .svg from R/ggplot2,
  Python/matplotlib/scanpy, GraphPad Prism, or Illustrator) and match whole manuscript
  figure sets to comfortable, reviewer-safe palettes without re-running plotting scripts
  or altering raw experimental images (Western blots, H&E, microscopy). Includes 3,434
  verified palettes (with homologous paired sequential/diverging ramps), palette-independent
  OKLCH Style Engine (8 built-in aesthetic styles + reference extraction), Manuscript Match
  (Gemini + perceptual comfort ranker), MCP server (`danqing_mcp`), and interactive Web Studio.
---

# Danqing (丹青) — Scientific Figure & Manuscript Recoloring Skill

**Author**: Xinyin Han (`@owehann`) · **License**: Apache-2.0

Use this skill whenever a researcher wants to stop wasting time tweaking hex codes and:
1. **Match a manuscript's tone (`Manuscript Match` / `论文配色定调`)**: Recommend 3 visually comfortable, eye-friendly, reviewer-safe palettes tailored to a target journal (*Nature / Science / Cell*, *NEJM / Lancet / JAMA*, single-cell omics, or museum mineral glazes).
2. **Recolor finished PDF or SVG figures losslessly**: Replace colors across multi-panel vector figures without re-running upstream R/Python code while keeping raw experimental images (Western blots, H&E, immunofluorescence) bit-identical.
3. **Unify multi-figure manuscripts**: Enforce `same_name` color consistency across Panels A–F or across Figure 1–Figure 6, and export ready-to-paste `ggplot2` (`.R`) and `matplotlib` (`.py`) code snippets.

## 1. MCP Tools (`danqing_mcp`, 16 Tools)

When the `danqing_mcp` MCP server is enabled (`danqing-mcp` or `python -m danqing.mcp_server`), prefer calling its deterministic tools directly:
- **Figure & Style Engine**: `danqing_open_studio`, `danqing_inspect_figure`, `danqing_match_manuscript_palettes`, `danqing_recolor_figure` (`APCA >= 45`, `/DqPT*`/`/DqDS*`/`4 × 4 pt` scatter micro-apertures, gated Rank-2 `O7` fluorescence LUT, `aesthetic_style`), `danqing_list_palettes`, `danqing_list_styles`, `danqing_app_preview`, `danqing_app_export`.
- **Layout & Table Forensics**: `danqing_compile_layout`, `danqing_audit_layout`, `danqing_compile_table`, `danqing_audit_table` (`GRIM`, Theorem 4b $k$-item subscale `Analytic-GRIMMER`, `Bhatia–Davis`, `statcheck`).
- **Cross-Modal & Manuscript Gatekeeper**: `danqing_audit_cross_modal`, `danqing_audit_manuscript` (`M1` cross-figure homology, `M2` typography shrinkage, `M3` per-figure `G0–G6`/5-axis, `M4` table/prose forensics, `M5` `CM1–CM3`; HTML referee report + portable Passport `.cert.json`), `danqing_compile_manuscript` (harmonize palettes across a manuscript), `danqing_verify_certificate`.

## 2. Interactive Web Studio v4.0 & CLI (`8` Subcommands)

- **24/7 Cloud Studio**: `https://danqing.onrender.com`
- **Local Studio**: `./scripts/start_studio.sh` (includes **Manuscript Gatekeeper** modal and **O6 Psychophysics** double-blind test bench)
- **CLI Subcommands**: `danqing {inspect, recolor, compile-layout, audit-table, audit-cross-modal, audit-manuscript, compile-manuscript, verify-cert}`
- **GitHub Submission Gate Action**: Reference `uses: owehann/danqing@v1` (`action.yml`) in repository CI.

## 3. Programmatic Python & Native Plotting Hooks (`v1.0.0`)

```python
from pathlib import Path
import danqing.mpl
from danqing.manuscript_gatekeeper import audit_manuscript_bundle
from danqing.manuscript_matcher import match_manuscript_palettes
from danqing.pdf_engine import parse_pdf_scene, export_recolored_pdf
from danqing.solver import solve_scene_colors

# Native Matplotlib / ggplot2 hook (prior to plotting)
danqing.mpl.use(palette_id="okabe_ito", apca_floor=45.0)
danqing.mpl.export_r_ggplot_hook("danqing_theme_hook.R")

# Or whole-manuscript submission Gatekeeper (Passes M1-M5)
report = audit_manuscript_bundle(Path("paper/manuscript/latex"), Path("paper/manuscript/latex/self_audit"))
```
