<div align="center">

<img src="./assets/logo.png" alt="Danqing Albers Mineral Seal Logo" width="128" height="128" />

# Danqing · 丹青

### New color for discovery, faithful to every datum
#### 赋科研以丹青，守数据之本真

<p>
  <a href="./README.zh-CN.md"><strong>简体中文文档</strong></a> ·
  <a href="#-why-danqing">Why Danqing</a> ·
  <a href="#-quickstart--zero-cost-deployment">Quickstart &amp; Cloud</a> ·
  <a href="#-manuscript-match--the-3434-palettes">Manuscript Match &amp; 3,434 Palettes</a> ·
  <a href="#-agent-plugin--mcp-server">Plugin &amp; MCP</a> ·
  <a href="#-citation--attribution">Citation</a>
</p>

[![Live Studio](https://img.shields.io/badge/Live_Studio-danqing.onrender.com-C84B31?style=flat-square&logo=googlechrome&logoColor=white)](https://danqing.onrender.com)
[![CI Status](https://github.com/owehann/danqing/actions/workflows/ci.yml/badge.svg)](https://github.com/owehann/danqing/actions/workflows/ci.yml)
[![Deploy to Render](https://img.shields.io/badge/Deploy_to_Render-Free_%240_Blueprint-0D9488?style=flat-square&logo=render)](https://render.com/deploy?repo=https://github.com/owehann/danqing)
[![Palettes: 3,434 Verified](https://img.shields.io/badge/Palettes-3%2C434_Primary--Source_Verified-C84B31?style=flat-square)](#-manuscript-match--the-3434-palettes)
[![Plugin + MCP](https://img.shields.io/badge/Antigravity_%2B_MCP-danqing__mcp-0F766E?style=flat-square)](#-agent-plugin--mcp-server)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-0284C7?style=flat-square)](./LICENSE)

</div>

<br/>

## ✨ Why Danqing

Scientists and students shouldn't lose hours tweaking hex codes, re-running plotting scripts twenty times, and staring at harsh or muddy colors just to make manuscript figures comfortable to read.

**Danqing (丹青)** lets every scholar recolor finished vector figures — PDFs and SVGs exported from **R (`ggplot2`)**, **Python (`matplotlib` / `seaborn` / `scanpy`)**, **GraphPad Prism**, or **Adobe Illustrator** — in seconds, free and open-source, without altering a single coordinate, text glyph, or raw experimental image pixel.

<table width="100%">
  <tr>
    <td width="50%" valign="top">
      <h3>📖 1. One-Click Manuscript Match</h3>
      <p>Pick a scholarly tone (<em>CNS Clean</em>, <em>Clinical</em>, <em>Omics Atlas</em>, <em>Mineral &amp; Museum</em>) or type your target journal and field (optional Google Gemini 4 <code>Carbon / Neon / Hydrogen</code> + built-in perceptual comfort ranker) to match the whole paper's figure set without trial-and-error.</p>
    </td>
    <td width="50%" valign="top">
      <h3>🎯 2. Lossless Vector Engine &amp; Gate G0 Shield</h3>
      <p>Parses PDF content streams and SVG stylesheets under strict <code>preview == export</code> parity while physically locking <strong>Western blot lanes, H&amp;E sections, immunofluorescence, and EM micrographs</strong> (verified bit-identical on export).</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🎨 3. 3,434 Verified Palettes &amp; Paired Ramps</h3>
      <p>Spans <strong>Accessible</strong> (Okabe–Ito, Petroff IEEE VIS, Paul Tol), <strong>Journal &amp; Scientific</strong> (NPG/NEJM/Lancet, CNS Iso-Chroma, <code>pypalettes</code>), <strong>World Museums</strong> (<code>MetBrewer</code>, <code>MoMAColors</code>, <code>nice-color-palettes</code>), <strong>CC0 Eastern Artifacts &amp; Sanzo Wada</strong>, and <strong>Crameri v8.0 / cmocean</strong> continuous maps — every palette paired with homologous 7-stop sequential &amp; diverging ramps.</p>
    </td>
    <td width="50%" valign="top">
      <h3>🤖 4. 10-Command CLI, 16-Tool MCP, Native Hooks &amp; Manuscript Gatekeeper</h3>
      <p>Ships with a deterministic <strong>10-subcommand CLI</strong>, <strong>16-tool MCP server (<code>danqing_mcp</code>)</strong>, <strong><code>danqing.mpl</code></strong> Matplotlib &amp; R <code>ggplot2</code> compile hooks, a root <strong>GitHub Action (<code>action.yml</code>)</strong>, and the <strong>M1–M5 Manuscript Gatekeeper</strong> alongside Web Studio v4.0 (<em>Manuscript Gatekeeper</em> + double-blind <em>O6 Psychophysics</em>, 100% RAM-only multi-visitor isolation).</p>
    </td>
  </tr>
</table>

<br/>

<div align="center">
  <img src="./assets/icon_system.png" alt="Danqing Optical Brand System — Albers Mineral Seal" width="880" />
</div>

<br/>

---

## What's New in v1.3.0 — R + Python Closed-Loop Auto-Repair, Hybrid Mechanism Schematics, Micro-Graphic Tables & SciTruth-Visual-Bench v2.0

<div align="center">
  <img src="./assets/scitruth_visual_bench_v2_showcase.png" alt="SciTruth-Visual-Bench v2.0 Automated Audit Showcase — Before vs After (Danqing v1.3.0)" width="880" />
</div>

<br/>

- **Closed-Loop R (`ggplot2`) & Python (`matplotlib`) Auto-Repair (`script_repair.py` + `svg_canvas_forensics.py`)**: Detects projected font floor violations (`< 7.0 pt`), multi-`<tspan>` text collisions, outlined SVG glyph overlaps, raw snake-case variable labels (`decodeification`), statistical honesty triggers, and `APCA < 45` contrast issues via vector/PDF canvas forensics and iteratively repairs the source plotting script.
- **Hybrid Vector + Sprite Mechanism Schematics (`schematic_engine.py`)**: Validates biological circuit JSON graphs, binds entity colors from the default registry (`APCA >= 45`), supports optional **Nano Banana 3** raster sprite generation (with deterministic vector fallbacks), and renders collision-free layered SVG circuits.
- **Micro-Graphic Three-Line Tables (`table_micrographics.py`)**: Compiles SVG, LaTeX (`booktabs` + `tikz`), and `.docx` three-line tables embedding inline `ci_forest` odds-ratio intervals, `progress_bar` score tracks, and `quantile_heatcell` tiles.
- **Deliverable Profiles & 3-Slide Prototype Gate (`deliverable_router.py`)**: Routes outputs across `P1–P5` profiles (`P1_REPRO_AUDIT`, `P2_EXECUTIVE_KEYNOTE`, `P3_JOURNAL_PRINT_FIG`, `P4_FULL_MANUSCRIPT`, `P5_FAST_EXPLORATION`) and gates prototype slide decks before full deck compilation.
- **20-Case `SciTruth-Visual-Bench v2.0` (`benchmarks/scitruth_visual_bench_20.py`)**: Across 20 public cases (`8` R `ggplot2`, `8` Python `matplotlib`, `2` hybrid schematics, `2` micro-graphic tables), deterministic pass rates improve from **`0.25 -> 1.00`** (zero-collision) and **`0.00 -> 1.00`** (statistical honesty, variable de-codeification, entity color consistency `APCA >= 45`, and projected font floor `>= 7.0 pt`). Paired live evaluation via **Google Gemini 4 (`Carbon / Neon / Hydrogen`) + Nano Banana 3** (`gemini-4-neon`, `4/4` win rate across all 4 modalities) improves mean publication readiness from **`2.875 -> 7.575 / 10`** (R Paired Slope `3.5 -> 7.0`, Python Spatial Map `2.0 -> 9.3`, Hybrid Schematic `3.0 -> 7.0`, Micro-Graphic Table `3.0 -> 7.0`) at **`$0.014261` (`~$0.015/paper`)**.

---

## 🚀 Quickstart & Zero-Cost Deployment

### Option A · Use Online Immediately (Free Forever)
Open **[https://danqing.onrender.com](https://danqing.onrender.com)** in any desktop browser (`≥ 600 px`).

### Option B · Local Studio (3 Commands)

```bash
pip install -e ".[dev]"
(cd web/frontend && pnpm install && pnpm build)
./scripts/start_studio.sh
```

Open `http://127.0.0.1:8765`.

### Option C · Instant Share Link or Self-Hosted \$0 Cloud

```bash
./scripts/share_public.sh          # Public HTTPS link via Cloudflare Quick Tunnel ($0)
./scripts/share_public.sh --lan    # Lab / campus Wi-Fi LAN mode ($0)
```

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/owehann/danqing)

---

## 🎨 Manuscript Match & The 3,434 Palettes

Click **Manuscript Match (`论文配色定调`)** in the studio sidebar to select a journal aesthetic (`CNS Clean`, `Clinical`, `Omics Atlas`, `Mineral & Museum`) or describe your manuscript (with optional session-only Google AI Studio Gemini key support and zero-cost perceptual fallback). Every discrete palette also exposes homologous 7-stop `paired_sequential_stops` and `paired_diverging_stops` so discrete panels and heatmaps stay visually unified.

| Collection | Count | Representative Palettes & Provenance |
| :--- | :---: | :--- |
| **Accessible** | `16` | Okabe–Ito, Petroff 6/8/10 (*Matplotlib 3.10 / IEEE VIS*), IBM Safe, Paul Tol (*Bright, Vibrant, Muted, High-Contrast*), CARTO Safe |
| **Journal & Data-Vis** | `728` | 22 curated CNS Iso-Chroma series (*Nature Immunology*, *Cell Spatial Atlas*, *Science Translational*, *Cancer Discovery*, *Nature Medicine*), NPG/AAAS/NEJM/Lancet/JAMA/JCO (`*-inspired`), LocusZoom GWAS, Observable 10, Seaborn, Scanpy 10 & academic visualization schemes |
| **Museum, Art & Design** | `2,094` | Metropolitan Museum of Art (`MetBrewer`, CC0), MoMA (`MoMAColors`, MIT), `PNWColors`, `NatParksPalettes`, Ghibli/cinema & `nice-color-palettes` (MIT) |
| **Eastern & Sanzo Wada** | `252` | 24 deterministic CC0 Cleveland Museum of Art mineral artifact suites (Ru/Jun/Longquan celadons, Zhao Mengfu landscape, Hokusai Red Fuji) + 228 Sanzo Wada (1933) *Dictionary of Color Combinations* (MIT) |
| **Many Colors (Single-Cell)** | `13` | Polychrome 36, Green-Armytage 25, Scanpy 20, Zeileis 28 & Ultra-Cluster 64, Kelly 22, Glasbey + dynamic hull expansion (`K > N`) |
| **Continuous & Diverging** | `325` | 6 CNS white-paper ramps (`cns_ramp_*`, `cns_div_*`), Crameri *Scientific colour maps* v8.0 (`batlow`, `lipari`, `navia`, `vik`, `roma`, `bam`), `cmocean`, Viridis/Cividis, ColorBrewer 2.0, zero-midpoint lock |
| **Domain Conventions** | `6` | COSMIC SBS-6 mutational signatures, Manhattan alternating chromosomes, Volcano `Up/Down/NS`, Cell Cycle `G1/S/G2M`, CNV `Gain/Loss/Neutral`, `A/C/G/T` bases |

---

## 🤖 Agent Plugin, CLI, Native Plot Hooks & CI Action

Danqing (`v1.3.0`) ships as a **Google Antigravity Plugin** ([`plugin.json`](./plugin.json) + [`mcp_config.json`](./mcp_config.json) + [`skills/danqing/SKILL.md`](./skills/danqing/SKILL.md)), a **16-tool MCP server** (`danqing-mcp` / `python -m danqing.mcp_server`), a **10-subcommand CLI** (`danqing inspect`, `recolor`, `compile-layout`, `audit-table`, `audit-cross-modal`, `audit-manuscript`, `compile-manuscript`, `verify-cert`, `audit-visual`, `audit-vlm`), Matplotlib/`ggplot2` hooks, and a reusable GitHub CI Action ([`action.yml`](./action.yml)):

### 16 Deterministic MCP Tools (`danqing_mcp`)
- **Figure & Style Engine**: `danqing_open_studio`, `danqing_inspect_figure`, `danqing_match_manuscript_palettes`, `danqing_recolor_figure` (`APCA >= 45`, `4 × 4 pt` micro-apertures, `/DqPT*` & `/DqDS*`, gated Rank-2 `O7` fluorescence LUT), `danqing_list_styles`, `danqing_list_palettes`, `danqing_app_preview`, `danqing_app_export`
- **Layout & Table Forensics**: `danqing_compile_layout`, `danqing_audit_layout`, `danqing_compile_table`, `danqing_audit_table` (`GRIM`, Theorem 4b $k$-item subscale `Analytic-GRIMMER`, `Bhatia–Davis`, `statcheck`)
- **Cross-Modal & Manuscript Gatekeeper (`M1–M5`)**: `danqing_audit_cross_modal` (`CM1–CM3`), `danqing_audit_manuscript` (`M1` cross-figure homology, `M2` typography shrinkage, `M3` per-figure `G0–G6`/5-axis, `M4` table/prose forensics, `M5` `CM1–CM3` + HTML referee report + portable Passport `.cert.json`), `danqing_compile_manuscript` (whole-paper semantic harmonization), `danqing_verify_certificate`

### Native Matplotlib / R Hooks & GitHub Submission CI

```python
import danqing.mpl

danqing.mpl.use(palette_id="okabe_ito", apca_floor=45.0)
# Optional R ggplot2 compile-time hook:
danqing.mpl.export_r_ggplot_hook("danqing_theme_hook.R")
```

```yaml
- uses: owehann/danqing@v1
  with:
    manuscript-dir: paper/manuscript/latex
    fail-on-anomaly: "true"
```

---

## 📝 Citation & Attribution

Created and maintained by **Xinyin Han** ([@owehann](https://github.com/owehann)). If Danqing saves you time preparing figures or auditing manuscripts, please cite the software (GitHub's **Cite this repository** button reads [`CITATION.cff`](./CITATION.cff) automatically):

```bibtex
@software{han2026danqing,
  author       = {Han, Xinyin},
  title        = {{Danqing: Lossless Scientific Figure, Table \& Manuscript Gatekeeper Studio}},
  year         = {2026},
  version      = {1.3.0},
  url          = {https://github.com/owehann/danqing},
  license      = {Apache-2.0}
}
```

- **Code & Brand Assets**: [Apache License 2.0](./LICENSE) — Copyright © 2026 Xinyin Han (`0` GPL/AGPL runtime dependencies).
- **Palette Provenance & Public Benchmark Datasets**: Documented in [`NOTICE`](./NOTICE) and [`core/danqing/palettes/VERIFICATION.md`](./core/danqing/palettes/VERIFICATION.md).
