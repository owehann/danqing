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

## What's New in v1.4.0 — Zero-Staging Multimodal Repair, Live Nano Banana 3 Sprites & Gold Classic 20K

<div align="center">
  <img src="./assets/scitruth_visual_bench_v2_showcase.png" alt="SciTruth-Visual-Bench v2.0 Zero-Staging Automated Audit Showcase — Before vs After (Danqing v1.4.0)" width="880" />
</div>

<br/>

- **R + Python Statistical Honesty Auditors & Multimodal Closed-Loop Repair (`visual_hygiene.py` + `script_repair.py`)**: Detects small-N naked bar plots (`N <= 30`), truncated non-zero bar baselines, dominant-class compression (`> 50%` crushing `< 5%` minor subsets), dual y-axes (`sec.axis` / `twinx`), and forest plots missing CI bars across both R (`audit_r_plotting_script`) and Python (`audit_plotting_script`). Sends rendered PNGs + source code + deterministic SVG/honesty/VLM diagnostics to **Google Gemini 4 (`gemini-4-neon`)** with strict data-preservation rollback guards (`_verify_data_preservation`) and bundle-to-script synthesis (`compile_figure_script_from_bundle` via `gemini-4-carbon`).
- **Live Zero-Text Biological Sprite Pipeline & Hybrid Schematics (`schematic_engine.py`)**: Generates isolated biological icons via **Nano Banana 3 (`gemini-nano-banana-3`, fallback `gemini-3-pro-image`)**, removes perimeter background pixels via Euclidean alpha matting (`256 × 256` RGBA PNG), verifies zero text leakage via **`gemini-4-hydrogen`**, caches sprites by SHA-256 hash, and routes tier-skipping causal edges cleanly beneath node boxes.
- **Automated Table Normalization (`table_micrographics.py`)**: Converts raw CSV/JSON summary tables into three-line SVG, LaTeX (`booktabs` + `tikz`), and `.docx` tables with inline `ci_forest`, `progress_bar`, and `quantile_heatcell` graphics (`normalize_raw_table_to_micrographic_spec`).
- **Zero-Staging 20-Case `SciTruth-Visual-Bench v2.0` (`benchmarks/scitruth_visual_bench_20.py`)**: Evaluates 20 distinct flawed R (`8`), Python (`8`), schematic (`2`), and table (`2`) inputs where every `After` output is produced purely by automated Danqing pipelines under identical Before/After deterministic grading (`evaluate_case_deterministically`):
  - Zero-collision rate: **`0.30 -> 0.85`** (`17/20`)
  - Statistical honesty rate: **`0.40 -> 0.95`** (`19/20`)
  - Projected font floor (`>= 7.0 pt`): **`0.20 -> 0.95`** (`19/20`)
  - Variable de-codeification rate: **`0.00 -> 0.90`** (`18/20`)
  - Entity color consistency (`ENTITY_COLOR_REGISTRY` + `APCA >= 45`): **`0.65 -> 1.00`** (`20/20`)
  - Strict overall pass rate: **`0.00 -> 0.85`** (`17/20`)
  - Blinded A/B `gemini-4-neon` comparative evaluation: **`20/20` wins**, improving mean score from **`2.15 -> 9.29 / 10`**, with realistic projected full-manuscript cost **`~$0.202 / paper`** (6 figures + 2 tables + VLM audits).
- **Reproducible `Gold Classic 20K` Dataset (`benchmarks/gold_classic_20k/`)**: Packages the compressed `20,000`-PMCID open-access manifest (`>= 137` citations each, `0` split overlap across `LEARN_16000 / DEV_2000 / VAL_2000`) aligned with empirical norms across **`98,606` figures** (`15,933` TCGA figures) via `verify_gold_classic_20k.py`.

---

## 🚀 Quickstart & Zero-Cost Deployment

### Option A · Use Online Immediately (Free Forever)
Open **[https://danqing.onrender.com](https://danqing.onrender.com)** in any desktop browser (`≥ 600 px`) — includes **Plot Studio** (zero-code CSV/TSV/XLSX/Parquet → 29 CNS vector recipes), **Layout**, **Figure Color**, and **Table**.

### Option B · One-Command CLI (`danqing plot` & `danqing recipes`)

```bash
pip install -e ".[recipes]"
danqing recipes --list
danqing recipes --recommend my_data.csv
danqing plot my_data.csv --recipe auto --mode paper --profile nature -o out/fig1
# Optional custom column mapping + Stage-2 lossless palette recolor:
danqing plot my_data.csv --recipe raincloud_diff --map group=Treatment --map value=Score --recolor okabe_ito -o out/fig2
```

### Option C · Local Studio (3 Commands)

```bash
pip install -e ".[dev]"
(cd web/frontend && pnpm install && pnpm build)
./scripts/start_studio.sh
```

Open `http://127.0.0.1:8765`.

### Option D · Instant Share Link or Self-Hosted \$0 Cloud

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

Danqing (`v2.2.0`) ships as a **Google Antigravity Plugin** ([`plugin.json`](./plugin.json) + [`mcp_config.json`](./mcp_config.json) + [`skills/danqing/SKILL.md`](./skills/danqing/SKILL.md)), a **16-tool MCP server** (`danqing-mcp` / `python -m danqing.mcp_server`), a **12-subcommand CLI** (`danqing recipes`, `plot`, `inspect`, `recolor`, `compile-layout`, `audit-table`, `audit-cross-modal`, `audit-manuscript`, `compile-manuscript`, `verify-cert`, `audit-visual`, `audit-vlm`), Matplotlib/`ggplot2` hooks, and a reusable GitHub CI Action ([`action.yml`](./action.yml)):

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
  version      = {1.4.0},
  url          = {https://github.com/owehann/danqing},
  license      = {Apache-2.0}
}
```

- **Code & Brand Assets**: [Apache License 2.0](./LICENSE) — Copyright © 2026 Xinyin Han (`0` GPL/AGPL runtime dependencies).
- **Palette Provenance & Public Benchmark Datasets**: Documented in [`NOTICE`](./NOTICE) and [`core/danqing/palettes/VERIFICATION.md`](./core/danqing/palettes/VERIFICATION.md).
