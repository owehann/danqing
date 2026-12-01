# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Biomedical, life-science, and quantitative researchers** preparing multi-panel figures, color-harmonized vector plots, and publication-ready statistical tables for top peer-reviewed journals (*Nature*, *Science*, *Cell*, *NEJM*, *The Lancet*, *Cancer Discovery*, *PNAS*).
- **Situation & job**: Authors have finished upstream analysis (R/`ggplot2`, Python/`matplotlib`/`scanpy`, GraphPad Prism, Excel/CSV, histology/WSI/Western blots) and need to assemble journal-compliant multi-panel figures, unify manuscript color palettes without losing raw experimental pixel integrity, and compile/audit statistical tables—without re-running heavy upstream analysis pipelines or doing tedious manual Illustrator layout tweaks.

## Product Purpose

Danqing (丹青) is an open-source, lossless scientific publication workbench uniting three sequential stages of manuscript preparation into one browser studio (plus Python API and MCP server):

1. **Multi-Panel Figure Layout Studio (`组图排版` / `Layout`)**: Assemble heterogeneous `.svg`, `.pdf`, and raw image sub-figures into exact millimeter journal grids with scale-invariant typography/stroke normalization, 120 FPS magnetic legend docking, single-label styling, universal any-panel ROI framing & linked zoom/PiP insets, 9 deterministic layout gates (`L0–L8`), and 1-click handoff to Figure Recoloring.
2. **Lossless Vector Figure Recoloring Studio (`矢量图配色` / `Figure`)**: Recolor finished `.pdf` and `.svg` figures using 3,434 primary-source-verified palettes, Manuscript Match autopilot, palette-independent OKLCH Aesthetic DNA style sculpting, per-panel scope isolation, and CVD/print psychophysics auditing—while keeping geometry (`G6`) and embedded raw experimental rasters (`G0`: Western blots, H&E, mIF) bit-identical.
3. **Publication Table Studio (`科研表格` / `Table`)**: Transform raw clinical/experimental tables (`.csv`, `.tsv`, `.xlsx`, clipboard paste) into journal three-line tables and matrix heatmaps with in-studio statistical computation, rich clipboard copy, editable `.xlsx`/`.docx` export, and statistical forensic auditing (`GRIM`, `aGRIMMER`, `Bhatia-Davis`, `statcheck`, cross-modal figure–table consistency).

Success means a researcher can take raw sub-figures and tables to reviewer-ready submission quality in minutes, with deterministic mathematical verification and zero loss of experimental fidelity.

## Positioning

Unlike generic graphic editors (Illustrator, Figma, Canva) that break data coordinates or rescale text unevenly, and unlike generic palette toys that lack publication rigor, Danqing operates directly on the semantic vector/statistical structure of scientific artifacts—enforcing physical millimeter typography, bit-identical raw evidence protection (`G0`), zero coordinate drift (`L1`/`G6`), and statistical forensic checks (`GRIM`/`aGRIMMER`) in a single zero-retention workbench.

## Operating Context

- **Dual deployment**: Local workbench (`./scripts/start_studio.sh`, `127.0.0.1:8765`), 24/7 stateless cloud website (`https://danqing.onrender.com`, Render Free Tier `512 MB` RAM, zero disk retention), and MCP tool server (`danqing_mcp`).
- **Typical session**: Desktop/laptop screens (1280px–2560px) under daylight or lab lighting, side-by-side with manuscripts, RStudio/VS Code, and PDF viewers. Bilingual English & Simplified Chinese (`en` / `zh`) with 100% key parity (`scripts/check_i18n_strings.py`).
- **Artifacts**: Vector `.pdf` (1.7), layered `.svg`, 300/600 DPI `.png`, `.xlsx`, `.docx`, `figure_layout.lock.json`, and copy-pasteable `ggplot2` (`.R`) / `matplotlib` (`.py`) code snippets.

## Capabilities and Constraints

- **Zero-Feature-Loss Mandate (Binding)**: Every redesign or layout overhaul MUST preserve 100% of existing capabilities across all three studios—no removing controls, presets, ROI tools, single-label editors, Aesthetic DNA sculpting, CVD/psychophysics checks, manuscript gates, Mode B contracts, or table forensic audits. Simplification happens through spatial hierarchy and progressive disclosure, never feature deletion.
- **Privacy & Statelessness**: Ephemeral RAM-only processing; no server-side disk retention of user figures or tables.
- **Permissive Licensing**: Zero GPL/AGPL runtime dependencies (`scripts/check_licenses.py`); Apache-2.0 repository.
- **Portability CI Gate**: Zero hardcoded local filesystem paths or secret tokens in tracked files.
- **Technical Stack**: React 19 + TypeScript + Vite 6 + Zustand + `i18next` + `lucide-react` frontend (`web/frontend/`), FastAPI + Python 3.11 core engine (`core/danqing/`, `web/backend/`).

## Brand Commitments

- **Name**: **Danqing · 丹青** (classical Chinese mineral pigment painting tradition—cinnabar *dan* and azurite *qing*—paired with modern precision scientific publishing).
- **Signature Mark**: Existing vermilion seal `BrandMark` (`web/frontend/src/components/BrandMark.tsx`) anchored in navigation and landing surfaces.
- **Voice**: Calm, scholarly, precise, jargon-free action copy; zero marketing hype or AI buzzwords.
- **Data Figures Stay Uncolored by UI Chrome**: The UI chrome must stay quiet and neutral-warm so the researcher's own scientific figures and palettes remain the sole chromatic focal point on the canvas.

## Evidence on Hand

- 12 real public benchmark sub-figures & 3 curated multi-panel packs (`bench/layout_panels/MANIFEST.json`: 10x Visium mouse brain H&E + linked ROI, dual-channel mIF, immunoblot, UCI clinical & Palmer Penguins charts, KEGG pathway).
- 4 vector recoloring presets (`bench/figures/`) and 3,434 primary-source-verified palettes (`core/danqing/palettes.py`).
- 6 SHA-256-verified public clinical/scientific sample tables (`bench/tables/MANIFEST.json`).
- Automated verification suite: 147+ pytest checks, i18n parity gate, runtime license audit, and deterministic layout/color gates.

## Product Principles

1. **Canvas Is the Artifact**: The scientific figure or table dominates the viewport (70%+ area in focused work); chrome recedes until needed.
2. **Progressive Disclosure Over Feature Deletion**: Surface the 20% autopilot actions first, keep contextual refinement one click away, and give rigorous scientific QC/forensics its own dedicated Audit tab.
3. **One Workbench, Three Connected Stages**: Layout, Recoloring, and Tables share one coherent spatial grammar, one keyboard/toolbar model, and seamless 1-click cross-stage handoff.
4. **Earned Precision**: Physical millimeters, point sizes, `ΔE` tolerances, and `p`-values use tabular numerals and exact state feedback—never decorative ambiguity.
5. **Bilingual Parity by Construction**: Every control, tooltip, and audit badge reads naturally in both Simplified Chinese and English without clipping or overflow.

## Accessibility & Inclusion

- Target **WCAG 2.1 AA** across all three studios: ≥4.5:1 contrast for body and UI labels, visible `:focus-visible` rings, complete keyboard navigation (`focusgroup` + roving-tabindex fallback, arrow-key nudging for canvas drag controls), `aria-live="polite"` feedback, and meaningful `prefers-reduced-motion` alternatives.
- Built-in color-vision deficiency (Deuteranopia / Protanopia / Tritanopia / Grayscale) verification for users' scientific figures; never rely on color alone for UI state badges.
