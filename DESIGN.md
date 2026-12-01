---
name: Danqing Studio (丹青)
description: Lossless scientific figure layout, vector recoloring, and publication table workbench — Gallery Platinum-White meets Figma UI3 Full-Bleed Infinite Canvas and Floating Glass Islands.
colors:
  canvas-stage: "#F2F3F5"
  canvas-landing: "#FAFAFB"
  surface-island: "#FFFFFF"
  surface-glass: "rgba(255, 255, 255, 0.92)"
  surface-well: "#F4F4F6"
  surface-hover: "#ECEEF1"
  surface-selected: "#E6E8EC"
  ink-primary: "#111113"
  ink-secondary: "#52525B"
  ink-tertiary: "#71717A"
  border-hairline: "rgba(17, 17, 19, 0.08)"
  border-strong: "rgba(17, 17, 19, 0.16)"
  accent-ink: "#111113"
  accent-ink-hover: "#27272A"
  brand-seal: "#C0392B"
  brand-seal-tint: "#FDF2F1"
  status-pass: "#15803D"
  status-pass-tint: "#F0FDF4"
  status-warn: "#A16207"
  status-warn-tint: "#FEFCE8"
  status-danger: "#B91C1C"
  status-danger-tint: "#FEF2F2"
  focus-ring: "#111113"
typography:
  display:
    fontFamily: "\"Source Serif 4\", \"Songti SC\", \"Noto Serif SC\", \"STSong\", Georgia, serif"
    fontSize: "2.375rem"
    fontWeight: 600
    lineHeight: 1.18
    letterSpacing: "0.01em"
  headline:
    fontFamily: "\"Source Serif 4\", \"Songti SC\", \"Noto Serif SC\", \"STSong\", Georgia, serif"
    fontSize: "1.25rem"
    fontWeight: 600
    lineHeight: 1.28
    letterSpacing: "-0.01em"
  title:
    fontFamily: "\"IBM Plex Sans\", -apple-system, BlinkMacSystemFont, \"PingFang SC\", \"Noto Sans SC\", \"Hiragino Sans GB\", system-ui, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 600
    lineHeight: 1.35
    letterSpacing: "-0.005em"
  body:
    fontFamily: "\"IBM Plex Sans\", -apple-system, BlinkMacSystemFont, \"PingFang SC\", \"Noto Sans SC\", \"Hiragino Sans GB\", system-ui, sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 400
    lineHeight: 1.48
    letterSpacing: "0em"
  label:
    fontFamily: "\"IBM Plex Sans\", -apple-system, BlinkMacSystemFont, \"PingFang SC\", \"Noto Sans SC\", \"Hiragino Sans GB\", system-ui, sans-serif"
    fontSize: "0.75rem"
    fontWeight: 500
    lineHeight: 1.33
    letterSpacing: "0.005em"
  mono:
    fontFamily: "\"JetBrains Mono\", \"SF Mono\", ui-monospace, Menlo, Consolas, monospace"
    fontSize: "0.75rem"
    fontWeight: 500
    lineHeight: 1.35
    letterSpacing: "0em"
    fontFeature: "\"tnum\" 1"
rounded:
  xs: "6px"
  sm: "8px"
  md: "14px"
  lg: "18px"
  pill: "999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "24px"
  xxl: "32px"
components:
  floating-pill:
    backgroundColor: "{colors.surface-glass}"
    textColor: "{colors.ink-primary}"
    height: "40px"
    rounded: "{rounded.pill}"
  floating-island:
    backgroundColor: "{colors.surface-glass}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.md}"
    padding: "12px"
  button-primary:
    backgroundColor: "{colors.accent-ink}"
    textColor: "{colors.surface-island}"
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
    padding: "6px 14px"
  button-secondary:
    backgroundColor: "{colors.surface-island}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.label}"
    rounded: "{rounded.sm}"
    padding: "6px 10px"
  canvas-dock:
    backgroundColor: "{colors.surface-glass}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.pill}"
    padding: "4px 10px"
---

# Design System: Danqing Studio (丹青) — Direction A

## Overview

**Creative North Star: "Gallery Platinum-White × Floating Glass Islands" (极净画廊白 × 全屏无界悬浮画布)**

Danqing pairs a serene, museum-grade monochrome gallery shell with the spatial freedom of Figma UI3: a 100% edge-to-edge architectural dot-grid infinite canvas where the researcher's own scientific figures, histology sections, and three-line tables are the sole chromatic protagonist.

**Non-Negotiable Commitments:**
- **Original Bilingual Poetic Copy Preserved Verbatim**: Every original Chinese and English couplet, tagline, palette name, and onboarding message stays 100% intact (`聚散图以立骨，启成篇之终章` / `赋科研以丹青，守数据之本真` / `纳繁数于尺素，见章法于毫厘`, and their English counterparts).
- **Zero Feature Loss**: 100% of capabilities across Layout, Figure Recoloring, and Table Studios remain immediately accessible and intact.
- **Monochrome Purity + Single Vermilion Seal**: Zero muddy beige, zero competing green/teal/blue chrome button clusters. Pure `#FAFAFB` / `#F2F3F5` platinum-white canvas, `#FFFFFF` frosted glass islands, `#111113` crisp charcoal ink, and `#C0392B` reserved strictly for the Danqing `BrandMark` seal.

## Colors

### Monochrome Gallery Surfaces & Ink
- **Landing Gallery Stage (`#FAFAFB`)**: Open, luminous, neutral museum wall for landing pages.
- **Infinite Editor Canvas (`#F2F3F5` + `rgba(17,17,19,0.065)` 20px subtle architectural dot grid)**: Full-bleed edge-to-edge workspace backdrop so pure-white `#FFFFFF` publication sheets and floating glass islands separate effortlessly.
- **Floating Glass Island (`rgba(255, 255, 255, 0.92)` + `backdrop-filter: blur(16px)`)**: Detached rounded cards (`14px` radius) inset `12px–14px` from viewport edges with crisp hairline borders (`rgba(17, 17, 19, 0.08)`).
- **Recessed Track & Hover (`#F4F4F6` / `#ECEEF1` / `#E6E8EC`)**: Segmented control tracks, subtle hover wells, and active list rows—no left accent stripes.
- **Charcoal Ink (`#111113`)**: Primary typography, headings, active pills, and primary Export buttons (`contrast 18.8:1` on `#FFFFFF`).
- **Neutral Secondary (`#52525B`) & Muted (`#71717A`)**: Secondary descriptions and captions (`contrast >= 4.6:1` on `#FFFFFF`, WCAG AA compliant).
- **Brand Seal Vermilion (`#C0392B`)**: Strictly reserved for the Danqing vermilion seal mark.

### Semantic Verification States (Subtle, Never Loud Chrome Blobs)
- **Pass (`#15803D` dot / text on neutral or `#F0FDF4`)**: Gate count `9/9`, `G0` pixel shield, `GRIM` clean.
- **Advisory Warn (`#A16207` on `#FEFCE8`)**: Overflow notice, colorblind advisory.
- **Danger (`#B91C1C` on `#FEF2F2`)**: Destructive actions and gate failures.

### Browser Surfaces
- `::selection`: `background: rgba(17, 17, 19, 0.12); color: #111113;`
- `caret-color`: `#111113`
- Scrollbars: `scrollbar-width: thin; scrollbar-color: rgba(17, 17, 19, 0.18) transparent;`
- Focus rings: `2px solid #111113; outline-offset: 2px;`

## Typography

- **Editorial Serif Display (`"Source Serif 4"`, `"Songti SC"`, `"Noto Serif SC"`, `"STSong"`, Georgia, serif)**: Used exclusively for landing poetic headlines (`36–40px` desktop, `clamp(26px, 3.2vw, 40px)`) and journal display headings. Renders both Chinese classical couplets and English poetry with museum gravitas.
- **Precision UI Sans (`"IBM Plex Sans"`, `-apple-system`, `"PingFang SC"`, `"Noto Sans SC"`, sans-serif)**: Replaces hardcoded `"Inter"` across all UI chrome, buttons, tabs, and inspectors. Clean bilingual alignment (`zh` & `en`) without clipping.
- **Tabular Measurement Mono (`"JetBrains Mono"`, `"SF Mono"`, monospace + `tabular-nums`)**: Physical millimeter readouts, `pt`, `DPI`, `%`, HEX values, gate ratios (`9/9`).
- **Size Floor**: 5 disciplined steps (`36–40px` display, `16–18px` dialog titles, `14px` section headers, `13px` UI body, `12px` labels/readouts; strict floor `>= 11.5px`).

## Layout

### Full-Bleed Infinite Canvas + Floating Glass Islands (Figma UI3 Architecture)

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  ╭──────────────────╮     ╭──────────────────────╮    ╭──────────────╮  │
│  │ 印 Nature · 10图▾│     │ 组图排版│矢量配色│表格 │    │✓9/9│配色│导出│  │
│  ╰──────────────────╯     ╰──────────────────────╯    ╰──────────────╯  │
│                                                                         │
│  ╭────────────╮                                       ╭──────────────╮  │
│  │ 子图 (6/12)│       ┌───────────────────────┐       │ 预设│精修│核验 │  │
│  │ [a] H&E    │       │                       │       │              │  │
│  │ [b] ROI    │       │   Pure White Figure   │       │ Context-aware│  │
│  │ [c] mIF    │       │    or Table Sheet     │       │ inspector    │  │
│  │ [d] PCA    │       │  (100% Infinite Stage)│       │ (Collapsible)│  │
│  ╰────────────╯       └───────────────────────┘       ╰──────────────╯  │
│                                                                         │
│                  ╭───────────────────────────────────╮                  │
│                  │ ↶ ↷ │ 对比原图 │ 辅助线 │ 100% │ 纯净画布 │                  │
│                  ╰───────────────────────────────────╯                  │
└─────────────────────────────────────────────────────────────────────────┘
```

1. **Three Detached Floating Top Pills (`12px` from top edge, zero full-width bar)**:
   - **Left Pill**: Vermilion seal (`BrandMark`) + Document / Pack Switcher + compact `+` add button.
   - **Center Pill**: Monochrome segmented studio switcher (`组图排版` / `矢量图配色` / `科研表格`, `Layout` / `Figure Color` / `Table`) with `#111113` active pill.
   - **Right Pill**: Quiet monochrome gate indicator (`✓ 9/9`), sleek hairline cross-stage handoff (`转入配色 →`), primary charcoal `导出` / `Export`, and `⋯` utility popover (`EN / 中`, Manuscript Gate, Psychophysics Lab, Shortcuts).
2. **Collapsible Floating Left Island (`220px` wide, `12px` inset, rounded `14px`)**:
   - Holds Panels pool (`Layout`), Elements & Protected Images (`Figure`), or Structure & Compute (`Table`).
   - Top-right collapse button folds the island into a tiny floating reopen trigger so users gain immediate full-canvas breathing room.
3. **Collapsible Floating Right Inspector Island (`300px` wide, `12px` inset, rounded `14px`)**:
   - Unified 3-Tab segmented control (`预设 / 精修 / 核验` · `Presets / Refine / Audit`) preserving 100% of existing capabilities across all 3 studios:
     - **Layout**: `预设` (1-Click CNS Presets, Journal Family/Tier, Grid Mode, Global Page Flow & Typography) · `精修` (Auto-focuses on canvas selection: Selected Panel, Single-Text Styling, Legend Docking/Orientation/Color, Universal Any-Panel ROI Framing & Linked Zoom/PiP, Margin Trim) · `核验` (`L0–L8` 9-Gate Certificate + Mode B Upstream Lockfile trigger).
     - **Figure**: `预设` (1-Click Manuscript Match, Aesthetic DNA OKLCH Sculpting, 3,434 Curated Palettes & Search/Filter) · `精修` (Auto-focuses on selected element: Swatch/HEX, Opacity, Role, Panel Scope Isolation, Split Overlay/Same-Name, Lock) · `核验` (Cross-Panel Rules, CVD/Grayscale Simulation, 5-Axis Manifold & Fluor LUT, Psychophysics Lab & Manuscript Gate triggers).
     - **Table**: `预设` (1-Click CNS Three-Line / Matrix Heatmap / FT / Raw Presets, Heatmap Ramp Selection) · `精修` (Heatmap Normalization/Center/Log/Outlier Clip, Emphasis Policy, Row Rhythm, Tabular Nums) · `核验` (`GRIM / aGRIMMER / Bhatia-Davis / statcheck` Source-Free Forensics + `CM1–CM3` Cross-Modal Figure–Table Verification).
4. **Bottom-Center Floating Capsule Dock (`14px` from bottom edge)**:
   - Houses viewport-centric actions removed from the top bar: `Undo / Redo`, `Hold Compare`, `Spine Guides` (Layout) / `Copy Table` (Table), `Zoom Out / % / Zoom In / Fit`, and **`纯净画布` / `Zen Canvas` (`Tab`)** to hide/restore both floating side islands in one click.
5. **Wide Gallery Opening Landing (`1120px` max-width)**:
   - Exact original Chinese & English poetic headlines rendered in `36–40px` Editorial Serif beneath the centered vermilion seal.
   - Airy elevated pure-white upload card (`18px` radius, hairline border, soft ambient elevation — replacing harsh thick dashed borders).
   - Spacious 3- or 4-column museum-matted sample gallery cards underneath.

## Elevation & Depth

- **Infinite Canvas (`Level 0`)**: Flat `#F2F3F5` architectural dot-grid stage.
- **Artifact Sheet (`Level 1`)**: Pure `#FFFFFF` scientific figure/table — `0 1px 3px rgba(17,17,19,0.05), 0 14px 38px rgba(17,17,19,0.08)`.
- **Floating Glass Islands & Pills (`Level 2`)**: `rgba(255,255,255,0.92)` + `backdrop-filter: blur(16px)` + `1px solid rgba(17,17,19,0.08)` + `0 4px 20px rgba(17,17,19,0.06), 0 1px 3px rgba(17,17,19,0.04)`.
- **Popovers, Dialogs & Contextual Toolbars (`Level 3`)**: `0 12px 36px rgba(17,17,19,0.12), 0 2px 8px rgba(17,17,19,0.06)`.

## Shapes

- `--radius-xs: 6px` — color swatches, small tags, micro-inputs.
- `--radius-sm: 8px` — buttons, selects, list rows, preset tiles.
- `--radius-md: 14px` — floating glass islands, sample gallery cards, dialogs.
- `--radius-lg: 18px` — landing upload hero card.
- `--radius-pill: 999px` — floating top pills, segmented tracks, bottom canvas dock, primary CTAs.

## Do's and Don'ts

### Do
- Keep 100% of original Chinese & English poetic headlines and feature capabilities intact.
- Use CSS tokens from `styles/tokens.css` across modular stylesheets (`shell.css`, `landing.css`, `layout-studio.css`, `figure-studio.css`, `table-studio.css`).
- Support `Tab` shortcut and dock toggle for Zen full-screen canvas inspection, plus smooth `prefers-reduced-motion` alternatives.
- Lazy-load the three studios via `React.lazy()` so initial bundle stays lean and snappy.

### Don't
- Never overwrite original poetic couplets or remove any existing feature/tool/preset/audit panel.
- Never use left accent stripes (`inset 3px 0 0`), yellow/beige backgrounds, loud multi-color chrome pill clusters, or hardcoded `"Inter"` UI fonts.
- Never alter exported publication table/figure academic fonts (`Arial` / `Helvetica` / `Times New Roman`).
