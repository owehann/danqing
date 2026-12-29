# Top-Conf 25+ Anti-Reject Design Rules & FigureForge Editable Scene Contract

Synthesized from:
- `qwdwqfwq/topconf-paper-figure-gallery` (`docs/METHODOLOGY.md` & `forge/EDITABLE_EXPORT.md`)
- `Yuan1z0825/nature-skills` (`vector-schematic-style-rules.md`)
- `c-narcissus/paper-framework-figure-studio-pro` (`v3.2.15f` strict prompt contracts)

---

## 1. Anti-Reject Quality Checklist (Must Pass Before Delivery)

### A. Structural & Information-Design Veto Rules
1. **No Photo Dump**: Raw bitmap area > 80% with zero vector structure, callouts, or hierarchy -> add labeled vector framing and linked quantitative summary.
2. **No Default Chart Dump**: Never pass a raw default matplotlib/ggplot2 chart with thin default lines, cramped legend, and zero narrative framing as a Figure 1.
3. **No Text Wall / Table Page**: Replace multi-sentence paragraphs inside diagram boxes with telegraphic 2–6 word titles + at most 1 concise subtitle line; move prose to caption or Speaker Notes.
4. **No Edge Cut / Border Ink Clipping**: Maintain `>= 20–30 px` (or `>= 8 pt`) clean outer canvas margin so no glyph, arrowhead, or rounded border touches the canvas edge.
5. **No False Relay Data-Flow Arrows**: If Module A produces `X` and Module C consumes `X`, never route `X` through Module B merely for layout convenience.
6. **Edge-Label-First for Variables & Metrics**: Scalar metrics (`rho`, `FDR`, `r = 40 µm`, loss weights) belong on arrows, ports, or compact pill tags — never drawn as peer large module boxes.
7. **No Duplicated Identical Process Lanes**: Repeated roles/samples/arms share one canonical lane with compact badges or `×N` stack notation, branching only where behavior diverges.
8. **Single Monotone Mainline**: Main information flow moves strictly left-to-right or top-to-bottom; reserve curved or dashed return arcs exclusively for feedback/iteration loops.
9. **No Meaning Overload on Line Styles**: Solid = primary data/control flow; Dashed = exactly ONE secondary semantic (either group boundary OR feedback loop — if group boundary is dashed, use dotted for feedback).
10. **Strict Hero Accent Restraint**: White (`#FFFFFF`) or warm-paper (`#F8FAFC` / `#F6F5F1`) canvas; neutral pale/slate fills for standard components; **1 primary accent + at most 1 secondary accent** for the novel contribution.

### B. Geometry, Routing & Typography Veto Rules
11. **Box Sized From Measured Text**: Compute box width from `max_line_chars * font_px * 0.62 + 2 * padding` so labels never collide with box strokes.
12. **Equal Grids & Shared Edges**: Peer boxes in a row share exact `y`, `height`, and horizontal gap; peer boxes in a column share exact `x`, `width`, and vertical gap.
13. **Max 3 Nesting Levels**: Outer group container is always lighter (or outline-only) than inner child nodes.
14. **Midpoint / Quarter-Point Anchoring**: Connectors attach cleanly at side midpoints (or exact 1/3, 2/3 ports), never randomly along corners; zero connectors hugging parallel to box borders.
15. **Zero Arrow-Through-Text**: Route connectors cleanly around labels or place a solid white pill halo (`#FFFFFF`) behind edge labels.
16. **Pure Dark Ink & Live Text**: Use `#000000` or `#0F172A` for primary text (never pale grey labels); keep `<text>` live in SVG/PDF so editors can adjust strings cleanly.
17. **Zero AI Artifacts**: Ban glossy 3D glass orbs, heavy Gaussian drop shadows, dark-mode neon gradients, bokeh lighting, and invented decorative symbols.

---

## 2. FigureForge Editable Scene JSON Contract (`SVG` + `PDF` + `PNG` + `.drawio`)

To guarantee every generated schematic is **100% editable** (never trapped in a flat raster PNG), `scripts/render_vector_schematic.py` compiles one unified JSON scene into:
- `.svg` (true live-text vector SVG, compatible with Illustrator / Figma / Inkscape / PowerPoint)
- `.pdf` (vector PDF via `cairosvg`, compatible with LaTeX & `danqing` recoloring)
- `.png` (300 DPI crisp preview for visual inspection & Google Slides)
- `.drawio` (native mxGraph XML with individual editable `mxCell` containers, boxes, labels, and orthogonal connectors — open directly in `app.diagrams.net` / desktop Draw.io!)

### Minimal Scene JSON Schema
```json
{
  "canvas": {"width": 1600, "height": 840, "background": "#FFFFFF"},
  "title": "Optional Concise Main Title (<=42 chars or omit)",
  "groups": [
    {
      "id": "g_stage1",
      "label": "Stage 1 · Spatial Input",
      "x": 36, "y": 40, "w": 420, "h": 740,
      "fill": "#F8FAFC", "stroke": "#94A3B8", "dashed": true,
      "badge": "1", "badge_fill": "#1E3A5F"
    }
  ],
  "nodes": [
    {
      "id": "n_wsi",
      "title": "40x Unobstructed H&E",
      "subtitle": "0.273 um/px WSI + 2 um bins",
      "x": 68, "y": 130, "w": 356, "h": 110,
      "fill": "#EFF6FF", "stroke": "#2563EB", "stroke_width": 2.2,
      "accent_bar": "#2563EB", "novel": false
    }
  ],
  "edges": [
    {
      "id": "e_1",
      "from": "n_wsi", "from_side": "right",
      "to": "n_core", "to_side": "left",
      "label": "J_s * v_chip",
      "step": "1",
      "stroke": "#0F172A", "stroke_width": 2.4, "dashed": false
    }
  ]
}
```
