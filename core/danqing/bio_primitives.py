"""Cell Press 2026 Bio-Computational Vector Primitives (`danqing.bio_primitives`).

Reusable pure-vector SVG primitives distilled from all 20 Cell Press Vol. 189 (Sep 17, 2026)
flagship papers (107 visual plates):
  - Organic cellular biology: basal cells, dendritic/stellate perturbed cells, split perturbation
    cells, 8-bit pixel-cell digital-biology badges, RNA squiggles, lipid bilayers, fluorophore-locked
    sarcomere units, compressed-intron exon/protein-domain tracks, and 7-layer cortical wedges.
  - Computational & agentic architectures: 3D shaded latent manifolds (P02 Fig 3), Matryoshka
    nested hierarchy shells (P02 Fig 4), 4-scale telescopic zoom frustums (P19 Fig 1A), Transformer
    vertical attention slab stacks (P10 Fig 1C), supervisor/worker robot agent nodes & latency-scaled
    DAG swimlanes (P20 Fig 2D), and rollout branching trees + bimodal KDE drift panels (P19 Fig 4).
  - Editorial pastel containers & inline scientific micro-plots: organic splash funnels, sweeping
    stage chevrons, dense micro-UMAP, micro-volcano, and clustered Viridis micro-heatmaps.

Zero raster dependencies; every primitive emits clean, inspectable, editable SVG markup.

License: Apache-2.0
"""
from __future__ import annotations

import html
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

FONT_CELL_SANS = "Helvetica Neue, Arial, DejaVu Sans, sans-serif"

CELL_2026_TOKENS: dict[str, Any] = {
    "whitespace_target": 0.696,
    "median_hsv_saturation": 0.348,
    "surfaces": {
        "warm_cream": "#F6EFE8",
        "parchment": "#FAF6F0",
        "ice_blue": "#D7ECFF",
        "ice_blue_stroke": "#295B77",
        "sage_light": "#D4E8D0",
        "sage_mid": "#A6CF9F",
        "sage_stroke": "#689660",
        "blush": "#F9E5DE",
        "blush_stroke": "#C68773",
        "neutral_card": "#D2D3D4",
        "neutral_subcard": "#E1E2E3",
        "white_card": "#FFFFFF",
        "hairline_black": "#111111",
    },
    "palettes": {
        "basal_vs_perturbed": {
            "basal_fill": "#B4D3E9",
            "basal_stroke": "#557D9D",
            "perturbed_fill": "#EECCC6",
            "perturbed_stroke": "#B1756D",
            "bolt": "#B01824",
        },
        "world_model": {
            "observed": "#111111",
            "predicted": "#2563EB",
            "transition": "#EA580C",
            "manifold_top": "#F4E2D8",
            "manifold_mid": "#D7E6F5",
            "manifold_deep": "#7DA4CC",
        },
        "vascular_av": ["#B91C1C", "#D97706", "#7E22CE", "#2563EB", "#1D4ED8"],
        "tri_state_sex": {"male": "#4E79A7", "virgin_female": "#C85A8B", "mated_female": "#9E2A35", "control": "#6E757C"},
        "sarcomere_fluor": {"Zasp52": "#EAB308", "Troponin": "#06B6D4", "Myosin": "#D946EF"},
    },
}


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def arrow_marker_def(marker_id: str, color: str = "#111111", scale: float = 1.0) -> str:
    mw, mh = 10.0 * scale, 8.0 * scale
    refx, refy = 8.2 * scale, 4.0 * scale
    d = f"M 0.5,{0.6*scale:.2f} L {9.4*scale:.2f},{4.0*scale:.2f} L 0.5,{7.4*scale:.2f} L {2.4*scale:.2f},{4.0*scale:.2f} Z"
    return (
        f'<marker id="{_esc(marker_id)}" markerWidth="{mw:.2f}" markerHeight="{mh:.2f}" '
        f'refX="{refx:.2f}" refY="{refy:.2f}" orient="auto" markerUnits="userSpaceOnUse">'
        f'<path d="{d}" fill="{_esc(color)}"/></marker>'
    )


# =============================================================================
# 1. Cellular & Molecular Biology Vector Primitives
# =============================================================================
def basal_cell_svg(
    cx: float,
    cy: float,
    r: float = 18.0,
    *,
    tint: str = "blue",
    nuc_dx: float = -0.08,
    nuc_dy: float = 0.05,
    aspect: float = 0.93,
    rot: float = 0.0,
) -> str:
    """Smooth ovoid unperturbed cell with translucent cytoplasm & eccentric nucleus."""
    palettes = {
        "blue": ("#B4D3E9", "#557D9D", "#5E89AC"),
        "pale_blue": ("#CFE2F0", "#658CA9", "#6C93B2"),
        "cyan_blue": ("#A3CEE8", "#4D7E9F", "#5082A4"),
        "green": ("#B6DDB8", "#558C5A", "#5F9764"),
        "pink_round": ("#F1CBC7", "#AC7069", "#AC6E67"),
        "tan_round": ("#E4CBB9", "#A27A62", "#9F765E"),
        "lavender": ("#D8D0EE", "#6B5CA5", "#6B5CA5"),
    }
    fill, stroke, nuc = palettes.get(tint, palettes["blue"])
    rx, ry = float(r), float(r) * float(aspect)
    nr = float(r) * 0.39
    sw = max(0.95, float(r) * 0.062)
    return (
        f'<g class="dq-basal-cell" transform="translate({cx:.1f},{cy:.1f}) rotate({rot:.1f})">'
        f'<ellipse cx="0" cy="0" rx="{rx:.1f}" ry="{ry:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        f'<ellipse cx="{nuc_dx*r:.1f}" cy="{nuc_dy*r:.1f}" rx="{nr:.1f}" ry="{nr*0.88:.1f}" fill="{nuc}" opacity="0.88"/>'
        f"</g>"
    )


def spiky_cell_svg(
    cx: float,
    cy: float,
    r: float = 21.0,
    *,
    variant: int = 0,
    tint: str = "coral",
) -> str:
    """Delicate stellate/mesenchymal perturbed cell with tapering cubic Bezier pseudopods."""
    palettes = {
        "coral": ("#EECCC6", "#B1756D", "#A5665F"),
        "rose": ("#E7B3AD", "#A6655F", "#9E5C56"),
        "tan": ("#E8CBB8", "#A87E65", "#A0745B"),
        "beige": ("#E7D2C4", "#A8816C", "#9F7862"),
        "blue_star": ("#83B9DD", "#3E7399", "#3B6E94"),
        "amber": ("#F2D8A7", "#A87528", "#9D6C20"),
    }
    fill, stroke, nuc = palettes.get(tint, palettes["coral"])
    shapes = (
        "M -1.06,0.04 C -0.62,-0.16 -0.46,-0.32 -0.22,-0.94 C -0.02,-0.40 0.22,-0.44 0.88,-0.62 C 0.44,-0.16 0.56,0.06 1.08,0.28 C 0.54,0.28 0.36,0.48 0.36,0.92 C 0.02,0.48 -0.28,0.52 -0.78,0.64 C -0.48,0.24 -0.62,0.14 -1.06,0.04 Z",
        "M -1.10,0.18 C -0.58,-0.02 -0.60,-0.32 -0.44,-0.88 C -0.10,-0.42 0.16,-0.54 0.62,-0.78 C 0.42,-0.24 0.64,-0.08 1.06,0.12 C 0.54,0.26 0.48,0.52 0.24,0.88 C -0.06,0.46 -0.34,0.68 -0.84,0.60 C -0.54,0.26 -0.70,0.24 -1.10,0.18 Z",
        "M -0.96,-0.32 C -0.46,-0.34 -0.24,-0.52 0.08,-0.96 C 0.26,-0.46 0.50,-0.62 0.94,-0.42 C 0.56,-0.04 0.68,0.18 0.98,0.48 C 0.46,0.42 0.28,0.64 0.04,0.94 C -0.18,0.46 -0.48,0.62 -0.92,0.36 C -0.54,0.06 -0.66,-0.12 -0.96,-0.32 Z",
        "M -0.92,-0.24 C -0.48,-0.52 0.06,-0.74 0.56,-0.54 C 0.88,-0.24 0.86,0.24 0.58,0.56 C 0.18,0.82 -0.32,0.78 -0.68,0.48 C -0.94,0.22 -1.02,-0.02 -0.92,-0.24 Z",
    )
    d = shapes[int(variant) % len(shapes)]
    return (
        f'<g class="dq-spiky-cell" transform="translate({cx:.1f},{cy:.1f}) scale({r:.2f})">'
        f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{1.15/max(1.0, r):.4f}" stroke-linejoin="round"/>'
        f'<ellipse cx="0.02" cy="0.03" rx="0.28" ry="0.21" fill="{nuc}" opacity="0.84"/>'
        f"</g>"
    )


def perturbation_bolt_svg(cx: float, cy: float, h: float = 22.0, fill: str = "#B01824") -> str:
    """Crisp geometric perturbation lightning bolt."""
    s = float(h) / 32.0
    return f'<path class="dq-bolt" d="M 3,-16 L -10,1 L -1,1 L -6,16 L 11,-2 L 1,-2 Z" transform="translate({cx:.1f},{cy:.1f}) scale({s:.3f})" fill="{_esc(fill)}"/>'


def perturbation_badge_svg(cx: float, cy: float, r: float = 9.0, stroke: str = "#B01824") -> str:
    """Circular crimson-ringed perturbation badge (State Cell 2026 Fig 1C motif)."""
    return (
        f'<g class="dq-pert-badge">'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#FFFFFF" stroke="{_esc(stroke)}" stroke-width="1.6"/>'
        f"{perturbation_bolt_svg(cx, cy, h=r * 1.38, fill=stroke)}"
        f"</g>"
    )


def split_perturbation_cell_svg(
    cx: float,
    cy: float,
    r: float = 27.0,
    *,
    clip_id_prefix: str = "dq_split",
    show_bolt: bool = True,
) -> tuple[str, str]:
    """Return `(defs_xml, body_svg)` for a vertically split basal/perturbed cell (`P10 Fig 1A`)."""
    cid_l = f"{clip_id_prefix}_L"
    cid_r = f"{clip_id_prefix}_R"
    pad = r * 1.7
    defs = (
        f'<clipPath id="{cid_l}"><rect x="{cx - pad:.1f}" y="{cy - pad:.1f}" width="{pad:.1f}" height="{2*pad:.1f}"/></clipPath>\n'
        f'<clipPath id="{cid_r}"><rect x="{cx:.1f}" y="{cy - pad:.1f}" width="{pad:.1f}" height="{2*pad:.1f}"/></clipPath>'
    )
    parts = [
        '<g class="dq-split-cell">',
        f'<g clip-path="url(#{cid_l})">{basal_cell_svg(cx, cy, r=r, tint="blue", nuc_dx=0.0, nuc_dy=0.0)}</g>',
        f'<g clip-path="url(#{cid_r})">{spiky_cell_svg(cx + 1.0, cy, r=r * 1.32, variant=0, tint="coral")}</g>',
        f'<line x1="{cx:.1f}" y1="{cy - r * 1.48:.1f}" x2="{cx:.1f}" y2="{cy + r * 1.65:.1f}" stroke="#111111" stroke-width="1.7"/>',
    ]
    if show_bolt:
        parts.append(perturbation_bolt_svg(cx + r * 0.25, cy - r * 1.95, h=r * 0.82, fill="#965B4B"))
    parts.append("</g>")
    return defs, "\n".join(parts)


def pixel_cell_glyph_svg(cx: float, cy: float, px: float = 2.6, ring_col: str = "#B4DCF0", nuc_col: str = "#7BB4CF") -> str:
    """8-bit stair-stepped pixel-art cell icon (digital-biology emblem)."""
    ring = (
        (2, 0), (3, 0), (4, 0), (1, 1), (5, 1),
        (0, 2), (6, 2), (0, 3), (6, 3), (0, 4), (6, 4),
        (1, 5), (5, 5), (2, 6), (3, 6), (4, 6),
    )
    nuc = ((2, 2), (3, 2), (2, 3), (3, 3))
    x0, y0 = cx - 3.5 * px, cy - 3.5 * px
    w_pix = px * 0.90
    rects = [
        f'<rect x="{x0+gx*px:.2f}" y="{y0+gy*px:.2f}" width="{w_pix:.2f}" height="{w_pix:.2f}" fill="{ring_col}"/>'
        for gx, gy in ring
    ] + [
        f'<rect x="{x0+gx*px:.2f}" y="{y0+gy*px:.2f}" width="{w_pix:.2f}" height="{w_pix:.2f}" fill="{nuc_col}"/>'
        for gx, gy in nuc
    ]
    return "<g>" + "".join(rects) + "</g>"


def pixel_cell_badge_svg(cx: float, cy: float, r: float = 22.0, *, mode: str = "single") -> str:
    """Circular digital-biology emblem (`mode='single'` deep teal SE, `mode='cluster'` deep olive ST)."""
    if mode == "cluster":
        parts = [f'<g class="dq-pixel-badge"><circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#354D00" stroke="#537218" stroke-width="1.8"/>']
        offsets = ((-0.34, -0.43), (0.31, -0.45), (-0.48, 0.13), (0.04, 0.03), (0.48, 0.21), (-0.08, 0.56))
        for dx, dy in offsets:
            parts.append(pixel_cell_glyph_svg(cx + dx * r, cy + dy * r, px=r * 0.068, ring_col="#9CD972", nuc_col="#649234"))
        parts.append("</g>")
        return "\n".join(parts)
    return (
        f'<g class="dq-pixel-badge">'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#17526C" stroke="#2D6D89" stroke-width="1.4"/>'
        f"{pixel_cell_glyph_svg(cx, cy, px=r * 0.185, ring_col='#B4DCF0', nuc_col='#7BB4CF')}"
        f"</g>"
    )


def rna_squiggle_svg(cx: float, cy: float, w: float = 24.0, color: str = "#4D5560", sw: float = 1.7) -> str:
    """Twin sinusoidal RNA transcript profile waves."""
    hw = float(w) / 2.0
    paths = []
    for dy in (-3.0, 3.0):
        d = (
            f"M {cx-hw:.1f},{cy+dy:.1f} "
            f"C {cx-hw*0.55:.1f},{cy+dy-4.2:.1f} {cx-hw*0.15:.1f},{cy+dy+4.2:.1f} {cx+hw*0.25:.1f},{cy+dy-2.2:.1f} "
            f"C {cx+hw*0.55:.1f},{cy+dy-4.2:.1f} {cx+hw*0.80:.1f},{cy+dy+2.8:.1f} {cx+hw:.1f},{cy+dy:.1f}"
        )
        paths.append(f'<path d="{d}" fill="none" stroke="{_esc(color)}" stroke-width="{sw:.1f}" stroke-linecap="round"/>')
    return '<g class="dq-rna-squiggle">' + "".join(paths) + "</g>"


def curly_brace_svg(
    x: float,
    y0: float,
    y1: float,
    *,
    side: str = "left",
    color: str = "#4D8040",
    sw: float = 1.8,
    depth: float = 10.0,
) -> str:
    """Crisp vector curly brace `{` or `}`."""
    ym = 0.5 * (y0 + y1)
    sgn = -1.0 if side == "left" else 1.0
    span = max(24.0, y1 - y0)
    k = min(14.0, span * 0.18)
    d = (
        f"M {x:.1f},{y0:.1f} "
        f"C {x+sgn*depth*0.65:.1f},{y0:.1f} {x+sgn*depth*0.45:.1f},{y0+k*0.6:.1f} {x+sgn*depth*0.45:.1f},{y0+k:.1f} "
        f"L {x+sgn*depth*0.45:.1f},{ym-k*0.7:.1f} "
        f"C {x+sgn*depth*0.45:.1f},{ym-k*0.18:.1f} {x+sgn*depth:.1f},{ym:.1f} {x+sgn*depth:.1f},{ym:.1f} "
        f"C {x+sgn*depth:.1f},{ym:.1f} {x+sgn*depth*0.45:.1f},{ym+k*0.18:.1f} {x+sgn*depth*0.45:.1f},{ym+k*0.7:.1f} "
        f"L {x+sgn*depth*0.45:.1f},{y1-k:.1f} "
        f"C {x+sgn*depth*0.45:.1f},{y1-k*0.6:.1f} {x+sgn*depth*0.65:.1f},{y1:.1f} {x:.1f},{y1:.1f}"
    )
    return f'<path class="dq-brace" d="{d}" fill="none" stroke="{_esc(color)}" stroke-width="{sw:.1f}" stroke-linecap="round"/>'


def lipid_bilayer_svg(x0: float, x1: float, y: float, *, height: float = 22.0, head_r: float = 3.2) -> str:
    """Clean horizontal phospholipid bilayer strip (`P07`, `P18`)."""
    out = [
        '<g class="dq-bilayer">',
        f'<rect x="{x0:.1f}" y="{y - height/2:.1f}" width="{x1-x0:.1f}" height="{height:.1f}" fill="#F3EFE6" data-danqing-role="container"/>',
    ]
    step = head_r * 2.45
    cx = x0 + head_r + 1.0
    while cx <= x1 - head_r:
        out.append(f'<line x1="{cx-1.0:.1f}" y1="{y-height/2+head_r:.1f}" x2="{cx-1.0:.1f}" y2="{y-1.2:.1f}" stroke="#C2B59B" stroke-width="0.8"/>')
        out.append(f'<line x1="{cx+1.0:.1f}" y1="{y-height/2+head_r:.1f}" x2="{cx+1.0:.1f}" y2="{y-1.2:.1f}" stroke="#C2B59B" stroke-width="0.8"/>')
        out.append(f'<line x1="{cx-1.0:.1f}" y1="{y+height/2-head_r:.1f}" x2="{cx-1.0:.1f}" y2="{y+1.2:.1f}" stroke="#C2B59B" stroke-width="0.8"/>')
        out.append(f'<line x1="{cx+1.0:.1f}" y1="{y+height/2-head_r:.1f}" x2="{cx+1.0:.1f}" y2="{y+1.2:.1f}" stroke="#C2B59B" stroke-width="0.8"/>')
        out.append(f'<circle cx="{cx:.1f}" cy="{y-height/2:.1f}" r="{head_r:.1f}" fill="#D6C6A5" stroke="#9B8968" stroke-width="0.7"/>')
        out.append(f'<circle cx="{cx:.1f}" cy="{y+height/2:.1f}" r="{head_r:.1f}" fill="#D6C6A5" stroke="#9B8968" stroke-width="0.7"/>')
        cx += step
    out.append("</g>")
    return "\n".join(out)


def exon_domain_track_svg(
    x: float,
    y: float,
    w: float,
    exons: Sequence[tuple[float, float, str]],
    *,
    domains: Sequence[tuple[float, float, str, str]] = (),
    track_h: float = 14.0,
    gene_label: str = "",
) -> str:
    """Compressed-intron exon + protein domain architecture track (`P18 Isoform MERFISH Fig 5/7`).

    `exons`: list of `(start_frac_0_1, end_frac_0_1, hex_color)`
    `domains`: optional list of `(start_frac_0_1, end_frac_0_1, hex_color, domain_label)`
    """
    out = ['<g class="dq-exon-domain-track">']
    yc = y + track_h / 2.0
    out.append(f'<line x1="{x:.1f}" y1="{yc:.1f}" x2="{x+w:.1f}" y2="{yc:.1f}" stroke="#475569" stroke-width="1.3"/>')
    for s0, s1, col in exons:
        ex0 = x + max(0.0, min(1.0, float(s0))) * w
        ex1 = x + max(0.0, min(1.0, float(s1))) * w
        out.append(
            f'<rect x="{ex0:.1f}" y="{y:.1f}" width="{max(2.0, ex1-ex0):.1f}" height="{track_h:.1f}" '
            f'rx="2.0" fill="{_esc(col)}" stroke="#1E293B" stroke-width="0.8"/>'
        )
    if gene_label:
        out.append(
            f'<text x="{x-6:.1f}" y="{yc+4:.1f}" text-anchor="end" font-family="{FONT_CELL_SANS}" '
            f'font-size="11.0" font-style="italic" fill="#111111">{_esc(gene_label)}</text>'
        )
    if domains:
        dy = y + track_h + 8.0
        for d0, d1, dcol, dlbl in domains:
            dx0 = x + max(0.0, min(1.0, float(d0))) * w
            dx1 = x + max(0.0, min(1.0, float(d1))) * w
            dw = max(6.0, dx1 - dx0)
            out.append(
                f'<rect x="{dx0:.1f}" y="{dy:.1f}" width="{dw:.1f}" height="{track_h*0.95:.1f}" '
                f'rx="4.0" fill="{_esc(dcol)}" stroke="#334155" stroke-width="0.7"/>'
            )
            if dlbl and dw >= 24.0:
                out.append(
                    f'<text x="{dx0+dw/2:.1f}" y="{dy+track_h*0.72:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_CELL_SANS}" font-size="9.5" fill="#111111">{_esc(dlbl)}</text>'
                )
    out.append("</g>")
    return "\n".join(out)


def cortical_layer_wedge_svg(
    cx: float,
    cy: float,
    *,
    r_inner: float = 28.0,
    r_outer: float = 112.0,
    start_deg: float = -125.0,
    end_deg: float = -55.0,
    layer_labels: Sequence[str] = ("WM", "L6", "L5", "L4", "L3", "L2", "L1"),
    layer_colors: Sequence[str] = ("#E2E8F0", "#CBD5E1", "#B8D0E4", "#C8DECE", "#E5DFC5", "#EED6C4", "#F4E4DF"),
) -> str:
    """Curved anatomical 7-layer cortical wedge (`P06 ALS Fig 1H/4E`)."""
    n = max(1, len(layer_labels))
    dr = (r_outer - r_inner) / n
    a0, a1 = math.radians(start_deg), math.radians(end_deg)
    out = ['<g class="dq-cortical-wedge">']
    for i, lbl in enumerate(layer_labels):
        r0 = r_inner + i * dr
        r1 = r0 + dr
        col = layer_colors[i % len(layer_colors)]
        p0 = (cx + r0 * math.cos(a0), cy + r0 * math.sin(a0))
        p1 = (cx + r1 * math.cos(a0), cy + r1 * math.sin(a0))
        p2 = (cx + r1 * math.cos(a1), cy + r1 * math.sin(a1))
        p3 = (cx + r0 * math.cos(a1), cy + r0 * math.sin(a1))
        d = (
            f"M {p0[0]:.1f},{p0[1]:.1f} L {p1[0]:.1f},{p1[1]:.1f} "
            f"A {r1:.1f},{r1:.1f} 0 0,1 {p2[0]:.1f},{p2[1]:.1f} "
            f"L {p3[0]:.1f},{p3[1]:.1f} "
            f"A {r0:.1f},{r0:.1f} 0 0,0 {p0[0]:.1f},{p0[1]:.1f} Z"
        )
        out.append(f'<path d="{d}" fill="{_esc(col)}" stroke="#475569" stroke-width="0.9"/>')
        rm = 0.5 * (r0 + r1)
        am = 0.5 * (a0 + a1)
        lbl_fs = min(10.0, max(6.8, dr * 0.58))
        out.append(
            f'<text x="{cx + rm*math.cos(am):.1f}" y="{cy + rm*math.sin(am) + lbl_fs*0.34:.1f}" text-anchor="middle" '
            f'font-family="{FONT_CELL_SANS}" font-size="{lbl_fs:.1f}" fill="#111111">{_esc(lbl)}</text>'
        )
    out.append("</g>")
    return "\n".join(out)


# =============================================================================
# 1b. Concrete Multi-Scale Biological Specimen Icons (P02 Fig 3 & Fig 4)
# =============================================================================
def small_molecule_svg(cx: float, cy: float, scale: float = 1.0) -> str:
    """Ball-and-stick small molecule icon (P02 Fig 4 Molecule FM)."""
    s = float(scale)
    nodes = [(-14, 4, "#3B82C4", 3.6), (-4, -5, "#25578A", 4.0), (7, 2, "#3B82C4", 3.6), (15, -7, "#64A5DC", 3.2), (-1, 10, "#64A5DC", 3.0)]
    edges = [(0, 1), (1, 2), (2, 3), (1, 4)]
    out = [f'<g class="dq-small-molecule" transform="translate({cx:.1f},{cy:.1f}) scale({s:.3f})">']
    for a, b in edges:
        out.append(f'<line x1="{nodes[a][0]}" y1="{nodes[a][1]}" x2="{nodes[b][0]}" y2="{nodes[b][1]}" stroke="#475569" stroke-width="1.5" stroke-linecap="round"/>')
    for nx, ny, col, r in nodes:
        out.append(f'<circle cx="{nx}" cy="{ny}" r="{r}" fill="{col}" stroke="#1E3A5F" stroke-width="0.7"/>')
    out.append("</g>")
    return "".join(out)


def dna_helix_svg(cx: float, cy: float, scale: float = 1.0) -> str:
    """Crisp double-strand DNA helix icon (P02 Fig 4 Molecule FM)."""
    s = float(scale)
    out = [f'<g class="dq-dna-helix" transform="translate({cx:.1f},{cy:.1f}) scale({s:.3f})">']
    # Base-pair rungs
    for dy, hw in ((-12, 5.2), (-7, 3.0), (-2, 5.5), (3, 5.5), (8, 3.0), (13, 5.2)):
        out.append(f'<line x1="{-hw:.1f}" y1="{dy}" x2="{hw:.1f}" y2="{dy}" stroke="#94A3B8" stroke-width="1.0"/>')
    out.append('<path d="M -6,-15 C 6,-9 6,-3 -6,3 C -12,6 -6,12 6,16" fill="none" stroke="#3B82C4" stroke-width="1.9" stroke-linecap="round"/>')
    out.append('<path d="M 6,-15 C -6,-9 -6,-3 6,3 C 12,6 6,12 -6,16" fill="none" stroke="#C85A53" stroke-width="1.9" stroke-linecap="round"/>')
    out.append("</g>")
    return "".join(out)


def protein_ribbon_svg(cx: float, cy: float, scale: float = 1.0) -> str:
    """Folded 3D alpha-helix coil & beta-sheet ribbon protein icon (P02 Fig 4 Molecule FM)."""
    s = float(scale)
    return (
        f'<g class="dq-protein-ribbon" transform="translate({cx:.1f},{cy:.1f}) scale({s:.3f})">'
        # Back-side helix turns (darker indigo for depth)
        f'<path d="M -12,-11 C -6,-15 2,-13 4,-7 M -12,-1 C -6,-5 2,-3 4,3 M -12,9 C -6,5 2,7 4,13" '
        f'fill="none" stroke="#463780" stroke-width="3.0" stroke-linecap="round"/>'
        # Front-side bright alpha-helix turns (overlapping back turns for 3D helical coil!)
        f'<path d="M 4,-7 C 6,-2 -6,0 -12,-1 M 4,3 C 6,8 -6,10 -12,9" '
        f'fill="none" stroke="#8C7AD0" stroke-width="3.3" stroke-linecap="round"/>'
        f'<path d="M 4,-7 C 6,-2 -6,0 -12,-1 M 4,3 C 6,8 -6,10 -12,9" '
        f'fill="none" stroke="#C5BBEE" stroke-width="1.0" stroke-linecap="round"/>'
        # Connecting loop into antiparallel beta-strand arrow on right
        f'<path d="M 4,13 C 9,15 14,10 13,2 L 13,-10" fill="none" stroke="#5A4A9E" stroke-width="2.1" stroke-linecap="round"/>'
        f'<polygon points="13,-15 8.8,-8.5 17.2,-8.5" fill="#7C6AC4" stroke="#463780" stroke-width="0.7" stroke-linejoin="round"/>'
        f"</g>"
    )


def interactome_graph_svg(cx: float, cy: float, scale: float = 1.0) -> str:
    """Multi-color molecular interactome network graph icon (P02 Fig 3 & Fig 4)."""
    s = float(scale)
    pts = [
        (-22, 4, "#3B82C4", 4.5), (-8, -12, "#5FA292", 5.0), (10, -14, "#8F72B5", 4.6),
        (22, 2, "#3B82C4", 4.4), (6, 14, "#5FA292", 4.8), (-12, 16, "#8F72B5", 4.2), (1, 0, "#2B59C3", 5.2),
    ]
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 6), (1, 6), (2, 6), (3, 6), (4, 6)]
    out = [f'<g class="dq-interactome-graph" transform="translate({cx:.1f},{cy:.1f}) scale({s:.3f})">']
    for a, b in edges:
        out.append(f'<line x1="{pts[a][0]}" y1="{pts[a][1]}" x2="{pts[b][0]}" y2="{pts[b][1]}" stroke="#64748B" stroke-width="1.2"/>')
    for px, py, col, r in pts:
        out.append(f'<circle cx="{px}" cy="{py}" r="{r}" fill="{col}" stroke="#FFFFFF" stroke-width="0.9"/>')
    out.append("</g>")
    return "".join(out)


def detailed_cell_svg(cx: float, cy: float, r: float = 20.0, *, activated: bool = False) -> str:
    """Cell Press P02-style shaded eukaryotic cell with translucent teal cytoplasm, violet-pink nucleus & organelles.

    Set `activated=True` for the dendritic/spiky perturbed-state variant matching P02 Fig 3's left cell
    while preserving 100% identical cytoplasm/nucleus color harmony!
    """
    s = float(r) / 20.0
    if activated:
        outer_d = (
            "M -17,-6 L -22,-10 L -15,-12 L -16,-19 L -9,-15 L -4,-22 L 1,-16 L 9,-21 L 10,-14 "
            "L 18,-16 L 15,-8 L 22,-4 L 16,2 L 21,9 L 13,11 L 14,18 L 6,15 L 1,22 L -4,15 "
            "L -12,19 L -12,12 L -20,12 L -16,5 L -22,0 Z"
        )
    else:
        outer_d = "M -18,-3 C -19,-14 -8,-20 4,-18 C 15,-16 21,-6 18,6 C 15,17 4,21 -8,18 C -17,15 -20,6 -18,-3 Z"
    return (
        f'<g class="dq-detailed-cell" transform="translate({cx:.1f},{cy:.1f}) scale({s:.3f})">'
        f'<path d="{outer_d}" fill="#65B8D2" fill-opacity="0.78" stroke="#226B8A" stroke-width="1.5" stroke-linejoin="round"/>'
        f'<path d="M -13,-2 C -13,-10 -5,-14 3,-13 C 10,-11 15,-4 13,4 C 11,11 3,15 -5,13 C -11,10 -14,4 -13,-2 Z" '
        f'fill="#B5E3EE" fill-opacity="0.62"/>'
        f'<ellipse cx="-1.5" cy="1" rx="8.0" ry="7.2" fill="#D289A4" stroke="#9B4D6B" stroke-width="1.1"/>'
        f'<circle cx="-3.0" cy="0" r="3.1" fill="#8C3B5B" opacity="0.85"/>'
        f'<ellipse cx="8.5" cy="-6" rx="3.2" ry="1.6" transform="rotate(-25 8.5 -6)" fill="#4D9482" opacity="0.85"/>'
        f'<ellipse cx="6.5" cy="8.5" rx="3.0" ry="1.5" transform="rotate(30 6.5 8.5)" fill="#4D9482" opacity="0.85"/>'
        f'<circle cx="-9.5" cy="-8.5" r="1.3" fill="#2A7B9B" opacity="0.75"/>'
        f"</g>"
    )


def tissue_acinus_svg(cx: float, cy: float, scale: float = 1.0) -> str:
    """Packed multi-cell epithelial tissue rosette icon (P02 Fig 4 Tissue FM)."""
    s = float(scale)
    out = [f'<g class="dq-tissue-acinus" transform="translate({cx:.1f},{cy:.1f}) scale({s:.3f})">']
    for k in range(6):
        ang = k * (math.pi / 3.0) + 0.25
        ox, oy = 14.5 * math.cos(ang), 14.5 * math.sin(ang)
        out.append(detailed_cell_svg(ox, oy, r=10.2))
    out.append(detailed_cell_svg(0.0, 0.0, r=9.5))
    out.append("</g>")
    return "".join(out)


def organ_heart_svg(cx: float, cy: float, scale: float = 1.0) -> str:
    """Anatomically proportioned shaded mammalian heart with aortic arch, vena cava & pulmonary trunk (P02 Fig 4)."""
    s = float(scale)
    return (
        f'<g class="dq-organ-heart" transform="translate({cx:.1f},{cy:.1f}) scale({s:.3f})">'
        # Superior vena cava (left-rear venous vessel in muted slate-mauve)
        f'<path d="M -11,-8 L -11,-23 C -11,-25 -5,-25 -5,-23 L -5,-8 Z" fill="#9E5E6A" stroke="#6E3540" stroke-width="1.1"/>'
        # Aortic arch + 3 brachiocephalic/carotid/subclavian stumps
        f'<path d="M -4,-22 L -4,-28 M 0,-23 L 0,-29 M 4,-22 L 4,-27" stroke="#A84A52" stroke-width="2.1" stroke-linecap="round"/>'
        f'<path d="M -5,-9 C -5,-22 1,-25 6,-21 C 10,-18 11,-11 10,-5 L 4,-5 C 5,-11 3,-16 -1,-15 L -1,-8 Z" '
        f'fill="#B85A60" stroke="#7A3238" stroke-width="1.1" stroke-linejoin="round"/>'
        # Right atrium + muscular ventricular body (tilted anatomical apex down-right!)
        f'<path d="M -14,-5 C -16,-11 -10,-14 -4,-11 C 4,-12 13,-7 15,2 C 17,12 13,22 4,25 C -4,24 -11,15 -14,4 C -15,0 -15,-2 -14,-5 Z" '
        f'fill="#CE7A7C" stroke="#853B41" stroke-width="1.25" stroke-linejoin="round"/>'
        # Deep shadow chamber (right atrium / left margin volumetric depth)
        f'<path d="M -13,-4 C -14,4 -10,14 -3,21 C -6,12 -7,4 -5,-4 C -7,-9 -12,-9 -13,-4 Z" fill="#A64E54" opacity="0.62"/>'
        # Specular light highlight on anterior left ventricle
        f'<path d="M 3,-3 C 9,0 12,8 9,17 C 7,19 4,20 2,18 C 5,11 5,3 3,-3 Z" fill="#E6A6A8" opacity="0.58"/>'
        # Pulmonary artery trunk emerging obliquely across base
        f'<path d="M -2,-4 C 1,-11 7,-13 14,-11 L 13,-6 C 8,-7 4,-5 2,0 Z" fill="#8C5161" stroke="#633240" stroke-width="1.0" stroke-linejoin="round"/>'
        # Subtle anterior interventricular coronary sulcus
        f'<path d="M -2,-1 C 0,6 2,13 5,20 M 0,7 C -4,10 -6,12 -8,14" fill="none" stroke="#8F3B42" stroke-width="1.0" stroke-linecap="round" opacity="0.72"/>'
        f"</g>"
    )


def organism_silhouette_svg(cx: float, cy: float, scale: float = 1.0) -> str:
    """Anatomically contoured shaded human silhouette with natural proportions & shading (P02 Fig 4)."""
    s = float(scale)
    return (
        f'<g class="dq-organism-silhouette" transform="translate({cx:.1f},{cy:.1f}) scale({s:.3f})">'
        # Sculpted head & jawline + neck
        f'<path d="M -4.2,-42 C -4.6,-46 -2.6,-49 0,-49 C 2.6,-49 4.6,-46 4.2,-42 C 4.0,-38.5 2.4,-36.2 0,-36.0 C -2.4,-36.2 -4.0,-38.5 -4.2,-42 Z" '
        f'fill="#DDD4C8" stroke="#786F63" stroke-width="0.95"/>'
        # Continuous anatomical torso, shoulders, tapered arms, hips, thighs, knees, calves & feet
        f'<path d="M -2.6,-36.4 L -2.8,-32.5 C -6.5,-31.4 -11.4,-29.6 -12.6,-26.4 C -14.2,-20.2 -15.6,-11.0 -16.8,-1.5 '
        f'C -17.2,1.6 -17.6,4.8 -16.2,6.2 C -15.0,6.6 -13.8,4.6 -13.5,1.8 C -12.4,-6.5 -10.8,-14.5 -9.4,-20.5 '
        f'L -8.6,-12.0 C -8.4,-7.0 -7.6,-3.2 -8.4,1.2 C -9.4,7.5 -9.0,16.5 -7.4,24.8 C -6.6,30.2 -6.2,37.0 -6.4,43.5 '
        f'C -7.2,45.2 -8.8,46.0 -8.4,47.0 C -7.0,47.6 -4.0,47.2 -3.4,45.5 C -3.0,39.5 -2.4,32.0 -1.8,24.5 '
        f'C -1.2,17.0 -0.6,9.5 0,7.2 C 0.6,9.5 1.2,17.0 1.8,24.5 C 2.4,32.0 3.0,39.5 3.4,45.5 '
        f'C 4.0,47.2 7.0,47.6 8.4,47.0 C 8.8,46.0 7.2,45.2 6.4,43.5 C 6.2,37.0 6.6,30.2 7.4,24.8 '
        f'C 9.0,16.5 9.4,7.5 8.4,1.2 C 7.6,-3.2 8.4,-7.0 8.6,-12.0 L 9.4,-20.5 '
        f'C 10.8,-14.5 12.4,-6.5 13.5,1.8 C 13.8,4.6 15.0,6.6 16.2,6.2 C 17.6,4.8 17.2,1.6 16.8,-1.5 '
        f'C 15.6,-11.0 14.2,-20.2 12.6,-26.4 C 11.4,-29.6 6.5,-31.4 2.8,-32.5 L 2.6,-36.4 Z" '
        f'fill="#DDD4C8" stroke="#786F63" stroke-width="0.95" stroke-linejoin="round"/>'
        # Subtle volumetric anatomical contour shading (pectorals, linea alba, quadriceps, knees)
        f'<path d="M -6.8,-25.0 Q -3.2,-22.2 0,-24.2 Q 3.2,-22.2 6.8,-25.0" fill="none" stroke="#9D9285" stroke-width="0.75" opacity="0.72"/>'
        f'<path d="M 0,-23.5 L 0,-4.0 M -5.6,15.0 Q -4.6,23.0 -4.8,31.0 M 5.6,15.0 Q 4.6,23.0 4.8,31.0" '
        f'fill="none" stroke="#A69C8E" stroke-width="0.7" opacity="0.65"/>'
        f'<path d="M -7.6,-24.5 C -8.2,-14.0 -7.2,-6.0 -6.4,2.0 L -3.0,2.0 C -3.4,-8.0 -3.6,-16.0 -3.2,-24.5 Z" fill="#EFEAE2" opacity="0.45"/>'
        f"</g>"
    )


# =============================================================================
# 2. 3D Computational, Multiscale & Agentic Architecture Primitives
# =============================================================================
def shaded_3d_manifold_svg(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    grad_id: str = "dq_manifold_grad",
    n_u: int = 18,
    n_v: int = 12,
    observed_path: Sequence[tuple[float, float]] = ((0.18, 0.56), (0.50, 0.64), (0.82, 0.42)),
    predicted_path: Sequence[tuple[float, float]] = (),
    alt_path: Sequence[tuple[float, float]] = (),
    obs_label: str = "",
    pred_label: str = "Cellular manifold M",
) -> tuple[str, str]:
    """Return `(defs_xml, body_svg)` for a Cell Press P02 Fig 3 sculpted 3D latent cellular manifold M.

    Renders deep volumetric Waddington peak-and-valley lighting (emerald crest + deep indigo-cobalt
    peak + shaded valley trough + 3D front rim thickness) with directional trajectory arrowheads.
    """
    gid_base = _esc(grad_id)
    defs = (
        f'{arrow_marker_def(f"{gid_base}_arr_blk", "#182230", 0.85)}\n'
        f'{arrow_marker_def(f"{gid_base}_arr_blu", "#1D4ED8", 0.80)}\n'
        f'{arrow_marker_def(f"{gid_base}_arr_red", "#C85A53", 0.80)}\n'
        f'<linearGradient id="{gid_base}_base" x1="5%" y1="15%" x2="95%" y2="85%">'
        f'<stop offset="0%" stop-color="#87B9C0"/>'
        f'<stop offset="35%" stop-color="#5B8EA3"/>'
        f'<stop offset="70%" stop-color="#486CA8"/>'
        f'<stop offset="100%" stop-color="#314B86"/>'
        f"</linearGradient>\n"
        f'<linearGradient id="{gid_base}_lip" x1="0%" y1="0%" x2="100%" y2="0%">'
        f'<stop offset="0%" stop-color="#769BA8"/>'
        f'<stop offset="50%" stop-color="#557596"/>'
        f'<stop offset="100%" stop-color="#2D4273"/>'
        f"</linearGradient>\n"
        f'<radialGradient id="{gid_base}_peak1" cx="42%" cy="32%" r="54%">'
        f'<stop offset="0%" stop-color="#8CE0B3" stop-opacity="0.98"/>'
        f'<stop offset="42%" stop-color="#5AA88E" stop-opacity="0.88"/>'
        f'<stop offset="100%" stop-color="#417B78" stop-opacity="0.0"/>'
        f"</radialGradient>\n"
        f'<radialGradient id="{gid_base}_peak2" cx="46%" cy="30%" r="54%">'
        f'<stop offset="0%" stop-color="#6B8ED6" stop-opacity="0.96"/>'
        f'<stop offset="48%" stop-color="#3E5DA2" stop-opacity="0.88"/>'
        f'<stop offset="100%" stop-color="#263B70" stop-opacity="0.0"/>'
        f"</radialGradient>\n"
        f'<radialGradient id="{gid_base}_trough" cx="50%" cy="55%" r="48%">'
        f'<stop offset="0%" stop-color="#1E3554" stop-opacity="0.46"/>'
        f'<stop offset="100%" stop-color="#1E3554" stop-opacity="0.0"/>'
        f"</radialGradient>"
    )

    def _pt(fx: float, fy: float) -> tuple[float, float]:
        return (x + fx * w, y + fy * h)

    # 3D thickness front rim + soft ground shadow + sculpted double-peak Waddington silhouette
    p_shadow = (
        f"M {x+0.03*w:.1f},{y+0.64*h:.1f} "
        f"C {x+0.20*w:.1f},{y+0.92*h:.1f} {x+0.78*w:.1f},{y+0.94*h:.1f} {x+0.96*w:.1f},{y+0.66*h:.1f} "
        f"C {x+0.88*w:.1f},{y+0.44*h:.1f} {x+0.14*w:.1f},{y+0.44*h:.1f} {x+0.03*w:.1f},{y+0.64*h:.1f} Z"
    )
    p_lip = (
        f"M {x+0.04*w:.1f},{y+0.57*h:.1f} "
        f"C {x+0.12*w:.1f},{y+0.75*h:.1f} {x+0.36*w:.1f},{y+0.89*h:.1f} {x+0.58*w:.1f},{y+0.88*h:.1f} "
        f"C {x+0.78*w:.1f},{y+0.86*h:.1f} {x+0.94*w:.1f},{y+0.73*h:.1f} {x+0.96*w:.1f},{y+0.60*h:.1f} "
        f"L {x+0.95*w:.1f},{y+0.54*h:.1f} "
        f"C {x+0.88*w:.1f},{y+0.70*h:.1f} {x+0.68*w:.1f},{y+0.80*h:.1f} {x+0.48*w:.1f},{y+0.81*h:.1f} "
        f"C {x+0.26*w:.1f},{y+0.80*h:.1f} {x+0.10*w:.1f},{y+0.68*h:.1f} {x+0.04*w:.1f},{y+0.54*h:.1f} Z"
    )
    p_surf = (
        f"M {x+0.04*w:.1f},{y+0.54*h:.1f} "
        f"C {x+0.14*w:.1f},{y+0.40*h:.1f} {x+0.26*w:.1f},{y+0.12*h:.1f} {x+0.40*w:.1f},{y+0.14*h:.1f} "
        f"C {x+0.50*w:.1f},{y+0.16*h:.1f} {x+0.56*w:.1f},{y+0.44*h:.1f} {x+0.67*w:.1f},{y+0.34*h:.1f} "
        f"C {x+0.76*w:.1f},{y+0.14*h:.1f} {x+0.86*w:.1f},{y+0.20*h:.1f} {x+0.95*w:.1f},{y+0.54*h:.1f} "
        f"C {x+0.92*w:.1f},{y+0.70*h:.1f} {x+0.74*w:.1f},{y+0.81*h:.1f} {x+0.52*w:.1f},{y+0.82*h:.1f} "
        f"C {x+0.28*w:.1f},{y+0.82*h:.1f} {x+0.10*w:.1f},{y+0.68*h:.1f} {x+0.04*w:.1f},{y+0.54*h:.1f} Z"
    )

    out = [
        '<g class="dq-3d-manifold">',
        f'<path d="{p_shadow}" fill="#94A3B8" fill-opacity="0.28" data-danqing-role="decorative-halo"/>',
        f'<path d="{p_lip}" fill="url(#{gid_base}_lip)" data-danqing-role="container"/>',
        f'<path d="{p_surf}" fill="url(#{gid_base}_base)" stroke="#3B5B78" stroke-width="0.95" data-danqing-role="container"/>',
        # Deep sculpted mountain highlights + valley shadow
        f'<ellipse cx="{x+0.37*w:.1f}" cy="{y+0.34*h:.1f}" rx="{0.23*w:.1f}" ry="{0.22*h:.1f}" fill="url(#{gid_base}_peak1)" data-danqing-role="decorative-halo"/>',
        f'<ellipse cx="{x+0.78*w:.1f}" cy="{y+0.44*h:.1f}" rx="{0.21*w:.1f}" ry="{0.25*h:.1f}" fill="url(#{gid_base}_peak2)" data-danqing-role="decorative-halo"/>',
        f'<ellipse cx="{x+0.54*w:.1f}" cy="{y+0.64*h:.1f}" rx="{0.22*w:.1f}" ry="{0.15*h:.1f}" fill="url(#{gid_base}_trough)" data-danqing-role="decorative-halo"/>',
        # Delicate sculptural contour highlights along the twin ridges
        f'<path d="M {x+0.12*w:.1f},{y+0.56*h:.1f} C {x+0.26*w:.1f},{y+0.34*h:.1f} {x+0.42*w:.1f},{y+0.32*h:.1f} {x+0.56*w:.1f},{y+0.56*h:.1f} C {x+0.66*w:.1f},{y+0.70*h:.1f} {x+0.78*w:.1f},{y+0.42*h:.1f} {x+0.91*w:.1f},{y+0.52*h:.1f}" fill="none" stroke="#FFFFFF" stroke-opacity="0.34" stroke-width="0.9" data-danqing-role="decorative-halo"/>',
        f'<path d="M {x+0.18*w:.1f},{y+0.67*h:.1f} C {x+0.38*w:.1f},{y+0.54*h:.1f} {x+0.56*w:.1f},{y+0.74*h:.1f} {x+0.88*w:.1f},{y+0.64*h:.1f}" fill="none" stroke="#FFFFFF" stroke-opacity="0.26" stroke-width="0.8" data-danqing-role="decorative-halo"/>',
    ]

    def _draw_curve(uv_pts: Sequence[tuple[float, float]], color: str, arr_id: str, dash: str = "", sw: float = 1.9) -> None:
        if len(uv_pts) < 2:
            return
        xy = [_pt(0.10 + 0.80 * u, 0.22 + 0.56 * v) for u, v in uv_pts]
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        # Draw curved directed segment between consecutive nodes WITH explicit directional arrowheads!
        for i in range(len(xy) - 1):
            p0, p1 = xy[i], xy[i + 1]
            mx_c = 0.5 * (p0[0] + p1[0])
            my_c = 0.5 * (p0[1] + p1[1]) + (10.0 if i % 2 == 0 else -8.0)
            # Pull end point 5 px back from circle radius so arrowhead touches circle cleanly!
            vx, vy = p1[0] - mx_c, p1[1] - my_c
            ln = max(math.hypot(vx, vy), 1e-6)
            ex, ey = p1[0] - (vx / ln) * 5.2, p1[1] - (vy / ln) * 5.2
            out.append(
                f'<path d="M {p0[0]:.1f},{p0[1]:.1f} Q {mx_c:.1f},{my_c:.1f} {ex:.1f},{ey:.1f}" '
                f'fill="none" stroke="{color}" stroke-width="{sw:.1f}"{d_attr} '
                f'marker-end="url(#{arr_id})" stroke-linecap="round"/>'
            )
        for idx, (px, py) in enumerate(xy):
            rr = 4.2 if idx in (0, len(xy) - 1) else 3.6
            out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rr:.1f}" fill="{color}" stroke="#FFFFFF" stroke-width="1.15"/>')

    _draw_curve(observed_path, "#182230", f"{gid_base}_arr_blk", dash="", sw=1.9)
    if predicted_path:
        _draw_curve(predicted_path, "#1D4ED8", f"{gid_base}_arr_blu", dash="4 2.5", sw=1.7)
    if alt_path:
        _draw_curve(alt_path, "#C85A53", f"{gid_base}_arr_red", dash="4 2.5", sw=1.6)

    if obs_label:
        out.append(
            f'<text x="{x + 0.34*w:.1f}" y="{y + 0.98*h:.1f}" text-anchor="middle" '
            f'font-family="{FONT_CELL_SANS}" font-size="9.6" fill="#182230">{_esc(obs_label)}</text>'
        )
    if pred_label:
        out.append(
            f'<text x="{x + 0.96*w:.1f}" y="{y + 0.92*h:.1f}" text-anchor="end" '
            f'font-family="{FONT_CELL_SANS}" font-size="9.6" font-style="italic" fill="#1E3A5F">{_esc(pred_label)}</text>'
        )
    out.append("</g>")
    return defs, "\n".join(out)


def matryoshka_nested_shells_svg(
    cx: float,
    cy: float,
    shells: Sequence[Any],
) -> str:
    """Bottom-left-aligned ascending Matryoshka staircase with concrete biological bays (`P02 Fig 4`).

    Each outer layer expands rightward AND upward evenly to expose a generous balanced display bay
    whose title + biological specimen ascend diagonally to fill each shell (ZERO dead top voids!).
    """
    if not shells:
        return ""
    norm: list[dict[str, Any]] = []
    for item in shells:
        if isinstance(item, dict):
            norm.append(dict(item))
        else:
            lbl, rx, ry, fill, stroke = item
            norm.append({"label": str(lbl), "rx": float(rx), "ry": float(ry), "fill": str(fill), "stroke": str(stroke)})

    n = len(norm)
    outer_w = max((float(d.get("rx", 160.0)) * 2.0 for d in norm), default=360.0)
    outer_h = max((float(d.get("ry", 95.0)) * 2.0 for d in norm), default=210.0)
    x_left = cx - outer_w * 0.5
    y_bot = cy + outer_h * 0.5

    def _infer_icon(lbl: str, rank_inner_to_outer: int) -> str:
        low = lbl.lower()
        if any(k in low for k in ("mol", "gene", "dna", "rna", "protein", "seq")):
            return "molecule"
        if any(k in low for k in ("interact", "path", "net", "graph", "regul", "sign")):
            return "interactome"
        if any(k in low for k in ("tissue", "niche", "microenv", "tme", "spatial")):
            return "tissue"
        if any(k in low for k in ("organ", "liver", "heart", "brain", "lung", "tumor")):
            return "organ"
        if any(k in low for k in ("pheno", "organism", "patient", "cohort", "clin", "human")):
            return "organism"
        if any(k in low for k in ("cell", "state", "single")):
            return "cell"
        order_icons = ("molecule", "interactome", "cell", "tissue", "organ", "organism")
        return order_icons[min(rank_inner_to_outer, len(order_icons) - 1)]

    def _render_bay_icon(kind: str, bx: float, by: float, bay_w: float, bay_h: float) -> str:
        sc = min(1.55, max(0.75, min(bay_w / 52.0, bay_h / 68.0)))
        if kind == "molecule":
            if bay_w >= 130:
                return (
                    f'<text x="{bx - bay_w * 0.31:.1f}" y="{by - 34:.1f}" text-anchor="middle" font-family="{FONT_CELL_SANS}" font-size="8.6" font-weight="600" fill="#1E293B">Small</text>'
                    f'<text x="{bx - bay_w * 0.31:.1f}" y="{by - 23.5:.1f}" text-anchor="middle" font-family="{FONT_CELL_SANS}" font-size="8.6" font-weight="600" fill="#1E293B">molecule</text>'
                    f'<text x="{bx:.1f}" y="{by - 26:.1f}" text-anchor="middle" font-family="{FONT_CELL_SANS}" font-size="8.6" font-weight="600" fill="#1E293B">DNA</text>'
                    f'<text x="{bx + bay_w * 0.31:.1f}" y="{by - 26:.1f}" text-anchor="middle" font-family="{FONT_CELL_SANS}" font-size="8.6" font-weight="600" fill="#1E293B">Protein</text>'
                    + small_molecule_svg(bx - bay_w * 0.31, by + 6, scale=sc * 0.92)
                    + dna_helix_svg(bx, by + 6, scale=sc * 0.95)
                    + protein_ribbon_svg(bx + bay_w * 0.31, by + 6, scale=sc * 0.96)
                )
            return small_molecule_svg(bx - 16 * sc, by, scale=sc * 0.88) + dna_helix_svg(bx + 16 * sc, by, scale=sc * 0.88)
        if kind == "interactome":
            return interactome_graph_svg(bx, by, scale=min(1.22, bay_w / 62.0))
        if kind == "cell":
            return detailed_cell_svg(bx, by, r=min(28.0, bay_w * 0.28))
        if kind == "tissue":
            return tissue_acinus_svg(bx, by, scale=min(1.24, bay_w / 72.0))
        if kind == "organ":
            return organ_heart_svg(bx, by, scale=min(1.55, bay_w / 56.0, bay_h / 66.0))
        return organism_silhouette_svg(bx, by, scale=min(1.55, bay_h / 106.0))

    # Balanced horizontal bay widths (inner Molecule FM = 26% width; ALL outer right bays get generous equal width!)
    pad_step = 6.0
    inner_w_frac = 0.26 if n >= 5 else (0.32 if n == 4 else (0.42 if n == 3 else 0.54))
    inner_h_frac = 0.42 if n >= 5 else (0.50 if n == 4 else 0.64)
    bay_span_w = outer_w * (1.0 - inner_w_frac)
    bay_w_each = bay_span_w / max(1, n - 1) if n > 1 else outer_w
    top_step_h = (outer_h * (1.0 - inner_h_frac)) / max(1, n - 1) if n > 1 else 0.0

    # Precompute rects from outermost (idx=0) to innermost (idx=n-1)
    rects: list[tuple[float, float, float, float]] = []
    for idx in range(n):
        inv = (n - 1) - idx  # 0 for innermost, n-1 for outermost
        rx0 = x_left + idx * pad_step
        rx_right = (x_left + outer_w) - idx * bay_w_each
        rw = max(58.0, rx_right - rx0)
        rh = (outer_h * inner_h_frac) + inv * top_step_h - idx * (pad_step * 0.75)
        if idx == 0:
            rh = outer_h
        ry0 = (y_bot - idx * pad_step) - rh
        rects.append((rx0, ry0, rw, max(54.0, rh)))

    out = ['<g class="dq-matryoshka-shells">']
    for idx, d in enumerate(norm):
        rx0, ry0, rw, rh = rects[idx]
        fill = str(d.get("fill") or "#F0F6FC")
        stroke = str(d.get("stroke") or "#89B4DC")
        out.append(
            f'<rect x="{rx0:.1f}" y="{ry0:.1f}" width="{rw:.1f}" height="{rh:.1f}" rx="8" '
            f'fill="{_esc(fill)}" stroke="{_esc(stroke)}" stroke-width="1.25" data-danqing-role="container"/>'
        )
        if idx == n - 1:
            bay_x0, bay_x1 = rx0 + 6.0, rx0 + rw - 6.0
        else:
            child_x0, _, child_w, _ = rects[idx + 1]
            bay_x0, bay_x1 = child_x0 + child_w + 4.0, rx0 + rw - 4.0
        bay_cx = 0.5 * (bay_x0 + bay_x1)
        bay_w = max(34.0, bay_x1 - bay_x0)
        icon_kind = str(d.get("icon") or _infer_icon(str(d.get("label", "")), (n - 1) - idx))
        lbl_fs = max(10.0, min(12.2, bay_w * 0.135))
        # ASCENDING DIAGONAL STAIRCASE RHYTHM: center each bay's title + icon inside its full shell height!
        if idx == n - 1:
            lbl_y = ry0 + 17.5
            spec_h = max(46.0, rh - 34.0)
            icon_cy = ry0 + 24.0 + spec_h * 0.56
        else:
            # Progressively climb up the full vertical span of each outer shell (eliminates top voids!)
            avail_top = ry0 + 18.0
            avail_bot = ry0 + rh - 14.0
            avail_h = max(56.0, avail_bot - avail_top)
            lbl_y = avail_top + avail_h * 0.18
            icon_cy = lbl_y + 12.0 + (avail_bot - (lbl_y + 12.0)) * 0.50
            spec_h = max(48.0, avail_bot - (lbl_y + 14.0))
        out.append(
            f'<text x="{bay_cx:.1f}" y="{lbl_y:.1f}" text-anchor="middle" font-family="{FONT_CELL_SANS}" '
            f'font-size="{lbl_fs:.1f}" font-weight="600" fill="#182230">{_esc(d.get("label", ""))}</text>'
        )
        out.append(_render_bay_icon(icon_kind, bay_cx, icon_cy, bay_w, spec_h))

    out.append("</g>")
    return "\n".join(out)


def telescopic_zoom_frustum_svg(
    src_box: tuple[float, float, float, float],
    dst_box: tuple[float, float, float, float],
    *,
    fill: str = "#CBD5E1",
    opacity: float = 0.28,
    stroke: str = "#94A3B8",
    direction: str = "horizontal",
) -> str:
    """Translucent perspective zoom frustum connecting two multiscale panels (`P19 Fig 1A`)."""
    sx, sy, sw, sh = src_box
    dx, dy, dw, dh = dst_box
    if direction == "vertical":
        pts = f"{sx:.1f},{sy+sh:.1f} {sx+sw:.1f},{sy+sh:.1f} {dx+dw:.1f},{dy:.1f} {dx:.1f},{dy:.1f}"
    else:
        pts = f"{sx+sw:.1f},{sy:.1f} {dx:.1f},{dy:.1f} {dx:.1f},{dy+dh:.1f} {sx+sw:.1f},{sy+sh:.1f}"
    return (
        f'<polygon class="dq-zoom-frustum" points="{pts}" fill="{_esc(fill)}" '
        f'fill-opacity="{opacity:.2f}" stroke="{_esc(stroke)}" stroke-width="0.9" '
        f'stroke-dasharray="3 2" data-danqing-role="decorative-halo"/>'
    )


def transformer_slab_stack_svg(
    cx: float,
    cy: float,
    *,
    heights: Sequence[float] = (176.0, 150.0),
    widths: Sequence[float] = (14.0, 11.0),
    colors: Sequence[str] = ("#3D7034", "#5D9855"),
    gap: float = 8.0,
    center_gap: float = 38.0,
    arrow_marker_id: str | None = None,
) -> str:
    """Symmetric vertical Transformer attention slab stack (`| | -> | |`, `P10 Fig 1C`)."""
    out = ['<g class="dq-transformer-slabs">']
    half_c = center_gap / 2.0
    cur_r = cx - half_c
    for h_i, w_i, c_i in zip(reversed(heights), reversed(widths), reversed(colors)):
        x0 = cur_r - w_i
        out.append(f'<rect x="{x0:.1f}" y="{cy - h_i/2:.1f}" width="{w_i:.1f}" height="{h_i:.1f}" rx="4" fill="{_esc(c_i)}"/>')
        cur_r = x0 - gap
    cur_l = cx + half_c
    for h_i, w_i, c_i in zip(reversed(heights), reversed(widths), reversed(colors)):
        out.append(f'<rect x="{cur_l:.1f}" y="{cy - h_i/2:.1f}" width="{w_i:.1f}" height="{h_i:.1f}" rx="4" fill="{_esc(c_i)}"/>')
        cur_l += w_i + gap
    m_attr = f' marker-end="url(#{_esc(arrow_marker_id)})"' if arrow_marker_id else ""
    out.append(f'<line x1="{cx - half_c + 7:.1f}" y1="{cy:.1f}" x2="{cx + half_c - 7:.1f}" y2="{cy:.1f}" stroke="#354D00" stroke-width="2.0"{m_attr}/>')
    out.append("</g>")
    return "\n".join(out)


def robot_agent_node_svg(
    cx: float,
    cy: float,
    *,
    r: float = 16.0,
    accent: str = "#3A86C8",
    fill: str = "#F2F8FD",
    label: str = "",
    role: str = "supervisor",
) -> str:
    """Sleek minimalist Cell Press P20 Fig 2A visor-capsule AI agent icon (zero cartoon mouth!).

    Supervisor carries a delicate top pointer chevron + cobalt accent; Worker uses neutral technical slate.
    """
    is_sup = str(role).lower() != "worker"
    stroke_c = accent if is_sup else "#8A94A0"
    fill_c = fill if is_sup else "#F8FAFC"
    bw, bh = r * 1.65, r * 1.08
    ear_w, ear_h = r * 0.22, bh * 0.42
    eye_rx, eye_ry = r * 0.12, r * 0.23
    out = [
        '<g class="dq-robot-agent">',
        # Delicate side ear-tabs (P20 Fig 2A capsule chassis)
        f'<rect x="{cx - bw/2 - ear_w:.1f}" y="{cy - ear_h/2:.1f}" width="{ear_w + 1.0:.1f}" height="{ear_h:.1f}" rx="2.0" fill="{_esc(fill_c)}" stroke="{_esc(stroke_c)}" stroke-width="1.2"/>',
        f'<rect x="{cx + bw/2 - 1.0:.1f}" y="{cy - ear_h/2:.1f}" width="{ear_w + 1.0:.1f}" height="{ear_h:.1f}" rx="2.0" fill="{_esc(fill_c)}" stroke="{_esc(stroke_c)}" stroke-width="1.2"/>',
        # Rounded visor-capsule head
        f'<rect x="{cx - bw/2:.1f}" y="{cy - bh/2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="{bh*0.42:.1f}" fill="{_esc(fill_c)}" stroke="{_esc(stroke_c)}" stroke-width="1.45"/>',
        # Crisp twin vertical oval eyes (clean geometric, ZERO silly mouth!)
        f'<ellipse cx="{cx - bw*0.18:.1f}" cy="{cy:.1f}" rx="{eye_rx:.1f}" ry="{eye_ry:.1f}" fill="none" stroke="{_esc(stroke_c)}" stroke-width="1.35"/>',
        f'<ellipse cx="{cx + bw*0.18:.1f}" cy="{cy:.1f}" rx="{eye_rx:.1f}" ry="{eye_ry:.1f}" fill="none" stroke="{_esc(stroke_c)}" stroke-width="1.35"/>',
    ]
    if is_sup:
        # Subtle supervisor crown triangle above capsule (P20 Fig 2A Supervisor badge)
        ty = cy - bh / 2.0 - r * 0.22
        out.append(
            f'<polygon points="{cx:.1f},{ty:.1f} {cx - r*0.24:.1f},{ty - r*0.32:.1f} {cx + r*0.24:.1f},{ty - r*0.32:.1f}" '
            f'fill="none" stroke="{_esc(stroke_c)}" stroke-width="1.2" stroke-linejoin="round"/>'
        )
    if label:
        out.append(
            f'<text x="{cx:.1f}" y="{cy + bh/2 + 14.5:.1f}" text-anchor="middle" '
            f'font-family="{FONT_CELL_SANS}" font-size="11.0" font-weight="{"600" if is_sup else "500"}" fill="#182230">{_esc(label)}</text>'
        )
    out.append("</g>")
    return "\n".join(out)


def runtime_scaled_dag_svg(
    x: float,
    y: float,
    w: float,
    stages: Sequence[dict[str, Any]],
    *,
    h: float = 220.0,
    row_h: float = 28.0,
    row_gap: float = 10.0,
    title: str = "",
) -> str:
    """True latency-scaled hierarchical circle-node DAG (`P20 scBaseCount Fig 2D`, node area ~ duration_sec).

    Each node dict supports:
      `{"name": str, "duration_sec": float, "tier": int (0=workflow, 1=agent, 2=subagent, 3=tool),
        "category": "workflow"|"agent"|"fetch"|"entrez"|"other", "parent": str | None, "color": str | None}`
    (Fully backward-compatible with legacy flat lists containing `name`, `duration_sec`, `color`.)
    """
    if not stages:
        return ""
    cat_colors = {
        "workflow": "#1F77B4",
        "agent": "#6BAED6",
        "fetch": "#C6DBEF",
        "entrez": "#74C476",
        "other": "#F4D03F",
    }
    norm_nodes: list[dict[str, Any]] = []
    has_explicit_tier = any("tier" in s or "parent" in s for s in stages)
    for idx, st in enumerate(stages):
        dur = max(0.2, float(st.get("duration_sec", 1.0)))
        if has_explicit_tier:
            tier = int(st.get("tier", 0 if idx == 0 else (1 if idx <= 3 else 2)))
        else:
            # Auto-infer 3-tier workflow -> agents -> tools hierarchy by duration/order
            tier = 0 if idx == 0 else (1 if idx <= max(2, len(stages) // 2) else 2)
        cat = str(st.get("category") or ("workflow" if tier == 0 else ("agent" if tier == 1 else ("entrez" if idx % 2 == 0 else "other")))).lower()
        col = str(st.get("color") or cat_colors.get(cat, "#6BAED6"))
        norm_nodes.append(
            {
                "id": str(st.get("id") or st.get("name") or f"n{idx}"),
                "name": str(st.get("name") or f"Node {idx+1}"),
                "duration_sec": dur,
                "tier": tier,
                "category": cat,
                "color": col,
                "parent": st.get("parent"),
            }
        )

    # Group by tier and assign clean horizontal coordinates + area-proportional radii
    tiers = sorted({nd["tier"] for nd in norm_nodes})
    tier_map: dict[int, list[dict[str, Any]]] = {t: [] for t in tiers}
    for nd in norm_nodes:
        tier_map[nd["tier"]].append(nd)

    max_dur = max(nd["duration_sec"] for nd in norm_nodes)
    r_max = min(19.0, max(12.0, h * 0.085))
    r_min = 4.2
    top_pad = 44.0 if title else 24.0
    bot_pad = 38.0
    usable_h = max(90.0, h - top_pad - bot_pad)
    tier_ys = {
        t: y + top_pad + (i / max(1, len(tiers) - 1)) * usable_h if len(tiers) > 1 else y + top_pad + usable_h * 0.5
        for i, t in enumerate(tiers)
    }

    pos_by_id: dict[str, tuple[float, float, float]] = {}
    for t in tiers:
        row_nodes = tier_map[t]
        m = len(row_nodes)
        pad_x = max(46.0, w * 0.075)
        span_x = max(40.0, w - 2.0 * pad_x)
        for k, nd in enumerate(row_nodes):
            nx = x + w * 0.44 if m == 1 else x + pad_x + (k / (m - 1)) * span_x
            ny = tier_ys[t]
            nr = r_min + (r_max - r_min) * math.sqrt(nd["duration_sec"] / max(max_dur, 1e-6))
            nd["cx"], nd["cy"], nd["r"] = nx, ny, nr
            pos_by_id[nd["id"]] = (nx, ny, nr)

    out = ['<g class="dq-runtime-dag">']
    if title:
        # Clean compact 2-line left header (P20 Fig 2D convention) so it NEVER touches the top root node!
        if "(" in title and ")" in title:
            t_main, t_rest = title.split("(", 1)
            out.append(
                f'<text x="{x + 8:.1f}" y="{y + 15:.1f}" font-family="{FONT_CELL_SANS}" '
                f'font-size="10.2" font-weight="600" fill="#182230">{_esc(t_main.strip())}</text>'
            )
            out.append(
                f'<text x="{x + 8:.1f}" y="{y + 28:.1f}" font-family="{FONT_CELL_SANS}" '
                f'font-size="8.8" fill="#475569">({_esc(t_rest.strip())}</text>'
            )
        else:
            out.append(
                f'<text x="{x + 8:.1f}" y="{y + 16:.1f}" font-family="{FONT_CELL_SANS}" '
                f'font-size="10.2" font-weight="600" fill="#182230">{_esc(title)}</text>'
            )

    # Draw delicate tree edges behind circles (#9AA5B1, 0.90 pt) and track parent vectors for collision-free labels!
    parent_vec: dict[str, tuple[float, float]] = {}
    for t_idx, t in enumerate(tiers):
        if t_idx == 0:
            continue
        prev_nodes = tier_map[tiers[t_idx - 1]]
        for k, nd in enumerate(tier_map[t]):
            p_key = nd.get("parent")
            if p_key and str(p_key) in pos_by_id:
                px, py, _ = pos_by_id[str(p_key)]
            else:
                p_nd = prev_nodes[min(len(prev_nodes) - 1, int(k * len(prev_nodes) / max(1, len(tier_map[t]))))]
                px, py = p_nd["cx"], p_nd["cy"]
            parent_vec[nd["id"]] = (nd["cx"] - px, nd["cy"] - py)
            out.append(
                f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{nd["cx"]:.1f}" y2="{nd["cy"]:.1f}" '
                f'stroke="#94A3B8" stroke-width="0.90" data-danqing-role="decorative-halo"/>'
            )

    # Draw area-scaled circle nodes + edge-aware non-colliding labels (NEVER inside incoming edge cone!)
    halo = 'stroke="#FFFFFF" stroke-width="3.2" paint-order="stroke" stroke-linejoin="round"'
    for t_idx, t in enumerate(tiers):
        for nd in tier_map[t]:
            nx, ny, nr = nd["cx"], nd["cy"], nd["r"]
            out.append(
                f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="{nr:.1f}" fill="{_esc(nd["color"])}" '
                f'stroke="#2D3748" stroke-width="0.75"/>'
            )
            dur_str = f"({nd['duration_sec']:.1f}s)" if nd["duration_sec"] >= 10 else f"({nd['duration_sec']:.2f}s)"
            if t_idx == 0:
                out.append(
                    f'<text x="{nx + nr + 8:.1f}" y="{ny - 10:.1f}" text-anchor="start" {halo} '
                    f'font-family="{FONT_CELL_SANS}" font-size="9.4" fill="#182230">{_esc(nd["name"])}</text>'
                )
                out.append(
                    f'<text x="{nx + nr + 8:.1f}" y="{ny + 3.5:.1f}" text-anchor="start" {halo} '
                    f'font-family="{FONT_CELL_SANS}" font-size="8.6" fill="#475569">{dur_str}</text>'
                )
            elif t_idx == len(tiers) - 1:
                out.append(
                    f'<text x="{nx:.1f}" y="{ny + nr + 13:.1f}" text-anchor="middle" {halo} '
                    f'font-family="{FONT_CELL_SANS}" font-size="8.6" fill="#182230">{_esc(nd["name"])}</text>'
                )
                out.append(
                    f'<text x="{nx:.1f}" y="{ny + nr + 27.0:.1f}" text-anchor="middle" {halo} '
                    f'font-family="{FONT_CELL_SANS}" font-size="8.2" fill="#475569">{dur_str}</text>'
                )
            else:
                # Edge-aware placement strictly OUTSIDE the incoming parent edge cone AND inside box margins!
                dx_in, _ = parent_vec.get(nd["id"], (0.0, 1.0))
                if (nx - x) < 115.0:
                    lx, ly1, ly2, anc = nx, ny - nr - 18.0, ny - nr - 5.5, "middle"
                elif ((x + w) - nx) < 115.0:
                    lx, ly1, ly2, anc = nx, ny - nr - 18.0, ny - nr - 5.5, "middle"
                elif dx_in < -12.0:
                    lx, ly1, ly2, anc = nx - nr - 7.0, ny - 3.5, ny + 9.0, "end"
                else:
                    lx, ly1, ly2, anc = nx + nr + 7.0, ny - 3.5, ny + 9.0, "start"
                out.append(
                    f'<text x="{lx:.1f}" y="{ly1:.1f}" text-anchor="{anc}" {halo} '
                    f'font-family="{FONT_CELL_SANS}" font-size="8.6" fill="#182230">{_esc(nd["name"])}</text>'
                )
                out.append(
                    f'<text x="{lx:.1f}" y="{ly2:.1f}" text-anchor="{anc}" {halo} '
                    f'font-family="{FONT_CELL_SANS}" font-size="8.0" fill="#475569">{dur_str}</text>'
                )

    out.append("</g>")
    return "\n".join(out)


def rollout_tree_kde_panel_svg(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    title: str = "Multi-step rollout & distribution drift",
) -> str:
    """Branching action-conditioned rollout tree paired with solid-vs-dashed bimodal KDE (`P19 Fig 4`)."""
    out = ['<g class="dq-rollout-kde">']
    out.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" '
        f'fill="#FAF6F0" stroke="#D6CEC2" stroke-width="1.1" data-danqing-role="container"/>'
    )
    out.append(
        f'<text x="{x+14:.1f}" y="{y+22:.1f}" font-family="{FONT_CELL_SANS}" font-size="13.0" '
        f'font-weight="600" fill="#111111">{_esc(title)}</text>'
    )
    # Left 55%: branching rollout tree (black observed root -> blue predicted branches)
    tx0, ty_mid = x + 28.0, y + h * 0.56
    t_span = w * 0.48
    n0 = (tx0, ty_mid)
    n1 = (tx0 + t_span * 0.34, ty_mid)
    n2a = (tx0 + t_span * 0.68, ty_mid - h * 0.18)
    n2b = (tx0 + t_span * 0.68, ty_mid + h * 0.16)
    n3a = (tx0 + t_span * 0.98, ty_mid - h * 0.24)
    n3b = (tx0 + t_span * 0.98, ty_mid - h * 0.08)
    n3c = (tx0 + t_span * 0.98, ty_mid + h * 0.12)
    n3d = (tx0 + t_span * 0.98, ty_mid + h * 0.26)
    out.append(f'<line x1="{n0[0]:.1f}" y1="{n0[1]:.1f}" x2="{n1[0]:.1f}" y2="{n1[1]:.1f}" stroke="#111111" stroke-width="2.4"/>')
    for a_p, b_p, col in [(n1, n2a, "#2563EB"), (n1, n2b, "#EA580C"), (n2a, n3a, "#2563EB"), (n2a, n3b, "#60A5FA"), (n2b, n3c, "#EA580C"), (n2b, n3d, "#F59E0B")]:
        out.append(f'<line x1="{a_p[0]:.1f}" y1="{a_p[1]:.1f}" x2="{b_p[0]:.1f}" y2="{b_p[1]:.1f}" stroke="{col}" stroke-width="1.8" stroke-dasharray="4 2"/>')
    for pt, col in [(n0, "#111111"), (n1, "#111111"), (n2a, "#2563EB"), (n2b, "#EA580C"), (n3a, "#2563EB"), (n3b, "#60A5FA"), (n3c, "#EA580C"), (n3d, "#F59E0B")]:
        out.append(f'<circle cx="{pt[0]:.1f}" cy="{pt[1]:.1f}" r="5.0" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')

    # Right 36%: bimodal KDE curves (solid observed vs dashed predicted drift)
    kx0 = x + w * 0.60
    kw = w * 0.34
    ky_base = y + h - 24.0
    kh = h * 0.56
    out.append(f'<path d="M {kx0:.1f},{ky_base - kh:.1f} L {kx0:.1f},{ky_base:.1f} L {kx0 + kw:.1f},{ky_base:.1f}" fill="none" stroke="#334155" stroke-width="1.1"/>')
    us = np.linspace(0.0, 1.0, 48)
    kde_obs = 0.78 * np.exp(-((us - 0.32) / 0.14) ** 2) + 0.52 * np.exp(-((us - 0.72) / 0.13) ** 2)
    kde_pred = 0.68 * np.exp(-((us - 0.38) / 0.16) ** 2) + 0.64 * np.exp(-((us - 0.78) / 0.15) ** 2)
    pts_obs = " ".join(f"{kx0 + u*kw:.1f},{ky_base - v*kh:.1f}" for u, v in zip(us, kde_obs))
    pts_pred = " ".join(f"{kx0 + u*kw:.1f},{ky_base - v*kh:.1f}" for u, v in zip(us, kde_pred))
    out.append(f'<polygon points="{kx0:.1f},{ky_base:.1f} {pts_obs} {kx0+kw:.1f},{ky_base:.1f}" fill="#111111" fill-opacity="0.10"/>')
    out.append(f'<polyline points="{pts_obs}" fill="none" stroke="#111111" stroke-width="1.8"/>')
    out.append(f'<polyline points="{pts_pred}" fill="none" stroke="#2563EB" stroke-width="1.8" stroke-dasharray="4 3"/>')
    out.append("</g>")
    return "\n".join(out)


# =============================================================================
# 3. Inline Scientific Micro-Plots & Pastel Stage Containers
# =============================================================================
def stage_chevron_ribbon_svg(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    chevron_dx: float = 46.0,
    grad_id: str = "dq_sage_ribbon",
    stops: tuple[str, str, str] = ("#D4E8D0", "#A6CF9F", "#D2E7CE"),
) -> tuple[str, str]:
    """Return `(defs_xml, path_svg)` for a sweeping forward-chevron stage ribbon (`P10 Fig 1B`)."""
    ym = 0.5 * (y0 + y1)
    defs = (
        f'<linearGradient id="{_esc(grad_id)}" x1="0%" y1="0%" x2="100%" y2="0%">'
        f'<stop offset="0%" stop-color="{stops[0]}"/>'
        f'<stop offset="52%" stop-color="{stops[1]}"/>'
        f'<stop offset="100%" stop-color="{stops[2]}"/>'
        f"</linearGradient>"
    )
    d = f"M {x0:.1f},{y0:.1f} L {x1:.1f},{y0:.1f} L {x1+chevron_dx:.1f},{ym:.1f} L {x1:.1f},{y1:.1f} L {x0:.1f},{y1:.1f} L {x0+chevron_dx:.1f},{ym:.1f} Z"
    return defs, f'<path class="dq-stage-chevron" d="{d}" fill="url(#{_esc(grad_id)})" data-danqing-role="container"/>'


def micro_umap_svg(x: float, y: float, w: float, h: float, *, seed: int = 42, title: str = "") -> str:
    """Lush inline 7-cluster micro-UMAP scatter thumbnail (`P10 Fig 1B`)."""
    rng = np.random.default_rng(int(seed))
    out = ['<g class="dq-micro-umap">']
    if title:
        out.append(f'<text x="{x+w/2:.1f}" y="{y-8:.1f}" text-anchor="middle" font-family="{FONT_CELL_SANS}" font-size="13.5" fill="#777777">{_esc(title)}</text>')
    out.append(f'<path d="M {x:.1f},{y:.1f} L {x:.1f},{y+h:.1f} L {x+w:.1f},{y+h:.1f}" fill="none" stroke="#777777" stroke-width="1.2"/>')
    centers = (
        (0.40, 0.25, "#2C6BB2", 52), (0.18, 0.45, "#289C7E", 42), (0.28, 0.69, "#E3267B", 38),
        (0.50, 0.67, "#F59E0B", 46), (0.72, 0.46, "#1F3A5F", 46), (0.69, 0.77, "#8B6BB8", 34),
        (0.64, 0.21, "#C45B43", 32),
    )
    for fx, fy, col, n in centers:
        xs = rng.normal(x + fx * w, w * 0.066, n)
        ys = rng.normal(y + fy * h, h * 0.062, n)
        for px, py in zip(xs, ys):
            if x + 3 < px < x + w - 3 and y + 3 < py < y + h - 3:
                out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.25" fill="{col}" opacity="0.86"/>')
    out.append("</g>")
    return "\n".join(out)


def micro_volcano_svg(x: float, y: float, w: float, h: float, *, seed: int = 42, title: str = "") -> str:
    """Inline volcano thumbnail with blue/red significance highlight boxes (`P10 Fig 1B`)."""
    rng = np.random.default_rng(int(seed) + 7)
    out = ['<g class="dq-micro-volcano">']
    if title:
        out.append(f'<text x="{x+w/2:.1f}" y="{y-8:.1f}" text-anchor="middle" font-family="{FONT_CELL_SANS}" font-size="13.5" fill="#777777">{_esc(title)}</text>')
    cut_y = y + h * 0.56
    l_x, r_x = x + w * 0.36, x + w * 0.60
    out.append(f'<rect x="{x+2:.1f}" y="{y:.1f}" width="{l_x-x-2:.1f}" height="{cut_y-y:.1f}" fill="#D5E7F4" opacity="0.85" data-danqing-role="container"/>')
    out.append(f'<rect x="{r_x:.1f}" y="{y:.1f}" width="{x+w-r_x-2:.1f}" height="{cut_y-y:.1f}" fill="#F4D8D5" opacity="0.85" data-danqing-role="container"/>')
    out.append(f'<path d="M {x:.1f},{y:.1f} L {x:.1f},{y+h:.1f} L {x+w:.1f},{y+h:.1f}" fill="none" stroke="#777777" stroke-width="1.2"/>')
    out.append(f'<line x1="{x:.1f}" y1="{cut_y:.1f}" x2="{x+w-2:.1f}" y2="{cut_y:.1f}" stroke="#888888" stroke-width="0.9" stroke-dasharray="3 2"/>')
    out.append(f'<line x1="{l_x:.1f}" y1="{y:.1f}" x2="{l_x:.1f}" y2="{y+h:.1f}" stroke="#888888" stroke-width="0.9" stroke-dasharray="3 2"/>')
    out.append(f'<line x1="{r_x:.1f}" y1="{y:.1f}" x2="{r_x:.1f}" y2="{y+h:.1f}" stroke="#888888" stroke-width="0.9" stroke-dasharray="3 2"/>')
    cx = x + w * 0.48
    for _ in range(150):
        vx = rng.normal(cx, w * 0.11)
        vy = y + h - 4.0 - abs(vx - cx) * rng.uniform(0.85, 2.2) - rng.uniform(0, h * 0.14)
        if x + 3 < vx < x + w - 3 and cut_y < vy < y + h - 2:
            out.append(f'<circle cx="{vx:.1f}" cy="{vy:.1f}" r="1.3" fill="#9A9FA6" opacity="0.86"/>')
    for _ in range(12):
        bx = rng.uniform(x + 6, l_x - 4)
        by = rng.uniform(y + 8, cut_y - 4)
        out.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="{rng.uniform(2.2, 3.1):.1f}" fill="#1E6B9B"/>')
    for _ in range(12):
        rx = rng.uniform(r_x + 4, x + w - 6)
        ry = rng.uniform(y + 8, cut_y - 4)
        out.append(f'<circle cx="{rx:.1f}" cy="{ry:.1f}" r="{rng.uniform(2.2, 3.1):.1f}" fill="#B92828"/>')
    out.append("</g>")
    return "\n".join(out)


def micro_heatmap_svg(x: float, y: float, w: float, h: float, *, n: int = 10, title: str = "") -> str:
    """Crisp inline clustered Viridis micro-heatmap (`P10 Fig 1B`)."""
    # Viridis 10-stop deterministic LUT (zero matplotlib import needed)
    viridis = (
        "#440154", "#482878", "#3E4989", "#31688E", "#26828E",
        "#1F9E89", "#35B779", "#6ECE58", "#B5DE2B", "#FDE725",
    )
    out = ['<g class="dq-micro-heatmap">']
    if title:
        out.append(f'<text x="{x+w/2:.1f}" y="{y-8:.1f}" text-anchor="middle" font-family="{FONT_CELL_SANS}" font-size="13.5" fill="#777777">{_esc(title)}</text>')
    cw, ch = w / n, h / n
    for r in range(n):
        for c in range(n):
            block = 0.85 if (r < n // 2 and c >= n // 2) or (r >= n // 2 and c < n // 2) else 0.25
            val = max(0.0, min(0.99, block + 0.18 * math.sin(r * 0.9 + c * 0.6) - 0.12 * abs(r - c) / n))
            col = viridis[int(val * len(viridis))]
            out.append(f'<rect x="{x+c*cw:.1f}" y="{y+r*ch:.1f}" width="{max(1.0, cw-0.8):.1f}" height="{max(1.0, ch-0.8):.1f}" fill="{col}"/>')
    out.append("</g>")
    return "\n".join(out)


# =============================================================================
# 4. Multimodal Deep-Learning Architecture Modules (P02 VCWM Fig 3 Full Plate)
# =============================================================================
def rna_strand_icon_svg(cx: float, cy: float, scale: float = 1.0) -> str:
    """Single-stranded RNA backbone with protruding nucleotide base ticks (P02 Fig 3)."""
    s = float(scale)
    return (
        f'<g class="dq-rna-strand" transform="translate({cx:.1f},{cy:.1f}) scale({s:.3f})">'
        f'<path d="M -12,11 C -8,3 -4,8 0,0 C 4,-8 8,-3 12,-11" fill="none" stroke="#475569" stroke-width="2.0" stroke-linecap="round"/>'
        f'<line x1="-10" y1="8" x2="-14" y2="5" stroke="#7B74B2" stroke-width="1.5" stroke-linecap="round"/>'
        f'<line x1="-6" y1="5" x2="-3" y2="9" stroke="#C85A53" stroke-width="1.5" stroke-linecap="round"/>'
        f'<line x1="-1" y1="2" x2="-5" y2="-2" stroke="#2A9D8F" stroke-width="1.5" stroke-linecap="round"/>'
        f'<line x1="3" y1="-4" x2="7" y2="-1" stroke="#E09F5A" stroke-width="1.5" stroke-linecap="round"/>'
        f'<line x1="7" y1="-7" x2="4" y2="-11" stroke="#7B74B2" stroke-width="1.5" stroke-linecap="round"/>'
        f'<line x1="11" y1="-9" x2="14" y2="-6" stroke="#C85A53" stroke-width="1.5" stroke-linecap="round"/>'
        f"</g>"
    )


def gnn_interactome_card_svg(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    title: str = "Interactome G\nGNN",
    perturbation: str | None = None,
) -> str:
    """Rounded card containing P02 Fig 3 multi-modality biological interactome GNN graph."""
    out = [
        '<g class="dq-gnn-card">',
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" '
        f'fill="#FFFFFF" stroke="#475569" stroke-width="1.1" data-danqing-role="container"/>',
    ]
    lines = [ln.strip() for ln in str(title).split("\n") if ln.strip()]
    ty = y + 20.0
    for idx_l, ln in enumerate(lines):
        fmt_ln = _esc(ln).replace(" G", ' <tspan font-style="italic">G</tspan>')
        fmt_ln = fmt_ln.replace(" a_t", ' <tspan font-style="italic">a</tspan><tspan dy="2.2" font-size="9.2">t</tspan>')
        out.append(
            f'<text x="{x + w/2:.1f}" y="{ty + idx_l * 16.5:.1f}" text-anchor="middle" '
            f'font-family="{FONT_CELL_SANS}" font-size="12.2" font-weight="600" fill="#182230">{fmt_ln}</text>'
        )

    gx0, gy0 = x + w * 0.14, y + (50.0 if len(lines) >= 2 else 34.0)
    gw, gh = w * 0.72, h - (gy0 - y) - 13.0
    bot_col = "#B91C1C" if perturbation in ("genetic", "chemical") else "#F4A31E"
    bot_str = "#7F1D1D" if perturbation in ("genetic", "chemical") else "#B4730A"
    nodes = [
        (0.24, 0.22, "circle", "#8DB450", "#557428"),
        (0.50, 0.14, "pill_v", "#B8E1F8", "#4A7FA8"),
        (0.82, 0.24, "circle", "#8DB450", "#557428"),
        (0.16, 0.56, "circle", "#7B74B2", "#4C4580"),
        (0.56, 0.52, "pill_d", "#B8E1F8", "#4A7FA8"),
        (0.88, 0.64, "pill_d", "#B8E1F8", "#4A7FA8"),
        (0.14, 0.84, "pill_d", "#B8E1F8", "#4A7FA8"),
        (0.46, 0.90, "circle", bot_col, bot_str),
    ]
    pts = [(gx0 + fx * gw, gy0 + fy * gh) for fx, fy, _, _, _ in nodes]
    edges = [
        (0, 1, False), (1, 2, False), (0, 3, False), (0, 4, False), (1, 4, False),
        (2, 4, False), (2, 5, False), (3, 4, False), (3, 6, False), (3, 7, False),
        (4, 5, False), (4, 7, False), (6, 7, False), (5, 7, perturbation == "chemical"),
    ]
    if perturbation == "chemical":
        edges.append((3, 5, True))
    for a, b, is_dash in edges:
        da = ' stroke-dasharray="3.5 2.5"' if is_dash else ""
        out.append(
            f'<line x1="{pts[a][0]:.1f}" y1="{pts[a][1]:.1f}" x2="{pts[b][0]:.1f}" y2="{pts[b][1]:.1f}" '
            f'stroke="#334155" stroke-width="1.05"{da}/>'
        )
    nr = min(8.2, max(5.5, min(gw, gh) * 0.088))
    for (px, py), (_, _, kind, fc, sc) in zip(pts, nodes):
        if kind == "circle":
            out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{nr:.1f}" fill="{fc}" stroke="{sc}" stroke-width="1.15"/>')
        elif kind == "pill_v":
            out.append(f'<rect x="{px - nr*0.65:.1f}" y="{py - nr*1.1:.1f}" width="{nr*1.3:.1f}" height="{nr*2.2:.1f}" rx="{nr*0.65:.1f}" fill="{fc}" stroke="{sc}" stroke-width="1.15" transform="rotate(-24 {px:.1f} {py:.1f})"/>')
        else:
            out.append(f'<rect x="{px - nr*0.65:.1f}" y="{py - nr*1.15:.1f}" width="{nr*1.3:.1f}" height="{nr*2.3:.1f}" rx="{nr*0.65:.1f}" fill="{fc}" stroke="{sc}" stroke-width="1.15" transform="rotate(-28 {px:.1f} {py:.1f})"/>')
    out.append("</g>")
    return "\n".join(out)


def transformer_bipartite_card_svg(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    title: str = "Transformer",
) -> str:
    """Rounded card with P02 Fig 3 4x4 color-coded fully-connected bipartite self-attention web."""
    out = [
        '<g class="dq-transformer-card">',
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" '
        f'fill="#FFFFFF" stroke="#475569" stroke-width="1.1" data-danqing-role="container"/>',
        f'<text x="{x + w/2:.1f}" y="{y + 21.0:.1f}" text-anchor="middle" '
        f'font-family="{FONT_CELL_SANS}" font-size="12.2" font-weight="600" fill="#182230">{_esc(title)}</text>',
    ]
    lx, rx = x + w * 0.25, x + w * 0.75
    y_top, y_bot = y + 40.0, y + h - 18.0
    ys = [y_top + i * ((y_bot - y_top) / 3.0) for i in range(4)]
    specs = [
        ("circle", "#8DB450", "#557428"),
        ("circle", "#7B74B2", "#4C4580"),
        ("circle", "#F4A31E", "#B4730A"),
        ("pill", "#B8E1F8", "#4A7FA8"),
    ]
    for y1 in ys:
        for y2 in ys:
            out.append(f'<line x1="{lx:.1f}" y1="{y1:.1f}" x2="{rx:.1f}" y2="{y2:.1f}" stroke="#334155" stroke-width="0.95" opacity="0.88"/>')
    nr = min(7.8, max(5.4, (y_bot - y_top) * 0.088))
    for col_x in (lx, rx):
        for py, (kind, fc, sc) in zip(ys, specs):
            if kind == "circle":
                out.append(f'<circle cx="{col_x:.1f}" cy="{py:.1f}" r="{nr:.1f}" fill="{fc}" stroke="{sc}" stroke-width="1.15"/>')
            else:
                out.append(f'<rect x="{col_x - nr*0.62:.1f}" y="{py - nr*1.12:.1f}" width="{nr*1.24:.1f}" height="{nr*2.24:.1f}" rx="{nr*0.62:.1f}" fill="{fc}" stroke="{sc}" stroke-width="1.15" transform="rotate(-26 {col_x:.1f} {py:.1f})"/>')
    out.append("</g>")
    return "\n".join(out)


def diffusion_flow_card_svg(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    title: str = "Conditional diffusion\nor flow matching",
    arrow_marker_id: str = "arr_blk",
) -> str:
    """Rounded card visualizing curved particle-flow vector field trajectories (P02 Fig 3 bottom center)."""
    out = [
        '<g class="dq-diffusion-flow">',
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" '
        f'fill="#FFFFFF" stroke="#475569" stroke-width="1.1" data-danqing-role="container"/>',
    ]
    lines = [ln.strip() for ln in str(title).split("\n") if ln.strip()]
    for idx_l, ln in enumerate(lines):
        out.append(
            f'<text x="{x + w/2:.1f}" y="{y + 21.0 + idx_l * 16.5:.1f}" text-anchor="middle" '
            f'font-family="{FONT_CELL_SANS}" font-size="12.2" font-weight="600" fill="#182230">{_esc(ln)}</text>'
        )
    fx0, fy0 = x + w * 0.12, y + 56.0
    fw, fh = w * 0.76, h - 68.0
    left_pts = [(0.05, 0.24), (0.14, 0.42), (0.04, 0.62), (0.16, 0.78)]
    right_pts = [(0.86, 0.14), (0.96, 0.36), (0.82, 0.56), (0.92, 0.88)]
    flows = [
        ((0.17, 0.28), (0.48, 0.24), (0.76, 0.17)),
        ((0.23, 0.43), (0.54, 0.34), (0.86, 0.36)),
        ((0.18, 0.58), (0.50, 0.52), (0.72, 0.56)),
        ((0.25, 0.76), (0.54, 0.66), (0.83, 0.83)),
    ]
    for p0, pm, p1 in flows:
        x0, y0 = fx0 + p0[0] * fw, fy0 + p0[1] * fh
        xm, ym = fx0 + pm[0] * fw, fy0 + pm[1] * fh
        x1, y1 = fx0 + p1[0] * fw, fy0 + p1[1] * fh
        out.append(
            f'<path d="M {x0:.1f},{y0:.1f} Q {xm:.1f},{ym:.1f} {x1:.1f},{y1:.1f}" '
            f'fill="none" stroke="#475569" stroke-width="1.1" marker-end="url(#{_esc(arrow_marker_id)})"/>'
        )
    nr = min(7.6, max(5.2, fh * 0.088))
    for px, py in left_pts + right_pts:
        out.append(
            f'<circle cx="{fx0 + px*fw:.1f}" cy="{fy0 + py*fh:.1f}" r="{nr:.1f}" '
            f'fill="#8A9199" stroke="#475569" stroke-width="1.0"/>'
        )
    out.append("</g>")
    return "\n".join(out)


def modality_trapezoid_bank_svg(
    x: float,
    y: float,
    h: float,
    *,
    direction: str = "encode",
) -> str:
    """5 biological observable modalities paired with sleek colored encoder/decoder trapezoids (P02 Fig 3)."""
    is_enc = str(direction).lower() == "encode"
    items = [
        ("Protein", "#8DB450", "#5E7F2C", "protein"),
        ("RNA", "#7B74B2", "#514A82", "rna"),
        ("Gene", "#F4A31E", "#B8740A", "gene"),
        ("Molecule", "#9FD5DA", "#5C9BA2", "molecule"),
        ("Morphology", "#82B8D9", "#3B7094", "cell"),
    ]
    out = ['<g class="dq-modality-bank">']
    icon_x = x + 36.0 if is_enc else x + 150.0
    trap_x = x + 94.0 if is_enc else x + 22.0
    trap_w = 68.0
    mod_hdr_sub = '<tspan font-style="italic">x</tspan><tspan dy="2.2" font-size="9.2">t</tspan>' if is_enc else '<tspan font-style="italic">x</tspan><tspan dy="2.2" font-size="9.2">t+1</tspan>'
    out.append(
        f'<text x="{icon_x:.1f}" y="{y + 16:.1f}" text-anchor="middle" font-family="{FONT_CELL_SANS}" font-size="11.8" font-weight="600" fill="#182230">Observable</text>'
        f'<text x="{icon_x:.1f}" y="{y + 32:.1f}" text-anchor="middle" font-family="{FONT_CELL_SANS}" font-size="11.8" font-weight="600" fill="#182230">modalities</text>'
        f'<text x="{icon_x:.1f}" y="{y + 48:.1f}" text-anchor="middle" font-family="{FONT_CELL_SANS}" font-size="11.5" fill="#182230">{mod_hdr_sub}</text>'
    )
    role_lbl = "encoders" if is_enc else "decoders"
    out.append(
        f'<text x="{trap_x + trap_w/2:.1f}" y="{y + 16:.1f}" text-anchor="middle" font-family="{FONT_CELL_SANS}" font-size="11.8" font-weight="600" fill="#182230">Modality</text>'
        f'<text x="{trap_x + trap_w/2:.1f}" y="{y + 32:.1f}" text-anchor="middle" font-family="{FONT_CELL_SANS}" font-size="11.8" font-weight="600" fill="#182230">specific</text>'
        f'<text x="{trap_x + trap_w/2:.1f}" y="{y + 48:.1f}" text-anchor="middle" font-family="{FONT_CELL_SANS}" font-size="11.8" font-weight="600" fill="#182230">{role_lbl}</text>'
    )

    y_start = y + 88.0
    y_end = y + h - 36.0
    step_y = (y_end - y_start) / 4.0
    for idx, (lbl, fc, sc, kind) in enumerate(items):
        cy = y_start + idx * step_y
        if kind == "protein":
            out.append(protein_ribbon_svg(icon_x, cy - 5, scale=1.02))
        elif kind == "rna":
            out.append(rna_strand_icon_svg(icon_x, cy - 5, scale=1.08))
        elif kind == "gene":
            out.append(dna_helix_svg(icon_x, cy - 5, scale=1.02))
        elif kind == "molecule":
            out.append(small_molecule_svg(icon_x, cy - 5, scale=1.05))
        else:
            out.append(detailed_cell_svg(icon_x, cy - 5, r=16.5))
        out.append(
            f'<text x="{icon_x:.1f}" y="{cy + 27:.1f}" text-anchor="middle" '
            f'font-family="{FONT_CELL_SANS}" font-size="11.4" fill="#182230">{_esc(lbl)}</text>'
        )
        h_wide, h_narrow = 21.0, 11.5
        hl, hr = (h_wide, h_narrow) if is_enc else (h_narrow, h_wide)
        pts = (
            f"{trap_x:.1f},{cy - hl:.1f} {trap_x + trap_w:.1f},{cy - hr:.1f} "
            f"{trap_x + trap_w:.1f},{cy + hr:.1f} {trap_x:.1f},{cy + hl:.1f}"
        )
        out.append(f'<polygon points="{pts}" fill="{fc}" stroke="{sc}" stroke-width="1.15" stroke-linejoin="round"/>')
    out.append("</g>")
    return "\n".join(out)
