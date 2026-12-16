"""4-Modality 180 mm Publication Plate Composer & Vector Schematic Primitives (`danqing.plate_composer`).

Unifies all 4 modalities of a Nature/Cell Figure 1 on a single physical millimeter grid via Typst:
1. Quantitative Data Panels (R ComplexHeatmap / ggplot2 / Print-Exact Python)
2. Programmatic Vector Diagrams (Euler/Venn, Multimodal Neural Architectures, Cross-Validation Pipelines)
3. BioRender-Style Biological Workflows (CC-0 Bioicons pure-vector SVGs + crisp Helvetica labels & arrows)
4. Gate G0 Evidence Shield Slots (real microscopy/CT assets or honest labeled schematic frames — zero fake scans)

License: Apache-2.0.
"""

from __future__ import annotations

from collections import deque
import base64
import html
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

MM_TO_PX = 96.0 / 25.4


def clean_sprite_to_transparent_png(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    white_thresh: int = 238,
    pad_px: int = 4,
    max_side: int = 512,
) -> Path:
    """Flood-fill outer near-white background to transparent RGBA & tight-crop for seamless SVG/Typst embedding."""
    with Image.open(src_path) as im:
        rgba = im.convert("RGBA")
        w, h = rgba.size
        scale = min(1.0, float(max_side) / float(max(w, h, 1)))
        if scale < 1.0:
            rgba = rgba.resize((max(16, int(round(w * scale))), max(16, int(round(h * scale)))), Image.Resampling.LANCZOS)
        arr = np.asarray(rgba, dtype=np.uint8).copy()

    h, w, _ = arr.shape
    is_near_white = (arr[:, :, 0] >= white_thresh) & (arr[:, :, 1] >= white_thresh) & (arr[:, :, 2] >= white_thresh)
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    for x in range(w):
        if is_near_white[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if is_near_white[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if is_near_white[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if is_near_white[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_near_white[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    arr[visited, 3] = 0
    # Soft feather 1px border against white halo
    opaque = arr[:, :, 3] > 0
    ys, xs = np.where(opaque)
    if len(ys) > 0 and len(xs) > 0:
        y0 = max(0, int(ys.min()) - pad_px)
        y1 = min(h, int(ys.max()) + 1 + pad_px)
        x0 = max(0, int(xs.min()) - pad_px)
        x1 = min(w, int(xs.max()) + 1 + pad_px)
        arr = arr[y0:y1, x0:x1]

    out_p = Path(dst_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGBA").save(out_p, format="PNG")
    return out_p


def _svg_data_uri(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    raw = p.read_bytes()
    mime = "image/svg+xml" if p.suffix.lower() == ".svg" else "image/png"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def compose_typst_plate(
    typst_body: str,
    out_pdf: str | Path,
    out_png: str | Path,
    *,
    work_dir: str | Path,
    width_mm: float = 180.0,
    height_mm: float | None = None,
    dpi: int = 300,
) -> dict[str, Any]:
    """Compile a multi-panel physical-mm vector plate via Typst into lossless PDF + high-DPI PNG."""
    typst_bin = shutil.which("typst")
    if not typst_bin:
        raise RuntimeError("`typst` CLI not found on PATH; install via `brew install typst`.")
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    h_expr = f"{height_mm:.1f}mm" if height_mm is not None else "auto"
    src = (
        f"#set page(width: {width_mm:.1f}mm, height: {h_expr}, margin: 0mm, fill: white)\n"
        f'#set text(font: ("Helvetica Neue", "Helvetica", "Arial"), size: 7pt, fill: rgb("#1A1A1A"))\n'
        f"{typst_body}\n"
    )
    typ_file = wdir / f"{Path(out_pdf).stem}.typ"
    typ_file.write_text(src, encoding="utf-8")

    pdf_p = Path(out_pdf)
    png_p = Path(out_png)
    pdf_p.parent.mkdir(parents=True, exist_ok=True)
    png_p.parent.mkdir(parents=True, exist_ok=True)

    for cmd, label in (
        ([typst_bin, "compile", str(typ_file), str(pdf_p)], "typst pdf"),
        ([typst_bin, "compile", "--ppi", str(int(dpi)), str(typ_file), str(png_p)], "typst png"),
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"[{label}] failed:\n{proc.stderr}\n{proc.stdout}")

    return {
        "typst_source": str(typ_file),
        "pdf": str(pdf_p),
        "png": str(png_p),
        "width_mm": width_mm,
        "height_mm": height_mm,
    }


def render_euler_venn_svg(
    out_svg: str | Path,
    *,
    width_mm: float = 54.0,
    height_mm: float = 58.0,
    panel_tag: str = "b",
    labels: dict[str, str] | None = None,
) -> Path:
    """Render a crisp 3-set proportional translucent Euler/Venn diagram in pure vector SVG."""
    w = width_mm * MM_TO_PX
    h = height_mm * MM_TO_PX
    lbl = labels or {
        "top": "Radiology\nvalidation\n46",
        "left": "Genomic\n36",
        "bottom": "Pathology\nvalidation 52",
        "top_left": "Radiogenomic 106",
        "left_bot": "Path-genomic 24",
        "center": "Trimodal 81",
    }

    def _mline(x: float, y: float, text: str, size: float = 7.4, weight: str = "normal") -> str:
        lines = str(text).split("\n")
        dy0 = -0.5 * (len(lines) - 1) * (size * 1.22)
        parts = [f'<text x="{x:.1f}" y="{y + dy0:.1f}" text-anchor="middle" font-size="{size}" font-weight="{weight}" fill="#1A1A1A">']
        for i, ln in enumerate(lines):
            dy = "0" if i == 0 else f"{size * 1.22:.1f}"
            parts.append(f'<tspan x="{x:.1f}" dy="{dy}">{_esc(ln)}</tspan>')
        parts.append("</text>")
        return "".join(parts)

    # Carefully balanced 3-circle Nature Cancer cohort geometry
    cx_t, cy_t, r_t = w * 0.56, h * 0.37, min(w, h) * 0.30
    cx_l, cy_l, r_l = w * 0.42, h * 0.51, min(w, h) * 0.33
    cx_b, cy_b, r_b = w * 0.53, h * 0.65, min(w, h) * 0.28

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{height_mm}mm" viewBox="0 0 {w:.1f} {h:.1f}">
  <style>text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}</style>
  <rect width="100%" height="100%" fill="#FFFFFF"/>
  <text x="6" y="15" font-size="11.5" font-weight="bold" fill="#1A1A1A">{_esc(panel_tag)}</text>
  <g stroke="#2C353D" stroke-width="0.85">
    <circle cx="{cx_l:.1f}" cy="{cy_l:.1f}" r="{r_l:.1f}" fill="#8CC09B" fill-opacity="0.52"/>
    <circle cx="{cx_t:.1f}" cy="{cy_t:.1f}" r="{r_t:.1f}" fill="#6BA4D4" fill-opacity="0.52"/>
    <circle cx="{cx_b:.1f}" cy="{cy_b:.1f}" r="{r_b:.1f}" fill="#DF9BB8" fill-opacity="0.52"/>
  </g>
  {_mline(w * 0.69, h * 0.21, lbl["top"], size=6.9)}
  {_mline(w * 0.19, h * 0.49, lbl["left"], size=6.9)}
  {_mline(w * 0.56, h * 0.83, lbl["bottom"], size=6.9)}
  {_mline(w * 0.48, h * 0.355, lbl["top_left"], size=6.8)}
  {_mline(w * 0.43, h * 0.625, lbl["left_bot"], size=6.7)}
  {_mline(w * 0.52, h * 0.515, lbl["center"], size=7.1)}
</svg>
"""
    p = Path(out_svg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(svg, encoding="utf-8")
    return p


def render_neural_multimodal_svg(
    out_svg: str | Path,
    *,
    width_mm: float = 116.0,
    height_mm: float = 68.0,
    panel_tag: str = "e",
    icon_paths: dict[str, Path] | None = None,
) -> Path:
    """Render Panel e: Multimodal Clinical/Genomic/Radiology/Pathology -> DyAM Attention Network SVG."""
    w = width_mm * MM_TO_PX
    h = height_mm * MM_TO_PX
    icons = icon_paths or {}

    dna_uri = _svg_data_uri(icons.get("dna"))
    cell_uri = _svg_data_uri(icons.get("pdl1_cells_25d") or icons.get("cell_group") or icons.get("tumor_cell"))

    # Mini silhouette row for clinical cohort (crisp vector figures)
    cohort_glyphs = []
    for row_i in range(3):
        for col_i in range(6):
            gx = 16 + col_i * 7.2
            gy = 23 + row_i * 11.2
            col = "#59636E" if (row_i + col_i) % 3 != 0 else "#8C96A0"
            cohort_glyphs.append(
                f'<circle cx="{gx:.1f}" cy="{gy:.1f}" r="1.7" fill="{col}"/>'
                f'<path d="M{gx-2.1:.1f},{gy+7.2:.1f} C{gx-2.1:.1f},{gy+2.8:.1f} {gx+2.1:.1f},{gy+2.8:.1f} {gx+2.1:.1f},{gy+7.2:.1f} Z" fill="{col}"/>'
            )

    dna_el = (
        f'<image href="{dna_uri}" x="108" y="19" width="24" height="32" preserveAspectRatio="xMidYMid meet"/>'
        if dna_uri
        else '<path d="M112,22 C126,28 112,38 126,46 M126,22 C112,28 126,38 112,46" fill="none" stroke="#4C9689" stroke-width="1.6"/>'
    )

    cell_el = (
        f'<image href="{cell_uri}" x="98" y="207" width="24" height="24" preserveAspectRatio="xMidYMid meet"/>'
        if cell_uri
        else '<circle cx="110" cy="219" r="10" fill="#D98A82" stroke="#B8322A" stroke-width="0.8"/>'
    )

    # 3 stylized schematic CT lung-lesion contour boxes (honest vector schematic, Gate G0 compliant)
    lesion_cards = []
    les_specs = [
        ("Lesion 1", "#C83E37", 14, "M25,84 C32,76 48,79 44,91 C41,99 24,96 25,84 Z", "#D64045"),
        ("Lesion 2", "#3B719F", 72, "M84,82 C95,77 104,88 97,96 C88,101 79,92 84,82 Z", "#3B719F"),
        ("Lesion 3", "#9B4D96", 130, "M142,84 C153,79 161,89 154,97 C146,100 137,93 142,84 Z", "#9B4D96"),
    ]
    for title, tcol, x0, path_d, lcol in les_specs:
        lesion_cards.append(
            f'<rect x="{x0}" y="68" width="52" height="36" rx="2.5" fill="#EFF2F5" stroke="#CBD5E1" stroke-width="0.7"/>'
            f'<ellipse cx="{x0+26}" cy="86" rx="20" ry="13" fill="#D8E0E8" stroke="#94A3B8" stroke-width="0.6"/>'
            f'<path d="{path_d}" fill="{lcol}" fill-opacity="0.75" stroke="#1A1A1A" stroke-width="0.5"/>'
            f'<rect x="{x0}" y="108" width="52" height="39" rx="2.5" fill="#FFFFFF" stroke="{tcol}" stroke-width="0.9"/>'
            f'<text x="{x0+26}" y="119" text-anchor="middle" font-size="7.6" font-weight="bold" fill="{tcol}">{title}</text>'
            f'<text x="{x0+26}" y="129" text-anchor="middle" font-size="6.4" fill="#1A1A1A">Rad feature 1</text>'
            f'<text x="{x0+26}" y="138" text-anchor="middle" font-size="6.4" fill="#1A1A1A">Rad feature 2</text>'
            f'<text x="{x0+26}" y="144.5" text-anchor="middle" font-size="6.4" fill="#59636E">…</text>'
        )

    # Neural Network nodes (6 input -> 4 attention -> 1 output), spaced cleanly below column headers
    in_y = [67, 96, 125, 154, 183, 212]
    in_cols = ["#64748B", "#73A59E", "#E28B55", "#6898C4", "#D8A460", "#D16B9D"]
    att_y = [96, 125, 154, 183]
    att_cols = ["#73A59E", "#6898C4", "#D8A460", "#D16B9D"]
    out_y = 139.5
    x_in, x_att, x_out = 250.0, 326.0, 396.0

    edges_svg = []
    for y1 in in_y:
        for y2 in att_y:
            edges_svg.append(f'<line x1="{x_in+9}" y1="{y1}" x2="{x_att-9}" y2="{y2}" stroke="#475569" stroke-width="0.75" stroke-opacity="0.72"/>')
    for y2 in att_y:
        edges_svg.append(f'<line x1="{x_att+9}" y1="{y2}" x2="{x_out-9}" y2="{out_y}" stroke="#475569" stroke-width="0.85" stroke-opacity="0.80"/>')

    nodes_svg = []
    for y1, c in zip(in_y, in_cols):
        nodes_svg.append(f'<circle cx="{x_in}" cy="{y1}" r="9.2" fill="{c}" fill-opacity="0.45" stroke="#1A1A1A" stroke-width="0.9"/>')
    for y2, c in zip(att_y, att_cols):
        nodes_svg.append(f'<circle cx="{x_att}" cy="{y2}" r="9.2" fill="#FFFFFF" stroke="{c}" stroke-width="2.1"/>')
    nodes_svg.append(f'<circle cx="{x_out}" cy="{out_y}" r="8.8" fill="#64748B" stroke="#1A1A1A" stroke-width="0.8"/>')

    # Mini PD-L1 IHC schematic & histogram
    hist_bars = [
        (106, 189, 5, 11), (112, 182, 5, 18), (118, 174, 5, 26),
        (124, 185, 5, 15), (130, 192, 5, 8),
    ]
    hist_svg = "".join(
        f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="#84A9C0" stroke="#3B719F" stroke-width="0.5"/>'
        for bx, by, bw, bh in hist_bars
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{height_mm}mm" viewBox="0 0 {w:.1f} {h:.1f}">
  <style>text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}</style>
  <rect width="100%" height="100%" fill="#FFFFFF"/>
  <text x="4" y="13" font-size="11.5" font-weight="bold" fill="#1A1A1A">{_esc(panel_tag)}</text>

  <!-- Clinical block -->
  <rect x="10" y="16" width="90" height="40" rx="4" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.3"/>
  {''.join(cohort_glyphs)}
  <text x="64" y="27" font-size="6.6" fill="#1A1A1A">Age</text>
  <text x="64" y="35" font-size="6.6" fill="#1A1A1A">Pack-years</text>
  <text x="64" y="43" font-size="6.6" fill="#1A1A1A">dNLR</text>
  <text x="64" y="51" font-size="6.6" fill="#1A1A1A">Albumin</text>

  <!-- Genomic block -->
  <rect x="104" y="16" width="84" height="40" rx="4" fill="#F4FBF9" stroke="#68B5A8" stroke-width="1.3"/>
  {dna_el}
  <text x="137" y="31" font-size="6.6" fill="#1A1A1A">Oncogenic</text>
  <text x="137" y="40" font-size="6.6" fill="#1A1A1A">NSCLC</text>
  <text x="137" y="49" font-size="6.6" fill="#1A1A1A">mutations</text>

  <!-- Radiology block (honest Gate G0 schematic contours) -->
  <rect x="10" y="61" width="178" height="92" rx="4" fill="#FFF9F3" stroke="#E08B4F" stroke-width="1.4"/>
  {''.join(lesion_cards)}

  <!-- Pathology block -->
  <rect x="10" y="158" width="178" height="86" rx="4" fill="#FDF5F9" stroke="#D16B9D" stroke-width="1.4"/>
  <rect x="16" y="166" width="66" height="68" rx="3" fill="#F8F5F0" stroke="#CBD5E1" stroke-width="0.7"/>
  <path d="M23,182 C36,170 59,173 69,190 C74,205 60,221 41,220 C24,216 18,197 23,182 Z" fill="#D4B48C" fill-opacity="0.58" stroke="#9C7A54" stroke-width="0.65"/>
  <path d="M31,188 C42,181 55,186 58,199 C55,209 39,212 31,203 Z" fill="#9E6234" fill-opacity="0.48" stroke="#7A4822" stroke-width="0.5"/>
  <circle cx="42" cy="195" r="2.2" fill="#5D7396" fill-opacity="0.7"/>
  <circle cx="50" cy="199" r="2.0" fill="#5D7396" fill-opacity="0.7"/>
  <circle cx="37" cy="202" r="1.8" fill="#5D7396" fill-opacity="0.7"/>
  <text x="49" y="231" text-anchor="middle" font-size="5.6" fill="#59636E">Whole-slide PD-L1 IHC</text>
  <line x1="84" y1="194" x2="98" y2="184" stroke="#59636E" stroke-width="0.9"/>
  <line x1="84" y1="204" x2="98" y2="218" stroke="#59636E" stroke-width="0.9"/>
  <text x="142" y="170" text-anchor="middle" font-size="6.6" fill="#1A1A1A">PD-L1 texture features</text>
  <line x1="103" y1="200" x2="140" y2="200" stroke="#1A1A1A" stroke-width="0.6"/>
  <line x1="103" y1="174" x2="103" y2="200" stroke="#1A1A1A" stroke-width="0.6"/>
  {hist_svg}
  <rect x="146" y="177" width="34" height="23" rx="1.5" fill="#FFFFFF" stroke="#3B719F" stroke-width="0.7"/>
  <line x1="146" y1="184" x2="180" y2="184" stroke="#3B719F" stroke-width="0.5"/>
  <line x1="146" y1="192" x2="180" y2="192" stroke="#3B719F" stroke-width="0.5"/>
  {cell_el}
  <text x="155" y="220" text-anchor="middle" font-size="6.4" fill="#1A1A1A">PD-L1 % tumor</text>
  <text x="155" y="228.5" text-anchor="middle" font-size="6.4" fill="#1A1A1A">positivity</text>

  <!-- Connecting curly brace -->
  <path d="M194,34 C204,34 202,130 212,132.5 C202,135 204,232 194,232" fill="none" stroke="#334155" stroke-width="1.1"/>
  <line x1="212" y1="132.5" x2="224" y2="132.5" stroke="#334155" stroke-width="1.1"/>

  <!-- DyAM Header & dashed architecture columns -->
  <rect x="294" y="8" width="64" height="19" rx="2" fill="#FFFFFF" stroke="#1A1A1A" stroke-width="1.1"/>
  <text x="326" y="20.5" text-anchor="middle" font-size="9.5" font-weight="normal" fill="#1A1A1A">DyAM</text>

  <rect x="226" y="32" width="52" height="202" rx="6" fill="none" stroke="#CBD5E1" stroke-width="1.0" stroke-dasharray="4,3"/>
  <rect x="296" y="32" width="60" height="202" rx="6" fill="none" stroke="#CBD5E1" stroke-width="1.0" stroke-dasharray="4,3"/>
  <rect x="368" y="32" width="58" height="202" rx="6" fill="none" stroke="#CBD5E1" stroke-width="1.0" stroke-dasharray="4,3"/>

  <text x="252" y="42" text-anchor="middle" font-size="6.4" fill="#1A1A1A">Multimodal</text>
  <text x="252" y="50" text-anchor="middle" font-size="6.4" fill="#1A1A1A">data input</text>
  <text x="326" y="42" text-anchor="middle" font-size="6.4" fill="#1A1A1A">Attention</text>
  <text x="326" y="50" text-anchor="middle" font-size="6.4" fill="#1A1A1A">layer</text>
  <text x="397" y="42" text-anchor="middle" font-size="6.4" fill="#1A1A1A">Immunotherapy</text>
  <text x="397" y="50" text-anchor="middle" font-size="6.4" fill="#1A1A1A">response</text>

  {''.join(edges_svg)}
  {''.join(nodes_svg)}
</svg>
"""
    p = Path(out_svg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(svg, encoding="utf-8")
    return p


def render_cv_pipeline_svg(
    out_svg: str | Path,
    *,
    width_mm: float = 62.0,
    height_mm: float = 68.0,
    panel_tag: str = "f",
) -> Path:
    """Render Panel f: 10-Fold Cross-Validation & External Validation Pipeline in pure vector SVG."""
    w = width_mm * MM_TO_PX
    h = height_mm * MM_TO_PX

    def _vtext(cx: float, cy: float, txt: str, size: float = 6.6, fill: str = "#1A1A1A") -> str:
        return f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" dominant-baseline="central" font-size="{size}" fill="{fill}" transform="rotate(-90 {cx:.1f} {cy:.1f})">{_esc(txt)}</text>'

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{height_mm}mm" viewBox="0 0 {w:.1f} {h:.1f}">
  <style>text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}</style>
  <rect width="100%" height="100%" fill="#FFFFFF"/>
  <text x="4" y="13" font-size="11.5" font-weight="bold" fill="#1A1A1A">{_esc(panel_tag)}</text>

  <!-- Cohort vertical stack -->
  <rect x="10" y="20" width="22" height="142" fill="#C7CBD1" stroke="#1A1A1A" stroke-width="0.9"/>
  {_vtext(21, 91, "Discovery cohort (247)", size=6.8)}
  <rect x="10" y="162" width="22" height="44" fill="#E8B8A0" stroke="#1A1A1A" stroke-width="0.9"/>
  {_vtext(21, 184, "Radiology (46)", size=6.2)}
  <rect x="10" y="206" width="22" height="44" fill="#E6A6C2" stroke="#1A1A1A" stroke-width="0.9"/>
  {_vtext(21, 228, "Pathology (53)", size=6.2)}

  <!-- Arrow to Fold 1 -->
  <line x1="33" y1="88" x2="45" y2="88" stroke="#1A1A1A" stroke-width="0.9"/>
  <polygon points="45,85.5 50,88 45,90.5" fill="#1A1A1A"/>

  <!-- Fold 1 (Optimization fold) -->
  <rect x="52" y="20" width="18" height="108" fill="#E2F4E3" stroke="#1A1A1A" stroke-width="0.9"/>
  {_vtext(61, 74, "Train", size=6.6)}
  <rect x="52" y="128" width="18" height="34" fill="#52A85A" stroke="#1A1A1A" stroke-width="0.9"/>
  {_vtext(61, 145, "Test 1", size=6.4, fill="#FFFFFF")}

  <!-- Fold 2 -->
  <rect x="82" y="20" width="18" height="72" fill="#E2F4E3" stroke="#1A1A1A" stroke-width="0.9"/>
  {_vtext(91, 56, "Train", size=6.6)}
  <rect x="82" y="92" width="18" height="34" fill="#52A85A" stroke="#1A1A1A" stroke-width="0.9"/>
  {_vtext(91, 109, "Test 2", size=6.4, fill="#FFFFFF")}
  <rect x="82" y="126" width="18" height="36" fill="#E2F4E3" stroke="#1A1A1A" stroke-width="0.9"/>

  <text x="108" y="92" text-anchor="middle" font-size="9" fill="#1A1A1A">…</text>

  <!-- Fold 10 -->
  <rect x="116" y="20" width="18" height="34" fill="#52A85A" stroke="#1A1A1A" stroke-width="0.9"/>
  {_vtext(125, 37, "Test 10", size=6.2, fill="#FFFFFF")}
  <rect x="116" y="54" width="18" height="108" fill="#E2F4E3" stroke="#1A1A1A" stroke-width="0.9"/>
  {_vtext(125, 108, "Train", size=6.6)}

  <!-- Arrow to Merged results -->
  <line x1="135" y1="88" x2="146" y2="88" stroke="#1A1A1A" stroke-width="0.9"/>
  <polygon points="146,85.5 151,88 146,90.5" fill="#1A1A1A"/>

  <!-- Merged results -->
  <rect x="153" y="20" width="18" height="142" fill="#52A85A" stroke="#1A1A1A" stroke-width="0.9" stroke-dasharray="3,2"/>
  {_vtext(162, 42, "Test 10", size=6.0, fill="#FFFFFF")}
  {_vtext(162, 138, "Test 1", size=6.0, fill="#FFFFFF")}
  <text x="162" y="92" text-anchor="middle" font-size="9" fill="#FFFFFF">⋮</text>

  <!-- Brackets & CV captions -->
  <path d="M52,167 L52,172 L70,172 L70,167" fill="none" stroke="#1A1A1A" stroke-width="0.7"/>
  <text x="61" y="182" text-anchor="middle" font-size="5.6" fill="#1A1A1A">Optimization</text>
  <text x="61" y="189.5" text-anchor="middle" font-size="5.6" fill="#1A1A1A">fold</text>

  <path d="M82,167 L82,172 L134,172 L134,167" fill="none" stroke="#1A1A1A" stroke-width="0.7"/>
  <text x="108" y="182" text-anchor="middle" font-size="6.0" fill="#1A1A1A">Train only</text>
  <text x="108" y="201" text-anchor="middle" font-size="6.0" fill="#1A1A1A">Tenfold train–test</text>
  <text x="108" y="209.5" text-anchor="middle" font-size="6.0" fill="#1A1A1A">cross-validation</text>

  <text x="162" y="180" text-anchor="middle" font-size="5.8" fill="#1A1A1A">Merged</text>
  <text x="162" y="188" text-anchor="middle" font-size="5.8" fill="#1A1A1A">results</text>

  <!-- External validation columns -->
  <rect x="182" y="20" width="18" height="142" fill="#E2F4E3" stroke="#1A1A1A" stroke-width="0.9"/>
  {_vtext(191, 91, "Train radiology (187)", size=6.0)}
  <rect x="182" y="168" width="18" height="44" fill="#E88B38" stroke="#1A1A1A" stroke-width="0.9"/>
  {_vtext(191, 190, "Validate", size=6.2, fill="#FFFFFF")}

  <rect x="206" y="20" width="18" height="142" fill="#E2F4E3" stroke="#1A1A1A" stroke-width="0.9"/>
  {_vtext(215, 91, "Train pathology (105)", size=6.0)}
  <rect x="206" y="206" width="18" height="44" fill="#C94286" stroke="#1A1A1A" stroke-width="0.9"/>
  {_vtext(215, 228, "Validate", size=6.2, fill="#FFFFFF")}
</svg>
"""
    p = Path(out_svg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(svg, encoding="utf-8")
    return p


def render_biorender_workflow_svg(
    out_svg: str | Path,
    *,
    kind: str = "bottom_facs_rnaseq",
    width_mm: float = 180.0,
    height_mm: float = 42.0,
    panel_tag: str = "e",
    icon_paths: dict[str, Path] | None = None,
) -> Path:
    """Render BioRender-style experimental workflow strip embedding CC-0 Bioicons pure-vector SVGs."""
    w = width_mm * MM_TO_PX
    h = height_mm * MM_TO_PX
    icons = icon_paths or {}

    mouse_uri = _svg_data_uri(icons.get("mouse_25d") or icons.get("mouse"))
    cell_uri = _svg_data_uri(icons.get("tumor_25d") or icons.get("cell_group") or icons.get("tumor_cell"))
    tube_uri = _svg_data_uri(icons.get("tube"))
    facs_uri = _svg_data_uri(icons.get("facs_25d") or icons.get("facs"))

    def _img(uri: str | None, x: float, y: float, iw: float, ih: float, fallback: str) -> str:
        if uri:
            return f'<image href="{uri}" x="{x:.1f}" y="{y:.1f}" width="{iw:.1f}" height="{ih:.1f}" preserveAspectRatio="xMidYMid meet"/>'
        return fallback

    if kind == "vertical_c_mouse":
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{height_mm}mm" viewBox="0 0 {w:.1f} {h:.1f}">
  <style>text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}</style>
  <rect width="100%" height="100%" fill="#FFFFFF"/>
  <text x="4" y="14" font-size="11.5" font-weight="bold" fill="#1A1A1A">{_esc(panel_tag)}</text>
  <text x="60" y="20" text-anchor="middle" font-size="8.0" fill="#1A1A1A">PyMT</text>
  {_img(mouse_uri, 24, 24, 72, 42, '<ellipse cx="60" cy="44" rx="22" ry="11" fill="#E8D8CF"/>')}
  <line x1="48" y1="74" x2="48" y2="128" stroke="#4D92C6" stroke-width="1.3"/>
  <polygon points="45,128 48,134 51,128" fill="#4D92C6"/>
  <text x="43" y="102" text-anchor="end" font-size="7.4" fill="#4D92C6">8 weeks</text>
  <line x1="64" y1="74" x2="64" y2="128" stroke="#B8322A" stroke-width="1.3"/>
  <polygon points="61,128 64,134 67,128" fill="#B8322A"/>
  <text x="69" y="102" text-anchor="start" font-size="7.4" fill="#B8322A">11 weeks</text>
  {_img(mouse_uri, 24, 140, 72, 42, '<ellipse cx="60" cy="160" rx="22" ry="11" fill="#E8D8CF"/>')}
  <circle cx="72" cy="158" r="9.5" fill="none" stroke="#334155" stroke-width="1.1"/>
  <path d="M81,154 Q96,144 108,149" fill="none" stroke="#334155" stroke-width="1.0"/>
  <polygon points="107,146.5 113,150 106.5,151.5" fill="#334155"/>
</svg>
"""
        p = Path(out_svg)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(svg, encoding="utf-8")
        return p

    if kind == "top_fibrosis":
        # Panel a top schematic (PyMT 8 weeks vs 11 weeks -> tumor biopsy -> fibrosis?) + honest Gate G0 microscopy note
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{height_mm}mm" viewBox="0 0 {w:.1f} {h:.1f}">
  <style>text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}</style>
  <rect width="100%" height="100%" fill="#FFFFFF"/>
  <text x="5" y="14" font-size="11.5" font-weight="bold" fill="#1A1A1A">{_esc(panel_tag)}</text>
  <text x="48" y="16" text-anchor="middle" font-size="8.0" fill="#1A1A1A">PyMT</text>
  {_img(mouse_uri, 24, 18, 48, 30, '<ellipse cx="48" cy="34" rx="18" ry="9" fill="#E8D8CF" stroke="#59636E"/>')}

  <line x1="78" y1="26" x2="146" y2="26" stroke="#4D92C6" stroke-width="1.3"/>
  <polygon points="146,23 152,26 146,29" fill="#4D92C6"/>
  <text x="112" y="22" text-anchor="middle" font-size="7.8" fill="#4D92C6">8 weeks</text>

  <line x1="78" y1="39" x2="146" y2="39" stroke="#B8322A" stroke-width="1.3"/>
  <polygon points="146,36 152,39 146,42" fill="#B8322A"/>
  <text x="112" y="35" text-anchor="middle" font-size="7.8" fill="#B8322A">11 weeks</text>

  {_img(mouse_uri, 156, 18, 48, 30, '<ellipse cx="180" cy="34" rx="18" ry="9" fill="#E8D8CF" stroke="#59636E"/>')}
  <circle cx="191" cy="31" r="7.5" fill="none" stroke="#4D92C6" stroke-width="1.1"/>
  <path d="M198,27 Q210,16 222,22" fill="none" stroke="#4D92C6" stroke-width="1.0"/>

  <circle cx="240" cy="31" r="15" fill="#F4EFEA" stroke="#4D92C6" stroke-width="1.1"/>
  {_img(cell_uri, 228, 19, 24, 24, '<circle cx="240" cy="31" r="8" fill="#C87A72"/>')}

  <line x1="259" y1="24" x2="294" y2="24" stroke="#4D92C6" stroke-width="1.1"/>
  <polygon points="294,21.5 299,24 294,26.5" fill="#4D92C6"/>
  <text x="304" y="26.5" font-size="8.0" fill="#1A1A1A">Tumor-associated fibrosis?</text>

  <line x1="210" y1="44" x2="294" y2="44" stroke="#B8322A" stroke-width="1.1"/>
  <polygon points="294,41.5 299,44 294,46.5" fill="#B8322A"/>
  <text x="304" y="46.5" font-size="8.0" fill="#1A1A1A">Tumor-associated fibrosis?</text>

  <!-- Raw microscopy asset frame (no synthetic microscopy pixels) -->
  <rect x="20" y="56" width="182" height="84" rx="2" fill="#F8FAFC" stroke="#4D92C6" stroke-width="1.8" stroke-dasharray="4,3"/>
  <text x="28" y="69" font-size="8.2" font-weight="bold" fill="#4D92C6">8 weeks</text>
  <text x="111" y="96" text-anchor="middle" font-size="7.4" fill="#59636E">Polarized Picrosirius Red Microscopy</text>
  <text x="111" y="108" text-anchor="middle" font-size="6.4" fill="#94A3B8">(Raw polarized microscopy TIFF required)</text>
  <line x1="158" y1="129" x2="192" y2="129" stroke="#1A1A1A" stroke-width="1.5"/>
  <text x="175" y="137" text-anchor="middle" font-size="6.4" fill="#1A1A1A">100 µm</text>

  <rect x="210" y="56" width="182" height="84" rx="2" fill="#F8FAFC" stroke="#B8322A" stroke-width="1.8" stroke-dasharray="4,3"/>
  <text x="218" y="69" font-size="8.2" font-weight="bold" fill="#B8322A">11 weeks</text>
  <text x="301" y="96" text-anchor="middle" font-size="7.4" fill="#59636E">Polarized Picrosirius Red Microscopy</text>
  <text x="301" y="108" text-anchor="middle" font-size="6.4" fill="#94A3B8">(Raw polarized microscopy TIFF required)</text>
</svg>
"""
    else:
        # Panel e full-width BioRender experimental workflow: PyMT -> 8w/11w fibrosis wedge -> dissociation -> FACS -> TAM RNA-seq
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{height_mm}mm" viewBox="0 0 {w:.1f} {h:.1f}">
  <style>text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}</style>
  <rect width="100%" height="100%" fill="#FFFFFF"/>
  <text x="5" y="14" font-size="11.5" font-weight="bold" fill="#1A1A1A">{_esc(panel_tag)}</text>
  <text x="20" y="25" font-size="7.8" fill="#1A1A1A">PyMT immunocompetent spontaneous</text>
  <text x="20" y="35" font-size="7.8" fill="#1A1A1A">mammary tumor model</text>

  <!-- Mouse 1 -->
  {_img(mouse_uri, 16, 46, 56, 36, '<ellipse cx="44" cy="64" rx="20" ry="10" fill="#E8D8CF" stroke="#59636E"/>')}

  <!-- 8w / 11w arrows -->
  <line x1="78" y1="56" x2="140" y2="56" stroke="#4D92C6" stroke-width="1.3"/>
  <polygon points="140,53 146,56 140,59" fill="#4D92C6"/>
  <text x="110" y="51" text-anchor="middle" font-size="7.6" fill="#4D92C6">8 weeks</text>

  <line x1="78" y1="70" x2="282" y2="70" stroke="#B8322A" stroke-width="1.3"/>
  <polygon points="282,67 288,70 282,73" fill="#B8322A"/>
  <text x="110" y="66" text-anchor="middle" font-size="7.6" fill="#B8322A">11 weeks</text>

  <!-- Fibrosis gradient wedge -->
  <polygon points="62,114 274,100 274,114" fill="#1A1A1A" fill-opacity="0.14" stroke="#1A1A1A" stroke-width="0.9"/>
  <text x="180" y="126" text-anchor="middle" font-size="7.4" fill="#1A1A1A">Tumor-associated fibrosis</text>

  <!-- 8w Mouse + tumor + tube -->
  {_img(mouse_uri, 148, 38, 50, 32, '<ellipse cx="173" cy="54" rx="18" ry="9" fill="#E8D8CF"/>')}
  <circle cx="222" cy="52" r="15" fill="#F4F7FA" stroke="#4D92C6" stroke-width="1.2"/>
  {_img(cell_uri, 210, 40, 24, 24, '<circle cx="222" cy="52" r="8" fill="#4D92C6"/>')}
  {_img(tube_uri, 244, 34, 22, 36, '<rect x="249" y="38" width="10" height="28" rx="4" fill="#D4E8F5" stroke="#4D92C6"/>')}

  <!-- 11w Mouse + tumor + tube -->
  {_img(mouse_uri, 290, 56, 52, 34, '<ellipse cx="316" cy="73" rx="18" ry="9" fill="#E8D8CF"/>')}
  <circle cx="368" cy="74" r="15" fill="#FDF3F2" stroke="#B8322A" stroke-width="1.2"/>
  {_img(cell_uri, 356, 62, 24, 24, '<circle cx="368" cy="74" r="8" fill="#B8322A"/>')}
  {_img(tube_uri, 392, 56, 22, 36, '<rect x="397" y="60" width="10" height="28" rx="4" fill="#F5D4D2" stroke="#B8322A"/>')}

  <!-- Arrows to FACS -->
  <line x1="270" y1="50" x2="432" y2="50" stroke="#4D92C6" stroke-width="1.1"/>
  <polygon points="432,47.5 438,50 432,52.5" fill="#4D92C6"/>
  <line x1="418" y1="74" x2="432" y2="74" stroke="#B8322A" stroke-width="1.1"/>
  <polygon points="432,71.5 438,74 432,76.5" fill="#B8322A"/>

  <!-- FACS Sorter (CC-0 Bioicons!) -->
  <text x="478" y="32" text-anchor="middle" font-size="8.0" fill="#1A1A1A">FACS</text>
  {_img(facs_uri, 444, 36, 68, 56, '<rect x="448" y="40" width="58" height="46" rx="4" fill="#E8ECF0" stroke="#475569"/>')}

  <!-- Sorted TAMs -> RNA-seq peak track -->
  <line x1="516" y1="64" x2="532" y2="64" stroke="#334155" stroke-width="1.1"/>
  <polygon points="532,61.5 538,64 532,66.5" fill="#334155"/>

  <text x="604" y="34" text-anchor="middle" font-size="7.8" font-weight="bold" fill="#B8322A">TAM RNA-seq</text>
  <text x="604" y="44" text-anchor="middle" font-size="7.0" fill="#1A1A1A">(11- vs. 8-week tumors)</text>
  <!-- Crisp vector chromatogram peaks -->
  <path d="M544,98 L554,96 L562,62 L570,94 L582,86 L592,72 L600,94 L616,84 L624,60 L632,94 L646,88 L658,98 Z"
        fill="#B8322A" fill-opacity="0.72" stroke="#8C1D18" stroke-width="0.9"/>
  <path d="M544,98 L558,97 L566,84 L576,96 L588,92 L598,86 L608,96 L620,90 L628,74 L636,96 L650,94 L658,98 Z"
        fill="#4D92C6" fill-opacity="0.78" stroke="#2E6591" stroke-width="0.9"/>
  <line x1="542" y1="98" x2="660" y2="98" stroke="#1A1A1A" stroke-width="0.8"/>
</svg>
"""
    p = Path(out_svg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(svg, encoding="utf-8")
    return p


def render_immunology_spatial_workflow_svg(
    out_svg: str | Path,
    *,
    width_mm: float = 180.0,
    height_mm: float = 38.0,
    panel_tag: str = "a",
    title_left: str = "Preclinical / Translational Spatial Cohort",
    icon_paths: dict[str, Path] | None = None,
) -> Path:
    """Render a reusable Nature-style spatial + single-cell immunology workflow strip using 2.5D BioRender sprites."""
    w = width_mm * MM_TO_PX
    h = height_mm * MM_TO_PX
    icons = icon_paths or {}

    liver_uri = _svg_data_uri(icons.get("mouse_liver_25d") or icons.get("human_liver_hcc_25d"))
    slide_uri = _svg_data_uri(icons.get("visium_spatial_slide_25d"))
    drop_uri = _svg_data_uri(icons.get("single_cell_droplet_25d"))
    scope_uri = _svg_data_uri(icons.get("microscope_confocal_25d"))
    tcell_uri = _svg_data_uri(icons.get("t_cell_cd8_25d"))
    tam_uri = _svg_data_uri(icons.get("macrophage_tam_25d"))
    ab_uri = _svg_data_uri(icons.get("antibody_icb_25d"))

    def _img(uri: str | None, x: float, y: float, iw: float, ih: float, fallback: str) -> str:
        if uri:
            return f'<image href="{uri}" x="{x:.1f}" y="{y:.1f}" width="{iw:.1f}" height="{ih:.1f}" preserveAspectRatio="xMidYMid meet"/>'
        return fallback

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{height_mm}mm" viewBox="0 0 {w:.1f} {h:.1f}">
  <style>text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}</style>
  <rect width="100%" height="100%" fill="#FFFFFF"/>
  <text x="4" y="13" font-size="11.5" font-weight="bold" fill="#1A1A1A">{_esc(panel_tag)}</text>
  <text x="20" y="13" font-size="8.2" fill="#1A1A1A">{_esc(title_left)}</text>

  <!-- Step 1: Tissue / Liver + Dual ICB -->
  <rect x="18" y="22" width="118" height="96" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.9"/>
  {_img(liver_uri, 24, 30, 56, 48, '<ellipse cx="52" cy="54" rx="22" ry="14" fill="#D47A6A"/>')}
  {_img(ab_uri, 82, 34, 46, 38, '<circle cx="104" cy="54" r="12" fill="#3B719F"/>')}
  <text x="77" y="96" text-anchor="middle" font-size="7.2" fill="#1A1A1A">Hepatic TME +</text>
  <text x="77" y="106" text-anchor="middle" font-size="7.2" fill="#59636E">checkpoint blockade</text>

  <line x1="142" y1="70" x2="164" y2="70" stroke="#334155" stroke-width="1.2"/>
  <polygon points="164,67 170,70 164,73" fill="#334155"/>

  <!-- Step 2: Paired Spatial Slide + Single-Cell Droplet -->
  <rect x="174" y="22" width="144" height="96" rx="5" fill="#F4F9FC" stroke="#93C5FD" stroke-width="0.9"/>
  {_img(slide_uri, 182, 28, 62, 52, '<rect x="186" y="34" width="54" height="40" fill="#DBEAFE"/>')}
  {_img(drop_uri, 250, 28, 62, 52, '<rect x="254" y="34" width="54" height="40" fill="#E0F2FE"/>')}
  <text x="213" y="96" text-anchor="middle" font-size="7.0" fill="#1A1A1A">Spatial HD</text>
  <text x="213" y="106" text-anchor="middle" font-size="6.8" fill="#59636E">capture grid</text>
  <text x="281" y="96" text-anchor="middle" font-size="7.0" fill="#1A1A1A">Paired scRNA</text>
  <text x="281" y="106" text-anchor="middle" font-size="6.8" fill="#59636E">droplet ref.</text>

  <line x1="324" y1="70" x2="346" y2="70" stroke="#334155" stroke-width="1.2"/>
  <polygon points="346,67 352,70 346,73" fill="#334155"/>

  <!-- Step 3: Confocal / Imaging -->
  <rect x="356" y="22" width="102" height="96" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.9"/>
  {_img(scope_uri, 376, 26, 62, 56, '<rect x="382" y="32" width="50" height="46" fill="#E2E8F0"/>')}
  <text x="407" y="96" text-anchor="middle" font-size="7.2" fill="#1A1A1A">Multiplexed</text>
  <text x="407" y="106" text-anchor="middle" font-size="7.0" fill="#59636E">histology QC</text>

  <line x1="464" y1="70" x2="486" y2="70" stroke="#334155" stroke-width="1.2"/>
  <polygon points="486,67 492,70 486,73" fill="#334155"/>

  <!-- Step 4: Effector CD8+ T vs Suppressive TAM Niche -->
  <rect x="496" y="22" width="170" height="96" rx="5" fill="#FDF6F5" stroke="#E2B4AF" stroke-width="0.9"/>
  {_img(tcell_uri, 510, 28, 52, 52, '<circle cx="536" cy="54" r="20" fill="#3B719F"/>')}
  {_img(tam_uri, 594, 28, 56, 52, '<circle cx="622" cy="54" r="20" fill="#4C9689"/>')}
  <line x1="566" y1="54" x2="588" y2="54" stroke="#B8322A" stroke-width="1.1" stroke-dasharray="2.5,2"/>
  <text x="536" y="96" text-anchor="middle" font-size="7.0" fill="#3B719F">CD8+ T effector</text>
  <text x="622" y="96" text-anchor="middle" font-size="7.0" fill="#4C9689">TAM stromal rim</text>
  <text x="581" y="108" text-anchor="middle" font-size="6.8" fill="#59636E">Niche interaction &amp; spatial mapping</text>
</svg>
"""
    p = Path(out_svg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(svg, encoding="utf-8")
    return p


def render_clinical_biomarker_workflow_svg(
    out_svg: str | Path,
    *,
    width_mm: float = 180.0,
    height_mm: float = 36.0,
    panel_tag: str = "a",
    icon_paths: dict[str, Path] | None = None,
) -> Path:
    """Render a reusable clinical translational biomarker & survival validation header strip."""
    w = width_mm * MM_TO_PX
    h = height_mm * MM_TO_PX
    icons = icon_paths or {}
    liver_uri = _svg_data_uri(icons.get("human_liver_hcc_25d"))
    ab_uri = _svg_data_uri(icons.get("antibody_icb_25d"))
    drop_uri = _svg_data_uri(icons.get("single_cell_droplet_25d"))

    def _img(uri: str | None, x: float, y: float, iw: float, ih: float, fallback: str) -> str:
        if uri:
            return f'<image href="{uri}" x="{x:.1f}" y="{y:.1f}" width="{iw:.1f}" height="{ih:.1f}" preserveAspectRatio="xMidYMid meet"/>'
        return fallback

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{height_mm}mm" viewBox="0 0 {w:.1f} {h:.1f}">
  <style>text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}</style>
  <rect width="100%" height="100%" fill="#FFFFFF"/>
  <text x="4" y="13" font-size="11.5" font-weight="bold" fill="#1A1A1A">{_esc(panel_tag)}</text>
  <text x="20" y="13" font-size="8.2" fill="#1A1A1A">Prospective &amp; Multicenter Translational Biomarker Validation Architecture</text>

  <rect x="18" y="21" width="142" height="88" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.9"/>
  {_img(liver_uri, 24, 28, 54, 48, '<ellipse cx="51" cy="52" rx="20" ry="14" fill="#D47A6A"/>')}
  <text x="116" y="42" text-anchor="middle" font-size="7.4" fill="#1A1A1A">Baseline Cohort</text>
  <text x="116" y="54" text-anchor="middle" font-size="6.8" fill="#59636E">n = 160 patients</text>
  <text x="116" y="66" text-anchor="middle" font-size="6.8" fill="#59636E">ALBI / BCLC / AFP</text>
  <text x="116" y="78" text-anchor="middle" font-size="6.8" fill="#59636E">SOC covariates</text>

  <line x1="166" y1="65" x2="188" y2="65" stroke="#334155" stroke-width="1.1"/>
  <polygon points="188,62 194,65 188,68" fill="#334155"/>

  <rect x="198" y="21" width="146" height="88" rx="5" fill="#F4F9FC" stroke="#93C5FD" stroke-width="0.9"/>
  {_img(ab_uri, 206, 30, 52, 42, '<circle cx="232" cy="51" r="14" fill="#3B719F"/>')}
  {_img(drop_uri, 266, 28, 64, 46, '<rect x="272" y="34" width="52" height="36" fill="#DBEAFE"/>')}
  <text x="271" y="92" text-anchor="middle" font-size="7.1" fill="#1A1A1A">ICB therapy &amp; multi-omic profiling</text>

  <line x1="350" y1="65" x2="372" y2="65" stroke="#334155" stroke-width="1.1"/>
  <polygon points="372,62 378,65 372,68" fill="#334155"/>

  <rect x="382" y="21" width="134" height="88" rx="5" fill="#F5FBF8" stroke="#86C5B8" stroke-width="0.9"/>
  <text x="449" y="42" text-anchor="middle" font-size="7.5" fill="#1A1A1A">Locked Risk Model</text>
  <text x="449" y="56" text-anchor="middle" font-size="6.8" fill="#4C9689">Cutpoint-free spline HR</text>
  <text x="449" y="70" text-anchor="middle" font-size="6.8" fill="#59636E">Multivariable SOC Cox</text>
  <text x="449" y="84" text-anchor="middle" font-size="6.8" fill="#59636E">Bootstrap 95% CI</text>

  <line x1="522" y1="65" x2="544" y2="65" stroke="#334155" stroke-width="1.1"/>
  <polygon points="544,62 550,65 544,68" fill="#334155"/>

  <rect x="554" y="21" width="114" height="88" rx="5" fill="#FDF6F5" stroke="#E2B4AF" stroke-width="0.9"/>
  <text x="611" y="44" text-anchor="middle" font-size="7.5" fill="#B8322A">Clinical Endpoints</text>
  <text x="611" y="60" text-anchor="middle" font-size="6.9" fill="#1A1A1A">OS / PFS survival</text>
  <text x="611" y="74" text-anchor="middle" font-size="6.9" fill="#1A1A1A">AUROC &amp; AUPRC</text>
  <text x="611" y="88" text-anchor="middle" font-size="6.8" fill="#59636E">External validation</text>
</svg>
"""
    p = Path(out_svg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(svg, encoding="utf-8")
    return p


def render_multiomics_pathway_header_svg(
    out_svg: str | Path,
    *,
    width_mm: float = 180.0,
    height_mm: float = 34.0,
    panel_tag: str = "a",
    icon_paths: dict[str, Path] | None = None,
) -> Path:
    """Render a concise multi-omics differential expression -> GSEA -> network header strip."""
    w = width_mm * MM_TO_PX
    h = height_mm * MM_TO_PX
    icons = icon_paths or {}
    tcell_uri = _svg_data_uri(icons.get("t_cell_cd8_25d"))
    tam_uri = _svg_data_uri(icons.get("macrophage_tam_25d"))
    tumor_uri = _svg_data_uri(icons.get("tumor_25d"))

    def _img(uri: str | None, x: float, y: float, iw: float, ih: float, fallback: str) -> str:
        if uri:
            return f'<image href="{uri}" x="{x:.1f}" y="{y:.1f}" width="{iw:.1f}" height="{ih:.1f}" preserveAspectRatio="xMidYMid meet"/>'
        return fallback

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{height_mm}mm" viewBox="0 0 {w:.1f} {h:.1f}">
  <style>text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}</style>
  <rect width="100%" height="100%" fill="#FFFFFF"/>
  <text x="4" y="13" font-size="11.5" font-weight="bold" fill="#1A1A1A">{_esc(panel_tag)}</text>
  <text x="20" y="13" font-size="8.2" fill="#1A1A1A">Multi-Cluster Differential Transcriptomics, Pathway Convergence &amp; Dual-Metric Co-Regulation</text>

  <rect x="18" y="21" width="186" height="82" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.9"/>
  {_img(tumor_uri, 24, 28, 48, 48, '<circle cx="48" cy="52" r="18" fill="#D47A6A"/>')}
  {_img(tcell_uri, 82, 28, 48, 48, '<circle cx="106" cy="52" r="18" fill="#3B719F"/>')}
  {_img(tam_uri, 140, 28, 52, 48, '<circle cx="166" cy="52" r="18" fill="#4C9689"/>')}
  <text x="111" y="92" text-anchor="middle" font-size="7.0" fill="#1A1A1A">Sorted tumor, CD8+ T &amp; TAM lineages</text>

  <line x1="210" y1="62" x2="234" y2="62" stroke="#334155" stroke-width="1.1"/>
  <polygon points="234,59 240,62 234,65" fill="#334155"/>

  <rect x="244" y="21" width="194" height="82" rx="5" fill="#F4F9FC" stroke="#93C5FD" stroke-width="0.9"/>
  <text x="341" y="42" text-anchor="middle" font-size="7.5" fill="#3B719F">Lineage-Resolved DE &amp; GSEA</text>
  <text x="341" y="57" text-anchor="middle" font-size="6.9" fill="#1A1A1A">Multi-cluster banded log2FC (FDR &lt; 0.05)</text>
  <text x="341" y="71" text-anchor="middle" font-size="6.9" fill="#59636E">Leading-edge IFN-gamma vs OXPHOS switch</text>
  <text x="341" y="85" text-anchor="middle" font-size="6.8" fill="#59636E">Orthogonal module correlation verification</text>

  <line x1="444" y1="62" x2="468" y2="62" stroke="#334155" stroke-width="1.1"/>
  <polygon points="468,59 474,62 468,65" fill="#334155"/>

  <rect x="478" y="21" width="190" height="82" rx="5" fill="#FDF6F5" stroke="#E2B4AF" stroke-width="0.9"/>
  <text x="573" y="42" text-anchor="middle" font-size="7.5" fill="#B8322A">Dual-Triangle Systems Synthesis</text>
  <text x="573" y="57" text-anchor="middle" font-size="6.9" fill="#1A1A1A">Upper: Spearman co-regulation matrix</text>
  <text x="573" y="71" text-anchor="middle" font-size="6.9" fill="#1A1A1A">Lower: Orthogonal -log10(P) support</text>
  <text x="573" y="85" text-anchor="middle" font-size="6.8" fill="#59636E">Zero-redundancy publication plate</text>
</svg>
"""
    p = Path(out_svg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(svg, encoding="utf-8")
    return p


def render_pancancer_multiomics_workflow_svg(
    out_svg: str | Path,
    *,
    width_mm: float = 180.0,
    height_mm: float = 35.0,
    panel_tag: str = "a",
    header_title: str = "Pan-Cancer Single-Nucleus Chromatin & Multi-Omic Cohort Architecture",
    n_pieces: int = 225,
    n_cancers: int = 11,
    snatac_n: int = 225,
    snrna_n: int = 206,
    wes_t_n: int = 176,
    wes_n_n: int = 121,
    top_cancers_line: str = "ccRCC (29) · PDAC (28) · HNSCC (23) · CRC (22) · SKCM (22) · GBM (20)",
    other_cancers_line: str = "BRCA (26) · CESC (15) · MM (14) · UCEC (11) · OV (10) · CEAD (5)",
    icon_paths: dict[str, Path] | None = None,
) -> Path:
    """Render a crisp Nature-editorial pan-cancer multi-omics cohort schematic in pure vector SVG + 2.5D sprites."""
    w = width_mm * MM_TO_PX
    h = height_mm * MM_TO_PX
    icons = icon_paths or {}
    liver_uri = _svg_data_uri(icons.get("human_liver_hcc_25d"))
    lung_uri = _svg_data_uri(icons.get("pdl1_cells_25d"))
    tumor_uri = _svg_data_uri(icons.get("tumor_25d"))
    drop_uri = _svg_data_uri(icons.get("single_cell_droplet_25d"))
    slide_uri = _svg_data_uri(icons.get("visium_spatial_slide_25d"))

    def _img(uri: str | None, x: float, y: float, iw: float, ih: float, fallback: str) -> str:
        if uri:
            return f'<image href="{uri}" x="{x:.1f}" y="{y:.1f}" width="{iw:.1f}" height="{ih:.1f}" preserveAspectRatio="xMidYMid meet"/>'
        return fallback

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{height_mm}mm" viewBox="0 0 {w:.1f} {h:.1f}">
  <style>text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}</style>
  <rect width="100%" height="100%" fill="#FFFFFF"/>
  <text x="4" y="12.5" font-size="11.5" font-weight="bold" fill="#1A1A1A">{_esc(panel_tag)}</text>
  <text x="20" y="12.5" font-size="8.2" fill="#1A1A1A">{_esc(header_title)}</text>

  <!-- Stage 1: Pan-Cancer Tumor & Normal Cohort -->
  <rect x="14" y="20" width="208" height="96" rx="4" fill="#FAFAFA" stroke="#CBD5E1" stroke-width="0.65"/>
  <rect x="14" y="20" width="208" height="2.4" rx="1" fill="#3B719F"/>
  {_img(liver_uri, 24, 27, 46, 42, '<ellipse cx="47" cy="48" rx="16" ry="12" fill="#D47A6A"/>')}
  {_img(tumor_uri, 95, 27, 46, 42, '<circle cx="118" cy="48" r="15" fill="#3B719F"/>')}
  {_img(lung_uri, 166, 27, 46, 42, '<circle cx="189" cy="48" r="15" fill="#4C9689"/>')}
  <text x="118" y="82.5" text-anchor="middle" font-size="7.6" font-weight="bold" fill="#0F172A">{n_pieces} tissue pieces · {n_cancers} cancer types</text>
  <text x="118" y="94.5" text-anchor="middle" font-size="6.4" fill="#334155">{_esc(top_cancers_line)}</text>
  <text x="118" y="106.0" text-anchor="middle" font-size="6.4" fill="#475569">{_esc(other_cancers_line)}</text>

  <line x1="227" y1="68" x2="245" y2="68" stroke="#475569" stroke-width="0.95"/>
  <polygon points="245,65.5 251,68 245,70.5" fill="#475569"/>

  <!-- Stage 2: Paired Multi-Omic Profiling -->
  <rect x="255" y="20" width="194" height="96" rx="4" fill="#FAFAFA" stroke="#CBD5E1" stroke-width="0.65"/>
  <rect x="255" y="20" width="194" height="2.4" rx="1" fill="#2E8B7A"/>
  {_img(drop_uri, 263, 27, 54, 44, '<rect x="267" y="33" width="44" height="32" fill="#DBEAFE"/>')}
  {_img(slide_uri, 324, 29, 50, 40, '<rect x="328" y="33" width="42" height="32" fill="#E0F2FE"/>')}
  <text x="383" y="39" font-size="7.1" fill="#0F172A">snATAC: {snatac_n}</text>
  <text x="383" y="51" font-size="7.1" fill="#0F172A">snRNA: {snrna_n}</text>
  <text x="383" y="63" font-size="7.1" fill="#0F172A">WES-T: {wes_t_n}</text>
  <text x="383" y="75" font-size="7.1" fill="#475569">WES-N: {wes_n_n}</text>
  <text x="352" y="94.5" text-anchor="middle" font-size="7.6" font-weight="bold" fill="#0F172A">Matched multi-omic profiling</text>
  <text x="352" y="106.0" text-anchor="middle" font-size="6.4" fill="#475569">Single-nucleus chromatin, RNA &amp; bulk exome</text>

  <line x1="454" y1="68" x2="472" y2="68" stroke="#475569" stroke-width="0.95"/>
  <polygon points="472,65.5 478,68 472,70.5" fill="#475569"/>

  <!-- Stage 3: Integrative Epigenomic & Clinical Outputs -->
  <rect x="482" y="20" width="188" height="96" rx="4" fill="#FAFAFA" stroke="#CBD5E1" stroke-width="0.65"/>
  <rect x="482" y="20" width="188" height="2.4" rx="1" fill="#C83E37"/>
  <text x="576" y="36" text-anchor="middle" font-size="7.6" font-weight="bold" fill="#0F172A">Epigenetic Transition Outputs</text>
  <rect x="492" y="44" width="4" height="14" rx="1" fill="#3B719F"/>
  <text x="502" y="53.8" font-size="7.1" fill="#0F172A">CRE atlas &amp; lineage markers (Fig. 1b–e)</text>
  <rect x="492" y="66" width="4" height="14" rx="1" fill="#2E8B7A"/>
  <text x="502" y="75.8" font-size="7.1" fill="#0F172A">Normal vs tumour TF regulons (Fig. 3)</text>
  <rect x="492" y="88" width="4" height="14" rx="1" fill="#C83E37"/>
  <text x="502" y="97.8" font-size="7.1" fill="#0F172A">Drivers, CRE loops &amp; TCGA KM (Fig. 5)</text>
</svg>
"""
    p = Path(out_svg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(svg, encoding="utf-8")
    return p


def render_shared_legend_svg(
    out_svg: str | Path,
    *,
    groups: list[tuple[str, list[tuple[str, str]]]],
    width_mm: float = 180.0,
    height_mm: float = 8.5,
) -> Path:
    """Render a compact plate-level shared legend strip in pure vector SVG to eliminate per-panel legend clutter."""
    w = width_mm * MM_TO_PX
    h = height_mm * MM_TO_PX
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm}mm" height="{height_mm}mm" viewBox="0 0 {w:.1f} {h:.1f}">',
        '  <style>text { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }</style>',
        '  <rect width="100%" height="100%" fill="#FFFFFF"/>',
    ]
    cx = 6.0
    cy = h * 0.55
    for g_title, items in groups:
        if g_title:
            parts.append(f'  <text x="{cx:.1f}" y="{cy:.1f}" font-size="7.0" font-weight="bold" fill="#1A1A1A" dominant-baseline="middle">{_esc(g_title)}:</text>')
            cx += len(g_title) * 4.3 + 9.0
        for lbl, col in items:
            parts.append(f'  <rect x="{cx:.1f}" y="{cy - 3.6:.1f}" width="7.2" height="7.2" rx="1" fill="{_esc(col)}" stroke="#CBD5E1" stroke-width="0.35"/>')
            cx += 9.8
            parts.append(f'  <text x="{cx:.1f}" y="{cy:.1f}" font-size="6.9" fill="#1A1A1A" dominant-baseline="middle">{_esc(lbl)}</text>')
            cx += len(lbl) * 3.9 + 11.0
        cx += 10.0
    parts.append("</svg>")
    p = Path(out_svg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return p


def compose_nature_plate(
    rows: list[list[dict[str, Any]]],
    out_pdf: str | Path,
    out_png: str | Path,
    *,
    work_dir: str | Path,
    width_mm: float = 180.0,
    row_spacing_mm: float = 1.2,
    col_gutter_mm: float = 1.0,
    shared_legend_svg: str | Path | None = None,
    legend_position: str = "top",
    dpi: int = 300,
) -> dict[str, Any]:
    """Declarative Nature 180 mm plate composer enforcing tight grid packing and optional shared legend strip."""
    stack_items: list[str] = []
    if shared_legend_svg and legend_position == "top":
        stack_items.append(f'  image("{Path(shared_legend_svg).name}", width: {width_mm:.2f}mm),')
    for row in rows:
        if len(row) == 1:
            spec_r = row[0]
            w_r = float(spec_r.get("width_mm", width_mm))
            stack_items.append(f'  image("{Path(spec_r["svg"]).name}", width: {w_r:.2f}mm),')
        else:
            cols_str = ", ".join(f'{float(c["width_mm"]):.2f}mm' for c in row)
            imgs = "\n".join(f'    image("{Path(c["svg"]).name}", width: {float(c["width_mm"]):.2f}mm),' for c in row)
            stack_items.append(f"  grid(columns: ({cols_str}), gutter: {col_gutter_mm:.2f}mm,\n{imgs}\n  ),")
    if shared_legend_svg and legend_position == "bottom":
        stack_items.append(f'  image("{Path(shared_legend_svg).name}", width: {width_mm:.2f}mm),')
    typ_body = f"#stack(dir: ttb, spacing: {row_spacing_mm:.2f}mm,\n" + "\n".join(stack_items) + "\n)"
    return compose_typst_plate(
        typ_body,
        out_pdf,
        out_png,
        work_dir=work_dir,
        width_mm=width_mm,
        height_mm=None,
        dpi=dpi,
    )
