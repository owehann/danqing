"""Publication Three-Line Table Studio with Inline Vector Micro-Graphics (`danqing.table_micrographics`).

Implements compact publication-ready booktabs tables supporting:
- `text` / `numeric` standard columns
- `ci_forest`: inline 95% confidence interval whisker + diamond point + null reference line
- `progress_bar`: normalized inline bar track + OKLCH semantic fill
- `quantile_heatcell`: OKLCH tinted heatmap cell with APCA >= 45 contrast (`optimal_cell_text_hex`)

Exports:
1. `render_micrographic_table_svg()`: editable vector SVG verified via `inspect_svg_canvas()`.
2. `export_micrographic_table_latex()`: Nature/Cell-ready `booktabs` + `\tikz` LaTeX table.
3. `export_micrographic_table_docx()`: compact three-line `.docx` Word table with inline 300-DPI PNG strips.
"""
from __future__ import annotations

import csv
import html
import io
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from .color_science import interpolate_oklch_lut, optimal_cell_text_hex, srgb01_to_hex
from .svg_canvas_forensics import inspect_svg_canvas
from .visual_hygiene import _humanize_identifier, load_label_glossary
from .visual_kb import load_entity_color_registry


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _resolve_col_ranges(columns: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    ranges: dict[str, tuple[float, float]] = {}
    for col in columns:
        key = str(col["key"])
        ctype = str(col.get("type") or "text")
        if ctype == "ci_forest":
            vals: list[float] = []
            for r in rows:
                v = r.get(key)
                if isinstance(v, dict):
                    for fld in ("low", "mean", "high"):
                        if isinstance(v.get(fld), (int, float)):
                            vals.append(float(v[fld]))
            lo = float(col.get("min_val") if col.get("min_val") is not None else (min(vals) if vals else 0.0))
            hi = float(col.get("max_val") if col.get("max_val") is not None else (max(vals) if vals else 2.0))
            null_v = float(col.get("null_value") if col.get("null_value") is not None else 1.0)
            lo = min(lo, null_v)
            hi = max(hi, null_v)
            if abs(hi - lo) < 1e-9:
                hi = lo + 1.0
            pad = 0.08 * (hi - lo)
            ranges[key] = (lo - pad, hi + pad)
        elif ctype in ("progress_bar", "quantile_heatcell"):
            vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]
            lo = float(col.get("min_val") if col.get("min_val") is not None else 0.0)
            hi = float(col.get("max_val") if col.get("max_val") is not None else (max(vals) if vals else 1.0))
            if abs(hi - lo) < 1e-9:
                hi = lo + 1.0
            ranges[key] = (lo, hi)
    return ranges


def _heatcell_rgb_and_hex(val: float, lo: float, hi: float, stops: list[str] | None = None) -> tuple[Any, str]:
    t = _clamp01((val - lo) / max(1e-9, hi - lo))
    palette = stops or ["#F4EFE6", "#E29D52", "#2A7B6F"]
    lut = interpolate_oklch_lut(palette, n=101)
    idx = min(100, max(0, int(round(t * 100))))
    rgb_arr = lut[idx]
    hex_str = srgb01_to_hex(tuple(float(c) for c in rgb_arr))
    return rgb_arr, hex_str


def _heatcell_hex(val: float, lo: float, hi: float, stops: list[str] | None = None) -> str:
    _, hex_str = _heatcell_rgb_and_hex(val, lo, hi, stops)
    return hex_str


def render_micrographic_table_svg(
    table_spec: dict[str, Any],
    output_svg_path: str | Path,
    *,
    width_in: float = 7.2,
    font_pt: float = 7.5,
    nomenclature_profile: str = "P3_JOURNAL_PRINT_FIG",
) -> dict[str, Any]:
    """Render a compact three-line booktabs table with inline micro-graphics into audited vector SVG."""
    columns = list(table_spec.get("columns") or [])
    rows = list(table_spec.get("rows") or [])
    title = str(table_spec.get("title") or "").strip()
    footnote = str(table_spec.get("footnote") or "").strip()

    w_pt = float(width_in) * 72.0
    pad_x = 12.0
    usable_w = w_pt - 2.0 * pad_x
    title_h = 24.0 if title else 8.0
    header_h = 22.0
    row_h = 21.0
    foot_h = 18.0 if footnote else 10.0
    h_pt = title_h + header_h + max(1, len(rows)) * row_h + foot_h + 6.0

    # Allocate column widths
    raw_weights = [
        float(c.get("width_weight") or (1.8 if c.get("type") in ("ci_forest", "progress_bar") else 1.0))
        for c in columns
    ]
    total_w_wt = max(1e-6, sum(raw_weights))
    col_widths = [usable_w * (wt / total_w_wt) for wt in raw_weights]
    col_x0s: list[float] = []
    acc_x = pad_x
    for cw in col_widths:
        col_x0s.append(acc_x)
        acc_x += cw

    ranges = _resolve_col_ranges(columns, rows)
    top_rule_y = title_h
    mid_rule_y = title_h + header_h
    bot_rule_y = mid_rule_y + max(1, len(rows)) * row_h

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_pt:.2f}pt" height="{h_pt:.2f}pt" viewBox="0 0 {w_pt:.2f} {h_pt:.2f}">',
        f'<rect x="0" y="0" width="{w_pt:.2f}" height="{h_pt:.2f}" fill="#FFFFFF"/>',
    ]

    if title:
        svg.append(
            f'<text x="{pad_x:.2f}" y="16.0" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{font_pt + 1.5:.1f}pt" font-weight="bold" fill="#000000" text-anchor="start">'
            f'{html.escape(title)}</text>'
        )

    # Top & Mid booktabs rules
    svg.append(f'<line x1="{pad_x:.2f}" y1="{top_rule_y:.2f}" x2="{w_pt - pad_x:.2f}" y2="{top_rule_y:.2f}" stroke="#000000" stroke-width="1.35"/>')
    svg.append(f'<line x1="{pad_x:.2f}" y1="{mid_rule_y:.2f}" x2="{w_pt - pad_x:.2f}" y2="{mid_rule_y:.2f}" stroke="#000000" stroke-width="0.75"/>')

    # Column headers
    for c, cx0, cw in zip(columns, col_x0s, col_widths):
        ctype = str(c.get("type") or "text")
        align = "start" if ctype in ("text", "ci_forest", "progress_bar") else "end"
        tx = (cx0 + 4.0) if align == "start" else (cx0 + cw - 4.0)
        hy = top_rule_y + 14.5
        svg.append(
            f'<text x="{tx:.2f}" y="{hy:.2f}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{font_pt:.1f}pt" font-weight="bold" fill="#000000" text-anchor="{align}">'
            f'{html.escape(str(c.get("header") or c["key"]))}</text>'
        )

    # Data rows
    for r_idx, row in enumerate(rows):
        ry0 = mid_rule_y + r_idx * row_h
        ry_mid = ry0 + 0.5 * row_h
        ry_txt = ry0 + 13.8
        if r_idx % 2 == 1:
            svg.append(f'<rect x="{pad_x:.2f}" y="{ry0:.2f}" width="{usable_w:.2f}" height="{row_h:.2f}" fill="#F8FAFC"/>')

        for col, cx0, cw in zip(columns, col_x0s, col_widths):
            key = str(col["key"])
            ctype = str(col.get("type") or "text")
            val = row.get(key)

            if ctype == "ci_forest" and isinstance(val, dict):
                lo_r, hi_r = ranges[key]
                null_v = float(col.get("null_value") if col.get("null_value") is not None else 1.0)
                col_hex = str(col.get("color") or row.get("color") or "#2A7B6F")
                # Left slot for micro-forest plot, right slot strictly clear for numeric CI text
                text_slot_w = min(cw * 0.48, 66.0)
                plot_x0 = cx0 + 4.0
                plot_x1 = max(plot_x0 + 26.0, cx0 + cw - text_slot_w - 8.0)

                def _mx(v: float) -> float:
                    return plot_x0 + _clamp01((v - lo_r) / max(1e-9, hi_r - lo_r)) * (plot_x1 - plot_x0)

                nx = _mx(null_v)
                lx = _mx(float(val.get("low", val.get("mean", null_v))))
                mx = _mx(float(val.get("mean", null_v)))
                hx = _mx(float(val.get("high", val.get("mean", null_v))))
                svg.append(f'<line x1="{nx:.2f}" y1="{ry0+3:.2f}" x2="{nx:.2f}" y2="{ry0+row_h-3:.2f}" stroke="#94A3B8" stroke-width="0.7" stroke-dasharray="2,2"/>')
                svg.append(f'<line x1="{lx:.2f}" y1="{ry_mid:.2f}" x2="{hx:.2f}" y2="{ry_mid:.2f}" stroke="{col_hex}" stroke-width="1.35"/>')
                svg.append(f'<circle cx="{mx:.2f}" cy="{ry_mid:.2f}" r="2.6" fill="{col_hex}"/>')
                lbl = f"{float(val.get('mean', 0.0)):.2f} [{float(val.get('low', 0.0)):.2f}, {float(val.get('high', 0.0)):.2f}]"
                svg.append(
                    f'<text x="{cx0 + cw - 4.0:.2f}" y="{ry_txt:.2f}" font-family="Arial, Helvetica, sans-serif" '
                    f'font-size="{font_pt:.1f}pt" fill="#000000" text-anchor="end">{html.escape(lbl)}</text>'
                )

            elif ctype == "progress_bar" and isinstance(val, (int, float)):
                lo_r, hi_r = ranges[key]
                frac = _clamp01((float(val) - lo_r) / max(1e-9, hi_r - lo_r))
                col_hex = str(col.get("color") or "#4E79A7")
                text_slot_w = 34.0
                bar_x0 = cx0 + 4.0
                bar_w = max(24.0, cw - text_slot_w - 12.0)
                bar_y0 = ry_mid - 4.0
                svg.append(f'<rect x="{bar_x0:.2f}" y="{bar_y0:.2f}" width="{bar_w:.2f}" height="8.0" rx="2" fill="#E9EEF3"/>')
                svg.append(f'<rect x="{bar_x0:.2f}" y="{bar_y0:.2f}" width="{max(1.0, bar_w * frac):.2f}" height="8.0" rx="2" fill="{col_hex}"/>')
                fmt = str(col.get("fmt") or "{:.1f}")
                lbl = fmt.format(float(val))
                svg.append(
                    f'<text x="{cx0 + cw - 4.0:.2f}" y="{ry_txt:.2f}" font-family="Arial, Helvetica, sans-serif" '
                    f'font-size="{font_pt:.1f}pt" fill="#000000" text-anchor="end">{html.escape(lbl)}</text>'
                )

            elif ctype == "quantile_heatcell" and isinstance(val, (int, float)):
                lo_r, hi_r = ranges[key]
                bg_rgb, bg_hex = _heatcell_rgb_and_hex(float(val), lo_r, hi_r, col.get("stops"))
                fg_hex = optimal_cell_text_hex(bg_rgb)
                svg.append(
                    f'<rect x="{cx0 + 2.0:.2f}" y="{ry0 + 2.0:.2f}" width="{max(4.0, cw - 4.0):.2f}" '
                    f'height="{row_h - 4.0:.2f}" rx="2" fill="{bg_hex}"/>'
                )
                fmt = str(col.get("fmt") or "{:.2f}")
                lbl = fmt.format(float(val))
                svg.append(
                    f'<text x="{cx0 + cw - 6.0:.2f}" y="{ry_txt:.2f}" font-family="Arial, Helvetica, sans-serif" '
                    f'font-size="{font_pt:.1f}pt" fill="{fg_hex}" text-anchor="end">{html.escape(lbl)}</text>'
                )

            else:
                txt_s = "" if val is None else str(val)
                if ctype == "numeric" and isinstance(val, (int, float)):
                    fmt = str(col.get("fmt") or "{:.2f}")
                    txt_s = fmt.format(float(val))
                    align = "end"
                    tx = cx0 + cw - 4.0
                else:
                    align = "start"
                    tx = cx0 + 4.0
                svg.append(
                    f'<text x="{tx:.2f}" y="{ry_txt:.2f}" font-family="Arial, Helvetica, sans-serif" '
                    f'font-size="{font_pt:.1f}pt" fill="#000000" text-anchor="{align}">{html.escape(txt_s)}</text>'
                )

    svg.append(f'<line x1="{pad_x:.2f}" y1="{bot_rule_y:.2f}" x2="{w_pt - pad_x:.2f}" y2="{bot_rule_y:.2f}" stroke="#000000" stroke-width="1.35"/>')
    if footnote:
        svg.append(
            f'<text x="{pad_x:.2f}" y="{bot_rule_y + 12.5:.2f}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{max(7.0, font_pt - 0.5):.1f}pt" fill="#475569" text-anchor="start">'
            f'{html.escape(footnote)}</text>'
        )
    svg.append("</svg>")

    out_p = Path(output_svg_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(svg), encoding="utf-8")

    manifest = inspect_svg_canvas(
        out_p,
        target_width_in=width_in,
        min_eff_pt=min(7.0, font_pt),
        nomenclature_profile=nomenclature_profile,
    )
    return {
        "schema_version": "danqing.table_micrographics_svg.v1.0",
        "svg_path": str(out_p),
        "strict_passed": bool(manifest.get("strict_passed")),
        "svg_manifest": manifest,
    }


def export_micrographic_table_latex(table_spec: dict[str, Any]) -> str:
    """Export publication LaTeX (`booktabs` + inline `tikz`) table code."""
    columns = list(table_spec.get("columns") or [])
    rows = list(table_spec.get("rows") or [])
    title = str(table_spec.get("title") or "").strip()
    ranges = _resolve_col_ranges(columns, rows)

    col_spec = "".join("r" if c.get("type") in ("numeric", "quantile_heatcell") else "l" for c in columns)
    lines: list[str] = [
        "% Requires \\usepackage{booktabs,tikz,colortbl}",
        "\\begin{table}[htbp]",
        "\\centering",
    ]
    if title:
        lines.append(f"\\caption{{{title}}}")
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\toprule")
    lines.append(" & ".join(f"\\textbf{{{c.get('header') or c['key']}}}" for c in columns) + " \\\\")
    lines.append("\\midrule")

    for r in rows:
        cells: list[str] = []
        for col in columns:
            key = str(col["key"])
            ctype = str(col.get("type") or "text")
            val = r.get(key)
            if ctype == "ci_forest" and isinstance(val, dict):
                lo_r, hi_r = ranges[key]
                null_v = float(col.get("null_value") if col.get("null_value") is not None else 1.0)
                nx = round(_clamp01((null_v - lo_r) / max(1e-9, hi_r - lo_r)) * 1.4, 3)
                lx = round(_clamp01((float(val.get("low", null_v)) - lo_r) / max(1e-9, hi_r - lo_r)) * 1.4, 3)
                mx = round(_clamp01((float(val.get("mean", null_v)) - lo_r) / max(1e-9, hi_r - lo_r)) * 1.4, 3)
                hx = round(_clamp01((float(val.get("high", null_v)) - lo_r) / max(1e-9, hi_r - lo_r)) * 1.4, 3)
                lbl = f"{float(val.get('mean', 0.0)):.2f} [{float(val.get('low', 0.0)):.2f}, {float(val.get('high', 0.0)):.2f}]"
                cells.append(
                    f"\\tikz[baseline=-0.5ex]{{\\draw[gray,densely dashed] ({nx}, -0.14)--({nx}, 0.14); "
                    f"\\draw[thick] ({lx},0)--({hx},0); \\fill ({mx},0) circle (1.5pt);}} {lbl}"
                )
            elif ctype == "progress_bar" and isinstance(val, (int, float)):
                lo_r, hi_r = ranges[key]
                w = round(_clamp01((float(val) - lo_r) / max(1e-9, hi_r - lo_r)) * 1.2, 3)
                fmt = str(col.get("fmt") or "{:.1f}")
                cells.append(
                    f"\\tikz[baseline=-0.3ex]{{\\fill[black!10] (0,0) rectangle (1.2,0.18); "
                    f"\\fill[teal!75!black] (0,0) rectangle ({w},0.18);}} {fmt.format(float(val))}"
                )
            elif ctype == "quantile_heatcell" and isinstance(val, (int, float)):
                lo_r, hi_r = ranges[key]
                bg = _heatcell_hex(float(val), lo_r, hi_r, col.get("stops")).lstrip("#")
                fmt = str(col.get("fmt") or "{:.2f}")
                cells.append(f"\\cellcolor[HTML]{{{bg}}} {fmt.format(float(val))}")
            else:
                cells.append("" if val is None else str(val))
        lines.append(" & ".join(cells) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines) + "\n"


def _render_ci_strip_png(mean: float, low: float, high: float, lo_r: float, hi_r: float, null_v: float, color_hex: str) -> bytes:
    w, h = 240, 36
    im = Image.new("RGB", (w, h), (255, 255, 255))
    dr = ImageDraw.Draw(im)

    def _px(v: float) -> int:
        return int(round(10 + _clamp01((v - lo_r) / max(1e-9, hi_r - lo_r)) * (w - 20)))

    nx, lx, mx, hx = _px(null_v), _px(low), _px(mean), _px(high)
    dr.line([(nx, 4), (nx, h - 4)], fill=(148, 163, 184), width=2)
    rgb = tuple(int(color_hex.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) if len(color_hex.lstrip("#")) == 6 else (42, 123, 111)
    dr.line([(lx, h // 2), (hx, h // 2)], fill=rgb, width=4)
    dr.ellipse([(mx - 6, h // 2 - 6), (mx + 6, h // 2 + 6)], fill=rgb)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _render_bar_strip_png(frac: float, color_hex: str) -> bytes:
    w, h = 220, 28
    im = Image.new("RGB", (w, h), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    dr.rectangle([(6, 6), (w - 6, h - 6)], fill=(233, 238, 243))
    rgb = tuple(int(color_hex.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) if len(color_hex.lstrip("#")) == 6 else (78, 121, 167)
    fill_x = max(8, int(round(6 + _clamp01(frac) * (w - 12))))
    dr.rectangle([(6, 6), (fill_x, h - 6)], fill=rgb)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _set_cell_borders(cell: Any, *, top: str | None = None, bottom: str | None = None) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_borders = OxmlElement("w:tcBorders")
    for side, spec in (("top", top), ("bottom", bottom), ("left", None), ("right", None)):
        el = OxmlElement(f"w:{side}")
        if spec:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), spec)
            el.set(qn("w:color"), "000000")
        else:
            el.set(qn("w:val"), "nil")
        tc_borders.append(el)
    tc_pr.append(tc_borders)


def _set_cell_shading(cell: Any, hex_rgb: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hex_rgb.lstrip("#"))
    tc_pr.append(shd)


def export_micrographic_table_docx(
    table_spec: dict[str, Any],
    output_docx_path: str | Path,
) -> Path:
    """Export compact three-line Word `.docx` table with inline micro-graphic PNG strips."""
    columns = list(table_spec.get("columns") or [])
    rows = list(table_spec.get("rows") or [])
    title = str(table_spec.get("title") or "").strip()
    ranges = _resolve_col_ranges(columns, rows)

    doc = Document()
    if title:
        p = doc.add_paragraph()
        r = p.add_run(title)
        r.bold = True
        r.font.name = "Arial"
        r.font.size = Pt(10.0)

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(columns))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    for c_idx, col in enumerate(columns):
        cell = tbl.cell(0, c_idx)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_borders(cell, top="12", bottom="6")
        run = cell.paragraphs[0].add_run(str(col.get("header") or col["key"]))
        run.bold = True
        run.font.name = "Arial"
        run.font.size = Pt(8.5)

    for r_idx, row in enumerate(rows, start=1):
        is_last = r_idx == len(rows)
        for c_idx, col in enumerate(columns):
            key = str(col["key"])
            ctype = str(col.get("type") or "text")
            val = row.get(key)
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_borders(cell, bottom="12" if is_last else None)
            para = cell.paragraphs[0]
            para.paragraph_format.space_before = Pt(1)
            para.paragraph_format.space_after = Pt(1)

            if ctype == "ci_forest" and isinstance(val, dict):
                lo_r, hi_r = ranges[key]
                null_v = float(col.get("null_value") if col.get("null_value") is not None else 1.0)
                col_hex = str(col.get("color") or "#2A7B6F")
                png_b = _render_ci_strip_png(
                    float(val.get("mean", null_v)),
                    float(val.get("low", null_v)),
                    float(val.get("high", null_v)),
                    lo_r,
                    hi_r,
                    null_v,
                    col_hex,
                )
                run_img = para.add_run()
                run_img.add_picture(io.BytesIO(png_b), width=Inches(0.95))
                run_txt = para.add_run(f" {float(val.get('mean', 0.0)):.2f}")
                run_txt.font.name = "Arial"
                run_txt.font.size = Pt(8.0)
            elif ctype == "progress_bar" and isinstance(val, (int, float)):
                lo_r, hi_r = ranges[key]
                frac = _clamp01((float(val) - lo_r) / max(1e-9, hi_r - lo_r))
                png_b = _render_bar_strip_png(frac, str(col.get("color") or "#4E79A7"))
                run_img = para.add_run()
                run_img.add_picture(io.BytesIO(png_b), width=Inches(0.85))
                fmt = str(col.get("fmt") or "{:.1f}")
                run_txt = para.add_run(" " + fmt.format(float(val)))
                run_txt.font.name = "Arial"
                run_txt.font.size = Pt(8.0)
            elif ctype == "quantile_heatcell" and isinstance(val, (int, float)):
                lo_r, hi_r = ranges[key]
                bg_rgb, bg_hex = _heatcell_rgb_and_hex(float(val), lo_r, hi_r, col.get("stops"))
                fg_hex = optimal_cell_text_hex(bg_rgb).lstrip("#")
                _set_cell_shading(cell, bg_hex)
                fmt = str(col.get("fmt") or "{:.2f}")
                run = para.add_run(fmt.format(float(val)))
                run.font.name = "Arial"
                run.font.size = Pt(8.0)
                run.font.color.rgb = RGBColor.from_string(fg_hex)
            else:
                txt_s = "" if val is None else str(val)
                if ctype == "numeric" and isinstance(val, (int, float)):
                    txt_s = str(col.get("fmt") or "{:.2f}").format(float(val))
                run = para.add_run(txt_s)
                run.font.name = "Arial"
                run.font.size = Pt(8.0)

    out_p = Path(output_docx_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_p))
    return out_p


def normalize_raw_table_to_micrographic_spec(
    raw_table: dict[str, Any] | str | Path,
    *,
    glossary: dict[str, str] | str | Path | None = None,
    registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convert raw summary CSV/JSON tables with snake_case/CI triplets into publication micrographic specs."""
    active_glossary = load_label_glossary(glossary)
    _ = load_entity_color_registry(registry_path)
    stage_re = re.compile(
        r"^(?:Stage\s+\d+[A-Za-z]?(?:\s+Controls?)?:|Bio-\d+:|Control\s+[A-Z]:|Track\s+[A-Za-z0-9]+:|Step\s+[A-Za-z]\d+:)\s*",
        re.IGNORECASE,
    )

    def _clean_text(s: Any) -> str:
        txt = stage_re.sub("", str(s or "").strip())
        for tok in re.findall(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b", txt):
            txt = txt.replace(tok, _humanize_identifier(tok, active_glossary))
        txt = re.sub(r"\bp_adj\s*=", "Padj =", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\bp_val\s*=", "P =", txt, flags=re.IGNORECASE)
        txt = txt.replace("->", "→").replace(">=", "≥").replace("<=", "≤")
        return txt.strip()

    if isinstance(raw_table, (str, Path)):
        tp = Path(raw_table).expanduser().resolve()
        if tp.suffix.lower() in (".csv", ".tsv"):
            delim = "\t" if tp.suffix.lower() == ".tsv" else ","
            with tp.open("r", encoding="utf-8", errors="replace") as f:
                raw_rows = list(csv.DictReader(f, delimiter=delim))
            raw_obj: dict[str, Any] = {
                "title": _humanize_identifier(tp.stem, active_glossary),
                "rows": raw_rows,
            }
        else:
            raw_obj = json.loads(tp.read_text(encoding="utf-8"))
    else:
        raw_obj = dict(raw_table)

    raw_rows_in = list(raw_obj.get("rows") or [])
    if not raw_rows_in:
        return {"title": _clean_text(raw_obj.get("title")), "footnote": _clean_text(raw_obj.get("footnote")), "columns": [], "rows": []}

    keys = list(raw_obj.get("column_order") or raw_rows_in[0].keys())
    consumed: set[str] = set()
    columns: list[dict[str, Any]] = []

    def _try_float(v: Any) -> float | None:
        if isinstance(v, bool) or v is None:
            return None
        try:
            return float(str(v).strip())
        except ValueError:
            return None

    # Identify CI triplet (e.g., odds_ratio / hazard_ratio / mean + ci_low/low + ci_high/high)
    ci_est_key = next(
        (k for k in keys if k.lower() in ("odds_ratio", "hazard_ratio", "estimate", "mean", "or", "hr", "beta")),
        None,
    )
    ci_lo_key = next((k for k in keys if k.lower() in ("ci_low", "ci_lo", "low", "lower")), None)
    ci_hi_key = next((k for k in keys if k.lower() in ("ci_high", "ci_hi", "high", "upper")), None)
    has_ci = bool(ci_est_key and ci_lo_key and ci_hi_key)

    for k in keys:
        if k in consumed:
            continue
        k_low = k.lower()
        if has_ci and k == ci_est_key:
            consumed.update({ci_est_key, ci_lo_key, ci_hi_key})  # type: ignore[arg-type]
            is_ratio = any(tok in k_low for tok in ("ratio", "or", "hr"))
            hdr = "Odds Ratio (95% CI)" if "odds" in k_low or k_low == "or" else ("Hazard Ratio (95% CI)" if "hazard" in k_low or k_low == "hr" else f"{_humanize_identifier(k, active_glossary)} (95% CI)")
            columns.append({
                "key": "__ci_forest__",
                "header": hdr,
                "type": "ci_forest",
                "null_value": 1.0 if is_ratio else 0.0,
                "color": "#2A7B6F",
                "width_weight": 2.0,
            })
            continue
        if has_ci and k in (ci_lo_key, ci_hi_key):
            continue

        nums = [_try_float(r.get(k)) for r in raw_rows_in]
        num_vals = [v for v in nums if v is not None]
        is_all_num = len(num_vals) == len(raw_rows_in)
        if not is_all_num:
            columns.append({
                "key": k,
                "header": _humanize_identifier(k, active_glossary),
                "type": "text",
                "width_weight": 1.65 if len(columns) == 0 else 1.15,
            })
        elif any(tok in k_low for tok in ("score", "pct", "percent", "rate", "coverage")):
            mx = max(num_vals) if num_vals else 100.0
            columns.append({
                "key": k,
                "header": _humanize_identifier(k, active_glossary),
                "type": "progress_bar",
                "min_val": 0.0,
                "max_val": 100.0 if mx > 1.5 else 1.0,
                "color": "#4E79A7",
                "fmt": "{:.1f}" if mx > 1.5 else "{:.2f}",
                "width_weight": 1.5,
            })
        else:
            columns.append({
                "key": k,
                "header": _humanize_identifier(k, active_glossary),
                "type": "quantile_heatcell",
                "stops": ["#F4EFE6", "#E29D52", "#2A7B6F"],
                "fmt": "{:.2f}",
                "width_weight": 0.95,
            })

    norm_rows: list[dict[str, Any]] = []
    for r in raw_rows_in:
        nr: dict[str, Any] = {}
        for col in columns:
            ck = col["key"]
            ctype = col["type"]
            if ck == "__ci_forest__" and ci_est_key and ci_lo_key and ci_hi_key:
                nr[ck] = {
                    "mean": _try_float(r.get(ci_est_key)) or 1.0,
                    "low": _try_float(r.get(ci_lo_key)) or 1.0,
                    "high": _try_float(r.get(ci_hi_key)) or 1.0,
                }
            elif ctype in ("progress_bar", "quantile_heatcell", "numeric"):
                nr[ck] = _try_float(r.get(ck))
            else:
                nr[ck] = _clean_text(r.get(ck))
        norm_rows.append(nr)

    return {
        "title": _clean_text(raw_obj.get("title") or "Normalized Summary Table"),
        "footnote": _clean_text(raw_obj.get("footnote") or ""),
        "columns": columns,
        "rows": norm_rows,
    }
