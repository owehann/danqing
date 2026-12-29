"""Vector Mathematical Typography & Visual Equation Engine (`danqing.math_svg`).

Compiles LaTeX math strings into pure-vector, namespace-isolated SVG `<path>` groups using
Computer Modern (`cm`) or STIX (`stix`) mathtext fonts so published figures carry zero
cross-machine font drift. Also provides Cell Press 2026 `visual_equation_strip()` layouts
that pair each mathematical term with an inline biological or statistical vignette card.

Design invariant: lazy-imports `matplotlib` only inside `.render()` so core Danqing CLI
and `DANQING_LOW_MEMORY=1` web servers incur zero startup overhead.

License: Apache-2.0
"""
from __future__ import annotations

import html
import io
import re
from collections.abc import Sequence
from typing import Any


def _escape_xml(text: str) -> str:
    return html.escape(str(text), quote=True)


class MathSvgBank:
    """Stateful collector that compiles LaTeX expressions into namespaced SVG `<defs>` + `<g>` blocks."""

    def __init__(self, prefix: str = "dqm") -> None:
        self.prefix = re.sub(r"[^a-zA-Z0-9_-]", "", str(prefix or "dqm")) or "dqm"
        self.defs: list[str] = []
        self._counter = 0

    def render(
        self,
        tex: str,
        x: float,
        y: float,
        *,
        target_h: float = 16.0,
        fill: str = "#111111",
        fontset: str = "cm",
        anchor: str = "center",
    ) -> str:
        """Render a LaTeX math expression (without outer `$`) as a tight-aligned vector SVG `<g>`."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self._counter += 1
        uid = f"{self.prefix}{self._counter}"
        clean_tex = str(tex).strip()
        if clean_tex.startswith("$") and clean_tex.endswith("$") and len(clean_tex) >= 2:
            clean_tex = clean_tex[1:-1]

        old_fonttype = plt.rcParams.get("svg.fonttype", "none")
        old_fontset = plt.rcParams.get("mathtext.fontset", "dejavusans")
        try:
            plt.rcParams["svg.fonttype"] = "path"
            plt.rcParams["mathtext.fontset"] = fontset
            fig = plt.figure(figsize=(8.0, 1.6), dpi=100)
            fig.text(0.05, 0.5, f"${clean_tex}$", fontsize=26, va="center", color=fill)
            buf = io.BytesIO()
            fig.savefig(buf, format="svg", transparent=True)
            plt.close(fig)
        finally:
            plt.rcParams["svg.fonttype"] = old_fonttype
            plt.rcParams["mathtext.fontset"] = old_fontset

        raw = buf.getvalue().decode("utf-8")
        vb_m = re.search(r'viewBox="([^"]+)"', raw)
        if not vb_m:
            return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" font-size="{target_h:.1f}" fill="{fill}">{_escape_xml(clean_tex)}</text>'
        _, _, vw, vh = [float(v) for v in vb_m.group(1).split()]

        # Measure exact tight pixel bounds with resvg_py when available; fallback to analytic viewBox estimate
        x0, y0, bw, bh = 0.05 * vw, 0.25 * vh, 0.4 * vw, 0.5 * vh
        try:
            import numpy as np
            from PIL import Image
            import resvg_py

            msvg = re.sub(r'width="[^"]+"', f'width="{vw}"', raw, count=1)
            msvg = re.sub(r'height="[^"]+"', f'height="{vh}"', msvg, count=1)
            arr = np.asarray(Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_string=msvg, zoom=1.0))))
            ys, xs = np.where(arr[:, :, 3] > 20)
            if len(xs) > 0 and len(ys) > 0:
                x0, y0 = float(xs.min()), float(ys.min())
                x1, y1 = float(xs.max()), float(ys.max())
                bw = max(1.0, x1 - x0)
                bh = max(1.0, y1 - y0)
        except (AttributeError, TypeError, ValueError, IndexError):
            pass

        idefs = "\n".join(re.findall(r"<defs>(.*?)</defs>", raw, flags=re.S))
        body_m = re.search(r'<g id="figure_1">(.*)</g>\s*</svg>', raw, flags=re.S)
        ibody = body_m.group(1) if body_m else ""
        ibody = re.sub(r'<g id="patch_1">.*?</g>', "", ibody, flags=re.S)
        for oid in sorted(set(re.findall(r'id="([^"]+)"', idefs + ibody)), key=len, reverse=True):
            nid = f"{uid}_{oid}"
            idefs = idefs.replace(f'id="{oid}"', f'id="{nid}"').replace(f"#{oid}", f"#{nid}")
            ibody = ibody.replace(f'id="{oid}"', f'id="{nid}"').replace(f"#{oid}", f"#{nid}")
        # Normalize legacy SVG 1.1 xlink:href -> SVG2 href so callers never need xmlns:xlink
        idefs = idefs.replace("xlink:href=", "href=")
        ibody = ibody.replace("xlink:href=", "href=")
        if idefs.strip():
            self.defs.append(idefs)

        sc = float(target_h) / max(1.0, bh)
        sw = bw * sc
        if anchor == "left":
            tx = float(x)
        elif anchor == "right":
            tx = float(x) - sw
        else:
            tx = float(x) - sw / 2.0
        ty = float(y) - float(target_h) / 2.0
        return (
            f'<g class="danqing-math-svg" transform="translate({tx:.2f},{ty:.2f}) '
            f'scale({sc:.4f}) translate({-x0:.2f},{-y0:.2f})">{ibody}</g>'
        )

    def defs_xml(self) -> str:
        """Return all accumulated `<defs>` inner SVG definitions."""
        return "\n".join(self.defs)


def visual_equation_strip(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    header: str,
    terms: Sequence[dict[str, Any]],
    math_bank: MathSvgBank | None = None,
    shell_fill: str = "#F6EFE8",
    header_color: str = "#B27B4E",
    card_fill: str = "#FFFFFF",
    operator: str = "+",
    font_family: str = "Helvetica Neue, Arial, sans-serif",
    peak_xy: tuple[float, float] | None = None,
) -> str:
    """Render a Cell Press 2026 Visual Equation Strip (pastel shell -> white cards + operators + CM math).

    Each item in `terms` is a dict with:
      - `title_lines`: list[str] (1-3 short lines at top of card)
      - `vignette_svg`: str (optional SVG markup centered in middle slot; or callable(cx, cy, cw, ch) -> str)
      - `tex`: str (LaTeX formula placed at bottom of card, e.g. r"\\tilde{T}_p(\\mathcal{D}_{\\mathrm{basal}})")
      - `operator_after`: optional override operator between this card and the next (default `operator`)
    """
    n = max(1, len(terms))
    out: list[str] = ['<g class="danqing-visual-equation-strip">']

    # Outer pastel shell (optionally with an organic curved splash funnel rising toward `peak_xy`)
    rx = min(28.0, 0.08 * min(w, h))
    if peak_xy is not None:
        px, py = float(peak_xy[0]), float(peak_xy[1])
        px_clamped = max(x + rx + 24.0, min(x + w - rx - 24.0, px))
        d_shell = (
            f"M {px_clamped - 16:.1f},{py:.1f} "
            f"C {px_clamped - 44:.1f},{y - 2:.1f} {px_clamped - 88:.1f},{y:.1f} {x + rx:.1f},{y:.1f} "
            f"Q {x:.1f},{y:.1f} {x:.1f},{y + rx:.1f} "
            f"L {x:.1f},{y + h - rx:.1f} Q {x:.1f},{y + h:.1f} {x + rx:.1f},{y + h:.1f} "
            f"L {x + w - rx:.1f},{y + h:.1f} Q {x + w:.1f},{y + h:.1f} {x + w:.1f},{y + h - rx:.1f} "
            f"L {x + w:.1f},{y + rx:.1f} Q {x + w:.1f},{y:.1f} {x + w - rx:.1f},{y:.1f} "
            f"C {px_clamped + 36:.1f},{y:.1f} {px_clamped + 24:.1f},{y - 6:.1f} {px_clamped + 16:.1f},{py:.1f} Z"
        )
        out.append(f'  <path d="{d_shell}" fill="{shell_fill}" data-danqing-role="container"/>')
    else:
        out.append(
            f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
            f'fill="{shell_fill}" data-danqing-role="container"/>'
        )

    hdr_fs = max(11.0, min(18.0, h * 0.062))
    out.append(
        f'  <text x="{x + w / 2.0:.1f}" y="{y + hdr_fs * 1.45:.1f}" text-anchor="middle" '
        f'font-family="{font_family}" font-size="{hdr_fs:.1f}" fill="{header_color}">{_escape_xml(header)}</text>'
    )

    pad_x = max(8.0, w * 0.025)
    gap_x = max(18.0, w * 0.052) if n > 1 else 0.0
    card_y = y + hdr_fs * 2.05
    card_h = max(60.0, y + h - card_y - pad_x)
    card_w = (w - 2.0 * pad_x - gap_x * (n - 1)) / n
    card_rx = min(20.0, card_w * 0.16)
    title_fs = max(10.0, min(16.0, card_w * 0.125))
    lh = title_fs * 1.22

    for idx, term in enumerate(terms):
        cx0 = x + pad_x + idx * (card_w + gap_x)
        ccx = cx0 + card_w / 2.0
        out.append(
            f'  <rect x="{cx0:.1f}" y="{card_y:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" '
            f'rx="{card_rx:.1f}" fill="{card_fill}" data-danqing-role="container"/>'
        )
        t_lines = list(term.get("title_lines") or [str(term.get("title") or "")])
        t_lines = [ln for ln in t_lines if ln]
        ty0 = card_y + title_fs * 1.55
        for li, ln in enumerate(t_lines):
            out.append(
                f'  <text x="{ccx:.1f}" y="{ty0 + li * lh:.1f}" text-anchor="middle" '
                f'font-family="{font_family}" font-size="{title_fs:.1f}" fill="#111111">{_escape_xml(ln)}</text>'
            )

        vig_y = card_y + card_h * 0.56
        vig = term.get("vignette_svg")
        if callable(vig):
            out.append(str(vig(ccx, vig_y, card_w * 0.80, card_h * 0.42)))
        elif isinstance(vig, str) and vig.strip():
            out.append(vig)

        tex = str(term.get("tex") or "").strip()
        if tex:
            math_y = card_y + card_h - max(16.0, card_h * 0.095)
            math_h = max(12.0, min(20.0, card_h * 0.08))
            if math_bank is not None:
                out.append(math_bank.render(tex, ccx, math_y, target_h=math_h, fill="#8A8A8A", fontset="cm"))
            else:
                out.append(
                    f'  <text x="{ccx:.1f}" y="{math_y + 4:.1f}" text-anchor="middle" '
                    f'font-family="{font_family}" font-size="{math_h:.1f}" fill="#777777">{_escape_xml(tex)}</text>'
                )

        if idx < n - 1:
            op = str(term.get("operator_after") or operator).strip()
            op_x = cx0 + card_w + gap_x / 2.0
            op_y = card_y + card_h * 0.50
            if op == "+":
                arm = min(8.0, gap_x * 0.32)
                out.append(f'  <line x1="{op_x - arm:.1f}" y1="{op_y:.1f}" x2="{op_x + arm:.1f}" y2="{op_y:.1f}" stroke="#111111" stroke-width="2.0"/>')
                out.append(f'  <line x1="{op_x:.1f}" y1="{op_y - arm:.1f}" x2="{op_x:.1f}" y2="{op_y + arm:.1f}" stroke="#111111" stroke-width="2.0"/>')
            else:
                out.append(
                    f'  <text x="{op_x:.1f}" y="{op_y + 6:.1f}" text-anchor="middle" '
                    f'font-family="{font_family}" font-size="18.0" font-weight="600" fill="#111111">{_escape_xml(op)}</text>'
                )

    out.append("</g>")
    return "\n".join(out)
