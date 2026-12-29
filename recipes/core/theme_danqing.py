"""Unified Python visual base for Danqing upstream CNS high-order recipes (V-Deep Print Physics).

Enforces:
- Editorial sans-serif typography (`Helvetica Neue` / `Arial` first; `DejaVu Sans` fallback only).
- 1:1 physical millimeter (`mm`) print grid (`89 mm` single, `120 mm` 1.5-col, `180 mm` double).
- Regular-weight axis titles, `0.45 pt` hairline axes, bold reserved strictly for panel tags/hero titles.
- Real mathematical scientific notation (`P = 3.26 × 10⁻⁸`, zero programmer `2.4e-04`) & humanized axis labels.
- OKLCH Fill-Stroke Decoupling (`editorial_fill_stroke`) wired to `danqing.color_science` alongside
  deterministic semantic placeholder hexes (`--profile semantic`) for lossless Stage-2 `danqing recolor`.
- Lossless vector export (`pdf.fonttype = 42`, `ps.fonttype = 42`, `svg.fonttype = 'none'`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import textwrap
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from danqing.color_science import hex_to_oklch, oklch_to_hex
except Exception:  # pragma: no cover - fallback when executed standalone
    hex_to_oklch = None  # type: ignore[assignment]
    oklch_to_hex = None  # type: ignore[assignment]

MM_PER_INCH: float = 25.4
JOURNAL_GRID_MM: dict[str, float] = {
    "single": 89.0,
    "one_half": 120.0,
    "double": 180.0,
}


def mm_to_in(width_mm: float, height_mm: float) -> tuple[float, float]:
    """Convert physical print dimensions in millimeters to inches."""
    return (round(float(width_mm) / MM_PER_INCH, 4), round(float(height_mm) / MM_PER_INCH, 4))


SEMANTIC_PALETTE: dict[str, str] = {
    "up_highlight": "#D64045",
    "down_highlight": "#2B59C3",
    "neutral_bg": "#CBD5E1",
    "accent_1": "#2A9D8F",
    "accent_2": "#E9C46A",
    "accent_3": "#7B2CBF",
    "accent_4": "#F4A261",
    "ink_paper": "#000000",
    "ink_ppt": "#1E293B",
    "secondary_axis": "#64748B",
    "zebra_band": "#F4F6F8",
}

JOURNAL_PALETTES: dict[str, dict[str, str]] = {
    "semantic": dict(SEMANTIC_PALETTE),
    "nature": {
        "up_highlight": "#B8322A",    # Restrained editorial crimson
        "down_highlight": "#3B719F",  # Muted Nature steel blue
        "neutral_bg": "#D9E0E6",      # Cool recessed slate-gray
        "accent_1": "#4C9689",        # Dusty sage-teal
        "accent_2": "#C69749",        # Muted ochre
        "accent_3": "#7D6BA8",        # Desaturated slate violet
        "accent_4": "#D47A6A",        # Soft terracotta
        "ink_paper": "#1A1A1A",       # Crisp print charcoal-black
        "ink_ppt": "#1E293B",
        "secondary_axis": "#59636E",
        "zebra_band": "#F5F7F9",
    },
    "cell": {
        "up_highlight": "#C43E3E",
        "down_highlight": "#2F6690",
        "neutral_bg": "#DCE2E8",
        "accent_1": "#2E8B7D",
        "accent_2": "#D49A3A",
        "accent_3": "#6F5CA8",
        "accent_4": "#E07A5F",
        "ink_paper": "#141414",
        "ink_ppt": "#1E293B",
        "secondary_axis": "#59636E",
        "zebra_band": "#F4F6F8",
    },
    "replicate": {
        "up_highlight": "#D73027",
        "down_highlight": "#2B6CB0",
        "neutral_bg": "#D9D9D9",
        "accent_1": "#1B9E77",
        "accent_2": "#E68A2E",
        "accent_3": "#7B3294",
        "accent_4": "#E377C2",
        "ink_paper": "#000000",
        "ink_ppt": "#1E293B",
        "secondary_axis": "#525252",
        "zebra_band": "#F7F7F7",
    },
}

ACCENT_CYCLE: tuple[str, ...] = (
    SEMANTIC_PALETTE["up_highlight"],
    SEMANTIC_PALETTE["down_highlight"],
    SEMANTIC_PALETTE["accent_1"],
    SEMANTIC_PALETTE["accent_2"],
    SEMANTIC_PALETTE["accent_3"],
    SEMANTIC_PALETTE["accent_4"],
)


def get_profile_palette(profile: str = "semantic") -> dict[str, str]:
    """Return active color palette for 'semantic', 'nature', or 'cell'."""
    key = str(profile or "semantic").lower()
    return dict(JOURNAL_PALETTES.get(key, SEMANTIC_PALETTE))


def get_profile_cycle(profile: str = "semantic") -> tuple[str, ...]:
    pal = get_profile_palette(profile)
    if str(profile).lower() in ("nature", "cell", "replicate"):
        # Lead with quiet structural steel blue -> focal crimson -> sage -> ochre -> violet -> coral
        return (
            pal["down_highlight"],
            pal["up_highlight"],
            pal["accent_1"],
            pal["accent_2"],
            pal["accent_3"],
            pal["accent_4"],
        )
    return (
        pal["up_highlight"],
        pal["down_highlight"],
        pal["accent_1"],
        pal["accent_2"],
        pal["accent_3"],
        pal["accent_4"],
    )


def editorial_fill_stroke(hex_color: str, style: str = "wash") -> tuple[str, str]:
    """Decouple fill and stroke via OKLCH for 80-15-5 publication chroma-area restraint.

    - style='hollow': pure white fill + crisp colored stroke (Nature Cancer violin/bar style)
    - style='wash': airy low-chroma OKLCH tint fill + darker crisp stroke
    - style='solid': original fill + subtle darkened stroke
    """
    if style == "hollow":
        return ("#FFFFFF", hex_color)
    if hex_to_oklch is None or oklch_to_hex is None:
        return (hex_color, hex_color)
    try:
        L, C, H = hex_to_oklch(hex_color)
        if style == "wash":
            fill_hx = oklch_to_hex(max(0.84, min(0.92, L + 0.28)), min(C * 0.42, 0.062), H)
            stroke_hx = oklch_to_hex(min(L, 0.50), min(C, 0.145), H)
            return (fill_hx, stroke_hx)
        stroke_hx = oklch_to_hex(max(0.28, L - 0.12), min(C, 0.14), H)
        return (hex_color, stroke_hx)
    except Exception:
        return (hex_color, hex_color)


MODE_SPECS: dict[str, dict[str, Any]] = {
    "paper": {
        "title": 8.5,
        "panel_tag": 9.0,
        "subtitle": None,
        "axis_title": 7.8,
        "tick": 7.2,
        "annotation": 7.0,
        "legend": 7.2,
        "axis_lw": 0.45,
        "ink": "#1A1A1A",
        "dpi": 300,
    },
    "ppt": {
        "title": 15.0,
        "panel_tag": 15.5,
        "subtitle": 10.5,
        "axis_title": 13.0,
        "tick": 11.2,
        "annotation": 10.5,
        "legend": 10.8,
        "axis_lw": 0.8,
        "ink": SEMANTIC_PALETTE["ink_ppt"],
        "dpi": 300,
    },
}

_BOLD_WEIGHTS = frozenset(
    {"bold", "semibold", "demibold", "demi", "heavy", "extrabold", "ultrabold", "black"}
)


def apply_danqing_theme(mode: str = "paper", profile: str = "semantic") -> dict[str, Any]:
    """Configure Matplotlib rcParams for lossless vector export and real Nature/Cell print physics."""
    if mode not in MODE_SPECS:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'paper' or 'ppt'.")
    spec = dict(MODE_SPECS[mode])
    pal = get_profile_palette(profile)
    ink = pal["ink_ppt"] if mode == "ppt" else pal["ink_paper"]
    spec["ink"] = ink
    spec["profile"] = str(profile).lower()
    spec["palette"] = pal
    lw = spec["axis_lw"]
    is_editorial = spec["profile"] in ("nature", "cell", "replicate")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Helvetica Neue",
            "mathtext.it": "Helvetica Neue:italic",
            "mathtext.bf": "Helvetica Neue:bold",
            "font.size": spec["tick"],
            "axes.titlesize": spec["title"],
            "axes.titleweight": "normal" if (mode == "paper" and is_editorial) else "bold",
            "axes.labelsize": spec["axis_title"],
            "axes.labelweight": "normal" if mode == "paper" else "bold",
            "axes.labelcolor": ink,
            "axes.edgecolor": ink,
            "axes.linewidth": lw,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.unicode_minus": False,
            "xtick.labelsize": spec["tick"],
            "ytick.labelsize": spec["tick"],
            "xtick.color": ink,
            "ytick.color": ink,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": lw,
            "ytick.major.width": lw,
            "xtick.major.size": 2.4 if mode == "paper" else 3.8,
            "ytick.major.size": 2.4 if mode == "paper" else 3.8,
            "xtick.major.pad": 2.8,
            "ytick.major.pad": 2.8,
            "legend.fontsize": spec["legend"],
            "legend.title_fontsize": spec["legend"],
            "legend.frameon": False,
            "text.color": ink,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": spec["dpi"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "path.simplify": False,
        }
    )
    return spec


def build_recipe_argparser(recipe_id: str, description: str) -> argparse.ArgumentParser:
    """Create the unified CLI argument parser shared by all Danqing upstream recipes."""
    parser = argparse.ArgumentParser(
        prog=recipe_id,
        description=f"Danqing Upstream Recipe [{recipe_id}]: {description}",
    )
    parser.add_argument("--data", required=True, help="Input CSV or TSV table path")
    parser.add_argument("--config", default=None, help="Optional JSON column/parameter mapping file")
    parser.add_argument(
        "--mode",
        choices=["paper", "ppt"],
        default="paper",
        help="Target typography & layout mode (paper or ppt)",
    )
    parser.add_argument(
        "--profile",
        choices=["semantic", "nature", "cell", "replicate"],
        default="semantic",
        help="Editorial profile: 'semantic' (Stage-2 recolor), 'nature' / 'cell' (autonomous editorial), or 'replicate' (strict 1:1 fidelity)",
    )
    parser.add_argument(
        "--out-prefix",
        required=True,
        help="Output path prefix (writes .pdf, .svg, .png, .meta.json)",
    )
    parser.add_argument(
        "--transparent",
        action="store_true",
        help="Export transparent-background PNG when --mode ppt",
    )
    parser.add_argument("--title", default=None, help="Optional main title override")
    parser.add_argument("--panel-tag", default=None, help="Optional lowercase bold Nature panel letter (e.g. a, b)")
    parser.add_argument(
        "--subtitle",
        default=None,
        help="Optional statistical caption subtitle (rendered ONLY in --mode ppt)",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Raster PNG export DPI (default: 300)")
    return parser


def load_table_and_config(
    data_path: str | Path, config_path: str | Path | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load CSV/TSV input data and optional JSON configuration."""
    dp = Path(data_path)
    if not dp.exists():
        raise FileNotFoundError(f"Input data file not found: {dp}")
    sep = "\t" if dp.suffix.lower() in {".tsv", ".txt"} else ","
    df = pd.read_csv(dp, sep=sep)
    if df.shape[1] == 1 and sep == ",":
        df_alt = pd.read_csv(dp, sep="\t")
        if df_alt.shape[1] > 1:
            df = df_alt
    cfg: dict[str, Any] = {}
    if config_path:
        cp = Path(config_path)
        if not cp.exists():
            raise FileNotFoundError(f"Config JSON not found: {cp}")
        cfg = json.loads(cp.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError("Mapping config JSON must be an object.")
    return df, cfg


def resolve_column(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    key: str,
    default_candidates: Sequence[str],
    required: bool = True,
) -> str | None:
    """Resolve a logical column name from config overrides or default column names."""
    col_map = cfg.get("columns", cfg)
    if isinstance(col_map, dict) and key in col_map and col_map[key]:
        cand = str(col_map[key])
        if cand in df.columns:
            return cand
        if required:
            raise KeyError(f"Configured column '{cand}' for '{key}' not found in data columns {list(df.columns)}")
        return None
    for cand in default_candidates:
        if cand in df.columns:
            return cand
    if required:
        raise KeyError(
            f"Missing required column for '{key}' (tried {list(default_candidates)}); available: {list(df.columns)}"
        )
    return None


def parse_aspect(aspect_str: str, fallback: tuple[float, float]) -> tuple[float, float]:
    """Parse 'WxH' (inches) or 'WmmxHmm' aspect string into (width_in, height_in)."""
    try:
        s = str(aspect_str).strip().lower()
        if s.endswith("mm"):
            parts = s.replace("mm", "").split("x")
            if len(parts) == 2:
                return mm_to_in(float(parts[0]), float(parts[1]))
        parts = s.split("x")
        if len(parts) == 2:
            return (float(parts[0]), float(parts[1]))
    except (ValueError, TypeError):
        pass
    return fallback


_SUPERSCRIPT_MAP = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")


def format_sci_pvalue(p: float | None, prefix: str = "P", *, italic_p: bool = True, use_mathtext: bool = False) -> str:
    """Format p-values in real Nature/Cell scientific notation (`P = 3.26 × 10⁻⁸`, zero `e-04`)."""
    p_sym = f"$\\mathit{{{prefix}}}$" if (italic_p and use_mathtext) else prefix
    if p is None or (isinstance(p, float) and (math.isnan(p) or math.isinf(p))):
        return f"{p_sym} = NA"
    p_val = float(p)
    if p_val <= 0.0:
        if use_mathtext:
            return f"{p_sym} < $10^{{-16}}$"
        return f"{p_sym} < 10⁻¹⁶"
    if p_val < 1e-3:
        exp = int(math.floor(math.log10(p_val)))
        mant = p_val / (10.0 ** exp)
        if mant >= 9.95:
            mant = 1.0
            exp += 1
        if use_mathtext:
            return f"{p_sym} = {mant:.2f} $\\times$ $10^{{{exp}}}$"
        exp_sup = str(exp).translate(_SUPERSCRIPT_MAP)
        return f"{p_sym} = {mant:.2f} × 10{exp_sup}"
    if p_val < 0.01:
        return f"{p_sym} = {p_val:.4f}"
    return f"{p_sym} = {p_val:.3f}"


def format_pvalue(p: float | None, prefix: str = "P") -> str:
    """Backward-compatible wrapper emitting true scientific notation without `e-04`."""
    return format_sci_pvalue(p, prefix=prefix, italic_p=False, use_mathtext=False)


def humanize_label(raw: Any, max_chars: int = 44) -> str:
    """Convert raw DataFrame column names (`Vertex_cognition`) into crisp editorial labels."""
    s = str(raw or "").strip()
    if not s:
        return ""
    s = re.sub(r"\bNum\.\s*", "No. ", s)
    s = re.sub(r"_+", " ", s)
    s = " ".join(s.split())
    if len(s) > max_chars:
        s = s[: max_chars - 1].rstrip(" ,;:-") + "…"
    return s


def p_to_stars(p: float | None) -> str:
    """Convert p-value to standard significance stars (`p < 0.05` threshold)."""
    if p is None or (isinstance(p, float) and (math.isnan(p) or math.isinf(p))):
        return ""
    pv = float(p)
    if pv < 0.001:
        return "***"
    if pv < 0.01:
        return "**"
    if pv < 0.05:
        return "*"
    return ""


def wrap_label(text: Any, max_chars: int = 24, max_lines: int = 2) -> str:
    """Wrap long biological labels cleanly onto <= max_lines without mid-word breaks."""
    s = " ".join(str(text).replace("_", " ").split())
    if len(s) <= max_chars:
        return s
    lines = textwrap.wrap(s, width=max_chars, break_long_words=True, break_on_hyphens=True)
    if len(lines) <= max_lines:
        return "\n".join(lines)
    kept = lines[:max_lines]
    if len(kept[-1]) > max_chars - 1:
        kept[-1] = kept[-1][: max_chars - 1].rstrip(" ,;:-") + "…"
    else:
        kept[-1] = kept[-1].rstrip(" ,;:-") + "…"
    return "\n".join(kept)


def deterministic_jitter(keys: Sequence[Any], half_width: float = 0.16) -> np.ndarray:
    """Generate deterministic hash-seeded jitter in [-half_width, +half_width] using SHA-256."""
    n = len(keys)
    if n == 0:
        return np.zeros(0, dtype=float)
    out = np.empty(n, dtype=float)
    for idx, key in enumerate(keys):
        digest = hashlib.sha256(f"{idx}:{key}".encode("utf-8")).digest()
        u = int.from_bytes(digest[:4], "big") / float(2**32 - 1)
        out[idx] = (2.0 * u - 1.0) * half_width
    return out


def add_panel_tag(
    fig: plt.Figure,
    tag: str | None,
    *,
    mode: str = "paper",
    spec: dict[str, Any] | None = None,
    x: float = 0.015,
    y: float = 0.985,
) -> None:
    """Place a Nature-standard lowercase bold panel identifier (`a`, `b`, `c`) flush-left."""
    if not tag:
        return
    st = spec or MODE_SPECS[mode]
    fig.text(
        x,
        y,
        str(tag).strip(),
        ha="left",
        va="top",
        fontsize=st.get("panel_tag", st["title"]),
        fontweight="bold",
        color=st["ink"],
    )


def set_figure_titles(
    fig: plt.Figure,
    mode: str,
    title: str | None = None,
    subtitle: str | None = None,
    spec: dict[str, Any] | None = None,
    title_x: float = 0.04,
    panel_tag: str | None = None,
) -> tuple[float, bool]:
    """Attach panel tag / main title (and ppt-only subtitle), returning recommended top margin."""
    st = spec or MODE_SPECS[mode]
    profile = str(st.get("profile", "semantic")).lower()
    top_margin = 0.96
    subtitle_suppressed = False
    if panel_tag:
        add_panel_tag(fig, panel_tag, mode=mode, spec=st)
    if title:
        clean_title = " ".join(str(title).strip().split())
        t_x = title_x + (0.04 if panel_tag else 0.0)
        t_fs = float(st["title"])
        fig_w_in = float(fig.get_figwidth())
        avail_pt = max(120.0, fig_w_in * max(0.35, 1.0 - t_x - 0.03) * 72.0)
        # Estimate single-line char capacity from real physical figure width (no blind 48-char mid-word chops!)
        est_width_pt = len(clean_title) * t_fs * 0.53
        if est_width_pt > avail_pt:
            # Gentle scale down (within >= 7.6 pt paper floor) before word-boundary wrapping
            scale_fs = max(7.6 if mode == "paper" else 11.0, t_fs * (avail_pt / est_width_pt))
            if len(clean_title) * scale_fs * 0.53 <= avail_pt:
                t_fs = scale_fs
            else:
                max_c = max(22, int(avail_pt / (max(7.6, t_fs * 0.90) * 0.54)))
                clean_title = wrap_label(clean_title, max_chars=max_c, max_lines=2)
                t_fs = max(7.6 if mode == "paper" else 11.0, t_fs * 0.90)
        fig.text(
            t_x,
            0.975,
            clean_title,
            ha="left",
            va="top",
            fontsize=t_fs,
            fontweight="normal" if (mode == "paper" and profile in ("nature", "cell")) else "bold",
            color=st["ink"],
        )
        n_lines = clean_title.count("\n") + 1
        top_margin = (0.87 if n_lines > 1 else 0.90) if mode == "paper" else 0.87
    if subtitle:
        if mode == "ppt":
            fig.text(
                title_x,
                0.915 if title else 0.965,
                str(subtitle).strip(),
                ha="left",
                va="top",
                fontsize=st["subtitle"],
                fontweight="normal",
                color=SEMANTIC_PALETTE["secondary_axis"],
            )
            top_margin = 0.82 if title else 0.88
        else:
            subtitle_suppressed = True
    return top_margin, subtitle_suppressed


def repel_labels(
    ax: plt.Axes,
    items: Sequence[dict[str, Any]],
    *,
    fontsize: float,
    color: str,
    max_iter: int = 160,
    pad_px: float = 4.0,
    draw_leaders: bool = True,
) -> list[Any]:
    """Deterministically place text annotations inside ax with zero text-text overlap."""
    if not items:
        return []
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bb = ax.get_window_extent(renderer=renderer)
    inv = ax.transData.inverted()

    artists: list[Any] = []
    anchors_disp: list[np.ndarray] = []
    pos_disp: list[np.ndarray] = []
    sizes_disp: list[tuple[float, float]] = []

    dpi = float(fig.dpi)
    pt_to_px = dpi / 72.0

    for idx, item in enumerate(items):
        ax_x = float(item["x"])
        ax_y = float(item["y"])
        label = str(item["text"])
        pt_disp = ax.transData.transform((ax_x, ax_y))
        dx_px = float(item.get("dx_pt", 6.0 if (idx % 2 == 0) else -6.0)) * pt_to_px
        dy_px = float(item.get("dy_pt", 6.0 + (idx % 3) * 3.0)) * pt_to_px
        ha = item.get("ha", "center")
        va = item.get("va", "center")
        init_disp = np.array([pt_disp[0] + dx_px, pt_disp[1] + dy_px], dtype=float)
        init_data = inv.transform(init_disp)
        txt = ax.text(
            init_data[0],
            init_data[1],
            label,
            fontsize=fontsize,
            fontweight="normal",
            fontstyle=item.get("fontstyle", "normal"),
            color=color,
            ha=ha,
            va=va,
            zorder=8,
            bbox={"boxstyle": "round,pad=0.10", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.78},
        )
        artists.append(txt)
        anchors_disp.append(np.array(pt_disp, dtype=float))
        pos_disp.append(init_disp)

    fig.canvas.draw()
    for txt in artists:
        bb = txt.get_window_extent(renderer=renderer)
        sizes_disp.append((bb.width + pad_px, bb.height + pad_px))

    x_min_lim = ax_bb.x0 + 4.0
    x_max_lim = ax_bb.x1 - 4.0
    y_min_lim = ax_bb.y0 + 4.0
    y_max_lim = ax_bb.y1 - 4.0

    n = len(artists)
    for _ in range(max_iter):
        moved = False
        for i in range(n):
            wi, hi = sizes_disp[i]
            for j in range(i + 1, n):
                wj, hj = sizes_disp[j]
                dx = pos_disp[i][0] - pos_disp[j][0]
                dy = pos_disp[i][1] - pos_disp[j][1]
                ox = 0.5 * (wi + wj) - abs(dx)
                oy = 0.5 * (hi + hj) - abs(dy)
                if ox > 0.0 and oy > 0.0:
                    moved = True
                    if oy <= ox:
                        sign = 1.0 if dy >= 0 else -1.0
                        if dy == 0:
                            sign = 1.0 if (i % 2 == 0) else -1.0
                        shift = 0.55 * oy * sign
                        pos_disp[i][1] += shift
                        pos_disp[j][1] -= shift
                    else:
                        sign = 1.0 if dx >= 0 else -1.0
                        if dx == 0:
                            sign = 1.0 if (i % 2 == 0) else -1.0
                        shift = 0.55 * ox * sign
                        pos_disp[i][0] += shift
                        pos_disp[j][0] -= shift
            half_w = 0.5 * wi
            half_h = 0.5 * hi
            pos_disp[i][0] = min(max(pos_disp[i][0], x_min_lim + half_w), x_max_lim - half_w)
            pos_disp[i][1] = min(max(pos_disp[i][1], y_min_lim + half_h), y_max_lim - half_h)
        if not moved:
            break

    for i, txt in enumerate(artists):
        final_data = inv.transform(pos_disp[i])
        txt.set_position((final_data[0], final_data[1]))
        if draw_leaders:
            dist = float(np.linalg.norm(pos_disp[i] - anchors_disp[i]))
            if dist > 6.0:
                anchor_data = inv.transform(anchors_disp[i])
                ax.plot(
                    [anchor_data[0], final_data[0]],
                    [anchor_data[1], final_data[1]],
                    color=SEMANTIC_PALETTE["secondary_axis"],
                    linewidth=0.45,
                    alpha=0.70,
                    zorder=6,
                )
    return artists


def _is_tick_in_limits(t: Any, ax: plt.Axes, is_x: bool) -> bool:
    pos = t.get_position()
    coord = float(pos[0] if is_x else pos[1])
    if not math.isfinite(coord):
        return False
    lo, hi = ax.get_xlim() if is_x else ax.get_ylim()
    lo_n, hi_n = (min(lo, hi), max(lo, hi))
    tol = max(abs(hi_n - lo_n) * 1e-4, 1e-9)
    return (lo_n - tol) <= coord <= (hi_n + tol)


def _collect_visible_texts(fig: plt.Figure) -> list[Any]:
    seen: set[int] = set()
    texts: list[Any] = []
    candidates: list[Any] = list(fig.texts)
    for ax in fig.axes:
        candidates.extend(ax.texts)
        candidates.append(ax.title)
        if ax.axison:
            if ax.xaxis.get_visible():
                candidates.append(ax.xaxis.label)
                for tk in ax.get_xticklabels():
                    if _is_tick_in_limits(tk, ax, is_x=True):
                        candidates.append(tk)
            if ax.yaxis.get_visible():
                candidates.append(ax.yaxis.label)
                for tk in ax.get_yticklabels():
                    if _is_tick_in_limits(tk, ax, is_x=False):
                        candidates.append(tk)
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            candidates.extend(leg.get_texts())
            if leg.get_title() is not None:
                candidates.append(leg.get_title())
    for t in candidates:
        if t is None or id(t) in seen:
            continue
        seen.add(id(t))
        if not t.get_visible():
            continue
        if not str(t.get_text() or "").strip():
            continue
        texts.append(t)
    return texts


def _rotated_text_overlap(t1: Any, b1: Any, t2: Any, b2: Any, dpi: float) -> bool:
    ox = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
    oy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
    if ox <= 2.0 or oy <= 2.0:
        return False
    rot1 = abs(float(t1.get_rotation() or 0.0)) % 180.0
    rot2 = abs(float(t2.get_rotation() or 0.0)) % 180.0
    is_diag1 = 12.0 < rot1 < 78.0 or 102.0 < rot1 < 168.0
    is_diag2 = 12.0 < rot2 < 78.0 or 102.0 < rot2 < 168.0
    if not (is_diag1 or is_diag2):
        return True
    h_px = max(float(t1.get_fontsize()), float(t2.get_fontsize())) * (dpi / 72.0) * 1.05
    c1x, c1y = 0.5 * (b1.x0 + b1.x1), 0.5 * (b1.y0 + b1.y1)
    c2x, c2y = 0.5 * (b2.x0 + b2.x1), 0.5 * (b2.y0 + b2.y1)
    ang = math.radians(rot1 if is_diag1 else rot2)
    nx, ny = -math.sin(ang), math.cos(ang)
    perp_dist = abs((c1x - c2x) * nx + (c1y - c2y) * ny)
    return perp_dist < (h_px * 0.85)


def compute_figure_typography_stats(fig: plt.Figure) -> dict[str, Any]:
    """Measure live typography metrics, bold ratio, text collisions, and edge clipping."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.bbox
    dpi = float(fig.dpi)
    texts = _collect_visible_texts(fig)

    sizes: list[float] = []
    bold_count = 0
    boxes: list[tuple[Any, Any]] = []
    clipped = 0

    for t in texts:
        sz = float(t.get_fontsize())
        sizes.append(sz)
        w = str(t.get_fontweight() or "normal").lower()
        is_bold = w in _BOLD_WEIGHTS or (w.isdigit() and int(w) >= 600)
        if is_bold:
            bold_count += 1
        bb = t.get_window_extent(renderer=renderer)
        if not all(math.isfinite(v) for v in (bb.x0, bb.y0, bb.x1, bb.y1)):
            continue
        if bb.width <= 0.5 or bb.height <= 0.5:
            continue
        if (
            bb.x0 < fig_bb.x0 - 2.0
            or bb.x1 > fig_bb.x1 + 2.0
            or bb.y0 < fig_bb.y0 - 2.0
            or bb.y1 > fig_bb.y1 + 2.0
        ):
            clipped += 1
        boxes.append((t, bb))

    collisions = 0
    for i in range(len(boxes)):
        t1, b1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, b2 = boxes[j]
            if _rotated_text_overlap(t1, b1, t2, b2, dpi):
                collisions += 1

    return {
        "n_texts": len(sizes),
        "min": round(min(sizes), 2) if sizes else 0.0,
        "median": round(float(statistics.median(sizes)), 2) if sizes else 0.0,
        "max": round(max(sizes), 2) if sizes else 0.0,
        "bold_ratio_observed": round(bold_count / max(1, len(sizes)), 4),
        "text_collision_count": int(collisions),
        "clipped_text_count": int(clipped),
    }


def _auto_fit_margins(fig: plt.Figure, pad_px: float = 8.0) -> None:
    """Proportionally shift/shrink figure axes when any axes text overflows canvas edges.

    Eliminates left/right/bottom label clipping across all 18 recipes without altering
    overall physical mm figure dimensions or breaking GridSpec alignment.
    """
    axes = list(fig.axes)
    if not axes:
        return
    # Skip polar axes repositioning distortion if single polar axis; handle gently
    for _ in range(2):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_bb = fig.bbox
        fw = max(float(fig_bb.width), 1.0)
        fh = max(float(fig_bb.height), 1.0)

        # Collect only axes-owned texts (exclude fig.texts like flush-left panel tags/titles)
        fig_text_ids = {id(t) for t in fig.texts}
        ax_texts = [t for t in _collect_visible_texts(fig) if id(t) not in fig_text_ids]
        if not ax_texts:
            return

        min_x0, max_x1 = fw, 0.0
        min_y0, max_y1 = fh, 0.0
        for t in ax_texts:
            bb = t.get_window_extent(renderer=renderer)
            if not all(math.isfinite(v) for v in (bb.x0, bb.y0, bb.x1, bb.y1)):
                continue
            if bb.width <= 0.5 or bb.height <= 0.5:
                continue
            min_x0 = min(min_x0, float(bb.x0))
            max_x1 = max(max_x1, float(bb.x1))
            min_y0 = min(min_y0, float(bb.y0))
            max_y1 = max(max_y1, float(bb.y1))

        ov_l = max(0.0, pad_px - min_x0) / fw
        ov_r = max(0.0, max_x1 - (fw - pad_px)) / fw
        ov_b = max(0.0, pad_px - min_y0) / fh
        ov_t = max(0.0, max_y1 - (fh - pad_px)) / fh

        if max(ov_l, ov_r, ov_b, ov_t) < 0.004:
            return

        # Compute current bounding box of all axes in figure coordinates
        pos_list = [ax.get_position() for ax in axes]
        cur_x0 = min(p.x0 for p in pos_list)
        cur_x1 = max(p.x1 for p in pos_list)
        cur_y0 = min(p.y0 for p in pos_list)
        cur_y1 = max(p.y1 for p in pos_list)
        cur_w = max(cur_x1 - cur_x0, 0.15)
        cur_h = max(cur_y1 - cur_y0, 0.15)

        new_x0 = min(cur_x0 + min(ov_l * 1.10, 0.22), 0.50)
        new_x1 = max(cur_x1 - min(ov_r * 1.10, 0.22), new_x0 + 0.35)
        new_y0 = min(cur_y0 + min(ov_b * 1.10, 0.18), 0.40)
        new_y1 = max(cur_y1 - min(ov_t * 1.10, 0.14), new_y0 + 0.40)

        sx = (new_x1 - new_x0) / cur_w
        sy = (new_y1 - new_y0) / cur_h
        for ax, p in zip(axes, pos_list):
            nx = new_x0 + (p.x0 - cur_x0) * sx
            ny = new_y0 + (p.y0 - cur_y0) * sy
            nw = p.width * sx
            nh = p.height * sy
            ax.set_position([nx, ny, nw, nh])


def export_recipe_outputs(
    fig: plt.Figure,
    out_prefix: str | Path,
    *,
    recipe_id: str,
    mode: str,
    data_path: str | Path,
    config: dict[str, Any],
    mapping_used: dict[str, Any],
    n_rows: int,
    semantic_colors_used: Sequence[str],
    transparent: bool = False,
    dpi: int = 300,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export .pdf, .svg, .png, and .meta.json with typography and collision telemetry."""
    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    _auto_fit_margins(fig)
    stats = compute_figure_typography_stats(fig)

    pdf_path = prefix.with_suffix(".pdf")
    svg_path = prefix.with_suffix(".svg")
    png_path = prefix.with_suffix(".png")
    meta_path = Path(f"{prefix}.meta.json")

    is_transparent = bool(transparent and mode == "ppt")
    fig.savefig(pdf_path, format="pdf", facecolor="#FFFFFF")
    fig.savefig(svg_path, format="svg", facecolor="#FFFFFF")
    fig.savefig(
        png_path,
        format="png",
        dpi=int(dpi),
        transparent=is_transparent,
        facecolor="none" if is_transparent else "#FFFFFF",
    )

    png_sha256 = hashlib.sha256(png_path.read_bytes()).hexdigest()
    pdf_sha256 = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    svg_sha256 = hashlib.sha256(svg_path.read_bytes()).hexdigest()
    canvas_manifest_path = Path(f"{png_path}.canvas.json")

    placeholder_hex_map = {
        key: SEMANTIC_PALETTE[key]
        for key in semantic_colors_used
        if key in SEMANTIC_PALETTE
    }
    w_in, h_in = fig.get_size_inches()
    meta: dict[str, Any] = {
        "schema_version": "danqing.recipe_output.v1.0",
        "provenance_format": "unified_v2.1",
        "recipe_id": recipe_id,
        "mode": mode,
        "data_file": Path(data_path).name,
        "n_rows": int(n_rows),
        "mapping_used": mapping_used,
        "config_used": config,
        "semantic_colors_used": list(semantic_colors_used),
        "placeholder_hex_map": placeholder_hex_map,
        "figure_size_in": [round(float(w_in), 3), round(float(h_in), 3)],
        "figure_size_mm": [round(float(w_in * MM_PER_INCH), 1), round(float(h_in * MM_PER_INCH), 1)],
        "transparent_png": is_transparent,
        "font_sizes_pt": {
            "min": stats["min"],
            "median": stats["median"],
            "max": stats["max"],
        },
        "bold_ratio_observed": stats["bold_ratio_observed"],
        "text_collision_count": stats["text_collision_count"],
        "clipped_text_count": stats["clipped_text_count"],
        "output_sha256": png_sha256,
        "pdf_sha256": pdf_sha256,
        "svg_sha256": svg_sha256,
        "outputs": {
            "pdf": str(pdf_path.name),
            "svg": str(svg_path.name),
            "png": str(png_path.name),
            "meta": str(meta_path.name),
            "canvas_manifest": str(canvas_manifest_path.name),
        },
        "danqing_post_pipeline": ["recolor", "compile-layout", "audit"],
    }
    if extra_meta:
        meta.update(extra_meta)

    panel_layout: list[dict[str, Any]] = []
    axes_centers: dict[str, list[float]] = {}
    for ax_idx, ax in enumerate(fig.get_axes()):
        if not ax.get_visible():
            continue
        if getattr(ax, "_colorbar", None) is not None or str(ax.get_label() or "").startswith("<colorbar"):
            continue
        pos = ax.get_position()
        if float(pos.width) < 0.04 or float(pos.height) < 0.04:
            continue
        cx = round(0.5 * (float(pos.x0) + float(pos.x1)), 4)
        cy = round(0.5 * (float(pos.y0) + float(pos.y1)), 4)
        tag = f"ax_{ax_idx}"
        panel_layout.append(
            {
                "ax_index": ax_idx,
                "tag": tag,
                "x0": round(float(pos.x0), 4),
                "y0": round(float(pos.y0), 4),
                "x1": round(float(pos.x1), 4),
                "y1": round(float(pos.y1), 4),
                "cx": cx,
                "cy": cy,
                "width": round(float(pos.width), 4),
                "height": round(float(pos.height), 4),
                "area_fraction": round(float(pos.width) * float(pos.height), 4),
                "h_region": "left" if cx < 0.38 else ("right" if cx > 0.62 else "center"),
                "v_region": "bottom" if cy < 0.38 else ("top" if cy > 0.62 else "middle"),
                "title": str(ax.get_title() or "").strip(),
            }
        )
        axes_centers[tag] = [cx, cy]

    canvas_manifest: dict[str, Any] = {
        "schema_version": "danqing.canvas_manifest.v2.0",
        "provenance_format": "unified_v2.1",
        "source": "danqing_recipe",
        "recipe_id": recipe_id,
        "mode": mode,
        "output_file": png_path.name,
        "output_sha256": png_sha256,
        "pdf_sha256": pdf_sha256,
        "svg_sha256": svg_sha256,
        "fig_width_in": round(float(w_in), 4),
        "fig_height_in": round(float(h_in), 4),
        "min_eff_pt_observed": stats["min"],
        "median_eff_pt_observed": stats["median"],
        "bold_ratio_observed": stats["bold_ratio_observed"],
        "text_collision_count": stats["text_collision_count"],
        "clipped_text_count": stats["clipped_text_count"],
        "strict_passed": bool(stats["text_collision_count"] == 0 and stats["clipped_text_count"] == 0),
        "blocking_errors": [],
        "panel_layout": panel_layout,
        "axes_centers": axes_centers,
        "cutpoint_records": [],
        "colorbar_metadata": [],
        "cjk_leaks": [],
        "internal_jargon_hits": [],
        "label_omission_hits": [],
        "raster_bypass_hits": [],
        "stat_graphics_hits": [],
        "quiver_hits": [],
        "panel_order_hits": [],
        "semantic_polarity_hits": [],
        "colorbar_truncation_hits": [],
        "aspect_ratio_hits": [],
    }
    canvas_manifest_path.write_text(
        json.dumps(canvas_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plt.close(fig)
    return meta
