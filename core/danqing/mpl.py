"""Zero-intrusion upstream source-code hooks (`danqing.mpl` and R `ggplot2` export) preventing Stage-1 & Stage-2 collapse.

Usage:
    import danqing.mpl as dqmpl
    dqmpl.use(preset="cns_clean", column="single", min_font_pt=6.5)
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from pathlib import Path
from typing import Any, Literal

from .auto_repair import repair_figure_layout
from .palettes import get_palette
from .visual_hygiene import (
    _INTERNAL_AUDIT_PATTERNS,
    check_figure_collisions,
    check_species_symbol_coherence,
)

_CJK_CANVAS_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

_COLUMN_WIDTH_MM: dict[str, float] = {
    "single": 88.0,
    "one_half": 120.0,
    "double": 183.0,
    "slide": 254.0,
}

_PRESET_PALETTES: dict[str, str] = {
    "cns_clean": "cns_harmony_lineage",
    "clinical": "cns_nature_medicine_cohort_4",
    "omics": "cns_cell_atlas_10",
    "museum": "east_ru_celadon",
    "okabe_ito": "okabe_ito",
}

_MM_TO_IN = 1.0 / 25.4


def get_rcparams(
    *,
    preset: str = "cns_clean",
    column: Literal["single", "one_half", "double", "slide"] = "single",
    aspect: float = 0.72,
    min_font_pt: float = 6.5,
    math_unicode: bool = False,
) -> dict[str, Any]:
    """Return deterministic publication-ready `matplotlib.rcParams` sized natively to target journal column width."""
    pal_id = _PRESET_PALETTES.get(preset, preset)
    try:
        pal = get_palette(pal_id)
        colors = list(pal.colors)
    except Exception:
        colors = ["#4E79A7", "#C85A53", "#5FA292", "#E09F5A", "#8F72B5", "#6AA6A2", "#A87559", "#B67A8A"]

    w_mm = _COLUMN_WIDTH_MM.get(column, 88.0)
    w_in = round(w_mm * _MM_TO_IN, 4)
    h_in = round(w_in * max(0.35, min(2.0, float(aspect))), 4)
    tick_pt = max(6.0, float(min_font_pt))

    from cycler import cycler  # noqa: PLC0415

    # Pair discrete color cycle with dashed cycle when series count grows
    dashes = ["-", "--", ":", "-.", (0, (7, 2.5)), (0, (2.4, 1.8))]
    n_c = len(colors)
    c_list = colors[:n_c]
    d_list = [dashes[i % len(dashes)] if i >= 8 else "-" for i in range(n_c)]

    return {
        "figure.figsize": (w_in, h_in),
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": (
            ["DejaVu Sans", "Arial", "Helvetica"] if math_unicode else ["Arial", "Helvetica", "DejaVu Sans"]
        ),
        "font.size": tick_pt + 1.0,
        "axes.titlesize": tick_pt + 2.0,
        "axes.titleweight": "bold",
        "axes.labelsize": tick_pt + 1.2,
        "xtick.labelsize": tick_pt,
        "ytick.labelsize": tick_pt,
        "legend.fontsize": tick_pt,
        "legend.frameon": False,
        "text.color": "#000000",
        "axes.edgecolor": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=c_list) + cycler(linestyle=d_list),
    }


def use(
    preset: str = "cns_clean",
    *,
    column: Literal["single", "one_half", "double", "slide"] = "single",
    aspect: float = 0.72,
    min_font_pt: float = 6.5,
    math_unicode: bool = False,
) -> dict[str, Any]:
    """Apply Danqing APCA >= 45 & Stage-2-immune native column sizing directly to `matplotlib.rcParams`."""
    import matplotlib  # noqa: PLC0415

    rc = get_rcparams(
        preset=preset,
        column=column,
        aspect=aspect,
        min_font_pt=min_font_pt,
        math_unicode=math_unicode,
    )
    matplotlib.rcParams.update(rc)
    return rc


__all__ = [
    "check_figure_collisions",
    "export_r_ggplot_hook",
    "extract_figure_canvas_manifest",
    "get_rcparams",
    "repair_figure_layout",
    "savefig_verified",
    "use",
]


def _canonical_manifest_sha256(payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "manifest_sha256"}
    encoded = json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def extract_figure_canvas_manifest(
    fig: Any,
    *,
    target_width_in: float = 9.2,
    slide_num: int | None = None,
    min_pad_px: float = 2.0,
) -> dict[str, Any]:
    """Extract live rendered Matplotlib text, projected font metrics, collisions, and species/jargon audits."""
    fig.canvas.draw()
    fig_w_in = max(0.25, float(fig.get_size_inches()[0]))
    fig_h_in = max(0.25, float(fig.get_size_inches()[1]))
    scale = float(target_width_in) / fig_w_in

    entries: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    def _add_artist(role: str, artist: Any) -> None:
        if artist is None or id(artist) in seen_ids:
            return
        seen_ids.add(id(artist))
        if hasattr(artist, "get_visible") and not artist.get_visible():
            return
        txt = str(artist.get_text() if hasattr(artist, "get_text") else "").strip()
        if not txt:
            return
        raw_pt = float(artist.get_fontsize()) if hasattr(artist, "get_fontsize") else 0.0
        eff_pt = round(raw_pt * scale, 3) if raw_pt > 0 else 0.0
        entries.append(
            {
                "role": role,
                "text": txt,
                "raw_pt": round(raw_pt, 3),
                "eff_pt": eff_pt,
            }
        )

    for ft in getattr(fig, "texts", []):
        _add_artist("figure_text", ft)
    if getattr(fig, "_suptitle", None) is not None:
        _add_artist("suptitle", fig._suptitle)

    for ax in fig.get_axes():
        for role_attr, getter in (
            ("ax_title", getattr(ax, "title", None)),
            ("xlabel", ax.xaxis.get_label() if hasattr(ax, "xaxis") else None),
            ("ylabel", ax.yaxis.get_label() if hasattr(ax, "yaxis") else None),
        ):
            _add_artist(role_attr, getter)
        for t in getattr(ax, "texts", []):
            _add_artist("ax_text", t)
        for lbl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            _add_artist("tick_label", lbl)
        leg = ax.get_legend()
        if leg is not None:
            _add_artist("legend_title", leg.get_title())
            for lt in leg.get_texts():
                _add_artist("legend_text", lt)

    for fl in getattr(fig, "legends", []):
        _add_artist("legend_title", fl.get_title())
        for lt in fl.get_texts():
            _add_artist("legend_text", lt)

    eff_pts = [e["eff_pt"] for e in entries if e["eff_pt"] > 0]
    min_eff_pt = round(min(eff_pts), 3) if eff_pts else None
    median_eff_pt = round(statistics.median(eff_pts), 3) if eff_pts else None

    canvas_strings = [e["text"] for e in entries]
    cjk_leaks = [
        {"role": e["role"], "text": e["text"], "char": m.group(0)}
        for e in entries
        for m in [_CJK_CANVAS_RE.search(e["text"])]
        if m is not None
    ]
    internal_jargon_hits = [
        {"role": e["role"], "token": tok_name, "text": e["text"]}
        for e in entries
        for tok_name, pat in _INTERNAL_AUDIT_PATTERNS
        if pat.search(e["text"])
    ]
    species_ortholog_hits = check_species_symbol_coherence(
        [(e["role"], e["text"]) for e in entries],
        combined_context=True,
    )
    collision_report = check_figure_collisions(fig, min_pad_px=min_pad_px)

    manifest: dict[str, Any] = {
        "schema_version": "danqing.canvas_manifest.v1.0",
        "slide_num": slide_num,
        "fig_width_in": round(fig_w_in, 4),
        "fig_height_in": round(fig_h_in, 4),
        "target_width_in": round(float(target_width_in), 4),
        "scale_factor": round(scale, 4),
        "min_eff_pt_observed": min_eff_pt,
        "median_eff_pt_observed": median_eff_pt,
        "text_artist_count": len(entries),
        "canvas_strings": canvas_strings,
        "text_entries": entries,
        "cjk_leaks": cjk_leaks,
        "internal_jargon_hits": internal_jargon_hits,
        "species_ortholog_hits": species_ortholog_hits,
        "collision_report": collision_report,
    }
    manifest["manifest_sha256"] = _canonical_manifest_sha256(manifest)
    return manifest


def savefig_verified(
    fig: Any,
    out_path: str | Path,
    *,
    target_width_in: float = 9.2,
    min_eff_pt: float = 7.0,
    min_pad_px: float = 2.0,
    auto_repair: bool = False,
    strict: bool = True,
    write_manifest: bool = True,
    slide_num: int | None = None,
    **savefig_kwargs: Any,
) -> dict[str, Any]:
    """Audit live Matplotlib canvas before saving; optionally auto-repair layout & emit `<out>.canvas.json`."""
    out_p = Path(out_path)
    repair_report: dict[str, Any] | None = None
    if auto_repair:
        repair_report = repair_figure_layout(
            fig,
            target_width_in=target_width_in,
            min_eff_pt=min_eff_pt,
            min_pad_px=min_pad_px,
        )
    manifest = extract_figure_canvas_manifest(
        fig,
        target_width_in=target_width_in,
        slide_num=slide_num,
        min_pad_px=min_pad_px,
    )
    if repair_report is not None:
        manifest["auto_repair_report"] = repair_report

    blocking_errors: list[str] = []
    if manifest["cjk_leaks"]:
        blocking_errors.append(f"CJK characters on canvas: {manifest['cjk_leaks'][0]['char']!r}")
    if manifest["internal_jargon_hits"]:
        blocking_errors.append(f"Internal audit token leaked: {manifest['internal_jargon_hits'][0]['token']!r}")
    if manifest["species_ortholog_hits"]:
        blocking_errors.append(manifest["species_ortholog_hits"][0]["detail"])
    if manifest["collision_report"].get("collision_count", 0) > 0:
        first_c = manifest["collision_report"]["collisions"][0]
        blocking_errors.append(f"Artist collision ({first_c.get('rule')}): {first_c.get('detail')}")
    min_obs = manifest["min_eff_pt_observed"]
    if min_obs is not None and min_obs < float(min_eff_pt) - 1e-6:
        blocking_errors.append(
            f"Projected font below floor: min_eff_pt={min_obs:.2f} < {float(min_eff_pt):.2f} pt"
        )

    manifest["strict_passed"] = len(blocking_errors) == 0
    manifest["blocking_errors"] = blocking_errors
    manifest["manifest_sha256"] = _canonical_manifest_sha256(manifest)

    if strict and blocking_errors:
        raise ValueError("savefig_verified blocked invalid figure: " + "; ".join(blocking_errors))

    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, **savefig_kwargs)
    if write_manifest:
        manifest_path = Path(f"{out_p}.canvas.json")
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest["manifest_path"] = str(manifest_path)
    return manifest


def export_r_ggplot_hook(out_path: str | Path | None = None, *, preset: str = "cns_clean") -> str:
    """Return (and optionally write) a clean `theme_danqing_cns()` + `scale_color_danqing()` R ggplot2 helper."""
    pal_id = _PRESET_PALETTES.get(preset, preset)
    try:
        colors = list(get_palette(pal_id).colors)
    except Exception:
        colors = ["#4E79A7", "#C85A53", "#5FA292", "#E09F5A", "#8F72B5", "#6AA6A2"]
    hex_vec = ", ".join(f'"{c}"' for c in colors)
    r_code = f"""# Auto-generated by danqing.mpl.export_r_ggplot_hook(preset="{preset}")
# Zero-subtitle CNS typography, pure #000000 axes, & APCA >= 45 5-axis color palette

DANQING_PALETTE <- c({hex_vec})

theme_danqing_cns <- function(base_size = 9, base_family = "sans") {{
  ggplot2::theme_classic(base_size = base_size, base_family = base_family) +
    ggplot2::theme(
      plot.title = ggplot2::element_text(face = "bold", size = base_size + 2, color = "#000000"),
      plot.subtitle = ggplot2::element_blank(),
      plot.caption = ggplot2::element_blank(),
      axis.title = ggplot2::element_text(face = "bold", size = base_size + 1, color = "#000000"),
      axis.text = ggplot2::element_text(size = base_size, color = "#000000"),
      axis.line = ggplot2::element_line(color = "#000000", linewidth = 0.6),
      axis.ticks = ggplot2::element_line(color = "#000000", linewidth = 0.6),
      legend.title = ggplot2::element_text(face = "bold", size = base_size + 0.5, color = "#000000"),
      legend.text = ggplot2::element_text(size = base_size, color = "#000000"),
      panel.background = ggplot2::element_rect(fill = "#FFFFFF", color = NA),
      plot.background = ggplot2::element_rect(fill = "#FFFFFF", color = NA)
    )
}}

scale_color_danqing <- function(...) {{
  ggplot2::scale_color_manual(values = DANQING_PALETTE, ...)
}}

scale_fill_danqing <- function(...) {{
  ggplot2::scale_fill_manual(values = DANQING_PALETTE, ...)
}}
"""
    if out_path is not None:
        Path(out_path).write_text(r_code, encoding="utf-8")
    return r_code
