"""Danqing v4.0.0 Render-Time Truth Probes, Per-Call Anti-Bypass AST, Live Pixel Sentinels & Draw.io Export.

Closes real-world visual/provenance gaps across spatial, single-cell, perturbation, and proteomics pipelines:
  1. Per-call AST `BARE_SAVEFIG_WITHOUT_VERIFIED` (blocks mixed pdf-verified / png-bare bypass)
  2. `CLIPPING_GATE_DISABLED` (blocks allow_axis_clipping=True / allow_p10_warnings=True opt-outs)
  3. `UNVERIFIED_MAGIC_ESCAPE_COMMENT` (requires rationale >= 8 chars on inline opt-out tags)
  4. `HARDCODED_STAT_LITERAL_IN_PLOT` (flags entity-bound static stat literals loaded dynamically from domain packs)
  5. Live Matplotlib Render-Time Truth Probes embedded in `.canvas.json`:
     - `BLANK_DATA_PANEL_DETECTED`
     - `PLOTTED_N_VS_LABEL_MISMATCH`
     - `UNLABELED_NAN_CELLS_ON_DIVERGING_HEATMAP`
     - `SCALEBAR_TEXT_CLIPPED_OUTSIDE_AXES`
     - `HOLLOW_CLAIM_BINDING`
  6. Live-slide pixel sentinels (`EDGE_CLIP`, `HOLLOW_SLIDE`) + 2x2 contact sheet builder
  7. Editable `.drawio` (mxGraph XML) export from `danqing.figure_spec.v1.0`.
"""
from __future__ import annotations

import ast
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .triad_contract import load_merged_domain_pack_lists

_DIVERGING_CMAP_PREFIXES = (
    "rdbu", "coolwarm", "bwr", "seismic", "piyg", "prgn", "brbg", "vlag", "icefire",
)
_SCALEBAR_TEXT_RE = re.compile(r"^\s*\d+(?:\.\d+)?\s*(?:µm|μm|um|mm)\s*$", re.I)
_PAIRED_N_RE = re.compile(r"(?i)\bn\s*=\s*(\d+)\s*(?:paired|patients?|donors?|mice)\b")
_ND_LABEL_RE = re.compile(r"(?i)\b(?:nd|na|n/a|missing|unmeasured)\b")

_DANQING_ESCAPE_RE = re.compile(
    r"#\s*(DANQING_INTERNAL_ONLY|DIVERGING_NORM_VERIFIED|MIXED_UNIT_AXIS_VERIFIED|CLIPPING_OPT_OUT_VERIFIED)\b([^\n]*)"
)
def _build_hardcoded_entity_stat_re() -> re.Pattern[str]:
    dp_lists = load_merged_domain_pack_lists()
    raw_terms = list(dp_lists.get("entity_aliases") or ()) + list(dp_lists.get("domain_terms_legacy_migrated") or ())
    esc_terms = sorted(
        {re.escape(t) for t in raw_terms if isinstance(t, str) and len(t) >= 3 and re.match(r"^[A-Za-z][A-Za-z0-9_-]+$", t)},
        key=len,
        reverse=True,
    )
    # Include IFN-?TAM flexibility while keeping terms loaded from domain packs (zero inline project hardcoding)
    norm_alts = [a.replace(r"IFN\-TAM", r"IFN\-?TAM") for a in esc_terms]
    entity_branch = (rf"\b(?:{'|'.join(norm_alts)})\s+(?:[+-]\d+\.\d+|NS)\b|" if norm_alts else "")
    return re.compile(
        r"(?:[A-Z][A-Z0-9_-]{1,10}\s*\([^)]*(?:\+|-)?\d+\.\d+[^)]*\b(?:NS|q\s*[<=>≥≤]\s*0\.\d+|p\s*[<=>≥≤]\s*0\.\d+)\b|"
        r"\b(?:100%|99\.\d+%)\s+recall\b|"
        + entity_branch
        + r"\bq\s*(?:All|all|global)?\s*[=≥≤<>]\s*0\.\d+|"
        r"\bR²\s*=\s*0?\.\d+|"
        r"\bR\^2\s*=\s*0?\.\d+|"
        r"\b\d{1,3}\.\d+%\s+(?:Durv|Pembro|Atezo|Nivo|Ipi|SBRT|ICB|ORR|DCR|OS|PFS|EFS)\b|"
        r"\b(?:TNBC|HCC|NSCLC|PDAC|CRC|RCC)\s+P\s*[=<>≤≥]\s*0\.\d+)"
    )


_HARDCODED_ENTITY_STAT_RE = _build_hardcoded_entity_stat_re()
_DATA_LOADER_RE = re.compile(
    r"\b(?:read_csv|read_table|read_parquet|read_excel|DictReader|tsv|csv)\b"
)


# ---------------------------------------------------------------------------
# 1. Per-Call AST Anti-Bypass Checks (v3.5.0)
# ---------------------------------------------------------------------------
def audit_script_v350_anti_gaming(
    src: str,
    tree: ast.AST,
    script_path: Path,
    *,
    allow_bare_savefig: bool = False,
) -> list[dict[str, Any]]:
    """Per-call AST anti-bypass checks supplementing v3.4.2 R27 Iron Laws."""
    findings: list[dict[str, Any]] = []
    fname = script_path.name
    is_test = fname.startswith("test_") or "/tests/" in script_path.as_posix()

    # Track functions named savefig_verified so internal wrapper implementation isn't flagged
    internal_wrapper_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "savefig_verified":
            start_ln = getattr(node, "lineno", 0)
            end_ln = getattr(node, "end_lineno", start_ln)
            internal_wrapper_lines.update(range(start_ln, end_ln + 1))

    # Check bare escape comments strictly on REAL tokenize.COMMENT tokens (P0-2 v6.0.0: never match string literals!)
    import io as _io_tok
    import tokenize as _py_tok

    valid_internal_comment = False
    valid_clipping_opt_out = False
    try:
        for tok in _py_tok.generate_tokens(_io_tok.StringIO(src).readline):
            if tok.type != _py_tok.COMMENT:
                continue
            m_esc = _DANQING_ESCAPE_RE.search(tok.string)
            if not m_esc:
                continue
            ln_no = tok.start[0]
            tag = m_esc.group(1)
            tail = m_esc.group(2).lstrip(" :-\t").strip()
            has_rationale = len(tail) >= 8
            if tag == "DANQING_INTERNAL_ONLY" and has_rationale:
                valid_internal_comment = True
            elif tag == "CLIPPING_OPT_OUT_VERIFIED" and has_rationale:
                valid_clipping_opt_out = True
            if not is_test and not has_rationale:
                findings.append(
                    {
                        "rule_code": "UNVERIFIED_MAGIC_ESCAPE_COMMENT",
                        "severity": "HIGH",
                        "line": ln_no,
                        "file": fname,
                        "detail": (
                            f"Line {ln_no} uses bare escape tag '# {tag}' without rationale (>=8 chars after ':')."
                        ),
                    }
                )
    except (_py_tok.TokenError, IndentationError) as tok_exc:
        findings.append(
            {
                "rule_code": "UNVERIFIED_MAGIC_ESCAPE_COMMENT",
                "severity": "HIGH",
                "line": 1,
                "file": fname,
                "detail": f"Tokenization error scanning escape comments in '{fname}': {tok_exc}",
            }
        )

    # 1A. Per-call BARE_SAVEFIG_WITHOUT_VERIFIED (P0-2 v6.0.0: removed "DANQING_OUT_STEM" in src bypass!)
    is_internal = allow_bare_savefig or valid_internal_comment
    if not is_internal:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (
                (isinstance(node.func, ast.Attribute) and node.func.attr == "savefig")
                or (isinstance(node.func, ast.Name) and node.func.id == "savefig")
            ):
                ln = getattr(node, "lineno", 1)
                if ln in internal_wrapper_lines:
                    continue
                findings.append(
                    {
                        "rule_code": "BARE_SAVEFIG_WITHOUT_VERIFIED",
                        "severity": "CRITICAL",
                        "line": ln,
                        "file": fname,
                        "detail": (
                            f"Line {ln} calls bare savefig() directly instead of danqing.savefig_verified; "
                            "every rendered output (.png/.pdf/.svg) must go through savefig_verified."
                        ),
                    }
                )

    # 1B. CLIPPING_GATE_DISABLED (blocks allow_axis_clipping=True / allow_p10_warnings=True in production scripts)
    if not is_test and not valid_clipping_opt_out:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
            if fn != "savefig_verified":
                continue
            for kw in node.keywords:
                if kw.arg in {"allow_axis_clipping", "allow_p10_warnings"}:
                    if isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        ln = getattr(node, "lineno", 1)
                        findings.append(
                            {
                                "rule_code": "CLIPPING_GATE_DISABLED",
                                "severity": "CRITICAL",
                                "line": ln,
                                "file": fname,
                                "detail": (
                                    f"Line {ln} passes {kw.arg}=True to savefig_verified, silently disabling "
                                    "Danqing render-time integrity gates."
                                ),
                            }
                        )

    # 1C. HARDCODED_STAT_LITERAL_IN_PLOT (static literal stat readout in data-loading plotter)
    if not is_test and _DATA_LOADER_RE.search(src):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
            if fn not in {"set_title", "suptitle", "text", "annotate", "figtext", "plot", "scatter", "bar", "barh"}:
                continue
            # Inspect ONLY pure ast.Constant strings (f-strings are ast.JoinedStr and excluded -> zero FP on dynamic formatting)
            str_nodes: list[ast.Constant] = []
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    str_nodes.append(arg)
            for kw in node.keywords:
                if kw.arg in {"label", "s", "text", "title"} and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    str_nodes.append(kw.value)
            for sn in str_nodes:
                if _HARDCODED_ENTITY_STAT_RE.search(sn.value):
                    ln = getattr(sn, "lineno", getattr(node, "lineno", 1))
                    findings.append(
                        {
                            "rule_code": "HARDCODED_STAT_LITERAL_IN_PLOT",
                            "severity": "HIGH",
                            "line": ln,
                            "file": fname,
                            "detail": (
                                f"Line {ln} embeds hardcoded entity statistic literal '{sn.value[:80]}' "
                                "in a data-driven plot script; format dynamically from primary TSV/ledger values."
                            ),
                        }
                    )
                    break

    return findings


# ---------------------------------------------------------------------------
# 2. Live Matplotlib Render-Time Truth Probes (written into .canvas.json)
# ---------------------------------------------------------------------------
def extract_render_truth_probes(fig: Any, manifest: dict[str, Any]) -> dict[str, Any]:
    """Inspect live Matplotlib figure artists at savefig_verified time to prevent silent visual lies."""
    hits: list[dict[str, Any]] = []
    axes_summary: list[dict[str, Any]] = []

    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
    except Exception as draw_exc:
        renderer = None
        hits.append(
            {
                "rule_code": "RENDER_DRAW_EXCEPTION",
                "severity": "HIGH",
                "axis_index": -1,
                "detail": f"fig.canvas.draw() failed during render truth probing: {type(draw_exc).__name__}: {draw_exc}",
            }
        )

    for idx, ax in enumerate(getattr(fig, "axes", [])):
        if not ax.get_visible():
            continue
        gid = str(ax.get_gid() or "")
        label_str = str(ax.get_label() or "")
        if "colorbar" in label_str.lower() or "colorbar" in gid.lower():
            continue

        title_txt = str(ax.get_title() or "").strip()
        xlabel_txt = str(ax.get_xlabel() or "").strip()
        ylabel_txt = str(ax.get_ylabel() or "").strip()

        n_lines = len([ln for ln in ax.lines if ln.get_visible()])
        n_colls = len([c for c in ax.collections if c.get_visible()])
        n_imgs = len([im for im in ax.images if im.get_visible()])
        # Exclude axes background patch; count plotted data patches/bars
        bg_patch = getattr(ax, "patch", None)
        n_patches = len([p for p in ax.patches if p is not bg_patch and p.get_visible()])
        n_points = 0
        for c in ax.collections:
            if not c.get_visible():
                continue
            try:
                offs = c.get_offsets()
                if offs is not None and len(offs) > 0:
                    n_points += int(len(offs))
            except (AttributeError, TypeError, ValueError):
                pass

        ax_texts = [t for t in ax.texts if t.get_visible() and str(t.get_text() or "").strip()]
        text_strings = [str(t.get_text()).strip() for t in ax_texts]

        # Probe 2A: BLANK_DATA_PANEL_DETECTED
        has_axis_framing = bool(ax.axison and (title_txt or xlabel_txt or ylabel_txt))
        is_blank = bool(
            has_axis_framing
            and n_lines == 0
            and n_colls == 0
            and n_imgs == 0
            and n_patches == 0
            and len(ax_texts) <= 1
        )
        if is_blank:
            hits.append(
                {
                    "rule_code": "BLANK_DATA_PANEL_DETECTED",
                    "severity": "CRITICAL",
                    "axis_index": idx,
                    "detail": (
                        f"Data panel axis #{idx} ('{title_txt or xlabel_txt or ylabel_txt}') rendered 0 data artists "
                        "(likely silent key/filter mismatch producing an empty panel)."
                    ),
                }
            )

        # Probe 2B: PLOTTED_N_VS_LABEL_MISMATCH (paired-line n=K vs real 2-point lines M)
        combined_header = " | ".join([title_txt] + text_strings[:6])
        m_pn = _PAIRED_N_RE.search(combined_header)
        if m_pn:
            claimed_n = int(m_pn.group(1))
            paired_2pt_lines = 0
            for ln_art in ax.lines:
                if not ln_art.get_visible():
                    continue
                try:
                    xd = np.asarray(ln_art.get_xdata(), dtype=float)
                    yd = np.asarray(ln_art.get_ydata(), dtype=float)
                    if xd.size == 2 and yd.size == 2 and np.all(np.isfinite(xd)) and np.all(np.isfinite(yd)):
                        # [P1-11 v6.0.0]: Include unchanged paired 2-point lines (y1 == y0, x1 != x0)
                        # while still excluding full-span horizontal/vertical reference lines.
                        dx_ln = abs(float(xd[1]) - float(xd[0]))
                        dy_ln = abs(float(yd[1]) - float(yd[0]))
                        xl0_r, xl1_r = ax.get_xlim()
                        x_span_r = max(abs(float(xl1_r) - float(xl0_r)), 1e-9)
                        is_full_ref_h = dy_ln <= 1e-9 and dx_ln >= 0.85 * x_span_r
                        if dx_ln > 1e-9 and not is_full_ref_h:
                            paired_2pt_lines += 1
                except (AttributeError, TypeError, ValueError):
                    continue
            if 2 <= paired_2pt_lines <= 60 and claimed_n >= 2 and paired_2pt_lines != claimed_n:
                hits.append(
                    {
                        "rule_code": "PLOTTED_N_VS_LABEL_MISMATCH",
                        "severity": "CRITICAL",
                        "axis_index": idx,
                        "detail": (
                            f"Axis #{idx} ('{title_txt}') claims n={claimed_n} paired observations, "
                            f"but rendered {paired_2pt_lines} paired connector lines."
                        ),
                    }
                )

        # Probe 2C: UNLABELED_NAN_CELLS_ON_DIVERGING_HEATMAP
        has_nd_text = any(_ND_LABEL_RE.search(ts) for ts in text_strings)
        for art in list(ax.images) + list(ax.collections):
            if not art.get_visible():
                continue
            cmap = getattr(art, "cmap", None)
            cname = str(getattr(cmap, "name", "") or "").lower()
            if not any(cname.startswith(pref) for pref in _DIVERGING_CMAP_PREFIXES):
                continue
            arr = art.get_array()
            if arr is None:
                continue
            try:
                if np.ma.isMaskedArray(arr):
                    n_nan = int(np.ma.count_masked(arr)) + int(np.sum(np.isnan(np.asarray(arr.compressed(), dtype=float))))
                else:
                    raw_a = np.asarray(arr, dtype=float)
                    n_nan = int(np.sum(np.isnan(raw_a)))
            except (AttributeError, TypeError, ValueError):
                n_nan = 0
            if n_nan > 0 and not has_nd_text:
                hits.append(
                    {
                        "rule_code": "UNLABELED_NAN_CELLS_ON_DIVERGING_HEATMAP",
                        "severity": "CRITICAL",
                        "axis_index": idx,
                        "detail": (
                            f"Axis #{idx} diverging heatmap ('{cname}') has {n_nan} NaN/masked cell(s) "
                            "with zero explicit 'ND'/'NA' text annotations."
                        ),
                    }
                )
                break

        # Probe 2D: SCALEBAR_TEXT_CLIPPED_OUTSIDE_AXES
        if renderer is not None:
            try:
                ax_bbox = ax.get_window_extent(renderer=renderer)
                for t_art in ax_texts:
                    ts = str(t_art.get_text() or "").strip()
                    if not _SCALEBAR_TEXT_RE.match(ts):
                        continue
                    tb = t_art.get_window_extent(renderer=renderer)
                    if tb.x0 < ax_bbox.x0 - 1.5 or tb.x1 > ax_bbox.x1 + 1.5 or tb.y0 < ax_bbox.y0 - 1.5 or tb.y1 > ax_bbox.y1 + 1.5:
                        hits.append(
                            {
                                "rule_code": "SCALEBAR_TEXT_CLIPPED_OUTSIDE_AXES",
                                "severity": "CRITICAL",
                                "axis_index": idx,
                                "detail": (
                                    f"Scale bar label '{ts}' in axis #{idx} extends outside axis bounds "
                                    "(risk of digit truncation such as '25 um' -> '5 um')."
                                ),
                            }
                        )
                        break
            except (AttributeError, TypeError, ValueError):
                pass

        # Probe 2F (v3.6.2): ZERO_SAMPLE_PLOTTED_CATEGORY (0-height labeled bar series OR % stacked bar dropping a class)
        try:
            from matplotlib.container import BarContainer
            bar_conts = [c for c in getattr(ax, "containers", []) if isinstance(c, BarContainer)]
            if bar_conts:
                zero_labeled: list[str] = []
                for bc in bar_conts:
                    blbl = str(bc.get_label() or "").strip()
                    if not blbl or blbl.startswith("_"):
                        continue
                    hs = [abs(float(r.get_height())) for r in bc.patches if r.get_visible()]
                    ws = [abs(float(r.get_width())) for r in bc.patches if r.get_visible()]
                    if hs and ws and (max(hs) <= 1e-12 or max(ws) <= 1e-12):
                        zero_labeled.append(blbl)
                if zero_labeled:
                    hits.append(
                        {
                            "rule_code": "ZERO_SAMPLE_PLOTTED_CATEGORY",
                            "severity": "CRITICAL",
                            "axis_index": idx,
                            "zero_categories": zero_labeled,
                            "detail": (
                                f"Axis #{idx} ('{title_txt or ylabel_txt}') contains legend-labeled category series "
                                f"{zero_labeled} with 0 plotted bar magnitude across all groups (likely key mismatch)."
                            ),
                        }
                    )
                is_pct_composition = bool(
                    len(bar_conts) >= 2
                    and re.search(r"(?i)(?:%|percent|proportion|share|composition|fraction)", ylabel_txt)
                    and not re.search(r"(?i)(?:subset|filter|top\s+\d|change|delta|diff|error|rate|recall|precision|survival)", ylabel_txt + " " + title_txt)
                    and not getattr(ax, "_danqing_subset_bar_ok", False)
                )
                if is_pct_composition:
                    col_stacks: dict[float, list[tuple[float, float]]] = {}
                    for bc in bar_conts:
                        for r in bc.patches:
                            if not r.get_visible():
                                continue
                            xc = round(float(r.get_x()) + 0.5 * float(r.get_width()), 2)
                            col_stacks.setdefault(xc, []).append((float(r.get_y()), float(r.get_height())))
                    stacked_tops: list[float] = []
                    for _xc, segs in col_stacks.items():
                        if len(segs) >= 2 and any(y0 > 0.5 for y0, _h in segs):
                            top_y = max(y0 + h for y0, h in segs)
                            if top_y > 1.5:
                                stacked_tops.append(top_y)
                    if stacked_tops and min(stacked_tops) < 98.0 and max(stacked_tops) <= 101.0:
                        hits.append(
                            {
                                "rule_code": "ZERO_SAMPLE_PLOTTED_CATEGORY",
                                "severity": "CRITICAL",
                                "axis_index": idx,
                                "min_stack_pct": round(min(stacked_tops), 2),
                                "detail": (
                                    f"Axis #{idx} ('{title_txt or ylabel_txt}') percentage stacked bar sums to "
                                    f"{min(stacked_tops):.1f}% (< 98.0%), indicating a silently dropped category."
                                ),
                            }
                        )
        except (ImportError, AttributeError, TypeError, ValueError):
            pass

        axes_summary.append(
            {
                "axis_index": idx,
                "title": title_txt,
                "xlabel": xlabel_txt,
                "ylabel": ylabel_txt,
                "n_lines": n_lines,
                "n_points": n_points,
                "n_patches": n_patches,
                "n_images": n_imgs,
                "is_blank_data_panel": is_blank,
                "texts_sample": text_strings[:30],
            }
        )

    # Probe 2E: HOLLOW_CLAIM_BINDING (bind_claim called with claim_id only & all numeric/semantic fields null)
    for ch in manifest.get("claim_handles") or []:
        if not isinstance(ch, dict):
            continue
        cid = str(ch.get("claim_id") or "").strip()
        if not cid:
            continue
        sem_vals = [
            ch.get(k)
            for k in ("value", "p_value", "fdr", "q_value", "ci_low", "ci_high", "direction", "entity_label", "metric")
        ]
        if all(v is None or (isinstance(v, str) and not v.strip()) for v in sem_vals):
            hits.append(
                {
                    "rule_code": "HOLLOW_CLAIM_BINDING",
                    "severity": "CRITICAL",
                    "claim_id": cid,
                    "detail": (
                        f"bind_claim('{cid}') left all semantic/numeric fields null "
                        "(value, p_value, fdr, ci, direction, entity_label); vacuous binding is forbidden."
                    ),
                }
            )

    return {
        "schema_version": "danqing.render_truth_probes.v1.0",
        "axes_count": len(axes_summary),
        "axes_summary": axes_summary,
        "hits": hits,
    }


# ---------------------------------------------------------------------------
# 3. Live-Slide Pixel Sentinels & 2x2 Contact Sheet Builder (MASLD-HCC R29)
# ---------------------------------------------------------------------------
def _is_piecewise_constant_stripe(line_rgb: np.ndarray, *, max_step: float = 4.0, min_const_frac: float = 0.98) -> bool:
    """Return True if a 1-px border line is a solid or piecewise-constant decorative chrome ribbon
    (e.g. 1-3 color segments with >=98% flat adjacent pixel steps, zero text/tick strokes)."""
    if line_rgb.shape[0] < 8:
        return False
    diffs = np.max(np.abs(np.diff(line_rgb, axis=0)), axis=1)
    return float(np.mean(diffs < float(max_step))) >= float(min_const_frac)


def _strip_chrome_ribbon_depth(
    arr: np.ndarray,
    side: str,
    *,
    max_frac: float = 0.025,
    dark_lum_thresh: float = 150.0,
) -> int:
    """Measure thickness (in px, capped at 2.5% of canvas dim) of a continuous piecewise-constant
    decorative chrome stripe flush against the given edge."""
    h, w, _ = arr.shape
    max_d = max(2, int(round((h if side in ("top", "bottom") else w) * float(max_frac))))
    depth = 0
    for idx in range(max_d):
        if side == "top":
            line = arr[idx, :, :]
        elif side == "bottom":
            line = arr[h - 1 - idx, :, :]
        elif side == "left":
            line = arr[:, idx, :]
        else:
            line = arr[:, w - 1 - idx, :]
        line_lum = 0.299 * line[:, 0] + 0.587 * line[:, 1] + 0.114 * line[:, 2]
        # Only strip dark/colored decorative ribbons that are piecewise-constant along the full span
        if float(np.mean(line_lum < dark_lum_thresh)) >= 0.90 and _is_piecewise_constant_stripe(line):
            depth += 1
        else:
            break
    return depth


def scan_slide_pixel_sentinels(
    image_paths: Sequence[str | Path],
    *,
    edge_clip_dark_px_threshold: int = 18,
    hollow_white_pct_threshold: float = 96.5,
) -> dict[str, Any]:
    """Run deterministic R29-style EDGE_CLIP and HOLLOW_SLIDE pixel sentinels on live slide PNGs.

    v3.6.1:
      - Dark full-bleed cover/divider slides (`mean_lum < 85`): invert polarity and flag bright
        foreground content (`lum > 180`) clipped against the 2-px perimeter.
      - Light content slides: strip continuous piecewise-constant decorative chrome ribbons
        (<= 2.5% canvas dim, >= 98% flat adjacent pixel steps) before measuring 2-px border dark ink.
    """
    from PIL import Image

    findings: list[dict[str, Any]] = []
    per_slide: list[dict[str, Any]] = []
    for raw_p in image_paths:
        p = Path(raw_p)
        if not p.is_file() or p.name.lower().startswith("contact_sheet"):
            continue
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        h, w = lum.shape
        mean_lum = float(np.mean(lum))
        is_dark_theme = mean_lum < 85.0
        near_white_pct = float(np.mean(lum >= 245.0) * 100.0)

        stripped_chrome: dict[str, int] = {"top": 0, "bottom": 0, "left": 0, "right": 0}
        if is_dark_theme:
            # Inverted polarity for dark full-bleed covers: detect bright text/graphic touching 2-px edge
            top_hit = int(np.sum(lum[:2, :] > 180.0))
            bot_hit = int(np.sum(lum[-2:, :] > 180.0))
            left_hit = int(np.sum(lum[:, :2] > 180.0))
            right_hit = int(np.sum(lum[:, -2:] > 180.0))
            max_border_dark = max(top_hit, bot_hit, left_hit, right_hit)
            polarity_desc = "bright pixels (>180 lum on dark-theme slide)"
        else:
            t_d = _strip_chrome_ribbon_depth(arr, "top")
            b_d = _strip_chrome_ribbon_depth(arr, "bottom")
            l_d = _strip_chrome_ribbon_depth(arr, "left")
            r_d = _strip_chrome_ribbon_depth(arr, "right")
            stripped_chrome = {"top": t_d, "bottom": b_d, "left": l_d, "right": r_d}
            y0, y1 = min(t_d, max(0, h - 4)), max(h - b_d, min(h, t_d + 4))
            x0, x1 = min(l_d, max(0, w - 4)), max(w - r_d, min(w, l_d + 4))
            body_lum = lum[y0:y1, x0:x1]
            top_hit = int(np.sum(body_lum[:2, :] < 110.0))
            bot_hit = int(np.sum(body_lum[-2:, :] < 110.0))
            left_hit = int(np.sum(body_lum[:, :2] < 110.0))
            right_hit = int(np.sum(body_lum[:, -2:] < 110.0))
            max_border_dark = max(top_hit, bot_hit, left_hit, right_hit)
            polarity_desc = "dark pixels (<110 lum)"

        slide_flags: list[str] = []
        if max_border_dark >= edge_clip_dark_px_threshold:
            slide_flags.append("EDGE_CLIP")
            findings.append(
                {
                    "rule_code": "LIVE_SLIDE_EDGE_CLIP",
                    "severity": "HIGH",
                    "file": p.name,
                    "detail": f"Slide '{p.name}' has {max_border_dark} {polarity_desc} on 2-px border.",
                }
            )
        if (not is_dark_theme) and near_white_pct >= hollow_white_pct_threshold:
            slide_flags.append("HOLLOW_SLIDE")
            findings.append(
                {
                    "rule_code": "LIVE_SLIDE_HOLLOW_CANVAS",
                    "severity": "HIGH",
                    "file": p.name,
                    "detail": f"Slide '{p.name}' is {near_white_pct:.2f}% near-white (>= {hollow_white_pct_threshold}%).",
                }
            )
        per_slide.append(
            {
                "file": p.name,
                "width": w,
                "height": h,
                "mean_lum": round(mean_lum, 2),
                "is_dark_theme": is_dark_theme,
                "stripped_chrome_px": stripped_chrome,
                "max_border_dark_px": max_border_dark,
                "near_white_pct": round(near_white_pct, 2),
                "flags": slide_flags,
            }
        )

    return {
        "status": "SENTINELS-CLEAN" if not findings else "SENTINELS-FLAGGED",
        "slides_checked": len(per_slide),
        "per_slide": per_slide,
        "findings": findings,
    }


def build_live_sweep_contact_sheets(
    image_paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    tile_w: int = 1600,
    tile_h: int = 900,
    header_h: int = 36,
) -> list[Path]:
    """Assemble 2x2 Lanczos contact sheets (3200x1872 px default) for zero-trust visual cold-read."""
    from PIL import Image, ImageDraw

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    valid_imgs = [Path(p) for p in image_paths if Path(p).is_file()]
    sheets: list[Path] = []
    sheet_w = tile_w * 2
    sheet_h = (tile_h + header_h) * 2

    for batch_idx in range(0, len(valid_imgs), 4):
        batch = valid_imgs[batch_idx : batch_idx + 4]
        canvas = Image.new("RGB", (sheet_w, sheet_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for pos, img_p in enumerate(batch):
            r, c = divmod(pos, 2)
            ox = c * tile_w
            oy = r * (tile_h + header_h)
            draw.rectangle([ox, oy, ox + tile_w, oy + header_h], fill=(22, 33, 58))
            draw.text((ox + 12, oy + 10), img_p.name, fill=(255, 255, 255))
            tile = Image.open(img_p).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            canvas.paste(tile, (ox, oy + header_h))
        sheet_p = out_root / f"contact_sheet_{(batch_idx // 4) + 1:03d}.png"
        canvas.save(sheet_p)
        sheets.append(sheet_p)
    return sheets


# ---------------------------------------------------------------------------
# 4. Editable `.drawio` (mxGraph XML) Exporter for FigureSpec (absorbed from topconf)
# ---------------------------------------------------------------------------
def export_figure_spec_to_drawio(spec: dict[str, Any], out_path: str | Path) -> Path:
    """Export a coordinate-free `danqing.figure_spec.v1.0` dict to editable `.drawio` mxGraph XML."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    mxfile = ET.Element("mxfile", host="danqing-v3.5.0", agent="danqing")
    diagram = ET.SubElement(mxfile, "diagram", id="danqing_spec", name=str(spec.get("title") or "FigureSpec"))
    model = ET.SubElement(diagram, "mxGraphModel", dx="1200", dy="800", grid="1", gridSize="10", page="1")
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")

    zones = spec.get("zones") or []
    nodes = spec.get("nodes") or []
    edges = spec.get("edges") or []

    zone_ids: dict[str, str] = {}
    node_cell_ids: dict[str, str] = {}
    next_id = 2

    # Lay out zones horizontally and stack nodes cleanly inside each zone
    nodes_by_zone: dict[str, list[dict[str, Any]]] = {}
    for nd in nodes:
        zid = str(nd.get("zone") or nd.get("zone_id") or "_default")
        nodes_by_zone.setdefault(zid, []).append(nd)

    if not zones:
        zones = [{"id": "_default", "label": str(spec.get("title") or "Main Flow")}]

    col_w = 260
    col_gap = 40
    for z_idx, z in enumerate(zones):
        zid = str(z.get("id") or f"zone_{z_idx}")
        zlabel = str(z.get("label") or z.get("title") or zid)
        z_nodes = nodes_by_zone.get(zid, [])
        zx = 30 + z_idx * (col_w + col_gap)
        zy = 30
        zh = max(140, 60 + len(z_nodes) * 85)
        cid = str(next_id)
        next_id += 1
        zone_ids[zid] = cid
        cell = ET.SubElement(
            root,
            "mxCell",
            id=cid,
            value=zlabel,
            style="rounded=1;whiteSpace=wrap;html=1;fillColor=#F4F6F9;strokeColor=#475569;verticalAlign=top;fontStyle=1;",
            vertex="1",
            parent="1",
        )
        ET.SubElement(cell, "mxGeometry", x=str(zx), y=str(zy), width=str(col_w), height=str(zh), **{"as": "geometry"})

        for n_idx, nd in enumerate(z_nodes):
            nid = str(nd.get("id") or f"n_{z_idx}_{n_idx}")
            nlabel = str(nd.get("label") or nd.get("title") or nid)
            ncid = str(next_id)
            next_id += 1
            node_cell_ids[nid] = ncid
            ncell = ET.SubElement(
                root,
                "mxCell",
                id=ncid,
                value=nlabel,
                style="rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#1E293B;",
                vertex="1",
                parent=cid,
            )
            ET.SubElement(
                ncell,
                "mxGeometry",
                x="20",
                y=str(42 + n_idx * 80),
                width=str(col_w - 40),
                height="56",
                **{"as": "geometry"},
            )

    for e_idx, ed in enumerate(edges):
        src = str(ed.get("source") or ed.get("from") or "")
        dst = str(ed.get("target") or ed.get("to") or "")
        if src not in node_cell_ids or dst not in node_cell_ids:
            continue
        ecid = str(next_id)
        next_id += 1
        elabel = str(ed.get("label") or "")
        ecell = ET.SubElement(
            root,
            "mxCell",
            id=ecid,
            value=elabel,
            style="edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=#334155;",
            edge="1",
            parent="1",
            source=node_cell_ids[src],
            target=node_cell_ids[dst],
        )
        ET.SubElement(ecell, "mxGeometry", relative="1", **{"as": "geometry"})

    tree = ET.ElementTree(mxfile)
    tree.write(out_p, encoding="utf-8", xml_declaration=True)
    return out_p
