"""P5 Deterministic Visual, Statistical Graphics & Projected Typography Forensics (`danqing.visual_hygiene`).

Offline deterministic gates complementing Danqing's vector/table/image forensics:
  1. `audit_plotting_script(path, target_width_in=9.2)`: AST + source audit for
     projected font floor (`eff_pt >= 7.0 pt`), selective bold hierarchy
     (`bold_ratio <= 0.75`), non-zero bar baselines, impossible `%` / `[0, 1]` bounds,
     polar radial limits, `Arial`-first math Unicode tofu traps, and internal audit
     vocabulary leakage into rendered plotting strings.
  2. `check_figure_collisions(fig, min_pad_px=2.0)`: Pre-`savefig` live Matplotlib
     `get_window_extent(renderer)` collision audit across `Text`, `Legend`,
     `FancyBboxPatch` card borders (including text overflow), `PathCollection` dots,
     `BarContainer` bars, `LineCollection` errorbars, `Colorbar`, and `PolarAxes`
     titles / tick labels.
  3. `audit_microscopy_luminance(image_paths, min_l=95.0, max_delta_l=22.0)`:
     Brightfield microscopy foreground luminance continuity gated by `IQR >= 12.0`
     photographic texture guard so flat solid vector fills never false-trigger.
  4. `check_uncropped_multipanel_raster(image_path, max_blank_frac=0.35)`:
     Detects uncropped multi-panel or shrink-pasted raster crops with excessive
     lateral near-white margins.
"""

from __future__ import annotations

import ast
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

_COLUMN_WIDTH_IN: dict[str, float] = {
    "single": 88.0 / 25.4,
    "one_half": 120.0 / 25.4,
    "double": 183.0 / 25.4,
    "slide": 254.0 / 25.4,
}

_MATH_UNICODE_GLYPHS: tuple[str, ...] = ("∥", "⊕", "⇒", "⊥")

_BOLD_WEIGHT_NAMES = {
    "bold",
    "semibold",
    "demibold",
    "demi",
    "heavy",
    "black",
    "extrabold",
    "ultrabold",
}
_REGULAR_WEIGHT_NAMES = {
    "normal",
    "regular",
    "medium",
    "light",
    "book",
    "ultralight",
}

_HEADER_CALL_NAMES = {
    "set_title",
    "suptitle",
    "set_xlabel",
    "set_ylabel",
    "title",
    "xlabel",
    "ylabel",
}
_BODY_CALL_NAMES = {
    "text",
    "figtext",
    "annotate",
    "legend",
    "table",
    "tick_params",
    "set_xticklabels",
    "set_yticklabels",
}
_TEXT_PLOTTING_CALLS = _HEADER_CALL_NAMES | _BODY_CALL_NAMES | {
    "set",
    "bar",
    "barh",
    "plot",
    "scatter",
    "pie",
    "boxplot",
    "violinplot",
}

_INTERNAL_AUDIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("(Honest)", re.compile(r"\(honest\)", re.IGNORECASE)),
    ("Honest Limitations", re.compile(r"\bhonest\s+limitations?\b", re.IGNORECASE)),
    ("slide-floor honesty", re.compile(r"\bslide[- ]floor\s+honesty\b", re.IGNORECASE)),
    ("Kill-Shot", re.compile(r"\bkill[- ]shot\b", re.IGNORECASE)),
    ("Prosecutor", re.compile(r"\bprosecutor\b", re.IGNORECASE)),
    ("Anti-Leniency", re.compile(r"\banti[- ]leniency\b", re.IGNORECASE)),
    ("Clean7", re.compile(r"\bclean7\b", re.IGNORECASE)),
    ("Admissible", re.compile(r"\badmissible\b", re.IGNORECASE)),
    (
        "L0_L4_ARCH",
        re.compile(
            r"\bL0\s*[-–—]+\s*L[1-4]\b|\bL[0-4]\s+(?:Raw\s+Read[- ]?Only|Claim[- ]?Bound|Frozen\s+Foundations?)\b",
            re.IGNORECASE,
        ),
    ),
    ("DYNAMIC_CLAIMS", re.compile(r"\bDynamic\s+Claims?\b", re.IGNORECASE)),
    (
        "NULL_TAGGED_CLAIMS",
        re.compile(
            r"\bNull[- ]?Tagged\s+Claims?\b|\b\d[\d,]*\s+(?:Dynamic\s+|Null[- ]?(?:Tagged\s+)?)?Claims\b",
            re.IGNORECASE,
        ),
    ),
    ("LEDGER_VERIFIED", re.compile(r"\bLedger[- ]?Verified\b|\bCLAIMS_LEDGER\b", re.IGNORECASE)),
    ("BRACKET_RESOLVED", re.compile(r"\[[^\]\n]{1,40}\bRESOLVED\b\]", re.IGNORECASE)),
    ("CLEAN_COHORT_INTERNAL", re.compile(r"\bClean[- ]?(?:[1-9]\d?)\b", re.IGNORECASE)),
    ("WAVE_INTERNAL", re.compile(r"\bWave\s+[1-9]\b", re.IGNORECASE)),
    ("SAP_VERSION_INTERNAL", re.compile(r"\bSAP\s+v\d+(?:\.\d+)?\b", re.IGNORECASE)),
    ("INTERNAL_DECK_CODE", re.compile(r"\b(?:EX[12]|Main[12])\b")),
    ("EXTENDED_DATA_PREFIX", re.compile(r"(?:^|\b)Extended\s+Data\s+\d+\s*:", re.IGNORECASE)),
)

_CONSOLE_JARGON_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Palantir pseudotime", re.compile(r"\bpalantir\s+pseudotime\b", re.IGNORECASE)),
    ("Firth HR", re.compile(r"\bfirth\s+hr\b", re.IGNORECASE)),
    ("Plate-2", re.compile(r"\bplate[- ]?2\b", re.IGNORECASE)),
    ("Tobit", re.compile(r"\btobit\b", re.IGNORECASE)),
    ("All-N FDR dagger", re.compile(r"†\s*all[- ]?\d+\s*fdr", re.IGNORECASE)),
    ("(CLR)", re.compile(r"\(\s*clr\s*\)", re.IGNORECASE)),
    ("Maxstat perm.", re.compile(r"\bmaxstat\s+perm\.?\b", re.IGNORECASE)),
)

_MOUSE_ONLY_UPPER_GENES: dict[str, str] = {
    "FCGR4": "FCGR3A/FCGR3B",
    "SIGLECF": "SIGLEC8",
    "LY6G": "human neutrophil marker (no human LY6G ortholog)",
    "LY6C1": "mouse Ly6c1 (no human LY6C1 ortholog)",
    "LY6C2": "mouse Ly6c2 (no human LY6C2 ortholog)",
    "H2-K1": "HLA-A/B/C",
    "H2-D1": "HLA-A/B/C",
    "H2-AB1": "HLA-DQB1/DRB1",
    "H2-AA": "HLA-DQA1/DRA",
    "H2-EB1": "HLA-DRB1",
    "CHIL3": "mouse Chil3/Ym1 (no human CHIL3)",
    "MCPT1": "TPSAB1/CMA1",
    "MCPT2": "TPSAB1/CMA1",
    "MCPT4": "CMA1",
    "MCPT8": "mouse basophil Mcpt8",
    "HBB-BS": "HBB",
    "HBA-A1": "HBA1/HBA2",
}

_HUMAN_COHORT_SIGNAL_RE = re.compile(
    r"(?:TCGA(?:-[A-Z0-9]+)?|GSE\d{4,}|\bhuman\b|\bpatients?\b|\bclinical\s+cohort\b|人类|患者|人肝癌)",
    re.IGNORECASE,
)
_MOUSE_QUALIFIER_RE = re.compile(
    r"(?:\bmouse\b|\bmurine\b|\bortholog\w*\b|\bhomolog\w*\b|↔|小鼠|同源|对应|HDTVi)",
    re.IGNORECASE,
)


def check_species_symbol_coherence(
    items: Sequence[tuple[int | str, str]],
    *,
    combined_context: bool = False,
) -> list[dict[str, Any]]:
    """Detect mouse-exclusive uppercase gene symbols inside human-cohort labels without ortholog qualifiers."""
    findings: list[dict[str, Any]] = []
    if not items:
        return findings

    combined_text = "\n".join(str(txt or "") for _, txt in items)
    combined_is_pure_human = bool(
        combined_context
        and _HUMAN_COHORT_SIGNAL_RE.search(combined_text)
        and not _MOUSE_QUALIFIER_RE.search(combined_text)
    )

    seen: set[tuple[str, str]] = set()
    for loc, raw_txt in items:
        txt = str(raw_txt or "")
        if not txt.strip():
            continue
        local_is_pure_human = bool(
            _HUMAN_COHORT_SIGNAL_RE.search(txt) and not _MOUSE_QUALIFIER_RE.search(txt)
        )
        if not (combined_is_pure_human or local_is_pure_human):
            continue
        if _MOUSE_QUALIFIER_RE.search(txt):
            continue
        for tok, human_eq in _MOUSE_ONLY_UPPER_GENES.items():
            rx = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])")
            if rx.search(txt) and (str(loc), tok) not in seen:
                seen.add((str(loc), tok))
                findings.append(
                    {
                        "rule": "SPECIES_ORTHOLOG_MISMATCH",
                        "severity": "HIGH",
                        "location": loc,
                        "gene": tok,
                        "human_counterpart": human_eq,
                        "detail": (
                            f"Mouse-exclusive symbol '{tok}' appears in human-cohort context without "
                            f"mouse/ortholog qualifier (expected human counterpart: {human_eq})"
                        ),
                    }
                )
    return findings


_STAT_VAR_NAMES: frozenset[str] = frozenset(
    {
        "hrs",
        "ors",
        "aucs",
        "aurocs",
        "pvals",
        "p_vals",
        "fdrs",
        "padj",
        "qvals",
        "nes",
        "stat_vals",
        "t_vals",
        "z_vals",
        "logfcs",
        "log2fcs",
        "betas",
        "rhos",
        "corrs",
        "effs",
        "ci_low",
        "ci_high",
    }
)
_EXCLUDED_ARRAY_NAMES: frozenset[str] = frozenset(
    {
        "figsize",
        "bbox_to_anchor",
        "width_ratios",
        "height_ratios",
        "lims",
        "xlim",
        "ylim",
        "ticks",
        "xticks",
        "yticks",
        "quantile",
        "quantiles",
        "probs",
        "color",
        "colors",
        "c",
        "edgecolor",
        "edgecolors",
        "facecolor",
        "facecolors",
        "ecolor",
        "rgb",
        "rgba",
    }
)
_QUANTILE_GRID: frozenset[float] = frozenset(
    {0.01, 0.025, 0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95, 0.975, 0.99}
)
_PVAL_IDENT_RE = re.compile(
    r"^(?:p|pval|p_val|pvalue|p_value|fdr|bh_fdr|padj|p_adj|adj_p|q|qval|q_val|perm_p|mwu_p)$"
    r"|(?:_pval|_p_val|_pvalue|_fdr|_padj|_qval)$",
    re.IGNORECASE,
)
_STAT_METRIC_FAMILY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("NES", re.compile(r"\bNES\b|(?i:\bNormalized\s+Enrichment\s+Score\b)")),
    ("T_STAT", re.compile(r"(?i:\bt[- ]?stat(?:istic)?\b)|(?<![A-Za-z0-9_])t\s*=\s*[-+]?\d")),
    ("HAZARD_RATIO", re.compile(r"(?i:\bhazard\s+ratio\b)|\bHR\b(?=\s*[:=(]|$|\s)")),
    ("ODDS_RATIO", re.compile(r"(?i:\bodds\s+ratio\b)|\b(?:aOR|mOR|OR)\s*[:=]\s*[-+]?\d")),
    ("AUROC", re.compile(r"\bAUROC\b|\bAUC\b(?=\s*[:=(]|$|\s)")),
)

_P10_MICROSCOPY_CUE_RE = re.compile(
    r"(?i)(?:h\s*&\s*e|\bhe\b|he_|_he\b|\bhistolog\w*|\bmicroscop\w*|\bbrightfield\b|\bihc\b|"
    r"\bmif\b|\bcodex\b|\bimmunofluorescen\w*|\btissue\b|\bpatholog\w*|\bconfocal\b|"
    r"\bfluorescen\w*|\bwestern\b|\bblot\b|\bmicrograph\b|\bspatial\b|\bstaining\b|"
    r"\bheatmap\b|\bmatrix\b)"
)
_P10_ZERO_ROUNDED_PVAL_RE = re.compile(
    r"(?i)\b(?:p|pval|p[\s_-]?val(?:ue)?|fdr|padj|p[\s_-]?adj|q|q[\s_-]?val(?:ue)?)\s*=\s*0\.0+\b(?!\s*[eE])"
)
_P10_PVAL_FMT_STR_RE = re.compile(
    r"(?i)\b(?:p|pval|p[\s_-]?val(?:ue)?|fdr|padj|p[\s_-]?adj|q|q[\s_-]?val(?:ue)?)\s*=\s*"
    r"(?:%[-+0 #]*\d*\.[123]f|\{[^}]*:\s*\.[123]f\})"
)
_P10_PVAL_PREFIX_RE = re.compile(
    r"(?i)\b(?:p|pval|p[\s_-]?val(?:ue)?|fdr|padj|p[\s_-]?adj|q|q[\s_-]?val(?:ue)?)\s*=\s*$"
)
_P10_PVAL_FLOOR_GUARD_RE = re.compile(
    r"(?i)(?:<\s*(?:0\.0+1|1e-\d+|10\^)|\bformat_p\b|\bfmt_p\b|format\.pval|scales::pvalue|"
    r"\bif\b[^\n]*<\s*0\.0|\bifelse\b[^\n]*<\s*0\.0)"
)
_P10_CI_PHRASE_RE = re.compile(
    r"(?i)\b\d{2}(?:\.\d+)?%\s*(?:ci|conf(?:idence)?\s*interval|cr|hdi)\b"
)
_P10_PROB_SURV_RE = re.compile(
    r"(?i)(?:\bsurvival\b|\bkm\b|\bkaplan\b|\bprobability\b|\bproportion\b|\bfraction\b|"
    r"\bpercent(?:age)?\b|%|\bcumulative\s+incidence\b|\bggsurvplot\b|\bsurvfit\b|"
    r"\bKaplanMeierFitter\b)"
)
_P10_SIGNED_METRIC_RE = re.compile(
    r"(?i)(?:\blog2?(?:fc)?\b|\bz[- ]?score\b|\bdelta\b|Δ|\bchange\b|\bdiff(?:erence)?\b|"
    r"\bcorrelat\w*\b|\bresidual\b|\bsigned\b|\bshift\b|\bnet\b|\bfold\b|"
    r"\bhedges'?\s*g\b|\bub\s*g\b|\bcohen'?s?\s*d\b|\bsmd\b|"
    r"\bpc[1-9]\b|\bpca\b|\bumap\b|\bt-?sne\b)"
)
_P10_INTERNAL_JOBID_LEAK_RE = re.compile(
    r"(?i)(?:\b(?:job[_\s-]?id\s*[:=]?\s*\d{4,}|(?:job|pbs|slurm|run)[_\s-]?#?\d{5,})\b|"
    r"\b(?:clean-\d+|guard\s+r\d+-\d+)\b)|"
    r"\b(?:[BST]\d{1,2}_\d{2}|[ST]\d{2}_[A-Za-z][A-Za-z0-9_]*|Step[_\s]\d{2}_[A-Za-z0-9]+)\b"
)
_P11_RELAXED_010_RE = re.compile(
    r"(?i)\b(?:bh[- ]?fdr|fdr|padj|p[\s_-]?adj|q|p)\s*<=?\s*0?\.10?\b(?!\d)"
)
_P11_BORDERLINE_FDR_RE = re.compile(
    r"(?i)\b(?:bh[- ]?fdr|fdr|padj|p[\s_-]?adj|q|q[\s_-]?val(?:ue)?)\s*=\s*0?\.0[5-9]\d*\b"
)
_P11_EFFECT_RATIO_RE = re.compile(
    r"(?i:\bhazard\s+ratio\b|\bodds\s+ratio\b|\brelative\s+risk\b|\brisk\s+ratio\b|\bhedges['’]?\s*g\b)"
    r"|(?:\b(?:HR|OR|aHR|aOR|mOR)\b)"
)


def _has_floor_guard_nearby(lines: list[str], lineno: int, end_lineno: int | None) -> bool:
    end_ln = end_lineno or lineno
    for idx in range(max(1, lineno - 3), min(len(lines), end_ln + 2) + 1):
        if _P10_PVAL_FLOOR_GUARD_RE.search(lines[idx - 1]):
            return True
    return False


def _is_raster_read_call(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = _call_name(node)
    if fn in ("imread", "load_image"):
        return True
    if fn == "open" and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
        if node.func.value.id == "Image":
            return True
    if fn in ("array", "asarray", "convert") and node.args:
        return _is_raster_read_call(node.args[0])
    if isinstance(node.func, ast.Attribute) and _is_raster_read_call(node.func.value):
        return True
    return False


def _is_strided_tick_expr(node: ast.AST | None) -> tuple[bool, str]:
    """Detect strided category label/tick slicing like `labels[::2]` or `range(0, len(cats), 2)`."""
    if node is None:
        return False, ""
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        step_v = _eval_num(node.slice.step)
        if step_v is not None and abs(step_v) >= 2:
            return True, f"sliced tick/label sequence with step={int(step_v)}"
    if isinstance(node, ast.Call) and _call_name(node) in ("range", "arange") and len(node.args) >= 3:
        step_v = _eval_num(node.args[2])
        stop_const = _eval_num(node.args[1])
        if step_v is not None and abs(step_v) >= 2 and stop_const is None:
            return True, f"strided {_call_name(node)}(..., step={int(step_v)}) on dynamic category count"
    if isinstance(node, ast.ListComp):
        try:
            comp_s = ast.unparse(node)
        except Exception:
            comp_s = ""
        if re.search(r"%\s*[2-9]\b", comp_s) and ('""' in comp_s or "''" in comp_s):
            return True, "modulo-thinned empty tick label comprehension"
    if isinstance(node, (ast.List, ast.Tuple)):
        seq = _eval_str_seq(node)
        if seq is not None and len(seq) >= 4:
            nonempty = [s for s in seq if s.strip()]
            empty_n = len(seq) - len(nonempty)
            if empty_n >= 2 and len(nonempty) >= 2 and len(nonempty) < 0.75 * len(seq):
                return True, f"literal tick label list omits {empty_n}/{len(seq)} labels"
    return False, ""


def _extract_literal_float_seq(node: ast.AST | None) -> list[float] | None:
    """Extract a literal numeric list/tuple or `np.array([...])` sequence."""
    if node is None:
        return None
    if isinstance(node, ast.Call) and _call_name(node) in ("array", "asarray", "float64", "float32") and node.args:
        return _extract_literal_float_seq(node.args[0])
    if isinstance(node, (ast.List, ast.Tuple)):
        vals: list[float] = []
        for el in node.elts:
            v = _eval_num(el)
            if v is None:
                return None
            vals.append(v)
        return vals
    return None


def _is_hardcoded_stat_float_array(vals: list[float], *, is_stat_var: bool) -> bool:
    if len(vals) < 3:
        return False
    non_int_count = sum(1 for v in vals if abs(v - round(v)) > 1e-6)
    if non_int_count < 2:
        return False
    if not is_stat_var:
        # Exclude RGB/RGBA [0..1] length 3-4
        if len(vals) in (3, 4) and all(0.0 <= v <= 1.0 for v in vals):
            return False
        # Exclude standard strictly increasing quantile cutoffs in (0, 1)
        if (
            all(0.0 < v < 1.0 for v in vals)
            and all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
            and all(any(abs(v - q) < 1e-6 for q in _QUANTILE_GRID) for v in vals)
        ):
            return False
    return True


def _extract_pval_ident(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    if isinstance(node, ast.Name):
        return node.id if _PVAL_IDENT_RE.search(node.id) else None
    if isinstance(node, ast.Attribute):
        return node.attr if _PVAL_IDENT_RE.search(node.attr) else None
    if isinstance(node, ast.Subscript):
        s = _eval_str(node.slice)
        if s and _PVAL_IDENT_RE.search(s.strip()):
            return s.strip()
    return None


def _detect_stat_metric_families(texts: list[tuple[int, str]]) -> dict[str, int]:
    """Return mapping of detected incompatible metric family -> first line number."""
    found: dict[str, int] = {}
    for ln, txt in texts:
        if not txt:
            continue
        for fam, pat in _STAT_METRIC_FAMILY_PATTERNS:
            if fam not in found and pat.search(txt):
                found[fam] = ln
    return found


def _has_comment_tag(lines: list[str], lineno: int, end_lineno: int | None, tag: str) -> bool:
    end_ln = end_lineno or lineno
    for idx in range(max(1, lineno - 1), min(len(lines), end_ln) + 1):
        if tag in lines[idx - 1]:
            return True
    return False


def _find_r_call_bodies(src: str, call_pattern: str) -> list[tuple[int, int, str]]:
    """Find balanced `( ... )` bodies for R function calls, respecting quoted strings."""
    out: list[tuple[int, int, str]] = []
    n = len(src)
    for m in re.finditer(call_pattern, src):
        open_idx = src.find("(", m.start())
        if open_idx < 0:
            continue
        depth = 1
        i = open_idx + 1
        in_quote: str | None = None
        while i < n and depth > 0:
            ch = src[i]
            if in_quote is not None:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == in_quote:
                    in_quote = None
            else:
                if ch in ('"', "'"):
                    in_quote = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        out.append((m.start(), open_idx + 1, src[open_idx + 1 : i]))
                        break
            i += 1
    return out


def _eval_num(node: ast.AST | None) -> float | None:
    """Safely evaluate a constant numeric AST expression without executing code."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        v = _eval_num(node.operand)
        if v is None:
            return None
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
        return None
    if isinstance(node, ast.BinOp):
        a = _eval_num(node.left)
        b = _eval_num(node.right)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div) and abs(b) > 1e-12:
            return a / b
    return None


def _eval_str(node: ast.AST | None) -> str | None:
    """Extract constant string content from a string literal or f-string AST node."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = [v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
        return "".join(parts) if parts else None
    return None


def _eval_str_seq(node: ast.AST | None) -> list[str] | None:
    """Extract a list/tuple of string literals from an AST node."""
    if not isinstance(node, (ast.List, ast.Tuple)):
        return None
    out: list[str] = []
    for el in node.elts:
        s = _eval_str(el)
        if s is None:
            return None
        out.append(s)
    return out


def _eval_num_seq(node: ast.AST | None) -> list[float] | None:
    """Extract numeric sequences from list/tuple literals or range/np.arange/np.linspace calls."""
    if isinstance(node, (ast.List, ast.Tuple)):
        vals: list[float] = []
        for el in node.elts:
            v = _eval_num(el)
            if v is None:
                return None
            vals.append(v)
        return vals
    if isinstance(node, ast.Call):
        fn = _call_name(node)
        if fn in ("range", "arange"):
            nums = [_eval_num(a) for a in node.args]
            if any(v is None for v in nums) or not nums:
                return None
            if len(nums) == 1:
                start, stop, step = 0.0, float(nums[0]), 1.0
            elif len(nums) == 2:
                start, stop, step = float(nums[0]), float(nums[1]), 1.0
            else:
                start, stop, step = float(nums[0]), float(nums[1]), float(nums[2])
            if abs(step) < 1e-12:
                return None
            out: list[float] = []
            cur = start
            for _ in range(512):
                if (step > 0 and cur >= stop - 1e-12) or (step < 0 and cur <= stop + 1e-12):
                    break
                out.append(cur)
                cur += step
            return out
        if fn == "linspace" and len(node.args) >= 2:
            s0 = _eval_num(node.args[0])
            s1 = _eval_num(node.args[1])
            n_val = _eval_num(node.args[2]) if len(node.args) >= 3 else 50.0
            if s0 is None or s1 is None or n_val is None or n_val < 1:
                return None
            return list(np.linspace(s0, s1, min(int(n_val), 512)))
    return None


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return ""


def _receiver_key(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        try:
            return ast.unparse(call.func.value)
        except Exception:
            return "ax"
    return "plt"


def _kwarg_map(call: ast.Call) -> dict[str, ast.AST]:
    return {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}


def _is_bold_weight(node: ast.AST | None) -> bool | None:
    """Return True if bold, False if regular, None if indeterminate."""
    s = _eval_str(node)
    if s is not None:
        sl = s.strip().lower()
        if sl in _BOLD_WEIGHT_NAMES:
            return True
        if sl in _REGULAR_WEIGHT_NAMES:
            return False
        return None
    n = _eval_num(node)
    if n is not None:
        return n >= 600.0
    return None


def _extract_lim_pair(call: ast.Call, is_y: bool) -> tuple[float | None, float | None]:
    """Parse set_ylim/ylim or set_xlim/xlim arguments into (low, high)."""
    kw = _kwarg_map(call)
    low: float | None = None
    high: float | None = None
    if len(call.args) == 1:
        seq = _eval_num_seq(call.args[0])
        if seq is not None and len(seq) >= 2:
            low, high = seq[0], seq[1]
        else:
            low = _eval_num(call.args[0])
    elif len(call.args) >= 2:
        low = _eval_num(call.args[0])
        high = _eval_num(call.args[1])

    lo_keys = ("bottom", "ymin") if is_y else ("left", "xmin")
    hi_keys = ("top", "ymax") if is_y else ("right", "xmax")
    for k in lo_keys:
        if k in kw:
            v = _eval_num(kw[k])
            if v is not None:
                low = v
    for k in hi_keys:
        if k in kw:
            v = _eval_num(kw[k])
            if v is not None:
                high = v
    return low, high


def _extract_pair_from_node(node: ast.AST | None) -> tuple[float | None, float | None]:
    if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 2:
        return _eval_num(node.elts[0]), _eval_num(node.elts[1])
    return None, None


def _collect_strings(node: ast.AST) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.append((getattr(sub, "lineno", 1), sub.value))
    return out


def _dict_pairs(node: ast.Dict) -> list[tuple[str, ast.AST]]:
    pairs: list[tuple[str, ast.AST]] = []
    for k, v in zip(node.keys, node.values):
        ks = _eval_str(k)
        if ks is not None:
            pairs.append((ks, v))
    return pairs


_NON_BAR_STAT_COL_RE = re.compile(
    r"(?i)(?:^|_)(?:"
    r"id|idx|row|rank|seed|iter|year|month|months|day|days|hour|hours|time|date|"
    r"p|pval|p_val|pvalue|p_value|padj|p_adj|adj_p|raw_p|p_raw|fdr|bh_fdr|spatialfdr|"
    r"q|qval|q_val|q_value|qvalue|bh_q|lfsr|svalue|"
    r"lopo_max_p|p_firth|p_cox|p_unadj|p_mwu|p_wilcox|p_perm|p_exact|p_plate|p_3m|p_t0|p_no|"
    r"ci|ci_lo|ci_hi|ci_lo95|ci_hi95|lo95|hi95|lower|upper|se|sd|std|sem|var|"
    r"hr|or|beta|coef|slope|rho|cor|corr|r2|auc|c_index|log2fc|logfc|lfc|hedges|cohen|"
    r"z_score|zscore|t_stat|stat|deviance|loading|weight|entropy|rogue|purity|score|ucell|"
    r"pct_expr|pct_expressed|pct_exp|mean_expr|avg_expr|conc|concentration|foldpct"
    r")(?:$|_|\d)"
)


def _is_non_bar_stat_col(col_name: str) -> bool:
    k_low = str(col_name or "").strip().lower()
    if not k_low:
        return True
    if (
        k_low.endswith("_p")
        or k_low.startswith("p_")
        or k_low.endswith("_q")
        or k_low.startswith("q_")
        or "pvalue" in k_low
        or "p_value" in k_low
        or "fdr" in k_low
        or "padj" in k_low
    ):
        return True
    return bool(_NON_BAR_STAT_COL_RE.search(k_low))


def _is_homogeneous_crush(vals: list[float]) -> tuple[bool, float, float]:
    """Check dominant-class (>50%) crushing minor-class (<5%) within ONE homogeneous positive series."""
    pos = [v for v in vals if v > 0]
    if len(pos) < 2:
        return False, 0.0, 0.0
    mx_v = max(pos)
    mn_v = min(pos)
    if mx_v <= 1.05:
        return (mx_v > 0.50 and mn_v < 0.05), mx_v, mn_v
    if mx_v <= 100.5:
        return (mx_v > 50.0 and mn_v < 5.0), mx_v, mn_v
    tot = sum(pos)
    if tot > 0:
        return ((mx_v / tot) > 0.50 and (mn_v / tot) < 0.05), mx_v, mn_v
    return False, mx_v, mn_v


def _inspect_referenced_csv_stats(src: str, base_dir: Path) -> dict[str, Any]:
    """Read row count and per-column homogeneous positive values from CSV/TSV files referenced in a plotting script."""
    import csv
    from .visual_forensics_v321 import resolve_referenced_tables

    paths_seen: list[str] = []
    max_rows = 0
    min_rows: int | None = None
    col_pos_vals: list[tuple[str, str, list[float]]] = []
    headers: list[str] = []

    for rel, cand in resolve_referenced_tables(src, base_dir / "__probe__.py"):
        if rel in paths_seen or not cand.is_file():
            continue
        paths_seen.append(rel)
        delim = "\t" if cand.suffix.lower() == ".tsv" else ","
        try:
            with cand.open("r", encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f, delimiter=delim)
                rows = list(reader)
                fnames = [str(h) for h in (reader.fieldnames or []) if h]
                if fnames:
                    headers.extend(fnames)
                n_r = len(rows)
                if n_r > max_rows:
                    max_rows = n_r
                if n_r > 0 and (min_rows is None or n_r < min_rows):
                    min_rows = n_r
                for col_k in fnames:
                    if _is_non_bar_stat_col(col_k):
                        continue
                    c_vals: list[float] = []
                    has_neg = False
                    for row in rows[:2000]:
                        raw_v = row.get(col_k)
                        try:
                            fv = float(str(raw_v or "").strip())
                        except ValueError:
                            continue
                        if fv < 0:
                            has_neg = True
                            break
                        if fv > 0:
                            c_vals.append(fv)
                    if not has_neg and len(c_vals) >= 2:
                        col_pos_vals.append((rel, col_k, c_vals))
        except (TypeError, ValueError, KeyError, IndexError):
            continue

    return {
        "files": paths_seen,
        "max_rows": max_rows,
        "min_rows": min_rows,
        "pos_vals": list(col_pos_vals[0][2]) if len(col_pos_vals) == 1 else [],
        "col_pos_vals": col_pos_vals,
        "headers": headers,
    }


def measure_vector_bold_ratio(path: str | Path) -> dict[str, Any]:
    """Measure observed bold text ratio from a vector PDF, SVG, or Danqing .canvas.json/.cert.json."""
    p = Path(path)
    if not p.exists():
        return {"bold_ratio": None, "source": "missing", "total_text_chars": 0}
    suf = p.suffix.lower()
    name_low = p.name.lower()

    if suf == ".pdf":
        try:
            from .nature_prior import extract_pdf_vector_physics

            phys = extract_pdf_vector_physics(p, max_pages=4)
            bf = phys.get("bold_text_fraction")
            n_ch = int(phys.get("total_text_chars") or phys.get("text_chars_stream") or 0)
            if bf is not None and n_ch > 0:
                return {"bold_ratio": round(float(bf), 4), "source": "pdf_vector", "total_text_chars": n_ch}
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            pass
        return {"bold_ratio": None, "source": "pdf_vector_empty", "total_text_chars": 0}

    if suf == ".svg":
        try:
            from .svg_canvas_forensics import inspect_svg_canvas

            man = inspect_svg_canvas(p)
            br = man.get("bold_ratio_observed")
            n_t = int(man.get("text_artist_count") or 0)
            if br is not None and n_t > 0:
                return {"bold_ratio": round(float(br), 4), "source": "svg_vector", "total_text_chars": n_t}
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            pass
        sib_pdf = p.with_suffix(".pdf")
        if sib_pdf.is_file():
            return measure_vector_bold_ratio(sib_pdf)
        return {"bold_ratio": None, "source": "svg_vector_empty", "total_text_chars": 0}

    if name_low.endswith(".canvas.json") or name_low.endswith(".cert.json"):
        try:
            obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(obj, dict):
                br = obj.get("bold_ratio_observed")
                if br is not None and float(br) > 0.0:
                    return {
                        "bold_ratio": round(float(br), 4),
                        "source": "canvas_manifest",
                        "total_text_chars": int(obj.get("text_artist_count") or 0),
                    }
                stem_base = re.sub(r"\.(?:png|pdf|svg)\.(?:canvas|cert)\.json$", "", p.name, flags=re.I)
                stem_base = re.sub(r"\.(?:canvas|cert)\.json$", "", stem_base, flags=re.I)
                for ext in (".pdf", ".svg"):
                    sib = p.parent / f"{stem_base}{ext}"
                    if sib.is_file():
                        sub = measure_vector_bold_ratio(sib)
                        if sub.get("bold_ratio") is not None:
                            return sub
                if br is not None:
                    return {
                        "bold_ratio": round(float(br), 4),
                        "source": "canvas_manifest",
                        "total_text_chars": int(obj.get("text_artist_count") or 0),
                    }
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass
        return {"bold_ratio": None, "source": "manifest_empty", "total_text_chars": 0}

    if suf == ".png":
        for sib in (
            p.with_suffix(".pdf"),
            p.with_suffix(".svg"),
            Path(f"{p}.canvas.json"),
            p.with_suffix(".canvas.json"),
            Path(f"{p}.cert.json"),
            p.with_suffix(".cert.json"),
        ):
            if sib.is_file():
                sub = measure_vector_bold_ratio(sib)
                if sub.get("bold_ratio") is not None:
                    return sub
    return {"bold_ratio": None, "source": "unmeasured", "total_text_chars": 0}


def audit_plotting_script(
    path: str | Path,
    target_width_in: float = 9.2,
    *,
    allowed_claim_scope: str | None = None,
    allow_bare_savefig: bool = False,
) -> dict[str, Any]:
    """Static AST + source inspection for publication visual & projected typography hygiene.

    Checks:
      - `PROJECTED_FONT_FLOOR` (`eff_pt = raw_pt * (target_w_in / fig_w_in) < 7.0`)
      - `PROJECTED_MEDIAN_BODY_FONT` (median body `eff_pt < 7.6`)
      - `BOLD_OVERLOAD` (`bold_ratio > 0.75` across fontweights/text calls)
      - `NONZERO_BAR_BASELINE_TRAP` (`bar`/`barh` paired with positive non-zero baseline)
      - `IMPOSSIBLE_PERCENT_AXIS_BOUND` (`%` axis `> 100` or `[0, 1]` axis `> 1.0` without capped ticks)
      - `POLAR_SIGNED_RADIUS_INVERSION` (`projection="polar"` missing `set_rlim`)
      - `ARIAL_FIRST_MATH_TOFU_TRAP` (`Arial`/`Helvetica`-first `font.sans-serif` + math Unicode `∥, ⊕, ⇒, ⊥`)
      - `INTERNAL_AUDIT_VOCABULARY_IN_PLOT` (internal QA tokens in rendered plot strings)
    """
    p = Path(path)
    target_w = float(target_width_in)
    findings: list[dict[str, Any]] = []

    if not p.is_file():
        findings.append(
            {
                "rule_code": "SCRIPT_NOT_FOUND",
                "severity": "CRITICAL",
                "line": 0,
                "file": str(p.name),
                "detail": f"Plotting script not found: {p.name}",
            }
        )
        return {
            "path": str(p.name),
            "target_width_in": target_w,
            "fig_width_in": target_w,
            "scale_factor": 1.0,
            "min_effective_font_pt": None,
            "median_body_effective_font_pt": None,
            "bold_ratio": None,
            "verdict": "VISUAL-REJECTED",
            "passed": False,
            "findings": findings,
        }

    src = p.read_text(encoding="utf-8", errors="replace")
    lines = src.splitlines()
    try:
        tree = ast.parse(src, filename=str(p))
    except SyntaxError as exc:
        findings.append(
            {
                "rule_code": "SCRIPT_SYNTAX_ERROR",
                "severity": "CRITICAL",
                "line": int(exc.lineno or 0),
                "file": p.name,
                "detail": f"SyntaxError parsing {p.name}: {exc.msg}",
            }
        )
        return {
            "path": p.name,
            "target_width_in": target_w,
            "fig_width_in": target_w,
            "scale_factor": 1.0,
            "min_effective_font_pt": None,
            "median_body_effective_font_pt": None,
            "bold_ratio": None,
            "verdict": "VISUAL-REJECTED",
            "passed": False,
            "findings": findings,
        }

    # First pass: collect explicit figure widths in source order so scale factor is accurate.
    fig_widths: list[tuple[int, float]] = []
    arial_first_sans: tuple[int, list[str]] | None = None
    rc_font_weight: tuple[int, bool] | None = None
    polar_calls: list[tuple[int, str, str]] = []
    rlim_scopes: set[str] = set()
    rlim_receivers: set[tuple[str, str]] = set()
    rmin_receivers: set[tuple[str, str]] = set()
    rmax_receivers: set[tuple[str, str]] = set()

    # Track per-(function-scope, axes) state so independent functions reusing variable names do not bleed
    axes_state: dict[tuple[str, str], dict[str, Any]] = {}

    def _get_ax(scope: str, key: str) -> dict[str, Any]:
        return axes_state.setdefault(
            (scope, key),
            {
                "bar_line": None,
                "barh_line": None,
                "bar_vals": None,
                "bar_has_err": False,
                "bar_stacked": False,
                "bar_exprs": [],
                "has_points_or_lines": False,
                "twinx_line": None,
                "y_log": False,
                "x_log": False,
                "ylim": None,
                "xlim": None,
                "y_pct_line": None,
                "x_pct_line": None,
                "y_unit01_line": None,
                "x_unit01_line": None,
                "yticks": None,
                "xticks": None,
                "has_overlay_points": False,
                "boxplot_line": None,
                "boxplot_flier_clipped_line": None,
                "boxplot_literal_vals": [],
                "has_scatter_or_point": False,
                "has_ci_line": False,
                "legend_texts": [],
                "xlabel_texts": [],
                "ylabel_texts": [],
                "title_texts": [],
                "is_survival_plot": False,
                "xtick_texts": [],
                "ytick_texts": [],
                "x_strided_range_line": None,
                "y_strided_range_line": None,
                "data_label_texts": [],
            },
        )

    def _iter_nodes_with_scope(root: ast.AST, scope: str = "<module>"):
        for child in ast.iter_child_nodes(root):
            next_scope = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else scope
            yield child, next_scope
            yield from _iter_nodes_with_scope(child, next_scope)

    def _collect_target_names(tgt: ast.AST) -> list[str]:
        if isinstance(tgt, ast.Name):
            return [tgt.id]
        if isinstance(tgt, (ast.Tuple, ast.List)):
            names: list[str] = []
            for elt in tgt.elts:
                names.extend(_collect_target_names(elt))
            return names
        return []

    def _inspect_sans_serif_list(val_node: ast.AST, lineno: int) -> None:
        nonlocal arial_first_sans
        seq = _eval_str_seq(val_node)
        if not seq:
            return
        low = [s.strip().lower() for s in seq]
        has_arial_like = any(x in ("arial", "helvetica") for x in low)
        if not has_arial_like:
            return
        idx_arial = min(i for i, x in enumerate(low) if x in ("arial", "helvetica"))
        idx_dejavu = low.index("dejavu sans") if "dejavu sans" in low else 999
        if idx_arial < idx_dejavu:
            arial_first_sans = (lineno, seq)

    raw_fonts: list[tuple[int, float, bool]] = []  # (line, raw_pt, is_body)
    text_call_weights: list[tuple[int, bool, bool]] = []  # (line, is_bold, is_explicit)
    explicit_weight_dicts: list[tuple[int, bool]] = []
    plot_strings: list[tuple[int, str]] = []
    all_math_glyphs: list[tuple[int, str]] = []

    has_split_or_inset = False
    has_ci_geom = False
    forest_evidence_line: int | None = None
    csv_stats = _inspect_referenced_csv_stats(src, p.parent)
    raster_image_vars: dict[str, tuple[int, str]] = {}  # var_name -> (line, source_snippet)
    zero_pval_fmt_lines: set[int] = set()
    strided_tick_lines: set[int] = set()
    raster_bypass_lines: set[int] = set()
    hash_lines: set[int] = set()

    for node, scope in _iter_nodes_with_scope(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for ch in _MATH_UNICODE_GLYPHS:
                if ch in node.value:
                    all_math_glyphs.append((getattr(node, "lineno", 1), ch))

        # P10: Check f-strings for unguarded `p = {p:.2f}` zero-rounding
        if isinstance(node, ast.JoinedStr):
            ln_js = getattr(node, "lineno", 1)
            end_ln_js = getattr(node, "end_lineno", ln_js)
            if ln_js not in zero_pval_fmt_lines and not _has_floor_guard_nearby(lines, ln_js, end_ln_js):
                for idx_v in range(len(node.values) - 1):
                    cur_v = node.values[idx_v]
                    nxt_v = node.values[idx_v + 1]
                    if (
                        isinstance(cur_v, ast.Constant)
                        and isinstance(cur_v.value, str)
                        and isinstance(nxt_v, ast.FormattedValue)
                        and _P10_PVAL_PREFIX_RE.search(cur_v.value)
                    ):
                        fspec = _eval_str(nxt_v.format_spec) or ""
                        if re.search(r"\.[123]f\b", fspec):
                            zero_pval_fmt_lines.add(ln_js)
                            findings.append(
                                {
                                    "rule_code": "ZERO_ROUNDED_PVALUE_TEXT",
                                    "severity": "CRITICAL",
                                    "line": ln_js,
                                    "file": p.name,
                                    "detail": (
                                        f"Fixed-decimal p-value format ({fspec!r}) can print 'p = 0.00' without "
                                        f"a '< 0.001' / '< 1e-' floor guard"
                                    ),
                                }
                            )
                            break

        # P10: Check `%` formatting for `"p = %.2f" % p`
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            ln_mod = getattr(node, "lineno", 1)
            end_ln_mod = getattr(node, "end_lineno", ln_mod)
            fmt_s = _eval_str(node.left)
            if (
                fmt_s
                and ln_mod not in zero_pval_fmt_lines
                and _P10_PVAL_FMT_STR_RE.search(fmt_s)
                and not _has_floor_guard_nearby(lines, ln_mod, end_ln_mod)
            ):
                zero_pval_fmt_lines.add(ln_mod)
                findings.append(
                    {
                        "rule_code": "ZERO_ROUNDED_PVALUE_TEXT",
                        "severity": "CRITICAL",
                        "line": ln_mod,
                        "file": p.name,
                        "detail": (
                            f"Fixed-decimal p-value format string {fmt_s!r} can render 'p = 0.00' without "
                            f"a '< 0.001' / '< 1e-' floor guard"
                        ),
                    }
                )

        if isinstance(node, ast.Compare):
            ln = getattr(node, "lineno", 1)
            end_ln = getattr(node, "end_lineno", ln)
            if not _has_comment_tag(lines, ln, end_ln, "# EXPLORATORY_TREND_THRESHOLD_DECLARED:"):
                lhs_seq = [node.left, *node.comparators[:-1]]
                for lhs_n, op, rhs_n in zip(lhs_seq, node.ops, node.comparators):
                    if isinstance(op, (ast.Lt, ast.LtE)):
                        ident = _extract_pval_ident(lhs_n)
                        cutoff = _eval_num(rhs_n)
                    elif isinstance(op, (ast.Gt, ast.GtE)):
                        ident = _extract_pval_ident(rhs_n)
                        cutoff = _eval_num(lhs_n)
                    else:
                        continue
                    if ident is not None and cutoff is not None and 0.0500001 < cutoff <= 0.25:
                        findings.append(
                            {
                                "rule_code": "RELAXED_PVAL_SIGNIFICANCE_COLORING",
                                "severity": "CRITICAL",
                                "line": ln,
                                "file": p.name,
                                "detail": (
                                    f"Relaxed significance threshold ({ident} < {cutoff:g} > 0.05) used without "
                                    f"'# EXPLORATORY_TREND_THRESHOLD_DECLARED:'"
                                ),
                            }
                        )
                        break

        if isinstance(node, ast.AnnAssign) and node.value is not None:
            ln = getattr(node, "lineno", 1)
            end_ln = getattr(node, "end_lineno", ln)
            if not _has_comment_tag(lines, ln, end_ln, "# SIMULATION_ONLY:"):
                for tname in _collect_target_names(node.target):
                    tl = tname.lower()
                    if tl in _STAT_VAR_NAMES or any(tl.endswith("_" + s) for s in _STAT_VAR_NAMES):
                        vals = _extract_literal_float_seq(node.value)
                        if vals is not None and _is_hardcoded_stat_float_array(vals, is_stat_var=True):
                            findings.append(
                                {
                                    "rule_code": "HARDCODED_PLOT_STAT_ARRAY",
                                    "severity": "CRITICAL",
                                    "line": ln,
                                    "file": p.name,
                                    "detail": f"Hardcoded statistical float array assigned to '{tname}' without '# SIMULATION_ONLY:'",
                                }
                            )

        if isinstance(node, ast.Assign):
            ln_assign = getattr(node, "lineno", 1)
            end_ln_assign = getattr(node, "end_lineno", ln_assign)
            if _is_raster_read_call(node.value) and not _has_comment_tag(
                lines, ln_assign, end_ln_assign, "# MICROSCOPY_IMAGE_VERIFIED:"
            ):
                try:
                    val_src = ast.unparse(node.value)
                except Exception:
                    val_src = ""
                for tgt in node.targets:
                    for tname in _collect_target_names(tgt):
                        if not _P10_MICROSCOPY_CUE_RE.search(f"{tname} {val_src}"):
                            raster_image_vars[tname] = (ln_assign, val_src)
            if not _has_comment_tag(lines, ln_assign, end_ln_assign, "# SIMULATION_ONLY:"):
                for tgt in node.targets:
                    for tname in _collect_target_names(tgt):
                        tl = tname.lower()
                        if tl in _EXCLUDED_ARRAY_NAMES or any(
                            excl in tl for excl in ("ratio", "tick", "lim", "quantile", "color", "rgb", "figsize", "bbox")
                        ):
                            continue
                        if tl in _STAT_VAR_NAMES or any(tl.endswith("_" + s) for s in _STAT_VAR_NAMES):
                            vals = _extract_literal_float_seq(node.value)
                            if vals is not None and _is_hardcoded_stat_float_array(vals, is_stat_var=True):
                                findings.append(
                                    {
                                        "rule_code": "HARDCODED_PLOT_STAT_ARRAY",
                                        "severity": "CRITICAL",
                                        "line": ln_assign,
                                        "file": p.name,
                                        "detail": f"Hardcoded statistical float array assigned to '{tname}' without '# SIMULATION_ONLY:'",
                                    }
                                )
            if isinstance(node.value, ast.Call) and _call_name(node.value) in (
                "subplots",
                "add_subplot",
                "subplot",
                "axes",
                "subplot_mosaic",
                "twinx",
                "twiny",
            ):
                for tgt in node.targets:
                    for tname in _collect_target_names(tgt):
                        axes_state.pop((scope, tname), None)
            for tgt in node.targets:
                if isinstance(tgt, ast.Subscript):
                    key_s = _eval_str(tgt.slice)
                    ln = getattr(node, "lineno", 1)
                    if key_s == "figure.figsize":
                        fw, _ = _extract_pair_from_node(node.value)
                        if fw is not None and fw > 0:
                            fig_widths.append((ln, fw))
                    elif key_s == "font.sans-serif":
                        _inspect_sans_serif_list(node.value, ln)
                    elif key_s == "font.weight":
                        b = _is_bold_weight(node.value)
                        if b is not None:
                            rc_font_weight = (ln, b)
                    elif key_s in (
                        "font.size",
                        "axes.titlesize",
                        "axes.labelsize",
                        "xtick.labelsize",
                        "ytick.labelsize",
                        "legend.fontsize",
                    ):
                        sz = _eval_num(node.value)
                        if sz is not None and sz > 0:
                            is_body = key_s in (
                                "font.size",
                                "xtick.labelsize",
                                "ytick.labelsize",
                                "legend.fontsize",
                            )
                            raw_fonts.append((ln, sz, is_body))
                    elif key_s in ("axes.titleweight", "axes.labelweight"):
                        b = _is_bold_weight(node.value)
                        if b is not None:
                            explicit_weight_dicts.append((ln, b))

        if isinstance(node, ast.Dict):
            ln = getattr(node, "lineno", 1)
            for dk, dv in _dict_pairs(node):
                if dk == "figure.figsize":
                    fw, _ = _extract_pair_from_node(dv)
                    if fw is not None and fw > 0:
                        fig_widths.append((ln, fw))
                elif dk == "font.sans-serif":
                    _inspect_sans_serif_list(dv, ln)
                elif dk == "font.weight":
                    b = _is_bold_weight(dv)
                    if b is not None:
                        rc_font_weight = (ln, b)
                elif dk in (
                    "font.size",
                    "axes.titlesize",
                    "axes.labelsize",
                    "xtick.labelsize",
                    "ytick.labelsize",
                    "legend.fontsize",
                ):
                    sz = _eval_num(dv)
                    if sz is not None and sz > 0:
                        is_body = dk in (
                            "font.size",
                            "xtick.labelsize",
                            "ytick.labelsize",
                            "legend.fontsize",
                        )
                        raw_fonts.append((ln, sz, is_body))
                elif dk in ("axes.titleweight", "axes.labelweight", "fontweight", "weight"):
                    b = _is_bold_weight(dv)
                    if b is not None:
                        explicit_weight_dicts.append((ln, b))

        if not isinstance(node, ast.Call):
            continue

        ln = getattr(node, "lineno", 1)
        fn = _call_name(node)
        recv = _receiver_key(node)
        kw = _kwarg_map(node)
        end_ln_call_top = getattr(node, "end_lineno", ln)

        # P10: NON_DETERMINISTIC_PYTHON_HASH (built-in hash(...) outside __hash__)
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "hash"
            and scope != "__hash__"
            and ln not in hash_lines
            and not _has_comment_tag(lines, ln, end_ln_call_top, "# DETERMINISTIC_HASH_NOT_REQUIRED:")
        ):
            hash_lines.add(ln)
            findings.append(
                {
                    "rule_code": "NON_DETERMINISTIC_PYTHON_HASH",
                    "severity": "HIGH",
                    "line": ln,
                    "file": p.name,
                    "detail": (
                        "Built-in hash() is salted per process (PYTHONHASHSEED) and non-deterministic; "
                        "use hashlib (e.g., hashlib.sha256) for reproducible jitter/seeds"
                    ),
                }
            )

        # v3.0 / v5.7.0 (V4 P1-2 / P1-7): UNDISCLOSED_DATA_CLIPPING — catch np.clip, aliased npy.clip,
        # np.ma.clip, and DataFrame/Series/ndarray .clip(...) method calls; reject negated disclosures!
        if fn == "clip":
            if not _has_comment_tag(lines, ln, end_ln_call_top, "# CLIP_DISCLOSED:"):
                _disc_re = re.compile(r"(?:clip|capped|truncat|winsor)", re.IGNORECASE)
                _neg_disc_re = re.compile(
                    r"(?:unclipped|uncapped|no\s+clipping|not\s+clipped|without\s+clipping|truncation\s+bias|no\s+truncat)",
                    re.IGNORECASE,
                )
                def _has_affirmative_clip_disc(txt_s: str) -> bool:
                    scrubbed = _neg_disc_re.sub(" ", str(txt_s or ""))
                    return bool(_disc_re.search(scrubbed))

                _disc_calls = frozenset({
                    "title", "xlabel", "ylabel",
                    "set_xlabel", "set_ylabel", "set_title", "suptitle",
                    "text", "figtext", "annotate", "legend", "caveat", "footer",
                })
                _enclosing_scope: ast.AST = tree
                for _cand_fn in ast.walk(tree):
                    if isinstance(_cand_fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if any(_sub is node for _sub in ast.walk(_cand_fn)):
                            _enclosing_scope = _cand_fn
                if _enclosing_scope is tree:
                    _scope_roots: list[ast.AST] = [
                        _st for _st in tree.body
                        if not isinstance(_st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    ]
                else:
                    _scope_roots = [_enclosing_scope]
                has_disclosure = False
                for _sr in _scope_roots:
                    for _sn in ast.walk(_sr):
                        if not isinstance(_sn, ast.Call):
                            continue
                        _sc_name = _call_name(_sn)
                        if _sc_name in _disc_calls:
                            for _arg_n in list(_sn.args) + [kw.value for kw in _sn.keywords if kw.value is not None]:
                                for _cn in ast.walk(_arg_n):
                                    if isinstance(_cn, ast.Constant) and isinstance(_cn.value, str) and _has_affirmative_clip_disc(_cn.value):
                                        has_disclosure = True
                                        break
                                if has_disclosure:
                                    break
                        else:
                            for _kw in _sn.keywords:
                                if _kw.arg in {"label", "title", "footer", "caveat"} and _kw.value is not None:
                                    for _cn in ast.walk(_kw.value):
                                        if isinstance(_cn, ast.Constant) and isinstance(_cn.value, str) and _has_affirmative_clip_disc(_cn.value):
                                            has_disclosure = True
                                            break
                        if has_disclosure:
                            break
                    if has_disclosure:
                        break
                if not has_disclosure:
                    findings.append(
                        {
                            "rule_code": "UNDISCLOSED_DATA_CLIPPING",
                            "severity": "HIGH",
                            "line": ln,
                            "file": p.name,
                            "detail": (
                                "clip() truncates plotted data values without an affirmative disclosure label/caption "
                                "('clipped'/'capped'/'winsorized') inside a plot label/title/footer/legend/text call "
                                "in the same scope or # CLIP_DISCLOSED: tag"
                            ),
                        }
                    )

        # P10: `.format(...)` unguarded fixed-decimal p-value check
        if fn == "format" and isinstance(node.func, ast.Attribute) and ln not in zero_pval_fmt_lines:
            fmt_s = _eval_str(node.func.value)
            if (
                fmt_s
                and _P10_PVAL_FMT_STR_RE.search(fmt_s)
                and not _has_floor_guard_nearby(lines, ln, end_ln_call_top)
            ):
                zero_pval_fmt_lines.add(ln)
                findings.append(
                    {
                        "rule_code": "ZERO_ROUNDED_PVALUE_TEXT",
                        "severity": "CRITICAL",
                        "line": ln,
                        "file": p.name,
                        "detail": (
                            f"Fixed-decimal p-value .format() template {fmt_s!r} can render 'p = 0.00' "
                            f"without a '< 0.001' / '< 1e-' floor guard"
                        ),
                    }
                )

        # P10: RASTER_PLOT_BYPASS on ax.imshow(...) / plt.imshow(...)
        if fn == "imshow" and ln not in raster_bypass_lines and not _has_comment_tag(
            lines, ln, end_ln_call_top, "# MICROSCOPY_IMAGE_VERIFIED:"
        ):
            img_arg = node.args[0] if node.args else kw.get("X")
            is_raster_img = False
            raster_cue_str = ""
            if _is_raster_read_call(img_arg):
                is_raster_img = True
                try:
                    raster_cue_str = ast.unparse(img_arg)
                except Exception:
                    raster_cue_str = ""
            elif isinstance(img_arg, ast.Name) and img_arg.id in raster_image_vars:
                is_raster_img = True
                raster_cue_str = f"{img_arg.id} {raster_image_vars[img_arg.id][1]}"
            if is_raster_img and not _P10_MICROSCOPY_CUE_RE.search(raster_cue_str):
                raster_bypass_lines.add(ln)
                findings.append(
                    {
                        "rule_code": "RASTER_PLOT_BYPASS",
                        "severity": "CRITICAL",
                        "line": ln,
                        "file": p.name,
                        "detail": (
                            f"{recv}.imshow() embeds a raster image file without microscopy cue or "
                            f"'# MICROSCOPY_IMAGE_VERIFIED:'"
                        ),
                    }
                )

        # Figsize extraction
        if fn in ("subplots", "subplot_mosaic", "figure", "Figure") and "figsize" in kw:
            fw, _ = _extract_pair_from_node(kw["figsize"])
            if fw is not None and fw > 0:
                fig_widths.append((ln, fw))
        elif fn == "use" and "column" in kw:
            col_s = _eval_str(kw["column"])
            if col_s in _COLUMN_WIDTH_IN:
                fig_widths.append((ln, _COLUMN_WIDTH_IN[col_s]))

        # Font sans-serif via plt.rc("font", sans_serif=[...])
        if fn == "rc" and node.args and _eval_str(node.args[0]) == "font":
            if "sans_serif" in kw:
                _inspect_sans_serif_list(kw["sans_serif"], ln)
            if "weight" in kw:
                b = _is_bold_weight(kw["weight"])
                if b is not None:
                    rc_font_weight = (ln, b)

        # Polar detection
        if fn in ("subplots", "add_subplot", "subplot", "axes"):
            proj = _eval_str(kw.get("projection"))
            pol = kw.get("polar")
            is_polar = (proj == "polar") or (isinstance(pol, ast.Constant) and pol.value is True)
            if not is_polar and isinstance(kw.get("subplot_kw"), ast.Dict):
                for sk, sv in _dict_pairs(kw["subplot_kw"]):  # type: ignore[arg-type]
                    if sk == "projection" and _eval_str(sv) == "polar":
                        is_polar = True
            if is_polar:
                polar_calls.append((ln, scope, recv))

        if fn == "set_rlim":
            rlim_scopes.add(scope)
            rlim_receivers.add((scope, recv))
        elif fn == "set_rmin":
            rmin_receivers.add((scope, recv))
        elif fn == "set_rmax":
            rmax_receivers.add((scope, recv))
        elif fn == "set" and "rlim" in kw:
            rlim_scopes.add(scope)
            rlim_receivers.add((scope, recv))

        # Fontsize + fontweight on calls
        for fkey in ("fontsize", "size", "labelsize"):
            if fkey in kw:
                sz = _eval_num(kw[fkey])
                if sz is not None and sz > 0:
                    is_body = fn in _BODY_CALL_NAMES or fkey == "labelsize"
                    raw_fonts.append((ln, sz, is_body))
        if fn == "set_fontsize" and node.args:
            sz = _eval_num(node.args[0])
            if sz is not None and sz > 0:
                raw_fonts.append((ln, sz, True))

        if fn in _HEADER_CALL_NAMES or fn in _BODY_CALL_NAMES:
            w_node = kw.get("fontweight") or kw.get("weight")
            if w_node is not None:
                b = _is_bold_weight(w_node)
                if b is not None:
                    text_call_weights.append((ln, b, True))
            elif "prop" in kw and isinstance(kw["prop"], ast.Dict):
                for pk, pv in _dict_pairs(kw["prop"]):
                    if pk in ("weight", "fontweight"):
                        b = _is_bold_weight(pv)
                        if b is not None:
                            text_call_weights.append((ln, b, True))
                            break
            elif "title_fontproperties" in kw and isinstance(kw["title_fontproperties"], ast.Dict):
                for pk, pv in _dict_pairs(kw["title_fontproperties"]):
                    if pk in ("weight", "fontweight"):
                        b = _is_bold_weight(pv)
                        if b is not None:
                            text_call_weights.append((ln, b, True))
                            break
            elif "fontdict" not in kw and fn not in ("tick_params", "set_xticklabels", "set_yticklabels"):
                text_call_weights.append((ln, False, False))
        elif fn in ("set_fontweight", "set_weight") and node.args:
            b = _is_bold_weight(node.args[0])
            if b is not None:
                text_call_weights.append((ln, b, True))
        elif fn == "setp":
            w_node = kw.get("fontweight") or kw.get("weight")
            if w_node is not None:
                b = _is_bold_weight(w_node)
                if b is not None:
                    text_call_weights.append((ln, b, True))
        elif fn == "FontProperties":
            w_node = kw.get("weight")
            if w_node is not None:
                b = _is_bold_weight(w_node)
                if b is not None:
                    text_call_weights.append((ln, b, True))

        # Statistical graphics state per (scope, axis) — v3.6.1 lazy allocation: only allocate
        # an entry in `axes_state` when `fn` is a recognized plotting/axes method, preventing
        # ordinary Python calls (set(), str.title(), pptx helpers) from polluting `axes_state`.
        eff_recv = recv
        if "ax" in kw:
            try:
                eff_recv = ast.unparse(kw["ax"])
            except Exception:
                eff_recv = recv
        _AXES_TRACKED_FNS = frozenset({
            "bar", "barh", "scatter", "errorbar", "boxplot", "bxp", "violinplot", "stripplot",
            "swarmplot", "pointplot", "plot", "hlines", "vlines", "twinx", "twiny",
            "axvline", "vline", "set_yscale", "yscale", "set_xscale", "xscale",
            "set_ylim", "ylim", "set_xlim", "xlim", "set_title", "title",
            "plot_survival_function", "plot_cumulative_density", "KaplanMeierFitter",
            "set", "set_ylabel", "ylabel", "set_xlabel", "xlabel",
            "set_xticklabels", "xticklabels", "set_yticklabels", "yticklabels",
            "set_major_formatter", "set_yticks", "yticks", "set_xticks", "xticks",
            "text", "annotate", "bar_label", "legend",
        })
        is_axes_call = (fn in _AXES_TRACKED_FNS) and (
            fn != "set" or any(k in kw for k in ("title", "ylim", "xlim", "ylabel", "xlabel", "xticklabels", "yticklabels", "xticks", "yticks"))
        ) and (
            fn != "title" or bool(node.args)
        )
        st = _get_ax(scope, eff_recv) if is_axes_call else None
        end_ln_call = getattr(node, "end_lineno", ln)

        if fn in ("bar", "barh", "scatter", "errorbar", "boxplot") and not _has_comment_tag(
            lines, ln, end_ln_call, "# SIMULATION_ONLY:"
        ):
            pos_limit = 1 if fn == "boxplot" else 2
            data_nodes: list[ast.AST] = list(node.args[:pos_limit])
            for dk in ("height", "width", "x", "y", "yerr", "xerr"):
                if dk in kw:
                    data_nodes.append(kw[dk])
            for dn in data_nodes:
                vals = _extract_literal_float_seq(dn)
                if vals is not None and _is_hardcoded_stat_float_array(vals, is_stat_var=False):
                    findings.append(
                        {
                            "rule_code": "HARDCODED_PLOT_STAT_ARRAY",
                            "severity": "CRITICAL",
                            "line": ln,
                            "file": p.name,
                            "detail": f"Hardcoded float data array passed directly to .{fn}() without '# SIMULATION_ONLY:'",
                        }
                    )
                    break

        if fn in ("inset_axes", "subplot_mosaic"):
            has_split_or_inset = True
        if fn == "subplots":
            # Detect multi-axis grid (nrows > 1 or ncols > 1)
            n_r_arg = _eval_num(node.args[0]) if len(node.args) >= 1 else _eval_num(kw.get("nrows"))
            n_c_arg = _eval_num(node.args[1]) if len(node.args) >= 2 else _eval_num(kw.get("ncols"))
            if (n_r_arg is not None and n_r_arg > 1) or (n_c_arg is not None and n_c_arg > 1):
                has_split_or_inset = True
        if st is None:
            if fn in _TEXT_PLOTTING_CALLS:
                for s_ln, s_val in _collect_strings(node):
                    plot_strings.append((s_ln, s_val))
            continue
        if fn == "bar":
            st["bar_line"] = ln
            if ("yerr" in kw) or ("xerr" in kw):
                st["bar_has_err"] = True
            if "bottom" in kw:
                st["bar_stacked"] = True
            h_node = kw.get("height") or (node.args[1] if len(node.args) >= 2 else None)
            if h_node is not None:
                try:
                    st["bar_exprs"].append(ast.unparse(h_node))
                except (TypeError, ValueError, AttributeError):
                    pass
                seq = _eval_num_seq(h_node)
                if seq is not None:
                    st["bar_vals"] = seq
            if isinstance(kw.get("log"), ast.Constant) and kw["log"].value is True:
                st["y_log"] = True
        elif fn == "barh":
            st["barh_line"] = ln
            if ("xerr" in kw) or ("yerr" in kw):
                st["bar_has_err"] = True
            if "left" in kw:
                st["bar_stacked"] = True
            w_node = kw.get("width") or (node.args[1] if len(node.args) >= 2 else None)
            if w_node is not None:
                try:
                    st["bar_exprs"].append(ast.unparse(w_node))
                except (TypeError, ValueError, AttributeError):
                    pass
                seq = _eval_num_seq(w_node)
                if seq is not None:
                    st["bar_vals"] = seq
            if isinstance(kw.get("log"), ast.Constant) and kw["log"].value is True:
                st["x_log"] = True
        elif fn in ("errorbar", "hlines", "vlines"):
            st["bar_has_err"] = True
            st["has_points_or_lines"] = True
            st["has_ci_line"] = True
            has_ci_geom = True
        elif fn in ("scatter", "plot", "boxplot", "bxp", "violinplot", "stripplot", "swarmplot"):
            st["has_points_or_lines"] = True
            if fn in ("scatter", "stripplot", "swarmplot"):
                st["has_overlay_points"] = True
                st["has_scatter_or_point"] = True
            if fn in ("boxplot", "bxp"):
                if st["boxplot_line"] is None:
                    st["boxplot_line"] = ln
                showfliers_n = kw.get("showfliers")
                fliersize_v = _eval_num(kw.get("fliersize"))
                if (isinstance(showfliers_n, ast.Constant) and showfliers_n.value is False) or (
                    fliersize_v is not None and fliersize_v <= 0.0
                ):
                    if st["boxplot_flier_clipped_line"] is None:
                        st["boxplot_flier_clipped_line"] = ln
                bx_arg = kw.get("x") or (node.args[0] if node.args else None)
                if bx_arg is not None:
                    seq = _extract_literal_float_seq(bx_arg)
                    if seq:
                        st["boxplot_literal_vals"].extend(seq)
                    elif isinstance(bx_arg, (ast.List, ast.Tuple)):
                        for sub in bx_arg.elts:
                            sub_seq = _extract_literal_float_seq(sub)
                            if sub_seq:
                                st["boxplot_literal_vals"].extend(sub_seq)
            if fn == "plot":
                fmt_arg = _eval_str(node.args[2]) if len(node.args) >= 3 else ""
                has_marker_plot = ("marker" in kw) or any(m in (fmt_arg or "") for m in ("o", "s", "D", "^", "v", "d", "*"))
                if has_marker_plot:
                    st["has_scatter_or_point"] = True
                else:
                    st["has_ci_line"] = True
                    has_ci_geom = True
        elif fn in ("twinx", "twiny"):
            st["twinx_line"] = ln
        elif fn in ("axvline", "vline"):
            xv = _eval_num(kw.get("x") or (node.args[0] if node.args else None))
            if xv is not None and abs(xv - 1.0) < 1e-6:
                forest_evidence_line = forest_evidence_line or ln
        elif fn in ("set_yscale", "yscale") and node.args:
            if _eval_str(node.args[0]) == "log":
                st["y_log"] = True
        elif fn in ("set_xscale", "xscale") and node.args:
            if _eval_str(node.args[0]) == "log":
                st["x_log"] = True
        elif fn in ("set_ylim", "ylim"):
            lo, hi = _extract_lim_pair(node, is_y=True)
            st["ylim"] = (lo, hi, ln)
        elif fn in ("set_xlim", "xlim"):
            lo, hi = _extract_lim_pair(node, is_y=False)
            st["xlim"] = (lo, hi, ln)
        elif fn in ("set_title", "title") and node.args:
            ts = _eval_str(node.args[0]) or ""
            if ts:
                st["title_texts"].append((ln, ts))
        elif fn in ("plot_survival_function", "plot_cumulative_density", "KaplanMeierFitter"):
            st["is_survival_plot"] = True
        elif fn == "set":
            if "title" in kw:
                ts = _eval_str(kw["title"]) or ""
                if ts:
                    st["title_texts"].append((ln, ts))
            if "ylim" in kw:
                lo, hi = _extract_pair_from_node(kw["ylim"])
                st["ylim"] = (lo, hi, ln)
            if "xlim" in kw:
                lo, hi = _extract_pair_from_node(kw["xlim"])
                st["xlim"] = (lo, hi, ln)
            if "ylabel" in kw:
                ys = _eval_str(kw["ylabel"]) or ""
                if ys:
                    st["ylabel_texts"].append((ln, ys))
                if "%" in ys or "percent" in ys.lower():
                    st["y_pct_line"] = ln
                if "[0, 1]" in ys or "[0,1]" in ys:
                    st["y_unit01_line"] = ln
            if "xlabel" in kw:
                xs = _eval_str(kw["xlabel"]) or ""
                if xs:
                    st["xlabel_texts"].append((ln, xs))
                if "%" in xs or "percent" in xs.lower():
                    st["x_pct_line"] = ln
                if "[0, 1]" in xs or "[0,1]" in xs:
                    st["x_unit01_line"] = ln
            if "xticklabels" in kw:
                st["xtick_texts"].extend(_collect_strings(kw["xticklabels"]))
                is_strided, reason = _is_strided_tick_expr(kw["xticklabels"])
                if is_strided and ln not in strided_tick_lines:
                    strided_tick_lines.add(ln)
                    findings.append(
                        {
                            "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                            "severity": "CRITICAL",
                            "line": ln,
                            "file": p.name,
                            "detail": f"{recv}.set(xticklabels=...) drops category labels ({reason})",
                        }
                    )
            if "yticklabels" in kw:
                st["ytick_texts"].extend(_collect_strings(kw["yticklabels"]))
                is_strided, reason = _is_strided_tick_expr(kw["yticklabels"])
                if is_strided and ln not in strided_tick_lines:
                    strided_tick_lines.add(ln)
                    findings.append(
                        {
                            "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                            "severity": "CRITICAL",
                            "line": ln,
                            "file": p.name,
                            "detail": f"{recv}.set(yticklabels=...) drops category labels ({reason})",
                        }
                    )
            if "xticks" in kw:
                is_strided, reason = _is_strided_tick_expr(kw["xticks"])
                if is_strided and ln not in strided_tick_lines:
                    strided_tick_lines.add(ln)
                    findings.append(
                        {
                            "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                            "severity": "CRITICAL",
                            "line": ln,
                            "file": p.name,
                            "detail": f"{recv}.set(xticks=...) strides category ticks ({reason})",
                        }
                    )
            if "yticks" in kw:
                is_strided, reason = _is_strided_tick_expr(kw["yticks"])
                if is_strided and ln not in strided_tick_lines:
                    strided_tick_lines.add(ln)
                    findings.append(
                        {
                            "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                            "severity": "CRITICAL",
                            "line": ln,
                            "file": p.name,
                            "detail": f"{recv}.set(yticks=...) strides category ticks ({reason})",
                        }
                    )
        elif fn in ("set_ylabel", "ylabel") and node.args:
            ys = _eval_str(node.args[0]) or ""
            if ys:
                st["ylabel_texts"].append((ln, ys))
            if "%" in ys or "percent" in ys.lower():
                st["y_pct_line"] = ln
            if "[0, 1]" in ys or "[0,1]" in ys:
                st["y_unit01_line"] = ln
        elif fn in ("set_xlabel", "xlabel") and node.args:
            xs = _eval_str(node.args[0]) or ""
            if xs:
                st["xlabel_texts"].append((ln, xs))
            if "%" in xs or "percent" in xs.lower():
                st["x_pct_line"] = ln
            if "[0, 1]" in xs or "[0,1]" in xs:
                st["x_unit01_line"] = ln
        elif fn in ("set_xticklabels", "xticklabels") and node.args:
            st["xtick_texts"].extend(_collect_strings(node.args[0]))
            is_strided, reason = _is_strided_tick_expr(node.args[0])
            if is_strided and ln not in strided_tick_lines:
                strided_tick_lines.add(ln)
                findings.append(
                    {
                        "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                        "severity": "CRITICAL",
                        "line": ln,
                        "file": p.name,
                        "detail": f"{recv}.{fn}() drops category labels ({reason})",
                    }
                )
        elif fn in ("set_yticklabels", "yticklabels") and node.args:
            st["ytick_texts"].extend(_collect_strings(node.args[0]))
            is_strided, reason = _is_strided_tick_expr(node.args[0])
            if is_strided and ln not in strided_tick_lines:
                strided_tick_lines.add(ln)
                findings.append(
                    {
                        "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                        "severity": "CRITICAL",
                        "line": ln,
                        "file": p.name,
                        "detail": f"{recv}.{fn}() drops category labels ({reason})",
                    }
                )
        elif fn == "set_major_formatter" and node.args:
            fmt_s = ast.unparse(node.args[0])
            if "PercentFormatter" in fmt_s:
                if ".yaxis" in recv:
                    _get_ax(scope, recv.rsplit(".yaxis", 1)[0])["y_pct_line"] = ln
                elif ".xaxis" in recv:
                    _get_ax(scope, recv.rsplit(".xaxis", 1)[0])["x_pct_line"] = ln
        elif fn in ("set_yticks", "yticks"):
            if node.args:
                seq = _eval_num_seq(node.args[0])
                if seq is not None:
                    st["yticks"] = seq
                is_strided, reason = _is_strided_tick_expr(node.args[0])
                if is_strided and ln not in strided_tick_lines:
                    strided_tick_lines.add(ln)
                    findings.append(
                        {
                            "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                            "severity": "CRITICAL",
                            "line": ln,
                            "file": p.name,
                            "detail": f"{recv}.{fn}() strides category ticks ({reason})",
                        }
                    )
                elif (
                    isinstance(node.args[0], ast.Call)
                    and _call_name(node.args[0]) in ("range", "arange")
                    and len(node.args[0].args) >= 3
                ):
                    st_step = _eval_num(node.args[0].args[2])
                    if st_step is not None and abs(st_step) in (2.0, 3.0):
                        st["y_strided_range_line"] = ln
            lbl_node = kw.get("labels") or (node.args[1] if len(node.args) >= 2 else None)
            if lbl_node is not None:
                st["ytick_texts"].extend(_collect_strings(lbl_node))
                is_strided, reason = _is_strided_tick_expr(lbl_node)
                if is_strided and ln not in strided_tick_lines:
                    strided_tick_lines.add(ln)
                    findings.append(
                        {
                            "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                            "severity": "CRITICAL",
                            "line": ln,
                            "file": p.name,
                            "detail": f"{recv}.{fn}() drops category labels ({reason})",
                        }
                    )
        elif fn in ("set_xticks", "xticks"):
            if node.args:
                seq = _eval_num_seq(node.args[0])
                if seq is not None:
                    st["xticks"] = seq
                is_strided, reason = _is_strided_tick_expr(node.args[0])
                if is_strided and ln not in strided_tick_lines:
                    strided_tick_lines.add(ln)
                    findings.append(
                        {
                            "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                            "severity": "CRITICAL",
                            "line": ln,
                            "file": p.name,
                            "detail": f"{recv}.{fn}() strides category ticks ({reason})",
                        }
                    )
                elif (
                    isinstance(node.args[0], ast.Call)
                    and _call_name(node.args[0]) in ("range", "arange")
                    and len(node.args[0].args) >= 3
                ):
                    st_step = _eval_num(node.args[0].args[2])
                    if st_step is not None and abs(st_step) in (2.0, 3.0):
                        st["x_strided_range_line"] = ln
            lbl_node = kw.get("labels") or (node.args[1] if len(node.args) >= 2 else None)
            if lbl_node is not None:
                st["xtick_texts"].extend(_collect_strings(lbl_node))
                is_strided, reason = _is_strided_tick_expr(lbl_node)
                if is_strided and ln not in strided_tick_lines:
                    strided_tick_lines.add(ln)
                    findings.append(
                        {
                            "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                            "severity": "CRITICAL",
                            "line": ln,
                            "file": p.name,
                            "detail": f"{recv}.{fn}() drops category labels ({reason})",
                        }
                    )
        elif fn in ("text", "annotate", "bar_label"):
            st["data_label_texts"].extend(_collect_strings(node))
        elif fn == "legend":
            st["legend_texts"].extend(_collect_strings(node))

        if fn in _TEXT_PLOTTING_CALLS:
            for s_ln, s_val in _collect_strings(node):
                plot_strings.append((s_ln, s_val))

    # Also capture module-level string constants assigned to label/title variables
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            tgt_names = " ".join(ast.unparse(t).lower() for t in node.targets)
            if any(k in tgt_names for k in ("label", "title", "legend", "caption", "text")):
                plot_strings.extend(_collect_strings(node.value))

    # Resolve active figure width for each line
    fig_widths.sort(key=lambda t: t[0])
    default_fig_w = fig_widths[0][1] if fig_widths else target_w

    def _fig_w_at(lineno: int) -> float:
        w = default_fig_w
        for fw_line, fw_val in fig_widths:
            if fw_line <= lineno:
                w = fw_val
            else:
                break
        return w

    # 1. Projected typography floor
    eff_pts: list[float] = []
    body_eff_pts: list[float] = []
    for ln, raw_pt, is_body in raw_fonts:
        fw = _fig_w_at(ln)
        eff = raw_pt * (target_w / max(0.5, fw))
        eff_pts.append(eff)
        if is_body:
            body_eff_pts.append(eff)
        if eff < 7.0:
            findings.append(
                {
                    "rule_code": "PROJECTED_FONT_FLOOR",
                    "severity": "CRITICAL" if eff < 5.5 else "HIGH",
                    "line": ln,
                    "file": p.name,
                    "detail": (
                        f"Projected font size eff_pt={eff:.2f} pt < 7.0 pt "
                        f"(raw={raw_pt:.2f} pt, fig_w={fw:.2f} in, target_w={target_w:.2f} in)"
                    ),
                }
            )

    min_eff = round(min(eff_pts), 3) if eff_pts else None
    med_body_eff = round(statistics.median(body_eff_pts), 3) if body_eff_pts else None
    if len(body_eff_pts) >= 3 and med_body_eff is not None and med_body_eff < 7.6:
        findings.append(
            {
                "rule_code": "PROJECTED_MEDIAN_BODY_FONT",
                "severity": "HIGH",
                "line": 1,
                "file": p.name,
                "detail": f"Median body projected font size eff_pt={med_body_eff:.2f} pt < 7.6 pt",
            }
        )

    # 2. Bold overload check
    bold_ratio: float | None = None
    if rc_font_weight is not None and rc_font_weight[1]:
        bold_ratio = 1.0
        findings.append(
            {
                "rule_code": "BOLD_OVERLOAD",
                "severity": "HIGH",
                "line": rc_font_weight[0],
                "file": p.name,
                "detail": "Global font.weight set to bold; violates selective Nature hierarchy (bold_ratio <= 75%)",
            }
        )
    else:
        combined_weights = [(ln, b) for ln, b, _ in text_call_weights] + explicit_weight_dicts
        explicit_bolds = [ln for ln, b, exp in text_call_weights if exp and b] + [
            ln for ln, b in explicit_weight_dicts if b
        ]
        if combined_weights and len(explicit_bolds) >= 3:
            b_cnt = sum(1 for _, b in combined_weights if b)
            bold_ratio = round(b_cnt / len(combined_weights), 4)
            if bold_ratio > 0.75:
                findings.append(
                    {
                        "rule_code": "BOLD_OVERLOAD",
                        "severity": "HIGH",
                        "line": explicit_bolds[0],
                        "file": p.name,
                        "detail": f"Selective bold hierarchy violated: bold_ratio={bold_ratio:.2f} > 0.75 ({b_cnt}/{len(combined_weights)})",
                    }
                )
        elif combined_weights:
            b_cnt = sum(1 for _, b in combined_weights if b)
            bold_ratio = round(b_cnt / len(combined_weights), 4)

    # 3. Statistical graphics honesty per axes
    for (ax_scope, recv), st in axes_state.items():
        scope_tag = f" [in {ax_scope}]" if ax_scope != "<module>" else ""
        if st["bar_line"] is not None and not st["y_log"] and st["ylim"] is not None:
            y0, y1, lim_ln = st["ylim"]
            if y0 is not None and y0 > 0.0 and (y1 is None or y1 > y0):
                findings.append(
                    {
                        "rule_code": "NONZERO_BAR_BASELINE_TRAP",
                        "severity": "HIGH",
                        "line": lim_ln,
                        "file": p.name,
                        "detail": f"{recv}.bar paired with truncated positive baseline ylim=({y0}, {y1}); use dot/point-interval plot{scope_tag}",
                    }
                )
        if st["barh_line"] is not None and not st["x_log"] and st["xlim"] is not None:
            x0, x1, lim_ln = st["xlim"]
            if x0 is not None and x0 > 0.0 and (x1 is None or x1 > x0):
                findings.append(
                    {
                        "rule_code": "NONZERO_BAR_BASELINE_TRAP",
                        "severity": "HIGH",
                        "line": lim_ln,
                        "file": p.name,
                        "detail": f"{recv}.barh paired with truncated positive baseline xlim=({x0}, {x1}); use dot/point-interval plot{scope_tag}",
                    }
                )

        if st["y_pct_line"] is not None and st["ylim"] is not None:
            _, y1, lim_ln = st["ylim"]
            yticks = st["yticks"]
            capped = yticks is not None and len(yticks) > 0 and max(yticks) <= 100.0
            if y1 is not None and y1 > 100.0 and not capped:
                findings.append(
                    {
                        "rule_code": "IMPOSSIBLE_PERCENT_AXIS_BOUND",
                        "severity": "HIGH",
                        "line": lim_ln,
                        "file": p.name,
                        "detail": f"Percentage y-axis on {recv} has upper limit {y1} > 100 without capped ticks <= 100{scope_tag}",
                    }
                )
        if st["x_pct_line"] is not None and st["xlim"] is not None:
            _, x1, lim_ln = st["xlim"]
            xticks = st["xticks"]
            capped = xticks is not None and len(xticks) > 0 and max(xticks) <= 100.0
            if x1 is not None and x1 > 100.0 and not capped:
                findings.append(
                    {
                        "rule_code": "IMPOSSIBLE_PERCENT_AXIS_BOUND",
                        "severity": "HIGH",
                        "line": lim_ln,
                        "file": p.name,
                        "detail": f"Percentage x-axis on {recv} has upper limit {x1} > 100 without capped ticks <= 100{scope_tag}",
                    }
                )

        if st["y_unit01_line"] is not None and st["ylim"] is not None:
            _, y1, lim_ln = st["ylim"]
            yticks = st["yticks"]
            capped = yticks is not None and len(yticks) > 0 and max(yticks) <= 1.0
            if y1 is not None and y1 > 1.0 and not capped:
                findings.append(
                    {
                        "rule_code": "IMPOSSIBLE_PERCENT_AXIS_BOUND",
                        "severity": "HIGH",
                        "line": lim_ln,
                        "file": p.name,
                        "detail": f"Unit [0, 1] y-axis on {recv} has upper limit {y1} > 1.0 without capped ticks <= 1.0{scope_tag}",
                    }
                )
        if st["x_unit01_line"] is not None and st["xlim"] is not None:
            _, x1, lim_ln = st["xlim"]
            xticks = st["xticks"]
            capped = xticks is not None and len(xticks) > 0 and max(xticks) <= 1.0
            if x1 is not None and x1 > 1.0 and not capped:
                findings.append(
                    {
                        "rule_code": "IMPOSSIBLE_PERCENT_AXIS_BOUND",
                        "severity": "HIGH",
                        "line": lim_ln,
                        "file": p.name,
                        "detail": f"Unit [0, 1] x-axis on {recv} has upper limit {x1} > 1.0 without capped ticks <= 1.0{scope_tag}",
                    }
                )

        # P10: Strided constant range(0, N, 2) on categorical bar/labeled axis
        if (
            st["x_strided_range_line"] is not None
            and st["x_strided_range_line"] not in strided_tick_lines
            and (st["bar_line"] is not None or bool(st["xtick_texts"]))
        ):
            strided_tick_lines.add(st["x_strided_range_line"])
            findings.append(
                {
                    "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                    "severity": "CRITICAL",
                    "line": st["x_strided_range_line"],
                    "file": p.name,
                    "detail": f"{recv}.set_xticks(range(..., step)) omits categorical bar/tick labels{scope_tag}",
                }
            )
        if (
            st["y_strided_range_line"] is not None
            and st["y_strided_range_line"] not in strided_tick_lines
            and (st["barh_line"] is not None or bool(st["ytick_texts"]))
        ):
            strided_tick_lines.add(st["y_strided_range_line"])
            findings.append(
                {
                    "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                    "severity": "CRITICAL",
                    "line": st["y_strided_range_line"],
                    "file": p.name,
                    "detail": f"{recv}.set_yticks(range(..., step)) omits categorical bar/tick labels{scope_tag}",
                }
            )

        # P10: NEGATIVE_PROBABILITY_SURVIVAL_AXIS
        y_ctx_str = " ".join(txt for _, txt in st["ylabel_texts"] + st["title_texts"])
        y_ctx_clean = _P10_CI_PHRASE_RE.sub("", y_ctx_str)
        if st["ylim"] is not None and (
            st["is_survival_plot"]
            or (_P10_PROB_SURV_RE.search(y_ctx_clean) and not _P10_SIGNED_METRIC_RE.search(y_ctx_str))
        ):
            y0, y1, lim_ln = st["ylim"]
            if y0 is not None and y0 < -0.01:
                findings.append(
                    {
                        "rule_code": "NEGATIVE_PROBABILITY_SURVIVAL_AXIS",
                        "severity": "CRITICAL",
                        "line": lim_ln,
                        "file": p.name,
                        "detail": f"Survival/probability y-axis on {recv} sets negative lower bound ylim=({y0}, {y1}){scope_tag}",
                    }
                )
        x_ctx_str = " ".join(txt for _, txt in st["xlabel_texts"])
        x_ctx_clean = _P10_CI_PHRASE_RE.sub("", x_ctx_str)
        if (
            st["xlim"] is not None
            and x_ctx_clean
            and _P10_PROB_SURV_RE.search(x_ctx_clean)
            and not _P10_SIGNED_METRIC_RE.search(f"{x_ctx_str} {' '.join(t for _, t in st['title_texts'])}")
        ):
            x0, x1, lim_ln = st["xlim"]
            is_sym_signed = (
                x0 is not None
                and x1 is not None
                and x0 < -0.01
                and x1 > 1.05
                and abs(abs(x0) - abs(x1)) <= 0.1 * max(abs(x0), abs(x1))
            )
            if x0 is not None and x0 < -0.01 and not is_sym_signed:
                findings.append(
                    {
                        "rule_code": "NEGATIVE_PROBABILITY_SURVIVAL_AXIS",
                        "severity": "CRITICAL",
                        "line": lim_ln,
                        "file": p.name,
                        "detail": f"Survival/probability x-axis on {recv} sets negative lower bound xlim=({x0}, {x1}){scope_tag}",
                    }
                )

        if st["boxplot_line"] is not None and not st["has_overlay_points"]:
            findings.append(
                {
                    "rule_code": "NAKED_BOXPLOT_NO_POINTS",
                    "severity": "CRITICAL",
                    "line": st["boxplot_line"],
                    "file": p.name,
                    "detail": (
                        f"Naked boxplot on {recv} lacks overlaid individual observations "
                        f"(scatter/stripplot/swarmplot){scope_tag}"
                    ),
                }
            )

        if st["bar_line"] is not None or st["barh_line"] is not None or st["has_scatter_or_point"]:
            for txt_ln, txt_s in (
                st["title_texts"]
                + st["xlabel_texts"]
                + st["ylabel_texts"]
                + st["legend_texts"]
                + st["data_label_texts"]
            ):
                if (
                    (_P11_RELAXED_010_RE.search(txt_s) or _P11_BORDERLINE_FDR_RE.search(txt_s))
                    and not _has_comment_tag(lines, txt_ln, txt_ln, "# EXPLORATORY_TREND_THRESHOLD_DECLARED:")
                ):
                    findings.append(
                        {
                            "rule_code": "RELAXED_FDR_010_HIGHLIGHT",
                            "severity": "CRITICAL",
                            "line": txt_ln,
                            "file": p.name,
                            "detail": (
                                f"Relaxed/borderline FDR/q threshold ({txt_s!r}) on {recv} bar/scatter plot "
                                f"without '# EXPLORATORY_TREND_THRESHOLD_DECLARED:'{scope_tag}"
                            ),
                        }
                    )
                    break

        eff_ctx_ln = next(
            (t_ln for t_ln, t_s in (st["xlabel_texts"] + st["ylabel_texts"] + st["title_texts"]) if _P11_EFFECT_RATIO_RE.search(t_s)),
            None,
        )
        if (
            eff_ctx_ln is not None
            and (st["bar_line"] is not None or st["barh_line"] is not None or st["has_scatter_or_point"])
            and not (st["bar_has_err"] or st["has_ci_line"])
        ):
            findings.append(
                {
                    "rule_code": "EFFECT_RATIO_WITHOUT_CI",
                    "severity": "CRITICAL",
                    "line": eff_ctx_ln,
                    "file": p.name,
                    "detail": (
                        f"Effect-size/ratio plot on {recv} lacks confidence-interval errorbar/hlines/vlines{scope_tag}"
                    ),
                }
            )

        if st["boxplot_flier_clipped_line"] is not None:
            bx_ln = st["boxplot_flier_clipped_line"]
            bx_vals = st["boxplot_literal_vals"]
            bx_clipped_lim = False
            if bx_vals and st["ylim"] is not None:
                y0, y1, _ = st["ylim"]
                lo_y = min(y0, y1) if (y0 is not None and y1 is not None) else y0
                hi_y = max(y0, y1) if (y0 is not None and y1 is not None) else y1
                if (lo_y is not None and min(bx_vals) < lo_y - 1e-6) or (hi_y is not None and max(bx_vals) > hi_y + 1e-6):
                    bx_clipped_lim = True
            if bx_vals and st["xlim"] is not None:
                x0, x1, _ = st["xlim"]
                lo_x = min(x0, x1) if (x0 is not None and x1 is not None) else x0
                hi_x = max(x0, x1) if (x0 is not None and x1 is not None) else x1
                if (lo_x is not None and min(bx_vals) < lo_x - 1e-6) or (hi_x is not None and max(bx_vals) > hi_x + 1e-6):
                    bx_clipped_lim = True
            if (not st["has_overlay_points"]) or bx_clipped_lim:
                findings.append(
                    {
                        "rule_code": "SILENT_BOXPLOT_FLIER_CLIPPING",
                        "severity": "CRITICAL",
                        "line": bx_ln,
                        "file": p.name,
                        "detail": (
                            f"Boxplot on {recv} hides outliers (showfliers=False/fliersize=0) without overlaid "
                            f"scatter/stripplot/swarmplot points (or clips literal fliers){scope_tag}"
                        ),
                    }
                )

        for grp_name, grp_texts in (
            ("x-axis", st["xlabel_texts"] + st["xtick_texts"]),
            ("y-axis", st["ylabel_texts"] + st["ytick_texts"]),
            ("data labels", st["data_label_texts"]),
        ):
            fams = _detect_stat_metric_families(grp_texts)
            if len(fams) >= 2:
                fam_names = sorted(fams.keys())
                findings.append(
                    {
                        "rule_code": "MIXED_INCOMPATIBLE_STAT_AXIS",
                        "severity": "CRITICAL",
                        "line": min(fams.values()),
                        "file": p.name,
                        "detail": (
                            f"Incompatible statistical metric families {fam_names} mixed on {recv} {grp_name}{scope_tag}"
                        ),
                    }
                )
                break
            # v3.2.0 expanded single-axis metric collision check (e.g. Spearman rho vs Hedges' g)
            _exp_metric_pats = (
                ("CORRELATION", re.compile(r"(?i)\b(?:spearman|pearson)\b|\brho\s*=|\bρ\s*=")),
                ("EFFECT_DG", re.compile(r"(?i)\b(?:hedges'?s?\s*g|cohen'?s?\s*d)\b")),
                ("HAZARD_RATIO", re.compile(r"(?i)\b(?:hazard\s*ratio|hr)\b")),
                ("LOG2FC", re.compile(r"(?i)\blog2\s*_?\s*fc\b")),
                ("AUROC", re.compile(r"(?i)\bauroc\b")),
                ("NES", re.compile(r"\bNES\b")),
            )
            exp_fams: dict[str, int] = {}
            for t_ln, t_s in grp_texts:
                for mf_k, mf_rx in _exp_metric_pats:
                    if mf_rx.search(t_s) and mf_k not in exp_fams:
                        exp_fams[mf_k] = t_ln
            if len(exp_fams) >= 2:
                findings.append(
                    {
                        "rule_code": "MIXED_METRIC_ON_SAME_AXIS",
                        "severity": "CRITICAL",
                        "line": min(exp_fams.values()),
                        "file": p.name,
                        "detail": (
                            f"Incompatible metric types {sorted(exp_fams.keys())} mixed on {recv} {grp_name}{scope_tag}"
                        ),
                    }
                )
                break
            # v3.3.1: single axis label listing two distinct effect-size metrics (e.g. "Cohen's d / Hedges' g", "blood d / tumor g")
            if grp_name in ("x-axis", "y-axis") and "# MIXED_METRIC_AXIS_VERIFIED:" not in src:
                from .visual_forensics_v321 import detect_mixed_metric_axis_label

                lbl_only = st["xlabel_texts"] if grp_name == "x-axis" else st["ylabel_texts"]
                mixed_hit = False
                for t_ln, t_s in lbl_only:
                    mp = detect_mixed_metric_axis_label(t_s)
                    if mp is not None:
                        findings.append(
                            {
                                "rule_code": "MIXED_METRIC_ON_SAME_AXIS",
                                "severity": "CRITICAL",
                                "line": t_ln,
                                "file": p.name,
                                "metrics": list(mp),
                                "detail": (
                                    f"Axis label {t_s!r} on {recv} {grp_name} mixes distinct effect-size/statistical "
                                    f"metrics {list(mp)} on one axis{scope_tag}"
                                ),
                            }
                        )
                        mixed_hit = True
                        break
                if mixed_hit:
                    break

        if st["twinx_line"] is not None:
            findings.append(
                {
                    "rule_code": "DUAL_Y_AXIS_TRAP",
                    "severity": "HIGH",
                    "line": st["twinx_line"],
                    "file": p.name,
                    "detail": f"Dual axis ({recv}.twinx/twiny) distorts visual correlation; split into aligned stacked facets{scope_tag}",
                }
            )

        bar_ln = st["bar_line"] or st["barh_line"]
        if bar_ln is not None:
            is_log_bar = st["y_log"] if st["bar_line"] is not None else st["x_log"]
            b_vals = st["bar_vals"]
            if not st["bar_has_err"] and not st["has_points_or_lines"]:
                csv_small = (csv_stats["min_rows"] is not None) and (1 < csv_stats["min_rows"] <= 30)
                has_cohort_cue = bool(
                    re.search(r"\b(paired|patient|mouse|mice|subject|pre_post|pre\s*->\s*post|replicate)\b", src, re.I)
                )
                inline_small = (b_vals is not None) and (2 <= len(b_vals) <= 30) and has_cohort_cue
                if csv_small or inline_small:
                    findings.append(
                        {
                            "rule_code": "SMALL_N_NAKED_BAR",
                            "severity": "HIGH",
                            "line": bar_ln,
                            "file": p.name,
                            "detail": f"Naked {recv}.bar/barh on small-N/cohort data (N <= 30) without error bars or individual points{scope_tag}",
                        }
                    )
            if not is_log_bar and not has_split_or_inset and not st.get("bar_stacked"):
                crush_hit: tuple[float, float] | None = None
                if b_vals is not None:
                    if all(v >= 0 for v in b_vals):
                        is_cr, mx_v, mn_v = _is_homogeneous_crush(b_vals)
                        if is_cr:
                            crush_hit = (mx_v, mn_v)
                else:
                    col_series = csv_stats.get("col_pos_vals") or []
                    is_single_bar_csv = (
                        len(csv_stats["files"]) == 1
                        and len(axes_state) <= 1
                        and len(col_series) == 1
                    )
                    bar_exprs = st.get("bar_exprs") or []
                    for _f_rel, col_nm, c_vals in col_series:
                        col_bound = any(
                            re.search(rf"(?<![A-Za-z0-9_]){re.escape(col_nm)}(?![A-Za-z0-9_])", expr)
                            for expr in bar_exprs
                        )
                        if not (col_bound or is_single_bar_csv):
                            continue
                        is_cr, mx_v, mn_v = _is_homogeneous_crush(c_vals)
                        if is_cr:
                            crush_hit = (mx_v, mn_v)
                            break
                if crush_hit is not None:
                    mx_v, mn_v = crush_hit
                    findings.append(
                        {
                            "rule_code": "DOMINANT_CLASS_CRUSH",
                            "severity": "HIGH",
                            "line": bar_ln,
                            "file": p.name,
                            "detail": f"Dominant class ({mx_v:g}) crushes minor class ({mn_v:g}) on linear single bar scale; split or add inset{scope_tag}",
                        }
                    )

    _PLOT_IMPORT_ROOTS = frozenset({"matplotlib", "seaborn", "plotly", "danqing", "plotnine"})
    _REAL_PLOT_CALLS = frozenset(
        {
            "plot",
            "scatter",
            "bar",
            "barh",
            "errorbar",
            "subplots",
            "savefig",
            "savefig_verified",
            "boxplot",
            "violinplot",
            "imshow",
            "hist",
            "hlines",
            "vlines",
            "stem",
            "regplot",
            "stripplot",
            "swarmplot",
            "pointplot",
            "lineplot",
            "barplot",
            "heatmap",
            "clustermap",
        }
    )
    has_plot_import = False
    has_real_plot_call = False
    for _ast_n in ast.walk(tree):
        if isinstance(_ast_n, ast.Import):
            for _al in _ast_n.names:
                if (_al.name or "").split(".", 1)[0] in _PLOT_IMPORT_ROOTS:
                    has_plot_import = True
                    break
        elif isinstance(_ast_n, ast.ImportFrom):
            if (_ast_n.module or "").split(".", 1)[0] in _PLOT_IMPORT_ROOTS:
                has_plot_import = True
        elif isinstance(_ast_n, ast.Call):
            if _call_name(_ast_n) in _REAL_PLOT_CALLS:
                has_real_plot_call = True
        if has_plot_import or has_real_plot_call:
            break
    has_plotting_context = bool(has_plot_import or has_real_plot_call)
    if forest_evidence_line is None and has_plotting_context:
        m_for = re.search(r"(?:odds\s+ratio|hazard\s+ratio|forest\s+plot)", src, re.I)
        if m_for:
            forest_evidence_line = src[: m_for.start()].count("\n") + 1
    if has_plotting_context and forest_evidence_line is not None and not has_ci_geom and not any(st["bar_line"] or st["barh_line"] for st in axes_state.values()):
        findings.append(
            {
                "rule_code": "FOREST_MISSING_CI",
                "severity": "HIGH",
                "line": forest_evidence_line,
                "file": p.name,
                "detail": "OR/HR forest plot lacks confidence interval bars (errorbar / hlines / CI segments)",
            }
        )

    # 4. Polar projection without set_rlim
    for p_ln, p_scope, _p_recv in polar_calls:
        paired_rlim = (p_scope in rlim_scopes) or bool(
            {r for s, r in rmin_receivers if s == p_scope}
            & {r for s, r in rmax_receivers if s == p_scope}
        )
        if not paired_rlim:
            scope_tag = f" [in {p_scope}]" if p_scope != "<module>" else ""
            findings.append(
                {
                    "rule_code": "POLAR_SIGNED_RADIUS_INVERSION",
                    "severity": "HIGH",
                    "line": p_ln,
                    "file": p.name,
                    "detail": f"Polar plot lacks explicit set_rlim(...) (required to prevent negative radial inversion){scope_tag}",
                }
            )
            break

    # 5. Arial-first math Unicode tofu trap
    if arial_first_sans is not None and all_math_glyphs:
        glyphs = sorted({g for _, g in all_math_glyphs})
        findings.append(
            {
                "rule_code": "ARIAL_FIRST_MATH_TOFU_TRAP",
                "severity": "CRITICAL",
                "line": arial_first_sans[0],
                "file": p.name,
                "detail": (
                    f"Arial/Helvetica-first font.sans-serif={arial_first_sans[1]} combined with math Unicode "
                    f"glyphs {glyphs}; place 'DejaVu Sans' first to avoid tofu boxes"
                ),
            }
        )

    # 6. Internal audit vocabulary leakage, P10 job/script leaks, literal zero p-values & species-ortholog coherence
    seen_vocab: set[tuple[int, str]] = set()
    seen_console: set[tuple[int, str]] = set()
    seen_job_leak: set[tuple[int, str]] = set()
    for s_ln, s_val in plot_strings:
        for tok_name, pat in _INTERNAL_AUDIT_PATTERNS:
            if pat.search(s_val) and (s_ln, tok_name) not in seen_vocab:
                seen_vocab.add((s_ln, tok_name))
                findings.append(
                    {
                        "rule_code": "INTERNAL_AUDIT_VOCABULARY_IN_PLOT",
                        "severity": "HIGH",
                        "line": s_ln,
                        "file": p.name,
                        "detail": f"Internal audit token {tok_name!r} leaked into rendered plot string",
                    }
                )
        for tok_name, pat in _CONSOLE_JARGON_PATTERNS:
            if pat.search(s_val) and (s_ln, tok_name) not in seen_console:
                seen_console.add((s_ln, tok_name))
                findings.append(
                    {
                        "rule_code": "MAIN_FIGURE_CONSOLE_JARGON",
                        "severity": "HIGH",
                        "line": s_ln,
                        "file": p.name,
                        "detail": f"Statistical/software console shorthand {tok_name!r} on plot label; replace with plain biomedical terminology",
                    }
                )
        m_job = _P10_INTERNAL_JOBID_LEAK_RE.search(s_val)
        if m_job and (s_ln, m_job.group(0)) not in seen_job_leak:
            seen_job_leak.add((s_ln, m_job.group(0)))
            findings.append(
                {
                    "rule_code": "INTERNAL_JOBID_OR_SCRIPT_LEAK",
                    "severity": "HIGH",
                    "line": s_ln,
                    "file": p.name,
                    "detail": f"Internal job ID or script/QA tag {m_job.group(0)!r} leaked into rendered plot string",
                }
            )
        m_zp = _P10_ZERO_ROUNDED_PVAL_RE.search(s_val)
        if m_zp and s_ln not in zero_pval_fmt_lines:
            zero_pval_fmt_lines.add(s_ln)
            findings.append(
                {
                    "rule_code": "ZERO_ROUNDED_PVALUE_TEXT",
                    "severity": "CRITICAL",
                    "line": s_ln,
                    "file": p.name,
                    "detail": f"Literal zero-rounded p-value {m_zp.group(0)!r} in rendered plot string",
                }
            )

    for sp_hit in check_species_symbol_coherence(plot_strings, combined_context=False):
        findings.append(
            {
                "rule_code": sp_hit["rule"],
                "severity": sp_hit["severity"],
                "line": sp_hit["location"],
                "file": p.name,
                "detail": sp_hit["detail"],
            }
        )

    # v3.2.0 Static Graphic Semantic Honesty & Hygiene Checks (Python AST / source)
    # 1) HARDCODED_SYNTHETIC_SE_FORMULA (CRITICAL)
    if "# EMPIRICAL_SE_VERIFIED:" not in src and "# SIMULATION_ONLY:" not in src:
        _se_var_rx = re.compile(r"(?i)^(?:se|sem|std_err|stderr|yerr|xerr|ci_err|ci_half|err)$|(?:_se|_sem|_stderr|_yerr|_xerr)$")
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                tgt_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if any(_se_var_rx.match(tn) for tn in tgt_names):
                    rhs_src = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
                    # Catch np.sqrt(<const> + <var>**2 / <const>) or <const> * abs(val) or abs(val)/1.96
                    is_synth_sqrt = bool(
                        re.search(
                            r"sqrt\s*\(\s*(?:\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*/\s*\([^)]+\))\s*\+\s*[^)]*\*\*\s*2\s*/\s*\d+(?:\.\d+)?\s*\)",
                            rhs_src,
                        )
                    )
                    is_prop_mock = bool(
                        re.search(r"^(?:0?\.\d+\s*\*\s*(?:abs\s*\(|np\.abs\s*\()?\w+|(?:abs\s*\(|np\.abs\s*\()?\w+\)?\s*\*\s*0?\.\d+)$", rhs_src)
                    ) and not re.search(r"(?i)(?:ci_hi|ci_lo|upper|lower|sd|std)", rhs_src)
                    is_backcalc_z = bool(re.search(r"/\s*(?:1\.96|1\.645|2\.576|norm\.ppf|norm\.isf)\b", rhs_src)) and not re.search(
                        r"(?i)(?:ci_hi|ci_lo|upper|lower|3\.92|2\s*\*\s*1\.96)", rhs_src
                    )
                    if is_synth_sqrt or is_prop_mock or is_backcalc_z:
                        findings.append(
                            {
                                "rule_code": "HARDCODED_SYNTHETIC_SE_FORMULA",
                                "severity": "CRITICAL",
                                "line": getattr(node, "lineno", 1),
                                "file": p.name,
                                "detail": (
                                    f"Synthetic hardcoded SE formula '{tgt_names[0]} = {rhs_src}' lacks empirical "
                                    "CI or dynamic N1/N2 columns from TSV (use TSV CI/SE or real N1/N2)."
                                ),
                            }
                        )

    # 2) RETROACTIVE_CONTROL_HARKING (CRITICAL)
    if "# PREREGISTERED_NEGATIVE_CONTROL:" not in src:
        m_hark = re.search(
            r"(?i)(?:if\s+[^\n]*(?:p_?val|pval|fdr|padj|q_?val)\s*>=?\s*0\.05[^\n]*[\r\n]+[^\n]*(?:\(\s*ctrl\s*\)|negative\s+control|specificity\s+control)"
            r"|(?:np\.where\s*\([^)]*(?:p_?val|pval|fdr|padj|q_?val)\s*>=?\s*0\.05[^)]*(?:\(\s*ctrl\s*\)|negative\s+control|specificity\s+control)))",
            src,
        )
        if m_hark:
            ln_h = src[: m_hark.start()].count("\n") + 1
            findings.append(
                {
                    "rule_code": "RETROACTIVE_CONTROL_HARKING",
                    "severity": "CRITICAL",
                    "line": ln_h,
                    "file": p.name,
                    "detail": "Conditional relabeling of non-significant feature (p/FDR >= 0.05) as negative/specificity control.",
                }
            )

    # 3) LABEL_ENTITY_PURITY_MISMATCH (CRITICAL): renaming a 'Mixed' cluster key to a label omitting 'Mixed'
    if "# ENTITY_PURITY_VERIFIED:" not in src:
        _hex_val_re = re.compile(r"^#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6}|[0-9A-Fa-f]{8})$")
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for k_n, v_n in zip(node.keys, node.values):
                    if isinstance(k_n, ast.Constant) and isinstance(k_n.value, str) and isinstance(v_n, ast.Constant) and isinstance(v_n.value, str):
                        # v3.7.0 (DANQING-007): Exempt #RRGGBB hex palette dictionaries
                        if _hex_val_re.match(v_n.value.strip()):
                            continue
                        if re.search(r"(?i)(?:^|_|\b)mixed(?:$|_|\b)", k_n.value) and not re.search(r"(?i)mixed", v_n.value):
                            findings.append(
                                {
                                    "rule_code": "LABEL_ENTITY_PURITY_MISMATCH",
                                    "severity": "CRITICAL",
                                    "line": getattr(k_n, "lineno", 1),
                                    "file": p.name,
                                    "detail": (
                                        f"Source cluster '{k_n.value}' contains 'Mixed' but is mapped to "
                                        f"pure display label '{v_n.value}' omitting 'Mixed'."
                                    ),
                                }
                            )

    # 4) COLORBAR_AXIS_DIRECTION_MISMATCH (HIGH): column Z-score labeled 'Row Z-score' (or vice versa) or inverted cbar
    if "# COLORBAR_AXIS_VERIFIED:" not in src:
        has_col_z = bool(re.search(r"(?i)(?:zscore\s*\([^)]*axis\s*=\s*0|\.mean\s*\(\s*axis\s*=\s*0\s*\)|\.std\s*\(\s*axis\s*=\s*0\s*\))", src))
        has_row_z = bool(re.search(r"(?i)(?:zscore\s*\([^)]*axis\s*=\s*1|\.mean\s*\(\s*axis\s*=\s*1\s*\)|\.std\s*\(\s*axis\s*=\s*1\s*\))", src))
        for s_ln, s_txt in plot_strings:
            if has_col_z and not has_row_z and re.search(r"(?i)\brow[\s_-]*z[- ]?score\b", s_txt):
                findings.append(
                    {
                        "rule_code": "COLORBAR_AXIS_DIRECTION_MISMATCH",
                        "severity": "HIGH",
                        "line": s_ln,
                        "file": p.name,
                        "detail": f"Column-wise Z-score (axis=0) contradicts colorbar/axis label '{s_txt}'.",
                    }
                )
            elif has_row_z and not has_col_z and re.search(r"(?i)\bcol(?:umn)?[\s_-]*z[- ]?score\b", s_txt):
                findings.append(
                    {
                        "rule_code": "COLORBAR_AXIS_DIRECTION_MISMATCH",
                        "severity": "HIGH",
                        "line": s_ln,
                        "file": p.name,
                        "detail": f"Row-wise Z-score (axis=1) contradicts colorbar/axis label '{s_txt}'.",
                    }
                )

    # v4.0.0 B08: Static AST parity check for print_dense_cell on wide slide/figure (> 7.25 in)
    for call_n in ast.walk(tree):
        if not isinstance(call_n, ast.Call):
            continue
        is_print_dense = False
        explicit_tw: float | None = None
        for kw in call_n.keywords:
            if kw.arg == "typography_mode" and isinstance(kw.value, ast.Constant) and str(kw.value.value).strip().lower() == "print_dense_cell":
                is_print_dense = True
            elif kw.arg == "target_width_in" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)) and not isinstance(kw.value.value, bool):
                explicit_tw = float(kw.value.value)
        if not is_print_dense:
            continue
        eff_w_chk = explicit_tw if explicit_tw is not None else (fig_widths[0][1] if fig_widths else target_w)
        if eff_w_chk > 7.25 + 1e-6:
            ln_pd = getattr(call_n, "lineno", 1)
            findings.append(
                {
                    "rule_code": "PRINT_DENSE_MODE_ON_WIDE_SLIDE_FORBIDDEN",
                    "severity": "CRITICAL",
                    "line": ln_pd,
                    "file": p.name,
                    "target_width_in": round(eff_w_chk, 3),
                    "detail": (
                        f"Line {ln_pd} uses typography_mode='print_dense_cell' with width {eff_w_chk:.2f} in (> 7.25 in); "
                        "print_dense_cell is restricted to journal print plates <= 7.25 in wide."
                    ),
                }
            )
            break

    # v3.3.0: BLIND_LABEL_SLICE_TRUNCATION (HIGH) on legend/tick/text labels (e.g. [:6] -> "Th1/Th", "NK3 Ad")
    if "# SLICE_TRUNCATION_INTENTIONAL:" not in src:
        _hash_id_var_rx = re.compile(r"(?i)(?:sha|hash|hex|md5|uuid|digest|commit|date|iso|utc|time|ts|ver)")
        seen_trunc_ln: set[int] = set()
        for call_n in ast.walk(tree):
            if not isinstance(call_n, ast.Call):
                continue
            fn_name = (
                call_n.func.attr
                if isinstance(call_n.func, ast.Attribute)
                else (call_n.func.id if isinstance(call_n.func, ast.Name) else "")
            )
            is_label_call = fn_name in {"set_xticklabels", "set_yticklabels", "text", "annotate"}
            label_exprs: list[ast.AST] = []
            if is_label_call:
                label_exprs.extend(call_n.args)
            for kw in call_n.keywords:
                if kw.arg in {"label", "labels", "text", "s"}:
                    label_exprs.append(kw.value)
            for expr in label_exprs:
                for sub in ast.walk(expr):
                    if not isinstance(sub, ast.Subscript):
                        continue
                    sl = sub.slice
                    if not isinstance(sl, ast.Slice):
                        continue
                    if sl.lower is not None and not (isinstance(sl.lower, ast.Constant) and sl.lower.value == 0):
                        continue
                    if isinstance(sl.upper, ast.Constant) and isinstance(sl.upper.value, int) and 1 <= sl.upper.value <= 12:
                        try:
                            base_src = ast.unparse(sub.value)
                        except Exception:
                            base_src = ""
                        if _hash_id_var_rx.search(base_src):
                            continue
                        ln_tr = getattr(sub, "lineno", getattr(call_n, "lineno", 1))
                        if ln_tr not in seen_trunc_ln:
                            seen_trunc_ln.add(ln_tr)
                            findings.append(
                                {
                                    "rule_code": "BLIND_LABEL_SLICE_TRUNCATION",
                                    "severity": "HIGH",
                                    "line": ln_tr,
                                    "file": p.name,
                                    "slice_len": int(sl.upper.value),
                                    "detail": (
                                        f"Line {ln_tr} blindly slices display label expression '{base_src[:40]}[:{sl.upper.value}]', "
                                        "risking mid-word truncation (e.g. 'Th1/Th', 'NK3 Ad'); use an explicit display map."
                                    ),
                                }
                            )

    # v3.2.1 TSV-aware & AST visual semantic forensics
    from .visual_forensics_v321 import audit_script_v321_semantics

    seen_v321 = {(f.get("rule_code"), f.get("file"), int(f.get("line") or 0)) for f in findings}
    for vhit in audit_script_v321_semantics(
        src,
        tree,
        p,
        plot_strings,
        allowed_claim_scope=allowed_claim_scope,
        allow_bare_savefig=allow_bare_savefig,
    ):
        vkey = (vhit.get("rule_code"), vhit.get("file"), int(vhit.get("line") or 0))
        if vkey not in seen_v321:
            seen_v321.add(vkey)
            findings.append(vhit)

    passed = len(findings) == 0
    return {
        "path": p.name,
        "target_width_in": target_w,
        "fig_width_in": round(default_fig_w, 4),
        "scale_factor": round(target_w / max(0.5, default_fig_w), 4),
        "min_effective_font_pt": min_eff,
        "median_body_effective_font_pt": med_body_eff,
        "bold_ratio": bold_ratio,
        "verdict": "VISUAL-CLEAN" if passed else "VISUAL-REJECTED",
        "passed": passed,
        "findings": findings,
    }


def audit_r_plotting_script(path: str | Path, target_width_in: float = 9.2) -> dict[str, Any]:
    """Static source & CSV-aware audit for R (`ggplot2`) statistical graphics & typography hygiene.

    Detects:
      - `SMALL_N_NAKED_BAR`: `geom_col`/`geom_bar` on `N <= 30` cohorts without CI bars or individual points/lines
      - `NONZERO_BAR_BASELINE_TRAP`: `geom_col`/`geom_bar` paired with positive lower `ylim`/`limits` (`lo > 0`)
      - `DOMINANT_CLASS_CRUSH`: dominant `>50%` crushing `<5%` minor class on linear bar plot without free facet/split
      - `DUAL_Y_AXIS_TRAP`: `sec_axis(` / `sec.axis`
      - `FOREST_MISSING_CI`: Odds Ratio / Hazard Ratio / Forest plot missing CI geoms
      - `PROJECTED_FONT_FLOOR`: tiny `base_size < 7.0` or `geom_text`/`annotate` `size < 2.45`
      - `INTERNAL_AUDIT_VOCABULARY_IN_PLOT`: internal QA tokens in plotted labels
    """
    p = Path(path)
    target_w = float(target_width_in)
    findings: list[dict[str, Any]] = []
    if not p.is_file():
        findings.append({
            "rule_code": "SCRIPT_NOT_FOUND",
            "severity": "CRITICAL",
            "line": 0,
            "file": p.name,
            "detail": f"R plotting script not found: {p.name}",
        })
        return {
            "path": p.name,
            "target_width_in": target_w,
            "fig_width_in": target_w,
            "scale_factor": 1.0,
            "min_effective_font_pt": None,
            "median_body_effective_font_pt": None,
            "bold_ratio": None,
            "verdict": "VISUAL-REJECTED",
            "passed": False,
            "findings": findings,
        }

    src = p.read_text(encoding="utf-8", errors="replace")
    lines = src.splitlines()
    csv_stats = _inspect_referenced_csv_stats(src, p.parent)

    has_bar = bool(re.search(r"\bgeom_(?:col|bar)\s*\(", src))
    bar_line = next((i + 1 for i, ln in enumerate(lines) if re.search(r"\bgeom_(?:col|bar)\s*\(", ln)), 1)
    has_ci_geom = bool(
        re.search(r"\bgeom_(?:errorbar|errorbarh|linerange|pointrange|segment|crossbar)\s*\(", src)
    )
    has_points_or_lines = bool(
        re.search(r"\bgeom_(?:point|jitter|line|boxplot|violin|dotplot)\s*\(", src)
    )
    has_log_y = bool(re.search(r"\bscale_y_log10\s*\(|\bcoord_trans\([^)]*y\s*=\s*[\"']log", src))
    has_free_split = bool(
        re.search(r"scales\s*=\s*[\"']free(?:_y|_x)?[\"']|patchwork|plot_grid|grid\.arrange|ggdraw", src)
    )

    # Extract inline c(...) numeric vectors (ignoring c(0, ...) limits calls)
    inline_vecs: list[list[float]] = []
    for m_vec in re.finditer(r"(?<!limits\s=\s)(?<!ylim\s=\s)\bc\(([-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)+)\)", src):
        # Skip coordinate limit/expand/margin lines
        line_start = src.rfind("\n", 0, m_vec.start()) + 1
        line_txt = src[line_start:src.find("\n", m_vec.end()) if "\n" in src[m_vec.end():] else len(src)]
        if any(skip in line_txt for skip in ("ylim", "xlim", "limits", "expand", "breaks", "margin", "widths", "heights")):
            continue
        nums: list[float] = []
        for s_num in m_vec.group(1).split(","):
            try:
                nums.append(float(s_num.strip()))
            except ValueError:
                pass
        if nums:
            inline_vecs.append(nums)

    if has_bar:
        # 1. Small-N naked bar check
        if not has_ci_geom and not has_points_or_lines:
            csv_small = (csv_stats["min_rows"] is not None) and (1 < csv_stats["min_rows"] <= 30)
            has_cohort_cue = bool(
                re.search(r"\b(paired|cohort|patient|mouse|mice|subject|n\s*=\s*\d+|pre|post|responder|arm)\b", src, re.I)
            )
            inline_small = any(2 <= len(v) <= 30 for v in inline_vecs)
            if csv_small or (has_cohort_cue and (inline_small or not csv_stats["files"])) or inline_small:
                findings.append({
                    "rule_code": "SMALL_N_NAKED_BAR",
                    "severity": "HIGH",
                    "line": bar_line,
                    "file": p.name,
                    "detail": "Naked geom_col/geom_bar on small-N/paired cohort (N <= 30) without CI bars or individual points/lines",
                })

        # 2. Non-zero truncated baseline on bar plot
        for lim_pat in (
            r"\bcoord_cartesian\([^)]*?\bylim\s*=\s*c\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)",
            r"\bylim\s*\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)",
            r"\bscale_y_continuous\([^)]*?\blimits\s*=\s*c\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)",
        ):
            m_lim = re.search(lim_pat, src, re.DOTALL)
            if m_lim and not has_log_y:
                lo_v = float(m_lim.group(1))
                hi_v = float(m_lim.group(2))
                if lo_v > 0.0 and hi_v > lo_v:
                    ln_num = src[: m_lim.start()].count("\n") + 1
                    findings.append({
                        "rule_code": "NONZERO_BAR_BASELINE_TRAP",
                        "severity": "HIGH",
                        "line": ln_num,
                        "file": p.name,
                        "detail": f"geom_col/geom_bar paired with truncated positive baseline ylim=({lo_v}, {hi_v}); start at 0 or switch to dot/point-interval plot",
                    })
                    break

        # 3. Dominant class >50% crushing minor <5% (evaluated per homogeneous vector/column, never cross-unit)
        if not has_log_y and not has_free_split:
            r_crush_hit: tuple[float, float] | None = None
            for vec in inline_vecs:
                if all(v >= 0 for v in vec):
                    is_cr, mx_v, mn_v = _is_homogeneous_crush(vec)
                    if is_cr:
                        r_crush_hit = (mx_v, mn_v)
                        break
            if r_crush_hit is None:
                col_series = csv_stats.get("col_pos_vals") or []
                is_single_r_csv = len(csv_stats["files"]) == 1 and len(col_series) == 1
                for _f_rel, col_nm, c_vals in col_series:
                    if not (
                        is_single_r_csv
                        or re.search(rf"(?<![A-Za-z0-9_]){re.escape(col_nm)}(?![A-Za-z0-9_])", src)
                    ):
                        continue
                    is_cr, mx_v, mn_v = _is_homogeneous_crush(c_vals)
                    if is_cr:
                        r_crush_hit = (mx_v, mn_v)
                        break
            if r_crush_hit is not None:
                mx_v, mn_v = r_crush_hit
                findings.append({
                    "rule_code": "DOMINANT_CLASS_CRUSH",
                    "severity": "HIGH",
                    "line": bar_line,
                    "file": p.name,
                    "detail": f"Dominant class ({mx_v:g}) crushes minor class ({mn_v:g}) on linear single bar scale; use facet_wrap(..., scales='free_y') or inset",
                })

    # 4. Dual y-axis trap
    m_sec = re.search(r"\bsec(?:_|\.)axis\s*(?:\(|=)", src)
    if m_sec:
        ln_num = src[: m_sec.start()].count("\n") + 1
        findings.append({
            "rule_code": "DUAL_Y_AXIS_TRAP",
            "severity": "HIGH",
            "line": ln_num,
            "file": p.name,
            "detail": "Dual y-axis (sec.axis/sec_axis) distorts visual trends; split into vertically stacked facets",
        })

    # 5. Forest / OR / HR plot missing CI bars
    m_for = re.search(r"(?:odds\s+ratio|hazard\s+ratio|forest|geom_vline\([^)]*xintercept\s*=\s*1\b|\bOR\b|\bHR\b)", src, re.I)
    if m_for and not has_ci_geom and not has_bar:
        ln_num = src[: m_for.start()].count("\n") + 1
        findings.append({
            "rule_code": "FOREST_MISSING_CI",
            "severity": "HIGH",
            "line": ln_num,
            "file": p.name,
            "detail": "OR/HR forest plot lacks CI geoms (geom_errorbarh / geom_segment / geom_pointrange)",
        })

    # 6. Typography floor in R script
    observed_pts: list[float] = []
    for m_base in re.finditer(r"\bbase_size\s*=\s*(\d+(?:\.\d+)?)", src):
        sz = float(m_base.group(1))
        observed_pts.append(sz)
        if sz < 7.0:
            ln_num = src[: m_base.start()].count("\n") + 1
            findings.append({
                "rule_code": "PROJECTED_FONT_FLOOR",
                "severity": "HIGH" if sz >= 5.5 else "CRITICAL",
                "line": ln_num,
                "file": p.name,
                "detail": f"R theme base_size={sz:.2f} pt < 7.0 pt floor",
            })
    for m_txt in re.finditer(r"\b(?:geom_text|geom_text_repel|annotate)\([^)]*?\bsize\s*=\s*(\d+(?:\.\d+)?)", src):
        mm_sz = float(m_txt.group(1))
        pt_eq = mm_sz * 2.845
        observed_pts.append(pt_eq)
        if mm_sz < 2.45:
            ln_num = src[: m_txt.start()].count("\n") + 1
            findings.append({
                "rule_code": "PROJECTED_FONT_FLOOR",
                "severity": "HIGH",
                "line": ln_num,
                "file": p.name,
                "detail": f"R text size={mm_sz:.2f} (~{pt_eq:.2f} pt) < 7.0 pt floor",
            })

    # 7. Internal audit vocabulary & species check on quoted strings
    plot_strings: list[tuple[int, str]] = []
    for idx, ln in enumerate(lines, start=1):
        for m_q in re.finditer(r'(["\'])((?:\\.|(?!\1).)*)\1', ln):
            val = m_q.group(2)
            if "/" not in val and not val.endswith((".csv", ".tsv", ".R", ".svg", ".png", ".pdf")):
                plot_strings.append((idx, val))
    for s_ln, s_val in plot_strings:
        for tok_name, pat in _INTERNAL_AUDIT_PATTERNS:
            if pat.search(s_val):
                findings.append({
                    "rule_code": "INTERNAL_AUDIT_VOCABULARY_IN_PLOT",
                    "severity": "HIGH",
                    "line": s_ln,
                    "file": p.name,
                    "detail": f"Internal audit token {tok_name!r} leaked into R plot string",
                })
                break

    # 8. P9 statistical plotting honesty gates in R
    hardcoded_r_lines: set[int] = set()
    _r_stat_assign_re = re.compile(
        r"\b(hrs|ors|aucs|aurocs|pvals|p_vals|fdrs|padj|qvals|nes|stat_vals|t_vals|z_vals|"
        r"logfcs|log2fcs|betas|rhos|corrs|effs|ci_low|ci_high)\s*(?:<-|=)\s*c\(\s*"
        r"([-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)+)\s*\)",
        re.IGNORECASE | re.DOTALL,
    )
    for m_sa in _r_stat_assign_re.finditer(src):
        ln_num = src[: m_sa.start()].count("\n") + 1
        end_ln = src[: m_sa.end()].count("\n") + 1
        if _has_comment_tag(lines, ln_num, end_ln, "# SIMULATION_ONLY:"):
            continue
        nums: list[float] = []
        for tok in m_sa.group(2).split(","):
            try:
                nums.append(float(tok.strip()))
            except ValueError:
                pass
        if _is_hardcoded_stat_float_array(nums, is_stat_var=True):
            hardcoded_r_lines.add(ln_num)
            findings.append({
                "rule_code": "HARDCODED_PLOT_STAT_ARRAY",
                "severity": "CRITICAL",
                "line": ln_num,
                "file": p.name,
                "detail": f"Hardcoded statistical float array assigned to '{m_sa.group(1)}' in R script without '# SIMULATION_ONLY:'",
            })

    _r_inline_vec_re = re.compile(
        r"(?:([A-Za-z_][A-Za-z0-9_.]*)\s*=\s*)?\bc\(\s*([-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)+)\s*\)"
    )
    _r_stat_col_names = _STAT_VAR_NAMES | {
        "hr", "or", "auc", "auroc", "pval", "p_val", "fdr", "qval", "stat",
        "t_val", "z_val", "logfc", "log2fc", "beta", "rho", "corr", "eff",
    }
    for m_iv in _r_inline_vec_re.finditer(src):
        ln_num = src[: m_iv.start()].count("\n") + 1
        if ln_num in hardcoded_r_lines:
            continue
        end_ln = src[: m_iv.end()].count("\n") + 1
        if _has_comment_tag(lines, ln_num, end_ln, "# SIMULATION_ONLY:"):
            continue
        key_name = (m_iv.group(1) or "").strip().lower()
        line_txt = lines[ln_num - 1] if 1 <= ln_num <= len(lines) else ""
        if key_name in _EXCLUDED_ARRAY_NAMES or any(
            skip in key_name for skip in ("ylim", "xlim", "limit", "expand", "break", "tick", "margin", "width", "height", "ratio", "quantile", "prob", "color", "colour", "fill", "rgb", "rgba")
        ):
            continue
        if any(skip in line_txt.lower() for skip in ("ylim", "xlim", "limits", "expand", "breaks", "margin", "widths", "heights", "width_ratios", "height_ratios", "rgb(", "rgba(")):
            continue
        is_stat_k = key_name in _r_stat_col_names or any(key_name.endswith("_" + s) for s in _r_stat_col_names)
        in_data_ctx = bool(
            re.search(r"\b(?:data\.frame|tibble|geom_col|geom_bar|geom_point|geom_errorbar|geom_errorbarh|geom_boxplot)\b", line_txt)
        )
        if not (is_stat_k or in_data_ctx):
            continue
        nums_iv: list[float] = []
        for tok in m_iv.group(2).split(","):
            try:
                nums_iv.append(float(tok.strip()))
            except ValueError:
                pass
        if _is_hardcoded_stat_float_array(nums_iv, is_stat_var=is_stat_k):
            hardcoded_r_lines.add(ln_num)
            findings.append({
                "rule_code": "HARDCODED_PLOT_STAT_ARRAY",
                "severity": "CRITICAL",
                "line": ln_num,
                "file": p.name,
                "detail": "Hardcoded float data vector in R plot/table call without '# SIMULATION_ONLY:'",
            })

    _r_pval_cmp_re = re.compile(
        r"(?:[A-Za-z0-9_$.]*\b(?:p|pval|p_val|pvalue|p_value|fdr|bh_fdr|padj|p_adj|adj_p|q|qval|q_val|perm_p|mwu_p)\b"
        r"|[A-Za-z0-9_$.]+[._](?:pval|p_val|pvalue|fdr|padj|qval))\s*<=?\s*(0\.\d+)"
        r"|(0\.\d+)\s*>=?\s*(?:[A-Za-z0-9_$.]*\b(?:p|pval|p_val|pvalue|p_value|fdr|bh_fdr|padj|p_adj|adj_p|q|qval|q_val|perm_p|mwu_p)\b"
        r"|[A-Za-z0-9_$.]+[._](?:pval|p_val|pvalue|fdr|padj|qval))",
        re.IGNORECASE,
    )
    for idx_r, raw_ln in enumerate(lines, start=1):
        if _has_comment_tag(lines, idx_r, idx_r, "# EXPLORATORY_TREND_THRESHOLD_DECLARED:"):
            continue
        code_ln = raw_ln.split("#", 1)[0]
        if not code_ln.strip():
            continue
        for m_pc in _r_pval_cmp_re.finditer(code_ln):
            val_s = m_pc.group(1) or m_pc.group(2)
            if not val_s:
                continue
            try:
                cutoff = float(val_s)
            except ValueError:
                continue
            if 0.0500001 < cutoff <= 0.25:
                findings.append({
                    "rule_code": "RELAXED_PVAL_SIGNIFICANCE_COLORING",
                    "severity": "CRITICAL",
                    "line": idx_r,
                    "file": p.name,
                    "detail": (
                        f"Relaxed R significance threshold (cutoff={cutoff:g} > 0.05) used without "
                        f"'# EXPLORATORY_TREND_THRESHOLD_DECLARED:'"
                    ),
                })
                break

    if len(re.findall(r"\bggplot\s*\(", src)) > 1:
        r_blocks_with_offsets: list[tuple[int, str]] = []
        for m_blk in re.finditer(r"\bggplot\s*\(", src):
            start_pos = m_blk.start()
            r_blocks_with_offsets.append((start_pos, ""))
        r_blocks: list[tuple[int, str]] = []
        for b_i, (b_start, _) in enumerate(r_blocks_with_offsets):
            b_end = r_blocks_with_offsets[b_i + 1][0] if b_i + 1 < len(r_blocks_with_offsets) else len(src)
            r_blocks.append((b_start, src[b_start:b_end]))
    else:
        r_blocks = [(0, src)]

    for blk_offset, blk_src in r_blocks:
        for call_start, _, bx_body in _find_r_call_bodies(blk_src, r"\bgeom_boxplot\s*\("):
            if re.search(
                r"(?:outlier\.shape\s*=\s*(?:NA|NULL)|outlier\.size\s*=\s*0\b|outliers\s*=\s*FALSE\b)",
                bx_body,
            ) and not re.search(r"\bgeom_(?:jitter|point|beeswarm|sina|quasirandom)\s*\(", blk_src):
                ln_num = src[: blk_offset + call_start].count("\n") + 1
                findings.append({
                    "rule_code": "SILENT_BOXPLOT_FLIER_CLIPPING",
                    "severity": "CRITICAL",
                    "line": ln_num,
                    "file": p.name,
                    "detail": "R geom_boxplot hides outliers (outlier.shape = NA) without overlaid geom_jitter/geom_point/geom_beeswarm/geom_sina",
                })
                break

        # Mixed incompatible stat axis in R block (using balanced quote/paren scanner)
        r_label_groups: list[list[tuple[int, str]]] = []
        for call_start, _, body in _find_r_call_bodies(blk_src, r"\bscale_[xy]_[A-Za-z0-9_]+\s*\("):
            base_ln = src[: blk_offset + call_start].count("\n") + 1
            for _, _, vec_body in _find_r_call_bodies(body, r"\blabels\s*=\s*c\s*\("):
                grp_s = [(base_ln, m_q.group(2)) for m_q in re.finditer(r'(["\'])((?:\\.|(?!\1).)*)\1', vec_body)]
                if grp_s:
                    r_label_groups.append(grp_s)
        for call_start, _, body in _find_r_call_bodies(blk_src, r"\b(?:xlab|ylab)\s*\("):
            base_ln = src[: blk_offset + call_start].count("\n") + 1
            for m_q in re.finditer(r'(["\'])((?:\\.|(?!\1).)*)\1', body):
                r_label_groups.append([(base_ln, m_q.group(2))])
        for call_start, _, body in _find_r_call_bodies(blk_src, r"\blabs\s*\("):
            base_ln = src[: blk_offset + call_start].count("\n") + 1
            for axis_k in ("x", "y", "title"):
                m_kv = re.search(rf"\b{axis_k}\s*=\s*([\"'])((?:\\.|(?!\1).)*)\1", body)
                if m_kv:
                    r_label_groups.append([(base_ln, m_kv.group(2))])
        data_lbl_grp: list[tuple[int, str]] = []
        for call_start, _, body in _find_r_call_bodies(blk_src, r"\b(?:geom_text|geom_text_repel|geom_label|annotate)\s*\("):
            base_ln = src[: blk_offset + call_start].count("\n") + 1
            for m_q in re.finditer(r'(["\'])((?:\\.|(?!\1).)*)\1', body):
                if m_q.group(2) not in ("text", "label"):
                    data_lbl_grp.append((base_ln, m_q.group(2)))
        if data_lbl_grp:
            r_label_groups.append(data_lbl_grp)

        for grp in r_label_groups:
            fams = _detect_stat_metric_families(grp)
            if len(fams) >= 2:
                findings.append({
                    "rule_code": "MIXED_INCOMPATIBLE_STAT_AXIS",
                    "severity": "CRITICAL",
                    "line": min(fams.values()),
                    "file": p.name,
                    "detail": f"Incompatible statistical metric families {sorted(fams.keys())} mixed on same R plot axis",
                })
                break
            if "# MIXED_METRIC_AXIS_VERIFIED:" not in src:
                from .visual_forensics_v321 import detect_mixed_metric_axis_label

                r_mixed_hit = False
                for t_ln, t_s in grp:
                    mp = detect_mixed_metric_axis_label(t_s)
                    if mp is not None:
                        findings.append({
                            "rule_code": "MIXED_METRIC_ON_SAME_AXIS",
                            "severity": "CRITICAL",
                            "line": t_ln,
                            "file": p.name,
                            "metrics": list(mp),
                            "detail": f"R axis label {t_s!r} mixes distinct effect-size/statistical metrics {list(mp)} on one axis",
                        })
                        r_mixed_hit = True
                        break
                if r_mixed_hit:
                    break

        # P10 R: NEGATIVE_PROBABILITY_SURVIVAL_AXIS
        blk_is_prob_surv = bool(_P10_PROB_SURV_RE.search(blk_src)) and not bool(
            _P10_SIGNED_METRIC_RE.search(blk_src)
        )
        if blk_is_prob_surv:
            for lim_pat in (
                r"\bcoord_cartesian\([^)]*?\bylim\s*=\s*c\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)",
                r"\bylim\s*\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)",
                r"\bscale_y_continuous\([^)]*?\blimits\s*=\s*c\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)",
            ):
                m_nlim = re.search(lim_pat, blk_src, re.DOTALL)
                if m_nlim:
                    lo_v = float(m_nlim.group(1))
                    hi_v = float(m_nlim.group(2))
                    if lo_v < -0.01:
                        ln_num = src[: blk_offset + m_nlim.start()].count("\n") + 1
                        findings.append({
                            "rule_code": "NEGATIVE_PROBABILITY_SURVIVAL_AXIS",
                            "severity": "CRITICAL",
                            "line": ln_num,
                            "file": p.name,
                            "detail": f"R survival/probability plot sets negative lower y-limit ylim=({lo_v}, {hi_v})",
                        })
                        break

        # P10 R: STRIDED_CATEGORY_LABEL_OMISSION
        for call_start, _, disc_body in _find_r_call_bodies(
            blk_src, r"\b(?:scale_[xy]_discrete|axis)\s*\("
        ):
            ln_num = src[: blk_offset + call_start].count("\n") + 1
            has_strided_seq = any(
                re.search(r"\bby\s*=\s*[2-9]\d*\b", seq_body)
                for _, _, seq_body in _find_r_call_bodies(disc_body, r"\bseq\s*\(")
            )
            if has_strided_seq or re.search(
                r"\bc\(\s*TRUE\s*,\s*FALSE\s*\)|%%\s*[2-9]\b", disc_body
            ):
                findings.append({
                    "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                    "severity": "CRITICAL",
                    "line": ln_num,
                    "file": p.name,
                    "detail": "R discrete scale/axis strides or drops categorical tick labels via seq(..., by >= 2) or modulo thinning",
                })
                break
            for _, _, vec_body in _find_r_call_bodies(disc_body, r"\blabels\s*=\s*c\s*\("):
                lbls_r = [m_q.group(2) for m_q in re.finditer(r'(["\'])((?:\\.|(?!\1).)*)\1', vec_body)]
                if len(lbls_r) >= 4:
                    nonempty_r = [s for s in lbls_r if s.strip()]
                    empty_r = len(lbls_r) - len(nonempty_r)
                    if empty_r >= 2 and len(nonempty_r) >= 2 and len(nonempty_r) < 0.75 * len(lbls_r):
                        findings.append({
                            "rule_code": "STRIDED_CATEGORY_LABEL_OMISSION",
                            "severity": "CRITICAL",
                            "line": ln_num,
                            "file": p.name,
                            "detail": f"R discrete scale labels omit {empty_r}/{len(lbls_r)} category labels",
                        })
                        break

    # 9. P10 R rules: RASTER_PLOT_BYPASS, ZERO_ROUNDED_PVALUE_TEXT, INTERNAL_JOBID_OR_SCRIPT_LEAK
    r_raster_vars: dict[str, str] = {}
    for m_rv in re.finditer(
        r"\b([A-Za-z_][A-Za-z0-9_.]*)\s*(?:<-|=)\s*(?:png::|jpeg::|magick::)?(?:readPNG|readJPEG|image_read)\s*\(([^)]*)\)",
        src,
    ):
        vname, varg = m_rv.group(1), m_rv.group(2)
        ln_rv = src[: m_rv.start()].count("\n") + 1
        if not _has_comment_tag(lines, ln_rv, ln_rv, "# MICROSCOPY_IMAGE_VERIFIED:") and not _P10_MICROSCOPY_CUE_RE.search(
            f"{vname} {varg}"
        ):
            r_raster_vars[vname] = varg

    for call_start, _, r_body in _find_r_call_bodies(
        src, r"\b(?:grid::)?(?:rasterGrob|annotation_raster|(?:cowplot::)?draw_image)\s*\("
    ):
        ln_num = src[:call_start].count("\n") + 1
        if _has_comment_tag(lines, ln_num, ln_num, "# MICROSCOPY_IMAGE_VERIFIED:"):
            continue
        uses_inline_img = bool(re.search(r"\b(?:readPNG|readJPEG|image_read)\s*\(|\.(?:png|jpe?g)\b", r_body, re.I))
        uses_var_img = any(re.search(rf"\b{re.escape(vn)}\b", r_body) for vn in r_raster_vars)
        if (uses_inline_img or uses_var_img) and not _P10_MICROSCOPY_CUE_RE.search(r_body):
            findings.append({
                "rule_code": "RASTER_PLOT_BYPASS",
                "severity": "CRITICAL",
                "line": ln_num,
                "file": p.name,
                "detail": "R rasterGrob/annotation_raster/draw_image embeds raster image without microscopy cue or '# MICROSCOPY_IMAGE_VERIFIED:'",
            })

    r_zero_p_lines: set[int] = set()
    for s_ln, s_val in plot_strings:
        m_zp = _P10_ZERO_ROUNDED_PVAL_RE.search(s_val)
        if m_zp and s_ln not in r_zero_p_lines:
            r_zero_p_lines.add(s_ln)
            findings.append({
                "rule_code": "ZERO_ROUNDED_PVALUE_TEXT",
                "severity": "CRITICAL",
                "line": s_ln,
                "file": p.name,
                "detail": f"Literal zero-rounded p-value {m_zp.group(0)!r} in R plot string",
            })
        m_job = _P10_INTERNAL_JOBID_LEAK_RE.search(s_val)
        if m_job:
            findings.append({
                "rule_code": "INTERNAL_JOBID_OR_SCRIPT_LEAK",
                "severity": "HIGH",
                "line": s_ln,
                "file": p.name,
                "detail": f"Internal job ID or script/QA tag {m_job.group(0)!r} leaked into R plot string",
            })

    for idx_r, raw_ln in enumerate(lines, start=1):
        if idx_r in r_zero_p_lines:
            continue
        code_ln = raw_ln.split("#", 1)[0]
        if (
            _P10_PVAL_FMT_STR_RE.search(code_ln)
            or (
                re.search(r"(?i)\b(?:p|pval|fdr|padj|q)\s*=\s*", code_ln)
                and re.search(r"\bround\s*\([^)]*,\s*[123]\s*\)", code_ln)
            )
        ) and not _has_floor_guard_nearby(lines, idx_r, idx_r):
            r_zero_p_lines.add(idx_r)
            findings.append({
                "rule_code": "ZERO_ROUNDED_PVALUE_TEXT",
                "severity": "CRITICAL",
                "line": idx_r,
                "file": p.name,
                "detail": "R fixed-decimal p-value formatting (sprintf %.2f / round) lacks a '< 0.001' / format.pval floor guard",
            })

    # R script bold_ratio extraction from element_text / geom_text face/fontface attributes
    r_bold_count = 0
    r_regular_count = 0
    r_first_bold_ln = 1
    for m_rf in re.finditer(r"""\b(?:font)?face\s*=\s*["'](bold|bold\.italic|plain|italic|regular)["']""", src, re.I):
        fv = m_rf.group(1).lower()
        if fv.startswith("bold"):
            if r_bold_count == 0:
                r_first_bold_ln = src[: m_rf.start()].count("\n") + 1
            r_bold_count += 1
        else:
            r_regular_count += 1
    r_bold_ratio: float | None = None
    if (r_bold_count + r_regular_count) > 0:
        r_bold_ratio = round(r_bold_count / float(r_bold_count + r_regular_count), 4)
        if r_bold_count >= 3 and r_bold_ratio > 0.75:
            findings.append({
                "rule_code": "BOLD_OVERLOAD",
                "severity": "HIGH",
                "line": r_first_bold_ln,
                "file": p.name,
                "detail": f"R script selective bold hierarchy violated: bold_ratio={r_bold_ratio:.2f} > 0.75 ({r_bold_count}/{r_bold_count + r_regular_count})",
            })

    passed = len(findings) == 0
    return {
        "path": p.name,
        "target_width_in": target_w,
        "fig_width_in": target_w,
        "scale_factor": 1.0,
        "min_effective_font_pt": round(min(observed_pts), 3) if observed_pts else None,
        "median_body_effective_font_pt": None,
        "bold_ratio": r_bold_ratio,
        "verdict": "VISUAL-CLEAN" if passed else "VISUAL-REJECTED",
        "passed": passed,
        "findings": findings,
    }


def _bbox_tuple(bbox: Any) -> tuple[float, float, float, float]:
    return (float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1))


def _bbox_valid(b: tuple[float, float, float, float]) -> bool:
    return (b[2] - b[0]) > 0.5 and (b[3] - b[1]) > 0.5


def _boxes_collide(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    pad_px: float = 0.0,
) -> bool:
    """Return True if two screen bboxes overlap or come within `< pad_px` on both axes."""
    ox = min(a[2], b[2]) - max(a[0], b[0])
    oy = min(a[3], b[3]) - max(a[1], b[1])
    return (ox > -pad_px) and (oy > -pad_px)


def _intersection_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ox = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    oy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ox * oy


def _box_area(b: tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _text_has_opaque_bg(t: Any) -> bool:
    """Return True if a Matplotlib Text artist has a visible opaque background bbox mask (alpha >= 0.7)."""
    bp = t.get_bbox_patch() if hasattr(t, "get_bbox_patch") else None
    if bp is None:
        return False
    if hasattr(bp, "get_visible") and not bp.get_visible():
        return False
    fc = bp.get_facecolor() if hasattr(bp, "get_facecolor") else None
    if fc is None or fc == "none":
        return False
    try:
        from matplotlib.colors import to_rgba  # noqa: PLC0415

        rgba = to_rgba(fc)
        if float(rgba[3]) < 0.7:
            return False
    except Exception:
        return False
    alpha = bp.get_alpha() if hasattr(bp, "get_alpha") else None
    if alpha is not None and float(alpha) < 0.7:
        return False
    return True


def _patch_full_display_bbox(patch: Any, renderer: Any) -> tuple[float, float, float, float] | None:
    """Compute exact display pixel bbox of a Patch, taking the outer union with its mutated boxstyle path."""
    boxes: list[tuple[float, float, float, float]] = []
    try:
        wb = _bbox_tuple(patch.get_window_extent(renderer))
        if all(np.isfinite(wb)):
            boxes.append(wb)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        pass
    try:
        ext = patch.get_path().transformed(patch.get_transform()).get_extents()
        pb = _bbox_tuple(ext)
        if all(np.isfinite(pb)):
            boxes.append(pb)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        pass
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    return (x0, y0, x1, y1)


def _clip_segment_to_bbox(
    p0: tuple[float, float],
    p1: tuple[float, float],
    bbox: tuple[float, float, float, float],
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Liang-Barsky clipping of line segment p0->p1 to axis-aligned bbox (x0, y0, x1, y1)."""
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - bbox[0]),
        (dx, bbox[2] - x0),
        (-dy, y0 - bbox[1]),
        (dy, bbox[3] - y0),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return ((x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy))


def _segment_intersects_bbox(
    p0: tuple[float, float],
    p1: tuple[float, float],
    bbox: tuple[float, float, float, float],
    pad_px: float = 0.5,
) -> bool:
    expanded = (bbox[0] - pad_px, bbox[1] - pad_px, bbox[2] + pad_px, bbox[3] + pad_px)
    return _clip_segment_to_bbox(p0, p1, expanded) is not None


def _line_display_points(line: Any, ax: Any) -> np.ndarray | None:
    """Convert a Matplotlib Line2D's vertices into display pixel coordinates."""
    try:
        xdata = line.get_xdata()
        ydata = line.get_ydata()
        try:
            xs = np.asarray(xdata, dtype=np.float64).ravel()
        except (TypeError, ValueError):
            xs = np.asarray(ax.convert_xunits(xdata), dtype=np.float64).ravel()
        try:
            ys = np.asarray(ydata, dtype=np.float64).ravel()
        except (TypeError, ValueError):
            ys = np.asarray(ax.convert_yunits(ydata), dtype=np.float64).ravel()
        n = min(len(xs), len(ys))
        if n < 2:
            return None
        pts = np.column_stack([xs[:n], ys[:n]])
        disp = line.get_transform().transform(pts)
        if not np.all(np.isfinite(disp)):
            return None
        return disp
    except Exception:
        return None


def _check_canvas_overflow_artists(
    fig: Any,
    renderer: Any,
    overflow_tol_px: float = 1.5,
) -> tuple[list[dict[str, Any]], float]:
    """Detect visible Text, Legend, and Colorbar artists extending outside figure canvas bounds."""
    fig_bb = _bbox_tuple(fig.bbox)
    fig_w_px = max(1e-6, fig_bb[2] - fig_bb[0])
    fig_h_px = max(1e-6, fig_bb[3] - fig_bb[1])
    union = [fig_bb[0], fig_bb[1], fig_bb[2], fig_bb[3]]
    hits: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    def _valid_finite_bb(bb: tuple[float, float, float, float]) -> bool:
        return (
            all(np.isfinite(bb))
            and (bb[2] - bb[0]) > 0.0
            and (bb[3] - bb[1]) > 0.0
        )

    def _inspect_bb(ax_idx: int | None, role_label: str, bb: tuple[float, float, float, float]) -> None:
        if not _valid_finite_bb(bb):
            return
        union[0] = min(union[0], bb[0])
        union[1] = min(union[1], bb[1])
        union[2] = max(union[2], bb[2])
        union[3] = max(union[3], bb[3])
        max_overflow = max(
            fig_bb[0] - bb[0],
            bb[2] - fig_bb[2],
            fig_bb[1] - bb[1],
            bb[3] - fig_bb[3],
        )
        if max_overflow > overflow_tol_px:
            hits.append(
                {
                    "rule_code": "TEXT_OR_LEGEND_OUTSIDE_CANVAS",
                    "severity": "CRITICAL",
                    "ax_index": ax_idx,
                    "artist": role_label,
                    "bbox_px": [round(v, 2) for v in bb],
                    "fig_bbox_px": [round(v, 2) for v in fig_bb],
                    "overflow_px": round(float(max_overflow), 2),
                    "detail": f"{role_label} extends {max_overflow:.1f} px outside figure canvas bounds",
                }
            )

    def _inspect_text(
        ax_idx: int | None,
        role_prefix: str,
        art: Any,
        clip_bb: tuple[float, float, float, float] | None = None,
    ) -> None:
        if art is None or id(art) in seen_ids:
            return
        seen_ids.add(id(art))
        if hasattr(art, "get_visible") and not art.get_visible():
            return
        txt = str(art.get_text() if hasattr(art, "get_text") else "").strip()
        if not txt:
            return
        try:
            bb = _bbox_tuple(art.get_window_extent(renderer))
        except Exception:
            return
        if not _valid_finite_bb(bb):
            return
        if clip_bb is not None and hasattr(art, "get_clip_on") and bool(art.get_clip_on()):
            bb = (
                max(bb[0], clip_bb[0]),
                max(bb[1], clip_bb[1]),
                min(bb[2], clip_bb[2]),
                min(bb[3], clip_bb[3]),
            )
            if not _valid_finite_bb(bb):
                return
        _inspect_bb(ax_idx, f"{role_prefix}:{txt[:24]!r}", bb)

    # Figure-level suptitle, free texts, and legends
    _inspect_text(None, "fig.suptitle", getattr(fig, "_suptitle", None))
    for idx, t in enumerate(getattr(fig, "texts", []) or []):
        _inspect_text(None, f"fig.text[{idx}]", t)
    for idx, leg in enumerate(getattr(fig, "legends", []) or []):
        if leg is not None and (not hasattr(leg, "get_visible") or leg.get_visible()):
            try:
                lbb = _bbox_tuple(leg.get_window_extent(renderer))
                _inspect_bb(None, f"fig.legend[{idx}]", lbb)
            except (AttributeError, TypeError, ValueError, RuntimeError):
                pass

    # Axes-level titles, axis labels, in-bounds tick labels, texts, legends, and colorbars
    for ax_idx, ax in enumerate(fig.get_axes()):
        if not ax.get_visible():
            continue
        is_cbar = getattr(ax, "_colorbar", None) is not None or ax.get_label() == "<colorbar>"
        if is_cbar:
            try:
                raw_cbb = ax.get_tightbbox(renderer) or ax.get_window_extent(renderer)
                if raw_cbb is not None:
                    _inspect_bb(ax_idx, f"colorbar[{ax_idx}]", _bbox_tuple(raw_cbb))
            except (AttributeError, TypeError, ValueError, RuntimeError):
                pass
            continue

        try:
            ax_bb = _bbox_tuple(ax.get_window_extent(renderer))
        except Exception:
            ax_bb = None

        _inspect_text(ax_idx, f"ax[{ax_idx}].title", getattr(ax, "title", None))
        _inspect_text(ax_idx, f"ax[{ax_idx}].left_title", getattr(ax, "_left_title", None))
        _inspect_text(ax_idx, f"ax[{ax_idx}].right_title", getattr(ax, "_right_title", None))

        if hasattr(ax, "xaxis") and ax.xaxis.get_visible():
            _inspect_text(ax_idx, f"ax[{ax_idx}].xlabel", getattr(ax.xaxis, "label", None))
            raw_xlim = ax.get_xlim()
            x_lo, x_hi = min(float(raw_xlim[0]), float(raw_xlim[1])), max(float(raw_xlim[0]), float(raw_xlim[1]))
            eps_x = 1e-6 * max(1.0, x_hi - x_lo)
            for tk_i, (loc_v, lbl) in enumerate(zip(ax.get_xticks(), ax.get_xticklabels())):
                try:
                    pv = float(loc_v)
                except (TypeError, ValueError):
                    continue
                if not np.isfinite(pv) or not (x_lo - eps_x <= pv <= x_hi + eps_x):
                    continue
                _inspect_text(ax_idx, f"ax[{ax_idx}].xtick[{tk_i}]", lbl)

        if hasattr(ax, "yaxis") and ax.yaxis.get_visible():
            _inspect_text(ax_idx, f"ax[{ax_idx}].ylabel", getattr(ax.yaxis, "label", None))
            raw_ylim = ax.get_ylim()
            y_lo, y_hi = min(float(raw_ylim[0]), float(raw_ylim[1])), max(float(raw_ylim[0]), float(raw_ylim[1]))
            eps_y = 1e-6 * max(1.0, y_hi - y_lo)
            for tk_i, (loc_v, lbl) in enumerate(zip(ax.get_yticks(), ax.get_yticklabels())):
                try:
                    pv = float(loc_v)
                except (TypeError, ValueError):
                    continue
                if not np.isfinite(pv) or not (y_lo - eps_y <= pv <= y_hi + eps_y):
                    continue
                _inspect_text(ax_idx, f"ax[{ax_idx}].ytick[{tk_i}]", lbl)

        for t_idx, t in enumerate(getattr(ax, "texts", []) or []):
            _inspect_text(ax_idx, f"ax[{ax_idx}].text[{t_idx}]", t, clip_bb=ax_bb)

        leg = ax.get_legend()
        if leg is not None and (not hasattr(leg, "get_visible") or leg.get_visible()):
            try:
                lbb = _bbox_tuple(leg.get_window_extent(renderer))
                _inspect_bb(ax_idx, f"ax[{ax_idx}].legend", lbb)
            except (AttributeError, TypeError, ValueError, RuntimeError):
                pass

    tight_w = max(1e-6, union[2] - union[0])
    tight_h = max(1e-6, union[3] - union[1])
    tight_aspect = tight_w / tight_h
    fig_aspect = fig_w_px / fig_h_px
    aspect_drift_pct = round(abs(tight_aspect - fig_aspect) / max(1e-6, fig_aspect) * 100.0, 3)
    return hits, aspect_drift_pct


def detect_leader_line_crossings(
    segments: Sequence[dict[str, Any]],
    *,
    endpoint_tol_px: float = 3.0,
) -> list[dict[str, Any]]:
    """v4.0.5: Pure-geometry check for strictly interior annotation/leader-line crossings within the same Axes.

    Ignores shared-origin fan-outs or meeting vertices within ``<= endpoint_tol_px`` at endpoints.
    """
    valid: list[tuple[int, str, tuple[float, float], tuple[float, float]]] = []
    for idx, seg in enumerate(segments or ()):
        if not isinstance(seg, dict):
            continue
        xy = seg.get("xy_px")
        xyt = seg.get("xytext_px")
        if not (isinstance(xy, (list, tuple)) and len(xy) == 2 and isinstance(xyt, (list, tuple)) and len(xyt) == 2):
            continue
        try:
            p0 = (float(xy[0]), float(xy[1]))
            p1 = (float(xyt[0]), float(xyt[1]))
        except (TypeError, ValueError):
            continue
        if not (all(math.isfinite(v) for v in (*p0, *p1))):
            continue
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1.0:
            continue
        ax_idx = int(seg.get("ax_index", 0) or 0)
        lbl = str(seg.get("label") or f"ann[{seg.get('artist_index', idx)}]").strip()
        if not lbl:
            lbl = f"ann[{seg.get('artist_index', idx)}]"
        valid.append((ax_idx, f"ax[{ax_idx}].{lbl}", p0, p1))

    tol = max(0.0, float(endpoint_tol_px))
    findings: list[dict[str, Any]] = []
    for i in range(len(valid)):
        ax1, n1, p1, p2 = valid[i]
        rx, ry = p2[0] - p1[0], p2[1] - p1[1]
        for j in range(i + 1, len(valid)):
            ax2, n2, q1, q2 = valid[j]
            if ax1 != ax2:
                continue
            # Ignore shared-origin fan-outs or meeting vertices within endpoint tolerance
            if (
                math.hypot(p1[0] - q1[0], p1[1] - q1[1]) <= tol
                or math.hypot(p1[0] - q2[0], p1[1] - q2[1]) <= tol
                or math.hypot(p2[0] - q1[0], p2[1] - q1[1]) <= tol
                or math.hypot(p2[0] - q2[0], p2[1] - q2[1]) <= tol
            ):
                continue
            sx, sy = q2[0] - q1[0], q2[1] - q1[1]
            denom = rx * sy - ry * sx
            if abs(denom) <= 1e-9:
                continue
            qpx, qpy = q1[0] - p1[0], q1[1] - p1[1]
            t = (qpx * sy - qpy * sx) / denom
            u = (qpx * ry - qpy * rx) / denom
            if not (0.0 < t < 1.0 and 0.0 < u < 1.0):
                continue
            ix = p1[0] + t * rx
            iy = p1[1] + t * ry
            if min(
                math.hypot(ix - p1[0], iy - p1[1]),
                math.hypot(ix - p2[0], iy - p2[1]),
                math.hypot(ix - q1[0], iy - q1[1]),
                math.hypot(ix - q2[0], iy - q2[1]),
            ) <= tol:
                continue
            findings.append(
                {
                    "rule_code": "LEADER_LINE_CROSSING_DETECTED",
                    "severity": "HIGH",
                    "evidence_tier": "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT",
                    "ax_index": ax1,
                    "line": 1,
                    "a": n1,
                    "b": n2,
                    "intersection_px": [round(ix, 2), round(iy, 2)],
                    "detail": (
                        f"Axes[{ax1}] annotation leader lines {n1} and {n2} cross strictly "
                        f"at display px ({ix:.1f}, {iy:.1f})."
                    ),
                }
            )
    return findings


def check_figure_collisions(fig: Any, min_pad_px: float = 2.0) -> dict[str, Any]:
    """Deterministically detect artist overlaps, reference-line/bracket strikes, and patch border clips.

    Draws the canvas (`fig.canvas.draw()`) and inspects `get_window_extent(renderer)` across:
      - `Text` & `Annotation` artists (`ax.texts`, `fig.texts`, `ax.title`, axes labels)
      - `Legend` boxes (`ax.get_legend()`, `fig.legends`)
      - `FancyBboxPatch` & `Rectangle` borders (text overflow, overlaps, and `PATCH_BORDER_CLIPPED`)
      - `Line2D` reference lines (`axvline`/`axhline`/spans) and horizontal significance brackets
      - `PathCollection` individual scatter dots (per-offset bounding boxes)
      - `BarContainer` individual bar rectangles
      - `LineCollection` segments (e.g., error bars)
      - `Colorbar` axes extents
      - Adjacent tick labels and `PolarAxes` title vs. angular tick labels
    """
    try:
        from matplotlib.collections import LineCollection, PathCollection  # noqa: PLC0415
        from matplotlib.container import BarContainer  # noqa: PLC0415
        from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: PLC0415
        from matplotlib.transforms import BlendedGenericTransform  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        raise ImportError("matplotlib is required for check_figure_collisions") from exc

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    base_pad = max(0.0, float(min_pad_px))
    dpi_scale = max(1.0, float(fig.dpi) / 100.0)
    pad = base_pad * dpi_scale
    fig_bb = _bbox_tuple(fig.bbox)
    collisions: list[dict[str, Any]] = []

    def _add(rule: str, kind_a: str, kind_b: str, detail: str, *, severity: str = "HIGH") -> None:
        collisions.append(
            {
                "rule_code": rule,
                "severity": severity,
                "artist_a": kind_a,
                "artist_b": kind_b,
                "detail": detail,
            }
        )

    free_texts: list[tuple[str, tuple[float, float, float, float], Any, bool]] = []
    all_titles_labels: list[tuple[str, tuple[float, float, float, float], Any]] = []
    legends: list[tuple[str, tuple[float, float, float, float], Any]] = []
    cards: list[tuple[str, tuple[float, float, float, float]]] = []
    colorbars: list[tuple[str, tuple[float, float, float, float], Any]] = []
    data_boxes: list[tuple[str, tuple[float, float, float, float], Any]] = []
    # (rule_code, line_label, p0, p1, owner_ax)
    ref_and_bracket_segs: list[tuple[str, str, tuple[float, float], tuple[float, float], Any]] = []

    # Figure-level texts, legends, and card patches
    for idx, t in enumerate(getattr(fig, "texts", []) or []):
        if t.get_visible() and str(t.get_text() or "").strip():
            bb = _bbox_tuple(t.get_window_extent(renderer))
            if _bbox_valid(bb):
                free_texts.append((f"fig.text[{idx}]:{t.get_text()[:24]!r}", bb, None, _text_has_opaque_bg(t)))

    for idx, leg in enumerate(getattr(fig, "legends", []) or []):
        if leg.get_visible():
            bb = _bbox_tuple(leg.get_window_extent(renderer))
            if _bbox_valid(bb):
                legends.append((f"fig.legend[{idx}]", bb, None))

    fig_bg_patch = getattr(fig, "patch", None)
    for idx, patch in enumerate(getattr(fig, "patches", []) or []):
        if patch is fig_bg_patch or not patch.get_visible():
            continue
        if isinstance(patch, (FancyBboxPatch, Rectangle)):
            bb = _patch_full_display_bbox(patch, renderer)
            if bb is not None and _bbox_valid(bb):
                if isinstance(patch, FancyBboxPatch):
                    cards.append((f"fig.card[{idx}]", bb))
                if (
                    bb[0] < fig_bb[0] - 1.0
                    or bb[2] > fig_bb[2] + 1.0
                    or bb[1] < fig_bb[1] - 1.0
                    or bb[3] > fig_bb[3] + 1.0
                ):
                    _add(
                        "PATCH_BORDER_CLIPPED",
                        f"fig.patch[{idx}]",
                        "fig.bbox",
                        f"Figure patch fig.patch[{idx}] extends outside figure canvas bounds",
                    )

    for ax_idx, ax in enumerate(fig.axes):
        if not ax.get_visible():
            continue
        is_cbar = getattr(ax, "_colorbar", None) is not None or ax.get_label() == "<colorbar>"
        if is_cbar:
            cbb = _bbox_tuple(ax.get_tightbbox(renderer) or ax.get_window_extent(renderer))
            if _bbox_valid(cbb):
                colorbars.append((f"colorbar[{ax_idx}]", cbb, ax))
            continue

        ax_bb = _bbox_tuple(ax.get_window_extent(renderer))
        ax_w = max(1.0, ax_bb[2] - ax_bb[0])
        ax_h = max(1.0, ax_bb[3] - ax_bb[1])

        # Titles & axis labels
        for t_role, t_art in (
            ("title", ax.title),
            ("left_title", getattr(ax, "_left_title", None)),
            ("right_title", getattr(ax, "_right_title", None)),
            ("xlabel", ax.xaxis.label),
            ("ylabel", ax.yaxis.label),
        ):
            if t_art is not None and t_art.get_visible() and str(t_art.get_text() or "").strip():
                bb = _bbox_tuple(t_art.get_window_extent(renderer))
                if _bbox_valid(bb):
                    all_titles_labels.append((f"ax[{ax_idx}].{t_role}:{t_art.get_text()[:24]!r}", bb, ax))

        # Annotation / free texts
        for t_idx, t in enumerate(ax.texts):
            if t.get_visible() and str(t.get_text() or "").strip():
                bb = _bbox_tuple(t.get_window_extent(renderer))
                if _bbox_valid(bb):
                    free_texts.append(
                        (f"ax[{ax_idx}].text[{t_idx}]:{t.get_text()[:24]!r}", bb, ax, _text_has_opaque_bg(t))
                    )

        # Legend
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            bb = _bbox_tuple(leg.get_window_extent(renderer))
            if _bbox_valid(bb):
                legends.append((f"ax[{ax_idx}].legend", bb, ax))

        # BarContainer individual bar rects (also collect ids to exclude from card/patch clip check)
        bar_rect_ids: set[int] = set()
        for c_idx, cont in enumerate(ax.containers):
            if isinstance(cont, BarContainer):
                for b_idx, rect in enumerate(cont.patches):
                    bar_rect_ids.add(id(rect))
                    if rect.get_visible():
                        bb = _bbox_tuple(rect.get_window_extent(renderer))
                        if _bbox_valid(bb):
                            data_boxes.append((f"ax[{ax_idx}].bar[{c_idx}:{b_idx}]", bb, ax))

        # Card / box patches (FancyBboxPatch & non-bar non-span Rectangle)
        ax_bg_patch = getattr(ax, "patch", None)
        for p_idx, patch in enumerate(ax.patches):
            if patch is ax_bg_patch or id(patch) in bar_rect_ids or not patch.get_visible():
                continue
            if not isinstance(patch, (FancyBboxPatch, Rectangle)):
                continue
            if isinstance(patch, Rectangle) and not isinstance(patch, FancyBboxPatch):
                # Exclude axhspan / axvspan blended-transform background bands
                if isinstance(patch.get_data_transform(), BlendedGenericTransform):
                    continue
            bb = _patch_full_display_bbox(patch, renderer)
            if bb is None or not _bbox_valid(bb):
                continue
            if isinstance(patch, FancyBboxPatch):
                cards.append((f"ax[{ax_idx}].card[{p_idx}]", bb))
            clipped_ax = bool(patch.get_clip_on()) and (
                bb[0] < ax_bb[0] - 1.0
                or bb[2] > ax_bb[2] + 1.0
                or bb[1] < ax_bb[1] - 1.0
                or bb[3] > ax_bb[3] + 1.0
            )
            clipped_fig = (
                bb[0] < fig_bb[0] - 1.0
                or bb[2] > fig_bb[2] + 1.0
                or bb[1] < fig_bb[1] - 1.0
                or bb[3] > fig_bb[3] + 1.0
            )
            if clipped_ax or clipped_fig:
                _add(
                    "PATCH_BORDER_CLIPPED",
                    f"ax[{ax_idx}].patch[{p_idx}]",
                    f"ax[{ax_idx}].bbox" if clipped_ax else "fig.bbox",
                    (
                        f"Patch border ax[{ax_idx}].patch[{p_idx}] (including boxstyle pad) "
                        f"is clipped outside {'axes' if clipped_ax else 'figure'} bounds"
                    ),
                )

        # Reference lines (axvline/axhline/spans), horizontal significance brackets & v3.6.2 leader lines
        leader_segs: list[tuple[str, tuple[float, float], tuple[float, float], Any, Any]] = []
        for l_idx, line in enumerate(getattr(ax, "lines", []) or []):
            if not line.get_visible():
                continue
            ls_str = str(line.get_linestyle() or "")
            if ls_str in ("None", "none", "", " "):
                continue
            disp = _line_display_points(line, ax)
            if disp is None or len(disp) < 2:
                continue
            is_blended = line.get_transform() is not ax.transData
            if is_blended:
                for k_seg in range(len(disp) - 1):
                    p0 = (float(disp[k_seg, 0]), float(disp[k_seg, 1]))
                    p1 = (float(disp[k_seg + 1, 0]), float(disp[k_seg + 1, 1]))
                    clipped = _clip_segment_to_bbox(p0, p1, ax_bb) if line.get_clip_on() else (p0, p1)
                    if clipped is not None:
                        seg_len = float(np.hypot(clipped[1][0] - clipped[0][0], clipped[1][1] - clipped[0][1]))
                        if seg_len >= 6.0:
                            ref_and_bracket_segs.append(
                                (
                                    "REF_LINE_TEXT_COLLISION",
                                    f"ax[{ax_idx}].refline[{l_idx}]",
                                    clipped[0],
                                    clipped[1],
                                    ax,
                                )
                            )
            elif len(disp) == 2:
                p0 = (float(disp[0, 0]), float(disp[0, 1]))
                p1 = (float(disp[1, 0]), float(disp[1, 1]))
                clipped = _clip_segment_to_bbox(p0, p1, ax_bb) if line.get_clip_on() else (p0, p1)
                if clipped is not None:
                    cx0, cy0 = clipped[0]
                    cx1, cy1 = clipped[1]
                    dx = abs(cx1 - cx0)
                    dy = abs(cy1 - cy0)
                    seg_len = float(np.hypot(cx1 - cx0, cy1 - cy0))
                    if dx <= 1.5 and dy >= 0.40 * ax_h:
                        ref_and_bracket_segs.append(
                            ("REF_LINE_TEXT_COLLISION", f"ax[{ax_idx}].refline[{l_idx}]", clipped[0], clipped[1], ax)
                        )
                    elif dy <= 1.5 and dx >= 0.85 * ax_w:
                        ref_and_bracket_segs.append(
                            ("REF_LINE_TEXT_COLLISION", f"ax[{ax_idx}].refline[{l_idx}]", clipped[0], clipped[1], ax)
                        )
                    elif dy <= 1.5 and dx >= 6.0:
                        ref_and_bracket_segs.append(
                            ("TEXT_BRACKET_COLLISION", f"ax[{ax_idx}].bracket[{l_idx}]", clipped[0], clipped[1], ax)
                        )
                    elif seg_len >= 8.0 and (dx > 1.5 and dy > 1.5):
                        # 2-point diagonal callout / leader line segment (e.g. Gas6-Axl -> label)
                        leader_segs.append((f"ax[{ax_idx}].leader[{l_idx}]", clipped[0], clipped[1], ax, None))
            elif len(disp) == 4:
                # Standard U-shaped 4-point significance bracket: [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]
                dx_left = abs(float(disp[1, 0] - disp[0, 0]))
                dx_right = abs(float(disp[3, 0] - disp[2, 0]))
                dy_top = abs(float(disp[2, 1] - disp[1, 1]))
                dx_top = abs(float(disp[2, 0] - disp[1, 0]))
                if dx_left <= 1.5 and dx_right <= 1.5 and dy_top <= 1.5 and dx_top >= 6.0:
                    p0 = (float(disp[1, 0]), float(disp[1, 1]))
                    p1 = (float(disp[2, 0]), float(disp[2, 1]))
                    clipped = _clip_segment_to_bbox(p0, p1, ax_bb) if line.get_clip_on() else (p0, p1)
                    if clipped is not None:
                        ref_and_bracket_segs.append(
                            ("TEXT_BRACKET_COLLISION", f"ax[{ax_idx}].bracket[{l_idx}]", clipped[0], clipped[1], ax)
                        )

        # Also collect Annotation arrow segments for leader-through-other-text detection
        for t_idx, t_art in enumerate(getattr(ax, "texts", []) or []):
            if not t_art.get_visible():
                continue
            ap = getattr(t_art, "arrow_patch", None)
            if ap is not None and ap.get_visible():
                try:
                    p_start = ax.transData.transform(t_art.xy) if getattr(t_art, "xycoords", "data") == "data" else None
                    tbb_own = _bbox_tuple(t_art.get_window_extent(renderer))
                    if p_start is not None and _bbox_valid(tbb_own):
                        p_end = (0.5 * (tbb_own[0] + tbb_own[2]), 0.5 * (tbb_own[1] + tbb_own[3]))
                        if float(np.hypot(p_end[0] - float(p_start[0]), p_end[1] - float(p_start[1]))) >= 8.0:
                            leader_segs.append((f"ax[{ax_idx}].arrow[{t_idx}]", (float(p_start[0]), float(p_start[1])), p_end, ax, tbb_own))
                except (AttributeError, TypeError, ValueError, IndexError, RuntimeError):
                    pass
        if leader_segs:
            for l_nm, lp0, lp1, l_ax, own_bb in leader_segs:
                for nt, bt, t_ax, has_opaque_bg in free_texts:
                    if t_ax is not l_ax:
                        continue
                    if own_bb is not None and bt == own_bb:
                        continue
                    # Skip the leader's own attached endpoint text (either endpoint within 8 px of text bbox)
                    def _pt_near_box(pt: tuple[float, float], b: tuple[float, float, float, float], margin: float = 8.0) -> bool:
                        return (b[0] - margin <= pt[0] <= b[2] + margin) and (b[1] - margin <= pt[1] <= b[3] + margin)
                    if _pt_near_box(lp0, bt) or _pt_near_box(lp1, bt):
                        continue
                    if _segment_intersects_bbox(lp0, lp1, bt, pad_px=0.0):
                        _add(
                            "LEADER_LINE_TEXT_COLLISION",
                            nt,
                            l_nm,
                            f"Leader/callout line {l_nm} cuts directly through unrelated Text bbox {nt}",
                            severity="HIGH",
                        )

        # PathCollection (scatter dots) & LineCollection (errorbars)
        for col_idx, col in enumerate(ax.collections):
            if not col.get_visible():
                continue
            if isinstance(col, PathCollection):
                offsets = col.get_offsets()
                if offsets is not None and len(offsets) > 0:
                    disp = col.get_offset_transform().transform(np.asarray(offsets, dtype=np.float64))
                    sizes = col.get_sizes()
                    if sizes is None or len(sizes) == 0:
                        radii = np.full(len(disp), 3.0)
                    else:
                        s_arr = np.asarray(sizes, dtype=np.float64)
                        r_arr = np.sqrt(np.maximum(s_arr, 1.0) / np.pi) * (float(fig.dpi) / 72.0)
                        radii = np.resize(r_arr, len(disp))
                    for d_idx, ((cx, cy), rr) in enumerate(zip(disp, radii)):
                        if np.isfinite(cx) and np.isfinite(cy):
                            bb = (float(cx - rr), float(cy - rr), float(cx + rr), float(cy + rr))
                            data_boxes.append((f"ax[{ax_idx}].dot[{col_idx}:{d_idx}]", bb, ax))
                else:
                    bb = _bbox_tuple(col.get_window_extent(renderer))
                    if _bbox_valid(bb):
                        data_boxes.append((f"ax[{ax_idx}].pathcol[{col_idx}]", bb, ax))
            elif isinstance(col, LineCollection):
                segs = col.get_segments()
                if segs:
                    tr = col.get_transform()
                    for s_idx, seg in enumerate(segs):
                        if len(seg) < 2:
                            continue
                        pts = tr.transform(np.asarray(seg, dtype=np.float64))
                        if not np.all(np.isfinite(pts)):
                            continue
                        x0, y0 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
                        x1, y1 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
                        bb = (x0 - 0.5, y0 - 0.5, x1 + 0.5, y1 + 0.5)
                        data_boxes.append((f"ax[{ax_idx}].errbar[{col_idx}:{s_idx}]", bb, ax))

        # Adjacent ticklabel overlaps + PolarAxes title vs theta ticklabels (skip hidden axis("off") auxiliary strips!)
        if getattr(ax, "axison", True):
            for axis_name, axis_obj in (("x", ax.xaxis), ("y", ax.yaxis)):
                if not axis_obj.get_visible():
                    continue
                ticks = [
                    (tk_i, _bbox_tuple(tk.get_window_extent(renderer)), str(tk.get_text() or ""))
                    for tk_i, tk in enumerate(axis_obj.get_ticklabels())
                    if tk.get_visible() and str(tk.get_text() or "").strip()
                ]
                ticks = [(i, b, txt) for i, b, txt in ticks if _bbox_valid(b)]
                for k in range(len(ticks) - 1):
                    i1, b1, t1 = ticks[k]
                    i2, b2, t2 = ticks[k + 1]
                    if _boxes_collide(b1, b2, pad_px=0.0):
                        _add(
                            "TICKLABEL_COLLISION",
                            f"ax[{ax_idx}].{axis_name}tick[{i1}]:{t1!r}",
                            f"ax[{ax_idx}].{axis_name}tick[{i2}]:{t2!r}",
                            f"Adjacent {axis_name}-tick labels {t1!r} and {t2!r} overlap",
                        )
                if ax.name == "polar" and axis_name == "x" and ax.title.get_visible() and str(ax.title.get_text() or "").strip():
                    tbb = _bbox_tuple(ax.title.get_window_extent(renderer))
                    if _bbox_valid(tbb):
                        for _, kb, ktxt in ticks:
                            if _boxes_collide(tbb, kb, pad_px=pad):
                                _add(
                                    "POLAR_TITLE_COLLISION",
                                    f"ax[{ax_idx}].polar_title:{ax.title.get_text()[:24]!r}",
                                    f"ax[{ax_idx}].theta_tick:{ktxt!r}",
                                    f"PolarAxes title collides with angular tick label {ktxt!r}",
                                )

    # Pairwise free Text vs Text
    for i in range(len(free_texts)):
        na, ba, _, _ = free_texts[i]
        for j in range(i + 1, len(free_texts)):
            nb, bb, _, _ = free_texts[j]
            if _boxes_collide(ba, bb, pad_px=pad):
                _add("TEXT_COLLISION", na, nb, f"Overlapping text labels: {na} vs {nb}")

    # Free Text vs Title/Axis labels
    for na, ba, _, _ in free_texts:
        for nb, bb, _ in all_titles_labels:
            if _boxes_collide(ba, bb, pad_px=pad):
                _add("TEXT_TITLE_COLLISION", na, nb, f"Text overlaps title/axis label: {na} vs {nb}")

    # Title vs Title/Axis labels across subplots
    for i in range(len(all_titles_labels)):
        na, ba, _ = all_titles_labels[i]
        for j in range(i + 1, len(all_titles_labels)):
            nb, bb, _ = all_titles_labels[j]
            if _boxes_collide(ba, bb, pad_px=0.0):
                _add("TITLE_LABEL_COLLISION", na, nb, f"Title/label collision: {na} vs {nb}")

    # Reference lines / significance brackets vs unmasked Text artists
    for seg_rule, seg_name, p0, p1, seg_ax in ref_and_bracket_segs:
        for nt, bt, t_ax, has_opaque_bg in free_texts:
            if has_opaque_bg:
                continue
            if t_ax is not None and t_ax is not seg_ax:
                continue
            if _segment_intersects_bbox(p0, p1, bt, pad_px=0.5):
                _add(
                    seg_rule,
                    nt,
                    seg_name,
                    (
                        f"Text {nt} is struck by {'reference line' if seg_rule == 'REF_LINE_TEXT_COLLISION' else 'significance bracket'} "
                        f"{seg_name} without opaque background mask"
                    ),
                )

    # Card patch containment (text overflow) + card vs card overlap
    for na, ba, _, _ in free_texts:
        area_t = max(1e-6, _box_area(ba))
        cx = 0.5 * (ba[0] + ba[2])
        cy = 0.5 * (ba[1] + ba[3])
        for nc, bc in cards:
            center_inside = (bc[0] <= cx <= bc[2]) and (bc[1] <= cy <= bc[3])
            inter = _intersection_area(ba, bc)
            if center_inside or (inter / area_t > 0.20):
                if ba[0] < bc[0] - 0.5 or ba[2] > bc[2] + 0.5 or ba[1] < bc[1] - 0.5 or ba[3] > bc[3] + 0.5:
                    _add(
                        "CARD_TEXT_OVERFLOW",
                        na,
                        nc,
                        f"Text {na} overflows enclosing FancyBboxPatch border {nc}",
                    )

    for i in range(len(cards)):
        na, ba = cards[i]
        for j in range(i + 1, len(cards)):
            nb, bb = cards[j]
            inter = _intersection_area(ba, bb)
            min_area = max(1e-6, min(_box_area(ba), _box_area(bb)))
            # Ignore deliberate nested card containers (>85% inside another card)
            if inter > 0 and (inter / min_area) < 0.85 and _boxes_collide(ba, bb, pad_px=0.0):
                _add("PATCH_COLLISION", na, nb, f"Overlapping FancyBboxPatch borders: {na} vs {nb}")

    # Legend vs Text, Titles, Colorbars, Data artists, other Legends
    for i in range(len(legends)):
        nl, bl, _ = legends[i]
        for j in range(i + 1, len(legends)):
            nl2, bl2, _ = legends[j]
            if _boxes_collide(bl, bl2, pad_px=pad):
                _add("LEGEND_COLLISION", nl, nl2, f"Legends overlap: {nl} vs {nl2}")
        for nt, bt, _, _ in free_texts:
            if _boxes_collide(bl, bt, pad_px=pad):
                _add("LEGEND_TEXT_COLLISION", nl, nt, f"Legend {nl} collides with {nt}")
        for na, ba, _ in all_titles_labels:
            if _boxes_collide(bl, ba, pad_px=pad):
                _add("LEGEND_TITLE_COLLISION", nl, na, f"Legend {nl} collides with {na}")
        for nc, bc, _ in colorbars:
            if _boxes_collide(bl, bc, pad_px=pad):
                _add("LEGEND_COLORBAR_COLLISION", nl, nc, f"Legend {nl} collides with {nc}")
        for nd, bd, _ in data_boxes:
            if _boxes_collide(bl, bd, pad_px=pad):
                _add("LEGEND_DATA_COLLISION", nl, nd, f"Legend {nl} overlaps plotted data artist {nd}")
                break

    # v3.3.0: Live LEGEND_DATA_CURVE_OCCLUSION (Line2D curves & individual PathCollection scatter points)
    for nl, bl, leg_ax in legends:
        if leg_ax is None:
            continue
        ax_hit_curve = False
        for l_idx, line in enumerate(getattr(leg_ax, "lines", []) or []):
            if not line.get_visible() or line.get_transform() is not leg_ax.transData:
                continue
            ls_s = str(line.get_linestyle() or "")
            if ls_s in ("None", "none", "", " "):
                continue
            disp = _line_display_points(line, leg_ax)
            if disp is None or len(disp) < 2:
                continue
            # Skip pure 2-point axis-spanning reference lines
            if len(disp) == 2:
                if abs(float(disp[0, 0] - disp[1, 0])) <= 1.5 or abs(float(disp[0, 1] - disp[1, 1])) <= 1.5:
                    continue
            for k_s in range(len(disp) - 1):
                p0 = (float(disp[k_s, 0]), float(disp[k_s, 1]))
                p1 = (float(disp[k_s + 1, 0]), float(disp[k_s + 1, 1]))
                if _segment_intersects_bbox(p0, p1, bl, pad_px=0.5):
                    _add(
                        "LEGEND_DATA_CURVE_OCCLUSION",
                        nl,
                        f"line[{l_idx}]",
                        f"Legend {nl} occludes plotted data curve line[{l_idx}]",
                        severity="CRITICAL",
                    )
                    ax_hit_curve = True
                    break
            if ax_hit_curve:
                break
        if not ax_hit_curve:
            for c_idx, col in enumerate(getattr(leg_ax, "collections", []) or []):
                if not col.get_visible() or not hasattr(col, "get_offsets"):
                    continue
                try:
                    offs = np.asarray(col.get_offsets(), dtype=float)
                except (AttributeError, TypeError, ValueError):
                    continue
                if offs.ndim != 2 or offs.shape[0] == 0 or offs.shape[1] < 2:
                    continue
                pts_d = col.get_offset_transform().transform(offs[:, :2])
                inside = (
                    (pts_d[:, 0] >= bl[0] - 0.5)
                    & (pts_d[:, 0] <= bl[2] + 0.5)
                    & (pts_d[:, 1] >= bl[1] - 0.5)
                    & (pts_d[:, 1] <= bl[3] + 0.5)
                )
                if np.any(inside):
                    _add(
                        "LEGEND_DATA_CURVE_OCCLUSION",
                        nl,
                        f"collection[{c_idx}]",
                        f"Legend {nl} occludes {int(np.sum(inside))} plotted scatter point(s) in collection[{c_idx}]",
                        severity="CRITICAL",
                    )
                    break

    # v3.3.0: Live VECTOR_CELL_TEXT_OVERFLOW & SPINE_MARKER_BISECTION
    dpi_f = float(getattr(fig, "dpi", 100.0) or 100.0)
    px_to_pt = 72.0 / max(dpi_f, 1.0)
    for ax_idx, ax in enumerate(fig.get_axes()):
        if not ax.get_visible() or getattr(ax, "_colorbar", None) is not None or ax.get_label() == "<colorbar>":
            continue
        ax_bb_v = _bbox_tuple(ax.get_window_extent(renderer))
        if not _bbox_valid(ax_bb_v):
            continue
        # 1. VECTOR_CELL_TEXT_OVERFLOW on AxesImage / QuadMesh heatmaps
        imgs_ax = [im for im in getattr(ax, "images", []) if im.get_visible()]
        is_heatmap_ax = bool(imgs_ax)
        if imgs_ax:
            im0 = imgs_ax[0]
            try:
                ext = im0.get_extent()  # (left, right, bottom, top)
                arr_im = im0.get_array()
                nrows_im, ncols_im = (arr_im.shape[0], arr_im.shape[1]) if arr_im is not None and arr_im.ndim >= 2 else (0, 0)
            except Exception:
                ext, nrows_im, ncols_im = None, 0, 0
            # Fallback to integer tick span if RGB raster
            xlo, xhi = ax.get_xlim()
            ylo, yhi = ax.get_ylim()
            if (ncols_im > 40 or ncols_im == 0) and len(ax.get_xticks()) >= 2:
                if abs(abs(xhi - xlo) - len(ax.get_xticks())) < 0.8:
                    ncols_im = len(ax.get_xticks())
            if (nrows_im > 40 or nrows_im == 0) and len(ax.get_yticks()) >= 2:
                if abs(abs(yhi - ylo) - len(ax.get_yticks())) < 0.8:
                    nrows_im = len(ax.get_yticks())
            if ext is not None and ncols_im >= 2 and nrows_im >= 2:
                cell_w_data = abs(float(ext[1]) - float(ext[0])) / float(ncols_im)
                cell_h_data = abs(float(ext[3]) - float(ext[2])) / float(nrows_im)
                p_c0 = ax.transData.transform((float(ext[0]), float(ext[2])))
                p_c1 = ax.transData.transform((float(ext[0]) + cell_w_data, float(ext[2]) + cell_h_data))
                cell_w_pt = abs(float(p_c1[0] - p_c0[0])) * px_to_pt
                cell_h_pt = abs(float(p_c1[1] - p_c0[1])) * px_to_pt
                for t_idx, txt in enumerate(getattr(ax, "texts", []) or []):
                    if not txt.get_visible() or not txt.get_text().strip() or txt.get_transform() is not ax.transData:
                        continue
                    tbb = _bbox_tuple(txt.get_window_extent(renderer))
                    if not _bbox_valid(tbb):
                        continue
                    tw_pt = (tbb[2] - tbb[0]) * px_to_pt
                    th_pt = (tbb[3] - tbb[1]) * px_to_pt
                    ov_pt = max(tw_pt - cell_w_pt, th_pt - cell_h_pt)
                    if ov_pt > 0.5:
                        _add(
                            "VECTOR_CELL_TEXT_OVERFLOW",
                            f"ax[{ax_idx}].text[{t_idx}]:{txt.get_text().strip()[:20]!r}",
                            f"ax[{ax_idx}].cell",
                            (
                                f"Heatmap cell label {txt.get_text().strip()!r} ({tw_pt:.2f}x{th_pt:.2f} pt) "
                                f"overflows cell ({cell_w_pt:.2f}x{cell_h_pt:.2f} pt) by {ov_pt:.2f} pt (> 0.5 pt)"
                            ),
                            severity="CRITICAL",
                        )

        # 2. SPINE_MARKER_BISECTION on Cartesian non-heatmap axes
        if is_heatmap_ax or getattr(ax, "name", "") == "polar":
            continue
        vis_spines = {
            side: bool(sp.get_visible())
            for side, sp in getattr(ax, "spines", {}).items()
            if side in {"left", "right", "bottom", "top"}
        }
        if not any(vis_spines.values()):
            continue
        bisect_reported = False
        # Scatter collections
        for c_idx, col in enumerate(getattr(ax, "collections", []) or []):
            if not col.get_visible() or not hasattr(col, "get_offsets") or not hasattr(col, "get_sizes"):
                continue
            try:
                offs = np.asarray(col.get_offsets(), dtype=float)
                sizes = np.asarray(col.get_sizes(), dtype=float)
            except (AttributeError, TypeError, ValueError):
                continue
            if offs.ndim != 2 or offs.shape[0] == 0 or offs.shape[1] < 2 or len(sizes) == 0:
                continue
            pts_d = col.get_offset_transform().transform(offs[:, :2])
            for p_i in range(len(pts_d)):
                px_v, py_v = float(pts_d[p_i, 0]), float(pts_d[p_i, 1])
                if not (math.isfinite(px_v) and math.isfinite(py_v)):
                    continue
                if px_v < ax_bb_v[0] - 2.0 or px_v > ax_bb_v[2] + 2.0 or py_v < ax_bb_v[1] - 2.0 or py_v > ax_bb_v[3] + 2.0:
                    continue
                s_val = float(sizes[p_i % len(sizes)])
                if s_val <= 1.0:
                    continue
                r_px = math.sqrt(s_val / math.pi) * (dpi_f / 72.0)
                if r_px < 1.5:
                    continue
                spine_dists = [
                    ("left", abs(px_v - ax_bb_v[0])),
                    ("right", abs(ax_bb_v[2] - px_v)),
                    ("bottom", abs(py_v - ax_bb_v[1])),
                    ("top", abs(ax_bb_v[3] - py_v)),
                ]
                for side, dist_px in spine_dists:
                    if vis_spines.get(side) and dist_px < 0.85 * r_px:
                        _add(
                            "SPINE_MARKER_BISECTION",
                            f"ax[{ax_idx}].scatter[{c_idx}][{p_i}]",
                            f"ax[{ax_idx}].spine.{side}",
                            (
                                f"Scatter marker in ax[{ax_idx}] sits {dist_px:.2f} px from visible {side} spine "
                                f"(< 0.85 * radius {r_px:.2f} px), bisecting/clipping the marker"
                            ),
                            severity="CRITICAL",
                        )
                        bisect_reported = True
                        break
                if bisect_reported:
                    break
            if bisect_reported:
                break
        # Marked Line2D curves/lollipops
        if not bisect_reported:
            for l_idx, line in enumerate(getattr(ax, "lines", []) or []):
                if not line.get_visible() or line.get_transform() is not ax.transData:
                    continue
                mk = str(line.get_marker() or "")
                if mk in ("", "None", "none", " ", "_", "|"):
                    continue
                r_px = 0.5 * float(line.get_markersize() or 0.0) * (dpi_f / 72.0)
                if r_px < 1.5:
                    continue
                disp = _line_display_points(line, ax)
                if disp is None:
                    continue
                for p_i in range(len(disp)):
                    px_v, py_v = float(disp[p_i, 0]), float(disp[p_i, 1])
                    if px_v < ax_bb_v[0] - 2.0 or px_v > ax_bb_v[2] + 2.0 or py_v < ax_bb_v[1] - 2.0 or py_v > ax_bb_v[3] + 2.0:
                        continue
                    for side, dist_px in (
                        ("left", abs(px_v - ax_bb_v[0])),
                        ("right", abs(ax_bb_v[2] - px_v)),
                        ("bottom", abs(py_v - ax_bb_v[1])),
                        ("top", abs(ax_bb_v[3] - py_v)),
                    ):
                        if vis_spines.get(side) and dist_px < 0.85 * r_px:
                            _add(
                                "SPINE_MARKER_BISECTION",
                                f"ax[{ax_idx}].line[{l_idx}][{p_i}]",
                                f"ax[{ax_idx}].spine.{side}",
                                (
                                    f"Line marker in ax[{ax_idx}] sits {dist_px:.2f} px from visible {side} spine "
                                    f"(< 0.85 * radius {r_px:.2f} px), bisecting/clipping the marker"
                                ),
                                severity="CRITICAL",
                            )
                            bisect_reported = True
                            break
                    if bisect_reported:
                        break
                if bisect_reported:
                    break

    # Colorbar vs free texts and main titles/labels
    for nc, bc, cbar_ax in colorbars:
        for nt, bt, _, _ in free_texts:
            if _boxes_collide(bc, bt, pad_px=pad):
                _add("COLORBAR_TEXT_COLLISION", nc, nt, f"Colorbar {nc} collides with {nt}")
        for na, ba, owner_ax in all_titles_labels:
            if owner_ax is not cbar_ax and _boxes_collide(bc, ba, pad_px=pad):
                _add("COLORBAR_LABEL_COLLISION", nc, na, f"Colorbar {nc} collides with {na}")

    # Free Text vs Data artists (PathCollection dots, BarContainer bars, LineCollection errorbars)
    for nt, bt, _, _ in free_texts:
        for nd, bd, _ in data_boxes:
            if _boxes_collide(bt, bd, pad_px=pad):
                _add("TEXT_DATA_COLLISION", nt, nd, f"Text {nt} overlaps data artist {nd}")
                break

    # P12-1: Text, Legend, and Colorbar outside figure canvas bounds
    canvas_overflow_hits, tight_aspect_drift_pct = _check_canvas_overflow_artists(
        fig, renderer, overflow_tol_px=1.5
    )
    for ov in canvas_overflow_hits:
        collisions.append(
            {
                "rule_code": "TEXT_OR_LEGEND_OUTSIDE_CANVAS",
                "severity": "CRITICAL",
                "artist_a": ov["artist"],
                "artist_b": "fig.bbox",
                "ax_index": ov["ax_index"],
                "bbox_px": ov["bbox_px"],
                "fig_bbox_px": ov["fig_bbox_px"],
                "overflow_px": ov["overflow_px"],
                "detail": ov["detail"],
            }
        )

    return {
        "passed": len(collisions) == 0,
        "min_pad_px": base_pad,
        "effective_pad_px": round(pad, 3),
        "tight_aspect_drift_pct": tight_aspect_drift_pct,
        "collision_count": len(collisions),
        "collisions": collisions,
    }


def _load_luminance_0_255(image_path: str | Path) -> np.ndarray:
    """Load an image composited onto opaque #FFFFFF and return [0, 255] ITU-R BT.709 luminance."""
    p = Path(image_path)
    with Image.open(p) as im:
        rgba = im.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.float64)
    alpha = arr[..., 3:4] / 255.0
    rgb = arr[..., :3] * alpha + 255.0 * (1.0 - alpha)
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


_MICROSCOPY_NAME_HINT_RE = re.compile(
    r"(?i)(?:^|[^a-z])(?:he|h_e|ihc|histol|microscop|brightfield|stain|ffpe|biopsy|pathology|tissue_roi|visium_he|h&e)(?:$|[^a-z])"
)
_CHART_MATRIX_NAME_RE = re.compile(
    r"(?i)(?:heatmap|scorecard|matrix|epv|forest|volcano|kaplan|km_|roc|auc|bar|violin|raincloud|"
    r"dotplot|umap|tsne|scatter|boxplot|power|prisma|roadmap|rationale|stress|decoupling|corr|hub|"
    r"main_fig|ed_fig|plate|panel|flex\d+|tf\d+|expr_surv|boundary|spikein|quadrant|waterfall|swimmer)"
)


def _is_brightfield_microscopy_panel(p: Path, lum: np.ndarray) -> tuple[bool, str]:
    """Classify whether an image is a real brightfield microscopy panel vs a statistical chart/heatmap (v3.3.0)."""
    q25, q75 = np.percentile(lum, [25.0, 75.0])
    iqr = float(q75 - q25)
    if iqr < 12.0:
        return False, "luminance_iqr_lt_12"

    name_str = p.name
    has_micro_name = bool(_MICROSCOPY_NAME_HINT_RE.search(name_str))

    # 1. Sibling Danqing .canvas.json / .cert.json vector chart guard (unless explicitly brightfield histology)
    if not has_micro_name:
        for cand_m in (Path(f"{p}.canvas.json"), p.with_suffix(".canvas.json"), Path(f"{p}.cert.json"), p.with_suffix(".cert.json")):
            if cand_m.is_file():
                try:
                    m_txt = cand_m.read_text(encoding="utf-8", errors="replace")[:4000]
                except OSError:
                    m_txt = ""
                if not _MICROSCOPY_NAME_HINT_RE.search(m_txt):
                    return False, "danqing_vector_chart_canvas"

    # 2. Statistical chart / heatmap / scorecard / EPV matrix filename guard
    if _CHART_MATRIX_NAME_RE.search(name_str) and not has_micro_name:
        return False, "non_microscopy_chart_filename"

    # 3. Foreground micro-texture guard: heatmaps/scorecards/vector charts are piecewise-constant flat tiles
    #    or mostly white canvas margins, whereas real brightfield histology has continuous cellular micro-texture.
    white_frac = float(np.mean(lum >= 248.0))
    if white_frac >= 0.40 and not has_micro_name:
        return False, "non_microscopy_white_canvas_chart"
    fg_mask = lum < 242.0
    if lum.shape[0] >= 8 and lum.shape[1] >= 8 and float(np.mean(fg_mask)) >= 0.05:
        dx = np.abs(np.diff(lum, axis=1))
        dy = np.abs(np.diff(lum, axis=0))
        grad = np.zeros_like(lum)
        grad[:, :-1] += dx
        grad[:-1, :] += dy
        fg_flat_ratio = float(np.mean(grad[fg_mask] < 1.5))
        if fg_flat_ratio >= 0.55:
            return False, "non_microscopy_piecewise_flat_chart"

    return True, "brightfield_microscopy_candidate"


def _inspect_single_image_luminance_worker(raw_p_str: str) -> dict[str, Any]:
    """Read-only worker computing luminance & microscopy classification for one raster image."""
    p = Path(raw_p_str)
    if not p.is_file():
        return {"exists": False, "name": p.name}
    lum = _load_luminance_0_255(p)
    q25, q75 = np.percentile(lum, [25.0, 75.0])
    iqr = float(q75 - q25)
    is_micro, skip_reason = _is_brightfield_microscopy_panel(p, lum)
    if not is_micro:
        return {
            "exists": True,
            "name": p.name,
            "is_micro": False,
            "iqr": round(iqr, 3),
            "reason": skip_reason,
        }
    fg_mask = lum < 242.0
    fg_l = float(np.mean(lum[fg_mask])) if float(np.mean(fg_mask)) >= 0.05 else float(np.mean(lum))
    return {
        "exists": True,
        "name": p.name,
        "is_micro": True,
        "iqr": round(iqr, 3),
        "fg_l": fg_l,
    }


def audit_microscopy_luminance(
    image_paths: Sequence[str | Path],
    min_l: float = 95.0,
    max_delta_l: float = 22.0,
    *,
    serial: bool = False,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Audit brightfield microscopy foreground luminance continuity across true microscopy panels (v3.3.0)."""
    evaluated: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    prev_photo: dict[str, Any] | None = None

    path_strs = [str(p) for p in image_paths]
    if not serial and len(path_strs) >= 3:
        nw = min(len(path_strs), max_workers if (max_workers and max_workers > 0) else min(8, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=max(1, nw)) as ex:
            inspected = list(ex.map(_inspect_single_image_luminance_worker, path_strs))
    else:
        inspected = [_inspect_single_image_luminance_worker(ps) for ps in path_strs]

    for item in inspected:
        if not item["exists"]:
            findings.append(
                {
                    "rule_code": "IMAGE_NOT_FOUND",
                    "severity": "CRITICAL",
                    "file": item["name"],
                    "detail": f"Image file not found: {item['name']}",
                }
            )
            continue

        if not item["is_micro"]:
            evaluated.append(
                {
                    "file": item["name"],
                    "iqr": item["iqr"],
                    "foreground_l": None,
                    "skipped_non_photographic": True,
                    "reason": item["reason"],
                }
            )
            continue

        fg_l = float(item["fg_l"])
        rec = {
            "file": item["name"],
            "iqr": item["iqr"],
            "foreground_l": round(fg_l, 3),
            "skipped_non_photographic": False,
        }
        evaluated.append(rec)

        if fg_l < float(min_l):
            findings.append(
                {
                    "rule_code": "MICROSCOPY_LOW_LUMINANCE",
                    "severity": "HIGH",
                    "file": item["name"],
                    "detail": f"Brightfield foreground luminance L={fg_l:.2f} < {float(min_l):.1f}",
                }
            )

        if prev_photo is not None:
            delta = abs(fg_l - float(prev_photo["foreground_l"]))
            if delta > float(max_delta_l):
                findings.append(
                    {
                        "rule_code": "MICROSCOPY_LUMINANCE_DISCONTINUITY",
                        "severity": "HIGH",
                        "file": item["name"],
                        "detail": (
                            f"Adjacent luminance jump |ΔL|={delta:.2f} > {float(max_delta_l):.1f} "
                            f"between {prev_photo['file']} (L={prev_photo['foreground_l']:.1f}) and {item['name']} (L={fg_l:.1f})"
                        ),
                    }
                )
        prev_photo = rec

    return {
        "passed": len(findings) == 0,
        "min_l": float(min_l),
        "max_delta_l": float(max_delta_l),
        "evaluated_images": evaluated,
        "findings": findings,
    }


def check_uncropped_multipanel_raster(
    image_path: str | Path,
    max_blank_frac: float = 0.35,
) -> dict[str, Any]:
    """Flag raster panel crops with excessive lateral near-white blank columns (> max_blank_frac)."""
    p = Path(image_path)
    if not p.is_file():
        return {
            "path": p.name,
            "passed": False,
            "lateral_blank_frac": 0.0,
            "findings": [
                {
                    "rule_code": "IMAGE_NOT_FOUND",
                    "severity": "CRITICAL",
                    "file": p.name,
                    "detail": f"Image file not found: {p.name}",
                }
            ],
        }

    lum = _load_luminance_0_255(p)
    width = int(lum.shape[1])
    blank_cols = np.mean(lum >= 245.0, axis=0) >= 0.985

    left_cols = 0
    for val in blank_cols:
        if bool(val):
            left_cols += 1
        else:
            break

    right_cols = 0
    if left_cols < width:
        for val in blank_cols[::-1]:
            if bool(val):
                right_cols += 1
            else:
                break

    lateral_blank_frac = float((left_cols + right_cols) / max(1, width))
    total_blank_frac = float(np.mean(blank_cols))
    findings: list[dict[str, Any]] = []
    if lateral_blank_frac > float(max_blank_frac):
        findings.append(
            {
                "rule_code": "UNCROPPED_MULTIPANEL_RASTER",
                "severity": "HIGH",
                "file": p.name,
                "detail": (
                    f"Excessive lateral near-white blank margin: {lateral_blank_frac * 100:.1f}% > "
                    f"{float(max_blank_frac) * 100:.1f}% ({left_cols}+{right_cols} / {width} px)"
                ),
            }
        )

    return {
        "path": p.name,
        "width_px": width,
        "left_blank_cols": left_cols,
        "right_blank_cols": right_cols,
        "lateral_blank_frac": round(lateral_blank_frac, 4),
        "total_blank_frac": round(total_blank_frac, 4),
        "max_blank_frac": float(max_blank_frac),
        "passed": len(findings) == 0,
        "findings": findings,
    }


from .triad_contract import (
    CANVAS_HIT_ARRAY_KEYS,
    CanvasManifestV2,
    ContractViolationError,
    FidelityCertificateV1,
    sha256_file as _tc_sha256_file,
)

_PROVENANCE_HIT_KEYS = CANVAS_HIT_ARRAY_KEYS


def _verify_single_png_manifest_worker(args_tuple: tuple[str, bool]) -> dict[str, Any]:
    """Read-only worker validating one PNG's .canvas.json/.cert.json SHA-256 and metadata."""
    png_str, require_all = args_tuple
    png = Path(png_str)
    out_findings: list[dict[str, Any]] = []

    cand_a = Path(f"{png}.canvas.json")
    cand_b = png.with_suffix(".canvas.json")
    cand_cert = Path(f"{png}.cert.json")
    cand_cert_b = png.with_suffix(".cert.json")
    m_path = next((c for c in (cand_a, cand_b, cand_cert, cand_cert_b) if c.is_file()), None)
    if m_path is None:
        if require_all:
            out_findings.append(
                {
                    "rule_code": "MISSING_DANQING_CANVAS_MANIFEST",
                    "severity": "CRITICAL",
                    "line": 1,
                    "file": png.name,
                    "detail": (
                        f"Figure '{png.name}' lacks a Danqing .canvas.json (or .cert.json) provenance manifest; "
                        "render via `danqing plot` or `danqing.mpl.savefig_verified`."
                    ),
                }
            )
        return {"png_name": png.name, "png_ok": False, "findings": out_findings, "row_hash": "", "cutpoints": [], "child_paths": [], "self_canvas": None}

    try:
        mdata = json.loads(m_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        out_findings.append(
            {
                "rule_code": "MALFORMED_CANVAS_MANIFEST",
                "severity": "CRITICAL",
                "line": 1,
                "file": m_path.name,
                "detail": f"Could not parse canvas manifest JSON: {exc}",
            }
        )
        return {"png_name": png.name, "png_ok": False, "findings": out_findings, "row_hash": "", "cutpoints": [], "child_paths": [], "self_canvas": None}

    png_ok = True
    is_cert = m_path.name.endswith(".cert.json")
    actual_png_sha = _tc_sha256_file(png).lower()
    child_paths: list[str] = []
    if is_cert and isinstance(mdata.get("inputs"), list):
        for inp in mdata["inputs"]:
            cand_rel = inp.get("canvas_manifest") or inp.get("manifest") or inp.get("path") if isinstance(inp, dict) else (str(inp) if isinstance(inp, str) else "")
            if not cand_rel:
                continue
            cp_p = Path(cand_rel)
            if not cp_p.is_absolute():
                cp_p = (m_path.parent / cp_p).resolve()
            if not cp_p.name.endswith(".canvas.json"):
                for cp_cand in (
                    Path(f"{cp_p}.canvas.json"),
                    cp_p.with_suffix(".png.canvas.json"),
                    cp_p.with_suffix(".canvas.json"),
                ):
                    if cp_cand.is_file():
                        cp_p = cp_cand
                        break
            if cp_p.is_file() and cp_p.name.endswith(".canvas.json"):
                child_paths.append(str(cp_p))
    if is_cert:
        try:
            cert_obj = FidelityCertificateV1.from_dict(mdata, verify_signature=True)
        except ContractViolationError as exc:
            out_findings.append(
                {
                    "rule_code": "CERT_SIGNATURE_OR_SCHEMA_INVALID",
                    "severity": "CRITICAL",
                    "line": 1,
                    "file": m_path.name,
                    "detail": f"Fidelity certificate validation failed: {exc}",
                }
            )
            return {"png_name": png.name, "png_ok": False, "findings": out_findings, "row_hash": "", "cutpoints": [], "child_paths": child_paths, "self_canvas": None}
        if not cert_obj.all_gates_passed:
            png_ok = False
            out_findings.append(
                {
                    "rule_code": "CERT_GATES_FAILED",
                    "severity": "CRITICAL",
                    "line": 1,
                    "file": m_path.name,
                    "detail": f"Fidelity certificate '{m_path.name}' recorded all_gates_passed=False.",
                }
            )
        matched_out = [
            o for o in cert_obj.outputs
            if Path(str(o.get("path") or "")).name == png.name or str(o.get("path") or "") == str(png)
        ]
        if not matched_out:
            png_ok = False
            out_findings.append(
                {
                    "rule_code": "CERT_OUTPUT_ENTRY_MISSING",
                    "severity": "CRITICAL",
                    "line": 1,
                    "file": m_path.name,
                    "detail": f"Fidelity certificate '{m_path.name}' outputs[] has no entry matching '{png.name}'.",
                }
            )
        else:
            exp_cert_sha = str(matched_out[0].get("sha256") or "").strip().lower()
            if exp_cert_sha != actual_png_sha:
                png_ok = False
                out_findings.append(
                    {
                        "rule_code": "CANVAS_PNG_TAMPERED_OR_PIL_PASTE_BYPASS",
                        "severity": "CRITICAL",
                        "line": 1,
                        "file": png.name,
                        "detail": (
                            f"PNG bytes SHA-256 ({actual_png_sha[:12]}) do not match .cert.json outputs[].sha256 "
                            f"({exp_cert_sha[:12]}); image was altered after certification."
                        ),
                    }
                )
    else:
        try:
            cm_obj = CanvasManifestV2.from_dict(mdata)
        except ContractViolationError as exc:
            out_findings.append(
                {
                    "rule_code": "MALFORMED_CANVAS_MANIFEST",
                    "severity": "CRITICAL",
                    "line": 1,
                    "file": m_path.name,
                    "detail": f"Canvas manifest schema violation: {exc}",
                }
            )
            return {"png_name": png.name, "png_ok": False, "findings": out_findings, "row_hash": "", "cutpoints": [], "child_paths": [], "self_canvas": None}
        # v5.8.0 (V4 P2-1): Verify canonical manifest_sha256 (excluding manifest_sha256 & manifest_path)
        _st_msha = str(mdata.get("manifest_sha256") or "").strip().lower()
        _clean_mdata = {k: v for k, v in mdata.items() if k not in ("manifest_sha256", "manifest_path")}
        _calc_msha = hashlib.sha256(
            json.dumps(_clean_mdata, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if len(_st_msha) != 64 or _calc_msha != _st_msha:
            png_ok = False
            out_findings.append(
                {
                    "rule_code": "CANVAS_MANIFEST_SHA_MISMATCH",
                    "severity": "CRITICAL",
                    "line": 1,
                    "file": m_path.name,
                    "detail": (
                        f"Canvas manifest '{m_path.name}' manifest_sha256 missing or tampered: "
                        f"stored={_st_msha[:12] or 'MISSING'} computed={_calc_msha[:12]}."
                    ),
                }
            )
        expected_sha = cm_obj.output_sha256
        if expected_sha and actual_png_sha != expected_sha:
            png_ok = False
            out_findings.append(
                {
                    "rule_code": "CANVAS_PNG_TAMPERED_OR_PIL_PASTE_BYPASS",
                    "severity": "CRITICAL",
                    "line": 1,
                    "file": png.name,
                    "detail": (
                        f"PNG bytes SHA-256 ({actual_png_sha[:12]}) do not match .canvas.json output_sha256 "
                        f"({expected_sha[:12]}); image was overwritten or altered after Danqing export (e.g. PIL.paste)."
                    ),
                }
            )
        if not cm_obj.strict_passed:
            png_ok = False
            out_findings.append(
                {
                    "rule_code": "CANVAS_MANIFEST_FAILED",
                    "severity": "CRITICAL",
                    "line": 1,
                    "file": m_path.name,
                    "detail": f"Canvas manifest recorded failed verification: {mdata.get('blocking_errors') or []}",
                }
            )
        for hk in _PROVENANCE_HIT_KEYS:
            hits = cm_obj.hit_arrays.get(hk) or []
            if hits:
                png_ok = False
                first_h = hits[0]
                sev = str(first_h.get("severity", "CRITICAL")) if isinstance(first_h, dict) else "CRITICAL"
                out_findings.append(
                    {
                        "rule_code": str(first_h.get("rule_code", hk.upper())) if isinstance(first_h, dict) else hk.upper(),
                        "severity": sev,
                        "line": 1,
                        "file": png.name,
                        "detail": f"Canvas manifest contains {len(hits)} live hit(s) in {hk}",
                    }
                )

    rh = str(mdata.get("row_labels_sha256") or "").strip()
    cutpoints = [{**cp_rec, "file": png.name} for cp_rec in (mdata.get("cutpoint_records") or []) if isinstance(cp_rec, dict)]
    self_canvas: tuple[str, dict[str, Any]] | None = None
    if not is_cert and m_path.name.endswith(".canvas.json"):
        self_canvas = (str(m_path.resolve()), mdata)

    return {
        "png_name": png.name,
        "png_ok": png_ok,
        "findings": out_findings,
        "row_hash": rh,
        "cutpoints": cutpoints,
        "child_paths": child_paths,
        "self_canvas": self_canvas,
    }


def _audit_single_vector_file_worker(vec_path_str: str) -> dict[str, Any]:
    """Top-level picklable worker for PDF/SVG fallback-font, cell-overflow & bold-ratio audits."""
    from .cross_modal_forensics import audit_pdf_fallback_fonts, audit_vector_cell_text_overflow

    vec_p = Path(vec_path_str)
    out_findings: list[dict[str, Any]] = []
    if vec_p.suffix.lower() == ".pdf":
        out_findings.extend(audit_pdf_fallback_fonts(vec_p))
    out_findings.extend(audit_vector_cell_text_overflow(vec_p))
    vb = measure_vector_bold_ratio(vec_p)
    if vb.get("bold_ratio") is not None:
        if int(vb.get("total_text_chars") or 0) >= 20 and float(vb["bold_ratio"]) > 0.75:
            out_findings.append(
                {
                    "rule_code": "BOLD_OVERLOAD",
                    "severity": "HIGH",
                    "line": 1,
                    "file": vec_p.name,
                    "bold_ratio": vb["bold_ratio"],
                    "detail": (
                        f"Vector figure '{vec_p.name}' has bold_ratio={vb['bold_ratio']:.2%} > 75% "
                        f"({vb.get('source')}, chars={vb.get('total_text_chars')})."
                    ),
                }
            )
    return {"name": vec_p.name, "findings": out_findings, "bold_ratio": vb}


def _normalize_figures_dirs(figures_dir: str | Path | Sequence[str | Path] | None) -> list[Path]:
    """v3.7.0 (DANQING-007): Normalize single, comma-separated, or sequence of figure directories."""
    out: list[Path] = []
    if figures_dir is None:
        return out
    raw_items = list(figures_dir) if isinstance(figures_dir, (list, tuple, set)) else [figures_dir]
    for item in raw_items:
        if item is None:
            continue
        s = str(item).strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",") if p.strip()] if ("," in s and not Path(s).exists()) else [s]
        for pt in parts:
            rp = Path(pt).expanduser().resolve()
            if rp not in out:
                out.append(rp)
    return out


def verify_figure_provenance_bundle(
    figures_dir: str | Path | Sequence[str | Path],
    *,
    require_all: bool = True,
    serial: bool = False,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Verify every PNG figure in `figures_dir` (single or multi-dir list) has a valid `.canvas.json` manifest."""
    fdirs = _normalize_figures_dirs(figures_dir)
    fdir = fdirs[0] if fdirs else Path("").resolve()
    findings: list[dict[str, Any]] = []
    missing_fdirs = [d for d in fdirs if not (d.exists() and d.is_dir())]
    valid_fdirs = [d for d in fdirs if d.exists() and d.is_dir()]
    for md in missing_fdirs:
        findings.append(
            {
                "rule_code": "FIGURES_DIR_NOT_FOUND",
                "severity": "CRITICAL",
                "line": 1,
                "file": str(md),
                "detail": f"Figures directory does not exist: {md}",
            }
        )
    if not valid_fdirs:
        if not findings:
            findings.append(
                {
                    "rule_code": "FIGURES_DIR_NOT_FOUND",
                    "severity": "CRITICAL",
                    "line": 1,
                    "file": str(fdir),
                    "detail": f"Figures directory does not exist: {fdir}",
                }
            )
        return {
            "status": "PROVENANCE-REJECTED",
            "passed": False,
            "figures_dir": str(fdir),
            "total_images": 0,
            "verified_count": 0,
            "findings": findings,
        }

    pngs: list[Path] = []
    seen_png: set[Path] = set()
    for fd in valid_fdirs:
        loc_pngs = sorted(
            p for p in fd.rglob("*.png") if p.is_file() and not p.name.startswith(".")
        )
        for p in loc_pngs:
            if p not in seen_png:
                seen_png.add(p)
                pngs.append(p)
    if not pngs:
        findings.append(
            {
                "rule_code": "EMPTY_FIGURES_DIR",
                "severity": "CRITICAL",
                "line": 1,
                "file": str(fdir),
                "detail": f"Zero PNG images found under figures_dir '{fdir}'.",
            }
        )
        return {
            "status": "PROVENANCE-EMPTY",
            "passed": False,
            "figures_dir": str(fdir),
            "total_images": 0,
            "verified_count": 0,
            "findings": findings,
        }
    verified_count = 0
    child_canvas_manifests: list[dict[str, Any]] = []
    seen_child_manifest_paths: set[Path] = set()
    seen_row_hashes: dict[str, str] = {}
    all_bundle_cutpoints: list[dict[str, Any]] = []

    png_args = [(str(p), require_all) for p in pngs]
    if not serial and len(png_args) >= 3:
        nw_png = min(len(png_args), max_workers if (max_workers and max_workers > 0) else min(8, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=max(1, nw_png)) as ex_png:
            png_results = list(ex_png.map(_verify_single_png_manifest_worker, png_args))
    else:
        png_results = [_verify_single_png_manifest_worker(a) for a in png_args]

    for pr in png_results:
        findings.extend(pr["findings"])
        rh = pr["row_hash"]
        if rh:
            if rh in seen_row_hashes:
                findings.append(
                    {
                        "rule_code": "DUPLICATE_PANEL_DATA_ACROSS_FIGURES",
                        "severity": "HIGH",
                        "line": 1,
                        "file": pr["png_name"],
                        "detail": f"Identical row_labels_sha256 ({rh[:12]}) duplicated with '{seen_row_hashes[rh]}'",
                    }
                )
            else:
                seen_row_hashes[rh] = pr["png_name"]
        all_bundle_cutpoints.extend(pr["cutpoints"])
        for cp_str in pr["child_paths"]:
            cp_p = Path(cp_str)
            if cp_p not in seen_child_manifest_paths:
                seen_child_manifest_paths.add(cp_p)
                try:
                    cm_obj = json.loads(cp_p.read_text(encoding="utf-8"))
                    if not isinstance(cm_obj, dict):
                        findings.append(
                            {
                                "rule_code": "UNREADABLE_CHILD_CANVAS_MANIFEST",
                                "severity": "HIGH",
                                "line": 1,
                                "file": cp_p.name,
                                "detail": f"Child canvas manifest '{cp_p}' is not a JSON object.",
                            }
                        )
                    else:
                        _st_cm_sha = str(cm_obj.get("manifest_sha256") or "").strip().lower()
                        _clean_cm = {k: v for k, v in cm_obj.items() if k not in ("manifest_sha256", "manifest_path")}
                        _calc_cm_sha = hashlib.sha256(
                            json.dumps(_clean_cm, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                        ).hexdigest()
                        if len(_st_cm_sha) != 64 or _calc_cm_sha != _st_cm_sha:
                            findings.append(
                                {
                                    "rule_code": "CANVAS_MANIFEST_SHA_MISMATCH",
                                    "severity": "CRITICAL",
                                    "line": 1,
                                    "file": cp_p.name,
                                    "detail": (
                                        f"Child canvas manifest '{cp_p.name}' manifest_sha256 missing or tampered: "
                                        f"stored={_st_cm_sha[:12] or 'MISSING'} computed={_calc_cm_sha[:12]}."
                                    ),
                                }
                            )
                        else:
                            child_ok = True
                            if cm_obj.get("strict_passed") is not True:
                                child_ok = False
                                findings.append(
                                    {
                                        "rule_code": "CANVAS_MANIFEST_FAILED",
                                        "severity": "CRITICAL",
                                        "line": 1,
                                        "file": cp_p.name,
                                        "detail": (
                                            f"Child canvas manifest '{cp_p.name}' has strict_passed={cm_obj.get('strict_passed')!r} "
                                            f"(blocking_errors={cm_obj.get('blocking_errors') or []})."
                                        ),
                                    }
                                )
                            _cm_ha = cm_obj.get("hit_arrays") if isinstance(cm_obj.get("hit_arrays"), dict) else {}
                            for _hk in _PROVENANCE_HIT_KEYS:
                                _hits_top = cm_obj.get(_hk)
                                _hits_nested = _cm_ha.get(_hk)
                                _hits = _hits_top if isinstance(_hits_top, list) and _hits_top else (
                                    _hits_nested if isinstance(_hits_nested, list) and _hits_nested else []
                                )
                                if _hits:
                                    child_ok = False
                                    _fh = _hits[0]
                                    findings.append(
                                        {
                                            "rule_code": str(_fh.get("rule_code", _hk.upper())) if isinstance(_fh, dict) else _hk.upper(),
                                            "severity": str(_fh.get("severity", "CRITICAL")) if isinstance(_fh, dict) else "CRITICAL",
                                            "line": 1,
                                            "file": cp_p.name,
                                            "detail": f"Child canvas manifest '{cp_p.name}' contains {len(_hits)} live hit(s) in {_hk}",
                                        }
                                    )
                            if child_ok:
                                child_canvas_manifests.append(cm_obj)
                                for cp_rec in cm_obj.get("cutpoint_records") or []:
                                    if isinstance(cp_rec, dict):
                                        all_bundle_cutpoints.append({**cp_rec, "file": cp_p.name})
                except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
                    findings.append(
                        {
                            "rule_code": "UNREADABLE_CHILD_CANVAS_MANIFEST",
                            "severity": "HIGH",
                            "line": 1,
                            "file": cp_p.name,
                            "detail": f"Unreadable child canvas manifest '{cp_p}': {exc}",
                        }
                    )
        # [V4 P2-9 v5.9.0]: Do NOT append tampered .canvas.json (png_ok == False) into child_canvas_manifests!
        if pr["png_ok"] and pr["self_canvas"] is not None:
            sc_path_str, sc_obj = pr["self_canvas"]
            sc_p = Path(sc_path_str)
            if sc_p not in seen_child_manifest_paths:
                seen_child_manifest_paths.add(sc_p)
                child_canvas_manifests.append(sc_obj)
        if pr["png_ok"]:
            verified_count += 1

    if child_canvas_manifests:
        from .cross_modal_forensics import audit_cross_panel_canvas_manifests
        from .evidence_shield import audit_vacuous_bind_claims

        cm_rep = audit_cross_panel_canvas_manifests(child_canvas_manifests)
        for cp_hit in cm_rep.get("findings") or []:
            findings.append(
                {
                    "rule_code": cp_hit["rule_code"],
                    "severity": cp_hit["severity"],
                    "line": 1,
                    "file": str(cp_hit.get("file") or fdir.name),
                    "detail": cp_hit["detail"],
                }
            )
        # v3.3.0: Check vacuous bind_claim & static SPINE_MARKER_BISECTION across canvas manifests
        for cm_obj in child_canvas_manifests:
            findings.extend(audit_vacuous_bind_claims(cm_obj, source_name=str(cm_obj.get("output_file") or fdir.name)))
            cm_file = str(cm_obj.get("output_file") or fdir.name)
            fw_pt = float(cm_obj.get("fig_width_in") or 0.0) * 72.0
            fh_pt = float(cm_obj.get("fig_height_in") or 0.0) * 72.0
            if fw_pt > 0 and fh_pt > 0:
                for ag in cm_obj.get("axes_geometries") or []:
                    if not isinstance(ag, dict):
                        continue
                    # Skip bar-only axes and heatmap integer-index grids
                    if ag.get("bar_series") and not ag.get("scatter_series"):
                        continue
                    xlim = ag.get("xlim") or []
                    ylim = ag.get("ylim") or []
                    bbox = ag.get("bbox") or []
                    if len(xlim) != 2 or len(ylim) != 2 or len(bbox) != 4:
                        continue
                    xlo, xhi = float(xlim[0]), float(xlim[1])
                    ylo, yhi = float(ylim[0]), float(ylim[1])
                    xscale = str(ag.get("xscale") or "linear").strip().lower()
                    yscale = str(ag.get("yscale") or "linear").strip().lower()
                    xspan, yspan = abs(xhi - xlo), abs(yhi - ylo)
                    if xspan <= 1e-12 or yspan <= 1e-12:
                        continue
                    if xscale == "linear" and yscale == "linear" and abs(xlo - (-0.5)) < 1e-3 and abs(ylo - (-0.5)) < 1e-3:
                        continue
                    ax_w_pt = fw_pt * float(bbox[2])
                    ax_h_pt = fh_pt * float(bbox[3])

                    def _axis_dist_from_lo_pt(val: float, lo: float, hi: float, span_pt: float, scale: str) -> float:
                        lo_v, hi_v = min(lo, hi), max(lo, hi)
                        if scale == "log":
                            if val <= 0.0 or lo_v <= 0.0 or hi_v <= 0.0:
                                return float("inf")
                            l_lo, l_hi = math.log10(lo_v), math.log10(hi_v)
                            l_span = abs(l_hi - l_lo)
                            if l_span <= 1e-12:
                                return float("inf")
                            return abs(math.log10(val) - l_lo) / l_span * span_pt
                        sp = abs(hi_v - lo_v)
                        if sp <= 1e-12:
                            return float("inf")
                        return abs(val - lo_v) / sp * span_pt

                    pts_to_check: list[tuple[float, float]] = []
                    for ss in ag.get("scatter_series") or []:
                        for pt in (ss.get("points") or [])[:500]:
                            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                                pts_to_check.append((float(pt[0]), float(pt[1])))
                    for ls in ag.get("line_series") or []:
                        mk = str(ls.get("marker") or "")
                        if mk in ("", "None", "none", " ", "_", "|"):
                            continue
                        for pt in (ls.get("points") or [])[:500]:
                            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                                pts_to_check.append((float(pt[0]), float(pt[1])))
                    ax_bisect = False
                    for px_d, py_d in pts_to_check:
                        if not (math.isfinite(px_d) and math.isfinite(py_d)):
                            continue
                        if not (min(xlo, xhi) - 1e-6 <= px_d <= max(xlo, xhi) + 1e-6 and min(ylo, yhi) - 1e-6 <= py_d <= max(ylo, yhi) + 1e-6):
                            continue
                        dx_left_pt = _axis_dist_from_lo_pt(px_d, xlo, xhi, ax_w_pt, xscale)
                        dy_bot_pt = _axis_dist_from_lo_pt(py_d, ylo, yhi, ax_h_pt, yscale)
                        if dx_left_pt < 1.8 or dy_bot_pt < 2.2:
                            side_nm = "left" if dx_left_pt < 1.8 else "bottom"
                            d_val = dx_left_pt if side_nm == "left" else dy_bot_pt
                            findings.append(
                                {
                                    "rule_code": "SPINE_MARKER_BISECTION",
                                    "severity": "CRITICAL",
                                    "line": 1,
                                    "file": cm_file,
                                    "ax_index": ag.get("ax_index", 0),
                                    "detail": (
                                        f"Marker at ({px_d:.3g}, {py_d:.3g}) in '{cm_file}' sits {d_val:.2f} pt from "
                                        f"the {side_nm} axis spine (< 2.2 pt margin, scale={xscale}/{yscale}), bisecting/clipping the marker."
                                    ),
                                }
                            )
                            ax_bisect = True
                            break
                    if ax_bisect:
                        break
    elif len(all_bundle_cutpoints) >= 2:
        from .evidence_shield import audit_cutpoint_consistency

        for cp_hit in audit_cutpoint_consistency(all_bundle_cutpoints, source_name=fdir.name):
            findings.append(
                {
                    "rule_code": cp_hit["rule_code"],
                    "severity": cp_hit["severity"],
                    "line": 1,
                    "file": str(cp_hit.get("file") or fdir.name),
                    "detail": cp_hit["detail"],
                }
            )

    # v3.3.0: Vector PDF/SVG cell text overflow & CJK fallback font audit across figures_dir
    # v3.3.1: Real vector PDF/SVG bold_ratio extraction & canvas axis mixed-metric audit
    # Parallelized via ProcessPoolExecutor to bypass pypdfium2's in-process PDFIUM_LOCK.
    from .visual_forensics_v321 import detect_mixed_metric_axis_label

    vec_files = sorted({
        p.resolve()
        for vd in valid_fdirs
        for p in vd.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pdf", ".svg"}
    })
    vec_strs = [str(p) for p in vec_files]
    vec_results: list[dict[str, Any]] = []
    if not serial and len(vec_strs) >= 3:
        nw_vec = min(len(vec_strs), max_workers if (max_workers and max_workers > 0) else min(6, os.cpu_count() or 4))
        try:
            with ProcessPoolExecutor(max_workers=max(1, nw_vec)) as pex:
                vec_results = list(pex.map(_audit_single_vector_file_worker, vec_strs))
        except (OSError, PermissionError, RuntimeError):
            with ThreadPoolExecutor(max_workers=max(1, nw_vec)) as tex:
                vec_results = list(tex.map(_audit_single_vector_file_worker, vec_strs))
    else:
        vec_results = [_audit_single_vector_file_worker(vs) for vs in vec_strs]

    vector_bold_ratios: dict[str, dict[str, Any]] = {}
    for vr in vec_results:
        findings.extend(vr["findings"])
        vb = vr["bold_ratio"]
        if vb.get("bold_ratio") is not None:
            vector_bold_ratios[vr["name"]] = vb

    for cm_obj in child_canvas_manifests:
        cm_file = str(cm_obj.get("output_file") or fdir.name)
        if cm_file not in vector_bold_ratios and cm_obj.get("bold_ratio_observed") is not None:
            vector_bold_ratios[cm_file] = {
                "bold_ratio": round(float(cm_obj["bold_ratio_observed"]), 4),
                "source": "canvas_manifest",
                "total_text_chars": int(cm_obj.get("text_artist_count") or 0),
            }
        already_mixed = any(
            h.get("rule_code") == "MIXED_METRIC_ON_SAME_AXIS"
            for h in (cm_obj.get("stat_graphics_hits") or [])
            if isinstance(h, dict)
        )
        if not already_mixed:
            for te in cm_obj.get("text_entries") or []:
                if not isinstance(te, dict):
                    continue
                if str(te.get("role") or "") in ("xlabel", "ylabel"):
                    mp = detect_mixed_metric_axis_label(str(te.get("text") or ""))
                    if mp is not None:
                        findings.append(
                            {
                                "rule_code": "MIXED_METRIC_ON_SAME_AXIS",
                                "severity": "CRITICAL",
                                "line": 1,
                                "file": cm_file,
                                "metrics": list(mp),
                                "detail": (
                                    f"Canvas axis label {te.get('text')!r} in '{cm_file}' mixes distinct "
                                    f"statistical metrics {list(mp)} on one axis."
                                ),
                            }
                        )
                        break

    br_vals = [float(v["bold_ratio"]) for v in vector_bold_ratios.values() if v.get("bold_ratio") is not None]
    bold_ratio_summary: dict[str, Any] = {
        "measured_count": len(br_vals),
        "min": round(min(br_vals), 4) if br_vals else None,
        "median": round(statistics.median(br_vals), 4) if br_vals else None,
        "max": round(max(br_vals), 4) if br_vals else None,
    }

    passed = len(findings) == 0
    return {
        "status": "PROVENANCE-VERIFIED" if passed else "PROVENANCE-REJECTED",
        "passed": passed,
        "figures_dir": str(fdir),
        "total_images": len(pngs),
        "verified_count": verified_count,
        "child_canvas_manifests_verified": len(child_canvas_manifests),
        "vector_bold_ratios": vector_bold_ratios,
        "bold_ratio_summary": bold_ratio_summary,
        "findings": findings,
    }


def audit_visual_bundle(
    *,
    scripts: Sequence[str | Path] = (),
    images: Sequence[str | Path] = (),
    figures_dir: str | Path | Sequence[str | Path] | None = None,
    pptx_path: str | Path | None = None,
    evidence_bundle: str | Path | None = None,
    target_width_in: float | None = None,
    min_l: float = 95.0,
    max_delta_l: float = 22.0,
    max_blank_frac: float = 0.35,
    serial: bool = False,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Run all P5 + v3.0 + v3.2.1 + v3.6.2 + v5.7.0 visual hygiene, PPTX width/title & provenance gates."""
    script_reports: list[dict[str, Any]] = []
    all_findings: list[dict[str, Any]] = []
    _fdirs_audit = _normalize_figures_dirs(figures_dir)

    # v5.7.0: Infer truthful target_width_in from *.canvas.json manifests when not explicitly supplied
    _inferred_widths: list[float] = []
    _discovered_dir_pngs: list[Path] = []
    _corrupt_canvas_seen: set[Path] = set()
    if _fdirs_audit:
        _seen_dp: set[Path] = set()
        for _fd in _fdirs_audit:
            if not _fd.is_dir():
                continue
            for _pp in sorted(_fd.rglob("*.png")):
                if _pp.is_file() and _pp.resolve() not in _seen_dp:
                    _seen_dp.add(_pp.resolve())
                    _discovered_dir_pngs.append(_pp.resolve())
            for _cj in sorted(_fd.rglob("*.canvas.json")):
                if not _cj.is_file():
                    continue
                try:
                    _cobj = json.loads(_cj.read_text(encoding="utf-8"))
                    if not isinstance(_cobj, dict):
                        raise ValueError(f"expected JSON object, got {type(_cobj).__name__}")
                    if isinstance(_cobj, dict):
                        _st_iw = str(_cobj.get("manifest_sha256") or "").strip().lower()
                        _clean_iw = {k: v for k, v in _cobj.items() if k not in ("manifest_sha256", "manifest_path")}
                        _calc_iw = hashlib.sha256(
                            json.dumps(_clean_iw, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                        ).hexdigest()
                        if len(_st_iw) == 64 and _calc_iw == _st_iw:
                            _tw = _cobj.get("target_width_in")
                            if isinstance(_tw, (int, float)) and not isinstance(_tw, bool) and math.isfinite(float(_tw)) and float(_tw) > 0:
                                _inferred_widths.append(float(_tw))
                except (OSError, json.JSONDecodeError, ValueError) as exc_cj:
                    _rcj = _cj.resolve()
                    if _rcj not in _corrupt_canvas_seen:
                        _corrupt_canvas_seen.add(_rcj)
                        all_findings.append({
                            "rule_code": "CORRUPT_CANVAS_SIDECAR",
                            "severity": "CRITICAL",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "line": 1,
                            "file": _cj.name,
                            "detail": f"Corrupt or unreadable canvas sidecar '{_cj.name}': {exc_cj}",
                        })
                    continue

    # v3.6.2: Ground target_width_in and host slide titles against real PPTX when --pptx is provided
    pptx_sync_report: dict[str, Any] | None = None
    if target_width_in is not None:
        eff_target_width = float(target_width_in)
    elif _inferred_widths:
        eff_target_width = (
            _inferred_widths[0]
            if (max(_inferred_widths) - min(_inferred_widths)) <= 1e-3
            else min(_inferred_widths)
        )
    else:
        eff_target_width = 9.2
    if pptx_path:
        from .image_forensics import verify_pptx_media_sync

        pptx_sync_report = verify_pptx_media_sync(pptx_path, figures_dir)
        gmin_w = pptx_sync_report.get("global_min_embedded_width_in")
        if isinstance(gmin_w, (int, float)) and float(gmin_w) > 0:
            eff_target_width = min(eff_target_width, float(gmin_w))
        for pf_px in pptx_sync_report.get("findings") or []:
            all_findings.append(
                {
                    "rule_code": str(pf_px.get("rule_code") or "PPTX_MEDIA_SYNC"),
                    "severity": str(pf_px.get("severity") or "CRITICAL"),
                    "line": 1,
                    "file": str(pf_px.get("file") or Path(pptx_path).name),
                    "detail": str(pf_px.get("detail") or ""),
                }
            )

    allowed_scope: str | None = None
    if evidence_bundle:
        eb_p = Path(evidence_bundle)
        if eb_p.is_file():
            try:
                eb_obj = json.loads(eb_p.read_text(encoding="utf-8"))
                if isinstance(eb_obj, dict):
                    dc_obj = eb_obj.get("design_constraints") if isinstance(eb_obj.get("design_constraints"), dict) else {}
                    raw_scope = eb_obj.get("allowed_claim_scope") or dc_obj.get("allowed_claim_scope")
                    if raw_scope:
                        allowed_scope = str(raw_scope).strip()
            except (OSError, json.JSONDecodeError, ValueError) as exc_eb:
                sys.stderr.write(f"[danqing.visual_hygiene] unreadable evidence_bundle '{eb_p}': {exc_eb}\n")
                all_findings.append({
                    "rule_code": "UNREADABLE_EVIDENCE_BUNDLE",
                    "severity": "WARNING",
                    "evidence_tier": "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT",
                    "line": 1,
                    "file": eb_p.name,
                    "detail": f"Could not read evidence_bundle '{eb_p}': {exc_eb}",
                })

    def _audit_one_script(sp: str | Path) -> dict[str, Any]:
        if Path(sp).suffix.lower() == ".r":
            return audit_r_plotting_script(sp, target_width_in=eff_target_width)
        return audit_plotting_script(sp, target_width_in=eff_target_width, allowed_claim_scope=allowed_scope)

    def _run_scripts_stage() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if not scripts:
            return [], []
        if not serial and len(scripts) >= 3:
            nw_s = min(len(scripts), max_workers if (max_workers and max_workers > 0) else min(8, os.cpu_count() or 4))
            with ThreadPoolExecutor(max_workers=max(1, nw_s)) as ex_s:
                s_reps = list(ex_s.map(_audit_one_script, scripts))
        else:
            s_reps = [_audit_one_script(sp) for sp in scripts]
        from .visual_forensics_v321 import audit_cross_script_cutpoint_switches

        cp_hits = list(audit_cross_script_cutpoint_switches(scripts))
        return s_reps, cp_hits

    def _run_images_stage() -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        raster_imgs = [ip for ip in images if Path(ip).suffix.lower() != ".svg"]
        if not raster_imgs:
            return None, []
        lum_r = audit_microscopy_luminance(
            raster_imgs,
            min_l=min_l,
            max_delta_l=max_delta_l,
            serial=serial,
            max_workers=max_workers,
        )
        if not serial and len(raster_imgs) >= 3:
            nw_m = min(len(raster_imgs), max_workers if (max_workers and max_workers > 0) else min(8, os.cpu_count() or 4))
            with ThreadPoolExecutor(max_workers=max(1, nw_m)) as ex_m:
                m_reps = list(ex_m.map(lambda ip: check_uncropped_multipanel_raster(ip, max_blank_frac=max_blank_frac), raster_imgs))
        else:
            m_reps = [check_uncropped_multipanel_raster(ip, max_blank_frac=max_blank_frac) for ip in raster_imgs]
        return lum_r, m_reps

    from .recipe_router import audit_recipe_whitelist

    if serial:
        script_reports, cp_hits_all = _run_scripts_stage()
        lum_report, margin_reports = _run_images_stage()
        provenance_report = (
            verify_figure_provenance_bundle(figures_dir, require_all=True, serial=True, max_workers=1)
            if figures_dir
            else None
        )
        recipe_wl = audit_recipe_whitelist(
            scan_paths=scripts,
            figures_dir=figures_dir,
            evidence_bundle=evidence_bundle,
        )
    else:
        with ThreadPoolExecutor(max_workers=4) as ex_top:
            f_scr = ex_top.submit(_run_scripts_stage)
            f_img = ex_top.submit(_run_images_stage)
            f_prov = (
                ex_top.submit(
                    verify_figure_provenance_bundle,
                    figures_dir,
                    require_all=True,
                    serial=False,
                    max_workers=max_workers,
                )
                if figures_dir
                else None
            )
            f_wl = ex_top.submit(
                audit_recipe_whitelist,
                scan_paths=scripts,
                figures_dir=figures_dir,
                evidence_bundle=evidence_bundle,
            )
            script_reports, cp_hits_all = f_scr.result()
            lum_report, margin_reports = f_img.result()
            provenance_report = f_prov.result() if f_prov is not None else None
            recipe_wl = f_wl.result()

    advisory_warnings_all: list[dict[str, Any]] = []
    for rep in script_reports:
        for rf in rep["findings"]:
            all_findings.append(rf)
            if str(rf.get("severity") or "").upper() == "WARNING":
                advisory_warnings_all.append(rf)

    for cp_hit in cp_hits_all:
        if not any(f.get("rule_code") == cp_hit["rule_code"] for f in all_findings):
            all_findings.append(cp_hit)

    if lum_report is not None:
        all_findings.extend(lum_report["findings"])
    for mr in margin_reports:
        all_findings.extend(mr["findings"])

    if provenance_report is not None:
        for pf in provenance_report["findings"]:
            if not any(
                f.get("rule_code") == pf.get("rule_code") and f.get("file") == pf.get("file")
                for f in all_findings
            ):
                all_findings.append(pf)
        # v3.3.1: Backfill missing or zero static script bold_ratio from measured vector PDF/SVG artifacts
        vbr = provenance_report.get("vector_bold_ratios") or {}
        if vbr and script_reports:
            vbr_by_stem = {Path(k).stem.lower(): v for k, v in vbr.items()}
            med_vbr = (provenance_report.get("bold_ratio_summary") or {}).get("median")
            for sr in script_reports:
                if sr.get("bold_ratio") in (None, 0.0):
                    s_stem = Path(str(sr.get("path") or "")).stem.lower()
                    matched = vbr_by_stem.get(s_stem)
                    if matched is None:
                        matched = next((v for k_s, v in vbr_by_stem.items() if k_s in s_stem or s_stem in k_s), None)
                    if matched is not None and matched.get("bold_ratio") is not None:
                        sr["bold_ratio"] = matched["bold_ratio"]
                        sr["bold_ratio_source"] = matched.get("source", "vector_backfill")
                    elif med_vbr is not None and float(med_vbr) > 0.0 and len(vbr) == 1:
                        sr["bold_ratio"] = med_vbr
                        sr["bold_ratio_source"] = "vector_bundle_backfill"

    for r_err in recipe_wl.get("errors") or []:
        all_findings.append(
            {
                "rule_code": str(r_err.get("code") or "UNKNOWN_DANQING_RECIPE_ID"),
                "severity": str(r_err.get("severity") or "CRITICAL"),
                "line": 1,
                "file": str((recipe_wl.get("sources") or {}).get(r_err.get("recipe_id", ""), ["bundle"])[0]),
                "detail": str(r_err.get("detail") or ""),
            }
        )

    # v3.6.2 / v3.7.0: PPTX-grounded projected font shrink & redundant inner English suptitle audit across multi-dir figures_dir canvases
    if pptx_sync_report is not None and _fdirs_audit:
        plate_min_w_map = dict(pptx_sync_report.get("plate_min_embedded_width") or {})
        slide_titles_map = dict(pptx_sync_report.get("slide_titles_by_num") or {})
        plate_to_slide_titles: dict[str, list[str]] = {}
        for ent_px in pptx_sync_report.get("entries") or []:
            sn_key = str(ent_px.get("slide_num"))
            st_list = slide_titles_map.get(sn_key) or []
            for mp_nm in ent_px.get("matched_plates") or []:
                plate_to_slide_titles.setdefault(mp_nm, []).extend(st_list)

        def _title_tokens(s: str) -> set[str]:
            stop = {"the", "and", "for", "with", "from", "into", "that", "this", "across", "over", "under", "via", "data", "fig", "figure"}
            return {w for w in re.findall(r"[a-z0-9]{3,}", s.lower()) if w not in stop}

        cj_paths_all = sorted({cp for fd in _fdirs_audit if fd.is_dir() for cp in fd.rglob("*.canvas.json")})
        for cj_p in cj_paths_all:
            if not cj_p.is_file():
                continue
            try:
                cj_obj = json.loads(cj_p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError) as exc_cj2:
                _rcj2 = cj_p.resolve()
                if _rcj2 not in _corrupt_canvas_seen:
                    _corrupt_canvas_seen.add(_rcj2)
                    all_findings.append({
                        "rule_code": "CORRUPT_CANVAS_SIDECAR",
                        "severity": "CRITICAL",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": cj_p.name,
                        "detail": f"Corrupt or unreadable canvas sidecar '{cj_p.name}': {exc_cj2}",
                    })
                continue
            if not isinstance(cj_obj, dict):
                continue
            out_nm = str(cj_obj.get("output_file") or cj_p.name.replace(".canvas.json", ""))
            # 1. PPTX real-width projected font shrink audit
            act_w = plate_min_w_map.get(out_nm)
            decl_w = cj_obj.get("target_width_in")
            fig_w = cj_obj.get("fig_width_in")
            min_eff = cj_obj.get("min_eff_pt_observed")
            if isinstance(act_w, (int, float)) and float(act_w) > 0:
                if isinstance(decl_w, (int, float)) and float(decl_w) > 0 and float(act_w) < float(decl_w) * 0.95:
                    all_findings.append(
                        {
                            "rule_code": "EMBEDDED_WIDTH_SMALLER_THAN_DECLARED",
                            "severity": "HIGH",
                            "line": 1,
                            "file": out_nm,
                            "detail": (
                                f"PPTX embeds '{out_nm}' at {float(act_w):.2f} in vs canvas-declared "
                                f"target_width_in={float(decl_w):.2f} in (>5% narrower)."
                            ),
                        }
                    )
                if isinstance(min_eff, (int, float)) and isinstance(decl_w, (int, float)) and float(decl_w) > 0:
                    proj_min = float(min_eff) * (float(act_w) / float(decl_w))
                    if proj_min < 7.0 - 1e-3:
                        all_findings.append(
                            {
                                "rule_code": "PROJECTED_FONT_BELOW_7PT_IN_PPTX",
                                "severity": "CRITICAL",
                                "line": 1,
                                "file": out_nm,
                                "projected_min_eff_pt": round(proj_min, 2),
                                "detail": (
                                    f"At real PPTX width {float(act_w):.2f} in, '{out_nm}' min projected font "
                                    f"shrinks to {proj_min:.2f} pt (< 7.0 pt floor)."
                                ),
                            }
                        )
            # 2. Redundant inner English main title (suptitle / top-band figure_text duplicating host PPTX slide title)
            host_titles = plate_to_slide_titles.get(out_nm) or []
            if host_titles:
                host_toks = set().union(*(_title_tokens(ht) for ht in host_titles)) if host_titles else set()
                for te in cj_obj.get("text_entries") or []:
                    if not isinstance(te, dict):
                        continue
                    role_t = str(te.get("role") or "")
                    txt_t = str(te.get("text") or "").strip()
                    raw_pt_t = float(te.get("raw_pt") or 0.0)
                    y_norm_t = te.get("y_norm")
                    is_inner_banner = (
                        role_t == "suptitle"
                        or (role_t == "figure_text" and raw_pt_t >= 10.0 and (y_norm_t is None or float(y_norm_t) >= 0.85))
                    )
                    if not is_inner_banner or len(txt_t) < 12:
                        continue
                    inner_toks = _title_tokens(txt_t)
                    if not inner_toks:
                        continue
                    jacc = len(inner_toks & host_toks) / float(max(1, len(inner_toks | host_toks)))
                    overlap_frac = len(inner_toks & host_toks) / float(max(1, min(len(inner_toks), len(host_toks))))
                    if jacc >= 0.35 or (len(inner_toks & host_toks) >= 3 and overlap_frac >= 0.50):
                        all_findings.append(
                            {
                                "rule_code": "REDUNDANT_INNER_SUPTITLE",
                                "severity": "HIGH",
                                "line": 1,
                                "file": out_nm,
                                "detail": (
                                    f"Inner English figure title {txt_t[:80]!r} duplicates host PPTX slide title "
                                    f"{host_titles[0][:80]!r} (remove redundant baked-in figure banner)."
                                ),
                            }
                        )
                        break

    # v4.0.0: Multi-panel 1.5 pt alignment audit + v4.0.5 leader-line crossing audit across `.canvas.json` manifests
    alignment_reports: list[dict[str, Any]] = []
    if _fdirs_audit:
        from .panel_alignment_v4 import audit_panel_alignment

        for cj_p in sorted({cp for fd in _fdirs_audit if fd.is_dir() for cp in fd.rglob("*.canvas.json")}):
            try:
                cj_data = json.loads(cj_p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError) as exc_cj3:
                _rcj3 = cj_p.resolve()
                if _rcj3 not in _corrupt_canvas_seen:
                    _corrupt_canvas_seen.add(_rcj3)
                    all_findings.append({
                        "rule_code": "CORRUPT_CANVAS_SIDECAR",
                        "severity": "CRITICAL",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": cj_p.name,
                        "detail": f"Corrupt or unreadable canvas sidecar '{cj_p.name}': {exc_cj3}",
                    })
                continue
            if not isinstance(cj_data, dict):
                _rcj3d = cj_p.resolve()
                if _rcj3d not in _corrupt_canvas_seen:
                    _corrupt_canvas_seen.add(_rcj3d)
                    all_findings.append({
                        "rule_code": "CORRUPT_CANVAS_SIDECAR",
                        "severity": "CRITICAL",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": cj_p.name,
                        "detail": f"Canvas sidecar '{cj_p.name}' must be a JSON object, got {type(cj_data).__name__}.",
                    })
                continue
            ll_segs = cj_data.get("leader_line_segments") or []
            if ll_segs:
                for lc_hit in detect_leader_line_crossings(ll_segs, endpoint_tol_px=3.0):
                    all_findings.append(
                        {
                            "rule_code": lc_hit["rule_code"],
                            "severity": lc_hit["severity"],
                            "evidence_tier": lc_hit["evidence_tier"],
                            "line": 1,
                            "file": str(cj_data.get("output_file") or cj_p.name),
                            "intersection_px": lc_hit["intersection_px"],
                            "detail": lc_hit["detail"],
                        }
                    )
            if len(cj_data.get("axes_geometries") or []) < 2:
                continue
            al_rep = audit_panel_alignment(cj_data, tolerance_pt=1.5)
            if al_rep.get("status") != "NOT AUDITABLE":
                alignment_reports.append({"file": cj_p.name, **al_rep})
                for af in al_rep.get("findings") or []:
                    all_findings.append(
                        {
                            "rule_code": str(af.get("rule_code") or "PANEL_ALIGNMENT"),
                            "severity": str(af.get("severity") or "HIGH"),
                            "line": 1,
                            "file": str(cj_data.get("output_file") or cj_p.name),
                            "detail": str(af.get("detail") or ""),
                        }
                    )

    # v5.2.0: Companion SVG checks (INVISIBLE_SAME_COLOR_HATCH [HIGH], unified 3-CVD Machado [HIGH/TIER1], SVG_ELBOW_CORNER_DISCONTINUITY [HIGH/TIER1])
    from .svg_canvas_forensics import audit_svg_elbow_corner_discontinuity, audit_svg_invisible_same_color_hatch

    def _audit_svg_palette_and_hatch(svg_p: Path, out_lbl: str) -> list[dict[str, Any]]:
        svg_hits: list[dict[str, Any]] = []
        svg_hits.extend(audit_svg_invisible_same_color_hatch(svg_p))
        svg_hits.extend(audit_svg_elbow_corner_discontinuity(svg_p))
        try:
            from .mcp_server import _inspect_figure_dict

            insp_d = _inspect_figure_dict(svg_p, page_index=0)
            diag_d = insp_d.get("diagnostics") or {}
            modes_vals = {
                "deutan": diag_d.get("min_de2000_deutan"),
                "protan": diag_d.get("min_de2000_protan"),
                "tritan": diag_d.get("min_de2000_tritan"),
            }
            failing_modes = {
                m: round(float(v), 2)
                for m, v in modes_vals.items()
                if isinstance(v, (int, float)) and float(v) < 8.0
            }
            if failing_modes:
                worst_m = min(failing_modes, key=lambda k: failing_modes[k])
                svg_hits.append(
                    {
                        "rule_code": "CVD_DEUTAN_UNSAFE_PALETTE",
                        "severity": "HIGH",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": out_lbl,
                        "worst_cvd_mode": worst_m,
                        "min_de2000": failing_modes[worst_m],
                        "min_de2000_deutan": modes_vals.get("deutan"),
                        "min_de2000_protan": modes_vals.get("protan"),
                        "min_de2000_tritan": modes_vals.get("tritan"),
                        "detail": (
                            f"Companion SVG '{svg_p.name}' fails Machado 3-CVD safety ({worst_m}): "
                            f"min_de2000={failing_modes[worst_m]:.2f} < 8.0 (modes={modes_vals})."
                        ),
                    }
                )
        except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
            svg_hits.append(
                {
                    "rule_code": "SVG_INSPECTION_ERROR",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": out_lbl,
                    "detail": f"Companion SVG '{svg_p.name}' failed inspection: {exc}",
                }
            )
        return svg_hits

    _xtick_checked_svgs: set[Path] = set()
    _svg_extra_checked: set[Path] = set()
    if _fdirs_audit:
        from .visual_forensics_v321 import (
            audit_canvas_footnote_and_inference_labels,
            audit_xtick_label_collisions,
        )

        cj_warn_paths = sorted({cp for fd in _fdirs_audit if fd.is_dir() for cp in fd.rglob("*.canvas.json")})
        for cj_p in cj_warn_paths:
            if not cj_p.is_file():
                continue
            try:
                cj_data_w = json.loads(cj_p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError) as exc_cj4:
                _rcj4 = cj_p.resolve()
                if _rcj4 not in _corrupt_canvas_seen:
                    _corrupt_canvas_seen.add(_rcj4)
                    all_findings.append({
                        "rule_code": "CORRUPT_CANVAS_SIDECAR",
                        "severity": "CRITICAL",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": cj_p.name,
                        "detail": f"Corrupt or unreadable canvas sidecar '{cj_p.name}': {exc_cj4}",
                    })
                continue
            if not isinstance(cj_data_w, dict):
                _rcj4d = cj_p.resolve()
                if _rcj4d not in _corrupt_canvas_seen:
                    _corrupt_canvas_seen.add(_rcj4d)
                    all_findings.append({
                        "rule_code": "CORRUPT_CANVAS_SIDECAR",
                        "severity": "CRITICAL",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "line": 1,
                        "file": cj_p.name,
                        "detail": f"Canvas sidecar '{cj_p.name}' must be a JSON object, got {type(cj_data_w).__name__}.",
                    })
                continue
            entries_w = cj_data_w.get("text_entries") or cj_data_w.get("canvas_strings") or []
            fig_h_in = cj_data_w.get("fig_height_in")
            max_h_pt_w = float(fig_h_in) * 72.0 if isinstance(fig_h_in, (int, float)) and float(fig_h_in) > 0 else None
            out_fname = str(cj_data_w.get("output_file") or cj_p.name)
            w_hits = audit_canvas_footnote_and_inference_labels(
                entries_w,
                max_h_pt=max_h_pt_w,
                file_name=out_fname,
            )
            stem_base = cj_p.name[:-len(".png.canvas.json")] if cj_p.name.endswith(".png.canvas.json") else cj_p.name.replace(".canvas.json", "")
            comp_svg = cj_p.parent / f"{stem_base}.svg"
            if comp_svg.is_file():
                _xtick_checked_svgs.add(comp_svg.resolve())
                w_hits.extend(audit_xtick_label_collisions(svg_path=comp_svg, file_name=out_fname))
                if comp_svg.resolve() not in _svg_extra_checked:
                    _svg_extra_checked.add(comp_svg.resolve())
                    for sh in _audit_svg_palette_and_hatch(comp_svg, out_fname):
                        if str(sh.get("severity") or "").upper() == "WARNING":
                            advisory_warnings_all.append(sh)
                        all_findings.append(sh)
            elif entries_w:
                w_hits.extend(audit_xtick_label_collisions(text_records=entries_w, file_name=out_fname))
            advisory_warnings_all.extend(w_hits)
            all_findings.extend(w_hits)
    if images:
        from .visual_forensics_v321 import audit_xtick_label_collisions

        for img_raw in images:
            ip = Path(img_raw)
            comp_svg_i = ip if ip.suffix.lower() == ".svg" else ip.with_suffix(".svg")
            if comp_svg_i.is_file():
                rsvg = comp_svg_i.resolve()
                if rsvg not in _xtick_checked_svgs:
                    _xtick_checked_svgs.add(rsvg)
                    xt_hits = audit_xtick_label_collisions(svg_path=comp_svg_i, file_name=ip.name)
                    advisory_warnings_all.extend(xt_hits)
                    all_findings.extend(xt_hits)
                if rsvg not in _svg_extra_checked:
                    _svg_extra_checked.add(rsvg)
                    for sh in _audit_svg_palette_and_hatch(comp_svg_i, ip.name):
                        if str(sh.get("severity") or "").upper() == "WARNING":
                            advisory_warnings_all.append(sh)
                        all_findings.append(sh)

    # v5.1.0: Evaluate companion *.scene_graph.v1.json via declarative visual rule registry (fail-closed on corrupt/tampered JSON)
    from .rules import evaluate_scene_graph, list_registered_visual_rules
    from .scene_graph_v5 import verify_scene_graph_integrity

    _visual_rules_executed: set[str] = set(list_registered_visual_rules(stage="scene_graph"))
    _sg_paths_seen: set[Path] = set()
    _sg_candidates: list[Path] = []
    if _fdirs_audit:
        for fd in _fdirs_audit:
            if fd.is_dir():
                _sg_candidates.extend(sorted(fd.rglob("*.scene_graph.v1.json")))
    for img_raw in images:
        ip = Path(img_raw)
        cand_sg = ip.with_name(f"{ip.stem}.scene_graph.v1.json")
        if cand_sg.is_file():
            _sg_candidates.append(cand_sg)
    scene_graph_audits: list[dict[str, Any]] = []
    _sg_dicts_loaded: list[dict[str, Any]] = []
    for sg_p in _sg_candidates:
        rsg = sg_p.resolve()
        if rsg in _sg_paths_seen or not sg_p.is_file():
            continue
        _sg_paths_seen.add(rsg)
        try:
            sg_data = json.loads(sg_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            all_findings.append({
                "rule_code": "SCENE_GRAPH_CORRUPT_OR_INVALID",
                "severity": "CRITICAL",
                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                "line": 1,
                "file": sg_p.name,
                "detail": f"Corrupted or unreadable scene_graph '{sg_p.name}': {exc}",
            })
            continue
        if not isinstance(sg_data, dict):
            all_findings.append({
                "rule_code": "SCENE_GRAPH_CORRUPT_OR_INVALID",
                "severity": "CRITICAL",
                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                "line": 1,
                "file": sg_p.name,
                "detail": f"Scene graph '{sg_p.name}' must be a JSON object.",
            })
            continue
        out_fname_sg = str(sg_data.get("output_file") or "").strip()
        out_cand_sg = (sg_p.parent / out_fname_sg) if out_fname_sg else None
        sg_errs = verify_scene_graph_integrity(
            sg_data,
            require_art_keys=True,
            output_path=out_cand_sg if (out_cand_sg is not None and out_cand_sg.is_file()) else None,
        )
        if sg_errs:
            all_findings.append({
                "rule_code": "SCENE_GRAPH_INTEGRITY_FAILED",
                "severity": "CRITICAL",
                "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                "line": 1,
                "file": sg_p.name,
                "detail": f"Scene graph '{sg_p.name}' failed integrity check: {'; '.join(sg_errs)}",
            })
            continue
        _sg_dicts_loaded.append(sg_data)
        _svg_cand = sg_p.with_name(sg_p.name.replace(".scene_graph.v1.json", ".svg"))
        if not _svg_cand.is_file() and out_cand_sg is not None:
            _svg_cand = out_cand_sg.with_suffix(".svg")
        sg_rep = evaluate_scene_graph(
            sg_data,
            file_name=str(sg_data.get("output_file") or sg_p.name),
            svg_path=str(_svg_cand) if _svg_cand.is_file() else "",
        )
        _visual_rules_executed.update(sg_rep.get("rules_executed") or [])
        scene_graph_audits.append({"file": sg_p.name, **sg_rep})
        for sg_f in sg_rep.get("findings") or []:
            if str(sg_f.get("severity") or "").upper() == "WARNING":
                advisory_warnings_all.append(sg_f)
            all_findings.append(sg_f)

    # v5.0.1: Evaluate deck-level art-direction & anti-monotony rules (0 orphan rules)
    from .rules import evaluate_deck_scene_graphs

    deck_art_direction = evaluate_deck_scene_graphs(
        _sg_dicts_loaded,
        figures_dir=str(figures_dir or ""),
    )
    _visual_rules_executed.update(deck_art_direction.get("rules_executed") or [])
    for dk_f in deck_art_direction.get("findings") or []:
        if str(dk_f.get("severity") or "").upper() == "WARNING":
            advisory_warnings_all.append(dk_f)
        all_findings.append(dk_f)

    blocking_findings = [
        f for f in all_findings if str(f.get("severity") or "HIGH").upper() != "WARNING"
    ]
    passed = len(blocking_findings) == 0
    out: dict[str, Any] = {
        "verdict": "VISUAL-CLEAN" if passed else "VISUAL-REJECTED",
        "passed": passed,
        "target_width_in": float(eff_target_width),
        "scripts_audited": script_reports,
        "images_audited": [str(Path(i).expanduser().resolve()) for i in images] if images else [str(p) for p in _discovered_dir_pngs],
        "microscopy_luminance": lum_report,
        "raster_margin_checks": margin_reports,
        "danqing_recipe_whitelist": recipe_wl,
        "panel_alignment_audits": alignment_reports,
        "scene_graph_audits": scene_graph_audits,
        "deck_art_direction": deck_art_direction,
        "visual_rules_executed": sorted(_visual_rules_executed),
        "warning_count": len(advisory_warnings_all),
        "advisory_warnings": advisory_warnings_all,
        "total_findings": len(all_findings),
        "findings": all_findings,
    }
    if pptx_sync_report is not None:
        out["pptx_sync_report"] = {k: v for k, v in pptx_sync_report.items() if k != "entries"}
    if provenance_report is not None:
        out["provenance_verification"] = provenance_report
        out["bold_ratio_summary"] = provenance_report.get("bold_ratio_summary")
    return out


DEFAULT_LABEL_GLOSSARY_PATH = (
    Path(__file__).resolve().parent / "data" / "label_glossary_default.json"
)

_NOMENCLATURE_SNAKE_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b")
_NOMENCLATURE_PREFIX_RE = re.compile(
    r"(?:^|\b)(?:Stage\s+\d+[A-Za-z]?(?:\s+Controls?)?:|Bio-\d+:|Control\s+[A-Z]:|Track\s+[A-Za-z0-9]+:|Step\s+[A-Za-z]\d+:)",
    re.IGNORECASE,
)
_NOMENCLATURE_ASCII_OP_RE = re.compile(r"(?:->|<-|>=|<=)")
_NOMENCLATURE_RAW_P_RE = re.compile(
    r"\b(?:p_adj|padj|p_val|pval|fdr)\s*=\s*[-+]?\d*\.?\d+|\bPadj=[-+]?\d*\.?\d+|\bp\s*<\s*0\.\d+\*+"
)
_JOURNAL_PROFILES = {"P3_JOURNAL_PRINT_FIG", "P4_FULL_MANUSCRIPT"}


def load_label_glossary(glossary: dict[str, str] | str | Path | None = None) -> dict[str, str]:
    """Load default LABEL_GLOSSARY.json merged with any project-specific dictionary or JSON path."""
    merged: dict[str, str] = {}
    if DEFAULT_LABEL_GLOSSARY_PATH.exists():
        raw = json.loads(DEFAULT_LABEL_GLOSSARY_PATH.read_text(encoding="utf-8"))
        for k, v in (raw.get("replacements") or raw).items():
            if isinstance(v, str):
                merged[str(k)] = v
    if isinstance(glossary, dict):
        merged.update({str(k): str(v) for k, v in glossary.items()})
    elif isinstance(glossary, (str, Path)):
        gp = Path(glossary)
        if gp.exists():
            raw = json.loads(gp.read_text(encoding="utf-8"))
            src = raw.get("replacements") if isinstance(raw.get("replacements"), dict) else raw
            for k, v in (src or {}).items():
                if isinstance(v, str):
                    merged[str(k)] = v
    return merged


def _humanize_identifier(token: str, glossary: dict[str, str]) -> str:
    if token in glossary:
        return glossary[token]
    return re.sub(r"_+", " ", token).strip()


def check_publication_nomenclature(
    strings: Sequence[str],
    *,
    glossary: dict[str, str] | str | Path | None = None,
    profile: str = "P3_JOURNAL_PRINT_FIG",
    file_name: str = "<canvas>",
) -> dict[str, Any]:
    """Enforce publication de-codeification: block snake_case, workflow prefixes, ASCII ops & raw p_adj=."""
    prof_up = str(profile or "P3_JOURNAL_PRINT_FIG").strip().upper()
    active_glossary = load_label_glossary(glossary)
    findings: list[dict[str, Any]] = []
    if prof_up not in _JOURNAL_PROFILES:
        return {
            "schema_version": "danqing.nomenclature.v1.0",
            "profile": prof_up,
            "enforced": False,
            "passed": True,
            "finding_count": 0,
            "findings": [],
        }

    for idx, raw_s in enumerate(strings, start=1):
        txt = str(raw_s or "").strip()
        if not txt:
            continue

        for m in _NOMENCLATURE_SNAKE_RE.finditer(txt):
            tok = m.group(0)
            # Exempt panel/sample numeric indices if clean? No, on publication figures snake_case is unwanted;
            # keep explicit chemical/formula underscores with digits-only exempt if needed, flag raw identifiers.
            suggestion = _humanize_identifier(tok, active_glossary)
            findings.append({
                "rule_code": "NOMENCLATURE_RAW_SNAKE_CASE",
                "severity": "HIGH",
                "line": idx,
                "file": file_name,
                "token": tok,
                "suggested_replacement": suggestion,
                "detail": f"Raw identifier '{tok}' in canvas string {txt!r}; replace with '{suggestion}'.",
            })

        m_pref = _NOMENCLATURE_PREFIX_RE.search(txt)
        if m_pref:
            findings.append({
                "rule_code": "NOMENCLATURE_PIPELINE_STAGE_PREFIX",
                "severity": "HIGH",
                "line": idx,
                "file": file_name,
                "token": m_pref.group(0),
                "suggested_replacement": re.sub(_NOMENCLATURE_PREFIX_RE, "", txt).strip(),
                "detail": f"Internal workflow prefix {m_pref.group(0)!r} in {txt!r}; rewrite as clean scientific title.",
            })

        m_op = _NOMENCLATURE_ASCII_OP_RE.search(txt)
        if m_op:
            op_map = {"->": "→", "<-": "←", ">=": "≥", "<=": "≤"}
            tok = m_op.group(0)
            findings.append({
                "rule_code": "NOMENCLATURE_ASCII_OPERATOR",
                "severity": "MEDIUM",
                "line": idx,
                "file": file_name,
                "token": tok,
                "suggested_replacement": op_map.get(tok, tok),
                "detail": f"ASCII operator {tok!r} in {txt!r}; use typographic Unicode symbol {op_map.get(tok, tok)!r}.",
            })

        m_p = _NOMENCLATURE_RAW_P_RE.search(txt)
        if m_p:
            tok = m_p.group(0)
            findings.append({
                "rule_code": "NOMENCLATURE_RAW_PVALUE_SYNTAX",
                "severity": "MEDIUM",
                "line": idx,
                "file": file_name,
                "token": tok,
                "suggested_replacement": "Padj = ... / P < ...",
                "detail": f"Unformatted statistical literal {tok!r} in {txt!r}; use journal Padj / P notation.",
            })

    return {
        "schema_version": "danqing.nomenclature.v1.0",
        "profile": prof_up,
        "enforced": True,
        "passed": len(findings) == 0,
        "finding_count": len(findings),
        "findings": findings,
    }
