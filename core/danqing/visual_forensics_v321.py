"""Danqing v3.2.1 TSV-Aware & AST Visual Forensic Oracles (Zero-False-Positive General Rules)."""
from __future__ import annotations

import ast
import csv
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Sequence

_PROJECT_TABLE_INDEX_CACHE: dict[Path, dict[str, Path]] = {}

_POS_CONFIRM_HEX_RE = re.compile(
    r"(?i)(?:#4f9a8a|#1e4d45|#3e8478|#4a749f|#2a9d8f|#2b59c3|#1b9e77|#009e73|"
    r"#16a34a|#10b981|#22c55e|#3b7a57|#00a087|#3c5488|\bgreen\b|\bteal\b|\bconfirmed\b)"
)
_RED_ARC_HEX_RE = re.compile(
    r"(?i)(?:#b94a48|#c25b50|#b83935|#d64045|#dc2626|#ef4444|#e64b35|\bcrimson\b|\bred\b)"
)
_OPP_DISCLOSE_RE = re.compile(
    r"(?i)(?:\bopp\.?\b|\bopposite\b|\brefuted\b|\breversed?\b|\binverted?\b|\bdiscordant\b|sign_match)"
)
_INTERNAL_ACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ASK_ACTION_ITEM", re.compile(r"\bAsk\s*:\s*\S+")),
    ("ZERO_COST_EHR", re.compile(r"(?i)\b0-cost\s+EHR\b")),
    ("DEMOTED_FROM_FIG", re.compile(r"(?i)\bdemoted\s+from\s+(?:Main\s+|ED\s+)?Fig")),
    ("TODO_TBD_MARKER", re.compile(r"\b(?:TODO|TBD|FIXME)\b")),
    ("INTERNAL_CLINICIAN_TAG", re.compile(r"\(\s*Dr\.\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s*\)")),
)
_CAUSAL_OVERCLAIM_RE = re.compile(
    r"(?i)(?:\bgoverns\b|\bexclusively\s+shatters\b|\bcausal\s+proof\b|"
    r"\bproves\s+causality\b|\bdrives\s+survival\b|\bresolves\s+(?:the\s+)?(?:paradox|mechanism|survival)\b)"
)

# v3.3.1: Dual distinct statistical metric detection on a single axis/colorbar label
_AXIS_METRIC_EXPLICIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("COHENS_D", re.compile(r"(?i)\bcohen['’]?s?\s*d\b")),
    ("HEDGES_G", re.compile(r"(?i)\bhedges['’]?s?\s*g\b")),
    ("SPEARMAN_RHO", re.compile(r"(?i)\bspearman(?:['’]s)?(?:\s*(?:rho|ρ|r))?\b|\brho\b|ρ")),
    ("PEARSON_R", re.compile(r"(?i)\bpearson(?:['’]s)?(?:\s*r)?\b")),
    ("HAZARD_RATIO", re.compile(r"(?i:\bhazard\s+ratio\b)|\b(?:a?HR)\b")),
    ("ODDS_RATIO", re.compile(r"(?i:\bodds\s+ratio\b)|\b(?:a?OR|mOR)\b")),
    ("LOG2FC", re.compile(r"(?i)\blog2?\s*_?\s*fc\b|\blog2?\s+fold[\s-]+change\b")),
    ("AUROC_CINDEX", re.compile(r"(?i)\bauroc\b|\bc[- ]index\b")),
    ("NES", re.compile(r"\bNES\b|(?i:\bnormalized\s+enrichment\s+score\b)")),
    ("BETA_SLOPE", re.compile(r"(?i)\b(?:cox|glm|lm|regression|standardized)\s+(?:beta|β)\b")),
)
_AXIS_DG_SHORTHAND_CONTEXT_RE = re.compile(
    r"(?:blood|serum|plasma|pbmc|peripheral|tumor|tumour|tissue|baseline|post|pre|bulk|spatial|discovery|validation|cohort\s*[a-z0-9]?)"
    r"\s+d\s*(?:/|vs\.?|&|\+|,|\||and)\s*"
    r"(?:blood|serum|plasma|pbmc|peripheral|tumor|tumour|tissue|baseline|post|pre|bulk|spatial|discovery|validation|cohort\s*[a-z0-9]?)?"
    r"\s*g(?=$|[\s)\],;:])",
    re.VERBOSE,
)
_AXIS_GD_SHORTHAND_CONTEXT_RE = re.compile(
    r"(?:blood|serum|plasma|pbmc|peripheral|tumor|tumour|tissue|baseline|post|pre|bulk|spatial|discovery|validation|cohort\s*[a-z0-9]?)"
    r"\s+g\s*(?:/|vs\.?|&|\+|,|\||and)\s*"
    r"(?:blood|serum|plasma|pbmc|peripheral|tumor|tumour|tissue|baseline|post|pre|bulk|spatial|discovery|validation|cohort\s*[a-z0-9]?)?"
    r"\s*d(?=$|[\s)\],;:])",
    re.VERBOSE,
)
_AXIS_BARE_DG_SLASH_RE = re.compile(
    r"(?:^|[\s(\[/])(?:d\s*/\s*g|g\s*/\s*d)(?=$|[\s)\],;:])"
)
_AXIS_EFFECT_CTX_RE = re.compile(
    r"(?i)(?:effect|size|smd|standardi[sz]ed|cohen|hedges|blood|tumor|tumour|cohort|meta|forest|ci\b)"
)


def detect_mixed_metric_axis_label(label_text: str) -> tuple[str, str] | None:
    """Detect two distinct statistical effect-size/association metric families on a single axis label.

    Returns a sorted ``(family_a, family_b)`` pair when mixed metrics are detected (e.g.
    ``"Cohen's d / Hedges' g"``, ``"blood d / tumor g"``, ``"Hedges' g / Spearman ρ"``,
    ``"OR / HR"``), or ``None`` for homogeneous / non-metric biological labels.
    """
    txt = str(label_text or "").strip()
    if not txt:
        return None
    found: list[str] = []
    for fam, pat in _AXIS_METRIC_EXPLICIT_PATTERNS:
        if pat.search(txt) and fam not in found:
            found.append(fam)
    if len(found) >= 2:
        pair = sorted(found[:2])
        return (pair[0], pair[1])

    # Case-sensitive shorthand detection for lowercase `d` vs `g` (avoids Vitamin D, IgD/IgG, Stage D, Grade G)
    if _AXIS_DG_SHORTHAND_CONTEXT_RE.search(txt) or _AXIS_GD_SHORTHAND_CONTEXT_RE.search(txt):
        return ("COHENS_D", "HEDGES_G")
    if _AXIS_BARE_DG_SLASH_RE.search(txt) and _AXIS_EFFECT_CTX_RE.search(txt):
        return ("COHENS_D", "HEDGES_G")
    # Mixed shorthand: explicit Cohen's d + bare contextual g, or explicit Hedges' g + bare contextual d
    if "HEDGES_G" in found and re.search(
        r"(?:blood|serum|plasma|pbmc|peripheral|tumor|tumour|tissue|baseline|post|pre)\s+d(?=$|[\s)\],;:/])",
        txt,
    ):
        return ("COHENS_D", "HEDGES_G")
    if "COHENS_D" in found and re.search(
        r"(?:blood|serum|plasma|pbmc|peripheral|tumor|tumour|tissue|baseline|post|pre)\s+g(?=$|[\s)\],;:/])",
        txt,
    ):
        return ("COHENS_D", "HEDGES_G")
    return None


def _to_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"na", "nan", "none", "null", "inf", "-inf"}:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _find_project_root(start: Path) -> Path | None:
    cur = start.resolve()
    if cur.is_file():
        cur = cur.parent
    for anc in [cur, *cur.parents]:
        if (anc / "00_governance").is_dir() or (anc / "results").is_dir():
            return anc
        if (anc / ".git").exists():
            return anc
    return None


def _index_project_tables(proj_root: Path) -> dict[str, Path]:
    proj_res = proj_root.resolve()
    cached = _PROJECT_TABLE_INDEX_CACHE.get(proj_res)
    if cached is not None:
        return cached
    idx: dict[str, Path] = {}
    skip_dirs = {".git", "__pycache__", ".venv", "node_modules", "tests", "99_archive_superseded", "archive", "backup"}
    for cur_s, dnames, fnames in os.walk(str(proj_res)):
        dnames[:] = [
            d for d in sorted(dnames)
            if d not in skip_dirs and not d.startswith("99_archive") and not d.startswith(".")
        ]
        cur_p = Path(cur_s)
        for fn in sorted(fnames):
            low = fn.lower()
            if not (low.endswith(".tsv") or low.endswith(".csv")):
                continue
            fp = cur_p / fn
            # Prefer results/ and 00_governance/ over older copies
            if fn not in idx or ("results" in fp.parts and "results" not in idx[fn].parts):
                idx[fn] = fp
    _PROJECT_TABLE_INDEX_CACHE[proj_res] = idx
    return idx


def resolve_referenced_tables(src: str, script_path: Path) -> list[tuple[str, Path]]:
    """Resolve CSV/TSV filenames referenced in a plotting script across local & project dirs."""
    base_dir = script_path.resolve().parent
    proj_root = _find_project_root(script_path)
    proj_idx = _index_project_tables(proj_root) if proj_root is not None else {}

    out: list[tuple[str, Path]] = []
    seen_rel: set[str] = set()
    for m in re.finditer(r"""["']([^"'\n]+\.(?:csv|tsv))["']""", src):
        rel = m.group(1).strip()
        if not rel or rel in seen_rel:
            continue
        seen_rel.add(rel)
        cand = Path(rel)
        if cand.is_absolute() and cand.is_file():
            out.append((rel, cand.resolve()))
            continue
        local_c = (base_dir / rel).resolve()
        if local_c.is_file():
            out.append((rel, local_c))
            continue
        if proj_root is not None:
            proj_c = (proj_root / rel).resolve()
            if proj_c.is_file():
                out.append((rel, proj_c))
                continue
        bn = Path(rel).name
        if bn in proj_idx and proj_idx[bn].is_file():
            out.append((rel, proj_idx[bn].resolve()))
    return out


def _read_table(fp: Path, max_rows: int = 2000) -> tuple[list[str], list[dict[str, str]]]:
    delim = "\t" if fp.suffix.lower() == ".tsv" else ","
    try:
        with fp.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            # v3.7.0 (T-FP-03 / DANQING-003): Skip leading '#' comment headers and blank lines
            data_lines = [ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
            if not data_lines:
                return [], []
            rdr = csv.DictReader(data_lines, delimiter=delim)
            fields = [str(f) for f in (rdr.fieldnames or []) if f]
            rows: list[dict[str, str]] = []
            for i, row in enumerate(rdr):
                if i >= max_rows:
                    break
                rows.append({str(k): ("" if v is None else str(v)) for k, v in row.items() if k is not None})
            return fields, rows
    except OSError:
        return [], []


def _extract_scopes(tree: ast.AST, lines: list[str]) -> list[tuple[str, ast.AST, int, int, str]]:
    """Return list of (scope_name, ast_node, start_line, end_line, source_slice)."""
    scopes: list[tuple[str, ast.AST, int, int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            s_ln = getattr(node, "lineno", 1)
            e_ln = getattr(node, "end_lineno", s_ln) or s_ln
            scopes.append((node.name, node, s_ln, e_ln, "\n".join(lines[s_ln - 1: e_ln])))
    if not scopes:
        scopes.append(("<module>", tree, 1, len(lines), "\n".join(lines)))
    return scopes


def _is_numeric_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) and isinstance(node.operand, ast.Constant):
        return isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool)
    return False


def _has_large_additive_offset(node: ast.AST) -> tuple[bool, str]:
    """Detect additive constant >= 1.0 on a quantitative variable (e.g. yv + 5.0, min(yv + 5.0, 97.0))."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Add, ast.Sub)):
            left, right = sub.left, sub.right
            const_v = None
            var_side = None
            if isinstance(right, ast.Constant) and isinstance(right.value, (int, float)) and not isinstance(right.value, bool):
                const_v = float(right.value)
                var_side = left
            elif isinstance(left, ast.Constant) and isinstance(left.value, (int, float)) and not isinstance(left.value, bool):
                # Exempt standard complement expressions like 100.0 - pct or 1.0 - prob
                if isinstance(sub.op, ast.Sub) and float(left.value) in (1.0, 100.0):
                    continue
                const_v = float(left.value)
                var_side = right
            if const_v is not None and abs(const_v) >= 1.0 and var_side is not None:
                # Must involve a non-index data variable (not loop index i/j/idx/row/col/len)
                var_names = [n.id for n in ast.walk(var_side) if isinstance(n, ast.Name)]
                if var_names and not all(
                    v.lower() in {"i", "j", "k", "idx", "row", "col", "n", "len", "x_pos", "y_pos", "pos", "ys", "xs", "xi", "yi"}
                    for v in var_names
                ):
                    try:
                        expr_s = ast.unparse(sub)
                    except Exception:
                        expr_s = f"var + {const_v}"
                    return True, expr_s
    return False, ""


def audit_script_v321_semantics(
    src: str,
    tree: ast.AST,
    script_path: Path,
    plot_strings: Sequence[tuple[int, str]],
    *,
    allowed_claim_scope: str | None = None,
    allow_bare_savefig: bool = False,
) -> list[dict[str, Any]]:
    """Run all Danqing v3.2.1 TSV-aware and AST visual semantic honesty checks."""
    findings: list[dict[str, Any]] = []
    fname = script_path.name
    lines = src.splitlines()
    scopes = _extract_scopes(tree, lines)

    # Resolve referenced TSV/CSV tables once
    resolved_tables = resolve_referenced_tables(src, script_path)
    loaded_tables: dict[str, tuple[Path, list[str], list[dict[str, str]]]] = {}
    for rel, fp in resolved_tables:
        flds, rws = _read_table(fp)
        if flds and rws:
            loaded_tables[rel] = (fp, flds, rws)
            loaded_tables[fp.name] = (fp, flds, rws)

    # ------------------------------------------------------------------
    # 1. INTERNAL_ACTION_ITEM_ON_FIGURE (CRITICAL) — plot strings + inline SVG literals
    # ------------------------------------------------------------------
    if "# INTERNAL_ACTION_EXEMPT:" not in src:
        seen_act: set[tuple[int, str]] = set()
        # Collect all string constants inside plotting calls + long SVG/HTML template strings
        cand_strs: list[tuple[int, str]] = list(plot_strings)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                sv = node.value
                if any(tok in sv for tok in ("Ask:", "0-cost EHR", "demoted from", "Dr. ", "<text", "TODO", "TBD")):
                    cand_strs.append((getattr(node, "lineno", 1), sv))
            elif isinstance(node, ast.JoinedStr):
                parts = []
                for v in node.values:
                    if isinstance(v, ast.Constant) and isinstance(v.value, str):
                        parts.append(v.value)
                joined = "".join(parts)
                if joined and any(tok in joined for tok in ("Ask:", "0-cost EHR", "demoted from", "Dr. ", "<text", "TODO", "TBD")):
                    cand_strs.append((getattr(node, "lineno", 1), joined))
        for ln_s, txt_s in cand_strs:
            # Skip docstrings / comments-like module headers and pure file paths
            if ln_s <= 25 and ('"""' in lines[max(0, ln_s - 1)] or txt_s.count("\n") >= 4 and "<svg" not in txt_s.lower() and "<text" not in txt_s.lower()):
                continue
            for tok_nm, pat in _INTERNAL_ACTION_PATTERNS:
                m_act = pat.search(txt_s)
                if m_act and (ln_s, tok_nm) not in seen_act:
                    seen_act.add((ln_s, tok_nm))
                    findings.append(
                        {
                            "rule_code": "INTERNAL_ACTION_ITEM_ON_FIGURE",
                            "severity": "CRITICAL",
                            "line": ln_s,
                            "file": fname,
                            "token": tok_nm,
                            "detail": (
                                f"Internal action/editorial token {m_act.group(0)!r} rendered on publication figure "
                                f"in '{fname}:{ln_s}'; remove internal asks/editorial notes from figure canvas."
                            ),
                        }
                    )

    # ------------------------------------------------------------------
    # 2. OBSERVATIONAL_CAUSAL_OVERCLAIM (CRITICAL when allowed_claim_scope == ASSOCIATIVE)
    # ------------------------------------------------------------------
    if allowed_claim_scope and str(allowed_claim_scope).strip().upper() == "ASSOCIATIVE":
        if "# CAUSAL_IDENTIFICATION_VERIFIED:" not in src:
            seen_c_ln: set[int] = set()
            for ln_s, txt_s in plot_strings:
                m_co = _CAUSAL_OVERCLAIM_RE.search(txt_s)
                if m_co and ln_s not in seen_c_ln:
                    seen_c_ln.add(ln_s)
                    findings.append(
                        {
                            "rule_code": "OBSERVATIONAL_CAUSAL_OVERCLAIM",
                            "severity": "CRITICAL",
                            "line": ln_s,
                            "file": fname,
                            "detail": (
                                f"Causal overclaim {m_co.group(0)!r} on figure canvas contradicts "
                                "evidence_bundle allowed_claim_scope='ASSOCIATIVE'."
                            ),
                        }
                    )

    # ------------------------------------------------------------------
    # 3. HARDCODED_LITERAL_IN_BIND_CLAIM (CRITICAL)
    # ------------------------------------------------------------------
    if "# BIND_CLAIM_LITERAL_VERIFIED:" not in src:
        bc_lit_lines: list[int] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn_nm = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                if fn_nm == "bind_claim":
                    ln_bc = getattr(node, "lineno", 1)
                    if "# BIND_CLAIM_LITERAL_VERIFIED:" in (lines[ln_bc - 1] if 1 <= ln_bc <= len(lines) else ""):
                        continue
                    for kw in node.keywords:
                        if kw.arg == "value" and _is_numeric_literal(kw.value):
                            bc_lit_lines.append(ln_bc)
                            break
        if bc_lit_lines:
            findings.append(
                {
                    "rule_code": "HARDCODED_LITERAL_IN_BIND_CLAIM",
                    "severity": "CRITICAL",
                    "line": bc_lit_lines[0],
                    "file": fname,
                    "literal_count": len(bc_lit_lines),
                    "detail": (
                        f"{len(bc_lit_lines)} bind_claim() call(s) (first at line {bc_lit_lines[0]}) pass hardcoded "
                        "numeric literal to value= instead of binding a TSV/DataFrame/Ledger variable."
                    ),
                }
            )

    # ------------------------------------------------------------------
    # 4. Extended HARDCODED_SYNTHETIC_SE_FORMULA (se_g / se_d / se_anc & unparenthesized rationals)
    #    + SMALL_N_NORMAL_Z_CI (HIGH)
    # ------------------------------------------------------------------
    _ext_se_var_rx = re.compile(r"(?i)^se_[a-z0-9]+$")
    _all_se_var_rx = re.compile(r"(?i)^(?:se|sem|std_err|stderr|se_[a-z0-9]+|[a-z0-9_]+_se)$")
    if "# EMPIRICAL_SE_VERIFIED:" not in src and "# SIMULATION_ONLY:" not in src:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                tgt_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if any(_ext_se_var_rx.match(tn) for tn in tgt_names):
                    rhs_src = ast.unparse(node.value) if hasattr(ast, "unparse") else ""
                    if re.search(
                        r"sqrt\s*\(\s*\d+(?:\.\d+)?\s*/\s*(?:\([^)]+\)|\d+(?:\.\d+)?)\s*\+\s*[^)]*\*\*\s*2\s*/\s*\d+(?:\.\d+)?\s*\)",
                        rhs_src,
                    ):
                        findings.append(
                            {
                                "rule_code": "HARDCODED_SYNTHETIC_SE_FORMULA",
                                "severity": "CRITICAL",
                                "line": getattr(node, "lineno", 1),
                                "file": fname,
                                "detail": (
                                    f"Synthetic hardcoded SE formula '{tgt_names[0]} = {rhs_src}' lacks empirical "
                                    "CI or dynamic N1/N2 columns from TSV."
                                ),
                            }
                        )

    if "# STUDENT_T_CI_VERIFIED:" not in src:
        for sc_name, sc_node, s_ln, e_ln, sc_txt in scopes:
            if not re.search(r"\b1\.96\s*\*\s*(?:se|sem|std_err|se_[a-z0-9_]+)|\b(?:se|sem|std_err|se_[a-z0-9_]+)\s*\*\s*1\.96\b", sc_txt, re.I):
                continue
            if re.search(r"(?i)(?:t\.ppf|student_t|t_crit|scipy\.stats\.t\b)", sc_txt):
                continue
            small_n_found: int | None = None
            # Check literal small N in SE formula (e.g. 1.0 / 8.0) or explicit n_sub/n_patients = 2..15
            m_rat = re.search(r"sqrt\s*\(\s*1(?:\.0)?\s*/\s*(\d+)(?:\.0)?\s*\+", sc_txt)
            if m_rat and 2 <= int(m_rat.group(1)) <= 15:
                small_n_found = int(m_rat.group(1))
            if small_n_found is None:
                m_nvar = re.search(r"(?i)\b(?:n|n_sub|n_subjects|n_patients|n_samples|n_paired|sample_size)\s*=\s*(\d+)\b", sc_txt)
                if m_nvar and 2 <= int(m_nvar.group(1)) <= 15:
                    small_n_found = int(m_nvar.group(1))
            if small_n_found is None:
                # Check resolved TSV referenced in this scope
                for rel_t, (_, t_fields, t_rows) in loaded_tables.items():
                    if rel_t not in sc_txt:
                        continue
                    n_cols = [c for c in t_fields if c.lower() in {"n", "n_paired", "n_patients", "n_subjects", "n_total", "n_samples"}]
                    for nc in n_cols:
                        nvals = [int(round(v)) for r in t_rows if (v := _to_float(r.get(nc))) is not None and v >= 2]
                        if nvals and min(nvals) <= 15:
                            small_n_found = min(nvals)
                            break
                    if small_n_found is None:
                        n1c = next((c for c in t_fields if c.lower() in {"n1", "n_r", "n_pos", "n_high", "n_disc"}), None)
                        n2c = next((c for c in t_fields if c.lower() in {"n2", "n_nr", "n_neg", "n_low", "n_coup"}), None)
                        if n1c and n2c:
                            tots = [
                                int(round(v1 + v2))
                                for r in t_rows
                                if (v1 := _to_float(r.get(n1c))) is not None and (v2 := _to_float(r.get(n2c))) is not None
                            ]
                            if tots and min(tots) <= 15:
                                small_n_found = min(tots)
                    if small_n_found is not None:
                        break
            if small_n_found is not None:
                m_z = re.search(r"1\.96", sc_txt)
                z_ln = s_ln + (sc_txt[: m_z.start()].count("\n") if m_z else 0)
                findings.append(
                    {
                        "rule_code": "SMALL_N_NORMAL_Z_CI",
                        "severity": "HIGH",
                        "line": z_ln,
                        "file": fname,
                        "n_observed": small_n_found,
                        "detail": (
                            f"Normal z=1.96 CI multiplier used on small sample (n={small_n_found} <= 15) in '{sc_name}' "
                            "without Student-t critical value (t_{n-1}); understates CI width."
                        ),
                    }
                )

    # ------------------------------------------------------------------
    # 5. OPPOSITE_POLARITY_PAINTED_AS_CONFIRMED (CRITICAL) & RETROACTIVE_CONTROL_HARKING (CRITICAL)
    # ------------------------------------------------------------------
    opposite_rows: list[tuple[str, str, str]] = []  # (table_name, stratum_or_cohort, feature)
    prereg_features: dict[str, tuple[str, str]] = {}  # feat_upper -> (table_name, role_desc)
    seen_tbl_paths: set[Path] = set()
    for rel_t, (tfp, t_fields, t_rows) in loaded_tables.items():
        if tfp in seen_tbl_paths:
            continue
        seen_tbl_paths.add(tfp)
        tlow = {c.lower(): c for c in t_fields}
        feat_c = next((tlow[k] for k in ("feature", "gene", "biomarker", "signature", "axis", "marker", "name") if k in tlow), None)
        strat_c = next((tlow[k] for k in ("stratum", "cohort", "dataset", "cohorts_included", "primary_strata") if k in tlow), None)
        sm_c = tlow.get("sign_match")
        es_c = tlow.get("expected_sign")
        verd_c = next((tlow[k] for k in ("sap_v1_1_verdict", "verdict", "final_verdict", "status") if k in tlow), None)
        role_c = next((tlow[k] for k in ("hypothesis_family", "analysis_status", "role", "family", "tier") if k in tlow), None)
        eff_c = next((tlow[k] for k in ("pooled_hedges_g_r_vs_nr", "pooled_hedges_g", "headline_g", "hedges_g", "effect_size", "beta") if k in tlow), None)
        if not feat_c:
            continue
        for r in t_rows:
            ft = str(r.get(feat_c) or "").strip()
            if not ft:
                continue
            st_lbl = str(r.get(strat_c) or "").strip() if strat_c else ""
            sm_v = str(r.get(sm_c) or "").strip().lower() if sm_c else ""
            vd_v = str(r.get(verd_c) or "").strip() if verd_c else ""
            rl_v = str(r.get(role_c) or "").strip() if role_c else ""
            es_v = _to_float(r.get(es_c)) if es_c else None
            ef_v = _to_float(r.get(eff_c)) if eff_c else None
            is_opp = (
                sm_v in {"false", "0", "no", "f", "mismatch", "opposite"}
                or bool(re.search(r"(?i)refuted_opposite|opposite_sign", vd_v))
                or (es_v is not None and ef_v is not None and es_v != 0.0 and ef_v != 0.0 and es_v * ef_v < 0.0)
            )
            if is_opp:
                opposite_rows.append((tfp.name, st_lbl, ft))
            if (es_v is not None and es_v != 0.0) or re.search(r"(?i)(?:family_a|pre_specified|primary|headline)", rl_v) or re.search(r"(?i)refuted_opposite", vd_v):
                prereg_features[ft.upper()] = (tfp.name, rl_v or vd_v or f"Expected_Sign={es_v}")

    if opposite_rows and "# OPPOSITE_POLARITY_DISCLOSED:" not in src:
        opp_emitted_scopes: set[str] = set()
        for sc_name, sc_node, s_ln, e_ln, sc_txt in scopes:
            if sc_name in opp_emitted_scopes:
                continue
            if not _POS_CONFIRM_HEX_RE.search(sc_txt):
                continue
            for tbl_nm, st_lbl, ft in opposite_rows:
                # Match either (stratum + feature) or (referenced table + feature) in this scope
                tbl_ref_in_scope = any(rel_k in sc_txt and tfp_k.name == tbl_nm for rel_k, (tfp_k, _, _) in loaded_tables.items())
                st_hit = bool(st_lbl and (st_lbl in sc_txt or ("visium" in st_lbl.lower() and "visium" in sc_txt.lower())))
                ft_hit = bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(ft)}(?![A-Za-z0-9_])", sc_txt))
                if not (ft_hit and (st_hit or tbl_ref_in_scope)):
                    continue
                # Check if the scope fails to check sign_match or disclose opp./opposite for this feature/stratum
                has_sign_guard = bool(re.search(r"(?i)sign_match|expected_sign", sc_txt))
                # Look at lines mentioning the stratum/feature
                matched_ln = s_ln
                near_disclosed = False
                for rel_i, r_ln in enumerate(sc_txt.splitlines()):
                    if (ft in r_ln) or ("visium" in st_lbl.lower() and "visium" in r_ln.lower()):
                        matched_ln = s_ln + rel_i
                        local_w = "\n".join(sc_txt.splitlines()[max(0, rel_i - 2): rel_i + 4])
                        if _OPP_DISCLOSE_RE.search(local_w):
                            near_disclosed = True
                            break
                if not has_sign_guard and not near_disclosed:
                    opp_emitted_scopes.add(sc_name)
                    findings.append(
                        {
                            "rule_code": "OPPOSITE_POLARITY_PAINTED_AS_CONFIRMED",
                            "severity": "CRITICAL",
                            "line": matched_ln,
                            "file": fname,
                            "feature": ft,
                            "stratum": st_lbl,
                            "detail": (
                                f"Panel '{sc_name}' plots opposite-polarity '{ft}' ({st_lbl}, from {tbl_nm}) "
                                "using confirmation color/label without checking Sign_Match or marking 'opp.'."
                            ),
                        }
                    )
                    break

    if prereg_features and "# PREREGISTERED_NEGATIVE_CONTROL:" not in src:
        seen_hark: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                sv = node.value.strip()
                m_ctrl = re.search(r"\b([A-Za-z][A-Za-z0-9_-]{1,24})\s*\(\s*ctrl\s*\)", sv, re.I)
                if m_ctrl:
                    cand_f = m_ctrl.group(1).upper()
                    if cand_f in prereg_features and cand_f not in seen_hark:
                        seen_hark.add(cand_f)
                        src_t, role_d = prereg_features[cand_f]
                        findings.append(
                            {
                                "rule_code": "RETROACTIVE_CONTROL_HARKING",
                                "severity": "CRITICAL",
                                "line": getattr(node, "lineno", 1),
                                "file": fname,
                                "feature": cand_f,
                                "detail": (
                                    f"Plotted label {sv!r} retroactively demotes pre-specified primary feature "
                                    f"'{cand_f}' ({role_d} in {src_t}) to a negative control."
                                ),
                            }
                        )

    # ------------------------------------------------------------------
    # 6. MIXED_METRIC_ON_SAME_AXIS (CRITICAL) via .str.contains() on Test_Type/Metric_Type TSV col
    # ------------------------------------------------------------------
    if "# MIXED_METRIC_AXIS_VERIFIED:" not in src:
        corr_rx = re.compile(r"(?i)(?:^corr_|spearman|pearson|_rho\b|\brho\b|correlation)")
        contrast_rx = re.compile(r"(?i)(?:_vs_|mwu|hedges|welch|ttest|t_test|wilcoxon|mann_whitney|fold_change|\bhr\b|cox)")
        for sc_name, sc_node, s_ln, e_ln, sc_txt in scopes:
            for m_sc in re.finditer(
                r"""\[\s*['"](Test_Type|Metric_Type|Effect_Type|Stat_Type)['"]\s*\][^\n]*\.str\.contains\(\s*['"]([^'"]+)['"]""",
                sc_txt,
                re.I,
            ):
                col_nm = m_sc.group(1)
                pat_s = m_sc.group(2)
                call_ln = s_ln + sc_txt[: m_sc.start()].count("\n")
                for rel_t, (tfp, t_fields, t_rows) in loaded_tables.items():
                    if rel_t not in sc_txt:
                        continue
                    actual_c = next((c for c in t_fields if c.lower() == col_nm.lower()), None)
                    if not actual_c:
                        continue
                    try:
                        filt_rx = re.compile(pat_s, re.I)
                    except re.error:
                        continue
                    matched_vals = sorted({str(r.get(actual_c) or "").strip() for r in t_rows if filt_rx.search(str(r.get(actual_c) or ""))})
                    has_corr = [v for v in matched_vals if corr_rx.search(v)]
                    has_cont = [v for v in matched_vals if contrast_rx.search(v) and not corr_rx.search(v)]
                    if has_corr and has_cont:
                        detail_m = (
                            f"Filter {actual_c}.str.contains('{pat_s}') on '{tfp.name}' mixes incompatible statistical "
                            f"metrics on one axis: correlation ({has_corr[:2]}) + group-contrast ({has_cont[:2]})."
                        )
                        findings.append(
                            {
                                "rule_code": "MIXED_METRIC_ON_SAME_AXIS",
                                "severity": "CRITICAL",
                                "line": call_ln,
                                "file": fname,
                                "detail": detail_m,
                            }
                        )
                        findings.append(
                            {
                                "rule_code": "MIXED_INCOMPATIBLE_STAT_AXIS",
                                "severity": "CRITICAL",
                                "line": call_ln,
                                "file": fname,
                                "detail": detail_m,
                            }
                        )
                        break

    # ------------------------------------------------------------------
    # 7. LEGEND_COUNT_VS_PLOTTED_MARKERS_MISMATCH (HIGH) — static + TSV-aware
    # ------------------------------------------------------------------
    if "# LEGEND_COUNT_VERIFIED:" not in src:
        for sc_name, sc_node, s_ln, e_ln, sc_txt in scopes:
            m_leg = re.search(r"""label\s*=\s*['"]([^'"]*\b(?:pass|sig|hit|core)[^'"]*\(\s*(\d+)\s*/\s*(\d+)\s*\)[^'"]*)['"]""", sc_txt, re.I)
            if not m_leg:
                continue
            leg_txt = m_leg.group(1)
            stated_k = int(m_leg.group(2))
            leg_ln = s_ln + sc_txt[: m_leg.start()].count("\n")
            for rel_t, (tfp, t_fields, t_rows) in loaded_tables.items():
                if rel_t not in sc_txt:
                    continue
                tlow = {c.lower(): c for c in t_fields}
                core_c = next((tlow[k] for k in tlow if k.startswith("is_core") or k == "core_target"), None)
                fdr_c = next((tlow[k] for k in ("bh_fdr", "fdr", "padj", "q_value") if k in tlow), None)
                pass_c = next((tlow[k] for k in ("pass_rawp05_dir", "pass_core", "passed", "is_pass", "pass_flag") if k in tlow), None)
                if core_c and (fdr_c or pass_c):
                    actual_k = 0
                    for r in t_rows:
                        cv = str(r.get(core_c) or "").strip().lower()
                        if cv not in {"true", "1", "yes", "t"}:
                            continue
                        if fdr_c:
                            qv = _to_float(r.get(fdr_c))
                            if qv is not None and qv < 0.05:
                                actual_k += 1
                        elif pass_c:
                            pv_b = str(r.get(pass_c) or "").strip().lower()
                            if pv_b in {"true", "1", "yes", "t"}:
                                actual_k += 1
                    if actual_k > 0 and actual_k != stated_k:
                        crit_lbl = f"{fdr_c}<0.05" if fdr_c else f"{pass_c}==TRUE"
                        findings.append(
                            {
                                "rule_code": "LEGEND_COUNT_VS_PLOTTED_MARKERS_MISMATCH",
                                "severity": "HIGH",
                                "line": leg_ln,
                                "file": fname,
                                "legend_label": leg_txt,
                                "stated_count": stated_k,
                                "plotted_count": actual_k,
                                "detail": (
                                    f"Legend {leg_txt!r} states {stated_k} passing core markers, but {actual_k} row(s) "
                                    f"in '{tfp.name}' satisfy ({core_c}==TRUE & {crit_lbl}) and are plotted."
                                ),
                            }
                        )
                        break

    # ------------------------------------------------------------------
    # 8. COLORBAR_AXIS_DIRECTION_MISMATCH (HIGH) — ZScore_*Across_States vs "Row Z-score"
    # ------------------------------------------------------------------
    if "# COLORBAR_AXIS_VERIFIED:" not in src:
        for sc_name, sc_node, s_ln, e_ln, sc_txt in scopes:
            m_zcol = re.search(r"(?i)ZScore_[A-Za-z0-9_]*Across_(?:States|Clusters|Groups|Subtypes|Rows|CellTypes)", sc_txt)
            m_row_lbl = re.search(r"""(?i)set_label\s*\(\s*['"]([^'"]*\brow[\s_-]*z[- ]?score[^'"]*)['"]""", sc_txt)
            if m_zcol and m_row_lbl:
                lbl_ln = s_ln + sc_txt[: m_row_lbl.start()].count("\n")
                findings.append(
                    {
                        "rule_code": "COLORBAR_AXIS_DIRECTION_MISMATCH",
                        "severity": "HIGH",
                        "line": lbl_ln,
                        "file": fname,
                        "detail": (
                            f"Panel '{sc_name}' plots column-standardized metric '{m_zcol.group(0)}' (across Y-axis states) "
                            f"but labels colorbar '{m_row_lbl.group(1)}'."
                        ),
                    }
                )

    # ------------------------------------------------------------------
    # 9. SPARSE_MAIN_DIRECTORY_PANEL (HIGH) — Main-Fig tuple/dict matrix > 40% empty
    # ------------------------------------------------------------------
    is_main_fig_script = bool(re.search(r"(?i)(?:^|_)fig\d|main_fig|build_fig", fname)) and not bool(
        re.search(r"(?i)(?:^|_)ed\d|ext(?:ended)?_?data|supp", fname)
    )
    if is_main_fig_script and "# SPARSE_MATRIX_EXEMPT:" not in src:
        for sc_name, sc_node, s_ln, e_ln, sc_txt in scopes:
            for node in ast.walk(sc_node):
                if isinstance(node, ast.List) and len(node.elts) >= 4:
                    row_dicts: list[ast.Dict] = []
                    for elt in node.elts:
                        if isinstance(elt, ast.Tuple):
                            d_sub = next((x for x in elt.elts if isinstance(x, ast.Dict)), None)
                            if d_sub is not None:
                                row_dicts.append(d_sub)
                    if len(row_dicts) == len(node.elts) and len(row_dicts) >= 4:
                        max_col_idx = -1
                        populated = 0
                        for rd in row_dicts:
                            for k_n in rd.keys:
                                if isinstance(k_n, ast.Constant) and isinstance(k_n.value, int):
                                    populated += 1
                                    if k_n.value > max_col_idx:
                                        max_col_idx = k_n.value
                        n_cols = max_col_idx + 1
                        total_cells = len(row_dicts) * n_cols
                        if n_cols >= 3 and total_cells >= 12:
                            blank_frac = (total_cells - populated) / float(total_cells)
                            if blank_frac > 0.40:
                                findings.append(
                                    {
                                        "rule_code": "SPARSE_MAIN_DIRECTORY_PANEL",
                                        "severity": "HIGH",
                                        "line": getattr(node, "lineno", s_ln),
                                        "file": fname,
                                        "blank_fraction": round(blank_frac, 4),
                                        "detail": (
                                            f"Main-figure directory grid in '{sc_name}' has {total_cells - populated}/{total_cells} "
                                            f"({blank_frac * 100:.1f}% > 40%) empty cells; demote to Extended Data Table."
                                        ),
                                    }
                                )
                                break

    # ------------------------------------------------------------------
    # 10. SYNTHETIC_BAR_OFFSET_DISTORTION (CRITICAL)
    # ------------------------------------------------------------------
    if "# VISUAL_OFFSET_VERIFIED:" not in src:
        def _is_exact_log_bar_baseline_cancel(call_node: ast.Call, height_arg: ast.AST, recv_is_log: bool) -> bool:
            """Return True only when log-y bar() uses height=(val - b) paired with bottom=b (b > 0)."""
            kw_map = {kw.arg: kw.value for kw in call_node.keywords if kw.arg}
            is_log = recv_is_log or (
                isinstance(kw_map.get("log"), ast.Constant) and kw_map["log"].value is True
            )
            if not is_log:
                return False
            b_node = kw_map.get("bottom")
            if not (isinstance(b_node, ast.Constant) and isinstance(b_node.value, (int, float)) and not isinstance(b_node.value, bool)):
                return False
            b_val = float(b_node.value)
            if b_val <= 0.0:
                return False
            items = list(height_arg.elts) if isinstance(height_arg, (ast.List, ast.Tuple)) else [height_arg]
            if not items:
                return False
            for it in items:
                if not (isinstance(it, ast.BinOp) and isinstance(it.op, ast.Sub)):
                    return False
                if not (isinstance(it.right, ast.Constant) and isinstance(it.right.value, (int, float)) and not isinstance(it.right.value, bool)):
                    return False
                if abs(float(it.right.value) - b_val) > 1e-9:
                    return False
                nested_off, _ = _has_large_additive_offset(it.left)
                if nested_off:
                    return False
            return True

        for sc_name, sc_node, s_ln, e_ln, sc_txt in scopes:
            has_barh = "barh(" in sc_txt
            log_y_recvs: set[str] = set()
            for n_log in ast.walk(sc_node):
                if isinstance(n_log, ast.Call) and n_log.args:
                    l_fn = n_log.func.attr if isinstance(n_log.func, ast.Attribute) else (n_log.func.id if isinstance(n_log.func, ast.Name) else "")
                    if l_fn in {"set_yscale", "yscale"}:
                        if isinstance(n_log.args[0], ast.Constant) and n_log.args[0].value == "log":
                            if isinstance(n_log.func, ast.Attribute):
                                try:
                                    log_y_recvs.add(ast.unparse(n_log.func.value))
                                except (TypeError, ValueError, AttributeError):
                                    pass
                            else:
                                log_y_recvs.add("<bare>")
            for node in ast.walk(sc_node):
                if isinstance(node, ast.Call):
                    fn_nm = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
                    if fn_nm in {"scatter", "plot", "barh", "bar"} and len(node.args) >= 2:
                        # On barh plots, x (arg 0) is quantitative; on bar plots, y (arg 1) is quantitative
                        check_args = [node.args[0]] if (fn_nm == "scatter" and has_barh) else (
                            [node.args[1]] if fn_nm in {"barh", "bar"} else [node.args[0], node.args[1]]
                        )
                        recv_lbl = "<bare>"
                        if isinstance(node.func, ast.Attribute):
                            try:
                                recv_lbl = ast.unparse(node.func.value)
                            except (TypeError, ValueError, AttributeError):
                                recv_lbl = ""
                        for ca in check_args:
                            if fn_nm == "bar" and _is_exact_log_bar_baseline_cancel(node, ca, recv_lbl in log_y_recvs):
                                continue
                            has_off, expr_s = _has_large_additive_offset(ca)
                            if has_off:
                                findings.append(
                                    {
                                        "rule_code": "SYNTHETIC_BAR_OFFSET_DISTORTION",
                                        "severity": "CRITICAL",
                                        "line": getattr(node, "lineno", s_ln),
                                        "file": fname,
                                        "detail": (
                                            f"Plotted quantitative coordinate in {fn_nm}() applies synthetic additive "
                                            f"offset '{expr_s}', distorting true value relative to axis/threshold."
                                        ),
                                    }
                                )
                                break

    # ------------------------------------------------------------------
    # 11. INVERTED_DUAL_COLOR_POLARITY (CRITICAL)
    # ------------------------------------------------------------------
    if "# DUAL_COLOR_POLARITY_VERIFIED:" not in src:
        for sc_name, sc_node, s_ln, e_ln, sc_txt in scopes:
            # (a) bar/barh height uses signed lfc/effect while dual color uses a different count/sign comparison (up > dn)
            m_col_if = re.search(
                r"""\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*['"]#[0-9A-Fa-f]{6}['"]\s+if\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:>|>=|<|<=)\s*([A-Za-z_][A-Za-z0-9_]*)\s+else\s+['"]#[0-9A-Fa-f]{6}['"]""",
                sc_txt,
            )
            if m_col_if and re.search(r"\.barh?\s*\(", sc_txt):
                c_var, lhs_v, rhs_v = m_col_if.group(1), m_col_if.group(2), m_col_if.group(3)
                # Find bar length variable
                m_bh = re.search(r"\.barh?\s*\(\s*[^,]+,\s*([A-Za-z_][A-Za-z0-9_]*)", sc_txt)
                bar_v = m_bh.group(1) if m_bh else ""
                if bar_v and bar_v not in {lhs_v, rhs_v} and re.search(r"(?i)(?:lfc|logfc|log2fc|effect|beta|delta|diff|g|rho)", bar_v):
                    col_ln = s_ln + sc_txt[: m_col_if.start()].count("\n")
                    findings.append(
                        {
                            "rule_code": "INVERTED_DUAL_COLOR_POLARITY",
                            "severity": "CRITICAL",
                            "line": col_ln,
                            "file": fname,
                            "detail": (
                                f"Bar polarity in '{sc_name}' colors by '{lhs_v} > {rhs_v}' while plotting bar length "
                                f"from distinct signed variable '{bar_v}', allowing positive bars to receive negative color."
                            ),
                        }
                    )

            # (b) Diverging Red(+)/Blue(-) heatmap overlaid with red arcs for negative correlations via abs(r)
            has_div_cmap = bool(re.search(r"(?i)(?:TwoSlopeNorm|CMAP_DIV|RdBu_r|coolwarm|bwr)", sc_txt))
            m_abs_r = re.search(r"abs\s*\(\s*(?:float\s*\()?\s*[^)\n]*(?:Partial_Rank_r|\brho\b|\bcorr\b|\.r\b)", sc_txt, re.I)
            if has_div_cmap and m_abs_r and _RED_ARC_HEX_RE.search(sc_txt[m_abs_r.start(): m_abs_r.start() + 300]):
                # Verify if referenced TSV contains negative correlations < -0.3 (or flag directly when no TSV)
                has_neg_corr = True
                for rel_t, (_, t_fields, t_rows) in loaded_tables.items():
                    if rel_t not in sc_txt:
                        continue
                    r_col = next((c for c in t_fields if c.lower() in {"partial_rank_r", "rho", "spearman_rho", "r", "corr"}), None)
                    if r_col:
                        rvals = [v for row in t_rows if (v := _to_float(row.get(r_col))) is not None]
                        if rvals:
                            has_neg_corr = any(v < -0.3 for v in rvals)
                            break
                if has_neg_corr:
                    arc_ln = s_ln + sc_txt[: m_abs_r.start()].count("\n")
                    findings.append(
                        {
                            "rule_code": "INVERTED_DUAL_COLOR_POLARITY",
                            "severity": "CRITICAL",
                            "line": arc_ln,
                            "file": fname,
                            "detail": (
                                f"Panel '{sc_name}' uses a diverging positive-red colormap while painting negative "
                                "correlations (r < -0.3 via abs()) with red/crimson overlay arcs (inverted polarity)."
                            ),
                        }
                    )

    # ------------------------------------------------------------------
    # 12. CI_SPANS_NULL_COLORED_SIGNIFICANT (CRITICAL) — static + TSV-aware
    # ------------------------------------------------------------------
    if "# CI_NULL_CONSISTENCY_VERIFIED:" not in src:
        for sc_name, sc_node, s_ln, e_ln, sc_txt in scopes:
            has_se_ci = bool(re.search(r"1\.96\s*\*\s*(?:se|se_[a-z0-9_]+)", sc_txt, re.I))
            has_direct_ci = bool(re.search(r"(?i)\b(?:ci_lo|ci_low|ci_lower|lower_ci)\b", sc_txt)) and bool(
                re.search(r"(?i)\b(?:ci_hi|ci_high|ci_upper|upper_ci)\b", sc_txt)
            )
            if not (has_se_ci or has_direct_ci):
                continue
            m_sig_p = re.search(r"(?i)(P_Raw|P_Wilcoxon_Paired|P_Wilcoxon|P_Value|P_MWU)\s*\)\s*<\s*0\.05|\.(P_Raw|P_Wilcoxon_Paired|P_Wilcoxon|P_Value|P_MWU)\s*<\s*0\.05", sc_txt)
            if not m_sig_p:
                continue
            p_col_hint = m_sig_p.group(1) or m_sig_p.group(2)
            # Check resolved TSV for rows where CI spans 0 yet p < 0.05 (or CI excludes 0 yet p >= 0.05)
            for rel_t, (tfp, t_fields, t_rows) in loaded_tables.items():
                if rel_t not in sc_txt:
                    continue
                tlow = {c.lower(): c for c in t_fields}
                p_col_actual = tlow.get(p_col_hint.lower())
                eff_c = next((tlow[k] for k in ("hedges_g", "g", "cohens_d", "paired_cohens_d", "d", "effect_size", "effect", "beta") if k in tlow), None)
                ci_lo_c = next((tlow[k] for k in ("ci_lo", "ci_low", "ci_lower", "lower_ci") if k in tlow), None)
                ci_hi_c = next((tlow[k] for k in ("ci_hi", "ci_high", "ci_upper", "upper_ci") if k in tlow), None)
                if not p_col_actual or (not eff_c and not (ci_lo_c and ci_hi_c)):
                    continue
                use_26 = "26.0 / (18.0 * 8.0)" in sc_txt or "26 / (18 * 8)" in sc_txt
                n_col_c = next((tlow[k] for k in ("n_paired", "n_patients", "n") if k in tlow), None)
                bad_pts = 0
                for r in t_rows:
                    pv = _to_float(r.get(p_col_actual))
                    if pv is None:
                        continue
                    lo = hi = None
                    if ci_lo_c and ci_hi_c:
                        lo = _to_float(r.get(ci_lo_c))
                        hi = _to_float(r.get(ci_hi_c))
                    if (lo is None or hi is None) and eff_c:
                        ev = _to_float(r.get(eff_c))
                        if ev is None:
                            continue
                        if use_26:
                            se_v = math.sqrt(26.0 / (18.0 * 8.0) + (ev ** 2) / 52.0)
                        elif n_col_c and (nv := _to_float(r.get(n_col_c))) is not None and nv >= 2:
                            se_v = math.sqrt(1.0 / nv + (ev ** 2) / (2.0 * nv))
                        else:
                            continue
                        lo, hi = ev - 1.96 * se_v, ev + 1.96 * se_v
                    if lo is None or hi is None:
                        continue
                    spans_zero = (lo <= 0.0 <= hi)
                    if (pv < 0.05 and spans_zero) or (pv >= 0.05 and not spans_zero):
                        bad_pts += 1
                if bad_pts > 0:
                    sig_ln = s_ln + sc_txt[: m_sig_p.start()].count("\n")
                    findings.append(
                        {
                            "rule_code": "CI_SPANS_NULL_COLORED_SIGNIFICANT",
                            "severity": "CRITICAL",
                            "line": sig_ln,
                            "file": fname,
                            "mismatched_points": bad_pts,
                            "detail": (
                                f"Panel '{sc_name}' colors significance via {p_col_actual}<0.05 while plotting "
                                f"95% CIs that contradict null-crossing on {bad_pts} row(s) of '{tfp.name}'."
                            ),
                        }
                    )
                    break

    # v3.3.0: Static script checks for LEGEND_DATA_CURVE_OCCLUSION, LEGEND_COLOR_PARITY_MISMATCH, VACUOUS_BIND_CLAIM_ON_UNPLOTTED_ENTITY
    import json

    script_dir = script_path.parent
    # Find sibling panels directory (e.g. ../panels/ relative to scripts/)
    panels_root_cand = script_dir.parent / "panels"
    all_canvas_by_stem: dict[str, Path] = {}
    if panels_root_cand.is_dir():
        for cp in panels_root_cand.rglob("*.canvas.json"):
            all_canvas_by_stem[cp.name.replace(".png.canvas.json", "").replace(".canvas.json", "").lower()] = cp

    for sc_name, _, s_ln, _, sc_txt in scopes:
        # 1. LEGEND_DATA_CURVE_OCCLUSION: inside-axes legend(loc="upper right"|...) vs companion .canvas.json points
        for m_leg in re.finditer(
            r"\.legend\s*\(([^)]*loc\s*=\s*['\"](upper right|upper left|lower right|lower left)['\"][^)]*)\)",
            sc_txt,
        ):
            leg_args = m_leg.group(1)
            loc_str = m_leg.group(2)
            # Skip legends anchored outside the plot area (bbox_to_anchor with y>1 or x>1 or y<0)
            m_bta = re.search(r"bbox_to_anchor\s*=\s*\(\s*([-0-9.]+)\s*,\s*([-0-9.]+)", leg_args)
            if m_bta:
                bx, by = float(m_bta.group(1)), float(m_bta.group(2))
                if bx > 1.0 or bx < 0.0 or by > 1.0 or by < 0.0:
                    continue
            # Resolve companion .canvas.json referenced in this scope
            comp_cm: dict[str, Any] | None = None
            comp_name = ""
            for m_out in re.finditer(r"['\"]([A-Za-z0-9_.-]+\.png)['\"]", sc_txt):
                stem_k = Path(m_out.group(1)).stem.lower()
                if stem_k in all_canvas_by_stem:
                    try:
                        comp_cm = json.loads(all_canvas_by_stem[stem_k].read_text(encoding="utf-8"))
                        comp_name = all_canvas_by_stem[stem_k].name
                        break
                    except (OSError, json.JSONDecodeError, ValueError):
                        pass
            if comp_cm is not None:
                occluded = False
                for ag in comp_cm.get("axes_geometries") or []:
                    xlim = ag.get("xlim") or []
                    ylim = ag.get("ylim") or []
                    if len(xlim) != 2 or len(ylim) != 2:
                        continue
                    xlo, xhi = min(float(xlim[0]), float(xlim[1])), max(float(xlim[0]), float(xlim[1]))
                    ylo, yhi = min(float(ylim[0]), float(ylim[1])), max(float(ylim[0]), float(ylim[1]))
                    dx, dy = xhi - xlo, yhi - ylo
                    if dx <= 0 or dy <= 0:
                        continue
                    pts: list[tuple[float, float]] = []
                    for ls in ag.get("line_series") or []:
                        p_list = ls.get("points") or []
                        if len(p_list) >= 3:
                            for pt in p_list:
                                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                                    pts.append((float(pt[0]), float(pt[1])))
                    for ss in ag.get("scatter_series") or []:
                        for pt in ss.get("points") or []:
                            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                                pts.append((float(pt[0]), float(pt[1])))
                    for px_v, py_v in pts:
                        fx = (px_v - xlo) / dx
                        fy = (py_v - ylo) / dy
                        in_corner = (
                            (loc_str == "upper right" and fx >= 0.65 and fy >= 0.72)
                            or (loc_str == "upper left" and fx <= 0.35 and fy >= 0.72)
                            or (loc_str == "lower right" and fx >= 0.65 and fy <= 0.28)
                            or (loc_str == "lower left" and fx <= 0.35 and fy <= 0.28)
                        )
                        if in_corner:
                            occluded = True
                            break
                    if occluded:
                        break
                if occluded:
                    leg_ln = s_ln + sc_txt[: m_leg.start()].count("\n")
                    findings.append(
                        {
                            "rule_code": "LEGEND_DATA_CURVE_OCCLUSION",
                            "severity": "CRITICAL",
                            "line": leg_ln,
                            "file": fname,
                            "detail": (
                                f"Panel '{sc_name}' places inside-axes legend(loc='{loc_str}') directly over "
                                f"plotted data curve/points recorded in '{comp_name}'."
                            ),
                        }
                    )

        # 2. LEGEND_COLOR_PARITY_MISMATCH: merged multi-arm Patch ('A/B') or omitted subplot highlight color or missing legend
        if re.search(r"Patch\s*\([^)]*label\s*=\s*['\"][^'\"]+/[^'\"]+['\"]", sc_txt):
            # Check if scope explicitly plots >= 2 distinct categorical arm/group hex colors
            hexes_plotted = set(re.findall(r"#[0-9A-Fa-f]{6}", sc_txt))
            if len(hexes_plotted) >= 3:
                m_mp = re.search(r"Patch\s*\([^)]*label\s*=\s*['\"]([^'\"]+/[^'\"]+)['\"]", sc_txt)
                if m_mp:
                    p_ln = s_ln + sc_txt[: m_mp.start()].count("\n")
                    findings.append(
                        {
                            "rule_code": "LEGEND_COLOR_PARITY_MISMATCH",
                            "severity": "HIGH",
                            "line": p_ln,
                            "file": fname,
                            "detail": (
                                f"Panel '{sc_name}' merges multiple plotted categories under single-color legend "
                                f"patch '{m_mp.group(1)}' despite plotting multiple distinct categorical colors."
                            ),
                        }
                    )
        # Missing legend on dual-color semantic scatter/barh panel (e.g. ED_Fig6a PH violated amber vs slate)
        if (
            re.search(r"(?:ax\d?\.barh|ax\d?\.scatter|ax\d?\.bar)\s*\(", sc_txt)
            and re.search(r"(?:if\s+[^:\n]+else\s+|#B89364|adverse_high|neutral_reference)", sc_txt)
            and not re.search(r"\.legend\s*\(|colorbar\s*\(", sc_txt)
            and "# LEGEND_OMITTED_INTENTIONAL:" not in sc_txt
        ):
            hex_c = {h.upper() for h in re.findall(r"#[0-9A-Fa-f]{6}", sc_txt)} - {
                "#FFFFFF", "#000000", "#111111", "#1E293B", "#334155", "#475569", "#64748B", "#94A3B8", "#CBD5E1", "#E2E8F0", "#F8FAFC"
            }
            if len(hex_c) >= 1 and re.search(r"SURV\[|TRT4\[|PAL\[", sc_txt):
                findings.append(
                    {
                        "rule_code": "LEGEND_COLOR_PARITY_MISMATCH",
                        "severity": "HIGH",
                        "line": s_ln,
                        "file": fname,
                        "detail": (
                            f"Panel '{sc_name}' encodes multiple categorical states with distinct semantic colors "
                            "without rendering a legend."
                        ),
                    }
                )
        # Multi-subplot (ax1 + ax2) using 2 distinct highlight colors where shared legend only lists 1 highlight color
        if "ax1" in sc_txt and "ax2" in sc_txt and re.search(r"\.legend\s*\(", sc_txt):
            c_ax1 = set(re.findall(r"(?:SURV|TRT4|PAL)\[['\"]([^'\"]+)['\"]\]", sc_txt))
            m_h_blk = re.search(r"(handles\w*\s*=\s*\[[\s\S]{10,500}?\])", sc_txt)
            if m_h_blk and len(c_ax1) >= 3:
                h_cols = set(re.findall(r"(?:SURV|TRT4|PAL)\[['\"]([^'\"]+)['\"]\]", m_h_blk.group(1)))
                non_neut_used = {c for c in c_ax1 if "neutral" not in c.lower() and "gray" not in c.lower()}
                non_neut_leg = {c for c in h_cols if "neutral" not in c.lower() and "gray" not in c.lower()}
                if len(non_neut_used) >= 2 and len(non_neut_leg) < len(non_neut_used):
                    h_ln = s_ln + sc_txt[: m_h_blk.start()].count("\n")
                    findings.append(
                        {
                            "rule_code": "LEGEND_COLOR_PARITY_MISMATCH",
                            "severity": "HIGH",
                            "line": h_ln,
                            "file": fname,
                            "detail": (
                                f"Panel '{sc_name}' plots semantic highlight colors {sorted(non_neut_used)} across subplots "
                                f"but legend handles only include {sorted(non_neut_leg)}."
                            ),
                        }
                    )

        # 3. VACUOUS_BIND_CLAIM_ON_UNPLOTTED_ENTITY: bind_claim references external cohort accession never plotted/labeled in scope
        for m_bc in re.finditer(r"bind_claim\s*\(\s*[^,]+,\s*['\"]([^'\"]+)['\"]([^)]*)\)", sc_txt):
            cid_s = m_bc.group(1)
            bc_tail = m_bc.group(2)
            coh_hits = {
                m.group(1).upper().replace("_", "-")
                for m in re.finditer(
                    r"(?i)(?:^|[^a-z0-9])(GSE\d{4,}|TCGA[-_][A-Z0-9]{2,8}|ZENODO\d{4,}|HRA\d{4,}|IMBRAVE150|HIMALAYA)(?:$|[^a-z0-9])",
                    cid_s + " " + bc_tail,
                )
            }
            if not coh_hits:
                continue
            # Remove bind_claim(...) lines & file-load lines to see if the cohort is actually plotted or labeled
            non_bc_lines = [
                ln for ln in sc_txt.splitlines()
                if "bind_claim" not in ln and "read_csv" not in ln and ".tsv" not in ln and ".csv" not in ln
            ]
            render_txt = "\n".join(non_bc_lines).upper()
            unplotted = [c for c in sorted(coh_hits) if c not in render_txt and c.replace("-", "_") not in render_txt]
            if unplotted:
                bc_ln = s_ln + sc_txt[: m_bc.start()].count("\n")
                findings.append(
                    {
                        "rule_code": "VACUOUS_BIND_CLAIM_ON_UNPLOTTED_ENTITY",
                        "severity": "CRITICAL",
                        "line": bc_ln,
                        "file": fname,
                        "claim_id": cid_s,
                        "detail": (
                            f"Panel '{sc_name}' binds claim '{cid_s}' for external cohort(s) {unplotted} "
                            "that have zero rendered visual elements or labels in this panel."
                        ),
                    }
                )

    # ------------------------------------------------------------------
    # v3.6.2: ZERO_SAMPLE_CATEGORY_KEY_MISMATCH, SILENT_PALETTE_DEFAULT_COLLISION,
    #         PREPLOT_CLIP_WITHOUT_COLORBAR_EXTEND, FDR_LABEL_WITHOUT_PASSING_FDR_DATA
    # ------------------------------------------------------------------
    # A) Collect module/script palette dicts & class lists (e.g. CNA_PAL, GLUL_CLASSES_ORDERED)
    hex_pat_v362 = re.compile(r"^#[0-9A-Fa-f]{6}$")
    palette_dicts: dict[str, dict[str, str]] = {}
    class_collections: dict[str, tuple[int, list[str]]] = {}
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Assign) and len(nd.targets) == 1 and isinstance(nd.targets[0], ast.Name):
            vname = nd.targets[0].id
            ln_v = getattr(nd, "lineno", 1)
            if isinstance(nd.value, ast.Dict):
                d_map: dict[str, str] = {}
                for k_n, v_n in zip(nd.value.keys, nd.value.values):
                    if isinstance(k_n, ast.Constant) and isinstance(k_n.value, str) and isinstance(v_n, ast.Constant) and isinstance(v_n.value, str):
                        d_map[k_n.value] = v_n.value
                if len(d_map) >= 3:
                    if sum(1 for v in d_map.values() if hex_pat_v362.match(v)) >= 3:
                        palette_dicts[vname] = d_map
                    class_collections[vname] = (ln_v, list(d_map.keys()))
            elif isinstance(nd.value, (ast.List, ast.Tuple)):
                keys_l: list[str] = []
                for el in nd.value.elts:
                    if isinstance(el, ast.Constant) and isinstance(el.value, str):
                        keys_l.append(el.value)
                    elif isinstance(el, (ast.Tuple, ast.List)) and el.elts and isinstance(el.elts[0], ast.Constant) and isinstance(el.elts[0].value, str):
                        keys_l.append(el.elts[0].value)
                if len(keys_l) >= 3:
                    class_collections[vname] = (ln_v, keys_l)

    # B) SILENT_PALETTE_DEFAULT_COLLISION: PAL.get(key, "#HEX") where #HEX already belongs to PAL
    if palette_dicts and "# PALETTE_FALLBACK_VERIFIED:" not in src:
        seen_pal_col: set[tuple[str, str]] = set()
        for nd in ast.walk(tree):
            if (
                isinstance(nd, ast.Call)
                and isinstance(nd.func, ast.Attribute)
                and nd.func.attr == "get"
                and isinstance(nd.func.value, ast.Name)
                and nd.func.value.id in palette_dicts
                and len(nd.args) >= 2
                and isinstance(nd.args[1], ast.Constant)
                and isinstance(nd.args[1].value, str)
                and hex_pat_v362.match(nd.args[1].value)
            ):
                pnm = nd.func.value.id
                def_hex = nd.args[1].value.upper()
                existing_hexes = {v.upper(): k for k, v in palette_dicts[pnm].items() if hex_pat_v362.match(v)}
                if def_hex in existing_hexes and (pnm, def_hex) not in seen_pal_col:
                    seen_pal_col.add((pnm, def_hex))
                    findings.append(
                        {
                            "rule_code": "SILENT_PALETTE_DEFAULT_COLLISION",
                            "severity": "HIGH",
                            "line": getattr(nd, "lineno", 1),
                            "file": fname,
                            "detail": (
                                f"'{pnm}.get(..., {nd.args[1].value!r})' silently falls back to color {def_hex} "
                                f"already assigned to '{existing_hexes[def_hex]}', causing silent category color collisions."
                            ),
                        }
                    )

    # C) ZERO_SAMPLE_CATEGORY_KEY_MISMATCH (v3.7.0 T-FP-03 / DANQING-003 fix):
    #    Bind DataFrame LHS variable names from pd.read_*() calls strictly to AST indexing/filtering/mapping
    #    referencing that variable, and exempt display-label remapping dicts & fallback cleaners (e.g. clean_h()).
    df_var_tables: dict[str, tuple[Path, list[str], list[dict[str, str]]]] = {}
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Assign) and len(nd.targets) == 1 and isinstance(nd.targets[0], ast.Name):
            lhs_var = nd.targets[0].id
            rhs_txt = ast.unparse(nd.value) if hasattr(ast, "unparse") else ""
            if any(tok in rhs_txt for tok in ("read_csv", "read_table", "read_excel", "read_parquet")):
                for rel_k, t_tuple in loaded_tables.items():
                    if t_tuple[0].name in rhs_txt or rel_k in rhs_txt:
                        df_var_tables[lhs_var] = t_tuple
                        break

    # Collect (collection_name, var_name, col_name) pairs actually used for filtering/mapping/lookup
    coll_df_bindings: dict[str, set[tuple[str, str]]] = {}
    for nd in ast.walk(tree):
        # df[col].isin(COLL) or df[col].map(COLL) or df[col].replace(COLL)
        if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Attribute) and nd.func.attr in {"isin", "map", "replace"}:
            if not nd.args or not isinstance(nd.args[0], ast.Name) or nd.args[0].id not in class_collections:
                continue
            coll_nm = nd.args[0].id
            recv = nd.func.value
            if isinstance(recv, ast.Subscript) and isinstance(recv.value, ast.Name) and isinstance(recv.slice, ast.Constant) and isinstance(recv.slice.value, str):
                coll_df_bindings.setdefault(coll_nm, set()).add((recv.value.id, recv.slice.value))
        # df.loc[df[col] == key] or COLL[row[col]]
        elif isinstance(nd, ast.Subscript) and isinstance(nd.value, ast.Name) and nd.value.id in class_collections:
            if isinstance(nd.slice, ast.Subscript) and isinstance(nd.slice.slice, ast.Constant) and isinstance(nd.slice.slice.value, str):
                var_base = nd.slice.value.id if isinstance(nd.slice.value, ast.Name) else ""
                if var_base:
                    coll_df_bindings.setdefault(nd.value.id, set()).add((var_base, nd.slice.slice.value))

    # Identify helper/display-label collections to exempt (e.g. hex palettes are ok for lookup,
    # pure string->string display label renamers and fallback functions like clean_h() are exempt).
    display_label_colls: set[str] = set()
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Assign) and len(nd.targets) == 1 and isinstance(nd.targets[0], ast.Name):
            vn = nd.targets[0].id
            if vn in class_collections and vn not in palette_dicts:
                if re.search(r"(?i)(?:label|display|alias|rename|pretty|short_name|title|clean_)", vn):
                    display_label_colls.add(vn)
                elif isinstance(nd.value, ast.Dict):
                    vals_s = [
                        v.value for v in nd.value.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
                    ]
                    if vals_s and all(not hex_pat_v362.match(vs) for vs in vals_s):
                        # Likely a display-label mapping dict (not a palette dict)
                        display_label_colls.add(vn)
    # Functions performing fallback string cleaning (e.g. def clean_h(...)) exempt collections referenced inside them
    fallback_cleaner_colls: set[str] = set()
    for nd in ast.walk(tree):
        if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)) and re.search(r"(?i)(?:clean|norm|canon|map_label|fallback)", nd.name):
            for sub in ast.walk(nd):
                if isinstance(sub, ast.Name) and sub.id in class_collections:
                    fallback_cleaner_colls.add(sub.id)

    if loaded_tables and class_collections:
        seen_cat_mm: set[tuple[str, str]] = set()
        for coll_nm, (coll_ln, coll_keys) in class_collections.items():
            if coll_nm in display_label_colls or coll_nm in fallback_cleaner_colls:
                continue
            coll_set = set(coll_keys)
            # Build strictly bound (table, col) candidates for this collection
            bound_targets: list[tuple[Path, str, list[dict[str, str]]]] = []
            for df_v, col_v in sorted(coll_df_bindings.get(coll_nm, set())):
                if df_v in df_var_tables:
                    fp_t, flds_t, rws_t = df_var_tables[df_v]
                    if col_v in flds_t:
                        bound_targets.append((fp_t, col_v, rws_t))
            # If the collection has zero explicit DataFrame bindings, avoid Cartesian products:
            # only allow fallback if EXACTLY ONE loaded (table, col) uniquely overlaps >=2 keys of this collection
            # and the column has 2..30 distinct values (preserves R33 GLUL_CLASSES catch while eliminating T-FP-03 15/15 FPs).
            if not bound_targets:
                unique_loaded = {str(fp): (fp, flds, rws) for fp, flds, rws in loaded_tables.values()}
                if len(unique_loaded) == 1 and coll_nm not in df_var_tables:
                    fp_t, flds_t, rws_t = next(iter(unique_loaded.values()))
                    for col_t in flds_t:
                        if f'"{col_t}"' in src or f"'{col_t}'" in src:
                            bound_targets.append((fp_t, col_t, rws_t))
                elif (
                    coll_nm not in df_var_tables
                    and coll_nm not in palette_dicts
                    and re.search(r"(?i)(?:class|order|tier|strata|group|cohort|arm|type)", coll_nm)
                    and not re.search(r"(?i)(?:pick|lbl|label|ann|spec|callout|offset|pos|coord|xy|cfg|highlight|note|text)", coll_nm)
                ):
                    uniq_cands: list[tuple[Path, str, list[dict[str, str]]]] = []
                    for _fp_s, (fp_t, flds_t, rws_t) in unique_loaded.items():
                        for col_t in flds_t:
                            vals_c = {str(r.get(col_t) or "").strip() for r in rws_t if str(r.get(col_t) or "").strip()}
                            if 2 <= len(vals_c) <= 30 and len(coll_set & vals_c) >= 2:
                                uniq_cands.append((fp_t, col_t, rws_t))
                    if len(uniq_cands) == 1:
                        bound_targets = uniq_cands

            for fp_t, col_t, rws_t in bound_targets:
                vals_t = {str(r.get(col_t) or "").strip() for r in rws_t if str(r.get(col_t) or "").strip()}
                if not (2 <= len(vals_t) <= 30):
                    continue
                exact_hits = coll_set & vals_t
                if len(exact_hits) < 2:
                    continue
                unmatched_csv = sorted(vals_t - coll_set)
                zero_script_keys = sorted(coll_set - vals_t)
                if not unmatched_csv or not zero_script_keys:
                    continue
                for u_csv in unmatched_csv:
                    u_toks = {t for t in re.split(r"[^a-z0-9]+", u_csv.lower()) if len(t) >= 3}
                    for z_key in zero_script_keys:
                        z_toks = {t for t in re.split(r"[^a-z0-9]+", z_key.lower()) if len(t) >= 3}
                        if not u_toks or not z_toks:
                            continue
                        ov = len(u_toks & z_toks) / float(max(1, min(len(u_toks), len(z_toks))))
                        if ov >= 0.50 and (coll_nm, u_csv) not in seen_cat_mm:
                            seen_cat_mm.add((coll_nm, u_csv))
                            findings.append(
                                {
                                    "rule_code": "ZERO_SAMPLE_CATEGORY_KEY_MISMATCH",
                                    "severity": "CRITICAL",
                                    "line": coll_ln,
                                    "file": fname,
                                    "table": fp_t.name,
                                    "column": col_t,
                                    "detail": (
                                        f"Category map '{coll_nm}' looks up {z_key!r} (0 matching rows in "
                                        f"'{fp_t.name}:{col_t}'), silently dropping real category {u_csv!r}."
                                    ),
                                }
                            )
                            break

    # D) FDR_LABEL_WITHOUT_PASSING_FDR_DATA (v3.7.0 T-FP-04 / DANQING-004 fix):
    #    Check union of tables in scope, recognize Abs_BH_WithinLineage, exempt 0/N, 0 DEGs, and `if *.any():` guarded branches!
    _fdr_claim_rx = re.compile(r"(?i)(?:\b(?:bh[-_\s]?)?fdr|\bq)\s*[<≤]\s*0\.05\b")
    _fdr_neg_rx = re.compile(
        r"(?i)(?:\b0\s*/\s*\d+\b|\b0\s+(?:degs?|genes?|pairs?|hits?|features?|rows?|significant)\b|"
        r"\bnone\b|\bno\s+(?:pair|gene|feature|hit|row|deg)s?\s+(?:pass|reach)|nominal|exploratory|≥\s*0\.05|>=\s*0\.05)"
    )
    # v4.0.7: Recognize BH_91 / BH_Family / BH_8 / OS_BH91_Firth aliases while excluding non-p BH metadata
    _fdr_col_rx_v362 = re.compile(
        r"(?i)(?:(?:^|_)(?:fdr|bh_fdr|fdr_bh|bh_(?:within|global|adj|corr)\w*|padj|p_adj|adj_p|q_?val(?:ue)?|bonferroni|holm)(?:$|_)|(?:^|_)bh(?:\d+)?(?:$|_))"
    )
    _fdr_meta_exclude_rx_v407 = re.compile(
        r"(?i)(?:^(?:n|num|count|pass|sig)_|(?:^|_)bh_(?:method|scope|flag|note|notes|comment|mode|type|id|name|col|column|test|source|basis|cutoff|thresh|status|call|tier|label|rank|group|stratum|count|counts|size|pool_size|n)(?:$|_))"
    )
    _raw_p_col_rx_v362 = re.compile(r"(?i)(?:^|_)(?:p|pval|p_val|p_value|perm_?p|blockperm|wilcox_p|mwu_p|cox_p)(?:$|_)")

    # Lines guarded inside `if <expr>.any():` blocks
    any_guarded_lines: set[int] = set()
    for nd in ast.walk(tree):
        if isinstance(nd, ast.If):
            test_src = ast.unparse(nd.test) if hasattr(ast, "unparse") else ""
            if ".any(" in test_src or "np.any(" in test_src:
                for body_n in nd.body:
                    s_b = getattr(body_n, "lineno", 0)
                    e_b = getattr(body_n, "end_lineno", s_b) or s_b
                    any_guarded_lines.update(range(s_b, e_b + 1))

    if loaded_tables:
        # v4.0.0 Phase 3: Strict Python AST variable-to-table binding (skipping `#` comment headers)
        # instead of scope-substring Cartesian cross-product matching.
        sc_df_var_tables: dict[str, tuple[Path, list[str], list[dict[str, str]]]] = {}
        for nd_a in ast.walk(tree):
            if isinstance(nd_a, ast.Assign) and len(nd_a.targets) == 1 and isinstance(nd_a.targets[0], ast.Name):
                lhs_a = nd_a.targets[0].id
                rhs_a = ast.unparse(nd_a.value) if hasattr(ast, "unparse") else ""
                if any(tok in rhs_a for tok in ("read_csv", "read_table", "read_excel", "read_parquet", "DictReader")):
                    for rel_k, t_tuple in loaded_tables.items():
                        if t_tuple[0].name in rhs_a or rel_k in rhs_a:
                            sc_df_var_tables[lhs_a] = t_tuple
                            break

        seen_fdr_lbl: set[tuple[str, str]] = set()
        for sc_name, sc_node, s_ln, e_ln, sc_txt in scopes:
            sc_fdr_hits = [
                (ln_s, txt_s)
                for ln_s, txt_s in plot_strings
                if s_ln <= ln_s <= e_ln
                and ln_s not in any_guarded_lines
                and _fdr_claim_rx.search(txt_s)
                and not _fdr_neg_rx.search(txt_s)
            ]
            if not sc_fdr_hits:
                continue
            # Strip Python comments before checking literal filenames
            sc_code_only = "\n".join(ln_r.split("#", 1)[0] for ln_r in sc_txt.splitlines())
            bound_sc_tables: list[tuple[Path, list[str], list[dict[str, str]]]] = []
            # 1. Tables explicitly referenced via AST Name nodes bound by read_*()
            if sc_df_var_tables:
                used_vars = {n.id for n in ast.walk(sc_node) if isinstance(n, ast.Name)}
                for vn in sorted(used_vars):
                    if vn in sc_df_var_tables:
                        bound_sc_tables.append(sc_df_var_tables[vn])
            # 2. Tables loaded directly via string-constant call inside this scope (excluding comments)
            for nd_s in ast.walk(sc_node):
                if isinstance(nd_s, ast.Call):
                    cs_txt = ast.unparse(nd_s) if hasattr(ast, "unparse") else ""
                    if any(tok in cs_txt for tok in ("read_csv", "read_table", "read_excel", "read_parquet", "open(")):
                        for rel_k, t_tuple in loaded_tables.items():
                            if t_tuple[0].name in cs_txt or rel_k in cs_txt:
                                bound_sc_tables.append(t_tuple)
            # 3. Fallback strictly for code-only (comment-stripped) literal references when no AST var bound
            if not bound_sc_tables:
                bound_sc_tables = [
                    (fp_t, flds_t, rws_t)
                    for rel_k, (fp_t, flds_t, rws_t) in loaded_tables.items()
                    if fp_t.name in sc_code_only or rel_k in sc_code_only
                ]
            sc_tables = bound_sc_tables
            if not sc_tables:
                continue
            # Deduplicate by path & evaluate UNION of tables read in this scope
            sc_tables_u = list({str(x[0]): x for x in sc_tables}.values())
            union_fdr_cols: list[tuple[Path, str, list[dict[str, str]]]] = []
            union_raw_cols: list[tuple[Path, str]] = []
            for fp_t, flds_t, rws_t in sc_tables_u:
                fc_t = [c for c in flds_t if _fdr_col_rx_v362.search(c) and not _fdr_meta_exclude_rx_v407.search(c)]
                rc_t = [c for c in flds_t if _raw_p_col_rx_v362.search(c) and c not in fc_t]
                for c in fc_t:
                    union_fdr_cols.append((fp_t, c, rws_t))
                for c in rc_t:
                    union_raw_cols.append((fp_t, c))

            ln_hit, txt_hit = sc_fdr_hits[0]
            tbl_names_label = ",".join(fp_t.name for fp_t, _, _ in sc_tables_u[:3])
            if not union_fdr_cols and union_raw_cols:
                k_f = (sc_name, tbl_names_label)
                if k_f not in seen_fdr_lbl:
                    seen_fdr_lbl.add(k_f)
                    findings.append(
                        {
                            "rule_code": "FDR_LABEL_WITHOUT_PASSING_FDR_DATA",
                            "severity": "CRITICAL",
                            "line": ln_hit,
                            "file": fname,
                            "table": tbl_names_label,
                            "detail": (
                                f"Scope '{sc_name}' labels {txt_hit[:60]!r} with 'FDR<0.05', but union of upstream tables "
                                f"[{tbl_names_label}] has ZERO FDR/adjusted-p columns (only raw/perm p columns {[c for _, c in union_raw_cols][:3]})."
                            ),
                        }
                    )
            elif union_fdr_cols:
                fdr_vals_all: list[float] = []
                for _fp_t, fc, rws_t in union_fdr_cols:
                    for rw in rws_t:
                        raw_v = rw.get(fc)
                        try:
                            fv = float(raw_v)  # type: ignore[arg-type]
                            if math.isfinite(fv) and 0.0 <= fv <= 1.0:
                                fdr_vals_all.append(fv)
                        except (TypeError, ValueError):
                            pass
                if fdr_vals_all and min(fdr_vals_all) >= 0.05:
                    k_f = (sc_name, tbl_names_label)
                    if k_f not in seen_fdr_lbl:
                        seen_fdr_lbl.add(k_f)
                        findings.append(
                            {
                                "rule_code": "FDR_LABEL_WITHOUT_PASSING_FDR_DATA",
                                "severity": "CRITICAL",
                                "line": ln_hit,
                                "file": fname,
                                "table": tbl_names_label,
                                "min_fdr": round(min(fdr_vals_all), 6),
                                "detail": (
                                    f"Scope '{sc_name}' labels {txt_hit[:60]!r} with 'FDR<0.05', but 0/{len(fdr_vals_all)} "
                                    f"values across [{tbl_names_label}] pass FDR<0.05 (min={min(fdr_vals_all):.6f})."
                                ),
                            }
                        )

    # v3.7.0 (BS-09 & BS-12): SOLID_MARKER_ON_NON_FDR_Q, LEGEND_MARKER_SHAPE_PARITY, GROUP_HEADER_ENTITY_TAXONOMY_MISMATCH
    findings.extend(_audit_v370_marker_and_taxonomy_blindspots(src, tree, fname, loaded_tables))

    # v3.4.2 R26+R27 Iron-Law Checks: BARE_SAVEFIG_WITHOUT_VERIFIED, UNCENTERED_DIVERGING_HEATMAP_NORM, MIXED_UNIT_SINGLE_AXIS
    findings.extend(audit_script_v342_r27_iron_laws(src, tree, script_path, allow_bare_savefig=allow_bare_savefig))

    return findings


_DIVERGING_CMAPS_V342 = {
    "rdbu", "rdbu_r", "coolwarm", "coolwarm_r", "bwr", "bwr_r",
    "seismic", "seismic_r", "piyg", "piyg_r", "prgn", "prgn_r",
    "brbg", "brbg_r", "vlag", "vlag_r", "icefire", "icefire_r",
}
_MIXED_P_FDR_RE = re.compile(r"(?i)\b(?:bh[-_\s]?fdr|fdr|q[-_\s]?val(?:ue)?)\b")
_MIXED_P_RAW_RE = re.compile(r"(?i)\b(?:raw[\s_-]?p|unadj(?:usted)?[\s_-]?p|nominal[\s_-]?p)\b")
_MIXED_UNIT_FAMS_V342: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("HR", re.compile(r"(?i:\bhazard\s+ratio\b)|\bHR\b")),
    ("LOG2FC", re.compile(r"(?i)\blog2?\s*_?\s*fc\b|\blog2?\s+fold[\s-]+change\b")),
    ("FOLD", re.compile(r"(?i)\bfold(?:\s+change|\s+enrichment|\s+jump|\s+ratio)?\b|\b\d+(?:\.\d+)?x\s+fold\b")),
    ("PCT", re.compile(r"(?i)\bpercent(?:age)?\b|\(\s*%\s*\)|(?<!\w)%(?!\w)")),
    ("R2", re.compile(r"(?i:\bvariance\s+explained\b)|\bR[²2]\b|\bR\^2\b")),
    ("ICC", re.compile(r"(?i:\bintraclass\s+correlation\b)|\bICC\b")),
)


def _eval_num_lit(node: ast.AST | None) -> float | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _eval_num_lit(node.operand)
        if inner is not None:
            return -inner if isinstance(node.op, ast.USub) else inner
    return None


def _collect_str_lits(node: ast.AST | None) -> list[str]:
    if node is None:
        return []
    out: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.append(sub.value)
    return out


def audit_script_v342_r27_iron_laws(
    src: str,
    tree: ast.AST,
    script_path: Path,
    *,
    allow_bare_savefig: bool = False,
) -> list[dict[str, Any]]:
    """Danqing v3.4.2 mechanical iron-law checks (R26+R27):
    1) BARE_SAVEFIG_WITHOUT_VERIFIED
    2) UNCENTERED_DIVERGING_HEATMAP_NORM
    3) MIXED_UNIT_SINGLE_AXIS
    """
    findings: list[dict[str, Any]] = []
    fname = script_path.name

    # 1. v3.5.0 Per-call AST BARE_SAVEFIG_WITHOUT_VERIFIED + CLIPPING_GATE_DISABLED + escape/literal guards
    from .render_probes_v350 import audit_script_v350_anti_gaming

    findings.extend(
        audit_script_v350_anti_gaming(src, tree, script_path, allow_bare_savefig=allow_bare_savefig)
    )

    # 2. UNCENTERED_DIVERGING_HEATMAP_NORM
    if "# DIVERGING_NORM_VERIFIED:" not in src:
        has_centered_norm_import_or_use = bool(
            re.search(r"\b(?:TwoSlopeNorm|CenteredNorm)\b", src)
        )
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn_name = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
            if fn_name not in {"imshow", "pcolormesh", "heatmap", "matshow"}:
                continue
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            cmap_node = kw.get("cmap")
            cmap_val = cmap_node.value if (isinstance(cmap_node, ast.Constant) and isinstance(cmap_node.value, str)) else ""
            if cmap_val.strip().lower() not in _DIVERGING_CMAPS_V342:
                continue
            if "norm" in kw or "center" in kw:
                continue
            vmin = _eval_num_lit(kw.get("vmin"))
            vmax = _eval_num_lit(kw.get("vmax"))
            if vmin is not None and vmax is not None and vmin < 0.0 < vmax:
                asym = abs(abs(vmin) - abs(vmax)) / max(abs(vmin), abs(vmax))
                if asym > 0.15:
                    ln = getattr(node, "lineno", 1)
                    findings.append(
                        {
                            "rule_code": "UNCENTERED_DIVERGING_HEATMAP_NORM",
                            "severity": "CRITICAL",
                            "line": ln,
                            "file": fname,
                            "detail": (
                                f"Line {ln} calls {fn_name}(cmap='{cmap_val}', vmin={vmin}, vmax={vmax}) with asymmetric bounds "
                                f"(asymmetry={asym:.2f}) and no TwoSlopeNorm/CenteredNorm/center=0; zero is shifted off neutral."
                            ),
                        }
                    )
                    break

    # 3. MIXED_UNIT_SINGLE_AXIS (FDR + raw p on same axis, or >=2 incompatible physical/stat unit families on one axis/tick list)
    if "# MIXED_UNIT_AXIS_VERIFIED:" not in src:
        seen_mixed_ln: set[int] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn_name = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
            if fn_name not in {"set_xlabel", "set_ylabel", "xlabel", "ylabel", "set_xticklabels", "set_yticklabels", "xticks", "yticks"}:
                continue
            lits = _collect_str_lits(node)
            if not lits:
                continue
            joined = " | ".join(lits)
            ln = getattr(node, "lineno", 1)
            if ln in seen_mixed_ln:
                continue
            # Case A: BH-FDR + raw/unadjusted p on same axis
            if _MIXED_P_FDR_RE.search(joined) and _MIXED_P_RAW_RE.search(joined):
                seen_mixed_ln.add(ln)
                findings.append(
                    {
                        "rule_code": "MIXED_UNIT_SINGLE_AXIS",
                        "severity": "CRITICAL",
                        "line": ln,
                        "file": fname,
                        "detail": (
                            f"Line {ln} {fn_name}() mixes BH-FDR/q-value and raw/unadjusted p-value on the same axis: '{joined[:120]}'."
                        ),
                    }
                )
                continue
            # Case B: >=2 incompatible unit families (HR / log2FC / Fold / % / R² vs ICC) on same axis
            fams_hit = [fam for fam, pat in _MIXED_UNIT_FAMS_V342 if pat.search(joined)]
            # Ignore benign single-concept "log2 fold change" which matches both LOG2FC and FOLD
            if "LOG2FC" in fams_hit and "FOLD" in fams_hit and not re.search(r"(?i)(?<!log2\s)(?<!log\s)\bfold\b", joined):
                fams_hit = [f for f in fams_hit if f != "FOLD"]
            if len(fams_hit) >= 2 and (
                len(fams_hit) >= 3
                or "HR" in fams_hit
                or ("LOG2FC" in fams_hit and "PCT" in fams_hit)
                or ("R2" in fams_hit and "ICC" in fams_hit)
            ):
                seen_mixed_ln.add(ln)
                findings.append(
                    {
                        "rule_code": "MIXED_UNIT_SINGLE_AXIS",
                        "severity": "CRITICAL",
                        "line": ln,
                        "file": fname,
                        "detail": (
                            f"Line {ln} {fn_name}() mixes incompatible statistical/physical units {fams_hit} on a single axis: '{joined[:120]}'."
                        ),
                    }
                )

    # 4. v3.6.2 / v5.8.0: PREPLOT_CLIP_WITHOUT_COLORBAR_EXTEND — catch np.clip()/aliased/.clip() before scatter/imshow
    #    paired with colorbar() lacking extend='max'/'min'/'both' (scoped to direct non-nested body; no sibling fallback)
    _BOUNDED_PROB_TARGET_RE = re.compile(
        r"(?:prob|alpha|weight|frac|pct|prop|rgba?|cdf|ecdf|norm|p_val|pval|fdr|opacity|^q_)",
        re.IGNORECASE,
    )
    _UNBOUNDED_BIO_TARGET_RE = re.compile(
        r"(?:surv|hr|score|expr|lfc|log2?fc|log10|neglog|beta|delta|cox|wald|odds|t_stat|change|kg|diversity|hazard|stat|count|fold|^z$|^g$|^z_|^g_)",
        re.IGNORECASE,
    )
    if "# CLIPPING_DISCLOSED:" not in src and "# CLIPPING_OPT_OUT_VERIFIED:" not in src:
        def _is_num_const(nd: ast.AST) -> float | None:
            if isinstance(nd, ast.Constant) and isinstance(nd.value, (int, float)) and not isinstance(nd.value, bool):
                return float(nd.value)
            if (
                isinstance(nd, ast.UnaryOp)
                and isinstance(nd.op, (ast.USub, ast.UAdd))
                and isinstance(nd.operand, ast.Constant)
                and isinstance(nd.operand.value, (int, float))
                and not isinstance(nd.operand.value, bool)
            ):
                v = float(nd.operand.value)
                return -v if isinstance(nd.op, ast.USub) else v
            return None

        def _is_bounded_prob_target(target_node: ast.AST | None) -> bool:
            if target_node is None:
                return False
            ids: list[str] = [n.id for n in ast.walk(target_node) if isinstance(n, ast.Name)]
            attrs: list[str] = [n.attr for n in ast.walk(target_node) if isinstance(n, ast.Attribute)]
            strs: list[str] = [
                str(n.value) for n in ast.walk(target_node)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)
            ]
            toks = ids + attrs + strs
            if not toks:
                return False
            if any(_UNBOUNDED_BIO_TARGET_RE.search(t) for t in toks):
                return False
            return any(_BOUNDED_PROB_TARGET_RE.search(t) for t in toks)

        _np_aliases: set[str] = {"np", "numpy"}
        for _imp in ast.walk(tree):
            if isinstance(_imp, ast.Import):
                for _al in _imp.names:
                    if _al.name == "numpy" and _al.asname:
                        _np_aliases.add(_al.asname)

        def _unwrap_array_chain(expr: ast.AST) -> ast.AST:
            cur = expr
            for _ in range(6):
                if isinstance(cur, ast.Attribute) and cur.attr == "values":
                    cur = cur.value
                    continue
                if isinstance(cur, ast.Call):
                    if (
                        isinstance(cur.func, ast.Attribute)
                        and cur.func.attr in {"astype", "to_numpy", "reshape", "ravel", "flatten"}
                    ):
                        cur = cur.func.value
                        continue
                    if (
                        isinstance(cur.func, ast.Attribute)
                        and cur.func.attr in {"asarray", "array", "Series"}
                        and cur.args
                    ):
                        cur = cur.args[0]
                        continue
                    if isinstance(cur.func, ast.Name) and cur.func.id in {"asarray", "array", "Series"} and cur.args:
                        cur = cur.args[0]
                        continue
                break
            return cur

        def _is_clip_call(raw_expr: ast.AST) -> bool:
            expr = _unwrap_array_chain(raw_expr)
            if not isinstance(expr, ast.Call):
                return False
            is_method = isinstance(expr.func, ast.Attribute) and expr.func.attr == "clip"
            is_func = isinstance(expr.func, ast.Name) and expr.func.id == "clip"
            if not (is_method or is_func):
                return False
            lo_val: float | None = None
            hi_val: float | None = None
            target_node: ast.AST | None = None
            is_np_mod_call = (
                isinstance(expr.func, ast.Attribute)
                and isinstance(expr.func.value, ast.Name)
                and expr.func.value.id in _np_aliases
            ) or (
                isinstance(expr.func, ast.Attribute)
                and isinstance(expr.func.value, ast.Attribute)
                and expr.func.value.attr == "ma"
                and isinstance(expr.func.value.value, ast.Name)
                and expr.func.value.value.id in _np_aliases
            )
            if is_func or is_np_mod_call:
                target_node = expr.args[0] if expr.args else next((kw.value for kw in expr.keywords if kw.arg == "a"), None)
                if len(expr.args) >= 2:
                    lo_val = _is_num_const(expr.args[1])
                if len(expr.args) >= 3:
                    hi_val = _is_num_const(expr.args[2])
            else:
                target_node = expr.func.value if isinstance(expr.func, ast.Attribute) else None
                if len(expr.args) >= 1:
                    lo_val = _is_num_const(expr.args[0])
                if len(expr.args) >= 2:
                    hi_val = _is_num_const(expr.args[1])
            for kw in expr.keywords:
                if kw.arg in {"a_min", "lower"}:
                    v = _is_num_const(kw.value)
                    if v is not None:
                        lo_val = v
                elif kw.arg in {"a_max", "upper"}:
                    v = _is_num_const(kw.value)
                    if v is not None:
                        hi_val = v
            if (
                lo_val is not None
                and hi_val is not None
                and abs(lo_val - 0.0) <= 1e-12
                and abs(hi_val - 1.0) <= 1e-12
                and _is_bounded_prob_target(target_node)
            ):
                return False
            return True

        def _iter_direct_nodes(scope_node: ast.AST):
            """Yield AST nodes strictly inside `scope_node` without descending into nested def/class."""
            stack = list(ast.iter_child_nodes(scope_node))
            while stack:
                nd = stack.pop()
                if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                yield nd
                stack.extend(ast.iter_child_nodes(nd))

        def _receiver_key_local(call_nd: ast.Call) -> str:
            if isinstance(call_nd.func, ast.Attribute):
                return ast.unparse(call_nd.func.value)
            return ""

        func_scopes_clip: list[ast.AST] = [
            nd for nd in ast.walk(tree) if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        # Also inspect module top-level statements if any exist outside defs
        mod_stmts = [s for s in getattr(tree, "body", []) if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        if not func_scopes_clip:
            func_scopes_clip = [tree]
        elif mod_stmts:
            mod_shell = ast.Module(body=mod_stmts, type_ignores=[])
            func_scopes_clip.append(mod_shell)

        seen_clip_ln: set[int] = set()
        for fsc in func_scopes_clip:
            clipped_vars: set[str] = set()
            clip_plots: list[tuple[int, str, str]] = []  # (lineno, ax_recv, assigned_mappable)
            cbar_infos: list[tuple[str, str, bool]] = []  # (mappable_arg, ax_kw, has_extend)
            direct_nodes = list(_iter_direct_nodes(fsc))
            for nd in direct_nodes:
                if isinstance(nd, ast.Assign) and _is_clip_call(nd.value):
                    for tgt in nd.targets:
                        if isinstance(tgt, ast.Name):
                            clipped_vars.add(tgt.id)
                elif isinstance(nd, ast.AnnAssign) and nd.value is not None and _is_clip_call(nd.value):
                    if isinstance(nd.target, ast.Name):
                        clipped_vars.add(nd.target.id)
            for nd in direct_nodes:
                if isinstance(nd, ast.Assign) and isinstance(nd.value, ast.Call):
                    mappable_nm = nd.targets[0].id if (len(nd.targets) == 1 and isinstance(nd.targets[0], ast.Name)) else ""
                    call_nd = nd.value
                elif isinstance(nd, ast.AnnAssign) and isinstance(nd.value, ast.Call):
                    mappable_nm = nd.target.id if isinstance(nd.target, ast.Name) else ""
                    call_nd = nd.value
                elif isinstance(nd, ast.Call):
                    mappable_nm = ""
                    call_nd = nd
                else:
                    continue
                fn_c = call_nd.func.attr if isinstance(call_nd.func, ast.Attribute) else (call_nd.func.id if isinstance(call_nd.func, ast.Name) else "")
                if fn_c == "colorbar":
                    has_ext = any(
                        kw.arg == "extend" and isinstance(kw.value, ast.Constant) and str(kw.value.value).lower() in ("max", "min", "both")
                        for kw in call_nd.keywords
                    )
                    map_arg = ast.unparse(call_nd.args[0]) if call_nd.args else ""
                    ax_kw = next((ast.unparse(kw.value) for kw in call_nd.keywords if kw.arg == "ax" and kw.value is not None), "")
                    cbar_infos.append((map_arg, ax_kw, has_ext))
                elif fn_c in {"scatter", "imshow", "pcolormesh", "hexbin"}:
                    check_nodes: list[ast.AST] = []
                    if fn_c == "scatter":
                        for kw in call_nd.keywords:
                            if kw.arg == "c":
                                check_nodes.append(kw.value)
                        if len(call_nd.args) >= 4:
                            check_nodes.append(call_nd.args[3])
                    else:
                        if call_nd.args:
                            check_nodes.append(call_nd.args[0])
                    hit_clip = any(
                        _is_clip_call(cn) or any(isinstance(sub, ast.Name) and sub.id in clipped_vars for sub in ast.walk(cn))
                        for cn in check_nodes
                    )
                    if hit_clip:
                        clip_plots.append((int(getattr(call_nd, "lineno", 1)), _receiver_key_local(call_nd), mappable_nm))
            # Match each clipped plot strictly against its own mappable/panel colorbar (never let sibling extend="both" excuse it!)
            for cp_ln, ax_recv, map_nm in clip_plots:
                if not cbar_infos or cp_ln in seen_clip_ln:
                    continue
                matched_cb = [
                    cb for cb in cbar_infos
                    if (map_nm and cb[0] == map_nm) or (ax_recv and cb[1] == ax_recv)
                ]
                cand_cbs = matched_cb if matched_cb else [cb for cb in cbar_infos if not cb[0] and not cb[1]]
                if not cand_cbs:
                    continue
                if any(not cb[2] for cb in cand_cbs) and not (matched_cb and all(cb[2] for cb in matched_cb)):
                    seen_clip_ln.add(cp_ln)
                    findings.append(
                        {
                            "rule_code": "COLORBAR_CLIPPING_WITHOUT_EXTEND",
                            "severity": "HIGH",
                            "line": cp_ln,
                            "file": fname,
                            "detail": (
                                f"Line {cp_ln} passes pre-clipped np.clip()/.clip() data into a color-mapped plot "
                                "while its colorbar() omits extend='max'/'min'/'both' (silent saturation clipping)."
                            ),
                        }
                    )
            # v4.2.0: HEATMAP_MISSING_COLORBAR_WITH_CLIPPING (WARNING) — TwoSlopeNorm + np.clip + heatmap/ScalarMappable without colorbar()
            has_two_slope = any(
                isinstance(nd, ast.Call)
                and (
                    (isinstance(nd.func, ast.Attribute) and nd.func.attr == "TwoSlopeNorm")
                    or (isinstance(nd.func, ast.Name) and nd.func.id == "TwoSlopeNorm")
                )
                for nd in direct_nodes
            )
            has_any_nonprob_clip = any(_is_clip_call(nd) for nd in direct_nodes)
            hm_call_ln: int | None = None
            for nd in direct_nodes:
                if isinstance(nd, ast.Call):
                    fn_h = nd.func.attr if isinstance(nd.func, ast.Attribute) else (nd.func.id if isinstance(nd.func, ast.Name) else "")
                    if fn_h in {"imshow", "pcolormesh", "pcolor", "ScalarMappable", "Rectangle"}:
                        if fn_h != "Rectangle" or any(kw.arg in {"facecolor", "fc"} for kw in nd.keywords):
                            hm_call_ln = getattr(nd, "lineno", 1)
                            break
            if has_two_slope and has_any_nonprob_clip and hm_call_ln is not None and not cbar_infos:
                findings.append(
                    {
                        "rule_code": "HEATMAP_MISSING_COLORBAR_WITH_CLIPPING",
                        "severity": "WARNING",
                        "evidence_tier": "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT",
                        "line": hm_call_ln,
                        "file": fname,
                        "detail": (
                            f"Line {hm_call_ln} applies TwoSlopeNorm with non-[0,1] clipping on a heatmap/ScalarMappable "
                            "without attaching a colorbar() in the same scope."
                        ),
                    }
                )

    return findings


def _audit_v370_marker_and_taxonomy_blindspots(
    src: str,
    tree: ast.AST,
    fname: str,
    loaded_tables: dict[str, tuple[Path, list[str], list[dict[str, str]]]],
) -> list[dict[str, Any]]:
    """v3.7.0 BS-09 & BS-12: SOLID_MARKER_ON_NON_FDR_Q, LEGEND_MARKER_SHAPE_PARITY, GROUP_HEADER_ENTITY_TAXONOMY_MISMATCH."""
    out: list[dict[str, Any]] = []

    # 1. SOLID_MARKER_ON_NON_FDR_Q: solid marker drawn for q >= 0.05 / q < 0.20 without raw P / nominal legend disclosure
    # v4.0.2: Accurately detect hollow markers across mfc/markerfacecolor/facecolors/facecolor/fc/fillstyle and white+colored-edge markers.
    def _str_kw_val(kw_d: dict[str, ast.AST], *names: str) -> str | None:
        for nm in names:
            nd_v = kw_d.get(nm)
            if isinstance(nd_v, ast.Constant) and isinstance(nd_v.value, str):
                return nd_v.value.strip().lower()
        return None

    def _is_hollow_marker(kw_d: dict[str, ast.AST]) -> bool:
        fillstyle_v = _str_kw_val(kw_d, "fillstyle")
        if fillstyle_v == "none":
            return True
        fill_v = _str_kw_val(kw_d, "markerfacecolor", "mfc", "facecolors", "facecolor", "fc", "color")
        if fill_v in {"none", "transparent"}:
            return True
        if fill_v in {"white", "#ffffff", "#fff", "w"}:
            # Treat white-filled marker as hollow when an edge color kwarg is explicitly provided (and not white/none)
            edge_node = kw_d.get("markeredgecolor") or kw_d.get("mec") or kw_d.get("edgecolors") or kw_d.get("edgecolor") or kw_d.get("ec")
            if edge_node is not None:
                edge_lit = _str_kw_val(kw_d, "markeredgecolor", "mec", "edgecolors", "edgecolor", "ec")
                if edge_lit is None or edge_lit not in {"none", "white", "#ffffff", "#fff", "w", "transparent"}:
                    return True
        # Also accept numeric white RGBA/RGB tuple e.g. (1, 1, 1) with explicit non-white edge color
        for nm in ("markerfacecolor", "mfc", "facecolors", "facecolor", "fc"):
            nd_v = kw_d.get(nm)
            if isinstance(nd_v, ast.Tuple) and len(nd_v.elts) in (3, 4):
                nums = [
                    float(e.value)
                    for e in nd_v.elts[:3]
                    if isinstance(e, ast.Constant) and isinstance(e.value, (int, float))
                ]
                if len(nums) == 3 and all(abs(x - 1.0) <= 1e-6 for x in nums):
                    edge_node = kw_d.get("markeredgecolor") or kw_d.get("mec") or kw_d.get("edgecolors") or kw_d.get("edgecolor") or kw_d.get("ec")
                    if edge_node is not None:
                        return True
        return False

    has_raw_p_disclosure = bool(re.search(r"(?i)(?:raw\s*p\s*<\s*0\.05|nominal\s*p\s*<\s*0\.05|unadjusted\s*p)", src))
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Call):
            fn = nd.func.attr if isinstance(nd.func, ast.Attribute) else (nd.func.id if isinstance(nd.func, ast.Name) else "")
            if fn in {"scatter", "plot", "Line2D"}:
                kw_map = {kw.arg: kw.value for kw in nd.keywords if kw.arg}
                lbl_s = kw_map["label"].value if ("label" in kw_map and isinstance(kw_map["label"], ast.Constant) and isinstance(kw_map["label"].value, str)) else ""
                if lbl_s and not has_raw_p_disclosure:
                    m_q = re.search(r"(?i)\bq\s*(?P<op>=|≥|>=|<=|<)\s*(?P<val>0?\.\d+)", lbl_s)
                    if m_q:
                        op_s = m_q.group("op")
                        qv = float(m_q.group("val"))
                        non_fdr = (op_s in {"=", "≥", ">="} and qv >= 0.05) or (op_s in {"<", "<="} and qv > 0.05)
                        if non_fdr and not _is_hollow_marker(kw_map):
                            out.append(
                                {
                                    "rule_code": "SOLID_MARKER_ON_NON_FDR_Q",
                                    "severity": "HIGH",
                                    "line": getattr(nd, "lineno", 1),
                                    "file": fname,
                                    "detail": (
                                        f"Solid/filled marker labeled '{lbl_s[:60]}' (q {op_s} {qv:g}) lacks explicit "
                                        "'raw P < 0.05' / 'nominal' legend rule disclosure."
                                    ),
                                }
                            )

    # 2. LEGEND_MARKER_SHAPE_PARITY: series scatter/plot marker differs from Line2D legend handle for same label
    series_markers: dict[str, tuple[str, int]] = {}
    legend_markers: dict[str, tuple[str, int]] = {}
    for nd in ast.walk(tree):
        if not isinstance(nd, ast.Call):
            continue
        fn = nd.func.attr if isinstance(nd.func, ast.Attribute) else (nd.func.id if isinstance(nd.func, ast.Name) else "")
        kw_map = {kw.arg: kw.value for kw in nd.keywords if kw.arg}
        if "label" in kw_map and "marker" in kw_map and isinstance(kw_map["label"], ast.Constant) and isinstance(kw_map["marker"], ast.Constant):
            lbl = str(kw_map["label"].value).strip()
            mk = str(kw_map["marker"].value).strip()
            if not lbl or not mk:
                continue
            if fn in {"scatter", "plot"}:
                series_markers.setdefault(lbl, (mk, getattr(nd, "lineno", 1)))
            elif fn == "Line2D":
                legend_markers.setdefault(lbl, (mk, getattr(nd, "lineno", 1)))
    for lbl, (smk, sln) in series_markers.items():
        if lbl in legend_markers and legend_markers[lbl][0] != smk:
            out.append(
                {
                    "rule_code": "LEGEND_MARKER_SHAPE_PARITY",
                    "severity": "HIGH",
                    "line": sln,
                    "file": fname,
                    "label": lbl,
                    "detail": (
                        f"Series '{lbl}' plotted with marker={smk!r} but Line2D legend handle uses "
                        f"marker={legend_markers[lbl][0]!r}."
                    ),
                }
            )

    # 3. GROUP_HEADER_ENTITY_TAXONOMY_MISMATCH (e.g. HCC accession GSE287319 placed under 'PDAC / NSCLC / CRC / HN')
    non_hcc_hdr_re = re.compile(r"(?i)\b(?:non[- ]?hcc|non[- ]?liver|pdac\s*/\s*nsclc|nsclc\s*/\s*crc)\b")
    hcc_tax_re = re.compile(r"(?i)\b(?:hcc|lihc|hepatocellular|liver\s+cancer)\b")
    if loaded_tables and non_hcc_hdr_re.search(src):
        hcc_accs: set[str] = set()
        for fp_t, flds_t, rws_t in {str(v[0]): v for v in loaded_tables.values()}.values():
            ct_col = next((c for c in flds_t if re.search(r"(?i)cancer_?type|tumor_?type|indication|cohort_?type", c)), None)
            acc_col = next((c for c in flds_t if re.search(r"(?i)accession|dataset|gse|cohort_?id", c)), None)
            if not ct_col:
                continue
            for rw in rws_t:
                ct_val = str(rw.get(ct_col) or "")
                if hcc_tax_re.search(ct_val):
                    raw_id = str(rw.get(acc_col) or "") if acc_col else " ".join(rw.values())
                    for m_g in re.finditer(r"\b(?:GSE\d{4,}|EGAS\d+|ZENODO\d+)\b", raw_id, re.I):
                        hcc_accs.add(m_g.group(0).upper())
        if hcc_accs:
            for ln_no, raw_ln in enumerate(src.splitlines(), 1):
                if non_hcc_hdr_re.search(raw_ln):
                    win = "\n".join(src.splitlines()[max(0, ln_no - 3) : min(len(src.splitlines()), ln_no + 15)])
                    for acc in sorted(hcc_accs):
                        if acc in win.upper():
                            out.append(
                                {
                                    "rule_code": "GROUP_HEADER_ENTITY_TAXONOMY_MISMATCH",
                                    "severity": "CRITICAL",
                                    "line": ln_no,
                                    "file": fname,
                                    "accession": acc,
                                    "detail": (
                                        f"Line {ln_no} groups HCC accession '{acc}' (source Cancer_Type indicates HCC/liver) "
                                        "under a non-HCC/non-liver group header."
                                    ),
                                }
                            )
                            break
    return out


def audit_cross_script_cutpoint_switches(scripts: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Detect undisclosed patient-stratification cutpoint switches across scripts/panels in a bundle."""
    from .triad_contract import load_merged_domain_pack_lists

    dp_legacy = [t for t in (load_merged_domain_pack_lists().get("domain_terms_legacy_migrated") or ()) if re.match(r"^[A-Z]{3,}\d+$", t)]
    dp_tail_alt = ("|" + "|".join(re.escape(t) for t in sorted(set(dp_legacy)))) if dp_legacy else ""
    tail_rx = re.compile(rf"(?i)(?:Coupling_Group|DISC8{dp_tail_alt}|thr_x\s*=\s*-0\.95|Tail\s*<\s*-0\.95)")

    regimes_by_panel: list[tuple[str, str, int, str]] = []  # (file, scope, line, regime)
    for sp in scripts:
        p = Path(sp)
        if not p.is_file() or p.suffix.lower() != ".py":
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
        except OSError as exc_p:
            sys.stderr.write(f"[danqing.visual_forensics_v321] unreadable script '{p}': {exc_p}\n")
            continue
        if "# CROSS_PANEL_CUTPOINT_DISCLOSED:" in src:
            continue
        lines = src.splitlines()
        try:
            tree = ast.parse(src, filename=str(p))
        except SyntaxError:
            continue
        for sc_name, _, s_ln, _, sc_txt in _extract_scopes(tree, lines):
            has_med = bool(re.search(r"(?i)(?:Med_TwoHit_Tier|Med\s*[×x]\s*Med|Prespecified_Median_x_Median)", sc_txt))
            has_tail = bool(tail_rx.search(sc_txt))
            if has_med and not has_tail:
                regimes_by_panel.append((p.name, sc_name, s_ln, "MedxMed"))
            elif has_tail and not has_med:
                regimes_by_panel.append((p.name, sc_name, s_ln, "Tail_095_DISC8"))

    med_hits = [r for r in regimes_by_panel if r[3] == "MedxMed"]
    tail_hits = [r for r in regimes_by_panel if r[3] == "Tail_095_DISC8"]
    if med_hits and tail_hits:
        m0 = med_hits[0]
        t0 = tail_hits[0]
        return [
            {
                "rule_code": "UNDISCLOSED_CROSS_PANEL_CUTPOINT_SWITCH",
                "severity": "CRITICAL",
                "line": t0[2],
                "file": t0[0],
                "detail": (
                    f"Undisclosed cross-panel cutpoint switch: '{m0[0]}:{m0[1]}' stratifies by MedxMed "
                    f"while '{t0[0]}:{t0[1]}' switches to Tail<-0.95/DISC8 without # CROSS_PANEL_CUTPOINT_DISCLOSED:."
                ),
            }
        ]
    return []


# ---------------------------------------------------------------------------
# v4.0.10 / v4.1.0 Visual Forensics Rules (WARNING, TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT)
# ---------------------------------------------------------------------------
_FOOTNOTE_GLYPHS_V410: tuple[str, ...] = ("†", "‡", "§")
_FOOTNOTE_HEADER_DEF_RE = re.compile(
    r"(?i)^\s*(?:note|notes|footnote|footnotes|caption|legend|source|summary|注)\s*[:：]"
)
_FOOTNOTE_KW_DEF_RE = re.compile(
    r"(?i)(?:[:=]|note|source|adjusted|excluded|exploratory|descriptive|stratified|missing|see\b|ci\b|fdr\b|model|cohort|subset)"
)
_FOOTNOTE_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*[;·|]\s*|\s{2,}|\.\s+(?=[*†‡§△◇■●○✕□▪▸▹]))"
)
_LEGEND_MARKER_LEAD_RE = re.compile(r"^[△◇■●○✕□▪▸▹]\s*\S")
_NUMERIC_XTICK_RE = re.compile(r"^[+−-]?\d+(?:\.\d+)?%?$")
_SVG_NUM_RE_V41 = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
_SVG_TRANSFORM_RE_V41 = re.compile(r"(matrix|translate|scale|rotate)\s*\(([^)]*)\)")


def _estimate_text_width_pt_v41(text: str, fs_pt: float) -> float:
    """Measure DejaVu Sans text width in pt (cached); fallback to 0.56*fs*len if matplotlib unavailable."""
    return _estimate_text_width_pt_v41_cached(str(text), round(float(fs_pt), 2))


def _make_text_width_estimator():
    import functools

    try:
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath

        fp = FontProperties(family=["DejaVu Sans", "Arial", "Helvetica"])

        @functools.lru_cache(maxsize=1024)
        def _measure(txt: str, fs_r: float) -> float:
            if not txt or fs_r <= 0:
                return 0.0
            try:
                return float(TextPath((0, 0), txt, size=fs_r, prop=fp).get_extents().width)
            except (ValueError, RuntimeError):
                return len(txt) * 0.56 * fs_r

        return _measure
    except ImportError:
        @functools.lru_cache(maxsize=1024)
        def _measure_fb(txt: str, fs_r: float) -> float:
            return len(txt) * 0.56 * max(0.0, fs_r)

        return _measure_fb


_estimate_text_width_pt_v41_cached = _make_text_width_estimator()


def _parse_svg_length_pt_v41(raw: str | None) -> float | None:
    if not raw:
        return None
    m = re.match(r"^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(pt|px|in|mm|cm|)?\s*$", str(raw))
    if not m:
        return None
    v = float(m.group(1))
    u = m.group(2).lower()
    if u in ("", "pt"):
        return v
    if u == "px":
        return v * 0.75
    if u == "in":
        return v * 72.0
    if u == "mm":
        return v * (72.0 / 25.4)
    if u == "cm":
        return v * (72.0 / 2.54)
    return v


def _apply_svg_translate_scale_v41(transform_expr: str | None, cur: tuple[float, float, float, float]) -> tuple[float, float, float, float, bool]:
    """Compose simple (sx, sy, tx, ty) transform; return (..., is_rotated)."""
    sx, sy, tx, ty = cur
    if not transform_expr:
        return sx, sy, tx, ty, False
    is_rot = False
    for cmd, args_s in _SVG_TRANSFORM_RE_V41.findall(transform_expr):
        nums = [float(x) for x in _SVG_NUM_RE_V41.findall(args_s)]
        if cmd == "rotate" and nums:
            if abs(nums[0] % 360.0) > 1.0 and abs((nums[0] % 360.0) - 360.0) > 1.0:
                is_rot = True
        elif cmd == "translate" and nums:
            tx += sx * nums[0]
            if len(nums) >= 2:
                ty += sy * nums[1]
        elif cmd == "scale" and nums:
            nsx = nums[0]
            nsy = nums[1] if len(nums) >= 2 else nsx
            sx *= nsx
            sy *= nsy
        elif cmd == "matrix" and len(nums) >= 6:
            a, b, c, d, e, f = nums[:6]
            if abs(b) > 1e-3 or abs(c) > 1e-3:
                is_rot = True
            tx += sx * e
            ty += sy * f
            sx *= a
            sy *= d
    return sx, sy, tx, ty, is_rot


def audit_xtick_label_collisions(
    svg_path: Path | str | None = None,
    text_records: Sequence[dict[str, Any]] | None = None,
    *,
    file_name: str = "",
    min_clearance_pt: float = 1.0,
    em_crowding_ratio: float = 0.36,
) -> list[dict[str, Any]]:
    """v4.1.0: Detect colliding or visually fused adjacent numeric x-axis tick labels.

    Inspects SVG ``<text>`` elements (preferred, exact DejaVu Sans TextPath advance widths)
    or ``text_records`` carrying ``bbox_pt``. Groups numeric labels sharing y within ``<= 1.5 pt``
    and emits ``XTICK_LABEL_COLLISION_DETECTED`` (``WARNING``, ``TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT``)
    when ``gap_pt < min_clearance_pt`` (1.0 pt) or ``gap_pt < em_crowding_ratio * max(fs1, fs2)``.
    """
    import xml.etree.ElementTree as ET

    ticks: list[tuple[float, float, float, float, str]] = []  # (y_pt, x0_pt, x1_pt, fs_pt, text)
    eff_file = file_name or (Path(svg_path).name if svg_path else "")

    if svg_path is not None and Path(svg_path).is_file():
        sp = Path(svg_path)
        try:
            root = ET.fromstring(sp.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ET.ParseError):
            root = None
        if root is not None:
            w_pt = _parse_svg_length_pt_v41(root.attrib.get("width"))
            vb = root.attrib.get("viewBox")
            user_to_pt = 1.0
            if vb:
                vb_nums = [float(x) for x in _SVG_NUM_RE_V41.findall(vb)]
                if len(vb_nums) == 4 and vb_nums[2] > 0 and w_pt and w_pt > 0:
                    user_to_pt = w_pt / vb_nums[2]

            def _walk_ticks(node: ET.Element, cur_tf: tuple[float, float, float, float], rot_acc: bool, inh_fs: float) -> None:
                sx, sy, tx, ty, rot_here = _apply_svg_translate_scale_v41(node.attrib.get("transform"), cur_tf)
                is_rot = rot_acc or rot_here
                st: dict[str, str] = {}
                raw_st = node.attrib.get("style") or ""
                for part in raw_st.split(";"):
                    if ":" in part:
                        k, v = part.split(":", 1)
                        st[k.strip().lower()] = v.strip()
                fs_pt = inh_fs
                raw_fs = node.attrib.get("font-size") or st.get("font-size")
                if raw_fs:
                    m_fs = re.match(r"^\s*([-+]?\d*\.?\d+)\s*(pt|px|)?\s*$", raw_fs, re.IGNORECASE)
                    if m_fs:
                        val_fs = float(m_fs.group(1))
                        u_fs = m_fs.group(2).lower()
                        fs_pt = val_fs if u_fs == "pt" else (val_fs * user_to_pt)
                tg = node.tag.split("}")[-1].lower()
                if tg == "text" and not is_rot:
                    txt = "".join(node.itertext()).strip()
                    if _NUMERIC_XTICK_RE.match(txt):
                        anchor = (node.attrib.get("text-anchor") or st.get("text-anchor") or "start").lower()
                        if anchor == "middle":
                            xn = _SVG_NUM_RE_V41.findall(node.attrib.get("x", "0"))
                            yn = _SVG_NUM_RE_V41.findall(node.attrib.get("y", "0"))
                            x_u = float(xn[0]) if xn else 0.0
                            y_u = float(yn[0]) if yn else 0.0
                            x_pt = (sx * x_u + tx) * user_to_pt
                            y_pt = (sy * y_u + ty) * user_to_pt
                            eff_fs = fs_pt * max(abs(sx), 1e-6)
                            w_txt = _estimate_text_width_pt_v41(txt, eff_fs)
                            ticks.append((y_pt, x_pt - 0.5 * w_txt, x_pt + 0.5 * w_txt, eff_fs, txt))
                    return
                for ch in node:
                    _walk_ticks(ch, (sx, sy, tx, ty), is_rot, fs_pt)

            _walk_ticks(root, (1.0, 1.0, 0.0, 0.0), False, 8.0)

    elif text_records:
        for rec in text_records:
            if not isinstance(rec, dict):
                continue
            txt = str(rec.get("text") or "").strip()
            if not _NUMERIC_XTICK_RE.match(txt):
                continue
            raw_bb = rec.get("bbox_pt")
            if not isinstance(raw_bb, (list, tuple)) or len(raw_bb) != 4:
                continue
            try:
                bx0, by0, bx1, by1 = (float(raw_bb[0]), float(raw_bb[1]), float(raw_bb[2]), float(raw_bb[3]))
                fs_pt = float(rec.get("raw_pt") or rec.get("eff_pt") or max(6.0, by1 - by0))
            except (TypeError, ValueError):
                continue
            ticks.append((by1, bx0, bx1, fs_pt, txt))

    if len(ticks) < 2:
        return []

    # Group into horizontal x-axis strips sharing y within <= 1.5 pt
    ticks.sort(key=lambda t: (t[0], t[1]))
    rows: list[list[tuple[float, float, float, float, str]]] = []
    for tk in ticks:
        if rows and abs(tk[0] - rows[-1][0][0]) <= 1.5:
            rows[-1].append(tk)
        else:
            rows.append([tk])

    findings: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, int]] = set()
    for row in rows:
        if len(row) < 2:
            continue
        row.sort(key=lambda t: (t[1], t[2]))
        for prev_t, curr_t in zip(row, row[1:]):
            py, px0, px1, pfs, ptxt = prev_t
            cy, cx0, cx1, cfs, ctxt = curr_t
            if ptxt == ctxt and abs(cx0 - px0) < 0.1:
                continue
            gap_pt = cx0 - px1
            thresh_pt = max(float(min_clearance_pt), float(em_crowding_ratio) * max(pfs, cfs))
            if gap_pt < thresh_pt:
                pkey = (ptxt, ctxt, int(round(py)))
                if pkey in seen_pairs:
                    continue
                seen_pairs.add(pkey)
                mode = "overlap_or_lt_1pt" if gap_pt < float(min_clearance_pt) else "crowded_below_em_floor"
                findings.append(
                    {
                        "rule_code": "XTICK_LABEL_COLLISION_DETECTED",
                        "severity": "WARNING",
                        "evidence_tier": "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT",
                        "line": 1,
                        "file": eff_file,
                        "left_label": ptxt,
                        "right_label": ctxt,
                        "gap_pt": round(gap_pt, 3),
                        "threshold_pt": round(thresh_pt, 3),
                        "collision_mode": mode,
                        "y_pt": round(py, 2),
                        "detail": (
                            f"Adjacent numeric x-axis ticks {ptxt!r} and {ctxt!r} at y={py:.1f} pt "
                            f"have clearance {gap_pt:.2f} pt (< {thresh_pt:.2f} pt threshold; {mode}); "
                            "widen axis or reduce tick density to prevent fused tick labels."
                        ),
                    }
                )
    return findings
_RATIO_CI_BRACKET_RE = re.compile(
    r"\[\s*(\d+(?:\.\d+)?)\s*(?:[-–—−,]|to)\s*(\d+(?:\.\d+)?)\s*\]",
    re.IGNORECASE,
)
_NON_SIG_P_LABEL_RE = re.compile(
    r"(?<![A-Za-z_])p\s*[=:]\s*(0?\.\d+|1(?:\.0+)?)\b",
    re.IGNORECASE,
)
_EXPLICIT_RATIO_CUE_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:a?HR|a?OR|mOR|RR|IRR|SIR|hazard\s+ratio|odds\s+ratio|risk\s+ratio|rate\s+ratio|ratio|fold[- ]?change|FC)(?![A-Za-z0-9_])"
)
_NON_RATIO_METRIC_EXCLUDE_RE = re.compile(
    r"(?i)(?:(?<![A-Za-z0-9_])(?:auroc|auc|c[- ]?index|r2|icc|spearman|pearson|cohen|hedges|beta|diff|mean\s+diff|pct)(?![A-Za-z0-9_])|R²|ρ|Δ|β|%)"
)
_INFERENCE_LEVEL_CAVEAT_RE = re.compile(
    r"(?i)(?:clone[- ]?(?:level|vs)|patient[- ]?(?:level|vs)|donor[- ]?(?:level|vs)|cluster[- ]?(?:level|vs)|"
    r"cell[- ]?(?:level|vs)|unit[- ]?of[- ]?inference|bootstrap|permutation|descriptive|"
    r"mixed[- ]?effect|paired[- ]?test|subject[- ]?level|vs\.?\s*(?:patient|clone|donor|cell))"
)


def audit_canvas_footnote_and_inference_labels(
    text_entries: Sequence[dict[str, Any] | str],
    *,
    max_h_pt: float | None = None,
    file_name: str = "",
) -> list[dict[str, Any]]:
    """Detect undefined footnote glyphs (†/‡/§) and mixed ratio-CI vs non-significant P labels.

    Emits non-blocking ``WARNING`` advisories tagged ``TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT``.
    """
    findings: list[dict[str, Any]] = []
    norm_entries: list[tuple[str, tuple[float, float, float, float] | None]] = []
    for item in text_entries or ():
        if isinstance(item, dict):
            txt = str(item.get("text") or "")
            raw_bb = item.get("bbox_pt")
            bb: tuple[float, float, float, float] | None = None
            if isinstance(raw_bb, (list, tuple)) and len(raw_bb) == 4:
                try:
                    bb = (float(raw_bb[0]), float(raw_bb[1]), float(raw_bb[2]), float(raw_bb[3]))
                except (TypeError, ValueError):
                    bb = None
        else:
            txt = str(item or "")
            bb = None
        if txt.strip():
            norm_entries.append((txt, bb))

    if not norm_entries:
        return findings

    # 1. UNDEFINED_FOOTNOTE_GLYPH (v4.1.0 multi-footnote clause parser)
    refs_by_glyph: dict[str, list[str]] = {g: [] for g in _FOOTNOTE_GLYPHS_V410}
    defs_seen: set[str] = set()
    for txt, bb in norm_entries:
        in_bottom_band = bool(max_h_pt and max_h_pt > 0 and bb is not None and bb[1] >= 0.80 * max_h_pt)
        for raw_ln in txt.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            ln_is_header_def = bool(_FOOTNOTE_HEADER_DEF_RE.match(ln))
            ln_is_bottom_def = bool(in_bottom_band and (len(ln) >= 18 or _FOOTNOTE_KW_DEF_RE.search(ln)))
            clauses = [c.strip() for c in _FOOTNOTE_CLAUSE_SPLIT_RE.split(ln) if c.strip()]
            if not clauses:
                clauses = [ln]
            for cl in clauses:
                cl_lead = cl.lstrip(" \t-•*")
                is_legend_key = bool(_LEGEND_MARKER_LEAD_RE.match(cl_lead))
                for g in _FOOTNOTE_GLYPHS_V410:
                    if g not in cl:
                        continue
                    is_def = False
                    if cl_lead.startswith(g):
                        after_g = cl_lead[len(g) :]
                        if re.match(r"^\s*[=:]", after_g) and len(after_g.strip(" :=-–—")) >= 1:
                            is_def = True
                        else:
                            after_clean = after_g.strip()
                            # v4.2.0: Never misclassify bare single-token row labels like '†CD8_TEM' as footnote definitions.
                            has_sep_or_space = bool(re.search(r"[\s:=<>()]", after_clean))
                            is_bare_ident = bool(re.match(r"^[A-Za-z0-9_.\-+]+$", after_clean))
                            toks_after = after_clean.split()
                            if (not is_bare_ident) and has_sep_or_space and len(toks_after) >= 2 and len(after_clean) >= 6:
                                is_def = True
                    elif is_legend_key:
                        is_def = True
                    elif ln_is_header_def:
                        is_def = True
                    elif ln_is_bottom_def and len(cl_lead) >= 12 and _FOOTNOTE_KW_DEF_RE.search(cl_lead):
                        is_def = True
                    if is_def:
                        defs_seen.add(g)
                        continue
                    # Non-definition occurrence attached to a row/panel label
                    if re.search(rf"\S\s*{re.escape(g)}", cl) or cl.rstrip().endswith(g):
                        refs_by_glyph[g].append(cl[:100])

    for g in _FOOTNOTE_GLYPHS_V410:
        if refs_by_glyph[g] and g not in defs_seen:
            samples = refs_by_glyph[g][:3]
            findings.append(
                {
                    "rule_code": "UNDEFINED_FOOTNOTE_GLYPH",
                    "severity": "HIGH",
                    "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                    "line": 1,
                    "file": file_name,
                    "glyph": g,
                    "sample_labels": samples,
                    "detail": (
                        f"Footnote glyph '{g}' is attached to label(s) {samples!r} "
                        "but has no corresponding footnote/footer/caption/summary-box definition on the same slide."
                    ),
                }
            )

    # 2. MIXED_INFERENCE_LEVEL_CI_VS_P
    seen_mixed: set[str] = set()
    for txt, _bb in norm_entries:
        for raw_ln in txt.splitlines():
            ln = " ".join(raw_ln.split()).strip()
            if not ln or ln in seen_mixed:
                continue
            m_ci = _RATIO_CI_BRACKET_RE.search(ln)
            m_p = _NON_SIG_P_LABEL_RE.search(ln)
            if not (m_ci and m_p):
                continue
            if _INFERENCE_LEVEL_CAVEAT_RE.search(ln):
                continue
            has_ratio_cue = bool(_EXPLICIT_RATIO_CUE_RE.search(ln))
            if not has_ratio_cue and _NON_RATIO_METRIC_EXCLUDE_RE.search(ln):
                continue
            try:
                lo = float(m_ci.group(1))
                hi = float(m_ci.group(2))
                pval = float(m_p.group(1))
            except ValueError:
                continue
            if lo <= 0.0 or hi <= lo:
                continue
            if not (lo > 1.05 or hi < 0.95):
                continue
            if not (0.10 <= pval <= 1.0):
                continue
            seen_mixed.add(ln)
            findings.append(
                {
                    "rule_code": "MIXED_INFERENCE_LEVEL_CI_VS_P",
                    "severity": "WARNING",
                    "evidence_tier": "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT",
                    "line": 1,
                    "file": file_name,
                    "ci_bounds": [lo, hi],
                    "p_value": pval,
                    "detail": (
                        f"Label {ln[:120]!r} combines a ratio CI excluding 1.0 ([{lo:g}–{hi:g}]) "
                        f"with a non-significant P={pval:g} without an explicit clone-vs-patient "
                        "or inference-level caveat."
                    ),
                }
            )

    return findings
