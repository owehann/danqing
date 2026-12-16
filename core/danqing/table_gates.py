"""6 Deterministic Table Conservation & Publication Verification Gates (Gates T0-T5)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

import numpy as np
from scipy import stats

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_NUM_TOKEN_RE = re.compile(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?")
_HEADER_N_RE = re.compile(r"\((?:N|n)\s*=\s*(\d+)\)")
_ROW_N_RE = re.compile(r"\(n\s*=\s*(\d+)\)")
_MISSING_CELLS = frozenset({"", "—", "-", "–", "na", "n/a", "nan", "none", "null", "."})
_BAD_LITERAL_CELLS = frozenset({"nan", "inf", "-inf", "+inf", "#ref!", "#div/0!", "#value!", "#name?"})
_STAR_LEVELS = ("***", "**", "*", "ns")


def canonical_grid_sha256(headers: list[str], body: list[list[str]]) -> str:
    """Compute canonical SHA-256 hash of a header + body table grid."""
    grid = [list(headers), *[list(r) for r in body]]
    return hashlib.sha256(json.dumps(grid, ensure_ascii=False).encode("utf-8")).hexdigest()


def _parse_single_float(text: str) -> float | None:
    s = str(text).strip().replace("\u2212", "-")
    if not s or s.lower() in _MISSING_CELLS:
        return None
    s_clean = s.rstrip("%").replace(",", "").strip()
    if s_clean.startswith("<"):
        s_clean = s_clean[1:].strip()
    elif s_clean.startswith(">"):
        s_clean = s_clean[1:].strip()
    try:
        val = float(s_clean)
        return None if (math.isnan(val) or math.isinf(val)) else val
    except ValueError:
        return None


def _extract_numbers_in_cell(text: str) -> list[float]:
    s = str(text).strip().replace("\u2212", "-").replace(",", "")
    if not s or s.lower() in _MISSING_CELLS:
        return []
    out: list[float] = []
    for tok in _NUM_TOKEN_RE.findall(s):
        try:
            v = float(tok)
            if not (math.isnan(v) or math.isinf(v)):
                out.append(v)
        except ValueError:
            continue
    return out


def _infer_decimal_places(token: str) -> int:
    s = str(token).strip()
    if "e" in s.lower():
        return 6
    if "." in s:
        frac = s.split(".", 1)[1]
        digits = []
        for ch in frac:
            if ch.isdigit():
                digits.append(ch)
            else:
                break
        return len(digits)
    return 0


def _expected_star(p_val: float) -> str:
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return "ns"


def _extract_star_token(text: str) -> str | None:
    s = str(text).strip()
    if not s:
        return None
    for tok in ("***", "**", "*"):
        if s.endswith(tok) or f" {tok}" in s:
            return tok
    if s.lower() == "ns" or s.lower().endswith(" ns"):
        return "ns"
    return None


def _run_independent_stat_test(check: dict[str, Any]) -> float | None:
    test_name = str(check.get("test_name") or "").lower()
    paired = bool(check.get("paired", False))
    contingency = check.get("contingency")
    if contingency is not None:
        arr = np.asarray(contingency, dtype=float)
        arr = arr[arr.sum(axis=1) > 0]
        if arr.shape[0] < 2 or arr.shape[1] < 2 or arr.sum() <= 0:
            return None
        if test_name == "fisher" or (arr.shape == (2, 2) and test_name in ("", "auto")):
            if test_name == "fisher":
                _, pv = stats.fisher_exact(arr.astype(int), alternative="two-sided")
                return float(pv)
        if test_name == "chi2" or test_name in ("", "auto"):
            row_s = arr.sum(axis=1, keepdims=True)
            col_s = arr.sum(axis=0, keepdims=True)
            exp = (row_s @ col_s) / float(arr.sum())
            if arr.shape == (2, 2) and float(np.min(exp)) < 5.0:
                _, pv = stats.fisher_exact(arr.astype(int), alternative="two-sided")
            else:
                _, pv, _, _ = stats.chi2_contingency(arr, correction=False)
            return float(pv)

    raw_groups = check.get("raw_groups")
    if not raw_groups or len(raw_groups) < 2:
        return None
    arrays = [np.asarray(g, dtype=float) for g in raw_groups if len(g) >= 2]
    if len(arrays) < 2:
        return None
    if len(arrays) == 2:
        a0, a1 = arrays[0], arrays[1]
        if paired or "paired" in test_name or "wilcoxon" in test_name:
            if len(a0) != len(a1):
                return None
            if "wilcoxon" in test_name or "nonparam" in test_name:
                _, pv = stats.wilcoxon(a0, a1)
            else:
                _, pv = stats.ttest_rel(a0, a1)
            return float(pv)
        if "mann" in test_name or "nonparam" in test_name:
            _, pv = stats.mannwhitneyu(a0, a1, alternative="two-sided")
            return float(pv)
        _, pv = stats.ttest_ind(a0, a1, equal_var=False)
        return float(pv)
    if "kruskal" in test_name or "nonparam" in test_name:
        _, pv = stats.kruskal(*arrays)
    else:
        _, pv = stats.f_oneway(*arrays)
    return float(pv)


def _check_t0_snapshot(
    raw_source_sha256: str,
    raw_grid: list[list[str]],
    compiled_headers: list[str],
    compiled_body: list[list[str]],
    *,
    expected_raw_sha256: str | None = None,
    expected_compiled_sha256: str | None = None,
) -> tuple[dict[str, Any], list[str], str, str]:
    violations: list[str] = []
    raw_sha_clean = str(raw_source_sha256 or "").strip().lower()
    raw_sha_valid = bool(_SHA256_RE.match(raw_sha_clean))
    if not raw_sha_valid:
        violations.append("T0: missing or malformed 64-hex raw_source_sha256")
    if expected_raw_sha256 is not None and raw_sha_clean != str(expected_raw_sha256).strip().lower():
        raw_sha_valid = False
        violations.append("T0: raw_source_sha256 does not match locked source snapshot")

    compiled_sha = canonical_grid_sha256(compiled_headers, compiled_body)
    compiled_match = True
    if expected_compiled_sha256 is not None and compiled_sha != str(expected_compiled_sha256).strip().lower():
        compiled_match = False
        violations.append("T0: compiled table grid SHA-256 modified relative to certificate")

    raw_grid_sha = (
        hashlib.sha256(json.dumps(raw_grid, ensure_ascii=False).encode("utf-8")).hexdigest()
        if raw_grid
        else ""
    )
    gate = {
        "passed": raw_sha_valid and compiled_match,
        "raw_source_sha256": raw_sha_clean,
        "raw_grid_sha256": raw_grid_sha,
        "compiled_sha256": compiled_sha,
    }
    return gate, violations, raw_sha_clean, compiled_sha


def _check_t1_numerical(
    raw_grid: list[list[str]],
    compiled_headers: list[str],
    compiled_body: list[list[str]],
    recompute_checks: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    violations: list[str] = []
    value_checks: list[dict[str, Any]] = list(recompute_checks.get("value_checks") or [])
    max_abs_err = 0.0
    checked_cells = 0

    for vc in value_checks:
        r_idx = int(vc["row"])
        c_idx = int(vc["col"])
        if not (0 <= r_idx < len(compiled_body) and 0 <= c_idx < len(compiled_body[r_idx])):
            violations.append(f"T1: out-of-range check coordinate ({r_idx}, {c_idx})")
            continue
        cell_txt = compiled_body[r_idx][c_idx]
        multi_expected = vc.get("multi_expected")
        if multi_expected is not None:
            nums = _extract_numbers_in_cell(cell_txt)
            exp_list = [float(x) for x in multi_expected]
            if len(nums) != len(exp_list):
                violations.append(
                    f"T1: cell ({r_idx},{c_idx}) expected {len(exp_list)} numbers, got {len(nums)} ({cell_txt!r})"
                )
                continue
            for num, exp in zip(nums, exp_list):
                dec = vc.get("decimals")
                d_eff = int(dec) if dec is not None else max(0, _infer_decimal_places(cell_txt))
                tol = 0.5 * (10.0 ** (-d_eff)) + max(1e-6, 1e-4 * abs(exp))
                err = abs(num - exp)
                max_abs_err = max(max_abs_err, err)
                checked_cells += 1
                if err > tol:
                    violations.append(
                        f"T1: cell ({r_idx},{c_idx}) subvalue {num} deviates from {exp} (err={err:.4g} > tol={tol:.4g})"
                    )
        else:
            exp = float(vc["expected"])
            parsed = _parse_single_float(cell_txt)
            if parsed is None:
                violations.append(f"T1: cell ({r_idx},{c_idx}) not numeric ({cell_txt!r} vs {exp})")
                continue
            dec = vc.get("decimals")
            d_eff = int(dec) if dec is not None else _infer_decimal_places(cell_txt)
            tol = 0.5 * (10.0 ** (-d_eff)) + max(1e-6, 1e-4 * abs(exp))
            err = abs(parsed - exp)
            max_abs_err = max(max_abs_err, err)
            checked_cells += 1
            if err > tol:
                violations.append(
                    f"T1: cell ({r_idx},{c_idx}) value {cell_txt!r} != {exp} (err={err:.4g} > tol={tol:.4g})"
                )

    # Passthrough conservation when no explicit recompute_checks supplied and dimensions align
    if not value_checks and len(raw_grid) >= 2 and compiled_body:
        raw_hdr = [c.strip() for c in raw_grid[0]]
        raw_body = raw_grid[1:]
        if raw_hdr == [c.strip() for c in compiled_headers] and len(raw_body) == len(compiled_body):
            for r_i, (r_raw, r_cmp) in enumerate(zip(raw_body, compiled_body)):
                for c_i in range(min(len(r_raw), len(r_cmp))):
                    v_raw = _parse_single_float(r_raw[c_i])
                    v_cmp = _parse_single_float(r_cmp[c_i])
                    if v_raw is not None and v_cmp is not None:
                        d_eff = _infer_decimal_places(r_cmp[c_i])
                        tol = 0.5 * (10.0 ** (-d_eff)) + max(1e-6, 1e-5 * abs(v_raw))
                        err = abs(v_raw - v_cmp)
                        max_abs_err = max(max_abs_err, err)
                        checked_cells += 1
                        if err > tol:
                            violations.append(
                                f"T1: passthrough mismatch at ({r_i},{c_i}): raw={v_raw} vs compiled={r_cmp[c_i]!r}"
                            )
                    elif v_raw is not None and r_cmp[c_i].strip() not in _MISSING_CELLS and v_cmp is None:
                        violations.append(
                            f"T1: numeric cell ({r_i},{c_i}) corrupted to non-numeric {r_cmp[c_i]!r}"
                        )

    return {
        "passed": not any(v.startswith("T1:") for v in violations),
        "checked_cells": checked_cells,
        "max_abs_error": round(max_abs_err, 8),
    }, violations


def _check_t2_denominators(
    compiled_headers: list[str],
    compiled_body: list[list[str]],
    recompute_checks: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    violations: list[str] = []
    checks_run = 0

    for dc in recompute_checks.get("denominator_checks") or []:
        checks_run += 1
        n_total = int(dc["n_total"])
        n_obs = int(dc["n_obs"])
        n_missing = int(dc.get("n_missing", n_total - n_obs))
        group_ns = [int(x) for x in (dc.get("group_ns") or [])]
        if n_obs + n_missing != n_total or n_missing < 0 or n_obs < 0:
            violations.append(f"T2: missingness mismatch obs={n_obs} + missing={n_missing} != total={n_total}")
        if group_ns and sum(group_ns) != n_obs:
            violations.append(f"T2: group denominators {group_ns} sum to {sum(group_ns)} != n_obs={n_obs}")

    # Detect arm (cnt, pct) column pairs in Table 1 style headers / categorical sub-rows
    arm_pairs: list[tuple[int, int, int | None]] = []
    for c in range(1, len(compiled_headers) - 1):
        h_curr = compiled_headers[c].strip()
        h_next = compiled_headers[c + 1].strip()
        if "SD/IQR/%" in h_next or "离散/占比" in h_next or "%" in h_next:
            m_n = _HEADER_N_RE.search(h_curr)
            arm_pairs.append((c, c + 1, int(m_n.group(1)) if m_n else None))

    # Walk categorical variable blocks (parent row containing `n (%)`, followed by level rows)
    r_i = 0
    while r_i < len(compiled_body):
        label = str(compiled_body[r_i][0]).strip()
        if ", n (%)" in label or "例数" in label:
            m_var_n = _ROW_N_RE.search(label)
            parent_n_obs = int(m_var_n.group(1)) if m_var_n else None
            sub_rows: list[list[str]] = []
            j = r_i + 1
            while j < len(compiled_body):
                sub_lbl = str(compiled_body[j][0]).strip()
                if "^" in sub_lbl or ", n (%)" in sub_lbl or "例数" in sub_lbl:
                    break
                if arm_pairs and len(compiled_body[j]) > arm_pairs[0][1] and compiled_body[j][arm_pairs[0][1]].strip().endswith("%"):
                    sub_rows.append(compiled_body[j])
                    j += 1
                else:
                    break
            if sub_rows and arm_pairs:
                for idx_pair, (c_cnt, c_pct, hdr_n) in enumerate(arm_pairs):
                    cnts: list[int] = []
                    pcts: list[float] = []
                    for sr in sub_rows:
                        c_val = _parse_single_float(sr[c_cnt])
                        p_val = _parse_single_float(sr[c_pct])
                        if c_val is not None:
                            cnts.append(int(round(c_val)))
                        if p_val is not None:
                            pcts.append(float(p_val))
                    if cnts and pcts and len(cnts) == len(pcts):
                        checks_run += 1
                        denom = sum(cnts)
                        if idx_pair == 0 and parent_n_obs is not None and denom != parent_n_obs:
                            if hdr_n is None or hdr_n > parent_n_obs:
                                violations.append(
                                    f"T2: row '{label}' count sum {denom} != reported variable n={parent_n_obs}"
                                )
                        if hdr_n is not None and denom > hdr_n:
                            violations.append(
                                f"T2: row '{label}' arm col {c_cnt} sum {denom} exceeds header N={hdr_n}"
                            )
                        if denom > 0:
                            pct_sum = sum(pcts)
                            if not (99.0 <= pct_sum <= 101.0):
                                violations.append(
                                    f"T2: row '{label}' arm col {c_pct} percentages sum to {pct_sum:.1f}% (outside [99, 101]%)"
                                )
                            for cnt_k, pct_k in zip(cnts, pcts):
                                exp_pct = 100.0 * cnt_k / denom
                                if abs(pct_k - exp_pct) > 0.6:
                                    violations.append(
                                        f"T2: row '{label}' cell {cnt_k}/{denom} implies {exp_pct:.1f}%, got {pct_k:.1f}%"
                                    )
            r_i = j
        else:
            r_i += 1

    return {
        "passed": not any(v.startswith("T2:") for v in violations),
        "checks_run": checks_run,
    }, violations


def _check_t3_statistics(
    compiled_headers: list[str],
    compiled_body: list[list[str]],
    recompute_checks: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    violations: list[str] = []
    tests_verified = 0
    max_p_err = 0.0

    for sc in recompute_checks.get("stat_test_checks") or []:
        r_idx = int(sc["row"])
        c_idx = int(sc["col"])
        if not (0 <= r_idx < len(compiled_body) and 0 <= c_idx < len(compiled_body[r_idx])):
            violations.append(f"T3: out-of-range stat check ({r_idx}, {c_idx})")
            continue
        cell_txt = compiled_body[r_idx][c_idx].strip()
        if not cell_txt or cell_txt.lower() in _MISSING_CELLS:
            continue
        recomp_p = _run_independent_stat_test(sc)
        if recomp_p is None:
            recomp_p = float(sc["expected_p"]) if sc.get("expected_p") is not None else None
        if recomp_p is None:
            continue
        tests_verified += 1
        if cell_txt.startswith("<"):
            thresh = _parse_single_float(cell_txt)
            if thresh is None or not (recomp_p < thresh + 1e-6):
                violations.append(
                    f"T3: cell ({r_idx},{c_idx}) reports {cell_txt!r}, but independent recomputation yields P={recomp_p:.4g}"
                )
        else:
            rep_p = _parse_single_float(cell_txt)
            if rep_p is None or not (0.0 <= rep_p <= 1.0):
                violations.append(f"T3: invalid P-value at ({r_idx},{c_idx}): {cell_txt!r}")
                continue
            err = abs(rep_p - recomp_p)
            max_p_err = max(max_p_err, err)
            tol = float(sc.get("tol", max(1e-3, 1e-3 * max(recomp_p, 1.0))))
            if err > tol:
                violations.append(
                    f"T3: cell ({r_idx},{c_idx}) P={rep_p:.4g} != recomputed P={recomp_p:.4g}"
                )

    # Also validate range [0, 1] for any column named P value / P-val / p_value
    for c_i, h in enumerate(compiled_headers):
        h_low = h.strip().lower()
        if h_low in ("p", "p value", "p-value", "p_value", "pval", "p.value"):
            for r_i, row in enumerate(compiled_body):
                if c_i < len(row):
                    txt = row[c_i].strip()
                    if not txt or txt.lower() in _MISSING_CELLS:
                        continue
                    pv = _parse_single_float(txt)
                    if pv is None or not (0.0 <= pv <= 1.0):
                        violations.append(f"T3: out-of-range P-value at ({r_i},{c_i}): {txt!r}")

    return {
        "passed": not any(v.startswith("T3:") for v in violations),
        "tests_verified": tests_verified,
        "max_p_error": round(max_p_err, 8),
    }, violations


def _check_t4_fdr_and_stars(
    compiled_headers: list[str],
    compiled_body: list[list[str]],
    recompute_checks: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    violations: list[str] = []
    checked_fdr = 0
    checked_stars = 0

    # Auto-locate P value, FDR, and star columns
    p_cols: list[int] = []
    fdr_cols: list[int] = []
    star_cols: list[int] = []
    for c_i, h in enumerate(compiled_headers):
        h_low = h.strip().lower()
        if h_low in ("p", "p value", "p-value", "p_value", "pval", "p.value"):
            p_cols.append(c_i)
        elif h_low in ("fdr", "q", "q value", "q-value", "padj", "p.adj", "bh fdr", "adj. p"):
            fdr_cols.append(c_i)
        elif h_low in ("sig", "sig.", "significance", "stars"):
            star_cols.append(c_i)

    # Check BH monotonicity & recomputation cleanly via unified helper
    fdr_checks = list(recompute_checks.get("fdr_checks") or [])
    fdr_pairs: list[tuple[int, float, float]] = []
    if not fdr_checks and p_cols and fdr_cols:
        pc, fc = p_cols[0], fdr_cols[0]
        for r_i, row in enumerate(compiled_body):
            if pc < len(row) and fc < len(row):
                pv = _parse_single_float(row[pc])
                qv = _parse_single_float(row[fc])
                if pv is not None and qv is not None:
                    fdr_pairs.append((r_i, pv, qv))
    else:
        for item in fdr_checks:
            fdr_pairs.append((int(item.get("row", -1)), float(item["p_val"]), float(item["q_val"])))

    valid_bh_pairs: list[tuple[int, float, float]] = []
    for r_i, pv, qv in fdr_pairs:
        checked_fdr += 1
        if not (0.0 <= pv <= 1.0):
            violations.append(f"T4: row {r_i} raw p={pv:.4g} outside [0, 1]")
        elif not (0.0 <= qv <= 1.0):
            violations.append(f"T4: row {r_i} FDR q={qv:.4g} outside [0, 1]")
        else:
            valid_bh_pairs.append((r_i, pv, qv))

    if valid_bh_pairs:
        bh_exp = stats.false_discovery_control(
            np.array([x[1] for x in valid_bh_pairs], dtype=float),
            method="bh",
        )
        for (r_i, pv, qv), exp_q in zip(valid_bh_pairs, bh_exp):
            if qv + 1e-9 < pv:
                violations.append(f"T4: row {r_i} FDR q={qv:.4g} < raw p={pv:.4g}")
            elif abs(qv - float(exp_q)) > max(1e-3, 1e-3 * float(exp_q)):
                violations.append(
                    f"T4: row {r_i} FDR q={qv:.4g} != BH recomputed {float(exp_q):.4g}"
                )

    # Check star consistency (explicit checks + column scan)
    for sc in recompute_checks.get("star_checks") or []:
        checked_stars += 1
        pv = float(sc["p_val"])
        star_rep = str(sc["star"]).strip()
        exp_star = _expected_star(pv)
        if star_rep != exp_star:
            violations.append(
                f"T4: row {sc.get('row', '?')} star {star_rep!r} mismatches P/FDR={pv:.4g} (expected {exp_star!r})"
            )

    ref_sig_col = fdr_cols[0] if fdr_cols else (p_cols[0] if p_cols else None)
    if ref_sig_col is not None:
        for r_i, row in enumerate(compiled_body):
            if ref_sig_col >= len(row):
                continue
            ref_txt = row[ref_sig_col].strip()
            ref_val = _parse_single_float(ref_txt)
            if ref_val is None or ref_txt.startswith("<"):
                continue
            exp_star = _expected_star(ref_val)
            inline_star = _extract_star_token(ref_txt)
            if inline_star is not None:
                checked_stars += 1
                if inline_star != exp_star:
                    violations.append(
                        f"T4: inline star {inline_star!r} at row {r_i} mismatches {ref_val:.4g} (expected {exp_star!r})"
                    )
            for sc_col in star_cols:
                if sc_col < len(row):
                    tok = _extract_star_token(row[sc_col])
                    if tok is not None:
                        checked_stars += 1
                        if tok != exp_star:
                            violations.append(
                                f"T4: star col {sc_col} row {r_i} has {tok!r}, mismatches {ref_val:.4g} (expected {exp_star!r})"
                            )

    return {
        "passed": not any(v.startswith("T4:") for v in violations),
        "checked_fdr": checked_fdr,
        "checked_stars": checked_stars,
    }, violations


def _check_t5_structure(
    compiled_headers: list[str],
    compiled_body: list[list[str]],
    spanners: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    violations: list[str] = []
    n_cols = len(compiled_headers)
    if n_cols == 0 or not compiled_body:
        violations.append("T5: compiled table has empty headers or zero body rows")
        return {"passed": False, "n_cols": n_cols, "n_rows": len(compiled_body)}, violations

    if any(str(h).strip() == "" for h in compiled_headers):
        violations.append("T5: empty column header present")

    for r_i, row in enumerate(compiled_body):
        if len(row) != n_cols:
            violations.append(f"T5: ragged row {r_i} has width {len(row)} != header width {n_cols}")
        for c_i, cell in enumerate(row):
            if str(cell).strip().lower() in _BAD_LITERAL_CELLS:
                violations.append(f"T5: illegal literal {cell!r} at ({r_i},{c_i})")

    claimed_cols: set[int] = set()
    for sp in spanners:
        lbl = str(sp.get("label") or "").strip()
        cids = sp.get("columnIds") or sp.get("source_cols") or []
        if not lbl:
            violations.append("T5: spanner missing non-empty label")
            continue
        idxs: list[int] = []
        for item in cids:
            if isinstance(item, int):
                idxs.append(item)
            elif isinstance(item, str) and item.startswith("c") and item[1:].isdigit():
                idxs.append(int(item[1:]))
            elif str(item).isdigit():
                idxs.append(int(item))
        if not idxs:
            violations.append(f"T5: spanner {lbl!r} covers 0 columns")
            continue
        if any(idx < 0 or idx >= n_cols for idx in idxs):
            violations.append(f"T5: spanner {lbl!r} out of column bounds [0, {n_cols - 1}]: {idxs}")
            continue
        if sorted(idxs) != list(range(min(idxs), max(idxs) + 1)):
            violations.append(f"T5: spanner {lbl!r} spans non-contiguous columns {idxs}")
        overlap = claimed_cols & set(idxs)
        if overlap:
            violations.append(f"T5: spanner {lbl!r} overlaps existing spanner on columns {sorted(overlap)}")
        claimed_cols.update(idxs)

    return {
        "passed": not any(v.startswith("T5:") for v in violations),
        "n_cols": n_cols,
        "n_rows": len(compiled_body),
        "spanner_count": len(spanners),
    }, violations


def run_table_gates(
    raw_grid: list[list[str]],
    compiled_headers: list[str],
    compiled_body: list[list[str]],
    *,
    raw_source_sha256: str = "",
    spanners: list[dict[str, Any]] | None = None,
    recompute_checks: dict[str, Any] | None = None,
    expected_raw_sha256: str | None = None,
    expected_compiled_sha256: str | None = None,
    mode: str = "passthrough",
) -> dict[str, Any]:
    """Audit a compiled or passthrough statistical table against deterministic Gates T0-T5."""
    checks = recompute_checks or {}
    span_list = list(spanners or [])
    all_violations: list[str] = []

    g_t0, v0, raw_sha_clean, compiled_sha = _check_t0_snapshot(
        raw_source_sha256,
        raw_grid,
        compiled_headers,
        compiled_body,
        expected_raw_sha256=expected_raw_sha256,
        expected_compiled_sha256=expected_compiled_sha256,
    )
    g_t1, v1 = _check_t1_numerical(raw_grid, compiled_headers, compiled_body, checks)
    g_t2, v2 = _check_t2_denominators(compiled_headers, compiled_body, checks)
    g_t3, v3 = _check_t3_statistics(compiled_headers, compiled_body, checks)
    g_t4, v4 = _check_t4_fdr_and_stars(compiled_headers, compiled_body, checks)
    g_t5, v5 = _check_t5_structure(compiled_headers, compiled_body, span_list)

    all_violations.extend(v0 + v1 + v2 + v3 + v4 + v5)
    gates = {
        "T0_raw_snapshot_binding": g_t0,
        "T1_numerical_conservation": g_t1,
        "T2_denominator_and_missingness": g_t2,
        "T3_statistical_test_reproducibility": g_t3,
        "T4_fdr_and_significance_consistency": g_t4,
        "T5_publication_three_line_structure": g_t5,
    }
    overall_pass = all(bool(g["passed"]) for g in gates.values())
    return {
        "mode": mode,
        "overall_pass": overall_pass,
        "source_sha256": raw_sha_clean,
        "compiled_sha256": compiled_sha,
        "gates": gates,
        "violations": all_violations,
    }


# ==============================================================================
# Stage 3 (v2.0): Source-Free Mathematical Table Forensics
# (GRIM Granularity, Count-Percentage Interval Arithmetic, & statcheck P-Bounds)
# References:
# - Brown, N. J. L., & Heathers, J. A. J. (2017). The GRIM Test: A Simple Technique
#   Detects Numerous Anomalies in the Reporting of Results in Psychology. SPPS.
# - Nuijten, M. B., Hartgerink, C. H. J., van Assen, M. A. L. M., Epskamp, S., &
#   Wicherts, J. M. (2016). The prevalence of statistical reporting errors in
#   psychology (1985-2013). Behavior Research Methods (`statcheck`).
# ==============================================================================

_INLINE_CNT_PCT_RE = re.compile(r"^\s*(\d[\d,]*)\s*(?:/\s*(\d[\d,]*))?\s*\(\s*(\d+(?:\.\d+)?)\s*%\s*\)\s*$")
_INLINE_CNT_NOPCT_RE = re.compile(r"^\s*(\d[\d,]*)\s*(?:/\s*(\d[\d,]*))?\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*$")
_ANY_HDR_N_RE = re.compile(r"\b[Nn]\s*=\s*(\d[\d,]*)\b")
_DEDICATED_N_COL_HDRS = frozenset({"n", "no.", "sample size", "subjects", "patients", "participants", "n_subjects", "n_patients"})
_CONTINUOUS_EXCLUDE_WORDS = (
    "age", "bmi", "weight", "height", "concentration", "time", "duration", "pct", "%", "percent",
    "ratio", "rate", "volume", "area", "dose", "serum", "plasma", "cholesterol", "pressure",
    "temperature", "glucose", "creatinine", "bilirubin", "hemoglobin", "mg/", "ml", "mmol", "ug/",
    "regression", "coefficient", "beta", "odds", "hazard", "composite", "index", "qol", "quality",
)
_STATCHECK_T_RE = re.compile(
    r"\bt\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*([-+]?\d+(?:\.\d+)?)\s*[,;]\s*[pP]\s*([=<>≤≥])\s*(\d*\.\d+|\d+(?:\.\d+)?[eE][-+]?\d+)",
)
_STATCHECK_T_DF_RE = re.compile(
    r"\bt\s*=\s*([-+]?\d+(?:\.\d+)?)\s*[,;]\s*d\.?f\.?\s*=\s*(\d+(?:\.\d+)?)\s*[,;]\s*[pP]\s*([=<>≤≥])\s*(\d*\.\d+|\d+(?:\.\d+)?[eE][-+]?\d+)",
)
_STATCHECK_F_RE = re.compile(
    r"\bF\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*(\d+(?:\.\d+)?)\s*[,;]\s*[pP]\s*([=<>≤≥])\s*(\d*\.\d+|\d+(?:\.\d+)?[eE][-+]?\d+)",
)
_STATCHECK_CHISQ_RE = re.compile(
    r"(?:χ2|χ\^2|chi2|chi-square)\s*\(\s*(\d+(?:\.\d+)?)(?:\s*,\s*[Nn]\s*=\s*\d+)?\s*\)\s*=\s*(\d+(?:\.\d+)?)\s*[,;]\s*[pP]\s*([=<>≤≥])\s*(\d*\.\d+|\d+(?:\.\d+)?[eE][-+]?\d+)",
    re.IGNORECASE,
)
_STATCHECK_Z_RE = re.compile(
    r"\b[Zz]\s*=\s*([-+]?\d+(?:\.\d+)?)\s*[,;]\s*[pP]\s*([=<>≤≥])\s*(\d*\.\d+|\d+(?:\.\d+)?[eE][-+]?\d+)",
)


def check_grim_mean_granularity(
    mean_str: str,
    n_sample: int,
    items_per_score: int = 1,
    *,
    item_count_k: int | None = None,
) -> dict[str, Any]:
    """GRIM test (Brown & Heathers, 2017) with exact k-item subscale lattice support N * k."""
    s = str(mean_str).strip()
    val = _parse_single_float(s)
    dec = _infer_decimal_places(s)
    k_items = max(1, int(item_count_k if item_count_k is not None else items_per_score))
    eff_n = int(n_sample) * k_items
    if val is None or dec <= 0 or eff_n <= 0 or eff_n > int(10**dec):
        return {"applicable": False, "consistent": True, "decimals": dec, "eff_n": eff_n, "item_count_k": k_items}

    # Exact rounding test: check floor(val * eff_n) and ceil(val * eff_n) under both round-half-up and round-half-even
    approx_sum = val * eff_n
    k_lo = int(math.floor(approx_sum))
    k_hi = int(math.ceil(approx_sum))
    consistent = False
    for k_cand in (k_lo - 1, k_lo, k_hi, k_hi + 1):
        exact_m = k_cand / float(eff_n)
        # Half-ULP interval of reported decimal places
        if abs(exact_m - val) <= 0.5 * (10.0 ** (-dec)) + 1e-12:
            consistent = True
            break
    return {
        "applicable": True,
        "consistent": consistent,
        "reported_mean": val,
        "decimals": dec,
        "eff_n": eff_n,
        "item_count_k": k_items,
        "nearest_integer_sum": round(approx_sum),
    }


def check_agrimmer_sd_granularity(
    mean_str: str,
    sd_str: str,
    n_sample: int,
    items_per_score: int = 1,
    *,
    item_count_k: int | None = None,
) -> dict[str, Any]:
    """Analytic-GRIMMER exact SD granularity + Theorem 4b k-item subscale lattice test (Allard, 2018).

    For N subjects measured on an average of `k = item_count_k` integer items (`y_i = z_i / k`, `z_i in Z`),
    `S_z = sum(z_i) = N * k * mean` is integer and `(N - 1) * k^2 * s_y^2 = sum(z_i^2) - S_z^2 / N` with
    `sum(z_i^2) == S_z (mod 2)` (`ddof = 1` over N independent subjects, not N*k).
    """
    sm = str(mean_str).strip()
    ss = str(sd_str).strip()
    m_val = _parse_single_float(sm)
    sd_val = _parse_single_float(ss)
    dec_m = _infer_decimal_places(sm)
    dec_s = _infer_decimal_places(ss)
    k_items = max(1, int(item_count_k if item_count_k is not None else items_per_score))
    n_subj = int(n_sample)
    eff_n = n_subj * k_items
    if (
        m_val is None
        or sd_val is None
        or sd_val < 0.0
        or dec_m <= 0
        or dec_s <= 0
        or n_subj < 5
        or n_subj > 99
        or eff_n > int(10**max(dec_m, dec_s))
    ):
        return {
            "applicable": False,
            "consistent": True,
            "reported_mean": m_val,
            "reported_sd": sd_val,
            "eff_n": eff_n,
            "item_count_k": k_items,
        }

    tol_m = 0.5 * (10.0 ** (-dec_m)) + 1e-12
    tol_s = 0.5 * (10.0 ** (-dec_s)) + 1e-12
    sz_lo = int(math.floor((m_val - tol_m) * eff_n))
    sz_hi = int(math.ceil((m_val + tol_m) * eff_n))
    sz_candidates = [
        sz for sz in range(sz_lo - 1, sz_hi + 2) if abs((sz / float(eff_n)) - m_val) <= tol_m
    ]
    if not sz_candidates:
        return {
            "applicable": True,
            "consistent": False,
            "reason": "grim_mean_infeasible",
            "reported_mean": m_val,
            "reported_sd": sd_val,
            "eff_n": eff_n,
            "item_count_k": k_items,
        }

    sd_lo = max(0.0, sd_val - tol_s)
    sd_hi = sd_val + tol_s
    var_lo = (k_items * k_items) * (sd_lo * sd_lo)
    var_hi = (k_items * k_items) * (sd_hi * sd_hi)

    def _matches_reported_sd(s_real: float) -> bool:
        if abs(s_real - sd_val) <= tol_s:
            return True
        if round(s_real, dec_s) == round(sd_val, dec_s):
            return True
        half_up = math.floor(s_real * (10.0**dec_s) + 0.5 + 1e-12) / (10.0**dec_s)
        return abs(half_up - sd_val) <= 1e-12

    consistent = False
    for sz in sz_candidates:
        q, r = divmod(sz, n_subj)
        min_s2 = r * (q + 1) * (q + 1) + (n_subj - r) * q * q
        mean_sq_term = (sz * sz) / float(n_subj)
        s2_lo = max(min_s2, int(math.floor((n_subj - 1) * var_lo + mean_sq_term)) - 1)
        s2_hi = int(math.ceil((n_subj - 1) * var_hi + mean_sq_term)) + 1
        if s2_hi < min_s2:
            continue
        first_s2 = s2_lo if ((s2_lo - sz) % 2 == 0) else (s2_lo + 1)
        if first_s2 > s2_hi:
            continue
        if (s2_hi - first_s2) >= 24:
            probe_s2s = list(range(first_s2, min(first_s2 + 12, s2_hi + 1), 2))
            mid_s2 = (first_s2 + s2_hi) // 2
            if (mid_s2 - sz) % 2 != 0:
                mid_s2 += 1
            if first_s2 <= mid_s2 <= s2_hi:
                probe_s2s.append(mid_s2)
            probe_s2s.extend(range(max(first_s2, s2_hi - 10), s2_hi + 1, 2))
        else:
            probe_s2s = list(range(first_s2, s2_hi + 1, 2))
        for s2 in probe_s2s:
            var_z = (float(s2) - mean_sq_term) / float(n_subj - 1)
            if var_z < -1e-12:
                continue
            sd_real = math.sqrt(max(0.0, var_z)) / float(k_items)
            if _matches_reported_sd(sd_real):
                consistent = True
                break
        if consistent:
            break

    return {
        "applicable": True,
        "consistent": consistent,
        "reason": None if consistent else "agrimmer_parity_granularity_infeasible",
        "reported_mean": m_val,
        "reported_sd": sd_val,
        "decimals_mean": dec_m,
        "decimals_sd": dec_s,
        "eff_n": eff_n,
        "item_count_k": k_items,
    }


def _infer_explicit_item_count(row_lbl: str, footnotes_text: str = "") -> int | None:
    """Detect explicitly declared k-item Likert subscale item counts such as '(5 items)' or '7-item'."""
    for txt in (row_lbl, footnotes_text):
        if not txt:
            continue
        m = re.search(r"\b(\d{1,2})\s*[-]?\s*items?\b", txt, re.I)
        if m:
            k = int(m.group(1))
            if 2 <= k <= 30:
                return k
    return None


def infer_joint_subscale_k(
    arm_cells: list[tuple[str, str | None, int]],
    max_k: int = 8,
) -> int | None:
    """Find smallest integer item count k in [2..max_k] simultaneously resolving GRIM + Analytic-GRIMMER across row arms."""
    if not arm_cells:
        return None
    for k in range(2, max_k + 1):
        any_eval = False
        all_ok = True
        for mean_tok, sd_tok, n_subj in arm_cells:
            dec_m = _infer_decimal_places(str(mean_tok).strip())
            if dec_m <= 0 or n_subj * k > int(0.8 * (10.0 ** dec_m)):
                all_ok = False
                break
            g = check_grim_mean_granularity(mean_tok, n_subj, item_count_k=k)
            if g["applicable"]:
                any_eval = True
                if not g["consistent"]:
                    all_ok = False
                    break
            if sd_tok:
                ag = check_agrimmer_sd_granularity(mean_tok, sd_tok, n_subj, item_count_k=k)
                if ag["applicable"]:
                    any_eval = True
                    if not ag["consistent"]:
                        all_ok = False
                        break
        if any_eval and all_ok:
            return k
    return None


def check_bhatia_davis_bound(
    mean_val: float,
    sd_val: float,
    min_bound: float,
    max_bound: float,
    n_sample: int | None = None,
    dec_mean: int = 2,
    dec_sd: int = 2,
) -> dict[str, Any]:
    """Bhatia-Davis finite-sample variance envelope check (Bhatia & Davis, 2000) for bounded scales [m, M]."""
    m, M = float(min_bound), float(max_bound)
    if M <= m or sd_val < 0.0:
        return {"applicable": False, "consistent": True}
    tol_m = 0.5 * (10.0 ** (-max(0, dec_mean))) + 1e-9
    tol_s = 0.5 * (10.0 ** (-max(0, dec_sd))) + 1e-9
    if mean_val < m - tol_m or mean_val > M + tol_m:
        return {
            "applicable": True,
            "consistent": False,
            "reason": "mean_outside_support",
            "reported_mean": mean_val,
            "reported_sd": sd_val,
            "support": [m, M],
            "max_possible_sd": 0.0,
        }
    mu_lo = max(m, mean_val - tol_m)
    mu_hi = min(M, mean_val + tol_m)
    mid = 0.5 * (m + M)
    cands = [mu_lo, mu_hi]
    if mu_lo <= mid <= mu_hi:
        cands.append(mid)
    max_pop_var = max((M - mu) * (mu - m) for mu in cands)
    bessel = (float(n_sample) / float(n_sample - 1)) if (n_sample is not None and n_sample >= 2) else 1.5
    max_var = bessel * max(0.0, max_pop_var)
    max_sd = math.sqrt(max_var)
    sd_min = max(0.0, float(sd_val) - tol_s)
    consistent = bool(sd_min * sd_min <= max_var + 1e-9)
    return {
        "applicable": True,
        "consistent": consistent,
        "reason": None if consistent else "bhatia_davis_variance_exceeded",
        "reported_mean": mean_val,
        "reported_sd": sd_val,
        "support": [m, M],
        "max_possible_sd": round(max_sd, 4),
    }


def check_sprite_feasibility(
    n: int,
    mean: float,
    sd: float,
    min_val: int | float,
    max_val: int | float,
    decimals_mean: int = 2,
    decimals_sd: int = 2,
    max_iter: int = 2500,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic seeded SPRITE distribution feasibility check (Heathers et al., 2018) in pure numpy.

    First verifies GRIM integer-sum feasibility for `N` bounded integers inside `[min_val, max_val]`,
    then executes bounded integer-vector swap/perturbation hill-climbing to test whether ANY valid
    integer dataset of size `N` can simultaneously achieve the reported rounded `mean` and `sd` (`ddof=1`).
    """
    n_i = int(n)
    lo = int(math.ceil(float(min_val)))
    hi = int(math.floor(float(max_val)))
    m_val = float(mean)
    sd_val = float(sd)
    dec_m = int(decimals_mean)
    dec_s = int(decimals_sd)
    if n_i < 2 or lo >= hi or sd_val < 0.0 or dec_m < 0 or dec_s < 0 or not math.isfinite(m_val) or not math.isfinite(sd_val):
        return {
            "applicable": False,
            "feasible": True,
            "reason": None,
            "n": n_i,
            "reported_mean": m_val,
            "reported_sd": sd_val,
            "support": [lo, hi],
            "iterations_used": 0,
            "seed": seed,
        }

    tol_m = 0.5 * (10.0 ** (-dec_m)) + 1e-12
    tol_s = 0.5 * (10.0 ** (-dec_s)) + 1e-12

    def _matches(val: float, target: float, dec: int, tol: float) -> bool:
        if abs(val - target) <= tol:
            return True
        if round(val, dec) == round(target, dec):
            return True
        half_up = math.floor(val * (10.0**dec) + 0.5 + 1e-12) / (10.0**dec)
        return abs(half_up - target) <= 1e-12

    s_lo = max(n_i * lo, int(math.floor((m_val - tol_m) * n_i)) - 1)
    s_hi = min(n_i * hi, int(math.ceil((m_val + tol_m) * n_i)) + 1)
    cand_sums = [
        s for s in range(s_lo, s_hi + 1)
        if _matches(s / float(n_i), m_val, dec_m, tol_m)
    ]
    cand_sums.sort(key=lambda s: abs((s / float(n_i)) - m_val))

    if not cand_sums:
        return {
            "applicable": True,
            "feasible": False,
            "reason": "SPRITE_INFEASIBLE",
            "sub_reason": "grim_sum_infeasible",
            "n": n_i,
            "reported_mean": m_val,
            "reported_sd": sd_val,
            "support": [lo, hi],
            "decimals_mean": dec_m,
            "decimals_sd": dec_s,
            "iterations_used": 0,
            "seed": seed,
            "witness_summary": None,
        }

    def _concentrated_vec(total_s: int) -> np.ndarray:
        q, r = divmod(total_s, n_i)
        v = np.full(n_i, q, dtype=np.int64)
        if r > 0:
            v[:r] += 1
        return v

    def _extremal_vec(total_s: int) -> np.ndarray:
        v = np.full(n_i, lo, dtype=np.int64)
        rem = total_s - n_i * lo
        span = hi - lo
        k_hi = rem // span
        left = rem % span
        if k_hi > 0:
            v[:k_hi] = hi
        if k_hi < n_i and left > 0:
            v[k_hi] = lo + left
        return v

    def _random_sum_vec(total_s: int, rng_obj: np.random.Generator) -> np.ndarray:
        v = rng_obj.integers(lo, hi + 1, size=n_i, dtype=np.int64)
        diff = int(total_s - int(np.sum(v)))
        while diff != 0:
            if diff > 0:
                idx_c = np.flatnonzero(v < hi)
                pick = int(rng_obj.choice(idx_c))
                step = min(diff, int(hi - v[pick]))
                v[pick] += step
                diff -= step
            else:
                idx_c = np.flatnonzero(v > lo)
                pick = int(rng_obj.choice(idx_c))
                step = min(-diff, int(v[pick] - lo))
                v[pick] -= step
                diff += step
        return v

    rng = np.random.default_rng(int(seed))
    total_iters = 0
    budget_per_sum = max(200, int(max_iter) // max(1, min(len(cand_sums), 6)))

    for total_s in cand_sums[:8]:
        v_min_ss = _concentrated_vec(total_s)
        v_max_ss = _extremal_vec(total_s)
        min_ss = int(np.sum(v_min_ss * v_min_ss))
        max_ss = int(np.sum(v_max_ss * v_max_ss))
        mean_sq_term = (float(total_s) * float(total_s)) / float(n_i)
        min_sd = math.sqrt(max(0.0, (min_ss - mean_sq_term) / float(n_i - 1)))
        max_sd = math.sqrt(max(0.0, (max_ss - mean_sq_term) / float(n_i - 1)))

        if _matches(min_sd, sd_val, dec_s, tol_s):
            return {
                "applicable": True,
                "feasible": True,
                "reason": None,
                "n": n_i,
                "reported_mean": m_val,
                "reported_sd": sd_val,
                "support": [lo, hi],
                "decimals_mean": dec_m,
                "decimals_sd": dec_s,
                "iterations_used": total_iters,
                "seed": seed,
                "witness_summary": {"sum": int(total_s), "sd": round(min_sd, 6)},
            }
        if _matches(max_sd, sd_val, dec_s, tol_s):
            return {
                "applicable": True,
                "feasible": True,
                "reason": None,
                "n": n_i,
                "reported_mean": m_val,
                "reported_sd": sd_val,
                "support": [lo, hi],
                "decimals_mean": dec_m,
                "decimals_sd": dec_s,
                "iterations_used": total_iters,
                "seed": seed,
                "witness_summary": {"sum": int(total_s), "sd": round(max_sd, 6)},
            }
        if sd_val + tol_s < min_sd - 1e-9 or sd_val - tol_s > max_sd + 1e-9:
            continue

        target_ss = (n_i - 1) * (sd_val * sd_val) + mean_sq_term
        starts = [v_min_ss.copy(), v_max_ss.copy(), _random_sum_vec(total_s, rng)]
        per_start = max(60, budget_per_sum // len(starts))

        for vec in starts:
            cur_ss = int(np.sum(vec * vec))
            for _ in range(per_start):
                total_iters += 1
                cur_sd = math.sqrt(max(0.0, (float(cur_ss) - mean_sq_term) / float(n_i - 1)))
                if _matches(cur_sd, sd_val, dec_s, tol_s):
                    return {
                        "applicable": True,
                        "feasible": True,
                        "reason": None,
                        "n": n_i,
                        "reported_mean": m_val,
                        "reported_sd": sd_val,
                        "support": [lo, hi],
                        "decimals_mean": dec_m,
                        "decimals_sd": dec_s,
                        "iterations_used": total_iters,
                        "seed": seed,
                        "witness_summary": {"sum": int(total_s), "sd": round(cur_sd, 6)},
                    }

                inc_idx = np.flatnonzero(vec < hi)
                dec_idx = np.flatnonzero(vec > lo)
                if inc_idx.size == 0 or dec_idx.size == 0:
                    break

                # Evaluate a deterministic seeded batch of paired (+1, -1) moves preserving sum == total_s
                n_probes = min(24, int(inc_idx.size * dec_idx.size))
                cand_is = rng.choice(inc_idx, size=n_probes, replace=True)
                cand_js = rng.choice(dec_idx, size=n_probes, replace=True)
                best_pair: tuple[int, int, int] | None = None
                best_err = abs(float(cur_ss) - target_ss) + 1e9

                for ii_raw, jj_raw in zip(cand_is, cand_js):
                    ii, jj = int(ii_raw), int(jj_raw)
                    if ii == jj:
                        continue
                    new_ss = cur_ss + 2 * (int(vec[ii]) - int(vec[jj]) + 1)
                    err = abs(float(new_ss) - target_ss)
                    if err < best_err:
                        best_err = err
                        best_pair = (ii, jj, new_ss)

                # If stuck in local parity/step plateau, take an exploratory random swap
                if best_pair is None or (best_pair[2] == cur_ss and rng.random() < 0.7):
                    ii = int(rng.choice(inc_idx))
                    jj = int(rng.choice(dec_idx))
                    if ii != jj:
                        new_ss = cur_ss + 2 * (int(vec[ii]) - int(vec[jj]) + 1)
                        vec[ii] += 1
                        vec[jj] -= 1
                        cur_ss = new_ss
                else:
                    ii, jj, new_ss = best_pair
                    vec[ii] += 1
                    vec[jj] -= 1
                    cur_ss = new_ss

    return {
        "applicable": True,
        "feasible": False,
        "reason": "SPRITE_INFEASIBLE",
        "sub_reason": "no_bounded_integer_vector_matches_mean_sd",
        "n": n_i,
        "reported_mean": m_val,
        "reported_sd": sd_val,
        "support": [lo, hi],
        "decimals_mean": dec_m,
        "decimals_sd": dec_s,
        "iterations_used": total_iters,
        "seed": seed,
        "witness_summary": None,
    }


def _infer_bounded_support(row_lbl: str, h_low: str, mean_val: float, cell: str) -> tuple[float, float] | None:
    """Conservatively infer explicit natural support [m, M] from row/column labels without false triggers."""
    text = f"{row_lbl} {h_low}".lower()
    if any(w in text for w in ("change", "delta", "diff", "ratio", "fold", "gain", "loss", "difference")):
        return None
    m_rng = re.search(r"\((\d+(?:\.\d+)?)\s*[-–to]+\s*(\d+(?:\.\d+)?)\)", text)
    if m_rng:
        lo_v, hi_v = float(m_rng.group(1)), float(m_rng.group(2))
        if 0.0 <= lo_v < hi_v <= 500.0 and hi_v < 1900.0 and (lo_v - 1.0) <= mean_val <= (hi_v + 1.0):
            return (lo_v, hi_v)
    if "apgar" in text:
        return (0.0, 10.0)
    if ("glasgow" in text or re.search(r"\bgcs\b", text)) and 1.0 <= mean_val <= 15.5:
        return (3.0, 15.0)
    if "mmse" in text and 0.0 <= mean_val <= 30.5:
        return (0.0, 30.0)
    if ("%" in cell or "percent" in text or "percentage" in text) and 0.0 <= mean_val <= 100.5:
        return (0.0, 100.0)
    if any(k in text for k in ("proportion", "auroc", "auprc", "auc", "dice score", "jaccard")) and 0.0 <= mean_val <= 1.05:
        return (0.0, 1.0)
    return None


def check_statcheck_test_triple(
    kind: str,
    stat_str: str,
    df1: float,
    p_op: str,
    p_str: str,
    df2: float | None = None,
) -> dict[str, Any]:
    """`statcheck` exact rounding-interval P-value consistency check (Nuijten et al., 2016)."""
    s_val = abs(float(stat_str))
    d_s = _infer_decimal_places(stat_str)
    s_lo = max(0.0, s_val - 0.5 * (10.0 ** (-d_s)))
    s_hi = s_val + 0.5 * (10.0 ** (-d_s))

    def _p_from_stat(sv: float) -> float:
        if kind == "t":
            return float(2.0 * stats.t.sf(sv, df=df1))
        if kind == "F":
            assert df2 is not None
            return float(stats.f.sf(sv, dfn=df1, dfd=df2))
        if kind == "chisq":
            return float(stats.chi2.sf(sv, df=df1))
        if kind == "z":
            return float(2.0 * stats.norm.sf(sv))
        raise ValueError(f"Unsupported statcheck kind: {kind}")

    # Larger test statistic -> smaller upper-tail P-value
    p_min = _p_from_stat(s_hi)
    p_max = _p_from_stat(s_lo)
    p_exact = _p_from_stat(s_val)

    p_rep = float(p_str)
    d_p = _infer_decimal_places(p_str)
    p_ulp = 0.5 * (10.0 ** (-d_p))

    if p_op in ("<", "≤"):
        consistent = bool(p_min < p_rep + 1e-12)
        rep_sig = bool(p_rep <= 0.05)
    elif p_op in (">", "≥"):
        consistent = bool(p_max > p_rep - 1e-12)
        rep_sig = False
    else:
        consistent = bool((p_rep + p_ulp >= p_min - 1e-12) and (p_rep - p_ulp <= p_max + 1e-12))
        rep_sig = bool(p_rep < 0.05)

    recomp_sig = bool(p_exact < 0.05)
    decision_error = bool((not consistent) and (rep_sig != recomp_sig))
    return {
        "kind": kind,
        "reported_stat": s_val,
        "df1": df1,
        "df2": df2,
        "reported_p": p_rep,
        "recomputed_p": round(p_exact, 8),
        "valid_p_interval": (round(p_min, 8), round(p_max, 8)),
        "consistent": consistent,
        "decision_error_alpha05": decision_error,
    }


def audit_source_free_published_table(
    headers: list[str],
    body: list[list[str]],
    footnotes_text: str = "",
    integer_row_keywords: tuple[str, ...] = (
        "score", "scale", "likert", "mmse", "nihss", "sofa", "apache", "glasgow",
        "phq", "gad", "hamd", "updrs", "edss", "vas", "grade", "stage",
        "count", "number of", "visits", "episodes", "parity", "gravidity",
        "children", "items", "days", "sessions", "trials", "events",
        "lesions", "nodes", "mutations", "errors",
    ),
) -> dict[str, Any]:
    """Audit any published summary table WITHOUT raw row data via GRIM, Count-% Intervals, and statcheck."""
    col_ns: dict[int, int] = {}
    dedicated_n_cols: list[int] = []
    hdr_lowers: list[str] = [str(h).strip().lower() for h in headers]
    for c_i, h in enumerate(headers):
        m_n = _ANY_HDR_N_RE.search(str(h))
        if m_n:
            col_ns[c_i] = int(m_n.group(1).replace(",", ""))
        if hdr_lowers[c_i] in _DEDICATED_N_COL_HDRS:
            dedicated_n_cols.append(c_i)

    # Check top-2 body subheader rows for `(n = ...)` or dedicated sample-size row
    for r_i in range(min(2, len(body))):
        row = body[r_i]
        if not row:
            continue
        r0 = str(row[0]).strip().lower()
        is_n_row = r0 in ("n", "no.", "sample size", "total n", "participants", "subjects", "")
        for c_i in range(1, len(row)):
            cell_s = str(row[c_i]).strip()
            m_n = _ANY_HDR_N_RE.search(cell_s)
            if m_n and c_i not in col_ns:
                col_ns[c_i] = int(m_n.group(1).replace(",", ""))
            elif is_n_row and cell_s.replace(",", "").isdigit() and 2 <= int(cell_s.replace(",", "")) <= 1000000 and c_i not in col_ns:
                col_ns[c_i] = int(cell_s.replace(",", ""))

    # Check single footnote `N = ...` fallback only for 2-col single-cohort tables
    if len(headers) == 2 and 1 not in col_ns and footnotes_text:
        m_fn = _ANY_HDR_N_RE.findall(footnotes_text)
        if len(m_fn) == 1:
            col_ns[1] = int(m_fn[0].replace(",", ""))

    grim_checked = 0
    grim_inconsistencies: list[dict[str, Any]] = []
    agrimmer_checked = 0
    agrimmer_inconsistencies: list[dict[str, Any]] = []
    bhatia_davis_checked = 0
    bhatia_davis_inconsistencies: list[dict[str, Any]] = []
    sprite_checked = 0
    sprite_inconsistencies: list[dict[str, Any]] = []
    pct_checked = 0
    pct_inconsistencies: list[dict[str, Any]] = []
    statcheck_checked = 0
    statcheck_inconsistencies: list[dict[str, Any]] = []
    statcheck_decision_errors = 0

    for r_i, row in enumerate(body):
        if not row:
            continue
        row_lbl = str(row[0]).strip().lower()
        m_row_n = _ANY_HDR_N_RE.search(row_lbl)
        row_n: int | None = int(m_row_n.group(1).replace(",", "")) if m_row_n else None
        if row_n is None:
            for dc in dedicated_n_cols:
                if dc < len(row) and str(row[dc]).strip().replace(",", "").isdigit():
                    row_n = int(str(row[dc]).strip().replace(",", ""))
                    break

        is_int_var = any(kw in row_lbl for kw in integer_row_keywords) and not any(
            cw in row_lbl for cw in _CONTINUOUS_EXCLUDE_WORDS
        )

        explicit_k = _infer_explicit_item_count(row_lbl, footnotes_text)
        row_k = explicit_k if explicit_k is not None else 1
        row_arms: list[tuple[str, str | None, int]] = []

        for c_i in range(1, len(row)):
            if c_i in dedicated_n_cols:
                continue
            cell = str(row[c_i]).strip()
            if not cell or cell.lower() in _MISSING_CELLS:
                continue

            eff_n = row_n if row_n is not None else col_ns.get(c_i)
            h_low = hdr_lowers[c_i] if c_i < len(hdr_lowers) else ""
            col_implies_pct = ("%" in h_low) or ("percent" in h_low) or ("n (%)" in h_low)

            # 1. Inline `k (p%)` or `k/N (p%)` rounding interval check (require explicit `%` or `%` in column header!)
            m_cp = _INLINE_CNT_PCT_RE.match(cell) or (_INLINE_CNT_NOPCT_RE.match(cell) if col_implies_pct else None)
            if m_cp:
                k_cnt = int(m_cp.group(1).replace(",", ""))
                n_denom = int(m_cp.group(2).replace(",", "")) if m_cp.group(2) else eff_n
                p_str = m_cp.group(3)
                p_val = float(p_str)
                d_p = _infer_decimal_places(p_str)
                if n_denom and n_denom > 0:
                    if not m_cp.group(2) and k_cnt > 2 * n_denom and 0.0 < p_val <= 100.0:
                        continue
                    pct_checked += 1
                    exact_pct = 100.0 * k_cnt / float(n_denom)
                    tol_pct = 0.5 * (10.0 ** (-d_p)) + 1e-6
                    if k_cnt > n_denom or abs(exact_pct - p_val) > tol_pct:
                        pct_inconsistencies.append(
                            {
                                "row": r_i,
                                "col": c_i,
                                "cell": cell,
                                "denom_n": n_denom,
                                "expected_pct": round(exact_pct, max(2, d_p + 1)),
                            }
                        )
                continue

            # 2. GRIM, Analytic-GRIMMER, and Bhatia-Davis checks on `Mean ± SD` or `Mean (SD)` cells
            is_median_hdr = ("median" in h_low) or ("iqr" in h_low) or ("median" in row_lbl) or ("iqr" in row_lbl)
            if not is_median_hdr and not m_cp:
                mean_tok: str | None = None
                sd_tok: str | None = None
                m_pm = re.match(
                    r"^\s*([-+]?\d+(?:\.\d+)?)\s*(?:±|\+/-|\+/−)\s*(\d+(?:\.\d+)?)\s*%?\s*$",
                    cell,
                )
                m_par = re.match(
                    r"^\s*([-+]?\d+(?:\.\d+)?)\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*%?\s*$",
                    cell,
                )
                if m_pm:
                    mean_tok, sd_tok = m_pm.group(1), m_pm.group(2)
                elif m_par and (("sd" in h_low) or ("sd" in row_lbl) or ("s.d" in h_low) or ("s.d" in row_lbl)):
                    mean_tok, sd_tok = m_par.group(1), m_par.group(2)
                elif "±" in cell or "+/-" in cell:
                    parts_pm = re.split(r"±|\+/-", cell)
                    mean_tok = parts_pm[0].strip()
                    if len(parts_pm) >= 2:
                        m_sd_only = re.match(r"^\s*(\d+(?:\.\d+)?)", parts_pm[1].strip())
                        if m_sd_only:
                            sd_tok = m_sd_only.group(1)
                elif "(" in cell and (("mean" in h_low) or ("mean" in row_lbl)) and ("sd" in h_low or "sd" in row_lbl):
                    mean_tok = cell.split("(", 1)[0].strip()
                    m_sd_only = re.match(r"^\s*(\d+(?:\.\d+)?)", cell.split("(", 1)[1].strip())
                    if m_sd_only:
                        sd_tok = m_sd_only.group(1)
                elif h_low in ("mean", "avg", "average") and re.match(r"^\s*[-+]?\d+(?:\.\d+)?\s*$", cell):
                    mean_tok = cell.strip()
                    for s_ci in range(c_i + 1, min(len(row), c_i + 3)):
                        sh_low = hdr_lowers[s_ci] if s_ci < len(hdr_lowers) else ""
                        if sh_low in ("sd", "s.d.", "s.d", "std", "stdev"):
                            scell = str(row[s_ci]).strip()
                            if re.match(r"^\s*\d+(?:\.\d+)?\s*$", scell):
                                sd_tok = scell
                            break

                if is_int_var and eff_n is not None and 5 <= eff_n <= 99 and "%" not in cell:
                    if mean_tok and _infer_decimal_places(mean_tok) in (1, 2):
                        valid_sd = sd_tok if (sd_tok and _infer_decimal_places(sd_tok) in (1, 2)) else None
                        row_arms.append((mean_tok, valid_sd, eff_n))
                        g_res = check_grim_mean_granularity(mean_tok, eff_n, item_count_k=row_k)
                        if g_res["applicable"]:
                            grim_checked += 1
                            if not g_res["consistent"]:
                                grim_inconsistencies.append({"row": r_i, "col": c_i, "cell": cell, **g_res})
                        if valid_sd:
                            ag_res = check_agrimmer_sd_granularity(mean_tok, valid_sd, eff_n, item_count_k=row_k)
                            if ag_res["applicable"]:
                                agrimmer_checked += 1
                                if not ag_res["consistent"]:
                                    agrimmer_inconsistencies.append({"row": r_i, "col": c_i, "cell": cell, **ag_res})

                if mean_tok and sd_tok:
                    mean_v = _parse_single_float(mean_tok)
                    sd_v = _parse_single_float(sd_tok)
                    if mean_v is not None and sd_v is not None:
                        sup = _infer_bounded_support(row_lbl, h_low, mean_v, cell)
                        if sup is not None:
                            bd_res = check_bhatia_davis_bound(
                                mean_v,
                                sd_v,
                                sup[0],
                                sup[1],
                                n_sample=eff_n,
                                dec_mean=_infer_decimal_places(mean_tok),
                                dec_sd=_infer_decimal_places(sd_tok),
                            )
                            if bd_res["applicable"]:
                                bhatia_davis_checked += 1
                                if not bd_res["consistent"]:
                                    bhatia_davis_inconsistencies.append({"row": r_i, "col": c_i, "cell": cell, **bd_res})

                            is_int_bound = (
                                abs(sup[0] - round(sup[0])) < 1e-9
                                and abs(sup[1] - round(sup[1])) < 1e-9
                                and (sup[1] - sup[0]) >= 1.0
                            )
                            is_pct_or_ratio = (
                                "%" in cell
                                or "percent" in row_lbl
                                or "percent" in h_low
                                or any(w in f"{row_lbl} {h_low}" for w in ("proportion", "auroc", "auprc", "auc", "dice", "jaccard"))
                            )
                            is_discrete_domain = (
                                is_int_var
                                or any(k in f"{row_lbl} {h_low}" for k in ("apgar", "glasgow", "gcs", "mmse"))
                                or ((sup[1] - sup[0]) <= 30.0 and not any(cw in row_lbl for cw in _CONTINUOUS_EXCLUDE_WORDS))
                            )
                            if (
                                is_int_bound
                                and not is_pct_or_ratio
                                and is_discrete_domain
                                and explicit_k is None
                                and eff_n is not None
                                and 3 <= eff_n <= 200
                            ):
                                sp_res = check_sprite_feasibility(
                                    eff_n,
                                    mean_v,
                                    sd_v,
                                    int(round(sup[0])),
                                    int(round(sup[1])),
                                    decimals_mean=_infer_decimal_places(mean_tok),
                                    decimals_sd=_infer_decimal_places(sd_tok),
                                )
                                if sp_res["applicable"]:
                                    sprite_checked += 1
                                    if not sp_res["feasible"]:
                                        sprite_inconsistencies.append(
                                            {"rule": "SPRITE_INFEASIBLE", "row": r_i, "col": c_i, "cell": cell, **sp_res}
                                        )

        if explicit_k is None and row_arms:
            row_has_fail = any(x["row"] == r_i for x in grim_inconsistencies) or any(x["row"] == r_i for x in agrimmer_inconsistencies)
            if row_has_fail:
                inf_k = infer_joint_subscale_k(row_arms, max_k=8)
                for rec in grim_inconsistencies:
                    if rec["row"] == r_i:
                        rec["inferred_subscale_k"] = inf_k
                for rec in agrimmer_inconsistencies:
                    if rec["row"] == r_i:
                        rec["inferred_subscale_k"] = inf_k

    # 3. Scan all cells + footnotes for `statcheck` test triples (t, F, chi2, z)
    full_blob = "\n".join(["\t".join(str(x) for x in r) for r in body] + ([footnotes_text] if footnotes_text else []))
    for m_t in _STATCHECK_T_RE.finditer(full_blob):
        df_v = float(m_t.group(1))
        if df_v <= 0:
            continue
        statcheck_checked += 1
        sc = check_statcheck_test_triple("t", m_t.group(2), df_v, m_t.group(3), m_t.group(4))
        if not sc["consistent"]:
            statcheck_inconsistencies.append(sc)
            if sc["decision_error_alpha05"]:
                statcheck_decision_errors += 1

    for m_tdf in _STATCHECK_T_DF_RE.finditer(full_blob):
        df_v = float(m_tdf.group(2))
        if df_v <= 0:
            continue
        statcheck_checked += 1
        sc = check_statcheck_test_triple("t", m_tdf.group(1), df_v, m_tdf.group(3), m_tdf.group(4))
        if not sc["consistent"]:
            statcheck_inconsistencies.append(sc)
            if sc["decision_error_alpha05"]:
                statcheck_decision_errors += 1

    for m_f in _STATCHECK_F_RE.finditer(full_blob):
        d1, d2 = float(m_f.group(1)), float(m_f.group(2))
        if d1 <= 0 or d2 <= 0:
            continue
        statcheck_checked += 1
        sc = check_statcheck_test_triple("F", m_f.group(3), d1, m_f.group(4), m_f.group(5), df2=d2)
        if not sc["consistent"]:
            statcheck_inconsistencies.append(sc)
            if sc["decision_error_alpha05"]:
                statcheck_decision_errors += 1

    for m_c in _STATCHECK_CHISQ_RE.finditer(full_blob):
        d1 = float(m_c.group(1))
        if d1 <= 0:
            continue
        statcheck_checked += 1
        sc = check_statcheck_test_triple("chisq", m_c.group(2), d1, m_c.group(3), m_c.group(4))
        if not sc["consistent"]:
            statcheck_inconsistencies.append(sc)
            if sc["decision_error_alpha05"]:
                statcheck_decision_errors += 1

    for m_z in _STATCHECK_Z_RE.finditer(full_blob):
        statcheck_checked += 1
        sc = check_statcheck_test_triple("z", m_z.group(1), 1.0, m_z.group(2), m_z.group(3))
        if not sc["consistent"]:
            statcheck_inconsistencies.append(sc)
            if sc["decision_error_alpha05"]:
                statcheck_decision_errors += 1

    agrimmer_hard = sum(1 for r in agrimmer_inconsistencies if r.get("inferred_subscale_k") is None)
    agrimmer_subscale = len(agrimmer_inconsistencies) - agrimmer_hard
    total_anomalies = (
        len(grim_inconsistencies)
        + len(agrimmer_inconsistencies)
        + len(bhatia_davis_inconsistencies)
        + len(sprite_inconsistencies)
        + len(pct_inconsistencies)
        + len(statcheck_inconsistencies)
    )
    return {
        "source_free_clean": bool(total_anomalies == 0),
        "total_anomalies": total_anomalies,
        "grim_checked": grim_checked,
        "grim_inconsistencies": grim_inconsistencies,
        "agrimmer_checked": agrimmer_checked,
        "agrimmer_inconsistencies": agrimmer_inconsistencies,
        "agrimmer_hard_infeasible_all_k": agrimmer_hard,
        "agrimmer_subscale_rationalized_count": agrimmer_subscale,
        "bhatia_davis_checked": bhatia_davis_checked,
        "bhatia_davis_inconsistencies": bhatia_davis_inconsistencies,
        "sprite_checked": sprite_checked,
        "sprite_inconsistencies": sprite_inconsistencies,
        "count_pct_checked": pct_checked,
        "count_pct_inconsistencies": pct_inconsistencies,
        "statcheck_checked": statcheck_checked,
        "statcheck_inconsistencies": statcheck_inconsistencies,
        "statcheck_decision_errors": statcheck_decision_errors,
    }
