"""Schema-aware real-world tabular adapter & physical-unit guard for Danqing (`danqing.data_adapter`).

Bridges real messy published workbooks (wide multi-sheet Nature/Cell Source Data `.xlsx`,
multi-row titles, merged headers, sparse spacer columns) to Danqing's upstream CNS high-order
recipes WITHOUT per-paper hardcoding and WITHOUT melting incompatible physical units.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

_INDEX_SHEET_COL_RE = re.compile(r"(?i)^(?:fig(?:ure)?\.?\s*\d+[a-z]?\b|extended\s+data\b|supplementary\s+table\b)")
_PAIRED_TIME_RE = re.compile(r"(?i)\b(?:week|wk|day|month|mo|hr|hour|pre|post|before|after|baseline|ctrl|control|treat|untreated|veh)\b")
_CLINICAL_COL_RE = re.compile(r"(?i)\b(?:response|outcome|stage|grade|albi|bclc|age|sex|gender|tmb|pd[- ]?l1|pack[- ]?years?|lesion|arm|treatment|survival|status|group|cohort)\b")
_ID_COL_RE = re.compile(r"(?i)(?:^|_)(?:id|index|sample|patient|donor|subject|case|barcode)(?:$|_)")

_UNIT_FAMILY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("age_time", re.compile(r"(?i)\b(?:age|year|years|month|months|week|weeks|day|days)\b")),
    ("percent_rate", re.compile(r"(?i)(?:%|\bpercent\b|\brate\b|\bfraction\b|\bproportion\b|\bratio\b)")),
    ("count_burden", re.compile(r"(?i)\b(?:count|num\.?|number|lesion|lesions|tmb|mutations?|degree)\b")),
    ("score_index", re.compile(r"(?i)\b(?:score|index|z[- ]?score|modularity|connectivity|connectivities)\b")),
    ("assay_signal", re.compile(r"(?i)\b(?:luciferase|intensity|fluorescence|expression|abundance|tpm|fpkm|cpm)\b")),
)


def _infer_unit_family(col_name: str) -> str:
    s = str(col_name or "")
    for fam, pat in _UNIT_FAMILY_PATTERNS:
        if pat.search(s):
            return fam
    return "generic_numeric"


def check_unit_compatibility(df: pd.DataFrame, numeric_cols: list[str]) -> tuple[bool, list[str], str]:
    """Select the largest physically compatible subset of numeric columns.

    Prevents invalid wide-to-long melting of incompatible units (e.g. Age vs Lesions vs PD-L1).
    """
    if len(numeric_cols) <= 1:
        return True, list(numeric_cols), "single_numeric_column"

    # Group by unit family first
    by_fam: dict[str, list[str]] = {}
    for c in numeric_cols:
        by_fam.setdefault(_infer_unit_family(c), []).append(c)

    # Pick dominant family with >= 2 columns if available; else check magnitude compatibility
    multi_fams = [(len(cols), fam, cols) for fam, cols in by_fam.items() if len(cols) >= 2]
    if multi_fams:
        multi_fams.sort(key=lambda x: (-x[0], x[1] == "generic_numeric"))
        cand_cols = multi_fams[0][2]
        fam_name = multi_fams[0][1]
    else:
        cand_cols = list(numeric_cols)
        fam_name = "mixed_families"
        # Distinct explicit non-generic families => incompatible!
        explicit_fams = {f for f in by_fam if f != "generic_numeric"}
        if len(explicit_fams) >= 2:
            return False, [], f"incompatible_unit_families:{sorted(explicit_fams)}"

    # Verify median absolute scale within <= 25x across compatible candidates
    meds: list[tuple[str, float]] = []
    for c in cand_cols:
        vals = pd.to_numeric(df[c], errors="coerce").dropna().abs()
        med = float(vals.median()) if len(vals) else 0.0
        meds.append((c, med))
    pos_meds = [m for _, m in meds if m > 1e-9]
    if len(pos_meds) >= 2:
        ratio = max(pos_meds) / max(min(pos_meds), 1e-9)
        if ratio > 25.0:
            # Keep largest cluster within 15x of median of medians
            ref = float(np.median(pos_meds))
            kept = [c for c, m in meds if m <= 1e-9 or (ref / 15.0 <= m <= ref * 15.0)]
            if len(kept) >= 2:
                return True, kept, f"scale_filtered_{fam_name}"
            return False, [], f"incompatible_magnitude_span:{ratio:.1f}x"
    return True, cand_cols, f"compatible_{fam_name}"


def extract_best_table(source_path: str | Path) -> dict[str, Any]:
    """Extract the cleanest rectangular numeric-bearing table from an .xlsx, .csv, or .tsv file."""
    sp = Path(source_path)
    if not sp.exists():
        return {"ok": False, "status": "FILE_NOT_FOUND", "reason": f"Missing {sp}"}

    if sp.suffix.lower() in {".csv", ".tsv", ".txt"}:
        sep = "\t" if sp.suffix.lower() in {".tsv", ".txt"} else ","
        df = pd.read_csv(sp, sep=sep)
        return _summarize_extracted_df(df, sheet_used=sp.name)

    import openpyxl

    wb = openpyxl.load_workbook(sp, data_only=True, read_only=False)
    best_score = -1.0
    best_df: pd.DataFrame | None = None
    best_sheet: str | None = None

    for sname in wb.sheetnames:
        ws = wb[sname]
        rows = list(
            ws.iter_rows(
                min_row=1,
                max_row=min(ws.max_row or 1, 300),
                max_col=min(ws.max_column or 1, 35),
                values_only=True,
            )
        )
        if len(rows) < 4:
            continue
        hdr_idx = None
        for idx, r in enumerate(rows[:20]):
            non_empty = [c for c in r if c is not None and str(c).strip() != ""]
            if len(non_empty) >= 2 and sum(isinstance(c, str) for c in non_empty) >= 2:
                num_hits = 0
                for nxt in rows[idx + 1 : idx + 5]:
                    num_hits += sum(isinstance(v, (int, float)) for v in nxt if v is not None)
                if num_hits >= 2:
                    hdr_idx = idx
                    break
        if hdr_idx is None:
            continue

        raw_hdr = rows[hdr_idx]
        valid_cols = [ci for ci, h in enumerate(raw_hdr) if h is not None and str(h).strip() != ""]
        if len(valid_cols) < 2:
            continue

        col_names: list[str] = []
        seen: dict[str, int] = {}
        for ci in valid_cols:
            cname = " ".join(str(raw_hdr[ci]).strip().split())[:42]
            if cname in seen:
                seen[cname] += 1
                cname = f"{cname}_{seen[cname]}"
            else:
                seen[cname] = 1
            col_names.append(cname)

        # Reject cover/index sheets whose headers look like "Fig. 1d ..." descriptions
        if all(_INDEX_SHEET_COL_RE.match(c) for c in col_names):
            continue

        body = []
        for r in rows[hdr_idx + 1 :]:
            vals = [r[ci] if ci < len(r) else None for ci in valid_cols]
            if all(v is None or str(v).strip() == "" for v in vals):
                continue
            body.append(vals)
        if len(body) < 3:
            continue

        df = pd.DataFrame(body, columns=col_names)
        num_cols = [c for c in df.columns if pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.5]
        if not num_cols:
            continue
        score = float(len(df)) * float(len(num_cols))
        if score > best_score:
            best_score = score
            best_df = df
            best_sheet = sname

    wb.close()
    if best_df is None or best_sheet is None:
        return {
            "ok": False,
            "status": "UNSUPPORTED_INDEX_SHEET",
            "reason": "Workbook contains no clean rectangular numeric data sheet (likely cover/index or unstructured sheet).",
        }
    return _summarize_extracted_df(best_df, sheet_used=best_sheet)


def _summarize_extracted_df(df: pd.DataFrame, sheet_used: str) -> dict[str, Any]:
    # Drop completely empty columns
    df = df.dropna(axis=1, how="all").copy()
    num_cols: list[str] = []
    cat_cols: list[str] = []
    for c in df.columns:
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.notna().mean() >= 0.55 and conv.nunique(dropna=True) >= 2:
            num_cols.append(c)
        else:
            cat_cols.append(c)
    return {
        "ok": True,
        "status": "EXTRACTED",
        "sheet_used": sheet_used,
        "df": df,
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": list(df.columns),
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
    }


def adapt_table_for_danqing(
    source_path: str | Path,
    out_dir: str | Path,
    *,
    caption: str = "",
    title: str | None = None,
) -> dict[str, Any]:
    """Infer scientific table archetype and adapt raw wide/messy data into a Danqing recipe-ready CSV + config."""
    ext = extract_best_table(source_path)
    if not ext["ok"]:
        return {
            "adapted_ok": False,
            "status": ext.get("status", "EXTRACT_FAILED"),
            "reason": ext.get("reason", "Extraction failed"),
            "recipe_id": None,
        }

    df: pd.DataFrame = ext["df"]
    num_cols: list[str] = ext["numeric_columns"]
    cat_cols: list[str] = ext["categorical_columns"]
    out_base = Path(out_dir)
    out_base.mkdir(parents=True, exist_ok=True)
    adapted_csv = out_base / "adapted_tidy.csv"
    config_json = out_base / "adapted_config.json"

    n_rows = len(df)
    plot_title = title or f"Source Data ({ext['sheet_used']})"

    # Archetype 1: Patient x Clinical Covariates + Feature/Driver Matrix -> oncoprint_clinical_trackstack
    clin_cols = [c for c in df.columns if _CLINICAL_COL_RE.search(c)]
    id_cols = [c for c in cat_cols if _ID_COL_RE.search(c)]
    non_clin_num = [c for c in num_cols if c not in clin_cols]
    if n_rows >= 10 and (len(clin_cols) >= 2 or len(id_cols) >= 1) and len(non_clin_num) >= 5:
        sample_col = id_cols[0] if id_cols else None
        sub = df.head(24).copy()
        if sample_col:
            sids = sub[sample_col].astype(str).tolist()
        else:
            sids = [f"S{i+1:02d}" for i in range(len(sub))]
        # Select top <=8 variance homogeneous feature columns (z-scored per feature for unified matrix scale)
        feat_cands = non_clin_num[:12]
        feat_vars: list[tuple[float, str]] = []
        for fc in feat_cands:
            vals = pd.to_numeric(sub[fc], errors="coerce")
            sd = float(vals.std(skipna=True)) if vals.notna().sum() >= 3 else 0.0
            feat_vars.append((sd, fc))
        feat_vars.sort(reverse=True)
        chosen_feats = [fc for sd, fc in feat_vars[:8] if sd > 0] or feat_cands[:6]

        # Pick optional clinical annotation tracks
        cat_clin = [c for c in clin_cols if c in cat_cols and sub[c].nunique(dropna=True) <= 6]
        num_clin = [c for c in clin_cols if c in num_cols]
        resp_col = cat_clin[0] if len(cat_clin) >= 1 else None
        stage_col = cat_clin[1] if len(cat_clin) >= 2 else None
        score_col = num_clin[0] if num_clin else None

        long_rows = []
        feat_z: dict[str, pd.Series] = {}
        for fc in chosen_feats:
            v = pd.to_numeric(sub[fc], errors="coerce")
            sd = float(v.std(skipna=True))
            feat_z[fc] = (v - float(v.mean(skipna=True))) / (sd if sd > 1e-9 else 1.0)

        for idx_r in range(len(sub)):
            sid = sids[idx_r]
            if score_col:
                sc_val = pd.to_numeric(sub[score_col].iloc[idx_r], errors="coerce")
                bot_v = float(sc_val) if pd.notna(sc_val) else 0.0
            else:
                _vals = [float(feat_z[fc].iloc[idx_r]) for fc in chosen_feats if pd.notna(feat_z[fc].iloc[idx_r])]
                bot_v = float(np.mean(_vals)) if _vals else 0.0
            for fc in chosen_feats:
                row_d = {
                    "sample_id": sid,
                    "feature": fc,
                    "value": float(feat_z[fc].iloc[idx_r]) if pd.notna(feat_z[fc].iloc[idx_r]) else np.nan,
                    "score_bottom": bot_v,
                }
                if resp_col:
                    row_d["response"] = str(sub[resp_col].iloc[idx_r])
                if stage_col:
                    row_d["stage"] = str(sub[stage_col].iloc[idx_r])
                long_rows.append(row_d)

        pd.DataFrame(long_rows).to_csv(adapted_csv, index=False)
        cfg = {
            "title": plot_title,
            "bottom_ylabel": score_col[:16] if score_col else "Mean Z",
        }
        config_json.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        return {
            "adapted_ok": True,
            "status": "ADAPTED",
            "archetype": "patient_clinical_feature_matrix",
            "recipe_id": "oncoprint_clinical_trackstack",
            "sheet_used": ext["sheet_used"],
            "unit_guard": "zscore_feature_matrix_with_clinical_tracks",
            "adapted_csv": str(adapted_csv),
            "config_json": str(config_json),
        }

    # Archetype 2: High-Dim Feature x Condition Matrix (>=6 compatible numeric columns + 1 ID/feature col)
    # -> dual_triangle_heatmap (upper Spearman r, lower -log10 P across top <=7 conditions)
    if len(cat_cols) == 1 and len(num_cols) >= 6:
        unit_ok, compat_cols, unit_msg = check_unit_compatibility(df, num_cols)
        if unit_ok and len(compat_cols) >= 4:
            use_cols = compat_cols[:7]
            num_mat = df[use_cols].apply(pd.to_numeric, errors="coerce")
            tri_rows = []
            for c1 in use_cols:
                for c2 in use_cols:
                    pair = num_mat[[c1, c2]].dropna()
                    if c1 == c2:
                        rv, pv = 1.0, 1e-4
                    elif len(pair) >= 4:
                        res_s = stats.spearmanr(pair[c1], pair[c2])
                        rv = float(res_s.statistic) if np.isfinite(res_s.statistic) else 0.0
                        pv = float(res_s.pvalue) if np.isfinite(res_s.pvalue) else 1.0
                    else:
                        rv, pv = 0.0, 1.0
                    tri_rows.append(
                        {
                            "row_var": c1,
                            "col_var": c2,
                            "upper_val": rv,
                            "lower_val": float(-np.log10(max(pv, 1e-12))),
                            "upper_pval": pv,
                            "lower_pval": pv,
                        }
                    )
            pd.DataFrame(tri_rows).to_csv(adapted_csv, index=False)
            cfg = {"title": plot_title, "upper_label": "Spearman r", "lower_label": "-log10(P)"}
            config_json.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            return {
                "adapted_ok": True,
                "status": "ADAPTED",
                "archetype": "high_dim_condition_correlation_matrix",
                "recipe_id": "dual_triangle_heatmap",
                "sheet_used": ext["sheet_used"],
                "unit_guard": unit_msg,
                "adapted_csv": str(adapted_csv),
                "config_json": str(config_json),
            }

    # Archetype 3: 1 Category Column + 2 Comparable Numeric Arm Columns -> butterfly_mirrored_bar
    if len(cat_cols) == 1 and len(num_cols) == 2:
        unit_ok, compat_cols, unit_msg = check_unit_compatibility(df, num_cols)
        if unit_ok and len(compat_cols) == 2:
            c_cat = cat_cols[0]
            c_l, c_r = compat_cols[0], compat_cols[1]
            tmp = df[[c_cat, c_l, c_r]].copy()
            tmp[c_l] = pd.to_numeric(tmp[c_l], errors="coerce")
            tmp[c_r] = pd.to_numeric(tmp[c_r], errors="coerce")
            agg = tmp.groupby(c_cat, as_index=False)[[c_l, c_r]].mean().dropna().head(10)
            agg = agg.rename(columns={c_cat: "category", c_l: "value_left", c_r: "value_right"})
            if len(agg) >= 2:
                agg.to_csv(adapted_csv, index=False)
                def _clean_arm_title(raw: str, max_len: int = 34) -> str:
                    s = str(raw).strip()
                    if ":" in s and len(s.split(":", 1)[0].strip()) >= 6 and len(s) > max_len:
                        s = s.split(":", 1)[0].strip()
                    if len(s) <= max_len:
                        return s
                    cut = s[:max_len].rsplit(" ", 1)[0].rstrip(":,- ")
                    return cut if len(cut) >= 8 else s[:max_len].rstrip(":,- ")

                cfg = {
                    "title": plot_title,
                    "left_title": _clean_arm_title(c_l),
                    "right_title": _clean_arm_title(c_r),
                    "left_xlabel": "Measured value",
                    "right_xlabel": "Measured value",
                }
                config_json.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
                return {
                    "adapted_ok": True,
                    "status": "ADAPTED",
                    "archetype": "two_arm_category_comparison",
                    "recipe_id": "butterfly_mirrored_bar",
                    "sheet_used": ext["sheet_used"],
                    "unit_guard": unit_msg,
                    "adapted_csv": str(adapted_csv),
                    "config_json": str(config_json),
                }

    # Archetype 4: Wide Multi-Group Comparable Numeric Columns (0 non-index cat cols, 2..8 num cols)
    if len(cat_cols) == 0 and len(num_cols) >= 2:
        unit_ok, compat_cols, unit_msg = check_unit_compatibility(df, num_cols)
        if not unit_ok or len(compat_cols) < 2:
            return {
                "adapted_ok": False,
                "status": "UNIT_INCOMPATIBLE",
                "reason": f"Physical-unit guard blocked melting incompatible columns ({unit_msg})",
                "recipe_id": None,
            }
        # Paired 2-column timepoint comparison -> paired_donor_slope_trajectory
        if len(compat_cols) == 2 and n_rows >= 4 and any(_PAIRED_TIME_RE.search(c) for c in compat_cols):
            c_pre, c_post = compat_cols[0], compat_cols[1]
            pair_df = pd.DataFrame(
                {
                    "donor_id": [f"Sample_{i+1:02d}" for i in range(n_rows)],
                    "pre_value": pd.to_numeric(df[c_pre], errors="coerce"),
                    "post_value": pd.to_numeric(df[c_post], errors="coerce"),
                }
            ).dropna()
            if len(pair_df) >= 4:
                pair_df.to_csv(adapted_csv, index=False)
                cfg = {"title": plot_title, "pre_label": c_pre[:18], "post_label": c_post[:18], "ylabel": "Observed value"}
                config_json.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
                return {
                    "adapted_ok": True,
                    "status": "ADAPTED",
                    "archetype": "paired_two_timepoint",
                    "recipe_id": "paired_donor_slope_trajectory",
                    "sheet_used": ext["sheet_used"],
                    "unit_guard": unit_msg,
                    "adapted_csv": str(adapted_csv),
                    "config_json": str(config_json),
                }

        # Multi-group comparable distributions -> auto-melt to tidy raincloud_diff
        melt_cols = compat_cols[:5]
        long_df = df[melt_cols].melt(var_name="group", value_name="value")
        long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
        long_df = long_df.dropna()
        if len(long_df) >= 6:
            long_df.to_csv(adapted_csv, index=False)
            cfg = {"title": plot_title, "ylabel": "Observed metric"}
            config_json.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            return {
                "adapted_ok": True,
                "status": "ADAPTED",
                "archetype": "wide_multigroup_distributions",
                "recipe_id": "raincloud_diff",
                "sheet_used": ext["sheet_used"],
                "unit_guard": unit_msg,
                "adapted_csv": str(adapted_csv),
                "config_json": str(config_json),
            }

    # Archetype 5A: Dense 2D Continuous Coordinates (>=30 rows, >=2 continuous numeric cols, e.g. connectivity/network nodes)
    if n_rows >= 30 and len(num_cols) >= 2:
        # Prefer continuous high-cardinality numeric columns (skip replicate/ID integers)
        cont_cols = [c for c in num_cols if pd.to_numeric(df[c], errors="coerce").nunique(dropna=True) >= 12]
        if len(cont_cols) >= 2:
            cx, cy = cont_cols[0], cont_cols[1]
            text_lbl_cols = [
                c
                for c in cat_cols
                if len(df[c].dropna()) > 0
                and float(pd.to_numeric(df[c].dropna(), errors="coerce").notna().mean()) < 0.25
            ]
            lbl_col = text_lbl_cols[0] if text_lbl_cols else None
            out_dict: dict[str, Any] = {
                "x": pd.to_numeric(df[cx], errors="coerce"),
                "y": pd.to_numeric(df[cy], errors="coerce"),
            }
            if lbl_col:
                out_dict["label"] = df[lbl_col].astype(str)
            out_df = pd.DataFrame(out_dict).dropna(subset=["x", "y"])
            if len(out_df) >= 15:
                out_df.to_csv(adapted_csv, index=False)
                cfg = {"title": plot_title, "xlabel": cx[:32], "ylabel": cy[:32], "top_k": 6}
                config_json.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
                return {
                    "adapted_ok": True,
                    "status": "ADAPTED",
                    "archetype": "continuous_2d_density_scatter",
                    "recipe_id": "density_contour_scatter",
                    "sheet_used": ext["sheet_used"],
                    "unit_guard": "bivariate_2d_axes",
                    "adapted_csv": str(adapted_csv),
                    "config_json": str(config_json),
                }

    # Archetype 5B: Already-Tidy Grouped Long Table (1 low-cardinality grouping col + primary numeric outcome)
    if cat_cols and num_cols:
        grp_cands = [
            c for c in cat_cols if 2 <= int(df[c].dropna().nunique()) <= 6 and not _ID_COL_RE.search(c)
        ]
        # Pick primary outcome column (prefer rate/score/% over replicate/index number)
        out_cands = [c for c in num_cols if not re.search(r"(?i)\b(?:replicate|no\.|number|index|id)\b", c)]
        outcome_col = out_cands[-1] if out_cands else num_cols[-1]
        if grp_cands:
            g_col = grp_cands[0]
            tidy = pd.DataFrame(
                {
                    "group": df[g_col].astype(str),
                    "value": pd.to_numeric(df[outcome_col], errors="coerce"),
                }
            ).dropna()
            if len(tidy) >= 6 and tidy["group"].nunique() >= 2:
                tidy.to_csv(adapted_csv, index=False)
                cfg = {"title": plot_title, "ylabel": outcome_col[:32]}
                config_json.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
                return {
                    "adapted_ok": True,
                    "status": "ADAPTED",
                    "archetype": "tidy_grouped_long_table",
                    "recipe_id": "raincloud_diff",
                    "sheet_used": ext["sheet_used"],
                    "unit_guard": "single_outcome_column",
                    "adapted_csv": str(adapted_csv),
                    "config_json": str(config_json),
                }

    # Fallback: check if numeric columns alone form a compatible multi-group matrix (e.g. N10 with 2 non-numeric header/empty cols)
    if len(num_cols) >= 2:
        unit_ok, compat_cols, unit_msg = check_unit_compatibility(df, num_cols)
        if unit_ok and len(compat_cols) >= 2:
            melt_cols = compat_cols[:5]
            long_df = df[melt_cols].melt(var_name="group", value_name="value")
            long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
            long_df = long_df.dropna()
            if len(long_df) >= 6:
                long_df.to_csv(adapted_csv, index=False)
                cfg = {"title": plot_title, "ylabel": "Observed metric"}
                config_json.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
                return {
                    "adapted_ok": True,
                    "status": "ADAPTED",
                    "archetype": "compatible_numeric_columns_melt",
                    "recipe_id": "raincloud_diff",
                    "sheet_used": ext["sheet_used"],
                    "unit_guard": unit_msg,
                    "adapted_csv": str(adapted_csv),
                    "config_json": str(config_json),
                }

    return {
        "adapted_ok": False,
        "status": "UNADAPTABLE_SCHEMA",
        "reason": f"Could not safely map columns {ext['columns'][:8]} without violating physical-unit compatibility.",
        "recipe_id": None,
    }
