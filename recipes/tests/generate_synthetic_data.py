#!/usr/bin/env python3
# SIMULATION_ONLY: synthetic boundary stress-test generator for Danqing recipe QA (never real cohort data).
"""Generate extreme boundary-case stress-test CSV + config JSON inputs for all 14 Danqing recipes.

Every synthetic dataset deliberately injects:
- Ultra-long biological labels (30+ characters)
- Skewed / heavy-tail numeric distributions
- Explicit missing values (NaN)
- Dense clusters of overlapping coordinates
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def generate_all_stress_datasets(out_dir: str | Path, seed: int = 20261216) -> dict[str, dict[str, str]]:
    """Create deterministic synthetic stress datasets for all 14 registered recipes."""
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    manifest: dict[str, dict[str, str]] = {}

    def _save(rid: str, df: pd.DataFrame, cfg: dict) -> None:
        csv_p = base / f"{rid}.csv"
        cfg_p = base / f"{rid}.config.json"
        df.to_csv(csv_p, index=False)
        cfg_p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest[rid] = {"data": str(csv_p), "config": str(cfg_p)}

    # 1. butterfly_mirrored_bar (30+ char pathway labels + skewed values + NA)
    df_bf = pd.DataFrame(
        {
            "category": [
                "Interferon Alpha Beta Chronic Signaling Cascade",
                "CD8 Cytotoxic Granule Exocytosis Program",
                "Unswitched IgM IgD Memory B Cell Homeostasis",
                "Myeloid Derived Suppressor Chemotaxis Axis",
                "Oxidative Phosphorylation Mitochondrial Repair",
                "Antigen Processing Cross Presentation MHC-I",
                "Extrafollicular Antibody Secreting Differentiation",
                "Complement Cascade Classical Activation Pathway",
            ],
            "value_left": [3.4, 0.8, 1.2, 4.9, 2.7, np.nan, 3.8, 1.9],
            "value_right": [0.9, 4.6, 3.9, 1.1, 2.3, 4.1, 0.6, 3.2],
            "pval_left": [0.0004, 0.24, 0.08, 0.0002, 0.012, np.nan, 0.003, 0.041],
            "pval_right": [0.19, 0.0003, 0.0018, 0.31, 0.049, 0.0008, 0.42, 0.008],
        }
    )
    _save(
        "butterfly_mirrored_bar",
        df_bf,
        {
            "title": "Opposing Immune Pathway Enrichment",
            "subtitle": "Mirrored pathway enrichment (n = 26 paired samples)",
            "left_title": "Discordant High-Risk",
            "right_title": "Coupled Long-Survivor",
            "left_xlabel": "Enrichment (-log10 P)",
            "right_xlabel": "Enrichment (-log10 P)",
        },
    )

    # 2. multi_group_banded_volcano (dense overlapping genes + realistic cluster names + NA)
    clusters = [
        "Mature Cytotoxic NK Cells",
        "Unswitched IgM Memory B Cells",
        "GZMK Effector Memory CD8 T",
        "Classical Inflammatory Monocytes",
        "Regulatory Foxp3 T Lymphocytes",
    ]
    top_gene_bank = [
        ["GZMB", "PRF1", "NKG7", "KLRD1"],
        ["CD79A", "MS4A1", "TCL1A", "IGHD"],
        ["GZMK", "CCL5", "CD8A", "CXCR3"],
        ["S100A8", "S100A9", "IL1B", "LYZ"],
        ["FOXP3", "IL2RA", "CTLA4", "TIGIT"],
    ]
    rows_vol = []
    for ci, cl in enumerate(clusters):
        for g in range(55):
            fc = float(np.clip(rng.standard_t(df=3) * 0.65 + (0.20 if g < 6 else -0.20 if g < 12 else 0.0), -1.85, 1.85))
            if g in (0, 1):
                fc = float(2.2 + 0.35 * g + rng.uniform(0, 0.25))
                pv = float(10 ** (-rng.uniform(3.5, 6.0)))
            elif g in (2, 3):
                fc = float(-2.1 - 0.30 * (g - 2) - rng.uniform(0, 0.25))
                pv = float(10 ** (-rng.uniform(3.5, 6.0)))
            else:
                pv = float(rng.uniform(0.001, 0.95))
            rows_vol.append(
                {
                    "group": cl,
                    "gene": top_gene_bank[ci][g] if g < 4 else f"G{ci * 60 + g:03d}",
                    "log2fc": np.nan if (ci == 2 and g == 54) else fc,
                    "pval": pv,
                }
            )
    _save(
        "multi_group_banded_volcano",
        pd.DataFrame(rows_vol),
        {
            "title": "Multi-Lineage Differential Expression",
            "subtitle": "Post- vs Pre-treatment across 5 immune compartments (FDR < 0.05)",
            "top_k": 2,
            "fc_cutoff": 0.5,
            "p_cutoff": 0.05,
        },
    )

    # 3. dual_triangle_heatmap (30+ char variable names + NA)
    mat_vars = [
        "CD8 Effector Cytotoxic Module",
        "B-Cell Unswitched IgM Memory",
        "Monocyte Chronic Type-I IFN",
        "Mature Cytotoxic NK Signature",
        "Inflammatory Stress NK State",
        "Plasma M-CSF Baseline Level",
        "Circulating NAMPT Signaling",
    ]
    rows_dt = []
    n_v = len(mat_vars)
    base_corr = rng.uniform(-0.85, 0.85, size=(n_v, n_v))
    base_corr = 0.5 * (base_corr + base_corr.T)
    np.fill_diagonal(base_corr, 1.0)
    for i in range(n_v):
        for j in range(n_v):
            pv = float(10 ** (-rng.uniform(0.2, 4.5)))
            rows_dt.append(
                {
                    "row_var": mat_vars[i],
                    "col_var": mat_vars[j],
                    "upper_val": np.nan if (i == 0 and j == 3) else float(base_corr[i, j]),
                    "lower_val": float(-np.log10(pv)),
                    "upper_pval": pv,
                    "lower_pval": pv,
                }
            )
    _save(
        "dual_triangle_heatmap",
        pd.DataFrame(rows_dt),
        {
            "title": "Cross-Compartment Coupling Matrix",
            "subtitle": "Upper: Spearman correlation; Lower: -log10(P) significance",
        },
    )

    # 4. multi_track_aligned_composite
    mt_feats = [
        ("Interferon Type-I Chronic Response Axis", "Interferon"),
        ("Cytotoxic CD8 Granzyme K Effector Axis", "Adaptive"),
        ("Unswitched IgM IgD Memory B Homing", "Humoral"),
        ("Mature Cytotoxic NK Activation State", "Innate"),
        ("Stress Inflammatory NK Exhaustion", "Innate"),
        ("Myeloid Classical Chemokine Program", "Myeloid"),
        ("Extrafollicular ABC Differentiation", "Humoral"),
        ("Antigen Presentation MHC Class II", "Myeloid"),
    ]
    mt_groups = ["Baseline", "Early On-Tx", "Post-SBRT", "Follow-up"]
    rows_mt = []
    for fi, (ft, cat) in enumerate(mt_feats):
        cnt = int(18 + fi * 11)
        eff = float(rng.uniform(-1.4, 1.6))
        for gi, gr in enumerate(mt_groups):
            rows_mt.append(
                {
                    "feature": ft,
                    "category": cat,
                    "group": gr,
                    "score": float(rng.uniform(-2.1, 2.2)),
                    "pval": float(10 ** (-rng.uniform(0.3, 5.0))),
                    "count": cnt,
                    "effect": eff,
                    "ci_low": eff - 0.35,
                    "ci_high": eff + 0.35,
                }
            )
    _save(
        "multi_track_aligned_composite",
        pd.DataFrame(rows_mt),
        {
            "title": "Multi-Track Pathway Dynamics & Effect Sizes",
            "subtitle": "Aligned activity bubbles, gene set size, and 95% CI effect estimates",
        },
    )

    # 5. raincloud_diff (skewed heavy-tail + NA + long group names)
    rc_groups = [
        ("Control IgG Isotype Reference", 0.0, 0.7),
        ("Anti-TIM3 Monotherapy Cohort", 0.65, 0.85),
        ("Anti-CTLA4 Monotherapy Cohort", 1.15, 0.95),
        ("Dual Checkpoint Combination Arm", 2.05, 1.10),
    ]
    rows_rc = []
    for gname, mu, sd in rc_groups:
        vals = mu + rng.lognormal(mean=0.0, sigma=0.55, size=24) * sd
        for k, v in enumerate(vals):
            rows_rc.append({"group": gname, "value": np.nan if k == 23 else float(v)})
    _save(
        "raincloud_diff",
        pd.DataFrame(rows_rc),
        {
            "title": "Effector Coupling Distribution Across Arms",
            "subtitle": "Half-violin KDE, IQR box, individual points, and two-sided Mann-Whitney P",
            "ylabel": "Coupling index (z-score)",
        },
    )

    # 6. faceted_bubble_corr
    rows_fb = []
    fb_rows = [
        "Chronic Type-I IFN Peripheral Axis",
        "Unswitched IgM Memory B Reserve",
        "CD8 Effector-IFN Coupling Index",
        "Mature Cytotoxic NK Activation",
        "Baseline Myeloid M-CSF Signature",
    ]
    facet_map = {
        "Surgical HCC": ["TCGA-LIHC", "HBV-HCC"],
        "Anti-PD-1 / IO": ["HCC-PD1", "NSCLC-RT"],
        "SBRT + Durva": ["HNSCC-Paired", "Discovery-PBMC"],
    }
    for f_name, cols in facet_map.items():
        for r_name in fb_rows:
            for c_name in cols:
                rows_fb.append(
                    {
                        "facet": f_name,
                        "row_var": r_name,
                        "col_var": c_name,
                        "rho": float(rng.uniform(-0.78, 0.82)),
                        "pval": float(10 ** (-rng.uniform(0.1, 4.2))),
                    }
                )
    _save(
        "faceted_bubble_corr",
        pd.DataFrame(rows_fb),
        {
            "title": "Cross-Cohort Validation Bubble Matrix",
            "subtitle": "Circle size: -log10(P); Fill: Spearman correlation across external cohorts",
        },
    )

    # 7. fc_fc_diagonal_band (overlapping points + inversion quadrants)
    n_fc = 140
    fx = rng.normal(0.0, 1.25, size=n_fc)
    fy = 0.55 * fx + rng.normal(0.0, 1.05, size=n_fc)
    # Inject clear compartmental inversion outliers
    fx[:6] = [2.4, 2.7, 2.2, -2.5, -2.1, 2.8]
    fy[:6] = [-2.2, -1.9, -2.5, 2.3, 2.1, 2.5]
    genes_fc = [
        "MX1_ChronicIFN",
        "IFI44L_Systemic",
        "OAS1_TypeI",
        "GPR183_TLS_Homing",
        "CD79A_IgM_MemB",
        "GZMK_EffectorCD8",
    ] + [f"Feature_{i:03d}" for i in range(6, n_fc)]
    df_fc = pd.DataFrame({"gene": genes_fc, "fc_x": fx, "fc_y": fy})
    df_fc.loc[n_fc - 1, "fc_y"] = np.nan
    _save(
        "fc_fc_diagonal_band",
        df_fc,
        {
            "title": "Tumor vs Peripheral Blood Fold-Change Inversion",
            "subtitle": "Quadrant concordance and compartmental divergence (diagonal band ±0.6)",
            "xlabel": "Peripheral blood Post vs Pre (log2FC)",
            "ylabel": "Intratumoral Post vs Pre (log2FC)",
            "top_k": 6,
        },
    )

    # 8. circular_grouped_bar
    rows_circ = []
    c_groups = ["CD8 T", "B Cell", "NK Cell", "Myeloid", "Stromal"]
    for gi, cg in enumerate(c_groups):
        for k in range(5):
            rows_circ.append(
                {
                    "group": cg,
                    "category": f"{cg}_Program_{k+1}_LongSignatureLabel",
                    "value": float(rng.uniform(1.2, 6.8)),
                }
            )
    _save(
        "circular_grouped_bar",
        pd.DataFrame(rows_circ),
        {
            "title": "Lineage Program Activation Panorama",
            "subtitle": "Radial grouped scores across 25 cellular states",
            "center_label": "25 States\n5 Lineages",
        },
    )

    # 9. mantel_network_heatmap
    m_vars = ["CD8_Eff", "IgM_MemB", "Mono_IFN", "NK_Mature", "NK_Stress", "M_CSF", "NAMPT"]
    rows_man = []
    for i in range(len(m_vars)):
        for j in range(i, len(m_vars)):
            rv = 1.0 if i == j else float(rng.uniform(-0.75, 0.85))
            pv = 0.0001 if i == j else float(10 ** (-rng.uniform(0.2, 3.8)))
            rows_man.append({"record_type": "corr", "source": m_vars[i], "target": m_vars[j], "r_value": rv, "pval": pv})
    for fn in ["Overall Survival", "Event-Free Survival", "TRB Clonal Turnover"]:
        for mv in m_vars:
            rows_man.append(
                {
                    "record_type": "mantel",
                    "source": fn,
                    "target": mv,
                    "r_value": float(rng.uniform(0.08, 0.65)),
                    "pval": float(10 ** (-rng.uniform(0.3, 3.4))),
                }
            )
    _save(
        "mantel_network_heatmap",
        pd.DataFrame(rows_man),
        {
            "title": "Clinical Endpoint Mantel Network & Immune Matrix",
            "subtitle": "Upper-right: pairwise Spearman r; Lower-left: Bezier Mantel links",
        },
    )

    # 10. density_contour_scatter (dense cloud + extreme outliers)
    n_dc = 320
    dx = rng.normal(0.0, 1.0, size=n_dc)
    dy = 0.45 * dx + rng.normal(0.0, 0.9, size=n_dc)
    is_out = np.zeros(n_dc, dtype=bool)
    out_coords = [(3.4, 2.8), (3.1, -2.6), (-3.2, 2.9), (-3.0, -2.5), (2.9, 3.1), (-2.8, 2.4)]
    out_names = ["GPR183", "GZMK", "MX1", "IFI44L", "NAMPT", "CXCR3"]
    labels = [""] * n_dc
    for idx, ((ox, oy), nm) in enumerate(zip(out_coords, out_names)):
        dx[idx], dy[idx] = ox, oy
        is_out[idx] = True
        labels[idx] = nm
    df_dc = pd.DataFrame({"x": dx, "y": dy, "label": labels, "is_outlier": is_out})
    df_dc.loc[n_dc - 1, "x"] = np.nan
    _save(
        "density_contour_scatter",
        df_dc,
        {
            "title": "2D Transcriptomic State Density & Outliers",
            "subtitle": "Gaussian KDE contours over n = 319 features with outlier callouts",
            "xlabel": "Effector activation axis",
            "ylabel": "Chronic interferon axis",
        },
    )

    # 11. oncoprint_clinical_trackstack (Ding Lab CPTAC style)
    n_pts = 22
    pts = [f"P{i+1:02d}" for i in range(n_pts)]
    onco_feats = [
        "CD8 GZMK Effector Program",
        "Unswitched IgM Memory B Reserve",
        "B-Cell Chronic Type-I IFN",
        "Monocyte ISG Activation",
        "Mature Cytotoxic NK State",
        "Baseline Plasma M-CSF",
    ]
    pt_scores = np.linspace(2.4, -2.2, n_pts) + rng.normal(0, 0.2, size=n_pts)
    rows_onco = []
    for pi, pid in enumerate(pts):
        resp = "Responder" if pi < 11 else "Non-Responder"
        stage = ["ALBI-1", "ALBI-2", "ALBI-3"][min(2, pi // 8)]
        arm = "Coupled" if pi < 14 else "Discordant"
        for fi, ft in enumerate(onco_feats):
            sign = 1.0 if fi in (0, 1, 4) else -1.0
            val = float(sign * pt_scores[pi] * 0.7 + rng.normal(0, 0.55))
            rows_onco.append(
                {
                    "sample_id": pid,
                    "feature": ft,
                    "value": np.nan if (pi == 5 and fi == 2) else val,
                    "response": resp,
                    "stage": stage,
                    "arm": arm,
                    "score_bottom": float(pt_scores[pi]),
                }
            )
    _save(
        "oncoprint_clinical_trackstack",
        pd.DataFrame(rows_onco),
        {
            "title": "Multi-Omic Clinical TrackStack Panorama",
            "subtitle": "Column-aligned clinical covariates, immune matrix, prevalence, and coupling index",
        },
    )

    # 12. continuous_spline_hazard (cutpoint-free dose-response)
    bx = np.linspace(-2.5, 2.5, 60)
    hr = np.exp(-0.55 * bx + 0.08 * (bx**2))
    lo = hr * np.exp(-0.35 - 0.08 * np.abs(bx))
    hi = hr * np.exp(0.35 + 0.08 * np.abs(bx))
    dens = np.exp(-0.5 * ((bx - 0.1) / 0.95) ** 2)
    ev_flag = (np.arange(len(bx)) % 4 == 0).astype(int)
    df_spl = pd.DataFrame(
        {
            "biomarker": bx,
            "hr": hr,
            "ci_low": lo,
            "ci_high": hi,
            "density": dens,
            "event_flag": ev_flag,
            "p_overall": 0.0042,
            "p_nonlinear": 0.218,
        }
    )
    _save(
        "continuous_spline_hazard",
        df_spl,
        {
            "title": "Cutpoint-Free Continuous Survival Hazard",
            "subtitle": "Restricted cubic spline HR with 95% CI ribbon and cohort density rug",
            "xlabel": "Post-treatment Effector–IFN Coupling Index (z-score)",
        },
    )

    # 13. paired_donor_slope_trajectory
    n_don = 24
    pre_d = rng.normal(0.1, 0.75, size=n_don)
    post_d = pre_d + rng.normal(0.75, 0.55, size=n_don)
    df_pair = pd.DataFrame(
        {
            "donor_id": [f"Donor_{i+1:02d}" for i in range(n_don)],
            "pre_value": pre_d,
            "post_value": post_d,
        }
    )
    df_pair.loc[n_don - 1, "post_value"] = np.nan
    _save(
        "paired_donor_slope_trajectory",
        df_pair,
        {
            "title": "Paired Pre- to Post-Treatment Shift",
            "subtitle": "Individual donor trajectories (n = 23) and paired shift distribution",
            "ylabel": "Mature Cytotoxic NK signature (z)",
        },
    )

    # 14. multivariate_forest_ablation
    df_for = pd.DataFrame(
        {
            "model": [
                "Coupling Index (Univariate Baseline)",
                "Adjusted for Age, Sex & Viral Etiology",
                "Adjusted for ALBI Grade & Child-Pugh",
                "Adjusted for BCLC Stage, PVTT & AFP",
                "Full Multivariable SOC + ALC Model",
            ],
            "n_patients": [26, 26, 26, 26, 26],
            "events": [18, 18, 18, 18, 18],
            "hr_unadj": [0.31, 0.31, 0.31, 0.31, 0.31],
            "ci_low_unadj": [0.14, 0.14, 0.14, 0.14, 0.14],
            "ci_high_unadj": [0.68, 0.68, 0.68, 0.68, 0.68],
            "hr_adj": [0.31, 0.34, 0.39, 0.44, 0.48],
            "ci_low_adj": [0.14, 0.15, 0.17, 0.19, 0.21],
            "ci_high_adj": [0.68, 0.76, 0.88, 0.99, 1.09],
            "pval_adj": [0.0038, 0.0085, 0.023, 0.047, 0.079],
            "soc_complete": [True, True, True, False, False],
            "missing_covariates": ["None", "None", "None", "PVTT", "PVTT;ALC"],
        }
    )
    _save(
        "multivariate_forest_ablation",
        df_for,
        {
            "title": "Clinical Confounder Ablation Forest Plot",
            "subtitle": "Unadjusted vs SOC-adjusted hazard ratios across sequential Cox models",
        },
    )

    # 15. km_survival_risktable (3-arm survival cohort with censoring & long arm labels)
    km_rows = []
    km_arms = [
        ("High Immune-Stromal Coupling Arm", 26.0, 0.45, 42),
        ("Intermediate Microenvironment State", 17.0, 0.58, 38),
        ("Excluded Cold Fibrotic Phenotype", 10.5, 0.72, 40),
    ]
    for arm_name, scale_m, ev_prob, n_a in km_arms:
        ts = np.clip(rng.exponential(scale=scale_m, size=n_a), 0.5, 48.0)
        evs = (rng.uniform(0.0, 1.0, size=n_a) < ev_prob).astype(int)
        for t_i, e_i in zip(ts, evs):
            km_rows.append({"time": float(t_i), "event": int(e_i), "group": arm_name})
    _save(
        "km_survival_risktable",
        pd.DataFrame(km_rows),
        {
            "title": "Overall Survival by Spatial Niche Stratification",
            "subtitle": "Kaplan-Meier curves with 95% Greenwood CI and aligned numbers at risk",
            "xlabel": "Overall survival (months)",
            "ylabel": "Survival probability",
        },
    )

    # 16. gsea_enrichment_composite (2 pathways across 600 ranked genes)
    n_rank = 600
    ranks = np.arange(1, n_rank + 1)
    rank_met = np.linspace(4.2, -3.8, n_rank) + rng.normal(0.0, 0.12, size=n_rank)
    rank_met = np.sort(rank_met)[::-1]
    gsea_rows = []
    for pname, hit_probs, nes_v, fdr_v in (
        ("HALLMARK_INTERFERON_GAMMA_RESPONSE_SIGNALING", np.exp(-ranks / 110.0), 2.34, 0.0004),
        ("HALLMARK_OXIDATIVE_PHOSPHORYLATION_METABOLISM", np.exp(-(n_rank - ranks) / 120.0), -1.96, 0.0031),
    ):
        p_norm = hit_probs / np.sum(hit_probs)
        hit_idx = set(rng.choice(np.arange(n_rank), size=48, replace=False, p=p_norm).tolist())
        for ri in range(n_rank):
            gsea_rows.append(
                {
                    "rank": int(ranks[ri]),
                    "metric": float(rank_met[ri]),
                    "in_set": 1 if ri in hit_idx else 0,
                    "pathway": pname,
                    "nes": nes_v,
                    "fdr": fdr_v,
                }
            )
    _save(
        "gsea_enrichment_composite",
        pd.DataFrame(gsea_rows),
        {
            "title": "Multi-Pathway GSEA Running Enrichment Profile",
            "subtitle": "Leading-edge barcode distribution across ranked differential expression",
        },
    )

    # 17. roc_pr_calibration_dca (3 diagnostic models, n=160 patients)
    n_roc = 160
    y_true = (rng.uniform(0.0, 1.0, size=n_roc) < 0.38).astype(int)
    roc_rows = []
    for m_name, sep in (
        ("Multimodal DyAM Integrative Signature", 1.75),
        ("Spatial Niche Transcriptomic Score", 1.20),
        ("Standard Clinical ALBI Baseline", 0.55),
    ):
        scores = np.where(y_true == 1, rng.normal(sep, 1.0, size=n_roc), rng.normal(0.0, 1.0, size=n_roc))
        probs = 1.0 / (1.0 + np.exp(-scores))
        for yt_i, pr_i in zip(y_true, probs):
            roc_rows.append({"y_true": int(yt_i), "y_score": float(pr_i), "model": m_name})
    _save(
        "roc_pr_calibration_dca",
        pd.DataFrame(roc_rows),
        {
            "title": "Multimodal Biomarker Discrimination Performance",
            "subtitle": "ROC (with bootstrap 95% CI) and Precision-Recall evaluation (n = 160)",
        },
    )

    # 18. spatial_umap_niche_panel (5 spatial niches, n=1200 spots)
    sp_rows = []
    niche_centers = [
        ("Tumor-Core Proliferative Niche", 1.5, 1.8, 320, 1.4),
        ("Peritumoral Macrophage-Fibrotic Rim", -1.4, 1.5, 280, 0.9),
        ("Periportal CD8+ Effector Infiltrate", 1.8, -1.5, 240, 1.8),
        ("Vascular Endothelial Sinusoidal Zone", -1.6, -1.6, 200, 0.3),
        ("Steatotic Hepatocyte Parenchyma", 0.0, 0.0, 160, -0.4),
    ]
    for cname, cx, cy, n_c, sc_mu in niche_centers:
        sx = rng.normal(cx, 0.55, size=n_c)
        sy = rng.normal(cy, 0.52, size=n_c)
        sc = rng.normal(sc_mu, 0.4, size=n_c)
        for xi, yi, sci in zip(sx, sy, sc):
            sp_rows.append({"x": float(xi), "y": float(yi), "cluster": cname, "score": float(sci)})
    _save(
        "spatial_umap_niche_panel",
        pd.DataFrame(sp_rows),
        {
            "title": "Spatial Transcriptomic Niche Architecture",
            "subtitle": "Embedding contour hulls paired with niche signature enrichment",
            "scale_bar_label": "500 µm",
        },
    )

    # 19. genomic_track_enhancer_arcs (3 cancer tracks + 14 enhancer-promoter arcs + exon-intron gene)
    gt_rows = []
    pos_grid = np.linspace(55_000_000, 55_320_000, 90)
    peak_centers = [55_060_000, 55_140_000, 55_195_000, 55_265_000]
    for t_name, amp_vec in (
        ("GBM", [18.0, 42.0, 26.0, 14.0]),
        ("HNSCC", [12.0, 31.0, 19.0, 24.0]),
        ("BRCA", [9.0, 16.0, 11.0, 8.0]),
    ):
        sig = np.full_like(pos_grid, 0.8)
        for pc, amp in zip(peak_centers, amp_vec):
            sig += amp * np.exp(-0.5 * ((pos_grid - pc) / 6500.0) ** 2)
        sig += rng.uniform(0.0, 0.9, size=len(pos_grid))
        step_bp = float(pos_grid[1] - pos_grid[0])
        for p0, sv in zip(pos_grid, sig):
            gt_rows.append({"row_type": "signal", "track": t_name, "start_bp": float(p0), "end_bp": float(p0 + step_bp), "value": float(sv), "label": "", "highlight": False})
    tss_bp = 55_140_000.0
    for pk, sc, hi in (
        (55_045_000, 0.24, False), (55_060_000, 0.42, True), (55_095_000, 0.19, False),
        (55_175_000, 0.31, True), (55_195_000, 0.48, True), (55_235_000, 0.22, False),
        (55_265_000, 0.38, True), (55_295_000, 0.17, False),
    ):
        gt_rows.append({"row_type": "arc", "track": "CRE", "start_bp": float(pk), "end_bp": tss_bp, "value": sc, "label": "EGFR", "highlight": hi})
    for ex0, ex1 in ((55_135_000, 55_144_000), (55_158_000, 55_164_000), (55_188_000, 55_196_000), (55_212_000, 55_220_000)):
        gt_rows.append({"row_type": "gene", "track": "Gene", "start_bp": float(ex0), "end_bp": float(ex1), "value": 1.0, "label": "EGFR", "highlight": False})
    _save(
        "genomic_track_enhancer_arcs",
        pd.DataFrame(gt_rows),
        {
            "title": "Chromatin Accessibility Tracks and Enhancer-Promoter Loops",
            "subtitle": "Chr7 EGFR locus snATAC coverage and GeneHancer-validated CRE arcs",
            "chrom": "Chr. 7",
            "arc_cbar_label": "CRE score",
        },
    )

    # 20. tss_metaprofile_heatmap (3 modalities x 28 loci across -3kb..+3kb)
    tss_rows = []
    rel_pos = np.linspace(-3000, 3000, 31)
    for m_name, peak_h, width_bp in (
        ("ENCODE ChIP-seq", 9.5, 450.0),
        ("snATAC-seq", 6.2, 780.0),
        ("CUT&RUN", 7.8, 560.0),
    ):
        for loc_i in range(28):
            scale_l = float(np.exp(-loc_i / 18.0)) * rng.uniform(0.85, 1.15)
            curve = peak_h * scale_l * np.exp(-0.5 * (rel_pos / width_bp) ** 2) + rng.uniform(0.1, 0.5, size=len(rel_pos))
            for rp, sv in zip(rel_pos, curve):
                tss_rows.append({"track": m_name, "rel_pos_bp": float(rp), "signal": float(sv), "feature_id": f"Locus_{loc_i + 1:02d}"})
    _save(
        "tss_metaprofile_heatmap",
        pd.DataFrame(tss_rows),
        {
            "title": "Regulon TSS Footprinting Across Epigenomic Assays",
            "subtitle": "Mean +/- 95% SEM profiles aligned with locus-sorted signal heatmap",
            "center_label": "TSS",
            "ylabel": "Read frequency",
        },
    )

    # 21. clustered_annotated_heatmap (8 cancer rows x 16 regulons + top bar + col_ann + row_ann)
    chm_rows = []
    c_rows = ["ccRCC", "PDAC", "CRC", "BRCA", "GBM", "HNSCC", "SKCM", "MM"]
    r_ann = {"ccRCC": "Renal", "PDAC": "GI", "CRC": "GI", "BRCA": "Epithelial", "GBM": "Neural", "HNSCC": "Squamous", "SKCM": "Melanocytic", "MM": "Heme"}
    c_cols = [f"TF{i:02d}" for i in range(1, 17)]
    for ci, col_id in enumerate(c_cols):
        c_grp = "Cancer specific" if ci < 8 else "Tissue specific"
        top_v = float(rng.uniform(4.2, 8.8))
        pref_r = ci % len(c_rows)
        for ri, row_id in enumerate(c_rows):
            val = float(rng.normal(1.8 if ri == pref_r else -0.15, 0.45))
            chm_rows.append({
                "row_id": row_id,
                "col_id": col_id,
                "value": val,
                "col_group": c_grp,
                "top_bar": top_v,
                "col_ann": c_grp,
                "row_ann": r_ann[row_id],
            })
    _save(
        "clustered_annotated_heatmap",
        pd.DataFrame(chm_rows),
        {
            "title": "Pan-Cancer Regulon Activity Atlas",
            "subtitle": "Block-grouped TF regulons with target gene count and specificity tracks",
            "top_bar_ylabel": "log2(targets)",
            "col_ann_label": "Regulon type",
            "row_ann_label": "Lineage",
            "cbar_label": "Scaled AUC",
        },
    )

    # 22. cellchat_chord_circos (6 TME lineages, 16 directed signaling edges)
    cc_edges = [
        ("Tumor", "TAM", 0.92, "SPP1-CD44"), ("TAM", "CD8 T", 0.84, "LGALS9-HAVCR2"),
        ("CAF", "Tumor", 0.78, "COL1A1-SDC1"), ("CD8 T", "Tumor", 0.74, "IFNG-IFNGR1"),
        ("TAM", "CAF", 0.65, "TGFB1-TGFBR1"), ("Endothelial", "CD8 T", 0.58, "CXCL9-CXCR3"),
        ("Tumor", "Endothelial", 0.55, "VEGFA-KDR"), ("CAF", "TAM", 0.51, "CSF1-CSF1R"),
        ("Treg", "CD8 T", 0.48, "CTLA4-CD86"), ("TAM", "Treg", 0.42, "CCL22-CCR4"),
        ("Endothelial", "TAM", 0.36, "ICAM1-ITGB2"), ("Tumor", "CAF", 0.33, "PDGFA-PDGFRA"),
    ]
    cc_df = pd.DataFrame(cc_edges, columns=["source", "target", "weight", "pathway"])
    _save(
        "cellchat_chord_circos",
        cc_df,
        {
            "title": "Spatial TME Ligand-Receptor Communication Network",
            "subtitle": "Directed CellChat/COMMOT signaling strength across 6 immune-stromal lineages",
            "legend_title": "Top L-R axes",
        },
    )

    # 23. upset_multimodal_overlap (180 samples across 4 multi-omic assays)
    up_rows = []
    assays = ["snATAC", "snRNA", "WES-T", "Proteomics"]
    for sid in range(180):
        probs = [0.95, 0.88, 0.72, 0.46]
        for a_name, p_has in zip(assays, probs):
            if rng.uniform(0.0, 1.0) < p_has:
                up_rows.append({"item_id": f"S_{sid:03d}", "set_name": a_name, "present": 1})
    _save(
        "upset_multimodal_overlap",
        pd.DataFrame(up_rows),
        {
            "title": "Multi-Omic Assay Coverage Overlap",
            "subtitle": "Matched single-nucleus and bulk profiling across 180 tumors",
            "inter_ylabel": "Matched samples",
            "set_xlabel": "Assay total",
        },
    )

    # 24. pseudotime_trajectory_ridge (4 anatomical regions x 12 wave features along pseudotime 0..10)
    pt_rows = []
    pt_grid = np.linspace(0.0, 10.0, 25)
    regions = ["Duodenum", "Jejunum", "Ileum", "Colon"]
    feats = [f"Prog_{i + 1:02d}" for i in range(12)]
    for fi, fn in enumerate(feats):
        peak_t = 0.8 + fi * 0.78
        for ri, reg in enumerate(regions):
            shift = (ri - 1.5) * 0.25
            for t_v in pt_grid:
                val = float(np.exp(-0.5 * ((t_v - peak_t) / 1.8) ** 2) + 0.15 * ri + rng.normal(0.0, 0.06))
                pt_rows.append({"pseudotime": float(t_v), "feature": fn, "value": val, "group": reg})
    _save(
        "pseudotime_trajectory_ridge",
        pd.DataFrame(pt_rows),
        {
            "title": "Epithelial Differentiation Trajectory and Chromatin Wave",
            "subtitle": "Compartment-resolved accessibility ribbons aligned with peak-ordered feature heatmap",
            "xlabel": "Differentiation pseudotime",
            "ylabel": "Normalized accessibility",
        },
    )

    # 25. high_density_raster_heatmap (120 features x 48 multi-block columns + 10 callout genes)
    hd_rows = []
    hd_feats = [f"GENE{i + 1:03d}" for i in range(120)]
    hd_blocks = ["Duodenum", "Jejunum", "Ileum", "Colon"]
    hd_callouts = {"GENE005", "GENE018", "GENE031", "GENE044", "GENE058", "GENE072", "GENE085", "GENE098", "GENE109", "GENE117"}
    for ri, fn in enumerate(hd_feats):
        r_grp = "Early" if ri < 40 else ("Mid" if ri < 80 else "Late")
        peak_col = int((ri / 120.0) * 44)
        for bi, bname in enumerate(hd_blocks):
            for k in range(12):
                ci = bi * 12 + k
                val = float(2.2 * np.exp(-0.5 * ((ci - peak_col) / 6.5) ** 2) - 0.6 + rng.normal(0.0, 0.28))
                hd_rows.append(
                    {
                        "row_id": fn,
                        "col_id": f"{bname}|B{k + 1:02d}",
                        "value": val,
                        "row_group": r_grp,
                        "col_group": bname,
                        "highlight_row": 1 if fn in hd_callouts else 0,
                    }
                )
    _save(
        "high_density_raster_heatmap",
        pd.DataFrame(hd_rows),
        {
            "title": "High-Density Multi-Compartment Chromatin-Transcriptome Atlas",
            "subtitle": "120 dynamic loci across 4 intestinal compartments (600 DPI raster body + vector callouts)",
            "cbar_label": "Row z-score",
            "show_row_labels": False,
            "show_col_labels": False,
            "xlabel": "Differentiation pseudotime across compartments",
            "row_ylabel": "Dynamic loci (n = 120)",
        },
    )

    # 26. single_cell_embedding_atlas (12,000 cells x 8 cell states + continuous pseudotime)
    sc_rows = []
    sc_specs = [
        ("Stem", -3.2, 2.4, 1500, 0.08),
        ("TA1", -1.8, 1.9, 1700, 0.22),
        ("TA2", -0.5, 1.2, 1600, 0.36),
        ("Enterocyte Prog", 1.0, 0.8, 1800, 0.54),
        ("Mature Enterocyte", 2.9, 0.2, 2100, 0.88),
        ("Goblet", 0.2, -1.8, 1300, 0.65),
        ("Tuft", -1.9, -2.1, 1000, 0.72),
        ("Enteroendocrine", 2.1, -2.0, 1000, 0.79),
    ]
    for cname, cx, cy, n_cells, pt_mu in sc_specs:
        sx = rng.normal(cx, 0.52, size=n_cells)
        sy = rng.normal(cy, 0.48, size=n_cells)
        pt_v = np.clip(rng.normal(pt_mu, 0.09, size=n_cells), 0.0, 1.0)
        for xi, yi, pti in zip(sx, sy, pt_v):
            sc_rows.append({"x": float(xi), "y": float(yi), "cluster": cname, "continuous_value": float(pti)})
    _save(
        "single_cell_embedding_atlas",
        pd.DataFrame(sc_rows),
        {
            "title": "Single-Cell Epithelial Differentiation Atlas",
            "subtitle": "12,000 cells colored by lineage identity and inferred differentiation pseudotime",
            "left_title": "Cell states (n = 12,000)",
            "right_title": "Pseudotime",
            "cbar_label": "Pseudotime",
        },
    )

    # 27. paired_locus_trajectory_stack (4 compartments x 6 linked CRE peaks along pseudotime)
    pl_rows = []
    pl_x = np.linspace(5.0, 95.0, 45)
    pl_tracks = ["Duodenum", "Jejunum", "Ileum", "Colon"]
    pl_series = ["Exonic 1", "Promoter 1", "Intronic 1", "Intronic 2", "Intronic 3", "Intronic 4"]
    for ti, tr in enumerate(pl_tracks):
        for si, ser in enumerate(pl_series):
            slope = (0.008 * (ti - 1.2) + 0.004 * (si - 2.5))
            base_lvl = 0.25 + 0.12 * (si % 3) + 0.06 * ti
            ys = np.clip(base_lvl + slope * (pl_x - 30.0) + 0.12 * np.sin(pl_x / 18.0 + si) + rng.normal(0.0, 0.03, size=len(pl_x)), 0.02, 0.98)
            for xv_i, yv_i in zip(pl_x, ys):
                pl_rows.append({"x": float(xv_i), "track": tr, "series": ser, "value": float(yv_i)})
    _save(
        "paired_locus_trajectory_stack",
        pd.DataFrame(pl_rows),
        {
            "title": "Linked Cis-Regulatory Peak Dynamics Along Epithelial Differentiation",
            "subtitle": "Six correlated ETV6 peaks across four intestinal compartments",
            "xlabel": "Differentiation pseudotime",
            "ylabel": "Normalized accessibility",
            "legend_title": "Linked peaks",
        },
    )

    # 28. multi_assay_mutation_trackstack (isolated RNG so existing 27 recipes stay byte-identical!)
    rng_v6 = np.random.default_rng(20261217)
    ma_rows = []
    ma_cohorts = [("ccRCC", 2), ("CESC", 2), ("GBM", 7), ("HNSCC", 2), ("SKCM", 5)]
    for cname, cnt in ma_cohorts:
        for k in range(cnt):
            s_id = f"{cname[:3].upper()}-{k + 1:02d}-T1"
            mtype = "C228T" if (cname in ("GBM", "HNSCC") or k % 2 == 0) else "C250T"
            has_bulk = not (cname == "SKCM" and k == 0)
            ma_rows.append(
                {
                    "sample": s_id,
                    "cancer_group": cname,
                    "mut_type": mtype,
                    "bulk_ref": int(rng_v6.integers(4, 22)) if has_bulk else np.nan,
                    "bulk_alt": int(rng_v6.integers(2, 14)) if has_bulk else np.nan,
                    "sc_norm_ref": int(rng_v6.integers(1, 10)),
                    "sc_norm_alt": int(rng_v6.integers(0, 3)),
                    "sc_tum_ref": int(rng_v6.integers(2, 16)),
                    "sc_tum_alt": int(rng_v6.integers(12, 85)),
                }
            )
    _save(
        "multi_assay_mutation_trackstack",
        pd.DataFrame(ma_rows),
        {
            "title": "TERT Promoter Mutation Validation Across Bulk WES & snATAC-seq",
            "subtitle": "Paired Reference vs Mutant allele read counts in Normal vs Cancer nuclei (n = 18 tumors)",
            "mut_track_label": "TERTp mut",
            "bulk_ylabel": "Bulk WES\nread counts",
            "sc_ylabel": "snATAC-seq\nread counts",
            "mut_legend_title": "TERTp mutation",
            "allele_legend_title": "TERTp allele",
        },
    )

    # 29. stacked_compartment_trajectory_heatmap (4 stacked compartments x 28 features x 30 steps)
    sc_feats = [f"TF{i + 1:02d}" for i in range(28)]
    sc_feats[13] = "ETV6"
    sc_comps = ["Duodenum", "Jejunum", "Ileum", "Colon"]
    st_wide: dict[str, list] = {"feature": sc_feats}
    t_grid = np.linspace(0.0, 1.0, 30)
    for ci_c, cname in enumerate(sc_comps):
        for si_t, tv in enumerate(t_grid):
            col_vals = []
            for fi in range(len(sc_feats)):
                phase = (fi / len(sc_feats)) * 2.0 * np.pi + ci_c * 0.65
                col_vals.append(float(np.clip(1.6 * np.sin(phase + tv * 2.8) + rng_v6.normal(0.0, 0.25), -2.2, 2.2)))
            st_wide[f"{cname}|T.{si_t + 1}"] = col_vals
    _save(
        "stacked_compartment_trajectory_heatmap",
        pd.DataFrame(st_wide),
        {
            "title": "Compartment-Stacked Transcription Factor Differentiation Trajectories",
            "subtitle": "28 dynamic TFs across 4 anatomical compartments (30 pseudotime bins each)",
            "matrix_format": "wide",
            "bold_features": ["ETV6"],
            "compartment_short_names": {"Duodenum": "D", "Jejunum": "J", "Ileum": "I", "Colon": "C"},
            "cbar_label": "Row z-score",
            "feature_count_label": "28 TFs",
        },
    )

    # 30. dual_track_paired_forest
    df_dtf = pd.DataFrame(
        {
            "label": [
                "HBV-HCC Proteome: EPHB4 vs PAK4",
                "HBV-HCC Proteome: EPHB4 vs CAD",
                "HBV-HCC Proteome: CAD vs POLD1",
                "CPTAC 11-Cancer: CAD vs POLD3",
                "CPTAC 11-Cancer: CAD pS1859 vs POLD3 pS307",
                "HBV-HCC Phospho: CAD pS1859 vs POLD3 pS413",
            ],
            "est_a": [0.43, -0.07, 0.29, 0.21, 0.10, 0.24],
            "ci_low_a": [0.29, -0.22, 0.14, 0.11, 0.02, 0.07],
            "ci_high_a": [0.55, 0.09, 0.43, 0.30, 0.18, 0.39],
            "fdr_a": [1.6e-7, 0.51, 0.0013, 4.6e-5, 0.057, 0.043],
            "est_b": [0.39, -0.05, 0.22, 0.09, 0.04, 0.25],
            "ci_low_b": [0.25, -0.20, 0.06, -0.01, -0.04, 0.08],
            "ci_high_b": [0.51, 0.11, 0.37, 0.19, 0.12, 0.40],
            "fdr_b": [2.1e-6, 0.62, 0.012, 0.14, 0.48, 0.032],
            "hksj_flag": [False, False, False, False, True, False],
            "n_units": [160, 160, 160, 1186, 4, 135],
        }
    )
    _save(
        "dual_track_paired_forest",
        df_dtf,
        {
            "title": "Dual-Track Pan-Cancer Mediation Sensitivity Forest",
            "subtitle": "Track A (No-Mitotic) vs Track B (With-Mitotic) partial correlations with 95% CI",
            "xlabel": "Partial correlation r (95% CI)",
            "track_a_label": "Track A (No-Mitotic)",
            "track_b_label": "Track B (With-Mitotic)",
        },
    )

    # 31. decision_roadmap_matrix
    df_drm = pd.DataFrame(
        {
            "arm": ["Arm 1: Vascular-Syncytial", "Arm 2A: Nucleotide Supply", "Arm 2B: Replication Fidelity"],
            "stage": ["Phase 1 Co-Culture", "Phase 1 Synchronized", "Phase 2 Rescue"],
            "model_system": ["3D Chorion Assembloid", "CRC / LUAD / HCC (RO-3306)", "TMB-High Isogenic Panel"],
            "assay": ["EPHB4 vs EFNB2 Contact", "CAD S1859A/E +/- Uridine", "PALA / DHODH + dNTP Rescue"],
            "primary_readout": ["Endothelial Branching & Lacuna", "45S pre-rRNA & Chromatin POLD4/3", "dNTP Pool & Replication Fork Stress"],
            "decision_rule": ["Go if trans-EFNB2 restores branching", "Go if Uridine rescues POLD switch", "Go if TMB-High selective IC50 < 2x"],
            "priority": ["High (P0)", "High (P0)", "Medium (P1)"],
        }
    )
    _save(
        "decision_roadmap_matrix",
        df_drm,
        {
            "title": "Two-Arm Experimental Decision & Falsification Roadmap",
            "subtitle": "Pure-vector go/no-go validation plan separating vascular vs metabolic tracks",
        },
    )

    # 32. broken_axis_scaling_law (authentic State Cell 2026 Fig 1D: 11 series, dense linear FLOPs checkpoints)
    rows_sc = []
    # Size 1 degenerate baseline (upper broken strip, terminates early at ~2.4e17 FLOPs)
    for x in np.linspace(5.0e16, 2.4e17, 26):
        rows_sc.append({"series": "1", "x": float(x), "y": 14.88, "y_band": "top"})
    # Main lower scaling-law curves sampled at constant linear FLOPs intervals -> authentic log-x beaded texture!
    xs_main = np.linspace(7.5e16, 7.0e18, 86)
    state_curves = [
        ("16", 0.81, 0.745, 0.055, 0.0),
        ("32", 0.435, 0.388, 0.065, 0.0),
        ("64", 0.252, 0.207, 0.090, 0.0),
        ("128", 0.174, 0.123, 0.145, 0.0),
        ("256", 0.178, 0.083, 0.285, 0.0),
        ("256 (masked attention)", 0.155, 0.098, 0.205, 0.0),
    ]
    for lbl, y_start, y_asymp, decay_p, _ in state_curves:
        for x in xs_main:
            t = (x - xs_main[0]) / max(xs_main[-1] - xs_main[0], 1.0)
            val = y_asymp + (y_start - y_asymp) * ((1.0 + 18.0 * t) ** (-decay_p * 5.0))
            rows_sc.append({"series": lbl, "x": float(x), "y": float(val), "y_band": "bottom"})
    # 256 (pseudobulk): dense early FLOPs band flat around ~0.092 from 5e16 to 7.2e17
    for x in np.linspace(5.0e16, 7.2e17, 45):
        rows_sc.append({"series": "256 (pseudobulk)", "x": float(x), "y": float(0.094 - 0.0025 * (x / 7.2e17)), "y_band": "bottom"})
    # Large optimal sets (512, 768 optimal, 1024 slight overshoot/saturation)
    large_curves = [
        ("512", 0.172, 0.0725, 0.42),
        ("768", 0.170, 0.0615, 0.46),
        ("1024", 0.232, 0.0765, 0.56),
    ]
    for lbl, y_start, y_asymp, k_dec in large_curves:
        for x in xs_main:
            t = (x - xs_main[0]) / max(xs_main[-1] - xs_main[0], 1.0)
            val = y_asymp + (y_start - y_asymp) * ((1.0 + 30.0 * t) ** (-k_dec * 2.2))
            rows_sc.append({"series": lbl, "x": float(x), "y": float(val), "y_band": "bottom"})
    _save(
        "broken_axis_scaling_law",
        pd.DataFrame(rows_sc),
        {
            "title": "Impact of cell set size on perturbation prediction performance",
            "subtitle": "Broken-y-axis log-log convergence separating size=1 from multi-cell set models",
            "xlabel": "Cumulative FLOPs",
            "ylabel": "Validation loss",
            "legend_title": "Cell set size",
        },
    )

    # 33. split_scale_zero_hbar (authentic Cell 2026 scBaseCount Fig 1B multi-species paired counts)
    df_ssh = pd.DataFrame(
        {
            "category": [
                "H. sapiens", "M. musculus",
                "M. mulatta", "D. rerio", "C. jacchus", "D. melanogaster",
                "S. scrofa", "A. thaliana", "R. norvegicus", "B. taurus",
                "G. gallus", "H. glaber", "O. aries", "P. troglodytes",
                "O. cuniculus", "C. elegans", "O. sativa", "Z. mays",
            ],
            "value": [
                298e6, 162e6,
                9.2e6, 6.4e6, 4.8e6, 3.8e6,
                2.8e6, 2.0e6, 1.35e6, 1.25e6,
                1.05e6, 0.92e6, 0.80e6, 0.52e6,
                0.45e6, 0.36e6, 0.32e6, 0.28e6,
            ],
            "value_ref": [
                105e6, 42e6,
                2.8e6, 0.0, 0.65e6, 0.0,
                0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.28e6,
                0.0, 0.0, 0.0, 0.0,
            ],
            "scale_tier": ["major", "major"] + ["minor"] * 16,
        }
    )
    _save(
        "split_scale_zero_hbar",
        df_ssh,
        {
            "title": "Organism cell counts across single-cell repositories",
            "subtitle": "Vertically stacked equal-row-height split-scale zero-baseline paired bars",
            "xlabel": "Cell count",
            "category_header": "Organism",
            "primary_label": "scBaseCount",
            "ref_label": "CZ CELLxGENE",
            "unit_scale": "millions",
        },
    )

    # 34. detached_zero_log_heatmap (authentic 18x15 immune-vs-parenchymal tissue atlas matching Cell 2026 P20 Fig 3B)
    rng_dz = np.random.default_rng(2026)
    tissues_dz = [
        "Blood", "Bone marrow", "Lung", "Eye", "Liver", "Skin", "Thymus", "Muscle",
        "Small intestine", "Spleen", "Mammary", "Pancreas", "Lymph node", "Heart",
        "Large intestine", "Vasculature", "Fat", "Kidney",
    ]
    cts_dz = [
        "T cell", "B cell", "Neutrophil", "Monocyte", "Macrophage", "Plasma cell",
        "Natural killer cell", "Other leukocyte", "Erythrocyte", "Hematopoietic precursor cell",
        "Epithelial cell", "Endothelial cell", "Muscle cell", "Fibroblast", "Progenitor/stem cell",
    ]
    rows_dz = []
    for ri, tis in enumerate(tissues_dz):
        decay = 10.0 ** (-0.12 * ri)
        for ci, ct in enumerate(cts_dz):
            is_immune = ci < 10
            # Authentic block-diagonal biological absence pattern
            if ri < 2 and not is_immune:
                val = 0.0 if (ri == 0 and ci in (10, 11, 12, 13)) or (ri == 1 and ci in (10, 11, 12)) else float(round(10.0 ** rng_dz.uniform(1.0, 5.5)))
            elif ri >= 10 and ci in (2, 8, 9) and rng_dz.random() < 0.72:
                val = 0.0
            elif rng_dz.random() < 0.22:
                val = 0.0
            else:
                lo_exp = 2.6 if is_immune else 2.2
                hi_exp = 6.9 if (ri < 4 and is_immune) else (6.0 if ri < 8 else 5.0)
                val = float(round((10.0 ** rng_dz.uniform(lo_exp, hi_exp)) * decay))
                val = max(1.0, val)
            rows_dz.append({"row_var": tis, "col_var": ct, "value": val})
    _save(
        "detached_zero_log_heatmap",
        pd.DataFrame(rows_dz),
        {
            "title": "Cell type distribution across tissues",
            "subtitle": "Monochrome blue log10 atlas with mid-gray detached zero tile",
            "cbar_label": "Cell count",
            "zero_color": "#A6ACAC",
            "zero_label": "0",
        },
    )

    # 35. radial_callout_embedding (authentic Tahoe-100M Fig 2A: 36 densely packed solid organic islands filling ~82% of disk!)
    rng_rad = np.random.default_rng(202614)
    rad_rows = []
    cl_names = [
        "A549", "RKO", "MIA PaCa-2", "PANC-1", "SNU-1", "SW 900", "NCI-H2030", "CFPAC-1",
        "CHP-212", "RPMI-7951", "KATO III", "A-427", "A-172", "A498", "HT-29", "H4",
        "LS 180", "Hs 766T", "C-33 A", "SW 1271", "SW1417", "NCI-H23", "NCI-H1573", "SNU-423",
        "BT-474", "SK-MEL-2", "AN3 CA", "LOX-IMVI", "HOP62", "SHP-77", "SW48", "HCT15",
        "Panc 03.27", "C32", "AsPC-1", "LoVo",
    ]
    # Sunflower/phyllotaxis packing with tight Voronoi-bounded solid organic multi-lobe continents!
    golden = np.pi * (3.0 - np.sqrt(5.0))
    n_cl = len(cl_names)
    centers = np.zeros((n_cl, 2), dtype=float)
    for i in range(n_cl):
        r_c = 5.3 * np.sqrt((i + 0.45) / n_cl)
        theta_c = i * golden + rng_rad.uniform(-0.08, 0.08)
        centers[i] = [r_c * np.cos(theta_c), r_c * np.sin(theta_c)]
    for i, cname in enumerate(cl_names):
        cx, cy = centers[i]
        # Dense organic kidney/amoeba fill inside Voronoi cell (uniform core + lobed fringe -> solid velvety continent!)
        n_lobes = int(rng_rad.integers(3, 6))
        rot = rng_rad.uniform(0, np.pi)
        c_rot, s_rot = np.cos(rot), np.sin(rot)
        pts_x, pts_y = [], []
        # 1. Dense uniform-disk interior core (eliminates Gaussian center-sparse confetti holes!)
        n_core = 420
        u_r = np.sqrt(rng_rad.uniform(0.0, 1.0, n_core)) * rng_rad.uniform(0.68, 0.86)
        u_a = rng_rad.uniform(0.0, 2.0 * np.pi, n_core)
        # Organic angular wobble so boundary looks like real t-SNE continent, not a round circle
        wobble = 1.0 + 0.16 * np.sin(2.0 * u_a + rot) + 0.12 * np.cos(3.0 * u_a - rot)
        pts_x.append(cx + u_r * wobble * np.cos(u_a))
        pts_y.append(cy + u_r * wobble * np.sin(u_a))
        # 2. Overlapping organic sub-lobes + crisp feathered border spray
        for _ in range(n_lobes):
            ox, oy = rng_rad.uniform(-0.55, 0.55), rng_rad.uniform(-0.55, 0.55)
            sx_l = rng_rad.uniform(0.32, 0.52)
            sy_l = rng_rad.uniform(0.24, 0.42)
            u2_r = np.sqrt(rng_rad.uniform(0.0, 1.0, 140))
            u2_a = rng_rad.uniform(0.0, 2.0 * np.pi, 140)
            lx = sx_l * u2_r * np.cos(u2_a)
            ly = sy_l * u2_r * np.sin(u2_a) + 0.12 * np.sin(lx * 2.0)
            px = cx + ox + c_rot * lx - s_rot * ly
            py = cy + oy + s_rot * lx + c_rot * ly
            pts_x.append(px)
            pts_y.append(py)
        all_x = np.concatenate(pts_x)
        all_y = np.concatenate(pts_y)
        # Tight Voronoi channel ratio (0.93) gives crisp narrow white rivers just like Tahoe-100M Fig 2A
        d_own = np.hypot(all_x - cx, all_y - cy)
        d_all = np.hypot(all_x[:, None] - centers[None, :, 0], all_y[:, None] - centers[None, :, 1])
        d_all[:, i] = np.inf
        d_nbr = np.min(d_all, axis=1)
        mask = (d_own < 0.93 * d_nbr) & (np.hypot(all_x, all_y) <= 6.2)
        keep_x, keep_y = all_x[mask][:720], all_y[mask][:720]
        for x_v, y_v in zip(keep_x, keep_y):
            rad_rows.append({"x": float(x_v), "y": float(y_v), "cluster": cname})
    _save(
        "radial_callout_embedding",
        pd.DataFrame(rad_rows),
        {
            "title": "Tahoe-100M TSNE by Cell Line",
            "subtitle": "Non-crossing optimal-assignment perimeter callout embedding across 36 cancer cell lines",
            "xlabel": "t-SNE 1",
            "ylabel": "t-SNE 2",
        },
    )

    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic boundary stress-test data for all 14 Danqing recipes.")
    parser.add_argument("--out-dir", required=True, help="Output directory for synthetic CSV & config JSON files")
    ns = parser.parse_args()
    m = generate_all_stress_datasets(ns.out_dir)
    print(json.dumps({"generated_recipes": len(m), "out_dir": ns.out_dir}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
