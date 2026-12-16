#!/usr/bin/env python3
"""Danqing V6 Flagship Recipe #28: Multi-Assay Mutation & Read-Count Trackstack (`multi_assay_mutation_trackstack`).

Natively reproduces Nature multi-assay somatic mutation validation stacks (e.g., Ding Lab Nature 2023 Fig 5a
TERT promoter C228T/C250T Bulk WES + snATAC-seq Normal/Cancer read counts + optional RNA expression strip):
  - Top cancer-cohort headers with vertical black inter-group dividers spanning ALL aligned tracks
  - Track 1: Categorical mutation-type color tile strip (e.g. C228T vs C250T)
  - Track 2: Bulk WES Reference vs Mutant stacked bar counts per sample
  - Track 3: Paired Normal vs Cancer snATAC-seq (or scRNA) Reference vs Mutant stacked bar counts
  - Track 4 (optional): Paired scaled RNA expression heatmap tiles (when rna_norm / rna_tum are supplied)
  - Bottom track: Paired Normal vs Cancer cell-group tile strip + rotated sample barcodes
  - Clean right-side stacked legends (`Mutation`, `Allele`, `Cell group`).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recipes.core.theme_danqing import (
    apply_danqing_theme,
    build_recipe_argparser,
    export_recipe_outputs,
    get_profile_palette,
    humanize_label,
    load_table_and_config,
    mm_to_in,
    parse_aspect,
    resolve_column,
    set_figure_titles,
    wrap_label,
)


def render_multi_assay_mutation_trackstack(
    data_path: str | Path,
    out_prefix: str | Path,
    *,
    config_path: str | Path | None = None,
    mode: str = "paper",
    profile: str = "semantic",
    transparent: bool = False,
    title: str | None = None,
    panel_tag: str | None = None,
    subtitle: str | None = None,
    dpi: int = 300,
) -> dict:
    spec = apply_danqing_theme(mode, profile=profile)
    df, cfg = load_table_and_config(data_path, config_path)
    pal = get_profile_palette(profile)
    is_editorial = str(profile).lower() in ("nature", "cell", "replicate")
    is_replicate = str(profile).lower() == "replicate"

    c_samp = resolve_column(df, cfg, "sample", ["sample", "sample_id", "case", "barcode"])
    c_grp = resolve_column(df, cfg, "cancer_group", ["cancer_group", "cancer", "cohort", "group"])
    c_mut = resolve_column(df, cfg, "mut_type", ["mut_type", "mutation", "variant", "allele_type"])
    c_bref = resolve_column(df, cfg, "bulk_ref", ["bulk_ref", "wes_ref", "bulk_reference"])
    c_balt = resolve_column(df, cfg, "bulk_alt", ["bulk_alt", "wes_alt", "bulk_mutant"])
    c_snref = resolve_column(df, cfg, "sc_norm_ref", ["sc_norm_ref", "norm_ref", "normal_ref"])
    c_snalt = resolve_column(df, cfg, "sc_norm_alt", ["sc_norm_alt", "norm_alt", "normal_alt"])
    c_stref = resolve_column(df, cfg, "sc_tum_ref", ["sc_tum_ref", "tum_ref", "cancer_ref"])
    c_stalt = resolve_column(df, cfg, "sc_tum_alt", ["sc_tum_alt", "tum_alt", "cancer_alt"])
    c_rn = resolve_column(df, cfg, "rna_norm", ["rna_norm", "normal_rna"], required=False)
    c_rt = resolve_column(df, cfg, "rna_tum", ["rna_tum", "cancer_rna"], required=False)

    work = df.dropna(subset=[c_samp, c_grp, c_mut]).copy()
    work[c_samp] = work[c_samp].astype(str)
    work[c_grp] = work[c_grp].astype(str)
    work[c_mut] = work[c_mut].astype(str)
    for col in (c_bref, c_balt, c_snref, c_snalt, c_stref, c_stalt):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    has_rna = bool(
        c_rn
        and c_rt
        and work[c_rn].notna().any()
        and work[c_rt].notna().any()
    )
    if has_rna:
        work[c_rn] = pd.to_numeric(work[c_rn], errors="coerce")
        work[c_rt] = pd.to_numeric(work[c_rt], errors="coerce")

    # Preserve input order if already grouped by cancer_group, else sort stably by cancer_group
    if bool(cfg.get("preserve_order", True)):
        work = work.reset_index(drop=True)
    else:
        work = work.sort_values([c_grp, c_samp], kind="mergesort").reset_index(drop=True)

    n_s = max(len(work), 1)
    xs = np.arange(n_s, dtype=float)
    groups_seq = work[c_grp].tolist()

    # Compute contiguous cancer_group blocks
    group_blocks: list[tuple[int, int, str]] = []
    if n_s > 0:
        b0 = 0
        for i in range(1, n_s):
            if groups_seq[i] != groups_seq[i - 1]:
                group_blocks.append((b0, i - 1, groups_seq[i - 1]))
                b0 = i
        group_blocks.append((b0, n_s - 1, groups_seq[-1]))
    divider_xs = [b1 + 0.5 for _, b1, _ in group_blocks[:-1]]

    # Palette resolution: semantic placeholders in semantic mode; exact Nature hues in replicate mode
    raw_muts = list(dict.fromkeys(work[c_mut].tolist()))
    req_mut_order = [str(m) for m in cfg.get("mut_order", []) if str(m) in raw_muts]
    mut_types = req_mut_order + [m for m in raw_muts if m not in req_mut_order]
    custom_mut = {str(k): str(v) for k, v in cfg.get("mut_colors", {}).items()}
    default_mut_rep = ["#E377C2", "#9467BD", "#1F77B4", "#FF7F0E"]
    default_mut_sem = [pal["accent_4"], pal["accent_3"], pal["accent_2"], pal["accent_1"]]
    mut_color_map = {
        m: custom_mut.get(m, (default_mut_rep if is_replicate else default_mut_sem)[i % 4])
        for i, m in enumerate(mut_types)
    }

    allele_colors = cfg.get("allele_colors", {})
    col_ref = str(allele_colors.get("Reference", "#8DA0CB" if is_replicate else pal["down_highlight"]))
    col_mut = str(allele_colors.get("Mutant", "#FC8D62" if is_replicate else pal["up_highlight"]))

    cg_colors = cfg.get("cell_group_colors", {})
    col_norm = str(cg_colors.get("Normal", "#1B9E77" if is_replicate else pal["accent_1"]))
    col_canc = str(cg_colors.get("Cancer", "#D91E85" if is_replicate else pal["up_highlight"]))

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(126.0, 82.0)
    else:
        default_size = (8.2, 5.1) if mode == "paper" else (10.0, 5.625)
    figsize = parse_aspect(cfg.get("aspect", {}).get(mode, ""), default_size)
    fig = plt.figure(figsize=figsize, dpi=dpi)

    eff_title = None if (is_editorial and mode == "paper" and not title) else (title or cfg.get("title"))
    top_margin, subtitle_suppressed = set_figure_titles(
        fig,
        mode,
        title=eff_title,
        subtitle=subtitle or cfg.get("subtitle"),
        spec=spec,
        panel_tag=panel_tag or cfg.get("panel_tag"),
    )

    h_ratios = [0.13, 0.90, 1.05]
    if has_rna:
        h_ratios.append(0.24)
    h_ratios.append(0.18)

    top_pad = min(
        top_margin - (0.06 if eff_title else 0.08),
        0.87 if (is_editorial and not eff_title) else (0.82 if mode == "paper" else 0.74),
    )
    bottom_pad = 0.25 if mode == "paper" else 0.23
    right_pad = 0.76 if mode == "paper" else 0.75

    gs = gridspec.GridSpec(
        len(h_ratios),
        1,
        figure=fig,
        height_ratios=h_ratios,
        hspace=0.14,
        left=0.14 if mode == "paper" else 0.13,
        right=right_pad,
        bottom=bottom_pad,
        top=top_pad,
    )

    row_i = 0
    ax_mut = fig.add_subplot(gs[row_i, 0])
    row_i += 1
    ax_bulk = fig.add_subplot(gs[row_i, 0], sharex=ax_mut)
    row_i += 1
    ax_sc = fig.add_subplot(gs[row_i, 0], sharex=ax_mut)
    row_i += 1
    ax_rna = fig.add_subplot(gs[row_i, 0], sharex=ax_mut) if has_rna else None
    if has_rna:
        row_i += 1
    ax_cg = fig.add_subplot(gs[row_i, 0], sharex=ax_mut)

    # Track 1: Categorical mutation strip + top cancer cohort headers
    for i, m in enumerate(work[c_mut].tolist()):
        ax_mut.add_patch(
            mpatches.Rectangle(
                (i - 0.42, 0.0),
                0.84,
                1.0,
                facecolor=mut_color_map[m],
                edgecolor="#FFFFFF",
                linewidth=0.35,
                zorder=2,
            )
        )
    min_fs = (5.6 if is_replicate else 7.0) if mode == "paper" else 10.0
    # Prevent narrow 1-sample cohort headers (e.g. ccRCC next to CESC) from overlapping horizontally
    hdr_xs = [0.5 * (b0 + b1) for b0, b1, _ in group_blocks]
    min_hdr_sep = 2.75 if n_s >= 18 else 1.6
    for _ in range(4):
        for hi in range(1, len(hdr_xs)):
            if hdr_xs[hi] - hdr_xs[hi - 1] < min_hdr_sep:
                shift = 0.55 * (min_hdr_sep - (hdr_xs[hi] - hdr_xs[hi - 1]))
                hdr_xs[hi - 1] -= shift
                hdr_xs[hi] += shift
    for mid, (b0, b1, bname) in zip(hdr_xs, group_blocks):
        ax_mut.plot([b0 - 0.36, b1 + 0.36], [1.16, 1.16], color="#475569", linewidth=0.55, clip_on=False, zorder=4)
        ax_mut.text(
            mid,
            1.30,
            wrap_label(bname, max_chars=12, max_lines=1),
            ha="center",
            va="bottom",
            fontsize=max(min_fs, spec["annotation"] - (0.8 if (mode == "paper" and n_s >= 20) else 0.0)),
            fontweight="normal",
            color=spec["ink"],
            clip_on=False,
        )
    ax_mut.set_xlim(-0.6, n_s - 0.4)
    ax_mut.set_ylim(0.0, 1.0)
    ax_mut.set_yticks([0.5])
    ax_mut.set_yticklabels([str(cfg.get("mut_track_label", "Mutation"))], fontsize=max(min_fs, spec["annotation"]))
    ax_mut.tick_params(axis="y", length=0, pad=4)
    ax_mut.tick_params(axis="x", length=0, labelbottom=False)
    for sp in ax_mut.spines.values():
        sp.set_visible(False)

    # Track 2: Bulk WES stacked bar counts (Mutant bottom, Reference top)
    b_alt = work[c_balt].fillna(0.0).to_numpy(dtype=float)
    b_ref = work[c_bref].fillna(0.0).to_numpy(dtype=float)
    b_has = (work[c_balt].notna() | work[c_bref].notna()).to_numpy()
    b_w = 0.72
    ax_bulk.bar(xs[b_has], b_alt[b_has], width=b_w, color=col_mut, edgecolor="none", zorder=2)
    ax_bulk.bar(xs[b_has], b_ref[b_has], width=b_w, bottom=b_alt[b_has], color=col_ref, edgecolor="none", zorder=2)
    b_max = max(float(np.nanmax(b_alt + b_ref)) if len(b_alt) else 10.0, 1.0)
    ax_bulk.set_ylim(0.0, b_max * 1.12)
    ax_bulk.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
    ax_bulk.set_ylabel(
        str(cfg.get("bulk_ylabel", "Bulk WES\nread counts")),
        fontsize=max(min_fs, spec["annotation"]),
        fontweight="normal" if mode == "paper" else "bold",
    )
    ax_bulk.tick_params(axis="y", labelsize=max(min_fs, spec["tick"] - 0.2))
    ax_bulk.tick_params(axis="x", length=0, labelbottom=False)
    for sp in ("top", "right"):
        ax_bulk.spines[sp].set_visible(False)

    # Track 3: Paired Normal (left, exact align with Cell group left tile) vs Cancer (right) stacked bars
    sn_alt = work[c_snalt].fillna(0.0).to_numpy(dtype=float)
    sn_ref = work[c_snref].fillna(0.0).to_numpy(dtype=float)
    st_alt = work[c_stalt].fillna(0.0).to_numpy(dtype=float)
    st_ref = work[c_stref].fillna(0.0).to_numpy(dtype=float)
    half_w = 0.38
    sc_transform = str(cfg.get("sc_transform", "linear")).lower()
    sc_scale = float(cfg.get("sc_scale", 1.0))
    if sc_transform == "log2p1":
        sn_tot = sn_alt + sn_ref
        st_tot = st_alt + st_ref
        sn_h = np.log2(sn_tot + 1.0)
        st_h = np.log2(st_tot + 1.0)
        sn_alt_p = np.where(sn_tot > 0, sn_h * (sn_alt / np.maximum(sn_tot, 1e-9)), 0.0)
        sn_ref_p = np.where(sn_tot > 0, sn_h * (sn_ref / np.maximum(sn_tot, 1e-9)), 0.0)
        st_alt_p = np.where(st_tot > 0, st_h * (st_alt / np.maximum(st_tot, 1e-9)), 0.0)
        st_ref_p = np.where(st_tot > 0, st_h * (st_ref / np.maximum(st_tot, 1e-9)), 0.0)
    else:
        sn_alt_p, sn_ref_p = sn_alt * sc_scale, sn_ref * sc_scale
        st_alt_p, st_ref_p = st_alt * sc_scale, st_ref * sc_scale

    ax_sc.bar(xs - 0.21, sn_alt_p, width=half_w, color=col_mut, edgecolor="none", zorder=2)
    ax_sc.bar(xs - 0.21, sn_ref_p, width=half_w, bottom=sn_alt_p, color=col_ref, edgecolor="none", zorder=2)
    ax_sc.bar(xs + 0.21, st_alt_p, width=half_w, color=col_mut, edgecolor="none", zorder=2)
    ax_sc.bar(xs + 0.21, st_ref_p, width=half_w, bottom=st_alt_p, color=col_ref, edgecolor="none", zorder=2)
    sc_max = max(float(np.nanmax(np.maximum(sn_alt_p + sn_ref_p, st_alt_p + st_ref_p))) if len(sn_alt_p) else 10.0, 1.0)
    ax_sc.set_ylim(0.0, sc_max * 1.12)
    ax_sc.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax_sc.set_ylabel(
        str(cfg.get("sc_ylabel", "snATAC-seq\nread counts")),
        fontsize=max(min_fs, spec["annotation"]),
        fontweight="normal" if mode == "paper" else "bold",
    )
    ax_sc.tick_params(axis="y", labelsize=max(min_fs, spec["tick"] - 0.2))
    ax_sc.tick_params(axis="x", length=0, labelbottom=False)
    for sp in ("top", "right"):
        ax_sc.spines[sp].set_visible(False)

    # Optional Track 4: Paired RNA scaled expression strip
    if ax_rna is not None and c_rn and c_rt:
        rn_v = work[c_rn].to_numpy(dtype=float)
        rt_v = work[c_rt].to_numpy(dtype=float)
        rmax = max(float(np.nanpercentile(np.abs(np.concatenate([rn_v[np.isfinite(rn_v)], rt_v[np.isfinite(rt_v)]])), 98)), 1.0)
        cmap_r = plt.get_cmap("RdBu_r")
        for i in range(n_s):
            for off, v in ((-0.21, rn_v[i]), (0.21, rt_v[i])):
                fc = "#D9D9D9" if not np.isfinite(v) else cmap_r(0.5 + 0.5 * np.clip(v / rmax, -1.0, 1.0))
                ax_rna.add_patch(mpatches.Rectangle((i + off - 0.19, 0.0), 0.38, 1.0, facecolor=fc, edgecolor="#FFFFFF", linewidth=0.25))
        ax_rna.set_ylim(0.0, 1.0)
        ax_rna.set_yticks([0.5])
        ax_rna.set_yticklabels([str(cfg.get("rna_track_label", "RNA"))], fontsize=max(min_fs, spec["annotation"]))
        ax_rna.tick_params(axis="y", length=0, pad=4)
        ax_rna.tick_params(axis="x", length=0, labelbottom=False)
        for sp in ax_rna.spines.values():
            sp.set_visible(False)

    # Bottom track: Paired Cell group (Normal | Cancer) strip + sample labels
    for i in range(n_s):
        ax_cg.add_patch(mpatches.Rectangle((i - 0.40, 0.0), 0.38, 1.0, facecolor=col_norm, edgecolor="#FFFFFF", linewidth=0.25))
        ax_cg.add_patch(mpatches.Rectangle((i + 0.02, 0.0), 0.38, 1.0, facecolor=col_canc, edgecolor="#FFFFFF", linewidth=0.25))
    ax_cg.set_ylim(0.0, 1.0)
    ax_cg.set_yticks([0.5])
    ax_cg.set_yticklabels([str(cfg.get("cell_group_label", "Cell group"))], fontsize=max(min_fs, spec["annotation"]))
    ax_cg.tick_params(axis="y", length=0, pad=4)
    ax_cg.set_xticks(xs)
    samp_fs = max(min_fs, spec["tick"] - (1.0 if n_s > 20 else 0.2)) if mode == "paper" else max(10.0, spec["tick"] - 1.2)
    ax_cg.set_xticklabels(
        [wrap_label(s, max_chars=16, max_lines=1) for s in work[c_samp].tolist()],
        rotation=90,
        ha="center",
        va="top",
        fontsize=samp_fs,
    )
    ax_cg.tick_params(axis="x", length=0, pad=3)
    for sp in ax_cg.spines.values():
        sp.set_visible(False)

    # Vertical inter-cohort black dividers across ALL tracks
    all_track_axes = [ax_mut, ax_bulk, ax_sc] + ([ax_rna] if ax_rna is not None else []) + [ax_cg]
    for dx in divider_xs:
        for ax_t in all_track_axes:
            ax_t.axvline(dx, color="#333333", linewidth=0.55, zorder=5)

    # Clean right-side stacked legends (Mutation, Allele, Cell group)
    leg_x = right_pad + 0.025
    mut_handles = [mpatches.Patch(facecolor=mut_color_map[m], edgecolor="none", label=wrap_label(m, max_chars=14, max_lines=1)) for m in mut_types[:5]]
    allele_handles = [
        mpatches.Patch(facecolor=col_ref, edgecolor="none", label="Reference"),
        mpatches.Patch(facecolor=col_mut, edgecolor="none", label="Mutant"),
    ]
    cg_handles = [
        mpatches.Patch(facecolor=col_norm, edgecolor="none", label="Normal"),
        mpatches.Patch(facecolor=col_canc, edgecolor="none", label="Cancer"),
    ]
    l_fs = max(min_fs, spec["annotation"]) if mode == "paper" else max(10.0, spec["annotation"] - 0.5)
    lt_fs = max(min_fs, spec["legend"]) if mode == "paper" else max(10.2, spec["legend"] - 0.4)

    fig.legend(
        handles=mut_handles,
        title=str(cfg.get("mut_legend_title", "Mutation")),
        loc="upper left",
        bbox_to_anchor=(leg_x, top_pad + 0.01),
        fontsize=l_fs,
        title_fontsize=lt_fs,
        frameon=False,
        handlelength=0.9,
        handletextpad=0.4,
        labelspacing=0.35,
    )
    fig.legend(
        handles=allele_handles,
        title=str(cfg.get("allele_legend_title", "Allele")),
        loc="center left",
        bbox_to_anchor=(leg_x, 0.56),
        fontsize=l_fs,
        title_fontsize=lt_fs,
        frameon=False,
        handlelength=0.9,
        handletextpad=0.4,
        labelspacing=0.35,
    )
    fig.legend(
        handles=cg_handles,
        title=str(cfg.get("cell_group_label", "Cell group")),
        loc="lower left",
        bbox_to_anchor=(leg_x, bottom_pad + 0.02),
        fontsize=l_fs,
        title_fontsize=lt_fs,
        frameon=False,
        handlelength=0.9,
        handletextpad=0.4,
        labelspacing=0.35,
    )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="multi_assay_mutation_trackstack",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={
            "sample": c_samp,
            "cancer_group": c_grp,
            "mut_type": c_mut,
            "bulk_ref": c_bref,
            "bulk_alt": c_balt,
            "sc_norm_ref": c_snref,
            "sc_norm_alt": c_snalt,
            "sc_tum_ref": c_stref,
            "sc_tum_alt": c_stalt,
        },
        n_rows=len(work),
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_3", "accent_4"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={
            "n_samples": n_s,
            "n_cohorts": len(group_blocks),
            "has_rna_strip": has_rna,
            "profile": profile,
            "subtitle_suppressed_in_paper": subtitle_suppressed,
        },
    )


def main() -> int:
    parser = build_recipe_argparser(
        "multi_assay_mutation_trackstack",
        "Sample-aligned multi-assay somatic mutation trackstack (categorical mutation strip + Bulk WES stacked reads + paired Normal/Cancer single-cell stacked reads + Cell group strip).",
    )
    ns = parser.parse_args()
    render_multi_assay_mutation_trackstack(
        ns.data,
        ns.out_prefix,
        config_path=ns.config,
        mode=ns.mode,
        profile=ns.profile,
        transparent=ns.transparent,
        title=ns.title,
        panel_tag=ns.panel_tag,
        subtitle=ns.subtitle,
        dpi=ns.dpi,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
