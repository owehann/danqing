#!/usr/bin/env python3
"""Danqing V6 Flagship Recipe #29: Stacked Compartment Trajectory Heatmap (`stacked_compartment_trajectory_heatmap`).

Natively reproduces horizontally oriented multi-compartment pseudotime-by-feature trajectory atlases
(e.g., HuBMAP Nature 2023 Fig 6d: D / J / I / C stacked vertically as 4 bands of 90 pseudotime steps,
with all 67 TFs along the TOP X-axis in exact published order, bolded focal TFs like ETV6, and
blue-cyan-yellow diverging colormap):
  - Accepts wide CSV/Parquet (`feature` + `Compartment|Step` columns) OR long CSV (`compartment, step, feature, value`)
  - 600 DPI rasterized sub-heatmaps inside 100% vector axes frame and crisp rotated top feature typography
  - Supports both `--profile semantic` (Stage-2 recolor safe) and `--profile replicate` (exact Nature colorscales).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.colors as mcolors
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


def _load_table(data_path: str | Path, config_path: str | Path | None) -> tuple[pd.DataFrame, dict]:
    p = Path(data_path)
    if p.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(p)
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8")) if config_path else {}
        return df, cfg
    return load_table_and_config(data_path, config_path)


def render_stacked_compartment_trajectory_heatmap(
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
    df, cfg = _load_table(data_path, config_path)
    pal = get_profile_palette(profile)
    is_editorial = str(profile).lower() in ("nature", "cell", "replicate")
    is_replicate = str(profile).lower() == "replicate"

    c_comp = resolve_column(df, cfg, "compartment", ["compartment", "region", "tissue", "track"], required=False)
    c_step = resolve_column(df, cfg, "step", ["step", "pseudotime", "bin", "time_bin"], required=False)
    c_feat = resolve_column(df, cfg, "feature", ["feature", "tf", "gene", "row_id", "motif"], required=False)
    c_val = resolve_column(df, cfg, "value", ["value", "zscore", "score", "activity"], required=False)

    is_wide = (str(cfg.get("matrix_format", "")).lower() == "wide") or (c_comp is None or c_val is None)

    comp_mats: dict[str, np.ndarray] = {}
    comp_order: list[str] = []
    feat_order: list[str] = []

    if is_wide:
        id_col = c_feat or df.columns[0]
        val_cols = [c for c in df.columns if c != id_col and "|" in str(c)]
        work = df.dropna(subset=[id_col]).copy()
        work[id_col] = work[id_col].astype(str)
        work = work.drop_duplicates(subset=[id_col]).reset_index(drop=True)
        feat_order = work[id_col].tolist()
        if bool(cfg.get("reverse_features", False)):
            feat_order = list(reversed(feat_order))
            work = work.set_index(id_col).loc[feat_order].reset_index()

        # Group `Compartment|Step` columns preserving order
        by_comp: dict[str, list[str]] = {}
        for col in val_cols:
            cname = str(col).split("|", 1)[0]
            by_comp.setdefault(cname, []).append(col)
        req_comp_order = [str(c) for c in cfg.get("compartment_order", []) if str(c) in by_comp]
        comp_order = req_comp_order if req_comp_order else list(by_comp.keys())
        for cname in comp_order:
            sub_m = work[by_comp[cname]].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            # Transpose to shape (n_steps, n_features) so steps run vertically and features run along X!
            comp_mats[cname] = sub_m.T
        n_rows_input = len(work) * len(val_cols)
    else:
        work = df.dropna(subset=[c_comp, c_step, c_feat, c_val]).copy()
        work[c_comp] = work[c_comp].astype(str)
        work[c_feat] = work[c_feat].astype(str)
        work[c_val] = pd.to_numeric(work[c_val], errors="coerce")
        work = work.dropna(subset=[c_val]).reset_index(drop=True)
        n_rows_input = len(work)

        feat_order = list(dict.fromkeys(work[c_feat].tolist()))
        if bool(cfg.get("reverse_features", False)):
            feat_order = list(reversed(feat_order))
        raw_comps = list(dict.fromkeys(work[c_comp].tolist()))
        req_comp_order = [str(c) for c in cfg.get("compartment_order", []) if str(c) in raw_comps]
        comp_order = req_comp_order if req_comp_order else raw_comps

        for cname in comp_order:
            sub = work[work[c_comp] == cname]
            piv = sub.pivot_table(index=c_step, columns=c_feat, values=c_val, aggfunc="mean")
            try:
                piv = piv.loc[sorted(piv.index, key=lambda x: float(str(x).replace("T.", "")))]
            except Exception:
                pass
            piv = piv.reindex(columns=feat_order).fillna(0.0)
            comp_mats[cname] = piv.to_numpy(dtype=float)

    n_comp = max(len(comp_order), 1)
    n_feat = max(len(feat_order), 1)

    all_vals = np.concatenate([m.ravel() for m in comp_mats.values()]) if comp_mats else np.array([0.0])
    vlim = float(cfg.get("vlim", 0.0))
    if vlim <= 0:
        finite = all_vals[np.isfinite(all_vals)]
        vlim = max(float(np.nanpercentile(np.abs(finite), 98)) if len(finite) else 2.0, 0.5)

    cmap_name = str(cfg.get("cmap", "nature_blue_yellow" if is_replicate else "diverging")).lower()
    if cmap_name in ("nature_blue_yellow", "blue_yellow", "hubmap_6d"):
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "danqing_nature_by",
            ["#2B5B84", "#2E7EB3", "#3FA6C0", "#7EC8A7", "#DFDA5B", "#FCE824"],
        )
        norm = mcolors.Normalize(vmin=-vlim, vmax=vlim)
    elif cmap_name in plt.colormaps():
        cmap = plt.get_cmap(cmap_name)
        norm = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)
    else:
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "danqing_sc_div",
            [pal["down_highlight"], "#F8FAFC", pal["up_highlight"]],
        )
        norm = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)

    if mode == "paper" and is_editorial:
        default_size = mm_to_in(148.0, 48.0)
    else:
        default_size = (8.8, 3.8) if mode == "paper" else (10.0, 5.2)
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

    top_pad = float(cfg.get("top_pad", min(top_margin - 0.17, 0.72 if (is_editorial and not eff_title) else (0.68 if mode == "paper" else 0.62))))
    bottom_pad = float(cfg.get("bottom_pad", 0.08 if mode == "paper" else 0.10))

    gs = gridspec.GridSpec(
        n_comp,
        2,
        figure=fig,
        width_ratios=[1.0, 0.022],
        hspace=float(cfg.get("band_hspace", 0.08)),
        wspace=0.025,
        left=0.065 if mode == "paper" else 0.08,
        right=0.90,
        bottom=bottom_pad,
        top=top_pad,
    )

    min_fs = (5.2 if (is_replicate and n_feat > 45) else 7.0) if mode == "paper" else 10.0
    short_map = {str(k): str(v) for k, v in cfg.get("compartment_short_names", {}).items()}
    bold_set = {str(x).strip().upper() for x in cfg.get("bold_features", [])}
    feat_fs = float(cfg.get("feature_fontsize", 0.0))
    if feat_fs <= 0:
        if mode == "paper":
            feat_fs = max(min_fs, spec["tick"] - (1.8 if (is_replicate and n_feat > 45) else 0.2))
        else:
            feat_fs = max(10.0, spec["tick"] - 1.2)

    sem_accent_cols = [pal["down_highlight"], pal["accent_1"], pal["accent_2"], pal["up_highlight"]]
    show_comp_bar = bool(cfg.get("show_compartment_accent_bar", not is_replicate))
    last_im = None
    axes: list[plt.Axes] = []
    for ci, cname in enumerate(comp_order):
        ax = fig.add_subplot(gs[ci, 0])
        axes.append(ax)
        mat = comp_mats[cname]
        last_im = ax.imshow(
            mat,
            aspect="auto",
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            rasterized=True,
            zorder=2,
        )
        if show_comp_bar:
            ax.add_patch(
                mpatches.Rectangle(
                    (-0.018, 0.0),
                    0.012,
                    1.0,
                    transform=ax.transAxes,
                    facecolor=sem_accent_cols[ci % len(sem_accent_cols)],
                    edgecolor="none",
                    clip_on=False,
                    zorder=5,
                )
            )
        ax.set_xlim(-0.5, n_feat - 0.5)
        ax.set_yticks([])
        lbl_txt = short_map.get(cname, cname[:12])
        ax.set_ylabel(
            lbl_txt,
            rotation=0,
            ha="right",
            va="center",
            fontsize=max(min_fs, spec["axis_title"] - (0.3 if mode == "paper" else 0.0)),
            fontweight="normal",
            labelpad=9 if show_comp_bar else 6,
            color=spec["ink"],
        )
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color("#334155")
            ax.spines[sp].set_linewidth(0.45)

        if ci == 0:
            ax.xaxis.tick_top()
            ax.set_xticks(range(n_feat))
            ax.set_xticklabels(
                [wrap_label(f, max_chars=12, max_lines=1) for f in feat_order],
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=feat_fs,
                color=spec["ink"],
            )
            if bold_set:
                for t in ax.get_xticklabels():
                    if t.get_text().strip().upper() in bold_set:
                        t.set_fontweight("bold")
            ax.tick_params(axis="x", top=False, bottom=False, labeltop=True, labelbottom=False, pad=2.5)
        else:
            ax.set_xticks([])
            ax.tick_params(axis="x", length=0, labelbottom=False, labeltop=False)

    # Compact right-side colorbar aligned to lower half (matching HuBMAP Fig 6d) or full height
    cax = fig.add_subplot(gs[max(0, n_comp // 2):, 1] if is_replicate else gs[:, 1])
    cb = fig.colorbar(last_im, cax=cax)
    if bool(cfg.get("invert_colorbar", False)):
        cax.invert_yaxis()
    cb.set_label(
        humanize_label(cfg.get("cbar_label", "Row z-score")),
        fontsize=max(min_fs, spec["annotation"]),
        fontweight="normal",
        labelpad=4,
    )
    def _fmt_cb(v: float) -> str:
        return f"{int(round(v))}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"
    cb.set_ticks([-vlim, 0.0, vlim])
    cb.set_ticklabels([_fmt_cb(-vlim), "0", _fmt_cb(vlim)])
    cb.ax.tick_params(labelsize=max(min_fs, spec["annotation"]), length=2.0)
    cb.outline.set_linewidth(0.45)

    footer_lbl = cfg.get("feature_count_label")
    if footer_lbl and axes:
        axes[-1].text(
            1.0,
            -0.28,
            str(footer_lbl),
            transform=axes[-1].transAxes,
            ha="right",
            va="top",
            fontsize=max(min_fs, spec["annotation"]),
            color=spec["ink"],
        )

    return export_recipe_outputs(
        fig,
        out_prefix,
        recipe_id="stacked_compartment_trajectory_heatmap",
        mode=mode,
        data_path=data_path,
        config=cfg,
        mapping_used={"compartment": c_comp or "wide_prefix", "feature": c_feat or df.columns[0]},
        n_rows=n_rows_input,
        semantic_colors_used=["up_highlight", "down_highlight", "accent_1", "accent_2"],
        transparent=transparent,
        dpi=dpi,
        extra_meta={
            "n_compartments": n_comp,
            "n_features": n_feat,
            "profile": profile,
            "subtitle_suppressed_in_paper": subtitle_suppressed,
        },
    )


def main() -> int:
    parser = build_recipe_argparser(
        "stacked_compartment_trajectory_heatmap",
        "Vertically stacked multi-compartment pseudotime-by-feature raster trajectory heatmap with top-mounted rotated feature labels and selective bolding.",
    )
    ns = parser.parse_args()
    render_stacked_compartment_trajectory_heatmap(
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
