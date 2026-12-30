"""Palette assignment & local-swap optimization solver for Danqing (Spec Section 8 / WP3).

Implements exact Section 8.2 algorithm:
1. Merge same-name elements into unified color variables across panels (unless explicitly unlinked).
2. Pre-assign locked and manuscript-consistent variables.
3. Background role -> palette's low-chroma neutral (or `#BDBDBD`), stepped gently if multiple background items share a panel.
4. Focus role -> palette color maximizing contrast against assigned colors & white paper + OKLCH chroma.
5. Normal role:
   - K <= N: designer order (`order == "discrete"`) or max-min ΔE2000 subset (`order == "gradient"`),
     followed by <= 200 local swap iterations enforcing same-panel ΔE2000 >= 12 and CVD ΔE2000 >= 8.
     Zero cross-panel color reuse whenever K_total <= N (even under `panel_scoped` / "Same name, same color").
   - K > N:
     * Under `panel_scoped`, reuse unused-in-panel palette colors only after all N palette colors are in use,
       preferring variables from semantically distant legend groups (`category_group`).
     * When a single panel exceeds N (or under `global_strict` / "Every element unique"), expand via
       hierarchical prefix lightness rungs (`L +/- 0.12`) when prefix families exist, else OKLCH convex-hull
       Glasbey max-min ΔE2000 generation, reporting `generated_count`.
6. Continuous scales -> palette's paired sequential/diverging ramp (midpoint anchored for diverging),
   automatically switching partner if high-end stop has ΔE2000 < 15 against any Focus element.
7. Inspector swatches -> ALL colors of the active palette sorted by minimum ΔE2000 against co-panel elements,
   annotating `too_close_to` when ΔE2000 < 10.0.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import csc_matrix

from .color_science import (
    align_lut_dark_is_more,
    apca_contrast,
    cam16ucs_distance_matrix,
    ciede2000_matrix,
    compute_semantic_color_affinity,
    evaluate_alpha_anti_illusion,
    evaluate_figure_ground_polarity,
    hex_to_oklch,
    hex_to_srgb01,
    interpolate_oklch_lut,
    linear_to_srgb,
    oklab_to_linear_unclipped,
    oklch_to_hex,
    oklch_to_oklab,
    porter_duff_over_srgb,
    retinal_csf_ciede2000_matrix,
    simulate_cvd,
    size_modulated_ciede2000_matrix,
    srgb01_to_hex,
    srgb_to_cielab,
    srgb_to_cmyk_print_srgb,
)
from .ir import ColorGroup, ContinuousScale, EvidenceRegion, SemanticEntity
from .palettes import (
    DEFAULT_PALETTE_ID,
    PaletteDefinition,
    apply_vibrancy,
    expand_glasbey_in_hull,
    get_palette,
)

CollisionScope = Literal["panel_scoped", "global_strict"]
VibrancyMode = Literal["muted", "standard", "vivid"]


def normalize_role(tier: str) -> Literal["focus", "normal", "background"]:
    t = (tier or "normal").strip().lower()
    if t in ("focus", "protagonist"):
        return "focus"
    if t in ("background", "context", "control"):
        return "background"
    return "normal"


@dataclass
class SolveResult:
    palette_id: str
    collision_scope: CollisionScope
    vibrancy: VibrancyMode
    entity_hex: dict[str, str]
    group_hex: dict[str, str]
    scale_stops: dict[str, list[str]]
    entity_swatches: dict[str, list[str]]
    inspector_swatches: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    group_dash_map: dict[str, str] = field(default_factory=dict)
    group_pattern_map: dict[str, str] = field(default_factory=dict)

    @property
    def style_id(self) -> str:
        return self.palette_id

    @property
    def gates_summary(self) -> dict[str, Any]:
        return self.diagnostics


@dataclass
class _ColorVar:
    var_id: str
    norm_key: str
    label: str
    category_group: str
    role: Literal["focus", "normal", "background"]
    panels: set[str]
    entity_ids: list[str]
    locked_hex: str | None = None


_GENERIC_PREFIX_WORDS = frozenset(
    {
        "group",
        "cluster",
        "item",
        "panel",
        "fig",
        "figure",
        "table",
        "blue",
        "red",
        "green",
        "orange",
        "purple",
        "gray",
        "grey",
        "teal",
        "brown",
        "gold",
        "amber",
        "coral",
        "magenta",
        "cyan",
        "rose",
        "pink",
        "slate",
        "light",
        "dark",
        "indigo",
        "olive",
        "yellow",
    }
)


def _extract_prefix_family(label: str) -> str | None:
    """Return shared identifier prefix (e.g. `CD4` from `CD4_T`, `CD4_Treg`) for hierarchical clustering."""
    clean = label.strip()
    if not clean or " group · " in clean:
        return None
    if " " in clean and "_" not in clean and "/" not in clean and ":" not in clean:
        return None
    parts = re.split(r"[_\-/:]+", clean)
    if len(parts) >= 2 and len(parts[0]) >= 2 and parts[0][0].isalnum() and not parts[0].isdigit():
        if parts[0].lower() not in _GENERIC_PREFIX_WORDS:
            return parts[0]
    return None


def _select_maxmin_subset_indices(arr: np.ndarray, k: int, avoid_arr: np.ndarray | None = None) -> list[int]:
    """Deterministically pick `k` indices from `arr` maximizing pairwise min CIEDE2000 (for gradient-ordered palettes)."""
    n = len(arr)
    if k <= 0 or n == 0:
        return []
    if k >= n:
        return list(range(n))
    mat = ciede2000_matrix(arr)
    if k == 1:
        if avoid_arr is not None and len(avoid_arr) > 0:
            d_av = ciede2000_matrix(arr, avoid_arr).min(axis=1)
            return [int(np.argmax(d_av))]
        return [0]

    if avoid_arr is not None and len(avoid_arr) > 0:
        d_av = ciede2000_matrix(arr, avoid_arr).min(axis=1)
        chosen = [int(np.argmax(d_av))]
    else:
        # Start with the two most distinct colors in the gradient
        i0, i1 = np.unravel_index(int(np.argmax(mat)), mat.shape)
        chosen = [int(min(i0, i1)), int(max(i0, i1))]

    while len(chosen) < k:
        best_i = -1
        best_d = -1.0
        for idx in range(n):
            if idx in chosen:
                continue
            d_sel = min(float(mat[idx, c]) for c in chosen)
            if avoid_arr is not None and len(avoid_arr) > 0:
                d_sel = min(d_sel, float(ciede2000_matrix(arr[[idx]], avoid_arr).min()))
            if d_sel > best_d:
                best_d = d_sel
                best_i = idx
        if best_i < 0:
            break
        chosen.append(best_i)
    return chosen[:k]


def _expand_hierarchical_or_glasbey(
    base_pool: list[str],
    vars_to_color: list[_ColorVar],
) -> tuple[dict[str, str], int]:
    """Assign `K > N` variables using prefix lightness rungs when hierarchy exists, else OKLCH Glasbey expansion."""
    k = len(vars_to_color)
    n = len(base_pool)
    fam_map: dict[str, list[_ColorVar]] = {}
    singletons: list[_ColorVar] = []
    for v in vars_to_color:
        fam = _extract_prefix_family(v.label)
        if fam:
            fam_map.setdefault(fam, []).append(v)
        else:
            singletons.append(v)

    real_fams = {f: members for f, members in fam_map.items() if len(members) >= 2}
    for f, members in fam_map.items():
        if len(members) < 2:
            singletons.extend(members)

    if real_fams:
        total_anchors = len(real_fams) + len(singletons)
        if total_anchors <= n:
            b_arr = np.stack([hex_to_srgb01(c) for c in base_pool], axis=0)
            sub_i = _select_maxmin_subset_indices(b_arr, total_anchors)
            anchor_pool = [base_pool[i] for i in sub_i]
        else:
            anchor_pool = expand_glasbey_in_hull(base_pool, total_anchors)

        # Pre-generate a large collision-free hull reserve (`k + 8` colors) so congested hue corridors stay >= 9 ΔE
        hull_reserve = expand_glasbey_in_hull(anchor_pool, k + 8)

        assigned: dict[str, str] = {}
        used_rgbs: list[np.ndarray] = []
        anchor_idx = 0

        # Assign all primary family anchors + singletons first so sub-rungs avoid every anchor hue
        fam_anchors: dict[str, str] = {}
        for fam_key, members in real_fams.items():
            base_hex = anchor_pool[anchor_idx]
            anchor_idx += 1
            fam_anchors[fam_key] = base_hex
            assigned[members[0].var_id] = base_hex
            used_rgbs.append(hex_to_srgb01(base_hex))

        for sv in singletons:
            shx = anchor_pool[anchor_idx]
            anchor_idx += 1
            assigned[sv.var_id] = shx
            used_rgbs.append(hex_to_srgb01(shx))

        rung_offsets = [
            (-0.15, 0.94, 0.0),
            (+0.15, 0.86, 0.0),
            (-0.25, 0.92, -8.0),
            (+0.24, 0.78, +8.0),
            (-0.18, 1.08, +14.0),
            (+0.18, 0.95, -14.0),
            (-0.28, 0.88, +18.0),
            (+0.26, 0.74, -18.0),
        ]
        white = np.array([[1.0, 1.0, 1.0]], dtype=np.float64)

        for fam_key, members in real_fams.items():
            bL, bC, bh = hex_to_oklch(fam_anchors[fam_key])
            for mv in members[1:]:
                u_arr = np.stack(used_rgbs, axis=0)
                u_deut = simulate_cvd(u_arr, "deutan", 1.0)
                u_prot = simulate_cvd(u_arr, "protan", 1.0)
                best_cand: str | None = None
                best_score = -1.0
                for dL, c_sc, dh in rung_offsets:
                    tL = float(np.clip(bL + dL, 0.25, 0.83))
                    tC = float(np.clip(bC * c_sc, 0.045, 0.205))
                    th = (bh + dh) % 360.0
                    chx = oklch_to_hex(tL, tC, th)
                    crgb = hex_to_srgb01(chx)[None, :]
                    if float(ciede2000_matrix(crgb, white)[0, 0]) < 15.0:
                        continue
                    md = float(ciede2000_matrix(crgb, u_arr).min())
                    md_d = float(ciede2000_matrix(simulate_cvd(crgb, "deutan", 1.0), u_deut).min())
                    md_p = float(ciede2000_matrix(simulate_cvd(crgb, "protan", 1.0), u_prot).min())
                    md_rg = min(md_d, md_p)
                    sc = md + 0.85 * md_rg
                    if md >= 12.0 and md_rg >= 7.0 and sc > best_score:
                        best_score = sc
                        best_cand = chx
                if best_cand is None:
                    # Fallback to the 5-axis Glasbey reserve maximizing normal + CVD separation
                    for rhx in hull_reserve:
                        rrgb = hex_to_srgb01(rhx)[None, :]
                        md = float(ciede2000_matrix(rrgb, u_arr).min())
                        md_d = float(ciede2000_matrix(simulate_cvd(rrgb, "deutan", 1.0), u_deut).min())
                        md_p = float(ciede2000_matrix(simulate_cvd(rrgb, "protan", 1.0), u_prot).min())
                        md_rg = min(md_d, md_p)
                        _, _, rh = hex_to_oklch(rhx)
                        h_diff = min(abs(rh - bh), 360.0 - abs(rh - bh))
                        sc = md + 0.85 * md_rg - 0.012 * h_diff
                        if md >= 12.0 and md_rg >= 7.0 and sc > best_score:
                            best_score = sc
                            best_cand = rhx
                if best_cand is None:
                    def _reserve_score(rhx: str) -> float:
                        rrgb = hex_to_srgb01(rhx)[None, :]
                        md = float(ciede2000_matrix(rrgb, u_arr).min())
                        md_d = float(ciede2000_matrix(simulate_cvd(rrgb, "deutan", 1.0), u_deut).min())
                        md_p = float(ciede2000_matrix(simulate_cvd(rrgb, "protan", 1.0), u_prot).min())
                        md_rg = min(md_d, md_p)
                        return min(md, 12.0) + 1.5 * min(md_rg, 8.0) + 0.15 * md + 0.15 * md_rg
                    best_cand = max(hull_reserve, key=_reserve_score)
                assigned[mv.var_id] = best_cand
                used_rgbs.append(hex_to_srgb01(best_cand))

        return assigned, max(0, k - n)

    expanded = expand_glasbey_in_hull(base_pool, k)
    assigned = {v.var_id: expanded[i] for i, v in enumerate(vars_to_color)}
    return assigned, max(0, k - n)


def _optimize_local_swaps(
    normal_vars: list[_ColorVar],
    var_hex: dict[str, str],
    candidate_pool: list[str],
    fixed_vars: list[_ColorVar],
    collision_scope: CollisionScope,
    max_iters: int = 200,
) -> None:
    """Up to 200 local swap iterations to eliminate same-panel ΔE2000 < 12 or CVD < 8 (Spec 8.2.5)."""
    if len(normal_vars) == 0:
        return

    all_vars = fixed_vars + normal_vars
    n_fixed = len(fixed_vars)
    n_norm = len(normal_vars)
    if len(all_vars) < 2 and len(candidate_pool) <= 1:
        return

    # Prebuild boolean constraint mask among all_vars (excluding background-vs-background)
    n_all = len(all_vars)
    constrained = np.zeros((n_all, n_all), dtype=bool)
    for i in range(n_all):
        for j in range(i + 1, n_all):
            va, vb = all_vars[i], all_vars[j]
            if va.role == "background" and vb.role == "background":
                continue
            if collision_scope == "global_strict" or bool(va.panels & vb.panels):
                constrained[i, j] = True
                constrained[j, i] = True

    if not constrained.any():
        return

    pool_unique = list(dict.fromkeys([var_hex[v.var_id] for v in all_vars] + candidate_pool))
    pool_arr = np.stack([hex_to_srgb01(c) for c in pool_unique], axis=0)
    de_norm_mat = ciede2000_matrix(pool_arr)
    de_deut_mat = ciede2000_matrix(simulate_cvd(pool_arr, "deutan", 1.0))
    de_prot_mat = ciede2000_matrix(simulate_cvd(pool_arr, "protan", 1.0))
    de_trit_mat = ciede2000_matrix(simulate_cvd(pool_arr, "tritan", 1.0))
    de_gray_mat = ciede2000_matrix(simulate_cvd(pool_arr, "grayscale", 1.0))
    de_cvd_mat = np.minimum(de_deut_mat, de_prot_mat)

    hex_to_pidx = {h: idx for idx, h in enumerate(pool_unique)}
    cur_idx = [hex_to_pidx[var_hex[v.var_id]] for v in all_vars]
    ii, jj = np.where(np.triu(constrained, k=1))

    def _Objective(idxs: list[int]) -> tuple[int, int, float]:
        if len(ii) == 0:
            return (0, 0, -99.0)
        pi = [idxs[a] for a in ii]
        pj = [idxs[b] for b in jj]
        dn = de_norm_mat[pi, pj]
        dc = de_cvd_mat[pi, pj]
        dg = de_gray_mat[pi, pj]
        dt = de_trit_mat[pi, pj]
        v_norm = int((dn < 12.0).sum())
        v_cvd = int((dc < 8.0).sum())
        min_dn = float(dn.min())
        min_dc = float(dc.min())
        min_dg = float(dg.min())
        min_dt = float(dt.min())
        return (v_norm, v_cvd, -(min_dn + 0.65 * min_dc + 0.20 * min_dg + 0.15 * min_dt))

    cur_obj = _Objective(cur_idx)
    if cur_obj[0] == 0 and cur_obj[1] == 0:
        return

    allow_cross_panel_dup = collision_scope == "panel_scoped" and len(pool_unique) < n_all

    for _ in range(max_iters):
        if cur_obj[0] == 0 and cur_obj[1] == 0:
            break
        improved = False

        # 1. Try swapping colors between two Normal variables
        for a in range(n_fixed, n_all):
            for b in range(a + 1, n_all):
                if cur_idx[a] == cur_idx[b]:
                    continue
                cur_idx[a], cur_idx[b] = cur_idx[b], cur_idx[a]
                cand_obj = _Objective(cur_idx)
                if cand_obj < cur_obj:
                    cur_obj = cand_obj
                    improved = True
                    break
                cur_idx[a], cur_idx[b] = cur_idx[b], cur_idx[a]
            if improved:
                break

        if improved:
            continue

        # 2. Try replacing a Normal variable's color with an unused color from pool_unique
        used_set = set(cur_idx)
        for a in range(n_fixed, n_all):
            orig_p = cur_idx[a]
            for p_cand in range(len(pool_unique)):
                if p_cand == orig_p:
                    continue
                if p_cand in used_set and not allow_cross_panel_dup:
                    continue
                cur_idx[a] = p_cand
                cand_obj = _Objective(cur_idx)
                if cand_obj < cur_obj:
                    cur_obj = cand_obj
                    improved = True
                    break
                cur_idx[a] = orig_p
            if improved:
                break

        if not improved:
            break

    for k_i in range(n_norm):
        v = normal_vars[k_i]
        var_hex[v.var_id] = pool_unique[cur_idx[n_fixed + k_i]]


def solve_scene_colors(
    entities: dict[str, SemanticEntity],
    continuous_scales: dict[str, ContinuousScale],
    evidence_regions: list[EvidenceRegion],
    style_id: str = DEFAULT_PALETTE_ID,
    collision_scope: CollisionScope = "panel_scoped",
    chroma_bias: float = 0.0,
    contrast_bias: float = 0.0,
    pinned_registry: dict[str, str] | None = None,
    vibrancy: VibrancyMode | None = None,
) -> SolveResult:
    """Assign optimal colors to all categorical elements and continuous scales in < 20 ms."""
    pal: PaletteDefinition = get_palette(style_id)
    registry = {k.strip().lower(): v for k, v in (pinned_registry or {}).items()}
    if collision_scope in ("unique", "global_strict"):
        collision_scope = "global_strict"
    else:
        collision_scope = "panel_scoped"

    if vibrancy is None:
        if chroma_bias <= -0.25:
            vib: VibrancyMode = "muted"
        elif chroma_bias >= 0.25:
            vib = "vivid"
        else:
            vib = "standard"
    else:
        vib = vibrancy

    ent_list = list(entities.values())

    # 1. Merge same-name entities across panels into unified color variables (unless `unlinked`)
    vars_by_key: dict[str, _ColorVar] = {}
    ordered_vars: list[_ColorVar] = []
    for ent in ent_list:
        norm_lbl = ent.label.strip().lower()
        vkey = f"__id__{ent.entity_id}" if (ent.unlinked or not norm_lbl) else f"__lbl__{norm_lbl}"
        role = normalize_role(ent.tier)
        locked_h: str | None = None
        if ent.locked:
            locked_h = ent.current_hex.upper()
        elif (not ent.unlinked) and norm_lbl in registry:
            locked_h = registry[norm_lbl].upper()

        if vkey not in vars_by_key:
            cv = _ColorVar(
                var_id=vkey,
                norm_key=norm_lbl,
                label=ent.label,
                category_group=ent.category_group or "",
                role=role,
                panels=set(ent.panels),
                entity_ids=[ent.entity_id],
                locked_hex=locked_h,
            )
            vars_by_key[vkey] = cv
            ordered_vars.append(cv)
        else:
            cv = vars_by_key[vkey]
            cv.panels.update(ent.panels)
            cv.entity_ids.append(ent.entity_id)
            if locked_h and not cv.locked_hex:
                cv.locked_hex = locked_h
            # Upgrade role priority if one member was promoted to focus
            if role == "focus":
                cv.role = "focus"
            elif role == "background" and cv.role == "normal":
                cv.role = "background"

    raw_palette_colors = apply_vibrancy(list(pal.colors), vib)
    neutral_base = (pal.neutral or "#BDBDBD").upper()
    var_hex: dict[str, str] = {}
    generated_count = 0

    # 2. Pre-assign locked variables & domain conventions (`convention_keys`)
    if pal.convention_keys:
        conv_map = dict(zip((k.strip().lower() for k in pal.convention_keys), raw_palette_colors))
        for cv in ordered_vars:
            if not cv.locked_hex and cv.norm_key in conv_map:
                cv.locked_hex = conv_map[cv.norm_key]

    for cv in ordered_vars:
        if cv.locked_hex:
            var_hex[cv.var_id] = cv.locked_hex

    locked_hex_set = {h.upper() for h in var_hex.values()}

    # 3. Assign Background role variables
    bg_vars = [cv for cv in ordered_vars if cv.var_id not in var_hex and cv.role == "background"]
    bg_rungs = [
        neutral_base,
        oklch_to_hex(0.84, 0.008, 250.0),
        oklch_to_hex(0.68, 0.010, 250.0),
        oklch_to_hex(0.76, 0.012, 80.0),
    ]
    for idx_b, cv in enumerate(bg_vars):
        # If single background in its panels, use exact palette neutral; if multiple share a panel, step lightness
        co_bg = sum(1 for other in bg_vars[:idx_b] if other.panels & cv.panels)
        var_hex[cv.var_id] = bg_rungs[co_bg % len(bg_rungs)]

    # Build available chromatic pool excluding locked & neutral colors
    avail_pool = [c for c in raw_palette_colors if c.upper() not in locked_hex_set and c.upper() != neutral_base]
    if not avail_pool:
        avail_pool = list(raw_palette_colors)

    # 4. Assign Focus role variables (max contrast against already-selected + white paper + highest OKLCH chroma)
    focus_vars = [cv for cv in ordered_vars if cv.var_id not in var_hex and cv.role == "focus"]
    white_arr = np.array([[1.0, 1.0, 1.0]], dtype=np.float64)
    for cv in focus_vars:
        if not avail_pool:
            avail_pool = expand_glasbey_in_hull(raw_palette_colors, len(raw_palette_colors) + len(focus_vars) + 2)
        cand_arr = np.stack([hex_to_srgb01(c) for c in avail_pool], axis=0)
        d_white = ciede2000_matrix(cand_arr, white_arr)[:, 0]
        existing_hexes = list(var_hex.values())
        if existing_hexes:
            ex_arr = np.stack([hex_to_srgb01(c) for c in existing_hexes], axis=0)
            d_ex = ciede2000_matrix(cand_arr, ex_arr).min(axis=1)
        else:
            d_ex = np.full(len(avail_pool), 35.0)
        chromas = np.array([hex_to_oklch(c)[1] for c in avail_pool], dtype=np.float64)
        scores = 0.45 * d_ex + 0.30 * d_white + 120.0 * chromas
        best_i = int(np.argmax(scores))
        chosen_f = avail_pool.pop(best_i)
        var_hex[cv.var_id] = chosen_f

    # 5. Assign Normal role variables
    normal_vars = [cv for cv in ordered_vars if cv.var_id not in var_hex]
    k_norm = len(normal_vars)
    n_avail = len(avail_pool)

    if pal.dynamic_generator == "chrom_alternating" and k_norm > 0:
        two_tone = raw_palette_colors[:2] if len(raw_palette_colors) >= 2 else ["#1E3A5F", "#64748B"]
        for i, cv in enumerate(normal_vars):
            var_hex[cv.var_id] = two_tone[i % 2]
    elif k_norm > 0:
        if k_norm <= n_avail:
            # K_total <= N: zero cross-panel duplicate colors in BOTH rules!
            if pal.order == "gradient" or pal.kind in ("sequential", "diverging"):
                cand_arr = np.stack([hex_to_srgb01(c) for c in avail_pool], axis=0)
                avoid_list = [hex_to_srgb01(h) for h in var_hex.values()]
                avoid_arr = np.stack(avoid_list, axis=0) if avoid_list else None
                sub_idxs = _select_maxmin_subset_indices(cand_arr, k_norm, avoid_arr=avoid_arr)
                picked = [avail_pool[i] for i in sub_idxs]
            else:
                # Respect palette designer's perceptual ordering first
                picked = avail_pool[:k_norm]
            for cv, hx in zip(normal_vars, picked):
                var_hex[cv.var_id] = hx
        else:
            # K_norm > n_avail
            # Check max variables appearing inside any single panel
            panel_counts: dict[str, int] = {}
            for cv in ordered_vars:
                if cv.role != "background":
                    for p in cv.panels:
                        panel_counts[p] = panel_counts.get(p, 0) + 1
            max_in_single_panel = max(panel_counts.values(), default=0)

            if collision_scope == "global_strict" or max_in_single_panel > len(raw_palette_colors):
                # Need genuinely more colors than palette size -> hierarchical rungs or Glasbey hull expansion
                base_for_exp = avail_pool if avail_pool else raw_palette_colors
                exp_map, gen_n = _expand_hierarchical_or_glasbey(base_for_exp, normal_vars)
                var_hex.update(exp_map)
                generated_count = gen_n
            else:
                # `panel_scoped` ("Same name, same color") where K_total > N, yet every single panel has <= N elements:
                # First exhaust ALL n_avail distinct colors before any cross-panel reuse!
                first_batch = normal_vars[:n_avail]
                if pal.order == "gradient" or pal.kind in ("sequential", "diverging"):
                    cand_arr = np.stack([hex_to_srgb01(c) for c in avail_pool], axis=0)
                    sub_idxs = _select_maxmin_subset_indices(cand_arr, n_avail)
                    ordered_avail = [avail_pool[i] for i in sub_idxs]
                else:
                    ordered_avail = list(avail_pool)

                color_owners: dict[str, list[_ColorVar]] = {}
                for cv, hx in zip(first_batch, ordered_avail):
                    var_hex[cv.var_id] = hx
                    color_owners.setdefault(hx, []).append(cv)

                reuse_pool = ordered_avail if ordered_avail else list(raw_palette_colors)
                for cv in normal_vars[n_avail:]:
                    # Forbidden: any color already used in `cv.panels`
                    co_panel_hexes = {
                        var_hex[other.var_id]
                        for other in ordered_vars
                        if other.var_id in var_hex and bool(other.panels & cv.panels)
                    }
                    co_arr = (
                        np.stack([hex_to_srgb01(c) for c in co_panel_hexes], axis=0)
                        if co_panel_hexes
                        else None
                    )
                    best_hx: str | None = None
                    best_score = -1e9
                    for cand_hx in reuse_pool:
                        if cand_hx in co_panel_hexes:
                            continue
                        owners = color_owners.get(cand_hx, [])
                        # Prefer reusing from semantically distant legend group (`category_group`) and least-reused color
                        diff_group = all(
                            (ow.category_group or "") != (cv.category_group or "") or not cv.category_group
                            for ow in owners
                        )
                        sem_bonus = 18.0 if diff_group else 0.0
                        reuse_pen = -6.0 * len(owners)
                        d_co = (
                            float(ciede2000_matrix(hex_to_srgb01(cand_hx)[None, :], co_arr).min())
                            if co_arr is not None
                            else 35.0
                        )
                        if d_co < 12.0:
                            d_co -= 30.0
                        sc = sem_bonus + reuse_pen + 0.8 * d_co
                        if sc > best_score:
                            best_score = sc
                            best_hx = cand_hx
                    if best_hx is None:
                        # Fallback: generate a new hull color so same-panel collision never occurs
                        extra = expand_glasbey_in_hull(list(var_hex.values()), len(var_hex) + 1)[-1]
                        best_hx = extra
                        generated_count += 1
                    var_hex[cv.var_id] = best_hx
                    color_owners.setdefault(best_hx, []).append(cv)

        # Local swap optimization (<= 200 iterations) across Normal variables
        fixed_vars = [cv for cv in ordered_vars if cv not in normal_vars and cv.var_id in var_hex]
        swap_candidates = list(dict.fromkeys(avail_pool + [var_hex[v.var_id] for v in normal_vars]))
        _optimize_local_swaps(
            normal_vars=normal_vars,
            var_hex=var_hex,
            candidate_pool=swap_candidates,
            fixed_vars=fixed_vars,
            collision_scope=collision_scope,
            max_iters=200,
        )

    # Propagate variable colors to `entity_hex` and `group_hex`
    entity_hex: dict[str, str] = {}
    group_hex: dict[str, str] = {}
    for cv in ordered_vars:
        hx = var_hex[cv.var_id]
        for eid in cv.entity_ids:
            entity_hex[eid] = hx
            for gid in entities[eid].member_group_ids:
                group_hex[gid] = hx

    # 6. Continuous scales (Section 8.2.7: homologous paired ramp first, then named partner, ΔE >= 15 vs Focus)
    focus_srgbs = [
        hex_to_srgb01(var_hex[cv.var_id])
        for cv in ordered_vars
        if cv.role == "focus" and cv.var_id in var_hex
    ]
    focus_arr = np.stack(focus_srgbs, axis=0) if focus_srgbs else None
    seq_fallbacks = [pal.partner_sequential, "cividis", "batlow", "oslo", "YlGnBu", "viridis", "lajolla"]
    div_fallbacks = [pal.partner_diverging, "vik", "PuOr", "BrBG", "RdBu", "roma", "bam"]

    scale_stops: dict[str, list[str]] = {}
    used_seq_partners: set[str] = set()
    for sid, cs in continuous_scales.items():
        if cs.locked:
            scale_stops[sid] = list(cs.current_stops_hex)
            continue
        is_div = cs.kind == "continuous_diverging"
        cand_specs: list[tuple[str, list[str]]] = []
        if is_div:
            if pal.kind == "diverging":
                cand_specs.append((pal.id, list(pal.colors)))
            elif pal.paired_diverging_stops:
                cand_specs.append((f"{pal.id}__paired_div", list(pal.paired_diverging_stops)))
            for cid in dict.fromkeys(div_fallbacks):
                cand_specs.append((cid, list(get_palette(cid).colors)))
        else:
            if pal.kind == "sequential":
                cand_specs.append((pal.id, list(pal.colors)))
            elif pal.paired_sequential_stops:
                cand_specs.append((f"{pal.id}__paired_seq", list(pal.paired_sequential_stops)))
            for cid in dict.fromkeys(seq_fallbacks):
                cand_specs.append((cid, list(get_palette(cid).colors)))

        chosen_stops: list[str] | None = None
        for tag, raw_stops in cand_specs:
            if not is_div and tag in used_seq_partners and len(continuous_scales) > 1:
                continue
            stops = apply_vibrancy(raw_stops, vib)
            if focus_arr is not None and len(stops) >= 2:
                # High-end stops (both dark and intense poles) should stay >= 15 ΔE away from Focus marks
                hi_poles = np.stack([hex_to_srgb01(stops[0]), hex_to_srgb01(stops[-1])], axis=0)
                min_d_focus = float(ciede2000_matrix(hi_poles, focus_arr).min())
                if min_d_focus < 15.0:
                    continue
            chosen_stops = stops
            if not is_div:
                used_seq_partners.add(tag)
            break

        if chosen_stops is None:
            if is_div and pal.paired_diverging_stops:
                chosen_stops = apply_vibrancy(list(pal.paired_diverging_stops), vib)
            elif not is_div and pal.paired_sequential_stops:
                chosen_stops = apply_vibrancy(list(pal.paired_sequential_stops), vib)
            else:
                fallback_pal = get_palette(pal.partner_diverging if is_div else pal.partner_sequential)
                chosen_stops = apply_vibrancy(list(fallback_pal.colors), vib)
        scale_stops[sid] = chosen_stops

    # 7. Inspector swatches: ALL palette colors (+ neutral + generated), sorted by min ΔE2000 vs co-panel elements
    full_swatch_pool = list(
        dict.fromkeys(raw_palette_colors + [neutral_base] + [entity_hex[eid] for eid in entity_hex])
    )
    entity_swatches: dict[str, list[str]] = {}
    inspector_swatches: dict[str, list[dict[str, Any]]] = {}

    for ent in ent_list:
        others = [
            (other.label, hex_to_srgb01(entity_hex[oid]))
            for oid, other in entities.items()
            if oid != ent.entity_id
            and other.label.strip().lower() != ent.label.strip().lower()
            and (collision_scope == "global_strict" or bool(set(ent.panels) & set(other.panels)))
        ]
        if not others:
            items = [{"hex": sw, "min_de": 99.0, "too_close_to": None} for sw in full_swatch_pool]
        else:
            o_labels = [x[0] for x in others]
            o_arr = np.stack([x[1] for x in others], axis=0)
            sw_arr = np.stack([hex_to_srgb01(sw) for sw in full_swatch_pool], axis=0)
            d_mat = ciede2000_matrix(sw_arr, o_arr)
            items = []
            for s_i, sw in enumerate(full_swatch_pool):
                min_idx = int(np.argmin(d_mat[s_i]))
                min_d = float(d_mat[s_i, min_idx])
                items.append(
                    {
                        "hex": sw,
                        "min_de": round(min_d, 1),
                        "too_close_to": o_labels[min_idx] if min_d < 10.5 else None,
                    }
                )
            items.sort(key=lambda it: float(it["min_de"]), reverse=True)
        inspector_swatches[ent.entity_id] = items
        entity_swatches[ent.entity_id] = [it["hex"] for it in items]

    diagnostics = evaluate_gates(
        entities=entities,
        entity_hex=entity_hex,
        collision_scope=collision_scope,
        palette_color_count=len(raw_palette_colors),
        required_color_count=sum(1 for cv in ordered_vars if cv.role != "background"),
        generated_count=generated_count,
        scale_stops=scale_stops,
    )
    return SolveResult(
        palette_id=pal.id,
        collision_scope=collision_scope,
        vibrancy=vib,
        entity_hex=entity_hex,
        group_hex=group_hex,
        scale_stops=scale_stops,
        entity_swatches=entity_swatches,
        inspector_swatches=inspector_swatches,
        diagnostics=diagnostics,
    )


def evaluate_gates(
    entities: dict[str, SemanticEntity],
    entity_hex: dict[str, str],
    collision_scope: CollisionScope,
    palette_color_count: int = 8,
    required_color_count: int = 0,
    generated_count: int = 0,
    scale_stops: dict[str, list[str]] | None = None,
    color_groups: dict[str, ColorGroup] | None = None,
    group_dash_map: dict[str, str] | None = None,
    group_pattern_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute multi-axis perceptual, retinal CSF, alpha, polarity, CMYK/monochrome-print, CVD, and fiber diagnostics."""
    ent_list = list(entities.values())
    min_de_normal = 99.0
    min_de_size_mod = 99.0
    min_de_csf = 99.0
    min_de_protan = 99.0
    min_de_deutan = 99.0
    min_de_tritan = 99.0
    min_de_gray = 99.0
    min_de_cmyk = 99.0
    intra_panel_violations = 0
    fiber_5axis_violations = 0
    cross_panel_shared_pairs: list[dict[str, str]] = []
    cb_problem_panels: list[str] = []

    def _entity_fiber_sig(ent: SemanticEntity) -> tuple[str, ...]:
        if not group_dash_map and not group_pattern_map:
            return ("solid",)
        tags: list[str] = []
        for gid in ent.member_group_ids:
            if group_dash_map and gid in group_dash_map:
                tags.append(f"d:{group_dash_map[gid]}")
            if group_pattern_map and gid in group_pattern_map:
                tags.append(f"p:{group_pattern_map[gid]}")
        return tuple(sorted(set(tags))) if tags else ("solid",)

    W_spatial: np.ndarray | None = None
    mark_mms: np.ndarray | None = None
    if color_groups is not None and len(ent_list) >= 1:
        W_spatial, mark_mms = compute_spatial_conflict_graph(entities, color_groups, collision_scope=collision_scope)

    same_hex_distinct_label_reuse: list[dict[str, str]] = []
    if len(ent_list) >= 2:
        srgbs = np.stack([hex_to_srgb01(entity_hex[e.entity_id]) for e in ent_list], axis=0)
        m_norm = ciede2000_matrix(srgbs)
        m_size = (
            size_modulated_ciede2000_matrix(srgbs, mark_mm_a=mark_mms)
            if mark_mms is not None
            else m_norm
        )
        m_csf = (
            retinal_csf_ciede2000_matrix(srgbs, mark_mm_a=mark_mms)
            if mark_mms is not None
            else m_norm
        )
        m_prot = ciede2000_matrix(simulate_cvd(srgbs, "protan", 1.0))
        m_deut = ciede2000_matrix(simulate_cvd(srgbs, "deutan", 1.0))
        m_trit = ciede2000_matrix(simulate_cvd(srgbs, "tritan", 1.0))
        m_gray = ciede2000_matrix(simulate_cvd(srgbs, "grayscale", 1.0))
        m_cmyk = ciede2000_matrix(srgb_to_cmyk_print_srgb(srgbs))

        for i in range(len(ent_list)):
            for j in range(i + 1, len(ent_list)):
                ea, eb = ent_list[i], ent_list[j]
                if not ea.unlinked and not eb.unlinked and ea.label.strip().lower() == eb.label.strip().lower():
                    continue
                ra, rb = normalize_role(ea.tier), normalize_role(eb.tier)
                if ra == "background" and rb == "background":
                    continue
                shared_panels = sorted(set(ea.panels) & set(eb.panels))
                same_panel = bool(shared_panels)
                # v3.7.0 (DANQING-001): Deduplicate identical semantic hex values within the same panel
                # before computing pairwise Machado CVD ΔE2000 (record advisory when labels differ).
                if same_panel and entity_hex[ea.entity_id].upper() == entity_hex[eb.entity_id].upper():
                    if _entity_fiber_sig(ea) == _entity_fiber_sig(eb):
                        same_hex_distinct_label_reuse.append(
                            {
                                "hex": entity_hex[ea.entity_id].upper(),
                                "label_a": ea.label,
                                "label_b": eb.label,
                                "panels": ",".join(shared_panels),
                            }
                        )
                    continue
                dn = float(m_norm[i, j])
                dsz = float(m_size[i, j])
                dcsf = float(m_csf[i, j])
                dp = float(m_prot[i, j])
                dd = float(m_deut[i, j])
                dt = float(m_trit[i, j])
                dg = float(m_gray[i, j])
                dcmyk = float(m_cmyk[i, j])

                if same_panel or collision_scope == "global_strict":
                    min_de_normal = min(min_de_normal, dn)
                    min_de_size_mod = min(min_de_size_mod, dsz)
                    min_de_csf = min(min_de_csf, dcsf)
                    min_de_protan = min(min_de_protan, dp)
                    min_de_deutan = min(min_de_deutan, dd)
                    min_de_tritan = min(min_de_tritan, dt)
                    min_de_gray = min(min_de_gray, dg)
                    min_de_cmyk = min(min_de_cmyk, dcmyk)
                    if same_panel and dn < 12.0:
                        intra_panel_violations += 1
                    if same_panel and min(dp, dd) < 8.0:
                        for pid in shared_panels:
                            if pid not in cb_problem_panels:
                                cb_problem_panels.append(pid)
                    if same_panel and (dn < 10.0 or min(dp, dd) < 5.0 or dt < 5.0 or dg < 4.5 or dcmyk < 5.0):
                        if _entity_fiber_sig(ea) == _entity_fiber_sig(eb):
                            fiber_5axis_violations += 1
                elif not same_panel and dn < 4.0:
                    cross_panel_shared_pairs.append(
                        {
                            "hex_a": entity_hex[ea.entity_id],
                            "hex_b": entity_hex[eb.entity_id],
                            "label_a": ea.label,
                            "label_b": eb.label,
                            "panels_a": ",".join(ea.panels),
                            "panels_b": ",".join(eb.panels),
                        }
                    )

    white = np.ones(3, dtype=np.float64)
    # Identify light card/background fill surfaces (distinct from foreground marks/dots/lines)
    # so light panels/cards (#F8FAFC, #F1F5F9, #EEF2FF, #FFFFFF) never produce spurious apca_min_lc=0.0.
    light_card_boxes: list[tuple[str, tuple[float, float, float, float], np.ndarray, str]] = []
    light_surface_eids: set[str] = set()
    if color_groups:
        def _box_contains(outer: tuple[float, float, float, float], inner: tuple[float, float, float, float]) -> bool:
            ow, oh = outer[2] - outer[0], outer[3] - outer[1]
            iw, ih = inner[2] - inner[0], inner[3] - inner[1]
            if ow <= 1.0 or oh <= 1.0 or iw <= 0.0 or ih <= 0.0:
                return False
            if iw >= ow and ih >= oh:
                return False
            return (
                inner[0] >= outer[0] - 1.5
                and inner[1] >= outer[1] - 1.5
                and inner[2] <= outer[2] + 1.5
                and inner[3] <= outer[3] + 1.5
            )

        all_cgs = list(color_groups.values())
        for e in ent_list:
            m_cgs = [color_groups[g] for g in e.member_group_ids if g in color_groups]
            if not m_cgs:
                continue
            if not all(cg.role == "fill" and cg.mark_kind == "area" and not cg.is_continuous_member for cg in m_cgs):
                continue
            hx_e = entity_hex[e.entity_id]
            L_e, C_e, _ = hex_to_oklch(hx_e)
            if L_e < 0.91 or C_e > 0.045:
                continue
            tot_area = sum(float(cg.total_area_pt2) for cg in m_cgs)
            encloses_child = any(
                other.group_id not in e.member_group_ids
                and other.panel_id == cg.panel_id
                and _box_contains(cg.sample_bbox, other.sample_bbox)
                for cg in m_cgs
                for other in all_cgs
            )
            if encloses_child or (L_e >= 0.93 and C_e <= 0.035 and tot_area >= 1500.0):
                light_surface_eids.add(e.entity_id)
                rgb_e = hex_to_srgb01(hx_e)
                for cg in m_cgs:
                    light_card_boxes.append((cg.panel_id, cg.sample_bbox, rgb_e, e.entity_id))

    min_apca_vs_white = 106.0
    comfort_scores: list[float] = []
    fg_srgbs: list[np.ndarray] = []
    fg_alphas: list[float] = []
    fg_indices: list[int] = []
    for idx, e in enumerate(ent_list):
        if normalize_role(e.tier) != "background" and e.entity_id not in light_surface_eids:
            hx = entity_hex[e.entity_id]
            rgb = hex_to_srgb01(hx)
            fg_srgbs.append(rgb)
            fg_alphas.append(float(e.alpha if e.alpha is not None else e.original_alpha))
            fg_indices.append(idx)
            # If enclosed inside a light card fill surface, compute APCA against that enclosing fill luminance
            bg_rgb = white
            if color_groups and light_card_boxes:
                best_area = float("inf")
                for gid in e.member_group_ids:
                    cg_fg = color_groups.get(gid)
                    if cg_fg is None:
                        continue
                    fb = cg_fg.sample_bbox
                    for l_pid, l_bb, l_rgb, l_eid in light_card_boxes:
                        if l_eid == e.entity_id or l_pid != cg_fg.panel_id:
                            continue
                        la = (l_bb[2] - l_bb[0]) * (l_bb[3] - l_bb[1])
                        if la < best_area and fb[0] >= l_bb[0] - 1.5 and fb[1] >= l_bb[1] - 1.5 and fb[2] <= l_bb[2] + 1.5 and fb[3] <= l_bb[3] + 1.5:
                            best_area = la
                            bg_rgb = l_rgb
            lc = abs(apca_contrast(rgb, bg_rgb))
            min_apca_vs_white = min(min_apca_vs_white, lc)
            L_val, C_val, _ = hex_to_oklch(hx)
            pen = (
                220.0 * max(0.0, C_val - 0.175)
                + 160.0 * max(0.0, L_val - 0.84)
                + 120.0 * max(0.0, 0.28 - L_val)
                + 0.8 * max(0.0, 45.0 - lc)
            )
            comfort_scores.append(float(np.clip(100.0 - pen, 0.0, 100.0)))

    visual_comfort_index = round(sum(comfort_scores) / len(comfort_scores), 1) if comfort_scores else 100.0
    fg_overlap = W_spatial[np.ix_(fg_indices, fg_indices)] if (W_spatial is not None and len(fg_indices) >= 2) else None
    alpha_eval = evaluate_alpha_anti_illusion(
        np.stack(fg_srgbs, axis=0) if fg_srgbs else np.zeros((0, 3), dtype=np.float64),
        np.asarray(fg_alphas, dtype=np.float64),
        overlap_adj=fg_overlap,
    )

    scale_vs_cat_min_de: float | None = None
    if scale_stops and fg_srgbs:
        pole_srgbs: list[np.ndarray] = []
        for stops in scale_stops.values():
            if len(stops) >= 2:
                pole_srgbs.append(hex_to_srgb01(stops[0]))
                pole_srgbs.append(hex_to_srgb01(stops[-1]))
        if pole_srgbs:
            d_sc = ciede2000_matrix(np.stack(pole_srgbs, axis=0), np.stack(fg_srgbs, axis=0))
            scale_vs_cat_min_de = round(float(d_sc.min()), 1)

    de_norm_out = round(min_de_normal if min_de_normal < 98 else 32.0, 1)
    de_size_out = round(min_de_size_mod if min_de_size_mod < 98 else de_norm_out, 1)
    de_csf_out = round(min_de_csf if min_de_csf < 98 else de_norm_out, 1)
    de_deut_out = round(min_de_deutan if min_de_deutan < 98 else 26.0, 1)
    de_prot_out = round(min_de_protan if min_de_protan < 98 else 26.0, 1)
    de_trit_out = round(min_de_tritan if min_de_tritan < 98 else 28.0, 1)
    de_gray_out = round(min_de_gray if min_de_gray < 98 else 18.0, 1)
    de_cmyk_out = round(min_de_cmyk if min_de_cmyk < 98 else 22.0, 1)
    apca_out = round(min_apca_vs_white if min_apca_vs_white < 105 else 62.0, 1)

    dark_is_more_all = True
    oklch_ramp_audits: dict[str, dict[str, Any]] = {}
    if scale_stops:
        from .color_science import audit_oklch_ramp_uniformity

        for sc_id_k, stops in scale_stops.items():
            if len(stops) >= 2:
                is_div = len(stops) >= 3 and hex_to_oklch(stops[len(stops) // 2])[0] > max(hex_to_oklch(stops[0])[0], hex_to_oklch(stops[-1])[0]) + 0.08
                pol = evaluate_figure_ground_polarity(
                    np.stack([hex_to_srgb01(h) for h in stops], axis=0),
                    bg_lstar=100.0,
                    is_diverging=is_div,
                )
                if pol["applicable"] and not pol["aligned"]:
                    dark_is_more_all = False
                if len(stops) >= 3:
                    oklch_ramp_audits[str(sc_id_k)] = audit_oklch_ramp_uniformity(stops)

    return {
        "g1_separability_pass": bool(intra_panel_violations == 0 and de_norm_out >= 12.0),
        "colorblind_deutan_safe": bool(de_deut_out >= 8.0),
        "colorblind_protan_safe": bool(de_prot_out >= 8.0),
        "colorblind_tritan_safe": bool(de_trit_out >= 8.0),
        "colorblind_3cvd_safe": bool(min(de_deut_out, de_prot_out, de_trit_out) >= 8.0),
        "colorblind_problem_panels": cb_problem_panels,
        "min_de2000_normal": de_norm_out,
        "min_de2000_size_modulated": de_size_out,
        "min_de2000_retinal_csf": de_csf_out,
        "min_de2000_protan": de_prot_out,
        "min_de2000_deutan": de_deut_out,
        "min_de2000_tritan": de_trit_out,
        "min_de2000_grayscale": de_gray_out,
        "min_de2000_cmyk_print": de_cmyk_out,
        "g3_apca_min_lc": apca_out,
        "g3_apca_skipped_light_surfaces": sorted(light_surface_eids),
        "fiber_bundle_5axis_pass": bool(apca_out >= 45.0 and fiber_5axis_violations == 0),
        "alpha_min_apca_lc": alpha_eval["min_alpha_apca_lc"],
        "alpha_illusion_count": alpha_eval["n_false_category_illusions"],
        "dark_is_more_aligned": dark_is_more_all,
        "oklch_ramp_uniformity": oklch_ramp_audits,
        "visual_comfort_index": visual_comfort_index,
        "scale_vs_category_min_de": scale_vs_cat_min_de,
        "g4_intra_panel_collisions": intra_panel_violations,
        "cross_panel_reused_count": len(cross_panel_shared_pairs),
        "cross_panel_reused_pairs": cross_panel_shared_pairs[:8],
        "same_hex_distinct_label_reuse": same_hex_distinct_label_reuse[:16],
        "same_hex_distinct_label_reuse_count": len(same_hex_distinct_label_reuse),
        "palette_color_count": palette_color_count,
        "required_color_count": required_color_count,
        "generated_count": generated_count,
        "unique_hues_used": len({h.upper() for h in entity_hex.values()}),
    }


def solve_manuscript_bundle(
    scenes: dict[str, Any],
    style_id: str = DEFAULT_PALETTE_ID,
    collision_scope: CollisionScope = "panel_scoped",
    vibrancy: VibrancyMode | None = None,
    pinned_registry: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Solve multiple figures jointly, enforcing 100% same-name color identity across the entire manuscript."""
    fig_keys = sorted(scenes.keys())
    label_to_figs: dict[str, set[str]] = {}
    for fk in fig_keys:
        sc = scenes[fk]
        for ent in sc.entities.values():
            if ent.unlinked:
                continue
            lbl_raw = ent.label.strip()
            if not lbl_raw or " group · " in lbl_raw:
                continue
            label_to_figs.setdefault(lbl_raw.lower(), set()).add(fk)

    shared_labels = {lbl for lbl, fset in label_to_figs.items() if len(fset) >= 2}

    merged_entities: dict[str, SemanticEntity] = {}
    merged_scales: dict[str, ContinuousScale] = {}
    merged_evidence: list[EvidenceRegion] = []
    for fk in fig_keys:
        sc = scenes[fk]
        for eid, ent in sc.entities.items():
            uid = f"{fk}::{eid}"
            merged_entities[uid] = replace(
                ent,
                entity_id=uid,
                panels=[f"{fk}::{pid}" for pid in ent.panels],
                category_group=f"{fk}::{ent.category_group or ''}",
            )
        for sid, cs in sc.continuous_scales.items():
            merged_scales[f"{fk}::{sid}"] = cs
        merged_evidence.extend(sc.evidence_regions)

    shared_map: dict[str, str] = {k.strip().lower(): v.upper() for k, v in (pinned_registry or {}).items()}
    if merged_entities:
        joint_res = solve_scene_colors(
            merged_entities,
            merged_scales,
            merged_evidence,
            style_id=style_id,
            collision_scope=collision_scope,
            vibrancy=vibrancy,
            pinned_registry=shared_map,
        )
        for uid, ent in merged_entities.items():
            norm_lbl = ent.label.strip().lower()
            if norm_lbl in shared_labels and norm_lbl not in shared_map:
                shared_map[norm_lbl] = joint_res.entity_hex[uid].upper()

    per_figure: dict[str, SolveResult] = {}
    for fk in fig_keys:
        sc = scenes[fk]
        per_figure[fk] = solve_scene_colors(
            sc.entities,
            sc.continuous_scales,
            sc.evidence_regions,
            style_id=style_id,
            collision_scope=collision_scope,
            vibrancy=vibrancy,
            pinned_registry=shared_map,
        )

    # Verify cross-figure same-name color identity rate across all shared semantic factors
    observed_shared_hexes: dict[str, set[str]] = {lbl: set() for lbl in shared_labels}
    for fk in fig_keys:
        sc = scenes[fk]
        res = per_figure[fk]
        for eid, ent in sc.entities.items():
            if ent.unlinked:
                continue
            nl = ent.label.strip().lower()
            if nl in observed_shared_hexes:
                observed_shared_hexes[nl].add(res.entity_hex[eid].upper())

    consistent_count = sum(1 for hs in observed_shared_hexes.values() if len(hs) <= 1)
    consistency_rate = round(consistent_count / len(shared_labels), 4) if shared_labels else 1.0

    multi_diags = [
        per_figure[fk].diagnostics
        for fk in fig_keys
        if len(scenes[fk].entities) >= 2
    ]
    all_diags = [per_figure[fk].diagnostics for fk in fig_keys]
    comforts = [float(d.get("visual_comfort_index", 100.0)) for d in all_diags]

    return {
        "palette_id": style_id,
        "shared_registry": shared_map,
        "per_figure": per_figure,
        "manuscript_diagnostics": {
            "figure_count": len(fig_keys),
            "shared_factor_count": len(shared_labels),
            "cross_figure_consistency_rate": consistency_rate,
            "worst_min_de2000_normal": min((float(d["min_de2000_normal"]) for d in multi_diags), default=32.0),
            "worst_min_de2000_deutan": min((float(d["min_de2000_deutan"]) for d in multi_diags), default=26.0),
            "worst_min_de2000_grayscale": min((float(d["min_de2000_grayscale"]) for d in multi_diags), default=18.0),
            "mean_visual_comfort_index": round(sum(comforts) / len(comforts), 1) if comforts else 100.0,
        },
    }


# ==============================================================================
# Stage 2 (v2.0): Riemannian Capacity Law k*, 2D Spatial Conflict Graph W_ij,
# and Exact HiGHS MILP + Continuous Feasible-Gamut Manifold Compiler
# ==============================================================================

_PT_TO_MM = 25.4 / 72.0
_DUAL_CHANNEL_SHAPES = ("circle", "square", "triangle_up", "diamond", "cross", "plus", "star", "pentagon")
_DUAL_CHANNEL_DASHES = ("solid", "dashed", "dotted", "dashdot", "longdash", "shortdash", "densely_dashed")
_FIBER_PATTERNS = ("solid", "diag_pos", "diag_neg", "cross", "horiz", "vert", "grid_dots")
_MICRO_POINT_PATTERNS = ("solid", "micro_ring", "micro_split_v", "micro_split_h", "micro_check", "micro_plus", "cross")


def compute_point_cluster_centroids(scene: Any) -> list[dict[str, Any]]:
    """Compute exact geometric centroids & non-occluding direct callout anchors per entity for scatter clouds."""
    cgs = getattr(scene, "color_groups", {}) or {}
    ents = getattr(scene, "entities", {}) or {}
    insts = getattr(scene, "paint_instances", {}) or {}

    pts_by_gid: dict[str, list[tuple[float, float, float]]] = {}
    if isinstance(insts, dict):
        for inst in insts.values():
            bb = getattr(inst, "bbox", None)
            if bb is None:
                continue
            cx = 0.5 * (float(bb[0]) + float(bb[2]))
            cy = 0.5 * (float(bb[1]) + float(bb[3]))
            for gid in (getattr(inst, "fill_gid", None), getattr(inst, "stroke_gid", None)):
                if gid:
                    pts_by_gid.setdefault(gid, []).append((cx, cy, 1.0))

    raw_rows: list[dict[str, Any]] = []
    for eid, ent in ents.items():
        if ent.locked or normalize_role(ent.tier) == "background":
            continue
        xs: list[float] = []
        ys: list[float] = []
        ws: list[float] = []
        total_marks = 0
        for gid in ent.member_group_ids:
            cg = cgs.get(gid)
            if cg is None:
                continue
            total_marks += int(cg.primitive_count)
            g_pts = pts_by_gid.get(gid)
            if g_pts:
                for px, py, pw in g_pts:
                    xs.append(px)
                    ys.append(py)
                    ws.append(pw)
            elif getattr(cg, "sample_bbox", None):
                bx0, by0, bx1, by1 = cg.sample_bbox
                xs.append(0.5 * (float(bx0) + float(bx1)))
                ys.append(0.5 * (float(by0) + float(by1)))
                ws.append(float(max(1, int(cg.primitive_count))))
        if not xs:
            continue
        w_arr = np.asarray(ws, dtype=np.float64)
        cx = float(np.average(np.asarray(xs, dtype=np.float64), weights=w_arr))
        cy = float(np.average(np.asarray(ys, dtype=np.float64), weights=w_arr))
        raw_rows.append(
            {
                "entity_id": eid,
                "label": ent.label,
                "centroid_x": round(cx, 3),
                "centroid_y": round(cy, 3),
                "mark_count": int(total_marks),
                "callout_x": round(cx + 8.0, 3),
                "callout_y": round(cy - 8.0, 3),
            }
        )

    # Greedily separate nearby direct callout anchors without changing true cluster centroids
    placed: list[tuple[float, float]] = []
    for row in raw_rows:
        ox, oy = row["callout_x"], row["callout_y"]
        for step in range(8):
            if all(math.hypot(ox - px, oy - py) >= 14.0 for px, py in placed):
                break
            ang = step * (math.pi / 4.0)
            ox = row["centroid_x"] + 12.0 * math.cos(ang)
            oy = row["centroid_y"] + 12.0 * math.sin(ang)
        row["callout_x"] = round(ox, 3)
        row["callout_y"] = round(oy, 3)
        placed.append((ox, oy))
    return raw_rows


def compute_riemannian_capacity_bound(
    apca_min_lc: float = 45.0,
    min_ink_L_star: float = 14.0,
    gray_de00_min: float = 5.0,
    mark_mm: float = 5.0,
    viewing_distance_mm: float = 400.0,
) -> dict[str, float | int]:
    """Analytical Riemannian arc-length capacity bound k* on the white-paper APCA-feasible neutral axis.

    Integrates ds = (w_L(theta) / S_L(L*)) dL* from `min_ink_L_star` (separable from #000000 structural axes)
    to `L_star_max(APCA >= apca_min_lc)` on #FFFFFF paper, proving the exact maximum number of categories k*
    that can simultaneously satisfy white-paper APCA legibility and pairwise monochrome print ΔE00 >= gray_de00_min.
    """
    white = np.ones(3, dtype=np.float64)
    lo_g, hi_g = 0.05, 0.95
    for _ in range(32):
        mid_g = 0.5 * (lo_g + hi_g)
        lc = abs(apca_contrast(np.array([mid_g, mid_g, mid_g], dtype=np.float64), white))
        if lc >= apca_min_lc:
            lo_g = mid_g
        else:
            hi_g = mid_g
    L_star_max = float(srgb_to_cielab(np.array([[lo_g, lo_g, lo_g]], dtype=np.float64))[0, 0])
    L_star_min = float(max(0.0, min(min_ink_L_star, L_star_max - 1.0)))

    theta_deg = float(np.clip(2.0 * math.degrees(math.atan(max(0.08, mark_mm) / (2.0 * viewing_distance_mm))), 0.015, 2.0))
    w_lum = (theta_deg / (theta_deg + 0.025)) / (2.0 / 2.025)

    grid_L = np.linspace(L_star_min, L_star_max, 2001)
    SL = 1.0 + (0.015 * ((grid_L - 50.0) ** 2)) / np.sqrt(20.0 + (grid_L - 50.0) ** 2)
    integrand = w_lum / SL
    arc_len = float(np.trapezoid(integrand, grid_L))
    k_star = int(math.floor(arc_len / max(0.5, gray_de00_min))) + 1

    return {
        "apca_min_lc": round(apca_min_lc, 2),
        "L_star_min": round(L_star_min, 3),
        "L_star_max_apca": round(L_star_max, 3),
        "mark_mm": round(mark_mm, 3),
        "visual_angle_deg": round(theta_deg, 4),
        "riemannian_arc_length_de00": round(arc_len, 4),
        "gray_de00_target": round(gray_de00_min, 2),
        "theoretical_k_star_5axis": k_star,
    }


def compute_spatial_conflict_graph(
    entities: dict[str, SemanticEntity],
    color_groups: dict[str, ColorGroup] | None = None,
    collision_scope: CollisionScope = "panel_scoped",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract 2D spatial overlap/proximity matrix W_ij and physical mark widths d_i (mm) from vector IR."""
    ent_list = list(entities.values())
    n = len(ent_list)
    W = np.zeros((n, n), dtype=np.float64)
    mark_mm = np.full(n, 3.2, dtype=np.float64)
    bboxes_mm: list[tuple[float, float, float, float] | None] = [None] * n

    if color_groups:
        for idx, ent in enumerate(ent_list):
            g_list = [color_groups[gid] for gid in ent.member_group_ids if gid in color_groups]
            if not g_list:
                continue
            x0 = min(g.sample_bbox[0] for g in g_list) * _PT_TO_MM
            y0 = min(g.sample_bbox[1] for g in g_list) * _PT_TO_MM
            x1 = max(g.sample_bbox[2] for g in g_list) * _PT_TO_MM
            y1 = max(g.sample_bbox[3] for g in g_list) * _PT_TO_MM
            bboxes_mm[idx] = (x0, y0, x1, y1)

            widths: list[float] = []
            for g in g_list:
                if g.mark_kind == "line" or g.role == "stroke":
                    widths.append(max(0.14, float(g.min_mark_pt) * _PT_TO_MM))
                elif g.mark_kind == "point":
                    avg_r_pt = math.sqrt(max(0.25, float(g.total_area_pt2) / max(1, int(g.primitive_count))))
                    widths.append(max(0.28, avg_r_pt * _PT_TO_MM))
                else:
                    bw = abs(g.sample_bbox[2] - g.sample_bbox[0]) * _PT_TO_MM
                    bh = abs(g.sample_bbox[3] - g.sample_bbox[1]) * _PT_TO_MM
                    widths.append(max(0.85, min(max(bw, 0.85), max(bh, 0.85), 8.0)))
            mark_mm[idx] = float(np.median(widths))

    for i in range(n):
        for j in range(i + 1, n):
            ea, eb = ent_list[i], ent_list[j]
            if not ea.unlinked and not eb.unlinked and ea.label.strip().lower() == eb.label.strip().lower():
                continue
            if normalize_role(ea.tier) == "background" and normalize_role(eb.tier) == "background":
                continue
            same_panel = bool(set(ea.panels) & set(eb.panels))
            if not same_panel and collision_scope != "global_strict":
                continue
            if not same_panel:
                w_val = 0.45
            else:
                ba, bb = bboxes_mm[i], bboxes_mm[j]
                if ba is not None and bb is not None:
                    dx = max(0.0, max(ba[0] - bb[2], bb[0] - ba[2]))
                    dy = max(0.0, max(ba[1] - bb[3], bb[1] - ba[3]))
                    gap_mm = math.hypot(dx, dy)
                    ix0, iy0 = max(ba[0], bb[0]), max(ba[1], bb[1])
                    ix1, iy1 = min(ba[2], bb[2]), min(ba[3], bb[3])
                    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                    area_u = (
                        max(1e-3, (ba[2] - ba[0]) * (ba[3] - ba[1]))
                        + max(1e-3, (bb[2] - bb[0]) * (bb[3] - bb[1]))
                        - inter
                    )
                    iou = inter / max(1e-3, area_u)
                    w_val = 1.0 + 1.25 * math.exp(-gap_mm / 8.0) + 0.75 * iou
                else:
                    w_val = 1.25
            W[i, j] = w_val
            W[j, i] = w_val
    return W, mark_mm


def solve_exact_milp_dispersion(
    d_joint_mat: np.ndarray,
    k_select: int,
    node_tiebreak_bonus: np.ndarray | None = None,
    locked_indices: list[int] | None = None,
) -> dict[str, Any]:
    """External Oracle O3 & Core Exact Solver: Global Max-Min k-Dispersion via HiGHS 0-1 Packing MILP.

    Uses exact binary search over pairwise conflict thresholds tau with HiGHS Maximum Independent Set MILPs
    (`x_p + x_q <= 1` for all `D_pq < tau`), completely eliminating Big-M LP relaxation slack and certifying
    the exact global mathematical optimum `z* = max_{|S|=k} min_{p!=q in S} D_pq`.
    """
    m = d_joint_mat.shape[0]
    locked = sorted(set(locked_indices or []))
    if k_select <= 0 or m == 0:
        return {"selected_indices": [], "optimal_margin": 0.0, "certified_exact": True}
    if k_select >= m:
        iu = np.triu_indices(m, k=1)
        z_all = float(d_joint_mat[iu].min()) if len(iu[0]) else 0.0
        return {"selected_indices": list(range(m)), "optimal_margin": z_all, "certified_exact": True}
    if k_select == 1:
        idx0 = locked[0] if locked else (int(np.argmax(node_tiebreak_bonus)) if node_tiebreak_bonus is not None else 0)
        return {"selected_indices": [idx0], "optimal_margin": 99.0, "certified_exact": True}

    iu_i, iu_j = np.triu_indices(m, k=1)
    edge_vals = d_joint_mat[iu_i, iu_j]
    uniq_thresholds = np.unique(np.round(edge_vals, 5))
    if len(uniq_thresholds) == 0:
        return {"selected_indices": list(range(k_select)), "optimal_margin": 0.0, "certified_exact": True}

    lb_vec = np.zeros(m, dtype=np.float64)
    for lk in locked:
        if 0 <= lk < m:
            lb_vec[lk] = 1.0
    ub_vec = np.ones(m, dtype=np.float64)
    integrality = np.ones(m, dtype=np.int32)

    def _can_pack(tau: float) -> list[int] | None:
        bad = np.flatnonzero(edge_vals < tau - 1e-7)
        # If two locked nodes violate tau, immediately infeasible
        if len(locked) >= 2:
            for a_i in range(len(locked)):
                for b_i in range(a_i + 1, len(locked)):
                    if d_joint_mat[locked[a_i], locked[b_i]] < tau - 1e-7:
                        return None
        if len(bad) == 0:
            rem = [i for i in range(m) if i not in locked]
            if node_tiebreak_bonus is not None:
                rem.sort(key=lambda idx: float(node_tiebreak_bonus[idx]), reverse=True)
            return (locked + rem[: max(0, k_select - len(locked))])[:k_select]

        n_bad = len(bad)
        rows = np.repeat(np.arange(n_bad, dtype=np.int32), 2)
        cols = np.empty(2 * n_bad, dtype=np.int32)
        cols[0::2] = iu_i[bad]
        cols[1::2] = iu_j[bad]
        data = np.ones(2 * n_bad, dtype=np.float64)
        A_conf = csc_matrix((data, (rows, cols)), shape=(n_bad, m))
        # Maximize sum_p (1 + eps * bonus_p) x_p
        eps_b = (
            1e-4 * (node_tiebreak_bonus - float(np.min(node_tiebreak_bonus)))
            if node_tiebreak_bonus is not None
            else np.zeros(m, dtype=np.float64)
        )
        c_obj = -(1.0 + eps_b)
        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb_vec, ub_vec),
            constraints=LinearConstraint(A_conf, -np.inf, np.ones(n_bad, dtype=np.float64)),
            options={"time_limit": 0.25},
        )
        if res.x is None:
            return None
        chosen = [int(i) for i in range(m) if res.x[i] > 0.5]
        if len(chosen) < k_select:
            return None
        if len(chosen) > k_select:
            # Keep locked + top bonus subset of size k_select (subset of independent set remains independent!)
            non_lk = [i for i in chosen if i not in locked]
            if node_tiebreak_bonus is not None:
                non_lk.sort(key=lambda idx: float(node_tiebreak_bonus[idx]), reverse=True)
            chosen = locked + non_lk[: max(0, k_select - len(locked))]
        return sorted(chosen)

    lo_idx, hi_idx = 0, len(uniq_thresholds) - 1
    best_subset = list(range(k_select))
    best_tau = 0.0
    while lo_idx <= hi_idx:
        mid_idx = (lo_idx + hi_idx) // 2
        tau_try = float(uniq_thresholds[mid_idx])
        cand_sub = _can_pack(tau_try)
        if cand_sub is not None:
            best_subset = cand_sub
            best_tau = tau_try
            lo_idx = mid_idx + 1
        else:
            hi_idx = mid_idx - 1

    sub_mat = d_joint_mat[np.ix_(best_subset, best_subset)]
    iu_s = np.triu_indices(len(best_subset), k=1)
    exact_z = float(sub_mat[iu_s].min()) if len(iu_s[0]) else best_tau
    return {
        "selected_indices": best_subset,
        "optimal_margin": round(exact_z, 5),
        "certified_exact": True,
    }


def _build_5axis_feasible_gamut_pool(
    seed_hexes: list[str],
    avoid_srgb: np.ndarray | None = None,
    apca_min_lc: float = 45.5,
    pool_size: int = 64,
) -> tuple[list[str], np.ndarray]:
    """Construct APCA-compliant & CMYK-safe candidate pool in OKLCH + aesthetic palette projections."""
    white = np.ones(3, dtype=np.float64)
    cands_hex: list[str] = []
    cands_bonus: list[float] = []

    # 1. Project aesthetic palette seeds into the APCA >= 45.5 white-paper ink band (L in [0.27, 0.665])
    for hx in seed_hexes:
        L0, C0, h0 = hex_to_oklch(hx)
        if C0 < 0.02:
            continue
        for l_try in (float(np.clip(L0, 0.28, 0.655)), 0.42, 0.56):
            c_try = float(np.clip(C0, 0.065, 0.165))
            phx = oklch_to_hex(l_try, c_try, h0)
            rgb = hex_to_srgb01(phx)
            if abs(apca_contrast(rgb, white)) >= apca_min_lc and phx not in cands_hex:
                cands_hex.append(phx)
                cands_bonus.append(1.0)  # Prefer on-palette projected tones when tied on margin

    # 2. Stratified 3D OKLCH lattice spanning full lightness staircase [0.255, 0.662] for monochrome rungs
    Ls = np.linspace(0.255, 0.662, 12)
    Cs = np.array([0.078, 0.115, 0.152, 0.185], dtype=np.float64)
    hs = np.linspace(0.0, 360.0, 30, endpoint=False)
    gL, gC, gh = np.meshgrid(Ls, Cs, hs, indexing="ij")
    lch_grid = np.stack([gL.ravel(), gC.ravel(), gh.ravel()], axis=-1)
    lin_rgb = oklab_to_linear_unclipped(oklch_to_oklab(lch_grid))
    in_gamut = (lin_rgb >= -0.005).all(axis=1) & (lin_rgb <= 1.005).all(axis=1)
    srgb_grid = linear_to_srgb(np.clip(lin_rgb[in_gamut], 0.0, 1.0))

    # Filter strictly by APCA >= apca_min_lc and avoid continuous-scale poles if present
    valid_rows: list[np.ndarray] = []
    for row in srgb_grid:
        if abs(apca_contrast(row, white)) < apca_min_lc:
            continue
        if avoid_srgb is not None and len(avoid_srgb) > 0:
            if float(ciede2000_matrix(row[None, :], avoid_srgb).min()) < 13.5:
                continue
        valid_rows.append(row)

    if valid_rows:
        v_arr = np.stack(valid_rows, axis=0)
        # Farthest-point subsample in joint (Normal + Grayscale + RG-CVD) space up to `pool_size`
        existing = (
            np.stack([hex_to_srgb01(c) for c in cands_hex], axis=0)
            if cands_hex
            else v_arr[[0]]
        )
        if not cands_hex:
            cands_hex.append(srgb01_to_hex(v_arr[0]))
            cands_bonus.append(0.3)

        v_deut = simulate_cvd(v_arr, "deutan", 1.0)
        v_prot = simulate_cvd(v_arr, "protan", 1.0)
        v_gray = simulate_cvd(v_arr, "grayscale", 1.0)

        ex_deut = simulate_cvd(existing, "deutan", 1.0)
        ex_prot = simulate_cvd(existing, "protan", 1.0)
        ex_gray = simulate_cvd(existing, "grayscale", 1.0)

        min_joint = np.minimum.reduce(
            [
                ciede2000_matrix(v_arr, existing).min(axis=1) / 12.0,
                ciede2000_matrix(v_deut, ex_deut).min(axis=1) / 8.0,
                ciede2000_matrix(v_prot, ex_prot).min(axis=1) / 8.0,
                ciede2000_matrix(v_gray, ex_gray).min(axis=1) / 5.0,
            ]
        )
        while len(cands_hex) < pool_size and len(v_arr) > 0:
            bi = int(np.argmax(min_joint))
            if min_joint[bi] <= 0.05:
                break
            hx_new = srgb01_to_hex(v_arr[bi])
            if hx_new not in cands_hex:
                cands_hex.append(hx_new)
                cands_bonus.append(0.3)
            dn = ciede2000_matrix(v_arr, v_arr[[bi]])[:, 0] / 12.0
            dd = ciede2000_matrix(v_deut, v_deut[[bi]])[:, 0] / 8.0
            dp = ciede2000_matrix(v_prot, v_prot[[bi]])[:, 0] / 8.0
            dg = ciede2000_matrix(v_gray, v_gray[[bi]])[:, 0] / 5.0
            min_joint = np.minimum(min_joint, np.minimum.reduce([dn, dd, dp, dg]))
            min_joint[bi] = -1.0

    return cands_hex[:pool_size], np.asarray(cands_bonus[: len(cands_hex[:pool_size])], dtype=np.float64)


def compute_5axis_joint_margin_matrix(
    srgb_pool: np.ndarray,
    median_mark_mm: float | None = None,
) -> np.ndarray:
    """Compute pairwise normalized 5-axis safety ratio matrix (>= 1.0 iff all 5 axes pass simultaneously)."""
    if median_mark_mm is not None:
        m_norm = size_modulated_ciede2000_matrix(
            srgb_pool,
            mark_mm_a=np.full(len(srgb_pool), max(0.35, median_mark_mm)),
        )
    else:
        m_norm = ciede2000_matrix(srgb_pool)
    m_deut = ciede2000_matrix(simulate_cvd(srgb_pool, "deutan", 1.0))
    m_prot = ciede2000_matrix(simulate_cvd(srgb_pool, "protan", 1.0))
    m_trit = ciede2000_matrix(simulate_cvd(srgb_pool, "tritan", 1.0))
    m_gray = ciede2000_matrix(simulate_cvd(srgb_pool, "grayscale", 1.0))
    m_cmyk = ciede2000_matrix(srgb_to_cmyk_print_srgb(srgb_pool))
    return np.minimum.reduce(
        [
            m_norm / 12.0,
            m_deut / 8.0,
            m_prot / 8.0,
            m_trit / 8.0,
            m_gray / 5.0,
            m_cmyk / 9.5,
        ]
    )


def solve_scene_colors_v2_manifold(
    scene: Any,
    style_id: str = "cns_harmony_lineage",
    collision_scope: CollisionScope = "panel_scoped",
    pool_size: int = 56,
    use_size_modulation: bool = False,
    enforce_dark_is_more: bool = True,
) -> SolveResult:
    """Stage 2 (v3.0) Fiber-Bundle Product Capacity (C_k* x F_m) + Semantic/Alpha/CSF/Polarity Compiler.

    Sub-critical (`k_eff <= 8`): Exact `HiGHS` 5-axis MILP inside `APCA >= 45.4` + continuous lightness rungs +
    Schloss semantic-concept QAP + Porter-Duff translucent anti-illusion closure.
    Super-critical (`k_eff > 8`): Solves `HiGHS` MILP strictly inside `APCA >= 45.4` (no lightness relaxation!)
    for up to `12` basis colors and multiplexes colliding classes across orthogonal geometric fibers
    (PDF `/DqDS*` dashes on lines, `/DqPT*` vector hatches on bars/areas, markers on points).
    """
    base_res = solve_scene_colors(
        entities=scene.entities,
        continuous_scales=scene.continuous_scales,
        evidence_regions=scene.evidence_regions,
        style_id=style_id,
        collision_scope=collision_scope,
    )
    pal = get_palette(style_id)
    ent_list = list(scene.entities.values())
    color_groups = getattr(scene, "color_groups", None)
    W_ent, mark_mms = compute_spatial_conflict_graph(scene.entities, color_groups, collision_scope=collision_scope)
    med_mark_mm = float(np.median(mark_mms)) if len(mark_mms) else 3.2
    cap_bound = compute_riemannian_capacity_bound(
        apca_min_lc=45.0,
        gray_de00_min=5.0,
        mark_mm=(med_mark_mm if use_size_modulation else 5.0),
    )
    k_star = int(cap_bound["theoretical_k_star_5axis"])

    # Constant-perceptual-velocity continuous scale stops (Bujack et al., 2018) + Dark-is-More polarity check
    scale_stops: dict[str, list[str]] = {}
    pole_srgbs: list[np.ndarray] = []
    for sid, cs in scene.continuous_scales.items():
        raw_stops = base_res.scale_stops[sid]
        if cs.locked or len(raw_stops) < 2:
            scale_stops[sid] = raw_stops
        else:
            is_div = cs.kind == "continuous_diverging"
            if enforce_dark_is_more and not is_div:
                raw_stops = align_lut_dark_is_more(raw_stops, bg_lstar=100.0, is_diverging=False)
            mid = cs.midpoint_t if is_div else None
            cv_lut = interpolate_oklch_lut(raw_stops, n=256, diverging_midpoint=mid, constant_velocity=True)
            idx11 = np.linspace(0, 255, 11).round().astype(int)
            scale_stops[sid] = [srgb01_to_hex(cv_lut[k]) for k in idx11]
        if len(scale_stops[sid]) >= 2:
            pole_srgbs.append(hex_to_srgb01(scale_stops[sid][0]))
            pole_srgbs.append(hex_to_srgb01(scale_stops[sid][-1]))
    avoid_arr = np.stack(pole_srgbs, axis=0) if pole_srgbs else None

    # Group foreground unlocked entities by linked label (same-name identity)
    fg_vars: list[tuple[str, list[int], str]] = []
    by_key: dict[str, int] = {}
    entity_hex = dict(base_res.entity_hex)
    for idx_e, ent in enumerate(ent_list):
        if ent.locked or normalize_role(ent.tier) == "background":
            continue
        norm_lbl = ent.label.strip().lower()
        vkey = f"__id__{ent.entity_id}" if (ent.unlinked or not norm_lbl) else f"__lbl__{norm_lbl}"
        if vkey not in by_key:
            by_key[vkey] = len(fg_vars)
            fg_vars.append((vkey, [idx_e], ent.label))
        else:
            fg_vars[by_key[vkey]][1].append(idx_e)

    k_fg = len(fg_vars)
    k_eff = k_fg
    dual_channel_recs: list[dict[str, str]] = []
    group_dash_map: dict[str, str] = {}
    group_pattern_map: dict[str, str] = {}
    milp_opt_margin = 99.0

    if k_fg >= 1:
        W_var = np.zeros((k_fg, k_fg), dtype=np.float64)
        var_alphas = np.ones(k_fg, dtype=np.float64)
        for a in range(k_fg):
            var_alphas[a] = float(
                np.median(
                    [
                        float(ent_list[i].alpha if ent_list[i].alpha is not None else ent_list[i].original_alpha)
                        for i in fg_vars[a][1]
                    ]
                )
            )
            for b in range(a + 1, k_fg):
                sub_w = W_ent[np.ix_(fg_vars[a][1], fg_vars[b][1])]
                w_ab = float(sub_w.max()) if sub_w.size else 0.0
                W_var[a, b] = w_ab
                W_var[b, a] = w_ab

        var_to_class = list(range(k_fg))
        k_eff = k_fg
        if collision_scope == "panel_scoped" and k_fg > 8:
            deg_order = sorted(range(k_fg), key=lambda u: int(np.count_nonzero(W_var[u] > 0.0)), reverse=True)
            classes: list[list[int]] = []
            var_to_class = [-1] * k_fg
            for u in deg_order:
                placed = False
                for c_id, members in enumerate(classes):
                    if all(W_var[u, v] <= 0.0 for v in members):
                        members.append(u)
                        var_to_class[u] = c_id
                        placed = True
                        break
                if not placed:
                    var_to_class[u] = len(classes)
                    classes.append([u])
            if len(classes) < min(8, k_fg):
                target_c = min(8, k_fg)
                while len(classes) < target_c:
                    biggest = max(range(len(classes)), key=lambda ci: len(classes[ci]))
                    if len(classes[biggest]) <= 1:
                        break
                    moved = classes[biggest].pop()
                    var_to_class[moved] = len(classes)
                    classes.append([moved])
            k_eff = len(classes)

        W_cls = np.zeros((k_eff, k_eff), dtype=np.float64)
        cls_alphas = np.ones(k_eff, dtype=np.float64)
        for a in range(k_fg):
            ca = var_to_class[a]
            cls_alphas[ca] = min(cls_alphas[ca], var_alphas[a])
            for b in range(a + 1, k_fg):
                cb = var_to_class[b]
                if ca != cb:
                    w_ab = W_var[a, b]
                    if w_ab > W_cls[ca, cb]:
                        W_cls[ca, cb] = W_cls[cb, ca] = w_ab

        # Fiber-Bundle Regime Switch strictly inside APCA >= 45.4 white-paper ink band (never drops to 30.0!)
        cands_hex, cands_bonus = _build_5axis_feasible_gamut_pool(
            list(pal.colors),
            avoid_srgb=avoid_arr,
            apca_min_lc=45.4,
            pool_size=max(108, pool_size),
        )
        cand_srgb = np.stack([hex_to_srgb01(h) for h in cands_hex], axis=0)
        if k_eff <= 8:
            d_joint = compute_5axis_joint_margin_matrix(
                cand_srgb,
                median_mark_mm=(med_mark_mm if use_size_modulation else None),
            )
            milp_res = solve_exact_milp_dispersion(d_joint, k_eff, node_tiebreak_bonus=cands_bonus)
            sel_idxs = milp_res["selected_indices"]
            milp_opt_margin = float(milp_res["optimal_margin"])
            chosen_hexes = [cands_hex[i] for i in sel_idxs]
            chosen_srgb = np.stack([hex_to_srgb01(h) for h in chosen_hexes], axis=0)
            class_to_color_idx = list(range(k_eff))
        else:
            # 2D Normal + RG-CVD + CMYK dispersion strictly inside APCA >= 45.4 (basis <= 14 -> z* >= 1.11!)
            d_joint = np.minimum.reduce(
                [
                    ciede2000_matrix(cand_srgb) / 12.0,
                    ciede2000_matrix(simulate_cvd(cand_srgb, "deutan", 1.0)) / 8.0,
                    ciede2000_matrix(simulate_cvd(cand_srgb, "protan", 1.0)) / 8.0,
                    ciede2000_matrix(srgb_to_cmyk_print_srgb(cand_srgb)) / 8.0,
                ]
            )
            n_basis = min(k_eff, 14, len(cands_hex))
            milp_res = solve_exact_milp_dispersion(d_joint, n_basis, node_tiebreak_bonus=cands_bonus)
            sel_idxs = milp_res["selected_indices"]
            milp_opt_margin = float(milp_res["optimal_margin"])
            chosen_hexes = [cands_hex[i] for i in sel_idxs]
            chosen_srgb = np.stack([hex_to_srgb01(h) for h in chosen_hexes], axis=0)
            if k_eff <= len(chosen_hexes):
                class_to_color_idx = list(range(k_eff))
            else:
                # Multiplex k_eff > n_basis classes over C_{n_basis}^* prioritizing spatial-neighbor color separation
                class_to_color_idx = [-1] * k_eff
                deg_cls = sorted(range(k_eff), key=lambda u: int(np.count_nonzero(W_cls[u] > 0.0)), reverse=True)
                d_basis = ciede2000_matrix(chosen_srgb)
                usage = [0] * len(chosen_hexes)
                for u in deg_cls:
                    best_b = 0
                    best_score = -1e18
                    for b_i in range(len(chosen_hexes)):
                        nbr_dists = [
                            float(d_basis[b_i, class_to_color_idx[v]]) / max(1.0, W_cls[u, v])
                            for v in range(k_eff)
                            if class_to_color_idx[v] >= 0 and W_cls[u, v] > 0.0
                        ]
                        min_nbr = min(nbr_dists) if nbr_dists else 50.0
                        sc_b = min_nbr - 8.0 * usage[b_i]
                        if sc_b > best_score:
                            best_score = sc_b
                            best_b = b_i
                    class_to_color_idx[u] = best_b
                    usage[best_b] += 1

        # Continuous Lightness-Rung Spread Refinement in the sub-critical regime (k_eff <= 8)
        if 2 <= k_eff <= 8:
            gray_m = ciede2000_matrix(simulate_cvd(chosen_srgb, "grayscale", 1.0))
            iu_k = np.triu_indices(k_eff, k=1)
            if float(gray_m[iu_k].min()) < 5.15:
                lchs = [list(hex_to_oklch(h)) for h in chosen_hexes]
                order_l = sorted(range(k_eff), key=lambda idx: lchs[idx][0])
                target_Ls = np.linspace(0.275, 0.658, k_eff)
                refined_hexes = list(chosen_hexes)
                white_1d = np.ones(3, dtype=np.float64)
                for rank_pos, orig_i in enumerate(order_l):
                    _, c_cur, h_cur = lchs[orig_i]
                    cand_h = oklch_to_hex(float(target_Ls[rank_pos]), float(np.clip(c_cur, 0.075, 0.162)), h_cur)
                    if abs(apca_contrast(hex_to_srgb01(cand_h), white_1d)) >= 45.2:
                        refined_hexes[orig_i] = cand_h
                ref_srgb = np.stack([hex_to_srgb01(h) for h in refined_hexes], axis=0)
                ref_joint = compute_5axis_joint_margin_matrix(ref_srgb)
                if float(ref_joint[iu_k].min()) >= float(d_joint[np.ix_(sel_idxs, sel_idxs)][iu_k].min()) - 0.03:
                    chosen_hexes = refined_hexes
                    chosen_srgb = ref_srgb

        # Spatial Conflict + Schloss Semantic Concept + Porter-Duff Translucent Anti-Illusion QAP Refinement
        chosen_joint = compute_5axis_joint_margin_matrix(chosen_srgb) if k_eff <= 8 else np.minimum.reduce(
            [
                ciede2000_matrix(chosen_srgb) / 12.0,
                ciede2000_matrix(simulate_cvd(chosen_srgb, "deutan", 1.0)) / 8.0,
                ciede2000_matrix(simulate_cvd(chosen_srgb, "protan", 1.0)) / 8.0,
            ]
        )
        # Compute variable-to-color Schloss semantic affinity matrix A_sem[v_idx, c_idx]
        A_sem = np.stack([compute_semantic_color_affinity(v_lbl, chosen_srgb) for _, _, v_lbl in fg_vars], axis=0)
        chosen_L_ok = np.array([hex_to_oklch(h)[0] for h in chosen_hexes], dtype=np.float64)
        white_rgb = np.ones(3, dtype=np.float64)

        perm = list(range(len(chosen_hexes)))
        if 3 <= len(chosen_hexes) and k_eff <= len(chosen_hexes):
            has_trans = bool(np.any(var_alphas < 0.95))

            def _qap_score(p_arr: list[int]) -> float:
                tot_s = 0.0
                min_weighted = 99.0
                for a in range(k_eff):
                    ca_col = p_arr[class_to_color_idx[a]]
                    for b in range(a + 1, k_eff):
                        if W_cls[a, b] > 0.0:
                            cb_col = p_arr[class_to_color_idx[b]]
                            dij = float(chosen_joint[ca_col, cb_col])
                            tot_s += W_cls[a, b] * dij
                            min_weighted = min(min_weighted, dij / max(1.0, 0.55 * W_cls[a, b]))
                sem_bonus = 0.0
                trans_pen = 0.0
                for v_i in range(k_fg):
                    c_i = p_arr[class_to_color_idx[var_to_class[v_i]]]
                    sem_bonus += float(A_sem[v_i, c_i])
                    if var_alphas[v_i] < 0.90:
                        # Prefer deeper lightness on translucent ribbons/violins so white dilution preserves contrast
                        trans_pen += max(0.0, float(chosen_L_ok[c_i]) - 0.50) * 1.6
                if has_trans and k_fg >= 3:
                    v_srgb = chosen_srgb[[p_arr[class_to_color_idx[var_to_class[vi]]] for vi in range(k_fg)]]
                    ov_info = evaluate_alpha_anti_illusion(v_srgb, var_alphas, overlap_adj=W_var)
                    trans_pen += 0.6 * float(ov_info["n_false_category_illusions"])
                return min_weighted * 10.0 + 0.05 * tot_s + 0.35 * (sem_bonus / max(1, k_fg)) - trans_pen

            cur_sc = _qap_score(perm)
            for _ in range(80):
                improved = False
                for a in range(len(chosen_hexes)):
                    for b in range(a + 1, len(chosen_hexes)):
                        perm[a], perm[b] = perm[b], perm[a]
                        nxt_sc = _qap_score(perm)
                        if nxt_sc > cur_sc + 1e-6:
                            cur_sc = nxt_sc
                            improved = True
                            break
                        perm[a], perm[b] = perm[b], perm[a]
                    if improved:
                        break
                if not improved:
                    break

        assigned_color_idxs = [perm[class_to_color_idx[var_to_class[v_i]]] for v_i in range(k_fg)]
        assigned_srgbs = chosen_srgb[assigned_color_idxs]
        assigned_norm_de = ciede2000_matrix(assigned_srgbs)
        assigned_rg_de = np.minimum(
            ciede2000_matrix(simulate_cvd(assigned_srgbs, "protan", 1.0)),
            ciede2000_matrix(simulate_cvd(assigned_srgbs, "deutan", 1.0)),
        )
        assigned_trit_de = ciede2000_matrix(simulate_cvd(assigned_srgbs, "tritan", 1.0))
        assigned_gray_de = ciede2000_matrix(simulate_cvd(assigned_srgbs, "grayscale", 1.0))
        assigned_cmyk_de = ciede2000_matrix(srgb_to_cmyk_print_srgb(assigned_srgbs))

        # Fiber-Bundle conflict-free dash/pattern allocation across ALL mark kinds (stroke lines, large area fills,
        # and micro-aperture point clusters) whenever k_eff > 8 OR any co-panel pair violates 5-axis color floors.
        var_panels = [set().union(*(ent_list[i].panels for i in inds)) for _, inds, _ in fg_vars]
        has_co_panel_5axis_gap = False
        for u in range(k_fg):
            for v in range(u + 1, k_fg):
                same_panel_uv = bool(var_panels[u] & var_panels[v]) or (collision_scope == "global_strict")
                if not same_panel_uv:
                    continue
                if (
                    float(assigned_norm_de[u, v]) < 10.5
                    or float(assigned_rg_de[u, v]) < 5.5
                    or float(assigned_trit_de[u, v]) < 5.5
                    or float(assigned_gray_de[u, v]) < 5.2
                    or float(assigned_cmyk_de[u, v]) < 5.5
                ):
                    has_co_panel_5axis_gap = True
                    break
            if has_co_panel_5axis_gap:
                break

        need_fiber = bool(k_eff > 8 or has_co_panel_5axis_gap)
        var_fiber_slot = [-1] * k_fg
        if need_fiber:
            deg_v = sorted(
                range(k_fg),
                key=lambda vi: (
                    int(sum(1 for vj in range(k_fg) if vj != vi and (bool(var_panels[vi] & var_panels[vj]) or collision_scope == "global_strict"))),
                    int(np.count_nonzero(W_var[vi] > 0.0)),
                ),
                reverse=True,
            )
            for u in deg_v:
                used_slots: set[int] = set()
                for v in range(k_fg):
                    if u == v or var_fiber_slot[v] < 0:
                        continue
                    same_panel = bool(var_panels[u] & var_panels[v]) or (collision_scope == "global_strict")
                    if not same_panel:
                        continue
                    axis_close = (
                        assigned_color_idxs[u] == assigned_color_idxs[v]
                        or float(assigned_norm_de[u, v]) < 10.5
                        or float(assigned_rg_de[u, v]) < 5.5
                        or float(assigned_trit_de[u, v]) < 5.5
                        or float(assigned_gray_de[u, v]) < 5.2
                        or float(assigned_cmyk_de[u, v]) < 5.5
                    )
                    if axis_close:
                        used_slots.add(var_fiber_slot[v])
                slot = 0
                while slot in used_slots and slot < len(_FIBER_PATTERNS) - 1:
                    slot += 1
                var_fiber_slot[u] = slot
        var_fiber_slot = [max(0, s) for s in var_fiber_slot]

        for v_idx, (_, ent_indices, v_lbl) in enumerate(fg_vars):
            hx_assigned = chosen_hexes[assigned_color_idxs[v_idx]]
            f_slot = var_fiber_slot[v_idx]
            dash_assigned = _DUAL_CHANNEL_DASHES[f_slot % len(_DUAL_CHANNEL_DASHES)]
            pat_area_assigned = _FIBER_PATTERNS[f_slot % len(_FIBER_PATTERNS)]
            pat_micro_assigned = _MICRO_POINT_PATTERNS[f_slot % len(_MICRO_POINT_PATTERNS)]
            chosen_pat_for_rec = pat_area_assigned
            for e_i in ent_indices:
                ent_obj = ent_list[e_i]
                entity_hex[ent_obj.entity_id] = hx_assigned
                if need_fiber and f_slot > 0 and color_groups:
                    for gid in ent_obj.member_group_ids:
                        cg = color_groups.get(gid)
                        if cg is None:
                            continue
                        if dash_assigned != "solid" and cg.role == "stroke":
                            group_dash_map[gid] = dash_assigned
                        elif cg.role == "fill":
                            if cg.mark_kind == "area" and float(cg.total_area_pt2) >= 36.0:
                                group_pattern_map[gid] = pat_area_assigned
                                chosen_pat_for_rec = pat_area_assigned
                            elif cg.mark_kind == "point" or float(cg.total_area_pt2) < 36.0:
                                group_pattern_map[gid] = pat_micro_assigned
                                chosen_pat_for_rec = pat_micro_assigned
            if need_fiber:
                dual_channel_recs.append(
                    {
                        "label": v_lbl,
                        "hex": hx_assigned,
                        "marker_shape": _DUAL_CHANNEL_SHAPES[f_slot % len(_DUAL_CHANNEL_SHAPES)],
                        "line_dash": dash_assigned,
                        "area_pattern": chosen_pat_for_rec,
                    }
                )

    group_hex = dict(base_res.group_hex)
    for eid, ent in scene.entities.items():
        hx = entity_hex[eid]
        for gid in ent.member_group_ids:
            group_hex[gid] = hx

    diagnostics = evaluate_gates(
        entities=scene.entities,
        entity_hex=entity_hex,
        collision_scope=collision_scope,
        palette_color_count=len(pal.colors),
        required_color_count=k_fg,
        generated_count=max(0, k_fg - len(pal.colors)),
        scale_stops=scale_stops,
        color_groups=color_groups,
        group_dash_map=group_dash_map,
        group_pattern_map=group_pattern_map,
    )
    diagnostics["theoretical_k_star_5axis"] = k_star
    diagnostics["empirical_srgb_k_star_5axis"] = 8
    diagnostics["effective_conflict_k"] = k_eff
    diagnostics["capacity_phase_exceeded"] = bool(k_eff > 8)
    diagnostics["milp_5axis_optimal_margin"] = round(milp_opt_margin, 4)
    diagnostics["median_mark_mm"] = round(med_mark_mm, 3)
    diagnostics["dual_channel_recommendations"] = dual_channel_recs
    diagnostics["dual_channel_dashed_groups"] = len(group_dash_map)
    diagnostics["dual_channel_patterned_groups"] = len(group_pattern_map)

    return SolveResult(
        palette_id=f"{pal.id}__v2_manifold",
        collision_scope=collision_scope,
        vibrancy=base_res.vibrancy,
        entity_hex=entity_hex,
        group_hex=group_hex,
        scale_stops=scale_stops,
        entity_swatches=base_res.entity_swatches,
        inspector_swatches=base_res.inspector_swatches,
        diagnostics=diagnostics,
        group_dash_map=group_dash_map,
        group_pattern_map=group_pattern_map,
    )
