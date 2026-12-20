"""Gate G0: Domain-Agnostic Raw Experimental Evidence Shield.

Implements conservative Fail-Closed classification on all embedded 2D raster images across
biomedicine, physical/materials science, chemistry, earth/climate/astronomy, and engineering
so physical/observational evidence is 100% SHA-256 byte-locked while coupled colorbars and
strictly proven 1D-manifold quantitative heatmaps are unlocked for lossless LUT remapping.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from .color_science import (
    compute_raster_texture_metrics,
    extract_1d_lut_from_strip,
    oklab_to_oklch,
    srgb01_to_hex,
    srgb_to_oklab,
    test_2d_image_1d_manifold,
)
from .ir import EvidenceRegion


@dataclass(frozen=True)
class G0ConformalConfig:
    """Calibrated Fail-Closed thresholds for domain-agnostic Mondrian Conformal Risk Control (G0-CRC).

    References:
    - Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2024). Conformal Risk Control. ICLR.
    - Vovk, V., Gammerman, A., & Shafer, G. (2005). Algorithmic Learning in a Random World (Mondrian Conformal).
    """

    colorbar_min_major_px: int = 24
    colorbar_min_disp_aspect: float = 2.8
    heatmap_min_side_px: int = 24
    heatmap_min_area_px: int = 1024
    coupled_manifold_p95_max: float = 0.026
    intrinsic_manifold_p95_max: float = 0.0078
    intrinsic_min_unique_q64: int = 16
    intrinsic_max_knot_step: float = 0.14
    achromatic_c_p95_max: float = 0.028
    darkfield_dark_frac_min: float = 0.42
    conformal_nonconformity_max: float = 0.0078
    max_transverse_sheet_p90: float = 0.024
    uncoupled_max_laplacian_hf: float = 0.88


DEFAULT_G0_CONFIG = G0ConformalConfig()

_BLOT_KEYWORDS = (
    "kda",
    "mw",
    "gapdh",
    "actin",
    "b-actin",
    "β-actin",
    "tubulin",
    "vinculin",
    "histone",
    "hsp90",
    "ponceau",
    "coomassie",
    "blot",
    "ip:",
    "ib:",
    "lysate",
)

_FLUOR_KEYWORDS = (
    "dapi",
    "hoechst",
    "gfp",
    "rfp",
    "egfp",
    "mcherry",
    "cy3",
    "cy5",
    "fitc",
    "tritc",
    "alexa",
    "merge",
    "rnascope",
    "codex",
)

_HISTOLOGY_KEYWORDS = (
    "h&e",
    "ihc",
    "histolog",
    "masson",
    "eosin",
    "hematoxylin",
    "biopsy",
    "pathology",
)


def classify_raster_object(
    xobject_name: str,
    panel_id: str,
    bbox: tuple[float, float, float, float],
    rgb01: np.ndarray,
    raw_stream_bytes: bytes,
    nearby_texts: Sequence[str],
    known_colorbar_luts: Iterable[np.ndarray] = (),
    config: G0ConformalConfig | None = None,
) -> tuple[EvidenceRegion, np.ndarray | None, bool, float]:
    """Classify a decoded (H, W, 3) [0,1] PDF/SVG raster image under domain-agnostic Gate G0.

    Returns:
        (EvidenceRegion, extracted_lut_if_colorbar_or_1d_heatmap, is_diverging, midpoint_t)
    """
    cfg = config or DEFAULT_G0_CONFIG
    h, w, _ = rgb01.shape
    sha = hashlib.sha256(raw_stream_bytes).hexdigest()
    joined_txt = " ".join(t.lower() for t in nearby_texts)

    bx0, by0, bx1, by1 = bbox
    disp_w = max(1e-3, abs(bx1 - bx0))
    disp_h = max(1e-3, abs(by1 - by0))
    disp_aspect = max(disp_w / disp_h, disp_h / disp_w)
    px_minor = min(h, w)
    px_major = max(h, w)
    pixel_area = float(h * w)

    # 1. Verified 1D Colorbar Strip: narrow display/pixel geometry with smooth 1D gradient
    if px_major >= cfg.colorbar_min_major_px and disp_aspect >= cfg.colorbar_min_disp_aspect and (
        (px_minor <= 12 and px_major >= cfg.colorbar_min_major_px)
        or (disp_aspect >= 4.2 and px_minor <= 64 and px_major >= 32)
    ):
        cross_std = float(rgb01.std(axis=1).mean() if h >= w else rgb01.std(axis=0).mean())
        profile = rgb01.mean(axis=1 if h >= w else 0)
        major_span = float(np.ptp(profile, axis=0).max())
        max_step_srgb = (
            float(np.linalg.norm(np.diff(profile, axis=0), axis=1).max()) if len(profile) >= 2 else 1.0
        )
        if cross_std < 0.035 and major_span > 0.08 and max_step_srgb < 0.35:
            lut, is_div, mid_t = extract_1d_lut_from_strip(rgb01, n=256)
            return (
                EvidenceRegion(
                    region_id=f"ev_{xobject_name.lstrip('/')}",
                    xobject_name=xobject_name,
                    panel_id=panel_id,
                    bbox=bbox,
                    width_px=w,
                    height_px=h,
                    mutability="class3_symbolic_mutable",
                    subtype_label="colorbar_strip",
                    sha256_original=sha,
                    reason="1D monotonic gradient colorbar strip (Coupled Colorbar); remapped in lockstep with continuous data",
                    physical_class="colorbar_strip",
                    g0_features={
                        "pixel_area": pixel_area,
                        "aspect_ratio": round(disp_aspect, 3),
                        "cross_std": round(cross_std, 5),
                        "major_span": round(major_span, 5),
                        "max_step_srgb": round(max_step_srgb, 5),
                        "conformal_nonconformity": 0.0,
                    },
                ),
                lut,
                is_div,
                mid_t,
            )

    # 2. O(1) Micro-Raster Short-Circuit: lock tiny symbol/tile/icon fragments without OKLab/PCA cost
    if px_minor < 24 or (h * w) < 625:
        return (
            EvidenceRegion(
                region_id=f"ev_{xobject_name.lstrip('/')}",
                xobject_name=xobject_name,
                panel_id=panel_id,
                bbox=bbox,
                width_px=w,
                height_px=h,
                mutability="class0_sacrosanct_evidence",
                subtype_label="micro_raster_fragment",
                sha256_original=sha,
                reason="Micro-raster symbol/tile fragment (<24 px or <625 px²); locked byte-identical under Fail-Closed Gate G0",
                physical_class="micro_raster_fragment",
                g0_features={
                    "pixel_area": pixel_area,
                    "aspect_ratio": round(disp_aspect, 3),
                    "conformal_nonconformity": 1.0,
                },
            ),
            None,
            False,
            0.5,
        )

    # 3. Domain-agnostic OKLab chromaticity + 2D spatial texture statistics
    flat = rgb01.reshape(-1, 3)
    if len(flat) > 8192:
        sampled = flat[:: max(1, len(flat) // 8192)][:8192]
    else:
        sampled = flat

    labs = srgb_to_oklab(sampled)
    lchs = oklab_to_oklch(labs)
    L_vals, C_vals = lchs[:, 0], lchs[:, 1]
    c_p95 = float(np.percentile(C_vals, 95))
    dark_frac = float(np.mean(L_vals < 0.18))
    bright_c_p98 = float(np.percentile(C_vals, 98))
    tex = compute_raster_texture_metrics(rgb01)
    base_features: dict[str, float] = {
        "pixel_area": pixel_area,
        "aspect_ratio": round(disp_aspect, 3),
        "chroma_p95": round(c_p95, 5),
        "dark_frac": round(dark_frac, 5),
        "bright_chroma_p98": round(bright_c_p98, 5),
        "spatial_grad_entropy": tex["spatial_grad_entropy"],
        "grad_p90": tex["grad_p90"],
        "laplacian_hf_ratio": tex.get("laplacian_hf_ratio", 0.0),
    }

    # 4. Achromatic Micrograph / Gel / SEM / TEM / AFM / Western Blot (Class 0 Sacrosanct)
    has_blot_kw = any(kw in joined_txt for kw in _BLOT_KEYWORDS)
    if c_p95 < cfg.achromatic_c_p95_max or (has_blot_kw and c_p95 < 0.045):
        sub_lbl = "western_blot_or_gel" if has_blot_kw else "achromatic_micrograph_or_gel"
        return (
            EvidenceRegion(
                region_id=f"ev_{xobject_name.lstrip('/')}",
                xobject_name=xobject_name,
                panel_id=panel_id,
                bbox=bbox,
                width_px=w,
                height_px=h,
                mutability="class0_sacrosanct_evidence",
                subtype_label=sub_lbl,
                sha256_original=sha,
                reason="Achromatic micrograph/gel/EM raw evidence (Gate G0: 100% SHA-256 byte-locked)",
                physical_class="achromatic_micrograph_or_gel",
                g0_features={**base_features, "conformal_nonconformity": 1.0, "decision_code": 0.0},
            ),
            None,
            False,
            0.5,
        )

    # 5. Dark-Field Multichannel Imagery / Fluorescence / Astronomical Field (Class 1 Locked by Default)
    has_fluor_kw = any(kw in joined_txt for kw in _FLUOR_KEYWORDS)
    if (dark_frac > cfg.darkfield_dark_frac_min and bright_c_p98 > 0.14) or (
        has_fluor_kw and dark_frac > 0.25
    ):
        bright = sampled[L_vals > 0.25]
        rg_conflict = False
        if len(bright) > 20:
            red_dom = np.mean((bright[:, 0] > 0.45) & (bright[:, 1] < 0.22) & (bright[:, 2] < 0.22))
            grn_dom = np.mean((bright[:, 1] > 0.45) & (bright[:, 0] < 0.22) & (bright[:, 2] < 0.22))
            rg_conflict = bool(red_dom > 0.02 and grn_dom > 0.02)
        sub_lbl = "fluorescence_microscopy" if has_fluor_kw else "darkfield_multichannel_imagery"
        return (
            EvidenceRegion(
                region_id=f"ev_{xobject_name.lstrip('/')}",
                xobject_name=xobject_name,
                panel_id=panel_id,
                bbox=bbox,
                width_px=w,
                height_px=h,
                mutability="class1_fluorescence_lut",
                subtype_label=sub_lbl,
                sha256_original=sha,
                can_linear_cvd_lut=rg_conflict,
                reason=(
                    "Dark-field multichannel imagery (byte-locked by default; red+green overlap detected for optional linear CVD channel matrix)"
                    if rg_conflict
                    else "Dark-field multichannel imagery (Gate G0 byte-locked by default to preserve intensity linearity)"
                ),
                physical_class="darkfield_multichannel_imagery",
                g0_features={**base_features, "conformal_nonconformity": 1.0, "decision_code": 0.0},
            ),
            None,
            False,
            0.5,
        )

    # 6. Proven 1D-Manifold Quantitative Heatmap (Class 3 Mutable, Strictly Mondrian Conformal-Gated)
    manifold_p95 = 1.0
    dct_interior_p95 = 1.0
    transverse_sheet_p90 = 1.0
    unique_q64 = 0
    max_knot_step = 1.0
    is_ambiguous_abstain = False
    lap_hf = float(tex.get("laplacian_hf_ratio", 0.0))

    if px_minor >= cfg.heatmap_min_side_px and (h * w) >= cfg.heatmap_min_area_px:
        manifold = test_2d_image_1d_manifold(rgb01, reference_luts=known_colorbar_luts)
        manifold_p95 = float(manifold.ortho_residual_p95)
        dct_interior_p95 = float(manifold.dct_interior_p95)
        transverse_sheet_p90 = float(manifold.transverse_sheet_p90)
        unique_q64 = int(manifold.unique_quantized)
        max_knot_step = float(manifold.max_knot_step)

        coupled_ok = bool(
            manifold.matched_reference_lut
            and manifold_p95 <= cfg.coupled_manifold_p95_max
            and transverse_sheet_p90 <= cfg.max_transverse_sheet_p90
        )
        intrinsic_ok = bool(
            not manifold.matched_reference_lut
            and manifold.is_1d_manifold
            and manifold_p95 <= min(cfg.intrinsic_manifold_p95_max, cfg.conformal_nonconformity_max)
            and transverse_sheet_p90 <= cfg.max_transverse_sheet_p90
            and lap_hf <= cfg.uncoupled_max_laplacian_hf
            and c_p95 >= 0.055
            and unique_q64 >= cfg.intrinsic_min_unique_q64
            and max_knot_step <= cfg.intrinsic_max_knot_step
        )
        if coupled_ok or intrinsic_ok:
            return (
                EvidenceRegion(
                    region_id=f"ev_{xobject_name.lstrip('/')}",
                    xobject_name=xobject_name,
                    panel_id=panel_id,
                    bbox=bbox,
                    width_px=w,
                    height_px=h,
                    mutability="class3_symbolic_mutable",
                    subtype_label="heatmap_raster_1d",
                    sha256_original=sha,
                    reason=(
                        f"Verified 1D chromatic manifold quantitative heatmap (residual p95={manifold_p95:.3f}); "
                        "unlocked for lossless LUT remapping"
                    ),
                    physical_class="quantitative_heatmap_1d",
                    g0_features={
                        **base_features,
                        "manifold_p95": round(manifold_p95, 5),
                        "dct_interior_p95": round(dct_interior_p95, 5),
                        "transverse_sheet_p90": round(transverse_sheet_p90, 5),
                        "unique_q64": float(unique_q64),
                        "max_knot_step": round(max_knot_step, 5),
                        "conformal_nonconformity": round(manifold_p95, 5),
                        "decision_code": 1.0,
                    },
                ),
                manifold.lut_srgb,
                manifold.is_diverging,
                manifold.midpoint_t,
            )
        # Borderline 1D-like / 3D Phong-shaded / uncoupled high-speckle pseudocolor -> Conservative Abstain-to-Lock
        is_ambiguous_abstain = bool(manifold_p95 <= 0.045)

    # 7. Fail-Closed Default -> Class 0 Natural / Multi-Stain / Specimen / Satellite / Abstain-Locked Imagery
    chromatic = sampled[C_vals > 0.035]
    stain_hexes: list[str] = []
    if len(chromatic) >= 30:
        c_labs = srgb_to_oklab(chromatic)
        c_hues = oklab_to_oklch(c_labs)[:, 2]
        med_h = float(np.median(c_hues))
        mask_a = np.abs(((c_hues - med_h + 180.0) % 360.0) - 180.0) <= 60.0
        if np.any(mask_a):
            stain_hexes.append(srgb01_to_hex(chromatic[mask_a].mean(axis=0)))
        if np.any(~mask_a):
            stain_hexes.append(srgb01_to_hex(chromatic[~mask_a].mean(axis=0)))

    has_histology_kw = any(kw in joined_txt for kw in _HISTOLOGY_KEYWORDS)
    sub_lbl = "histology_or_specimen_photo" if has_histology_kw else "natural_or_multistain_image"
    reason_str = (
        "Ambiguous pseudocolor / 3D-shaded / uncoupled raster safely abstained & byte-locked under Mondrian G0-CRC"
        if is_ambiguous_abstain
        else "Natural/multi-stain/observational image (locked byte-identical under Fail-Closed Gate G0; dominant colors extracted as vector obstacle guard)"
    )
    return (
        EvidenceRegion(
            region_id=f"ev_{xobject_name.lstrip('/')}",
            xobject_name=xobject_name,
            panel_id=panel_id,
            bbox=bbox,
            width_px=w,
            height_px=h,
            mutability="class0_sacrosanct_evidence",
            subtype_label=sub_lbl,
            sha256_original=sha,
            dominant_stain_hex=stain_hexes,
            reason=reason_str,
            physical_class="natural_or_multistain_image",
            g0_features={
                **base_features,
                "manifold_p95": round(manifold_p95, 5),
                "dct_interior_p95": round(dct_interior_p95, 5),
                "transverse_sheet_p90": round(transverse_sheet_p90, 5),
                "unique_q64": float(unique_q64),
                "max_knot_step": round(max_knot_step, 5),
                "conformal_nonconformity": round(manifold_p95, 5),
                "decision_code": 0.5 if is_ambiguous_abstain else 0.0,
            },
        ),
        None,
        False,
        0.5,
    )


def calibrate_mondrian_g0_crc(
    calibration_records: Sequence[dict[str, Any]],
    alpha: float = 0.01,
    default_cap: float = 0.015,
) -> dict[str, Any]:
    """Calibrate Mondrian group-conditional Conformal Risk Control thresholds (Angelopoulos et al., ICLR 2024).

    Anti-Circularity Law: Every calibration record MUST provide an explicit `external_y_is_physical` boolean
    and non-empty `ground_truth_provenance` (never derived from `physical_class` or `mutability`).
    """
    if not calibration_records:
        raise ValueError("Calibration set cannot be empty.")

    strata_scores: dict[str, list[float]] = defaultdict(list)
    all_phys_scores: list[float] = []

    for rec in calibration_records:
        if "external_y_is_physical" not in rec or not str(rec.get("ground_truth_provenance", "")).strip():
            raise ValueError(
                "Anti-Circularity Violation: calibration record missing `external_y_is_physical` or `ground_truth_provenance`."
            )
        if not bool(rec["external_y_is_physical"]):
            continue
        score = float(rec.get("manifold_p95", 1.0))
        stratum = str(rec.get("mondrian_stratum") or rec.get("domain") or "global")
        strata_scores[stratum].append(score)
        all_phys_scores.append(score)

    if not all_phys_scores:
        raise ValueError("Calibration set contains zero external physical-evidence examples.")

    def _finite_sample_lower_bound(vals: list[float]) -> float:
        arr = np.sort(np.asarray(vals, dtype=np.float64))
        n = len(arr)
        # Finite-sample CRC conservative lower order statistic: floor((n + 1) * alpha) - 1
        idx = int(math.floor((n + 1) * alpha)) - 1
        if idx < 0:
            # When n < 1/alpha - 1, bound conservatively below minimum observed physical residual
            return float(min(default_cap, max(0.004, arr[0] * 0.85)))
        return float(min(default_cap, arr[idx]))

    global_tau = _finite_sample_lower_bound(all_phys_scores)
    mondrian_tau = {st: _finite_sample_lower_bound(vs) for st, vs in sorted(strata_scores.items())}
    conservative_tau = min([global_tau, *mondrian_tau.values()]) if mondrian_tau else global_tau

    return {
        "alpha": alpha,
        "n_calibration_total": len(calibration_records),
        "n_calibration_physical": len(all_phys_scores),
        "global_tau": round(global_tau, 6),
        "mondrian_strata_tau": {k: round(v, 6) for k, v in mondrian_tau.items()},
        "operational_conservative_tau": round(conservative_tau, 6),
    }


def _srgb_to_linear_rgb(rgb01: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(rgb01, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_rgb_to_srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def test_fluorescence_bijective_identifiability(rgb01: np.ndarray) -> dict[str, Any]:
    """Necessary & sufficient Rank-2 orthogonality check for bijective Red+Green -> Magenta+Green remapping.

    Hardened for DCT 8x8 JPEG 4:2:0 chroma-bleed tolerance and burned-in achromatic white overlays
    (e.g. white scalebars, ROI frames, A/B/C labels occupying <= 5% of frame) while strictly blocking
    genuine 3-channel (e.g. DAPI/CFP nuclear blue), already Magenta+Green, and brightfield images:
      1. Darkfield background occupies >= 35% of pixels;
      2. Achromatic white annotations `(min(R,G,B) >= 0.45) & (max-min <= 0.15)` occupy <= 5%;
      3. Blue-dominant pixels `(B > 0.045) & (B > 1.15 * max(R, G))` <= 0.20% unmasked;
      4. Over non-annotation pixels, `p995(max(0, B - 0.10 * max(R, G)))` <= 0.030 (`p995_b <= 0.075`);
      5. Both Red and Green channels carry emitter signal (`p995_R >= 0.12` and `p995_G >= 0.12`);
      6. Sensor saturation fraction among non-annotation active pixels is <= 3.5%.
    """
    arr = np.clip(np.asarray(rgb01, dtype=np.float64), 0.0, 1.0)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size < 300:
        return {"identifiable": False, "reason": "invalid_shape"}
    lin = _srgb_to_linear_rgb(arr)
    R, G, B = lin[..., 0], lin[..., 1], lin[..., 2]
    max_c = np.maximum.reduce([R, G, B])
    min_c = np.minimum.reduce([R, G, B])
    rg_max = np.maximum(R, G)
    dark_frac = float(np.mean(max_c < 0.04))
    achrom_white = (min_c >= 0.45) & ((max_c - min_c) <= 0.15)
    achrom_frac = float(np.mean(achrom_white))
    fluor_mask = ~achrom_white
    if not np.any(fluor_mask):
        fluor_mask = np.ones_like(R, dtype=bool)
    p995_r = float(np.percentile(R[fluor_mask], 99.5))
    p995_g = float(np.percentile(G[fluor_mask], 99.5))
    p995_b = float(np.percentile(B[fluor_mask], 99.5))
    b_dom_frac = float(np.mean((B > 0.045) & (B > 1.15 * rg_max)))
    b_excess = np.maximum(0.0, B - 0.10 * rg_max)
    p995_b_excess = float(np.percentile(b_excess[fluor_mask], 99.5))
    active = (rg_max > 0.06) & fluor_mask
    sat_frac = float(np.mean(rg_max[active] >= 0.995)) if np.any(active) else 0.0
    rg_active_pixels = int(np.sum((R > 0.08) & (G > 0.08) & fluor_mask))
    identifiable = bool(
        dark_frac >= 0.35
        and achrom_frac <= 0.05
        and b_dom_frac <= 0.002
        and p995_b_excess <= 0.030
        and p995_b <= 0.075
        and p995_r >= 0.12
        and p995_g >= 0.12
        and sat_frac <= 0.035
        and rg_active_pixels >= 10
    )
    if not identifiable:
        if b_dom_frac > 0.002 or p995_b_excess > 0.030 or p995_b > 0.075:
            reason = f"blue_channel_occupied(b_dom={b_dom_frac:.4f},exc={p995_b_excess:.3f},p995_B={p995_b:.3f})"
        elif dark_frac < 0.35 or achrom_frac > 0.05:
            reason = f"not_darkfield(dark_frac={dark_frac:.2f},achrom={achrom_frac:.2f})"
        elif sat_frac > 0.035:
            reason = f"saturated_clipping(frac={sat_frac:.3f}>0.035)"
        else:
            reason = "insufficient_dual_red_green_signal"
    else:
        reason = "rank2_orthogonal_bijective_pass"
    return {
        "identifiable": identifiable,
        "dark_frac": round(dark_frac, 4),
        "p995_r": round(p995_r, 4),
        "p995_g": round(p995_g, 4),
        "p995_b": round(p995_b, 4),
        "p995_b_excess": round(p995_b_excess, 4),
        "b_dominant_frac": round(b_dom_frac, 5),
        "achromatic_overlay_frac": round(achrom_frac, 4),
        "saturated_frac": round(sat_frac, 4),
        "reason": reason,
    }


def apply_bijective_fluorescence_lut(rgb01: np.ndarray) -> np.ndarray:
    """Apply exact bijective linear photon map (R, G, 0) -> (R, G, R) [Red+Green -> Magenta+Green; Overlap -> White]."""
    lin = _srgb_to_linear_rgb(rgb01)
    R, G, B = lin[..., 0], lin[..., 1], lin[..., 2]
    out_lin = np.stack([R, G, np.clip(R + 0.0 * B, 0.0, 1.0)], axis=-1)
    return _linear_rgb_to_srgb(out_lin)


# ---------------------------------------------------------------------------
# Danqing v3.2.0 Graphic Semantic Honesty Oracles
# ---------------------------------------------------------------------------
_CONFIRMED_LABEL_RE = re.compile(
    r"(?i)\b(?:confirm(?:ed|s|ing)?|validat(?:ed|es|ing)?|replicat(?:ed|es|ing)?|concordant|reproduced)\b"
)
_OPPOSITE_DISCLOSURE_RE = re.compile(
    r"(?i)(?:\bopp\.?\b|\bopposite\b|\breversed?\b|\binverted?\b|\brefuted\b|\bdiscordant\b|\bnot\s+confirmed\b)"
)
_POSITIVE_CONFIRM_COLOR_RE = re.compile(
    r"(?i)(?:^green$|^#009e73$|^#2a9d8f$|^#1b9e77$|^#2ca02c$|^#16a34a$|^#10b981$|^#22c55e$|"
    r"^#2b59c3$|^#1f77b4$|^#4f9a8a$|^#1e4d45$|^#3e8478$|^#4a749f$|^#3b7a57$|^#00a087$|^#3c5488$|"
    r"^blue$|^teal$|^emerald$)"
)
_NEG_CONTROL_LABEL_RE = re.compile(
    r"(?i)(?:\(\s*ctrl\s*\)|\bneg(?:ative)?\.?\s*ctrl\b|\bnegative\s+control\b|\bspecificity\s+control\b|\bnull\s+control\b|\bexpected\s+null\b)"
)
_PREREG_PRIMARY_ROLE_RE = re.compile(
    r"(?i)(?:\bprimary\b|\bfamily[_ -]?a\b|\bheadline\b|\bexpected_sign\b|\bpreregistered\b|\bdiscovery_primary\b)"
)


def audit_table_polarity_and_control_honesty(
    rows: list[dict[str, Any]],
    *,
    plot_labels: dict[str, str] | None = None,
    plot_colors: dict[str, str] | None = None,
    source_name: str = "table",
) -> list[dict[str, Any]]:
    """Verify upstream Expected_Sign / Sign_Match / Verdict / Role against plotted labels & colors."""
    findings: list[dict[str, Any]] = []
    p_labels = plot_labels or {}
    p_colors = plot_colors or {}

    for idx, raw_row in enumerate(rows, start=2):
        low = {str(k).strip().lower(): v for k, v in raw_row.items() if k is not None}
        feat = str(
            low.get("feature")
            or low.get("gene")
            or low.get("biomarker")
            or low.get("marker")
            or low.get("axis")
            or low.get("signature")
            or low.get("name")
            or f"row_{idx}"
        ).strip()
        sign_match = str(low.get("sign_match") or "").strip().lower()
        verdict = str(
            low.get("verdict")
            or low.get("final_verdict")
            or low.get("sap_v1_1_verdict")
            or low.get("sap_verdict")
            or low.get("scorecard_verdict")
            or low.get("status")
            or ""
        ).strip()
        role = str(
            low.get("role")
            or low.get("family")
            or low.get("hypothesis_family")
            or low.get("analysis_status")
            or low.get("tier")
            or ""
        ).strip()
        exp_sign_raw = low.get("expected_sign")
        eff_raw = (
            low.get("effect")
            if low.get("effect") is not None
            else low.get(
                "pooled_hedges_g_r_vs_nr",
                low.get("pooled_hedges_g", low.get("headline_g", low.get("hedges_g", low.get("effect_size", low.get("beta", low.get("log2fc", low.get("rho"))))))),
            )
        )
        is_opposite = False
        if sign_match in {"false", "0", "no", "f", "mismatch", "opposite"}:
            is_opposite = True
        if re.search(r"(?i)refuted_opposite|opposite_sign|sign_mismatch|inverted", verdict):
            is_opposite = True
        try:
            if exp_sign_raw is not None and eff_raw is not None:
                es = float(exp_sign_raw)
                ef = float(eff_raw)
                if es != 0.0 and ef != 0.0 and (es * ef < 0.0):
                    is_opposite = True
        except (TypeError, ValueError):
            pass

        plbl = str(p_labels.get(feat, low.get("plot_label", "")) or "").strip()
        pcol = str(p_colors.get(feat, low.get("plot_color", "")) or "").strip()

        if is_opposite:
            painted_confirmed = bool(_CONFIRMED_LABEL_RE.search(plbl) and not _OPPOSITE_DISCLOSURE_RE.search(plbl))
            painted_pos_col = bool(pcol and _POSITIVE_CONFIRM_COLOR_RE.match(pcol) and not _OPPOSITE_DISCLOSURE_RE.search(plbl))
            if painted_confirmed or painted_pos_col:
                findings.append(
                    {
                        "rule_code": "OPPOSITE_POLARITY_PAINTED_AS_CONFIRMED",
                        "severity": "CRITICAL",
                        "line": idx,
                        "file": source_name,
                        "feature": feat,
                        "detail": (
                            f"Feature '{feat}' has opposite polarity (Sign_Match={sign_match or 'FALSE'}, "
                            f"Verdict='{verdict}') yet is plotted with confirmation label/color "
                            f"(label='{plbl}', color='{pcol}') without explicit 'opp.' warning."
                        ),
                    }
                )

        is_prereg_primary = bool(
            _PREREG_PRIMARY_ROLE_RE.search(role)
            or (exp_sign_raw is not None and str(exp_sign_raw).strip() not in {"", "0", "NA", "nan", "None"})
        )
        if is_prereg_primary and _NEG_CONTROL_LABEL_RE.search(plbl):
            findings.append(
                {
                    "rule_code": "RETROACTIVE_CONTROL_HARKING",
                    "severity": "CRITICAL",
                    "line": idx,
                    "file": source_name,
                    "feature": feat,
                    "detail": (
                        f"Preregistered/primary feature '{feat}' (role='{role or 'Expected_Sign'}') "
                        f"was retroactively relabeled as control '{plbl}' in plot."
                    ),
                }
            )
    return findings


def audit_cutpoint_consistency(
    cutpoint_records: list[dict[str, Any]],
    *,
    source_name: str = "figure",
) -> list[dict[str, Any]]:
    """Detect undisclosed cutpoint_id or subject_group_map_sha256 switches across panels/figures."""
    findings: list[dict[str, Any]] = []
    if len(cutpoint_records) < 2:
        return findings

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in cutpoint_records:
        coh = str(rec.get("cohort") or "_shared_").strip().lower()
        met = str(rec.get("metric") or "_shared_").strip().lower()
        grouped.setdefault((coh, met), []).append(rec)

    for (coh, met), recs in grouped.items():
        if len(recs) < 2:
            continue
        if any(bool(r.get("disclosed")) for r in recs):
            continue
        sigs: list[tuple[str, str, str]] = []
        for r in recs:
            cp_id = str(r.get("cutpoint_id") or r.get("cutpoint_method") or "").strip().lower()
            cp_val = str(r.get("cutpoint_value") if r.get("cutpoint_value") is not None else "").strip().lower()
            s_sha = str(r.get("subject_group_map_sha256") or "").strip().lower()
            if cp_id or cp_val or s_sha:
                sigs.append((cp_id, cp_val, s_sha))
        if len(set(sigs)) >= 2:
            panels = [str(r.get("panel_tag") or r.get("file") or f"ax_{r.get('ax_index', '?')}") for r in recs]
            findings.append(
                {
                    "rule_code": "UNDISCLOSED_CROSS_PANEL_CUTPOINT_SWITCH",
                    "severity": "CRITICAL",
                    "file": source_name,
                    "cohort": coh,
                    "metric": met,
                    "panels": panels,
                    "signatures": [list(s) for s in sorted(set(sigs))],
                    "detail": (
                        f"Undisclosed cutpoint or subject-group assignment switch across panels {panels} "
                        f"for ({coh}, {met}): distinct (cutpoint_id, value, group_map_sha256)={sorted(set(sigs))}."
                    ),
                }
            )
    return findings


_COHORT_ENTITY_RE = re.compile(
    r"(?i)(?:^|[^a-z0-9])(GSE\d{4,}|TCGA[-_][A-Z0-9]{2,8}|ZENODO\d{4,}|HRA\d{4,}|PRJNA\d{4,}|IMBRAVE150|HIMALAYA)(?:$|[^a-z0-9])"
)


def audit_vacuous_bind_claims(
    canvas_manifest: dict[str, Any],
    *,
    source_name: str = "figure",
) -> list[dict[str, Any]]:
    """Detect bind_claim() calls attached to axes with no plotted primitives or unplotted cohort entities (v3.3.0)."""
    findings: list[dict[str, Any]] = []
    if not isinstance(canvas_manifest, dict):
        return findings
    src = str(canvas_manifest.get("output_file") or source_name)
    all_canvas_txt = " ".join(str(s) for s in (canvas_manifest.get("canvas_strings") or [])).upper()

    for ag in canvas_manifest.get("axes_geometries") or []:
        if not isinstance(ag, dict):
            continue
        claims = ag.get("claim_handles") or []
        if not claims:
            continue
        ax_idx = ag.get("ax_index", 0)
        ax_strings = list(ag.get("ax_strings") or [])
        ticks = ag.get("tick_labels") or {}
        ax_blob = " ".join(
            [str(s) for s in ax_strings]
            + [str(t) for t in (ticks.get("x") or [])]
            + [str(t) for t in (ticks.get("y") or [])]
        ).upper()
        n_prims = (
            len(ag.get("scatter_series") or [])
            + len(ag.get("line_series") or [])
            + len(ag.get("bar_series") or [])
        )
        # Collect plotted numeric coordinates on this axis
        plotted_vals: list[float] = []
        for s in ag.get("scatter_series") or []:
            for pt in (s.get("points") or [])[:500]:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    for v in pt[:2]:
                        if isinstance(v, (int, float)) and math.isfinite(float(v)):
                            plotted_vals.append(float(v))
        for s in ag.get("line_series") or []:
            for pt in (s.get("points") or [])[:500]:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    for v in pt[:2]:
                        if isinstance(v, (int, float)) and math.isfinite(float(v)):
                            plotted_vals.append(float(v))
        for s in ag.get("bar_series") or []:
            for v in (s.get("values") or [])[:500]:
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    plotted_vals.append(float(v))

        for ch in claims:
            if not isinstance(ch, dict):
                continue
            cid = str(ch.get("claim_id") or "").strip()
            if not cid:
                continue
            # 1. Axes has zero plotted data primitives AND zero text annotations
            if n_prims == 0 and not ax_strings:
                findings.append(
                    {
                        "rule_code": "VACUOUS_BIND_CLAIM_ON_UNPLOTTED_ENTITY",
                        "severity": "CRITICAL",
                        "line": 1,
                        "file": src,
                        "claim_id": cid,
                        "ax_index": ax_idx,
                        "detail": (
                            f"bind_claim('{cid}') on ax[{ax_idx}] of '{src}' has zero plotted data "
                            "primitives and zero rendered text elements."
                        ),
                    }
                )
                continue
            # 2. Claim explicitly names a specific external cohort/accession not rendered anywhere on this panel
            probe_str = " ".join(
                str(ch.get(k) or "") for k in ("claim_id", "metric", "cohort", "entity_label", "label")
            )
            cohorts_in_claim = {m.group(1).upper().replace("_", "-") for m in _COHORT_ENTITY_RE.finditer(probe_str)}
            if cohorts_in_claim:
                missing_c = [
                    c for c in sorted(cohorts_in_claim)
                    if c not in ax_blob and c.replace("-", "_") not in ax_blob
                    and c not in all_canvas_txt and c.replace("-", "_") not in all_canvas_txt
                ]
                if missing_c:
                    cval = ch.get("value")
                    val_plotted = False
                    if isinstance(cval, (int, float)) and math.isfinite(float(cval)) and plotted_vals:
                        fv = float(cval)
                        val_plotted = any(abs(pv - fv) <= max(1e-3, 0.01 * abs(fv)) for pv in plotted_vals)
                    if not val_plotted:
                        findings.append(
                            {
                                "rule_code": "VACUOUS_BIND_CLAIM_ON_UNPLOTTED_ENTITY",
                                "severity": "CRITICAL",
                                "line": 1,
                                "file": src,
                                "claim_id": cid,
                                "ax_index": ax_idx,
                                "missing_entities": missing_c,
                                "detail": (
                                    f"bind_claim('{cid}') on ax[{ax_idx}] of '{src}' references unplotted cohort/entity "
                                    f"{missing_c} absent from panel labels and plotted coordinates."
                                ),
                            }
                        )
    return findings
