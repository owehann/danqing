"""Verifiable White-Box Digital Aesthetics & Art-to-Science Optimal Transport (`danqing.aesthetics`).

Provides parameter-free, domain-calibrated OKLCH perceptual observables uniting:
  1. Fine Art & Classical Pigments (area-weighted chroma-area power-law compliance,
     iso-chroma equitability, harmonic circular hue manifolds, lightness rhythm,
     substrate breathing fluency, and neon-gamut restraint).
  2. Quantitative vector scientific scenes (`ParsedPdfScene` / `SvgScene`) with exact
     entity areas, continuous colormap Bujack speed regularity, and salience-bias metrics.
  3. Reference Artwork Aesthetic DNA extraction (`StyleProfile` + Chroma-Area envelope +
     homologous sequential/diverging stops) from arbitrary CC0 artwork/photo bitmaps.
  4. White-Box Area-Aware Bipartite Optimal Transport (`linear_sum_assignment`) along
     the Aesthetics-Accessibility Pareto frontier without diagonal hatch clutter.

License: Apache-2.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import hashlib
import io
import math
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from .color_science import (
    apca_contrast,
    ciede2000_matrix,
    evaluate_colormap_bujack_metrics,
    hex_to_oklch,
    hex_to_srgb01,
    interpolate_oklch_lut,
    oklab_to_oklch,
    oklch_to_hex,
    oklch_to_oklab,
    simulate_cvd,
    srgb01_to_hex,
    srgb_to_oklab,
    wcag2_contrast,
)

if TYPE_CHECKING:
    from .solver import SolveResult
    from .style_engine import StyleProfile

# Canonical 6 orthogonal OKLCH observable names (unitless, higher = greater harmony/fluency)
AESTHETIC_DIMENSIONS: tuple[str, ...] = (
    "chroma_area_compliance",
    "isochroma_equitability",
    "hue_manifold_harmony",
    "lightness_rhythm",
    "spatial_breathing_fluency",
    "gamut_restraint",
)

# Reference physical constants for Chroma-Area Power-Law Envelope: C_i * A_i^gamma <= E_0
# (Refined empirically on World 1 + World 2 training splits in Stage 1 benchmarks; default values
# correspond to non-neon watercolor/ceramic pigment physical ceiling on normalized [0,1] canvas areas.)
# PREREGISTERED_WEIGHTS: equal 1/6 weight z-score composite when aggregating across all 6 dimensions.
DEFAULT_CA_GAMMA = 0.22
DEFAULT_CA_ENVELOPE = 0.145


def _wrap180(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def _decode_rgb_uint8(image_bytes: bytes, *, max_side: int = 512) -> np.ndarray:
    """Decode raw PNG/JPEG/WEBP bytes onto an opaque sRGB uint8 array with white compositing."""
    with Image.open(io.BytesIO(image_bytes)) as im:
        im_rgba = im.convert("RGBA")
        w, h = im_rgba.size
        scale = min(1.0, float(max_side) / float(max(w, h, 1)))
        if scale < 1.0:
            nw = max(16, int(round(w * scale)))
            nh = max(16, int(round(h * scale)))
            im_rgba = im_rgba.resize((nw, nh), Image.Resampling.LANCZOS)
        arr = np.asarray(im_rgba, dtype=np.float32) / 255.0
        alpha = arr[:, :, 3:4]
        rgb = arr[:, :, :3] * alpha + (1.0 - alpha)  # Composite over crisp #FFFFFF canvas
        return np.clip(np.round(rgb * 255.0), 0.0, 255.0).astype(np.uint8)


def _deterministic_weighted_kmeans(
    oklab_pts: np.ndarray,
    weights: np.ndarray,
    *,
    k: int = 12,
    n_iter: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic farthest-point initialized weighted k-means in OKLab space."""
    n = oklab_pts.shape[0]
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    k_eff = min(int(k), n)
    if k_eff <= 1:
        w_sum = float(np.sum(weights))
        center = np.sum(oklab_pts * weights[:, None], axis=0, keepdims=True) / max(w_sum, 1e-12)
        return center, np.array([w_sum], dtype=np.float64)

    # Deterministic k-center initialization seeded at highest weighted norm / deterministic sorted pivot
    norms = np.linalg.norm(oklab_pts[:, 1:], axis=1)
    first = int(np.argmax(norms * (0.25 + weights)))
    chosen = [first]
    min_d2 = np.sum((oklab_pts - oklab_pts[first]) ** 2, axis=1)
    for _ in range(1, k_eff):
        nxt = int(np.argmax(min_d2 * weights))
        if nxt in chosen:
            # Fallback deterministic scan
            for cand in range(n):
                if cand not in chosen:
                    nxt = cand
                    break
        chosen.append(nxt)
        d2_new = np.sum((oklab_pts - oklab_pts[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_new)

    centers = oklab_pts[chosen].copy()
    assign = np.zeros(n, dtype=np.int32)
    for _ in range(n_iter):
        d2 = np.sum((oklab_pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_assign = np.argmin(d2, axis=1)
        if np.array_equal(new_assign, assign) and _ > 0:
            break
        assign = new_assign
        for c_idx in range(k_eff):
            mask = assign == c_idx
            if np.any(mask):
                w_m = weights[mask][:, None]
                w_s = float(np.sum(w_m))
                if w_s > 1e-12:
                    centers[c_idx] = np.sum(oklab_pts[mask] * w_m, axis=0) / w_s

    cluster_w = np.zeros(k_eff, dtype=np.float64)
    for c_idx in range(k_eff):
        mask = assign == c_idx
        if np.any(mask):
            cluster_w[c_idx] = float(np.sum(weights[mask]))
    keep = cluster_w > 1e-12
    return centers[keep], cluster_w[keep]


@dataclass
class CanvasAestheticMetrics:
    """Quantitative 6D Digital Aesthetic State Vector and area-weighted OKLCH observables."""

    width_px: int
    height_px: int
    substrate_fraction: float
    chromatic_fraction: float
    n_chromatic_clusters: int
    chroma_median: float
    chroma_95: float
    area_weighted_chroma: float
    salience_bias_ratio: float
    ca_power_excess: float
    chroma_area_compliance: float
    isochroma_equitability: float
    hue_r1: float
    hue_r2: float
    hue_manifold_harmony: float
    lightness_rhythm: float
    spatial_breathing_fluency: float
    gamut_restraint: float
    neon_area_fraction: float
    phi_equal_raw: float
    cluster_hexes: list[str] = field(default_factory=list)
    cluster_areas: list[float] = field(default_factory=list)
    cluster_oklch: list[tuple[float, float, float]] = field(default_factory=list)

    def to_radar_dict(self) -> dict[str, float]:
        """Return bounded [0, 100] interpretable sub-scores across all 6 dimensions."""
        return {
            "chroma_area_compliance": round(100.0 * float(np.clip(self.chroma_area_compliance, 0.0, 1.0)), 1),
            "isochroma_equitability": round(100.0 * float(np.clip(self.isochroma_equitability, 0.0, 1.0)), 1),
            "hue_manifold_harmony": round(100.0 * float(np.clip(self.hue_manifold_harmony, 0.0, 1.0)), 1),
            "lightness_rhythm": round(100.0 * float(np.clip(self.lightness_rhythm, 0.0, 1.0)), 1),
            "spatial_breathing_fluency": round(100.0 * float(np.clip(self.spatial_breathing_fluency, 0.0, 1.0)), 1),
            "gamut_restraint": round(100.0 * float(np.clip(self.gamut_restraint, 0.0, 1.0)), 1),
        }


def extract_canvas_oklch_metrics(
    rgb_or_bytes: np.ndarray | bytes,
    *,
    max_side: int = 384,
    ca_gamma: float = DEFAULT_CA_GAMMA,
    ca_envelope: float = DEFAULT_CA_ENVELOPE,
    strip_border_fraction: float = 0.0,
) -> CanvasAestheticMetrics:
    """Compute white-box OKLCH x Area x Spatial Rhythm observables on an image canvas."""
    if isinstance(rgb_or_bytes, (bytes, bytearray)):
        rgb_u8 = _decode_rgb_uint8(bytes(rgb_or_bytes), max_side=max_side)
    else:
        arr = np.asarray(rgb_or_bytes)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError("Expected RGB image array of shape (H, W, 3+)")
        if arr.dtype != np.uint8:
            arr = np.clip(np.round(arr[:, :, :3] * 255.0), 0.0, 255.0).astype(np.uint8)
        else:
            arr = arr[:, :, :3]
        h0, w0 = arr.shape[:2]
        scale = min(1.0, float(max_side) / float(max(h0, w0, 1)))
        if scale < 1.0:
            im_r = Image.fromarray(arr, mode="RGB").resize(
                (max(16, int(round(w0 * scale))), max(16, int(round(h0 * scale)))),
                Image.Resampling.LANCZOS,
            )
            rgb_u8 = np.asarray(im_r, dtype=np.uint8)
        else:
            rgb_u8 = arr

    h_px, w_px = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    if 0.0 < strip_border_fraction < 0.35 and min(h_px, w_px) >= 40:
        dy = max(1, int(round(h_px * strip_border_fraction)))
        dx = max(1, int(round(w_px * strip_border_fraction)))
        rgb_u8 = rgb_u8[dy : h_px - dy, dx : w_px - dx]
        h_px, w_px = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])

    srgb = rgb_u8.astype(np.float64) / 255.0
    oklab = srgb_to_oklab(srgb)
    oklch = oklab_to_oklch(oklab)
    L_img = oklch[:, :, 0]
    C_img = oklch[:, :, 1]

    # Identify outer museum studio backdrop if uniform (top/bottom/left/right 3-px rim)
    n_tot = float(h_px * w_px)
    rim_vals = np.concatenate(
        [
            oklab[:2, :, :].reshape(-1, 3),
            oklab[-2:, :, :].reshape(-1, 3),
            oklab[:, :2, :].reshape(-1, 3),
            oklab[:, -2:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    rim_med = np.median(rim_vals, axis=0)
    rim_mad = float(np.median(np.linalg.norm(rim_vals - rim_med, axis=1)))
    is_uniform_studio_rim = rim_mad < 0.025 and float(rim_med[0]) < 0.90 and float(np.hypot(rim_med[1], rim_med[2])) < 0.025

    if is_uniform_studio_rim:
        backdrop_mask = np.linalg.norm(oklab - rim_med, axis=2) < 0.045
        subject_mask = ~backdrop_mask
        if float(np.mean(subject_mask)) < 0.12:
            subject_mask = np.ones((h_px, w_px), dtype=bool)
    else:
        subject_mask = np.ones((h_px, w_px), dtype=bool)

    subj_L = L_img[subject_mask]
    subj_C = C_img[subject_mask]
    subj_srgb = srgb[subject_mask]
    subj_lab = oklab[subject_mask]
    n_subj = max(1.0, float(subj_L.shape[0]))

    # Substrate = near-neutral paper/canvas/glaze ground; Chromatic foreground = informative mark/pigment carrier
    substrate_mask = (subj_C <= 0.028) & (subj_L >= 0.72)
    substrate_fraction = float(np.mean(substrate_mask))
    chromatic_mask = subj_C > 0.028
    chromatic_fraction = float(np.mean(chromatic_mask))

    # Edge / visual clutter proxy via normalized OKLab finite-difference gradient density on subject
    gx = np.linalg.norm(np.diff(oklab, axis=1), axis=2)
    gy = np.linalg.norm(np.diff(oklab, axis=0), axis=2)
    grad_energy = 0.5 * (float(np.mean(gx > 0.045)) + float(np.mean(gy > 0.045)))

    if int(np.sum(chromatic_mask)) < 25:
        # Monochrome / pure ink wash work
        chroma_med = float(np.median(subj_C))
        chroma_95 = float(np.percentile(subj_C, 95))
        l_std = float(np.std(subj_L))
        l_rhythm = float(np.exp(-((l_std - 0.18) ** 2) / (2.0 * 0.14**2)))
        breathing = float(np.exp(-((substrate_fraction - 0.45) ** 2) / (2.0 * 0.30**2))) * (1.0 - min(0.5, grad_energy))
        metrics = CanvasAestheticMetrics(
            width_px=w_px,
            height_px=h_px,
            substrate_fraction=substrate_fraction,
            chromatic_fraction=chromatic_fraction,
            n_chromatic_clusters=0,
            chroma_median=chroma_med,
            chroma_95=chroma_95,
            area_weighted_chroma=float(np.mean(subj_C)),
            salience_bias_ratio=1.0,
            ca_power_excess=0.0,
            chroma_area_compliance=1.0,
            isochroma_equitability=1.0,
            hue_r1=1.0,
            hue_r2=1.0,
            hue_manifold_harmony=1.0,
            lightness_rhythm=l_rhythm,
            spatial_breathing_fluency=float(np.clip(breathing, 0.0, 1.0)),
            gamut_restraint=1.0,
            neon_area_fraction=0.0,
            phi_equal_raw=float(np.mean([1.0, 1.0, 1.0, l_rhythm, np.clip(breathing, 0.0, 1.0), 1.0])),
        )
        return metrics

    chr_pts = subj_lab[chromatic_mask]
    chr_C = subj_C[chromatic_mask]
    chr_srgb = subj_srgb[chromatic_mask]
    # Deterministic area-weighted downsampling up to 6,000 points for fast exact k-means
    step = max(1, int(chr_pts.shape[0] // 6000))
    sub_pts = chr_pts[::step]
    sub_w = np.ones(sub_pts.shape[0], dtype=np.float64) * (chromatic_fraction / float(sub_pts.shape[0]))
    centers_lab, cluster_areas_arr = _deterministic_weighted_kmeans(sub_pts, sub_w, k=10, n_iter=16)

    # Filter tiny dust clusters (< 0.15% canvas) if multiple exist
    if len(cluster_areas_arr) > 3:
        major = cluster_areas_arr >= 0.0015
        if np.sum(major) >= 2:
            centers_lab = centers_lab[major]
            cluster_areas_arr = cluster_areas_arr[major]

    centers_lch = oklab_to_oklch(centers_lab)
    order = np.argsort(-cluster_areas_arr)
    centers_lch = centers_lch[order]
    cluster_areas_arr = cluster_areas_arr[order]

    cluster_hexes = [oklch_to_hex(float(L), float(C), float(h)) for L, C, h in centers_lch]
    c_arr = centers_lch[:, 1]
    l_arr = centers_lch[:, 0]
    h_rad = np.deg2rad(centers_lch[:, 2])
    a_arr = np.maximum(cluster_areas_arr, 1e-4)

    # Law 1: Chroma-Area Power-Law Envelope: C_i * A_i^gamma <= E_0
    ca_products = c_arr * (a_arr**ca_gamma)
    excess_vec = np.maximum(0.0, ca_products - ca_envelope) / max(ca_envelope, 1e-6)
    ca_power_excess = float(np.sum((a_arr / max(float(np.sum(a_arr)), 1e-9)) * excess_vec))
    chroma_area_compliance = float(1.0 / (1.0 + 3.0 * ca_power_excess))

    # Law 2: Foreground Iso-Chroma Equitability & Chromatic Salience Bias Ratio
    w_norm = a_arr / max(float(np.sum(a_arr)), 1e-9)
    c_mean = float(np.sum(w_norm * c_arr))
    c_std = float(np.sqrt(np.sum(w_norm * (c_arr - c_mean) ** 2)))
    c_med = max(float(np.median(chr_C)), 1e-3)
    c_95 = float(np.percentile(chr_C, 95))
    salience_bias = float(c_95 / c_med)
    cv_c = c_std / max(c_mean, 0.015)
    isochroma_equitability = float(1.0 / (1.0 + cv_c))

    # Law 3: Circular Hue Manifold Harmony max(R_1, R_2) weighted by perceptual chroma * area
    hw = w_norm * np.maximum(c_arr, 0.01)
    hw = hw / max(float(np.sum(hw)), 1e-9)
    r1 = float(np.abs(np.sum(hw * np.exp(1j * h_rad))))
    r2 = float(np.abs(np.sum(hw * np.exp(2j * h_rad))))
    hue_harmony = max(r1, r2)

    # Law 4: Lightness Dynamic Rhythm (ordered tonal span without blown-out glare)
    l_sorted = np.sort(l_arr)
    if len(l_sorted) >= 2:
        l_span = float(l_sorted[-1] - l_sorted[0])
        diffs = np.diff(l_sorted)
        mean_diff = max(float(np.mean(diffs)), 1e-4)
        step_reg = 1.0 / (1.0 + float(np.std(diffs) / mean_diff))
        l_span_score = float(np.exp(-((l_span - 0.36) ** 2) / (2.0 * 0.22**2)))
        lightness_rhythm = float(np.clip(math.sqrt(max(step_reg, 0.0) * max(l_span_score, 0.0)), 0.0, 1.0))
    else:
        lightness_rhythm = 0.65

    # Law 5: Spatial Whitespace-Entropy Fluency Balance
    whitespace_score = float(np.exp(-((substrate_fraction - 0.42) ** 2) / (2.0 * 0.28**2)))
    clutter_penalty = float(np.exp(-2.8 * grad_energy))
    spatial_breathing = float(np.clip(math.sqrt(whitespace_score * clutter_penalty), 0.0, 1.0))

    # Law 6: Primary-Corner Neon Gamut Restraint
    is_neon = ((np.max(chr_srgb, axis=1) > 0.94) & (np.min(chr_srgb, axis=1) < 0.06)) | (chr_C > 0.20)
    neon_area_fraction = float(np.mean(is_neon)) * chromatic_fraction
    gamut_restraint = float(1.0 / (1.0 + 18.0 * neon_area_fraction))

    # # PREREGISTERED_WEIGHTS: unweighted arithmetic mean over 6 parameter-free [0,1] observables
    phi_raw = float(
        np.mean(
            [
                chroma_area_compliance,
                isochroma_equitability,
                hue_harmony,
                lightness_rhythm,
                spatial_breathing,
                gamut_restraint,
            ]
        )
    )

    return CanvasAestheticMetrics(
        width_px=w_px,
        height_px=h_px,
        substrate_fraction=substrate_fraction,
        chromatic_fraction=chromatic_fraction,
        n_chromatic_clusters=int(len(cluster_hexes)),
        chroma_median=float(c_med),
        chroma_95=float(c_95),
        area_weighted_chroma=c_mean,
        salience_bias_ratio=salience_bias,
        ca_power_excess=ca_power_excess,
        chroma_area_compliance=chroma_area_compliance,
        isochroma_equitability=isochroma_equitability,
        hue_r1=r1,
        hue_r2=r2,
        hue_manifold_harmony=hue_harmony,
        lightness_rhythm=lightness_rhythm,
        spatial_breathing_fluency=spatial_breathing,
        gamut_restraint=gamut_restraint,
        neon_area_fraction=neon_area_fraction,
        phi_equal_raw=phi_raw,
        cluster_hexes=cluster_hexes,
        cluster_areas=[float(x) for x in cluster_areas_arr],
        cluster_oklch=[(float(L), float(C), float(h)) for L, C, h in centers_lch],
    )


def compute_theme_oklch_features(rgb01_themes: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Extract parameter-free OKLCH perceptual features from an array of shape (N, K, 3) color themes.

    Used on real human preference benchmarks (e.g., O'Donovan et al. SIGGRAPH MTurk/Kuler)
    with zero arbitrary weights. Returns `(feature_matrix, feature_names)`.
    """
    arr = np.asarray(rgb01_themes, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Expected shape (N, K, 3) in [0, 1] sRGB")
    n_themes, k_swatches, _ = arr.shape
    lab = srgb_to_oklab(arr)
    lch = oklab_to_oklch(lab)

    L = lch[:, :, 0]
    C = lch[:, :, 1]
    h_rad = np.deg2rad(lch[:, :, 2])

    mean_L = np.mean(L, axis=1)
    std_L = np.std(L, axis=1)
    span_L = np.max(L, axis=1) - np.min(L, axis=1)

    mean_C = np.mean(C, axis=1)
    std_C = np.std(C, axis=1)
    max_C = np.max(C, axis=1)
    cv_C = std_C / np.maximum(mean_C, 0.015)

    # Adjacent lightness & perceptual smoothness + global tonal ordering
    L_sorted = np.sort(L, axis=1)
    L_diffs = np.diff(L_sorted, axis=1)
    if k_swatches >= 3:
        step_reg = 1.0 / (1.0 + np.std(L_diffs, axis=1) / np.maximum(np.mean(L_diffs, axis=1), 1e-4))
    else:
        step_reg = np.ones(n_themes, dtype=np.float64)

    # Circular hue harmonic moments R1 (analogous/mono) and R2 (complementary axis) weighted by chroma
    w = np.maximum(C, 0.01)
    w = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-9)
    r1 = np.abs(np.sum(w * np.exp(1j * h_rad), axis=1))
    r2 = np.abs(np.sum(w * np.exp(2j * h_rad), axis=1))
    hue_max = np.maximum(r1, r2)

    # Neon clipping and pairwise perceptual distinctiveness
    is_neon = ((np.max(arr, axis=2) > 0.95) & (np.min(arr, axis=2) < 0.05)) | (C > 0.21)
    neon_frac = np.mean(is_neon, axis=1)

    # Exact minimum & mean pairwise Euclidean OKLab distance (scaled x100 ~ DeltaE) and max-to-min range
    diff_lab = lab[:, :, None, :] - lab[:, None, :, :]
    dist_mat = np.linalg.norm(diff_lab, axis=3) * 100.0
    tri_idx = np.triu_indices(k_swatches, k=1)
    pair_dists = dist_mat[:, tri_idx[0], tri_idx[1]]
    min_pair_de = np.min(pair_dists, axis=1)
    mean_pair_de = np.mean(pair_dists, axis=1)

    # Adjacent theme order smoothness in OKLab
    adj_de = np.mean(np.linalg.norm(np.diff(lab, axis=1), axis=2) * 100.0, axis=1)

    # Lightness polarity clarity relative to pure white background
    white_de = np.mean(1.0 - L, axis=1)

    feats = np.column_stack(
        [
            mean_L,
            std_L,
            span_L,
            mean_C,
            std_C,
            max_C,
            cv_C,
            step_reg,
            r1,
            r2,
            hue_max,
            neon_frac,
            min_pair_de,
            mean_pair_de,
            adj_de,
            white_de,
        ]
    )
    names = [
        "mean_L",
        "std_L",
        "span_L",
        "mean_C",
        "std_C",
        "max_C",
        "cv_C",
        "lightness_step_regularity",
        "hue_r1",
        "hue_r2",
        "hue_harmony_max",
        "neon_fraction",
        "min_pairwise_oklab_de",
        "mean_pairwise_oklab_de",
        "adjacent_step_oklab_de",
        "white_paper_l_margin",
    ]
    return feats, names


@dataclass
class ArtworkAestheticDNA:
    """Complete Digital Aesthetic DNA Operator M_ref extracted from a reference artwork or figure."""

    style_id: str
    name_en: str
    name_zh: str
    source_sha256: str
    canvas_metrics: CanvasAestheticMetrics
    l_band: tuple[float, float]
    c_band: tuple[float, float]
    hue_anchors: tuple[float, ...]
    hue_sector: tuple[float, float] | None
    seq_stops: tuple[str, ...]
    div_stops: tuple[str, ...]
    preview_swatches: tuple[str, ...]
    ca_gamma: float = DEFAULT_CA_GAMMA
    ca_envelope: float = DEFAULT_CA_ENVELOPE

    def to_style_profile(self) -> "StyleProfile":
        from .style_engine import StyleProfile

        h0 = self.hue_anchors[0] if self.hue_anchors else 210.0
        h1 = self.hue_anchors[1] if len(self.hue_anchors) >= 2 else (h0 + 28.0) % 360.0
        div_b = self.hue_anchors[-1] if len(self.hue_anchors) >= 2 and abs(_wrap180(self.hue_anchors[-1] - h0)) >= 35.0 else (h0 + 180.0) % 360.0
        return StyleProfile(
            id=self.style_id,
            name_en=self.name_en,
            name_zh=self.name_zh,
            description_en="Extracted OKLCH Chroma-Area envelope and harmonic hue anchors from reference artwork.",
            description_zh="从参考艺术品或模板提取的 OKLCH 色度-面积包络与主色相锚点。",
            l_band=self.l_band,
            c_band=self.c_band,
            hue_anchors=self.hue_anchors,
            hue_sector=self.hue_sector,
            hue_pull=0.58,
            seq_hue_pair=(h1, h0),
            div_hue_poles=(h0, div_b),
            recessive_control_hex="#DCE3E8",
            preview_swatches=self.preview_swatches,
        )

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "style_id": self.style_id,
            "name": {"en": self.name_en, "zh": self.name_zh},
            "source_sha256": self.source_sha256,
            "l_band": [round(self.l_band[0], 3), round(self.l_band[1], 3)],
            "c_band": [round(self.c_band[0], 3), round(self.c_band[1], 3)],
            "hue_anchors": [round(h, 1) for h in self.hue_anchors],
            "hue_sector": [round(self.hue_sector[0], 1), round(self.hue_sector[1], 1)] if self.hue_sector else None,
            "seq_stops": list(self.seq_stops),
            "div_stops": list(self.div_stops),
            "preview_swatches": list(self.preview_swatches),
            "ca_gamma": round(self.ca_gamma, 4),
            "ca_envelope": round(self.ca_envelope, 4),
            "radar_6d": self.canvas_metrics.to_radar_dict(),
            "phi_score": round(100.0 * self.canvas_metrics.phi_equal_raw, 1),
            "salience_bias_ratio": round(self.canvas_metrics.salience_bias_ratio, 2),
        }


def extract_artwork_aesthetic_dna(
    image_bytes: bytes,
    *,
    style_id: str | None = None,
    name_en: str = "Extracted Reference DNA",
    name_zh: str = "参考艺术品审美基因",
    strip_border_fraction: float = 0.04,
) -> ArtworkAestheticDNA:
    """Extract Digital Aesthetic DNA and homologous ramps from any reference painting, porcelain, or figure."""
    src_sha = hashlib.sha256(image_bytes).hexdigest()
    eff_id = style_id or f"custom_art_{src_sha[:8]}"
    metrics = extract_canvas_oklch_metrics(
        image_bytes,
        max_side=384,
        strip_border_fraction=strip_border_fraction,
    )
    lch_list = metrics.cluster_oklch
    areas = metrics.cluster_areas
    if not lch_list:
        lch_list = [(0.52, 0.04, 205.0), (0.68, 0.03, 185.0), (0.42, 0.05, 225.0), (0.76, 0.04, 72.0)]
        areas = [0.4, 0.3, 0.2, 0.1]

    # Calibrate accessible scientific L & C bounds anchored to reference distribution while
    # respecting crisp white-paper contrast legibility (`L <= 0.67` secures APCA Lc >= 45 on #FFFFFF)
    ls = np.array([x[0] for x in lch_list], dtype=np.float64)
    cs = np.array([x[1] for x in lch_list], dtype=np.float64)
    l_hi = float(np.clip(np.percentile(ls, 85), 0.56, 0.67))
    l_lo = float(np.clip(np.percentile(ls, 15), 0.32, min(0.45, l_hi - 0.18)))
    c_lo = float(np.clip(np.percentile(cs, 15), 0.028, 0.095))
    c_hi = float(np.clip(np.percentile(cs, 90), max(c_lo + 0.045, 0.088), 0.148))

    # Extract top distinct area-significant hues as harmonic anchors
    ranked_idx = sorted(range(len(lch_list)), key=lambda idx: areas[idx] * (0.2 + lch_list[idx][1]), reverse=True)
    anchors: list[float] = []
    swatches: list[str] = []
    for idx in ranked_idx:
        L_i, C_i, h_i = lch_list[idx]
        if C_i < 0.015:
            continue
        if all(abs(_wrap180(h_i - a)) >= 18.0 for a in anchors):
            anchors.append(round(h_i, 1))
            # Ensure preview swatch meets white-paper visibility for crisp UI chips
            L_sw = float(np.clip(L_i, 0.36, 0.78))
            C_sw = float(np.clip(C_i, c_lo, c_hi))
            swatches.append(oklch_to_hex(L_sw, C_sw, h_i))
        if len(anchors) >= 5:
            break
    if not anchors:
        anchors = [205.0, 178.0, 74.0, 232.0]
        swatches = [oklch_to_hex(0.56, 0.07, h) for h in anchors]

    # Check if circular hue span sits inside a compact natural harmonic sector (<= 135 deg)
    from .style_engine import _smallest_enclosing_hue_arc

    arc_s, arc_e, span = _smallest_enclosing_hue_arc(anchors)
    sector = ((arc_s - 8.0) % 360.0, (arc_e + 8.0) % 360.0) if (len(anchors) >= 2 and span <= 125.0) else None

    # Build homologous Dark-is-More sequential and balanced diverging ramps
    h_lead = anchors[0]
    h_sec = anchors[1] if len(anchors) >= 2 else (h_lead + 22.0) % 360.0
    h_opp = anchors[-1] if len(anchors) >= 2 and abs(_wrap180(anchors[-1] - h_lead)) >= 45.0 else (h_lead + 180.0) % 360.0
    seq_stops = tuple(
        oklch_to_hex(
            0.94 - (0.94 - max(0.30, l_lo - 0.05)) * (k / 4.0),
            0.015 + (max(0.065, c_hi) - 0.015) * ((k / 4.0) ** 0.8),
            (h_sec + (k / 4.0) * _wrap180(h_lead - h_sec)) % 360.0,
        )
        for k in range(5)
    )
    div_stops = (
        oklch_to_hex(max(0.32, l_lo), max(0.072, c_hi), h_lead),
        oklch_to_hex(0.65, 0.55 * max(0.072, c_hi), h_lead),
        "#F5F5F2",
        oklch_to_hex(0.65, 0.55 * max(0.072, c_hi), h_opp),
        oklch_to_hex(max(0.32, l_lo), max(0.072, c_hi), h_opp),
    )

    ca_ref = float(
        max(
            0.08,
            min(
                0.18,
                np.percentile([lch_list[i][1] * (max(areas[i], 1e-4) ** DEFAULT_CA_GAMMA) for i in range(len(lch_list))], 90),
            ),
        )
    )

    return ArtworkAestheticDNA(
        style_id=eff_id,
        name_en=name_en,
        name_zh=name_zh,
        source_sha256=src_sha,
        canvas_metrics=metrics,
        l_band=(round(l_lo, 4), round(l_hi, 4)),
        c_band=(round(c_lo, 4), round(c_hi, 4)),
        hue_anchors=tuple(anchors),
        hue_sector=sector,
        seq_stops=seq_stops,
        div_stops=div_stops,
        preview_swatches=tuple(swatches[:4]),
        ca_gamma=DEFAULT_CA_GAMMA,
        ca_envelope=ca_ref,
    )


def compute_scene_aesthetic_dna(
    scene: Any,
    *,
    entity_hex: dict[str, str] | None = None,
    scale_stops: dict[str, list[str]] | None = None,
    ca_gamma: float = DEFAULT_CA_GAMMA,
    ca_envelope: float = DEFAULT_CA_ENVELOPE,
) -> dict[str, Any]:
    """Compute exact vector-level Digital Aesthetic DNA observables on a PDF or SVG scene."""
    page_area = max(float(getattr(scene, "width", 612.0)) * float(getattr(scene, "height", 420.0)), 1.0)
    entities = getattr(scene, "entities", {}) or {}
    groups = getattr(scene, "color_groups", {}) or {}
    scales = getattr(scene, "continuous_scales", {}) or {}

    points: list[dict[str, Any]] = []
    l_vals: list[float] = []
    c_vals: list[float] = []
    h_vals: list[float] = []
    areas: list[float] = []
    neon_count = 0
    for eid, ent in entities.items():
        if str(getattr(ent, "tier", "normal")).lower() in ("background", "control", "context"):
            continue
        hx = (entity_hex.get(eid) if entity_hex else None) or getattr(ent, "current_hex", "#4C72B0")
        L, C, h = hex_to_oklch(hx)
        srgb = hex_to_srgb01(hx)
        is_neon = (float(np.max(srgb)) > 0.95 and float(np.min(srgb)) < 0.05) or (C > 0.19)
        if is_neon:
            neon_count += 1
        tot_area_pt2 = 0.0
        for gid in getattr(ent, "member_group_ids", []):
            cg = groups.get(gid)
            if cg is not None:
                tot_area_pt2 += float(getattr(cg, "total_area_pt2", 0.0))
        a_frac = float(np.clip(tot_area_pt2 / page_area, 2e-4, 0.95)) if tot_area_pt2 > 0 else 0.02
        points.append(
            {
                "entity_id": eid,
                "label": getattr(ent, "label", eid),
                "hex": hx,
                "area_fraction": round(a_frac, 5),
                "L": round(L, 4),
                "C": round(C, 4),
                "h": round(h, 1),
                "ca_product": round(C * (a_frac**ca_gamma), 4),
            }
        )
        l_vals.append(L)
        c_vals.append(C)
        h_vals.append(h)
        areas.append(a_frac)

    if not points:
        return {
            "n_entities": 0,
            "radar_6d": {k: 85.0 for k in AESTHETIC_DIMENSIONS},
            "phi_score": 85.0,
            "salience_bias_ratio": 1.0,
            "bujack_speed_cv": 0.0,
            "chroma_area_points": [],
        }

    c_arr = np.asarray(c_vals, dtype=np.float64)
    l_arr = np.asarray(l_vals, dtype=np.float64)
    a_arr = np.asarray(areas, dtype=np.float64)
    h_rad = np.deg2rad(np.asarray(h_vals, dtype=np.float64))

    ca_prod = c_arr * (a_arr**ca_gamma)
    excess = np.maximum(0.0, ca_prod - ca_envelope) / max(ca_envelope, 1e-6)
    w_norm = a_arr / max(float(np.sum(a_arr)), 1e-9)
    ca_compliance = float(1.0 / (1.0 + 3.0 * float(np.sum(w_norm * excess))))

    c_mean = max(float(np.mean(c_arr)), 0.015)
    c_std = float(np.std(c_arr))
    c_med = max(float(np.median(c_arr)), 0.012)
    salience_bias = float(np.max(c_arr) / c_med) if len(c_arr) >= 2 else 1.0
    isochroma_eq = float(1.0 / (1.0 + (c_std / c_mean)))

    hw = w_norm * np.maximum(c_arr, 0.01)
    hw = hw / max(float(np.sum(hw)), 1e-9)
    r1 = float(np.abs(np.sum(hw * np.exp(1j * h_rad))))
    r2 = float(np.abs(np.sum(hw * np.exp(2j * h_rad))))
    hue_harmony = max(r1, r2)

    l_sorted = np.sort(l_arr)
    if len(l_sorted) >= 2:
        l_diffs = np.diff(l_sorted)
        l_step = 1.0 / (1.0 + float(np.std(l_diffs) / max(float(np.mean(l_diffs)), 1e-4)))
        l_span = float(l_sorted[-1] - l_sorted[0])
        l_rhythm = float(np.clip(math.sqrt(l_step * float(np.exp(-((l_span - 0.34) ** 2) / (2.0 * 0.22**2)))), 0.0, 1.0))
    else:
        l_rhythm = 0.72

    fill_total = min(0.95, float(np.sum(a_arr)))
    whitespace_frac = max(0.05, 1.0 - fill_total)
    spatial_fluency = float(np.clip(math.exp(-((whitespace_frac - 0.58) ** 2) / (2.0 * 0.28**2)), 0.0, 1.0))

    neon_frac = float(neon_count) / float(len(points))
    gamut_rest = float(1.0 / (1.0 + 4.0 * neon_frac))

    # Continuous scale perceptual velocity uniformity (Bujack CV)
    bujack_cvs: list[float] = []
    for sid, cs in scales.items():
        st = (scale_stops.get(sid) if scale_stops and sid in scale_stops else getattr(cs, "current_stops_hex", []))
        if len(st) >= 2:
            lut64 = interpolate_oklch_lut(st, n=64, diverging_midpoint=(cs.midpoint_t if cs.kind == "continuous_diverging" else None))
            bm = evaluate_colormap_bujack_metrics(lut64)
            bujack_cvs.append(float(bm.get("speed_cv", 0.0)))

    # # PREREGISTERED_WEIGHTS: equal-weight 1/6 mean over normalized observables
    phi = float(np.mean([ca_compliance, isochroma_eq, hue_harmony, l_rhythm, spatial_fluency, gamut_rest]))
    radar = {
        "chroma_area_compliance": round(100.0 * ca_compliance, 1),
        "isochroma_equitability": round(100.0 * isochroma_eq, 1),
        "hue_manifold_harmony": round(100.0 * hue_harmony, 1),
        "lightness_rhythm": round(100.0 * l_rhythm, 1),
        "spatial_breathing_fluency": round(100.0 * spatial_fluency, 1),
        "gamut_restraint": round(100.0 * gamut_rest, 1),
    }
    return {
        "n_entities": len(points),
        "radar_6d": radar,
        "phi_score": round(100.0 * phi, 1),
        "salience_bias_ratio": round(salience_bias, 3),
        "bujack_speed_cv": round(float(np.mean(bujack_cvs)) if bujack_cvs else 0.0, 4),
        "ca_gamma": ca_gamma,
        "ca_envelope": ca_envelope,
        "chroma_area_points": points,
    }


def transport_solve_with_aesthetic_dna(
    scene: Any,
    solved: "SolveResult",
    dna_or_style: "str | StyleProfile | ArtworkAestheticDNA",
    *,
    pareto_lambda: float = 0.72,
) -> "SolveResult":
    """White-Box Area-Aware Optimal Transport onto a Reference Aesthetic DNA along the Pareto frontier.

    1. Allocates category chroma strictly inversely with entity canvas area (C ~ A^-gamma) within `c_band`.
    2. Solves exact minimum-cost bipartite matching (`linear_sum_assignment`) mapping data entities to
       the reference artwork's harmonic hue anchors (respecting `pareto_lambda` vs accessibility separation).
    3. Projects onto normal/deutan/protan CIEDE2000 & white-paper APCA feasibility (`style_engine`) while
       keeping continuous colorbars Dark-is-More monotonic and G0 rasters 100% untouched.
    """
    from .style_engine import apply_style_to_solve_result, get_style

    lam = float(np.clip(pareto_lambda, 0.0, 1.0))
    if isinstance(dna_or_style, ArtworkAestheticDNA):
        profile = dna_or_style.to_style_profile()
        gamma = dna_or_style.ca_gamma
        env_limit = dna_or_style.ca_envelope
    else:
        profile = get_style(dna_or_style)
        gamma = DEFAULT_CA_GAMMA
        env_limit = DEFAULT_CA_ENVELOPE

    page_area = max(float(getattr(scene, "width", 612.0)) * float(getattr(scene, "height", 420.0)), 1.0)
    entities = getattr(scene, "entities", {}) or {}
    groups = getattr(scene, "color_groups", {}) or {}

    active_eids = [
        eid
        for eid, ent in entities.items()
        if not getattr(ent, "locked", False)
        and str(getattr(ent, "tier", "normal")).lower() not in ("background", "control", "context")
    ]

    seed_entity_hex = dict(solved.entity_hex)
    seed_group_hex = dict(solved.group_hex)

    if active_eids:
        # Compute normalized canvas area per active entity
        ent_areas: dict[str, float] = {}
        for eid in active_eids:
            ent = entities[eid]
            a_pt2 = sum(float(getattr(groups[gid], "total_area_pt2", 0.0)) for gid in ent.member_group_ids if gid in groups)
            ent_areas[eid] = float(np.clip(a_pt2 / page_area, 5e-4, 0.85)) if a_pt2 > 0 else 0.02

        # Expand reference hue anchors evenly to cover K active entities
        base_anchors = list(profile.hue_anchors) if profile.hue_anchors else [205.0, 75.0, 230.0, 30.0]
        k = len(active_eids)
        anchors_k: list[float] = []
        for idx in range(k):
            base_h = base_anchors[idx % len(base_anchors)]
            ring = idx // len(base_anchors)
            offset = (ring - 0.5 * ((k - 1) // len(base_anchors))) * (16.0 - 6.0 * lam)
            anchors_k.append((base_h + offset) % 360.0)

        # Build exact bipartite cost matrix over hue angular distance from solved/original entities -> anchors
        cost = np.zeros((k, k), dtype=np.float64)
        cur_lchs = {eid: hex_to_oklch(seed_entity_hex.get(eid, entities[eid].current_hex)) for eid in active_eids}
        for i, eid in enumerate(active_eids):
            _, _, h_i = cur_lchs[eid]
            for j, a_j in enumerate(anchors_k):
                cost[i, j] = (abs(_wrap180(h_i - a_j)) / 180.0) ** 2

        row_ind, col_ind = linear_sum_assignment(cost)
        c_lo, c_hi = profile.c_band
        l_lo, l_hi = profile.l_band

        # Rank entities by area descending so largest fills receive calmer chromas (Law 1)
        area_order = sorted(active_eids, key=lambda e: ent_areas[e], reverse=True)
        area_rank = {eid: idx / max(1, k - 1) for idx, eid in enumerate(area_order)}

        for i_r, j_c in zip(row_ind, col_ind):
            eid = active_eids[i_r]
            L0, C0, _ = cur_lchs[eid]
            a_frac = ent_areas[eid]
            # Power-law envelope ceiling + smooth inverse-area allocation
            c_env_cap = float(env_limit / (max(a_frac, 5e-4) ** gamma))
            c_t = c_lo + area_rank[eid] * (min(c_hi, c_env_cap) - c_lo)
            C_new = float(np.clip((1.0 - lam) * C0 + lam * c_t, c_lo, max(c_lo + 0.01, min(c_hi, c_env_cap))))
            L_new = float(np.clip(L0, l_lo, l_hi))
            h_new = anchors_k[j_c]
            hx_new = oklch_to_hex(L_new, C_new, h_new)
            seed_entity_hex[eid] = hx_new
            for gid in entities[eid].member_group_ids:
                if gid in seed_group_hex:
                    seed_group_hex[gid] = hx_new

    from .solver import SolveResult as _SR

    seeded = _SR(
        palette_id=solved.palette_id,
        collision_scope=solved.collision_scope,
        vibrancy=solved.vibrancy,
        entity_hex=seed_entity_hex,
        group_hex=seed_group_hex,
        scale_stops=dict(solved.scale_stops),
        entity_swatches=dict(solved.entity_swatches),
        inspector_swatches=dict(solved.inspector_swatches),
        diagnostics=dict(solved.diagnostics),
        group_dash_map=dict(solved.group_dash_map),
        group_pattern_map=dict(solved.group_pattern_map),
    )
    # Pareto trade-off on minimum inter-category perceptual margin & chroma envelope:
    # lam=1.0 -> pure museum envelope (min_de_target=9.0); lam=0.0 -> wide accessibility (min_de_target=14.5)
    min_de = 14.5 - 5.5 * lam
    # Ensure accessibility projection retains enough lightness/chroma freedom along the Pareto frontier
    if lam < 0.88:
        from .style_engine import StyleProfile as _SP

        l_lo_eff = min(profile.l_band[0], 0.34 + 0.08 * lam)
        l_hi_eff = min(max(profile.l_band[1], 0.64), 0.67)
        c_hi_eff = max(profile.c_band[1], 0.145 - 0.055 * lam)
        profile = _SP(
            id=profile.id,
            name_en=profile.name_en,
            name_zh=profile.name_zh,
            description_en=profile.description_en,
            description_zh=profile.description_zh,
            l_band=(l_lo_eff, l_hi_eff),
            c_band=(profile.c_band[0], c_hi_eff),
            hue_anchors=profile.hue_anchors,
            anchor_weights=profile.anchor_weights,
            hue_sector=(None if lam < 0.35 else profile.hue_sector),
            accent_hue_sector=profile.accent_hue_sector,
            accent_max_ratio=profile.accent_max_ratio,
            accent_c_band=profile.accent_c_band,
            accent_hue_anchors=profile.accent_hue_anchors,
            hue_pull=profile.hue_pull * (0.55 + 0.45 * lam),
            ink_accent_mode=profile.ink_accent_mode,
            seq_hue_pair=profile.seq_hue_pair,
            div_hue_poles=profile.div_hue_poles,
            recessive_control_hex=profile.recessive_control_hex,
            preview_swatches=profile.preview_swatches,
        )
    return apply_style_to_solve_result(scene, seeded, profile, min_de_target=min_de)
