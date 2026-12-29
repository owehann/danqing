"""Perceptual color science primitives for Danqing (OKLab/OKLCH, CAM16-UCS, CIEDE2000, APCA, CMYK, Machado CVD, Bujack 1D Manifold LUTs).

All functions are pure NumPy/SciPy/Pillow vectorized with zero GPL/AGPL dependencies (Apache-2.0).
References:
- Ottosson, B. (2020). A perceptual color space for image processing (OKLab / OKLCH).
- Li, C., Li, Z., Wang, Z., Xu, Y., Luo, M. R., Cui, G., Melgosa, M., Brill, M. H., & Pointer, M. (2017). Comprehensive color solutions: CAM16, CAT16, and CAM16-UCS. Color Research & Application, 42(6), 703-718.
- Sharma, G., Wu, W., & Dalal, E. N. (2005). The CIEDE2000 color-difference formula. Color Research & Application, 30(1), 21-30.
- Machado, G. M., Oliveira, M. M., & Fernandes, L. A. F. (2009). A physiologically-based model for simulation of color vision deficiency. IEEE TVCG, 15(6), 1291-1298.
- Stone, M., Szafir, D. A., & Setlur, V. (2014). An engineering model for color difference as a function of size. Color and Imaging Conference (CIC / CHI).
- Bujack, R., Turton, T. L., Samsel, F., Ware, C., Rogers, D. H., & Ahrens, J. (2018). The good, the bad, and the ugly: A theoretical framework for the assessment of continuous colormaps. IEEE TVCG, 24(1), 923-933.
- Somers, A. (2022). Accessible Perceptual Contrast Algorithm (APCA 0.0.98G-4g).
"""

from __future__ import annotations

import glob
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, Literal, Sequence

import numpy as np
from PIL import Image, ImageCms
from scipy.spatial import cKDTree

CVDType = Literal["normal", "protan", "deutan", "tritan", "grayscale"]

# Machado et al. (2009) 100% severity matrices in linear RGB
_MACHADO_100: dict[str, np.ndarray] = {
    "protan": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        dtype=np.float64,
    ),
    "deutan": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
        dtype=np.float64,
    ),
    "tritan": np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ],
        dtype=np.float64,
    ),
}

_M1_OKLAB = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)

_M2_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)

_M1_OKLAB_INV = np.linalg.inv(_M1_OKLAB)
_M2_OKLAB_INV = np.linalg.inv(_M2_OKLAB)

_M_SRGB_TO_XYZ_D65 = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)


def hex_to_srgb01(hex_str: str) -> np.ndarray:
    """Convert '#RRGGBB' or 'RRGGBB' to float64 [r, g, b] in [0, 1]."""
    h = hex_str.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    if len(h) != 6:
        raise ValueError(f"Invalid hex color: {hex_str!r}")
    return np.array(
        [int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0],
        dtype=np.float64,
    )


def srgb01_to_hex(rgb: Sequence[float] | np.ndarray) -> str:
    """Convert [r, g, b] in [0, 1] to '#RRGGBB'."""
    arr = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    r, g, b = (int(round(float(v) * 255.0)) for v in arr[:3])
    return f"#{r:02X}{g:02X}{b:02X}"


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 sRGB [0,1] -> linear RGB [0,1]."""
    x = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Linear RGB [0,1] -> IEC 61966-2-1 sRGB [0,1]."""
    x = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (np.maximum(x, 0.0) ** (1.0 / 2.4)) - 0.055)


def srgb_to_oklab(srgb: np.ndarray) -> np.ndarray:
    """Convert (..., 3) sRGB [0,1] array to (..., 3) OKLab [L, a, b]."""
    lin = srgb_to_linear(srgb)
    lms = lin @ _M1_OKLAB.T
    lms_cbrt = np.cbrt(np.maximum(lms, 0.0))
    return lms_cbrt @ _M2_OKLAB.T


def oklab_to_linear_unclipped(lab: np.ndarray) -> np.ndarray:
    """Convert (..., 3) OKLab to unclipped linear RGB (for gamut checks)."""
    lms_cbrt = np.asarray(lab, dtype=np.float64) @ _M2_OKLAB_INV.T
    lms = lms_cbrt ** 3
    return lms @ _M1_OKLAB_INV.T


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert (..., 3) OKLab to clipped sRGB [0,1]."""
    return linear_to_srgb(np.clip(oklab_to_linear_unclipped(lab), 0.0, 1.0))


def oklab_to_oklch(lab: np.ndarray) -> np.ndarray:
    """Convert (..., 3) OKLab [L, a, b] to OKLCH [L, C, h_deg in [0, 360)]."""
    arr = np.asarray(lab, dtype=np.float64)
    L = arr[..., 0]
    a = arr[..., 1]
    b = arr[..., 2]
    C = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a)) % 360.0
    return np.stack([L, C, h], axis=-1)


def oklch_to_oklab(lch: np.ndarray) -> np.ndarray:
    """Convert (..., 3) OKLCH [L, C, h_deg] to OKLab [L, a, b]."""
    arr = np.asarray(lch, dtype=np.float64)
    L = arr[..., 0]
    C = arr[..., 1]
    rad = np.radians(arr[..., 2])
    return np.stack([L, C * np.cos(rad), C * np.sin(rad)], axis=-1)


def oklch_to_srgb_gamut_mapped(L: float, C: float, h_deg: float) -> np.ndarray:
    """Map single OKLCH color into sRGB gamut by preserving (L, h) and bisecting C."""
    L_clamped = float(np.clip(L, 0.02, 0.99))
    C_pos = max(0.0, float(C))
    rad = math.radians(float(h_deg))
    cos_h, sin_h = math.cos(rad), math.sin(rad)

    def in_gamut(c_val: float) -> tuple[bool, np.ndarray]:
        lab = np.array([L_clamped, c_val * cos_h, c_val * sin_h], dtype=np.float64)
        lin = oklab_to_linear_unclipped(lab)
        ok = bool(np.all(lin >= -1e-5) and np.all(lin <= 1.0 + 1e-5))
        return ok, lin

    ok_full, lin_full = in_gamut(C_pos)
    if ok_full:
        return linear_to_srgb(np.clip(lin_full, 0.0, 1.0))

    lo, hi = 0.0, C_pos
    best_lin = oklab_to_linear_unclipped(np.array([L_clamped, 0.0, 0.0], dtype=np.float64))
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        ok_m, lin_m = in_gamut(mid)
        if ok_m:
            lo = mid
            best_lin = lin_m
        else:
            hi = mid
    return linear_to_srgb(np.clip(best_lin, 0.0, 1.0))


def oklch_to_hex(L: float, C: float, h_deg: float) -> str:
    """Convert OKLCH to gamut-mapped '#RRGGBB' without hue shift."""
    return srgb01_to_hex(oklch_to_srgb_gamut_mapped(L, C, h_deg))


@lru_cache(maxsize=8192)
def hex_to_oklch(hex_str: str) -> tuple[float, float, float]:
    """Convert '#RRGGBB' to (L, C, h_deg)."""
    lch = oklab_to_oklch(srgb_to_oklab(hex_to_srgb01(hex_str)))
    return float(lch[0]), float(lch[1]), float(lch[2])


def srgb_to_cielab(srgb: np.ndarray) -> np.ndarray:
    """Convert (..., 3) sRGB [0,1] to CIE 1976 L*a*b* (D65/2°)."""
    lin = srgb_to_linear(srgb)
    xyz = lin @ _M_SRGB_TO_XYZ_D65.T
    # D65 white point
    xn, yn, zn = 0.95047, 1.00000, 1.08883
    r = xyz / np.array([xn, yn, zn], dtype=np.float64)
    delta = 6.0 / 29.0
    f = np.where(r > delta**3, np.cbrt(np.maximum(r, 0.0)), r / (3.0 * delta**2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def ciede2000_from_cielab_matrix(lab_a: np.ndarray, lab_b: np.ndarray | None = None) -> np.ndarray:
    """Vectorized pairwise CIEDE2000 ΔE00 matrix directly from CIE 1976 L*a*b* arrays."""
    lab1 = np.atleast_2d(np.asarray(lab_a, dtype=np.float64))[:, None, :]
    lab2 = np.atleast_2d(np.asarray(lab_a if lab_b is None else lab_b, dtype=np.float64))[None, :, :]

    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    c7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(c7 / (c7 + 25.0**7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p

    prod_C = C1p * C2p
    dh_raw = h2p - h1p
    dhp = np.where(
        prod_C == 0.0,
        0.0,
        np.where(np.abs(dh_raw) <= 180.0, dh_raw, np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0)),
    )
    dHp = 2.0 * np.sqrt(prod_C) * np.sin(np.radians(0.5 * dhp))

    Lp_bar = 0.5 * (L1 + L2)
    Cp_bar = 0.5 * (C1p + C2p)

    sum_h = h1p + h2p
    hp_bar = np.where(
        prod_C == 0.0,
        sum_h,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            0.5 * sum_h,
            np.where(sum_h < 360.0, 0.5 * (sum_h + 360.0), 0.5 * (sum_h - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(hp_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hp_bar))
        + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0))
    )

    dtheta = 30.0 * np.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    cp7 = Cp_bar**7
    RC = 2.0 * np.sqrt(cp7 / (cp7 + 25.0**7))
    SL = 1.0 + (0.015 * ((Lp_bar - 50.0) ** 2)) / np.sqrt(20.0 + (Lp_bar - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC

    return np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH))


def ciede2000_matrix(srgb_a: np.ndarray, srgb_b: np.ndarray | None = None) -> np.ndarray:
    """Vectorized pairwise CIEDE2000 ΔE00 matrix between (N,3) and (M,3) sRGB [0,1] arrays."""
    lab1 = srgb_to_cielab(np.atleast_2d(srgb_a))
    lab2 = lab1 if srgb_b is None else srgb_to_cielab(np.atleast_2d(srgb_b))
    return ciede2000_from_cielab_matrix(lab1, lab2)


# Li et al. (2017) CAT16 matrix for CAM16 / CAM16-UCS
_M16_CAM16 = np.array(
    [
        [0.401288, 0.650173, -0.051461],
        [-0.250268, 1.204414, 0.045854],
        [-0.002079, 0.048952, 0.953127],
    ],
    dtype=np.float64,
)


def srgb_to_cam16ucs(
    srgb: np.ndarray,
    L_A: float = 40.74366543152521,
    Y_b: float = 20.0,
    discount_illuminant: bool = True,
) -> np.ndarray:
    """Convert (..., 3) sRGB [0,1] to CIE CAM16-UCS [J', a'_M, b'_M] (Li et al., 2017).

    Uses CIE D65 white point and average surround (F=1.0, c=0.69, Nc=1.0) with full D65 white-point
    adaptation (`discount_illuminant=True`) by default for self-luminous displays and white paper.
    """
    lin = srgb_to_linear(srgb)
    xyz = (lin @ _M_SRGB_TO_XYZ_D65.T) * 100.0
    xyz_w = _M_SRGB_TO_XYZ_D65.sum(axis=1) * 100.0
    Y_w = float(xyz_w[1])
    F, c_sur, N_c = 1.0, 0.69, 1.0

    k = 1.0 / (5.0 * L_A + 1.0)
    k4 = k**4
    F_L = 0.2 * k4 * (5.0 * L_A) + 0.1 * ((1.0 - k4) ** 2) * ((5.0 * L_A) ** (1.0 / 3.0))
    n = Y_b / Y_w
    z = 1.48 + math.sqrt(n)
    N_bb = 0.725 * ((1.0 / n) ** 0.2)
    N_cb = N_bb
    D = 1.0 if discount_illuminant else float(np.clip(F * (1.0 - (1.0 / 3.6) * math.exp((-L_A - 42.0) / 92.0)), 0.0, 1.0))

    rgb_w = xyz_w @ _M16_CAM16.T
    D_rgb = D * (Y_w / rgb_w) + 1.0 - D

    def _adapt(rgb_in: np.ndarray) -> np.ndarray:
        rgb_c = rgb_in * D_rgb
        t = ((F_L * np.abs(rgb_c)) / 100.0) ** 0.42
        return 400.0 * np.sign(rgb_c) * (t / (t + 27.13))

    rgb_aw = _adapt(rgb_w)
    A_w = ((2.0 * rgb_aw[0] + rgb_aw[1] + 0.05 * rgb_aw[2])) * N_bb

    rgb_a = _adapt(xyz @ _M16_CAM16.T)
    R_a, G_a, B_a = rgb_a[..., 0], rgb_a[..., 1], rgb_a[..., 2]
    a_c = R_a - (12.0 * G_a / 11.0) + (B_a / 11.0)
    b_c = (R_a + G_a - 2.0 * B_a) / 9.0
    u = (20.0 * R_a + 20.0 * G_a + 21.0 * B_a) / 20.0
    p2 = (40.0 * R_a + 20.0 * G_a + B_a) / 20.0
    A = p2 * N_bb

    J = 100.0 * (np.maximum(0.0, A / max(1e-12, A_w)) ** (c_sur * z))
    h_rad = np.arctan2(b_c, a_c) % (2.0 * np.pi)
    e_t = 0.25 * (np.cos(h_rad + 2.0) + 3.8)
    t_cam = (50000.0 / 13.0) * N_c * N_cb * e_t * np.hypot(a_c, b_c) / (u + 0.305)
    C = (np.maximum(0.0, t_cam) ** 0.9) * np.sqrt(J / 100.0) * ((1.64 - (0.29**n)) ** 0.73)
    M = C * (F_L**0.25)

    J_p = (1.7 * J) / (1.0 + 0.007 * J)
    M_p = np.log1p(0.0228 * M) / 0.0228
    a_p = M_p * np.cos(h_rad)
    b_p = M_p * np.sin(h_rad)
    return np.stack([J_p, a_p, b_p], axis=-1)


def cam16ucs_distance_matrix(
    srgb_a: np.ndarray,
    srgb_b: np.ndarray | None = None,
    power_compressed: bool = True,
) -> np.ndarray:
    """Pairwise CAM16-UCS perceptual distance matrix (Li et al., 2017 Eq. 20)."""
    u1 = srgb_to_cam16ucs(np.atleast_2d(srgb_a))[:, None, :]
    u2 = u1.transpose(1, 0, 2) if srgb_b is None else srgb_to_cam16ucs(np.atleast_2d(srgb_b))[None, :, :]
    euclid = np.linalg.norm(u1 - u2, axis=-1)
    return 1.41 * (np.maximum(euclid, 0.0) ** 0.63) if power_compressed else euclid


def size_modulated_ciede2000_matrix(
    srgb_a: np.ndarray,
    srgb_b: np.ndarray | None = None,
    mark_mm_a: np.ndarray | float | None = None,
    mark_mm_b: np.ndarray | float | None = None,
    viewing_distance_mm: float = 400.0,
) -> np.ndarray:
    """Visual-angle mark-size modulated CIEDE2000 (Stone, Szafir & Setlur, CHI/CIC 2014).

    At small visual angles (< 0.5 deg, e.g. 0.5 pt lines or 1.2 pt scatter markers at 400 mm),
    human chromatic channels (ΔC', ΔH') attenuate ~2.5-3.5x faster than luminance (ΔL').
    Normalized so large 2.0 deg swatches match standard CIEDE2000 identically.
    """
    lab1 = srgb_to_cielab(np.atleast_2d(srgb_a))[:, None, :]
    lab2 = srgb_to_cielab(np.atleast_2d(srgb_a if srgb_b is None else srgb_b))[None, :, :]
    n, m = lab1.shape[0], lab2.shape[1]

    if mark_mm_a is None and mark_mm_b is None:
        return ciede2000_from_cielab_matrix(lab1[:, 0, :], lab2[0, :, :])

    da = np.full((n, 1), 14.0, dtype=np.float64) if mark_mm_a is None else np.asarray(mark_mm_a, dtype=np.float64).reshape(n, 1)
    if mark_mm_b is None:
        db = da.T if srgb_b is None else np.full((1, m), 14.0, dtype=np.float64)
    else:
        db = np.asarray(mark_mm_b, dtype=np.float64).reshape(1, m)
    d_eff = np.maximum(0.08, np.minimum(da, db))
    theta_deg = np.clip(2.0 * np.degrees(np.arctan(d_eff / (2.0 * max(50.0, viewing_distance_mm)))), 0.015, 2.0)

    # Normalized Michaelis-Menten spatial sensitivity curves anchored to 1.0 at theta = 2.0 deg
    w_lum = (theta_deg / (theta_deg + 0.025)) / (2.0 / 2.025)
    w_chr = (theta_deg / (theta_deg + 0.180)) / (2.0 / 2.180)

    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    c7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(c7 / (c7 + 25.0**7)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = (L2 - L1) * w_lum
    dCp = (C2p - C1p) * w_chr
    prod_C = C1p * C2p
    dh_raw = h2p - h1p
    dhp = np.where(
        prod_C == 0.0,
        0.0,
        np.where(np.abs(dh_raw) <= 180.0, dh_raw, np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0)),
    )
    dHp = 2.0 * np.sqrt(prod_C) * np.sin(np.radians(0.5 * dhp)) * w_chr
    Lp_bar, Cp_bar = 0.5 * (L1 + L2), 0.5 * (C1p + C2p)
    sum_h = h1p + h2p
    hp_bar = np.where(
        prod_C == 0.0,
        sum_h,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            0.5 * sum_h,
            np.where(sum_h < 360.0, 0.5 * (sum_h + 360.0), 0.5 * (sum_h - 360.0)),
        ),
    )
    T = (
        1.0
        - 0.17 * np.cos(np.radians(hp_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hp_bar))
        + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    cp7 = Cp_bar**7
    RC = 2.0 * np.sqrt(cp7 / (cp7 + 25.0**7))
    SL = 1.0 + (0.015 * ((Lp_bar - 50.0) ** 2)) / np.sqrt(20.0 + (Lp_bar - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC
    return np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH))


@lru_cache(maxsize=1)
def _load_cmyk_transforms() -> tuple[Any, Any, str]:
    """Load LittleCMS sRGB <-> Coated CMYK ICC transforms if an ICC profile is available."""
    candidates = [
        "/System/Library/ColorSync/Profiles/Generic CMYK Profile.icc",
        "/usr/share/color/icc/colord/Fogra29L.icc",
        "/usr/share/color/icc/ghostscript/default_cmyk.icc",
    ]
    for pattern in ("/usr/share/color/icc/**/*CMYK*.icc", "/usr/share/color/icc/**/*Fogra*.icc"):
        candidates.extend(sorted(glob.glob(pattern, recursive=True)))
    for path in candidates:
        if os.path.isfile(path):
            try:
                srgb_p = ImageCms.createProfile("sRGB")
                t_fwd = ImageCms.buildTransform(srgb_p, path, "RGB", "CMYK")
                t_inv = ImageCms.buildTransform(path, srgb_p, "CMYK", "RGB")
                return t_fwd, t_inv, f"littlecms_icc:{os.path.basename(path)}"
            except (OSError, ValueError, RuntimeError):
                continue
    return None, None, "coated_press_subtractive_model"


def get_cmyk_backend() -> str:
    """Return active CMYK print gamut verification backend identifier."""
    return _load_cmyk_transforms()[2]


def srgb_to_cmyk_print_srgb(srgb: np.ndarray) -> np.ndarray:
    """Project (..., 3) sRGB [0,1] through four-color offset CMYK gamut via LittleCMS ICC (or coated-ink fallback)."""
    arr = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    orig_shape = arr.shape
    flat = arr.reshape(-1, 3)
    if len(flat) == 0:
        return arr.copy()
    t_fwd, t_inv, _ = _load_cmyk_transforms()
    if t_fwd is not None and t_inv is not None:
        u8 = np.clip(np.rint(flat * 255.0), 0.0, 255.0).astype(np.uint8).reshape(1, len(flat), 3)
        im_rgb = Image.fromarray(u8, mode="RGB")
        im_rt = ImageCms.applyTransform(ImageCms.applyTransform(im_rgb, t_fwd), t_inv)
        out_u8 = np.asarray(im_rt, dtype=np.float64).reshape(-1, 3) / 255.0
        return out_u8.reshape(orig_shape)

    # Analytical coated offset press gamut fallback (attenuates out-of-gamut neon green/blue/red chroma)
    lch = oklab_to_oklch(srgb_to_oklab(flat))
    L_c = np.clip(lch[:, 0], 0.14, 0.96)
    C_c = np.minimum(lch[:, 1], 0.145)
    out = np.stack([oklch_to_srgb_gamut_mapped(float(L_c[i]), float(C_c[i]), float(lch[i, 2])) for i in range(len(flat))], axis=0)
    return out.reshape(orig_shape)


def cmyk_gamut_shift_de00(srgb: np.ndarray) -> np.ndarray:
    """Compute per-color CIEDE2000 gamut compression shift between screen sRGB and CMYK print proof."""
    flat = np.atleast_2d(np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0))
    proof = srgb_to_cmyk_print_srgb(flat)
    return np.diag(ciede2000_matrix(flat, proof))


def verify_cie_colorimetry_test_vectors() -> dict[str, Any]:
    """External Oracle O4: Verify CIEDE2000 against Sharma et al. (2005) Table 1 & CAM16-UCS invariants."""
    sharma_pairs = [
        ([50.0000, 2.6772, -79.7751], [50.0000, 0.0000, -82.7485], 2.0425),
        ([50.0000, 3.1571, -77.2803], [50.0000, 0.0000, -82.7485], 2.8615),
        ([50.0000, 2.8361, -74.0200], [50.0000, 0.0000, -82.7485], 3.4412),
        ([50.0000, 0.0000, 0.0000], [50.0000, -1.0000, 2.0000], 2.3669),
        ([50.0000, 2.5000, 0.0000], [73.0000, 25.0000, -18.0000], 27.1492),
        ([60.2574, -34.0099, 36.2677], [60.4626, -34.1751, 39.4387], 1.2644),
    ]
    lab_a = np.array([p[0] for p in sharma_pairs], dtype=np.float64)
    lab_b = np.array([p[1] for p in sharma_pairs], dtype=np.float64)
    expected = np.array([p[2] for p in sharma_pairs], dtype=np.float64)
    got = np.diag(ciede2000_from_cielab_matrix(lab_a, lab_b))
    max_err_de00 = float(np.max(np.abs(got - expected)))

    # CAM16-UCS neutral axis monotonicity & white-point achromaticity check (Li et al., 2017)
    grays = np.repeat(np.linspace(0.0, 1.0, 11)[:, None], 3, axis=1)
    cam_grays = srgb_to_cam16ucs(grays)
    j_diffs = np.diff(cam_grays[:, 0])
    achroma_res = float(np.max(np.hypot(cam_grays[:, 1], cam_grays[:, 2])))
    cam_white_j = float(cam_grays[-1, 0])

    return {
        "sharma2005_n_pairs": len(sharma_pairs),
        "sharma2005_max_abs_err": round(max_err_de00, 6),
        "sharma2005_passed": bool(max_err_de00 < 5e-4),
        "cam16ucs_gray_monotonic": bool(np.all(j_diffs > 0.0)),
        "cam16ucs_achromatic_residual": round(achroma_res, 6),
        "cam16ucs_white_Jp": round(cam_white_j, 4),
        "cmyk_backend": get_cmyk_backend(),
        "all_passed": bool(max_err_de00 < 5e-4 and np.all(j_diffs > 0.0) and achroma_res < 0.8),
    }


def simulate_cvd(srgb: np.ndarray, mode: CVDType, severity: float = 1.0) -> np.ndarray:
    """Simulate Machado 2009 CVD or CIE luminance grayscale on (..., 3) sRGB [0,1]."""
    arr = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    if mode == "normal" or severity <= 0.0:
        return arr
    lin = srgb_to_linear(arr)
    sev = float(np.clip(severity, 0.0, 1.0))
    if mode == "grayscale":
        y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
        gray_lin = np.stack([y, y, y], axis=-1)
        mixed = (1.0 - sev) * lin + sev * gray_lin
        return linear_to_srgb(mixed)
    mat100 = _MACHADO_100[mode]
    mat = (1.0 - sev) * np.eye(3, dtype=np.float64) + sev * mat100
    sim_lin = np.clip(lin @ mat.T, 0.0, 1.0)
    return linear_to_srgb(sim_lin)


def apca_contrast(text_srgb: np.ndarray, bg_srgb: np.ndarray) -> float:
    """Compute APCA 0.0.98G-4g Lc perceptual contrast (signed in [-108, +106])."""
    txt_lin = srgb_to_linear(np.asarray(text_srgb, dtype=np.float64)[:3])
    bg_lin = srgb_to_linear(np.asarray(bg_srgb, dtype=np.float64)[:3])
    coeffs = np.array([0.2126729, 0.7151522, 0.0721750], dtype=np.float64)
    yt = float(np.dot(txt_lin, coeffs))
    yb = float(np.dot(bg_lin, coeffs))

    # Soft clamp near black
    yt = yt + (0.022 - yt) ** 1.414 if yt < 0.022 else yt
    yb = yb + (0.022 - yb) ** 1.414 if yb < 0.022 else yb

    if abs(yb - yt) < 0.0005:
        return 0.0
    if yb > yt:
        sapc = (yb**0.56 - yt**0.57) * 1.14
        return 0.0 if sapc < 0.1 else (sapc - 0.027) * 100.0
    sapc = (yb**0.65 - yt**0.62) * 1.14
    return 0.0 if sapc > -0.1 else (sapc + 0.027) * 100.0


def wcag2_contrast(srgb_a: np.ndarray, srgb_b: np.ndarray) -> float:
    """Compute classic WCAG 2.1 relative luminance contrast ratio [1, 21]."""
    coeffs = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    l1 = float(np.dot(srgb_to_linear(np.asarray(srgb_a)[:3]), coeffs))
    l2 = float(np.dot(srgb_to_linear(np.asarray(srgb_b)[:3]), coeffs))
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def optimal_cell_text_hex(bg_srgb: np.ndarray, threshold_lc: float = 55.0) -> str:
    """Gate G3b: keep pure #000000 unless dark heatmap cell pushes |Lc(#000)| < threshold_lc."""
    lc_black = abs(apca_contrast(np.zeros(3), bg_srgb))
    if lc_black >= threshold_lc:
        return "#000000"
    lc_white = abs(apca_contrast(np.ones(3), bg_srgb))
    return "#FFFFFF" if lc_white > lc_black else "#000000"


@dataclass(frozen=True)
class ColormapManifoldResult:
    """Result of testing/projecting colors onto a 1D continuous colormap curve."""

    is_1d_manifold: bool
    is_diverging: bool
    midpoint_t: float
    lut_srgb: np.ndarray  # (256, 3) float64 in [0, 1]
    t_values: np.ndarray  # (N,) float64 in [0, 1]
    ortho_residual_p95: float
    matched_reference_lut: bool = False
    unique_quantized: int = 0
    max_knot_step: float = 0.0
    dct_interior_p95: float = 0.0
    transverse_sheet_p90: float = 0.0


def evaluate_colormap_bujack_metrics(
    lut_srgb: np.ndarray,
    is_diverging: bool = False,
    midpoint_t: float = 0.5,
) -> dict[str, float]:
    """Evaluate continuous colormap perceptual uniformity, speed CV, and monotonicity (Bujack et al., IEEE TVCG 2018)."""
    lut = np.atleast_2d(np.asarray(lut_srgb, dtype=np.float64))
    n = len(lut)
    if n < 3:
        return {
            "discriminative_power": 0.0,
            "speed_mean": 0.0,
            "speed_cv": 1.0,
            "max_min_speed_ratio": 99.0,
            "lightness_monotonicity": 0.0,
        }
    cam = srgb_to_cam16ucs(lut)
    step_dists = np.linalg.norm(np.diff(cam, axis=0), axis=1)
    disc_power = float(np.sum(step_dists))
    speeds = step_dists * float(n - 1)
    s_mean = float(np.mean(speeds))
    s_std = float(np.std(speeds))
    speed_cv = s_std / max(1e-6, s_mean)
    pos_speeds = speeds[speeds > 1e-4]
    ratio = float(np.max(speeds) / max(1e-4, float(np.percentile(pos_speeds, 5)))) if pos_speeds.size else 99.0

    Jp = cam[:, 0]
    if is_diverging and 0.1 < midpoint_t < 0.9:
        m_idx = int(np.clip(round(midpoint_t * (n - 1)), 1, n - 2))
        d_left = np.diff(Jp[: m_idx + 1])
        d_right = np.diff(Jp[m_idx:])
        m_left = max(float(np.mean(d_left >= -1e-3)), float(np.mean(d_left <= 1e-3))) if d_left.size else 1.0
        m_right = max(float(np.mean(d_right >= -1e-3)), float(np.mean(d_right <= 1e-3))) if d_right.size else 1.0
        mono = 0.5 * (m_left + m_right)
    else:
        d_all = np.diff(Jp)
        mono = max(float(np.mean(d_all >= -1e-3)), float(np.mean(d_all <= 1e-3)))

    return {
        "discriminative_power": round(disc_power, 4),
        "speed_mean": round(s_mean, 4),
        "speed_cv": round(speed_cv, 4),
        "max_min_speed_ratio": round(min(ratio, 99.0), 4),
        "lightness_monotonicity": round(mono, 4),
    }


def reparameterize_lut_constant_velocity(
    lut_srgb: np.ndarray,
    n: int = 256,
    diverging_midpoint: float | None = None,
) -> np.ndarray:
    """Reparameterize a continuous LUT by exact CAM16-UCS cumulative arc length so ||dc/dt|| = const."""
    src = np.atleast_2d(np.asarray(lut_srgb, dtype=np.float64))
    if len(src) < 3:
        return src.copy()

    def _resample_arm(arm_srgb: np.ndarray, k_out: int) -> np.ndarray:
        if k_out <= 1 or len(arm_srgb) < 2:
            return arm_srgb[:k_out]
        # Dense 4x upsample in OKLab before CAM16-UCS arc-length integration
        dense_n = max(512, len(arm_srgb) * 4)
        src_u = np.linspace(0.0, 1.0, len(arm_srgb))
        dst_u = np.linspace(0.0, 1.0, dense_n)
        arm_lab = srgb_to_oklab(arm_srgb)
        dense_lab = np.stack([np.interp(dst_u, src_u, arm_lab[:, c]) for c in range(3)], axis=-1)
        dense_srgb = oklab_to_srgb(dense_lab)
        cam = srgb_to_cam16ucs(dense_srgb)
        ds = np.linalg.norm(np.diff(cam, axis=0), axis=1)
        cum = np.concatenate(([0.0], np.cumsum(ds)))
        tot = float(cum[-1])
        if tot <= 1e-8:
            idx = np.linspace(0, len(dense_srgb) - 1, k_out).round().astype(int)
            return dense_srgb[idx]
        target_s = np.linspace(0.0, tot, k_out)
        out_lab = np.stack([np.interp(target_s, cum, dense_lab[:, c]) for c in range(3)], axis=-1)
        return oklab_to_srgb(out_lab)

    if diverging_midpoint is not None and 0.08 < diverging_midpoint < 0.92 and len(src) >= 5:
        mid_in = int(np.clip(round(diverging_midpoint * (len(src) - 1)), 1, len(src) - 2))
        mid_out = int(np.clip(round(diverging_midpoint * (n - 1)), 1, n - 2))
        left = _resample_arm(src[: mid_in + 1], mid_out + 1)
        right = _resample_arm(src[mid_in:], n - mid_out)
        return np.concatenate([left[:-1], right], axis=0)

    return _resample_arm(src, n)


def interpolate_oklch_lut(
    stops_hex: Sequence[str],
    n: int = 256,
    diverging_midpoint: float | None = None,
    constant_velocity: bool = False,
) -> np.ndarray:
    """Build a smooth (n, 3) sRGB [0,1] LUT interpolated in OKLCH without muddy midtones."""
    if len(stops_hex) < 2:
        raise ValueError("Need at least 2 hex stops to build LUT")
    srgbs = np.stack([hex_to_srgb01(h) for h in stops_hex], axis=0)
    labs = srgb_to_oklab(srgbs)
    lchs = oklab_to_oklch(labs)

    m = len(stops_hex)
    if diverging_midpoint is not None and m >= 3 and m % 2 == 1:
        mid_idx = m // 2
        left_pos = np.linspace(0.0, diverging_midpoint, mid_idx + 1)
        right_pos = np.linspace(diverging_midpoint, 1.0, m - mid_idx)
        stop_pos = np.concatenate([left_pos[:-1], right_pos])
    else:
        stop_pos = np.linspace(0.0, 1.0, m)

    ts = np.linspace(0.0, 1.0, n)
    out = np.zeros((n, 3), dtype=np.float64)

    # Unwrap hue angles acrosschromatic stops (skip near-achromatic C < 0.012 stops)
    hues = lchs[:, 2].copy()
    chromas = lchs[:, 1]
    for idx in range(1, m):
        if chromas[idx] < 0.012:
            hues[idx] = hues[idx - 1]
        elif chromas[idx - 1] < 0.012 and idx >= 2:
            # Propagate forward from next chromatic stop instead of neutral midpoint
            pass
        else:
            diff = ((hues[idx] - hues[idx - 1] + 180.0) % 360.0) - 180.0
            hues[idx] = hues[idx - 1] + diff

    # Fix neutral stops (e.g., ivory midpoint in diverging map): blend in OKLab directly near neutral
    for i, t in enumerate(ts):
        seg = int(np.searchsorted(stop_pos, t, side="right")) - 1
        seg = max(0, min(m - 2, seg))
        t0, t1 = stop_pos[seg], stop_pos[seg + 1]
        u = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        if chromas[seg] < 0.018 or chromas[seg + 1] < 0.018:
            # Smooth OKLab interpolation into/out of neutral ivory/white prevents rainbow hue-spin!
            lab_interp = (1.0 - u) * labs[seg] + u * labs[seg + 1]
            lch_i = oklab_to_oklch(lab_interp)
            out[i] = oklch_to_srgb_gamut_mapped(float(lch_i[0]), float(lch_i[1]), float(lch_i[2]))
        else:
            L_i = (1.0 - u) * lchs[seg, 0] + u * lchs[seg + 1, 0]
            C_i = (1.0 - u) * chromas[seg] + u * chromas[seg + 1]
            h_i = ((1.0 - u) * hues[seg] + u * hues[seg + 1]) % 360.0
            out[i] = oklch_to_srgb_gamut_mapped(float(L_i), float(C_i), float(h_i))
    if constant_velocity and n >= 5:
        return reparameterize_lut_constant_velocity(out, n=n, diverging_midpoint=diverging_midpoint)
    return out


def extract_1d_lut_from_strip(strip_rgb01: np.ndarray, n: int = 256) -> tuple[np.ndarray, bool, float]:
    """Extract ordered (n, 3) LUT from a 2D colorbar image strip (H, W, 3) in [0,1].

    Orientations handled automatically: vertical (bottom=low or top=low) and horizontal.
    Convention: t=0 corresponds to low value (typically bottom of vertical ggplot colorbar or left of horizontal).
    """
    h, w, _ = strip_rgb01.shape
    if h >= w:
        # Vertical colorbar: average central columns, flip so index 0 = bottom (low value in ggplot/mpl)
        x0, x1 = max(0, w // 4), max(1, w - w // 4)
        profile = strip_rgb01[::-1, x0:x1, :].mean(axis=1)
    else:
        y0, y1 = max(0, h // 4), max(1, h - h // 4)
        profile = strip_rgb01[y0:y1, :, :].mean(axis=0)

    src_t = np.linspace(0.0, 1.0, len(profile))
    dst_t = np.linspace(0.0, 1.0, n)
    lut = np.stack([np.interp(dst_t, src_t, profile[:, c]) for c in range(3)], axis=-1)

    labs = srgb_to_oklab(lut)
    L_curve = labs[:, 0]
    mid_slice = L_curve[int(0.25 * n) : int(0.75 * n)]
    mid_rel_idx = int(np.argmax(mid_slice)) + int(0.25 * n)
    L_ends_max = max(float(L_curve[0]), float(L_curve[-1]))
    is_div = bool(L_curve[mid_rel_idx] - L_ends_max > 0.08 and abs(float(L_curve[0]) - float(L_curve[-1])) < 0.28)
    midpoint_t = float(mid_rel_idx / (n - 1)) if is_div else 0.5
    return lut, is_div, midpoint_t


def project_colors_onto_lut(srgb_samples: np.ndarray, lut_srgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) sRGB [0,1] colors onto (M, 3) LUT in OKLab space using 8-bit dedup + cKDTree.

    Returns:
        t_values: (N,) float64 in [0, 1]
        residuals: (N,) float64 Euclidean distance in OKLab to nearest LUT point
    """
    arr = np.atleast_2d(np.asarray(srgb_samples, dtype=np.float64))
    n = len(arr)
    lut_lab = srgb_to_oklab(np.atleast_2d(np.asarray(lut_srgb, dtype=np.float64)))  # (M, 3)
    m = len(lut_lab)
    if n == 0 or m == 0:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    tree = cKDTree(lut_lab)
    denom = float(max(1, m - 1))

    if n > 4096 and arr.shape[1] == 3:
        u8 = np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)
        if float(np.max(np.abs(arr - u8.astype(np.float64) * (1.0 / 255.0)))) < 1e-6:
            keys = (u8[:, 0].astype(np.int32) << 16) | (u8[:, 1].astype(np.int32) << 8) | u8[:, 2].astype(np.int32)
            uniq_keys, inv = np.unique(keys, return_inverse=True)
            uniq_srgb = np.stack(
                [
                    ((uniq_keys >> 16) & 0xFF).astype(np.float64) / 255.0,
                    ((uniq_keys >> 8) & 0xFF).astype(np.float64) / 255.0,
                    (uniq_keys & 0xFF).astype(np.float64) / 255.0,
                ],
                axis=-1,
            )
            uniq_lab = srgb_to_oklab(uniq_srgb)
            res_u, idx_u = tree.query(uniq_lab)
            t_u = np.asarray(idx_u, dtype=np.float64) / denom
            return t_u[inv], np.asarray(res_u, dtype=np.float64)[inv]

    pts_lab = srgb_to_oklab(arr)
    res_out, idx = tree.query(pts_lab)
    t_out = np.asarray(idx, dtype=np.float64) / denom
    return t_out, np.asarray(res_out, dtype=np.float64)


def _extract_dct_block_interior_samples(img_rgb01: np.ndarray, max_samples: int = 4096) -> np.ndarray | None:
    """Extract center pixels of locally homogeneous 8x8 DCT blocks to suppress JPEG boundary ringing."""
    h, w, _ = img_rgb01.shape
    bh, bw = h // 8, w // 8
    if bh < 3 or bw < 3:
        return None
    cropped = img_rgb01[: bh * 8, : bw * 8, :].reshape(bh, 8, bw, 8, 3)
    cores = cropped[:, 2:6, :, 2:6, :]  # (bh, 4, bw, 4, 3)
    core_std = cores.std(axis=(1, 3)).max(axis=-1)  # (bh, bw)
    centers = cores[:, 1, :, 1, :]  # (bh, bw, 3)
    non_bg = ~((np.all(centers > 0.985, axis=-1)) | (np.all(centers < 0.015, axis=-1)))
    homog_mask = (core_std < 0.038) & non_bg
    if int(np.count_nonzero(homog_mask)) < 24:
        return None
    pts = centers[homog_mask]
    if len(pts) > max_samples:
        pts = pts[:: max(1, len(pts) // max_samples)][:max_samples]
    return pts


def test_2d_image_1d_manifold(
    img_rgb01: np.ndarray,
    reference_luts: Iterable[np.ndarray] = (),
    max_samples: int = 4096,
) -> ColormapManifoldResult:
    """Test whether a 2D raster image is a synthetic 1D-colormap data plot vs natural/histology/3D-shaded photo."""
    flat = img_rgb01.reshape(-1, 3)
    # Exclude pure white/black border pixels when fitting intrinsic curve
    non_bg_mask = ~((np.all(flat > 0.985, axis=1)) | (np.all(flat < 0.015, axis=1)))
    active = flat[non_bg_mask] if np.count_nonzero(non_bg_mask) >= 64 else flat

    if len(active) > max_samples:
        step = max(1, len(active) // max_samples)
        sampled = active[::step][:max_samples]
    else:
        sampled = active

    dct_pts = _extract_dct_block_interior_samples(img_rgb01, max_samples=max_samples)
    eval_pts = dct_pts if (dct_pts is not None and len(dct_pts) >= 32) else sampled
    unique_quantized = int(len(np.unique(np.round(sampled * 64.0).astype(np.int32), axis=0)))

    # 1. First check against any coupled colorbar LUTs on the same page
    for ref_lut in reference_luts:
        _, res_raw = project_colors_onto_lut(sampled, ref_lut)
        p95_raw = float(np.percentile(res_raw, 95))
        res_dct = res_raw
        if dct_pts is not None and len(dct_pts) >= 32:
            _, res_dct = project_colors_onto_lut(dct_pts, ref_lut)
            p95_dct = float(np.percentile(res_dct, 95))
        else:
            p95_dct = p95_raw
        eff_p95 = min(p95_raw, p95_dct) if p95_raw <= 0.055 else p95_raw
        if eff_p95 <= 0.026:
            t_all, _ = project_colors_onto_lut(flat, ref_lut)
            labs = srgb_to_oklab(ref_lut)
            L_c = labs[:, 0]
            L_ends = max(float(L_c[0]), float(L_c[-1]))
            mid_idx = int(np.argmax(L_c[64:192])) + 64
            is_div = bool(L_c[mid_idx] - L_ends > 0.08)
            return ColormapManifoldResult(
                is_1d_manifold=True,
                is_diverging=is_div,
                midpoint_t=mid_idx / 255.0 if is_div else 0.5,
                lut_srgb=ref_lut,
                t_values=t_all,
                ortho_residual_p95=eff_p95,
                matched_reference_lut=True,
                unique_quantized=unique_quantized,
                max_knot_step=0.0,
                dct_interior_p95=p95_dct,
                transverse_sheet_p90=float(np.percentile(res_dct if dct_pts is not None else res_raw, 90)),
            )

    # 2. Intrinsic 1D curve check in OKLab via sorted lightness/principal axis binning
    labs = srgb_to_oklab(eval_pts)
    centered = labs - labs.mean(axis=0, keepdims=True)
    if float(np.max(np.abs(centered))) < 1e-6:
        return ColormapManifoldResult(False, False, 0.5, np.zeros((256, 3)), np.zeros(len(flat)), 1.0, False, unique_quantized, 1.0, 1.0, 1.0)
    cov = (centered.T @ centered) / max(1, len(centered) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order_ev = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order_ev]
    pc1 = eigvecs[:, order_ev[0]]

    proj = centered @ pc1
    if float(np.ptp(proj)) < 1e-6:
        return ColormapManifoldResult(False, False, 0.5, np.zeros((256, 3)), np.zeros(len(flat)), 1.0, False, unique_quantized, 1.0, 1.0, 1.0)
    bins = np.percentile(proj, np.linspace(0, 100, 33))
    knots = []
    slice_spreads = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (proj >= b0) & (proj <= b1)
        if np.any(mask):
            knots.append(eval_pts[mask].mean(axis=0))
            if int(np.count_nonzero(mask)) >= 4:
                sub_lab = labs[mask]
                slice_spreads.append(float(np.percentile(np.linalg.norm(sub_lab - sub_lab.mean(axis=0), axis=1), 90)))
    if len(knots) < 4:
        return ColormapManifoldResult(False, False, 0.5, np.zeros((256, 3)), np.zeros(len(flat)), 1.0, False, unique_quantized, 1.0, 1.0, 1.0)

    knots_arr = np.stack(knots, axis=0)
    src_t = np.linspace(0.0, 1.0, len(knots_arr))
    dst_t = np.linspace(0.0, 1.0, 256)
    fit_lut = np.stack([np.interp(dst_t, src_t, knots_arr[:, c]) for c in range(3)], axis=-1)
    _, res_raw = project_colors_onto_lut(sampled, fit_lut)
    p95_raw = float(np.percentile(res_raw, 95))
    if dct_pts is not None and len(dct_pts) >= 32:
        _, res_dct = project_colors_onto_lut(dct_pts, fit_lut)
        p95_dct = float(np.percentile(res_dct, 95))
    else:
        p95_dct = p95_raw
    p95 = min(p95_raw, p95_dct) if p95_raw <= 0.045 else p95_raw
    transverse_p90 = float(np.median(slice_spreads)) if slice_spreads else p95

    chroma = np.hypot(labs[:, 1], labs[:, 2])
    c_p95 = float(np.percentile(chroma, 95))
    chrom_pts = labs[chroma > 0.03]
    if len(chrom_pts) >= 16:
        ang = np.arctan2(chrom_pts[:, 2], chrom_pts[:, 1])
        m_ang = float(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))))
        rel_deg = np.degrees(np.arctan2(np.sin(ang - m_ang), np.cos(ang - m_ang)))
        hue_span_deg = float(np.percentile(rel_deg, 95) - np.percentile(rel_deg, 5))
    else:
        hue_span_deg = 0.0
    knots_oklab = srgb_to_oklab(knots_arr)
    max_knot_step = float(np.linalg.norm(np.diff(knots_oklab, axis=0), axis=1).max()) if len(knots_oklab) >= 2 else 1.0
    # Guard against 3D Phong-shaded surfaces (high transverse spread) and low-chroma sepia archival tint
    not_sepia_tint = bool(c_p95 >= 0.095 or hue_span_deg >= 32.0)
    is_valid_1d_heatmap = bool(
        p95 <= 0.018
        and transverse_p90 <= 0.024
        and c_p95 >= 0.045
        and not_sepia_tint
        and unique_quantized >= 12
        and max_knot_step <= 0.18
    )

    t_all = project_colors_onto_lut(flat, fit_lut)[0] if is_valid_1d_heatmap else np.zeros(len(flat))
    return ColormapManifoldResult(
        is_1d_manifold=is_valid_1d_heatmap,
        is_diverging=False,
        midpoint_t=0.5,
        lut_srgb=fit_lut,
        t_values=t_all,
        ortho_residual_p95=p95,
        matched_reference_lut=False,
        unique_quantized=unique_quantized,
        max_knot_step=max_knot_step,
        dct_interior_p95=p95_dct,
        transverse_sheet_p90=transverse_p90,
    )


def compute_raster_texture_metrics(img_rgb01: np.ndarray) -> dict[str, float]:
    """Compute domain-agnostic 2D spatial luminance gradient entropy, p90 gradient, and Laplacian HF ratio."""
    h, w, _ = img_rgb01.shape
    if h < 4 or w < 4:
        return {"spatial_grad_entropy": 0.0, "grad_p90": 0.0, "grad_anisotropy": 1.0, "laplacian_hf_ratio": 0.0}
    step_y = max(1, h // 128)
    step_x = max(1, w // 128)
    sub = img_rgb01[::step_y, ::step_x, :]
    lum = 0.2126 * sub[..., 0] + 0.7152 * sub[..., 1] + 0.0722 * sub[..., 2]
    gx = np.abs(np.diff(lum, axis=1))[:-1, :]
    gy = np.abs(np.diff(lum, axis=0))[:, :-1]
    gmag = np.hypot(gx, gy).ravel()
    if gmag.size == 0:
        return {"spatial_grad_entropy": 0.0, "grad_p90": 0.0, "grad_anisotropy": 1.0, "laplacian_hf_ratio": 0.0}
    hist, _ = np.histogram(gmag, bins=16, range=(0.0, 0.5))
    probs = hist.astype(np.float64)
    tot = float(probs.sum())
    if tot > 0.0:
        probs = probs[probs > 0.0] / tot
        entropy = float(-np.sum(probs * np.log2(probs)))
    else:
        entropy = 0.0
    mean_gx = float(gx.mean()) if gx.size else 0.0
    mean_gy = float(gy.mean()) if gy.size else 0.0
    aniso = max(mean_gx, mean_gy) / max(1e-5, min(mean_gx, mean_gy))
    if lum.shape[0] >= 3 and lum.shape[1] >= 3:
        lap = np.abs(
            4.0 * lum[1:-1, 1:-1] - lum[:-2, 1:-1] - lum[2:, 1:-1] - lum[1:-1, :-2] - lum[1:-1, 2:]
        )
        hf_ratio = float(np.mean(lap)) / max(1e-4, float(np.std(lum)))
    else:
        hf_ratio = 0.0
    return {
        "spatial_grad_entropy": round(entropy, 4),
        "grad_p90": round(float(np.percentile(gmag, 90)), 5),
        "grad_anisotropy": round(min(aniso, 50.0), 4),
        "laplacian_hf_ratio": round(min(hf_ratio, 10.0), 4),
    }


def detect_1d_vector_color_manifold(
    hex_list: Sequence[str],
    min_colors: int = 12,
) -> tuple[bool, bool, float, np.ndarray, np.ndarray, np.ndarray]:
    """Detect exploded colorbar-free 1D continuous vector gradients (e.g. jet/viridis/coolwarm contours) in OKLab.

    Uses dense-edge connected components + Minimum Spanning Tree diameter path so curved non-linear
    colormaps (jet, rainbow, RdBu) are reconstructed cleanly while sparse discrete categorical palettes
    (e.g. 22-cluster UMAP) are strictly preserved.

    Returns:
        (is_manifold, is_diverging, midpoint_t, lut_srgb_256, member_mask, t_values)
    """
    n_in = len(hex_list)
    empty_lut = np.zeros((256, 3), dtype=np.float64)
    empty_mask = np.zeros(n_in, dtype=bool)
    empty_t = np.zeros(n_in, dtype=np.float64)
    if n_in < min_colors:
        return (False, False, 0.5, empty_lut, empty_mask, empty_t)

    uniq_hex = list(dict.fromkeys(h.upper() for h in hex_list))
    m = len(uniq_hex)
    if m < min_colors:
        return (False, False, 0.5, empty_lut, empty_mask, empty_t)

    uniq_srgb = np.stack([hex_to_srgb01(h) for h in uniq_hex], axis=0)
    uniq_lab = srgb_to_oklab(uniq_srgb)
    diff = uniq_lab[:, None, :] - uniq_lab[None, :, :]
    dist_mat = np.sqrt(np.sum(diff * diff, axis=-1))

    # 1. Smooth-step connected components in OKLab (continuous ramps step <= 0.085; discrete palettes jump wider)
    adj_bool = (dist_mat <= 0.085) & (~np.eye(m, dtype=bool))
    visited = [False] * m
    best_comp: list[int] = []
    for start in range(m):
        if visited[start]:
            continue
        comp: list[int] = []
        stack = [start]
        visited[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.flatnonzero(adj_bool[u]):
                vi = int(v)
                if not visited[vi]:
                    visited[vi] = True
                    stack.append(vi)
        if len(comp) > len(best_comp):
            best_comp = sorted(comp)

    k = len(best_comp)
    if k < min_colors:
        return (False, False, 0.5, empty_lut, empty_mask, empty_t)

    comp_lab = uniq_lab[best_comp]
    c_p90 = float(np.percentile(np.hypot(comp_lab[:, 1], comp_lab[:, 2]), 90))
    if c_p90 < 0.035:
        return (False, False, 0.5, empty_lut, empty_mask, empty_t)

    # Check median nearest-neighbor density inside the smooth component
    sub_d = dist_mat[np.ix_(best_comp, best_comp)].copy()
    np.fill_diagonal(sub_d, np.inf)
    med_nn = float(np.median(sub_d.min(axis=1)))
    if med_nn > 0.052:
        return (False, False, 0.5, empty_lut, empty_mask, empty_t)

    # 2. Prim's Minimum Spanning Tree on the component in OKLab
    in_tree = [False] * k
    min_edge = [float("inf")] * k
    parent = [-1] * k
    min_edge[0] = 0.0
    mst_adj: list[list[tuple[int, float]]] = [[] for _ in range(k)]

    for _ in range(k):
        u = -1
        best_w = float("inf")
        for idx in range(k):
            if not in_tree[idx] and min_edge[idx] < best_w:
                best_w = min_edge[idx]
                u = idx
        if u < 0:
            break
        in_tree[u] = True
        if parent[u] >= 0:
            p = parent[u]
            w = float(sub_d[p, u])
            mst_adj[u].append((p, w))
            mst_adj[p].append((u, w))
        for v in range(k):
            if not in_tree[v] and sub_d[u, v] < min_edge[v]:
                min_edge[v] = float(sub_d[u, v])
                parent[v] = u

    # 3. Tree diameter via two deterministic BFS passes
    def _farthest(src: int) -> tuple[int, list[int], list[float]]:
        dists = [-1.0] * k
        prev = [-1] * k
        dists[src] = 0.0
        q = [src]
        head = 0
        while head < len(q):
            cur = q[head]
            head += 1
            for nxt, w in mst_adj[cur]:
                if dists[nxt] < 0.0:
                    dists[nxt] = dists[cur] + w
                    prev[nxt] = cur
                    q.append(nxt)
        far = max(range(k), key=lambda idx: dists[idx])
        return far, prev, dists

    end_a, _, _ = _farthest(0)
    end_b, prev_b, dists_b = _farthest(end_a)
    diam_len = float(dists_b[end_b])

    path_local: list[int] = []
    cur = end_b
    while cur >= 0:
        path_local.append(cur)
        cur = prev_b[cur]
    path_local.reverse()

    backbone_ratio = len(path_local) / float(k)
    if backbone_ratio < 0.55 or diam_len < 0.28 or len(path_local) < 4:
        return (False, False, 0.5, empty_lut, empty_mask, empty_t)

    # Orient curve deterministically: cool/dark -> warm/bright
    p_start_lab = comp_lab[path_local[0]]
    p_end_lab = comp_lab[path_local[-1]]
    if abs(float(p_start_lab[0] - p_end_lab[0])) >= 0.12:
        if float(p_start_lab[0]) > float(p_end_lab[0]):
            path_local.reverse()
    elif (float(p_start_lab[1]) - float(p_start_lab[2])) > (float(p_end_lab[1]) - float(p_end_lab[2])):
        path_local.reverse()

    # 4. Resample diameter backbone by cumulative OKLab arc length -> 256-entry sRGB LUT
    ordered_lab = comp_lab[path_local]
    seg_lens = np.linalg.norm(np.diff(ordered_lab, axis=0), axis=1)
    cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_s = float(cum_s[-1])
    if total_s <= 1e-6:
        return (False, False, 0.5, empty_lut, empty_mask, empty_t)
    cum_t = cum_s / total_s
    dst_t = np.linspace(0.0, 1.0, 256)
    lut_lab = np.stack([np.interp(dst_t, cum_t, ordered_lab[:, c]) for c in range(3)], axis=-1)
    lut_srgb = oklab_to_srgb(lut_lab)

    # Detect diverging pole structure (interior lightness peak significantly higher than both endpoints)
    L_curve = srgb_to_oklab(lut_srgb)[:, 0]
    L_ends_max = max(float(L_curve[0]), float(L_curve[-1]))
    mid_idx = int(np.argmax(L_curve[64:192])) + 64
    is_div = bool(L_curve[mid_idx] - L_ends_max > 0.08 and abs(float(L_curve[0]) - float(L_curve[-1])) < 0.28)
    midpoint_t = float(mid_idx / 255.0) if is_div else 0.5

    # 5. Project ALL input colors onto reconstructed 1D LUT & validate residual
    in_srgb = np.stack([hex_to_srgb01(h) for h in hex_list], axis=0)
    t_all, res_all = project_colors_onto_lut(in_srgb, lut_srgb)
    member_mask = res_all <= 0.032
    uniq_members = {hex_list[i].upper() for i in range(n_in) if member_mask[i]}
    if len(uniq_members) < min_colors:
        return (False, False, 0.5, empty_lut, empty_mask, empty_t)
    p90_res = float(np.percentile(res_all[member_mask], 90))
    if p90_res > 0.025:
        return (False, False, 0.5, empty_lut, empty_mask, empty_t)

    return (True, is_div, midpoint_t, lut_srgb, member_mask, t_all)


def describe_color_group(hex_str: str, primitive_count: int) -> str:
    """Format human-readable fallback name per Spec Section 4.3: e.g. 'Blue group · 1,234 marks'."""
    L, C, h = hex_to_oklch(hex_str)
    if C < 0.022:
        name = "Light gray" if L >= 0.72 else ("Dark gray" if L <= 0.38 else "Slate")
    elif h < 18.0 or h >= 345.0:
        name = "Pink" if L >= 0.70 else "Red"
    elif h < 42.0:
        name = "Coral" if L >= 0.66 else ("Brown" if L <= 0.46 and C < 0.11 else "Red-orange")
    elif h < 68.0:
        name = "Orange" if C >= 0.10 else "Brown"
    elif h < 92.0:
        name = "Amber" if L < 0.76 else "Gold"
    elif h < 118.0:
        name = "Yellow" if L >= 0.78 else "Olive"
    elif h < 166.0:
        name = "Green"
    elif h < 205.0:
        name = "Teal"
    elif h < 232.0:
        name = "Cyan"
    elif h < 276.0:
        name = "Blue"
    elif h < 306.0:
        name = "Indigo" if L < 0.48 else "Purple"
    else:
        name = "Magenta" if C >= 0.14 else "Rose"
    noun = "mark" if primitive_count == 1 else "marks"
    return f"{name} group · {primitive_count:,} {noun}"


# Prevent pytest from collecting imported helper as a test function
test_2d_image_1d_manifold.__test__ = False  # type: ignore[attr-defined]


# ==============================================================================
# v3.0 Abyssal Foundations: Retinal CSF, Porter-Duff Anti-Illusion,
# White-Paper Figure-Ground Polarity, and Schloss Semantic Affinity
# ==============================================================================


def retinal_csf_ciede2000_matrix(
    srgb_a: np.ndarray,
    srgb_b: np.ndarray | None = None,
    mark_mm_a: np.ndarray | float | None = None,
    mark_mm_b: np.ndarray | float | None = None,
    viewing_distance_mm: float = 400.0,
) -> np.ndarray:
    """Retinal spatial-frequency opponent CSF modulated CIEDE2000 (Mullen 1985; Mantiuk et al., SIGGRAPH 2024).

    Models the physiological cutoff discrepancy between high-frequency achromatic Magnocellular (L+M) pathways
    and low-pass chromatic Parvocellular (L-M, ~5.8 cpd) and Koniocellular (S-(L+M), ~2.9 cpd) pathways.
    Normalized to standard CIEDE2000 at f_ref = 1.0 cpd (~14 mm swatch at 400 mm).
    """
    a_arr = np.atleast_2d(srgb_a)
    b_arr = a_arr if srgb_b is None else np.atleast_2d(srgb_b)
    lab1 = srgb_to_cielab(a_arr)
    lab2 = srgb_to_cielab(b_arr)
    n, m = lab1.shape[0], lab2.shape[0]
    if mark_mm_a is None and mark_mm_b is None:
        return ciede2000_from_cielab_matrix(lab1, lab2)

    da = np.full((n, 1), 14.0, dtype=np.float64) if mark_mm_a is None else np.asarray(mark_mm_a, dtype=np.float64).reshape(n, 1)
    if mark_mm_b is None:
        db = da.T if srgb_b is None else np.full((1, m), 14.0, dtype=np.float64)
    else:
        db = np.asarray(mark_mm_b, dtype=np.float64).reshape(1, m)
    d_eff = np.maximum(0.08, np.minimum(da, db))
    theta_deg = np.clip(2.0 * np.degrees(np.arctan(d_eff / (2.0 * max(50.0, viewing_distance_mm)))), 0.015, 2.0)
    f_cpd = np.clip(1.0 / (2.0 * theta_deg), 0.25, 32.0)

    # Normalized opponent Contrast Sensitivity Functions (anchored at 1.0 cpd)
    s_lum = np.minimum(1.0, np.exp(-((f_cpd / 22.0) ** 1.15)) / np.exp(-((1.0 / 22.0) ** 1.15)))
    s_rg = np.minimum(1.0, np.sqrt((1.0 + (1.0 / 5.8) ** 2) / (1.0 + (f_cpd / 5.8) ** 2)))
    s_by = np.minimum(1.0, np.sqrt((1.0 + (1.0 / 2.9) ** 2) / (1.0 + (f_cpd / 2.9) ** 2)))

    # Opponent-scaled pairwise CIELAB differences followed by CIEDE2000 weighting
    L1, a1, b1 = lab1[:, 0:1], lab1[:, 1:2], lab1[:, 2:3]
    L2, a2, b2 = lab2[:, 0:1].T, lab2[:, 1:2].T, lab2[:, 2:3].T
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    c7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(c7 / (c7 + 25.0**7)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = (L2 - L1) * s_lum
    # Attenuate green-red (a) and blue-yellow (b) vectors via Parvo/Konio spatial sensitivity before C'/H' projection
    a1p_f, a2p_f = a1p * s_rg, a2p * s_rg
    b1_f, b2_f = b1 * s_by, b2 * s_by
    C1p_f, C2p_f = np.hypot(a1p_f, b1_f), np.hypot(a2p_f, b2_f)
    dCp = C2p_f - C1p_f
    prod_C = C1p * C2p
    dh_raw = h2p - h1p
    dhp = np.where(
        prod_C == 0.0,
        0.0,
        np.where(np.abs(dh_raw) <= 180.0, dh_raw, np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0)),
    )
    dHp = 2.0 * np.sqrt(C1p_f * C2p_f) * np.sin(np.radians(0.5 * dhp))
    Lp_bar, Cp_bar = 0.5 * (L1 + L2), 0.5 * (C1p + C2p)
    sum_h = h1p + h2p
    hp_bar = np.where(
        prod_C == 0.0,
        sum_h,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            0.5 * sum_h,
            np.where(sum_h < 360.0, 0.5 * (sum_h + 360.0), 0.5 * (sum_h - 360.0)),
        ),
    )
    T = (
        1.0
        - 0.17 * np.cos(np.radians(hp_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hp_bar))
        + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    cp7 = Cp_bar**7
    RC = 2.0 * np.sqrt(cp7 / (cp7 + 25.0**7))
    SL = 1.0 + (0.015 * ((Lp_bar - 50.0) ** 2)) / np.sqrt(20.0 + (Lp_bar - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC
    return np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH))


def porter_duff_over_srgb(fg_srgb: np.ndarray, bg_srgb: np.ndarray, alpha_fg: float) -> np.ndarray:
    """Porter-Duff 'over' compositing in sRGB [0,1] (non-Abelian for 0 < alpha < 1)."""
    a = float(np.clip(alpha_fg, 0.0, 1.0))
    return np.clip(a * np.asarray(fg_srgb, dtype=np.float64) + (1.0 - a) * np.asarray(bg_srgb, dtype=np.float64), 0.0, 1.0)


def evaluate_alpha_anti_illusion(
    entity_srgb: np.ndarray,
    entity_alphas: np.ndarray,
    overlap_adj: np.ndarray | None = None,
    illusion_de_threshold: float = 8.0,
) -> dict[str, Any]:
    """Evaluate Porter-Duff translucent contrast dilution & False Category Illusion risks (Wang et al., IEEE TVCG).

    Checks:
      1. White-paper diluted APCA |Lc| of `over(c_i, white, alpha_i)`.
      2. For overlapping translucent pairs `(i, j)`, whether either non-Abelian composite `over(c_j, c_i~)` or
         `over(c_i, c_j~)` falls within `illusion_de_threshold` ΔE00 of any third category `k` (creating a false category illusion).
    """
    n = len(entity_srgb)
    white = np.ones(3, dtype=np.float64)
    if n == 0:
        return {"n_translucent": 0, "min_alpha_apca_lc": 65.0, "n_false_category_illusions": 0, "worst_illusion_de00": 99.0}

    comp_white = np.stack([porter_duff_over_srgb(entity_srgb[i], white, float(entity_alphas[i])) for i in range(n)], axis=0)
    apcas = [abs(apca_contrast(comp_white[i], white)) for i in range(n)]
    n_trans = int(np.sum(np.asarray(entity_alphas) < 0.95))

    n_illusions = 0
    worst_de = 99.0
    if n >= 3 and n_trans >= 1:
        for i in range(n):
            for j in range(i + 1, n):
                if float(entity_alphas[i]) >= 0.95 and float(entity_alphas[j]) >= 0.95:
                    continue
                if overlap_adj is not None and float(overlap_adj[i, j]) <= 0.0:
                    continue
                c_ij = porter_duff_over_srgb(entity_srgb[j], comp_white[i], float(entity_alphas[j]))
                c_ji = porter_duff_over_srgb(entity_srgb[i], comp_white[j], float(entity_alphas[i]))
                others_idx = [k for k in range(n) if k not in (i, j)]
                others_rgb = comp_white[others_idx]
                de_pair = float(
                    min(
                        ciede2000_matrix(c_ij[None, :], others_rgb).min(),
                        ciede2000_matrix(c_ji[None, :], others_rgb).min(),
                    )
                )
                worst_de = min(worst_de, de_pair)
                if de_pair < illusion_de_threshold:
                    n_illusions += 1

    return {
        "n_translucent": n_trans,
        "min_alpha_apca_lc": round(float(min(apcas)), 2),
        "n_false_category_illusions": n_illusions,
        "worst_illusion_de00": round(worst_de, 2),
    }


def evaluate_figure_ground_polarity(
    lut_srgb: np.ndarray,
    bg_lstar: float = 100.0,
    is_diverging: bool = False,
) -> dict[str, Any]:
    """Evaluate Dark-is-More cognitive polarity alignment on continuous scales (Schloss et al., IEEE TVCG 2019).

    On light paper (`bg_lstar >= 70`), sequential scales should progress from bright/low-salience ink at t=0
    to darker, higher-salience ink at t=1 (`L*(1) < L*(0)`) so magnitude aligns with visual weight.
    """
    arr = np.atleast_2d(np.clip(np.asarray(lut_srgb, dtype=np.float64), 0.0, 1.0))
    if is_diverging or len(arr) < 2:
        return {"applicable": False, "aligned": True, "lstar_start": 50.0, "lstar_end": 50.0, "high_pole_apca": 60.0}
    lab = srgb_to_cielab(arr)
    l0, l1 = float(lab[0, 0]), float(lab[-1, 0])
    bg_rgb = np.full(3, 1.0 if bg_lstar >= 50.0 else 0.0, dtype=np.float64)
    hi_apca = abs(apca_contrast(arr[-1], bg_rgb))
    lo_apca = abs(apca_contrast(arr[0], bg_rgb))
    if bg_lstar >= 70.0:
        # Dark-is-more on white paper (allow strictly inverted scales OR scales whose low pole is darker & high pole fades to white)
        aligned = bool(l1 <= l0 - 8.0 and hi_apca >= 35.0)
    elif bg_lstar <= 30.0:
        aligned = bool(l1 >= l0 + 8.0 and hi_apca >= 35.0)
    else:
        aligned = True
    return {
        "applicable": True,
        "aligned": aligned,
        "lstar_start": round(l0, 2),
        "lstar_end": round(l1, 2),
        "low_pole_apca": round(lo_apca, 1),
        "high_pole_apca": round(hi_apca, 1),
    }


def align_lut_dark_is_more(stops_hex: Sequence[str], bg_lstar: float = 100.0, is_diverging: bool = False) -> list[str]:
    """Enforce Dark-is-More lightness monotonicity on white paper without perturbing chromatic hue trajectory."""
    if is_diverging or len(stops_hex) < 2 or bg_lstar < 70.0:
        return list(stops_hex)
    srgb = np.stack([hex_to_srgb01(h) for h in stops_hex], axis=0)
    lab = srgb_to_cielab(srgb)
    if float(lab[-1, 0]) > float(lab[0, 0]) + 4.0:
        return list(reversed(stops_hex))
    return list(stops_hex)


_SEM_CTRL_RE = re.compile(r"\b(?:ctrl|control|igg|sham|vehicle|wt|wild[-_\s]?type|placebo|untreated|normal|baseline|ref(?:erence)?|mock|pbs|dmso)\b", re.I)
_SEM_POS_RE = re.compile(r"\b(?:mutant|mut|ko|knockout|tumor|tumour|cancer|hcc|disease|severe|high|hot|treated|case|positive|fail(?:ed)?|risk|malignant)\b", re.I)
_SEM_SAFE_RE = re.compile(r"\b(?:healthy|safe|pass(?:ed)?|clean|recovery|low|benign|plant|forest|eco(?:logical)?)\b", re.I)


def compute_semantic_color_affinity(label: str, cand_srgb: np.ndarray) -> np.ndarray:
    """Compute Schloss Semantic Discriminability affinity scores [0, 1] per candidate color (Mukherjee & Schloss, 2022)."""
    lbl = (label or "").strip()
    n = len(cand_srgb)
    if not lbl or n == 0:
        return np.zeros(n, dtype=np.float64)
    lch = oklab_to_oklch(srgb_to_oklab(np.atleast_2d(cand_srgb)))
    L, C, h = lch[:, 0], lch[:, 1], lch[:, 2]

    if _SEM_CTRL_RE.search(lbl):
        # Neutral / cool slate-blue reference prior (moderate chroma <= 0.115, cool blue-slate hues 210..275 deg)
        h_dist = np.abs(((h - 242.0 + 180.0) % 360.0) - 180.0) / 180.0
        c_pen = np.maximum(0.0, C - 0.115) * 3.0
        return np.clip(1.0 - 0.7 * h_dist - c_pen, 0.0, 1.0)
    if _SEM_POS_RE.search(lbl):
        # Warm terracotta/crimson high-salience perturbation prior (hues 10..58 deg or 342..360)
        h_dist = np.abs(((h - 28.0 + 180.0) % 360.0) - 180.0) / 180.0
        c_bonus = np.clip((C - 0.07) * 2.5, 0.0, 0.35)
        return np.clip(0.85 - 0.85 * h_dist + c_bonus - 0.2 * np.maximum(0.0, L - 0.62), 0.0, 1.0)
    if _SEM_SAFE_RE.search(lbl):
        # Sage/teal prior (140..195 deg)
        h_dist = np.abs(((h - 168.0 + 180.0) % 360.0) - 180.0) / 180.0
        return np.clip(1.0 - 0.85 * h_dist, 0.0, 1.0)
    return np.zeros(n, dtype=np.float64)


def audit_oklch_ramp_uniformity(
    hex_stops: Sequence[str],
    *,
    max_step_cv: float = 0.35,
    min_chroma_for_semantic: float = 0.015,
    allow_neutral_scale: bool = False,
) -> dict[str, Any]:
    """Audit perceptual OKLCH lightness-step uniformity and tinted-neutral discipline (v4.0.0).

    Checks:
      - Monotone perceived lightness progression (`ΔL` sign consistency, skipping diverging midpoints).
      - Step-size coefficient of variation (`CV = sd(|ΔL|) / mean(|ΔL|) <= max_step_cv`).
      - Dead pure-grey semantic ramp guard (flags stops with `max(C) < min_chroma_for_semantic`
        unless `allow_neutral_scale=True`, encouraging tinted neutrals shifted 4°-10° toward primary hue).
    """
    clean_stops = [str(s).strip() for s in hex_stops if str(s).strip().startswith("#")]
    if len(clean_stops) < 3:
        return {
            "passed": True,
            "applicable": False,
            "stop_count": len(clean_stops),
            "lightness_values": [],
            "chroma_values": [],
            "step_cv": 0.0,
            "monotone": True,
            "is_dead_pure_gray": False,
            "findings": [],
        }

    lch = [hex_to_oklch(h) for h in clean_stops]
    Ls = [float(x[0]) for x in lch]
    Cs = [float(x[1]) for x in lch]
    dLs = [Ls[i + 1] - Ls[i] for i in range(len(Ls) - 1)]
    abs_dLs = [abs(d) for d in dLs]
    mean_step = float(np.mean(abs_dLs)) if abs_dLs else 0.0
    sd_step = float(np.std(abs_dLs)) if abs_dLs else 0.0
    step_cv = (sd_step / mean_step) if mean_step > 1e-6 else 0.0
    pos_steps = sum(1 for d in dLs if d > 1e-3)
    neg_steps = sum(1 for d in dLs if d < -1e-3)
    monotone = (pos_steps == 0) or (neg_steps == 0)

    # Check dead pure grey (e.g. #808080 -> #E5E5E5)
    is_dead_pure_gray = bool(max(Cs) < float(min_chroma_for_semantic))
    findings: list[dict[str, Any]] = []

    if is_dead_pure_gray and not allow_neutral_scale:
        findings.append({
            "rule_code": "DEAD_PURE_GRAY_SEMANTIC_RAMP",
            "severity": "MEDIUM",
            "detail": (
                f"Ramp max OKLCH chroma ({max(Cs):.4f}) < {min_chroma_for_semantic:.4f}; "
                "tint neutral ramps subtly toward the primary brand hue instead of dead pure grey."
            ),
        })
    if mean_step > 1e-4 and step_cv > float(max_step_cv):
        findings.append({
            "rule_code": "OKLCH_LIGHTNESS_STEP_NON_UNIFORM",
            "severity": "HIGH",
            "step_cv": round(step_cv, 3),
            "detail": (
                f"OKLCH lightness step CV={step_cv:.3f} exceeds {max_step_cv:.2f}; "
                "perceptual ramp steps are uneven and may distort quantitative gradients."
            ),
        })
    # Flag non-monotone only when it's NOT a clean single-peak diverging ramp
    if not monotone:
        mid_idx = int(np.argmax(Ls))
        is_diverging_peak = 0 < mid_idx < len(Ls) - 1 and all(
            Ls[i] <= Ls[i + 1] + 1e-3 for i in range(mid_idx)
        ) and all(
            Ls[i] >= Ls[i + 1] - 1e-3 for i in range(mid_idx, len(Ls) - 1)
        )
        if not is_diverging_peak:
            findings.append({
                "rule_code": "OKLCH_LIGHTNESS_NON_MONOTONE",
                "severity": "HIGH",
                "detail": f"OKLCH lightness values {[round(v, 3) for v in Ls]} are neither monotone nor cleanly diverging.",
            })

    return {
        "passed": len(findings) == 0,
        "applicable": True,
        "stop_count": len(clean_stops),
        "lightness_values": [round(v, 4) for v in Ls],
        "chroma_values": [round(v, 4) for v in Cs],
        "step_cv": round(step_cv, 4),
        "monotone": monotone,
        "is_dead_pure_gray": is_dead_pure_gray,
        "findings": findings,
    }
