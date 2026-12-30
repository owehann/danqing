"""Local Offline Micrograph / Blot Image Duplication & Splice Forensics (P3-1).

Pure `numpy + scipy.fft + PIL + pikepdf` implementation (zero mandatory CV binary
dependencies; optional `cv2.ORB` candidate boost when installed):
  - Extracts all embedded 2D raster `/XObject` placements from single/all PDF pages
    or local `.png`/`.tif`/`.jpg` raster files.
  - Filters out tiny icons (`min(H, W) < 32`), low-variance solid bars/legends
    (`std < 0.02`), and 1D pure colorbar gradients.
  - Computes 64-bit `8x8` low-frequency DCT `pHash` (`scipy.fft.dctn`) across all
    8 dihedral symmetries plus overlapping `50%`-stride sub-tiles.
  - Verifies exact, rotated/flipped, and cropped/partial-overlap duplications via
    2D Zero-Mean Normalized Cross-Correlation (`ZNCC >= 0.92`) and FFT sliding
    template matching.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import math
import os
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pikepdf
from PIL import Image
from scipy import fft as scipy_fft

try:
    import cv2 as _CV2  # type: ignore[import-not-found]
except ImportError:
    _CV2 = None

DIHEDRAL_TRANSFORMS: tuple[str, ...] = (
    "id",
    "rot90",
    "rot180",
    "rot270",
    "flip_h",
    "flip_v",
    "flip_h_rot90",
    "flip_v_rot90",
)

_RASTER_EXTS = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".webp"}


def apply_dihedral(arr: np.ndarray, transform: str) -> np.ndarray:
    """Apply one of the 8 dihedral group D4 symmetries to a 2D array."""
    if transform == "id":
        return arr
    if transform == "rot90":
        return np.rot90(arr, k=1)
    if transform == "rot180":
        return np.rot90(arr, k=2)
    if transform == "rot270":
        return np.rot90(arr, k=3)
    if transform == "flip_h":
        return np.fliplr(arr)
    if transform == "flip_v":
        return np.flipud(arr)
    if transform == "flip_h_rot90":
        return np.rot90(np.fliplr(arr), k=1)
    if transform == "flip_v_rot90":
        return np.rot90(np.flipud(arr), k=1)
    raise ValueError(f"Unknown dihedral transform: {transform!r}")


def _pil_to_rgb_and_gray01(pil_img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Convert a PIL image to float64 [0, 1] RGB (H,W,3) and luminance grayscale (H,W)."""
    if pil_img.mode == "L":
        g = np.asarray(pil_img, dtype=np.float64) / 255.0
        rgb = np.stack([g, g, g], axis=-1)
        return rgb, g
    rgb = np.asarray(pil_img.convert("RGB"), dtype=np.float64) / 255.0
    g = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    return rgb, g


def _to_gray01(pil_img: Image.Image) -> np.ndarray:
    """Convert a PIL image to float64 [0, 1] luminance grayscale array."""
    _, g = _pil_to_rgb_and_gray01(pil_img)
    return g


def _texture_metrics(gray01: np.ndarray) -> tuple[float, float, float, float]:
    """Return (std, laplacian_energy, active_grad_ratio, flat_ratio) for a 2D [0, 1] image."""
    std_v = float(np.std(gray01))
    if gray01.shape[0] < 3 or gray01.shape[1] < 3:
        return std_v, 0.0, 0.0, 1.0
    lap = float(
        np.mean(
            np.abs(
                gray01[:-2, 1:-1]
                + gray01[2:, 1:-1]
                + gray01[1:-1, :-2]
                + gray01[1:-1, 2:]
                - 4.0 * gray01[1:-1, 1:-1]
            )
        )
    )
    dx = np.abs(gray01[:, 1:] - gray01[:, :-1])
    dy = np.abs(gray01[1:, :] - gray01[:-1, :])
    active_ratio = float(np.mean((dx[:-1, :] + dy[:, :-1]) > 0.03))
    flat_ratio = float(np.mean(dx < 1e-3))
    return std_v, lap, active_ratio, flat_ratio


def _is_eligible_raster(gray01: np.ndarray, min_dim: int = 32, min_std: float = 0.03) -> tuple[bool, str | None]:
    """Filter out tiny icons, solid bars, smooth gradients, and white-background vector diagrams."""
    if gray01.ndim != 2:
        return False, "invalid_ndim"
    h, w = gray01.shape
    if min(h, w) < min_dim:
        return False, "too_small_lt32"
    std_v, lap, active_ratio, flat_ratio = _texture_metrics(gray01)
    if std_v < min_std:
        return False, "low_variance_uniform"
    # Filter pure 1D gradients (e.g. embedded colorbar ramps where every row or column is identical)
    res_col = float(np.std(gray01 - gray01.mean(axis=0, keepdims=True)))
    res_row = float(np.std(gray01 - gray01.mean(axis=1, keepdims=True)))
    if min(res_col, res_row) < 1e-4:
        return False, "pure_1d_gradient"
    if lap < 0.012 or active_ratio < 0.12 or flat_ratio >= 0.72:
        return False, "insufficient_micro_texture"
    return True, None


def _gradient_mag01(gray01: np.ndarray) -> np.ndarray:
    """Compute 2D gradient magnitude map for edge-structure ZNCC verification."""
    dx = gray01[:-1, 1:] - gray01[:-1, :-1]
    dy = gray01[1:, :-1] - gray01[:-1, :-1]
    return np.sqrt(dx * dx + dy * dy)


def compute_dct_phash(gray01: np.ndarray) -> int:
    """Compute 64-bit 8x8 low-frequency DCT perceptual hash from a 2D [0, 1] array."""
    u8 = np.clip(np.rint(gray01 * 255.0), 0, 255).astype(np.uint8)
    im32 = Image.fromarray(u8, mode="L").resize((32, 32), Image.Resampling.BILINEAR)
    arr32 = np.asarray(im32, dtype=np.float64)
    dct = scipy_fft.dctn(arr32, type=2, norm="ortho")
    low = dct[:8, :8].ravel()
    med = float(np.median(low[1:]))
    bits = low > med
    h_val = 0
    for idx, bit in enumerate(bits):
        if bool(bit):
            h_val |= 1 << idx
    return int(h_val)


def hamming_distance_64(h1: int, h2: int) -> int:
    """Return Hamming distance between two 64-bit integer hashes."""
    return (int(h1) ^ int(h2)).bit_count()


def compute_zncc(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Zero-Mean Normalized Cross-Correlation (ZNCC) between two same-shape 2D patches."""
    if a.shape != b.shape:
        h, w = a.shape
        b_u8 = np.clip(np.rint(b * 255.0), 0, 255).astype(np.uint8)
        b = np.asarray(Image.fromarray(b_u8, mode="L").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0
    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))
    na = float(np.sum(a0 * a0))
    nb = float(np.sum(b0 * b0))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.sum(a0 * b0) / math.sqrt(na * nb))


def _resize_gray01(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    if arr.shape == (target_h, target_w):
        return arr
    u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    im = Image.fromarray(u8, mode="L").resize((target_w, target_h), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float64) / 255.0


def _fft_sliding_zncc_peak(
    haystack: np.ndarray,
    needle: np.ndarray,
    *,
    min_patch_std: float = 0.02,
) -> tuple[float, tuple[int, int]] | None:
    """Find maximum valid ZNCC and (top, left) offset of `needle` inside `haystack` using 2D FFT + integral sums."""
    H, W = haystack.shape
    h, w = needle.shape
    if h > H or w > W or h < 16 or w < 16:
        return None
    n_std = float(np.std(needle))
    if n_std < min_patch_std:
        return None

    t0 = needle - float(np.mean(needle))
    t_energy = float(np.sum(t0 * t0))
    if t_energy < 1e-12:
        return None

    # Cross-correlation via convolution with flipped template
    fh = H + h - 1
    fw = W + w - 1
    fft_h = int(scipy_fft.next_fast_len(fh))
    fft_w = int(scipy_fft.next_fast_len(fw))
    corr_full = scipy_fft.irfft2(
        scipy_fft.rfft2(haystack, s=(fft_h, fft_w))
        * scipy_fft.rfft2(t0[::-1, ::-1], s=(fft_h, fft_w)),
        s=(fft_h, fft_w),
    )
    # Valid offsets (y, x) correspond to [h-1 : H, w-1 : W]
    num = corr_full[h - 1 : H, w - 1 : W]

    # 2D integral sums for local mean & variance of haystack windows
    padded = np.pad(haystack, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    s1 = padded.cumsum(axis=0).cumsum(axis=1)
    padded2 = np.pad(haystack * haystack, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    s2 = padded2.cumsum(axis=0).cumsum(axis=1)

    sum_w = s1[h : H + 1, w : W + 1] - s1[0 : H - h + 1, w : W + 1] - s1[h : H + 1, 0 : W - w + 1] + s1[0 : H - h + 1, 0 : W - w + 1]
    sum2_w = s2[h : H + 1, w : W + 1] - s2[0 : H - h + 1, w : W + 1] - s2[h : H + 1, 0 : W - w + 1] + s2[0 : H - h + 1, 0 : W - w + 1]

    n_pix = float(h * w)
    var_w = np.maximum(0.0, sum2_w - (sum_w * sum_w) / n_pix)
    valid_mask = (var_w / n_pix) >= (min_patch_std * min_patch_std)
    if not np.any(valid_mask):
        return None

    denom = np.sqrt(np.maximum(var_w, 1e-12) * t_energy)
    zncc_map = np.where(valid_mask, num / denom, -1.0)
    flat_idx = int(np.argmax(zncc_map))
    best_y, best_x = divmod(flat_idx, zncc_map.shape[1])
    return float(zncc_map[best_y, best_x]), (int(best_y), int(best_x))


def _bbox_iou(b1: tuple[float, float, float, float] | None, b2: tuple[float, float, float, float] | None) -> float:
    if b1 is None or b2 is None:
        return 0.0
    ix0 = max(b1[0], b2[0])
    iy0 = max(b1[1], b2[1])
    ix1 = min(b1[2], b2[2])
    iy1 = min(b1[3], b2[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    a1 = max(1e-9, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1e-9, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / max(1e-9, a1 + a2 - inter)


def _saturation_stats(rgb01: np.ndarray | None) -> tuple[float, float, float]:
    """Return (mean, std, p95) of RGB pixel saturation `max(R,G,B) - min(R,G,B)`."""
    if rgb01 is None or rgb01.ndim != 3 or rgb01.shape[2] < 3:
        return 0.0, 0.0, 0.0
    sat = np.max(rgb01[..., :3], axis=-1) - np.min(rgb01[..., :3], axis=-1)
    return float(np.mean(sat)), float(np.std(sat)), float(np.percentile(sat, 95))


def _decode_pdf_image_to_rgb_and_gray01(xo: pikepdf.Object) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        pimg = pikepdf.PdfImage(xo)
        pil_im = pimg.as_pil_image()
        return _pil_to_rgb_and_gray01(pil_im)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        try:
            w = int(xo.get("/Width", 0))
            h = int(xo.get("/Height", 0))
            raw = xo.read_bytes()
            if w > 0 and h > 0:
                if len(raw) == w * h * 3:
                    rgb = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).astype(np.float64) / 255.0
                    g = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
                    return rgb, g
                if len(raw) == w * h:
                    g = np.frombuffer(raw, dtype=np.uint8).reshape((h, w)).astype(np.float64) / 255.0
                    return np.stack([g, g, g], axis=-1), g
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            return None
    return None


def _mm2d(
    m1: tuple[float, float, float, float, float, float],
    m2: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def extract_pdf_raster_occurrences(
    pdf_bytes_or_path: bytes | str | Path,
    page_index: int = -1,
    *,
    source_label: str = "",
) -> tuple[list[dict[str, Any]], int]:
    """Extract all distinct raster `/Image` XObject placements across single or all PDF pages."""
    if isinstance(pdf_bytes_or_path, (bytes, bytearray)):
        pdf_bytes = bytes(pdf_bytes_or_path)
        lbl_prefix = source_label or "document.pdf"
    else:
        p = Path(pdf_bytes_or_path).expanduser().resolve()
        pdf_bytes = p.read_bytes()
        lbl_prefix = source_label or p.name

    occurrences: list[dict[str, Any]] = []
    with pikepdf.open(io.BytesIO(pdf_bytes)) as doc:
        n_pages = len(doc.pages)
        page_indices = list(range(n_pages)) if page_index < 0 else ([page_index] if 0 <= page_index < n_pages else [])
        for p_idx in page_indices:
            pg = doc.pages[p_idx]
            placed_objgens: set[tuple[int, int]] = set()
            occ_counter = 0

            def _walk_stream(
                stream_obj: pikepdf.Object,
                resources: pikepdf.Object | None,
                ctm0: tuple[float, float, float, float, float, float],
                depth: int,
            ) -> None:
                nonlocal occ_counter
                if depth > 6:
                    return
                try:
                    ops = pikepdf.parse_content_stream(stream_obj)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    return
                ctm = ctm0
                stack: list[tuple[float, float, float, float, float, float]] = []
                xobjs = resources.get("/XObject") if resources else None
                for operands, operator in ops:
                    op = str(operator)
                    if op == "q":
                        stack.append(ctm)
                    elif op == "Q":
                        if stack:
                            ctm = stack.pop()
                    elif op == "cm" and len(operands) >= 6:
                        mat = tuple(float(x) for x in operands[:6])
                        ctm = _mm2d(ctm, mat)  # type: ignore[arg-type]
                    elif op == "Do" and len(operands) >= 1 and xobjs is not None:
                        x_name = str(operands[0])
                        if x_name not in xobjs:
                            continue
                        xo = xobjs[x_name]
                        st = str(xo.get("/Subtype", ""))
                        if st == "/Form":
                            f_res = xo.get("/Resources") or resources
                            f_mat = tuple(float(v) for v in xo.Matrix) if "/Matrix" in xo else (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
                            _walk_stream(xo, f_res, _mm2d(ctm, f_mat), depth + 1)  # type: ignore[arg-type]
                        elif st == "/Image":
                            decoded = _decode_pdf_image_to_rgb_and_gray01(xo)
                            if decoded is None:
                                continue
                            rgb, gray = decoded
                            sat_mean, sat_std, sat_p95 = _saturation_stats(rgb)
                            corners = [
                                (ctm[0] * u + ctm[2] * v + ctm[4], ctm[1] * u + ctm[3] * v + ctm[5])
                                for u, v in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
                            ]
                            xs = [pt[0] for pt in corners]
                            ys = [pt[1] for pt in corners]
                            bbox = (min(xs), min(ys), max(xs), max(ys))
                            occ_counter += 1
                            og = tuple(int(v) for v in getattr(xo, "objgen", (0, 0)))
                            placed_objgens.add(og)  # type: ignore[arg-type]
                            occurrences.append(
                                {
                                    "page_index": p_idx,
                                    "object_name": f"{lbl_prefix}:p{p_idx}:{x_name}#{occ_counter}",
                                    "xobject_name": x_name,
                                    "bbox": bbox,
                                    "gray01": gray,
                                    "sat_mean": sat_mean,
                                    "sat_std": sat_std,
                                    "sat_p95": sat_p95,
                                    "shape": gray.shape,
                                }
                            )

            _walk_stream(pg, pg.get("/Resources"), (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), 0)

            # Fallback: scan unplaced /Image XObjects in page resources if stream parsing yielded none
            res = pg.get("/Resources")
            xobjs = res.get("/XObject") if res else None
            if xobjs is not None:
                for xk in xobjs.keys():
                    xo = xobjs[xk]
                    if str(xo.get("/Subtype", "")) == "/Image":
                        og = tuple(int(v) for v in getattr(xo, "objgen", (0, 0)))
                        if og in placed_objgens and og != (0, 0):
                            continue
                        decoded = _decode_pdf_image_to_rgb_and_gray01(xo)
                        if decoded is None:
                            continue
                        rgb, gray = decoded
                        sat_mean, sat_std, sat_p95 = _saturation_stats(rgb)
                        occ_counter += 1
                        occurrences.append(
                            {
                                "page_index": p_idx,
                                "object_name": f"{lbl_prefix}:p{p_idx}:{xk}#{occ_counter}",
                                "xobject_name": str(xk),
                                "bbox": None,
                                "gray01": gray,
                                "sat_mean": sat_mean,
                                "sat_std": sat_std,
                                "sat_p95": sat_p95,
                                "shape": gray.shape,
                            }
                        )
    return occurrences, len(page_indices)


def _extract_subtiles(gray01: np.ndarray, *, min_dim: int = 32, min_std: float = 0.03) -> list[dict[str, Any]]:
    """Slice eligible rasters (>= 64x64) into 50%-stride overlapping sub-tiles passing micro-texture gate."""
    h, w = gray01.shape
    if h < 64 or w < 64:
        return []
    th = max(min_dim, h // 2)
    tw = max(min_dim, w // 2)
    sy = max(16, th // 2)
    sx = max(16, tw // 2)

    ys = sorted({0, min(sy, h - th), h - th})
    xs = sorted({0, min(sx, w - tw), w - tw})

    tiles: list[dict[str, Any]] = []
    for y0 in ys:
        for x0 in xs:
            patch = gray01[y0 : y0 + th, x0 : x0 + tw]
            ok_tile, _ = _is_eligible_raster(patch, min_dim=min_dim, min_std=min_std)
            if not ok_tile:
                continue
            tiles.append(
                {
                    "y0": y0,
                    "x0": x0,
                    "y1": y0 + th,
                    "x1": x0 + tw,
                    "patch": patch,
                    "phashes": {t: compute_dct_phash(apply_dihedral(patch, t)) for t in DIHEDRAL_TRANSFORMS},
                }
            )
    return tiles


def _cv2_orb_score(a: np.ndarray, b: np.ndarray) -> int | None:
    """Optional cv2.ORB keypoint match boost; returns None when cv2 is unavailable (UNVERIFIED_ENV)."""
    if _CV2 is None:
        return None
    try:
        ua = np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8)
        ub = np.clip(np.rint(b * 255.0), 0, 255).astype(np.uint8)
        orb = _CV2.ORB_create(nfeatures=250)
        _, da = orb.detectAndCompute(ua, None)
        _, db = orb.detectAndCompute(ub, None)
        if da is None or db is None or len(da) < 4 or len(db) < 4:
            return 0
        bf = _CV2.BFMatcher(_CV2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(da, db)
        return sum(1 for m in matches if m.distance <= 38)
    except (ValueError, TypeError, RuntimeError):
        return 0


def _prepare_indexed_item(occ: dict[str, Any]) -> dict[str, Any]:
    gray = occ["gray01"]
    phashes = {t: compute_dct_phash(apply_dihedral(gray, t)) for t in DIHEDRAL_TRANSFORMS}
    tiles = _extract_subtiles(gray)
    return {
        **occ,
        "phashes": phashes,
        "tiles": tiles,
    }


def _is_brightfield_vs_merge(item_a: dict[str, Any], item_b: dict[str, Any]) -> bool:
    """Protect legitimate same-FOV Brightfield (grayscale) vs Fluorescence Merge (color overlay) pairs."""
    def _is_achromatic(it: dict[str, Any]) -> bool:
        return float(it.get("sat_mean", 0.0)) < 0.05

    def _has_fluor_overlay(it: dict[str, Any]) -> bool:
        return float(it.get("sat_std", 0.0)) > 0.06 or float(it.get("sat_p95", 0.0)) > 0.25

    return (_is_achromatic(item_a) and _has_fluor_overlay(item_b)) or (
        _is_achromatic(item_b) and _has_fluor_overlay(item_a)
    )


def _check_full_pair(
    item_a: dict[str, Any],
    item_b: dict[str, Any],
    *,
    zncc_threshold: float,
    phash_max_hamming: int,
    allow_direct_scan: bool,
    orb_env_stats: dict[str, int] | None = None,
) -> dict[str, Any] | None:
    ga = item_a["gray01"]
    gb = item_b["gray01"]
    ha, wa = ga.shape
    ar_a = wa / max(1.0, float(ha))

    ph_a_id = item_a["phashes"]["id"]
    best_match: dict[str, Any] | None = None
    bf_merge_pair = _is_brightfield_vs_merge(item_a, item_b)

    for tr in DIHEDRAL_TRANSFORMS:
        gb_t = apply_dihedral(gb, tr)
        hb_t, wb_t = gb_t.shape
        ar_b = wb_t / max(1.0, float(hb_t))
        if max(ar_a / max(1e-6, ar_b), ar_b / max(1e-6, ar_a)) > 1.35:
            continue
        shape_rel_diff = max(abs(ha - hb_t) / max(1, max(ha, hb_t)), abs(wa - wb_t) / max(1, max(wa, wb_t)))
        if tr == "id" and shape_rel_diff <= 0.05 and bf_merge_pair:
            continue

        hd = hamming_distance_64(ph_a_id, item_b["phashes"][tr])
        if not allow_direct_scan and hd > phash_max_hamming:
            orb_sc = _cv2_orb_score(ga, gb_t)
            if orb_sc is None:
                if orb_env_stats is not None:
                    orb_env_stats["orb_skipped_pairs"] = orb_env_stats.get("orb_skipped_pairs", 0) + 1
                continue
            if orb_sc < 8:
                continue

        # Normalize to comparable resolution (cap max dimension at 256 px for fast high-precision ZNCC)
        max_h = min(256, max(ha, hb_t))
        max_w = min(256, max(wa, wb_t))
        pa = _resize_gray01(ga, max_h, max_w)
        pb = _resize_gray01(gb_t, max_h, max_w)
        zncc = compute_zncc(pa, pb)
        if zncc < zncc_threshold:
            continue
        grad_zncc = compute_zncc(_gradient_mag01(pa), _gradient_mag01(pb))
        if grad_zncc < 0.72:
            continue
        if best_match is None or zncc > best_match["zncc"]:
            rule = (
                "IMAGE_DUPLICATION_EXACT"
                if (tr == "id" and shape_rel_diff <= 0.12)
                else "IMAGE_DUPLICATION_ROTATED_OR_FLIPPED"
            )
            best_match = {
                "rule_code": rule,
                "page_a": int(item_a["page_index"]),
                "page_b": int(item_b["page_index"]),
                "object_a": str(item_a["object_name"]),
                "object_b": str(item_b["object_name"]),
                "transform": tr,
                "zncc": round(float(zncc), 5),
                "grad_zncc": round(float(grad_zncc), 5),
                "hamming_distance": int(hd),
            }
    return best_match


def _verify_fft_crop_overlap(
    big: np.ndarray,
    small: np.ndarray,
    *,
    transform: str,
    zncc_threshold: float,
    grad_zncc_threshold: float = 0.80,
) -> tuple[float, float, int] | None:
    """Detect whether `small` (or transformed `small`) appears inside `big` via gray + gradient ZNCC."""
    sm_t = apply_dihedral(small, transform)
    H, W = big.shape
    h, w = sm_t.shape
    if h > H or w > W or min(h, w) < 24:
        return None
    ok_sm, _ = _is_eligible_raster(sm_t, min_dim=24, min_std=0.03)
    if not ok_sm:
        return None
    eff_thresh = max(float(zncc_threshold), 0.94)

    def _eval_patch(yy: int, xx: int) -> tuple[float, float] | None:
        patch = big[yy : yy + h, xx : xx + w]
        ok_p, _ = _is_eligible_raster(patch, min_dim=24, min_std=0.03)
        if not ok_p:
            return None
        z = compute_zncc(patch, sm_t)
        if z < eff_thresh:
            return None
        gz = compute_zncc(_gradient_mag01(patch), _gradient_mag01(sm_t))
        if gz < grad_zncc_threshold:
            return None
        return z, gz

    # Downsample both proportionally if large so FFT runs in milliseconds, then verify on full-res crop
    scale = min(1.0, 192.0 / float(max(H, W)))
    if scale < 0.99:
        Hs, Ws = max(32, int(round(H * scale))), max(32, int(round(W * scale)))
        hs, ws = max(16, int(round(h * scale))), max(16, int(round(w * scale)))
        if hs <= Hs and ws <= Ws:
            big_s = _resize_gray01(big, Hs, Ws)
            sm_s = _resize_gray01(sm_t, hs, ws)
            pk = _fft_sliding_zncc_peak(big_s, sm_s, min_patch_std=0.03)
            if pk is None or pk[0] < eff_thresh - 0.10:
                return None
            ys_p, xs_p = pk[1]
            y0 = max(0, min(H - h, int(round(ys_p / scale))))
            x0 = max(0, min(W - w, int(round(xs_p / scale))))
            best_pair: tuple[float, float, int, int] | None = None
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    yy = y0 + dy
                    xx = x0 + dx
                    if 0 <= yy and yy + h <= H and 0 <= xx and xx + w <= W:
                        ev = _eval_patch(yy, xx)
                        if ev is not None and (best_pair is None or ev[0] > best_pair[0]):
                            best_pair = (ev[0], ev[1], yy, xx)
            if best_pair is not None:
                bz, bgz, by, bx = best_pair
                hd = hamming_distance_64(compute_dct_phash(big[by : by + h, bx : bx + w]), compute_dct_phash(sm_t))
                return bz, bgz, hd
            return None

    pk_full = _fft_sliding_zncc_peak(big, sm_t, min_patch_std=0.03)
    if pk_full is None or pk_full[0] < eff_thresh - 0.02:
        return None
    y0, x0 = pk_full[1]
    ev_full = _eval_patch(y0, x0)
    if ev_full is not None:
        z_exact, gz_exact = ev_full
        hd = hamming_distance_64(compute_dct_phash(big[y0 : y0 + h, x0 : x0 + w]), compute_dct_phash(sm_t))
        return z_exact, gz_exact, hd
    return None


def _check_partial_overlap_pair(
    item_a: dict[str, Any],
    item_b: dict[str, Any],
    *,
    zncc_threshold: float,
    phash_max_hamming: int,
    allow_fft_scan: bool,
) -> dict[str, Any] | None:
    ga = item_a["gray01"]
    gb = item_b["gray01"]
    ha, wa = ga.shape
    hb, wb = gb.shape
    same_shape = max(abs(ha - hb) / max(1, max(ha, hb)), abs(wa - wb) / max(1, max(wa, wb))) <= 0.05
    protect_id_bf_merge = same_shape and _is_brightfield_vs_merge(item_a, item_b)
    eff_sub_thresh = max(float(zncc_threshold), 0.94)

    # 1. Sub-tile pHash lookup (catches rescaled crops and 50%-stride shifted overlaps across all 8 symmetries)
    best_hit: dict[str, Any] | None = None
    tiles_a = item_a["tiles"] or [{"patch": ga, "phashes": item_a["phashes"]}]
    tiles_b = item_b["tiles"] or [{"patch": gb, "phashes": item_b["phashes"]}]

    for ta in tiles_a:
        pa = ta["patch"]
        ph_a = ta["phashes"]["id"]
        tha, twa = pa.shape
        ar_a = twa / max(1.0, float(tha))
        for tb in tiles_b:
            pb = tb["patch"]
            for tr in DIHEDRAL_TRANSFORMS:
                if tr == "id" and protect_id_bf_merge:
                    continue
                hd = hamming_distance_64(ph_a, tb["phashes"][tr])
                if hd > phash_max_hamming:
                    continue
                pb_t = apply_dihedral(pb, tr)
                thb, twb = pb_t.shape
                ar_b = twb / max(1.0, float(thb))
                if max(ar_a / max(1e-6, ar_b), ar_b / max(1e-6, ar_a)) > 1.35:
                    continue
                pb_cmp = _resize_gray01(pb_t, tha, twa) if (tha, twa) != (thb, twb) else pb_t
                z = compute_zncc(pa, pb_cmp)
                if z < eff_sub_thresh:
                    continue
                gz = compute_zncc(_gradient_mag01(pa), _gradient_mag01(pb_cmp))
                if gz < 0.80:
                    continue
                if best_hit is None or z > best_hit["zncc"]:
                    best_hit = {
                        "rule_code": "IMAGE_DUPLICATION_PARTIAL_OVERLAP",
                        "page_a": int(item_a["page_index"]),
                        "page_b": int(item_b["page_index"]),
                        "object_a": str(item_a["object_name"]),
                        "object_b": str(item_b["object_name"]),
                        "transform": f"subtile_{tr}",
                        "zncc": round(float(z), 5),
                        "grad_zncc": round(float(gz), 5),
                        "hamming_distance": int(hd),
                    }
    if best_hit is not None:
        return best_hit

    if not allow_fft_scan:
        return None

    # 2. Unaligned crop / shifted overlap via FFT sliding ZNCC
    area_a = ha * wa
    area_b = hb * wb
    if area_b < 0.90 * area_a:
        for tr in DIHEDRAL_TRANSFORMS:
            if tr == "id" and protect_id_bf_merge:
                continue
            res = _verify_fft_crop_overlap(ga, gb, transform=tr, zncc_threshold=zncc_threshold)
            if res is not None:
                z, gz, hd = res
                return {
                    "rule_code": "IMAGE_DUPLICATION_PARTIAL_OVERLAP",
                    "page_a": int(item_a["page_index"]),
                    "page_b": int(item_b["page_index"]),
                    "object_a": str(item_a["object_name"]),
                    "object_b": str(item_b["object_name"]),
                    "transform": f"crop_{tr}",
                    "zncc": round(float(z), 5),
                    "grad_zncc": round(float(gz), 5),
                    "hamming_distance": int(hd),
                }
    elif area_a < 0.90 * area_b:
        for tr in DIHEDRAL_TRANSFORMS:
            if tr == "id" and protect_id_bf_merge:
                continue
            res = _verify_fft_crop_overlap(gb, ga, transform=tr, zncc_threshold=zncc_threshold)
            if res is not None:
                z, gz, hd = res
                return {
                    "rule_code": "IMAGE_DUPLICATION_PARTIAL_OVERLAP",
                    "page_a": int(item_a["page_index"]),
                    "page_b": int(item_b["page_index"]),
                    "object_a": str(item_a["object_name"]),
                    "object_b": str(item_b["object_name"]),
                    "transform": f"crop_{tr}",
                    "zncc": round(float(z), 5),
                    "grad_zncc": round(float(gz), 5),
                    "hamming_distance": int(hd),
                }

    # Case 2b: two comparable-size images sharing a shifted/cropped sub-region
    for ta in item_a["tiles"]:
        for tr in DIHEDRAL_TRANSFORMS:
            if tr == "id" and protect_id_bf_merge:
                continue
            res = _verify_fft_crop_overlap(gb, ta["patch"], transform=tr, zncc_threshold=zncc_threshold)
            if res is not None:
                z, gz, hd = res
                return {
                    "rule_code": "IMAGE_DUPLICATION_PARTIAL_OVERLAP",
                    "page_a": int(item_a["page_index"]),
                    "page_b": int(item_b["page_index"]),
                    "object_a": str(item_a["object_name"]),
                    "object_b": str(item_b["object_name"]),
                    "transform": f"partial_overlap_{tr}",
                    "zncc": round(float(z), 5),
                    "grad_zncc": round(float(gz), 5),
                    "hamming_distance": int(hd),
                }
    return None


def audit_image_duplications(
    target: bytes | str | Path | Sequence[str | Path | dict[str, Any]],
    *,
    page_index: int = 0,
    zncc_threshold: float = 0.92,
    phash_max_hamming: int = 14,
    require_orb: bool = False,
) -> dict[str, Any]:
    """Audit a PDF (single/all pages), raster image, directory, or list of raster paths for duplications."""
    raw_occurrences: list[dict[str, Any]] = []
    pages_scanned = 0

    def _add_path(p_in: Path) -> None:
        nonlocal pages_scanned
        p = p_in.expanduser().resolve()
        ext = p.suffix.lower()
        if ext == ".pdf":
            occs, p_n = extract_pdf_raster_occurrences(p, page_index=page_index, source_label=p.name)
            raw_occurrences.extend(occs)
            pages_scanned += p_n
        elif ext in _RASTER_EXTS:
            with Image.open(p) as im:
                rgb, gray = _pil_to_rgb_and_gray01(im)
            sat_mean, sat_std, sat_p95 = _saturation_stats(rgb)
            raw_occurrences.append(
                {
                    "page_index": 0,
                    "object_name": p.name,
                    "xobject_name": p.name,
                    "bbox": None,
                    "gray01": gray,
                    "sat_mean": sat_mean,
                    "sat_std": sat_std,
                    "sat_p95": sat_p95,
                    "shape": gray.shape,
                }
            )
            pages_scanned += 1

    if isinstance(target, (bytes, bytearray)):
        occs, p_n = extract_pdf_raster_occurrences(bytes(target), page_index=page_index)
        raw_occurrences.extend(occs)
        pages_scanned += p_n
    elif isinstance(target, (str, Path)):
        tp = Path(target).expanduser().resolve()
        if tp.is_dir():
            for fp in sorted(tp.rglob("*")):
                if fp.is_file() and (fp.suffix.lower() == ".pdf" or fp.suffix.lower() in _RASTER_EXTS):
                    _add_path(fp)
        else:
            _add_path(tp)
    else:
        for item in target:
            if isinstance(item, dict) and "gray01" in item:
                raw_occurrences.append(item)
            elif isinstance(item, (str, Path)):
                _add_path(Path(item))

    eligible: list[dict[str, Any]] = []
    filtered_out = 0
    for occ in raw_occurrences:
        ok, _ = _is_eligible_raster(occ["gray01"])
        if not ok:
            filtered_out += 1
            continue
        eligible.append(_prepare_indexed_item(occ))

    n_el = len(eligible)
    allow_direct_scan = n_el <= 40
    allow_fft_scan = n_el <= 24

    findings: list[dict[str, Any]] = []
    orb_env_stats: dict[str, int] = {"orb_skipped_pairs": 0}
    for i in range(n_el):
        for j in range(i + 1, n_el):
            ia, ib = eligible[i], eligible[j]
            # Never compare identical self-region placement on the same page
            if (
                ia["page_index"] == ib["page_index"]
                and ia["object_name"].split("#")[0] == ib["object_name"].split("#")[0]
                and _bbox_iou(ia.get("bbox"), ib.get("bbox")) >= 0.85
            ):
                continue

            full_hit = _check_full_pair(
                ia,
                ib,
                zncc_threshold=zncc_threshold,
                phash_max_hamming=phash_max_hamming,
                allow_direct_scan=allow_direct_scan,
                orb_env_stats=orb_env_stats,
            )
            if full_hit is not None:
                findings.append(full_hit)
                continue

            part_hit = _check_partial_overlap_pair(
                ia,
                ib,
                zncc_threshold=zncc_threshold,
                phash_max_hamming=phash_max_hamming,
                allow_fft_scan=allow_fft_scan,
            )
            if part_hit is not None:
                findings.append(part_hit)

    orb_skipped = int(orb_env_stats.get("orb_skipped_pairs", 0))
    orb_unverified = bool(_CV2 is None and n_el > 0 and (require_orb or orb_skipped > 0))
    unverified_env_count = max(1 if orb_unverified else 0, orb_skipped)
    if _CV2 is not None:
        orb_status = "AVAILABLE"
    elif orb_unverified:
        orb_status = "UNVERIFIED_ENV"
    else:
        orb_status = "NOT_NEEDED_DIRECT_SCAN"

    if n_el == 0:
        status = "NO_ELIGIBLE_RASTERS"
    elif findings:
        status = "ANOMALIES_DETECTED"
    elif orb_unverified:
        status = "UNVERIFIED_ENV"
    else:
        status = "CLEAN"
    return {
        "status": status,
        "clean": (len(findings) == 0 and not orb_unverified),
        "orb_status": orb_status,
        "unverified_env_count": unverified_env_count,
        "rasters_scanned": len(raw_occurrences),
        "rasters_eligible": n_el,
        "rasters_filtered_out": filtered_out,
        "pages_scanned": pages_scanned,
        "cv2_orb_available": bool(_CV2 is not None),
        "n_findings": len(findings),
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# v3.3.0: Live Slides vs Local Plates Zero-Pixel Shift-Invariant Sync Gate
# ---------------------------------------------------------------------------

def _estimate_border_bg_rgb(rgb: np.ndarray) -> np.ndarray:
    """Estimate background RGB from perimeter/corner pixels (immune to warm-ivory #F6F5F1 vs #FFFFFF)."""
    h, w = rgb.shape[:2]
    if h < 4 or w < 4:
        return np.array([255.0, 255.0, 255.0], dtype=np.float64)
    border = np.concatenate(
        [
            rgb[0, :, :],
            rgb[h - 1, :, :],
            rgb[:, 0, :],
            rgb[:, w - 1, :],
        ],
        axis=0,
    ).astype(np.float64)
    return np.median(border, axis=0)


def _foreground_content_mask(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Compute foreground content mask robust to warm-ivory #F6F5F1 (BT.709 lum 244.9238) and off-white canvases."""
    bg = _estimate_border_bg_rgb(rgb)
    bg_lum = float(0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2])
    rgb_f = rgb.astype(np.float64)
    dist = np.sqrt(np.sum((rgb_f - bg[None, None, :]) ** 2, axis=2))
    if bg_lum >= 220.0:
        # Light/warm-ivory canvas: exclude near-white/ivory borders (lum >= 238.0) AND pixels close to estimated bg
        lum_cut = min(238.0, bg_lum - 8.0)
        return (gray < lum_cut) & (dist > 14.0)
    # Dark canvas (e.g. navy cover): foreground differs significantly from dark background
    return dist > 18.0


def _strip_slide_footer_band(rgb: np.ndarray) -> np.ndarray:
    """Strip a narrow native slide footer band in the bottom 7% (y >= 0.93*h) below the lowest clear whitespace gap.

    Never blindly crops when no genuine whitespace gap separates a bottom footer band from main content.
    """
    h = rgb.shape[0]
    if h < 100:
        return rgb
    gray = 0.2126 * rgb[..., 0].astype(np.float64) + 0.7152 * rgb[..., 1].astype(np.float64) + 0.0722 * rgb[..., 2].astype(np.float64)
    fg_mask = _foreground_content_mask(rgb, gray)
    row_has_ink = fg_mask.mean(axis=1) > 0.002
    footer_zone_start = int(h * 0.93)
    if not bool(row_has_ink[footer_zone_start:].any()):
        return rgb
    # Find whitespace gaps above bottom footer ink inside [0.88*h, h)
    y_start = int(h * 0.88)
    y_end = h
    gaps: list[tuple[int, int]] = []  # (gap_len, gap_start_y)
    run_len = 0
    run_start = y_start
    for y in range(y_start, y_end):
        if not row_has_ink[y]:
            if run_len == 0:
                run_start = y
            run_len += 1
        else:
            if run_len >= 8 and y >= footer_zone_start:
                gaps.append((run_len, run_start))
            run_len = 0
    if not gaps:
        return rgb
    # Pick the LOWEST (bottom-most) gap immediately above the footer band (never max gap at 0.85*h)
    _best_len, best_start = max(gaps, key=lambda item: (item[1], item[0]))
    if best_start < int(h * 0.88):
        return rgb
    return rgb[:best_start]


def _luminance_grad_mag(lum: np.ndarray) -> np.ndarray:
    """Compute central-difference luminance gradient magnitude (in [0, 255] intensity units per px)."""
    gy = np.zeros_like(lum, dtype=np.float64)
    gx = np.zeros_like(lum, dtype=np.float64)
    if lum.shape[0] >= 3:
        gy[1:-1, :] = 0.5 * (lum[2:, :] - lum[:-2, :])
    if lum.shape[1] >= 3:
        gx[:, 1:-1] = 0.5 * (lum[:, 2:] - lum[:, :-2])
    return np.hypot(gx, gy)


def _shift_invariant_ink_diff(
    slide_rgb: np.ndarray,
    plate_rgb: np.ndarray,
    *,
    ink_thresh: float = 200.0,
    tol_thresh: float = 235.0,
    dilate_px: int = 3,
    grad_thresh: float = 20.0,
    grad_dilate_px: int = 1,
    skip_footer_strip: bool = False,
) -> dict[str, int]:
    """Compute shift-invariant morphological ink diff between a slide render and its local plate."""
    from scipy.ndimage import binary_dilation, binary_erosion

    s_body = slide_rgb if skip_footer_strip else _strip_slide_footer_band(slide_rgb)
    sg = 0.2126 * s_body[..., 0].astype(np.float64) + 0.7152 * s_body[..., 1].astype(np.float64) + 0.0722 * s_body[..., 2].astype(np.float64)
    pg = 0.2126 * plate_rgb[..., 0].astype(np.float64) + 0.7152 * plate_rgb[..., 1].astype(np.float64) + 0.0722 * plate_rgb[..., 2].astype(np.float64)

    sy, sx = np.where(_foreground_content_mask(s_body, sg))
    py, px = np.where(_foreground_content_mask(plate_rgb, pg))
    if len(sy) == 0 or len(py) == 0:
        if len(sy) == 0 and len(py) == 0:
            p_res_bg = np.asarray(
                Image.fromarray(plate_rgb).resize((s_body.shape[1], s_body.shape[0]), Image.Resampling.LANCZOS),
                dtype=np.float64,
            )
            bg_diff_px = int((np.abs(s_body.astype(np.float64) - p_res_bg).max(axis=-1) > 60.0).sum())
            if bg_diff_px >= 25:
                return {
                    "only_slide_px": bg_diff_px,
                    "only_plate_px": bg_diff_px,
                    "struct_only_slide_px": 0,
                    "struct_only_plate_px": 0,
                    "chroma_swap_px": bg_diff_px,
                    "total_ink_diff_px": bg_diff_px * 2,
                }
        return {
            "only_slide_px": int(len(sy)),
            "only_plate_px": int(len(py)),
            "struct_only_slide_px": int(len(sy)),
            "struct_only_plate_px": int(len(py)),
            "chroma_swap_px": 0,
            "total_ink_diff_px": int(len(sy) + len(py)),
        }

    scrop = s_body[int(sy.min()):int(sy.max()) + 1, int(sx.min()):int(sx.max()) + 1]
    pcrop = plate_rgb[int(py.min()):int(py.max()) + 1, int(px.min()):int(px.max()) + 1]
    pres = np.asarray(
        Image.fromarray(pcrop).resize((scrop.shape[1], scrop.shape[0]), Image.Resampling.LANCZOS),
        dtype=np.float64,
    )
    sf = scrop.astype(np.float64)
    sg_c = 0.2126 * sf[..., 0] + 0.7152 * sf[..., 1] + 0.0722 * sf[..., 2]
    pg_c = 0.2126 * pres[..., 0] + 0.7152 * pres[..., 1] + 0.0722 * pres[..., 2]

    s_ink = sg_c < float(ink_thresh)
    p_ink = pg_c < float(ink_thresh)
    s_tol = binary_dilation(sg_c < float(tol_thresh), iterations=int(dilate_px))
    p_tol = binary_dilation(pg_c < float(tol_thresh), iterations=int(dilate_px))

    struct_only_s = int((s_ink & ~p_tol).sum())
    struct_only_p = int((p_ink & ~s_tol).sum())
    # v5.1.0 chromatic-swap sentinel: iterations=1 + luminance ceiling 230.0 so thin colored lines
    # and bright markers are inspected while dilated luminance-gradient edge zones suppress AA noise.
    chroma_swap_px = 0
    chroma_ceiling = 230.0
    chroma_ink_s = sg_c < chroma_ceiling
    chroma_ink_p = pg_c < chroma_ceiling
    shared_interior = binary_erosion(chroma_ink_s & chroma_ink_p, iterations=1)
    if shared_interior.any() and float(grad_thresh) > 0.0:
        g_p = _luminance_grad_mag(pg_c)
        g_s = _luminance_grad_mag(sg_c)
        aa_edge_zone = (g_p > float(grad_thresh)) | (g_s > float(grad_thresh))
        eff_gd = max(0, int(grad_dilate_px))
        if eff_gd > 0 and aa_edge_zone.any():
            aa_edge_zone = binary_dilation(aa_edge_zone, iterations=eff_gd)
        shared_interior = shared_interior & ~aa_edge_zone
    if shared_interior.any():
        max_ch_diff = np.abs(sf - pres).max(axis=-1)
        chroma_swap_px = int((shared_interior & (max_ch_diff > 60.0)).sum())
    return {
        "only_slide_px": struct_only_s,
        "only_plate_px": struct_only_p,
        "struct_only_slide_px": struct_only_s,
        "struct_only_plate_px": struct_only_p,
        "chroma_swap_px": chroma_swap_px,
        "total_ink_diff_px": struct_only_s + struct_only_p,
    }


def _find_slide_render_png(sdir: Path, sn_int: int) -> Path | None:
    """Resolve exported slide render PNG across slide_01.png, S001.png, S01.png, live_s1.png conventions."""
    for cand_name in (
        f"slide_{sn_int:02d}.png",
        f"slide_{sn_int:03d}.png",
        f"slide_{sn_int}.png",
        f"S{sn_int:03d}.png",
        f"S{sn_int:02d}.png",
        f"S{sn_int}.png",
        f"s{sn_int:03d}.png",
        f"s{sn_int:02d}.png",
        f"s{sn_int}.png",
        f"slide-{sn_int:02d}.png",
        f"slide-{sn_int:03d}.png",
        f"live_s{sn_int}.png",
        f"live_s{sn_int:02d}.png",
        f"live_s{sn_int:03d}.png",
    ):
        cp = sdir / cand_name
        if cp.is_file():
            return cp
    pat = re.compile(r"^(?:slide[_-]?|live_s|s)(\d+)$", re.IGNORECASE)
    for png in sorted(sdir.glob("*.png")):
        if png.name.lower().startswith("contact_sheet"):
            continue
        m = pat.match(png.stem)
        if m and int(m.group(1)) == sn_int:
            return png
    return None


def verify_pptx_media_sync(
    pptx_path: str | Path,
    plates_dir: str | Path | Sequence[str | Path] | None = None,
    *,
    max_aspect_distortion: float = 0.02,
    max_resample_ink_diff_px: int = 0,
) -> dict[str, Any]:
    """Verify `.pptx` embedded `ppt/media/*` parity against local 300-DPI plates (SHA-256 + pixel-resampling
    fallback for Google Slides 200-DPI recompression), extracting exact physical embedded widths/heights
    (`<a:ext cx, cy>`), slide titles, and normalized slide ROIs."""
    import hashlib
    import io
    import posixpath
    import struct
    import xml.etree.ElementTree as ET
    import zipfile

    emu_per_in = 914400.0
    ns = {
        "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
        "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    }
    r_embed_attr = f"{{{ns['r']}}}embed"
    pp = Path(pptx_path).expanduser().resolve()
    findings: list[dict[str, Any]] = []
    if not pp.is_file():
        return {
            "status": "PPTX-NOT-FOUND",
            "passed": False,
            "pptx_path": str(pp),
            "slide_width_in": None,
            "slide_height_in": None,
            "media_count": 0,
            "matched_count": 0,
            "resampled_matched_count": 0,
            "unmatched_count": 0,
            "entries": [],
            "plate_embedded_widths": {},
            "plate_min_embedded_width": {},
            "global_min_embedded_width_in": None,
            "global_max_embedded_width_in": None,
            "uniform_embedded_width_in": None,
            "slide_roi_by_num": {},
            "slide_titles_by_num": {},
            "findings": [{
                "rule_code": "PPTX_FILE_NOT_FOUND",
                "severity": "CRITICAL",
                "file": pp.name,
                "detail": f"PPTX file not found: {pp}",
            }],
        }

    def _img_px_size(data: bytes) -> tuple[int, int] | None:
        if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
            w, h = struct.unpack(">II", data[16:24])
            if w > 0 and h > 0:
                return int(w), int(h)
        try:
            with Image.open(io.BytesIO(data)) as im:
                return int(im.width), int(im.height)
        except (OSError, ValueError, TypeError):
            return None

    local_sha_to_plates: dict[str, list[str]] = {}
    local_plate_paths: list[Path] = []
    # v3.7.0 (DANQING-007): Support multi-directory plates_dir (sequence or comma-separated string)
    _plates_dirs: list[Path] = []
    if isinstance(plates_dir, (list, tuple, set)):
        for d in plates_dir:
            if d and Path(d).is_dir():
                _plates_dirs.append(Path(d).expanduser().resolve())
    elif plates_dir is not None:
        raw_pd = str(plates_dir)
        for part in ([p.strip() for p in raw_pd.split(",") if p.strip()] if "," in raw_pd and not Path(raw_pd).exists() else [raw_pd]):
            if Path(part).is_dir():
                _plates_dirs.append(Path(part).expanduser().resolve())
    seen_pnames: set[Path] = set()
    for pdir in _plates_dirs:
        for png in sorted(pdir.rglob("*.png")):
            low = png.name.lower()
            if not png.is_file() or low.startswith("contact_sheet") or "_thumb" in low or png in seen_pnames:
                continue
            seen_pnames.add(png)
            local_plate_paths.append(png)
            try:
                sh = hashlib.sha256(png.read_bytes()).hexdigest()
                local_sha_to_plates.setdefault(sh, []).append(png.name)
            except OSError:
                pass

    # Lazy perceptual thumbnail index (computed only if at least one embedded media misses SHA-256)
    _thumb_index: list[tuple[Path, float, np.ndarray]] | None = None

    def _get_thumb_index() -> list[tuple[Path, float, np.ndarray]]:
        nonlocal _thumb_index
        if _thumb_index is not None:
            return _thumb_index
        idx_list: list[tuple[Path, float, np.ndarray]] = []
        for lp in local_plate_paths:
            try:
                with Image.open(lp) as im:
                    ar = float(im.width) / max(1.0, float(im.height))
                    th = np.asarray(im.convert("L").resize((48, 28), Image.Resampling.BILINEAR), dtype=np.float32)
                idx_list.append((lp, ar, th))
            except (OSError, ValueError, SyntaxError, Image.UnidentifiedImageError):
                continue
        _thumb_index = idx_list
        return _thumb_index

    def _pixel_fallback_match(raw_bytes: bytes) -> tuple[str | None, int]:
        """Match Google Slides resampled/recompressed media back to local 300-DPI plate via 0-px shift-invariant diff."""
        from scipy.ndimage import binary_dilation, binary_erosion

        if not local_plate_paths:
            return None, -1
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im_m:
                m_ar = float(im_m.width) / max(1.0, float(im_m.height))
                m_th = np.asarray(im_m.convert("L").resize((48, 28), Image.Resampling.BILINEAR), dtype=np.float32)
                m_rgb = np.asarray(im_m.convert("RGB"))
        except (OSError, ValueError, TypeError):
            return None, -1
        cands = []
        for lp, p_ar, p_th in _get_thumb_index():
            if abs(m_ar - p_ar) / max(p_ar, 1e-6) > 0.04:
                continue
            mae = float(np.mean(np.abs(m_th - p_th)))
            cands.append((mae, lp))
        if not cands:
            return None, -1
        cands.sort(key=lambda x: x[0])
        best_diff = 10**9
        best_name: str | None = None
        m_in = m_rgb[2:-2, 2:-2] if (m_rgb.shape[0] > 40 and m_rgb.shape[1] > 40) else m_rgb
        mf = m_in.astype(np.float64)
        mg = 0.2126 * mf[..., 0] + 0.7152 * mf[..., 1] + 0.0722 * mf[..., 2]
        m_ink = mg < 200.0
        m_tol = binary_dilation(mg < 235.0, iterations=3)
        for mae, lp in cands[:2]:
            if mae > 12.0:
                break
            try:
                with Image.open(lp) as im_p:
                    p_rgb = np.asarray(im_p.convert("RGB"))
                # Direct full-frame diff after 2-px border inset (immune to Google Slides 1-px resampling border seam)
                p_in = p_rgb[2:-2, 2:-2] if (p_rgb.shape[0] > 40 and p_rgb.shape[1] > 40) else p_rgb
                p_res = np.asarray(
                    Image.fromarray(p_in).resize((m_in.shape[1], m_in.shape[0]), Image.Resampling.LANCZOS),
                    dtype=np.float64,
                )
                pg = 0.2126 * p_res[..., 0] + 0.7152 * p_res[..., 1] + 0.0722 * p_res[..., 2]
                p_ink = pg < 200.0
                p_tol = binary_dilation(pg < 235.0, iterations=3)
                td = int((m_ink & ~p_tol).sum() + (p_ink & ~m_tol).sum())
                if td > int(max_resample_ink_diff_px):
                    res_d = _shift_invariant_ink_diff(m_in, p_in, skip_footer_strip=True)
                    td = min(td, int(res_d["total_ink_diff_px"]))
                if td < best_diff:
                    best_diff = td
                    best_name = lp.name
                if td <= int(max_resample_ink_diff_px):
                    return lp.name, td
            except (OSError, ValueError, SyntaxError, Image.UnidentifiedImageError):
                continue
        return None, (best_diff if best_name is not None else -1)

    slide_w_in = 10.0
    slide_h_in = 5.625
    entries: list[dict[str, Any]] = []
    plate_embedded_widths: dict[str, list[float]] = {}
    slide_roi_by_num: dict[int, list[dict[str, Any]]] = {}
    slide_titles_by_num: dict[int, list[str]] = {}
    matched_count = 0
    resampled_matched_count = 0
    unmatched_count = 0

    if not _plates_dirs:
        if plates_dir is not None and isinstance(plates_dir, (str, Path)) and str(plates_dir).strip() != "":
            findings.append({
                "rule_code": "PLATES_DIR_NOT_FOUND",
                "severity": "HIGH",
                "file": str(plates_dir),
                "detail": f"Specified plates_dir does not exist: {plates_dir}",
            })
        elif isinstance(plates_dir, (list, tuple, set)) and any(str(d or "").strip() for d in plates_dir):
            findings.append({
                "rule_code": "PLATES_DIR_NOT_FOUND",
                "severity": "HIGH",
                "file": str(list(plates_dir)),
                "detail": f"None of the specified plates_dir entries exist: {list(plates_dir)}",
            })

    try:
        with zipfile.ZipFile(pp, "r") as zf:
            names = set(zf.namelist())
            if "ppt/presentation.xml" in names:
                proot = ET.fromstring(zf.read("ppt/presentation.xml"))
                sld_sz = proot.find(".//p:sldSz", ns)
                if sld_sz is not None:
                    try:
                        sw = float(sld_sz.attrib.get("cx") or 0) / emu_per_in
                        sh_v = float(sld_sz.attrib.get("cy") or 0) / emu_per_in
                        if sw > 0 and sh_v > 0:
                            slide_w_in, slide_h_in = sw, sh_v
                    except ValueError:
                        pass

            media_bytes: dict[str, bytes] = {}
            media_sha: dict[str, str] = {}
            media_dims: dict[str, tuple[int, int]] = {}
            for nm in sorted(names):
                if nm.startswith("ppt/media/") and nm.lower().endswith((".png", ".jpg", ".jpeg")):
                    raw = zf.read(nm)
                    media_bytes[nm] = raw
                    media_sha[nm] = hashlib.sha256(raw).hexdigest()
                    dims = _img_px_size(raw)
                    if dims:
                        media_dims[nm] = dims

            slide_xmls = sorted(
                (int(m.group(1)), nm)
                for nm in names
                for m in [re.fullmatch(r"ppt/slides/slide(\d+)\.xml", nm)]
                if m
            )
            for sn, sxml in slide_xmls:
                rels_p = sxml.replace("ppt/slides/", "ppt/slides/_rels/") + ".rels"
                rid_to_media: dict[str, str] = {}
                if rels_p in names:
                    rroot = ET.fromstring(zf.read(rels_p))
                    for rel in rroot:
                        rid = rel.attrib.get("Id") or ""
                        tgt = rel.attrib.get("Target") or ""
                        if rid and tgt:
                            if tgt.startswith("/"):
                                norm = posixpath.normpath(tgt).lstrip("/")
                            else:
                                norm = posixpath.normpath(posixpath.join("ppt/slides", tgt)).lstrip("/")
                            rid_to_media[rid] = norm
                sroot = ET.fromstring(zf.read(sxml))
                # Extract top-band native slide title text shapes for redundant-inner-title checks
                top_titles: list[str] = []
                for sp_el in sroot.findall(".//p:sp", ns):
                    off_sp = sp_el.find(".//p:spPr/a:xfrm/a:off", ns)
                    y_sp_in = 0.0
                    if off_sp is not None:
                        try:
                            y_sp_in = float(off_sp.attrib.get("y") or 0) / emu_per_in
                        except ValueError:
                            y_sp_in = 0.0
                    is_title_ph = sp_el.find(".//p:ph[@type='title']", ns) is not None or sp_el.find(".//p:ph[@type='ctrTitle']", ns) is not None
                    if is_title_ph or y_sp_in <= slide_h_in * 0.22:
                        t_parts = [t.text for t in sp_el.findall(".//a:t", ns) if t.text and t.text.strip()]
                        joined_t = " ".join(t_parts).strip()
                        if len(joined_t) >= 8:
                            top_titles.append(joined_t)
                if top_titles:
                    slide_titles_by_num[sn] = top_titles

                for pic in sroot.findall(".//p:pic", ns):
                    blip = pic.find(".//a:blip", ns)
                    off = pic.find(".//p:spPr/a:xfrm/a:off", ns)
                    ext = pic.find(".//p:spPr/a:xfrm/a:ext", ns)
                    if blip is None or ext is None:
                        continue
                    rid = blip.attrib.get(r_embed_attr) or ""
                    mpath = rid_to_media.get(rid)
                    if not mpath or mpath not in media_sha:
                        if rid:
                            unmatched_count += 1
                            findings.append({
                                "rule_code": "PPTX_MEDIA_TARGET_UNRESOLVED",
                                "severity": "CRITICAL",
                                "slide_num": sn,
                                "file": f"{pp.name}:slide_{sn:02d}",
                                "rel_id": rid,
                                "resolved_target": mpath or "",
                                "detail": (
                                    f"Slide {sn:02d} references <a:blip r:embed='{rid}'> whose resolved "
                                    f"target '{mpath or '<unmapped>'}' is missing from PPTX media archive."
                                ),
                            })
                        continue
                    try:
                        x_in = (float(off.attrib.get("x") or 0) / emu_per_in) if off is not None else 0.0
                        y_in = (float(off.attrib.get("y") or 0) / emu_per_in) if off is not None else 0.0
                        w_in = float(ext.attrib.get("cx") or 0) / emu_per_in
                        h_in = float(ext.attrib.get("cy") or 0) / emu_per_in
                    except ValueError:
                        continue
                    if w_in <= 0 or h_in <= 0:
                        continue
                    sh = media_sha[mpath]
                    matched_plates = list(local_sha_to_plates.get(sh) or [])
                    match_mode = "sha256" if matched_plates else "none"
                    resample_diff_px: int | None = None
                    if _plates_dirs:
                        if not matched_plates:
                            fb_plate, fb_diff = _pixel_fallback_match(media_bytes[mpath])
                            if fb_plate is not None:
                                matched_plates = [fb_plate]
                                match_mode = "pixel_resampled_sync"
                                resample_diff_px = fb_diff
                                resampled_matched_count += 1
                        if matched_plates:
                            matched_count += 1
                            for pl_name in matched_plates:
                                plate_embedded_widths.setdefault(pl_name, []).append(round(w_in, 4))
                        else:
                            unmatched_count += 1
                            findings.append({
                                "rule_code": "STALE_PPTX_EMBEDDED_MEDIA",
                                "severity": "CRITICAL",
                                "slide_num": sn,
                                "file": f"{pp.name}:slide_{sn:02d}",
                                "media": Path(mpath).name,
                                "sha256": sh,
                                "detail": (
                                    f"Slide {sn:02d} embedded media '{Path(mpath).name}' (sha256={sh[:12]}) "
                                    f"matches no local plate PNG in '{plates_dir}' by SHA-256 or pixel-resampling parity."
                                ),
                            })
                    norm_roi = [
                        round(max(0.0, min(1.0, x_in / slide_w_in)), 6),
                        round(max(0.0, min(1.0, y_in / slide_h_in)), 6),
                        round(max(0.0, min(1.0, (x_in + w_in) / slide_w_in)), 6),
                        round(max(0.0, min(1.0, (y_in + h_in) / slide_h_in)), 6),
                    ]
                    ar_dist = 0.0
                    if mpath in media_dims:
                        pw, ph = media_dims[mpath]
                        nat_ar = pw / ph
                        emb_ar = w_in / h_in
                        ar_dist = abs(emb_ar - nat_ar) / max(nat_ar, 1e-9)
                        if ar_dist > float(max_aspect_distortion):
                            findings.append({
                                "rule_code": "PPTX_IMAGE_ASPECT_DISTORTION",
                                "severity": "HIGH",
                                "slide_num": sn,
                                "file": f"{pp.name}:slide_{sn:02d}",
                                "media": Path(mpath).name,
                                "distortion_pct": round(ar_dist * 100.0, 2),
                                "detail": (
                                    f"Slide {sn:02d} media '{Path(mpath).name}' aspect ratio {emb_ar:.3f} "
                                    f"diverges from native {nat_ar:.3f} by {ar_dist * 100.0:.1f}% (> {max_aspect_distortion * 100:.1f}%)."
                                ),
                            })
                    rec = {
                        "slide_num": sn,
                        "media": mpath,
                        "sha256": sh,
                        "matched_plates": matched_plates,
                        "match_mode": match_mode,
                        "resample_diff_px": resample_diff_px,
                        "x_in": round(x_in, 4),
                        "y_in": round(y_in, 4),
                        "width_in": round(w_in, 4),
                        "height_in": round(h_in, 4),
                        "norm_roi": norm_roi,
                        "aspect_distortion_pct": round(ar_dist * 100.0, 3),
                    }
                    entries.append(rec)
                    slide_roi_by_num.setdefault(sn, []).append(rec)
    except (OSError, zipfile.BadZipFile, ET.ParseError) as exc:
        findings.append({
            "rule_code": "PPTX_PARSE_ERROR",
            "severity": "CRITICAL",
            "file": pp.name,
            "detail": f"Failed to parse PPTX '{pp}': {exc}",
        })

    all_w = [e["width_in"] for e in entries]
    plate_min_embedded_width: dict[str, float] = {
        k: round(min(v), 4) for k, v in sorted(plate_embedded_widths.items()) if v
    }
    global_min_w: float | None = round(min(all_w), 4) if all_w else None
    global_max_w: float | None = round(max(all_w), 4) if all_w else None
    uniform_w: float | None = None
    if all_w and (max(all_w) - min(all_w) <= 0.05):
        uniform_w = round(float(np.median(all_w)), 4)

    passed = len(findings) == 0
    return {
        "status": "PPTX-MEDIA-SYNCED" if passed else "PPTX-MEDIA-OUT-OF-SYNC",
        "passed": passed,
        "pptx_path": str(pp),
        "slide_width_in": round(slide_w_in, 4),
        "slide_height_in": round(slide_h_in, 4),
        "media_count": len(entries),
        "matched_count": matched_count,
        "resampled_matched_count": resampled_matched_count,
        "unmatched_count": unmatched_count,
        "entries": entries,
        "plate_embedded_widths": plate_embedded_widths,
        "plate_min_embedded_width": plate_min_embedded_width,
        "global_min_embedded_width_in": global_min_w,
        "global_max_embedded_width_in": global_max_w,
        "uniform_embedded_width_in": uniform_w,
        "slide_roi_by_num": {str(k): v for k, v in slide_roi_by_num.items()},
        "slide_titles_by_num": {str(k): v for k, v in slide_titles_by_num.items()},
        "findings": findings,
    }


def verify_slides_sync(
    slides_dir: str | Path,
    plates_dir: str | Path,
    *,
    blueprint_json: str | Path | None = None,
    pptx_path: str | Path | None = None,
    dilate_px: int = 3,
    ink_thresh: float = 200.0,
    tol_thresh: float = 235.0,
    max_ink_diff_px: int = 0,
    max_chroma_swap_px: int = 10,
    grad_thresh: float = 20.0,
    grad_dilate_px: int = 1,
    skip_footer_strip: bool = False,
    allow_positional_fallback: bool = False,
    serial: bool = False,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Compare exported slide render PNGs against local 300-DPI plates using shift-invariant ink diff.

    When `pptx_path` is provided, embedded plate ROIs (`norm_roi = [x0, y0, x1, y1]`) are extracted
    from OOXML so native PPT header/takeaway chrome around an embedded figure is cropped cleanly
    before the 0-px shift-invariant diff is computed.
    """
    import json

    sdir = Path(slides_dir).resolve()
    pdir = Path(plates_dir).resolve()
    if not sdir.is_dir():
        return {
            "status": "SYNC-REJECTED",
            "passed": False,
            "slides_checked": 0,
            "findings": [{"rule_code": "SLIDES_DIR_NOT_FOUND", "severity": "CRITICAL", "file": str(sdir), "detail": f"Slides directory not found: {sdir}"}],
        }
    if not pdir.is_dir():
        return {
            "status": "SYNC-REJECTED",
            "passed": False,
            "slides_checked": 0,
            "findings": [{"rule_code": "PLATES_DIR_NOT_FOUND", "severity": "CRITICAL", "file": str(pdir), "detail": f"Plates directory not found: {pdir}"}],
        }

    pptx_roi_map: dict[int, tuple[list[float], str | None]] = {}
    pptx_sync_meta: dict[str, Any] | None = None
    if pptx_path is not None:
        pp_chk = Path(pptx_path).expanduser().resolve()
        if not pp_chk.is_file():
            return {
                "schema_version": "danqing.slides_sync.v1.0",
                "status": "SLIDES-SYNC-REJECTED",
                "passed": False,
                "sync_clean": False,
                "slides_dir": str(sdir),
                "plates_dir": str(pdir),
                "paired_count": 0,
                "stale_count": 0,
                "chroma_swap_count": 0,
                "comparisons": [],
                "pairs": [],
                "findings": [
                    {
                        "rule_code": "PPTX_FILE_NOT_FOUND",
                        "severity": "CRITICAL",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "file": str(pp_chk),
                        "detail": f"Explicit pptx_path not found: {pp_chk}",
                    }
                ],
            }
        pptx_sync_meta = verify_pptx_media_sync(pp_chk, pdir)
        for sn_s, recs in (pptx_sync_meta.get("slide_roi_by_num") or {}).items():
            if not recs:
                continue
            # Pick the largest embedded figure on the slide as its primary plate ROI
            primary = max(recs, key=lambda r: float(r.get("width_in", 0.0)) * float(r.get("height_in", 0.0)))
            m_plates = primary.get("matched_plates") or []
            pptx_roi_map[int(sn_s)] = (list(primary["norm_roi"]), m_plates[0] if m_plates else None)

    pairs: list[tuple[int, Path, Path]] = []
    if blueprint_json:
        bp_p = Path(blueprint_json).expanduser().resolve()
        if not bp_p.is_file():
            return {
                "schema_version": "danqing.slides_sync.v1.0",
                "status": "SLIDES-SYNC-REJECTED",
                "passed": False,
                "sync_clean": False,
                "slides_dir": str(sdir),
                "plates_dir": str(pdir),
                "paired_count": 0,
                "stale_count": 0,
                "chroma_swap_count": 0,
                "comparisons": [],
                "pairs": [],
                "findings": [
                    {
                        "rule_code": "BLUEPRINT_JSON_NOT_FOUND",
                        "severity": "CRITICAL",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "file": str(bp_p),
                        "detail": f"Explicit blueprint_json not found: {bp_p}",
                    }
                ],
            }
        bp_obj = json.loads(bp_p.read_text(encoding="utf-8"))
        slides_list = bp_obj.get("slides") if isinstance(bp_obj, dict) else bp_obj
        missing_bp_pairs: list[dict[str, Any]] = []
        if isinstance(slides_list, list):
            for s_rec in slides_list:
                if not isinstance(s_rec, dict):
                    continue
                sn = s_rec.get("slide_num")
                fig_ref = s_rec.get("figure_file") or s_rec.get("plate_file") or s_rec.get("image_path")
                if sn is None or not fig_ref:
                    continue
                sn_int = int(sn)
                sp = _find_slide_render_png(sdir, sn_int)
                pp = pdir / Path(str(fig_ref)).name
                if not pp.is_file():
                    cand_pp = Path(str(fig_ref))
                    if cand_pp.is_file():
                        pp = cand_pp
                if sp is not None and sp.is_file() and pp.is_file():
                    pairs.append((sn_int, sp, pp))
                else:
                    missing_bp_pairs.append({
                        "slide_num": sn_int,
                        "expected_plate": str(fig_ref),
                        "missing_slide": not (sp is not None and sp.is_file()),
                        "missing_plate": not pp.is_file(),
                    })
        if missing_bp_pairs:
            return {
                "schema_version": "danqing.slides_sync.v1.0",
                "status": "SLIDES-SYNC-UNMATCHED",
                "passed": False,
                "sync_clean": False,
                "slides_dir": str(sdir),
                "plates_dir": str(pdir),
                "paired_count": len(pairs),
                "stale_count": 0,
                "chroma_swap_count": 0,
                "missing_slides": [m["slide_num"] for m in missing_bp_pairs if m["missing_slide"]],
                "missing_plates": [m["expected_plate"] for m in missing_bp_pairs if m["missing_plate"]],
                "comparisons": [],
                "pairs": [],
                "findings": [
                    {
                        "rule_code": "SLIDE_SYNC_MISSING_EXPECTED_PAIR",
                        "severity": "CRITICAL",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "slide_num": m["slide_num"],
                        "expected_plate": m["expected_plate"],
                        "missing_slide": m["missing_slide"],
                        "missing_plate": m["missing_plate"],
                        "detail": (
                            f"Blueprint S{m['slide_num']:02d} failed to resolve "
                            f"(missing_slide={m['missing_slide']}, missing_plate={m['missing_plate']}: {m['expected_plate']})."
                        ),
                    }
                    for m in missing_bp_pairs
                ],
            }

    unmatched_pptx_pattern = False
    if not pairs and pptx_roi_map:
        missing_roi_pairs: list[dict[str, Any]] = []
        for sn_int, (_roi, plate_name) in sorted(pptx_roi_map.items()):
            if not plate_name:
                continue
            sp = _find_slide_render_png(sdir, sn_int)
            pp_cands = list(pdir.rglob(plate_name))
            if sp is not None and sp.is_file() and pp_cands:
                pairs.append((sn_int, sp, pp_cands[0]))
            else:
                missing_roi_pairs.append({
                    "slide_num": sn_int,
                    "expected_plate": plate_name,
                    "missing_slide": not (sp is not None and sp.is_file()),
                    "missing_plate": not bool(pp_cands),
                })
        if missing_roi_pairs and pairs:
            return {
                "schema_version": "danqing.slides_sync.v1.0",
                "status": "SLIDES-SYNC-UNMATCHED",
                "passed": False,
                "sync_clean": False,
                "slides_dir": str(sdir),
                "plates_dir": str(pdir),
                "paired_count": len(pairs),
                "stale_count": 0,
                "chroma_swap_count": 0,
                "missing_slides": [m["slide_num"] for m in missing_roi_pairs if m["missing_slide"]],
                "missing_plates": [m["expected_plate"] for m in missing_roi_pairs if m["missing_plate"]],
                "comparisons": [],
                "pairs": [],
                "findings": [
                    {
                        "rule_code": "SLIDE_SYNC_MISSING_EXPECTED_PAIR",
                        "severity": "CRITICAL",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "slide_num": m["slide_num"],
                        "expected_plate": m["expected_plate"],
                        "missing_slide": m["missing_slide"],
                        "missing_plate": m["missing_plate"],
                        "detail": (
                            f"PPTX ROI map S{m['slide_num']:02d} failed to resolve "
                            f"(missing_slide={m['missing_slide']}, missing_plate={m['missing_plate']}: {m['expected_plate']})."
                        ),
                    }
                    for m in missing_roi_pairs
                ],
            }
        if not pairs:
            unmatched_pptx_pattern = True

    if not pairs and not unmatched_pptx_pattern:
        slide_pngs = sorted(p for p in sdir.glob("*.png") if not p.name.lower().startswith("contact_sheet"))
        plate_pngs = sorted(p for p in pdir.glob("*.png") if not p.name.lower().startswith("contact_sheet"))
        plate_by_stem = {p.stem.lower(): p for p in plate_pngs}
        plate_by_slide_num: dict[int, Path] = {}
        dup_plate_prefixes: dict[int, list[str]] = {}
        for pp in plate_pngs:
            m_pp = re.match(r"^(?:slide[_-]?|s)(\d{1,3})(?=[_.\-\s]|$)", pp.stem, re.IGNORECASE)
            if m_pp:
                snum_p = int(m_pp.group(1))
                if snum_p in plate_by_slide_num:
                    dup_plate_prefixes.setdefault(snum_p, [plate_by_slide_num[snum_p].name]).append(pp.name)
                else:
                    plate_by_slide_num[snum_p] = pp
        if dup_plate_prefixes and not allow_positional_fallback:
            return {
                "schema_version": "danqing.slides_sync.v1.0",
                "status": "SLIDES-SYNC-REJECTED",
                "passed": False,
                "sync_clean": False,
                "slides_dir": str(sdir),
                "plates_dir": str(pdir),
                "paired_count": 0,
                "stale_count": 0,
                "chroma_swap_count": 0,
                "comparisons": [],
                "pairs": [],
                "findings": [
                    {
                        "rule_code": "DUPLICATE_SLIDE_PLATE_PREFIX",
                        "severity": "CRITICAL",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "slide_num": sn_dup,
                        "plates": names_dup,
                        "detail": f"Multiple plate PNGs share slide prefix S{sn_dup:02d}: {names_dup}",
                    }
                    for sn_dup, names_dup in sorted(dup_plate_prefixes.items())
                ],
            }
        matched_plate_paths: set[Path] = set()
        unmatched_slides: list[str] = []
        for idx_s, sp in enumerate(slide_pngs, start=1):
            if sp.stem.lower() in plate_by_stem:
                m_sn = re.search(r"(\d+)", sp.stem)
                mp = plate_by_stem[sp.stem.lower()]
                pairs.append((int(m_sn.group(1)) if m_sn else idx_s, sp, mp))
                matched_plate_paths.add(mp)
                continue
            m_sp = re.match(r"^(?:slide[_-]?|s)(\d{1,3})(?=[_.\-\s]|$)", sp.stem, re.IGNORECASE)
            if m_sp and int(m_sp.group(1)) in plate_by_slide_num:
                sn_int = int(m_sp.group(1))
                mp = plate_by_slide_num[sn_int]
                pairs.append((sn_int, sp, mp))
                matched_plate_paths.add(mp)
            else:
                # Allow a single cover slide (S01) without a plate only when slide_01 has no plate
                if not (m_sp and int(m_sp.group(1)) == 1 and 1 not in plate_by_slide_num):
                    unmatched_slides.append(sp.name)
        unmatched_plates = [pp.name for pp in plate_pngs if pp not in matched_plate_paths]
        if (unmatched_slides or unmatched_plates) and pairs and not allow_positional_fallback:
            return {
                "schema_version": "danqing.slides_sync.v1.0",
                "status": "SLIDES-SYNC-UNMATCHED",
                "passed": False,
                "sync_clean": False,
                "slides_dir": str(sdir),
                "plates_dir": str(pdir),
                "paired_count": len(pairs),
                "stale_count": 0,
                "chroma_swap_count": 0,
                "comparisons": [],
                "pairs": [],
                "findings": [
                    {
                        "rule_code": "SLIDE_KEY_MISMATCH",
                        "severity": "CRITICAL",
                        "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                        "unmatched_slides": unmatched_slides,
                        "unmatched_plates": unmatched_plates,
                        "detail": (
                            f"Partial slide-number mismatch: unmatched_slides={unmatched_slides}, "
                            f"unmatched_plates={unmatched_plates}. Pass allow_positional_fallback=True only when explicitly intended."
                        ),
                    }
                ],
            }
        if not pairs and slide_pngs and plate_pngs:
            if not allow_positional_fallback:
                return {
                    "schema_version": "danqing.slides_sync.v1.0",
                    "status": "SLIDES-SYNC-UNMATCHED",
                    "passed": False,
                    "sync_clean": False,
                    "slides_dir": str(sdir),
                    "plates_dir": str(pdir),
                    "paired_count": 0,
                    "stale_count": 0,
                    "chroma_swap_count": 0,
                    "comparisons": [],
                    "pairs": [],
                    "findings": [
                        {
                            "rule_code": "SLIDE_KEY_MISMATCH",
                            "severity": "CRITICAL",
                            "evidence_tier": "TIER1_HARD_BLOCK_PROVEN",
                            "detail": (
                                f"Refusing silent positional zip pairing: {len(slide_pngs)} slide PNG(s) "
                                f"and {len(plate_pngs)} plate PNG(s) share zero matching slide numbers/stems. "
                                "Pass allow_positional_fallback=True only when explicitly intended."
                            ),
                        }
                    ],
                }
            eff_slides = slide_pngs[1:] if len(slide_pngs) == len(plate_pngs) + 1 else slide_pngs
            import warnings as _warnings

            _warnings.warn(
                "verify_slides_sync fell back to positional zip pairing (allow_positional_fallback=True).",
                UserWarning,
                stacklevel=2,
            )
            for idx_s, (sp, pp) in enumerate(zip(eff_slides, plate_pngs), start=1):
                m_sn = re.search(r"(\d+)", sp.stem)
                sn_int = int(m_sn.group(1)) if m_sn else idx_s
                pairs.append((sn_int, sp, pp))

    def _compare_pair(item: tuple[int, Path, Path]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        sn_int, sp, pp = item
        with Image.open(sp) as im_s:
            s_rgb = np.asarray(im_s.convert("RGB"))
        with Image.open(pp) as im_p:
            p_rgb = np.asarray(im_p.convert("RGB"))
        used_pptx_roi = False
        if sn_int in pptx_roi_map:
            nx0, ny0, nx1, ny1 = pptx_roi_map[sn_int][0]
            roi_area = (nx1 - nx0) * (ny1 - ny0)
            if 0.05 < roi_area < 0.96:
                sh, sw = s_rgb.shape[:2]
                y0_p = max(0, min(sh - 2, int(round(ny0 * sh))))
                y1_p = max(y0_p + 2, min(sh, int(round(ny1 * sh))))
                x0_p = max(0, min(sw - 2, int(round(nx0 * sw))))
                x1_p = max(x0_p + 2, min(sw, int(round(nx1 * sw))))
                roi_crop = s_rgb[y0_p:y1_p, x0_p:x1_p]
                # Inset 2 px on each edge to shed 1-px PPTX/GSlides anti-alias border seam
                if roi_crop.shape[0] > 40 and roi_crop.shape[1] > 40:
                    roi_crop = roi_crop[2:-2, 2:-2]
                s_rgb = roi_crop
                used_pptx_roi = True
        # Auto-skip footer stripping on full-canvas bare thumbnails matching the plate's aspect & vertical ink span
        eff_skip_footer = bool(skip_footer_strip or used_pptx_roi)
        if not eff_skip_footer:
            sh_i, sw_i = s_rgb.shape[:2]
            ph_i, pw_i = p_rgb.shape[:2]
            s_ar = sw_i / max(1.0, float(sh_i))
            p_ar = pw_i / max(1.0, float(ph_i))
            if abs(s_ar - p_ar) / max(p_ar, 1e-6) <= 0.02:
                s_gr = 0.2126 * s_rgb[..., 0].astype(np.float64) + 0.7152 * s_rgb[..., 1].astype(np.float64) + 0.0722 * s_rgb[..., 2].astype(np.float64)
                p_gr = 0.2126 * p_rgb[..., 0].astype(np.float64) + 0.7152 * p_rgb[..., 1].astype(np.float64) + 0.0722 * p_rgb[..., 2].astype(np.float64)
                s_fg = _foreground_content_mask(s_rgb, s_gr)
                p_fg = _foreground_content_mask(p_rgb, p_gr)
                sy_i = np.where(s_fg.any(axis=1))[0]
                py_i = np.where(p_fg.any(axis=1))[0]
                if len(sy_i) > 0 and len(py_i) > 0:
                    s_bot = float(sy_i[-1]) / max(1.0, float(sh_i - 1))
                    p_bot = float(py_i[-1]) / max(1.0, float(ph_i - 1))
                    s_top = float(sy_i[0]) / max(1.0, float(sh_i - 1))
                    p_top = float(py_i[0]) / max(1.0, float(ph_i - 1))
                    if abs(s_bot - p_bot) <= 0.03 and abs(s_top - p_top) <= 0.03:
                        eff_skip_footer = True
        res = _shift_invariant_ink_diff(
            s_rgb,
            p_rgb,
            ink_thresh=ink_thresh,
            tol_thresh=tol_thresh,
            dilate_px=dilate_px,
            grad_thresh=grad_thresh,
            grad_dilate_px=grad_dilate_px,
            skip_footer_strip=eff_skip_footer,
        )
        rec = {
            "slide_num": sn_int,
            "slide_file": sp.name,
            "plate_file": pp.name,
            "used_pptx_roi": used_pptx_roi,
            **res,
            "synced": (
                res["total_ink_diff_px"] <= int(max_ink_diff_px)
                and res["chroma_swap_px"] <= int(max_chroma_swap_px)
            ),
        }
        finding: dict[str, Any] | None = None
        if not rec["synced"]:
            finding = {
                "rule_code": "STALE_LIVE_SLIDE_IMAGE",
                "severity": "CRITICAL",
                "line": 1,
                "file": sp.name,
                "slide_num": sn_int,
                "plate_file": pp.name,
                "only_slide_px": res["only_slide_px"],
                "only_plate_px": res["only_plate_px"],
                "struct_only_slide_px": res["struct_only_slide_px"],
                "struct_only_plate_px": res["struct_only_plate_px"],
                "chroma_swap_px": res["chroma_swap_px"],
                "total_ink_diff_px": res["total_ink_diff_px"],
                "detail": (
                    f"Slide {sn_int:02d} ({sp.name}) diverges from local plate '{pp.name}' "
                    f"(struct_only_slide={res['struct_only_slide_px']}, "
                    f"struct_only_plate={res['struct_only_plate_px']}, "
                    f"chroma_swap={res['chroma_swap_px']}, "
                    f"total_ink_diff={res['total_ink_diff_px']}, "
                    f"limits: ink<={max_ink_diff_px}, chroma_swap<={max_chroma_swap_px})."
                ),
            }
        return rec, finding

    comparisons: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    if not serial and len(pairs) >= 2:
        nw = min(len(pairs), max_workers if (max_workers and max_workers > 0) else min(8, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=max(1, nw)) as ex:
            pair_out = list(ex.map(_compare_pair, pairs))
    else:
        pair_out = [_compare_pair(it) for it in pairs]

    for rec, finding in pair_out:
        comparisons.append(rec)
        if finding is not None:
            findings.append(finding)

    if not pairs:
        rc = "UNMATCHED_SLIDE_FILENAME_PATTERN" if unmatched_pptx_pattern else "NO_SLIDE_PLATE_PAIRS_MATCHED"
        findings.append(
            {
                "rule_code": rc,
                "severity": "CRITICAL",
                "line": 1,
                "file": str(sdir),
                "detail": (
                    f"PPTX ROI map had {len(pptx_roi_map)} slide(s), but none matched slide render filenames in '{sdir}' "
                    "(refusing silent positional fallback)."
                    if unmatched_pptx_pattern
                    else f"Could not pair any slide PNGs in '{sdir}' with plates in '{pdir}'."
                ),
            }
        )

    max_obs_diff = int(max((c["total_ink_diff_px"] for c in comparisons), default=0))
    max_obs_chroma = int(max((c["chroma_swap_px"] for c in comparisons), default=0))
    zero_ink_slides = int(sum(1 for c in comparisons if c["total_ink_diff_px"] == 0))
    synced_slides = int(sum(1 for c in comparisons if c["synced"]))
    passed = len(findings) == 0
    sync_status = "SLIDES-SYNCED" if passed else "SLIDES-OUT-OF-SYNC"
    return {
        "status": sync_status,
        "slide_sync_status": sync_status,
        "sync_verified_zero_ink_diff": bool(passed and len(comparisons) > 0 and max_obs_diff == 0),
        "passed": passed,
        "slides_checked": len(comparisons),
        "slides_synced_count": synced_slides,
        "zero_ink_diff_slides": zero_ink_slides,
        "max_ink_diff_px": int(max_ink_diff_px),
        "max_observed_ink_diff_px": max_obs_diff,
        "max_chroma_swap_px": int(max_chroma_swap_px),
        "max_observed_chroma_swap_px": max_obs_chroma,
        "grad_thresh": float(grad_thresh),
        "grad_dilate_px": int(grad_dilate_px),
        "comparisons": comparisons,
        "total_findings": len(findings),
        "findings": findings,
    }


def render_1080p_slide_frame(
    src_png: str | Path,
    out_png: str | Path,
    *,
    is_cover: bool = False,
    canvas_size: tuple[int, int] = (1920, 1080),
    background_rgb: tuple[int, int, int] = (255, 255, 255),
) -> dict[str, Any]:
    """Render a distortion-free 1920x1080 RGB PNG frame for slide/video preview pipelines.

    Flattens any alpha channel onto pure white `(255, 255, 255)` and resizes via LANCZOS.
    When `is_cover=True` and the source aspect matches the target canvas within 1%, fills
    edge-to-edge cleanly so cover accent bars never show 1-px letterbox seams; otherwise
    centers the aspect-locked plate on a pure-white canvas with zero stretching.
    """
    src_p = Path(src_png).expanduser().resolve()
    out_p = Path(out_png).expanduser().resolve()
    if not src_p.is_file():
        raise FileNotFoundError(f"Source slide image not found: {src_p}")

    canvas_w, canvas_h = int(canvas_size[0]), int(canvas_size[1])
    if canvas_w <= 0 or canvas_h <= 0:
        raise ValueError(f"Invalid canvas_size: {canvas_size!r}")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_p) as im:
        src_w, src_h = im.size
        if src_w <= 0 or src_h <= 0:
            raise ValueError(f"Invalid source image dimensions for {src_p}: {im.size!r}")

        rgba = im.convert("RGBA")
        flat = Image.new("RGB", rgba.size, background_rgb)
        flat.paste(rgba, mask=rgba.split()[3])

        src_ar = src_w / float(src_h)
        dst_ar = canvas_w / float(canvas_h)
        rel_ar_diff = abs(src_ar - dst_ar) / max(dst_ar, 1e-9)

        if is_cover and rel_ar_diff <= 0.01:
            resized = flat if (src_w, src_h) == (canvas_w, canvas_h) else flat.resize(
                (canvas_w, canvas_h), Image.Resampling.LANCZOS
            )
            new_w, new_h = canvas_w, canvas_h
            off_x, off_y = 0, 0
            canvas = resized
        else:
            scale = min(canvas_w / float(src_w), canvas_h / float(src_h))
            new_w = max(1, int(round(src_w * scale)))
            new_h = max(1, int(round(src_h * scale)))
            resized = flat if (new_w, new_h) == (src_w, src_h) else flat.resize(
                (new_w, new_h), Image.Resampling.LANCZOS
            )
            off_x = (canvas_w - new_w) // 2
            off_y = (canvas_h - new_h) // 2
            if (new_w, new_h) == (canvas_w, canvas_h):
                canvas = resized
            else:
                canvas = Image.new("RGB", (canvas_w, canvas_h), background_rgb)
                canvas.paste(resized, (off_x, off_y))

        canvas.save(out_p, format="PNG", optimize=False)

    out_ar = new_w / float(new_h)
    aspect_distortion = abs(out_ar / max(src_ar, 1e-9) - 1.0)
    return {
        "schema_version": "danqing.slide_frame_1080p.v1",
        "src_path": str(src_p),
        "out_path": str(out_p),
        "src_size": [int(src_w), int(src_h)],
        "out_size": [int(canvas_w), int(canvas_h)],
        "content_size": [int(new_w), int(new_h)],
        "offset": [int(off_x), int(off_y)],
        "mode": "RGB",
        "is_cover": bool(is_cover),
        "aspect_distortion": round(float(aspect_distortion), 6),
    }
