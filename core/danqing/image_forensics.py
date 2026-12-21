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
except Exception:  # noqa: BLE001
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
    except Exception:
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
        except Exception:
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
                except Exception:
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


def _cv2_orb_score(a: np.ndarray, b: np.ndarray) -> int:
    """Optional cv2.ORB keypoint match boost; returns 0 if cv2 is unavailable."""
    if _CV2 is None:
        return 0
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
    except Exception:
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
            if _cv2_orb_score(ga, gb_t) < 8:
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

    status = "NO_ELIGIBLE_RASTERS" if n_el == 0 else ("ANOMALIES_DETECTED" if findings else "CLEAN")
    return {
        "status": status,
        "clean": len(findings) == 0,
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

def _strip_slide_footer_band(rgb: np.ndarray) -> np.ndarray:
    """Strip native slide footer text and thin divider rules below a clear whitespace gap in the bottom 15%."""
    h = rgb.shape[0]
    if h < 100:
        return rgb
    gray = 0.2126 * rgb[..., 0].astype(np.float64) + 0.7152 * rgb[..., 1].astype(np.float64) + 0.0722 * rgb[..., 2].astype(np.float64)
    row_has_ink = (gray < 245.0).mean(axis=1) > 0.002
    if not bool(row_has_ink[int(h * 0.92):].any()):
        return rgb
    # Find all whitespace gaps inside bottom 15% (y in [0.85*h, 0.98*h]) that lie above footer ink
    y_start = int(h * 0.85)
    y_end = int(h * 0.98)
    gaps: list[tuple[int, int]] = []  # (gap_len, gap_start_y)
    run_len = 0
    run_start = y_start
    for y in range(y_start, y_end):
        if not row_has_ink[y]:
            if run_len == 0:
                run_start = y
            run_len += 1
        else:
            if run_len >= 8:
                gaps.append((run_len, run_start))
            run_len = 0
    if not gaps:
        return rgb[: int(h * 0.925)]
    # Prefer the largest whitespace gap (separates main plate from divider line + footer text)
    best_len, best_start = max(gaps, key=lambda item: (item[0], -item[1]))
    if best_len >= 8:
        return rgb[:best_start]
    return rgb[: int(h * 0.925)]


def _shift_invariant_ink_diff(
    slide_rgb: np.ndarray,
    plate_rgb: np.ndarray,
    *,
    ink_thresh: float = 200.0,
    tol_thresh: float = 235.0,
    dilate_px: int = 3,
) -> dict[str, int]:
    """Compute shift-invariant morphological ink diff between a slide render and its local plate."""
    from scipy.ndimage import binary_dilation

    s_body = _strip_slide_footer_band(slide_rgb)
    sg = 0.2126 * s_body[..., 0].astype(np.float64) + 0.7152 * s_body[..., 1].astype(np.float64) + 0.0722 * s_body[..., 2].astype(np.float64)
    pg = 0.2126 * plate_rgb[..., 0].astype(np.float64) + 0.7152 * plate_rgb[..., 1].astype(np.float64) + 0.0722 * plate_rgb[..., 2].astype(np.float64)

    sy, sx = np.where(sg < 245.0)
    py, px = np.where(pg < 245.0)
    if len(sy) == 0 or len(py) == 0:
        return {
            "only_slide_px": int(len(sy)),
            "only_plate_px": int(len(py)),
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

    only_s = int((s_ink & ~p_tol).sum())
    only_p = int((p_ink & ~s_tol).sum())
    return {
        "only_slide_px": only_s,
        "only_plate_px": only_p,
        "total_ink_diff_px": only_s + only_p,
    }


def verify_slides_sync(
    slides_dir: str | Path,
    plates_dir: str | Path,
    *,
    blueprint_json: str | Path | None = None,
    dilate_px: int = 3,
    ink_thresh: float = 200.0,
    tol_thresh: float = 235.0,
    max_ink_diff_px: int = 0,
    serial: bool = False,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Compare exported slide render PNGs against local 300-DPI plates using shift-invariant ink diff."""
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

    pairs: list[tuple[int, Path, Path]] = []
    if blueprint_json:
        bp_p = Path(blueprint_json).resolve()
        if bp_p.is_file():
            bp_obj = json.loads(bp_p.read_text(encoding="utf-8"))
            slides_list = bp_obj.get("slides") if isinstance(bp_obj, dict) else bp_obj
            if isinstance(slides_list, list):
                for s_rec in slides_list:
                    if not isinstance(s_rec, dict):
                        continue
                    sn = s_rec.get("slide_num")
                    fig_ref = s_rec.get("figure_file") or s_rec.get("plate_file") or s_rec.get("image_path")
                    if sn is None or not fig_ref:
                        continue
                    sn_int = int(sn)
                    sp = sdir / f"slide_{sn_int:02d}.png"
                    if not sp.is_file():
                        sp = sdir / f"slide_{sn_int}.png"
                    pp = pdir / Path(str(fig_ref)).name
                    if not pp.is_file():
                        cand_pp = Path(str(fig_ref))
                        if cand_pp.is_file():
                            pp = cand_pp
                    if sp.is_file() and pp.is_file():
                        pairs.append((sn_int, sp, pp))

    if not pairs:
        slide_pngs = sorted(sdir.glob("*.png"))
        plate_pngs = sorted(pdir.glob("*.png"))
        plate_by_stem = {p.stem.lower(): p for p in plate_pngs}
        for idx_s, sp in enumerate(slide_pngs, start=1):
            if sp.stem.lower() in plate_by_stem:
                pairs.append((idx_s, sp, plate_by_stem[sp.stem.lower()]))
        if not pairs and slide_pngs and plate_pngs:
            eff_slides = slide_pngs[1:] if len(slide_pngs) == len(plate_pngs) + 1 else slide_pngs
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
        res = _shift_invariant_ink_diff(
            s_rgb,
            p_rgb,
            ink_thresh=ink_thresh,
            tol_thresh=tol_thresh,
            dilate_px=dilate_px,
        )
        rec = {
            "slide_num": sn_int,
            "slide_file": sp.name,
            "plate_file": pp.name,
            **res,
            "synced": res["total_ink_diff_px"] <= int(max_ink_diff_px),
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
                "total_ink_diff_px": res["total_ink_diff_px"],
                "detail": (
                    f"Slide {sn_int:02d} ({sp.name}) diverges from local plate '{pp.name}' by "
                    f"{res['total_ink_diff_px']} shift-invariant ink px "
                    f"(only_slide={res['only_slide_px']}, only_plate={res['only_plate_px']}, limit={max_ink_diff_px})."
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
        findings.append(
            {
                "rule_code": "NO_SLIDE_PLATE_PAIRS_MATCHED",
                "severity": "CRITICAL",
                "line": 1,
                "file": str(sdir),
                "detail": f"Could not pair any slide PNGs in '{sdir}' with plates in '{pdir}'.",
            }
        )

    passed = len(findings) == 0
    return {
        "status": "SLIDES-SYNCED" if passed else "SLIDES-OUT-OF-SYNC",
        "passed": passed,
        "slides_checked": len(comparisons),
        "max_ink_diff_px": int(max_ink_diff_px),
        "comparisons": comparisons,
        "total_findings": len(findings),
        "findings": findings,
    }
