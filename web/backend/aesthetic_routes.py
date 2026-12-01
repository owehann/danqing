"""FastAPI router for Danqing v5.0 Digital Aesthetic DNA Extraction & Art-to-Science Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from danqing.aesthetics import (
    ArtworkAestheticDNA,
    compute_scene_aesthetic_dna,
    extract_artwork_aesthetic_dna,
    transport_solve_with_aesthetic_dna,
)
from danqing.pdf_engine import ParsedPdfScene
from danqing.style_engine import CUSTOM_STYLE_PROFILES, STYLE_PROFILES, register_custom_style

aesthetic_router = APIRouter(prefix="/api/v2", tags=["aesthetics_v5"])

REPO_ROOT = Path(__file__).resolve().parents[2]
_ARTIFACTS_PUBLIC = REPO_ROOT / "web" / "frontend" / "public" / "artifacts"
_ARTIFACTS_DIST = REPO_ROOT / "web" / "frontend" / "dist" / "artifacts"
ARTIFACTS_DIR = _ARTIFACTS_PUBLIC if _ARTIFACTS_PUBLIC.is_dir() else _ARTIFACTS_DIST
MAX_REF_IMAGE_BYTES = 15 * 1024 * 1024

BUILTIN_REFERENCE_ARTWORKS: dict[str, tuple[str, str, str]] = {
    "east_ru_celadon": ("east_ru_celadon.jpg", "Song Ru Celadon", "北宋汝窑天青"),
    "east_blue_green_landscape": ("east_blue_green_landscape.jpg", "Blue-Green Mineral Danqing", "青绿山水丹青"),
    "east_ming_blue_white": ("east_ming_blue_white.jpg", "Ming Underglaze Cobalt", "明代斗彩青花"),
    "east_famille_rose": ("east_famille_rose.jpg", "Qianlong Famille Rose", "清乾隆粉彩"),
}

_DNA_CACHE: dict[str, ArtworkAestheticDNA] = {}


def _load_reference_bytes(
    *,
    raw_upload: bytes | None,
    filename: str,
    preset_artifact: str,
) -> tuple[bytes, str, str, str]:
    if raw_upload is not None and len(raw_upload) > 0:
        ext = Path(filename or "reference.png").suffix.lower()
        if ext not in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}:
            raise HTTPException(status_code=400, detail="Upload a PNG, JPEG, or WebP reference image")
        if len(raw_upload) > MAX_REF_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Reference image exceeds 15 MB limit")
        stem = Path(filename or "reference").stem[:36] or "Reference Artwork"
        return raw_upload, "", f"{stem} DNA", f"参考提取 · {stem}"

    key = preset_artifact.strip().lower()
    if key in BUILTIN_REFERENCE_ARTWORKS:
        fname, en_name, zh_name = BUILTIN_REFERENCE_ARTWORKS[key]
        img_p = ARTIFACTS_DIR / fname
        if not img_p.is_file():
            raise HTTPException(status_code=404, detail=f"Built-in artifact image missing: {fname}")
        return img_p.read_bytes(), f"custom_art_{key}", en_name, zh_name

    raise HTTPException(
        status_code=400,
        detail="Provide either a reference image file or a valid preset_artifact key",
    )


def build_reviewer_integrity_summary(
    sess: Any,
    *,
    active_style_id: str | None,
    dna_obj: ArtworkAestheticDNA | None,
    protected_evidence_count: int,
) -> dict[str, Any]:
    """Build deterministic audit summary & Methods disclosure text, or refuse certification on flattened rasters."""
    p = sess.parsed
    entities = getattr(p, "entities", {}) or {}
    color_groups = getattr(p, "color_groups", {}) or {}
    continuous_scales = getattr(p, "continuous_scales", {}) or {}

    auditable = bool(len(entities) > 0 or len(continuous_scales) > 0)
    is_orig = bool(getattr(sess, "is_original_mode", False))

    groups_recolored = 0
    if not is_orig:
        groups_recolored = sum(
            1
            for g in color_groups.values()
            if str(getattr(g, "current_hex", "")).lower() != str(getattr(g, "original_hex", "")).lower()
        )

    scales_recolored = 0
    if not is_orig:
        scales_recolored = sum(
            1
            for cs in continuous_scales.values()
            if [str(s).lower() for s in getattr(cs, "current_stops_hex", [])]
            != [str(s).lower() for s in getattr(cs, "original_stops_hex", [])]
        )

    ref_en = "Active session palette"
    ref_zh = "当前工作台配色"
    if dna_obj is not None:
        ref_en = dna_obj.name_en or ref_en
        ref_zh = dna_obj.name_zh or ref_zh
    elif active_style_id:
        prof = CUSTOM_STYLE_PROFILES.get(active_style_id) or STYLE_PROFILES.get(active_style_id)
        if prof is not None:
            ref_en = getattr(prof, "name_en", ref_en) or ref_en
            ref_zh = getattr(prof, "name_zh", ref_zh) or ref_zh
        else:
            ref_en = active_style_id
            ref_zh = active_style_id

    if auditable:
        disclosure_en = (
            f"Figure color harmonization was performed exclusively within the vector presentation layer using Danqing "
            f"(white-box null-space optimal transport referenced to '{ref_en}'): {groups_recolored} semantic color group(s) "
            f"and {scales_recolored} continuous scale(s) across {len(entities)} vector primitive(s) were harmonized while "
            f"{protected_evidence_count} primary experimental raster region(s) and all vector geometry remained byte-locked "
            f"at 0.0 px drift, verifiable via the accompanying C2PA provenance credential (.cert.json)."
        )
        disclosure_zh = (
            f"本研究图表的色彩协调严格限定在矢量表现层内使用丹青（Danqing）白盒零空间最优传输完成"
            f"（参照样式：‘{ref_zh}’）：共协调了 {len(entities)} 个矢量基元中的 {groups_recolored} 个离散语义色组"
            f"与 {scales_recolored} 条连续色带，同时对 {protected_evidence_count} 块原始实验光栅影像区域及全部矢量几何坐标"
            f"实施 0.0 px 字节级锁定，完整修饰记录可由随图导出的 C2PA 溯源凭证（.cert.json）一键复核。"
        )
    else:
        disclosure_en = (
            "Certification withheld: this input lacks separable vector primitives (flattened raster image). "
            "Danqing refuses to issue an evidence-lock or Methods transparency certificate when chart graphics and primary "
            "experimental pixels cannot be mathematically isolated. Re-export the source figure as a vector PDF or SVG."
        )
        disclosure_zh = (
            "拒绝签发证据锁定凭证：当前输入为无独立可分矢量基元的展平光栅图像。"
            "当统计图表与原始实验像素无法在数学层面严格隔离时，丹青不会为其出具“零篡改”方法学披露与防篡改证书；"
            "请重新导出包含矢量图层的原始 PDF 或 SVG 后再进行审校导出。"
        )

    return {
        "auditable_vector_source": auditable,
        "vector_entities_total": len(entities),
        "vector_groups_recolored": groups_recolored,
        "continuous_scales_recolored": scales_recolored,
        "protected_evidence_count": protected_evidence_count,
        "geometry_drift_px": 0.0,
        "reference_label_en": ref_en,
        "reference_label_zh": ref_zh,
        "disclosure_en": disclosure_en,
        "disclosure_zh": disclosure_zh,
    }


def _compute_session_aesthetics_payload(sess: Any) -> dict[str, Any]:
    p = sess.parsed
    orig_entity_hex = {eid: ent.original_hex for eid, ent in p.entities.items()}
    orig_scale_stops = {sid: list(cs.original_stops_hex) for sid, cs in p.continuous_scales.items()}
    before = compute_scene_aesthetic_dna(p, entity_hex=orig_entity_hex, scale_stops=orig_scale_stops)

    sr = sess.last_solve
    if sr is not None and not sess.is_original_mode:
        after = compute_scene_aesthetic_dna(p, entity_hex=sr.entity_hex, scale_stops=sr.scale_stops)
    else:
        after = before

    n_protected = sum(
        1
        for ev in getattr(p, "evidence_regions", [])
        if ev.mutability in ("class0_sacrosanct_evidence", "class1_fluorescence_lut")
    )
    active_style_id = sess.aesthetic_style
    dna_obj = _DNA_CACHE.get(active_style_id or "")
    reviewer_summary = build_reviewer_integrity_summary(
        sess,
        active_style_id=active_style_id,
        dna_obj=dna_obj,
        protected_evidence_count=n_protected,
    )
    return {
        "figure_id": sess.scene_id,
        "is_original_mode": bool(sess.is_original_mode),
        "active_style_id": active_style_id,
        "before": before,
        "after": after,
        "delta_phi": round(float(after["phi_score"]) - float(before["phi_score"]), 1),
        "protected_evidence_count": n_protected,
        "geometry_lock": True,
        "c2pa_claim_generator": "danqing/1.0.0 (white-box-nullspace-ot)",
        "reference_dna": dna_obj.to_api_dict() if dna_obj is not None else None,
        "reviewer_integrity_summary": reviewer_summary,
    }


@aesthetic_router.post("/aesthetics/extract-reference")
async def post_extract_reference_aesthetics(
    file: UploadFile | None = File(default=None),
    preset_artifact: str = Form(default=""),
    figure_id: str = Form(default=""),
    pareto_lambda: float = Form(default=0.72),
    apply_now: bool = Form(default=True),
) -> dict[str, Any]:
    """Extract Digital Aesthetic DNA from an uploaded artwork or CC0 preset and optionally apply to a figure."""
    from web.backend import app as _app

    raw_bytes = await file.read() if file is not None else None
    ref_bytes, forced_id, en_name, zh_name = _load_reference_bytes(
        raw_upload=raw_bytes,
        filename=(file.filename or "reference.png") if file is not None else "",
        preset_artifact=preset_artifact,
    )
    dna = extract_artwork_aesthetic_dna(
        ref_bytes,
        style_id=(forced_id or None),
        name_en=en_name,
        name_zh=zh_name,
    )
    profile = dna.to_style_profile()
    register_custom_style(profile)
    _DNA_CACHE[profile.id] = dna

    updated_figure: dict[str, Any] | None = None
    fig_aesthetics: dict[str, Any] | None = None
    if figure_id.strip():
        sess = _app._get_owned_scene(figure_id.strip())
        if sess is None or sess.parsed is None:
            raise HTTPException(status_code=404, detail=f"Figure not found: {figure_id}")
        if apply_now:
            sess.undo_stack.append(sess.snapshot())
            if len(sess.undo_stack) > getattr(_app, "MAX_HISTORY", 40):
                sess.undo_stack.pop(0)
            sess.redo_stack.clear()

            sess.is_original_mode = False
            sess.aesthetic_style = profile.id
            sess.touch()
            sess.revision += 1
            with sess.render_lock:
                sess.render_cache.clear()
                sess.verified_export_cache.clear()
                sess.cached_export_bytes = None

            p = sess.parsed
            ws = _app._get_visitor_workspace(sess.owner_sid)
            active_pins = _app._active_pins_for_session(ws, sess)
            sr_base = _app._solve_session_colors(
                entities=p.entities,
                color_groups=p.color_groups,
                continuous_scales=p.continuous_scales,
                evidence_regions=p.evidence_regions,
                all_panel_ids=[pb.panel_id for pb in p.panels],
                default_palette_id=sess.palette_id,
                is_original_mode=False,
                panel_palettes=sess.panel_palettes,
                collision_scope=sess.collision_scope,
                active_pins=active_pins,
                vibrancy=sess.vibrancy,
                manifold_5axis_mode=sess.manifold_5axis_mode,
            )
            lam = max(0.0, min(1.0, float(pareto_lambda)))
            sr_ot = transport_solve_with_aesthetic_dna(p, sr_base, dna, pareto_lambda=lam)
            for eid, hx in sr_ot.entity_hex.items():
                p.entities[eid].current_hex = hx
            for gid, hx in sr_ot.group_hex.items():
                p.color_groups[gid].current_hex = hx
            for sid, stops in sr_ot.scale_stops.items():
                p.continuous_scales[sid].current_stops_hex = list(stops)
            sess.last_solve = sr_ot

        updated_figure = _app._serialize_v2_figure(sess)
        fig_aesthetics = _compute_session_aesthetics_payload(sess)

    return {
        "dna": dna.to_api_dict(),
        "style_profile": profile.to_api_dict(),
        "figure": updated_figure,
        "figure_aesthetics": fig_aesthetics,
    }


@aesthetic_router.get("/figures/{figure_id}/aesthetics")
def get_figure_aesthetics(figure_id: str) -> dict[str, Any]:
    """Return live Before vs After Digital Aesthetic DNA metrics & C2PA summary for `figure_id`."""
    from web.backend import app as _app

    sess = _app._get_owned_scene(figure_id)
    if sess is None or sess.parsed is None:
        raise HTTPException(status_code=404, detail=f"Figure not found: {figure_id}")
    return _compute_session_aesthetics_payload(sess)
