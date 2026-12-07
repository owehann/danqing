"""FastAPI router for Danqing Layout Studio v2 (`/api/v2/layout/*`)."""

from __future__ import annotations

import base64
from collections import OrderedDict
import io
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Literal
from urllib.parse import quote
import uuid

from fastapi import APIRouter, File, HTTPException, Response, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

from danqing.certificate import build_defect_ticket_bundle, extract_defect_findings_from_report
from danqing.external_oracles import compile_layout_typst_adapter
from danqing.image_forensics import audit_image_duplications
from danqing.layout.compiler import TypographyConfig, compile_modular_scene, render_naive_uniform_svg
from danqing.layout.exporter import build_mode_b_slot_contract, render_scene_pdf, render_scene_svg, render_svg_to_png
from danqing.layout.gates import run_layout_gates
from danqing.mpl import export_r_ggplot_hook, get_rcparams
from danqing.visual_hygiene import audit_microscopy_luminance, check_uncropped_multipanel_raster
from danqing.layout.ir import (
    BentoBlock,
    BentoRow,
    LegendOrientMode,
    LegendPosMode,
    PanelIR,
    PanelStyleOverride,
    ROIInsetPos,
    ROILineStyle,
    ROIOverlaySpec,
    ROIShapeMode,
    TextItemOverride,
)
from danqing.layout.parser import parse_svg_panel, parse_uploaded_file
from danqing.layout.solver import LAYOUT_MODES
from danqing.layout.specs import FONT_FAMILIES, JOURNAL_FAMILIES, JOURNAL_SPECS

layout_router = APIRouter(prefix="/api/v2/layout", tags=["layout"])

REPO_ROOT = Path(__file__).resolve().parents[2]
PANELS_DIR = REPO_ROOT / "bench" / "layout_panels"

_CATALOG_META: list[dict[str, Any]] = []
_PANEL_STORE: OrderedDict[str, PanelIR] = OrderedDict()
_SAMPLE_PACKS_CACHE: list[dict[str, Any]] | None = None
MAX_UPLOADED_PANELS = 24 if os.getenv("DANQING_LOW_MEMORY") == "1" else 96

SAMPLE_PACK_SPECS: list[dict[str, Any]] = [
    {
        "pack_id": "pack_10_spatial_clinical",
        "panel_ids": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08", "P09", "P10"],
        "journal_id": "nature_double",
        "layout_mode": "auto_bento",
        "title_zh": "10 图空间病理与多队列临床图谱",
        "title_en": "10-Panel Spatial & Clinical Atlas",
        "sub_zh": "含 H&E 全景及联动 ROI、免疫荧光、胶图与 6 张异构尺寸统计图",
        "sub_en": "Locked H&E + linked ROI, mIF, immunoblot, and 6 multi-scale charts",
        "cite_zh": "公开数据：10x Genomics Visium · UCI WDBC / HCV / Cleveland",
        "cite_en": "Public data: 10x Genomics Visium · UCI WDBC / HCV / Cleveland",
    },
    {
        "pack_id": "pack_9_spine_matrix",
        "panel_ids": ["P01", "P02", "P05", "P06", "P07", "P08", "P09", "P10", "P11"],
        "journal_id": "cell_double",
        "layout_mode": "uniform_3col",
        "title_zh": "9 图三栏严谨内轴对齐矩阵",
        "title_en": "9-Panel Three-Column Spine Grid",
        "sub_zh": "检验超宽指标名气泡图与迷你粗框柱状图的内坐标轴对齐与字号归一",
        "sub_en": "Aligns wide-margin dot matrices and compact bar plots onto shared spines",
        "cite_zh": "公开数据：Palmer Penguins · UCI 肝脏与冠脉临床队列",
        "cite_en": "Public data: Palmer Penguins · UCI Liver & Cardiology Cohorts",
    },
    {
        "pack_id": "pack_12_hero_fullpage",
        "panel_ids": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08", "P09", "P10", "P11", "P12"],
        "journal_id": "nature_double",
        "layout_mode": "hero_bento",
        "title_zh": "12 图整页主视觉跨行综合版",
        "title_en": "12-Panel Full-Page Hero Composition",
        "sub_zh": "左上跨双行主视觉切片 + 全套组学火山图、异速回归与锁比例信号通路图",
        "sub_en": "Two-row hero histology anchor paired with omics charts and locked pathway",
        "cite_zh": "公开数据：10x Genomics · Palmer LTER · KEGG hsa04012",
        "cite_en": "Public data: 10x Genomics · Palmer LTER · KEGG hsa04012",
    },
]


def _ensure_catalog() -> None:
    if _CATALOG_META:
        return
    manifest_path = PANELS_DIR / "MANIFEST.json"
    if not manifest_path.exists():
        return
    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    for it in items:
        pid = str(it["panel_id"])
        svg_path = PANELS_DIR / str(it["filename"])
        raw_bytes = svg_path.read_bytes()
        roi_dict = it.get("default_roi")
        roi_spec = ROIOverlaySpec(**roi_dict) if isinstance(roi_dict, dict) else ROIOverlaySpec(enabled=False)
        ir = parse_svg_panel(
            raw_bytes,
            panel_id=pid,
            title_hint=str(it["title"]),
            category_badge=str(it["category"]),
            source_citation=str(it["source"]),
            force_locked_special=bool(it["locked_special"]),
            default_roi=roi_spec,
        )
        _PANEL_STORE[pid] = ir
        _CATALOG_META.append(
            {
                "panel_id": pid,
                "filename": it["filename"],
                "elasticity": ir.elasticity,
                "locked_special": bool(ir.locked_special),
                "has_legend": (bool(ir.legend_entries) or ir.colorbar is not None) and not ir.locked_special,
                "is_colorbar": (ir.colorbar is not None) and not ir.locked_special,
                "is_categorical_x": ir.is_categorical_x,
                "default_selected": bool(it["default_selected"]),
                "raw_size_desc": it["raw_size_desc"],
                "source": it["source"],
                "is_builtin": True,
                "thumb_svg": raw_bytes.decode("utf-8", errors="replace"),
                "default_roi": roi_spec.__dict__,
            }
        )


def _get_sample_packs() -> list[dict[str, Any]]:
    global _SAMPLE_PACKS_CACHE
    if _SAMPLE_PACKS_CACHE is not None:
        return _SAMPLE_PACKS_CACHE
    _ensure_catalog()
    out: list[dict[str, Any]] = []
    for sp in SAMPLE_PACK_SPECS:
        sub_panels = [_PANEL_STORE[pid] for pid in sp["panel_ids"] if pid in _PANEL_STORE]
        cfg = TypographyConfig(journal_id=sp["journal_id"], layout_mode=sp["layout_mode"])
        scene = compile_modular_scene(sub_panels, cfg)
        svg_thumb = render_scene_svg(scene, show_guides=False)
        out.append(
            {
                **sp,
                "panel_count": len(sub_panels),
                "preview_svg": svg_thumb,
            }
        )
    _SAMPLE_PACKS_CACHE = out
    return out


class ROIPayload(BaseModel):
    enabled: bool = False
    x_norm: float = 0.30
    y_norm: float = 0.28
    w_norm: float = 0.30
    h_norm: float = 0.30
    label: str = "ROI"
    color: str = "#F59E0B"
    dashed: bool = True
    shape: ROIShapeMode = "rect"
    line_style: ROILineStyle | None = None
    stroke_pt: float = 0.85
    show_leaders: bool = False
    inset_enabled: bool = False
    inset_pos: ROIInsetPos = "br"
    inset_x_norm: float = 0.58
    inset_y_norm: float = 0.54
    inset_scale: float = 0.36
    own_crop: bool = False
    scale_bar_um: float | None = None
    fov_width_um: float | None = None
    linked_source_id: str | None = None


class DeriveROIRequest(BaseModel):
    source_panel_id: str
    title_hint: str | None = None
    roi: ROIPayload | None = None


class TextItemOverridePayload(BaseModel):
    color: str | None = None
    font_family: str | None = None
    bold: bool | None = None
    italic: bool = False
    font_scale: float = 1.0
    text: str | None = None


class PanelOverridePayload(BaseModel):
    custom_tag: str | None = None
    font_scale: float = 1.0
    legend_scale: float = 1.0
    marker_scale: float = 1.0
    stroke_scale: float = 1.0
    show_title: bool | None = None
    panel_font_family: str | None = None
    legend_font_family: str | None = None
    legend_bold: bool = False
    legend_text_color: str = "#000000"
    legend_match_swatch: bool = False
    legend_orient: LegendOrientMode = "auto"
    legend_pos: LegendPosMode = "auto"
    legend_xy_norm: tuple[float, float] = (0.62, 0.06)
    legend_cols: int = 1
    legend_bg: bool = True
    pad_top_mm: float = 0.0
    pad_bottom_mm: float = 0.0
    pad_left_mm: float = 0.0
    pad_right_mm: float = 0.0
    frame_width_ratio: float = 1.0
    category_spacing: float = 1.0
    text_overrides: dict[str, TextItemOverridePayload] = Field(default_factory=dict)


class BentoBlockPayload(BaseModel):
    panel_ids: list[str]
    weight: float = 4.0


class BentoRowPayload(BaseModel):
    blocks: list[BentoBlockPayload]
    height_scale: float = 1.0


class ComposeRequest(BaseModel):
    panel_ids: list[str] = Field(default_factory=list)
    journal_id: str = "nature_double"
    custom_width_mm: float | None = None
    custom_max_height_mm: float | None = None
    tag_case_override: Literal["lower", "upper"] | None = None
    tag_flow: Literal["row_major", "col_major"] = "row_major"
    layout_mode: str = "auto_bento"
    font_family: str = "Arial"
    tag_pt: float = 8.0
    title_pt: float = 6.8
    axis_title_pt: float = 6.5
    tick_pt: float = 6.0
    annotation_pt: float = 5.6
    axis_stroke_pt: float = 0.50
    data_stroke_pt: float = 0.65
    grid_stroke_pt: float = 0.30
    gutter_mm: float = 3.2
    marker_pt: float = 1.35
    show_panel_titles: bool = True
    hoist_shared_legends: bool = False
    show_guides: bool = False
    include_naive: bool = False
    span_overrides: dict[str, int] = Field(default_factory=dict)
    locked_overrides: dict[str, bool] = Field(default_factory=dict)
    roi_overrides: dict[str, ROIPayload] = Field(default_factory=dict)
    panel_overrides: dict[str, PanelOverridePayload] = Field(default_factory=dict)
    bento_rows: list[BentoRowPayload] | None = None


class ExportRequest(ComposeRequest):
    format: str = "pdf"
    dpi: int = 300


def _build_derived_zoom_ir(
    src: PanelIR,
    derived_id: str,
    roi_spec: ROIOverlaySpec,
    title_hint: str | None = None,
) -> PanelIR:
    clean_title = (title_hint or f"{src.title_hint} ({roi_spec.label or 'Zoom'})").strip()[:38]
    return PanelIR(
        panel_id=derived_id,
        title_hint=clean_title,
        category_badge=f"Zoom <- {src.panel_id}",
        source_citation=src.source_citation,
        raw_width_pt=320.0,
        raw_height_pt=320.0,
        viewbox=src.viewbox,
        spine_box=src.spine_box,
        elasticity="L0_LOCKED_SPECIAL",
        locked_special=True,
        raw_svg_bytes=src.raw_svg_bytes,
        rasters=list(src.rasters[:1]),
        default_roi=roi_spec,
        ideal_aspect=1.0 if roi_spec.shape == "circle" else max(0.65, min(1.85, src.ideal_aspect)),
        min_aspect=0.55,
        max_aspect=2.20,
    )


def _resolve_request(
    req: ComposeRequest,
) -> tuple[list[PanelIR], TypographyConfig, dict[str, ROIOverlaySpec], dict[str, PanelStyleOverride], list[BentoRow] | None]:
    _ensure_catalog()
    rois = {pid: ROIOverlaySpec(**r.model_dump()) for pid, r in req.roi_overrides.items()}
    for pid in req.panel_ids:
        if pid not in _PANEL_STORE and pid in rois:
            r_ov = rois[pid]
            if r_ov.linked_source_id and r_ov.linked_source_id in _PANEL_STORE:
                _PANEL_STORE[pid] = _build_derived_zoom_ir(_PANEL_STORE[r_ov.linked_source_id], pid, r_ov)
    selected = [_PANEL_STORE[pid] for pid in req.panel_ids if pid in _PANEL_STORE]
    if not selected:
        raise HTTPException(status_code=400, detail="No valid panels selected.")
    cfg = TypographyConfig(
        journal_id=req.journal_id,
        custom_width_mm=req.custom_width_mm,
        custom_max_height_mm=req.custom_max_height_mm,
        tag_case_override=req.tag_case_override,
        tag_flow=req.tag_flow,
        layout_mode=req.layout_mode,
        font_family=req.font_family,
        tag_pt=req.tag_pt,
        title_pt=req.title_pt,
        axis_title_pt=req.axis_title_pt,
        tick_pt=req.tick_pt,
        annotation_pt=req.annotation_pt,
        axis_stroke_pt=req.axis_stroke_pt,
        data_stroke_pt=req.data_stroke_pt,
        grid_stroke_pt=req.grid_stroke_pt,
        gutter_mm=req.gutter_mm,
        marker_pt=req.marker_pt,
        show_panel_titles=req.show_panel_titles,
        hoist_shared_legends=req.hoist_shared_legends,
    )
    povs: dict[str, PanelStyleOverride] = {}
    for pid, ov in req.panel_overrides.items():
        d = ov.model_dump()
        raw_tovs = d.pop("text_overrides", {}) or {}
        povs[pid] = PanelStyleOverride(
            **d,
            text_overrides={k: TextItemOverride(**v) for k, v in raw_tovs.items()},
        )
    rows = (
        [
            BentoRow(
                blocks=[BentoBlock(panel_ids=list(b.panel_ids), weight=b.weight) for b in r.blocks],
                height_scale=r.height_scale,
            )
            for r in req.bento_rows
        ]
        if req.bento_rows is not None
        else None
    )
    return selected, cfg, rois, povs, rows


@layout_router.get("/init")
def api_layout_init() -> dict[str, Any]:
    _ensure_catalog()
    return {
        "panels": _CATALOG_META,
        "packs": _get_sample_packs(),
        "journals": [j.__dict__ for j in JOURNAL_SPECS.values()],
        "journal_families": JOURNAL_FAMILIES,
        "layout_modes": LAYOUT_MODES,
        "font_families": list(FONT_FAMILIES.keys()),
    }


@layout_router.post("/derive-roi")
def api_layout_derive_roi(req: DeriveROIRequest) -> dict[str, Any]:
    _ensure_catalog()
    src = _PANEL_STORE.get(req.source_panel_id)
    if src is None:
        raise HTTPException(status_code=404, detail=f"Source panel '{req.source_panel_id}' not found.")
    zid = f"Z_{req.source_panel_id}_{uuid.uuid4().hex[:4].upper()}"
    if req.roi is not None:
        roi_spec = ROIOverlaySpec(**req.roi.model_dump())
        roi_spec.linked_source_id = req.source_panel_id
        roi_spec.enabled = True
    else:
        src_r = src.default_roi
        roi_spec = ROIOverlaySpec(
            enabled=True,
            x_norm=src_r.x_norm if src_r.w_norm > 0.03 else 0.28,
            y_norm=src_r.y_norm if src_r.h_norm > 0.03 else 0.25,
            w_norm=src_r.w_norm if src_r.w_norm > 0.03 else 0.32,
            h_norm=src_r.h_norm if src_r.h_norm > 0.03 else 0.32,
            label=src_r.label or "ROI",
            color=src_r.color or "#F59E0B",
            dashed=src_r.dashed,
            shape=src_r.shape,
            line_style=src_r.line_style,
            stroke_pt=src_r.stroke_pt,
            show_leaders=src_r.show_leaders,
            scale_bar_um=(src_r.scale_bar_um * 0.25) if src_r.scale_bar_um else None,
            fov_width_um=src_r.fov_width_um,
            linked_source_id=req.source_panel_id,
            own_crop=False,
        )
    ir = _build_derived_zoom_ir(src, zid, roi_spec, title_hint=req.title_hint)
    _PANEL_STORE[zid] = ir
    dyn_keys = [k for k in _PANEL_STORE if k.startswith(("U", "Z_"))]
    while len(dyn_keys) > MAX_UPLOADED_PANELS * 2:
        old_k = dyn_keys.pop(0)
        _PANEL_STORE.pop(old_k, None)

    return {
        "panel": {
            "panel_id": zid,
            "filename": f"{ir.title_hint}.svg",
            "elasticity": ir.elasticity,
            "locked_special": True,
            "has_legend": False,
            "is_colorbar": False,
            "is_categorical_x": False,
            "default_selected": True,
            "raw_size_desc": f"Zoom <- {req.source_panel_id}",
            "source": ir.source_citation,
            "is_builtin": False,
            "thumb_svg": src.raw_svg_bytes.decode("utf-8", errors="replace"),
            "default_roi": roi_spec.__dict__,
        }
    }


@layout_router.post("/upload")
async def api_layout_upload(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    _ensure_catalog()
    added: list[dict[str, Any]] = []
    for uf in files:
        raw = await uf.read()
        if not raw:
            continue
        uid = "U" + uuid.uuid4().hex[:6].upper()
        fname = uf.filename or f"{uid}.svg"
        ir = parse_uploaded_file(fname, raw, panel_id=uid)
        _PANEL_STORE[uid] = ir
        custom_keys = [k for k in _PANEL_STORE if k.startswith("U")]
        while len(custom_keys) > MAX_UPLOADED_PANELS:
            old_k = custom_keys.pop(0)
            _PANEL_STORE.pop(old_k, None)

        added.append(
            {
                "panel_id": uid,
                "filename": fname,
                "elasticity": ir.elasticity,
                "locked_special": ir.locked_special,
                "has_legend": (bool(ir.legend_entries) or ir.colorbar is not None) and not ir.locked_special,
                "is_colorbar": (ir.colorbar is not None) and not ir.locked_special,
                "is_categorical_x": ir.is_categorical_x,
                "default_selected": True,
                "raw_size_desc": f"{ir.raw_width_pt:.0f}×{ir.raw_height_pt:.0f} pt",
                "source": ir.source_citation,
                "is_builtin": False,
                "thumb_svg": ir.raw_svg_bytes.decode("utf-8", errors="replace"),
                "default_roi": ir.default_roi.__dict__,
            }
        )
    return {"uploaded": added}


@layout_router.post("/compose")
def api_layout_compose(req: ComposeRequest) -> dict[str, Any]:
    selected, cfg, rois, povs, rows = _resolve_request(req)
    scene = compile_modular_scene(
        selected,
        cfg,
        span_overrides=req.span_overrides,
        locked_overrides=req.locked_overrides,
        roi_overrides=rois,
        panel_overrides=povs,
        bento_rows=rows,
        source_lookup=dict(_PANEL_STORE),
    )
    modular_svg = render_scene_svg(scene, show_guides=req.show_guides)
    if req.include_naive:
        naive_svg, naive_stats = render_naive_uniform_svg(selected, cfg)
    else:
        naive_svg = ""
        naive_stats = {
            "min_font_pt": 4.2,
            "max_font_pt": 11.4,
            "min_stroke_pt": 0.28,
            "max_stroke_pt": 1.65,
        }
    eff_max_h = req.custom_max_height_mm or JOURNAL_SPECS.get(req.journal_id, JOURNAL_SPECS["nature_double"]).max_height_mm
    audit = run_layout_gates(scene, selected, max_height_mm=eff_max_h)
    contract = build_mode_b_slot_contract(scene)
    col_tier: Literal["single", "one_half", "double", "slide"] = (
        "single"
        if scene.width_mm <= 100.0
        else ("one_half" if scene.width_mm <= 140.0 else ("double" if scene.width_mm <= 210.0 else "slide"))
    )
    rc_preview = get_rcparams(preset="cns_clean", column=col_tier, min_font_pt=max(6.0, float(req.tick_pt)))
    w_in_rc, h_in_rc = rc_preview["figure.figsize"]
    contract["mpl_hook_snippet"] = (
        f"# Danqing Upstream Python Hook synced to {req.journal_id} ({round(scene.width_mm, 1)} mm)\n"
        f"import danqing.mpl as dqmpl\n"
        f"import matplotlib.pyplot as plt\n\n"
        f"dqmpl.use(preset='cns_clean', column={col_tier!r}, min_font_pt={max(6.0, float(req.tick_pt)):.1f})\n"
        f"fig, ax = plt.subplots(figsize=({w_in_rc}, {h_in_rc}))\n"
        f"# ... build panel graphics ...\n"
        f"assert dqmpl.check_figure_collisions(fig)['passed']\n"
        f"fig.savefig('panel_ready.pdf')\n"
    )
    contract["r_ggplot_hook_snippet"] = export_r_ggplot_hook(None, preset="cns_clean")

    txts_by_panel: dict[str, list[dict[str, Any]]] = {}
    for ct in scene.texts:
        if not ct.panel_id or not ct.item_key or ct.role in ("SCALEBAR_TEXT", "INSET_TEXT"):
            continue
        txts_by_panel.setdefault(ct.panel_id, []).append(
            {
                "item_key": ct.item_key,
                "role": ct.role,
                "text": ct.text,
                "orig_text": ct.orig_text or ct.text,
                "bbox_mm": [round(v, 3) for v in ct.bbox_mm],
                "font_pt": round(ct.font_pt, 2),
                "font_family": ct.font_family,
                "bold": ct.bold,
                "italic": ct.italic,
                "fill": ct.fill,
                "angle_deg": round(ct.angle_deg, 1),
                "swatch_color": ct.swatch_color,
            }
        )

    slots_meta = [
        {
            "panel_id": sl.panel_id,
            "tag_label": sl.tag_label,
            "row_idx": sl.row_idx,
            "block_idx": sl.block_idx,
            "stack_idx": sl.stack_idx,
            "col_start": sl.col_start,
            "col_span": sl.col_span,
            "weight": round(sl.weight, 3),
            "row_span": sl.row_span,
            "outer_box_mm": [round(v, 3) for v in sl.outer_box_mm],
            "spine_box_mm": [round(v, 3) for v in sl.spine_box_mm],
            "legend_box_mm": [round(v, 3) for v in sl.legend_box_mm] if sl.legend_box_mm else None,
            "inset_box_mm": [round(v, 3) for v in sl.inset_box_mm] if sl.inset_box_mm else None,
            "roi_boxes": [
                {
                    "owner_id": rb.owner_id,
                    "box_mm": [round(v, 3) for v in rb.box_mm],
                    "x_norm": round(rb.x_norm, 4),
                    "y_norm": round(rb.y_norm, 4),
                    "w_norm": round(rb.w_norm, 4),
                    "h_norm": round(rb.h_norm, 4),
                    "shape": rb.shape,
                    "line_style": rb.line_style,
                    "color": rb.color,
                    "stroke_pt": round(rb.stroke_pt, 2),
                    "label": rb.label,
                    "show_leaders": rb.show_leaders,
                }
                for rb in sl.roi_boxes
            ],
            "effective_legend_pos": sl.effective_legend_pos,
            "effective_legend_orient": sl.effective_legend_orient,
            "has_legend": sl.has_legend,
            "is_colorbar": sl.is_colorbar,
            "is_categorical_x": sl.is_categorical_x,
            "locked_special": sl.locked_special,
            "elasticity": sl.elasticity,
            "text_items": txts_by_panel.get(sl.panel_id, []),
        }
        for sl in scene.slots
    ]

    bento_out = [
        {
            "blocks": [{"panel_ids": b.panel_ids, "weight": round(b.weight, 3)} for b in r.blocks],
            "height_scale": round(r.height_scale, 3),
        }
        for r in scene.bento_rows
    ]

    return {
        "modular_svg": modular_svg,
        "naive_svg": naive_svg,
        "naive_stats": naive_stats,
        "page_width_mm": round(scene.width_mm, 2),
        "page_height_mm": round(scene.height_mm, 2),
        "shared_legend_hoisted": scene.shared_legend_hoisted,
        "overflow_warning": scene.overflow_warning,
        "slots": slots_meta,
        "bento_rows": bento_out,
        "row_bounds_mm": [[round(y0, 3), round(y1, 3)] for y0, y1 in scene.row_bounds_mm],
        "audit": audit,
        "mode_b_contract": contract,
    }


@layout_router.post("/export")
def api_layout_export(req: ExportRequest) -> Response:
    selected, cfg, rois, povs, rows = _resolve_request(req)
    scene = compile_modular_scene(
        selected,
        cfg,
        span_overrides=req.span_overrides,
        locked_overrides=req.locked_overrides,
        roi_overrides=rois,
        panel_overrides=povs,
        bento_rows=rows,
        source_lookup=dict(_PANEL_STORE),
    )
    fmt = req.format.lower()
    stem = f"danqing_layout_{req.journal_id}_{len(selected)}panels"
    if fmt == "svg":
        svg_str = render_scene_svg(scene, show_guides=False)
        return Response(
            content=svg_str.encode("utf-8"),
            media_type="image/svg+xml",
            headers={"Content-Disposition": f'attachment; filename="{stem}.svg"'},
        )
    if fmt == "png":
        svg_str = render_scene_svg(scene, show_guides=False)
        png_bytes = render_svg_to_png(svg_str, dpi=max(150, min(600, req.dpi)), width_mm=scene.width_mm)
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{stem}_{req.dpi}dpi.png"'},
        )
    if fmt == "lockfile":
        contract = build_mode_b_slot_contract(scene)
        return Response(
            content=json.dumps(contract, indent=2, ensure_ascii=False).encode("utf-8"),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{quote("figure_layout.lock.json")}"'},
        )
    if fmt in ("typst", "typ"):
        meta_fname = {m["panel_id"]: str(m.get("filename") or m["panel_id"]) for m in _CATALOG_META}
        with tempfile.TemporaryDirectory() as tmp_dir:
            typ_out = Path(tmp_dir) / f"{stem}.typ"
            compile_layout_typst_adapter(
                scene,
                typ_out,
                panel_paths=[
                    str(getattr(p, "filename", "") or meta_fname.get(p.panel_id, p.panel_id))
                    for p in selected
                ],
            )
            typ_bytes = typ_out.read_bytes()
        return Response(
            content=typ_bytes,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}.typ"'},
        )

    pdf_bytes = render_scene_pdf(scene)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{stem}.pdf"'},
    )


_B64_IMG_RE = re.compile(r'data:image/(?:png|jpeg|jpg|webp);base64,([A-Za-z0-9+/=\s]+)', re.I)


def _save_bounded_png(raw_img_bytes: bytes, dest_path: Path, max_dim: int = 1600) -> bool:
    try:
        with Image.open(io.BytesIO(raw_img_bytes)) as im:
            im_rgb = im.convert("RGB")
            w, h = im_rgb.size
            if min(w, h) < 24:
                return False
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                im_rgb = im_rgb.resize(
                    (max(24, int(round(w * scale))), max(24, int(round(h * scale)))),
                    Image.Resampling.BILINEAR,
                )
            im_rgb.save(dest_path, format="PNG")
        return True
    except Exception:
        return False


@layout_router.post("/visual-hygiene")
def api_layout_visual_hygiene(req: ComposeRequest) -> dict[str, Any]:
    """Run P5 brightfield luminance continuity, lateral blank-margin crop checks & P3-1 cross-panel duplication scan."""
    selected, cfg, rois, povs, rows = _resolve_request(req)
    scene = compile_modular_scene(
        selected,
        cfg,
        span_overrides=req.span_overrides,
        locked_overrides=req.locked_overrides,
        roi_overrides=rois,
        panel_overrides=povs,
        bento_rows=rows,
        source_lookup=dict(_PANEL_STORE),
    )

    meta_fname = {m["panel_id"]: str(m.get("filename") or m["panel_id"]) for m in _CATALOG_META}
    tag_by_pid = {sl.panel_id: sl.tag_label for sl in scene.slots}
    fname_by_pid = {
        p.panel_id: str(getattr(p, "filename", "") or meta_fname.get(p.panel_id, p.panel_id))
        for p in selected
    }
    linked_roi_pairs: set[frozenset[str]] = set()
    for p in selected:
        ov_roi = rois.get(p.panel_id)
        src_id = (
            (ov_roi.linked_source_id if ov_roi else None)
            or getattr(getattr(p, "default_roi", None), "linked_source_id", None)
        )
        if src_id:
            linked_roi_pairs.add(frozenset((p.panel_id, str(src_id))))

    # Collect primary non-overlay raster per panel in slot order (up to 24 panels)
    panel_raw_bytes: list[tuple[str, str, bytes]] = []
    seen_pids: set[str] = set()

    by_pid_raster: dict[str, bytes] = {}
    for cr in scene.rasters:
        if not cr.is_overlay and cr.panel_id and cr.panel_id not in by_pid_raster:
            by_pid_raster[cr.panel_id] = cr.png_bytes

    for rl in scene.locked_svgs:
        if not rl.is_overlay and rl.panel_id and rl.panel_id not in by_pid_raster:
            m = _B64_IMG_RE.search(rl.svg_inner_xml or "")
            if m:
                try:
                    by_pid_raster[rl.panel_id] = base64.b64decode(re.sub(r"\s+", "", m.group(1)))
                except Exception:
                    pass

    for sl in scene.slots:
        pid = sl.panel_id
        if pid in seen_pids or pid not in by_pid_raster:
            continue
        seen_pids.add(pid)
        panel_raw_bytes.append((pid, sl.tag_label or pid, by_pid_raster[pid]))
        if len(panel_raw_bytes) >= 24:
            break

    with tempfile.TemporaryDirectory() as tmp_dir:
        tp = Path(tmp_dir)
        saved_paths: list[Path] = []
        file_meta: dict[str, dict[str, str]] = {}
        for idx, (pid, tag_lbl, img_b) in enumerate(panel_raw_bytes):
            safe_tag = re.sub(r"[^A-Za-z0-9_-]+", "", tag_lbl) or f"p{idx + 1}"
            fname = f"panel_{safe_tag}_{pid}.png"
            dest = tp / fname
            if _save_bounded_png(img_b, dest):
                saved_paths.append(dest)
                file_meta[fname] = {
                    "panel_id": pid,
                    "tag_label": tag_lbl,
                    "source_filename": fname_by_pid.get(pid, fname),
                }

        if not saved_paths:
            empty_tickets = build_defect_ticket_bundle("layout_hygiene", [], "layout_composition")
            return {
                "passed": True,
                "raster_panel_count": 0,
                "luminance": {"passed": True, "evaluated_images": [], "findings": []},
                "margins": [],
                "duplications": {"clean": True, "n_findings": 0, "findings": []},
                "findings": [],
                "defect_tickets": empty_tickets,
            }

        lum_rep = audit_microscopy_luminance(saved_paths, min_l=95.0, max_delta_l=22.0)
        for ev in lum_rep.get("evaluated_images") or []:
            meta = file_meta.get(str(ev.get("file") or ""), {})
            ev["panel_id"] = meta.get("panel_id", "")
            ev["tag_label"] = meta.get("tag_label", "")
            ev["source_filename"] = meta.get("source_filename", "")

        margin_reps: list[dict[str, Any]] = []
        combined_findings: list[dict[str, Any]] = []

        for f in lum_rep.get("findings") or []:
            meta = file_meta.get(str(f.get("file") or ""), {})
            rec = {
                **f,
                "panel_id": meta.get("panel_id", ""),
                "tag_label": meta.get("tag_label", ""),
                "source_filename": meta.get("source_filename", ""),
            }
            combined_findings.append(rec)

        for sp in saved_paths:
            mr = check_uncropped_multipanel_raster(sp, max_blank_frac=0.35)
            meta = file_meta.get(sp.name, {})
            mr["panel_id"] = meta.get("panel_id", "")
            mr["tag_label"] = meta.get("tag_label", "")
            mr["source_filename"] = meta.get("source_filename", "")
            margin_reps.append(mr)
            for mf in mr.get("findings") or []:
                combined_findings.append(
                    {
                        **mf,
                        "panel_id": meta.get("panel_id", ""),
                        "tag_label": meta.get("tag_label", ""),
                        "source_filename": meta.get("source_filename", ""),
                    }
                )

        dup_rep = audit_image_duplications(saved_paths)
        enriched_dups: list[dict[str, Any]] = []
        for df in dup_rep.get("findings") or []:
            oa = Path(str(df.get("object_a") or "")).name
            ob = Path(str(df.get("object_b") or "")).name
            ma = file_meta.get(oa, {})
            mb = file_meta.get(ob, {})
            pid_a = ma.get("panel_id", "")
            pid_b = mb.get("panel_id", "")
            if pid_a and pid_b and frozenset((pid_a, pid_b)) in linked_roi_pairs:
                continue
            d_rec = {
                **df,
                "panel_id_a": pid_a,
                "tag_a": ma.get("tag_label", ""),
                "panel_id_b": pid_b,
                "tag_b": mb.get("tag_label", ""),
            }
            enriched_dups.append(d_rec)
            combined_findings.append(
                {
                    "rule_code": str(df.get("rule_code") or "IMAGE_DUPLICATION"),
                    "severity": "CRITICAL",
                    "file": oa,
                    "panel_id": ma.get("panel_id", ""),
                    "tag_label": f"{ma.get('tag_label', '?')} ↔ {mb.get('tag_label', '?')}",
                    "detail": (
                        f"Panel {ma.get('tag_label', oa)} and Panel {mb.get('tag_label', ob)} share "
                        f"high raster similarity (transform={df.get('transform')}, ZNCC={df.get('zncc')})"
                    ),
                }
            )
        dup_rep["findings"] = enriched_dups
        dup_rep["n_findings"] = len(enriched_dups)
        dup_rep["clean"] = len(enriched_dups) == 0

    raw_tkt = extract_defect_findings_from_report(
        "audit-visual",
        {"findings": combined_findings},
        "layout_composition",
    )
    tickets = build_defect_ticket_bundle("layout_hygiene", raw_tkt, "layout_composition")
    return {
        "passed": len(combined_findings) == 0,
        "raster_panel_count": len(saved_paths),
        "luminance": lum_rep,
        "margins": margin_reps,
        "duplications": dup_rep,
        "findings": combined_findings,
        "defect_tickets": tickets,
    }
