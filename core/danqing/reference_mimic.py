"""Visual Reference Gallery Adapter, Cross-Session Preference Memory (`StyleDNA`), and `Mimic-with-Guardrails` (`danqing.reference_mimic`).

Provides offline-capable read-only indexing across external reference figure galleries
(`AgentFigureGallery`, `ScientificFigureLibrary` / `FigureYa`) and Danqing's built-in
CNS recipe catalog, persistent cross-session visual preference memory, multi-image
reference `StyleDNA` extraction built on `danqing.aesthetics.extract_artwork_aesthetic_dna`,
and deterministic statistical-honesty `Mimic-with-Guardrails` planning.

License: Apache-2.0
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .aesthetics import (
    DEFAULT_CA_GAMMA,
    _decode_rgb_uint8,
    _wrap180,
    extract_artwork_aesthetic_dna,
)
from .color_science import ciede2000_matrix, hex_to_srgb01, oklch_to_hex, srgb_to_oklab
from .palettes import list_palettes
from .recipe_router import get_recipes_dir, load_recipe_index
from .style_engine import StyleProfile, _smallest_enclosing_hue_arc

GALLERY_INDEX_SCHEMA = "danqing.reference_gallery_index.v1.0"
PREFERENCES_SCHEMA = "danqing.visual_preferences.v1.0"
REFERENCE_STYLE_DNA_SCHEMA = "danqing.reference_style_dna.v1.0"
REFERENCE_BUNDLE_SCHEMA = "danqing.reference_bundle.v1.0"
MIMIC_PLAN_SCHEMA = "danqing.mimic_plan.v1.0"
MIMIC_QA_REPORT_SCHEMA = "danqing.mimic_qa_report.v1.0"

VALID_PREFERENCE_ACTIONS: frozenset[str] = frozenset(
    {"like", "reject", "select", "global_like", "global_reject"}
)

_PRIVATE_HOST_PATH_RE = re.compile(r"^(?:/(?:Users|home)/|[A-Za-z]:\\)")
_EMBEDDED_PRIVATE_HOST_PATH_RE = re.compile(r"(?:/(?:Users|home)/[^\s\"'<>]+|[A-Za-z]:\\[^\s\"'<>]+)")

_PLOT_TYPE_ALIASES: dict[str, str] = {
    "bar": "bar",
    "bar_chart": "bar",
    "barplot": "bar",
    "bar_plot": "bar",
    "grouped_bar": "bar",
    "bar_with_sem": "bar_with_sem",
    "stacked_bar": "stacked_bar",
    "stacked_barplot": "stacked_bar",
    "stacked_bar_chart": "stacked_bar",
    "box": "boxplot",
    "boxplot": "boxplot",
    "box_plot": "boxplot",
    "violin": "violin",
    "raincloud": "distribution",
    "forest": "forest",
    "forest_plot": "forest",
    "lollipop": "lollipop",
    "lollipop_chart": "lollipop",
    "volcano": "volcano",
    "volcano_plot": "volcano",
    "heatmap": "heatmap",
    "correlation_heatmap": "heatmap",
    "scatter": "scatter",
    "km": "survival",
    "kaplan_meier": "survival",
    "survival": "survival",
    "schematic": "schematic",
    "architecture": "schematic",
    "flowchart": "schematic",
    "mechanism": "schematic",
    "pathway": "schematic",
    "diagram": "schematic",
    "pipeline": "schematic",
}

_SCHEMATIC_PLOT_TYPES: frozenset[str] = frozenset(
    {"schematic", "architecture", "flowchart", "mechanism", "pathway", "diagram", "pipeline"}
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_plot_type(raw: Any) -> str:
    tok = re.sub(r"[^a-z0-9]+", "_", str(raw or "").strip().lower()).strip("_")
    return tok


def _canonical_plot_family(raw: Any) -> str:
    tok = _normalize_plot_type(raw)
    return _PLOT_TYPE_ALIASES.get(tok, tok)


def _is_private_host_path(value: str) -> bool:
    return bool(_PRIVATE_HOST_PATH_RE.match(value.strip()))


def _sanitize_public_path(raw_path: Any, *, base_root: Path | None = None) -> tuple[str, bool]:
    """Sanitize a path string for public candidate exports; returns (clean_path, was_sanitized)."""
    if raw_path is None:
        return "", False
    s = str(raw_path).strip()
    if not s:
        return "", False
    if _is_private_host_path(s):
        if base_root is not None and not re.match(r"^[A-Za-z]:\\", s):
            try:
                rel = Path(s).resolve().relative_to(base_root.resolve()).as_posix()
                if rel and not _is_private_host_path(rel):
                    return rel, True
            except (OSError, ValueError):
                pass
        return "", True
    if _EMBEDDED_PRIVATE_HOST_PATH_RE.search(s):
        return "", True
    return s, False


def _sanitize_public_text(raw_text: Any) -> tuple[str, bool]:
    """Strip any embedded private host paths from free-text guidance fields."""
    if raw_text is None:
        return "", False
    s = str(raw_text)
    if _EMBEDDED_PRIVATE_HOST_PATH_RE.search(s):
        cleaned = _EMBEDDED_PRIVATE_HOST_PATH_RE.sub("<redacted-local-path>", s)
        return cleaned, True
    return s, False


def _sanitize_guidance(raw_guidance: Any, *, base_root: Path | None = None) -> tuple[dict[str, Any], int]:
    """Normalize 3-part progressive guidance while sanitizing any private host paths."""
    sanitized_hits = 0
    if not isinstance(raw_guidance, dict):
        raw_guidance = {}

    fig_desc, hit1 = _sanitize_public_text(raw_guidance.get("figure_description") or "")
    scr_org, hit2 = _sanitize_public_text(raw_guidance.get("script_organization") or "")
    sanitized_hits += int(hit1) + int(hit2)

    raw_refs = raw_guidance.get("style_references")
    clean_refs: list[str] = []
    if isinstance(raw_refs, str):
        raw_refs = [raw_refs]
    if isinstance(raw_refs, Sequence):
        for item in raw_refs:
            s = str(item).strip()
            if not s:
                continue
            if _is_private_host_path(s):
                rel, hit = _sanitize_public_path(s, base_root=base_root)
                sanitized_hits += int(hit)
                if rel:
                    clean_refs.append(rel)
            else:
                txt, hit = _sanitize_public_text(s)
                sanitized_hits += int(hit)
                if txt:
                    clean_refs.append(txt)

    return (
        {
            "figure_description": fig_desc,
            "script_organization": scr_org,
            "style_references": clean_refs,
        },
        sanitized_hits,
    )


def _normalize_style_tags(raw_tags: Any) -> list[str]:
    if isinstance(raw_tags, str):
        items = [t.strip() for t in re.split(r"[,;]+", raw_tags) if t.strip()]
    elif isinstance(raw_tags, Sequence):
        items = [str(t).strip() for t in raw_tags if str(t).strip()]
    else:
        items = []
    seen: set[str] = set()
    out: list[str] = []
    for tok in items:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            out.append(low)
    return out


def _sanitize_candidate(cand: dict[str, Any], *, base_root: Path | None = None) -> tuple[dict[str, Any], int]:
    """Return a clean, host-path-free normalized candidate dictionary."""
    hits = 0
    preview_clean, p_hit = _sanitize_public_path(
        cand.get("preview_path") or cand.get("preview_image") or cand.get("image_path") or "",
        base_root=base_root,
    )
    hits += int(p_hit)
    guidance_raw = cand.get("guidance")
    if not isinstance(guidance_raw, dict):
        guidance_raw = {
            "figure_description": cand.get("figure_description") or cand.get("description") or "",
            "script_organization": cand.get("script_organization") or "",
            "style_references": cand.get("style_references") or [],
        }
    guidance_clean, g_hits = _sanitize_guidance(guidance_raw, base_root=base_root)
    hits += g_hits

    title_clean, t_hit = _sanitize_public_text(cand.get("title") or cand.get("name") or cand.get("candidate_id") or "")
    hits += int(t_hit)

    out: dict[str, Any] = {
        "candidate_id": str(cand.get("candidate_id") or cand.get("id") or cand.get("recipe_id") or "").strip(),
        "title": title_clean.strip(),
        "plot_type": _normalize_plot_type(
            cand.get("plot_type") or cand.get("chart_type") or cand.get("category") or "general"
        ),
        "source_license": str(cand.get("source_license") or cand.get("license") or "unspecified").strip(),
        "preview_path": preview_clean,
        "style_tags": _normalize_style_tags(cand.get("style_tags") or cand.get("tags") or ()),
        "source_gallery": str(cand.get("source_gallery") or "external").strip(),
        "guidance": guidance_clean,
    }
    if cand.get("recipe_id"):
        out["recipe_id"] = str(cand["recipe_id"]).strip()
    if cand.get("triggers"):
        out["triggers"] = [str(x).strip() for x in cand["triggers"] if str(x).strip()]
    if cand.get("replaces"):
        out["replaces"] = [str(x).strip() for x in cand["replaces"] if str(x).strip()]
    return out, hits


def _parse_external_manifest(manifest_path: Path, base_root: Path) -> tuple[list[dict[str, Any]], str, int]:
    """Parse AgentFigureGallery or ScientificFigureLibrary/FigureYa JSON manifest."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    candidates: list[dict[str, Any]] = []
    sanitized_hits = 0

    if isinstance(raw, dict) and isinstance(raw.get("candidates"), list):
        source_gallery = str(raw.get("source_gallery") or raw.get("gallery") or "agent_figure_gallery")
        for idx, item in enumerate(raw["candidates"]):
            if not isinstance(item, dict):
                continue
            cid = str(item.get("candidate_id") or item.get("id") or f"afg_{idx:04d}").strip()
            enriched = {
                "candidate_id": cid,
                "title": item.get("title") or item.get("name") or cid,
                "plot_type": item.get("plot_type") or item.get("chart_type") or item.get("category") or "general",
                "source_license": item.get("source_license") or item.get("license") or raw.get("license") or "CC-BY-4.0",
                "preview_path": item.get("preview_path") or item.get("preview") or item.get("image_path") or "",
                "style_tags": item.get("style_tags") or item.get("tags") or [],
                "source_gallery": item.get("source_gallery") or source_gallery,
                "guidance": item.get("guidance")
                or {
                    "figure_description": item.get("figure_description") or item.get("description") or "",
                    "script_organization": item.get("script_organization") or "",
                    "style_references": item.get("style_references") or [],
                },
            }
            norm, h = _sanitize_candidate(enriched, base_root=base_root)
            sanitized_hits += h
            candidates.append(norm)
        return candidates, source_gallery, sanitized_hits

    # ScientificFigureLibrary / FigureYa schema (`templates.json` / `index.json` list or dict with `templates`/`items`/`entries`)
    raw_items: list[Any] = []
    default_license = "CC-BY-4.0"
    source_gallery = "scientific_figure_library"
    if isinstance(raw, list):
        raw_items = raw
    elif isinstance(raw, dict):
        default_license = str(raw.get("license") or raw.get("source_license") or "CC-BY-4.0")
        source_gallery = str(raw.get("source_gallery") or raw.get("library") or "scientific_figure_library")
        for key in ("templates", "items", "entries", "figures"):
            if isinstance(raw.get(key), list):
                raw_items = raw[key]
                break

    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            continue
        cid = str(item.get("candidate_id") or item.get("template_id") or item.get("id") or f"sfl_{idx:04d}").strip()
        guidance = {
            "figure_description": item.get("figure_description")
            or (item.get("guidance") or {}).get("figure_description")
            or item.get("description")
            or "",
            "script_organization": item.get("script_organization")
            or (item.get("guidance") or {}).get("script_organization")
            or "",
            "style_references": item.get("style_references")
            or (item.get("guidance") or {}).get("style_references")
            or [],
        }
        enriched = {
            "candidate_id": cid,
            "title": item.get("title") or item.get("name") or cid,
            "plot_type": item.get("plot_type") or item.get("chart_type") or item.get("category") or "general",
            "source_license": item.get("source_license") or item.get("license") or default_license,
            "preview_path": item.get("preview_path") or item.get("preview") or item.get("image") or "",
            "style_tags": item.get("style_tags") or item.get("tags") or item.get("keywords") or [],
            "source_gallery": item.get("source_gallery") or source_gallery,
            "guidance": guidance,
        }
        norm, h = _sanitize_candidate(enriched, base_root=base_root)
        sanitized_hits += h
        candidates.append(norm)

    return candidates, source_gallery, sanitized_hits


def _resolve_external_manifest_path(root_or_manifest: str | Path | None) -> tuple[Path | None, Path | None]:
    raw = root_or_manifest
    if raw is None:
        env_root = os.environ.get("AGENT_FIGURE_GALLERY_ROOT", "").strip()
        if not env_root:
            return None, None
        raw = env_root
    p = Path(raw).expanduser().resolve()
    if p.is_file():
        return p, p.parent
    if p.is_dir():
        for rel in (
            Path("data") / "reference_candidate_index.json",
            Path("reference_candidate_index.json"),
            Path("templates.json"),
            Path("data") / "templates.json",
            Path("index.json"),
        ):
            cand = p / rel
            if cand.is_file():
                return cand, p
    return None, None


def _load_builtin_recipe_candidates() -> list[dict[str, Any]]:
    rdir = get_recipes_dir()
    idx = load_recipe_index(rdir)
    out: list[dict[str, Any]] = []
    for rec in idx.get("recipes") or []:
        rid = str(rec.get("recipe_id") or "").strip()
        if not rid:
            continue
        cat = _normalize_plot_type(rec.get("category") or "general")
        tags = list(rec.get("semantic_colors_used") or [])
        tags.extend(str(x) for x in (rec.get("statistical_intents") or []))
        if rec.get("tier"):
            tags.append(str(rec["tier"]).lower())
        tags.append(cat)
        desc_parts = [str(rec.get("title") or rid)]
        if rec.get("triggers"):
            desc_parts.append("Triggers: " + ", ".join(str(x) for x in rec["triggers"][:4]))
        req_cols = ", ".join(str(c) for c in (rec.get("required_columns") or []))
        opt_cols = ", ".join(str(c) for c in (rec.get("optional_columns") or []))
        script_rel = str(rec.get("script_path") or "")
        cand = {
            "candidate_id": f"danqing_recipe:{rid}",
            "recipe_id": rid,
            "title": str(rec.get("title") or rid),
            "plot_type": cat,
            "source_license": "Apache-2.0",
            "preview_path": script_rel,
            "style_tags": _normalize_style_tags(tags),
            "source_gallery": "danqing_builtin_recipes",
            "triggers": [str(x) for x in (rec.get("triggers") or [])],
            "replaces": [str(x) for x in (rec.get("replaces") or [])],
            "guidance": {
                "figure_description": " | ".join(desc_parts),
                "script_organization": f"Script: {script_rel}; required_columns=[{req_cols}]; optional_columns=[{opt_cols}]",
                "style_references": [f"danqing:{s}" for s in (rec.get("danqing_post_pipeline") or ("recolor", "audit"))],
            },
        }
        out.append(cand)
    return out


def load_reference_gallery_index(
    root_or_manifest: str | Path | None = None,
    *,
    include_builtin_recipes: bool = True,
) -> dict[str, Any]:
    """Load read-only visual reference candidates from external galleries and/or Danqing's built-in recipes."""
    candidates: list[dict[str, Any]] = []
    sources: list[str] = []
    sanitized_count = 0
    seen_ids: set[str] = set()

    manifest_path, base_root = _resolve_external_manifest_path(root_or_manifest)
    if manifest_path is not None and base_root is not None:
        ext_cands, gallery_name, hits = _parse_external_manifest(manifest_path, base_root)
        sanitized_count += hits
        sources.append(gallery_name)
        for c in ext_cands:
            cid = c["candidate_id"]
            if cid and cid not in seen_ids:
                seen_ids.add(cid)
                candidates.append(c)

    if include_builtin_recipes or not candidates:
        builtin = _load_builtin_recipe_candidates()
        if builtin:
            sources.append("danqing_builtin_recipes")
            for c in builtin:
                cid = c["candidate_id"]
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    candidates.append(c)

    return {
        "schema_version": GALLERY_INDEX_SCHEMA,
        "sources": sources,
        "candidate_count": len(candidates),
        "sanitized_private_path_count": sanitized_count,
        "candidates": candidates,
    }


@dataclass
class ReferenceStyleDNA:
    """Aggregated OKLCH perceptual StyleDNA extracted from 1-3 reference images."""

    style_id: str
    name_en: str
    source_sha256s: tuple[str, ...]
    source_count: int
    l_band: tuple[float, float]
    c_band: tuple[float, float]
    hue_anchors: tuple[float, ...]
    hue_sector: tuple[float, float] | None
    preview_swatches: tuple[str, ...]
    seq_stops: tuple[str, ...]
    div_stops: tuple[str, ...]
    whitespace_ratio: float
    matched_palette_id: str
    matched_palette_distance: float
    ca_gamma: float = DEFAULT_CA_GAMMA
    ca_envelope: float = 0.145
    phi_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REFERENCE_STYLE_DNA_SCHEMA,
            "style_id": self.style_id,
            "name_en": self.name_en,
            "source_sha256s": list(self.source_sha256s),
            "source_count": self.source_count,
            "l_band": [round(self.l_band[0], 4), round(self.l_band[1], 4)],
            "c_band": [round(self.c_band[0], 4), round(self.c_band[1], 4)],
            "hue_anchors": [round(h, 1) for h in self.hue_anchors],
            "hue_sector": [round(self.hue_sector[0], 1), round(self.hue_sector[1], 1)]
            if self.hue_sector is not None
            else None,
            "preview_swatches": list(self.preview_swatches),
            "seq_stops": list(self.seq_stops),
            "div_stops": list(self.div_stops),
            "whitespace_ratio": round(self.whitespace_ratio, 4),
            "matched_palette_id": self.matched_palette_id,
            "matched_palette_distance": round(self.matched_palette_distance, 3),
            "ca_gamma": round(self.ca_gamma, 4),
            "ca_envelope": round(self.ca_envelope, 4),
            "phi_score": round(self.phi_score, 2),
        }

    def to_style_profile(self) -> StyleProfile:
        h0 = self.hue_anchors[0] if self.hue_anchors else 210.0
        h1 = self.hue_anchors[1] if len(self.hue_anchors) >= 2 else (h0 + 28.0) % 360.0
        div_b = (
            self.hue_anchors[-1]
            if len(self.hue_anchors) >= 2 and abs(_wrap180(self.hue_anchors[-1] - h0)) >= 35.0
            else (h0 + 180.0) % 360.0
        )
        return StyleProfile(
            id=self.style_id,
            name_en=self.name_en,
            name_zh="参考审美基因",
            description_en="Aggregated OKLCH Reference StyleDNA envelope and harmonic hue anchors.",
            description_zh="从参考图像提取的 OKLCH 审美基因包络与主色相锚点。",
            l_band=self.l_band,
            c_band=self.c_band,
            hue_anchors=self.hue_anchors,
            hue_sector=self.hue_sector,
            hue_pull=0.58,
            seq_hue_pair=(h1, h0),
            div_hue_poles=(h0, div_b),
            recessive_control_hex="#DCE3E8",
            preview_swatches=self.preview_swatches[:4],
        )


def _match_closest_danqing_palette(swatch_hexes: Sequence[str]) -> tuple[str, float]:
    """Find closest discrete/qualitative Danqing palette by symmetric CIEDE2000 distance."""
    palettes = [p for p in list_palettes(include_conventions=False) if p.colors]
    if not palettes:
        return "okabe_ito", 0.0
    if not swatch_hexes:
        return palettes[0].id, 0.0

    src_rgb = np.stack([hex_to_srgb01(hx) for hx in swatch_hexes], axis=0)
    src_lab = srgb_to_oklab(src_rgb)
    src_centroid = np.mean(src_lab, axis=0)

    # Fast OKLab pre-filter across all 3,400+ palettes, then exact CIEDE2000 on top 48 candidates
    coarse: list[tuple[float, Any]] = []
    for pal in palettes:
        if pal.order != "discrete" and pal.kind != "qualitative":
            continue
        p_rgb = np.stack([hex_to_srgb01(c) for c in pal.colors[:12]], axis=0)
        p_lab = srgb_to_oklab(p_rgb)
        d_mat = np.linalg.norm(src_lab[:, None, :] - p_lab[None, :, :], axis=2)
        sym = 0.5 * (float(np.mean(np.min(d_mat, axis=1))) + float(np.mean(np.min(d_mat, axis=0))))
        cent_d = float(np.linalg.norm(src_centroid - np.mean(p_lab, axis=0)))
        coarse.append((sym + 0.15 * cent_d, pal))

    if not coarse:
        coarse = [(0.0, palettes[0])]
    coarse.sort(key=lambda t: (t[0], t[1].id))
    shortlist = [pal for _, pal in coarse[:48]]

    best_id = shortlist[0].id
    best_dist = float("inf")
    for pal in shortlist:
        p_rgb = np.stack([hex_to_srgb01(c) for c in pal.colors[:12]], axis=0)
        de_mat = ciede2000_matrix(src_rgb, p_rgb)
        sym_de = 0.5 * (float(np.mean(np.min(de_mat, axis=1))) + float(np.mean(np.min(de_mat, axis=0))))
        if sym_de < best_dist - 1e-6 or (abs(sym_de - best_dist) <= 1e-6 and pal.id < best_id):
            best_dist = sym_de
            best_id = pal.id
    return best_id, round(best_dist, 4)


def _estimate_canvas_whitespace_ratio(image_bytes: bytes) -> float:
    """Fraction of high-lightness near-white canvas pixels (sRGB >= 235 on all channels)."""
    rgb = _decode_rgb_uint8(image_bytes, max_side=384)
    near_white = (rgb[:, :, 0] >= 235) & (rgb[:, :, 1] >= 235) & (rgb[:, :, 2] >= 235)
    return float(np.mean(near_white))


def extract_reference_style_dna(
    image_sources: Sequence[str | Path | bytes] | str | Path | bytes,
    *,
    style_id: str | None = None,
    name_en: str = "Reference Style DNA",
) -> ReferenceStyleDNA:
    """Extract aggregated ReferenceStyleDNA from 1-3 reference image paths or raw PNG/JPG/WEBP bytes."""
    if isinstance(image_sources, (str, Path, bytes, bytearray)):
        sources: list[str | Path | bytes] = [image_sources]
    else:
        sources = list(image_sources)

    if not sources or len(sources) > 3:
        raise ValueError(f"extract_reference_style_dna expects 1 to 3 image sources, got {len(sources)}")

    raw_blobs: list[bytes] = []
    for src in sources:
        if isinstance(src, (bytes, bytearray)):
            blob = bytes(src)
        else:
            p = Path(src).expanduser().resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Reference image not found: {p}")
            blob = p.read_bytes()
        if not blob:
            raise ValueError("Reference image payload is empty")
        raw_blobs.append(blob)

    dnas = [extract_artwork_aesthetic_dna(blob) for blob in raw_blobs]
    ws_ratios = [_estimate_canvas_whitespace_ratio(blob) for blob in raw_blobs]
    shas = tuple(d.source_sha256 for d in dnas)
    agg_hash = hashlib.sha256("|".join(shas).encode("utf-8")).hexdigest()[:10]
    eff_id = style_id or f"ref_dna_{agg_hash}"

    l_lo = float(np.mean([d.l_band[0] for d in dnas]))
    l_hi = float(np.mean([d.l_band[1] for d in dnas]))
    if l_hi <= l_lo + 0.05:
        l_hi = min(0.67, l_lo + 0.18)
    c_lo = float(np.mean([d.c_band[0] for d in dnas]))
    c_hi = float(np.mean([d.c_band[1] for d in dnas]))
    if c_hi <= c_lo + 0.02:
        c_hi = min(0.148, c_lo + 0.045)

    merged_anchors: list[float] = []
    merged_swatches: list[str] = []
    for d in dnas:
        for h_val, sw in zip(d.hue_anchors, d.preview_swatches):
            if all(abs(_wrap180(h_val - a)) >= 18.0 for a in merged_anchors):
                merged_anchors.append(round(float(h_val), 1))
                merged_swatches.append(str(sw).upper())
            if len(merged_anchors) >= 6:
                break
        if len(merged_anchors) >= 6:
            break

    # Ensure remaining swatches if fewer than 4
    for d in dnas:
        for sw in d.preview_swatches:
            su = str(sw).upper()
            if su not in merged_swatches and len(merged_swatches) < 6:
                merged_swatches.append(su)
        for h_val in d.hue_anchors:
            if len(merged_anchors) < 4 and all(abs(_wrap180(h_val - a)) >= 10.0 for a in merged_anchors):
                merged_anchors.append(round(float(h_val), 1))

    if not merged_anchors:
        merged_anchors = [210.0, 175.0, 38.0, 350.0]
    if not merged_swatches:
        merged_swatches = [oklch_to_hex(0.54, 0.08, h) for h in merged_anchors[:4]]

    arc_s, arc_e, span = _smallest_enclosing_hue_arc(merged_anchors)
    hue_sector = ((arc_s - 8.0) % 360.0, (arc_e + 8.0) % 360.0) if (len(merged_anchors) >= 2 and span <= 125.0) else None

    if len(dnas) == 1:
        seq_stops = tuple(str(s).upper() for s in dnas[0].seq_stops)
        div_stops = tuple(str(s).upper() for s in dnas[0].div_stops)
    else:
        h_lead = merged_anchors[0]
        h_sec = merged_anchors[1] if len(merged_anchors) >= 2 else (h_lead + 22.0) % 360.0
        h_opp = (
            merged_anchors[-1]
            if len(merged_anchors) >= 2 and abs(_wrap180(merged_anchors[-1] - h_lead)) >= 45.0
            else (h_lead + 180.0) % 360.0
        )
        seq_stops = tuple(
            oklch_to_hex(
                0.94 - (0.94 - max(0.30, l_lo - 0.05)) * (k / 4.0),
                0.015 + (max(0.065, c_hi) - 0.015) * ((k / 4.0) ** 0.8),
                (h_sec + (k / 4.0) * _wrap180(h_lead - h_sec)) % 360.0,
            ).upper()
            for k in range(5)
        )
        div_stops = (
            oklch_to_hex(max(0.32, l_lo), max(0.072, c_hi), h_lead).upper(),
            oklch_to_hex(0.65, 0.55 * max(0.072, c_hi), h_lead).upper(),
            "#F5F5F2",
            oklch_to_hex(0.65, 0.55 * max(0.072, c_hi), h_opp).upper(),
            oklch_to_hex(max(0.32, l_lo), max(0.072, c_hi), h_opp).upper(),
        )

    matched_pal_id, matched_pal_dist = _match_closest_danqing_palette(merged_swatches)
    avg_ws = float(np.mean(ws_ratios))
    avg_env = float(np.mean([d.ca_envelope for d in dnas]))
    avg_phi = float(np.mean([100.0 * d.canvas_metrics.phi_equal_raw for d in dnas]))

    return ReferenceStyleDNA(
        style_id=eff_id,
        name_en=name_en,
        source_sha256s=shas,
        source_count=len(dnas),
        l_band=(round(l_lo, 4), round(l_hi, 4)),
        c_band=(round(c_lo, 4), round(c_hi, 4)),
        hue_anchors=tuple(merged_anchors),
        hue_sector=hue_sector,
        preview_swatches=tuple(merged_swatches),
        seq_stops=seq_stops,
        div_stops=div_stops,
        whitespace_ratio=round(avg_ws, 4),
        matched_palette_id=matched_pal_id,
        matched_palette_distance=matched_pal_dist,
        ca_gamma=DEFAULT_CA_GAMMA,
        ca_envelope=round(avg_env, 4),
        phi_score=round(avg_phi, 2),
    )


class PreferenceStore:
    """Cross-session persistent visual reference preference & StyleDNA store."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path: Path | None = Path(path).expanduser().resolve() if path is not None else None
        self.schema_version: str = PREFERENCES_SCHEMA
        self.global_likes: set[str] = set()
        self.global_rejects: set[str] = set()
        self.preferred_style_tags: dict[str, float] = {}
        self.sessions: dict[str, dict[str, Any]] = {}
        self.style_dnas: dict[str, dict[str, Any]] = {}

    def _ensure_session(self, session_id: str) -> dict[str, Any]:
        sid = str(session_id or "default").strip() or "default"
        if sid not in self.sessions:
            self.sessions[sid] = {
                "likes": [],
                "rejects": [],
                "selects": [],
                "history": [],
            }
        return self.sessions[sid]

    def to_dict(self) -> dict[str, Any]:
        clean_sessions: dict[str, Any] = {}
        for sid in sorted(self.sessions):
            s = self.sessions[sid]
            clean_sessions[sid] = {
                "likes": sorted(set(str(x) for x in s.get("likes", []))),
                "rejects": sorted(set(str(x) for x in s.get("rejects", []))),
                "selects": sorted(set(str(x) for x in s.get("selects", []))),
                "history": list(s.get("history", [])),
            }
        return {
            "schema_version": PREFERENCES_SCHEMA,
            "global_likes": sorted(self.global_likes),
            "global_rejects": sorted(self.global_rejects),
            "preferred_style_tags": {k: round(float(v), 4) for k, v in sorted(self.preferred_style_tags.items())},
            "sessions": clean_sessions,
            "style_dnas": copy.deepcopy(self.style_dnas),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, path: str | Path | None = None) -> "PreferenceStore":
        store = cls(path=path)
        if not isinstance(data, dict):
            return store
        store.global_likes = set(str(x) for x in (data.get("global_likes") or []))
        store.global_rejects = set(str(x) for x in (data.get("global_rejects") or []))
        raw_tags = data.get("preferred_style_tags") or {}
        if isinstance(raw_tags, dict):
            store.preferred_style_tags = {str(k).lower(): float(v) for k, v in raw_tags.items()}
        raw_sessions = data.get("sessions") or {}
        if isinstance(raw_sessions, dict):
            for sid, sdata in raw_sessions.items():
                if not isinstance(sdata, dict):
                    continue
                store.sessions[str(sid)] = {
                    "likes": list(sdata.get("likes") or []),
                    "rejects": list(sdata.get("rejects") or []),
                    "selects": list(sdata.get("selects") or []),
                    "history": list(sdata.get("history") or []),
                }
        raw_dnas = data.get("style_dnas") or {}
        if isinstance(raw_dnas, dict):
            store.style_dnas = copy.deepcopy(raw_dnas)
        return store

    def load(self) -> "PreferenceStore":
        if self.path is not None and self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            loaded = PreferenceStore.from_dict(data, path=self.path)
            self.global_likes = loaded.global_likes
            self.global_rejects = loaded.global_rejects
            self.preferred_style_tags = loaded.preferred_style_tags
            self.sessions = loaded.sessions
            self.style_dnas = loaded.style_dnas
        return self

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path).expanduser().resolve() if path is not None else self.path
        if target is None:
            raise ValueError("PreferenceStore.save() requires a file path")
        self.path = target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return target

    def record_preference(
        self,
        candidate_id: str,
        action: str,
        *,
        session_id: str = "default",
        style_tags: Sequence[str] = (),
        note: str = "",
    ) -> dict[str, Any]:
        act = str(action or "").strip().lower()
        if act not in VALID_PREFERENCE_ACTIONS:
            raise ValueError(f"Invalid preference action {action!r}; valid: {sorted(VALID_PREFERENCE_ACTIONS)}")
        cid = str(candidate_id or "").strip()
        if not cid:
            raise ValueError("candidate_id must be non-empty")

        tags = _normalize_style_tags(style_tags)
        sess = self._ensure_session(session_id)
        s_likes = set(sess["likes"])
        s_rejects = set(sess["rejects"])
        s_selects = set(sess["selects"])

        tag_delta = 0.0
        if act == "global_like":
            self.global_likes.add(cid)
            self.global_rejects.discard(cid)
            tag_delta = 2.0
        elif act == "global_reject":
            self.global_rejects.add(cid)
            self.global_likes.discard(cid)
            tag_delta = -1.5
        elif act == "like":
            s_likes.add(cid)
            s_rejects.discard(cid)
            tag_delta = 1.0
        elif act == "select":
            s_selects.add(cid)
            s_rejects.discard(cid)
            tag_delta = 1.5
        elif act == "reject":
            s_rejects.add(cid)
            s_likes.discard(cid)
            s_selects.discard(cid)
            tag_delta = -0.5

        sess["likes"] = sorted(s_likes)
        sess["rejects"] = sorted(s_rejects)
        sess["selects"] = sorted(s_selects)

        for tag in tags:
            self.preferred_style_tags[tag] = round(self.preferred_style_tags.get(tag, 0.0) + tag_delta, 4)

        event = {
            "candidate_id": cid,
            "action": act,
            "session_id": str(session_id or "default"),
            "style_tags": tags,
            "note": str(note or ""),
            "timestamp_utc": _utc_now_iso(),
        }
        sess["history"].append(event)
        return event

    def register_style_dna(self, style_dna: ReferenceStyleDNA | dict[str, Any]) -> dict[str, Any]:
        payload = style_dna.to_dict() if isinstance(style_dna, ReferenceStyleDNA) else dict(style_dna)
        sid = str(payload.get("style_id") or "").strip()
        if not sid:
            raise ValueError("style_dna must contain a non-empty 'style_id'")
        self.style_dnas[sid] = copy.deepcopy(payload)
        return self.style_dnas[sid]

    def rank_candidates(
        self,
        candidates: Sequence[dict[str, Any]],
        *,
        session_id: str = "default",
    ) -> list[dict[str, Any]]:
        sess = self.sessions.get(str(session_id or "default"), {})
        s_likes = set(sess.get("likes") or ())
        s_selects = set(sess.get("selects") or ())
        s_rejects = set(sess.get("rejects") or ())

        ranked: list[tuple[float, float, str, dict[str, Any]]] = []
        for cand in candidates:
            cid = str(cand.get("candidate_id") or "")
            if cid in self.global_rejects or cid in s_rejects:
                continue
            pref_boost = 0.0
            if cid in self.global_likes:
                pref_boost += 5.0
            if cid in s_selects:
                pref_boost += 3.0
            if cid in s_likes:
                pref_boost += 2.0
            for tag in _normalize_style_tags(cand.get("style_tags") or ()):
                w = float(self.preferred_style_tags.get(tag, 0.0))
                if w != 0.0:
                    pref_boost += max(-2.0, min(3.0, w)) * 0.5
            base_score = float(cand.get("match_score") or 0.0)
            total = round(base_score + pref_boost, 4)
            enriched = dict(cand)
            enriched["preference_boost"] = round(pref_boost, 4)
            enriched["total_score"] = total
            ranked.append((total, pref_boost, cid, enriched))

        ranked.sort(key=lambda tup: (-tup[0], -tup[1], tup[2]))
        return [tup[3] for tup in ranked]


def query_reference_candidates(
    index: dict[str, Any] | Sequence[dict[str, Any]],
    *,
    plot_type: str = "",
    query: str = "",
    preferences: PreferenceStore | dict[str, Any] | None = None,
    session_id: str = "default",
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Query visual reference candidates by plot_type, semantic query tokens, and PreferenceStore."""
    raw_cands = list(index.get("candidates") or []) if isinstance(index, dict) else list(index)
    target_pt = _normalize_plot_type(plot_type)
    target_fam = _canonical_plot_family(plot_type)
    query_tokens = [tok for tok in re.findall(r"[a-z0-9_]+", str(query or "").lower()) if len(tok) >= 2]

    scored: list[dict[str, Any]] = []
    for cand in raw_cands:
        c_pt = _normalize_plot_type(cand.get("plot_type"))
        c_fam = _canonical_plot_family(cand.get("plot_type"))
        tags = _normalize_style_tags(cand.get("style_tags") or ())
        guidance = cand.get("guidance") if isinstance(cand.get("guidance"), dict) else {}
        haystack = " ".join(
            [
                str(cand.get("candidate_id") or ""),
                str(cand.get("title") or ""),
                c_pt,
                " ".join(tags),
                " ".join(str(x) for x in (cand.get("triggers") or ())),
                " ".join(str(x) for x in (cand.get("replaces") or ())),
                str(guidance.get("figure_description") or ""),
                str(guidance.get("script_organization") or ""),
                " ".join(str(x) for x in (guidance.get("style_references") or ())),
            ]
        ).lower()

        score = 0.0
        if target_pt:
            if c_pt == target_pt:
                score += 10.0
            elif c_fam == target_fam:
                score += 8.0
            elif target_pt in tags or target_fam in tags or target_pt in haystack:
                score += 5.0
            else:
                continue

        if query_tokens:
            hits = 0
            for tok in query_tokens:
                if tok in tags or tok == c_pt or tok == c_fam:
                    score += 3.0
                    hits += 1
                elif tok in haystack:
                    score += 1.5
                    hits += 1
            if hits == 0 and not target_pt:
                continue
        elif not target_pt:
            score += 1.0

        item = dict(cand)
        item["match_score"] = round(score, 4)
        scored.append(item)

    if preferences is not None:
        store = preferences if isinstance(preferences, PreferenceStore) else PreferenceStore.from_dict(preferences)
        ranked = store.rank_candidates(scored, session_id=session_id)
    else:
        ranked = sorted(scored, key=lambda c: (-float(c.get("match_score") or 0.0), str(c.get("candidate_id") or "")))
        for item in ranked:
            item.setdefault("preference_boost", 0.0)
            item.setdefault("total_score", float(item.get("match_score") or 0.0))

    return ranked[: max(1, int(top_k))]


def export_reference_bundle(
    selected_candidates: Sequence[dict[str, Any]],
    *,
    style_dna: ReferenceStyleDNA | dict[str, Any] | None = None,
    output_path: str | Path | None = None,
    session_id: str = "default",
) -> dict[str, Any]:
    """Export a sanitized, SHA-256 sealed visual reference bundle (`danqing.reference_bundle.v1.0`)."""
    clean_cands: list[dict[str, Any]] = []
    sanitized_count = 0
    for c in selected_candidates:
        if not isinstance(c, dict):
            continue
        norm, hits = _sanitize_candidate(c)
        sanitized_count += hits
        clean_cands.append(norm)

    dna_dict: dict[str, Any] | None = None
    if style_dna is not None:
        dna_dict = style_dna.to_dict() if isinstance(style_dna, ReferenceStyleDNA) else dict(style_dna)

    bundle: dict[str, Any] = {
        "schema_version": REFERENCE_BUNDLE_SCHEMA,
        "session_id": str(session_id or "default"),
        "candidate_count": len(clean_cands),
        "candidate_ids": [c["candidate_id"] for c in clean_cands],
        "selected_candidates": clean_cands,
        "style_dna": dna_dict,
        "sanitized_private_path_count": sanitized_count,
    }
    digest_bytes = json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    bundle["bundle_sha256"] = hashlib.sha256(digest_bytes).hexdigest()

    if output_path is not None:
        out_p = Path(output_path).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return bundle


def plan_mimic_with_guardrails(
    bundle: dict[str, Any],
    data_profile: dict[str, Any],
) -> dict[str, Any]:
    """Produce a deterministic 5-role PaperBanana-inspired Mimic-with-Guardrails execution plan."""
    selected = list(bundle.get("selected_candidates") or [])
    style_dna = bundle.get("style_dna") if isinstance(bundle.get("style_dna"), dict) else None

    first_cand_pt = str(selected[0].get("plot_type") or "") if selected else ""
    ref_plot_type = _normalize_plot_type(
        data_profile.get("reference_plot_type") or first_cand_pt or data_profile.get("plot_type") or "general"
    )
    ref_family = _canonical_plot_family(ref_plot_type)

    is_schematic = bool(data_profile.get("is_schematic", False)) or (ref_plot_type in _SCHEMATIC_PLOT_TYPES) or (
        ref_family in _SCHEMATIC_PLOT_TYPES
    )
    visualizer_mode = "figurespec_vector_compiler" if is_schematic else "code_only_savefig_verified"

    target_geometry = ref_plot_type or "general"
    guardrail_overrides: list[str] = []
    overlay_individual_points = bool(data_profile.get("overlay_individual_points", False))
    require_ci_bars = bool(data_profile.get("require_ci_bars", False))
    require_zoom_inset = bool(data_profile.get("require_zoom_inset", False))

    n_per_group_raw = data_profile.get("n_per_group")
    n_per_group = int(n_per_group_raw) if n_per_group_raw is not None else None

    # Rule 1: Small-N bar / bar_chart / bar_with_sem -> preserve StyleDNA, override geometry to individual points
    if ref_plot_type in {"bar", "bar_chart", "bar_with_sem", "barplot", "grouped_bar"} and (
        n_per_group is not None and n_per_group <= 10
    ):
        target_geometry = "beeswarm_overlay"
        overlay_individual_points = True
        guardrail_overrides.append("SMALL_N_BAR_OVERRIDDEN_TO_INDIVIDUAL_POINTS")

    # Rule 2: Boxplot without individual points -> enforce overlay_individual_points=True
    if ref_family == "boxplot" and not bool(data_profile.get("has_individual_points", False)) and not overlay_individual_points:
        overlay_individual_points = True
        guardrail_overrides.append("NAKED_BOXPLOT_PREVENTED")

    # Rule 3: Forest / lollipop with ratio metric -> lock CI bars
    if ref_family in {"forest", "lollipop"} and bool(data_profile.get("is_ratio_metric", False)):
        require_ci_bars = True
        guardrail_overrides.append("EFFECT_RATIO_CI_LOCKED")

    # Rule 4: Stacked bar with dominant class > 50% and minor class < 2% -> zoom inset required
    dom_frac = float(data_profile.get("dominant_class_fraction") or 0.0)
    minor_raw = data_profile.get("minor_class_fraction")
    minor_frac = float(minor_raw) if minor_raw is not None else 1.0
    if ref_family == "stacked_bar" and dom_frac > 0.50 and minor_frac < 0.02:
        require_zoom_inset = True
        guardrail_overrides.append("DOMINANT_CLASS_INSET_REQUIRED")

    stylist_dna = {
        "preserved": style_dna is not None,
        "style_id": (style_dna or {}).get("style_id"),
        "matched_palette_id": (style_dna or {}).get("matched_palette_id", "okabe_ito"),
        "l_band": (style_dna or {}).get("l_band"),
        "c_band": (style_dna or {}).get("c_band"),
        "hue_anchors": (style_dna or {}).get("hue_anchors", []),
        "preview_swatches": (style_dna or {}).get("preview_swatches", []),
        "canvas_background": "#FFFFFF",
        "primary_ink": "#000000",
    }

    roles = {
        "retriever": {
            "role": "retriever",
            "candidate_ids": [c.get("candidate_id") for c in selected],
            "source_galleries": sorted({str(c.get("source_gallery") or "") for c in selected if c.get("source_gallery")}),
            "reference_plot_type": ref_plot_type,
        },
        "planner": {
            "role": "planner",
            "reference_plot_type": ref_plot_type,
            "target_geometry": target_geometry,
            "alternative_geometries": ["strip_box", "beeswarm_overlay"] if target_geometry == "beeswarm_overlay" else [target_geometry],
            "overlay_individual_points": overlay_individual_points,
            "require_ci_bars": require_ci_bars,
            "require_zoom_inset": require_zoom_inset,
            "guardrail_overrides": list(guardrail_overrides),
        },
        "stylist": {
            "role": "stylist",
            "style_dna": stylist_dna,
            "enforce_zero_subtitle_paper": True,
            "enforce_colorblind_safe": True,
        },
        "visualizer": {
            "role": "visualizer",
            "visualizer_mode": visualizer_mode,
            "diffusion_generation_allowed": False,
            "required_api": "danqing.figure_spec.compile_figure_spec" if is_schematic else "danqing.mpl.savefig_verified",
            "required_outputs": [".svg", ".png"] if is_schematic else [".pdf", ".svg", ".png", ".canvas.json"],
        },
        "critic": {
            "role": "critic",
            "required_gates": (
                ["validate_figure_spec", "inspect_svg_canvas(strict=True)", "zero_collisions", "min_eff_pt>=7.0"]
                if is_schematic
                else ["savefig_verified(strict=True)", "audit-visual", "zero_collisions", "min_eff_pt>=7.0", "bold_ratio<=0.75"]
            ),
            "fail_closed": True,
        },
    }

    return {
        "schema_version": MIMIC_PLAN_SCHEMA,
        "reference_plot_type": ref_plot_type,
        "target_geometry": target_geometry,
        "visualizer_mode": visualizer_mode,
        "is_schematic": is_schematic,
        "overlay_individual_points": overlay_individual_points,
        "require_ci_bars": require_ci_bars,
        "require_zoom_inset": require_zoom_inset,
        "guardrail_overrides": guardrail_overrides,
        "preserved_style_dna": stylist_dna,
        "roles": roles,
    }


def evaluate_mimic_reproduction(
    original_png: str | Path,
    repro_png: str | Path,
    *,
    core_zones: Sequence[tuple[int, int, int, int]] = (),
    panel_crops: dict[str, tuple[int, int, int, int]] | None = None,
    repro_svg: str | Path | None = None,
    out_dir: str | Path | None = None,
    title_original: str = "Original Reference Figure",
    title_repro: str = "Danqing Pure-Vector Reproduction",
    typography_mode: str = "print_dense_cell",
    target_width_in: float = 9.2,
    zoom_panel_width: int = 900,
) -> dict[str, Any]:
    """Run quantitative visual alignment + 200%-zoom QA plate generation + SVG forensics on a mimic pass.

    Returns a SHA-256 sealed `danqing.mimic_qa_report.v1.0` dictionary reporting:
      - `foreground_iou`: non-white ink spatial overlap across the full canvas
      - `core_zones_iou`: structural zone IoU over declared `core_zones` (or full canvas if empty)
      - `luminance_r`: grayscale luminance Pearson correlation
      - `rgb_mae_255`: pixel-wise mean absolute RGB difference (0-255 scale)
      - `svg_forensics`: optional `inspect_svg_canvas()` report when `repro_svg` is supplied
      - `comparison_plate_path` & `zoom_sheet_paths`: generated high-res QA images when `out_dir` is given
    """
    from PIL import Image, ImageDraw, ImageFont

    orig_p = Path(original_png).expanduser().resolve()
    repro_p = Path(repro_png).expanduser().resolve()
    im_o = Image.open(orig_p).convert("RGB")
    im_r = Image.open(repro_p).convert("RGB")
    if im_r.size != im_o.size:
        im_r = im_r.resize(im_o.size, Image.Resampling.LANCZOS)

    a = np.asarray(im_o, dtype=np.float64)
    b = np.asarray(im_r, dtype=np.float64)
    m_a = np.any(a < 245.0, axis=2)
    m_b = np.any(b < 245.0, axis=2)
    fg_union = int(np.sum(m_a | m_b))
    fg_iou = float(np.sum(m_a & m_b)) / max(1, fg_union)

    ga = (0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]).ravel()
    gb = (0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]).ravel()
    if float(np.std(ga)) < 1e-9 or float(np.std(gb)) < 1e-9:
        lum_r = 1.0 if np.allclose(ga, gb) else 0.0
    else:
        lum_r = float(np.corrcoef(ga, gb)[0, 1])
    rgb_mae = float(np.mean(np.abs(a - b)))

    if core_zones:
        inter, union = 0, 0
        h_img, w_img = a.shape[:2]
        for x0, y0, x1, y1 in core_zones:
            cx0, cy0 = max(0, int(x0)), max(0, int(y0))
            cx1, cy1 = min(w_img, int(x1)), min(h_img, int(y1))
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            fa = np.any(a[cy0:cy1, cx0:cx1] < 252.0, axis=2)
            fb = np.any(b[cy0:cy1, cx0:cx1] < 252.0, axis=2)
            inter += int(np.sum(fa & fb))
            union += int(np.sum(fa | fb))
        core_iou = float(inter) / max(1, union)
    else:
        core_iou = fg_iou

    comp_path_str = ""
    zoom_paths: list[str] = []
    if out_dir is not None:
        od = Path(out_dir).expanduser().resolve()
        od.mkdir(parents=True, exist_ok=True)
        try:
            font_hdr = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
            font_sub = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 16)
        except Exception:
            font_hdr = ImageFont.load_default()
            font_sub = ImageFont.load_default()

        pad, bar_h, gap = 18, 40, 20
        pw = im_o.width + 2 * pad
        ph = pad + bar_h + 6 + im_o.height + gap + bar_h + 6 + im_r.height + pad
        plate = Image.new("RGB", (pw, ph), (255, 255, 255))
        dr = ImageDraw.Draw(plate)
        y = pad
        dr.rectangle([pad, y, pw - pad, y + bar_h], fill=(240, 244, 250), outline=(188, 202, 224), width=2)
        dr.text((pad + 12, y + 9), title_original, fill=(18, 38, 72), font=font_hdr)
        plate.paste(im_o, (pad, y + bar_h + 6))

        y += bar_h + 6 + im_o.height + gap
        dr.rectangle([pad, y, pw - pad, y + bar_h], fill=(236, 249, 241), outline=(162, 214, 182), width=2)
        dr.text((pad + 12, y + 9), title_repro, fill=(16, 78, 44), font=font_hdr)
        plate.paste(im_r, (pad, y + bar_h + 6))
        comp_p = od / "mimic_compare_plate.png"
        plate.save(comp_p)
        comp_path_str = str(comp_p)

        if panel_crops:
            rows: list[Image.Image] = []
            for label, box in panel_crops.items():
                x0, y0, x1, y1 = [int(v) for v in box]
                co = im_o.crop((max(0, x0), max(0, y0), min(im_o.width, x1), min(im_o.height, y1)))
                cr = im_r.crop((max(0, x0), max(0, y0), min(im_r.width, x1), min(im_r.height, y1)))
                tw = max(200, int(zoom_panel_width))
                sc = tw / max(1, co.width)
                th = max(80, int(round(co.height * sc)))
                zo = co.resize((tw, th), Image.Resampling.LANCZOS)
                zr = cr.resize((tw, th), Image.Resampling.LANCZOS)
                row = Image.new("RGB", (tw * 2 + 28, th + 38), (248, 250, 252))
                dr_r = ImageDraw.Draw(row)
                dr_r.text((10, 8), f"{label} — ORIGINAL", fill=(20, 40, 80), font=font_sub)
                dr_r.text((tw + 18, 8), f"{label} — REPRO", fill=(16, 85, 44), font=font_sub)
                row.paste(zo, (10, 32))
                row.paste(zr, (tw + 18, 32))
                rows.append(row)
            for idx in range(0, len(rows), 2):
                chunk = rows[idx : idx + 2]
                mw = max(r.width for r in chunk) + 16
                mh = sum(r.height for r in chunk) + 12 * (len(chunk) - 1) + 16
                sheet = Image.new("RGB", (mw, mh), (255, 255, 255))
                cy = 8
                for r in chunk:
                    sheet.paste(r, (8, cy))
                    cy += r.height + 12
                zp = od / f"mimic_zoom_sheet_{idx // 2 + 1}.png"
                sheet.save(zp)
                zoom_paths.append(str(zp))

    svg_report: dict[str, Any] | None = None
    if repro_svg is not None:
        from .svg_canvas_forensics import inspect_svg_canvas

        svg_report = inspect_svg_canvas(
            repro_svg,
            target_width_in=target_width_in,
            typography_mode=typography_mode,
        )

    report: dict[str, Any] = {
        "schema_version": MIMIC_QA_REPORT_SCHEMA,
        "canvas_size_px": [im_o.width, im_o.height],
        "visual_metrics": {
            "foreground_iou": round(fg_iou, 4),
            "core_zones_iou": round(core_iou, 4),
            "luminance_r": round(lum_r, 4),
            "rgb_mae_255": round(rgb_mae, 3),
        },
        "comparison_plate_path": comp_path_str,
        "zoom_sheet_paths": zoom_paths,
        "svg_forensics": svg_report,
        "svg_strict_passed": bool(svg_report["strict_passed"]) if svg_report is not None else None,
    }
    digest_bytes = json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    report["report_sha256"] = hashlib.sha256(digest_bytes).hexdigest()
    return report
