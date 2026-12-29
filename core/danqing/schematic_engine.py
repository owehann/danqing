"""Hybrid Mechanism Schematic Engine (`danqing.schematic_engine`).

Separates causal biological topology & deterministic vector typography from optional
AI-generated zero-text entity sprites (`gemini-nano-banana-3` / `gemini-3-pro-image`):
1. `validate_mechanism_graph()` verifies node/edge topology, nomenclature cleanliness,
   zero internal-audit jargon, and binds entity colors from `ENTITY_COLOR_REGISTRY.json`.
2. `generate_entity_sprite()` produces either a zero-text white-background PNG sprite
   via Gemini Image API (or mock hook) or a clean deterministic biological vector icon.
3. `render_mechanism_schematic_svg()` composes an editable layered compartment SVG with
   collision-free Bezier/orthogonal causal edges (`activates`, `inhibits`, `recruits`,
   `transforms`, `hypothesis`), `>= 7.5 pt` Sans typography, and mandatory
   `inspect_svg_canvas()` verification.
"""
from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import math
import re
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from .bio_primitives import (
    basal_cell_svg,
    perturbation_badge_svg,
    pixel_cell_badge_svg,
    rna_squiggle_svg,
    robot_agent_node_svg,
    spiky_cell_svg,
)
from .color_science import optimal_cell_text_hex
from .figure_spec import compile_figure_spec, validate_figure_spec
from .mpl import find_internal_jargon_hits
from .svg_canvas_forensics import inspect_svg_canvas
from .visual_hygiene import _humanize_identifier, check_publication_nomenclature, load_label_glossary
from .visual_kb import load_entity_color_registry
from .vlm_forensics import (
    DualTransportVisionClient,
    _get_blocked_gcp_projects,
    _resolve_gcp_project,
    _resolve_gemini_api_key,
)

_VALID_RELATIONS = {"activates", "inhibits", "recruits", "transforms", "hypothesis"}


def _pick_entity_color(label: str, entity_type: str, reg_entities: dict[str, str], default_hex: str = "#4E79A7") -> str:
    for probe in (label, entity_type):
        if probe in reg_entities:
            return reg_entities[probe]
    low = f"{label} {entity_type}".lower()
    for ent_k, hex_v in reg_entities.items():
        if ent_k.lower() in low or any(tok in low for tok in ent_k.lower().split() if len(tok) >= 4):
            return hex_v
    return default_hex


def validate_mechanism_graph(
    graph_spec: dict[str, Any],
    *,
    registry_path: str | Path | None = None,
    nomenclature_profile: str = "P3_JOURNAL_PRINT_FIG",
) -> dict[str, Any]:
    """Validate mechanism schematic topology, nomenclature hygiene, and entity colors."""
    reg = load_entity_color_registry(registry_path)
    reg_entities = dict(reg.get("entities") or {})

    raw_nodes = list(graph_spec.get("nodes") or [])
    raw_edges = list(graph_spec.get("edges") or [])
    errors: list[str] = []
    node_ids: set[str] = set()
    normalized_nodes: list[dict[str, Any]] = []
    canvas_strings: list[str] = []

    title = str(graph_spec.get("title") or "").strip()
    if title:
        canvas_strings.append(title)

    for idx, nd in enumerate(raw_nodes):
        if not isinstance(nd, dict):
            errors.append(f"Node index {idx} must be a dict")
            continue
        nid = str(nd.get("id") or "").strip()
        label = str(nd.get("label") or "").strip()
        if not nid or not label:
            errors.append(f"Node index {idx} missing required 'id' or 'label'")
            continue
        if nid in node_ids:
            errors.append(f"Duplicate node id {nid!r}")
            continue
        node_ids.add(nid)
        etype = str(nd.get("entity_type") or "Cell").strip()
        compartment = str(nd.get("compartment") or nd.get("layer") or "Microenvironment").strip()
        tier = int(nd.get("tier") if nd.get("tier") is not None else min(idx, 3))
        color = str(nd.get("color") or _pick_entity_color(label, etype, reg_entities))
        normalized_nodes.append({
            "id": nid,
            "label": label,
            "entity_type": etype,
            "compartment": compartment,
            "tier": max(0, tier),
            "color": color,
            "claim_id": str(nd.get("claim_id") or "").strip(),
            "sprite_prompt": str(nd.get("sprite_prompt") or f"{label} ({etype})").strip(),
        })
        canvas_strings.append(label)
        canvas_strings.append(compartment)

    normalized_edges: list[dict[str, Any]] = []
    for idx, ed in enumerate(raw_edges):
        if not isinstance(ed, dict):
            errors.append(f"Edge index {idx} must be a dict")
            continue
        src = str(ed.get("source") or "").strip()
        dst = str(ed.get("target") or "").strip()
        rel = str(ed.get("relation") or "activates").strip().lower()
        if src not in node_ids or dst not in node_ids:
            errors.append(f"Edge {idx} references unknown node ({src!r} -> {dst!r})")
            continue
        if rel not in _VALID_RELATIONS:
            errors.append(f"Edge {idx} invalid relation {rel!r}; allowed: {sorted(_VALID_RELATIONS)}")
            continue
        elabel = str(ed.get("label") or "").strip()
        if elabel:
            canvas_strings.append(elabel)
        normalized_edges.append({
            "source": src,
            "target": dst,
            "relation": rel,
            "label": elabel,
            "claim_id": str(ed.get("claim_id") or "").strip(),
        })

    nom = check_publication_nomenclature(canvas_strings, profile=nomenclature_profile, file_name="schematic.svg")
    jargon = find_internal_jargon_hits(canvas_strings)
    if not nom.get("passed", True):
        for f in nom.get("findings") or []:
            if f.get("severity") in ("CRITICAL", "HIGH"):
                errors.append(f"Nomenclature ({f['rule_code']}): {f['detail']}")
    if jargon:
        errors.append(f"Internal jargon leaked in schematic: {jargon[0]['token']!r}")

    return {
        "schema_version": "danqing.mechanism_graph.v1.0",
        "passed": len(errors) == 0,
        "errors": errors,
        "title": title,
        "nodes": normalized_nodes,
        "edges": normalized_edges,
        "nomenclature_report": nom,
        "internal_jargon_hits": jargon,
    }


def _deterministic_vector_sprite_svg(entity_type: str, color: str, cx: float, cy: float, r: float = 11.0) -> str:
    """Emit crisp zero-text biological/computational vector glyph centered at (cx, cy) fitting inside radius r."""
    et = entity_type.lower()
    if "agent" in et or "robot" in et or "llm" in et or "copilot" in et:
        return robot_agent_node_svg(cx, cy, r=max(7.5, r * 0.72), accent=color)
    if "model" in et or "encoder" in et or "transformer" in et or "virtual" in et:
        return pixel_cell_badge_svg(cx, cy, r=max(8.5, r * 0.85), mode="cluster" if "transition" in et else "single")
    if "rna" in et or "transcript" in et or "isoform" in et:
        return rna_squiggle_svg(cx, cy, w=max(16.0, r * 1.65), color=color, sw=1.5)
    if "perturb" in et or "drug" in et or "stimul" in et:
        return perturbation_badge_svg(cx, cy, r=max(7.5, r * 0.78), stroke=color)
    if "tumor" in et or "cancer" in et or "stellate" in et or "fibroblast" in et or "activated" in et:
        return spiky_cell_svg(cx, cy, r=max(9.0, r * 0.85), variant=0, tint="coral")
    if "macrophage" in et or "monocyte" in et:
        return (
            f'<g class="sprite-glyph" data-kind="myeloid">'
            f'<path d="M {cx-r:.2f} {cy:.2f} C {cx-r:.2f} {cy-0.9*r:.2f}, {cx+0.8*r:.2f} {cy-r:.2f}, '
            f'{cx+r:.2f} {cy-0.1*r:.2f} C {cx+0.9*r:.2f} {cy+r:.2f}, {cx-0.8*r:.2f} {cy+0.9*r:.2f}, {cx-r:.2f} {cy:.2f} Z" '
            f'fill="{color}" fill-opacity="0.18" stroke="{color}" stroke-width="1.3"/>'
            f'<ellipse cx="{cx-0.15*r:.2f}" cy="{cy+0.05*r:.2f}" rx="{0.42*r:.2f}" ry="{0.32*r:.2f}" fill="{color}" fill-opacity="0.72"/>'
            f'</g>'
        )
    if "ligand" in et or "cytokine" in et or "signal" in et or "molecule" in et:
        pts = [
            (cx - 0.45 * r, cy - 0.25 * r),
            (cx + 0.40 * r, cy - 0.35 * r),
            (cx + 0.15 * r, cy + 0.42 * r),
        ]
        circles = "".join(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{0.26*r:.2f}" fill="{color}" fill-opacity="0.82"/>'
            for px, py in pts
        )
        return f'<g class="sprite-glyph" data-kind="signal">{circles}</g>'
    if "receptor" in et or "checkpoint" in et:
        return (
            f'<g class="sprite-glyph" data-kind="receptor">'
            f'<line x1="{cx:.2f}" y1="{cy+0.7*r:.2f}" x2="{cx:.2f}" y2="{cy-0.05*r:.2f}" stroke="{color}" stroke-width="1.6"/>'
            f'<line x1="{cx:.2f}" y1="{cy-0.05*r:.2f}" x2="{cx-0.55*r:.2f}" y2="{cy-0.65*r:.2f}" stroke="{color}" stroke-width="1.6"/>'
            f'<line x1="{cx:.2f}" y1="{cy-0.05*r:.2f}" x2="{cx+0.55*r:.2f}" y2="{cy-0.65*r:.2f}" stroke="{color}" stroke-width="1.6"/>'
            f'</g>'
        )
    # Default basal eukaryotic cell with eccentric nucleus (Cell Press 2026 style)
    return basal_cell_svg(cx, cy, r=max(8.5, r * 0.82), tint="blue")


def _clean_and_matte_sprite_png(raw_bytes: bytes, target_size: int = 256) -> bytes:
    """Estimate 4-px perimeter background color, smoothly feather alpha, tight-crop with 8% margin, resize."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgba = np.array(im.convert("RGBA"), dtype=np.float32)

    h, w, _ = rgba.shape
    pad = min(4, max(1, min(h, w) // 8))
    border_slices = [
        rgba[:pad, :, :3].reshape(-1, 3),
        rgba[max(0, h - pad):, :, :3].reshape(-1, 3),
        rgba[:, :pad, :3].reshape(-1, 3),
        rgba[:, max(0, w - pad):, :3].reshape(-1, 3),
    ]
    border_rgb = np.concatenate(border_slices, axis=0)
    bg_rgb = np.median(border_rgb, axis=0)

    rgb = rgba[:, :, :3]
    orig_alpha = rgba[:, :, 3]
    dist = np.linalg.norm(rgb - bg_rgb[None, None, :], axis=-1)

    new_alpha = orig_alpha.copy()
    new_alpha[dist <= 18.0] = 0.0
    feather_mask = (dist > 18.0) & (dist < 36.0)
    new_alpha[feather_mask] = np.round(orig_alpha[feather_mask] * ((dist[feather_mask] - 18.0) / 18.0))
    rgba[:, :, 3] = np.clip(new_alpha, 0.0, 255.0)

    fg_ys, fg_xs = np.where(rgba[:, :, 3] > 16.0)
    if len(fg_xs) > 0 and len(fg_ys) > 0:
        x0, x1 = int(fg_xs.min()), int(fg_xs.max()) + 1
        y0, y1 = int(fg_ys.min()), int(fg_ys.max()) + 1
        cropped = Image.fromarray(rgba[y0:y1, x0:x1].astype(np.uint8), mode="RGBA")
    else:
        cropped = Image.fromarray(rgba.astype(np.uint8), mode="RGBA")

    cw, ch = cropped.size
    side = max(32, int(math.ceil(max(cw, ch) / (1.0 - 2.0 * 0.08))))
    square = Image.new("RGBA", (side, side), (255, 255, 255, 0))
    square.paste(cropped, ((side - cw) // 2, (side - ch) // 2), cropped)
    out_im = square.resize((int(target_size), int(target_size)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    out_im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _verify_sprite_zero_text(
    png_bytes: bytes,
    *,
    transport: str = "off",
    model: str = "gemini-4-hydrogen",
    max_est_usd: float = 0.02,
    mock_verify_fn: Callable[[bytes], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify a generated sprite contains zero garbled text/letters/labels using Gemini 4 Vision."""
    if mock_verify_fn is not None:
        resp = dict(mock_verify_fn(png_bytes) or {})
        return {
            "status": str(resp.get("status") or "MOCK_OK"),
            "has_text": bool(resp.get("has_text", False)),
            "detected_text": str(resp.get("detected_text") or ""),
            "est_call_usd": float(resp.get("est_call_usd") or 0.0),
        }
    if transport == "off" or not _resolve_gemini_api_key():
        return {"status": "SKIPPED_OFF", "has_text": False, "detected_text": "", "est_call_usd": 0.0}

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tf.write(png_bytes)
        tmp_p = Path(tf.name)
    try:
        client = DualTransportVisionClient(
            transport=transport,
            model=model,
            max_calls=1,
            max_est_usd=max_est_usd,
        )
        prompt = (
            "Inspect this isolated biological sprite icon on transparent/white background. "
            "Does the image contain ANY text, letters, numbers, words, labels, or watermarks? "
            'Return STRICT JSON ONLY: {"has_text": <true/false>, "detected_text": "<string or empty>"}'
        )
        res = client.analyze_images([tmp_p], prompt, timeout_s=45.0, max_output_tokens=256)
        data = res.get("data") or {}
        return {
            "status": str(res.get("status") or "UNKNOWN"),
            "has_text": bool(data.get("has_text", False)),
            "detected_text": str(data.get("detected_text") or ""),
            "est_call_usd": float(res.get("est_call_usd") or 0.0),
        }
    finally:
        if tmp_p.is_file():
            tmp_p.unlink()


def _call_gemini_image_generation(
    prompt: str,
    *,
    api_key: str,
    models: list[str],
    timeout_s: float = 60.0,
    max_retries: int = 3,
) -> tuple[bytes | None, str, str, float]:
    """Call Gemini image generation endpoint with modality fallback & exponential backoff."""
    last_status = "ERROR_NO_IMAGE"
    for mdl in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
        for mod_list in (["TEXT", "IMAGE"], ["IMAGE"]):
            payload = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"responseModalities": mod_list},
            }
            encoded = json.dumps(payload).encode("utf-8")
            skip_mod = False
            for attempt in range(max_retries + 1):
                req = urllib.request.Request(
                    url,
                    data=encoded,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    usage = body.get("usageMetadata") or {}
                    in_tok = int(usage.get("promptTokenCount") or 0)
                    out_tok = int(usage.get("candidatesTokenCount") or 0)
                    est_usd = (in_tok / 1_000_000.0) * 0.50 + max(0.002, (out_tok / 1_000_000.0) * 3.00)
                    for cand in body.get("candidates") or []:
                        for pt in (cand.get("content") or {}).get("parts") or []:
                            inline = pt.get("inlineData") or pt.get("inline_data")
                            if isinstance(inline, dict) and inline.get("data"):
                                return base64.b64decode(inline["data"]), mdl, "OK", round(est_usd, 6)
                    last_status = "NO_INLINE_IMAGE_DATA"
                    break
                except urllib.error.HTTPError as exc:
                    err_txt = exc.read().decode("utf-8", errors="replace")[:250]
                    if exc.code == 400 and ("responseModalities" in err_txt or "modalit" in err_txt.lower()):
                        last_status = f"HTTP_ERROR_{exc.code}"
                        skip_mod = True
                        break
                    if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                        time.sleep(min(6.0, 1.5 * (2**attempt)))
                        continue
                    last_status = f"HTTP_ERROR_{exc.code}"
                    break
                except Exception as exc:
                    err_low = str(exc).lower()
                    is_trans = isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError, OSError)) or any(
                        t in err_low for t in ("eof", "timed out", "connection reset", "502", "503", "504")
                    )
                    if is_trans and attempt < max_retries:
                        time.sleep(min(6.0, 1.5 * (2**attempt)))
                        continue
                    last_status = f"ERROR:{type(exc).__name__}"
                    break
            if not skip_mod and last_status == "NO_INLINE_IMAGE_DATA":
                continue
    return None, models[0], last_status, 0.0


def generate_entity_sprite(
    entity_label: str,
    *,
    entity_type: str = "Cell",
    color: str = "#4E79A7",
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    model: str = "gemini-nano-banana-3",
    fallback_model: str = "gemini-3-pro-image",
    verify_model: str = "gemini-4-hydrogen",
    verify_zero_text: bool = True,
    transport: str = "off",
    max_est_usd: float = 0.08,
    mock_image_fn: Callable[[str, str], bytes] | None = None,
    mock_verify_fn: Callable[[bytes], dict[str, Any]] | None = None,
    timeout_s: float = 60.0,
    strict_no_glyph_fallback: bool = False,
) -> dict[str, Any]:
    """Generate a matted 256x256 zero-text RGBA biological sprite via Gemini Image API + vision check."""
    base_prompt = (
        f"Minimalist, clean flat-vector scientific biology icon of a {entity_label} ({entity_type}), "
        f"primary accent hex {color}, crisp clean edges, centered on a pure uniform solid white #FFFFFF background. "
        "STRICT RULES: ZERO text, ZERO letters, ZERO words, ZERO numbers, ZERO labels, ZERO captions, ZERO arrows, ZERO boxes."
    )
    slug = re.sub(r"[^A-Za-z0-9]+", "_", entity_label).strip("_").lower() or "entity"
    cache_key = hashlib.sha256(f"{entity_label}|{entity_type}|{color}|{model}".encode("utf-8")).hexdigest()[:12]

    raw_bytes: bytes | None = None
    source_kind = "deterministic_vector_glyph"
    status = "OK_VECTOR"
    total_usd = 0.0
    verified_zero_text = True
    cached = False

    if cache_dir is not None and mock_image_fn is None:
        cdir = Path(cache_dir).expanduser().resolve()
        c_png = cdir / f"{slug}_{cache_key}.png"
        c_meta = cdir / f"{slug}_{cache_key}.json"
        if c_png.is_file() and c_meta.is_file():
            try:
                meta = json.loads(c_meta.read_text(encoding="utf-8"))
                if meta.get("verified_zero_text"):
                    raw_bytes = c_png.read_bytes()
                    source_kind = str(meta.get("source_kind") or f"gemini_image:{model}")
                    status = "OK_CACHED"
                    cached = True
            except Exception:
                raw_bytes = None

    if raw_bytes is None and (mock_image_fn is not None or transport != "off"):
        models = [m for m in (model, fallback_model) if m]
        for gen_attempt in range(2):
            cur_prompt = base_prompt if gen_attempt == 0 else (
                base_prompt
                + " CRITICAL NEGATIVE CONSTRAINT: ABSOLUTELY NO ALPHANUMERIC CHARACTERS, NO GLYPHS, NO SYMBOLS, ICON SHAPE ONLY."
            )
            gen_bytes: bytes | None = None
            used_mdl = model
            gen_status = "OK"
            if mock_image_fn is not None:
                gen_bytes = mock_image_fn(entity_label, cur_prompt)
                source_kind = "mock_png_sprite"
            else:
                gcp_proj = _resolve_gcp_project()
                api_key = _resolve_gemini_api_key()
                if gcp_proj in _get_blocked_gcp_projects() and not api_key:
                    status = "SKIPPED_SUSPENDED_GCP"
                    break
                if not api_key:
                    status = "GEMINI_API_KEY_MISSING"
                    break
                if total_usd >= max_est_usd:
                    status = "CIRCUIT_BREAKER_MAX_USD"
                    break
                gen_bytes, used_mdl, gen_status, call_usd = _call_gemini_image_generation(
                    cur_prompt,
                    api_key=api_key,
                    models=models,
                    timeout_s=timeout_s,
                )
                total_usd += call_usd
                source_kind = f"gemini_image:{used_mdl}"

            if not gen_bytes:
                status = gen_status
                break

            matted_bytes = _clean_and_matte_sprite_png(gen_bytes, target_size=256)
            if verify_zero_text and (mock_verify_fn is not None or transport != "off"):
                ver = _verify_sprite_zero_text(
                    matted_bytes,
                    transport=transport if mock_verify_fn is None else "off",
                    model=verify_model,
                    max_est_usd=max(0.01, max_est_usd - total_usd),
                    mock_verify_fn=mock_verify_fn,
                )
                total_usd += float(ver.get("est_call_usd") or 0.0)
                if ver.get("has_text"):
                    verified_zero_text = False
                    status = f"REJECTED_TEXT_IN_SPRITE:{ver.get('detected_text', '')[:40]}"
                    continue
            verified_zero_text = True
            raw_bytes = matted_bytes
            status = "OK"
            break

        if raw_bytes is None:
            source_kind = "deterministic_vector_glyph"
            if status.startswith("REJECTED_TEXT_IN_SPRITE"):
                verified_zero_text = False

    if raw_bytes and cache_dir is not None and not cached and mock_image_fn is None:
        cdir = Path(cache_dir).expanduser().resolve()
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / f"{slug}_{cache_key}.png").write_bytes(raw_bytes)
        (cdir / f"{slug}_{cache_key}.json").write_text(
            json.dumps({
                "entity_label": entity_label,
                "entity_type": entity_type,
                "color": color,
                "source_kind": source_kind,
                "verified_zero_text": verified_zero_text,
                "est_call_usd": round(total_usd, 6),
            }, indent=2),
            encoding="utf-8",
        )

    png_path: str | None = None
    if raw_bytes and output_dir is not None:
        out_d = Path(output_dir).expanduser().resolve()
        out_d.mkdir(parents=True, exist_ok=True)
        out_p = out_d / f"{slug}_sprite.png"
        out_p.write_bytes(raw_bytes)
        png_path = str(out_p)

    degraded = source_kind == "deterministic_vector_glyph"
    if strict_no_glyph_fallback and degraded:
        raise RuntimeError(
            f"GLYPH_FALLBACK_BLOCKED_IN_STRICT_MODE: entity '{entity_label}' degraded to deterministic_vector_glyph (status={status})"
        )

    return {
        "entity_label": entity_label,
        "entity_type": entity_type,
        "source_kind": source_kind,
        "degraded_glyph": degraded,
        "status": status,
        "cached": cached,
        "verified_zero_text": verified_zero_text,
        "est_call_usd": round(total_usd, 6),
        "png_path": png_path,
        "png_base64": base64.b64encode(raw_bytes).decode("ascii") if raw_bytes else None,
        "vector_svg_fn": lambda cx, cy, r=11.0: _deterministic_vector_sprite_svg(entity_type, color, cx, cy, r),
    }


def auto_normalize_mechanism_graph(
    raw_graph: dict[str, Any],
    *,
    registry_path: str | Path | None = None,
    glossary: dict[str, str] | str | Path | None = None,
) -> dict[str, Any]:
    """Automatically de-codeify titles, node/edge labels, and enforce ENTITY_COLOR_REGISTRY hexes."""
    reg = load_entity_color_registry(registry_path)
    reg_entities = dict(reg.get("entities") or {})
    active_glossary = load_label_glossary(glossary)
    stage_re = re.compile(
        r"^(?:Stage\s+\d+[A-Za-z]?(?:\s+Controls?)?:|Bio-\d+:|Control\s+[A-Z]:|Track\s+[A-Za-z0-9]+:|Step\s+[A-Za-z]\d+:)\s*",
        re.IGNORECASE,
    )

    def _clean_txt(val: Any, *, title_case: bool = False) -> str:
        s = stage_re.sub("", str(val or "").strip())
        for tok in re.findall(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b", s):
            s = s.replace(tok, _humanize_identifier(tok, active_glossary))
        s = s.replace("->", "→").replace(">=", "≥").replace("<=", "≤")
        if title_case and s:
            words = []
            for w in s.split():
                if any(c.isupper() for c in w) or len(w) <= 2:
                    words.append(w)
                else:
                    words.append(w[0].upper() + w[1:])
            s = " ".join(words)
        return s.strip()

    norm_nodes: list[dict[str, Any]] = []
    for nd in raw_graph.get("nodes") or []:
        if not isinstance(nd, dict):
            continue
        lbl = _clean_txt(nd.get("label"))
        etype = str(nd.get("entity_type") or "Cell").strip()
        comp = _clean_txt(nd.get("compartment") or nd.get("layer") or "Microenvironment")
        canonical_hex = _pick_entity_color(lbl, etype, reg_entities)
        norm_nodes.append({
            **nd,
            "label": lbl,
            "entity_type": etype,
            "compartment": comp,
            "color": canonical_hex,
        })

    norm_edges: list[dict[str, Any]] = []
    for ed in raw_graph.get("edges") or []:
        if not isinstance(ed, dict):
            continue
        norm_edges.append({
            **ed,
            "label": _clean_txt(ed.get("label")),
        })

    return {
        **raw_graph,
        "title": _clean_txt(raw_graph.get("title"), title_case=True),
        "nodes": norm_nodes,
        "edges": norm_edges,
    }


def render_mechanism_schematic_svg(
    graph_spec: dict[str, Any],
    output_svg_path: str | Path,
    *,
    width_in: float = 7.2,
    height_in: float | None = None,
    font_pt: float = 7.5,
    registry_path: str | Path | None = None,
    sprites: dict[str, dict[str, Any]] | None = None,
    nomenclature_profile: str = "P3_JOURNAL_PRINT_FIG",
) -> dict[str, Any]:
    """Compose an editable vector mechanism schematic SVG with zero-collision geometry and audit it."""
    validated = validate_mechanism_graph(
        graph_spec,
        registry_path=registry_path,
        nomenclature_profile=nomenclature_profile,
    )
    if not validated["passed"]:
        return {
            "schema_version": "danqing.schematic_render.v1.0",
            "strict_passed": False,
            "validation": validated,
            "svg_manifest": None,
        }

    nodes = validated["nodes"]
    edges = validated["edges"]
    tiers = sorted({nd["tier"] for nd in nodes}) or [0]
    by_tier: dict[int, list[dict[str, Any]]] = {t: [] for t in tiers}
    for nd in nodes:
        by_tier[nd["tier"]].append(nd)

    max_rows = max((len(v) for v in by_tier.values()), default=1)
    node_tier_by_id = {nd["id"]: nd["tier"] for nd in nodes}
    has_skip_edges = any(
        abs(node_tier_by_id.get(ed["target"], 0) - node_tier_by_id.get(ed["source"], 0)) > 1
        for ed in edges
    )
    w_pt = float(width_in) * 72.0
    pad_x = 20.0
    top_title_h = 36.0 if validated["title"] else 14.0
    bottom_pad = 54.0 if has_skip_edges else 20.0
    if height_in is None:
        h_pt = max(210.0, 74.0 + max_rows * 86.0 + (36.0 if has_skip_edges else 0.0))
        height_in = h_pt / 72.0
    else:
        h_pt = float(height_in) * 72.0
    usable_h = h_pt - top_title_h - bottom_pad

    n_tiers = len(tiers)
    card_h = 66.0

    # Compute per-node horizontal box width with generous breathing room, then expand canvas if multi-tier labels require wider gutters
    node_want_w: dict[str, float] = {}
    col_w: dict[int, float] = {}
    for t_val in tiers:
        max_w_t = 122.0
        for nd in by_tier[t_val]:
            want_w = max(122.0, len(nd["label"]) * 7.2 + 30.0)
            node_want_w[nd["id"]] = want_w
            if want_w > max_w_t:
                max_w_t = want_w
        col_w[t_val] = max_w_t

    max_edge_lbl_w = max((len(ed["label"]) * 0.56 * font_pt + 18.0 for ed in edges if ed.get("label")), default=52.0)
    min_gutter = max(56.0, max_edge_lbl_w) if n_tiers > 1 else 0.0
    required_w_pt = 2.0 * pad_x + sum(col_w.values()) + min_gutter * max(0, n_tiers - 1)
    if required_w_pt > w_pt:
        w_pt = required_w_pt
        width_in = w_pt / 72.0
    usable_w = w_pt - 2.0 * pad_x

    if n_tiers > 1:
        gutter = max(min_gutter, (usable_w - sum(col_w.values())) / float(n_tiers - 1))
    else:
        col_w[tiers[0]] = min(col_w[tiers[0]], usable_w)
        gutter = 0.0

    # Place nodes inside variable-width tier columns
    pos_map: dict[str, dict[str, float]] = {}
    compartments_by_tier: dict[int, str] = {}
    tier_cx: dict[int, float] = {}
    cursor_x = pad_x if n_tiers > 1 else pad_x + 0.5 * max(0.0, usable_w - col_w[tiers[0]])
    for t_val in tiers:
        col_nodes = by_tier[t_val]
        cw_t = col_w[t_val]
        cx_col = cursor_x + 0.5 * cw_t
        tier_cx[t_val] = cx_col
        compartments_by_tier[t_val] = col_nodes[0]["compartment"]
        for r_idx, nd in enumerate(col_nodes):
            cy_row = top_title_h + 18.0 + (r_idx + 0.5) * (usable_h - 18.0) / max(1, len(col_nodes))
            eff_cw = min(node_want_w[nd["id"]], cw_t)
            x0 = cx_col - 0.5 * eff_cw
            y0 = cy_row - 0.5 * card_h
            pos_map[nd["id"]] = {
                "cx": cx_col,
                "cy": cy_row,
                "x0": x0,
                "y0": y0,
                "x1": x0 + eff_cw,
                "y1": y0 + card_h,
                "w": eff_cw,
                "h": card_h,
            }
        cursor_x += cw_t + gutter

    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_pt:.2f}pt" height="{h_pt:.2f}pt" viewBox="0 0 {w_pt:.2f} {h_pt:.2f}">',
        '<defs>'
        '<marker id="arrow-act" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        '<path d="M 0 1 L 9 5 L 0 9 z" fill="#1F2937"/>'
        '</marker>'
        '<marker id="arrow-hyp" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        '<path d="M 0 1 L 9 5 L 0 9 z" fill="#64748B"/>'
        '</marker>'
        '<marker id="arrow-inh" viewBox="0 0 8 10" refX="7" refY="5" markerWidth="6" markerHeight="8" orient="auto">'
        '<line x1="7" y1="1" x2="7" y2="9" stroke="#C85A53" stroke-width="2.2"/>'
        '</marker>'
        '</defs>',
        f'<rect x="0" y="0" width="{w_pt:.2f}" height="{h_pt:.2f}" fill="#FFFFFF"/>',
    ]

    if validated["title"]:
        svg_parts.append(
            f'<text x="{w_pt/2:.2f}" y="20.0" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{font_pt + 2.5:.1f}pt" font-weight="bold" fill="#000000" text-anchor="middle">'
            f'{html.escape(validated["title"])}</text>'
        )

    # Tier / Compartment header captions strictly above node cards
    for t_val in tiers:
        cx_col = tier_cx[t_val]
        comp_lbl = compartments_by_tier[t_val]
        svg_parts.append(
            f'<text x="{cx_col:.2f}" y="{top_title_h + 10.0:.2f}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{font_pt:.1f}pt" font-weight="bold" fill="#475569" text-anchor="middle">'
            f'{html.escape(comp_lbl)}</text>'
        )

    # Render nodes (upper sprite icon + lower text label cleanly enclosed inside border rect)
    for nd in nodes:
        p = pos_map[nd["id"]]
        col = nd["color"]
        svg_parts.append(
            f'<rect x="{p["x0"]:.2f}" y="{p["y0"]:.2f}" width="{p["w"]:.2f}" height="{p["h"]:.2f}" '
            f'rx="6" fill="#FFFFFF" stroke="{col}" stroke-width="1.35"/>'
        )
        # Upper sprite center at y0 + 20 (completely clear of lower label baseline at y0 + 52)
        sp_cx = p["cx"]
        sp_cy = p["y0"] + 20.0
        sp_info = (sprites or {}).get(nd["id"]) or (sprites or {}).get(nd["label"])
        if sp_info and sp_info.get("png_base64"):
            svg_parts.append(
                f'<image x="{sp_cx-15:.2f}" y="{sp_cy-15:.2f}" width="30" height="30" '
                f'href="data:image/png;base64,{sp_info["png_base64"]}"/>'
            )
        else:
            svg_parts.append(_deterministic_vector_sprite_svg(nd["entity_type"], col, sp_cx, sp_cy, r=10.5))

        lbl_y = p["y0"] + 52.0
        svg_parts.append(
            f'<text x="{p["cx"]:.2f}" y="{lbl_y:.2f}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{font_pt:.1f}pt" font-weight="normal" fill="#000000" text-anchor="middle">'
            f'{html.escape(nd["label"])}</text>'
        )

    # Render causal edges: adjacent-tier straight gutter edges vs lower-arc routing for tier-skipping edges
    skip_idx = 0
    max_card_y1 = max((p["y1"] for p in pos_map.values()), default=h_pt - bottom_pad)
    for e_idx, ed in enumerate(edges):
        sp = pos_map[ed["source"]]
        dp = pos_map[ed["target"]]
        s_tier = node_tier_by_id.get(ed["source"], 0)
        d_tier = node_tier_by_id.get(ed["target"], 0)
        rel = ed["relation"]
        stroke = "#C85A53" if rel == "inhibits" else ("#64748B" if rel == "hypothesis" else "#1F2937")
        dash = ' stroke-dasharray="4,3"' if rel == "hypothesis" else ""
        marker = "url(#arrow-inh)" if rel == "inhibits" else ("url(#arrow-hyp)" if rel == "hypothesis" else "url(#arrow-act)")

        if abs(d_tier - s_tier) > 1:
            # Route cleanly beneath all node boxes so intermediate tiers are never crossed
            arc_y = max_card_y1 + 24.0 + skip_idx * 18.0
            skip_idx += 1
            sx, sy = sp["cx"], sp["y1"] + 2.0
            dx, dy = dp["cx"], dp["y1"] + 3.0
            mx = 0.5 * (sx + dx)
            svg_parts.append(
                f'<path d="M {sx:.2f} {sy:.2f} C {sx:.2f} {arc_y:.2f}, {dx:.2f} {arc_y:.2f}, {dx:.2f} {dy:.2f}" '
                f'fill="none" stroke="{stroke}" stroke-width="1.35"{dash} marker-end="{marker}"/>'
            )
            if ed["label"]:
                svg_parts.append(
                    f'<text x="{mx:.2f}" y="{arc_y + 11.0:.2f}" font-family="Arial, Helvetica, sans-serif" '
                    f'font-size="{font_pt:.1f}pt" fill="{stroke}" text-anchor="middle">'
                    f'{html.escape(ed["label"])}</text>'
                )
            continue

        if sp["cx"] < dp["cx"] - 5.0:
            sx, sy = sp["x1"] + 2.0, sp["cy"]
            dx, dy = dp["x0"] - 3.0, dp["cy"]
        elif sp["cx"] > dp["cx"] + 5.0:
            sx, sy = sp["x0"] - 2.0, sp["cy"]
            dx, dy = dp["x1"] + 3.0, dp["cy"]
        else:
            # Same tier vertical arrow on the right edge
            sx, sy = sp["x1"] - 12.0, sp["y1"] + 2.0 if sp["cy"] < dp["cy"] else sp["y0"] - 2.0
            dx, dy = dp["x1"] - 12.0, dp["y0"] - 3.0 if sp["cy"] < dp["cy"] else dp["y1"] + 3.0

        mx = 0.5 * (sx + dx)
        my = 0.5 * (sy + dy)
        svg_parts.append(
            f'<path d="M {sx:.2f} {sy:.2f} C {mx:.2f} {sy:.2f}, {mx:.2f} {dy:.2f}, {dx:.2f} {dy:.2f}" '
            f'fill="none" stroke="{stroke}" stroke-width="1.35"{dash} marker-end="{marker}"/>'
        )
        if ed["label"]:
            # Offset edge label safely clear of arrow path
            ly = my - 10.5 if (e_idx % 2 == 0) else my + 15.0
            svg_parts.append(
                f'<text x="{mx:.2f}" y="{ly:.2f}" font-family="Arial, Helvetica, sans-serif" '
                f'font-size="{font_pt:.1f}pt" fill="{stroke}" text-anchor="middle">'
                f'{html.escape(ed["label"])}</text>'
            )

    svg_parts.append("</svg>")
    out_p = Path(output_svg_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(svg_parts), encoding="utf-8")

    manifest = inspect_svg_canvas(
        out_p,
        target_width_in=width_in,
        min_eff_pt=min(7.0, font_pt),
        nomenclature_profile=nomenclature_profile,
    )
    return {
        "schema_version": "danqing.schematic_render.v1.0",
        "svg_path": str(out_p),
        "strict_passed": bool(manifest.get("strict_passed")),
        "validation": validated,
        "svg_manifest": manifest,
    }
