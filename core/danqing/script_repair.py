"""Figure Encoding Planner & Multi-Round Script Repair Loop (`danqing.script_repair`).

Combines:
1. `plan_figure_encoding()`: reads a verified Gewu `evidence_bundle.json`, queries
   `VISUAL_INSIGHT_CATALOG` (`VP_01–VP_18`), locks entity colors from
   `ENTITY_COLOR_REGISTRY.json`, and emits a claim-bound multi-panel encoding plan.
2. `repair_plot_script_loop()`: executes real R (`ggplot2`) or Python (`matplotlib`)
   plotting scripts, audits `.svg` DOM / companion `.pdf` text-bboxes + `.png` raster
   geometry (+ optional comparative VLM with Gemini 4), applies deterministic
   de-codeification, typography-floor, color-alignment, and collision-lifting fixes
   plus optional structured LLM patches over up to `max_rounds=3` iterations until
   `strict_passed=True`.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

from .svg_canvas_forensics import inspect_svg_canvas
from .visual_hygiene import check_publication_nomenclature, load_label_glossary
from .visual_kb import (
    load_entity_color_registry,
    query_visual_insights,
)
from .vlm_forensics import (
    DualTransportVisionClient,
    _extract_json_block,
    _get_blocked_gcp_projects,
    _resolve_gcp_project,
    _resolve_gemini_api_key,
    audit_png_pixel_geometry,
    audit_vlm_comparative,
)

_QUOTED_STR_RE = re.compile(r'("([^"\\]|\\.)*"|\'([^\'\\]|\\.)*\')')
_STAGE_PREFIX_RE = re.compile(
    r"(?:Stage\s+\d+[A-Za-z]?(?:\s+Controls?)?:|Bio-\d+:|Control\s+[A-Z]:|Track\s+[A-Za-z0-9]+:|Step\s+[A-Za-z]\d+:)\s*",
    re.IGNORECASE,
)
_ASCII_RAW_P_RE = re.compile(r"\b(?:p_adj|padj)\s*=\s*([-+]?\d*\.?\d+)\**", re.IGNORECASE)
_R_RAW_P_VAL_RE = re.compile(r"\b(?:p_val|pval)\s*=\s*([-+]?\d*\.?\d+)\**", re.IGNORECASE)


def _resolve_rscript_bin() -> str | None:
    found = shutil.which("Rscript")
    if found:
        return found
    local_r = Path.home() / ".local" / "bin" / "Rscript"
    if local_r.is_file():
        return str(local_r)
    return None


def _call_gemini_text_json(
    prompt: str,
    *,
    model: str = "gemini-4-carbon",
    max_est_usd: float = 0.05,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    """Call Gemini API text endpoint safely, respecting suspended GCP & budget guards."""
    gcp_proj = _resolve_gcp_project()
    api_key = _resolve_gemini_api_key()
    if gcp_proj in _get_blocked_gcp_projects() and not api_key:
        return {"status": "NO_ACTIVE_TRANSPORT", "est_call_usd": 0.0, "data": {}}
    if not api_key:
        return {"status": "GEMINI_API_KEY_MISSING", "est_call_usd": 0.0, "data": {}}

    client = DualTransportVisionClient(
        transport="gemini_api",
        model=model,
        max_calls=1,
        max_est_usd=max_est_usd,
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 1200,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        cost = client._estimate_call_cost(body.get("usageMetadata") or {})
        cands = body.get("candidates") or []
        txt = ""
        if cands:
            parts = (cands[0].get("content") or {}).get("parts") or []
            txt = "\n".join(str(p.get("text") or "") for p in parts)
        return {"status": "OK", "est_call_usd": round(cost, 6), "data": _extract_json_block(txt)}
    except urllib.error.HTTPError as exc:
        return {
            "status": f"HTTP_ERROR_{exc.code}",
            "est_call_usd": 0.0,
            "detail": exc.read().decode("utf-8", errors="replace")[:250],
            "data": {},
        }
    except Exception as exc:
        return {"status": "TRANSPORT_ERROR", "est_call_usd": 0.0, "detail": f"{exc}", "data": {}}


def plan_figure_encoding(
    evidence_bundle_path: str | Path | dict[str, Any],
    *,
    modality_hint: str = "",
    target_profile: str = "P3_JOURNAL_PRINT_FIG",
    transport: str = "off",
    model: str = "gemini-4-carbon",
    max_est_usd: float = 0.05,
    registry_path: str | Path | None = None,
    mock_llm_fn: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate a deterministic, claim-bound multi-panel encoding plan from a Gewu `evidence_bundle.json`."""
    if isinstance(evidence_bundle_path, dict):
        bundle = dict(evidence_bundle_path)
        src_name = str(bundle.get("bundle_id") or "<memory_bundle>")
    else:
        bp = Path(evidence_bundle_path).expanduser().resolve()
        bundle = json.loads(bp.read_text(encoding="utf-8"))
        src_name = bp.name

    claims = list(bundle.get("claims") or [])
    n_units = bundle.get("n_units") or bundle.get("sample_size") or bundle.get("experimental_units")
    if isinstance(n_units, dict):
        n_units_val = int(max([v for v in n_units.values() if isinstance(v, (int, float))] or [0]))
    elif isinstance(n_units, (int, float)):
        n_units_val = int(n_units)
    else:
        n_units_val = 0

    unit_of_inf = str(bundle.get("unit_of_inference") or "biological_replicate").strip()
    null_findings = [
        c for c in claims
        if isinstance(c, dict) and (c.get("mandatory_disclosure") or str(c.get("direction", "")).lower() in ("null", "ns", "non_significant"))
    ]
    null_findings.extend(list(bundle.get("mandatory_disclosures") or []))

    # Collect entities & query keywords
    entities_mentioned: set[str] = set()
    query_terms: list[str] = [modality_hint] if modality_hint else []
    claim_bindings: list[dict[str, Any]] = []
    for idx, c in enumerate(claims, start=1):
        if not isinstance(c, dict):
            continue
        cid = str(c.get("claim_id") or f"CLM_{idx:03d}")
        stmt = str(c.get("statement") or c.get("summary") or c.get("description") or "").strip()
        query_terms.append(stmt)
        for ent in c.get("entities") or []:
            entities_mentioned.add(str(ent))
        claim_bindings.append({
            "panel_id": f"Panel_{chr(ord('A') + min(idx - 1, 25))}",
            "claim_id": cid,
            "claim_placeholder": f"{{{{CLAIM:{cid}}}}}",
            "unit_of_inference": str(c.get("unit_of_inference") or unit_of_inf),
            "is_null_or_descriptive": bool(
                c.get("mandatory_disclosure") or str(c.get("direction", "")).lower() in ("null", "ns", "descriptive")
            ),
        })

    if n_units_val and n_units_val <= 50:
        query_terms.extend(["paired", "slope", "raincloud", "small N<=50", "before_after"])
    query_str = " ".join(t for t in query_terms if t).strip() or "multi_panel scientific comparison"
    matched_cards = query_visual_insights(query_str, limit=4)
    selected_ids = [c["problem_id"] for c in matched_cards]
    if n_units_val and n_units_val <= 50 and "VP_12_PAIRED_SLOPE_RAINCLOUD" not in selected_ids:
        vp12 = query_visual_insights("VP_12_PAIRED_SLOPE_RAINCLOUD paired_slope_or_dot_with_points", limit=1)
        if vp12:
            matched_cards = vp12 + matched_cards[:3]
            selected_ids = [c["problem_id"] for c in matched_cards]

    reg = load_entity_color_registry(registry_path)
    reg_entities = dict(reg.get("entities") or {})
    entity_colors: dict[str, str] = {}
    corpus_text = json.dumps(bundle, ensure_ascii=False)
    for ent_name, hex_c in reg_entities.items():
        if ent_name in entities_mentioned or ent_name in corpus_text:
            entity_colors[ent_name] = hex_c
    if not entity_colors:
        for fallback_k in ("Responder", "Non-Responder", "Control", "Treatment"):
            if fallback_k in reg_entities:
                entity_colors[fallback_k] = reg_entities[fallback_k]

    panel_blueprint: list[dict[str, Any]] = []
    for idx, cb in enumerate(claim_bindings):
        card = matched_cards[idx % len(matched_cards)] if matched_cards else {}
        panel_blueprint.append({
            "panel_id": cb["panel_id"],
            "claim_id": cb["claim_id"],
            "claim_placeholder": cb["claim_placeholder"],
            "recommended_pattern_id": card.get("problem_id", "VP_12_PAIRED_SLOPE_RAINCLOUD"),
            "recommended_chart": card.get("recommended_visual_insight", "paired_slope_or_dot_with_points"),
            "linked_gate": card.get("linked_gate", ""),
            "honest_null_badge": cb["is_null_or_descriptive"],
        })

    est_usd = 0.0
    llm_refinement: dict[str, Any] = {}
    llm_status = "DETERMINISTIC_ONLY"
    prompt = (
        f"Given profile {target_profile}, N={n_units_val or 'unknown'} ({unit_of_inf}), modality='{modality_hint}', "
        f"and matched patterns {selected_ids}, suggest concise grid layout (nrow x ncol) and direct-labeling notes in JSON."
    )
    if mock_llm_fn is not None:
        resp = mock_llm_fn(bundle, prompt)
        llm_status = str(resp.get("status") or "MOCK_OK")
        llm_refinement = dict(resp.get("data") or {})
        est_usd = float(resp.get("est_call_usd") or 0.0)
    elif transport != "off":
        resp = _call_gemini_text_json(prompt, model=model, max_est_usd=max_est_usd)
        llm_status = str(resp.get("status") or "UNKNOWN")
        llm_refinement = dict(resp.get("data") or {})
        est_usd = float(resp.get("est_call_usd") or 0.0)

    return {
        "schema_version": "danqing.figure_plan.v1.0",
        "source_bundle": src_name,
        "target_profile": target_profile,
        "n_units": n_units_val,
        "unit_of_inference": unit_of_inf,
        "small_n_individual_points_required": bool(n_units_val and n_units_val <= 50),
        "selected_patterns": selected_ids,
        "pattern_details": [
            {
                "problem_id": c["problem_id"],
                "recommended_visual_insight": c.get("recommended_visual_insight", ""),
                "linked_gate": c.get("linked_gate", ""),
            }
            for c in matched_cards
        ],
        "panel_blueprint": panel_blueprint,
        "claim_bindings": claim_bindings,
        "entity_colors": entity_colors,
        "honest_null_annotations": [str(nf) for nf in null_findings[:12]],
        "llm_status": llm_status,
        "llm_refinement": llm_refinement,
        "est_usd": round(est_usd, 6),
    }


def _de_codeify_quoted_literal(inner: str, glossary: dict[str, str]) -> str:
    # Skip paths or URLs
    if "/" in inner or inner.endswith((".R", ".py", ".svg", ".pdf", ".png", ".json", ".csv", ".tsv")):
        return inner
    out = _STAGE_PREFIX_RE.sub("", inner)
    for k, v in sorted(glossary.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(k)}\b", out):
            out = re.sub(rf"\b{re.escape(k)}\b", v, out)
    # Any remaining raw multi-token snake_case inside label string -> spaced words
    for m in list(re.finditer(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b", out)):
        tok = m.group(0)
        if tok not in glossary:
            out = out.replace(tok, re.sub(r"_+", " ", tok).strip())
    out = _ASCII_RAW_P_RE.sub(r"Padj = \1", out)
    out = _R_RAW_P_VAL_RE.sub(r"P = \1", out)
    out = re.sub(r"\bp\s*<\s*(0\.\d+)\*+", r"P < \1", out, flags=re.IGNORECASE)
    out = out.replace("->", "→").replace(">=", "≥").replace("<=", "≤")
    return out.strip()


def _rewrite_string_literals_in_script(code: str, glossary: dict[str, str], language: str) -> str:
    """Apply visual de-codeification ONLY inside quoted string literals of a plot script."""
    lines = code.splitlines(keepends=True)
    rebuilt: list[str] = []
    skip_line_tokens = ("source(", "read.csv(", "read_csv(", "read.delim(", "ggsave", "savefig", "open(", "Path(", "import ")
    for ln in lines:
        if any(sk in ln for sk in skip_line_tokens):
            rebuilt.append(ln)
            continue

        def _repl(m: re.Match[str]) -> str:
            raw = m.group(0)
            quote = raw[0]
            body = raw[1:-1]
            # Do not touch R/Python aes or dict/df column keys right before `=` or `data.frame(` column args
            new_body = _de_codeify_quoted_literal(body, glossary)
            return f"{quote}{new_body}{quote}"

        rebuilt.append(_QUOTED_STR_RE.sub(_repl, ln))
    return "".join(rebuilt)


def _align_entity_colors_in_script(code: str, registry: dict[str, Any]) -> str:
    entities = dict(registry.get("entities") or {})
    # Replace non-canonical manual hex palettes when entity names appear on the same line or neighboring dict/vector
    updated = code
    for ent_name, canonical_hex in entities.items():
        # Match '"Responder" = "#1B9E77"' or "'Responder': '#1B9E77'" or 'Responder = "#1B9E77"'
        pat = re.compile(
            rf"""(["']?{re.escape(ent_name)}["']?\s*(?:=|:)\s*["'])(#[0-9A-Fa-f]{{6}})(["'])"""
        )
        updated = pat.sub(rf"\g<1>{canonical_hex}\g<3>", updated)
    return updated


def _extract_colliding_texts(svg_manifest: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    for col in (svg_manifest.get("collision_report") or {}).get("collisions") or []:
        detail = str(col.get("detail") or "")
        for m in re.finditer(r"['\"]([^'\"]+)['\"]", detail):
            texts.append(m.group(1))
    return texts


def _repair_r_script_deterministically(
    code: str,
    svg_manifest: dict[str, Any],
    glossary: dict[str, str],
    registry: dict[str, Any],
) -> str:
    out = _rewrite_string_literals_in_script(code, glossary, "r")
    out = _align_entity_colors_in_script(out, registry)

    # Bump undersized theme_danqing_journal / theme_* base_size < 7.5
    out = re.sub(
        r"(base_size\s*=\s*)([0-6](?:\.\d+)?)\b",
        lambda m: f"{m.group(1)}7.8",
        out,
    )
    # Bump tiny geom_text / annotate size < 2.6 (~7.4 pt in ggplot2 where mm*72/25.4 ~ 2.84*size)
    out = re.sub(
        r"""(\b(?:annotate|geom_text|geom_text_repel)\([^)]*?\bsize\s*=\s*)([0-1](?:\.\d+)?|2\.[0-5])\b""",
        lambda m: f"{m.group(1)}2.85",
        out,
    )

    collisions = (svg_manifest.get("collision_report") or {}).get("collisions") or []
    if collisions:
        # 1. Lift numeric y positions in colliding annotate("text", ...) calls upward above data boxes
        lines = out.splitlines(keepends=True)
        # Collect numeric data values inside c(...) to estimate top y headroom
        c_nums: list[float] = []
        for m_c in re.finditer(r"\bc\(([-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)+)\)", out):
            for num_s in m_c.group(1).split(","):
                try:
                    c_nums.append(float(num_s.strip()))
                except ValueError:
                    pass
        data_max = max(c_nums) if c_nums else None

        new_lines: list[str] = []
        for ln in lines:
            if "annotate(" in ln and '"text"' in ln.replace("'", '"'):
                # Lift y = <num> into headroom cleanly above data_max (or +45% if data_max unavailable)
                def _lift_y(m_y: re.Match[str]) -> str:
                    old_y = float(m_y.group(2))
                    if data_max is not None and data_max > old_y:
                        target_y = round(data_max * 1.12, 2)
                    else:
                        target_y = round(old_y * 1.35 + 2.0, 2)
                    return f"{m_y.group(1)}{target_y}"

                ln = re.sub(r"(\by\s*=\s*)([-+]?\d+(?:\.\d+)?)", _lift_y, ln)
            new_lines.append(ln)
        out = "".join(new_lines)

        # 2. Inject generous y headroom expansion & clip="off" right before ggsave_danqing / ggsave
        extra_layers: list[str] = []
        if "scale_y_continuous" not in out:
            extra_layers.append("ggplot2::scale_y_continuous(expand = ggplot2::expansion(mult = c(0.06, 0.24)))")
        if "coord_cartesian" not in out:
            extra_layers.append('ggplot2::coord_cartesian(clip = "off")')
        if extra_layers:
            layer_str = " +\n  ".join(extra_layers)
            out = re.sub(
                r"(ggsave(?:_danqing)?\s*\(\s*([A-Za-z0-9_.]+))",
                rf"\2 <- \2 +\n  {layer_str}\n\1",
                out,
                count=1,
            )

        # 3. Ensure legend aesthetics have humanized labels (e.g. fill = "Cohort Arm" instead of raw "arm")
        if "fill = arm" in out and "fill =" not in re.search(r"labs\([^)]*\)", out or "").group(0) if re.search(r"labs\([^)]*\)", out) else False:
            out = re.sub(
                r"(ggsave(?:_danqing)?\s*\(\s*([A-Za-z0-9_.]+))",
                r'\2 <- \2 + ggplot2::labs(fill = "Cohort Arm")\n\1',
                out,
                count=1,
            )

        # 4. Widen margins if clipping detected
        if any(c.get("rule") == "SVG_BORDER_CLIPPING" for c in collisions) and "plot.margin" not in out:
            out = re.sub(
                r"(ggsave(?:_danqing)?\s*\(\s*([A-Za-z0-9_.]+))",
                r'\2 <- \2 + ggplot2::theme(plot.margin = ggplot2::margin(10, 14, 10, 10, unit = "pt"))\n\1',
                out,
                count=1,
            )
    return out


def _repair_python_script_deterministically(
    code: str,
    svg_manifest: dict[str, Any],
    glossary: dict[str, str],
    registry: dict[str, Any],
) -> str:
    out = _rewrite_string_literals_in_script(code, glossary, "python")
    out = _align_entity_colors_in_script(out, registry)

    # Ensure svg.fonttype = 'none' so SVG carries real text elements
    if "svg.fonttype" not in out and "matplotlib" in out:
        out = re.sub(
            r"(import matplotlib\.pyplot as plt[^\n]*\n)",
            r"\1plt.rcParams['svg.fonttype'] = 'none'\n",
            out,
            count=1,
        )

    # Bump ant-sized fontsize=<7.5 up to 8.0
    out = re.sub(
        r"(\bfontsize\s*=\s*)([0-6](?:\.\d+)?|7\.[0-4]\d*)\b",
        lambda m: f"{m.group(1)}8.0",
        out,
    )

    collisions = (svg_manifest.get("collision_report") or {}).get("collisions") or []
    if collisions:
        has_geom_or_tt = any(c.get("rule") in ("SVG_TEXT_GEOMETRY_COLLISION", "SVG_TEXT_TEXT_COLLISION") for c in collisions)
        has_clip = any(c.get("rule") == "SVG_BORDER_CLIPPING" for c in collisions)
        has_spine = any("spine" in str(c.get("detail") or "").lower() for c in collisions)

        # Estimate numeric data x, y bounds cleanly from list literals & simple linspace/range
        x_candidates: list[float] = []
        y_candidates: list[float] = []
        for ln_raw in out.splitlines():
            m_sc = re.search(r"\b(?:scatter|plot|bar|barh)\s*\(\s*\[([^\]]+)\]\s*,\s*([A-Za-z0-9_.\[\],:\s-]+)", ln_raw)
            if m_sc:
                for ns in m_sc.group(1).split(","):
                    try:
                        x_candidates.append(float(ns.strip()))
                    except ValueError:
                        pass
            m_assign = re.match(r"^\s*(vals|y|ys|scores)\s*=\s*\[([^\]]+)\]", ln_raw)
            if m_assign:
                for ns in m_assign.group(2).split(","):
                    try:
                        y_candidates.append(float(ns.strip()))
                    except ValueError:
                        pass
        if not y_candidates:
            for m_l in re.finditer(r"\[([-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)+)\]", out):
                for ns in m_l.group(1).split(","):
                    try:
                        y_candidates.append(float(ns.strip()))
                    except ValueError:
                        pass

        data_y_max = max(y_candidates) if y_candidates else None
        data_y_min = min(y_candidates) if y_candidates else 0.0
        x_mid = round(0.5 * (min(x_candidates) + max(x_candidates)), 3) if x_candidates else None

        repaired_lines: list[str] = []
        text_lift_idx = 0
        lifted_top_y: float | None = None
        for ln in out.splitlines(keepends=True):
            m_txt = re.search(
                r"(\b(ax\w*|plt)\.text\s*\(\s*)([-+]?\d+(?:\.\d+)?)(\s*,\s*)([-+]?\d+(?:\.\d+)?)(\s*,)",
                ln,
            )
            if m_txt:
                old_x = float(m_txt.group(3))
                old_y = float(m_txt.group(5))
                new_x, new_y = old_x, old_y
                if has_geom_or_tt or has_clip:
                    base_top = data_y_max if (data_y_max is not None and data_y_max > old_y) else old_y
                    y_span = max(0.5, abs((data_y_max or base_top) - data_y_min))
                    # Only lift once if not already safely above data_y_max
                    if data_y_max is None or old_y <= data_y_max + 0.05 * y_span:
                        new_y = round(base_top + y_span * (0.22 + 0.18 * text_lift_idx), 3)
                    text_lift_idx += 1
                    lifted_top_y = max(lifted_top_y or new_y, new_y)
                if (has_spine or has_clip) and x_mid is not None:
                    new_x = x_mid
                ln = ln[:m_txt.start(3)] + str(new_x) + m_txt.group(4) + str(new_y) + ln[m_txt.end(5):]
                if "ha=" not in ln and "horizontalalignment=" not in ln:
                    ln = re.sub(r"\)\s*$", ', ha="center")\n', ln)
            if has_clip and ".savefig(" in ln and "bbox_inches" not in ln:
                ln = re.sub(r"\)\s*$", ', bbox_inches="tight")\n', ln)
            repaired_lines.append(ln)
        out = "".join(repaired_lines)

        if "margins(" not in out and ".savefig(" in out:
            extra_marg = "plt.margins(x=0.28, y=0.36)\n"
            if lifted_top_y is not None and data_y_max is not None:
                y_span = max(0.5, abs(data_y_max - data_y_min))
                headroom_top = round(lifted_top_y + 0.22 * y_span, 3)
                extra_marg += f"ax.set_ylim(top={headroom_top})\n"
            out = re.sub(
                r"(\b(?:fig|plt)\.savefig\s*\()",
                rf"{extra_marg}plt.tight_layout(pad=0.6)\n\1",
                out,
                count=1,
            )
    return out


def _apply_structured_patch_edits(code: str, patch_data: dict[str, Any]) -> str:
    out = code
    if isinstance(patch_data.get("full_script"), str) and patch_data["full_script"].strip():
        return str(patch_data["full_script"])
    for rep in patch_data.get("replacements") or []:
        if isinstance(rep, dict):
            old = str(rep.get("old") or "")
            new = str(rep.get("new") or "")
            if old and old in out:
                out = out.replace(old, new)
    return out


def _execute_plot_script(
    script_path: Path,
    language: str,
    cwd: Path,
    output_stem: Path,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["DANQING_OUT_STEM"] = str(output_stem)
    if language == "r":
        rscript = _resolve_rscript_bin()
        if not rscript:
            raise FileNotFoundError("Rscript binary not found on PATH or ~/.local/bin/Rscript")
        return subprocess.run([rscript, str(script_path)], cwd=str(cwd), env=env, capture_output=True, text=True)
    return subprocess.run([sys.executable, str(script_path)], cwd=str(cwd), env=env, capture_output=True, text=True)


def repair_plot_script_loop(
    script_path: str | Path,
    *,
    output_stem: str | Path,
    language: str = "auto",
    max_rounds: int = 3,
    target_width_in: float = 3.465,
    min_eff_pt: float = 7.0,
    nomenclature_profile: str = "P3_JOURNAL_PRINT_FIG",
    exemplar_images: Sequence[str | Path] = (),
    transport: str = "off",
    model: str = "gemini-4-neon",
    max_est_usd: float = 0.10,
    glossary: dict[str, str] | str | Path | None = None,
    registry_path: str | Path | None = None,
    mock_patch_fn: Callable[[str, dict[str, Any], int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute, inspect SVG/PDF/PNG geometry + nomenclature, and iteratively repair an R or Python plot script."""
    src_p = Path(script_path).expanduser().resolve()
    out_stem = Path(output_stem).expanduser().resolve()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    lang = language.lower().strip()
    if lang == "auto":
        lang = "r" if src_p.suffix.lower() == ".r" else "python"

    active_glossary = load_label_glossary(glossary)
    registry = load_entity_color_registry(registry_path)

    repaired_p = src_p.with_name(f"{src_p.stem}_repaired{src_p.suffix}")
    work_code = src_p.read_text(encoding="utf-8")
    repaired_p.write_text(work_code, encoding="utf-8")

    rounds: list[dict[str, Any]] = []
    initial_audit: dict[str, Any] = {}
    final_audit: dict[str, Any] = {}
    total_usd = 0.0
    converged = False

    svg_path = out_stem.with_suffix(".svg")
    png_path = out_stem.with_suffix(".png")

    for r_idx in range(int(max_rounds) + 1):
        repaired_p.write_text(work_code, encoding="utf-8")
        proc = _execute_plot_script(repaired_p, lang, cwd=out_stem.parent, output_stem=out_stem)
        if proc.returncode != 0:
            round_rec = {
                "round": r_idx,
                "exec_returncode": proc.returncode,
                "exec_stderr": (proc.stderr or proc.stdout)[-400:],
                "strict_passed": False,
            }
            rounds.append(round_rec)
            break

        if svg_path.is_file():
            svg_audit = inspect_svg_canvas(
                svg_path,
                target_width_in=target_width_in,
                min_eff_pt=min_eff_pt,
                nomenclature_profile=nomenclature_profile,
                glossary=active_glossary,
            )
        else:
            svg_audit = {
                "strict_passed": False,
                "blocking_errors": [f"Missing SVG output: {svg_path.name}"],
                "collision_report": {"collision_count": 0, "collisions": []},
                "nomenclature_report": {"finding_count": 0, "findings": [], "passed": True},
                "min_eff_pt_observed": None,
            }

        png_findings = audit_png_pixel_geometry(png_path) if png_path.is_file() else []
        png_blocking = [f for f in png_findings if f.get("severity") in ("CRITICAL", "HIGH")]

        vlm_res: dict[str, Any] = {"passed": True, "vlm_status": "SKIPPED_OFF", "est_usd": 0.0, "findings": []}
        if transport != "off" and png_path.is_file() and (total_usd < max_est_usd):
            vlm_res = audit_vlm_comparative(
                [png_path],
                exemplar_images=exemplar_images,
                transport=transport,
                model=model,
                max_est_usd=max(0.01, max_est_usd - total_usd),
            )
            total_usd += float(vlm_res.get("est_usd") or 0.0)

        passed_round = (
            bool(svg_audit.get("strict_passed"))
            and (svg_audit.get("nomenclature_report", {}).get("finding_count", 0) == 0)
            and (len(png_blocking) == 0)
            and bool(vlm_res.get("passed", True))
        )

        snapshot = {
            "round": r_idx,
            "exec_returncode": 0,
            "strict_passed": passed_round,
            "svg_strict_passed": bool(svg_audit.get("strict_passed")),
            "collision_count": int((svg_audit.get("collision_report") or {}).get("collision_count") or 0),
            "nomenclature_finding_count": int((svg_audit.get("nomenclature_report") or {}).get("finding_count") or 0),
            "min_eff_pt_observed": svg_audit.get("min_eff_pt_observed"),
            "png_blocking_count": len(png_blocking),
            "vlm_status": vlm_res.get("vlm_status"),
            "blocking_errors": list(svg_audit.get("blocking_errors") or []),
            "svg_audit": svg_audit,
        }
        rounds.append(snapshot)
        if r_idx == 0:
            initial_audit = snapshot
        final_audit = snapshot

        if passed_round:
            converged = True
            break
        if r_idx >= int(max_rounds):
            break

        # Apply deterministic repair first
        if lang == "r":
            candidate = _repair_r_script_deterministically(work_code, svg_audit, active_glossary, registry)
        else:
            candidate = _repair_python_script_deterministically(work_code, svg_audit, active_glossary, registry)

        # If deterministic pass produced no diff or LLM/mock patcher is configured, invoke patcher
        if mock_patch_fn is not None:
            patch_resp = mock_patch_fn(candidate, svg_audit, r_idx)
            candidate = _apply_structured_patch_edits(candidate, patch_resp)
        elif candidate == work_code and transport != "off" and total_usd < max_est_usd:
            patch_prompt = (
                f"Fix these blocking visual/nomenclature issues in this {lang} script:\n"
                f"Issues: {json.dumps(svg_audit.get('blocking_errors') or [])}\n"
                f"Nomenclature: {json.dumps((svg_audit.get('nomenclature_report') or {}).get('findings') or [])}\n"
                f"Return JSON {{\"replacements\": [{{\"old\": \"...\", \"new\": \"...\"}}]}} only.\n"
                f"Script:\n{candidate}"
            )
            llm_patch = _call_gemini_text_json(patch_prompt, model=model, max_est_usd=max(0.01, max_est_usd - total_usd))
            total_usd += float(llm_patch.get("est_call_usd") or 0.0)
            candidate = _apply_structured_patch_edits(candidate, llm_patch.get("data") or {})

        work_code = candidate

    return {
        "schema_version": "danqing.script_repair.v1.0",
        "language": lang,
        "source_script": str(src_p),
        "repaired_script_path": str(repaired_p),
        "output_stem": str(out_stem),
        "converged": converged,
        "rounds_executed": len(rounds),
        "est_usd": round(total_usd, 6),
        "initial_audit": {k: v for k, v in initial_audit.items() if k != "svg_audit"},
        "final_audit": {k: v for k, v in final_audit.items() if k != "svg_audit"},
        "initial_svg_manifest": initial_audit.get("svg_audit", {}),
        "final_svg_manifest": final_audit.get("svg_audit", {}),
        "rounds": [{k: v for k, v in r.items() if k != "svg_audit"} for r in rounds],
    }
