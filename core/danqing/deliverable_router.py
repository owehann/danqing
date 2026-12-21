"""Deliverable Profile Router & 3-Slide Prototype Gate (`danqing.deliverable_router`).

Routes visual tasks across `P1–P5` profiles with explicit typography floors,
nomenclature enforcement, and model tiers (`hydrogen` / `neon` / `carbon`),
and enforces the mandatory `PLAYBOOK_04` 3-Slide Prototype Gate before large
keynote/slide deck expansion.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Sequence

from .mpl import find_internal_jargon_hits
from .svg_canvas_forensics import inspect_svg_canvas
from .vlm_forensics import audit_vlm_comparative

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

DELIVERABLE_PROFILES: dict[str, dict[str, Any]] = {
    "P1_REPRO_AUDIT": {
        "profile_id": "P1_REPRO_AUDIT",
        "label": "Reproducibility & Statistical Audit",
        "nomenclature_enforced": False,
        "min_eff_pt": 7.0,
        "target_width_in": 7.2,
        "max_bold_ratio": 0.75,
        "requires_prototype_3slide_gate": False,
        "model_tier": "gemini-4-hydrogen",
        "allowed_code_tokens": True,
    },
    "P2_EXECUTIVE_KEYNOTE": {
        "profile_id": "P2_EXECUTIVE_KEYNOTE",
        "label": "Executive Scientific Keynote (10.0x5.2 in)",
        "nomenclature_enforced": True,
        "min_eff_pt": 7.0,
        "target_width_in": 9.2,
        "max_bold_ratio": 0.75,
        "requires_prototype_3slide_gate": True,
        "model_tier": "gemini-4-neon",
        "allowed_code_tokens": False,
    },
    "P3_JOURNAL_PRINT_FIG": {
        "profile_id": "P3_JOURNAL_PRINT_FIG",
        "label": "CNS / Journal Print Vector Figure (88 mm / 180 mm)",
        "nomenclature_enforced": True,
        "min_eff_pt": 7.0,
        "target_width_in": 3.465,
        "max_bold_ratio": 0.75,
        "requires_prototype_3slide_gate": False,
        "model_tier": "gemini-4-neon",
        "allowed_code_tokens": False,
    },
    "P4_FULL_MANUSCRIPT": {
        "profile_id": "P4_FULL_MANUSCRIPT",
        "label": "Full Manuscript Submission Package",
        "nomenclature_enforced": True,
        "min_eff_pt": 7.0,
        "target_width_in": 7.087,
        "max_bold_ratio": 0.75,
        "requires_prototype_3slide_gate": False,
        "model_tier": "gemini-4-carbon",
        "allowed_code_tokens": False,
    },
    "P5_FAST_EXPLORATION": {
        "profile_id": "P5_FAST_EXPLORATION",
        "label": "Rapid Internal Exploratory Analysis",
        "nomenclature_enforced": False,
        "min_eff_pt": 6.0,
        "target_width_in": 6.5,
        "max_bold_ratio": 0.90,
        "requires_prototype_3slide_gate": False,
        "model_tier": "gemini-4-hydrogen",
        "allowed_code_tokens": True,
    },
}

_PROFILE_ALIASES = {
    "P1": "P1_REPRO_AUDIT",
    "P1_REPRO_AUDIT": "P1_REPRO_AUDIT",
    "P2": "P2_EXECUTIVE_KEYNOTE",
    "P2_EXECUTIVE_KEYNOTE": "P2_EXECUTIVE_KEYNOTE",
    "P3": "P3_JOURNAL_PRINT_FIG",
    "P3_JOURNAL_PRINT_FIG": "P3_JOURNAL_PRINT_FIG",
    "P4": "P4_FULL_MANUSCRIPT",
    "P4_FULL_MANUSCRIPT": "P4_FULL_MANUSCRIPT",
    "P5": "P5_FAST_EXPLORATION",
    "P5_FAST_EXPLORATION": "P5_FAST_EXPLORATION",
    "P1_EXPLORATORY": "P5_FAST_EXPLORATION",
}


def route_deliverable_profile(
    task_description: str,
    *,
    explicit_profile: str | None = None,
) -> dict[str, Any]:
    """Route a visual deliverable request to `P1–P5` profile rules deterministically."""
    if explicit_profile:
        norm = _PROFILE_ALIASES.get(explicit_profile.strip().upper())
        if norm and norm in DELIVERABLE_PROFILES:
            return dict(DELIVERABLE_PROFILES[norm])

    low = (task_description or "").lower()
    if any(k in low for k in ("manuscript", "nature", "cell", "nejm", "lancet", "submission", "docx", "wenshu", "paper")):
        if any(k in low for k in ("single figure", "panel", "boxplot", "ggplot", "svg", "88mm", "180mm")):
            return dict(DELIVERABLE_PROFILES["P3_JOURNAL_PRINT_FIG"])
        return dict(DELIVERABLE_PROFILES["P4_FULL_MANUSCRIPT"])
    if any(k in low for k in ("keynote", "slide", "deck", "ppt", "presentation", "showcase", "pi guide")):
        return dict(DELIVERABLE_PROFILES["P2_EXECUTIVE_KEYNOTE"])
    if any(k in low for k in ("audit", "repro", "ledger", "benchmark table", "verification")):
        return dict(DELIVERABLE_PROFILES["P1_REPRO_AUDIT"])
    if any(k in low for k in ("explore", "eda", "quick", "draft", "scratch", "fast")):
        return dict(DELIVERABLE_PROFILES["P5_FAST_EXPLORATION"])
    return dict(DELIVERABLE_PROFILES["P3_JOURNAL_PRINT_FIG"])


def enforce_prototype_3slide_gate(
    prototype_slides: Sequence[dict[str, Any]],
    *,
    exemplar_images: Sequence[str | Path] = (),
    max_same_layout_run: int = 2,
    max_hollow_frac: float = 0.85,
    min_eff_pt: float = 7.0,
    max_bold_ratio: float = 0.75,
    min_vlm_score: float = 8.5,
    transport: str = "off",
    model: str = "gemini-4-neon",
    max_est_usd: float = 0.10,
    mock_vlm_fn: Callable[[list[Path], str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Gate P2 slide deck generation on >= 3 diverse, high-legibility prototype slides."""
    slides = list(prototype_slides or [])
    blocking_reasons: list[str] = []
    slide_reports: list[dict[str, Any]] = []

    if len(slides) < 3:
        blocking_reasons.append(f"Prototype requires >= 3 slides before batch expansion (got {len(slides)}).")

    templates: list[str] = []
    run_len = 0
    prev_tpl: str | None = None
    max_obs_run = 0
    for idx, sl in enumerate(slides, start=1):
        sid = str(sl.get("slide_id") or f"slide_{idx}")
        tpl = str(sl.get("layout_template") or sl.get("template") or "unknown").strip()
        templates.append(tpl)
        if tpl == prev_tpl:
            run_len += 1
        else:
            run_len = 1
            prev_tpl = tpl
        max_obs_run = max(max_obs_run, run_len)

        obs_pt = sl.get("min_eff_pt")
        bold_r = sl.get("bold_ratio")
        hollow_f = sl.get("hollow_area_frac")
        texts = [str(t) for t in (sl.get("canvas_strings") or [])]

        svg_p = sl.get("svg_path")
        if svg_p and Path(svg_p).is_file():
            man = inspect_svg_canvas(svg_p, target_width_in=9.2, min_eff_pt=min_eff_pt, nomenclature_profile="P2_EXECUTIVE_KEYNOTE")
            if obs_pt is None and man.get("min_eff_pt_observed") is not None:
                obs_pt = man["min_eff_pt_observed"]
            if bold_r is None and man.get("bold_ratio_observed") is not None:
                bold_r = man["bold_ratio_observed"]
            if not texts:
                texts = list(man.get("canvas_strings") or [])
            if not man.get("strict_passed"):
                blocking_reasons.extend(f"[{sid}] {e}" for e in (man.get("blocking_errors") or []))

        slide_issues: list[str] = []
        if obs_pt is not None and float(obs_pt) < float(min_eff_pt) - 1e-6:
            slide_issues.append(f"min_eff_pt={float(obs_pt):.2f} < {min_eff_pt:.2f} pt")
        if hollow_f is not None and float(hollow_f) > float(max_hollow_frac):
            slide_issues.append(f"hollow_area_frac={float(hollow_f):.2f} > {max_hollow_frac:.2f}")
        if bold_r is not None and float(bold_r) > float(max_bold_ratio):
            slide_issues.append(f"bold_ratio={float(bold_r):.2f} > {max_bold_ratio:.2f}")

        if texts:
            cjk = [s for s in texts if _CJK_RE.search(s)]
            if cjk:
                slide_issues.append(f"CJK leak on slide canvas: {cjk[0]!r}")
            jargon = find_internal_jargon_hits(texts)
            if jargon:
                slide_issues.append(f"Internal jargon on slide canvas: {jargon[0]['token']!r}")

        vlm_score = sl.get("vlm_score")
        img_p = sl.get("image_path")
        if (transport != "off" or mock_vlm_fn is not None) and img_p and Path(img_p).is_file():
            cmp = audit_vlm_comparative(
                [img_p],
                exemplar_images=exemplar_images,
                transport=transport,
                model=model,
                max_est_usd=max_est_usd,
                mock_vlm_fn=mock_vlm_fn,
            )
            if not cmp.get("passed"):
                slide_issues.append(f"Comparative VLM rejected: {cmp['findings'][0]['detail']}")
            if vlm_score is None:
                vlm_score = 9.0 if cmp.get("passed") else 5.0

        if vlm_score is not None and float(vlm_score) < float(min_vlm_score):
            slide_issues.append(f"vlm_score={float(vlm_score):.2f} < {min_vlm_score:.2f}")

        blocking_reasons.extend(f"[{sid}] {msg}" for msg in slide_issues)
        slide_reports.append({
            "slide_id": sid,
            "layout_template": tpl,
            "min_eff_pt": obs_pt,
            "bold_ratio": bold_r,
            "hollow_area_frac": hollow_f,
            "vlm_score": vlm_score,
            "passed": len(slide_issues) == 0,
            "issues": slide_issues,
        })

    if max_obs_run > int(max_same_layout_run):
        blocking_reasons.append(
            f"Consecutive identical layout_template run ({max_obs_run}) exceeds max_same_layout_run={max_same_layout_run}."
        )
    if len(slides) >= 3 and len(set(templates)) < 2:
        blocking_reasons.append(
            f"Insufficient layout diversity across {len(slides)} prototype slides ({len(set(templates))} unique template)."
        )

    approved = len(blocking_reasons) == 0
    return {
        "schema_version": "danqing.prototype_3slide_gate.v1.0",
        "gate_status": "PROTOTYPE-APPROVED" if approved else "PROTOTYPE-REJECTED",
        "approved": approved,
        "slide_count": len(slides),
        "unique_templates": sorted(set(templates)),
        "max_consecutive_template_run": max_obs_run,
        "blocking_reasons": blocking_reasons,
        "slide_reports": slide_reports,
    }
