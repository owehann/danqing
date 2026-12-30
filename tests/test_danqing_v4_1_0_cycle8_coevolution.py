"""Danqing v4.1.0 Cycle-8 Co-Evolution Unit & Adversarial Tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "core") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "core"))

import danqing  # noqa: E402
from danqing.svg_canvas_forensics import inspect_svg_canvas  # noqa: E402
from danqing.visual_forensics_v321 import (  # noqa: E402
    audit_canvas_footnote_and_inference_labels,
    audit_xtick_label_collisions,
)


def test_version_pins_v4_1_0() -> None:
    assert danqing.__version__ == "5.0.0"
    assert json.loads((REPO_ROOT / "plugin.json").read_text(encoding="utf-8"))["version"] == "5.0.0"
    assert 'version = "5.0.0"' in (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version: "5.0.0"' in (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")


def test_multi_footnote_clause_definitions_eliminates_r89_fps_keeps_undefined() -> None:
    # Real R89 patterns (S03, S08, S13, S16, S18) -> 0 UNDEFINED_FOOTNOTE_GLYPH
    entries_ok = [
        {"text": "*5 NK: TRDC 58.3–89.6%, CD3E 21.9–55.5% (0% gated). †Bleed: CD14/CSF3R+.", "bbox_pt": [20, 320, 600, 332]},
        {"text": "CD3D/G/TRAC (%) †gated", "bbox_pt": [20, 120, 160, 130]},
        {"text": "*4/11 ISG9 ovlp. (hatched). †CDKN1C% excl. P24 LRT P=0.53.", "bbox_pt": [20, 320, 600, 332]},
        {"text": "CD16⁺ CDKN1C% (excl. P24†)", "bbox_pt": [20, 140, 160, 150]},
        {"text": "FG: survival::finegray IPCW. *Cox P<0.05; §FG P<0.05; Oct-23 2 ev = desc.", "bbox_pt": [20, 320, 600, 332]},
        {"text": "[FG 1.81§]", "bbox_pt": [20, 160, 80, 170]},
        {"text": "*CXCL10 BCLC OS 2.87 (P=0.06); ‡OS q92 0.46–0.47.", "bbox_pt": [20, 320, 500, 332]},
        {"text": "IFN-γ · OS [#1/92]‡", "bbox_pt": [20, 180, 150, 190]},
        {"text": "Pre-reg. n=35 · †A priori n=11", "bbox_pt": [20, 310, 260, 322]},
        {"text": "GSE310879 (30p)†", "bbox_pt": [300, 140, 420, 150]},
        {"text": "△ Cflt.‡  ◇ Desc.  ■ DAC", "bbox_pt": [400, 320, 650, 332]},
        {"text": "GSE302957 (41)‡", "bbox_pt": [300, 160, 420, 170]},
    ]
    warns_ok = audit_canvas_footnote_and_inference_labels(entries_ok, max_h_pt=370.8, file_name="ok.svg")
    assert not [w for w in warns_ok if w["rule_code"] == "UNDEFINED_FOOTNOTE_GLYPH"], f"Unexpected FPs: {warns_ok}"

    # Adversarial negative: truly undefined '‡' (cNMF P11‡ with no legend/footnote definition anywhere) STILL fires
    entries_bad = [
        {"text": "cNMF P11‡", "bbox_pt": [20, 120, 100, 130]},
        {"text": "△ Cflt.  ◇ Desc.  ■ DAC", "bbox_pt": [400, 320, 650, 332]},
        {"text": "Pre-reg. n=35 · †A priori n=11", "bbox_pt": [20, 310, 260, 322]},
    ]
    warns_bad = audit_canvas_footnote_and_inference_labels(entries_bad, max_h_pt=370.8, file_name="bad.svg")
    undef = [w for w in warns_bad if w["rule_code"] == "UNDEFINED_FOOTNOTE_GLYPH"]
    assert {w["glyph"] for w in undef} == {"‡"}


def test_xtick_label_collision_detected_and_clean_spacing_passes(tmp_path: Path) -> None:
    # Colliding x-ticks (−1.0 and −0.5 separated by only 14 pt center-to-center -> negative gap)
    svg_bad = tmp_path / "ticks_bad.svg"
    svg_bad.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="300pt" height="200pt" viewBox="0 0 300 200">'
        '<text x="100" y="180" style="font-size: 8.05px; text-anchor: middle">−1.0</text>'
        '<text x="114" y="180" style="font-size: 8.05px; text-anchor: middle">−0.5</text>'
        '<text x="150" y="180" style="font-size: 8.05px; text-anchor: middle">0</text>'
        '</svg>',
        encoding="utf-8",
    )
    hits_bad = audit_xtick_label_collisions(svg_path=svg_bad)
    assert any(h["rule_code"] == "XTICK_LABEL_COLLISION_DETECTED" and h["severity"] == "WARNING" for h in hits_bad)
    assert any(h["evidence_tier"] == "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT" for h in hits_bad)

    # Visually crowded x-ticks matching R89 S18 spacing (dx=20.73 pt at fs=8.05 pt -> gap=2.65 pt < 0.36*8.05=2.90 pt)
    svg_crowd = tmp_path / "ticks_s18_like.svg"
    svg_crowd.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="720pt" height="370.8pt" viewBox="0 0 720 370.8">'
        '<text x="172.93" y="245.06" style="font-size: 8.05px; text-anchor: middle">−1.0</text>'
        '<text x="193.66" y="245.06" style="font-size: 8.05px; text-anchor: middle">−0.5</text>'
        '<text x="214.39" y="245.06" style="font-size: 8.05px; text-anchor: middle">0</text>'
        '</svg>',
        encoding="utf-8",
    )
    man_crowd = inspect_svg_canvas(svg_crowd, target_width_in=10.0)
    assert any(w["rule_code"] == "XTICK_LABEL_COLLISION_DETECTED" for w in man_crowd["advisory_warnings"])

    # Clean well-spaced x-ticks (dx=35 pt at fs=8.05 pt -> gap >> 3 pt) -> 0 warnings
    svg_ok = tmp_path / "ticks_ok.svg"
    svg_ok.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="300pt" height="200pt" viewBox="0 0 300 200">'
        '<text x="60" y="180" style="font-size: 8.05px; text-anchor: middle">−1.0</text>'
        '<text x="100" y="180" style="font-size: 8.05px; text-anchor: middle">−0.5</text>'
        '<text x="140" y="180" style="font-size: 8.05px; text-anchor: middle">0</text>'
        '<text x="180" y="180" style="font-size: 8.05px; text-anchor: middle">+0.5</text>'
        '</svg>',
        encoding="utf-8",
    )
    assert audit_xtick_label_collisions(svg_path=svg_ok) == []
