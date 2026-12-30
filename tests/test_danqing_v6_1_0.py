"""Real Matplotlib regression tests for Danqing v6.1.0 (R119 V4 P0-6, P1-6..9, V6 P1-1)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from danqing import primitives_v6
from danqing.rules.art_direction_rules import audit_deck_diversity
from danqing.rules.geometry_physics_rules import (
    _collect_errorbar_spans,
    _is_active_whisker_seg,
    check_transition_arrow_inverted_or_collapsed,
)
from danqing.scene_graph_v5 import _artist_fact_ids, extract_scene_graph_v1
from danqing.visual_hygiene import audit_visual_bundle, verify_figure_provenance_bundle


def test_audit_deck_diversity_fails_closed_on_missing_or_empty_dir(tmp_path: Path) -> None:
    missing = tmp_path / "no_such_figs"
    rep_m = audit_deck_diversity(missing)
    assert rep_m["passed"] is False
    assert rep_m["verdict"] == "DECK-DIVERSITY-UNVERIFIED"
    assert any(f["rule_code"] == "MISSING_OR_EMPTY_FIGURES_DIR" and f["severity"] == "CRITICAL" for f in rep_m["findings"])

    empty = tmp_path / "empty_figs"
    empty.mkdir()
    rep_e = audit_deck_diversity(empty)
    assert rep_e["passed"] is False
    assert rep_e["verdict"] == "DECK-DIVERSITY-UNVERIFIED"
    assert any(f["rule_code"] == "MISSING_OR_EMPTY_FIGURES_DIR" for f in rep_e["findings"])


def test_primitives_v6_1_finite_log_hatch_and_short_transition_arrow() -> None:
    fig, ax = plt.subplots(figsize=(5.0, 3.0), dpi=100)
    # 1. NaN / Inf rejected
    with pytest.raises(ValueError):
        primitives_v6.draw_ci_whisker(ax, 1.0, float("nan"), 0.5, 1.5)
    with pytest.raises(ValueError):
        primitives_v6.draw_paired_transition(ax, 1.0, float("inf"), 2.0)
    with pytest.raises(ValueError):
        primitives_v6.draw_callout_leader(ax, (1.0, float("nan")), (2.0, 2.0), "lbl")

    # 2. Log-scale <= 0 rejected
    ax_log = fig.add_subplot(111)
    ax_log.set_xscale("log")
    with pytest.raises(ValueError):
        primitives_v6.draw_ci_whisker(ax_log, 1.0, 0.5, 0.0, 1.5)

    # 3. Invalid CI tuple length rejected
    with pytest.raises(ValueError):
        primitives_v6.draw_paired_transition(ax, 1.0, 1.0, 1.1, from_ci=(0.9,))  # type: ignore[arg-type]

    # 4. Non-6-hex color contrast guard in draw_hatched_patch (named & RGBA & 8-digit hex!)
    with pytest.raises(ValueError):
        primitives_v6.draw_hatched_patch("white", "ivory", hatch="///")
    with pytest.raises(ValueError):
        primitives_v6.draw_hatched_patch((1.0, 1.0, 1.0, 1.0), (0.98, 0.98, 0.98, 1.0), hatch="///")
    with pytest.raises(ValueError):
        primitives_v6.draw_hatched_patch("#FFFFFFCC", "#F8F8F8FF", hatch="///")
    ok_patch = primitives_v6.draw_hatched_patch("white", "navy", hatch="///", label="ok")
    assert ok_patch.get_gid() == "dq:hatched_patch"
    plt.close(fig)

    # 5. V6 P1-1: Very short paired transition produces zero shaft inversion and arrow zorder > marker zorder
    fig2, ax2 = plt.subplots(figsize=(4.0, 2.5), dpi=100)
    ax2.set_xlim(0.0, 10.0)
    ax2.set_ylim(0.0, 4.0)
    res = primitives_v6.draw_paired_transition(
        ax2,
        y_center=2.0,
        x_from=2.0,
        x_to=2.05,  # tiny horizontal separation
        from_ci=(1.8, 2.2),
        to_ci=(1.85, 2.25),
        stagger=0.06,
        claim_id="CLM_PAIR_1",
    )
    arr = res["arrow"]
    m_z = float(res["from"]["marker"].get_zorder())
    assert float(arr.get_zorder()) > m_z
    assert arr.get_gid() == "dq:transition_arrow:CLM_PAIR_1"
    assert "CLM_PAIR_1" in _artist_fact_ids(arr)
    assert "CLM_PAIR_1" in _artist_fact_ids(res["from"]["marker"])

    fig2.canvas.draw()
    sg = extract_scene_graph_v1(fig2, output_file="short_pair.png")
    arrows_sg = sg["axes"][0]["arrows"]
    assert len(arrows_sg) == 1
    assert arrows_sg[0]["role"] == "transition_arrow"
    assert arrows_sg[0]["gid"] == "dq:transition_arrow:CLM_PAIR_1"
    assert arrows_sg[0].get("shaft_inverted_or_collapsed", False) is False
    assert check_transition_arrow_inverted_or_collapsed(sg) == []
    plt.close(fig2)


def test_scene_graph_and_whisker_spoof_guard() -> None:
    ax_mock = {
        "whisker_segments_pt": [
            {
                "p0_pt": [10.0, 20.0],
                "p1_pt": [50.0, 20.0],
                "from_errorbar_container": True,
                "is_leader": True,  # spoofed leader flag MUST be ignored!
                "role": "leader",
                "hits_spine_lim": True,
            },
            {
                "p0_pt": [10.0, 20.0],
                "p1_pt": [50.0, 20.0],
                "from_errorbar_container": False,
                "is_leader": True,  # identical span to errorbar -> still active!
                "role": "leader",
            },
            {
                "p0_pt": [80.0, 90.0],
                "p1_pt": [110.0, 120.0],
                "from_errorbar_container": False,
                "is_leader": True,  # genuine distant callout leader -> excluded!
                "role": "leader",
            },
        ]
    }
    eb_spans = _collect_errorbar_spans(ax_mock)
    assert _is_active_whisker_seg(ax_mock["whisker_segments_pt"][0], eb_spans) is True
    assert _is_active_whisker_seg(ax_mock["whisker_segments_pt"][1], eb_spans) is True
    assert _is_active_whisker_seg(ax_mock["whisker_segments_pt"][2], eb_spans) is False


def test_visual_hygiene_recursive_missing_empty_and_corrupt_canvas(tmp_path: Path) -> None:
    # 1. Comma-separated dirs with one missing -> FAIL CLOSED
    d_good = tmp_path / "good"
    d_sub = d_good / "nested"
    d_sub.mkdir(parents=True)
    d_miss = tmp_path / "missing_dir"
    rep_mix = verify_figure_provenance_bundle(f"{d_good},{d_miss}")
    assert rep_mix["passed"] is False
    assert any(f["rule_code"] == "FIGURES_DIR_NOT_FOUND" for f in rep_mix["findings"])

    # 2. Empty valid dir -> PROVENANCE-EMPTY
    rep_empty = verify_figure_provenance_bundle(d_good)
    assert rep_empty["passed"] is False
    assert rep_empty["status"] == "PROVENANCE-EMPTY"
    assert any(f["rule_code"] == "EMPTY_FIGURES_DIR" for f in rep_empty["findings"])

    # 3. Top-level PNG plus nested unverified PNG -> recursive scan MUST catch nested PNG!
    fig, ax = plt.subplots(figsize=(3.0, 2.0), dpi=72)
    ax.plot([0, 1], [0, 1])
    top_png = d_good / "top.png"
    sub_png = d_sub / "sub.png"
    fig.savefig(top_png)
    fig.savefig(sub_png)
    plt.close(fig)
    rep_rec = verify_figure_provenance_bundle(d_good)
    assert rep_rec["total_images"] == 2
    assert rep_rec["passed"] is False

    # 4. Corrupt .canvas.json inside audit_visual_bundle -> CRITICAL CORRUPT_CANVAS_SIDECAR
    bad_cj = d_good / "top.png.canvas.json"
    bad_cj.write_text("{not valid json", encoding="utf-8")
    av_rep = audit_visual_bundle(figures_dir=d_good)
    assert any(f["rule_code"] == "CORRUPT_CANVAS_SIDECAR" and f["severity"] == "CRITICAL" for f in av_rep["findings"])
