"""Regression tests for Danqing v6.2.1 (R123 V4 P1-4 fail-closed shaft check, P2-7 Bezier segments, whisker guards)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import pytest

from danqing import primitives_v6
from danqing.rules.geometry_physics_rules import check_transition_arrow_inverted_or_collapsed
from danqing.scene_graph_v5 import extract_scene_graph_v1


def test_empty_display_path_and_exception_fail_closed_with_zero_shrink() -> None:
    # 1. EMPTY_DISPLAY_PATH with shrink_sum_pt == 0 MUST fail closed
    fig, ax = plt.subplots(figsize=(3.2, 2.2), dpi=100)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)

    class _EmptyPathArrow(mpatches.FancyArrowPatch):
        def _get_path_in_displaycoord(self):
            return ([mpath.Path(np.empty((0, 2)))], [False])

    empty_ar = _EmptyPathArrow((2.0, 5.0), (8.0, 5.0), shrinkA=0.0, shrinkB=0.0, mutation_scale=6.0)
    empty_ar.set_gid("dq:transition_arrow:EMPTY0")
    setattr(empty_ar, "_danqing_role", "transition_arrow")
    ax.add_patch(empty_ar)
    sg = extract_scene_graph_v1(fig, output_file="empty_path.png")
    ar_sg = sg["axes"][0]["arrows"][0]
    assert ar_sg["shrink_sum_pt"] == 0.0
    assert ar_sg["shaft_check_error"] == "EMPTY_DISPLAY_PATH"
    assert ar_sg["shaft_inverted_or_collapsed"] is True
    hits = check_transition_arrow_inverted_or_collapsed(sg)
    assert len(hits) == 1
    assert hits[0]["rule_code"] == "TRANSITION_ARROW_INVERTED_OR_COLLAPSED"
    assert "EMPTY_DISPLAY_PATH" in hits[0]["detail"]
    plt.close(fig)

    # 2. Exception in _get_path_in_displaycoord with shrink_sum_pt == 0 MUST fail closed
    fig2, ax2 = plt.subplots(figsize=(3.2, 2.2), dpi=100)
    ax2.set_xlim(0.0, 10.0)
    ax2.set_ylim(0.0, 10.0)

    class _BoomZeroShrinkArrow(mpatches.FancyArrowPatch):
        calls = 0

        def _get_path_in_displaycoord(self):
            self.calls += 1
            if self.calls >= 3:
                raise RuntimeError("display path unavailable")
            return super()._get_path_in_displaycoord()

    boom_ar = _BoomZeroShrinkArrow((2.0, 5.0), (8.0, 5.0), shrinkA=0.0, shrinkB=0.0, mutation_scale=6.0)
    boom_ar.set_gid("dq:transition_arrow:BOOM0")
    setattr(boom_ar, "_danqing_role", "transition_arrow")
    ax2.add_patch(boom_ar)
    sg2 = extract_scene_graph_v1(fig2, output_file="boom_path.png")
    ar_sg2 = sg2["axes"][0]["arrows"][0]
    assert ar_sg2["shrink_sum_pt"] == 0.0
    assert ar_sg2["shaft_inverted_or_collapsed"] is True
    hits2 = check_transition_arrow_inverted_or_collapsed(sg2)
    assert len(hits2) == 1 and "display path unavailable" in hits2[0]["detail"]
    plt.close(fig2)

    # 3. Rule triggers on shaft_check_error even if pre-existing JSON has shaft_inverted_or_collapsed=False
    synth_scene = {
        "output_file": "legacy_err.png",
        "axes": [{
            "axes_index": 0,
            "arrows": [{
                "role": "transition_arrow",
                "gid": "dq:transition_arrow:LEGACY",
                "shaft_inverted_or_collapsed": False,
                "shaft_check_error": "EMPTY_DISPLAY_PATH",
                "rendered_length_pt": None,
            }],
        }],
    }
    hits3 = check_transition_arrow_inverted_or_collapsed(synth_scene)
    assert len(hits3) == 1
    assert hits3[0]["shaft_check_error"] == "EMPTY_DISPLAY_PATH"
    assert "EMPTY_DISPLAY_PATH" in hits3[0]["detail"]


def test_intermediate_bezier_segment_reversal_detected_across_all_segments() -> None:
    fig, ax = plt.subplots(figsize=(3.2, 2.2), dpi=100)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)

    class _LoopbackArrow(mpatches.FancyArrowPatch):
        def _get_path_in_displaycoord(self):
            # Forward dv[0]->dv[1], backward dv[1]->dv[2], forward dv[2]->dv[3]
            verts = np.array([
                [10.0, 50.0],
                [60.0, 50.0],
                [40.0, 50.0],
                [90.0, 50.0],
            ])
            return ([mpath.Path(verts)], [True])

    loop_ar = _LoopbackArrow((1.0, 5.0), (9.0, 5.0), shrinkA=0.0, shrinkB=0.0, mutation_scale=6.0)
    loop_ar.set_gid("dq:transition_arrow:LOOP")
    setattr(loop_ar, "_danqing_role", "transition_arrow")
    ax.add_patch(loop_ar)
    sg = extract_scene_graph_v1(fig, output_file="loop.png")
    ar_sg = sg["axes"][0]["arrows"][0]
    assert ar_sg["shaft_inverted_or_collapsed"] is True
    assert len(check_transition_arrow_inverted_or_collapsed(sg)) == 1
    plt.close(fig)


def test_draw_ci_whisker_validates_mew_zorder_and_zero_dist_mutation_scale() -> None:
    fig, ax = plt.subplots(figsize=(3.0, 2.0), dpi=100)
    with pytest.raises(ValueError):
        primitives_v6.draw_ci_whisker(ax, 1.0, 0.5, 0.2, 0.8, mew=float("nan"))
    with pytest.raises(ValueError):
        primitives_v6.draw_ci_whisker(ax, 1.0, 0.5, 0.2, 0.8, zorder=float("inf"))

    zero_ar = primitives_v6._AdaptiveTransitionArrow((2.0, 2.0), (2.0, 2.0))
    ax.add_patch(zero_ar)
    fig.canvas.draw()
    assert zero_ar.get_mutation_scale() == 0.0
    plt.close(fig)
