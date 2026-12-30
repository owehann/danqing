"""Regression tests for Danqing v6.2.2 (R124 V4 P1-4, P2-2, P2-6)."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import pytest

from danqing import primitives_v6
from danqing.rules.geometry_physics_rules import check_transition_arrow_inverted_or_collapsed
import danqing.scene_graph_v5 as sg_mod
from danqing.scene_graph_v5 import extract_scene_graph_v1


def test_v622_p1_4_nonfinite_coords_and_bezier_segments_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Non-finite intermediate Bezier segment vertex
    fig, ax = plt.subplots(figsize=(3.2, 2.2), dpi=100)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)

    class _NaNBezierArrow(mpatches.FancyArrowPatch):
        def _get_path_in_displaycoord(self):
            verts = np.array([
                [10.0, 50.0],
                [np.nan, 50.0],
                [90.0, 50.0],
            ])
            return ([mpath.Path(verts)], [True])

    nan_ar = _NaNBezierArrow((1.0, 5.0), (9.0, 5.0), shrinkA=0.0, shrinkB=0.0, mutation_scale=6.0)
    nan_ar.set_gid("dq:transition_arrow:NAN_SEG")
    setattr(nan_ar, "_danqing_role", "transition_arrow")
    ax.add_patch(nan_ar)
    sg = extract_scene_graph_v1(fig, output_file="nan_seg.png")
    ar_sg = sg["axes"][0]["arrows"][0]
    assert ar_sg["shaft_check_error"] == "NON_FINITE_COORDS"
    assert ar_sg["shaft_inverted_or_collapsed"] is True
    assert ar_sg["rendered_length_pt"] is None
    assert ar_sg["shaft_cos"] is None
    # Strict JSON compliance: no NaN/Inf literals leaked!
    json.dumps(sg, allow_nan=False)
    hits = check_transition_arrow_inverted_or_collapsed(sg)
    assert len(hits) == 1 and hits[0]["shaft_check_error"] == "NON_FINITE_COORDS"
    plt.close(fig)

    # 2. Non-finite arrow endpoints (posA / posB containing Inf)
    fig2, ax2 = plt.subplots(figsize=(3.2, 2.2), dpi=100)
    ax2.set_xlim(0.0, 10.0)
    ax2.set_ylim(0.0, 10.0)
    inf_ar = mpatches.FancyArrowPatch((1.0, 5.0), (9.0, 5.0), shrinkA=0.0, shrinkB=0.0)
    inf_ar.set_gid("dq:transition_arrow:INF_END")
    setattr(inf_ar, "_danqing_role", "transition_arrow")
    ax2.add_patch(inf_ar)
    fig2.canvas.draw()
    rend2 = fig2.canvas.get_renderer()
    inf_ar._posA_posB = ((1.0, 5.0), (float("inf"), 5.0))
    monkeypatch.setattr(sg_mod, "_ensure_renderer", lambda _f: rend2)
    sg2 = extract_scene_graph_v1(fig2, output_file="inf_end.png")
    ar_sg2 = sg2["axes"][0]["arrows"][0]
    assert ar_sg2["shaft_check_error"] == "NON_FINITE_COORDS"
    assert ar_sg2["shaft_inverted_or_collapsed"] is True
    assert ar_sg2["rendered_length_pt"] is None
    json.dumps(sg2, allow_nan=False)
    assert len(check_transition_arrow_inverted_or_collapsed(sg2)) == 1
    plt.close(fig2)


def test_v622_p1_4_outer_arrow_exception_and_missing_verification_key(monkeypatch: pytest.MonkeyPatch) -> None:
    fig, ax = plt.subplots(figsize=(3.2, 2.2), dpi=100)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)

    class _OuterBoomArrow(mpatches.FancyArrowPatch):
        _boom = False

        def get_transform(self):
            if self._boom:
                raise RuntimeError("broken transform")
            return super().get_transform()

    boom_ar = _OuterBoomArrow((1.0, 5.0), (9.0, 5.0))
    boom_ar.set_gid("dq:transition_arrow:OUTER_BOOM")
    setattr(boom_ar, "_danqing_role", "transition_arrow")
    ax.add_patch(boom_ar)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boom_ar._boom = True
    monkeypatch.setattr(sg_mod, "_ensure_renderer", lambda _f: rend)
    sg = extract_scene_graph_v1(fig, output_file="outer_boom.png")
    arrows = sg["axes"][0]["arrows"]
    assert len(arrows) == 1
    assert arrows[0]["role"] == "transition_arrow"
    assert arrows[0]["gid"] == "dq:transition_arrow:OUTER_BOOM"
    assert arrows[0]["shaft_inverted_or_collapsed"] is True
    assert "broken transform" in arrows[0]["shaft_check_error"]
    hits = check_transition_arrow_inverted_or_collapsed(sg)
    assert len(hits) == 1 and "broken transform" in hits[0]["detail"]
    plt.close(fig)

    # Missing shaft_inverted_or_collapsed key fails closed
    stripped_scene = {
        "output_file": "stripped.png",
        "axes": [{
            "axes_index": 0,
            "arrows": [{
                "role": "transition_arrow",
                "gid": "dq:transition_arrow:STRIPPED",
            }],
        }],
    }
    hits_s = check_transition_arrow_inverted_or_collapsed(stripped_scene)
    assert len(hits_s) == 1
    assert hits_s[0]["shaft_check_error"] == "MISSING_SHAFT_VERIFICATION"


def test_v622_p2_2_p2_6_whisker_and_adaptive_arrow_guards() -> None:
    fig, ax = plt.subplots(figsize=(3.0, 2.0), dpi=100)
    with pytest.raises(ValueError):
        primitives_v6.draw_ci_whisker(ax, 1.0, 0.5, 0.2, 0.8, lw=0.0)
    with pytest.raises(ValueError):
        primitives_v6.draw_ci_whisker(ax, 1.0, 0.5, 0.2, 0.8, lw=-1.0)
    with pytest.raises(ValueError):
        primitives_v6.draw_ci_whisker(ax, 1.0, 0.5, 0.2, 0.8, markersize=0.0)
    with pytest.raises(ValueError):
        primitives_v6.draw_ci_whisker(ax, 1.0, 0.5, 0.2, 0.8, mew=-0.1)

    with pytest.raises(ValueError):
        primitives_v6._AdaptiveTransitionArrow((1.0, 1.0), (2.0, 2.0), base_shrink_a=float("nan"))
    with pytest.raises(ValueError):
        primitives_v6._AdaptiveTransitionArrow((1.0, 1.0), (2.0, 2.0), base_shrink_b=float("inf"))
    with pytest.raises(ValueError):
        primitives_v6._AdaptiveTransitionArrow((1.0, 1.0), (2.0, 2.0), base_shrink_a=-1.0)
    with pytest.raises(ValueError):
        primitives_v6._AdaptiveTransitionArrow((1.0, 1.0), (2.0, 2.0), base_mutation_scale=float("nan"))
    plt.close(fig)
