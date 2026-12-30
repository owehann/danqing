"""Regression tests for Danqing v6.2.3 (P2-2 positive lw/fontsize, post-scale isfinite, non-bool shaft flag)."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pytest

import danqing
from danqing import primitives_v6
from danqing.rules.geometry_physics_rules import check_transition_arrow_inverted_or_collapsed
import danqing.scene_graph_v5 as sg_mod
from danqing.scene_graph_v5 import extract_scene_graph_v1


def test_v623_p2_2_primitive_positive_lw_and_fontsize_guards() -> None:
    assert danqing.__version__ == "6.2.5"
    fig, ax = plt.subplots(figsize=(3.0, 2.0), dpi=100)
    with pytest.raises(ValueError, match="arrow_lw > 0"):
        primitives_v6.draw_paired_transition(ax, 1.0, 0.5, 0.8, arrow_lw=0.0)
    with pytest.raises(ValueError, match="arrow_lw > 0"):
        primitives_v6.draw_paired_transition(ax, 1.0, 0.5, 0.8, arrow_lw=-0.5)

    with pytest.raises(ValueError, match="lw > 0"):
        primitives_v6.draw_callout_leader(ax, (1.0, 1.0), (2.0, 2.0), "lbl", lw=0.0)
    with pytest.raises(ValueError, match="lw > 0"):
        primitives_v6.draw_callout_leader(ax, (1.0, 1.0), (2.0, 2.0), "lbl", lw=-1.0)
    with pytest.raises(ValueError, match="fontsize > 0"):
        primitives_v6.draw_callout_leader(ax, (1.0, 1.0), (2.0, 2.0), "lbl", fontsize=0.0)
    with pytest.raises(ValueError, match="fontsize > 0"):
        primitives_v6.draw_callout_leader(ax, (1.0, 1.0), (2.0, 2.0), "lbl", fontsize=-7.0)
    with pytest.raises(ValueError, match="arrowprops\\['lw'\\] > 0"):
        primitives_v6.draw_callout_leader(ax, (1.0, 1.0), (2.0, 2.0), "lbl", arrowprops={"lw": 0.0})
    plt.close(fig)


def test_v623_p2_2_scene_graph_attribute_error_and_post_scale_isfinite(monkeypatch: pytest.MonkeyPatch) -> None:
    fig, ax = plt.subplots(figsize=(3.2, 2.2), dpi=100)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)

    class _AttrBoomArrow(mpatches.FancyArrowPatch):
        _boom = False

        def get_transform(self):
            if self._boom:
                raise AttributeError("missing transform attr")
            return super().get_transform()

    ar = _AttrBoomArrow((1.0, 5.0), (9.0, 5.0))
    ar.set_gid("dq:transition_arrow:ATTR_BOOM")
    setattr(ar, "_danqing_role", "transition_arrow")
    ax.add_patch(ar)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ar._boom = True
    monkeypatch.setattr(sg_mod, "_ensure_renderer", lambda _f: rend)
    sg = extract_scene_graph_v1(fig, output_file="attr_boom.png")
    ar_sg = sg["axes"][0]["arrows"][0]
    assert ar_sg["shaft_inverted_or_collapsed"] is True
    assert "missing transform attr" in ar_sg["shaft_check_error"]
    json.dumps(sg, allow_nan=False)
    plt.close(fig)

    # Overflow AFTER px_to_pt scaling (huge finite coord * px_to_pt -> inf)
    fig2, ax2 = plt.subplots(figsize=(3.2, 2.2), dpi=36.0)  # px_to_pt = 2.0
    ax2.set_xlim(0.0, 10.0)
    ax2.set_ylim(0.0, 10.0)
    ar2 = mpatches.FancyArrowPatch((1.0, 5.0), (9.0, 5.0), shrinkA=0.0, shrinkB=0.0)
    ar2.set_gid("dq:transition_arrow:SCALE_OVF")
    setattr(ar2, "_danqing_role", "transition_arrow")
    ax2.add_patch(ar2)
    fig2.canvas.draw()
    rend2 = fig2.canvas.get_renderer()
    ar2._posA_posB = ((1.0, 5.0), (1e308, 5.0))
    monkeypatch.setattr(sg_mod, "_ensure_renderer", lambda _f: rend2)
    sg2 = extract_scene_graph_v1(fig2, output_file="scale_ovf.png")
    ar_sg2 = sg2["axes"][0]["arrows"][0]
    assert ar_sg2["start_pt"] is None
    assert ar_sg2["end_pt"] is None
    assert ar_sg2["shaft_check_error"] == "NON_FINITE_COORDS"
    assert ar_sg2["shaft_inverted_or_collapsed"] is True
    json.dumps(sg2, allow_nan=False)
    plt.close(fig2)


def test_v623_p2_2_non_boolean_shaft_flag_error_code() -> None:
    for bad_flag in (None, 0):
        scene = {
            "output_file": "nonbool.png",
            "axes": [{
                "axes_index": 0,
                "arrows": [{
                    "role": "transition_arrow",
                    "gid": "dq:transition_arrow:NONBOOL",
                    "shaft_inverted_or_collapsed": bad_flag,
                }],
            }],
        }
        hits = check_transition_arrow_inverted_or_collapsed(scene)
        assert len(hits) == 1
        assert hits[0]["shaft_check_error"] == "NON_BOOLEAN_SHAFT_FLAG"
