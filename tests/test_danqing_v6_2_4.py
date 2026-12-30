"""Regression tests for Danqing v6.2.4 (P2-4 linewidth/markersize guards, P2-5 annotation_arrows_pt isfinite)."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

import danqing
from danqing import primitives_v6
import danqing.scene_graph_v5 as sg_mod
from danqing.scene_graph_v5 import extract_scene_graph_v1


def test_v624_p2_4_linewidth_alias_and_unconditional_markersize() -> None:
    assert danqing.__version__ == "6.2.7"
    fig, ax = plt.subplots(figsize=(3.0, 2.0), dpi=100)

    # arrowprops['linewidth'] <= 0 rejected in draw_callout_leader
    with pytest.raises(ValueError, match="arrowprops\\['linewidth'\\] > 0"):
        primitives_v6.draw_callout_leader(ax, (1.0, 1.0), (2.0, 2.0), "lbl", arrowprops={"linewidth": 0.0})
    with pytest.raises(ValueError, match="arrowprops\\['linewidth'\\] > 0"):
        primitives_v6.draw_callout_leader(ax, (1.0, 1.0), (2.0, 2.0), "lbl", arrowprops={"linewidth": -1.5})

    # Positive arrowprops['linewidth'] accepted cleanly without lw/linewidth conflict
    ann = primitives_v6.draw_callout_leader(ax, (1.0, 1.0), (2.0, 2.0), "ok", arrowprops={"linewidth": 1.1})
    assert ann is not None

    # markersize <= 0 rejected unconditionally in draw_paired_transition (even with from_ci=None, to_ci=None)
    with pytest.raises(ValueError, match="markersize > 0"):
        primitives_v6.draw_paired_transition(ax, 1.0, 0.5, 0.8, from_ci=None, to_ci=None, markersize=0.0)
    with pytest.raises(ValueError, match="markersize > 0"):
        primitives_v6.draw_paired_transition(ax, 1.0, 0.5, 0.8, from_ci=None, to_ci=None, markersize=-2.0)

    plt.close(fig)


def test_v624_p2_5_annotation_arrows_pt_post_scale_isfinite(monkeypatch: pytest.MonkeyPatch) -> None:
    fig, ax = plt.subplots(figsize=(3.2, 2.2), dpi=36.0)  # px_to_pt = 2.0
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ann = ax.annotate(
        "ovf",
        xy=(1.0, 5.0),
        xytext=(8.0, 5.0),
        arrowprops={"arrowstyle": "->", "lw": 1.0},
    )
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ann.arrow_patch._posA_posB = [(1.0, 5.0), (1e308, 5.0)]
    monkeypatch.setattr(ann.arrow_patch, "set_positions", lambda *_a, **_kw: None)
    monkeypatch.setattr(sg_mod, "_ensure_renderer", lambda _f: rend)
    sg = extract_scene_graph_v1(fig, output_file="ann_ovf.png")
    # Overflowing annotation arrow is cleanly rejected (never emits inf/NaN JSON)
    assert sg["axes"][0].get("annotation_arrows_pt", []) == []
    json.dumps(sg, allow_nan=False)
    plt.close(fig)
