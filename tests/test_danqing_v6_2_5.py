"""Regression tests for Danqing v6.2.5 (P2-1 tx_bb_pt_a isfinite guard inside annotation_arrows_pt)."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import pytest

import danqing
import danqing.scene_graph_v5 as sg_mod
from danqing.scene_graph_v5 import extract_scene_graph_v1


def test_v625_version_and_annotation_text_bbox_isfinite(monkeypatch: pytest.MonkeyPatch) -> None:
    assert danqing.__version__ == "6.2.5"
    fig, ax = plt.subplots(figsize=(3.2, 2.2), dpi=36.0)  # px_to_pt = 2.0
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ann = ax.annotate(
        "tx_ovf",
        xy=(1.0, 5.0),
        xytext=(8.0, 5.0),
        arrowprops={"arrowstyle": "->", "lw": 1.0},
    )
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    monkeypatch.setattr(ann, "get_window_extent", lambda **_kw: Bbox.from_extents(0.0, 0.0, 1e308, 10.0))
    monkeypatch.setattr(sg_mod, "_ensure_renderer", lambda _f: rend)
    sg = extract_scene_graph_v1(fig, output_file="ann_tx_ovf.png")
    assert sg["axes"][0].get("annotation_arrows_pt", []) == []
    json.dumps(sg, allow_nan=False)
    plt.close(fig)
