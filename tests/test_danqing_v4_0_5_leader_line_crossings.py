"""Triad v4.0.5 Cycle-2 Co-Evolution Regression Tests (`danqing`: LEADER_LINE_CROSSING_DETECTED)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

import danqing  # noqa: E402
from danqing.mpl import extract_figure_canvas_manifest, savefig_verified  # noqa: E402
from danqing.visual_hygiene import audit_visual_bundle, detect_leader_line_crossings  # noqa: E402


def test_v4_0_5_version_consistency() -> None:
    root = Path(__file__).resolve().parent.parent
    assert danqing.__version__ == "4.0.10"
    assert json.loads((root / "plugin.json").read_text(encoding="utf-8"))["version"] == "4.0.10"
    assert 'version = "4.0.10"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version: "4.0.10"' in (root / "CITATION.cff").read_text(encoding="utf-8")


def test_detect_leader_line_crossings_geometry() -> None:
    # Crossing X pattern strictly interior
    crossed = [
        {"ax_index": 0, "artist_index": 0, "label": "#2", "xy_px": [100, 100], "xytext_px": [200, 200]},
        {"ax_index": 0, "artist_index": 1, "label": "#3", "xy_px": [100, 200], "xytext_px": [200, 100]},
    ]
    hits = detect_leader_line_crossings(crossed, endpoint_tol_px=3.0)
    assert len(hits) == 1
    assert hits[0]["rule_code"] == "LEADER_LINE_CROSSING_DETECTED"
    assert hits[0]["severity"] == "HIGH"
    assert hits[0]["evidence_tier"] == "TIER2_CONTEXTUAL_CANDIDATE_FOR_PRO_SEAT"
    assert hits[0]["intersection_px"] == [150.0, 150.0]

    # Parallel non-crossing segments
    parallel = [
        {"ax_index": 0, "artist_index": 0, "label": "#1", "xy_px": [100, 100], "xytext_px": [200, 100]},
        {"ax_index": 0, "artist_index": 1, "label": "#2", "xy_px": [100, 140], "xytext_px": [200, 140]},
    ]
    assert detect_leader_line_crossings(parallel, endpoint_tol_px=3.0) == []

    # Shared-origin fan-out (<= 3 px tolerance at endpoint) MUST be ignored
    fanout = [
        {"ax_index": 0, "artist_index": 0, "label": "A", "xy_px": [100, 100], "xytext_px": [180, 160]},
        {"ax_index": 0, "artist_index": 1, "label": "B", "xy_px": [102, 101], "xytext_px": [180, 40]},
    ]
    assert detect_leader_line_crossings(fanout, endpoint_tol_px=3.0) == []

    # Different axes MUST never cross-match
    diff_axes = [
        {"ax_index": 0, "artist_index": 0, "label": "#2", "xy_px": [100, 100], "xytext_px": [200, 200]},
        {"ax_index": 1, "artist_index": 0, "label": "#3", "xy_px": [100, 200], "xytext_px": [200, 100]},
    ]
    assert detect_leader_line_crossings(diff_axes, endpoint_tol_px=3.0) == []


def test_savefig_verified_and_audit_visual_catch_crossed_annotations(tmp_path: Path) -> None:
    fig_bad, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.scatter([2, 2], [2, 8])
    ax.annotate("#2", xy=(2, 2), xytext=(8, 8), fontsize=9, arrowprops={"arrowstyle": "->"})
    ax.annotate("#3", xy=(2, 8), xytext=(8, 2), fontsize=9, arrowprops={"arrowstyle": "->"})

    man_bad = extract_figure_canvas_manifest(fig_bad, target_width_in=6.0)
    assert len(man_bad["leader_line_segments"]) == 2
    assert any(h["rule_code"] == "LEADER_LINE_CROSSING_DETECTED" for h in man_bad["leader_line_crossing_hits"])

    with pytest.raises(ValueError, match="LEADER_LINE_CROSSING_DETECTED"):
        savefig_verified(fig_bad, tmp_path / "crossed_strict.png", target_width_in=6.0, strict=True)

    fdir = tmp_path / "figs"
    fdir.mkdir()
    savefig_verified(fig_bad, fdir / "crossed.png", target_width_in=6.0, strict=False, write_manifest=True)
    plt.close(fig_bad)

    rep_bad = audit_visual_bundle(figures_dir=fdir, serial=True)
    assert rep_bad["passed"] is False
    assert any(f["rule_code"] == "LEADER_LINE_CROSSING_DETECTED" for f in rep_bad["findings"])

    # Clean non-crossing fan-out figure passes leader-line check cleanly
    fig_ok, ax2 = plt.subplots(figsize=(6.0, 4.0))
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.scatter([2, 2], [2, 8])
    ax2.annotate("#2", xy=(2, 2), xytext=(8, 2), fontsize=9, arrowprops={"arrowstyle": "->"})
    ax2.annotate("#3", xy=(2, 8), xytext=(8, 8), fontsize=9, arrowprops={"arrowstyle": "->"})
    ax2.annotate("#4", xy=(2, 2), xytext=(8, 5), fontsize=9, arrowprops={"arrowstyle": "->"})
    man_ok = extract_figure_canvas_manifest(fig_ok, target_width_in=6.0)
    assert len(man_ok["leader_line_segments"]) == 3
    assert man_ok["leader_line_crossing_hits"] == []
    plt.close(fig_ok)
