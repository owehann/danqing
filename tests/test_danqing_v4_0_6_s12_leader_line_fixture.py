"""Triad v4.0.6 Cycle-2B Regression Tests (`danqing`: S12 real CTACK/M-CSF vs M-CSF/MIP-1a leader-line fixture)."""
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


def test_v4_0_6_version_consistency() -> None:
    root = Path(__file__).resolve().parent.parent
    assert danqing.__version__ == "4.0.10"
    assert json.loads((root / "plugin.json").read_text(encoding="utf-8"))["version"] == "4.0.10"
    assert 'version = "4.0.10"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version: "4.0.10"' in (root / "CITATION.cff").read_text(encoding="utf-8")


def _build_s12_forest_figure(*, swapped_clean: bool) -> plt.Figure:
    """Reproduce real S12 geometry: #2 CTACK/M-CSF (log2HR=-1.35) vs #3 M-CSF/MIP-1a (log2HR=+1.09)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.22, top=0.92)
    ax.set_xlim(-3.4, 3.2)
    ax.set_ylim(0.0, 3.2)
    ax.axvline(0.0, color="#64748B", linestyle="--", linewidth=0.8)
    ax.plot([-1.60, -1.11], [2.0, 2.0], color="#2B59C3", lw=1.2, zorder=3)
    ax.plot([0.87, 1.35], [1.0, 1.0], color="#D64045", lw=1.2, zorder=3)
    ax.scatter([-1.35, 1.09], [2.0, 1.0], color=["#2B59C3", "#D64045"], s=42, zorder=4)

    if not swapped_clean:
        # Pre-fix crossed layout: #2 (-1.35, 2.0) -> right (+1.38, 0.70) (below #3 row)
        # crosses #3 (+1.09, 1.0) -> left (-1.72, 1.85) (below #2 row) strictly inside the plot.
        ax.annotate(
            "#2 CTACK/M-CSF",
            xy=(-1.35, 2.0),
            xytext=(1.38, 0.70),
            fontsize=8.5,
            va="center",
            arrowprops={"arrowstyle": "-", "lw": 0.9, "color": "#2B59C3"},
        )
        ax.annotate(
            "#3 M-CSF/MIP-1a",
            xy=(1.09, 1.0),
            xytext=(-1.72, 1.85),
            fontsize=8.5,
            va="center",
            ha="right",
            arrowprops={"arrowstyle": "-", "lw": 0.9, "color": "#D64045"},
        )
    else:
        # Post-fix swapped layout: each label sits cleanly outside its point & CI band
        ax.annotate(
            "#2 CTACK/M-CSF",
            xy=(-1.35, 2.0),
            xytext=(-1.72, 2.35),
            fontsize=8.5,
            va="bottom",
            ha="right",
            arrowprops={"arrowstyle": "-", "lw": 0.9, "color": "#2B59C3"},
        )
        ax.annotate(
            "#3 M-CSF/MIP-1a",
            xy=(1.09, 1.0),
            xytext=(1.46, 0.65),
            fontsize=8.5,
            va="top",
            arrowprops={"arrowstyle": "-", "lw": 0.9, "color": "#D64045"},
        )
    ax.set_xlabel("log2(HR) (95% CI)")
    ax.set_yticks([1.0, 2.0])
    ax.set_yticklabels(["Rank #3", "Rank #2"])
    return fig


def test_s12_real_geometry_crossing_before_swap_and_clean_after_swap(tmp_path: Path) -> None:
    fig_bad = _build_s12_forest_figure(swapped_clean=False)
    man_bad = extract_figure_canvas_manifest(fig_bad, target_width_in=6.4)
    assert len(man_bad["leader_line_segments"]) == 2
    hits_bad = man_bad["leader_line_crossing_hits"]
    assert len(hits_bad) == 1
    assert hits_bad[0]["rule_code"] == "LEADER_LINE_CROSSING_DETECTED"
    assert hits_bad[0]["severity"] == "HIGH"
    assert detect_leader_line_crossings(man_bad["leader_line_segments"], endpoint_tol_px=3.0) == hits_bad

    with pytest.raises(ValueError, match="LEADER_LINE_CROSSING_DETECTED"):
        savefig_verified(fig_bad, tmp_path / "s12_crossed_strict.png", target_width_in=6.4, strict=True)

    bad_dir = tmp_path / "bad_figs"
    bad_dir.mkdir()
    savefig_verified(fig_bad, bad_dir / "s12_crossed.png", target_width_in=6.4, strict=False, write_manifest=True)
    plt.close(fig_bad)

    rep_bad = audit_visual_bundle(figures_dir=bad_dir, serial=True)
    assert rep_bad["passed"] is False
    assert any(f["rule_code"] == "LEADER_LINE_CROSSING_DETECTED" for f in rep_bad["findings"])

    fig_ok = _build_s12_forest_figure(swapped_clean=True)
    man_ok = extract_figure_canvas_manifest(fig_ok, target_width_in=6.4)
    assert len(man_ok["leader_line_segments"]) == 2
    assert man_ok["leader_line_crossing_hits"] == []

    ok_dir = tmp_path / "ok_figs"
    ok_dir.mkdir()
    savefig_verified(fig_ok, ok_dir / "s12_swapped.png", target_width_in=6.4, strict=False, write_manifest=True)
    plt.close(fig_ok)

    rep_ok = audit_visual_bundle(figures_dir=ok_dir, serial=True)
    assert not any(f["rule_code"] == "LEADER_LINE_CROSSING_DETECTED" for f in rep_ok["findings"])
