"""Real-Matplotlib E2E & regression tests for Danqing v5.11.0 (R113 V4 P1-2/5/6, P2-2, COLORBAR_TITLE_TICK_COLLISION, LEADER_CROSSES_WHISKER_SHAFT)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CORE_DIR = Path(__file__).resolve().parent.parent / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import danqing  # noqa: E402
from danqing.mpl import savefig_verified  # noqa: E402
from danqing.rules import run_registered_visual_rules  # noqa: E402
from danqing.rules.geometry_physics_rules import (  # noqa: E402
    check_ci_whisker_buried_under_marker,
    check_colorbar_title_tick_collision,
    check_errorbar_or_whisker_spine_clipping,
    check_leader_crosses_whisker_shaft,
    check_text_halo_whisker_occlusion,
    check_text_or_halo_refline_or_whisker_occlusion,
)
from danqing.rules.legend_alignment_rules import (  # noqa: E402
    check_legend_diamond_aspect_parity,
    check_legend_hatch_phase_invisible_swatch,
)
from danqing.scene_graph_v5 import extract_scene_graph_v1  # noqa: E402
from danqing.visual_hygiene import audit_visual_bundle  # noqa: E402


def _canon_sha(obj: dict, skip_key: str) -> str:
    clean = {k: v for k, v in obj.items() if k not in (skip_key, "manifest_path")}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def test_version_5110():
    assert danqing.__version__ == "5.11.0"


def test_colorbar_title_tick_collision_real_mpl_pos_neg_and_legacy_svg(tmp_path: Path):
    # Positive: multi-line header "(±0.85)" pushed down onto "+0.85" tick
    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=120)
    im = ax.imshow(np.linspace(-0.85, 0.85, 16).reshape(4, 4), vmin=-0.85, vmax=0.85, cmap="RdBu_r")
    cax = fig.add_axes([0.78, 0.25, 0.03, 0.50])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([-0.85, 0.0, 0.85])
    cb.set_ticklabels(["−0.85", "0", "+0.85"])
    cax.set_title("Δρ\n(±0.85)", fontsize=9.0, pad=-3.0, loc="center")
    out_pos = tmp_path / "cb_pos.png"
    savefig_verified(fig, out_pos, target_width_in=6.0, strict=False, allow_p10_warnings=True)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(out_pos.with_suffix(".svg"), format="svg")
    sg_pos = extract_scene_graph_v1(fig, output_file=out_pos.name)
    sg_pos["_svg_path"] = str(out_pos.with_suffix(".svg"))
    plt.close(fig)

    assert len(sg_pos["colorbar_axes"]) == 1
    assert any(h["rule_code"] == "COLORBAR_TITLE_TICK_COLLISION" for h in check_colorbar_title_tick_collision(sg_pos))
    all_hits, executed = run_registered_visual_rules(sg_pos, stage="scene_graph")
    assert "COLORBAR_TITLE_TICK_COLLISION" in executed
    assert any(h["rule_code"] == "COLORBAR_TITLE_TICK_COLLISION" for h in all_hits)

    # Legacy SVG fallback (scene graph without colorbar_axes key)
    sg_legacy = dict(sg_pos)
    sg_legacy.pop("colorbar_axes", None)
    assert any(
        h["rule_code"] == "COLORBAR_TITLE_TICK_COLLISION" and h["source"] == "svg_fallback"
        for h in check_colorbar_title_tick_collision(sg_legacy)
    )

    # Negative: clean colorbar title with generous pad above ticks
    fig2, ax2 = plt.subplots(figsize=(6.0, 3.6), dpi=120)
    im2 = ax2.imshow(np.linspace(0.5, 2.6, 16).reshape(4, 4), vmin=0.5, vmax=2.6, cmap="viridis")
    cax2 = fig2.add_axes([0.78, 0.25, 0.03, 0.50])
    cb2 = fig2.colorbar(im2, cax=cax2)
    cb2.set_ticks([0.5, 1.5, 2.6])
    cax2.set_title("HR", fontsize=8.0, pad=10.0)
    out_neg = tmp_path / "cb_neg.png"
    savefig_verified(fig2, out_neg, target_width_in=6.0, strict=False, allow_p10_warnings=True)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig2.savefig(out_neg.with_suffix(".svg"), format="svg")
    sg_neg = extract_scene_graph_v1(fig2, output_file=out_neg.name)
    sg_neg["_svg_path"] = str(out_neg.with_suffix(".svg"))
    plt.close(fig2)

    assert check_colorbar_title_tick_collision(sg_neg) == []
    sg_neg_leg = dict(sg_neg)
    sg_neg_leg.pop("colorbar_axes", None)
    assert check_colorbar_title_tick_collision(sg_neg_leg) == []


def test_leader_crosses_whisker_shaft_real_mpl_pos_and_slopegraph_neg(tmp_path: Path):
    # Positive: callout leader from point #1 crosses point #2's vertical whisker shaft
    fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=120)
    ax.errorbar([1.0, 1.15], [2.0, 1.9], yerr=[[0.8, 0.8], [0.8, 0.8]], fmt="o", markersize=5, lw=1.5, color="#157F76")
    ax.text(1.75, 2.45, "Group #1", fontsize=8.0, va="center")
    ax.plot([1.0, 1.73], [2.0, 2.45], lw=1.0, color="#157F76")
    ax.set_xlim(0.7, 2.3)
    ax.set_ylim(0.8, 3.2)
    out_pos = tmp_path / "ldr_pos.png"
    savefig_verified(fig, out_pos, target_width_in=5.5, strict=False, allow_p10_warnings=True)
    sg_pos = extract_scene_graph_v1(fig, output_file=out_pos.name)
    plt.close(fig)

    hits_pos = check_leader_crosses_whisker_shaft(sg_pos)
    assert len(hits_pos) >= 1 and hits_pos[0]["rule_code"] == "LEADER_CROSSES_WHISKER_SHAFT"

    # Negative A: paired patient slopegraph (20 diagonal lines connecting two plotted points) + summary whisker
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.6), dpi=120)
    rng = np.random.default_rng(7)
    y0 = rng.uniform(1.0, 2.5, size=20)
    y1 = rng.uniform(1.0, 2.5, size=20)
    for a, b in zip(y0, y1):
        ax2.plot([0.0, 1.0], [a, b], lw=0.8, color="#64748B", alpha=0.6)
    ax2.scatter([0.0] * 20 + [1.0] * 20, list(y0) + list(y1), s=10, color="#03427F")
    ax2.errorbar([0.5], [1.75], yerr=[[0.6], [0.6]], fmt="s", lw=1.5, color="#D64045")
    out_neg = tmp_path / "slope_neg.png"
    savefig_verified(fig2, out_neg, target_width_in=5.5, strict=False, allow_p10_warnings=True)
    sg_neg = extract_scene_graph_v1(fig2, output_file=out_neg.name)
    plt.close(fig2)

    assert check_leader_crosses_whisker_shaft(sg_neg) == []


def test_v4_p1_5_sibling_whisker_rules_skip_transparent_and_leader_entries():
    for ghost in (
        {"orientation": "h", "p0_pt": [10.0, 20.0], "p1_pt": [30.0, 20.0], "hits_spine_lim": True, "side": "left", "alpha": 0.0, "is_leader": False, "role": "whisker"},
        {"orientation": "h", "p0_pt": [10.0, 20.0], "p1_pt": [30.0, 20.0], "hits_spine_lim": True, "side": "left", "alpha": 1.0, "is_leader": True, "role": "whisker"},
        {"orientation": "h", "p0_pt": [10.0, 20.0], "p1_pt": [30.0, 20.0], "hits_spine_lim": True, "side": "left", "alpha": 1.0, "is_leader": False, "role": "leader"},
    ):
        scene = {
            "output_file": "ghost.png",
            "axes": [
                {
                    "axes_index": 0,
                    "axes_bbox_pt": [0.0, 0.0, 100.0, 100.0],
                    "whisker_segments_pt": [ghost],
                    "plotted_points": [{"x_pt": 20.0, "y_pt": 20.0, "r_pt": 15.0, "from_curve": False}],
                    "text_nodes": [
                        {"role": "axes_text", "text": "LBL", "bbox_pt": [12.0, 16.0, 28.0, 24.0], "has_bbox": True, "bbox_alpha": 1.0, "bbox_facecolor_hex": "#FFFFFF", "color_hex": "#000000"},
                        {"role": "axes_text", "text": "UNB", "bbox_pt": [12.0, 16.0, 28.0, 24.0], "has_bbox": False, "color_hex": "#000000"},
                    ],
                }
            ],
        }
        assert check_errorbar_or_whisker_spine_clipping(scene) == []
        assert check_text_halo_whisker_occlusion(scene) == []
        assert check_text_or_halo_refline_or_whisker_occlusion(scene) == []
        assert check_ci_whisker_buried_under_marker(scene) == []


def test_v4_p1_6_tiny_thick_bordered_and_concave_star_swatches_no_fp(tmp_path: Path):
    svg_p = tmp_path / "swatch_edge.svg"
    svg_p.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<defs><pattern id="h1" patternUnits="userSpaceOnUse" width="10" height="10">'
        '<path d="M 0 5 L 10 5" style="stroke:#000000;stroke-width:0.5"/>'
        '</pattern></defs>'
        '<g id="axes_1"><g id="legend_1">'
        # Tiny thick-bordered square: w=2.0, h=2.0, sw=1.0 -> min(w,h)=2.0 <= 2.2 -> skip!
        '<g id="patch_tiny"><path d="M 10 10 L 12 10 L 12 12 L 10 12 Z" style="fill:url(#h1);stroke:#000000;stroke-width:1.0"/></g>'
        # Concave 5-pointed star polygon -> non-convex -> skip!
        '<g id="patch_star"><path d="M 40 20 L 42 27 L 49 27 L 43 31 L 45 38 L 40 34 L 35 38 L 37 31 L 31 27 L 38 27 Z" style="fill:url(#h1);stroke:#000000;stroke-width:0.4"/></g>'
        '</g></g></svg>',
        encoding="utf-8",
    )
    assert check_legend_hatch_phase_invisible_swatch({"_svg_path": str(svg_p), "output_file": "swatch_edge.png"}) == []


def test_v4_p2_2_legend_diamond_svg_fallback_scaled_no_duplicate(tmp_path: Path):
    # SVG viewBox 720x360 (10x5 in) rendered at target_width_in=5.0 -> scale=0.5!
    svg_p = tmp_path / "dm_scaled.svg"
    # Diamond center at SVG (200, 160) -> MPL y-up unscaled (200, 200) -> scaled 0.5x = (100, 100)
    svg_p.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360">'
        '<g id="axes_1"><g id="legend_1">'
        '<path d="M 200 154 L 212 160 L 200 166 L 188 160 Z" style="fill:#157F76"/>'
        '</g></g></svg>',
        encoding="utf-8",
    )
    scene = {
        "output_file": "dm_scaled.png",
        "target_width_in": 5.0,
        "scale_factor": 0.5,
        "_svg_path": str(svg_p),
        "axes": [
            {
                "axes_index": 0,
                "legend_handles": [
                    {
                        "label": "REML",
                        "marker": "D",
                        "marker_aspect_ratio": 2.0,
                        "diamond_bbox_pt": [94.0, 97.0, 106.0, 103.0],
                    }
                ],
            }
        ],
    }
    hits = check_legend_diamond_aspect_parity(scene)
    # Must fire EXACTLY once (matched live handle), NOT twice!
    assert len(hits) == 1


def test_v4_p1_2_cert_child_canvas_manifest_strict_passed_and_hit_arrays(tmp_path: Path):
    png = tmp_path / "panel_a.png"
    # Minimal valid PNG bytes
    fig, ax = plt.subplots(figsize=(2.0, 2.0), dpi=72)
    ax.plot([0, 1], [0, 1])
    fig.savefig(png, dpi=72)
    plt.close(fig)
    png_sha = hashlib.sha256(png.read_bytes()).hexdigest()

    # Child manifest 1: valid SHA, strict_passed=False -> MUST fail!
    child1 = tmp_path / "child_fail.canvas.json"
    cm1 = {"schema_version": "danqing.canvas_manifest.v2.0", "output_sha256": png_sha, "strict_passed": False}
    cm1["manifest_sha256"] = _canon_sha(cm1, "manifest_sha256")
    child1.write_text(json.dumps(cm1), encoding="utf-8")

    # Child manifest 2: valid SHA, strict_passed=True, non-empty stat_graphics_hits -> MUST fail!
    child2 = tmp_path / "child_hit.canvas.json"
    cm2 = {
        "schema_version": "danqing.canvas_manifest.v2.0",
        "output_sha256": png_sha,
        "strict_passed": True,
        "stat_graphics_hits": [{"rule_code": "NONZERO_BAR_BASELINE", "severity": "CRITICAL"}],
    }
    cm2["manifest_sha256"] = _canon_sha(cm2, "manifest_sha256")
    child2.write_text(json.dumps(cm2), encoding="utf-8")

    cert = {
        "schema_version": "danqing.fidelity_certificate.v1.0",
        "danqing_version": "5.11.0",
        "modality": "figure",
        "inputs": [
            {"role": "canvas_manifest", "path": child1.name, "sha256": hashlib.sha256(child1.read_bytes()).hexdigest()},
            {"role": "canvas_manifest", "path": child2.name, "sha256": hashlib.sha256(child2.read_bytes()).hexdigest()},
        ],
        "outputs": [{"role": "output", "path": png.name, "sha256": png_sha, "bytes": png.stat().st_size}],
        "gates": {"g1_provenance": {"passed": True}},
        "all_gates_passed": True,
    }
    cert["certificate_sha256"] = _canon_sha(cert, "certificate_sha256")
    Path(f"{png}.cert.json").write_text(json.dumps(cert), encoding="utf-8")

    rep = audit_visual_bundle(figures_dir=tmp_path)
    codes = {f["rule_code"] for f in rep["findings"]}
    assert "CANVAS_MANIFEST_FAILED" in codes
    assert "NONZERO_BAR_BASELINE" in codes
    assert rep["passed"] is False
