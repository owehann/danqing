"""Tests for P5 Visual, Statistical Graphics & Projected Typography Forensics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

import danqing.mpl as dqmpl
from danqing.certificate import (
    ALLOWED_DEFECT_CATEGORIES,
    DEFECT_TICKET_SCHEMA_VERSION,
    canonical_payload_sha256,
)
from danqing.cli import main as cli_main
from danqing.visual_hygiene import (
    audit_microscopy_luminance,
    audit_plotting_script,
    check_figure_collisions,
    check_uncropped_multipanel_raster,
)


def _save_solid_png(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (96, 96)) -> None:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = rgb
    Image.fromarray(arr, mode="RGB").save(path)


def _save_textured_brightfield_png(
    path: Path,
    *,
    tissue_l: float,
    margin_frac_each_side: float = 0.05,
    size: tuple[int, int] = (160, 120),
) -> None:
    """Create a deterministic textured brightfield-like raster with controllable foreground L and margins."""
    h, w = size[1], size[0]
    yy, xx = np.mgrid[0:h, 0:w]
    arr = np.full((h, w, 3), 252.0, dtype=np.float64)
    left_m = int(round(w * margin_frac_each_side))
    right_m = w - left_m
    top_m = max(4, int(round(h * 0.08)))
    bot_m = h - top_m

    # Textured foreground region with deterministic nuclei/stroma modulation (IQR >= 12)
    mod = 24.0 * np.sin(0.35 * xx) * np.cos(0.35 * yy) + 12.0 * np.sin(0.9 * xx + 0.4 * yy)
    fg = np.clip(tissue_l + mod, 5.0, 238.0)
    arr[top_m:bot_m, left_m:right_m, 0] = np.clip(fg[top_m:bot_m, left_m:right_m] + 6.0, 0.0, 240.0)
    arr[top_m:bot_m, left_m:right_m, 1] = np.clip(fg[top_m:bot_m, left_m:right_m] - 5.0, 0.0, 240.0)
    arr[top_m:bot_m, left_m:right_m, 2] = np.clip(fg[top_m:bot_m, left_m:right_m] + 4.0, 0.0, 240.0)
    Image.fromarray(np.rint(arr).astype(np.uint8), mode="RGB").save(path)


def test_p5_script_typography_and_statistical_graphics_gates(tmp_path: Path) -> None:
    # 1. Clean publication script with selective Nature bold hierarchy & standard bio/math tokens
    clean_py = tmp_path / "clean_plot.py"
    clean_py.write_text(
        """
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
fig, ax = plt.subplots(figsize=(9.2, 5.0))
ax.bar(["H0", "H1", "M1", "M2", "C1q", "D1"], [20, 45, 60, 75, 82, 90])
ax.set_title("Effect Size (A ∥ B ⇒ C ⊕ D ⊥ E)", fontsize=10.5, fontweight="bold")
ax.set_xlabel("Cohort Group", fontsize=9.5, fontweight="bold")
ax.set_ylabel("Response Rate (%)", fontsize=9.5, fontweight="bold")
ax.set_ylim(0, 105)
ax.set_yticks([0, 25, 50, 75, 100])
ax.tick_params(labelsize=8.2)
ax.text(0.1, 80, "n = 24", fontsize=8.5, fontweight="normal")
ax.text(1.1, 80, "q = 0.01", fontsize=8.5, fontweight="normal")
ax.legend(["Arm A"], fontsize=8.2)
""",
        encoding="utf-8",
    )
    rep_clean = audit_plotting_script(clean_py, target_width_in=9.2)
    assert rep_clean["passed"] is True
    assert rep_clean["verdict"] == "VISUAL-CLEAN"
    assert rep_clean["findings"] == []

    # 2. Clean polar plot with explicit set_rlim and clean Cleveland dot plot with zoomed positive range
    clean_polar = tmp_path / "clean_polar_dot.py"
    clean_polar.write_text(
        """
import matplotlib.pyplot as plt
fig = plt.figure(figsize=(8.0, 4.0))
ax1 = fig.add_subplot(121, projection="polar")
ax1.set_rlim(-1.0, 1.0)
ax2 = fig.add_subplot(122)
ax2.scatter([1, 2], [0.82, 0.91])
ax2.set_ylim(0.75, 1.0)
""",
        encoding="utf-8",
    )
    assert audit_plotting_script(clean_polar)["passed"] is True

    # 3. Violations: projected font collapse, bold overload, nonzero bar baseline, >100% axis, polar missing rlim,
    #    Arial-first math tofu, and internal audit vocabulary leakage
    bad_py = tmp_path / "bad_plot.py"
    bad_py.write_text(
        """
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
fig, ax = plt.subplots(figsize=(18.4, 8.0))
ax.bar([0, 1], [82, 91])
ax.set_ylim(75, 120)
ax.set_ylabel("Positive Rate (%)")
ax.set_title("Kill-Shot (Honest) ⇒ Check", fontsize=12.0, fontweight="bold")
ax.set_xlabel("Prosecutor Clean7", fontsize=11.0, fontweight="bold")
ax.text(0.2, 85, "Admissible", fontsize=10.0, fontweight="bold")
ax.text(0.4, 88, "Honest Limitations", fontsize=10.0, fontweight="bold")
ax.text(0.6, 90, "Anti-Leniency", fontsize=10.0, fontweight="bold")
ax2 = fig.add_subplot(122, projection="polar")
ax2.plot([0, 1], [0.5, 0.8])
""",
        encoding="utf-8",
    )
    rep_bad = audit_plotting_script(bad_py, target_width_in=9.2)
    assert rep_bad["passed"] is False
    assert rep_bad["verdict"] == "VISUAL-REJECTED"
    codes = {f["rule_code"] for f in rep_bad["findings"]}
    assert "PROJECTED_FONT_FLOOR" in codes
    assert "BOLD_OVERLOAD" in codes
    assert "NONZERO_BAR_BASELINE_TRAP" in codes
    assert "IMPOSSIBLE_PERCENT_AXIS_BOUND" in codes
    assert "POLAR_SIGNED_RADIUS_INVERSION" in codes
    assert "ARIAL_FIRST_MATH_TOFU_TRAP" in codes
    assert "INTERNAL_AUDIT_VOCABULARY_IN_PLOT" in codes


def test_p5_live_figure_collision_detector() -> None:
    # 1. Clean figure: scatter in lower-left, legend in upper-right, contained rounded card
    fig_ok, ax_ok = plt.subplots(figsize=(5.5, 4.0), dpi=100)
    ax_ok.scatter([0.1, 0.2, 0.25], [0.1, 0.2, 0.15], s=36, label="Cluster A")
    ax_ok.set_xlim(0.0, 1.0)
    ax_ok.set_ylim(0.0, 1.0)
    ax_ok.legend(loc="upper right")
    card = FancyBboxPatch((0.55, 0.10), 0.35, 0.22, boxstyle="round,pad=0.02", facecolor="#F8FAFC")
    ax_ok.add_patch(card)
    ax_ok.text(0.725, 0.21, "OK", ha="center", va="center", fontsize=9)
    res_ok = dqmpl.check_figure_collisions(fig_ok, min_pad_px=2.0)
    plt.close(fig_ok)
    assert res_ok["passed"] is True
    assert res_ok["collision_count"] == 0

    # 2. Text vs Text overlap & Card text overflow & Legend vs Bar overlap
    fig_bad, ax_bad = plt.subplots(figsize=(4.5, 3.5), dpi=100)
    ax_bad.bar([0, 1], [0.8, 0.9], width=0.6, label="Group A")
    ax_bad.set_ylim(0.0, 1.0)
    ax_bad.legend(loc="upper center")
    ax_bad.text(0.2, 0.5, "Overlapping Label One", fontsize=11)
    ax_bad.text(0.22, 0.5, "Overlapping Label Two", fontsize=11)
    small_card = FancyBboxPatch((0.45, 0.15), 0.12, 0.10, boxstyle="round,pad=0.01")
    ax_bad.add_patch(small_card)
    ax_bad.text(0.51, 0.20, "Very Long Overflowing Card Text String", ha="center", va="center", fontsize=10)
    res_bad = check_figure_collisions(fig_bad, min_pad_px=2.0)
    plt.close(fig_bad)
    assert res_bad["passed"] is False
    bad_codes = {c["rule_code"] for c in res_bad["collisions"]}
    assert "TEXT_COLLISION" in bad_codes
    assert "CARD_TEXT_OVERFLOW" in bad_codes
    assert "LEGEND_DATA_COLLISION" in bad_codes

    # 3. PolarAxes title collision vs clean PolarAxes title
    fig_pol_bad = plt.figure(figsize=(3.5, 3.5), dpi=100)
    ax_p_bad = fig_pol_bad.add_subplot(111, projection="polar")
    ax_p_bad.set_rlim(0, 1)
    ax_p_bad.set_title("Colliding Polar Title", pad=-4, fontsize=12)
    res_pol_bad = check_figure_collisions(fig_pol_bad, min_pad_px=2.0)
    plt.close(fig_pol_bad)
    assert any(c["rule_code"] == "POLAR_TITLE_COLLISION" for c in res_pol_bad["collisions"])

    fig_pol_ok = plt.figure(figsize=(4.0, 4.0), dpi=100)
    ax_p_ok = fig_pol_ok.add_subplot(111, projection="polar")
    ax_p_ok.set_rlim(0, 1)
    ax_p_ok.set_title("Clean Polar Title", pad=18, fontsize=11)
    fig_pol_ok.subplots_adjust(top=0.82)
    res_pol_ok = check_figure_collisions(fig_pol_ok, min_pad_px=2.0)
    plt.close(fig_pol_ok)
    assert res_pol_ok["passed"] is True

    # 4. PathCollection dot, LineCollection errorbar, Colorbar, and x-ticklabel collisions
    fig_ext, ax_ext = plt.subplots(figsize=(3.2, 2.8), dpi=100)
    sc = ax_ext.scatter([0.2, 0.5, 0.8], [0.5, 0.5, 0.5], c=[1.0, 2.0, 3.0], s=140)
    ax_ext.errorbar([0.5], [0.5], yerr=[0.3], fmt="none", ecolor="#000000")
    cbar = fig_ext.colorbar(sc, ax=ax_ext)
    ax_ext.set_xticks([0.2, 0.23, 0.8])
    ax_ext.set_xticklabels(["LongCategoryLabelA", "LongCategoryLabelB", "ShortC"], fontsize=10)
    ax_ext.text(0.5, 0.5, "DotAndErrHit", ha="center", va="center", fontsize=10)
    fig_ext.text(0.92, 0.5, "HitsColorbar", ha="center", va="center", fontsize=11)
    _ = cbar
    res_ext = check_figure_collisions(fig_ext, min_pad_px=2.0)
    plt.close(fig_ext)
    ext_codes = {c["rule_code"] for c in res_ext["collisions"]}
    assert "TICKLABEL_COLLISION" in ext_codes
    assert "TEXT_DATA_COLLISION" in ext_codes
    assert "COLORBAR_TEXT_COLLISION" in ext_codes


def test_p5_microscopy_luminance_iqr_guard_and_blank_margins(tmp_path: Path) -> None:
    # 1. Flat solid vector fill (#8F72B5 and dark #3A2558) must NEVER trigger microscopy false alarms
    flat_violet = tmp_path / "flat_violet.png"
    flat_dark = tmp_path / "flat_dark.png"
    _save_solid_png(flat_violet, (0x8F, 0x72, 0xB5))
    _save_solid_png(flat_dark, (0x3A, 0x25, 0x58))
    flat_rep = audit_microscopy_luminance([flat_violet, flat_dark])
    assert flat_rep["passed"] is True
    assert all(e["skipped_non_photographic"] is True for e in flat_rep["evaluated_images"])

    # 2. Smooth continuous brightfield panels pass
    bf_a = tmp_path / "bf_a.png"
    bf_b = tmp_path / "bf_b.png"
    _save_textured_brightfield_png(bf_a, tissue_l=148.0, margin_frac_each_side=0.06)
    _save_textured_brightfield_png(bf_b, tissue_l=155.0, margin_frac_each_side=0.06)
    bf_ok = audit_microscopy_luminance([bf_a, bf_b])
    assert bf_ok["passed"] is True

    # 3. Darkened panel + adjacent jump fail
    bf_dark = tmp_path / "bf_dark.png"
    _save_textured_brightfield_png(bf_dark, tissue_l=68.0, margin_frac_each_side=0.06)
    bf_bad = audit_microscopy_luminance([bf_a, bf_dark])
    assert bf_bad["passed"] is False
    bf_codes = {f["rule_code"] for f in bf_bad["findings"]}
    assert "MICROSCOPY_LOW_LUMINANCE" in bf_codes
    assert "MICROSCOPY_LUMINANCE_DISCONTINUITY" in bf_codes

    # 4. Tight crop passes vs uncropped wide blank lateral margin fails
    m_ok = check_uncropped_multipanel_raster(bf_a, max_blank_frac=0.35)
    assert m_ok["passed"] is True
    wide_blank = tmp_path / "wide_blank.png"
    _save_textured_brightfield_png(wide_blank, tissue_l=148.0, margin_frac_each_side=0.25)
    m_bad = check_uncropped_multipanel_raster(wide_blank, max_blank_frac=0.35)
    assert m_bad["passed"] is False
    assert m_bad["findings"][0]["rule_code"] == "UNCROPPED_MULTIPANEL_RASTER"


def test_p5_cli_audit_visual_and_contract_e_tickets_and_mpl_hook(tmp_path: Path, capsys) -> None:
    rc_math = dqmpl.get_rcparams(preset="cns_clean", column="single", math_unicode=True)
    assert rc_math["font.sans-serif"][0] == "DejaVu Sans"

    clean_py = tmp_path / "ok.py"
    clean_py.write_text(
        "import matplotlib.pyplot as plt\nfig, ax = plt.subplots(figsize=(9.2, 4.0))\nax.set_title('OK', fontsize=10, fontweight='bold')\n",
        encoding="utf-8",
    )
    ok_img = tmp_path / "ok_panel.png"
    _save_textured_brightfield_png(ok_img, tissue_l=150.0, margin_frac_each_side=0.05)

    out_json = tmp_path / "visual_ok.json"
    rc_ok = cli_main(
        [
            "audit-visual",
            "--scripts",
            str(clean_py),
            "--images",
            str(ok_img),
            "--target-width-in",
            "9.2",
            "--output",
            str(out_json),
            "--fail-on-anomaly",
        ]
    )
    assert rc_ok == 0
    rep_ok = json.loads(capsys.readouterr().out)
    assert rep_ok["verdict"] == "VISUAL-CLEAN"
    assert out_json.is_file()

    bad_py = tmp_path / "bad.py"
    bad_py.write_text(
        "import matplotlib.pyplot as plt\nfig, ax = plt.subplots(figsize=(9.2, 4.0))\nax.bar([0, 1], [10, 20])\nax.set_ylim(5, 25)\n",
        encoding="utf-8",
    )
    tkt_path = tmp_path / "visual_tickets.json"
    rc_bad = cli_main(
        [
            "audit-visual",
            "--scripts",
            str(bad_py),
            "--emit-defect-tickets",
            str(tkt_path),
            "--fail-on-anomaly",
        ]
    )
    assert rc_bad == 1
    rep_bad = json.loads(capsys.readouterr().out)
    assert rep_bad["verdict"] == "VISUAL-REJECTED"

    tkt_bundle = json.loads(tkt_path.read_text("utf-8"))
    assert tkt_bundle["schema_version"] == DEFECT_TICKET_SCHEMA_VERSION == "suite.defect_ticket.v1.1"
    assert tkt_bundle["ticket_bundle_sha256"] == canonical_payload_sha256(tkt_bundle)
    assert "/Users/" not in json.dumps(tkt_bundle)
    assert len(tkt_bundle["tickets"]) >= 1
    for tkt in tkt_bundle["tickets"]:
        assert tkt["category"] in ALLOWED_DEFECT_CATEGORIES
        assert tkt["source_pillar"] == "danqing"
