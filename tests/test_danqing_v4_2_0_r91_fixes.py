"""Danqing v5.0.0 R91 Visual Forensics & CLI Parity Tests."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "core") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "core"))

import danqing  # noqa: E402
from danqing.mpl import extract_figure_canvas_manifest  # noqa: E402
from danqing.svg_canvas_forensics import audit_svg_invisible_same_color_hatch, inspect_svg_canvas  # noqa: E402
from danqing.visual_forensics_v321 import audit_canvas_footnote_and_inference_labels, audit_script_v342_r27_iron_laws  # noqa: E402
from danqing.visual_hygiene import audit_visual_bundle  # noqa: E402


def test_version_pins_v4_2_0() -> None:
    assert danqing.__version__ == "5.4.0"
    assert json.loads((REPO_ROOT / "plugin.json").read_text(encoding="utf-8"))["version"] == "5.4.0"
    assert 'version = "5.4.0"' in (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version: "5.4.0"' in (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")


def test_cvd_deutan_unsafe_palette_wired_into_audit_visual_bundle(tmp_path: Path) -> None:
    # Classic red-green pair with low Machado deuteranopia deltaE2000 (< 7.0)
    svg_p = tmp_path / "bad_cvd.svg"
    svg_p.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="300pt" height="200pt" viewBox="0 0 300 200">'
        '<rect x="20" y="40" width="60" height="80" fill="#d64045"/>'
        '<rect x="100" y="40" width="60" height="80" fill="#2a9d4f"/>'
        '<rect x="180" y="40" width="60" height="80" fill="#9c6b2f"/>'
        '<text x="50" y="140" font-size="9pt">A</text>'
        '</svg>',
        encoding="utf-8",
    )
    rep = audit_visual_bundle(images=[svg_p], target_width_in=10.0)
    cvd_hits = [w for w in rep["findings"] if w["rule_code"] == "CVD_DEUTAN_UNSAFE_PALETTE"]
    assert cvd_hits, rep
    assert rep["passed"] is False
    assert cvd_hits[0]["severity"] == "HIGH"
    assert cvd_hits[0]["evidence_tier"] == "TIER1_HARD_BLOCK_PROVEN"


def test_invisible_same_color_hatch_svg_and_matplotlib(tmp_path: Path) -> None:
    # 1. SVG matching S13 white-on-white hatched diamond
    svg_bad = tmp_path / "s13_hatch.svg"
    svg_bad.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="200pt" height="200pt" viewBox="0 0 200 200">'
        '<defs><pattern id="h1" width="10" height="10" patternUnits="userSpaceOnUse">'
        '<rect x="0" y="0" width="10" height="10" fill="#ffffff"/>'
        '<path d="M 0 10 L 10 0" style="fill: #ffffff; stroke: #ffffff; stroke-width: 1.0"/>'
        '</pattern></defs>'
        '<path d="M 50 50 L 70 40 L 90 50 L 70 60 z" style="fill: url(#h1); stroke: #ffffff; stroke-width: 0.85"/>'
        '<text x="50" y="120" font-size="9pt">Val</text>'
        '</svg>',
        encoding="utf-8",
    )
    hits_bad = audit_svg_invisible_same_color_hatch(svg_bad)
    assert len(hits_bad) == 1 and hits_bad[0]["rule_code"] == "INVISIBLE_SAME_COLOR_HATCH"
    assert hits_bad[0]["severity"] == "HIGH"
    man = inspect_svg_canvas(svg_bad, target_width_in=6.0)
    assert any("INVISIBLE_SAME_COLOR_HATCH" in e for e in man["blocking_errors"])

    # Clean contrasting hatch -> 0 hits
    svg_ok = tmp_path / "ok_hatch.svg"
    svg_ok.write_text(
        svg_bad.read_text(encoding="utf-8").replace("stroke: #ffffff; stroke-width: 1.0", "stroke: #1b263b; stroke-width: 1.0"),
        encoding="utf-8",
    )
    assert audit_svg_invisible_same_color_hatch(svg_ok) == []

    # 2. Matplotlib runtime white-on-white hatched polygon
    fig, ax = plt.subplots(figsize=(4, 3))
    poly = mpatches.Polygon([(0.2, 0.2), (0.8, 0.2), (0.5, 0.8)], closed=True, facecolor="#FFFFFF", edgecolor="#FFFFFF", hatch="////")
    ax.add_patch(poly)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    man_mpl = extract_figure_canvas_manifest(fig, target_width_in=6.0)
    plt.close(fig)
    assert any(h["rule_code"] == "INVISIBLE_SAME_COLOR_HATCH" for h in man_mpl["stat_graphics_hits"])


def test_heatmap_missing_colorbar_with_clipping_and_footnote_bare_token(tmp_path: Path) -> None:
    import ast
    sc = tmp_path / "hm_no_cbar.py"
    src = (
        "import numpy as np\n"
        "import matplotlib.colors as mcolors\n"
        "import matplotlib.patches as mpatches\n"
        "def draw(ax, mat):\n"
        "    norm = mcolors.TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=2.0)\n"
        "    v = float(np.clip(mat[0, 0], -2.0, 2.0))\n"
        "    ax.add_patch(mpatches.Rectangle((0, 0), 1, 1, facecolor='#ff0000'))\n"
    )
    sc.write_text(src, encoding="utf-8")
    hits_hm = audit_script_v342_r27_iron_laws(src, ast.parse(src), sc)
    assert any(
        h["rule_code"] == "HEATMAP_MISSING_COLORBAR_WITH_CLIPPING" and h["severity"] == "WARNING"
        for h in hits_hm
    ), hits_hm

    # Bare row label '†CD8_TEM' MUST NOT satisfy footnote definition for 'CD8_TEM†'
    warns = audit_canvas_footnote_and_inference_labels(
        [
            {"text": "†CD8_TEM", "bbox_pt": [20, 120, 80, 130]},
            {"text": "CD8_TEM†", "bbox_pt": [20, 150, 80, 160]},
        ],
        max_h_pt=360.0,
        file_name="fn.svg",
    )
    assert any(w["rule_code"] == "UNDEFINED_FOOTNOTE_GLYPH" and w["glyph"] == "†" for w in warns), warns


def test_scan_slide_sentinels_cli_subcommand(tmp_path: Path) -> None:
    live = tmp_path / "live_thumbnails"
    live.mkdir()
    img = np.full((120, 200, 3), 255, dtype=np.uint8)
    img[20:100, 20:180] = 60
    Image.fromarray(img).save(live / "slide_01.png")
    proc = subprocess.run(
        [sys.executable, "-m", "danqing.cli", "scan-slide-sentinels", "--project-dir", str(tmp_path), "--json"],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO_ROOT / "core")},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    pay = json.loads(proc.stdout)
    assert pay["status"] == "SENTINELS-CLEAN"
    assert pay["slides_checked"] == 1
