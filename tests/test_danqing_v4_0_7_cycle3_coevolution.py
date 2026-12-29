"""Triad v4.0.7 Cycle-3 Co-Evolution Regression Tests (`danqing`: log-scale spine bisection + BH_* aliases)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import danqing
from danqing.mpl import extract_figure_canvas_manifest
from danqing.visual_hygiene import audit_plotting_script, audit_visual_bundle


def test_v4_0_7_version_consistency() -> None:
    root = Path(__file__).resolve().parents[1]
    assert danqing.__version__ == "4.0.10"
    assert json.loads((root / "plugin.json").read_text(encoding="utf-8"))["version"] == "4.0.10"
    assert 'version = "4.0.10"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version: "4.0.10"' in (root / "CITATION.cff").read_text(encoding="utf-8")


def test_mpl_canvas_records_default_linear_and_log_scales() -> None:
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(6.0, 3.0), dpi=100)
    ax_lin.plot([1, 2, 3], [1, 4, 9])
    ax_log.plot([0.00546, 0.05, 0.5], [43.7, 12.0, 2.0], marker="o")
    ax_log.set_xscale("log")
    ax_log.set_yscale("log")
    ax_log.set_xlim(0.0020, 1.45)
    ax_log.set_ylim(0.04, 180.0)
    manifest = extract_figure_canvas_manifest(fig)
    plt.close(fig)
    ags = manifest["axes_geometries"]
    assert ags[0]["xscale"] == "linear" and ags[0]["yscale"] == "linear"
    assert ags[1]["xscale"] == "log" and ags[1]["yscale"] == "log"


def test_spine_marker_bisection_log_scale_projection(tmp_path: Path) -> None:
    fig_dir = tmp_path / "figs"
    fig_dir.mkdir()
    # S06 real geometry: (0.00546, 43.7) on log x=[0.0020, 1.45], y=[0.04, 180.0]
    # Visually ~15.3% inside left spine (~28.3 pt on 10in * 0.258 bbox), NOT 0.44 pt!
    png_ok = fig_dir / "S06_log_ok.png"
    Image.new("RGB", (300, 155), (255, 255, 255)).save(png_ok)
    canvas_ok = {
        "output_file": "S06_log_ok.png",
        "fig_width_in": 10.0,
        "fig_height_in": 5.15,
        "axes_geometries": [
            {
                "ax_index": 2,
                "bbox": [0.558, 0.168, 0.258, 0.252],
                "xlim": [0.002, 1.45],
                "ylim": [0.04, 180.0],
                "xscale": "log",
                "yscale": "log",
                "line_series": [
                    {
                        "marker": "o",
                        "points": [[0.005462152235141044, 43.665690491443215], [0.05, 10.0]],
                    }
                ],
                "scatter_series": [],
                "bar_series": [],
            }
        ],
    }
    (fig_dir / "S06_log_ok.png.canvas.json").write_text(json.dumps(canvas_ok), encoding="utf-8")
    rep_ok = audit_visual_bundle(figures_dir=fig_dir, serial=True)
    assert not any(h["rule_code"] == "SPINE_MARKER_BISECTION" for h in rep_ok["findings"])

    # Genuine bisection on log-x axis: x=0.00201 is 0.14 pt from left spine (0.002)
    png_ok.unlink()
    (fig_dir / "S06_log_ok.png.canvas.json").unlink()
    png_bad = fig_dir / "S06_log_bisect.png"
    Image.new("RGB", (300, 155), (255, 255, 255)).save(png_bad)
    canvas_bad = json.loads(json.dumps(canvas_ok))
    canvas_bad["output_file"] = "S06_log_bisect.png"
    canvas_bad["axes_geometries"][0]["line_series"][0]["points"] = [[0.00201, 43.67], [0.05, 10.0]]
    (fig_dir / "S06_log_bisect.png.canvas.json").write_text(json.dumps(canvas_bad), encoding="utf-8")
    rep_bad = audit_visual_bundle(figures_dir=fig_dir, serial=True)
    assert any(h["rule_code"] == "SPINE_MARKER_BISECTION" for h in rep_bad["findings"])


def test_fdr_label_bh_alias_recognition(tmp_path: Path) -> None:
    # Real R85 S12 pattern: BH_91 / BH_Family / BH_8 / OS_BH91_Firth
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    tbl_ok = ok_dir / "R85_C4A_clockB_all91_xmlw7_reconciled.tsv"
    tbl_ok.write_text(
        "Ratio_Name\tOS_P_Firth\tOS_BH91_Firth\tBH_Family\tBH_8\tBH_91\n"
        "TRAIL/M-CSF\t0.000337\t0.0307\t0.0307\t0.025\t0.0307\n",
        encoding="utf-8",
    )
    sc_ok = ok_dir / "build_s12.py"
    sc_ok.write_text(
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "def build_s12():\n"
        "    df = pd.read_csv('R85_C4A_clockB_all91_xmlw7_reconciled.tsv', sep='\\t')\n"
        "    fig, ax = plt.subplots()\n"
        "    ax.set_title('BH FDR < 0.05')\n",
        encoding="utf-8",
    )
    hits_ok = audit_plotting_script(sc_ok)["findings"]
    assert not any(h["rule_code"] == "FDR_LABEL_WITHOUT_PASSING_FDR_DATA" for h in hits_ok)

    # Non-p BH metadata columns (BH_method, BH_scope, BH_flag) MUST STILL fail when no real FDR col exists
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    tbl_meta_only = bad_dir / "raw_only_meta.tsv"
    tbl_meta_only.write_text(
        "Ratio_Name\tOS_P_Firth\tBH_method\tBH_scope\tBH_flag\n"
        "TRAIL/M-CSF\t0.000337\tBH\t91\tpass\n",
        encoding="utf-8",
    )
    sc_bad = bad_dir / "build_s12_bad.py"
    sc_bad.write_text(
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "def build_s12_bad():\n"
        "    df = pd.read_csv('raw_only_meta.tsv', sep='\\t')\n"
        "    fig, ax = plt.subplots()\n"
        "    ax.set_title('BH FDR < 0.05')\n",
        encoding="utf-8",
    )
    hits_bad = audit_plotting_script(sc_bad)["findings"]
    assert any(h["rule_code"] == "FDR_LABEL_WITHOUT_PASSING_FDR_DATA" for h in hits_bad)
