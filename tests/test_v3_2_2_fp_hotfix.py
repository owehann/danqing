"""Bidirectional regression tests for Danqing v3.2.2 DOMINANT_CLASS_CRUSH cross-unit hotfix."""
from __future__ import annotations

from pathlib import Path

import danqing
from danqing.visual_hygiene import audit_plotting_script, audit_r_plotting_script


def test_v3_2_2_version() -> None:
    assert danqing.__version__ == "4.0.10"


def test_v3_2_2_dominant_class_crush_no_cross_unit_pval_vs_count_fp(tmp_path: Path) -> None:
    # Multi-column TSV mixing large cell counts (28219) with tiny P_Value/P_Firth/BH_FDR/q_val (3.33e-08)
    tsv_p = tmp_path / "cohort_stats.tsv"
    tsv_p.write_text(
        "Group\tN_Cells\tP_Value\tP_Firth\tBH_FDR\tq_val\tHedges_g\n"
        "A\t28219\t3.33e-08\t1.2e-05\t0.0001\t0.0002\t0.85\n"
        "B\t15400\t0.0021\t0.0045\t0.012\t0.015\t-0.62\n"
        "C\t12100\t0.41\t0.55\t0.60\t0.65\t0.15\n",
        encoding="utf-8",
    )

    py_clean = tmp_path / "clean_multi_panel.py"
    py_clean.write_text(
        f'import pandas as pd, matplotlib.pyplot as plt\n'
        f'df = pd.read_csv("{tsv_p}", sep="\\t")\n'
        f'fig, ax = plt.subplots(figsize=(6, 4))\n'
        f'ax.bar(df["Group"], df["N_Cells"])\n'
        f'fig2, ax2 = plt.subplots(figsize=(6, 4))\n'
        f'ax2.barh(df["Group"], df["Hedges_g"])\n'
        f'fig3, ax3 = plt.subplots(figsize=(6, 4))\n'
        f'ax3.barh([0, 1], [30, 70], left=[70, 30])\n',
        encoding="utf-8",
    )
    rep = audit_plotting_script(py_clean, target_width_in=6.0)
    dom_hits = [f for f in rep["findings"] if f["rule_code"] == "DOMINANT_CLASS_CRUSH"]
    assert dom_hits == [], dom_hits

    # R script reading the same multi-column TSV with N_Cells vs P_Value must NOT false-positive
    r_clean = tmp_path / "clean_multi_col.R"
    r_clean.write_text(
        f'library(ggplot2)\n'
        f'df <- read.delim("{tsv_p}")\n'
        f'p <- ggplot(df, aes(x=Group, y=N_Cells)) + geom_col() + theme_bw(base_size=8.5)\n',
        encoding="utf-8",
    )
    r_rep = audit_r_plotting_script(r_clean)
    r_dom = [f for f in r_rep["findings"] if f["rule_code"] == "DOMINANT_CLASS_CRUSH"]
    assert r_dom == [], r_dom


def test_v3_2_2_dominant_class_crush_still_catches_genuine_single_axis_crush(tmp_path: Path) -> None:
    # 1. Python inline literal crush ([65.0, 3.2])
    py_inline = tmp_path / "bad_inline.py"
    py_inline.write_text(
        'import matplotlib.pyplot as plt\n'
        'fig, ax = plt.subplots(figsize=(6, 4))\n'
        'ax.bar(["Major", "Minor"], [65.0, 3.2])\n',
        encoding="utf-8",
    )
    assert "DOMINANT_CLASS_CRUSH" in {f["rule_code"] for f in audit_plotting_script(py_inline)["findings"]}

    # 2. Python single-column CSV crush (percentage 78.0 vs 1.2)
    csv_pct = tmp_path / "pct_crush.csv"
    csv_pct.write_text("arm,pct\nMajor,78.0\nMid,20.8\nMinor,1.2\n", encoding="utf-8")
    py_csv_pct = tmp_path / "bad_csv_pct.py"
    py_csv_pct.write_text(
        f'import pandas as pd, matplotlib.pyplot as plt\n'
        f'df = pd.read_csv("{csv_pct}")\n'
        f'fig, ax = plt.subplots(figsize=(6, 4))\n'
        f'ax.bar(df["arm"], df["pct"])\n',
        encoding="utf-8",
    )
    assert "DOMINANT_CLASS_CRUSH" in {f["rule_code"] for f in audit_plotting_script(py_csv_pct)["findings"]}

    # 3. Python single-column CSV count crush (900 vs 20 -> 92.8% vs 2.1%)
    csv_cnt = tmp_path / "cnt_crush.csv"
    csv_cnt.write_text("arm,n_cells\nMajor,900\nMid,50\nMinor,20\n", encoding="utf-8")
    py_csv_cnt = tmp_path / "bad_csv_cnt.py"
    py_csv_cnt.write_text(
        f'import pandas as pd, matplotlib.pyplot as plt\n'
        f'df = pd.read_csv("{csv_cnt}")\n'
        f'fig, ax = plt.subplots(figsize=(6, 4))\n'
        f'ax.bar(df["arm"], df["n_cells"])\n',
        encoding="utf-8",
    )
    assert "DOMINANT_CLASS_CRUSH" in {f["rule_code"] for f in audit_plotting_script(py_csv_cnt)["findings"]}

    # 4. R inline crush (c(78.0, 19.5, 1.2))
    r_inline = tmp_path / "bad_r_inline.R"
    r_inline.write_text(
        'library(ggplot2)\n'
        'df <- data.frame(g=c("Major","Sub","Minor"), pct=c(78.0, 19.5, 1.2))\n'
        'p <- ggplot(df, aes(x=g, y=pct)) + geom_col() + theme_bw(base_size=8.5)\n',
        encoding="utf-8",
    )
    assert "DOMINANT_CLASS_CRUSH" in {f["rule_code"] for f in audit_r_plotting_script(r_inline)["findings"]}
