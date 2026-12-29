"""Tests for Danqing v3.4.2 R26+R27 Mechanical Iron-Law Visual Checks."""
from __future__ import annotations

from pathlib import Path

from danqing.visual_hygiene import audit_plotting_script


def test_bare_savefig_without_verified_positive_and_negative(tmp_path: Path) -> None:
    bad_py = tmp_path / "bad_savefig.py"
    bad_py.write_text(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "ax.plot([1, 2], [3, 4])\n"
        "fig.savefig('out.png', dpi=300)\n",
        encoding="utf-8",
    )
    rep_bad = audit_plotting_script(bad_py, target_width_in=6.0)
    assert "BARE_SAVEFIG_WITHOUT_VERIFIED" in {f["rule_code"] for f in rep_bad["findings"]}

    good_py = tmp_path / "good_savefig.py"
    good_py.write_text(
        "import matplotlib.pyplot as plt\n"
        "from danqing.mpl import savefig_verified\n"
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "ax.plot([1, 2], [3, 4])\n"
        "savefig_verified(fig, 'out.png', strict=True)\n",
        encoding="utf-8",
    )
    rep_good = audit_plotting_script(good_py, target_width_in=6.0)
    assert "BARE_SAVEFIG_WITHOUT_VERIFIED" not in {f["rule_code"] for f in rep_good["findings"]}


def test_uncentered_diverging_heatmap_norm_positive_and_negative(tmp_path: Path) -> None:
    bad_py = tmp_path / "bad_cnv.py"
    bad_py.write_text(
        "import matplotlib.pyplot as plt\n"
        "from danqing.mpl import savefig_verified\n"
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "ax.imshow(mat, cmap='RdBu_r', vmin=-0.12, vmax=0.45)\n"
        "savefig_verified(fig, 'cnv.png', strict=True)\n",
        encoding="utf-8",
    )
    rep_bad = audit_plotting_script(bad_py, target_width_in=6.0)
    assert "UNCENTERED_DIVERGING_HEATMAP_NORM" in {f["rule_code"] for f in rep_bad["findings"]}

    good_py = tmp_path / "good_cnv.py"
    good_py.write_text(
        "import matplotlib.pyplot as plt\n"
        "from matplotlib.colors import TwoSlopeNorm\n"
        "from danqing.mpl import savefig_verified\n"
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "norm = TwoSlopeNorm(vmin=-0.12, vcenter=0.0, vmax=0.45)\n"
        "ax.imshow(mat, cmap='RdBu_r', norm=norm)\n"
        "savefig_verified(fig, 'cnv.png', strict=True)\n",
        encoding="utf-8",
    )
    rep_good = audit_plotting_script(good_py, target_width_in=6.0)
    assert "UNCENTERED_DIVERGING_HEATMAP_NORM" not in {f["rule_code"] for f in rep_good["findings"]}


def test_mixed_unit_single_axis_positive_and_negative(tmp_path: Path) -> None:
    bad_fdr_p = tmp_path / "bad_fdr_p.py"
    bad_fdr_p.write_text(
        "import matplotlib.pyplot as plt\n"
        "from danqing.mpl import savefig_verified\n"
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "ax.set_ylabel('-log10(BH-FDR / raw p)')\n"
        "savefig_verified(fig, 'p.png', strict=True)\n",
        encoding="utf-8",
    )
    rep1 = audit_plotting_script(bad_fdr_p, target_width_in=6.0)
    assert "MIXED_UNIT_SINGLE_AXIS" in {f["rule_code"] for f in rep1["findings"]}

    bad_units = tmp_path / "bad_units.py"
    bad_units.write_text(
        "import matplotlib.pyplot as plt\n"
        "from danqing.mpl import savefig_verified\n"
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "ax.set_xticklabels(['OS (HR)', 'Wnt (log2FC)', 'Burden (%)'])\n"
        "savefig_verified(fig, 'u.png', strict=True)\n",
        encoding="utf-8",
    )
    rep2 = audit_plotting_script(bad_units, target_width_in=6.0)
    assert "MIXED_UNIT_SINGLE_AXIS" in {f["rule_code"] for f in rep2["findings"]}

    good_py = tmp_path / "good_axis.py"
    good_py.write_text(
        "import matplotlib.pyplot as plt\n"
        "from danqing.mpl import savefig_verified\n"
        "fig, ax = plt.subplots(figsize=(6, 4))\n"
        "ax.set_ylabel('Differential Expression (log2 fold change)')\n"
        "savefig_verified(fig, 'g.png', strict=True)\n",
        encoding="utf-8",
    )
    rep_good = audit_plotting_script(good_py, target_width_in=6.0)
    assert "MIXED_UNIT_SINGLE_AXIS" not in {f["rule_code"] for f in rep_good["findings"]}
