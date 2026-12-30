"""Regression tests for Danqing v5.5.1 hotfix: zero-weakening AST FP reductions."""
from __future__ import annotations

from pathlib import Path

from danqing import __version__
from danqing.visual_hygiene import audit_plotting_script


def _codes(path: Path) -> set[str]:
    rep = audit_plotting_script(path)
    return {f["rule_code"] for f in rep.get("findings") or []}


def test_danqing_version_is_5_5_1() -> None:
    assert __version__ == "5.5.1"


def test_symmetric_effect_size_xlim_not_survival_fp(tmp_path: Path) -> None:
    ok_py = tmp_path / "ok_hedges.py"
    ok_py.write_text(
        """import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot([-1.2, 0.4, 1.8], [0, 1, 2], "o")
ax.set_xlim(-3.4, 3.4)
ax.set_xlabel("UB g 95% CI (unclipped; NS)")
""",
        encoding="utf-8",
    )
    assert "NEGATIVE_PROBABILITY_SURVIVAL_AXIS" not in _codes(ok_py)

    # Genuine survival probability negative lower bound MUST still be caught
    bad_surv = tmp_path / "bad_surv.py"
    bad_surv.write_text(
        """import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot([0.1, 0.5, 0.9], [0, 1, 2], "o")
ax.set_xlim(-0.2, 1.0)
ax.set_xlabel("Survival probability")
""",
        encoding="utf-8",
    )
    assert "NEGATIVE_PROBABILITY_SURVIVAL_AXIS" in _codes(bad_surv)

    bad_sym = tmp_path / "bad_surv_sym.py"
    bad_sym.write_text(
        """import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot([0.1, 0.5, 0.9], [0, 1, 2], "o")
ax.set_xlim(-1.0, 1.0)
ax.set_xlabel("Survival probability")
""",
        encoding="utf-8",
    )
    assert "NEGATIVE_PROBABILITY_SURVIVAL_AXIS" in _codes(bad_sym)


def test_log_bar_exact_bottom_cancel_not_fp_while_real_offsets_caught(tmp_path: Path) -> None:
    ok_log = tmp_path / "ok_log_bar.py"
    ok_log.write_text(
        """import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4))
vals = [10.0, 100.0, 1000.0]
for xi, vv in enumerate(vals):
    ax.bar([xi], [float(vv) - 1.0], bottom=1.0, width=0.5)
ax.set_yscale("log")
ax.set_ylim(0.95, 5000)
""",
        encoding="utf-8",
    )
    c_ok = _codes(ok_log)
    assert "NONZERO_BAR_BASELINE_TRAP" not in c_ok
    assert "SYNTHETIC_BAR_OFFSET_DISTORTION" not in c_ok

    # Mismatched offset (5.0 != bottom=1.0) on log axis MUST still be caught
    bad_mismatch = tmp_path / "bad_log_mismatch.py"
    bad_mismatch.write_text(
        """import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4))
vals = [10.0, 100.0, 1000.0]
for xi, vv in enumerate(vals):
    ax.bar([xi], [float(vv) - 5.0], bottom=1.0, width=0.5)
ax.set_yscale("log")
""",
        encoding="utf-8",
    )
    assert "SYNTHETIC_BAR_OFFSET_DISTORTION" in _codes(bad_mismatch)

    # Linear axis with vv - 1.0 and bottom=1.0 MUST still be caught
    bad_lin = tmp_path / "bad_lin_bar.py"
    bad_lin.write_text(
        """import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4))
vals = [10.0, 20.0, 30.0]
for xi, vv in enumerate(vals):
    ax.bar([xi], [float(vv) - 1.0], bottom=1.0, width=0.5)
""",
        encoding="utf-8",
    )
    assert "SYNTHETIC_BAR_OFFSET_DISTORTION" in _codes(bad_lin)
