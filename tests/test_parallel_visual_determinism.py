"""Determinism and parity tests for Danqing parallel visual & slides-sync auditing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from danqing.cli import main as danqing_main
from danqing.image_forensics import verify_slides_sync
from danqing.visual_hygiene import audit_visual_bundle

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_sample_plate(out_dir: Path, stem: str, seed: int) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(5.0, 3.2), dpi=120)
    x = np.linspace(0, 10, 20)
    y = rng.normal(loc=seed, scale=0.5, size=20)
    ax.plot(x, y, color="#2B59C3", lw=1.5)
    ax.set_title(f"Panel {stem}", fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (months)", fontsize=9)
    ax.set_ylabel("Response score", fontsize=9)
    fig.tight_layout()

    png_p = out_dir / f"{stem}.png"
    pdf_p = out_dir / f"{stem}.pdf"
    svg_p = out_dir / f"{stem}.svg"
    fig.savefig(png_p, dpi=120)
    fig.savefig(pdf_p)
    fig.savefig(svg_p)
    plt.close(fig)

    sha = hashlib.sha256(png_p.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "danqing.canvas.v2.1",
        "output_file": png_p.name,
        "output_sha256": sha,
        "passed": True,
        "strict_passed": True,
        "fig_width_in": 5.0,
        "fig_height_in": 3.2,
        "text_entries": [
            {"role": "title", "text": f"Panel {stem}"},
            {"role": "xlabel", "text": "Time (months)"},
            {"role": "ylabel", "text": "Response score"},
        ],
    }
    Path(f"{png_p}.canvas.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return png_p, pdf_p, svg_p


def test_audit_visual_bundle_parallel_equals_serial_verbatim(tmp_path: Path) -> None:
    scripts_dir = tmp_path / "scripts"
    figs_dir = tmp_path / "plates"
    scripts_dir.mkdir()
    figs_dir.mkdir()

    script_paths: list[Path] = []
    png_paths: list[Path] = []
    for idx in range(4):
        sp = scripts_dir / f"build_fig_{idx}.py"
        sp.write_text(
            "import matplotlib.pyplot as plt\n"
            "fig, ax = plt.subplots(figsize=(6, 4))\n"
            f"ax.set_xlabel({'\"Cohen\\x27s d / Hedges\\x27 g\"' if idx == 2 else '\"Effect size (g)\"'}, fontsize=9)\n"
            "ax.set_ylabel('Density', fontsize=9)\n",
            encoding="utf-8",
        )
        script_paths.append(sp)
        png_p, _, _ = _make_sample_plate(figs_dir, f"fig_{idx}", seed=10 + idx)
        png_paths.append(png_p)

    rep_par = audit_visual_bundle(
        scripts=script_paths,
        images=png_paths,
        figures_dir=figs_dir,
        serial=False,
    )
    rep_ser = audit_visual_bundle(
        scripts=script_paths,
        images=png_paths,
        figures_dir=figs_dir,
        serial=True,
    )
    assert rep_par == rep_ser
    assert any(f["rule_code"] == "MIXED_METRIC_ON_SAME_AXIS" for f in rep_par["findings"])

    # CLI --serial parity check
    out_p = tmp_path / "cli_par.json"
    out_s = tmp_path / "cli_ser.json"
    rc_p = danqing_main([
        "audit-visual",
        "--scripts", *[str(p) for p in script_paths],
        "--images", *[str(p) for p in png_paths],
        "--figures-dir", str(figs_dir),
        "-o", str(out_p),
    ])
    rc_s = danqing_main([
        "audit-visual",
        "--scripts", *[str(p) for p in script_paths],
        "--images", *[str(p) for p in png_paths],
        "--figures-dir", str(figs_dir),
        "--serial",
        "-o", str(out_s),
    ])
    assert rc_p == rc_s == 1
    assert json.loads(out_p.read_text(encoding="utf-8")) == json.loads(out_s.read_text(encoding="utf-8"))
    rc_opt = danqing_main([
        "audit-visual",
        "--scripts", *[str(p) for p in script_paths],
        "--images", *[str(p) for p in png_paths],
        "--figures-dir", str(figs_dir),
        "--no-fail-on-anomaly",
    ])
    assert rc_opt == 0


def test_verify_slides_sync_parallel_equals_serial_verbatim(tmp_path: Path) -> None:
    sdir = tmp_path / "slides"
    pdir = tmp_path / "plates"
    sdir.mkdir()
    pdir.mkdir()

    for idx in range(4):
        arr = np.full((120, 180, 3), 255, dtype=np.uint8)
        arr[20:40, 20 + idx * 10 : 60 + idx * 10] = 30
        Image.fromarray(arr).save(pdir / f"slide_{idx + 1:02d}.png")
        if idx == 2:
            arr2 = arr.copy()
            arr2[70:100, 100:150] = 10  # Intentional divergence
            Image.fromarray(arr2).save(sdir / f"slide_{idx + 1:02d}.png")
        else:
            Image.fromarray(arr).save(sdir / f"slide_{idx + 1:02d}.png")

    rep_par = verify_slides_sync(sdir, pdir, serial=False)
    rep_ser = verify_slides_sync(sdir, pdir, serial=True)
    assert rep_par == rep_ser
    assert rep_par["slides_checked"] == 4
    assert not rep_par["passed"]
    assert any(f["rule_code"] == "STALE_LIVE_SLIDE_IMAGE" for f in rep_par["findings"])

    out_s = tmp_path / "sync_ser.json"
    rc_def = danqing_main(["verify-slides-sync", "--slides-dir", str(sdir), "--plates-dir", str(pdir), "--serial", "-o", str(out_s)])
    assert rc_def == 1
    assert json.loads(out_s.read_text(encoding="utf-8")) == rep_par
    rc_nf = danqing_main(["verify-slides-sync", "--slides-dir", str(sdir), "--plates-dir", str(pdir), "--serial", "--no-fail-on-anomaly", "-o", str(out_s)])
    assert rc_nf == 0


def test_danqing_doc_budgets() -> None:
    assert (REPO_ROOT / "rules" / "AGENTS.md").stat().st_size <= 3500
    assert (REPO_ROOT / "skills" / "danqing" / "SKILL.md").stat().st_size <= 3500
