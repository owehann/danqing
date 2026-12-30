"""Real-Matplotlib E2E & regression tests for Danqing v5.12.0 (R115 V4 P0-2, P1-8..10, P1-12, and 3 new visual gates)."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time
import tomllib
import zipfile
import zlib

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import FancyArrowPatch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = ROOT / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import danqing  # noqa: E402
from danqing.certificate import build_fidelity_certificate, verify_fidelity_certificate  # noqa: E402
from danqing.cli import DANQING_VERSION  # noqa: E402
from danqing.image_forensics import verify_pptx_media_sync  # noqa: E402
from danqing.mpl import savefig_verified  # noqa: E402
from danqing.render_probes_v350 import audit_script_v350_anti_gaming  # noqa: E402
from danqing.rules import run_registered_visual_rules  # noqa: E402
from danqing.scene_graph_v5 import extract_scene_graph_v1 as extract_scene_graph  # noqa: E402
from danqing import triad_contract_core  # noqa: E402


def _make_png_bytes(rgb: tuple[int, int, int]) -> bytes:
    w, h = 90, 50
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _make_root_rel_pptx(pptx_path: Path, media_bytes: bytes, *, target: str = "/ppt/media/image1.png", embed_rid: str = "rIdImg1") -> None:
    cx, cy = 9 * 914400, 5 * 914400
    with zipfile.ZipFile(pptx_path, "w") as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>'
            '<Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            '</Types>',
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
            '</Relationships>',
        )
        zf.writestr(
            "ppt/presentation.xml",
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            f'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            f'<p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
            f'<p:sldSz cx="{cx}" cy="{cy}"/></p:presentation>',
        )
        zf.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>'
            '</Relationships>',
        )
        zf.writestr(
            "ppt/slides/slide1.xml",
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            f'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            f'<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>'
            f'<p:pic><p:nvPicPr><p:cNvPr id="2" name="slide_01.png"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{embed_rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm></p:spPr></p:pic>'
            f'</p:spTree></p:cSld></p:sld>',
        )
        zf.writestr(
            "ppt/slides/_rels/slide1.xml.rels",
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rIdImg1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{target}"/>'
            f'</Relationships>',
        )
        zf.writestr("ppt/media/image1.png", media_bytes)


def _canon_sha(obj: dict, excl: str) -> str:
    clone = {k: v for k, v in obj.items() if k != excl}
    return hashlib.sha256(json.dumps(clone, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def test_v5_12_0_version_parity() -> None:
    pp = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pj = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
    assert pp["project"]["version"] == "5.12.0"
    assert pj["version"] == "5.12.0"
    assert danqing.__version__ == "5.12.0"
    assert DANQING_VERSION == "5.12.0"
    assert triad_contract_core.CONTRACT_VERSION == "5.12.0"


def test_p0_2_pptx_root_relative_and_unresolved_target(tmp_path: Path) -> None:
    plates = tmp_path / "plates"
    plates.mkdir()
    img_ok = _make_png_bytes((43, 89, 195))
    img_stale = _make_png_bytes((214, 64, 69))
    (plates / "slide_01.png").write_bytes(img_ok)

    # Root-relative target synced -> matched_count == 1, passed == True
    p_sync = tmp_path / "sync.pptx"
    _make_root_rel_pptx(p_sync, img_ok, target="/ppt/media/image1.png")
    rep_ok = verify_pptx_media_sync(p_sync, plates_dir=plates)
    assert rep_ok["passed"] is True
    assert rep_ok["media_count"] == 1
    assert rep_ok["matched_count"] == 1

    # Root-relative target stale -> CRITICAL STALE_PPTX_EMBEDDED_MEDIA
    p_stale = tmp_path / "stale.pptx"
    _make_root_rel_pptx(p_stale, img_stale, target="/ppt/media/image1.png")
    rep_st = verify_pptx_media_sync(p_stale, plates_dir=plates)
    assert rep_st["passed"] is False
    assert rep_st["media_count"] == 1
    assert any(f["rule_code"] == "STALE_PPTX_EMBEDDED_MEDIA" for f in rep_st["findings"])

    # Unresolved r:embed -> CRITICAL PPTX_MEDIA_TARGET_UNRESOLVED
    p_miss = tmp_path / "missing.pptx"
    _make_root_rel_pptx(p_miss, img_ok, target="/ppt/media/image1.png", embed_rid="rIdGhost")
    rep_m = verify_pptx_media_sync(p_miss, plates_dir=plates)
    assert rep_m["passed"] is False
    assert any(f["rule_code"] == "PPTX_MEDIA_TARGET_UNRESOLVED" for f in rep_m["findings"])


def test_p1_8_mpl_fact_graph_gid_descriptive_caveat_and_stale_pdf(tmp_path: Path) -> None:
    fg_obj = {
        "schema_version": "triad.fact_graph.v1",
        "contract_version": "5.12.0",
        "fact_count": 1,
        "contradictions": [],
        "facts": [
            {
                "fact_id": "F_CAVEAT",
                "entity": "X",
                "value": 0.5,
                "p_raw": 0.005,
                "q_bh": 0.01,
                "significance_call": "DESCRIPTIVE_CAVEAT",
            }
        ],
    }
    fg_obj["facts"][0]["row_sha256"] = _canon_sha(fg_obj["facts"][0], "row_sha256")
    fg_obj["graph_sha256"] = _canon_sha(fg_obj, "graph_sha256")
    fg_p = tmp_path / "fg.json"
    fg_p.write_text(json.dumps(fg_obj), encoding="utf-8")

    # 1. Unknown gid="fact:GHOST" + DESCRIPTIVE_CAVEAT with q_bh < 0.05 caught
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.scatter([1.0], [2.0], gid="fact:GHOST_FACT", s=40, color="#2B59C3")
    ax.scatter([2.0], [3.0], gid="fact:F_CAVEAT", s=40, color="#CBD5E1")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.subplots_adjust(left=0.18, bottom=0.20, right=0.95, top=0.90)
    with pytest.raises(ValueError) as exc_info:
        savefig_verified(fig, tmp_path / "fig_bad.png", dpi=100, strict=True, fact_graph=fg_p)
    plt.close(fig)
    msg = str(exc_info.value)
    assert "FACT_GRAPH_UNKNOWN_BOUND_ID" in msg
    assert "FACT_SIG_CALL_CONTRADICTS_Q_BH" in msg

    # 2. Stale sibling PDF ignored for bold_ratio_observed
    stale_pdf = tmp_path / "fig_fresh.pdf"
    stale_pdf.write_text("%PDF-1.4\n", encoding="utf-8")
    old_t = time.time() - 3600.0
    os.utime(stale_pdf, (old_t, old_t))
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.5))
    ax2.plot([0, 1, 2], [0, 1, 0.5], color="#2B59C3")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Signal")
    fig2.subplots_adjust(left=0.18, bottom=0.22, right=0.95, top=0.90)
    man = savefig_verified(fig2, tmp_path / "fig_fresh.png", dpi=100, strict=True)
    plt.close(fig2)
    assert man.get("bold_ratio_source") != "pdf"


def test_p1_9_scene_graph_painters_order_invisible_bbox_and_truncation() -> None:
    fig = plt.figure(figsize=(6.0, 3.0), dpi=100)
    # Dark figure-level patch behind an opaque white axes
    fig.patches.append(plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor="#111111", zorder=-10))
    ax = fig.add_axes([0.15, 0.2, 0.75, 0.65], facecolor="#FFFFFF")
    xs = np.linspace(0, 10, 300)
    ax.plot(xs, np.sin(xs), color="#2B59C3")
    tx = ax.text(5.0, 0.0, "Dark on White", color="#222222", fontsize=9,
                 bbox=dict(facecolor="#000000", alpha=1.0))
    tx.get_bbox_patch().set_visible(False)
    sg = extract_scene_graph(fig, target_width_in=6.0)
    plt.close(fig)

    ax_sg = sg["axes"][0]
    tn = [t for t in ax_sg["text_nodes"] if t["text"] == "Dark on White"][0]
    # Because ax.patch is opaque white and tx.bbox_patch is invisible, bg_hex must be #FFFFFF!
    assert tn["bg_hex"].upper() == "#FFFFFF"
    poly = ax_sg["curve_polylines_pt"][0]
    assert poly["points_truncated"] is True
    assert poly["points_total_count"] == 300
    assert len(poly["points_pt"]) == 250


def test_p1_10_render_probes_escape_rationale_bare_savefig_and_no_break() -> None:
    src = """
# DANQING_INTERNAL_ONLY:
# CLIPPING_OPT_OUT_VERIFIED:
from matplotlib.pyplot import savefig
def render(fig):
    savefig("a.png")
    fig.savefig("b.png")
    savefig_verified(fig, "c.png", allow_axis_clipping=True)
"""
    tree = ast.parse(src)
    hits = audit_script_v350_anti_gaming(src, tree, Path("/tmp/proj/render_p1.py"))
    codes = [h["rule_code"] for h in hits]
    assert codes.count("UNVERIFIED_MAGIC_ESCAPE_COMMENT") == 2
    assert codes.count("BARE_SAVEFIG_WITHOUT_VERIFIED") == 2
    assert codes.count("CLIPPING_GATE_DISABLED") == 1


def test_p1_12_certificate_rejects_vacuous_empty_inputs_and_outputs(tmp_path: Path) -> None:
    cert_vac = build_fidelity_certificate("figure", inputs=[], outputs=[], gates={"g1": True}, base_dir=tmp_path)
    res_vac = verify_fidelity_certificate(cert_vac, base_dir=tmp_path)
    assert res_vac["verified"] is False
    assert any("CERTIFICATE_VACUOUS_EMPTY_ARTIFACTS" in e for e in res_vac["errors"])

    png = tmp_path / "ok.png"
    png.write_bytes(_make_png_bytes((1, 2, 3)))
    cert_ok = build_fidelity_certificate("figure", inputs=[], outputs=[png], gates={"g1": True}, base_dir=tmp_path)
    assert verify_fidelity_certificate(cert_ok, base_dir=tmp_path)["verified"] is True


def test_part_c1_real_mpl_collinear_whisker_continuation_inflates_ci(tmp_path: Path) -> None:
    # Bad: vertical CI whisker + thinner same-hue collinear segment continuing into 90° elbow
    fig_bad, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot([0.0, 0.0], [-2.45, -0.10], color="#157F76", lw=1.45, zorder=3)
    ax.plot([0.0, 0.0], [-2.45, -2.65], color="#157F76", lw=0.65, zorder=4)
    ax.plot([0.0, 1.5], [-2.65, -2.65], color="#157F76", lw=0.65, zorder=4)
    ax.scatter([0.0], [-1.05], s=30, color="#157F76", zorder=5)
    ax.text(1.6, -2.65, "#1 Hit (HR=0.35)", fontsize=8.0, va="center")
    ax.set_xlim(-1.0, 5.0)
    ax.set_ylim(-3.1, 0.5)
    ax.set_xlabel("Rank")
    ax.set_ylabel("log(HR)")
    sg_bad = extract_scene_graph(fig_bad, target_width_in=5.5)
    savefig_verified(fig_bad, tmp_path / "c1_bad.png", dpi=100, strict=False)
    plt.close(fig_bad)
    hits_bad, _ = run_registered_visual_rules(sg_bad, stage="scene_graph")
    assert any(h["rule_code"] == "COLLINEAR_WHISKER_CONTINUATION_INFLATES_CI" for h in hits_bad)

    # Good: proper horizontal T-cap and non-collinear leader from midpoint
    fig_ok, ax2 = plt.subplots(figsize=(5.5, 3.8))
    ax2.plot([0.0, 0.0], [-2.45, -0.10], color="#157F76", lw=1.45, zorder=3)
    ax2.plot([-0.15, 0.15], [-2.45, -2.45], color="#157F76", lw=1.1, zorder=3)
    ax2.plot([0.15, 1.5], [-1.05, -1.05], color="#888888", lw=0.65, zorder=4)
    ax2.scatter([0.0], [-1.05], s=30, color="#157F76", zorder=5)
    ax2.text(1.6, -1.05, "#1 Hit (HR=0.35)", fontsize=8.0, va="center")
    ax2.set_xlim(-1.0, 5.0)
    ax2.set_ylim(-3.1, 0.5)
    ax2.set_xlabel("Rank")
    ax2.set_ylabel("log(HR)")
    sg_ok = extract_scene_graph(fig_ok, target_width_in=5.5)
    plt.close(fig_ok)
    hits_ok, _ = run_registered_visual_rules(sg_ok, stage="scene_graph")
    assert not any(h["rule_code"] == "COLLINEAR_WHISKER_CONTINUATION_INFLATES_CI" for h in hits_ok)


def test_part_c2_real_mpl_arrow_masks_ci_whisker_bound(tmp_path: Path) -> None:
    # Bad: same-y, same-hue arrow extending past left CI bound without endcap
    fig_bad, ax = plt.subplots(figsize=(5.5, 3.0))
    ax.plot([1.5, 4.5], [1.0, 1.0], color="#BD493D", lw=1.1, ls="-", alpha=0.85, zorder=2)
    ax.scatter([2.8], [1.0], s=36, color="#BD493D", zorder=4)
    arr = FancyArrowPatch((3.0, 1.0), (1.0, 1.0), arrowstyle="->", mutation_scale=8, color="#BD493D", lw=1.0, zorder=3)
    ax.add_patch(arr)
    ax.set_xlim(0.2, 5.2)
    ax.set_ylim(0.0, 2.0)
    ax.set_xlabel("csHR")
    ax.set_ylabel("Endpoint")
    sg_bad = extract_scene_graph(fig_bad, target_width_in=5.5)
    savefig_verified(fig_bad, tmp_path / "c2_bad.png", dpi=100, strict=False)
    plt.close(fig_bad)
    hits_bad, _ = run_registered_visual_rules(sg_bad, stage="scene_graph")
    assert any(h["rule_code"] == "ARROW_MASKS_CI_WHISKER_BOUND" for h in hits_bad)

    # Good: arrow stays strictly inside CI whisker AND vertical endcap marks CI bound
    fig_ok, ax2 = plt.subplots(figsize=(5.5, 3.0))
    ax2.plot([1.5, 4.5], [1.0, 1.0], color="#BD493D", lw=1.1, ls="-", alpha=0.85, zorder=2)
    ax2.plot([1.5, 1.5], [0.85, 1.15], color="#BD493D", lw=1.1, zorder=2)
    ax2.scatter([2.8], [1.0], s=36, color="#BD493D", zorder=4)
    arr_ok = FancyArrowPatch((3.0, 1.0), (1.8, 1.0), arrowstyle="->", mutation_scale=8, color="#BD493D", lw=1.0, zorder=3)
    ax2.add_patch(arr_ok)
    ax2.set_xlim(0.2, 5.2)
    ax2.set_ylim(0.0, 2.0)
    ax2.set_xlabel("csHR")
    ax2.set_ylabel("Endpoint")
    sg_ok = extract_scene_graph(fig_ok, target_width_in=5.5)
    plt.close(fig_ok)
    hits_ok, _ = run_registered_visual_rules(sg_ok, stage="scene_graph")
    assert not any(h["rule_code"] == "ARROW_MASKS_CI_WHISKER_BOUND" for h in hits_ok)


def test_part_c3_real_mpl_leader_pierces_data_marker(tmp_path: Path) -> None:
    # Bad: diagonal leader from (1, 1) to text near (4, 4) passes dead-center through scatter markers (2, 2) & (3, 3)
    fig_bad, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.scatter([1.0], [1.0], s=36, facecolor="#FFFFFF", edgecolor="#03427F", zorder=5)
    ax.scatter([2.0, 3.0], [2.0, 3.0], s=20, color="#8491A3", alpha=0.7, zorder=2)
    ax.plot([1.0, 3.9], [1.0, 3.9], color="#03427F", lw=0.7, zorder=4)
    ax.text(4.0, 3.9, "#3 Hit", fontsize=8.0, va="center")
    ax.set_xlim(0.0, 6.0)
    ax.set_ylim(0.0, 5.0)
    ax.set_xlabel("Rank")
    ax.set_ylabel("Metric")
    sg_bad = extract_scene_graph(fig_bad, target_width_in=5.5)
    savefig_verified(fig_bad, tmp_path / "c3_bad.png", dpi=100, strict=False)
    plt.close(fig_bad)
    hits_bad, _ = run_registered_visual_rules(sg_bad, stage="scene_graph")
    assert any(h["rule_code"] == "LEADER_PIERCES_DATA_MARKER" for h in hits_bad)

    # Good: leader routes cleanly below intermediate markers (2,2) & (3,3)
    fig_ok, ax2 = plt.subplots(figsize=(5.5, 3.8))
    ax2.scatter([1.0], [1.0], s=36, facecolor="#FFFFFF", edgecolor="#03427F", zorder=5)
    ax2.scatter([2.0, 3.0], [2.0, 3.0], s=20, color="#8491A3", alpha=0.7, zorder=2)
    ax2.plot([1.0, 3.9], [1.0, 0.7], color="#03427F", lw=0.7, zorder=4)
    ax2.text(4.0, 0.7, "#3 Hit", fontsize=8.0, va="center")
    ax2.set_xlim(0.0, 6.0)
    ax2.set_ylim(0.0, 5.0)
    ax2.set_xlabel("Rank")
    ax2.set_ylabel("Metric")
    sg_ok = extract_scene_graph(fig_ok, target_width_in=5.5)
    plt.close(fig_ok)
    hits_ok, _ = run_registered_visual_rules(sg_ok, stage="scene_graph")
    assert not any(h["rule_code"] == "LEADER_PIERCES_DATA_MARKER" for h in hits_ok)
