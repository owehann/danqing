"""Bidirectional TDD & regression tests for Danqing v3.7.0 (Phase A + Phase B Triad Upgrade)."""
from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

import danqing
from danqing.cli import main as danqing_main
from danqing.color_science import srgb01_to_hex
from danqing.image_forensics import verify_pptx_media_sync
from danqing.render_probes_v350 import audit_script_v350_anti_gaming
from danqing.solver import evaluate_gates
from danqing.svg_engine import audit_svg_arrows_fidelity, parse_svg_scene
from danqing.ir import ColorGroup, SemanticEntity
from danqing.visual_forensics_v321 import audit_script_v321_semantics as audit_script_v321_forensics
from danqing.visual_hygiene import audit_plotting_script, verify_figure_provenance_bundle
import ast


def test_version_370() -> None:
    assert danqing.__version__ == "5.4.0"
    repo = Path(__file__).resolve().parent.parent
    assert json.loads((repo / "plugin.json").read_text(encoding="utf-8"))["version"] == "5.4.0"
    assert 'version = "5.4.0"' in (repo / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version: "5.4.0"' in (repo / "CITATION.cff").read_text(encoding="utf-8")


def test_tfp03_commented_tsv_and_df_binding_no_fp(tmp_path: Path) -> None:
    tsv1 = tmp_path / "t1.tsv"
    tsv1.write_text("# R65 Phase 2A header comment\nCohort\tVal\nHCC\t1.0\nCRC\t2.0\n", encoding="utf-8")
    tsv2 = tmp_path / "t2.tsv"
    tsv2.write_text("Group\tScore\nIgG\t0.1\nCombo\t0.5\n", encoding="utf-8")
    py = tmp_path / "plot_multi.py"
    py.write_text(
        "import pandas as pd\n"
        f"df1 = pd.read_csv({str(tsv1)!r}, sep='\\t', comment='#')\n"
        f"df2 = pd.read_csv({str(tsv2)!r}, sep='\\t')\n"
        "DISPLAY_LABELS = {'HCC_cohort': 'HCC', 'CRC_cohort': 'CRC', 'Other': 'Other'}\n"
        "def clean_h(x):\n"
        "    return DISPLAY_LABELS.get(x, x)\n",
        encoding="utf-8",
    )
    hits = audit_script_v321_forensics(py.read_text(encoding="utf-8"), ast.parse(py.read_text(encoding="utf-8")), py, [])
    assert not [h for h in hits if h["rule_code"] == "ZERO_SAMPLE_CATEGORY_KEY_MISMATCH"]


def test_tfp04_fdr_union_within_lineage_and_any_guard(tmp_path: Path) -> None:
    meta = tmp_path / "meta.tsv"
    meta.write_text("Cohort\traw_p\nA\t0.01\nB\t0.2\n", encoding="utf-8")
    stats = tmp_path / "stats.tsv"
    stats.write_text("Gene\tAbs_BH_WithinLineage\nIFNG\t0.012\nMX1\t0.40\n", encoding="utf-8")
    py = tmp_path / "plot_fdr.py"
    py.write_text(
        "import pandas as pd, matplotlib.pyplot as plt\n"
        "def make_panel():\n"
        f"    m = pd.read_csv({str(meta)!r}, sep='\\t')\n"
        f"    s = pd.read_csv({str(stats)!r}, sep='\\t')\n"
        "    fig, ax = plt.subplots()\n"
        "    ax.set_title('Global VIF FDR<0.05: 0/1260')\n"
        "    ax.text(0, 0, '0 DEGs (FDR < 0.05)')\n"
        "    up = s['Abs_BH_WithinLineage'] < 0.05\n"
        "    if up.any():\n"
        "        ax.scatter([1], [1], label='FDR < 0.05')\n",
        encoding="utf-8",
    )
    hits = audit_script_v321_forensics(py.read_text(encoding="utf-8"), ast.parse(py.read_text(encoding="utf-8")), py, [])
    assert not [h for h in hits if h["rule_code"] == "FDR_LABEL_WITHOUT_PASSING_FDR_DATA"]


def test_danqing001_unique_hex_dedup_prevents_fake_zero_deutan() -> None:
    ents = {
        "e1": SemanticEntity(entity_id="e1", label="CD8_A", category_group="L", tier="primary", panels=["Panel A"], original_hex="#BD493D", current_hex="#BD493D", member_group_ids=["g1"]),
        "e2": SemanticEntity(entity_id="e2", label="CD8_B", category_group="L", tier="primary", panels=["Panel A"], original_hex="#BD493D", current_hex="#BD493D", member_group_ids=["g2"]),
        "e3": SemanticEntity(entity_id="e3", label="NK", category_group="L", tier="primary", panels=["Panel A"], original_hex="#2B59C3", current_hex="#2B59C3", member_group_ids=["g3"]),
    }
    res = evaluate_gates(ents, {k: v.original_hex for k, v in ents.items()}, collision_scope="panel_scoped", palette_color_count=2, required_color_count=2, generated_count=0)
    assert res["colorblind_deutan_safe"] is True
    assert res["min_de2000_deutan"] > 8.0
    assert res["same_hex_distinct_label_reuse_count"] == 1


def test_danqing002_raster_colorbar_detected_in_svg() -> None:
    grad = np.zeros((64, 8, 3), dtype=np.uint8)
    for i in range(64):
        grad[i, :, 0] = int(255 * i / 63)
        grad[i, :, 2] = int(255 * (1 - i / 63))
    buf = io.BytesIO()
    Image.fromarray(grad, mode="RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        'viewBox="0 0 200 120" width="200" height="120">'
        f'<image id="cb_img" x="170" y="10" width="10" height="80" xlink:href="data:image/png;base64,{b64}"/>'
        '</svg>'
    ).encode("utf-8")
    scene = parse_svg_scene(svg, "cb.svg")
    assert len(scene.continuous_scales) == 1


def test_danqing006_and_007_prob_clip_hex_dict_and_multidir(tmp_path: Path) -> None:
    # DANQING-006 (v5.6.0): probability target np.clip(prob_arr, 0.0, 1.0) exempt from COLORBAR_CLIPPING_WITHOUT_EXTEND
    py_clip = tmp_path / "prob_clip.py"
    py_clip.write_text(
        "import numpy as np, matplotlib.pyplot as plt\n"
        "def plot_p(prob_arr):\n"
        "    fig, ax = plt.subplots()\n"
        "    vals = np.clip(prob_arr, 0.0, 1.0)\n"
        "    im = ax.imshow(vals)\n"
        "    fig.colorbar(im)\n",
        encoding="utf-8",
    )
    assert not [h for h in audit_script_v321_forensics(py_clip.read_text(encoding="utf-8"), ast.parse(py_clip.read_text(encoding="utf-8")), py_clip, []) if h["rule_code"] == "COLORBAR_CLIPPING_WITHOUT_EXTEND"]

    # DANQING-007a: #RRGGBB hex palette dict exempt from LABEL_ENTITY_PURITY_MISMATCH
    py_hex = tmp_path / "u16_config.py"
    py_hex.write_text('PAL = {"Mixed_Tumor": "#4E79A7", "Pure_T": "#C85A53"}\n', encoding="utf-8")
    assert not [h for h in audit_plotting_script(py_hex)["findings"] if h["rule_code"] == "LABEL_ENTITY_PURITY_MISMATCH"]

    # DANQING-007b: multi-dir verify_pptx_media_sync finds media split across dir1 & dir2
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    d1.mkdir(); d2.mkdir()
    im_b = io.BytesIO()
    Image.new("RGB", (60, 40), (10, 20, 30)).save(im_b, format="PNG")
    raw_png = im_b.getvalue()
    (d2 / "S01.png").write_bytes(raw_png)
    pptx_p = tmp_path / "deck.pptx"
    with zipfile.ZipFile(pptx_p, "w") as zf:
        zf.writestr("ppt/presentation.xml", '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:sldSz cx="9144000" cy="4754880"/></p:presentation>')
        zf.writestr("ppt/media/image1.png", raw_png)
        zf.writestr("ppt/slides/slide1.xml", '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><p:cSld><p:spTree><p:pic><p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="8229600" cy="4279392"/></a:xfrm></p:spPr><p:blipFill><a:blip r:embed="rId1"/></p:blipFill></p:pic></p:spTree></p:cSld></p:sld>')
        zf.writestr("ppt/slides/_rels/slide1.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="../media/image1.png"/></Relationships>')
    rep = verify_pptx_media_sync(pptx_p, [d1, d2])
    assert rep["matched_count"] == 1
    assert rep["unmatched_count"] == 0


def test_blind_spots_bs08_bs09_bs12_and_council_visual_check(tmp_path: Path) -> None:
    # BS-08: SVG arrow sign inversion + 5.0x undisclosed compression
    svg_bytes = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 200" width="600" height="200">'
        '<g id="patch_20"><path d="M 495.66 50 L 495.11 50"/></g>'
        '<g id="patch_25"><path d="M 100.0 90 L 134.44 90"/></g>'
        '</svg>'
    ).encode("utf-8")
    ah = audit_svg_arrows_fidelity(
        svg_bytes,
        bound_values=[
            {"patch_id": "patch_20", "value": 8.31},
            {"patch_id": "patch_25", "value": 171.63, "rendered_pct": 34.44, "disclosed_clip": False},
        ],
    )
    rules = {x["rule_code"] for x in ah}
    assert "ARROW_DIRECTION_SIGN_INVERSION" in rules
    assert "ARROW_DATA_COMPRESSION_UNDISCLOSED" in rules

    # BS-09: extended hardcoded stat literals + solid marker q>=0.05 + legend marker mismatch + BS-12 taxonomy mismatch
    tsv_ct = tmp_path / "cohorts.tsv"
    tsv_ct.write_text("Accession\tCancer_Type\nGSE287319\tHCC\nGSE111111\tPDAC\n", encoding="utf-8")
    py_bs = tmp_path / "bad_vis.py"
    py_bs.write_text(
        "import pandas as pd, matplotlib.pyplot as plt\n"
        "from matplotlib.lines import Line2D\n"
        f"df = pd.read_csv({str(tsv_ct)!r}, sep='\\t')\n"
        "fig, ax = plt.subplots()\n"
        "ax.text(0, 0, 'qAll=0.043 | 72.2% Durv | TNBC P=0.015 | q≥0.263 | R²=0.98')\n"
        "ax.scatter([1], [2], marker='o', facecolor='#C85A53', label='Bch 2 q=0.20')\n"
        "h = [Line2D([0], [0], marker='s', label='Bch 2 q=0.20')]\n"
        "# PDAC / NSCLC / CRC / HN\n"
        "cohorts = ['GSE287319']\n",
        encoding="utf-8",
    )
    p_src = py_bs.read_text(encoding="utf-8")
    p_tree = ast.parse(p_src)
    assert any(h["rule_code"] == "HARDCODED_STAT_LITERAL_IN_PLOT" for h in audit_script_v350_anti_gaming(p_src, p_tree, py_bs))
    v_hits = audit_script_v321_forensics(p_src, p_tree, py_bs, [])
    v_rules = {h["rule_code"] for h in v_hits}
    assert "SOLID_MARKER_ON_NON_FDR_Q" in v_rules
    assert "LEGEND_MARKER_SHAPE_PARITY" in v_rules
    assert "GROUP_HEADER_ENTITY_TAXONOMY_MISMATCH" in v_rules

    # Phase B: council-visual-check emits valid triad.seat_receipt.v2 with visual_pixel_anchor
    svg_p = tmp_path / "s17.svg"
    svg_p.write_bytes(svg_bytes)
    ba_p = tmp_path / "arrows.json"
    ba_p.write_text(json.dumps([{"patch_id": "patch_20", "value": 8.31}]), encoding="utf-8")
    rec_p = tmp_path / "rec_v5.json"
    rc = danqing_main(["council-visual-check", "--input", str(svg_p), "--seat-id", "V5", "--chunk-id", "s17.svg#L1-L1", "--bound-arrows-json", str(ba_p), "-o", str(rec_p)])
    assert rc == 0
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    assert rec["schema_version"] == "triad.seat_receipt.v2"
    assert rec["plugin"] == "danqing"
    assert rec["chunk_attestations"][0]["anchor_type"] == "visual_pixel_anchor"
    assert rec["chunk_attestations"][0]["measured_features"]["arrow_fidelity_hits"] == 1
