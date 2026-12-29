"""Comprehensive Danqing v4.0.0 Contract-First, B03-B09, Domain-Pack & Phase-5 tests."""
from __future__ import annotations

import hashlib
import json
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from danqing import (
    __version__,
    audit_oklch_ramp_uniformity,
    audit_panel_alignment,
    audit_pdf_collisions,
    compile_figure_spec,
    extract_pdf_text_untruncated,
    validate_figure_spec,
)
from danqing.certificate import build_fidelity_certificate, canonical_payload_sha256
from danqing.cli import main as cli_main
from danqing.cross_modal_forensics import _is_pvalue_header
from danqing.image_forensics import audit_image_duplications
from danqing.ir import ColorGroup, SemanticEntity
from danqing.manuscript_gatekeeper import audit_manuscript_bundle
from danqing.render_probes_v350 import _HARDCODED_ENTITY_STAT_RE
from danqing.script_repair import plan_figure_encoding
from danqing.solver import evaluate_gates
from danqing.triad_contract import (
    CANVAS_HIT_ARRAY_KEYS,
    TRIAD_ENVELOPE_SCHEMA,
    TRIAD_PPTX_MEDIA_SYNC_SCHEMA,
    TriadEnvelopeV1,
    load_merged_domain_pack_lists,
)
from danqing.visual_forensics_v321 import audit_script_v321_semantics
from danqing.visual_hygiene import audit_plotting_script, verify_figure_provenance_bundle
from danqing.visual_kb import load_domain_knowledge_context


def _make_minimal_pptx(pptx_path: Path, media_bytes: bytes, *, media_name: str = "image1.png") -> None:
    emu_w = int(8.0 * 914400)
    emu_h = int(4.0 * 914400)
    with zipfile.ZipFile(pptx_path, "w") as zf:
        zf.writestr(
            "ppt/presentation.xml",
            f'<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            f'<p:sldSz cx="{10 * 914400}" cy="{5 * 914400}"/></p:presentation>',
        )
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<p:cSld><p:spTree><p:pic>'
            '<p:blipFill><a:blip r:embed="rId1"/></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="91440" y="91440"/><a:ext cx="{emu_w}" cy="{emu_h}"/></a:xfrm></p:spPr>'
            '</p:pic></p:spTree></p:cSld></p:sld>',
        )
        zf.writestr(
            "ppt/slides/_rels/slide1.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rId1" Target="../media/{media_name}"/></Relationships>',
        )
        zf.writestr(f"ppt/media/{media_name}", media_bytes)


def test_version_and_contract_version_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert __version__ == "4.0.10"
    with pytest.raises(SystemExit) as exc:
        cli_main(["--version"])
    assert exc.value.code == 0
    assert "4.0.10" in capsys.readouterr().out

    rc = cli_main(["--contract-version"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["plugin"] == "danqing"
    assert payload["version"] == "4.0.10"
    assert payload["contract_major"] == 4
    assert TRIAD_ENVELOPE_SCHEMA in payload["supported_schemas"]


def test_b03_verify_slides_sync_default_exit_1_and_pptx_media(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    slides = tmp_path / "slides"
    plates = tmp_path / "plates"
    slides.mkdir()
    plates.mkdir()

    plate = Image.new("RGB", (400, 200), (255, 255, 255))
    dp = ImageDraw.Draw(plate)
    dp.rectangle([40, 40, 360, 140], fill=(30, 60, 120))
    plate_p = plates / "fig1.png"
    plate.save(plate_p)

    # Mismatched slide (extra black block)
    bad_slide = plate.copy()
    ImageDraw.Draw(bad_slide).rectangle([200, 150, 280, 190], fill=(10, 10, 10))
    bad_slide.save(slides / "slide_01.png")

    env_out = tmp_path / "sync_env.json"
    rc_def = cli_main([
        "verify-slides-sync",
        "--slides-dir", str(slides),
        "--plates-dir", str(plates),
        "--contract-out", str(env_out),
    ])
    _ = capsys.readouterr()
    assert rc_def == 1
    env = TriadEnvelopeV1.from_dict(json.loads(env_out.read_text(encoding="utf-8")))
    assert env.ok is False

    rc_no_fail = cli_main([
        "verify-slides-sync",
        "--slides-dir", str(slides),
        "--plates-dir", str(plates),
        "--no-fail-on-anomaly",
    ])
    _ = capsys.readouterr()
    assert rc_no_fail == 0

    # Authoritative verify-pptx-media (synced & stale)
    pptx_ok = tmp_path / "ok.pptx"
    _make_minimal_pptx(pptx_ok, plate_p.read_bytes())
    pptx_env = tmp_path / "pptx_env.json"
    rc_pm_ok = cli_main(["verify-pptx-media", str(pptx_ok), "--plates-dir", str(plates), "--contract-out", str(pptx_env)])
    pm_out = json.loads(capsys.readouterr().out)
    assert rc_pm_ok == 0
    assert pm_out["schema_version"] == TRIAD_PPTX_MEDIA_SYNC_SCHEMA
    assert pm_out["status"] == "SLIDES-SYNCED"
    assert TriadEnvelopeV1.from_dict(json.loads(pptx_env.read_text(encoding="utf-8"))).ok is True

    stale_buf = tmp_path / "stale.png"
    bad_slide.save(stale_buf)
    pptx_bad = tmp_path / "bad.pptx"
    _make_minimal_pptx(pptx_bad, stale_buf.read_bytes())
    rc_pm_bad = cli_main(["verify-pptx-media", str(pptx_bad), "--plates-dir", str(plates)])
    _ = capsys.readouterr()
    assert rc_pm_bad == 1
    rc_pm_nf = cli_main(["verify-pptx-media", str(pptx_bad), "--plates-dir", str(plates), "--no-fail-on-anomaly"])
    _ = capsys.readouterr()
    assert rc_pm_nf == 0


def test_b04_cert_vs_canvas_strict_and_all_10_hit_arrays(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert len(CANVAS_HIT_ARRAY_KEYS) == 10
    png = tmp_path / "fig_a.png"
    Image.new("RGB", (80, 60), (255, 255, 255)).save(png)
    png_sha = hashlib.sha256(png.read_bytes()).hexdigest()

    # 1. Tampered .cert.json signature caught
    cert = build_fidelity_certificate("figure", inputs=[], outputs=[png], gates={"g1": True}, base_dir=tmp_path)
    cert_p = Path(f"{png}.cert.json")
    cert_tampered = dict(cert, all_gates_passed=False)
    cert_p.write_text(json.dumps(cert_tampered), encoding="utf-8")
    rep_sig = verify_figure_provenance_bundle(tmp_path, require_all=True, serial=True)
    assert any(f["rule_code"] == "CERT_SIGNATURE_OR_SCHEMA_INVALID" for f in rep_sig["findings"])

    # 2. Valid cert signature but PNG bytes altered -> caught
    cert_p.write_text(json.dumps(cert), encoding="utf-8")
    # contract-out test on verify-cert
    cert_env = tmp_path / "cert_env.json"
    assert cli_main(["verify-cert", str(cert_p), "--contract-out", str(cert_env), "--json"]) == 0
    _ = capsys.readouterr()
    assert TriadEnvelopeV1.from_dict(json.loads(cert_env.read_text(encoding="utf-8"))).ok is True

    Image.new("RGB", (80, 60), (200, 200, 200)).save(png)
    rep_tampered_png = verify_figure_provenance_bundle(tmp_path, require_all=True, serial=True)
    assert any(f["rule_code"] == "CANVAS_PNG_TAMPERED_OR_PIL_PASTE_BYPASS" for f in rep_tampered_png["findings"])

    # 3. .canvas.json with render_probe_hits / anti_toy_hits and strict_passed=False all caught
    cert_p.unlink()
    Image.new("RGB", (80, 60), (255, 255, 255)).save(png)
    png_sha = hashlib.sha256(png.read_bytes()).hexdigest()
    canvas_p = Path(f"{png}.canvas.json")
    for hk in ("render_probe_hits", "anti_toy_hits"):
        cobj = {
            "output_sha256": png_sha,
            "strict_passed": True,
            "canvas_strings": ["Title"],
            **{k: [] for k in CANVAS_HIT_ARRAY_KEYS},
        }
        cobj[hk] = [{"rule_code": f"HIT_{hk.upper()}", "severity": "CRITICAL"}]
        canvas_p.write_text(json.dumps(cobj), encoding="utf-8")
        rep_h = verify_figure_provenance_bundle(tmp_path, require_all=True, serial=True)
        assert any(f["rule_code"] == f"HIT_{hk.upper()}" for f in rep_h["findings"])

    c_fail = {"output_sha256": png_sha, "strict_passed": False, "canvas_strings": ["x"]}
    canvas_p.write_text(json.dumps(c_fail), encoding="utf-8")
    rep_fail = verify_figure_provenance_bundle(tmp_path, require_all=True, serial=True)
    assert any(f["rule_code"] == "CANVAS_MANIFEST_FAILED" for f in rep_fail["findings"])


def test_b05_evidence_bundle_v2_0_and_script_repair(tmp_path: Path) -> None:
    bundle = {
        "schema_version": "gewu.evidence_bundle.v2.0",
        "project_id": "demo_v2",
        "design_constraints": {"unit_of_inference": "patient_id", "n_total": 18},
        "claims": [
            {"claim_id": "C1", "text": "Paired biomarker shifts after treatment", "claim_status": "supported"},
            {"claim_id": "C2", "statement": "Secondary endpoint unchanged", "claim_status": "null"},
        ],
        "negative_and_null_findings": [{"id": "N1", "detail": "No survival difference (FDR=0.42)"}],
    }
    bundle["bundle_sha256"] = canonical_payload_sha256(bundle)
    # Match visual_kb canonical sha excluding bundle_sha256
    clean = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
    bundle["bundle_sha256"] = hashlib.sha256(
        json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    bp = tmp_path / "evidence_bundle.json"
    bp.write_text(json.dumps(bundle), encoding="utf-8")

    loaded = load_domain_knowledge_context(bp)
    assert loaded["verified"] is True
    assert loaded["source_schema"] == "gewu.evidence_bundle.v2.0"

    plan = plan_figure_encoding(bp)
    assert plan["n_units"] == 18
    assert plan["unit_of_inference"] == "patient_id"
    assert len(plan["honest_null_annotations"]) >= 2
    assert plan["small_n_individual_points_required"] is True


def test_b08_pvalue_headers_light_card_apca_orb_env_print_dense_and_m1_exempt(tmp_path: Path) -> None:
    # 1. Proteomics/omics non-pvalue headers must NEVER be misclassified as P-value columns
    for col in (
        "ppm_value", "protein_value", "peptide_value", "tpm_value", "fpkm_value",
        "rpkm_value", "cp_value", "intensity_value", "lfq_value", "tmt_value",
        "rt_value", "mz_value",
    ):
        assert _is_pvalue_header(col) is False, f"False positive P-value header: {col}"
    for pcol in ("p_value", "pval", "p-value", "fdr", "padj", "adjusted p", "q_value"):
        assert _is_pvalue_header(pcol) is True, f"Missed real P-value header: {pcol}"

    # 2. Light card background fill skipped in APCA computation (no spurious 0.0)
    cgs = {
        "card": ColorGroup(
            group_id="card", panel_id="P1", role="fill", original_hex="#F8FAFC", current_hex="#F8FAFC",
            alpha=1.0, primitive_count=1, total_area_pt2=8000.0, min_mark_pt=40.0,
            sample_bbox=(0.0, 0.0, 100.0, 80.0), mark_kind="area",
        ),
        "fg": ColorGroup(
            group_id="fg", panel_id="P1", role="fill", original_hex="#1E293B", current_hex="#1E293B",
            alpha=1.0, primitive_count=1, total_area_pt2=400.0, min_mark_pt=10.0,
            sample_bbox=(10.0, 10.0, 50.0, 30.0), mark_kind="area",
        ),
    }
    ents = {
        "e_card": SemanticEntity(
            entity_id="e_card", label="card", category_group="P1", panels=["P1"],
            member_group_ids=["card"], original_hex="#F8FAFC", current_hex="#F8FAFC", tier="normal",
        ),
        "e_fg": SemanticEntity(
            entity_id="e_fg", label="series", category_group="P1", panels=["P1"],
            member_group_ids=["fg"], original_hex="#1E293B", current_hex="#1E293B", tier="normal",
        ),
    }
    diag = evaluate_gates(ents, {"e_card": "#F8FAFC", "e_fg": "#1E293B"}, "panel_scoped", color_groups=cgs)
    assert diag["g3_apca_min_lc"] >= 80.0
    assert "e_card" in diag["g3_apca_skipped_light_surfaces"]

    # 3. M3 ORB missing cv2 -> UNVERIFIED_ENV & clean=False
    rng = np.random.default_rng(7)
    img_p = tmp_path / "blot.png"
    arr = rng.integers(20, 230, size=(96, 96, 3), dtype=np.uint8)
    Image.fromarray(arr).save(img_p)
    orb_res = audit_image_duplications([img_p], require_orb=True)
    if not orb_res["cv2_orb_available"]:
        assert orb_res["status"] == "UNVERIFIED_ENV"
        assert orb_res["orb_status"] == "UNVERIFIED_ENV"
        assert orb_res["clean"] is False
        assert orb_res["unverified_env_count"] >= 1

    # 4. Static AST print_dense_cell on wide slide (>7.25 in)
    bad_sc = tmp_path / "wide_dense.py"
    bad_sc.write_text(
        "from danqing.mpl import savefig_verified\n"
        "savefig_verified(fig, 'out.png', target_width_in=10.0, typography_mode='print_dense_cell')\n",
        encoding="utf-8",
    )
    rep_pd = audit_plotting_script(bad_sc, target_width_in=10.0)
    assert any(f["rule_code"] == "PRINT_DENSE_MODE_ON_WIDE_SLIDE_FORBIDDEN" for f in rep_pd["findings"])

    # 5. M1 short-label exemptions loaded from domain packs
    short_ex = set(load_merged_domain_pack_lists()["canvas_short_label_exemptions"])
    for tok in ("d3", "repin1", "ex1", "ms2"):
        assert tok in short_ex
    ms_dir = tmp_path / "ms_m1"
    ms_dir.mkdir()
    for fn, col in (("fig1.svg", "#2B59C3"), ("fig2.svg", "#D64045")):
        (ms_dir / fn).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="200" height="120">'
            f'<rect x="20" y="20" width="40" height="40" fill="{col}"/>'
            f'<text x="40" y="75" font-size="10">repin1</text></svg>',
            encoding="utf-8",
        )
    ms_rep = audit_manuscript_bundle(ms_dir, output_dir=ms_dir / "out", compile_fixes=False)
    assert ms_rep["pass_m1_cross_figure_homology"]["cross_figure_inconsistent_entities"] == []


def test_phase3_ast_var_table_binding_and_domain_pack_regex(tmp_path: Path) -> None:
    import ast as _ast

    assert _HARDCODED_ENTITY_STAT_RE.search("EPHB4 +1.23")
    t_null = tmp_path / "null_res.tsv"
    t_null.write_text("gene\tfdr\nG1\t0.42\n", encoding="utf-8")
    t_sig = tmp_path / "sig_res.tsv"
    t_sig.write_text("gene\tfdr\nG2\t0.001\n", encoding="utf-8")
    sc = tmp_path / "plot_bound.py"
    src_txt = (
        "import pandas as pd\n"
        f"df_null = pd.read_csv({str(t_null)!r}, sep='\\t')\n"
        f"df_sig = pd.read_csv({str(t_sig)!r}, sep='\\t')\n"
        "def plot_panel(ax):\n"
        "    # note: null_res.tsv is unrelated comment\n"
        "    ax.scatter(df_sig['gene'], df_sig['fdr'])\n"
        "    ax.set_title('Hits FDR<0.05')\n"
    )
    sc.write_text(src_txt, encoding="utf-8")
    tree = _ast.parse(src_txt, filename=str(sc))
    hits = audit_script_v321_semantics(
        src_txt,
        tree,
        sc,
        [(7, "Hits FDR<0.05")],
        allow_bare_savefig=True,
    )
    assert not any(h["rule_code"] == "FDR_LABEL_WITHOUT_PASSING_FDR_DATA" for h in hits)


def test_phase5_panel_alignment_pdf_collisions_paperbanana_and_oklch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Panel alignment: aligned row + structured 2-stacked-vs-1-tall pass
    aligned_spec = {
        "unit": "pt",
        "panels": [
            {"id": "a", "x": 20, "y": 20, "width": 120, "height": 60},
            {"id": "b", "x": 20, "y": 92, "width": 120, "height": 60},
            {"id": "c", "x": 156, "y": 20, "width": 140, "height": 132, "row_span": 2},
        ],
    }
    res_al = audit_panel_alignment(aligned_spec, tolerance_pt=1.5)
    assert res_al["status"] == "ALIGNMENT-CLEAN"
    assert res_al["exit_code"] == 0

    misaligned_spec = {
        "unit": "pt",
        "panels": [
            {"id": "a", "x": 20, "y": 20, "width": 120, "height": 80, "col_span": 1},
            {"id": "b", "x": 156, "y": 24, "width": 128, "height": 80, "col_span": 1},
        ],
    }
    res_mis = audit_panel_alignment(misaligned_spec, tolerance_pt=1.5)
    assert res_mis["status"] == "FIX BEFORE DELIVERY"
    assert res_mis["exit_code"] == 1
    codes = {f["rule_code"] for f in res_mis["findings"]}
    assert "PANEL_ROW_EDGE_MISALIGNED" in codes
    assert "PANEL_ROW_WIDTH_UNEQUAL" in codes

    mis_p = tmp_path / "align.json"
    mis_p.write_text(json.dumps(misaligned_spec), encoding="utf-8")
    assert cli_main(["audit-alignment", str(mis_p), "--fail-on-anomaly"]) == 1
    _ = capsys.readouterr()

    single_res = audit_panel_alignment({"unit": "pt", "panels": [{"id": "a", "x": 0, "y": 0, "width": 100, "height": 80}]})
    assert single_res["status"] == "NOT AUDITABLE"
    assert single_res["exit_code"] == 2

    # 2. PDF collision forensics (honest UNVERIFIED_ENV when pymupdf absent + mock fitz overlap catch)
    dummy_pdf = tmp_path / "dummy.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    from unittest import mock as _mock
    with _mock.patch("danqing.pdf_collision_forensics_v4._load_pymupdf_module", return_value=None):
        no_fitz = audit_pdf_collisions(dummy_pdf, fitz_module=None)
    assert no_fitz["backend"] == "none"
    assert no_fitz["status"] == "UNVERIFIED_ENV"
    assert no_fitz["clean"] is False
    assert no_fitz["exit_code"] == 2

    class _Rect:
        def __init__(self, x0: float, y0: float, x1: float, y1: float) -> None:
            self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1

    class _Pt:
        def __init__(self, x: float, y: float) -> None:
            self.x, self.y = x, y

    class _FakePage:
        rect = _Rect(0, 0, 300, 200)

        def get_text(self, mode: str):
            if mode == "text":
                return "Alpha Beta"
            return {
                "blocks": [{
                    "lines": [{
                        "spans": [
                            {"text": "Alpha", "bbox": (50, 50, 90, 62)},
                            {"text": "Beta", "bbox": (70, 54, 110, 66)},
                        ]
                    }]
                }]
            }

        def get_drawings(self):
            return [{"items": [("l", _Pt(40, 56), _Pt(120, 56))]}]

    class _FakeDoc(list):
        def close(self) -> None:
            return None

    fake_fitz = types.SimpleNamespace(open=lambda _p: _FakeDoc([_FakePage()]))
    mock_col = audit_pdf_collisions(dummy_pdf, fitz_module=fake_fitz)
    mc_rules = {f["rule_code"] for f in mock_col["findings"]}
    assert "PDF_TEXT_TEXT_OVERLAP" in mc_rules
    assert "PDF_LEADER_LINE_TEXT_COLLISION" in mc_rules

    ext_ok = extract_pdf_text_untruncated(dummy_pdf, fitz_module=fake_fitz)
    assert ext_ok["backend"] == "pymupdf" and ext_ok["truncated"] is False and "Alpha" in ext_ok["text"]

    # 3. PaperBanana 5-stage loop & relay-arrow guard
    bad_spec = {
        "title": "Pipeline Architecture",
        "stages": [{"id": "s1", "label": "S1"}, {"id": "s2", "label": "S2"}],
        "nodes": [
            {"id": "n1", "label": "Input", "stage": "s1"},
            {"id": "r1", "label": "Relay", "stage": "s1", "kind": "relay"},
            {"id": "n2", "label": "Output", "stage": "s2"},
        ],
        "edges": [
            {"source": "n1", "target": "r1", "relation": "flow"},
            {"source": "r1", "target": "n2", "relation": "flow"},
            {"source": "n2", "target": "n2", "relation": "flow"},
        ],
    }
    vb = validate_figure_spec(bad_spec)
    assert vb["passed"] is False
    assert any("PAPERBANANA_FALSE_RELAY_NODE" in e for e in vb["errors"])
    assert any("PAPERBANANA_SELF_LOOP_RELAY" in e for e in vb["errors"])

    good_spec = {
        "title": "Clean Architecture",
        "stages": [{"id": "s1", "label": "Encode"}, {"id": "s2", "label": "Decode"}],
        "nodes": [
            {"id": "n1", "label": "Encoder", "stage": "s1"},
            {"id": "n2", "label": "Decoder", "stage": "s2"},
        ],
        "edges": [{"source": "n1", "target": "n2", "relation": "transforms", "label": "latent vector"}],
        "enforce_paperbanana_edges": True,
    }
    compiled = compile_figure_spec(good_spec, tmp_path / "pb.svg")
    assert set(compiled["paperbanana_pipeline"]["stages"].keys()) == {
        "retriever", "planner", "stylist", "visualizer", "critic"
    }

    # 4. OKLCH uniformity & dead-gray guard
    gray_rep = audit_oklch_ramp_uniformity(["#E5E5E5", "#B0B0B0", "#808080", "#404040"])
    assert gray_rep["is_dead_pure_gray"] is True
    assert any(f["rule_code"] == "DEAD_PURE_GRAY_SEMANTIC_RAMP" for f in gray_rep["findings"])

    good_ramp = audit_oklch_ramp_uniformity(["#E8EEF5", "#A9BED6", "#6A8EB8", "#2B59C3"])
    assert good_ramp["is_dead_pure_gray"] is False
    assert good_ramp["monotone"] is True
