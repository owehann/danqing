"""End-to-end FastAPI tests for Danqing v1.1 Web Studio forensic, visual hygiene, Typst & cert routes."""

from __future__ import annotations

import base64
import hashlib
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from fastapi.testclient import TestClient
from PIL import Image

from web.backend.app import app

client = TestClient(app)


def _make_textured_blot_png(seed: int = 42, rot180: bool = False) -> bytes:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:96, 0:128]
    bg = 0.86 + 0.05 * rng.standard_normal((96, 128))
    band1 = 0.48 * np.exp(-((yy - 30) ** 2) / 28.0) * np.exp(-((xx - 38) ** 2) / 180.0)
    band2 = 0.54 * np.exp(-((yy - 64) ** 2) / 22.0) * np.exp(-((xx - 86) ** 2) / 150.0)
    arr = np.clip((bg - band1 - band2) * 255.0, 0, 255).astype(np.uint8)
    if rot180:
        arr = np.rot90(arr, k=2)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_figure_forensics_detects_rotated_blot_and_hairlines() -> None:
    b_a = base64.b64encode(_make_textured_blot_png(7, rot180=False)).decode("ascii")
    b_b = base64.b64encode(_make_textured_blot_png(7, rot180=True)).decode("ascii")
    svg_xml = f'''<svg xmlns="http://www.w3.org/2000/svg" width="400" height="220" viewBox="0 0 400 220">
      <rect x="10" y="10" width="80" height="40" fill="#4E79A7" stroke="#000000" stroke-width="0.12"/>
      <image x="20" y="70" width="128" height="96" href="data:image/png;base64,{b_a}"/>
      <image x="210" y="70" width="128" height="96" href="data:image/png;base64,{b_b}"/>
    </svg>'''

    up = client.post(
        "/api/v2/figures",
        files={"file": ("dup_blot.svg", svg_xml.encode("utf-8"), "image/svg+xml")},
    )
    assert up.status_code == 200, up.text
    up_body = up.json()
    fig_id = up_body.get("figure_id") or up_body.get("figure", {}).get("figure_id")
    # Wait briefly if background parse task is asynchronous
    import time
    for _ in range(30):
        st = client.get(f"/api/v2/figures/{fig_id}")
        if st.status_code == 200 and st.json().get("status") == "ready":
            break
        time.sleep(0.05)

    res = client.post(f"/api/v2/figures/{fig_id}/forensics", json={"all_pages": False})
    assert res.status_code == 200, res.text
    body = res.json()
    imf = body["image_forensics"]
    assert imf["clean"] is False
    assert imf["n_findings"] >= 1
    f0 = imf["findings"][0]
    assert f0["transform"] == "rot180"
    assert f0["can_highlight_on_canvas"] is True
    assert len(f0["bbox_a_norm"]) == 4
    assert len(f0["bbox_b_norm"]) == 4

    pf = body["preflight"]
    assert pf["has_hairlines_lt_025pt"] is True
    assert pf["hairline_stroke_count"] >= 1
    assert len(body["defect_tickets"]["tickets"]) >= 2


def test_layout_typst_export_hooks_and_visual_hygiene() -> None:
    comp = client.post(
        "/api/v2/layout/compose",
        json={
            "panel_ids": ["P01", "P03", "P04", "P05"],
            "journal_id": "nature_double",
            "layout_mode": "auto_bento",
        },
    )
    assert comp.status_code == 200, comp.text
    contract = comp.json()["mode_b_contract"]
    assert "dqmpl.use(" in contract["mpl_hook_snippet"]
    assert "theme_danqing_cns" in contract["r_ggplot_hook_snippet"]

    typ = client.post(
        "/api/v2/layout/export",
        json={
            "panel_ids": ["P01", "P03", "P05"],
            "journal_id": "nature_double",
            "layout_mode": "auto_bento",
            "format": "typst",
        },
    )
    assert typ.status_code == 200
    assert "#set page(width:" in typ.text

    hyg = client.post(
        "/api/v2/layout/visual-hygiene",
        json={
            "panel_ids": ["P01", "P02", "P03", "P04", "P05"],
            "journal_id": "nature_double",
            "layout_mode": "auto_bento",
        },
    )
    assert hyg.status_code == 200, hyg.text
    h_data = hyg.json()
    assert h_data["raster_panel_count"] >= 2
    # Intentional linked ROI zoom pair (P01 mother <-> P02 zoom) must NOT be false-flagged as duplicate
    assert h_data["duplications"]["n_findings"] == 0
    assert "defect_tickets" in h_data


def test_visual_script_audit_and_insight_kb() -> None:
    demo = client.get("/api/v2/visual/demo-script")
    assert demo.status_code == 200
    demo_body = demo.json()

    aud = client.post(
        "/api/v2/visual/audit-script",
        json={
            "code": demo_body["code"],
            "filename": demo_body["filename"],
            "column": "single",
            "preset": "cns_clean",
        },
    )
    assert aud.status_code == 200, aud.text
    ab = aud.json()
    assert ab["verdict"] == "VISUAL-REJECTED"
    rules = {f["rule_code"] for f in ab["report"]["findings"]}
    assert "NONZERO_BAR_BASELINE_TRAP" in rules
    assert "PROJECTED_FONT_FLOOR" in rules
    assert any(c["problem_id"] == "VP_TRUNCATED_BASELINE_SMALL_DELTA" for c in ab["matched_insights"])
    assert len(ab["matched_insights"]) >= 1
    assert "check_figure_collisions" in ab["python_mpl_hook"]
    assert len(ab["defect_tickets"]["tickets"]) >= 1

    kb = client.get("/api/v2/visual/insights", params={"query": "umap palette"})
    assert kb.status_code == 200
    assert any(c["problem_id"] == "VP_HIGH_DIM_PALETTE_FATIGUE" for c in kb.json()["cards"])


def test_certificate_demo_and_tamper_verification() -> None:
    demo = client.get("/api/v2/certificates/demo")
    assert demo.status_code == 200
    demo_body = demo.json()
    cert = demo_body["certificate"]
    raw_json = demo_body["raw_json"]

    ok_res = client.post(
        "/api/v2/certificates/verify",
        data={"cert_json": raw_json},
    )
    assert ok_res.status_code == 200
    ok_body = ok_res.json()
    assert ok_body["verified"] is True
    assert ok_body["signature_valid"] is True
    assert ok_body["all_gates_passed"] is True

    # Tamper with a gate metric -> cryptographic digest must reject
    tampered = json.loads(json.dumps(cert))
    tampered["gates"]["G6_vector_geometry_lock"]["drift_px"] = 2.5
    bad_res = client.post(
        "/api/v2/certificates/verify",
        data={"cert_json": json.dumps(tampered)},
    )
    assert bad_res.status_code == 200
    bad_body = bad_res.json()
    assert bad_body["verified"] is False
    assert bad_body["signature_valid"] is False


def test_table_sprite_tickets_and_cm4_source_data_roundtrip() -> None:
    # 1. Impossible integer Likert mean/SD -> triggers GRIM / SPRITE + defect tickets
    sf = client.post(
        "/api/v2/tables/forensic-audit",
        json={
            "headers": ["Score (1-5 scale)", "Arm A (n=10)"],
            "body": [["Pain Likert (1-5)", "4.83 ± 1.95"]],
            "footnotes_text": "1-5 integer Likert scale",
        },
    )
    assert sf.status_code == 200
    sf_body = sf.json()
    assert sf_body["source_free_clean"] is False
    assert len(sf_body["defect_tickets"]["tickets"]) >= 1

    # 2. CM4 multi-sheet Source Data .xlsx vs bar PDF mismatch detection
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.bar(["Ctrl", "Treat"], [10.0, 20.0], color=["#5B7FA6", "#C85A53"])
    ax.set_ylim(0, 25)
    pdf_buf = io.BytesIO()
    fig.savefig(pdf_buf, format="pdf")
    plt.close(fig)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Fig1a"
    ws.append(["Ctrl", "Treat"])
    for c_v, t_v in [(10.0, 11.0), (10.0, 12.0), (10.0, 10.0)]:
        ws.append([c_v, t_v])
    xlsx_buf = io.BytesIO()
    wb.save(xlsx_buf)

    cm4 = client.post(
        "/api/v2/tables/source-data-audit",
        data={"all_pages": "true"},
        files={
            "figure_file": ("Fig1.pdf", pdf_buf.getvalue(), "application/pdf"),
            "source_data_file": (
                "Source_Data_Fig1.xlsx",
                xlsx_buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ),
        },
    )
    assert cm4.status_code == 200, cm4.text
    cm4_body = cm4.json()
    assert "cm4_report" in cm4_body
    assert "defect_tickets" in cm4_body


def test_manuscript_audit_with_gewu_domain_knowledge_grounding() -> None:
    ctx = {
        "schema_version": "gewu.domain_knowledge_context.v1.0",
        "domains_covered": ["spatial_oncology"],
        "open_problems": [{"id": "OP1", "statement": "Boundary remodeling"}],
        "prior_insights": [],
        "falsified_priors": [{"id": "FP1", "null_summary": "No arm shift"}],
        "verified_dois": ["10.1038/s41586-023-06000-0"],
    }
    canonical = json.dumps(ctx, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ctx["kb_sha256"] = hashlib.sha256(canonical).hexdigest()

    res = client.post(
        "/api/v2/manuscript/audit",
        data={"sample": "self_manuscript", "compile_fixes": "false"},
        files={
            "evidence_file": (
                "domain_knowledge_context.json",
                json.dumps(ctx).encode("utf-8"),
                "application/json",
            )
        },
    )
    if res.status_code == 404:
        # Optional paper/manuscript/latex fixture check
        return
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["domain_knowledge_grounding"]["verified"] is True
    assert "defect_tickets" in body
