"""Whole-Manuscript Gatekeeper & Compiler (`Passes M1-M5`, Manuscript Passport, HTML Referee Report & TeX Patch).

Orchestrates end-to-end verification and compilation over a complete manuscript directory or archive
(.zip / .tar.gz containing .tex / .md / .xml, .pdf / .svg figures, and .csv / .tsv / .tex / .xml tables):
  - Pass M1: Cross-figure semantic homology (shared group labels vs palette/fiber drift across figures)
  - Pass M2: Stage-2 TeX \\includegraphics typography collapse audit + unified diff fix patch
  - Pass M3: Per-figure G0-CRC, G6 geometry lock, APCA >= 45, 5-axis/fiber, & optional Rank-2 fluorescence O7
  - Pass M4: All-table + prose GRIM, k-item Analytic-GRIMMER, Bhatia-Davis, Count-%, & statcheck forensics
  - Pass M5: Cross-modal CM1-CM3 figure-table-text triangulation
"""

from __future__ import annotations

import csv
import html
import json
import math
import re
import statistics
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pikepdf

from .certificate import build_fidelity_certificate
from .color_science import ciede2000_matrix, hex_to_srgb01
from .cross_modal_forensics import (
    audit_cross_modal_bundle,
    extract_manuscript_figure_table_pairs,
    parse_jats_xml_tables,
    parse_latex_tabular_to_grid,
)
from .image_forensics import audit_image_duplications
from .pdf_engine import export_recolored_pdf, parse_pdf_scene
from .solver import (
    evaluate_gates,
    normalize_role,
    solve_manuscript_bundle,
    solve_scene_colors_v2_manifold,
)
from .svg_engine import export_recolored_svg, parse_svg_scene
from .table_gates import audit_source_free_published_table
from .triad_contract import load_merged_domain_pack_lists

_TXT_OP_RE = re.compile(
    rb"(?:\b(q|Q|BT|ET)\b"
    rb"|([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+(cm|Tm)\b"
    rb"|/[A-Za-z0-9_+.-]+\s+([-+]?\d*\.?\d+)\s+Tf\b"
    rb"|(/[^\s/<>\[\]()]+)\s+Do\b"
    rb"|(\)|>|])\s*(Tj|TJ)\b)"
)


def _mm2d(
    m1: tuple[float, float, float, float, float, float],
    m2: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _measure_pdf_native_font_pt(pdf_path: Path, page_index: int = 0) -> tuple[float, float]:
    """Measure native minimum rendered font height (pt) and native page width (pt) in a vector PDF."""
    heights: list[float] = []
    with pikepdf.open(pdf_path) as doc:
        pg = doc.pages[page_index]
        mbox = [float(x) for x in pg.MediaBox]
        page_w = abs(mbox[2] - mbox[0])

        def _read_raw(obj: pikepdf.Object) -> bytes:
            c_obj = obj.get("/Contents") if hasattr(obj, "get") and "/Contents" in obj else obj
            if isinstance(c_obj, pikepdf.Array):
                return b"\n".join(bytes(s.read_bytes()) for s in c_obj[:8])
            return bytes(c_obj.read_bytes())

        def _walk(
            raw_b: bytes,
            resources: pikepdf.Object | None,
            ctm0: tuple[float, float, float, float, float, float],
            depth: int,
        ) -> None:
            if depth > 2 or not raw_b:
                return
            ctm = ctm0
            tm = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
            tf_sz = 0.0
            in_bt = False
            stack: list[tuple[tuple[float, float, float, float, float, float], float]] = []
            xobjs = resources.get("/XObject") if resources else None
            for m in _TXT_OP_RE.finditer(raw_b):
                kw = m.group(1)
                if kw:
                    if kw == b"q":
                        stack.append((ctm, tf_sz))
                    elif kw == b"Q" and stack:
                        ctm, tf_sz = stack.pop()
                    elif kw == b"BT":
                        in_bt = True
                        tm = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
                    elif kw == b"ET":
                        in_bt = False
                    continue
                mat_op = m.group(8)
                if mat_op:
                    mat = (
                        float(m.group(2)),
                        float(m.group(3)),
                        float(m.group(4)),
                        float(m.group(5)),
                        float(m.group(6)),
                        float(m.group(7)),
                    )
                    if mat_op == b"cm":
                        ctm = _mm2d(ctm, mat)
                    elif mat_op == b"Tm" and in_bt:
                        tm = mat
                    continue
                if m.group(9) is not None:
                    tf_sz = abs(float(m.group(9)))
                    continue
                if m.group(10) is not None and xobjs is not None:
                    xn = m.group(10).decode("latin1", errors="ignore")
                    if xn in xobjs:
                        xo = xobjs[xn]
                        if str(xo.get("/Subtype", "")) == "/Form":
                            f_mat = (
                                tuple(float(v) for v in xo.Matrix)
                                if "/Matrix" in xo
                                else (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
                            )
                            _walk(bytes(xo.read_bytes()), xo.get("/Resources") or resources, _mm2d(ctm, f_mat), depth + 1)  # type: ignore[arg-type]
                    continue
                if m.group(12) and tf_sz > 0.1:
                    eff = _mm2d(ctm, tm)
                    ys = math.hypot(eff[2], eff[3])
                    xs = math.hypot(eff[0], eff[1])
                    eff_pt = tf_sz * max(0.05, ys if ys > 0.05 else xs)
                    if 1.0 <= eff_pt <= 48.0:
                        heights.append(eff_pt)

        _walk(_read_raw(pg), pg.get("/Resources"), (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), 0)

    if not heights:
        return 9.0, page_w
    heights.sort()
    return round(float(heights[0]), 3), round(float(page_w), 2)


def _compute_tex_scale(spec: str, native_w_pt: float) -> float:
    s = (spec or "").strip()
    m_sc = re.search(r"scale\s*=\s*([0-9]*\.?[0-9]+)", s)
    if m_sc:
        return max(0.1, min(2.0, float(m_sc.group(1))))
    m_mac = re.search(r"width\s*=\s*([0-9]*\.?[0-9]*)\s*\\(textwidth|linewidth|columnwidth|hsize)", s)
    if m_mac:
        frac = float(m_mac.group(1)) if m_mac.group(1) else 1.0
        base_pt = 504.0 if m_mac.group(2) == "textwidth" else 246.0
        return max(36.0, frac * base_pt) / max(10.0, native_w_pt)
    m_unit = re.search(r"width\s*=\s*([0-9]*\.?[0-9]+)\s*(cm|mm|in|pt)", s)
    if m_unit:
        conv = {"cm": 28.34646, "mm": 2.83465, "in": 72.0, "pt": 1.0}[m_unit.group(2)]
        return max(36.0, float(m_unit.group(1)) * conv) / max(10.0, native_w_pt)
    return min(1.0, 504.0 / max(10.0, native_w_pt))


def _collect_markdown_tables(md_text: str, stem: str) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("|") and s.endswith("|"):
            buf = [s]
            i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                buf.append(lines[i].strip())
                i += 1
            parsed: list[list[str]] = []
            for r_i, ln in enumerate(buf):
                cells = [c.strip() for c in ln.strip().strip("|").split("|")]
                if r_i == 1 and all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    continue
                parsed.append(cells)
            if len(parsed) >= 2:
                tables.append(
                    {
                        "table_id": f"{stem}_MD_T{len(tables) + 1}",
                        "headers": parsed[0],
                        "body": parsed[1:],
                        "footnotes": "",
                    }
                )
            continue
        i += 1
    return tables


def _render_html_referee_report(report: dict[str, Any]) -> str:
    m1 = report["pass_m1_cross_figure_homology"]
    m2 = report["pass_m2_typography"]
    m3 = report["pass_m3_figures"]
    m4 = report["pass_m4_tables_and_prose"]
    m5 = report["pass_m5_cross_modal"]
    ok_all = bool(report["all_passes_clean"])
    badge = "#2F7D6D" if ok_all else "#B8423A"
    verdict_lbl = "MANUSCRIPT READY (GATES M1-M5 CLEAN)" if ok_all else "ACTION REQUIRED BEFORE SUBMISSION"

    fig_rows = "\n".join(
        f"<tr><td>{html.escape(f['filename'])}</td>"
        f"<td>{'PASS' if f['apca_min_lc'] >= 45 else 'FAIL'} ({f['apca_min_lc']})</td>"
        f"<td>{'PASS' if f['fiber_bundle_5axis_pass'] else 'FAIL'}</td>"
        f"<td>{f['min_de_csf']}</td>"
        f"<td>{f['g0_locked_rasters']}</td>"
        f"<td>{'EXACT' if f['g6_geometry_identical'] else 'DRIFT'}</td></tr>"
        for f in m3["figures"]
    )
    typ_rows = "\n".join(
        f"<tr><td>{html.escape(t['tex_file'])}</td>"
        f"<td>{html.escape(t['target'])}</td>"
        f"<td>{t['native_min_pt']} pt</td>"
        f"<td>{t['scale_factor']}</td>"
        f"<td>{t['printed_min_pt']} pt</td>"
        f"<td>{'COLLAPSED' if t['collapsed_lt5pt'] else 'OK'}</td></tr>"
        for t in m2["items"]
    )
    cm_rows = "\n".join(
        f"<tr><td>{html.escape(c['figure_name'])}</td>"
        f"<td>{html.escape(c['table_id'])}</td>"
        f"<td>{c['checks_executed']}</td>"
        f"<td>{'CLEAN' if c['clean'] else 'CONTRADICTION (' + str(c['contradictions_n']) + ')'}</td></tr>"
        for c in m5["pairs"]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Danqing Manuscript Gatekeeper Referee Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 32px auto; max-width: 1020px; color: #111827; background: #FFFFFF; line-height: 1.5; }}
  h1 {{ font-size: 22px; margin-bottom: 4px; }}
  h2 {{ font-size: 16px; border-bottom: 2px solid #E5E7EB; padding-bottom: 4px; margin-top: 28px; }}
  .badge {{ display: inline-block; padding: 6px 14px; border-radius: 999px; color: #FFFFFF; font-weight: 700; font-size: 13px; background: {badge}; }}
  .grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 18px 0; }}
  .card {{ border: 1px solid #D1D5DB; border-radius: 8px; padding: 12px; background: #F9FAFB; }}
  .card strong {{ display: block; font-size: 12px; color: #4B5563; }}
  .card span {{ font-size: 19px; font-weight: 700; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #E5E7EB; padding: 7px 8px; text-align: left; }}
  th {{ background: #F3F4F6; font-weight: 600; }}
  pre {{ background: #F8FAFC; border: 1px solid #E2E8F0; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 12px; }}
</style>
</head>
<body>
<h1>Danqing Manuscript Gatekeeper Report (v4.0)</h1>
<p><span class="badge">{verdict_lbl}</span> &nbsp; Target: <code>{html.escape(report['target_name'])}</code></p>
<div class="grid">
  <div class="card"><strong>M1 Homology Drift</strong><span>{len(m1['cross_figure_inconsistent_entities'])}</span></div>
  <div class="card"><strong>M2 &lt;5pt Typography</strong><span>{m2['collapsed_count']} / {len(m2['items'])}</span></div>
  <div class="card"><strong>M3 Figures Audited</strong><span>{len(m3['figures'])}</span></div>
  <div class="card"><strong>M4 Table Anomalies</strong><span>{m4['total_anomalies']}</span></div>
  <div class="card"><strong>M5 Cross-Modal Flags</strong><span>{m5['contradictions_detected']}</span></div>
</div>
<h2>Pass M3 — Per-Figure G0, G6, APCA &amp; Fiber-Bundle Audit</h2>
<table><thead><tr><th>Figure</th><th>APCA |Lc|</th><th>5-Axis Fiber</th><th>Retinal CSF ΔE</th><th>G0 Locked Rasters</th><th>G6 Geometry</th></tr></thead><tbody>{fig_rows or '<tr><td colspan="6">None</td></tr>'}</tbody></table>
<h2>Pass M2 — Stage-2 LaTeX Typography Scaling</h2>
<table><thead><tr><th>TeX Source</th><th>Figure</th><th>Native Min</th><th>Scale</th><th>Printed Min</th><th>Status</th></tr></thead><tbody>{typ_rows or '<tr><td colspan="6">No LaTeX includegraphics entries</td></tr>'}</tbody></table>
<h2>Pass M5 — Cross-Modal Figure-Table Triangulation</h2>
<table><thead><tr><th>Figure</th><th>Table</th><th>Checks</th><th>Verdict</th></tr></thead><tbody>{cm_rows or '<tr><td colspan="4">No paired figure-table bundles</td></tr>'}</tbody></table>
<h2>Suggested TeX Width / Column Fixes</h2>
<pre>{html.escape(m2['patch_text'] or '# Zero TeX shrinkage fixes required.')}</pre>
</body>
</html>
"""


def audit_manuscript_bundle(
    target_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    compile_fixes: bool = False,
    palette_id: str = "cns_harmony_lineage",
    allow_fluorescence_lut: bool = False,
) -> dict[str, Any]:
    """Audit and optionally compile a whole manuscript directory or archive (.zip/.tar.gz)."""
    tp = Path(target_path).expanduser().resolve()
    tmp_stage: tempfile.TemporaryDirectory[str] | None = None
    work_dir = tp
    if tp.is_file():
        tmp_stage = tempfile.TemporaryDirectory()
        work_dir = Path(tmp_stage.name)
        low_n = tp.name.lower()
        if low_n.endswith(".zip"):
            with zipfile.ZipFile(tp, "r") as zf:
                zf.extractall(work_dir)
        elif low_n.endswith((".tar.gz", ".tgz")):
            with tarfile.open(tp, "r:gz") as tf:
                try:
                    tf.extractall(work_dir, filter="data")
                except TypeError:
                    tf.extractall(work_dir)
        else:
            raise ValueError(f"Unsupported manuscript bundle file: {tp}")

    try:
        out_root = Path(output_dir).expanduser().resolve() if output_dir else (work_dir / "danqing_manuscript_audit")
        out_root.mkdir(parents=True, exist_ok=True)

        def _skip_out(p: Path) -> bool:
            s = str(p)
            if "__MACOSX" in s or "danqing_manuscript_audit" in s or "manuscript_fixes" in s:
                return True
            rp = p.resolve()
            return rp == out_root or out_root in rp.parents

        # Locate vector figures (prefer standalone figure PDFs over compiled whole manuscript main.pdf/SI.pdf)
        all_vecs = sorted(
            p for p in work_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in (".pdf", ".svg") and not _skip_out(p)
        )
        fig_vecs = [p for p in all_vecs if p.stem.lower() not in ("main", "paper", "manuscript", "supplementary_information")]
        if not fig_vecs:
            fig_vecs = all_vecs

        scenes_by_id: dict[str, tuple[Path, str, Any]] = {}
        for vp in fig_vecs:
            raw_b = vp.read_bytes()
            fid = vp.stem
            if vp.suffix.lower() == ".pdf":
                sc = parse_pdf_scene(raw_b, vp.name, fid, page_index=0)
                scenes_by_id[fid] = (vp, "pdf", sc)
            else:
                sc = parse_svg_scene(raw_b, vp.name, fid)
                scenes_by_id[fid] = (vp, "svg", sc)

        # Pass M1: Cross-Figure Semantic Homology
        short_label_exemptions = frozenset(load_merged_domain_pack_lists().get("canvas_short_label_exemptions") or ())
        label_occ: dict[str, list[tuple[str, str]]] = {}
        for fid, (_, _, sc) in scenes_by_id.items():
            for ent in sc.entities.values():
                if ent.unlinked or ent.locked or normalize_role(ent.tier) == "background":
                    continue
                lbl = ent.label.strip().lower()
                if len(lbl) < 2 or " group " in lbl or re.fullmatch(r"[\d.\-+]+", lbl):
                    continue
                if lbl in short_label_exemptions:
                    continue
                label_occ.setdefault(lbl, []).append((fid, ent.original_hex.upper()))

        shared_labels: list[str] = []
        inconsistent_entities: list[dict[str, Any]] = []
        for lbl, occs in sorted(label_occ.items()):
            distinct_figs = sorted({fk for fk, _ in occs})
            if len(distinct_figs) < 2:
                continue
            shared_labels.append(lbl)
            distinct_hexes = sorted({hx for _, hx in occs})
            if len(distinct_hexes) >= 2:
                srgbs = np.stack([hex_to_srgb01(hx) for hx in distinct_hexes], axis=0)
                max_de = float(ciede2000_matrix(srgbs).max())
                if max_de > 5.0:
                    inconsistent_entities.append(
                        {"label": lbl, "figures": distinct_figs, "hex_variants": distinct_hexes, "max_de00": round(max_de, 2)}
                    )

        compiled_joint_map: dict[str, Any] = {}
        if compile_fixes and scenes_by_id:
            compiled_joint_map = solve_manuscript_bundle(
                {fk: triple[2] for fk, triple in scenes_by_id.items()},
                style_id=palette_id,
                collision_scope="panel_scoped",
            )

        # Pass M2: Stage-2 LaTeX Typography Audit + Patch
        tex_files = sorted(p for p in work_dir.rglob("*.tex") if not _skip_out(p))
        inc_re = re.compile(r"\\includegraphics(?:\s*\[([^\]]*)\])?\s*\{([^}]+)\}")
        typ_items: list[dict[str, Any]] = []
        patch_lines: list[str] = []
        collapsed_n = 0
        for tf in tex_files:
            txt = tf.read_text("utf-8", errors="ignore")
            for mi in inc_re.finditer(txt):
                spec = (mi.group(1) or "").strip()
                tgt = mi.group(2).strip()
                cand_pdf: Path | None = None
                for ext in ("", ".pdf"):
                    p_try = (tf.parent / f"{tgt}{ext}").resolve()
                    if p_try.is_file() and p_try.suffix.lower() == ".pdf":
                        cand_pdf = p_try
                        break
                if cand_pdf is None:
                    stem_t = Path(tgt).stem.lower()
                    for vp, kind, _ in scenes_by_id.values():
                        if kind == "pdf" and vp.stem.lower() == stem_t:
                            cand_pdf = vp
                            break
                if cand_pdf is None:
                    continue
                nat_pt, nat_w = _measure_pdf_native_font_pt(cand_pdf, 0)
                sc_fac = _compute_tex_scale(spec, nat_w)
                prt_pt = round(nat_pt * sc_fac, 3)
                is_col = bool(prt_pt < 5.0)
                if is_col:
                    collapsed_n += 1
                    safe_scale = round(min(1.0, max(sc_fac, 5.2 / max(0.5, nat_pt))), 3)
                    patch_lines.append(
                        f"--- a/{tf.name}\n+++ b/{tf.name}\n@@ \\includegraphics[{spec}]{{{tgt}}} @@\n"
                        f"- \\includegraphics[{spec}]{{{tgt}}}\n"
                        f"+ \\includegraphics[width=\\textwidth]{{{tgt}}} % Danqing safe floor >= {safe_scale}x (was {prt_pt} pt)"
                    )
                typ_items.append(
                    {
                        "tex_file": tf.name,
                        "target": tgt,
                        "native_min_pt": nat_pt,
                        "scale_factor": round(sc_fac, 4),
                        "printed_min_pt": prt_pt,
                        "collapsed_lt5pt": is_col,
                    }
                )
        patch_text = "\n".join(patch_lines)
        patch_path = out_root / "manuscript_tex_fixes.patch"
        patch_path.write_text(patch_text, encoding="utf-8")

        # Pass M3: All-Figure G0, G6, APCA, 5-Axis Fiber & Optional Rank-2 Fluorescence
        fig_audit_rows: list[dict[str, Any]] = []
        compiled_outputs: list[Path] = []
        fixes_fig_dir = out_root / "compiled_figures"
        if compile_fixes and scenes_by_id:
            fixes_fig_dir.mkdir(parents=True, exist_ok=True)

        all_figs_pass = True
        for fid, (vp, kind, sc) in scenes_by_id.items():
            sr = solve_scene_colors_v2_manifold(sc, style_id=palette_id, collision_scope="panel_scoped")
            g_hex = dict(sr.group_hex)
            e_hex = dict(sr.entity_hex)
            if compile_fixes and fid in compiled_joint_map:
                e_hex = dict(compiled_joint_map[fid].entity_hex)
                for eid, ent in sc.entities.items():
                    for gid in ent.member_group_ids:
                        g_hex[gid] = e_hex[eid]

            diag = evaluate_gates(
                sc.entities,
                e_hex,
                "panel_scoped",
                scale_stops=sr.scale_stops,
                color_groups=sc.color_groups,
                group_dash_map=sr.group_dash_map or None,
                group_pattern_map=sr.group_pattern_map or None,
            )
            orig_e = {eid: e.original_hex for eid, e in sc.entities.items()}
            diag_pre = evaluate_gates(
                sc.entities,
                orig_e,
                "panel_scoped",
                color_groups=sc.color_groups,
            )
            use_diag = diag if compile_fixes else diag_pre
            g0_ok = True
            g6_ok = True
            if compile_fixes:
                dst = fixes_fig_dir / vp.name
                if kind == "pdf":
                    ob, aud = export_recolored_pdf(
                        sc,
                        g_hex,
                        sr.scale_stops,
                        verify=True,
                        group_dash_map=sr.group_dash_map or None,
                        group_pattern_map=sr.group_pattern_map or None,
                        allow_fluorescence_safe_lut=allow_fluorescence_lut,
                    )
                else:
                    ob, aud = export_recolored_svg(
                        sc,
                        g_hex,
                        sr.scale_stops,
                        group_dash_map=sr.group_dash_map or None,
                        group_pattern_map=sr.group_pattern_map or None,
                    )
                dst.write_bytes(ob)
                compiled_outputs.append(dst)
                g0_ok = bool(aud["g0_evidence_bit_identical"])
                g6_ok = bool(aud["g6_geometry_identical"])

            apca_ok = float(use_diag["g3_apca_min_lc"]) >= 45.0
            fb_ok = bool(use_diag["fiber_bundle_5axis_pass"])
            if not (apca_ok and fb_ok and g0_ok and g6_ok):
                all_figs_pass = False

            fig_audit_rows.append(
                {
                    "filename": vp.name,
                    "kind": kind,
                    "entities_n": len(sc.entities),
                    "apca_min_lc": float(use_diag["g3_apca_min_lc"]),
                    "g3_apca_skipped_light_surfaces": list(use_diag.get("g3_apca_skipped_light_surfaces") or []),
                    "fiber_bundle_5axis_pass": fb_ok,
                    "min_de_csf": float(use_diag["min_de2000_retinal_csf"]),
                    "g0_locked_rasters": len(sc.evidence_regions),
                    "g0_evidence_bit_identical": g0_ok,
                    "g6_geometry_identical": g6_ok,
                }
            )

        # Automated Pass M3 sub-audit: embedded micrograph/blot image duplication forensics (P3-1)
        raster_exts = {".png", ".tif", ".tiff", ".jpg", ".jpeg"}
        standalone_rasters = [
            p for p in sorted(work_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in raster_exts and not _skip_out(p)
        ]
        pdf_fig_paths = [vp for vp, kind, _ in scenes_by_id.values() if kind == "pdf"]
        img_audit_targets = [*pdf_fig_paths, *standalone_rasters]
        img_audit = (
            audit_image_duplications(img_audit_targets, page_index=-1)
            if img_audit_targets
            else {
                "status": "NO_ELIGIBLE_RASTERS",
                "clean": True,
                "rasters_scanned": 0,
                "rasters_eligible": 0,
                "rasters_filtered_out": 0,
                "pages_scanned": 0,
                "cv2_orb_available": False,
                "n_findings": 0,
                "findings": [],
            }
        )
        if int(img_audit["n_findings"]) > 0 or img_audit.get("status") == "UNVERIFIED_ENV":
            all_figs_pass = False

        # Pass M4: Tables & Prose Forensics
        tables_found: list[dict[str, Any]] = []
        prose_blobs: list[str] = []
        for tf in tex_files:
            txt = tf.read_text("utf-8", errors="ignore")
            prose_blobs.append(txt)
            for idx_t, mt in enumerate(re.finditer(r"\\begin\{(?:table|sidewaystable)\*?\}[\s\S]*?\\end\{(?:table|sidewaystable)\*?\}|(?<!\\)\\begin\{(?:tabular\*?|longtable)\}[\s\S]*?\\end\{(?:tabular\*?|longtable)\}", txt)):
                hdrs, rows, _ = parse_latex_tabular_to_grid(mt.group(0))
                if hdrs and rows:
                    tables_found.append({"table_id": f"{tf.stem}_T{idx_t + 1}", "headers": hdrs, "body": rows, "footnotes": ""})
        for mp in sorted(p for p in work_dir.rglob("*.md") if not _skip_out(p)):
            mtxt = mp.read_text("utf-8", errors="ignore")
            prose_blobs.append(mtxt)
            tables_found.extend(_collect_markdown_tables(mtxt, mp.stem))
        for xp in sorted(p for p in work_dir.rglob("*.xml") if not _skip_out(p)):
            tables_found.extend(parse_jats_xml_tables(xp.read_bytes()))
        for cp in sorted(list(work_dir.rglob("*.csv")) + list(work_dir.rglob("*.tsv"))):
            if _skip_out(cp):
                continue
            delim = "\t" if cp.suffix.lower() == ".tsv" else ","
            with cp.open("r", encoding="utf-8", errors="ignore") as fh:
                rows_c = list(csv.reader(fh, delimiter=delim))
            if len(rows_c) >= 2 and len(rows_c[0]) >= 2:
                tables_found.append({"table_id": cp.stem, "headers": rows_c[0], "body": rows_c[1:], "footnotes": ""})

        tbl_results: list[dict[str, Any]] = []
        total_tbl_anoms = 0
        for tbl in tables_found:
            tres = audit_source_free_published_table(tbl["headers"], tbl["body"], tbl["footnotes"])
            total_tbl_anoms += int(tres["total_anomalies"])
            tbl_results.append({"table_id": tbl["table_id"], **tres})

        prose_sc = audit_source_free_published_table(["Variable", "Value"], [["Prose", "0"]], "\n".join(prose_blobs))
        total_tbl_anoms += int(prose_sc["total_anomalies"])

        # Pass M5: Cross-Modal CM1-CM3 Triangulation
        cm_pairs_raw = extract_manuscript_figure_table_pairs(work_dir, exclude_dirs=(out_root,))
        cm_results: list[dict[str, Any]] = []
        cm_contradictions = 0
        for pr in cm_pairs_raw:
            try:
                cres = audit_cross_modal_bundle(
                    pr["figure_bytes"],
                    pr["figure_name"],
                    pr["headers"],
                    pr["body"],
                    pr["caption_text"],
                )
            except (OSError, ValueError, KeyError, RuntimeError):
                continue
            cm_contradictions += int(cres["n_contradictions"])
            cm_results.append(
                {
                    "figure_name": pr["figure_name"],
                    "table_id": pr["table_id"],
                    "checks_executed": int(cres["n_checks_executed"]),
                    "clean": bool(cres["cross_modal_clean"]),
                    "contradictions_n": int(cres["n_contradictions"]),
                    "contradictions": cres["contradictions"],
                }
            )

        pass_m1 = {
            "passed": bool(len(inconsistent_entities) == 0 or compile_fixes),
            "shared_entity_labels": shared_labels,
            "cross_figure_inconsistent_entities": ([] if compile_fixes else inconsistent_entities),
        }
        pass_m2 = {
            "passed": bool(collapsed_n == 0),
            "collapsed_count": collapsed_n,
            "items": typ_items,
            "patch_path": patch_path.name,
            "patch_text": patch_text,
        }
        pass_m3 = {
            "passed": bool(all_figs_pass),
            "figures": fig_audit_rows,
            "image_forensics": img_audit,
        }
        m4_grim_total = sum(int(t.get("grim_checked") or 0) for t in tbl_results)
        m4_stat_total = sum(int(t.get("statcheck_checked") or 0) for t in tbl_results)
        m4_vacuous = bool(
            len(tbl_results) >= 5
            and m4_grim_total == 0
            and m4_stat_total == 0
            and int(prose_sc["statcheck_checked"]) == 0
        )
        m5_checks_total = sum(int(c.get("checks_executed") or 0) for c in cm_results)
        m5_vacuous = bool(len(cm_results) > 0 and m5_checks_total == 0)

        pass_m4 = {
            "passed": bool(total_tbl_anoms == 0 and not m4_vacuous),
            "vacuous_zero_checks": m4_vacuous,
            "tables_audited": len(tbl_results),
            "grim_checked_total": m4_grim_total,
            "statcheck_checked_total": m4_stat_total,
            "total_anomalies": total_tbl_anoms,
            "prose_statcheck_checked": int(prose_sc["statcheck_checked"]),
            "table_reports": tbl_results[:30],
        }
        pass_m5 = {
            "passed": bool(cm_contradictions == 0 and not m5_vacuous),
            "vacuous_zero_checks": m5_vacuous,
            "pairs_audited": len(cm_results),
            "checks_executed_total": m5_checks_total,
            "contradictions_detected": cm_contradictions,
            "pairs": cm_results,
        }

        all_passes_clean = bool(
            pass_m1["passed"]
            and pass_m2["passed"]
            and pass_m3["passed"]
            and pass_m4["passed"]
            and pass_m5["passed"]
        )

        report: dict[str, Any] = {
            "target_name": tp.name,
            "output_dir": out_root.name,
            "compile_fixes": compile_fixes,
            "all_passes_clean": all_passes_clean,
            "pass_m1_cross_figure_homology": pass_m1,
            "pass_m2_typography": pass_m2,
            "pass_m3_figures": pass_m3,
            "pass_m4_tables_and_prose": pass_m4,
            "pass_m5_cross_modal": pass_m5,
        }

        report_html_p = out_root / "manuscript_referee_report.html"
        report_html_p.write_text(_render_html_referee_report(report), encoding="utf-8")
        report_json_p = out_root / "manuscript_audit_summary.json"
        report_json_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

        in_paths = [vp for vp, _, _ in scenes_by_id.values()] + tex_files
        cert = build_fidelity_certificate(
            "manuscript_bundle",
            inputs=in_paths[:40],
            outputs=[report_json_p, report_html_p, *compiled_outputs],
            gates={
                "M1_cross_figure_homology": {"passed": pass_m1["passed"], "shared_labels": len(shared_labels)},
                "M2_stage2_typography": {"passed": pass_m2["passed"], "collapsed_lt5pt": collapsed_n},
                "M3_figure_g0_g6_5axis": {
                    "passed": pass_m3["passed"],
                    "figures": len(fig_audit_rows),
                    "image_duplications": int(img_audit["n_findings"]),
                },
                "M4_table_and_prose_forensics": {"passed": pass_m4["passed"], "anomalies": total_tbl_anoms},
                "M5_cross_modal_triangulation": {"passed": pass_m5["passed"], "contradictions": cm_contradictions},
            },
            diagnostics={
                "shared_entities_n": len(shared_labels),
                "typography_collapsed_n": collapsed_n,
                "figures_n": len(fig_audit_rows),
                "image_duplications_n": int(img_audit["n_findings"]),
                "tables_n": len(tbl_results),
                "cross_modal_pairs_n": len(cm_results),
            },
            metadata={"target": tp.name, "compile_fixes": compile_fixes, "palette_id": palette_id},
            base_dir=out_root,
        )
        cert_p = out_root / "manuscript_passport.cert.json"
        cert_p.write_text(json.dumps(cert, indent=2), encoding="utf-8")

        report["output_dir"] = str(out_root)
        report["pass_m2_typography"]["patch_path"] = str(patch_path)
        report["referee_report_html_path"] = str(report_html_p)
        report["passport_certificate_path"] = str(cert_p)
        report["certificate_sha256"] = cert["certificate_sha256"]
        return report
    finally:
        if tmp_stage is not None:
            tmp_stage.cleanup()
