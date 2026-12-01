import React, { useRef, useState } from "react";
import { Check, Download, Upload } from "lucide-react";
import { useTranslation } from "react-i18next";
import { useStudioStore } from "../store";
import { ModalDialog } from "./ModalDialog";

interface GateReport {
  target_name: string;
  compile_fixes: boolean;
  all_passes_clean: boolean;
  certificate_sha256: string;
  pass_m1_cross_figure_homology: {
    passed: boolean;
    shared_entity_labels: string[];
    cross_figure_inconsistent_entities: Array<Record<string, unknown>>;
  };
  pass_m2_typography: {
    passed: boolean;
    collapsed_count: number;
    items: Array<Record<string, unknown>>;
  };
  pass_m3_figures: {
    passed: boolean;
    figures: Array<{
      filename: string;
      apca_min_lc: number;
      fiber_bundle_5axis_pass: boolean;
      g0_locked_rasters: number;
      g6_geometry_identical: boolean;
    }>;
  };
  pass_m4_tables_and_prose: {
    passed: boolean;
    tables_audited: number;
    total_anomalies: number;
  };
  pass_m5_cross_modal: {
    passed: boolean;
    pairs_audited: number;
    contradictions_detected: number;
  };
}

interface AuditApiPayload {
  report: GateReport;
  referee_report_html: string;
  patch_text: string;
  passport_certificate: Record<string, unknown>;
}

function downloadTextBlob(content: string, filename: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function ManuscriptGateModal(): React.ReactElement {
  const { t } = useTranslation();
  const activeDialog = useStudioStore((s) => s.activeDialog);
  const closeDialog = useStudioStore((s) => s.closeDialog);
  const open = activeDialog === "manuscript";

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [compileFixes, setCompileFixes] = useState(false);
  const [paletteId, setPaletteId] = useState("cns_harmony_lineage");
  const [busy, setBusy] = useState(false);
  const [errMsg, setErrMsg] = useState("");
  const [payload, setPayload] = useState<AuditApiPayload | null>(null);

  const runAudit = async (sampleName: string): Promise<void> => {
    if (busy) return;
    setBusy(true);
    setErrMsg("");
    try {
      const fd = new FormData();
      fd.append("compile_fixes", String(compileFixes));
      fd.append("palette_id", paletteId);
      if (sampleName) {
        fd.append("sample", sampleName);
      } else if (selectedFile) {
        fd.append("file", selectedFile);
      } else {
        setErrMsg(t("manuscriptGate.noInputError"));
        setBusy(false);
        return;
      }
      const res = await fetch("/api/v2/manuscript/audit", {
        method: "POST",
        body: fd,
      });
      if (!res.ok) {
        const err = (await res.json().catch(() => ({}))) as { detail?: string };
        setErrMsg(err.detail || t("manuscriptGate.requestError"));
        setBusy(false);
        return;
      }
      const data = (await res.json()) as AuditApiPayload;
      setPayload(data);
    } catch {
      setErrMsg(t("manuscriptGate.requestError"));
    } finally {
      setBusy(false);
    }
  };

  const rep = payload?.report;

  return (
    <ModalDialog
      open={open}
      onClose={closeDialog}
      title={t("manuscriptGate.title")}
      closeLabel={t("export.close")}
      wide
      footer={
        <button type="button" className="dq-btn dq-btn--primary" onClick={closeDialog}>
          {t("export.close")}
        </button>
      }
    >
      <p style={{ margin: 0, color: "var(--text-2)", fontSize: 13 }}>
        {t("manuscriptGate.lead")}
      </p>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 10, alignItems: "center" }}>
        <input
          ref={fileInputRef}
          type="file"
          accept=".zip,.tar.gz,.tgz"
          className="visually-hidden"
          onChange={(e) => {
            const f = e.target.files?.[0] ?? null;
            setSelectedFile(f);
            e.currentTarget.value = "";
          }}
        />
        <button
          type="button"
          className="dq-btn"
          onClick={() => fileInputRef.current?.click()}
        >
          <Upload size={14} strokeWidth={1.6} aria-hidden="true" />
          <span>
            {selectedFile
              ? selectedFile.name
              : t("manuscriptGate.chooseArchive")}
          </span>
        </button>

        <button
          type="button"
          className="dq-btn dq-btn--primary"
          disabled={!selectedFile || busy}
          onClick={() => void runAudit("")}
        >
          {busy ? t("manuscriptGate.running") : t("manuscriptGate.runArchive")}
        </button>

        <button
          type="button"
          className="dq-btn"
          disabled={busy}
          onClick={() => void runAudit("self_manuscript")}
        >
          {t("manuscriptGate.runSelfDemo")}
        </button>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 16, alignItems: "center", fontSize: 12.5 }}>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={compileFixes}
            onChange={(e) => setCompileFixes(e.target.checked)}
          />
          <span>{t("manuscriptGate.compileToggle")}</span>
        </label>

        <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <span>{t("manuscriptGate.paletteLabel")}</span>
          <select
            value={paletteId}
            onChange={(e) => setPaletteId(e.target.value)}
            style={{
              padding: "4px 8px",
              borderRadius: 6,
              border: "1px solid var(--border-2)",
              background: "var(--bg-1)",
              color: "var(--text-1)",
            }}
          >
            <option value="cns_harmony_lineage">{t("palettes.manuscript.presets.cns_clean")}</option>
            <option value="okabe_ito">{t("manuscriptGate.paletteOkabeIto")}</option>
            <option value="npg">{t("manuscriptGate.paletteNpg")}</option>
          </select>
        </label>
      </div>

      {errMsg ? (
        <div style={{ color: "var(--danger, #b8423a)", fontSize: 12.5 }}>{errMsg}</div>
      ) : null}

      {rep ? (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
            <span
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 6,
                padding: "4px 10px",
                borderRadius: 999,
                fontWeight: 600,
                fontSize: 12,
                color: "#fff",
                background: rep.all_passes_clean ? "#2F7D6D" : "#B8423A",
              }}
            >
              <Check size={13} strokeWidth={2} aria-hidden="true" />
              <span>
                {rep.all_passes_clean
                  ? t("manuscriptGate.verdictClean")
                  : t("manuscriptGate.verdictNeedsFix")}
              </span>
            </span>

            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button
                type="button"
                className="dq-btn"
                onClick={() =>
                  downloadTextBlob(
                    payload?.referee_report_html || "",
                    "manuscript_referee_report.html",
                    "text/html",
                  )
                }
              >
                <Download size={13} strokeWidth={1.6} aria-hidden="true" />
                <span>{t("manuscriptGate.dlHtml")}</span>
              </button>
              <button
                type="button"
                className="dq-btn"
                onClick={() =>
                  downloadTextBlob(
                    payload?.patch_text || "",
                    "manuscript_tex_fixes.patch",
                    "text/plain",
                  )
                }
              >
                <Download size={13} strokeWidth={1.6} aria-hidden="true" />
                <span>{t("manuscriptGate.dlPatch")}</span>
              </button>
              <button
                type="button"
                className="dq-btn"
                onClick={() =>
                  downloadTextBlob(
                    JSON.stringify(payload?.passport_certificate || {}, null, 2),
                    "manuscript_passport.cert.json",
                    "application/json",
                  )
                }
              >
                <Download size={13} strokeWidth={1.6} aria-hidden="true" />
                <span>{t("manuscriptGate.dlCert")}</span>
              </button>
            </div>
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
              gap: 8,
            }}
          >
            {[
              {
                label: t("manuscriptGate.m1Label"),
                val: `${rep.pass_m1_cross_figure_homology.cross_figure_inconsistent_entities.length}`,
                ok: rep.pass_m1_cross_figure_homology.passed,
              },
              {
                label: t("manuscriptGate.m2Label"),
                val: `${rep.pass_m2_typography.collapsed_count}/${rep.pass_m2_typography.items.length}`,
                ok: rep.pass_m2_typography.passed,
              },
              {
                label: t("manuscriptGate.m3Label"),
                val: `${rep.pass_m3_figures.figures.length}`,
                ok: rep.pass_m3_figures.passed,
              },
              {
                label: t("manuscriptGate.m4Label"),
                val: `${rep.pass_m4_tables_and_prose.total_anomalies}`,
                ok: rep.pass_m4_tables_and_prose.passed,
              },
              {
                label: t("manuscriptGate.m5Label"),
                val: `${rep.pass_m5_cross_modal.contradictions_detected}/${rep.pass_m5_cross_modal.pairs_audited}`,
                ok: rep.pass_m5_cross_modal.passed,
              },
            ].map((card) => (
              <div
                key={card.label}
                style={{
                  padding: "10px 12px",
                  borderRadius: 8,
                  border: `1px solid ${card.ok ? "#2F7D6D" : "#B8423A"}`,
                  background: "var(--bg-2)",
                }}
              >
                <div style={{ fontSize: 11.5, color: "var(--text-2)" }}>{card.label}</div>
                <div style={{ fontSize: 18, fontWeight: 700, marginTop: 2 }}>{card.val}</div>
              </div>
            ))}
          </div>
        </div>
      ) : null}
    </ModalDialog>
  );
}
