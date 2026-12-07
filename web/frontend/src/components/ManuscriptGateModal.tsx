import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import { Check, Copy, Download, FileCode2, Search, ShieldCheck, Sparkles, Upload } from "lucide-react";
import { useTranslation } from "react-i18next";
import { useStudioStore } from "../store";
import { ModalDialog } from "./ModalDialog";

type HubTab = "bundle" | "code_doctor" | "cert_verify";
type TargetColumnTier = "single" | "one_half" | "double" | "slide";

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
    image_forensics?: {
      clean: boolean;
      n_findings: number;
    };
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
  domain_knowledge_grounding?: {
    filename: string;
    verified: boolean;
    source_schema: string;
    errors: string[];
    domains_covered: string[];
    verified_dois_count: number;
  } | null;
  defect_tickets?: Record<string, unknown>;
  referee_report_html: string;
  patch_text: string;
  passport_certificate: Record<string, unknown>;
}

interface VisualInsightCard {
  problem_id: string;
  modality: string;
  visual_problem: string;
  recommended_visual_insight: string;
  linked_gate: string;
  tags: string[];
}

interface ScriptAuditPayload {
  verdict: "VISUAL-CLEAN" | "VISUAL-REJECTED";
  column: TargetColumnTier;
  target_width_mm: number;
  report: {
    passed: boolean;
    findings: Array<{
      rule_code: string;
      severity: string;
      line?: number;
      detail: string;
    }>;
  };
  matched_insights: VisualInsightCard[];
  python_mpl_hook: string;
  r_ggplot_hook: string;
  defect_tickets: {
    tickets: Array<Record<string, unknown>>;
  } & Record<string, unknown>;
}

interface CertVerifyPayload {
  filename: string;
  verified: boolean;
  signature_valid: boolean;
  all_gates_passed: boolean;
  artifact_files_supplied: boolean;
  files_verified: boolean | null;
  checked_file_count: number;
  modality: string;
  schema_version: string;
  certificate_sha256: string;
  gates: Record<string, unknown>;
  errors: string[];
}

const KNOWN_INSIGHT_IDS = new Set([
  "VP_TRUNCATED_BASELINE_SMALL_DELTA",
  "VP_DOMINANT_CLASS_CRUSHES_MINOR",
  "VP_SMALL_N_DISTRIBUTION_OVERCLAIM",
  "VP_SPATIAL_MULTINODULE_CONTINUITY",
  "VP_SIGNED_POLAR_DIRECTIONALITY",
  "VP_HIGH_DIM_PALETTE_FATIGUE",
  "VP_DUAL_AXIS_CONFUSION",
  "VP_MULTIMODAL_GAP_SCHEMATIC",
]);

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
  const tabBaseId = useId();

  const [hubTab, setHubTab] = useState<HubTab>("bundle");

  // Tab 1: Manuscript Bundle Gatekeeper state
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const evidenceInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [evidenceFile, setEvidenceFile] = useState<File | null>(null);
  const [compileFixes, setCompileFixes] = useState(false);
  const [paletteId, setPaletteId] = useState("cns_harmony_lineage");
  const [busy, setBusy] = useState(false);
  const [errMsg, setErrMsg] = useState("");
  const [payload, setPayload] = useState<AuditApiPayload | null>(null);

  // Tab 2: Code Doctor & Visual Insight KB state
  const pyInputRef = useRef<HTMLInputElement | null>(null);
  const [scriptCode, setScriptCode] = useState("");
  const [scriptFilename, setScriptFilename] = useState("plot_figure.py");
  const [codeColTier, setCodeColTier] = useState<TargetColumnTier>("single");
  const [codeBusy, setCodeBusy] = useState(false);
  const [codeAudit, setCodeAudit] = useState<ScriptAuditPayload | null>(null);
  const [copiedHookKind, setCopiedHookKind] = useState<"py" | "r" | null>(null);
  const [catalogCards, setCatalogCards] = useState<VisualInsightCard[]>([]);
  const [kbQuery, setKbQuery] = useState("");

  // Tab 3: Certificate Verifier state
  const certInputRef = useRef<HTMLInputElement | null>(null);
  const certArtifactsRef = useRef<HTMLInputElement | null>(null);
  const [certFile, setCertFile] = useState<File | null>(null);
  const [certArtifacts, setCertArtifacts] = useState<File[]>([]);
  const [certBusy, setCertBusy] = useState(false);
  const [certResult, setCertResult] = useState<CertVerifyPayload | null>(null);

  useEffect(() => {
    if (!open || catalogCards.length > 0) return;
    void (async () => {
      try {
        const res = await fetch("/api/v2/visual/insights?limit=12");
        if (res.ok) {
          const data = (await res.json()) as { cards: VisualInsightCard[] };
          setCatalogCards(data.cards || []);
        }
      } catch {
        // Ignore offline fallback
      }
    })();
  }, [open, catalogCards.length]);

  const runBundleAudit = async (sampleName: string): Promise<void> => {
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
      if (evidenceFile) {
        fd.append("evidence_file", evidenceFile);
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

  const executeScriptAudit = async (
    codeText: string,
    fname: string,
    colTier: TargetColumnTier,
  ): Promise<void> => {
    if (!codeText.trim() || codeBusy) return;
    setCodeBusy(true);
    try {
      const res = await fetch("/api/v2/visual/audit-script", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          code: codeText,
          filename: fname,
          column: colTier,
          preset: "cns_clean",
        }),
      });
      if (res.ok) {
        const data = (await res.json()) as ScriptAuditPayload;
        setCodeAudit(data);
      }
    } finally {
      setCodeBusy(false);
    }
  };

  const loadAndRunDemoScript = async (): Promise<void> => {
    if (codeBusy) return;
    setCodeBusy(true);
    try {
      const res = await fetch("/api/v2/visual/demo-script");
      if (!res.ok) return;
      const demo = (await res.json()) as {
        filename: string;
        column: TargetColumnTier;
        code: string;
      };
      setScriptFilename(demo.filename);
      setCodeColTier(demo.column);
      setScriptCode(demo.code);
      const audRes = await fetch("/api/v2/visual/audit-script", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          code: demo.code,
          filename: demo.filename,
          column: demo.column,
          preset: "cns_clean",
        }),
      });
      if (audRes.ok) {
        setCodeAudit((await audRes.json()) as ScriptAuditPayload);
      }
    } finally {
      setCodeBusy(false);
    }
  };

  const runCertVerify = async (): Promise<void> => {
    if (!certFile || certBusy) return;
    setCertBusy(true);
    try {
      const fd = new FormData();
      fd.append("cert_file", certFile);
      for (const af of certArtifacts) {
        fd.append("artifact_files", af);
      }
      const res = await fetch("/api/v2/certificates/verify", {
        method: "POST",
        body: fd,
      });
      if (res.ok) {
        setCertResult((await res.json()) as CertVerifyPayload);
      }
    } finally {
      setCertBusy(false);
    }
  };

  const runDemoCertVerify = async (): Promise<void> => {
    if (certBusy) return;
    setCertBusy(true);
    try {
      const demoRes = await fetch("/api/v2/certificates/demo");
      if (!demoRes.ok) return;
      const demo = (await demoRes.json()) as {
        filename: string;
        raw_json?: string;
        certificate: Record<string, unknown>;
      };
      const fd = new FormData();
      fd.append("cert_json", demo.raw_json || JSON.stringify(demo.certificate));
      const verRes = await fetch("/api/v2/certificates/verify", {
        method: "POST",
        body: fd,
      });
      if (verRes.ok) {
        const verData = (await verRes.json()) as CertVerifyPayload;
        verData.filename = demo.filename;
        setCertResult(verData);
      }
    } finally {
      setCertBusy(false);
    }
  };

  const matchedIds = useMemo(
    () => new Set((codeAudit?.matched_insights ?? []).map((c) => c.problem_id)),
    [codeAudit],
  );

  const displayedInsights = useMemo(() => {
    const q = kbQuery.trim().toLowerCase();
    const base = [...catalogCards].sort((a, b) => {
      const am = matchedIds.has(a.problem_id) ? 1 : 0;
      const bm = matchedIds.has(b.problem_id) ? 1 : 0;
      return bm - am;
    });
    if (!q) return base;
    return base.filter((card) => {
      const hasI18n = KNOWN_INSIGHT_IDS.has(card.problem_id);
      const locTitle = hasI18n ? t(`manuscriptGate.insights.${card.problem_id}.title`) : card.problem_id;
      const locProb = hasI18n ? t(`manuscriptGate.insights.${card.problem_id}.problem`) : card.visual_problem;
      const locSol = hasI18n ? t(`manuscriptGate.insights.${card.problem_id}.solution`) : card.recommended_visual_insight;
      const hay = `${card.problem_id} ${card.modality} ${(card.tags || []).join(" ")} ${locTitle} ${locProb} ${locSol}`.toLowerCase();
      return hay.includes(q);
    });
  }, [catalogCards, kbQuery, matchedIds, t]);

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
      {/* Top 3-Way Segmented Hub Tabs */}
      <div
        className="dq-segmented"
        role="tablist"
        aria-label={t("manuscriptGate.title")}
        style={{ marginBottom: 4 }}
      >
        <button
          id={`${tabBaseId}-bundle`}
          type="button"
          role="tab"
          className="dq-btn"
          aria-selected={hubTab === "bundle"}
          aria-pressed={hubTab === "bundle"}
          onClick={() => setHubTab("bundle")}
        >
          {t("manuscriptGate.tabBundle")}
        </button>
        <button
          id={`${tabBaseId}-code`}
          type="button"
          role="tab"
          className="dq-btn"
          aria-selected={hubTab === "code_doctor"}
          aria-pressed={hubTab === "code_doctor"}
          onClick={() => setHubTab("code_doctor")}
        >
          {t("manuscriptGate.tabCodeDoctor")}
        </button>
        <button
          id={`${tabBaseId}-cert`}
          type="button"
          role="tab"
          className="dq-btn"
          aria-selected={hubTab === "cert_verify"}
          aria-pressed={hubTab === "cert_verify"}
          onClick={() => setHubTab("cert_verify")}
        >
          {t("manuscriptGate.tabCertVerify")}
        </button>
      </div>

      {/* TAB 1: Whole-Manuscript Bundle Gatekeeper (M1-M5 + Gewu Grounding) */}
      {hubTab === "bundle" ? (
        <div
          role="tabpanel"
          aria-labelledby={`${tabBaseId}-bundle`}
          style={{ display: "flex", flexDirection: "column", gap: 12 }}
        >
          <p style={{ margin: 0, color: "var(--text-2)", fontSize: 13 }}>
            {t("manuscriptGate.lead")}
          </p>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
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
                {selectedFile ? selectedFile.name : t("manuscriptGate.chooseArchive")}
              </span>
            </button>

            <input
              ref={evidenceInputRef}
              type="file"
              accept=".json"
              className="visually-hidden"
              onChange={(e) => {
                const ef = e.target.files?.[0] ?? null;
                setEvidenceFile(ef);
                e.currentTarget.value = "";
              }}
            />
            <button
              type="button"
              className="dq-btn"
              onClick={() => evidenceInputRef.current?.click()}
            >
              <ShieldCheck size={14} strokeWidth={1.6} aria-hidden="true" />
              <span>
                {evidenceFile ? evidenceFile.name : t("manuscriptGate.chooseEvidence")}
              </span>
            </button>
            {evidenceFile ? (
              <button
                type="button"
                className="dq-btn dq-btn--ghost dq-btn--xs"
                onClick={() => setEvidenceFile(null)}
              >
                {t("manuscriptGate.clearEvidence")}
              </button>
            ) : null}

            <button
              type="button"
              className="dq-btn dq-btn--primary"
              disabled={!selectedFile || busy}
              onClick={() => void runBundleAudit("")}
            >
              {busy ? t("manuscriptGate.running") : t("manuscriptGate.runArchive")}
            </button>

            <button
              type="button"
              className="dq-btn"
              disabled={busy}
              onClick={() => void runBundleAudit("self_manuscript")}
            >
              {t("manuscriptGate.runSelfDemo")}
            </button>
          </div>

          <div
            style={{
              display: "flex",
              flexWrap: "wrap",
              gap: 16,
              alignItems: "center",
              fontSize: 12.5,
            }}
          >
            <label
              style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer" }}
            >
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
                className="dq-select dq-select--compact"
                style={{ width: "auto" }}
                value={paletteId}
                onChange={(e) => setPaletteId(e.target.value)}
              >
                <option value="cns_harmony_lineage">
                  {t("palettes.manuscript.presets.cns_clean")}
                </option>
                <option value="okabe_ito">{t("manuscriptGate.paletteOkabeIto")}</option>
                <option value="npg">{t("manuscriptGate.paletteNpg")}</option>
              </select>
            </label>
          </div>

          {errMsg ? (
            <div style={{ color: "var(--danger, #b8423a)", fontSize: 12.5 }}>{errMsg}</div>
          ) : null}

          {rep ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  flexWrap: "wrap",
                  gap: 8,
                }}
              >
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

                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className="dq-btn dq-btn--xs"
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
                    className="dq-btn dq-btn--xs"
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
                    className="dq-btn dq-btn--xs"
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
                  {payload?.defect_tickets ? (
                    <button
                      type="button"
                      className="dq-btn dq-btn--xs"
                      onClick={() =>
                        downloadTextBlob(
                          JSON.stringify(payload.defect_tickets, null, 2),
                          "manuscript_defect_tickets.json",
                          "application/json",
                        )
                      }
                    >
                      <Download size={13} strokeWidth={1.6} aria-hidden="true" />
                      <span>{t("manuscriptGate.dlTickets")}</span>
                    </button>
                  ) : null}
                </div>
              </div>

              {payload?.domain_knowledge_grounding ? (
                <div
                  style={{
                    padding: "6px 10px",
                    borderRadius: 6,
                    border: "1px solid var(--border)",
                    background: "var(--bg-subtle)",
                    fontSize: 12,
                    color: "var(--text-2)",
                  }}
                >
                  {payload.domain_knowledge_grounding.verified
                    ? t("manuscriptGate.groundingVerified", {
                        schema: payload.domain_knowledge_grounding.source_schema,
                        domains: payload.domain_knowledge_grounding.domains_covered.length,
                        dois: payload.domain_knowledge_grounding.verified_dois_count,
                      })
                    : t("manuscriptGate.groundingFailed", {
                        err: payload.domain_knowledge_grounding.errors.join("; "),
                      })}
                </div>
              ) : null}

              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))",
                  gap: 8,
                  fontVariantNumeric: "tabular-nums",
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
                      background: "var(--bg-subtle)",
                    }}
                  >
                    <div style={{ fontSize: 11.5, color: "var(--text-2)" }}>{card.label}</div>
                    <div style={{ fontSize: 18, fontWeight: 700, marginTop: 2 }}>{card.val}</div>
                  </div>
                ))}
              </div>

              {rep.pass_m3_figures.image_forensics ? (
                <div style={{ fontSize: 12, color: "var(--text-2)" }}>
                  {rep.pass_m3_figures.image_forensics.clean
                    ? t("manuscriptGate.m3ImgDupClean")
                    : t("manuscriptGate.m3ImgDupIssues", {
                        count: rep.pass_m3_figures.image_forensics.n_findings,
                      })}
                </div>
              ) : null}
            </div>
          ) : null}
        </div>
      ) : null}

      {/* TAB 2: Plotting Code AST Doctor & Visual Insight Prescriptions KB (P5) */}
      {hubTab === "code_doctor" ? (
        <div
          role="tabpanel"
          aria-labelledby={`${tabBaseId}-code`}
          style={{ display: "flex", flexDirection: "column", gap: 12 }}
        >
          <p style={{ margin: 0, color: "var(--text-2)", fontSize: 13 }}>
            {t("manuscriptGate.codeLead")}
          </p>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12.5 }}>
              <span>{t("manuscriptGate.codeColLabel")}</span>
              <select
                className="dq-select dq-select--compact"
                style={{ width: "auto" }}
                value={codeColTier}
                onChange={(e) => {
                  const nextCol = e.target.value as TargetColumnTier;
                  setCodeColTier(nextCol);
                  if (scriptCode.trim()) {
                    void executeScriptAudit(scriptCode, scriptFilename, nextCol);
                  }
                }}
              >
                <option value="single">{t("manuscriptGate.codeColSingle")}</option>
                <option value="one_half">{t("manuscriptGate.codeColHalf")}</option>
                <option value="double">{t("manuscriptGate.codeColDouble")}</option>
                <option value="slide">{t("manuscriptGate.codeColSlide")}</option>
              </select>
            </label>

            <input
              ref={pyInputRef}
              type="file"
              accept=".py"
              className="visually-hidden"
              onChange={async (e) => {
                const pf = e.target.files?.[0];
                e.currentTarget.value = "";
                if (!pf) return;
                const txt = await pf.text();
                setScriptFilename(pf.name);
                setScriptCode(txt);
                void executeScriptAudit(txt, pf.name, codeColTier);
              }}
            />
            <button
              type="button"
              className="dq-btn dq-btn--xs"
              onClick={() => pyInputRef.current?.click()}
            >
              <FileCode2 size={13} strokeWidth={1.6} aria-hidden="true" />
              <span>{t("manuscriptGate.codeUploadBtn")}</span>
            </button>

            <button
              type="button"
              className="dq-btn dq-btn--xs"
              disabled={codeBusy}
              onClick={() => void loadAndRunDemoScript()}
            >
              <Sparkles size={13} strokeWidth={1.6} aria-hidden="true" />
              <span>{t("manuscriptGate.codeDemoBtn")}</span>
            </button>

            <button
              type="button"
              className="dq-btn dq-btn--primary dq-btn--xs"
              disabled={!scriptCode.trim() || codeBusy}
              onClick={() => void executeScriptAudit(scriptCode, scriptFilename, codeColTier)}
            >
              {codeBusy ? t("manuscriptGate.codeRunning") : t("manuscriptGate.codeRunBtn")}
            </button>
          </div>

          <textarea
            className="dq-input"
            rows={7}
            style={{
              width: "100%",
              fontFamily: "var(--font-mono)",
              fontSize: 11.5,
              lineHeight: 1.45,
              padding: "8px 10px",
              resize: "vertical",
            }}
            placeholder={t("manuscriptGate.codePlaceholder")}
            aria-label={t("manuscriptGate.codePlaceholder")}
            value={scriptCode}
            onChange={(e) => setScriptCode(e.target.value)}
          />

          {codeAudit ? (
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                gap: 8,
                padding: "10px 12px",
                borderRadius: 8,
                border: "1px solid var(--border)",
                background: "var(--bg-subtle)",
                fontVariantNumeric: "tabular-nums",
              }}
            >
              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                }}
              >
                <strong
                  style={{
                    fontSize: 12.5,
                    color: codeAudit.report.passed ? "#2F7D6D" : "#B8423A",
                  }}
                >
                  {codeAudit.report.passed
                    ? t("manuscriptGate.codeVerdictClean", { mm: codeAudit.target_width_mm })
                    : t("manuscriptGate.codeVerdictRejected", {
                        count: codeAudit.report.findings.length,
                        mm: codeAudit.target_width_mm,
                      })}
                </strong>

                <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                  <button
                    type="button"
                    className="dq-btn dq-btn--xs"
                    onClick={() => {
                      void navigator.clipboard.writeText(codeAudit.python_mpl_hook);
                      setCopiedHookKind("py");
                      window.setTimeout(() => setCopiedHookKind(null), 1500);
                    }}
                  >
                    <Copy size={12} strokeWidth={1.6} aria-hidden="true" />
                    <span>
                      {copiedHookKind === "py"
                        ? t("manuscriptGate.codeCopied")
                        : t("manuscriptGate.codeCopyPyHook")}
                    </span>
                  </button>
                  <button
                    type="button"
                    className="dq-btn dq-btn--xs"
                    onClick={() => {
                      void navigator.clipboard.writeText(codeAudit.r_ggplot_hook);
                      setCopiedHookKind("r");
                      window.setTimeout(() => setCopiedHookKind(null), 1500);
                    }}
                  >
                    <Copy size={12} strokeWidth={1.6} aria-hidden="true" />
                    <span>
                      {copiedHookKind === "r"
                        ? t("manuscriptGate.codeCopied")
                        : t("manuscriptGate.codeCopyRHook")}
                    </span>
                  </button>
                  {codeAudit.defect_tickets.tickets.length > 0 ? (
                    <button
                      type="button"
                      className="dq-btn dq-btn--xs"
                      onClick={() =>
                        downloadTextBlob(
                          JSON.stringify(codeAudit.defect_tickets, null, 2),
                          `${scriptFilename.replace(/\.py$/i, "")}_defect_tickets.json`,
                          "application/json",
                        )
                      }
                    >
                      <Download size={12} strokeWidth={1.6} aria-hidden="true" />
                      <span>{t("manuscriptGate.dlTickets")}</span>
                    </button>
                  ) : null}
                </div>
              </div>

              {codeAudit.report.findings.length > 0 ? (
                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                    maxHeight: 165,
                    overflowY: "auto",
                    paddingRight: 4,
                  }}
                >
                  {codeAudit.report.findings.map((fd, idx) => (
                    <div
                      key={`${fd.rule_code}_${idx}`}
                      style={{
                        fontSize: 11.5,
                        color: "var(--text-1)",
                        display: "flex",
                        flexDirection: "column",
                        gap: 2,
                      }}
                    >
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        {fd.line ? (
                          <span className="dq-style-pill" style={{ whiteSpace: "nowrap", flexShrink: 0 }}>
                            {t("manuscriptGate.codeLineBadge", { line: fd.line })}
                          </span>
                        ) : null}
                        <span
                          style={{
                            fontFamily: "var(--font-mono)",
                            fontSize: 11,
                            fontWeight: 600,
                          }}
                        >
                          {fd.rule_code}
                        </span>
                      </div>
                      <div style={{ color: "var(--text-2)", fontSize: 11, paddingLeft: 2 }}>
                        {fd.detail}
                      </div>
                    </div>
                  ))}
                </div>
              ) : null}
            </div>
          ) : null}

          {/* Visual Insight Prescriptions Catalog */}
          <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 2 }}>
            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
              }}
            >
              <strong style={{ fontSize: 12.5 }}>
                {t("manuscriptGate.kbHeading", { count: displayedInsights.length })}
              </strong>
              <div style={{ position: "relative", minWidth: 240, flex: "0 1 320px" }}>
                <Search
                  size={13}
                  strokeWidth={1.6}
                  aria-hidden="true"
                  style={{
                    position: "absolute",
                    left: 8,
                    top: "50%",
                    transform: "translateY(-50%)",
                    color: "var(--text-3)",
                  }}
                />
                <input
                  type="text"
                  className="dq-input dq-input--compact"
                  style={{ width: "100%", paddingLeft: 26 }}
                  placeholder={t("manuscriptGate.kbSearchPlaceholder")}
                  aria-label={t("manuscriptGate.kbSearchPlaceholder")}
                  value={kbQuery}
                  onChange={(e) => setKbQuery(e.target.value)}
                />
              </div>
            </div>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
                gap: 8,
                maxHeight: 250,
                overflowY: "auto",
                paddingRight: 2,
              }}
            >
              {displayedInsights.map((card) => {
                const isTriggered = matchedIds.has(card.problem_id);
                const hasI18n = KNOWN_INSIGHT_IDS.has(card.problem_id);
                const title = hasI18n
                  ? t(`manuscriptGate.insights.${card.problem_id}.title`)
                  : card.problem_id;
                const prob = hasI18n
                  ? t(`manuscriptGate.insights.${card.problem_id}.problem`)
                  : card.visual_problem;
                const sol = hasI18n
                  ? t(`manuscriptGate.insights.${card.problem_id}.solution`)
                  : card.recommended_visual_insight;
                return (
                  <div
                    key={card.problem_id}
                    style={{
                      padding: "9px 11px",
                      borderRadius: 8,
                      border: `1px solid ${isTriggered ? "#C85A53" : "var(--border)"}`,
                      background: isTriggered ? "var(--bg-hover)" : "var(--bg-panel)",
                      display: "flex",
                      flexDirection: "column",
                      gap: 4,
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 6,
                      }}
                    >
                      <strong style={{ fontSize: 12, color: "var(--text-1)" }}>{title}</strong>
                      {isTriggered ? (
                        <span
                          className="dq-style-pill"
                          style={{ whiteSpace: "nowrap", flexShrink: 0 }}
                        >
                          {t("manuscriptGate.kbTriggeredTag")}
                        </span>
                      ) : null}
                    </div>
                    <div style={{ fontSize: 11.5, color: "var(--text-2)", lineHeight: 1.4 }}>
                      <strong>{t("manuscriptGate.kbProblemPrefix")}</strong>
                      {prob}
                    </div>
                    <div style={{ fontSize: 11.5, color: "var(--text-1)", lineHeight: 1.4 }}>
                      <strong>{t("manuscriptGate.kbSolutionPrefix")}</strong>
                      {sol}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      ) : null}

      {/* TAB 3: Online Fidelity Credential (.cert.json) Verifier */}
      {hubTab === "cert_verify" ? (
        <div
          role="tabpanel"
          aria-labelledby={`${tabBaseId}-cert`}
          style={{ display: "flex", flexDirection: "column", gap: 12 }}
        >
          <p style={{ margin: 0, color: "var(--text-2)", fontSize: 13 }}>
            {t("manuscriptGate.certLead")}
          </p>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
            <input
              ref={certInputRef}
              type="file"
              accept=".json,.cert.json"
              className="visually-hidden"
              onChange={(e) => {
                const cf = e.target.files?.[0] ?? null;
                setCertFile(cf);
                e.currentTarget.value = "";
              }}
            />
            <button
              type="button"
              className="dq-btn"
              onClick={() => certInputRef.current?.click()}
            >
              <Upload size={14} strokeWidth={1.6} aria-hidden="true" />
              <span>{certFile ? certFile.name : t("manuscriptGate.certChooseBtn")}</span>
            </button>

            <input
              ref={certArtifactsRef}
              type="file"
              multiple
              accept=".pdf,.svg,.xlsx,.docx,.csv,.zip"
              className="visually-hidden"
              onChange={(e) => {
                const files = Array.from(e.target.files ?? []);
                setCertArtifacts(files);
                e.currentTarget.value = "";
              }}
            />
            <button
              type="button"
              className="dq-btn"
              onClick={() => certArtifactsRef.current?.click()}
            >
              <span>
                {t("manuscriptGate.certChooseArtifactsBtn", { count: certArtifacts.length })}
              </span>
            </button>

            <button
              type="button"
              className="dq-btn dq-btn--primary"
              disabled={!certFile || certBusy}
              onClick={() => void runCertVerify()}
            >
              {certBusy ? t("manuscriptGate.certRunning") : t("manuscriptGate.certRunBtn")}
            </button>

            <button
              type="button"
              className="dq-btn"
              disabled={certBusy}
              onClick={() => void runDemoCertVerify()}
            >
              <ShieldCheck size={14} strokeWidth={1.6} aria-hidden="true" />
              <span>{t("manuscriptGate.certDemoBtn")}</span>
            </button>
          </div>

          {certResult ? (
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                gap: 10,
                padding: "12px 14px",
                borderRadius: 8,
                border: `1px solid ${certResult.verified ? "#2F7D6D" : "#B8423A"}`,
                background: "var(--bg-subtle)",
                fontVariantNumeric: "tabular-nums",
              }}
            >
              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                }}
              >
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
                    background: certResult.verified ? "#2F7D6D" : "#B8423A",
                  }}
                >
                  <Check size={13} strokeWidth={2} aria-hidden="true" />
                  <span>
                    {certResult.verified
                      ? t("manuscriptGate.certVerifiedBadge")
                      : t("manuscriptGate.certFailedBadge")}
                  </span>
                </span>
                <span style={{ fontSize: 12, color: "var(--text-2)" }}>
                  {t("manuscriptGate.certModalityLabel")}
                  {": "}
                  <strong>{certResult.modality || certResult.filename}</strong>
                </span>
              </div>

              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                <span
                  className={`dq-style-pill${
                    certResult.signature_valid ? " dq-style-pill--pass" : ""
                  }`}
                >
                  {certResult.signature_valid
                    ? t("manuscriptGate.certSigOk")
                    : t("manuscriptGate.certSigBad")}
                </span>
                <span
                  className={`dq-style-pill${
                    certResult.all_gates_passed ? " dq-style-pill--pass" : ""
                  }`}
                >
                  {certResult.all_gates_passed
                    ? t("manuscriptGate.certGatesOk")
                    : t("manuscriptGate.certGatesBad")}
                </span>
                <span className="dq-style-pill">
                  {!certResult.artifact_files_supplied
                    ? t("manuscriptGate.certFilesSkipped")
                    : certResult.files_verified
                      ? t("manuscriptGate.certFilesOk", { count: certResult.checked_file_count })
                      : t("manuscriptGate.certFilesBad")}
                </span>
              </div>

              {certResult.certificate_sha256 ? (
                <div style={{ fontSize: 11.5, color: "var(--text-2)" }}>
                  <span>{t("manuscriptGate.certShaLabel")}</span>
                  {": "}
                  <code style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>
                    {certResult.certificate_sha256}
                  </code>
                </div>
              ) : null}

              {Object.keys(certResult.gates || {}).length > 0 ? (
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
                    gap: 6,
                  }}
                >
                  {Object.entries(certResult.gates).map(([gk, gv]) => {
                    const gObj = typeof gv === "object" && gv !== null ? (gv as Record<string, unknown>) : null;
                    const gPass = gObj
                      ? gObj.passed !== false && gObj.overall_pass !== false && gObj.all_passed !== false
                      : Boolean(gv);
                    return (
                      <div
                        key={gk}
                        style={{
                          padding: "6px 8px",
                          borderRadius: 6,
                          border: "1px solid var(--border)",
                          background: "var(--bg-panel)",
                          fontSize: 11.5,
                          display: "flex",
                          alignItems: "center",
                          gap: 6,
                        }}
                      >
                        <Check
                          size={12}
                          strokeWidth={2}
                          color={gPass ? "#2F7D6D" : "#B8423A"}
                          aria-hidden="true"
                        />
                        <span style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>{gk}</span>
                      </div>
                    );
                  })}
                </div>
              ) : null}

              {certResult.errors.length > 0 ? (
                <div style={{ color: "var(--danger, #b8423a)", fontSize: 11.5 }}>
                  {certResult.errors.map((err, idx) => (
                    <div key={idx}>{err}</div>
                  ))}
                </div>
              ) : null}
            </div>
          ) : null}
        </div>
      ) : null}
    </ModalDialog>
  );
}
