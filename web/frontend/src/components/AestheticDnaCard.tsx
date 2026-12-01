import React, { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Check, ChevronDown, Copy, ShieldCheck, Sparkles, Upload } from "lucide-react";
import { useTranslation } from "react-i18next";
import { useStudioStore } from "../store";
import type { FigureAestheticsReport } from "../types";

const RADAR_AXES: Array<{ key: string; shortKey: string }> = [
  { key: "chroma_area_compliance", shortKey: "ca" },
  { key: "isochroma_equitability", shortKey: "iso" },
  { key: "hue_manifold_harmony", shortKey: "hue" },
  { key: "lightness_rhythm", shortKey: "lgt" },
  { key: "spatial_breathing_fluency", shortKey: "spc" },
  { key: "gamut_restraint", shortKey: "gam" },
];

const ART_PRESETS: Array<{ id: string; labelKey: string; swatches: string[] }> = [
  { id: "east_ru_celadon", labelKey: "ruCeladon", swatches: ["#6C8B8B", "#8EB0AD", "#4A6970", "#C8B89E"] },
  { id: "east_blue_green_landscape", labelKey: "mineralDanqing", swatches: ["#2E6E78", "#488E7B", "#9A895D", "#3B4F6B"] },
  { id: "east_ming_blue_white", labelKey: "mingCobalt", swatches: ["#264D87", "#4D79AE", "#8BAED4", "#C9B99F"] },
  { id: "east_famille_rose", labelKey: "familleRose", swatches: ["#B75E6E", "#6E9A84", "#C99A4E", "#7B6B9B"] },
];

function AestheticHexRadar({
  before,
  after,
}: {
  before: Record<string, number>;
  after: Record<string, number>;
}): React.ReactElement {
  const { t } = useTranslation();
  const cx = 86;
  const cy = 68;
  const radius = 44;

  const polygonPoints = (vals: Record<string, number>): string =>
    RADAR_AXES.map((ax, i) => {
      const ang = -Math.PI / 2 + (i * 2 * Math.PI) / 6;
      const frac = Math.max(0.08, Math.min(1.0, (vals[ax.key] ?? 50) / 100));
      const x = cx + radius * frac * Math.cos(ang);
      const y = cy + radius * frac * Math.sin(ang);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");

  const ringPoints = (scale: number): string =>
    RADAR_AXES.map((_, i) => {
      const ang = -Math.PI / 2 + (i * 2 * Math.PI) / 6;
      return `${(cx + radius * scale * Math.cos(ang)).toFixed(1)},${(cy + radius * scale * Math.sin(ang)).toFixed(1)}`;
    }).join(" ");

  return (
    <svg
      viewBox="0 0 172 136"
      className="dq-dna-radar"
      role="img"
      aria-label={t("aestheticDna.radarLabel")}
    >
      {[0.33, 0.66, 1.0].map((sc) => (
        <polygon
          key={sc}
          points={ringPoints(sc)}
          fill="none"
          stroke="var(--line-1, #d9e1e8)"
          strokeWidth={0.8}
        />
      ))}
      {RADAR_AXES.map((ax, i) => {
        const ang = -Math.PI / 2 + (i * 2 * Math.PI) / 6;
        const x2 = cx + radius * Math.cos(ang);
        const y2 = cy + radius * Math.sin(ang);
        const lx = cx + (radius + 14) * Math.cos(ang);
        const ly = cy + (radius + 12) * Math.sin(ang) + 3;
        return (
          <g key={ax.key}>
            <line x1={cx} y1={cy} x2={x2} y2={y2} stroke="var(--line-1, #d9e1e8)" strokeWidth={0.7} />
            <text
              x={lx}
              y={ly}
              textAnchor="middle"
              fontSize="8.2"
              fontWeight={600}
              fill="var(--text-2, #475569)"
            >
              {t(`aestheticDna.axes.${ax.shortKey}`)}
            </text>
          </g>
        );
      })}
      <polygon
        points={polygonPoints(before)}
        fill="rgba(148, 163, 184, 0.16)"
        stroke="#64748B"
        strokeWidth={1.2}
        strokeDasharray="3 2"
      />
      <polygon
        points={polygonPoints(after)}
        fill="rgba(46, 111, 149, 0.24)"
        stroke="#2E6F95"
        strokeWidth={1.7}
      />
    </svg>
  );
}

export function AestheticDnaCard(): React.ReactElement | null {
  const { t, i18n } = useTranslation();
  const figure = useStudioStore((s) => s.figure);
  const applyReferenceArtwork = useStudioStore((s) => s.applyReferenceArtwork);
  const [report, setReport] = useState<FigureAestheticsReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [paretoLambda, setParetoLambda] = useState(0.72);
  const [lastRefSwatches, setLastRefSwatches] = useState<string[]>([]);
  const [lastRefTitle, setLastRefTitle] = useState<string>("");
  const [copiedDisclosure, setCopiedDisclosure] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const langKey: "en" | "zh" = i18n.language.startsWith("zh") ? "zh" : "en";

  useEffect(() => {
    if (!figure) {
      setReport(null);
      return;
    }
    let alive = true;
    void (async () => {
      try {
        const res = await fetch(`/api/v2/figures/${encodeURIComponent(figure.figure_id)}/aesthetics`);
        if (!res.ok) return;
        const data = (await res.json()) as FigureAestheticsReport;
        if (alive) setReport(data);
      } catch {
        // ignore transient network polling failure
      }
    })();
    return () => {
      alive = false;
    };
  }, [figure?.figure_id, figure?.revision]);

  const phiBadge = useMemo(() => {
    if (!report) return null;
    const pre = Math.round(report.before.phi_score);
    const post = Math.round(report.after.phi_score);
    const diff = post - pre;
    return { pre, post, diff };
  }, [report]);

  if (!figure) return null;

  const handlePresetClick = async (presetId: string): Promise<void> => {
    setBusy(true);
    try {
      const res = (await applyReferenceArtwork({
        presetArtifact: presetId,
        paretoLambda,
      })) as {
        dna?: { name?: { en?: string; zh?: string }; preview_swatches?: string[] };
        figure_aesthetics?: FigureAestheticsReport;
      } | null;
      if (res?.figure_aesthetics) {
        setReport(res.figure_aesthetics);
      }
      if (res?.dna) {
        setLastRefSwatches(res.dna.preview_swatches || []);
        setLastRefTitle(res.dna.name?.[langKey] || res.dna.name?.en || "");
      }
    } finally {
      setBusy(false);
    }
  };

  const handleUploadFile = async (e: React.ChangeEvent<HTMLInputElement>): Promise<void> => {
    const f = e.target.files?.[0];
    e.target.value = "";
    if (!f) return;
    setBusy(true);
    try {
      const res = (await applyReferenceArtwork({
        file: f,
        paretoLambda,
      })) as {
        dna?: { name?: { en?: string; zh?: string }; preview_swatches?: string[] };
        figure_aesthetics?: FigureAestheticsReport;
      } | null;
      if (res?.figure_aesthetics) {
        setReport(res.figure_aesthetics);
      }
      if (res?.dna) {
        setLastRefSwatches(res.dna.preview_swatches || []);
        setLastRefTitle(res.dna.name?.[langKey] || res.dna.name?.en || f.name);
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <details className="dq-rules dq-dna-section" open>
      <summary>
        <span className="dq-styles-summary-main">
          <ChevronDown className="dq-styles-chevron" size={14} strokeWidth={1.6} aria-hidden="true" />
          <span>{t("aestheticDna.heading")}</span>
        </span>
        {phiBadge ? (
          <span className={`dq-style-pill${phiBadge.diff > 0 ? " dq-style-pill--active" : ""}`}>
            {`Φ ${phiBadge.pre} → ${phiBadge.post}`}
          </span>
        ) : null}
      </summary>

      <div className="dq-dna-body">
        <p className="dq-styles-lead">{t("aestheticDna.lead")}</p>

        {report ? (
          <div className="dq-dna-metrics-grid">
            <AestheticHexRadar before={report.before.radar_6d} after={report.after.radar_6d} />
            <div className="dq-dna-stats">
              <div className="dq-dna-stat-row">
                <span>{t("aestheticDna.salienceBias")}</span>
                <strong>
                  {`${report.before.salience_bias_ratio.toFixed(2)}× → ${report.after.salience_bias_ratio.toFixed(2)}×`}
                </strong>
              </div>
              <div className="dq-dna-stat-row">
                <span>{t("aestheticDna.geometryDrift")}</span>
                <strong>{t("aestheticDna.zeroDrift")}</strong>
              </div>
              <div className="dq-dna-stat-row">
                <span>{t("aestheticDna.evidenceLock")}</span>
                <strong>
                  {report.protected_evidence_count > 0
                    ? t("aestheticDna.lockedCount", { count: report.protected_evidence_count })
                    : t("aestheticDna.lockedReady")}
                </strong>
              </div>
              <div className="dq-dna-c2pa-badge">
                <ShieldCheck size={12} strokeWidth={1.8} aria-hidden="true" />
                <span>{t("aestheticDna.c2paReady")}</span>
              </div>
            </div>
          </div>
        ) : null}

        <div className="dq-dna-presets-label">{t("aestheticDna.referenceHeading")}</div>
        <div className="dq-dna-preset-grid">
          {ART_PRESETS.map((ap) => (
            <button
              key={ap.id}
              type="button"
              className="dq-style-chip"
              disabled={busy}
              onClick={() => void handlePresetClick(ap.id)}
            >
              <span className="dq-style-swatches" aria-hidden="true">
                {ap.swatches.map((hex) => (
                  <span key={hex} className="dq-style-swatch-dot" style={{ background: hex }} />
                ))}
              </span>
              <span className="dq-style-chip__name">{t(`aestheticDna.presets.${ap.labelKey}`)}</span>
            </button>
          ))}
        </div>

        <div className="dq-dna-upload-row">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            className="visually-hidden"
            onChange={(e) => void handleUploadFile(e)}
          />
          <button
            type="button"
            className="dq-btn dq-btn--primary"
            style={{ width: "100%", justifyContent: "center", gap: 6, fontSize: 12 }}
            disabled={busy}
            onClick={() => fileInputRef.current?.click()}
          >
            {busy ? <Sparkles size={13} /> : <Upload size={13} />}
            <span>{busy ? t("aestheticDna.extracting") : t("aestheticDna.uploadArtworkBtn")}</span>
          </button>
        </div>

        {lastRefSwatches.length > 0 ? (
          <div className="dq-dna-extracted-strip">
            <span className="dq-dna-extracted-name">{lastRefTitle}</span>
            <span className="dq-style-swatches" aria-hidden="true">
              {lastRefSwatches.map((hx, idx) => (
                <span key={`${hx}-${idx}`} className="dq-style-swatch-dot" style={{ background: hx }} />
              ))}
            </span>
          </div>
        ) : null}

        <div className="dq-dna-pareto-row">
          <div className="dq-dna-pareto-head">
            <span>{t("aestheticDna.paretoLabel")}</span>
            <span>{`λ = ${paretoLambda.toFixed(2)}`}</span>
          </div>
          <input
            type="range"
            min={0.1}
            max={1.0}
            step={0.05}
            className="dq-opacity-slider"
            value={paretoLambda}
            aria-label={t("aestheticDna.paretoLabel")}
            onChange={(e) => setParetoLambda(Number(e.target.value))}
          />
        </div>

        {report?.reviewer_integrity_summary ? (
          <div className="dq-dna-reviewer-box">
            <div className="dq-dna-reviewer-head">
              <span className="dq-dna-reviewer-title">{t("aestheticDna.reviewerTitle")}</span>
              {report.reviewer_integrity_summary.auditable_vector_source ? (
                <span className="dq-dna-c2pa-badge">
                  <ShieldCheck size={11} strokeWidth={1.8} aria-hidden="true" />
                  <span>{t("aestheticDna.auditableBadge")}</span>
                </span>
              ) : (
                <span className="dq-dna-warn-badge">
                  <AlertTriangle size={11} strokeWidth={1.8} aria-hidden="true" />
                  <span>{t("aestheticDna.nonAuditableBadge")}</span>
                </span>
              )}
            </div>
            <div className="dq-dna-reviewer-meta">
              {t("aestheticDna.editSummary", {
                groups: report.reviewer_integrity_summary.vector_groups_recolored,
                scales: report.reviewer_integrity_summary.continuous_scales_recolored,
                protected: report.reviewer_integrity_summary.protected_evidence_count,
              })}
            </div>
            <div className="dq-dna-disclosure-head">
              <span>{t("aestheticDna.disclosureLabel")}</span>
              <button
                type="button"
                className="dq-dna-copy-btn"
                onClick={() => {
                  const text =
                    langKey === "zh"
                      ? report.reviewer_integrity_summary?.disclosure_zh || ""
                      : report.reviewer_integrity_summary?.disclosure_en || "";
                  if (text && typeof navigator !== "undefined" && navigator.clipboard) {
                    void navigator.clipboard.writeText(text);
                    setCopiedDisclosure(true);
                    window.setTimeout(() => setCopiedDisclosure(false), 1800);
                  }
                }}
              >
                {copiedDisclosure ? <Check size={11} aria-hidden="true" /> : <Copy size={11} aria-hidden="true" />}
                <span>
                  {copiedDisclosure ? t("aestheticDna.copiedDisclosure") : t("aestheticDna.copyDisclosure")}
                </span>
              </button>
            </div>
            <p className="dq-dna-disclosure-text">
              {langKey === "zh"
                ? report.reviewer_integrity_summary.disclosure_zh
                : report.reviewer_integrity_summary.disclosure_en}
            </p>
          </div>
        ) : null}
      </div>
    </details>
  );
}
