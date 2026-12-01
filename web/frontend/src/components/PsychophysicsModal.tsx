import React, { useEffect, useState } from "react";
import { ArrowLeft, ArrowRight, Eye } from "lucide-react";
import { useTranslation } from "react-i18next";
import { useStudioStore } from "../store";
import { ModalDialog } from "./ModalDialog";

interface BlindedTrial {
  trial_id: string;
  domain: string;
  n_entities: number;
  n_evidence_regions: number;
  has_fiber_patterns: boolean;
  fluorescence_remapped: boolean;
  image_a_url: string;
  image_b_url: string;
}

interface EvalResult {
  n_answered: number;
  n_prefer_danqing: number;
  preference_rate: number;
  exact_binomial_p: number;
  per_domain: Record<string, { answered: number; prefer_danqing: number; rate: number }>;
}

export function PsychophysicsModal(): React.ReactElement {
  const { t } = useTranslation();
  const activeDialog = useStudioStore((s) => s.activeDialog);
  const closeDialog = useStudioStore((s) => s.closeDialog);
  const open = activeDialog === "psychophysics";

  const [trials, setTrials] = useState<BlindedTrial[]>([]);
  const [idx, setIdx] = useState(0);
  const [responses, setResponses] = useState<Record<string, "A" | "B">>({});
  const [simulateDeutan, setSimulateDeutan] = useState(false);
  const [loading, setLoading] = useState(false);
  const [evalRes, setEvalRes] = useState<EvalResult | null>(null);
  const [errMsg, setErrMsg] = useState("");

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    setLoading(true);
    setErrMsg("");
    fetch("/api/v2/psychophysics/trials")
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error("load_failed"))))
      .then((data: { trials: BlindedTrial[] }) => {
        if (!cancelled) {
          setTrials(data.trials || []);
          setIdx(0);
          setEvalRes(null);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setErrMsg(t("psychophysics.loadError"));
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, t]);

  const current = trials[idx];
  const answeredCount = Object.keys(responses).length;

  const chooseSide = (side: "A" | "B"): void => {
    if (!current) return;
    setResponses((prev) => ({ ...prev, [current.trial_id]: side }));
    setEvalRes(null);
    if (idx + 1 < trials.length) {
      setIdx(idx + 1);
    }
  };

  const submitEvaluation = async (): Promise<void> => {
    setErrMsg("");
    try {
      const res = await fetch("/api/v2/psychophysics/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ responses }),
      });
      if (!res.ok) {
        setErrMsg(t("psychophysics.evalError"));
        return;
      }
      const data = (await res.json()) as EvalResult;
      setEvalRes(data);
    } catch {
      setErrMsg(t("psychophysics.evalError"));
    }
  };

  const imgStyle: React.CSSProperties = {
    width: "100%",
    maxHeight: 300,
    objectFit: "contain",
    borderRadius: 6,
    border: "1px solid var(--border-1)",
    background: "#FFFFFF",
    filter: simulateDeutan ? "url(#dq-psychophysics-deutan)" : undefined,
  };

  return (
    <ModalDialog
      open={open}
      onClose={closeDialog}
      title={t("psychophysics.title")}
      closeLabel={t("export.close")}
      wide
      footer={
        <div style={{ display: "flex", gap: 8, justifyContent: "flex-end", width: "100%" }}>
          <button
            type="button"
            className="dq-btn dq-btn--primary"
            disabled={answeredCount === 0}
            onClick={() => void submitEvaluation()}
          >
            {t("psychophysics.scoreBtn", { count: answeredCount })}
          </button>
          <button type="button" className="dq-btn" onClick={closeDialog}>
            {t("export.close")}
          </button>
        </div>
      }
    >
      <svg width="0" height="0" style={{ position: "absolute" }} aria-hidden="true">
        <defs>
          <filter id="dq-psychophysics-deutan">
            <feColorMatrix
              type="matrix"
              values="0.625 0.375 0 0 0  0.700 0.300 0 0 0  0 0.300 0.700 0 0  0 0 0 1 0"
            />
          </filter>
        </defs>
      </svg>

      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
        <span style={{ fontSize: 12.5, color: "var(--text-2)" }}>
          {t("psychophysics.progress", {
            current: trials.length > 0 ? idx + 1 : 0,
            total: trials.length,
            answered: answeredCount,
          })}
        </span>
        <button
          type="button"
          className="dq-btn"
          aria-pressed={simulateDeutan}
          onClick={() => setSimulateDeutan((v) => !v)}
        >
          <Eye size={14} strokeWidth={1.6} aria-hidden="true" />
          <span>{simulateDeutan ? t("psychophysics.cvdActive") : t("psychophysics.cvdToggle")}</span>
        </button>
      </div>

      {errMsg ? <div style={{ color: "var(--danger, #b8423a)", fontSize: 12.5 }}>{errMsg}</div> : null}

      {loading ? (
        <div style={{ padding: 24, textAlign: "center", color: "var(--text-2)" }}>
          {t("psychophysics.loading")}
        </div>
      ) : current ? (
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ fontSize: 12, color: "var(--text-2)" }}>
            {t("psychophysics.trialMeta", {
              trialId: current.trial_id,
              domain: current.domain,
              entities: current.n_entities,
              regions: current.n_evidence_regions,
            })}
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <img
                src={current.image_a_url}
                alt={t("psychophysics.altLeft", { trialId: current.trial_id })}
                style={imgStyle}
              />
              <button
                type="button"
                className={`dq-btn${responses[current.trial_id] === "A" ? " dq-btn--primary" : ""}`}
                onClick={() => chooseSide("A")}
              >
                {t("psychophysics.preferA")}
              </button>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <img
                src={current.image_b_url}
                alt={t("psychophysics.altRight", { trialId: current.trial_id })}
                style={imgStyle}
              />
              <button
                type="button"
                className={`dq-btn${responses[current.trial_id] === "B" ? " dq-btn--primary" : ""}`}
                onClick={() => chooseSide("B")}
              >
                {t("psychophysics.preferB")}
              </button>
            </div>
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <button
              type="button"
              className="dq-btn"
              disabled={idx <= 0}
              onClick={() => setIdx((i) => Math.max(0, i - 1))}
            >
              <ArrowLeft size={14} strokeWidth={1.6} aria-hidden="true" />
              <span>{t("psychophysics.prevBtn")}</span>
            </button>
            <button
              type="button"
              className="dq-btn"
              disabled={idx + 1 >= trials.length}
              onClick={() => setIdx((i) => Math.min(trials.length - 1, i + 1))}
            >
              <span>{t("psychophysics.nextBtn")}</span>
              <ArrowRight size={14} strokeWidth={1.6} aria-hidden="true" />
            </button>
          </div>
        </div>
      ) : null}

      {evalRes ? (
        <div
          style={{
            padding: 12,
            borderRadius: 8,
            border: "1px solid #2F7D6D",
            background: "var(--bg-2)",
            fontSize: 13,
          }}
        >
          <strong>
            {t("psychophysics.resultHeadline", {
              wins: evalRes.n_prefer_danqing,
              total: evalRes.n_answered,
              pct: Math.round(evalRes.preference_rate * 1000) / 10,
              pval: evalRes.exact_binomial_p.toExponential(2),
            })}
          </strong>
        </div>
      ) : null}
    </ModalDialog>
  );
}
