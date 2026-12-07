import React, { useId, useMemo, useState } from "react";
import { ChevronDown, Download, PanelRightClose, Search, Sparkles } from "lucide-react";
import { useTranslation } from "react-i18next";
import { useStudioStore } from "../../store";
import {
  BUILTIN_TABLE_RAMPS,
  filterContinuousCatalogPalettes,
} from "../../table/color";
import type {
  EmphasisPolicy,
  HeatScope,
  RowRhythm,
  TablePresetId,
} from "../../table/model";
import {
  applySuggestionsToDoc,
  buildModel,
  listUnappliedSuggestions,
} from "../../table/pipeline";
import { useTableStudioStore } from "../../table/tableStore";

const PRESET_IDS: TablePresetId[] = [
  "cns_three_line",
  "matrix_heatmap",
  "ft_editorial",
  "raw",
];

const HEAT_SCOPES: HeatScope[] = ["per_column", "per_part", "per_row", "global"];

const EMPHASIS_MODES: EmphasisPolicy[] = [
  "bold_star_mono",
  "accent_bold",
  "hairline_box",
  "off",
];

const RHYTHM_MODES: RowRhythm[] = ["none", "zebra", "group_breathing"];

export function TableStylePanel(): React.ReactElement | null {
  const { t, i18n } = useTranslation();
  const catalogPalettes = useStudioStore((s) => s.palettes);
  const setRightIslandOpen = useStudioStore((s) => s.setRightIslandOpen);
  const docs = useTableStudioStore((s) => s.docs);
  const activeId = useTableStudioStore((s) => s.activeId);
  const styleDrawerOpen = useTableStudioStore((s) => s.styleDrawerOpen);
  const styleInspectorTab = useTableStudioStore((s) => s.styleInspectorTab);
  const setStyleInspectorTab = useTableStudioStore((s) => s.setStyleInspectorTab);
  const commit = useTableStudioStore((s) => s.commit);
  const tabIdPrefix = useId();

  const doc = docs[activeId];
  const isZh = i18n.language.startsWith("zh");
  const langKey: "en" | "zh" = isZh ? "zh" : "en";

  const [rampSearch, setRampSearch] = useState("");
  const [customCenterText, setCustomCenterText] = useState("0");
  const [forensicLoading, setForensicLoading] = useState(false);
  const [forensicResult, setForensicResult] = useState<{
    source_free_clean: boolean;
    total_anomalies: number;
    grim_checked: number;
    agrimmer_checked?: number;
    sprite_checked?: number;
    bhatia_davis_checked?: number;
    count_pct_checked: number;
    statcheck_checked: number;
    grim_inconsistencies: Array<Record<string, unknown>>;
    agrimmer_inconsistencies?: Array<Record<string, unknown>>;
    sprite_inconsistencies?: Array<Record<string, unknown>>;
    bhatia_davis_inconsistencies?: Array<Record<string, unknown>>;
    count_pct_inconsistencies: Array<Record<string, unknown>>;
    statcheck_inconsistencies: Array<Record<string, unknown>>;
    defect_tickets?: { tickets: Array<Record<string, unknown>> } & Record<string, unknown>;
  } | null>(null);
  const [cmMode, setCmMode] = useState<"table" | "cm4">("table");
  const [cmAllPages, setCmAllPages] = useState(true);
  const [cmCaption, setCmCaption] = useState("");
  const [cmLoading, setCmLoading] = useState(false);
  const [cmResult, setCmResult] = useState<{
    cross_modal_clean: boolean;
    n_checks_executed: number;
    n_contradictions: number;
    axis_calibration_r2: number | null;
    contradictions: Array<Record<string, unknown>>;
    defect_tickets?: { tickets: Array<Record<string, unknown>> } & Record<string, unknown>;
  } | null>(null);
  const [cm4SourceFile, setCm4SourceFile] = useState<File | null>(null);
  const [cm4Result, setCm4Result] = useState<{
    cm4_report: {
      cross_modal_clean: boolean;
      pages_scanned: number;
      panels_calibrated?: number;
      n_checks_executed: number;
      n_contradictions: number;
      contradictions: Array<Record<string, unknown>>;
    };
    defect_tickets?: { tickets: Array<Record<string, unknown>> } & Record<string, unknown>;
  } | null>(null);

  const downloadTableTickets = (tickets: unknown, stem: string): void => {
    const blob = new Blob([JSON.stringify(tickets, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${stem}_defect_tickets.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const continuousCatalog = useMemo(
    () => filterContinuousCatalogPalettes(catalogPalettes),
    [catalogPalettes],
  );

  const filteredCatalog = useMemo(() => {
    const q = rampSearch.trim().toLowerCase();
    if (!q) return continuousCatalog.slice(0, 24);
    return continuousCatalog
      .filter(
        (p) =>
          p.name.en.toLowerCase().includes(q) ||
          p.name.zh.toLowerCase().includes(q) ||
          p.id.toLowerCase().includes(q),
      )
      .slice(0, 24);
  }, [continuousCatalog, rampSearch]);

  if (!doc) return null;

  const model = buildModel(doc, langKey, catalogPalettes);
  const { style, structure } = doc;
  const hasSigSource = Boolean(structure.sig.sourceId);
  const hasAnyHeatCapable = model.hasHeatColumns || model.hasActiveHeatColumns;
  const rhythmDisabled = style.preset === "matrix_heatmap";

  return (
    <aside
      aria-label={t("tableStudio.a11y.styleRegion")}
      className={`dq-right-sidebar dq-table-style-panel${
        styleDrawerOpen ? " dq-table-style-panel--open" : ""
      }`}
    >
      {/* Unified Direction A 3-Tab Segmented Header: Presets / Refine / Audit */}
      <div className="dq-inspector-shell-head">
        <div
          className="dq-inspector-tabs"
          role="tablist"
          aria-label={t("workspace.tabs.ariaLabel")}
        >
          <button
            type="button"
            role="tab"
            id={`${tabIdPrefix}-presets`}
            className="dq-inspector-tabs__tab"
            aria-selected={styleInspectorTab === "presets"}
            onClick={() => setStyleInspectorTab("presets")}
          >
            <span>{t("workspace.tabs.presets")}</span>
          </button>
          <button
            type="button"
            role="tab"
            id={`${tabIdPrefix}-refine`}
            className="dq-inspector-tabs__tab"
            aria-selected={styleInspectorTab === "refine"}
            onClick={() => setStyleInspectorTab("refine")}
          >
            <span>{t("workspace.tabs.refine")}</span>
          </button>
          <button
            type="button"
            role="tab"
            id={`${tabIdPrefix}-audit`}
            className="dq-inspector-tabs__tab"
            aria-selected={styleInspectorTab === "audit"}
            onClick={() => setStyleInspectorTab("audit")}
          >
            <span
              className={`dq-inspector-tabs__dot${
                (forensicResult && !forensicResult.source_free_clean) ||
                (cmResult && !cmResult.cross_modal_clean)
                  ? " dq-inspector-tabs__dot--warn"
                  : ""
              }`}
              aria-hidden="true"
            />
            <span>{t("workspace.tabs.audit")}</span>
          </button>
        </div>
        <button
          type="button"
          className="dq-btn dq-btn--ghost dq-btn--icon"
          aria-label={t("workspace.island.collapseRight")}
          title={t("workspace.island.collapseRight")}
          onClick={() => setRightIslandOpen(false)}
        >
          <PanelRightClose size={14} strokeWidth={1.6} aria-hidden="true" />
        </button>
      </div>

      <div
        className="dq-table-style-accordion"
        role="tabpanel"
        aria-labelledby={`${tabIdPrefix}-${styleInspectorTab}`}
      >
        {styleInspectorTab === "presets" ? (
          <>
        {/* 1. Foolproof One-Click Journal Table Presets (Always Open at Top) */}
        <div className="dq-autopilot-card dq-autopilot-card--table">
          <div className="dq-autopilot-card__head">
            <span className="dq-autopilot-card__title">
              <Sparkles size={13} strokeWidth={1.7} aria-hidden="true" />
              <span>{t("tableStudio.style.quickHeading")}</span>
            </span>
          </div>
          <p className="dq-autopilot-card__sub">{t("tableStudio.style.quickSub")}</p>
          <div className="dq-table-preset-list">
            {PRESET_IDS.map((pid) => (
              <button
                key={pid}
                type="button"
                className="dq-table-preset-card"
                aria-pressed={style.preset === pid}
                onClick={() =>
                  commit((draft) => {
                    if (
                      pid !== "raw" &&
                      draft.structure.stage === "raw" &&
                      listUnappliedSuggestions(doc).length > 0
                    ) {
                      const tidiedDoc = applySuggestionsToDoc(doc, "all", false);
                      draft.structure = tidiedDoc.structure;
                      if (
                        tidiedDoc.style.heatScope !== "per_column" &&
                        draft.style.heatScope === "per_column"
                      ) {
                        draft.style.heatScope = tidiedDoc.style.heatScope;
                      }
                    }
                    if (pid === "raw" && draft.style.preset !== "raw") {
                      draft.style.lastStyledPreset = draft.style.preset;
                    } else if (pid !== "raw") {
                      draft.style.lastStyledPreset = pid;
                    }
                    draft.style.preset = pid;
                    if (pid !== "raw" && draft.structure.stage === "raw") {
                      draft.structure.stage = "tidied";
                    }
                  })
                }
              >
                <span className="dq-table-preset-card__title">
                  {t(`tableStudio.style.presets.${pid}.title`)}
                </span>
                <span className="dq-table-preset-card__desc">
                  {t(`tableStudio.style.presets.${pid}.desc`)}
                </span>
              </button>
            ))}
          </div>
        </div>

        {/* 2. Color Ramp */}
        <details className="dq-style-acc" open>
          <summary className="dq-style-acc__sum">
            <span className="dq-style-acc__lead">
              <ChevronDown size={14} strokeWidth={1.6} className="dq-acc-chevron" aria-hidden="true" />
              <span>{t("tableStudio.style.secRamp")}</span>
            </span>
            <span className="dq-style-acc__badge">{t("tableStudio.palettes.autoContrastBadge")}</span>
          </summary>
          <div className="dq-style-acc__body">
            {model.activeHueCount > 3 ? (
              <p className="dq-gentle-hue-note">
                {t("tableStudio.style.multiHueGentleNote", { count: model.activeHueCount })}
              </p>
            ) : null}

            {style.preset !== "matrix_heatmap" &&
            !model.hasActiveHeatColumns &&
            model.hasHeatColumns ? (
              <div className="dq-style-mode-hint">
                <span>{t("tableStudio.style.partialHeatNote")}</span>
                <button
                  type="button"
                  className="dq-btn dq-btn--xs"
                  onClick={() =>
                    commit((draft) => {
                      draft.style.preset = "matrix_heatmap";
                      draft.style.lastStyledPreset = "matrix_heatmap";
                      if (draft.structure.stage === "raw") {
                        draft.structure.stage = "tidied";
                      }
                    })
                  }
                >
                  {t("tableStudio.style.switchToHeatmapBtn")}
                </button>
              </div>
            ) : null}

            {model.hasColumnVisualOverrides ? (
              <button
                type="button"
                className="dq-btn dq-btn--xs"
                onClick={() =>
                  commit((draft) => {
                    for (const col of draft.structure.columns) {
                      col.visual = "auto";
                      col.visualConfig = undefined;
                      if (col.role === "heat" || col.role === "bar") {
                        col.role = "normal";
                      }
                    }
                  })
                }
              >
                {t("tableStudio.style.resetColumnVisualsBtn")}
              </button>
            ) : null}

            <div className="dq-table-ramp-list">
              {BUILTIN_TABLE_RAMPS.map((ramp) => (
                <button
                  key={ramp.id}
                  type="button"
                  className="dq-table-ramp-btn"
                  aria-pressed={style.paletteId === ramp.id}
                  onClick={() =>
                    commit((draft) => {
                      draft.style.paletteId = ramp.id;
                    })
                  }
                >
                  <span className="dq-table-ramp-bars" aria-hidden="true">
                    <span
                      className="dq-table-ramp-bar"
                      style={{
                        background: `linear-gradient(90deg, ${ramp.stops.join(", ")})`,
                      }}
                    />
                    {ramp.secondaryStops ? (
                      <span
                        className="dq-table-ramp-bar"
                        style={{
                          background: `linear-gradient(90deg, ${ramp.secondaryStops.join(", ")})`,
                        }}
                      />
                    ) : null}
                  </span>
                  <span className="dq-table-ramp-name">{t(ramp.labelKey)}</span>
                </button>
              ))}
            </div>

            <div className="dq-table-catalog-search">
              <div className="dq-search-box">
                <Search size={13} strokeWidth={1.6} aria-hidden="true" />
                <input
                  type="search"
                  value={rampSearch}
                  placeholder={t("tableStudio.palettes.searchCatalog")}
                  aria-label={t("tableStudio.palettes.searchCatalog")}
                  onChange={(e) => setRampSearch(e.target.value)}
                />
              </div>
              <div className="dq-table-catalog-mini">
                {filteredCatalog.map((pal) => {
                  const stops =
                    pal.kind === "sequential" || pal.kind === "diverging"
                      ? pal.colors
                      : pal.partners.paired_sequential_stops ??
                        pal.partners.paired_diverging_stops ??
                        pal.colors;
                  return (
                    <button
                      key={pal.id}
                      type="button"
                      className="dq-table-ramp-btn"
                      aria-pressed={style.paletteId === pal.id}
                      onClick={() =>
                        commit((draft) => {
                          draft.style.paletteId = pal.id;
                        })
                      }
                    >
                      <span className="dq-table-ramp-bars" aria-hidden="true">
                        <span
                          className="dq-table-ramp-bar"
                          style={{
                            background: `linear-gradient(90deg, ${stops.join(", ")})`,
                          }}
                        />
                      </span>
                      <span className="dq-table-ramp-name">
                        {isZh ? pal.name.zh : pal.name.en}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </details>
          </>
        ) : null}

        {styleInspectorTab === "refine" ? (
          <>
        {/* 3. Heatmap */}
        <details className="dq-style-acc" open>
          <summary className="dq-style-acc__sum">
            <span className="dq-style-acc__lead">
              <ChevronDown size={14} strokeWidth={1.6} className="dq-acc-chevron" aria-hidden="true" />
              <span>{t("tableStudio.style.secHeatmap")}</span>
            </span>
            <span className="dq-style-acc__badge">
              {t(`tableStudio.style.scopes.${style.heatScope}`)}
            </span>
          </summary>
          <div
            className={`dq-style-acc__body${
              !hasAnyHeatCapable ? " dq-style-acc__body--disabled" : ""
            }`}
          >
            {!hasAnyHeatCapable ? (
              <p className="dq-style-disabled-note">{t("tableStudio.style.heatDisabledHint")}</p>
            ) : style.preset !== "matrix_heatmap" && !model.hasActiveHeatColumns ? (
              <div className="dq-style-mode-hint">
                <span>{t("tableStudio.style.scopeNeedHeatmapNote")}</span>
                <button
                  type="button"
                  className="dq-btn dq-btn--xs"
                  onClick={() =>
                    commit((draft) => {
                      draft.style.preset = "matrix_heatmap";
                      draft.style.lastStyledPreset = "matrix_heatmap";
                      if (draft.structure.stage === "raw") {
                        draft.structure.stage = "tidied";
                      }
                    })
                  }
                >
                  {t("tableStudio.style.switchToHeatmapBtn")}
                </button>
              </div>
            ) : model.isMultiScaleHeat && style.heatScope === "per_column" ? (
              <div className="dq-style-mode-hint">
                <span>{t("tableStudio.style.multiScaleRowHint")}</span>
                <button
                  type="button"
                  className="dq-btn dq-btn--xs"
                  onClick={() =>
                    commit((draft) => {
                      draft.style.heatScope = "per_row";
                    })
                  }
                >
                  {t("tableStudio.style.switchToPerRowBtn")}
                </button>
              </div>
            ) : null}

            <div className="dq-field-label">{t("tableStudio.style.scopeLabel")}</div>
            <div className="dq-table-2x2-grid">
              {HEAT_SCOPES.map((sc) => {
                const blockedGlobal = sc === "global" && !model.globalHeatAllowed;
                const disabled = !hasAnyHeatCapable || blockedGlobal;
                return (
                  <button
                    key={sc}
                    type="button"
                    className="dq-btn dq-table-grid-btn"
                    disabled={disabled}
                    aria-pressed={style.heatScope === sc}
                    title={
                      blockedGlobal
                        ? t("tableStudio.style.globalDisabledReason")
                        : t(`tableStudio.style.scopes.${sc}`)
                    }
                    onClick={() =>
                      commit((draft) => {
                        draft.style.heatScope = sc;
                      })
                    }
                  >
                    {t(`tableStudio.style.scopes.${sc}`)}
                  </button>
                );
              })}
            </div>
            {!model.globalHeatAllowed && hasAnyHeatCapable ? (
              <p className="dq-style-disabled-note">
                {t("tableStudio.style.globalDisabledReason")}
              </p>
            ) : null}

            <div className="dq-table-inline-field">
              <span className="dq-field-label">{t("tableStudio.style.centerLabel")}</span>
              <div className="dq-inline-seg">
                <button
                  type="button"
                  className="dq-btn dq-btn--xs"
                  disabled={!hasAnyHeatCapable}
                  aria-pressed={style.heatCenter === "auto"}
                  onClick={() =>
                    commit((draft) => {
                      draft.style.heatCenter = "auto";
                    })
                  }
                >
                  {t("tableStudio.style.centerAuto")}
                </button>
                <button
                  type="button"
                  className="dq-btn dq-btn--xs"
                  disabled={!hasAnyHeatCapable}
                  aria-pressed={typeof style.heatCenter === "number"}
                  onClick={() => {
                    const num = Number(customCenterText);
                    commit((draft) => {
                      draft.style.heatCenter = Number.isFinite(num) ? num : 0;
                    });
                  }}
                >
                  {t("tableStudio.style.centerCustom")}
                </button>
              </div>
            </div>

            {typeof style.heatCenter === "number" ? (
              <input
                type="number"
                step="any"
                className="dq-input dq-input--compact"
                disabled={!hasAnyHeatCapable}
                aria-label={t("tableStudio.style.centerInputLabel")}
                value={String(style.heatCenter)}
                onChange={(e) => {
                  setCustomCenterText(e.target.value);
                  const num = Number(e.target.value);
                  if (Number.isFinite(num)) {
                    commit((draft) => {
                      draft.style.heatCenter = num;
                    });
                  }
                }}
              />
            ) : null}

            <label className="dq-check-row">
              <input
                type="checkbox"
                disabled={!hasAnyHeatCapable}
                checked={style.heatLog}
                onChange={(e) =>
                  commit((draft) => {
                    draft.style.heatLog = e.target.checked;
                  })
                }
              />
              <span>{t("tableStudio.style.logScale")}</span>
            </label>

            <label className="dq-check-row">
              <input
                type="checkbox"
                disabled={!hasAnyHeatCapable}
                checked={(style.heatDomainClip ?? "minmax") === "p5_p95"}
                onChange={(e) => {
                  const checked = e.target.checked;
                  commit((draft) => {
                    draft.style.heatDomainClip = checked ? "p5_p95" : "minmax";
                  });
                }}
              />
              <span>{t("tableStudio.style.outlierClipGlobal")}</span>
            </label>

            <label className="dq-check-row">
              <input
                type="checkbox"
                checked={structure.excludeSummaryRows !== false}
                onChange={(e) => {
                  const checked = e.target.checked;
                  commit((draft) => {
                    draft.structure.excludeSummaryRows = checked;
                  });
                }}
              />
              <span>{t("tableStudio.style.excludeSummaryRows")}</span>
            </label>
          </div>
        </details>

        {/* 4. Emphasis */}
        <details className="dq-style-acc">
          <summary className="dq-style-acc__sum">
            <span className="dq-style-acc__lead">
              <ChevronDown size={14} strokeWidth={1.6} className="dq-acc-chevron" aria-hidden="true" />
              <span>{t("tableStudio.style.secEmphasis")}</span>
            </span>
            <span className="dq-style-acc__badge">
              {t(`tableStudio.style.emphasisModes.${style.emphasis}.title`)}
            </span>
          </summary>
          <div
            className={`dq-style-acc__body${!hasSigSource ? " dq-style-acc__body--disabled" : ""}`}
          >
            {!hasSigSource ? (
              <p className="dq-style-disabled-note">
                {t("tableStudio.style.emphasisDisabledHint")}
              </p>
            ) : null}
            <div className="dq-table-preset-list">
              {EMPHASIS_MODES.map((mode) => (
                <button
                  key={mode}
                  type="button"
                  className="dq-table-preset-card"
                  disabled={!hasSigSource}
                  aria-pressed={style.emphasis === mode}
                  onClick={() =>
                    commit((draft) => {
                      draft.style.emphasis = mode;
                    })
                  }
                >
                  <span className="dq-table-preset-card__title">
                    {t(`tableStudio.style.emphasisModes.${mode}.title`)}
                  </span>
                  <span className="dq-table-preset-card__desc">
                    {t(`tableStudio.style.emphasisModes.${mode}.desc`)}
                  </span>
                </button>
              ))}
            </div>
          </div>
        </details>

        {/* 5. Row Rhythm & Tabular Nums */}
        <details className="dq-style-acc">
          <summary className="dq-style-acc__sum">
            <span className="dq-style-acc__lead">
              <ChevronDown size={14} strokeWidth={1.6} className="dq-acc-chevron" aria-hidden="true" />
              <span>{t("tableStudio.style.secRhythm")}</span>
            </span>
            <span className="dq-style-acc__badge">
              {t(`tableStudio.style.rhythms.${style.rowRhythm}`)}
            </span>
          </summary>
          <div className="dq-style-acc__body">
            {rhythmDisabled ? (
              <p className="dq-style-disabled-note">{t("tableStudio.style.rhythmDisabledHint")}</p>
            ) : null}
            <div className="dq-table-rhythm-row">
              {RHYTHM_MODES.map((rm) => (
                <button
                  key={rm}
                  type="button"
                  className="dq-btn dq-btn--xs"
                  disabled={rhythmDisabled}
                  aria-pressed={style.rowRhythm === rm}
                  onClick={() =>
                    commit((draft) => {
                      draft.style.rowRhythm = rm;
                    })
                  }
                >
                  {t(`tableStudio.style.rhythms.${rm}`)}
                </button>
              ))}
            </div>

            <label className="dq-check-row">
              <input
                type="checkbox"
                checked={style.tabularNums}
                onChange={(e) =>
                  commit((draft) => {
                    draft.style.tabularNums = e.target.checked;
                  })
                }
              />
              <span>{t("tableStudio.style.tabularNums")}</span>
            </label>
          </div>
        </details>
          </>
        ) : null}

        {styleInspectorTab === "audit" ? (
        /* 6. Source-Free Mathematical Forensics (GRIM · Count-% · statcheck) */
        <details className="dq-style-acc" open>
          <summary className="dq-style-acc__sum">
            <span className="dq-style-acc__lead">
              <ChevronDown size={14} strokeWidth={1.6} className="dq-acc-chevron" aria-hidden="true" />
              <span>{t("tableStudio.style.secForensics")}</span>
            </span>
            <span className="dq-style-acc__badge">
              {t("tableStudio.style.forensicsBadgeReady")}
            </span>
          </summary>
          <div className="dq-style-acc__body">
            <p className="dq-style-disabled-note">{t("tableStudio.style.forensicsHint")}</p>
            <button
              type="button"
              className="dq-btn dq-btn--xs"
              disabled={forensicLoading}
              onClick={async () => {
                setForensicLoading(true);
                try {
                  const res = await fetch("/api/v2/tables/forensic-audit", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                      headers: model.headers.map((h) => h.rawLabel || h.label),
                      body: model.blocks.flatMap((blk) =>
                        blk.rows.map((row) => row.map((c) => c.display || c.raw)),
                      ),
                      footnotes_text: model.footnotes.map((fn) => fn.text).join("\n"),
                    }),
                  });
                  if (res.ok) {
                    const data = await res.json();
                    setForensicResult(data);
                  }
                } finally {
                  setForensicLoading(false);
                }
              }}
            >
              {forensicLoading
                ? t("tableStudio.style.forensicsRunning")
                : t("tableStudio.style.forensicsRunBtn")}
            </button>
            {forensicResult ? (
              <div style={{ marginTop: 8, fontSize: 11.5, color: "var(--text-2)", fontVariantNumeric: "tabular-nums" }}>
                <strong>
                  {forensicResult.source_free_clean
                    ? t("tableStudio.style.forensicsClean", {
                        checked:
                          forensicResult.grim_checked +
                          (forensicResult.agrimmer_checked ?? 0) +
                          (forensicResult.sprite_checked ?? 0) +
                          (forensicResult.bhatia_davis_checked ?? 0) +
                          forensicResult.count_pct_checked +
                          forensicResult.statcheck_checked,
                      })
                    : t("tableStudio.style.forensicsIssues", {
                        count: forensicResult.total_anomalies,
                        checked:
                          forensicResult.grim_checked +
                          (forensicResult.agrimmer_checked ?? 0) +
                          (forensicResult.sprite_checked ?? 0) +
                          (forensicResult.bhatia_davis_checked ?? 0) +
                          forensicResult.count_pct_checked +
                          forensicResult.statcheck_checked,
                      })}
                </strong>
                {forensicResult.grim_inconsistencies
                  .concat(forensicResult.agrimmer_inconsistencies ?? [])
                  .concat(forensicResult.sprite_inconsistencies ?? [])
                  .concat(forensicResult.bhatia_davis_inconsistencies ?? [])
                  .concat(forensicResult.count_pct_inconsistencies)
                  .concat(forensicResult.statcheck_inconsistencies)
                  .slice(0, 8)
                  .map((item, idx) => (
                    <div key={idx} style={{ marginTop: 4, fontSize: 11 }}>
                      {String(item.cell ?? item.row_label ?? item.kind ?? "Check")}{" "}
                      {item.expected_pct !== undefined
                        ? `→ ${String(item.expected_pct)}%`
                        : item.recomputed_p !== undefined
                          ? `→ P=${String(item.recomputed_p)}`
                          : item.reason === "agrimmer_parity_granularity_infeasible"
                            ? "→ GRIMMER parity fail"
                            : String(item.reason ?? "").includes("sprite")
                              ? t("tableStudio.style.spriteFailSuffix")
                              : item.max_possible_sd !== undefined
                                ? `→ max SD=${String(item.max_possible_sd)}`
                                : item.nearest_integer_sum !== undefined
                                  ? `→ sum=${String(item.nearest_integer_sum)}`
                                  : ""}
                    </div>
                  ))}
                {!forensicResult.source_free_clean && forensicResult.defect_tickets ? (
                  <button
                    type="button"
                    className="dq-btn dq-btn--xs"
                    style={{ marginTop: 6 }}
                    onClick={() => downloadTableTickets(forensicResult.defect_tickets, "table_forensics")}
                  >
                    <Download size={12} strokeWidth={1.6} aria-hidden="true" />
                    <span>{t("tableStudio.style.dlTicketsBtn")}</span>
                  </button>
                ) : null}
              </div>
            ) : null}

            <div style={{ marginTop: 12, paddingTop: 10, borderTop: "1px solid var(--border)" }}>
              <div style={{ fontSize: 11.5, fontWeight: 600, color: "var(--text-1)", marginBottom: 6 }}>
                {t("tableStudio.style.crossModalTitle")}
              </div>

              <div className="dq-segmented" role="group" style={{ marginBottom: 8, width: "100%" }}>
                <button
                  type="button"
                  className="dq-btn dq-btn--xs"
                  style={{
                    flex: 1,
                    minWidth: 0,
                    justifyContent: "center",
                    whiteSpace: "nowrap",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                  }}
                  aria-pressed={cmMode === "table"}
                  onClick={() => setCmMode("table")}
                >
                  {t("tableStudio.style.cmModeTable")}
                </button>
                <button
                  type="button"
                  className="dq-btn dq-btn--xs"
                  style={{
                    flex: 1,
                    minWidth: 0,
                    justifyContent: "center",
                    whiteSpace: "nowrap",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                  }}
                  aria-pressed={cmMode === "cm4"}
                  onClick={() => setCmMode("cm4")}
                >
                  {t("tableStudio.style.cmModeSourceData")}
                </button>
              </div>

              <label className="dq-check-row dq-check-row--xs" style={{ marginBottom: 6 }}>
                <input
                  type="checkbox"
                  checked={cmAllPages}
                  onChange={(e) => setCmAllPages(e.target.checked)}
                />
                <span>{t("tableStudio.style.cmAllPagesToggle")}</span>
              </label>

              {cmMode === "table" ? (
                <>
                  <p className="dq-style-disabled-note" style={{ marginBottom: 6 }}>
                    {t("tableStudio.style.crossModalHint")}
                  </p>
                  <input
                    type="text"
                    className="dq-input"
                    style={{ width: "100%", fontSize: 11, marginBottom: 6 }}
                    placeholder={t("tableStudio.style.crossModalCaptionPlaceholder")}
                    value={cmCaption}
                    onChange={(e) => setCmCaption(e.target.value)}
                  />
                  <label className="dq-btn dq-btn--xs" style={{ display: "inline-flex", cursor: "pointer" }}>
                    <input
                      type="file"
                      accept=".pdf,.svg"
                      style={{ display: "none" }}
                      disabled={cmLoading}
                      onChange={async (e) => {
                        const file = e.target.files?.[0];
                        e.target.value = "";
                        if (!file) return;
                        setCmLoading(true);
                        try {
                          const fd = new FormData();
                          fd.append("figure_file", file);
                          fd.append("headers_json", JSON.stringify(model.headers.map((h) => h.rawLabel || h.label)));
                          fd.append(
                            "body_json",
                            JSON.stringify(
                              model.blocks.flatMap((blk) =>
                                blk.rows.map((row) => row.map((c) => c.display || c.raw)),
                              ),
                            ),
                          );
                          fd.append("caption_text", cmCaption);
                          fd.append("footnotes_text", model.footnotes.map((fn) => fn.text).join("\n"));
                          fd.append("all_pages", String(cmAllPages));
                          const res = await fetch("/api/v2/tables/cross-modal-audit", {
                            method: "POST",
                            body: fd,
                          });
                          if (res.ok) {
                            const data = await res.json();
                            setCmResult({
                              ...data.cross_modal,
                              defect_tickets: data.defect_tickets,
                            });
                          }
                        } finally {
                          setCmLoading(false);
                        }
                      }}
                    />
                    {cmLoading ? t("tableStudio.style.forensicsRunning") : t("tableStudio.style.crossModalUploadBtn")}
                  </label>
                  {cmResult ? (
                    <div style={{ marginTop: 8, fontSize: 11.5, color: "var(--text-2)", fontVariantNumeric: "tabular-nums" }}>
                      <strong>
                        {cmResult.cross_modal_clean
                          ? t("tableStudio.style.crossModalClean", { checked: cmResult.n_checks_executed })
                          : t("tableStudio.style.crossModalIssues", {
                              count: cmResult.n_contradictions,
                              checked: cmResult.n_checks_executed,
                            })}
                      </strong>
                      {cmResult.contradictions.slice(0, 5).map((c, idx) => (
                        <div key={idx} style={{ marginTop: 4, fontSize: 11 }}>
                          {t("tableStudio.style.crossModalItem", {
                            rule: String(c.rule ?? "CM"),
                            kind: String(c.kind ?? "mismatch"),
                            group: String(c.group ?? c.matched_key ?? ""),
                          })}
                        </div>
                      ))}
                      {!cmResult.cross_modal_clean && cmResult.defect_tickets ? (
                        <button
                          type="button"
                          className="dq-btn dq-btn--xs"
                          style={{ marginTop: 6 }}
                          onClick={() => downloadTableTickets(cmResult.defect_tickets, "cross_modal")}
                        >
                          <Download size={12} strokeWidth={1.6} aria-hidden="true" />
                          <span>{t("tableStudio.style.dlTicketsBtn")}</span>
                        </button>
                      ) : null}
                    </div>
                  ) : null}
                </>
              ) : (
                <>
                  <p className="dq-style-disabled-note" style={{ marginBottom: 6 }}>
                    {t("tableStudio.style.cm4Hint")}
                  </p>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 6 }}>
                    <label className="dq-btn dq-btn--xs" style={{ display: "inline-flex", cursor: "pointer" }}>
                      <input
                        type="file"
                        accept=".xlsx,.csv,.tsv,.zip"
                        style={{ display: "none" }}
                        disabled={cmLoading}
                        onChange={(e) => {
                          const sf = e.target.files?.[0] ?? null;
                          setCm4SourceFile(sf);
                          e.target.value = "";
                        }}
                      />
                      <span>
                        {cm4SourceFile
                          ? cm4SourceFile.name
                          : t("tableStudio.style.cm4ChooseSourceFile")}
                      </span>
                    </label>
                    {cm4SourceFile ? (
                      <button
                        type="button"
                        className="dq-btn dq-btn--ghost dq-btn--xs"
                        onClick={() => setCm4SourceFile(null)}
                      >
                        {t("tableStudio.style.cm4ClearSourceFile")}
                      </button>
                    ) : null}
                  </div>

                  <label className="dq-btn dq-btn--primary dq-btn--xs" style={{ display: "inline-flex", cursor: "pointer" }}>
                    <input
                      type="file"
                      accept=".pdf,.svg"
                      style={{ display: "none" }}
                      disabled={cmLoading}
                      onChange={async (e) => {
                        const figFile = e.target.files?.[0];
                        e.target.value = "";
                        if (!figFile) return;
                        setCmLoading(true);
                        try {
                          const fd = new FormData();
                          fd.append("figure_file", figFile);
                          fd.append("all_pages", String(cmAllPages));
                          if (cm4SourceFile) {
                            fd.append("source_data_file", cm4SourceFile);
                          } else {
                            const baseGrid = (doc.sourceRaw ?? doc.raw).grid;
                            fd.append("fallback_headers_json", JSON.stringify(baseGrid[0] ?? []));
                            fd.append("fallback_body_json", JSON.stringify(baseGrid.slice(1)));
                          }
                          const res = await fetch("/api/v2/tables/source-data-audit", {
                            method: "POST",
                            body: fd,
                          });
                          if (res.ok) {
                            const data = await res.json();
                            setCm4Result(data);
                          }
                        } finally {
                          setCmLoading(false);
                        }
                      }}
                    />
                    <span>
                      {cmLoading
                        ? t("tableStudio.style.forensicsRunning")
                        : t("tableStudio.style.cm4UploadFigureBtn")}
                    </span>
                  </label>

                  {cm4Result ? (
                    <div style={{ marginTop: 8, fontSize: 11.5, color: "var(--text-2)", fontVariantNumeric: "tabular-nums" }}>
                      <strong>
                        {cm4Result.cm4_report.cross_modal_clean
                          ? t("tableStudio.style.cm4Clean", {
                              pages: cm4Result.cm4_report.pages_scanned ?? 1,
                              panels: cm4Result.cm4_report.panels_calibrated ?? cm4Result.cm4_report.n_checks_executed,
                            })
                          : t("tableStudio.style.cm4Issues", {
                              count: cm4Result.cm4_report.n_contradictions,
                              panels: cm4Result.cm4_report.panels_calibrated ?? cm4Result.cm4_report.n_checks_executed,
                            })}
                      </strong>
                      {cm4Result.cm4_report.contradictions.slice(0, 6).map((c, idx) => (
                        <div key={idx} style={{ marginTop: 4, fontSize: 11 }}>
                          {t("tableStudio.style.crossModalItem", {
                            rule: String(c.rule ?? "CM4"),
                            kind: String(c.kind ?? "mismatch"),
                            group: String(c.group ?? c.sheet ?? ""),
                          })}
                        </div>
                      ))}
                      {!cm4Result.cm4_report.cross_modal_clean && cm4Result.defect_tickets ? (
                        <button
                          type="button"
                          className="dq-btn dq-btn--xs"
                          style={{ marginTop: 6 }}
                          onClick={() => downloadTableTickets(cm4Result.defect_tickets, "cm4_source_data")}
                        >
                          <Download size={12} strokeWidth={1.6} aria-hidden="true" />
                          <span>{t("tableStudio.style.dlTicketsBtn")}</span>
                        </button>
                      ) : null}
                    </div>
                  ) : null}
                </>
              )}
            </div>
          </div>
        </details>
        ) : null}
      </div>
    </aside>
  );
}
