import React, { useEffect, useId, useRef } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Check,
  ChevronDown,
  ClipboardPaste,
  Copy,
  Eye,
  HelpCircle,
  Home,
  MoreHorizontal,
  Plus,
  ShieldCheck,
  Upload,
  X,
} from "lucide-react";
import { useTranslation } from "react-i18next";
import { useLayoutStudioStore } from "../layout/layoutStore";
import { useStudioStore } from "../store";
import { copyRichTableToClipboard } from "../table/clipboardCopy";
import {
  buildClipboardTsv,
  buildStandaloneStyledHtml,
} from "../table/exporters";
import { buildModel } from "../table/pipeline";
import { useTableStudioStore } from "../table/tableStore";
import { BrandMark } from "./BrandMark";
import { tetherPopoverFallback } from "./ModalDialog";

export function TopBar(): React.ReactElement {
  const { t, i18n } = useTranslation();
  const studioMode = useStudioStore((s) => s.studioMode);
  const setStudioMode = useStudioStore((s) => s.setStudioMode);
  const pageMode = useStudioStore((s) => s.pageMode);
  const figure = useStudioStore((s) => s.figure);
  const catalogPalettes = useStudioStore((s) => s.palettes);
  const sessionFigures = useStudioStore((s) => s.sessionFigures);

  const goToLanding = useStudioStore((s) => s.goToLanding);
  const switchFigure = useStudioStore((s) => s.switchFigure);
  const uploadFile = useStudioStore((s) => s.uploadFile);
  const setKeepConsistent = useStudioStore((s) => s.setKeepConsistent);
  const openDialog = useStudioStore((s) => s.openDialog);
  const setRightIslandOpen = useStudioStore((s) => s.setRightIslandOpen);
  const setFigureInspectorTab = useStudioStore((s) => s.setFigureInspectorTab);

  // Table Studio state
  const tablePageMode = useTableStudioStore((s) => s.tablePageMode);
  const tableSamples = useTableStudioStore((s) => s.samples);
  const tableDocs = useTableStudioStore((s) => s.docs);
  const pendingReuploads = useTableStudioStore((s) => s.pendingReuploads);
  const tableOrder = useTableStudioStore((s) => s.order);
  const activeTableId = useTableStudioStore((s) => s.activeId);

  const goToTableLanding = useTableStudioStore((s) => s.goToTableLanding);
  const switchDoc = useTableStudioStore((s) => s.switchDoc);
  const removeDoc = useTableStudioStore((s) => s.removeDoc);
  const setTableModal = useTableStudioStore((s) => s.setActiveModal);
  const setStyleInspectorTab = useTableStudioStore((s) => s.setStyleInspectorTab);

  const activeTableDoc = activeTableId ? tableDocs[activeTableId] : undefined;

  // Layout Studio state
  const layoutPageMode = useLayoutStudioStore((s) => s.layoutPageMode);
  const layoutComposed = useLayoutStudioStore((s) => s.composed);
  const layoutSelectedIds = useLayoutStudioStore((s) => s.selectedIds);
  const layoutHandoffBusy = useLayoutStudioStore((s) => s.handoffBusy);
  const goToLayoutLanding = useLayoutStudioStore((s) => s.goToLayoutLanding);
  const setLayoutInspectorTab = useLayoutStudioStore((s) => s.setInspectorTab);
  const setLayoutExportOpen = useLayoutStudioStore((s) => s.setExportModalOpen);
  const exportHandoffSvgFile = useLayoutStudioStore((s) => s.exportHandoffSvgFile);
  const uploadLayoutFiles = useLayoutStudioStore((s) => s.uploadLayoutFiles);

  const layoutAddInputRef = useRef<HTMLInputElement | null>(null);
  const figTriggerRef = useRef<HTMLButtonElement | null>(null);
  const figPopoverRef = useRef<HTMLDivElement | null>(null);
  const addFileInputRef = useRef<HTMLInputElement | null>(null);
  const tblTriggerRef = useRef<HTMLButtonElement | null>(null);
  const tblPopoverRef = useRef<HTMLDivElement | null>(null);
  const tblFileInputRef = useRef<HTMLInputElement | null>(null);
  const exportSplitTriggerRef = useRef<HTMLButtonElement | null>(null);
  const exportSplitPopoverRef = useRef<HTMLDivElement | null>(null);
  const moreTriggerRef = useRef<HTMLButtonElement | null>(null);
  const morePopoverRef = useRef<HTMLDivElement | null>(null);

  const layoutAddInputId = useId();
  const figPopoverId = useId();
  const addFileInputId = useId();
  const tblPopoverId = useId();
  const tblFileInputId = useId();
  const exportSplitPopoverId = useId();
  const morePopoverId = useId();

  const isZh = i18n.language.startsWith("zh");
  const langKey: "en" | "zh" = isZh ? "zh" : "en";

  const inLayoutEditor = studioMode === "layout" && layoutPageMode === "editor";
  const inFigureEditor = studioMode === "figure" && pageMode === "editor" && Boolean(figure);
  const inTableEditor =
    studioMode === "table" && tablePageMode === "editor" && Boolean(activeTableDoc);
  const inEditor = inLayoutEditor || inFigureEditor || inTableEditor;

  // Tether popovers cleanly when CSS Anchor Positioning is unsupported
  useEffect(() => {
    const pop = figPopoverRef.current;
    if (!pop) return;
    const onToggle = (ev: Event): void => {
      if ((ev as ToggleEvent).newState === "open") {
        tetherPopoverFallback(pop, figTriggerRef.current, false);
      }
    };
    pop.addEventListener("toggle", onToggle);
    return () => pop.removeEventListener("toggle", onToggle);
  }, [studioMode, pageMode, figure?.figure_id]);

  useEffect(() => {
    const pop = tblPopoverRef.current;
    if (!pop) return;
    const onToggle = (ev: Event): void => {
      if ((ev as ToggleEvent).newState === "open") {
        tetherPopoverFallback(pop, tblTriggerRef.current, false);
      }
    };
    pop.addEventListener("toggle", onToggle);
    return () => pop.removeEventListener("toggle", onToggle);
  }, [studioMode, activeTableId]);

  useEffect(() => {
    const pop = exportSplitPopoverRef.current;
    if (!pop) return;
    const onToggle = (ev: Event): void => {
      if ((ev as ToggleEvent).newState === "open") {
        tetherPopoverFallback(pop, exportSplitTriggerRef.current, true);
      }
    };
    pop.addEventListener("toggle", onToggle);
    return () => pop.removeEventListener("toggle", onToggle);
  }, [studioMode, activeTableId]);

  useEffect(() => {
    const pop = morePopoverRef.current;
    if (!pop) return;
    const onToggle = (ev: Event): void => {
      if ((ev as ToggleEvent).newState === "open") {
        tetherPopoverFallback(pop, moreTriggerRef.current, true);
      }
    };
    pop.addEventListener("toggle", onToggle);
    return () => pop.removeEventListener("toggle", onToggle);
  }, []);

  const closePopover = (ref: React.RefObject<HTMLDivElement | null>): void => {
    const pop = ref.current as (HTMLDivElement & { hidePopover?: () => void }) | null;
    pop?.hidePopover?.();
  };

  const getDocDisplayName = (sampleId: string | undefined, filename: string): string => {
    if (sampleId) {
      const s = tableSamples.find((item) => item.id === sampleId);
      if (s) return isZh ? s.title_zh : s.title_en;
    }
    return filename;
  };

  const activeDocLabel = activeTableDoc
    ? getDocDisplayName(activeTableDoc.raw.sampleId, activeTableDoc.raw.source.filename)
    : "";

  const handleCopyRichTable = async (): Promise<void> => {
    if (!activeTableDoc) return;
    const model = buildModel(activeTableDoc, langKey, catalogPalettes);
    await copyRichTableToClipboard(
      buildStandaloneStyledHtml(activeTableDoc, model),
      buildClipboardTsv(model),
    );
  };

  const handleTopSendLayoutToFigure = async (): Promise<void> => {
    const file = await exportHandoffSvgFile();
    if (!file) return;
    setLayoutExportOpen(false);
    setStudioMode("figure");
    await uploadFile(file);
  };

  const handleBrandClick = (): void => {
    if (studioMode === "plot") {
      window.dispatchEvent(new CustomEvent("danqing:plot-reset"));
    } else if (studioMode === "layout") {
      goToLayoutLanding();
    } else if (studioMode === "table") {
      goToTableLanding();
    } else {
      goToLanding();
    }
  };

  const popoverTriggerAttrs = { popovertarget: figPopoverId } as Record<string, unknown>;
  const tblPopoverTriggerAttrs = { popovertarget: tblPopoverId } as Record<string, unknown>;
  const exportSplitTriggerAttrs = { popovertarget: exportSplitPopoverId } as Record<string, unknown>;
  const morePopoverTriggerAttrs = { popovertarget: morePopoverId } as Record<string, unknown>;
  const popoverPanelAttrs = { popover: "auto" } as Record<string, unknown>;

  const layoutPassed = layoutComposed?.audit?.passed_count ?? 9;
  const layoutTotal = layoutComposed?.audit?.total_count ?? 9;
  const layoutAllPassed = layoutComposed?.audit?.all_passed ?? true;

  return (
    <header className="dq-topbar">
      {/* Left Detached Floating Pill(s): Brand Seal + Context Document Switcher */}
      <div className="dq-topbar__left">
        {!inEditor ? (
          <div className="dq-top-pill">
            <button type="button" className="dq-brand-btn" onClick={handleBrandClick}>
              <BrandMark variant="mark" size={20} className="dq-brand-mark" />
              <span>{t("app.brand")}</span>
            </button>
          </div>
        ) : (
          <>
            <div className="dq-top-pill dq-top-pill--compact">
              <button
                type="button"
                className="dq-brand-btn dq-brand-btn--icon-only"
                aria-label={t("tableStudio.topbar.backHome")}
                title={t("tableStudio.topbar.backHome")}
                onClick={handleBrandClick}
              >
                <BrandMark variant="mark" size={20} className="dq-brand-mark" />
              </button>
            </div>

            {inLayoutEditor ? (
              <>
                <div className="dq-top-pill">
                  <span className="dq-fig-trigger" style={{ cursor: "default" }}>
                    <span className="dq-fig-trigger__name">
                      {t("layoutStudio.topbar.activeSummary", {
                        count: layoutSelectedIds.length,
                        w: layoutComposed?.page_width_mm ?? 183,
                        h: layoutComposed?.page_height_mm ?? 166,
                      })}
                    </span>
                  </span>
                </div>

                <label htmlFor={layoutAddInputId} className="visually-hidden">
                  {t("layoutStudio.topbar.addPanels")}
                </label>
                <input
                  ref={layoutAddInputRef}
                  id={layoutAddInputId}
                  type="file"
                  multiple
                  accept=".pdf,.svg,.png,.jpg,.jpeg,.tif,.tiff,.webp"
                  className="visually-hidden"
                  onChange={(e) => {
                    if (e.target.files?.length) {
                      void uploadLayoutFiles(e.target.files);
                    }
                    e.currentTarget.value = "";
                  }}
                />
                <div className="dq-top-pill dq-top-pill--compact">
                  <button
                    type="button"
                    className="dq-btn dq-btn--ghost dq-btn--icon"
                    aria-label={t("layoutStudio.topbar.addPanels")}
                    title={t("layoutStudio.topbar.addPanels")}
                    onClick={() => layoutAddInputRef.current?.click()}
                  >
                    <Plus size={15} strokeWidth={1.7} aria-hidden="true" />
                  </button>
                </div>
              </>
            ) : null}

            {inFigureEditor && figure ? (
              <div className="dq-top-pill">
                <button
                  ref={figTriggerRef}
                  type="button"
                  className="dq-fig-trigger"
                  aria-label={`${t("a11y.figureSwitcher")}: ${figure.filename}`}
                  {...popoverTriggerAttrs}
                >
                  <span className="dq-fig-trigger__name">{figure.filename}</span>
                  <ChevronDown size={14} strokeWidth={1.6} aria-hidden="true" />
                </button>

                <div
                  ref={figPopoverRef}
                  id={figPopoverId}
                  className="dq-popover"
                  {...popoverPanelAttrs}
                >
                  {sessionFigures.map((sf) => (
                    <button
                      key={sf.figure_id}
                      type="button"
                      className="dq-popover-item"
                      onClick={() => {
                        closePopover(figPopoverRef);
                        if (sf.figure_id !== figure.figure_id) {
                          void switchFigure(sf.figure_id);
                        }
                      }}
                    >
                      <span>{sf.filename}</span>
                      {sf.figure_id === figure.figure_id ? (
                        <Check size={14} strokeWidth={1.6} aria-hidden="true" />
                      ) : null}
                    </button>
                  ))}
                  <div className="dq-popover-divider" />
                  <label className="dq-popover-check">
                    <input
                      type="checkbox"
                      checked={figure.keep_consistent}
                      onChange={(e) => void setKeepConsistent(e.target.checked)}
                    />
                    <span>{t("topbar.consistentAcrossFigures")}</span>
                  </label>
                  <div className="dq-popover-divider" />
                  <label htmlFor={addFileInputId} className="visually-hidden">
                    {t("topbar.addFigure")}
                  </label>
                  <input
                    ref={addFileInputRef}
                    id={addFileInputId}
                    type="file"
                    accept=".pdf,.svg,.csv,.tsv,.txt,.xlsx,.xls,image/*"
                    className="visually-hidden"
                    onChange={(e) => {
                      const files = e.target.files;
                      if (files && files.length > 0) {
                        closePopover(figPopoverRef);
                        void uploadFile(files[0]);
                      }
                      e.currentTarget.value = "";
                    }}
                  />
                  <button
                    type="button"
                    className="dq-popover-item"
                    onClick={() => addFileInputRef.current?.click()}
                  >
                    <span>{t("topbar.addFigure")}</span>
                    <Plus size={14} strokeWidth={1.6} aria-hidden="true" />
                  </button>
                </div>
              </div>
            ) : null}

            {inTableEditor && activeTableDoc ? (
              <div className="dq-top-pill">
                <button
                  ref={tblTriggerRef}
                  type="button"
                  className="dq-fig-trigger dq-tbl-trigger"
                  aria-label={`${t("tableStudio.topbar.datasetSwitcher")}: ${activeDocLabel}`}
                  title={activeDocLabel}
                  {...tblPopoverTriggerAttrs}
                >
                  <span className="dq-fig-trigger__name">{activeDocLabel}</span>
                  <ChevronDown size={14} strokeWidth={1.6} aria-hidden="true" />
                </button>

                <label htmlFor={tblFileInputId} className="visually-hidden">
                  {t("tableStudio.topbar.uploadMenu")}
                </label>
                <input
                  ref={tblFileInputRef}
                  id={tblFileInputId}
                  type="file"
                  accept=".csv,.tsv,.txt,.xlsx,.pdf,.svg"
                  className="visually-hidden"
                  onChange={(e) => {
                    const files = e.target.files;
                    if (files && files.length > 0) {
                      closePopover(tblPopoverRef);
                      void uploadFile(files[0]);
                    }
                    e.currentTarget.value = "";
                  }}
                />

                <div
                  ref={tblPopoverRef}
                  id={tblPopoverId}
                  className="dq-popover dq-popover--wide"
                  {...popoverPanelAttrs}
                >
                  {tableOrder.map((docId) => {
                    const docItem = tableDocs[docId];
                    const pendingMeta = pendingReuploads[docId];
                    if (!docItem && !pendingMeta) return null;
                    const itemLabel = docItem
                      ? getDocDisplayName(docItem.raw.sampleId, docItem.raw.source.filename)
                      : getDocDisplayName(pendingMeta.sampleId, pendingMeta.filename);
                    const isActive = docId === activeTableId;

                    return (
                      <div key={docId} className="dq-popover-doc-row">
                        <button
                          type="button"
                          className="dq-popover-item dq-popover-doc-row__main"
                          onClick={() => {
                            closePopover(tblPopoverRef);
                            if (docItem) {
                              switchDoc(docId);
                            } else {
                              tblFileInputRef.current?.click();
                            }
                          }}
                        >
                          <span className="dq-popover-doc-row__name">{itemLabel}</span>
                          {!docItem ? (
                            <span className="dq-reupload-tag">
                              ({t("tableStudio.topbar.reuploadTag")})
                            </span>
                          ) : isActive ? (
                            <Check size={14} strokeWidth={1.6} aria-hidden="true" />
                          ) : null}
                        </button>
                        <button
                          type="button"
                          className="dq-btn dq-btn--ghost dq-btn--icon dq-popover-doc-row__rm"
                          aria-label={t("tableStudio.topbar.removeDoc", { name: itemLabel })}
                          title={t("tableStudio.topbar.removeDoc", { name: itemLabel })}
                          onClick={(e) => {
                            e.stopPropagation();
                            removeDoc(docId);
                          }}
                        >
                          <X size={13} strokeWidth={1.6} aria-hidden="true" />
                        </button>
                      </div>
                    );
                  })}

                  <div className="dq-popover-divider" />

                  <button
                    type="button"
                    className="dq-popover-item"
                    onClick={() => {
                      closePopover(tblPopoverRef);
                      tblFileInputRef.current?.click();
                    }}
                  >
                    <span>{t("tableStudio.topbar.uploadMenu")}</span>
                    <Upload size={14} strokeWidth={1.5} aria-hidden="true" />
                  </button>

                  <button
                    type="button"
                    className="dq-popover-item"
                    onClick={() => {
                      closePopover(tblPopoverRef);
                      setTableModal("paste");
                    }}
                  >
                    <span>{t("tableStudio.topbar.pasteMenu")}</span>
                    <ClipboardPaste size={14} strokeWidth={1.5} aria-hidden="true" />
                  </button>

                  <button
                    type="button"
                    className="dq-popover-item"
                    onClick={() => {
                      closePopover(tblPopoverRef);
                      goToTableLanding();
                    }}
                  >
                    <span>{t("tableStudio.topbar.backHome")}</span>
                    <Home size={14} strokeWidth={1.5} aria-hidden="true" />
                  </button>
                </div>
              </div>
            ) : null}
          </>
        )}
      </div>

      {/* Center Detached Floating Pill: Monochrome Studio Switcher */}
      <div className="dq-topbar__center">
        <nav
          className="dq-top-pill dq-top-pill--mode"
          aria-label={t("tableStudio.a11y.modeSwitcher")}
        >
          <div className="dq-mode-switch" role="group">
            <button
              type="button"
              className="dq-mode-switch__btn"
              aria-pressed={studioMode === "plot"}
              onClick={() => setStudioMode("plot")}
            >
              <span>{t("tableStudio.mode.plot")}</span>
            </button>
            <button
              type="button"
              className="dq-mode-switch__btn"
              aria-pressed={studioMode === "layout"}
              onClick={() => setStudioMode("layout")}
            >
              <span>{t("tableStudio.mode.layout")}</span>
            </button>
            <button
              type="button"
              className="dq-mode-switch__btn"
              aria-pressed={studioMode === "figure"}
              onClick={() => setStudioMode("figure")}
            >
              <span>{t("tableStudio.mode.figure")}</span>
            </button>
            <button
              type="button"
              className="dq-mode-switch__btn"
              aria-pressed={studioMode === "table"}
              onClick={() => setStudioMode("table")}
            >
              <span>{t("tableStudio.mode.table")}</span>
            </button>
          </div>
        </nav>
      </div>

      {/* Right Detached Floating Pill: Quiet Gate Status, Handoff, Export & Utility Menu */}
      <div className="dq-topbar__right">
        <div className="dq-top-pill">
          {!inEditor ? (
            <>
              <div className="dq-lang-inline" role="group" aria-label={t("topbar.languageLabel")}>
                <button
                  type="button"
                  aria-pressed={!isZh}
                  onClick={() => void i18n.changeLanguage("en")}
                >
                  {t("topbar.langEn")}
                </button>
                <span className="dq-lang-inline__slash" aria-hidden="true">
                  /
                </span>
                <button
                  type="button"
                  aria-pressed={isZh}
                  onClick={() => void i18n.changeLanguage("zh")}
                >
                  {t("topbar.langZh")}
                </button>
              </div>
              <span className="dq-top-pill__sep" aria-hidden="true" />
            </>
          ) : null}

          {inLayoutEditor ? (
            <>
              <button
                type="button"
                className={`dq-gate-indicator${
                  !layoutAllPassed ? " dq-gate-indicator--warn" : ""
                }`}
                title={t("workspace.gate.layoutTitle", {
                  passed: layoutPassed,
                  total: layoutTotal,
                })}
                onClick={() => {
                  setLayoutInspectorTab("audit");
                  setRightIslandOpen(true);
                }}
              >
                <span className="dq-gate-indicator__dot" aria-hidden="true" />
                <span>
                  {t("workspace.gate.layoutPassed", {
                    passed: layoutPassed,
                    total: layoutTotal,
                  })}
                </span>
              </button>

              <button
                type="button"
                className="dq-btn dq-layout-handoff-topbtn dq-topbar-responsive-btn"
                disabled={!layoutComposed || layoutHandoffBusy}
                title={t("layoutStudio.topbar.sendToColorTitle")}
                onClick={() => void handleTopSendLayoutToFigure()}
              >
                <span className="dq-topbar-btn-label">
                  {layoutHandoffBusy
                    ? t("layoutStudio.topbar.sendingToColor")
                    : t("layoutStudio.topbar.sendToColor")}
                </span>
                <ArrowRight size={13} strokeWidth={1.7} aria-hidden="true" />
              </button>

              <button
                type="button"
                className="dq-btn dq-btn--primary"
                onClick={() => setLayoutExportOpen(true)}
              >
                {t("layoutStudio.topbar.finishExport")}
              </button>
            </>
          ) : null}

          {inFigureEditor && figure ? (
            <>
              <button
                type="button"
                className="dq-gate-indicator"
                title={t("workspace.gate.figureTitle")}
                onClick={() => {
                  setFigureInspectorTab("audit");
                  setRightIslandOpen(true);
                }}
              >
                <span className="dq-gate-indicator__dot" aria-hidden="true" />
                <span className="dq-topbar-btn-label">{t("workspace.gate.figureShield")}</span>
              </button>

              {figure.filename.startsWith("danqing_layout_") && layoutComposed ? (
                <button
                  type="button"
                  className="dq-btn dq-topbar-responsive-btn"
                  title={t("layoutStudio.topbar.backToLayoutTitle")}
                  onClick={() => setStudioMode("layout")}
                >
                  <ArrowLeft size={13} strokeWidth={1.7} aria-hidden="true" />
                  <span className="dq-topbar-btn-label">
                    {t("layoutStudio.topbar.backToLayout")}
                  </span>
                </button>
              ) : null}

              <button
                type="button"
                className="dq-btn dq-btn--primary"
                onClick={() => openDialog("export")}
              >
                {t("topbar.export")}
              </button>
            </>
          ) : null}

          {inTableEditor && activeTableDoc ? (
            <>
              <button
                type="button"
                className="dq-gate-indicator"
                title={t("workspace.gate.tableTitle")}
                onClick={() => {
                  setStyleInspectorTab("audit");
                  setRightIslandOpen(true);
                }}
              >
                <span className="dq-gate-indicator__dot" aria-hidden="true" />
                <span className="dq-topbar-btn-label">{t("workspace.gate.tableAudit")}</span>
              </button>

              <div className="dq-export-split-group">
                <button
                  type="button"
                  className="dq-btn dq-btn--primary dq-export-main-btn"
                  onClick={() => setTableModal("export")}
                >
                  {t("topbar.export")}
                </button>
                <button
                  ref={exportSplitTriggerRef}
                  type="button"
                  className="dq-btn dq-btn--primary dq-export-split-caret"
                  aria-label={t("tableStudio.topbar.moreExportActions")}
                  title={t("tableStudio.topbar.moreExportActions")}
                  {...exportSplitTriggerAttrs}
                >
                  <ChevronDown size={13} strokeWidth={1.8} aria-hidden="true" />
                </button>

                <div
                  ref={exportSplitPopoverRef}
                  id={exportSplitPopoverId}
                  className="dq-popover"
                  {...popoverPanelAttrs}
                >
                  <button
                    type="button"
                    className="dq-popover-item"
                    onClick={() => {
                      closePopover(exportSplitPopoverRef);
                      void handleCopyRichTable();
                    }}
                  >
                    <span>{t("tableStudio.copy.copyShortBtn")}</span>
                    <Copy size={14} strokeWidth={1.5} aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    className="dq-popover-item"
                    onClick={() => {
                      closePopover(exportSplitPopoverRef);
                      setTableModal("export");
                    }}
                  >
                    <span>{t("topbar.export")}</span>
                  </button>
                </div>
              </div>
            </>
          ) : null}

          <button
            ref={moreTriggerRef}
            type="button"
            className="dq-btn dq-btn--ghost dq-btn--icon"
            aria-label={t("topbar.moreMenu")}
            title={t("topbar.moreMenu")}
            {...morePopoverTriggerAttrs}
          >
            <MoreHorizontal size={16} strokeWidth={1.6} aria-hidden="true" />
          </button>

          <div
            ref={morePopoverRef}
            id={morePopoverId}
            className="dq-popover dq-popover--utility"
            {...popoverPanelAttrs}
          >
            <div className="dq-popover-lang-row">
              <span>{t("topbar.languageLabel")}</span>
              <div className="dq-lang-switch">
                <button
                  type="button"
                  aria-pressed={!isZh}
                  onClick={() => {
                    void i18n.changeLanguage("en");
                    closePopover(morePopoverRef);
                  }}
                >
                  {t("topbar.langEn")}
                </button>
                <button
                  type="button"
                  aria-pressed={isZh}
                  onClick={() => {
                    void i18n.changeLanguage("zh");
                    closePopover(morePopoverRef);
                  }}
                >
                  {t("topbar.langZh")}
                </button>
              </div>
            </div>

            <div className="dq-popover-divider" />

            <button
              type="button"
              className="dq-popover-item"
              onClick={() => {
                closePopover(morePopoverRef);
                openDialog("manuscript");
              }}
            >
              <span>{t("topbar.manuscriptGate")}</span>
              <ShieldCheck size={14} strokeWidth={1.5} aria-hidden="true" />
            </button>

            <button
              type="button"
              className="dq-popover-item"
              onClick={() => {
                closePopover(morePopoverRef);
                openDialog("psychophysics");
              }}
            >
              <span>{t("topbar.psychophysicsLab")}</span>
              <Eye size={14} strokeWidth={1.5} aria-hidden="true" />
            </button>

            <div className="dq-popover-divider" />

            <button
              type="button"
              className="dq-popover-item"
              onClick={() => {
                closePopover(morePopoverRef);
                openDialog("shortcuts");
              }}
            >
              <span>{t("topbar.shortcuts")}</span>
              <HelpCircle size={14} strokeWidth={1.5} aria-hidden="true" />
            </button>
          </div>
        </div>
      </div>
    </header>
  );
}
