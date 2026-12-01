import React, { useRef, useState } from "react";
import {
  Check,
  Columns2,
  Copy,
  Eye,
  Grid,
  Maximize2,
  Minimize2,
  Minus,
  Plus,
  Redo2,
  Undo2,
} from "lucide-react";
import { useTranslation } from "react-i18next";
import { useLayoutStudioStore } from "../layout/layoutStore";
import { useStudioStore } from "../store";
import {
  copyRichTableToClipboard,
  formatLiveStatusMessage,
} from "../table/clipboardCopy";
import {
  buildClipboardTsv,
  buildStandaloneStyledHtml,
} from "../table/exporters";
import { buildModel } from "../table/pipeline";
import { useTableStudioStore } from "../table/tableStore";

export function FloatingCanvasDock(): React.ReactElement | null {
  const { t, i18n } = useTranslation();
  const studioMode = useStudioStore((s) => s.studioMode);
  const pageMode = useStudioStore((s) => s.pageMode);
  const figure = useStudioStore((s) => s.figure);
  const catalogPalettes = useStudioStore((s) => s.palettes);
  const isComparingOriginal = useStudioStore((s) => s.isComparingOriginal);
  const splitCompareActive = useStudioStore((s) => s.splitCompareActive);
  const figureZoomPct = useStudioStore((s) => s.figureZoomPct);
  const leftIslandOpen = useStudioStore((s) => s.leftIslandOpen);
  const rightIslandOpen = useStudioStore((s) => s.rightIslandOpen);

  const undo = useStudioStore((s) => s.undo);
  const redo = useStudioStore((s) => s.redo);
  const setComparingOriginal = useStudioStore((s) => s.setComparingOriginal);
  const toggleSplitCompare = useStudioStore((s) => s.toggleSplitCompare);
  const toggleZenMode = useStudioStore((s) => s.toggleZenMode);

  // Layout state
  const layoutPageMode = useLayoutStudioStore((s) => s.layoutPageMode);
  const layoutComparingNaive = useLayoutStudioStore((s) => s.isComparingNaive);
  const layoutShowGuides = useLayoutStudioStore((s) => s.showGuides);
  const layoutZoomPct = useLayoutStudioStore((s) => s.zoomPct);
  const setLayoutComparingNaive = useLayoutStudioStore((s) => s.setComparingNaive);
  const setLayoutShowGuides = useLayoutStudioStore((s) => s.setShowGuides);
  const setLayoutZoomPct = useLayoutStudioStore((s) => s.setZoomPct);

  // Table state
  const tablePageMode = useTableStudioStore((s) => s.tablePageMode);
  const tableDocs = useTableStudioStore((s) => s.docs);
  const activeTableId = useTableStudioStore((s) => s.activeId);
  const historyPast = useTableStudioStore((s) => s.historyPast);
  const historyFuture = useTableStudioStore((s) => s.historyFuture);
  const isComparingRaw = useTableStudioStore((s) => s.isComparingRaw);
  const tableUndo = useTableStudioStore((s) => s.undo);
  const tableRedo = useTableStudioStore((s) => s.redo);
  const setComparingRaw = useTableStudioStore((s) => s.setComparingRaw);

  const activeTableDoc = activeTableId ? tableDocs[activeTableId] : undefined;
  const canTableUndo = (historyPast[activeTableId]?.length ?? 0) > 0;
  const canTableRedo = (historyFuture[activeTableId]?.length ?? 0) > 0;

  const isZh = i18n.language.startsWith("zh");
  const langKey: "en" | "zh" = isZh ? "zh" : "en";
  const isZen = !leftIslandOpen && !rightIslandOpen;

  const [copyState, setCopyState] = useState<"idle" | "copied" | "failed">("idle");
  const [copyMsg, setCopyMsg] = useState("");
  const copyTimerRef = useRef<number | null>(null);
  const compareDownTsRef = useRef<number>(0);
  const comparePointerHeldRef = useRef<boolean>(false);
  const wasStickyCompareRef = useRef<boolean>(false);

  const handleCopyRichTable = async (): Promise<void> => {
    if (!activeTableDoc) return;
    const model = buildModel(activeTableDoc, langKey, catalogPalettes);
    const html = buildStandaloneStyledHtml(activeTableDoc, model);
    const tsv = buildClipboardTsv(model);
    const ok = await copyRichTableToClipboard(html, tsv);
    setCopyState(ok ? "copied" : "failed");
    setCopyMsg(
      formatLiveStatusMessage(
        ok ? t("tableStudio.copy.copiedToast") : t("tableStudio.copy.failedToast"),
      ),
    );
    if (copyTimerRef.current) {
      window.clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = window.setTimeout(() => {
      setCopyState("idle");
      setCopyMsg("");
    }, 2200);
  };

  const inLayoutEditor = studioMode === "layout" && layoutPageMode === "editor";
  const inFigureEditor = studioMode === "figure" && pageMode === "editor" && Boolean(figure);
  const inTableEditor = studioMode === "table" && tablePageMode === "editor" && Boolean(activeTableDoc);

  if (!inLayoutEditor && !inFigureEditor && !inTableEditor) {
    return null;
  }

  return (
    <div
      className="dq-canvas-dock"
      role="toolbar"
      aria-label={t("workspace.dock.ariaLabel")}
    >
      {inLayoutEditor ? (
        <>
          <button
            type="button"
            className="dq-canvas-dock__btn"
            aria-pressed={layoutComparingNaive}
            title={t("layoutStudio.topbar.holdCompare")}
            onClick={() => setLayoutComparingNaive(!layoutComparingNaive)}
          >
            <Eye size={14} strokeWidth={1.6} aria-hidden="true" />
            <span className="dq-canvas-dock__label">{t("layoutStudio.topbar.holdCompare")}</span>
          </button>

          <button
            type="button"
            className="dq-canvas-dock__btn"
            aria-pressed={layoutShowGuides}
            title={t("layoutStudio.topbar.spineGuides")}
            onClick={() => setLayoutShowGuides(!layoutShowGuides)}
          >
            <Grid size={14} strokeWidth={1.6} aria-hidden="true" />
            <span className="dq-canvas-dock__label">{t("layoutStudio.topbar.spineGuides")}</span>
          </button>

          <span className="dq-canvas-dock__sep" aria-hidden="true" />

          <button
            type="button"
            className="dq-canvas-dock__btn dq-canvas-dock__btn--icon"
            aria-label={t("layoutStudio.canvas.zoomOut")}
            title={t("layoutStudio.canvas.zoomOut")}
            onClick={() => setLayoutZoomPct(layoutZoomPct - 15)}
          >
            <Minus size={14} strokeWidth={1.6} aria-hidden="true" />
          </button>
          <span className="dq-canvas-dock__val">{layoutZoomPct}%</span>
          <button
            type="button"
            className="dq-canvas-dock__btn dq-canvas-dock__btn--icon"
            aria-label={t("layoutStudio.canvas.zoomIn")}
            title={t("layoutStudio.canvas.zoomIn")}
            onClick={() => setLayoutZoomPct(layoutZoomPct + 15)}
          >
            <Plus size={14} strokeWidth={1.6} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="dq-canvas-dock__btn"
            onClick={() => window.dispatchEvent(new CustomEvent("danqing:layout-fit"))}
          >
            <span>{t("layoutStudio.canvas.zoomFit")}</span>
          </button>
        </>
      ) : null}

      {inFigureEditor && figure ? (
        <>
          <button
            type="button"
            className="dq-canvas-dock__btn dq-canvas-dock__btn--icon"
            aria-label={t("topbar.undo")}
            title={t("topbar.undo")}
            aria-disabled={!figure.can_undo}
            onClick={() => {
              if (!figure.can_undo) return;
              void undo();
            }}
          >
            <Undo2 size={14} strokeWidth={1.6} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="dq-canvas-dock__btn dq-canvas-dock__btn--icon"
            aria-label={t("topbar.redo")}
            title={t("topbar.redo")}
            aria-disabled={!figure.can_redo}
            onClick={() => {
              if (!figure.can_redo) return;
              void redo();
            }}
          >
            <Redo2 size={14} strokeWidth={1.6} aria-hidden="true" />
          </button>

          <span className="dq-canvas-dock__sep" aria-hidden="true" />

          <button
            type="button"
            className="dq-canvas-dock__btn"
            aria-pressed={isComparingOriginal}
            onPointerDown={() => setComparingOriginal(true)}
            onPointerUp={() => setComparingOriginal(false)}
            onPointerLeave={() => setComparingOriginal(false)}
            onPointerCancel={() => setComparingOriginal(false)}
            onKeyDown={(e) => {
              if (e.key === " " || e.key === "Enter") setComparingOriginal(true);
            }}
            onKeyUp={(e) => {
              if (e.key === " " || e.key === "Enter") setComparingOriginal(false);
            }}
            onBlur={() => setComparingOriginal(false)}
          >
            <Eye size={14} strokeWidth={1.6} aria-hidden="true" />
            <span className="dq-canvas-dock__label">{t("topbar.holdToCompare")}</span>
          </button>

          <button
            type="button"
            className="dq-canvas-dock__btn dq-canvas-dock__btn--icon"
            aria-label={t("canvas.splitCompare")}
            title={t("canvas.splitCompare")}
            aria-pressed={splitCompareActive}
            onClick={toggleSplitCompare}
          >
            <Columns2 size={14} strokeWidth={1.6} aria-hidden="true" />
          </button>

          <span className="dq-canvas-dock__sep" aria-hidden="true" />

          <button
            type="button"
            className="dq-canvas-dock__btn dq-canvas-dock__btn--icon"
            aria-label={t("canvas.zoomOut")}
            title={t("canvas.zoomOut")}
            onClick={() => window.dispatchEvent(new CustomEvent("danqing:zoom-out"))}
          >
            <Minus size={14} strokeWidth={1.6} aria-hidden="true" />
          </button>
          <span className="dq-canvas-dock__val">{figureZoomPct}%</span>
          <button
            type="button"
            className="dq-canvas-dock__btn dq-canvas-dock__btn--icon"
            aria-label={t("canvas.zoomIn")}
            title={t("canvas.zoomIn")}
            onClick={() => window.dispatchEvent(new CustomEvent("danqing:zoom-in"))}
          >
            <Plus size={14} strokeWidth={1.6} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="dq-canvas-dock__btn"
            onClick={() => window.dispatchEvent(new CustomEvent("danqing:fit"))}
          >
            <span>{t("canvas.fit")}</span>
          </button>
        </>
      ) : null}

      {inTableEditor && activeTableDoc ? (
        <>
          <button
            type="button"
            className="dq-canvas-dock__btn dq-canvas-dock__btn--icon"
            aria-label={t("topbar.undo")}
            title={t("topbar.undo")}
            aria-disabled={!canTableUndo}
            onClick={() => {
              if (!canTableUndo) return;
              tableUndo();
            }}
          >
            <Undo2 size={14} strokeWidth={1.6} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="dq-canvas-dock__btn dq-canvas-dock__btn--icon"
            aria-label={t("topbar.redo")}
            title={t("topbar.redo")}
            aria-disabled={!canTableRedo}
            onClick={() => {
              if (!canTableRedo) return;
              tableRedo();
            }}
          >
            <Redo2 size={14} strokeWidth={1.6} aria-hidden="true" />
          </button>

          <span className="dq-canvas-dock__sep" aria-hidden="true" />

          <button
            type="button"
            className="dq-canvas-dock__btn"
            aria-pressed={isComparingRaw}
            title={t("tableStudio.topbar.holdCompare")}
            onPointerDown={() => {
              compareDownTsRef.current = performance.now();
              comparePointerHeldRef.current = true;
              wasStickyCompareRef.current = isComparingRaw;
              if (!isComparingRaw) {
                setComparingRaw(true);
              }
            }}
            onPointerUp={() => {
              if (!comparePointerHeldRef.current) return;
              comparePointerHeldRef.current = false;
              const elapsed = performance.now() - compareDownTsRef.current;
              if (elapsed >= 180 || wasStickyCompareRef.current) {
                setComparingRaw(false);
              }
            }}
            onPointerLeave={() => {
              if (comparePointerHeldRef.current) {
                comparePointerHeldRef.current = false;
                setComparingRaw(false);
              }
            }}
            onPointerCancel={() => {
              if (comparePointerHeldRef.current) {
                comparePointerHeldRef.current = false;
                setComparingRaw(false);
              }
            }}
            onKeyDown={(e) => {
              if (e.key === " " || e.key === "Enter") {
                e.preventDefault();
                setComparingRaw(!isComparingRaw);
              }
            }}
          >
            <Eye size={14} strokeWidth={1.6} aria-hidden="true" />
            <span className="dq-canvas-dock__label">{t("tableStudio.topbar.holdCompare")}</span>
          </button>

          <span className="dq-copy-status-wrap">
            <button
              type="button"
              className="dq-canvas-dock__btn"
              title={t("tableStudio.copy.copyShortBtn")}
              onClick={() => void handleCopyRichTable()}
            >
              {copyState === "copied" ? (
                <Check size={14} strokeWidth={1.8} aria-hidden="true" />
              ) : (
                <Copy size={14} strokeWidth={1.6} aria-hidden="true" />
              )}
              <span className="dq-canvas-dock__label">{t("tableStudio.copy.copyShortBtn")}</span>
            </button>
            <span
              role="status"
              className={`dq-copy-live-bubble${
                copyState !== "idle" ? " dq-copy-live-bubble--visible" : ""
              }`}
            >
              {copyMsg}
            </span>
          </span>
        </>
      ) : null}

      <span className="dq-canvas-dock__sep" aria-hidden="true" />

      <button
        type="button"
        className="dq-canvas-dock__btn"
        aria-pressed={isZen}
        title={t("workspace.dock.zenTitle")}
        onClick={toggleZenMode}
      >
        {isZen ? (
          <Minimize2 size={14} strokeWidth={1.6} aria-hidden="true" />
        ) : (
          <Maximize2 size={14} strokeWidth={1.6} aria-hidden="true" />
        )}
        <span className="dq-canvas-dock__label">
          {isZen ? t("workspace.dock.exitZen") : t("workspace.dock.zenMode")}
        </span>
      </button>
    </div>
  );
}
