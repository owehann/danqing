import React from "react";
import { PanelLeftOpen, PanelRightOpen } from "lucide-react";
import { useTranslation } from "react-i18next";
import { useStudioStore } from "../store";
import { ElementsPanel } from "./ElementsPanel";
import { FigureCanvas } from "./FigureCanvas";
import { FloatingCanvasDock } from "./FloatingCanvasDock";
import { RightSidebar } from "./RightSidebar";

export default function FigureWorkspace(): React.ReactElement {
  const { t } = useTranslation();
  const leftIslandOpen = useStudioStore((s) => s.leftIslandOpen);
  const rightIslandOpen = useStudioStore((s) => s.rightIslandOpen);
  const setLeftIslandOpen = useStudioStore((s) => s.setLeftIslandOpen);
  const setRightIslandOpen = useStudioStore((s) => s.setRightIslandOpen);

  return (
    <div
      className={`dq-editor${leftIslandOpen ? " dq-editor--left-open" : ""}${
        rightIslandOpen ? " dq-editor--right-open" : ""
      }`}
    >
      <FigureCanvas />
      <ElementsPanel />
      <RightSidebar />

      {!leftIslandOpen ? (
        <button
          type="button"
          className="dq-island-reopen dq-island-reopen--left"
          onClick={() => setLeftIslandOpen(true)}
        >
          <PanelLeftOpen size={14} strokeWidth={1.6} aria-hidden="true" />
          <span>{t("workspace.island.openElements")}</span>
        </button>
      ) : null}

      {!rightIslandOpen ? (
        <button
          type="button"
          className="dq-island-reopen dq-island-reopen--right"
          onClick={() => setRightIslandOpen(true)}
        >
          <span>{t("workspace.island.openInspector")}</span>
          <PanelRightOpen size={14} strokeWidth={1.6} aria-hidden="true" />
        </button>
      ) : null}

      <FloatingCanvasDock />
    </div>
  );
}
