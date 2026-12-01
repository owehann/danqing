import React from "react";
import { PanelLeftOpen, PanelRightOpen } from "lucide-react";
import { useTranslation } from "react-i18next";
import { useStudioStore } from "../../store";
import { FloatingCanvasDock } from "../FloatingCanvasDock";
import { LayoutCanvas } from "./LayoutCanvas";
import { LayoutElementsPanel } from "./LayoutElementsPanel";
import { LayoutRightSidebar } from "./LayoutRightSidebar";

export default function LayoutWorkspace(): React.ReactElement {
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
      <LayoutCanvas />
      <LayoutElementsPanel />
      <LayoutRightSidebar />

      {!leftIslandOpen ? (
        <button
          type="button"
          className="dq-island-reopen dq-island-reopen--left"
          onClick={() => setLeftIslandOpen(true)}
        >
          <PanelLeftOpen size={14} strokeWidth={1.6} aria-hidden="true" />
          <span>{t("workspace.island.openPanels")}</span>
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
