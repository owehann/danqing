import { create } from "zustand";
import { useTableStudioStore } from "./table/tableStore";
import type {
  CrossPanelRule,
  CvdMode,
  ElementRole,
  FigureState,
  MultipageChoicePayload,
  PaletteItem,
  PresetSummary,
  SessionFigureSummary,
  StyleProfileItem,
  VibrancyMode,
} from "./types";

export type StudioMode = "plot" | "layout" | "figure" | "table";
export type PageMode = "landing" | "processing" | "editor";
export type ActiveDialog =
  | "export"
  | "raster"
  | "multipage"
  | "shortcuts"
  | "error"
  | "manuscript"
  | "psychophysics"
  | null;

interface ErrorModalPayload {
  code: string;
  detail?: string;
  filename?: string;
}

export interface ForensicHighlightPair {
  findingId: string;
  label: string;
  bboxA: [number, number, number, number] | null;
  bboxB: [number, number, number, number] | null;
}

interface StudioStore {
  studioMode: StudioMode;
  pageMode: PageMode;
  palettes: PaletteItem[];
  styles: StyleProfileItem[];
  presets: PresetSummary[];
  openedFigureIds: string[];
  sessionFigures: SessionFigureSummary[];

  processingStage: string;
  processingProgress: number;
  processingFilename: string;
  slowWarning: boolean;

  figure: FigureState | null;
  targetPanels: string[];
  selectedIds: string[];
  selectedPanelId: string | null;
  hoveredEntityId: string | null;
  hoveredPanelLabel: string | null;
  hoveredPaletteId: string | null;
  hoveredStyleId: string | null;
  hoveredSwatch: { entityId: string; hex: string } | null;
  hoveredAlpha: { entityId: string; alpha: number } | null;
  forensicHighlightPair: ForensicHighlightPair | null;

  isComparingOriginal: boolean;
  splitCompareActive: boolean;
  cvdMode: CvdMode;
  palettesDrawerOpen: boolean;

  leftIslandOpen: boolean;
  rightIslandOpen: boolean;
  preZenIslands: { left: boolean; right: boolean } | null;
  figureInspectorTab: "presets" | "refine" | "audit";
  figureZoomPct: number;

  activeDialog: ActiveDialog;
  multipagePayload: MultipageChoicePayload | null;
  errorPayload: ErrorModalPayload | null;
  onboardingDismissed: boolean;

  initCatalog: () => Promise<void>;
  setStudioMode: (mode: StudioMode) => void;
  refreshSessionFigures: () => Promise<void>;
  uploadFile: (file: File, pageIndex?: number) => Promise<void>;
  uploadSvgText: (svgText: string) => Promise<void>;
  selectMultipagePage: (pageIndex: number) => Promise<void>;
  openPreset: (presetId: string) => Promise<void>;
  switchFigure: (figureId: string) => Promise<void>;
  goToLanding: () => void;

  mutateState: (payload: Record<string, unknown>) => Promise<void>;
  setTargetPanels: (panels: string[]) => void;
  toggleTargetPanel: (panelId: string, multi?: boolean) => void;
  applyPalette: (paletteId: string) => Promise<void>;
  resetToOriginal: () => Promise<void>;
  resetTargetPanels: () => Promise<void>;
  setElementRoles: (entityIds: string[], role: ElementRole) => Promise<void>;
  pickElementColor: (entityId: string, hexColor: string) => Promise<void>;
  setElementOpacity: (entityId: string, opacity: number) => Promise<void>;
  toggleElementLock: (entityId: string, locked: boolean) => Promise<void>;
  renameElement: (entityId: string, label: string) => Promise<void>;
  splitSameName: (entityId: string, lang?: string, preferredPanel?: string | null) => Promise<void>;
  isolateElementPanel: (entityId: string, panelId: string) => Promise<void>;
  splitElementLayers: (entityId: string, lang?: string) => Promise<void>;
  resetElement: (entityId: string) => Promise<void>;
  setRule: (rule: CrossPanelRule) => Promise<void>;
  setVibrancy: (vibrancy: VibrancyMode) => Promise<void>;
  setAestheticStyle: (styleId: string | null) => Promise<void>;
  applyReferenceArtwork: (opts: {
    file?: File | null;
    presetArtifact?: string;
    paretoLambda?: number;
  }) => Promise<unknown>;
  setManifoldMode: (enabled: boolean) => Promise<void>;
  setFluorescenceLut: (enabled: boolean) => Promise<void>;
  invertScale: (scaleId: string) => Promise<void>;
  setKeepConsistent: (enabled: boolean) => Promise<void>;
  undo: () => Promise<void>;
  redo: () => Promise<void>;

  selectEntity: (
    entityId: string | null,
    additive?: boolean,
    range?: boolean,
    panelId?: string | null,
  ) => void;
  setHoveredEntity: (entityId: string | null, panelLabel?: string | null) => void;
  setHoveredPalette: (paletteId: string | null) => void;
  setHoveredStyle: (styleId: string | null) => void;
  setHoveredSwatch: (swatch: { entityId: string; hex: string } | null) => void;
  setHoveredAlpha: (item: { entityId: string; alpha: number } | null) => void;
  setForensicHighlightPair: (pair: ForensicHighlightPair | null) => void;
  setComparingOriginal: (comparing: boolean) => void;
  toggleSplitCompare: () => void;
  setCvdMode: (mode: CvdMode) => void;
  setPalettesDrawerOpen: (open: boolean) => void;
  setLeftIslandOpen: (open: boolean) => void;
  setRightIslandOpen: (open: boolean) => void;
  toggleZenMode: () => void;
  setFigureInspectorTab: (tab: "presets" | "refine" | "audit") => void;
  setFigureZoomPct: (pct: number) => void;
  openDialog: (dialog: ActiveDialog) => void;
  closeDialog: () => void;
  dismissOnboarding: () => void;
}

const ONBOARDING_KEY = "danqing_figure_guide_v3_dismissed";

function readOnboardingDismissed(): boolean {
  try {
    return window.localStorage.getItem(ONBOARDING_KEY) === "1";
  } catch {
    return false;
  }
}

let activeEventSource: EventSource | null = null;

function closeActiveEventSource(): void {
  if (activeEventSource) {
    activeEventSource.close();
    activeEventSource = null;
  }
}

export const useStudioStore = create<StudioStore>((set, get) => ({
  studioMode: "layout",
  pageMode: "landing",
  palettes: [],
  styles: [],
  presets: [],
  openedFigureIds: [],
  sessionFigures: [],

  processingStage: "reading_file",
  processingProgress: 10,
  processingFilename: "",
  slowWarning: false,

  figure: null,
  targetPanels: [],
  selectedIds: [],
  selectedPanelId: null,
  hoveredEntityId: null,
  hoveredPanelLabel: null,
  hoveredPaletteId: null,
  hoveredStyleId: null,
  hoveredSwatch: null,
  hoveredAlpha: null,
  forensicHighlightPair: null,

  isComparingOriginal: false,
  splitCompareActive: false,
  cvdMode: "normal",
  palettesDrawerOpen: false,

  leftIslandOpen: true,
  rightIslandOpen: true,
  preZenIslands: null,
  figureInspectorTab: "presets",
  figureZoomPct: 100,

  activeDialog: null,
  multipagePayload: null,
  errorPayload: null,
  onboardingDismissed: readOnboardingDismissed(),

  initCatalog: async () => {
    const res = await fetch("/api/v2/palettes");
    if (!res.ok) return;
    const data = await res.json();
    set({
      palettes: data.palettes || [],
      styles: data.styles || [],
      presets: data.presets || [],
    });
  },

  setStudioMode: (mode: StudioMode) => {
    set({ studioMode: mode });
  },

  refreshSessionFigures: async () => {
    const res = await fetch("/api/v2/figures");
    if (!res.ok) return;
    const data = await res.json();
    const opened = new Set(get().openedFigureIds);
    const all: SessionFigureSummary[] = data.figures || [];
    set({
      sessionFigures: all.filter((f) => !f.is_preset || opened.has(f.figure_id)),
    });
  },

  uploadFile: async (file: File, pageIndex?: number) => {
    const ext = file.name.includes(".") ? `.${file.name.split(".").pop()!.toLowerCase()}` : "";
    if ([".csv", ".tsv", ".txt", ".xlsx", ".xls", ".parquet"].includes(ext)) {
      if (get().studioMode === "plot") {
        window.dispatchEvent(new CustomEvent("danqing:plot-drop-file", { detail: file }));
        return;
      }
      if (ext === ".parquet") {
        set({ studioMode: "plot" });
        window.setTimeout(() => {
          window.dispatchEvent(new CustomEvent("danqing:plot-drop-file", { detail: file }));
        }, 60);
        return;
      }
      set({ studioMode: "table" });
      await useTableStudioStore.getState().uploadTableFile(file);
      return;
    }
    set({ studioMode: "figure" });
    if ([".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp", ".gif"].includes(ext)) {
      set({ activeDialog: "raster" });
      return;
    }
    const fd = new FormData();
    fd.append("file", file);
    if (pageIndex !== undefined) {
      fd.append("page_index", String(pageIndex));
    }

    const res = await fetch("/api/v2/figures", { method: "POST", body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      if (data.code === "RASTER_NOT_SUPPORTED") {
        set({ activeDialog: "raster" });
        return;
      }
      set({
        activeDialog: "error",
        errorPayload: { code: data.code || "PARSE_FAILED", detail: data.detail, filename: file.name },
      });
      return;
    }
    if (data.code === "MULTI_PAGE_SELECT_REQUIRED") {
      set({
        activeDialog: "multipage",
        multipagePayload: {
          pending_upload_id: data.pending_upload_id,
          filename: data.filename,
          page_count: data.page_count,
          pages: data.pages,
        },
      });
      return;
    }

    await startFigureLoading(data.figure_id, file.name, Boolean(data.slow_warning), set, get);
  },

  uploadSvgText: async (svgText: string) => {
    const fd = new FormData();
    fd.append("svg_text", svgText);
    const res = await fetch("/api/v2/figures", { method: "POST", body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      set({
        activeDialog: "error",
        errorPayload: { code: data.code || "PARSE_FAILED", detail: data.detail },
      });
      return;
    }
    await startFigureLoading(data.figure_id, "pasted_figure.svg", false, set, get);
  },

  selectMultipagePage: async (pageIndex: number) => {
    const mp = get().multipagePayload;
    if (!mp) return;
    set({ activeDialog: null, multipagePayload: null });
    const fd = new FormData();
    fd.append("pending_upload_id", mp.pending_upload_id);
    fd.append("page_index", String(pageIndex));
    const res = await fetch("/api/v2/figures", { method: "POST", body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      set({
        activeDialog: "error",
        errorPayload: { code: data.code || "PARSE_FAILED", detail: data.detail, filename: mp.filename },
      });
      return;
    }
    await startFigureLoading(data.figure_id, mp.filename, Boolean(data.slow_warning), set, get);
  },

  openPreset: async (presetId: string) => {
    const fd = new FormData();
    fd.append("preset_id", presetId);
    const presetMeta = get().presets.find((p) => p.preset_id === presetId);
    const res = await fetch("/api/v2/figures", { method: "POST", body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) return;
    const nextOpened = Array.from(new Set([...get().openedFigureIds, presetId]));
    set({ openedFigureIds: nextOpened });
    if (data.status === "ready") {
      await get().switchFigure(presetId);
    } else {
      await startFigureLoading(presetId, presetMeta?.filename || presetId, Boolean(data.slow_warning), set, get);
    }
  },

  switchFigure: async (figureId: string) => {
    closeActiveEventSource();
    let res = await fetch(`/api/v2/figures/${figureId}`);
    let data = await res.json().catch(() => ({}));
    let attempts = 0;
    while (res.ok && data.status === "processing" && attempts < 80) {
      set({
        pageMode: "processing",
        processingStage: typeof data.stage === "string" ? data.stage : "detecting_colors",
        processingProgress: typeof data.progress === "number" ? data.progress : 55,
      });
      await new Promise<void>((r) => window.setTimeout(r, 250));
      res = await fetch(`/api/v2/figures/${figureId}`);
      data = await res.json().catch(() => ({}));
      attempts += 1;
    }
    if (!res.ok || data.status === "error" || data.status !== "ready" || !Array.isArray(data.categorical_lut)) {
      set({
        pageMode: get().figure ? "editor" : "landing",
        activeDialog: "error",
        errorPayload: { code: data.code || "PARSE_FAILED", detail: data.detail },
      });
      return;
    }
    const nextOpened = Array.from(new Set([...get().openedFigureIds, figureId]));
    set({
      figure: data as FigureState,
      pageMode: "editor",
      targetPanels: [],
      selectedIds: [],
      hoveredEntityId: null,
      hoveredPaletteId: null,
      hoveredStyleId: null,
      hoveredSwatch: null,
      forensicHighlightPair: null,
      openedFigureIds: nextOpened,
      slowWarning: Boolean(data.slow_warning),
    });
    await get().refreshSessionFigures();
  },

  goToLanding: () => {
    closeActiveEventSource();
    set({
      studioMode: "figure",
      pageMode: "landing",
      targetPanels: [],
      selectedIds: [],
      hoveredEntityId: null,
      hoveredPaletteId: null,
      hoveredStyleId: null,
      hoveredSwatch: null,
      forensicHighlightPair: null,
    });
  },

  mutateState: async (payload: Record<string, unknown>) => {
    const fig = get().figure;
    if (!fig) return;
    const res = await fetch(`/api/v2/figures/${fig.figure_id}/state`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) return;
    const diff = await res.json();

    set((state) => {
      if (!state.figure || state.figure.figure_id !== fig.figure_id) return state;
      const updatedElements = diff.structure_changed
        ? diff.elements
        : state.figure.elements.map((el) => {
            const meta = diff.entity_meta?.[el.entity_id];
            return {
              ...el,
              current_hex: diff.entity_colors?.[el.entity_id] ?? el.current_hex,
              alpha: meta?.alpha ?? el.alpha,
              custom_alpha: meta?.custom_alpha !== undefined ? meta.custom_alpha : el.custom_alpha,
              label: meta?.label ?? el.label,
              role: meta?.role ?? el.role,
              locked: meta?.locked ?? el.locked,
              unlinked: meta?.unlinked ?? el.unlinked,
              panels: meta?.panels ?? el.panels,
              inspector_swatches: diff.inspector_swatches?.[el.entity_id] ?? el.inspector_swatches,
            };
          });

      const updatedLut = diff.structure_changed
        ? diff.categorical_lut
        : (state.figure.categorical_lut ?? []).map((entry) => ({
            ...entry,
            current_hex: diff.group_colors?.[entry.group_id] ?? entry.current_hex,
          }));

      const nextSelectedIds =
        typeof diff.selected_entity_id === "string" && diff.selected_entity_id
          ? [diff.selected_entity_id]
          : payload.action === "split_layers" &&
              Array.isArray(diff.split_entity_ids) &&
              diff.split_entity_ids.length > 0
            ? [String(diff.split_entity_ids[0])]
            : state.selectedIds.filter((sid) =>
                (updatedElements as Array<{ entity_id: string }>).some((e) => e.entity_id === sid),
              );

      return {
        selectedIds: nextSelectedIds,
        hoveredPaletteId: null,
        hoveredStyleId: null,
        hoveredSwatch: null,
        hoveredAlpha: null,
        figure: {
          ...state.figure,
          revision: diff.revision,
          render_url: diff.render_url,
          palette_id: diff.palette_id,
          active_palette_fallback: diff.active_palette_fallback,
          is_original_mode: diff.is_original_mode,
          panel_palettes: diff.panel_palettes ?? state.figure.panel_palettes ?? {},
          rule: diff.rule,
          vibrancy: diff.vibrancy,
          aesthetic_style: diff.aesthetic_style ?? null,
          manifold_5axis_mode: diff.manifold_5axis_mode ?? state.figure.manifold_5axis_mode ?? false,
          allow_fluorescence_lut: diff.allow_fluorescence_lut ?? state.figure.allow_fluorescence_lut ?? false,
          keep_consistent: diff.keep_consistent,
          can_undo: diff.can_undo,
          can_redo: diff.can_redo,
          elements: updatedElements,
          categorical_lut: updatedLut,
          continuous_scales: diff.continuous_scales ?? state.figure.continuous_scales,
          diagnostics: diff.diagnostics ?? state.figure.diagnostics,
        },
      };
    });
  },

  setTargetPanels: (panels: string[]) => {
    set({ targetPanels: panels, hoveredPaletteId: null });
  },
  toggleTargetPanel: (panelId: string, multi = false) => {
    const fig = get().figure;
    const allCount = fig?.panels.length ?? 0;
    const prev = get().targetPanels;
    if (!multi) {
      if (prev.length === 1 && prev[0] === panelId) {
        set({ targetPanels: [], hoveredPaletteId: null });
      } else {
        set({ targetPanels: [panelId], hoveredPaletteId: null });
      }
      return;
    }
    const next = prev.includes(panelId)
      ? prev.filter((id) => id !== panelId)
      : [...prev, panelId];
    if (allCount > 0 && next.length >= allCount) {
      set({ targetPanels: [], hoveredPaletteId: null });
    } else {
      set({ targetPanels: next, hoveredPaletteId: null });
    }
  },
  applyPalette: async (paletteId: string) => {
    const tp = get().targetPanels;
    await get().mutateState({
      action: "set_palette",
      palette_id: paletteId,
      ...(tp.length > 0 ? { target_panels: tp } : {}),
    });
  },
  resetToOriginal: async () => {
    await get().mutateState({ action: "reset_to_original" });
  },
  resetTargetPanels: async () => {
    const tp = get().targetPanels;
    if (tp.length === 0) {
      await get().mutateState({ action: "reset_to_original" });
      return;
    }
    await get().mutateState({ action: "reset_panel", target_panels: tp });
  },
  setElementRoles: async (entityIds: string[], role: ElementRole) => {
    const tp = get().targetPanels;
    await get().mutateState({
      action: "set_roles",
      entity_ids: entityIds,
      role,
      ...(tp.length > 0 ? { target_panels: tp } : {}),
    });
  },
  pickElementColor: async (entityId: string, hexColor: string) => {
    const tp = get().targetPanels;
    await get().mutateState({
      action: "pick_color",
      entity_id: entityId,
      hex_color: hexColor,
      ...(tp.length > 0 ? { target_panels: tp } : {}),
    });
  },
  setElementOpacity: async (entityId: string, opacity: number) => {
    const tp = get().targetPanels;
    await get().mutateState({
      action: "set_opacity",
      entity_id: entityId,
      opacity,
      ...(tp.length > 0 ? { target_panels: tp } : {}),
    });
  },
  toggleElementLock: async (entityId: string, locked: boolean) => {
    await get().mutateState({ action: "set_lock", entity_id: entityId, locked });
  },
  renameElement: async (entityId: string, label: string) => {
    await get().mutateState({ action: "rename_element", entity_id: entityId, label });
  },
  splitSameName: async (entityId: string, lang?: string, preferredPanel?: string | null) => {
    await get().mutateState({
      action: "split_same_name",
      entity_id: entityId,
      ...(lang ? { lang } : {}),
      ...(preferredPanel ? { preferred_panel: preferredPanel } : {}),
    });
  },
  isolateElementPanel: async (entityId: string, panelId: string) => {
    await get().mutateState({
      action: "isolate_panel",
      entity_id: entityId,
      target_panels: [panelId],
    });
  },
  splitElementLayers: async (entityId: string, lang?: string) => {
    const tp = get().targetPanels;
    await get().mutateState({
      action: "split_layers",
      entity_id: entityId,
      ...(lang ? { lang } : {}),
      ...(tp.length > 0 ? { target_panels: tp } : {}),
    });
  },
  resetElement: async (entityId: string) => {
    await get().mutateState({ action: "reset_element", entity_id: entityId });
  },
  setRule: async (rule: CrossPanelRule) => {
    await get().mutateState({ action: "set_rule", rule });
  },
  setVibrancy: async (vibrancy: VibrancyMode) => {
    await get().mutateState({ action: "set_vibrancy", vibrancy });
  },
  setAestheticStyle: async (styleId: string | null) => {
    await get().mutateState({ action: "set_aesthetic_style", aesthetic_style: styleId });
  },
  applyReferenceArtwork: async ({
    file = null,
    presetArtifact = "",
    paretoLambda = 0.72,
  }) => {
    const fig = get().figure;
    const fd = new FormData();
    if (file) fd.append("file", file);
    if (presetArtifact) fd.append("preset_artifact", presetArtifact);
    if (fig) fd.append("figure_id", fig.figure_id);
    fd.append("pareto_lambda", String(paretoLambda));
    fd.append("apply_now", "true");
    const res = await fetch("/api/v2/aesthetics/extract-reference", {
      method: "POST",
      body: fd,
    });
    if (!res.ok) return null;
    const data = await res.json();
    set((state) => {
      const nextStyles = state.styles.some((s) => s.id === data.style_profile?.id)
        ? state.styles
        : data.style_profile
          ? [...state.styles, data.style_profile]
          : state.styles;
      return {
        styles: nextStyles,
        ...(data.figure ? { figure: data.figure } : {}),
      };
    });
    return data;
  },
  setManifoldMode: async (enabled: boolean) => {
    await get().mutateState({ action: "set_manifold_mode", manifold_5axis_mode: enabled });
  },
  setFluorescenceLut: async (enabled: boolean) => {
    await get().mutateState({ action: "set_fluorescence_lut", allow_fluorescence_lut: enabled });
  },
  invertScale: async (scaleId: string) => {
    await get().mutateState({ action: "invert_scale", scale_id: scaleId });
  },
  setKeepConsistent: async (enabled: boolean) => {
    await get().mutateState({ action: "set_keep_consistent", keep_consistent: enabled });
  },
  undo: async () => {
    if (!get().figure?.can_undo) return;
    await get().mutateState({ action: "undo" });
  },
  redo: async () => {
    if (!get().figure?.can_redo) return;
    await get().mutateState({ action: "redo" });
  },

  selectEntity: (entityId: string | null, additive = false, range = false, panelId = null) => {
    if (!entityId) {
      set({ selectedIds: [], selectedPanelId: null, figureInspectorTab: "presets" });
      return;
    }
    const fig = get().figure;
    const prev = get().selectedIds;
    if (range && fig && prev.length > 0) {
      const order = fig.elements.map((e) => e.entity_id);
      const a = order.indexOf(prev[prev.length - 1]);
      const b = order.indexOf(entityId);
      if (a >= 0 && b >= 0) {
        const [lo, hi] = a < b ? [a, b] : [b, a];
        const slice = order.slice(lo, hi + 1);
        set({
          selectedIds: Array.from(new Set([...prev, ...slice])),
          selectedPanelId: null,
          figureInspectorTab: "refine",
          rightIslandOpen: true,
        });
        return;
      }
    }
    if (additive) {
      if (prev.includes(entityId)) {
        const next = prev.filter((id) => id !== entityId);
        set({
          selectedIds: next,
          selectedPanelId: null,
          figureInspectorTab: next.length > 0 ? "refine" : "presets",
        });
      } else {
        set({
          selectedIds: [...prev, entityId],
          selectedPanelId: null,
          figureInspectorTab: "refine",
          rightIslandOpen: true,
        });
      }
      return;
    }
    set({
      selectedIds: [entityId],
      selectedPanelId: panelId ?? null,
      figureInspectorTab: "refine",
      rightIslandOpen: true,
    });
  },

  setHoveredEntity: (entityId: string | null, panelLabel: string | null = null) => {
    set({ hoveredEntityId: entityId, hoveredPanelLabel: panelLabel });
  },
  setHoveredPalette: (paletteId: string | null) => {
    set({ hoveredPaletteId: paletteId });
  },
  setHoveredStyle: (styleId: string | null) => {
    set({ hoveredStyleId: styleId });
  },
  setHoveredSwatch: (swatch) => {
    set({ hoveredSwatch: swatch });
  },
  setHoveredAlpha: (item) => {
    set({ hoveredAlpha: item });
  },
  setForensicHighlightPair: (pair) => {
    set({ forensicHighlightPair: pair });
  },
  setComparingOriginal: (comparing: boolean) => {
    set({ isComparingOriginal: comparing });
  },
  toggleSplitCompare: () => {
    set((s) => ({ splitCompareActive: !s.splitCompareActive }));
  },
  setCvdMode: (mode: CvdMode) => {
    set({ cvdMode: mode });
  },
  setPalettesDrawerOpen: (open: boolean) => {
    set({ palettesDrawerOpen: open, rightIslandOpen: open });
  },
  setLeftIslandOpen: (open: boolean) => {
    set({ leftIslandOpen: open, preZenIslands: null });
  },
  setRightIslandOpen: (open: boolean) => {
    set({ rightIslandOpen: open, palettesDrawerOpen: open, preZenIslands: null });
  },
  toggleZenMode: () => {
    const s = get();
    const isCurrentlyZen = !s.leftIslandOpen && !s.rightIslandOpen;
    if (isCurrentlyZen) {
      const restore = s.preZenIslands ?? { left: true, right: true };
      set({
        leftIslandOpen: restore.left || true,
        rightIslandOpen: restore.right || true,
        preZenIslands: null,
      });
    } else {
      set({
        preZenIslands: { left: s.leftIslandOpen, right: s.rightIslandOpen },
        leftIslandOpen: false,
        rightIslandOpen: false,
      });
    }
  },
  setFigureInspectorTab: (tab: "presets" | "refine" | "audit") => {
    set({ figureInspectorTab: tab });
  },
  setFigureZoomPct: (pct: number) => {
    set({ figureZoomPct: pct });
  },
  openDialog: (dialog: ActiveDialog) => {
    set({ activeDialog: dialog });
  },
  closeDialog: () => {
    set({ activeDialog: null });
  },
  dismissOnboarding: () => {
    try {
      window.localStorage.setItem(ONBOARDING_KEY, "1");
    } catch {
      // ignore storage errors
    }
    set({ onboardingDismissed: true });
  },
}));

async function startFigureLoading(
  figureId: string,
  filename: string,
  slowWarning: boolean,
  set: (partial: Partial<StudioStore>) => void,
  get: () => StudioStore,
): Promise<void> {
  closeActiveEventSource();
  set({
    pageMode: "processing",
    processingStage: "reading_file",
    processingProgress: 10,
    processingFilename: filename,
    slowWarning,
  });

  await new Promise<void>((resolve) => {
    const es = new EventSource(`/api/v2/figures/${figureId}/events`);
    activeEventSource = es;

    es.onmessage = async (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.stage === "ready" || msg.stage === "done") {
          closeActiveEventSource();
          await get().switchFigure(figureId);
          resolve();
          return;
        }
        if (msg.stage === "error") {
          closeActiveEventSource();
          set({
            pageMode: get().figure ? "editor" : "landing",
            activeDialog: "error",
            errorPayload: { code: msg.code || "PARSE_FAILED", detail: msg.detail, filename },
          });
          resolve();
          return;
        }
        set({
          processingStage: msg.stage || "detecting_colors",
          processingProgress: typeof msg.progress === "number" ? msg.progress : 45,
        });
      } catch {
        // ignore malformed heartbeat
      }
    };

    es.onerror = async () => {
      closeActiveEventSource();
      await get().switchFigure(figureId);
      resolve();
    };
  });
}
