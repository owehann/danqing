import "./style.css";
import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps";
import { z } from "zod";

interface PaletteItem {
  id?: string;
  palette_id?: string;
  name_en: string;
  name_zh?: string;
  collection: string;
  colors: string[];
  colorblind_safe?: boolean;
  reason?: string;
}

interface StyleItem {
  id: string;
  name_en: string;
  name_zh?: string;
}

interface SwatchItem {
  entity_id: string;
  label: string;
  original_hex: string;
  new_hex: string;
  panels?: string[];
}

interface PreviewData {
  file_path: string;
  filename: string;
  kind: string;
  palette_id: string;
  palette_name: string;
  aesthetic_style?: string | null;
  panels: string[];
  continuous_scale_count: number;
  protected_raw_image_count: number;
  diagnostics: {
    colorblind_deutan_safe: boolean;
    min_de2000_deutan: number;
    orig_min_de2000_deutan?: number;
  };
  swatches: SwatchItem[];
  original_preview_uri: string;
  recolored_preview_uri: string;
  snippets: {
    r_ggplot: string;
    py_matplotlib: string;
  };
}

const state = {
  filePath: "",
  paletteId: "cns_harmony_lineage",
  aestheticStyle: "",
  vibrancy: "standard",
  crossPanelRule: "same_name",
  previewMode: "split" as "split" | "after" | "before",
  snippetLang: "r" as "r" | "py",
  preview: null as PreviewData | null,
  matchResults: [] as PaletteItem[],
  palettes: [] as PaletteItem[],
  styles: [] as StyleItem[],
  canMessage: false,
  canOpenLinks: false,
  lastExportPath: "",
};

// DOM references
const elStatus = document.getElementById("status-pill") as HTMLSpanElement;
const elBtnWebStudio = document.getElementById("btn-web-studio") as HTMLButtonElement;
const elFilePath = document.getElementById("input-file-path") as HTMLInputElement;
const elBtnLoad = document.getElementById("btn-load-figure") as HTMLButtonElement;
const elMetaBar = document.getElementById("figure-meta-bar") as HTMLDivElement;
const elPreviewStage = document.getElementById("preview-stage") as HTMLDivElement;
const elActiveLabel = document.getElementById("active-palette-label") as HTMLDivElement;
const elSwatchStrip = document.getElementById("swatch-strip") as HTMLDivElement;
const elBrief = document.getElementById("input-brief") as HTMLInputElement;
const elBtnMatch = document.getElementById("btn-run-match") as HTMLButtonElement;
const elMatchNote = document.getElementById("match-engine-note") as HTMLDivElement;
const elMatchResults = document.getElementById("match-results") as HTMLDivElement;
const elPaletteQuery = document.getElementById("input-palette-query") as HTMLInputElement;
const elCollection = document.getElementById("select-collection") as HTMLSelectElement;
const elCbOnly = document.getElementById("check-cb-only") as HTMLInputElement;
const elPaletteList = document.getElementById("palette-list") as HTMLDivElement;
const elStyle = document.getElementById("select-style") as HTMLSelectElement;
const elVibrancy = document.getElementById("select-vibrancy") as HTMLSelectElement;
const elRule = document.getElementById("select-rule") as HTMLSelectElement;
const elOutputPath = document.getElementById("input-output-path") as HTMLInputElement;
const elBtnExport = document.getElementById("btn-export") as HTMLButtonElement;
const elExportStatus = document.getElementById("export-status") as HTMLDivElement;
const elSnippetBox = document.getElementById("snippet-box") as HTMLDivElement;
const elSnippetCode = document.getElementById("snippet-code") as HTMLPreElement;
const elBtnCopySnippet = document.getElementById("btn-copy-snippet") as HTMLButtonElement;

const app = new App({ name: "Danqing Studio", version: "0.9.0" }, {});

let previewSeq = 0;

function setStatus(text: string, tone: "neutral" | "ok" | "warn" = "neutral"): void {
  elStatus.textContent = text;
  elStatus.className = `dq-pill ${
    tone === "ok" ? "dq-pill-ok" : tone === "warn" ? "dq-pill-warn" : ""
  }`;
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function suggestOutputPath(inputPath: string, paletteId: string): string {
  if (!inputPath) return "";
  const dot = inputPath.lastIndexOf(".");
  const safeTag = paletteId.replace(/[^a-zA-Z0-9_-]+/g, "_") || "recolored";
  if (dot > 0) {
    return `${inputPath.slice(0, dot)}_${safeTag}${inputPath.slice(dot)}`;
  }
  return `${inputPath}_${safeTag}.pdf`;
}

function parseToolPayload(result: unknown): Record<string, unknown> | null {
  if (!result || typeof result !== "object") return null;
  const r = result as Record<string, unknown>;
  if (r.structuredContent && typeof r.structuredContent === "object") {
    return r.structuredContent as Record<string, unknown>;
  }
  if (Array.isArray(r.content)) {
    for (const block of r.content) {
      if (block && typeof block === "object" && (block as Record<string, unknown>).type === "text") {
        const txt = String((block as Record<string, unknown>).text || "");
        try {
          const parsed = JSON.parse(txt);
          if (parsed && typeof parsed === "object") return parsed as Record<string, unknown>;
        } catch {
          return null;
        }
      }
    }
  }
  return null;
}

async function callServer(name: string, args: Record<string, unknown>): Promise<Record<string, unknown>> {
  const res = await app.callServerTool({ name, arguments: args });
  if (res.isError) {
    const first = Array.isArray(res.content) ? res.content[0] : null;
    const msg =
      first && typeof first === "object" && "text" in first
        ? String((first as { text?: string }).text || "Tool error")
        : "Tool error";
    throw new Error(msg);
  }
  const payload = parseToolPayload(res);
  if (!payload) {
    throw new Error(`Empty response from ${name}`);
  }
  return payload;
}

function renderPreviewStage(): void {
  const p = state.preview;
  elActiveLabel.textContent = state.aestheticStyle
    ? `${state.paletteId} + ${state.aestheticStyle}`
    : state.paletteId;

  if (!p) {
    elPreviewStage.className = "dq-preview-stage is-empty";
    elPreviewStage.innerHTML = `
      <div class="dq-empty-state">
        <div class="dq-empty-title">No figure loaded yet</div>
        <div class="dq-empty-desc">
          Enter a local <code>.pdf</code> or <code>.svg</code> path above, or ask the agent to inspect or match a figure.
          You can also browse 3,434 verified palettes and run Gemini Manuscript Match below.
        </div>
      </div>`;
    elSwatchStrip.classList.add("dq-hidden");
    elSnippetBox.classList.add("dq-hidden");
    return;
  }

  elPreviewStage.className = "dq-preview-stage";
  const single = state.previewMode !== "split";
  let frames = "";
  if (state.previewMode === "split" || state.previewMode === "before") {
    frames += `
      <div class="dq-preview-frame">
        <div class="dq-frame-caption">Before · Original</div>
        <img src="${p.original_preview_uri}" alt="Original figure" />
      </div>`;
  }
  if (state.previewMode === "split" || state.previewMode === "after") {
    frames += `
      <div class="dq-preview-frame">
        <div class="dq-frame-caption">After · ${escapeHtml(p.palette_name || p.palette_id)}</div>
        <img src="${p.recolored_preview_uri}" alt="Recolored figure" />
      </div>`;
  }
  elPreviewStage.innerHTML = `<div class="dq-preview-grid ${single ? "is-single" : ""}">${frames}</div>`;

  // Diagnostic pills
  elMetaBar.classList.remove("dq-hidden");
  const cbSafe = p.diagnostics.colorblind_deutan_safe;
  elMetaBar.innerHTML = `
    <span class="dq-pill">${escapeHtml(p.filename)} (${escapeHtml(p.kind.toUpperCase())})</span>
    <span class="dq-pill">${p.panels.length} panels · ${p.swatches.length} groups</span>
    <span class="dq-pill dq-pill-ok">Evidence Shield: ${p.protected_raw_image_count} raw images protected</span>
    <span class="dq-pill ${cbSafe ? "dq-pill-ok" : "dq-pill-warn"}">Deutan ΔE2000: ${p.diagnostics.min_de2000_deutan}</span>
  `;

  // Swatch strip
  if (p.swatches.length > 0) {
    elSwatchStrip.classList.remove("dq-hidden");
    elSwatchStrip.innerHTML = p.swatches
      .slice(0, 14)
      .map(
        (sw) => `
        <span class="dq-swatch-item" title="${escapeHtml(sw.label)}: ${sw.original_hex} → ${sw.new_hex}">
          <span class="dq-dot" style="background:${escapeHtml(sw.original_hex)}"></span>
          <span>→</span>
          <span class="dq-dot" style="background:${escapeHtml(sw.new_hex)}"></span>
          <span>${escapeHtml(sw.label.slice(0, 22))}</span>
        </span>`
      )
      .join("");
  } else {
    elSwatchStrip.classList.add("dq-hidden");
  }

  // Code snippets
  elSnippetBox.classList.remove("dq-hidden");
  elSnippetCode.textContent =
    state.snippetLang === "r" ? p.snippets.r_ggplot : p.snippets.py_matplotlib;
}

function renderPaletteCards(container: HTMLElement, items: PaletteItem[]): void {
  if (!items.length) {
    container.innerHTML = `<div class="dq-hint">No matching palettes found.</div>`;
    return;
  }
  container.innerHTML = items
    .map((item) => {
      const pid = item.palette_id || item.id || "";
      const selected = pid === state.paletteId ? "is-selected" : "";
      const bars = (item.colors || [])
        .slice(0, 8)
        .map((c) => `<span style="background:${escapeHtml(c)}"></span>`)
        .join("");
      const cbBadge = item.colorblind_safe
        ? `<span class="dq-pill dq-pill-ok">CB-Safe</span>`
        : "";
      const reason = item.reason
        ? `<div class="dq-pal-reason">${escapeHtml(item.reason)}</div>`
        : `<div class="dq-pal-reason">${escapeHtml(item.collection)} · ${escapeHtml(pid)}</div>`;
      return `
        <button class="dq-pal-card ${selected}" data-select-palette="${escapeHtml(pid)}" type="button">
          <div class="dq-pal-head">
            <span class="dq-pal-name">${escapeHtml(item.name_en || pid)}</span>
            ${cbBadge}
          </div>
          <div class="dq-pal-bars">${bars}</div>
          ${reason}
        </button>`;
    })
    .join("");

  container.querySelectorAll<HTMLButtonElement>("[data-select-palette]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pid = btn.dataset.selectPalette || "";
      if (!pid) return;
      state.paletteId = pid;
      if (state.filePath) {
        elOutputPath.value = suggestOutputPath(state.filePath, pid);
      }
      renderPaletteCards(elMatchResults, state.matchResults);
      renderPaletteCards(elPaletteList, state.palettes);
      void refreshPreview();
    });
  });
}

function populateStyles(styles: StyleItem[]): void {
  state.styles = styles;
  const current = state.aestheticStyle;
  elStyle.innerHTML =
    `<option value="">None (Palette Native)</option>` +
    styles
      .map(
        (s) =>
          `<option value="${escapeHtml(s.id)}">${escapeHtml(s.name_en)}${
            s.name_zh ? ` · ${escapeHtml(s.name_zh)}` : ""
          }</option>`
      )
      .join("");
  elStyle.value = current;
}

async function refreshPreview(): Promise<void> {
  if (!state.filePath) {
    renderPreviewStage();
    return;
  }
  const seq = ++previewSeq;
  setStatus("Rendering…");
  try {
    const data = await callServer("danqing_app_preview", {
      file_path: state.filePath,
      palette_id: state.paletteId,
      aesthetic_style: state.aestheticStyle || undefined,
      vibrancy: state.vibrancy,
      cross_panel_rule: state.crossPanelRule,
      page_index: 0,
    });
    if (seq !== previewSeq) return;
    state.preview = data as unknown as PreviewData;
    if (!elOutputPath.value.trim()) {
      elOutputPath.value = suggestOutputPath(state.filePath, state.paletteId);
    }
    renderPreviewStage();
    setStatus("Synced", "ok");
  } catch (err) {
    if (seq !== previewSeq) return;
    setStatus(err instanceof Error ? err.message : "Preview failed", "warn");
  }
}

async function runManuscriptMatch(preset?: string): Promise<void> {
  setStatus("Matching…");
  elBtnMatch.disabled = true;
  try {
    const args: Record<string, unknown> = {
      brief: elBrief.value.trim(),
      required_colors: state.preview ? Math.max(1, state.preview.swatches.length) : 4,
    };
    if (preset) args.preset = preset;
    if (state.filePath) args.file_path = state.filePath;
    const res = await callServer("danqing_match_manuscript_palettes", args);
    const recs = Array.isArray(res.recommendations) ? (res.recommendations as PaletteItem[]) : [];
    state.matchResults = recs;
    elMatchNote.classList.remove("dq-hidden");
    elMatchNote.textContent = `Engine: ${String(res.engine || "OKLCH perceptual ranker")} · Top ${recs.length} matches`;
    renderPaletteCards(elMatchResults, recs);
    if (recs.length > 0 && recs[0].palette_id && state.filePath) {
      state.paletteId = recs[0].palette_id;
      elOutputPath.value = suggestOutputPath(state.filePath, state.paletteId);
      renderPaletteCards(elMatchResults, recs);
      await refreshPreview();
    } else {
      setStatus("Matched", "ok");
    }
  } catch (err) {
    setStatus(err instanceof Error ? err.message : "Match failed", "warn");
  } finally {
    elBtnMatch.disabled = false;
  }
}

async function searchPalettes(): Promise<void> {
  setStatus("Searching…");
  try {
    const args: Record<string, unknown> = {
      query: elPaletteQuery.value.trim(),
      colorblind_safe_only: elCbOnly.checked,
      limit: 24,
    };
    if (elCollection.value) args.collection = elCollection.value;
    const res = await callServer("danqing_list_palettes", args);
    state.palettes = Array.isArray(res.palettes) ? (res.palettes as PaletteItem[]) : [];
    renderPaletteCards(elPaletteList, state.palettes);
    setStatus(`${state.palettes.length} palettes`, "ok");
  } catch (err) {
    setStatus(err instanceof Error ? err.message : "Search failed", "warn");
  }
}

async function exportFigure(): Promise<void> {
  if (!state.filePath) {
    setStatus("Load a figure first", "warn");
    return;
  }
  const outPath = elOutputPath.value.trim() || suggestOutputPath(state.filePath, state.paletteId);
  elOutputPath.value = outPath;
  elBtnExport.disabled = true;
  setStatus("Exporting…");
  try {
    const res = await callServer("danqing_app_export", {
      input_path: state.filePath,
      output_path: outPath,
      palette_id: state.paletteId,
      aesthetic_style: state.aestheticStyle || undefined,
      vibrancy: state.vibrancy,
      cross_panel_rule: state.crossPanelRule,
      write_code_snippets: true,
    });
    const audit = (res.integrity_audit || {}) as Record<string, boolean>;
    const saved = String(res.output_path || outPath);
    state.lastExportPath = saved;
    elExportStatus.classList.remove("dq-hidden");
    elExportStatus.innerHTML = `
      <div><strong>Exported:</strong> <code>${escapeHtml(saved)}</code></div>
      <div>Gate G6 Geometry/Text Identical: <strong>${audit.geometry_and_text_identical ? "PASS" : "CHECK"}</strong> · Gate G0 Raw Images Bit-Identical: <strong>${audit.raw_experimental_images_identical ? "PASS" : "CHECK"}</strong></div>
      <div class="dq-export-actions">
        <button id="btn-open-output" class="dq-btn dq-btn-ghost" type="button">Open in Side Pane</button>
        ${
          state.canMessage
            ? `<button id="btn-send-chat" class="dq-btn dq-btn-ghost" type="button">Report to Chat</button>`
            : ""
        }
      </div>
    `;
    document.getElementById("btn-open-output")?.addEventListener("click", () => {
      void openInAuxPane(saved);
    });
    document.getElementById("btn-send-chat")?.addEventListener("click", () => {
      void app.sendMessage({
        role: "user",
        content: [
          {
            type: "text",
            text: `I exported the recolored figure with Danqing (${state.paletteId}${
              state.aestheticStyle ? ` + ${state.aestheticStyle}` : ""
            }) to ${saved}.`,
          },
        ],
      });
    });
    setStatus("Exported", "ok");
  } catch (err) {
    setStatus(err instanceof Error ? err.message : "Export failed", "warn");
  } finally {
    elBtnExport.disabled = false;
  }
}

async function openInAuxPane(filePath: string): Promise<void> {
  const uri = filePath.startsWith("file://") ? filePath : `file://${encodeURI(filePath)}`;
  try {
    await app.request(
      {
        method: "com.google.antigravity/toggle-aux-pane",
        params: { tabType: "fileView", uri },
      } as unknown as Parameters<typeof app.request>[0],
      z.object({ isError: z.boolean().optional() }).passthrough()
    );
  } catch {
    setStatus("Open in side pane unavailable on this view", "neutral");
  }
}

function hydrateFromToolResult(payload: Record<string, unknown>): void {
  if (Array.isArray(payload.styles) && payload.styles.length > 0) {
    populateStyles(payload.styles as StyleItem[]);
  }
  if (Array.isArray(payload.featured_palettes) && payload.featured_palettes.length > 0) {
    state.palettes = payload.featured_palettes as PaletteItem[];
    renderPaletteCards(elPaletteList, state.palettes);
  }
  if (Array.isArray(payload.recommendations) && payload.recommendations.length > 0) {
    state.matchResults = payload.recommendations as PaletteItem[];
    elMatchNote.classList.remove("dq-hidden");
    elMatchNote.textContent = `Engine: ${String(payload.engine || "OKLCH")} · Top ${state.matchResults.length} matches`;
    renderPaletteCards(elMatchResults, state.matchResults);
  }
  if (typeof payload.palette_id === "string" && payload.palette_id) {
    state.paletteId = payload.palette_id;
  }
  if (typeof payload.aesthetic_style === "string") {
    state.aestheticStyle = payload.aesthetic_style;
    elStyle.value = state.aestheticStyle;
  }
  if (typeof payload.brief === "string" && payload.brief) {
    elBrief.value = payload.brief;
  }
  const fp = typeof payload.file_path === "string" ? payload.file_path : "";
  if (fp) {
    state.filePath = fp;
    elFilePath.value = fp;
    elOutputPath.value = suggestOutputPath(fp, state.paletteId);
    void refreshPreview();
  } else {
    renderPreviewStage();
  }
}

// Wire UI events
elBtnLoad.addEventListener("click", () => {
  const fp = elFilePath.value.trim();
  if (!fp) return;
  state.filePath = fp;
  elOutputPath.value = suggestOutputPath(fp, state.paletteId);
  void refreshPreview();
});

elFilePath.addEventListener("keydown", (e) => {
  if (e.key === "Enter") elBtnLoad.click();
});

document.querySelectorAll<HTMLButtonElement>("[data-preview-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.previewMode as "split" | "after" | "before";
    state.previewMode = mode;
    document
      .querySelectorAll<HTMLButtonElement>("[data-preview-mode]")
      .forEach((b) => b.classList.toggle("is-active", b === btn));
    renderPreviewStage();
  });
});

document.querySelectorAll<HTMLButtonElement>("[data-tab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab || "match";
    document
      .querySelectorAll<HTMLButtonElement>("[data-tab]")
      .forEach((b) => b.classList.toggle("is-active", b === btn));
    document.querySelectorAll<HTMLElement>(".dq-panel").forEach((p) => {
      p.classList.toggle("is-active", p.id === `panel-${tab}`);
    });
    if (tab === "palettes" && state.palettes.length === 0) {
      void searchPalettes();
    }
  });
});

document.querySelectorAll<HTMLButtonElement>("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    void runManuscriptMatch(btn.dataset.preset);
  });
});

elBtnMatch.addEventListener("click", () => void runManuscriptMatch());
elBrief.addEventListener("keydown", (e) => {
  if (e.key === "Enter") void runManuscriptMatch();
});

let searchTimer: number | undefined;
const triggerSearch = () => {
  window.clearTimeout(searchTimer);
  searchTimer = window.setTimeout(() => void searchPalettes(), 180);
};
elPaletteQuery.addEventListener("input", triggerSearch);
elCollection.addEventListener("change", () => void searchPalettes());
elCbOnly.addEventListener("change", () => void searchPalettes());

elStyle.addEventListener("change", () => {
  state.aestheticStyle = elStyle.value;
  void refreshPreview();
});
elVibrancy.addEventListener("change", () => {
  state.vibrancy = elVibrancy.value;
  void refreshPreview();
});
elRule.addEventListener("change", () => {
  state.crossPanelRule = elRule.value;
  void refreshPreview();
});
elBtnExport.addEventListener("click", () => void exportFigure());

document.querySelectorAll<HTMLButtonElement>("[data-snippet-lang]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.snippetLang = (btn.dataset.snippetLang as "r" | "py") || "r";
    document
      .querySelectorAll<HTMLButtonElement>("[data-snippet-lang]")
      .forEach((b) => b.classList.toggle("is-active", b === btn));
    if (state.preview) {
      elSnippetCode.textContent =
        state.snippetLang === "r"
          ? state.preview.snippets.r_ggplot
          : state.preview.snippets.py_matplotlib;
    }
  });
});

elBtnCopySnippet.addEventListener("click", async () => {
  const txt = elSnippetCode.textContent || "";
  if (!txt) return;
  try {
    await navigator.clipboard.writeText(txt);
    setStatus("Copied code", "ok");
  } catch {
    setStatus("Select & copy code", "neutral");
  }
});

elBtnWebStudio.addEventListener("click", () => {
  if (state.canOpenLinks) {
    void app.openLink({ url: "https://danqing.onrender.com" });
  }
});

// Register MCP App handlers BEFORE connect() so no initial notification is missed.
app.ontoolinput = ({ arguments: args }) => {
  setStatus("Loading…");
  if (args && typeof args === "object") {
    const a = args as Record<string, unknown>;
    const fp = typeof a.file_path === "string" ? a.file_path : typeof a.input_path === "string" ? a.input_path : "";
    if (fp) {
      state.filePath = fp;
      elFilePath.value = fp;
    }
  }
};

app.ontoolresult = (result) => {
  const payload = parseToolPayload(result);
  if (payload) {
    hydrateFromToolResult(payload);
  }
  setStatus("Ready", "ok");
};

app.ontoolcancelled = () => {
  setStatus("Cancelled", "warn");
};

app.onhostcontextchanged = (ctx) => {
  if (ctx.theme) applyDocumentTheme(ctx.theme);
  if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
};

async function boot(): Promise<void> {
  await app.connect();
  const ctx = app.getHostContext();
  if (ctx?.theme) applyDocumentTheme(ctx.theme);
  if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);

  const caps = app.getHostCapabilities() as Record<string, unknown> | undefined;
  state.canMessage = Boolean(caps?.message);
  state.canOpenLinks = Boolean(caps?.openLinks);
  elBtnWebStudio.classList.toggle("dq-hidden", !state.canOpenLinks);

  // Pre-populate styles & palettes when opened directly without initial payload
  if (state.styles.length === 0) {
    try {
      const st = await callServer("danqing_list_styles", {});
      if (Array.isArray(st.styles)) populateStyles(st.styles as StyleItem[]);
    } catch {
      // Ignore if host hasn't delivered serverTools yet
    }
  }
}

void boot();
