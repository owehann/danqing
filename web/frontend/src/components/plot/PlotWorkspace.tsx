import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  Download,
  FileSpreadsheet,
  LayoutGrid,
  Maximize2,
  Minimize2,
  Palette,
  Play,
  Upload,
  X,
} from "lucide-react";
import { useTranslation } from "react-i18next";
import { useLayoutStudioStore } from "../../layout/layoutStore";
import { useStudioStore } from "../../store";

interface RecipeCatalogItem {
  recipe_id: string;
  title: string;
  tier: string;
  category: string;
  replaces: string[];
  triggers: string[];
  required_columns: string[];
  optional_columns: string[];
  supported_modes: string[];
  default_aspect: Record<string, string>;
  verified: boolean;
}

interface RecipeRecommendation {
  recipe_id: string;
  score: number;
  coverage: number;
  matched_required: string[];
  missing_required: string[];
}

interface InspectedData {
  filename: string;
  columns: string[];
  row_count: number;
  preview_rows: string[][];
  recommendations: RecipeRecommendation[];
}

interface RenderMeta {
  recipe_id?: string;
  mode?: string;
  profile?: string;
  aspect_ratio?: string;
  text_collision_count?: number;
  clipped_text_count?: number;
  min_font_pt?: number;
  font_sizes_pt?: Record<string, number> | number[];
  typography?: {
    min_pt?: number;
    median_pt?: number;
  };
}

interface RenderResult {
  ok: boolean;
  job_id: string;
  recipe_id: string;
  recipe_title: string;
  category: string;
  tier: string;
  mode: string;
  profile: string;
  palette_id: string | null;
  adapted_info: {
    adapted_ok?: boolean;
    archetype?: string;
    sheet_used?: string;
  } | null;
  meta: RenderMeta;
  artifacts: {
    png: string;
    pdf: string;
    svg: string;
    meta: string;
  };
}

const STARTER_IDS: readonly string[] = [
  "butterfly_mirrored_bar",
  "multi_group_banded_volcano",
  "raincloud_diff",
  "oncoprint_clinical_trackstack",
];

const CURATED_PALETTE_IDS: readonly string[] = [
  "okabe_ito",
  "npg",
  "nejm",
  "lancet",
  "cns_harmony_lineage",
  "east_ru_celadon",
  "east_ming_blue_white",
  "east_lacquer",
];

function extractMinFontPt(meta: RenderMeta | undefined): number | null {
  if (!meta) return null;
  if (typeof meta.min_font_pt === "number" && Number.isFinite(meta.min_font_pt)) {
    return meta.min_font_pt;
  }
  if (meta.typography && typeof meta.typography.min_pt === "number") {
    return meta.typography.min_pt;
  }
  if (Array.isArray(meta.font_sizes_pt) && meta.font_sizes_pt.length > 0) {
    const nums = meta.font_sizes_pt.filter((v) => typeof v === "number" && Number.isFinite(v));
    if (nums.length > 0) return Math.min(...nums);
  }
  if (meta.font_sizes_pt && typeof meta.font_sizes_pt === "object") {
    const nums = Object.values(meta.font_sizes_pt).filter(
      (v): v is number => typeof v === "number" && Number.isFinite(v),
    );
    if (nums.length > 0) return Math.min(...nums);
  }
  return null;
}

function buildAutoColumnMap(
  recipe: RecipeCatalogItem | undefined,
  columns: string[],
): Record<string, string> {
  if (!recipe || columns.length === 0) return {};
  const byLow = new Map<string, string>();
  for (const col of columns) {
    byLow.set(col.trim().toLowerCase(), col);
  }
  const mapping: Record<string, string> = {};
  for (const key of [...recipe.required_columns, ...recipe.optional_columns]) {
    const hit = byLow.get(key.trim().toLowerCase());
    if (hit) {
      mapping[key] = hit;
    }
  }
  return mapping;
}

export default function PlotWorkspace(): React.ReactElement {
  const { t, i18n } = useTranslation();
  const palettes = useStudioStore((s) => s.palettes);
  const setStudioMode = useStudioStore((s) => s.setStudioMode);
  const uploadFigureFile = useStudioStore((s) => s.uploadFile);
  const uploadLayoutFiles = useLayoutStudioStore((s) => s.uploadLayoutFiles);

  const isZh = i18n.language.startsWith("zh");

  const [recipes, setRecipes] = useState<RecipeCatalogItem[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [selectedCategory, setSelectedCategory] = useState<string>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [selectedRecipeId, setSelectedRecipeId] = useState<string>("butterfly_mirrored_bar");

  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [inspected, setInspected] = useState<InspectedData | null>(null);
  const [columnMapping, setColumnMapping] = useState<Record<string, string>>({});
  const [autoAdapt, setAutoAdapt] = useState<boolean>(true);

  const [plotMode, setPlotMode] = useState<"paper" | "ppt">("paper");
  const [profile, setProfile] = useState<"nature" | "cell" | "replicate" | "semantic">("nature");
  const [paletteId, setPaletteId] = useState<string>("");
  const [titleOverride, setTitleOverride] = useState<string>("");
  const [panelTag, setPanelTag] = useState<string>("");
  const [transparentBg, setTransparentBg] = useState<boolean>(false);

  const [busy, setBusy] = useState<boolean>(false);
  const [handoffBusy, setHandoffBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<RenderResult | null>(null);
  const [fitView, setFitView] = useState<boolean>(true);
  const [dragActive, setDragActive] = useState<boolean>(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const fileInputId = useId();
  const searchInputId = useId();
  const profileSelectId = useId();
  const paletteSelectId = useId();
  const titleInputId = useId();
  const panelTagInputId = useId();

  useEffect(() => {
    let active = true;
    fetch("/api/v2/recipes")
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error("catalog"))))
      .then((data: { recipes?: RecipeCatalogItem[]; categories?: string[] }) => {
        if (!active) return;
        const list = data.recipes || [];
        setRecipes(list);
        setCategories(data.categories || []);
        if (list.length > 0 && !list.some((r) => r.recipe_id === "butterfly_mirrored_bar")) {
          setSelectedRecipeId(list[0].recipe_id);
        }
      })
      .catch(() => {
        if (active) setErrorMsg(t("plotStudio.errors.catalogFailed"));
      });
    return () => {
      active = false;
    };
  }, [t]);

  const recipeById = useMemo(() => {
    const m = new Map<string, RecipeCatalogItem>();
    for (const r of recipes) m.set(r.recipe_id, r);
    return m;
  }, [recipes]);

  const recommendationMap = useMemo(() => {
    const m = new Map<string, RecipeRecommendation>();
    for (const rec of inspected?.recommendations || []) {
      m.set(rec.recipe_id, rec);
    }
    return m;
  }, [inspected]);

  const activeRecipe = recipeById.get(selectedRecipeId);

  const handleFileInspect = useCallback(
    async (file: File) => {
      setErrorMsg(null);
      setUploadedFile(file);
      const fd = new FormData();
      fd.append("file", file);
      fd.append("mode", plotMode);
      try {
        const res = await fetch("/api/v2/recipes/inspect-data", { method: "POST", body: fd });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          setErrorMsg(data.detail || t("plotStudio.errors.inspectFailed"));
          setInspected(null);
          return;
        }
        const parsed = data as InspectedData;
        setInspected(parsed);
        const topRec = parsed.recommendations?.[0];
        if (topRec && recipeById.has(topRec.recipe_id)) {
          setSelectedRecipeId(topRec.recipe_id);
          setColumnMapping(buildAutoColumnMap(recipeById.get(topRec.recipe_id), parsed.columns));
        } else {
          setColumnMapping(buildAutoColumnMap(recipeById.get(selectedRecipeId), parsed.columns));
        }
      } catch {
        setErrorMsg(t("plotStudio.errors.network"));
      }
    },
    [plotMode, recipeById, selectedRecipeId, t],
  );

  useEffect(() => {
    const onDropEvt = (ev: Event): void => {
      const file = (ev as CustomEvent<File>).detail;
      if (file) void handleFileInspect(file);
    };
    const onResetEvt = (): void => {
      setResult(null);
      setErrorMsg(null);
    };
    window.addEventListener("danqing:plot-drop-file", onDropEvt);
    window.addEventListener("danqing:plot-reset", onResetEvt);
    return () => {
      window.removeEventListener("danqing:plot-drop-file", onDropEvt);
      window.removeEventListener("danqing:plot-reset", onResetEvt);
    };
  }, [handleFileInspect]);

  const handleSelectRecipe = (rid: string): void => {
    setSelectedRecipeId(rid);
    if (inspected) {
      setColumnMapping(buildAutoColumnMap(recipeById.get(rid), inspected.columns));
    }
  };

  const executeRender = useCallback(
    async (opts?: { sampleId?: string; overrideRecipeId?: string }) => {
      const targetRecipeId = opts?.overrideRecipeId || selectedRecipeId;
      const sampleId = opts?.sampleId || (!uploadedFile ? targetRecipeId : "");
      setBusy(true);
      setErrorMsg(null);
      try {
        const fd = new FormData();
        if (sampleId) {
          fd.append("sample_recipe_id", sampleId);
          fd.append("recipe_id", targetRecipeId);
        } else if (uploadedFile) {
          fd.append("file", uploadedFile);
          fd.append("recipe_id", autoAdapt && Object.keys(columnMapping).length === 0 ? "auto" : targetRecipeId);
        } else {
          fd.append("sample_recipe_id", targetRecipeId);
          fd.append("recipe_id", targetRecipeId);
        }
        fd.append("mode", plotMode);
        fd.append("profile", profile);
        if (paletteId) fd.append("palette_id", paletteId);
        if (Object.keys(columnMapping).length > 0 && !sampleId) {
          fd.append("column_mapping", JSON.stringify(columnMapping));
        }
        if (titleOverride.trim()) fd.append("title", titleOverride.trim());
        if (panelTag.trim()) fd.append("panel_tag", panelTag.trim());
        fd.append("transparent", String(transparentBg && plotMode === "ppt"));
        fd.append("auto_adapt", String(autoAdapt));

        const res = await fetch("/api/v2/recipes/render", { method: "POST", body: fd });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          setErrorMsg(data.detail || t("plotStudio.errors.renderFailed"));
          return;
        }
        setResult(data as RenderResult);
        if (data.recipe_id && recipeById.has(data.recipe_id)) {
          setSelectedRecipeId(data.recipe_id);
        }
      } catch {
        setErrorMsg(t("plotStudio.errors.network"));
      } finally {
        setBusy(false);
      }
    },
    [
      autoAdapt,
      columnMapping,
      paletteId,
      panelTag,
      plotMode,
      profile,
      recipeById,
      selectedRecipeId,
      t,
      titleOverride,
      transparentBg,
      uploadedFile,
    ],
  );

  const handleRunStarter = (rid: string): void => {
    setUploadedFile(null);
    setInspected(null);
    setColumnMapping({});
    setSelectedRecipeId(rid);
    void executeRender({ sampleId: rid, overrideRecipeId: rid });
  };

  const handleClearFile = (): void => {
    setUploadedFile(null);
    setInspected(null);
    setColumnMapping({});
  };

  const handleHandoffToFigure = async (): Promise<void> => {
    if (!result) return;
    setHandoffBusy(true);
    try {
      const res = await fetch(result.artifacts.svg);
      if (!res.ok) throw new Error("fetch");
      const blob = await res.blob();
      const svgFile = new File([blob], `${result.recipe_id}.svg`, { type: "image/svg+xml" });
      setStudioMode("figure");
      await uploadFigureFile(svgFile);
    } catch {
      setErrorMsg(t("plotStudio.errors.handoffFailed"));
    } finally {
      setHandoffBusy(false);
    }
  };

  const handleHandoffToLayout = async (): Promise<void> => {
    if (!result) return;
    setHandoffBusy(true);
    try {
      const res = await fetch(result.artifacts.svg);
      if (!res.ok) throw new Error("fetch");
      const blob = await res.blob();
      const svgFile = new File([blob], `${result.recipe_id}.svg`, { type: "image/svg+xml" });
      setStudioMode("layout");
      await uploadLayoutFiles([svgFile]);
    } catch {
      setErrorMsg(t("plotStudio.errors.handoffFailed"));
    } finally {
      setHandoffBusy(false);
    }
  };

  const filteredRecipes = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const list = recipes.filter((r) => {
      if (selectedCategory !== "all" && r.category !== selectedCategory) return false;
      if (!q) return true;
      const hay = `${r.recipe_id} ${r.title} ${r.category} ${r.triggers.join(" ")} ${r.replaces.join(" ")}`.toLowerCase();
      return hay.includes(q);
    });
    if (inspected && inspected.recommendations.length > 0) {
      return [...list].sort((a, b) => {
        const sa = recommendationMap.get(a.recipe_id)?.score ?? -1;
        const sb = recommendationMap.get(b.recipe_id)?.score ?? -1;
        if (sb !== sa) return sb - sa;
        return a.recipe_id.localeCompare(b.recipe_id);
      });
    }
    return list;
  }, [inspected, recommendationMap, recipes, searchQuery, selectedCategory]);

  const paletteOptions = useMemo(() => {
    if (!palettes.length) return [];
    const curatedSet = new Set(CURATED_PALETTE_IDS);
    const curated = CURATED_PALETTE_IDS.map((id) => palettes.find((p) => p.id === id)).filter(
      (p): p is NonNullable<typeof p> => Boolean(p),
    );
    const others = palettes
      .filter((p) => !curatedSet.has(p.id) && p.kind === "qualitative")
      .slice(0, 24);
    return [...curated, ...others];
  }, [palettes]);

  const minFontPt = extractMinFontPt(result?.meta);
  const collisions = result?.meta?.text_collision_count ?? 0;
  const clipped = result?.meta?.clipped_text_count ?? 0;

  return (
    <main id="main-canvas" className="dq-plot-shell">
      {/* Left Floating Island: Data Upload & 29-Recipe Catalog */}
      <aside className="dq-plot-island" aria-label={t("plotStudio.a11y.catalogRegion")}>
        <div className="dq-plot-island__header">
          <h2 className="dq-plot-island__title">{t("plotStudio.catalogTitle")}</h2>
          <span className="dq-plot-island__count">{recipes.length}</span>
        </div>

        <div className="dq-plot-island__body">
          <label htmlFor={fileInputId} className="visually-hidden">
            {t("plotStudio.uploadBtn")}
          </label>
          <input
            ref={fileInputRef}
            id={fileInputId}
            type="file"
            accept=".csv,.tsv,.txt,.xlsx,.xls,.parquet"
            className="visually-hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleFileInspect(f);
              e.currentTarget.value = "";
            }}
          />

          {!uploadedFile ? (
            <div
              className={`dq-plot-upload${dragActive ? " dq-plot-upload--active" : ""}`}
              role="button"
              tabIndex={0}
              onClick={() => fileInputRef.current?.click()}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault();
                e.stopPropagation();
                setDragActive(false);
                const f = e.dataTransfer.files?.[0];
                if (f) void handleFileInspect(f);
              }}
            >
              <div className="dq-plot-upload__row">
                <Upload size={15} strokeWidth={1.7} aria-hidden="true" />
                <span>{t("plotStudio.uploadBtn")}</span>
              </div>
              <div className="dq-plot-upload__hint">{t("plotStudio.uploadFormats")}</div>
            </div>
          ) : (
            <div className="dq-plot-file-card">
              <div className="dq-plot-file-card__top">
                <span className="dq-plot-file-card__name" title={uploadedFile.name}>
                  <FileSpreadsheet
                    size={13}
                    strokeWidth={1.7}
                    aria-hidden="true"
                    style={{ verticalAlign: "-2px", marginRight: "5px" }}
                  />
                  {uploadedFile.name}
                </span>
                <button
                  type="button"
                  className="dq-btn dq-btn--ghost dq-btn--icon"
                  aria-label={t("plotStudio.clearFile")}
                  title={t("plotStudio.clearFile")}
                  onClick={handleClearFile}
                >
                  <X size={13} strokeWidth={1.7} aria-hidden="true" />
                </button>
              </div>
              {inspected ? (
                <div className="dq-plot-file-card__meta">
                  {t("plotStudio.fileDims", {
                    rows: inspected.row_count,
                    cols: inspected.columns.length,
                  })}
                </div>
              ) : null}
              <label className="dq-plot-check">
                <input
                  type="checkbox"
                  checked={autoAdapt}
                  onChange={(e) => setAutoAdapt(e.target.checked)}
                />
                <span>{t("plotStudio.autoAdaptLabel")}</span>
              </label>
            </div>
          )}

          <label htmlFor={searchInputId} className="visually-hidden">
            {t("plotStudio.searchPlaceholder")}
          </label>
          <input
            id={searchInputId}
            type="search"
            className="dq-plot-search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder={t("plotStudio.searchPlaceholder")}
          />

          <div className="dq-plot-cats" role="group" aria-label={t("plotStudio.a11y.categories")}>
            <button
              type="button"
              className="dq-plot-cat-pill"
              aria-pressed={selectedCategory === "all"}
              onClick={() => setSelectedCategory("all")}
            >
              {t("plotStudio.categories.all")}
            </button>
            {categories.map((cat) => (
              <button
                key={cat}
                type="button"
                className="dq-plot-cat-pill"
                aria-pressed={selectedCategory === cat}
                onClick={() => setSelectedCategory(cat)}
              >
                {t(`plotStudio.categories.${cat}`, { defaultValue: cat })}
              </button>
            ))}
          </div>

          <div className="dq-plot-recipe-list">
            {filteredRecipes.map((rec) => {
              const isSelected = rec.recipe_id === selectedRecipeId;
              const match = recommendationMap.get(rec.recipe_id);
              const covPct = match ? Math.round(match.coverage * 100) : null;
              return (
                <button
                  key={rec.recipe_id}
                  type="button"
                  className={`dq-plot-recipe-item${isSelected ? " dq-plot-recipe-item--active" : ""}`}
                  onClick={() => handleSelectRecipe(rec.recipe_id)}
                >
                  <div className="dq-plot-recipe-item__head">
                    <span className="dq-plot-recipe-item__title">{rec.title}</span>
                  </div>
                  <span className="dq-plot-recipe-item__id">{rec.recipe_id}</span>
                  <div className="dq-plot-recipe-item__tags">
                    <span className="dq-plot-badge">
                      {t(`plotStudio.categories.${rec.category}`, { defaultValue: rec.category })}
                    </span>
                    <span className="dq-plot-badge">{rec.tier}</span>
                    {covPct !== null ? (
                      <span
                        className={`dq-plot-badge${covPct >= 100 ? " dq-plot-badge--match" : " dq-plot-badge--warn"}`}
                      >
                        {t("plotStudio.matchPct", { pct: covPct })}
                      </span>
                    ) : null}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </aside>

      {/* Center Publication Stage */}
      <section className="dq-plot-stage" aria-label={t("plotStudio.a11y.canvasRegion")}>
        {errorMsg ? (
          <div className="dq-plot-error" role="alert">
            <span>{errorMsg}</span>
            <button
              type="button"
              className="dq-btn dq-btn--ghost dq-btn--icon"
              aria-label={t("tableStudio.errors.dismiss")}
              onClick={() => setErrorMsg(null)}
            >
              <X size={14} strokeWidth={1.7} aria-hidden="true" />
            </button>
          </div>
        ) : null}

        <div className="dq-plot-stage__canvas">
          {busy ? (
            <div className="dq-plot-busy">
              <div className="dq-plot-spinner" aria-hidden="true" />
              <span>{t("plotStudio.rendering")}</span>
            </div>
          ) : result ? (
            <div className={`dq-plot-paper ${fitView ? "dq-plot-paper--fit" : "dq-plot-paper--full"}`}>
              <img
                src={`${result.artifacts.png}?t=${result.job_id}`}
                alt={t("plotStudio.previewAlt", { title: result.recipe_title })}
              />
            </div>
          ) : (
            <div className="dq-plot-welcome">
              <div className="dq-plot-welcome__hero">
                <h1>{t("plotStudio.welcomeTitle")}</h1>
                <p>{t("plotStudio.welcomeTagline")}</p>
              </div>
              <div>
                <div className="dq-plot-starters__label">{t("plotStudio.startersHeading")}</div>
                <div className="dq-plot-starters__grid">
                  {STARTER_IDS.map((sid) => {
                    const item = recipeById.get(sid);
                    return (
                      <button
                        key={sid}
                        type="button"
                        className="dq-plot-starter-card"
                        onClick={() => handleRunStarter(sid)}
                      >
                        <span className="dq-plot-starter-card__title">
                          {item ? item.title : sid}
                        </span>
                        <span className="dq-plot-starter-card__desc">
                          {t(`plotStudio.starters.${sid}`)}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>

        {result ? (
          <div className="dq-plot-audit-bar">
            <div className="dq-plot-audit-bar__metrics">
              <span>{result.recipe_id}</span>
              <span>·</span>
              <span>{`${result.mode} / ${result.profile}`}</span>
              {minFontPt !== null ? (
                <>
                  <span>·</span>
                  <span>{t("plotStudio.auditMinFont", { pt: minFontPt.toFixed(1) })}</span>
                </>
              ) : null}
              <span
                className={`dq-plot-badge${collisions === 0 ? " dq-plot-badge--match" : " dq-plot-badge--warn"}`}
              >
                {t("plotStudio.auditCollisions", { count: collisions })}
              </span>
              <span
                className={`dq-plot-badge${clipped === 0 ? " dq-plot-badge--match" : " dq-plot-badge--warn"}`}
              >
                {t("plotStudio.auditClipped", { count: clipped })}
              </span>
              {result.adapted_info?.adapted_ok ? (
                <span className="dq-plot-badge dq-plot-badge--match">
                  {t("plotStudio.adaptedBadge")}
                </span>
              ) : null}
            </div>
            <div className="dq-plot-audit-bar__controls">
              <button
                type="button"
                className="dq-btn dq-btn--ghost dq-btn--icon"
                aria-label={fitView ? t("plotStudio.zoomFull") : t("plotStudio.zoomFit")}
                title={fitView ? t("plotStudio.zoomFull") : t("plotStudio.zoomFit")}
                onClick={() => setFitView((v) => !v)}
              >
                {fitView ? (
                  <Maximize2 size={14} strokeWidth={1.6} aria-hidden="true" />
                ) : (
                  <Minimize2 size={14} strokeWidth={1.6} aria-hidden="true" />
                )}
              </button>
            </div>
          </div>
        ) : null}
      </section>

      {/* Right Floating Island: Editorial Controls, Column Mapping & Export/Handoff */}
      <aside className="dq-plot-island" aria-label={t("plotStudio.a11y.controlsRegion")}>
        <div className="dq-plot-island__header">
          <h2 className="dq-plot-island__title">{t("plotStudio.controlsTitle")}</h2>
        </div>

        <div className="dq-plot-island__body">
          <div className="dq-plot-section">
            <span className="dq-plot-label">{t("plotStudio.modeLabel")}</span>
            <div className="dq-plot-seg" role="group" aria-label={t("plotStudio.modeLabel")}>
              <button
                type="button"
                className="dq-plot-seg__btn"
                aria-pressed={plotMode === "paper"}
                onClick={() => setPlotMode("paper")}
              >
                {t("plotStudio.modePaper")}
              </button>
              <button
                type="button"
                className="dq-plot-seg__btn"
                aria-pressed={plotMode === "ppt"}
                onClick={() => setPlotMode("ppt")}
              >
                {t("plotStudio.modePpt")}
              </button>
            </div>
            {plotMode === "ppt" ? (
              <label className="dq-plot-check">
                <input
                  type="checkbox"
                  checked={transparentBg}
                  onChange={(e) => setTransparentBg(e.target.checked)}
                />
                <span>{t("plotStudio.transparentLabel")}</span>
              </label>
            ) : null}
          </div>

          <div className="dq-plot-section">
            <label htmlFor={profileSelectId} className="dq-plot-label">
              {t("plotStudio.profileLabel")}
            </label>
            <select
              id={profileSelectId}
              className="dq-plot-select"
              value={profile}
              onChange={(e) =>
                setProfile(e.target.value as "nature" | "cell" | "replicate" | "semantic")
              }
            >
              <option value="nature">{t("plotStudio.profiles.nature")}</option>
              <option value="cell">{t("plotStudio.profiles.cell")}</option>
              <option value="replicate">{t("plotStudio.profiles.replicate")}</option>
              <option value="semantic">{t("plotStudio.profiles.semantic")}</option>
            </select>

            <label htmlFor={paletteSelectId} className="dq-plot-label">
              {t("plotStudio.recolorLabel")}
            </label>
            <select
              id={paletteSelectId}
              className="dq-plot-select"
              value={paletteId}
              onChange={(e) => setPaletteId(e.target.value)}
            >
              <option value="">{t("plotStudio.recolorNone")}</option>
              {paletteOptions.map((pal) => (
                <option key={pal.id} value={pal.id}>
                  {isZh ? pal.name.zh : pal.name.en}
                </option>
              ))}
            </select>
          </div>

          <div className="dq-plot-section">
            <label htmlFor={titleInputId} className="dq-plot-label">
              {t("plotStudio.titleLabel")}
            </label>
            <input
              id={titleInputId}
              type="text"
              className="dq-plot-input"
              value={titleOverride}
              onChange={(e) => setTitleOverride(e.target.value)}
              placeholder={t("plotStudio.titlePlaceholder")}
            />

            <label htmlFor={panelTagInputId} className="dq-plot-label">
              {t("plotStudio.panelTagLabel")}
            </label>
            <input
              id={panelTagInputId}
              type="text"
              className="dq-plot-input"
              value={panelTag}
              onChange={(e) => setPanelTag(e.target.value)}
              placeholder={t("plotStudio.panelTagPlaceholder")}
            />
          </div>

          {inspected && activeRecipe ? (
            <div className="dq-plot-section">
              <span className="dq-plot-label">{t("plotStudio.columnMappingLabel")}</span>
              {activeRecipe.required_columns.map((colKey) => (
                <div key={colKey} className="dq-plot-map-row">
                  <span className="dq-plot-map-key dq-plot-map-key--req" title={colKey}>
                    {colKey}
                  </span>
                  <select
                    className="dq-plot-select"
                    aria-label={t("plotStudio.mapColumnAria", { key: colKey })}
                    value={columnMapping[colKey] || ""}
                    onChange={(e) =>
                      setColumnMapping((prev) => ({ ...prev, [colKey]: e.target.value }))
                    }
                  >
                    <option value="">{t("plotStudio.autoColumnOption")}</option>
                    {inspected.columns.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </div>
              ))}
              {activeRecipe.optional_columns.slice(0, 4).map((colKey) => (
                <div key={colKey} className="dq-plot-map-row">
                  <span className="dq-plot-map-key" title={colKey}>
                    {colKey}
                  </span>
                  <select
                    className="dq-plot-select"
                    aria-label={t("plotStudio.mapColumnAria", { key: colKey })}
                    value={columnMapping[colKey] || ""}
                    onChange={(e) =>
                      setColumnMapping((prev) => ({ ...prev, [colKey]: e.target.value }))
                    }
                  >
                    <option value="">{t("plotStudio.optionalColumnOption")}</option>
                    {inspected.columns.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </div>
              ))}
            </div>
          ) : null}

          <div className="dq-plot-section">
            <div className="dq-plot-actions">
              <button
                type="button"
                className="dq-btn dq-btn--primary"
                disabled={busy}
                onClick={() => void executeRender()}
              >
                <Play size={13} strokeWidth={1.8} aria-hidden="true" />
                <span>
                  {uploadedFile ? t("plotStudio.renderBtn") : t("plotStudio.renderSampleBtn")}
                </span>
              </button>
            </div>
          </div>

          {result ? (
            <div className="dq-plot-section">
              <span className="dq-plot-label">{t("plotStudio.exportHeading")}</span>
              <div className="dq-plot-dl-grid">
                <a className="dq-plot-dl-link" href={`${result.artifacts.pdf}?download=1`} download>
                  <Download size={12} strokeWidth={1.7} aria-hidden="true" />
                  <span>{t("plotStudio.dlPdf")}</span>
                </a>
                <a className="dq-plot-dl-link" href={`${result.artifacts.svg}?download=1`} download>
                  <Download size={12} strokeWidth={1.7} aria-hidden="true" />
                  <span>{t("plotStudio.dlSvg")}</span>
                </a>
                <a className="dq-plot-dl-link" href={`${result.artifacts.png}?download=1`} download>
                  <Download size={12} strokeWidth={1.7} aria-hidden="true" />
                  <span>{t("plotStudio.dlPng")}</span>
                </a>
                <a className="dq-plot-dl-link" href={`${result.artifacts.meta}?download=1`} download>
                  <Download size={12} strokeWidth={1.7} aria-hidden="true" />
                  <span>{t("plotStudio.dlMeta")}</span>
                </a>
              </div>

              <div className="dq-plot-actions" style={{ marginTop: "6px" }}>
                <button
                  type="button"
                  className="dq-btn"
                  disabled={handoffBusy}
                  onClick={() => void handleHandoffToFigure()}
                >
                  <Palette size={13} strokeWidth={1.7} aria-hidden="true" />
                  <span>{t("plotStudio.handoffFigure")}</span>
                  <ArrowRight size={12} strokeWidth={1.7} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className="dq-btn"
                  disabled={handoffBusy}
                  onClick={() => void handleHandoffToLayout()}
                >
                  <LayoutGrid size={13} strokeWidth={1.7} aria-hidden="true" />
                  <span>{t("plotStudio.handoffLayout")}</span>
                  <ArrowRight size={12} strokeWidth={1.7} aria-hidden="true" />
                </button>
              </div>
            </div>
          ) : null}
        </div>
      </aside>
    </main>
  );
}
