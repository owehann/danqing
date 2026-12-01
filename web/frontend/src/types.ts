export type ElementRole = "focus" | "normal" | "background";
export type CrossPanelRule = "same_name" | "unique";
export type VibrancyMode = "muted" | "standard" | "vivid";
export type CvdMode = "normal" | "deutan" | "protan" | "tritan" | "grayscale";
export type ExportFormat = "pdf" | "svg" | "png_300" | "png_600";

export interface LocalizedText {
  en: string;
  zh: string;
}

export interface PaletteSource {
  title: string;
  author: string;
  year: number | string;
  url: string;
  license: string;
}

export interface PaletteArtifact {
  museum: string;
  object_id: string;
  title: string;
  date: string;
  url: string;
  image_url?: string;
  thumbnail_url?: string;
  thumbnail?: string;
  image_license?: string;
}

export interface PaletteQc {
  color_count: number;
  max_colors: number;
  colorblind_safe: boolean;
  print_friendly: boolean;
  min_de2000_first6?: number;
}

export interface PaletteItem {
  id: string;
  name: LocalizedText;
  collection: "accessible" | "journal" | "museum" | "eastern" | "many" | "continuous" | "convention";
  kind: "qualitative" | "sequential" | "diverging";
  order: "discrete" | "gradient";
  colors: string[];
  neutral: string;
  partners: {
    sequential: string;
    diverging: string;
    paired_sequential_stops?: string[];
    paired_diverging_stops?: string[];
  };
  source: PaletteSource;
  artifact: PaletteArtifact | null;
  qc: PaletteQc;
  dynamic_generator: string | null;
  convention_keys: string[];
}

export interface StyleProfileItem {
  id: string;
  name: LocalizedText;
  description: LocalizedText;
  l_band: [number, number];
  c_band: [number, number];
  hue_anchors: number[];
  hue_sector: [number, number] | null;
  hue_pull: number;
  preview_swatches: string[];
}

export interface PresetSummary {
  preset_id: string;
  filename: string;
  title: LocalizedText;
  subtitle: LocalizedText;
  citation?: LocalizedText;
  source_url?: string;
  thumbnail_url: string;
}

export interface InspectorSwatch {
  hex: string;
  min_de: number;
  too_close_to: string | null;
}

export interface FigureElement {
  entity_id: string;
  label: string;
  panels: string[];
  member_group_ids: string[];
  original_hex: string;
  current_hex: string;
  alpha?: number;
  original_alpha?: number;
  custom_alpha?: number | null;
  mark_kinds?: Array<"area" | "point" | "line">;
  has_overlay_layers?: boolean;
  role: ElementRole;
  locked: boolean;
  unlinked: boolean;
  primitive_count: number;
  inspector_swatches: InspectorSwatch[];
}

export interface CategoricalLutEntry {
  cat_index: number;
  group_id: string;
  entity_id: string;
  panel_id: string;
  role: string;
  mark_kind?: "area" | "point" | "line";
  original_hex: string;
  current_hex: string;
}

export interface ContinuousScaleItem {
  scale_index: number;
  id_map_r_code: number;
  scale_id: string;
  panel_id: string;
  title: string;
  kind: "continuous_sequential" | "continuous_diverging";
  midpoint_t: number;
  colorbar_bbox: [number, number, number, number] | null;
  inverted_polarity: boolean;
  original_stops_hex: string[];
  current_stops_hex: string[];
  gradient_preview_stops: string[];
}

export interface ProtectedImageItem {
  region_id: string;
  name: string;
  panel_id: string;
  bbox: [number, number, number, number];
  width_px: number;
  height_px: number;
  subtype: string;
}

export interface PlainNotice {
  kind: "colorblind_hard_to_tell" | "inconsistent_same_name";
  panel?: string;
  count?: number;
  label?: string;
  panel_a?: string;
  panel_b?: string;
  entity_ids: string[];
}

export interface FigureDiagnostics {
  palette_color_count: number;
  required_color_count: number;
  generated_count: number;
  colorblind_deutan_safe: boolean;
  colorblind_protan_safe: boolean;
  colorblind_problem_panels: string[];
  min_de2000_normal: number;
  min_de2000_deutan: number;
  min_de2000_tritan?: number;
  min_de2000_grayscale?: number;
  min_de2000_cmyk_print?: number;
  min_de2000_retinal_csf?: number;
  g3_apca_min_lc?: number;
  capacity_phase_exceeded?: boolean;
  theoretical_k_star_5axis?: number;
  dual_channel_dashed_groups?: number;
  dual_channel_patterned_groups?: number;
  fiber_bundle_5axis_pass?: boolean;
}

export interface PanelBox {
  panel_id: string;
  title: string;
  bbox: [number, number, number, number];
}

export interface FigureState {
  figure_id: string;
  filename: string;
  kind: "pdf" | "svg";
  width: number;
  height: number;
  preview_scale: number;
  page_index: number;
  page_count: number;
  op_count: number;
  slow_warning: boolean;
  palette_id: string | null;
  active_palette_fallback: string;
  is_original_mode: boolean;
  panel_palettes?: Record<string, string>;
  rule: CrossPanelRule;
  vibrancy: VibrancyMode;
  aesthetic_style: string | null;
  manifold_5axis_mode?: boolean;
  allow_fluorescence_lut?: boolean;
  keep_consistent: boolean;
  can_undo: boolean;
  can_redo: boolean;
  revision: number;
  render_url: string;
  original_url: string;
  pick_url: string;
  panels: PanelBox[];
  elements: FigureElement[];
  categorical_lut: CategoricalLutEntry[];
  continuous_scales: ContinuousScaleItem[];
  protected_images: ProtectedImageItem[];
  plain_notices: PlainNotice[];
  diagnostics: FigureDiagnostics;
  recommended_conventions: string[];
}

export interface SessionFigureSummary {
  figure_id: string;
  filename: string;
  kind: "pdf" | "svg";
  is_preset: boolean;
  is_original_mode: boolean;
  palette_id: string;
}

export interface MultipageChoicePayload {
  pending_upload_id: string;
  filename: string;
  page_count: number;
  pages: Array<{
    index: number;
    width: number;
    height: number;
    thumbnail: string;
  }>;
}

export interface ExportChecksResult {
  filename: string;
  size_kb: number;
  checks: {
    shapes_and_text_unchanged: boolean;
    raw_images_untouched: {
      passed: boolean;
      count: number;
    };
    colorblind_safe: {
      passed: boolean;
      min_de_deutan: number;
      problem_panels: string[];
    };
    apca_min_lc?: number;
    min_de_grayscale?: number;
    min_de_cmyk?: number;
    retinal_csf_min_de?: number;
    capacity_phase_exceeded?: boolean;
    dual_channel_dashed_groups?: number;
    dual_channel_patterned_groups?: number;
    fiber_bundle_5axis_pass?: boolean;
    remapped_fluorescence_xobjects?: string[];
    all_passed: boolean;
    integrity_passed: boolean;
  };
}

export type ManuscriptPresetKey = "cns_clean" | "clinical" | "omics" | "museum";

export interface ManuscriptRecommendation {
  palette_id: string;
  reason: LocalizedText;
}

export interface AestheticSceneSnapshot {
  n_entities: number;
  radar_6d: Record<string, number>;
  phi_score: number;
  salience_bias_ratio: number;
  bujack_speed_cv: number;
  ca_gamma?: number;
  ca_envelope?: number;
  chroma_area_points?: Array<{
    entity_id: string;
    label: string;
    hex: string;
    area_fraction: number;
    L: number;
    C: number;
    h: number;
    ca_product: number;
  }>;
}

export interface ReviewerIntegritySummary {
  auditable_vector_source: boolean;
  vector_entities_total: number;
  vector_groups_recolored: number;
  continuous_scales_recolored: number;
  protected_evidence_count: number;
  geometry_drift_px: number;
  reference_label_en: string;
  reference_label_zh: string;
  disclosure_en: string;
  disclosure_zh: string;
}

export interface FigureAestheticsReport {
  figure_id: string;
  is_original_mode: boolean;
  active_style_id: string | null;
  before: AestheticSceneSnapshot;
  after: AestheticSceneSnapshot;
  delta_phi: number;
  protected_evidence_count: number;
  geometry_lock: boolean;
  c2pa_claim_generator: string;
  reference_dna?: {
    style_id: string;
    name: LocalizedText;
    source_sha256: string;
    preview_swatches: string[];
    seq_stops: string[];
    div_stops: string[];
    radar_6d: Record<string, number>;
    phi_score: number;
  } | null;
  reviewer_integrity_summary?: ReviewerIntegritySummary | null;
}
