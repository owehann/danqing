#!/usr/bin/env Rscript
# Danqing Flagship R ComplexHeatmap Recipe: Full-Cohort Clinical + Dual-Layer OncoPrint
# Renders true Nature/Cell double-column (180 mm) genomic cohort landscapes with:
# - Zero sample truncation (200-500+ patients at 0.55 mm/patient)
# - Grouped cohort split (e.g., Nonresponders vs Responders) with 2 mm breathing gap
# - Multi-track continuous + categorical clinical annotations with independent micro-colorbars
# - Dual-layer cell glyph encoding (alteration class + mutation subtype inside one cell)
# - Italicized gene symbols + flush right alteration % and stacked barplot
# - Lossless cairo_pdf (Helvetica Neue / Arial) + 300 DPI ragg PNG export

suppressPackageStartupMessages({
  library(ComplexHeatmap)
  library(circlize)
  library(grid)
  library(readxl)
})

# Source shared Danqing R visual foundation
.script_dir <- tryCatch({
  args <- commandArgs(trailingOnly = FALSE)
  farg <- grep("^--file=", args, value = TRUE)
  if (length(farg) > 0) dirname(normalizePath(sub("^--file=", "", farg[1]))) else getwd()
}, error = function(e) getwd())
.theme_path <- file.path(dirname(.script_dir), "core", "theme_danqing.R")
if (file.exists(.theme_path)) source(.theme_path)

classify_hgvs_subtype <- function(s) {
  if (is.na(s) || !nzchar(trimws(as.character(s)))) return(character(0))
  txt <- as.character(s)
  out <- character(0)
  if (grepl("fs\\*|\\*|splice", txt, ignore.case = TRUE)) out <- c(out, "Truncating")
  else if (grepl("del|dup|ins", txt, ignore.case = TRUE)) out <- c(out, "Inframe")
  else if (grepl("[A-Z][0-9]+[A-Z]", txt)) out <- c(out, "Missense")
  out
}

render_oncoprint_trackstack <- function(
  input_path,
  out_prefix,
  sheet_name = "1A",
  width_mm = 180,
  height_mm = 76,
  dpi = 300,
  panel_tag = "a"
) {
  ext <- tolower(tools::file_ext(input_path))
  df <- if (ext %in% c("xlsx", "xls")) {
    as.data.frame(readxl::read_excel(input_path, sheet = sheet_name), stringsAsFactors = FALSE)
  } else {
    utils::read.csv(input_path, check.names = FALSE, stringsAsFactors = FALSE)
  }

  # Auto-detect genes from `{GENE}: AMP` or `{GENE}: MUT` columns
  amp_cols <- grep(":\\s*AMP$", names(df), value = TRUE)
  genes <- trimws(sub(":\\s*AMP$", "", amp_cols))
  if (length(genes) == 0) {
    stop("Expected '{GENE}: AMP/HOMDEL/MUT/FUSION' columns for dual-layer OncoPrint.")
  }

  n_pat <- nrow(df)
  pat_ids <- as.character(df[[1]])
  resp_raw <- as.character(df[["Response"]])
  cohort_grp <- ifelse(grepl("PR|CR|Resp", resp_raw, ignore.case = TRUE) & !grepl("Non|SD|PD", resp_raw, ignore.case = TRUE),
                       "Responders", "Nonresponders")
  cohort_grp <- factor(cohort_grp, levels = c("Nonresponders", "Responders"))

  # Build alteration string matrix (genes x patients) combining class + HGVS subtype
  mat <- matrix("", nrow = length(genes), ncol = n_pat, dimnames = list(genes, pat_ids))
  is_true <- function(v) {
    if (is.logical(v)) return(!is.na(v) & v)
    s <- trimws(as.character(v))
    !is.na(v) & nzchar(s) & !(tolower(s) %in% c("false", "0", "no", "f", "na", "none", "nan"))
  }
  for (g in genes) {
    c_amp <- paste0(g, ": AMP")
    c_del <- paste0(g, ": HOMDEL")
    c_mut <- paste0(g, ": MUT")
    c_fus <- paste0(g, ": FUSION")
    v_amp <- if (c_amp %in% names(df)) is_true(df[[c_amp]]) else rep(FALSE, n_pat)
    v_del <- if (c_del %in% names(df)) is_true(df[[c_del]]) else rep(FALSE, n_pat)
    v_mut <- if (c_mut %in% names(df)) is_true(df[[c_mut]]) else rep(FALSE, n_pat)
    v_fus <- if (c_fus %in% names(df)) is_true(df[[c_fus]]) else rep(FALSE, n_pat)
    v_hgvs <- if (g %in% names(df)) df[[g]] else rep(NA, n_pat)

    for (j in seq_len(n_pat)) {
      toks <- character(0)
      if (v_amp[j]) toks <- c(toks, "Amplification")
      if (v_del[j]) toks <- c(toks, "Deep deletion")
      if (v_fus[j]) toks <- c(toks, "Fusion")
      if (v_mut[j]) toks <- c(toks, "Mutation")
      sub_t <- classify_hgvs_subtype(v_hgvs[j])
      if (length(sub_t) > 0) toks <- c(toks, sub_t)
      if (length(toks) > 0) mat[g, j] <- paste(unique(toks), collapse = ";")
    }
  }

  # Sort patients within each response split by gene alteration pattern (canonical OncoPrint waterfall)
  score_vec <- rep(0, n_pat)
  for (gi in seq_along(genes)) {
    has_alt <- nzchar(mat[genes[gi], ])
    score_vec <- score_vec + ifelse(has_alt, 2^(length(genes) - gi), 0)
  }
  ord <- order(cohort_grp, -score_vec, -suppressWarnings(as.numeric(df[["TMB"]])))
  mat <- mat[, ord, drop = FALSE]
  df_ord <- df[ord, , drop = FALSE]
  cohort_ord <- cohort_grp[ord]

  # Clinical annotation vectors (all 6 tracks!)
  age_v <- suppressWarnings(as.numeric(df_ord[["Age"]]))
  pack_v <- suppressWarnings(as.numeric(df_ord[["Pack Years"]]))
  les_v <- suppressWarnings(as.numeric(df_ord[["Num. Lesions"]]))
  pdl1_v <- suppressWarnings(as.numeric(df_ord[["PD-L1 Score"]]))
  tmb_v <- suppressWarnings(as.numeric(df_ord[["TMB"]]))
  resp_v <- ifelse(cohort_ord == "Responders", "Responders (PR/CR)", "Nonresponders (SD/PD)")

  # Perceptually restrained Nature Cancer editorial palettes
  font_fam <- if (exists("danqing_pick_font")) danqing_pick_font() else "Helvetica"
  gp_lbl <- grid::gpar(fontsize = 6.5, fontface = "plain", fontfamily = font_fam, col = "#1A1A1A")
  gp_gene <- grid::gpar(fontsize = 6.6, fontface = "italic", fontfamily = font_fam, col = "#1A1A1A")
  gp_hdr <- grid::gpar(fontsize = 7.0, fontface = "plain", fontfamily = font_fam, col = "#1A1A1A")
  gp_leg_t <- grid::gpar(fontsize = 5.6, fontface = "plain", fontfamily = font_fam, col = "#1A1A1A")
  gp_leg_l <- grid::gpar(fontsize = 5.2, fontface = "plain", fontfamily = font_fam, col = "#333333")

  col_resp <- c("Nonresponders (SD/PD)" = "#1D6FA5", "Responders (PR/CR)" = "#9BB7D4")
  col_age <- circlize::colorRamp2(c(35, 65, 95), c("#F7EFF4", "#D98CB3", "#8E1B56"))
  col_pack <- circlize::colorRamp2(c(0, 60, 165), c("#F2F3F5", "#8B9198", "#1F2328"))
  col_les <- circlize::colorRamp2(c(0, 2, 4), c("#FDF3D0", "#F2A541", "#C83E2B"))
  col_pdl1 <- circlize::colorRamp2(c(0, 50, 100), c("#F9ECEF", "#E68FA8", "#7A1044"))
  col_tmb <- circlize::colorRamp2(c(0, 30, 85), c("#EDF7F1", "#68B593", "#1A5E63"))

  ha_top <- ComplexHeatmap::HeatmapAnnotation(
    Response = resp_v,
    Age = age_v,
    `Pack-years` = pack_v,
    `No. lesions` = les_v,
    `PD-L1 score` = pdl1_v,
    TMB = tmb_v,
    col = list(
      Response = col_resp,
      Age = col_age,
      `Pack-years` = col_pack,
      `No. lesions` = col_les,
      `PD-L1 score` = col_pdl1,
      TMB = col_tmb
    ),
    na_col = "#ECEFF2",
    simple_anno_size = grid::unit(2.4, "mm"),
    gap = grid::unit(0.6, "mm"),
    annotation_name_side = "left",
    annotation_name_gp = gp_lbl,
    annotation_legend_param = list(
      Response = list(title = "", at = names(col_resp), labels = names(col_resp), labels_gp = gp_leg_l, grid_height = grid::unit(2.3, "mm"), grid_width = grid::unit(2.3, "mm")),
      Age = list(title = "Age", at = c(40, 60, 80), title_gp = gp_leg_t, labels_gp = gp_leg_l, legend_height = grid::unit(9.5, "mm"), grid_width = grid::unit(2.0, "mm")),
      `Pack-years` = list(title = "Pack-years", at = c(0, 50, 100, 150), title_gp = gp_leg_t, labels_gp = gp_leg_l, legend_height = grid::unit(9.5, "mm"), grid_width = grid::unit(2.0, "mm")),
      `No. lesions` = list(title = "No. lesions", at = c(0, 2, 4), title_gp = gp_leg_t, labels_gp = gp_leg_l, legend_height = grid::unit(9.5, "mm"), grid_width = grid::unit(2.0, "mm")),
      `PD-L1 score` = list(title = "PD-L1 score", at = c(0, 50, 100), title_gp = gp_leg_t, labels_gp = gp_leg_l, legend_height = grid::unit(9.5, "mm"), grid_width = grid::unit(2.0, "mm")),
      TMB = list(title = "TMB", at = c(0, 40, 80), title_gp = gp_leg_t, labels_gp = gp_leg_l, legend_height = grid::unit(9.5, "mm"), grid_width = grid::unit(2.0, "mm"))
    )
  )

  # Dual-layer alteration + mutation subtype colors and geometric drawing functions
  alt_cols <- c(
    "Amplification" = "#C83E37",
    "Deep deletion" = "#2E6EA5",
    "Mutation"      = "#7A8694",
    "Fusion"        = "#6E4B8E",
    "Missense"      = "#4C9689",
    "Truncating"    = "#1F2328",
    "Inframe"       = "#C47A38"
  )

  alter_fun <- list(
    background = function(x, y, w, h) {
      grid::grid.rect(x, y, w * 0.88, h * 0.86, gp = grid::gpar(fill = "#ECEFF2", col = NA))
    },
    Amplification = function(x, y, w, h) {
      grid::grid.rect(x, y, w * 0.88, h * 0.86, gp = grid::gpar(fill = alt_cols[["Amplification"]], col = NA))
    },
    `Deep deletion` = function(x, y, w, h) {
      grid::grid.rect(x, y, w * 0.88, h * 0.86, gp = grid::gpar(fill = alt_cols[["Deep deletion"]], col = NA))
    },
    Fusion = function(x, y, w, h) {
      grid::grid.rect(x, y, w * 0.88, h * 0.86, gp = grid::gpar(fill = alt_cols[["Fusion"]], col = NA))
    },
    Mutation = function(x, y, w, h) {
      grid::grid.rect(x, y, w * 0.88, h * 0.86, gp = grid::gpar(fill = alt_cols[["Mutation"]], col = NA))
    },
    Missense = function(x, y, w, h) {
      grid::grid.rect(x, y, w * 0.88, h * 0.34, gp = grid::gpar(fill = alt_cols[["Missense"]], col = NA))
    },
    Truncating = function(x, y, w, h) {
      grid::grid.rect(x, y, w * 0.88, h * 0.34, gp = grid::gpar(fill = alt_cols[["Truncating"]], col = NA))
    },
    Inframe = function(x, y, w, h) {
      grid::grid.rect(x, y, w * 0.88, h * 0.34, gp = grid::gpar(fill = alt_cols[["Inframe"]], col = NA))
    }
  )

  # Right-side stacked alteration barplot (primary classes only) + exact % label
  pct_altered <- round(100 * apply(mat, 1, function(r) sum(nzchar(r))) / n_pat)
  cnt_mat <- cbind(
    Amplification = apply(mat, 1, function(r) sum(grepl("Amplification", r))),
    `Deep deletion` = apply(mat, 1, function(r) sum(grepl("Deep deletion", r))),
    Fusion = apply(mat, 1, function(r) sum(grepl("Fusion", r))),
    Mutation = apply(mat, 1, function(r) sum(grepl("Mutation", r) & !grepl("Amplification|Deep deletion|Fusion", r)))
  )
  ha_right <- ComplexHeatmap::rowAnnotation(
    pct = ComplexHeatmap::anno_text(
      paste0(pct_altered, "%"),
      gp = grid::gpar(fontsize = 6.0, fontfamily = font_fam, col = "#1A1A1A"),
      just = "right",
      location = grid::unit(1, "npc")
    ),
    `No. of\nalterations` = ComplexHeatmap::anno_barplot(
      cnt_mat,
      gp = grid::gpar(fill = alt_cols[colnames(cnt_mat)], col = NA),
      bar_width = 0.65,
      border = FALSE,
      axis_param = list(gp = grid::gpar(fontsize = 5.8, fontfamily = font_fam, col = "#1A1A1A"), at = c(0, 20, 40), labels = c("0", "20", "40")),
      width = grid::unit(14, "mm")
    ),
    annotation_name_gp = gp_lbl,
    annotation_name_rot = 0,
    gap = grid::unit(1.2, "mm")
  )

  # Only pass colors/legends for alteration types actually observed in mat
  obs_types <- unique(unlist(strsplit(mat[nzchar(mat)], ";")))
  obs_cols <- alt_cols[names(alt_cols) %in% obs_types]

  ht <- ComplexHeatmap::oncoPrint(
    mat,
    alter_fun = alter_fun,
    alter_fun_is_vectorized = TRUE,
    col = obs_cols,
    column_split = cohort_ord,
    column_gap = grid::unit(2.2, "mm"),
    column_title = c("Nonresponders", "Responders"),
    column_title_gp = gp_hdr,
    row_order = seq_along(genes),
    column_order = seq_len(n_pat),
    remove_empty_columns = FALSE,
    remove_empty_rows = FALSE,
    show_pct = FALSE,
    row_names_side = "left",
    row_names_gp = gp_gene,
    top_annotation = ha_top,
    right_annotation = ha_right,
    heatmap_legend_param = list(
      title = "Alterations / Subtypes",
      at = names(obs_cols),
      labels = names(obs_cols),
      title_gp = gp_leg_t,
      labels_gp = gp_leg_l,
      nrow = 4,
      grid_height = grid::unit(2.2, "mm"),
      grid_width = grid::unit(2.2, "mm")
    )
  )

  out_dir <- dirname(out_prefix)
  if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  pdf_file <- paste0(out_prefix, ".pdf")
  png_file <- paste0(out_prefix, ".png")
  w_in <- width_mm / 25.4
  h_in <- height_mm / 25.4

  draw_all <- function() {
    ComplexHeatmap::draw(
      ht,
      heatmap_legend_side = "bottom",
      annotation_legend_side = "bottom",
      merge_legends = TRUE,
      padding = grid::unit(c(1.5, 4.0, 2.5, 2.0), "mm")
    )
    if (!is.null(panel_tag) && nzchar(panel_tag)) {
      grid::grid.text(
        panel_tag,
        x = grid::unit(1.5, "mm"),
        y = grid::unit(1, "npc") - grid::unit(1.8, "mm"),
        just = c("left", "top"),
        gp = grid::gpar(fontsize = 9.0, fontface = "bold", fontfamily = font_fam, col = "#1A1A1A")
      )
    }
  }

  grDevices::cairo_pdf(file = pdf_file, width = w_in, height = h_in, bg = "#FFFFFF", family = font_fam)
  draw_all()
  grDevices::dev.off()

  svg_file <- paste0(out_prefix, ".svg")
  grDevices::svg(filename = svg_file, width = w_in, height = h_in, bg = "#FFFFFF", family = font_fam)
  draw_all()
  grDevices::dev.off()

  if (requireNamespace("ragg", quietly = TRUE)) {
    ragg::agg_png(filename = png_file, width = w_in, height = h_in, units = "in", res = dpi, background = "#FFFFFF")
    draw_all()
    grDevices::dev.off()
  } else {
    grDevices::png(filename = png_file, width = w_in, height = h_in, units = "in", res = dpi, bg = "#FFFFFF")
    draw_all()
    grDevices::dev.off()
  }

  cat(sprintf("OK: %s | %s (n=%d patients, %d genes, %.0fx%.0f mm)\n", pdf_file, png_file, n_pat, length(genes), width_mm, height_mm))
}

if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) < 2) {
    stop("Usage: Rscript oncoprint_clinical_trackstack.R <input.xlsx|csv> <out_prefix> [sheet_name] [panel_tag]")
  }
  sheet <- if (length(args) >= 3) args[3] else "1A"
  ptag  <- if (length(args) >= 4) args[4] else "a"
  render_oncoprint_trackstack(args[1], args[2], sheet_name = sheet, panel_tag = ptag)
}
