# Unified R visual base for Danqing upstream CNS high-order recipes (V-Deep Print Physics)
# Compatible with ggplot2 + ComplexHeatmap + circlize + patchwork + ragg + cairo_pdf.
# Enforces Helvetica Neue / Arial typography, physical mm print dimensions, Regular axis titles,
# 0.4 pt hairlines, OKLCH editorial restraint, and lossless vector export.

DANQING_MM_PER_IN <- 25.4
DANQING_GRID_MM <- c(single = 89, one_half = 120, double = 180)

DANQING_SEMANTIC_PALETTE <- c(
  up_highlight   = "#D64045",
  down_highlight = "#2B59C3",
  neutral_bg     = "#CBD5E1",
  accent_1       = "#2A9D8F",
  accent_2       = "#E9C46A",
  accent_3       = "#7B2CBF",
  accent_4       = "#F4A261",
  ink_paper      = "#000000",
  ink_ppt        = "#1E293B",
  secondary_axis = "#64748B",
  zebra_band     = "#F4F6F8"
)

DANQING_NATURE_PALETTE <- c(
  steel_blue   = "#3B719F",
  crimson      = "#B8322A",
  sage_teal    = "#4C9689",
  ochre        = "#C69749",
  slate_violet = "#7D6BA8",
  coral        = "#D47A6A",
  neutral_slot = "#E8ECF0",
  ink          = "#1A1A1A",
  secondary    = "#59636E"
)

DANQING_CELL_PALETTE <- c(
  steel_blue   = "#2F6690",
  crimson      = "#C43E3E",
  sage_teal    = "#2E8B7D",
  ochre        = "#D49A3A",
  slate_violet = "#6F5CA8",
  coral        = "#E07A5F",
  neutral_slot = "#E6EBF0",
  ink          = "#141414",
  secondary    = "#59636E"
)

danqing_pick_font <- function() {
  # "Helvetica" is natively registered in both macOS Cairo/ragg AND R PostScript text-bounds database
  "Helvetica"
}

danqing_sci_p <- function(p) {
  if (is.na(p) || !is.finite(p)) return("NA")
  if (p < 1e-3) {
    ex <- floor(log10(p))
    mant <- p / (10^ex)
    if (mant >= 9.95) { mant <- 1.0; ex <- ex + 1 }
    return(bquote(italic(P) == .(sprintf("%.2f", mant)) %*% 10^.(ex)))
  }
  if (p < 0.01) return(bquote(italic(P) == .(sprintf("%.4f", p))))
  bquote(italic(P) == .(sprintf("%.3f", p)))
}

theme_danqing_nature <- function(base_size = 7.2, base_family = danqing_pick_font()) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("Package 'ggplot2' is required for theme_danqing_nature().")
  }
  ink <- DANQING_NATURE_PALETTE[["ink"]]
  ggplot2::theme_classic(base_size = base_size, base_family = base_family) +
    ggplot2::theme(
      plot.title = ggplot2::element_text(size = base_size + 0.8, face = "plain", colour = ink, hjust = 0, margin = ggplot2::margin(b = 3)),
      plot.subtitle = ggplot2::element_blank(),
      plot.caption = ggplot2::element_blank(),
      plot.tag = ggplot2::element_text(size = base_size + 1.8, face = "bold", colour = ink),
      axis.title = ggplot2::element_text(size = base_size + 0.5, face = "plain", colour = ink),
      axis.text = ggplot2::element_text(size = base_size, face = "plain", colour = ink),
      axis.line = ggplot2::element_line(colour = ink, linewidth = 0.35),
      axis.ticks = ggplot2::element_line(colour = ink, linewidth = 0.35),
      axis.ticks.length = grid::unit(1.1, "mm"),
      legend.title = ggplot2::element_text(size = base_size, face = "plain", colour = ink),
      legend.text = ggplot2::element_text(size = base_size - 0.2, face = "plain", colour = ink),
      legend.background = ggplot2::element_blank(),
      legend.key = ggplot2::element_blank(),
      panel.grid = ggplot2::element_blank(),
      panel.background = ggplot2::element_rect(fill = "#FFFFFF", colour = NA),
      plot.background = ggplot2::element_rect(fill = "#FFFFFF", colour = NA),
      strip.background = ggplot2::element_blank(),
      strip.text = ggplot2::element_text(size = base_size + 0.3, face = "plain", colour = ink)
    )
}

theme_danqing <- function(mode = c("paper", "ppt"), base_family = danqing_pick_font()) {
  mode <- match.arg(mode)
  if (identical(mode, "paper")) {
    return(theme_danqing_nature(base_size = 7.4, base_family = base_family))
  }
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("Package 'ggplot2' is required for theme_danqing().")
  }
  ink <- DANQING_SEMANTIC_PALETTE[["ink_ppt"]]
  ggplot2::theme_classic(base_size = 11.2, base_family = base_family) +
    ggplot2::theme(
      plot.title = ggplot2::element_text(size = 15.0, face = "bold", colour = ink, hjust = 0, margin = ggplot2::margin(b = 4)),
      plot.subtitle = ggplot2::element_text(
        size = 10.5, face = "plain", colour = DANQING_SEMANTIC_PALETTE[["secondary_axis"]],
        hjust = 0, margin = ggplot2::margin(b = 6)
      ),
      plot.caption = ggplot2::element_blank(),
      axis.title = ggplot2::element_text(size = 13.0, face = "bold", colour = ink),
      axis.text = ggplot2::element_text(size = 11.2, face = "plain", colour = ink),
      axis.line = ggplot2::element_line(colour = ink, linewidth = 0.65),
      axis.ticks = ggplot2::element_line(colour = ink, linewidth = 0.65),
      legend.title = ggplot2::element_text(size = 10.8, face = "bold", colour = ink),
      legend.text = ggplot2::element_text(size = 10.8, face = "plain", colour = ink),
      legend.background = ggplot2::element_blank(),
      legend.key = ggplot2::element_blank(),
      panel.grid = ggplot2::element_blank(),
      panel.background = ggplot2::element_rect(fill = "#FFFFFF", colour = NA),
      plot.background = ggplot2::element_rect(fill = "#FFFFFF", colour = NA),
      strip.background = ggplot2::element_blank(),
      strip.text = ggplot2::element_text(size = 12.0, face = "bold", colour = ink)
    )
}

danqing_ch_gpar <- function(fontsize = 6.5, fontface = "plain", col = "#1A1A1A") {
  grid::gpar(fontsize = fontsize, fontface = fontface, fontfamily = danqing_pick_font(), col = col)
}

scale_color_danqing_semantic <- function(...) {
  vals <- unname(DANQING_SEMANTIC_PALETTE[c(
    "up_highlight", "down_highlight", "accent_1", "accent_2", "accent_3", "accent_4", "neutral_bg"
  )])
  ggplot2::scale_color_manual(values = vals, ...)
}

scale_fill_danqing_semantic <- function(...) {
  vals <- unname(DANQING_SEMANTIC_PALETTE[c(
    "up_highlight", "down_highlight", "accent_1", "accent_2", "accent_3", "accent_4", "neutral_bg"
  )])
  ggplot2::scale_fill_manual(values = vals, ...)
}

.danqing_json_escape <- function(x) {
  s <- as.character(x)
  s <- gsub("\\\\", "\\\\\\\\", s)
  s <- gsub("\"", "\\\\\"", s)
  s <- gsub("\n", "\\\\n", s)
  s
}

export_danqing_recipe <- function(
  plot_obj,
  out_prefix,
  mode = c("paper", "ppt"),
  width = NULL,
  height = NULL,
  width_mm = NULL,
  height_mm = NULL,
  dpi = 300,
  transparent = FALSE,
  recipe_id = "custom_r_recipe",
  semantic_colors_used = c("up_highlight", "down_highlight", "neutral_bg")
) {
  mode <- match.arg(mode)
  if (!is.null(width_mm))  width  <- as.numeric(width_mm) / DANQING_MM_PER_IN
  if (!is.null(height_mm)) height <- as.numeric(height_mm) / DANQING_MM_PER_IN
  if (is.null(width))  width  <- if (mode == "ppt") 10.0 else (89.0 / DANQING_MM_PER_IN)
  if (is.null(height)) height <- if (mode == "ppt") 5.625 else (68.0 / DANQING_MM_PER_IN)

  out_dir <- dirname(out_prefix)
  if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

  pdf_file  <- paste0(out_prefix, ".pdf")
  svg_file  <- paste0(out_prefix, ".svg")
  png_file  <- paste0(out_prefix, ".png")
  meta_file <- paste0(out_prefix, ".meta.json")

  # 1. Editable vector PDF (cairo_pdf embeds Helvetica Neue / Arial + full Unicode cleanly)
  grDevices::cairo_pdf(file = pdf_file, width = width, height = height, bg = "#FFFFFF", family = danqing_pick_font())
  print(plot_obj)
  grDevices::dev.off()

  # 2. Editable vector SVG
  if (requireNamespace("svglite", quietly = TRUE)) {
    svglite::svglite(file = svg_file, width = width, height = height, bg = "#FFFFFF")
  } else {
    grDevices::svg(filename = svg_file, width = width, height = height, bg = "#FFFFFF")
  }
  print(plot_obj)
  grDevices::dev.off()

  # 3. 300 DPI PNG via ragg (crisp subpixel antialiasing + macOS Helvetica Neue)
  is_trans <- isTRUE(transparent) && identical(mode, "ppt")
  bg_png <- if (is_trans) "transparent" else "#FFFFFF"
  if (requireNamespace("ragg", quietly = TRUE)) {
    ragg::agg_png(filename = png_file, width = width, height = height, units = "in", res = dpi, background = bg_png)
    print(plot_obj)
    grDevices::dev.off()
  } else {
    ggplot2::ggsave(filename = png_file, plot = plot_obj, width = width, height = height, units = "in", dpi = dpi, bg = bg_png)
  }

  # 4. Companion .meta.json
  hex_pairs <- vapply(
    semantic_colors_used,
    function(k) {
      v <- if (k %in% names(DANQING_SEMANTIC_PALETTE)) DANQING_SEMANTIC_PALETTE[[k]] else "#CBD5E1"
      sprintf('    "%s": "%s"', .danqing_json_escape(k), .danqing_json_escape(v))
    },
    character(1)
  )
  meta_lines <- c(
    "{",
    '  "schema_version": "danqing.recipe_output.v1.0",',
    sprintf('  "recipe_id": "%s",', .danqing_json_escape(recipe_id)),
    sprintf('  "mode": "%s",', .danqing_json_escape(mode)),
    '  "language": "r",',
    sprintf('  "figure_size_in": [%.3f, %.3f],', as.numeric(width), as.numeric(height)),
    sprintf('  "figure_size_mm": [%.1f, %.1f],', as.numeric(width * DANQING_MM_PER_IN), as.numeric(height * DANQING_MM_PER_IN)),
    sprintf('  "transparent_png": %s,', if (is_trans) "true" else "false"),
    '  "placeholder_hex_map": {',
    paste(hex_pairs, collapse = ",\n"),
    "  },",
    '  "outputs": {',
    sprintf('    "pdf": "%s",', .danqing_json_escape(basename(pdf_file))),
    sprintf('    "svg": "%s",', .danqing_json_escape(basename(svg_file))),
    sprintf('    "png": "%s",', .danqing_json_escape(basename(png_file))),
    sprintf('    "meta": "%s"', .danqing_json_escape(basename(meta_file))),
    "  },",
    '  "danqing_post_pipeline": ["recolor", "compile-layout", "audit"]',
    "}"
  )
  writeLines(meta_lines, con = meta_file, useBytes = TRUE)
  invisible(list(pdf = pdf_file, svg = svg_file, png = png_file, meta = meta_file))
}
