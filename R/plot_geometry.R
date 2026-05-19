#!/usr/bin/env Rscript
# plot_geometry.R — publication-style plots from banana-roll --export-csv
#
# Usage:
#   Rscript plot_geometry.R data.csv out_prefix "Protein title"
#
# Or edit the CONFIG block below and source() in RStudio / Positron.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 2) {
  data_file   <- args[1]
  out_prefix  <- args[2]
  title_label <- if (length(args) >= 3) args[3] else basename(data_file)
} else {
  data_file   <- "plot_data.csv"
  out_prefix  <- "solenoid"
  title_label <- "LRR solenoid"
}

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(readr)
})

if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
  ctx <- rstudioapi::getActiveDocumentContext()$path
  if (nzchar(ctx)) setwd(dirname(normalizePath(ctx)))
}

if (!file.exists(data_file)) {
  stop("Missing ", data_file, ". Run: banana-roll model.cif ... --export-csv ", data_file)
}

df <- read_csv(data_file, show_col_types = FALSE)
names(df)[names(df) == "repeat"] <- "repeat_idx"
df <- df %>%
  mutate(
    repeat_idx = as.integer(repeat_idx),
    resnum = as.integer(resnum),
    across(c(pc1, pc2, curvature_deg, axial_rise_A, chord_A, tilt_theta_deg),
           as.numeric)
  )

rise_df <- df %>% filter(!is.na(axial_rise_A))
if (nrow(rise_df) == 0) stop("No axial_rise_A values in CSV.")

rise_mean  <- mean(rise_df$axial_rise_A, na.rm = TRUE)
chord_mean <- mean(rise_df$chord_A, na.rm = TRUE)
curv_max   <- max(df$curvature_deg, na.rm = TRUE)
has_tilt   <- "tilt_theta_deg" in names(df) && any(!is.na(df$tilt_theta_deg))

tilt_slope_per_repeat <- NA_real_
tilt_line_df <- NULL
if (has_tilt) {
  tilt_slope_per_repeat <- coef(lm(tilt_theta_deg ~ I(repeat_idx - 1), data = df))[2]
  tilt_intercept <- mean(df$tilt_theta_deg - tilt_slope_per_repeat * (df$repeat_idx - 1),
                         na.rm = TRUE)
  tilt_line_df <- df %>%
    distinct(repeat_idx) %>%
    arrange(repeat_idx) %>%
    mutate(tilt_line = tilt_intercept + tilt_slope_per_repeat * (repeat_idx - 1))
}

theme_pub <- theme_minimal(base_size = 13) +
  theme(panel.grid.minor = element_blank(), panel.grid.major = element_blank())

curv_fill <- scale_fill_distiller(
  palette = "RdYlGn", direction = -1, name = "Curvature\n(deg)",
  limits = c(0, max(15, curv_max, na.rm = TRUE))
)

# Plot 1: chord + axial rise
p_rise <- ggplot(rise_df, aes(x = factor(repeat_idx))) +
  geom_col(aes(y = chord_A, fill = "Chord"), alpha = 0.95, width = 0.72, colour = NA) +
  geom_col(aes(y = axial_rise_A, fill = "Axial rise"), alpha = 0.95, width = 0.72, colour = NA) +
  scale_fill_manual(name = NULL,
                  values = c("Chord" = "#9ECAE9", "Axial rise" = "#185FA5")) +
  geom_hline(yintercept = rise_mean, linetype = "dashed", colour = "grey30", linewidth = 0.4) +
  labs(
    title = "Axial rise and chord per repeat",
    subtitle = title_label,
    x = "Repeat unit (step i -> i + 1)",
    y = "Distance (A)"
  ) +
  theme_pub +
  theme(legend.position = c(0.98, 0.98), legend.justification = c(1, 1)) +
  coord_cartesian(ylim = c(0, max(rise_df$chord_A, na.rm = TRUE) * 1.12))

ggsave(paste0(out_prefix, "_axial_rise.pdf"), p_rise, width = 7, height = 4)
ggsave(paste0(out_prefix, "_axial_rise.png"), p_rise, width = 7, height = 4, dpi = 300)
message("Saved: ", out_prefix, "_axial_rise.{pdf,png}")

# Plot 2: tilt coloured by curvature (optional)
if (has_tilt) {
  p_tilt <- ggplot(df, aes(x = factor(repeat_idx), y = tilt_theta_deg, fill = curvature_deg)) +
    geom_col(width = 0.72, colour = "grey25", linewidth = 0.2) +
    geom_hline(yintercept = 0, colour = "grey40", linewidth = 0.35) +
    geom_line(
      data = tilt_line_df,
      aes(x = factor(repeat_idx), y = tilt_line, group = 1),
      inherit.aes = FALSE,
      colour = "grey15", linewidth = 0.55, linetype = "dashed"
    ) +
    curv_fill +
    labs(
      title = expression("Beta-sheet tilt " * theta * " per repeat"),
      subtitle = paste0(title_label, "  |  bar fill = curvature at anchor"),
      x = "Repeat unit",
      y = expression("Tilt " * theta * " (deg)")
    ) +
    theme_pub +
    theme(legend.position = "right")

  if (!is.na(tilt_slope_per_repeat)) {
    p_tilt <- p_tilt + annotate(
      "text", x = Inf, y = Inf,
      label = sprintf("Delta theta / Delta N = %.2f deg/repeat", tilt_slope_per_repeat),
      hjust = 1.05, vjust = 1.4, size = 3.5, colour = "grey20"
    )
  }

  ggsave(paste0(out_prefix, "_tilt_curvature.pdf"), p_tilt, width = 7.5, height = 4.5)
  ggsave(paste0(out_prefix, "_tilt_curvature.png"), p_tilt, width = 7.5, height = 4.5, dpi = 300)
  message("Saved: ", out_prefix, "_tilt_curvature.{pdf,png}")
}
