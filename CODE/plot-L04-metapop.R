# Lecture 4 figure generation script (Part 2: Case Study 6 metapopulation).
# Visualises spatial epidemic propagation along the 5-patch Southern Rift Valley
# road corridor (Addis Ababa <-> Hawassa <-> Wolaita Sodo <-> Arba Minch <-> Jinka).
#
# Run from the repository root:
#   Rscript CODE/plot-L04-metapop.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

build_plot_L04_metapop <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L04-rift-valley-trajectories.csv"), show_col_types = FALSE) %>%
    mutate(
      city_key = paste0("p", patch_id),
      regime_key = ifelse(local_R0 > 1.0, "source", "sink")
    )

  city_meta <- df %>%
    distinct(patch_id, city_key, city, elevation_m, local_R0) %>%
    arrange(patch_id)
  df$city_key <- factor(df$city_key, levels = city_meta$city_key)
  df$regime_key <- factor(df$regime_key, levels = c("source", "sink"))

  city_labels <- as.expression(lapply(seq_len(nrow(city_meta)), function(idx) {
    bquote(paste(
      .(city_meta$city[idx]), " (", .(city_meta$elevation_m[idx]), " m, ",
      italic(R)[0] == .(sprintf("%.2f", city_meta$local_R0[idx])), ")"
    ))
  }))
  regime_labels <- c(
    expression(paste("Source patch (local ", italic(R)[0] > 1, ")")),
    expression(paste("Highland sink (local ", italic(R)[0] < 1, ", spillover only)"))
  )

  ggplot(df, aes(x = day, y = prevalence_per_1000, colour = city_key, linetype = regime_key)) +
    geom_line(linewidth = 1.18) +
    scale_colour_manual(
      breaks = city_meta$city_key,
      values = unname(course_cols[c("slate", "orange", "purple", "vermilion", "skyblue")]),
      labels = city_labels
    ) +
    scale_linetype_manual(
      breaks = c("source", "sink"),
      values = c("source" = "solid", "sink" = "dashed"),
      labels = regime_labels
    ) +
    labs(
      title = "Illustrative spatial spillover from Arba Minch and Jinka along the Rift Valley",
      x = expression(bold(paste("Time since lowland seeding ", italic(t), " (days)"))),
      y = "Prevalence per 1,000 residents",
      colour = NULL,
      linetype = NULL
    ) +
    guides(
      colour = guide_legend(nrow = 2),
      linetype = guide_legend(nrow = 1)
    ) +
    theme_course(base_size = 11.5, use_title = use_title)
}

if (sys.nframe() == 0L) {
  figs_dir <- file.path(repo_root, "FIGS")
  save_course_plot(build_plot_L04_metapop(use_title = TRUE), "L04-rift-valley-metapop", figs_dir = figs_dir)
  cat("Saved Lecture 4 Case Study 6 figure in FIGS/\n")
}
