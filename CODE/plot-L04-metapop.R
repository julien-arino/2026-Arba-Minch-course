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
      city_label = sprintf("%s (%d m, R0 = %.2f)", city, elevation_m, local_R0),
      regime = ifelse(local_R0 > 1.0, "Source patch (local R0 > 1)", "Highland sink (local R0 < 1, spillover only)")
    )

  ordered_labels <- df %>%
    distinct(patch_id, city_label) %>%
    arrange(patch_id) %>%
    pull(city_label)
  df$city_label <- factor(df$city_label, levels = ordered_labels)

  ggplot(df, aes(x = day, y = prevalence_per_1000, colour = city_label, linetype = regime)) +
    geom_line(linewidth = 1.18) +
    scale_colour_manual(values = unname(course_cols[c("slate", "orange", "purple", "vermilion", "skyblue")])) +
    scale_linetype_manual(values = c(
      "Source patch (local R0 > 1)" = "solid",
      "Highland sink (local R0 < 1, spillover only)" = "dashed"
    )) +
    labs(
      title = "Illustrative spatial spillover from Arba Minch and Jinka along the Rift Valley",
      x = "Time since lowland seeding (days)",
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
