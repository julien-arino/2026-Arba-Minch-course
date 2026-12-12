# Lecture 3 figure generation script.
# Builds five presentation and standalone ggplot2 figures covering WHO Ethiopia
# malaria trends, Arba Minch kebele burden, deterministic bulletin auditing,
# annual-vs-daily demographic unit errors and SVIWR cholera vaccination contours.
#
# Run from the repository root:
#   Rscript CODE/plot-L03-surveillance.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

# 1. WHO Global Health Observatory malaria resurgence in Ethiopia (2000-2024)
build_plot_L03_who_malaria <- function(data_dir = file.path(repo_root, "DATA"), use_title = TRUE) {
  df <- read_csv(file.path(data_dir, "who-gho-ethiopia-malaria.csv"), show_col_types = FALSE) %>%
    mutate(est_millions = estimated_cases / 1e6, conf_millions = confirmed_cases / 1e6)

  ggplot(df, aes(x = year)) +
    geom_ribbon(aes(ymin = 0, ymax = est_millions), fill = course_cols[["skyblue"]], alpha = 0.16) +
    geom_line(aes(y = est_millions, colour = "WHO estimated total cases"), linewidth = 1.2) +
    geom_point(aes(y = est_millions, colour = "WHO estimated total cases"), size = 2.4) +
    geom_line(
      data = filter(df, !is.na(conf_millions)),
      aes(y = conf_millions, colour = "Laboratory-confirmed cases"),
      linewidth = 1.15, linetype = "dashed"
    ) +
    geom_point(
      data = filter(df, !is.na(conf_millions)),
      aes(y = conf_millions, colour = "Laboratory-confirmed cases"),
      size = 2.4
    ) +
    geom_vline(xintercept = 2020, linetype = "dotted", colour = "#475569", linewidth = 0.7) +
    annotate("text", x = 2019.7, y = 11.8, label = "Jan 2020 paper", hjust = 1, size = 3.6, colour = "#334155") +
    scale_colour_manual(values = c(
      "WHO estimated total cases" = course_cols[["skyblue"]],
      "Laboratory-confirmed cases" = course_cols[["vermilion"]]
    )) +
    labs(
      title = "Malaria cases in Ethiopia from WHO Global Health Observatory (2000-2024)",
      x = "Year",
      y = "Annual malaria cases (millions)",
      colour = NULL
    ) +
    theme_course(base_size = 13, use_title = use_title)
}

# 2. Kebele-level malaria burden in Arba Minch Town (Dana et al., 2026, Table 4)
build_plot_L03_kebele_burden <- function(data_dir = file.path(repo_root, "DATA"), use_title = TRUE) {
  df <- read_csv(file.path(data_dir, "arba-minch-kebele-summary.csv"), show_col_types = FALSE) %>%
    arrange(confirmed_cases) %>%
    mutate(kebele = factor(kebele, levels = kebele))

  ggplot(df, aes(x = kebele, y = confirmed_cases)) +
    geom_col(width = 0.66, fill = course_cols[["vermilion"]]) +
    geom_text(
      aes(
        label = sprintf(
          "%d cases | AR: %.1f / 1000 (SPR %.0f%%)",
          confirmed_cases, attack_rate_per_1000, slide_positivity_pct
        )
      ),
      hjust = -0.05, size = 3.4, fontface = "bold", colour = "#1E293B"
    ) +
    coord_flip(ylim = c(0, 1800)) +
    labs(
      title = "Confirmed malaria cases across the six kebeles of Arba Minch Town (Dana et al., 2026)",
      x = "Kebele in Arba Minch Town",
      y = "Confirmed malaria cases (RDT or microscopy, Oct 2022 - Dec 2023)"
    ) +
    theme_course(base_size = 13, use_title = use_title)
}

# 3. Deterministic conservation audit of schema-extracted weekly bulletins
build_plot_L03_bulletin_audit <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L03-extracted-bulletins.csv"), show_col_types = FALSE) %>%
    mutate(
      species_total = pf_cases + pv_cases,
      status_label = ifelse(
        audit_passed,
        "Passed conservation checks",
        "Flagged by species-sum or cumulative-step invariant"
      )
    )

  ggplot(df, aes(x = epi_week)) +
    geom_col(aes(y = confirmed_cases, fill = status_label), width = 0.66) +
    geom_point(aes(y = species_total, shape = "species_sum"), size = 3.6, colour = "#0F172A") +
    geom_segment(
      data = filter(df, !species_sum_ok),
      aes(x = epi_week, xend = epi_week, y = confirmed_cases, yend = species_total + 45),
      colour = course_cols[["vermilion"]], linewidth = 0.9
    ) +
    annotate(
      "text", x = 6.2, y = 458,
      label = 'atop(bold(paste("W06: 249 + 113 = ", bold("362") != bold("352"))), bold("W06-W07: (-10, +10) cumulative jump"))',
      parse = TRUE, colour = course_cols[["vermilion"]], size = 3.5
    ) +
    scale_x_continuous(breaks = df$epi_week, labels = paste0("W0", df$epi_week)) +
    scale_fill_manual(values = c(
      "Passed conservation checks" = course_cols[["green"]],
      "Flagged by species-sum or cumulative-step invariant" = course_cols[["vermilion"]]
    )) +
    scale_shape_manual(
      breaks = "species_sum",
      values = c("species_sum" = 18),
      labels = c(expression(paste("Species sum ", italic(I)[Pf] + italic(I)[Pv])))
    ) +
    labs(
      title = "Deterministic conservation checks catch tally errors inside valid JSON",
      x = "Epidemiological week of 2023 (Arba Minch Town)",
      y = "Weekly confirmed malaria cases",
      fill = NULL,
      shape = NULL
    ) +
    theme_course(base_size = 12.5, use_title = use_title)
}

# 4. Consequence of plugging raw World Bank per-1000-per-year rates into daily ODEs
build_plot_L03_unit_trap <- function(data_dir = file.path(repo_root, "DATA"), use_title = TRUE) {
  wb <- read_csv(file.path(data_dir, "world-bank-ethiopia-demography.csv"), show_col_types = FALSE) %>%
    filter(year == 2024)
  b_raw <- wb$crude_birth_rate_per_1000[1]   # 31.47 per 1,000 / year
  d_raw <- wb$crude_death_rate_per_1000[1]   # 5.80 per 1,000 / year

  days <- seq(0, 60, by = 0.5)
  N0 <- 192043
  # Correct daily conversion: divide by (1000 * 365)
  b_day <- b_raw / (1000 * 365)
  d_day <- d_raw / (1000 * 365)
  N_correct <- N0 * exp((b_day - d_day) * days)
  # Classic LLM unit blunder: dividing by 1,000 (annual proportion) and forgetting / 365
  b_wrong <- b_raw / 1000
  d_wrong <- d_raw / 1000
  N_wrong <- N0 * exp((b_wrong - d_wrong) * days)

  model_keys <- c("daily_correct", "annual_wrong")
  model_labels <- c(
    expression(paste("Correct daily rate: ", (italic(b) - italic(d)) / (1000 %*% 365), " ", day^{-1})),
    expression(paste("Unconverted annual proportion: ", (italic(b) - italic(d)) / 1000, " applied per day"))
  )

  df <- bind_rows(
    tibble(day = days, pop_thousands = N_correct / 1000, model = model_keys[1]),
    tibble(day = days, pop_thousands = N_wrong / 1000, model = model_keys[2])
  ) %>%
    mutate(model = factor(model, levels = model_keys))

  ggplot(df, aes(x = day, y = pop_thousands, colour = model, linetype = model)) +
    geom_line(linewidth = 1.2) +
    scale_colour_manual(breaks = model_keys, values = unname(course_cols[c("green", "vermilion")]), labels = model_labels) +
    scale_linetype_manual(breaks = model_keys, values = c("solid", "dashed"), labels = model_labels) +
    labs(
      title = "Dimensional error: applying annual demographic proportions at daily ODE steps",
      x = expression(bold(paste("Simulation time ", italic(t), " (days)"))),
      y = expression(bold(paste("Host population ", italic(N)(italic(t)), " (thousands)"))),
      colour = NULL,
      linetype = NULL
    ) +
    guides(colour = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2)) +
    theme_course(base_size = 12.5, use_title = use_title)
}

# 5. Control reproduction number R_c(nu, delta) contours for Ethiopian SVIWR cholera
build_plot_L03_cholera_contours <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L03-siwr-vaccination-surface.csv"), show_col_types = FALSE)

  ggplot(df, aes(x = 100 * nu_per_day, y = delta_per_day, z = R_c)) +
    geom_raster(aes(fill = R_c), interpolate = TRUE) +
    geom_contour(breaks = c(0.8, 1.0, 1.25, 1.5, 2.0), colour = "white", linewidth = 0.55, alpha = 0.85) +
    geom_contour(breaks = 1.0, colour = "#0F172A", linewidth = 1.35) +
    annotate(
      "label", x = 0.72, y = 0.46,
      label = 'atop(bold(paste("Elimination regime: ", italic(R)[italic(c)] < 1)), bold("(combined OCV + safe water)"))',
      parse = TRUE, fill = "white", colour = "#0F172A", size = 3.6
    ) +
    annotate(
      "label", x = 0.22, y = 0.24,
      label = 'atop(bold("Endemic / outbreak regime:"), bold(italic(R)[italic(c)] > 1))',
      parse = TRUE, fill = "white", colour = course_cols[["vermilion"]], size = 3.6
    ) +
    scale_fill_gradient2(
      low = course_cols[["green"]],
      mid = "#FEF9C3",
      high = course_cols[["vermilion"]],
      midpoint = 1.0
    ) +
    labs(
      title = expression(bold(paste("Control reproduction number ", italic(R)[italic(c)](nu, delta), " for SVIWR cholera (illustrative parameters)"))),
      x = expression(bold(paste("Daily oral cholera vaccination rate ", nu, " (% of susceptibles per day)"))),
      y = expression(bold(paste("Aquatic clearance rate ", delta, " (", day^{-1}, ")"))),
      fill = expression(bold(italic(R)[italic(c)]))
    ) +
    theme_course(base_size = 12.5, use_title = use_title)
}

# 6. Real-world ProMED-mail Ethiopia malaria timeline (2023-2024) vs WHO 2024 benchmarks
build_plot_L03_promed_timeline <- function(
    output_dir = file.path(repo_root, "OUTPUT"),
    data_dir = file.path(repo_root, "DATA"),
    use_title = TRUE) {
  pm <- read_csv(file.path(output_dir, "L03-promed-ethiopia-malaria.csv"), show_col_types = FALSE) %>%
    mutate(
      date = as.Date(date_iso),
      cases_num = suppressWarnings(as.numeric(reported_cases)),
      cases_millions = cases_num / 1e6
    )

  who_2024 <- read_csv(file.path(data_dir, "who-gho-ethiopia-malaria.csv"), show_col_types = FALSE) %>%
    filter(year == 2024)
  who_conf_m <- who_2024$confirmed_cases[1] / 1e6
  who_est_m <- who_2024$estimated_cases[1] / 1e6

  # Audited national cumulative points (grounded, non-duplicate)
  nat_unique <- pm %>%
    filter(scope == "national", !is_duplicate, numbers_grounded, !is.na(cases_millions)) %>%
    mutate(
      year_grp = format(date, "%Y"),
      lbl = case_when(
        date_iso == "2023-07-06" ~ "1.25M\n(H1 2023)",
        date_iso == "2024-09-03" ~ "4.7M\n(Jan-Aug)",
        date_iso == "2024-11-02" ~ "7.3M\n(WHO DON)",
        date_iso == "2024-12-26" ~ "8.4M\n(Dec 2024)",
        TRUE ~ sprintf("%.2fM", cases_millions)
      )
    )

  # Cross-list duplicate national points (plotted hollow to show deduplication)
  nat_dups <- pm %>%
    filter(scope == "national", is_duplicate, numbers_grounded, !is.na(cases_millions))

  # Regional alerts (different spatial/temporal scale, shown on a dedicated bottom track)
  reg_unique <- pm %>%
    filter(scope == "regional", !is_duplicate) %>%
    mutate(
      track_y = 0.55,
      reg_lbl = case_when(
        region == "Afar" ~ "Afar\n3,153/wk",
        region == "Oromia" ~ "Oromia\n36 deaths*",
        region == "Amhara" ~ "Amhara\n51,650/wk",
        region == "Tigray" ~ "Tigray\n17,000/wk",
        TRUE ~ region
      ),
      lbl_hjust = case_when(
        region == "Afar" ~ 1.25,
        region == "Amhara" ~ 1.05,
        region == "Tigray" ~ -0.08,
        TRUE ~ 0.5
      ),
      lbl_y = case_when(
        region == "Afar" ~ 1.20,
        region == "Amhara" ~ 1.55,
        region == "Tigray" ~ 1.55,
        TRUE ~ 1.55
      )
    )

  series_cols <- c(
    "Audited national cumulative (unique)" = course_cols[["green"]],
    "Cross-list duplicate (flagged)" = course_cols[["orange"]],
    "Regional alert (separate scale)" = course_cols[["purple"]]
  )

  ggplot() +
    geom_hline(yintercept = who_est_m, linetype = "dashed", colour = course_cols[["skyblue"]], linewidth = 0.85) +
    geom_hline(yintercept = who_conf_m, linetype = "dotted", colour = course_cols[["vermilion"]], linewidth = 0.9) +
    annotate(
      "text", x = as.Date("2023-05-05"), y = who_est_m + 0.5,
      label = sprintf("WHO 2024 estimated total: %.2fM", who_est_m),
      hjust = 0, size = 3.4, fontface = "bold", colour = course_cols[["skyblue"]]
    ) +
    annotate(
      "text", x = as.Date("2023-05-05"), y = who_conf_m + 0.5,
      label = sprintf("WHO 2024 lab-confirmed: %.2fM", who_conf_m),
      hjust = 0, size = 3.4, fontface = "bold", colour = course_cols[["vermilion"]]
    ) +
    geom_line(
      data = filter(nat_unique, year_grp == "2024"),
      aes(x = date, y = cases_millions),
      colour = course_cols[["green"]], linewidth = 1.25
    ) +
    geom_point(
      data = nat_unique,
      aes(
        x = date, y = cases_millions,
        shape = "Audited national cumulative (unique)",
        colour = "Audited national cumulative (unique)"
      ),
      size = 3.8
    ) +
    geom_point(
      data = nat_dups,
      aes(
        x = date, y = cases_millions,
        shape = "Cross-list duplicate (flagged)",
        colour = "Cross-list duplicate (flagged)"
      ),
      size = 4.8, stroke = 1.25
    ) +
    geom_text(
      data = nat_unique,
      aes(x = date, y = cases_millions, label = lbl),
      vjust = -0.65, hjust = 0.45, size = 3.3, fontface = "bold", colour = "#0F172A"
    ) +
    geom_point(
      data = reg_unique,
      aes(
        x = date, y = track_y,
        shape = "Regional alert (separate scale)",
        colour = "Regional alert (separate scale)"
      ),
      size = 3.4
    ) +
    geom_text(
      data = reg_unique,
      aes(x = date, y = lbl_y, label = reg_lbl, hjust = lbl_hjust),
      vjust = 0, size = 3.0, colour = course_cols[["purple"]]
    ) +
    scale_colour_manual(values = series_cols) +
    scale_shape_manual(values = c(
      "Audited national cumulative (unique)" = 16,
      "Cross-list duplicate (flagged)" = 1,
      "Regional alert (separate scale)" = 17
    )) +
    scale_x_date(
      limits = c(as.Date("2023-04-20"), as.Date("2025-02-15")),
      breaks = as.Date(c("2023-07-01", "2023-11-01", "2024-03-01", "2024-07-01", "2024-11-01")),
      date_labels = "%b %Y"
    ) +
    coord_cartesian(ylim = c(0, 13.7)) +
    labs(
      title = "Audited ProMED-mail Ethiopia malaria dispatches (2023-2024) vs WHO 2024 totals",
      x = "ProMED-mail dispatch date (*Oromia flagged for implausible CFR; 2022 vector post omitted)",
      y = "National cumulative cases (millions)",
      colour = NULL,
      shape = NULL
    ) +
    theme_course(base_size = 12.2, use_title = use_title)
}

if (sys.nframe() == 0L) {
  figs_dir <- file.path(repo_root, "FIGS")
  save_course_plot(build_plot_L03_who_malaria(use_title = TRUE), "L03-who-ethiopia-malaria", figs_dir = figs_dir)
  save_course_plot(build_plot_L03_kebele_burden(use_title = TRUE), "L03-arba-minch-kebeles", figs_dir = figs_dir)
  save_course_plot(build_plot_L03_bulletin_audit(use_title = TRUE), "L03-bulletin-audit", figs_dir = figs_dir)
  save_course_plot(build_plot_L03_promed_timeline(use_title = TRUE), "L03-promed-ethiopia-malaria", figs_dir = figs_dir)
  save_course_plot(build_plot_L03_unit_trap(use_title = TRUE), "L03-unit-trap-simulation", figs_dir = figs_dir)
  save_course_plot(build_plot_L03_cholera_contours(use_title = TRUE), "L03-cholera-rc-contours", figs_dir = figs_dir)
  cat("Saved all Lecture 3 figures in FIGS/\n")
}
