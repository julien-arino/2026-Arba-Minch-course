# Lecture 4 figure generation script (Part 1: Case Studies 4 and 5).
# Builds four figures covering CTMC vs ODE stochastic verification, the
# prevalence-vs-incidence calibration audit, Gamo Zone multivariate SIRS
# forecasts and recovered transmission beta_theta(z(t)) across 3 years.
#
# Run from the repository root:
#   Rscript CODE/plot-L04-forcing.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

# 1. Exact Doob-Gillespie CTMC realisations vs deterministic SIR ODE (Julia output)
build_plot_L04_ctmc_check <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L04-ctmc-vs-ode.csv"), show_col_types = FALSE)

  samples_df <- df %>%
    select(day, ctmc_sample1_I, ctmc_sample2_I, ctmc_sample3_I) %>%
    pivot_longer(cols = -day, names_to = "sample_id", values_to = "I_val")

  ggplot(df, aes(x = day)) +
    geom_ribbon(
      aes(ymin = ctmc_q10_I, ymax = ctmc_q90_I, fill = "CTMC 10%-90% interdecile band (250 runs)"),
      alpha = 0.22
    ) +
    geom_line(
      data = samples_df,
      aes(y = I_val, group = sample_id, colour = "Individual Gillespie realisations"),
      linewidth = 0.55, alpha = 0.65
    ) +
    geom_line(aes(y = ctmc_mean_I, colour = "Unconditional CTMC ensemble mean"), linewidth = 1.15, linetype = "dashed") +
    geom_line(aes(y = ode_prevalence_I, colour = "Deterministic RK4 ODE I(t)"), linewidth = 1.25) +
    scale_colour_manual(values = c(
      "Deterministic RK4 ODE I(t)" = course_cols[["vermilion"]],
      "Unconditional CTMC ensemble mean" = course_cols[["skyblue"]],
      "Individual Gillespie realisations" = "#64748B"
    )) +
    scale_fill_manual(values = c("CTMC 10%-90% interdecile band (250 runs)" = course_cols[["skyblue"]])) +
    labs(
      title = "Cross-checking 250 synthetic Gillespie CTMC runs against deterministic SIR ODE",
      x = "Time (days)",
      y = "Infectious count I(t)",
      colour = NULL,
      fill = NULL
    ) +
    guides(colour = guide_legend(nrow = 2), fill = guide_legend(nrow = 1)) +
    theme_course(base_size = 12, use_title = use_title)
}

# 2. The prevalence-vs-incidence calibration trap on weekly case counts
build_plot_L04_incidence_trap <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L04-incidence-vs-prevalence-fit.csv"), show_col_types = FALSE)

  lines_df <- bind_rows(
    tibble(week = df$week, cases = df$correct_fitted_incidence, curve = "Correct fit: weekly incidence Delta C_w"),
    tibble(week = df$week, cases = df$naive_fitted_prevalence, curve = "Naive LLM fit: point prevalence I(t_w) matched to cases"),
    tibble(week = df$week, cases = df$naive_implied_incidence, curve = "True weekly incidence implied by naive parameters!")
  ) %>%
    mutate(curve = factor(curve, levels = c(
      "Correct fit: weekly incidence Delta C_w",
      "Naive LLM fit: point prevalence I(t_w) matched to cases",
      "True weekly incidence implied by naive parameters!"
    )))

  ggplot() +
    geom_point(
      data = df,
      aes(x = week, y = observed_weekly_cases),
      size = 3.0, colour = "#0F172A"
    ) +
    geom_line(
      data = lines_df,
      aes(x = week, y = cases, colour = curve, linetype = curve),
      linewidth = 1.18
    ) +
    scale_x_continuous(breaks = 1:12, labels = paste0("W", 1:12)) +
    scale_colour_manual(values = unname(course_cols[c("green", "orange", "vermilion")])) +
    scale_linetype_manual(values = c("solid", "dashed", "dotdash")) +
    labs(
      title = "Synthetic recovery audit: fitting point prevalence I(t_w) biases parameters",
      x = "Reporting week (7-day aggregation, true 1/gamma = 4 days)",
      y = "Weekly cases or prevalence count",
      colour = NULL,
      linetype = NULL
    ) +
    guides(colour = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2)) +
    theme_course(base_size = 12, use_title = use_title)
}

# 3. Gamo Zone multivariate malaria forecast under Year-3 El Nino + IRS anomaly
build_plot_L04_forcing_forecast <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L04-forcing-weekly-predictions.csv"), show_col_types = FALSE)

  model_levels <- c(
    "Calendar Fourier SIRS (t mod 365)",
    "Single-layer affine SIRS on z(t)",
    "Black-box network f_theta(z, t)",
    "Two-layer ansatz SIRS on z(t) (P = 43)"
  )

  pred_long <- df %>%
    select(week, calendar_sirs_pred, linear_cov_sirs_pred, blackbox_mlp_pred, multivar_sirs_pred) %>%
    pivot_longer(cols = -week, names_to = "model", values_to = "cases") %>%
    mutate(model_label = factor(recode(
      model,
      calendar_sirs_pred = model_levels[1],
      linear_cov_sirs_pred = model_levels[2],
      blackbox_mlp_pred = model_levels[3],
      multivar_sirs_pred = model_levels[4]
    ), levels = model_levels))

  y_top <- max(c(df$observed_cases, pred_long$cases), na.rm = TRUE)

  ggplot() +
    annotate("rect", xmin = 104.5, xmax = 156.5, ymin = -Inf, ymax = Inf, fill = "#FEF3C7", alpha = 0.45) +
    geom_vline(xintercept = 104.5, linetype = "dashed", colour = "#475569", linewidth = 0.8) +
    annotate(
      "text",
      x = 155.0, y = y_top * 0.93,
      label = "Year 3:\nEl Nino + IRS",
      hjust = 1, lineheight = 0.92, fontface = "bold", size = 3.5, colour = "#334155"
    ) +
    geom_point(data = df, aes(x = week, y = observed_cases), size = 1.4, alpha = 0.60, colour = "#1E293B") +
    geom_line(data = pred_long, aes(x = week, y = cases, colour = model_label, linetype = model_label), linewidth = 1.08) +
    scale_colour_manual(values = c(
      "Calendar Fourier SIRS (t mod 365)" = course_cols[["skyblue"]],
      "Single-layer affine SIRS on z(t)" = course_cols[["orange"]],
      "Black-box network f_theta(z, t)" = course_cols[["vermilion"]],
      "Two-layer ansatz SIRS on z(t) (P = 43)" = course_cols[["green"]]
    )) +
    scale_linetype_manual(values = c(
      "Calendar Fourier SIRS (t mod 365)" = "dotdash",
      "Single-layer affine SIRS on z(t)" = "dotted",
      "Black-box network f_theta(z, t)" = "dashed",
      "Two-layer ansatz SIRS on z(t) (P = 43)" = "solid"
    )) +
    labs(
      title = "Synthetic Gamo Zone weekly malaria forecast under Year-3 El Nino and IRS",
      x = "Epidemiological week (Years 1-2 training, Year 3 out-of-sample)",
      y = "Weekly reported malaria cases",
      colour = NULL,
      linetype = NULL
    ) +
    guides(colour = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2)) +
    theme_course(base_size = 12, use_title = use_title)
}

# 4. Unobserved transmission rate beta(z(t)) recovered across Weeks 1..156
build_plot_L04_forcing_beta <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  raw_df <- read_csv(file.path(output_dir, "L04-forcing-recovered-beta.csv"), show_col_types = FALSE)

  curve_levels <- c(
    "Ground-truth transmission beta(z(t))",
    "Identified two-layer beta_theta(z(t)) (P = 43)",
    "Calendar Fourier beta(t mod 365) (P = 5)",
    "Single-layer affine beta(z(t)) (P = 6)"
  )

  df <- raw_df %>%
    pivot_longer(
      cols = c(true_beta, identified_multivar_beta, calendar_fourier_beta, linear_cov_beta),
      names_to = "curve",
      values_to = "beta_val"
    ) %>%
    mutate(curve_label = factor(recode(
      curve,
      true_beta = curve_levels[1],
      identified_multivar_beta = curve_levels[2],
      calendar_fourier_beta = curve_levels[3],
      linear_cov_beta = curve_levels[4]
    ), levels = curve_levels))

  y_top <- max(df$beta_val, na.rm = TRUE)

  ggplot(df, aes(x = week, y = beta_val, colour = curve_label, linetype = curve_label)) +
    annotate("rect", xmin = 104.5, xmax = 156.5, ymin = -Inf, ymax = Inf, fill = "#FEF3C7", alpha = 0.45) +
    geom_vline(xintercept = 104.5, linetype = "dashed", colour = "#475569", linewidth = 0.8) +
    annotate(
      "text",
      x = 155.0, y = y_top * 1.00,
      label = "Year 3:\nEl Nino + IRS",
      hjust = 1, lineheight = 0.92, fontface = "bold", size = 3.5, colour = "#334155"
    ) +
    geom_line(linewidth = 1.12) +
    scale_y_continuous(expand = expansion(mult = c(0.06, 0.12))) +
    scale_colour_manual(values = c(
      "Ground-truth transmission beta(z(t))" = "#0F172A",
      "Identified two-layer beta_theta(z(t)) (P = 43)" = course_cols[["green"]],
      "Calendar Fourier beta(t mod 365) (P = 5)" = course_cols[["skyblue"]],
      "Single-layer affine beta(z(t)) (P = 6)" = course_cols[["orange"]]
    )) +
    scale_linetype_manual(values = c(
      "Ground-truth transmission beta(z(t))" = "solid",
      "Identified two-layer beta_theta(z(t)) (P = 43)" = "dashed",
      "Calendar Fourier beta(t mod 365) (P = 5)" = "dotdash",
      "Single-layer affine beta(z(t)) (P = 6)" = "dotted"
    )) +
    labs(
      title = "Recovering true synthetic transmission beta(z(t)) from weekly cases",
      x = "Epidemiological week (Years 1-2 training, Year 3 out-of-sample)",
      y = "Transmission rate beta(t) (day^-1)",
      colour = NULL,
      linetype = NULL
    ) +
    guides(colour = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2)) +
    theme_course(base_size = 12, use_title = use_title)
}

if (sys.nframe() == 0L) {
  figs_dir <- file.path(repo_root, "FIGS")
  save_course_plot(build_plot_L04_ctmc_check(use_title = TRUE), "L04-ctmc-vs-ode", figs_dir = figs_dir)
  save_course_plot(build_plot_L04_incidence_trap(use_title = TRUE), "L04-incidence-trap", figs_dir = figs_dir)
  save_course_plot(build_plot_L04_forcing_forecast(use_title = TRUE), "L04-forcing-forecast", figs_dir = figs_dir)
  save_course_plot(build_plot_L04_forcing_beta(use_title = TRUE), "L04-forcing-recovered-beta", figs_dir = figs_dir)
  cat("Saved Lecture 4 Case Study 4-5 figures in FIGS/\n")
}
