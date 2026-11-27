# Lecture 4 figure generation script (Part 1: Case Studies 4 and 5).
# Builds four figures covering CTMC vs ODE stochastic verification, the
# prevalence-vs-incidence calibration audit, Gamo Zone seasonal UDE forecasts
# and recovered bimodal transmission beta_theta(t).
#
# Run from the repository root:
#   Rscript CODE/plot-L04-ude.R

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
      title = "Cross-checking Gillespie CTMC realisations against deterministic SIR ODE",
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
      title = "Fitting point prevalence I(t_w) to weekly cases severely biases parameters",
      x = "Reporting week (7-day aggregation, true 1/gamma = 4 days)",
      y = "Weekly cases or prevalence count",
      colour = NULL,
      linetype = NULL
    ) +
    guides(colour = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2)) +
    theme_course(base_size = 12, use_title = use_title)
}

# 3. Gamo Zone bimodal seasonal malaria: constant ODE vs black-box MLP vs hybrid UDE
build_plot_L04_ude_forecast <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L04-ude-weekly-predictions.csv"), show_col_types = FALSE)

  pred_long <- df %>%
    select(week, const_ode_pred, blackbox_mlp_pred, hybrid_ude_pred) %>%
    pivot_longer(cols = -week, names_to = "model", values_to = "cases") %>%
    mutate(model_label = recode(
      model,
      const_ode_pred = "Constant-beta SIRS ODE",
      blackbox_mlp_pred = "Black-box time MLP f_theta(t)",
      hybrid_ude_pred = "Hybrid seasonal SIRS UDE (37 neural weights)"
    ))

  ggplot() +
    annotate("rect", xmin = 104.5, xmax = 156.5, ymin = -Inf, ymax = Inf, fill = "#FEF3C7", alpha = 0.45) +
    geom_vline(xintercept = 104.5, linetype = "dashed", colour = "#475569", linewidth = 0.8) +
    annotate("text", x = 106.5, y = max(df$observed_cases) * 0.96, label = "Year 3 held-out forecast", hjust = 0, fontface = "bold", size = 3.7, colour = "#334155") +
    geom_point(data = df, aes(x = week, y = observed_cases), size = 1.4, alpha = 0.55, colour = "#1E293B") +
    geom_line(data = pred_long, aes(x = week, y = cases, colour = model_label), linewidth = 1.1) +
    scale_colour_manual(values = c(
      "Constant-beta SIRS ODE" = course_cols[["slate"]],
      "Black-box time MLP f_theta(t)" = course_cols[["vermilion"]],
      "Hybrid seasonal SIRS UDE (37 neural weights)" = course_cols[["green"]]
    )) +
    labs(
      title = "Bimodal seasonal malaria forecast on CPU: black-box MLP versus SIRS UDE",
      x = "Epidemiological week (Years 1-2 training, Year 3 out-of-sample)",
      y = "Weekly reported malaria cases",
      colour = NULL
    ) +
    theme_course(base_size = 12, use_title = use_title)
}

# 4. Latent bimodal transmission rate beta_theta(t) recovered by the 37-parameter UDE
build_plot_L04_ude_beta <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L04-ude-recovered-beta.csv"), show_col_types = FALSE) %>%
    pivot_longer(
      cols = c(true_beta, ude_learned_beta, constant_beta),
      names_to = "curve",
      values_to = "beta_val"
    ) %>%
    mutate(curve_label = recode(
      curve,
      true_beta = "Ground-truth bimodal transmission beta(t)",
      ude_learned_beta = "UDE neural transmission beta_theta(t) learned from cases",
      constant_beta = "Fitted constant transmission beta_0"
    ))

  ggplot(df, aes(x = day_of_year, y = beta_val, colour = curve_label, linetype = curve_label)) +
    geom_line(linewidth = 1.2) +
    annotate("text", x = 135, y = 0.088, label = "Post-belg peak\n(Apr-Jun)", size = 3.6, fontface = "bold", colour = "#334155") +
    annotate("text", x = 300, y = 0.120, label = "Major post-kiremt peak\n(Sep-Dec)", size = 3.6, fontface = "bold", colour = "#334155") +
    scale_colour_manual(values = c(
      "Ground-truth bimodal transmission beta(t)" = "#0F172A",
      "UDE neural transmission beta_theta(t) learned from cases" = course_cols[["green"]],
      "Fitted constant transmission beta_0" = course_cols[["vermilion"]]
    )) +
    scale_linetype_manual(values = c(
      "Ground-truth bimodal transmission beta(t)" = "solid",
      "UDE neural transmission beta_theta(t) learned from cases" = "dashed",
      "Fitted constant transmission beta_0" = "dotted"
    )) +
    labs(
      title = "Unobserved seasonal transmission rate beta(t) recovered by the CPU UDE",
      x = "Day of calendar year",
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
  save_course_plot(build_plot_L04_ude_forecast(use_title = TRUE), "L04-ude-forecast", figs_dir = figs_dir)
  save_course_plot(build_plot_L04_ude_beta(use_title = TRUE), "L04-ude-recovered-beta", figs_dir = figs_dir)
  cat("Saved Lecture 4 Case Study 4-5 figures in FIGS/\n")
}
