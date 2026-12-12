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

  line_keys <- c("ode", "ctmc_mean", "gillespie_sample")
  line_labels <- c(
    expression(paste("Deterministic RK4 ODE ", italic(I)(italic(t)))),
    "Unconditional CTMC ensemble mean",
    "Individual Gillespie realisations"
  )

  ggplot(df, aes(x = day)) +
    geom_ribbon(
      aes(ymin = ctmc_q10_I, ymax = ctmc_q90_I, fill = "CTMC 10%-90% interdecile band (250 runs)"),
      alpha = 0.22
    ) +
    geom_line(
      data = samples_df,
      aes(y = I_val, group = sample_id, colour = "gillespie_sample"),
      linewidth = 0.55, alpha = 0.65
    ) +
    geom_line(aes(y = ctmc_mean_I, colour = "ctmc_mean"), linewidth = 1.15, linetype = "dashed") +
    geom_line(aes(y = ode_prevalence_I, colour = "ode"), linewidth = 1.25) +
    scale_colour_manual(
      breaks = line_keys,
      values = c(
        "ode" = course_cols[["vermilion"]],
        "ctmc_mean" = course_cols[["skyblue"]],
        "gillespie_sample" = "#64748B"
      ),
      labels = line_labels
    ) +
    scale_fill_manual(values = c("CTMC 10%-90% interdecile band (250 runs)" = course_cols[["skyblue"]])) +
    labs(
      title = "Cross-checking 250 synthetic Gillespie CTMC runs against deterministic SIR ODE",
      x = expression(bold(paste("Time ", italic(t), " (days)"))),
      y = expression(bold(paste("Infectious count ", italic(I)(italic(t))))),
      colour = NULL,
      fill = NULL
    ) +
    guides(colour = guide_legend(nrow = 2), fill = guide_legend(nrow = 1)) +
    theme_course(base_size = 12, use_title = use_title)
}

# 2. The prevalence-vs-incidence calibration trap on weekly case counts
build_plot_L04_incidence_trap <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L04-incidence-vs-prevalence-fit.csv"), show_col_types = FALSE)

  curve_keys <- c("correct_inc", "naive_prev", "naive_implied")
  curve_labels <- c(
    expression(paste("Correct fit: weekly incidence ", Delta * italic(C)[italic(w)])),
    expression(paste("Naive LLM fit: point prevalence ", italic(I)(italic(t)[italic(w)]), " matched to cases")),
    "True weekly incidence implied by naive parameters"
  )

  lines_df <- bind_rows(
    tibble(week = df$week, cases = df$correct_fitted_incidence, curve = curve_keys[1]),
    tibble(week = df$week, cases = df$naive_fitted_prevalence, curve = curve_keys[2]),
    tibble(week = df$week, cases = df$naive_implied_incidence, curve = curve_keys[3])
  ) %>%
    mutate(curve = factor(curve, levels = curve_keys))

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
    scale_colour_manual(
      breaks = curve_keys,
      values = unname(course_cols[c("green", "orange", "vermilion")]),
      labels = curve_labels
    ) +
    scale_linetype_manual(
      breaks = curve_keys,
      values = c("solid", "dashed", "dotdash"),
      labels = curve_labels
    ) +
    labs(
      title = expression(bold(paste("Synthetic recovery audit: fitting point prevalence ", italic(I)(italic(t)[italic(w)]), " biases parameters"))),
      x = expression(bold(paste("Reporting week (7-day aggregation, true ", 1 / gamma == 4, " days)"))),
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

  model_keys <- c(
    "calendar_sirs_pred",
    "linear_cov_sirs_pred",
    "blackbox_mlp_pred",
    "multivar_sirs_pred"
  )
  model_labels <- c(
    expression(paste("Calendar Fourier SIRS (", italic(t) ~ plain(mod) ~ 365, ")")),
    expression(paste("Single-layer affine SIRS on ", bold(z)(italic(t)))),
    expression(paste("Black-box network ", italic(f)[theta](bold(z), italic(t)))),
    expression(paste("Two-layer ansatz SIRS on ", bold(z)(italic(t)), " (", italic(P) == 43, ")"))
  )

  pred_long <- df %>%
    select(week, all_of(model_keys)) %>%
    pivot_longer(cols = -week, names_to = "model", values_to = "cases") %>%
    mutate(model = factor(model, levels = model_keys))

  y_top <- max(c(df$observed_cases, pred_long$cases), na.rm = TRUE)

  ggplot() +
    annotate("rect", xmin = 104.5, xmax = 156.5, ymin = -Inf, ymax = Inf, fill = "#FEF3C7", alpha = 0.45) +
    geom_vline(xintercept = 104.5, linetype = "dashed", colour = "#475569", linewidth = 0.8) +
    annotate(
      "text",
      x = 155.0, y = y_top * 0.93,
      label = "Year 3:\nEl Ni\u00f1o + IRS",
      hjust = 1, lineheight = 0.92, fontface = "bold", size = 3.5, colour = "#334155"
    ) +
    geom_point(data = df, aes(x = week, y = observed_cases), size = 1.4, alpha = 0.60, colour = "#1E293B") +
    geom_line(data = pred_long, aes(x = week, y = cases, colour = model, linetype = model), linewidth = 1.08) +
    scale_colour_manual(
      breaks = model_keys,
      values = unname(course_cols[c("skyblue", "orange", "vermilion", "green")]),
      labels = model_labels
    ) +
    scale_linetype_manual(
      breaks = model_keys,
      values = c("dotdash", "dotted", "dashed", "solid"),
      labels = model_labels
    ) +
    labs(
      title = "Synthetic Gamo Zone weekly malaria forecast under Year-3 El Ni\u00f1o and IRS",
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

  curve_keys <- c(
    "true_beta",
    "identified_multivar_beta",
    "calendar_fourier_beta",
    "linear_cov_beta"
  )
  curve_labels <- c(
    expression(paste("Ground-truth transmission ", beta(bold(z)(italic(t))))),
    expression(paste("Identified two-layer ", beta[theta](bold(z)(italic(t))), " (", italic(P) == 43, ")")),
    expression(paste("Calendar Fourier ", beta(italic(t) ~ plain(mod) ~ 365), " (", italic(P) == 5, ")")),
    expression(paste("Single-layer affine ", beta(bold(z)(italic(t))), " (", italic(P) == 6, ")"))
  )

  df <- raw_df %>%
    pivot_longer(
      cols = all_of(curve_keys),
      names_to = "curve",
      values_to = "beta_val"
    ) %>%
    mutate(curve = factor(curve, levels = curve_keys))

  y_top <- max(df$beta_val, na.rm = TRUE)

  ggplot(df, aes(x = week, y = beta_val, colour = curve, linetype = curve)) +
    annotate("rect", xmin = 104.5, xmax = 156.5, ymin = -Inf, ymax = Inf, fill = "#FEF3C7", alpha = 0.45) +
    geom_vline(xintercept = 104.5, linetype = "dashed", colour = "#475569", linewidth = 0.8) +
    annotate(
      "text",
      x = 155.0, y = y_top * 1.00,
      label = "Year 3:\nEl Ni\u00f1o + IRS",
      hjust = 1, lineheight = 0.92, fontface = "bold", size = 3.5, colour = "#334155"
    ) +
    geom_line(linewidth = 1.12) +
    scale_y_continuous(expand = expansion(mult = c(0.06, 0.12))) +
    scale_colour_manual(
      breaks = curve_keys,
      values = c("#0F172A", course_cols[["green"]], course_cols[["skyblue"]], course_cols[["orange"]]),
      labels = curve_labels
    ) +
    scale_linetype_manual(
      breaks = curve_keys,
      values = c("solid", "dashed", "dotdash", "dotted"),
      labels = curve_labels
    ) +
    labs(
      title = expression(bold(paste("Recovering true synthetic transmission ", beta(bold(z)(italic(t))), " from weekly cases"))),
      x = "Epidemiological week (Years 1-2 training, Year 3 out-of-sample)",
      y = expression(bold(paste("Transmission rate ", beta(italic(t)), " (", day^{-1}, ")"))),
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
