# Lecture 1 figure generation script.
# Defines reusable ggplot2 figure builders (callable both from standalone R runs
# and directly inside SLIDES/L01-NN-LLM-theory.Rnw) and saves standalone PDF/PNG
# plots in FIGS/ when executed as a script:
#   Rscript CODE/plot-L01-figures.R

# Locate repo root whether sourced from root or from SLIDES/
repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

# 1. Four-panel comparison of coordinate-wise scalar non-linearities sigma(z)
build_plot_L01_activations <- function(use_title = TRUE) {
  z <- seq(-4, 4, length.out = 500)
  df <- bind_rows(
    tibble(z = z, val = ifelse(z > 0, 1, 0), panel = "Heaviside step H(z)"),
    tibble(z = z, val = pmax(0, z), panel = "Rectified linear max(0, z)"),
    tibble(z = z, val = 1 / (1 + exp(-z)), panel = "Logistic 1 / (1 + exp(-z))"),
    tibble(z = z, val = z * pnorm(z), panel = "Gaussian-gated GELU: z Phi(z)")
  ) %>%
    mutate(panel = factor(panel, levels = c(
      "Heaviside step H(z)",
      "Rectified linear max(0, z)",
      "Logistic 1 / (1 + exp(-z))",
      "Gaussian-gated GELU: z Phi(z)"
    )))

  ggplot(df, aes(x = z, y = val, colour = panel)) +
    geom_hline(yintercept = 0, colour = "#94A3B8", linetype = "dashed", linewidth = 0.4) +
    geom_vline(xintercept = 0, colour = "#94A3B8", linetype = "dashed", linewidth = 0.4) +
    geom_line(linewidth = 1.15, show.legend = FALSE) +
    facet_wrap(~panel, ncol = 2, scales = "free_y") +
    scale_colour_manual(values = unname(course_cols[c("skyblue", "vermilion", "green", "purple")])) +
    labs(
      title = "Common coordinate-wise non-linearities applied entrywise to affine images",
      x = "Affine pre-image coordinate z",
      y = expression(sigma(z))
    ) +
    theme_course(base_size = 13, use_title = use_title)
}

# 2. Piecewise-affine approximation on compact K = [0, 42] vs unphysical extrapolation
build_plot_L01_piecewise_sir <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L01-piecewise-sir-fit.csv"), show_col_types = FALSE)
  t_split <- max(df$time[df$in_compact_train])

  long_df <- df %>%
    select(time, I, pred_hinge_4, pred_hinge_18) %>%
    pivot_longer(
      cols = c(I, pred_hinge_4, pred_hinge_18),
      names_to = "curve",
      values_to = "prevalence"
    ) %>%
    mutate(curve = recode(
      curve,
      I = "True mechanistic SIR ODE I(t)",
      pred_hinge_4 = "2-layer max(0, z) spline (m = 4)",
      pred_hinge_18 = "2-layer max(0, z) spline (m = 18)"
    ))

  ggplot(long_df, aes(x = time, y = prevalence, colour = curve, linetype = curve)) +
    annotate(
      "rect",
      xmin = t_split, xmax = max(df$time), ymin = -Inf, ymax = Inf,
      fill = "#FEF3C7", alpha = 0.45
    ) +
    geom_hline(yintercept = 0, colour = "#64748B", linewidth = 0.45) +
    geom_vline(xintercept = t_split, colour = course_cols["vermilion"], linetype = "dotted", linewidth = 0.8) +
    geom_line(linewidth = 1.05) +
    annotate(
      "text",
      x = 21, y = max(df$I) * 1.06,
      label = "Compact training domain K = [0, 42]",
      fontface = "bold", size = 3.8, colour = "#1E293B"
    ) +
    annotate(
      "text",
      x = 61, y = max(df$I) * 1.06,
      label = "Extrapolation outside K (violates I(t) >= 0)",
      fontface = "bold", size = 3.8, colour = course_cols["vermilion"]
    ) +
    scale_colour_manual(values = c(
      "True mechanistic SIR ODE I(t)" = unname(course_cols["slate"]),
      "2-layer max(0, z) spline (m = 4)" = unname(course_cols["skyblue"]),
      "2-layer max(0, z) spline (m = 18)" = unname(course_cols["vermilion"])
    )) +
    scale_linetype_manual(values = c(
      "True mechanistic SIR ODE I(t)" = "solid",
      "2-layer max(0, z) spline (m = 4)" = "dashed",
      "2-layer max(0, z) spline (m = 18)" = "twodash"
    )) +
    coord_cartesian(ylim = c(-900, max(df$I) * 1.15)) +
    labs(
      title = "Piecewise-affine spline fit on synthetic SIR ODE trajectory (compact K = [0, 42])",
      x = "Time t (days)",
      y = "Infectious prevalence I(t)",
      colour = NULL,
      linetype = NULL
    ) +
    theme_course(base_size = 12.5, use_title = use_title)
}

# 3. Empirical risk trace under reverse-mode AD gradient descent
build_plot_L01_gd_loss <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L01-gd-loss-trace.csv"), show_col_types = FALSE)
  ggplot(df, aes(x = iteration, y = empirical_risk)) +
    geom_line(colour = course_cols["skyblue"], linewidth = 1.1) +
    scale_y_log10() +
    labs(
      title = "Empirical risk trace under reverse-mode gradient descent (synthetic SIR curve)",
      x = "Gradient iteration t",
      y = "Empirical risk L(theta) (log10 scale)"
    ) +
    theme_course(base_size = 13, use_title = use_title)
}

# 4. Cross-script byte-pair subword sequence length comparison (incl. Amharic Fidäl)
build_plot_L01_tokenisation <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L01-tokenisation-summary.csv"), show_col_types = FALSE) %>%
    mutate(category = factor(category, levels = rev(category))) %>%
    select(category, characters, subwords_v200k, subwords_v100k) %>%
    pivot_longer(
      cols = c(characters, subwords_v200k, subwords_v100k),
      names_to = "metric",
      values_to = "count"
    ) %>%
    mutate(metric = factor(recode(
      metric,
      characters = "Unicode characters",
      subwords_v200k = "Subword length n (V = 200k)",
      subwords_v100k = "Subword length n (V = 100k)"
    ), levels = c(
      "Unicode characters",
      "Subword length n (V = 200k)",
      "Subword length n (V = 100k)"
    )))

  ggplot(df, aes(x = count, y = category, fill = metric)) +
    geom_col(position = position_dodge(width = 0.78), width = 0.68) +
    geom_text(
      aes(label = count),
      position = position_dodge(width = 0.78),
      hjust = -0.2, size = 3.5, fontface = "bold", colour = "#1E293B"
    ) +
    scale_fill_manual(values = unname(course_cols[c("lightblue", "skyblue", "vermilion")])) +
    scale_x_continuous(expand = expansion(mult = c(0, 0.14))) +
    labs(
      title = "Subword sequence length n across scripts, mathematical LaTeX and numbers",
      x = "Count (characters or subword indices)",
      y = NULL,
      fill = NULL
    ) +
    theme_course(base_size = 12.5, use_title = use_title)
}

# 5. Causal lower-triangular row-stochastic self-attention matrix P(X)
build_plot_L01_attention <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L01-attention-matrix.csv"), show_col_types = FALSE)
  sym_levels <- unique(df$key_symbol)
  df <- df %>%
    mutate(
      key_fac = factor(paste0(col_idx, ": ", key_symbol), levels = paste0(seq_along(sym_levels), ": ", sym_levels)),
      query_fac = factor(paste0(row_idx, ": ", query_symbol), levels = rev(paste0(seq_along(sym_levels), ": ", sym_levels))),
      label_txt = ifelse(col_idx <= row_idx, sprintf("%.2f", weight), "0")
    )

  ggplot(df, aes(x = key_fac, y = query_fac, fill = weight)) +
    geom_tile(colour = "white", linewidth = 0.8) +
    geom_text(
      aes(label = label_txt, colour = weight > 0.42),
      fontface = "bold", size = 3.9, show.legend = FALSE
    ) +
    scale_fill_viridis_c(option = "mako", direction = -1, limits = c(0, 1)) +
    scale_colour_manual(values = c("FALSE" = "#1E293B", "TRUE" = "white")) +
    labs(
      title = "Causal self-attention matrix P(X) on a synthetic 7-symbol sequence (d = 8)",
      x = "Past or current position j (convex-combination source)",
      y = "Current position i (row sums equal 1)",
      fill = expression(P[ij])
    ) +
    theme_course(base_size = 12.5, use_title = use_title) +
    theme(legend.position = "right")
}

# 6. Boltzmann-Gibbs simplex distributions across temperatures T
build_plot_L01_boltzmann <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L01-boltzmann-simplex.csv"), show_col_types = FALSE) %>%
    mutate(
      symbol = factor(symbol, levels = c("I(t)", "S(t)", "R_0", "beta", "noise")),
      panel = sprintf("T = %.2f  (entropy H = %.2f nats)", temperature, entropy_nats)
    )
  panel_order <- df %>% distinct(temperature, panel) %>% arrange(temperature) %>% pull(panel)
  df$panel <- factor(df$panel, levels = panel_order)

  ggplot(df, aes(x = symbol, y = probability, fill = symbol)) +
    geom_col(width = 0.64, show.legend = FALSE) +
    geom_text(aes(label = sprintf("%.2f", probability)), vjust = -0.35, size = 3.5, fontface = "bold") +
    facet_wrap(~panel, nrow = 1) +
    scale_fill_manual(values = unname(course_cols[c("vermilion", "skyblue", "green", "orange", "purple")])) +
    scale_y_continuous(limits = c(0, 1.08), breaks = seq(0, 1, by = 0.25)) +
    labs(
      title = "Boltzmann-Gibbs distribution p(z) = softmax(z / T) on synthetic candidate scores",
      x = "Candidate next symbol in vocabulary",
      y = "Probability mass p_j"
    ) +
    theme_course(base_size = 12.5, use_title = use_title)
}

# When executed directly from the command line, save standalone PDF and PNG files in FIGS/
if (sys.nframe() == 0L) {
  figs_out <- file.path(repo_root, "FIGS")
  save_course_plot(build_plot_L01_activations(use_title = TRUE), "L01-activations", figs_dir = figs_out)
  save_course_plot(build_plot_L01_piecewise_sir(use_title = TRUE), "L01-piecewise-sir", figs_dir = figs_out)
  save_course_plot(build_plot_L01_gd_loss(use_title = TRUE), "L01-gd-loss", figs_dir = figs_out)
  save_course_plot(build_plot_L01_tokenisation(use_title = TRUE), "L01-tokenisation", figs_dir = figs_out)
  save_course_plot(build_plot_L01_attention(use_title = TRUE), "L01-attention-matrix", figs_dir = figs_out)
  save_course_plot(build_plot_L01_boltzmann(use_title = TRUE), "L01-boltzmann-simplex", figs_dir = figs_out)
  message("Saved all standalone Lecture 1 figures (.pdf and .png) in FIGS/.")
}
