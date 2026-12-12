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
  panel_levels <- c(
    'bold(paste("Heaviside step ", italic(H)(italic(z))))',
    'bold(paste("Rectified linear ", plain(max)(0, italic(z))))',
    'bold(paste("Logistic ", 1 / (1 + e^{-italic(z)})))',
    'bold(paste("Gaussian-gated GELU: ", italic(z) * Phi(italic(z))))'
  )
  df <- bind_rows(
    tibble(z = z, val = ifelse(z > 0, 1, 0), panel = panel_levels[1]),
    tibble(z = z, val = pmax(0, z), panel = panel_levels[2]),
    tibble(z = z, val = 1 / (1 + exp(-z)), panel = panel_levels[3]),
    tibble(z = z, val = z * pnorm(z), panel = panel_levels[4])
  ) %>%
    mutate(panel = factor(panel, levels = panel_levels))

  ggplot(df, aes(x = z, y = val, colour = panel)) +
    geom_hline(yintercept = 0, colour = "#94A3B8", linetype = "dashed", linewidth = 0.4) +
    geom_vline(xintercept = 0, colour = "#94A3B8", linetype = "dashed", linewidth = 0.4) +
    geom_line(linewidth = 1.15, show.legend = FALSE) +
    facet_wrap(~panel, ncol = 2, scales = "free_y", labeller = label_parsed) +
    scale_colour_manual(values = unname(course_cols[c("skyblue", "vermilion", "green", "purple")])) +
    labs(
      title = "Common coordinate-wise non-linearities applied entrywise to affine images",
      x = expression(bold(paste("Affine pre-image coordinate ", italic(z)))),
      y = expression(bold(sigma(italic(z))))
    ) +
    theme_course(base_size = 13, use_title = use_title)
}

# 2. Piecewise-affine approximation on compact K = [0, 42] vs unphysical extrapolation
build_plot_L01_piecewise_sir <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L01-piecewise-sir-fit.csv"), show_col_types = FALSE)
  t_split <- max(df$time[df$in_compact_train])

  curve_keys <- c("I", "pred_hinge_4", "pred_hinge_18")
  curve_labels <- c(
    expression(paste("True mechanistic SIR ODE ", italic(I)(italic(t)))),
    expression(paste("2-layer ", plain(max)(0, italic(z)), " spline (", italic(m) == 4, ")")),
    expression(paste("2-layer ", plain(max)(0, italic(z)), " spline (", italic(m) == 18, ")"))
  )

  long_df <- df %>%
    select(time, I, pred_hinge_4, pred_hinge_18) %>%
    pivot_longer(
      cols = all_of(curve_keys),
      names_to = "curve",
      values_to = "prevalence"
    ) %>%
    mutate(curve = factor(curve, levels = curve_keys))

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
      label = 'bold(paste("Compact training domain ", italic(K) == "[0, 42]"))',
      parse = TRUE, size = 3.8, colour = "#1E293B"
    ) +
    annotate(
      "text",
      x = 61, y = max(df$I) * 1.06,
      label = 'bold(paste("Extrapolation outside ", italic(K), " (violates ", italic(I)(italic(t)) >= 0, ")"))',
      parse = TRUE, size = 3.8, colour = course_cols["vermilion"]
    ) +
    scale_colour_manual(
      breaks = curve_keys,
      values = unname(course_cols[c("slate", "skyblue", "vermilion")]),
      labels = curve_labels
    ) +
    scale_linetype_manual(
      breaks = curve_keys,
      values = c("solid", "dashed", "twodash"),
      labels = curve_labels
    ) +
    coord_cartesian(ylim = c(-900, max(df$I) * 1.15)) +
    labs(
      title = expression(bold(paste("Piecewise-affine spline fit on synthetic SIR ODE trajectory (compact ", italic(K) == "[0, 42]", ")"))),
      x = expression(bold(paste("Time ", italic(t), " (days)"))),
      y = expression(bold(paste("Infectious prevalence ", italic(I)(italic(t))))),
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
      x = expression(bold(paste("Gradient iteration ", italic(t)))),
      y = expression(bold(paste("Empirical risk ", italic(L)(theta), " (", log[10], " scale)")))
    ) +
    theme_course(base_size = 13, use_title = use_title)
}

# 4. Cross-script byte-pair subword sequence length comparison (incl. Amharic Fidäl)
build_plot_L01_tokenisation <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  metric_keys <- c("characters", "subwords_v200k", "subwords_v100k")
  metric_labels <- c(
    "Unicode characters",
    expression(paste("Subword length ", italic(n), " (", italic(V) == "200k", ")")),
    expression(paste("Subword length ", italic(n), " (", italic(V) == "100k", ")"))
  )

  df <- read_csv(file.path(output_dir, "L01-tokenisation-summary.csv"), show_col_types = FALSE) %>%
    mutate(category = factor(category, levels = rev(category))) %>%
    select(category, all_of(metric_keys)) %>%
    pivot_longer(
      cols = all_of(metric_keys),
      names_to = "metric",
      values_to = "count"
    ) %>%
    mutate(metric = factor(metric, levels = metric_keys))

  ggplot(df, aes(x = count, y = category, fill = metric)) +
    geom_col(position = position_dodge(width = 0.78), width = 0.68) +
    geom_text(
      aes(label = count),
      position = position_dodge(width = 0.78),
      hjust = -0.2, size = 3.5, fontface = "bold", colour = "#1E293B"
    ) +
    scale_fill_manual(
      breaks = metric_keys,
      values = unname(course_cols[c("lightblue", "skyblue", "vermilion")]),
      labels = metric_labels
    ) +
    scale_x_continuous(expand = expansion(mult = c(0, 0.14))) +
    labs(
      title = expression(bold(paste("Subword sequence length ", italic(n), " across scripts, mathematical LaTeX and numbers"))),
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
  raw_keys <- paste0(seq_along(sym_levels), ": ", sym_levels)
  fmt_att_tick <- function(idx, sym) {
    if (sym == "R_0") {
      bquote(paste(.(idx), ": ", italic(R)[0]))
    } else if (sym == "I(t)") {
      bquote(paste(.(idx), ": ", italic(I)(italic(t))))
    } else {
      paste0(idx, ": ", sym)
    }
  }
  tick_exprs <- as.expression(lapply(seq_along(sym_levels), function(k) fmt_att_tick(k, sym_levels[k])))
  rev_tick_exprs <- as.expression(lapply(rev(seq_along(sym_levels)), function(k) fmt_att_tick(k, sym_levels[k])))

  df <- df %>%
    mutate(
      key_fac = factor(paste0(col_idx, ": ", key_symbol), levels = raw_keys),
      query_fac = factor(paste0(row_idx, ": ", query_symbol), levels = rev(raw_keys)),
      label_txt = ifelse(col_idx <= row_idx, sprintf("%.2f", weight), "0")
    )

  ggplot(df, aes(x = key_fac, y = query_fac, fill = weight)) +
    geom_tile(colour = "white", linewidth = 0.8) +
    geom_text(
      aes(label = label_txt, colour = weight > 0.42),
      fontface = "bold", size = 3.9, show.legend = FALSE
    ) +
    scale_x_discrete(breaks = raw_keys, labels = tick_exprs) +
    scale_y_discrete(breaks = rev(raw_keys), labels = rev_tick_exprs) +
    scale_fill_viridis_c(option = "mako", direction = -1, limits = c(0, 1)) +
    scale_colour_manual(values = c("FALSE" = "#1E293B", "TRUE" = "white")) +
    labs(
      title = expression(bold(paste("Causal self-attention matrix ", italic(P)(italic(X)), " on a synthetic 7-symbol sequence (", italic(d) == 8, ")"))),
      x = expression(bold(paste("Past or current position ", italic(j), " (convex-combination source)"))),
      y = expression(bold(paste("Current position ", italic(i), " (row sums equal 1)"))),
      fill = expression(bold(italic(P)[italic(i) * italic(j)]))
    ) +
    theme_course(base_size = 12.5, use_title = use_title) +
    theme(legend.position = "right")
}

# 6. Boltzmann-Gibbs simplex distributions across temperatures T
build_plot_L01_boltzmann <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  sym_keys <- c("I(t)", "S(t)", "R_0", "beta", "noise")
  sym_tick_labels <- c(
    expression(italic(I)(italic(t))),
    expression(italic(S)(italic(t))),
    expression(italic(R)[0]),
    expression(beta),
    "noise"
  )

  df <- read_csv(file.path(output_dir, "L01-boltzmann-simplex.csv"), show_col_types = FALSE) %>%
    mutate(
      symbol = factor(symbol, levels = sym_keys),
      panel = sprintf(
        'bold(paste(italic(T) == "%.2f", "  (entropy ", italic(H) == "%.2f", " nats)"))',
        temperature, entropy_nats
      )
    )
  panel_order <- df %>% distinct(temperature, panel) %>% arrange(temperature) %>% pull(panel)
  df$panel <- factor(df$panel, levels = panel_order)

  ggplot(df, aes(x = symbol, y = probability, fill = symbol)) +
    geom_col(width = 0.64, show.legend = FALSE) +
    geom_text(aes(label = sprintf("%.2f", probability)), vjust = -0.35, size = 3.5, fontface = "bold") +
    facet_wrap(~panel, nrow = 1, labeller = label_parsed) +
    scale_x_discrete(breaks = sym_keys, labels = sym_tick_labels) +
    scale_fill_manual(values = unname(course_cols[c("vermilion", "skyblue", "green", "orange", "purple")])) +
    scale_y_continuous(limits = c(0, 1.08), breaks = seq(0, 1, by = 0.25)) +
    labs(
      title = expression(bold(paste("Boltzmann-Gibbs distribution ", bold(p)(bold(z)) == plain(softmax)(bold(z) / italic(T)), " on synthetic candidate scores"))),
      x = "Candidate next symbol in vocabulary",
      y = expression(bold(paste("Probability mass ", italic(p)[italic(j)])))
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
