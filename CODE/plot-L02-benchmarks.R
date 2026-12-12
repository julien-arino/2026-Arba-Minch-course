# Lecture 2 figure generation script.
# Builds presentation and standalone ggplot2 figures from cached CSVs in OUTPUT/
# and writes both .pdf and .png files to FIGS/.
#
# Run from the repository root:
#   Rscript CODE/plot-L02-benchmarks.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

# 1. System RAM budget across parameter sizes (4-bit Q4_K_M) vs 8 GB ceiling
build_plot_L02_memory_budget <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df_q4 <- read_csv(file.path(output_dir, "L02-memory-budget.csv"), show_col_types = FALSE) %>%
    filter(precision == "Q4_K_M (4-bit block)") %>%
    mutate(
      param_label = factor(
        paste0(params_billions, "B"),
        levels = paste0(sort(unique(params_billions)), "B")
      )
    )

  df_stack <- df_q4 %>%
    select(param_label, weights_gb, kv_cache_gb, os_overhead_gb) %>%
    pivot_longer(
      cols = c(weights_gb, kv_cache_gb, os_overhead_gb),
      names_to = "component",
      values_to = "gb"
    ) %>%
    mutate(
      component = factor(
        component,
        levels = c("weights_gb", "kv_cache_gb", "os_overhead_gb"),
        labels = c("4-bit weights (Q4_K_M)", "Prefix cache (KV-cache)", "OS overhead")
      )
    )

  ggplot(df_stack, aes(x = param_label, y = gb, fill = component)) +
    geom_col(width = 0.62) +
    geom_text(
      data = df_q4,
      aes(x = param_label, y = total_ram_gb, label = sprintf("%.1f GB", total_ram_gb)),
      inherit.aes = FALSE,
      vjust = -0.45, fontface = "bold", size = 3.6, colour = "#1E293B"
    ) +
    geom_hline(yintercept = 8.0, colour = course_cols[["vermilion"]], linetype = "dashed", linewidth = 0.95) +
    annotate(
      "text", x = 0.65, y = 8.55,
      label = "8 GB physical RAM ceiling",
      colour = course_cols[["vermilion"]], fontface = "bold", size = 3.9, hjust = 0
    ) +
    coord_cartesian(ylim = c(0, 12.5)) +
    scale_fill_manual(values = unname(course_cols[c("green", "skyblue", "slate")])) +
    labs(
      title = "Analytical system RAM budget for 4-bit models (OS + prefix cache + weights)",
      x = expression(bold(paste("Model parameter count ", italic(P)))),
      y = "Total memory required (GB)",
      fill = "Memory component"
    ) +
    theme_course(base_size = 13, use_title = use_title)
}

# 2. Global vs blockwise (B = 32) scalar discretisation error on outlier-heavy weights
build_plot_L02_quantisation_error <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L02-quantisation-errors.csv"), show_col_types = FALSE)
  scheme_keys <- c("Blockwise scale (B = 32)", "Global single scale")
  scheme_labels <- c(
    expression(paste("Blockwise scale (", italic(B) == 32, ")")),
    "Global single scale"
  )
  df <- df %>% mutate(scheme = factor(scheme, levels = scheme_keys))

  ggplot(df, aes(x = effective_bits_per_weight, y = rel_frobenius_error, colour = scheme, shape = scheme)) +
    geom_line(linewidth = 1.15) +
    geom_point(size = 3.2) +
    scale_y_log10() +
    scale_x_continuous(breaks = 2:9) +
    scale_colour_manual(breaks = scheme_keys, values = unname(course_cols[c("green", "vermilion")]), labels = scheme_labels) +
    scale_shape_manual(breaks = scheme_keys, values = c(16, 17), labels = scheme_labels) +
    labs(
      title = "Blockwise affine scaling suppresses outlier discretisation error",
      x = "Effective bits per weight (including block scale storage)",
      y = expression(bold(paste("Relative error ", "||" * italic(W) - hat(italic(W)) * "||"[italic(F)] / "||" * italic(W) * "||"[italic(F)]))),
      colour = "Discretisation scheme",
      shape = "Discretisation scheme"
    ) +
    theme_course(base_size = 13, use_title = use_title)
}

# 3. Empirical CPU throughput measured via local Ollama on a 7.8 GB RAM machine
build_plot_L02_cpu_throughput <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L02-cpu-benchmarks.csv"), show_col_types = FALSE) %>%
    select(model, gguf_size_mb, prefill_tok_per_sec, decode_tok_per_sec) %>%
    pivot_longer(
      cols = c(prefill_tok_per_sec, decode_tok_per_sec),
      names_to = "stage",
      values_to = "tok_per_sec"
    ) %>%
    mutate(
      model_label = sprintf("%s\n(%.0f MB)", model, gguf_size_mb),
      stage_label = ifelse(
        stage == "prefill_tok_per_sec",
        "Parallel prompt prefill (matrix-matrix)",
        "Autoregressive generation (matrix-vector)"
      )
    )

  order_levels <- df %>%
    distinct(model, gguf_size_mb, model_label) %>%
    arrange(gguf_size_mb) %>%
    pull(model_label)
  df$model_label <- factor(df$model_label, levels = order_levels)

  ggplot(df, aes(x = model_label, y = tok_per_sec, fill = stage_label)) +
    geom_col(position = position_dodge(width = 0.75), width = 0.68) +
    geom_text(
      aes(label = sprintf("%.1f", tok_per_sec)),
      position = position_dodge(width = 0.75),
      vjust = -0.35, size = 3.5, fontface = "bold", colour = "#1E293B"
    ) +
    scale_fill_manual(values = unname(course_cols[c("orange", "skyblue")])) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.16))) +
    labs(
      title = "Measured CPU throughput on a 2-core, 7.8 GB RAM Linux machine (Q4_K_M)",
      x = "Local 4-bit GGUF model and disk footprint",
      y = "Throughput (subwords per second)",
      fill = "Inference regime"
    ) +
    theme_course(base_size = 12.5, use_title = use_title)
}

# 4. Low-rank perturbation W = W_0 + B A^T parameter fraction vs spectral energy
build_plot_L02_low_rank <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  metric_keys <- c("spectral_energy_pct", "param_fraction_pct")
  df <- read_csv(file.path(output_dir, "L02-low-rank-budget.csv"), show_col_types = FALSE) %>%
    select(rank_r, param_fraction_pct, spectral_energy_pct) %>%
    pivot_longer(
      cols = c(param_fraction_pct, spectral_energy_pct),
      names_to = "metric",
      values_to = "pct"
    ) %>%
    mutate(metric = factor(metric, levels = metric_keys))

  legend_labels <- c(
    expression(paste("Captured Frobenius norm ", "||" * Delta * italic(W)[italic(r)] * "||"[italic(F)]^2 / "||" * Delta * italic(W) * "||"[italic(F)]^2, " (%)")),
    expression(paste("Trainable parameter share ", 2 * italic(r) / italic(d), " (%)"))
  )

  ggplot(df, aes(x = rank_r, y = pct, colour = metric, shape = metric)) +
    geom_line(linewidth = 1.15) +
    geom_point(size = 3.1) +
    scale_x_log10(breaks = c(1, 2, 4, 8, 16, 32, 64, 128)) +
    scale_colour_manual(breaks = metric_keys, values = unname(course_cols[c("purple", "green")]), labels = legend_labels) +
    scale_shape_manual(breaks = metric_keys, values = c(16, 17), labels = legend_labels) +
    labs(
      title = expression(bold(paste("Synthetic rank-", italic(r), " trade-off for ", italic(W)[0] + italic(B) * italic(A)^italic(T), " (", sigma[italic(k)] == italic(k)^{-1.35}, ", ", italic(d) == 512, ")"))),
      x = expression(bold(paste("Perturbation rank ", italic(r), " (log scale, ", italic(d) == 512, ")"))),
      y = "Percentage (%)",
      colour = NULL,
      shape = NULL
    ) +
    theme_course(base_size = 13, use_title = use_title)
}

# 5. Unit-sphere inner-product retrieval heatmap on the Ethiopian literature corpus
build_plot_L02_rag_heatmap <- function(output_dir = file.path(repo_root, "OUTPUT"), use_title = TRUE) {
  df <- read_csv(file.path(output_dir, "L02-rag-similarity-matrix.csv"), show_col_types = FALSE) %>%
    mutate(
      doc_label = factor(doc_id, levels = rev(unique(doc_id))),
      query_pretty = recode(
        query_id,
        "Q1-ArbaMinch-species" = "Q1: Arba Minch\nspecies",
        "Q2-Vector-mortality" = "Q2: Vector\nmortality",
        "Q3-Cholera-decay" = "Q3: Cholera\ndecay",
        "Q4-ETH-birth-rate" = "Q4: Ethiopia\nbirth rate"
      ),
      query_pretty = factor(query_pretty, levels = unique(query_pretty))
    )

  ggplot(df, aes(x = query_pretty, y = doc_label, fill = inner_product)) +
    geom_tile(colour = "white", linewidth = 0.8) +
    geom_text(
      aes(label = sprintf("%.2f", inner_product)),
      colour = ifelse(df$inner_product > 0.63, "white", "#1E293B"),
      fontface = "bold", size = 3.8
    ) +
    scale_fill_gradient(low = "#EFF6FF", high = course_cols[["skyblue"]]) +
    labs(
      title = expression(bold(paste("Unit-sphere inner products ", symbol("\341") * bold(u)[italic(i)] * ", " * hat(bold(q))[italic(j)] * symbol("\361"), " isolate relevant Ethiopian passages"))),
      x = expression(bold(paste("Epidemiological query vector ", hat(bold(q))[italic(j)], " on ", italic(S)^{767}))),
      y = expression(bold(paste("Corpus passage vector ", bold(u)[italic(i)], " on ", italic(S)^{767}))),
      fill = "Inner product"
    ) +
    theme_course(base_size = 12, use_title = use_title)
}

if (sys.nframe() == 0L) {
  figs_dir <- file.path(repo_root, "FIGS")
  save_course_plot(build_plot_L02_memory_budget(use_title = TRUE), "L02-memory-budget-8gb", figs_dir = figs_dir)
  save_course_plot(build_plot_L02_quantisation_error(use_title = TRUE), "L02-quantisation-error", figs_dir = figs_dir)
  save_course_plot(build_plot_L02_cpu_throughput(use_title = TRUE), "L02-cpu-throughput", figs_dir = figs_dir)
  save_course_plot(build_plot_L02_low_rank(use_title = TRUE), "L02-low-rank-perturbation", figs_dir = figs_dir)
  save_course_plot(build_plot_L02_rag_heatmap(use_title = TRUE), "L02-rag-inner-products", figs_dir = figs_dir)
  cat("Saved all Lecture 2 figures in FIGS/\n")
}
