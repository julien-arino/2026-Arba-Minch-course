# Lecture 2 companion script in R: block scalar discretisation (quantisation),
# 8 GB laptop memory arithmetic, low-rank matrix perturbations (LoRA) and CPU
# inference benchmarks sharing SHA-256 disk caching with Python and Julia.
#
# Run from the repository root:
#   Rscript CODE/L02-local-model-benchmark.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

output_dir <- file.path(repo_root, "OUTPUT")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

quantise_symmetric <- function(W, bits, block_size = NULL) {
  q_max <- 2^(bits - 1L) - 1L
  flat <- as.numeric(t(W))

  if (is.null(block_size)) {
    max_abs <- max(abs(flat))
    scale_val <- if (max_abs > 0) max_abs / q_max else 1.0
    q <- pmin(pmax(round(flat / scale_val), -q_max), q_max)
    return(matrix(q * scale_val, nrow = nrow(W), ncol = ncol(W), byrow = TRUE))
  }

  n_total <- length(flat)
  pad <- (-n_total) %% block_size
  flat_padded <- if (pad > 0L) c(flat, numeric(pad)) else flat
  blocks <- matrix(flat_padded, ncol = block_size, byrow = TRUE)
  block_max <- apply(abs(blocks), 1L, max)
  scales <- ifelse(block_max > 0.0, block_max / q_max, 1.0)
  q_blocks <- pmin(pmax(round(blocks / scales), -q_max), q_max)
  reconstructed <- as.numeric(t(q_blocks * scales))[seq_len(n_total)]
  matrix(reconstructed, nrow = nrow(W), ncol = ncol(W), byrow = TRUE)
}

run_quantisation_experiment <- function() {
  set.seed(2026L)
  m <- 512L
  n <- 512L
  W <- matrix(rnorm(m * n, mean = 0.0, sd = 0.02), nrow = m, ncol = n)
  outlier_cols <- sample.int(n, size = 4L, replace = FALSE)
  W[, outlier_cols] <- W[, outlier_cols] * 8.5

  x_probe <- matrix(rnorm(n * 32L, mean = 0.0, sd = 1.0), nrow = n, ncol = 32L)
  y_exact <- W %*% x_probe
  norm_W <- norm(W, type = "F")
  norm_y <- norm(y_exact, type = "F")

  schemes <- list(
    list(name = "Global single scale", bsize = NULL, overhead = 0.0),
    list(name = "Blockwise scale (B = 32)", bsize = 32L, overhead = 16.0 / 32.0)
  )

  rows <- list()
  for (bits in c(2L, 3L, 4L, 6L, 8L)) {
    for (sc in schemes) {
      W_hat <- quantise_symmetric(W, bits = bits, block_size = sc$bsize)
      rel_fro <- norm(W - W_hat, type = "F") / norm_W
      rel_act <- norm(y_exact - (W_hat %*% x_probe), type = "F") / norm_y
      rows[[length(rows) + 1L]] <- tibble::tibble(
        nominal_bits = bits,
        effective_bits_per_weight = round(bits + sc$overhead, 2),
        scheme = sc$name,
        rel_frobenius_error = round(rel_fro, 6),
        rel_matvec_error = round(rel_act, 6)
      )
    }
  }
  out_df <- dplyr::bind_rows(rows)
  out_path <- file.path(output_dir, "L02-quantisation-errors.csv")
  readr::write_csv(out_df, out_path)
  cat(sprintf("Wrote %s\n", out_path))
}

run_memory_budget_table <- function() {
  param_billions <- c(0.5, 1.5, 3.0, 4.0, 7.0, 8.0, 14.0)
  os_and_runtime_gb <- 2.20
  precisions <- list(
    list(label = "FP16 (16-bit float)", bits = 16.0),
    list(label = "Q8_0 (8-bit block)", bits = 8.5),
    list(label = "Q4_K_M (4-bit block)", bits = 4.65)
  )

  rows <- list()
  for (p_b in param_billions) {
    kv_cache_gb <- round(0.12 + 0.07 * p_b, 3)
    for (pr in precisions) {
      weights_gb <- (p_b * 1e9 * (pr$bits / 8.0)) / (1024.0^3)
      total_gb <- os_and_runtime_gb + kv_cache_gb + weights_gb
      rows[[length(rows) + 1L]] <- tibble::tibble(
        params_billions = p_b,
        precision = pr$label,
        effective_bits = pr$bits,
        weights_gb = round(weights_gb, 2),
        kv_cache_gb = round(kv_cache_gb, 2),
        os_overhead_gb = os_and_runtime_gb,
        total_ram_gb = round(total_gb, 2),
        fits_in_8gb = total_gb <= 7.6
      )
    }
  }
  out_df <- dplyr::bind_rows(rows)
  out_path <- file.path(output_dir, "L02-memory-budget.csv")
  readr::write_csv(out_df, out_path)
  cat(sprintf("Wrote %s\n", out_path))
}

run_low_rank_perturbation_demo <- function() {
  d <- 512L
  singular_vals <- (seq_len(d))^(-1.35)
  total_energy <- sum(singular_vals^2)
  full_params <- d * d

  rows <- list()
  for (r in c(1L, 2L, 4L, 8L, 16L, 32L, 64L, 128L)) {
    captured_energy <- sum(singular_vals[seq_len(r)]^2) / total_energy
    rel_fro_error <- sqrt(max(0.0, 1.0 - captured_energy))
    lora_params <- r * (d + d)
    rows[[length(rows) + 1L]] <- tibble::tibble(
      rank_r = r,
      trainable_params = lora_params,
      full_matrix_params = full_params,
      param_fraction_pct = round(100.0 * lora_params / full_params, 2),
      spectral_energy_pct = round(100.0 * captured_energy, 2),
      rel_frobenius_error = round(rel_fro_error, 5)
    )
  }
  out_df <- dplyr::bind_rows(rows)
  out_path <- file.path(output_dir, "L02-low-rank-budget.csv")
  readr::write_csv(out_df, out_path)
  cat(sprintf("Wrote %s\n", out_path))
}

query_ollama_model_size_mb <- function(model_tag) {
  out <- tryCatch(system2("ollama", "list", stdout = TRUE, stderr = FALSE), error = function(e) character(0))
  if (length(out) <= 1L) return(0.0)
  for (ln in out[-1L]) {
    parts <- strsplit(trimws(ln), "\\s+", perl = TRUE)[[1L]]
    if (length(parts) >= 4L && parts[1L] == model_tag) {
      val <- suppressWarnings(as.numeric(parts[3L]))
      unit <- toupper(parts[4L])
      if (!is.na(val)) {
        return(if (unit == "GB") round(val * 1024.0, 1) else round(val, 1))
      }
    }
  }
  0.0
}

run_live_cpu_benchmarks <- function() {
  models <- list(
    list(tag = "qwen2.5:0.5b", params_b = 0.49, fallback_mb = 397.8),
    list(tag = "qwen2.5:1.5b", params_b = 1.54, fallback_mb = 986.0),
    list(tag = "llama3.2:3b", params_b = 3.21, fallback_mb = 2019.3),
    list(tag = "qwen2.5-coder:3b", params_b = 3.09, fallback_mb = 1929.8)
  )

  epi_schema <- list(
    type = "object",
    properties = list(
      location = list(type = "string"),
      confirmed_cases = list(type = "integer"),
      pf_cases = list(type = "integer"),
      pv_cases = list(type = "integer")
    ),
    required = list("location", "confirmed_cases", "pf_cases", "pv_cases")
  )

  prompt_json <- paste0(
    "Extract the malaria counts into JSON from this report: ",
    "'In Arba Minch Town during Epi Week 3 of 2023, 518 confirmed malaria ",
    "cases were recorded, including 371 Plasmodium falciparum and 147 ",
    "Plasmodium vivax infections.'"
  )
  prompt_code <- paste0(
    "Write a concise R function `sir_rhs(t, state, parms)` compatible with ",
    "`deSolve::ode` for the deterministic SIR model dS = -beta*S*I/N, ",
    "dI = beta*S*I/N - gamma*I, dR = gamma*I. Return code only."
  )

  server_up <- ollama_server_available()
  rows <- list()

  for (m_info in models) {
    model_tag <- m_info$tag
    params_b <- m_info$params_b

    if (server_up) {
      tryCatch(
        ollama_chat(
          model = model_tag,
          user_prompt = "Reply with the single word OK.",
          num_predict = 8L,
          use_cache = TRUE,
          cache_namespace = "L02-warmup"
        ),
        error = function(e) NULL
      )
    }

    res_json <- ollama_chat(
      model = model_tag,
      user_prompt = prompt_json,
      json_schema = epi_schema,
      num_predict = 128L,
      use_cache = TRUE,
      cache_namespace = "L02-bench-json"
    )
    res_code <- ollama_chat(
      model = model_tag,
      user_prompt = prompt_code,
      num_predict = 220L,
      use_cache = TRUE,
      cache_namespace = "L02-bench-code"
    )

    json_exact <- tryCatch({
      parsed <- jsonlite::fromJSON(res_json$content, simplifyVector = TRUE)
      as.integer(parsed$confirmed_cases) == 518L &&
        as.integer(parsed$pf_cases) == 371L &&
        as.integer(parsed$pv_cases) == 147L
    }, error = function(e) FALSE)

    code_text <- res_code$content
    code_valid <- grepl("list(", code_text, fixed = TRUE) &&
      grepl("beta", code_text, fixed = TRUE) &&
      grepl("gamma", code_text, fixed = TRUE)

    disk_mb <- query_ollama_model_size_mb(model_tag)
    if (disk_mb <= 0.0) {
      disk_mb <- m_info$fallback_mb
    }

    mean_decode <- 0.5 * (as.numeric(res_json$decode_tok_per_sec) + as.numeric(res_code$decode_tok_per_sec))
    mean_prefill <- 0.5 * (as.numeric(res_json$prefill_tok_per_sec) + as.numeric(res_code$prefill_tok_per_sec))

    rows[[length(rows) + 1L]] <- tibble::tibble(
      model = model_tag,
      params_billions = params_b,
      gguf_size_mb = disk_mb,
      prefill_tok_per_sec = round(mean_prefill, 2),
      decode_tok_per_sec = round(mean_decode, 2),
      json_wall_sec = res_json$wall_seconds,
      code_wall_sec = res_code$wall_seconds,
      json_exact_match = json_exact,
      r_ode_structure_ok = code_valid
    )
  }

  out_df <- dplyr::bind_rows(rows)
  out_path <- file.path(output_dir, "L02-cpu-benchmarks.csv")
  readr::write_csv(out_df, out_path)
  cat(sprintf("Wrote %s\n", out_path))
}

run_quantisation_experiment()
run_memory_budget_table()
run_low_rank_perturbation_demo()
run_live_cpu_benchmarks()
