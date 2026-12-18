# Shared mathematical helpers, default parameters and ggplot2 styling for the
# 2026 Arba Minch course "Mathematical modelling in days of LLMs and genAI".

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(deSolve)
  library(gridExtra)
})

# Global switch controlling whether standalone plots display a title.
# Manuscript or in-frame figures set USE_PLOT_TITLE <- FALSE; full-slide
# Beamer figures (\maxFrameImage) set USE_PLOT_TITLE <- TRUE.
if (!exists("USE_PLOT_TITLE")) {
  USE_PLOT_TITLE <- FALSE
}

# Okabe-Ito colourblind-safe palette matching slides-setup-colour-independent.tex
course_cols <- c(
  vermilion = "#D55E00",
  skyblue   = "#0072B2",
  green     = "#009E73",
  orange    = "#E69F00",
  purple    = "#CC79A7",
  lightblue = "#56B4E9",
  yellow    = "#F0E442",
  slate     = "#334155"
)

# Return centralised default parameters used across course scripts so base
# values are never hardcoded in individual simulation or plotting files.
find_repo_root <- function() {
  candidates <- c(".", "..", "../..")
  for (cand in candidates) {
    if (file.exists(file.path(cand, "CODE", "functions-and-definitions.R")) &&
        dir.exists(file.path(cand, "OUTPUT"))) {
      return(normalizePath(cand, mustWork = FALSE))
    }
  }
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- cmd_args[grepl("^--file=", cmd_args)]
  if (length(file_arg) > 0L) {
    script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE))
    for (rel in c(".", "..", "../..")) {
      cand <- normalizePath(file.path(script_dir, rel), mustWork = FALSE)
      if (file.exists(file.path(cand, "CODE", "functions-and-definitions.R"))) {
        return(cand)
      }
    }
  }
  if (dir.exists("OUTPUT")) normalizePath(".", mustWork = FALSE) else normalizePath("..", mustWork = FALSE)
}

REPO_ROOT <- find_repo_root()
CACHE_DIR <- file.path(REPO_ROOT, "OUTPUT", "cache")
OLLAMA_BASE_URL <- Sys.getenv("OLLAMA_HOST", unset = "http://127.0.0.1:11434")
if (!nzchar(OLLAMA_BASE_URL)) {
  OLLAMA_BASE_URL <- "http://127.0.0.1:11434"
}

get_base_p <- function() {
  list(
    # Population size and rates for the reference Kermack-McKendrick SIR ODE
    N = 10000,
    I0 = 25,
    R0_init = 0,
    beta = 0.42,
    gamma = 0.14,
    t_end = 80,
    t_train_max = 42,
    dt = 0.5,
    # Default architectures and optimisation hyperparameters for toy networks
    hinge_widths = c(4L, 18L),
    mlp_hidden_width = 16L,
    gd_step_size = 0.04,
    gd_steps = 1500L,
    # Boltzmann-Gibbs temperature grid for Lecture 1 simplex illustrations
    temperatures = c(0.15, 0.75, 2.50),
    # Toy 2x6 SIS embedding matrix initialisation and gradient-descent settings
    emb_vocab = c("S", "I", "infects", "becomes", "malaria", "cholera"),
    emb_E0 = matrix(
      c(0.05, 0.16, 0.11, -0.11, -0.08, 0.15,
        -0.20, 0.13, 0.12, -0.01, -0.08, -0.09),
      nrow = 2L, byrow = TRUE
    ),
    emb_W0 = matrix(
      c(-0.10, -0.02,
         0.00,  0.02,
         0.20,  0.12,
         0.05,  0.20,
        -0.11, -0.14,
         0.05, -0.18),
      nrow = 6L, byrow = TRUE
    ),
    emb_step_size = 0.50,
    emb_steps = 150L,
    # Arba Minch Town baseline demography (ESS 2022 population projection)
    N_arba_minch = 192043,
    birth_rate_per_day = 31.47 / (1000 * 365),
    death_rate_per_day = 6.20 / (1000 * 365),
    # Toy epidemic cluster parameters for CTMC vs ODE comparison
    N_cluster = 1000,
    I0_cluster = 8,
    beta_sir = 0.42,
    gamma_sir = 0.14,
    t_end_cluster = 70,
    # Symbolic R0 cholera model with direct and environmental pathways
    mu_human = 1 / (66 * 365),
    beta_direct = 0.08,
    beta_water = 0.35,
    gamma_cholera = 0.20,
    xi_shedding = 1.2,
    delta_pathogen = 0.33,
    kappa_half_sat = 100000,
    nu_vacc = 0.004,
    omega_waning = 1 / (3 * 365),
    # Regional highland malaria baseline rates for parameter recovery
    gamma_malaria = 1 / 21,
    sigma_malaria = 1 / 12,
    waning_malaria = 1 / 180,
    reporting_fraction = 0.22
  )
}

# Consistent ggplot2 theme honouring the global USE_PLOT_TITLE flag.
theme_course <- function(base_size = 13, use_title = USE_PLOT_TITLE) {
  th <- theme_minimal(base_size = base_size) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(colour = "#E2E8F0", linewidth = 0.35),
      axis.title = element_text(face = "bold", colour = "#1E293B"),
      axis.text = element_text(colour = "#334155"),
      strip.text = element_text(face = "bold", size = base_size * 0.95, colour = "#1E293B"),
      legend.position = "bottom",
      legend.box = "vertical",
      legend.spacing.y = unit(2, "pt"),
      legend.title = element_text(face = "bold"),
      legend.text = element_text(hjust = 0),
      plot.title.position = "plot",
      plot.title = element_text(face = "bold", size = base_size * 1.08, colour = "#4F2C1D", margin = margin(b = 10)),
      plot.subtitle = element_text(size = base_size * 0.90, colour = "#475569", margin = margin(b = 8))
    )
  if (!isTRUE(use_title)) {
    th <- th + theme(
      plot.title = element_blank(),
      plot.subtitle = element_blank()
    )
  }
  th
}

# Save a ggplot or grob object in both PDF and PNG formats inside figs_dir.
save_course_plot <- function(plot_obj, stem, figs_dir = "FIGS", width = 8.8, height = 4.7, dpi = 220) {
  if (!dir.exists(figs_dir)) {
    dir.create(figs_dir, recursive = TRUE)
  }
  pdf_path <- file.path(figs_dir, paste0(stem, ".pdf"))
  png_path <- file.path(figs_dir, paste0(stem, ".png"))
  ggsave(filename = pdf_path, plot = plot_obj, width = width, height = height, device = "pdf")
  ggsave(filename = png_path, plot = plot_obj, width = width, height = height, dpi = dpi, device = grDevices::png, type = "cairo", bg = "white")
  invisible(list(pdf = pdf_path, png = png_path))
}

# Right-hand side of the deterministic Kermack-McKendrick SIR ODE system:
#   S' = -beta * S * I / N
#   I' =  beta * S * I / N - gamma * I
#   R' =  gamma * I
sir_rhs <- function(t, state, parms) {
  with(as.list(c(state, parms)), {
    infection_flow <- beta * S * I / N
    recovery_flow <- gamma * I
    dS <- -infection_flow
    dI <- infection_flow - recovery_flow
    dR <- recovery_flow
    list(c(dS, dI, dR))
  })
}

# Numerically integrate the SIR ODE over [0, t_end] with step dt.
simulate_sir <- function(parms = get_base_p()) {
  times <- seq(0, parms$t_end, by = parms$dt)
  init_state <- c(
    S = parms$N - parms$I0 - parms$R0_init,
    I = parms$I0,
    R = parms$R0_init
  )
  sol <- as.data.frame(deSolve::ode(
    y = init_state,
    times = times,
    func = sir_rhs,
    parms = parms,
    method = "lsoda"
  ))
  sol
}

# Fit a 2-layer rectified linear network f(t) = c0 + c1*t + sum_j w_j max(0, t - knot_j)
# on a compact training interval using interior knots placed at quantiles of x_train.
# Mathematically, a 1D network with activation sigma(z) = max(0, z) is a continuous
# piecewise-affine function whose slope changes only at the hyperplane knots.
fit_relu_hinge_net <- function(x_train, y_train, n_units) {
  # Place interior knots evenly across the training domain
  knots <- seq(min(x_train), max(x_train), length.out = n_units + 2L)[-c(1L, n_units + 2L)]

  # Construct the design matrix H whose columns are [1, x, max(0, x - k_1), ...]
  hinge_cols <- sapply(knots, function(k) pmax(0, x_train - k))
  design_mat <- cbind(1, x_train, hinge_cols)

  # Solve the ridge-stabilised least-squares problem (H^T H + lambda I) c = H^T y
  reg_diag <- diag(c(0, 0, rep(1e-6, n_units)))
  coeffs <- solve(crossprod(design_mat) + reg_diag, crossprod(design_mat, y_train))

  list(knots = knots, coeffs = as.numeric(coeffs))
}

# Evaluate a fitted 2-layer max(0, z) hinge network at arbitrary query points x_eval.
eval_relu_hinge_net <- function(model, x_eval) {
  hinge_cols <- sapply(model$knots, function(k) pmax(0, x_eval - k))
  design_mat <- cbind(1, x_eval, hinge_cols)
  as.numeric(design_mat %*% model$coeffs)
}

# Train a genuine 2-layer feedforward network f_theta(x) = W2 * tanh(W1 * x + b1) + b2
# from scratch using explicit reverse-mode automatic differentiation (chain rule
# with transposed Jacobians) and gradient descent on normalised coordinates.
train_two_layer_mlp_gd <- function(x_train, y_train, hidden_width = 16L, step_size = 0.04, n_steps = 1500L, seed = 2026L) {
  set.seed(seed)
  n_obs <- length(x_train)

  # Rescale inputs and outputs to [-1, 1] and [0, 1] so gradients are well-conditioned
  x_min <- min(x_train)
  x_span <- max(x_train) - x_min
  x_scaled <- matrix(2 * (x_train - x_min) / x_span - 1, nrow = 1L) # shape: 1 x n_obs

  y_scale <- max(abs(y_train))
  y_scaled <- matrix(y_train / y_scale, nrow = 1L)                  # shape: 1 x n_obs

  # Initialise weight matrices W1 (m x 1), b1 (m x 1), W2 (1 x m), b2 (1 x 1)
  W1 <- matrix(rnorm(hidden_width, sd = 1.2), nrow = hidden_width, ncol = 1L)
  b1 <- matrix(seq(-1, 1, length.out = hidden_width), nrow = hidden_width, ncol = 1L)
  W2 <- matrix(rnorm(hidden_width, sd = 0.3), nrow = 1L, ncol = hidden_width)
  b2 <- matrix(0, nrow = 1L, ncol = 1L)

  one_row <- matrix(1, nrow = 1L, ncol = n_obs)
  loss_history <- numeric(n_steps)

  for (step in seq_len(n_steps)) {
    # Forward evaluation: Z1 = W1 * X + b1 * 1^T, A1 = tanh(Z1), Y_hat = W2 * A1 + b2 * 1^T
    Z1 <- W1 %*% x_scaled + b1 %*% one_row
    A1 <- tanh(Z1)
    Y_hat <- W2 %*% A1 + b2 %*% one_row

    # Empirical squared error risk: L(theta) = (1 / (2 n)) * sum_i (y_hat_i - y_i)^2
    residual <- Y_hat - y_scaled
    loss_history[step] <- 0.5 * mean(residual^2)

    # Reverse-mode chain rule (transposed Jacobians):
    #   delta2 = dL / dY_hat = (1 / n) * (Y_hat - Y)             (shape: 1 x n_obs)
    #   dL / dW2 = delta2 * A1^T                                 (shape: 1 x m)
    #   delta1 = (W2^T * delta2) * (1 - tanh(Z1)^2)              (shape: m x n_obs)
    #   dL / dW1 = delta1 * X^T                                  (shape: m x 1)
    delta2 <- residual / n_obs
    grad_W2 <- delta2 %*% t(A1)
    grad_b2 <- matrix(rowSums(delta2), nrow = 1L)

    delta1 <- (t(W2) %*% delta2) * (1 - A1^2)
    grad_W1 <- delta1 %*% t(x_scaled)
    grad_b1 <- matrix(rowSums(delta1), nrow = hidden_width)

    # Gradient descent parameter update
    W1 <- W1 - step_size * grad_W1
    b1 <- b1 - step_size * grad_b1
    W2 <- W2 - step_size * grad_W2
    b2 <- b2 - step_size * grad_b2
  }

  list(
    W1 = W1, b1 = b1, W2 = W2, b2 = b2,
    x_min = x_min, x_span = x_span, y_scale = y_scale,
    loss_history = loss_history
  )
}

# Numerically stable Boltzmann-Gibbs map (softmax with temperature in ML parlance):
# maps any vector z in R^V onto the open probability simplex Delta_{V-1}.
boltzmann_gibbs <- function(z, temperature = 1.0) {
  scaled <- z / temperature
  shifted <- scaled - max(scaled)
  weights <- exp(shifted)
  weights / sum(weights)
}

# Shannon entropy H(p) = - sum_j p_j ln(p_j) in nats for p in Delta_{V-1}.
shannon_entropy <- function(p) {
  pos <- p[p > 0]
  -sum(pos * log(pos))
}

# Construct the d x d orthogonal block-diagonal SO(2)^(d/2) rotation matrix R_m
# for 0-based position_index m so R_m^T R_j depends strictly on relative lag (j - m).
so2_block_rotation <- function(position_index, dim, base = 10000.0) {
  if (dim %% 2L != 0L) {
    stop("Dimension d_k must be even for 2x2 SO(2) blocks.")
  }
  rot <- matrix(0.0, nrow = dim, ncol = dim)
  n_blocks <- dim %/% 2L
  for (r in 0:(n_blocks - 1L)) {
    omega_r <- base^(-2.0 * r / dim)
    angle <- position_index * omega_r
    c_val <- cos(angle)
    s_val <- sin(angle)
    idx <- (2L * r + 1L):(2L * r + 2L)
    rot[idx, idx] <- matrix(c(c_val, s_val, -s_val, c_val), nrow = 2L, ncol = 2L)
  }
  rot
}

# Apply the Boltzmann-Gibbs map independently to each row of an n x n score matrix.
row_boltzmann_gibbs <- function(score_matrix) {
  n_rows <- nrow(score_matrix)
  out <- matrix(0.0, nrow = n_rows, ncol = ncol(score_matrix))
  for (i in seq_len(n_rows)) {
    row_vals <- score_matrix[i, ]
    row_max <- max(row_vals)
    exp_shifted <- exp(row_vals - row_max)
    out[i, ] <- exp_shifted / sum(exp_shifted)
  }
  out
}

# Classical fourth-order Runge-Kutta integrator on a uniform grid matching Julia.
rk4_integrate <- function(rhs_fn, u0, t_span, dt, parms) {
  t0 <- t_span[1L]
  tf <- t_span[2L]
  n_steps <- as.integer(round((tf - t0) / dt))
  times <- seq(t0, t0 + n_steps * dt, length.out = n_steps + 1L)
  n_state <- length(u0)
  traj <- matrix(0.0, nrow = n_steps + 1L, ncol = n_state)
  u <- as.numeric(u0)
  traj[1L, ] <- u

  for (step in seq_len(n_steps)) {
    t_cur <- times[step]
    k1 <- rhs_fn(u, parms, t_cur)
    k2 <- rhs_fn(u + 0.5 * dt * k1, parms, t_cur + 0.5 * dt)
    k3 <- rhs_fn(u + 0.5 * dt * k2, parms, t_cur + 0.5 * dt)
    k4 <- rhs_fn(u + dt * k3, parms, t_cur + dt)
    u <- u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    traj[step + 1L, ] <- u
  }
  list(times = times, traj = traj)
}

# Simulate one exact Doob-Gillespie CTMC SIR trajectory sampled on an integer-day grid.
gillespie_sir_single <- function(N, I0, beta, gamma, t_end) {
  S <- as.integer(N - I0)
  I <- as.integer(I0)
  R <- 0L
  cum_inf <- as.integer(I0)
  t_cur <- 0.0

  day_grid <- seq(0, t_end, by = 1)
  n_days <- length(day_grid)
  S_grid <- integer(n_days)
  I_grid <- integer(n_days)
  R_grid <- integer(n_days)
  C_grid <- integer(n_days)

  grid_idx <- 1L
  while (grid_idx <= n_days && day_grid[grid_idx] <= t_cur) {
    S_grid[grid_idx] <- S
    I_grid[grid_idx] <- I
    R_grid[grid_idx] <- R
    C_grid[grid_idx] <- cum_inf
    grid_idx <- grid_idx + 1L
  }

  while (t_cur < t_end && I > 0L) {
    rate_inf <- beta * S * I / N
    rate_rec <- gamma * I
    total_rate <- rate_inf + rate_rec
    if (total_rate <= 0.0) {
      break
    }
    dt_wait <- -log(runif(1L)) / total_rate
    t_next <- t_cur + dt_wait

    while (grid_idx <= n_days && day_grid[grid_idx] <= t_next) {
      S_grid[grid_idx] <- S
      I_grid[grid_idx] <- I
      R_grid[grid_idx] <- R
      C_grid[grid_idx] <- cum_inf
      grid_idx <- grid_idx + 1L
    }

    t_cur <- t_next
    if (runif(1L) * total_rate < rate_inf) {
      S <- S - 1L
      I <- I + 1L
      cum_inf <- cum_inf + 1L
    } else {
      I <- I - 1L
      R <- R + 1L
    }
  }

  while (grid_idx <= n_days) {
    S_grid[grid_idx] <- S
    I_grid[grid_idx] <- I
    R_grid[grid_idx] <- R
    C_grid[grid_idx] <- cum_inf
    grid_idx <- grid_idx + 1L
  }

  list(day = day_grid, S = S_grid, I = I_grid, R = R_grid, cum_infections = C_grid)
}

canonical_json_string <- function(s) {
  s_utf8 <- enc2utf8(as.character(s))
  cps <- utf8ToInt(s_utf8)
  if (length(cps) == 0L) {
    return("\"\"")
  }
  parts <- vapply(cps, function(cp) {
    if (cp == 34L) return("\\\"")
    if (cp == 92L) return("\\\\")
    if (cp == 8L)  return("\\b")
    if (cp == 12L) return("\\f")
    if (cp == 10L) return("\\n")
    if (cp == 13L) return("\\r")
    if (cp == 9L)  return("\\t")
    if (cp < 32L)  return(sprintf("\\u%04x", cp))
    intToUtf8(cp)
  }, character(1L))
  paste0("\"", paste0(parts, collapse = ""), "\"")
}

format_json_double <- function(val) {
  if (!is.finite(val)) {
    stop("Non-finite float cannot be encoded in canonical JSON.")
  }
  if (val == 0) {
    return(if ((1 / val) < 0) "-0.0" else "0.0")
  }
  abs_v <- abs(val)
  old_scipen <- getOption("scipen")
  on.exit(options(scipen = old_scipen), add = TRUE)
  if (abs_v >= 1e-4 && abs_v < 1e16) {
    options(scipen = 999L)
    s <- as.character(val)
    if (!grepl("[.eE]", s)) {
      s <- paste0(s, ".0")
    }
    return(s)
  }
  options(scipen = 0L)
  as.character(val)
}

# Encode R objects into canonical JSON matching Python json.dumps(sort_keys=True, ensure_ascii=False).
canonical_json_encode <- function(x) {
  if (is.null(x)) {
    return("null")
  }
  if (inherits(x, "AsIs")) {
    raw_x <- unclass(x)
    items <- if (is.list(raw_x)) raw_x else as.list(raw_x)
    if (length(items) == 0L) {
      return("[]")
    }
    return(paste0("[", paste(vapply(items, canonical_json_encode, character(1L)), collapse = ", "), "]"))
  }
  if (is.list(x)) {
    nm <- names(x)
    if (is.null(nm)) {
      if (length(x) == 0L) {
        return("[]")
      }
      encoded <- vapply(x, canonical_json_encode, character(1L))
      return(paste0("[", paste(encoded, collapse = ", "), "]"))
    }
    if (length(x) == 0L) {
      return("{}")
    }
    nm_utf8 <- enc2utf8(nm)
    ord <- order(nm_utf8, method = "radix")
    kv_parts <- vapply(ord, function(idx) {
      paste0(canonical_json_string(nm_utf8[idx]), ": ", canonical_json_encode(x[[idx]]))
    }, character(1L))
    return(paste0("{", paste(kv_parts, collapse = ", "), "}"))
  }
  if (is.atomic(x)) {
    if (length(x) == 0L) {
      return("[]")
    }
    if (length(x) > 1L) {
      encoded <- vapply(seq_along(x), function(i) canonical_json_encode(x[i]), character(1L))
      return(paste0("[", paste(encoded, collapse = ", "), "]"))
    }
    if (is.logical(x)) {
      return(if (is.na(x)) "null" else if (isTRUE(x)) "true" else "false")
    }
    if (is.integer(x)) {
      return(if (is.na(x)) "null" else as.character(x))
    }
    if (is.numeric(x)) {
      return(if (is.na(x)) "null" else format_json_double(x))
    }
    if (is.character(x)) {
      return(if (is.na(x)) "null" else canonical_json_string(x))
    }
  }
  stop("Unsupported R type in canonical_json_encode: ", paste(class(x), collapse = ", "))
}

# Compute the deterministic 64-character SHA-256 hex key matching Python compute_cache_key.
compute_cache_key <- function(payload) {
  canonical_bytes <- charToRaw(enc2utf8(canonical_json_encode(payload)))
  digest::digest(canonical_bytes, algo = "sha256", serialize = FALSE)
}

# Return a cached JSON record from OUTPUT/cache/<namespace>-<hash[1:16]>.json
# if present, or evaluate compute_fn() and persist the result on disk.
load_or_compute_cached <- function(cache_namespace, request_payload, compute_fn, force_refresh = FALSE) {
  dir.create(CACHE_DIR, recursive = TRUE, showWarnings = FALSE)
  digest_hex <- compute_cache_key(request_payload)
  short_key <- substr(digest_hex, 1L, 16L)
  safe_ns <- gsub("_", "-", cache_namespace, fixed = TRUE)
  cache_path <- file.path(CACHE_DIR, sprintf("%s-%s.json", safe_ns, short_key))

  if (file.exists(cache_path) && !isTRUE(force_refresh)) {
    cached_record <- jsonlite::fromJSON(cache_path, simplifyVector = FALSE)
    cached_record$from_cache <- TRUE
    return(cached_record)
  }

  fresh_record <- compute_fn()
  fresh_record$cache_key <- short_key
  fresh_record$from_cache <- FALSE
  jsonlite::write_json(fresh_record, cache_path, auto_unbox = TRUE, pretty = TRUE, null = "null")
  fresh_record
}

ollama_server_available <- function(timeout_sec = 2.0) {
  tryCatch({
    req <- httr2::request(paste0(OLLAMA_BASE_URL, "/api/tags"))
    req <- httr2::req_timeout(req, timeout_sec)
    resp <- httr2::req_perform(req)
    httr2::resp_status(resp) == 200L
  }, error = function(e) FALSE)
}

ollama_chat <- function(
  model,
  user_prompt,
  system_prompt = "You are a precise mathematical modelling assistant.",
  temperature = 0.0,
  json_schema = NULL,
  num_ctx = 2048L,
  num_predict = 512L,
  use_cache = TRUE,
  cache_namespace = "ollama-chat"
) {
  temp_val <- as.numeric(temperature)
  ctx_int <- as.integer(num_ctx)
  pred_int <- as.integer(num_predict)

  request_payload <- list(
    provider = "ollama",
    model = as.character(model),
    system_prompt = as.character(system_prompt),
    user_prompt = as.character(user_prompt),
    temperature = temp_val,
    json_schema = json_schema,
    num_ctx = ctx_int,
    num_predict = pred_int
  )

  invoke_fn <- function() {
    body <- list(
      model = as.character(model),
      messages = list(
        list(role = "system", content = as.character(system_prompt)),
        list(role = "user", content = as.character(user_prompt))
      ),
      stream = FALSE,
      options = list(
        temperature = temp_val,
        seed = 2026L,
        num_ctx = ctx_int,
        num_predict = pred_int
      )
    )
    if (!is.null(json_schema)) {
      body$format <- json_schema
    }

    t0 <- proc.time()[["elapsed"]]
    req <- httr2::request(paste0(OLLAMA_BASE_URL, "/api/chat"))
    req <- httr2::req_body_json(req, body, auto_unbox = TRUE, null = "null")
    req <- httr2::req_timeout(req, 300)
    resp <- httr2::req_perform(req)
    elapsed_sec <- proc.time()[["elapsed"]] - t0
    raw <- httr2::resp_body_json(resp, simplifyVector = FALSE)

    eval_count <- as.integer(if (is.null(raw$eval_count)) 0L else raw$eval_count)
    eval_ns <- as.numeric(if (is.null(raw$eval_duration)) 0 else raw$eval_duration)
    prompt_eval_count <- as.integer(if (is.null(raw$prompt_eval_count)) 0L else raw$prompt_eval_count)
    prompt_eval_ns <- as.numeric(if (is.null(raw$prompt_eval_duration)) 0 else raw$prompt_eval_duration)

    tok_per_sec <- if (eval_ns > 0) eval_count / (eval_ns * 1e-9) else 0.0
    prefill_tok_per_sec <- if (prompt_eval_ns > 0) prompt_eval_count / (prompt_eval_ns * 1e-9) else 0.0

    list(
      model = as.character(model),
      content = raw$message$content,
      wall_seconds = round(elapsed_sec, 4),
      prompt_tokens = prompt_eval_count,
      output_tokens = eval_count,
      prefill_tok_per_sec = round(prefill_tok_per_sec, 2),
      decode_tok_per_sec = round(tok_per_sec, 2)
    )
  }

  if (isTRUE(use_cache)) {
    load_or_compute_cached(cache_namespace, request_payload, invoke_fn)
  } else {
    invoke_fn()
  }
}

# Embed a character vector using local Ollama /api/embed and l2-normalise each row.
ollama_embed <- function(
  texts,
  model = "nomic-embed-text",
  use_cache = TRUE,
  cache_namespace = "ollama-embed"
) {
  texts_list <- as.list(as.character(texts))
  request_payload <- list(
    provider = "ollama-embed",
    model = as.character(model),
    texts = texts_list
  )

  invoke_fn <- function() {
    req <- httr2::request(paste0(OLLAMA_BASE_URL, "/api/embed"))
    req <- httr2::req_body_json(req, list(model = as.character(model), input = texts_list), auto_unbox = TRUE)
    req <- httr2::req_timeout(req, 180)
    resp <- httr2::req_perform(req)
    data <- httr2::resp_body_json(resp, simplifyVector = FALSE)
    list(model = as.character(model), embeddings = data$embeddings)
  }

  record <- if (isTRUE(use_cache)) {
    load_or_compute_cached(cache_namespace, request_payload, invoke_fn)
  } else {
    invoke_fn()
  }

  rows_list <- record$embeddings
  mat <- do.call(rbind, lapply(rows_list, function(r) as.numeric(unlist(r))))
  norms <- sqrt(rowSums(mat^2))
  norms[norms <= 0.0] <- 1.0
  mat / norms
}

# Rank M unit-norm corpus rows against a query vector; returns 1-based R row indices.
unit_sphere_retrieve <- function(corpus_matrix, query_vector, top_k = 3L) {
  q_unit <- as.numeric(query_vector)
  q_norm <- sqrt(sum(q_unit^2))
  if (q_norm > 0.0) {
    q_unit <- q_unit / q_norm
  }
  scores <- as.numeric(corpus_matrix %*% q_unit)
  ord <- order(scores, decreasing = TRUE)[seq_len(min(as.integer(top_k), length(scores)))]
  data.frame(index = ord, score = scores[ord], stringsAsFactors = FALSE)
}

OPENAI_COMPAT_PROVIDERS <- list(
  ollama = list(
    url = paste0(OLLAMA_BASE_URL, "/v1/chat/completions"),
    env_key = NULL,
    model = "qwen2.5:1.5b"
  ),
  groq = list(
    url = "https://api.groq.com/openai/v1/chat/completions",
    env_key = "GROQ_API_KEY",
    model = "llama-3.3-70b-versatile"
  ),
  gemini = list(
    url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    env_key = "GEMINI_API_KEY",
    model = "gemini-2.5-flash"
  ),
  github = list(
    url = "https://models.inference.ai.azure.com/chat/completions",
    env_key = "GITHUB_TOKEN",
    model = "gpt-4o-mini"
  ),
  openrouter = list(
    url = "https://openrouter.ai/api/v1/chat/completions",
    env_key = "OPENROUTER_API_KEY",
    model = "meta-llama/llama-3.3-70b-instruct:free"
  )
)

call_openai_compat_chat <- function(
  provider,
  prompt,
  system = "You are a concise mathematical epidemiologist.",
  temperature = 0.0,
  timeout_sec = 60.0,
  json_mode = FALSE
) {
  if (!(provider %in% names(OPENAI_COMPAT_PROVIDERS))) {
    stop("Unknown provider '", provider, "'. Expected one of: ", paste(names(OPENAI_COMPAT_PROVIDERS), collapse = ", "))
  }
  cfg <- OPENAI_COMPAT_PROVIDERS[[provider]]
  req <- httr2::request(cfg$url)
  req <- httr2::req_headers(req, "Content-Type" = "application/json")
  if (!is.null(cfg$env_key)) {
    api_key <- trimws(Sys.getenv(cfg$env_key, unset = ""))
    if (!nzchar(api_key)) {
      stop(
        "Environment variable ", cfg$env_key, " is not set. ",
        "Export it before calling provider='", provider, "'."
      )
    }
    req <- httr2::req_headers(req, Authorization = paste("Bearer", api_key))
  }
  payload <- list(
    model = cfg$model,
    messages = list(
      list(role = "system", content = system),
      list(role = "user", content = prompt)
    ),
    temperature = as.numeric(temperature)
  )
  if (isTRUE(json_mode)) {
    payload$response_format <- list(type = "json_object")
  }
  req <- httr2::req_body_json(req, payload, auto_unbox = TRUE)
  req <- httr2::req_timeout(req, timeout_sec)
  resp <- httr2::req_perform(req)
  parsed <- httr2::resp_body_json(resp, simplifyVector = FALSE)
  parsed$choices[[1L]]$message$content
}

BIB_USER_AGENT <- "ArbaMinchCourseBibAuditor/1.0 (mailto:julien.arino@umanitoba.ca)"

# Parse BibTeX text with a brace-depth counter so nested LaTeX braces stay intact.
parse_bibtex_text <- function(raw_bibtex) {
  lines <- strsplit(raw_bibtex, "\r?\n", perl = TRUE)[[1L]]
  cleaned_lines <- lines[!grepl("^\\s*%", lines, perl = TRUE)]
  text <- paste(cleaned_lines, collapse = "\n")
  n_chars <- nchar(text, type = "chars")
  entries <- list()
  pos <- 1L

  while (pos <= n_chars) {
    rel <- substr(text, pos, n_chars)
    at_off <- regexpr("@", rel, fixed = TRUE)[1L]
    if (at_off == -1L) {
      break
    }
    at_idx <- pos + at_off - 1L
    tail_str <- substr(text, at_idx, n_chars)
    hdr <- regexec("^@([A-Za-z]+)\\s*\\{", tail_str, perl = TRUE)
    m <- regmatches(tail_str, hdr)[[1L]]
    if (length(m) < 2L) {
      pos <- at_idx + 1L
      next
    }
    entry_type <- tolower(m[2L])
    body_start <- at_idx + nchar(m[1L], type = "chars")

    depth <- 1L
    cursor <- body_start
    in_quotes <- FALSE
    chars_vec <- strsplit(text, "", fixed = TRUE)[[1L]]
    while (cursor <= n_chars && depth > 0L) {
      ch <- chars_vec[cursor]
      prev_ch <- if (cursor > 1L) chars_vec[cursor - 1L] else ""
      if (ch == "\"" && prev_ch != "\\" && depth == 1L) {
        in_quotes <- !in_quotes
      } else if (!in_quotes) {
        if (ch == "{") {
          depth <- depth + 1L
        } else if (ch == "}") {
          depth <- depth - 1L
        }
      }
      cursor <- cursor + 1L
    }

    body <- trimws(paste(chars_vec[body_start:(cursor - 2L)], collapse = ""))
    pos <- cursor

    if (entry_type %in% c("comment", "preamble", "string")) {
      next
    }
    comma_off <- regexpr(",", body, fixed = TRUE)[1L]
    if (comma_off == -1L) {
      next
    }
    cite_key <- trimws(substr(body, 1L, comma_off - 1L))
    fields_blob <- substr(body, comma_off + 1L, nchar(body, type = "chars"))
    f_chars <- strsplit(fields_blob, "", fixed = TRUE)[[1L]]
    f_len <- length(f_chars)
    f_pos <- 1L
    fields <- list()

    while (f_pos <= f_len) {
      while (f_pos <= f_len && f_chars[f_pos] %in% c(" ", "\t", "\r", "\n", ",")) {
        f_pos <- f_pos + 1L
      }
      if (f_pos > f_len) {
        break
      }
      rest <- paste(f_chars[f_pos:f_len], collapse = "")
      km <- regexec("^([A-Za-z0-9_\\-]+)\\s*=\\s*", rest, perl = TRUE)
      k_parts <- regmatches(rest, km)[[1L]]
      if (length(k_parts) < 2L) {
        break
      }
      field_name <- tolower(k_parts[2L])
      f_pos <- f_pos + nchar(k_parts[1L], type = "chars")
      if (f_pos > f_len) {
        break
      }
      opener <- f_chars[f_pos]
      if (opener == "{") {
        b_depth <- 1L
        v_start <- f_pos + 1L
        f_pos <- f_pos + 1L
        while (f_pos <= f_len && b_depth > 0L) {
          if (f_chars[f_pos] == "{") b_depth <- b_depth + 1L
          else if (f_chars[f_pos] == "}") b_depth <- b_depth - 1L
          f_pos <- f_pos + 1L
        }
        raw_val <- if (f_pos - 2L >= v_start) paste(f_chars[v_start:(f_pos - 2L)], collapse = "") else ""
      } else if (opener == "\"") {
        v_start <- f_pos + 1L
        f_pos <- f_pos + 1L
        while (f_pos <= f_len) {
          if (f_chars[f_pos] == "\"" && f_chars[f_pos - 1L] != "\\") {
            break
          }
          f_pos <- f_pos + 1L
        }
        raw_val <- if (f_pos - 1L >= v_start) paste(f_chars[v_start:(f_pos - 1L)], collapse = "") else ""
        f_pos <- f_pos + 1L
      } else {
        v_start <- f_pos
        while (f_pos <= f_len && !(f_chars[f_pos] %in% c(",", "\r", "\n"))) {
          f_pos <- f_pos + 1L
        }
        raw_val <- if (f_pos - 1L >= v_start) paste(f_chars[v_start:(f_pos - 1L)], collapse = "") else ""
      }
      fields[[field_name]] <- trimws(gsub("\\s+", " ", raw_val, perl = TRUE))
    }

    entries[[length(entries) + 1L]] <- list(
      entry_type = entry_type,
      cite_key = cite_key,
      fields = fields
    )
  }
  entries
}

strip_latex_markup <- function(text) {
  s <- enc2utf8(as.character(text))
  repl <- c(
    "\\L" = "L", "\\l" = "l", "\\O" = "O", "\\o" = "o", "\\ss" = "ss",
    "\\ae" = "ae", "\\AE" = "AE", "\\oe" = "oe", "\\OE" = "OE",
    "---" = " ", "--" = "-", "~" = " "
  )
  for (src in names(repl)) {
    s <- gsub(src, repl[[src]], s, fixed = TRUE)
  }
  s <- gsub("\\\\[cuvHkdbtro'\"`^~.=]\\s*\\{([A-Za-z])\\}", "\\1", s, perl = TRUE)
  s <- gsub("\\\\['\"`^~.=]([A-Za-z])", "\\1", s, perl = TRUE)
  s <- gsub("\\\\[A-Za-z]+\\{([^{}]*)\\}", "\\1", s, perl = TRUE)
  s <- gsub("\\{|\\}|\\\\", "", s, perl = TRUE)
  ascii_s <- iconv(s, from = "UTF-8", to = "ASCII//TRANSLIT", sub = "")
  if (is.na(ascii_s)) ascii_s <- s
  trimws(gsub("\\s+", " ", ascii_s, perl = TRUE))
}

normalise_title_tokens <- function(title) {
  no_html <- gsub("<[^>]+>", " ", as.character(title), perl = TRUE)
  clean <- tolower(strip_latex_markup(no_html))
  m <- gregexpr("[a-z0-9]+", clean, perl = TRUE)
  words <- regmatches(clean, m)[[1L]]
  stop_words <- c("the", "and", "for", "with", "from", "into", "that", "this", "are", "via")
  unique(words[nchar(words) >= 3L & !(words %in% stop_words)])
}

extract_first_author_surname <- function(author_field) {
  raw_trimmed <- trimws(as.character(author_field))
  if (startsWith(raw_trimmed, "{") && endsWith(raw_trimmed, "}") && !grepl(" and ", raw_trimmed, fixed = TRUE)) {
    clean_inst <- tolower(strip_latex_markup(raw_trimmed))
    toks <- regmatches(clean_inst, gregexpr("[a-z0-9]+", clean_inst, perl = TRUE))[[1L]]
    return(if (length(toks) > 0L) toks[1L] else "")
  }
  first_author <- trimws(strsplit(raw_trimmed, "\\s+and\\s+", perl = TRUE)[[1L]][1L])
  clean <- strip_latex_markup(first_author)
  if (grepl(",", clean, fixed = TRUE)) {
    surname_part <- trimws(strsplit(clean, ",", fixed = TRUE)[[1L]][1L])
  } else {
    parts <- strsplit(clean, "\\s+", perl = TRUE)[[1L]]
    surname_part <- if (length(parts) > 0L) parts[length(parts)] else ""
  }
  toks <- regmatches(tolower(surname_part), gregexpr("[a-z0-9]+", tolower(surname_part), perl = TRUE))[[1L]]
  if (length(toks) > 0L) toks[length(toks)] else ""
}

clean_doi <- function(raw_doi) {
  s <- trimws(as.character(raw_doi))
  s <- sub("^https?://(dx\\.)?doi\\.org/", "", s, ignore.case = TRUE, perl = TRUE)
  s <- sub("^doi:\\s*", "", s, ignore.case = TRUE, perl = TRUE)
  trimws(s)
}

lookup_registry_metadata <- function(doi = NULL, eprint = NULL, use_cache = TRUE, offline_only = FALSE) {
  norm_doi <- if (!is.null(doi) && nzchar(doi)) clean_doi(doi) else ""
  norm_eprint <- if (!is.null(eprint)) trimws(as.character(eprint)) else ""
  if (!nzchar(norm_doi) && !nzchar(norm_eprint)) {
    return(list(found = FALSE, source = "none", reason = "no_doi_or_eprint"))
  }

  request_payload <- list(
    service = "bib-registry-v1",
    doi = tolower(norm_doi),
    eprint = tolower(norm_eprint)
  )

  if (isTRUE(offline_only)) {
    digest_hex <- compute_cache_key(request_payload)
    cache_path <- file.path(CACHE_DIR, sprintf("bib-lookup-%s.json", substr(digest_hex, 1L, 16L)))
    if (file.exists(cache_path)) {
      rec <- jsonlite::fromJSON(cache_path, simplifyVector = FALSE)
      rec$from_cache <- TRUE
      return(rec)
    }
    return(list(found = FALSE, source = "offline-cache-miss", reason = "not_in_local_cache"))
  }

  extract_toks <- function(text) {
    clean <- tolower(strip_latex_markup(text))
    regmatches(clean, gregexpr("[a-z0-9]+", clean, perl = TRUE))[[1L]]
  }

  query_datacite <- function(target_doi) {
    url <- paste0("https://api.datacite.org/dois/", utils::URLencode(target_doi, reserved = TRUE))
    req <- httr2::req_timeout(httr2::req_headers(httr2::request(url), "User-Agent" = BIB_USER_AGENT), 15)
    resp <- httr2::req_perform(req)
    if (httr2::resp_status(resp) != 200L) return(NULL)
    attrs <- httr2::resp_body_json(resp, simplifyVector = FALSE)$data$attributes
    titles <- attrs$titles
    reg_title <- if (length(titles) > 0L && !is.null(titles[[1L]]$title)) titles[[1L]]$title else ""
    surnames <- character(0)
    for (cr in attrs$creators) {
      fam <- if (!is.null(cr$familyName)) cr$familyName else if (!is.null(cr$name)) cr$name else ""
      toks <- extract_toks(fam)
      if (length(toks) > 0L) surnames <- c(surnames, toks[length(toks)])
    }
    years <- integer(0)
    if (!is.null(attrs$publicationYear)) {
      yr <- suppressWarnings(as.integer(attrs$publicationYear))
      if (!is.na(yr)) years <- c(years, yr)
    }
    for (dt_item in attrs$dates) {
      dstr <- as.character(dt_item$date)
      if (grepl("^\\d{4}", dstr)) years <- c(years, as.integer(substr(dstr, 1L, 4L)))
    }
    list(
      found = TRUE, source = "DataCite", doi = target_doi, title = reg_title,
      author_surnames = as.list(surnames), years = as.list(sort(unique(years))),
      volume = "", first_page = ""
    )
  }

  query_crossref <- function(target_doi) {
    url <- paste0("https://api.crossref.org/works/", utils::URLencode(target_doi, reserved = TRUE))
    req <- httr2::req_timeout(httr2::req_headers(httr2::request(url), "User-Agent" = BIB_USER_AGENT), 15)
    resp <- httr2::req_perform(req)
    if (httr2::resp_status(resp) != 200L) return(NULL)
    msg <- httr2::resp_body_json(resp, simplifyVector = FALSE)$message
    t1 <- if (length(msg$title) > 0L) msg$title[[1L]] else ""
    t2 <- if (length(msg$subtitle) > 0L) msg$subtitle[[1L]] else ""
    reg_title <- trimws(paste(t1, t2))
    surnames <- character(0)
    for (au in msg$author) {
      fam <- if (!is.null(au$family)) au$family else if (!is.null(au$name)) au$name else ""
      toks <- extract_toks(fam)
      if (length(toks) > 0L) surnames <- c(surnames, toks[length(toks)])
    }
    years <- integer(0)
    for (dk in c("published-print", "published-online", "issued", "published")) {
      dp <- msg[[dk]]$`date-parts`
      if (length(dp) > 0L && length(dp[[1L]]) > 0L && !is.null(dp[[1L]][[1L]])) {
        years <- c(years, as.integer(dp[[1L]][[1L]]))
      }
    }
    page_raw <- trimws(as.character(if (!is.null(msg$page)) msg$page else if (!is.null(msg$`article-number`)) msg$`article-number` else ""))
    first_page <- if (nzchar(page_raw)) trimws(strsplit(page_raw, "[-–,]", perl = TRUE)[[1L]][1L]) else ""
    list(
      found = TRUE, source = "Crossref", doi = if (!is.null(msg$DOI)) msg$DOI else target_doi,
      title = reg_title, author_surnames = as.list(surnames), years = as.list(sort(unique(years))),
      volume = trimws(as.character(if (!is.null(msg$volume)) msg$volume else "")),
      first_page = first_page
    )
  }

  query_arxiv <- function(arxiv_id) {
    url <- paste0("https://export.arxiv.org/api/query?id_list=", utils::URLencode(arxiv_id, reserved = TRUE))
    req <- httr2::req_timeout(httr2::req_headers(httr2::request(url), "User-Agent" = BIB_USER_AGENT), 15)
    resp <- httr2::req_perform(req)
    if (httr2::resp_status(resp) != 200L) return(NULL)
    xml_text <- httr2::resp_body_string(resp)
    em <- regexec("<entry>(.*?)</entry>", xml_text, perl = TRUE)
    ep <- regmatches(xml_text, em)[[1L]]
    if (length(ep) < 2L) return(NULL)
    entry_blob <- ep[2L]
    tm <- regexec("<title[^>]*>(.*?)</title>", entry_blob, perl = TRUE)
    tp <- regmatches(entry_blob, tm)[[1L]]
    pm <- regexec("<published[^>]*>(.*?)</published>", entry_blob, perl = TRUE)
    pp <- regmatches(entry_blob, pm)[[1L]]
    if (length(tp) < 2L || length(pp) < 2L) return(NULL)
    reg_title <- trimws(gsub("\\s+", " ", tp[2L], perl = TRUE))
    au_matches <- gregexpr("<author>\\s*<name>(.*?)</name>\\s*</author>", entry_blob, perl = TRUE)
    au_blobs <- regmatches(entry_blob, au_matches)[[1L]]
    surnames <- character(0)
    for (ab in au_blobs) {
      nm_only <- sub("^.*<name>(.*?)</name>.*$", "\\1", ab, perl = TRUE)
      toks <- extract_toks(nm_only)
      if (length(toks) > 0L) surnames <- c(surnames, toks[length(toks)])
    }
    years <- as.integer(substr(trimws(pp[2L]), 1L, 4L))
    um <- regexec("<updated[^>]*>(.*?)</updated>", entry_blob, perl = TRUE)
    up <- regmatches(entry_blob, um)[[1L]]
    if (length(up) >= 2L && grepl("^\\d{4}", trimws(up[2L]))) {
      years <- c(years, as.integer(substr(trimws(up[2L]), 1L, 4L)))
    }
    list(
      found = TRUE, source = "arXiv",
      doi = if (nzchar(norm_doi)) norm_doi else paste0("10.48550/arXiv.", arxiv_id),
      title = reg_title, author_surnames = as.list(surnames), years = as.list(sort(unique(years))),
      volume = "", first_page = ""
    )
  }

  invoke_fn <- function() {
    if (startsWith(tolower(norm_doi), "10.48550/arxiv.")) {
      rec <- query_datacite(norm_doi)
      if (!is.null(rec)) return(rec)
      inferred <- if (nzchar(norm_eprint)) norm_eprint else sub("^10\\.48550/arxiv\\.", "", norm_doi, ignore.case = TRUE, perl = TRUE)
      rec <- query_arxiv(inferred)
      if (!is.null(rec)) return(rec)
      return(list(found = FALSE, source = "DataCite/arXiv", doi = norm_doi, reason = "http_404"))
    }
    if (nzchar(norm_doi)) {
      rec <- tryCatch(query_crossref(norm_doi), error = function(e) NULL)
      if (!is.null(rec)) return(rec)
      rec <- tryCatch(query_datacite(norm_doi), error = function(e) NULL)
      if (!is.null(rec)) return(rec)
      return(list(found = FALSE, source = "Crossref/DataCite", doi = norm_doi, reason = "http_404"))
    }
    rec <- query_arxiv(norm_eprint)
    if (!is.null(rec)) return(rec)
    list(found = FALSE, source = "arXiv", doi = "", reason = "http_404")
  }

  tryCatch({
    if (isTRUE(use_cache)) {
      load_or_compute_cached("bib-lookup", request_payload, invoke_fn)
    } else {
      invoke_fn()
    }
  }, error = function(e) {
    list(found = FALSE, source = "network-error", doi = norm_doi, reason = conditionMessage(e))
  })
}

# Train a two-matrix next-token embedding bottleneck (E in M_{dV}, W in M_{Vd})
# on adjacent token pairs extracted from corpus lines by explicit full-batch
# gradient descent on average negative multinomial log-likelihood.
train_toy_embedding_gd <- function(corpus_lines, vocab, E0, W0, step_size = 0.5, n_steps = 150L) {
  lines_clean <- trimws(corpus_lines)
  lines_clean <- lines_clean[nzchar(lines_clean)]
  pair_left <- integer(0)
  pair_right <- integer(0)
  for (ln in lines_clean) {
    words <- strsplit(ln, "\\s+")[[1L]]
    ids <- match(words, vocab)
    if (anyNA(ids)) {
      stop("Unknown token in corpus line: ", ln)
    }
    if (length(ids) >= 2L) {
      for (k in seq_len(length(ids) - 1L)) {
        pair_left <- c(pair_left, ids[k])
        pair_right <- c(pair_right, ids[k + 1L])
      }
    }
  }
  n_pairs <- length(pair_left)
  V <- length(vocab)
  E <- E0
  W <- W0

  eval_loss_and_grads <- function(E_mat, W_mat) {
    gE <- matrix(0.0, nrow = nrow(E_mat), ncol = ncol(E_mat))
    gW <- matrix(0.0, nrow = nrow(W_mat), ncol = ncol(W_mat))
    total_loss <- 0.0
    for (m in seq_len(n_pairs)) {
      a <- pair_left[m]
      b <- pair_right[m]
      c_vec <- E_mat[, a]
      z <- as.numeric(W_mat %*% c_vec)
      z_shift <- exp(z - max(z))
      p <- z_shift / sum(z_shift)
      total_loss <- total_loss - log(p[b]) / n_pairs
      dz <- p
      dz[b] <- dz[b] - 1.0
      dz <- dz / n_pairs
      gW <- gW + outer(dz, c_vec)
      gE[, a] <- gE[, a] + as.numeric(t(W_mat) %*% dz)
    }
    list(loss = total_loss, gE = gE, gW = gW)
  }

  loss_history <- numeric(n_steps + 1L)
  snapshots <- vector("list", n_steps + 1L)
  for (step in 0:n_steps) {
    res <- eval_loss_and_grads(E, W)
    loss_history[step + 1L] <- res$loss
    snapshots[[step + 1L]] <- E
    if (step < n_steps) {
      E <- E - step_size * res$gE
      W <- W - step_size * res$gW
    }
  }

  pred_probs <- matrix(0.0, nrow = V, ncol = V, dimnames = list(vocab, vocab))
  for (a in seq_len(V)) {
    z <- as.numeric(W %*% E[, a])
    z_shift <- exp(z - max(z))
    pred_probs[a, ] <- z_shift / sum(z_shift)
  }

  list(
    E = E,
    W = W,
    pair_left = pair_left,
    pair_right = pair_right,
    loss_history = loss_history,
    snapshots = snapshots,
    pred_probs = pred_probs
  )
}
