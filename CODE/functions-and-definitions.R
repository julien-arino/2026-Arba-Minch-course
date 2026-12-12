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
    temperatures = c(0.15, 0.75, 2.50)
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
