# Lecture 4 (Case Study 5) in R: identifying an unknown multivariate
# transmission rate beta(z(t)) inside a non-autonomous SIRS ODE on CPU for
# Gamo Zone / Arba Minch malaria.
#
# Run from the repository root:
#   Rscript CODE/run-L04-sirs-forcing-cpu.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

data_dir <- file.path(repo_root, "DATA")
out_dir <- file.path(repo_root, "OUTPUT")
dir.create(data_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

BASE_P <- get_base_p()
N_POP <- BASE_P$N_arba_minch
MU_HUMAN <- 1.0 / (67.6 * 365.0)
GAMMA_REC <- BASE_P$gamma_malaria
OMEGA_WANE <- 1.0 / 160.0
REPORTING_RHO <- 0.14
BETA_MAX <- 0.16

build_daily_covariates <- function(half_days) {
  t <- as.numeric(half_days)
  w <- 2.0 * pi * (t / 365.0)

  belg_base <- 4.0 * exp(-0.5 * (sin(0.5 * (w - 2.0 * pi * 130.0 / 365.0)) / 0.23)^2)
  kiremt_base <- 5.8 * exp(-0.5 * (sin(0.5 * (w - 2.0 * pi * 295.0 / 365.0)) / 0.26)^2)

  rain_anom <- (
    5.4 * exp(-0.5 * ((t - 265.0) / 18.0)^2) +
    5.8 * exp(-0.5 * ((t - 495.0) / 18.0)^2) +
    1.2 * exp(-0.5 * ((t - 855.0) / 24.0)^2) +
    5.8 * exp(-0.5 * ((t - 1015.0) / 28.0)^2)
  )
  subseasonal_rain <- 0.85 * sin(2.0 * pi * t / 43.0 + 0.5) + 0.65 * cos(2.0 * pi * t / 29.0)
  rain <- pmin(pmax(0.9 + belg_base + kiremt_base + rain_anom + subseasonal_rain, 0.2), 13.5)

  temp <- (
    27.4 +
    1.7 * cos(w - 2.0 * pi * 45.0 / 365.0) -
    0.22 * rain +
    0.9 * sin(2.0 * pi * t / 53.0) +
    1.8 * exp(-0.5 * ((t - 310.0) / 26.0)^2) +
    1.8 * exp(-0.5 * ((t - 670.0) / 26.0)^2) +
    1.1 * exp(-0.5 * ((t - 855.0) / 25.0)^2)
  )

  humidity <- pmin(pmax(50.0 + 2.7 * rain - 0.8 * (temp - 26.0) + 4.5 * sin(2.0 * pi * t / 37.0), 36.0), 88.0)
  lake_idx <- pmin(pmax(0.52 * sin(w - 2.0 * pi * 320.0 / 365.0) + 0.38 * cos(2.0 * pi * t / 145.0), -1.0), 1.0)

  pulse <- function(t_arr, t_start, amp) {
    dt_p <- t_arr - t_start
    ifelse(dt_p >= 0.0, amp * exp(-dt_p / 80.0) * (1.0 - exp(-dt_p / 6.0)), 0.0)
  }
  irs_cov <- pmin(pmax(0.10 + pulse(t, 240.0, 0.65) + pulse(t, 485.0, 0.65) + pulse(t, 955.0, 0.68), 0.0), 0.90)

  raw_mat <- rbind(rain, temp, humidity, lake_idx, irs_cov)
  train_mask <- t <= 728.0
  mu_tr <- rowMeans(raw_mat[, train_mask, drop = FALSE])
  sd_tr <- sqrt(rowMeans((raw_mat[, train_mask, drop = FALSE] - mu_tr)^2)) + 1e-8
  z_std <- (raw_mat - mu_tr) / sd_tr

  list(
    z_std = z_std,
    raw = list(rain_mm = rain, temp_c = temp, humidity_pct = humidity, lake_idx = lake_idx, irs_cov = irs_cov)
  )
}

ground_truth_beta <- function(raw) {
  rain_suit <- exp(-0.5 * ((raw$rain_mm - 6.4) / 1.95)^2)
  temp_suit <- exp(-0.5 * ((raw$temp_c - 27.5) / 1.85)^2)
  hum_boost <- 1.0 / (1.0 + exp(-(raw$humidity_pct - 58.0) / 6.0))
  seepage <- 0.011 * (1.0 + 0.50 * tanh(raw$lake_idx))
  raw_rate <- (0.040 + seepage + 0.055 * rain_suit * temp_suit * (0.50 + 0.50 * hum_boost)) * (1.0 - 0.52 * raw$irs_cov)
  pmin(pmax(raw_rate, 0.018), BETA_MAX - 0.005)
}

eval_calendar_fourier_beta <- function(t_arr, c_param) {
  w <- 2.0 * pi * (t_arr / 365.0)
  lin <- pmin(pmax(c_param[1] + c_param[2] * cos(w) + c_param[3] * sin(w) + c_param[4] * cos(2.0 * w) + c_param[5] * sin(2.0 * w), -30.0), 30.0)
  BETA_MAX / (1.0 + exp(-lin))
}

eval_linear_cov_beta <- function(z_std, param) {
  lin <- pmin(pmax(as.numeric(crossprod(param[1:5], z_std)) + param[6], -30.0), 30.0)
  BETA_MAX / (1.0 + exp(-lin))
}

eval_twolayer_cov_beta <- function(z_std, theta, hidden_width = 6L) {
  p_in <- nrow(z_std)
  n_w1 <- hidden_width * p_in
  W1 <- matrix(theta[seq_len(n_w1)], nrow = hidden_width, ncol = p_in)
  b1 <- theta[(n_w1 + 1L):(n_w1 + hidden_width)]
  w2 <- theta[(n_w1 + hidden_width + 1L):(n_w1 + 2L * hidden_width)]
  b2 <- theta[n_w1 + 2L * hidden_width + 1L]

  a1 <- tanh(W1 %*% z_std + b1)
  z2 <- pmin(pmax(as.numeric(crossprod(w2, a1)) + b2, -30.0), 30.0)
  BETA_MAX / (1.0 + exp(-z2))
}

integrate_sirs_rk4_fast <- compiler::cmpfun(function(beta_half, n_weeks) {
  total_days <- 7L * n_weeks
  s_v <- 0.58 * N_POP
  i_v <- 0.016 * N_POP
  r_v <- N_POP - s_v - i_v
  c_v <- 0.0

  mu <- MU_HUMAN
  gam <- GAMMA_REC
  om <- OMEGA_WANE
  n_pop <- N_POP
  inv_n <- 1.0 / n_pop
  gam_mu <- gam + mu
  om_mu <- om + mu

  weekly_rep <- numeric(n_weeks)
  daily_rec <- matrix(0.0, nrow = total_days + 1L, ncol = 4L)
  daily_rec[1L, ] <- c(s_v, i_v, r_v, beta_half[1L])

  prev_c <- 0.0
  for (day in seq_len(total_days)) {
    h <- 2L * (day - 1L) + 1L
    b0 <- beta_half[h]
    bm <- beta_half[h + 1L]
    b1 <- beta_half[h + 2L]

    inf1 <- b0 * s_v * i_v * inv_n
    ks1 <- mu * (n_pop - s_v) - inf1 + om * r_v
    ki1 <- inf1 - gam_mu * i_v
    kr1 <- gam * i_v - om_mu * r_v

    s2 <- s_v + 0.5 * ks1
    i2 <- i_v + 0.5 * ki1
    r2 <- r_v + 0.5 * kr1
    inf2 <- bm * s2 * i2 * inv_n
    ks2 <- mu * (n_pop - s2) - inf2 + om * r2
    ki2 <- inf2 - gam_mu * i2
    kr2 <- gam * i2 - om_mu * r2

    s3 <- s_v + 0.5 * ks2
    i3 <- i_v + 0.5 * ki2
    r3 <- r_v + 0.5 * kr2
    inf3 <- bm * s3 * i3 * inv_n
    ks3 <- mu * (n_pop - s3) - inf3 + om * r3
    ki3 <- inf3 - gam_mu * i3
    kr3 <- gam * i3 - om_mu * r3

    s4 <- s_v + ks3
    i4 <- i_v + ki3
    r4 <- r_v + kr3
    inf4 <- b1 * s4 * i4 * inv_n
    ks4 <- mu * (n_pop - s4) - inf4 + om * r4
    ki4 <- inf4 - gam_mu * i4
    kr4 <- gam * i4 - om_mu * r4

    s_v <- s_v + (ks1 + 2.0 * ks2 + 2.0 * ks3 + ks4) / 6.0
    i_v <- i_v + (ki1 + 2.0 * ki2 + 2.0 * ki3 + ki4) / 6.0
    r_v <- r_v + (kr1 + 2.0 * kr2 + 2.0 * kr3 + kr4) / 6.0
    c_v <- c_v + (inf1 + 2.0 * inf2 + 2.0 * inf3 + inf4) / 6.0

    daily_rec[day + 1L, ] <- c(s_v, i_v, r_v, b1)
    if (day %% 7L == 0L) {
      weekly_rep[day %/% 7L] <- REPORTING_RHO * (c_v - prev_c)
      prev_c <- c_v
    }
  }
  list(weekly = weekly_rep, daily = daily_rec)
})

lm_fit_local <- function(residual_fn, x0, max_iter = 25L, tol = 1e-6, fd_eps = 1e-5) {
  x <- as.numeric(x0)
  r <- residual_fn(x)
  cost <- 0.5 * sum(r^2)
  lambda <- 1e-3
  n_p <- length(x)
  n_r <- length(r)
  J <- matrix(0.0, nrow = n_r, ncol = n_p)

  for (iter in seq_len(max_iter)) {
    for (j in seq_len(n_p)) {
      h <- fd_eps * max(1.0, abs(x[j]))
      xp <- x
      xp[j] <- x[j] + h
      J[, j] <- (residual_fn(xp) - r) / h
    }
    jtj <- crossprod(J)
    jtr <- crossprod(J, r)
    if (max(abs(jtr)) < tol) break

    accepted <- FALSE
    d_scale <- pmax(diag(jtj), 1e-6)
    for (k in seq_len(10L)) {
      lhs <- jtj + diag(lambda * d_scale + 1e-8, nrow = n_p, ncol = n_p)
      step <- tryCatch(-as.numeric(solve(lhs, jtr)), error = function(e) rep(0.0, n_p))
      x_cand <- x + step
      r_cand <- residual_fn(x_cand)
      cost_cand <- 0.5 * sum(r_cand^2)
      if (cost_cand < cost) {
        rel_impr <- (cost - cost_cand) / max(1.0, cost)
        x <- x_cand
        r <- r_cand
        cost <- cost_cand
        lambda <- max(lambda * 0.3, 1e-8)
        accepted <- TRUE
        if (rel_impr < tol && sqrt(sum(step^2)) < tol) {
          return(list(par = x, cost = cost))
        }
        break
      } else {
        lambda <- lambda * 5.0
      }
    }
    if (!accepted) break
  }
  list(par = x, cost = cost)
}

fit_blackbox_cov_mlp <- function(z_week_tr, y_train, z_week_all) {
  set.seed(2026L)
  p_in <- nrow(z_week_tr)
  m_hidden <- 7L
  y_scale <- max(y_train)
  n_w1 <- m_hidden * p_in
  theta0 <- rnorm(n_w1 + 2L * m_hidden + 1L, sd = 0.35)

  eval_net <- function(th, z_mat) {
    W1 <- matrix(th[seq_len(n_w1)], nrow = m_hidden, ncol = p_in)
    b1 <- th[(n_w1 + 1L):(n_w1 + m_hidden)]
    w2 <- th[(n_w1 + m_hidden + 1L):(n_w1 + 2L * m_hidden)]
    b2 <- th[n_w1 + 2L * m_hidden + 1L]
    y_scale * (as.numeric(crossprod(w2, tanh(W1 %*% z_mat + b1))) + b2)
  }

  fit <- lm_fit_local(function(th) {
    c((eval_net(th, z_week_tr) - y_train) / y_scale, 0.015 * th)
  }, theta0, max_iter = 45L)
  list(pred = eval_net(fit$par, z_week_all), n_params = length(theta0))
}

set.seed(2026L)
n_weeks <- 156L
n_train <- 104L
total_days <- 7L * n_weeks

half_grid_all <- seq(0.0, total_days, by = 0.5)
n_half_train <- 2L * (7L * n_train) + 1L
half_grid_tr <- half_grid_all[seq_len(n_half_train)]

covs <- build_daily_covariates(half_grid_all)
z_std_all <- covs$z_std
raw_all <- covs$raw
z_std_tr <- z_std_all[, seq_len(n_half_train), drop = FALSE]

beta_true_half <- ground_truth_beta(raw_all)
true_weekly <- integrate_sirs_rk4_fast(beta_true_half, n_weeks)$weekly
obs_cases <- as.numeric(rpois(n_weeks, lambda = pmax(1.0, true_weekly)))
y_train <- obs_cases[seq_len(n_train)]

wk_end_h_idx <- 2L * 7L * seq_len(n_weeks) + 1L
data_df <- tibble::tibble(
  week = seq_len(n_weeks),
  day_end = 7L * seq_len(n_weeks),
  in_train_split = seq_len(n_weeks) <= n_train,
  observed_cases = as.integer(obs_cases),
  noiseless_incidence = round(true_weekly, 2),
  lagged_rain_mm = round(raw_all$rain_mm[wk_end_h_idx], 2),
  temp_c = round(raw_all$temp_c[wk_end_h_idx], 2),
  humidity_pct = round(raw_all$humidity_pct[wk_end_h_idx], 1),
  lake_index = round(raw_all$lake_idx[wk_end_h_idx], 3),
  irs_coverage = round(raw_all$irs_cov[wk_end_h_idx], 3)
)
readr::write_csv(data_df, file.path(data_dir, "gamo-seasonal-malaria-weekly.csv"))

t0 <- proc.time()[["elapsed"]]
res_cal <- lm_fit_local(function(c_p) {
  integrate_sirs_rk4_fast(eval_calendar_fourier_beta(half_grid_tr, c_p), n_train)$weekly - y_train
}, c(-0.3, 0.2, 0.2, 0.1, 0.1), max_iter = 35L)
cal_sec <- proc.time()[["elapsed"]] - t0
beta_cal_half <- eval_calendar_fourier_beta(half_grid_all, res_cal$par)
pred_cal <- integrate_sirs_rk4_fast(beta_cal_half, n_weeks)$weekly

t0 <- proc.time()[["elapsed"]]
res_lin <- lm_fit_local(function(prm) {
  integrate_sirs_rk4_fast(eval_linear_cov_beta(z_std_tr, prm), n_train)$weekly - y_train
}, c(0.1, 0.1, 0.1, 0.0, -0.3, -0.3), max_iter = 35L)
lin_sec <- proc.time()[["elapsed"]] - t0
beta_lin_half <- eval_linear_cov_beta(z_std_all, res_lin$par)
pred_lin <- integrate_sirs_rk4_fast(beta_lin_half, n_weeks)$weekly

t0 <- proc.time()[["elapsed"]]
t_norm <- 2.0 * (seq_len(n_weeks) / n_train) - 1.0
z_wk_all <- rbind(z_std_all[, wk_end_h_idx, drop = FALSE], t_norm)
mlp_out <- fit_blackbox_cov_mlp(z_wk_all[, seq_len(n_train), drop = FALSE], y_train, z_wk_all)
pred_mlp <- mlp_out$pred
mlp_params <- mlp_out$n_params
mlp_sec <- proc.time()[["elapsed"]] - t0

y_scale_tr <- sqrt(mean((y_train - mean(y_train))^2))
t0 <- proc.time()[["elapsed"]]
best_res <- NULL
for (seed_try in c(2026L, 2027L, 2028L)) {
  set.seed(seed_try)
  th0 <- rnorm(43L, sd = 0.25)
  th0[43L] <- -0.3
  cand <- lm_fit_local(function(th) {
    c((integrate_sirs_rk4_fast(eval_twolayer_cov_beta(z_std_tr, th), n_train)$weekly - y_train) / y_scale_tr, 0.045 * th)
  }, th0, max_iter = 25L)
  if (is.null(best_res) || cand$cost < best_res$cost) {
    best_res <- cand
  }
}
ode_nn_sec <- proc.time()[["elapsed"]] - t0
beta_nn_half <- eval_twolayer_cov_beta(z_std_all, best_res$par)
sim_nn <- integrate_sirs_rk4_fast(beta_nn_half, n_weeks)
pred_nn <- sim_nn$weekly
daily_nn <- sim_nn$daily

pop_err <- max(abs(daily_nn[, 1L] + daily_nn[, 2L] + daily_nn[, 3L] - N_POP))
stopifnot(pop_err < 1e-5 && min(daily_nn[, 1L:3L]) > 0.0)

pred_df <- tibble::tibble(
  week = seq_len(n_weeks),
  day_end = 7L * seq_len(n_weeks),
  regime = ifelse(seq_len(n_weeks) <= n_train, "Training (Years 1-2)", "Out-of-sample anomaly (Year 3)"),
  observed_cases = as.integer(obs_cases),
  true_incidence = round(true_weekly, 2),
  calendar_sirs_pred = round(pred_cal, 2),
  linear_cov_sirs_pred = round(pred_lin, 2),
  blackbox_mlp_pred = round(pred_mlp, 2),
  multivar_sirs_pred = round(pred_nn, 2)
)
readr::write_csv(pred_df, file.path(out_dir, "L04-forcing-weekly-predictions.csv"))

beta_df <- tibble::tibble(
  week = seq_len(n_weeks),
  day_end = 7L * seq_len(n_weeks),
  true_beta = vapply(seq_len(n_weeks), function(wk) round(mean(beta_true_half[(2L * 7L * (wk - 1L) + 1L):(2L * 7L * wk + 1L)]), 5), numeric(1L)),
  identified_multivar_beta = vapply(seq_len(n_weeks), function(wk) round(mean(beta_nn_half[(2L * 7L * (wk - 1L) + 1L):(2L * 7L * wk + 1L)]), 5), numeric(1L)),
  calendar_fourier_beta = vapply(seq_len(n_weeks), function(wk) round(mean(beta_cal_half[(2L * 7L * (wk - 1L) + 1L):(2L * 7L * wk + 1L)]), 5), numeric(1L)),
  linear_cov_beta = vapply(seq_len(n_weeks), function(wk) round(mean(beta_lin_half[(2L * 7L * (wk - 1L) + 1L):(2L * 7L * wk + 1L)]), 5), numeric(1L))
)
readr::write_csv(beta_df, file.path(out_dir, "L04-forcing-recovered-beta.csv"))

rmse <- function(a, b) sqrt(mean((a - b)^2))
tr_idx <- seq_len(n_train)
te_idx <- (n_train + 1L):n_weeks
metrics_df <- tibble::tibble(
  model = c(
    "Calendar Fourier SIRS (t mod 365)",
    "Single-layer affine SIRS on z(t)",
    "Black-box network f_theta(z, t)",
    "Two-layer ansatz SIRS on z(t)"
  ),
  neural_params = c(5L, 6L, mlp_params, 43L),
  cpu_train_sec = round(c(cal_sec, lin_sec, mlp_sec, ode_nn_sec), 2),
  train_rmse_cases = round(c(
    rmse(pred_cal[tr_idx], true_weekly[tr_idx]),
    rmse(pred_lin[tr_idx], true_weekly[tr_idx]),
    rmse(pred_mlp[tr_idx], true_weekly[tr_idx]),
    rmse(pred_nn[tr_idx], true_weekly[tr_idx])
  ), 1),
  forecast_rmse_cases = round(c(
    rmse(pred_cal[te_idx], true_weekly[te_idx]),
    rmse(pred_lin[te_idx], true_weekly[te_idx]),
    rmse(pred_mlp[te_idx], true_weekly[te_idx]),
    rmse(pred_nn[te_idx], true_weekly[te_idx])
  ), 1),
  conserves_population = c(TRUE, TRUE, FALSE, TRUE)
)
readr::write_csv(metrics_df, file.path(out_dir, "L04-forcing-metrics.csv"))
print(metrics_df)
