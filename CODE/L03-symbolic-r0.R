# Lecture 3 (Case Study 3) in R: symbolic differentiation verification of the
# water-borne cholera SVIWR next-generation matrices F and V_mat via base R D(),
# matching SymPy and Julia dual-number spectral radii across (nu, delta) grids.
#
# Run from the repository root:
#   Rscript CODE/L03-symbolic-r0.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

output_dir <- file.path(repo_root, "OUTPUT")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# Exact symbolic expressions for new infection flux F_1 and transfer flux V_1, V_2
F1_expr <- quote(((beta_D * I / (S + V + I + R)) + (beta_W * W / (kappa + W))) * (S + (1 - eps) * V))
V1_expr <- quote((gamma + alpha + mu) * I)
V2_expr <- quote(delta * W - xi * I)

# Symbolic partial derivatives with respect to infected states (I, W) using base R D()
dF1_dI <- D(F1_expr, "I")
dF1_dW <- D(F1_expr, "W")
dV1_dI <- D(V1_expr, "I")
dV1_dW <- D(V1_expr, "W")
dV2_dI <- D(V2_expr, "I")
dV2_dW <- D(V2_expr, "W")

eval_sviwr_ngm <- function(parms_env) {
  N_star <- parms_env$Lambda / parms_env$mu
  S_star <- ((parms_env$omega + parms_env$mu) / (parms_env$nu + parms_env$omega + parms_env$mu)) * N_star
  V_star <- (parms_env$nu / (parms_env$nu + parms_env$omega + parms_env$mu)) * N_star

  eval_env <- list2env(c(parms_env, list(S = S_star, V = V_star, I = 0.0, R = 0.0, W = 0.0)), parent = baseenv())
  F_mat <- matrix(c(eval(dF1_dI, envir = eval_env), 0.0,
                    eval(dF1_dW, envir = eval_env), 0.0), nrow = 2L, ncol = 2L)
  V_mat <- matrix(c(eval(dV1_dI, envir = eval_env), eval(dV2_dI, envir = eval_env),
                    eval(dV1_dW, envir = eval_env), eval(dV2_dW, envir = eval_env)), nrow = 2L, ncol = 2L)

  K_ngm <- F_mat %*% solve(V_mat)
  Rc_spectral <- max(Mod(eigen(K_ngm, only.values = TRUE)$values))

  chi <- (S_star + (1.0 - parms_env$eps) * V_star) / N_star
  R0_D <- parms_env$beta_D / (parms_env$gamma + parms_env$alpha + parms_env$mu)
  R0_W <- (parms_env$beta_W * N_star * parms_env$xi) /
          (parms_env$kappa * parms_env$delta * (parms_env$gamma + parms_env$alpha + parms_env$mu))
  Rc_closed <- chi * (R0_D + R0_W)

  stopifnot(abs(Rc_spectral - Rc_closed) < 1e-12)
  list(Rc = Rc_spectral, chi = chi, F_mat = F_mat, V_mat = V_mat)
}

# Verify mass balance and exact spectral radius against baseline centralised parameters
p_base <- get_base_p()
cholera_base <- list(
  Lambda = 100000.0 * p_base$mu_human,
  mu = p_base$mu_human,
  beta_D = p_base$beta_direct,
  beta_W = p_base$beta_water,
  kappa = p_base$kappa_half_sat,
  gamma = p_base$gamma_cholera,
  alpha = 0.0,
  xi = p_base$xi_shedding,
  delta = p_base$delta_pathogen,
  nu = p_base$nu_vacc,
  omega = p_base$omega_waning,
  eps = 0.65
)
res_base <- eval_sviwr_ngm(cholera_base)

# Verify numerical conservation dS + dV + dI + dR == Lambda - mu*N - alpha*I
S <- 42000; V <- 31000; I <- 120; R <- 5000; W <- 2.5
N <- S + V + I + R
lam <- cholera_base$beta_D * I / N + cholera_base$beta_W * W / (cholera_base$kappa + W)
dS <- cholera_base$Lambda - lam * S - (cholera_base$nu + cholera_base$mu) * S + cholera_base$omega * V
dV <- cholera_base$nu * S - (1 - cholera_base$eps) * lam * V - (cholera_base$omega + cholera_base$mu) * V
dI <- lam * (S + (1 - cholera_base$eps) * V) - (cholera_base$gamma + cholera_base$alpha + cholera_base$mu) * I
dR <- cholera_base$gamma * I - cholera_base$mu * R
stopifnot(abs((dS + dV + dI + dR) - (cholera_base$Lambda - cholera_base$mu * N - cholera_base$alpha * I)) < 1e-12)

# Evaluate (nu, delta) grid matching Python L03-symbolic-r0.py
p_grid <- list(
  Lambda = 100000.0 / (67.6 * 365.0),
  mu = 1.0 / (67.6 * 365.0),
  beta_D = 0.11,
  beta_W = 0.38 / 100000.0,
  kappa = 1.0,
  gamma = 0.20,
  alpha = 0.002,
  xi = 0.50,
  omega = 1.0 / (3.0 * 365.0),
  eps = 0.65
)

nu_grid <- seq(0.0, 0.012, length.out = 61L)
delta_grid <- seq(0.18, 0.60, length.out = 61L)

rows <- vector("list", length(nu_grid) * length(delta_grid))
k_out <- 1L
for (nu_val in nu_grid) {
  for (d_val in delta_grid) {
    parms_cur <- c(p_grid, list(nu = nu_val, delta = d_val))
    rc_val <- eval_sviwr_ngm(parms_cur)$Rc
    rows[[k_out]] <- tibble::tibble(
      nu_per_day = round(nu_val, 5),
      delta_per_day = round(d_val, 4),
      R_c = round(rc_val, 5)
    )
    k_out <- k_out + 1L
  }
}

surface_df <- dplyr::bind_rows(rows)
surface_path <- file.path(output_dir, "L03-siwr-vaccination-surface.csv")
readr::write_csv(surface_df, surface_path)

r0_novax <- eval_sviwr_ngm(c(p_grid, list(nu = 0.0, delta = 0.33)))$Rc
rc_inter <- eval_sviwr_ngm(c(p_grid, list(nu = 0.005, delta = 0.45)))$Rc
cat(sprintf(
  "Verified R symbolic D() NGM: baseline Rc = %.6f; R0(no vax, delta=0.33) = %.4f; Rc(nu=0.005, delta=0.45) = %.4f\n",
  res_base$Rc, r0_novax, rc_inter
))
