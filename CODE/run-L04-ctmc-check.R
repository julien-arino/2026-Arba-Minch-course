# Lecture 4 (Case Study 4, Part A) in R: exact Doob-Gillespie CTMC ensemble vs
# deterministic SIR ODE on a daily grid using shared definitions.
#
# Run from the repository root:
#   Rscript CODE/run-L04-ctmc-check.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

output_dir <- file.path(repo_root, "OUTPUT")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

sir_ode_with_cum <- function(u, p, t_val) {
  S <- u[1L]
  I <- u[2L]
  R <- u[3L]
  N <- S + I + R
  inf_flow <- p$beta_sir * S * I / N
  rec_flow <- p$gamma_sir * I
  c(-inf_flow, inf_flow - rec_flow, rec_flow, inf_flow)
}

p <- get_base_p()
N_int <- as.integer(round(p$N_cluster))
I0_int <- as.integer(round(p$I0_cluster))

u0 <- c(N_int - I0_int, I0_int, 0.0, I0_int)
rk_sol <- rk4_integrate(sir_ode_with_cum, u0, c(0.0, p$t_end_cluster), 0.05, p)
days <- seq(0.0, p$t_end_cluster, by = 1.0)
day_indices <- as.integer(round(days / 0.05)) + 1L
ode_I <- rk_sol$traj[day_indices, 2L]
ode_C <- rk_sol$traj[day_indices, 4L]

n_sims <- 250L
n_days <- length(days)
I_mat <- matrix(0.0, nrow = n_days, ncol = n_sims)
for (m in seq_len(n_sims)) {
  set.seed(2026000L + m)
  sim <- gillespie_sir_single(N_int, I0_int, p$beta_sir, p$gamma_sir, p$t_end_cluster)
  I_mat[, m] <- sim$I
}

df_out <- tibble::tibble(
  day = days,
  ode_prevalence_I = round(ode_I, 3),
  ode_cum_infections = round(ode_C, 3),
  ctmc_mean_I = round(rowMeans(I_mat), 3),
  ctmc_q10_I = round(apply(I_mat, 1L, stats::quantile, probs = 0.10, names = FALSE), 3),
  ctmc_q90_I = round(apply(I_mat, 1L, stats::quantile, probs = 0.90, names = FALSE), 3),
  ctmc_sample1_I = I_mat[, 1L],
  ctmc_sample2_I = I_mat[, 2L],
  ctmc_sample3_I = I_mat[, 3L]
)

out_csv <- file.path(output_dir, "L04-ctmc-vs-ode.csv")
readr::write_csv(df_out, out_csv)
cat(sprintf("Wrote %s across %d exact CTMC realisations.\n", out_csv, n_sims))
