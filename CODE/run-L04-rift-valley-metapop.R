# Lecture 4 (Case Study 6) in R: 5-patch coupled SIR metapopulation model
# along the Southern Rift Valley road corridor verifying column-sum movement
# conservation 1^T M = 0^T, total human conservation and global NGM R_0.
#
# Run from the repository root:
#   Rscript CODE/run-L04-rift-valley-metapop.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

data_dir <- file.path(repo_root, "DATA")
out_dir <- file.path(repo_root, "OUTPUT")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

build_movement_matrix <- function(corridor_df, mobility_df) {
  n_p <- nrow(corridor_df)
  pops <- as.numeric(corridor_df$population)
  M <- matrix(0.0, nrow = n_p, ncol = n_p)

  for (k in seq_len(nrow(mobility_df))) {
    q <- as.integer(mobility_df$origin_id[k])
    p <- as.integer(mobility_df$dest_id[k])
    M[p, q] <- M[p, q] + as.numeric(mobility_df$daily_travellers[k]) / pops[q]
  }
  for (q in seq_len(n_p)) {
    M[q, q] <- -sum(M[-q, q])
  }
  M
}

metapop_rhs <- function(u, parms, t_val) {
  n_p <- parms$n_patches
  S <- u[seq_len(n_p)]
  I <- u[(n_p + 1L):(2L * n_p)]
  R <- u[(2L * n_p + 1L):(3L * n_p)]
  N_vec <- S + I + R

  inf_vec <- parms$beta * S * I / N_vec
  rec_vec <- parms$gamma * I

  dS <- -inf_vec + as.numeric(parms$M %*% S)
  dI <- inf_vec - rec_vec + as.numeric(parms$M %*% I)
  dR <- rec_vec + as.numeric(parms$M %*% R)
  c(dS, dI, dR)
}

corridor_df <- readr::read_csv(file.path(data_dir, "southern-rift-valley-corridor.csv"), show_col_types = FALSE)
mobility_df <- readr::read_csv(file.path(data_dir, "southern-rift-valley-mobility.csv"), show_col_types = FALSE)

n_p <- nrow(corridor_df)
M <- build_movement_matrix(corridor_df, mobility_df)

col_sums <- colSums(M)
stopifnot(max(abs(col_sums)) < 1e-14)

beta_vec <- as.numeric(corridor_df$baseline_beta_day)
gamma_vec <- as.numeric(corridor_df$baseline_gamma_day)
local_R0 <- beta_vec / gamma_vec

F_mat <- diag(beta_vec, nrow = n_p, ncol = n_p)
V_mat <- diag(gamma_vec, nrow = n_p, ncol = n_p) - M
R0_global <- max(Mod(eigen(F_mat %*% solve(V_mat), only.values = TRUE)$values))

pops <- as.numeric(corridor_df$population)
I0 <- c(0.0, 0.0, 0.0, 45.0, 20.0)
S0 <- pops - I0
R0_init <- numeric(n_p)
u0 <- c(S0, I0, R0_init)

parms <- list(n_patches = n_p, beta = beta_vec, gamma = gamma_vec, M = M)
rk_sol <- rk4_integrate(metapop_rhs, u0, c(0.0, 160.0), 0.25, parms)

total_init <- sum(pops)
max_drift <- max(abs(rowSums(rk_sol$traj) - total_init))
stopifnot(max_drift < 1e-6)

day_rows <- as.integer(round(0:160 / 0.25)) + 1L
traj_rows <- vector("list", length(day_rows) * n_p)
k_out <- 1L
for (idx in day_rows) {
  d_val <- rk_sol$times[idx]
  for (p in seq_len(n_p)) {
    S_p <- rk_sol$traj[idx, p]
    I_p <- rk_sol$traj[idx, n_p + p]
    R_p <- rk_sol$traj[idx, 2L * n_p + p]
    N_p <- S_p + I_p + R_p
    traj_rows[[k_out]] <- tibble::tibble(
      day = d_val,
      patch_id = p,
      city = corridor_df$city[p],
      elevation_m = as.integer(corridor_df$elevation_m[p]),
      local_R0 = round(local_R0[p], 3),
      prevalence_I = round(I_p, 3),
      prevalence_per_1000 = round(1000.0 * I_p / N_p, 4)
    )
    k_out <- k_out + 1L
  }
}
traj_df <- dplyr::bind_rows(traj_rows)
readr::write_csv(traj_df, file.path(out_dir, "L04-rift-valley-trajectories.csv"))

sum_rows <- vector("list", n_p)
for (p in seq_len(n_p)) {
  sub <- traj_df %>% dplyr::filter(patch_id == p)
  pk_idx <- which.max(sub$prevalence_I)
  sum_rows[[p]] <- tibble::tibble(
    patch_id = p,
    city = corridor_df$city[p],
    elevation_m = as.integer(corridor_df$elevation_m[p]),
    population = as.integer(corridor_df$population[p]),
    local_R0 = round(local_R0[p], 2),
    global_R0 = round(R0_global, 3),
    peak_day = as.integer(round(sub$day[pk_idx])),
    peak_I = round(sub$prevalence_I[pk_idx], 1),
    peak_per_1000 = round(sub$prevalence_per_1000[pk_idx], 3)
  )
}
readr::write_csv(dplyr::bind_rows(sum_rows), file.path(out_dir, "L04-rift-valley-summary.csv"))

cat(sprintf(
  "Verified Southern Rift Valley metapopulation: R0_global = %.3f, max conservation drift = %.3e\n",
  R0_global, max_drift
))
