# Lecture 4 (Case Study 4, Part B): synthetic-data parameter recovery audit
# exposing the classic LLM calibration bug of fitting point prevalence I(t_w)
# to weekly new case counts instead of integrated weekly incidence
# Delta C_w = C(t_w) - C(t_{w-1}).
#
# Run from the repository root:
#   Rscript CODE/L04-incidence-fitting-audit.R

repo_root <- if (dir.exists("OUTPUT")) "." else ".."
source(file.path(repo_root, "CODE/functions-and-definitions.R"))

# SIR ODE augmented with cumulative incidence accumulator C'(t) = beta * S * I / N
sir_accumulator_rhs <- function(t, state, parms) {
  with(as.list(c(state, parms)), {
    inf_flow <- beta * S * I / N
    rec_flow <- gamma * I
    list(c(-inf_flow, inf_flow - rec_flow, rec_flow, inf_flow))
  })
}

solve_sir_weekly <- function(beta, gamma, N, I0, week_days) {
  times <- sort(unique(c(0, week_days)))
  init <- c(S = N - I0, I = I0, R = 0, C = I0)
  sol <- as.data.frame(deSolve::ode(
    y = init,
    times = times,
    func = sir_accumulator_rhs,
    parms = list(beta = beta, gamma = gamma, N = N),
    method = "lsoda"
  ))
  sol_weeks <- sol %>% filter(time %in% c(0, week_days))
  tibble(
    week = seq_along(week_days),
    day = week_days,
    prevalence_I = sol_weeks$I[-1],
    weekly_incidence = diff(sol_weeks$C)
  )
}

# 1. Generate synthetic weekly case observations from known ground truth
p_base <- get_base_p()
N_pop <- 10000
I0_pop <- 20
beta_true <- 0.45   # day^-1
gamma_true <- 0.25  # day^-1 (mean infectious duration 4 days < 7-day reporting window!)
R0_true <- beta_true / gamma_true
week_days <- seq(7, 84, by = 7)

set.seed(2026L)
truth_df <- solve_sir_weekly(beta_true, gamma_true, N_pop, I0_pop, week_days) %>%
  mutate(observed_weekly_cases = rpois(n(), lambda = pmax(0.1, weekly_incidence)))

# 2. Naive LLM calibration: fits point prevalence I(t_w) directly to weekly new cases!
loss_naive_prevalence <- function(log_par) {
  b <- exp(log_par[1])
  g <- exp(log_par[2])
  sim <- solve_sir_weekly(b, g, N_pop, I0_pop, week_days)
  sum((sim$prevalence_I - truth_df$observed_weekly_cases)^2)
}

fit_naive <- optim(
  par = log(c(0.35, 0.20)),
  fn = loss_naive_prevalence,
  method = "Nelder-Mead",
  control = list(maxit = 1500)
)
beta_naive <- exp(fit_naive$par[1])
gamma_naive <- exp(fit_naive$par[2])

# 3. Mechanistically consistent calibration: fits Delta C_w = C(t_w) - C(t_{w-1})
loss_correct_incidence <- function(log_par) {
  b <- exp(log_par[1])
  g <- exp(log_par[2])
  sim <- solve_sir_weekly(b, g, N_pop, I0_pop, week_days)
  # Negative Poisson log-likelihood up to additive data constant
  mu_w <- pmax(1e-8, sim$weekly_incidence)
  sum(mu_w - truth_df$observed_weekly_cases * log(mu_w))
}

fit_correct <- optim(
  par = log(c(0.35, 0.20)),
  fn = loss_correct_incidence,
  method = "Nelder-Mead",
  control = list(maxit = 1500)
)
beta_correct <- exp(fit_correct$par[1])
gamma_correct <- exp(fit_correct$par[2])

# Evaluate fitted trajectories against true weekly incidence and true prevalence
sim_naive <- solve_sir_weekly(beta_naive, gamma_naive, N_pop, I0_pop, week_days)
sim_correct <- solve_sir_weekly(beta_correct, gamma_correct, N_pop, I0_pop, week_days)

traj_out <- truth_df %>%
  transmute(
    week = week,
    day = day,
    observed_weekly_cases = observed_weekly_cases,
    true_weekly_incidence = round(weekly_incidence, 2),
    true_point_prevalence = round(prevalence_I, 2),
    naive_fitted_prevalence = round(sim_naive$prevalence_I, 2),
    naive_implied_incidence = round(sim_naive$weekly_incidence, 2),
    correct_fitted_incidence = round(sim_correct$weekly_incidence, 2)
  )

summary_out <- tibble(
  estimator = c(
    "Ground truth",
    "Naive LLM fit (prevalence I(t_w) matched to weekly cases)",
    "Correct accumulator fit (Delta C_w matched via Poisson likelihood)"
  ),
  beta_per_day = round(c(beta_true, beta_naive, beta_correct), 4),
  gamma_per_day = round(c(gamma_true, gamma_naive, gamma_correct), 4),
  infectious_days = round(1 / c(gamma_true, gamma_naive, gamma_correct), 2),
  R0_estimate = round(c(R0_true, beta_naive / gamma_naive, beta_correct / gamma_correct), 3)
)

output_dir <- file.path(repo_root, "OUTPUT")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
write_csv(traj_out, file.path(output_dir, "L04-incidence-vs-prevalence-fit.csv"))
write_csv(summary_out, file.path(output_dir, "L04-parameter-recovery-summary.csv"))

print(summary_out)
