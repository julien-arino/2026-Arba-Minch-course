# Lecture 1 companion script: universal approximation on a compact interval vs
# mechanistic ODE extrapolation.
#
# Run from the repository root:
#   Rscript CODE/L01-mlp-piecewise-demo.R

source("CODE/functions-and-definitions.R")

if (!dir.exists("OUTPUT")) {
  dir.create("OUTPUT", recursive = TRUE)
}

# Load centralised model and optimisation parameters
p <- get_base_p()

# Integrate the true deterministic Kermack-McKendrick SIR ODE on [0, 80] days
sir_traj <- simulate_sir(p)

# Restrict training observations to the compact interval K = [0, t_train_max].
# This mimics fitting a function approximator to epidemic prevalence up to just
# after the epidemic peak, then asking what happens for t > t_train_max.
train_df <- sir_traj %>% filter(time <= p$t_train_max)

# Fit two 2-layer max(0, z) piecewise-affine networks on K = [0, t_train_max]:
#   - a coarse network with m = 4 interior hinge hyperplanes
#   - a finer network with m = 18 interior hinge hyperplanes
net_coarse <- fit_relu_hinge_net(train_df$time, train_df$I, n_units = p$hinge_widths[1])
net_fine   <- fit_relu_hinge_net(train_df$time, train_df$I, n_units = p$hinge_widths[2])

# Evaluate both networks across the entire horizon [0, t_end], including the
# unseen extrapolation interval (t_train_max, t_end].
fit_comparison <- sir_traj %>%
  mutate(
    in_compact_train = time <= p$t_train_max,
    pred_hinge_4  = eval_relu_hinge_net(net_coarse, time),
    pred_hinge_18 = eval_relu_hinge_net(net_fine, time)
  )

write_csv(fit_comparison, "OUTPUT/L01-piecewise-sir-fit.csv")

# Also train a smooth 2-layer tanh network via explicit reverse-mode automatic
# differentiation and gradient descent to record empirical risk vs iteration.
gd_fit <- train_two_layer_mlp_gd(
  x_train = train_df$time,
  y_train = train_df$I,
  hidden_width = p$mlp_hidden_width,
  step_size = p$gd_step_size,
  n_steps = p$gd_steps
)

gd_trace_df <- tibble(
  iteration = seq_along(gd_fit$loss_history),
  empirical_risk = gd_fit$loss_history
)

write_csv(gd_trace_df, "OUTPUT/L01-gd-loss-trace.csv")

# Evaluate Boltzmann-Gibbs simplex distributions across temperatures on 5 candidate
# continuation scores z in R^5 for the Lecture 1 temperature figure.
candidate_labels <- c("I(t)", "S(t)", "R_0", "beta", "noise")
z_scores <- c(2.6, 1.7, 1.1, 0.2, -1.0)

boltzmann_rows <- lapply(p$temperatures, function(temp) {
  probs <- boltzmann_gibbs(z_scores, temperature = temp)
  tibble(
    temperature = temp,
    entropy_nats = shannon_entropy(probs),
    symbol = factor(candidate_labels, levels = candidate_labels),
    score = z_scores,
    probability = probs
  )
})

boltzmann_df <- bind_rows(boltzmann_rows)
write_csv(boltzmann_df, "OUTPUT/L01-boltzmann-simplex.csv")

message("Saved Lecture 1 numerical outputs in OUTPUT/.")
