# Lecture 4 (Case Study 4, Part B) in Julia: synthetic-data parameter recovery
# audit exposing the calibration bug of fitting point prevalence I(t_w) to
# weekly new case counts instead of integrated weekly incidence Delta C_w.
#
# Run from the repository root:
#   julia CODE/L04-incidence-fitting-audit.jl

using CSV
using DataFrames
using Random

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

function sir_accumulator_rhs!(du, u, parms, _t)
    S, I, _R, _C = u
    inf_flow = parms.beta * S * I / parms.N
    rec_flow = parms.gamma * I
    du[1] = -inf_flow
    du[2] = inf_flow - rec_flow
    du[3] = rec_flow
    du[4] = inf_flow
    return nothing
end

function solve_sir_weekly(beta::Float64, gamma::Float64, N::Float64, I0::Float64, week_days::Vector{Float64})
    u0 = [N - I0, I0, 0.0, I0]
    dt = 0.25
    parms = (beta = beta, gamma = gamma, N = N)
    _times, traj = rk4_integrate(sir_accumulator_rhs!, u0, (0.0, week_days[end]), dt, parms)
    idx_weeks = [round(Int, d / dt) + 1 for d in vcat([0.0], week_days)]
    prevalence_I = traj[idx_weeks[2:end], 2]
    weekly_incidence = diff(traj[idx_weeks, 4])
    return prevalence_I, weekly_incidence
end

function main()
    output_dir = joinpath(REPO_ROOT, "OUTPUT")
    mkpath(output_dir)
    p_base = get_base_p()
    N_pop = Float64(p_base.N)
    I0_pop = 20.0
    beta_true = 0.45
    gamma_true = 0.25
    R0_true = beta_true / gamma_true
    week_days = collect(7.0:7.0:84.0)

    rng = MersenneTwister(2026)
    true_prev, true_inc = solve_sir_weekly(beta_true, gamma_true, N_pop, I0_pop, week_days)
    observed = [Float64(sample_poisson(rng, max(0.1, lam))) for lam in true_inc]

    fit_naive = nelder_mead_optimize(log.(Float64[0.35, 0.20]); max_iter = 1500) do log_par
        b, g = exp(log_par[1]), exp(log_par[2])
        prev_sim, _ = solve_sir_weekly(b, g, N_pop, I0_pop, week_days)
        sum((prev_sim .- observed) .^ 2)
    end
    beta_naive, gamma_naive = exp(fit_naive.par[1]), exp(fit_naive.par[2])

    fit_correct = nelder_mead_optimize(log.(Float64[0.35, 0.20]); max_iter = 1500) do log_par
        b, g = exp(log_par[1]), exp(log_par[2])
        _, inc_sim = solve_sir_weekly(b, g, N_pop, I0_pop, week_days)
        mu_w = max.(1e-8, inc_sim)
        sum(mu_w .- observed .* log.(mu_w))
    end
    beta_correct, gamma_correct = exp(fit_correct.par[1]), exp(fit_correct.par[2])

    naive_prev, naive_inc = solve_sir_weekly(beta_naive, gamma_naive, N_pop, I0_pop, week_days)
    _, correct_inc = solve_sir_weekly(beta_correct, gamma_correct, N_pop, I0_pop, week_days)

    traj_df = DataFrame(
        week = collect(1:length(week_days)),
        day = round.(Int, week_days),
        observed_weekly_cases = round.(Int, observed),
        true_weekly_incidence = round.(true_inc; digits = 2),
        true_point_prevalence = round.(true_prev; digits = 2),
        naive_fitted_prevalence = round.(naive_prev; digits = 2),
        naive_implied_incidence = round.(naive_inc; digits = 2),
        correct_fitted_incidence = round.(correct_inc; digits = 2),
    )
    CSV.write(joinpath(output_dir, "L04-incidence-vs-prevalence-fit.csv"), traj_df)

    summary_df = DataFrame(
        estimator = [
            "Ground truth",
            "Naive LLM fit (prevalence I(t_w) matched to weekly cases)",
            "Correct accumulator fit (Delta C_w matched via Poisson likelihood)",
        ],
        beta_per_day = round.([beta_true, beta_naive, beta_correct]; digits = 4),
        gamma_per_day = round.([gamma_true, gamma_naive, gamma_correct]; digits = 4),
        infectious_days = round.(1.0 ./ [gamma_true, gamma_naive, gamma_correct]; digits = 2),
        R0_estimate = round.([R0_true, beta_naive / gamma_naive, beta_correct / gamma_correct]; digits = 3),
    )
    CSV.write(joinpath(output_dir, "L04-parameter-recovery-summary.csv"), summary_df)
    println(summary_df)
end

main()
