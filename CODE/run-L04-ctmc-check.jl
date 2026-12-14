# Lecture 4 (Case Study 4, Part A): exact Doob-Gillespie CTMC ensemble vs
# deterministic SIR ODE in Julia, plus auditing a local coder LLM prompt to show
# how unguided code generation conflates point prevalence I(t) with weekly
# integrated incidence C(t_w) - C(t_{w-1}).
#
# Run from the repository root:
#   julia CODE/run-L04-ctmc-check.jl

using CSV
using DataFrames
using Distributed
using Random
using Statistics

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

# Allocate workers conservatively while keeping >= 2 cores free on small laptops
setup_workers(; large_ratio = 3 / 7, min_free_core = 2)
if nprocs() > 1
    @everywhere workers() include(joinpath(@__DIR__, "functions-and-definitions.jl"))
end

function sir_ode_with_cum!(du, u, p, _t)
    S, I, R, _C = u
    N = S + I + R
    inf_flow = p.beta_sir * S * I / N
    rec_flow = p.gamma_sir * I
    du[1] = -inf_flow
    du[2] = inf_flow - rec_flow
    du[3] = rec_flow
    du[4] = inf_flow
    return nothing
end

function main()
    p = get_base_p()
    N_int = round(Int, p.N_cluster)
    I0_int = round(Int, p.I0_cluster)

    # 1. Deterministic ODE trajectory (daily grid via RK4 with step dt = 0.05)
    u0 = [Float64(N_int - I0_int), Float64(I0_int), 0.0, Float64(I0_int)]
    times, traj = rk4_integrate(sir_ode_with_cum!, u0, (0.0, p.t_end_cluster), 0.05, p)
    day_indices = [round(Int, d / 0.05) + 1 for d in 0.0:1.0:p.t_end_cluster]
    days = collect(0.0:1.0:p.t_end_cluster)
    ode_I = traj[day_indices, 2]
    ode_C = traj[day_indices, 4]

    # 2. Run M = 250 exact Doob-Gillespie stochastic realisations
    n_sims = 250
    seeds = [2026000 + m for m in 1:n_sims]
    sim_results = pmap(seeds) do s
        rng = MersenneTwister(s)
        gillespie_sir_single(N_int, I0_int, p.beta_sir, p.gamma_sir, p.t_end_cluster, rng)
    end

    n_days = length(days)
    I_mat = zeros(Float64, n_days, n_sims)
    C_mat = zeros(Float64, n_days, n_sims)
    for m in 1:n_sims
        I_mat[:, m] .= sim_results[m].I
        C_mat[:, m] .= sim_results[m].cum_infections
    end

    df_out = DataFrame(
        day = days,
        ode_prevalence_I = round.(ode_I, digits = 3),
        ode_cum_infections = round.(ode_C, digits = 3),
        ctmc_mean_I = round.(vec(mean(I_mat, dims = 2)), digits = 3),
        ctmc_q10_I = [round(quantile(I_mat[d, :], 0.10), digits = 3) for d in 1:n_days],
        ctmc_q90_I = [round(quantile(I_mat[d, :], 0.90), digits = 3) for d in 1:n_days],
        ctmc_sample1_I = I_mat[:, 1],
        ctmc_sample2_I = I_mat[:, 2],
        ctmc_sample3_I = I_mat[:, 3],
    )

    out_dir = joinpath(@__DIR__, "..", "OUTPUT")
    mkpath(out_dir)
    out_csv = joinpath(out_dir, "L04-ctmc-vs-ode.csv")
    CSV.write(out_csv, df_out)
    println("Wrote $(out_csv) across $(n_sims) exact CTMC realisations.")
end

main()
