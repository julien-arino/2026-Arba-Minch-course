# Shared mathematical definitions, centralised parameters, parallel worker
# allocation and ODE/CTMC simulators in Julia for the 2026 Arba Minch course.

using Distributed
using LinearAlgebra
using Random
using Statistics

"""
    setup_workers(; large_ratio = 3 / 7, min_free_core = 2)

Allocate local Julia worker processes conservatively so student laptops keep
at least `min_free_core` logical CPU cores available for the operating system
and any local LLM server. Returns the list of active worker IDs.
"""
function setup_workers(; large_ratio::Float64 = 3 / 7, min_free_core::Int = 2)
    total_threads = Sys.CPU_THREADS
    by_ratio = floor(Int, total_threads * large_ratio)
    by_free = max(0, total_threads - min_free_core)
    target_workers = max(0, min(by_ratio, by_free))
    current_extra = nprocs() - 1
    if target_workers > current_extra
        addprocs(target_workers - current_extra)
    end
    return workers()
end

"""
    get_base_p()

Return centralised baseline parameters as a NamedTuple so default biological
and numerical constants are never hardcoded across individual scripts.
"""
function get_base_p()
    return (
        # Reference Arba Minch catchment population (PMC11921638)
        N_arba_minch = 192_043.0,
        # Demographic turnover for Ethiopia (World Bank 2024: ~31.5 and ~6.2 per 1000/yr)
        birth_rate_per_day = 31.47 / (1000.0 * 365.0),
        death_rate_per_day = 6.20 / (1000.0 * 365.0),
        # Baseline SIR / SEIR outbreak test parameters (small community cluster)
        N_cluster = 1_000.0,
        I0_cluster = 8.0,
        beta_sir = 0.42,
        gamma_sir = 0.14,
        t_end_cluster = 70.0,
        # Water-borne cholera SIWR parameters (Codeco-type with oral vaccination)
        mu_human = 1.0 / (66.0 * 365.0),
        beta_direct = 0.08,
        beta_water = 0.35,
        gamma_cholera = 0.20,
        xi_shedding = 1.2,
        delta_pathogen = 0.33,
        kappa_half_sat = 100_000.0,
        nu_vacc = 0.004,
        omega_waning = 1.0 / (3.0 * 365.0),
        # Seasonal forcing parameters for Southern Ethiopia bimodal malaria
        gamma_malaria = 1.0 / 21.0,
        sigma_malaria = 1.0 / 12.0,
        waning_malaria = 1.0 / 180.0,
        reporting_fraction = 0.22
    )
end

"""
    rk4_integrate(rhs_fn, u0, t_span, dt, p)

 Classical fourth-order Runge-Kutta integrator on a uniform time grid. Using an
 explicit fixed-step integrator keeps educational scripts fast and dependency-free
 on modest laptops while maintaining O(dt^4) global accuracy on smooth systems.
"""
function rk4_integrate(
    rhs_fn::Function,
    u0::Vector{Float64},
    t_span::Tuple{Float64, Float64},
    dt::Float64,
    p,
)
    t0, tf = t_span
    n_steps = round(Int, (tf - t0) / dt)
    times = collect(range(t0, stop = t0 + n_steps * dt, length = n_steps + 1))
    n_state = length(u0)
    traj = Matrix{Float64}(undef, n_steps + 1, n_state)
    u = copy(u0)
    traj[1, :] .= u

    k1 = zeros(Float64, n_state)
    k2 = zeros(Float64, n_state)
    k3 = zeros(Float64, n_state)
    k4 = zeros(Float64, n_state)

    for step in 1:n_steps
        t = times[step]
        rhs_fn(k1, u, p, t)
        rhs_fn(k2, u .+ 0.5 .* dt .* k1, p, t + 0.5 * dt)
        rhs_fn(k3, u .+ 0.5 .* dt .* k2, p, t + 0.5 * dt)
        rhs_fn(k4, u .+ dt .* k3, p, t + dt)
        u .= u .+ (dt / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
        traj[step + 1, :] .= u
    end
    return times, traj
end

"""
    gillespie_sir_single(N, I0, beta, gamma, t_end, rng)

Simulate one exact continuous-time Markov chain (CTMC) trajectory of the
stochastic SIR epidemic via Doob-Gillespie's direct method, recording both
prevalence I(t) on an integer-day grid and cumulative infection events C(t).
"""
function gillespie_sir_single(
    N::Int,
    I0::Int,
    beta::Float64,
    gamma::Float64,
    t_end::Float64,
    rng::AbstractRNG,
)
    S = N - I0
    I = I0
    R = 0
    cum_inf = I0
    t = 0.0

    day_grid = collect(0.0:1.0:t_end)
    n_days = length(day_grid)
    S_grid = zeros(Int, n_days)
    I_grid = zeros(Int, n_days)
    R_grid = zeros(Int, n_days)
    C_grid = zeros(Int, n_days)

    grid_idx = 1
    while grid_idx <= n_days && day_grid[grid_idx] <= t
        S_grid[grid_idx] = S
        I_grid[grid_idx] = I
        R_grid[grid_idx] = R
        C_grid[grid_idx] = cum_inf
        grid_idx += 1
    end

    while t < t_end && I > 0
        rate_inf = beta * S * I / N
        rate_rec = gamma * I
        total_rate = rate_inf + rate_rec
        if total_rate <= 0.0
            break
        end
        # Exponentially distributed holding time with parameter total_rate
        dt_wait = -log(rand(rng)) / total_rate
        t_next = t + dt_wait

        while grid_idx <= n_days && day_grid[grid_idx] <= t_next
            S_grid[grid_idx] = S
            I_grid[grid_idx] = I
            R_grid[grid_idx] = R
            C_grid[grid_idx] = cum_inf
            grid_idx += 1
        end

        t = t_next
        if rand(rng) * total_rate < rate_inf
            S -= 1
            I += 1
            cum_inf += 1
        else
            I -= 1
            R += 1
        end
    end

    while grid_idx <= n_days
        S_grid[grid_idx] = S
        I_grid[grid_idx] = I
        R_grid[grid_idx] = R
        C_grid[grid_idx] = cum_inf
        grid_idx += 1
    end

    return (
        day = day_grid,
        S = S_grid,
        I = I_grid,
        R = R_grid,
        cum_infections = C_grid,
    )
end
