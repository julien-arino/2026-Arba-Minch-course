# Lecture 4 (Case Study 6): prototyping and verifying a 5-patch coupled SIR
# metapopulation model along the Southern Rift Valley road corridor
# (Addis Ababa <-> Hawassa <-> Wolaita Sodo <-> Arba Minch <-> Jinka).
#
# Demonstrates explicit verification of the column-sum movement invariant
# 1^T M = 0^T, total corridor population conservation sum_p N_p(t) == const
# and multi-patch next-generation spectral radius R_0^global.
#
# Run from the repository root:
#   julia CODE/run-L04-rift-valley-metapop.jl

using CSV
using DataFrames
using LinearAlgebra

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

setup_workers(; large_ratio = 3 / 7, min_free_core = 2)

"""
    build_movement_matrix(corridor_df, mobility_df)

Construct the continuous-time movement rate matrix M in M_{P, P}(R) where
off-diagonal entry M[p, q] >= 0 is the per-capita rate of travel from origin
patch q to destination patch p, and diagonal entry M[q, q] = -sum_{p != q} M[p, q].

With state column vectors S, I, R in R^P, the linear movement term M * S then
satisfies 1^T (M * S) = (1^T M) S = 0 identically.
"""
function build_movement_matrix(corridor_df::DataFrame, mobility_df::DataFrame)
    n_p = nrow(corridor_df)
    pops = Float64.(corridor_df.population)
    M = zeros(Float64, n_p, n_p)

    for row in eachrow(mobility_df)
        q = Int(row.origin_id)
        p = Int(row.dest_id)
        M[p, q] += Float64(row.daily_travellers) / pops[q]
    end
    for q in 1:n_p
        M[q, q] = -sum(M[p, q] for p in 1:n_p if p != q)
    end
    return M
end

function metapop_rhs!(du, u, parms, _t)
    n_p = parms.n_patches
    S = @view u[1:n_p]
    I = @view u[(n_p + 1):(2 * n_p)]
    R = @view u[(2 * n_p + 1):(3 * n_p)]

    dS = @view du[1:n_p]
    dI = @view du[(n_p + 1):(2 * n_p)]
    dR = @view du[(2 * n_p + 1):(3 * n_p)]

    # Local standard-incidence infection and recovery within each patch
    for p in 1:n_p
        N_p = S[p] + I[p] + R[p]
        inf_p = parms.beta[p] * S[p] * I[p] / N_p
        rec_p = parms.gamma[p] * I[p]
        dS[p] = -inf_p
        dI[p] = inf_p - rec_p
        dR[p] = rec_p
    end

    # Add inter-city movement fluxes M * S, M * I, M * R
    mul!(dS, parms.M, S, 1.0, 1.0)
    mul!(dI, parms.M, I, 1.0, 1.0)
    mul!(dR, parms.M, R, 1.0, 1.0)
    return nothing
end

function main()
    data_dir = joinpath(@__DIR__, "..", "DATA")
    out_dir = joinpath(@__DIR__, "..", "OUTPUT")
    mkpath(out_dir)

    corridor_df = CSV.read(joinpath(data_dir, "southern-rift-valley-corridor.csv"), DataFrame)
    mobility_df = CSV.read(joinpath(data_dir, "southern-rift-valley-mobility.csv"), DataFrame)

    n_p = nrow(corridor_df)
    M = build_movement_matrix(corridor_df, mobility_df)

    # 1. Verify column-sum zero conservation invariant 1^T M == 0^T
    col_sums = vec(sum(M, dims = 1))
    @assert maximum(abs.(col_sums)) < 1e-14 "Movement matrix violates column conservation!"

    # 2. Compute isolated local R_{0,p} and coupled multi-patch NGM R_0^global
    beta_vec = Float64.(corridor_df.baseline_beta_day)
    gamma_vec = Float64.(corridor_df.baseline_gamma_day)
    local_R0 = beta_vec ./ gamma_vec

    # At the disease-free equilibrium S* = N*, infected Jacobian is F - V_mat
    # with F = diag(beta_vec) and V_mat = diag(gamma_vec) - M
    F_mat = Diagonal(beta_vec)
    V_mat = Matrix(Diagonal(gamma_vec)) - M
    R0_global = maximum(abs.(eigvals(Matrix(F_mat) * inv(V_mat))))

    # 3. Seed outbreak solely in Arba Minch (patch 4: 45 cases) and Jinka (patch 5: 20 cases)
    pops = Float64.(corridor_df.population)
    I0 = [0.0, 0.0, 0.0, 45.0, 20.0]
    S0 = pops .- I0
    R0_init = zeros(Float64, n_p)
    u0 = vcat(S0, I0, R0_init)

    parms = (n_patches = n_p, beta = beta_vec, gamma = gamma_vec, M = M)
    times, traj = rk4_integrate(metapop_rhs!, u0, (0.0, 160.0), 0.25, parms)

    # Verify exact total corridor human conservation across all steps
    total_init = sum(pops)
    max_drift = maximum(abs.(sum(traj, dims = 2) .- total_init))
    @assert max_drift < 1e-6 "Total corridor population drifted by $(max_drift)"

    # Export daily trajectories per city
    day_rows = [round(Int, d / 0.25) + 1 for d in 0.0:1.0:160.0]
    rec_list = NamedTuple[]
    for idx in day_rows
        d = times[idx]
        for p in 1:n_p
            S_p = traj[idx, p]
            I_p = traj[idx, n_p + p]
            R_p = traj[idx, 2 * n_p + p]
            N_p = S_p + I_p + R_p
            push!(rec_list, (
                day = d,
                patch_id = p,
                city = String(corridor_df.city[p]),
                elevation_m = Int(corridor_df.elevation_m[p]),
                local_R0 = round(local_R0[p], digits = 3),
                prevalence_I = round(I_p, digits = 3),
                prevalence_per_1000 = round(1000.0 * I_p / N_p, digits = 4),
            ))
        end
    end
    traj_df = DataFrame(rec_list)
    CSV.write(joinpath(out_dir, "L04-rift-valley-trajectories.csv"), traj_df)

    # Export patch summary including peak timing along the corridor
    sum_rows = NamedTuple[]
    for p in 1:n_p
        sub = filter(r -> r.patch_id == p, traj_df)
        pk_idx = argmax(sub.prevalence_I)
        push!(sum_rows, (
            patch_id = p,
            city = String(corridor_df.city[p]),
            elevation_m = Int(corridor_df.elevation_m[p]),
            population = Int(corridor_df.population[p]),
            local_R0 = round(local_R0[p], digits = 2),
            global_R0 = round(R0_global, digits = 3),
            peak_day = round(Int, sub.day[pk_idx]),
            peak_I = round(sub.prevalence_I[pk_idx], digits = 1),
            peak_per_1000 = round(sub.prevalence_per_1000[pk_idx], digits = 3),
        ))
    end
    CSV.write(joinpath(out_dir, "L04-rift-valley-summary.csv"), DataFrame(sum_rows))
    println(
        "Verified Southern Rift Valley metapopulation: R0_global = $(round(R0_global, digits=3)), " *
        "max conservation drift = $(max_drift)"
    )
end

main()
