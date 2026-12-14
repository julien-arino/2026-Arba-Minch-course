# Lecture 1 companion script in Julia: explicit matrix-algebra construction of
# a causal row-stochastic self-attention operator P(X) with block-diagonal
# SO(2) relative positional rotations.
#
# Run from the repository root:
#   julia CODE/L01-attention-markov-demo.jl

using CSV
using DataFrames
using LinearAlgebra
using Random

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

function main()
    output_dir = joinpath(REPO_ROOT, "OUTPUT")
    mkpath(output_dir)

    symbols = ["If", "R_0", ">", "1", "then", "I(t)", "grows"]
    n_seq = length(symbols)
    d_model = 8
    d_k = 6

    rng = MersenneTwister(2026)
    X = 0.35 .* randn(rng, n_seq, d_model)
    X[2, 1:2] .+= [1.6, 1.1]
    X[3, 1:2] .+= [1.1, 0.9]
    X[4, 1:2] .+= [1.4, 1.0]
    X[6, 1:2] .+= [1.5, 0.8]
    X[7, 1:2] .+= [1.2, 1.2]
    X[1, 3:4] .+= [1.5, -1.0]
    X[5, 3:4] .+= [1.6, -1.1]
    X[7, 3:4] .+= [1.0, -0.8]

    W_Q = Matrix{Float64}(I, d_model, d_k) + 0.12 .* randn(rng, d_model, d_k)
    W_K = Matrix{Float64}(I, d_model, d_k) + 0.12 .* randn(rng, d_model, d_k)
    W_V = 0.50 .* randn(rng, d_model, d_k)

    Q_raw = X * W_Q
    K_raw = X * W_K
    V = X * W_V

    Q = zeros(Float64, n_seq, d_k)
    K = zeros(Float64, n_seq, d_k)
    for pos in 1:n_seq
        R_pos = so2_block_rotation(pos - 1, d_k)
        Q[pos, :] .= R_pos * Q_raw[pos, :]
        K[pos, :] .= R_pos * K_raw[pos, :]
    end

    scores = (Q * K') ./ sqrt(d_k)
    causal_mask = zeros(Float64, n_seq, n_seq)
    for i in 1:n_seq, j in (i + 1):n_seq
        causal_mask[i, j] = -Inf
    end

    P = row_boltzmann_gibbs(scores .+ causal_mask)

    @assert all(P .>= -1e-15)
    @assert maximum(abs.(triu(P, 1))) < 1e-12
    @assert maximum(abs.(sum(P; dims = 2) .- 1.0)) < 1e-12
    _Y = P * V

    df = DataFrame(
        row_idx = Int[],
        col_idx = Int[],
        query_symbol = String[],
        key_symbol = String[],
        weight = Float64[],
    )
    for i in 1:n_seq, j in 1:n_seq
        push!(df, (i, j, symbols[i], symbols[j], round(P[i, j]; digits = 5)))
    end
    CSV.write(joinpath(output_dir, "L01-attention-matrix.csv"), df)
    println("Verified causal row-stochastic operator P(X) in Julia and saved OUTPUT/L01-attention-matrix.csv.")
end

main()
