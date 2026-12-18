# Lecture 1 companion script in Julia: train a 2x6 token embedding matrix E on
# the synthetic SIS epidemic corpus DATA/L01-toy-sis-corpus.txt by full-batch
# gradient descent on next-token cross-entropy.
#
# Run from the repository root:
#   julia CODE/L01-embedding-demo.jl

using CSV
using DataFrames
using Printf

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

function main()
    output_dir = joinpath(REPO_ROOT, "OUTPUT")
    mkpath(output_dir)

    p = get_base_p()
    corpus_path = joinpath(REPO_ROOT, "DATA", "L01-toy-sis-corpus.txt")
    corpus_lines = readlines(corpus_path)

    fit = train_toy_embedding_gd(
        corpus_lines,
        p.emb_vocab,
        p.emb_E0,
        p.emb_W0;
        step_size = p.emb_step_size,
        n_steps = p.emb_steps,
    )

    trace_df = DataFrame(
        iteration = collect(0:p.emb_steps),
        cross_entropy = round.(fit.loss_history; digits = 6),
    )
    CSV.write(joinpath(output_dir, "L01-toy-embedding-trace.csv"), trace_df)

    mat_df = DataFrame(
        token_id = collect(1:length(p.emb_vocab)),
        token = p.emb_vocab,
        e0_coord1 = round.(vec(p.emb_E0[1, :]); digits = 4),
        e0_coord2 = round.(vec(p.emb_E0[2, :]); digits = 4),
        e_coord1 = round.(vec(fit.E[1, :]); digits = 4),
        e_coord2 = round.(vec(fit.E[2, :]); digits = 4),
    )
    CSV.write(joinpath(output_dir, "L01-toy-embedding-matrix.csv"), mat_df)

    @printf(
        "Trained 2x6 embedding matrix E in Julia on %d pairs: loss %.4f -> %.4f\n",
        length(fit.pairs),
        fit.loss_history[1],
        fit.loss_history[end],
    )
    println(mat_df)
end

main()
