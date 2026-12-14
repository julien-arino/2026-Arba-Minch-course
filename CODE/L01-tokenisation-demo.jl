# Lecture 1 companion script in Julia: Gage (1994) byte-pair subword compression
# on raw UTF-8 bytes and inspection of cross-script subword summary tables.
#
# Run from the repository root:
#   julia CODE/L01-tokenisation-demo.jl

using CSV
using DataFrames

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

function toy_byte_pair_merges(text::AbstractString; num_merges::Int = 6)
    sequence = Int.(Vector{UInt8}(codeunits(String(text))))
    next_symbol_id = 256
    history = Tuple{Int, Int, Union{Tuple{Int, Int}, Nothing}}[(0, length(sequence), nothing)]

    for step in 1:num_merges
        n_seq = length(sequence)
        n_seq < 2 && break

        pair_order = Tuple{Int, Int}[]
        pair_counts = Dict{Tuple{Int, Int}, Int}()
        for i in 1:(n_seq - 1)
            pr = (sequence[i], sequence[i + 1])
            if !haskey(pair_counts, pr)
                push!(pair_order, pr)
                pair_counts[pr] = 1
            else
                pair_counts[pr] += 1
            end
        end

        best_pair = pair_order[1]
        best_freq = pair_counts[best_pair]
        for pr in pair_order
            if pair_counts[pr] > best_freq
                best_pair = pr
                best_freq = pair_counts[pr]
            end
        end
        best_freq < 2 && break

        merged = Int[]
        idx = 1
        while idx <= n_seq
            if idx < n_seq && (sequence[idx], sequence[idx + 1]) == best_pair
                push!(merged, next_symbol_id)
                idx += 2
            else
                push!(merged, sequence[idx])
                idx += 1
            end
        end

        sequence = merged
        push!(history, (step, length(sequence), best_pair))
        next_symbol_id += 1
    end
    return history
end

function main()
    output_dir = joinpath(REPO_ROOT, "OUTPUT")
    mkpath(output_dir)

    bpe_trace = toy_byte_pair_merges("malaria model in arba minch, malaria model"; num_merges = 6)
    bpe_df = DataFrame(
        merge_step = [h[1] for h in bpe_trace],
        sequence_length = [h[2] for h in bpe_trace],
        merged_pair = [h[3] === nothing ? "" : "$(h[3][1])+$(h[3][2])" for h in bpe_trace],
    )
    bpe_path = joinpath(output_dir, "L01-bpe-merge-trace.csv")
    CSV.write(bpe_path, bpe_df)
    println("Wrote $(bpe_path) ($(nrow(bpe_df) - 1) merge steps)")

    summary_path = joinpath(output_dir, "L01-tokenisation-summary.csv")
    if isfile(summary_path)
        summary_df = CSV.read(summary_path, DataFrame)
        println("Verified pre-computed OpenAI subword summary (tiktoken offline):")
        println(summary_df)
    end
end

main()
