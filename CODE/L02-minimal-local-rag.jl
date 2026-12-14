# Lecture 2 companion script in Julia: minimal local retrieval-augmented generation
# formulated as l2-normalised inner-product search on the unit sphere S^{d-1},
# sharing SHA-256 disk caching in OUTPUT/cache/ with Python and R.
#
# Run from the repository root:
#   julia CODE/L02-minimal-local-rag.jl

using CSV
using DataFrames
using HTTP
using JSON3
using LinearAlgebra

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

function main()
    data_dir = joinpath(REPO_ROOT, "DATA")
    output_dir = joinpath(REPO_ROOT, "OUTPUT")
    mkpath(output_dir)

    corpus_path = joinpath(data_dir, "ethiopia-literature-passages.json")
    corpus = _json3_to_julia(JSON3.read(read(corpus_path, String)))

    doc_ids = [item["doc_id"] for item in corpus]
    doc_texts = ["$(item["topic"]): $(item["passage"])" for item in corpus]

    U_corpus = ollama_embed(
        doc_texts;
        model = "nomic-embed-text",
        use_cache = true,
        cache_namespace = "L02-rag-corpus",
    )
    row_norms = [norm(@view U_corpus[i, :]) for i in 1:size(U_corpus, 1)]
    @assert all(x -> abs(x - 1.0) < 1e-6, row_norms)

    queries = [
        ("Q1-ArbaMinch-species", "What proportion of confirmed malaria cases in Arba Minch Town were Plasmodium falciparum versus Plasmodium vivax?"),
        ("Q2-Vector-mortality", "What is the dominant Anopheles mosquito vector near Arba Minch and its daily mortality and extrinsic incubation period?"),
        ("Q3-Cholera-decay", "What aquatic decay rate delta_W and human recovery rate gamma_C describe Vibrio cholerae in water-borne SIWR models for Ethiopia?"),
        ("Q4-ETH-birth-rate", "What is Ethiopia's 2024 crude birth rate and how do we convert per 1,000 per year into a daily per-capita ODE rate?"),
    ]

    query_labels = [q[1] for q in queries]
    query_strings = [q[2] for q in queries]
    Q_mat = ollama_embed(
        query_strings;
        model = "nomic-embed-text",
        use_cache = true,
        cache_namespace = "L02-rag-queries",
    )

    sim_matrix = U_corpus * Q_mat'
    sim_df = DataFrame(
        doc_id = String[],
        query_id = String[],
        inner_product = Float64[],
    )
    for (i, d_id) in enumerate(doc_ids), (j, q_id) in enumerate(query_labels)
        push!(sim_df, (d_id, q_id, round(sim_matrix[i, j]; digits = 4)))
    end
    sim_csv_path = joinpath(output_dir, "L02-rag-similarity-matrix.csv")
    CSV.write(sim_csv_path, sim_df)
    println("Wrote $(sim_csv_path) (embedding dimension d = $(size(U_corpus, 2)))")

    grounded_records = Dict{String, Any}[]
    for (j, (q_id, q_text)) in enumerate(queries)
        ranked = unit_sphere_retrieve(U_corpus, @view(Q_mat[j, :]); top_k = 2)
        context_blocks = String[]
        top_sources = Dict{String, Any}[]
        for (idx, score) in ranked
            doc = corpus[idx]
            push!(top_sources, Dict("doc_id" => doc["doc_id"], "score" => round(score; digits = 4)))
            push!(context_blocks, "[$(doc["doc_id"])] ($(doc["citation"]))\n$(doc["passage"])")
        end

        grounded_prompt = (
            "Answer the modelling question using ONLY the numbered source passages " *
            "below. Cite the bracketed source ID and state physical units explicitly.\n\n" *
            join(context_blocks, "\n\n") *
            "\n\nQuestion: $(q_text)"
        )

        reply = ollama_chat(
            "llama3.2:3b",
            grounded_prompt;
            system_prompt = (
                "You are a careful mathematical epidemiologist. Quote numbers and " *
                "units strictly from the supplied passages; never invent values."
            ),
            temperature = 0.0,
            num_predict = 200,
            use_cache = true,
            cache_namespace = "L02-rag-answers",
        )
        push!(grounded_records, Dict{String, Any}(
            "query_id" => q_id,
            "question" => q_text,
            "retrieved_sources" => top_sources,
            "answer" => reply["content"],
        ))
    end

    ans_path = joinpath(output_dir, "L02-rag-grounded-answers.json")
    open(ans_path, "w") do io
        JSON3.pretty(io, grounded_records)
    end
    println("Wrote $(ans_path)")
end

main()
