# Lecture 3 (Case Study 2) in Julia: contrasting ungrounded zero-shot parameter
# lookup against unit-sphere retrieval-grounded extraction with verbatim
# evidence and explicit dimensional normalisation to per-day ODE rates.
#
# Run from the repository root:
#   julia CODE/L03-local-rag-parameters.jl

using CSV
using DataFrames
using HTTP
using JSON3
using Printf

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

const PARAM_SCHEMA = Dict{String, Any}(
    "type" => "object",
    "properties" => Dict{String, Any}(
        "parameter_name" => Dict("type" => "string"),
        "reported_value" => Dict("type" => "number"),
        "reported_units" => Dict("type" => "string"),
        "source_doc_id" => Dict("type" => "string"),
        "verbatim_quote" => Dict("type" => "string"),
    ),
    "required" => [
        "parameter_name", "reported_value", "reported_units", "source_doc_id", "verbatim_quote",
    ],
)

function normalise_to_daily_rate(val::Float64, units::AbstractString, param_symbol::AbstractString)
    u = lowercase(units)
    if occursin("1,000", u) || occursin("1000", u)
        return (occursin("year", u) || occursin("yr", u)) ? val / (1000.0 * 365.0) : val / 1000.0
    end
    if param_symbol in ("sigma_M", "sigma_H", "gamma_H") &&
       occursin("day", u) && !occursin("per", u) && !occursin("/day", u) && !occursin("day^-1", u)
        return val > 0.0 ? 1.0 / val : 0.0
    end
    return val
end

function main()
    data_dir = joinpath(REPO_ROOT, "DATA")
    output_dir = joinpath(REPO_ROOT, "OUTPUT")
    mkpath(output_dir)

    corpus = _json3_to_julia(JSON3.read(read(joinpath(data_dir, "ethiopia-literature-passages.json"), String)))
    corpus_by_id = Dict(String(d["doc_id"]) => d for d in corpus)

    zeroshot_prompt = (
        "Give the exact number of confirmed malaria cases, P. falciparum percentage " *
        "and DOI for the 2022-2023 Arba Minch Town malaria outbreak investigation, " *
        "plus Arba Minch Town's catchment population."
    )
    zeroshot_reply = ollama_chat(
        "llama3.2:3b",
        zeroshot_prompt;
        system_prompt = "Answer concisely with numbers and DOI.",
        temperature = 0.0,
        num_predict = 180,
        use_cache = true,
        cache_namespace = "L03-zeroshot-audit",
    )

    doc_texts = ["$(d["topic"]): $(d["passage"])" for d in corpus]
    U_corpus = ollama_embed(
        doc_texts;
        model = "nomic-embed-text",
        use_cache = true,
        cache_namespace = "L03-param-corpus",
    )

    parameter_specs = [
        ("N_H", "Estimated human catchment population of Arba Minch Town at Secha Health Centre", "persons"),
        ("pf_share", "Percentage of confirmed malaria cases in Arba Minch Town caused by Plasmodium falciparum", "percent"),
        ("mu_M", "Daily adult female mortality rate mu_M of Anopheles arabiensis near Arba Minch (midpoint of 0.09 to 0.13 per day)", "per day"),
        ("sigma_M", "Extrinsic sporogonic incubation period in days of Plasmodium falciparum in Anopheles arabiensis (midpoint 11 days)", "days"),
        ("gamma_C", "Symptomatic cholera recovery rate gamma_C per day in water-borne SIWR models (midpoint of 0.14 to 0.25 per day)", "per day"),
        ("b_ETH", "Ethiopia 2024 crude birth rate per 1,000 population per year from World Bank", "per 1,000 per year"),
    ]

    q_vecs = ollama_embed(
        [s[2] for s in parameter_specs];
        model = "nomic-embed-text",
        use_cache = true,
        cache_namespace = "L03-param-queries",
    )

    df = DataFrame(
        symbol = String[],
        reported_value = Float64[],
        reported_units = String[],
        daily_ode_value = String[],
        source_doc_id = String[],
        inner_product = Float64[],
        quote_verified = Bool[],
        verbatim_quote = String[],
    )

    for (idx, (symbol, query_desc, canonical_units)) in enumerate(parameter_specs)
        top_hits = unit_sphere_retrieve(U_corpus, @view(q_vecs[idx, :]); top_k = 1)
        best_idx, sim_score = top_hits[1]
        doc = corpus[best_idx]

        extract_prompt = (
            "Source ID: $(doc["doc_id"])\n" *
            "Passage: $(doc["passage"])\n\n" *
            "Target parameter ($(symbol)): $(query_desc).\n" *
            "Extract the numerical value (use the midpoint if a range is stated), " *
            "its units, the exact Source ID and a short verbatim phrase copied " *
            "directly from the passage."
        )
        res = ollama_chat(
            "qwen2.5:1.5b",
            extract_prompt;
            system_prompt = "Extract strictly from the supplied passage into JSON.",
            temperature = 0.0,
            json_schema = PARAM_SCHEMA,
            num_predict = 180,
            use_cache = true,
            cache_namespace = "L03-param-$(symbol)",
        )
        parsed = JSON3.read(res["content"])
        val = Float64(parsed.reported_value)
        ode_val = normalise_to_daily_rate(val, canonical_units, symbol)

        quote_clean = strip(String(parsed.verbatim_quote))
        src_doc = get(corpus_by_id, String(parsed.source_doc_id), doc)
        quote_prefix = lowercase(first(quote_clean, min(length(quote_clean), 24)))
        quote_in_passage = occursin(quote_prefix, lowercase(String(src_doc["passage"])))

        push!(df, (
            symbol,
            round(val; digits = 4),
            canonical_units,
            @sprintf("%.6g", ode_val),
            String(src_doc["doc_id"]),
            round(sim_score; digits = 3),
            quote_in_passage,
            String(first(quote_clean, min(length(quote_clean), 85))),
        ))
    end

    csv_path = joinpath(output_dir, "L03-grounded-parameter-table.csv")
    CSV.write(csv_path, df)

    audit_json = joinpath(output_dir, "L03-zeroshot-vs-rag-audit.json")
    open(audit_json, "w") do io
        JSON3.pretty(io, Dict(
            "zeroshot_prompt" => zeroshot_prompt,
            "zeroshot_ungrounded_response" => zeroshot_reply["content"],
            "ground_truth_pmc12797795" => Dict(
                "confirmed_cases" => 5181,
                "pf_pct" => 71.0,
                "doi" => "10.1186/s12936-025-05714-x",
                "arba_minch_population" => 192043,
            ),
        ))
    end
    println("Wrote $(csv_path) and $(audit_json)")
end

main()
