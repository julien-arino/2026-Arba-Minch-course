# Lecture 3 (Case Study 1) in Julia: turning semi-structured Arba Minch Town
# weekly malaria surveillance bulletins into a tidy CSV table via schema-masked
# local LLM extraction, followed by deterministic conservation-law auditing.
#
# Run from the repository root:
#   julia CODE/L03-bulletin-extraction.jl

using CSV
using DataFrames
using HTTP
using JSON3
using Printf

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

const BULLETIN_SCHEMA = Dict{String, Any}(
    "type" => "object",
    "properties" => Dict{String, Any}(
        "epi_week" => Dict{String, Any}("type" => "integer", "enum" => collect(1:53)),
        "week_end_iso" => Dict{String, Any}("type" => "string"),
        "tested" => Dict{String, Any}("type" => "integer"),
        "confirmed_cases" => Dict{String, Any}("type" => "integer"),
        "pf_cases" => Dict{String, Any}("type" => "integer"),
        "pv_cases" => Dict{String, Any}("type" => "integer"),
        "cumulative_cases" => Dict{String, Any}("type" => "integer"),
        "severe_admissions" => Dict{String, Any}("type" => "integer"),
        "deaths" => Dict{String, Any}("type" => "integer"),
    ),
    "required" => [
        "epi_week", "week_end_iso", "tested", "confirmed_cases",
        "pf_cases", "pv_cases", "cumulative_cases", "severe_admissions", "deaths",
    ],
)

function split_bulletins(raw_text::AbstractString)
    chunks = split(raw_text, r"===\s*BULLETIN\s+\d+\s*===")
    return [String(strip(c)) for c in chunks if !isempty(strip(c))]
end

function audit_extracted_rows(rows::Vector{Dict{String, Any}})
    df = DataFrame(
        bulletin_id = Int[],
        epi_week = Int[],
        week_end_iso = String[],
        tested = Int[],
        confirmed_cases = Int[],
        pf_cases = Int[],
        pv_cases = Int[],
        cumulative_cases = Int[],
        severe_admissions = Int[],
        deaths = Int[],
        positivity_pct = Float64[],
        species_sum_ok = Bool[],
        cumulative_step_ok = Bool[],
        audit_passed = Bool[],
        audit_note = String[],
    )

    prev_cum::Union{Int, Nothing} = nothing
    for row in rows
        pf_n = Int(row["pf_cases"])
        pv_n = Int(row["pv_cases"])
        confirmed_n = Int(row["confirmed_cases"])
        tested_n = Int(row["tested"])
        cum_n = Int(row["cumulative_cases"])

        species_sum = pf_n + pv_n
        species_ok = (species_sum == confirmed_n)
        if prev_cum === nothing
            expected_cum = cum_n
            cum_ok = true
        else
            expected_cum = prev_cum + confirmed_n
            cum_ok = (cum_n == expected_cum)
        end
        bounds_ok = (0 <= confirmed_n <= tested_n)

        flags = String[]
        !species_ok && push!(flags, "pf+pv=$(species_sum) != confirmed=$(confirmed_n)")
        !cum_ok && push!(flags, "cum=$(cum_n) != prev+new=$(expected_cum)")
        !bounds_ok && push!(flags, "confirmed outside [0, tested]")

        push!(df, (
            Int(row["bulletin_id"]),
            Int(row["epi_week"]),
            String(row["week_end_iso"]),
            tested_n,
            confirmed_n,
            pf_n,
            pv_n,
            cum_n,
            Int(row["severe_admissions"]),
            Int(row["deaths"]),
            round(100.0 * confirmed_n / max(1, tested_n); digits = 2),
            species_ok,
            cum_ok,
            species_ok && cum_ok && bounds_ok,
            isempty(flags) ? "OK" : join(flags, "; "),
        ))
        prev_cum = cum_n
    end
    return df
end

function main()
    data_dir = joinpath(REPO_ROOT, "DATA")
    output_dir = joinpath(REPO_ROOT, "OUTPUT")
    mkpath(output_dir)

    raw_text = read(joinpath(data_dir, "arba-minch-malaria-bulletins.txt"), String)
    bulletins = split_bulletins(raw_text)

    extracted_rows = Dict{String, Any}[]
    for (idx, b_text) in enumerate(bulletins)
        prompt = (
            "Extract the weekly epidemiological counts from the following Arba Minch " *
            "malaria situation report into JSON. Set epi_week to the week number " *
            "(an integer from 1 to 8, NOT the calendar year 2023), convert the week " *
            "ending date to ISO format YYYY-MM-DD and copy reported case integers " *
            "verbatim without altering facility tally numbers.\n\n" *
            b_text
        )
        reply = ollama_chat(
            "llama3.2:3b",
            prompt;
            system_prompt = "Extract surveillance integers verbatim into the requested JSON Schema.",
            temperature = 0.0,
            json_schema = BULLETIN_SCHEMA,
            num_predict = 180,
            use_cache = true,
            cache_namespace = @sprintf("L03-bulletin-%02d", idx),
        )
        parsed = _json3_to_julia(JSON3.read(reply["content"]))
        parsed["bulletin_id"] = idx
        push!(extracted_rows, parsed)
    end

    sort!(extracted_rows; by = r -> Int(r["epi_week"]))
    audited_df = audit_extracted_rows(extracted_rows)

    out_csv = joinpath(output_dir, "L03-extracted-bulletins.csv")
    CSV.write(out_csv, audited_df)

    n_flagged = count(x -> !x, audited_df.audit_passed)
    println("Wrote $(out_csv): $(nrow(audited_df)) bulletins parsed, $(n_flagged) week(s) flagged by deterministic conservation checks.")
    for r in eachrow(audited_df)
        if !r.audit_passed
            println("  Flagged Week $(r.epi_week): $(r.audit_note)")
        end
    end
end

main()
