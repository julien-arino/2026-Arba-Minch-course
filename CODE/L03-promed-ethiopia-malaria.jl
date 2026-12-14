# Lecture 3 (Case Study 1 -- Real-world follow-up) in Julia: extracting structured
# surveillance records from 14 real ProMED-mail dispatches on malaria in
# Ethiopia using cached local LLM extraction and deterministic verification.
#
# Run from the repository root:
#   julia CODE/L03-promed-ethiopia-malaria.jl

using CSV
using DataFrames
using Dates
using HTTP
using JSON3
using Printf

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

const PROMED_SCHEMA = Dict{String, Any}(
    "type" => "object",
    "properties" => Dict{String, Any}(
        "region" => Dict("type" => "string"),
        "cases_text" => Dict("type" => "string"),
        "deaths_text" => Dict("type" => "string"),
        "time_window" => Dict("type" => "string"),
        "source_cited" => Dict("type" => "string"),
    ),
    "required" => ["region", "cases_text", "deaths_text", "time_window", "source_cited"],
)

const ETHIOPIAN_REGIONS = [
    ("afar", "Afar"),
    ("oromia", "Oromia"),
    ("(or)", "Oromia"),
    ("amhara", "Amhara"),
    ("(am)", "Amhara"),
    ("tigray", "Tigray"),
    ("(ti)", "Tigray"),
    ("gambella", "Gambella"),
    ("dire dawa", "Dire Dawa"),
]

function trim_dispatch_body(body::AbstractString; max_chars::Int = 1000)
    rng = findfirst("Date:", body)
    lead = rng === nothing ? body : SubString(body, first(rng))
    return strip(first(lead, min(length(lead), max_chars)))
end

function parse_count_text(raw_val::AbstractString)
    s = lowercase(strip(raw_val))
    if isempty(s) || s in ("none", "n/a", "na", "not reported", "not stated", "unknown", "-1")
        return nothing
    end
    m_mil = match(r"(\d+(?:\.\d+)?)\s*million", s)
    if m_mil !== nothing
        return round(Int, parse(Float64, m_mil.captures[1]) * 1_000_000)
    end
    m_thou = match(r"(\d+(?:\.\d+)?)\s*thousand", s)
    if m_thou !== nothing
        return round(Int, parse(Float64, m_thou.captures[1]) * 1_000)
    end
    m_num = match(r"\d[\d,\s]*\d|\d", s)
    if m_num !== nothing
        digits = replace(m_num.match, r"[\s,]" => "")
        return parse(Int, digits)
    end
    return nothing
end

function infer_region_and_scope(
    llm_region::AbstractString,
    subject::AbstractString,
    cases::Union{Int, Nothing},
    deaths::Union{Int, Nothing},
)
    subj_low = lowercase(subject)
    if occursin("stephensi", subj_low) && cases === nothing && deaths === nothing
        return "National (vector)", "entomological"
    end
    reg_low = lowercase(llm_region)
    for (key, canonical) in ETHIOPIAN_REGIONS
        if occursin(key, reg_low) || occursin(key, subj_low)
            return canonical, "regional"
        end
    end
    return "National", "national"
end

function infer_metric_type(scope::AbstractString, time_window::AbstractString, raw_body::AbstractString)
    scope == "entomological" && return "vector_alert"
    win_low = lowercase(time_window)
    body_lead = lowercase(first(raw_body, min(length(raw_body), 1200)))
    if occursin("week", win_low) || occursin("within just one week", body_lead) || occursin("weekly", body_lead)
        return "weekly_incidence"
    end
    return scope == "national" ? "cumulative_ytd" : "multi_month_tally"
end

function number_grounded_in_text(value::Union{Int, Nothing}, raw_text::AbstractString)
    value === nothing && return true
    compact_text = replace(raw_text, r"(?<=\d)[\s,]+(?=\d)" => "")
    occursin(string(value), compact_text) && return true
    if value >= 1_000_000 && (value % 100_000 == 0)
        millions_str = @sprintf("%.1f", value / 1_000_000)
        pat = Regex("\\b" * replace(millions_str, "." => "\\.") * "\\s*million\\b", "i")
        occursin(pat, raw_text) && return true
    end
    return false
end

function audit_and_deduplicate(records::Vector{Dict{String, Any}})
    df = DataFrame(
        post_id = Int[],
        event_id = String[],
        date_iso = String[],
        promed_list = String[],
        scope = String[],
        region = String[],
        metric_type = String[],
        cases_text = String[],
        reported_cases = Union{Int, Missing}[],
        reported_deaths = Union{Int, Missing}[],
        time_window = String[],
        source_cited = String[],
        is_duplicate = Bool[],
        numbers_grounded = Bool[],
        cfr_plausible = Bool[],
        audit_note = String[],
    )

    event_counter = 0
    seen_events = NamedTuple{(:event_id, :dt, :scope, :canon_region), Tuple{Int, Date, String, String}}[]

    for rec in records
        dt = Date(String(rec["date_iso"]), dateformat"yyyy-mm-dd")
        raw_body = String(rec["_raw_body"])

        cases = parse_count_text(String(rec["cases_text"]))
        deaths = parse_count_text(String(rec["deaths_text"]))
        canon_region, scope = infer_region_and_scope(String(rec["region"]), String(rec["_subject"]), cases, deaths)
        metric_type = infer_metric_type(scope, String(rec["time_window"]), raw_body)

        cases_grounded = number_grounded_in_text(cases, raw_body)
        deaths_grounded = number_grounded_in_text(deaths, raw_body)
        grounded_ok = cases_grounded && deaths_grounded

        cfr_plausible = true
        if cases !== nothing && deaths !== nothing && cases > 0
            if (deaths / cases) > 0.20
                cfr_plausible = false
            end
        end

        matched_event_id::Union{Int, Nothing} = nothing
        for prev in seen_events
            day_gap = abs(Dates.value(dt - prev.dt))
            if day_gap <= 2 && prev.scope == scope && prev.canon_region == canon_region
                matched_event_id = prev.event_id
                break
            end
        end

        if matched_event_id === nothing
            event_counter += 1
            event_id = event_counter
            is_duplicate = false
            push!(seen_events, (event_id = event_id, dt = dt, scope = scope, canon_region = canon_region))
        else
            event_id = matched_event_id
            is_duplicate = true
        end

        flags = String[]
        is_duplicate && push!(flags, @sprintf("cross-list duplicate of E%02d", event_id))
        !cases_grounded && push!(flags, "ungrounded cases=$(cases)")
        !deaths_grounded && push!(flags, "ungrounded deaths=$(deaths)")
        !cfr_plausible && push!(flags, "implausible CFR ($(deaths)/$(cases))")

        push!(df, (
            Int(rec["post_id"]),
            @sprintf("E%02d", event_id),
            String(rec["date_iso"]),
            String(rec["promed_list"]),
            scope,
            canon_region,
            metric_type,
            String(rec["cases_text"]),
            cases === nothing ? missing : cases,
            deaths === nothing ? missing : deaths,
            String(rec["time_window"]),
            String(rec["source_cited"]),
            is_duplicate,
            grounded_ok,
            cfr_plausible,
            isempty(flags) ? "OK" : join(flags, "; "),
        ))
    end
    return df
end

function main()
    data_dir = joinpath(REPO_ROOT, "DATA")
    output_dir = joinpath(REPO_ROOT, "OUTPUT")
    mkpath(output_dir)

    posts = _json3_to_julia(JSON3.read(read(joinpath(data_dir, "promed-ethiopia-malaria.json"), String)))
    extracted = Dict{String, Any}[]

    for (idx, post) in enumerate(posts)
        lead_text = trim_dispatch_body(String(post["body"]); max_chars = 1000)
        prompt = (
            "Read this ProMED-mail dispatch about MALARIA in Ethiopia and fill the JSON fields.\n" *
            "Rules:\n" *
            "- cases_text: copy the main MALARIA case count verbatim as written in the text " *
            "(for example '4.7 million', '51 650', '17 000', '3153', '1 251 910'), or 'none' if not stated. " *
            "Do NOT copy dengue fever counts.\n" *
            "- deaths_text: copy the main MALARIA death count verbatim (for example '918', '1157', '36', '13'), " *
            "or 'none' if not stated.\n" *
            "- region: copy the specific Ethiopian region if this is a regional alert, otherwise write 'National'.\n" *
            "- time_window: short period for the malaria count (e.g., 'Jan-Aug 2024', '1 week', '2 months').\n" *
            "- source_cited: short news or agency name only (no URL).\n\n" *
            "Subject: $(post["subject"])\n" *
            "List: $(post["promed_list"])\n" *
            "Date: $(post["date_iso"])\n\n" *
            lead_text
        )

        reply = ollama_chat(
            "qwen2.5:1.5b",
            prompt;
            system_prompt = (
                "Copy malaria surveillance strings verbatim into the JSON Schema. " *
                "Never invent counts and never copy counts belonging to other diseases."
            ),
            temperature = 0.0,
            json_schema = PROMED_SCHEMA,
            num_ctx = 1024,
            num_predict = 140,
            use_cache = true,
            cache_namespace = @sprintf("L03-promed-%02d", idx),
        )
        parsed = _json3_to_julia(JSON3.read(reply["content"]))
        parsed["post_id"] = idx
        parsed["date_iso"] = post["date_iso"]
        parsed["promed_list"] = post["promed_list"]
        parsed["_subject"] = post["subject"]
        parsed["_raw_body"] = post["body"]
        push!(extracted, parsed)
    end

    audited_df = audit_and_deduplicate(extracted)
    out_csv = joinpath(output_dir, "L03-promed-ethiopia-malaria.csv")
    CSV.write(out_csv, audited_df; missingstring = "")

    n_posts = nrow(audited_df)
    n_unique = count(x -> !x, audited_df.is_duplicate)
    n_dups = count(identity, audited_df.is_duplicate)
    n_ungrounded = count(x -> !x, audited_df.numbers_grounded)

    println("Wrote $(out_csv): $(n_posts) ProMED dispatches -> $(n_unique) distinct events ($(n_dups) cross-list duplicates), $(n_ungrounded) ungrounded numeric extraction(s).")
    for r in eachrow(audited_df)
        rc = ismissing(r.reported_cases) ? "" : string(r.reported_cases)
        rd = ismissing(r.reported_deaths) ? "" : string(r.reported_deaths)
        @printf(
            "  P%02d [%s] %s %-8s | %-13s | %-17s | cases=%9s (%s) | deaths=%5s | %s\n",
            r.post_id, r.event_id, r.date_iso, r.promed_list, r.scope, r.region,
            rc, r.cases_text, rd, r.audit_note
        )
    end
end

main()
