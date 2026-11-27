# Lecture 2 companion script: calling a local Ollama HTTP server from Julia
# using HTTP.jl and JSON3.jl, with grammar-constrained JSON output and offline
# disk caching in OUTPUT/cache/.
#
# Run from the repository root:
#   julia CODE/L02-ollama-client.jl

using HTTP
using JSON3

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

"""
    ollama_chat_jl(prompt; model="qwen2.5:1.5b", json_schema=nothing, cache_path=...)

Send a deterministic temperature-0 chat request to a local Ollama server, or
read the saved JSON response from `cache_path` when running without a server.
"""
function ollama_chat_jl(
    prompt::String;
    model::String = "qwen2.5:1.5b",
    system_prompt::String = "You are a precise mathematical epidemiology assistant.",
    json_schema = nothing,
    cache_path::String = joinpath(@__DIR__, "..", "OUTPUT", "cache", "L02-julia-client-demo.json"),
)
    mkpath(dirname(cache_path))
    base_url = get(ENV, "OLLAMA_HOST", "http://127.0.0.1:11434")

    payload = Dict{String, Any}(
        "model" => model,
        "messages" => [
            Dict("role" => "system", "content" => system_prompt),
            Dict("role" => "user", "content" => prompt),
        ],
        "stream" => false,
        "options" => Dict("temperature" => 0.0, "seed" => 2026, "num_ctx" => 2048),
    )
    if json_schema !== nothing
        payload["format"] = json_schema
    end

    try
        resp = HTTP.post(
            "$(base_url)/api/chat",
            ["Content-Type" => "application/json"],
            JSON3.write(payload);
            request_timeout = 120,
        )
        parsed = JSON3.read(String(resp.body))
        record = Dict(
            "model" => model,
            "content" => String(parsed.message.content),
        )
        open(cache_path, "w") do io
            JSON3.pretty(io, record)
        end
        return record
    catch
        if isfile(cache_path)
            raw = JSON3.read(read(cache_path, String))
            return Dict("model" => String(raw.model), "content" => String(raw.content))
        end
        error("Ollama server unreachable and cache file missing at $(cache_path)")
    end
end

p_base = get_base_p()
schema = Dict(
    "type" => "object",
    "properties" => Dict(
        "city" => Dict("type" => "string"),
        "elevation_m" => Dict("type" => "integer"),
        "population" => Dict("type" => "integer"),
    ),
    "required" => ["city", "elevation_m", "population"],
)

prompt_text = (
    "Extract city metadata as JSON: " *
    "'Arba Minch Town sits at 1,285 m elevation with a catchment population of 192,043.'"
)

result = ollama_chat_jl(prompt_text; model = "qwen2.5:1.5b", json_schema = schema)
parsed_json = JSON3.read(result["content"])

@assert Int(parsed_json.elevation_m) == 1285
@assert abs(Float64(parsed_json.population) - p_base.N_arba_minch) < 1.0

println(
    "Verified Julia client extraction for $(parsed_json.city): " *
    "elevation = $(parsed_json.elevation_m) m, N = $(parsed_json.population)"
)
