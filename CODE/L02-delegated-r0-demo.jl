# Lecture 2 companion script in Julia: delegated deterministic evaluation ("tool calling").
# A local Ollama model (with JSON Schema masking) or remote OpenAI-compatible API
# translates a prose epidemiology prompt into typed JSON arguments, while Julia
# evaluates R0 = beta / gamma deterministically.
#
# Run from the repository root:
#   julia CODE/L02-delegated-r0-demo.jl --provider ollama
#   julia CODE/L02-delegated-r0-demo.jl --provider groq \
#     --prompt "Compute R0 for an SIR model with beta = 0.4 per day and gamma = 0.1 per day."

using HTTP
using JSON3

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

const DEFAULT_DELEGATED_PROMPT = "Compute R0 for an SIR model with beta = 0.4 per day and gamma = 0.1 per day."
const DELEGATED_CACHE_PATH = joinpath(REPO_ROOT, "OUTPUT", "cache", "L02-delegated-r0-demo.json")

const TOOL_SCHEMA_JL = Dict(
    "type" => "object",
    "properties" => Dict(
        "fn" => Dict("type" => "string", "enum" => ["compute_sir_r0"]),
        "beta" => Dict("type" => "number"),
        "gamma" => Dict("type" => "number"),
    ),
    "required" => ["fn", "beta", "gamma"],
)

const DELEGATED_SYS_PROMPT = (
    "Return ONLY a JSON object {\"fn\":\"compute_sir_r0\",\"beta\":<number>,\"gamma\":<number>} " *
    "extracting daily transmission rate beta and recovery rate gamma. Do not compute R0 yourself."
)

function compute_sir_r0(beta::Real, gamma::Real)
    (beta > 0 && gamma > 0) || error("SIR rates beta and gamma must be strictly positive.")
    return Float64(beta) / Float64(gamma)
end

function main()
    provider = "ollama"
    prompt = DEFAULT_DELEGATED_PROMPT

    i = 1
    while i <= length(ARGS)
        flag = ARGS[i]
        if flag == "--provider" && i < length(ARGS)
            provider = ARGS[i + 1]
            i += 2
        elseif flag == "--prompt" && i < length(ARGS)
            prompt = ARGS[i + 1]
            i += 2
        else
            error("Unknown or incomplete argument: $(flag)")
        end
    end

    haskey(OPENAI_COMPAT_PROVIDERS, provider) ||
        error("Unknown provider '$(provider)'. Choose from: $(collect(keys(OPENAI_COMPAT_PROVIDERS))).")

    if provider == "ollama"
        if ollama_server_available()
            res = ollama_chat(
                "qwen2.5:1.5b",
                prompt;
                system_prompt = DELEGATED_SYS_PROMPT,
                temperature = 0.0,
                json_schema = TOOL_SCHEMA_JL,
                use_cache = false,
            )
            model_used = "qwen2.5:1.5b"
            raw_json = String(res["content"])
            if prompt == DEFAULT_DELEGATED_PROMPT
                mkpath(dirname(DELEGATED_CACHE_PATH))
                open(DELEGATED_CACHE_PATH, "w") do io
                    JSON3.pretty(io, Dict("model" => model_used, "content" => raw_json))
                end
            end
        elseif prompt == DEFAULT_DELEGATED_PROMPT && isfile(DELEGATED_CACHE_PATH)
            cached = JSON3.read(read(DELEGATED_CACHE_PATH, String))
            model_used = String(cached.model)
            raw_json = String(cached.content)
        else
            error("Local Ollama server unavailable on 127.0.0.1:11434.")
        end
    else
        cfg = OPENAI_COMPAT_PROVIDERS[provider]
        model_used = cfg.model
        raw_json = String(call_openai_compat_chat(
            provider,
            prompt;
            system = DELEGATED_SYS_PROMPT,
            temperature = 0.0,
            json_mode = true,
        ))
    end

    parsed = JSON3.read(raw_json)
    beta_val = Float64(parsed.beta)
    gamma_val = Float64(parsed.gamma)
    r0_val = compute_sir_r0(beta_val, gamma_val)
    compact = JSON3.write(Dict("fn" => String(parsed.fn), "beta" => beta_val, "gamma" => gamma_val))
    println("Structured call ($(provider) / $(model_used)): $(compact)")
    println("Deterministic Julia evaluation: compute_sir_r0(beta=$(beta_val), gamma=$(gamma_val)) = $(round(r0_val; digits=4))")
end

main()
