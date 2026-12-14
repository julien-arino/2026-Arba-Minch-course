# Minimal zero-SDK HTTP clients in Julia for GroqCloud, Google AI Studio (Gemini),
# OpenRouter and local Ollama using the shared OpenAI-compatible JSON endpoint.
#
# Run from the repository root:
#   julia CODE/L02-free-api-clients.jl --provider groq --dry-run
#   julia CODE/L02-free-api-clients.jl --provider gemini

using HTTP
using JSON3

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

function main()
    provider = "groq"
    prompt = (
        "Write the basic reproduction number R0 for an SIR model with " *
        "mass-action incidence beta*S*I/N and recovery rate gamma."
    )
    dry_run = false

    i = 1
    while i <= length(ARGS)
        flag = ARGS[i]
        if flag == "--provider" && i < length(ARGS)
            provider = ARGS[i + 1]
            i += 2
        elseif flag == "--prompt" && i < length(ARGS)
            prompt = ARGS[i + 1]
            i += 2
        elseif flag == "--dry-run"
            dry_run = true
            i += 1
        else
            error("Unknown or incomplete argument: $(flag)")
        end
    end

    haskey(OPENAI_COMPAT_PROVIDERS, provider) ||
        error("Unknown provider '$(provider)'. Choose from: $(collect(keys(OPENAI_COMPAT_PROVIDERS))).")

    cfg = OPENAI_COMPAT_PROVIDERS[provider]
    if dry_run
        env_str = cfg.env_key === nothing ? "None" : cfg.env_key
        println("[dry-run] provider=$(provider) url=$(cfg.url) model=$(cfg.model) env_key=$(env_str)")
        return
    end

    reply = call_openai_compat_chat(provider, prompt)
    println(reply)
end

main()
