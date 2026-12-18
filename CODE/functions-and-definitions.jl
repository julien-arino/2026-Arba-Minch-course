# Shared mathematical definitions, centralised parameters, parallel worker
# allocation and ODE/CTMC simulators in Julia for the 2026 Arba Minch course.

using Distributed
using LinearAlgebra
using Printf
using Random
using SHA
using Statistics

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))
const CACHE_DIR = joinpath(REPO_ROOT, "OUTPUT", "cache")
const OLLAMA_BASE_URL = let env_url = strip(get(ENV, "OLLAMA_HOST", ""))
    isempty(env_url) ? "http://127.0.0.1:11434" : String(env_url)
end

"""
    setup_workers(; large_ratio = 3 / 7, min_free_core = 2)

Allocate local Julia worker processes conservatively so student laptops keep
at least `min_free_core` logical CPU cores available for the operating system
and any local LLM server. Returns the list of active worker IDs.
"""
function setup_workers(; large_ratio::Float64 = 3 / 7, min_free_core::Int = 2)
    total_threads = Sys.CPU_THREADS
    by_ratio = floor(Int, total_threads * large_ratio)
    by_free = max(0, total_threads - min_free_core)
    target_workers = max(0, min(by_ratio, by_free))
    current_extra = nprocs() - 1
    if target_workers > current_extra
        addprocs(target_workers - current_extra)
    end
    return workers()
end

"""
    get_base_p()

Return centralised baseline parameters as a NamedTuple so default biological
and numerical constants are never hardcoded across individual scripts.
"""
function get_base_p()
    return (
        # Reference Kermack-McKendrick SIR ODE and Lecture 1 toy network settings
        N = 10_000.0,
        I0 = 25.0,
        R0_init = 0.0,
        beta = 0.42,
        gamma = 0.14,
        t_end = 80.0,
        t_train_max = 42.0,
        dt = 0.5,
        hinge_widths = [4, 18],
        mlp_hidden_width = 16,
        gd_step_size = 0.04,
        gd_steps = 1500,
        temperatures = [0.15, 0.75, 2.50],
        emb_vocab = ["S", "I", "infects", "becomes", "malaria", "cholera"],
        emb_E0 = [
             0.05  0.16  0.11 -0.11 -0.08  0.15;
            -0.20  0.13  0.12 -0.01 -0.08 -0.09
        ],
        emb_W0 = [
            -0.10 -0.02;
             0.00  0.02;
             0.20  0.12;
             0.05  0.20;
            -0.11 -0.14;
             0.05 -0.18
        ],
        emb_step_size = 0.50,
        emb_steps = 150,
        # Reference Arba Minch catchment population (PMC11921638)
        N_arba_minch = 192_043.0,
        # Demographic turnover for Ethiopia (World Bank 2024: ~31.5 and ~6.2 per 1000/yr)
        birth_rate_per_day = 31.47 / (1000.0 * 365.0),
        death_rate_per_day = 6.20 / (1000.0 * 365.0),
        # Baseline SIR / SEIR outbreak test parameters (small community cluster)
        N_cluster = 1_000.0,
        I0_cluster = 8.0,
        beta_sir = 0.42,
        gamma_sir = 0.14,
        t_end_cluster = 70.0,
        # Water-borne cholera SIWR parameters (Codeco-type with oral vaccination)
        mu_human = 1.0 / (66.0 * 365.0),
        beta_direct = 0.08,
        beta_water = 0.35,
        gamma_cholera = 0.20,
        xi_shedding = 1.2,
        delta_pathogen = 0.33,
        kappa_half_sat = 100_000.0,
        nu_vacc = 0.004,
        omega_waning = 1.0 / (3.0 * 365.0),
        # Seasonal forcing parameters for Southern Ethiopia bimodal malaria
        gamma_malaria = 1.0 / 21.0,
        sigma_malaria = 1.0 / 12.0,
        waning_malaria = 1.0 / 180.0,
        reporting_fraction = 0.22
    )
end

"""
    rk4_integrate(rhs_fn, u0, t_span, dt, p)

 Classical fourth-order Runge-Kutta integrator on a uniform time grid. Using an
 explicit fixed-step integrator keeps educational scripts fast and dependency-free
 on modest laptops while maintaining O(dt^4) global accuracy on smooth systems.
"""
function rk4_integrate(
    rhs_fn::Function,
    u0::Vector{Float64},
    t_span::Tuple{Float64, Float64},
    dt::Float64,
    p,
)
    t0, tf = t_span
    n_steps = round(Int, (tf - t0) / dt)
    times = collect(range(t0, stop = t0 + n_steps * dt, length = n_steps + 1))
    n_state = length(u0)
    traj = Matrix{Float64}(undef, n_steps + 1, n_state)
    u = copy(u0)
    traj[1, :] .= u

    k1 = zeros(Float64, n_state)
    k2 = zeros(Float64, n_state)
    k3 = zeros(Float64, n_state)
    k4 = zeros(Float64, n_state)

    for step in 1:n_steps
        t = times[step]
        rhs_fn(k1, u, p, t)
        rhs_fn(k2, u .+ 0.5 .* dt .* k1, p, t + 0.5 * dt)
        rhs_fn(k3, u .+ 0.5 .* dt .* k2, p, t + 0.5 * dt)
        rhs_fn(k4, u .+ dt .* k3, p, t + dt)
        u .= u .+ (dt / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
        traj[step + 1, :] .= u
    end
    return times, traj
end

"""
    gillespie_sir_single(N, I0, beta, gamma, t_end, rng)

Simulate one exact continuous-time Markov chain (CTMC) trajectory of the
stochastic SIR epidemic via Doob-Gillespie's direct method, recording both
prevalence I(t) on an integer-day grid and cumulative infection events C(t).
"""
function gillespie_sir_single(
    N::Int,
    I0::Int,
    beta::Float64,
    gamma::Float64,
    t_end::Float64,
    rng::AbstractRNG,
)
    S = N - I0
    I = I0
    R = 0
    cum_inf = I0
    t = 0.0

    day_grid = collect(0.0:1.0:t_end)
    n_days = length(day_grid)
    S_grid = zeros(Int, n_days)
    I_grid = zeros(Int, n_days)
    R_grid = zeros(Int, n_days)
    C_grid = zeros(Int, n_days)

    grid_idx = 1
    while grid_idx <= n_days && day_grid[grid_idx] <= t
        S_grid[grid_idx] = S
        I_grid[grid_idx] = I
        R_grid[grid_idx] = R
        C_grid[grid_idx] = cum_inf
        grid_idx += 1
    end

    while t < t_end && I > 0
        rate_inf = beta * S * I / N
        rate_rec = gamma * I
        total_rate = rate_inf + rate_rec
        if total_rate <= 0.0
            break
        end
        # Exponentially distributed holding time with parameter total_rate
        dt_wait = -log(rand(rng)) / total_rate
        t_next = t + dt_wait

        while grid_idx <= n_days && day_grid[grid_idx] <= t_next
            S_grid[grid_idx] = S
            I_grid[grid_idx] = I
            R_grid[grid_idx] = R
            C_grid[grid_idx] = cum_inf
            grid_idx += 1
        end

        t = t_next
        if rand(rng) * total_rate < rate_inf
            S -= 1
            I += 1
            cum_inf += 1
        else
            I -= 1
            R += 1
        end
    end

    while grid_idx <= n_days
        S_grid[grid_idx] = S
        I_grid[grid_idx] = I
        R_grid[grid_idx] = R
        C_grid[grid_idx] = cum_inf
        grid_idx += 1
    end

    return (
        day = day_grid,
        S = S_grid,
        I = I_grid,
        R = R_grid,
        cum_infections = C_grid,
    )
end

function sample_poisson(rng::AbstractRNG, lam::Float64)
    lam <= 0.0 && return 0
    total = 0
    rem = lam
    while rem > 0.0
        chunk = min(rem, 200.0)
        L = exp(-chunk)
        k = 0
        p = 1.0
        while true
            k += 1
            p *= rand(rng)
            if p <= L
                total += k - 1
                break
            end
        end
        rem -= chunk
    end
    return total
end

function _require_main_module(sym::Symbol)
    if !isdefined(Main, sym)
        error("Julia script must run `using $(sym)` before calling this helper.")
    end
    return getfield(Main, sym)
end

function _json3_to_julia(val)
    if val isa AbstractDict
        out = Dict{String, Any}()
        for (k, v) in pairs(val)
            out[string(k)] = _json3_to_julia(v)
        end
        return out
    elseif val isa AbstractVector
        return Any[_json3_to_julia(v) for v in val]
    elseif val === nothing
        return nothing
    elseif val isa Symbol
        return String(val)
    else
        return val
    end
end

function _canonical_json_string(io::IO, s::AbstractString)
    write(io, '"')
    for ch in s
        cp = UInt32(ch)
        if cp == 0x22
            write(io, "\\\"")
        elseif cp == 0x5c
            write(io, "\\\\")
        elseif cp == 0x08
            write(io, "\\b")
        elseif cp == 0x0c
            write(io, "\\f")
        elseif cp == 0x0a
            write(io, "\\n")
        elseif cp == 0x0d
            write(io, "\\r")
        elseif cp == 0x09
            write(io, "\\t")
        elseif cp < 0x20
            @printf(io, "\\u%04x", cp)
        else
            write(io, ch)
        end
    end
    write(io, '"')
end

function _canonical_json_float(val::Real)
    fv = Float64(val)
    if !isfinite(fv)
        error("Non-finite float cannot be encoded in canonical JSON.")
    end
    if fv == 0.0
        return signbit(fv) ? "-0.0" : "0.0"
    end
    abs_v = abs(fv)
    if abs_v >= 1e-4 && abs_v < 1e16
        s = string(fv)
        return occursin('e', s) || occursin('E', s) ? replace(s, r"\.0([eE])" => s"\1") : s
    end
    raw = @sprintf("%.15e", fv)
    m = match(r"^([-]?\d(?:\.\d+)?)e([+-]\d+)$", raw)
    if m === nothing
        return string(fv)
    end
    mant = replace(m.captures[1], r"(\.\d*?)0+$" => s"\1")
    mant = replace(mant, r"\.$" => "")
    return "$(mant)e$(m.captures[2])"
end

function _encode_canonical_json(io::IO, x)
    if x === nothing || x === missing
        write(io, "null")
    elseif x isa Bool
        write(io, x ? "true" : "false")
    elseif x isa Integer
        print(io, x)
    elseif x isa AbstractFloat
        write(io, _canonical_json_float(x))
    elseif x isa AbstractString || x isa Symbol
        _canonical_json_string(io, string(x))
    elseif x isa AbstractDict
        ks = sort(collect(keys(x)); by = string)
        write(io, '{')
        for (idx, k) in enumerate(ks)
            idx > 1 && write(io, ", ")
            _canonical_json_string(io, string(k))
            write(io, ": ")
            _encode_canonical_json(io, x[k])
        end
        write(io, '}')
    elseif x isa NamedTuple
        ks = sort(collect(keys(x)); by = string)
        write(io, '{')
        for (idx, k) in enumerate(ks)
            idx > 1 && write(io, ", ")
            _canonical_json_string(io, string(k))
            write(io, ": ")
            _encode_canonical_json(io, getfield(x, k))
        end
        write(io, '}')
    elseif x isa AbstractVector || x isa Tuple
        write(io, '[')
        for (idx, item) in enumerate(x)
            idx > 1 && write(io, ", ")
            _encode_canonical_json(io, item)
        end
        write(io, ']')
    else
        error("Unsupported type $(typeof(x)) in canonical JSON encoder.")
    end
end

function canonical_json_encode(x)
    io = IOBuffer()
    _encode_canonical_json(io, x)
    return String(take!(io))
end

"""
    compute_cache_key(payload)

Map an arbitrary request object deterministically to a 64-character lowercase
SHA-256 hex digest matching Python `compute_cache_key`.
"""
function compute_cache_key(payload)
    canonical = canonical_json_encode(payload)
    return bytes2hex(SHA.sha256(canonical))
end

"""
    load_or_compute_cached(cache_namespace, request_payload, compute_fn; force_refresh=false)

Return a cached JSON record from `OUTPUT/cache/<namespace>-<hash[1:16]>.json`
if available; otherwise evaluate `compute_fn()`, persist it to disk and return it.
"""
function load_or_compute_cached(
    cache_namespace::AbstractString,
    request_payload,
    compute_fn::Function;
    force_refresh::Bool = false,
)
    json3 = _require_main_module(:JSON3)
    mkpath(CACHE_DIR)
    digest = compute_cache_key(request_payload)
    short_key = digest[1:16]
    safe_ns = replace(String(cache_namespace), "_" => "-")
    cache_path = joinpath(CACHE_DIR, "$(safe_ns)-$(short_key).json")

    if isfile(cache_path) && !force_refresh
        parsed = json3.read(read(cache_path, String))
        rec = _json3_to_julia(parsed)
        rec["from_cache"] = true
        return rec
    end

    fresh_raw = compute_fn()
    fresh_record = fresh_raw isa Dict{String, Any} ? fresh_raw : _json3_to_julia(fresh_raw)
    fresh_record["cache_key"] = short_key
    fresh_record["from_cache"] = false
    open(cache_path, "w") do io
        json3.pretty(io, fresh_record)
    end
    return fresh_record
end

function ollama_server_available(; timeout_sec::Real = 2.0)
    http = _require_main_module(:HTTP)
    try
        resp = http.get("$(OLLAMA_BASE_URL)/api/tags"; request_timeout = ceil(Int, timeout_sec), retry = false)
        return resp.status == 200
    catch
        return false
    end
end

function ollama_chat(
    model::AbstractString,
    user_prompt::AbstractString;
    system_prompt::AbstractString = "You are a precise mathematical modelling assistant.",
    temperature::Real = 0.0,
    json_schema = nothing,
    num_ctx::Int = 2048,
    num_predict::Int = 512,
    use_cache::Bool = true,
    cache_namespace::AbstractString = "ollama-chat",
)
    temp_val = Float64(temperature)
    request_payload = Dict{String, Any}(
        "provider" => "ollama",
        "model" => String(model),
        "system_prompt" => String(system_prompt),
        "user_prompt" => String(user_prompt),
        "temperature" => temp_val,
        "json_schema" => json_schema,
        "num_ctx" => Int(num_ctx),
        "num_predict" => Int(num_predict),
    )

    function _invoke()
        http = _require_main_module(:HTTP)
        json3 = _require_main_module(:JSON3)
        body = Dict{String, Any}(
            "model" => String(model),
            "messages" => [
                Dict("role" => "system", "content" => String(system_prompt)),
                Dict("role" => "user", "content" => String(user_prompt)),
            ],
            "stream" => false,
            "options" => Dict{String, Any}(
                "temperature" => temp_val,
                "seed" => 2026,
                "num_ctx" => Int(num_ctx),
                "num_predict" => Int(num_predict),
            ),
        )
        if json_schema !== nothing
            body["format"] = json_schema
        end

        t0 = time()
        resp = http.post(
            "$(OLLAMA_BASE_URL)/api/chat",
            ["Content-Type" => "application/json"],
            json3.write(body);
            request_timeout = 300,
            retry = false,
        )
        elapsed_sec = time() - t0
        raw = json3.read(String(resp.body))

        eval_count = Int(get(raw, :eval_count, 0))
        eval_ns = Float64(get(raw, :eval_duration, 0))
        prompt_eval_count = Int(get(raw, :prompt_eval_count, 0))
        prompt_eval_ns = Float64(get(raw, :prompt_eval_duration, 0))

        tok_per_sec = eval_ns > 0 ? eval_count / (eval_ns * 1e-9) : 0.0
        prefill_tok_per_sec = prompt_eval_ns > 0 ? prompt_eval_count / (prompt_eval_ns * 1e-9) : 0.0

        return Dict{String, Any}(
            "model" => String(model),
            "content" => String(raw.message.content),
            "wall_seconds" => round(elapsed_sec; digits = 4),
            "prompt_tokens" => prompt_eval_count,
            "output_tokens" => eval_count,
            "prefill_tok_per_sec" => round(prefill_tok_per_sec; digits = 2),
            "decode_tok_per_sec" => round(tok_per_sec; digits = 2),
        )
    end

    return use_cache ? load_or_compute_cached(cache_namespace, request_payload, _invoke) : _invoke()
end

function ollama_embed(
    texts::AbstractVector{<:AbstractString};
    model::AbstractString = "nomic-embed-text",
    use_cache::Bool = true,
    cache_namespace::AbstractString = "ollama-embed",
)
    text_vec = [String(t) for t in texts]
    request_payload = Dict{String, Any}(
        "provider" => "ollama-embed",
        "model" => String(model),
        "texts" => text_vec,
    )

    function _invoke()
        http = _require_main_module(:HTTP)
        json3 = _require_main_module(:JSON3)
        resp = http.post(
            "$(OLLAMA_BASE_URL)/api/embed",
            ["Content-Type" => "application/json"],
            json3.write(Dict("model" => String(model), "input" => text_vec));
            request_timeout = 180,
            retry = false,
        )
        data = json3.read(String(resp.body))
        return Dict{String, Any}(
            "model" => String(model),
            "embeddings" => _json3_to_julia(data.embeddings),
        )
    end

    record = use_cache ? load_or_compute_cached(cache_namespace, request_payload, _invoke) : _invoke()
    rows = record["embeddings"]
    m = length(rows)
    d = length(rows[1])
    mat = Matrix{Float64}(undef, m, d)
    for i in 1:m
        for j in 1:d
            mat[i, j] = Float64(rows[i][j])
        end
        nrm = norm(@view mat[i, :])
        if nrm > 0.0
            mat[i, :] ./= nrm
        end
    end
    return mat
end

function unit_sphere_retrieve(
    corpus_matrix::AbstractMatrix{<:Real},
    query_vector::AbstractVector{<:Real};
    top_k::Int = 3,
)
    q_unit = Float64.(query_vector)
    q_norm = norm(q_unit)
    if q_norm > 0.0
        q_unit ./= q_norm
    end
    scores = Float64.(corpus_matrix) * q_unit
    order = sortperm(scores; rev = true)[1:min(top_k, length(scores))]
    return [(Int(idx), Float64(scores[idx])) for idx in order]
end

const OPENAI_COMPAT_PROVIDERS = Dict{String, NamedTuple{(:url, :env_key, :model), Tuple{String, Union{String, Nothing}, String}}}(
    "ollama" => (
        url = "$(OLLAMA_BASE_URL)/v1/chat/completions",
        env_key = nothing,
        model = "qwen2.5:1.5b",
    ),
    "groq" => (
        url = "https://api.groq.com/openai/v1/chat/completions",
        env_key = "GROQ_API_KEY",
        model = "llama-3.3-70b-versatile",
    ),
    "gemini" => (
        url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        env_key = "GEMINI_API_KEY",
        model = "gemini-2.5-flash",
    ),
    "github" => (
        url = "https://models.inference.ai.azure.com/chat/completions",
        env_key = "GITHUB_TOKEN",
        model = "gpt-4o-mini",
    ),
    "openrouter" => (
        url = "https://openrouter.ai/api/v1/chat/completions",
        env_key = "OPENROUTER_API_KEY",
        model = "meta-llama/llama-3.3-70b-instruct:free",
    ),
)

function call_openai_compat_chat(
    provider::AbstractString,
    prompt::AbstractString;
    system::AbstractString = "You are a concise mathematical epidemiologist.",
    temperature::Real = 0.0,
    timeout_sec::Int = 60,
    json_mode::Bool = false,
)
    haskey(OPENAI_COMPAT_PROVIDERS, provider) ||
        error("Unknown provider '$(provider)'. Expected one of $(collect(keys(OPENAI_COMPAT_PROVIDERS))).")
    cfg = OPENAI_COMPAT_PROVIDERS[provider]
    http = _require_main_module(:HTTP)
    json3 = _require_main_module(:JSON3)

    headers = Pair{String, String}["Content-Type" => "application/json"]
    if cfg.env_key !== nothing
        api_key = strip(get(ENV, cfg.env_key, ""))
        if isempty(api_key)
            error("Environment variable $(cfg.env_key) is not set before calling provider='$(provider)'.")
        end
        push!(headers, "Authorization" => "Bearer $(api_key)")
    end

    payload = Dict{String, Any}(
        "model" => cfg.model,
        "messages" => [
            Dict("role" => "system", "content" => String(system)),
            Dict("role" => "user", "content" => String(prompt)),
        ],
        "temperature" => Float64(temperature),
    )
    if json_mode
        payload["response_format"] = Dict("type" => "json_object")
    end

    resp = http.post(cfg.url, headers, json3.write(payload); request_timeout = timeout_sec, retry = false)
    parsed = json3.read(String(resp.body))
    return String(parsed.choices[1].message.content)
end

function boltzmann_gibbs(z::AbstractVector{<:Real}; temperature::Real = 1.0)
    scaled = Float64.(z) ./ Float64(temperature)
    shifted = scaled .- maximum(scaled)
    weights = exp.(shifted)
    return weights ./ sum(weights)
end

function shannon_entropy(p::AbstractVector{<:Real})
    pos = filter(x -> x > 0.0, Float64.(p))
    return -sum(pos .* log.(pos))
end

function so2_block_rotation(position_index::Int, dim::Int; base::Float64 = 10000.0)
    dim % 2 == 0 || error("Dimension d_k must be even for 2x2 SO(2) blocks.")
    rot = zeros(Float64, dim, dim)
    for r in 0:(div(dim, 2) - 1)
        omega_r = base^(-2.0 * r / dim)
        angle = position_index * omega_r
        c, s = cos(angle), sin(angle)
        idx = (2 * r + 1):(2 * r + 2)
        rot[idx, idx] .= [c -s; s c]
    end
    return rot
end

function row_boltzmann_gibbs(score_matrix::AbstractMatrix{<:Real})
    m, n = size(score_matrix)
    out = zeros(Float64, m, n)
    for i in 1:m
        row_vals = Float64.(score_matrix[i, :])
        row_max = maximum(row_vals)
        exp_shifted = exp.(row_vals .- row_max)
        out[i, :] .= exp_shifted ./ sum(exp_shifted)
    end
    return out
end

function sir_rhs!(du, u, p, t)
    S, I, _R = u
    inf_flow = p.beta * S * I / p.N
    rec_flow = p.gamma * I
    du[1] = -inf_flow
    du[2] = inf_flow - rec_flow
    du[3] = rec_flow
    return nothing
end

function simulate_sir(p = get_base_p())
    u0 = [Float64(p.N) - Float64(p.I0) - Float64(p.R0_init), Float64(p.I0), Float64(p.R0_init)]
    times, traj = rk4_integrate(sir_rhs!, u0, (0.0, Float64(p.t_end)), Float64(p.dt), p)
    return (time = times, S = traj[:, 1], I = traj[:, 2], R = traj[:, 3])
end

function fit_relu_hinge_net(x_train::AbstractVector{<:Real}, y_train::AbstractVector{<:Real}, n_units::Int)
    x_arr = Float64.(x_train)
    y_arr = Float64.(y_train)
    knots = collect(range(minimum(x_arr), maximum(x_arr); length = n_units + 2))[2:(end - 1)]
    design_mat = hcat(ones(length(x_arr)), x_arr, [max.(0.0, x_arr .- k) for k in knots]...)
    reg_diag = Diagonal(vcat([0.0, 0.0], fill(1e-6, n_units)))
    coeffs = (design_mat' * design_mat + reg_diag) \ (design_mat' * y_arr)
    return (knots = knots, coeffs = vec(coeffs))
end

function eval_relu_hinge_net(model, x_eval::AbstractVector{<:Real})
    x_arr = Float64.(x_eval)
    design_mat = hcat(ones(length(x_arr)), x_arr, [max.(0.0, x_arr .- k) for k in model.knots]...)
    return vec(design_mat * model.coeffs)
end

function train_two_layer_mlp_gd(
    x_train::AbstractVector{<:Real},
    y_train::AbstractVector{<:Real};
    hidden_width::Int = 16,
    step_size::Float64 = 0.04,
    n_steps::Int = 1500,
    seed::Int = 2026,
)
    rng = MersenneTwister(seed)
    x_arr = Float64.(x_train)
    y_arr = Float64.(y_train)
    n_obs = length(x_arr)

    x_min = minimum(x_arr)
    x_span = maximum(x_arr) - x_min
    x_scaled = reshape(2.0 .* (x_arr .- x_min) ./ x_span .- 1.0, 1, n_obs)

    y_scale = maximum(abs.(y_arr))
    y_scaled = reshape(y_arr ./ y_scale, 1, n_obs)

    W1 = 1.2 .* randn(rng, hidden_width, 1)
    b1 = reshape(collect(range(-1.0, 1.0; length = hidden_width)), hidden_width, 1)
    W2 = 0.3 .* randn(rng, 1, hidden_width)
    b2 = zeros(Float64, 1, 1)

    one_row = ones(Float64, 1, n_obs)
    loss_history = zeros(Float64, n_steps)

    for step in 1:n_steps
        Z1 = W1 * x_scaled .+ b1 * one_row
        A1 = tanh.(Z1)
        Y_hat = W2 * A1 .+ b2 * one_row

        residual = Y_hat .- y_scaled
        loss_history[step] = 0.5 * mean(residual .^ 2)

        delta2 = residual ./ n_obs
        grad_W2 = delta2 * A1'
        grad_b2 = sum(delta2; dims = 2)

        delta1 = (W2' * delta2) .* (1.0 .- A1 .^ 2)
        grad_W1 = delta1 * x_scaled'
        grad_b1 = sum(delta1; dims = 2)

        W1 .-= step_size .* grad_W1
        b1 .-= step_size .* grad_b1
        W2 .-= step_size .* grad_W2
        b2 .-= step_size .* grad_b2
    end

    return (
        W1 = W1,
        b1 = b1,
        W2 = W2,
        b2 = b2,
        x_min = x_min,
        x_span = x_span,
        y_scale = y_scale,
        loss_history = loss_history,
    )
end

"""
    nelder_mead_optimize(fn, x0; max_iter=1500, tol=1e-9)

Derivative-free Nelder-Mead simplex minimiser matching standard reflection,
expansion, contraction and shrink rules.
"""
function nelder_mead_optimize(
    fn::Function,
    x0::AbstractVector{<:Real};
    max_iter::Int = 1500,
    tol::Float64 = 1e-9,
)
    n = length(x0)
    simplex = Vector{Vector{Float64}}(undef, n + 1)
    simplex[1] = Float64.(x0)
    for i in 1:n
        v = copy(simplex[1])
        v[i] = abs(v[i]) > 0.0 ? v[i] * 1.05 : 0.00025
        simplex[i + 1] = v
    end
    fvals = [Float64(fn(v)) for v in simplex]

    iter = 0
    while iter < max_iter
        ord = sortperm(fvals)
        simplex = simplex[ord]
        fvals = fvals[ord]

        spread = maximum(norm(simplex[i] - simplex[1]) for i in 2:(n + 1))
        fspread = abs(fvals[end] - fvals[1])
        if spread <= tol && fspread <= tol
            break
        end

        centroid = sum(simplex[1:n]) ./ n
        x_refl = centroid .+ 1.0 .* (centroid .- simplex[end])
        f_refl = Float64(fn(x_refl))

        if fvals[1] <= f_refl < fvals[n]
            simplex[end] = x_refl
            fvals[end] = f_refl
        elseif f_refl < fvals[1]
            x_exp = centroid .+ 2.0 .* (x_refl .- centroid)
            f_exp = Float64(fn(x_exp))
            if f_exp < f_refl
                simplex[end] = x_exp
                fvals[end] = f_exp
            else
                simplex[end] = x_refl
                fvals[end] = f_refl
            end
        else
            if f_refl < fvals[end]
                x_con = centroid .+ 0.5 .* (x_refl .- centroid)
                f_con = Float64(fn(x_con))
                if f_con <= f_refl
                    simplex[end] = x_con
                    fvals[end] = f_con
                else
                    for i in 2:(n + 1)
                        simplex[i] = simplex[1] .+ 0.5 .* (simplex[i] .- simplex[1])
                        fvals[i] = Float64(fn(simplex[i]))
                    end
                end
            else
                x_con = centroid .+ 0.5 .* (simplex[end] .- centroid)
                f_con = Float64(fn(x_con))
                if f_con < fvals[end]
                    simplex[end] = x_con
                    fvals[end] = f_con
                else
                    for i in 2:(n + 1)
                        simplex[i] = simplex[1] .+ 0.5 .* (simplex[i] .- simplex[1])
                        fvals[i] = Float64(fn(simplex[i]))
                    end
                end
            end
        end
        iter += 1
    end

    ord = sortperm(fvals)
    return (par = simplex[ord[1]], value = fvals[ord[1]], iterations = iter)
end

"""
    levenberg_marquardt_fit(residual_fn, x0; lower=..., upper=..., max_iter=150, tol=1e-8)

Box-constrained Levenberg-Marquardt nonlinear least-squares solver using
finite-difference Jacobians.
"""
function levenberg_marquardt_fit(
    residual_fn::Function,
    x0::AbstractVector{<:Real};
    lower::AbstractVector{<:Real} = fill(-Inf, length(x0)),
    upper::AbstractVector{<:Real} = fill(Inf, length(x0)),
    max_iter::Int = 150,
    tol::Float64 = 1e-8,
    fd_eps::Float64 = 1e-6,
)
    lo = Float64.(lower)
    hi = Float64.(upper)
    x = clamp.(Float64.(x0), lo, hi)
    r = Float64.(residual_fn(x))
    cost = 0.5 * sum(abs2, r)
    lambda = 1e-3
    n_p = length(x)
    n_r = length(r)
    J = Matrix{Float64}(undef, n_r, n_p)

    iters = 0
    for iter in 1:max_iter
        iters = iter
        for j in 1:n_p
            h = fd_eps * max(1.0, abs(x[j]))
            x_pert = copy(x)
            if x[j] + h <= hi[j]
                x_pert[j] = x[j] + h
                J[:, j] .= (Float64.(residual_fn(x_pert)) .- r) ./ h
            else
                x_pert[j] = x[j] - h
                J[:, j] .= (r .- Float64.(residual_fn(x_pert))) ./ h
            end
        end

        jtj = J' * J
        jtr = J' * r
        norm(jtr, Inf) < tol && break

        accepted = false
        for _ in 1:12
            diag_scale = max.(diag(jtj), 1e-6)
            step = -((jtj + lambda .* Diagonal(diag_scale) + 1e-9 .* I) \ jtr)
            x_cand = clamp.(x .+ step, lo, hi)
            r_cand = Float64.(residual_fn(x_cand))
            cost_cand = 0.5 * sum(abs2, r_cand)
            if cost_cand < cost
                rel_impr = (cost - cost_cand) / max(1.0, cost)
                step_norm = norm(x_cand - x)
                x = x_cand
                r = r_cand
                cost = cost_cand
                lambda = max(lambda * 0.3, 1e-9)
                accepted = true
                if rel_impr < tol && step_norm < tol
                    return (par = x, cost = cost, residuals = r, iterations = iters)
                end
                break
            else
                lambda *= 5.0
            end
        end
        !accepted && break
    end
    return (par = x, cost = cost, residuals = r, iterations = iters)
end

const BIB_USER_AGENT = "ArbaMinchCourseBibAuditor/1.0 (mailto:julien.arino@umanitoba.ca)"

function parse_bibtex_text(raw_bibtex::AbstractString)
    cleaned_lines = [line for line in split(raw_bibtex, r"\r?\n") if !startswith(lstrip(line), "%")]
    text = join(cleaned_lines, "\n")
    entries = Dict{String, Any}[]
    pos = firstindex(text)
    last_idx = lastindex(text)

    while pos <= last_idx
        at_idx = findnext('@', text, pos)
        at_idx === nothing && break
        hdr = match(r"^@([A-Za-z]+)\s*\{", SubString(text, at_idx))
        if hdr === nothing
            pos = nextind(text, at_idx)
            continue
        end
        entry_type = lowercase(hdr.captures[1])
        body_start = at_idx + ncodeunits(hdr.match)

        depth = 1
        cursor = body_start
        in_quotes = false
        prev_ch = '\0'
        while cursor <= last_idx && depth > 0
            ch = text[cursor]
            if ch == '"' && prev_ch != '\\' && depth == 1
                in_quotes = !in_quotes
            elseif !in_quotes
                if ch == '{'
                    depth += 1
                elseif ch == '}'
                    depth -= 1
                end
            end
            prev_ch = ch
            cursor = nextind(text, cursor)
        end

        body_end = prevind(text, prevind(text, cursor))
        body = body_end >= body_start ? strip(text[body_start:body_end]) : ""
        pos = cursor

        if entry_type in ("comment", "preamble", "string")
            continue
        end
        first_comma = findfirst(',', body)
        first_comma === nothing && continue
        cite_key = String(strip(body[firstindex(body):prevind(body, first_comma)]))
        fields_blob = SubString(body, nextind(body, first_comma))

        fields = Dict{String, String}()
        f_pos = firstindex(fields_blob)
        f_last = lastindex(fields_blob)
        while f_pos <= f_last
            while f_pos <= f_last && fields_blob[f_pos] in (' ', '\t', '\r', '\n', ',')
                f_pos = nextind(fields_blob, f_pos)
            end
            f_pos > f_last && break
            km = match(r"^([A-Za-z0-9_\-]+)\s*=\s*", SubString(fields_blob, f_pos))
            km === nothing && break
            field_name = lowercase(km.captures[1])
            f_pos += ncodeunits(km.match)
            f_pos > f_last && break

            opener = fields_blob[f_pos]
            if opener == '{'
                b_depth = 1
                v_start = nextind(fields_blob, f_pos)
                f_pos = v_start
                while f_pos <= f_last && b_depth > 0
                    ch = fields_blob[f_pos]
                    if ch == '{'
                        b_depth += 1
                    elseif ch == '}'
                        b_depth -= 1
                    end
                    f_pos = nextind(fields_blob, f_pos)
                end
                v_end = prevind(fields_blob, prevind(fields_blob, f_pos))
                raw_val = v_end >= v_start ? fields_blob[v_start:v_end] : ""
            elseif opener == '"'
                v_start = nextind(fields_blob, f_pos)
                f_pos = v_start
                p_ch = '"'
                while f_pos <= f_last
                    ch = fields_blob[f_pos]
                    if ch == '"' && p_ch != '\\'
                        break
                    end
                    p_ch = ch
                    f_pos = nextind(fields_blob, f_pos)
                end
                v_end = prevind(fields_blob, f_pos)
                raw_val = v_end >= v_start ? fields_blob[v_start:v_end] : ""
                if f_pos <= f_last
                    f_pos = nextind(fields_blob, f_pos)
                end
            else
                v_start = f_pos
                while f_pos <= f_last && !(fields_blob[f_pos] in (',', '\r', '\n'))
                    f_pos = nextind(fields_blob, f_pos)
                end
                v_end = prevind(fields_blob, f_pos)
                raw_val = v_end >= v_start ? fields_blob[v_start:v_end] : ""
            end
            fields[field_name] = strip(replace(raw_val, r"\s+" => " "))
        end

        push!(entries, Dict{String, Any}(
            "entry_type" => entry_type,
            "cite_key" => cite_key,
            "fields" => fields,
        ))
    end
    return entries
end

function strip_latex_markup(text::AbstractString)
    s = String(text)
    repls = (
        "\\L" => "L", "\\l" => "l", "\\O" => "O", "\\o" => "o", "\\ss" => "ss",
        "\\ae" => "ae", "\\AE" => "AE", "\\oe" => "oe", "\\OE" => "OE",
        "---" => " ", "--" => "-", "~" => " ",
    )
    for (src, dst) in repls
        s = replace(s, src => dst)
    end
    s = replace(s, r"\\[cuvHkdbtro'\"`^~.=]\s*\{([A-Za-z])\}" => s"\1")
    s = replace(s, r"\\['\"`^~.=]([A-Za-z])" => s"\1")
    s = replace(s, r"\\[A-Za-z]+\{([^{}]*)\}" => s"\1")
    s = replace(s, '{' => "", '}' => "", '\\' => "")
    nfkd = Base.Unicode.normalize(s, :NFKD)
    stripped = String([c for c in nfkd if Base.Unicode.category_code(c) != Base.Unicode.UTF8PROC_CATEGORY_MN])
    return strip(replace(stripped, r"\s+" => " "))
end

function normalise_title_tokens(title::AbstractString)
    no_html = replace(title, r"<[^>]+>" => " ")
    clean = lowercase(strip_latex_markup(no_html))
    stop_words = Set(["the", "and", "for", "with", "from", "into", "that", "this", "are", "via"])
    toks = Set{String}()
    for m in eachmatch(r"[a-z0-9]+", clean)
        w = m.match
        if length(w) >= 3 && !(w in stop_words)
            push!(toks, w)
        end
    end
    return toks
end

function extract_first_author_surname(author_field::AbstractString)
    raw_trimmed = strip(author_field)
    if startswith(raw_trimmed, "{") && endswith(raw_trimmed, "}") && !occursin(" and ", raw_trimmed)
        toks = [m.match for m in eachmatch(r"[a-z0-9]+", lowercase(strip_latex_markup(raw_trimmed)))]
        return isempty(toks) ? "" : toks[1]
    end
    first_author = strip(split(raw_trimmed, r"\s+and\s+"; limit = 2)[1])
    clean = strip_latex_markup(first_author)
    if occursin(',', clean)
        surname_part = strip(split(clean, ','; limit = 2)[1])
    else
        parts = split(clean)
        surname_part = isempty(parts) ? "" : parts[end]
    end
    toks = [m.match for m in eachmatch(r"[a-z0-9]+", lowercase(surname_part))]
    return isempty(toks) ? "" : toks[end]
end

function clean_doi(raw_doi::AbstractString)
    s = strip(raw_doi)
    s = replace(s, r"^https?://(dx\.)?doi\.org/"i => "")
    s = replace(s, r"^doi:\s*"i => "")
    return String(strip(s))
end

function lookup_registry_metadata(;
    doi::Union{AbstractString, Nothing} = nothing,
    eprint::Union{AbstractString, Nothing} = nothing,
    use_cache::Bool = true,
    offline_only::Bool = false,
)
    norm_doi = doi !== nothing ? clean_doi(doi) : ""
    norm_eprint = eprint !== nothing ? String(strip(eprint)) : ""
    if isempty(norm_doi) && isempty(norm_eprint)
        return Dict{String, Any}("found" => false, "source" => "none", "reason" => "no_doi_or_eprint")
    end

    request_payload = Dict{String, Any}(
        "service" => "bib-registry-v1",
        "doi" => lowercase(norm_doi),
        "eprint" => lowercase(norm_eprint),
    )

    if offline_only
        json3 = _require_main_module(:JSON3)
        digest = compute_cache_key(request_payload)
        cache_path = joinpath(CACHE_DIR, "bib-lookup-$(digest[1:16]).json")
        if isfile(cache_path)
            rec = _json3_to_julia(json3.read(read(cache_path, String)))
            rec["from_cache"] = true
            return rec
        end
        return Dict{String, Any}("found" => false, "source" => "offline-cache-miss", "reason" => "not_in_local_cache")
    end

    http = _require_main_module(:HTTP)
    json3 = _require_main_module(:JSON3)

    extract_toks(s) = [m.match for m in eachmatch(r"[a-z0-9]+", lowercase(strip_latex_markup(s)))]

    function _query_datacite(target_doi::String)
        url = "https://api.datacite.org/dois/$(http.URIs.escapeuri(target_doi))"
        resp = http.get(url, ["User-Agent" => BIB_USER_AGENT]; request_timeout = 15, status_exception = false, retry = false)
        resp.status != 200 && return nothing
        parsed = json3.read(String(resp.body))
        attrs = parsed.data.attributes
        titles = get(attrs, :titles, Any[])
        reg_title = isempty(titles) ? "" : String(get(titles[1], :title, ""))
        surnames = String[]
        for cr in get(attrs, :creators, Any[])
            fam = String(get(cr, :familyName, get(cr, :name, "")))
            toks = extract_toks(fam)
            !isempty(toks) && push!(surnames, toks[end])
        end
        years = Int[]
        pub_yr = get(attrs, :publicationYear, nothing)
        if pub_yr !== nothing
            y = tryparse(Int, string(pub_yr))
            y !== nothing && push!(years, y)
        end
        for dt_item in get(attrs, :dates, Any[])
            ym = match(r"^(\d{4})", string(get(dt_item, :date, "")))
            ym !== nothing && push!(years, parse(Int, ym.captures[1]))
        end
        return Dict{String, Any}(
            "found" => true, "source" => "DataCite", "doi" => target_doi, "title" => reg_title,
            "author_surnames" => surnames, "years" => sort(unique(years)), "volume" => "", "first_page" => "",
        )
    end

    function _query_crossref(target_doi::String)
        url = "https://api.crossref.org/works/$(http.URIs.escapeuri(target_doi))"
        resp = http.get(url, ["User-Agent" => BIB_USER_AGENT]; request_timeout = 15, status_exception = false, retry = false)
        resp.status != 200 && return nothing
        msg = json3.read(String(resp.body)).message
        titles = get(msg, :title, Any[])
        subtitles = get(msg, :subtitle, Any[])
        t1 = isempty(titles) ? "" : String(titles[1])
        t2 = isempty(subtitles) ? "" : String(subtitles[1])
        reg_title = strip("$(t1) $(t2)")
        surnames = String[]
        for au in get(msg, :author, Any[])
            fam = String(get(au, :family, get(au, :name, "")))
            toks = extract_toks(fam)
            !isempty(toks) && push!(surnames, toks[end])
        end
        years = Int[]
        for dk in (:var"published-print", :var"published-online", :issued, :published)
            sub = get(msg, dk, nothing)
            if sub !== nothing
                dp = get(sub, :var"date-parts", Any[])
                if !isempty(dp) && !isempty(dp[1]) && dp[1][1] !== nothing
                    push!(years, Int(dp[1][1]))
                end
            end
        end
        page_raw = strip(string(get(msg, :page, get(msg, :var"article-number", ""))))
        first_page = isempty(page_raw) ? "" : String(strip(split(page_raw, r"[-–,]")[1]))
        return Dict{String, Any}(
            "found" => true, "source" => "Crossref", "doi" => String(get(msg, :DOI, target_doi)),
            "title" => reg_title, "author_surnames" => surnames, "years" => sort(unique(years)),
            "volume" => String(strip(string(get(msg, :volume, "")))), "first_page" => first_page,
        )
    end

    function _query_arxiv(arxiv_id::String)
        url = "https://export.arxiv.org/api/query?id_list=$(http.URIs.escapeuri(arxiv_id))"
        resp = http.get(url, ["User-Agent" => BIB_USER_AGENT]; request_timeout = 15, status_exception = false, retry = false)
        resp.status != 200 && return nothing
        xml_text = String(resp.body)
        em = match(r"<entry>(.*?)</entry>"s, xml_text)
        em === nothing && return nothing
        blob = em.captures[1]
        tm = match(r"<title[^>]*>(.*?)</title>"s, blob)
        pm = match(r"<published[^>]*>(.*?)</published>"s, blob)
        (tm === nothing || pm === nothing) && return nothing
        reg_title = strip(replace(tm.captures[1], r"\s+" => " "))
        surnames = String[]
        for am in eachmatch(r"<author>\s*<name>(.*?)</name>\s*</author>"s, blob)
            toks = extract_toks(am.captures[1])
            !isempty(toks) && push!(surnames, toks[end])
        end
        years = Int[]
        for ym_match in (pm, match(r"<updated[^>]*>(.*?)</updated>"s, blob))
            if ym_match !== nothing
                ym = match(r"^(\d{4})", strip(ym_match.captures[1]))
                ym !== nothing && push!(years, parse(Int, ym.captures[1]))
            end
        end
        return Dict{String, Any}(
            "found" => true, "source" => "arXiv",
            "doi" => isempty(norm_doi) ? "10.48550/arXiv.$(arxiv_id)" : norm_doi,
            "title" => reg_title, "author_surnames" => surnames, "years" => sort(unique(years)),
            "volume" => "", "first_page" => "",
        )
    end

    function _invoke()
        if startswith(lowercase(norm_doi), "10.48550/arxiv.")
            rec = _query_datacite(norm_doi)
            rec !== nothing && return rec
            inferred = isempty(norm_eprint) ? replace(norm_doi, r"^10\.48550/arxiv\."i => "") : norm_eprint
            rec = _query_arxiv(inferred)
            rec !== nothing && return rec
            return Dict{String, Any}("found" => false, "source" => "DataCite/arXiv", "doi" => norm_doi, "reason" => "http_404")
        end
        if !isempty(norm_doi)
            rec = _query_crossref(norm_doi)
            rec !== nothing && return rec
            rec = _query_datacite(norm_doi)
            rec !== nothing && return rec
            return Dict{String, Any}("found" => false, "source" => "Crossref/DataCite", "doi" => norm_doi, "reason" => "http_404")
        end
        rec = _query_arxiv(norm_eprint)
        rec !== nothing && return rec
        return Dict{String, Any}("found" => false, "source" => "arXiv", "doi" => "", "reason" => "http_404")
    end

    try
        return use_cache ? load_or_compute_cached("bib-lookup", request_payload, _invoke) : _invoke()
    catch exc
        return Dict{String, Any}("found" => false, "source" => "network-error", "doi" => norm_doi, "reason" => string(typeof(exc)))
    end
end

"""
    train_toy_embedding_gd(corpus_lines, vocab, E0, W0; step_size = 0.5, n_steps = 150)

Train a two-matrix next-token embedding bottleneck (`E` in `M_{dV}`, `W` in `M_{Vd}`)
on adjacent token pairs extracted from `corpus_lines` by explicit full-batch
gradient descent on average negative multinomial log-likelihood.
"""
function train_toy_embedding_gd(
    corpus_lines::Vector{String},
    vocab::Vector{String},
    E0::Matrix{Float64},
    W0::Matrix{Float64};
    step_size::Float64 = 0.5,
    n_steps::Int = 150,
)
    token_to_id = Dict(tok => idx for (idx, tok) in enumerate(vocab))
    pairs = Tuple{Int, Int}[]
    for raw_line in corpus_lines
        ln = strip(raw_line)
        isempty(ln) && continue
        words = split(ln)
        ids = [token_to_id[String(w)] for w in words]
        for k in 1:(length(ids) - 1)
            push!(pairs, (ids[k], ids[k + 1]))
        end
    end
    n_pairs = length(pairs)
    V = length(vocab)
    E = copy(E0)
    W = copy(W0)

    function eval_loss_and_grads(E_mat::Matrix{Float64}, W_mat::Matrix{Float64})
        gE = zeros(Float64, size(E_mat))
        gW = zeros(Float64, size(W_mat))
        total_loss = 0.0
        for (a, b) in pairs
            c_vec = E_mat[:, a]
            z = W_mat * c_vec
            z_shift = exp.(z .- maximum(z))
            p = z_shift ./ sum(z_shift)
            total_loss -= log(p[b]) / n_pairs
            dz = copy(p)
            dz[b] -= 1.0
            dz ./= n_pairs
            gW .+= dz * c_vec'
            gE[:, a] .+= W_mat' * dz
        end
        return total_loss, gE, gW
    end

    loss_history = zeros(Float64, n_steps + 1)
    snapshots = Vector{Matrix{Float64}}(undef, n_steps + 1)
    for step in 0:n_steps
        loss_val, gE, gW = eval_loss_and_grads(E, W)
        loss_history[step + 1] = loss_val
        snapshots[step + 1] = copy(E)
        if step < n_steps
            E .-= step_size .* gE
            W .-= step_size .* gW
        end
    end

    pred_probs = zeros(Float64, V, V)
    for a in 1:V
        z = W * E[:, a]
        z_shift = exp.(z .- maximum(z))
        pred_probs[a, :] .= z_shift ./ sum(z_shift)
    end

    return (
        E = E,
        W = W,
        pairs = pairs,
        loss_history = loss_history,
        snapshots = snapshots,
        pred_probs = pred_probs,
    )
end
