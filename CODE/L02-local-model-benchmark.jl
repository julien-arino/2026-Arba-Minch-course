# Lecture 2 companion script in Julia: block scalar discretisation (quantisation),
# 8 GB laptop memory arithmetic, low-rank matrix perturbations (LoRA) and CPU
# inference benchmarks sharing SHA-256 disk caching with Python and R.
#
# Run from the repository root:
#   julia CODE/L02-local-model-benchmark.jl

using CSV
using DataFrames
using HTTP
using JSON3
using LinearAlgebra
using Random

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

function quantise_symmetric(W::Matrix{Float64}, bits::Int; block_size::Union{Int, Nothing} = nothing)
    q_max = (1 << (bits - 1)) - 1
    flat = vec(permutedims(W))

    if block_size === nothing
        max_abs = maximum(abs.(flat))
        scale = max_abs > 0.0 ? max_abs / q_max : 1.0
        q = clamp.(round.(flat ./ scale), -q_max, q_max)
        return permutedims(reshape(q .* scale, size(W, 2), size(W, 1)))
    end

    n_total = length(flat)
    pad = mod(-n_total, block_size)
    flat_padded = pad > 0 ? vcat(flat, zeros(Float64, pad)) : flat
    blocks = permutedims(reshape(flat_padded, block_size, :))
    block_max = maximum(abs.(blocks); dims = 2)
    scales = ifelse.(block_max .> 0.0, block_max ./ q_max, 1.0)
    q_blocks = clamp.(round.(blocks ./ scales), -q_max, q_max)
    reconstructed = vec(permutedims(q_blocks .* scales))[1:n_total]
    return permutedims(reshape(reconstructed, size(W, 2), size(W, 1)))
end

function run_quantisation_experiment(output_dir::String)
    rng = MersenneTwister(2026)
    m, n = 512, 512
    W = 0.02 .* randn(rng, m, n)
    outlier_cols = randperm(rng, n)[1:4]
    W[:, outlier_cols] .*= 8.5

    x_probe = randn(rng, n, 32)
    y_exact = W * x_probe
    norm_W = norm(W)
    norm_y = norm(y_exact)

    df = DataFrame(
        nominal_bits = Int[],
        effective_bits_per_weight = Float64[],
        scheme = String[],
        rel_frobenius_error = Float64[],
        rel_matvec_error = Float64[],
    )
    schemes = [
        ("Global single scale", nothing, 0.0),
        ("Blockwise scale (B = 32)", 32, 16.0 / 32.0),
    ]
    for bits in [2, 3, 4, 6, 8], (scheme, bsize, overhead) in schemes
        W_hat = quantise_symmetric(W, bits; block_size = bsize)
        rel_fro = norm(W - W_hat) / norm_W
        rel_act = norm(y_exact - W_hat * x_probe) / norm_y
        push!(df, (bits, round(bits + overhead; digits = 2), scheme, round(rel_fro; digits = 6), round(rel_act; digits = 6)))
    end

    out_path = joinpath(output_dir, "L02-quantisation-errors.csv")
    CSV.write(out_path, df)
    println("Wrote $(out_path)")
end

function run_memory_budget_table(output_dir::String)
    param_billions = [0.5, 1.5, 3.0, 4.0, 7.0, 8.0, 14.0]
    os_and_runtime_gb = 2.20
    precisions = [
        ("FP16 (16-bit float)", 16.0),
        ("Q8_0 (8-bit block)", 8.5),
        ("Q4_K_M (4-bit block)", 4.65),
    ]

    df = DataFrame(
        params_billions = Float64[],
        precision = String[],
        effective_bits = Float64[],
        weights_gb = Float64[],
        kv_cache_gb = Float64[],
        os_overhead_gb = Float64[],
        total_ram_gb = Float64[],
        fits_in_8gb = Bool[],
    )
    for p_b in param_billions
        kv_cache_gb = round(0.12 + 0.07 * p_b; digits = 3)
        for (label, eff_bits) in precisions
            weights_gb = (p_b * 1e9 * (eff_bits / 8.0)) / (1024.0^3)
            total_gb = os_and_runtime_gb + kv_cache_gb + weights_gb
            push!(df, (
                p_b,
                label,
                eff_bits,
                round(weights_gb; digits = 2),
                round(kv_cache_gb; digits = 2),
                os_and_runtime_gb,
                round(total_gb; digits = 2),
                total_gb <= 7.6,
            ))
        end
    end

    out_path = joinpath(output_dir, "L02-memory-budget.csv")
    CSV.write(out_path, df)
    println("Wrote $(out_path)")
end

function run_low_rank_perturbation_demo(output_dir::String)
    d = 512
    singular_vals = Float64.(1:d) .^ (-1.35)
    total_energy = sum(singular_vals .^ 2)
    full_params = d * d

    df = DataFrame(
        rank_r = Int[],
        trainable_params = Int[],
        full_matrix_params = Int[],
        param_fraction_pct = Float64[],
        spectral_energy_pct = Float64[],
        rel_frobenius_error = Float64[],
    )
    for r in [1, 2, 4, 8, 16, 32, 64, 128]
        captured_energy = sum(singular_vals[1:r] .^ 2) / total_energy
        rel_fro_error = sqrt(max(0.0, 1.0 - captured_energy))
        lora_params = r * (d + d)
        push!(df, (
            r,
            lora_params,
            full_params,
            round(100.0 * lora_params / full_params; digits = 2),
            round(100.0 * captured_energy; digits = 2),
            round(rel_fro_error; digits = 5),
        ))
    end

    out_path = joinpath(output_dir, "L02-low-rank-budget.csv")
    CSV.write(out_path, df)
    println("Wrote $(out_path)")
end

function query_ollama_model_size_mb(model_tag::String)
    try
        out = read(`ollama list`, String)
        for ln in split(out, '\n')[2:end]
            parts = split(strip(ln))
            if length(parts) >= 4 && parts[1] == model_tag
                val = parse(Float64, parts[3])
                unit = uppercase(parts[4])
                return unit == "GB" ? round(val * 1024.0; digits = 1) : round(val; digits = 1)
            end
        end
    catch
    end
    return 0.0
end

function run_live_cpu_benchmarks(output_dir::String)
    models = [
        ("qwen2.5:0.5b", 0.49, 397.8),
        ("qwen2.5:1.5b", 1.54, 986.0),
        ("llama3.2:3b", 3.21, 2019.3),
        ("qwen2.5-coder:3b", 3.09, 1929.8),
    ]

    epi_schema = Dict{String, Any}(
        "type" => "object",
        "properties" => Dict{String, Any}(
            "location" => Dict("type" => "string"),
            "confirmed_cases" => Dict("type" => "integer"),
            "pf_cases" => Dict("type" => "integer"),
            "pv_cases" => Dict("type" => "integer"),
        ),
        "required" => ["location", "confirmed_cases", "pf_cases", "pv_cases"],
    )

    prompt_json = (
        "Extract the malaria counts into JSON from this report: " *
        "'In Arba Minch Town during Epi Week 3 of 2023, 518 confirmed malaria " *
        "cases were recorded, including 371 Plasmodium falciparum and 147 " *
        "Plasmodium vivax infections.'"
    )
    prompt_code = (
        "Write a concise R function `sir_rhs(t, state, parms)` compatible with " *
        "`deSolve::ode` for the deterministic SIR model dS = -beta*S*I/N, " *
        "dI = beta*S*I/N - gamma*I, dR = gamma*I. Return code only."
    )

    server_up = ollama_server_available()
    df = DataFrame(
        model = String[],
        params_billions = Float64[],
        gguf_size_mb = Float64[],
        prefill_tok_per_sec = Float64[],
        decode_tok_per_sec = Float64[],
        json_wall_sec = Float64[],
        code_wall_sec = Float64[],
        json_exact_match = Bool[],
        r_ode_structure_ok = Bool[],
    )

    for (model_tag, params_b, fallback_mb) in models
        if server_up
            try
                ollama_chat(
                    model_tag,
                    "Reply with the single word OK.";
                    num_predict = 8,
                    use_cache = true,
                    cache_namespace = "L02-warmup",
                )
            catch
            end
        end

        res_json = ollama_chat(
            model_tag,
            prompt_json;
            json_schema = epi_schema,
            num_predict = 128,
            use_cache = true,
            cache_namespace = "L02-bench-json",
        )
        res_code = ollama_chat(
            model_tag,
            prompt_code;
            num_predict = 220,
            use_cache = true,
            cache_namespace = "L02-bench-code",
        )

        json_exact = false
        try
            parsed = JSON3.read(res_json["content"])
            json_exact = (
                Int(get(parsed, :confirmed_cases, -1)) == 518 &&
                Int(get(parsed, :pf_cases, -1)) == 371 &&
                Int(get(parsed, :pv_cases, -1)) == 147
            )
        catch
            json_exact = false
        end

        code_text = res_code["content"]
        code_valid = occursin("list(", code_text) && occursin("beta", code_text) && occursin("gamma", code_text)

        disk_mb = query_ollama_model_size_mb(model_tag)
        if disk_mb <= 0.0
            disk_mb = fallback_mb
        end

        mean_decode = 0.5 * (Float64(res_json["decode_tok_per_sec"]) + Float64(res_code["decode_tok_per_sec"]))
        mean_prefill = 0.5 * (Float64(res_json["prefill_tok_per_sec"]) + Float64(res_code["prefill_tok_per_sec"]))

        push!(df, (
            model_tag,
            params_b,
            disk_mb,
            round(mean_prefill; digits = 2),
            round(mean_decode; digits = 2),
            Float64(res_json["wall_seconds"]),
            Float64(res_code["wall_seconds"]),
            json_exact,
            code_valid,
        ))
    end

    out_path = joinpath(output_dir, "L02-cpu-benchmarks.csv")
    CSV.write(out_path, df)
    println("Wrote $(out_path)")
end

function main()
    output_dir = joinpath(REPO_ROOT, "OUTPUT")
    mkpath(output_dir)
    run_quantisation_experiment(output_dir)
    run_memory_budget_table(output_dir)
    run_low_rank_perturbation_demo(output_dir)
    run_live_cpu_benchmarks(output_dir)
end

main()
