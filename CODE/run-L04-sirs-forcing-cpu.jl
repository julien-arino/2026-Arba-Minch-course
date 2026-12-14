# Lecture 4 (Case Study 5) in Julia: identifying an unknown multivariate
# transmission rate beta(z(t)) inside a non-autonomous SIRS ODE on CPU for
# Gamo Zone / Arba Minch malaria.
#
# Run from the repository root:
#   julia CODE/run-L04-sirs-forcing-cpu.jl

using CSV
using DataFrames
using Random
using Statistics

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

const _BASE_P = get_base_p()
const N_POP = Float64(_BASE_P.N_arba_minch)
const MU_HUMAN = 1.0 / (67.6 * 365.0)
const GAMMA_REC = Float64(_BASE_P.gamma_malaria)
const OMEGA_WANE = 1.0 / 160.0
const REPORTING_RHO = 0.14
const BETA_MAX = 0.16

function build_daily_covariates(half_days::Vector{Float64})
    t = half_days
    w = 2.0 * pi .* (t ./ 365.0)

    belg_base = 4.0 .* exp.(-0.5 .* (sin.(0.5 .* (w .- 2.0 * pi * 130.0 / 365.0)) ./ 0.23) .^ 2)
    kiremt_base = 5.8 .* exp.(-0.5 .* (sin.(0.5 .* (w .- 2.0 * pi * 295.0 / 365.0)) ./ 0.26) .^ 2)

    rain_anom = (
        5.4 .* exp.(-0.5 .* ((t .- 265.0) ./ 18.0) .^ 2) .+
        5.8 .* exp.(-0.5 .* ((t .- 495.0) ./ 18.0) .^ 2) .+
        1.2 .* exp.(-0.5 .* ((t .- 855.0) ./ 24.0) .^ 2) .+
        5.8 .* exp.(-0.5 .* ((t .- 1015.0) ./ 28.0) .^ 2)
    )
    subseasonal_rain = 0.85 .* sin.(2.0 * pi .* t ./ 43.0 .+ 0.5) .+ 0.65 .* cos.(2.0 * pi .* t ./ 29.0)
    rain = clamp.(0.9 .+ belg_base .+ kiremt_base .+ rain_anom .+ subseasonal_rain, 0.2, 13.5)

    temp = (
        27.4 .+
        1.7 .* cos.(w .- 2.0 * pi * 45.0 / 365.0) .-
        0.22 .* rain .+
        0.9 .* sin.(2.0 * pi .* t ./ 53.0) .+
        1.8 .* exp.(-0.5 .* ((t .- 310.0) ./ 26.0) .^ 2) .+
        1.8 .* exp.(-0.5 .* ((t .- 670.0) ./ 26.0) .^ 2) .+
        1.1 .* exp.(-0.5 .* ((t .- 855.0) ./ 25.0) .^ 2)
    )

    humidity = clamp.(50.0 .+ 2.7 .* rain .- 0.8 .* (temp .- 26.0) .+ 4.5 .* sin.(2.0 * pi .* t ./ 37.0), 36.0, 88.0)
    lake_idx = clamp.(0.52 .* sin.(w .- 2.0 * pi * 320.0 / 365.0) .+ 0.38 .* cos.(2.0 * pi .* t ./ 145.0), -1.0, 1.0)

    pulse(t_arr, t_start, amp) = [dt >= 0.0 ? amp * exp(-dt / 80.0) * (1.0 - exp(-dt / 6.0)) : 0.0 for dt in (t_arr .- t_start)]
    irs_cov = clamp.(0.10 .+ pulse(t, 240.0, 0.65) .+ pulse(t, 485.0, 0.65) .+ pulse(t, 955.0, 0.68), 0.0, 0.90)

    raw_mat = vcat(rain', temp', humidity', lake_idx', irs_cov')
    train_mask = t .<= 728.0
    sub_tr = raw_mat[:, train_mask]
    mu_tr = mean(sub_tr; dims = 2)
    sd_tr = sqrt.(mean((sub_tr .- mu_tr) .^ 2; dims = 2)) .+ 1e-8
    z_std = (raw_mat .- mu_tr) ./ sd_tr

    raw_dict = (rain_mm = rain, temp_c = temp, humidity_pct = humidity, lake_idx = lake_idx, irs_cov = irs_cov)
    return z_std, raw_dict
end

function ground_truth_beta(raw)
    rain_suit = exp.(-0.5 .* ((raw.rain_mm .- 6.4) ./ 1.95) .^ 2)
    temp_suit = exp.(-0.5 .* ((raw.temp_c .- 27.5) ./ 1.85) .^ 2)
    hum_boost = 1.0 ./ (1.0 .+ exp.(-(raw.humidity_pct .- 58.0) ./ 6.0))
    seepage = 0.011 .* (1.0 .+ 0.50 .* tanh.(raw.lake_idx))
    raw_rate = (0.040 .+ seepage .+ 0.055 .* rain_suit .* temp_suit .* (0.50 .+ 0.50 .* hum_boost)) .* (1.0 .- 0.52 .* raw.irs_cov)
    return clamp.(raw_rate, 0.018, BETA_MAX - 0.005)
end

function eval_calendar_fourier_beta(t_arr::Vector{Float64}, c::Vector{Float64})
    w = 2.0 * pi .* (t_arr ./ 365.0)
    lin = clamp.(c[1] .+ c[2] .* cos.(w) .+ c[3] .* sin.(w) .+ c[4] .* cos.(2.0 .* w) .+ c[5] .* sin.(2.0 .* w), -30.0, 30.0)
    return BETA_MAX ./ (1.0 .+ exp.(-lin))
end

function eval_linear_cov_beta(z_std::Matrix{Float64}, param::Vector{Float64})
    lin = clamp.(vec(param[1:5]' * z_std) .+ param[6], -30.0, 30.0)
    return BETA_MAX ./ (1.0 .+ exp.(-lin))
end

function eval_twolayer_cov_beta(z_std::Matrix{Float64}, theta::Vector{Float64}; hidden_width::Int = 6)
    p_in = size(z_std, 1)
    n_w1 = hidden_width * p_in
    W1 = reshape(theta[1:n_w1], hidden_width, p_in)
    b1 = theta[(n_w1 + 1):(n_w1 + hidden_width)]
    w2 = theta[(n_w1 + hidden_width + 1):(n_w1 + 2 * hidden_width)]
    b2 = theta[n_w1 + 2 * hidden_width + 1]

    a1 = tanh.(W1 * z_std .+ b1)
    z2 = clamp.(vec(w2' * a1) .+ b2, -30.0, 30.0)
    return BETA_MAX ./ (1.0 .+ exp.(-z2))
end

function integrate_sirs_rk4_fast(beta_half::Vector{Float64}, n_weeks::Int)
    total_days = 7 * n_weeks
    s_v = 0.58 * N_POP
    i_v = 0.016 * N_POP
    r_v = N_POP - s_v - i_v
    c_v = 0.0

    mu = MU_HUMAN
    gam = GAMMA_REC
    om = OMEGA_WANE
    n_pop = N_POP
    inv_n = 1.0 / n_pop
    gam_mu = gam + mu
    om_mu = om + mu

    weekly_rep = Vector{Float64}(undef, n_weeks)
    daily_rec = Matrix{Float64}(undef, total_days + 1, 4)
    daily_rec[1, :] .= (s_v, i_v, r_v, beta_half[1])

    prev_c = 0.0
    @inbounds for day in 1:total_days
        h = 2 * (day - 1) + 1
        b0 = beta_half[h]
        bm = beta_half[h + 1]
        b1 = beta_half[h + 2]

        inf1 = b0 * s_v * i_v * inv_n
        ks1 = mu * (n_pop - s_v) - inf1 + om * r_v
        ki1 = inf1 - gam_mu * i_v
        kr1 = gam * i_v - om_mu * r_v

        s2 = s_v + 0.5 * ks1
        i2 = i_v + 0.5 * ki1
        r2 = r_v + 0.5 * kr1
        inf2 = bm * s2 * i2 * inv_n
        ks2 = mu * (n_pop - s2) - inf2 + om * r2
        ki2 = inf2 - gam_mu * i2
        kr2 = gam * i2 - om_mu * r2

        s3 = s_v + 0.5 * ks2
        i3 = i_v + 0.5 * ki2
        r3 = r_v + 0.5 * kr2
        inf3 = bm * s3 * i3 * inv_n
        ks3 = mu * (n_pop - s3) - inf3 + om * r3
        ki3 = inf3 - gam_mu * i3
        kr3 = gam * i3 - om_mu * r3

        s4 = s_v + ks3
        i4 = i_v + ki3
        r4 = r_v + kr3
        inf4 = b1 * s4 * i4 * inv_n
        ks4 = mu * (n_pop - s4) - inf4 + om * r4
        ki4 = inf4 - gam_mu * i4
        kr4 = gam * i4 - om_mu * r4

        s_v += (ks1 + 2.0 * ks2 + 2.0 * ks3 + ks4) / 6.0
        i_v += (ki1 + 2.0 * ki2 + 2.0 * ki3 + ki4) / 6.0
        r_v += (kr1 + 2.0 * kr2 + 2.0 * kr3 + kr4) / 6.0
        c_v += (inf1 + 2.0 * inf2 + 2.0 * inf3 + inf4) / 6.0

        daily_rec[day + 1, 1] = s_v
        daily_rec[day + 1, 2] = i_v
        daily_rec[day + 1, 3] = r_v
        daily_rec[day + 1, 4] = b1
        if day % 7 == 0
            weekly_rep[div(day, 7)] = REPORTING_RHO * (c_v - prev_c)
            prev_c = c_v
        end
    end
    return weekly_rep, daily_rec
end

function fit_blackbox_cov_mlp(z_week_tr::Matrix{Float64}, y_train::Vector{Float64}, z_week_all::Matrix{Float64})
    rng = MersenneTwister(2026)
    p_in = size(z_week_tr, 1)
    m_hidden = 7
    y_scale = maximum(y_train)
    n_w1 = m_hidden * p_in
    theta0 = 0.35 .* randn(rng, n_w1 + 2 * m_hidden + 1)

    function eval_net(th, z_mat)
        W1 = reshape(th[1:n_w1], m_hidden, p_in)
        b1 = th[(n_w1 + 1):(n_w1 + m_hidden)]
        w2 = th[(n_w1 + m_hidden + 1):(n_w1 + 2 * m_hidden)]
        b2 = th[n_w1 + 2 * m_hidden + 1]
        return y_scale .* (vec(w2' * tanh.(W1 * z_mat .+ b1)) .+ b2)
    end

    fit = levenberg_marquardt_fit(theta0; max_iter = 120) do th
        vcat((eval_net(th, z_week_tr) .- y_train) ./ y_scale, 0.015 .* th)
    end
    return eval_net(fit.par, z_week_all), length(theta0)
end

function main()
    data_dir = joinpath(REPO_ROOT, "DATA")
    out_dir = joinpath(REPO_ROOT, "OUTPUT")
    mkpath(data_dir)
    mkpath(out_dir)

    rng = MersenneTwister(2026)
    n_weeks = 156
    n_train = 104
    total_days = 7 * n_weeks

    half_grid_all = collect(0.0:0.5:Float64(total_days))
    n_half_train = 2 * (7 * n_train) + 1
    half_grid_tr = half_grid_all[1:n_half_train]

    z_std_all, raw_all = build_daily_covariates(half_grid_all)
    z_std_tr = z_std_all[:, 1:n_half_train]

    beta_true_half = ground_truth_beta(raw_all)
    true_weekly, _ = integrate_sirs_rk4_fast(beta_true_half, n_weeks)
    obs_cases = Float64[sample_poisson(rng, max(1.0, lam)) for lam in true_weekly]
    y_train = obs_cases[1:n_train]

    data_df = DataFrame(
        week = collect(1:n_weeks),
        day_end = [7 * wk for wk in 1:n_weeks],
        in_train_split = [wk <= n_train for wk in 1:n_weeks],
        observed_cases = round.(Int, obs_cases),
        noiseless_incidence = round.(true_weekly; digits = 2),
        lagged_rain_mm = [round(raw_all.rain_mm[2 * 7 * wk + 1]; digits = 2) for wk in 1:n_weeks],
        temp_c = [round(raw_all.temp_c[2 * 7 * wk + 1]; digits = 2) for wk in 1:n_weeks],
        humidity_pct = [round(raw_all.humidity_pct[2 * 7 * wk + 1]; digits = 1) for wk in 1:n_weeks],
        lake_index = [round(raw_all.lake_idx[2 * 7 * wk + 1]; digits = 3) for wk in 1:n_weeks],
        irs_coverage = [round(raw_all.irs_cov[2 * 7 * wk + 1]; digits = 3) for wk in 1:n_weeks],
    )
    CSV.write(joinpath(data_dir, "gamo-seasonal-malaria-weekly.csv"), data_df)

    t0 = time()
    res_cal = levenberg_marquardt_fit(Float64[-0.3, 0.2, 0.2, 0.1, 0.1]; max_iter = 100) do c
        integrate_sirs_rk4_fast(eval_calendar_fourier_beta(half_grid_tr, c), n_train)[1] .- y_train
    end
    cal_sec = time() - t0
    beta_cal_half = eval_calendar_fourier_beta(half_grid_all, res_cal.par)
    pred_cal, _ = integrate_sirs_rk4_fast(beta_cal_half, n_weeks)

    t0 = time()
    res_lin = levenberg_marquardt_fit(Float64[0.1, 0.1, 0.1, 0.0, -0.3, -0.3]; max_iter = 100) do prm
        integrate_sirs_rk4_fast(eval_linear_cov_beta(z_std_tr, prm), n_train)[1] .- y_train
    end
    lin_sec = time() - t0
    beta_lin_half = eval_linear_cov_beta(z_std_all, res_lin.par)
    pred_lin, _ = integrate_sirs_rk4_fast(beta_lin_half, n_weeks)

    t0 = time()
    wk_idx_all = [2 * 7 * wk + 1 for wk in 1:n_weeks]
    t_norm = 2.0 .* (Float64.(1:n_weeks) ./ n_train) .- 1.0
    z_wk_all = vcat(z_std_all[:, wk_idx_all], t_norm')
    pred_mlp, mlp_params = fit_blackbox_cov_mlp(z_wk_all[:, 1:n_train], y_train, z_wk_all)
    mlp_sec = time() - t0

    y_scale_tr = sqrt(mean((y_train .- mean(y_train)) .^ 2))
    t0 = time()
    best_res = nothing
    for seed_try in (2026, 2027, 2028, 2029, 2030)
        rng_i = MersenneTwister(seed_try)
        th0 = 0.25 .* randn(rng_i, 43)
        th0[end] = -0.3
        cand = levenberg_marquardt_fit(th0; max_iter = 250) do th
            vcat(
                (integrate_sirs_rk4_fast(eval_twolayer_cov_beta(z_std_tr, th), n_train)[1] .- y_train) ./ y_scale_tr,
                0.045 .* th,
            )
        end
        if best_res === nothing || cand.cost < best_res.cost
            best_res = cand
        end
    end
    ode_nn_sec = time() - t0
    beta_nn_half = eval_twolayer_cov_beta(z_std_all, best_res.par)
    pred_nn, daily_nn = integrate_sirs_rk4_fast(beta_nn_half, n_weeks)

    pop_err = maximum(abs.(daily_nn[:, 1] .+ daily_nn[:, 2] .+ daily_nn[:, 3] .- N_POP))
    @assert pop_err < 1e-5 && minimum(daily_nn[:, 1:3]) > 0.0

    pred_df = DataFrame(
        week = collect(1:n_weeks),
        day_end = [7 * wk for wk in 1:n_weeks],
        regime = [wk <= n_train ? "Training (Years 1-2)" : "Out-of-sample anomaly (Year 3)" for wk in 1:n_weeks],
        observed_cases = round.(Int, obs_cases),
        true_incidence = round.(true_weekly; digits = 2),
        calendar_sirs_pred = round.(pred_cal; digits = 2),
        linear_cov_sirs_pred = round.(pred_lin; digits = 2),
        blackbox_mlp_pred = round.(pred_mlp; digits = 2),
        multivar_sirs_pred = round.(pred_nn; digits = 2),
    )
    CSV.write(joinpath(out_dir, "L04-forcing-weekly-predictions.csv"), pred_df)

    beta_df = DataFrame(
        week = collect(1:n_weeks),
        day_end = [7 * wk for wk in 1:n_weeks],
        true_beta = [round(mean(beta_true_half[(2 * 7 * (wk - 1) + 1):(2 * 7 * wk + 1)]); digits = 5) for wk in 1:n_weeks],
        identified_multivar_beta = [round(mean(beta_nn_half[(2 * 7 * (wk - 1) + 1):(2 * 7 * wk + 1)]); digits = 5) for wk in 1:n_weeks],
        calendar_fourier_beta = [round(mean(beta_cal_half[(2 * 7 * (wk - 1) + 1):(2 * 7 * wk + 1)]); digits = 5) for wk in 1:n_weeks],
        linear_cov_beta = [round(mean(beta_lin_half[(2 * 7 * (wk - 1) + 1):(2 * 7 * wk + 1)]); digits = 5) for wk in 1:n_weeks],
    )
    CSV.write(joinpath(out_dir, "L04-forcing-recovered-beta.csv"), beta_df)

    rmse(a, b) = sqrt(mean((a .- b) .^ 2))
    metrics_df = DataFrame(
        model = [
            "Calendar Fourier SIRS (t mod 365)",
            "Single-layer affine SIRS on z(t)",
            "Black-box network f_theta(z, t)",
            "Two-layer ansatz SIRS on z(t)",
        ],
        neural_params = [5, 6, mlp_params, 43],
        cpu_train_sec = round.([cal_sec, lin_sec, mlp_sec, ode_nn_sec]; digits = 2),
        train_rmse_cases = round.([
            rmse(pred_cal[1:n_train], true_weekly[1:n_train]),
            rmse(pred_lin[1:n_train], true_weekly[1:n_train]),
            rmse(pred_mlp[1:n_train], true_weekly[1:n_train]),
            rmse(pred_nn[1:n_train], true_weekly[1:n_train]),
        ]; digits = 1),
        forecast_rmse_cases = round.([
            rmse(pred_cal[(n_train + 1):end], true_weekly[(n_train + 1):end]),
            rmse(pred_lin[(n_train + 1):end], true_weekly[(n_train + 1):end]),
            rmse(pred_mlp[(n_train + 1):end], true_weekly[(n_train + 1):end]),
            rmse(pred_nn[(n_train + 1):end], true_weekly[(n_train + 1):end]),
        ]; digits = 1),
        conserves_population = [true, true, false, true],
    )
    CSV.write(joinpath(out_dir, "L04-forcing-metrics.csv"), metrics_df)
    println(metrics_df)
end

main()
