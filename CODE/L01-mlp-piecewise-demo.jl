# Lecture 1 companion script in Julia: universal approximation on a compact
# interval vs mechanistic ODE extrapolation, two-layer tanh MLP gradient descent
# and Boltzmann-Gibbs temperature distributions.
#
# Run from the repository root:
#   julia CODE/L01-mlp-piecewise-demo.jl

using CSV
using DataFrames

include(joinpath(@__DIR__, "functions-and-definitions.jl"))

function main()
    output_dir = joinpath(REPO_ROOT, "OUTPUT")
    mkpath(output_dir)
    p = get_base_p()

    sir_traj = simulate_sir(p)
    train_mask = sir_traj.time .<= p.t_train_max
    train_t = sir_traj.time[train_mask]
    train_I = sir_traj.I[train_mask]

    net_coarse = fit_relu_hinge_net(train_t, train_I, p.hinge_widths[1])
    net_fine = fit_relu_hinge_net(train_t, train_I, p.hinge_widths[2])

    fit_df = DataFrame(
        time = sir_traj.time,
        S = sir_traj.S,
        I = sir_traj.I,
        R = sir_traj.R,
        in_compact_train = train_mask,
        pred_hinge_4 = eval_relu_hinge_net(net_coarse, sir_traj.time),
        pred_hinge_18 = eval_relu_hinge_net(net_fine, sir_traj.time),
    )
    CSV.write(joinpath(output_dir, "L01-piecewise-sir-fit.csv"), fit_df)

    gd_fit = train_two_layer_mlp_gd(
        train_t,
        train_I;
        hidden_width = p.mlp_hidden_width,
        step_size = p.gd_step_size,
        n_steps = p.gd_steps,
    )
    gd_df = DataFrame(
        iteration = collect(1:length(gd_fit.loss_history)),
        empirical_risk = gd_fit.loss_history,
    )
    CSV.write(joinpath(output_dir, "L01-gd-loss-trace.csv"), gd_df)

    candidate_labels = ["I(t)", "S(t)", "R_0", "beta", "noise"]
    z_scores = [2.6, 1.7, 1.1, 0.2, -1.0]

    boltzmann_df = DataFrame(
        temperature = Float64[],
        entropy_nats = Float64[],
        symbol = String[],
        score = Float64[],
        probability = Float64[],
    )
    for temp in p.temperatures
        probs = boltzmann_gibbs(z_scores; temperature = temp)
        ent = shannon_entropy(probs)
        for (lbl, sc, pr) in zip(candidate_labels, z_scores, probs)
            push!(boltzmann_df, (temp, ent, lbl, sc, pr))
        end
    end
    CSV.write(joinpath(output_dir, "L01-boltzmann-simplex.csv"), boltzmann_df)

    println("Saved Lecture 1 numerical outputs in OUTPUT/.")
end

main()
