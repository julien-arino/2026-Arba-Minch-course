"""
Lecture 1 companion script in Python: universal approximation on a compact
interval vs mechanistic ODE extrapolation, two-layer tanh MLP gradient descent
and Boltzmann-Gibbs temperature distributions.

Run from the repository root:
    python3 CODE/L01-mlp-piecewise-demo.py
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "OUTPUT"

_spec = importlib.util.spec_from_file_location(
    "functions_and_definitions", REPO_ROOT / "CODE" / "functions-and-definitions.py"
)
assert _spec is not None and _spec.loader is not None
defs = importlib.util.module_from_spec(_spec)
sys.modules["functions_and_definitions"] = defs
_spec.loader.exec_module(defs)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    p = defs.get_base_p()

    sir_traj = defs.simulate_sir(p)
    time_arr = sir_traj["time"]
    train_mask = time_arr <= float(p["t_train_max"])

    train_t = time_arr[train_mask]
    train_I = sir_traj["I"][train_mask]

    hinge_widths = p["hinge_widths"]
    net_coarse = defs.fit_relu_hinge_net(train_t, train_I, n_units=int(hinge_widths[0]))
    net_fine = defs.fit_relu_hinge_net(train_t, train_I, n_units=int(hinge_widths[1]))

    pred_4 = defs.eval_relu_hinge_net(net_coarse, time_arr)
    pred_18 = defs.eval_relu_hinge_net(net_fine, time_arr)

    fit_path = OUTPUT_DIR / "L01-piecewise-sir-fit.csv"
    with fit_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time", "S", "I", "R", "in_compact_train", "pred_hinge_4", "pred_hinge_18"])
        for i in range(time_arr.size):
            writer.writerow([
                round(float(time_arr[i]), 6),
                round(float(sir_traj["S"][i]), 6),
                round(float(sir_traj["I"][i]), 6),
                round(float(sir_traj["R"][i]), 6),
                bool(train_mask[i]),
                round(float(pred_4[i]), 6),
                round(float(pred_18[i]), 6),
            ])

    gd_fit = defs.train_two_layer_mlp_gd(
        x_train=train_t,
        y_train=train_I,
        hidden_width=int(p["mlp_hidden_width"]),
        step_size=float(p["gd_step_size"]),
        n_steps=int(p["gd_steps"]),
    )

    gd_path = OUTPUT_DIR / "L01-gd-loss-trace.csv"
    with gd_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["iteration", "empirical_risk"])
        for step, loss_val in enumerate(gd_fit["loss_history"], start=1):
            writer.writerow([step, float(loss_val)])

    candidate_labels = ["I(t)", "S(t)", "R_0", "beta", "noise"]
    z_scores = np.array([2.6, 1.7, 1.1, 0.2, -1.0], dtype=np.float64)

    boltzmann_path = OUTPUT_DIR / "L01-boltzmann-simplex.csv"
    with boltzmann_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["temperature", "entropy_nats", "symbol", "score", "probability"])
        for temp in p["temperatures"]:
            probs = defs.boltzmann_gibbs(z_scores, temperature=float(temp))
            ent = defs.shannon_entropy(probs)
            for lbl, z_val, prob_val in zip(candidate_labels, z_scores, probs):
                writer.writerow([float(temp), float(ent), lbl, float(z_val), float(prob_val)])

    print("Saved Lecture 1 numerical outputs in OUTPUT/.")


if __name__ == "__main__":
    main()
