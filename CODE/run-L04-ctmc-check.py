"""
Lecture 4 (Case Study 4, Part A) in Python: exact Doob-Gillespie CTMC ensemble
vs deterministic SIR ODE on a daily grid using shared definitions.

Run from the repository root:
    python3 CODE/run-L04-ctmc-check.py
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


def sir_ode_with_cum(u: np.ndarray, p: dict, _t: float) -> np.ndarray:
    S, I, R, _C = u
    N = S + I + R
    inf_flow = float(p["beta_sir"]) * S * I / N
    rec_flow = float(p["gamma_sir"]) * I
    return np.array([-inf_flow, inf_flow - rec_flow, rec_flow, inf_flow], dtype=np.float64)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    p = defs.get_base_p()
    N_int = round(float(p["N_cluster"]))
    I0_int = round(float(p["I0_cluster"]))
    t_end = float(p["t_end_cluster"])

    u0 = np.array([float(N_int - I0_int), float(I0_int), 0.0, float(I0_int)], dtype=np.float64)
    _times, traj = defs.rk4_integrate(sir_ode_with_cum, u0, (0.0, t_end), 0.05, p)
    days = np.arange(0.0, t_end + 1e-12, 1.0, dtype=np.float64)
    day_indices = np.round(days / 0.05).astype(int)
    ode_I = traj[day_indices, 1]
    ode_C = traj[day_indices, 3]

    n_sims = 250
    n_days = days.size
    I_mat = np.zeros((n_days, n_sims), dtype=np.float64)
    for m in range(n_sims):
        rng = np.random.default_rng(2026001 + m)
        sim = defs.gillespie_sir_single(
            N_int, I0_int, float(p["beta_sir"]), float(p["gamma_sir"]), t_end, rng
        )
        I_mat[:, m] = sim["I"]

    out_path = OUTPUT_DIR / "L04-ctmc-vs-ode.csv"
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "day", "ode_prevalence_I", "ode_cum_infections",
            "ctmc_mean_I", "ctmc_q10_I", "ctmc_q90_I",
            "ctmc_sample1_I", "ctmc_sample2_I", "ctmc_sample3_I",
        ])
        mean_I = np.mean(I_mat, axis=1)
        q10_I = np.quantile(I_mat, 0.10, axis=1)
        q90_I = np.quantile(I_mat, 0.90, axis=1)
        for d in range(n_days):
            w.writerow([
                float(days[d]),
                round(float(ode_I[d]), 3),
                round(float(ode_C[d]), 3),
                round(float(mean_I[d]), 3),
                round(float(q10_I[d]), 3),
                round(float(q90_I[d]), 3),
                float(I_mat[d, 0]),
                float(I_mat[d, 1]),
                float(I_mat[d, 2]),
            ])
    print(f"Wrote {out_path} across {n_sims} exact CTMC realisations.")


if __name__ == "__main__":
    main()
