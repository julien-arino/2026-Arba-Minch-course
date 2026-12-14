"""
Lecture 4 (Case Study 4, Part B) in Python: synthetic-data parameter recovery
audit exposing the calibration bug of fitting point prevalence I(t_w) to weekly
new case counts instead of integrated weekly incidence Delta C_w.

Run from the repository root:
    python3 CODE/L04-incidence-fitting-audit.py
"""

from __future__ import annotations

import csv
import importlib.util
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize


REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "OUTPUT"

_spec = importlib.util.spec_from_file_location(
    "functions_and_definitions", REPO_ROOT / "CODE" / "functions-and-definitions.py"
)
assert _spec is not None and _spec.loader is not None
defs = importlib.util.module_from_spec(_spec)
sys.modules["functions_and_definitions"] = defs
_spec.loader.exec_module(defs)


def sir_accumulator_rhs(t: float, state: np.ndarray, beta: float, gamma: float, N: float) -> np.ndarray:
    S, I, _R, _C = state
    inf_flow = beta * S * I / N
    rec_flow = gamma * I
    return np.array([-inf_flow, inf_flow - rec_flow, rec_flow, inf_flow], dtype=np.float64)


def solve_sir_weekly(
    beta: float, gamma: float, N: float, I0: float, week_days: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    times = np.concatenate(([0.0], week_days.astype(np.float64)))
    init = np.array([N - I0, I0, 0.0, I0], dtype=np.float64)
    sol = solve_ivp(
        fun=lambda t, y: sir_accumulator_rhs(t, y, beta, gamma, N),
        t_span=(0.0, float(week_days[-1])),
        y0=init,
        t_eval=times,
        method="LSODA",
        rtol=1e-8,
        atol=1e-10,
    )
    prevalence_I = sol.y[1, 1:]
    weekly_incidence = np.diff(sol.y[3, :])
    return prevalence_I, weekly_incidence


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    p_base = defs.get_base_p()
    N_pop = float(p_base["N"])
    I0_pop = 20.0
    beta_true = 0.45
    gamma_true = 0.25
    R0_true = beta_true / gamma_true
    week_days = np.arange(7.0, 85.0, 7.0, dtype=np.float64)

    rng = np.random.default_rng(2026)
    true_prev, true_inc = solve_sir_weekly(beta_true, gamma_true, N_pop, I0_pop, week_days)
    observed = rng.poisson(lam=np.maximum(0.1, true_inc)).astype(np.float64)

    def loss_naive_prevalence(log_par: np.ndarray) -> float:
        b, g = float(math.exp(log_par[0])), float(math.exp(log_par[1]))
        prev_sim, _ = solve_sir_weekly(b, g, N_pop, I0_pop, week_days)
        return float(np.sum((prev_sim - observed) ** 2))

    fit_naive = minimize(
        loss_naive_prevalence,
        x0=np.log([0.35, 0.20]),
        method="Nelder-Mead",
        options={"maxiter": 1500},
    )
    beta_naive, gamma_naive = float(math.exp(fit_naive.x[0])), float(math.exp(fit_naive.x[1]))

    def loss_correct_incidence(log_par: np.ndarray) -> float:
        b, g = float(math.exp(log_par[0])), float(math.exp(log_par[1]))
        _, inc_sim = solve_sir_weekly(b, g, N_pop, I0_pop, week_days)
        mu_w = np.maximum(1e-8, inc_sim)
        return float(np.sum(mu_w - observed * np.log(mu_w)))

    fit_correct = minimize(
        loss_correct_incidence,
        x0=np.log([0.35, 0.20]),
        method="Nelder-Mead",
        options={"maxiter": 1500},
    )
    beta_correct, gamma_correct = float(math.exp(fit_correct.x[0])), float(math.exp(fit_correct.x[1]))

    naive_prev, naive_inc = solve_sir_weekly(beta_naive, gamma_naive, N_pop, I0_pop, week_days)
    _, correct_inc = solve_sir_weekly(beta_correct, gamma_correct, N_pop, I0_pop, week_days)

    traj_path = OUTPUT_DIR / "L04-incidence-vs-prevalence-fit.csv"
    with traj_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "week", "day", "observed_weekly_cases", "true_weekly_incidence",
            "true_point_prevalence", "naive_fitted_prevalence",
            "naive_implied_incidence", "correct_fitted_incidence",
        ])
        for i, d_val in enumerate(week_days):
            w.writerow([
                i + 1,
                int(d_val),
                int(observed[i]),
                round(float(true_inc[i]), 2),
                round(float(true_prev[i]), 2),
                round(float(naive_prev[i]), 2),
                round(float(naive_inc[i]), 2),
                round(float(correct_inc[i]), 2),
            ])

    summary_rows: list[Dict[str, object]] = [
        {
            "estimator": "Ground truth",
            "beta_per_day": round(beta_true, 4),
            "gamma_per_day": round(gamma_true, 4),
            "infectious_days": round(1.0 / gamma_true, 2),
            "R0_estimate": round(R0_true, 3),
        },
        {
            "estimator": "Naive LLM fit (prevalence I(t_w) matched to weekly cases)",
            "beta_per_day": round(beta_naive, 4),
            "gamma_per_day": round(gamma_naive, 4),
            "infectious_days": round(1.0 / gamma_naive, 2),
            "R0_estimate": round(beta_naive / gamma_naive, 3),
        },
        {
            "estimator": "Correct accumulator fit (Delta C_w matched via Poisson likelihood)",
            "beta_per_day": round(beta_correct, 4),
            "gamma_per_day": round(gamma_correct, 4),
            "infectious_days": round(1.0 / gamma_correct, 2),
            "R0_estimate": round(beta_correct / gamma_correct, 3),
        },
    ]

    summary_path = OUTPUT_DIR / "L04-parameter-recovery-summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        dw = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        dw.writeheader()
        dw.writerows(summary_rows)

    for row in summary_rows:
        print(row)


if __name__ == "__main__":
    main()
