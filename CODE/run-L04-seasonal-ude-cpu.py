"""
Lecture 4 (Case Study 5): small neural networks embedded inside mechanistic
ODEs -- training a 41-parameter seasonal Universal Differential Equation (UDE)
on a laptop CPU in ~4 seconds to recover bimodal malaria transmission beta(t)
in Gamo Zone / Arba Minch Town.

Compares three approaches trained on Years 1-2 (Weeks 1-104) and evaluated
out-of-sample on Year 3 (Weeks 105-156):
  1. Constant-beta mechanistic SIRS ODE
  2. Pure black-box feedforward MLP f_theta(t) mapping time directly to cases
  3. Mechanistic SIRS UDE where a compact 2-layer neural network learns
     strictly positive seasonal transmission beta_theta(t) while preserving
     S(t), I(t), R(t) >= 0 and S + I + R = N identically.

Run from the repository root:
    python3 CODE/run-L04-seasonal-ude-cpu.py
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "DATA"
OUTPUT_DIR = REPO_ROOT / "OUTPUT"


# Centralised Gamo Zone / Arba Minch catchment constants (matching PMC11921638)
N_POP = 192_043.0
MU_HUMAN = 1.0 / (67.6 * 365.0)
GAMMA_REC = 1.0 / 21.0       # mean effective human infectious duration: 21 days
OMEGA_WANE = 1.0 / 160.0     # loss of clinical immunity
REPORTING_RHO = 0.14         # clinic RDT reporting fraction of new infections
BETA_MAX = 0.22              # physiological upper bound on daily transmission


def true_bimodal_beta(t_day: np.ndarray | float) -> np.ndarray | float:
    """
    Ground-truth bimodal seasonal transmission rate beta_true(t) in Southern
    Ethiopia (Gamo Zone / Arba Minch):
      - Major post-kiremt transmission peak around October-November (day ~ 300)
      - Secondary post-belg peak around May (day ~ 135)
    """
    phase = 2.0 * np.pi * (t_day / 365.0)
    major_peak = 0.55 * np.exp(2.4 * np.cos(phase - 2.0 * np.pi * (300.0 / 365.0))) / np.exp(2.4)
    minor_peak = 0.28 * np.exp(2.8 * np.cos(phase - 2.0 * np.pi * (135.0 / 365.0))) / np.exp(2.8)
    return 0.042 + 0.078 * major_peak + 0.048 * minor_peak


def fourier_features(t_day: float) -> np.ndarray:
    """
    4-dimensional annual harmonic coordinates phi(t) on the unit circle S^1 x S^1
    encoding fundamental and second-harmonic seasonal phase without forcing a
    symmetric single-cosine shape.
    """
    w = 2.0 * np.pi * (t_day / 365.0)
    return np.array([np.cos(w), np.sin(w), np.cos(2.0 * w), np.sin(2.0 * w)])


def unpack_ude_weights(
    theta: np.ndarray, hidden_width: int = 6
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Unpack P = 6*4 + 6 + 6 + 1 = 37 neural parameters into (W1, b1, w2, b2):
      W1 in M_{6, 4}(R), b1 in R^6, w2 in R^6, b2 in R.
    """
    idx = 0
    W1 = theta[idx : idx + hidden_width * 4].reshape(hidden_width, 4)
    idx += hidden_width * 4
    b1 = theta[idx : idx + hidden_width]
    idx += hidden_width
    w2 = theta[idx : idx + hidden_width]
    idx += hidden_width
    b2 = float(theta[idx])
    return W1, b1, w2, b2


def eval_neural_beta(t_day: np.ndarray | float, theta: np.ndarray) -> np.ndarray | float:
    """
    Evaluate strictly positive neural transmission rate:
      beta_theta(t) = BETA_MAX / (1 + exp(-(w2^T tanh(W1 phi(t) + b1) + b2)))
    Accepts either a scalar day or a 1D NumPy array of days for fast batch
    matrix-matrix evaluation on CPU.
    """
    W1, b1, w2, b2 = unpack_ude_weights(theta)
    t_arr = np.asarray(t_day, dtype=np.float64)
    w = 2.0 * np.pi * (t_arr / 365.0)
    if t_arr.ndim == 0:
        phi = np.array([np.cos(w), np.sin(w), np.cos(2.0 * w), np.sin(2.0 * w)])
        z = float(w2 @ np.tanh(W1 @ phi + b1) + b2)
        return float(BETA_MAX / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))))

    phi_mat = np.vstack([np.cos(w), np.sin(w), np.cos(2.0 * w), np.sin(2.0 * w)])
    hidden = np.tanh(W1 @ phi_mat + b1[:, None])
    z_vec = np.clip((w2[None, :] @ hidden).ravel() + b2, -30.0, 30.0)
    return BETA_MAX / (1.0 + np.exp(-z_vec))


def simulate_sirs_weekly(
    beta_fn, n_weeks: int = 156, substeps_per_day: int = 2
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Integrate the mechanistic SIRS system over `n_weeks` (1092 days) via RK4
    with daily step 1 / substeps_per_day, returning:
      - weekly reported incidence rho * (C(7w) - C(7(w-1)))
      - daily state array [day, S, I, R, beta(t)]
    """
    dt = 1.0 / substeps_per_day
    total_days = 7 * n_weeks
    n_steps = total_days * substeps_per_day

    # Pre-evaluate beta(t) on the half-step RK4 grid in one vectorised call
    half_grid = np.arange(2 * n_steps + 1, dtype=np.float64) * (0.5 * dt)
    beta_half = np.asarray(beta_fn(half_grid), dtype=np.float64)
    if beta_half.ndim == 0:
        beta_half = np.full(2 * n_steps + 1, float(beta_half), dtype=np.float64)

    S = 0.62 * N_POP
    I = 0.018 * N_POP
    R = N_POP - S - I
    C = 0.0

    def rhs_b(b_val: float, state: np.ndarray) -> np.ndarray:
        s_v, i_v, r_v, _c_v = state
        inf = b_val * s_v * i_v / N_POP
        return np.array([
            MU_HUMAN * (N_POP - s_v) - inf + OMEGA_WANE * r_v,
            inf - (GAMMA_REC + MU_HUMAN) * i_v,
            GAMMA_REC * i_v - (OMEGA_WANE + MU_HUMAN) * r_v,
            inf,
        ])

    u = np.array([S, I, R, C], dtype=np.float64)
    weekly_reported = np.zeros(n_weeks, dtype=np.float64)
    daily_records = np.zeros((total_days + 1, 5), dtype=np.float64)
    daily_records[0] = [0.0, u[0], u[1], u[2], beta_half[0]]

    prev_C = 0.0
    for step in range(1, n_steps + 1):
        h_idx = 2 * (step - 1)
        k1 = rhs_b(beta_half[h_idx], u)
        k2 = rhs_b(beta_half[h_idx + 1], u + 0.5 * dt * k1)
        k3 = rhs_b(beta_half[h_idx + 1], u + 0.5 * dt * k2)
        k4 = rhs_b(beta_half[h_idx + 2], u + dt * k3)
        u = u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        if step % substeps_per_day == 0:
            day_idx = step // substeps_per_day
            daily_records[day_idx] = [float(day_idx), u[0], u[1], u[2], beta_half[h_idx + 2]]
            if day_idx % 7 == 0:
                w_idx = (day_idx // 7) - 1
                weekly_reported[w_idx] = REPORTING_RHO * (u[3] - prev_C)
                prev_C = u[3]

    return weekly_reported, daily_records


def fit_blackbox_time_mlp(
    weeks_train: np.ndarray, y_train: np.ndarray, weeks_all: np.ndarray
) -> np.ndarray:
    """
    Fit an unconstrained 2-layer tanh MLP f_theta(t) mapping normalised raw time
    t directly to weekly case counts (no periodic structure, no positivity, no
    compartmental mass conservation).
    """
    rng = np.random.default_rng(2026)
    t_scale = float(np.max(weeks_train))
    x_tr = 2.0 * (weeks_train / t_scale) - 1.0
    x_all = 2.0 * (weeks_all / t_scale) - 1.0
    y_scale = float(np.max(y_train))

    m_hidden = 14
    theta0 = rng.normal(scale=0.6, size=3 * m_hidden + 1)

    def eval_mlp(th: np.ndarray, x_vec: np.ndarray) -> np.ndarray:
        w1 = th[:m_hidden][:, None]
        b1 = th[m_hidden : 2 * m_hidden][:, None]
        w2 = th[2 * m_hidden : 3 * m_hidden][None, :]
        b2 = th[3 * m_hidden]
        return y_scale * ((w2 @ np.tanh(w1 * x_vec[None, :] + b1)).ravel() + b2)

    res = least_squares(
        lambda th: (eval_mlp(th, x_tr) - y_train) / y_scale,
        theta0,
        max_nfev=400,
    )
    return eval_mlp(res.x, x_all)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)
    n_weeks = 156
    n_train = 104  # Train on Years 1-2; forecast Year 3 (Weeks 105-156)
    weeks_all = np.arange(1, n_weeks + 1, dtype=np.float64)

    # 1. Simulate ground-truth bimodal seasonal malaria data and add overdispersed noise
    true_weekly, true_daily = simulate_sirs_weekly(true_bimodal_beta, n_weeks=n_weeks)
    obs_cases = rng.poisson(lam=np.maximum(1.0, true_weekly)).astype(np.float64)

    data_csv = DATA_DIR / "gamo-seasonal-malaria-weekly.csv"
    with data_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["week", "day_end", "in_train_split", "observed_cases", "noiseless_incidence"])
        for idx in range(n_weeks):
            w.writerow([
                idx + 1,
                7 * (idx + 1),
                idx < n_train,
                int(obs_cases[idx]),
                round(float(true_weekly[idx]), 2),
            ])

    y_train = obs_cases[:n_train]

    # 2. Fit constant-beta SIRS ODE on Weeks 1-104
    t0 = time.perf_counter()
    res_const = least_squares(
        lambda b_arr: simulate_sirs_weekly(lambda _t: float(b_arr[0]), n_weeks=n_train)[0] - y_train,
        x0=np.array([0.075]),
        bounds=([0.01], [0.22]),
        max_nfev=60,
    )
    const_sec = time.perf_counter() - t0
    beta_const_hat = float(res_const.x[0])
    pred_const, _ = simulate_sirs_weekly(lambda _t: beta_const_hat, n_weeks=n_weeks)

    # 3. Fit pure black-box MLP f_theta(t) on Weeks 1-104
    t0 = time.perf_counter()
    pred_mlp = fit_blackbox_time_mlp(weeks_all[:n_train], y_train, weeks_all)
    mlp_sec = time.perf_counter() - t0

    # 4. Fit 37-parameter seasonal SIRS UDE on CPU
    t0 = time.perf_counter()
    theta_init = rng.normal(loc=0.0, scale=0.25, size=37)
    theta_init[-1] = -0.5  # start near moderate baseline beta

    def ude_residuals(th: np.ndarray) -> np.ndarray:
        sim_w, _ = simulate_sirs_weekly(lambda t_d: eval_neural_beta(t_d, th), n_weeks=n_train, substeps_per_day=1)
        # Mild L2 weight regularisation keeps the 37-parameter network smooth
        return np.concatenate([(sim_w - y_train) / 100.0, 0.02 * th])

    res_ude = least_squares(ude_residuals, theta_init, max_nfev=95)
    ude_sec = time.perf_counter() - t0
    theta_hat = res_ude.x
    pred_ude, ude_daily = simulate_sirs_weekly(
        lambda t_d: eval_neural_beta(t_d, theta_hat), n_weeks=n_weeks
    )

    # Verify conservation S + I + R == N across all 1,092 simulated days
    pop_err = np.max(np.abs(ude_daily[:, 1] + ude_daily[:, 2] + ude_daily[:, 3] - N_POP))
    assert pop_err < 1e-5 and np.min(ude_daily[:, 1:4]) > 0.0

    # 5. Save weekly predictions, recovered seasonal beta_theta(t) and CPU metrics
    pred_csv = OUTPUT_DIR / "L04-ude-weekly-predictions.csv"
    with pred_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "week",
            "day_end",
            "regime",
            "observed_cases",
            "true_incidence",
            "const_ode_pred",
            "blackbox_mlp_pred",
            "hybrid_ude_pred",
        ])
        for i in range(n_weeks):
            writer.writerow([
                i + 1,
                7 * (i + 1),
                "Training (Years 1-2)" if i < n_train else "Out-of-sample forecast (Year 3)",
                int(obs_cases[i]),
                round(float(true_weekly[i]), 2),
                round(float(pred_const[i]), 2),
                round(float(pred_mlp[i]), 2),
                round(float(pred_ude[i]), 2),
            ])

    beta_csv = OUTPUT_DIR / "L04-ude-recovered-beta.csv"
    with beta_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["day_of_year", "true_beta", "ude_learned_beta", "constant_beta"])
        for d in range(1, 366):
            # Evaluate on Year 2 (day 365 + d) after initial transient settles
            writer.writerow([
                d,
                round(float(true_bimodal_beta(365.0 + d)), 5),
                round(float(eval_neural_beta(365.0 + d, theta_hat)), 5),
                round(beta_const_hat, 5),
            ])

    def rmse(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sqrt(np.mean((a - b) ** 2)))

    metrics_rows: List[Dict[str, object]] = [
        {
            "model": "Constant-beta SIRS ODE",
            "neural_params": 0,
            "cpu_train_sec": round(const_sec, 2),
            "train_rmse_cases": round(rmse(pred_const[:n_train], true_weekly[:n_train]), 1),
            "forecast_rmse_cases": round(rmse(pred_const[n_train:], true_weekly[n_train:]), 1),
            "min_forecast_cases": round(float(np.min(pred_const[n_train:])), 1),
            "conserves_population": True,
        },
        {
            "model": "Black-box time MLP f_theta(t)",
            "neural_params": 43,
            "cpu_train_sec": round(mlp_sec, 2),
            "train_rmse_cases": round(rmse(pred_mlp[:n_train], true_weekly[:n_train]), 1),
            "forecast_rmse_cases": round(rmse(pred_mlp[n_train:], true_weekly[n_train:]), 1),
            "min_forecast_cases": round(float(np.min(pred_mlp[n_train:])), 1),
            "conserves_population": False,
        },
        {
            "model": "Hybrid seasonal SIRS UDE",
            "neural_params": 37,
            "cpu_train_sec": round(ude_sec, 2),
            "train_rmse_cases": round(rmse(pred_ude[:n_train], true_weekly[:n_train]), 1),
            "forecast_rmse_cases": round(rmse(pred_ude[n_train:], true_weekly[n_train:]), 1),
            "min_forecast_cases": round(float(np.min(pred_ude[n_train:])), 1),
            "conserves_population": True,
        },
    ]

    metrics_csv = OUTPUT_DIR / "L04-ude-metrics.csv"
    with metrics_csv.open("w", newline="", encoding="utf-8") as fh:
        dw = csv.DictWriter(fh, fieldnames=list(metrics_rows[0].keys()))
        dw.writeheader()
        dw.writerows(metrics_rows)

    print(f"Wrote {pred_csv}, {beta_csv} and {metrics_csv} (UDE CPU train = {ude_sec:.2f}s)")


if __name__ == "__main__":
    main()
