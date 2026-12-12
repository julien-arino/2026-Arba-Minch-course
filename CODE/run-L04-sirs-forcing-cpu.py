"""
Lecture 4 (Case Study 5): identifying an unknown multivariate transmission rate
beta(z(t)) inside a non-autonomous SIRS ODE on a laptop CPU for Gamo Zone /
Arba Minch malaria.

Five observed environmental and intervention covariates z(t) in R^5 drive
mosquito-borne transmission:
  1. Lagged 28-day mean rainfall (mm/day; unimodal with torrential flushing)
  2. Mean daily air temperature (deg C; unimodal thermal curve near 27.5 C)
  3. Relative humidity (%)
  4. Lake Abaya / Chamo shoreline & irrigation habitat index
  5. Indoor residual spraying (IRS) / bednet effective coverage in [0, 1]

Years 1-2 (Weeks 1-104) form the training window; Year 3 (Weeks 105-156) is an
out-of-sample test featuring an anomalous El Nino belg deluge + warm spell
followed by an intensified pre-kiremt IRS campaign.

Compares four models:
  1. Calendar-harmonic SIRS ODE (P = 5 on t mod 365 alone; blind to z(t))
  2. Single-layer affine-logistic SIRS ODE (P = 6 on z(t); monotone only)
  3. Black-box two-layer network f_theta(z(t)) (P = 49; no SIRS state)
  4. Non-autonomous SIRS ODE with two-layer beta_theta(z(t)) (P = 43 vs 6^5 =
     7,776 for a 6-knot tensor-product grid in R^5)

Run from the repository root:
    python3 CODE/run-L04-sirs-forcing-cpu.py
"""

from __future__ import annotations

import csv
import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "DATA"
OUTPUT_DIR = REPO_ROOT / "OUTPUT"

_spec = importlib.util.spec_from_file_location(
    "functions_and_definitions", REPO_ROOT / "CODE" / "functions-and-definitions.py"
)
assert _spec is not None and _spec.loader is not None
defs = importlib.util.module_from_spec(_spec)
sys.modules["functions_and_definitions"] = defs
_spec.loader.exec_module(defs)

_BASE_P = defs.get_base_p()

# Load centralised Arba Minch catchment constants and Case Study 5 local overrides
N_POP = _BASE_P["N_arba_minch"]
MU_HUMAN = 1.0 / (67.6 * 365.0)
GAMMA_REC = _BASE_P["gamma_malaria"]  # mean effective human infectious duration: 21 days
OMEGA_WANE = 1.0 / 160.0              # loss of clinical immunity
REPORTING_RHO = 0.14                  # clinic RDT reporting fraction of new infections
BETA_MAX = 0.16                       # physiological upper bound on daily transmission


def build_daily_covariates(half_days: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Construct 5 physical daily/half-daily covariates over Days 0..1092 (3 years)
    representative of Arba Minch / Lake Abaya-Chamo:
      - Years 1-2 span the full weather and IRS domain Z subset R^5 (including
        dry spells, moderate breeding rain ~ 6.5 mm/day, torrential flushing
        storms > 11 mm/day, warm/cool spells and scheduled IRS rounds)
      - Year 3 (Days 728..1092) keeps covariates inside Z while flipping their
        seasonal timing: an El Nino warm belg rain anomaly (Days ~ 835..895)
        followed by torrential kiremt flushing + an intensified pre-kiremt IRS
        campaign (Days ~ 955..1060).
    """
    t = np.asarray(half_days, dtype=np.float64)
    w = 2.0 * np.pi * (t / 365.0)

    # Bimodal baseline lagged rainfall (mm/day): belg (~day 130) + kiremt (~day 295)
    belg_base = 4.0 * np.exp(-0.5 * ((np.sin(0.5 * (w - 2.0 * np.pi * 130.0 / 365.0))) / 0.23) ** 2)
    kiremt_base = 5.8 * np.exp(-0.5 * ((np.sin(0.5 * (w - 2.0 * np.pi * 295.0 / 365.0))) / 0.26) ** 2)

    # Synoptic and inter-annual rainfall anomalies:
    # - Years 1-2 include both optimal ~6.6 mm/day windows and torrential
    #   larval-flushing storms (> 11.5 mm/day) so training data span Z subset R^5
    # - Year 3 brings optimal ~6.6 mm/day El Nino belg rain around day 860, then
    #   torrential kiremt wash-out (~12.2 mm/day) around day 1020
    rain_anom = (
        5.4 * np.exp(-0.5 * ((t - 265.0) / 18.0) ** 2)     # Year 1 early-kiremt torrential storm
        + 5.8 * np.exp(-0.5 * ((t - 495.0) / 18.0) ** 2)   # Year 2 belg torrential wash-out
        + 1.2 * np.exp(-0.5 * ((t - 855.0) / 24.0) ** 2)   # Year 3 El Nino optimal belg rain (~6.4 mm/day)
        + 5.8 * np.exp(-0.5 * ((t - 1015.0) / 28.0) ** 2)  # Year 3 torrential kiremt wash-out (~12.6 mm/day)
    )
    subseasonal_rain = 0.85 * np.sin(2.0 * np.pi * t / 43.0 + 0.5) + 0.65 * np.cos(2.0 * np.pi * t / 29.0)
    rain = np.clip(0.9 + belg_base + kiremt_base + rain_anom + subseasonal_rain, 0.2, 13.5)

    # Mean daily air temperature (deg C) in [22.8, 29.8]:
    # Cloud cover cools heavy rain spells (-0.22 * rain), while post-kiremt
    # sunshine in Years 1-2 and the Year 3 El Nino belg anomaly reach ~27.5 C
    temp = (
        27.4
        + 1.7 * np.cos(w - 2.0 * np.pi * 45.0 / 365.0)
        - 0.22 * rain
        + 0.9 * np.sin(2.0 * np.pi * t / 53.0)
        + 1.8 * np.exp(-0.5 * ((t - 310.0) / 26.0) ** 2)   # Year 1 warm post-kiremt peak (~27.6 C)
        + 1.8 * np.exp(-0.5 * ((t - 670.0) / 26.0) ** 2)   # Year 2 warm post-kiremt peak (~27.6 C)
        + 1.1 * np.exp(-0.5 * ((t - 855.0) / 25.0) ** 2)   # Year 3 El Nino warm belg (~27.4 C)
    )

    # Relative humidity (%): rises with rainfall and lake evaporation
    humidity = np.clip(
        50.0 + 2.7 * rain - 0.8 * (temp - 26.0) + 4.5 * np.sin(2.0 * np.pi * t / 37.0),
        36.0,
        88.0,
    )

    # Lake Abaya / Chamo shoreline seepage & Sille-Elgo canal index in [-1, 1]
    lake_idx = np.clip(
        0.52 * np.sin(w - 2.0 * np.pi * 320.0 / 365.0)
        + 0.38 * np.cos(2.0 * np.pi * t / 145.0),
        -1.0,
        1.0,
    )

    # IRS / bednet effective coverage in [0, 1]: scheduled pulses with 80-day residual decay
    # Year 1 sprays pre-kiremt; Year 2 sprays belg (leaving Year 2 kiremt unsprayed);
    # Year 3 deploys an emergency pre-kiremt IRS campaign after the El Nino belg surge
    def pulse(t_arr: np.ndarray, t_start: float, amp: float) -> np.ndarray:
        dt_p = t_arr - t_start
        return np.where(dt_p >= 0.0, amp * np.exp(-dt_p / 80.0) * (1.0 - np.exp(-dt_p / 6.0)), 0.0)

    irs_cov = np.clip(
        0.10
        + pulse(t, 240.0, 0.65)   # Year 1 pre-kiremt spray (reaches ~0.70)
        + pulse(t, 485.0, 0.65)   # Year 2 belg spray (leaving Year 2 kiremt unsprayed)
        + pulse(t, 955.0, 0.68),  # Year 3 emergency pre-kiremt IRS campaign (~0.73)
        0.0,
        0.90,
    )

    raw_mat = np.vstack([rain, temp, humidity, lake_idx, irs_cov])
    train_mask = t <= 728.0
    mu_tr = np.mean(raw_mat[:, train_mask], axis=1, keepdims=True)
    sd_tr = np.std(raw_mat[:, train_mask], axis=1, keepdims=True) + 1e-8
    z_std = (raw_mat - mu_tr) / sd_tr

    raw_dict = {
        "rain_mm": rain,
        "temp_c": temp,
        "humidity_pct": humidity,
        "lake_idx": lake_idx,
        "irs_cov": irs_cov,
    }
    return z_std, raw_dict


def ground_truth_beta(raw: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Mechanistic mosquito-borne transmission rate beta_true(z(t)) in (0, BETA_MAX):
      - Non-monotone rainfall curve: peaks near 6.4 mm/day, drops in drought and
        washes out Anopheles larvae when torrential rain exceeds ~10.5 mm/day
      - Unimodal thermal curve peaking near 27.5 deg C
      - Multiplicative rain x temperature x humidity suitability + shoreline
        seepage, reduced multiplicatively by IRS vector control.
    """
    rain = raw["rain_mm"]
    temp = raw["temp_c"]
    hum = raw["humidity_pct"]
    lake = raw["lake_idx"]
    irs = raw["irs_cov"]

    rain_suit = np.exp(-0.5 * ((rain - 6.4) / 1.95) ** 2)
    temp_suit = np.exp(-0.5 * ((temp - 27.5) / 1.85) ** 2)
    hum_boost = 1.0 / (1.0 + np.exp(-(hum - 58.0) / 6.0))
    seepage = 0.011 * (1.0 + 0.50 * np.tanh(lake))

    raw_rate = (0.040 + seepage + 0.055 * rain_suit * temp_suit * (0.50 + 0.50 * hum_boost)) * (1.0 - 0.52 * irs)
    return np.clip(raw_rate, 0.018, BETA_MAX - 0.005)


def eval_calendar_fourier_beta(t_arr: np.ndarray, c_param: np.ndarray) -> np.ndarray:
    """5-parameter calendar-harmonic rate on t mod 365 alone."""
    w = 2.0 * np.pi * (t_arr / 365.0)
    lin = (
        c_param[0]
        + c_param[1] * np.cos(w)
        + c_param[2] * np.sin(w)
        + c_param[3] * np.cos(2.0 * w)
        + c_param[4] * np.sin(2.0 * w)
    )
    return BETA_MAX / (1.0 + np.exp(-np.clip(lin, -30.0, 30.0)))


def eval_linear_cov_beta(z_std: np.ndarray, param: np.ndarray) -> np.ndarray:
    """6-parameter single-layer affine-logistic rate on z(t) in R^5."""
    lin = param[:5] @ z_std + param[5]
    return BETA_MAX / (1.0 + np.exp(-np.clip(lin, -30.0, 30.0)))


def eval_twolayer_cov_beta(z_std: np.ndarray, theta: np.ndarray, hidden_width: int = 6) -> np.ndarray:
    """
    43-parameter two-layer ansatz beta_theta(z(t)) mapping z(t) in R^5 into
    (0, BETA_MAX):
      W1 in M_{6, 5}(R) (30), b1 in R^6 (6), w2 in R^6 (6), b2 in R (1) => P = 43.
    """
    p_in = z_std.shape[0]
    n_w1 = hidden_width * p_in
    W1 = theta[:n_w1].reshape(hidden_width, p_in)
    b1 = theta[n_w1 : n_w1 + hidden_width][:, None]
    w2 = theta[n_w1 + hidden_width : n_w1 + 2 * hidden_width][None, :]
    b2 = theta[n_w1 + 2 * hidden_width]

    a1 = np.tanh(W1 @ z_std + b1)
    z2 = np.clip((w2 @ a1).ravel() + b2, -30.0, 30.0)
    return BETA_MAX / (1.0 + np.exp(-z2))


def integrate_sirs_rk4_fast(beta_half: np.ndarray, n_weeks: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fast allocation-free fourth-order Runge-Kutta integration of the
    non-autonomous SIRS system with daily step dt = 1.0 over `n_weeks` (7*n_weeks
    days), using pre-evaluated half-day values `beta_half` of length 14*n_weeks + 1.
    """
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

    weekly_rep = np.empty(n_weeks, dtype=np.float64)
    daily_rec = np.empty((total_days + 1, 4), dtype=np.float64)
    daily_rec[0] = (s_v, i_v, r_v, beta_half[0])

    prev_c = 0.0
    for day in range(1, total_days + 1):
        h = 2 * (day - 1)
        b0 = float(beta_half[h])
        bm = float(beta_half[h + 1])
        b1 = float(beta_half[h + 2])

        # Stage 1
        inf1 = b0 * s_v * i_v * inv_n
        ks1 = mu * (n_pop - s_v) - inf1 + om * r_v
        ki1 = inf1 - gam_mu * i_v
        kr1 = gam * i_v - om_mu * r_v

        # Stage 2
        s2 = s_v + 0.5 * ks1
        i2 = i_v + 0.5 * ki1
        r2 = r_v + 0.5 * kr1
        inf2 = bm * s2 * i2 * inv_n
        ks2 = mu * (n_pop - s2) - inf2 + om * r2
        ki2 = inf2 - gam_mu * i2
        kr2 = gam * i2 - om_mu * r2

        # Stage 3
        s3 = s_v + 0.5 * ks2
        i3 = i_v + 0.5 * ki2
        r3 = r_v + 0.5 * kr2
        inf3 = bm * s3 * i3 * inv_n
        ks3 = mu * (n_pop - s3) - inf3 + om * r3
        ki3 = inf3 - gam_mu * i3
        kr3 = gam * i3 - om_mu * r3

        # Stage 4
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

        daily_rec[day] = (s_v, i_v, r_v, b1)
        if day % 7 == 0:
            weekly_rep[(day // 7) - 1] = REPORTING_RHO * (c_v - prev_c)
            prev_c = c_v

    return weekly_rep, daily_rec


def fit_blackbox_cov_mlp(z_week_tr: np.ndarray, y_train: np.ndarray, z_week_all: np.ndarray) -> np.ndarray:
    """
    Fit an unconstrained two-layer tanh network f_theta(z_w) mapping weekly
    covariates (plus normalised time trend) directly to weekly case counts with
    no compartmental state (S, I, R).
    """
    rng = np.random.default_rng(2026)
    p_in = z_week_tr.shape[0]
    m_hidden = 7  # 7*6 + 7 + 7 + 1 = 57 parameters
    y_scale = float(np.max(y_train))
    n_w1 = m_hidden * p_in
    theta0 = rng.normal(scale=0.35, size=n_w1 + 2 * m_hidden + 1)

    def eval_net(th: np.ndarray, z_mat: np.ndarray) -> np.ndarray:
        W1 = th[:n_w1].reshape(m_hidden, p_in)
        b1 = th[n_w1 : n_w1 + m_hidden][:, None]
        w2 = th[n_w1 + m_hidden : n_w1 + 2 * m_hidden][None, :]
        b2 = th[n_w1 + 2 * m_hidden]
        return y_scale * ((w2 @ np.tanh(W1 @ z_mat + b1)).ravel() + b2)

    res = least_squares(
        lambda th: np.concatenate([(eval_net(th, z_week_tr) - y_train) / y_scale, 0.015 * th]),
        theta0,
        max_nfev=350,
    )
    return eval_net(res.x, z_week_all), theta0.size


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)
    n_weeks = 156
    n_train = 104
    total_days = 7 * n_weeks

    half_grid_all = 0.5 * np.arange(2 * total_days + 1, dtype=np.float64)
    n_half_train = 2 * (7 * n_train) + 1
    half_grid_tr = half_grid_all[:n_half_train]

    z_std_all, raw_all = build_daily_covariates(half_grid_all)
    z_std_tr = z_std_all[:, :n_half_train]

    beta_true_half = ground_truth_beta(raw_all)
    true_weekly, _ = integrate_sirs_rk4_fast(beta_true_half, n_weeks)
    obs_cases = rng.poisson(lam=np.maximum(1.0, true_weekly)).astype(np.float64)
    y_train = obs_cases[:n_train]

    # Save weekly dataset with physical covariates for student inspection
    data_csv = DATA_DIR / "gamo-seasonal-malaria-weekly.csv"
    with data_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "week", "day_end", "in_train_split", "observed_cases", "noiseless_incidence",
            "lagged_rain_mm", "temp_c", "humidity_pct", "lake_index", "irs_coverage",
        ])
        for wk in range(n_weeks):
            h_idx = 2 * 7 * (wk + 1)
            w.writerow([
                wk + 1,
                7 * (wk + 1),
                wk < n_train,
                int(obs_cases[wk]),
                round(float(true_weekly[wk]), 2),
                round(float(raw_all["rain_mm"][h_idx]), 2),
                round(float(raw_all["temp_c"][h_idx]), 2),
                round(float(raw_all["humidity_pct"][h_idx]), 1),
                round(float(raw_all["lake_idx"][h_idx]), 3),
                round(float(raw_all["irs_cov"][h_idx]), 3),
            ])

    # 1. Fit calendar-harmonic SIRS ODE (P = 5 on t mod 365 alone)
    t0 = time.perf_counter()
    res_cal = least_squares(
        lambda c: integrate_sirs_rk4_fast(eval_calendar_fourier_beta(half_grid_tr, c), n_train)[0] - y_train,
        x0=np.array([-0.3, 0.2, 0.2, 0.1, 0.1]),
        max_nfev=300,
    )
    cal_sec = time.perf_counter() - t0
    beta_cal_half = eval_calendar_fourier_beta(half_grid_all, res_cal.x)
    pred_cal, _ = integrate_sirs_rk4_fast(beta_cal_half, n_weeks)

    # 2. Fit single-layer affine-logistic SIRS ODE on z(t) in R^5 (P = 6; monotone only)
    t0 = time.perf_counter()
    res_lin = least_squares(
        lambda p: integrate_sirs_rk4_fast(eval_linear_cov_beta(z_std_tr, p), n_train)[0] - y_train,
        x0=np.array([0.1, 0.1, 0.1, 0.0, -0.3, -0.3]),
        max_nfev=300,
    )
    lin_sec = time.perf_counter() - t0
    beta_lin_half = eval_linear_cov_beta(z_std_all, res_lin.x)
    pred_lin, _ = integrate_sirs_rk4_fast(beta_lin_half, n_weeks)

    # 3. Fit black-box two-layer network f_theta(z_w, t_w) with no SIRS state
    t0 = time.perf_counter()
    wk_idx_all = 2 * 7 * np.arange(1, n_weeks + 1)
    t_norm = 2.0 * (np.arange(1, n_weeks + 1, dtype=np.float64) / n_train) - 1.0
    z_wk_all = np.vstack([z_std_all[:, wk_idx_all], t_norm[None, :]])
    pred_mlp, mlp_params = fit_blackbox_cov_mlp(z_wk_all[:, :n_train], y_train, z_wk_all)
    mlp_sec = time.perf_counter() - t0

    # 4. Fit non-autonomous SIRS ODE with two-layer beta_theta(z(t)) (P = 43 on R^5)
    y_scale_tr = float(np.std(y_train))
    t0 = time.perf_counter()
    best_res = None
    for seed_try in (2026, 2027, 2028):
        rng_i = np.random.default_rng(seed_try)
        th0 = rng_i.normal(loc=0.0, scale=0.25, size=43)
        th0[-1] = -0.3
        cand = least_squares(
            lambda th: np.concatenate([
                (integrate_sirs_rk4_fast(eval_twolayer_cov_beta(z_std_tr, th), n_train)[0] - y_train) / y_scale_tr,
                0.045 * th,
            ]),
            th0,
            max_nfev=550,
        )
        if best_res is None or cand.cost < best_res.cost:
            best_res = cand
    ode_nn_sec = time.perf_counter() - t0
    theta_hat = best_res.x
    beta_nn_half = eval_twolayer_cov_beta(z_std_all, theta_hat)
    pred_nn, daily_nn = integrate_sirs_rk4_fast(beta_nn_half, n_weeks)

    # Verify conservation S + I + R == N and positivity across all 1,092 simulated days
    pop_err = np.max(np.abs(daily_nn[:, 0] + daily_nn[:, 1] + daily_nn[:, 2] - N_POP))
    assert pop_err < 1e-5 and np.min(daily_nn[:, :3]) > 0.0

    # Save weekly case predictions
    pred_csv = OUTPUT_DIR / "L04-forcing-weekly-predictions.csv"
    with pred_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "week", "day_end", "regime", "observed_cases", "true_incidence",
            "calendar_sirs_pred", "linear_cov_sirs_pred", "blackbox_mlp_pred", "multivar_sirs_pred",
        ])
        for i in range(n_weeks):
            writer.writerow([
                i + 1,
                7 * (i + 1),
                "Training (Years 1-2)" if i < n_train else "Out-of-sample anomaly (Year 3)",
                int(obs_cases[i]),
                round(float(true_weekly[i]), 2),
                round(float(pred_cal[i]), 2),
                round(float(pred_lin[i]), 2),
                round(float(pred_mlp[i]), 2),
                round(float(pred_nn[i]), 2),
            ])

    # Save 3-year weekly transmission trajectory beta(t) across Weeks 1..156
    beta_csv = OUTPUT_DIR / "L04-forcing-recovered-beta.csv"
    with beta_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "week", "day_end", "true_beta", "identified_multivar_beta",
            "calendar_fourier_beta", "linear_cov_beta",
        ])
        for wk in range(n_weeks):
            # Weekly mean transmission rate over the 7-day window
            sl = slice(2 * 7 * wk, 2 * 7 * (wk + 1) + 1)
            writer.writerow([
                wk + 1,
                7 * (wk + 1),
                round(float(np.mean(beta_true_half[sl])), 5),
                round(float(np.mean(beta_nn_half[sl])), 5),
                round(float(np.mean(beta_cal_half[sl])), 5),
                round(float(np.mean(beta_lin_half[sl])), 5),
            ])

    def rmse(a: np.ndarray, b: np.ndarray) -> float:
        return float(math.sqrt(float(np.mean((a - b) ** 2))))

    metrics_rows: List[Dict[str, object]] = [
        {
            "model": "Calendar Fourier SIRS (t mod 365)",
            "neural_params": 5,
            "cpu_train_sec": round(cal_sec, 2),
            "train_rmse_cases": round(rmse(pred_cal[:n_train], true_weekly[:n_train]), 1),
            "forecast_rmse_cases": round(rmse(pred_cal[n_train:], true_weekly[n_train:]), 1),
            "conserves_population": True,
        },
        {
            "model": "Single-layer affine SIRS on z(t)",
            "neural_params": 6,
            "cpu_train_sec": round(lin_sec, 2),
            "train_rmse_cases": round(rmse(pred_lin[:n_train], true_weekly[:n_train]), 1),
            "forecast_rmse_cases": round(rmse(pred_lin[n_train:], true_weekly[n_train:]), 1),
            "conserves_population": True,
        },
        {
            "model": "Black-box network f_theta(z, t)",
            "neural_params": mlp_params,
            "cpu_train_sec": round(mlp_sec, 2),
            "train_rmse_cases": round(rmse(pred_mlp[:n_train], true_weekly[:n_train]), 1),
            "forecast_rmse_cases": round(rmse(pred_mlp[n_train:], true_weekly[n_train:]), 1),
            "conserves_population": False,
        },
        {
            "model": "Two-layer ansatz SIRS on z(t)",
            "neural_params": 43,
            "cpu_train_sec": round(ode_nn_sec, 2),
            "train_rmse_cases": round(rmse(pred_nn[:n_train], true_weekly[:n_train]), 1),
            "forecast_rmse_cases": round(rmse(pred_nn[n_train:], true_weekly[n_train:]), 1),
            "conserves_population": True,
        },
    ]

    metrics_csv = OUTPUT_DIR / "L04-forcing-metrics.csv"
    with metrics_csv.open("w", newline="", encoding="utf-8") as fh:
        dw = csv.DictWriter(fh, fieldnames=list(metrics_rows[0].keys()))
        dw.writeheader()
        dw.writerows(metrics_rows)

    for row in metrics_rows:
        print(row)


if __name__ == "__main__":
    main()
