"""
Lecture 4 (Case Study 6) in Python: 5-patch coupled SIR metapopulation model
along the Southern Rift Valley road corridor verifying column-sum movement
conservation 1^T M = 0^T, total human conservation and global NGM R_0.

Run from the repository root:
    python3 CODE/run-L04-rift-valley-metapop.py
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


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


def build_movement_matrix(corridor_rows: List[Dict[str, str]], mobility_rows: List[Dict[str, str]]) -> np.ndarray:
    n_p = len(corridor_rows)
    pops = np.array([float(r["population"]) for r in corridor_rows], dtype=np.float64)
    M = np.zeros((n_p, n_p), dtype=np.float64)

    for row in mobility_rows:
        q = int(row["origin_id"]) - 1
        p = int(row["dest_id"]) - 1
        M[p, q] += float(row["daily_travellers"]) / pops[q]

    for q in range(n_p):
        M[q, q] = -float(np.sum(M[:, q]) - M[q, q])
    return M


def metapop_rhs(u: np.ndarray, parms: Dict[str, Any], _t: float) -> np.ndarray:
    n_p = int(parms["n_patches"])
    S = u[:n_p]
    I = u[n_p : 2 * n_p]
    R = u[2 * n_p : 3 * n_p]
    N_vec = S + I + R

    inf_vec = parms["beta"] * S * I / N_vec
    rec_vec = parms["gamma"] * I

    M = parms["M"]
    dS = -inf_vec + (M @ S)
    dI = inf_vec - rec_vec + (M @ I)
    dR = rec_vec + (M @ R)
    return np.concatenate([dS, dI, dR])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR / "southern-rift-valley-corridor.csv").open("r", encoding="utf-8") as fh:
        corridor_rows = list(csv.DictReader(fh))
    with (DATA_DIR / "southern-rift-valley-mobility.csv").open("r", encoding="utf-8") as fh:
        mobility_rows = list(csv.DictReader(fh))

    n_p = len(corridor_rows)
    M = build_movement_matrix(corridor_rows, mobility_rows)

    col_sums = np.sum(M, axis=0)
    assert np.max(np.abs(col_sums)) < 1e-14, "Movement matrix violates column conservation!"

    beta_vec = np.array([float(r["baseline_beta_day"]) for r in corridor_rows], dtype=np.float64)
    gamma_vec = np.array([float(r["baseline_gamma_day"]) for r in corridor_rows], dtype=np.float64)
    local_R0 = beta_vec / gamma_vec

    F_mat = np.diag(beta_vec)
    V_mat = np.diag(gamma_vec) - M
    R0_global = float(np.max(np.abs(np.linalg.eigvals(F_mat @ np.linalg.inv(V_mat)))))

    pops = np.array([float(r["population"]) for r in corridor_rows], dtype=np.float64)
    I0 = np.array([0.0, 0.0, 0.0, 45.0, 20.0], dtype=np.float64)
    S0 = pops - I0
    R0_init = np.zeros(n_p, dtype=np.float64)
    u0 = np.concatenate([S0, I0, R0_init])

    parms = {"n_patches": n_p, "beta": beta_vec, "gamma": gamma_vec, "M": M}
    times, traj = defs.rk4_integrate(metapop_rhs, u0, (0.0, 160.0), 0.25, parms)

    total_init = float(np.sum(pops))
    max_drift = float(np.max(np.abs(np.sum(traj, axis=1) - total_init)))
    assert max_drift < 1e-6, f"Total corridor population drifted by {max_drift}"

    day_rows = [round(d / 0.25) for d in range(161)]
    traj_out: List[Dict[str, Any]] = []
    for idx in day_rows:
        d_val = float(times[idx])
        for p in range(n_p):
            S_p = float(traj[idx, p])
            I_p = float(traj[idx, n_p + p])
            R_p = float(traj[idx, 2 * n_p + p])
            N_p = S_p + I_p + R_p
            traj_out.append({
                "day": d_val,
                "patch_id": p + 1,
                "city": corridor_rows[p]["city"],
                "elevation_m": int(corridor_rows[p]["elevation_m"]),
                "local_R0": round(float(local_R0[p]), 3),
                "prevalence_I": round(I_p, 3),
                "prevalence_per_1000": round(1000.0 * I_p / N_p, 4),
            })

    traj_path = OUTPUT_DIR / "L04-rift-valley-trajectories.csv"
    with traj_path.open("w", newline="", encoding="utf-8") as fh:
        dw = csv.DictWriter(fh, fieldnames=list(traj_out[0].keys()))
        dw.writeheader()
        dw.writerows(traj_out)

    sum_rows: List[Dict[str, Any]] = []
    for p in range(n_p):
        sub = [r for r in traj_out if r["patch_id"] == p + 1]
        pk = max(sub, key=lambda r: float(r["prevalence_I"]))
        sum_rows.append({
            "patch_id": p + 1,
            "city": corridor_rows[p]["city"],
            "elevation_m": int(corridor_rows[p]["elevation_m"]),
            "population": int(corridor_rows[p]["population"]),
            "local_R0": round(float(local_R0[p]), 2),
            "global_R0": round(R0_global, 3),
            "peak_day": round(float(pk["day"])),
            "peak_I": round(float(pk["prevalence_I"]), 1),
            "peak_per_1000": round(float(pk["prevalence_per_1000"]), 3),
        })

    sum_path = OUTPUT_DIR / "L04-rift-valley-summary.csv"
    with sum_path.open("w", newline="", encoding="utf-8") as fh:
        dw = csv.DictWriter(fh, fieldnames=list(sum_rows[0].keys()))
        dw.writeheader()
        dw.writerows(sum_rows)

    print(
        f"Verified Southern Rift Valley metapopulation: R0_global = {R0_global:.3f}, "
        f"max conservation drift = {max_drift}"
    )


if __name__ == "__main__":
    main()
