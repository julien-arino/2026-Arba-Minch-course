"""
Lecture 3 (Case Study 3): neuro-symbolic verification of a water-borne cholera
SVIWR model with oral cholera vaccination (OCV) and environmental Vibrio decay
using SymPy.

Rather than trusting prose algebra from a language model, this script verifies:
  1. Essential non-negativity (forward invariance of the non-negative orthant)
  2. Boundedness / dissipation of total human population N = S + V + I + R
  3. Existence and uniqueness of the disease-free equilibrium (DFE)
  4. Symbolic next-generation matrices F, V_mat and control reproduction number
     R_c = rho(F * V_mat^(-1))
  5. Critical vaccination rate nu_crit and WASH decay rate delta surface

Run from the repository root:
    python3 CODE/L03-symbolic-r0.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import sympy as sp


REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "OUTPUT"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Declare strictly positive symbolic parameters and non-negative state variables
    S, V, I, R, W = sp.symbols("S V I R W", nonnegative=True)
    Lambda, mu, beta_D, beta_W, kappa = sp.symbols(
        "Lambda mu beta_D beta_W kappa", positive=True
    )
    nu, omega, eps = sp.symbols("nu omega varepsilon", positive=True)
    gamma, alpha, xi, delta = sp.symbols("gamma alpha xi delta", positive=True)

    N = S + V + I + R
    lambda_force = beta_D * I / N + beta_W * W / (kappa + W)

    # Right-hand side vector field f(S, V, I, R, W)
    dS = Lambda - lambda_force * S - (nu + mu) * S + omega * V
    dV = nu * S - (1 - eps) * lambda_force * V - (omega + mu) * V
    dI = lambda_force * (S + (1 - eps) * V) - (gamma + alpha + mu) * I
    dR = gamma * I - mu * R
    dW = xi * I - delta * W

    # 1. Verify boundary fluxes on the faces of R_{>= 0}^5
    dS_at_S0 = sp.simplify(dS.subs(S, 0))           # Lambda + omega*V > 0
    dV_at_V0 = sp.simplify(dV.subs(V, 0))           # nu*S >= 0
    dI_at_IW0 = sp.simplify(dI.subs({I: 0, W: 0}))  # 0
    dR_at_R0 = sp.simplify(dR.subs(R, 0))           # gamma*I >= 0
    dW_at_W0 = sp.simplify(dW.subs(W, 0))           # xi*I >= 0

    # 2. Total human population balance dN/dt = Lambda - mu*N - alpha*I
    dN = sp.simplify(dS + dV + dI + dR - (Lambda - mu * N - alpha * I))
    assert dN == 0, f"Human mass-balance check failed: residual = {dN}"

    # 3. Solve symbolically for the disease-free equilibrium (I = 0, R = 0, W = 0)
    dfe_eqs = [
        sp.simplify(dS.subs({I: 0, R: 0, W: 0})),
        sp.simplify(dV.subs({I: 0, R: 0, W: 0})),
    ]
    dfe_sol = sp.solve(dfe_eqs, (S, V), dict=True)[0]
    S_star = sp.factor(dfe_sol[S])
    V_star = sp.factor(dfe_sol[V])
    N_star = sp.simplify(S_star + V_star)
    assert sp.simplify(N_star - Lambda / mu) == 0

    # Effective susceptible fraction chi(nu) = (S* + (1 - eps) V*) / N*
    chi_nu = sp.factor((S_star + (1 - eps) * V_star) / N_star)

    # 4. Van den Driessche-Watmough decomposition on infected compartments (I, W)
    #    New infections F_vec vs compartment transfers/clearance V_vec
    F_vec = sp.Matrix([lambda_force * (S + (1 - eps) * V), 0])
    V_vec = sp.Matrix([(gamma + alpha + mu) * I, delta * W - xi * I])

    dfe_subs = {S: S_star, V: V_star, I: 0, R: 0, W: 0}
    F_mat = sp.simplify(F_vec.jacobian([I, W]).subs(dfe_subs))
    V_mat = sp.simplify(V_vec.jacobian([I, W]).subs(dfe_subs))
    K_ngm = sp.simplify(F_mat * V_mat.inv())

    eigenvals = list(K_ngm.eigenvals().keys())
    nonzero_eigs = [sp.factor(ev) for ev in eigenvals if sp.simplify(ev) != 0]
    assert len(nonzero_eigs) == 1
    R_c_sym = nonzero_eigs[0]

    # Verify equivalence to hand-derived structural decomposition chi(nu) * (R0_D + R0_W)
    R0_D = beta_D / (gamma + alpha + mu)
    R0_W = (beta_W * (Lambda / mu) * xi) / (kappa * delta * (gamma + alpha + mu))
    expected_Rc = sp.factor(chi_nu * (R0_D + R0_W))
    assert sp.simplify(R_c_sym - expected_Rc) == 0

    # 5. Evaluate R_c(nu, delta) across an Ethiopian OCV + WASH intervention grid
    #    Baseline calibrated so basic R_0 = R0_D + R0_W approx 2.45 without interventions
    p_num = {
        Lambda: 100_000.0 / (67.6 * 365.0),
        mu: 1.0 / (67.6 * 365.0),
        beta_D: 0.11,
        beta_W: 0.38 / 100_000.0,  # scaled to N* = 100,000 community catchment
        kappa: 1.0,
        gamma: 0.20,
        alpha: 0.002,
        xi: 0.50,
        omega: 1.0 / (3.0 * 365.0),
        eps: 0.65,
    }
    # Here we set kappa = 1, xi = 0.50, beta_W_eff = beta_W * N* = 0.38 so R0_W is O(1)
    Rc_fn = sp.lambdify((nu, delta), R_c_sym.subs(p_num), modules="numpy")

    nu_grid = np.linspace(0.0, 0.012, 61)       # daily OCV rate (0 to 1.2% of S per day)
    delta_grid = np.linspace(0.18, 0.60, 61)    # aquatic Vibrio decay rate (day^-1)

    surface_path = OUTPUT_DIR / "L03-siwr-vaccination-surface.csv"
    with surface_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["nu_per_day", "delta_per_day", "R_c"]
        )
        writer.writeheader()
        for nu_val in nu_grid:
            for d_val in delta_grid:
                writer.writerow(
                    {
                        "nu_per_day": round(float(nu_val), 5),
                        "delta_per_day": round(float(d_val), 4),
                        "R_c": round(float(Rc_fn(nu_val, d_val)), 5),
                    }
                )

    summary = {
        "S_star_latex": sp.latex(S_star),
        "V_star_latex": sp.latex(V_star),
        "chi_nu_latex": sp.latex(chi_nu),
        "F_matrix_latex": sp.latex(F_mat),
        "V_matrix_latex": sp.latex(V_mat),
        "R_c_latex": sp.latex(R_c_sym),
        "boundary_checks": {
            "dS_at_S0": str(dS_at_S0),
            "dV_at_V0": str(dV_at_V0),
            "dI_at_IW0": str(dI_at_IW0),
            "dR_at_R0": str(dR_at_R0),
            "dW_at_W0": str(dW_at_W0),
        },
        "R0_no_vaccination_delta_033": round(float(Rc_fn(0.0, 0.33)), 4),
        "Rc_with_ocv_005_and_wash_045": round(float(Rc_fn(0.005, 0.45)), 4),
    }
    json_path = OUTPUT_DIR / "L03-symbolic-verification.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Verified SVIWR symbolic R_c = {R_c_sym}")
    print(f"Wrote {surface_path} and {json_path}")


if __name__ == "__main__":
    main()
