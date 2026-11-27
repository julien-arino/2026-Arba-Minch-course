"""
Lecture 1 companion script: pure matrix-algebra construction of a causal
row-stochastic self-attention operator P(X) with block-diagonal SO(2) relative
positional rotations.

No machine-learning library is used here: every operation is an explicit NumPy
matrix product so students can verify all dimensions and stochastic matrix
identities directly.

Run from the repository root:
    python3 CODE/L01-attention-markov-demo.py
"""

import csv
from pathlib import Path
import numpy as np


def so2_block_rotation(position_index: int, dim: int, base: float = 10000.0) -> np.ndarray:
    """
    Construct the d x d orthogonal block-diagonal rotation matrix R_m in SO(2)^(d/2)
    for sequence position m (0-indexed), with 2x2 blocks:
        [ cos(m * omega_r)   -sin(m * omega_r) ]
        [ sin(m * omega_r)    cos(m * omega_r) ]
    Because R_m^T R_j = R_{j - m}, inner products between rotated query and key
    vectors depend strictly on relative lag (j - m).
    """
    assert dim % 2 == 0, "Dimension d_k must be even for 2x2 SO(2) blocks."
    rot = np.zeros((dim, dim), dtype=float)
    for r in range(dim // 2):
        omega_r = base ** (-2.0 * r / dim)
        angle = position_index * omega_r
        c, s = np.cos(angle), np.sin(angle)
        rot[2 * r : 2 * r + 2, 2 * r : 2 * r + 2] = np.array([[c, -s], [s, c]])
    return rot


def row_boltzmann_gibbs(score_matrix: np.ndarray) -> np.ndarray:
    """
    Apply the Boltzmann-Gibbs map independently to each row of an n x n matrix
    (with -inf entries in the strict upper triangle mapped cleanly to 0).
    Returns a lower-triangular row-stochastic matrix P in M_{nn}.
    """
    row_max = np.max(score_matrix, axis=1, keepdims=True)
    exp_shifted = np.exp(score_matrix - row_max)
    row_sums = np.sum(exp_shifted, axis=1, keepdims=True)
    return exp_shifted / row_sums


def main():
    output_dir = Path("OUTPUT")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Sequence of n = 7 mathematical symbols in an epidemic threshold statement
    symbols = ["If", "R_0", ">", "1", "then", "I(t)", "grows"]
    n_seq = len(symbols)
    d_model = 8
    d_k = 6

    rng = np.random.default_rng(seed=2026)

    # Assign structured coordinates X in M_{n, d_model} so related mathematical
    # objects ("R_0", "1", "I(t)") share a subspace and logical connectors share another
    X = rng.normal(loc=0.0, scale=0.35, size=(n_seq, d_model))
    # Shared epidemiological threshold subspace (coordinates 0 and 1)
    X[1, 0:2] += np.array([1.6, 1.1])   # R_0
    X[2, 0:2] += np.array([1.1, 0.9])   # >
    X[3, 0:2] += np.array([1.4, 1.0])   # 1
    X[5, 0:2] += np.array([1.5, 0.8])   # I(t)
    X[6, 0:2] += np.array([1.2, 1.2])   # grows
    # Shared logical implication subspace (coordinates 2 and 3)
    X[0, 2:4] += np.array([1.5, -1.0])  # If
    X[4, 2:4] += np.array([1.6, -1.1])  # then
    X[6, 2:4] += np.array([1.0, -0.8])  # grows

    # Linear projection matrices W_Q, W_K, W_V in M_{d_model, d_k}
    W_Q = np.eye(d_model, d_k) + rng.normal(0.0, 0.12, size=(d_model, d_k))
    W_K = np.eye(d_model, d_k) + rng.normal(0.0, 0.12, size=(d_model, d_k))
    W_V = rng.normal(0.0, 0.50, size=(d_model, d_k))

    # Project rows of X and apply position-dependent SO(2) orthogonal rotations
    Q_raw = X @ W_Q
    K_raw = X @ W_K
    V = X @ W_V

    Q = np.zeros_like(Q_raw)
    K = np.zeros_like(K_raw)
    for pos in range(n_seq):
        R_pos = so2_block_rotation(pos, d_k)
        Q[pos] = R_pos @ Q_raw[pos]
        K[pos] = R_pos @ K_raw[pos]

    # Scaled pairwise bilinear scores S = (Q K^T) / sqrt(d_k) in M_{nn}
    scores = (Q @ K.T) / np.sqrt(d_k)

    # Enforce causality: position i may only form convex combinations of j <= i
    causal_mask = np.triu(np.full((n_seq, n_seq), -np.inf), k=1)
    P = row_boltzmann_gibbs(scores + causal_mask)

    # Verify exact row-stochastic and lower-triangular properties
    assert np.all(P >= -1e-15), "Entries of P must be non-negative."
    assert np.allclose(np.triu(P, k=1), 0.0), "Strict upper triangle must vanish."
    assert np.allclose(P @ np.ones(n_seq), np.ones(n_seq)), "Each row must sum to 1."

    # Context-routed output Y = P(X) V in M_{n, d_k}
    _Y = P @ V

    out_path = output_dir / "L01-attention-matrix.csv"
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["row_idx", "col_idx", "query_symbol", "key_symbol", "weight"])
        for i in range(n_seq):
            for j in range(n_seq):
                writer.writerow([i + 1, j + 1, symbols[i], symbols[j], round(float(P[i, j]), 5)])

    print("Verified causal row-stochastic operator P(X) and saved OUTPUT/L01-attention-matrix.csv.")


if __name__ == "__main__":
    main()
