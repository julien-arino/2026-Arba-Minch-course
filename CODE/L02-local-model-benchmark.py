"""
Lecture 2 companion script: mathematical experiments on block scalar
discretisation (quantisation), 8 GB laptop memory arithmetic, low-rank matrix
perturbations (LoRA) and empirical CPU inference benchmarks via local Ollama.

Run from the repository root:
    python3 CODE/L02-local-model-benchmark.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "OUTPUT"

# Load CODE/functions-and-definitions.py despite the hyphenated filename required by repo style.
_spec = importlib.util.spec_from_file_location(
    "functions_and_definitions", REPO_ROOT / "CODE" / "functions-and-definitions.py"
)
assert _spec is not None and _spec.loader is not None
defs = importlib.util.module_from_spec(_spec)
sys.modules["functions_and_definitions"] = defs
_spec.loader.exec_module(defs)


def quantise_symmetric(
    W: np.ndarray, bits: int, block_size: int | None = None
) -> np.ndarray:
    """
    Approximate a real matrix W in M_{m, n}(R) using b-bit signed integers
    q in {-q_max, ..., q_max} where q_max = 2^(b - 1) - 1.

    - Global scaling (block_size = None): a single scalar s = max|W| / q_max
      is shared by all m*n entries, so one heavy-tailed outlier inflates s and
      collapses small entries toward zero.
    - Blockwise scaling (block_size = B): flatten W into contiguous blocks of B
      entries and assign each block its own scale s_B = max|w_B| / q_max, matching
      the mathematical principle behind GGUF Q4_0 / Q4_K_M formats.
    """
    q_max = (1 << (bits - 1)) - 1
    flat = W.ravel().astype(np.float64)

    if block_size is None:
        scale = np.max(np.abs(flat)) / q_max if np.max(np.abs(flat)) > 0 else 1.0
        q = np.clip(np.round(flat / scale), -q_max, q_max)
        return (q * scale).reshape(W.shape)

    n_total = flat.size
    pad = (-n_total) % block_size
    if pad > 0:
        flat_padded = np.concatenate([flat, np.zeros(pad, dtype=np.float64)])
    else:
        flat_padded = flat

    blocks = flat_padded.reshape(-1, block_size)
    block_max = np.max(np.abs(blocks), axis=1, keepdims=True)
    scales = np.where(block_max > 0.0, block_max / q_max, 1.0)
    q_blocks = np.clip(np.round(blocks / scales), -q_max, q_max)
    reconstructed = (q_blocks * scales).ravel()[:n_total]
    return reconstructed.reshape(W.shape)


def run_quantisation_experiment() -> None:
    """
    Compare global vs blockwise (B = 32) scalar discretisation on a heavy-tailed
    synthetic Transformer weight matrix W in M_{512, 512}(R) containing realistic
    channel outliers (a known feature of trained self-attention projections).
    """
    rng = np.random.default_rng(2026)
    m, n = 512, 512
    # Base Gaussian entries N(0, 0.02^2) plus 0.5% outlier channels ~ 6x larger
    W = rng.normal(loc=0.0, scale=0.02, size=(m, n))
    outlier_cols = rng.choice(n, size=4, replace=False)
    W[:, outlier_cols] *= 8.5

    x_probe = rng.normal(loc=0.0, scale=1.0, size=(n, 32))
    y_exact = W @ x_probe
    norm_W = np.linalg.norm(W, ord="fro")
    norm_y = np.linalg.norm(y_exact, ord="fro")

    rows: List[Dict[str, Any]] = []
    for bits in [2, 3, 4, 6, 8]:
        for scheme, bsize, overhead_bits in [
            ("Global single scale", None, 0.0),
            ("Blockwise scale (B = 32)", 32, 16.0 / 32.0),
        ]:
            W_hat = quantise_symmetric(W, bits=bits, block_size=bsize)
            rel_fro = np.linalg.norm(W - W_hat, ord="fro") / norm_W
            rel_act = np.linalg.norm(y_exact - (W_hat @ x_probe), ord="fro") / norm_y
            eff_bits = bits + overhead_bits
            rows.append(
                {
                    "nominal_bits": bits,
                    "effective_bits_per_weight": round(eff_bits, 2),
                    "scheme": scheme,
                    "rel_frobenius_error": round(float(rel_fro), 6),
                    "rel_matvec_error": round(float(rel_act), 6),
                }
            )

    out_path = OUTPUT_DIR / "L02-quantisation-errors.csv"
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_path}")


def run_memory_budget_table() -> None:
    """
    Compute total system RAM required on a CPU laptop for parameter counts from
    0.5B to 14B across FP16 (16 bits), INT8 (8.5 effective bits) and Q4_K_M
    (4.65 effective bits), adding 2.2 GB OS/R/Python baseline + 0.55 GB KV-cache
    at context length t = 4096.
    """
    param_billions = [0.5, 1.5, 3.0, 4.0, 7.0, 8.0, 14.0]
    os_and_runtime_gb = 2.20
    precisions = [
        ("FP16 (16-bit float)", 16.0),
        ("Q8_0 (8-bit block)", 8.5),
        ("Q4_K_M (4-bit block)", 4.65),
    ]

    rows: List[Dict[str, Any]] = []
    for p_b in param_billions:
        # Prefix cache scales roughly linearly with model depth/width at t = 4096
        kv_cache_gb = round(0.12 + 0.07 * p_b, 3)
        for label, eff_bits in precisions:
            weights_gb = (p_b * 1e9 * (eff_bits / 8.0)) / (1024.0**3)
            total_gb = os_and_runtime_gb + kv_cache_gb + weights_gb
            rows.append(
                {
                    "params_billions": p_b,
                    "precision": label,
                    "effective_bits": eff_bits,
                    "weights_gb": round(weights_gb, 2),
                    "kv_cache_gb": round(kv_cache_gb, 2),
                    "os_overhead_gb": os_and_runtime_gb,
                    "total_ram_gb": round(total_gb, 2),
                    "fits_in_8gb": total_gb <= 7.6,
                }
            )

    out_path = OUTPUT_DIR / "L02-memory-budget.csv"
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_path}")


def run_low_rank_perturbation_demo() -> None:
    """
    Illustrate Eckart-Young-Mirsky best rank-r approximation of a parameter
    update Delta_W in M_{1024, 1024}(R) with rapidly decaying singular values
    (characteristic of task-specific fine-tuning updates W = W_0 + B A^T).
    """
    rng = np.random.default_rng(2026)
    d = 512
    U_orth, _ = np.linalg.qr(rng.normal(size=(d, d)))
    V_orth, _ = np.linalg.qr(rng.normal(size=(d, d)))
    # Power-law singular spectrum sigma_k = k^(-1.35) observed in task updates
    idx = np.arange(1, d + 1, dtype=np.float64)
    singular_vals = idx ** (-1.35)
    delta_W = (U_orth * singular_vals) @ V_orth.T
    total_energy = float(np.sum(singular_vals**2))
    full_params = d * d

    rows: List[Dict[str, Any]] = []
    for r in [1, 2, 4, 8, 16, 32, 64, 128]:
        captured_energy = float(np.sum(singular_vals[:r] ** 2)) / total_energy
        rel_fro_error = float(
            np.sqrt(max(0.0, 1.0 - captured_energy))
        )
        lora_params = r * (d + d)
        rows.append(
            {
                "rank_r": r,
                "trainable_params": lora_params,
                "full_matrix_params": full_params,
                "param_fraction_pct": round(100.0 * lora_params / full_params, 2),
                "spectral_energy_pct": round(100.0 * captured_energy, 2),
                "rel_frobenius_error": round(rel_fro_error, 5),
            }
        )

    out_path = OUTPUT_DIR / "L02-low-rank-budget.csv"
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_path}")


def query_ollama_model_size_mb(model: str) -> float:
    """
    Read the on-disk GGUF weight size in megabytes from `ollama list`.
    """
    try:
        out = subprocess.check_output(["ollama", "list"], text=True, timeout=10)
        for line in out.splitlines()[1:]:
            parts = line.split()
            if parts and parts[0] == model:
                # Format: NAME ID SIZE UNIT ...
                val = float(parts[2])
                unit = parts[3].upper()
                if unit == "GB":
                    return round(val * 1024.0, 1)
                return round(val, 1)
    except Exception:
        pass
    return 0.0


def run_live_cpu_benchmarks() -> None:
    """
    Benchmark small local 4-bit models via Ollama on this 7.8 GB RAM CPU VM
    (or load from deterministic cache in OUTPUT/cache/ when offline).
    """
    models = [
        ("qwen2.5:0.5b", 0.49),
        ("qwen2.5:1.5b", 1.54),
        ("llama3.2:3b", 3.21),
        ("qwen2.5-coder:3b", 3.09),
    ]

    # Schema for grammar-constrained epidemiological JSON extraction
    epi_schema = {
        "type": "object",
        "properties": {
            "location": {"type": "string"},
            "confirmed_cases": {"type": "integer"},
            "pf_cases": {"type": "integer"},
            "pv_cases": {"type": "integer"},
        },
        "required": ["location", "confirmed_cases", "pf_cases", "pv_cases"],
    }

    prompt_json = (
        "Extract the malaria counts into JSON from this report: "
        "'In Arba Minch Town during Epi Week 3 of 2023, 518 confirmed malaria "
        "cases were recorded, including 371 Plasmodium falciparum and 147 "
        "Plasmodium vivax infections.'"
    )
    prompt_code = (
        "Write a concise R function `sir_rhs(t, state, parms)` compatible with "
        "`deSolve::ode` for the deterministic SIR model dS = -beta*S*I/N, "
        "dI = beta*S*I/N - gamma*I, dR = gamma*I. Return code only."
    )

    rows: List[Dict[str, Any]] = []
    server_up = defs.ollama_server_available()

    for model_tag, params_b in models:
        # Warmup call if live server is running so model load latency is separated
        if server_up:
            try:
                defs.ollama_chat(
                    model=model_tag,
                    user_prompt="Reply with the single word OK.",
                    num_predict=8,
                    use_cache=True,
                    cache_namespace="L02-warmup",
                )
            except Exception as exc:
                print(f"Warmup warning for {model_tag}: {exc}")

        res_json = defs.ollama_chat(
            model=model_tag,
            user_prompt=prompt_json,
            json_schema=epi_schema,
            num_predict=128,
            use_cache=True,
            cache_namespace="L02-bench-json",
        )
        res_code = defs.ollama_chat(
            model=model_tag,
            user_prompt=prompt_code,
            num_predict=220,
            use_cache=True,
            cache_namespace="L02-bench-code",
        )

        # Deterministically verify extracted JSON numbers against ground truth
        json_exact = False
        try:
            parsed = json.loads(res_json["content"])
            json_exact = (
                int(parsed.get("confirmed_cases", -1)) == 518
                and int(parsed.get("pf_cases", -1)) == 371
                and int(parsed.get("pv_cases", -1)) == 147
            )
        except Exception:
            json_exact = False

        code_text = res_code["content"]
        code_valid = ("list(" in code_text) and ("beta" in code_text) and ("gamma" in code_text)

        disk_mb = query_ollama_model_size_mb(model_tag)
        if disk_mb <= 0.0:
            # Fallback to measured GGUF Q4_K_M sizes when running offline from cache
            fallback_mb = {
                "qwen2.5:0.5b": 397.8,
                "qwen2.5:1.5b": 986.0,
                "llama3.2:3b": 2019.3,
                "qwen2.5-coder:3b": 1929.8,
            }
            disk_mb = fallback_mb.get(model_tag, round(params_b * 620.0, 1))

        mean_decode = 0.5 * (
            float(res_json["decode_tok_per_sec"]) + float(res_code["decode_tok_per_sec"])
        )
        mean_prefill = 0.5 * (
            float(res_json["prefill_tok_per_sec"]) + float(res_code["prefill_tok_per_sec"])
        )

        rows.append(
            {
                "model": model_tag,
                "params_billions": params_b,
                "gguf_size_mb": disk_mb,
                "prefill_tok_per_sec": round(mean_prefill, 2),
                "decode_tok_per_sec": round(mean_decode, 2),
                "json_wall_sec": res_json["wall_seconds"],
                "code_wall_sec": res_code["wall_seconds"],
                "json_exact_match": json_exact,
                "r_ode_structure_ok": code_valid,
            }
        )

    out_path = OUTPUT_DIR / "L02-cpu-benchmarks.csv"
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_quantisation_experiment()
    run_memory_budget_table()
    run_low_rank_perturbation_demo()
    run_live_cpu_benchmarks()
