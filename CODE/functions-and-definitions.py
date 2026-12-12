"""
Shared Python definitions, centralised baseline parameters (get_base_p),
deterministic SHA-256 disk caching in OUTPUT/cache/, local Ollama HTTP clients
and unit-sphere retrieval for the 2026 Arba Minch course.

Every model response is cached by a cryptographic hash of (provider, model,
prompt, system_prompt, temperature, json_schema). Once pre-computed, all course
scripts execute offline in Arba Minch with zero network or server dependencies.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests


REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "OUTPUT" / "cache"
OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")


def get_base_p() -> Dict[str, float]:
    """
    Return centralised baseline parameters as a dictionary so default biological
    and numerical constants are never hardcoded across individual Python scripts.
    """
    return {
        # Reference Arba Minch catchment population (Dana et al., 2026; PMC11921638)
        "N_arba_minch": 192_043.0,
        # Demographic turnover for Ethiopia (World Bank 2024: ~31.47 and ~6.20 per 1000/yr)
        "birth_rate_per_day": 31.47 / (1000.0 * 365.0),
        "death_rate_per_day": 6.20 / (1000.0 * 365.0),
        # Baseline SIR / SEIR outbreak test parameters (small community cluster)
        "N_cluster": 1_000.0,
        "I0_cluster": 8.0,
        "beta_sir": 0.42,
        "gamma_sir": 0.14,
        "t_end_cluster": 70.0,
        # Water-borne cholera SVIWR parameters (Codeco-type with oral vaccination)
        "mu_human": 1.0 / (66.0 * 365.0),
        "beta_direct": 0.08,
        "beta_water": 0.35,
        "gamma_cholera": 0.20,
        "xi_shedding": 1.2,
        "delta_pathogen": 0.33,
        "kappa_half_sat": 100_000.0,
        "nu_vacc": 0.004,
        "omega_waning": 1.0 / (3.0 * 365.0),
        # Seasonal forcing parameters for Southern Ethiopia bimodal malaria
        "gamma_malaria": 1.0 / 21.0,
        "sigma_malaria": 1.0 / 12.0,
        "waning_malaria": 1.0 / 180.0,
        "reporting_fraction": 0.22,
    }


def compute_cache_key(payload: Dict[str, Any]) -> str:
    """
    Map an arbitrary request dictionary deterministically to a 64-character
    hexadecimal SHA-256 digest by serialising keys in canonical sorted order.
    """
    canonical_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def load_or_compute_cached(
    cache_namespace: str,
    request_payload: Dict[str, Any],
    compute_fn,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """
    Return a cached JSON record from OUTPUT/cache/<namespace>-<hash[:16]>.json
    if available; otherwise evaluate compute_fn(), persist the result to disk
    and return it.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = compute_cache_key(request_payload)
    safe_ns = cache_namespace.replace("_", "-")
    cache_path = CACHE_DIR / f"{safe_ns}-{digest[:16]}.json"

    if cache_path.exists() and not force_refresh:
        with cache_path.open("r", encoding="utf-8") as fh:
            cached_record = json.load(fh)
        cached_record["from_cache"] = True
        return cached_record

    fresh_record = compute_fn()
    fresh_record["cache_key"] = digest[:16]
    fresh_record["from_cache"] = False
    with cache_path.open("w", encoding="utf-8") as fh:
        json.dump(fresh_record, fh, indent=2, ensure_ascii=False)
    return fresh_record


def ollama_server_available(timeout_sec: float = 2.0) -> bool:
    """
    Check whether a local Ollama HTTP server is listening on localhost:11434.
    """
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout_sec)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def ollama_chat(
    model: str,
    user_prompt: str,
    system_prompt: str = "You are a precise mathematical modelling assistant.",
    temperature: float = 0.0,
    json_schema: Optional[Dict[str, Any]] = None,
    num_ctx: int = 2048,
    num_predict: int = 512,
    use_cache: bool = True,
    cache_namespace: str = "ollama-chat",
) -> Dict[str, Any]:
    """
    Send a chat completion request to a local Ollama model.

    Mathematical note on parameters:
    - temperature = 0.0 selects greedy argmax decoding on the simplex.
    - json_schema passes a formal JSON Schema grammar so the local engine masks
      out vocabulary symbols that would violate the context-free grammar prior
      to Boltzmann-Gibbs normalisation.
    - num_ctx bounds the prefix buffer length t, bounding KV-cache RAM on 8 GB
      student laptops.
    """
    request_payload: Dict[str, Any] = {
        "provider": "ollama",
        "model": model,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "temperature": temperature,
        "json_schema": json_schema,
        "num_ctx": num_ctx,
        "num_predict": num_predict,
    }

    def _invoke() -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "seed": 2026,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
            },
        }
        if json_schema is not None:
            body["format"] = json_schema

        t0 = time.perf_counter()
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=body,
            timeout=300,
        )
        resp.raise_for_status()
        elapsed_sec = time.perf_counter() - t0
        raw = resp.json()

        eval_count = int(raw.get("eval_count", 0))
        eval_duration_ns = int(raw.get("eval_duration", 0))
        prompt_eval_count = int(raw.get("prompt_eval_count", 0))
        prompt_eval_ns = int(raw.get("prompt_eval_duration", 0))

        tok_per_sec = (
            eval_count / (eval_duration_ns * 1e-9)
            if eval_duration_ns > 0
            else 0.0
        )
        prefill_tok_per_sec = (
            prompt_eval_count / (prompt_eval_ns * 1e-9)
            if prompt_eval_ns > 0
            else 0.0
        )

        return {
            "model": model,
            "content": raw["message"]["content"],
            "wall_seconds": round(elapsed_sec, 4),
            "prompt_tokens": prompt_eval_count,
            "output_tokens": eval_count,
            "prefill_tok_per_sec": round(prefill_tok_per_sec, 2),
            "decode_tok_per_sec": round(tok_per_sec, 2),
        }

    if use_cache:
        return load_or_compute_cached(cache_namespace, request_payload, _invoke)
    return _invoke()


def ollama_embed(
    texts: List[str],
    model: str = "nomic-embed-text",
    use_cache: bool = True,
    cache_namespace: str = "ollama-embed",
) -> np.ndarray:
    """
    Map a list of M strings to an l2-normalised matrix U in M_{M, d}(R) whose
    rows lie on the Euclidean unit sphere S^{d-1}. Pairwise cosine similarity
    between a corpus matrix U and a unit query vector q_hat then reduces to the
    matrix-vector inner product s = U @ q_hat.
    """
    request_payload = {
        "provider": "ollama-embed",
        "model": model,
        "texts": texts,
    }

    def _invoke() -> Dict[str, Any]:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": model, "input": texts},
            timeout=180,
        )
        resp.raise_for_status()
        data = resp.json()
        return {"model": model, "embeddings": data["embeddings"]}

    record = (
        load_or_compute_cached(cache_namespace, request_payload, _invoke)
        if use_cache
        else _invoke()
    )
    mat = np.asarray(record["embeddings"], dtype=np.float64)
    # Normalise each row u_i to unit Euclidean norm u_i / ||u_i||_2.
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return mat / norms


def unit_sphere_retrieve(
    corpus_matrix: np.ndarray,
    query_vector: np.ndarray,
    top_k: int = 3,
) -> List[Tuple[int, float]]:
    """
    Rank M unit-norm document vectors (rows of corpus_matrix in M_{M, d}(R))
    against a unit-norm query_vector in R^d via the inner product U @ q_hat.
    Returns (row_index, inner_product) pairs in descending order.
    """
    q_unit = np.asarray(query_vector, dtype=np.float64).ravel()
    q_norm = np.linalg.norm(q_unit)
    if q_norm > 0.0:
        q_unit = q_unit / q_norm
    scores = corpus_matrix @ q_unit
    order = np.argsort(-scores)[:top_k]
    return [(int(idx), float(scores[idx])) for idx in order]
