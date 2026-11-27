"""
Lecture 3 (Case Study 2): contrasting ungrounded zero-shot parameter lookup
against unit-sphere retrieval-grounded extraction with verbatim evidence and
explicit dimensional normalisation to per-day ODE rates.

Run from the repository root:
    python3 CODE/L03-local-rag-parameters.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "DATA"
OUTPUT_DIR = REPO_ROOT / "OUTPUT"

_spec = importlib.util.spec_from_file_location(
    "llm_helpers", REPO_ROOT / "CODE" / "llm-helpers.py"
)
assert _spec is not None and _spec.loader is not None
llm_helpers = importlib.util.module_from_spec(_spec)
sys.modules["llm_helpers"] = llm_helpers
_spec.loader.exec_module(llm_helpers)


PARAM_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "parameter_name": {"type": "string"},
        "reported_value": {"type": "number"},
        "reported_units": {"type": "string"},
        "source_doc_id": {"type": "string"},
        "verbatim_quote": {"type": "string"},
    },
    "required": [
        "parameter_name",
        "reported_value",
        "reported_units",
        "source_doc_id",
        "verbatim_quote",
    ],
}


def normalise_to_daily_rate(val: float, units: str, param_symbol: str) -> float:
    """
    Deterministic dimensional conversion in Python (never delegated to prose):
      - 'per 1,000 per year' -> val / (1000 * 365) day^-1
      - 'days' (mean residence duration) -> 1 / val day^-1
      - 'per day' or dimensionless -> val
    """
    u = units.lower()
    if "1,000" in u or "1000" in u:
        if "year" in u or "yr" in u:
            return val / (1000.0 * 365.0)
        return val / 1000.0
    if param_symbol in {"sigma_M", "sigma_H", "gamma_H"} and (
        "day" in u and "per" not in u and "/day" not in u and "day^-1" not in u
    ):
        return 1.0 / val if val > 0 else 0.0
    return val


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    corpus: List[Dict[str, str]] = json.loads(
        (DATA_DIR / "ethiopia-literature-passages.json").read_text(encoding="utf-8")
    )
    corpus_by_id = {d["doc_id"]: d for d in corpus}

    # 1. Ungrounded zero-shot prompt illustrating citation/number fabrication risk
    zeroshot_prompt = (
        "Give the exact number of confirmed malaria cases, P. falciparum percentage "
        "and DOI for the 2022-2023 Arba Minch Town malaria outbreak investigation, "
        "plus Arba Minch Town's catchment population."
    )
    zeroshot_reply = llm_helpers.ollama_chat(
        model="llama3.2:3b",
        user_prompt=zeroshot_prompt,
        system_prompt="Answer concisely with numbers and DOI.",
        temperature=0.0,
        num_predict=180,
        use_cache=True,
        cache_namespace="L03-zeroshot-audit",
    )

    # 2. Embed corpus onto unit sphere S^{767} using nomic-embed-text
    doc_texts = [f"{d['topic']}: {d['passage']}" for d in corpus]
    U_corpus = llm_helpers.ollama_embed(
        doc_texts,
        model="nomic-embed-text",
        use_cache=True,
        cache_namespace="L03-param-corpus",
    )

    parameter_specs = [
        (
            "N_H",
            "Estimated human catchment population of Arba Minch Town at Secha Health Centre",
            "persons",
        ),
        (
            "pf_share",
            "Percentage of confirmed malaria cases in Arba Minch Town caused by Plasmodium falciparum",
            "percent",
        ),
        (
            "mu_M",
            "Daily adult female mortality rate mu_M of Anopheles arabiensis near Arba Minch (midpoint of 0.09 to 0.13 per day)",
            "per day",
        ),
        (
            "sigma_M",
            "Extrinsic sporogonic incubation period in days of Plasmodium falciparum in Anopheles arabiensis (midpoint 11 days)",
            "days",
        ),
        (
            "gamma_C",
            "Symptomatic cholera recovery rate gamma_C per day in water-borne SIWR models (midpoint of 0.14 to 0.25 per day)",
            "per day",
        ),
        (
            "b_ETH",
            "Ethiopia 2024 crude birth rate per 1,000 population per year from World Bank",
            "per 1,000 per year",
        ),
    ]

    q_vecs = llm_helpers.ollama_embed(
        [spec[1] for spec in parameter_specs],
        model="nomic-embed-text",
        use_cache=True,
        cache_namespace="L03-param-queries",
    )

    table_rows: List[Dict[str, Any]] = []
    for idx, (symbol, query_desc, canonical_units) in enumerate(parameter_specs):
        top_hits = llm_helpers.unit_sphere_retrieve(U_corpus, q_vecs[idx], top_k=1)
        best_idx, sim_score = top_hits[0]
        doc = corpus[best_idx]

        extract_prompt = (
            f"Source ID: {doc['doc_id']}\n"
            f"Passage: {doc['passage']}\n\n"
            f"Target parameter ({symbol}): {query_desc}.\n"
            "Extract the numerical value (use the midpoint if a range is stated), "
            "its units, the exact Source ID and a short verbatim phrase copied "
            "directly from the passage."
        )
        res = llm_helpers.ollama_chat(
            model="qwen2.5:1.5b",
            user_prompt=extract_prompt,
            system_prompt="Extract strictly from the supplied passage into JSON.",
            temperature=0.0,
            json_schema=PARAM_SCHEMA,
            num_predict=180,
            use_cache=True,
            cache_namespace=f"L03-param-{symbol}",
        )
        parsed = json.loads(res["content"])
        val = float(parsed["reported_value"])
        ode_val = normalise_to_daily_rate(val, canonical_units, symbol)

        quote_clean = parsed["verbatim_quote"].strip()
        src_doc = corpus_by_id.get(parsed["source_doc_id"], doc)
        # Deterministic provenance check: verify quote words appear in source passage
        quote_in_passage = quote_clean.lower()[:24] in src_doc["passage"].lower()

        table_rows.append(
            {
                "symbol": symbol,
                "reported_value": round(val, 4),
                "reported_units": canonical_units,
                "daily_ode_value": f"{ode_val:.6g}",
                "source_doc_id": src_doc["doc_id"],
                "inner_product": round(sim_score, 3),
                "quote_verified": quote_in_passage,
                "verbatim_quote": quote_clean[:85],
            }
        )

    csv_path = OUTPUT_DIR / "L03-grounded-parameter-table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)

    audit_json = OUTPUT_DIR / "L03-zeroshot-vs-rag-audit.json"
    with audit_json.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "zeroshot_prompt": zeroshot_prompt,
                "zeroshot_ungrounded_response": zeroshot_reply["content"],
                "ground_truth_pmc12797795": {
                    "confirmed_cases": 5181,
                    "pf_pct": 71.0,
                    "doi": "10.1186/s12936-025-05714-x",
                    "arba_minch_population": 192043,
                },
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Wrote {csv_path} and {audit_json}")


if __name__ == "__main__":
    main()
