"""
Lecture 2 companion script: minimal local retrieval-augmented generation (RAG)
formulated cleanly as l2-normalised inner-product search on the unit sphere
S^{d-1}, with zero vector-database dependencies.

Run all four benchmark queries (writes CSV + JSON in OUTPUT/):
    python3 CODE/L02-minimal-local-rag.py

Run a single interactive query locally via Ollama or via a remote free API:
    python3 CODE/L02-minimal-local-rag.py --provider ollama --query-id Q2
    python3 CODE/L02-minimal-local-rag.py --provider groq --query-id Q3
    python3 CODE/L02-minimal-local-rag.py --provider ollama --query "What is Ethiopia's 2024 crude birth rate?"
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

PRESET_QUERIES: List[Tuple[str, str]] = [
    (
        "Q1-ArbaMinch-species",
        "What proportion of confirmed malaria cases in Arba Minch Town were Plasmodium falciparum versus Plasmodium vivax?",
    ),
    (
        "Q2-Vector-mortality",
        "What is the dominant Anopheles mosquito vector near Arba Minch and its daily mortality and extrinsic incubation period?",
    ),
    (
        "Q3-Cholera-decay",
        "What aquatic decay rate delta_W and human recovery rate gamma_C describe Vibrio cholerae in water-borne SIWR models for Ethiopia?",
    ),
    (
        "Q4-ETH-birth-rate",
        "What is Ethiopia's 2024 crude birth rate and how do we convert per 1,000 per year into a daily per-capita ODE rate?",
    ),
]

RAG_SYSTEM_PROMPT = (
    "You are a careful mathematical epidemiologist. Quote numbers and "
    "units strictly from the supplied passages; never invent values."
)


def build_grounded_prompt(corpus: List[Dict[str, str]], ranked: List[Tuple[int, float]], q_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    context_blocks: List[str] = []
    top_sources: List[Dict[str, Any]] = []
    for idx, score in ranked:
        doc = corpus[idx]
        top_sources.append({"doc_id": doc["doc_id"], "score": round(score, 4)})
        context_blocks.append(f"[{doc['doc_id']}] ({doc['citation']})\n{doc['passage']}")
    prompt = (
        "Answer the modelling question using ONLY the numbered source passages "
        "below. Cite the bracketed source ID and state physical units explicitly.\n\n"
        + "\n\n".join(context_blocks)
        + f"\n\nQuestion: {q_text}"
    )
    return prompt, top_sources


def answer_grounded_prompt(provider: str, grounded_prompt: str) -> Tuple[str, str]:
    if provider == "ollama":
        reply = defs.ollama_chat(
            model="llama3.2:3b",
            user_prompt=grounded_prompt,
            system_prompt=RAG_SYSTEM_PROMPT,
            temperature=0.0,
            num_predict=200,
            use_cache=True,
            cache_namespace="L02-rag-answers",
        )
        return "llama3.2:3b", str(reply["content"])
    cfg = defs.OPENAI_COMPAT_PROVIDERS[provider]
    content = defs.call_openai_compat_chat(
        provider=provider,
        prompt=grounded_prompt,
        system=RAG_SYSTEM_PROMPT,
        temperature=0.0,
    )
    return str(cfg["model"]), content


def resolve_preset_index(query_id: Optional[str], query_text: Optional[str]) -> Optional[int]:
    if query_id:
        prefix = query_id.strip().lower()
        for idx, (qid, _) in enumerate(PRESET_QUERIES):
            if qid.lower() == prefix or qid.lower().startswith(prefix + "-"):
                return idx
        raise ValueError(f"Unknown --query-id '{query_id}'. Expected Q1, Q2, Q3 or Q4.")
    if query_text:
        norm = query_text.strip().lower()
        for idx, (_, qstr) in enumerate(PRESET_QUERIES):
            if qstr.lower() == norm:
                return idx
        if not defs.ollama_server_available():
            for idx, kws in enumerate([("falciparum", "vivax"), ("anopheles", "mortality"), ("delta_w", "cholera"), ("birth", "365")]):
                if any(k in norm for k in kws):
                    return idx
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Unit-sphere local RAG over curated Ethiopian sources.")
    parser.add_argument("--provider", choices=list(defs.OPENAI_COMPAT_PROVIDERS.keys()), default="ollama")
    parser.add_argument("--query-id", default=None, help="Preset query ID (Q1, Q2, Q3 or Q4).")
    parser.add_argument("--query", default=None, help="Custom epidemiological question to embed and answer.")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    corpus_path = DATA_DIR / "ethiopia-literature-passages.json"
    with corpus_path.open("r", encoding="utf-8") as fh:
        corpus: List[Dict[str, str]] = json.load(fh)

    doc_ids = [item["doc_id"] for item in corpus]
    doc_texts = [f"{item['topic']}: {item['passage']}" for item in corpus]
    U_corpus = defs.ollama_embed(
        doc_texts,
        model="nomic-embed-text",
        use_cache=True,
        cache_namespace="L02-rag-corpus",
    )
    assert np.allclose(np.linalg.norm(U_corpus, axis=1), 1.0, atol=1e-6)

    # Single-query CLI mode for live terminal demonstrations
    if args.query_id is not None or args.query is not None:
        preset_idx = resolve_preset_index(args.query_id, args.query)
        if preset_idx is not None:
            Q_mat = defs.ollama_embed(
                [q[1] for q in PRESET_QUERIES],
                model="nomic-embed-text",
                use_cache=True,
                cache_namespace="L02-rag-queries",
            )
            q_label, q_text = PRESET_QUERIES[preset_idx]
            q_vec = Q_mat[preset_idx]
        else:
            assert args.query is not None
            q_label, q_text = "custom", args.query.strip()
            q_vec = defs.ollama_embed(
                [q_text],
                model="nomic-embed-text",
                use_cache=True,
                cache_namespace="L02-rag-custom",
            )[0]

        ranked = defs.unit_sphere_retrieve(U_corpus, q_vec, top_k=2)
        grounded_prompt, top_sources = build_grounded_prompt(corpus, ranked, q_text)
        model_used, answer_text = answer_grounded_prompt(args.provider, grounded_prompt)
        print(f"Query [{q_label}]: {q_text}")
        for rank_k, src in enumerate(top_sources, start=1):
            print(f"  Top-{rank_k} on S^{U_corpus.shape[1]-1}: score = {src['score']:.4f} | {src['doc_id']}")
        print(f"Answer ({args.provider} / {model_used}):\n{answer_text}")
        return

    # Default batch mode: evaluate all four benchmark queries and save CSV + JSON
    query_labels = [q[0] for q in PRESET_QUERIES]
    query_strings = [q[1] for q in PRESET_QUERIES]
    Q_mat = defs.ollama_embed(
        query_strings,
        model="nomic-embed-text",
        use_cache=True,
        cache_namespace="L02-rag-queries",
    )
    sim_matrix = U_corpus @ Q_mat.T

    sim_csv_path = OUTPUT_DIR / "L02-rag-similarity-matrix.csv"
    with sim_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["doc_id", "query_id", "inner_product"])
        writer.writeheader()
        for i, d_id in enumerate(doc_ids):
            for j, q_id in enumerate(query_labels):
                writer.writerow(
                    {
                        "doc_id": d_id,
                        "query_id": q_id,
                        "inner_product": round(float(sim_matrix[i, j]), 4),
                    }
                )
    print(f"Wrote {sim_csv_path} (embedding dimension d = {U_corpus.shape[1]})")

    grounded_records: List[Dict[str, Any]] = []
    for j, (q_id, q_text) in enumerate(PRESET_QUERIES):
        ranked = defs.unit_sphere_retrieve(U_corpus, Q_mat[j], top_k=2)
        grounded_prompt, top_sources = build_grounded_prompt(corpus, ranked, q_text)
        _, answer_text = answer_grounded_prompt(args.provider, grounded_prompt)
        grounded_records.append(
            {
                "query_id": q_id,
                "question": q_text,
                "retrieved_sources": top_sources,
                "answer": answer_text,
            }
        )

    ans_path = OUTPUT_DIR / "L02-rag-grounded-answers.json"
    with ans_path.open("w", encoding="utf-8") as fh:
        json.dump(grounded_records, fh, indent=2, ensure_ascii=False)
    print(f"Wrote {ans_path}")


if __name__ == "__main__":
    main()
