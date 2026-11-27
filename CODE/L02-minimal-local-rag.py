"""
Lecture 2 companion script: minimal local retrieval-augmented generation (RAG)
formulated cleanly as l2-normalised inner-product search on the unit sphere
S^{d-1}, with zero vector-database dependencies.

Uses `nomic-embed-text` (d = 768) and `llama3.2:3b` via Ollama, caching all
embeddings and completions in OUTPUT/cache/ so the script runs offline.

Run from the repository root:
    python3 CODE/L02-minimal-local-rag.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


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


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load curated Ethiopian malaria, cholera and World Bank passages
    corpus_path = DATA_DIR / "ethiopia-literature-passages.json"
    with corpus_path.open("r", encoding="utf-8") as fh:
        corpus: List[Dict[str, str]] = json.load(fh)

    doc_ids = [item["doc_id"] for item in corpus]
    doc_texts = [f"{item['topic']}: {item['passage']}" for item in corpus]

    # 2. Embed the M = 6 passages onto the unit sphere S^{d-1} in R^d
    U_corpus = llm_helpers.ollama_embed(
        doc_texts,
        model="nomic-embed-text",
        use_cache=True,
        cache_namespace="L02-rag-corpus",
    )
    # Verify unit Euclidean norm ||u_i||_2 = 1 for every row
    row_norms = np.linalg.norm(U_corpus, axis=1)
    assert np.allclose(row_norms, 1.0, atol=1e-6)

    # 3. Four concrete mathematical epidemiology queries
    queries = [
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

    query_labels = [q[0] for q in queries]
    query_strings = [q[1] for q in queries]
    Q_mat = llm_helpers.ollama_embed(
        query_strings,
        model="nomic-embed-text",
        use_cache=True,
        cache_namespace="L02-rag-queries",
    )

    # 4. Pairwise cosine similarity matrix S = U_corpus @ Q_mat^T in M_{M, K}(R)
    sim_matrix = U_corpus @ Q_mat.T

    sim_csv_path = OUTPUT_DIR / "L02-rag-similarity-matrix.csv"
    with sim_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["doc_id", "query_id", "inner_product"]
        )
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

    # 5. Retrieve top-2 passages per query and generate a grounded answer
    grounded_records: List[Dict[str, Any]] = []
    for j, (q_id, q_text) in enumerate(queries):
        ranked = llm_helpers.unit_sphere_retrieve(U_corpus, Q_mat[j], top_k=2)
        context_blocks = []
        top_sources = []
        for idx, score in ranked:
            doc = corpus[idx]
            top_sources.append({"doc_id": doc["doc_id"], "score": round(score, 4)})
            context_blocks.append(
                f"[{doc['doc_id']}] ({doc['citation']})\n{doc['passage']}"
            )

        grounded_prompt = (
            "Answer the modelling question using ONLY the numbered source passages "
            "below. Cite the bracketed source ID and state physical units explicitly.\n\n"
            + "\n\n".join(context_blocks)
            + f"\n\nQuestion: {q_text}"
        )

        reply = llm_helpers.ollama_chat(
            model="llama3.2:3b",
            user_prompt=grounded_prompt,
            system_prompt=(
                "You are a careful mathematical epidemiologist. Quote numbers and "
                "units strictly from the supplied passages; never invent values."
            ),
            temperature=0.0,
            num_predict=200,
            use_cache=True,
            cache_namespace="L02-rag-answers",
        )
        grounded_records.append(
            {
                "query_id": q_id,
                "question": q_text,
                "retrieved_sources": top_sources,
                "answer": reply["content"],
            }
        )

    ans_path = OUTPUT_DIR / "L02-rag-grounded-answers.json"
    with ans_path.open("w", encoding="utf-8") as fh:
        json.dump(grounded_records, fh, indent=2, ensure_ascii=False)
    print(f"Wrote {ans_path}")


if __name__ == "__main__":
    main()
