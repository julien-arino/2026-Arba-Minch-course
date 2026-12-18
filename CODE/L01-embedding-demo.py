"""
Lecture 1 companion script in Python: train a 2x6 token embedding matrix E on
the synthetic SIS epidemic corpus DATA/L01-toy-sis-corpus.txt by full-batch
gradient descent on next-token cross-entropy.

Run from the repository root:
    python3 -B CODE/L01-embedding-demo.py
"""

import csv
import importlib.util
from pathlib import Path


def _load_shared():
    mod_path = Path(__file__).resolve().parent / "functions-and-definitions.py"
    spec = importlib.util.spec_from_file_location("functions_and_definitions", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    shared = _load_shared()
    output_dir = shared.REPO_ROOT / "OUTPUT"
    output_dir.mkdir(parents=True, exist_ok=True)

    p = shared.get_base_p()
    corpus_path = shared.REPO_ROOT / "DATA" / "L01-toy-sis-corpus.txt"
    corpus_lines = corpus_path.read_text(encoding="utf-8").splitlines()

    fit = shared.train_toy_embedding_gd(
        corpus_lines=corpus_lines,
        vocab=p["emb_vocab"],
        E0=p["emb_E0"],
        W0=p["emb_W0"],
        step_size=p["emb_step_size"],
        n_steps=p["emb_steps"],
    )

    trace_path = output_dir / "L01-toy-embedding-trace.csv"
    with trace_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["iteration", "cross_entropy"])
        for step_idx, val in enumerate(fit["loss_history"]):
            writer.writerow([step_idx, round(float(val), 6)])

    mat_path = output_dir / "L01-toy-embedding-matrix.csv"
    with mat_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["token_id", "token", "e0_coord1", "e0_coord2", "e_coord1", "e_coord2"])
        for idx, tok in enumerate(p["emb_vocab"]):
            writer.writerow(
                [
                    idx + 1,
                    tok,
                    round(float(p["emb_E0"][0, idx]), 4),
                    round(float(p["emb_E0"][1, idx]), 4),
                    round(float(fit["E"][0, idx]), 4),
                    round(float(fit["E"][1, idx]), 4),
                ]
            )

    print(
        f"Trained 2x6 embedding matrix E in Python on {len(fit['pairs'])} pairs: "
        f"loss {fit['loss_history'][0]:.4f} -> {fit['loss_history'][-1]:.4f}"
    )
    for idx, tok in enumerate(p["emb_vocab"]):
        print(f"  t={idx + 1} ({tok:8s}): ({fit['E'][0, idx]:+.4f}, {fit['E'][1, idx]:+.4f})")


if __name__ == "__main__":
    main()
