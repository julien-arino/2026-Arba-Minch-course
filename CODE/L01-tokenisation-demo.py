"""
Lecture 1 companion script: finite-alphabet byte-pair subword compression and
cross-script sequence length comparison (English, French, Amharic Fidäl, LaTeX
ODE equations and numerical strings).

Run from the repository root:
    python3 CODE/L01-tokenisation-demo.py
"""

from collections import Counter
import csv
from pathlib import Path
try:
    import tiktoken
except ImportError:
    tiktoken = None


def toy_byte_pair_merges(text: str, num_merges: int = 6):
    """
    Minimal, dependency-free illustration of Gage's (1994) byte-pair compression
    algorithm starting from raw UTF-8 byte integers in {0, ..., 255}.

    At each step we count all adjacent symbol pairs (s_k, s_{k+1}), replace
    every occurrence of the most frequent pair with a newly minted symbol index
    256 + step and record the resulting sequence compression.
    """
    sequence = list(text.encode("utf-8"))
    next_symbol_id = 256
    history = [(0, len(sequence), None)]

    for step in range(1, num_merges + 1):
        if len(sequence) < 2:
            break
        pair_counts = Counter(zip(sequence[:-1], sequence[1:]))
        best_pair, best_freq = pair_counts.most_common(1)[0]
        if best_freq < 2:
            break

        # Greedily replace non-overlapping occurrences of best_pair
        merged = []
        idx = 0
        while idx < len(sequence):
            if idx < len(sequence) - 1 and (sequence[idx], sequence[idx + 1]) == best_pair:
                merged.append(next_symbol_id)
                idx += 2
            else:
                merged.append(sequence[idx])
                idx += 1

        sequence = merged
        history.append((step, len(sequence), best_pair))
        next_symbol_id += 1

    return history


def main():
    output_dir = Path("OUTPUT")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run the pedagogical Gage (1994) byte-pair merge trace first (pure Python, zero network needed)
    bpe_trace = toy_byte_pair_merges("malaria model in arba minch, malaria model", num_merges=6)
    bpe_path = output_dir / "L01-bpe-merge-trace.csv"
    with bpe_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["merge_step", "sequence_length", "merged_pair"])
        for step, seq_len, pair in bpe_trace:
            writer.writerow([step, seq_len, "" if pair is None else f"{pair[0]}+{pair[1]}"])

    if tiktoken is None:
        print("tiktoken is not installed; kept pre-computed subword CSVs in OUTPUT/.")
        return

    # Load modern subword alphabets (V = 200,000 and V = 100,256) if cached or online
    try:
        enc_200k = tiktoken.get_encoding("o200k_base")
        enc_100k = tiktoken.get_encoding("cl100k_base")
    except Exception as exc:
        print(f"Offline mode ({exc}); kept pre-computed subword CSVs in OUTPUT/.")
        return

    # Parallel inputs expressing equivalent epidemiological and mathematical content
    samples = [
        (
            "English prose",
            "Confirmed malaria cases in Arba Minch rose sharply after the rainy season.",
        ),
        (
            "French prose",
            "Les cas confirmés de paludisme à Arba Minch ont fortement augmenté après la saison des pluies.",
        ),
        (
            "Amharic (Fidäl)",
            "በአርባ ምንጭ ከክረምት ወቅት በኋላ የተረጋገጡ የወባ ታማሚዎች ቁጥር በከፍተኛ ሁኔታ ጨምሯል።",
        ),
        (
            "LaTeX SIR ODE",
            r"\frac{dI}{dt} = \beta \frac{S I}{N} - \gamma I, \quad \mathcal{R}_0 = \frac{\beta}{\gamma}",
        ),
        (
            "Numeric parameters",
            "N = 128543, I(0) = 17, beta = 0.428571, gamma = 0.142857",
        ),
    ]

    summary_rows = []
    piece_rows = []

    for label, text in samples:
        utf8_bytes = len(text.encode("utf-8"))
        char_count = len(text)
        ids_200k = enc_200k.encode(text)
        ids_100k = enc_100k.encode(text)

        summary_rows.append(
            {
                "category": label,
                "characters": char_count,
                "utf8_bytes": utf8_bytes,
                "subwords_v100k": len(ids_100k),
                "subwords_v200k": len(ids_200k),
                "subwords_per_char_v200k": round(len(ids_200k) / char_count, 3),
            }
        )

        # Decode individual subword pieces (using UTF-8 replacement for partial-byte tokens)
        for pos, token_id in enumerate(ids_200k, start=1):
            raw_bytes = enc_200k.decode_single_token_bytes(token_id)
            readable_piece = raw_bytes.decode("utf-8", errors="replace")
            piece_rows.append(
                {
                    "category": label,
                    "position": pos,
                    "symbol_id": token_id,
                    "byte_length": len(raw_bytes),
                    "decoded_piece": readable_piece,
                }
            )

    summary_path = output_dir / "L01-tokenisation-summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "category",
                "characters",
                "utf8_bytes",
                "subwords_v100k",
                "subwords_v200k",
                "subwords_per_char_v200k",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    pieces_path = output_dir / "L01-tokenisation-pieces.csv"
    with pieces_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["category", "position", "symbol_id", "byte_length", "decoded_piece"],
        )
        writer.writeheader()
        writer.writerows(piece_rows)

    print("Saved Lecture 1 subword compression tables in OUTPUT/.")


if __name__ == "__main__":
    main()
