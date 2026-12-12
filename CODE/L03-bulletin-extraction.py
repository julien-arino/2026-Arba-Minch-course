"""
Lecture 3 (Case Study 1): turning semi-structured Arba Minch Town weekly
malaria surveillance bulletins into a tidy CSV table via automaton-masked
local LLM extraction, followed by deterministic conservation-law auditing.

Run from the repository root:
    python3 CODE/L03-bulletin-extraction.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List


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


# Formal JSON Schema compiled into a pushdown automaton by Ollama during decoding
BULLETIN_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "epi_week": {"type": "integer", "enum": list(range(1, 54))},
        "week_end_iso": {"type": "string"},
        "tested": {"type": "integer"},
        "confirmed_cases": {"type": "integer"},
        "pf_cases": {"type": "integer"},
        "pv_cases": {"type": "integer"},
        "cumulative_cases": {"type": "integer"},
        "severe_admissions": {"type": "integer"},
        "deaths": {"type": "integer"},
    },
    "required": [
        "epi_week",
        "week_end_iso",
        "tested",
        "confirmed_cases",
        "pf_cases",
        "pv_cases",
        "cumulative_cases",
        "severe_admissions",
        "deaths",
    ],
}


def split_bulletins(raw_text: str) -> List[str]:
    """
    Split DATA/arba-minch-malaria-bulletins.txt on `=== BULLETIN XX ===` headers.
    """
    chunks = re.split(r"===\s*BULLETIN\s+\d+\s*===", raw_text)
    return [c.strip() for c in chunks if c.strip()]


def audit_extracted_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Apply deterministic mathematical consistency checks to each extracted week:
      1. Species sum invariant: pf_cases + pv_cases == confirmed_cases
      2. Cumulative increment invariant: C(w) - C(w-1) == confirmed_cases(w)
      3. Positivity bound: 0 <= confirmed_cases <= tested
    """
    audited: List[Dict[str, Any]] = []
    prev_cum: int | None = None

    for row in rows:
        species_sum = int(row["pf_cases"]) + int(row["pv_cases"])
        species_diff = species_sum - int(row["confirmed_cases"])
        species_ok = species_diff == 0

        if prev_cum is None:
            expected_cum = int(row["cumulative_cases"])
            cum_diff = 0
            cum_ok = True
        else:
            expected_cum = prev_cum + int(row["confirmed_cases"])
            cum_diff = int(row["cumulative_cases"]) - expected_cum
            cum_ok = cum_diff == 0

        bounds_ok = 0 <= int(row["confirmed_cases"]) <= int(row["tested"])

        flags: List[str] = []
        if not species_ok:
            flags.append(f"pf+pv={species_sum} != confirmed={row['confirmed_cases']}")
        if not cum_ok:
            flags.append(
                f"cum={row['cumulative_cases']} != prev+new={expected_cum}"
            )
        if not bounds_ok:
            flags.append("confirmed outside [0, tested]")

        audited_row = dict(row)
        audited_row["positivity_pct"] = round(
            100.0 * int(row["confirmed_cases"]) / max(1, int(row["tested"])), 2
        )
        audited_row["species_sum_ok"] = species_ok
        audited_row["cumulative_step_ok"] = cum_ok
        audited_row["audit_passed"] = species_ok and cum_ok and bounds_ok
        audited_row["audit_note"] = "; ".join(flags) if flags else "OK"
        audited.append(audited_row)

        prev_cum = int(row["cumulative_cases"])

    return audited


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_text = (DATA_DIR / "arba-minch-malaria-bulletins.txt").read_text(
        encoding="utf-8"
    )
    bulletins = split_bulletins(raw_text)

    extracted_rows: List[Dict[str, Any]] = []
    for idx, b_text in enumerate(bulletins, start=1):
        prompt = (
            "Extract the weekly epidemiological counts from the following Arba Minch "
            "malaria situation report into JSON. Set epi_week to the week number "
            "(an integer from 1 to 8, NOT the calendar year 2023), convert the week "
            "ending date to ISO format YYYY-MM-DD and copy reported case integers "
            "verbatim without altering facility tally numbers.\n\n"
            f"{b_text}"
        )
        reply = defs.ollama_chat(
            model="llama3.2:3b",
            user_prompt=prompt,
            system_prompt=(
                "Extract surveillance integers verbatim into the requested JSON Schema."
            ),
            temperature=0.0,
            json_schema=BULLETIN_SCHEMA,
            num_predict=180,
            use_cache=True,
            cache_namespace=f"L03-bulletin-{idx:02d}",
        )
        parsed = json.loads(reply["content"])
        parsed["bulletin_id"] = idx
        extracted_rows.append(parsed)

    extracted_rows.sort(key=lambda r: int(r["epi_week"]))
    audited_rows = audit_extracted_rows(extracted_rows)

    raw_csv = OUTPUT_DIR / "L03-extracted-bulletins.csv"
    fieldnames = [
        "bulletin_id",
        "epi_week",
        "week_end_iso",
        "tested",
        "confirmed_cases",
        "pf_cases",
        "pv_cases",
        "cumulative_cases",
        "severe_admissions",
        "deaths",
        "positivity_pct",
        "species_sum_ok",
        "cumulative_step_ok",
        "audit_passed",
        "audit_note",
    ]
    with raw_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(audited_rows)

    n_flagged = sum(1 for r in audited_rows if not r["audit_passed"])
    print(
        f"Wrote {raw_csv}: {len(audited_rows)} bulletins parsed, "
        f"{n_flagged} week(s) flagged by deterministic conservation checks."
    )
    for r in audited_rows:
        if not r["audit_passed"]:
            print(f"  Flagged Week {r['epi_week']}: {r['audit_note']}")


if __name__ == "__main__":
    main()
