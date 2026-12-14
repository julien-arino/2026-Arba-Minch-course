"""
Lecture 2 companion script: calling a local Ollama HTTP server directly from
Python using shared definitions, with grammar-constrained JSON output and
deterministic SHA-256 disk caching in OUTPUT/cache/.

Run from the repository root:
    python3 CODE/L02-ollama-client.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict


REPO_ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "functions_and_definitions", REPO_ROOT / "CODE" / "functions-and-definitions.py"
)
assert _spec is not None and _spec.loader is not None
defs = importlib.util.module_from_spec(_spec)
sys.modules["functions_and_definitions"] = defs
_spec.loader.exec_module(defs)


def main() -> None:
    parms = defs.get_base_p()

    # Formal JSON Schema restricting decoding to typed surveillance fields
    epi_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "location": {"type": "string"},
            "confirmed_cases": {"type": "integer"},
            "pf_cases": {"type": "integer"},
            "pv_cases": {"type": "integer"},
        },
        "required": ["location", "confirmed_cases", "pf_cases", "pv_cases"],
    }

    prompt = (
        "Extract the malaria counts into JSON from this report: "
        "'In Arba Minch Town during Epi Week 3 of 2023, 518 confirmed malaria "
        "cases were recorded, including 371 Plasmodium falciparum and 147 "
        "Plasmodium vivax infections.'"
    )

    reply = defs.ollama_chat(
        model="qwen2.5:1.5b",
        user_prompt=prompt,
        json_schema=epi_schema,
        num_predict=128,
        use_cache=True,
        cache_namespace="L02-bench-json",
    )

    extracted = json.loads(reply["content"])
    confirmed = int(extracted["confirmed_cases"])
    pf_cases = int(extracted["pf_cases"])
    pv_cases = int(extracted["pv_cases"])

    # Deterministic conservation check on extracted species counts
    assert pf_cases + pv_cases == confirmed
    assert confirmed == 518

    print(
        f"Verified Python client extraction for {extracted['location']}: "
        f"{confirmed} cases (Pf={pf_cases}, Pv={pv_cases}); "
        f"reference R0 = {parms['beta'] / parms['gamma']:.2f}"
    )


if __name__ == "__main__":
    main()
