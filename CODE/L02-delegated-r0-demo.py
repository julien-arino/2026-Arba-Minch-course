#!/usr/bin/env python3
"""Lecture 2 companion script: delegated deterministic evaluation ("tool calling").
A local Ollama model (with JSON Schema masking) or remote OpenAI-compatible API
translates a prose epidemiology prompt into typed JSON arguments, while Python
executes the exact arithmetic R0 = beta / gamma deterministically.

Run from the repository root:
    python3 CODE/L02-delegated-r0-demo.py --provider ollama
    python3 CODE/L02-delegated-r0-demo.py --provider groq \
      --prompt "Compute R0 for an SIR model with beta = 0.4 per day and gamma = 0.1 per day."
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_FILE = REPO_ROOT / "OUTPUT" / "cache" / "L02-delegated-r0-demo.json"

_spec = importlib.util.spec_from_file_location(
    "functions_and_definitions", REPO_ROOT / "CODE" / "functions-and-definitions.py"
)
assert _spec is not None and _spec.loader is not None
defs = importlib.util.module_from_spec(_spec)
sys.modules["functions_and_definitions"] = defs
_spec.loader.exec_module(defs)

DEFAULT_PROMPT = "Compute R0 for an SIR model with beta = 0.4 per day and gamma = 0.1 per day."

TOOL_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "fn": {"type": "string", "enum": ["compute_sir_r0"]},
        "beta": {"type": "number"},
        "gamma": {"type": "number"},
    },
    "required": ["fn", "beta", "gamma"],
}

SYSTEM_PROMPT = (
    'Return ONLY a JSON object {"fn":"compute_sir_r0","beta":<number>,"gamma":<number>} '
    "extracting daily transmission rate beta and recovery rate gamma. Do not compute R0 yourself."
)


def compute_sir_r0(beta: float, gamma: float) -> float:
    if beta <= 0.0 or gamma <= 0.0:
        raise ValueError("SIR rates beta and gamma must be strictly positive.")
    return beta / gamma


def extract_tool_call(provider: str, prompt: str) -> tuple[str, Dict[str, Any]]:
    if provider == "ollama":
        if defs.ollama_server_available():
            res = defs.ollama_chat(
                model="qwen2.5:1.5b",
                user_prompt=prompt,
                system_prompt=SYSTEM_PROMPT,
                temperature=0.0,
                json_schema=TOOL_SCHEMA,
                use_cache=False,
            )
            if prompt == DEFAULT_PROMPT:
                CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
                CACHE_FILE.write_text(
                    json.dumps({"model": "qwen2.5:1.5b", "content": res["content"]}, indent=2) + "\n",
                    encoding="utf-8",
                )
            return "qwen2.5:1.5b", json.loads(res["content"])
        if prompt == DEFAULT_PROMPT and CACHE_FILE.exists():
            cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            return str(cached["model"]), json.loads(cached["content"])
        raise RuntimeError("Local Ollama server unavailable on 127.0.0.1:11434.")

    cfg = defs.OPENAI_COMPAT_PROVIDERS[provider]
    raw = defs.call_openai_compat_chat(
        provider=provider,
        prompt=prompt,
        system=SYSTEM_PROMPT,
        temperature=0.0,
        json_mode=True,
    )
    return str(cfg["model"]), json.loads(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Delegated deterministic R0 evaluation demo.")
    parser.add_argument("--provider", choices=list(defs.OPENAI_COMPAT_PROVIDERS.keys()), default="ollama")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    args = parser.parse_args()

    model_used, call_obj = extract_tool_call(args.provider, args.prompt)
    beta_val = float(call_obj["beta"])
    gamma_val = float(call_obj["gamma"])
    r0_val = compute_sir_r0(beta_val, gamma_val)
    compact_json = json.dumps({"fn": call_obj["fn"], "beta": beta_val, "gamma": gamma_val})
    print(f"Structured call ({args.provider} / {model_used}): {compact_json}")
    print(f"Deterministic Python evaluation: compute_sir_r0(beta={beta_val}, gamma={gamma_val}) = {r0_val:.4f}")


if __name__ == "__main__":
    main()
