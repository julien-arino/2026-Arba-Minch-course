#!/usr/bin/env python3
"""Minimal, zero-SDK HTTP clients for GroqCloud, Google AI Studio (Gemini),
GitHub Models, OpenRouter and local Ollama using the shared OpenAI-compatible
JSON endpoint in functions-and-definitions.py.

Every provider accepts the same POST body:
  {"model": ..., "messages": [...], "temperature": 0.0}
Only the endpoint URL, API key environment variable and model name change.

Usage:
  export GROQ_API_KEY="gsk_..."          # or GEMINI_API_KEY / GITHUB_TOKEN / OPENROUTER_API_KEY
  python3 CODE/L02-free-api-clients.py --provider groq
  python3 CODE/L02-free-api-clients.py --provider gemini
  python3 CODE/L02-free-api-clients.py --provider ollama
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "functions_and_definitions", REPO_ROOT / "CODE" / "functions-and-definitions.py"
)
assert _spec is not None and _spec.loader is not None
defs = importlib.util.module_from_spec(_spec)
sys.modules["functions_and_definitions"] = defs
_spec.loader.exec_module(defs)


def main() -> None:
    providers = defs.OPENAI_COMPAT_PROVIDERS
    parser = argparse.ArgumentParser(description="Call GroqCloud, Gemini, GitHub Models, OpenRouter or local Ollama.")
    parser.add_argument("--provider", choices=list(providers.keys()), default="groq")
    parser.add_argument(
        "--prompt",
        default="Write the basic reproduction number R0 for an SIR model with mass-action incidence beta*S*I/N and recovery rate gamma.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print endpoint and payload without making a network call.")
    args = parser.parse_args()

    cfg = providers[args.provider]
    if args.dry_run:
        print(f"[dry-run] provider={args.provider} url={cfg['url']} model={cfg['model']} env_key={cfg['env_key']}")
        return

    try:
        reply = defs.call_openai_compat_chat(args.provider, args.prompt)
        print(reply)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
