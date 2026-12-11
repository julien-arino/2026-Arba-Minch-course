#!/usr/bin/env python3
"""Minimal, zero-SDK HTTP clients for GroqCloud, Google AI Studio (Gemini),
OpenRouter and local Ollama using the shared OpenAI-compatible JSON endpoint.

Every provider below accepts the exact same POST body:
  {"model": ..., "messages": [...], "temperature": 0.0}
Only the endpoint URL, API key environment variable and model name change.

Usage:
  export GROQ_API_KEY="gsk_..."          # or GEMINI_API_KEY / OPENROUTER_API_KEY
  python3 CODE/L02-free-api-clients.py --provider groq
  python3 CODE/L02-free-api-clients.py --provider gemini
  python3 CODE/L02-free-api-clients.py --provider ollama
"""

import argparse
import os
import sys
import requests

# All four endpoints speak the same OpenAI-compatible chat-completions JSON format.
PROVIDERS = {
    "ollama": {
        "url": "http://127.0.0.1:11434/v1/chat/completions",
        "env_key": None,  # Local loopback needs no API key
        "model": "qwen2.5:1.5b",
    },
    "groq": {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "env_key": "GROQ_API_KEY",
        "model": "llama-3.3-70b-versatile",
    },
    "gemini": {
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "env_key": "GEMINI_API_KEY",
        "model": "gemini-2.5-flash",
    },
    "openrouter": {
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "env_key": "OPENROUTER_API_KEY",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
    },
}


def call_chat_api(provider: str, prompt: str, system: str = "You are a concise mathematical epidemiologist.") -> str:
    """Send one chat-completion request to the selected provider and return the reply text."""
    cfg = PROVIDERS[provider]

    # Build HTTP headers; external providers require a Bearer token from the environment.
    headers = {"Content-Type": "application/json"}
    if cfg["env_key"] is not None:
        api_key = os.environ.get(cfg["env_key"], "").strip()
        if not api_key:
            raise RuntimeError(
                f"Environment variable {cfg['env_key']} is not set. "
                f"Export it in your shell or .env file before calling provider='{provider}'."
            )
        headers["Authorization"] = f"Bearer {api_key}"

    # Identical JSON body across Ollama, GroqCloud, Google AI Studio and OpenRouter.
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
    }

    resp = requests.post(cfg["url"], headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Call GroqCloud, Gemini, OpenRouter or local Ollama.")
    parser.add_argument("--provider", choices=list(PROVIDERS.keys()), default="groq")
    parser.add_argument(
        "--prompt",
        default="Write the basic reproduction number R0 for an SIR model with mass-action incidence beta*S*I/N and recovery rate gamma.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print endpoint and payload without making a network call.")
    args = parser.parse_args()

    cfg = PROVIDERS[args.provider]
    if args.dry_run:
        print(f"[dry-run] provider={args.provider} url={cfg['url']} model={cfg['model']} env_key={cfg['env_key']}")
        return

    try:
        reply = call_chat_api(args.provider, args.prompt)
        print(reply)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
