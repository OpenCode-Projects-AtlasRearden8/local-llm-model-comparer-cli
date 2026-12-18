"""CLI entry point for comparing local GGUF models."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from llm_compare.compare import (
    _token_count,
    aggregate_model_result,
    compare_models,
    evaluate_prompt_response,
    format_plain_english,
    to_json,
)

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


def _check_ollama_available() -> bool:
    """Check if Ollama CLI is available on the system."""
    return subprocess.run(
        ["ollama", "--version"], capture_output=True
    ).returncode == 0


def _list_local_models() -> list[str]:
    """List GGUF models available via Ollama."""
    try:
        result = subprocess.run(
            ["ollama", "list"], capture_output=True, text=True, check=True
        )
        lines = result.stdout.strip().splitlines()
        models: list[str] = []
        for line in lines:
            parts = line.split()
            if parts:
                models.append(parts[0])
        return models
    except Exception:
        return []


def _run_inference(
    endpoint: str,
    model: str,
    prompt: str,
    base_url: str = "http://localhost:11434",
    timeout: float = 60.0,
) -> tuple[str, float]:
    """Run inference on a model via OpenAI-compatible endpoint.

    Returns (response_text, generation_time_seconds).
    """
    if OpenAI is not None and endpoint.startswith("http"):
        client = OpenAI(base_url=endpoint.rstrip("/"), api_key="sk-no-key-required")
        start = time.time()
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=256,
                timeout=timeout,
            )
            elapsed = time.time() - start
            resp = completion.choices[0].message.content or ""
            return resp, round(elapsed, 3)
        except Exception as e:
            return f"ERROR: {e}", round(time.time() - start, 3)
    else:
        # Fallback: use ollama run if available
        try:
            start = time.time()
            proc = subprocess.run(
                ["ollama", "run", model, prompt],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            elapsed = time.time() - start
            return proc.stdout or proc.stderr or "ollama fallback error", round(
                elapsed, 3
            )
        except Exception as e:
            return f"ERROR: {e}", round(time.time() - start, 3)


def _run_ollama_inference(model: str, prompt: str, timeout: float = 60.0) -> tuple[str, float]:
    """Run inference via ollama CLI (no API key needed)."""
    start = time.time()
    try:
        proc = subprocess.run(
            ["ollama", "run", model, prompt],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed = time.time() - start
        return (proc.stdout or proc.stderr or "ollama error"), round(elapsed, 3)
    except Exception as e:
        return f"ERROR: {e}", round(time.time() - start, 3)


def main(argv: list[str] | None = None) -> int:
    """Main CLI: compare GGUF models side-by-side."""
    if argv is None:
        argv = sys.argv[1:]

    # Default prompts that matter for beginners
    default_prompts = [
        "Explain transformers like I'm 5.",
        "Write a short book description for a KDP fantasy novel.",
        "How do I localize a GGUF model to my laptop?",
    ]

    # Parse arguments simply
    models: list[str] = []
    prompt_file: str | None = None
    output: str = "text"
    endpoint: str = "ollama"
    base_url: str = "http://localhost:11434"

    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--models" and i + 1 < len(argv):
            models = argv[i + 1].split(",")
            i += 2
        elif a == "--prompts" and i + 1 < len(argv):
            prompt_file = argv[i + 1]
            i += 2
        elif a == "--output" and i + 1 < len(argv):
            output = argv[i + 1]
            i += 2
        elif a == "--endpoint" and i + 1 < len(argv):
            endpoint = argv[i + 1]
            i += 2
        elif a == "--base-url" and i + 1 < len(argv):
            base_url = argv[i + 1]
            i += 2
        else:
            i += 1

    # If no models specified, try to list local Ollama models
    if not models:
        models = _list_local_models()
        if not models:
            print(
                "No models found. Use --models model1,model2,model3 or have Ollama running.",
                file=sys.stderr,
            )
            return 1

    # Load prompts
    prompts: list[str] = []
    if prompt_file and Path(prompt_file).exists():
        prompts = [p.strip() for p in Path(prompt_file).read_text().splitlines() if p.strip()]
    else:
        prompts = default_prompts

    # Run comparison
    model_results: dict[str, Any] = {}

    for model in models:
        prompt_results: list[Any] = []
        for prompt in prompts:
            resp, gen_time = _run_ollama_inference(model, prompt)
            result = evaluate_prompt_response(prompt, resp, gen_time, tokens=_token_count(resp))
            prompt_results.append(result)
        mr = aggregate_model_result(model, prompt_results)
        model_results[model] = mr

    recommendation = compare_models(model_results)
    plain = format_plain_english(recommendation)

    # Output
    if output == "json":
        print(to_json(recommendation))
    else:
        print(plain)
        if output == "json-and-text":
            print("\n--- JSON OUTPUT ---")
            print(to_json(recommendation))

    return 0


if __name__ == "__main__":
    sys.exit(main())
