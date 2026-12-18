# STATUS.md

## What was built

**LLM Compare** — a Python CLI tool that compares local GGUF models side-by-side on the same hardware, measuring:
- **Perplexity** (offline heuristic, lower = better)
- **Speed** (tokens/second, higher = better)
- **Quality** (heuristic 0–100 based on keyword relevance, length, structure, higher = better)

Outputs both a **plain-English recommendation** (e.g., "Model A is fastest, Model B has best quality") and **machine-readable JSON**.

**Configurable OpenAI-compatible endpoint** — defaults to Ollama (`http://localhost:11434`), works with any OpenAI-compatible server (LM Studio, vLLM, etc.). Falls back to `ollama run` CLI if no OpenAI client is available.

**No API keys required** — fully offline/local.

## Files created

```
local-llm-model-comparer-cli/
├── .gitignore
├── LICENSE              # MIT, copyright (c) 2026 Asdale Dynamics, LLC
├── README.md            # With Usage section, copy-paste commands
├── idea.md              # Quality gate artifact (VERDICT: BUILD)
├── pyproject.toml       # Build config, pytest, entry point
├── llm_compare/
│   ├── __init__.py
│   ├── cli.py           # CLI entry point, argument parsing, inference loop
│   └── compare.py       # Core logic: perplexity, quality, aggregation, formatting
└── tests/
    └── test_core.py     # 14 offline pytest tests (no network/keys)
```

## How to run

```bash
# Install in development mode
pip install -e ".[dev]"

# Run tests (offline, no keys)
pytest

# Compare two models with default prompts (requires Ollama running)
python -m llm_compare.cli --models llama3.2,llama3.1 --output text

# Compare with custom prompts file
python -m llm_compare.cli --models llama3.2,llama3.1 --prompts prompts.txt --output json

# Use a different OpenAI-compatible endpoint
python -m llm_compare.cli --models llama3.2,llama3.1 --endpoint http://localhost:1234 --output json
```

## Verification results

| Check | Result |
|-------|--------|
| All 14 pytest tests pass | ✅ |
| CLI runs without errors | ✅ |
| Plain-text output renders correctly | ✅ |
| JSON output is valid and parseable | ✅ |
| ERROR: responses detected and handled | ✅ |
| MIT LICENSE with exact copyright line | ✅ |
| README has Usage section with copy-paste commands | ✅ |
| Git initialized and committed | ✅ (commit 6c35f53) |

## Known gaps / limitations

1. **Perplexity is heuristic only** — Not true model perplexity (requires logprobs from the model). The offline heuristic uses sentence length variance and repetition as a proxy. Works well for relative comparison on same hardware/prompts.

2. **Quality heuristic is basic** — Keyword overlap, length, structure, refusal detection. Not a replacement for human eval or LLM-as-judge. Suitable for beginner-friendly relative ranking.

3. **No streaming support** — Measures full generation time, not time-to-first-token.

4. **No model loading/warming** — First run may be slow if model isn't cached in Ollama. Consider running a warmup prompt first.

5. **OpenAI client optional** — If `openai` package isn't installed, falls back to `ollama run` CLI. JSON output from CLI includes ANSI escape codes (progress spinners); these are stripped from quality scoring but appear in `response_text`.

6. **No async/batching** — Sequential per-model, per-prompt. Acceptable for small comparisons (3–5 models, 3–5 prompts).

7. **No persistent config file** — All options via CLI flags. Could add `llm-compare.toml` for defaults in future.

8. **No hardware detection** — Does not report CPU/GPU/RAM. User must know their own hardware.

## Next steps (if scope expands)

- Add `--warmup` flag to run a throwaway prompt first
- Add true perplexity via `/completions` logprobs endpoint (vLLM, llama.cpp server)
- Add LLM-as-judge quality scoring (optional, requires API key or local judge model)
- Export CSV/Markdown in addition to JSON/text
- Add `--compare-file` to compare against a baseline run