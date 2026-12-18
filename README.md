# LLM Compare

A beginner-friendly Python CLI that compares local GGUF models side-by-side on the same hardware. It measures perplexity, generation speed, and response quality on your own prompts — then gives you a plain-English recommendation and machine-readable JSON output.

Built by **Asdale Dynamics, LLC** (Indiana), makers of plain-English AI guides and tools for self-published authors, AI beginners, and local-first enthusiasts.

## Why this exists

Dylan Asdale — a registered nurse turned AI author — needed to pick the best local GGUF model for his readers who run everything from old laptops to new Macs. Existing tools only show synthetic benchmarks or require compiling `llama.cpp` from source. This tool compares models on *your* prompts with no installation headaches.

## Install

```bash
pip install git+https://github.com/dylanasdale/llm-compare.git
```

Or run directly from source:

```bash
python -m llm_compare.cli --models llama3.2,llama3.1 --output text
```

## Requirements

- Python 3.10+
- `openai` Python package (installed automatically)
- An OpenAI-compatible endpoint running locally — default is **Ollama** (`http://localhost:11434`)

If you don't have Ollama yet:

```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh

# Then pull a model
ollama pull llama3.2
```

## Usage

List available Ollama models:

```bash
ollama list
```

Compare two models side-by-side with default prompts:

```bash
python -m llm_compare.cli --models llama3.2,llama3.1 --output text
```

Compare with custom prompts saved to a file:

```bash
python -m llm_compare.cli --models llama3.2,llama3.1 --prompts prompts.txt --output text
```

Where `prompts.txt` contains one prompt per line:

```
Explain transformers like I'm 5.
Write a KDP book description for a fantasy novel.
```

Get machine-readable JSON output (great for scripts and CI):

```bash
python -m llm_compare.cli --models llama3.2,llama3.1 --output json
```

Use a different OpenAI-compatible endpoint:

```bash
python -m llm_compare.cli \
  --models llama3.2,llama3.1 \
  --endpoint http://localhost:1234 \
  --output json
```

## Output example

Plain text:

```
LLM Compare — side-by-side results
====================================

Recommendation:
  llama3.1 is fastest (18.5 tok/s) — good for quick drafts.
  llama3.2 has the best quality (78.0/100) — good for careful writing.
  Why: Based on speed, quality, and perplexity across your prompts.

Model breakdown:
  • llama3.1
      Speed:     18.5 tok/s
      Perplexity: 3.2
      Quality:   65.0/100
  • llama3.2
      Speed:     14.2 tok/s
      Perplexity: 2.9
      Quality:   78.0/100
```

JSON:

```json
{
  "recommendation": "...",
  "best_speed": "llama3.1",
  "best_quality": "llama3.2",
  "best_perplexity": "llama3.2",
  "models": { ... }
}
```

## What gets measured

| Metric | What it means |
|--------|---------------|
| Speed | Tokens generated per second — higher is better |
| Perplexity | How "confused" the model is — lower is better |
| Quality | Heuristic score (0–100) based on relevance to your prompt — higher is better |

All measurements happen on your hardware, using your prompts. No data leaves your machine.

## Run the tests

No API keys or network needed:

```bash
pip install -e ".[dev]"
pytest
```

## About

**Asdale Dynamics, LLC** — Indiana, formed October 2026. Beginner-friendly AI education, books, and practical local-LLM tools. Learn more at dylanasdale.github.io and in *The Massive AI Manual*.

## License

MIT License. Copyright (c) 2026 Asdale Dynamics, LLC.
