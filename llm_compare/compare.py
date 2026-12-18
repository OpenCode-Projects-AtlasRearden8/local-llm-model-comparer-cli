"""Core model comparison logic: perplexity, speed, quality on user prompts."""

from __future__ import annotations

import json
import math
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PromptResult:
    """Result for a single prompt on a single model."""

    prompt: str
    tokens_generated: int = 0
    generation_time_seconds: float = 0.0
    tokens_per_second: float = 0.0
    perplexity: float | None = None
    quality_score: float | None = None
    quality_reason: str = ""
    response_text: str = ""
    error: str | None = None


@dataclass
class ModelResult:
    """Aggregated result for one model across all prompts."""

    name: str
    prompt_results: list[PromptResult] = field(default_factory=list)
    avg_tokens_per_second: float = 0.0
    avg_perplexity: float | None = None
    avg_quality_score: float | None = None
    overall_error: str | None = None

    @property
    def perplexity(self) -> float | None:
        return self.avg_perplexity

    @property
    def quality_score(self) -> float | None:
        return self.avg_quality_score

    @property
    def speed(self) -> float:
        return self.avg_tokens_per_second


def _token_count(text: str) -> int:
    """Rough token estimate (4 chars per token for English text)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def _simple_perplexity(text: str) -> float:
    """Heuristic perplexity estimate from text structure (offline, no model).

    Lower is generally better. Based on sentence length variance and
    repetition. Not a replacement for true model perplexity, but gives a
    consistent offline proxy when the endpoint cannot return logprobs.
    """
    if not text or not text.strip():
        return float("inf")
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return float("inf")
    lengths = [len(s) for s in sentences]
    mean_len = statistics.mean(lengths)
    if mean_len == 0:
        return float("inf")
    # Repetition penalty: repeated short sentences raise perplexity
    rep_penalty = 0.0
    seen: dict[str, int] = {}
    for s in sentences:
        seen[s] = seen.get(s, 0) + 1
    for count in seen.values():
        if count > 1:
            rep_penalty += (count - 1) * 0.5
    variance = statistics.pvariance(lengths) / (mean_len * mean_len) if mean_len else 0.0
    return max(1.0, round(1.0 + variance * 2.0 + rep_penalty * 0.1, 3))


def _quality_heuristic(prompt: str, response: str) -> tuple[float, str]:
    """Score a response 0-100 using offline heuristics suitable for beginners.

    Checks: relevance to prompt keywords, length adequacy, no obvious
    refusal/placeholder, readable structure. Returns (score, reason).
    """
    if not response or not response.strip():
        return 0.0, "Empty response"
    lower_prompt = prompt.lower()
    lower_resp = response.lower()
    refusal_markers = [
        "i cannot",
        "i can't",
        "as an ai",
        "as a language model",
        "i'm sorry",
        "i am unable",
        "i do not",
    ]
    for marker in refusal_markers:
        if marker in lower_resp:
            return 10.0, f"Response appears to refuse: '{marker}'"

    score = 50.0
    reasons: list[str] = []

    # Keyword overlap: does the response mention prompt keywords?
    prompt_words = set(w for w in re.findall(r"\w+", lower_prompt) if len(w) > 3)
    resp_words = set(re.findall(r"\w+", lower_resp))
    if prompt_words:
        overlap = len(prompt_words & resp_words) / len(prompt_words)
        score += overlap * 20
        if overlap > 0.5:
            reasons.append("uses your keywords")
        else:
            reasons.append("few of your keywords appear")

    # Length adequacy: very short responses to substantive prompts score lower
    resp_len = len(response.strip())
    if resp_len < 20:
        score -= 15
        reasons.append("very short")
    elif resp_len > 200:
        score += 5
        reasons.append("substantive length")

    # Structure: sentences, paragraphs indicate effort
    sentence_count = len([s for s in re.split(r"[.!?]+", response) if s.strip()])
    if sentence_count >= 2:
        score += 5
        reasons.append("multiple sentences")
    else:
        reasons.append("single sentence")

    # Repetition penalty
    if lower_resp.count(lower_resp[:20]) > 2 and len(lower_resp) > 40:
        score -= 10
        reasons.append("repetitive")

    score = max(0.0, min(100.0, score))
    reason = "; ".join(reasons) if reasons else "adequate response"
    return round(score, 1), reason


def evaluate_prompt_response(
    prompt: str, response: str, generation_time: float, tokens: int
) -> PromptResult:
    """Build a PromptResult from raw generation output."""
    error: str | None = None
    if response.startswith("ERROR:"):
        error = response
    tps = round(tokens / generation_time, 2) if generation_time > 0 else 0.0
    perp = _simple_perplexity(response) if error is None else None
    quality, reason = _quality_heuristic(prompt, response) if error is None else (0.0, "Error response")
    return PromptResult(
        prompt=prompt,
        tokens_generated=tokens,
        generation_time_seconds=round(generation_time, 3),
        tokens_per_second=tps,
        perplexity=round(perp, 3) if perp is not None else None,
        quality_score=quality,
        quality_reason=reason,
        response_text=response,
        error=error,
    )


def aggregate_model_result(name: str, results: list[PromptResult]) -> ModelResult:
    """Aggregate prompt results into a model-level result."""
    mr = ModelResult(name=name, prompt_results=results)
    if results and all(r.error for r in results):
        mr.overall_error = results[0].error
        return mr

    speeds = [r.tokens_per_second for r in results if r.error is None and r.tokens_per_second > 0]
    if speeds:
        mr.avg_tokens_per_second = round(statistics.mean(speeds), 2)

    perps = [r.perplexity for r in results if r.error is None and r.perplexity is not None]
    if perps:
        mr.avg_perplexity = round(statistics.mean(perps), 3)

    qualities = [r.quality_score for r in results if r.error is None and r.quality_score is not None]
    if qualities:
        mr.avg_quality_score = round(statistics.mean(qualities), 1)

    return mr


def compare_models(
    model_results: dict[str, ModelResult],
) -> dict[str, Any]:
    """Produce plain-English recommendation summary from model results."""
    valid = {k: v for k, v in model_results.items() if not v.overall_error}
    if not valid:
        return {
            "recommendation": "No usable results.",
            "reason": "Every model returned an error. Check that your endpoint is running.",
            "best_speed": None,
            "best_quality": None,
            "best_perplexity": None,
            "models": {k: asdict(v) for k, v in model_results.items()},
        }

    best_speed = max(valid, key=lambda k: valid[k].speed) if valid else None
    best_quality = (
        max(valid, key=lambda k: valid[k].quality_score or 0) if valid else None
    )
    best_perplexity = (
        min(
            (k for k in valid if valid[k].perplexity is not None),
            key=lambda k: valid[k].perplexity,
        )
        if any(v.perplexity is not None for v in valid.values())
        else None
    )

    lines: list[str] = []
    if best_speed and best_quality and best_speed == best_quality:
        lines.append(
            f"{best_speed} is your best all-around pick: fastest and highest quality."
        )
    else:
        if best_speed:
            lines.append(
                f"{best_speed} is fastest "
                f"({valid[best_speed].speed} tok/s) — good for quick drafts."
            )
        if best_quality:
            lines.append(
                f"{best_quality} has the best quality "
                f"({valid[best_quality].quality_score}/100) — good for careful writing."
            )
        if best_perplexity and best_perplexity not in (best_speed, best_quality):
            lines.append(
                f"{best_perplexity} has the lowest perplexity "
                f"({valid[best_perplexity].perplexity}) — most predictable text."
            )

    summary = " ".join(lines)
    return {
        "recommendation": summary,
        "reason": "Based on speed, quality, and perplexity across your prompts.",
        "best_speed": best_speed,
        "best_quality": best_quality,
        "best_perplexity": best_perplexity,
        "models": {k: asdict(v) for k, v in model_results.items()},
    }


def format_plain_english(recommendation: dict[str, Any]) -> str:
    """Render the recommendation dict as a friendly plain-English report."""
    lines: list[str] = []
    lines.append("LLM Compare — side-by-side results")
    lines.append("=" * 40)
    lines.append("")
    lines.append("Recommendation:")
    lines.append(f"  {recommendation['recommendation']}")
    if recommendation.get("reason"):
        lines.append(f"  Why: {recommendation['reason']}")
    lines.append("")

    lines.append("Model breakdown:")
    for name, data in recommendation["models"].items():
        lines.append(f"  • {name}")
        if data.get("overall_error"):
            lines.append(f"      Error: {data['overall_error']}")
            continue
        lines.append(f"      Speed:     {data['avg_tokens_per_second']} tok/s")
        if data.get("avg_perplexity") is not None:
            lines.append(f"      Perplexity: {data['avg_perplexity']}")
        if data.get("avg_quality_score") is not None:
            lines.append(f"      Quality:   {data['avg_quality_score']}/100")
    lines.append("")
    lines.append("Tip: lower perplexity and higher quality are better; higher speed is better.")
    return "\n".join(lines)


def to_json(recommendation: dict[str, Any]) -> str:
    """Serialize recommendation to JSON string."""
    return json.dumps(recommendation, indent=2)
