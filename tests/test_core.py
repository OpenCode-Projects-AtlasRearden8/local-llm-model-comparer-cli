"""Offline pytest tests for llm_compare — no API keys, no network required."""

import json

from llm_compare.compare import (
    _simple_perplexity,
    _token_count,
    _quality_heuristic,
    evaluate_prompt_response,
    aggregate_model_result,
    compare_models,
    format_plain_english,
    to_json,
)


def test_token_count():
    assert _token_count("") == 0
    assert _token_count("Hi") == 1
    assert _token_count("Hello world") == 3
    assert _token_count("A" * 100) == 25


def test_simple_perplexity_empty():
    assert _simple_perplexity("") == float("inf")


def test_simple_perplexity_single_sentence():
    result = _simple_perplexity("Hello world.")
    assert result >= 1.0


def test_quality_heuristic_empty():
    score, reason = _quality_heuristic("Tell me about AI", "")
    assert score == 0.0
    assert "Empty" in reason


def test_quality_heuristic_refusal():
    score, reason = _quality_heuristic(
        "Explain quantum computing", "I cannot explain that as an AI."
    )
    assert score <= 30.0


def test_quality_heuristic_keyword_match():
    score, reason = _quality_heuristic(
        "Explain transformers", "Transformers are models that process sequences."
    )
    assert score > 50.0


def test_quality_heuristic_keyword_ignore():
    score, reason = _quality_heuristic(
        "Explain quantum computing", "The weather is sunny today."
    )
    assert score <= 50.0


def test_evaluate_prompt_response():
    result = evaluate_prompt_response(
        "Explain AI briefly",
        "AI is computer software that learns from data.",
        0.5,
        20,
    )
    assert result.tokens_generated == 20
    assert result.generation_time_seconds == 0.5
    assert result.tokens_per_second > 0
    assert result.perplexity is not None
    assert result.quality_score is not None
    assert result.quality_reason != ""


def test_aggregate_model_result():
    results = [
        evaluate_prompt_response(
            "Explain AI briefly",
            "AI is computer software that learns from data.",
            0.5,
            20,
        ),
        evaluate_prompt_response(
            "Explain AI briefly",
            "AI is computer software.",
            0.3,
            15,
        ),
    ]
    mr = aggregate_model_result("TestModel", results)
    assert mr.name == "TestModel"
    assert mr.avg_tokens_per_second > 0
    assert mr.perplexity is not None
    assert mr.quality_score is not None


def test_compare_models_no_errors():
    results = {
        "ModelA": aggregate_model_result(
            "ModelA",
            [
                evaluate_prompt_response(
                    "Explain AI briefly",
                    "AI is computer software that learns from data.",
                    0.5,
                    20,
                ),
            ],
        ),
        "ModelB": aggregate_model_result(
            "ModelB",
            [
                evaluate_prompt_response(
                    "Explain AI briefly",
                    "I cannot explain that as a language model.",
                    0.5,
                    20,
                ),
            ],
        ),
    }
    rec = compare_models(results)
    assert rec["recommendation"] != "No usable results"


def test_compare_models_all_errors():
    results = {
        "ModelA": aggregate_model_result(
            "ModelA",
            [
                evaluate_prompt_response(
                    "Explain AI briefly",
                    "ERROR: something went wrong",
                    0.5,
                    0,
                ),
            ],
        ),
    }
    rec = compare_models(results)
    assert rec["recommendation"] == "No usable results."


def test_format_plain_english():
    rec = {
        "recommendation": "ModelA is fastest (20 tok/s) — good for quick drafts.",
        "reason": "Based on speed, quality, and perplexity across your prompts.",
        "best_speed": "ModelA",
        "best_quality": None,
        "best_perplexity": None,
        "models": {
            "ModelA": {
                "name": "ModelA",
                "prompt_results": [
                    {
                        "prompt": "Explain AI briefly",
                        "tokens_generated": 20,
                        "generation_time_seconds": 0.5,
                        "tokens_per_second": 40.0,
                        "perplexity": 3.5,
                        "quality_score": 85.0,
                        "quality_reason": "uses your keywords; substantive length",
                        "response_text": "AI is computer software that learns from data.",
                        "error": None,
                    }
                ],
                "avg_tokens_per_second": 40.0,
                "avg_perplexity": 3.5,
                "avg_quality_score": 85.0,
                "overall_error": None,
            }
        },
    }
    lines = format_plain_english(rec).splitlines()
    assert any("ModelA" in l for l in lines)


def test_to_json():
    rec = {
        "recommendation": "Test rec",
        "reason": "why",
        "best_speed": None,
        "best_quality": None,
        "best_perplexity": None,
        "models": {},
    }
    j = to_json(rec)
    parsed = json.loads(j)
    assert parsed["recommendation"] == "Test rec"


def test_compare_models_all_same():
    results = {
        "ModelA": aggregate_model_result(
            "ModelA",
            [
                evaluate_prompt_response(
                    "Explain AI briefly",
                    "AI is computer software that learns from data and helps with many tasks.",
                    0.4,
                    25,
                ),
            ],
        ),
    }
    rec = compare_models(results)
    assert rec["recommendation"] != "No usable results"
