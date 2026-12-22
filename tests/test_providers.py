"""Unit tests for Gemini and Anthropic request builders, SSE normalizers, and cost estimator."""

from backend.providers.anthropic import (
    build_anthropic_payload,
    normalize_anthropic_sse_event,
    parse_anthropic_response,
)
from backend.providers.base import estimate_cost_usd
from backend.providers.gemini import (
    build_gemini_payload,
    normalize_gemini_sse_chunk,
    parse_gemini_response,
)


def test_gemini_payload_and_response_normalization():
    req = {
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "2+2?"},
        ],
        "temperature": 0.2,
        "max_tokens": 128,
    }
    payload = build_gemini_payload(req)
    assert payload["systemInstruction"]["parts"][0]["text"] == "Be concise."
    assert len(payload["contents"]) == 3
    assert payload["contents"][1]["role"] == "model"
    assert payload["generationConfig"]["maxOutputTokens"] == 128

    raw_resp = {
        "candidates": [
            {"content": {"parts": [{"text": "4"}]}, "finishReason": "STOP"}
        ],
        "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 2},
    }
    normalized = parse_gemini_response(raw_resp, "gemini-2.5-flash")
    assert normalized["object"] == "chat.completion"
    assert normalized["choices"][0]["message"]["content"] == "4"
    assert normalized["choices"][0]["finish_reason"] == "stop"
    assert normalized["usage"]["total_tokens"] == 14


def test_gemini_sse_chunk_normalization():
    sse_obj = {
        "candidates": [
            {"content": {"parts": [{"text": "Hello "}]}, "finishReason": None}
        ]
    }
    chunk = normalize_gemini_sse_chunk(sse_obj, "chatcmpl-test", "gemini-2.5-flash")
    assert chunk is not None
    assert chunk["object"] == "chat.completion.chunk"
    assert chunk["choices"][0]["delta"]["content"] == "Hello "
    assert chunk["choices"][0]["finish_reason"] is None


def test_anthropic_payload_and_sse_normalization():
    req = {
        "_target_model": "claude-sonnet-4-5-20250929",
        "messages": [
            {"role": "system", "content": "System rules."},
            {"role": "user", "content": "Explain SIMD."},
        ],
        "temperature": 0.5,
    }
    payload = build_anthropic_payload(req, stream=True)
    assert payload["system"] == "System rules."
    assert payload["max_tokens"] == 4096
    assert payload["stream"] is True
    assert len(payload["messages"]) == 1

    raw_resp = {
        "content": [{"type": "text", "text": "SIMD stands for Single Instruction Multiple Data."}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 15, "output_tokens": 9},
    }
    parsed = parse_anthropic_response(raw_resp, "claude-sonnet-4-5-20250929")
    assert parsed["choices"][0]["message"]["content"].startswith("SIMD")
    assert parsed["usage"]["total_tokens"] == 24

    tracker = {"prompt_tokens": 0}
    c_start = normalize_anthropic_sse_event(
        "message_start",
        {"message": {"usage": {"input_tokens": 20}}},
        "chatcmpl-ant",
        "claude-sonnet-4-5-20250929",
        tracker,
    )
    assert c_start["choices"][0]["delta"]["role"] == "assistant"

    c_text = normalize_anthropic_sse_event(
        "content_block_delta",
        {"delta": {"type": "text_delta", "text": "Fast vector ops"}},
        "chatcmpl-ant",
        "claude-sonnet-4-5-20250929",
        tracker,
    )
    assert c_text["choices"][0]["delta"]["content"] == "Fast vector ops"

    c_end = normalize_anthropic_sse_event(
        "message_delta",
        {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
        "chatcmpl-ant",
        "claude-sonnet-4-5-20250929",
        tracker,
    )
    assert c_end["choices"][0]["finish_reason"] == "stop"
    assert c_end["usage"]["total_tokens"] == 25


def test_cost_estimator():
    assert estimate_cost_usd("local", "llama-3.2-3b", 1000, 500) == 0.0
    cloud_cost = estimate_cost_usd("openai", "gpt-4o-mini", 1_000_000, 1_000_000)
    assert cloud_cost == 0.75
