"""Unit tests for backend/router.py routing modes, rules, overflow, and smart judge."""

import asyncio
import pytest

from backend.config import AppConfig
from backend.router import decide_route, decide_route_rules


SAMPLE_MODELS = [
    {
        "id": "qwen2.5-1.5b-instruct-q4",
        "name": "Qwen 2.5 1.5B Instruct (Q4_K_M)",
        "size_gb": 1.12,
        "downloaded": True,
    },
    {
        "id": "llama-3.2-3b-instruct-q4",
        "name": "Llama 3.2 3B Instruct (Q4_K_M)",
        "size_gb": 2.02,
        "downloaded": True,
    },
]


def _make_config(**overrides) -> AppConfig:
    base = AppConfig(
        fast_model_id="qwen2.5-1.5b-instruct-q4",
        heavy_model_id="llama-3.2-3b-instruct-q4",
        routing_mode="auto_rules",
        cloud_overflow_enabled=True,
        cloud_overflow_token_threshold=3000,
        active_cloud_provider="gemini",
        api_keys={"gemini": "AIzaSyTestKey123456", "openai": "", "claude": "", "deepseek": ""},
    )
    return base.model_copy(update=overrides)


def test_auto_rules_greeting_goes_fast_local():
    cfg = _make_config()
    decision = decide_route_rules(
        messages=[{"role": "user", "content": "Hi there, how are you today?"}],
        request_params={"model": "auto"},
        config=cfg,
        models_list=SAMPLE_MODELS,
    )
    assert decision.lane == "fast_local"
    assert decision.provider == "local"
    assert decision.model_id == "qwen2.5-1.5b-instruct-q4"


def test_auto_rules_code_block_goes_heavy_local():
    cfg = _make_config()
    decision = decide_route_rules(
        messages=[
            {
                "role": "user",
                "content": "Fix this:\n```python\nprint(1/0)\n```",
            }
        ],
        request_params={"model": "auto"},
        config=cfg,
        models_list=SAMPLE_MODELS,
    )
    assert decision.lane == "heavy_local"
    assert decision.provider == "local"
    assert decision.model_id == "llama-3.2-3b-instruct-q4"
    assert "Code block" in decision.reason


def test_auto_rules_keyword_goes_heavy_local():
    cfg = _make_config()
    decision = decide_route_rules(
        messages=[{"role": "user", "content": "Please refactor my database connection helper."}],
        request_params={"model": "auto"},
        config=cfg,
        models_list=SAMPLE_MODELS,
    )
    assert decision.lane == "heavy_local"
    assert decision.model_id == "llama-3.2-3b-instruct-q4"


def test_cloud_overflow_token_threshold():
    cfg = _make_config(cloud_overflow_enabled=True, cloud_overflow_token_threshold=100)
    long_prompt = "word " * 400
    decision = decide_route_rules(
        messages=[{"role": "user", "content": long_prompt}],
        request_params={"model": "auto"},
        config=cfg,
        models_list=SAMPLE_MODELS,
    )
    assert decision.lane == "cloud"
    assert decision.provider == "gemini"
    assert "overflow" in decision.reason.lower()


def test_manual_mode_lock():
    cfg = _make_config(routing_mode="manual", manual_target="heavy_local")
    decision = decide_route_rules(
        messages=[{"role": "user", "content": "hi"}],
        request_params={"model": "auto"},
        config=cfg,
        models_list=SAMPLE_MODELS,
    )
    assert decision.lane == "heavy_local"
    assert decision.model_id == "llama-3.2-3b-instruct-q4"


@pytest.mark.asyncio
async def test_smart_judge_classifies_and_falls_back_on_timeout():
    cfg = _make_config(routing_mode="smart_judge")

    async def judge_heavy(_msgs, _cfg):
        return "HEAVY"

    d1 = await decide_route(
        messages=[{"role": "user", "content": "Hello"}],
        request_params={"model": "auto"},
        models_list=SAMPLE_MODELS,
        config=cfg,
        fast_model_loaded=True,
        judge_fn=judge_heavy,
    )
    assert d1.lane == "heavy_local"
    assert "Smart Judge" in d1.reason

    async def judge_timeout(_msgs, _cfg):
        raise asyncio.TimeoutError("Judge timed out")

    d2 = await decide_route(
        messages=[{"role": "user", "content": "Hello"}],
        request_params={"model": "auto"},
        models_list=SAMPLE_MODELS,
        config=cfg,
        fast_model_loaded=True,
        judge_fn=judge_timeout,
    )
    assert d2.lane == "fast_local"
    assert "Judge fallback" in d2.reason
