"""Base provider contract, OpenAI schema normalizers, and cost estimator."""

from __future__ import annotations

import json
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple


# Approximate USD per 1M tokens: (input_per_1m, output_per_1m)
CLOUD_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    # Gemini
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    # OpenAI
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    # Claude
    "claude-sonnet-4-5-20250929": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-opus": (15.00, 75.00),
    # DeepSeek
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
}

PROVIDER_DEFAULT_PRICING: Dict[str, Tuple[float, float]] = {
    "local": (0.0, 0.0),
    "gemini": (0.15, 0.60),
    "openai": (0.15, 0.60),
    "claude": (3.00, 15.00),
    "deepseek": (0.27, 1.10),
}


def estimate_cost_usd(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Estimate USD cost for a request; always 0.0 for local inference."""
    if provider in ("local", "local_llama", "fast_local", "heavy_local"):
        return 0.0
    model_lower = (model or "").lower()
    rates = PROVIDER_DEFAULT_PRICING.get(provider, (0.0, 0.0))
    for key, val in CLOUD_PRICING_PER_1M.items():
        if key in model_lower:
            rates = val
            break
    in_cost = (max(0, prompt_tokens) / 1_000_000.0) * rates[0]
    out_cost = (max(0, completion_tokens) / 1_000_000.0) * rates[1]
    return round(in_cost + out_cost, 6)


def extract_text_content(content: Any) -> str:
    """Normalize OpenAI string or multi-part content list into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(parts)
    return str(content)


def new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def make_openai_completion(
    model: str,
    content: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    finish_reason: str = "stop",
    completion_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a standard OpenAI chat.completion response dictionary."""
    return {
        "id": completion_id or new_completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def make_openai_chunk(
    completion_id: str,
    model: str,
    content: Optional[str] = None,
    role: Optional[str] = None,
    finish_reason: Optional[str] = None,
    usage: Optional[Dict[str, int]] = None,
    x_router_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a standard OpenAI chat.completion.chunk SSE payload."""
    delta: Dict[str, Any] = {}
    if role is not None:
        delta["role"] = role
    if content is not None and content != "":
        delta["content"] = content

    chunk: Dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        chunk["usage"] = usage
    if x_router_meta is not None:
        chunk["x_router_meta"] = x_router_meta
    return chunk


def format_sse_data(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class BaseProvider(ABC):
    """Abstract provider interface for local and cloud LLM backends."""

    @abstractmethod
    async def chat_completion(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a non-streaming completion and return an OpenAI chat.completion dict."""

    @abstractmethod
    async def chat_completion_stream(
        self, request_data: Dict[str, Any]
    ) -> AsyncIterator[Dict[str, Any]]:
        """Yield OpenAI chat.completion.chunk dicts."""
