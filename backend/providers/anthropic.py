"""Anthropic Claude Messages API adapter normalized to OpenAI schema."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from backend.providers.base import (
    BaseProvider,
    extract_text_content,
    make_openai_chunk,
    make_openai_completion,
    new_completion_id,
)

ANTHROPIC_ENDPOINT = "https://api.anthropic.com/v1/messages"


def build_anthropic_payload(request_data: Dict[str, Any], stream: bool) -> Dict[str, Any]:
    """Convert OpenAI chat messages & params into Anthropic /v1/messages payload."""
    system_parts: List[str] = []
    messages: List[Dict[str, str]] = []

    for msg in request_data.get("messages", []):
        role = str(msg.get("role", "user")).lower()
        text = extract_text_content(msg.get("content"))
        if role == "system":
            if text:
                system_parts.append(text)
            continue
        mapped_role = "assistant" if role == "assistant" else "user"
        # Anthropic requires alternating roles or merges nicely if adjacent
        if messages and messages[-1]["role"] == mapped_role:
            messages[-1]["content"] = f"{messages[-1]['content']}\n\n{text}"
        else:
            messages.append({"role": mapped_role, "content": text})

    if not messages:
        messages.append({"role": "user", "content": "Hello"})

    payload: Dict[str, Any] = {
        "model": request_data.get("_target_model") or "claude-sonnet-4-5-20250929",
        "messages": messages,
        "max_tokens": int(request_data.get("max_tokens") or 4096),
        "stream": stream,
    }
    if system_parts:
        payload["system"] = "\n\n".join(system_parts)
    if request_data.get("temperature") is not None:
        payload["temperature"] = float(request_data["temperature"])
    if request_data.get("top_p") is not None:
        payload["top_p"] = float(request_data["top_p"])
    if request_data.get("stop"):
        stop_val = request_data["stop"]
        payload["stop_sequences"] = stop_val if isinstance(stop_val, list) else [str(stop_val)]

    return payload


def _map_anthropic_stop_reason(reason: Optional[str]) -> Optional[str]:
    if not reason:
        return None
    if reason == "max_tokens":
        return "length"
    return "stop"


def parse_anthropic_response(data: Dict[str, Any], model: str) -> Dict[str, Any]:
    """Normalize a non-streaming Anthropic Messages response to OpenAI chat.completion."""
    blocks = data.get("content") or []
    text = "".join(
        str(b.get("text") or "")
        for b in blocks
        if isinstance(b, dict) and b.get("type") == "text"
    )
    usage = data.get("usage") or {}
    prompt_tokens = int(usage.get("input_tokens") or 0)
    completion_tokens = int(usage.get("output_tokens") or 0)
    finish_reason = _map_anthropic_stop_reason(data.get("stop_reason")) or "stop"
    return make_openai_completion(
        model=model,
        content=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
    )


def normalize_anthropic_sse_event(
    event_type: str,
    data: Dict[str, Any],
    completion_id: str,
    model: str,
    usage_tracker: Optional[Dict[str, int]] = None,
) -> Optional[Dict[str, Any]]:
    """Normalize an Anthropic SSE event payload into an OpenAI chat.completion.chunk."""
    if event_type == "message_start":
        msg_usage = (data.get("message") or {}).get("usage") or {}
        if usage_tracker is not None and "input_tokens" in msg_usage:
            usage_tracker["prompt_tokens"] = int(msg_usage["input_tokens"] or 0)
        return make_openai_chunk(completion_id=completion_id, model=model, role="assistant")

    if event_type == "content_block_delta":
        delta = data.get("delta") or {}
        if delta.get("type") == "text_delta":
            text = delta.get("text") or ""
            if text:
                return make_openai_chunk(
                    completion_id=completion_id,
                    model=model,
                    content=text,
                )
        return None

    if event_type == "message_delta":
        delta = data.get("delta") or {}
        stop_reason = _map_anthropic_stop_reason(delta.get("stop_reason"))
        msg_usage = data.get("usage") or {}
        out_tokens = int(msg_usage.get("output_tokens") or 0)
        in_tokens = (usage_tracker or {}).get("prompt_tokens", 0)
        usage = {
            "prompt_tokens": in_tokens,
            "completion_tokens": out_tokens,
            "total_tokens": in_tokens + out_tokens,
        }
        return make_openai_chunk(
            completion_id=completion_id,
            model=model,
            finish_reason=stop_reason or "stop",
            usage=usage,
        )

    return None


class AnthropicProvider(BaseProvider):
    """Calls Anthropic Messages REST/SSE API."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-5-20250929") -> None:
        if not api_key or not api_key.strip():
            raise ValueError("Missing Anthropic API key.")
        self.api_key = api_key.strip()
        self.model = model

    def _headers(self) -> Dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

    async def chat_completion(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        req = dict(request_data, _target_model=self.model)
        payload = build_anthropic_payload(req, stream=False)
        timeout = httpx.Timeout(20.0, read=120.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(ANTHROPIC_ENDPOINT, headers=self._headers(), json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"Anthropic API error ({resp.status_code}): {resp.text[:300]}")
            return parse_anthropic_response(resp.json(), self.model)

    async def chat_completion_stream(
        self, request_data: Dict[str, Any]
    ) -> AsyncIterator[Dict[str, Any]]:
        req = dict(request_data, _target_model=self.model)
        payload = build_anthropic_payload(req, stream=True)
        completion_id = new_completion_id()
        usage_tracker: Dict[str, int] = {"prompt_tokens": 0}
        current_event = ""
        timeout = httpx.Timeout(20.0, read=120.0)

        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST", ANTHROPIC_ENDPOINT, headers=self._headers(), json=payload
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise RuntimeError(
                        f"Anthropic API error ({resp.status_code}): "
                        f"{body.decode('utf-8', errors='replace')[:300]}"
                    )
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("event:"):
                        current_event = line[6:].strip()
                        continue
                    if line.startswith("data:"):
                        raw = line[5:].strip()
                        try:
                            data = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        ev = current_event or str(data.get("type") or "")
                        chunk = normalize_anthropic_sse_event(
                            ev, data, completion_id, self.model, usage_tracker
                        )
                        if chunk is not None:
                            yield chunk
