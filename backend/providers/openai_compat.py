"""OpenAI and DeepSeek OpenAI-compatible provider adapter."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict

import httpx

from backend.providers.base import BaseProvider, new_completion_id

OPENAI_COMPAT_ENDPOINTS = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "deepseek": "https://api.deepseek.com/chat/completions",
}


class OpenAICompatProvider(BaseProvider):
    """Calls OpenAI or DeepSeek REST/SSE chat completions APIs."""

    def __init__(self, provider_name: str, api_key: str, model: str) -> None:
        if provider_name not in OPENAI_COMPAT_ENDPOINTS:
            raise ValueError(f"Unsupported OpenAI-compatible provider: {provider_name}")
        if not api_key or not api_key.strip():
            raise ValueError(f"Missing API key for {provider_name}.")
        self.provider_name = provider_name
        self.endpoint = OPENAI_COMPAT_ENDPOINTS[provider_name]
        self.api_key = api_key.strip()
        self.model = model

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _build_payload(self, request_data: Dict[str, Any], stream: bool) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": request_data["messages"],
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        for key in ("temperature", "max_tokens", "top_p", "stop"):
            if key in request_data and request_data[key] is not None:
                payload[key] = request_data[key]
        return payload

    async def chat_completion(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        payload = self._build_payload(request_data, stream=False)
        timeout = httpx.Timeout(20.0, read=120.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(self.endpoint, headers=self._headers(), json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"{self.provider_name} API error ({resp.status_code}): {resp.text[:300]}"
                )
            return resp.json()

    async def chat_completion_stream(
        self, request_data: Dict[str, Any]
    ) -> AsyncIterator[Dict[str, Any]]:
        payload = self._build_payload(request_data, stream=True)
        completion_id = new_completion_id()
        timeout = httpx.Timeout(20.0, read=120.0)

        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST", self.endpoint, headers=self._headers(), json=payload
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise RuntimeError(
                        f"{self.provider_name} API error ({resp.status_code}): "
                        f"{body.decode('utf-8', errors='replace')[:300]}"
                    )
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        chunk = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    chunk.setdefault("id", completion_id)
                    chunk.setdefault("object", "chat.completion.chunk")
                    chunk.setdefault("model", self.model)
                    yield chunk
