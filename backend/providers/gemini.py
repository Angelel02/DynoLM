"""Google Gemini REST/SSE provider adapter normalized to OpenAI schema."""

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

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def build_gemini_payload(request_data: Dict[str, Any]) -> Dict[str, Any]:
    """Convert OpenAI chat messages & parameters into Gemini generateContent payload."""
    system_parts: List[str] = []
    contents: List[Dict[str, Any]] = []

    for msg in request_data.get("messages", []):
        role = str(msg.get("role", "user")).lower()
        text = extract_text_content(msg.get("content"))
        if role == "system":
            if text:
                system_parts.append(text)
            continue
        gemini_role = "model" if role == "assistant" else "user"
        contents.append({"role": gemini_role, "parts": [{"text": text}]})

    if not contents:
        contents.append({"role": "user", "parts": [{"text": "Hello"}]})

    payload: Dict[str, Any] = {"contents": contents}
    if system_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

    gen_cfg: Dict[str, Any] = {}
    if request_data.get("temperature") is not None:
        gen_cfg["temperature"] = float(request_data["temperature"])
    if request_data.get("top_p") is not None:
        gen_cfg["topP"] = float(request_data["top_p"])
    if request_data.get("max_tokens") is not None:
        gen_cfg["maxOutputTokens"] = int(request_data["max_tokens"])
    if request_data.get("stop"):
        stop_val = request_data["stop"]
        gen_cfg["stopSequences"] = stop_val if isinstance(stop_val, list) else [str(stop_val)]
    if gen_cfg:
        payload["generationConfig"] = gen_cfg

    return payload


def _map_gemini_finish_reason(reason: Optional[str]) -> Optional[str]:
    if not reason:
        return None
    upper = reason.upper()
    if upper == "STOP":
        return "stop"
    if upper == "MAX_TOKENS":
        return "length"
    if upper in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT"):
        return "content_filter"
    return "stop"


def parse_gemini_response(data: Dict[str, Any], model: str) -> Dict[str, Any]:
    """Normalize a non-streaming Gemini JSON response to OpenAI chat.completion."""
    candidates = data.get("candidates") or []
    text_parts: List[str] = []
    finish_reason = "stop"
    if candidates:
        cand = candidates[0]
        finish_reason = _map_gemini_finish_reason(cand.get("finishReason")) or "stop"
        parts = (cand.get("content") or {}).get("parts") or []
        for p in parts:
            if isinstance(p, dict) and p.get("text"):
                text_parts.append(str(p["text"]))

    usage_meta = data.get("usageMetadata") or {}
    prompt_tokens = int(usage_meta.get("promptTokenCount") or 0)
    completion_tokens = int(usage_meta.get("candidatesTokenCount") or 0)
    return make_openai_completion(
        model=model,
        content="".join(text_parts),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
    )


def normalize_gemini_sse_chunk(
    data: Dict[str, Any], completion_id: str, model: str
) -> Optional[Dict[str, Any]]:
    """Normalize a single Gemini SSE JSON object into an OpenAI chat.completion.chunk."""
    candidates = data.get("candidates") or []
    text_parts: List[str] = []
    finish_reason: Optional[str] = None

    if candidates:
        cand = candidates[0]
        finish_reason = _map_gemini_finish_reason(cand.get("finishReason"))
        parts = (cand.get("content") or {}).get("parts") or []
        for p in parts:
            if isinstance(p, dict) and p.get("text"):
                text_parts.append(str(p["text"]))

    usage_meta = data.get("usageMetadata") or {}
    usage = None
    if usage_meta:
        pt = int(usage_meta.get("promptTokenCount") or 0)
        ct = int(usage_meta.get("candidatesTokenCount") or 0)
        usage = {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": int(usage_meta.get("totalTokenCount") or (pt + ct)),
        }

    content = "".join(text_parts)
    if not content and finish_reason is None and usage is None:
        return None

    return make_openai_chunk(
        completion_id=completion_id,
        model=model,
        content=content or None,
        finish_reason=finish_reason,
        usage=usage,
    )


class GeminiProvider(BaseProvider):
    """Calls Google Gemini Generative Language REST/SSE endpoints."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        if not api_key or not api_key.strip():
            raise ValueError("Missing Google Gemini API key.")
        self.api_key = api_key.strip()
        self.model = model

    def _headers(self) -> Dict[str, str]:
        return {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    async def chat_completion(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{GEMINI_API_BASE}/{self.model}:generateContent"
        payload = build_gemini_payload(request_data)
        timeout = httpx.Timeout(20.0, read=120.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, headers=self._headers(), json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text[:300]}")
            return parse_gemini_response(resp.json(), self.model)

    async def chat_completion_stream(
        self, request_data: Dict[str, Any]
    ) -> AsyncIterator[Dict[str, Any]]:
        url = f"{GEMINI_API_BASE}/{self.model}:streamGenerateContent?alt=sse"
        payload = build_gemini_payload(request_data)
        completion_id = new_completion_id()
        timeout = httpx.Timeout(20.0, read=120.0)

        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", url, headers=self._headers(), json=payload) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise RuntimeError(
                        f"Gemini API error ({resp.status_code}): "
                        f"{body.decode('utf-8', errors='replace')[:300]}"
                    )
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    try:
                        data = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    chunk = normalize_gemini_sse_chunk(data, completion_id, self.model)
                    if chunk is not None:
                        yield chunk
