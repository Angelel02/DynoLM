"""Local llama-server.exe provider adapter with automatic chat-parser fallback."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict, Optional

import httpx

from backend.providers.base import BaseProvider, make_openai_chunk, new_completion_id


def is_template_parser_error(status_code: int, body_text: str) -> bool:
    """Detect llama-server HTTP 400 errors caused by Jinja PEG parser generation."""
    if status_code != 400:
        return False
    return (
        "Unable to generate parser for this template" in body_text
        or "Automatic parser generation failed" in body_text
    )


class LocalLlamaProvider(BaseProvider):
    """Calls the managed local llama-server.exe OpenAI-compatible HTTP endpoint."""

    def __init__(self, llama_port: int = 9931, engine_mgr: Optional[Any] = None) -> None:
        self.base_url = f"http://127.0.0.1:{llama_port}/v1/chat/completions"
        self._engine_mgr = engine_mgr

    def _get_engine(self) -> Any:
        if self._engine_mgr is not None:
            return self._engine_mgr
        from backend.engine import engine_manager

        return engine_manager

    @staticmethod
    def _build_payload(request_data: Dict[str, Any], stream: bool) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": request_data.get("model", "local"),
            "messages": request_data["messages"],
            "stream": stream,
        }
        for key in (
            "temperature",
            "max_tokens",
            "top_p",
            "stop",
            "presence_penalty",
            "frequency_penalty",
        ):
            if key in request_data and request_data[key] is not None:
                payload[key] = request_data[key]
        return payload

    async def chat_completion(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        payload = self._build_payload(request_data, stream=False)
        model_id = str(request_data.get("model") or "")
        timeout = httpx.Timeout(20.0, read=180.0)

        for attempt in range(2):
            async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                resp = await client.post(self.base_url, json=payload)
                if resp.status_code < 400:
                    return resp.json()
                err_text = resp.text
                if attempt == 0 and model_id and is_template_parser_error(resp.status_code, err_text):
                    mgr = self._get_engine()
                    mgr.mark_needs_skip_chat_parsing(model_id)
                    await mgr.ensure_model_loaded(model_id)
                    continue
                raise RuntimeError(f"llama-server error ({resp.status_code}): {err_text[:300]}")

        raise RuntimeError("llama-server failed after retry.")

    async def chat_completion_stream(
        self, request_data: Dict[str, Any]
    ) -> AsyncIterator[Dict[str, Any]]:
        payload = self._build_payload(request_data, stream=True)
        completion_id = new_completion_id()
        model_name = str(request_data.get("model") or "local")
        timeout = httpx.Timeout(20.0, read=180.0)

        for attempt in range(2):
            async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                async with client.stream("POST", self.base_url, json=payload) as resp:
                    if resp.status_code >= 400:
                        body = await resp.aread()
                        err_text = body.decode("utf-8", errors="replace")
                        if (
                            attempt == 0
                            and model_name
                            and is_template_parser_error(resp.status_code, err_text)
                        ):
                            mgr = self._get_engine()
                            mgr.mark_needs_skip_chat_parsing(model_name)
                            await mgr.ensure_model_loaded(model_name)
                            continue
                        raise RuntimeError(
                            f"llama-server error ({resp.status_code}): {err_text[:300]}"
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
                        chunk.setdefault("model", model_name)
                        if "choices" not in chunk:
                            yield make_openai_chunk(completion_id, model_name)
                        else:
                            yield chunk
                    return
