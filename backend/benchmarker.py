"""Standardized hardware benchmark runner for loaded local GGUF models."""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx

from backend.config import config_manager
from backend.engine import engine_manager
from backend.hardware import detect_nvidia_gpus
from backend.providers.local_llama import is_template_parser_error

BENCHMARK_PROMPT = (
    "Write a concise 150-word technical explanation of how GPUs accelerate neural networks."
)


def parse_gpu_offload_from_logs(logs: List[str]) -> Dict[str, Any]:
    """Extract GPU layer offload counts from llama-server startup logs."""
    pattern = re.compile(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU", re.IGNORECASE)
    for line in reversed(logs):
        match = pattern.search(line)
        if match:
            offloaded = int(match.group(1))
            total = int(match.group(2))
            if offloaded == 0:
                status = f"CPU Only (0/{total} layers)"
                mode = "cpu"
            elif offloaded >= total:
                status = f"Full GPU ({offloaded}/{total} layers)"
                mode = "full_gpu"
            else:
                status = f"Partial GPU ({offloaded}/{total} layers)"
                mode = "partial_gpu"
            return {
                "offloaded_layers": offloaded,
                "total_layers": total,
                "gpu_offload_mode": mode,
                "gpu_offload_label": status,
            }
    ngl_pattern = re.compile(r"\(ngl=(\d+),", re.IGNORECASE)
    for line in reversed(logs):
        match = ngl_pattern.search(line)
        if match:
            ngl = int(match.group(1))
            if ngl == 0:
                return {
                    "offloaded_layers": 0,
                    "total_layers": None,
                    "gpu_offload_mode": "cpu",
                    "gpu_offload_label": "CPU Only (ngl=0)",
                }
            if ngl >= 99:
                return {
                    "offloaded_layers": None,
                    "total_layers": None,
                    "gpu_offload_mode": "full_gpu",
                    "gpu_offload_label": "Full GPU Offload (ngl=99)",
                }
            return {
                "offloaded_layers": ngl,
                "total_layers": None,
                "gpu_offload_mode": "partial_gpu",
                "gpu_offload_label": f"Partial GPU Offload (ngl={ngl})",
            }
    return {
        "offloaded_layers": None,
        "total_layers": None,
        "gpu_offload_mode": "unknown",
        "gpu_offload_label": "Unknown Offload",
    }


def compute_rating_badge(gen_tok_s: float) -> str:
    """Assign human-friendly speed badge."""
    if gen_tok_s >= 45.0:
        return "Blazing (>45 tok/s)"
    if gen_tok_s >= 20.0:
        return "Smooth (20-45 tok/s)"
    if gen_tok_s >= 10.0:
        return "Usable (10-20 tok/s)"
    return "Slow (<10 tok/s - Try smaller model)"


async def run_benchmark(model_id: str) -> Dict[str, Any]:
    """Load the model if needed, run deterministic streaming completion, and save metrics."""
    await engine_manager.ensure_model_loaded(model_id)
    cfg = config_manager.get()
    url = f"http://127.0.0.1:{cfg.llama_port}/v1/chat/completions"

    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": BENCHMARK_PROMPT}],
        "temperature": 0.0,
        "max_tokens": 160,
        "stream": True,
    }

    start_ts = time.perf_counter()
    first_token_ts: Optional[float] = None
    token_chunks = 0
    timings: Dict[str, Any] = {}
    completion_tokens_usage: Optional[int] = None

    timeout = httpx.Timeout(20.0, read=180.0)
    for attempt in range(2):
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            async with client.stream("POST", url, json=payload) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    err_text = body.decode("utf-8", errors="replace")
                    if attempt == 0 and is_template_parser_error(resp.status_code, err_text):
                        engine_manager.mark_needs_skip_chat_parsing(model_id)
                        await engine_manager.ensure_model_loaded(model_id)
                        continue
                    resp.raise_for_status()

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

                    if isinstance(chunk.get("timings"), dict):
                        timings.update(chunk["timings"])
                    if isinstance(chunk.get("usage"), dict):
                        if chunk["usage"].get("completion_tokens"):
                            completion_tokens_usage = int(chunk["usage"]["completion_tokens"])

                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content") or delta.get("reasoning_content") or ""
                        if content:
                            if first_token_ts is None:
                                first_token_ts = time.perf_counter()
                            token_chunks += 1
                break

    end_ts = time.perf_counter()
    ttft_ms = round(((first_token_ts or end_ts) - start_ts) * 1000.0, 1)
    gen_seconds = max(0.05, end_ts - (first_token_ts or start_ts))
    tokens_generated = completion_tokens_usage or max(1, token_chunks)

    predicted_per_sec = timings.get("predicted_per_second")
    prompt_per_sec = timings.get("prompt_per_second")

    if predicted_per_sec is not None:
        gen_tok_s = round(float(predicted_per_sec), 2)
    else:
        gen_tok_s = round(tokens_generated / gen_seconds, 2)

    prompt_tok_s = round(float(prompt_per_sec), 2) if prompt_per_sec is not None else None

    offload_info = parse_gpu_offload_from_logs(engine_manager.get_logs())
    nv_gpus = await asyncio.to_thread(detect_nvidia_gpus)
    post_free_vram = nv_gpus[0].free_vram_gb if nv_gpus else None

    result = {
        "model_id": model_id,
        "ttft_ms": ttft_ms,
        "gen_tok_s": gen_tok_s,
        "prompt_tok_s": prompt_tok_s,
        "tokens_generated": tokens_generated,
        "rating": compute_rating_badge(gen_tok_s),
        "post_load_free_vram_gb": post_free_vram,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **offload_info,
    }
    config_manager.record_benchmark(model_id, result)
    return result
