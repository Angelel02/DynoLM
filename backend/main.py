"""FastAPI server, OpenAI-compatible smart router endpoints, and local dashboard APIs."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import signal
import time
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.benchmarker import run_benchmark
from backend.chats import chat_store
from backend.catalog import (
    add_custom_model,
    get_model_by_id,
    inspect_hf_repo,
    list_all_models,
)
from backend.hf_discovery import (
    fetch_recommended_models,
    inspect_hf_repo_live,
    search_hf_models,
)
from backend.config import (
    AppConfig,
    CLOUD_PROVIDERS,
    CONFIG_PATH,
    FRONTEND_DIR,
    MODELS_DIR,
    config_manager,
)
from backend.downloader import download_manager
from backend.engine import engine_manager
from backend.hardware import detect_nvidia_gpus, profile_hardware
from backend.providers import (
    AnthropicProvider,
    BaseProvider,
    GeminiProvider,
    LocalLlamaProvider,
    OpenAICompatProvider,
    estimate_cost_usd,
)
from backend.router import (
    RouteDecision,
    decide_route,
    decision_to_headers,
    decision_to_meta,
    routing_history,
)


def _initialize_defaults_if_first_run() -> None:
    """Populate hardware-matched default model IDs and context size on first boot."""
    config_manager.ensure_dirs()
    existed = CONFIG_PATH.exists()
    cfg = config_manager.load()
    if not existed or (cfg.fast_model_id is None and cfg.heavy_model_id is None):
        hw = profile_hardware()
        rec_ctx = int(hw.get("recommended_ctx", 4096))
        patch: Dict[str, Any] = {
            "fast_model_id": cfg.fast_model_id or hw.get("recommended_fast_model_id"),
            "heavy_model_id": cfg.heavy_model_id or hw.get("recommended_heavy_model_id"),
            "context_size": rec_ctx,
            "cloud_overflow_token_threshold": int(rec_ctx * 0.75),
        }
        config_manager.update(patch)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _initialize_defaults_if_first_run()
    try:
        yield
    finally:
        await engine_manager.stop_engine()


def build_allowed_origins(cfg: Optional[AppConfig] = None) -> List[str]:
    """Build strict localhost/loopback CORS origin whitelist from config."""
    active = cfg or config_manager.get()
    port = int(active.server_port or 8080)
    origins = [f"http://127.0.0.1:{port}", f"http://localhost:{port}"]
    for extra in active.extra_cors_origins or []:
        cleaned = str(extra).strip().rstrip("/")
        if cleaned and cleaned != "*" and cleaned not in origins:
            origins.append(cleaned)
    return origins


app = FastAPI(
    title="DynoLM",
    description="Standalone Windows Local AI Auto-Router & Hardware Optimizer",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=build_allowed_origins(config_manager.load()),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-DynoLM-Client"],
    expose_headers=[
        "X-Router-Lane",
        "X-Router-Provider",
        "X-Router-Model",
        "X-Router-Model-Id",
        "X-Router-Reason",
    ],
)


@app.exception_handler(Exception)
async def _unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": str(exc)})


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class EngineStartRequest(BaseModel):
    model_id: str


class CustomRepoInspectRequest(BaseModel):
    repo_id: str


class CustomModelCreateRequest(BaseModel):
    hf_repo: str
    filename: str
    name: Optional[str] = None
    size_gb: float = 0.0
    role: str = "both"


class HfDownloadRequest(BaseModel):
    repo_id: str
    filename: Optional[str] = None
    role: str = "auto"
    license: Optional[str] = None


class ProviderTestRequest(BaseModel):
    api_key: Optional[str] = None
    model: Optional[str] = None


class ChatSaveRequest(BaseModel):
    title: Optional[str] = None
    memory_enabled: bool = True
    selected_model: str = "auto"
    messages: List[Dict[str, Any]] = Field(default_factory=list)


class ChatCompletionRequest(BaseModel):
    model: str = "auto"
    messages: List[Dict[str, Any]]
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    stop: Optional[Any] = None
    force_cloud: bool = False


# ---------------------------------------------------------------------------
# Provider Builder
# ---------------------------------------------------------------------------


def _build_provider(decision: RouteDecision) -> BaseProvider:
    cfg = config_manager.get()
    if decision.provider == "local":
        return LocalLlamaProvider(llama_port=cfg.llama_port)

    api_key = (cfg.api_keys.get(decision.provider) or "").strip()
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail=f"API key for '{decision.provider}' is not configured.",
        )

    if decision.provider == "gemini":
        return GeminiProvider(api_key=api_key, model=decision.model_id)
    if decision.provider == "claude":
        return AnthropicProvider(api_key=api_key, model=decision.model_id)
    if decision.provider in ("openai", "deepseek"):
        return OpenAICompatProvider(
            provider_name=decision.provider, api_key=api_key, model=decision.model_id
        )
    raise HTTPException(status_code=400, detail=f"Unsupported provider: {decision.provider}")


# ---------------------------------------------------------------------------
# OpenAI-Compatible /v1 Endpoints
# ---------------------------------------------------------------------------


@app.get("/v1/models")
async def list_openai_models() -> Dict[str, Any]:
    """Return virtual router models and downloaded local models in OpenAI schema."""
    cfg = config_manager.get()
    hw = await asyncio.to_thread(profile_hardware)
    models = list_all_models(hw_profile=hw)
    now_ts = int(time.time())

    data: List[Dict[str, Any]] = [
        {"id": "auto", "object": "model", "created": now_ts, "owned_by": "dynolm-router"},
        {"id": "local-fast", "object": "model", "created": now_ts, "owned_by": "dynolm-local"},
        {"id": "local-heavy", "object": "model", "created": now_ts, "owned_by": "dynolm-local"},
    ]
    for provider in CLOUD_PROVIDERS:
        data.append(
            {
                "id": f"cloud-{provider}",
                "object": "model",
                "created": now_ts,
                "owned_by": provider,
                "configured": bool((cfg.api_keys.get(provider) or "").strip()),
            }
        )
    for m in models:
        if m.get("downloaded"):
            data.append(
                {
                    "id": m["id"],
                    "object": "model",
                    "created": now_ts,
                    "owned_by": "dynolm-gguf",
                }
            )
    return {"object": "list", "data": data}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, body: ChatCompletionRequest) -> Any:
    """Smart router endpoint supporting streaming & non-streaming OpenAI chat completions."""
    if not body.messages:
        raise HTTPException(status_code=400, detail="'messages' must be a non-empty list.")

    is_dashboard = (
        request.headers.get("X-DynoLM-Client", "").strip().lower() == "dashboard"
    )
    cfg = config_manager.get()
    hw = await asyncio.to_thread(profile_hardware)
    models = list_all_models(hw_profile=hw)

    fast_loaded = bool(
        cfg.fast_model_id
        and engine_manager.current_model_id == cfg.fast_model_id
        and engine_manager.is_running()
    )

    try:
        decision = await decide_route(
            messages=body.messages,
            request_params=body.model_dump(),
            models_list=models,
            config=cfg,
            fast_model_loaded=fast_loaded,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    provider = _build_provider(decision)
    request_dict = body.model_dump(exclude_none=True)
    request_dict["model"] = decision.model_id
    headers = decision_to_headers(decision)

    if not body.stream:
        start_ts = time.perf_counter()
        if decision.provider == "local":
            try:
                await engine_manager.ensure_model_loaded(decision.model_id)
            except Exception as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc

        try:
            result = await provider.chat_completion(request_dict)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        elapsed = max(0.05, time.perf_counter() - start_ts)
        usage = result.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or decision.estimated_input_tokens)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        timings = result.get("timings") or {}
        tok_s = (
            round(float(timings["predicted_per_second"]), 2)
            if timings.get("predicted_per_second") is not None
            else (round(completion_tokens / elapsed, 2) if completion_tokens else None)
        )
        ttft_ms = round(elapsed * 1000.0, 1)
        cost_usd = estimate_cost_usd(
            decision.provider, decision.model_id, prompt_tokens, completion_tokens
        )

        meta = {
            **decision_to_meta(decision),
            "ttft_ms": ttft_ms,
            "tokens_per_sec": tok_s,
            "estimated_cost_usd": cost_usd,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
        if is_dashboard:
            result["x_router_meta"] = meta
        routing_history.add(decision, tok_s=tok_s, ttft_ms=ttft_ms, cost_usd=cost_usd)
        return JSONResponse(content=result, headers=headers)

    # Streaming SSE response
    async def sse_generator() -> AsyncIterator[str]:
        import json

        # Flush a harmless SSE comment immediately so headers arrive at client right away
        yield ": dynolm-stream-open\n\n" if is_dashboard else ": keep-alive\n\n"

        if decision.provider == "local":
            needs_swap = (
                engine_manager.current_model_id != decision.model_id
                or not engine_manager.is_running()
            )
            load_task = asyncio.create_task(
                engine_manager.ensure_model_loaded(decision.model_id)
            )
            last_msg = ""
            try:
                while not load_task.done():
                    if is_dashboard and needs_swap:
                        eng_status = engine_manager.get_status()
                        msg = eng_status.get("status_message") or f"Loading {decision.model_name}..."
                        if eng_status.get("startup_elapsed_sec", 0) <= 8.0:
                            msg = f"Loading {decision.model_name}..."
                        if msg != last_msg:
                            last_msg = msg
                            status_payload = {
                                "type": "router_status",
                                "status": "swapping",
                                "message": msg,
                                "meta": decision_to_meta(decision),
                            }
                            yield f"event: router_status\ndata: {json.dumps(status_payload)}\n\n"
                    else:
                        yield ": keep-alive\n\n"
                    try:
                        await asyncio.wait_for(asyncio.shield(load_task), timeout=2.0)
                    except asyncio.TimeoutError:
                        continue
                await load_task
            except Exception as exc:
                err_obj = {"error": {"message": str(exc), "type": "engine_error"}}
                yield f"data: {json.dumps(err_obj)}\n\n"
                yield "data: [DONE]\n\n"
                return

        start_ts = time.perf_counter()
        first_token_ts: Optional[float] = None
        chunk_tokens = 0
        prompt_tokens = decision.estimated_input_tokens
        completion_tokens = 0
        predicted_per_sec: Optional[float] = None
        last_id = "chatcmpl-stream"

        try:
            async for chunk in provider.chat_completion_stream(request_dict):
                last_id = chunk.get("id") or last_id
                if isinstance(chunk.get("timings"), dict):
                    pps = chunk["timings"].get("predicted_per_second")
                    if pps is not None:
                        predicted_per_sec = float(pps)

                if isinstance(chunk.get("usage"), dict):
                    if chunk["usage"].get("prompt_tokens") is not None:
                        prompt_tokens = int(chunk["usage"]["prompt_tokens"])
                    if chunk["usage"].get("completion_tokens") is not None:
                        completion_tokens = int(chunk["usage"]["completion_tokens"])

                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        if first_token_ts is None:
                            first_token_ts = time.perf_counter()
                        chunk_tokens += 1

                if not is_dashboard:
                    out_chunk = {
                        "id": chunk.get("id") or last_id,
                        "object": "chat.completion.chunk",
                        "created": chunk.get("created") or int(time.time()),
                        "model": chunk.get("model") or decision.model_id,
                        "choices": choices,
                    }
                    if chunk.get("usage") is not None:
                        out_chunk["usage"] = chunk["usage"]
                else:
                    out_chunk = chunk

                yield f"data: {json.dumps(out_chunk, ensure_ascii=False)}\n\n"
        except Exception as exc:
            err_obj = {"error": {"message": str(exc), "type": "provider_error"}}
            yield f"data: {json.dumps(err_obj)}\n\n"
            yield "data: [DONE]\n\n"
            return

        end_ts = time.perf_counter()
        ttft_ms = round(((first_token_ts or end_ts) - start_ts) * 1000.0, 1)
        gen_secs = max(0.05, end_ts - (first_token_ts or start_ts))
        final_completion_tokens = completion_tokens or chunk_tokens
        tok_s = (
            round(predicted_per_sec, 2)
            if predicted_per_sec is not None
            else (round(final_completion_tokens / gen_secs, 2) if final_completion_tokens else 0.0)
        )
        cost_usd = estimate_cost_usd(
            decision.provider, decision.model_id, prompt_tokens, final_completion_tokens
        )

        routing_history.add(decision, tok_s=tok_s, ttft_ms=ttft_ms, cost_usd=cost_usd)

        if is_dashboard:
            meta_chunk = {
                "id": last_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": decision.model_id,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": final_completion_tokens,
                    "total_tokens": prompt_tokens + final_completion_tokens,
                },
                "x_router_meta": {
                    **decision_to_meta(decision),
                    "ttft_ms": ttft_ms,
                    "tokens_per_sec": tok_s,
                    "estimated_cost_usd": cost_usd,
                },
            }
            yield f"data: {json.dumps(meta_chunk, ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            **headers,
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# Hardware & Engine APIs
# ---------------------------------------------------------------------------


@app.get("/api/hardware")
async def api_hardware() -> Dict[str, Any]:
    """Return live GPU/VRAM, CPU, RAM, disk profile and tier recommendation."""
    return await asyncio.to_thread(profile_hardware)


@app.get("/api/engine/status")
async def api_engine_status() -> Dict[str, Any]:
    """Return llama-server binary status, running state, PID, uptime, and live free VRAM."""
    binary = await asyncio.to_thread(download_manager.get_binary_status)
    engine_state = engine_manager.get_status()
    nv = await asyncio.to_thread(detect_nvidia_gpus)
    live_vram = None
    if nv:
        live_vram = {
            "total_vram_gb": nv[0].total_vram_gb,
            "free_vram_gb": nv[0].free_vram_gb,
            "used_vram_gb": round(max(0.0, nv[0].total_vram_gb - nv[0].free_vram_gb), 2),
        }
    return {
        **engine_state,
        "binary": binary,
        "live_vram": live_vram,
    }


@app.get("/api/engine/binary-status")
async def api_binary_status() -> Dict[str, Any]:
    return await asyncio.to_thread(download_manager.get_binary_status)


@app.post("/api/engine/install-binary")
async def api_install_binary() -> Dict[str, Any]:
    hw = await asyncio.to_thread(profile_hardware)
    return download_manager.start_binary_install(backend=hw.get("backend", "cpu"))


@app.get("/api/engine/install-progress")
async def api_install_progress() -> Dict[str, Any]:
    return download_manager.get_binary_install_progress()


@app.post("/api/engine/start")
async def api_engine_start(body: EngineStartRequest) -> Dict[str, Any]:
    try:
        return await engine_manager.ensure_model_loaded(body.model_id)
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/engine/stop")
async def api_engine_stop() -> Dict[str, Any]:
    return await engine_manager.stop_engine()


@app.get("/api/engine/logs")
async def api_engine_logs() -> Dict[str, Any]:
    return {"lines": engine_manager.get_logs()}


# ---------------------------------------------------------------------------
# Models & Benchmark APIs
# ---------------------------------------------------------------------------


@app.get("/api/models")
async def api_list_models() -> Dict[str, Any]:
    hw = await asyncio.to_thread(profile_hardware)
    models = list_all_models(hw_profile=hw)
    downloads = download_manager.get_all_downloads()
    for m in models:
        m["download"] = downloads.get(m["id"])
    return {"models": models, "tier": hw.get("tier")}


@app.get("/api/models/recommended")
async def api_recommended_models(force_refresh: bool = False) -> Dict[str, Any]:
    hw = await asyncio.to_thread(profile_hardware)
    return await fetch_recommended_models(hw, force_refresh=force_refresh)


@app.get("/api/models/explore")
async def api_explore_models(
    q: str = "",
    sort: str = "trending",
    fits_only: bool = True,
    trusted_only: bool = False,
    category: str = "all",
    limit: int = 24,
) -> Dict[str, Any]:
    hw = await asyncio.to_thread(profile_hardware)
    return await search_hf_models(
        query=q,
        hw_profile=hw,
        sort=sort,
        fits_only=fits_only,
        trusted_only=trusted_only,
        category=category,
        limit=max(1, min(60, limit)),
    )


@app.get("/api/models/local")
async def api_local_models() -> Dict[str, Any]:
    hw = await asyncio.to_thread(profile_hardware)
    cfg = config_manager.get()
    all_models = list_all_models(hw_profile=hw)
    downloads = download_manager.get_all_downloads()
    installed = []
    total_gb = 0.0
    for m in all_models:
        m["download"] = downloads.get(m["id"])
        if m.get("downloaded"):
            total_gb += float(m.get("actual_size_gb") or m.get("size_gb") or 0.0)
            installed.append(m)
    return {
        "models": installed,
        "total_disk_gb": round(total_gb, 2),
        "fast_model_id": cfg.fast_model_id,
        "heavy_model_id": cfg.heavy_model_id,
        "benchmark_history": cfg.benchmark_history,
        "downloads": downloads,
    }


@app.post("/api/models/hf/inspect")
async def api_hf_inspect_repo(body: CustomRepoInspectRequest) -> Dict[str, Any]:
    hw = await asyncio.to_thread(profile_hardware)
    try:
        return await inspect_hf_repo_live(body.repo_id, hw)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _register_and_start_hf_download(
    repo_id: str,
    hw: Dict[str, Any],
    filename: Optional[str] = None,
    role: str = "auto",
    license_str: Optional[str] = None,
) -> Dict[str, Any]:
    inspected = await inspect_hf_repo_live(repo_id, hw)
    files = inspected.get("files") or []
    chosen_file: Optional[Dict[str, Any]] = None

    if filename:
        for f in files:
            if f["filename"] == filename or f["basename"] == Path(filename).name:
                chosen_file = f
                break
        if chosen_file is None:
            chosen_file = {
                "filename": filename,
                "basename": Path(filename).name,
                "size_gb": 2.5,
                "min_vram_gb": 3.0,
            }
    else:
        rec_name = inspected.get("recommended_filename")
        for f in files:
            if f["filename"] == rec_name:
                chosen_file = f
                break
        if chosen_file is None:
            raise ValueError(
                "No compatible single-file GGUF found in repository (repo may contain split shards only)."
            )

    usable = float(hw.get("usable_vram_gb") or 0.0)
    resolved_role = role
    if resolved_role == "auto":
        if chosen_file["size_gb"] <= 1.8 or (usable > 0 and chosen_file["min_vram_gb"] <= usable * 0.5):
            resolved_role = "fast"
        else:
            resolved_role = "heavy"

    # Reuse existing registered entry if already present
    existing_match = None
    for m in list_all_models(hw_profile=hw):
        if (
            str(m.get("hf_repo") or "").lower() == repo_id.strip().lower()
            and str(m.get("local_filename") or "").lower() == chosen_file["basename"].lower()
        ):
            existing_match = m
            break

    if existing_match:
        entry = existing_match
    else:
        entry = add_custom_model(
            hf_repo=repo_id,
            filename=chosen_file["filename"],
            name=Path(chosen_file["basename"]).stem,
            size_gb=float(chosen_file.get("size_gb") or 2.5),
            role=resolved_role,
            min_vram_gb=float(chosen_file.get("min_vram_gb") or 3.0),
            license_str=license_str,
        )

    model_id = entry["id"]
    refreshed = get_model_by_id(model_id, hw_profile=hw)
    if refreshed and refreshed.get("downloaded"):
        return {
            "model_id": model_id,
            "filename": chosen_file["basename"],
            "status": "completed",
            "model": refreshed,
        }

    dl_state = download_manager.start_model_download(model_id)
    return {
        "model_id": model_id,
        "filename": chosen_file["basename"],
        "status": dl_state.get("status", "downloading"),
        "model": refreshed or entry,
    }


@app.post("/api/models/hf/download")
async def api_hf_download_model(body: HfDownloadRequest) -> Dict[str, Any]:
    hw = await asyncio.to_thread(profile_hardware)
    try:
        return await _register_and_start_hf_download(
            repo_id=body.repo_id,
            hw=hw,
            filename=body.filename,
            role=body.role,
            license_str=body.license,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/models/recommended-setup")
async def api_recommended_setup() -> Dict[str, Any]:
    """Assign and download the #1 Fast and #1 Heavy models for the user's hardware tier."""
    hw = await asyncio.to_thread(profile_hardware)
    rec_ctx = int(hw.get("recommended_ctx", 4096))
    fast_id: Optional[str] = None
    heavy_id: Optional[str] = None
    started: List[str] = []

    try:
        rec = await fetch_recommended_models(hw)
        rec_models = rec.get("models") or []
        fast_pick = next((m for m in rec_models if m.get("recommended_role") == "fast"), None)
        heavy_pick = next(
            (
                m
                for m in rec_models
                if m.get("recommended_role") == "heavy"
                and (not fast_pick or m.get("repo_id") != fast_pick.get("repo_id"))
            ),
            None,
        )

        if fast_pick and fast_pick.get("repo_id"):
            if rec.get("source") == "offline_fallback" and get_model_by_id(fast_pick["id"], hw_profile=hw):
                fast_id = fast_pick["id"]
            else:
                res_fast = await _register_and_start_hf_download(
                    fast_pick["repo_id"], hw, role="fast", license_str=fast_pick.get("license")
                )
                fast_id = res_fast["model_id"]
                if res_fast["status"] == "downloading":
                    started.append(fast_id)

        if heavy_pick and heavy_pick.get("repo_id"):
            if rec.get("source") == "offline_fallback" and get_model_by_id(heavy_pick["id"], hw_profile=hw):
                heavy_id = heavy_pick["id"]
            else:
                res_heavy = await _register_and_start_hf_download(
                    heavy_pick["repo_id"], hw, role="heavy", license_str=heavy_pick.get("license")
                )
                heavy_id = res_heavy["model_id"]
                if res_heavy["status"] == "downloading":
                    started.append(heavy_id)
    except Exception:
        pass

    # Fallback cleanly to curated tier recommendations if live picks failed
    if not fast_id:
        fast_id = hw["recommended_fast_model_id"]
    if not heavy_id:
        heavy_id = hw["recommended_heavy_model_id"]

    config_manager.update(
        {
            "fast_model_id": fast_id,
            "heavy_model_id": heavy_id,
            "context_size": rec_ctx,
            "cloud_overflow_token_threshold": int(rec_ctx * 0.75),
        }
    )

    for mid in dict.fromkeys([fast_id, heavy_id]):
        m = get_model_by_id(mid, hw_profile=hw)
        if m and not m.get("downloaded") and mid not in started:
            download_manager.start_model_download(mid)
            started.append(mid)

    return {
        "fast_model_id": fast_id,
        "heavy_model_id": heavy_id,
        "context_size": rec_ctx,
        "downloads_started": started,
    }


@app.get("/api/models/downloads")
async def api_model_downloads() -> Dict[str, Any]:
    return {"downloads": download_manager.get_all_downloads()}


@app.post("/api/models/{model_id}/download")
async def api_download_model(model_id: str) -> Dict[str, Any]:
    try:
        return download_manager.start_model_download(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/models/{model_id}/cancel")
async def api_cancel_download(model_id: str) -> Dict[str, Any]:
    return download_manager.cancel_model_download(model_id)


@app.post("/api/models/custom/inspect")
async def api_inspect_custom_repo(body: CustomRepoInspectRequest) -> Dict[str, Any]:
    hw = await asyncio.to_thread(profile_hardware)
    try:
        return await inspect_hf_repo_live(body.repo_id, hw)
    except Exception:
        try:
            files = await asyncio.to_thread(inspect_hf_repo, body.repo_id)
            return {"repo_id": body.repo_id.strip(), "recommended_filename": None, "files": files}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/models/custom")
async def api_add_custom_model(body: CustomModelCreateRequest) -> Dict[str, Any]:
    try:
        entry = add_custom_model(
            hf_repo=body.hf_repo,
            filename=body.filename,
            name=body.name,
            size_gb=body.size_gb,
            role=body.role,
        )
        return {"model": entry}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/models/{model_id}")
async def api_delete_model(model_id: str) -> Dict[str, Any]:
    model = get_model_by_id(model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")

    if engine_manager.current_model_id == model_id and engine_manager.is_running():
        await engine_manager.stop_engine()

    download_manager.cancel_model_download(model_id)

    deleted_files: List[str] = []
    if model.get("local_path"):
        p = Path(model["local_path"])
        if p.exists():
            p.unlink()
            deleted_files.append(p.name)
    if model.get("local_filename"):
        part = MODELS_DIR / f"{model['local_filename']}.part"
        if part.exists():
            part.unlink()

    cfg = config_manager.get()
    patch: Dict[str, Any] = {}
    if model.get("is_custom"):
        patch["custom_models"] = [
            m for m in (cfg.custom_models or []) if m.get("id") != model_id
        ]
    if cfg.fast_model_id == model_id:
        patch["fast_model_id"] = None
    if cfg.heavy_model_id == model_id:
        patch["heavy_model_id"] = None
    if patch:
        config_manager.update(patch)

    return {"deleted": model_id, "files_removed": deleted_files}


@app.post("/api/benchmark/{model_id}")
async def api_benchmark_model(model_id: str) -> Dict[str, Any]:
    try:
        return await run_benchmark(model_id)
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Config, Routing History & Cloud Provider Testing APIs
# ---------------------------------------------------------------------------


@app.get("/api/config")
async def api_get_config() -> Dict[str, Any]:
    return config_manager.get_public_dict()


@app.put("/api/config")
async def api_put_config(request: Request) -> Dict[str, Any]:
    try:
        patch = await request.json()
        if not isinstance(patch, dict):
            raise ValueError("Request body must be a JSON object.")
        config_manager.update(patch)
        return config_manager.get_public_dict()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/router/history")
async def api_router_history() -> Dict[str, Any]:
    return {"history": routing_history.list_recent(20)}


@app.post("/api/providers/{provider}/test")
async def api_test_provider(
    provider: str, body: Optional[ProviderTestRequest] = None
) -> Dict[str, Any]:
    provider_lower = provider.lower().strip()
    if provider_lower not in CLOUD_PROVIDERS:
        raise HTTPException(status_code=404, detail=f"Unknown provider '{provider}'.")

    cfg = config_manager.get()
    submitted_key = (body.api_key or "").strip() if body and body.api_key else ""
    existing_key = (cfg.api_keys.get(provider_lower) or "").strip()

    # Ignore masked preview if user clicked Test without changing the key input
    from backend.config import mask_api_key

    if not submitted_key or submitted_key == mask_api_key(existing_key):
        api_key = existing_key
    else:
        api_key = submitted_key

    if not api_key:
        raise HTTPException(
            status_code=400, detail=f"No API key provided or saved for {provider_lower}."
        )

    model = (
        (body.model or "").strip()
        if body and body.model
        else cfg.cloud_models.get(provider_lower, "")
    )

    try:
        if provider_lower == "gemini":
            adapter: BaseProvider = GeminiProvider(api_key=api_key, model=model or "gemini-2.5-flash")
        elif provider_lower == "claude":
            adapter = AnthropicProvider(
                api_key=api_key, model=model or "claude-sonnet-4-5-20250929"
            )
        else:
            adapter = OpenAICompatProvider(
                provider_name=provider_lower,
                api_key=api_key,
                model=model or ("gpt-4o-mini" if provider_lower == "openai" else "deepseek-chat"),
            )

        t0 = time.perf_counter()
        res = await adapter.chat_completion(
            {
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 8,
                "temperature": 0.0,
            }
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        reply = (
            ((res.get("choices") or [{}])[0].get("message") or {}).get("content") or "OK"
        ).strip()
        return {
            "ok": True,
            "provider": provider_lower,
            "model": model,
            "latency_ms": latency_ms,
            "reply": reply[:80],
        }
    except Exception as exc:
        return {
            "ok": False,
            "provider": provider_lower,
            "model": model,
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# Saved Chat History APIs
# ---------------------------------------------------------------------------


@app.get("/api/chats")
async def api_list_chats() -> Dict[str, Any]:
    return {"chats": chat_store.list_chats()}


@app.post("/api/chats")
async def api_create_chat(body: ChatSaveRequest) -> Dict[str, Any]:
    chat = chat_store.create_chat(
        title=body.title or "New Chat",
        memory_enabled=body.memory_enabled,
        selected_model=body.selected_model,
        messages=body.messages,
    )
    return {"chat": chat}


@app.get("/api/chats/{chat_id}")
async def api_get_chat(chat_id: str) -> Dict[str, Any]:
    chat = chat_store.get_chat(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found.")
    return {"chat": chat}


@app.put("/api/chats/{chat_id}")
async def api_update_chat(chat_id: str, request: Request) -> Dict[str, Any]:
    patch = await request.json()
    if not isinstance(patch, dict):
        raise HTTPException(status_code=400, detail="Body must be a JSON object.")
    chat = chat_store.update_chat(chat_id, patch)
    return {"chat": chat}


@app.delete("/api/chats/{chat_id}")
async def api_delete_chat(chat_id: str) -> Dict[str, Any]:
    deleted = chat_store.delete_chat(chat_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Chat not found.")
    return {"deleted": chat_id}


# ---------------------------------------------------------------------------
# Static Frontend Mount (must remain last so /api & /v1 routes take priority)
# ---------------------------------------------------------------------------

if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


def _install_signal_handlers() -> None:
    def _handle_exit(_signum: int, _frame: Any) -> None:
        engine_manager.stop_engine_sync()
        raise SystemExit(0)

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_exit)
            except Exception:
                pass


_install_signal_handlers()
