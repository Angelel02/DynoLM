"""Smart routing engine (auto_rules, smart_judge, manual), token & cost estimators, and request log."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import re
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional

import httpx

from backend.config import AppConfig, CLOUD_PROVIDERS, config_manager
from backend.providers.base import extract_text_content

COMPLEXITY_KEYWORD_RE = re.compile(
    r"\b("
    r"debug|refactor|architect|optimize|implement|algorithm|analyze|compare|"
    r"explain in detail|step by step|write a script|sql|regex|math|prove|summarize"
    r")\b",
    re.IGNORECASE,
)

STACK_TRACE_RE = re.compile(r"(Traceback|Exception|Error:)", re.IGNORECASE)

JudgeCallable = Callable[[List[Dict[str, Any]], AppConfig], Awaitable[str]]


@dataclass
class RouteDecision:
    """Result of evaluating routing rules for an incoming chat completion."""

    lane: str  # "fast_local" | "heavy_local" | "cloud"
    provider: str  # "local" | "gemini" | "openai" | "claude" | "deepseek"
    model_id: str
    model_name: str
    reason: str
    estimated_input_tokens: int


class RoutingHistory:
    """In-memory ring buffer of recent routing decisions for the API & Connect view."""

    def __init__(self, maxlen: int = 50) -> None:
        self._entries: Deque[Dict[str, Any]] = deque(maxlen=maxlen)

    def add(
        self,
        decision: RouteDecision,
        tok_s: Optional[float] = None,
        ttft_ms: Optional[float] = None,
        cost_usd: float = 0.0,
    ) -> None:
        self._entries.appendleft(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "lane": decision.lane,
                "provider": decision.provider,
                "model": decision.model_name,
                "model_id": decision.model_id,
                "estimated_tokens": decision.estimated_input_tokens,
                "tok_s": tok_s,
                "ttft_ms": ttft_ms,
                "cost_usd": cost_usd,
                "reason": decision.reason,
            }
        )

    def list_recent(self, limit: int = 10) -> List[Dict[str, Any]]:
        return list(self._entries)[:limit]


routing_history = RoutingHistory()


def estimate_tokens(messages: List[Dict[str, Any]]) -> int:
    """Fast zero-dependency token estimator (~3.8 chars/token + message framing)."""
    if not messages:
        return 1
    total_chars = sum(len(extract_text_content(m.get("content"))) for m in messages)
    return max(1, int(total_chars / 3.8)) + 15 * len(messages)


def _latest_user_text(messages: List[Dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if str(msg.get("role", "")).lower() == "user":
            return extract_text_content(msg.get("content"))
    return extract_text_content(messages[-1].get("content")) if messages else ""


def _resolve_local_model_for_lane(
    lane: str,
    config: AppConfig,
    models_by_id: Dict[str, Dict[str, Any]],
) -> tuple[str, Dict[str, Any]]:
    """Pick the configured downloaded local model for fast_local or heavy_local, with safe fallback."""
    downloaded = [m for m in models_by_id.values() if m.get("downloaded")]
    if not downloaded:
        raise FileNotFoundError(
            "No local GGUF models are downloaded yet. Visit 'Models & Benchmark' to download one."
        )

    preferred_id = config.fast_model_id if lane == "fast_local" else config.heavy_model_id
    fallback_id = config.heavy_model_id if lane == "fast_local" else config.fast_model_id

    if preferred_id and preferred_id in models_by_id and models_by_id[preferred_id].get("downloaded"):
        return lane, models_by_id[preferred_id]

    if fallback_id and fallback_id in models_by_id and models_by_id[fallback_id].get("downloaded"):
        actual_lane = "heavy_local" if fallback_id == config.heavy_model_id else "fast_local"
        return actual_lane, models_by_id[fallback_id]

    # Pick smallest for fast_local, largest for heavy_local
    sorted_dl = sorted(downloaded, key=lambda m: float(m.get("size_gb") or 0.0))
    chosen = sorted_dl[0] if lane == "fast_local" else sorted_dl[-1]
    return lane, chosen


def _build_cloud_decision(
    provider: str,
    config: AppConfig,
    reason: str,
    estimated_tokens: int,
) -> RouteDecision:
    api_key = (config.api_keys.get(provider) or "").strip()
    if not api_key:
        raise ValueError(
            f"Cloud provider '{provider}' has no API key configured. Add one in Settings."
        )
    cloud_model = config.cloud_models.get(provider) or provider
    return RouteDecision(
        lane="cloud",
        provider=provider,
        model_id=cloud_model,
        model_name=cloud_model,
        reason=reason,
        estimated_input_tokens=estimated_tokens,
    )


def decide_route_rules(
    messages: List[Dict[str, Any]],
    request_params: Dict[str, Any],
    config: AppConfig,
    models_list: List[Dict[str, Any]],
) -> RouteDecision:
    """Deterministic routing evaluation for overrides, overflow guardrails, manual, and auto_rules."""
    models_by_id = {m["id"]: m for m in models_list}
    est_tokens = estimate_tokens(messages)
    requested_model = str(request_params.get("model") or "auto").strip()
    force_cloud = bool(request_params.get("force_cloud"))

    # 1. Explicit virtual or exact model overrides
    if requested_model == "local-fast":
        actual_lane, model = _resolve_local_model_for_lane("fast_local", config, models_by_id)
        return RouteDecision(
            lane=actual_lane,
            provider="local",
            model_id=model["id"],
            model_name=model["name"],
            reason="Explicit virtual model: local-fast",
            estimated_input_tokens=est_tokens,
        )

    if requested_model == "local-heavy":
        actual_lane, model = _resolve_local_model_for_lane("heavy_local", config, models_by_id)
        return RouteDecision(
            lane=actual_lane,
            provider="local",
            model_id=model["id"],
            model_name=model["name"],
            reason="Explicit virtual model: local-heavy",
            estimated_input_tokens=est_tokens,
        )

    if requested_model.startswith("cloud-"):
        target_provider = requested_model.split("cloud-", 1)[1].lower()
        if target_provider in CLOUD_PROVIDERS:
            return _build_cloud_decision(
                target_provider,
                config,
                f"Explicit virtual model: {requested_model}",
                est_tokens,
            )

    if requested_model != "auto" and requested_model in models_by_id:
        m = models_by_id[requested_model]
        if not m.get("downloaded"):
            raise FileNotFoundError(f"Requested model '{requested_model}' is not downloaded.")
        lane = "fast_local" if requested_model == config.fast_model_id else "heavy_local"
        return RouteDecision(
            lane=lane,
            provider="local",
            model_id=m["id"],
            model_name=m["name"],
            reason=f"Explicit local model: {m['name']}",
            estimated_input_tokens=est_tokens,
        )

    # 2. Manual cloud escalation or Cloud Overflow Guardrail
    active_cloud = config.active_cloud_provider
    has_active_cloud_key = bool((config.api_keys.get(active_cloud) or "").strip())

    if force_cloud:
        return _build_cloud_decision(
            active_cloud, config, "Manual cloud escalation", est_tokens
        )

    if config.cloud_overflow_enabled and has_active_cloud_key:
        threshold = int(config.cloud_overflow_token_threshold or 3000)
        if est_tokens > threshold:
            return _build_cloud_decision(
                active_cloud,
                config,
                f"Context overflow ({est_tokens} > {threshold} tokens)",
                est_tokens,
            )

    # 3. Manual mode
    if config.routing_mode == "manual":
        target = config.manual_target
        if target == "cloud":
            return _build_cloud_decision(
                active_cloud, config, "Manual lock -> Cloud", est_tokens
            )
        lane_target = "heavy_local" if target == "heavy_local" else "fast_local"
        actual_lane, model = _resolve_local_model_for_lane(lane_target, config, models_by_id)
        return RouteDecision(
            lane=actual_lane,
            provider="local",
            model_id=model["id"],
            model_name=model["name"],
            reason=f"Manual lock -> {actual_lane.replace('_', ' ').title()}",
            estimated_input_tokens=est_tokens,
        )

    # 4. Deterministic Auto-Rules heuristic
    latest_text = _latest_user_text(messages)
    heavy_reason: Optional[str] = None

    if "```" in latest_text:
        heavy_reason = "Code block detected -> Heavy Local"
    elif STACK_TRACE_RE.search(latest_text):
        heavy_reason = "Stack trace / error detected -> Heavy Local"
    elif len(latest_text) > 350:
        heavy_reason = "Long prompt (>350 chars) -> Heavy Local"
    elif est_tokens > 1500:
        heavy_reason = f"Deep conversation ({est_tokens} tokens) -> Heavy Local"
    else:
        kw_match = COMPLEXITY_KEYWORD_RE.search(latest_text)
        if kw_match:
            heavy_reason = f"Task intent ('{kw_match.group(1)}') -> Heavy Local"

    if heavy_reason:
        actual_lane, model = _resolve_local_model_for_lane("heavy_local", config, models_by_id)
        if actual_lane != "heavy_local":
            heavy_reason = f"{heavy_reason} (fallback to available local)"
        return RouteDecision(
            lane=actual_lane,
            provider="local",
            model_id=model["id"],
            model_name=model["name"],
            reason=heavy_reason,
            estimated_input_tokens=est_tokens,
        )

    actual_lane, model = _resolve_local_model_for_lane("fast_local", config, models_by_id)
    return RouteDecision(
        lane=actual_lane,
        provider="local",
        model_id=model["id"],
        model_name=model["name"],
        reason="Quick query -> Fast Local lane",
        estimated_input_tokens=est_tokens,
    )


async def default_smart_judge(messages: List[Dict[str, Any]], config: AppConfig) -> str:
    """Query the already-loaded fast local model with a 4s timeout to classify complexity."""
    latest = _latest_user_text(messages)[:1200]
    url = f"http://127.0.0.1:{config.llama_port}/v1/chat/completions"
    payload = {
        "model": config.fast_model_id or "local",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Classify the user's latest prompt complexity. Reply with ONLY one word: "
                    "FAST (simple chat, greeting, short fact, quick rewrite), "
                    "HEAVY (coding, debugging, math, multi-step reasoning, deep analysis), or "
                    "CLOUD (requires massive knowledge, frontier reasoning, or very complex architecture)."
                ),
            },
            {"role": "user", "content": latest},
        ],
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": False,
    }
    timeout = httpx.Timeout(2.0, read=4.0)
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        return str((choices[0].get("message") or {}).get("content") or "").strip().upper()


async def decide_route(
    messages: List[Dict[str, Any]],
    request_params: Dict[str, Any],
    models_list: List[Dict[str, Any]],
    config: Optional[AppConfig] = None,
    fast_model_loaded: bool = False,
    judge_fn: Optional[JudgeCallable] = None,
) -> RouteDecision:
    """Evaluate routing decision, supporting smart_judge with deterministic fallback."""
    cfg = config or config_manager.get()
    base_decision = decide_route_rules(messages, request_params, cfg, models_list)

    requested_model = str(request_params.get("model") or "auto").strip()
    is_auto_unforced = (
        requested_model == "auto"
        and not request_params.get("force_cloud")
        and cfg.routing_mode == "smart_judge"
        and not base_decision.reason.startswith("Context overflow")
    )

    if not is_auto_unforced:
        return base_decision

    if not fast_model_loaded and judge_fn is None:
        return base_decision

    caller = judge_fn or default_smart_judge
    est_tokens = estimate_tokens(messages)
    models_by_id = {m["id"]: m for m in models_list}

    try:
        verdict_raw = await caller(messages, cfg)
        verdict = verdict_raw.strip().upper()
        if "CLOUD" in verdict:
            active_cloud = cfg.active_cloud_provider
            if cfg.cloud_overflow_enabled and (cfg.api_keys.get(active_cloud) or "").strip():
                return _build_cloud_decision(
                    active_cloud, cfg, "Smart Judge -> Cloud", est_tokens
                )
            lane, model = _resolve_local_model_for_lane("heavy_local", cfg, models_by_id)
            return RouteDecision(
                lane=lane,
                provider="local",
                model_id=model["id"],
                model_name=model["name"],
                reason="Smart Judge -> Heavy Local (CLOUD mapped locally)",
                estimated_input_tokens=est_tokens,
            )
        if "HEAVY" in verdict:
            lane, model = _resolve_local_model_for_lane("heavy_local", cfg, models_by_id)
            return RouteDecision(
                lane=lane,
                provider="local",
                model_id=model["id"],
                model_name=model["name"],
                reason="Smart Judge -> Heavy Local",
                estimated_input_tokens=est_tokens,
            )
        if "FAST" in verdict:
            lane, model = _resolve_local_model_for_lane("fast_local", cfg, models_by_id)
            return RouteDecision(
                lane=lane,
                provider="local",
                model_id=model["id"],
                model_name=model["name"],
                reason="Smart Judge -> Fast Local",
                estimated_input_tokens=est_tokens,
            )
    except Exception:
        # Seamless fallback to deterministic auto_rules on timeout or error
        pass

    return RouteDecision(
        lane=base_decision.lane,
        provider=base_decision.provider,
        model_id=base_decision.model_id,
        model_name=base_decision.model_name,
        reason=f"{base_decision.reason} (Judge fallback)",
        estimated_input_tokens=base_decision.estimated_input_tokens,
    )


def decision_to_headers(decision: RouteDecision) -> Dict[str, str]:
    """Build custom HTTP response headers for immediate UI routing feedback."""
    return {
        "X-Router-Lane": decision.lane,
        "X-Router-Provider": decision.provider,
        "X-Router-Model": decision.model_name,
        "X-Router-Model-Id": decision.model_id,
        "X-Router-Reason": decision.reason,
    }


def decision_to_meta(decision: RouteDecision) -> Dict[str, Any]:
    return asdict(decision)
