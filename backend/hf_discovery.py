"""Live Hugging Face Hub GGUF discovery, hygiene filtering, hardware ranking, and quant picker."""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

from backend.catalog import (
    CURATED_CATALOG,
    compute_compatibility,
    scan_local_gguf_files,
    slugify_model_id,
)
from backend.config import PROJECT_ROOT, config_manager

CACHE_PATH: Path = PROJECT_ROOT / "catalog_cache.json"
CACHE_TTL_SECONDS: int = 6 * 3600  # 6 hours
EXPLORE_CACHE_TTL_SECONDS: int = 5 * 60  # 5 minutes

HF_API_MODELS = "https://huggingface.co/api/models"
HF_HEADERS = {"User-Agent": "DynoLM/1.0"}

TRUSTED_PUBLISHERS: List[str] = [
    "unsloth",
    "bartowski",
    "lmstudio-community",
    "ggml-org",
    "Qwen",
]
TRUSTED_PUBLISHERS_LOWER = {p.lower() for p in TRUSTED_PUBLISHERS}

ALLOWED_PIPELINE_TAGS = {"text-generation", "image-text-to-text"}

ALLOWED_GGUF_ARCHITECTURES = {
    "llama",
    "qwen2",
    "qwen2moe",
    "qwen3",
    "qwen3moe",
    "gemma",
    "gemma2",
    "gemma3",
    "phi3",
    "mistral",
    "deepseek2",
    "starcoder2",
    "command-r",
    "granite",
    "internlm2",
    "olmo2",
    "smollm3",
}

BLOCKED_PIPELINE_TAGS = {
    "text-to-image",
    "image-to-image",
    "text-to-speech",
    "automatic-speech-recognition",
    "feature-extraction",
    "sentence-similarity",
    "audio-to-audio",
    "image-classification",
    "video-text-to-text",
}

BLOCKED_KEYWORDS = {
    "whisper",
    "flux",
    "sdxl",
    "stable-diffusion",
    "kokoro",
    "piper",
    "bark",
    "embed",
    "bge-",
    "e5-",
    "rerank",
    "jina-embeddings",
    "nomic-embed",
    "clip-",
    "mmproj-only",
    "tts",
}

QUANT_PREFERENCE_ORDER = [
    "Q4_K_M",
    "Q4_K_S",
    "IQ4_XS",
    "Q5_K_M",
    "Q3_K_M",
    "Q6_K",
    "Q8_0",
]

QUANT_PATTERNS = [
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ2_M",
    "Q2_K_L",
    "Q2_K",
    "IQ3_XXS",
    "IQ3_XS",
    "IQ3_S",
    "IQ3_M",
    "Q3_K_S",
    "Q3_K_M",
    "Q3_K_L",
    "IQ4_XS",
    "IQ4_NL",
    "Q4_K_S",
    "Q4_K_M",
    "Q4_0",
    "Q5_K_S",
    "Q5_K_M",
    "Q5_0",
    "Q6_K",
    "Q8_0",
    "BF16",
    "F16",
    "F32",
]

QUANT_QUALITY_NOTES: Dict[str, str] = {
    "Q4_K_M": "Recommended sweet spot",
    "Q4_K_S": "Compact 4-bit / fast",
    "IQ4_XS": "Compact / efficient 4-bit",
    "Q5_K_M": "High precision 5-bit",
    "Q5_K_S": "Balanced 5-bit",
    "Q6_K": "Near-lossless 6-bit",
    "Q8_0": "Maximum 8-bit fidelity",
    "Q3_K_M": "Tight VRAM 3-bit fallback",
    "Q3_K_S": "Small 3-bit / lower accuracy",
    "Q3_K_L": "Larger 3-bit",
    "IQ3_XS": "Ultra-compact 3-bit",
    "Q2_K": "Very aggressive quant",
    "IQ2_XS": "Very aggressive quant",
    "F16": "Unquantized 16-bit (huge)",
    "BF16": "Unquantized BF16 (huge)",
}

_CODING_RE = re.compile(
    r"(coder|codestral|devstral|starcoder|qwen2\.5-coder|deepseek-coder|\bcode\b)",
    re.IGNORECASE,
)
_REASONING_RE = re.compile(
    r"(\br1\b|[-_]r1(?:[-_]|$)|qwq|reasoning|think|thinking)",
    re.IGNORECASE,
)
_VISION_RE = re.compile(r"(-vl-|vision|llava)", re.IGNORECASE)
_MOE_RE = re.compile(r"(?:^|[-_/.])(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*b(?:[-_/.]|$)", re.IGNORECASE)
_PARAMS_RE = re.compile(
    r"(?:^|[-_/.])(\d+(?:\.\d+)?)\s*b(?=$|[-_/.]|a\d)", re.IGNORECASE
)
_SPLIT_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)

_cache_lock = threading.RLock()
_explore_cache: Dict[Tuple[str, str, bool, str], Tuple[float, List[Dict[str, Any]]]] = {}


def is_allowed_llm(item: Dict[str, Any]) -> bool:
    """Return True if a Hugging Face repo entry is a valid chat/LLM GGUF model."""
    repo_id = str(item.get("id") or "").lower()
    if not repo_id:
        return False

    pipeline_tag = item.get("pipeline_tag")
    pipeline_lower = str(pipeline_tag).lower() if pipeline_tag else None
    tags = [str(t).lower() for t in (item.get("tags") or [])]

    if pipeline_lower in BLOCKED_PIPELINE_TAGS:
        return False
    if any(t in BLOCKED_PIPELINE_TAGS for t in tags):
        return False

    for kw in BLOCKED_KEYWORDS:
        if kw in repo_id or any(kw in t for t in tags):
            return False

    if pipeline_lower in ALLOWED_PIPELINE_TAGS:
        return True

    if pipeline_lower is None:
        arch = str((item.get("gguf") or {}).get("architecture") or "").lower()
        if (
            "conversational" in tags
            or "text-generation" in tags
            or arch in ALLOWED_GGUF_ARCHITECTURES
        ):
            return True

    return False


def infer_categories(
    repo_id: str, tags: Optional[List[str]] = None, pipeline_tag: Optional[str] = None
) -> List[str]:
    """Classify a model into coding, reasoning, vision, and/or general."""
    blob = " ".join([repo_id] + [str(t) for t in (tags or [])])
    cats: List[str] = []
    if _CODING_RE.search(blob):
        cats.append("coding")
    if _REASONING_RE.search(blob):
        cats.append("reasoning")
    if pipeline_tag == "image-text-to-text" or _VISION_RE.search(blob):
        cats.append("vision")
    if not cats:
        cats.append("general")
    return cats


def extract_params_b(item: Dict[str, Any]) -> Optional[float]:
    """Extract parameter count in billions from gguf.total or fallback regex on repo_id."""
    gguf = item.get("gguf") or {}
    total = gguf.get("total")
    if isinstance(total, (int, float)) and total > 0:
        return round(float(total) / 1e9, 2)

    repo_id = str(item.get("id") or "")
    name_part = repo_id.split("/")[-1]

    moe_match = _MOE_RE.search(name_part)
    if moe_match:
        experts = float(moe_match.group(1))
        per_expert = float(moe_match.group(2))
        return round(experts * per_expert, 2)

    match = _PARAMS_RE.search(name_part)
    if match:
        val = float(match.group(1))
        if 0.05 <= val <= 1000.0:
            return round(val, 2)
    return None


def estimate_sizes_from_params(params_b: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
    """Estimate Q4_K_M GGUF size (GB) and minimum VRAM (GB) from parameter count."""
    if params_b is None or params_b <= 0:
        return (None, None)
    est_q4_size_gb = round(params_b * 0.62 + 0.25, 2)
    if params_b <= 4.0:
        kv_overhead = 0.5
    elif params_b <= 9.0:
        kv_overhead = 0.9
    else:
        kv_overhead = 1.4
    est_min_vram_gb = round(est_q4_size_gb + kv_overhead, 2)
    return (est_q4_size_gb, est_min_vram_gb)


def normalize_base_model_name(repo_id: str) -> str:
    """Normalize a HF repo ID to a base model key for publisher deduplication."""
    name = str(repo_id or "").split("/")[-1].lower()
    # Strip trailing packaging/quantization qualifiers repeatedly
    suffixes = (
        "-gguf",
        "_gguf",
        "-instruct",
        "-chat",
        "-it",
        "-fp16",
        "-bf16",
        "-qat",
        "-ud",
    )
    changed = True
    while changed:
        changed = False
        for suf in suffixes:
            if name.endswith(suf):
                name = name[: -len(suf)]
                changed = True
    return re.sub(r"[^a-z0-9]+", "", name) or repo_id.lower()


def parse_quant_tag(filename: str) -> str:
    """Extract canonical quantization label from a GGUF filename."""
    upper = Path(filename).name.upper()
    for q in QUANT_PATTERNS:
        if q in upper:
            return q
    return "GGUF"


def _local_repo_index() -> Tuple[Dict[str, Path], Dict[str, List[str]]]:
    """Map local files and custom_models repo IDs to downloaded status."""
    local_files = scan_local_gguf_files()
    cfg = config_manager.get()
    repo_to_local_ids: Dict[str, List[str]] = {}

    for entry in list(CURATED_CATALOG) + list(cfg.custom_models or []):
        repo = str(entry.get("hf_repo") or "").strip().lower()
        local_name = (
            entry.get("local_filename")
            or Path(entry.get("hf_filename") or "").name
            or ""
        ).lower()
        if repo and local_name and local_name in local_files:
            repo_to_local_ids.setdefault(repo, []).append(entry["id"])

    return local_files, repo_to_local_ids


def normalize_hf_candidate(
    item: Dict[str, Any],
    hw_profile: Dict[str, Any],
    repo_to_local_ids: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """Convert raw HF /api/models JSON item into a hardware-scored DynoLM model card."""
    repo_id = str(item.get("id") or "")
    author = repo_id.split("/")[0] if "/" in repo_id else str(item.get("author") or "")
    display_name = repo_id.split("/")[-1].replace("-GGUF", "").replace("-gguf", "")
    gguf = item.get("gguf") or {}
    tags = [str(t) for t in (item.get("tags") or [])]
    pipeline_tag = item.get("pipeline_tag")

    params_b = extract_params_b(item)
    est_q4_size_gb, est_min_vram_gb = estimate_sizes_from_params(params_b)

    if est_q4_size_gb is not None and est_min_vram_gb is not None:
        compat = compute_compatibility(
            {"min_vram_gb": est_min_vram_gb, "size_gb": est_q4_size_gb},
            hw_profile,
        )
    else:
        compat = "Unknown"

    local_map = repo_to_local_ids if repo_to_local_ids is not None else _local_repo_index()[1]
    local_ids = local_map.get(repo_id.lower(), [])
    categories = infer_categories(repo_id, tags, pipeline_tag)

    return {
        "id": slugify_model_id(repo_id),
        "repo_id": repo_id,
        "hf_repo": repo_id,
        "name": display_name,
        "author": author,
        "trusted": author.lower() in TRUSTED_PUBLISHERS_LOWER,
        "params_b": params_b,
        "est_q4_size_gb": est_q4_size_gb,
        "est_min_vram_gb": est_min_vram_gb,
        "size_gb": est_q4_size_gb or 0.0,
        "min_vram_gb": est_min_vram_gb or 0.0,
        "context_length": gguf.get("context_length"),
        "architecture": gguf.get("architecture"),
        "pipeline_tag": pipeline_tag,
        "compatibility": compat,
        "categories": categories,
        "downloads": int(item.get("downloads") or 0),
        "likes": int(item.get("likes") or 0),
        "trending_score": float(item.get("trendingScore") or 0.0),
        "last_modified": item.get("lastModified") or "",
        "downloaded": len(local_ids) > 0,
        "local_model_ids": local_ids,
        "license": _extract_license_from_tags(tags),
    }


def _extract_license_from_tags(tags: List[str]) -> str:
    for t in tags:
        tl = t.lower()
        if tl.startswith("license:"):
            return t.split(":", 1)[1]
    return "See Model Card"


# ---------------------------------------------------------------------------
# Disk Cache Helpers (catalog_cache.json)
# ---------------------------------------------------------------------------


def load_catalog_cache(cache_path: Path = CACHE_PATH) -> Optional[Dict[str, Any]]:
    with _cache_lock:
        if not cache_path.exists():
            return None
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("raw_candidates"), list):
                return data
        except Exception:
            return None
        return None


def save_catalog_cache(raw_candidates: List[Dict[str, Any]], cache_path: Path = CACHE_PATH) -> float:
    fetched_at = time.time()
    payload = {
        "fetched_at": fetched_at,
        "source": "huggingface",
        "raw_candidates": raw_candidates,
    }
    with _cache_lock:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, ensure_ascii=False))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, cache_path)
    return fetched_at


# ---------------------------------------------------------------------------
# Live Recommended Pipeline
# ---------------------------------------------------------------------------


def _score_candidate(card: Dict[str, Any]) -> float:
    compat_bonus = {"Optimal": 40.0, "Fits": 25.0, "Tight": 5.0}.get(
        card.get("compatibility", ""), -100.0
    )
    trust_bonus = 15.0 if card.get("trusted") else 0.0
    downloads = max(10, int(card.get("downloads") or 0))
    likes = max(0, int(card.get("likes") or 0))
    pop = min(30.0, math.log10(downloads) * 4.5 + math.log10(likes + 1) * 3.0)
    trending = min(15.0, math.log10(max(1.0, float(card.get("trending_score") or 0.0) + 1.0)) * 5.0)
    return compat_bonus + trust_bonus + pop + trending


def _assign_recommended_role(card: Dict[str, Any], hw_profile: Dict[str, Any]) -> str:
    tier = hw_profile.get("tier", "4gb")
    usable = float(hw_profile.get("usable_vram_gb") or 0.0)
    params_b = float(card.get("params_b") or 3.0)
    est_vram = float(card.get("est_min_vram_gb") or 2.0)

    if tier in ("cpu_only", "4gb"):
        return "fast" if params_b <= 2.2 else "heavy"
    if tier in ("6gb", "8gb"):
        if params_b <= 3.8 or (usable > 0 and est_vram <= usable * 0.48):
            return "fast"
        return "heavy"
    # 12gb / 16gb_plus
    if params_b <= 4.5 or (usable > 0 and est_vram <= usable * 0.40):
        return "fast"
    return "heavy"


def rank_and_deduplicate_recommended(
    raw_candidates: List[Dict[str, Any]],
    hw_profile: Dict[str, Any],
    limit: int = 24,
) -> List[Dict[str, Any]]:
    """Filter, score, deduplicate base models, and assemble diverse Fast + Heavy picks."""
    _, repo_to_local = _local_repo_index()
    scored: List[Dict[str, Any]] = []

    for item in raw_candidates:
        if not is_allowed_llm(item):
            continue
        card = normalize_hf_candidate(item, hw_profile, repo_to_local_ids=repo_to_local)
        if card["compatibility"] in ("Too Large", "Unknown"):
            continue
        card["score"] = round(_score_candidate(card), 2)
        card["recommended_role"] = _assign_recommended_role(card, hw_profile)
        scored.append(card)

    # Deduplicate by normalized base model name, keeping highest-scoring publisher copy
    best_by_base: Dict[str, Dict[str, Any]] = {}
    for card in scored:
        base_key = normalize_base_model_name(card["repo_id"])
        existing = best_by_base.get(base_key)
        if existing is None or card["score"] > existing["score"]:
            best_by_base[base_key] = card

    deduped = sorted(best_by_base.values(), key=lambda c: c["score"], reverse=True)

    # Ensure balanced Fast + Heavy + Coding + Reasoning representation
    selected: List[Dict[str, Any]] = []
    seen_ids = set()

    def _pick(predicate, count: int) -> None:
        taken = 0
        for c in deduped:
            if c["repo_id"] in seen_ids:
                continue
            if predicate(c):
                selected.append(c)
                seen_ids.add(c["repo_id"])
                taken += 1
                if taken >= count:
                    break

    _pick(lambda c: c["recommended_role"] == "fast", 4)
    _pick(lambda c: c["recommended_role"] == "heavy" and c["compatibility"] in ("Optimal", "Fits"), 5)
    _pick(lambda c: "coding" in c["categories"], 3)
    _pick(lambda c: "reasoning" in c["categories"], 2)
    _pick(lambda _c: True, limit)

    selected = selected[:limit]
    selected.sort(key=lambda c: c["score"], reverse=True)
    return selected


def _offline_fallback_recommended(
    hw_profile: Dict[str, Any], warning: Optional[str] = None
) -> Dict[str, Any]:
    """Return CURATED_CATALOG filtered to models that fit the user's GPU."""
    _, repo_to_local = _local_repo_index()
    models: List[Dict[str, Any]] = []
    for entry in CURATED_CATALOG:
        compat = compute_compatibility(entry, hw_profile)
        if compat == "Too Large":
            continue
        repo_id = entry["hf_repo"]
        local_ids = repo_to_local.get(repo_id.lower(), [])
        cats = infer_categories(repo_id, [entry.get("description", "")])
        models.append(
            {
                "id": entry["id"],
                "repo_id": repo_id,
                "hf_repo": repo_id,
                "name": entry["name"],
                "author": repo_id.split("/")[0],
                "trusted": True,
                "params_b": None,
                "est_q4_size_gb": entry["size_gb"],
                "est_min_vram_gb": entry["min_vram_gb"],
                "size_gb": entry["size_gb"],
                "min_vram_gb": entry["min_vram_gb"],
                "compatibility": compat,
                "categories": cats,
                "recommended_role": "fast" if entry["role"] == "fast" else "heavy",
                "downloads": 0,
                "likes": 0,
                "downloaded": len(local_ids) > 0,
                "local_model_ids": local_ids,
                "license": entry.get("license", "Apache-2.0"),
                "description": entry.get("description", ""),
            }
        )
    return {
        "source": "offline_fallback",
        "fetched_at": None,
        "hardware_tier": hw_profile.get("tier", "cpu_only"),
        "usable_vram_gb": hw_profile.get("usable_vram_gb", 0.0),
        "warning": warning,
        "models": models,
    }


async def _fetch_hf_models_query(
    client: httpx.AsyncClient, params: List[Tuple[str, str]]
) -> List[Dict[str, Any]]:
    expand_params = [
        ("expand[]", "gguf"),
        ("expand[]", "downloads"),
        ("expand[]", "likes"),
        ("expand[]", "tags"),
        ("expand[]", "pipeline_tag"),
        ("expand[]", "lastModified"),
    ]
    resp = await client.get(HF_API_MODELS, params=params + expand_params, headers=HF_HEADERS)
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, list) else []


async def fetch_recommended_models(
    hw_profile: Dict[str, Any],
    force_refresh: bool = False,
    cache_path: Path = CACHE_PATH,
) -> Dict[str, Any]:
    """Fetch, cache, and rank hardware-matched GGUF models from Hugging Face."""
    cached = load_catalog_cache(cache_path)
    now = time.time()
    if (
        not force_refresh
        and cached is not None
        and (now - float(cached.get("fetched_at") or 0)) < CACHE_TTL_SECONDS
    ):
        models = rank_and_deduplicate_recommended(cached["raw_candidates"], hw_profile)
        if models:
            return {
                "source": "cache",
                "fetched_at": cached["fetched_at"],
                "hardware_tier": hw_profile.get("tier", "cpu_only"),
                "usable_vram_gb": hw_profile.get("usable_vram_gb", 0.0),
                "warning": None,
                "models": models,
            }

    timeout = httpx.Timeout(10.0, read=10.0)
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            tasks = [
                _fetch_hf_models_query(
                    client,
                    [
                        ("author", pub),
                        ("filter", "gguf"),
                        ("sort", "trendingScore"),
                        ("direction", "-1"),
                        ("limit", "25"),
                    ],
                )
                for pub in TRUSTED_PUBLISHERS
            ]
            tasks.append(
                _fetch_hf_models_query(
                    client,
                    [
                        ("filter", "gguf"),
                        ("sort", "downloads"),
                        ("direction", "-1"),
                        ("limit", "40"),
                    ],
                )
            )
            batches = await asyncio.gather(*tasks, return_exceptions=True)

        merged_by_id: Dict[str, Dict[str, Any]] = {}
        errors: List[str] = []
        for batch in batches:
            if isinstance(batch, Exception):
                errors.append(str(batch))
                continue
            for item in batch:
                rid = item.get("id")
                if rid and is_allowed_llm(item):
                    merged_by_id[rid] = item

        if not merged_by_id:
            raise RuntimeError("; ".join(errors) if errors else "No models returned by Hugging Face.")

        raw_candidates = list(merged_by_id.values())
        fetched_at = save_catalog_cache(raw_candidates, cache_path=cache_path)
        models = rank_and_deduplicate_recommended(raw_candidates, hw_profile)
        if not models:
            return _offline_fallback_recommended(
                hw_profile, warning="No live HF models matched your hardware tier; showing built-in catalog."
            )
        return {
            "source": "huggingface",
            "fetched_at": fetched_at,
            "hardware_tier": hw_profile.get("tier", "cpu_only"),
            "usable_vram_gb": hw_profile.get("usable_vram_gb", 0.0),
            "warning": None,
            "models": models,
        }
    except Exception as exc:
        if cached and cached.get("raw_candidates"):
            models = rank_and_deduplicate_recommended(cached["raw_candidates"], hw_profile)
            if models:
                return {
                    "source": "cache",
                    "fetched_at": cached.get("fetched_at"),
                    "hardware_tier": hw_profile.get("tier", "cpu_only"),
                    "usable_vram_gb": hw_profile.get("usable_vram_gb", 0.0),
                    "warning": f"Using cached catalog (Hugging Face unreachable: {exc})",
                    "models": models,
                }
        return _offline_fallback_recommended(
            hw_profile,
            warning=f"Hugging Face unreachable ({exc}); showing offline curated catalog.",
        )


# ---------------------------------------------------------------------------
# Live Explore Search Pipeline
# ---------------------------------------------------------------------------


async def search_hf_models(
    query: str,
    hw_profile: Dict[str, Any],
    sort: str = "trending",
    fits_only: bool = True,
    trusted_only: bool = False,
    category: str = "all",
    limit: int = 24,
) -> Dict[str, Any]:
    """Live search Hugging Face GGUF models with hygiene, VRAM fit, and category filters."""
    q_clean = (query or "").strip()
    sort_map = {
        "trending": "trendingScore",
        "downloads": "downloads",
        "likes": "likes",
        "newest": "lastModified",
    }
    hf_sort = sort_map.get(sort, "trendingScore")
    cache_key = (q_clean.lower(), hf_sort, bool(trusted_only), category.lower())

    raw_items: Optional[List[Dict[str, Any]]] = None
    now = time.time()
    with _cache_lock:
        cached = _explore_cache.get(cache_key)
        if cached and (now - cached[0]) < EXPLORE_CACHE_TTL_SECONDS:
            raw_items = cached[1]

    warning: Optional[str] = None
    if raw_items is None:
        timeout = httpx.Timeout(10.0, read=10.0)
        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                collected: Dict[str, Dict[str, Any]] = {}

                # Direct org/repo lookup when user pastes an exact repo slug
                if "/" in q_clean and " " not in q_clean:
                    try:
                        direct_resp = await client.get(
                            f"{HF_API_MODELS}/{q_clean}",
                            params=[
                                ("expand[]", "gguf"),
                                ("expand[]", "downloads"),
                                ("expand[]", "likes"),
                                ("expand[]", "tags"),
                                ("expand[]", "pipeline_tag"),
                                ("expand[]", "lastModified"),
                            ],
                            headers=HF_HEADERS,
                        )
                        if direct_resp.status_code == 200:
                            d = direct_resp.json()
                            if isinstance(d, dict) and d.get("id"):
                                collected[d["id"]] = d
                    except Exception:
                        pass

                if trusted_only:
                    tasks = []
                    for pub in TRUSTED_PUBLISHERS:
                        p: List[Tuple[str, str]] = [
                            ("author", pub),
                            ("filter", "gguf"),
                            ("sort", hf_sort),
                            ("direction", "-1"),
                            ("limit", "20"),
                        ]
                        if q_clean:
                            p.append(("search", q_clean))
                        tasks.append(_fetch_hf_models_query(client, p))
                    batches = await asyncio.gather(*tasks, return_exceptions=True)
                    for b in batches:
                        if isinstance(b, list):
                            for item in b:
                                if item.get("id"):
                                    collected.setdefault(item["id"], item)
                else:
                    p = [
                        ("filter", "gguf"),
                        ("sort", hf_sort),
                        ("direction", "-1"),
                        ("limit", "60"),
                    ]
                    if q_clean:
                        p.append(("search", q_clean))
                    items = await _fetch_hf_models_query(client, p)
                    for item in items:
                        if item.get("id"):
                            collected.setdefault(item["id"], item)

                raw_items = list(collected.values())
                with _cache_lock:
                    _explore_cache[cache_key] = (now, raw_items)
        except Exception as exc:
            warning = f"Hugging Face search unavailable ({exc})."
            raw_items = []

    _, repo_to_local = _local_repo_index()
    results: List[Dict[str, Any]] = []
    cat_lower = (category or "all").lower()

    for item in raw_items:
        if not is_allowed_llm(item):
            continue
        card = normalize_hf_candidate(item, hw_profile, repo_to_local_ids=repo_to_local)
        if trusted_only and not card["trusted"]:
            continue
        if cat_lower != "all" and cat_lower not in card["categories"]:
            continue
        if fits_only and card["compatibility"] in ("Too Large", "Unknown"):
            continue
        results.append(card)
        if len(results) >= limit:
            break

    return {
        "query": q_clean,
        "total": len(results),
        "warning": warning,
        "models": results,
    }


# ---------------------------------------------------------------------------
# Quantization Inspector & Auto-Picker
# ---------------------------------------------------------------------------


def pick_best_quant(
    files: List[Dict[str, Any]], hw_profile: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Select the highest-value quant that fits the user's VRAM cleanly."""
    non_split = [f for f in files if not f.get("is_split")]
    if not non_split:
        return None

    fitting = [f for f in non_split if f.get("compatibility") in ("Optimal", "Fits")]
    pool = fitting if fitting else [f for f in non_split if f.get("compatibility") == "Tight"]
    if not pool:
        pool = non_split

    for preferred_quant in QUANT_PREFERENCE_ORDER:
        matches = [f for f in pool if f.get("quant") == preferred_quant]
        if matches:
            return matches[0]

    return min(pool, key=lambda f: float(f.get("size_gb") or 9999.0))


def score_repo_files(
    raw_tree_items: List[Dict[str, Any]],
    hw_profile: Dict[str, Any],
    local_files: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Normalize Hugging Face tree entries into scored GGUF quantization rows."""
    local_map = local_files if local_files is not None else scan_local_gguf_files()
    single_files: List[Dict[str, Any]] = []
    split_count = 0

    for entry in raw_tree_items:
        if entry.get("type") not in (None, "file"):
            continue
        fname = str(entry.get("path") or entry.get("rfilename") or entry.get("filename") or "")
        lower = fname.lower()
        if not lower.endswith(".gguf"):
            continue
        if "mmproj" in lower:
            continue
        if _SPLIT_SHARD_RE.search(lower):
            split_count += 1
            continue

        size_bytes = int(entry.get("size") or 0)
        size_gb = round(size_bytes / (1024.0 ** 3), 2) if size_bytes else 0.0
        kv_overhead = 0.5 if size_gb <= 3.0 else (0.9 if size_gb <= 6.0 else 1.4)
        min_vram_gb = round(size_gb + kv_overhead, 2) if size_gb else 2.0
        quant = parse_quant_tag(fname)
        compat = compute_compatibility(
            {"min_vram_gb": min_vram_gb, "size_gb": size_gb}, hw_profile
        )
        basename = Path(fname).name

        single_files.append(
            {
                "filename": fname,
                "basename": basename,
                "quant": quant,
                "size_bytes": size_bytes,
                "size_gb": size_gb,
                "min_vram_gb": min_vram_gb,
                "compatibility": compat,
                "is_recommended": False,
                "is_split": False,
                "already_downloaded": basename.lower() in local_map,
                "quality_note": QUANT_QUALITY_NOTES.get(quant, "Standard GGUF quant"),
            }
        )

    single_files.sort(key=lambda item: (item["size_bytes"] == 0, item["size_bytes"], item["filename"]))
    best = pick_best_quant(single_files, hw_profile)
    if best:
        best["is_recommended"] = True

    return {
        "files": single_files,
        "recommended_filename": best["filename"] if best else None,
        "has_split_only": (len(single_files) == 0 and split_count > 0),
    }


async def inspect_hf_repo_live(
    repo_id: str, hw_profile: Dict[str, Any]
) -> Dict[str, Any]:
    """Fetch exact GGUF file list and byte sizes from Hugging Face tree API."""
    cleaned_repo = (repo_id or "").strip()
    if not cleaned_repo or "/" not in cleaned_repo:
        raise ValueError("Repository ID must be in 'owner/repo' format.")

    url = f"{HF_API_MODELS}/{cleaned_repo}/tree/main"
    timeout = httpx.Timeout(10.0, read=10.0)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        resp = await client.get(url, params={"recursive": "true"}, headers=HF_HEADERS)
        if resp.status_code == 404:
            raise FileNotFoundError(f"Repository '{cleaned_repo}' not found on Hugging Face.")
        resp.raise_for_status()
        tree = resp.json()

    scored = score_repo_files(tree if isinstance(tree, list) else [], hw_profile)
    return {
        "repo_id": cleaned_repo,
        "recommended_filename": scored["recommended_filename"],
        "has_split_only": scored["has_split_only"],
        "files": scored["files"],
    }
