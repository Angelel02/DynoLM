"""Curated GGUF catalog, Hugging Face resolver, compatibility scorer, and local scanner."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from huggingface_hub import HfApi

from backend.config import MODELS_DIR, config_manager

CURATED_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "llama-3.2-1b-instruct-q4",
        "name": "Llama 3.2 1B Instruct (Q4_K_M)",
        "role": "fast",
        "min_vram_gb": 1.5,
        "min_ram_gb": 4.0,
        "size_gb": 0.81,
        "recommended_ctx": 4096,
        "hf_repo": "bartowski/Llama-3.2-1B-Instruct-GGUF",
        "hf_filename_pattern": "Q4_K_M.gguf",
        "local_filename": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        "description": "Ultra-fast 1B router & instant chat model; runs effortlessly even on 4 GB VRAM or CPU.",
        "license": "Llama 3.2 Community License",
        "tiers": ["cpu_only", "4gb", "6gb"],
    },
    {
        "id": "qwen2.5-1.5b-instruct-q4",
        "name": "Qwen 2.5 1.5B Instruct (Q4_K_M)",
        "role": "fast",
        "min_vram_gb": 1.8,
        "min_ram_gb": 4.0,
        "size_gb": 1.12,
        "recommended_ctx": 4096,
        "hf_repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "hf_filename_pattern": "q4_k_m.gguf",
        "local_filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "description": "Best-in-class 1.5B speed & instruction following; ideal Fast Local lane for 4-6 GB GPUs.",
        "license": "Apache-2.0",
        "tiers": ["cpu_only", "4gb", "6gb"],
    },
    {
        "id": "llama-3.2-3b-instruct-q4",
        "name": "Llama 3.2 3B Instruct (Q4_K_M)",
        "role": "both",
        "min_vram_gb": 2.9,
        "min_ram_gb": 8.0,
        "size_gb": 2.02,
        "recommended_ctx": 4096,
        "hf_repo": "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "hf_filename_pattern": "Q4_K_M.gguf",
        "local_filename": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "description": "Balanced 3B powerhouse: Heavy lane for 4 GB VRAM, snappy Fast lane for 8 GB+ GPUs.",
        "license": "Llama 3.2 Community License",
        "tiers": ["cpu_only", "4gb", "6gb", "8gb", "12gb", "16gb_plus"],
    },
    {
        "id": "qwen2.5-3b-instruct-q4",
        "name": "Qwen 2.5 3B Instruct (Q4_K_M)",
        "role": "heavy",
        "min_vram_gb": 2.9,
        "min_ram_gb": 8.0,
        "size_gb": 2.10,
        "recommended_ctx": 4096,
        "hf_repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "hf_filename_pattern": "q4_k_m.gguf",
        "local_filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "description": "Strong reasoning & structured output in a 2.1 GB footprint; zero RAM spillover on 4 GB VRAM.",
        "license": "Apache-2.0",
        "tiers": ["cpu_only", "4gb", "6gb", "8gb"],
    },
    {
        "id": "qwen2.5-coder-3b-instruct-q4",
        "name": "Qwen 2.5 Coder 3B Instruct (Q4_K_M)",
        "role": "heavy",
        "min_vram_gb": 2.9,
        "min_ram_gb": 8.0,
        "size_gb": 2.10,
        "recommended_ctx": 4096,
        "hf_repo": "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
        "hf_filename_pattern": "q4_k_m.gguf",
        "local_filename": "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
        "description": "Code-specialized 3B model tailored for 4 GB VRAM laptops and desktops.",
        "license": "Apache-2.0",
        "tiers": ["4gb", "6gb", "8gb"],
    },
    {
        "id": "phi-3.5-mini-instruct-q4",
        "name": "Phi-3.5 Mini Instruct 3.8B (Q4_K_M)",
        "role": "both",
        "min_vram_gb": 3.3,
        "min_ram_gb": 8.0,
        "size_gb": 2.39,
        "recommended_ctx": 4096,
        "hf_repo": "bartowski/Phi-3.5-mini-instruct-GGUF",
        "hf_filename_pattern": "Q4_K_M.gguf",
        "local_filename": "Phi-3.5-mini-instruct-Q4_K_M.gguf",
        "description": "Dense logic & STEM reasoning in 3.8B parameters; great fit for 4-8 GB VRAM.",
        "license": "MIT",
        "tiers": ["4gb", "6gb", "8gb"],
    },
    {
        "id": "qwen2.5-7b-instruct-q3",
        "name": "Qwen 2.5 7B Instruct (Q3_K_M)",
        "role": "heavy",
        "min_vram_gb": 4.6,
        "min_ram_gb": 8.0,
        "size_gb": 3.81,
        "recommended_ctx": 4096,
        "hf_repo": "bartowski/Qwen2.5-7B-Instruct-GGUF",
        "hf_filename_pattern": "Q3_K_M.gguf",
        "local_filename": "Qwen2.5-7B-Instruct-Q3_K_M.gguf",
        "description": "7B capability compressed to fit 6 GB VRAM cards (RTX 2060 / 3050 / GTX 1660).",
        "license": "Apache-2.0",
        "tiers": ["6gb", "8gb"],
    },
    {
        "id": "qwen2.5-7b-instruct-q4",
        "name": "Qwen 2.5 7B Instruct (Q4_K_M)",
        "role": "heavy",
        "min_vram_gb": 5.9,
        "min_ram_gb": 16.0,
        "size_gb": 4.68,
        "recommended_ctx": 8192,
        "hf_repo": "bartowski/Qwen2.5-7B-Instruct-GGUF",
        "hf_filename_pattern": "Q4_K_M.gguf",
        "local_filename": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "description": "High-accuracy 7B all-rounder for 8 GB+ GPUs with crisp 4-bit quantization.",
        "license": "Apache-2.0",
        "tiers": ["8gb", "12gb", "16gb_plus"],
    },
    {
        "id": "qwen2.5-coder-7b-instruct-q4",
        "name": "Qwen 2.5 Coder 7B Instruct (Q4_K_M)",
        "role": "heavy",
        "min_vram_gb": 5.9,
        "min_ram_gb": 16.0,
        "size_gb": 4.68,
        "recommended_ctx": 8192,
        "hf_repo": "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF",
        "hf_filename_pattern": "Q4_K_M.gguf",
        "local_filename": "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
        "description": "Top local coding & debugging model for 8 GB+ VRAM workstations.",
        "license": "Apache-2.0",
        "tiers": ["8gb", "12gb", "16gb_plus"],
    },
    {
        "id": "llama-3.1-8b-instruct-q4",
        "name": "Llama 3.1 8B Instruct (Q4_K_M)",
        "role": "heavy",
        "min_vram_gb": 6.2,
        "min_ram_gb": 16.0,
        "size_gb": 4.92,
        "recommended_ctx": 8192,
        "hf_repo": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "hf_filename_pattern": "Q4_K_M.gguf",
        "local_filename": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "description": "Flagship 8B general-purpose model; sweet spot for 8 GB VRAM GPUs.",
        "license": "Llama 3.1 Community License",
        "tiers": ["8gb", "12gb", "16gb_plus"],
    },
    {
        "id": "mistral-nemo-instruct-2407-q4",
        "name": "Mistral Nemo 12B Instruct (Q4_K_M)",
        "role": "heavy",
        "min_vram_gb": 9.2,
        "min_ram_gb": 16.0,
        "size_gb": 7.48,
        "recommended_ctx": 8192,
        "hf_repo": "bartowski/Mistral-Nemo-Instruct-2407-GGUF",
        "hf_filename_pattern": "Q4_K_M.gguf",
        "local_filename": "Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
        "description": "Strong 12B creative & reasoning model built for 12 GB VRAM GPUs (RTX 3060 12GB / 4070).",
        "license": "Apache-2.0",
        "tiers": ["12gb", "16gb_plus"],
    },
    {
        "id": "qwen2.5-14b-instruct-q4",
        "name": "Qwen 2.5 14B Instruct (Q4_K_M)",
        "role": "heavy",
        "min_vram_gb": 10.4,
        "min_ram_gb": 16.0,
        "size_gb": 8.99,
        "recommended_ctx": 8192,
        "hf_repo": "bartowski/Qwen2.5-14B-Instruct-GGUF",
        "hf_filename_pattern": "Q4_K_M.gguf",
        "local_filename": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "description": "Near-frontier 14B intelligence for 12 GB+ GPUs with strong coding and analysis.",
        "license": "Apache-2.0",
        "tiers": ["12gb", "16gb_plus"],
    },
    {
        "id": "mistral-small-24b-instruct-q4",
        "name": "Mistral Small 24B Instruct (Q4_K_M)",
        "role": "heavy",
        "min_vram_gb": 16.0,
        "min_ram_gb": 32.0,
        "size_gb": 14.3,
        "recommended_ctx": 16384,
        "hf_repo": "bartowski/Mistral-Small-24B-Instruct-2501-GGUF",
        "hf_filename_pattern": "Q4_K_M.gguf",
        "local_filename": "Mistral-Small-24B-Instruct-2501-Q4_K_M.gguf",
        "description": "Heavyweight 24B model for 16-24 GB+ VRAM cards (RTX 4080 / 4090 / 3090).",
        "license": "Apache-2.0",
        "tiers": ["16gb_plus"],
    },
]


def slugify_model_id(name: str) -> str:
    """Create a safe lowercase slug ID from a model name or filename."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "custom-model"


def compute_compatibility(model: Dict[str, Any], hw_profile: Dict[str, Any]) -> str:
    """Classify a model's fit on the detected hardware as Optimal, Fits, Tight, or Too Large."""
    tier = hw_profile.get("tier", "cpu_only")
    ram_total = float(hw_profile.get("ram", {}).get("total_gb", 8.0))
    usable_vram = float(hw_profile.get("usable_vram_gb", 0.0))
    total_vram = float(hw_profile.get("gpu", {}).get("total_vram_gb", 0.0))

    min_vram = float(model.get("min_vram_gb", 2.0))
    size_gb = float(model.get("size_gb", 1.5))

    if tier == "cpu_only":
        if size_gb <= min(2.5, ram_total * 0.35):
            return "Fits"
        if size_gb <= ram_total * 0.55:
            return "Tight"
        return "Too Large"

    if min_vram <= usable_vram * 0.88:
        return "Optimal"
    if min_vram <= usable_vram + 0.1:
        return "Fits"
    if min_vram <= total_vram + 0.6:
        return "Tight"
    return "Too Large"


def compute_n_gpu_layers(model: Dict[str, Any], hw_profile: Dict[str, Any]) -> int:
    """Determine safe -ngl layer count for llama-server.exe."""
    tier = hw_profile.get("tier", "cpu_only")
    backend = hw_profile.get("backend", "cpu")
    if tier == "cpu_only" or backend == "cpu":
        return 0

    usable_vram = float(hw_profile.get("usable_vram_gb", 0.0))
    min_vram = float(model.get("min_vram_gb", 2.0))
    if min_vram <= usable_vram + 0.1:
        return 99

    if usable_vram <= 0.5:
        return 0
    # Partial GPU offload proportional to available headroom
    ratio = max(0.1, min(0.9, usable_vram / max(min_vram, 1.0)))
    return max(4, int(round(32 * ratio)))


def inspect_hf_repo(repo_id: str) -> List[Dict[str, Any]]:
    """Inspect a Hugging Face repository and return available single-file GGUF entries with sizes."""
    cleaned_repo = repo_id.strip()
    if not cleaned_repo or "/" not in cleaned_repo:
        raise ValueError("Repository ID must be in 'owner/repo' format.")

    api = HfApi()
    info = api.repo_info(repo_id=cleaned_repo, files_metadata=True)
    gguf_files: List[Dict[str, Any]] = []
    for sibling in info.siblings or []:
        fname = sibling.rfilename
        lower = fname.lower()
        if not lower.endswith(".gguf"):
            continue
        if "mmproj" in lower:
            continue
        # Skip multi-part split shards unless user specifically wants them later
        if re.search(r"-\d{5}-of-\d{5}\.gguf$", lower):
            continue
        size_bytes = getattr(sibling, "size", None) or 0
        size_gb = round(size_bytes / (1024.0 ** 3), 2) if size_bytes else 0.0
        gguf_files.append(
            {
                "filename": fname,
                "basename": Path(fname).name,
                "size_bytes": size_bytes,
                "size_gb": size_gb,
            }
        )

    gguf_files.sort(key=lambda item: (item["size_bytes"] == 0, item["size_bytes"], item["filename"]))
    return gguf_files


def resolve_hf_gguf_filename(repo_id: str, pattern: str) -> Dict[str, Any]:
    """Dynamically resolve the exact GGUF filename in a Hugging Face repo via HfApi."""
    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id)
    pattern_lower = (pattern or "q4_k_m.gguf").lower()

    candidates: List[str] = []
    for f in files:
        fl = f.lower()
        if not fl.endswith(".gguf"):
            continue
        if "mmproj" in fl or re.search(r"-\d{5}-of-\d{5}\.gguf$", fl):
            continue
        if pattern_lower in fl:
            candidates.append(f)

    if not candidates:
        # Fallback: try matching quant tag without .gguf (e.g. Q4_K_M)
        quant_tag = pattern_lower.replace(".gguf", "")
        for f in files:
            fl = f.lower()
            if fl.endswith(".gguf") and "mmproj" not in fl and quant_tag in fl:
                candidates.append(f)

    if not candidates:
        raise FileNotFoundError(
            f"No GGUF matching '{pattern}' found in Hugging Face repo '{repo_id}'."
        )

    # Prefer root-level file or shortest path
    chosen = sorted(candidates, key=lambda s: (s.count("/"), len(s)))[0]

    # Fetch exact byte size if available
    size_bytes = 0
    try:
        info = api.repo_info(repo_id=repo_id, files_metadata=True)
        for s in info.siblings or []:
            if s.rfilename == chosen and s.size:
                size_bytes = int(s.size)
                break
    except Exception:
        pass

    return {
        "repo_id": repo_id,
        "filename": chosen,
        "basename": Path(chosen).name,
        "size_bytes": size_bytes,
        "download_url": f"https://huggingface.co/{repo_id}/resolve/main/{chosen}",
    }


def scan_local_gguf_files() -> Dict[str, Path]:
    """Return mapping of lowercase filename -> Path for all .gguf files in ./models."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    found: Dict[str, Path] = {}
    for p in MODELS_DIR.glob("*.gguf"):
        if p.is_file():
            found[p.name.lower()] = p
    return found


def list_all_models(hw_profile: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Return unified list of curated, custom, and manually dropped local GGUF models."""
    cfg = config_manager.get()
    local_files = scan_local_gguf_files()
    matched_local_keys = set()

    combined: List[Dict[str, Any]] = []
    raw_entries = [dict(item, is_custom=False) for item in CURATED_CATALOG] + [
        dict(item, is_custom=True) for item in (cfg.custom_models or [])
    ]

    tier = hw_profile.get("tier") if hw_profile else None
    benchmarks = cfg.benchmark_history or {}

    for entry in raw_entries:
        item = dict(entry)
        local_name = (
            item.get("local_filename")
            or Path(item.get("hf_filename") or "").name
            or ""
        )
        matched_path: Optional[Path] = None
        if local_name and local_name.lower() in local_files:
            matched_path = local_files[local_name.lower()]
            matched_local_keys.add(local_name.lower())
        elif item.get("hf_filename"):
            base = Path(item["hf_filename"]).name.lower()
            if base in local_files:
                matched_path = local_files[base]
                matched_local_keys.add(base)

        item["downloaded"] = matched_path is not None
        item["local_path"] = str(matched_path) if matched_path else None
        if matched_path and matched_path.exists():
            item["actual_size_gb"] = round(matched_path.stat().st_size / (1024.0 ** 3), 2)
        else:
            item["actual_size_gb"] = None

        item["compatibility"] = (
            compute_compatibility(item, hw_profile) if hw_profile else "Fits"
        )
        item["recommended_for_tier"] = bool(
            tier and tier in (item.get("tiers") or [])
        )
        item["is_fast_assigned"] = cfg.fast_model_id == item["id"]
        item["is_heavy_assigned"] = cfg.heavy_model_id == item["id"]
        item["benchmark"] = benchmarks.get(item["id"])
        combined.append(item)

    # Surface any manually dropped .gguf files in ./models/
    for lower_name, path in sorted(local_files.items()):
        if lower_name in matched_local_keys:
            continue
        size_gb = round(path.stat().st_size / (1024.0 ** 3), 2)
        model_id = f"local-{slugify_model_id(path.stem)}"
        item = {
            "id": model_id,
            "name": path.stem,
            "role": "both",
            "min_vram_gb": round(max(1.0, size_gb * 1.25), 2),
            "min_ram_gb": round(max(4.0, size_gb * 1.5), 2),
            "size_gb": size_gb,
            "actual_size_gb": size_gb,
            "recommended_ctx": 4096,
            "hf_repo": "",
            "hf_filename_pattern": "",
            "local_filename": path.name,
            "description": "Locally discovered GGUF file in ./models/",
            "license": "Local File",
            "tiers": [],
            "is_custom": True,
            "is_local_only": True,
            "downloaded": True,
            "local_path": str(path),
            "compatibility": compute_compatibility(
                {"min_vram_gb": max(1.0, size_gb * 1.25), "size_gb": size_gb},
                hw_profile,
            )
            if hw_profile
            else "Fits",
            "recommended_for_tier": False,
            "is_fast_assigned": cfg.fast_model_id == model_id,
            "is_heavy_assigned": cfg.heavy_model_id == model_id,
            "benchmark": benchmarks.get(model_id),
        }
        combined.append(item)

    return combined


def get_model_by_id(
    model_id: str, hw_profile: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """Lookup a single model entry by its ID."""
    for model in list_all_models(hw_profile=hw_profile):
        if model["id"] == model_id:
            return model
    return None


def add_custom_model(
    hf_repo: str,
    filename: str,
    name: Optional[str] = None,
    size_gb: float = 0.0,
    role: str = "both",
    min_vram_gb: Optional[float] = None,
    license_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Register a custom or HF-discovered GGUF model in config.json without duplicating."""
    cleaned_repo = hf_repo.strip()
    basename = Path(filename).name

    # Reuse matching curated entry if exact repo & filename match
    for curated in CURATED_CATALOG:
        if (
            curated.get("hf_repo", "").lower() == cleaned_repo.lower()
            and curated.get("local_filename", "").lower() == basename.lower()
        ):
            return dict(curated, is_custom=False)

    model_id = f"custom-{slugify_model_id(Path(basename).stem)}"
    display_name = name.strip() if name and name.strip() else Path(basename).stem
    est_size = size_gb if size_gb > 0 else 2.5
    computed_vram = (
        round(float(min_vram_gb), 2)
        if min_vram_gb and min_vram_gb > 0
        else round(max(1.2, est_size * 1.28), 2)
    )
    entry = {
        "id": model_id,
        "name": display_name,
        "role": role if role in ("fast", "heavy", "both") else "both",
        "min_vram_gb": computed_vram,
        "min_ram_gb": round(max(4.0, est_size * 1.5), 2),
        "size_gb": round(est_size, 2),
        "recommended_ctx": 4096,
        "hf_repo": cleaned_repo,
        "hf_filename": filename,
        "hf_filename_pattern": basename,
        "local_filename": basename,
        "description": f"GGUF from {cleaned_repo}",
        "license": license_str or "See Hugging Face Model Card",
        "is_custom": True,
    }

    cfg = config_manager.get()
    existing = [
        m
        for m in (cfg.custom_models or [])
        if m.get("id") != model_id
        and not (
            str(m.get("hf_repo") or "").lower() == cleaned_repo.lower()
            and str(m.get("local_filename") or "").lower() == basename.lower()
        )
    ]
    existing.append(entry)
    config_manager.update({"custom_models": existing})
    return entry
