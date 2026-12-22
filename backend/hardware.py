"""Windows hardware profiler and safe VRAM tier calculator."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import psutil

from backend.config import MODELS_DIR

CREATE_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

GpuVendor = Literal["nvidia", "amd", "intel", "none"]
BackendType = Literal["cuda", "vulkan", "cpu"]
VramTier = Literal["cpu_only", "4gb", "6gb", "8gb", "12gb", "16gb_plus"]

TIER_RECOMMENDED_MODELS: Dict[str, Dict[str, str]] = {
    "cpu_only": {
        "fast_model_id": "qwen2.5-1.5b-instruct-q4",
        "heavy_model_id": "llama-3.2-3b-instruct-q4",
    },
    "4gb": {
        "fast_model_id": "qwen2.5-1.5b-instruct-q4",
        "heavy_model_id": "llama-3.2-3b-instruct-q4",
    },
    "6gb": {
        "fast_model_id": "qwen2.5-1.5b-instruct-q4",
        "heavy_model_id": "qwen2.5-7b-instruct-q3",
    },
    "8gb": {
        "fast_model_id": "llama-3.2-3b-instruct-q4",
        "heavy_model_id": "llama-3.1-8b-instruct-q4",
    },
    "12gb": {
        "fast_model_id": "llama-3.2-3b-instruct-q4",
        "heavy_model_id": "qwen2.5-14b-instruct-q4",
    },
    "16gb_plus": {
        "fast_model_id": "llama-3.2-3b-instruct-q4",
        "heavy_model_id": "qwen2.5-14b-instruct-q4",
    },
}


@dataclass
class GpuInfo:
    """Detected GPU details."""

    name: str
    vendor: GpuVendor
    total_vram_gb: float
    free_vram_gb: float
    driver_version: str = ""
    source: str = "none"


def _run_subprocess(cmd: List[str], timeout: float = 3.0) -> Optional[str]:
    """Run a command silently on Windows and return stdout or None on failure."""
    kwargs: Dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": timeout,
    }
    if os.name == "nt":
        kwargs["creationflags"] = CREATE_NO_WINDOW
    try:
        proc = subprocess.run(cmd, **kwargs)
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def parse_nvidia_smi_output(raw_output: str) -> List[GpuInfo]:
    """Parse CSV output from nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version."""
    gpus: List[GpuInfo] = []
    if not raw_output:
        return gpus
    for line in raw_output.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        name = parts[0]
        try:
            total_mb = float(parts[1])
        except ValueError:
            continue
        try:
            free_mb = float(parts[2])
        except ValueError:
            free_mb = max(0.0, total_mb - 512.0)
        driver = parts[3] if len(parts) >= 4 else ""
        gpus.append(
            GpuInfo(
                name=name,
                vendor="nvidia",
                total_vram_gb=round(total_mb / 1024.0, 2),
                free_vram_gb=round(free_mb / 1024.0, 2),
                driver_version=driver,
                source="nvidia-smi",
            )
        )
    return gpus


def detect_nvidia_gpus() -> List[GpuInfo]:
    """Query NVIDIA GPUs via nvidia-smi."""
    out = _run_subprocess(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ],
        timeout=3.0,
    )
    if not out:
        return []
    return parse_nvidia_smi_output(out)


def _infer_vendor(gpu_name: str) -> GpuVendor:
    lower = (gpu_name or "").lower()
    if any(tok in lower for tok in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla")):
        return "nvidia"
    if any(tok in lower for tok in ("amd", "radeon", "rx ", "vega", "ryzen")):
        return "amd"
    if any(tok in lower for tok in ("intel", "arc ", "iris", "uhd", "hd graphics")):
        return "intel"
    return "none"


def parse_cim_video_output(raw_json: str) -> List[GpuInfo]:
    """Parse JSON from PowerShell Get-CimInstance Win32_VideoController."""
    if not raw_json:
        return []
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return []
    items = parsed if isinstance(parsed, list) else [parsed]
    gpus: List[GpuInfo] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "").strip()
        if not name:
            continue
        # Skip purely virtual display mirrors when scanning physical hardware
        lower = name.lower()
        if any(skip in lower for skip in ("microsoft basic", "virtual", "parsec", "rdp", "remote")):
            continue
        adapter_ram = item.get("AdapterRAM") or 0
        try:
            ram_bytes = max(0, int(adapter_ram))
        except (TypeError, ValueError):
            ram_bytes = 0
        vram_gb = round(ram_bytes / (1024.0 ** 3), 2)
        vendor = _infer_vendor(name)
        gpus.append(
            GpuInfo(
                name=name,
                vendor=vendor,
                total_vram_gb=vram_gb,
                free_vram_gb=round(max(0.0, vram_gb - 0.5), 2) if vram_gb > 0 else 0.0,
                driver_version="",
                source="win32_cim",
            )
        )
    return gpus


def detect_fallback_gpus() -> List[GpuInfo]:
    """Query non-NVIDIA GPUs on Windows via PowerShell CIM."""
    if os.name != "nt":
        return []
    out = _run_subprocess(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Json",
        ],
        timeout=4.0,
    )
    if not out:
        return []
    return parse_cim_video_output(out)


def _get_cpu_brand() -> str:
    """Return a clean human-readable CPU brand string on Windows."""
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val and str(val).strip():
                    return " ".join(str(val).split())
        except OSError:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def calculate_vram_tier(
    total_vram_gb: float,
    gpu_vendor: GpuVendor,
) -> Tuple[VramTier, float, float, int]:
    """
    Calculate VRAM tier, reserved headroom, usable VRAM, and recommended context size.

    Returns:
        (tier, headroom_gb, usable_vram_gb, recommended_ctx)
    """
    if gpu_vendor == "none" or total_vram_gb < 3.5:
        return ("cpu_only", 0.0, 0.0, 4096)

    if total_vram_gb < 5.5:
        headroom = 0.7
        tier: VramTier = "4gb"
        ctx = 4096
    elif total_vram_gb < 7.5:
        headroom = 1.0
        tier = "6gb"
        ctx = 4096
    elif total_vram_gb < 11.0:
        headroom = 1.0
        tier = "8gb"
        ctx = 8192
    elif total_vram_gb < 15.0:
        headroom = 1.5
        tier = "12gb"
        ctx = 8192
    else:
        headroom = 1.5
        tier = "16gb_plus"
        ctx = 16384

    usable = round(max(0.0, total_vram_gb - headroom), 2)
    return (tier, headroom, usable, ctx)


def recommend_backend(vendor: GpuVendor, tier: VramTier) -> BackendType:
    """Recommend llama.cpp compute backend based on GPU vendor and tier."""
    if vendor == "nvidia":
        return "cuda"
    if vendor in ("amd", "intel") and tier != "cpu_only":
        return "vulkan"
    if vendor in ("amd", "intel"):
        return "vulkan"
    return "cpu"


def profile_hardware(
    nvidia_gpus: Optional[List[GpuInfo]] = None,
    fallback_gpus: Optional[List[GpuInfo]] = None,
) -> Dict[str, Any]:
    """Collect full hardware profile, VRAM tier, and model recommendations."""
    nv = nvidia_gpus if nvidia_gpus is not None else detect_nvidia_gpus()
    all_gpus = nv
    if not all_gpus:
        all_gpus = fallback_gpus if fallback_gpus is not None else detect_fallback_gpus()

    if all_gpus:
        # Pick GPU with highest VRAM, preferring discrete vendors
        primary = max(all_gpus, key=lambda g: (g.vendor != "none", g.total_vram_gb))
    else:
        primary = GpuInfo(
            name="CPU Only (No Dedicated GPU Detected)",
            vendor="none",
            total_vram_gb=0.0,
            free_vram_gb=0.0,
        )

    tier, headroom_gb, usable_vram_gb, recommended_ctx = calculate_vram_tier(
        primary.total_vram_gb, primary.vendor
    )
    backend = recommend_backend(primary.vendor, tier)
    recs = TIER_RECOMMENDED_MODELS[tier]

    vm = psutil.virtual_memory()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    disk = psutil.disk_usage(str(MODELS_DIR))

    return {
        "gpu": asdict(primary),
        "all_gpus": [asdict(g) for g in all_gpus],
        "gpu_vendor": primary.vendor,
        "backend": backend,
        "tier": tier,
        "vram_headroom_gb": headroom_gb,
        "usable_vram_gb": usable_vram_gb,
        "recommended_ctx": recommended_ctx,
        "recommended_fast_model_id": recs["fast_model_id"],
        "recommended_heavy_model_id": recs["heavy_model_id"],
        "cpu": {
            "name": _get_cpu_brand(),
            "physical_cores": psutil.cpu_count(logical=False) or 1,
            "logical_cores": psutil.cpu_count(logical=True) or 1,
        },
        "ram": {
            "total_gb": round(vm.total / (1024.0 ** 3), 2),
            "available_gb": round(vm.available / (1024.0 ** 3), 2),
            "percent_used": vm.percent,
        },
        "disk": {
            "models_path": str(MODELS_DIR),
            "free_gb": round(disk.free / (1024.0 ** 3), 2),
            "total_gb": round(disk.total / (1024.0 ** 3), 2),
        },
    }
