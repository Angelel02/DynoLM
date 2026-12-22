"""Configuration schema, persistence, and API key masking for DynoLM."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
BIN_DIR: Path = PROJECT_ROOT / "bin"
MODELS_DIR: Path = PROJECT_ROOT / "models"
FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"
CONFIG_PATH: Path = PROJECT_ROOT / "config.json"

CLOUD_PROVIDERS = ("gemini", "openai", "claude", "deepseek")

DEFAULT_CLOUD_MODELS: Dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "claude": "claude-sonnet-4-5-20250929",
    "deepseek": "deepseek-chat",
}


class CustomModelEntry(BaseModel):
    """User-added Hugging Face or local custom GGUF model metadata."""

    id: str
    name: str
    role: Literal["fast", "heavy", "both"] = "both"
    min_vram_gb: float = 4.0
    min_ram_gb: float = 8.0
    size_gb: float = 2.0
    recommended_ctx: int = 4096
    hf_repo: str = ""
    hf_filename: str = ""
    hf_filename_pattern: str = ""
    local_filename: str = ""
    description: str = "Custom GGUF model"
    license: str = "Custom / See Model Card"
    is_custom: bool = True


class AppConfig(BaseModel):
    """Persistent application configuration."""

    server_port: int = 8080
    llama_port: int = 9931
    routing_mode: Literal["auto_rules", "smart_judge", "manual"] = "auto_rules"
    manual_target: Literal["fast_local", "heavy_local", "cloud"] = "fast_local"
    fast_model_id: Optional[str] = None
    heavy_model_id: Optional[str] = None
    context_size: int = 4096
    cloud_overflow_enabled: bool = False
    cloud_overflow_token_threshold: int = 3000
    active_cloud_provider: Literal["gemini", "openai", "claude", "deepseek"] = "gemini"
    cloud_models: Dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_CLOUD_MODELS))
    api_keys: Dict[str, str] = Field(
        default_factory=lambda: {provider: "" for provider in CLOUD_PROVIDERS}
    )
    custom_models: List[Dict[str, Any]] = Field(default_factory=list)
    benchmark_history: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    extra_cors_origins: List[str] = Field(default_factory=list)


def mask_api_key(key: str) -> str:
    """Return a masked preview of an API key, never exposing the full secret."""
    cleaned = (key or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:3]}...{cleaned[-4:]}"


def _looks_like_masked_key(submitted: str, existing: str) -> bool:
    """Return True if submitted value matches the masked version of existing key."""
    if not existing:
        return False
    return submitted.strip() == mask_api_key(existing)


class ConfigManager:
    """Thread-safe atomic JSON configuration loader and saver."""

    def __init__(self, config_path: Optional[Path] = None) -> None:
        self.config_path = Path(config_path) if config_path else CONFIG_PATH
        self._lock = threading.RLock()
        self._config: Optional[AppConfig] = None

    def ensure_dirs(self) -> None:
        """Ensure runtime directories exist."""
        BIN_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

    def load(self) -> AppConfig:
        """Load configuration from disk, returning defaults if missing or invalid."""
        with self._lock:
            if self.config_path.exists():
                try:
                    raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                    cfg = AppConfig.model_validate(raw)
                except Exception:
                    cfg = AppConfig()
            else:
                cfg = AppConfig()

            # Ensure all provider keys exist in dictionaries
            for provider in CLOUD_PROVIDERS:
                cfg.cloud_models.setdefault(provider, DEFAULT_CLOUD_MODELS[provider])
                cfg.api_keys.setdefault(provider, "")

            self._config = cfg
            return cfg

    def get(self) -> AppConfig:
        """Return cached config or load from disk."""
        with self._lock:
            if self._config is None:
                return self.load()
            return self._config

    def save(self, config: AppConfig) -> AppConfig:
        """Atomically persist configuration to disk using temp file + os.replace."""
        with self._lock:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.config_path.with_name(f"{self.config_path.name}.tmp.{os.getpid()}")
            payload = config.model_dump(mode="json")
            serialized = json.dumps(payload, indent=2, ensure_ascii=False)
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.config_path)
            self._config = config
            return config

    def get_public_dict(self) -> Dict[str, Any]:
        """Return configuration with all API keys masked and boolean presence flags."""
        with self._lock:
            cfg = self.get()
            data = cfg.model_dump(mode="json")
            raw_keys = cfg.api_keys or {}
            data["api_keys"] = {
                provider: mask_api_key(raw_keys.get(provider, ""))
                for provider in CLOUD_PROVIDERS
            }
            data["has_api_keys"] = {
                provider: bool((raw_keys.get(provider, "") or "").strip())
                for provider in CLOUD_PROVIDERS
            }
            return data

    def update(self, patch: Dict[str, Any]) -> AppConfig:
        """Merge a partial update dictionary into config, preserving masked API keys."""
        with self._lock:
            current = self.get()
            data = current.model_dump(mode="json")

            # Handle explicit API key clearing list if sent
            clear_list = patch.get("clear_api_keys") or []
            if isinstance(clear_list, list):
                for provider in clear_list:
                    if provider in CLOUD_PROVIDERS:
                        data["api_keys"][provider] = ""

            # Handle api_keys patch carefully so masked previews don't overwrite real keys
            if "api_keys" in patch and isinstance(patch["api_keys"], dict):
                merged_keys = dict(data["api_keys"])
                for provider in CLOUD_PROVIDERS:
                    if provider not in patch["api_keys"]:
                        continue
                    incoming = patch["api_keys"][provider]
                    if incoming is None:
                        continue
                    incoming_str = str(incoming).strip()
                    existing_str = merged_keys.get(provider, "")
                    if incoming_str == "":
                        merged_keys[provider] = ""
                    elif _looks_like_masked_key(incoming_str, existing_str):
                        # Unchanged masked preview; keep stored key intact
                        pass
                    else:
                        merged_keys[provider] = incoming_str
                data["api_keys"] = merged_keys

            # Handle cloud_models partial merge
            if "cloud_models" in patch and isinstance(patch["cloud_models"], dict):
                merged_models = dict(data["cloud_models"])
                for provider in CLOUD_PROVIDERS:
                    val = patch["cloud_models"].get(provider)
                    if isinstance(val, str) and val.strip():
                        merged_models[provider] = val.strip()
                data["cloud_models"] = merged_models

            simple_fields = (
                "server_port",
                "llama_port",
                "routing_mode",
                "manual_target",
                "fast_model_id",
                "heavy_model_id",
                "context_size",
                "cloud_overflow_enabled",
                "cloud_overflow_token_threshold",
                "active_cloud_provider",
                "custom_models",
                "benchmark_history",
                "extra_cors_origins",
            )
            for field in simple_fields:
                if field in patch:
                    data[field] = patch[field]

            updated = AppConfig.model_validate(data)
            return self.save(updated)

    def record_benchmark(self, model_id: str, result: Dict[str, Any]) -> AppConfig:
        """Persist benchmark metrics for a model."""
        with self._lock:
            cfg = self.get()
            history = dict(cfg.benchmark_history)
            history[model_id] = result
            return self.update({"benchmark_history": history})


config_manager = ConfigManager()
