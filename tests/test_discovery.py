"""Unit & API tests for live Hugging Face GGUF discovery, ranking, quant picker, and cache."""

import time
import httpx
import pytest
from fastapi.testclient import TestClient

from backend import hf_discovery, main as main_mod
from backend.chats import chat_store
from backend.config import ConfigManager, config_manager
from backend.hardware import parse_nvidia_smi_output, profile_hardware


def _hw(vram_mb: int) -> dict:
    nv = parse_nvidia_smi_output(f"NVIDIA Test GPU, {vram_mb}, {vram_mb - 300}, 560.94")
    return profile_hardware(nvidia_gpus=nv, fallback_gpus=[])


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    temp_cfg = tmp_path / "config.json"
    temp_chats = tmp_path / "chats.json"
    temp_cache = tmp_path / "catalog_cache.json"
    monkeypatch.setattr(config_manager, "config_path", temp_cfg)
    monkeypatch.setattr(config_manager, "_config", None)
    monkeypatch.setattr(chat_store, "chats_path", temp_chats)
    monkeypatch.setattr(hf_discovery, "CACHE_PATH", temp_cache)
    hf_discovery._explore_cache.clear()
    config_manager.load()
    yield tmp_path


def test_hygiene_filters_exclude_non_chat_models():
    bad_items = [
        {"id": "openai/whisper-large-v3-GGUF", "pipeline_tag": "automatic-speech-recognition", "tags": ["gguf"]},
        {"id": "black-forest-labs/FLUX.1-dev-gguf", "pipeline_tag": "text-to-image", "tags": ["gguf"]},
        {"id": "BAAI/bge-large-en-v1.5-gguf", "pipeline_tag": "feature-extraction", "tags": ["gguf"]},
        {"id": "bartowski/nomic-embed-text-v1.5-GGUF", "pipeline_tag": None, "tags": ["gguf"]},
        {"id": "someone/kokoro-tts-gguf", "pipeline_tag": None, "tags": ["gguf", "tts"]},
    ]
    for item in bad_items:
        assert hf_discovery.is_allowed_llm(item) is False

    good_items = [
        {"id": "bartowski/Llama-3.2-3B-Instruct-GGUF", "pipeline_tag": "text-generation", "tags": ["gguf"]},
        {"id": "Qwen/Qwen2.5-VL-3B-Instruct-GGUF", "pipeline_tag": "image-text-to-text", "tags": ["gguf"]},
        {"id": "unsloth/Qwen3-4B-GGUF", "pipeline_tag": None, "tags": ["gguf"], "gguf": {"architecture": "qwen3"}},
    ]
    for item in good_items:
        assert hf_discovery.is_allowed_llm(item) is True


def test_param_estimation_metadata_regex_and_moe():
    # Primary gguf.total metadata
    assert hf_discovery.extract_params_b({"id": "org/model", "gguf": {"total": 3_212_000_000}}) == 3.21
    # Regex fallback standard
    assert hf_discovery.extract_params_b({"id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF"}) == 1.5
    # MoE 30B-A3B must resolve to 30.0B (NOT 3B!)
    moe_30b = hf_discovery.extract_params_b({"id": "unsloth/Qwen3-30B-A3B-GGUF"})
    assert moe_30b == 30.0
    # MoE 8x7B resolves to 56.0B
    assert hf_discovery.extract_params_b({"id": "TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF"}) == 56.0

    # Verify 30B-A3B is Too Large for 4GB GPU
    hw_4gb = _hw(4096)
    card = hf_discovery.normalize_hf_candidate(
        {"id": "unsloth/Qwen3-30B-A3B-GGUF", "pipeline_tag": "text-generation", "tags": ["gguf"]},
        hw_4gb,
    )
    assert card["compatibility"] == "Too Large"


def test_base_model_deduplication():
    hw_4gb = _hw(4096)
    raw = [
        {
            "id": "unsloth/Llama-3.2-3B-Instruct-GGUF",
            "pipeline_tag": "text-generation",
            "tags": ["gguf"],
            "downloads": 50000,
            "likes": 200,
            "gguf": {"total": 3_200_000_000},
        },
        {
            "id": "bartowski/Llama-3.2-3B-Instruct-GGUF",
            "pipeline_tag": "text-generation",
            "tags": ["gguf"],
            "downloads": 180000,
            "likes": 600,
            "gguf": {"total": 3_200_000_000},
        },
    ]
    ranked = hf_discovery.rank_and_deduplicate_recommended(raw, hw_4gb)
    assert len(ranked) == 1
    assert ranked[0]["repo_id"] == "bartowski/Llama-3.2-3B-Instruct-GGUF"


def test_hardware_tier_unlocks_larger_models():
    raw = [
        {"id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "pipeline_tag": "text-generation", "tags": ["gguf"], "downloads": 90000, "gguf": {"total": 1_500_000_000}},
        {"id": "bartowski/Qwen2.5-14B-Instruct-GGUF", "pipeline_tag": "text-generation", "tags": ["gguf"], "downloads": 95000, "gguf": {"total": 14_700_000_000}},
        {"id": "bartowski/Mistral-Small-24B-Instruct-2501-GGUF", "pipeline_tag": "text-generation", "tags": ["gguf"], "downloads": 80000, "gguf": {"total": 24_000_000_000}},
    ]
    ids_4gb = {m["repo_id"] for m in hf_discovery.rank_and_deduplicate_recommended(raw, _hw(4096))}
    ids_16gb = {m["repo_id"] for m in hf_discovery.rank_and_deduplicate_recommended(raw, _hw(16384))}

    assert "Qwen/Qwen2.5-1.5B-Instruct-GGUF" in ids_4gb
    assert "bartowski/Qwen2.5-14B-Instruct-GGUF" not in ids_4gb
    assert "bartowski/Mistral-Small-24B-Instruct-2501-GGUF" not in ids_4gb

    assert "bartowski/Qwen2.5-14B-Instruct-GGUF" in ids_16gb
    assert "bartowski/Mistral-Small-24B-Instruct-2501-GGUF" in ids_16gb


def test_pick_best_quant_and_ignores_mmproj_and_shards():
    GB = 1024 ** 3
    tree = [
        {"type": "file", "path": "mmproj-model-f16.gguf", "size": int(0.8 * GB)},
        {"type": "file", "path": "model-Q4_K_M-00001-of-00002.gguf", "size": int(2.0 * GB)},
        {"type": "file", "path": "Llama-3.2-3B-Q3_K_M.gguf", "size": int(1.6 * GB)},
        {"type": "file", "path": "Llama-3.2-3B-Q4_K_M.gguf", "size": int(2.0 * GB)},
        {"type": "file", "path": "Llama-3.2-3B-Q8_0.gguf", "size": int(3.4 * GB)},
    ]
    # 4 GB GPU (usable 3.3 GB): Q4_K_M (2.0 + 0.5 = 2.5 GB) fits Optimal -> chosen!
    scored_4gb = hf_discovery.score_repo_files(tree, _hw(4096), local_files={})
    names = [f["basename"] for f in scored_4gb["files"]]
    assert "mmproj-model-f16.gguf" not in names
    assert "model-Q4_K_M-00001-of-00002.gguf" not in names
    assert scored_4gb["recommended_filename"] == "Llama-3.2-3B-Q4_K_M.gguf"

    # Tight scenario where Q4_K_M is Too Large (e.g., 2.2 GB usable VRAM): Q3_K_M (1.6 + 0.5 = 2.1 GB) fits!
    tight_hw = _hw(4096)
    tight_hw["usable_vram_gb"] = 2.15
    tight_hw["gpu"]["total_vram_gb"] = 2.5
    scored_tight = hf_discovery.score_repo_files(tree, tight_hw, local_files={})
    assert scored_tight["recommended_filename"] == "Llama-3.2-3B-Q3_K_M.gguf"


@pytest.mark.asyncio
async def test_catalog_cache_ttl_force_refresh_and_offline_fallback(monkeypatch):
    hw_4gb = _hw(4096)
    raw = [
        {
            "id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            "pipeline_tag": "text-generation",
            "tags": ["gguf"],
            "downloads": 100000,
            "likes": 500,
            "gguf": {"total": 1_500_000_000},
        }
    ]
    hf_discovery.save_catalog_cache(raw, cache_path=hf_discovery.CACHE_PATH)

    # Cache hit without calling HF
    async def fail_if_called(*_args, **_kwargs):
        raise AssertionError("HF API should not be called when cache is fresh!")

    monkeypatch.setattr(hf_discovery, "_fetch_hf_models_query", fail_if_called)
    res_cached = await hf_discovery.fetch_recommended_models(hw_4gb, force_refresh=False, cache_path=hf_discovery.CACHE_PATH)
    assert res_cached["source"] == "cache"
    assert len(res_cached["models"]) == 1

    # Force refresh hits HF; when HF fails with 429, falls back to stale cache cleanly
    async def raise_429(*_args, **_kwargs):
        req = httpx.Request("GET", "https://huggingface.co/api/models")
        resp = httpx.Response(429, request=req)
        raise httpx.HTTPStatusError("429 Too Many Requests", request=req, response=resp)

    monkeypatch.setattr(hf_discovery, "_fetch_hf_models_query", raise_429)
    res_stale = await hf_discovery.fetch_recommended_models(hw_4gb, force_refresh=True, cache_path=hf_discovery.CACHE_PATH)
    assert res_stale["source"] == "cache"
    assert res_stale["warning"] is not None

    # Delete cache -> offline_fallback to CURATED_CATALOG
    hf_discovery.CACHE_PATH.unlink(missing_ok=True)
    res_offline = await hf_discovery.fetch_recommended_models(hw_4gb, force_refresh=True, cache_path=hf_discovery.CACHE_PATH)
    assert res_offline["source"] == "offline_fallback"
    assert len(res_offline["models"]) >= 3


def test_discovery_api_endpoints(monkeypatch):
    hw_4gb = _hw(4096)
    monkeypatch.setattr(main_mod, "profile_hardware", lambda: hw_4gb)

    async def fake_rec(_hw, force_refresh=False):
        return {
            "source": "huggingface",
            "fetched_at": time.time(),
            "hardware_tier": "4gb",
            "usable_vram_gb": 3.3,
            "warning": None,
            "models": [
                {
                    "id": "qwen-qwen2-5-1-5b-instruct-gguf",
                    "repo_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
                    "name": "Qwen2.5-1.5B-Instruct",
                    "compatibility": "Optimal",
                    "recommended_role": "fast",
                }
            ],
        }

    async def fake_explore(**_kwargs):
        return {
            "query": "qwen",
            "total": 1,
            "warning": None,
            "models": [
                {
                    "id": "qwen-qwen2-5-coder-3b-instruct-gguf",
                    "repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
                    "name": "Qwen2.5-Coder-3B-Instruct",
                    "compatibility": "Optimal",
                    "categories": ["coding"],
                }
            ],
        }

    async def fake_inspect(repo_id, _hw):
        return {
            "repo_id": repo_id,
            "recommended_filename": "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
            "has_split_only": False,
            "files": [
                {
                    "filename": "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
                    "basename": "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
                    "quant": "Q4_K_M",
                    "size_bytes": 2100000000,
                    "size_gb": 1.96,
                    "min_vram_gb": 2.46,
                    "compatibility": "Optimal",
                    "is_recommended": True,
                    "already_downloaded": False,
                    "quality_note": "Recommended sweet spot",
                }
            ],
        }

    monkeypatch.setattr(main_mod, "fetch_recommended_models", fake_rec)
    monkeypatch.setattr(main_mod, "search_hf_models", fake_explore)
    monkeypatch.setattr(main_mod, "inspect_hf_repo_live", fake_inspect)
    monkeypatch.setattr(
        main_mod.download_manager,
        "start_model_download",
        lambda mid: {"model_id": mid, "status": "downloading", "percent": 0.0},
    )

    with TestClient(main_mod.app) as client:
        r_rec = client.get("/api/models/recommended")
        assert r_rec.status_code == 200
        assert r_rec.json()["source"] == "huggingface"

        r_exp = client.get("/api/models/explore?q=qwen&fits_only=true")
        assert r_exp.status_code == 200
        assert r_exp.json()["total"] == 1

        r_ins = client.post("/api/models/hf/inspect", json={"repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF"})
        assert r_ins.status_code == 200
        assert r_ins.json()["recommended_filename"] == "qwen2.5-coder-3b-instruct-q4_k_m.gguf"

        r_dl = client.post(
            "/api/models/hf/download",
            json={"repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF", "filename": None, "role": "auto"},
        )
        assert r_dl.status_code == 200
        assert r_dl.json()["filename"] == "qwen2.5-coder-3b-instruct-q4_k_m.gguf"
        assert r_dl.json()["status"] == "downloading"

        r_loc = client.get("/api/models/local")
        assert r_loc.status_code == 200
        assert "total_disk_gb" in r_loc.json()
