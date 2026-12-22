"""API contract tests for FastAPI endpoints, key masking, /v1/models, and /v1/chat/completions."""

import json
import pytest
from fastapi.testclient import TestClient

from backend import main as main_mod
from backend.chats import chat_store
from backend.config import ConfigManager, config_manager
from backend.providers.base import make_openai_chunk, make_openai_completion


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    """Redirect config_manager and chat_store to temp files so workspace state stays clean."""
    temp_cfg_path = tmp_path / "config.json"
    temp_chats_path = tmp_path / "chats.json"
    fresh_mgr = ConfigManager(config_path=temp_cfg_path)
    monkeypatch.setattr(config_manager, "config_path", temp_cfg_path)
    monkeypatch.setattr(config_manager, "_config", None)
    monkeypatch.setattr(chat_store, "chats_path", temp_chats_path)
    config_manager.load()
    config_manager.update(
        {
            "fast_model_id": "qwen2.5-1.5b-instruct-q4",
            "heavy_model_id": "llama-3.2-3b-instruct-q4",
            "routing_mode": "auto_rules",
        }
    )
    yield fresh_mgr


def test_api_hardware_endpoint():
    with TestClient(main_mod.app) as client:
        resp = client.get("/api/hardware")
        assert resp.status_code == 200
        data = resp.json()
        assert "tier" in data
        assert "gpu" in data
        assert "cpu" in data
        assert "ram" in data
        assert "disk" in data


def test_config_key_masking_and_preservation():
    with TestClient(main_mod.app) as client:
        put_resp = client.put(
            "/api/config",
            json={"api_keys": {"openai": "sk-test-secret-9876543210"}},
        )
        assert put_resp.status_code == 200
        body = put_resp.json()
        assert body["api_keys"]["openai"] == "sk-...3210"
        assert body["has_api_keys"]["openai"] is True

        # Re-submitting masked value must NOT overwrite the real secret
        put_masked = client.put(
            "/api/config",
            json={"api_keys": {"openai": "sk-...3210"}},
        )
        assert put_masked.status_code == 200
        assert config_manager.get().api_keys["openai"] == "sk-test-secret-9876543210"

        # GET /api/config must also mask
        get_resp = client.get("/api/config")
        assert get_resp.status_code == 200
        assert get_resp.json()["api_keys"]["openai"] == "sk-...3210"


def test_v1_models_endpoint():
    with TestClient(main_mod.app) as client:
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "list"
        ids = {m["id"] for m in data["data"]}
        assert {"auto", "local-fast", "local-heavy", "cloud-gemini"}.issubset(ids)


def test_v1_chat_completions_non_streaming_and_streaming(monkeypatch):
    fake_models = [
        {
            "id": "qwen2.5-1.5b-instruct-q4",
            "name": "Qwen 2.5 1.5B Instruct (Q4_K_M)",
            "size_gb": 1.12,
            "downloaded": True,
        },
        {
            "id": "llama-3.2-3b-instruct-q4",
            "name": "Llama 3.2 3B Instruct (Q4_K_M)",
            "size_gb": 2.02,
            "downloaded": True,
        },
    ]
    monkeypatch.setattr(main_mod, "list_all_models", lambda hw_profile=None: fake_models)

    async def fake_ensure_loaded(model_id: str):
        return {"running": True, "active_model_id": model_id}

    monkeypatch.setattr(main_mod.engine_manager, "ensure_model_loaded", fake_ensure_loaded)

    class MockLocalProvider:
        async def chat_completion(self, _req):
            return make_openai_completion(
                model="qwen2.5-1.5b-instruct-q4",
                content="Mocked local reply!",
                prompt_tokens=10,
                completion_tokens=4,
            )

        async def chat_completion_stream(self, _req):
            yield make_openai_chunk("chatcmpl-1", "qwen2.5-1.5b-instruct-q4", content="Mocked ")
            yield make_openai_chunk(
                "chatcmpl-1", "qwen2.5-1.5b-instruct-q4", content="stream!", finish_reason="stop"
            )

    monkeypatch.setattr(main_mod, "_build_provider", lambda _decision: MockLocalProvider())

    with TestClient(main_mod.app) as client:
        # Non-streaming (dashboard client)
        r1 = client.post(
            "/v1/chat/completions",
            headers={"X-DynoLM-Client": "dashboard"},
            json={"model": "auto", "messages": [{"role": "user", "content": "Hello"}], "stream": False},
        )
        assert r1.status_code == 200
        assert r1.headers.get("X-Router-Lane") == "fast_local"
        j1 = r1.json()
        assert j1["choices"][0]["message"]["content"] == "Mocked local reply!"
        assert j1["x_router_meta"]["lane"] == "fast_local"
        assert j1["x_router_meta"]["estimated_cost_usd"] == 0.0

        # Streaming (dashboard client)
        r2 = client.post(
            "/v1/chat/completions",
            headers={"X-DynoLM-Client": "dashboard"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "```python\nprint(1)\n```"}],
                "stream": True,
            },
        )
        assert r2.status_code == 200
        assert r2.headers.get("X-Router-Lane") == "heavy_local"
        raw_lines = [ln for ln in r2.text.splitlines() if ln.startswith("data:")]
        assert raw_lines[-1] == "data: [DONE]"
        chunks = [json.loads(ln[5:].strip()) for ln in raw_lines[:-1]]
        joined = "".join(
            (c.get("choices") or [{}])[0].get("delta", {}).get("content", "")
            for c in chunks
            if c.get("choices")
        )
        assert joined == "Mocked stream!"
        assert chunks[-1]["x_router_meta"]["lane"] == "heavy_local"


def test_select_llama_release_skips_metadata_only_releases():
    from backend.downloader import DownloadManager

    fake_releases = [
        {"tag_name": "v1.1.1", "draft": False, "assets": [{"name": "nightly-tag.txt"}]},
        {
            "tag_name": "b13083",
            "draft": False,
            "assets": [
                {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "size": 100},
                {"name": "llama-b13083-bin-win-cuda-12.4-x64.zip", "size": 200},
                {"name": "llama-b13083-bin-win-vulkan-x64.zip", "size": 150},
                {"name": "llama-b13083-bin-win-cpu-x64.zip", "size": 120},
            ],
        },
    ]
    rel, assets = DownloadManager.select_release_and_assets(fake_releases, "cuda")
    assert rel["tag_name"] == "b13083"
    assert [a["name"] for a in assets] == [
        "llama-b13083-bin-win-cuda-12.4-x64.zip",
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
    ]


def test_saved_chats_crud_and_persistence():
    with TestClient(main_mod.app) as client:
        # Initially empty
        r_list0 = client.get("/api/chats")
        assert r_list0.status_code == 200
        assert r_list0.json()["chats"] == []

        # Create chat with memory disabled and a specific model selected
        r_create = client.post(
            "/api/chats",
            json={
                "title": "Python Async Debug",
                "memory_enabled": False,
                "selected_model": "llama-3.2-3b-instruct-q4",
                "messages": [{"role": "user", "content": "Help me debug asyncio"}],
            },
        )
        assert r_create.status_code == 200
        created = r_create.json()["chat"]
        chat_id = created["id"]
        assert created["memory_enabled"] is False
        assert created["selected_model"] == "llama-3.2-3b-instruct-q4"

        # Update with assistant reply and toggle memory back on
        r_upd = client.put(
            f"/api/chats/{chat_id}",
            json={
                "memory_enabled": True,
                "messages": [
                    {"role": "user", "content": "Help me debug asyncio"},
                    {"role": "assistant", "content": "Sure! Check await calls.", "meta": {"lane": "heavy_local"}},
                ],
            },
        )
        assert r_upd.status_code == 200
        assert len(r_upd.json()["chat"]["messages"]) == 2
        assert r_upd.json()["chat"]["memory_enabled"] is True

        # Re-open chat and verify
        r_get = client.get(f"/api/chats/{chat_id}")
        assert r_get.status_code == 200
        assert r_get.json()["chat"]["title"] == "Python Async Debug"
        assert r_get.json()["chat"]["messages"][1]["meta"]["lane"] == "heavy_local"

        # List shows 1 chat
        r_list1 = client.get("/api/chats")
        assert len(r_list1.json()["chats"]) == 1
        assert r_list1.json()["chats"][0]["message_count"] == 2

        # Delete chat
        r_del = client.delete(f"/api/chats/{chat_id}")
        assert r_del.status_code == 200
        assert client.get(f"/api/chats/{chat_id}").status_code == 404


def test_explicit_model_selection_in_chat(monkeypatch):
    fake_models = [
        {
            "id": "qwen2.5-1.5b-instruct-q4",
            "name": "Qwen 2.5 1.5B Instruct (Q4_K_M)",
            "size_gb": 1.12,
            "downloaded": True,
        },
        {
            "id": "llama-3.2-3b-instruct-q4",
            "name": "Llama 3.2 3B Instruct (Q4_K_M)",
            "size_gb": 2.02,
            "downloaded": True,
        },
    ]
    monkeypatch.setattr(main_mod, "list_all_models", lambda hw_profile=None: fake_models)

    async def fake_ensure_loaded(model_id: str):
        return {"running": True, "active_model_id": model_id}

    monkeypatch.setattr(main_mod.engine_manager, "ensure_model_loaded", fake_ensure_loaded)

    class MockProvider:
        async def chat_completion(self, req):
            return make_openai_completion(model=req["model"], content="Chosen model reply")

    monkeypatch.setattr(main_mod, "_build_provider", lambda _d: MockProvider())

    with TestClient(main_mod.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "llama-3.2-3b-instruct-q4",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": False,
            },
        )
        assert resp.status_code == 200
        assert resp.headers.get("X-Router-Model-Id") == "llama-3.2-3b-instruct-q4"
        assert "Explicit local model" in resp.headers.get("X-Router-Reason", "")

