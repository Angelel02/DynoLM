"""Pre-release hardening tests: scoped skip-chat-parsing, reasoning preservation, CORS, SSE, and warmup."""

import json
import time
import pytest
from fastapi.testclient import TestClient

from backend import engine as engine_mod
from backend import main as main_mod
from backend.config import config_manager
from backend.engine import LlamaEngineManager
from backend.providers.base import make_openai_chunk, make_openai_completion
from backend.providers.local_llama import LocalLlamaProvider
from backend.providers.openai_compat import OpenAICompatProvider


@pytest.fixture(autouse=True)
def isolated_cfg(tmp_path, monkeypatch):
    temp_cfg = tmp_path / "config.json"
    monkeypatch.setattr(config_manager, "config_path", temp_cfg)
    monkeypatch.setattr(config_manager, "_config", None)
    config_manager.load()
    config_manager.update(
        {
            "fast_model_id": "qwen2.5-1.5b-instruct-q4",
            "heavy_model_id": "llama-3.2-3b-instruct-q4",
            "routing_mode": "auto_rules",
        }
    )
    yield tmp_path


@pytest.mark.asyncio
async def test_skip_chat_parsing_scoped_to_gemma3_and_auto_retry(tmp_path, monkeypatch):
    mgr = LlamaEngineManager()
    assert mgr._needs_skip_chat_parsing("qwen2.5-1.5b-instruct-q4", "qwen2.5-1.5b-instruct-q4_k_m.gguf") is False
    assert mgr._needs_skip_chat_parsing("llama-3.2-3b-instruct-q4", "Llama-3.2-3B-Instruct-Q4_K_M.gguf") is False
    assert mgr._needs_skip_chat_parsing("custom-gemma-3-1b-it", "gemma-3-1b-it-Q4_K_M.gguf") is True
    assert mgr._needs_skip_chat_parsing("gemma3-4b", "model.gguf") is True

    # Test subprocess argv omits --skip-chat-parsing for Qwen and includes it for Gemma 3
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "llama-server.exe").write_text("fake", encoding="utf-8")
    qwen_gguf = tmp_path / "qwen.gguf"
    gemma_gguf = tmp_path / "gemma-3-1b-it-Q4_K_M.gguf"
    qwen_gguf.write_text("gguf", encoding="utf-8")
    gemma_gguf.write_text("gguf", encoding="utf-8")

    monkeypatch.setattr(engine_mod, "BIN_DIR", fake_bin)
    monkeypatch.setattr(mgr, "_supports_skip_chat_parsing", lambda _p: True)
    monkeypatch.setattr(
        engine_mod,
        "profile_hardware",
        lambda: {"tier": "4gb", "backend": "cuda", "usable_vram_gb": 3.3, "recommended_ctx": 4096},
    )

    fake_models = {
        "qwen2.5-1.5b-instruct-q4": {
            "id": "qwen2.5-1.5b-instruct-q4",
            "name": "Qwen 2.5 1.5B",
            "downloaded": True,
            "local_path": str(qwen_gguf),
            "local_filename": qwen_gguf.name,
            "min_vram_gb": 1.8,
        },
        "custom-gemma-3-1b-it": {
            "id": "custom-gemma-3-1b-it",
            "name": "Gemma 3 1B",
            "downloaded": True,
            "local_path": str(gemma_gguf),
            "local_filename": gemma_gguf.name,
            "min_vram_gb": 1.5,
        },
    }
    monkeypatch.setattr(engine_mod, "get_model_by_id", lambda mid, hw_profile=None: fake_models.get(mid))

    recorded_cmds = []

    class FakeProc:
        pid = 99999
        returncode = None
        stdout = None
        stderr = None

        def terminate(self):
            self.returncode = 0

        def kill(self):
            self.returncode = -9

        async def wait(self):
            return 0

    async def fake_exec(*cmd, **_kwargs):
        recorded_cmds.append(list(cmd))
        return FakeProc()

    async def fake_health(*_args, **_kwargs):
        return True

    monkeypatch.setattr(engine_mod.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(mgr, "_check_health_once", fake_health)

    await mgr.ensure_model_loaded("qwen2.5-1.5b-instruct-q4")
    assert "--skip-chat-parsing" not in recorded_cmds[-1]
    assert mgr.get_status()["skip_chat_parsing"] is False

    await mgr.ensure_model_loaded("custom-gemma-3-1b-it")
    assert "--skip-chat-parsing" in recorded_cmds[-1]
    assert mgr.get_status()["skip_chat_parsing"] is True
    await mgr.stop_engine()

    # Test runtime 400 parser error marks model and retries once
    class FakeEngine:
        def __init__(self):
            self.marked = []
            self.reloaded = []

        def mark_needs_skip_chat_parsing(self, mid):
            self.marked.append(mid)

        async def ensure_model_loaded(self, mid):
            self.reloaded.append(mid)
            return {"running": True}

    fake_engine = FakeEngine()
    attempts = {"count": 0}

    class FakeResp:
        def __init__(self, status_code, text_data="", json_data=None):
            self.status_code = status_code
            self.text = text_data
            self._json = json_data or {}

        def json(self):
            return self._json

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, _url, json=None):
            attempts["count"] += 1
            if attempts["count"] == 1:
                return FakeResp(
                    400,
                    '{"error":{"code":400,"message":"Unable to generate parser for this template. Automatic parser generation failed"}}',
                )
            return FakeResp(
                200,
                json_data=make_openai_completion("mystery-model", "Recovered reply!"),
            )

    import backend.providers.local_llama as local_mod

    monkeypatch.setattr(local_mod.httpx, "AsyncClient", FakeAsyncClient)
    provider = LocalLlamaProvider(llama_port=9931, engine_mgr=fake_engine)
    res = await provider.chat_completion(
        {"model": "mystery-model", "messages": [{"role": "user", "content": "hi"}]}
    )
    assert attempts["count"] == 2
    assert fake_engine.marked == ["mystery-model"]
    assert fake_engine.reloaded == ["mystery-model"]
    assert res["choices"][0]["message"]["content"] == "Recovered reply!"


@pytest.mark.asyncio
async def test_reasoning_content_preserved_in_stream_and_non_stream(monkeypatch):
    import backend.providers.local_llama as local_mod
    import backend.providers.openai_compat as compat_mod

    sse_lines = [
        'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":"step 1 "},"finish_reason":null}]}',
        'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Final answer"},"finish_reason":"stop"}]}',
        "data: [DONE]",
    ]

    class FakeStreamResp:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for ln in sse_lines:
                yield ln

    class FakePostResp:
        status_code = 200

        def json(self):
            return {
                "id": "c2",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "deep thought",
                            "content": "42",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, *args, **kwargs):
            return FakeStreamResp()

        async def post(self, *args, **kwargs):
            return FakePostResp()

    monkeypatch.setattr(local_mod.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(compat_mod.httpx, "AsyncClient", FakeClient)

    local_p = LocalLlamaProvider()
    ds_p = OpenAICompatProvider("deepseek", "sk-test", "deepseek-reasoner")

    for prov in (local_p, ds_p):
        non_stream = await prov.chat_completion({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        assert non_stream["choices"][0]["message"]["reasoning_content"] == "deep thought"

        chunks = [c async for c in prov.chat_completion_stream({"model": "m", "messages": [{"role": "user", "content": "hi"}]})]
        assert chunks[0]["choices"][0]["delta"]["reasoning_content"] == "step 1 "
        assert chunks[1]["choices"][0]["delta"]["content"] == "Final answer"


def test_cors_blocks_untrusted_origin_allows_localhost():
    with TestClient(main_mod.app) as client:
        evil = client.get("/api/hardware", headers={"Origin": "https://evil.example"})
        assert evil.status_code == 200
        assert "access-control-allow-origin" not in {k.lower(): v for k, v in evil.headers.items()}

        good = client.get("/api/hardware", headers={"Origin": "http://127.0.0.1:8080"})
        assert good.status_code == 200
        assert good.headers.get("access-control-allow-origin") == "http://127.0.0.1:8080"


def test_external_client_sse_has_no_custom_router_events(monkeypatch):
    fake_models = [
        {
            "id": "qwen2.5-1.5b-instruct-q4",
            "name": "Qwen 2.5 1.5B Instruct (Q4_K_M)",
            "size_gb": 1.12,
            "downloaded": True,
        }
    ]
    monkeypatch.setattr(main_mod, "list_all_models", lambda hw_profile=None: fake_models)

    async def fake_ensure_loaded(model_id: str):
        return {"running": True, "active_model_id": model_id}

    monkeypatch.setattr(main_mod.engine_manager, "ensure_model_loaded", fake_ensure_loaded)
    monkeypatch.setattr(main_mod.engine_manager, "_current_model_id", None)

    class MockLocalProvider:
        async def chat_completion(self, _req):
            return make_openai_completion("qwen2.5-1.5b-instruct-q4", "Pure OpenAI JSON")

        async def chat_completion_stream(self, _req):
            yield make_openai_chunk("chatcmpl-ext", "qwen2.5-1.5b-instruct-q4", content="Hello")
            yield make_openai_chunk("chatcmpl-ext", "qwen2.5-1.5b-instruct-q4", finish_reason="stop")

    monkeypatch.setattr(main_mod, "_build_provider", lambda _d: MockLocalProvider())

    with TestClient(main_mod.app) as client:
        # External SDK stream: NO X-DynoLM-Client header
        r_ext = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
        )
        assert r_ext.status_code == 200
        assert "event: router_status" not in r_ext.text
        data_lines = [ln for ln in r_ext.text.splitlines() if ln.startswith("data:")]
        assert data_lines[-1] == "data: [DONE]"
        for ln in data_lines[:-1]:
            obj = json.loads(ln[5:].strip())
            assert "x_router_meta" not in obj
            assert isinstance(obj["choices"], list) and len(obj["choices"]) > 0

        # External SDK non-stream: NO x_router_meta
        r_ext_ns = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}], "stream": False},
        )
        assert r_ext_ns.status_code == 200
        assert "x_router_meta" not in r_ext_ns.json()

        # Dashboard stream: WITH X-DynoLM-Client: dashboard
        r_dash = client.post(
            "/v1/chat/completions",
            headers={"X-DynoLM-Client": "dashboard"},
            json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
        )
        assert r_dash.status_code == 200
        assert "event: router_status" in r_dash.text
        dash_data = [ln for ln in r_dash.text.splitlines() if ln.startswith("data:") and ln[5:].strip() != "[DONE]"]
        assert "x_router_meta" in json.loads(dash_data[-1][5:].strip())


def test_engine_warmup_status_message_after_8s():
    mgr = LlamaEngineManager()
    mgr._swapping = True
    mgr._starting_backend = "cuda"
    mgr._starting_since = time.monotonic() - 2.0
    s_early = mgr.get_status()
    assert s_early["status_message"] == "Swapping model..."
    assert s_early["startup_elapsed_sec"] < 8.0

    mgr._starting_since = time.monotonic() - 10.5
    s_warm = mgr.get_status()
    assert s_warm["startup_elapsed_sec"] >= 10.0
    assert "Warming up GPU kernels" in s_warm["status_message"]
