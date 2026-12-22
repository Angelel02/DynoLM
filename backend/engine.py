"""Subprocess lifecycle manager for llama-server.exe with Windows zero-zombie cleanup."""

from __future__ import annotations

import asyncio
import atexit
from collections import deque
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set

import httpx

from backend.catalog import compute_n_gpu_layers, get_model_by_id
from backend.config import BIN_DIR, config_manager
from backend.hardware import profile_hardware

CREATE_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
CREATE_NEW_PROCESS_GROUP: int = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)


class LlamaEngineManager:
    """Manages a single local llama-server.exe subprocess with mutex-locked hot-swapping."""

    def __init__(self) -> None:
        self._swap_lock = asyncio.Lock()
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._reader_tasks: List[asyncio.Task[None]] = []
        self._logs: Deque[str] = deque(maxlen=200)
        self._current_model_id: Optional[str] = None
        self._current_model_name: Optional[str] = None
        self._started_at: Optional[float] = None
        self._swapping: bool = False
        self._target_model_id: Optional[str] = None
        self._last_error: Optional[str] = None
        self._skip_chat_parsing_checked: Optional[bool] = None
        self._skip_chat_parsing_models: Set[str] = set()
        self._current_skip_chat_parsing: bool = False
        self._starting_since: Optional[float] = None
        self._starting_backend: str = "cpu"

    @property
    def current_model_id(self) -> Optional[str]:
        return self._current_model_id

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def get_logs(self) -> List[str]:
        return list(self._logs)

    def _append_log(self, line: str) -> None:
        cleaned = line.rstrip("\r\n")
        if cleaned:
            self._logs.append(cleaned)

    async def _pump_stream(self, stream: Optional[asyncio.StreamReader]) -> None:
        if stream is None:
            return
        try:
            while True:
                raw = await stream.readline()
                if not raw:
                    break
                text = raw.decode("utf-8", errors="replace")
                self._append_log(text)
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def _check_health_once(
        self, llama_port: int, client: Optional[httpx.AsyncClient] = None
    ) -> bool:
        url = f"http://127.0.0.1:{llama_port}/health"
        try:
            if client is not None:
                resp = await client.get(url)
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("status") == "ok"
                return False
            async with httpx.AsyncClient(timeout=1.5, trust_env=False) as temp_client:
                resp = await temp_client.get(url)
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("status") == "ok"
        except Exception:
            return False
        return False

    def _supports_skip_chat_parsing(self, exe_path: Path) -> bool:
        """Check whether llama-server.exe supports --skip-chat-parsing (prevents Gemma 3 PEG parser errors)."""
        if self._skip_chat_parsing_checked is not None:
            return self._skip_chat_parsing_checked
        kwargs: Dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 4.0,
        }
        if os.name == "nt":
            kwargs["creationflags"] = CREATE_NO_WINDOW
        try:
            proc = subprocess.run([str(exe_path), "--help"], **kwargs)
            help_text = (proc.stdout or "") + (proc.stderr or "")
            self._skip_chat_parsing_checked = "--skip-chat-parsing" in help_text
        except Exception:
            self._skip_chat_parsing_checked = False
        return self._skip_chat_parsing_checked

    def _needs_skip_chat_parsing(self, model_id: str, filename: str = "") -> bool:
        """Return True if a model requires --skip-chat-parsing due to template parser incompatibility."""
        if model_id in self._skip_chat_parsing_models:
            return True
        combined = f"{model_id} {filename}".lower()
        return "gemma-3" in combined or "gemma3" in combined

    def mark_needs_skip_chat_parsing(self, model_id: str) -> None:
        """Dynamically mark a model as requiring --skip-chat-parsing after a runtime parser 400."""
        if model_id:
            self._skip_chat_parsing_models.add(model_id)

    async def ensure_model_loaded(self, model_id: str) -> Dict[str, Any]:
        """Ensure the specified model is loaded in llama-server.exe, hot-swapping if needed."""
        cfg = config_manager.get()
        if (
            self._current_model_id == model_id
            and self.is_running()
            and (not self._needs_skip_chat_parsing(model_id) or self._current_skip_chat_parsing)
            and await self._check_health_once(cfg.llama_port)
        ):
            return self.get_status()

        async with self._swap_lock:
            cfg = config_manager.get()
            if (
                self._current_model_id == model_id
                and self.is_running()
                and (not self._needs_skip_chat_parsing(model_id) or self._current_skip_chat_parsing)
                and await self._check_health_once(cfg.llama_port)
            ):
                return self.get_status()

            exe_path = BIN_DIR / "llama-server.exe"
            if not exe_path.exists():
                raise FileNotFoundError(
                    "llama-server.exe is missing in ./bin/. Click 'Install Engine' to download it."
                )

            hw = await asyncio.to_thread(profile_hardware)
            model = get_model_by_id(model_id, hw_profile=hw)
            if not model:
                raise KeyError(f"Model '{model_id}' not found in catalog or local models.")
            if not model.get("downloaded") or not model.get("local_path"):
                raise FileNotFoundError(
                    f"Model '{model['name']}' is not downloaded yet. Download it first."
                )

            model_path = Path(model["local_path"]).resolve()
            if not model_path.exists():
                raise FileNotFoundError(f"GGUF file missing on disk: {model_path}")

            self._swapping = True
            self._target_model_id = model_id
            self._last_error = None
            self._starting_since = time.monotonic()
            self._starting_backend = str(hw.get("backend") or "cpu")

            try:
                await self._stop_locked()

                # Respect tight hardware limits for context size
                ctx = int(cfg.context_size or hw.get("recommended_ctx", 4096))
                if hw.get("tier") == "4gb" and ctx > 4096:
                    ctx = 4096
                ngl = compute_n_gpu_layers(model, hw)
                model_filename = str(model.get("local_filename") or model_path.name)
                use_skip_parsing = bool(
                    self._needs_skip_chat_parsing(model_id, model_filename)
                    and await asyncio.to_thread(self._supports_skip_chat_parsing, exe_path)
                )

                cmd = [
                    str(exe_path),
                    "-m",
                    str(model_path),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(cfg.llama_port),
                    "-c",
                    str(ctx),
                    "-ngl",
                    str(ngl),
                    "--parallel",
                    "1",
                    "--metrics",
                ]
                if use_skip_parsing:
                    cmd.append("--skip-chat-parsing")
                self._current_skip_chat_parsing = use_skip_parsing

                self._logs.clear()
                self._append_log(f"[DynoLM] Starting llama-server.exe: {' '.join(cmd)}")

                kwargs: Dict[str, Any] = {
                    "stdout": asyncio.subprocess.PIPE,
                    "stderr": asyncio.subprocess.PIPE,
                    "cwd": str(BIN_DIR),
                }
                if os.name == "nt":
                    kwargs["creationflags"] = CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW

                self._proc = await asyncio.create_subprocess_exec(*cmd, **kwargs)
                self._reader_tasks = [
                    asyncio.create_task(self._pump_stream(self._proc.stdout)),
                    asyncio.create_task(self._pump_stream(self._proc.stderr)),
                ]

                # Poll /health every 300ms up to 180s (covers cold Windows Defender / CUDA JIT first load)
                deadline = time.monotonic() + 180.0
                async with httpx.AsyncClient(timeout=1.5, trust_env=False) as health_client:
                    while time.monotonic() < deadline:
                        if self._proc.returncode is not None:
                            await asyncio.sleep(0.1)
                            tail = "\n".join(list(self._logs)[-12:])
                            msg = (
                                f"llama-server.exe exited prematurely (code {self._proc.returncode}).\n"
                                f"{tail}"
                            )
                            self._last_error = msg
                            await self._stop_locked()
                            raise RuntimeError(msg)

                        if await self._check_health_once(cfg.llama_port, client=health_client):
                            self._current_model_id = model_id
                            self._current_model_name = model["name"]
                            self._started_at = time.time()
                            self._last_error = None
                            self._append_log(
                                f"[DynoLM] Engine ready: {model['name']} (ngl={ngl}, ctx={ctx})"
                            )
                            return self.get_status()

                        await asyncio.sleep(0.3)

                tail = "\n".join(list(self._logs)[-12:])
                msg = f"Timed out waiting 180s for llama-server.exe /health.\n{tail}"
                self._last_error = msg
                await self._stop_locked()
                raise TimeoutError(msg)
            finally:
                self._swapping = False
                self._target_model_id = None
                self._starting_since = None

    async def stop_engine(self) -> Dict[str, Any]:
        """Stop llama-server.exe cleanly and guarantee zero zombie processes."""
        async with self._swap_lock:
            await self._stop_locked()
            return self.get_status()

    async def _stop_locked(self) -> None:
        proc = self._proc
        if proc is not None and proc.returncode is None:
            pid = proc.pid
            self._append_log(f"[DynoLM] Stopping llama-server.exe (PID {pid})...")
            try:
                proc.terminate()
            except ProcessLookupError:
                pass

            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                if os.name == "nt" and pid:
                    try:
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(pid)],
                            capture_output=True,
                            timeout=4.0,
                            creationflags=CREATE_NO_WINDOW,
                        )
                    except Exception:
                        pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except Exception:
                    pass

        for task in self._reader_tasks:
            if not task.done():
                task.cancel()
        self._reader_tasks = []
        self._proc = None
        self._current_model_id = None
        self._current_model_name = None
        self._started_at = None
        self._current_skip_chat_parsing = False

    def stop_engine_sync(self) -> None:
        """Synchronous emergency cleanup for atexit and signal handlers."""
        proc = self._proc
        if proc is None or proc.returncode is not None:
            return
        pid = proc.pid
        try:
            proc.terminate()
        except Exception:
            pass
        if os.name == "nt" and pid:
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True,
                    timeout=3.0,
                    creationflags=CREATE_NO_WINDOW,
                )
            except Exception:
                pass
        else:
            try:
                proc.kill()
            except Exception:
                pass
        self._proc = None
        self._current_model_id = None
        self._current_model_name = None
        self._started_at = None
        self._current_skip_chat_parsing = False

    def get_status(self) -> Dict[str, Any]:
        """Return current subprocess status summary."""
        running = self.is_running()
        uptime = int(time.time() - self._started_at) if (running and self._started_at) else 0
        startup_elapsed = (
            round(max(0.0, time.monotonic() - self._starting_since), 1)
            if self._starting_since is not None
            else 0.0
        )

        if self._swapping or self._starting_since is not None:
            if startup_elapsed > 8.0 and self._starting_backend == "cuda":
                status_message = (
                    "Warming up GPU kernels (first launch can take ~60s; subsequent starts take ~3s)..."
                )
            elif startup_elapsed > 8.0:
                status_message = "Warming up model into memory..."
            else:
                status_message = "Swapping model..."
        elif running:
            status_message = f"Running: {self._current_model_name or self._current_model_id}"
        else:
            status_message = "Engine Stopped"

        return {
            "running": running,
            "swapping": self._swapping,
            "target_model_id": self._target_model_id,
            "active_model_id": self._current_model_id if running else None,
            "active_model_name": self._current_model_name if running else None,
            "pid": self._proc.pid if (running and self._proc) else None,
            "uptime_seconds": uptime,
            "skip_chat_parsing": bool(running and self._current_skip_chat_parsing),
            "startup_elapsed_sec": startup_elapsed,
            "status_message": status_message,
            "last_error": self._last_error,
        }


engine_manager = LlamaEngineManager()
atexit.register(engine_manager.stop_engine_sync)
