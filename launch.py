"""Windows launcher for DynoLM: starts FastAPI/uvicorn and opens browser on health."""

from __future__ import annotations

import os
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import config_manager
from backend.engine import engine_manager


def _open_browser_when_ready(url: str) -> None:
    health_url = f"{url}/api/engine/status"
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.25)


def main() -> None:
    os.chdir(ROOT_DIR)
    config_manager.ensure_dirs()
    cfg = config_manager.load()
    port = int(cfg.server_port or 8080)
    base_url = f"http://127.0.0.1:{port}"

    print("=" * 60)
    print("  DynoLM - Local AI Auto-Router & Hardware Optimizer")
    print(f"  Dashboard & OpenAI Endpoint: {base_url}")
    print(f"  OpenAI Base URL:             {base_url}/v1")
    print("  Press Ctrl+C to stop cleanly and free all VRAM.")
    print("=" * 60)

    threading.Thread(target=_open_browser_when_ready, args=(base_url,), daemon=True).start()

    try:
        uvicorn.run(
            "backend.main:app",
            host="127.0.0.1",
            port=port,
            log_level="info",
        )
    finally:
        engine_manager.stop_engine_sync()


if __name__ == "__main__":
    main()
