# DynoLM — Local AI Auto-Router & Hardware Optimizer

[![Tests](https://github.com/Angelel02/DynoLM/actions/workflows/tests.yml/badge.svg)](https://github.com/Angelel02/DynoLM/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)

**DynoLM** is a standalone, Windows-first local AI dashboard and drop-in OpenAI-compatible smart router powered directly by `llama.cpp` (`llama-server.exe`) — **no Ollama, Docker, or WSL required**.

Built for PC gamers, creators, and developers with **4 GB VRAM / 8 GB RAM** up to **24 GB+ VRAM**, DynoLM detects your GPU/CPU/RAM, discovers and ranks right-sized GGUF models from Hugging Face, benchmarks real `tokens/sec`, hot-swaps a single local model at a time to protect VRAM headroom, and exposes a unified `http://127.0.0.1:8080/v1` endpoint with optional BYOK cloud overflow (**Google Gemini, OpenAI, Anthropic Claude, DeepSeek**).

---

## Screenshots

| Smart Chat & Reasoning UI | Hardware-Matched 3-Tab Models Hub |
| :---: | :---: |
| ![DynoLM Smart Chat](docs/screenshots/chat.png) | ![DynoLM Models Hub](docs/screenshots/models.png) |

---

## Key Features

- **1-Click Engine & Zero-Zombie VRAM Control:** Automatically downloads the matching official `ggml-org/llama.cpp` Windows release (`CUDA` + `cudart` DLLs, `Vulkan`, or `CPU`) into `./bin/`. Includes a persistent red **Stop Engine** button to kill `llama-server.exe` immediately and free 100% of VRAM before gaming.
- **3-Tab Models Hub & Live Hugging Face Discovery:**
  - **Recommended for My PC:** Live Hugging Face discovery with trusted-publisher filtering, base-model deduplication, VRAM compatibility scoring (`Optimal`, `Fits`, `Tight`), 6-hour disk cache, and offline curated fallback.
  - **Explore All Models:** Debounced search across Hugging Face GGUF models with sort, `Fits My GPU Only`, `Trusted Publishers Only`, and category filters (`Coding`, `Reasoning`, `Vision`, `General`), plus a **Quantization Picker Modal** that auto-selects the best quant for your GPU.
  - **My Models:** Disk usage overview, **Fast** / **Heavy** lane role toggles, standardized **15s Benchmark** (TTFT, `tok/s`, GPU offload verification), and automatic discovery of `.gguf` files dropped into `./models/`.
- **Smart Auto-Router & Cloud BYOK Overflow:** Routes quick prompts to **Fast Local** (`0ms` rules or `Smart Judge`), coding/debugging/long prompts to **Heavy Local**, and optional long-context or escalated prompts to **Gemini, OpenAI, Claude, or DeepSeek** with masked key storage and connection testing.
- **Full-Featured Chat Workspace:** Per-chat **Model Selector** (`auto`, `local-fast`, `local-heavy`, specific GGUFs, or cloud lanes), **Memory ON/OFF** toggle, **Saved Chats** persistence (`chats.json`), and a collapsible **Thinking / `<think>`** accordion for reasoning models (Qwen3, DeepSeek-R1, QwQ).
- **Drop-In OpenAI Endpoint:** Built-in chat and external tools (`openai` Python SDK, Continue.dev, Cursor, Open WebUI) share `http://127.0.0.1:8080/v1`.

---

## 3-Step Windows Quickstart

1. **Ensure Python 3.10+ is installed** (with `python` in `PATH`).
2. **Double-click `run.bat`** (or run `.\run.bat` in PowerShell / Command Prompt). It creates a local `venv/`, installs dependencies from `requirements.txt`, starts the server on `http://127.0.0.1:8080`, and opens your browser automatically.
3. **Install Engine & Models in the UI:**
   - Click **1-Click Install Engine** in the top banner to fetch `llama-server.exe` into `./bin/`.
   - Open **Models & Benchmark** and click **1-Click Recommended Setup** (or browse **Recommended** / **Explore All Models**) to download and assign your Fast & Heavy GGUF models.

---

## Manual `llama-server.exe` Fallback Instructions

If you are offline or prefer to supply your own `llama.cpp` binary:

1. Download the appropriate Windows x64 archive from [ggml-org/llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) (e.g., `llama-bXXXX-bin-win-cuda-12.4-x64.zip` + `cudart-llama-bin-win-cuda-12.4-x64.zip` for NVIDIA, or `win-vulkan-x64.zip` / `win-cpu-x64.zip`).
2. Extract `llama-server.exe` and all `.dll` files directly into `./bin/`.
3. Restart DynoLM — the top status banner will recognize `./bin/llama-server.exe` automatically.

You can also drop any `.gguf` file directly into `./models/` and it will appear automatically in **My Models**.

---

## Connecting External Tools

Both the built-in Chat UI and external tools use the exact same router endpoint:

- **Base URL:** `http://127.0.0.1:8080/v1`
- **API Key:** `local-not-required`
- **Model IDs:** `auto` (smart routing), `local-fast`, `local-heavy`, `cloud-gemini`, `cloud-openai`, `cloud-claude`, `cloud-deepseek`, or any downloaded local model ID.

### Python (`openai` SDK)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="local-not-required",
)

response = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Write a fast Python merge sort."}],
)
print(response.choices[0].message.content)
```

### Continue.dev (`config.yaml`)

```yaml
name: DynoLM Auto-Router
version: 1.0.0
schema: v1
models:
  - name: DynoLM Auto
    provider: openai
    model: auto
    apiBase: http://127.0.0.1:8080/v1
    apiKey: local-not-required
```

### Cursor / Open WebUI

- **Base URL / Endpoint:** `http://127.0.0.1:8080/v1`
- **API Key:** `local-not-required`
- **Model:** `auto`

---

## Running Tests

```powershell
.\venv\Scripts\python.exe -m pytest -v
```

---

## Documentation & Licenses

- Detailed technical architecture report: [`docs/DynoLM.tex`](docs/DynoLM.tex)
- DynoLM is licensed under the [MIT License](LICENSE).
- Orchestrates official releases of [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT License). Downloaded GGUF models remain subject to their respective upstream model licenses (e.g., Apache-2.0, MIT, Gemma, Llama Community License).
