"""Async resumable GGUF model downloader and llama-server.exe auto-installer."""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from backend.catalog import get_model_by_id, resolve_hf_gguf_filename
from backend.config import BIN_DIR, MODELS_DIR

CREATE_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
CHUNK_SIZE = 1024 * 1024  # 1 MB


class DownloadManager:
    """Manages background GGUF downloads and llama.cpp Windows binary installation."""

    def __init__(self) -> None:
        self._downloads: Dict[str, Dict[str, Any]] = {}
        self._tasks: Dict[str, asyncio.Task[None]] = {}
        self._binary_progress: Dict[str, Any] = {
            "status": "idle",
            "stage": "",
            "release_tag": "",
            "asset_name": "",
            "bytes_downloaded": 0,
            "total_bytes": 0,
            "percent": 0.0,
            "error": None,
        }
        self._binary_task: Optional[asyncio.Task[None]] = None

    def get_all_downloads(self) -> Dict[str, Dict[str, Any]]:
        """Return live download states keyed by model_id."""
        return {k: dict(v) for k, v in self._downloads.items()}

    def get_binary_status(self) -> Dict[str, Any]:
        """Check whether ./bin/llama-server.exe exists and executes cleanly."""
        BIN_DIR.mkdir(parents=True, exist_ok=True)
        exe_path = BIN_DIR / "llama-server.exe"
        if not exe_path.exists():
            return {
                "installed": False,
                "runnable": False,
                "path": str(exe_path),
                "version": None,
                "error": "llama-server.exe not found in ./bin/",
            }

        kwargs: Dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 4.0,
        }
        if os.name == "nt":
            kwargs["creationflags"] = CREATE_NO_WINDOW

        try:
            proc = subprocess.run([str(exe_path), "--version"], **kwargs)
            combined_out = (proc.stdout or proc.stderr or "").strip()
            first_line = combined_out.splitlines()[0] if combined_out else "llama-server"
            if proc.returncode == 0:
                return {
                    "installed": True,
                    "runnable": True,
                    "path": str(exe_path),
                    "version": first_line,
                    "error": None,
                }
            return {
                "installed": True,
                "runnable": False,
                "path": str(exe_path),
                "version": None,
                "error": combined_out or f"Exited with code {proc.returncode}",
            }
        except (OSError, subprocess.SubprocessError) as exc:
            return {
                "installed": True,
                "runnable": False,
                "path": str(exe_path),
                "version": None,
                "error": str(exc),
            }

    def get_binary_install_progress(self) -> Dict[str, Any]:
        """Return current llama.cpp binary installation progress."""
        return dict(self._binary_progress)

    def start_model_download(self, model_id: str) -> Dict[str, Any]:
        """Kick off background resumable download for a catalog or custom model."""
        existing_task = self._tasks.get(model_id)
        if existing_task and not existing_task.done():
            return dict(self._downloads[model_id])

        model = get_model_by_id(model_id)
        if not model:
            raise KeyError(f"Unknown model_id: {model_id}")
        if not model.get("hf_repo"):
            raise ValueError(f"Model '{model_id}' has no Hugging Face repository configured.")

        self._downloads[model_id] = {
            "model_id": model_id,
            "status": "downloading",
            "bytes_downloaded": 0,
            "total_bytes": int(float(model.get("size_gb", 0)) * (1024 ** 3)),
            "speed_mbps": 0.0,
            "percent": 0.0,
            "error": None,
            "filename": model.get("local_filename") or "",
        }
        task = asyncio.create_task(self._download_model_worker(model))
        self._tasks[model_id] = task
        return dict(self._downloads[model_id])

    def cancel_model_download(self, model_id: str) -> Dict[str, Any]:
        """Cancel an active download task."""
        task = self._tasks.get(model_id)
        if task and not task.done():
            task.cancel()
        state = self._downloads.get(model_id)
        if state:
            state["status"] = "cancelled"
            return dict(state)
        return {"model_id": model_id, "status": "cancelled"}

    async def _download_model_worker(self, model: Dict[str, Any]) -> None:
        model_id = model["id"]
        state = self._downloads[model_id]
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        try:
            if model.get("hf_filename"):
                filename = model["hf_filename"]
                url = f"https://huggingface.co/{model['hf_repo']}/resolve/main/{filename}"
                target_name = model.get("local_filename") or Path(filename).name
                total_hint = 0
            else:
                resolved = await asyncio.to_thread(
                    resolve_hf_gguf_filename,
                    model["hf_repo"],
                    model.get("hf_filename_pattern") or "Q4_K_M.gguf",
                )
                url = resolved["download_url"]
                target_name = model.get("local_filename") or resolved["basename"]
                total_hint = resolved.get("size_bytes") or 0

            state["filename"] = target_name
            final_path = MODELS_DIR / target_name
            part_path = MODELS_DIR / f"{target_name}.part"

            await self._stream_to_file_resumable(
                url=url,
                part_path=part_path,
                final_path=final_path,
                state=state,
                total_hint=total_hint,
            )
            state["status"] = "completed"
            state["percent"] = 100.0
            state["speed_mbps"] = 0.0
        except asyncio.CancelledError:
            state["status"] = "cancelled"
            state["speed_mbps"] = 0.0
            raise
        except Exception as exc:
            state["status"] = "error"
            state["error"] = str(exc)
            state["speed_mbps"] = 0.0

    async def _stream_to_file_resumable(
        self,
        url: str,
        part_path: Path,
        final_path: Path,
        state: Dict[str, Any],
        total_hint: int = 0,
    ) -> None:
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0
        headers = {"User-Agent": "DynoLM/1.0"}
        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"

        timeout = httpx.Timeout(30.0, read=120.0)
        async with httpx.AsyncClient(follow_redirects=True, timeout=timeout) as client:
            async with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code == 416 and existing_bytes > 0:
                    # Range unsatisfiable: restart cleanly
                    part_path.unlink(missing_ok=True)
                    existing_bytes = 0
                    return await self._stream_to_file_resumable(
                        url, part_path, final_path, state, total_hint
                    )

                resp.raise_for_status()

                is_resumed = resp.status_code == 206 and existing_bytes > 0
                mode = "ab" if is_resumed else "wb"
                downloaded = existing_bytes if is_resumed else 0

                total_bytes = 0
                content_range = resp.headers.get("Content-Range", "")
                if "/" in content_range:
                    try:
                        total_bytes = int(content_range.split("/")[-1])
                    except ValueError:
                        total_bytes = 0
                if not total_bytes:
                    content_len = int(resp.headers.get("Content-Length") or 0)
                    total_bytes = (downloaded + content_len) if is_resumed else content_len
                if not total_bytes and total_hint:
                    total_bytes = total_hint

                state["bytes_downloaded"] = downloaded
                state["total_bytes"] = total_bytes

                start_ts = time.monotonic()
                session_bytes = 0

                with open(part_path, mode) as fh:
                    async for chunk in resp.aiter_bytes(CHUNK_SIZE):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        downloaded += len(chunk)
                        session_bytes += len(chunk)
                        elapsed = max(0.05, time.monotonic() - start_ts)
                        state["bytes_downloaded"] = downloaded
                        if total_bytes > 0:
                            state["total_bytes"] = total_bytes
                            state["percent"] = round(min(99.9, (downloaded / total_bytes) * 100.0), 2)
                        state["speed_mbps"] = round((session_bytes / (1024.0 * 1024.0)) / elapsed, 2)

        os.replace(part_path, final_path)

    def start_binary_install(self, backend: str = "cpu") -> Dict[str, Any]:
        """Start background download & extraction of ggml-org/llama.cpp Windows binaries."""
        if self._binary_task and not self._binary_task.done():
            return self.get_binary_install_progress()

        self._binary_progress = {
            "status": "downloading",
            "stage": "Querying GitHub Releases...",
            "release_tag": "",
            "asset_name": "",
            "bytes_downloaded": 0,
            "total_bytes": 0,
            "percent": 0.0,
            "error": None,
        }
        self._binary_task = asyncio.create_task(self._install_binary_worker(backend))
        return self.get_binary_install_progress()

    @staticmethod
    def select_llama_release_assets(
        assets: List[Dict[str, Any]], backend: str
    ) -> List[Dict[str, Any]]:
        """Choose the primary llama.cpp Windows x64 zip (and optional cudart zip) from GitHub assets."""
        zips = [
            a for a in assets
            if str(a.get("name", "")).lower().endswith(".zip")
            and "win" in str(a.get("name", "")).lower()
            and "x64" in str(a.get("name", "")).lower()
        ]
        chosen: List[Dict[str, Any]] = []

        if backend == "cuda":
            cuda_bins = [
                a for a in zips
                if "cuda" in a["name"].lower() and not a["name"].lower().startswith("cudart")
            ]
            # Prefer CUDA 12.4 if present, else highest CUDA version
            preferred = [a for a in cuda_bins if "12.4" in a["name"]]
            main_asset = preferred[0] if preferred else (cuda_bins[-1] if cuda_bins else None)
            if main_asset:
                chosen.append(main_asset)
                # Look for matching cudart runtime zip
                ver_match = re.search(r"cuda-([0-9.]+)", main_asset["name"].lower())
                cudart_candidates = [
                    a for a in zips
                    if a["name"].lower().startswith("cudart") and "cuda" in a["name"].lower()
                ]
                if ver_match and cudart_candidates:
                    exact = [a for a in cudart_candidates if ver_match.group(1) in a["name"].lower()]
                    chosen.append(exact[0] if exact else cudart_candidates[-1])
                elif cudart_candidates:
                    chosen.append(cudart_candidates[-1])
                return chosen

        if backend == "vulkan":
            vulkan_bins = [a for a in zips if "vulkan" in a["name"].lower()]
            if vulkan_bins:
                return [vulkan_bins[0]]

        cpu_bins = [
            a for a in zips
            if "cpu" in a["name"].lower() or "avx2" in a["name"].lower() or "noavx" in a["name"].lower()
        ]
        if cpu_bins:
            # Prefer win-cpu-x64 or avx2
            exact_cpu = [a for a in cpu_bins if "cpu" in a["name"].lower()]
            return [exact_cpu[0] if exact_cpu else cpu_bins[0]]

        if zips:
            return [zips[0]]
        raise FileNotFoundError("No Windows x64 zip asset found in latest llama.cpp release.")

    @classmethod
    def select_release_and_assets(
        cls, releases: List[Dict[str, Any]], backend: str
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Find the newest non-draft release containing Windows x64 zip assets."""
        for rel in releases:
            if not isinstance(rel, dict) or rel.get("draft"):
                continue
            assets = rel.get("assets") or []
            try:
                chosen = cls.select_llama_release_assets(assets, backend)
                return rel, chosen
            except FileNotFoundError:
                continue
        raise FileNotFoundError("No Windows x64 zip asset found in recent llama.cpp releases.")

    async def _install_binary_worker(self, backend: str) -> None:
        BIN_DIR.mkdir(parents=True, exist_ok=True)
        try:
            headers = {
                "Accept": "application/vnd.github+json",
                "User-Agent": "DynoLM/1.0",
            }
            async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
                rel_resp = await client.get(
                    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
                    headers=headers,
                )
                rel_resp.raise_for_status()
                releases = rel_resp.json()
                if isinstance(releases, dict):
                    releases = [releases]

            release, assets_to_fetch = self.select_release_and_assets(releases, backend)
            self._binary_progress["release_tag"] = release.get("tag_name", "")

            total_all = sum(int(a.get("size") or 0) for a in assets_to_fetch)
            self._binary_progress["total_bytes"] = total_all
            cumulative_downloaded = 0

            for idx, asset in enumerate(assets_to_fetch):
                asset_name = asset["name"]
                url = asset["browser_download_url"]
                self._binary_progress["asset_name"] = asset_name
                self._binary_progress["stage"] = f"Downloading {asset_name} ({idx + 1}/{len(assets_to_fetch)})..."
                zip_path = BIN_DIR / asset_name
                part_path = BIN_DIR / f"{asset_name}.part"

                async with httpx.AsyncClient(
                    follow_redirects=True, timeout=httpx.Timeout(30.0, read=120.0)
                ) as client:
                    async with client.stream("GET", url, headers={"User-Agent": "DynoLM/1.0"}) as resp:
                        resp.raise_for_status()
                        with open(part_path, "wb") as fh:
                            async for chunk in resp.aiter_bytes(CHUNK_SIZE):
                                if not chunk:
                                    continue
                                fh.write(chunk)
                                cumulative_downloaded += len(chunk)
                                self._binary_progress["bytes_downloaded"] = cumulative_downloaded
                                if total_all > 0:
                                    self._binary_progress["percent"] = round(
                                        min(95.0, (cumulative_downloaded / total_all) * 95.0), 2
                                    )

                os.replace(part_path, zip_path)
                self._binary_progress["stage"] = f"Extracting {asset_name}..."
                await asyncio.to_thread(self._extract_llama_zip, zip_path)
                zip_path.unlink(missing_ok=True)

            status = self.get_binary_status()
            if not status["installed"]:
                raise RuntimeError("Extraction finished, but llama-server.exe was not found.")

            self._binary_progress["status"] = "completed"
            self._binary_progress["stage"] = "Ready"
            self._binary_progress["percent"] = 100.0
        except Exception as exc:
            self._binary_progress["status"] = "error"
            self._binary_progress["error"] = str(exc)
            self._binary_progress["stage"] = "Failed"

    @staticmethod
    def _extract_llama_zip(zip_path: Path) -> None:
        """Safely extract llama-server.exe, DLLs, and licenses into ./bin/."""
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                basename = Path(member.filename).name
                if not basename:
                    continue
                lower = basename.lower()
                if lower.endswith((".exe", ".dll")) or lower.startswith("license"):
                    target = BIN_DIR / basename
                    with zf.open(member, "r") as src, open(target, "wb") as dst:
                        while True:
                            buf = src.read(CHUNK_SIZE)
                            if not buf:
                                break
                            dst.write(buf)


download_manager = DownloadManager()
