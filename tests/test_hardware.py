"""Unit tests for backend/hardware.py GPU detection and VRAM tier calculation."""

from backend.hardware import (
    parse_cim_video_output,
    parse_nvidia_smi_output,
    profile_hardware,
)


def test_hardware_4gb_nvidia():
    nv = parse_nvidia_smi_output("NVIDIA GeForce GTX 1650 Ti, 4096, 3600, 560.94")
    profile = profile_hardware(nvidia_gpus=nv, fallback_gpus=[])

    assert profile["gpu"]["name"] == "NVIDIA GeForce GTX 1650 Ti"
    assert profile["gpu_vendor"] == "nvidia"
    assert profile["backend"] == "cuda"
    assert profile["tier"] == "4gb"
    assert profile["vram_headroom_gb"] == 0.7
    assert profile["usable_vram_gb"] == 3.3
    assert profile["recommended_ctx"] == 4096
    assert profile["recommended_fast_model_id"] == "qwen2.5-1.5b-instruct-q4"
    assert profile["recommended_heavy_model_id"] == "llama-3.2-3b-instruct-q4"


def test_hardware_8gb_nvidia():
    nv = parse_nvidia_smi_output("NVIDIA GeForce RTX 4060, 8192, 7500, 561.09")
    profile = profile_hardware(nvidia_gpus=nv, fallback_gpus=[])

    assert profile["tier"] == "8gb"
    assert profile["backend"] == "cuda"
    assert profile["vram_headroom_gb"] == 1.0
    assert profile["usable_vram_gb"] == 7.0
    assert profile["recommended_ctx"] == 8192


def test_hardware_16gb_nvidia():
    nv = parse_nvidia_smi_output("NVIDIA GeForce RTX 4080, 16384, 15100, 565.00")
    profile = profile_hardware(nvidia_gpus=nv, fallback_gpus=[])

    assert profile["tier"] == "16gb_plus"
    assert profile["backend"] == "cuda"
    assert profile["vram_headroom_gb"] == 1.5
    assert profile["usable_vram_gb"] == 14.5
    assert profile["recommended_ctx"] == 16384


def test_hardware_cpu_only():
    profile = profile_hardware(nvidia_gpus=[], fallback_gpus=[])

    assert profile["gpu_vendor"] == "none"
    assert profile["backend"] == "cpu"
    assert profile["tier"] == "cpu_only"
    assert profile["usable_vram_gb"] == 0.0
    assert profile["recommended_ctx"] == 4096


def test_hardware_amd_cim_fallback():
    cim_json = '[{"Name": "AMD Radeon RX 6600", "AdapterRAM": 8589934592}]'
    fb = parse_cim_video_output(cim_json)
    profile = profile_hardware(nvidia_gpus=[], fallback_gpus=fb)

    assert profile["gpu_vendor"] == "amd"
    assert profile["backend"] == "vulkan"
    assert profile["tier"] == "8gb"
    assert profile["recommended_ctx"] == 8192
