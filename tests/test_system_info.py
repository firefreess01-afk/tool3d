"""Unit tests for hardware, GPU, and software detection (`core/system_info.py`) and Metashape GPU selection."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock

from core.system_info import (
    GPUInfo,
    _parse_reg_vram_bytes,
    _shorten_cpu_name,
    build_hardware_profile,
    detect_cpu,
    detect_gpus,
    detect_memory,
    detect_os_info,
    detect_system_info,
    format_gpu_summary,
    format_vram_gb,
)

HARNESS_ROOT = Path(__file__).resolve().parent.parent


def test_detect_gpus_filters_virtual_and_deduplicates_nvidia() -> None:
    fake_nvidia = [
        GPUInfo(
            index=0,
            name="NVIDIA GeForce RTX 5070",
            vendor="NVIDIA",
            vram_mb=12227,
            vram_gb=11.9,
            driver_version="621.47",
            cuda_compute="12.0",
            backend="CUDA / Vulkan",
            is_dedicated=True,
            is_virtual=False,
            source="nvidia-smi",
        )
    ]
    fake_reg = [
        GPUInfo(
            index=0,
            name="Microsoft Remote Display Adapter",
            vendor="Virtual",
            vram_mb=0,
            vram_gb=0.0,
            is_dedicated=False,
            is_virtual=True,
            source="winreg",
        ),
        GPUInfo(
            index=1,
            name="NVIDIA GeForce RTX 5070",
            vendor="NVIDIA",
            vram_mb=12227,
            vram_gb=11.9,
            driver_version="32.0.16.2147",
            is_dedicated=True,
            is_virtual=False,
            source="winreg",
        ),
        GPUInfo(
            index=2,
            name="Microsoft Basic Display Adapter",
            vendor="Virtual",
            vram_mb=0,
            vram_gb=0.0,
            is_dedicated=False,
            is_virtual=True,
            source="winreg",
        ),
    ]
    with (
        mock.patch("core.system_info._detect_nvidia_gpus", return_value=fake_nvidia),
        mock.patch("core.system_info._detect_windows_registry_gpus", return_value=fake_reg),
        mock.patch("core.system_info._detect_linux_gpus", return_value=[]),
    ):
        gpus = detect_gpus()

    assert len(gpus) == 1
    assert gpus[0].name == "NVIDIA GeForce RTX 5070"
    assert gpus[0].source == "nvidia-smi"
    assert gpus[0].driver_version == "621.47"
    assert gpus[0].cuda_compute == "12.0"
    assert format_gpu_summary(gpus) == "NVIDIA GeForce RTX 5070 (12 GB VRAM)"


def test_detect_gpus_prioritizes_discrete_amd_over_igpu() -> None:
    fake_reg = [
        GPUInfo(
            index=0,
            name="Intel(R) UHD Graphics 770",
            vendor="Intel",
            vram_mb=1024,
            vram_gb=1.0,
            backend="Vulkan / OpenCL",
            is_dedicated=False,
            is_virtual=False,
            source="winreg",
        ),
        GPUInfo(
            index=1,
            name="AMD Radeon RX 7900 XTX",
            vendor="AMD",
            vram_mb=24576,
            vram_gb=24.0,
            backend="ROCm / Vulkan",
            is_dedicated=True,
            is_virtual=False,
            source="winreg",
        ),
    ]
    with (
        mock.patch("core.system_info._detect_nvidia_gpus", return_value=[]),
        mock.patch("core.system_info._detect_windows_registry_gpus", return_value=fake_reg),
        mock.patch("core.system_info._detect_linux_gpus", return_value=[]),
    ):
        gpus = detect_gpus()

    assert len(gpus) == 2
    assert gpus[0].name == "AMD Radeon RX 7900 XTX"
    assert gpus[0].vram_gb == 24.0
    assert format_gpu_summary(gpus) == "AMD Radeon RX 7900 XTX (24 GB VRAM) (+1 GPU)"


def test_parse_reg_vram_64bit_and_binary_and_formatting() -> None:
    # 24 GiB QWORD int (must not overflow 32-bit 4 GiB limit)
    assert _parse_reg_vram_bytes(24 * 1024**3) == 24 * 1024**3
    # 12 GiB little-endian 8-byte REG_BINARY
    raw_12g = (12 * 1024**3).to_bytes(8, byteorder="little")
    assert _parse_reg_vram_bytes(raw_12g) == 12 * 1024**3
    assert format_vram_gb(12227) == "12 GB"
    assert format_vram_gb(16303) == "16 GB"
    assert format_vram_gb(6144) == "6 GB"
    assert format_vram_gb(0) == ""
    assert _shorten_cpu_name("Intel(R) Core(TM) i5-14600KF") == "Intel Core i5-14600KF"
    assert _shorten_cpu_name("AMD Ryzen 9 7950X 16-Core Processor") == "AMD Ryzen 9 7950X"


def test_hardware_profile_tiers() -> None:
    cpu = {"short_name": "Intel Core i5-14600KF", "logical_cores": 18}
    high_gpu = [
        GPUInfo(0, "NVIDIA GeForce RTX 5070", "NVIDIA", 12227, 11.9, is_dedicated=True, is_virtual=False)
    ]
    prof_high = build_hardware_profile(high_gpu, cpu, {"total_gb": 28.0})
    assert prof_high["tier"] == "high"
    assert prof_high["recommended_texture_size"] == 8192
    assert prof_high["recommended_ollama_model"] == "qwen2.5vl:7b"

    low_prof = build_hardware_profile([], cpu, {"total_gb": 8.0})
    assert low_prof["tier"] == "low"
    assert low_prof["recommended_texture_size"] == 4096
    assert "Cloud" in low_prof["recommended_ollama_model"]


def test_live_host_system_info_fields() -> None:
    cpu = detect_cpu()
    mem = detect_memory()
    os_info = detect_os_info()
    assert cpu["name"]
    assert cpu["logical_cores"] >= 1
    assert mem["total_gb"] > 0
    assert os_info["python_version"]

    info = detect_system_info(HARNESS_ROOT, {})
    for key in (
        "gpu",
        "gpu_ok",
        "gpu_count",
        "gpus",
        "primary_gpu",
        "cpu",
        "memory",
        "os",
        "ollama",
        "hardware_profile",
        "metashape_ok",
        "cloudcompare_ok",
        "blender_ok",
    ):
        assert key in info


def test_metashape_configure_gpu_skips_virtual_and_igpu() -> None:
    fake_app = types.SimpleNamespace(
        gpu_mask=0,
        cpu_enable=True,
        enumGPUDevices=lambda: [
            {"name": "Microsoft Basic Render Driver", "vendor": "Microsoft", "mem_size": 0},
            {"name": "Intel(R) UHD Graphics 770", "vendor": "Intel", "mem_size": 1024},
            {"name": "NVIDIA GeForce RTX 5070", "vendor": "NVIDIA", "mem_size": 12227},
        ],
    )
    fake_ms = types.ModuleType("Metashape")
    fake_ms.app = fake_app  # type: ignore[attr-defined]

    script_path = HARNESS_ROOT / "metashape_scripts" / "ms_align_and_rough.py"
    spec = importlib.util.spec_from_file_location("_test_ms_align", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"Metashape": fake_ms}):
        spec.loader.exec_module(mod)
        count = mod.configure_gpu()

    assert count == 1
    assert fake_app.gpu_mask == (1 << 2)
    assert fake_app.cpu_enable is False

    # When only virtual GPUs exist, fall back cleanly to CPU
    fake_app.enumGPUDevices = lambda: [
        {"name": "Microsoft Remote Display Adapter", "vendor": "Microsoft", "mem_size": 0},
    ]
    count_virt = mod.configure_gpu()
    assert count_virt == 0
    assert fake_app.gpu_mask == 0
    assert fake_app.cpu_enable is True
