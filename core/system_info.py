"""Hardware, GPU, OS, and 3D software auto-detection for `stl-tex-harness`.

Provides accurate, cross-environment system profiling on Windows (including RDP / VM
setups where `Win32_VideoController` may return virtual display adapters first or cap
`AdapterRAM` at 4 GiB due to 32-bit overflow):

  1. GPU detection:
     - Primary: `nvidia-smi` (resolving PATH + standard Windows NVIDIA paths) for exact
       GPU name, real VRAM (MiB/GB), driver version, and CUDA compute capability.
     - Supplement / Non-NVIDIA: Windows Display Class Registry
       (`HardwareInformation.qwMemorySize`, 64-bit exact VRAM for NVIDIA/AMD/Intel Arc)
       with virtual/software adapter filtering (`Microsoft Remote Display Adapter`,
       `Microsoft Basic Display Adapter`, Parsec, VMware, QXL, etc.).
     - Cross-platform fallback for Linux/macOS.
  2. CPU & RAM detection via instant native OS APIs (`winreg`, `GlobalMemoryStatusEx`,
     `/proc/cpuinfo`, `/proc/meminfo`) without requiring extra packages.
  3. 3D tool discovery (`Metashape Pro`, `CloudCompare`, `Blender`, `Ollama`) using
     `config.yaml`, `PATH`, version-sorted program directories, and Windows Registry.
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

VIRTUAL_GPU_KEYWORDS = (
    "microsoft remote display",
    "microsoft basic display",
    "microsoft basic render",
    "microsoft hyper-v",
    "remote display adapter",
    "parsec virtual",
    "virtual desktop monitor",
    "citrix",
    "vmware",
    "virtualbox",
    "qxl",
    "red hat",
    "virtio",
    "rdpdd",
    "mirage driver",
    "indirect display",
    "iddsample",
    "meta virtual",
    "spacedesk",
    "luminoncore",
    "amyuni",
    "llvmpipe",
    "swiftshader",
    "software renderer",
)

INTEGRATED_GPU_KEYWORDS = (
    "intel(r) uhd",
    "intel uhd",
    "intel(r) hd graphics",
    "intel hd graphics",
    "intel(r) iris",
    "intel iris",
    "intel(r) graphics",
    "amd radeon(tm) graphics",
    "amd radeon graphics",
    "radeon vega mobile",
    "microsoft",
)

DISCRETE_GPU_KEYWORDS = (
    "nvidia",
    "geforce",
    "rtx",
    "gtx",
    "quadro",
    "tesla",
    "radeon rx",
    "radeon pro",
    "firepro",
    "instinct",
    "intel arc",
    "intel(r) arc",
)


@dataclass
class GPUInfo:
    index: int
    name: str
    vendor: str
    vram_mb: int
    vram_gb: float
    driver_version: str = ""
    cuda_compute: str = ""
    backend: str = "Unknown"
    is_dedicated: bool = False
    is_virtual: bool = False
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _subprocess_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return kwargs


def _infer_vendor(name: str, provider: str = "") -> str:
    combined = f"{name} {provider}".lower()
    if any(k in combined for k in VIRTUAL_GPU_KEYWORDS):
        return "Virtual"
    if any(k in combined for k in ("nvidia", "geforce", "quadro", "tesla", "rtx", "gtx")):
        return "NVIDIA"
    if any(k in combined for k in ("amd", "radeon", "ati ", "advanced micro devices", "firepro")):
        return "AMD"
    if "intel" in combined:
        return "Intel"
    if "apple" in combined:
        return "Apple"
    return "Unknown"


def _is_virtual_gpu(name: str, provider: str = "") -> bool:
    combined = f"{name} {provider}".lower()
    return any(k in combined for k in VIRTUAL_GPU_KEYWORDS)


def _is_dedicated_gpu(name: str, vendor: str, vram_mb: int) -> bool:
    low = name.lower()
    if _is_virtual_gpu(name):
        return False
    if vendor == "NVIDIA":
        return True
    if any(k in low for k in DISCRETE_GPU_KEYWORDS):
        return True
    if any(k in low for k in INTEGRATED_GPU_KEYWORDS):
        return False
    return vram_mb >= 2048


def _infer_backend(vendor: str, is_virtual: bool) -> str:
    if is_virtual:
        return "Software"
    if vendor == "NVIDIA":
        return "CUDA / Vulkan"
    if vendor == "AMD":
        return "ROCm / Vulkan"
    if vendor == "Intel":
        return "Vulkan / OpenCL"
    if vendor == "Apple":
        return "Metal"
    return "Unknown"


def _normalize_gpu_key(name: str) -> str:
    s = re.sub(r"\(r\)|\(tm\)|adapter|series", "", name.lower())
    return re.sub(r"[^a-z0-9]+", "", s)


def _find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if os.name == "nt":
        candidates = [
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
        ]
        for cand in candidates:
            if cand.is_file():
                return str(cand)
    return None


def _parse_int_safe(raw: str) -> int:
    m = re.search(r"(\d+(?:\.\d+)?)", str(raw or ""))
    if not m:
        return 0
    return int(round(float(m.group(1))))


def _detect_nvidia_gpus() -> list[GPUInfo]:
    smi = _find_nvidia_smi()
    if not smi:
        return []

    queries = [
        ("index,name,memory.total,driver_version,compute_cap", True),
        ("index,name,memory.total,driver_version", False),
    ]
    out = ""
    has_cc = False
    for query, with_cc in queries:
        try:
            out = subprocess.check_output(
                [smi, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=4,
                **_subprocess_kwargs(),
            ).strip()
            if out:
                has_cc = with_cc
                break
        except Exception:
            continue

    if not out:
        return []

    gpus: list[GPUInfo] = []
    for line_idx, line in enumerate(out.splitlines()):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        idx = _parse_int_safe(parts[0]) if parts[0] else line_idx
        name = parts[1]
        vram_mb = _parse_int_safe(parts[2])
        driver = parts[3] if len(parts) >= 4 and "n/a" not in parts[3].lower() else ""
        compute_cap = parts[4] if (has_cc and len(parts) >= 5 and "n/a" not in parts[4].lower()) else ""
        gpus.append(
            GPUInfo(
                index=idx,
                name=name,
                vendor="NVIDIA",
                vram_mb=vram_mb,
                vram_gb=round(vram_mb / 1024.0, 1) if vram_mb > 0 else 0.0,
                driver_version=driver,
                cuda_compute=compute_cap,
                backend="CUDA / Vulkan",
                is_dedicated=True,
                is_virtual=False,
                source="nvidia-smi",
            )
        )
    return gpus


def _parse_reg_vram_bytes(value: Any) -> int:
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, (bytes, bytearray)) and len(value) in (4, 8):
        return int.from_bytes(value, byteorder="little", signed=False)
    return 0


def _detect_windows_registry_gpus() -> list[GPUInfo]:
    if os.name != "nt":
        return []
    try:
        import winreg
    except ImportError:
        return []

    class_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    gpus: list[GPUInfo] = []
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_path)
    except OSError:
        return []

    try:
        i = 0
        while True:
            try:
                sub_name = winreg.EnumKey(root, i)
                i += 1
            except OSError:
                break
            if not sub_name.isdigit():
                continue
            try:
                sub = winreg.OpenKey(root, sub_name)
            except OSError:
                continue
            try:
                try:
                    desc = str(winreg.QueryValueEx(sub, "DriverDesc")[0]).strip()
                except OSError:
                    continue
                if not desc:
                    continue
                try:
                    provider = str(winreg.QueryValueEx(sub, "ProviderName")[0]).strip()
                except OSError:
                    provider = ""
                try:
                    driver_ver = str(winreg.QueryValueEx(sub, "DriverVersion")[0]).strip()
                except OSError:
                    driver_ver = ""

                vram_bytes = 0
                for field in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                    try:
                        raw = winreg.QueryValueEx(sub, field)[0]
                        parsed = _parse_reg_vram_bytes(raw)
                        if parsed > 0:
                            vram_bytes = parsed
                            break
                    except OSError:
                        continue

                vram_mb = int(round(vram_bytes / (1024 * 1024))) if vram_bytes > 0 else 0
                is_virt = _is_virtual_gpu(desc, provider)
                vendor = _infer_vendor(desc, provider)
                is_ded = _is_dedicated_gpu(desc, vendor, vram_mb)
                gpus.append(
                    GPUInfo(
                        index=len(gpus),
                        name=desc,
                        vendor=vendor,
                        vram_mb=vram_mb,
                        vram_gb=round(vram_mb / 1024.0, 1) if vram_mb > 0 else 0.0,
                        driver_version=driver_ver,
                        backend=_infer_backend(vendor, is_virt),
                        is_dedicated=is_ded,
                        is_virtual=is_virt,
                        source="winreg",
                    )
                )
            finally:
                winreg.CloseKey(sub)
    finally:
        winreg.CloseKey(root)
    return gpus


def _detect_linux_gpus() -> list[GPUInfo]:
    if not sys.platform.startswith("linux"):
        return []
    lspci = shutil.which("lspci")
    if not lspci:
        return []
    try:
        out = subprocess.check_output(
            [lspci, "-mm"], text=True, stderr=subprocess.DEVNULL, timeout=3
        )
    except Exception:
        return []

    gpus: list[GPUInfo] = []
    for line in out.splitlines():
        if not any(tag in line for tag in ("VGA compatible controller", "3D controller", "Display controller")):
            continue
        quoted = re.findall(r'"([^"]*)"', line)
        if len(quoted) >= 3:
            vendor_raw, device_raw = quoted[1], quoted[2]
            name = f"{vendor_raw} {device_raw}".strip()
            is_virt = _is_virtual_gpu(name, vendor_raw)
            vendor = _infer_vendor(name, vendor_raw)
            gpus.append(
                GPUInfo(
                    index=len(gpus),
                    name=name,
                    vendor=vendor,
                    vram_mb=0,
                    vram_gb=0.0,
                    backend=_infer_backend(vendor, is_virt),
                    is_dedicated=_is_dedicated_gpu(name, vendor, 0),
                    is_virtual=is_virt,
                    source="lspci",
                )
            )
    return gpus


def detect_gpus(include_virtual: bool = False) -> list[GPUInfo]:
    """Detect physical GPUs, merging `nvidia-smi` with OS display adapters and filtering virtual adapters."""
    nvidia_gpus = _detect_nvidia_gpus()
    os_gpus = _detect_windows_registry_gpus() if os.name == "nt" else _detect_linux_gpus()

    merged: list[GPUInfo] = list(nvidia_gpus)
    seen_keys = {_normalize_gpu_key(g.name) for g in merged}

    for g in os_gpus:
        key = _normalize_gpu_key(g.name)
        if key in seen_keys:
            continue
        # If nvidia-smi already detected NVIDIA GPU(s), avoid duplicating NVIDIA registry entries
        if g.vendor == "NVIDIA" and nvidia_gpus:
            if any(key in nk or nk in key for nk in seen_keys):
                continue
        seen_keys.add(key)
        merged.append(g)

    real_gpus = [g for g in merged if not g.is_virtual]
    selected = merged if (include_virtual or not real_gpus) else real_gpus

    selected.sort(
        key=lambda g: (
            not g.is_virtual,
            g.is_dedicated,
            g.vendor == "NVIDIA",
            g.vram_mb,
            -g.index,
        ),
        reverse=True,
    )
    for new_idx, g in enumerate(selected):
        g.index = new_idx
    return selected


def format_vram_gb(vram_mb: int) -> str:
    if vram_mb <= 0:
        return ""
    gb = vram_mb / 1024.0
    # Snap standard marketed VRAM sizes when usable VRAM is just slightly below (e.g. 12227 MiB -> 12 GB)
    nearest_int = round(gb)
    if nearest_int >= 4 and abs(gb - nearest_int) <= 0.15:
        return f"{nearest_int} GB"
    return f"{gb:.1f} GB"


def format_gpu_summary(gpus: list[GPUInfo]) -> str:
    real = [g for g in gpus if not g.is_virtual]
    if not real:
        return "Không phát hiện GPU rời"
    primary = real[0]
    vram_txt = format_vram_gb(primary.vram_mb)
    label = f"{primary.name} ({vram_txt} VRAM)" if vram_txt else primary.name
    if len(real) > 1:
        label += f" (+{len(real) - 1} GPU)"
    return label


def _shorten_cpu_name(name: str) -> str:
    s = re.sub(r"\(R\)|\(TM\)|\(C\)", "", name, flags=re.IGNORECASE)
    s = re.sub(r"\b\d+(?:th|st|nd|rd)\s+Gen\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(?:CPU|Processor)\b.*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"@.*$", "", s)
    s = re.sub(r"\b\d+-Core\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip(" -")
    return s or name


def _detect_physical_cores(logical_cores: int) -> int:
    try:
        import psutil  # type: ignore

        phys = psutil.cpu_count(logical=False)
        if phys and phys > 0:
            return int(phys)
    except Exception:
        pass

    if os.name == "nt":
        try:
            # SYSTEM_LOGICAL_PROCESSOR_INFORMATION via kernel32
            class _CacheDesc(ctypes.Structure):
                _fields_ = [
                    ("Level", ctypes.c_ubyte),
                    ("Associativity", ctypes.c_ubyte),
                    ("LineSize", ctypes.c_ushort),
                    ("Size", ctypes.c_uint32),
                    ("Type", ctypes.c_int),
                ]

            class _Union(ctypes.Union):
                _fields_ = [
                    ("ProcessorCoreFlags", ctypes.c_ubyte),
                    ("NumaNodeNumber", ctypes.c_uint32),
                    ("Cache", _CacheDesc),
                    ("Reserved", ctypes.c_uint64 * 2),
                ]

            class _SLPI(ctypes.Structure):
                _fields_ = [
                    ("ProcessorMask", ctypes.c_size_t),
                    ("Relationship", ctypes.c_int),
                    ("u", _Union),
                ]

            kernel32 = ctypes.windll.kernel32
            buf_len = ctypes.c_uint32(0)
            kernel32.GetLogicalProcessorInformation(None, ctypes.byref(buf_len))
            if buf_len.value > 0:
                count = buf_len.value // ctypes.sizeof(_SLPI)
                buf = (_SLPI * count)()
                if kernel32.GetLogicalProcessorInformation(buf, ctypes.byref(buf_len)):
                    # Relationship == 0 => RelationProcessorCore
                    phys = sum(1 for item in buf if item.Relationship == 0)
                    if phys > 0:
                        return phys
        except Exception:
            pass
    return logical_cores


def detect_cpu() -> dict[str, Any]:
    name = ""
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as k:
                name = str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            name = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2
            ).strip()
        except Exception:
            pass

    if not name:
        name = platform.processor() or platform.machine() or "Unknown CPU"
    name = re.sub(r"\s+", " ", name).strip()
    logical = os.cpu_count() or 1
    physical = _detect_physical_cores(logical)
    return {
        "name": name,
        "short_name": _shorten_cpu_name(name),
        "physical_cores": physical,
        "logical_cores": logical,
    }


def detect_memory() -> dict[str, Any]:
    total_bytes = 0
    avail_bytes = 0

    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_bytes = int(stat.ullTotalPhys)
                avail_bytes = int(stat.ullAvailPhys)
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
            m_tot = re.search(r"MemTotal:\s+(\d+)\s+kB", meminfo)
            m_avail = re.search(r"MemAvailable:\s+(\d+)\s+kB", meminfo)
            if m_tot:
                total_bytes = int(m_tot.group(1)) * 1024
            if m_avail:
                avail_bytes = int(m_avail.group(1)) * 1024
        except OSError:
            pass

    if total_bytes == 0:
        try:
            import psutil  # type: ignore

            vm = psutil.virtual_memory()
            total_bytes = int(vm.total)
            avail_bytes = int(vm.available)
        except Exception:
            pass

    total_gb = round(total_bytes / (1024**3), 1) if total_bytes > 0 else 0.0
    avail_gb = round(avail_bytes / (1024**3), 1) if avail_bytes > 0 else 0.0
    used_pct = round((1.0 - (avail_bytes / total_bytes)) * 100.0, 1) if total_bytes > 0 else 0.0
    return {
        "total_gb": total_gb,
        "available_gb": avail_gb,
        "used_percent": used_pct,
    }


def detect_os_info() -> dict[str, Any]:
    sys_name = platform.system()
    release = platform.release()
    version = platform.version()
    machine = platform.machine()
    py_ver = platform.python_version()

    if sys_name == "Windows":
        try:
            win_ver = sys.getwindowsversion()
            if win_ver.major == 10 and win_ver.build >= 22000:
                release = "11"
            label = f"Windows {release} ({machine}, build {win_ver.build})"
        except Exception:
            label = f"Windows {release} ({machine})"
    else:
        label = f"{sys_name} {release} ({machine})"

    return {
        "system": sys_name,
        "release": release,
        "version": version,
        "machine": machine,
        "python_version": py_ver,
        "label": label,
    }


def _query_windows_uninstall_entries(keyword_pattern: str) -> list[dict[str, str]]:
    if os.name != "nt":
        return []
    try:
        import winreg
    except ImportError:
        return []

    rx = re.compile(keyword_pattern, re.IGNORECASE)
    roots = [
        (winreg.HKEY_LOCAL_MACHINE, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
    ]
    results: list[dict[str, str]] = []
    for hive, path in roots:
        try:
            root = winreg.OpenKey(hive, path)
        except OSError:
            continue
        try:
            idx = 0
            while True:
                try:
                    sub_name = winreg.EnumKey(root, idx)
                    idx += 1
                except OSError:
                    break
                try:
                    sub = winreg.OpenKey(root, sub_name)
                except OSError:
                    continue
                try:
                    try:
                        disp = str(winreg.QueryValueEx(sub, "DisplayName")[0]).strip()
                    except OSError:
                        continue
                    if not rx.search(disp):
                        continue
                    try:
                        ver = str(winreg.QueryValueEx(sub, "DisplayVersion")[0]).strip()
                    except OSError:
                        ver = ""
                    try:
                        loc = str(winreg.QueryValueEx(sub, "InstallLocation")[0]).strip()
                    except OSError:
                        loc = ""
                    results.append({"name": disp, "version": ver, "location": loc})
                finally:
                    winreg.CloseKey(sub)
        finally:
            winreg.CloseKey(root)
    return results


def _version_sort_key(text: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", text)]
    return tuple(nums) if nums else (0,)


def find_metashape_info(config: dict[str, Any] | None = None) -> tuple[Path | None, str]:
    """Auto-detect Agisoft Metashape executable & version from config, PATH, common folders, and registry."""
    cfg_exe = (config or {}).get("metashape", {}).get("executable", "")
    reg_entries = _query_windows_uninstall_entries(r"metashape|agisoft")
    reg_version = reg_entries[0]["version"] if reg_entries else ""

    if cfg_exe:
        p = Path(cfg_exe)
        if p.is_file():
            return p, reg_version

    which_ms = shutil.which("metashape") or shutil.which("metashape.exe")
    if which_ms:
        return Path(which_ms), reg_version

    candidates: list[Path] = [
        Path(r"C:\Program Files\Agisoft\Metashape Pro\metashape.exe"),
        Path(r"C:\Program Files\Agisoft\Metashape\metashape.exe"),
        Path(r"C:\Program Files (x86)\Agisoft\Metashape Pro\metashape.exe"),
    ]
    agisoft_dir = Path(r"C:\Program Files\Agisoft")
    if agisoft_dir.is_dir():
        for exe in sorted(agisoft_dir.glob("*/metashape.exe"), reverse=True):
            if exe not in candidates:
                candidates.append(exe)

    for entry in reg_entries:
        loc = entry.get("location", "")
        if loc:
            exe = Path(loc) / "metashape.exe"
            if exe.is_file():
                return exe, entry.get("version", "")

    for cand in candidates:
        if cand.is_file():
            return cand, reg_version

    return None, reg_version


def find_realityscan_info(config: dict[str, Any] | None = None) -> tuple[Path | None, str]:
    """Auto-detect Epic Games RealityScan 2.x / RealityCapture executable & version."""
    cfg_exe = (config or {}).get("realityscan", {}).get("executable", "")
    reg_entries = _query_windows_uninstall_entries(r"reality\s*scan|reality\s*capture|capturing\s*reality")
    reg_version = reg_entries[0]["version"] if reg_entries else ""

    def _infer_ver(exe_path: Path) -> str:
        m = re.search(r"Reality(?:Scan|Capture)[_\s-]*([0-9]+(?:\.[0-9]+)*)", str(exe_path), re.IGNORECASE)
        if m:
            if reg_version and reg_version.startswith(m.group(1)):
                return reg_version
            return m.group(1)
        return reg_version

    if cfg_exe:
        p = Path(cfg_exe)
        if p.is_file():
            return p, _infer_ver(p)

    which_rs = (
        shutil.which("RealityScan")
        or shutil.which("RealityScan.exe")
        or shutil.which("RealityCapture")
        or shutil.which("RealityCapture.exe")
    )
    if which_rs:
        p = Path(which_rs)
        return p, _infer_ver(p)

    # Dynamic scan of C:\Program Files\Epic Games\RealityScan*\RealityScan.exe sorted newest first
    epic_root = Path(r"C:\Program Files\Epic Games")
    if epic_root.is_dir():
        found = [p for p in epic_root.glob("RealityScan*/RealityScan.exe") if p.is_file()]
        if found:
            found.sort(key=lambda p: _version_sort_key(p.parent.name), reverse=True)
            best = found[0]
            return best, _infer_ver(best)

    candidates: list[Path] = [
        Path(r"C:\Program Files\Epic Games\RealityScan\RealityScan.exe"),
        Path(r"C:\Program Files\Capturing Reality\RealityCapture\RealityCapture.exe"),
    ]
    for entry in sorted(reg_entries, key=lambda e: _version_sort_key(e.get("version", "")), reverse=True):
        loc = entry.get("location", "")
        if loc:
            for name in ("RealityScan.exe", "RealityCapture.exe"):
                exe = Path(loc) / name
                if exe.is_file():
                    return exe, entry.get("version", "") or _infer_ver(exe)

    for cand in candidates:
        if cand.is_file():
            return cand, _infer_ver(cand)

    return None, reg_version


def resolve_photogrammetry_engine(config: dict[str, Any] | None = None) -> tuple[str, Path]:
    """Resolve active photogrammetry engine ('metashape' or 'realityscan') and its executable path.

    Selection order:
      - Explicit `photogrammetry.engine`: `"realityscan"` or `"metashape"`.
      - `"auto"`: prefers RealityScan if installed and Metashape is absent; if both are installed,
        prefers RealityScan when `realityscan.prefer_in_auto` is true, else Metashape (preserving
        backward compatibility while allowing instant switch to RealityScan).
    """
    cfg = config or {}
    pref = str(cfg.get("photogrammetry", {}).get("engine", "auto")).strip().lower()
    if pref in {"rs", "reality_scan", "realitycapture", "rc"}:
        pref = "realityscan"
    elif pref in {"ms", "agisoft"}:
        pref = "metashape"

    ms_path, _ = find_metashape_info(cfg)
    rs_path, _ = find_realityscan_info(cfg)

    if pref == "realityscan":
        if rs_path is None:
            raise FileNotFoundError(
                "RealityScan executable not found. Install RealityScan 2.x or set `realityscan.executable` in config.yaml."
            )
        return "realityscan", rs_path

    if pref == "metashape":
        if ms_path is None:
            raise FileNotFoundError(
                "Metashape executable not found. Update `metashape.executable` in config.yaml or switch engine to `realityscan`."
            )
        return "metashape", ms_path

    # auto mode: prefer RealityScan when configured or when Metashape is not installed
    if rs_path is not None and (ms_path is None or bool(cfg.get("realityscan", {}).get("prefer_in_auto", False))):
        return "realityscan", rs_path
    if ms_path is not None:
        return "metashape", ms_path
    if rs_path is not None:
        return "realityscan", rs_path

    raise FileNotFoundError(
        "No supported photogrammetry engine found (neither Agisoft Metashape nor Epic Games RealityScan)."
    )


def find_cloudcompare_info(config: dict[str, Any] | None = None) -> tuple[Path | None, str]:
    """Auto-detect CloudCompare executable & version."""
    cfg_exe = (config or {}).get("cloudcompare", {}).get("executable", "")
    reg_entries = _query_windows_uninstall_entries(r"cloudcompare")
    reg_version = reg_entries[0]["version"] if reg_entries else ""

    if cfg_exe:
        p = Path(cfg_exe)
        if p.is_file():
            return p, reg_version

    which_cc = shutil.which("CloudCompare") or shutil.which("CloudCompare.exe")
    if which_cc:
        return Path(which_cc), reg_version

    for entry in reg_entries:
        loc = entry.get("location", "")
        if loc:
            exe = Path(loc) / "CloudCompare.exe"
            if exe.is_file():
                return exe, entry.get("version", "")

    for cand in (
        Path(r"C:\Program Files\CloudCompare\CloudCompare.exe"),
        Path(r"C:\Program Files (x86)\CloudCompare\CloudCompare.exe"),
        Path(r"C:\Program Files\CloudCompareStereo\CloudCompare.exe"),
    ):
        if cand.is_file():
            return cand, reg_version

    return None, reg_version


def find_blender_info(config: dict[str, Any] | None = None) -> tuple[Path | None, str]:
    """Auto-detect newest Blender executable & version dynamically."""
    cfg_exe = (config or {}).get("blender", {}).get("executable", "")
    reg_entries = _query_windows_uninstall_entries(r"^blender\b")
    reg_version = reg_entries[0]["version"] if reg_entries else ""

    def _infer_ver(exe_path: Path) -> str:
        m = re.search(r"Blender\s+([0-9]+(?:\.[0-9]+)*)", str(exe_path), re.IGNORECASE)
        if m:
            if reg_version and reg_version.startswith(m.group(1)):
                return reg_version
            return m.group(1)
        return reg_version

    if cfg_exe:
        p = Path(cfg_exe)
        if p.is_file():
            return p, _infer_ver(p)

    which_b = shutil.which("blender") or shutil.which("blender.exe")
    if which_b:
        p = Path(which_b)
        return p, _infer_ver(p)

    # Dynamic scan of C:\Program Files\Blender Foundation\Blender *\blender.exe sorted newest first
    bf_root = Path(r"C:\Program Files\Blender Foundation")
    if bf_root.is_dir():
        found = [p for p in bf_root.glob("Blender */blender.exe") if p.is_file()]
        if found:
            found.sort(key=lambda p: _version_sort_key(p.parent.name), reverse=True)
            best = found[0]
            return best, _infer_ver(best)

    for entry in sorted(reg_entries, key=lambda e: _version_sort_key(e.get("version", "")), reverse=True):
        loc = entry.get("location", "")
        if loc:
            exe = Path(loc) / "blender.exe"
            if exe.is_file():
                return exe, entry.get("version", "")

    return None, ""


def detect_ollama(url: str = "http://127.0.0.1:11434") -> dict[str, Any]:
    """Check whether Ollama CLI is installed and whether the local server port is listening."""
    exe = shutil.which("ollama") or shutil.which("ollama.exe") or ""
    if not exe and os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        candidates = [
            Path(local_app) / "Programs" / "Ollama" / "ollama.exe" if local_app else None,
            Path(r"C:\Program Files\Ollama\ollama.exe"),
        ]
        for cand in candidates:
            if cand and cand.is_file():
                exe = str(cand)
                break

    running = False
    try:
        parsed = urlparse(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 11434)
        with socket.create_connection((host, port), timeout=0.25):
            running = True
    except OSError:
        running = False

    return {
        "installed": bool(exe) or running,
        "running": running,
        "path": exe,
        "url": url,
    }


def build_hardware_profile(
    gpus: list[GPUInfo],
    cpu: dict[str, Any],
    memory: dict[str, Any],
) -> dict[str, Any]:
    """Compute hardware tier and recommended pipeline / VLM settings from detected specs."""
    real_gpus = [g for g in gpus if not g.is_virtual]
    primary = real_gpus[0] if real_gpus else None
    vram_gb = (primary.vram_mb / 1024.0) if (primary and primary.vram_mb > 0) else 0.0
    ram_gb = float(memory.get("total_gb", 0.0))

    if primary and primary.is_dedicated and vram_gb >= 11.0:
        tier = "high"
    elif primary and primary.is_dedicated and vram_gb >= 5.5:
        tier = "medium"
    else:
        tier = "low"

    rec_tex = 8192 if (vram_gb >= 7.5 and ram_gb >= 16.0) else 4096
    rec_web_tex = 4096 if vram_gb >= 5.5 else 2048
    if vram_gb >= 7.5:
        rec_ollama = "qwen2.5vl:7b"
    elif vram_gb >= 3.5:
        rec_ollama = "qwen2.5vl:3b"
    else:
        rec_ollama = "gemini-2.5-flash (Cloud)"

    return {
        "tier": tier,
        "recommended_texture_size": rec_tex,
        "recommended_web_texture_size": rec_web_tex,
        "ollama_vision_ready": bool(vram_gb >= 5.5 or ram_gb >= 16.0),
        "recommended_ollama_model": rec_ollama,
        "summary": (
            f"{cpu.get('short_name', 'CPU')} ({cpu.get('logical_cores', 1)}T) · "
            f"{ram_gb:.0f} GB RAM · {format_gpu_summary(gpus)}"
        ),
    }


def detect_system_info(
    harness_root: Path,
    config: dict[str, Any] | None = None,
    ollama_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Collect complete hardware, GPU, OS, and 3D software status for the Control Panel & CLI."""
    cfg = config or {}
    ms_path, ms_ver = find_metashape_info(cfg)
    rs_path, rs_ver = find_realityscan_info(cfg)
    cc_path, cc_ver = find_cloudcompare_info(cfg)
    bl_path, bl_ver = find_blender_info(cfg)

    gpus = detect_gpus(include_virtual=False)
    primary_gpu = gpus[0] if gpus else None
    cpu = detect_cpu()
    memory = detect_memory()
    os_info = detect_os_info()
    ollama = detect_ollama(ollama_url)
    profile = build_hardware_profile(gpus, cpu, memory)

    default_ms_cfg = str(
        cfg.get("metashape", {}).get("executable", r"C:\Program Files\Agisoft\Metashape Pro\metashape.exe")
    )
    default_rs_cfg = str(
        cfg.get("realityscan", {}).get("executable", r"C:\Program Files\Epic Games\RealityScan_2.2\RealityScan.exe")
    )
    default_cc_cfg = str(
        cfg.get("cloudcompare", {}).get("executable", r"C:\Program Files\CloudCompare\CloudCompare.exe")
    )
    configured_engine = str(cfg.get("photogrammetry", {}).get("engine", "auto")).strip().lower()

    return {
        "harness_root": str(harness_root),
        "default_testdata": str(harness_root / "testdata"),
        "photogrammetry_engine": configured_engine,
        "metashape_ok": ms_path is not None,
        "metashape_path": str(ms_path) if ms_path else default_ms_cfg,
        "metashape_version": ms_ver,
        "realityscan_ok": rs_path is not None,
        "realityscan_path": str(rs_path) if rs_path else default_rs_cfg,
        "realityscan_version": rs_ver,
        "cloudcompare_ok": cc_path is not None,
        "cloudcompare_path": str(cc_path) if cc_path else default_cc_cfg,
        "cloudcompare_version": cc_ver,
        "blender_ok": bl_path is not None,
        "blender_path": str(bl_path) if bl_path else "",
        "blender_version": bl_ver,
        "gpu": format_gpu_summary(gpus),
        "gpu_ok": bool(primary_gpu and not primary_gpu.is_virtual),
        "gpu_count": len(gpus),
        "primary_gpu": primary_gpu.to_dict() if primary_gpu else None,
        "gpus": [g.to_dict() for g in gpus],
        "cpu": cpu,
        "memory": memory,
        "os": os_info,
        "ollama": ollama,
        "hardware_profile": profile,
    }
