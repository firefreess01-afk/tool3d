"""
core/gpu_setup.py
=================
Tự động phát hiện card đồ họa rời (Discrete GPU) trên Windows/Linux (NVIDIA, AMD Radeon,
Intel Arc) và tự động cài đặt gói ONNX Runtime + thư viện GPU phù hợp nhất vào `.venv`:
- NVIDIA (RTX/GTX/Quadro/Tesla): ưu tiên `onnxruntime-gpu` + CUDA/cuDNN runtime (tự động
  chọn cu13 hoặc cu12 theo phiên bản ORT), tự fallback sang `onnxruntime-directml` nếu
  driver quá cũ không chạy được CUDA.
- AMD Radeon rời (RX / Radeon Pro / FirePro / VRAM rời >= 3 GB): cài `onnxruntime-directml`
  (DirectX 12 GPU acceleration).
- Intel Arc rời (Arc A/B-series, Arc Pro, Iris Xe MAX): cài `onnxruntime-directml`.
- Máy không có card rời (chỉ có iGPU cơ bản / CPU): giữ bản `onnxruntime` CPU ổn định.

Ngoài ra cung cấp `select_best_discrete_gpu()` và `dml_device_id` chuẩn DXGI để máy có
2 card (iGPU + card rời) luôn chạy đúng trên card rời thay vì chọn nhầm card onboard.
"""

from __future__ import annotations

import ctypes
import os
import re
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


_VENDOR_MAP = {
    0x10DE: "nvidia",
    0x1002: "amd",
    0x1022: "amd",
    0x8086: "intel",
    0x1414: "microsoft",
}

_VIRTUAL_KEYWORDS = (
    "microsoft basic",
    "remote display",
    "virtual",
    "vmware",
    "virtualbox",
    "vbox",
    "parsec",
    "citrix",
    "hyper-v",
    "qxl",
    "rdp",
    "spacedesk",
    "luminoncore",
    "idd sample",
)

_AMD_DISCRETE_KEYWORDS = (
    " rx ",
    "radeon pro",
    "radeon vii",
    "radeon r9",
    "radeon r7",
    "radeon hd 7",
    "radeon hd 8",
    "firepro",
    "instinct",
    " wx ",
    " w5",
    " w6",
    " w7",
)

_INTEL_DISCRETE_KEYWORDS = (
    " arc",
    "iris xe max",
    "data center gpu",
    "flex ",
)


@dataclass
class GPUInfo:
    name: str
    vendor: str            # "nvidia" | "amd" | "intel" | "other" | "microsoft"
    vendor_id: int
    vram_mb: int
    dml_device_id: int     # Chỉ số adapter trong DXGI (dùng cho DmlExecutionProvider)
    is_software: bool
    is_discrete: bool

    @property
    def preferred_backend(self) -> str:
        if not self.is_discrete:
            return "cpu"
        if self.vendor == "nvidia":
            return "cuda"
        if sys.platform == "win32":
            return "directml"
        if self.vendor == "amd":
            return "rocm"
        return "cpu"

    @property
    def short_name(self) -> str:
        s = self.name.strip()
        for prefix in ("NVIDIA GeForce ", "NVIDIA ", "AMD ", "Intel(R) ", "Intel "):
            if s.lower().startswith(prefix.lower()):
                s = s[len(prefix):].strip()
                break
        s = re.sub(r"\(TM\)|\(R\)", "", s, flags=re.IGNORECASE).strip()
        s = re.sub(r"\s+", " ", s)
        return s or self.name


def classify_gpu(
    name: str,
    vendor_id: int = 0,
    vram_mb: int = 0,
    is_software: bool = False,
) -> Tuple[str, bool]:
    """
    Phân loại hãng GPU và xác định có phải card đồ họa rời (Discrete GPU) hay không.
    Trả về (vendor, is_discrete).
    """
    low = f" {name.strip().lower()} "

    vendor = _VENDOR_MAP.get(vendor_id, "")
    if not vendor:
        if "nvidia" in low or "geforce" in low or "quadro" in low or "tesla" in low:
            vendor = "nvidia"
        elif "amd" in low or "radeon" in low or "ati " in low:
            vendor = "amd"
        elif "intel" in low:
            vendor = "intel"
        elif "microsoft" in low:
            vendor = "microsoft"
        else:
            vendor = "other"

    if is_software or vendor == "microsoft" or any(k in low for k in _VIRTUAL_KEYWORDS):
        return vendor, False

    if vendor == "nvidia":
        return vendor, True

    if vendor == "amd":
        # Card AMD rời: có VRAM riêng >= 3 GB hoặc tên dòng card rời (RX / Pro / R9 / ...) kèm >= 1.5 GB
        if vram_mb >= 3072:
            return vendor, True
        if vram_mb >= 1536 and any(k in low for k in _AMD_DISCRETE_KEYWORDS):
            return vendor, True
        return vendor, False

    if vendor == "intel":
        # Card Intel rời: dòng Intel Arc / Iris Xe MAX / Data Center GPU (loại trừ UHD/HD Graphics onboard)
        if any(k in low for k in _INTEL_DISCRETE_KEYWORDS):
            if vram_mb == 0 or vram_mb >= 1536:
                return vendor, True
        if vram_mb >= 2048 and "uhd" not in low and "hd graphics" not in low:
            return vendor, True
        return vendor, False

    # Hãng khác có VRAM riêng >= 2 GB
    return vendor, vram_mb >= 2048


def _enum_dxgi_gpus() -> List[GPUInfo]:
    """Dò toàn bộ GPU phần cứng qua Windows DXGI (đọc chính xác VRAM 64-bit & device_id DirectML)."""
    if sys.platform != "win32":
        return []

    from ctypes import wintypes

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class DXGI_ADAPTER_DESC1(ctypes.Structure):
        _fields_ = [
            ("Description", wintypes.WCHAR * 128),
            ("VendorId", wintypes.UINT),
            ("DeviceId", wintypes.UINT),
            ("SubSysId", wintypes.UINT),
            ("Revision", wintypes.UINT),
            ("DedicatedVideoMemory", ctypes.c_size_t),
            ("DedicatedSystemMemory", ctypes.c_size_t),
            ("SharedSystemMemory", ctypes.c_size_t),
            ("AdapterLuid", LUID),
            ("Flags", wintypes.UINT),
        ]

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    iid_factory1 = GUID(
        0x770AAE78,
        0xF26F,
        0x4DBA,
        (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
    )

    gpus: List[GPUInfo] = []
    factory = ctypes.c_void_p()
    try:
        dxgi = ctypes.WinDLL("dxgi.dll")
        create_fn = dxgi.CreateDXGIFactory1
        create_fn.argtypes = [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
        create_fn.restype = ctypes.c_long
        if create_fn(ctypes.byref(iid_factory1), ctypes.byref(factory)) != 0 or not factory.value:
            return []

        vtable = ctypes.cast(factory, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        enum_adapters1 = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p)
        )(vtable[12])
        release_factory = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtable[2])

        seen_luids = set()
        idx = 0
        try:
            while idx < 32:
                adapter = ctypes.c_void_p()
                hr = enum_adapters1(factory, idx, ctypes.byref(adapter))
                if hr != 0 or not adapter.value:
                    break
                avt = ctypes.cast(adapter, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
                get_desc1 = ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1)
                )(avt[10])
                release_adapter = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(avt[2])

                desc = DXGI_ADAPTER_DESC1()
                if get_desc1(adapter, ctypes.byref(desc)) == 0:
                    luid_key = (desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart, desc.Description)
                    if luid_key not in seen_luids:
                        seen_luids.add(luid_key)
                        vram_mb = int(desc.DedicatedVideoMemory // (1024 * 1024))
                        is_sw = bool(desc.Flags & 2)  # DXGI_ADAPTER_FLAG_SOFTWARE
                        vendor, is_discrete = classify_gpu(
                            desc.Description, desc.VendorId, vram_mb, is_sw
                        )
                        gpus.append(
                            GPUInfo(
                                name=desc.Description.strip(),
                                vendor=vendor,
                                vendor_id=int(desc.VendorId),
                                vram_mb=vram_mb,
                                dml_device_id=idx,
                                is_software=is_sw,
                                is_discrete=is_discrete,
                            )
                        )
                release_adapter(adapter)
                idx += 1
        finally:
            release_factory(factory)
    except Exception:
        return []

    return gpus


def _enum_nvidia_smi_gpus() -> List[GPUInfo]:
    """Bổ sung dò GPU NVIDIA qua nvidia-smi (hỗ trợ cả máy server/TCC không qua DXGI hoặc Linux)."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return []
        out: List[GPUInfo] = []
        for idx, line in enumerate(res.stdout.strip().splitlines()):
            parts = [p.strip() for p in line.split(",")]
            if not parts or not parts[0]:
                continue
            name = parts[0]
            try:
                vram_mb = int(float(parts[1])) if len(parts) > 1 else 0
            except ValueError:
                vram_mb = 0
            out.append(
                GPUInfo(
                    name=name,
                    vendor="nvidia",
                    vendor_id=0x10DE,
                    vram_mb=vram_mb,
                    dml_device_id=idx,
                    is_software=False,
                    is_discrete=True,
                )
            )
        return out
    except Exception:
        return []


def detect_gpus() -> List[GPUInfo]:
    """Trả về danh sách GPU phần cứng phát hiện được trên máy."""
    gpus = _enum_dxgi_gpus()
    smi_gpus = _enum_nvidia_smi_gpus()

    if not gpus:
        return smi_gpus

    # Bổ sung GPU NVIDIA từ nvidia-smi nếu chưa thấy trong DXGI (VD: chế độ TCC / headless)
    has_nvidia = any(g.vendor == "nvidia" for g in gpus)
    if not has_nvidia and smi_gpus:
        gpus.extend(smi_gpus)
    return gpus


def select_best_discrete_gpu(gpus: Optional[List[GPUInfo]] = None) -> Optional[GPUInfo]:
    """
    Chọn card đồ họa rời mạnh nhất để chạy AI:
    - Ưu tiên NVIDIA (CUDA) trước, sau đó đến AMD Radeon / Intel Arc (DirectML),
      xếp theo dung lượng VRAM lớn nhất.
    """
    if gpus is None:
        gpus = detect_gpus()
    discrete = [g for g in gpus if g.is_discrete]
    if not discrete:
        return None

    vendor_rank = {"nvidia": 3, "amd": 2, "intel": 2, "other": 1}
    discrete.sort(
        key=lambda g: (vendor_rank.get(g.vendor, 0), g.vram_mb, -g.dml_device_id),
        reverse=True,
    )
    return discrete[0]


# ══════════════════════════════════════════════════════════════════════════════
# TỰ ĐỘNG CÀI ĐẶT GÓI GPU PHÙ HỢP VỚI CARD RỜI CỦA MÁY (DÙNG BỞI run.bat)
# ══════════════════════════════════════════════════════════════════════════════

def _run_py_check(code: str, python_exe: Optional[str] = None) -> bool:
    exe = python_exe or sys.executable
    try:
        res = subprocess.run(
            [exe, "-c", code],
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def _pip_cmd(args: List[str], python_exe: Optional[str] = None, quiet: bool = False) -> bool:
    exe = python_exe or sys.executable
    cmd = [exe, "-m", "pip"] + args
    try:
        if quiet:
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            res = subprocess.run(cmd, check=False)
        return res.returncode == 0
    except Exception:
        return False


def _is_cuda_working_subprocess(python_exe: Optional[str] = None) -> bool:
    return _run_py_check(
        "import sys; from core.processor import _ensure_cuda_dlls_preloaded; "
        "sys.exit(0 if _ensure_cuda_dlls_preloaded() else 1)",
        python_exe=python_exe,
    )


def _is_directml_working_subprocess(python_exe: Optional[str] = None) -> bool:
    return _run_py_check(
        "import sys, onnxruntime as ort; "
        "sys.exit(0 if 'DmlExecutionProvider' in ort.get_available_providers() else 1)",
        python_exe=python_exe,
    )


def _is_cpu_ort_working_subprocess(python_exe: Optional[str] = None) -> bool:
    return _run_py_check(
        "import sys, onnxruntime as ort; "
        "sys.exit(0 if 'CPUExecutionProvider' in ort.get_available_providers() else 1)",
        python_exe=python_exe,
    )


def _get_ort_cuda_major_subprocess(python_exe: Optional[str] = None) -> int:
    exe = python_exe or sys.executable
    try:
        res = subprocess.run(
            [exe, "-c", "import onnxruntime as ort; print(getattr(ort, 'cuda_version', '13'))"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            major_str = res.stdout.strip().split(".")[0]
            if major_str.isdigit():
                return int(major_str)
    except Exception:
        pass
    return 13


def _compute_hw_fingerprint(gpu: Optional[GPUInfo]) -> str:
    pc = os.environ.get("COMPUTERNAME") or socket.gethostname() or "unknown"
    if gpu is None:
        return f"{pc}|cpu|none|0"
    return f"{pc}|{gpu.vendor}|{gpu.name}|{gpu.vram_mb}"


def _install_directml_stack(python_exe: str) -> bool:
    print("[*] Dang cai dat onnxruntime-directml (DirectX 12 GPU)...")
    _pip_cmd(["uninstall", "-y", "onnxruntime", "onnxruntime-gpu"], python_exe, quiet=True)
    if _pip_cmd(["install", "-U", "onnxruntime-directml"], python_exe):
        if _is_directml_working_subprocess(python_exe):
            return True
    return False


def _install_cuda_stack(python_exe: str) -> bool:
    has_cuda_pkg = _run_py_check(
        "import sys, onnxruntime as ort; "
        "sys.exit(0 if 'CUDAExecutionProvider' in ort.get_available_providers() else 1)",
        python_exe=python_exe,
    )
    if not has_cuda_pkg:
        print("[*] Dang cai dat onnxruntime-gpu cho card NVIDIA...")
        _pip_cmd(["uninstall", "-y", "onnxruntime", "onnxruntime-directml"], python_exe, quiet=True)
        if not _pip_cmd(["install", "-U", "onnxruntime-gpu"], python_exe):
            return False

    if _is_cuda_working_subprocess(python_exe):
        return True

    # Tự động cài bộ thư viện CUDA/cuDNN runtime tương ứng với phiên bản ORT (CUDA 13 hoặc CUDA 12)
    cuda_major = _get_ort_cuda_major_subprocess(python_exe)
    if cuda_major >= 13:
        cuda_pkgs = ["nvidia-cublas", "nvidia-cuda-runtime", "nvidia-cufft", "nvidia-cudnn-cu13"]
    else:
        cuda_pkgs = [
            "nvidia-cublas-cu12",
            "nvidia-cuda-runtime-cu12",
            "nvidia-cufft-cu12",
            "nvidia-cudnn-cu12",
        ]
    print(f"[*] Dang cai dat thu vien CUDA {cuda_major} + cuDNN runtime vao .venv...")
    _pip_cmd(["install"] + cuda_pkgs, python_exe)
    return _is_cuda_working_subprocess(python_exe)


def _ensure_cpu_fallback(python_exe: str):
    if _is_cpu_ort_working_subprocess(python_exe):
        return
    print("[*] Dang khoi phuc onnxruntime ban CPU on dinh...")
    _pip_cmd(["uninstall", "-y", "onnxruntime-gpu", "onnxruntime-directml"], python_exe, quiet=True)
    _pip_cmd(["install", "-U", "onnxruntime"], python_exe)


def ensure_best_gpu_runtime(marker_file: Optional[Path] = None, force: bool = False) -> str:
    """
    Kiểm tra card đồ họa rời trên máy và đảm bảo môi trường Python hiện tại đã cài
    đúng gói tăng tốc GPU (CUDA cho NVIDIA, DirectML cho AMD Radeon / Intel Arc,
    hoặc fallback DirectML/CPU nếu cần).

    Trả về backend đã sẵn sàng: "cuda" | "directml" | "cpu".
    """
    python_exe = sys.executable
    if marker_file is None:
        marker_file = Path(__file__).resolve().parent.parent / ".gpu_checked"

    gpu = select_best_discrete_gpu()
    fingerprint = _compute_hw_fingerprint(gpu)

    # Fast path: nếu máy + card rời không đổi và backend đã lưu vẫn chạy tốt -> bỏ qua pip (~0.1s)
    if not force and marker_file.is_file():
        try:
            saved = marker_file.read_text(encoding="utf-8").strip()
            if saved.startswith(fingerprint + "|"):
                saved_backend = saved.rsplit("|", 1)[-1]
                if saved_backend == "cuda" and _is_cuda_working_subprocess(python_exe):
                    print(f"[OK] GPU san sang: {gpu.name if gpu else 'NVIDIA'} (CUDA)")
                    return "cuda"
                if saved_backend == "directml" and _is_directml_working_subprocess(python_exe):
                    print(f"[OK] GPU san sang: {gpu.name if gpu else 'Discrete GPU'} (DirectML)")
                    return "directml"
                if saved_backend == "cpu" and _is_cpu_ort_working_subprocess(python_exe):
                    return "cpu"
        except Exception:
            pass

    active_backend = "cpu"

    if gpu is None:
        print("[INFO] Khong phat hien card do hoa roi -> su dung CPU da nhan.")
        # Nếu thư mục tool được copy từ máy có GPU sang máy không có GPU, đảm bảo ORT CPU chạy ổn định
        if not _is_cpu_ort_working_subprocess(python_exe):
            _ensure_cpu_fallback(python_exe)
        active_backend = "cpu"
    elif gpu.preferred_backend == "cuda":
        vram_str = f" ({gpu.vram_mb / 1024:.1f} GB VRAM)" if gpu.vram_mb > 0 else ""
        print(f"[*] Phat hien card roi NVIDIA: {gpu.name}{vram_str}")
        if _install_cuda_stack(python_exe):
            print(f"[OK] Da kich hoat tang toc GPU NVIDIA (CUDA): {gpu.name}")
            active_backend = "cuda"
        elif sys.platform == "win32":
            print("[WARN] Khong kich hoat duoc CUDA, thu chuyen sang DirectML (DirectX 12)...")
            if _install_directml_stack(python_exe):
                print(f"[OK] Da kich hoat tang toc GPU (DirectML): {gpu.name}")
                active_backend = "directml"
            else:
                print("[WARN] Khong kich hoat duoc GPU, quay lai CPU on dinh.")
                _ensure_cpu_fallback(python_exe)
                active_backend = "cpu"
        else:
            _ensure_cpu_fallback(python_exe)
            active_backend = "cpu"
    elif gpu.preferred_backend == "directml":
        vram_str = f" ({gpu.vram_mb / 1024:.1f} GB VRAM)" if gpu.vram_mb > 0 else ""
        print(f"[*] Phat hien card roi {gpu.vendor.upper()}: {gpu.name}{vram_str}")
        if _is_directml_working_subprocess(python_exe):
            print(f"[OK] Da kich hoat tang toc GPU (DirectML): {gpu.name}")
            active_backend = "directml"
        elif _install_directml_stack(python_exe):
            print(f"[OK] Da kich hoat tang toc GPU (DirectML): {gpu.name}")
            active_backend = "directml"
        else:
            print("[WARN] Khong cai duoc onnxruntime-directml, quay lai CPU on dinh.")
            _ensure_cpu_fallback(python_exe)
            active_backend = "cpu"
    else:
        _ensure_cpu_fallback(python_exe)
        active_backend = "cpu"

    try:
        marker_file.write_text(f"{fingerprint}|{active_backend}\n", encoding="utf-8")
    except Exception:
        pass

    return active_backend


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    ensure_best_gpu_runtime(force=force_flag)
