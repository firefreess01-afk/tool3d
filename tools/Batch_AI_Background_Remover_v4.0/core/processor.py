"""
core/processor.py
=================
BatchProcessor v4.0 — High-Performance Multi-Folder & Lossless Quality Edition:
- Hỗ trợ 2 chế độ chạy:
  1. Multi-Folder Batch ('multi_folder'): Mở 1 thư mục gốc chứa nhiều thư mục sản phẩm
     khác nhau; tự động dò thư mục ảnh bên trong từng thư mục sản phẩm, chạy liên tục
     từng bộ theo thứ tự tên tự nhiên, tách nền + tạo mask đen trắng chuẩn Agisoft
     ('{filename}_mask.png') + ghi file tóm tắt kết quả ngay bên trong mỗi thư mục đó.
  2. Single Folder ('single_folder'): Chế độ truyền thống (Input -> Output).
- Tối ưu tối đa cho máy cấu hình cao (GPU CUDA/DirectML hoặc CPU nhiều nhân + RAM lớn):
  - Tự động kích hoạt GPU (CUDA / DirectML / ROCm / OpenVINO) nếu có, hoặc đa phiên
    ONNX song song trên CPU với toàn bộ tối ưu đồ thị & Memory Arena.
  - Pipeline bất đồng bộ 3 tầng: Đọc/Giải mã ảnh song song -> AI Inference -> Hậu xử lý
    Full-Res Fast Guided Filter (OpenCV SIMD) & Lưu PNG Lossless song song.
  - Tái sử dụng AI session xuyên suốt tất cả thư mục, không nạp lại model.
- Bảo toàn 100% chất lượng ảnh gốc:
  - Không hạ độ phân giải mặc định, mở RAW full-size (AHD demosaic).
  - Giữ nguyên EXIF, ICC Color Profile và DPI gốc.
  - Full-Resolution Fast Guided Filter bám chính xác từng pixel viền trên ảnh gốc.
  - Pixel vùng vật thể (foreground) giữ nguyên 100% nguyên bản, lưu PNG lossless
    (atomic write qua file tạm để tránh lỗi file khi dừng đột ngột).
"""

import ctypes
import gc
import os
import queue
import re
import shutil
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from core.gpu_setup import select_best_discrete_gpu

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore
    _HAS_CV2 = False

try:
    import psutil as _psutil
    _HAS_PSUTIL = True
except ImportError:
    _psutil = None  # type: ignore
    _HAS_PSUTIL = False

Image.MAX_IMAGE_PIXELS = None

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tiff", ".tif", ".bmp"}

RAW_EXTENSIONS = {
    ".arw", ".cr2", ".cr3", ".nef", ".nrw", ".orf",
    ".rw2", ".raf", ".dng", ".pef", ".srw", ".x3f",
}

ALL_SUPPORTED_EXTENSIONS = SUPPORTED_EXTENSIONS | RAW_EXTENSIONS

# Các tên thư mục kết quả / thư mục dự án Agisoft được tự động bỏ qua khi quét ảnh gốc
DEFAULT_IGNORED_OUTPUT_DIRS = {
    "tach_nen",
    "tach-nen",
    "tach nen",
    "mask",
    "masks",
    "tach_mask",
    "tach-mask",
    "tach mask",
    "masks_den_trang",
    "agisoft_masks",
    "ket_qua",
    "output",
    "results",
    "export",
    "exports",
    "project",
    "projects",
    "__pycache__",
}

# Các tên thư mục chứa ảnh gốc phổ biến bên trong mỗi thư mục sản phẩm
# (dùng để nhận diện đúng cấp sản phẩm khi quét đa cấp như input/12-11/2381D-1186/jpg/mat-duoi)
KNOWN_SOURCE_IMAGE_DIRS = {
    "jpg",
    "jpeg",
    "jpegs",
    "png",
    "pngs",
    "raw",
    "raws",
    "dng",
    "arw",
    "cr2",
    "cr3",
    "nef",
    "images",
    "image",
    "img",
    "imgs",
    "photos",
    "photo",
    "pics",
    "pic",
    "pictures",
    "anh",
    "anh_goc",
    "anh-goc",
    "anhgoc",
    "hinh",
    "hinh_goc",
    "originals",
    "original",
    "source",
    "sources",
    "src",
    "input_images",
}

MODEL_MAP = {
    "birefnet-general  (Chất lượng cao nhất – Viền & Chi tiết siêu nét, Khuyên dùng)": "birefnet-general",
    "birefnet-hrsod  (Độ phân giải cao – Sản phẩm phức tạp & Photogrammetry 3D)": "birefnet-hrsod",
    "birefnet-massive  (Dataset lớn nhất – Đa vật thể chuẩn xác)": "birefnet-massive",
    "bria-rmbg  (BRIA RMBG 2.0 – Tách nền Studio siêu sạch)": "bria-rmbg",
    "birefnet-general-lite  (Nhanh hơn ~2x – Chi tiết vẫn rất cao)": "birefnet-general-lite",
    "isnet-general-use  (Siêu nhanh – Túi xách & Sản phẩm)": "isnet-general-use",
    "u2net  (Nhanh nhất – Vật thể khối đơn giản)": "u2net",
}

MODEL_DISPLAY_NAMES = list(MODEL_MAP.keys())

OUTPUT_MODE_MAP = {
    "Xuất cả hai (Ảnh tách nền + Mask Đen Trắng)": "both",
    "Ảnh tách nền (PNG Trong suốt)": "rgba",
    "Ảnh Đen Trắng (Trắng = Vật, Đen = Nền)": "mask_bw",
}

OUTPUT_MODE_DISPLAY_NAMES = list(OUTPUT_MODE_MAP.keys())

# Độ phân giải proxy tối ưu cho đầu vào mạng AI (các model BiRefNet/BRIA/ISNet dùng 1024x1024).
# Giữ cạnh ngắn >= 1024 (tối đa cạnh dài 1600) giúp mạng AI không bị upscale mờ trục ngắn,
# sau đó Fast Guided Filter chạy ở 100% ĐỘ PHÂN GIẢI GỐC để bám sắc nét từng pixel ảnh gốc.
_AI_PROXY_LONG_EDGE = 1600
_GUIDED_WORK_LONG_EDGE = 1536


@dataclass
class ProjectTask:
    """Đại diện cho 1 thư mục sản phẩm/bộ ảnh cần xử lý trong chế độ Multi-Folder."""
    name: str
    project_dir: Path
    source_base_dir: Path
    image_subdirs: List[str]
    images: List[Path]
    rgba_dir: Path
    mask_dir: Path
    report_file: Path


@dataclass
class _ImageJob:
    """Một đơn vị công việc ảnh xuyên suốt pipeline 3 tầng."""
    global_idx: int
    project_idx: int
    project_name: str
    project_total: int
    img_path: Path
    relative_path: Path
    rgba_out_file: Optional[Path]
    mask_out_file: Optional[Path]
    project_dir: Path


@dataclass
class _LoadedImage:
    """Ảnh đã đọc & giải mã xong trong RAM, sẵn sàng cho tầng AI Inference."""
    job: _ImageJob
    img_rgb: np.ndarray          # Full-res RGB uint8 (H, W, 3) — đã xoay thẳng đứng cho AI
    proxy_pil: Image.Image       # Proxy RGB cho mạng AI (tối ưu tốc độ inference)
    exif_bytes: Optional[bytes]
    icc_profile: Optional[bytes]
    dpi: Optional[Tuple[float, float]]
    orig_size: Tuple[int, int]   # (W, H) ở tư thế đứng thẳng
    file_mb: float
    load_elapsed: float
    exif_orientation: int = 1    # Mã EXIF Orientation gốc (1..8) để xoay ngược mask về đúng lưới pixel cảm biến gốc cho Agisoft
    error: Optional[Exception] = None


@dataclass
class _HardwareInfo:
    cpu_cores: int
    ram_gb: float
    available_providers: List[str]
    best_provider: str
    is_gpu: bool
    has_cv2: bool
    recommended_ai_workers: int
    recommended_io_workers: int
    gpu_name: str = ""
    gpu_vram_mb: int = 0
    dml_device_id: int = 0


# ══════════════════════════════════════════════════════════════════════════════
# TIỆN ÍCH HỆ THỐNG & PHẦN CỨNG
# ══════════════════════════════════════════════════════════════════════════════

def _natural_sort_key(text: str):
    """Sắp xếp tự nhiên: SanPham_2 đứng trước SanPham_10."""
    return [
        int(tok) if tok.isdigit() else tok.lower()
        for tok in re.split(r"(\d+)", str(text))
    ]


_CUDA_DLLS_LOCK = threading.Lock()
_CUDA_DLLS_PRELOADED = False
_CUDA_PROVIDER_USABLE: Optional[bool] = None


def _ensure_cuda_dlls_preloaded() -> bool:
    """
    Nạp trước các DLL CUDA / cuDNN từ .venv (nvidia-cublas, nvidia-cuda-runtime,
    nvidia-cufft, nvidia-cudnn-cu13/12) và kiểm tra xem onnxruntime_providers_cuda
    có thực sự hoạt động hay không (tránh trường hợp fallback âm thầm về CPU).
    """
    global _CUDA_DLLS_PRELOADED, _CUDA_PROVIDER_USABLE
    with _CUDA_DLLS_LOCK:
        if _CUDA_DLLS_PRELOADED and _CUDA_PROVIDER_USABLE is not None:
            return _CUDA_PROVIDER_USABLE

        try:
            import onnxruntime as ort
        except Exception:
            _CUDA_DLLS_PRELOADED = True
            _CUDA_PROVIDER_USABLE = False
            return False

        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" not in avail:
            _CUDA_DLLS_PRELOADED = True
            _CUDA_PROVIDER_USABLE = False
            return False

        # Đăng ký các thư mục DLL NVIDIA trong site-packages (Windows)
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            site_dir = Path(ort.__file__).resolve().parent.parent
            candidate_dirs = [
                site_dir / "nvidia" / "cu13" / "bin" / "x86_64",
                site_dir / "nvidia" / "cu13" / "bin",
                site_dir / "nvidia" / "cudnn" / "bin",
                site_dir / "nvidia" / "cublas" / "bin",
                site_dir / "nvidia" / "cuda_runtime" / "bin",
                site_dir / "nvidia" / "cufft" / "bin",
                site_dir / "nvidia" / "cuda_nvrtc" / "bin",
            ]
            for d in candidate_dirs:
                if d.is_dir():
                    try:
                        os.add_dll_directory(str(d))
                    except Exception:
                        pass

        # Gọi ort.preload_dlls() nếu onnxruntime hỗ trợ (bắt buộc từ ORT 1.21+ khi dùng pip nvidia-*)
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except Exception:
                pass

        # Kiểm tra thực tế DLL CUDA provider có load được không (không báo giả GPU)
        usable = True
        if sys.platform == "win32":
            cuda_dll = Path(ort.__file__).resolve().parent / "capi" / "onnxruntime_providers_cuda.dll"
            if cuda_dll.is_file():
                try:
                    ctypes.CDLL(str(cuda_dll))
                    usable = True
                except OSError:
                    usable = False

        _CUDA_DLLS_PRELOADED = True
        _CUDA_PROVIDER_USABLE = usable
        return usable


def detect_hardware() -> _HardwareInfo:
    """Tự động nhận diện CPU, RAM, GPU ONNX Runtime & đề xuất số luồng tối ưu."""
    cpu_cores = os.cpu_count() or 4
    ram_gb = 8.0
    if _HAS_PSUTIL and _psutil is not None:
        try:
            ram_gb = _psutil.virtual_memory().total / (1024 ** 3)
        except Exception:
            pass

    providers: List[str] = ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort
        providers = list(ort.get_available_providers())
    except Exception:
        pass

    cuda_ready = _ensure_cuda_dlls_preloaded() if "CUDAExecutionProvider" in providers else False
    best_gpu = select_best_discrete_gpu()

    gpu_priority = [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "ROCMExecutionProvider",
        "OpenVINOExecutionProvider",
    ]
    best_provider = "CPUExecutionProvider"
    is_gpu = False
    for p in gpu_priority:
        if p == "CUDAExecutionProvider" and not cuda_ready:
            continue
        if p == "DmlExecutionProvider" and best_gpu is None:
            continue
        if p in providers:
            best_provider = p
            is_gpu = True
            break

    # Đề xuất số luồng tối ưu cho tốc độ tối đa trên máy cấu hình cao
    if is_gpu:
        rec_ai = 1
        rec_io = min(10, max(4, cpu_cores // 2))
    else:
        if cpu_cores >= 24 and ram_gb >= 24:
            rec_ai = 4
            rec_io = min(12, max(6, cpu_cores // 3))
        elif cpu_cores >= 16 and ram_gb >= 16:
            rec_ai = 3
            rec_io = min(8, max(4, cpu_cores // 3))
        elif cpu_cores >= 10 and ram_gb >= 12:
            rec_ai = 2
            rec_io = min(6, max(4, cpu_cores // 2))
        else:
            rec_ai = 1
            rec_io = max(2, min(4, cpu_cores // 2))

    return _HardwareInfo(
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        available_providers=providers,
        best_provider=best_provider,
        is_gpu=is_gpu,
        has_cv2=_HAS_CV2,
        recommended_ai_workers=rec_ai,
        recommended_io_workers=rec_io,
        gpu_name=best_gpu.short_name if best_gpu else "",
        gpu_vram_mb=best_gpu.vram_mb if best_gpu else 0,
        dml_device_id=best_gpu.dml_device_id if best_gpu else 0,
    )


def _resolve_output_mode(mode_input: str) -> str:
    """Phân tích chuỗi chế độ đầu ra từ giao diện một cách an toàn tuyệt đối."""
    if not mode_input:
        return "both"
    if mode_input in ("rgba", "mask_bw", "both"):
        return mode_input
    if mode_input in OUTPUT_MODE_MAP:
        return OUTPUT_MODE_MAP[mode_input]

    s = str(mode_input).strip().lower()
    if "cả hai" in s or "both" in s:
        return "both"
    if "đen trắng" in s or "trắng = vật" in s or "mask" in s:
        return "mask_bw"
    return "rgba"


def _trim_memory(force_os_trim: bool = False):
    """Giải phóng RAM thủ công (chỉ dùng khi người dùng bấm nút hoặc kết thúc toàn bộ batch)."""
    gc.collect()
    if force_os_trim and sys.platform == "win32":
        try:
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.psapi.EmptyWorkingSet(handle)
        except Exception:
            pass


def _create_high_perf_session(
    model_name: str,
    prefer_gpu: bool = True,
    intra_threads: Optional[int] = None,
    dml_device_id: Optional[int] = None,
) -> Tuple[object, str]:
    """
    Khởi tạo ONNX Session hiệu năng cao tối đa:
    - Bật toàn bộ tối ưu đồ thị (ORT_ENABLE_ALL) + CPU Memory Arena + Mem Pattern.
    - Ưu tiên GPU rời: CUDA (NVIDIA) hoặc DirectML với đúng device_id của card rời
      (AMD Radeon / Intel Arc / NVIDIA fallback), ROCm, OpenVINO.
    - Trả về (session, active_provider_name).
    """
    import onnxruntime as ort
    from rembg import new_session

    cpu_cores = os.cpu_count() or 4
    avail = set(ort.get_available_providers())
    cuda_ready = _ensure_cuda_dlls_preloaded() if (prefer_gpu and "CUDAExecutionProvider" in avail) else False
    best_gpu = select_best_discrete_gpu() if prefer_gpu else None

    providers: List = []
    if prefer_gpu:
        if cuda_ready:
            providers.append((
                "CUDAExecutionProvider",
                {
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "do_copy_in_default_stream": True,
                },
            ))
        if "DmlExecutionProvider" in avail and (dml_device_id is not None or best_gpu is not None):
            target_dml_id = dml_device_id if dml_device_id is not None else best_gpu.dml_device_id
            providers.append(("DmlExecutionProvider", {"device_id": int(target_dml_id)}))
        if "ROCMExecutionProvider" in avail:
            providers.append("ROCMExecutionProvider")
        if "OpenVINOExecutionProvider" in avail:
            providers.append("OpenVINOExecutionProvider")
    providers.append("CPUExecutionProvider")

    sess_opts = ort.SessionOptions()
    sess_opts.enable_cpu_mem_arena = True
    sess_opts.enable_mem_pattern = True
    sess_opts.enable_mem_reuse = True
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    if intra_threads is not None and intra_threads > 0:
        sess_opts.intra_op_num_threads = intra_threads
    else:
        sess_opts.intra_op_num_threads = cpu_cores
    sess_opts.inter_op_num_threads = 1

    # DirectML yêu cầu tắt mem_pattern khi chạy DmlExecutionProvider
    if prefer_gpu and "DmlExecutionProvider" in avail and not cuda_ready:
        sess_opts.enable_mem_pattern = False

    orig_inference_session = ort.InferenceSession

    def _patched_inference_session(model_path, *args, **kwargs):
        kwargs["sess_options"] = sess_opts
        kwargs["providers"] = providers
        try:
            return orig_inference_session(model_path, *args, **kwargs)
        except Exception:
            # Nếu provider options (VD CUDA dict) không tương thích, thử lại với tên provider thuần
            simple_providers = [
                p[0] if isinstance(p, tuple) else p for p in providers
            ]
            kwargs["providers"] = simple_providers
            try:
                return orig_inference_session(model_path, *args, **kwargs)
            except Exception:
                kwargs["providers"] = ["CPUExecutionProvider"]
                return orig_inference_session(model_path, *args, **kwargs)

    try:
        ort.InferenceSession = _patched_inference_session
        session = new_session(model_name)
    finally:
        ort.InferenceSession = orig_inference_session

    active_provider = "CPUExecutionProvider"
    try:
        inner = getattr(session, "inner_session", None)
        if inner is not None:
            active_list = inner.get_providers()
            if active_list:
                active_provider = active_list[0]
    except Exception:
        pass

    return session, active_provider


# ══════════════════════════════════════════════════════════════════════════════
# XỬ LÝ ẢNH TỐC ĐỘ CAO & BẢO TOÀN 100% CHẤT LƯỢNG GỐC
# ══════════════════════════════════════════════════════════════════════════════

_GAMMA_LUT_SHADOW = np.array(
    [int(round(((i / 255.0) ** 0.82) * 255.0)) for i in range(256)],
    dtype=np.uint8,
)


def _enhance_proxy_for_ai(proxy_rgb: Image.Image) -> Image.Image:
    """Nâng sáng vùng tối trên bản sao Proxy giúp ISNet nhìn rõ viền sản phẩm tối màu."""
    try:
        stretched = ImageOps.autocontrast(proxy_rgb, cutoff=0.5)
        arr = np.asarray(stretched, dtype=np.uint8)
        return Image.fromarray(_GAMMA_LUT_SHADOW[arr], mode="RGB")
    except Exception:
        return proxy_rgb


def _box_filter_np(arr: np.ndarray, r: int) -> np.ndarray:
    """2D Box Filter thuần NumPy (dùng làm fallback nếu máy không có OpenCV)."""
    if r <= 0:
        return arr
    win = 2 * r + 1
    pad_y = np.pad(arr, ((r + 1, r), (0, 0)), mode="edge")
    pad_y[0, :] = 0.0
    cum_y = np.cumsum(pad_y, axis=0, dtype=np.float32)
    mean_y = (cum_y[win:, :] - cum_y[:-win, :]) / float(win)

    pad_x = np.pad(mean_y, ((0, 0), (r + 1, r)), mode="edge")
    pad_x[:, 0] = 0.0
    cum_x = np.cumsum(pad_x, axis=1, dtype=np.float32)
    return (cum_x[:, win:] - cum_x[:, :-win]) / float(win)


def _fast_box_filter(arr: np.ndarray, radius: int) -> np.ndarray:
    """Box Filter tăng tốc SIMD bằng OpenCV (nhanh hơn 15-30x so với NumPy)."""
    if radius <= 0:
        return arr
    if _HAS_CV2 and cv2 is not None:
        k = 2 * radius + 1
        return cv2.boxFilter(
            arr, ddepth=cv2.CV_32F, ksize=(k, k), borderType=cv2.BORDER_REPLICATE
        )
    return _box_filter_np(arr, radius)


def _build_sharp_lut_np(low_cut: int = 22, high_cut: int = 145) -> np.ndarray:
    """Bảng tra cứu 256 phần tử NumPy làm nét biên mượt mà (Smoothstep)."""
    span = max(1, high_cut - low_cut)
    lut = np.empty(256, dtype=np.uint8)
    for i in range(256):
        if i <= low_cut:
            lut[i] = 0
        elif i >= high_cut:
            lut[i] = 255
        else:
            t = (i - low_cut) / span
            s = t * t * (3.0 - 2.0 * t)
            lut[i] = int(round(s * 255.0))
    return lut


_SHARP_LUT_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _get_sharp_lut(low_cut: int, high_cut: int) -> np.ndarray:
    key = (low_cut, high_cut)
    lut = _SHARP_LUT_CACHE.get(key)
    if lut is None:
        lut = _build_sharp_lut_np(low_cut, high_cut)
        _SHARP_LUT_CACHE[key] = lut
    return lut


def _fullres_fast_guided_filter(
    img_rgb_full: np.ndarray,
    mask_small_u8: np.ndarray,
    radius: int = 4,
    eps: float = 0.0025,
) -> np.ndarray:
    """
    Fast Guided Filter (He & Sun 2015) chạy trên 100% ĐỘ PHÂN GIẢI GỐC:
    - Tận dụng OpenCV C++ SIMD (uint8/float32) giảm ~6-10x băng thông RAM trên ảnh 24MP-60MP.
    - Tính hệ số tuyến tính (mean_a, mean_b) ở độ phân giải làm việc ~1536px bằng cv2.boxFilter.
    - Nội suy (mean_a, mean_b) lên đúng độ phân giải gốc (H, W) và áp trực tiếp lên
      ảnh dẫn hướng màu (luminance + chroma) của ảnh gốc 100%.
    """
    orig_h, orig_w = img_rgb_full.shape[:2]
    long_edge = max(orig_h, orig_w)
    inv255 = np.float32(1.0 / 255.0)

    if _HAS_CV2 and cv2 is not None:
        # Tính guide uint8 siêu tốc bằng SIMD C++: lum = 0.299R+0.587G+0.114B, chroma = max-min
        lum_u8 = cv2.cvtColor(img_rgb_full, cv2.COLOR_RGB2GRAY)
        r_ch, g_ch, b_ch = cv2.split(img_rgb_full)
        max_u8 = cv2.max(cv2.max(r_ch, g_ch), b_ch)
        min_u8 = cv2.min(cv2.min(r_ch, g_ch), b_ch)
        chroma_u8 = cv2.subtract(max_u8, min_u8)
        # 0.65 * lum + 0.75 * chroma (tự động bão hòa về [0, 255] bằng SIMD!)
        guide_u8 = cv2.addWeighted(lum_u8, 0.65, chroma_u8, 0.75, 0.0)
        del lum_u8, r_ch, g_ch, b_ch, max_u8, min_u8, chroma_u8

        if long_edge > _GUIDED_WORK_LONG_EDGE:
            scale = _GUIDED_WORK_LONG_EDGE / float(long_edge)
            work_w = max(64, int(round(orig_w * scale)))
            work_h = max(64, int(round(orig_h * scale)))
            I_sub = cv2.resize(guide_u8, (work_w, work_h), interpolation=cv2.INTER_AREA).astype(np.float32) * inv255
        else:
            work_w, work_h = orig_w, orig_h
            I_sub = guide_u8.astype(np.float32) * inv255

        if mask_small_u8.shape[0] != work_h or mask_small_u8.shape[1] != work_w:
            interp = cv2.INTER_LINEAR if work_w >= mask_small_u8.shape[1] else cv2.INTER_AREA
            p_sub = cv2.resize(mask_small_u8, (work_w, work_h), interpolation=interp).astype(np.float32) * inv255
        else:
            p_sub = mask_small_u8.astype(np.float32) * inv255

        mean_I = _fast_box_filter(I_sub, radius)
        mean_p = _fast_box_filter(p_sub, radius)
        corr_I = _fast_box_filter(I_sub * I_sub, radius)
        corr_Ip = _fast_box_filter(I_sub * p_sub, radius)

        var_I = corr_I - mean_I * mean_I
        cov_Ip = corr_Ip - mean_I * mean_p

        a = cov_Ip / (var_I + np.float32(eps))
        b = mean_p - a * mean_I

        mean_a = _fast_box_filter(a, radius)
        mean_b = _fast_box_filter(b, radius)

        # Áp dụng hệ số tuyến tính trên 100% độ phân giải gốc bằng C++ SIMD
        # mean_a_full * (guide_u8 / 255) * 255 + mean_b_full * 255 = mean_a_full * guide_u8 + mean_b_full * 255
        if work_w != orig_w or work_h != orig_h:
            mean_a_full = cv2.resize(mean_a, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            mean_b_full = cv2.resize(mean_b, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        else:
            mean_a_full = mean_a
            mean_b_full = mean_b

        # Tính trực tiếp q_u8 = saturate_cast<uint8>(mean_a_full * guide_u8 + 255 * mean_b_full)
        q_f32 = cv2.multiply(mean_a_full, guide_u8, dtype=cv2.CV_32F)
        cv2.addWeighted(q_f32, 1.0, mean_b_full, 255.0, 0.0, dst=q_f32)
        return cv2.convertScaleAbs(np.clip(q_f32, 0.0, 255.0, out=q_f32))

    # Fallback thuần NumPy nếu không có OpenCV
    r_ch = img_rgb_full[:, :, 0]
    g_ch = img_rgb_full[:, :, 1]
    b_ch = img_rgb_full[:, :, 2]
    max_rgb = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    min_rgb = np.minimum(np.minimum(r_ch, g_ch), b_ch)
    I_full = (
        (np.float32(0.19435) * r_ch.astype(np.float32)
         + np.float32(0.38155) * g_ch.astype(np.float32)
         + np.float32(0.07410) * b_ch.astype(np.float32)
         + np.float32(0.75) * (max_rgb - min_rgb).astype(np.float32))
        * inv255
    )
    np.clip(I_full, 0.0, 1.0, out=I_full)

    if long_edge > _GUIDED_WORK_LONG_EDGE:
        scale = _GUIDED_WORK_LONG_EDGE / float(long_edge)
        work_w = max(64, int(round(orig_w * scale)))
        work_h = max(64, int(round(orig_h * scale)))
        I_sub = np.asarray(
            Image.fromarray((I_full * 255.0).astype(np.uint8), mode="L").resize(
                (work_w, work_h), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        ) * inv255
    else:
        work_w, work_h = orig_w, orig_h
        I_sub = I_full

    if mask_small_u8.shape[0] != work_h or mask_small_u8.shape[1] != work_w:
        p_sub = (
            np.asarray(
                Image.fromarray(mask_small_u8, mode="L").resize(
                    (work_w, work_h), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            * inv255
        )
    else:
        p_sub = mask_small_u8.astype(np.float32) * inv255

    mean_I = _fast_box_filter(I_sub, radius)
    mean_p = _fast_box_filter(p_sub, radius)
    corr_I = _fast_box_filter(I_sub * I_sub, radius)
    corr_Ip = _fast_box_filter(I_sub * p_sub, radius)

    var_I = corr_I - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p

    a = cov_Ip / (var_I + np.float32(eps))
    b = mean_p - a * mean_I

    mean_a = _fast_box_filter(a, radius)
    mean_b = _fast_box_filter(b, radius)

    if work_w != orig_w or work_h != orig_h:
        mean_a_full = np.asarray(
            Image.fromarray(mean_a, mode="F").resize(
                (orig_w, orig_h), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        mean_b_full = np.asarray(
            Image.fromarray(mean_b, mode="F").resize(
                (orig_w, orig_h), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
    else:
        mean_a_full = mean_a
        mean_b_full = mean_b

    q_full = mean_a_full * I_full + mean_b_full
    np.multiply(q_full, 255.0, out=q_full)
    np.clip(q_full, 0.0, 255.0, out=q_full)
    return q_full.astype(np.uint8)


def _refine_mask_fullres(
    img_rgb_full: np.ndarray,
    mask_small_u8: np.ndarray,
    sharp_edge: bool,
    erode_px: int,
    model_name: str,
) -> np.ndarray:
    """
    Hậu xử lý mặt nạ ở 100% độ phân giải gốc bằng OpenCV SIMD:
    1. Nếu bật sharp_edge: chạy Full-Res Fast Guided Filter bám chính xác viền ảnh gốc
       + Smoothstep LUT làm sắc biên.
    2. Nếu erode_px > 0: gọt viền mượt bằng kernel Elip đúng chính xác số pixel yêu cầu.
    """
    orig_h, orig_w = img_rgb_full.shape[:2]

    if sharp_edge:
        # Đóng nhẹ các lỗ li ti ở kích thước proxy trước khi Guided Filter
        if _HAS_CV2 and cv2 is not None:
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask_clean = cv2.morphologyEx(mask_small_u8, cv2.MORPH_CLOSE, k3)
        else:
            m_pil = Image.fromarray(mask_small_u8, mode="L")
            m_pil = m_pil.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
            mask_clean = np.asarray(m_pil, dtype=np.uint8)

        mask_full = _fullres_fast_guided_filter(
            img_rgb_full=img_rgb_full,
            mask_small_u8=mask_clean,
            radius=4,
            eps=0.0025,
        )

        low_cut = 22 if "isnet" in model_name else 28
        high_cut = 145 if "isnet" in model_name else 170
        lut = _get_sharp_lut(low_cut, high_cut)
        mask_full = lut[mask_full]
    else:
        if mask_small_u8.shape[0] != orig_h or mask_small_u8.shape[1] != orig_w:
            if _HAS_CV2 and cv2 is not None:
                mask_full = cv2.resize(
                    mask_small_u8, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC
                )
            else:
                mask_full = np.asarray(
                    Image.fromarray(mask_small_u8, mode="L").resize(
                        (orig_w, orig_h), Image.Resampling.BICUBIC
                    ),
                    dtype=np.uint8,
                )
        else:
            mask_full = mask_small_u8.copy()

    if erode_px > 0:
        erode_px = min(int(erode_px), 10)
        if _HAS_CV2 and cv2 is not None:
            k_size = 2 * erode_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
            mask_full = cv2.erode(mask_full, kernel, iterations=1)
        else:
            m_pil = Image.fromarray(mask_full, mode="L")
            for _ in range(erode_px):
                m_pil = m_pil.filter(ImageFilter.MinFilter(3))
            mask_full = np.asarray(m_pil, dtype=np.uint8)

    return mask_full


def _convert_mask_to_pure_bw(mask_full: np.ndarray, threshold: int = 85) -> Image.Image:
    """
    Chuyển mặt nạ sang ảnh Đen Trắng 1 kênh ('L') tuyệt đối bằng SIMD:
    - Trắng (255) = Vật thể giữ lại.
    - Đen (0) = Phông nền loại bỏ.
    """
    if _HAS_CV2 and cv2 is not None:
        _, bw_arr = cv2.threshold(mask_full, threshold - 1, 255, cv2.THRESH_BINARY)
        return Image.fromarray(bw_arr, mode="L")
    bw_arr = np.where(mask_full >= threshold, np.uint8(255), np.uint8(0))
    return Image.fromarray(bw_arr, mode="L")


def _apply_complete_bg_removal(
    img_rgb_full: np.ndarray, mask_full: np.ndarray
) -> Image.Image:
    """
    Tạo ảnh RGBA 100% giữ nguyên chất lượng pixel gốc trên vùng vật thể:
    - Vùng nền (alpha < 10): xóa sạch hoàn toàn R=0, G=0, B=0, A=0 (nén PNG rất gọn & sạch).
    - Vùng vật thể (alpha >= 10): giữ nguyên 100% giá trị RGB gốc ban đầu, chỉ gán kênh Alpha!
    """
    if _HAS_CV2 and cv2 is not None:
        _, keep_mask = cv2.threshold(mask_full, 9, 255, cv2.THRESH_BINARY)
        clean_rgb = cv2.bitwise_and(img_rgb_full, img_rgb_full, mask=keep_mask)
        clean_alpha = cv2.bitwise_and(mask_full, keep_mask)
        rgba = np.dstack((clean_rgb, clean_alpha))
        return Image.fromarray(rgba, mode="RGBA")

    h, w = img_rgb_full.shape[:2]
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = img_rgb_full
    rgba[:, :, 3] = mask_full

    bg_zone = mask_full < 10
    rgba[bg_zone] = 0
    return Image.fromarray(rgba, mode="RGBA")


def _make_ai_proxy(img_rgb_full: np.ndarray) -> Image.Image:
    """Tạo bản proxy chất lượng cao (OpenCV INTER_AREA) cho đầu vào mạng AI."""
    h, w = img_rgb_full.shape[:2]
    long_edge = max(h, w)
    if long_edge <= _AI_PROXY_LONG_EDGE:
        return Image.fromarray(img_rgb_full, mode="RGB")

    scale = _AI_PROXY_LONG_EDGE / float(long_edge)
    proxy_w = max(64, int(round(w * scale)))
    proxy_h = max(64, int(round(h * scale)))

    if _HAS_CV2 and cv2 is not None:
        proxy_arr = cv2.resize(
            img_rgb_full, (proxy_w, proxy_h), interpolation=cv2.INTER_AREA
        )
        return Image.fromarray(proxy_arr, mode="RGB")

    return Image.fromarray(img_rgb_full, mode="RGB").resize(
        (proxy_w, proxy_h), Image.Resampling.LANCZOS, reducing_gap=2.0
    )


def _open_raw_image(path: Path, half_size: bool = False) -> np.ndarray:
    """Mở ảnh RAW máy ảnh cơ ở chất lượng cao nhất (AHD demosaicing, giữ WB máy ảnh)."""
    try:
        import rawpy  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "Thư viện 'rawpy' chưa được cài đặt. Vui lòng chạy: pip install rawpy"
        ) from exc

    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            use_camera_wb=True,
            half_size=half_size,
            demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
            no_auto_bright=False,
            output_bps=8,
        )
    return np.ascontiguousarray(rgb, dtype=np.uint8)


# Bảng nghịch đảo chính xác của PIL.ImageOps.exif_transpose cho đủ 8 mã EXIF Orientation (1..8).
# Ảnh đầu vào được xoay đứng thẳng (exif_transpose) để mạng AI nhận diện vật thể chính xác nhất;
# sau đó khi lưu Mask Đen Trắng cho Agisoft Metashape, xoay ngược lại đúng tọa độ pixel cảm biến
# gốc của ảnh JPG/TIFF để KHÔNG BAO GIỜ bị lỗi "Image resolution mismatch" hay lệch hướng mask.
_INVERSE_EXIF_TRANSPOSE_MAP = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,    # Nghịch đảo của ROTATE_270 (EXIF 6)
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,   # Nghịch đảo của ROTATE_90  (EXIF 8)
}


def _inverse_exif_transpose_pil(img: Image.Image, orientation: int) -> Image.Image:
    """Xoay/lật ngược ảnh về đúng lưới pixel thô (raw pixel orientation) theo EXIF Orientation gốc."""
    method = _INVERSE_EXIF_TRANSPOSE_MAP.get(int(orientation or 1))
    if method is not None:
        return img.transpose(method)
    return img


def _output_matches_source_raw_size(img_path: Path, out_path: Path) -> bool:
    """Kiểm tra nhanh header kích thước (W×H) của ảnh xuất ra (tach_nen / mask) có khớp tuyệt đối với kích thước pixel gốc của ảnh không."""
    try:
        with Image.open(img_path) as src_im, Image.open(out_path) as out_im:
            return src_im.size == out_im.size
    except Exception:
        return False


def _load_image_full_quality(
    img_path: Path, max_long_edge: Optional[int] = None
) -> Tuple[np.ndarray, Optional[bytes], Optional[bytes], Optional[Tuple[float, float]], int]:
    """
    Đọc ảnh ở 100% chất lượng gốc, tự xoay đứng thẳng theo EXIF cho AI, giữ nguyên toàn bộ metadata
    (EXIF, ICC Color Profile, DPI) và trả thêm mã EXIF Orientation gốc (1..8).
    """
    exif_bytes: Optional[bytes] = None
    icc_profile: Optional[bytes] = None
    dpi: Optional[Tuple[float, float]] = None
    exif_orientation: int = 1

    if img_path.suffix.lower() in RAW_EXTENSIONS:
        use_half = (max_long_edge is not None and max_long_edge <= 3000)
        rgb_arr = _open_raw_image(img_path, half_size=use_half)
    else:
        with Image.open(img_path) as raw_img:
            icc_profile = raw_img.info.get("icc_profile")
            dpi = raw_img.info.get("dpi")
            try:
                exif_orientation = int(raw_img.getexif().get(274, 1) or 1)
            except Exception:
                exif_orientation = 1
            transposed = ImageOps.exif_transpose(raw_img)
            # Giữ nguyên EXIF gốc (bao gồm thẻ Orientation gốc) vì cả ảnh tach_nen và mask
            # sẽ được xoay trả về đúng lưới pixel cảm biến gốc (W×H) của ảnh nguồn.
            exif_bytes = raw_img.info.get("exif") or transposed.info.get("exif")
            if icc_profile is None:
                icc_profile = transposed.info.get("icc_profile")

            if transposed.mode == "RGB":
                rgb_arr = np.asarray(transposed, dtype=np.uint8).copy()
            elif transposed.mode in ("RGBA", "LA", "PA", "P"):
                rgb_arr = np.asarray(
                    transposed.convert("RGBA").convert("RGB"), dtype=np.uint8
                ).copy()
            elif transposed.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
                arr = np.asarray(transposed, dtype=np.float32)
                max_val = float(arr.max())
                if max_val > 0:
                    arr = arr * (255.0 / max_val)
                gray_u8 = np.clip(arr, 0, 255).astype(np.uint8)
                rgb_arr = np.stack((gray_u8, gray_u8, gray_u8), axis=-1)
            else:
                rgb_arr = np.asarray(transposed.convert("RGB"), dtype=np.uint8).copy()

    if max_long_edge:
        h, w = rgb_arr.shape[:2]
        long_edge = max(w, h)
        if long_edge > max_long_edge:
            scale = max_long_edge / float(long_edge)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            if _HAS_CV2 and cv2 is not None:
                rgb_arr = cv2.resize(
                    rgb_arr, (new_w, new_h), interpolation=cv2.INTER_AREA
                )
            else:
                rgb_arr = np.asarray(
                    Image.fromarray(rgb_arr, mode="RGB").resize(
                        (new_w, new_h), Image.Resampling.LANCZOS, reducing_gap=2.0
                    ),
                    dtype=np.uint8,
                )

    return rgb_arr, exif_bytes, icc_profile, dpi, exif_orientation


def _save_png_atomic(
    pil_img: Image.Image,
    out_file: Path,
    compress_level: int,
    exif_bytes: Optional[bytes] = None,
    icc_profile: Optional[bytes] = None,
    dpi: Optional[Tuple[float, float]] = None,
):
    """
    Lưu PNG Lossless nguyên chất lượng qua file tạm rồi đổi tên nguyên tử (atomic replace),
    đảm bảo giữ nguyên EXIF, ICC Profile, DPI và không bao giờ sinh file hỏng.
    - Dùng đuôi '.tmp' (không dùng '.tmp.png') để Windows Explorer Thumbnail không khóa file tạm.
    - Tự động thử lại khi gặp WinError 32/5 (Windows Defender / Indexer tạm khóa file).
    """
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_name(
        f".{out_file.stem}_{os.getpid()}_{threading.get_ident()}.tmp"
    )

    save_kwargs: Dict = {
        "format": "PNG",
        "compress_level": int(max(0, min(9, compress_level))),
        "optimize": False,
    }
    if exif_bytes:
        save_kwargs["exif"] = exif_bytes
    if icc_profile:
        save_kwargs["icc_profile"] = icc_profile
    if dpi and isinstance(dpi, tuple) and len(dpi) == 2:
        save_kwargs["dpi"] = dpi

    try:
        try:
            pil_img.save(tmp_file, **save_kwargs)
        except Exception:
            # Fallback nếu EXIF/DPI không hợp lệ nhưng vẫn giữ icc_profile nếu được
            fallback_kwargs = {
                "format": "PNG",
                "compress_level": int(max(0, min(9, compress_level))),
                "optimize": False,
            }
            if icc_profile:
                fallback_kwargs["icc_profile"] = icc_profile
            try:
                pil_img.save(tmp_file, **fallback_kwargs)
            except Exception:
                pil_img.save(
                    tmp_file,
                    format="PNG",
                    compress_level=int(max(0, min(9, compress_level))),
                    optimize=False,
                )

        # Thử lại ngắn nếu Windows Defender / Explorer / Sync vừa kịp mở đọc file tạm (WinError 32 / 5)
        retry_delays = (0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.7, 1.0)
        last_exc: Optional[Exception] = None
        replaced = False
        for attempt in range(len(retry_delays) + 1):
            try:
                os.replace(tmp_file, out_file)
                replaced = True
                break
            except OSError as exc:
                winerr = getattr(exc, "winerror", None)
                if winerr not in (5, 32, 33) and not isinstance(exc, PermissionError):
                    raise
                last_exc = exc
                if attempt < len(retry_delays):
                    time.sleep(retry_delays[attempt])

        if not replaced:
            # Fallback an toàn: nếu tiến trình khác vẫn chỉ đang đọc file tạm, copy sang file đích
            # (chỉ cần quyền đọc tmp_file) rồi cố gắng dọn file tạm sau.
            try:
                shutil.copyfile(tmp_file, out_file)
                try:
                    tmp_file.unlink()
                except Exception:
                    pass
            except Exception:
                if last_exc is not None:
                    raise last_exc
                raise
    except Exception:
        try:
            if tmp_file.exists():
                tmp_file.unlink()
        except Exception:
            pass
        raise


# ══════════════════════════════════════════════════════════════════════════════
# QUÉT THƯ MỤC ĐƠN & TỰ ĐỘNG DÒ ĐA THƯ MỤC SẢN PHẨM (MULTI-FOLDER)
# ══════════════════════════════════════════════════════════════════════════════

def _is_valid_source_image(p: Path) -> bool:
    if not p.is_file():
        return False
    if p.name.startswith("."):
        return False
    if p.suffix.lower() not in ALL_SUPPORTED_EXTENSIONS:
        return False
    stem_low = p.stem.lower()
    if stem_low.endswith("_mask") or ".tmp" in stem_low:
        return False
    return True


def _is_ignored_dir_name(name: str, ignored_names: set) -> bool:
    """Kiểm tra tên thư mục có thuộc nhóm bỏ qua (kết quả, ẩn, thư mục .files của Agisoft) không."""
    if not name or name.startswith("."):
        return True
    low = name.lower()
    if low in ignored_names:
        return True
    if low.endswith(".files"):
        return True
    return False


def _resolve_single_source_dir(
    folder_path: Path,
    extra_ignored_dir_names: Optional[set] = None,
    exclude_folders: Optional[List[str]] = None,
) -> Path:
    """
    Nếu người dùng chọn thư mục sản phẩm (VD: .../2381D-1186) mà bên trong chỉ có
    1 thư mục ảnh nguồn quen thuộc (VD: jpg/, JPG/, images/, raw/, anh_goc/...) và
    không có ảnh rời trực tiếp ở ngoài, tự động đi thẳng vào thư mục nguồn đó làm
    source_base_dir để đầu ra là 'mask/mat-duoi' và 'tach_nen/mat-duoi'
    (KHÔNG bị sinh thêm thư mục trung gian 'mask/jpg/mat-duoi').
    """
    if not folder_path.is_dir():
        return folder_path

    ignored_names = set(DEFAULT_IGNORED_OUTPUT_DIRS)
    if extra_ignored_dir_names:
        ignored_names.update(n.lower() for n in extra_ignored_dir_names if n)

    exclude_paths = [Path(ef).resolve() for ef in (exclude_folders or []) if ef]

    try:
        entries = list(folder_path.iterdir())
    except OSError:
        return folder_path

    # Nếu có ảnh đặt trực tiếp ngay trong folder_path thì giữ nguyên folder_path
    if any(_is_valid_source_image(p) for p in entries):
        return folder_path

    known_src_dirs: List[Path] = []
    for entry in entries:
        if not entry.is_dir() or _is_ignored_dir_name(entry.name, ignored_names):
            continue
        entry_resolved = entry.resolve()
        if any(ep == entry_resolved or ep in entry_resolved.parents for ep in exclude_paths):
            continue
        if entry.name.lower() in KNOWN_SOURCE_IMAGE_DIRS:
            imgs = _collect_images(
                str(entry_resolved),
                exclude_folders=exclude_folders,
                extra_ignored_dir_names=extra_ignored_dir_names,
            )
            if imgs:
                known_src_dirs.append(entry_resolved)

    if len(known_src_dirs) == 1:
        return known_src_dirs[0]
    return folder_path


def _collect_images(
    folder: str,
    exclude_folder: Optional[str] = None,
    extra_ignored_dir_names: Optional[set] = None,
    exclude_folders: Optional[List[str]] = None,
) -> List[Path]:
    """
    Quét đệ quy thư mục nguồn, tự động bỏ qua các thư mục đích/kết quả
    và các file '*_mask.png'.
    """
    folder_path = Path(folder).resolve()
    exclude_paths: List[Path] = []
    if exclude_folder:
        exclude_paths.append(Path(exclude_folder).resolve())
    if exclude_folders:
        for ef in exclude_folders:
            if ef:
                exclude_paths.append(Path(ef).resolve())

    ignored_names = set(DEFAULT_IGNORED_OUTPUT_DIRS)
    if extra_ignored_dir_names:
        ignored_names.update(n.lower() for n in extra_ignored_dir_names if n)

    seen: set = set()
    unique: List[Path] = []
    for p in folder_path.rglob("*"):
        if not _is_valid_source_image(p):
            continue
        if exclude_paths and any(
            ep in p.parents or p.parent == ep for ep in exclude_paths
        ):
            continue
        try:
            rel_parts = p.relative_to(folder_path).parts[:-1]
        except ValueError:
            rel_parts = ()
        if any(_is_ignored_dir_name(part, ignored_names) for part in rel_parts):
            continue
        if p not in seen:
            seen.add(p)
            unique.append(p)
    unique.sort(key=lambda x: _natural_sort_key(str(x)))
    return unique


def _has_known_source_descendant(
    folder: Path,
    ignored_names: set,
    extra_ignored: set,
) -> bool:
    """Kiểm tra xem bên dưới 'folder' có chứa thư mục ảnh gốc quen thuộc (VD: jpg/, images/, ...) có ảnh hay không."""
    try:
        for entry in folder.iterdir():
            if not entry.is_dir() or _is_ignored_dir_name(entry.name, ignored_names):
                continue
            if entry.name.lower() in KNOWN_SOURCE_IMAGE_DIRS:
                if _collect_images(str(entry), extra_ignored_dir_names=extra_ignored):
                    return True
            if _has_known_source_descendant(entry, ignored_names, extra_ignored):
                return True
    except OSError:
        return False
    return False


def discover_project_folders(
    root_folder: str,
    rgba_dirname: str = "tach_nen",
    mask_dirname: str = "mask",
) -> List[ProjectTask]:
    """
    Tự động quét thư mục gốc (hỗ trợ 1 cấp hoặc nhiều cấp, VD: input/12-11/2381D-1186/jpg/mat-duoi).
    Bên trong mỗi thư mục sản phẩm:
    - Tự động nhận diện thư mục ảnh nguồn (VD: jpg/, images/, anh_goc/, raw/, ...) và bỏ qua
      các thư mục kết quả (tach_nen/, mask/, masks/, ket_qua/, ...).
    - Kế thừa nguyên vẹn toàn bộ cây thư mục con bên trong thư mục ảnh nguồn (VD: mat-duoi/, mat-tren/, ...).
    - Nếu không có thư mục ảnh con riêng thì lấy ảnh đặt trực tiếp trong thư mục dự án.
    - Xác định đường dẫn đầu ra đặt ngay ngang hàng với thư mục ảnh nguồn bên trong từng thư mục sản phẩm:
        <ProjectDir>/<rgba_dirname>/...
        <ProjectDir>/<mask_dirname>/...
    """
    root_path = Path(root_folder).resolve()
    if not root_path.is_dir():
        return []

    rgba_name = (rgba_dirname or "tach_nen").strip()
    mask_name = (mask_dirname or "mask").strip()
    extra_ignored = {rgba_name, mask_name}
    ignored_names = set(DEFAULT_IGNORED_OUTPUT_DIRS)
    ignored_names.add(rgba_name.lower())
    ignored_names.add(mask_name.lower())

    projects: List[ProjectTask] = []

    def _make_project_name(proj_dir: Path) -> str:
        if proj_dir == root_path:
            return proj_dir.name
        try:
            return proj_dir.relative_to(root_path).as_posix()
        except ValueError:
            return proj_dir.name

    def _add_project(
        proj_dir: Path,
        source_base_dir: Path,
        image_subdirs: List[str],
        images: List[Path],
    ):
        if not images:
            return
        projects.append(
            ProjectTask(
                name=_make_project_name(proj_dir),
                project_dir=proj_dir,
                source_base_dir=source_base_dir,
                image_subdirs=image_subdirs,
                images=images,
                rgba_dir=proj_dir / rgba_name,
                mask_dir=proj_dir / mask_name,
                report_file=proj_dir / "ket_qua_xu_ly.txt",
            )
        )

    def _walk(cur_dir: Path, depth: int):
        try:
            entries = list(cur_dir.iterdir())
        except OSError:
            return

        child_dirs = [
            d for d in entries
            if d.is_dir() and not _is_ignored_dir_name(d.name, ignored_names)
        ]
        child_dirs.sort(key=lambda d: _natural_sort_key(d.name))

        direct_images = [p for p in entries if _is_valid_source_image(p)]
        direct_images.sort(key=lambda x: _natural_sort_key(x.name))

        # 1. Nếu cur_dir chứa trực tiếp thư mục ảnh nguồn quen thuộc (VD: jpg/, images/, raw/, anh_goc/...)
        #    thì cur_dir chính là thư mục sản phẩm — dừng đệ quy tại đây để giữ nguyên mọi thư mục con bên trong!
        known_src_map: Dict[Path, List[Path]] = {}
        for cdir in child_dirs:
            if cdir.name.lower() in KNOWN_SOURCE_IMAGE_DIRS:
                imgs = _collect_images(str(cdir), extra_ignored_dir_names=extra_ignored)
                if imgs:
                    known_src_map[cdir] = imgs

        if known_src_map:
            if len(known_src_map) == 1 and not direct_images:
                # Ưu tiên tuyệt đối thư mục ảnh nguồn duy nhất (VD: jpg/) làm source_base_dir
                # để KHÔNG bao giờ bị lồng thêm cấp trung gian 'mask/jpg/...' hay 'tach_nen/jpg/...'
                # và không kéo nhầm ảnh phụ từ các thư mục khác cùng cấp.
                only_sub, imgs = next(iter(known_src_map.items()))
                _add_project(
                    proj_dir=cur_dir,
                    source_base_dir=only_sub,
                    image_subdirs=[only_sub.name],
                    images=imgs,
                )
            else:
                all_imgs: List[Path] = []
                subdirs_list: List[str] = []
                if direct_images:
                    all_imgs.extend(direct_images)
                    subdirs_list.append(".")
                for cdir in child_dirs:
                    if cdir in known_src_map:
                        all_imgs.extend(known_src_map[cdir])
                        subdirs_list.append(cdir.name)
                _add_project(
                    proj_dir=cur_dir,
                    source_base_dir=cur_dir,
                    image_subdirs=subdirs_list,
                    images=all_imgs,
                )
            return

        # 2. Nếu không phải root_path và có ảnh đặt trực tiếp trong cur_dir -> cur_dir là 1 thư mục sản phẩm
        if depth > 0 and direct_images:
            all_imgs = list(direct_images)
            subdirs_list = ["."]
            for cdir in child_dirs:
                imgs = _collect_images(str(cdir), extra_ignored_dir_names=extra_ignored)
                if imgs:
                    all_imgs.extend(imgs)
                    subdirs_list.append(cdir.name)
            _add_project(
                proj_dir=cur_dir,
                source_base_dir=cur_dir,
                image_subdirs=subdirs_list,
                images=all_imgs,
            )
            return

        # 3. Tương thích ngược với cấu trúc 1 cấp có tên thư mục ảnh tùy ý (VD: Root/SanPham_01/bo_anh_studio/*.jpg)
        #    chỉ áp dụng khi KHÔNG có thư mục nguồn quen thuộc (jpg/, images/...) ở tầng sâu hơn.
        if depth == 1 and not direct_images and child_dirs:
            if not _has_known_source_descendant(cur_dir, ignored_names, extra_ignored):
                sub_with_imgs: Dict[Path, List[Path]] = {}
                for cdir in child_dirs:
                    imgs = _collect_images(str(cdir), extra_ignored_dir_names=extra_ignored)
                    if imgs:
                        sub_with_imgs[cdir] = imgs
                if len(sub_with_imgs) == 1:
                    only_sub, imgs = next(iter(sub_with_imgs.items()))
                    has_direct_in_only = any(
                        _is_valid_source_image(p) for p in only_sub.iterdir()
                    )
                    if has_direct_in_only:
                        _add_project(
                            proj_dir=cur_dir,
                            source_base_dir=only_sub,
                            image_subdirs=[only_sub.name],
                            images=imgs,
                        )
                        return

        # 4. Ngược lại, cur_dir là thư mục nhóm (VD: input/ hoặc 12-11/) -> đệ quy vào các thư mục con
        before_count = len(projects)
        for cdir in child_dirs:
            _walk(cdir, depth + 1)

        # Fallback: nếu người dùng chọn thẳng 1 thư mục chỉ chứa ảnh trực tiếp ở root_path
        if depth == 0 and len(projects) == before_count and direct_images:
            _add_project(
                proj_dir=cur_dir,
                source_base_dir=cur_dir,
                image_subdirs=["."],
                images=direct_images,
            )

    _walk(root_path, depth=0)
    return projects


def _get_ram_usage_str() -> str:
    if not _HAS_PSUTIL or _psutil is None:
        return ""
    try:
        proc = _psutil.Process(os.getpid())
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        vm = _psutil.virtual_memory()
        total_gb = vm.total / (1024 ** 3)
        used_gb = vm.used / (1024 ** 3)
        return f"RAM: {rss_mb:.0f}MB app | {used_gb:.1f}/{total_gb:.1f}GB hệ thống"
    except Exception:
        return ""


def _format_eta(seconds: float) -> str:
    if seconds <= 0 or seconds == float("inf"):
        return "--:--:--"
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _write_project_report(
    project: ProjectTask,
    model_name: str,
    active_provider: str,
    output_mode: str,
    done_count: int,
    skipped_count: int,
    error_count: int,
    elapsed_sec: float,
    error_items: List[str],
):
    """Ghi file báo cáo tóm tắt kết quả ngay bên trong từng thư mục sản phẩm."""
    try:
        lines = [
            f"=== BÁO CÁO KẾT QUẢ XỬ LÝ: {project.name} ===",
            f"Thời gian hoàn tất : {time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"Thư mục dự án      : {project.project_dir}",
            f"Thư mục ảnh nguồn  : {', '.join(project.image_subdirs)}",
            f"Model AI           : {model_name} ({active_provider})",
            f"Chế độ xuất        : {output_mode}",
            f"Tổng số ảnh        : {len(project.images)}",
            f"Đã xử lý thành công: {done_count - skipped_count}",
            f"Bỏ qua (đã có)     : {skipped_count}",
            f"Lỗi                : {error_count}",
            f"Thời gian chạy     : {_format_eta(elapsed_sec)} ({elapsed_sec:.1f}s)",
        ]
        if output_mode in ("rgba", "both"):
            lines.append(f"Thư mục ảnh tách   : {project.rgba_dir}")
        if output_mode in ("mask_bw", "both"):
            lines.append(f"Thư mục Mask Đ/T   : {project.mask_dir}")
        if error_items:
            lines.append("\nDanh sách ảnh lỗi:")
            for item in error_items:
                lines.append(f"  - {item}")
        project.report_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════════════
# BỘ XỬ LÝ HÀNG LOẠT HIỆU NĂNG CAO (PIPELINE 3 TẦNG)
# ══════════════════════════════════════════════════════════════════════════════

class BatchProcessor:
    """
    Bộ xử lý ảnh hàng loạt v4.0 hỗ trợ:
    - Chạy liên tục nhiều thư mục sản phẩm ('multi_folder') hoặc 1 thư mục ('single_folder').
    - Pipeline 3 tầng song song (Prefetch/Decode -> AI Workers -> Full-Res Guided Filter & PNG Save).
    - Giữ 100% chất lượng gốc (độ phân giải, pixel vật thể, EXIF, ICC Profile, DPI).
    """

    def __init__(
        self,
        on_progress: Optional[Callable] = None,
        on_log: Optional[Callable] = None,
        on_done: Optional[Callable] = None,
        on_project_progress: Optional[Callable] = None,
    ):
        self.on_progress = on_progress or (lambda *a, **kw: None)
        self.on_log = on_log or (lambda *a, **kw: None)
        self.on_done = on_done or (lambda *a, **kw: None)
        self.on_project_progress = on_project_progress or (lambda *a, **kw: None)

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._thread: Optional[threading.Thread] = None
        self._is_running = False

    @property
    def is_running(self) -> bool:
        return self._is_running

    def start(
        self,
        input_folder: str,
        output_folder: str = "",
        model_display_name: str = MODEL_DISPLAY_NAMES[0],
        skip_existing: bool = True,
        use_alpha_matting: bool = False,
        alpha_fg: int = 240,
        alpha_bg: int = 10,
        alpha_erode: int = 10,
        post_process_mask: bool = False,
        compress_level: int = 1,
        max_long_edge: Optional[int] = None,
        gc_every: int = 0,
        sharp_edge: bool = True,
        erode_px: int = 1,
        output_mode: str = "both",
        batch_mode: str = "multi_folder",
        rgba_dirname: str = "tach_nen",
        mask_dirname: str = "mask",
        write_report: bool = True,
        ai_workers: int = 0,       # 0 = Tự động theo phần cứng
        io_workers: int = 0,       # 0 = Tự động theo phần cứng
        prefer_gpu: bool = True,
    ):
        if self._is_running:
            self.on_log("⚠ Đang có tiến trình chạy. Vui lòng dừng trước.", "warning")
            return

        self._stop_event.clear()
        self._pause_event.set()
        self._is_running = True

        resolved_mode = _resolve_output_mode(output_mode)

        self._thread = threading.Thread(
            target=self._run,
            args=(
                input_folder,
                output_folder,
                model_display_name,
                skip_existing,
                use_alpha_matting,
                alpha_fg,
                alpha_bg,
                alpha_erode,
                post_process_mask,
                compress_level,
                max_long_edge,
                sharp_edge,
                erode_px,
                resolved_mode,
                batch_mode,
                rgba_dirname,
                mask_dirname,
                write_report,
                ai_workers,
                io_workers,
                prefer_gpu,
            ),
            daemon=True,
        )
        self._thread.start()

    def pause(self):
        self._pause_event.clear()
        self.on_log("⏸ Đã tạm dừng. Nhấn Tiếp Tục để chạy tiếp.", "warning")

    def resume(self):
        self._pause_event.set()
        self.on_log("▶ Tiếp tục xử lý...", "info")

    def stop(self):
        self._stop_event.set()
        self._pause_event.set()
        self.on_log("⏹ Đang dừng... Chờ các ảnh đang lưu hoàn tất để không hỏng file.", "warning")

    def _run(self, *args):
        try:
            self._do_batch(*args)
        except Exception as e:
            self.on_log(f"❌ Lỗi nghiêm trọng trong tiến trình xử lý: {e}", "error")
            self.on_done(0, 0, 1)
        finally:
            self._is_running = False
            gc.collect()

    @staticmethod
    def _run_ai_on_proxy(
        proxy_pil: Image.Image,
        session,
        rembg_remove,
        model_name: str,
        post_process_mask: bool,
        use_alpha_matting: bool,
        alpha_fg: int,
        alpha_bg: int,
        alpha_erode: int,
    ) -> np.ndarray:
        """Chạy AI inference trên bản proxy và trả về mặt nạ uint8 (H_p, W_p)."""
        ai_input = (
            _enhance_proxy_for_ai(proxy_pil)
            if "isnet" in model_name
            else proxy_pil
        )
        mask_small = None
        if use_alpha_matting:
            try:
                rgba_proxy = rembg_remove(
                    ai_input,
                    session=session,
                    only_mask=False,
                    post_process_mask=post_process_mask,
                    alpha_matting=True,
                    alpha_matting_foreground_threshold=alpha_fg,
                    alpha_matting_background_threshold=alpha_bg,
                    alpha_matting_erode_size=alpha_erode,
                )
                mask_small = rgba_proxy.getchannel("A")
            except Exception:
                mask_small = None

        if mask_small is None:
            mask_small = rembg_remove(
                ai_input,
                session=session,
                only_mask=True,
                post_process_mask=post_process_mask,
                alpha_matting=False,
            )
            if mask_small.mode != "L":
                mask_small = mask_small.convert("L")

        return np.asarray(mask_small, dtype=np.uint8).copy()

    def _build_projects(
        self,
        batch_mode: str,
        input_folder: str,
        output_folder: str,
        rgba_dirname: str,
        mask_dirname: str,
    ) -> List[ProjectTask]:
        if batch_mode == "multi_folder":
            return discover_project_folders(
                root_folder=input_folder,
                rgba_dirname=rgba_dirname,
                mask_dirname=mask_dirname,
            )

        # Single folder mode: gói thành 1 ProjectTask duy nhất, tách riêng <rgba_dirname>/ và <mask_dirname>/
        # và giữ nguyên toàn bộ cây thư mục con của thư mục ảnh nguồn (tự động bỏ qua cấp trung gian jpg/).
        in_path = Path(input_folder).resolve()
        out_path = Path(output_folder).resolve()
        rgba_name = (rgba_dirname or "tach_nen").strip()
        mask_name = (mask_dirname or "mask").strip()
        rgba_dir = out_path / rgba_name
        mask_dir = out_path / mask_name

        exclude_dirs: List[str] = [str(rgba_dir), str(mask_dir)]
        # Chỉ loại trừ toàn bộ out_path khi out_path nằm sâu bên trong in_path
        # (tránh loại trừ nhầm khi out_path là thư mục cha hoặc trùng in_path, VD: Input=.../2381D/jpg, Output=.../2381D)
        if out_path != in_path and in_path in out_path.parents:
            exclude_dirs.append(str(out_path))

        source_base_dir = _resolve_single_source_dir(
            in_path,
            extra_ignored_dir_names={rgba_name, mask_name},
            exclude_folders=exclude_dirs,
        )

        images = _collect_images(
            str(source_base_dir),
            exclude_folders=exclude_dirs,
            extra_ignored_dir_names={rgba_name, mask_name},
        )
        if not images:
            return []
        return [
            ProjectTask(
                name=in_path.name,
                project_dir=out_path,
                source_base_dir=source_base_dir,
                image_subdirs=[source_base_dir.name],
                images=images,
                rgba_dir=rgba_dir,
                mask_dir=mask_dir,
                report_file=out_path / "ket_qua_xu_ly.txt",
            )
        ]

    def _compute_output_paths(
        self,
        project: ProjectTask,
        img_path: Path,
        output_mode: str,
        batch_mode: str,
    ) -> Tuple[Optional[Path], Optional[Path]]:
        rel = img_path.relative_to(project.source_base_dir)
        rgba_out: Optional[Path] = None
        mask_out: Optional[Path] = None

        # Đồng nhất cho cả Multi-Folder và Single-Folder:
        # tách riêng 2 thư mục <rgba_dir>/ và <mask_dir>/, kế thừa nguyên cây thư mục con (rel).
        if output_mode in ("rgba", "both"):
            rgba_out = project.rgba_dir / rel.with_suffix(".png")
        if output_mode in ("mask_bw", "both"):
            mask_out = project.mask_dir / rel.with_name(f"{img_path.stem}_mask.png")
        return rgba_out, mask_out

    def _do_batch(
        self,
        input_folder: str,
        output_folder: str,
        model_display_name: str,
        skip_existing: bool,
        use_alpha_matting: bool,
        alpha_fg: int,
        alpha_bg: int,
        alpha_erode: int,
        post_process_mask: bool,
        compress_level: int,
        max_long_edge: Optional[int],
        sharp_edge: bool,
        erode_px: int,
        output_mode: str,
        batch_mode: str,
        rgba_dirname: str,
        mask_dirname: str,
        write_report: bool,
        ai_workers: int,
        io_workers: int,
        prefer_gpu: bool,
    ):
        output_mode = _resolve_output_mode(output_mode)
        hw = detect_hardware()

        # 1. Quét dự án / thư mục
        if batch_mode == "multi_folder":
            self.on_log(
                f"🔍 Đang quét thư mục gốc (Multi-Folder): {input_folder}", "info"
            )
        else:
            self.on_log(f"🔍 Đang quét thư mục đầu vào: {input_folder}", "info")

        projects = self._build_projects(
            batch_mode=batch_mode,
            input_folder=input_folder,
            output_folder=output_folder,
            rgba_dirname=rgba_dirname,
            mask_dirname=mask_dirname,
        )

        total_projects = len(projects)
        total_images = sum(len(p.images) for p in projects)

        if total_images == 0:
            if batch_mode == "multi_folder":
                self.on_log(
                    "⚠ Không tìm thấy thư mục con nào chứa ảnh hợp lệ trong thư mục gốc!",
                    "warning",
                )
            else:
                self.on_log("⚠ Không tìm thấy ảnh hợp lệ trong thư mục!", "warning")
            self.on_done(0, 0, 0)
            return

        mode_label_map = {
            "rgba": "Ảnh tách nền RGBA ({ten}.png)",
            "mask_bw": "Mask Đen Trắng ({ten}_mask.png)",
            "both": "Cả hai (Ảnh tách nền PNG + Mask Đen Trắng)",
        }
        rgba_name_clean = (rgba_dirname or "tach_nen").strip()
        mask_name_clean = (mask_dirname or "mask").strip()
        if batch_mode == "multi_folder":
            self.on_log(
                f"📂 Tìm thấy {total_projects} thư mục sản phẩm — Tổng {total_images} ảnh | "
                f"Xuất: {mode_label_map.get(output_mode)}",
                "info",
            )
            self.on_log(
                f"   📁 Cấu trúc kết quả trong từng thư mục: '{rgba_name_clean}/' & '{mask_name_clean}/' (kế thừa thư mục con)",
                "info",
            )
        else:
            self.on_log(
                f"📂 Tìm thấy {total_images} ảnh | Xuất: {mode_label_map.get(output_mode)}",
                "info",
            )
            self.on_log(
                f"   📁 Cấu trúc đầu ra tại Output: '{rgba_name_clean}/' & '{mask_name_clean}/' (kế thừa thư mục con)",
                "info",
            )

        # 2. Tính số luồng tối ưu cho phần cứng
        n_ai = ai_workers if ai_workers > 0 else hw.recommended_ai_workers
        n_io = io_workers if io_workers > 0 else hw.recommended_io_workers
        n_ai = max(1, min(n_ai, total_images))
        n_io = max(2, n_io)

        # 3. Khởi tạo các AI Session 1 lần duy nhất cho toàn bộ đợt chạy
        model_name = MODEL_MAP.get(model_display_name, "birefnet-general")
        self.on_log(
            f"🤖 Đang nạp model '{model_name}' ({n_ai} luồng AI, {n_io} luồng Đọc/Lưu, "
            f"OpenCV SIMD: {'Bật' if _HAS_CV2 else 'Tắt'})...",
            "info",
        )

        sessions: List[object] = []
        active_provider = "CPUExecutionProvider"
        try:
            from rembg import remove as rembg_remove

            # Nếu chạy đa phiên trên CPU, chia đều số nhân CPU cho mỗi phiên để tránh tranh chấp thread
            intra_threads = (
                max(2, hw.cpu_cores // n_ai)
                if (not prefer_gpu or not hw.is_gpu)
                else max(2, min(4, hw.cpu_cores // 2))
            )

            for i in range(n_ai):
                sess, prov = _create_high_perf_session(
                    model_name=model_name,
                    prefer_gpu=prefer_gpu,
                    intra_threads=intra_threads,
                    dml_device_id=hw.dml_device_id if hw.is_gpu else None,
                )
                sessions.append(sess)
                active_provider = prov

            ram_str = _get_ram_usage_str()
            if active_provider != "CPUExecutionProvider":
                gpu_desc = f"{hw.gpu_name} " if hw.gpu_name else ""
                vram_desc = f"({hw.gpu_vram_mb / 1024:.0f}GB) " if hw.gpu_vram_mb >= 1024 else ""
                accel_tag = f"🚀 GPU: {gpu_desc}{vram_desc}[{active_provider}]"
            else:
                accel_tag = f"⚡ CPU ({hw.cpu_cores} luồng, {n_ai} session × {intra_threads} threads)"
            self.on_log(
                f"✅ Model '{model_name}' sẵn sàng! Thiết bị: {accel_tag} | {ram_str}",
                "success",
            )
        except Exception as e:
            self.on_log(f"❌ Lỗi nạp model '{model_name}': {e}", "error")
            self.on_done(0, total_images, 1)
            return

        # 4. Biến thống kê toàn cục (thread-safe)
        stats_lock = threading.Lock()
        done_count = 0
        skipped_count = 0
        error_count = 0
        global_start_time = time.time()
        processing_times: List[float] = []

        # Dùng chung ThreadPool cho Đọc ảnh và Hậu xử lý/Lưu PNG xuyên suốt mọi thư mục
        loader_pool = ThreadPoolExecutor(
            max_workers=max(2, min(n_io, 8)), thread_name_prefix="img_load"
        )
        saver_pool = ThreadPoolExecutor(
            max_workers=max(2, n_io), thread_name_prefix="img_save"
        )

        try:
            global_cursor = 0
            for proj_idx, project in enumerate(projects):
                if self._stop_event.is_set():
                    break

                proj_total = len(project.images)
                proj_start = time.time()
                proj_done = 0
                proj_skipped = 0
                proj_errors = 0
                proj_error_items: List[str] = []

                if batch_mode == "multi_folder":
                    self.on_log("─" * 64, "info")
                    self.on_log(
                        f"📁 [{proj_idx + 1}/{total_projects}] Mở thư mục: {project.name} "
                        f"({proj_total} ảnh trong: {', '.join(project.image_subdirs)})",
                        "info",
                    )

                self.on_project_progress(
                    proj_idx=proj_idx + 1,
                    total_projects=total_projects,
                    project_name=project.name,
                    proj_done=0,
                    proj_total=proj_total,
                )

                # Tạo sẵn thư mục kết quả tương ứng cho dự án hiện tại
                if output_mode in ("rgba", "both"):
                    project.rgba_dir.mkdir(parents=True, exist_ok=True)
                if output_mode in ("mask_bw", "both"):
                    project.mask_dir.mkdir(parents=True, exist_ok=True)

                # Lọc danh sách công việc cần chạy (bỏ qua ngay các ảnh đã xử lý nếu bật Resume)
                jobs_to_run: List[_ImageJob] = []
                for img_path in project.images:
                    global_cursor += 1
                    rgba_out, mask_out = self._compute_output_paths(
                        project, img_path, output_mode, batch_mode
                    )

                    already_done = False
                    if skip_existing:
                        check_raw_size = (
                            max_long_edge is None
                            and img_path.suffix.lower() not in RAW_EXTENSIONS
                        )
                        if output_mode == "rgba" and rgba_out and rgba_out.exists():
                            already_done = (
                                _output_matches_source_raw_size(img_path, rgba_out)
                                if check_raw_size
                                else True
                            )
                        elif output_mode == "mask_bw" and mask_out and mask_out.exists():
                            already_done = (
                                _output_matches_source_raw_size(img_path, mask_out)
                                if check_raw_size
                                else True
                            )
                        elif (
                            output_mode == "both"
                            and rgba_out
                            and mask_out
                            and rgba_out.exists()
                            and mask_out.exists()
                        ):
                            already_done = (
                                (
                                    _output_matches_source_raw_size(img_path, rgba_out)
                                    and _output_matches_source_raw_size(img_path, mask_out)
                                )
                                if check_raw_size
                                else True
                            )

                    if already_done:
                        proj_skipped += 1
                        proj_done += 1
                        with stats_lock:
                            skipped_count += 1
                            done_count += 1
                            cur_done = done_count
                        self._emit_progress(
                            cur_done, total_images, processing_times, global_start_time
                        )
                        self.on_project_progress(
                            proj_idx=proj_idx + 1,
                            total_projects=total_projects,
                            project_name=project.name,
                            proj_done=proj_done,
                            proj_total=proj_total,
                        )
                        continue

                    jobs_to_run.append(
                        _ImageJob(
                            global_idx=global_cursor,
                            project_idx=proj_idx,
                            project_name=project.name,
                            project_total=proj_total,
                            img_path=img_path,
                            relative_path=img_path.relative_to(project.source_base_dir),
                            rgba_out_file=rgba_out,
                            mask_out_file=mask_out,
                            project_dir=project.project_dir,
                        )
                    )

                if proj_skipped > 0:
                    self.on_log(
                        f"   ⏭ Bỏ qua {proj_skipped} ảnh đã có kết quả trong '{project.name}'.",
                        "warning",
                    )

                if not jobs_to_run:
                    if batch_mode == "multi_folder" and write_report:
                        _write_project_report(
                            project=project,
                            model_name=model_name,
                            active_provider=active_provider,
                            output_mode=output_mode,
                            done_count=proj_done,
                            skipped_count=proj_skipped,
                            error_count=0,
                            elapsed_sec=time.time() - proj_start,
                            error_items=[],
                        )
                    continue

                # ── PIPELINE 3 TẦNG CHO THƯ MỤC HIỆN TẠI ─────────────────────
                # Hàng đợi ảnh đã giải mã sẵn trong RAM (Prefetch buffer lớn cho tốc độ tối đa)
                prefetch_cap = max(4, n_ai * 4 + n_io)
                loaded_queue: "queue.Queue[Optional[_LoadedImage]]" = queue.Queue(
                    maxsize=prefetch_cap
                )
                save_futures: List[Future] = []
                save_futures_lock = threading.Lock()
                # Giới hạn số ảnh đang chờ lưu đồng thời để không quá tải ổ đĩa
                save_sem = threading.Semaphore(max(4, n_io * 2))

                def _load_one(job: _ImageJob) -> _LoadedImage:
                    t0 = time.time()
                    try:
                        file_mb = job.img_path.stat().st_size / (1024 * 1024)
                        rgb_arr, exif_b, icc_b, dpi_v, exif_ori = _load_image_full_quality(
                            job.img_path, max_long_edge=max_long_edge
                        )
                        proxy_pil = _make_ai_proxy(rgb_arr)
                        h, w = rgb_arr.shape[:2]
                        return _LoadedImage(
                            job=job,
                            img_rgb=rgb_arr,
                            proxy_pil=proxy_pil,
                            exif_bytes=exif_b,
                            icc_profile=icc_b,
                            dpi=dpi_v,
                            orig_size=(w, h),
                            file_mb=file_mb,
                            load_elapsed=time.time() - t0,
                            exif_orientation=exif_ori,
                        )
                    except Exception as exc:
                        return _LoadedImage(
                            job=job,
                            img_rgb=np.empty((0, 0, 3), dtype=np.uint8),
                            proxy_pil=Image.new("RGB", (1, 1)),
                            exif_bytes=None,
                            icc_profile=None,
                            dpi=None,
                            orig_size=(0, 0),
                            file_mb=0.0,
                            load_elapsed=time.time() - t0,
                            error=exc,
                        )

                def _postprocess_and_save(
                    loaded: _LoadedImage,
                    mask_small_u8: np.ndarray,
                    ai_elapsed: float,
                ):
                    nonlocal done_count, error_count, proj_done, proj_errors
                    t_save0 = time.time()
                    job = loaded.job
                    try:
                        mask_full = _refine_mask_fullres(
                            img_rgb_full=loaded.img_rgb,
                            mask_small_u8=mask_small_u8,
                            sharp_edge=sharp_edge,
                            erode_px=erode_px,
                            model_name=model_name,
                        )

                        size_parts: List[str] = []

                        if output_mode in ("rgba", "both") and job.rgba_out_file:
                            rgba_img = _apply_complete_bg_removal(
                                loaded.img_rgb, mask_full
                            )
                            # Xoay ngược ảnh tách nền về đúng lưới pixel cảm biến gốc (W×H) theo EXIF Orientation gốc
                            # (giữ nguyên thẻ EXIF gốc để trình xem ảnh vẫn hiển thị đứng thẳng, đồng thời
                            # khớp 100% độ phân giải & từng pixel với ảnh gốc và mask trong Agisoft Metashape).
                            if loaded.exif_orientation != 1:
                                rgba_img = _inverse_exif_transpose_pil(
                                    rgba_img, loaded.exif_orientation
                                )
                            _save_png_atomic(
                                pil_img=rgba_img,
                                out_file=job.rgba_out_file,
                                compress_level=compress_level,
                                exif_bytes=loaded.exif_bytes,
                                icc_profile=loaded.icc_profile,
                                dpi=loaded.dpi,
                            )
                            out_mb = job.rgba_out_file.stat().st_size / (1024 * 1024)
                            size_parts.append(f"{job.rgba_out_file.name} ({out_mb:.1f}MB)")
                            del rgba_img

                        if output_mode in ("mask_bw", "both") and job.mask_out_file:
                            bw_img = _convert_mask_to_pure_bw(mask_full)
                            # Xoay ngược mask về đúng lưới pixel cảm biến gốc theo EXIF Orientation (1..8)
                            # để Agisoft Metashape khớp 100% độ phân giải & vị trí từng pixel trên ảnh ngang lẫn dọc.
                            if loaded.exif_orientation != 1:
                                bw_img = _inverse_exif_transpose_pil(
                                    bw_img, loaded.exif_orientation
                                )
                            _save_png_atomic(
                                pil_img=bw_img,
                                out_file=job.mask_out_file,
                                compress_level=compress_level,
                            )
                            out_kb = job.mask_out_file.stat().st_size / 1024
                            size_parts.append(f"{job.mask_out_file.name} ({out_kb:.0f}KB)")
                            del bw_img

                        total_img_t = loaded.load_elapsed + ai_elapsed + (time.time() - t_save0)
                        w, h = loaded.orig_size
                        with stats_lock:
                            done_count += 1
                            proj_done += 1
                            processing_times.append(total_img_t)
                            cur_done = done_count
                            cur_proj_done = proj_done

                        self.on_log(
                            f"   ✅ [{cur_proj_done}/{proj_total}] {job.img_path.name} "
                            f"({w}×{h}) → {' + '.join(size_parts)} [{total_img_t:.2f}s]",
                            "success",
                        )
                        self._emit_progress(
                            cur_done, total_images, processing_times, global_start_time
                        )
                        self.on_project_progress(
                            proj_idx=proj_idx + 1,
                            total_projects=total_projects,
                            project_name=project.name,
                            proj_done=cur_proj_done,
                            proj_total=proj_total,
                        )
                    except Exception as exc:
                        with stats_lock:
                            error_count += 1
                            proj_errors += 1
                            proj_error_items.append(f"{job.img_path.name}: {exc}")
                            cur_done = done_count
                        self.on_log(
                            f"   ❌ Lỗi lưu '{job.img_path.name}': {exc}", "error"
                        )
                        self._emit_progress(
                            cur_done, total_images, processing_times, global_start_time
                        )
                    finally:
                        save_sem.release()

                def _producer_loop():
                    """Nộp các tác vụ đọc ảnh song song theo cửa sổ trượt để giữ thứ tự & đầy hàng đợi."""
                    window = max(2, min(n_io, 8))
                    pending: List[Future] = []
                    try:
                        for job in jobs_to_run:
                            if self._stop_event.is_set():
                                break
                            self._pause_event.wait()
                            if self._stop_event.is_set():
                                break

                            pending.append(loader_pool.submit(_load_one, job))
                            if len(pending) >= window:
                                loaded_item = pending.pop(0).result()
                                loaded_queue.put(loaded_item)

                        for fut in pending:
                            loaded_item = fut.result()
                            if self._stop_event.is_set():
                                continue
                            loaded_queue.put(loaded_item)
                    finally:
                        for _ in range(len(sessions)):
                            loaded_queue.put(None)

                def _ai_worker(session_obj):
                    nonlocal error_count, proj_errors
                    while True:
                        item = loaded_queue.get()
                        if item is None:
                            break
                        if self._stop_event.is_set():
                            continue
                        self._pause_event.wait()
                        if self._stop_event.is_set():
                            continue

                        if item.error is not None:
                            with stats_lock:
                                error_count += 1
                                proj_errors += 1
                                proj_error_items.append(
                                    f"{item.job.img_path.name}: {item.error}"
                                )
                            self.on_log(
                                f"   ❌ Lỗi đọc '{item.job.img_path.name}': {item.error}",
                                "error",
                            )
                            continue

                        t_ai0 = time.time()
                        try:
                            mask_small = self._run_ai_on_proxy(
                                proxy_pil=item.proxy_pil,
                                session=session_obj,
                                rembg_remove=rembg_remove,
                                model_name=model_name,
                                post_process_mask=post_process_mask,
                                use_alpha_matting=use_alpha_matting,
                                alpha_fg=alpha_fg,
                                alpha_bg=alpha_bg,
                                alpha_erode=alpha_erode,
                            )
                            ai_elapsed = time.time() - t_ai0
                            # Giải phóng proxy ngay sau khi suy luận xong
                            item.proxy_pil = None  # type: ignore

                            save_sem.acquire()
                            fut = saver_pool.submit(
                                _postprocess_and_save, item, mask_small, ai_elapsed
                            )
                            with save_futures_lock:
                                save_futures.append(fut)
                        except Exception as exc:
                            with stats_lock:
                                error_count += 1
                                proj_errors += 1
                                proj_error_items.append(
                                    f"{item.job.img_path.name}: {exc}"
                                )
                            self.on_log(
                                f"   ❌ Lỗi AI '{item.job.img_path.name}': {exc}",
                                "error",
                            )

                # Chạy đồng thời Producer + các AI Worker cho thư mục hiện tại
                prod_thread = threading.Thread(
                    target=_producer_loop, daemon=True, name="prefetch_producer"
                )
                ai_threads = [
                    threading.Thread(
                        target=_ai_worker,
                        args=(sess,),
                        daemon=True,
                        name=f"ai_worker_{i}",
                    )
                    for i, sess in enumerate(sessions)
                ]

                prod_thread.start()
                for t in ai_threads:
                    t.start()

                prod_thread.join()
                for t in ai_threads:
                    t.join()

                # Chờ tất cả file PNG của thư mục này ghi xong hoàn toàn trước khi báo cáo xong thư mục
                for fut in save_futures:
                    fut.result()

                proj_elapsed = time.time() - proj_start
                if batch_mode == "multi_folder":
                    if write_report and not self._stop_event.is_set():
                        _write_project_report(
                            project=project,
                            model_name=model_name,
                            active_provider=active_provider,
                            output_mode=output_mode,
                            done_count=proj_done,
                            skipped_count=proj_skipped,
                            error_count=proj_errors,
                            elapsed_sec=proj_elapsed,
                            error_items=proj_error_items,
                        )
                    processed_new = max(0, proj_done - proj_skipped)
                    rate = (processed_new / proj_elapsed) if proj_elapsed > 0 else 0.0
                    self.on_log(
                        f"🏁 Xong thư mục '{project.name}': {proj_done}/{proj_total} ảnh "
                        f"({proj_errors} lỗi, {proj_skipped} bỏ qua) trong {_format_eta(proj_elapsed)} "
                        f"({rate:.2f} ảnh/giây).",
                        "success" if proj_errors == 0 else "warning",
                    )

        finally:
            loader_pool.shutdown(wait=True, cancel_futures=True)
            saver_pool.shutdown(wait=True, cancel_futures=False)
            sessions.clear()

        elapsed_total = time.time() - global_start_time
        processed_total = max(0, done_count - skipped_count)
        overall_rate = (processed_total / elapsed_total) if elapsed_total > 0 else 0.0
        status_prefix = "⏹ Đã dừng!" if self._stop_event.is_set() else "🎉 Hoàn thành toàn bộ!"
        self.on_log("═" * 64, "info")
        self.on_log(
            f"{status_prefix} {done_count}/{total_images} ảnh "
            f"({total_projects} thư mục | {error_count} lỗi | {skipped_count} bỏ qua) "
            f"trong {_format_eta(elapsed_total)} — Tốc độ thực tế: {overall_rate:.2f} ảnh/giây.",
            "success" if error_count == 0 else "warning",
        )
        self.on_done(done_count, total_images, error_count)

    def _emit_progress(
        self,
        done: int,
        total: int,
        times: List[float],
        start_time: float,
        window: int = 20,
    ):
        percent = (done / total * 100.0) if total > 0 else 0.0
        elapsed = max(0.001, time.time() - start_time)
        # Dùng thông lượng thực tế (throughput = ảnh/giây kể cả song song!) để tính ETA chính xác!
        processed_new = len(times)
        if processed_new > 0:
            avg_sec_per_img = elapsed / processed_new
            throughput = processed_new / elapsed
        else:
            avg_sec_per_img = 0.0
            throughput = 0.0

        remaining = max(0, total - done)
        eta_seconds = (avg_sec_per_img * remaining) if processed_new > 0 else float("inf")

        self.on_progress(
            done=done,
            total=total,
            percent=percent,
            speed=avg_sec_per_img,
            eta=_format_eta(eta_seconds),
            throughput=throughput,
        )
# === KẾT THÚC FILE core/processor.py ===
