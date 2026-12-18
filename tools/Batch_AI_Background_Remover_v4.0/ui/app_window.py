"""
ui/app_window.py
================
Giao diện CustomTkinter Dark Mode v4.0 — High-Performance Multi-Folder & Lossless Edition:
- Chế độ chạy liên tục nhiều thư mục (Multi-Folder Batch):
  Chọn 1 thư mục gốc chứa nhiều thư mục theo tên sản phẩm/bộ ảnh; tool tự động dò
  thư mục ảnh bên trong từng thư mục, chạy liên tục theo thứ tự tên, tách nền + tạo
  mask đen trắng + xuất file tóm tắt kết quả ngay bên trong từng thư mục đó.
- Chế độ 1 thư mục truyền thống (Single Folder) vẫn được giữ nguyên song song.
- Hiển thị tiến độ kép (Tổng thể + Thư mục hiện tại), nhận diện GPU/CPU tự động,
  và cho phép tùy chỉnh số luồng AI / Đọc-Lưu để tối ưu tối đa tốc độ trên máy cấu hình cao.
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import List, Optional

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import customtkinter as ctk

from core.processor import (
    KNOWN_SOURCE_IMAGE_DIRS,
    MODEL_DISPLAY_NAMES,
    MODEL_MAP,
    OUTPUT_MODE_DISPLAY_NAMES,
    BatchProcessor,
    ProjectTask,
    _collect_images,
    _resolve_single_source_dir,
    _trim_memory,
    detect_hardware,
    discover_project_folders,
)

try:
    import psutil as _psutil
    _HAS_PSUTIL = True
except ImportError:
    _psutil = None  # type: ignore
    _HAS_PSUTIL = False

# ── Thiết lập theme toàn cục ──────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

CLR_BG_MAIN = "#0f1117"
CLR_BG_CARD = "#1a1d27"
CLR_BG_CARD2 = "#1e2130"
CLR_ACCENT = "#4f8ef7"
CLR_ACCENT2 = "#7c5ef7"
CLR_SUCCESS = "#2ecc71"
CLR_WARNING = "#f39c12"
CLR_ERROR = "#e74c3c"
CLR_TEXT = "#e8eaf0"
CLR_TEXT_DIM = "#8b92a9"
CLR_BORDER = "#2a2d3e"

_MAX_LOG_LINES = 2000
_LOG_TRIM_TO = 1400
LBL_WIDTH = 220

BATCH_MODE_MULTI = "📂 Hàng loạt nhiều thư mục (Tự động)"
BATCH_MODE_SINGLE = "📁 Một thư mục đơn (Input → Output)"


class AppWindow(ctk.CTk):
    """Cửa sổ chính của ứng dụng Batch AI Background Remover v4.0."""

    def __init__(self):
        super().__init__()

        self.title("Batch AI Background Remover v4.0 — High-Performance Multi-Folder Edition")
        self.geometry("1140x920")
        self.minsize(980, 760)
        self.configure(fg_color=CLR_BG_MAIN)

        try:
            self.iconbitmap(Path(_ROOT_DIR) / "assets" / "icon.ico")
        except Exception:
            pass

        self._hw = detect_hardware()
        self._input_folder: str = ""
        self._output_folder: str = ""
        self._discovered_projects: List[ProjectTask] = []
        self._paused: bool = False
        self._processor: Optional[BatchProcessor] = None

        self._build_ui()
        self._on_batch_mode_changed(self._batch_mode_var.get())
        self._on_model_changed(self._model_var.get())
        self._on_output_mode_changed(self._output_mode_var.get())

        if _HAS_PSUTIL:
            self.after(500, self._poll_ram_usage)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ══════════════════════════════════════════════════════════════════════════
    # XÂY DỰNG GIAO DIỆN
    # ══════════════════════════════════════════════════════════════════════════

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._build_header()

        body = ctk.CTkScrollableFrame(
            self,
            fg_color=CLR_BG_MAIN,
            scrollbar_button_color=CLR_BORDER,
            scrollbar_button_hover_color=CLR_ACCENT,
        )
        body.grid(row=1, column=0, sticky="nsew", padx=0, pady=0)
        body.grid_columnconfigure(0, weight=1)

        self._build_path_section(body, 0)
        self._build_ai_section(body, 1)
        self._build_output_section(body, 2)
        self._build_control_section(body, 3)
        self._build_log_section(body, 4)

    def _build_header(self):
        header = ctk.CTkFrame(self, fg_color=CLR_BG_CARD, corner_radius=0, height=74)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(0, weight=1)
        header.grid_propagate(False)

        inner = ctk.CTkFrame(header, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=20)

        left_box = ctk.CTkFrame(inner, fg_color="transparent")
        left_box.pack(side="left", pady=12)

        ctk.CTkLabel(
            left_box,
            text="⚡  Batch AI Background Remover",
            font=ctk.CTkFont(family="Segoe UI", size=21, weight="bold"),
            text_color=CLR_TEXT,
        ).pack(side="left", padx=(0, 12))

        ctk.CTkLabel(
            left_box,
            text="v4.0  •  Multi-Folder & High-Performance Lossless",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=CLR_SUCCESS,
        ).pack(side="left", pady=(4, 0))

        # Badge hiển thị cấu hình phần cứng nhận diện được (kèm tên card rời thật)
        if self._hw.is_gpu:
            prov_short = self._hw.best_provider.replace("ExecutionProvider", "")
            if prov_short == "Dml":
                prov_short = "DirectML"
            gpu_label = (
                f"{self._hw.gpu_name} ({prov_short})"
                if self._hw.gpu_name
                else prov_short
            )
            hw_tag = f"🚀 GPU: {gpu_label}"
        else:
            hw_tag = f"⚡ CPU: {self._hw.cpu_cores} luồng"
        cv_tag = "OpenCV SIMD" if self._hw.has_cv2 else "NumPy"
        hw_badge_text = f"{hw_tag}  |  RAM: {self._hw.ram_gb:.0f} GB  |  {cv_tag}"

        badge = ctk.CTkLabel(
            inner,
            text=hw_badge_text,
            font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
            text_color=CLR_SUCCESS if self._hw.is_gpu else CLR_ACCENT,
            fg_color=CLR_BG_CARD2,
            corner_radius=8,
            padx=12,
            pady=6,
        )
        badge.pack(side="right", pady=18)

    def _section_card(self, parent, title: str, row: int) -> ctk.CTkFrame:
        outer = ctk.CTkFrame(parent, fg_color="transparent")
        outer.grid(row=row, column=0, sticky="ew", padx=16, pady=(12, 0))
        outer.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            outer,
            text=title,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=CLR_ACCENT,
        ).grid(row=0, column=0, sticky="w", pady=(0, 6))

        card = ctk.CTkFrame(
            outer,
            fg_color=CLR_BG_CARD,
            corner_radius=12,
            border_width=1,
            border_color=CLR_BORDER,
        )
        card.grid(row=1, column=0, sticky="ew")
        card.grid_columnconfigure(0, weight=1)
        return card

    # ──────────────────────────────────────────────────────────────────────────
    def _build_path_section(self, parent, row: int):
        card = self._section_card(parent, "📁  Chế Độ Chạy & Đường Dẫn Thư Mục", row)

        # Hàng 0: Chọn chế độ chạy (Multi-Folder vs Single-Folder)
        mode_row = ctk.CTkFrame(card, fg_color="transparent")
        mode_row.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 6))
        mode_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            mode_row,
            text="Chế độ duyệt thư mục:",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=CLR_ACCENT,
            width=LBL_WIDTH,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self._batch_mode_var = ctk.StringVar(value=BATCH_MODE_MULTI)
        self._batch_mode_btn = ctk.CTkSegmentedButton(
            mode_row,
            values=[BATCH_MODE_MULTI, BATCH_MODE_SINGLE],
            variable=self._batch_mode_var,
            font=ctk.CTkFont(size=12, weight="bold"),
            selected_color=CLR_ACCENT,
            selected_hover_color="#3a7be0",
            unselected_color=CLR_BG_CARD2,
            unselected_hover_color=CLR_BORDER,
            text_color=CLR_TEXT,
            height=36,
            command=self._on_batch_mode_changed,
        )
        self._batch_mode_btn.grid(row=0, column=1, sticky="ew", padx=(8, 0))

        self._batch_mode_hint = ctk.CTkLabel(
            mode_row,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=CLR_SUCCESS,
            anchor="w",
        )
        self._batch_mode_hint.grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(4, 2))

        # Hàng 1: Đường dẫn thư mục nguồn / thư mục gốc
        input_row = ctk.CTkFrame(card, fg_color="transparent")
        input_row.grid(row=1, column=0, sticky="ew", padx=16, pady=(6, 4))
        input_row.grid_columnconfigure(1, weight=1)

        self._lbl_input = ctk.CTkLabel(
            input_row,
            text="Thư mục gốc (Root Folder):",
            font=ctk.CTkFont(size=13),
            text_color=CLR_TEXT,
            width=LBL_WIDTH,
            anchor="w",
        )
        self._lbl_input.grid(row=0, column=0, sticky="w")

        self._input_entry = ctk.CTkEntry(
            input_row,
            placeholder_text="Chọn thư mục gốc chứa nhiều thư mục con theo tên sản phẩm...",
            font=ctk.CTkFont(size=12),
            fg_color=CLR_BG_CARD2,
            border_color=CLR_BORDER,
            text_color=CLR_TEXT,
            height=36,
        )
        self._input_entry.grid(row=0, column=1, sticky="ew", padx=(8, 8))

        in_btn_frame = ctk.CTkFrame(input_row, fg_color="transparent")
        in_btn_frame.grid(row=0, column=2)

        self._btn_browse_in = ctk.CTkButton(
            in_btn_frame,
            text="Duyệt...",
            width=88,
            height=36,
            font=ctk.CTkFont(size=12),
            fg_color=CLR_ACCENT,
            hover_color="#3a7be0",
            corner_radius=8,
            command=self._browse_input,
        )
        self._btn_browse_in.pack(side="left", padx=(0, 6))

        self._btn_rescan = ctk.CTkButton(
            in_btn_frame,
            text="🔄 Quét lại",
            width=84,
            height=36,
            font=ctk.CTkFont(size=12),
            fg_color=CLR_BG_CARD2,
            hover_color=CLR_BORDER,
            border_width=1,
            border_color=CLR_BORDER,
            corner_radius=8,
            command=self._trigger_scan,
        )
        self._btn_rescan.pack(side="left", padx=(0, 6))

        self._btn_open_in = ctk.CTkButton(
            in_btn_frame,
            text="📂 Mở",
            width=64,
            height=36,
            font=ctk.CTkFont(size=12),
            fg_color=CLR_BG_CARD2,
            hover_color=CLR_BORDER,
            border_width=1,
            border_color=CLR_BORDER,
            corner_radius=8,
            command=self._open_input_folder,
        )
        self._btn_open_in.pack(side="left")

        self._input_count_label = ctk.CTkLabel(
            input_row,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=CLR_TEXT_DIM,
            anchor="w",
            justify="left",
        )
        self._input_count_label.grid(
            row=1, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=(4, 2)
        )

        # Hàng 2: Đường dẫn thư mục đích (chỉ hiện ở Single-Folder)
        self._out_row = ctk.CTkFrame(card, fg_color="transparent")
        self._out_row.grid(row=2, column=0, sticky="ew", padx=16, pady=(6, 6))
        self._out_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            self._out_row,
            text="Thư mục đích (Output):",
            font=ctk.CTkFont(size=13),
            text_color=CLR_TEXT,
            width=LBL_WIDTH,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self._output_entry = ctk.CTkEntry(
            self._out_row,
            placeholder_text="Chọn thư mục cha lưu 'tach_nen/' và 'mask/' (VD: thư mục sản phẩm)...",
            font=ctk.CTkFont(size=12),
            fg_color=CLR_BG_CARD2,
            border_color=CLR_BORDER,
            text_color=CLR_TEXT,
            height=36,
        )
        self._output_entry.grid(row=0, column=1, sticky="ew", padx=(8, 8))

        out_btn_frame = ctk.CTkFrame(self._out_row, fg_color="transparent")
        out_btn_frame.grid(row=0, column=2)

        self._btn_browse_out = ctk.CTkButton(
            out_btn_frame,
            text="Duyệt...",
            width=88,
            height=36,
            font=ctk.CTkFont(size=12),
            fg_color=CLR_ACCENT,
            hover_color="#3a7be0",
            corner_radius=8,
            command=self._browse_output,
        )
        self._btn_browse_out.pack(side="left", padx=(0, 6))

        self._btn_open_out = ctk.CTkButton(
            out_btn_frame,
            text="📂 Mở",
            width=68,
            height=36,
            font=ctk.CTkFont(size=12),
            fg_color=CLR_BG_CARD2,
            hover_color=CLR_BORDER,
            border_width=1,
            border_color=CLR_BORDER,
            corner_radius=8,
            command=self._open_output_folder,
        )
        self._btn_open_out.pack(side="left")

        # Hàng 3: Tùy chọn tên 2 thư mục kết quả tách biệt (hiện ở cả 2 chế độ)
        self._multi_opts_frame = ctk.CTkFrame(card, fg_color=CLR_BG_CARD2, corner_radius=8)
        self._multi_opts_frame.grid(row=3, column=0, sticky="ew", padx=16, pady=(6, 14))
        self._multi_opts_frame.grid_columnconfigure(1, weight=1)
        self._multi_opts_frame.grid_columnconfigure(3, weight=1)

        ctk.CTkLabel(
            self._multi_opts_frame,
            text="Thư mục ảnh tách nền:",
            font=ctk.CTkFont(size=12),
            text_color=CLR_TEXT,
        ).grid(row=0, column=0, sticky="w", padx=(12, 6), pady=(10, 8))

        self._rgba_dir_entry = ctk.CTkEntry(
            self._multi_opts_frame,
            font=ctk.CTkFont(size=12),
            fg_color=CLR_BG_CARD,
            border_color=CLR_BORDER,
            text_color=CLR_SUCCESS,
            height=32,
            width=150,
        )
        self._rgba_dir_entry.insert(0, "tach_nen")
        self._rgba_dir_entry.grid(row=0, column=1, sticky="ew", padx=(0, 16), pady=(10, 8))

        ctk.CTkLabel(
            self._multi_opts_frame,
            text="Thư mục Mask Đen Trắng:",
            font=ctk.CTkFont(size=12),
            text_color=CLR_TEXT,
        ).grid(row=0, column=2, sticky="w", padx=(6, 6), pady=(10, 8))

        self._mask_dir_entry = ctk.CTkEntry(
            self._multi_opts_frame,
            font=ctk.CTkFont(size=12),
            fg_color=CLR_BG_CARD,
            border_color=CLR_BORDER,
            text_color=CLR_ACCENT,
            height=32,
            width=150,
        )
        self._mask_dir_entry.insert(0, "mask")
        self._mask_dir_entry.grid(row=0, column=3, sticky="ew", padx=(0, 12), pady=(10, 8))

        self._write_report_var = ctk.BooleanVar(value=True)
        self._write_report_check = ctk.CTkCheckBox(
            self._multi_opts_frame,
            text="Tự động tạo file báo cáo kết quả 'ket_qua_xu_ly.txt' bên trong từng thư mục sản phẩm",
            variable=self._write_report_var,
            font=ctk.CTkFont(size=12),
            text_color=CLR_TEXT_DIM,
            checkmark_color=CLR_BG_MAIN,
            fg_color=CLR_ACCENT,
        )
        self._write_report_check.grid(
            row=1, column=0, columnspan=4, sticky="w", padx=12, pady=(0, 10)
        )

    # ──────────────────────────────────────────────────────────────────────────
    def _build_ai_section(self, parent, row: int):
        card = self._section_card(
            parent, "🤖  Cấu Hình AI & Khớp Viền 100% Độ Phân Giải Gốc", row
        )

        model_row = ctk.CTkFrame(card, fg_color="transparent")
        model_row.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 4))
        model_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            model_row,
            text="Mô hình AI:",
            font=ctk.CTkFont(size=13),
            text_color=CLR_TEXT,
            width=LBL_WIDTH,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self._model_var = ctk.StringVar(value=MODEL_DISPLAY_NAMES[0])
        self._model_dropdown = ctk.CTkOptionMenu(
            model_row,
            variable=self._model_var,
            values=MODEL_DISPLAY_NAMES,
            font=ctk.CTkFont(size=12),
            fg_color=CLR_BG_CARD2,
            button_color=CLR_ACCENT,
            button_hover_color="#3a7be0",
            dropdown_fg_color=CLR_BG_CARD,
            dropdown_hover_color=CLR_BG_CARD2,
            text_color=CLR_TEXT,
            dropdown_text_color=CLR_TEXT,
            height=36,
            corner_radius=8,
            command=self._on_model_changed,
        )
        self._model_dropdown.grid(row=0, column=1, sticky="ew", padx=(8, 0))

        self._model_hint_label = ctk.CTkLabel(
            model_row,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=CLR_SUCCESS,
            anchor="w",
        )
        self._model_hint_label.grid(
            row=1, column=1, sticky="w", padx=(8, 0), pady=(4, 2)
        )

        # Full-Res Guided Filter
        sharp_row = ctk.CTkFrame(card, fg_color="transparent")
        sharp_row.grid(row=1, column=0, sticky="ew", padx=16, pady=(6, 4))
        sharp_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            sharp_row,
            text="Khớp viền 100% ảnh gốc:",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=CLR_SUCCESS,
            width=LBL_WIDTH,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self._sharp_edge_var = ctk.BooleanVar(value=True)
        self._sharp_switch = ctk.CTkSwitch(
            sharp_row,
            text="Full-Resolution Fast Guided Filter (Bám chính xác từng pixel viền trên ảnh gốc 24MP–60MP)",
            variable=self._sharp_edge_var,
            font=ctk.CTkFont(size=12),
            text_color=CLR_TEXT,
            progress_color=CLR_SUCCESS,
            button_color=CLR_TEXT,
        )
        self._sharp_switch.grid(row=0, column=1, sticky="w", padx=(8, 0))

        # Thanh trượt Độ gọt viền (Erode px)
        erode_row = ctk.CTkFrame(card, fg_color="transparent")
        erode_row.grid(row=2, column=0, sticky="ew", padx=16, pady=(2, 8))
        erode_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            erode_row,
            text="Độ gọt viền trắng (Erode px):",
            font=ctk.CTkFont(size=13),
            text_color=CLR_TEXT,
            width=LBL_WIDTH,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self._erode_px_var = ctk.IntVar(value=1)
        self._erode_px_label = ctk.CTkLabel(
            erode_row,
            text="1 px (Gọt nhẹ - Khuyên dùng)",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=CLR_ACCENT,
            width=185,
            anchor="w",
        )
        self._erode_px_label.grid(row=0, column=2, padx=(8, 0))

        self._erode_slider = ctk.CTkSlider(
            erode_row,
            from_=0,
            to=5,
            number_of_steps=5,
            variable=self._erode_px_var,
            progress_color=CLR_ACCENT,
            button_color=CLR_TEXT,
            height=16,
            command=self._update_erode_label,
        )
        self._erode_slider.grid(row=0, column=1, sticky="ew", padx=(8, 8))

        # Alpha Matting toggle
        alpha_row = ctk.CTkFrame(card, fg_color="transparent")
        alpha_row.grid(row=3, column=0, sticky="ew", padx=16, pady=(2, 12))
        alpha_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            alpha_row,
            text="Alpha Matting (Tóc tơ mảnh):",
            font=ctk.CTkFont(size=13),
            text_color=CLR_TEXT_DIM,
            width=LBL_WIDTH,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self._alpha_var = ctk.BooleanVar(value=False)
        self._alpha_switch = ctk.CTkSwitch(
            alpha_row,
            text="Dùng pymatting (Nên TẮT với ảnh sản phẩm/đồ vật để viền sắc nét & chạy nhanh hơn)",
            variable=self._alpha_var,
            font=ctk.CTkFont(size=12),
            text_color=CLR_TEXT_DIM,
            progress_color=CLR_ACCENT2,
            button_color=CLR_TEXT,
            command=self._toggle_alpha_params,
        )
        self._alpha_switch.grid(row=0, column=1, sticky="w", padx=(8, 0))

        self._alpha_params_frame = ctk.CTkFrame(
            card, fg_color=CLR_BG_CARD2, corner_radius=8
        )
        for param_label, attr_name, default_val, min_v, max_v in [
            ("Foreground Threshold:", "_am_fg_var", 240, 0, 255),
            ("Background Threshold:", "_am_bg_var", 10, 0, 255),
            ("Erode Size:", "_am_erode_var", 10, 0, 40),
        ]:
            p_row = ctk.CTkFrame(self._alpha_params_frame, fg_color="transparent")
            p_row.pack(fill="x", padx=12, pady=4)
            p_row.grid_columnconfigure(1, weight=1)

            ctk.CTkLabel(
                p_row,
                text=param_label,
                font=ctk.CTkFont(size=11),
                text_color=CLR_TEXT_DIM,
                width=180,
                anchor="w",
            ).grid(row=0, column=0, sticky="w")

            var = ctk.IntVar(value=default_val)
            setattr(self, attr_name, var)

            ctk.CTkLabel(
                p_row,
                textvariable=var,
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color=CLR_ACCENT,
                width=34,
            ).grid(row=0, column=2, padx=(8, 0))

            ctk.CTkSlider(
                p_row,
                from_=min_v,
                to=max_v,
                variable=var,
                progress_color=CLR_ACCENT2,
                button_color=CLR_TEXT,
                height=16,
            ).grid(row=0, column=1, sticky="ew", padx=(8, 8))

        self._post_process_var = ctk.BooleanVar(value=False)

    # ──────────────────────────────────────────────────────────────────────────
    def _build_output_section(self, parent, row: int):
        card = self._section_card(
            parent, "⚙️  Đầu Ra Lossless (100% Chất Lượng Gốc) & Tăng Tốc Đa Luồng", row
        )
        card.grid_columnconfigure(0, weight=1)

        # Hàng 0: Chế độ đầu ra
        mode_row = ctk.CTkFrame(card, fg_color="transparent")
        mode_row.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 6))
        mode_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            mode_row,
            text="Loại file đầu ra:",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=CLR_ACCENT,
            width=LBL_WIDTH,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self._output_mode_var = ctk.StringVar(value=OUTPUT_MODE_DISPLAY_NAMES[0])
        self._output_mode_btn = ctk.CTkSegmentedButton(
            mode_row,
            values=OUTPUT_MODE_DISPLAY_NAMES,
            variable=self._output_mode_var,
            font=ctk.CTkFont(size=12, weight="bold"),
            selected_color=CLR_ACCENT,
            selected_hover_color="#3a7be0",
            unselected_color=CLR_BG_CARD2,
            unselected_hover_color=CLR_BORDER,
            text_color=CLR_TEXT,
            height=36,
            command=self._on_output_mode_changed,
        )
        self._output_mode_btn.grid(row=0, column=1, sticky="ew", padx=(8, 0))

        self._output_mode_hint = ctk.CTkLabel(
            mode_row,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=CLR_SUCCESS,
            anchor="w",
        )
        self._output_mode_hint.grid(
            row=1, column=1, sticky="w", padx=(8, 0), pady=(4, 2)
        )

        # Hàng 1: Tăng tốc đa luồng & phần cứng (AI Workers, I/O Threads, Device)
        perf_frame = ctk.CTkFrame(card, fg_color=CLR_BG_CARD2, corner_radius=8)
        perf_frame.grid(row=1, column=0, sticky="ew", padx=16, pady=(6, 8))
        perf_frame.grid_columnconfigure((1, 3, 5), weight=1)

        ctk.CTkLabel(
            perf_frame,
            text="⚡ Luồng AI:",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=CLR_TEXT,
        ).grid(row=0, column=0, sticky="w", padx=(12, 6), pady=10)

        ai_auto_label = f"Tự động ({self._hw.recommended_ai_workers})"
        self._ai_workers_var = ctk.StringVar(value=ai_auto_label)
        self._ai_workers_menu = ctk.CTkOptionMenu(
            perf_frame,
            variable=self._ai_workers_var,
            values=[ai_auto_label, "1", "2", "3", "4", "6"],
            font=ctk.CTkFont(size=12),
            fg_color=CLR_BG_CARD,
            button_color=CLR_ACCENT,
            dropdown_fg_color=CLR_BG_CARD,
            text_color=CLR_TEXT,
            height=32,
        )
        self._ai_workers_menu.grid(row=0, column=1, sticky="ew", padx=(0, 14), pady=10)

        ctk.CTkLabel(
            perf_frame,
            text="💾 Luồng Đọc/Lưu:",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=CLR_TEXT,
        ).grid(row=0, column=2, sticky="w", padx=(6, 6), pady=10)

        io_auto_label = f"Tự động ({self._hw.recommended_io_workers})"
        self._io_workers_var = ctk.StringVar(value=io_auto_label)
        self._io_workers_menu = ctk.CTkOptionMenu(
            perf_frame,
            variable=self._io_workers_var,
            values=[io_auto_label, "2", "4", "6", "8", "12", "16"],
            font=ctk.CTkFont(size=12),
            fg_color=CLR_BG_CARD,
            button_color=CLR_ACCENT,
            dropdown_fg_color=CLR_BG_CARD,
            text_color=CLR_TEXT,
            height=32,
        )
        self._io_workers_menu.grid(row=0, column=3, sticky="ew", padx=(0, 14), pady=10)

        ctk.CTkLabel(
            perf_frame,
            text="🖥 Thiết bị:",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=CLR_TEXT,
        ).grid(row=0, column=4, sticky="w", padx=(6, 6), pady=10)

        self._device_var = ctk.StringVar(value="Tự động (Ưu tiên GPU)")
        self._device_menu = ctk.CTkOptionMenu(
            perf_frame,
            variable=self._device_var,
            values=["Tự động (Ưu tiên GPU)", "Chỉ CPU"],
            font=ctk.CTkFont(size=12),
            fg_color=CLR_BG_CARD,
            button_color=CLR_ACCENT2,
            dropdown_fg_color=CLR_BG_CARD,
            text_color=CLR_TEXT,
            height=32,
        )
        self._device_menu.grid(row=0, column=5, sticky="ew", padx=(0, 12), pady=10)

        # Hàng 2: Mức nén PNG (Mặc định 1 = Siêu nhanh + 100% Lossless!)
        comp_row = ctk.CTkFrame(card, fg_color="transparent")
        comp_row.grid(row=2, column=0, sticky="ew", padx=16, pady=(6, 8))
        comp_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            comp_row,
            text="Mức nén PNG (100% Lossless):",
            font=ctk.CTkFont(size=13),
            text_color=CLR_TEXT,
            width=LBL_WIDTH,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self._compress_var = ctk.IntVar(value=1)
        self._compress_label = ctk.CTkLabel(
            comp_row,
            text="1  (Siêu nhanh – 100% Nguyên chất lượng)",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=CLR_SUCCESS,
            width=245,
            anchor="w",
        )
        self._compress_label.grid(row=0, column=2, padx=(8, 0))

        self._comp_slider = ctk.CTkSlider(
            comp_row,
            from_=0,
            to=9,
            number_of_steps=9,
            variable=self._compress_var,
            progress_color=CLR_SUCCESS,
            button_color=CLR_TEXT,
            height=16,
            command=self._update_compress_label,
        )
        self._comp_slider.grid(row=0, column=1, sticky="ew", padx=(8, 8))

        # Hàng 3: Giới hạn cạnh dài (Mặc định TẮT để giữ 100% độ phân giải gốc)
        resize_row = ctk.CTkFrame(card, fg_color="transparent")
        resize_row.grid(row=3, column=0, sticky="ew", padx=16, pady=(4, 8))
        resize_row.grid_columnconfigure(2, weight=1)

        self._resize_var = ctk.BooleanVar(value=False)
        self._resize_check = ctk.CTkCheckBox(
            resize_row,
            text="Giới hạn cạnh dài ảnh xuất ra:",
            variable=self._resize_var,
            font=ctk.CTkFont(size=13),
            text_color=CLR_TEXT,
            checkmark_color=CLR_BG_MAIN,
            fg_color=CLR_ACCENT,
            hover_color="#3a7be0",
            command=self._toggle_resize,
        )
        self._resize_check.grid(row=0, column=0, sticky="w")

        self._max_edge_options = [
            "2048 px",
            "3000 px",
            "4000 px",
            "5000 px",
            "Giữ nguyên gốc",
        ]
        self._max_edge_var = ctk.StringVar(value="Giữ nguyên gốc")
        self._max_edge_menu = ctk.CTkOptionMenu(
            resize_row,
            variable=self._max_edge_var,
            values=self._max_edge_options,
            font=ctk.CTkFont(size=12),
            fg_color=CLR_BG_CARD2,
            button_color=CLR_ACCENT,
            button_hover_color="#3a7be0",
            dropdown_fg_color=CLR_BG_CARD,
            text_color=CLR_TEXT,
            dropdown_text_color=CLR_TEXT,
            height=34,
            width=150,
            state="disabled",
        )
        self._max_edge_menu.grid(row=0, column=1, padx=(12, 12))

        ctk.CTkLabel(
            resize_row,
            text="(Mặc định TẮT: Giữ nguyên 100% độ phân giải, pixel vật thể, EXIF & ICC Profile gốc)",
            font=ctk.CTkFont(size=11),
            text_color=CLR_SUCCESS,
        ).grid(row=0, column=2, sticky="w")

        # Hàng 4: Bỏ qua ảnh đã xử lý
        skip_row = ctk.CTkFrame(card, fg_color="transparent")
        skip_row.grid(row=4, column=0, sticky="ew", padx=16, pady=(4, 14))

        self._skip_var = ctk.BooleanVar(value=True)
        self._skip_check = ctk.CTkCheckBox(
            skip_row,
            text="Bỏ qua ảnh đã xử lý (Resume Mode) — BỎ TÍCH ô này nếu muốn chạy ghi đè lại toàn bộ",
            variable=self._skip_var,
            font=ctk.CTkFont(size=13),
            text_color=CLR_TEXT,
            checkmark_color=CLR_BG_MAIN,
            fg_color=CLR_SUCCESS,
            hover_color="#27ae60",
        )
        self._skip_check.pack(anchor="w")

    # ──────────────────────────────────────────────────────────────────────────
    def _build_control_section(self, parent, row: int):
        card = self._section_card(parent, "▶  Điều Khiển & Tiến Độ Xử Lý Liên Tục", row)
        card.grid_columnconfigure(0, weight=1)

        btn_frame = ctk.CTkFrame(card, fg_color="transparent")
        btn_frame.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 10))

        btn_cfg = dict(
            height=42, corner_radius=10, font=ctk.CTkFont(size=14, weight="bold")
        )

        self._btn_start = ctk.CTkButton(
            btn_frame,
            text="▶  Bắt Đầu Chạy Hàng Loạt",
            fg_color="#27ae60",
            hover_color="#1e8449",
            command=self._on_start,
            **btn_cfg,
        )
        self._btn_start.pack(side="left", padx=(0, 10), expand=True, fill="x")

        self._btn_pause = ctk.CTkButton(
            btn_frame,
            text="⏸  Tạm Dừng",
            fg_color=CLR_WARNING,
            hover_color="#d68910",
            command=self._on_pause_resume,
            state="disabled",
            **btn_cfg,
        )
        self._btn_pause.pack(side="left", padx=(0, 10), expand=True, fill="x")

        self._btn_stop = ctk.CTkButton(
            btn_frame,
            text="⏹  Dừng Hẳn",
            fg_color=CLR_ERROR,
            hover_color="#cb4335",
            command=self._on_stop,
            state="disabled",
            **btn_cfg,
        )
        self._btn_stop.pack(side="left", expand=True, fill="x")

        # Thanh tiến độ thư mục hiện tại (hiện khi chạy Multi-Folder)
        self._proj_prog_frame = ctk.CTkFrame(card, fg_color="transparent")
        self._proj_prog_frame.grid(row=1, column=0, sticky="ew", padx=16, pady=(2, 4))
        self._proj_prog_frame.grid_columnconfigure(0, weight=1)

        self._lbl_current_proj = ctk.CTkLabel(
            self._proj_prog_frame,
            text="📂 Thư mục đang chạy: —",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=CLR_ACCENT,
            anchor="w",
        )
        self._lbl_current_proj.grid(row=0, column=0, sticky="w", pady=(0, 3))

        self._proj_progress_bar = ctk.CTkProgressBar(
            self._proj_prog_frame,
            height=12,
            corner_radius=6,
            progress_color=CLR_ACCENT2,
            fg_color=CLR_BG_CARD2,
        )
        self._proj_progress_bar.set(0)
        self._proj_progress_bar.grid(row=1, column=0, sticky="ew")

        # Thanh tiến độ tổng thể
        prog_frame = ctk.CTkFrame(card, fg_color="transparent")
        prog_frame.grid(row=2, column=0, sticky="ew", padx=16, pady=(4, 4))
        prog_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            prog_frame,
            text="📊 Tiến độ tổng thể (Tất cả thư mục):",
            font=ctk.CTkFont(size=11),
            text_color=CLR_TEXT_DIM,
            anchor="w",
        ).grid(row=0, column=0, sticky="w", pady=(0, 3))

        self._progress_bar = ctk.CTkProgressBar(
            prog_frame,
            height=18,
            corner_radius=9,
            progress_color=CLR_ACCENT,
            fg_color=CLR_BG_CARD2,
        )
        self._progress_bar.set(0)
        self._progress_bar.grid(row=1, column=0, sticky="ew")

        stats_frame = ctk.CTkFrame(card, fg_color="transparent")
        stats_frame.grid(row=3, column=0, sticky="ew", padx=16, pady=(4, 8))
        stats_frame.grid_columnconfigure((0, 1, 2, 3), weight=1)

        def stat_pair(parent_f, col, icon, label_attr):
            f = ctk.CTkFrame(parent_f, fg_color=CLR_BG_CARD2, corner_radius=8)
            f.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 6, 0))
            ctk.CTkLabel(f, text=icon, font=ctk.CTkFont(size=18)).pack(pady=(6, 0))
            lbl = ctk.CTkLabel(
                f,
                text="—",
                font=ctk.CTkFont(size=12, weight="bold"),
                text_color=CLR_TEXT,
            )
            lbl.pack(pady=(0, 6))
            setattr(self, label_attr, lbl)

        stat_pair(stats_frame, 0, "📊", "_lbl_count")
        stat_pair(stats_frame, 1, "💯", "_lbl_percent")
        stat_pair(stats_frame, 2, "⚡", "_lbl_speed")
        stat_pair(stats_frame, 3, "⏱", "_lbl_eta")

        if _HAS_PSUTIL:
            self._ram_frame = ctk.CTkFrame(
                card, fg_color=CLR_BG_CARD2, corner_radius=8
            )
            self._ram_frame.grid(row=4, column=0, sticky="ew", padx=16, pady=(2, 14))
            self._ram_frame.grid_columnconfigure(1, weight=1)

            ctk.CTkLabel(
                self._ram_frame,
                text="💾 Tài nguyên RAM:",
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color=CLR_TEXT_DIM,
            ).grid(row=0, column=0, padx=(12, 8), pady=8, sticky="w")

            self._lbl_ram = ctk.CTkLabel(
                self._ram_frame,
                text="Đang đo...",
                font=ctk.CTkFont(family="Consolas", size=11),
                text_color=CLR_ACCENT,
                anchor="w",
            )
            self._lbl_ram.grid(row=0, column=1, padx=(0, 10), pady=8, sticky="ew")

            self._ram_bar = ctk.CTkProgressBar(
                self._ram_frame,
                width=140,
                height=10,
                corner_radius=5,
                progress_color=CLR_SUCCESS,
                fg_color=CLR_BG_MAIN,
            )
            self._ram_bar.set(0)
            self._ram_bar.grid(row=0, column=2, padx=(0, 10), pady=8)

            ctk.CTkButton(
                self._ram_frame,
                text="🧹 Dọn RAM",
                width=90,
                height=26,
                font=ctk.CTkFont(size=11),
                fg_color=CLR_BORDER,
                hover_color="#3a3d50",
                corner_radius=6,
                command=self._manual_trim_ram,
            ).grid(row=0, column=3, padx=(0, 10), pady=6)
        else:
            self._lbl_ram = None
            self._ram_bar = None

    # ──────────────────────────────────────────────────────────────────────────
    def _build_log_section(self, parent, row: int):
        card = self._section_card(parent, "📋  Nhật Ký Xử Lý (Log Console)", row)
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(1, weight=1)

        log_toolbar = ctk.CTkFrame(card, fg_color="transparent")
        log_toolbar.grid(row=0, column=0, sticky="ew", padx=16, pady=(10, 4))

        ctk.CTkLabel(
            log_toolbar,
            text="Hiển thị chi tiết từng thư mục sản phẩm, tốc độ xử lý và file kết quả đã tạo",
            font=ctk.CTkFont(size=11),
            text_color=CLR_TEXT_DIM,
        ).pack(side="left")

        ctk.CTkButton(
            log_toolbar,
            text="🗑 Xóa Log",
            width=90,
            height=28,
            font=ctk.CTkFont(size=11),
            fg_color=CLR_BORDER,
            hover_color="#3a3d50",
            corner_radius=6,
            command=self._clear_log,
        ).pack(side="right")

        self._log_box = ctk.CTkTextbox(
            card,
            font=ctk.CTkFont(family="Consolas", size=11),
            fg_color=CLR_BG_CARD2,
            text_color=CLR_TEXT,
            border_width=0,
            corner_radius=0,
            wrap="word",
            height=220,
            activate_scrollbars=True,
        )
        self._log_box.grid(row=1, column=0, sticky="nsew", padx=0, pady=(0, 0))
        self._log_box.configure(state="disabled")

        self._log_box._textbox.tag_configure("info", foreground=CLR_TEXT)
        self._log_box._textbox.tag_configure("success", foreground=CLR_SUCCESS)
        self._log_box._textbox.tag_configure("warning", foreground=CLR_WARNING)
        self._log_box._textbox.tag_configure("error", foreground=CLR_ERROR)

        ctk.CTkFrame(card, fg_color=CLR_BORDER, height=1).grid(
            row=2, column=0, sticky="ew"
        )
        ctk.CTkFrame(parent, fg_color="transparent", height=20).grid(
            row=row + 1, column=0
        )

    # ══════════════════════════════════════════════════════════════════════════
    # SỰ KIỆN & CALLBACKS UI
    # ══════════════════════════════════════════════════════════════════════════

    def _is_multi_folder_mode(self) -> bool:
        return self._batch_mode_var.get() == BATCH_MODE_MULTI

    def _on_batch_mode_changed(self, selected: str):
        if selected == BATCH_MODE_MULTI:
            self._lbl_input.configure(text="Thư mục gốc (Root Folder):")
            self._input_entry.configure(
                placeholder_text="Chọn thư mục gốc (hỗ trợ 1 cấp hoặc nhiều cấp, VD: input/ hoặc input/12-11/)..."
            )
            self._batch_mode_hint.configure(
                text="✅ Tự động dò đúng thư mục chứa jpg/ (kể cả lồng nhiều cấp) → xuất riêng tach_nen/ & mask/ ngang hàng, giữ nguyên mọi thư mục con.",
                text_color=CLR_SUCCESS,
            )
            self._out_row.grid_forget()
            self._multi_opts_frame.grid(row=3, column=0, sticky="ew", padx=16, pady=(6, 14))
            self._write_report_check.grid(
                row=1, column=0, columnspan=4, sticky="w", padx=12, pady=(0, 10)
            )
            self._proj_prog_frame.grid(row=1, column=0, sticky="ew", padx=16, pady=(2, 4))
        else:
            self._lbl_input.configure(text="Thư mục nguồn (Input):")
            self._input_entry.configure(
                placeholder_text="Chọn thư mục chứa ảnh gốc (VD: .../2381D-1186/jpg)..."
            )
            self._batch_mode_hint.configure(
                text="📁 Xử lý ảnh trong thư mục nguồn → chia riêng Output/tach_nen/ & Output/mask/, kế thừa đầy đủ mọi thư mục con.",
                text_color=CLR_ACCENT,
            )
            self._out_row.grid(row=2, column=0, sticky="ew", padx=16, pady=(6, 6))
            self._multi_opts_frame.grid(row=3, column=0, sticky="ew", padx=16, pady=(4, 14))
            self._write_report_check.grid_forget()
            self._proj_prog_frame.grid_forget()

        if self._input_entry.get().strip():
            self._trigger_scan()

    def _on_model_changed(self, selected_display_name: str):
        actual_model = MODEL_MAP.get(selected_display_name, "")
        if actual_model == "birefnet-general":
            self._model_hint_label.configure(
                text="⭐ Khuyên dùng cho máy cấu hình cao: Chất lượng viền, tóc & chi tiết cực nét, chạy tối đa tốc độ với Graph Optimization + GPU/Multi-Session.",
                text_color=CLR_SUCCESS,
            )
        elif actual_model == "birefnet-hrsod":
            self._model_hint_label.configure(
                text="🔬 Tối ưu cho ảnh độ phân giải cao (High-Res SOD): Cực kỳ chính xác cho sản phẩm 3D & Photogrammetry.",
                text_color=CLR_SUCCESS,
            )
        elif actual_model == "birefnet-massive":
            self._model_hint_label.configure(
                text="🏆 Huấn luyện trên tập dữ liệu lớn nhất: Xử lý xuất sắc các chủ thể phức tạp và đa vật thể.",
                text_color=CLR_SUCCESS,
            )
        elif actual_model == "bria-rmbg":
            self._model_hint_label.configure(
                text="✨ BRIA RMBG 2.0: Rất sạch phông nền studio & thương mại điện tử.",
                text_color=CLR_ACCENT,
            )
        elif "lite" in actual_model:
            self._model_hint_label.configure(
                text="⚡ BiRefNet Lite: Nhanh hơn ~2x so với bản general nhưng vẫn giữ độ chi tiết viền rất tốt.",
                text_color=CLR_ACCENT,
            )
        elif "isnet" in actual_model:
            self._model_hint_label.configure(
                text="⚡ ISNet: Tốc độ cực nhanh, đã tích hợp Shadow-Lift giúp nhận diện tốt sản phẩm tối màu.",
                text_color=CLR_ACCENT,
            )
        else:
            self._model_hint_label.configure(
                text="💡 U2Net: Nhanh nhất, thích hợp cho vật thể khối đơn giản.",
                text_color=CLR_TEXT_DIM,
            )

    def _on_output_mode_changed(self, selected_mode: str):
        if "Đen Trắng" in selected_mode and "Xuất cả hai" not in selected_mode:
            self._output_mode_hint.configure(
                text="⚡ Chỉ xuất Mask Đen Trắng ({ten}_mask.png): Trắng (255) = Vật, Đen (0) = Nền (Chuẩn Import Masks của Agisoft Metashape).",
                text_color=CLR_ACCENT,
            )
        elif "Xuất cả hai" in selected_mode:
            self._output_mode_hint.configure(
                text="✅ Xuất đồng thời PNG tách nền (100% chất lượng gốc + EXIF/ICC) VÀ Mask Đen Trắng '{ten}_mask.png' trong cùng 1 lần chạy AI.",
                text_color=CLR_SUCCESS,
            )
        else:
            self._output_mode_hint.configure(
                text="✅ Xuất ảnh PNG tách nền trong suốt giữ nguyên 100% pixel vật thể, độ phân giải, EXIF & ICC Profile gốc.",
                text_color=CLR_SUCCESS,
            )

    def _update_erode_label(self, val=None):
        v = int(self._erode_px_var.get())
        hints = {
            0: "Không gọt (Giữ viền mảnh)",
            1: "Gọt nhẹ - Khuyên dùng",
            2: "Gọt vừa (Phông trắng)",
            3: "Khử viền mạnh",
            4: "Rất mạnh",
            5: "Tối đa",
        }
        self._erode_px_label.configure(text=f"{v} px ({hints.get(v, '')})")

    def _update_compress_label(self, val=None):
        v = int(self._compress_var.get())
        hints = {
            0: "Không nén (Nhanh tuyệt đối – File lớn)",
            1: "Siêu nhanh – 100% Nguyên chất lượng",
            2: "Rất nhanh – 100% Lossless",
            3: "Nhanh & Gọn – 100% Lossless",
            4: "Cân bằng – 100% Lossless",
            5: "Nén vừa – Chậm hơn",
            6: "Nén chuẩn – Chậm",
            7: "Nén kỹ – Rất chậm",
            8: "Nén cao – Rất chậm",
            9: "Nén tối đa – Chậm nhất",
        }
        self._compress_label.configure(text=f"{v}  ({hints.get(v, '')})")

    def _poll_ram_usage(self):
        if self._lbl_ram is not None and _HAS_PSUTIL and _psutil is not None:
            try:
                proc = _psutil.Process(os.getpid())
                rss = proc.memory_info().rss / (1024 * 1024)
                vm = _psutil.virtual_memory()
                total_gb = vm.total / (1024 ** 3)
                used_gb = vm.used / (1024 ** 3)
                pct = vm.percent

                color = (
                    CLR_ERROR
                    if pct >= 90
                    else CLR_WARNING
                    if pct >= 78
                    else CLR_SUCCESS
                )
                self._lbl_ram.configure(
                    text=f"App: {rss:.0f} MB   |   Hệ thống: {used_gb:.1f} / {total_gb:.1f} GB ({pct:.0f}%)",
                    text_color=color,
                )
                if self._ram_bar is not None:
                    self._ram_bar.set(min(1.0, pct / 100.0))
                    self._ram_bar.configure(progress_color=color)
            except Exception:
                pass
        self.after(1500, self._poll_ram_usage)

    def _manual_trim_ram(self):
        _trim_memory(force_os_trim=True)
        self._log("🧹 Đã giải phóng bộ nhớ đệm Python & Working Set RAM.", "info")

    def _browse_input(self):
        title = (
            "Chọn thư mục gốc chứa nhiều thư mục sản phẩm"
            if self._is_multi_folder_mode()
            else "Chọn thư mục chứa ảnh gốc"
        )
        folder = filedialog.askdirectory(title=title)
        if not folder:
            return
        self._input_folder = folder
        self._input_entry.delete(0, "end")
        self._input_entry.insert(0, folder)
        if not self._is_multi_folder_mode() and not self._output_entry.get().strip():
            in_p = Path(folder)
            if in_p.name.lower() in KNOWN_SOURCE_IMAGE_DIRS:
                default_out = str(in_p.parent)
            elif _resolve_single_source_dir(in_p) != in_p.resolve():
                default_out = str(in_p)
            else:
                default_out = str(in_p.parent / f"{in_p.name}_no_bg")
            self._output_folder = default_out
            self._output_entry.insert(0, default_out)
        self._trigger_scan()

    def _trigger_scan(self):
        folder = self._input_entry.get().strip()
        if not folder or not os.path.isdir(folder):
            return
        self._input_folder = folder
        self._input_count_label.configure(
            text="🔍 Đang quét thư mục...", text_color=CLR_TEXT_DIM
        )
        is_multi = self._is_multi_folder_mode()
        rgba_dir = self._rgba_dir_entry.get().strip() or "tach_nen"
        mask_dir = self._mask_dir_entry.get().strip() or "mask"
        out_folder = self._output_entry.get().strip()
        threading.Thread(
            target=self._scan_worker,
            args=(folder, is_multi, rgba_dir, mask_dir, out_folder),
            daemon=True,
        ).start()

    def _scan_worker(
        self,
        folder: str,
        is_multi: bool,
        rgba_dir: str,
        mask_dir: str,
        out_folder: str = "",
    ):
        try:
            if is_multi:
                projects = discover_project_folders(
                    root_folder=folder,
                    rgba_dirname=rgba_dir,
                    mask_dirname=mask_dir,
                )
                self._discovered_projects = projects
                total_imgs = sum(len(p.images) for p in projects)
                if projects:
                    preview_items = [
                        f"{p.name} ({len(p.images)})" for p in projects[:6]
                    ]
                    more = f", ... (+{len(projects) - 6} bộ)" if len(projects) > 6 else ""
                    txt = (
                        f"✅  Tìm thấy {len(projects)} thư mục sản phẩm — Tổng {total_imgs} ảnh.\n"
                        f"     Danh sách: {', '.join(preview_items)}{more}"
                    )
                    color = CLR_SUCCESS
                else:
                    txt = (
                        "⚠  Không tìm thấy thư mục con nào chứa ảnh hợp lệ! "
                        "(VD: ThưMụcGốc / 12-11 / 2381D-1186 / jpg / mat-duoi / *.jpg)"
                    )
                    color = CLR_WARNING
            else:
                in_path = Path(folder).resolve()
                exclude_dirs: List[str] = []
                if out_folder:
                    out_path = Path(out_folder).resolve()
                    exclude_dirs.extend(
                        [str(out_path / rgba_dir), str(out_path / mask_dir)]
                    )
                    if out_path != in_path and in_path in out_path.parents:
                        exclude_dirs.append(str(out_path))
                source_dir = _resolve_single_source_dir(
                    in_path,
                    extra_ignored_dir_names={rgba_dir, mask_dir},
                    exclude_folders=exclude_dirs,
                )
                images = _collect_images(
                    str(source_dir),
                    exclude_folders=exclude_dirs,
                    extra_ignored_dir_names={rgba_dir, mask_dir},
                )
                count = len(images)
                txt = (
                    f"✅  Tìm thấy {count} ảnh hợp lệ trong thư mục (sẽ chia vào '{rgba_dir}/' & '{mask_dir}/')."
                    if count > 0
                    else "⚠  Không tìm thấy ảnh hợp lệ trong thư mục."
                )
                color = CLR_SUCCESS if count > 0 else CLR_WARNING

            self.after(
                0,
                lambda t=txt, c=color: self._input_count_label.configure(
                    text=t, text_color=c
                ),
            )
        except Exception as e:
            self.after(
                0,
                lambda err=e: self._input_count_label.configure(
                    text=f"⚠ Lỗi quét thư mục: {err}", text_color=CLR_ERROR
                ),
            )

    def _browse_output(self):
        folder = filedialog.askdirectory(title="Chọn thư mục lưu kết quả")
        if not folder:
            return
        self._output_folder = folder
        self._output_entry.delete(0, "end")
        self._output_entry.insert(0, folder)

    def _open_folder(self, path_str: str):
        if not path_str:
            messagebox.showinfo("Thông báo", "Chưa chọn đường dẫn thư mục.")
            return
        Path(path_str).mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(path_str)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path_str])
            else:
                subprocess.Popen(["xdg-open", path_str])
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở thư mục: {e}")

    def _open_input_folder(self):
        self._open_folder(self._input_entry.get().strip())

    def _open_output_folder(self):
        self._open_folder(self._output_entry.get().strip())

    def _toggle_alpha_params(self):
        if self._alpha_var.get():
            self._alpha_params_frame.grid(
                row=4, column=0, sticky="ew", padx=16, pady=(4, 10)
            )
        else:
            self._alpha_params_frame.grid_forget()

    def _toggle_resize(self):
        state = "normal" if self._resize_var.get() else "disabled"
        self._max_edge_menu.configure(state=state)

    @staticmethod
    def _parse_worker_choice(choice: str) -> int:
        if choice.startswith("Tự động"):
            return 0
        try:
            return int(choice)
        except ValueError:
            return 0

    def _on_start(self):
        input_folder = self._input_entry.get().strip()
        is_multi = self._is_multi_folder_mode()
        output_folder = self._output_entry.get().strip()

        if not input_folder or not os.path.isdir(input_folder):
            messagebox.showerror("Lỗi", "Vui lòng chọn thư mục nguồn / thư mục gốc hợp lệ!")
            return
        if not is_multi and not output_folder:
            messagebox.showerror("Lỗi", "Vui lòng chọn thư mục đầu ra!")
            return

        rgba_dirname = self._rgba_dir_entry.get().strip() or "tach_nen"
        mask_dirname = self._mask_dir_entry.get().strip() or "mask"
        write_report = self._write_report_var.get()

        self._input_folder = input_folder
        self._output_folder = output_folder
        self._paused = False

        model_display = self._model_var.get()
        output_mode_display = self._output_mode_var.get()
        skip_existing = self._skip_var.get()
        use_alpha = self._alpha_var.get()

        alpha_fg = self._am_fg_var.get() if use_alpha else 240
        alpha_bg = self._am_bg_var.get() if use_alpha else 10
        alpha_erode = self._am_erode_var.get() if use_alpha else 10

        post_process_mask = self._post_process_var.get()
        compress = int(self._compress_var.get())
        sharp_edge = self._sharp_edge_var.get()
        erode_px = int(self._erode_px_var.get())

        ai_workers = self._parse_worker_choice(self._ai_workers_var.get())
        io_workers = self._parse_worker_choice(self._io_workers_var.get())
        prefer_gpu = self._device_var.get() != "Chỉ CPU"

        max_edge = None
        if self._resize_var.get():
            edge_str = self._max_edge_var.get()
            if edge_str != "Giữ nguyên gốc":
                try:
                    max_edge = int(edge_str.replace(" px", ""))
                except ValueError:
                    max_edge = None

        self._set_running_state(True)
        self._reset_progress()
        self._log("═" * 64, "info")
        self._log(f"🚀 Bắt đầu chạy lúc {time.strftime('%H:%M:%S')}", "info")
        self._log(
            f"   Chế độ: {'Hàng loạt nhiều thư mục (Multi-Folder)' if is_multi else 'Một thư mục đơn'}",
            "info",
        )
        self._log(f"   Model: {model_display}", "info")
        self._log(f"   Đầu ra: {output_mode_display} | Mức nén PNG: {compress} (Lossless)", "info")
        self._log(
            f"   Full-Res Guided Filter: {'Bật' if sharp_edge else 'Tắt'} (Erode: {erode_px}px) "
            f"| Độ phân giải: {'100% Gốc' if max_edge is None else f'{max_edge}px'}",
            "info",
        )

        self._processor = BatchProcessor(
            on_progress=self._on_progress,
            on_log=self._on_processor_log,
            on_done=self._on_done,
            on_project_progress=self._on_project_progress,
        )

        self._processor.start(
            input_folder=input_folder,
            output_folder=output_folder,
            model_display_name=model_display,
            skip_existing=skip_existing,
            use_alpha_matting=use_alpha,
            alpha_fg=alpha_fg,
            alpha_bg=alpha_bg,
            alpha_erode=alpha_erode,
            post_process_mask=post_process_mask,
            compress_level=compress,
            max_long_edge=max_edge,
            sharp_edge=sharp_edge,
            erode_px=erode_px,
            output_mode=output_mode_display,
            batch_mode="multi_folder" if is_multi else "single_folder",
            rgba_dirname=rgba_dirname,
            mask_dirname=mask_dirname,
            write_report=write_report,
            ai_workers=ai_workers,
            io_workers=io_workers,
            prefer_gpu=prefer_gpu,
        )

    def _on_pause_resume(self):
        if not self._processor:
            return
        if not self._paused:
            self._processor.pause()
            self._paused = True
            self._btn_pause.configure(
                text="▶  Tiếp Tục", fg_color=CLR_SUCCESS, hover_color="#1e8449"
            )
        else:
            self._processor.resume()
            self._paused = False
            self._btn_pause.configure(
                text="⏸  Tạm Dừng", fg_color=CLR_WARNING, hover_color="#d68910"
            )

    def _on_stop(self):
        if self._processor:
            self._processor.stop()

    def _on_processor_log(self, message: str, level: str = "info"):
        self.after(0, lambda m=message, l=level: self._log(m, l))

    def _on_project_progress(
        self,
        proj_idx: int,
        total_projects: int,
        project_name: str,
        proj_done: int,
        proj_total: int,
    ):
        def _update():
            ratio = (proj_done / proj_total) if proj_total > 0 else 0.0
            self._proj_progress_bar.set(min(1.0, ratio))
            self._lbl_current_proj.configure(
                text=f"📂 Thư mục [{proj_idx}/{total_projects}]: {project_name}  —  {proj_done} / {proj_total} ảnh ({ratio * 100:.0f}%)"
            )

        self.after(0, _update)

    def _on_progress(
        self,
        done: int,
        total: int,
        percent: float,
        speed: float,
        eta: str,
        throughput: float = 0.0,
    ):
        def _update():
            self._progress_bar.set(min(1.0, percent / 100.0))
            self._lbl_count.configure(text=f"{done} / {total} ảnh")
            self._lbl_percent.configure(text=f"{percent:.1f}%")
            if throughput >= 1.0:
                speed_txt = f"{throughput:.2f} ảnh/s ({speed:.2f}s)"
            elif speed > 0:
                speed_txt = f"{speed:.2f}s/ảnh"
            else:
                speed_txt = "—"
            self._lbl_speed.configure(text=speed_txt)
            self._lbl_eta.configure(text=eta)

        self.after(0, _update)

    def _on_done(self, done: int, total: int, errors: int):
        def _update():
            self._set_running_state(False)
            if errors == 0 and done == total and total > 0:
                self._progress_bar.configure(progress_color=CLR_SUCCESS)
                self._proj_progress_bar.configure(progress_color=CLR_SUCCESS)
            elif errors > 0:
                self._progress_bar.configure(progress_color=CLR_WARNING)

        self.after(0, _update)

    def _set_running_state(self, running: bool):
        cfg_state = "disabled" if running else "normal"
        for widget in (
            self._batch_mode_btn,
            self._input_entry,
            self._output_entry,
            self._rgba_dir_entry,
            self._mask_dir_entry,
            self._write_report_check,
            self._btn_browse_in,
            self._btn_rescan,
            self._btn_browse_out,
            self._model_dropdown,
            self._output_mode_btn,
            self._ai_workers_menu,
            self._io_workers_menu,
            self._device_menu,
            self._sharp_switch,
            self._erode_slider,
            self._alpha_switch,
            self._resize_check,
            self._skip_check,
            self._comp_slider,
        ):
            widget.configure(state=cfg_state)

        if running:
            self._max_edge_menu.configure(state="disabled")
            self._btn_start.configure(state="disabled", fg_color=CLR_BORDER)
            self._btn_pause.configure(state="normal")
            self._btn_stop.configure(state="normal")
        else:
            self._toggle_resize()
            self._btn_start.configure(state="normal", fg_color="#27ae60")
            self._btn_pause.configure(
                state="disabled", text="⏸  Tạm Dừng", fg_color=CLR_WARNING
            )
            self._btn_stop.configure(state="disabled")
            self._paused = False

    def _reset_progress(self):
        self._progress_bar.set(0)
        self._progress_bar.configure(progress_color=CLR_ACCENT)
        self._proj_progress_bar.set(0)
        self._proj_progress_bar.configure(progress_color=CLR_ACCENT2)
        self._lbl_current_proj.configure(text="📂 Thư mục đang chạy: —")
        self._lbl_count.configure(text="—")
        self._lbl_percent.configure(text="—")
        self._lbl_speed.configure(text="—")
        self._lbl_eta.configure(text="—")

    def _log(self, message: str, level: str = "info"):
        tb = self._log_box._textbox
        tb.configure(state="normal")
        timestamp = time.strftime("%H:%M:%S")
        line = f"[{timestamp}]  {message}\n"
        tb.insert("end", line, level)
        try:
            total_lines = int(tb.index("end-1c").split(".")[0])
            if total_lines > _MAX_LOG_LINES:
                trim_to = total_lines - _LOG_TRIM_TO
                tb.delete("1.0", f"{trim_to}.0")
        except Exception:
            pass
        tb.see("end")
        tb.configure(state="disabled")

    def _clear_log(self):
        self._log_box.configure(state="normal")
        self._log_box.delete("1.0", "end")
        self._log_box.configure(state="disabled")

    def _on_close(self):
        if self._processor and self._processor.is_running:
            if messagebox.askyesno(
                "Đang xử lý",
                "Đang có tiến trình xử lý chạy nền.\n"
                "Bạn có muốn dừng và thoát không?\n"
                "(Các ảnh đang lưu sẽ được hoàn tất an toàn trước khi thoát.)",
            ):
                self._processor.stop()
                self.destroy()
        else:
            self.destroy()


if __name__ == "__main__":
    app = AppWindow()
    app.mainloop()
# === KẾT THÚC FILE ui/app_window.py ===
