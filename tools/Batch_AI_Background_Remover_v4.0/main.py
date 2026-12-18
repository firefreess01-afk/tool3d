"""
main.py
=======
Điểm khởi chạy duy nhất của ứng dụng Batch AI Background Remover v4.0
(High-Performance Multi-Folder & Lossless Quality Edition).

Cách chạy:
    python main.py
"""

import os
import sys

# Mở toàn bộ hiệu năng đa nhân cho CPU / ONNX / OpenCV / NumPy trên máy cấu hình cao
# (Không còn khóa OMP_NUM_THREADS=2 như bản 8GB RAM cũ)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def check_dependencies() -> bool:
    """Kiểm tra các thư viện bắt buộc trước khi khởi động GUI."""
    required = [
        ("customtkinter", "customtkinter"),
        ("Pillow",        "PIL"),
        ("rembg",         "rembg"),
        ("onnxruntime",   "onnxruntime"),
        ("psutil",        "psutil"),
        ("numpy",         "numpy"),
    ]
    optional = [
        ("opencv-python", "cv2",   "Tăng tốc Full-Res Guided Filter & Morphology 15-30x bằng SIMD"),
        ("rawpy",         "rawpy", "Cần để đọc ảnh RAW máy ảnh cơ (ARW/CR2/NEF/DNG/...)"),
    ]

    missing = []
    for pkg, import_name in required:
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pkg)

    if missing:
        msg = (
            "Thiếu các thư viện sau:\n"
            + "\n".join(f"  • {m}" for m in missing)
            + "\n\nVui lòng chạy lệnh:\n"
            "  pip install -r requirements.txt"
        )
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("Thiếu thư viện", msg)
            root.destroy()
        except Exception:
            print(msg, file=sys.stderr)
        return False

    for pkg, import_name, reason in optional:
        try:
            __import__(import_name)
        except ImportError:
            print(f"[WARN] Thư viện tùy chọn '{pkg}' chưa được cài: {reason}", file=sys.stderr)

    return True


def main():
    if not check_dependencies():
        sys.exit(1)

    from ui.app_window import AppWindow

    app = AppWindow()
    app.mainloop()


if __name__ == "__main__":
    main()
# === KẾT THÚC FILE main.py ===
