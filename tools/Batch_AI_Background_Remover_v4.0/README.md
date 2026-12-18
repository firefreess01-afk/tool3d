# ⚡ Batch AI Background Remover v4.0 (High-Performance Multi-Folder & Lossless Edition)

Ứng dụng Desktop Python tách nền & tạo mask ảnh hàng loạt bằng AI, tối ưu cho **máy cấu hình cao** và quy trình chạy liên tục nhiều thư mục sản phẩm/bộ ảnh, giữ **100% chất lượng ảnh gốc** (chuẩn Photogrammetry / Agisoft Metashape / Studio).

## Cấu trúc đầu ra tách riêng `mask/` & `tach_nen/` (Kế thừa toàn bộ thư mục con)

Hỗ trợ cả **Multi-Folder nhiều cấp** (chọn `input/` hay `input/12-11/` đều tự động nhận đúng thư mục chứa `jpg/`, `images/`, `raw/`, ...) lẫn **Single-Folder** (`Input → Output`). Cả hai chế độ đều tách riêng `tach_nen/` và `mask/`, đồng thời kế thừa nguyên vẹn mọi cấp thư mục con bên trong thư mục ảnh gốc:

```text
input/
└── 12-11/
    └── 2381D-1186/
        ├── jpg/                   # Thư mục ảnh gốc (tự dò jpg, images, anh_goc, raw, ...)
        │   ├── mat-duoi/
        │   │   ├── DSC0001.JPG
        │   │   └── DSC0002.JPG
        │   └── mat-tren/
        │       └── DSC0003.JPG
        ├── mask/                  # Tool tự tạo: Mask Đen Trắng chuẩn Agisoft Metashape (kế thừa y hệt cây thư mục con)
        │   ├── mat-duoi/
        │   │   ├── DSC0001_mask.png
        │   │   └── DSC0002_mask.png
        │   └── mat-tren/
        │       └── DSC0003_mask.png
        ├── tach_nen/              # Tool tự tạo: ảnh PNG tách nền 100% chất lượng gốc + EXIF/ICC (kế thừa y hệt cây thư mục con)
        │   ├── mat-duoi/
        │   │   ├── DSC0001.png
        │   │   └── DSC0002.png
        │   └── mat-tren/
        │       └── DSC0003.png
        └── ket_qua_xu_ly.txt      # Báo cáo tóm tắt kết quả xử lý của thư mục này (Multi-Folder)
```

*(Chế độ chạy 1 thư mục đơn `Input → Output` cũng xuất tách biệt vào `Output/tach_nen/...` và `Output/mask/...`, kế thừa đầy đủ mọi thư mục con bên trong `Input`.)*

## Tối ưu hiệu năng cho máy cấu hình cao

- **Mở khóa toàn bộ đa nhân CPU & GPU**: Không còn giới hạn 2 luồng cho máy 8GB RAM. Tự động kích hoạt `CUDAExecutionProvider` (NVIDIA), `DmlExecutionProvider` (Windows DirectML), `ROCMExecutionProvider`, `OpenVINOExecutionProvider`, hoặc đa phiên ONNX song song trên CPU nhiều nhân với `ORT_ENABLE_ALL` + CPU Memory Arena.
- **Pipeline bất đồng bộ 3 tầng**: Đọc/Giải mã ảnh & EXIF song song (`loader_pool`) → Suy luận AI (`1..N` ONNX sessions tái sử dụng xuyên suốt tất cả thư mục) → Hậu xử lý Full-Res Guided Filter & Lưu PNG Lossless song song (`saver_pool`).
- **OpenCV SIMD**: Tăng tốc Guided Filter và Morphological Erode (kernel Elip mượt) nhanh hơn 15–30x so với Pillow/NumPy thuần.
- **Lưu PNG Lossless siêu tốc & an toàn**: Mặc định `compress_level=1` (100% lossless bit-for-bit như mức 9 nhưng ghi nhanh gấp 4–8x) và ghi nguyên tử qua file tạm (tránh hỏng file nếu dừng đột ngột).

## Bảo toàn 100% chất lượng ảnh gốc

- Mặc định **giữ 100% độ phân giải gốc** (không resize), mở ảnh RAW ở full-size bằng thuật toán **AHD Demosaic**.
- **Full-Resolution Fast Guided Filter**: Căn chỉnh viền mask trực tiếp theo từng pixel trên ảnh RGB gốc (24MP–60MP+), loại bỏ hiện tượng mờ/răng cưa khi phóng đại mask từ proxy.
- **Giữ nguyên 100% pixel RGB vùng vật thể** (chỉ gán kênh Alpha, xóa sạch nền R=G=B=A=0).
- **Bảo toàn toàn bộ metadata gốc**: `EXIF`, `ICC Color Profile` (AdobeRGB / Display P3 / sRGB) và `DPI`.

## Cài đặt & Khởi chạy (Chỉ cần 1 cú click `run.bat`)

Kể cả **lần chạy đầu tiên trên máy mới**, bạn chỉ cần **nhấp đúp vào `run.bat`**:

1. Tự động tìm Python 3.10+ (hoặc tự cài Python 3.12 qua `winget` nếu máy chưa có).
2. Tự động tạo môi trường `.venv` cục bộ và cài đặt toàn bộ thư viện trong `requirements.txt` (chỉ chạy 1 lần duy nhất).
3. Tự động dò **card đồ họa rời** trên máy qua Windows DXGI / `nvidia-smi` (`core/gpu_setup.py`) và cài đúng gói tăng tốc GPU:
   - **NVIDIA (RTX / GTX / Quadro / Tesla)**: tự cài `onnxruntime-gpu` + thư viện CUDA/cuDNN runtime vào `.venv` để chạy `CUDAExecutionProvider` (tự fallback sang DirectML nếu driver cũ).
   - **AMD Radeon rời (RX / Radeon Pro / ...)** và **Intel Arc rời**: tự cài `onnxruntime-directml` để tăng tốc qua `DmlExecutionProvider` (DirectX 12), tự chọn đúng `device_id` của card rời trên máy có 2 card (iGPU + card rời).
   - **Máy không có card rời**: tự giữ bản `onnxruntime` chạy đa luồng CPU ổn định.
4. Tự động mở giao diện **Batch AI Background Remover v4.0**.

*(Lần thứ 2 trở đi, `run.bat` đối chiếu dấu vân tay phần cứng trong `.gpu_checked` nên bỏ qua cài đặt và mở thẳng ứng dụng chỉ trong ~1 giây. Khi copy thư mục tool sang máy khác hoặc nâng cấp card rời mới, `run.bat` sẽ tự nhận diện phần cứng mới và tự cài đúng gói GPU.)*

Hoặc nếu muốn chạy thủ công bằng dòng lệnh:

```bash
pip install -r requirements.txt
python main.py
```
