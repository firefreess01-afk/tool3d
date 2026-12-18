# DECISIONS — quyết định quan trọng (mới nhất ở trên, vài dòng mỗi mục)

## 2026-12-18 — Phát triển nhiều máy
- **Chọn:** git + remote private là nguồn gốc duy nhất; môi trường dựng lại bằng
  `SETUP_MAY_MOI.bat` + `requirements.lock.txt`; thiết lập riêng máy trong `config.local.yaml`.
- **Vì sao:** tool được phát triển luân phiên trên nhiều máy; chép thư mục tay làm lệch phiên bản
  và mất lịch sử.
- **Bỏ:** chuyển máy bằng zip (`pack_for_new_machine` chỉ còn là phương án khi không có mạng).

## 2026-12-18 — Tool mask đi kèm, môi trường riêng
- **Chọn:** đặt tool mask (bản portable) trong `tools/`, giữ `.venv` riêng, gọi qua subprocess.
- **Vì sao:** rembg/onnxruntime-gpu và open3d/numpy dễ xung đột phiên bản; tách venv để lỗi
  luồng Mask không làm hỏng luồng Render.
- **Bỏ:** gộp chung một `.venv`.

## 2026-12-18 — AI local (Ollama) là tùy chọn
- **Chọn:** Ollama + `qwen2.5vl:7b` không cài mặc định; Vision QA mặc định dùng Gemini.
- **Vì sao:** ~6 GB, cần GPU ≥ 8 GB VRAM, chỉ cần khi muốn chạy offline.
