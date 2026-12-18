# CLAUDE.md — quy tắc làm việc trong stl-tex-harness

Đọc file này trước mỗi phiên, trên **bất kỳ máy nào**. Kiến thức dự án nằm trong repo (file này,
`ARCHITECTURE.md`, `NOW.md`), không nằm trong bộ nhớ của Claude hay lịch sử chat của từng máy.

## Bối cảnh
- Tool dựng hiện vật 3D có texture: ảnh chụp + STL quét → OBJ master (mm) + GLB web.
- Phát triển **luân phiên trên nhiều máy Windows**. Không có máy "chính".
- Trả lời người dùng bằng tiếng Việt.

## Bắt đầu / kết thúc phiên
- Bắt đầu: `9.dong_bo_giua_cac_may.bat` → 1 (pull + doctor), đọc `NOW.md`.
- Kết thúc: cập nhật `NOW.md` (đang làm gì, bước tiếp theo, vướng gì) → `9.dong_bo_giua_cac_may.bat` → 2 (commit + push).
- Môi trường lỗi/thiếu: `1.kiem_tra_moi_truong.bat` (đầy đủ) hoặc `.venv\Scripts\python.exe doctor.py --quick`.

## Lệnh
- Test: `.venv\Scripts\python.exe -m pytest -q tests -p no:cacheprovider` (phải xanh trước khi commit).
- Chạy panel: `3.render_dung_3d.bat` (http://127.0.0.1:8765).
- Setup máy mới: `0.cai_dat_may_moi.bat` (chi tiết: comment đầu `install_apps.ps1`).
- File `.bat` cho người dùng: ở gốc, đánh số theo thứ tự dùng (0 cài, 1 kiểm tra, 2 mask, 3–4 render,
  9 đồng bộ; bảng trong `README.md`). Tiện ích ít dùng: `tien_ich\`. Thêm `.bat` mới → chọn số
  còn trống theo luồng, không đánh số lại file cũ (tránh vỡ lối tắt, tài liệu trên các máy khác).

## Quy tắc không được phá
1. **Không đường dẫn tuyệt đối riêng 1 máy trong file được commit.** App tự dò
   (`core/system_info.py`), tool đi kèm nằm trong `tools/`. Thiết lập riêng máy →
   `config.local.yaml` (gitignored, ghi đè `config.yaml`; mẫu: `config.local.example.yaml`).
2. **Mỗi `.venv` một mục đích, không import chéo.** Harness: `.venv`. Tool mask:
   `tools/Batch_AI_Background_Remover_v4.0/.venv`. Metashape/Blender chạy Python riêng của app.
   Gọi nhau qua subprocess + file/JSON. Thư viện nặng (torch, CUDA…) không vào `.venv` harness —
   cần thì làm tool riêng như tool mask.
3. **Phiên bản thư viện chốt trong `requirements.lock.txt`** (cả của tool mask, trừ
   `onnxruntime*`/`nvidia-*` do `core.gpu_setup` chọn theo card). Nâng cấp có chủ đích:
   cài → chạy test + doctor → `pip freeze` lại vào lock → commit cùng thay đổi.
4. **Bí mật không vào git**: `.env`, `.qa_agent_config.json` (key Gemini của tab Auto-QA).
   Máy mới: nhập lại key trong tab Auto-QA hoặc chép file này thủ công.
5. **Dữ liệu lớn không vào git**: ảnh chụp, `output_*`, `work/`, `.blend`, `.psx`, model AI.

## Trọng tâm hiện tại
- **Engine: chỉ Agisoft Metashape Pro.** RealityScan đóng băng (giữ code, không phát triển, không
  xóa) — xem `DECISIONS.md`. Tính năng mới không cần làm song song cho RealityScan.

## Trước khi thêm tính năng (chống phình)
- Ưu tiên **thay thế** hơn thêm. Tính năng mới làm cùng việc với cái cũ → nói rõ cái nào bỏ.
- Mỗi việc **một cách mặc định**. Tùy chọn dự phòng được, không để 3 cách ngang hàng.
- Thử nghiệm: sau cờ config, mặc định **tắt**, ghi ngày vào `DECISIONS.md`. Sau 4–6 tuần:
  benchmark tốt hơn → bật mặc định + xóa cái cũ; không → xóa.
- Thay đổi chất lượng chỉ giữ khi benchmark (`core/bench_eval.py`, `core/synthetic_bench.py`)
  không giảm.
- File > ~1.500 dòng: tách trước khi thêm. Orchestrator chỉ điều phối, thuật toán nằm ở module riêng.
- Lựa chọn engine / AI provider đi qua một interface; không rải `if provider == ...` khắp nơi.
- Ghi quyết định quan trọng (chọn gì, vì sao, bỏ gì) vào `DECISIONS.md`, vài dòng mỗi mục.
