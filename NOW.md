# NOW — đang làm gì (cập nhật trước mỗi lần SYNC → 2)

Cập nhật: 2026-12-18

## Vừa xong
- Chuyển sang phát triển nhiều máy: git, `config.local.yaml`, tool mask đi kèm trong `tools/`,
  file lock thư viện, `doctor.py`, `SYNC.bat`, `CLAUDE.md` / `ARCHITECTURE.md`.

## Bước tiếp theo
1. Tạo repo **private** trên GitHub/GitLab → `git remote add origin <url>` → `git push -u origin main`.
2. Máy này: chạy `SETUP_MAY_MOI.bat` (bước 3) để tạo `.venv` cho tool mask trong `tools/`,
   rồi xóa `auto_mask.tool_dir` trong `config.local.yaml` (đang trỏ bản cũ ở Downloads).
3. Rà nhánh code ít dùng (RealityScan, provider AI phụ, pipeline biến thể) → quyết định giữ/bỏ,
   ghi vào `DECISIONS.md`.

## Vướng / lưu ý
- Key Gemini nằm trong `.qa_agent_config.json` (không lên git) → máy mới phải nhập lại.
