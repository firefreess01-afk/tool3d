# NOW — đang làm gì (cập nhật trước mỗi lần SYNC → 2)

Cập nhật: 2026-12-18

## Vừa xong
- Chuyển sang phát triển nhiều máy: git, `config.local.yaml`, tool mask đi kèm trong `tools/`,
  file lock thư viện, `doctor.py`, `9.dong_bo_giua_cac_may.bat`, `CLAUDE.md` / `ARCHITECTURE.md`.
- Repo private: https://github.com/firefreess01-afk/tool3d (máy mới: `git clone` vào
  `C:\stl-tex-harness` → `0.cai_dat_may_moi.bat`; lần đầu sẽ hỏi đăng nhập GitHub).
- Rà + dọn nhánh code (chi tiết: `ARCHITECTURE.md` → "Đã dọn", `DECISIONS.md`):
  tập trung Agisoft (RealityScan đóng băng, `engine: metashape`), xóa TEASER++,
  tách `core/engine_shared.py`, bỏ `vlm_qa.py` + mọi nhánh OpenAI.

## Bước tiếp theo
1. Máy này: chạy `0.cai_dat_may_moi.bat` → 2 (luồng Mask) để tạo `.venv` cho tool mask trong
   `tools/`, rồi xóa `auto_mask.tool_dir` trong `config.local.yaml` (đang trỏ bản cũ ở Downloads).
2. Chạy thử 1 hiện vật thật bằng luồng Metashape để xác nhận sau đợt dọn code
   (test tự động đã xanh 258/258, nhưng chưa chạy pipeline thật).
3. (Khi rảnh) Gom 6 module `core/texture_*` (công cụ chạy tay) vào 1 thư mục; gom cách gọi
   Gemini của Auto-QA + Supervisor về 1 hàm chung.

## Vướng / lưu ý
- Key Gemini nằm trong `.qa_agent_config.json` (không lên git) → máy mới phải nhập lại.
