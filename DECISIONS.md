# DECISIONS — quyết định quan trọng (mới nhất ở trên, vài dòng mỗi mục)

## 2026-12-18 — Khăn thêu (photo-only-thin) hết "tấm mica" (43-D.21)
- **Độ dày:** preset "Bức thêu 2 mặt" 2 mm → **0,5 mm**; làm mượt nếp 12 → 4 lần (`thin_z_smooth_iters`).
- **Vân vải / chỉ thêu nổi:** `core/thin_detail_normal.py` lấy độ cao chi tiết (< 2 mm) từ lưới
  Metashape từng mặt → normal map trong UV master → trộn vào normal map GLB. Hình học master
  không đổi. Bật/tắt: `multiface.thin_detail_normal` (mặc định bật — thay normal map phẳng cũ).
- **Ảnh nét bị loại (lỗi):** lọc "ảnh chụp thẳng" đo góc theo *vị trí* máy so với tâm khăn → loại
  ảnh cận nhìn thẳng xuống góc khăn (26–31 px/mm). Sửa: đo theo *trục nhìn* của máy.
- **Texture:** 2 mặt chiếm 0,48 × 0,96 mỗi nửa (cũ 0,43 × 0,90). **Không** làm 1 trang/mặt: chuỗi
  GLB / polish / view OBJ giả định 1 texture, và ảnh nguồn (~20–30 px/mm) mới là giới hạn.

## 2026-12-18 — File .bat đánh số theo thứ tự dùng
- **Chọn:** gốc repo chỉ còn `.bat` đánh số: 0 cài đặt, 1 kiểm tra, 2 mask, 3–4 render, 9 đồng bộ.
  Ít dùng chuyển vào `tien_ich\`. Thêm mới thì lấy số trống, không đánh số lại.
- **Vì sao:** người dùng thấy ngay làm gì trước/sau; tách rõ luồng Mask và Render.
- **Bỏ:** `setup_env.bat` (trùng bước 4 của `0.cai_dat_may_moi.bat`).

## 2026-12-18 — Tập trung Agisoft, RealityScan đóng băng
- **Chọn:** Agisoft Metashape Pro là engine duy nhất đang phát triển. RealityScan **giữ code,
  không phát triển thêm, không xóa** — sẽ phát triển lại sau.
- **Nghĩa là:** tính năng mới chỉ làm cho Metashape; không bắt buộc làm song song cho RealityScan.
  Không xóa/sửa `core/realityscan.py` trừ khi cần để luồng Metashape chạy đúng.
- **Lưu ý:** `realityscan.py` đang chứa ~280 dòng luồng Metashape cũng dùng
  (`export_web_pbr_glb_universal`, `filter_tie_points_by_masks`,
  `compute_pose_visibility_weights_for_rigid`) — nên tách ra module chung.

## 2026-12-18 — Phát triển nhiều máy
- **Chọn:** git + remote private là nguồn gốc duy nhất; môi trường dựng lại bằng
  `0.cai_dat_may_moi.bat` + `requirements.lock.txt`; thiết lập riêng máy trong `config.local.yaml`.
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
