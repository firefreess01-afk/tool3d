# NOW — đang làm gì (cập nhật trước mỗi lần SYNC → 2)

Cập nhật: 2026-12-19

## Vừa xong
- Chuyển sang phát triển nhiều máy: git, `config.local.yaml`, tool mask đi kèm trong `tools/`,
  file lock thư viện, `doctor.py`, `9.dong_bo_giua_cac_may.bat`, `CLAUDE.md` / `ARCHITECTURE.md`.
- Repo private: https://github.com/firefreess01-afk/tool3d (máy mới: `git clone` vào
  `C:\stl-tex-harness` → `0.cai_dat_may_moi.bat`; lần đầu sẽ hỏi đăng nhập GitHub).
- Dọn code (Agisoft trọng tâm, bỏ TEASER++/OpenAI/vlm_qa), file .bat đánh số 0–4, 9.
- Khăn thêu 43-D.21 (photo-only-thin) hết "tấm mica" — xem `DECISIONS.md`: dày 0,5 mm, giữ nếp,
  normal map vân vải/chỉ thêu (`core/thin_detail_normal.py`), sửa lọc camera làm mất ảnh cận nét.
  Chạy thật r2 OK (pipeline thật đầu tiên sau đợt dọn code). Ảnh so sánh:
  `output_43-D.21_metashape_r2_20261218/so_sanh_r1_r2/`.
- `core/auto_mask.py`: nhận lại mask có sẵn ở `X/mask` (gộp mọi tư thế) và `X/jpg/<tư thế>/mask`
  (kiểu lưu của tool mask), không chạy tách nền lại. Chỉ dùng lại khi đủ mask cho mọi ảnh.
- Túi vải 1610-D.415 (chụp 2 phom: đứng và lật) đã ghép xong, bản mới nhất `output_ghep_v5`.
  Làm bằng script riêng ngoài repo, **panel chưa tự làm được**. Cách làm đã hiệu quả: thân 100% từ
  mặt trên, mặt dưới chỉ lấy gầm; khớp đường nối theo hoạ tiết vải; nắn viền đế về chữ nhật;
  vùng texture nhoè thì phủ lại chỉ bằng ảnh cận nét, giữ nguyên UV.

## Bước tiếp theo
0. Quay video demo hướng dẫn dựng: dùng luồng panel chuẩn (.bat 0 → 1 → 2 → 3), không dùng 1610-D.415
   làm ví dụ vì có bước ghép tay.
1. Người dùng xem r2 (GLB) → duyệt. Nếu ổn: chạy lại các bức thêu cũ (9170d-2103...) để hưởng sửa đổi.
2. Mặt B của 43-D.21: lưới Metashape thủng ở vùng vải trơn (chỉ ~50% có độ cao) → vùng đó
   normal map phẳng; dưới ánh sáng rất xiên chỉ thêu mặt B có vệt đen (nhiễu độ sâu trên chỉ tơ).
   Hướng thử: depth filtering "mild" / depth_downscale 1 cho photo-only-thin.
3. Mặt A thiếu ảnh chụp cận (tối đa ~20 px/mm) → muốn nét hơn phải chụp thêm ảnh cận thẳng.
4. Máy này: `0.cai_dat_may_moi.bat` → 2 (luồng Mask) để tạo `.venv` tool mask trong `tools/`,
   rồi xóa `auto_mask.tool_dir` trong `config.local.yaml`.

## Vướng / lưu ý
- Key Gemini nằm trong `.qa_agent_config.json` (không lên git) → máy mới phải nhập lại.
- Màu mặt A (matA) ngả vàng-xanh hơn ảnh chụp — chưa kiểm tra.
