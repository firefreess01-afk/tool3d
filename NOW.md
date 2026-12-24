# NOW — đang làm gì (cập nhật trước mỗi lần SYNC → 2)

Cập nhật: 2026-12-24

## Vừa xong
- **Ca nhôm khắc chữ 7075/KL.1234** (`file3d/24-12/coc sat`, `output_7075_KL.1234_metashape_r4_20261224`, preset mới `metal` "Kim loại sáng"): r4 là bản tốt nhất
  (r3 nứt miệng, quai thừa mảng, đáy sứt; ảnh so sánh `so_sanh_r3_r4/`). **Kích thước là số tạm** (94,8 mm gồm quai, suy từ đường kính 70 mm): chờ số đo thật.
  Còn lại: vết lõm nhẹ trong lòng dưới viền cạnh quai, vài vụn nhỏ cuối quai; nửa dưới lòng cốc là nội suy. Preset `metal` chưa chạy trọn từ đầu (r4 dùng lại ghép ảnh + độ sâu).
  Đừng xóa output r2, r3 của ca này: project r4 còn trỏ tới ảnh trong đó.
- **Áo len móc trên manocanh 1582-D387** (`output_1582-D387_metashape_r4_20261222`, photo-only-rigid, preset `mannequin`): r4 là bản tốt nhất (r2 hỏng gấu áo, r3 bóng như nhựa).
  Preset manocanh nay tự dựng đứng + cắt trụ (`core/mannequin_frame.py`, `DECISIONS.md`). **Kích thước đang là số tạm** (758 mm từ cổ manocanh đến
  đầu ngón tay): chờ số đo thật. Còn lại: vệt vàng nhỏ dưới gấu sau, mặt trước còn tối hơn mặt sau.
- **Lược kim loại 7330 KL.1448** (photo-only-thin, 160 mm, dày 1,3 mm ước tính; bản chốt `output_7330_KL.1448_metashape_r6_20261222`).
  Loại mới **"Tấm cứng mỏng 2 mặt"** (`plate-2side`): tô 2 mặt thẳng từ ảnh nét nhất (`core/thin_direct_fill.py`, bỏ lấy trung bình),
  bỏ cân màu, diềm kiểu kim loại (`thin_rim_mode: metal`), GLB lì kim loại 0 / nhám 0,75 cho nghiệm thu bảo tàng, không nướng normal map
  (chi tiết `DECISIONS.md`). Chữ khắc mặt A nét gần gấp đôi r5. Ảnh so sánh: `so_sanh_r5_r6/` trong output. Bản trình bày ánh kim nhẹ:
  `*_kimloai0.2.glb`. Hồ sơ nghiệm thu cần ghi: diềm là phục dựng, độ dày là ước tính (nên đo thước kẹp).
- Gùi 1108-M.953: đã có r1–r5 + p1, **người dùng chưa chọn bản chốt**.
- Ma-nơ-canh + khăn 1585-D.390: đã chẩn đoán; kế hoạch (sửa mask DSC04302/DSC04308 có sao lưu, dựng lại từ depth map, bật
  volumetric masks, tắt interpolation) **chờ người dùng duyệt**.
- **Tính năng Export Backup đầu ra hiện vật (`core/backup_export.py`, `core/blender_polish.py`, `blender_scripts/blender_build_polish_workspace.py`, `app_ui.py`, `ui/index.html`, `5.sao_luu_du_an.bat`, `tests/test_backup_export.py`)**: tự quét tất cả `output_*`, gom phiên bản mới nhất, lọc bỏ `jpg/`, `input/`, `model/`, `_agisoft_backup/`, `_versions/` và file tạm trung gian. Bổ sung gói mặc định **`post_edit` ("Hậu kỳ sẵn sàng")** giữ đủ `GLB` + `View OBJ` + `Master *_textured.obj/.mtl/.png` 8K + `*_polish.blend` + `work/polish/` + `tex_pose_*.png` để chuyển sang máy mới làm tiếp Tab Hậu kỳ & Blender 1-click không cần input gốc; tự động nén nhanh mức 1 cho file text `.obj/.mtl/.json` (giữ `ZIP_STORED` cho ảnh/GLB/blend), tự chuẩn hóa `*_reexport_after_polish.bat` sang đường dẫn tương đối `%~dp0`, và lưu đường dẫn ảnh tương đối cho `*_polish.blend` tạo mới. Có tab **Sao lưu** riêng trên Web Panel (chạy nền 0% GPU) và file chạy nhanh `5.sao_luu_du_an.bat`. Cột **Ngày làm** (ngày giờ dựng xong + thời gian chạy, lấy từ `report.json`), ghi kèm trong `BACKUP_MANIFEST.json` / `BACKUP_INDEX.json`.
- **Chiếc gùi đan mây rỗng sâu `1108-M.953`** (`file3d/21-12(fix)/1108-M.953`, `output_1108-M.953_metashape_r1_20261221`, 3,37 triệu mặt): dựng xong trọn bộ 381 camera (`221 mat-day` + `160 mat-tren`), khớp 3D `mat-day` 0,59 mm & `mat-tren` 1,12 mm (IoU 0,946, 0 camera lỗi), đạt QA 6 góc (lòng gùi đan mây, hộc đáy khung gỗ chữ X và 2 quai mây nét sạch, `bbox_err = 0,000016 mm`).
- **Sửa lỗi nghiêm trọng trong `metashape_scripts/ms_multiface_texture.py` (mode `rigid-multiface`)**: thay `chunk.cameras[before_n:]` bằng lọc theo `existing_keys = {c.key for c in chunk.cameras}` vì Metashape tự sắp xếp camera theo bảng chữ cái sau `addPhotos()`, trước đó làm bỏ sót camera `pose_2` và vô tình tắt camera `pose_1` khi tên file `pose_2` đứng trước `pose_1`.
- **Cặp 2 bức thêu `21-12`** (`2276d-1081(1)` photo-only-thin khớp 469,5 mm & `2276d-1081(2)` thin-2sided có STL 379 MB): xong 2/2 đạt QA 6 góc.
- **Lô 12 hiện vật mỏng 2 mặt (`file3d/20-12`)**: chạy và nghiệm thu QA 6 góc xong 12/12 (`output_*_metashape_r1_20261221`): 10 món `thin-2sided` (có STL + `.psx` + `_polish.blend`) + 2 món `photo-only-thin` (`8778d1945` 175 mm, `9361D2134` 410 mm).
- **Panel tự đọc `kt.txt`** (`core/batch_manager.py`, `ui/index.html`, `tests/test_kt_txt_size.py`): tự điền kích thước cạnh dài nhất (mm) ở cả tab Dựng 3D và Hàng loạt.
- **Tự khóa hướng 0°/90°/180°/270° mặt B cho `thin-2sided`** (`core/thin_pattern_sync.py` `verify_thin_back_orientation_by_pattern`, `core/multiface_orchestrator.py`, `config.yaml`, `tests/test_thin_pattern_sync.py`): chống xoay ngược 180° trên bức thêu đối xứng chữ nhật/gần vuông (đã kiểm trên 5 bức thật của lô `20-12`, 0 dương tính giả, bắt chuẩn 100%).
- **Hiện vật mềm biến phom 4 chi `1590D-395`** (áo liền quần em bé, `output_1590D-395_metashape_r1_20261219`): ghép xong bằng khớp biên DTW + TPS, trải lại UV 2 mảnh trong Blender 5.2, đồng bộ màu trắng kem và khử bóng đen khe sâu (đạt QA cận cảnh 3 vùng).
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
  2594-D.1399 ghép tay xong ở `output_ghep`. Cách làm đã đưa vào tool: `core/cloth_bag/`, panel loại
  **"Túi vải 2 phom (ghép đáy)"**, thử nghiệm, mặc định tắt (README mục 11, `DECISIONS.md`).
  Chưa đưa vào: phủ lại vùng texture nhoè chỉ bằng ảnh cận nét (làm tay ở miệng túi 1610).

- Quạt 829-M674 dựng xong: `output_829-M674_metashape_r1_20261219` (440 × 274 mm; số đo tay 440 × 265). Loại hiện vật mới
  **"Quạt xếp nếp 2 mặt"** (thử nghiệm). Ảnh gốc chia nhầm mặt: lật ở DSC07236/07237, bản chia lại nằm trong `input/` của output.
  Còn lại: vài chấm màu ~2 mm ở mép viền bèo.
- Quạt 829-M674 **r2** (`output_829-M674_metashape_r2_20261219`): vùng nan dựng lại bằng 7 nan tre riêng + chốt nhôm (độ cao đo từ lưới
  Metashape, vân tre từ ảnh 2 mặt, Blender khoan lỗ chốt). Làm tay cho riêng quạt này, script ở `lan_quat_script/` trong output,
  **chưa có trong panel** (panel vẫn ra nan dạng tấm liền như r1). Quạt ra lộn ngược: `metashape.web_glb_turn_deg: 180`.

## Bước tiếp theo
- Túi vải: chạy thử trên túi thứ 3 (mới kiểm với 2594-D.1399 và 1610-D.415), xem lại trước 2027-01-31.
0. Quay video demo hướng dẫn dựng: dùng luồng panel chuẩn (.bat 0 → 1 → 2 → 3), không lấy túi 2 phom
   làm ví dụ đầu tiên vì cách ghép túi còn thử nghiệm.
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
