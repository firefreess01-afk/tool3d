# NOW — đang làm gì (cập nhật trước mỗi lần SYNC → 2)

Cập nhật: 2026-12-29

## Vừa xong
- **Chuẩn bị bàn giao máy, sao lưu hiện vật (2026-12-29), chưa chép món nào.** Tab Sao lưu, gói "Bản cuối, sửa được" → "Bản chốt / mới nhất" + tick thêm khăn 9172D-2105 r3: 33 thư mục, khoảng 117 GB.
  STL quét gốc của 16 món có scan đã thêm vào `input/` của output (liên kết cứng) nên gói lấy kèm. Khôi phục phải dùng `python -m core.source_pack --restore <file.zip>`, không chỉ giải nén; đã thử với kim móc r5 (đủ file, mở được project).
  1183-M1028: tab báo thiếu 96 ảnh nhưng gói có sẵn ở `input/jpg/matA`, mở Metashape thì trỏ lại. Chép tay thêm: `8393N-101/hau_ky` (bản sửa nắp) và các món dựng ngoài tool (1610-D.415, 2594-D.1399, 7897-S.407, 1595-D100, 1585-D.390, 2392, 8657N250).
- **Thùng tôn 6787KL.946** (`29-12`, chỉ có ảnh, 34 cm; sheet "Render lỗi": mất quai, tối): **r2** (`output_6787KL.946_metashape_r2_20261228`, cùng lưới r1) đủ quai + móc khóa. Mask SAM 2.1 có sẵn cắt mất quai và viền đáy → làm lại bằng `birefnet-general` (4 ảnh đáy giữ mask cũ), ở `input/masks`.
  r1 bị người dùng chê nhợt, bệt → r2 lấy đốm màu từ 11 ảnh nét + tắt phản chiếu GLB; đã thử NaturalBlending, không chọn (`DECISIONS.md`). **Chờ người dùng duyệt r2**, duyệt thì thêm vào `BAN_CHOT.md`.
- **Khăn 9172D-2105** (`file3d/20-12`, có STL; sheet "Render lỗi": viền lem đen): r2 đã chốt nhưng sau đó người dùng thấy hình chim lệch + mờ → **r3** (`output_9172D-2105_metashape_r3_20261228`) sửa cả hai. **Chờ người dùng duyệt r3**, duyệt xong thì đổi dòng trong `BAN_CHOT.md`.
  Khóa bật riêng cho món này, mặc định vẫn tắt: `thin_edge_clean`, `thin_even_shading`, `thin_relief_sync`, `thin_closeups` (`DECISIONS.md`). Khăn khác (3 khăn r2 lô `25-12`, lô `20-12`) có thể có cùng lỗi lệch + bỏ ảnh gần: chưa kiểm.
  Lược 7330 r6 đã tới giới hạn ảnh. Các món khác Mạnh phụ trách trong sheet chỉ có dữ liệu trên Google Drive.
- **Thúng/giỏ 181m-32 r5** (`28-12`, cùng ảnh + STL với `25-12`, mask mới SAM 2.1; `output_181m-32_metashape_r5_20261228`): dựng lại bằng cấu hình r3, mask r3 trừ bóng đổ. Cổng chất lượng ĐẠT, nhưng **ngang r3/r4, không hơn**
  (30 ảnh, 968 ô: độ giống ảnh 0,649 so với 0,652 / 0,659; ảnh `so_sanh_r3_r4_r5.jpg`). **Người dùng đã chốt r4 (2026-12-28).** Mask SAM 2.1 cắt mất vành ở DSC00387, DSC00402, DSC00451.
- **Gói bàn giao** ở `ban_giao_20261228/` cạnh thư mục tool. `pack_for_new_machine.ps1` nay lấy tool mask theo `config.local.yaml` (trước đóng nhầm bản v4.0 trong `tools\`). Chưa thử cài trên máy trắng.
- **Kim móc 6526KL685** (`28-12`, có STL): panel để nguyên hỏng (r1), r2 dựng được nhưng đầu móc đen, r3 hết đen nhưng chữ "0.90 mm" mờ, mở ra kim chĩa xiên; r4 lấy chi tiết mặt chữ từ ảnh DSC09437, kim nằm ngang; bản mới nhất là **r5** (`output_6526KL685_metashape_r5_20261228`) = r4 + chất liệu kim loại 0,75 / 0,42 (`DECISIONS.md`). Ảnh đã chia 3 tư thế ở `thu_kim_moc/6526KL685/` cạnh thư mục tool.
  Cách làm mới đang tắt mặc định (`DECISIONS.md`); máy này chỉ bật `rigid_outline_register: fallback`. Còn lại: STL thiếu ngạnh móc (~2 mm), cổng báo "Cần xem lại" vì vậy. 25/108 ảnh không ghép được. **Chờ người dùng duyệt r5.** Bước tiếp: đưa cấu hình r3 (trừ tên ảnh) vào preset `thin-long`; tự nhận chỗ lật từ ảnh.
- **Cổng chất lượng + hàng đợi qua đêm** trong tab Hàng loạt (`DECISIONS.md`), bật ở `config.local.yaml` của máy này. **Phải khởi động lại panel** mới có. Chưa chạy thật một đêm nhiều món. Bước tiếp: treo thử 3–5 món; cho AI xử lý riêng các món "Cần xem lại".
- **Panel nối với tool mask mới (v4.1)** qua `mask_cli.py`, tự chọn model theo loại (`auto_mask.model: auto`, đang bật ở `config.local.yaml` của máy này; `DECISIONS.md`). Vật mảnh dùng `sam2-auto`, không cần chấm tay. Bước tiếp: kho Git riêng cho tool mask rồi mới gỡ bản trong `tools\`.
- **Panel nhìn ảnh để gợi ý loại hiện vật + model tool mask** khi bấm Quét (`recognize` trong config, bật ở `config.local.yaml` của máy này; `DECISIONS.md`). Bước tiếp: đo trên món mới, đo model mask theo từng loại. Tab Hàng loạt đã có: tự điền loại, món chưa chắc tô vàng.
- **Gối 9167D-2100, dựng thử 2 bản** ở `thu_goi/9167D-2100/` cạnh thư mục tool: `ra_co_stl`, `ra_khong_stl`, ảnh `so_sanh_voi_mau.jpg`. Hai cách mới, **mặc định tắt**, preset `pillow` chưa đổi (`DECISIONS.md`).
  Bước tiếp: thử two-shell trên goi-1, 1729-D534; báo NEEDS_REVIEW khi IoU thấp (goi-1 hỏng vẫn báo COMPLETED). **Chờ người dùng duyệt.**
- **Mỗi hiện vật một bản chốt, tự đủ để sửa tiếp:** bảng ở `BAN_CHOT.md`. Đã gom dữ liệu còn thiếu vào bản chốt và mở thử toàn bộ project Metashape + file Blender. **Bản cũ chưa xóa, chờ người dùng đồng ý** (khoảng 58 GB).
  Ghép "điểm tốt nhất của mọi bản" (so từng ô với ảnh gốc, chấm bằng nhóm ảnh riêng): chỉ **giỏ 181m-32** đáng ghép → đã dựng **r4** (`output_181m-32_metashape_r4_20261227` = r3 + chi tiết mặt ngoài phía đáy của r2,
  script `work/cach_dung_r4/`, ảnh `so_sanh_r3_r4/`): vùng ghép khớp ảnh 0,551 → 0,617, chỗ khác giữ nguyên. **Người dùng đã chốt r4 (2026-12-28).** Các món khác bản chốt đã hơn hoặc ngang mọi bản cũ.
- **Gói sao lưu "Bản cuối, sửa được" (`final_edit`)** thay gói "Lưu trữ đầy đủ": có ảnh gốc, `.psx`, Blender, dữ liệu nguồn; mặc định chọn bản theo `BAN_CHOT.md`. Đã xuất, khôi phục và sửa thử giỏ r4 + lược r6.
  Cả 29 hiện vật khoảng 83 GB (11 món trong bảng khoảng 40 GB). Chưa sao lưu thật món nào: **chờ người dùng chọn ổ đích**. Sao lưu và kiểm tra xong mới bàn xóa bản cũ.
  Còn lại: project của 1183-M1028 trỏ tới 96 ảnh ngoài thư mục output (gói sẽ báo "Cần xem"); chạy `python -m core.agisoft_export` cho nó trước khi sao lưu.
  `*_polish.blend` của vật có texture 2 trang (181m-32, 1108-M.953, 8393N-101): tool đã sửa để tô được cả 2 trang, nhưng file cũ phải tạo lại (`python -m core.blender_polish build <output> --overwrite`); mới làm cho 2 bản gùi trong thư mục thử.
  Khoảng 15 project gộp nhiều tư thế xuất trước 2026-12-27 có thể thiếu mask của tư thế 2 trong khung gộp (`DECISIONS.md`), chưa sửa.
- **Thử bố cục "mỗi hiện vật một thư mục"** (`core/artifact_folder.py`, `DECISIONS.md`): gùi 1108-M.953 (r5 + p1) xếp ở `hien_vat_thu/` cạnh thư mục tool, mở và sửa được. Panel chưa đổi. Bước tiếp: tùy chọn nơi lưu trong panel, dựng thử một món nhỏ.
- **Lô 2 món `25-12`: giỏ mây 181m-32 và dao 6700-kl859** (panel tự đề xuất SAI loại cho cả hai; loại đúng: giỏ = `fine-detail`, dao = `thin-long`):
  - **Giỏ 181m-32** (có STL): bản dựng bằng tool là **r3** (`output_181m-32_metashape_r3_20261226`), bản chốt đề xuất là r4 ghép (xem trên). r1 lệch xoay 8,7°; r2 mờ và loang màu trong lòng (người dùng báo).
    r3 = `registration.axisym_tiepoint_azimuth` + mask bớt viền trắng + 4 khóa `multiface.rigid_focus_masks / rigid_even_photos / rigid_weave_gaps / rigid_glb_blender`
    + GLB 8K (nhám 1.0, không phản chiếu, không AO vì ảnh đã có bóng thật); đủ trong `ui_run_config.yaml` của r3. Còn lại: STL bịt kẽ đan (dải đan thưa sát dưới vành còn lem tối, ảnh
    `so_sanh_r2_r3/sat_vanh_anh_r2_r3.jpg`) và thiếu sợi mây lỏng ở vành. 
    Bước tiếp: thử 4 khóa này trên ≥ 2 vật lòng sâu nữa rồi quyết bật mặc định.
  - **Dao 6700-kl859** (chỉ có ảnh; lưỡi 230 mm tính từ mặt khâu tới đầu móc → cả dao 606,5 mm): bản mới nhất là **r5** (`output_6700-kl859_metashape_r5_20261226`)
    = r4 (lỗ thông Ø 5,7 mm ở gốc lưỡi, sáng hơn 1,39 lần, lưỡi nét hơn) + dựng lại 4 cm đầu móc: r3/r4 bị răng cưa, tấm móc bo tròn và hụt 1–2 mm vì mask AI cắt cụt.
    Làm tay cho riêng dao này, script ở `work/cach_dung_r5/` (tự đủ, không cần r3, r4 nữa; xem `HUONG_DAN_SUA.md` trong output), **chưa có trong panel**: panel dựng lại sẽ ra như r3.
    Ảnh so sánh `so_sanh_r4_r5/` (r5), `so_sanh_r3_r4/` (r4). **Người dùng đã chốt r5 là bản cuối (2026-12-27).**
    r3 (`output_6700-kl859_metashape_r3_20261226`): khóa
    `multiface.photo_only_rigid_dots_per_pose`. r1 vỡ, r2 cụt tấm móc: không dùng. Lưới dựng từ viền ảnh nên rãnh nứt trên cán chỉ có trong texture.
  - Cả hai khóa đang **tắt mặc định** (`DECISIONS.md`). Auto-QA chưa chạy cho 2 món này (hết lượt Gemini trong ngày). **Chờ người dùng duyệt.**
- **Góc nhìn ban đầu chuẩn cho mọi hiện vật** (`core/view_orient.py`, bật mặc định; `DECISIONS.md`, `README.md`): tự căn thẳng + AI chọn mặt trước, chiều đứng;
  ảnh `qa_goc_nhin.png` trong output. Output cũ chưa đổi; muốn đổi: `python -m core.view_orient output_X --evaluate`.
- **Lô 3 khăn thêu 2 mặt `25-12`** (12895D-2576 hoa sen, 8211D-1923(1) "Hạnh Phúc", 8211D-1923(2) "Ngày Mai"; có STL): bản tốt nhất là **r2**
  (`output_*_metashape_r2_20261225`). r1 có mảng sáng tối loang trên vải (cả 3) và vệt đúp ở khung xanh (8211D-1923(1) mặt A), Auto-QA không bắt được. r2 sửa bằng khóa mới
  `multiface.thin_even_shading` (`core/photo_shading.py`, `DECISIONS.md`), **mặc định đang tắt**: panel chạy khăn mới vẫn ra như r1 cho tới khi bật trong config.
  Ảnh so sánh: `so_sanh_r1_r2/` trong từng output. r2 chưa chạy Auto-QA. Còn lại: 8211D-1923(1) mép tua có vệt tối hẹp ở góc trên trái mặt A (có cả ở r1). Đã đặt lại trục xem GLB + view OBJ
  theo yêu cầu (hoa sen xoay 90°, "Hạnh Phúc" 180°, cả 3 căn thẳng theo mép; khóa `web_glb_deskew` + `web_glb_turn_deg` trong `ui_run_config.yaml` từng món). **Chờ người dùng duyệt r2.**
- **Ca nhôm khắc chữ 7075/KL.1234** (`file3d/24-12/coc sat`, `output_7075_KL.1234_metashape_r4_20261224`, preset mới `metal` "Kim loại sáng"): r4 là bản tốt nhất
  (r3 nứt miệng, quai thừa mảng, đáy sứt; ảnh so sánh `so_sanh_r3_r4/`). **Kích thước là số tạm** (94,8 mm gồm quai, suy từ đường kính 70 mm): chờ số đo thật.
  Còn lại: vết lõm nhẹ trong lòng dưới viền cạnh quai, vài vụn nhỏ cuối quai; nửa dưới lòng cốc là nội suy. Preset `metal` chưa chạy trọn từ đầu (r4 dùng lại ghép ảnh + độ sâu).
  Project r4 đã trỏ về ảnh trong chính nó (2026-12-27), không cần r2, r3 nữa.
- **Áo len móc trên manocanh 1582-D387** (`output_1582-D387_metashape_r4_20261222`, photo-only-rigid, preset `mannequin`): r4 là bản tốt nhất (r2 hỏng gấu áo, r3 bóng như nhựa).
  Preset manocanh nay tự dựng đứng + cắt trụ (`core/mannequin_frame.py`, `DECISIONS.md`). **Kích thước đang là số tạm** (758 mm từ cổ manocanh đến
  đầu ngón tay): chờ số đo thật. Còn lại: vệt vàng nhỏ dưới gấu sau, mặt trước còn tối hơn mặt sau.
- **Lược kim loại 7330 KL.1448** (photo-only-thin, 160 mm, dày 1,3 mm ước tính; bản chốt `output_7330_KL.1448_metashape_r6_20261222`).
  Loại mới **"Tấm cứng mỏng 2 mặt"** (`plate-2side`): tô 2 mặt thẳng từ ảnh nét nhất (`core/thin_direct_fill.py`, bỏ lấy trung bình),
  bỏ cân màu, diềm kiểu kim loại (`thin_rim_mode: metal`), GLB lì kim loại 0 / nhám 0,75 cho nghiệm thu bảo tàng, không nướng normal map
  (chi tiết `DECISIONS.md`). Chữ khắc mặt A nét gần gấp đôi r5. Ảnh so sánh: `so_sanh_r5_r6/` trong output. Bản trình bày ánh kim nhẹ:
  `*_kimloai0.2.glb`. Hồ sơ nghiệm thu cần ghi: diềm là phục dựng, độ dày là ước tính (nên đo thước kẹp).
- Gùi 1108-M.953: **người dùng chốt giữ 2 bản (2026-12-27)**: **r5** (tốt nhất từ scan, bản chính) và **p1** (từ ảnh thuần; thủng đáy, quai có mảng đen nhưng đúng vị trí hơn).
  p1 nay có project Metashape + 381 ảnh như r5. Sửa lỗi `ms_export_project.py`: chunk "Gộp các tư thế" chỉ dùng mask của tư thế đầu (đã sửa sẵn trong project r5, p1);
  **project nhiều tư thế xuất trước 2026-12-27 của các món khác chưa sửa** → tô lại màu trong chunk gộp có thể lem nền.
  Thư mục `model-photo/` trong r5 là bản chép của r5, không phải p1. `file3d/21-12(fix)/old_Son` không phải do tool này làm: không tính, không đụng.
- **Trước khi sao lưu thật:** 8393N-101 đang trỏ bản chưa sửa nắp, bản sửa ở `file3d/8393N-101/hau_ky`; tab Sao lưu không thấy các món dựng tay trong `file3d`
  (1610-D.415, 2594-D.1399, 7897-S.407); 18 món một bản chưa so với ảnh gốc (1183-M1028, 2296D1101 chưa có ghi đánh giá). **Chờ người dùng đồng ý làm.**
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
