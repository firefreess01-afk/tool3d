# DECISIONS — quyết định quan trọng (mới nhất ở trên, vài dòng mỗi mục)

## 2026-12-24 — Vật bóng, rỗng (ca nhôm 7075/KL.1234): loại "Bóng / phản chiếu" (`shiny`, photo-only-rigid) — THỬ NGHIỆM
- **Chọn:** 5 khóa mới `multiface.photo_only_rigid_*`, mặc định chung tắt / như cũ, bật trong preset `shiny`:
  `turntable_dots` (`core/align_masks.py`: ghép ảnh bằng vật + chấm trắng trên bàn xoay, chỉ ở tư thế 1; không thấy chấm thì tự bỏ qua),
  `volumetric_masks: false` (không gọt lưới theo mask; vẫn còn hull trim theo đa số), `cavity_smooth: 0.04` (`core/cavity_smooth.py`: chỉ làm mịn trong lòng vật rỗng),
  `upright` (đứng theo tư thế 1), `soft_reject` (bỏ ảnh mờ khỏi bước tô nếu còn ảnh nét; dùng lại `core/photo_sharpness.py`).
- **Vì sao:** r1 mất quai, thành rách mà báo cáo vẫn SUCCESS. Thủ phạm: mask AI cắn mất ốp quai ở 2/164 ảnh (DSC02643, DSC02644), volumetric masks gọt xuyên cả cốc.
  Ngoài ra ảnh chụp lòng cốc không ghép được nếu chỉ dùng vật. r3: ghép 164/164 ảnh (r1 146), IoU trung vị 0,952 (r1 0,878), chữ khắc nét như ảnh gốc.
- **Bổ sung r4 (người dùng báo r3 nứt miệng, quai thừa mảng, đáy sứt, màu lì):**
  - `photo_only_rigid_consensus_mesh` (`core/depth_consensus.py`, `metashape_scripts/ms_depth_export.py`): chỉ giữ điểm độ sâu được ≥ 3 ảnh khác xác nhận CÙNG PHÍA vách
    và không bị đa số ảnh nhìn xuyên qua; chỗ thiếu lấy từ lưới Metashape; khép mặt bằng Poisson. Nguyên nhân nứt: ảnh tư thế đứng tạo "vòng ảo" dưới viền cuộn,
    vách chỉ dày ~1,6 mm nên lưới Metashape bị xuyên thủng. Hai tư thế KHÔNG lệch nhau (đo được ~0,1 mm).
  - `photo_only_rigid_depth_downscale: 1`: vật chỉ chiếm ~1/6 bề ngang ảnh; riêng khóa này đã hết phần lớn nứt và hiện chữ khắc trên lưới (đổi lại độ sâu lâu gấp ~3).
  - `cavity_smooth` khi có điểm tin cậy: lòng vật = mặt ngoài trừ độ dày vách nội suy (không làm mịn ụ giả nữa), làm mịn dọc theo vành miệng. **Lòng cốc nửa dưới là nội suy, không phải số đo.**
  - Loại mới `metal` (tách khỏi `shiny`): GLB 8K + `web_glb_metal_mask` (chỗ sáng xám = kim loại 0,6 / nhám 0,5; quai, sơn và chỗ kín như lòng cốc giữ nhám.
    Mức 0,9 / 0,42 đã thử, bỏ: lộ nhiễu độ sâu thành vết búa, lòng cốc đen). GLB 4K cũ mất ~1/3 độ nét, vật liệu phi kim làm nhôm trông như vôi.
  - Đã thử, bỏ: lọc độ sâu rồi để Metashape dựng lưới (hết vòng ảo nhưng khe nứt rộng thêm).
- **Đã thử, bỏ:** ghép bằng cả nền (164/164 nhưng nhiều ảnh nhảy sai chỗ, tới 90°); tự vá mask bị cắn (lấp cả nền tối cạnh quai, và không cần khi đã tắt gọt);
  Poisson trên chính lưới đã nứt (thêm lỗi; r4 dùng Poisson trên điểm đã kiểm chéo thì được).
- **Xét lại trước 2027-02-15:** kiểm trên ≥ 2 vật bóng nữa rồi cân nhắc bật cho `rigid-flip`, `plain`, `small`.

## 2026-12-22 — Áo trên manocanh: dựng đứng + cắt trụ (`multiface.photo_only_rigid_mannequin`)
- **Chọn:** `core/mannequin_frame.py`, bật trong preset `mannequin` và `mannequin-hard`, mặc định chung tắt. Trục đứng lấy từ chiều cầm máy (EXIF) của mọi ảnh,
  mặt trước = ảnh đầu tiên; trụ đỡ = đoạn thẳng mảnh dài thò xuống dưới thân, cắt tại chỗ nối đế; trụ cũng bị che trong mask texture.
  Preset `mannequin` thêm `metashape.calibrate_colors` (cân sáng giữa các ảnh, không đổi cân trắng) và GLB texture 8K.
- **Vì sao:** áo len 1582-D387 r1 ra lộn ngược (khung PCA), trụ thành gai và lọt vào cạnh dài nhất dùng tính tỉ lệ. r3: đứng thẳng, hết trụ,
  chênh sáng áo trước/sau 23 → 15 mức.
- **Bổ sung r4 (hết vẻ "nhựa chảy"):** GLB vải không phản chiếu (`web_glb_specular: 0`, `web_glb_roughness: 1`; trước 0,25/0,75 phủ bóng và viền trắng ở góc xiên);
  lưới master 1,5 triệu mặt (`photo_only_rigid_max_faces`, `..._max_uv_faces`): lưới gốc 2,75 triệu mặt có vân móc thật, giảm còn 300 nghìn thì vân thành gợn;
  GLB 500 nghìn mặt + normal map 4K; `flatten_end_caps` làm phẳng mặt cắt đùi / cổ manocanh. Làm mịn thêm (60–150 vòng Taubin) đã thử, bỏ: xóa vân móc thật.
  Kiểm tra GLB phải render có ánh sáng; render phẳng (chỉ màu) không lộ lỗi vật liệu và lưới.
- **Đã thử, bỏ:** căn ảnh dùng cả nền phòng (r2). Căn đủ 80/80 ảnh thay vì 76, nhưng 4 ảnh chụp từ dưới lệch nhẹ so với manocanh, volumetric mask
  gọt khuyết gấu áo; IoU 0,966 → 0,960. Bỏ điểm nền rồi tối ưu lại camera không cứu được (0,959).
- **Xét lại trước 2027-02-15:** kiểm trên ≥ 2 áo manocanh nữa; `mannequin-hard` chưa chạy thật với khóa này.

## 2026-12-22 — Loại hiện vật "Tấm cứng mỏng 2 mặt" (`plate-2side`, photo-only-thin) — THỬ NGHIỆM
- **Chọn:** lược nhôm 7330 KL.1448 (160 mm, răng 1,3 mm, khe 1,5 mm) chạy photo-only-thin với 4 khóa mới, mặc định tắt / như cũ:
  `thin_ortho_size` (đường bao 2048 px thay 768), `thin_outline_refine` (`core/outline_refine.py`: ghép 2 mặt theo đường bao ở độ phân giải đầy đủ, góc/tỉ lệ liên tục),
  `thin_rim_clean` (dải làm sạch mép 4 px; mặc định cho giấy tô lại 80 px texel xám → xóa sạch răng kim loại),
  `thin_direct_fill` (`core/thin_direct_fill.py`: texel mặt Metashape bỏ trống được tô thẳng từ 4 ảnh chụp từ trên xuống nét nhất).
  Pipeline tấm mỏng nay cũng đọc `metashape.ghosting_filter`. "Lược" chuyển khỏi loại "Nhiều chi tiết nhỏ / đan".
- **Vì sao:** r1 (cấu hình giấy) ra răng sọc: Metashape để trống cả hàng răng mặt B dù chiếu trúng mask 98,8 % (tắt ghosting filter không đỡ),
  còn bước tô mép xóa phần còn lại. r5 có đủ 45 răng mang màu ảnh thật 2 mặt.
- **Bổ sung r6 (cùng ngày):** tô bổ sung không lấy trung bình 4 ảnh nữa (ảnh lệch 1–3 px làm răng mặt B mất ~80% chi tiết) mà lấy
  ảnh nét nhất thấy texel, ảnh kém hơn chỉ lấp chỗ thiếu (thay hẳn cách cũ). Khóa mới `thin_direct_fill_mode: all` tô lại cả 2 mặt từ ảnh
  (Metashape mosaic hay chọn ảnh xa: chữ khắc nét 43 so với 59 của ảnh tốt nhất) và bỏ cân màu (đã là màu ảnh; cân p15/p50 làm lược tối 119→115).
  `thin_rim_mode: metal` (`_metal_rim_fill`): diềm = màu dải mép làm mượt theo chu vi + hạt xước mặt phản chiếu qua đường bao, thay vì
  chép mép thành sọc xuyên chiều dày (trông như nhựa). `metashape.web_glb_metallic/roughness` cho vật liệu GLB (preset: 0 / 0,75 — xem dòng dưới).
  `metashape.web_glb_bake_normal: false` (preset): normal map nướng từ master vẽ răng cưa lên thành diềm mỏng, lộ rõ khi vật liệu bóng;
  lưới tấm phẳng mượt nên normal map không thêm chi tiết.
  Đổi vật liệu cùng ngày: 0,5/0,5 bị loang trắng-xanh trên trình xem Google (phản chiếu ảnh môi trường của viewer). Chốt kim loại 0 /
  nhám 0,75 cho nghiệm thu bảo tàng: màu ảnh đã chứa độ bóng thật, viewer nào cũng ra cùng màu, giá trị trung gian không có nghĩa vật lý.
  Bản 0,2/0,6 chỉ để trình bày (tạo tay, không thành tùy chọn preset).
- **Xét lại trước 2027-02-15:** bật mặc định cho photo-only-thin nếu không làm xấu ≥ 2 bức thêu / giấy cũ; không thì giữ riêng cho loại này.

## 2026-12-21 — `rigid-multiface`: 1 buổi chụp chính + buổi khác chỉ lấp phần thiếu (`multiface.rigid_primary_pose`) — THỬ NGHIỆM
- **Chọn:** khi đặt `rigid_primary_pose` (pose id hoặc tên thư mục ảnh, vd `mat-tren`), Metashape tô texture 2 lượt trên cùng UV: chỉ camera buổi chính, rồi chỉ camera buổi khác. `core/rigid_primary_fill.py` đo trên STL vùng buổi chính nhìn yếu (< 2 ảnh tốt hoặc kém hẳn buổi kia), bỏ mảng nhỏ (< 400 mm² hoặc < 15% mảng lớn nhất, vd mặt dưới dây quai rời), lấp vùng đó từ lượt 2 (tần số thấp chuyển dần 8 mm, chi tiết lấy nguyên 1 nguồn, cân màu theo dải nối). Mặc định `""` = trộn mọi camera như cũ.
- **Vì sao:** gùi 1108-M.953: sau khi P1a khớp buổi `mat-tren` tốt hơn (7,4→3,7 px), Metashape trộn 2 buổi còn lệch ~0,5 mm trên cùng mặt → vân đan mờ hơn r1 ~15%. `mat-tren` phủ tốt 92,7% bề mặt, chỉ thiếu đáy (`mat-day` thấy đáy 8,2 px/mm).
- **Kèm (2026-12-22) `rigid_unseen_fix`** (`core/rigid_unseen_fix.py`, chỉ chạy khi có buổi chính): mặt không ảnh nào thấy rõ (mặt dưới dây quai, khe đáy) → lấy vân mặt đối diện xuyên độ dày (dây ~2 mm, 2 mặt bện giống nhau), không được thì nhân bản vân bề mặt gần nhất trong 3D. Đây là texture suy ra, không phải ảnh chụp — ghi chú khi nghiệm thu. Cân màu phần lấp chỉ theo độ sáng (bản đầu cân cả độ tương phản làm khung đáy xỉn).
- **Xét lại trước 2027-02-15:** bật mặc định nếu thắng trên ≥ 3 hiện vật rigid-multiface (độ chi tiết cận cảnh không giảm, không lộ đường nối); không thì xóa.

## 2026-12-21 — Sửa lỗi cắt mảng `chunk.cameras[before_n:]` khi gộp tư thế `rigid-multiface`
- **Chọn:** Trong `metashape_scripts/ms_multiface_texture.py` (mode `rigid-multiface`), xác định camera mới thêm bằng `existing_keys = {c.key for c in chunk.cameras}` → `[c for c in chunk.cameras if c.key not in existing_keys]` thay vì `chunk.cameras[before_n:]`.
- **Vì sao:** Metashape sắp xếp lại `chunk.cameras` theo thứ tự chữ cái khi gọi `addPhotos()`. Trên hiện vật gùi `1108-M.953`, ảnh `pose_2` (`DSC01419..`) đứng trước `pose_1` (`DSC05798..`), nên `chunk.cameras[221:]` cắt nhầm vào 160 camera cuối của `pose_1` và tắt hết chúng trong khi bỏ trống toàn bộ 160 camera `pose_2` (khiến lòng gùi & hộc đáy đen kịt). Dùng `c.key` miễn nhiễm hoàn toàn với thứ tự tên file.

## 2026-12-21 — Khóa hướng 0°/90°/180°/270° mặt B cho `thin-2sided` + tự đọc `kt.txt`
- **Chọn:** (1) `core/thin_pattern_sync.py` thêm `verify_thin_back_orientation_by_pattern` (gọi sau khi đăng ký `pose_2` trong `multiface_orchestrator.py`, cờ `multiface.thin_pattern_orientation_check`, mặc định bật): so tương quan biên họa tiết xuyên vải (`_edge_map` + FFT peak NCC trong ±8 mm) giữa mặt A và mặt B ở 0°/180° (thêm 90°/270° khi gần vuông `< 1.25`), kèm chốt bảo vệ silhouette IoU; áp xoay + tinh chỉnh 4 bậc khi `NCC >= 0.12` và tăng `>= 0.06`. (2) `core/batch_manager.py` thêm `read_size_mm_from_kt_txt` tự điền kích thước từ `kt.txt` vào cả tab Dựng 3D và tab Hàng loạt.
- **Vì sao:** Lô 12 hiện vật mỏng 2 mặt (`20-12`) có 2 bức thêu đối xứng chữ nhật/gần vuông (`9352D-2127` nền cam/trắng và `9185D-2117` khăn trắng góc thêu) bị xoay ngược mặt B 180° khi chỉ khớp đường bao. Kiểm trên 5 bức thêu thật của lô: giữ nguyên 0° cả 5/5 khi đúng, bắt và sửa chuẩn 180° cả 4/4 bức có họa tiết (`9352D`: `0.582→0.743`, `9185D`: `0.510→0.686`, `12724D`: `0.404→0.605`, `9164D`: `0.523→0.886`).

## 2026-12-19 — Quạt xếp nếp 2 mặt (829-M674), loại hiện vật `fan` — THỬ NGHIỆM
- **Chọn:** dùng lại `photo-only-thin` (ghép theo hình thêu xuyên vải + đường bao), thêm tùy chọn, mặc định giữ như cũ:
  `thin_z_clamp_mm` (3,5 → 25 cho quạt), `thin_keep_holes_mm2` (giữ khe nan), `thin_grid_res`, `thin_rim_mode: bleed`.
- **Vì sao:** nếp quạt thật ±10–15 mm; mức kẹp 3,5 mm dành cho khăn cắt phẳng nếp, và mọi lỗ bị lấp. `perimeter` (thiệp)
  tô lại 2–4 mm quanh mép nên làm hỏng ren; `bleed` chỉ thay điểm lệch màu (bàn, cúc mốc) sát đường bao ngoài.
- **Tách file:** phần dựng tấm + UV từ `ortho_stitch_matcher.py` sang `core/thin_heightfield.py`.
- **Xem lại trước 2027-01-31:** mới kiểm trên 1 quạt. Đạt trên vài quạt nữa → bỏ nhãn thử nghiệm; không → xóa.

## 2026-12-19 — Ghép túi vải chụp 2 phom (`core/cloth_bag/`) — THỬ NGHIỆM, mặc định tắt
- **Chọn:** cách ghép mới cho `photo-only-soft`: `multiface.photo_only_merge: cloth-bag`, bật bằng loại hiện vật
  "Túi vải 2 phom (ghép đáy)" trong panel. Thân + miệng 100% từ tư thế đứng; tư thế lật chỉ cho miếng đáy,
  cắt đúng thớ vải của mép chân túi rồi trải lại (ARAP, giữ chiều dài vải).
- **Vì sao:** `joint`/`chunks`/`rim` giả định túi không đổi phom nhiều; 1610-D.415 và 2594-D.1399 đổi phom mạnh
  nên đáy lệch, tràn lên thành hoặc bị nội suy. Cách này lấy từ 2 lần ghép tay đã đạt.
- **Vải ít hoạ tiết:** dò hoạ tiết cả lưới cùng lúc (`match._agree`), điểm khớp tính theo độ tương phản, nên vài mốc rõ
  (vết bẩn, miếng vá, đường may) kéo vùng trơn theo. Bỏ cách mỗi ô tự chọn: trên 1610-D.415 nó cắt đáy sai.
- **Đơn vị:** mọi ngưỡng tính theo khung chuẩn hóa (nửa chu vi túi = 4,65), không phụ thuộc cỡ túi.
- **Kích thước nhập:** bề ngang khi trải phẳng (= nửa chu vi), vì đó là số đo người dùng có trong hồ sơ.
- **Xem lại trước 2027-01-31:** đạt trên nhiều túi → đổi "2 mặt lật, đổi phom" sang cách này và bỏ `chunks`; không → xóa.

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
