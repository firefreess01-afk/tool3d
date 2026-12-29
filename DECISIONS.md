# DECISIONS — quyết định quan trọng (mới nhất ở trên, vài dòng mỗi mục)

## 2026-12-28 — Texture Mosaic bị bệt trên kim loại cũ (thùng 6787KL.946) — THỬ NGHIỆM, mặc định tắt
- Đo trên 33 ảnh, tương phản đốm 1-6 mm so với ảnh / lệch màu dE: Mosaic 0,84 / 6,0; Natural 0,94 / 7,4 (nhiễu hạt x1,5); Natural không làm nét 0,99 / 7,6 (tối hơn, in vệt lóa lên nắp); Mosaic + 11 ảnh nét 0,93 / 6,0 → **chọn cách cuối**.
- `multiface.rigid_detail_sigma_px: 40` + `rigid_detail_photos` (ảnh nét, nhìn thẳng, phủ kín vật; hiện chọn bằng script ngoài tool), ~35 giây/ảnh. `rigid_detail_photos` và `rigid_unseen_min_cos` nay chạy cả cho `photo-only-rigid`.
- Lấp mặt chỉ thấy xiên: chỉ lấy màu từ bề mặt cùng hướng (quai dày 2 mm từng nhận màu sáng của mặt trên).
- `web_glb_specular: 0` cho vật tối, nhám: 0,25 phủ ánh trắng làm GLB nhợt.
- NaturalBlending tự chia lại UV (2 trang), không dùng được với UV chung. Xét lại trước 2027-02-08: tốt trên ≥ 2 vật nữa → tự chọn ảnh trong tool; không → xóa.

## 2026-12-28 — Ảnh mờ đã loại không tính vào tỉ lệ ghép của tư thế
- `joint_alignment_quality` và bước ghép chunk chia cho số ảnh ĐANG DÙNG, không phải mọi ảnh trong thư mục. Thùng 6787KL.946: 403/403 ảnh ghép được nhưng tư thế úp bị loại vì 92/162 ảnh mờ đã tắt (70/162 < 50%), mất ~17 phút dựng lại.
- Tư thế không còn ảnh nào vẫn bị coi là chưa ghép. Test: `tests/test_focal_pose_split.py`.

## 2026-12-28 — Khăn 2 mặt có STL: hai mặt ghép ngược 180° và viền dính màu bàn (9172D-2105)
- **Sửa lỗi (bật sẵn):** bước kiểm tra hướng theo hình thêu chấm cả khung đen quanh vùng so sánh, nên hướng nào cũng ~0,48–0,52 và bỏ sót khăn chỉ có hình nhỏ. Nay render rộng hơn vùng chấm: trên 14 khăn đã dựng,
  hướng đúng luôn cao nhất và gấp ≥ 1,8 lần hướng kế tiếp. Thêm ngưỡng cho hình nhỏ (≥ 0,07 và gấp đôi mọi hướng khác).
- Khi hai mặt lệch hướng, xoay mặt nào khớp đường bao STL kém hơn (`turn_front_instead`); trước đây luôn xoay mặt B.
- **Dọn viền (`multiface.thin_edge_clean`, `core/thin_edge_clean.py`) — THỬ NGHIỆM, mặc định tắt:** lưới lấn ra ngoài vải 0,5–1 mm nên dính màu bàn. Trong 2 mm sát mép, chỗ ngả về màu bàn lấy lại màu vải ngay phía trong, cùng mặt.
  Đo trên r1: vệt đen 62 → 2 mm² cả 2 mặt, lỗ chỉ giữ nguyên. Khăn tối trên bàn tối thì bỏ qua.
- **Khớp màu vào hình thêu nổi (`multiface.thin_relief_sync`, `core/thin_relief_sync.py`) — THỬ NGHIỆM, mặc định tắt:** mép bản quét rộng hơn vải ~1 mm nên khớp theo mép đẩy màu lệch 1,6 mm so với chỉ thêu nổi (người dùng thấy bóng đôi ở r2).
  Mốc mới là độ dày tấm quét (nếp gấp triệt tiêu, còn chỉ thêu + gờ viền); lệch còn 0,1–0,2 mm. Cần STL quét đủ 2 mặt. Khớp được thì bỏ bước đồng bộ họa tiết A/B.
- **Dùng ảnh chụp gần (`multiface.thin_closeups`) — THỬ NGHIỆM, mặc định tắt:** trước đây loại mọi ảnh không thấy trọn khăn, mất đúng ảnh nét nhất (15–29 px/mm so với 7). Bật cùng `thin_even_shading`. Độ tương phản chi tiết quanh hình thêu gấp 1,7–2,7 lần r2.
- **Bỏ:** `fill_rim_from_faces` có sẵn cho luồng này (lấp theo vị trí trên ảnh texture, dễ lấy màu mảng khác khi texture chia nhiều mảng).

## 2026-12-28 — Chi tiết nhỏ lấy từ một ảnh chỉ định (`multiface.rigid_detail_photos`) — THỬ NGHIỆM, mặc định tắt
- Kim móc 6526KL685: Metashape trộn nhiều ảnh lệch nhau 1–2 px, chữ khắc "0.90 mm" nhòe và lấm tấm chói. Tăng cỡ texture vô ích (texture ~238 điểm/mm, ảnh chỉ 17–20 px/mm).
- Chọn: giữ màu nền, thay phần chi tiết nhỏ bằng chi tiết của 1 ảnh do người chỉ định (`core/rigid_detail_photo.py`), bớt vệt chói chạy dọc thân, bỏ sát mép mask. Độ nét so với chính ảnh DSC09437: r3 45% → r4 72%.
- Bỏ: máy tự chọn ảnh theo độ chính diện (gần như không nét hơn, in thêm vệt chói).
- Bỏ: gộp 15 ảnh cùng mặt (giống ảnh để riêng 0,69 → 0,73 nhưng nhạt đi rõ), khử nhòe (0,67). Không dùng AI upscale: vẽ thêm chi tiết không có thật. Muốn nét hơn phải chụp gần hơn.
- Chất liệu (r5): `web_glb_metallic` / `web_glb_roughness` trước đây bị bỏ qua khi GLB do Metashape xuất (luôn 0 / 1, đồng trông như gỗ); nay được ghi vào GLB (`apply_glb_material`, sửa lỗi). Kim móc dùng 0,75 / 0,42, chọn bằng mắt.
- Lưu project Metashape bị chặn ("Access is denied", phần mềm khác giữ thư mục): bước dựng texture nay tự lưu lại tối đa 5 lần (`save_doc`), trước đây hỏng cả lượt dựng dù GLB đã xuất.
- Góc nhìn: que dài mà AI không biết chiều đứng nay được đặt nằm ngang màn hình (`lay_long_axis` trong `core/view_orient.py`, **bật sẵn** vì là sửa lỗi: r3 chỉ thấy nửa chiều dài). Que đang đứng thẳng thì giữ nguyên.

## 2026-12-28 — Vật mảnh, bóng, có STL (kim móc 6526KL685, dài 116 mm, rộng 2 mm) — THỬ NGHIỆM, mặc định tắt
- **Vì sao:** panel để nguyên không ra được mô hình (r1): ghép chung mọi tư thế chỉ còn ít điểm trên thân kim, khớp STL theo điểm ghép lỗi. Dựng được rồi (r2) thì 6,8 % bề mặt đen, có cả đầu móc.
- **Khớp bằng viền bóng** (`core/outline_register.py`, `multiface.rigid_outline_register`: off / fallback / always): khớp STL vào viền mask của mọi ảnh cùng lúc, lệch 1,5–1,7 px (~0,08 mm), khoảng 50 giây một tư thế.
  Chữ khắc còn lệch STL khoảng 0,5 mm dọc trục: vật gần như tròn xoay nên viền không giữ được vị trí tốt hơn. `fallback` chỉ chạy khi cách cũ lỗi.
- **Mặt bị bỏ trống:** kiểu mosaic giao cả mảng cho một ảnh, ảnh đó bị mask che thì để đen dù ảnh khác thấy. `rigid_unseen_average` lấp bằng texture trung bình cùng UV; `rigid_unseen_min_cos` nội suy lại dải mà mọi ảnh chỉ thấy xiên (phản chiếu mặt bàn).
- **Sửa lỗi, luôn bật:** bước tô chỗ trống dựa vào kênh alpha mà trang RGB không có nên im lặng bỏ qua, nay nhận theo màu đen tuyệt đối và chép vân gần nhất (20 output cũ có vết đen, đều ≤ 1,2 %); `ghosting_filter` trong config trước đây không tới loại nhiều tư thế;
  ghép chung hỏng thì chuyển sang từng tư thế; cổng chất lượng không dừng ở bước ghép chung và không chấm nó khi đã bỏ.
- **Cấu hình r3:** `mask_erode_px 2`, `ghosting_filter false` (bật thì mất chữ CLOVER), `page_count 1`, `rigid_unseen_average true`, `rigid_unseen_min_cos 0.7`, `rigid_outline_register fallback`.
- **Chưa giải quyết:** tự chia tư thế theo giờ chụp sai (chỗ lật thật nghỉ 39 giây, chỗ nghỉ 78 giây lại không lật; kim còn bị xê thêm một lần) nên phải chia thư mục tay; STL thiếu ngạnh móc thì mô hình cũng thiếu.

## 2026-12-28 — Cổng chất lượng + hàng đợi qua đêm — THỬ NGHIỆM, mặc định tắt
- **Vì sao:** mọi báo cáo cũ đều SUCCESS, kể cả bản hỏng; silhouette IoU không thấy texture xoay lệch hay mờ (giỏ 181m-32 r1 lệch 8,7° vẫn IoU 0,97). Treo máy qua đêm cần biết sáng ra phải xem món nào.
- **Cổng** (`core/quality_gate.py`, cờ `quality_gate.enabled`): dừng sớm khi mask rỗng / quá ít ảnh ghép được / khối lệch hẳn; cuối luồng `core/photo_check.py` dựng hình OBJ từ đúng vị trí máy ảnh rồi so với ảnh thật
  (viền, lệch họa tiết, giống họa tiết, độ nét, màu). Ra `quality_gate.json` (Đạt / Cần xem lại / Dừng / Lỗi + lý do) và `qa_so_voi_anh.jpg`. Chạy tay: `python -m core.quality_gate <output>`.
- **Ngưỡng** đặt theo 42 output đã có, xem lại bằng mắt các ca sát ngưỡng. Chấm bằng CPU (ray casting) vì bộ dựng hình GPU của open3d cho khung đen/cũ, đo hai lần ra hai số.
- **Cổng KHÔNG bắt được:** loang sáng tối nhẹ (khăn r1), mờ nhẹ (giỏ r2), miệng ca nứt (7075 r3), móc dao cụt (6700 r2). Đồ mềm chỉ chấm tư thế đầu. "Đạt" không thay cho mắt người.
- **Hàng đợi** (`core/night_queue.py`, tab Hàng loạt): một món lỗi không kéo sập cả hàng; dừng nhận món mới khi ổ còn dưới 50 GB; quá 6 giờ thì bỏ món đó; giữ máy không ngủ; mất điện thì mở lại panel bấm "Chạy tiếp". Chưa áp dụng cho `batch_run.py` (chạy bằng lệnh).
- Xem lại quyết định bật mặc định sau 4–6 tuần dùng thật.

## 2026-12-28 — Vật mảnh: SAM 2 tự chấm điểm (`sam2-auto`)
- **Vì sao:** BiRefNet lấy cả bàn xoay khi chụp vật mảnh (dao 6700: IoU 0,39); SAM 2 làm được nhưng phải chấm tay.
- **Chọn:** `core/sam2_auto.py` trong tool mask: BiRefNet chạy thử 24 ảnh, chỉ giữ ảnh tách đúng vật làm mẫu, SAM 2 bám cả bộ, soát từng ảnh, ảnh thiếu một phần thì bù làm mẫu mới và bám lại 1 lượt.
  `auto_mask.model: auto` dùng nó cho loại `thin-long`. Tool chưa có `sam2-auto` hoặc không tìm được ảnh mẫu → `birefnet-general` kèm cảnh báo trong log.
- **Đo (IoU trung vị / thấp nhất so với mask đang có):** dao mặt trên 0,997 / 0,969 · dao mặt dưới 0,992 / 0,921 · gậy 1183 mặt A 0,999 / 0,982 · mặt B 0,999 / 0,992.
- **Cửa sổ phóng to:** Zoom-Crop của tool là hình vuông, cắt cụt hai đầu vật dài hơn chiều cao ảnh. Đã sửa ngay trong `core/sam2_tracker.py` của tool mask (cửa sổ chữ nhật khi vật dài, tối đa 2:1), dùng chung cho `sam2-auto` và chấm tay. Bản cũ: `sam2_tracker.py.bak_20261228`.
- **Còn yếu:** ảnh chụp sát mặt bàn có thể mất đầu móc rất nhỏ (dao, vài ảnh); nền lộn xộn thì phần soát hay báo nhầm.

## 2026-12-28 — Tool mask và panel tách riêng, nói chuyện qua một lệnh (`mask_cli.py`)
- **Vì sao:** panel giữ bản sao tool mask cũ và gọi thẳng code bên trong; đường dẫn máy này sai nên nó lặng lẽ dùng bản cũ.
- **Chọn:** file `mask_cli.py` nằm trong tool mask (từ v4.1) là giao diện cố định: `--info`, `--input/--output/--mask-dirname/--model`. Panel (`core/auto_mask.py`) chỉ gọi lệnh đó; bản cũ chưa có file này vẫn chạy qua `tools/auto_mask_runner.py`.
  Đường dẫn trong `auto_mask.tool_dir` sai thì báo lỗi, không tự chuyển sang bản trong `tools\`.
- **`auto_mask.model: auto`:** vải, giấy phẳng trên bàn tối → `birefnet-table`, còn lại → `birefnet-general`. Đo 9 món × 6 ảnh, IoU so với mask đang có (general / table / dis):
  vải thêu 0,86 / **1,00** / 0,12 · khăn móc 0,96 / 0,92 / 0,92 · gối 1,00 / 0,99 / 0,43 · áo manocanh 0,99 / 0,88 / 0,99 · giỏ 0,94 / 0,36 / 0,65 ·
  dao 0,39 / 0,18 / 0,23 · lược 0,92 / 0,89 / 0,91 · ca nhôm 0,99 / 0,90 / 0,84 · gùi 1,00 / 0,76 / 1,00. `birefnet-general` bản cũ và mới cho kết quả như nhau.
  Mask đối chiếu là mask đang dùng, có thể do chính các model này tạo ra, nên chỉ dùng để loại cách hỏng.
- **Còn lại:** bản sao trong `tools\` chưa gỡ: chờ tool mask có kho Git riêng để máy khác cài được.

## 2026-12-28 — Gợi ý loại hiện vật từ chính ảnh (`core/artifact_recognizer.py`) — THỬ NGHIỆM, mặc định tắt
- **Vì sao:** panel đoán theo tên thư mục (`matA/matB` = vải mỏng) và độ mỏng STL. Chấm trên 47 món có sẵn: đúng chế độ 32/47, ngoài vải phẳng chỉ 13/28, gối sai 6/7.
- **Chọn:** SigLIP 2 chạy tại máy, so 6 ảnh với câu mô tả từng loại; panel hiện 3 gợi ý + model tool mask, người dùng chọn. Không gửi ảnh ra ngoài, khoảng 12 giây một món.
- **Đo:** mô tả dịch nguyên văn từ ví dụ của preset: 37/47 đúng ngay, 46/47 trong 3 gợi ý. Mô tả đang dùng: 43/47 và 47/47, nhưng vài câu viết sau khi đã xem ảnh nên số này lạc quan; cần món mới để đo thật.
- **Chưa làm:** gợi ý model mask lấy từ hướng dẫn của tool mask, chưa đo; không phân biệt `cloth-1side`, `mannequin-hard`; Python đang mượn `.venv` của tool mask (chỉ đọc).
- **Tab Hàng loạt:** nhận cả lô trong một lần nạp model (36 món 45 giây). Luôn điền gợi ý đầu, vì ngưỡng "chắc" (cách nhau 0,02) chỉ đạt ở khoảng 1/3 số món mà gợi ý đầu đúng 25/28; món dưới ngưỡng tô vàng kèm lựa chọn khác và được liệt kê lại trước khi chạy.
  Sai 3/28 đều là khăn: 2 món thành "Hoa thêu cắt rời" (cùng chế độ dựng), 1 món thành gối (sai chế độ, 8778d1945).
- **Bỏ khi đạt:** đủ khoảng 20 món mới mà vẫn hơn thì thay phần đoán theo từ khóa trong `core/batch_manager.py`.

## 2026-12-27 — Gối: có STL thì bẻ theo tư thế lật, không STL thì ghép 2 tấm — THỬ NGHIỆM, mặc định tắt
- Ca gốc: gối 9167D-2100 (64 ảnh mặt thêu, 76 ảnh mặt lưng, STL, có GLB mẫu làm tay). Cách cũ khớp mặt lưng sai: co 13 %, ngược 180°, IoU 0,73.
- **Có STL, `multiface.soft_flip_bend`** (`core/soft_flip_register.py`, `core/cloth_arap.py`): tỉ lệ chung lấy từ nền đứng yên (`ms_background_align.py`), thử cả 0° và 180°,
  bẻ viền nhưng giữ chiều dài vải (ARAP), kéo theo viền mask + hàng lỗ rua. IoU mặt lưng 0,976, viền lệch 0,65 mm. TPS từ cùng vị trí đầu chỉ được 0,869.
  Kèm `core/openwork_clean.py`: mặt nào lỗ rua in lệch lỗ thật > 0,5 mm thì sơn lại bằng màu vải (đo: mặt thêu 0,41, giữ nguyên; mặt lưng 0,66, sơn). Ngưỡng mới dựa trên một gối.
- **Không STL, `photo_only_merge: two-shell`** (`core/soft_two_shell.py`): mỗi mặt một tấm, khâu ở viền thành khối kín rồi tô màu qua đường có STL. So với scan: mặt thêu lệch trung vị 0,69 mm,
  mặt lưng 1,9 mm (p90 12 mm, bụng gối lúc quét và lúc chụp phồng khác nhau). Độ sâu phải giảm 4 lần: giảm 2 lần thì vải trắng trơn bị thủng giữa.
- **Còn lại:** lỗ rua trên scan bít một nửa (2,9 so với 5,8 mm² ở bản mẫu, có lẽ khoét tay), bản không STL chỉ có lỗ vẽ; lưng có gợn nhẹ; hòa màu trên lưới 3,86 triệu mặt khoảng 20 phút.
- **Tiếp:** thử two-shell trên goi-1 (cách cũ hỏng hẳn mà tool vẫn báo COMPLETED) và 1729-D534. Đạt cả hai thì thay `chunks` ở preset `pillow` và xóa cách ghép đó; không đạt thì xóa cách mới.

## 2026-12-27 — Mỗi hiện vật một thư mục, kết quả nằm cạnh ảnh gốc (`core/artifact_folder.py`) — THỬ NGHIỆM, chưa nối vào panel
- **Bố cục:** `<hiện vật>/{jpg, mask, *.stl, THONG_TIN.txt}/project/<bản>/{model, *.psx + *.files, *_polish.blend, work, report.json}`. Các bản dùng chung một bộ ảnh + mask.
- **Vì sao:** `output_*` nằm trong tool, mỗi bản chép lại ảnh; muốn mang đi hay sao lưu phải gom từ nhiều nơi.
- **Đo trên gùi 1108-M.953 (r5 + p1):** 8,3 GB so với 17,3 GB. Đổi tên thư mục cha: 2 project vẫn mở đủ 381/381 ảnh + mask, tô lại texture và sửa Blender được. Output cũ giữ nguyên.
- **Chưa thử:** `core.agisoft_export` xuất lại trong bố cục mới; chạy từ panel. Bước tiếp: tùy chọn nơi lưu trong panel (mặc định tắt) → dựng một món nhỏ từ đầu → tốt thì bật mặc định, bỏ kiểu `output_*`.

## 2026-12-27 — Project Metashape gộp nhiều tư thế: mask đủ mọi tư thế; Blender tô được texture 2 trang
- Khung gộp trước đây chỉ giữ mask của tư thế đầu (gùi: 221/381) → `join_mask_sets()` trong `metashape_scripts/ms_export_project.py`. Gùi r5, p1 đã sửa; **project gộp xuất trước ngày này của món khác thì chưa**.
- File Blender có một vật liệu + một ảnh tô cho mỗi trang texture. File `.blend` 2 trang cũ phải tạo lại: `python -m core.blender_polish build <output> --overwrite` (ghi đè file cũ).
- `.bat` xuất lại tự tìm tool: thư mục cha → biến `STL_TEX_HARNESS` → `%LOCALAPPDATA%\stl-tex-harness\root.txt`.

## 2026-12-27 — Gói sao lưu `final_edit` "Bản cuối, sửa được" (`core/backup_final.py`)
- **Chọn:** gói có ảnh chụp, mask, `.psx`, Blender, `work/nguon`, `work/cach_dung*`; chỉ bỏ thứ biết chắc là bản sao hoặc dựng lại được, file lạ thì giữ. Dùng lại cách gói và khôi phục của `core/source_pack.py`.
  Bản được chọn sẵn ở mọi gói lấy theo `BAN_CHOT.md`, không có trong bảng mới lấy bản mới nhất.
- **Bỏ:** gói `full_master` (không có ảnh nên project Metashape khôi phục ra không tô lại được).
- **Giỏ 181m-32 r4** ghép texture r2 + r3 là làm tay, không đưa vào tool: 10 món còn lại không có gì để ghép.

## 2026-12-27 — Mỗi hiện vật một bản chốt, tự đủ để sửa tiếp
- **Chọn:** danh sách ở `BAN_CHOT.md`; bản chốt chứa đủ project, ảnh, dữ liệu nguồn, không trỏ sang output khác.
- **Sửa trong tool** (lỗi làm bản chốt không sửa tiếp được):
  - `core/agisoft_export.py`: nhận `work/pose_dots` (trước đây dao không có `.psx`); tự tìm lại file khi thư mục tool bị dời; `ms_export_project.py` khớp ảnh theo tên khi đường dẫn tương đối trong `.psx` bị sai.
  - `core/blender_polish.py`: xuất lại GLB lấy độ nhám, phản chiếu, kim loại, số mặt từ GLB đang có (trước đây luôn về mặc định, đổi kiểu nhìn hiện vật); chặn xuất lại khi ảnh tô cũ hơn texture giao.
- **Bỏ:** dựa vào `ui_run_config.yaml` để xuất lại (nhiều bản sửa tay không khớp config của nó).
- **Ngoại lệ:** vật có cả bản dựng khối từ scan và từ ảnh thuần thì giữ bản tốt nhất của mỗi loại (người dùng chọn; hiện chỉ gùi 1108-M.953: r5 và p1). `BAN_CHOT.md` nhận nhiều dòng cho một hiện vật, dòng đầu là bản chính.

## 2026-12-26 — Dao 6700-kl859 r4: khoan lỗ, sáng, nét — LÀM TAY, chưa đưa vào tool
- Lỗ nhỏ xuyên vật: khối dựng từ viền ảnh bị bịt lỗ, nền trắng in lên texture. Khớp vành lỗ 2 mặt trên 39 ảnh (trùng 0,95) → Ø 5,7 mm → Blender boolean bằng trụ,
  UV giữ nguyên, thành lỗ lấy màu từ ảnh nhìn chéo (phần trong lỗ là suy ra, không quét được). AO ở thành lỗ đặt về 1 vì màu ảnh đã có bóng.
- Texture tối đúng như ảnh (ảnh chụp thiếu sáng, nền trắng chỉ 206/255) → nhân đều 1,39 trong không gian tuyến tính, không chỉnh màu.
- Che vùng mất nét (`core/photo_focus.py`) tốt cho thép mờ (lưỡi 0,82 → 0,92 so với ảnh). Gỗ bóng thì nó chọn trúng ảnh có vệt đèn (chói 0,6 → 1,7 %)
  → cán giữ texture cũ, chỉ vá chỗ nhòe. Cân sáng từng ảnh không hợp dao (lưỡi loang 9 → 12 %); bỏ hẳn vệt chói làm mờ 24 % cán.
- Gặp thêm ≥ 2 vật có lỗ xuyên → viết thành module; chưa thì không thêm.
- **r5 (người dùng chốt làm bản cuối 2026-12-27), đầu móc răng cưa:** tấm móc dày ~1 mm, lưới 0,43 mm không đủ mịn; mask AI cắt cụt chóp móc ở hàng chục ảnh và dính nền trắng ở góc trong; dao xê dịch nên ảnh lệch 1–5 px ở đó.
  Cách chữa: mask riêng theo độ sáng + sắc màu (thép ấm, bóng đổ xanh), căn lại 6 bậc tự do từng ảnh theo viền móc, khối từ viền lưới 0,18 mm, tô lại bằng camera đã căn. Viền lệch p95 còn 3,6 px, 266/266 ảnh dùng được.
  Bài học: phép căn giảm trọng số sai số lớn thì phần thiếu cứ thiếu mãi; bỏ ảnh nhìn dọc cạnh thì khối phình dày; bóng đổ sát vật kéo lệch phép căn (bỏ viền mềm).

## 2026-12-26 — Vật cứng có STL, lòng sâu / đan: che vùng mất nét của từng ảnh + cân sáng từng ảnh (`core/photo_focus.py`) — THỬ NGHIỆM, mặc định tắt
- Ca gốc: giỏ 181m-32 r2, người dùng báo texture mờ, màu không đều. Đo: 29 % lòng giỏ mất hơn nửa chi tiết so với ảnh (mặt ngoài 1,8 %).
  Máy lấy nét ở vành nên lòng giỏ nhòe; Metashape vẫn chọn ảnh gần và thẳng góc nhất dù ảnh nhòe ở đó.
- `multiface.rigid_focus_masks`: chia ảnh thành ô, so độ nét với các ảnh khác thấy cùng chỗ, che ô kém (< 0,55). Chỗ nào cũng giữ ít nhất ảnh tốt nhất;
  bề mặt trơn không có chi tiết thì không xét. `rigid_soft_camera_reject` (bỏ cả ảnh) không hợp vì làm mất phần vành đang nét.
- `multiface.rigid_even_photos`: mỗi ảnh 1 hệ số sáng (+ cân trắng ±4 %) giải từ các chỗ nhiều ảnh cùng thấy. Độ loang giảm một nửa (trong 14 → 7 %, ngoài 8 → 4 %).
- `multiface.rigid_weave_gaps`: bỏ nền trắng lọt kẽ đan khỏi ảnh tô, rồi chạy `texture_retouch gaps` trước khi xuất GLB. Chỉ cho đồ đan màu ấm, không có sơn / men trắng.
- `multiface.rigid_glb_blender`: GLB bake từ texture hoàn chỉnh. GLB Metashape báo có normal / AO nhưng file chỉ có lớp màu.
- **Kết quả (lòng giỏ, độ nét so với ảnh tốt nhất):** OBJ 0,62 → 0,92; GLB 0,52 (4K) → 0,82 (8K, ~20 MB). Chỗ bệt (mất > nửa chi tiết) 29 % → 0 %.
- **Chưa giải quyết:** kẽ thưa sát dưới vành, STL là màng kín nên texture ở đó vẫn lem tối. Hướng xử lý: khoét lỗ trong GLB theo ảnh (chưa làm, chờ người dùng).
- **Đã thử, bỏ:** `out_of_focus_filter` của Metashape (không đổi gì: 0,61); `calibrateColors` (sai lệch sáng 11 → 35 %); chỉ che nền trắng, không che vùng mất nét (0,58).
- Xét lại trước 2027-02-06: tốt hơn trên ≥ 2 vật lòng sâu nữa → bật mặc định và xóa `rigid_soft_camera_reject`; không → xóa.

## 2026-12-26 — Vật tối/trơn trên bàn xoay có chấm: camera lấy từ chấm + viền vật — THỬ NGHIỆM, mặc định tắt
- Ca gốc: dao 6700-kl859 (cán gỗ đen gần tròn, 2 mặt, chỉ có ảnh). Ghép chung bằng điểm khớp trên vật đặt sai 122/195 camera, mất gần hết lưỡi.
- Cách mới (`core/pose_dots_align.py`): chấm trên bàn cho vị trí từng ảnh (`core/dot_resection.py`); viền vật cho biết vật nằm đâu trong từng ảnh
  (`core/object_motion.py`, vì dao tựa trên mũi móc nên xê dịch vài mm giữa các vòng chụp); Metashape chỉ dựng lưới (`ms_known_cameras.py`).
- Thép và gỗ cháy ít vân nên lưới Metashape vẫn sần, mất móc (trùng ảnh 0,89). Khối dựng từ viền mọi ảnh trùng 0,98 → tự dùng khối này khi > 0,95 và
  hơn lưới Metashape ≥ 0,03. Giới hạn: viền ảnh không thấy chỗ lõm (lòng bát, rãnh khắc), chỗ đó chỉ có trong texture.
- Mỗi ảnh được dung sai khi gọt khối (`slack`) + mặt đứng yên làm chuẩn: không có thì khối co dần qua từng vòng khớp (630 → 624 mm, ngang 54 → 47 mm).
- Sai số viền trung vị nhỏ không có nghĩa là đúng: vật dài nhìn dọc trượt được theo hướng nhìn (6 ảnh lệch đầu lưỡi ~100 px, trung vị chỉ 3 px, cắt cụt móc).
  `repair_photos` soi độ trùng cả hình bóng, khớp lại từ ảnh kề, không được thì loại.
- `core/mask_thin_parts.py`: mask AI bỏ mất tấm móc nhìn nghiêng (6 px) ở ~20 ảnh → trả lại phần tối, mảnh, nhô ra khỏi mask.
- `core/align_masks.py` nhận thêm chấm TỐI trên bàn trắng (tự chọn tối/sáng).
- Metashape mỗi lần cho số chấm 3D khác nhau (20 rồi 12 trên cùng bộ ảnh, lần 12 làm hỏng cả bản dựng) → `grow_layout` tìm nốt chấm thiếu trên mặt bàn.
- Đã thử rồi bỏ: khớp mọi cặp ảnh; ghép từng mặt rồi khớp 2 lưới; tinh chỉnh camera bằng điểm khớp (viền lệch 1,1 → 3,3 px, có ảnh 40 px).
- Bật: `multiface.photo_only_rigid_dots_per_pose: true`. Xét lại trước 2027-02-06: tốt hơn trên ≥ 2 vật nữa → bật khi thấy đủ chấm; không → xóa.

## 2026-12-26 — Vật tròn xoay có STL: xoay lưới theo điểm khớp (`core/axisym_tiepoints.py`) — THỬ NGHIỆM, mặc định tắt
- Ca gốc: giỏ mây 181m-32. Viền ảnh không cho biết góc xoay quanh trục: nan đan của STL lệch 8,7° so với texture dù IoU 0,97.
  Khớp điểm Metashape với bề mặt STL: 0,52 → 0,27 mm, nút buộc vành trùng ảnh. Bỏ kết quả nếu tỉ lệ đổi > 1 % hoặc không khá lên rõ.
- Bật: `registration.axisym_tiepoint_azimuth: true`. Xét lại trước 2027-02-06.
- `python -m core.texture_retouch gaps <obj>`: nền trắng lọt qua kẽ đan (STL bịt kẽ) → màu bóng tối. Chạy tay, chỉ cho đồ đan màu ấm.

## 2026-12-26 — `photo-only-rigid` không còn báo SUCCESS cho lưới hỏng
- IoU trung vị < `multiface.photo_only_rigid_fail_median_iou` (0,6) → `status: NEEDS_REVIEW` + dòng lỗi "CHƯA ĐẠT". Dao r1 từng báo SUCCESS ở 0,28.

## 2026-12-26 — Góc nhìn ban đầu chuẩn cho mọi hiện vật (`core/view_orient.py`) — BẬT MẶC ĐỊNH (người dùng yêu cầu)
- **Chọn:** một hàm `finalize_view_outputs` thay cho 5 chỗ xuất GLB/view OBJ rải rác (kể cả xuất lại sau Blender và sau tự sửa màu, chỗ này trước đây làm mất tư thế đứng).
  (1) Căn thẳng: tấm mỏng theo 4 mép (`sheet_edge_skew_deg`, thay trục PCA), vật khối theo đáy phẳng thật sự chạm đất (`level_on_base`).
  (2) AI của tab Auto-QA chọn mặt trước + chiều đứng: 4 chiều xoay đặt cạnh nhau, xáo trộn, 2 lượt trùng nhau mới nhận. Không có AI / không thống nhất → giữ (1), ghi "CẦN XEM LẠI".
  Khóa: `metashape.view_auto_orient`, `web_glb_turn_deg: auto | 0/90/180/270`, `web_glb_deskew`. Master OBJ giữ tọa độ STL.
- **Vì sao:** khăn gần vuông thì trục PCA lệch mép 0,4–28°; nhiều món nằm ngang hoặc lộn ngược.
- **Đo trên 28 output cũ:** chiều đứng đúng 14/14 món có đáp án; mặt có chữ đọc xuôi đúng 16/16 lượt đa số. Hỏi "cạnh nào là trên" chỉ đúng 5/14 nên bỏ.
- **Đã thử, bỏ:** suy chiều đứng từ hướng cầm máy (vật xoay trên bàn, độ nhất quán 0,0–0,4).
- **Model:** `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite`. Gói miễn phí tính lượt theo ngày và theo từng model (3.5-flash: 20/ngày), nên không dùng chung model với Auto-QA. Mỗi món 4–7 lượt.

## 2026-12-25 — Khăn thêu có STL (`thin-2sided`): cân sáng + căn trùng ảnh nét (`multiface.thin_even_shading`) — THỬ NGHIỆM, mặc định tắt
- **Chọn:** `core/photo_shading.py`, chạy ngay trước lớp tô nét. Mỗi ảnh nét được (1) bù sáng tần số thấp (> 12 mm) về trung vị các ảnh chụp thẳng,
  (2) dịch cục bộ (≤ 4 mm) cho trùng ảnh nét nhất phủ hết khăn. Ảnh gốc không đổi, bản sửa nằm ở `work/pose_*/even_photos/`.
- **Vì sao:** ảnh nét nhất là ảnh chụp gần, thường dính bóng người/máy (lô 25-12: tối 10–29%). Trộn với ảnh sáng đều → mảng loang trên vải trơn;
  vải nằm cao/thấp hơn lúc quét vài mm → cùng đường chỉ lệch 1,4 mm giữa các ảnh → vệt đúp nét. Auto-QA (Gemini) chấm 8,5–9,6, không thấy cả hai lỗi.
- **Kết quả (3 khăn, r1 → r2):** hết mảng loang và vệt đúp; độ nét tăng ở cả 6 mặt (vd 8,7 → 9,6 và 7,4 → 8,3); lệch họa tiết 2 mặt gần như cũ (0,17–0,26 mm). Thêm ~30 giây mỗi mặt.
- **Đã thử, bỏ:** loại hẳn ảnh dính bóng (điểm nét của ảnh tốt nhất tụt 24 → 6).
- **Xét lại trước 2027-02-01:** chạy thêm ≥ 2 khăn `thin-2sided`; không xấu đi thì bật mặc định.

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
