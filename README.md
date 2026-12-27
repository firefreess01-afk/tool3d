# stl-tex-harness

Hệ thống tự động hóa bắn màu texture photogrammetry theo kiến trúc **Agisoft Metashape Pro + CloudCompare + AI Agent QA**: nhận file 3D scan **`.stl` chuẩn gốc (mm)** + bộ ảnh photogrammetry (+ mask tùy chọn), tự động map tọa độ không cần build mô hình nháp, bắn màu sắc nét và xuất **2 tầng sản phẩm**:
- **Bản Master Lưu trữ (`.obj` + `.mtl` + `.png` 8K):** Giữ nguyên **100% hình học, tọa độ và kích thước `mm` gốc** của `.stl` (sai số `< 0.01 mm`, thực tế `~0.000004 mm`).
- **Bản Trình diễn Web/AR (`.glb` đơn vị mét):** Giảm lưới độc lập (200k mặt) + **Bake 4K Diffuse + Normal Map + Ambient Occlusion** từ lưới STL gốc → nhẹ hơn **~10 lần** mà giữ nguyên chi tiết bề mặt.

---

## Dùng tool: bấm đúp các file `.bat` theo số

| Số | File | Luồng | Khi nào |
|---|---|---|---|
| 0 | `0.cai_dat_may_moi.bat` | Cài đặt | Máy mới, hoặc khi thư viện đổi. Chọn luồng Mask / Render / cả 2 |
| 1 | `1.kiem_tra_moi_truong.bat` | Kiểm tra | Sau bước 0, hoặc khi có gì lỗi (PASS/WARN/FAIL kèm cách sửa) |
| 2 | `2.mask_tach_nen_anh.bat` | **Mask** | Tạo mask tay cho ảnh. Bỏ qua được: bước 3 tự tạo mask còn thiếu |
| 3 | `3.render_dung_3d.bat` | **Render** | Mở Control Panel (http://127.0.0.1:8765), dựng 3D bằng Metashape + Blender |
| 4 | `4.render_xuat_lai_sau_blender.bat` | **Render** | Sau khi chỉnh tay `*_polish.blend` trong Blender: xuất lại GLB/OBJ/PNG |
| 5 | `5.sao_luu_du_an.bat` | **Backup** | Xuất backup gọn các thư mục `output_*` sang Google Drive / ổ ngoài. Lưu trữ lâu dài: gói 4 "Bản cuối, sửa được" (kèm ảnh gốc) |
| 9 | `9.dong_bo_giua_cac_may.bat` | Phát triển | 1 = đến máy này (pull) · 2 = rời máy (commit + push) |

Ít dùng, nằm trong `tien_ich\`: `chon_app_de_cai.bat` (tick từng app để cài/sửa),
`dong_goi_may_offline.bat` (đóng zip sang máy không có mạng/git).

---

## Quy trình 5 giai đoạn

1. **Stage 1 — Kiểm tra STL gốc (`core/stl_inspector.py`):** Chỉ đọc (read-only), không sửa hay giảm lưới `.stl`; lưu mốc `orig_bbox_size`, `orig_bbox_center`, `orig_centroid`.
2. **Stage 2 — Agisoft Metashape Align (`metashape_scripts/ms_align_and_rough.py`):**
   - Chạy tiến trình Metashape tách biệt (`subprocess`), xóa GPS EXIF để giữ hệ Local nhất quán.
   - Lọc ảnh mờ **chỉ trong vùng mask vật thể** (`analyzeImages(filter_mask=True)`), chạy `matchPhotos` ở mức `Highest` với `filter_mask=False, mask_tiepoints=True` (nền giúp khóa cứng align, tie points chỉ giữ trên vật thể), tự thử lại ảnh sót, lọc tie points nhiễu và tối ưu đầy đủ méo ống kính.
   - Xuất thẳng **`tie_points.ply`** + **`cameras.json`** (**bỏ qua hoàn toàn Build Depth Maps & Build Rough Mesh**; vẫn giữ cờ `--use-rough-mesh` làm fallback).
3. **Stage 3 — Map tọa độ + CloudCompare ICP + Chống lật 180° (`core/registration.py`, `core/cloudcompare.py`, `core/silhouette_qa.py`):**
   - Khớp toàn cục 3D trực tiếp **Tie Points ↔ STL** (FPFH/RANSAC + 24 hướng xoay thuận PCA `det(R)=+1`).
   - **Chống lật 180° bằng Silhouette IoU 2D:** Chiếu bóng STL theo đúng mô hình méo ống kính Metashape lên 10 mask camera để khóa hướng đúng trên vật đối xứng.
   - **ICP tinh đồng dạng bằng CloudCompare CLI** (`CloudCompare.exe -SILENT -ICP -ADJUST_SCALE -OVERLAP 90 -MIN_ERROR_DIFF 1e-5`, tự fallback sang bộ giải Python Trimmed Point-to-Plane ICP nếu máy chưa cài CloudCompare).
   - Quét Silhouette IoU trên toàn bộ camera để tự động loại camera trượt (`IoU < 0.76`), render ảnh 6 góc nhìn (`qa_reg_overlay.png`), tùy chọn gọi **AI Visual QA (VLM)** và fallback **HITL bằng CloudCompare GUI hoặc Open3D** (`--hitl-tool`).
4. **Stage 4 — Bắn UV & Texture trực tiếp trong hệ STL (`metashape_scripts/ms_project_texture.py`):**
   - Đẩy tọa độ Camera về đúng hệ **`mm` của STL gốc**, tắt camera lệch IoU, **co mask (erode 20 px)** để xóa sạch viền nền/halo.
   - Import trực tiếp file `.stl` gốc, chạy `buildUV` + `buildTexture` (`MosaicBlending` + `ghosting_filter`), xuất **Master `.obj`** (mm) và tự động dựng bản **Web PBR `.glb`** (decimate 200k mặt + Bake Normal/AO + JPEG 4K).
5. **Stage 5 — Xác minh `< 0.01 mm` & Kiểm định "Đo thật" (`core/obj_transform.py`, `core/real_qa.py`):**
   - Xác minh file `.obj` đầu ra trùng khớp `< 0.01 mm` với `.stl` gốc.
   - Re-render model có màu từ đúng góc 10 camera thật để đo **Silhouette IoU**, **độ lệch pixel (FFT phase correlation)**, xuất ảnh đối chiếu `qa_real_comparison.png` và `report.json`.

---

## Cài đặt

> Trên máy hiện tại đã cài đầy đủ: Python 3.12 (`.venv`), **Agisoft Metashape Pro 2.3.2**, **CloudCompare 2.14.beta** (`C:\Program Files\CloudCompare\CloudCompare.exe`), GPU **RTX 5060 Ti 16GB**.

Nếu dựng lại trên máy mới (Windows PowerShell):
```powershell
cd stl-tex-harness
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Cấu hình nằm tại [config.yaml](config.yaml) (đường dẫn `metashape.executable`, `cloudcompare.executable`, kích thước texture, `web_glb_optimize`, ngưỡng QA). Chấm chất lượng bằng AI: tab Auto-QA (key Gemini nhập trong Control Panel). `fix_feedback.py --use-llm` và Supervisor dùng `GEMINI_API_KEY` trong `.env` (copy từ `.env.example`).

---

## Lệnh chạy thực tế

### 1. Chạy chuẩn (Agisoft + CloudCompare ICP + Real-Photo QA + Xuất Master OBJ & Web PBR GLB)
```powershell
.\.venv\Scripts\python.exe main.py `
  --stl "D:\data\scan_goc.stl" `
  --photos "D:\data\photos" `
  --masks "D:\data\masks" `
  --out "D:\data\output_model"
```

### 2. Tiếp tục job bị gián đoạn (bỏ qua Align Photos đã xong)
```powershell
.\.venv\Scripts\python.exe main.py `
  --stl "D:\data\scan_goc.stl" `
  --photos "D:\data\photos" `
  --masks "D:\data\masks" `
  --out "D:\data\output_model" `
  --resume
```

### 3. Kiểm tra ảnh 6 góc model có màu
```powershell
.\.venv\Scripts\python.exe main.py `
  --stl "D:\data\scan_goc.stl" `
  --photos "D:\data\photos" `
  --masks "D:\data\masks" `
  --out "D:\data\output_model" `
  --texture-qa
```
Chấm chất lượng bằng AI (Gemini hoặc Ollama): tab **Auto-QA** trong Control Panel.
(`--use-vlm` đã bỏ ngày 2026-12-18; cờ vẫn được nhận nhưng không làm gì.)

### 4. Chấm điểm tay bằng CloudCompare GUI (khi vật thể cực đối xứng)
```powershell
.\.venv\Scripts\python.exe main.py `
  --stl "D:\data\scan_goc.stl" `
  --photos "D:\data\photos" `
  --masks "D:\data\masks" `
  --out "D:\data\output_model" `
  --resume `
  --force-hitl `
  --hitl-tool cloudcompare
```

### 5. Hiện vật 2 mặt / Đa chất liệu (giữ nguyên 1 file `.stl` chuẩn duy nhất)
```powershell
# Nhóm A — Hiện vật CỨNG lật 2+ mặt (gốm, hộp, tượng...)
.\.venv\Scripts\python.exe main.py --artifact-type rigid-multiface `
  --stl "D:\data\model.stl" `
  --poses "D:\data\pose_1\jpg" "D:\data\pose_2\jpg" `
  --pose-masks "D:\data\pose_1\mask" "D:\data\pose_2\mask" `
  --out "D:\data\output_rigid_2sided"

# Nhóm B — Hiện vật SIÊU MỎNG 2 mặt (tranh thêu, thiệp giấy, tài liệu — 0% xuyên màu)
.\.venv\Scripts\python.exe main.py --artifact-type thin-2sided `
  --stl "D:\data\tranh_theu.stl" `
  --poses "D:\data\pose_front\jpg" "D:\data\pose_back\jpg" `
  --pose-masks "D:\data\pose_front\mask" "D:\data\pose_back\mask" `
  --out "D:\data\output_thin_2sided"

# Nhóm C — Hiện vật MỀM biến đổi phom khi lật (gối, túi xách có dây — Non-Rigid TPS + Multi-Band UV Blend)
.\.venv\Scripts\python.exe main.py --artifact-type soft-deformable `
  --stl "D:\data\goi_tui.stl" `
  --poses "D:\data\pose_1\jpg" "D:\data\pose_2\jpg" `
  --pose-masks "D:\data\pose_1\mask" "D:\data\pose_2\mask" `
  --out "D:\data\output_soft"
```

### 6. Stage 6 — Sửa feedback hậu kỳ bằng Blender 5.x + Vá màu Texture (`fix_feedback.py`)
Chạy **sau khi đã build xong `.obj` + `.png`** (không đụng file `.stl` gốc đang đồng bộ ảnh chụp):
```powershell
# Làm mềm vết hằn dây cước treo dây túi (tự mở cửa sổ chấm điểm 3D, hoặc truyền --points)
.\.venv\Scripts\python.exe fix_feedback.py `
  --obj "output_tui\tui_textured.obj" `
  --prompt "Làm mềm vết hằn do buộc dây cước bán kính 8mm" `
  --out "output_tui_fixed"

# Xóa kim ghim cố định hiện vật (xóa hình học kim ghim + vá lỗ + vá màu vải + xuất GLB nén Draco+WebP)
.\.venv\Scripts\python.exe fix_feedback.py `
  --obj "output_tranh\tranh_textured.obj" `
  --prompt "Xóa kim ghim cố định bán kính 5mm" `
  --out "output_tranh_fixed"
```

### 6b. Tự tạo mask khi chưa có (tool Batch AI Background Remover v4.0)
Tư thế nào **không có thư mục mask** sẽ được tự tạo mask bằng tool (rembg + BiRefNet trên GPU) trước khi align, đặt ngang hàng thư mục ảnh như tool vẫn làm (`X/jpg/mat-tren` → `X/mask/mat-tren`, dùng lại được khi import mask tay vào Metashape). Mask người dùng đã chọn không bao giờ bị ghi đè; mask có sẵn từ lần trước được dùng lại. Cấu hình ở mục `auto_mask:` trong `config.yaml` (đường dẫn tool, model, vị trí lưu). Tắt bằng `--no-auto-mask`.
```powershell
# Tạo mask riêng cho 1 thư mục ảnh (không chạy pipeline)
.\.venv\Scripts\python.exe -m core.auto_mask "D:\data\83kl17\jpg\pose_1"
```
Tool cần `.venv` riêng của nó (chạy `run.bat` của tool 1 lần); lần đầu tự tải model (~1 GB).

### 7. Chế độ dự phòng (dựng Rough Mesh khi không có mask và ảnh ít điểm đặc trưng)
```powershell
.\.venv\Scripts\python.exe main.py `
  --stl "D:\data\scan_goc.stl" `
  --photos "D:\data\photos" `
  --out "D:\data\output_model" `
  --use-rough-mesh
```

### 8. Hiện vật mỏng 2 mặt chỉ có ảnh (không STL) — loại & độ dày
| Loại (preset) | Ví dụ | Thân | Mép |
|---|---|---|---|
| `paper-2side` Giấy / thiệp | thiệp, giấy in | 0,3 mm (giấy in 0,1) | cắt thẳng |
| `flat-2side` **Bức thêu 2 mặt** | bức thêu, khăn thêu, khăn tay | 0,5 mm | cắt thẳng, tô cạnh |
| `embroidery-cutout` Hoa thêu cắt rời | hoa/miếng thêu rời | 0,8 mm | mỏng dần, bo tròn (R 2 mm, mép = 0,2 × thân) |

Sửa độ dày / kiểu mép sau khi dựng (Panel: tab Hậu kỳ → "Độ dày tấm 2 mặt", tự điền độ dày đo được):
```powershell
# mép: --edge-round R (mm) + --edge-ratio (mép/thân: <1 mỏng dần, >1 gấp mép như khăn)
.\.venv\Scripts\python.exe -m core.thin_sheet_fix "output_X" --thickness 0.8 --edge-round 2 --edge-ratio 0.2 --rim auto
```
### Góc nhìn ban đầu của GLB / view OBJ (mọi loại hiện vật)
Cuối mỗi lần dựng, tool tự **căn thẳng** (tấm mỏng theo 4 mép, vật đứng theo đáy phẳng) rồi nhờ AI của tab Auto-QA chọn **mặt trước và chiều đứng**.
Xem kết quả ở `qa_goc_nhin.png` trong output; log ghi `[GocNhin] CẦN XEM LẠI` nếu chưa có AI, hết quota hoặc các lượt trả lời không thống nhất.
OBJ master luôn giữ tọa độ STL. Cần chỉnh tay (được nhớ cho các lần xuất lại):
```powershell
.\.venv\Scripts\python.exe -m core.view_orient "output_X" --turn 90     # xoay theo chiều kim đồng hồ; --flip: đổi mặt trước; --evaluate: đánh giá lại
```

### 9. Làm nét / sửa texture sau khi dựng
```powershell
# Tăng nét theo ảnh: chiếu lại chi tiết độ sáng từ các ảnh nét nhất vào vùng thấy từ 1 ảnh (VD đuôi pháo DSC09323).
# Texture ~2x độ phân giải ảnh ⇒ sigma theo px ảnh: 8 / gain 1.25 / clamp 70. Gốc giữ ở *.pre_photo_detail_bak.
.\.venv\Scripts\python.exe -m core.texture_photo_detail "output_X\X_textured.obj" `
  --cameras "output_X\work\pose_joint\cameras.json" --T "output_X\work\pose_joint\T_ms_to_stl.npy" `
  --roi DSC09323 --cams 8 --sigma 8 --gain 1.25 --clamp 70

# Chuyển chi tiết từ 1 bản dựng nét hơn (cùng UV) sang bản màu chuẩn
.\.venv\Scripts\python.exe -m core.texture_detail_transfer "base.obj" "sharp.obj" --sigma 4 --gain 1.0 --clamp 40

# Xoá số kiểm kê viết tay / sơn trên bề mặt (spec: seed box trên atlas)
.\.venv\Scripts\python.exe -m core.texture_retouch erase "output_X\X_textured.obj" spec.json
```
Sau khi sửa texture: xuất lại GLB + OBJ 360° bằng `python -m core.blender_polish reexport output_X` (hoặc nút Panel).

Gom một output về dạng "mỗi hiện vật một thư mục" (thử nghiệm; chép sang chỗ mới, output cũ giữ nguyên):
`python -m core.artifact_folder output_X --source <thư mục có jpg, mask, stl> --to <thư mục cha> --name r5_scan`.

### 10. Đóng gói source để lưu trữ / sửa tiếp (Drive)
Output trông 7–10 GB vì ảnh được hardlink 3 lần (`jpg/`, `work/auto_poses/`, `work/joint_input/`) — trên đĩa không tốn thêm nhưng Drive tải lên mỗi bản. Gói zip lưu mỗi file 1 lần (dự án Metashape, ảnh, Blender, texture 8K, backup):
```powershell
.\.venv\Scripts\python.exe -m core.source_pack "output_X" --to "G:\My Drive\3D\source" [--slim]   # --slim bỏ backup
.\.venv\Scripts\python.exe -m core.source_pack --restore "X_source.zip" [--into <thư mục>]      # dựng lại hardlink + .bat
```
Nhiều hiện vật một lượt: tab Sao lưu (hoặc `5.sao_luu_du_an.bat`), gói "Bản cuối, sửa được": lọc bỏ file trung gian, chọn sẵn bản theo `BAN_CHOT.md`. Khôi phục cùng lệnh `--restore` ở trên.

Gửi người khác xem: dùng file `*_textured.glb` (tự chứa màu). OBJ cần kèm `.mtl` + ảnh và phải đồng bộ xong mới có màu.

---

### 11. Túi vải chụp 2 phom, ghép đáy (không STL) — thử nghiệm
Panel (`3.render_dung_3d.bat`) → chọn thư mục hiện vật → Loại hiện vật: **Túi vải 2 phom (ghép đáy)** →
nhập **bề ngang túi khi trải phẳng (mm)** → chạy. Túi có hông (đáy hộp): nhập bề ngang + bề dày hông, tức nửa chu vi
thân; nhập mỗi bề ngang thì model nhỏ hơn thật.

- Thư mục: `jpg/mat-tren` (túi đứng, miệng mở) + `jpg/mat-duoi` (lật úp, thấy đáy), mask cho cả 2 mặt
  (thiếu thì tool tự tạo như các chế độ khác).
- Khi chụp: thấy rõ mặt bàn quanh túi; nhiều ảnh thấp ngang chân túi ở **cả 2 phom** (đáy được nối theo
  hoạ tiết vải vùng này); vài ảnh từ trên xuống vào lòng túi. Vải trơn: cần vài mốc gần đáy
  (vết bẩn, miếng vá, đường may) thấy được ở cả 2 phom, và xem kỹ cảnh báo.
- Đầu ra: `*_textured.obj` (mm), `*.glb`, `qa_so_sanh_anh_goc.png` (ảnh chụp cạnh model). Chỗ cần xem lại nằm ở
  `quality_warnings` trong `report.json` và dòng `[CẦN XEM]` cuối log.
- Đồ lót trong túi (bìa, cuộn) bị bỏ khỏi model; chỗ lòng túi bị che lấy màu mặt ngoài của cùng mảng vải.
- Dùng cạnh dài nhất thay cho bề ngang trải phẳng: `multiface.cloth_bag_size_ref: longest`.

## Kiểm thử tự động
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
