# Tài Liệu Bàn Giao Kỹ Thuật — `stl-tex-harness` (AI Agent 3D Digitization Studio)

> **Phiên bản bàn giao:** `2026-12-11` | **Nền tảng:** Windows 10/11 (x64) + Python 3.12 + NVIDIA CUDA GPU  
> **Kiểm thử tự động:** **213/213 pytest tests PASS** (16/12/2026, độc lập, không cần API thật)  
> **Phạm vi:** Pipeline công nghiệp dựng 3D & phủ texture 8K hỗ trợ song song **Agisoft Metashape Pro 2.3.x** và **Epic Games RealityScan 2.2** cho **7 chế độ hiện vật** (có STL & không có STL), cân chỉnh màu bảo toàn sắc độ, xuất Web PBR GLB (4K theo `metashape.web_glb_texture_size`) qua Blender 5.x, không gian hậu kỳ hàng loạt Blender Polish Workspace, Web Control Panel và Auto-QA Agent.

---

## 1. Tổng Quan Kiến Trúc Hệ Thống

```
                     ┌────────────────────────────────────────────────┐
                     │     Studio Control Panel (app_ui.py :8765)     │
                     │ Tab 1: Single | Tab 2: Batch | Tab 3: Post-Fix │
                     │ Tab 4: QA Gallery | Tab 5: Auto-QA Agent       │
                     │ Tab 6: Claude Supervisor                       │
                     └───────────────────────┬────────────────────────┘
                                             │
            ┌────────────────────────────────┼────────────────────────────────┐
            ▼                                ▼                                ▼
┌───────────────────────┐         ┌──────────────────────┐         ┌────────────────────┐
│  CLI Orchestrators    │         │  Stage 6 / Polish    │         │   Auto-QA Agent    │
│  main.py / batch_run  │         │  fix_feedback.py     │         │ core/auto_qa_agent │
│  Metashape OR         │         │  + Blender 5.x Polish│         │  (Gemini / Ollama) │
│  RealityScan 2.2      │         │  + 3D Shadow Delight │         └─────────┬──────────┘
└───────────┬───────────┘         └──────────────────────┘                   │
            ▼                                                                ▼
  7 Chế Độ Hiện Vật (`--artifact-type`):                           3 Ảnh Bằng Chứng:
  1. rigid            (STL + 1 tư thế)                             1. 3D Textured Lit
  2. rigid-multiface  (STL + lật 2+ mặt cứng)                      2. 3D Clay Geometry
  3. thin-2sided      (STL siêu mỏng 2 mặt: tranh thêu, lụa)       3. Bảng Ảnh Chụp Gốc
  4. soft-deformable  (STL + biến dạng mềm: gối, túi, bèo nhún)        │
  5. photo-only-rigid (KHÔNG cần STL — vật cứng, 1..N tư thế lật)      ▼
  6. photo-only-soft  (KHÔNG cần STL — ghép khối 3D mềm từ ảnh)    6 Tiêu Chí + Trần Phạt
  7. photo-only-thin  (KHÔNG cần STL — khăn tay/vải mỏng 2 mặt)
```

### Quy ước Thư Mục Đầu Ra Độc Lập (Không Ghi Đè)
- Mỗi engine xuất vào thư mục riêng: `output_<ID>_metashape` hoặc `output_<ID>_realityscan`.
- Nếu chạy lại với `Resume = OFF` và thư mục đã có dữ liệu, hệ thống tự thêm hậu tố số lần + ngày (`_r2_YYYYMMDD`, `_r3_YYYYMMDD`...) để không ghi đè bản cũ.

---

## 2. Yêu Cầu Phần Cứng & Phần Mềm

| Thành phần | Yêu cầu khuyến nghị | Đường dẫn mặc định (`config.yaml`) |
| :--- | :--- | :--- |
| **Hệ điều hành** | Windows 10 / 11 (64-bit) | Các script `.bat` lưu chuẩn `CRLF` |
| **GPU** | NVIDIA RTX (VRAM ≥ 12 GB; đã test tốt trên RTX 5070 12 GB & RTX 5060 Ti 16 GB) | Metashape CUDA/Vulkan, Blender Cycles OptiX, RealityScan |
| **Python** | Python `3.12.x` | `.venv` cục bộ trong thư mục `stl-tex-harness\` |
| **Agisoft Metashape Pro** | `2.3.x` (có license) | `C:\Program Files\Agisoft\Metashape Pro\metashape.exe` |
| **Epic Games RealityScan** | `2.2+` (tùy chọn — engine thứ 2) | `C:\Program Files\Epic Games\RealityScan_2.2\RealityScan.exe` |
| **Blender** | `5.0+` / `5.1.2` (bắt buộc cho Web PBR GLB, Polish Workspace & Stage 6) | `C:\Program Files\Blender Foundation\Blender 5.1\blender.exe` |
| **CloudCompare** | `2.13+` / `2.14+` (tùy chọn; có Python ICP fallback) | `C:\Program Files\CloudCompare\CloudCompare.exe` |
| **Ollama (Tùy chọn)** | Bản Windows mới nhất (`ollama pull qwen2.5vl:7b`) | Chạy Auto-QA Agent local offline 0 đồng |

---

## 3. Hướng Dẫn Cài Đặt Nhanh (Cho Lập Trình Viên Mới)

### Bước 1: Giải nén & tạo môi trường ảo Python
Giải nén gói bàn giao `stl-tex-harness_handoff_*.zip`, vào thư mục `stl-tex-harness\` và click đúp **`0.cai_dat_may_moi.bat`** (cài app + `.venv` theo luồng Mask/Render), xong chạy **`1.kiem_tra_moi_truong.bat`**. Cài tay `.venv` bằng PowerShell:

```powershell
cd path\to\stl-tex-harness
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q tests/
```
Kết quả kỳ vọng: **`213 passed`** (không cần license Metashape/API key khi chạy unit tests).

### Bước 2: Kiểm tra đường dẫn phần mềm trong `config.yaml`
Chỉnh lại nếu máy cài ở ổ khác:
- `photogrammetry.engine`: `"auto"` (ưu tiên Metashape nếu có, hoặc chọn `"metashape"` / `"realityscan"`)
- `metashape.executable`
- `realityscan.executable`
- `blender.executable`
- `cloudcompare.executable`

### Bước 3: Khởi động Web Control Panel
Click đúp **`3.render_dung_3d.bat`** hoặc chạy:
```powershell
.\.venv\Scripts\python.exe app_ui.py --port 8765
```
Mở trình duyệt tại **http://127.0.0.1:8765**.

### Bước 4b: Đăng nhập Anthropic cho Claude Supervisor (Tùy chọn)
- Khuyến nghị: cài Anthropic CLI và chạy `ant auth login` (đăng nhập bằng trình duyệt, không cần tạo key).
- Hoặc: thêm `ANTHROPIC_API_KEY=...` vào `.env` (xem `.env.example`).
- Lưu ý: ảnh render và ảnh chụp hiện vật (đã thu nhỏ) được gửi tới Anthropic API; tắt bằng `supervisor.send_images: false`.

### Bước 4: Cấu hình API Key cho Auto-QA Agent (Tùy chọn)
- Copy `.qa_agent_config.example.json` thành `.qa_agent_config.json` (file này nằm trong `.gitignore`, **tuyệt đối không commit**), hoặc nhập trực tiếp trên tab **Auto-QA Agent** của giao diện Web.
- Copy `.env.example` thành `.env` nếu muốn cấu hình qua biến môi trường (`GEMINI_API_KEY`).

---

## 4. Bản Đồ Mã Nguồn Chi Tiết (Codebase Map)

### 4.1. Entrypoints & Batch Scripts
| File | Chức năng |
| :--- | :--- |
| `app_ui.py` | HTTP server (stdlib `ThreadingHTTPServer`, 0 web framework ngoài), quản lý `JobManager`, hàng đợi Batch, tiến trình từng bước, `taskkill /F /T`, REST API cho 6 tab UI (gồm `/api/supervisor/*`, `/api/versions*`, `/api/metrics`) + nút mở Blender Polish / Re-export hàng loạt. |
| `ui/index.html` | Giao diện Studio Control Panel 6 tab (chọn Engine Metashape/RealityScan, 7 chế độ hiện vật, tùy chọn Polish Workspace, Auto-QA Agent, Claude Supervisor: giao việc, duyệt yêu cầu, số đo, snapshot/rollback, duyệt bản cuối). |
| `main.py` | CLI chính hỗ trợ đủ 7 chế độ: `rigid`, `rigid-multiface`, `thin-2sided`, `soft-deformable`, `photo-only-rigid`, `photo-only-soft`, `photo-only-thin` cùng cờ `--engine`, `--sheet-thickness-mm`, `--export-blend-polish`. |
| `batch_run.py` | CLI chạy hàng loạt quét thư mục gốc, tự phân loại từng hiện vật, xuất `batch_summary.csv` / `.json`. |
| `fix_feedback.py` | CLI Stage 6 hậu kỳ Blender theo mô tả tiếng Việt + chọn điểm 3D tương tác (`--pick`). |
| `0.cai_dat_may_moi.bat` | Cài app + `.venv` theo luồng (Mask / Render / cả 2). |
| `1.kiem_tra_moi_truong.bat` | `doctor.py`: PASS/WARN/FAIL từng thành phần. |
| `2.mask_tach_nen_anh.bat` | Mở tool mask (BiRefNet) để tạo mask tay cho ảnh. |
| `3.render_dung_3d.bat` | Mở Web Control Panel (`:8765`). |
| `4.render_xuat_lai_sau_blender.bat` | Xuất hàng loạt lại GLB + View OBJ + Master PNG sau khi hậu sĩ chỉnh tay trên các file `<ID>_polish.blend`. |

### 4.2. Thư mục `core/` (56 modules — bảng dưới liệt kê các module chính)
| Module | Vai trò kỹ thuật |
| :--- | :--- |
| `core/orchestrator.py` | Pipeline chuẩn cho `rigid` (STL + 1 tư thế), hỗ trợ cả Metashape & RealityScan. |
| `core/multiface_orchestrator.py` | Pipeline cho `rigid-multiface`, `thin-2sided`, `soft-deformable` (tự phát hiện `pose_1`/`pose_2`, `mat-tren`/`mat-duoi`, `MatA`/`MatB`; post-warp IoU re-audit; lọc camera góc sát `< 30°` ở tư thế biến dạng; tự tạo `<ID>_polish.blend`). |
| `core/stl_free_orchestrator.py` | Pipeline không-STL cho `photo-only-soft` và `photo-only-thin` (lọc camera thẳng đứng chống lóa `cos >= 0.92`, cân màu bảo toàn sắc độ, giới hạn `mask_erode <= 6 px`, xuất GLB 8K vải mờ `roughness=0.96, specular_ior=0.03`). `photo-only-soft`: align chung 1 chunk (`_try_joint_alignment`) → mesh riêng từng tư thế + ghép biến dạng (`_try_deform_fuse`) → master theo kích thước thân → (tuỳ chọn) bỏ dây treo (`stage2c_remove_hanger`) → TPS + dán sát mesh riêng (`surface_snap`) → chiếu ảnh → trộn có cổng đáy (`base_band_z`). |
| `core/stl_free_deform.py` | `fuse_two_poses_nonrigid`: deformation graph (point-to-plane + Laplacian) nắn tư thế 2 (lật) vào tư thế 1 theo dải hông chung; tư thế 2 chỉ góp phần đáy (cắt 25% tầm với); kéo khít dải chuyển + Poisson depth 10 + Taubin cục bộ quanh đường cắt. Thay cho thao tác tay free-form + marker trong Metashape. |
| `core/hanger_cleanup.py` | `flatten_top_hanger`: tìm phần mảnh (< 9 mm) nhô trên đỉnh (nút dây cước treo quai), ép xuống đỉnh quai, làm mềm vải bán kính 30 mm; chỉ đổi toạ độ đỉnh, giữ UV; STL nhận cùng trường dịch chuyển. |
| `core/thin_sheet_warp.py`, `core/thin_pattern_sync.py` | `thin-2sided`: uốn viền STL theo mask ảnh (TPS 2D trong mặt phẳng); chọn ảnh thẳng nét + đồng bộ hoạ tiết 2 mặt (trường lệch theo ô 20 mm). |
| `core/texture_brighten.py` | Tăng sáng texture tuỳ chọn (gain tuyến tính giữ màu, vai mềm, không cộng dồn; `ev=0` hoàn tác). |
| `core/ortho_stitch_matcher.py` | **Lõi của chế độ `photo-only-thin`:** (1) `render_topdown_ortho_from_photos()` dựng ảnh trực giao không lỗ thủng từ 3 camera thẳng đứng + mask; (2) `match_two_sided_ortho_images()` 72 góc × 7 tỷ lệ 2D FFT + Patch-NCC + RANSAC Similarity; (3) `build_clean_heightfield_thin_sheet()` lọc sạch mép cuộn ngược (`|nz| <= 0.65`) dựng tấm vải 2.5D kín khối `watertight`; (4) `_write_analytical_2island_uv_obj()` trải UV 2 mảnh liền mạch Mặt Trước / Mặt Sau. |
| `core/texture_color_fidelity.py` | Cân chỉnh màu sắc bảo toàn tuyệt đối sắc độ (`0°` lệch hue): dùng **1 đường cong độ sáng duy nhất** (`Y_out = scale * (Y/255)^gamma`) + cân bằng trắng trung tính `±4%` theo ảnh gốc thẳng đứng. |
| `core/realityscan.py` | Backend đầy đủ cho **Epic Games RealityScan 2.2** CLI (calibration grouping, lọc ảnh mờ Laplacian, align, build UV, chiếu texture đa mặt) + `export_web_pbr_glb_universal()` gọi Blender 5.x. |
| `core/nonrigid_warp.py` | **Visible-Only 2-Stage Coarse-to-Fine TPS** (không ép neo=0 lên mặt khuất của bèo nhún; giảm sai số `p90` trên mẫu gối `3D3` từ `34.6 mm -> 4.0 mm`, `IoU 0.65 -> 0.956`) + Out-of-Mask Silhouette Bleed Filter + `snap_obj_to_surface` (dán lưới chiếu sát mesh riêng của tư thế theo tia pháp tuyến → chi tiết mảnh như nẹp viền không ăn màu vải bên cạnh). |
| `core/uv_blender.py` | `blend_thin_2sided_uv_textures()` (Normal-Gated 0% xuyên mặt + `fill_rim_from_faces=True` lọc 16px viền đen bàn chụp trước khi tô cạnh mép vải) & `blend_soft_multipose_uv_textures()` (Hemisphere-Gated Multi-Band Laplacian Pyramid; `base_band_z=(lo, hi)`: tư thế 2 sở hữu đáy + nẹp đáy, chuyển sang tư thế 1 trên vải trơn của hông). |
| `core/blender_polish.py` | Điều phối tạo `<ID>_polish.blend` (250k mặt giữ 100% Master UV + 3 slot Clone 8K) và re-export hàng loạt. |
| `core/stl_free_merge.py` | Ghép 2 nửa lưới 3D cho `photo-only-soft` (đường cũ: quét góc yaw + đối cực + ICP + Screened Poisson); `build_synthetic_master_from_joint_mesh(size_ref="body")` + `body_extent_without_thin_parts` (đo kích thước theo thân, bỏ quai/dây bằng morphological opening); `cap_small_holes`. |
| `core/batch_manager.py` | Quét thư mục hiện vật tự động, phát hiện `MatA`/`MatB` + không có STL -> tự đề xuất `photo-only-thin`. |
| `core/registration.py` & `core/multiface_registration.py` | FPFH/RANSAC/Umeyama + CloudCompare/Open3D ICP + chống lật 180° bán cầu. |
| `core/silhouette_qa.py` & `core/real_qa.py` | Kiểm định Silhouette IoU theo ống kính Brown-Conrady, chuẩn hóa EXIF mask, erode mask, fill unseen pixels. |
| `core/obj_view_export.py` & `core/obj_transform.py` | Xuất `*_view.obj` (Y-Up, mét, xoay mượt 360°), `patch_glb_double_sided()`, kiểm định sai số `< 0.01 mm` so với STL. |
| `core/texture_delight.py`, `core/texture_despill.py`, `core/texture_inpaint.py` | Khử bóng 3D raycast, khử ám màu viền, vá lỗ texture. |
| `core/auto_qa_agent.py`, `core/vlm_qa.py`, `core/renderer.py` | Auto-QA Agent 3 tầng (Lit + Clay + Ảnh gốc) & Open3D offscreen renderer. |
| `core/versioning.py` | Snapshot / rollback thư mục output theo nội dung (`_versions/blobs/<sha256>` + `vNNN/manifest.json`); OBJ không đổi chỉ lưu 1 lần; `v001` (baseline) không bao giờ bị xóa. CLI: `python -m core.versioning list|snapshot|rollback|diff <out_dir>`. |
| `core/metrics.py` | `get_metrics(out_dir)` gom mọi số đo (hình học vs STL, IoU từng tư thế — ưu tiên IoU sau warp, painted ratio, real-photo QA, thống kê màu texture) + danh sách `checks` pass/warn/fail; `compare_metrics(before, after)` phát hiện cải thiện / xấu đi. CLI: `python -m core.metrics <out_dir>`. |
| `core/guardrails.py` | Quy tắc cứng bằng code: whitelist hành động + giới hạn tham số, chặn bịt lỗ trên vải/mỏng/mềm, erode ≤ 6 px cho photo-only, WB ±4%, kiểm tra Master OBJ không đổi (sửa chỉ-texture) hoặc bbox lệch < 0.01 mm (re-texture). |
| `core/safe_fix.py` | `run_guarded_fix()`: guardrail → snapshot → chạy → kiểm tra hình học + số đo → giữ hoặc tự rollback. Auto-QA Agent đi qua hàm này cho mọi bước tự sửa. |
| `core/agent_tools.py` | Lớp tool cho AI giám sát (trung lập nhà cung cấp): 12 tool có JSON-Schema (`list_outputs`, `inspect_input`, `get_metrics`, `render_qa_views`, `get_reference_photos`, `list_versions`, `diff_versions`, `apply_fix`, `run_pipeline`, `rollback_version`, `request_human_review`, `finish_review`). `ToolBox.dispatch()` kiểm tham số, chặn đường dẫn ngoài `output_*`, xin duyệt người (run_pipeline, re-texture, rollback), giới hạn ngân sách GPU / số lần sửa / số lượt gọi, ghi nhật ký `audit.jsonl`. Việc nặng đi qua `Executor` (`app_ui.JobExecutor`). |
| `core/claude_supervisor.py` | Vòng lặp AI giám sát dùng **Claude (`claude-opus-5-5`)** qua Anthropic SDK: tự lập kế hoạch, gọi 12 tool của `agent_tools`, xem ảnh render + ảnh gốc, sửa, kết luận `finish_review`. Lịch sử hội thoại chỉ nối thêm (giữ cache + thinking), bật fallback khi bị từ chối, giới hạn lượt/chi phí (`supervisor:` trong `config.yaml`). Lưu `_supervisor_runs/<thời gian>/` (transcript, audit, result). Web Panel: `POST /api/supervisor/run {kind: review|build|triage}`, `GET /api/supervisor/pending`, `POST /api/supervisor/decide {id, approve}`. CLI: `python -m core.claude_supervisor review output_xxx [--provider gemini|claude]`. Chọn backend bằng `supervisor.provider` (mặc định `gemini`). |
| `core/gemini_supervisor.py` | Backend Gemini cho cùng vòng giám sát (REST `generateContent` + function calling, không thêm thư viện). Key: `GEMINI_API_KEY` / `.env` / key đã lưu ở tab Auto-QA, gửi qua header. Tự chờ và thử lại khi bị giới hạn tốc độ (429). |
| `core/supervisor_eval.py` | Giai đoạn 5: chấm AI supervisor trên bộ mẫu `supervisor_eval_set.yaml` ở chế độ chỉ chấm (không có tool sửa/rollback/pipeline). `python -m core.supervisor_eval plan|run|score`; báo cáo `_supervisor_runs/eval_<ts>/eval_report.md`. Đạt khi duyệt nhầm = 0. |
| `core/auto_mask.py` + `tools/auto_mask_runner.py` | Tự tạo mask cho tư thế không có thư mục mask bằng tool ngoài **Batch AI Background Remover v4.0** (rembg + BiRefNet, onnxruntime-gpu). Tool chạy bằng `.venv` riêng qua subprocess (`python -I tools/auto_mask_runner.py`, gọi `BatchProcessor` chế độ `single_folder` + `mask_bw`), không import vào `.venv` harness (harness không có `cv2`/`rembg`). Mask đặt ngang hàng thư mục ảnh (`X/jpg/mat-tren` → `X/mask/mat-tren`) — **không bao giờ bên trong thư mục ảnh** vì `ms_align_and_rough.py` quét ảnh đệ quy; không ghi được thì vào `work/auto_masks/<pose>`. Gọi từ `main.py` (trước khi tự chia tư thế với thư mục phẳng, sau `discover_pose_dirs` cho từng tư thế) → Panel/batch có luôn. Lỗi tool → chạy tiếp không mask như cũ. Config `auto_mask:`; CLI `--auto-mask/--no-auto-mask`; `python -m core.auto_mask <thư mục ảnh>`. Test: `tests/conftest.py` chặn chạy tool thật. |
| `core/system_info.py`, `core/state.py`, `core/stl_inspector.py`, `core/cloudcompare.py`, `core/feedback_fixer.py`, `core/hitl_picker.py` | Tự dò engine/GPU/Blender, quản lý `--resume`, kiểm tra STL, wrapper CloudCompare, Stage 6 picker. |

### 4.3. Thư mục `metashape_scripts/` (7 scripts)
- `ms_align_and_rough.py`: Align ảnh, gradual selection lọc tie-points, xuất `cameras.json` (Brown-Conrady) và half-mesh.
- `ms_project_texture.py`: Chiếu texture 8K trực tiếp trong không gian mm của STL (`rigid`).
- `ms_multiface_texture.py`: `rigid-multiface`, `build-master-uv`, `project-shared-uv` (hỗ trợ `allow_bulk_disable` cho bộ lọc camera thẳng đứng trên vải mỏng), `export-web-glb-from-obj`.
- `ms_chunk_merge_tool.py`: Tool ghép 2 chunk `.psx` có sẵn bằng marker.
- `ms_pose_models.py`: Trên project align chung, dựng mesh riêng từng tư thế chỉ bằng camera của tư thế đó (không volumetric masks → giữ quai); không lưu đè project.
- `ms_export_project.py`: Xuất project Agisoft sửa tay `<ID>.psx` + `<ID>.files/` (chunk đặt về hệ mm của STL), gọi từ `core/agisoft_export.py`.
- `ms_align_merge_chunks.py`: Đường thay thế "mỗi tư thế 1 chunk → Align/Merge Chunks" (`photo_only_merge: chunks`; dễ thất bại khi mask chuẩn).

### 4.4. Thư mục `blender_scripts/` (4 scripts — chạy headless trong Blender 5.x)
- `blender_web_glb.py`: Decimate giữ nguyên Master UV (tái sử dụng trực tiếp ảnh Master Diffuse — **0% mờ do re-bake**, chỉ thu nhỏ về `--texture-size`), bake Normal theo `--texture-size` (mặc định `web_glb_texture_size` = 4096) + AO ≤ 4K trên Cycles GPU OptiX/CUDA, xuất GLB chuẩn Y-Up mét với `--roughness` / `--specular-ior`.
- `blender_build_polish_workspace.py`: Tạo `<ID>_polish.blend` chuẩn Texture Paint/Clone (3 slot 8K: Final Blended, Pose 1, Pose 2).
- `blender_close_holes.py` & `blender_feedback_fix.py`: Bịt lỗ lưới và sửa vết hằn / xóa chi tiết cục bộ (Stage 6).

---

## 5. Câu Lệnh CLI Thường Dùng

```powershell
# 1. Khăn tay / vải thêu 2 mặt KHÔNG cần STL (photo-only-thin)
.\.venv\Scripts\python.exe main.py --artifact-type photo-only-thin `
  --poses "D:\data\9351\jpg\MatB" "D:\data\9351\jpg\MatA" `
  --pose-masks "D:\data\9351\mask\MatB" "D:\data\9351\mask\MatA" `
  --target-size-mm 315.0 --sheet-thickness-mm 1.5 `
  --out "output_9351" --no-vlm --no-hitl

# 2. Hiện vật mềm biến dạng CÓ STL (soft-deformable + tạo sẵn file Blender Polish)
.\.venv\Scripts\python.exe main.py --artifact-type soft-deformable `
  --stl "D:\data\3d3\scan3d\3D3.stl" `
  --poses "D:\data\3d3\jpg\pose_1" "D:\data\3d3\jpg\pose_2" `
  --pose-masks "D:\data\3d3\mask\pose_1" "D:\data\3d3\mask\pose_2" `
  --out "output_3d3" --export-blend-polish --resume

# 3. Chạy bằng Epic Games RealityScan 2.2 thay vì Metashape
.\.venv\Scripts\python.exe main.py --engine realityscan --artifact-type rigid-multiface `
  --stl "D:\data\83kl17\83KL17.stl" `
  --poses "D:\data\83kl17\jpg\pose_1" "D:\data\83kl17\jpg\pose_2" `
  --out "output_83kl17_realityscan"

# 4. Chạy hàng loạt nhiều hiện vật
.\.venv\Scripts\python.exe batch_run.py --root "D:\data\batch_folder" --resume

# 4b. Túi xách / hiện vật mềm KHÔNG STL, 2 tư thế (đứng + lật úp thấy đáy)
#     --target-size-mm = cạnh dài nhất của THÂN (không tính quai/dây)
#     Bỏ nút dây cước treo quai: thêm "remove_top_hanger: true" vào mục multiface của file --config
.\.venv\Scripts\python.exe main.py --artifact-type photo-only-soft --engine metashape `
  --poses "D:\data\tui\jpg\mat-tren" "D:\data\tui\jpg\mat-duoi" `
  --pose-masks "D:\data\tui\mask\mat-tren" "D:\data\tui\mask\mat-duoi" `
  --target-size-mm 290 --out "output_tui" --no-vlm

# 5. Chạy toàn bộ 213 bài kiểm thử tự động
.\.venv\Scripts\python.exe -m pytest -q tests/
```

---

## 6. Các Bài Học Kỹ Thuật & "Bẫy" Cần Tránh Khi Phát Triển Tiếp

1. **Thư viện Python trong `.venv` (không có `cv2`, `networkx`, `skimage`, `torch`):**
   - **KHÔNG gọi `trimesh.split()`** (gây lỗi `No module named 'networkx'`); luôn dùng `scipy.sparse.csgraph.connected_components` (xem `_keep_largest_component` trong `core/ortho_stitch_matcher.py`).
2. **Dựng lưới không-STL cho vải mỏng (`photo-only-thin`):**
   - Lưới depth-map thô của Metashape luôn bị **cuộn mép ngược 10–15% số mặt** quanh rìa khăn; tuyệt đối không gọi `solidify` trực tiếp lên lưới thô mà phải đi qua `build_clean_heightfield_thin_sheet()` (chỉ lọc mặt hướng trên `|nz| > 0.65`).
   - Ảnh gốc chụp nghiêng trên nền bàn đen bị máy ảnh tự tăng sáng + lóa chỉ thêu lụa; phải bật bộ lọc chỉ chiếu camera thẳng đứng (`cos >= 0.92`) kèm `allow_bulk_disable: true` trong `camera_iou.json`.
3. **Cân chỉnh màu sắc (`core/texture_color_fidelity.py`):**
   - **TUYỆT ĐỐI KHÔNG** áp đường cong quantile/histogram phi tuyến độc lập cho từng kênh R, G, B (sẽ gây cháy cam/ám màu nặng khi phân bố màu 2 mặt lệch nhau nhẹ). Chỉ dùng 1 đường cong độ sáng `Y` duy nhất bảo toàn sắc độ + cân bằng trắng trung tính kẹp `±4%`.
   - Trước khi `distance_transform_edt` tô viền cạnh `1.5 mm`, luôn lọc bỏ pixel tối nền bàn (`lum < 65`) trong dải `16 px` ngoài cùng của đảo UV để không kéo vệt đen ra viền khăn.
4. **UV-Seam Vertex Splitting trong `trimesh`:**
   - Khi load OBJ có UV bằng `trimesh`, số đỉnh `len(mesh.vertices)` bị tách dọc theo đường UV seam lớn hơn file OBJ gốc — luôn ánh xạ lại bằng `cKDTree` khi tính trọng số visibility theo đỉnh.
5. **Blender 5.x GLB Texture Sharpness & Matte Fabric PBR:**
   - Khi giữ nguyên single-page Master UV qua Collapse Decimate, `blender_web_glb.py` **tái sử dụng trực tiếp ảnh Master Diffuse** (không bake lại qua Cycles) để không mờ do re-bake; ảnh vẫn bị thu nhỏ về `web_glb_texture_size` (mặc định 4096) — muốn GLB 8K thì đặt 8192.
   - Với vải mờ (`thin_sheet`), luôn đặt `roughness=0.96, specular_ior=0.03` (`specularFactor=0.06`) để tránh lóa trắng trong 3D Viewer.
6. **Agisoft Metashape Pro 2.3.2 API:**
   - `doc.alignChunks(method=1, fit_scale=True)`, `doc.mergeChunks(copy_point_clouds=True, copy_masks=True, merge_markers=True, merge_assets=True)`, không dùng `downscale=1` trong `buildTexture()`, không gọi `closeHoles(level=100)` trên vải mỏng/bèo nhún.
7. **Sửa hậu kỳ tự động phải đi qua `core.safe_fix.run_guarded_fix`:**
   - Không gọi trực tiếp `delight_textured_obj_shadows(..., in_place=True)` / `despill_chroma_fringe_obj(...)` từ code tự động mới; nếu là thao tác thủ công, gọi `versioning.snapshot_outputs()` trước.
   - API Web Panel: `GET /api/versions?out_dir=`, `GET /api/metrics?out_dir=`, `POST /api/versions/rollback {out_dir, version}`.
   - `_versions/` nằm trong thư mục `output_*` (đã được `.gitignore`); mặc định giữ baseline + 10 bản gần nhất.
8. **Hiện vật mềm không STL (`photo-only-soft`, túi xách):**
   - Bắt buộc đúng 2 tư thế, tư thế 1 = đứng (thấy nắp + 4 hông), tư thế 2 = lật úp (thấy đáy); đủ mask cho mọi ảnh. Tránh tên MatA/MatB và từ khoá vải mỏng (khăn, thêu…) kẻo bị nhận là `photo-only-thin`.
   - `alignChunks` (point-based) thất bại khi mask chuẩn ("no common object points") hoặc khớp nhầm theo mặt bàn khi mask thiếu → mặc định `photo_only_merge: joint`.
   - Lưới chiếu ảnh phải trùng mesh riêng của tư thế (`surface_snap`); lệch 0,5–2 mm là đủ làm nẹp viền mảnh nhận màu vải.
   - Ảnh tư thế 1 ở dải sát đáy bị nhoè/khuất do tì bàn → dải chuyển texture phải nằm cao trên vải trơn (`photo_only_base_band_lo/hi` 0.85/1.25), không đặt trên nẹp đáy.
   - Panel: ô "Kích thước thật" = cạnh dài nhất của thân; ô "Bỏ dây treo" (Tùy chọn nâng cao, chỉ hiện ở chế độ Chỉ ảnh · mềm; tab Hàng loạt có ô chung). Sửa `app_ui.py` / `ui/index.html` cần khởi động lại Panel.
9. **Bảo mật khi bàn giao / đẩy Git:**
   - Gói bàn giao đã loại trừ hoàn toàn `.qa_agent_config.json`, `.env`, `.venv/`, `output_*/`, `*.psx`, `*.rsproj`, `__pycache__/`, `.pytest_cache/`.
