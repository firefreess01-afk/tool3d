# Kiến trúc stl-tex-harness (tóm tắt 1 trang)

Chi tiết lệnh chạy: `README.md`. Lịch sử cũ: `HANDOFF.md` (dài, chỉ tra cứu khi cần).

## Hai luồng
```
 LUỒNG MASK                        LUỒNG RENDER
 ảnh chụp ──► tools/Batch_AI_…  ──► mask ──►  [1] Kiểm tra STL        core/stl_inspector.py
            (rembg + BiRefNet,                [2] Align ảnh           metashape_scripts/ms_align_and_rough.py
             .venv riêng, GPU)                [3] Đăng ký STL ↔ ảnh   core/registration.py, cloudcompare.py, silhouette_qa.py
                                                  xoay quanh trục    core/axisym_tiepoints.py (thử nghiệm)
                                              [4] UV + texture        metashape_scripts/ms_project_texture.py
                                                  che vùng mất nét   core/photo_focus.py (vật cứng có STL, thử nghiệm)
                                              [5] Xác minh + xuất     core/obj_transform.py, real_qa.py
                                              [6] Polish / web GLB    blender_scripts/*, core/blender_polish.py
                                                  góc nhìn ban đầu   core/view_orient.py (mọi luồng xuất GLB đi qua finalize_view_outputs)
                                                  xếp thư mục        core/artifact_folder.py (mỗi hiện vật một thư mục, thử nghiệm)
                                              ── QA: Auto-QA (Gemini | Ollama) core/auto_qa_agent.py; Supervisor core/claude_supervisor.py
```
- Harness gọi tool mask qua `core/auto_mask.py` → `mask_cli.py` nằm trong tool mask (v4.1 trở lên); bản cũ: `tools/auto_mask_runner.py`. Vật mảnh: model `sam2-auto` (`core/sam2_auto.py` của tool mask). Luôn là subprocess, không import.
- Kiểm chất lượng: `core/state.py` và `main.py` gọi `core/quality_gate.py` (dừng sớm, chấm cuối), số đo từ `core/photo_check.py`. Hàng đợi của panel: `_batch_worker` trong `app_ui.py` + `core/night_queue.py` (`batch_queue.json`).
- Vật cứng nhiều tư thế: khớp STL qua `register_rigid_pose` (`core/outline_register.py`: điểm ghép trước, viền bóng dự phòng); mặt không có ảnh: `core/rigid_unseen_fix.py`; chữ khắc nhòe: `core/rigid_detail_photo.py` (chỉ định ảnh).
- Gợi ý loại từ ảnh (thử nghiệm): `core/artifact_recognizer.py` → `tools/recognize_runner.py` (subprocess, Python có torch ở `recognize.python`).
- Điều phối: `core/orchestrator.py` (chuẩn), `core/multiface_orchestrator.py` (nhiều mặt),
  `core/stl_free_orchestrator.py` (không STL; túi vải 2 phom → `core/cloth_bag/pipeline.py` +
  `metashape_scripts/ms_cloth_bag.py`; vật tối trên bàn xoay có chấm → `core/pose_dots_align.py` =
  `dot_resection.py` + `object_motion.py` + `ms_known_cameras.py`, thử nghiệm;
  gối, thử nghiệm: có STL → `core/soft_flip_register.py` + `cloth_arap.py` + `openwork_clean.py`, không STL → `core/soft_two_shell.py`,
  cả hai dùng `ms_background_align.py`). Batch: `core/batch_manager.py`. Panel: `app_ui.py` + `ui/`.

## Ranh giới môi trường
| Thành phần | Chạy bằng | Giao tiếp |
|---|---|---|
| Harness (`core/`, `app_ui.py`, `main.py`) | `.venv` (Python 3.12, `requirements.lock.txt`) | — |
| Tool mask | `tools/Batch_AI_Background_Remover_v4.0/.venv` | subprocess + thư mục ảnh/mask |
| `metashape_scripts/` | Python trong Metashape Pro (`metashape.exe -r`) | tham số dòng lệnh + JSON metrics |
| `blender_scripts/` | Python trong Blender (`--background`) | tham số + file |
| CloudCompare | CLI | file point cloud / ma trận |
| Ollama (tùy chọn) | server cổng 11434 | HTTP |

## Cấu hình
`config.yaml` (chung, commit) ← ghi đè bởi `config.local.yaml` (riêng máy, không commit) —
`core/state.py::load_config`. Mỗi lần chạy lưu bản chụp `ui_run_config.yaml` vào thư mục output
(bản chụp không bị `config.local.yaml` ghi đè).

## Môi trường
`0.cai_dat_may_moi.bat` / `install_apps.ps1` dựng lại môi trường (9 bước, 4 nhóm).
`doctor.py` kiểm tra nó chạy được thật (license Metashape, Blender nền, GPU của tool mask…).

## Điểm cần dọn (chưa làm)
- Hai engine dựng ảnh (Metashape, RealityScan — `core/realityscan.py`) chưa chung một interface.
  RealityScan đang **đóng băng** (tập trung Metashape); khi phát triển lại thì làm interface chung trước.
- 2 hệ QA bằng AI (đã bỏ `vlm_qa.py` + OpenAI ngày 2026-12-18): `auto_qa_agent.py` (đang dùng, Gemini),
  `claude_supervisor.py` + `gemini_supervisor.py`. Mỗi cái tự gọi Gemini theo cách riêng.
- 6 module `core/texture_*` là công cụ chạy tay (README mục 9), nằm lẫn với code pipeline.
- File quá lớn: `app_ui.py`, `core/multiface_orchestrator.py`, `core/ortho_stitch_matcher.py`.

## Đã dọn (2026-12-18)
- Xóa nhánh chết TEASER++ trong `registration.py`.
- 3 hàm dùng chung (xuất GLB web, lọc tie point, trọng số tư thế) chuyển từ `realityscan.py`
  sang `core/engine_shared.py` — luồng Metashape không còn phụ thuộc file RealityScan.
- `photogrammetry.engine = metashape`.
- Bỏ `core/vlm_qa.py` (QA AI trong pipeline, đang tắt) và mọi nhánh OpenAI.
  `--use-vlm` / `--no-vlm` vẫn được nhận nhưng không làm gì (giữ cho batch và lệnh cũ).
