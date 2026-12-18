# Kiến trúc stl-tex-harness (tóm tắt 1 trang)

Chi tiết lệnh chạy: `README.md`. Lịch sử cũ: `HANDOFF.md` (dài, chỉ tra cứu khi cần).

## Hai luồng
```
 LUỒNG MASK                        LUỒNG RENDER
 ảnh chụp ──► tools/Batch_AI_…  ──► mask ──►  [1] Kiểm tra STL        core/stl_inspector.py
            (rembg + BiRefNet,                [2] Align ảnh           metashape_scripts/ms_align_and_rough.py
             .venv riêng, GPU)                [3] Đăng ký STL ↔ ảnh   core/registration.py, cloudcompare.py, silhouette_qa.py
                                              [4] UV + texture        metashape_scripts/ms_project_texture.py
                                              [5] Xác minh + xuất     core/obj_transform.py, real_qa.py
                                              [6] Polish / web GLB    blender_scripts/*, core/blender_polish.py
                                              ── QA: Vision QA (Gemini | Ollama | OpenAI-compat) core/auto_qa_agent.py
```
- Harness gọi tool mask qua `core/auto_mask.py` → `tools/auto_mask_runner.py` (subprocess, không import).
- Điều phối: `core/orchestrator.py` (chuẩn), `core/multiface_orchestrator.py` (nhiều mặt),
  `core/stl_free_orchestrator.py` (không STL). Batch: `core/batch_manager.py`. Panel: `app_ui.py` + `ui/`.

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
`SETUP_MAY_MOI.bat` / `install_apps.ps1` dựng lại môi trường (9 bước, 4 nhóm).
`doctor.py` kiểm tra nó chạy được thật (license Metashape, Blender nền, GPU của tool mask…).

## Điểm cần dọn (chưa làm)
- Hai engine dựng ảnh (Metashape, RealityScan — `core/realityscan.py`) chưa chung một interface.
  RealityScan đang **đóng băng** (tập trung Metashape); khi phát triển lại thì làm interface chung trước.
- `realityscan.py` chứa ~280 dòng dùng chung với Metashape (xuất GLB, lọc tie point, trọng số tư thế).
- TEASER++ (`registration.py`) là nhánh chết: thư viện không được cài ở đâu.
- 3 hệ QA bằng AI chồng nhau: `vlm_qa.py` (đang tắt), `auto_qa_agent.py` (đang dùng, Gemini),
  `claude_supervisor.py` + `gemini_supervisor.py`. Mỗi cái tự gọi Gemini theo cách riêng.
- 6 module `core/texture_*` là công cụ chạy tay (README mục 9), nằm lẫn với code pipeline.
- Nhiều provider AI (Vision QA + supervisor Claude/Gemini) phân nhánh rải rác.
- File quá lớn: `app_ui.py`, `core/multiface_orchestrator.py`, `core/ortho_stitch_matcher.py`.
