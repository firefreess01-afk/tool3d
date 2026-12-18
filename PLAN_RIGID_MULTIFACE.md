# PLAN — Tối ưu `rigid-multiface` (vật cứng lật nhiều mặt, có STL)

> Lập 16/12/2026. Mục tiêu người dùng: ghép hiện vật cứng lật nhiều mặt **không biến dạng khi lật**, **texture khớp STL**.
> Theo dõi tiến độ ở [HANDOFF.md](HANDOFF.md) mục "Đang làm".

## 1. Hiện trạng (đọc từ code)

| Khâu | Code | Chỗ yếu |
|---|---|---|
| Align | `prepare_joint_rigid_pose` (1 chunk mọi tư thế, mask strict) → không đạt thì từng tư thế | Từng tư thế: khớp STL **độc lập**; chỉ 2 tư thế có ràng buộc "đối bán cầu" (`multiface_orchestrator.py` ~l.1203); ≥ 3 tư thế không ràng buộc chéo |
| Khớp STL | `registration.register_stl_to_tie_points`: FPFH/RANSAC/PCA24 → xếp hạng IoU → CloudCompare ICP tie points → `axisym_refine` | Pose cuối **chỉ do ICP tie points** (thưa, nhiễu). Silhouette chỉ chọn ứng viên + audit; raster bằng rải điểm scale 0.12–0.15 (1 px ≈ 7–8 px ảnh gốc) → không tinh chỉnh dưới mm |
| Loại camera | IoU < `min_camera_iou` 0.76 | Camera IoU 0.80 vẫn lệch vài mm → bóng ma / mối nối lệch trong Mosaic |
| Texture | `ms_multiface_texture.py --mode rigid-multiface`: gom camera mọi tư thế → hệ mm STL → `buildTexture` Mosaic 1 lần | Không chọn tư thế cho vùng; **không cân sáng giữa tư thế**; vùng tì bàn vẫn dùng; erode cố định 20 px |
| QA | IoU 10 camera, real-photo QA | **Không đo độ khớp texture giữa các tư thế** |

Vật cứng → chênh lệch giữa tư thế phải ≈ 0 (trừ ánh sáng); lệch texture = sai đăng ký camera↔STL hoặc do ghép ảnh.

## 2. Tiêu chí đạt (ngưỡng chốt sau P0)

| Mã | Chỉ số | Mục tiêu đề xuất |
|---|---|---|
| M1 | Lệch viền STL chiếu ↔ viền mask, từng camera, px ảnh gốc | trung vị ≤ 1,5 px, p90 ≤ 3 px |
| M2 | Lệch họa tiết giữa 2 tư thế trên vùng cùng thấy (bề mặt STL) | trung vị ≤ 0,3 mm; tương quan chi tiết ≥ 0,6 |
| M3 | Chênh màu tại mối nối tư thế | ΔE trung vị ≤ 3 |
| M4 | Hình học Master | < 0,01 mm (đã có) |
| M5 | Texel không tô / texel đen | ≤ 1% / ≤ 3% |

## 3. Giai đoạn

- **P0 — Công cụ đo + mốc**: `core/multipose_consistency.py` (M1–M3; tô màu điểm STL từ từng tư thế có z-buffer, so chi tiết cục bộ như `photo_consistency.py`, phase correlation); đo trên 8305 r3, 6829; script hồi quy chạy từ align đã lưu.
- **P1 — Khớp STL dưới mm**: 1a tinh chỉnh theo viền silhouette mọi camera tốt (raster lưới có che khuất, scale 0.3→0.5, robust, thô→tinh; tổng quát hoá `refine_thin_pose_by_silhouette_chamfer`); 1b tinh chỉnh theo màu giữa tư thế (tối đa M2); 1c từng tư thế: tối ưu đồng thời, chung tỉ lệ; mở rộng `choose_joint_two_pose_orientation` cho N tư thế + giả thuyết đối xứng (180°, 90° vật vuông, quanh trục). Mọi bước có cờ config, tự bỏ qua nếu không cải thiện.
- **P2 — Từng camera**: 2a loại theo M1 (ngưỡng px thích ứng) + `camera_consensus` cho chế độ có STL; 2b tinh chỉnh nhỏ từng camera (chỉ khi đủ họa tiết; 6829 kim loại bóng đã thất bại); 2c erode mask theo camera (≈ 2× sai số viền, ≥ 4 px).
- **P3 — Ghép texture**: 3a cân sáng tư thế/camera (1 gain sáng + WB ±4%, KHÔNG đường cong từng kênh); 3b loại vùng tì bàn mỗi tư thế; 3c đường ghép kiểm soát (chiếu từng tư thế lên UV chung + trộn trọng số; khung có sẵn: `compute_pose_visibility_weights_for_rigid` + `blend_soft_multipose_uv_textures`) so A/B với Mosaic; 3d vùng không thấy → `fill_holes_3d`.
- **P4 — Tích hợp**: M1–M5 vào `core/metrics.py`, report, Panel, Supervisor; mặc định tắt → bật khi đạt golden.

Thứ tự: P0 → P1a → P3a+3b → P2a/2c → P1b/1c → P3c → P4.

## 4. Phòng thử ảo (virtual bench) — đã được duyệt 16/12

Không có data thật + máy dev không chạy Metashape → phát triển P0–P3a trên dữ liệu tổng hợp có đáp án.

- **Nguồn**: Google Scanned Objects (1.030 mesh OBJ + texture PNG, CC-BY 4.0, ~12 MB/vật). Tải **5–8 vật (< 100 MB)** vào `E:\0.Tailieu\01.BTMT\_public_datasets\gso\` (thư mục riêng, dữ liệu không tin cậy: không chạy code trong đó, Python `-I`). Chọn đủ kiểu: đối xứng/trụ, ít họa tiết, đáy phẳng, nhiều chi tiết. Ghi nguồn + giấy phép (attribution) trong thư mục.
- Ngoài ra trên máy đã có STL + GLB texture cùng hiện vật: `3D\hv-2mat\*.stl` ↔ `hien vat test tool\*.glb` (246D61, 3D3, 2D2, 9351, 1823D).
- **Bench** (`tools/virtual_bench/` hoặc `core/synthetic_bench.py`): từ mesh có texture → N tư thế lật (xoay cứng đã biết, đặt trên "bàn") → camera vòng bàn xoay (2–3 độ cao, méo Brown giống Metashape, ~6000×4000 thu nhỏ) → render ảnh (Open3D offscreen — chạy được trên AMD iGPU máy này) + mask + `cameras.json` đúng định dạng `ms_align_and_rough.export_cameras_json` + tie points (lấy mẫu điểm có họa tiết + nhiễu). Kịch bản lỗi có kiểm soát: lệch pose tư thế (mm/độ), vài camera lệch, ánh sáng/phơi sáng khác giữa tư thế, vùng tì bàn, vật đối xứng.
- **Đo**: chạy `register_stl_to_tie_points` + các bước mới → so với đáp án (sai số xoay/dịch/tỉ lệ, M1–M3).
- Tùy chọn sau: DTU MVS SampleSet (6,3 GB, ảnh thật + scan ánh sáng cấu trúc) để kiểm P1a trên ảnh thật, xong thì xoá.

## 5. Không làm được khi thiếu máy trạm/data
Chạy Metashape thật (align, chiếu texture, xuất project Agisoft), golden trên ảnh thật, preset `*`, AI Supervisor thật.

## 6. Tiến độ 16/12 (đã làm trên phòng thử ảo)

| Phần | File | Trạng thái |
|---|---|---|
| Chiếu tia đúng mô hình Brown của Metashape (render, bóng, viền dưới px) | `core/raycast_camera.py` | xong |
| Phòng thử ảo (7 vật GSO, 3 tư thế × 30 camera, 1500×1000, méo Brown, đáp án T) | `core/synthetic_bench.py`, dữ liệu `..\_public_datasets\gso_bench\` | xong |
| P0: M1 lệch viền (px, dưới px), M2 lệch họa tiết giữa tư thế (mm), M3 ΔE | `core/multipose_consistency.py` | xong |
| P1a: tinh chỉnh pose theo viền mask (ICP silhouette 7 bậc, Huber, loại camera lệch) | `core/silhouette_refine.py` | xong |
| P3a: 1 gain + WB ±4%/tư thế, ảnh sửa → `photo_map` trong manifest texture | `core/pose_exposure.py`, `ms_multiface_texture.py` | xong (chưa chạy Metashape thật) |
| Nối pipeline (cờ `multiface.rigid_*`, mặc định P1a/P3a TẮT, báo cáo P0 BẬT) | `core/rigid_multipose.py`, `multiface_orchestrator.py` | xong |
| Đánh giá tự động | `python -m core.bench_eval <gso_bench> --cloudcompare E:\app\CloudCompare\CloudCompare.exe` | xong |
| Test | `tests/test_rigid_multipose.py` (13) | 209 passed |

Phát hiện khi làm:
- **IoU audit lệch thấp có hệ thống**: raster điểm chiếu nở ~1 px → vật nhỏ/mảnh trong khung có IoU ~0,66 dù pose đúng tuyệt đối → gắn cờ 30/30 camera. Nhánh từng tư thế của `rigid-multiface` **không có chốt 50%** → cả tư thế có thể bị loại khỏi texture. Đã thêm `cap_bulk_camera_disable` (orchestrator) + chốt tương tự trong `agisoft_export._bad_cameras`. Ngưỡng `rigid_joint_min_iou` 0,65 cũng bị ảnh hưởng (joint có thể bị từ chối oan) → nên chuyển sang M1 (px).
- Ước lượng phơi sáng từ màu trung bình mọi camera bị bóng đổ làm lệch (lật vật đổi hướng sáng) → dùng camera nhìn thẳng nhất trên điểm cả hai tư thế nhìn thẳng.
| P1b-lite: vật tròn xoay — khóa góc xoay quanh trục giữa các tư thế theo họa tiết ảnh | `core/axisym_photo.py`, cờ `multiface.rigid_axial_photo_lock` | xong (tắt mặc định) |

### Kết quả phòng thử ảo 16/12 (`gso_bench\_summary.md`, tie point có nhiễu 0,35 mm + cong vênh SfM 0,8 mm)

| Vật | ĐK hiện tại (mm TB/max) | + P1a mask sạch | + P1a mask nhiễu | M1 px | M2 mm | ΔE (P3a) |
|---|---|---|---|---|---|---|
| Ngựa (mảnh, chân nhỏ) | 1,04 / 1,22 | 0,003 | 0,033 | 1,98→0,09 | 1,52→0,31 | 14,8→7,0 |
| Xe gỗ ABC (nhiều họa tiết) | 1,07 / 1,18 | 0,002 | 0,040 | 1,96→0,11 | 1,63→0,91 | 8,3→7,0 |
| Tượng Android (tên GSO ghi nhầm Triceratops) | 1,03 / 1,15 | 0,001 | 0,019 | 4,68→0,11 | 1,71→1,14 | 17,0→11,9 |
| Ấm sứ trắng (ít họa tiết) | 1,05 / 1,17 | 0,003 | 0,058 | 1,85→0,10 | 1,47→0,52 | 16,1→13,5 |
| Chậu trơn / chậu đỏ / đĩa (tròn xoay) | 10–187 (xoay quanh trục) | không đổi | không đổi | 7,8→0,67 … | ~2,4 (trần tìm) | — |

- P1a: 4/4 vật bất đối xứng từ ~1 mm → ≤ 0,004 mm (mask sạch), ≤ 0,09 mm (mask nhiễu ±1 px + 2 camera mask khuyết); loại đúng 100% camera lệch cài sẵn (2/tư thế). ~50 s/tư thế (30 camera, 1500 px).
- Vật tròn xoay: sai số chỉ là góc quanh trục (hình học đúng, ICP/viền không thấy). Vật **trơn** → lệch góc không lộ trên texture, P1b đúng là tự bỏ. Vật **có hoa văn** (`zz_DecoratedPot`): P1b đưa tư thế 2 từ 7,9 → 0,36 mm; tư thế 3 (nằm nghiêng, ít vùng cùng nhìn thẳng) 133 → 5,8 mm — chưa đạt, cần ghép chuỗi qua tư thế trung gian / tối ưu chung.
- P3a: độ lệch phơi sáng (std log gain) giảm ở 5/7 vật (vd 0,124→0,034; 0,065→0,006); xấu đi ở chậu/đĩa tròn xoay vì màu so trên pose xoay sai → chỉ chạy P3a SAU P1a/P1b. Bóng đổ do lật vật làm lệch ước lượng (ánh sáng gắt) → đề xuất thẻ xám/mặt bàn làm chuẩn sáng.
- IoU audit: vật nhỏ/mảnh (ngựa) IoU ~0,66 với pose đúng → 30/30 camera bị gắn cờ (đã thêm chốt 50%).
