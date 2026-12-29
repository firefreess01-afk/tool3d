# BẢN CHỐT — sửa tiếp từ các output này

Cập nhật: 2026-12-28. Hiện vật không có trong bảng chỉ có một output, chính là bản đang dùng.
Tab Sao lưu đọc bảng này để chọn bản (giữ đúng dạng cột 1 có mã hiện vật, cột 2 `rN_ngày`).
Hiện vật có cả bản dựng khối từ scan và bản từ ảnh thuần: giữ bản tốt nhất của mỗi loại, mỗi bản một dòng, dòng đầu là bản chính.
Sửa tiếp thì làm trong bản chốt (hoặc bản mới chép từ nó); ra bản mới tốt hơn thì sửa bảng này.

| Hiện vật | Bản chốt | Trạng thái | Sửa bằng |
|---|---|---|---|
| Dao 6700-kl859 | `r5_20261226` | người dùng đã chốt | Metashape, Blender, script `work/cach_dung_r5/` |
| Giỏ mây 181m-32 | `r4_20261227` | người dùng đã chốt (2026-12-28); r3 + mặt ngoài phía đáy của r2 | Metashape (texture 2 trang, xem dưới), script `work/cach_dung_r4/` |
| Khăn 9172D-2105 (đôi chim) | `r2_20261228` | người dùng đã chốt (2026-12-28) | Metashape, Blender |
| Khăn 12895D-2576 (hoa sen) | `r2_20261225` | chờ duyệt | Metashape, Blender |
| Khăn 8211D-1923(1) | `r2_20261225` | chờ duyệt | Metashape, Blender |
| Khăn 8211D-1923(2) | `r2_20261225` | chờ duyệt | Metashape, Blender |
| Gùi 1108-M.953 (khối từ scan) | `r5_20261222` | người dùng đã chốt (2026-12-27), bản chính | Metashape (texture 2 trang, xem dưới) |
| Gùi 1108-M.953 (khối từ ảnh thuần) | `p1_20261222` | người dùng chọn giữ (2026-12-27); đáy thủng, quai có mảng đen, nhưng quai đúng vị trí hơn r5 | Metashape (texture 2 trang, xem dưới) |
| Ca nhôm 7075_KL.1234 | `r4_20261224` | tốt nhất, kích thước tạm | Metashape, Blender |
| Áo len 1582-D387 | `r4_20261222` | tốt nhất, kích thước tạm | Metashape, Blender |
| Lược 7330_KL.1448 | `r6_20261222` | bản chốt | Blender |
| Khăn 43-D.21 | `r3_20261219` | tốt nhất | Blender |
| Quạt 829-M674 | `r2_20261219` | tốt nhất | Blender, script `lan_quat_script/` |

## Trong mỗi bản có gì để sửa
- `<ID>.psx` + `jpg/`: project Metashape (camera, mask, khối và texture cuối). Vật chỉ có ảnh loại mỏng (lược, 43-D.21, quạt) không có; ảnh và mask nằm ở `input/`.
- `<ID>_polish.blend`: tô sửa texture trong Blender, lưu ảnh tô, rồi chạy `<ID>_reexport_after_polish.bat` để ra lại PNG, GLB, view OBJ. Kiểu nhìn của GLB giữ như bản đang có.
- `work/nguon/`: dữ liệu bản cũ mà bản chốt còn cần (dao, quạt, gùi, giỏ).

## Lưu ý
- Vật có texture 2 trang (`*_textured.png` và `*_textured1.png`: giỏ 181m-32, gùi 1108-M.953, 8393N-101): file `.blend` đang có chỉ gán trang đầu. Muốn tô bằng Blender: tạo lại file trước bằng `python -m core.blender_polish build <output> --overwrite` (ghi đè `.blend` cũ), hoặc sửa bằng Metashape.
- `jpg/` và một phần `input/`, `work/nguon/` là liên kết cứng tới ảnh gốc: không tốn chỗ, xóa bản cũ không mất ảnh, nhưng **sửa đè lên ảnh là sửa luôn ảnh gốc**.
