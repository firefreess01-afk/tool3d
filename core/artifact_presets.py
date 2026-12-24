"""Artifact categories ("Loại hiện vật") shown in the Panel.

Each category names the pipeline to run WITH an STL scan and WITHOUT one, plus config overrides
tuned for that kind of object. `status`:
  * "ready"   - the pipeline fits the category.
  * "interim" - runs on the closest pipeline today; a dedicated one is planned (`note` says what).
A category with `nostl_mode = None` cannot run without an STL yet (the Panel blocks the run).
"""

from __future__ import annotations

import copy
from typing import Any

# Shiny objects without a scan: photos tied by turntable dots, full-resolution depth, mesh from agreed points
_SHINY_GEOMETRY = {
    "photo_only_rigid_turntable_dots": True, "photo_only_rigid_volumetric_masks": False,
    "photo_only_rigid_depth_downscale": 1, "photo_only_rigid_consensus_mesh": True,
    "photo_only_rigid_cavity_smooth": 0.04, "photo_only_rigid_smooth_iterations": 6,
    "photo_only_rigid_max_faces": 1000000, "photo_only_rigid_max_uv_faces": 600000,
    "photo_only_rigid_upright": True, "photo_only_rigid_soft_reject": True,
}

PRESETS: list[dict[str, Any]] = [
    # ------------------------------------------------------------------ rigid
    {
        "id": "rigid-flip", "group": "Cứng", "label": "Cứng · lật không đổi phom",
        "examples": "hộp, bếp dầu, thùng đạn, nồi, ấm, lọ hoa",
        "stl_mode": "rigid-multiface", "nostl_mode": "photo-only-rigid", "erode_px": 8,
        "config": {}, "status": "ready",
        "note": "Mọi ảnh align chung 1 chunk.",
    },
    {
        "id": "small", "group": "Cứng", "label": "Nhỏ, lật mặt",
        "examples": "nhẫn, kéo, kim móc, cặp tóc, bật lửa, cặp ba lá",
        "stl_mode": "rigid-multiface", "nostl_mode": "photo-only-rigid", "erode_px": 3,
        "config": {"multiface": {"photo_only_rigid_depth_downscale": 1, "photo_only_rigid_mask_erode_px": 3,
                                 "photo_only_rigid_smooth_iterations": 1, "photo_only_rigid_fill_hole_mm": 8}},
        "status": "ready",
        "note": "Mask phải sát vật; depth chi tiết tối đa (chậm hơn).",
    },
    {
        "id": "thin-long", "group": "Cứng", "label": "Mỏng, dài",
        "examples": "kiếm, dao, thước, mũi giáo, đòn gánh",
        "stl_mode": "rigid-multiface", "nostl_mode": "photo-only-rigid", "erode_px": 4,
        "config": {"multiface": {"photo_only_rigid_depth_downscale": 1, "photo_only_rigid_mask_erode_px": 4,
                                 "photo_only_rigid_fill_hole_mm": 15}},
        "status": "interim",
        "note": "Không STL: cần ảnh chụp xiên thấy cả cạnh để 2 mặt nối được; ghép 2 mặt theo viền đang làm.",
    },
    {
        "id": "large", "group": "Cứng", "label": "Lớn, cứng",
        "examples": "gùi, thùng tôn, thúng lớn, vại",
        "stl_mode": "rigid-multiface", "nostl_mode": "photo-only-rigid", "erode_px": 8,
        "config": {"multiface": {"photo_only_rigid_depth_downscale": 4}},
        "status": "ready",
        "note": "Depth thô hơn để đủ bộ nhớ.",
    },
    {
        "id": "fine-detail", "group": "Cứng", "label": "Nhiều chi tiết nhỏ / đan",
        "examples": "thúng, nơm, giỏ đan, xọt cá, chổi",
        "stl_mode": "rigid-multiface", "nostl_mode": "photo-only-rigid", "erode_px": 2,
        "config": {"multiface": {"photo_only_rigid_depth_downscale": 1, "photo_only_rigid_mask_erode_px": 2,
                                 "photo_only_rigid_smooth_iterations": 0, "photo_only_rigid_fill_hole_mm": 0}},
        "status": "ready",
        "note": "Mask phải giữ khe hở giữa các nan; không vá lỗ.",
    },
    {
        "id": "plate-2side", "group": "Cứng", "label": "Tấm cứng mỏng 2 mặt",
        "examples": "lược kim loại / sừng, thẻ bài, huy hiệu phẳng, mề đay, lưỡi dao mỏng",
        "stl_mode": "thin-2sided", "nostl_mode": "photo-only-thin", "erode_px": 4,
        "sheet_thickness_mm": 1.3,
        # Comb 7330 KL.1448: 1.3 mm teeth / 1.5 mm gaps need a 2048 px outline, full-res 2-side match,
        # a 4 px outline clean (the paper default repaints 80 px of grey metal), both faces painted
        # straight from the sharpest photos (Metashape leaves teeth empty / picks far views), a metal
        # rim (perimeter streaks look like plastic) and a matte non-metallic web material (photo colours already carry the real sheen).
        "config": {"multiface": {"thin_sheet_thickness_mm": 1.3, "thin_match_mode": "silhouette",
                                 "thin_outline_mask": "template", "thin_rim_mode": "metal",
                                 "thin_rim_clean": {"edge_px": 4, "outer_px": 4, "max_sat": 0.0},
                                 "thin_ortho_size": 2048, "thin_grid_res": 1400, "thin_z_smooth_iters": 30,
                                 "thin_z_clamp_mm": 3.0, "thin_outline_refine": True, "thin_direct_fill": True,
                                 "thin_direct_fill_mode": "all", "thin_detail_normal": False},
                   "metashape": {"web_glb_up": "landscape", "web_glb_metallic": 0.0, "web_glb_roughness": 0.75,
                                 "web_glb_bake_normal": False}},
        "status": "interim",
        "note": "Thử nghiệm. Vật cứng phẳng, mỏng, 2 mặt khác nhau (lược, thẻ bài). Chụp đủ 2 mặt, mỗi mặt có vài ảnh "
                "thẳng từ trên xuống, nền tối tương phản. Ghép 2 mặt theo đường bao; giữ khe răng ~1 mm. "
                "Nhập chiều dài thật và độ dày (lược nhôm ~1,3 mm).",
    },
    {
        "id": "metal", "group": "Cứng", "label": "Kim loại sáng (nhôm, inox)",
        "examples": "ca, cốc nhôm, cà mèn, bi đông, hộp nhôm",
        "stl_mode": "rigid-multiface", "nostl_mode": "photo-only-rigid", "erode_px": 6,
        "config": {"multiface": _SHINY_GEOMETRY,
                   "metashape": {"web_glb_texture_size": 8192, "web_glb_normal_size": 4096, "web_glb_target_faces": 300000,
                                 "web_glb_metallic": 0.6, "web_glb_roughness": 0.5, "web_glb_metal_mask": True}},
        "status": "interim",
        "note": "Như Bóng / phản chiếu, thêm ánh kim loại cho chỗ sáng xám (quai quấn dây, sơn vẫn nhám). "
                "Lòng cốc thiếu số đo được nội suy theo độ dày vách. Chạy lâu hơn (độ sâu độ phân giải đầy đủ).",
    },
    {
        "id": "shiny", "group": "Cứng", "label": "Bóng / phản chiếu",
        "examples": "chai, chảo, gỗ sơn mài, gốm men",
        "stl_mode": "rigid-multiface", "nostl_mode": "photo-only-rigid", "erode_px": 6,
        "config": {"multiface": _SHINY_GEOMETRY,
                   "metashape": {"web_glb_texture_size": 8192, "web_glb_normal_size": 4096, "web_glb_target_faces": 300000}},
        "status": "interim",
        "note": "Nên dán chấm trắng lên bàn xoay: ảnh được ghép nhờ các chấm (chụp mọi vòng của tư thế 1 trong 1 lần đặt). "
                "Vật rỗng: chụp thêm một vòng nhìn thẳng vào lòng. Bước lọc vệt lóa khi tô màu đang làm.",
    },
    {
        "id": "transparent", "group": "Cứng", "label": "Trong suốt",
        "examples": "cốc thủy tinh, đèn dầu, xi lanh, gương",
        "stl_mode": "rigid-multiface", "nostl_mode": "photo-only-rigid", "erode_px": 4,
        "config": {}, "status": "interim",
        "note": "Có STL: chiếu màu lên STL. Không STL: ảnh khó dựng hình; dựng từ viền + vật liệu thủy tinh đang làm.",
    },
    {
        "id": "plain", "group": "Cứng", "label": "Trơn, ít họa tiết",
        "examples": "cốc trơn, bát trơn, ống tre trơn",
        "stl_mode": "rigid-multiface", "nostl_mode": "photo-only-rigid", "erode_px": 6,
        "config": {}, "status": "interim",
        "note": "Không STL: align có thể thiếu điểm; dựng từ viền / xoay profile đang làm. Nên đặt vật lên nền có họa tiết.",
    },
    # ------------------------------------------------------------------ garments
    {
        "id": "mannequin", "group": "Mặc manocanh", "label": "Áo / quần trên manocanh",
        "examples": "áo bà ba, áo dài, quần áo, áo len",
        "stl_mode": "rigid", "nostl_mode": "photo-only-rigid", "erode_px": 6,
        "config": {"multiface": {"photo_only_rigid_fill_hole_mm": 0, "photo_only_rigid_smooth_iterations": 2,
                                 "photo_only_rigid_mask_erode_px": 6, "photo_only_rigid_mannequin": True,
                                 "photo_only_rigid_max_faces": 1500000, "photo_only_rigid_max_uv_faces": 1500000},
                   "metashape": {"calibrate_colors": True, "web_glb_texture_size": 8192, "web_glb_normal_size": 4096,
                                 "web_glb_target_faces": 500000, "web_glb_roughness": 1.0, "web_glb_specular": 0.0}},
        "status": "ready",
        "note": "1 tư thế quanh manocanh. Mask giữ cả manocanh; trụ đỡ tự cắt. "
                "Kích thước = cạnh dài nhất sau khi cắt trụ (thường từ cổ manocanh đến đầu ngón tay).",
    },
    {
        "id": "mannequin-hard", "group": "Mặc manocanh", "label": "Áo đen / thiếu góc trên-dưới",
        "examples": "áo bà ba đen, áo dài, quần chụp thiếu góc",
        "stl_mode": "rigid", "nostl_mode": "photo-only-rigid", "erode_px": 6,
        "config": {"multiface": {"photo_only_rigid_fill_hole_mm": 0, "photo_only_rigid_smooth_iterations": 3,
                                 "photo_only_rigid_mask_erode_px": 6, "photo_only_rigid_depth_downscale": 1,
                                 "photo_only_rigid_mannequin": True},
                   "metashape": {"web_glb_roughness": 1.0, "web_glb_specular": 0.0}},
        "status": "interim",
        "note": "Áo đen ít điểm khớp: phơi sáng đủ, mask sạch. Dựng phần thiếu từ viền đang làm.",
    },
    # ------------------------------------------------------------------ soft / textile
    {
        "id": "soft-2side", "group": "Mềm / vải", "label": "2 mặt lật, đổi phom",
        "examples": "túi vải, ví, mũ, tất, gà tết",
        "stl_mode": "soft-deformable", "nostl_mode": "photo-only-soft", "erode_px": 8,
        "config": {"multiface": {"photo_only_merge": "chunks"}}, "status": "ready",
        "note": "Mỗi mặt align 1 chunk riêng rồi ghép khớp.",
    },
    {
        "id": "cloth-bag", "group": "Mềm / vải", "label": "Túi vải 2 phom (ghép đáy)",
        "examples": "túi vải đứng miệng mở, túi rằn ri, túi dây rút",
        "stl_mode": "soft-deformable", "nostl_mode": "photo-only-soft", "erode_px": 8,
        "size_label": "Bề ngang túi khi trải phẳng (mm) *",
        # 8K: woven pattern is the whole point of these bags; the small default GLB blurs it
        "config": {"multiface": {"photo_only_merge": "cloth-bag"},
                   "metashape": {"web_glb_target_faces": 500000, "web_glb_texture_size": 8192}},
        "status": "interim",
        "note": "Thử nghiệm. Kích thước = nửa chu vi thân: túi dẹt nhập bề ngang trải phẳng, túi có hông nhập bề ngang + bề dày "
                "hông. Mặt trên = túi đứng, miệng mở, thấy mặt bàn; mặt dưới = lật úp thấy đáy. Thân lấy từ mặt trên, "
                "đáy từ mặt dưới, nối theo hoạ tiết vải. Cần mask cả 2 mặt. Đồ lót trong túi bị bỏ khỏi model.",
    },
    {
        "id": "bag-strap", "group": "Mềm / vải", "label": "Túi xách có dây",
        "examples": "túi xách, ba lô, giỏ xách",
        "stl_mode": "soft-deformable", "nostl_mode": "photo-only-soft", "erode_px": 8,
        "config": {"multiface": {"photo_only_size_ref": "body"}}, "status": "ready",
        "note": "Mặt trên có dây, mặt dưới là đáy. Kích thước = thân túi, không tính dây.",
    },
    {
        "id": "pillow", "group": "Mềm / vải", "label": "Gối, mặt gối, áo nhồi bông",
        "examples": "vỏ gối, mặt gối, gối thêu, gối ôm",
        "stl_mode": "soft-deformable", "nostl_mode": "photo-only-soft", "erode_px": 8,
        "config": {"multiface": {"photo_only_merge": "chunks"}}, "status": "interim",
        "note": "Ảnh ít chồng lấn, đáy bị viền che: phần không thấy được tô màu vải lân cận; giả định đối xứng đang làm.",
    },
    {
        "id": "cloth-1side", "group": "Mềm / vải", "label": "Khăn, vải thêu chụp 1 mặt",
        "examples": "bức thêu, khăn tay, khăn rằn, tấm móc",
        "stl_mode": "thin-2sided", "nostl_mode": None, "erode_px": 4,
        "config": {}, "status": "interim",
        "note": "Có STL: chạy được. Không STL, 1 mặt: chế độ mặt phẳng đang làm.",
    },
    {
        "id": "paper-2side", "group": "Mềm / vải", "label": "Giấy mỏng 2 mặt",
        "examples": "thiệp chúc Tết, bưu thiếp, thư, bìa giấy, ảnh, tem, tiền giấy",
        "stl_mode": "thin-2sided", "nostl_mode": "photo-only-thin", "erode_px": 4,
        "sheet_thickness_mm": 0.3,
        "config": {"multiface": {"thin_sheet_thickness_mm": 0.3, "thin_match_mode": "silhouette",
                                 "thin_outline_mask": "template", "thin_rim_mode": "perimeter"}},
        "status": "ready",
        "note": "Chụp đủ 2 mặt, mỗi mặt có vài ảnh thẳng từ trên xuống. 2 mặt ghép theo đường bao (in khác nhau); "
                "cạnh tô màu lõi giấy. Độ dày: giấy in 0,1 · thiệp 0,3 · bìa 0,5–1 mm.",
    },
    {
        # id kept for old batch configs / ui_run_config.yaml (9170d-2103 etc. were built as flat-2side)
        "id": "flat-2side", "group": "Mềm / vải", "label": "Bức thêu 2 mặt",
        "examples": "bức thêu, tranh thêu 2 mặt, khăn thêu, khăn tay",
        "stl_mode": "thin-2sided", "nostl_mode": "photo-only-thin", "erode_px": 4,
        "sheet_thickness_mm": 0.5,
        # 0.5 mm: real cloth is 0.3-0.6 mm (2 mm read as a plastic plate, 43-D.21). Light Z
        # smoothing keeps the cloth folds; weave/stitch relief goes into the detail normal map.
        "config": {"multiface": {"thin_sheet_thickness_mm": 0.5, "thin_z_smooth_iters": 4}},
        "status": "ready",
        "note": "Chụp đủ 2 mặt. Ghép 2 mặt theo hình thêu xuyên vải + đường bao. Độ dày mặc định 0,5 mm "
                "(vải thật 0,3–0,6), giữ nếp vải; vân dệt + chỉ thêu nổi lấy từ lưới Metashape vào normal map. "
                "Chụp thêm ảnh cận thẳng từ trên xuống cho mặt nào cần nét hơn.",
    },
    {
        "id": "fan", "group": "Mềm / vải", "label": "Quạt xếp nếp 2 mặt",
        "examples": "quạt vải, quạt giấy, quạt thêu xòe",
        "stl_mode": "thin-2sided", "nostl_mode": "photo-only-thin", "erode_px": 4,
        "sheet_thickness_mm": 0.8,
        # Real pleats are +/-10-15 mm (829-M674): the 3.5 mm cloth clamp flattened them.
        "config": {"multiface": {"thin_sheet_thickness_mm": 0.8, "thin_z_smooth_iters": 8, "thin_z_clamp_mm": 25,
                                 "thin_keep_holes_mm2": 40, "thin_grid_res": 600, "thin_rim_mode": "bleed"},
                   "metashape": {"web_glb_up": "landscape"}},
        "status": "interim",
        "note": "Thử nghiệm. Quạt xòe, chụp đủ 2 mặt, giữ nguyên độ xòe khi lật; mỗi mặt có vài ảnh thẳng từ trên xuống. "
                "Giữ nếp gấp và khe hở giữa các nan. Ghép 2 mặt theo hình thêu/in xuyên vải + đường bao.",
    },
    {
        "id": "embroidery-cutout", "group": "Mềm / vải", "label": "Hoa thêu cắt rời",
        "examples": "hoa thêu, miếng thêu đính, phù hiệu thêu",
        "stl_mode": "thin-2sided", "nostl_mode": "photo-only-thin", "erode_px": 4,
        "sheet_thickness_mm": 0.8,
        "config": {"multiface": {"thin_sheet_thickness_mm": 0.8, "thin_edge_round_mm": 2.0,
                                 "thin_edge_ratio": 0.2, "thin_rim_mode": "perimeter"}},
        "status": "ready",
        "note": "Chụp đủ 2 mặt. Mép bo mềm, mỏng dần ra viền (0,2 lần thân), cạnh tô màu chỉ sát viền "
                "(như 1266-D71). Độ dày thân 0,5–1 mm.",
    },
    {
        "id": "large-soft", "group": "Mềm / vải", "label": "Lớn, mềm",
        "examples": "võng, chăn, rèm",
        "stl_mode": "soft-deformable", "nostl_mode": "photo-only-soft", "erode_px": 8,
        "config": {"multiface": {"photo_only_depth_downscale": 4}}, "status": "interim",
        "note": "Không STL cần 2 tư thế; dựng 1 tư thế treo đang làm.",
    },
]

_BY_ID = {p["id"]: p for p in PRESETS}
PRESET_IDS = [p["id"] for p in PRESETS]


def get_preset(preset_id: str | None) -> dict[str, Any] | None:
    return _BY_ID.get(str(preset_id or "").strip())


def resolve_preset_mode(preset_id: str, has_stl: bool) -> str:
    """Pipeline mode for a category; ValueError (user-facing) when it cannot run without STL yet."""
    p = get_preset(preset_id)
    if p is None:
        raise ValueError(f"Loại hiện vật không hợp lệ: {preset_id}")
    if has_stl:
        return str(p["stl_mode"])
    if not p.get("nostl_mode"):
        raise ValueError(f"'{p['label']}' chưa chạy được khi không có STL. {p.get('note', '')}".strip())
    return str(p["nostl_mode"])


def deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_preset_config(cfg: dict[str, Any], preset_id: str | None) -> dict[str, Any]:
    """Config with the category's overrides merged in (unknown / empty id: unchanged)."""
    p = get_preset(preset_id)
    return deep_merge(cfg, p["config"]) if p else cfg


def public_presets() -> list[dict[str, Any]]:
    """What the Panel needs to show and pre-fill."""
    keys = ("id", "group", "label", "examples", "stl_mode", "nostl_mode", "erode_px", "sheet_thickness_mm", "size_label", "status", "note")
    return [{k: p.get(k) for k in keys} for p in PRESETS]
