"""Acceptance checks of the merged bag: reopen the OBJ, then compare it with the original photos."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

from core.cloth_bag.common import mtl_maps, pixel_rays, ray_scene, read_obj

Image.MAX_IMAGE_PIXELS = None


def _mask_path(folder, stem):
    for name in (f"{stem}_mask", f"{stem}-mask", stem):
        for ext in (".png", ".jpg", ".jpeg", ".tif"):
            p = Path(folder) / (name + ext)
            if p.is_file():
                return p
    return None


def _spread(dirs, n):
    """Indices of n well-spread view directions, starting with the most overhead one."""
    pick = [int(np.argmax(dirs[:, 2]))]
    while len(pick) < min(n, len(dirs)):
        pick.append(int(np.argmin((dirs @ dirs[pick].T).max(1))))
    return pick


def check_against_photos(work, obj_path, masks_dir, sheet_path, n_iou=32, n_show=6, width=750):
    """Silhouette IoU with the pose-1 masks and a photo | model sheet. Returns the metrics + reopened mesh stats."""
    V, T, F, FT, M = read_obj(obj_path)
    maps = mtl_maps(Path(obj_path).with_suffix(".mtl"))
    tex = {}
    for k, p in maps.items():
        im = Image.open(p).convert("RGB")
        tex[k] = np.asarray(im.reduce(max(im.width // 2048, 1)))  # sheet pixels are far coarser than 8K texels
    J = json.loads((work / "cams.json").read_text(encoding="utf-8"))["pose_1"]
    X = np.load(work / "frame_to_mm.npy") @ np.array(J["T"])
    scene = ray_scene(V, F)
    names = list(J["cams"])
    poses = np.array([X @ np.array(J["cams"][n]["T"]) for n in names])
    d = poses[:, :3, 3] - V.mean(0)
    sel = _spread(d / np.linalg.norm(d, axis=1, keepdims=True), n_iou)
    ious, rows = {}, []
    for n, i in enumerate(sel):
        cam = J["cams"][names[i]]
        h = round(width * cam["h"] / cam["w"])
        g = np.stack(np.meshgrid((np.arange(width) + 0.5) * cam["w"] / width, (np.arange(h) + 0.5) * cam["h"] / h), -1).reshape(-1, 2)
        D = pixel_rays(cam, g) @ poses[i][:3, :3].T
        hit = scene.cast_rays(o3d.core.Tensor(np.c_[np.repeat(poses[i][:3, 3][None], len(D), 0), D].astype(np.float32)))
        f = hit["primitive_ids"].numpy()
        on = np.isfinite(hit["t_hit"].numpy())
        stem = Path(cam["photo"]).stem
        mp = _mask_path(masks_dir, stem)
        if mp is not None:
            m = np.asarray(Image.open(mp).convert("L").resize((width, h), Image.BILINEAR)) > 127
            # close-ups cut by the frame say nothing about the outline
            if max(m[0].mean(), m[-1].mean(), m[:, 0].mean(), m[:, -1].mean()) < 0.02:
                m = m.ravel()
                ious[stem] = float((m & on).sum() / max((m | on).sum(), 1))
        if n < n_show and Path(cam["photo"]).is_file():
            uv = hit["primitive_uvs"].numpy()[on]
            fi = f[on].astype(np.int64)
            t = (T[FT[fi]] * np.c_[1 - uv.sum(1), uv][..., None]).sum(1)
            img, col = np.full((h * width, 3), 200, np.uint8), np.zeros((len(fi), 3), np.uint8)
            for k, im in tex.items():
                q, H = M[fi] == k, im.shape[0]
                col[q] = im[np.clip(((1 - t[q, 1]) * H).astype(int), 0, H - 1), np.clip((t[q, 0] * H).astype(int), 0, H - 1)]
            img[on] = col
            with Image.open(cam["photo"]) as ph:
                ph.draft("RGB", (width, h))
                pair = Image.new("RGB", (2 * width, h))
                pair.paste(ph.convert("RGB").resize((width, h)), (0, 0))
            pair.paste(Image.fromarray(img.reshape(h, width, 3)), (width, 0))
            ImageDraw.Draw(pair).text((8, 8), stem, fill=(255, 60, 60))
            rows.append(pair)
    if rows:
        S = Image.new("RGB", (4 * width, -(-len(rows) // 2) * max(r.height for r in rows)))
        for n, r in enumerate(rows):
            S.paste(r, (n % 2 * 2 * width, n // 2 * r.height))
        S.save(sheet_path)
    v = np.array(list(ious.values()) or [np.nan])
    return {"median_iou": round(float(np.median(v)), 4), "min_iou": round(float(v.min()), 4), "evaluated_cameras": len(ious),
            "per_camera": {k: round(x, 4) for k, x in ious.items()}, "reopened_faces": len(F),
            "reopened_bbox_min": V.min(0).tolist(), "reopened_bbox_max": V.max(0).tolist()}


def quality_warnings(m):
    """Plain-language list of what a person should look at (empty = all checks passed)."""
    w = []
    for pid, a in m["align"].items():
        if a["aligned"] < 0.85 * a["photos"]:
            w.append(f"{pid}: chỉ căn được {a['aligned']}/{a['photos']} ảnh.")
    if m["match"]["inliers"] < 200:
        w.append(f"Hai tư thế chỉ có {m['match']['inliers']} điểm chung: xem kỹ hướng và vị trí miếng đáy.")
    if m["flow"]["wall_correlation"] < 0.25:
        w.append("Vải ít hoạ tiết: vị trí đáy dựa vào ít mốc (vết bẩn, miếng vá, đường may), xem đường ghép quanh đáy.")
    if m["seam"]["seam_reliable"] < 0.3:
        w.append(f"Đường ghép đáy chỉ khớp chắc theo thớ vải ở {m['seam']['seam_reliable']:.0%} chu vi, phần còn lại là ước lượng.")
    p1, p50, p99 = m["base"]["base_stretch_p1_p50_p99"]
    if not 0.93 < p50 < 1.07 or p99 > 2.5:
        w.append(f"Vải đáy bị co giãn (giữa {p50}, tối đa {p99}): xem nếp vải quanh mép đáy.")
    if m["merge"]["nonmanifold_edges"]:
        w.append(f"Lưới có {m['merge']['nonmanifold_edges']} cạnh lỗi.")
    iou = m["silhouette"]
    if not iou["evaluated_cameras"]:
        w.append("Không so được dáng với mask (không đọc được mask).")
    elif iou["median_iou"] < 0.94 or iou["min_iou"] < 0.82:
        w.append(f"Dáng lệch so với ảnh gốc (IoU giữa {iou['median_iou']:.2f}, thấp nhất {iou['min_iou']:.2f}).")
    if m["merge"]["inner_photo_share"] < 0.5:
        w.append(f"Lòng túi: chỉ {m['merge']['inner_photo_share']:.0%} màu lấy từ ảnh chụp, còn lại lấy từ mặt ngoài của cùng mảng vải.")
    return w
