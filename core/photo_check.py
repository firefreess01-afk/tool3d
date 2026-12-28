"""So model da dung voi chinh anh chup: dung hinh OBJ cuoi tu vi tri may anh cua anh that roi do.

Bat duoc loi ma do trung vien (silhouette IoU) khong thay: texture lech xoay tren vat tron, texture mo.
  - iou:     bong vat render / mask
  - shift:   lech hoa tiet tung o, px tren 1000 px be ngang anh
  - ncc:     do giong hoa tiet tung o (1 = trung khit)
  - sharp:   chi tiet nho cua render / anh that (1 = net nhu anh, <0.5 = mo)
  - tint:    nga mau: lech lon nhat giua cac kenh R, G, B sau khi bu sang chung (0.10 = 10% do sang)
  - shade:   do loang sang toi con lai sau khi bu sang chung (do lech chuan cua log ti so)
Chay duoc voi moi loai con giu work/<tu the>/cameras.json + T_ms_to_stl.npy.
    python -m core.photo_check <output_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from core.silhouette_qa import compute_mask_iou, decompose_rigid_camera_in_stl, load_binary_mask, select_spread_cameras

VIEWS_PER_POSE = 6
WIDTH = 1500
TILE = 100


def pose_dirs(work: Path) -> list[Path]:
    dirs = sorted(p.parent for p in work.glob("pose_*/cameras.json"))
    single = [d for d in dirs if d.name != "pose_joint"]
    return single or dirs  # both there: the joint try failed and the build used the single poses


def relocate(path: Any, near: Path) -> Path | None:
    """File o dung cho cu, hoac cung duoi duong dan nhung nam duoi mot thu muc cha cua output (ca cay da bi doi cho)."""
    p = Path(str(path or ""))
    if p.is_file():
        return p
    for base in list(near.resolve().parents)[:4]:
        for i in range(1, len(p.parts) - 1):
            c = base.joinpath(*p.parts[i:])
            if c.is_file():
                return c
    return None


def _transforms(pose: Path) -> list[np.ndarray]:
    out = [np.load(p).reshape(4, 4) for p in (pose / "T_ms_to_stl.npy", pose.parent / "T_ms_to_stl.npy") if p.is_file()]
    if (pose / "T_total.npy").is_file():  # chieu nguoc: STL -> Metashape
        out.append(np.linalg.inv(np.load(pose / "T_total.npy").reshape(4, 4)))
    return out


def _tiles(real: np.ndarray, rend: np.ndarray, ok: np.ndarray, tile: int = TILE) -> list[tuple[float, float, float]]:
    """(lech px, ncc sau khi can lech, ti le chi tiet) cho tung o nam tron trong vat va co hoa tiet."""
    hp = lambda a: a - ndimage.gaussian_filter(a, 6)
    a, b = hp(real), hp(rend)
    fine = lambda x: x - ndimage.gaussian_filter(x, 1.2)
    fa, fb = fine(real), fine(rend)
    win = np.outer(np.hanning(tile), np.hanning(tile))
    out = []
    for y in range(0, real.shape[0] - tile, tile // 2):
        for x in range(0, real.shape[1] - tile, tile // 2):
            s = np.s_[y:y + tile, x:x + tile]
            if ok[s].mean() < 0.995:
                continue
            p, q = a[s] * win, b[s] * win
            if p.std() < 2.5:  # vai tron, khong co hoa tiet de so
                continue
            c = np.fft.ifft2(np.fft.fft2(p) * np.conj(np.fft.fft2(q))).real / (np.linalg.norm(p) * np.linalg.norm(q) + 1e-9)
            i = np.unravel_index(int(np.argmax(c)), c.shape)
            dy, dx = [(k - tile if k > tile // 2 else k) for k in i]
            out.append((float(np.hypot(dy, dx)), float(c[i]), float(fb[s].std() / (fa[s].std() + 1e-6))))
    return out


class _Caster:
    """Dung hinh bang do tia tren CPU: ket qua giong het nhau moi lan (OffscreenRenderer cua Open3D tra khung hinh cu
    that thuong) va khong tranh GPU voi Metashape."""

    def __init__(self, obj: Path) -> None:
        import open3d as o3d

        self.o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.parts: dict[int, tuple[np.ndarray, list[np.ndarray]]] = {}
        model = o3d.io.read_triangle_model(str(obj))
        for mi in model.meshes:
            gid = int(self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mi.mesh)))
            img = model.materials[mi.material_idx].albedo_img if mi.material_idx < len(model.materials) else None
            tex = np.asarray(img)[..., :3] if img is not None and np.asarray(img).size else np.full((4, 4, 3), 200, np.uint8)
            pyr = [tex]  # anh texture thu nho dan, de lay mau dung co nhu anh chup
            while min(pyr[-1].shape[:2]) > 64:
                a = pyr[-1][: pyr[-1].shape[0] // 2 * 2, : pyr[-1].shape[1] // 2 * 2].astype(np.uint16)
                pyr.append(((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2] + 2) // 4).astype(np.uint8))
            self.parts[gid] = (np.asarray(mi.mesh.triangle_uvs, dtype=np.float32).reshape(-1, 3, 2), pyr)

    def view(self, K: np.ndarray, ext: np.ndarray, w: int, h: int, color: bool) -> tuple[np.ndarray, np.ndarray | None]:
        T = self.o3d.core.Tensor
        rays = self.scene.create_rays_pinhole(T(K), T(ext), w, h)
        hit = self.scene.cast_rays(rays)
        gid, vis = hit["geometry_ids"].numpy(), np.isfinite(hit["t_hit"].numpy())
        if not color:
            return vis, None
        img = np.full((h, w, 3), 255.0, np.float32)
        tri, bary = hit["primitive_ids"].numpy(), hit["primitive_uvs"].numpy()
        for g, (uvs, pyr) in self.parts.items():
            m = vis & (gid == g)
            if not m.any() or not len(uvs):
                continue
            b, c = bary[m], uvs[tri[m]]
            uv = np.full((h, w, 2), np.nan, np.float32)
            uv[m] = c[:, 0] * (1 - b[:, :1] - b[:, 1:]) + c[:, 1] * b[:, :1] + c[:, 2] * b[:, 1:]
            H, W = pyr[0].shape[:2]
            step = np.hypot(np.diff(uv[..., 0], axis=1) * W, np.diff(uv[..., 1], axis=1) * H)
            step = step[np.isfinite(step)]
            lv = int(np.clip(round(np.log2(max(1.0, float(np.median(step)) if len(step) else 1.0))), 0, len(pyr) - 1))
            t = pyr[lv]
            x, y = uv[m][:, 0] % 1.0 * t.shape[1] - 0.5, (1.0 - uv[m][:, 1] % 1.0) * t.shape[0] - 0.5
            img[m] = np.stack([ndimage.map_coordinates(t[..., k], [y, x], order=1, mode="nearest", output=np.float32) for k in range(3)], 1)
        return vis, img


def check_photos(out_dir: Path, views: int = VIEWS_PER_POSE, width: int = WIDTH, save_png: Path | None = None,
                 keep: list | None = None) -> dict[str, Any]:
    from core.metrics import _master_files

    out_dir = Path(out_dir)
    obj, poses = _master_files(out_dir)["master_obj"], pose_dirs(out_dir / "work")
    if obj is None or not poses:
        return {"ok": False, "reason": "không có OBJ hoặc vị trí máy ảnh trong work/"}
    caster = _Caster(obj)
    result: dict[str, Any] = {"ok": True, "poses": {}}
    sheet: list[np.ndarray] = []
    for pose in poses:
        data = json.loads((pose / "cameras.json").read_text(encoding="utf-8"))
        rows, tiles = [], []
        T = None
        for cam in data["cameras"]:
            cam["photo_path"], cam["mask_path"] = (str(relocate(cam.get(k), out_dir) or "") for k in ("photo_path", "mask_path"))
        data["cameras"] = [c for c in data["cameras"] if c["photo_path"] and c["mask_path"]]
        for cam in select_spread_cameras(data, max_views=views):
            sen = data["sensors"].get(str(cam["sensor_key"]))
            photo, mask = Path(cam["photo_path"]), Path(cam["mask_path"])
            if sen is None:
                continue
            w = width
            h = int(round(w * float(sen["height"]) / float(sen["width"])))
            k = w / float(sen["width"])
            K = np.array([[float(sen["f"]) * k, 0, (0.5 * sen["width"] + float(sen.get("cx", 0))) * k],
                          [0, float(sen["f"]) * k, (0.5 * sen["height"] + float(sen.get("cy", 0))) * k], [0, 0, 1]])
            gt = load_binary_mask(mask, w, h)

            def shot(Tm: np.ndarray, color: bool):
                R, c = decompose_rigid_camera_in_stl(np.asarray(cam["transform_c2w"], float).reshape(4, 4), Tm)
                ext = np.eye(4)
                ext[:3, :3], ext[:3, 3] = R.T, -R.T @ c
                return caster.view(K, ext, w, h, color)

            if T is None:  # file nao dat model dung vao anh thi dung file do
                cand = _transforms(pose)
                if not cand:
                    break
                T = max(cand, key=lambda t: compute_mask_iou(shot(t, False)[0], gt))
            vis, img = shot(T, True)
            with Image.open(photo) as im:
                im.draft("RGB", (w, h))
                real = np.asarray(im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32)
            ok = ndimage.binary_erosion(vis & gt, iterations=6)
            row: dict[str, Any] = {"photo": photo.name, "iou": round(compute_mask_iou(vis, gt), 4)}
            if ok.sum() > 5000:
                gr, gm = real.mean(2), img.astype(np.float32).mean(2)
                gain = np.median(gr[ok]) / max(1.0, float(np.median(gm[ok])))
                gm = gm * gain
                # chia cho do sang chung, khong chia tung kenh: do vang co kenh B gan 0, lech vai don vi da thanh 30%
                # so tung diem anh roi moi lay trung vi: vat hai mau (ao + manocanh) thi trung vi ca vat nhay giua hai mau
                diff = np.median(img[ok].astype(np.float32) * gain - real[ok], axis=0)
                ch = diff / max(8.0, float(np.median(real[ok], axis=0).mean()))
                row["tint"] = round(float(ch.max() - ch.min()), 3)
                t = _tiles(gr, gm, ok)
                tiles += t
                sg = 0.02 * w
                wt = ndimage.gaussian_filter(ok.astype(np.float32), sg)
                low = lambda a: ndimage.gaussian_filter(np.log(a + 8.0) * ok, sg) / np.maximum(wt, 1e-3)
                row["shade"] = round(float((low(gr) - low(gm))[ok].std()), 4)
                if t:
                    row.update(shift=round(1000 / w * float(np.median([x[0] for x in t])), 2), ncc=round(float(np.median([x[1] for x in t])), 3),
                               sharp=round(float(np.median([x[2] for x in t])), 3))
                if keep is not None:
                    keep.append((pose.name, photo.name, real, np.clip(img * gain, 0, 255), ok))
                if save_png and len(sheet) < 6 and len(rows) < 3:
                    sheet.append(np.hstack([np.where(gt[..., None], real, 255), np.where(vis[..., None], np.clip(img * gain, 0, 255), 255)]).astype(np.uint8)[::2, ::2])
            rows.append(row)
        if not rows:
            continue
        med = lambda key: (round(float(np.median([r[key] for r in rows if key in r])), 4) if any(key in r for r in rows) else None)
        ta = np.array(tiles) if tiles else np.zeros((0, 3))
        result["poses"][pose.name] = {
            "views": len(rows), "iou": med("iou"), "shade": med("shade"), "tint": med("tint"), "tiles": len(ta),
            **({"shift": round(1000 / width * float(np.median(ta[:, 0])), 2), "far": round(float((ta[:, 0] * 1000 / width > 8).mean()), 3),
                "ncc": round(float(np.median(ta[:, 1])), 3), "sharp": round(float(np.median(ta[:, 2])), 3)} if len(ta) >= 10 else {}),
            "photos": rows}
    if save_png and sheet:
        w0 = min(s.shape[1] for s in sheet)
        Image.fromarray(np.vstack([s[:, :w0] for s in sheet])).save(save_png)
    if not result["poses"]:
        return {"ok": False, "reason": "không tìm thấy ảnh gốc, mask hoặc phép đặt model"}
    return result


if __name__ == "__main__":
    print(json.dumps(check_photos(Path(sys.argv[1]), save_png=Path(sys.argv[2]) if len(sys.argv) > 2 else None), ensure_ascii=False))
