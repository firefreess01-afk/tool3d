"""Paint thin-sheet face texels that Metashape left empty, straight from the overhead photos.

Metashape `buildTexture` on the analytical thin-sheet master sometimes leaves whole narrow parts
unpainted (comb 7330 KL.1448: every tooth of one side black, the tooth tips of the other) although
they project inside the photo masks. Here each such texel gets its 3D point on the master, is
projected into the sharpest near-overhead cameras of its own side (exact Brown model, like
`ortho_stitch_matcher.render_topdown_ortho_from_photos`). Only empty texels (rgb sum <= 6) change,
unless `only_empty=False` (multiface.thin_direct_fill_mode = "all"): then every texel of the side
is repainted from the photos, replacing Metashape's mosaic, which often picks far, low-resolution
views (comb r5: engraving detail 43 vs 59 from the best single photo).

Colours are not averaged over cameras: views registered 1-3 px apart blur the texture when mixed
(comb r5: averaged tooth texels lost ~80% of their Laplacian detail). Each texel takes the
best-ranked camera that sees it inside its mask; worse-ranked cameras only fill what the better
ones miss, with a hand-over feathered near the frame border (`feather_px`).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from core.uv_blender import parse_obj_uv_geometry

Image.MAX_IMAGE_PIXELS = None


def project_brown(P_cam: np.ndarray, s: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Camera-frame points -> pixel (u, v) with Metashape's frame model; `ok` = in front."""
    z = P_cam[:, 2]
    ok = z > 1e-6
    zs = np.where(ok, z, 1.0)
    x, y = P_cam[:, 0] / zs, P_cam[:, 1] / zs
    r2 = x * x + y * y
    rad = 1.0 + s.get("k1", 0.0) * r2 + s.get("k2", 0.0) * r2 ** 2 + s.get("k3", 0.0) * r2 ** 3
    p1, p2 = s.get("p1", 0.0), s.get("p2", 0.0)
    xd = x * rad + p1 * (r2 + 2 * x * x) + 2 * p2 * x * y
    yd = y * rad + p1 * x * y + p2 * (r2 + 2 * y * y)
    u = s["width"] * 0.5 + s.get("cx", 0.0) + s["f"] * xd + s.get("b1", 0.0) * xd + s.get("b2", 0.0) * yd
    v = s["height"] * 0.5 + s.get("cy", 0.0) + s["f"] * yd
    return u, v, ok


def _texels_of_faces(uv_tris: np.ndarray, size: int, chunk: int = 20000):
    """Yield (face_idx, px, py, barycentric (n, 3)) for texel centres inside each UV triangle."""
    for s0 in range(0, len(uv_tris), chunk):
        t = uv_tris[s0:s0 + chunk]
        px = t[:, :, 0] * size - 0.5
        py = (1.0 - t[:, :, 1]) * size - 0.5
        x0 = np.floor(px.min(1)).astype(int)
        y0 = np.floor(py.min(1)).astype(int)
        bw = int(np.ceil(px.max(1) - x0).max()) + 2
        bh = int(np.ceil(py.max(1) - y0).max()) + 2
        gx, gy = np.meshgrid(np.arange(bw), np.arange(bh))
        gx, gy = gx.ravel(), gy.ravel()
        X = x0[:, None] + gx[None, :]
        Y = y0[:, None] + gy[None, :]
        ax, ay = px[:, 0:1], py[:, 0:1]
        bx, by = px[:, 1:2], py[:, 1:2]
        cx, cy = px[:, 2:3], py[:, 2:3]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        l0 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / den
        l1 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / den
        l2 = 1.0 - l0 - l1
        inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6) & (X >= 0) & (Y >= 0) & (X < size) & (Y < size)
        fi, k = np.nonzero(inside)
        yield s0 + fi, X[fi, k], Y[fi, k], np.c_[l0[fi, k], l1[fi, k], l2[fi, k]]


def fill_empty_face_texels(
    tex_path: Path,
    master_uv_obj: Path,
    side_sign: float,
    cameras_json: Path,
    masks_dir: Path | None,
    T_pose_to_master: np.ndarray,
    out_path: Path | None = None,
    n_cams: int = 4,
    min_cos: float = 0.9,
    mask_erode_px: int = 2,
    logger: logging.Logger | None = None,
    only_empty: bool = True,
    feather_px: float = 64.0,
) -> dict[str, Any]:
    """Fill empty texels of the faces looking along `side_sign` * Z (+1 front, -1 back) in place.

    `only_empty=False`: repaint every texel of those faces (texels no photo reaches keep their colour).
    """
    tex = np.array(Image.open(tex_path).convert("RGB"))
    size = tex.shape[0]
    empty = tex.astype(np.int16).sum(2) <= 6
    if not only_empty:
        empty = np.ones_like(empty)
    verts, uvs, f_v, f_vt, _, _ = parse_obj_uv_geometry(Path(master_uv_obj))
    tri = verts[f_v]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nz = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    sel = np.nonzero(nz * side_sign > 0.7)[0]
    # keep only faces whose UV bbox touches an empty texel
    uvt = uvs[f_vt[sel]]
    cx = np.clip((uvt[:, :, 0].mean(1) * size).astype(int), 0, size - 1)
    cy = np.clip(((1.0 - uvt[:, :, 1].mean(1)) * size).astype(int), 0, size - 1)
    near_empty = ndimage.binary_dilation(empty, iterations=4)
    sel = sel[near_empty[cy, cx]]
    info: dict[str, Any] = {"applied": False, "empty_texels": int(empty.sum()), "candidate_faces": int(len(sel))}
    if len(sel) == 0:
        return info

    fis, pxs, pys, bars = [], [], [], []
    for fi, px, py, bc in _texels_of_faces(uvs[f_vt[sel]], size):
        keep = empty[py, px]
        fis.append(sel[fi[keep]]); pxs.append(px[keep]); pys.append(py[keep]); bars.append(bc[keep])
    fi = np.concatenate(fis); px = np.concatenate(pxs); py = np.concatenate(pys); bc = np.concatenate(bars)
    _, uniq = np.unique(py.astype(np.int64) * size + px, return_index=True)
    fi, px, py, bc = fi[uniq], px[uniq], py[uniq], bc[uniq]
    if len(fi) == 0:
        return info
    P_master = np.einsum("nk,nkd->nd", bc, verts[f_v[fi]])
    T_inv = np.linalg.inv(np.asarray(T_pose_to_master, float))
    P_pose = P_master @ T_inv[:3, :3].T + T_inv[:3, 3]

    data = json.loads(Path(cameras_json).read_text(encoding="utf-8"))
    sensors = data.get("sensors", {})
    centre = P_master.mean(0)
    scored = []
    for c in data.get("cameras", []):
        if not (c.get("aligned") and c.get("transform_c2w") is not None and c.get("photo_path")):
            continue
        s = sensors.get(str(c.get("sensor_key")))
        if s is None or not Path(c["photo_path"]).is_file():
            continue
        Tc = np.asarray(c["transform_c2w"], float).reshape(4, 4)
        cpos = (np.asarray(T_pose_to_master, float) @ np.r_[Tc[:3, 3], 1.0])[:3]
        d = cpos - centre
        dist = float(np.linalg.norm(d))
        cos = float(d[2] * side_sign / max(dist, 1e-9))
        if cos >= min_cos:
            scored.append((float(s["f"]) * cos / dist, c, s))  # ~ px per mm on the sheet
    scored.sort(key=lambda t: -t[0])
    acc = np.zeros((len(fi), 3))
    cnt = np.zeros(len(fi))
    remain = np.ones(len(fi))  # "over" compositing: better cameras cover first, later ones fill the rest
    used = []
    for _, c, s in scored[:n_cams]:
        Tw2c = np.linalg.inv(np.asarray(c["transform_c2w"], float).reshape(4, 4))
        u, v, ok = project_brown(P_pose @ Tw2c[:3, :3].T + Tw2c[:3, 3], s)
        img = np.asarray(Image.open(c["photo_path"]).convert("RGB"), np.float32)
        h, w = img.shape[:2]
        ok &= (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        m = np.ones((h, w), bool)
        mp = Path(c.get("mask_path") or "")
        if not mp.is_file() and masks_dir is not None:
            mp = Path(masks_dir) / f"{Path(c['photo_path']).stem}_mask.png"
        if mp.is_file():
            m = np.asarray(Image.open(mp).convert("L").resize((w, h), Image.Resampling.NEAREST)) > 127
            if mask_erode_px > 0:
                m = ndimage.binary_erosion(m, iterations=mask_erode_px)
        ok[ok] = m[v[ok].astype(int), u[ok].astype(int)]
        del m
        if not ok.any():
            continue
        # coverage ramps 0 -> 1 over `feather_px` from the frame border (soft hand-over between views).
        # The mask edge is a hard cut: it is the object's own outline in every view, so feathering
        # there would mix all cameras over whole comb teeth again.
        uo, vo = u[ok], v[ok]
        border = np.minimum(np.minimum(uo, w - 1 - uo), np.minimum(vo, h - 1 - vo))
        a = np.clip(border / max(feather_px, 1e-6), 1e-3, 1.0)
        wgt = remain[ok] * a
        remain[ok] *= 1.0 - a
        col = np.stack([ndimage.map_coordinates(img[..., k], [v[ok], u[ok]], order=1) for k in range(3)], 1)
        acc[ok] += col * wgt[:, None]
        cnt[ok] += wgt
        used.append(Path(c["photo_path"]).name)
        del img
    got = cnt > 1e-9
    tex[py[got], px[got]] = np.clip(acc[got] / cnt[got, None], 0, 255).astype(np.uint8)
    Image.fromarray(tex).save(out_path or tex_path)
    info.update({"applied": True, "filled_texels": int(got.sum()), "unreached_texels": int((~got).sum()),
                 "cameras": used})
    if logger:
        logger.info("[thin-sheet] Direct photo fill (side %+d): %s", int(side_sign), info)
    return info
