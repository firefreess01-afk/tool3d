"""Remove table colour bled onto the outline of a 2-sided thin sheet (cloth on a black table).

The scanned outline and the photographed one never agree to the last half millimetre: where the
mesh sticks out past the cloth, the outermost strip is painted with the table (9172D-2105: black
slivers along two hems, masks clean). The texture atlas is cut into many charts, so the repair works
on the sheet itself, not on the atlas: texels within `band_mm` of the outer outline whose colour
leans from the cloth just inside towards the table take the colour of the same side mirrored inward.

Enabled by `multiface.thin_edge_clean` (default off).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from core.thin_direct_fill import _texels_of_faces

Image.MAX_IMAGE_PIXELS = None


def table_colour(photos: list[Path], masks: list[Path], ring_px: tuple[int, int] = (10, 60), ds: int = 4) -> np.ndarray | None:
    """Median colour of the table right outside the mask, over a few photos."""
    cols = []
    for p, m in zip(photos, masks):
        im = Image.open(p).convert("RGB")
        rgb = np.asarray(im.reduce(ds), np.float32)
        mk = np.asarray(Image.open(m).convert("L").resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)) > 127
        if not mk.any() or mk.all():
            continue
        d = ndimage.distance_transform_edt(~mk) * ds
        ring = (d > ring_px[0]) & (d <= ring_px[1])
        if ring.any():
            cols.append(np.median(rgb[ring], 0))
    return np.median(cols, 0) if cols else None


def outline_depth(verts: np.ndarray, f_v: np.ndarray, uvw: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Plan-view distance (mm) of every cell to the outer outline, and the grid origin."""
    P = verts @ uvw[:2].T
    lo = P.min(0) - 4 * cell
    shape = np.ceil((P.max(0) - lo) / cell).astype(int) + 5
    occ = np.zeros(shape, bool)
    a, b, c = P[f_v[:, 0]], P[f_v[:, 1]], P[f_v[:, 2]]
    reach = float(np.sqrt(np.max([((a - b) ** 2).sum(1).max(), ((b - c) ** 2).sum(1).max(), ((c - a) ** 2).sum(1).max()])))
    k = int(np.clip(np.ceil(reach / cell), 2, 12))
    for i in range(k + 1):
        for j in range(k + 1 - i):
            q = ((a * i + b * j + c * (k - i - j)) / k - lo) / cell
            occ[tuple(np.floor(q).astype(int).T)] = True
    occ = ndimage.binary_fill_holes(ndimage.binary_closing(occ, iterations=2))
    return ndimage.distance_transform_edt(occ).astype(np.float32) * cell, lo


def clean_table_bleed(
    tex: np.ndarray,
    verts: np.ndarray,
    uvs: np.ndarray,
    f_v: np.ndarray,
    f_vt: np.ndarray,
    axis: np.ndarray,
    table_rgb: np.ndarray,
    band_mm: float = 2.0,
    lean: float = 0.2,
    margin_mm: float = 0.3,
    min_contrast: float = 60.0,
    cell_mm: float = 0.1,
    gutter_px: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the repaired texture (H, W, 3) and a report; `tex` is not modified."""
    h, w = tex.shape[:2]
    if h != w:
        return tex, {"applied": False, "reason": "texture not square"}
    n_ax = np.asarray(axis, float) / np.linalg.norm(axis)
    u_ax = np.cross(n_ax, np.eye(3)[int(np.argmin(np.abs(n_ax)))])
    u_ax /= np.linalg.norm(u_ax)
    uvw = np.stack([u_ax, np.cross(n_ax, u_ax), n_ax])
    depth, lo = outline_depth(verts, f_v, uvw, cell_mm)

    def grid(P: np.ndarray) -> np.ndarray:
        return np.clip(np.floor((P - lo) / cell_mm).astype(int), 0, np.array(depth.shape) - 1)

    tri = verts[f_v]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    dot = fn @ n_ax / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
    ctr = grid(tri.mean(1) @ uvw[:2].T)
    inner_mm = 2.0 * band_mm + 2.0  # band to repair + the clean cloth it is mirrored from
    sel = np.nonzero(depth[ctr[:, 0], ctr[:, 1]] <= inner_mm)[0]
    fi, px, py, bc = (np.concatenate(x) for x in zip(*_texels_of_faces(uvs[f_vt[sel]], w)))
    _, first = np.unique(py.astype(np.int64) * w + px, return_index=True)
    fi, px, py, bc = sel[fi[first]], px[first], py[first], bc[first]
    P = np.einsum("nk,nkd->nd", bc, verts[f_v[fi]]) @ uvw[:2].T
    g = grid(P)
    d = depth[g[:, 0], g[:, 1]]
    col = tex[py, px, :3].astype(np.float32)
    side = np.where(dot[fi] > 0.5, 1, np.where(dot[fi] < -0.5, -1, 0))
    gy, gx = np.gradient(ndimage.gaussian_filter(depth, 0.8 / cell_mm))
    inward = np.c_[gy[g[:, 0], g[:, 1]], gx[g[:, 0], g[:, 1]]]
    inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-9)

    new = col.copy()
    changed = np.zeros(len(col), bool)
    report: dict[str, Any] = {"applied": False, "table_rgb": np.round(table_rgb, 1).tolist()}
    lean_all = np.zeros(len(col), np.float32)
    faces_good: list[tuple[cKDTree, np.ndarray]] = []
    for s, name in ((1, "front"), (-1, "back")):
        me = np.nonzero(side == s)[0]
        ref = me[(d[me] > band_mm) & (d[me] <= inner_mm)]
        if len(ref) < 50:
            continue
        # cloth colour next to each outline texel: mean of the nearest clean texels further inside
        step = max(1, len(ref) // 400000)
        rt = cKDTree(P[ref[::step]])
        q = me[d[me] <= band_mm]
        near = rt.query(P[q] + inward[q] * (band_mm + 0.5 - d[q])[:, None], k=16, workers=-1)[1]
        cloth = col[ref[::step]][near].mean(1)
        diff = np.asarray(table_rgb, np.float32) - cloth
        gap = np.linalg.norm(diff, axis=1)
        t = np.einsum("nk,nk->n", col[q] - cloth, diff) / np.maximum(gap, 1.0) ** 2
        t[gap < min_contrast] = 0.0  # cloth as dark as the table: bleed is neither visible nor separable
        lean_all[q] = t
        bad = t > lean
        # how deep the bleed reaches around here (outline run of +-1.5 mm); isolated specks are thread or stains
        strip = np.zeros(depth.shape, np.float32)
        cnt = np.zeros(depth.shape, np.float32)
        np.add.at(cnt, (g[q, 0], g[q, 1]), 1.0)
        np.add.at(strip, (g[q, 0], g[q, 1]), bad.astype(np.float32))
        share = ndimage.uniform_filter(strip, 5) / np.maximum(ndimage.uniform_filter(cnt, 5), 1e-6)
        solid = (share > 0.5) & (cnt > 0)
        lab, _ = ndimage.label(solid, np.ones((3, 3)))
        touch = np.unique(lab[solid & (depth <= 3 * cell_mm)])
        solid &= np.isin(lab, touch[touch > 0])  # bleed starts at the outline; a dark motif inside does not
        r = int(round(1.5 / cell_mm))
        reach = ndimage.maximum_filter(np.where(solid, depth, 0.0), 2 * r + 1)
        lim = reach[g[q, 0], g[q, 1]]
        fix = (lim > 0) & (d[q] <= lim + margin_mm)
        qf = q[fix]
        src = me[(d[me] > 0)]
        ok_src = np.ones(len(src), bool)
        ls = reach[g[src, 0], g[src, 1]]
        ok_src[(ls > 0) & (d[src] <= ls + margin_mm)] = False
        good = src[ok_src]
        tree = cKDTree(P[good])
        if len(qf):
            D = lim[fix] + margin_mm
            target = P[qf] + inward[qf] * (2.0 * (D - d[qf]) + 0.05)[:, None]
            new[qf] = col[good][tree.query(target, k=1, workers=-1)[1]]
            changed[qf] = True
        faces_good.append((tree, good))
        report[f"{name}_repaired_texels"] = int(len(qf))
        report[f"{name}_max_reach_mm"] = round(float(lim.max()) if len(lim) else 0.0, 2)

    # edge wall: no photo sees it straight on, so any table colour there is bleed too
    wall = np.nonzero((side == 0) & (d <= band_mm))[0]
    if len(wall) and faces_good:
        dist, cand = zip(*[(lambda r: (r[0], good[r[1]]))(tree.query(P[wall], k=1, workers=-1)) for tree, good in faces_good])
        pick = np.stack(cand)[np.argmin(np.stack(dist), 0), np.arange(len(wall))]
        cloth = col[pick]
        diff = np.asarray(table_rgb, np.float32) - cloth
        gap = np.linalg.norm(diff, axis=1)
        t = np.einsum("nk,nk->n", col[wall] - cloth, diff) / np.maximum(gap, 1.0) ** 2
        bad = (t > lean) & (gap >= min_contrast)
        new[wall[bad]] = cloth[bad]
        changed[wall[bad]] = True
        report["wall_repaired_texels"] = int(bad.sum())
    if not changed.any():
        return tex, {**report, "reason": "no table colour at the outline"}

    out = tex.copy()
    out[py[changed], px[changed], :3] = np.clip(new[changed], 0, 255).astype(np.uint8)
    # padding around the charts still holds the old colour and shows again in mipmaps
    covered = np.zeros((h, w), bool)
    uvc = uvs[f_vt]
    for wt in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (0, .5, .5), (.5, 0, .5), (1 / 3, 1 / 3, 1 / 3)):
        q = np.einsum("k,nkd->nd", np.asarray(wt), uvc)
        covered[np.clip(((1 - q[:, 1]) * h).astype(int), 0, h - 1), np.clip((q[:, 0] * w).astype(int), 0, w - 1)] = True
    covered[py, px] = True
    covered = ndimage.binary_closing(covered, iterations=1) | covered
    rep_mask = np.zeros((h, w), bool)
    rep_mask[py[changed], px[changed]] = True
    pad = ndimage.binary_dilation(rep_mask, iterations=gutter_px) & ~covered
    if pad.any():
        ry, rx = np.nonzero(pad)
        src = np.c_[py[changed], px[changed]]
        near = cKDTree(src).query(np.c_[ry, rx], workers=-1)[1]
        out[ry, rx, :3] = out[src[near, 0], src[near, 1], :3]
    return out, {**report, "applied": True}


def clean_edge_of_poses(tex_path: Path, master_uv_obj: Path, axis: np.ndarray, pose_cameras: list[dict[str, Any]],
                        band_mm: float = 2.0, views: int = 4, logger: logging.Logger | None = None) -> dict[str, Any]:
    """Pipeline hook: repair one single-page texture in place. `pose_cameras`: loaded cameras.json per pose."""
    from core.uv_blender import parse_obj_uv_geometry

    photos, masks = [], []
    for data in pose_cameras:
        cams = [c for c in data.get("cameras", []) if c.get("aligned") and c.get("mask_path")
                and Path(c["mask_path"]).is_file() and Path(c["photo_path"]).is_file()]
        for c in cams[:: max(1, len(cams) // views)][:views]:
            photos.append(Path(c["photo_path"]))
            masks.append(Path(c["mask_path"]))
    table = table_colour(photos, masks)
    if table is None:
        return {"applied": False, "reason": "no photo + mask to read the table colour from"}
    verts, uvs, f_v, f_vt, _, _ = parse_obj_uv_geometry(Path(master_uv_obj))
    with Image.open(tex_path) as im:
        rgba = np.array(im.convert("RGBA"))
    new, info = clean_table_bleed(rgba[..., :3], verts, uvs, f_v, f_vt, axis, table, band_mm=band_mm)
    if info["applied"]:
        rgba[..., :3] = new
        Image.fromarray(rgba, "RGBA").save(tex_path)
    if logger:
        logger.info("Thin edge clean (%s): %s", Path(tex_path).name, info)
    return info
