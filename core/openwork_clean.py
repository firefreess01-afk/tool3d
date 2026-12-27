"""Openwork (hemstitch) that the scan already has as real holes: remove the holes PAINTED beside them.

The photo shows every hole as a dark dot. Where the mesh has the hole itself, a texture that is 1 mm off
prints a second, dark hole on the cloth next to it. Dark texels within a few mm of a real hole are
repainted with the cloth around them. A side whose painted holes already sit on the real ones is left alone:
scanned holes are often half closed, and there the photo shows their true size. Does nothing on meshes
without through-holes (no-scan pillows keep their painted holes).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def painted_offset(points: np.ndarray, dark: np.ndarray, holes: np.ndarray, reach_mm: float = 2.5,
                   min_area_mm2: float = 0.6) -> float:
    """Median distance (mm, in the cloth plane) from each real hole to the centre of the darkness around it.
    Holes with only a thin dark rim (less than `min_area_mm2`) say nothing and are skipped."""
    from scipy.spatial import cKDTree

    sel = np.where(dark > 0.5)[0]
    if len(sel) == 0:
        return 0.0
    tree = cKDTree(points[sel])
    pts = points[sel]
    near = pts[:: max(1, len(pts) // 5000)]
    spacing = float(np.median(tree.query(near, 2)[0][:, 1])) if len(pts) > 1 else 0.0
    need = max(20, int(min_area_mm2 / max(spacing, 1e-3) ** 2))
    out = [np.linalg.norm(pts[i].mean(0) - h) for h, i in zip(holes, tree.query_ball_point(holes, reach_mm)) if len(i) >= need]
    return float(np.median(out)) if out else 0.0


def clean_openwork_texture(obj_path: Path, tex_path: Path, radius_mm: float = 5.0, max_offset_mm: float = 0.5,
                           logger: Any = None) -> dict[str, Any]:
    from PIL import Image
    from scipy import ndimage as nd
    from scipy.spatial import cKDTree

    from core.soft_flip_register import openwork_points
    from core.uv_blender import parse_obj_uv_geometry

    V, VT, F, FT, _, _ = parse_obj_uv_geometry(obj_path)
    axis = int(np.argmin(np.ptp(V, axis=0)))
    holes = openwork_points(V, F, axis)
    if holes is None:
        return {"applied": False, "reason": "no through-holes in the mesh"}
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(tex_path) as im:
        rgb = np.asarray(im.convert("RGB")).copy()
    h, w = rgb.shape[:2]
    c = V[F].mean(1)
    dist = cKDTree(holes).query(c, workers=-1, distance_upper_bound=radius_mm + 6.0)[0]
    near = np.where(np.isfinite(dist))[0]

    # Texel -> 3D for the faces around the holes: dense barycentric samples, one per texel kept
    uv = VT[FT[near]] * [w, -h] + [0, h]
    span = np.ceil(np.ptp(uv, axis=1).max(1)).astype(int)
    keys, pts, side = [], [], []
    n = np.cross(V[F[near, 1]] - V[F[near, 0]], V[F[near, 2]] - V[F[near, 0]])[:, axis] > 0
    for k in np.unique(np.clip(span + 1, 2, 24)):
        s = np.where(np.clip(span + 1, 2, 24) == k)[0]
        a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1))
        ok = a + b <= k
        B = (np.c_[a[ok], b[ok], k - a[ok] - b[ok]] + 1 / 3) / (k + 1)  # inside the face, never on its edge
        t = np.einsum("bk,fkc->fbc", B, uv[s])
        ix = np.clip(t[..., 0].astype(int), 0, w - 1) + w * np.clip(t[..., 1].astype(int), 0, h - 1)
        p = np.einsum("bk,fkc->fbc", B, V[F[near[s]]])
        keys.append(ix.ravel()); pts.append(p.reshape(-1, 3)); side.append(np.repeat(n[s], len(B)))
    key, first = np.unique(np.concatenate(keys), return_index=True)
    P, up = np.concatenate(pts)[first], np.concatenate(side)[first]
    col = rgb.reshape(-1, 3)[key].astype(np.float32)
    lum = col @ [0.299, 0.587, 0.114]
    d = cKDTree(holes).query(P, workers=-1)[0]
    fill = col.copy()
    weight = np.zeros(len(key), np.float32)
    plane = [i for i in range(3) if i != axis]
    offsets: dict[str, float] = {}
    for s in (True, False):
        m = np.where(up == s)[0]
        if len(m) < 100:
            continue
        # Cloth level: median of the clean band just outside the hole row
        band = m[(d[m] > radius_mm) & (d[m] < radius_mm + 5.0)]
        if len(band) < 100:
            continue
        band = band[:: max(1, len(band) // 150000)]
        _, nb = cKDTree(P[band]).query(P[m], 24, workers=-1)
        level = np.median(lum[band][nb], axis=1)
        cloth = np.median(col[band][nb], axis=1)
        dark = np.clip((0.90 - lum[m] / np.maximum(level, 1)) / 0.12, 0, 1)
        off = painted_offset(P[m][:, plane], dark, holes[:, plane])
        offsets["top" if s else "bottom"] = round(off, 2)
        if off <= max_offset_mm:
            continue
        inside = d[m] < radius_mm
        weight[m] = np.where(inside, dark, 0)
        fill[m] = cloth
    if not weight.any():
        return {"applied": False, "reason": "painted holes already on the real ones", "offset_mm": offsets}
    # Feather + spill into the UV gutter around the painted texels
    W = np.zeros(h * w, np.float32)
    W[key] = weight
    C = rgb.reshape(-1, 3).astype(np.float32)
    C[key] = fill
    W, C = W.reshape(h, w), C.reshape(h, w, 3)
    known = np.zeros(h * w, bool)
    known[key] = True
    known = known.reshape(h, w)
    grow = nd.binary_dilation(known, iterations=3) & ~known
    idx = nd.distance_transform_edt(~known, return_distances=False, return_indices=True)
    W = np.where(grow, W[tuple(idx)], W)
    C[grow] = C[tuple(idx)][grow]
    W = np.maximum(W, nd.gaussian_filter(W, 1.2))[..., None]
    out = np.clip(rgb * (1 - W) + C * W, 0, 255).astype(np.uint8)
    Image.fromarray(out).save(tex_path)
    rep = {"applied": True, "holes": len(holes), "offset_mm": offsets, "repainted_texels": int((weight > 0.5).sum())}
    if logger:
        logger.info("Openwork clean-up: %d real holes, %d dark texels beside them repainted", rep["holes"], rep["repainted_texels"])
    return rep
