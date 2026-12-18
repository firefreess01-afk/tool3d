"""Sharpen a texture atlas with real detail taken from a second texturing of the same mesh.

Metashape Mosaic blending keeps clean colour but can take its high frequencies from an
out-of-focus camera; Natural blending with `out_of_focus_filter` keeps the sharp detail but
bakes speculars/contrast into shiny metal. This module keeps the Mosaic atlas (layout + colour)
and adds only the fine luminance detail (high-pass, clamped) of the sharp atlas, resampled
texel by texel through the shared 3D faces (both OBJs must be the same mesh; their UV layouts
may differ).

    python -m core.texture_detail_transfer <base.obj> <sharp.obj> [--sigma 4] [--gain 1.0] [--clamp 40]

Base pages are overwritten in place, originals kept once as `<page>.pre_detail_bak`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None


def _load(obj: Path):
    from tools.render_textured_view import load_textured_obj
    from core.texture_retouch import obj_pages

    V, F, VT, FT, FM, _ = load_textured_obj(obj)
    return V, F, VT, FT, FM, obj_pages(obj)


def face_correspondence(VA, FA, VB, FB, tol: float = 1e-3) -> np.ndarray:
    """Index in B of every face of A (same mesh, possibly re-ordered)."""
    ca, cb = VA[FA].mean(1), VB[FB].mean(1)
    if len(FA) == len(FB):
        d = np.abs(ca - cb).max(1)
        if np.percentile(d, 99.9) < tol:
            return np.arange(len(FA))
    d, j = cKDTree(cb).query(ca)
    return j


def uv_raster(VT, FT, FM, page: int, size: int, rows: tuple[int, int]):
    """(face id, barycentric b1, b2) of texel centres in rows [r0, r1) of one atlas page."""
    import open3d as o3d

    sel = np.where(FM == page)[0]
    uv = VT[FT[sel]]  # n,3,2
    P = np.zeros((len(sel) * 3, 3), np.float32)
    P[:, 0] = uv[..., 0].reshape(-1) * size
    P[:, 1] = (1.0 - uv[..., 1].reshape(-1)) * size
    T = np.arange(len(sel) * 3, dtype=np.uint32).reshape(-1, 3)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(P), o3d.core.Tensor(T))
    r0, r1 = rows
    yy, xx = np.mgrid[r0:r1, 0:size].astype(np.float32) + 0.5
    n = yy.size
    rays = np.zeros((n, 6), np.float32)
    rays[:, 0], rays[:, 1], rays[:, 2], rays[:, 5] = xx.ravel(), yy.ravel(), 1.0, -1.0
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    pid = ans["primitive_ids"].numpy().astype(np.int64)
    hit = pid != np.iinfo(np.uint32).max
    b = ans["primitive_uvs"].numpy()
    face = np.full(n, -1, np.int64)
    face[hit] = sel[pid[hit]]
    return face.reshape(r1 - r0, size), b[:, 0].reshape(r1 - r0, size), b[:, 1].reshape(r1 - r0, size)


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(x - 0.5, 0, w - 1.001)
    y = np.clip(y - 0.5, 0, h - 1.001)
    x0, y0 = x.astype(np.int64), y.astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    a = img[y0, x0].astype(np.float32)
    b = img[y0, x0 + 1].astype(np.float32)
    c = img[y0 + 1, x0].astype(np.float32)
    d = img[y0 + 1, x0 + 1].astype(np.float32)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def transfer_detail(
    base_obj: Path,
    sharp_obj: Path,
    sigma: float = 4.0,
    gain: float = 1.0,
    clamp: float = 40.0,
    band_rows: int = 1024,
    log=print,
) -> dict[str, Any]:
    base_obj, sharp_obj = Path(base_obj), Path(sharp_obj)
    VA, FA, VTA, FTA, FMA, pagesA = _load(base_obj)
    VB, FB, VTB, FTB, FMB, pagesB = _load(sharp_obj)
    corr = face_correspondence(VA, FA, VB, FB)
    log(f"[detail] faces A={len(FA)} B={len(FB)} correspondence {'identity' if np.array_equal(corr, np.arange(len(FA))) else 'kd-tree'}")
    texB = [np.asarray(Image.open(p).convert("RGB")) for p in pagesB]
    sizeB = texB[0].shape[1]
    margin = int(np.ceil(4 * sigma)) + 2
    info: dict[str, Any] = {"pages": [], "sigma": sigma, "gain": gain, "clamp": clamp}
    for p, tex in enumerate(pagesA):
        bak = tex.with_name(tex.name + ".pre_detail_bak")
        if not bak.is_file():
            shutil.copy2(tex, bak)
        A = np.asarray(Image.open(bak).convert("RGB"))
        size = A.shape[1]
        out = A.copy()
        n_hit = 0
        for r0 in range(0, size, band_rows):
            q0, q1 = max(0, r0 - margin), min(size, r0 + band_rows + margin)
            face, b1, b2 = uv_raster(VTA, FTA, FMA, p, size, (q0, q1))
            hit = face >= 0
            Bs = np.zeros((q1 - q0, size), np.float32)  # sharp luminance resampled into A's layout
            fb = corr[face[hit]]
            tb = VTB[FTB[fb]]
            uv = (1 - b1[hit] - b2[hit])[:, None] * tb[:, 0] + b1[hit][:, None] * tb[:, 1] + b2[hit][:, None] * tb[:, 2]
            xs, ys = uv[:, 0] * sizeB, (1.0 - uv[:, 1]) * sizeB
            pageB = FMB[fb]
            vals = np.zeros((hit.sum(), 3), np.float32)
            for pb in np.unique(pageB):
                m = pageB == pb
                vals[m] = _bilinear(texB[int(pb)], xs[m], ys[m])
            Bs[hit] = vals.mean(1)
            # high-pass computed only from texels inside charts (normalised blur, gutter excluded)
            wgt = ndimage.gaussian_filter(hit.astype(np.float32), sigma)
            low = ndimage.gaussian_filter(Bs * hit, sigma) / np.maximum(wgt, 1e-3)
            det = np.clip((Bs - low) * gain, -clamp, clamp)
            det[~hit] = 0
            det[wgt < 0.5] *= 0  # chart borders: no reliable neighbourhood
            # A's own (blurry) high-pass is replaced by B's: A_low + B_detail
            Af = A[q0:q1].astype(np.float32)
            Alow = np.stack([ndimage.gaussian_filter(Af[..., c] * hit, sigma) for c in range(3)], -1) / np.maximum(wgt, 1e-3)[..., None]
            Ahp = (Af - Alow).mean(-1)
            new = Af + (det - Ahp * (wgt >= 0.5) * hit)[..., None]
            s0, s1 = r0 - q0, r0 - q0 + min(band_rows, size - r0)
            band = np.where(hit[s0:s1, :, None], np.clip(new[s0:s1], 0, 255), Af[s0:s1]).astype(np.uint8)
            out[r0:r0 + (s1 - s0)] = band
            n_hit += int(hit[s0:s1].sum())
        Image.fromarray(out).save(tex)
        log(f"[detail] {tex.name}: {n_hit} texels sharpened from {sharp_obj.name}")
        info["pages"].append({"texture": str(tex), "texels": n_hit})
    (base_obj.parent / "texture_detail_transfer.json").write_text(json.dumps({"sharp_obj": str(sharp_obj), **info}, indent=2), encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base_obj", type=Path)
    ap.add_argument("sharp_obj", type=Path)
    ap.add_argument("--sigma", type=float, default=4.0)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--clamp", type=float, default=40.0)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    transfer_detail(a.base_obj, a.sharp_obj, a.sigma, a.gain, a.clamp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
