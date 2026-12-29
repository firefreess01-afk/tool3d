"""Register the photos of a 2-sided thin sheet to the relief of its scan (`multiface.thin_relief_sync`).

The outline is a poor anchor for what is inside it: a scanned cloth edge comes out ~1 mm wider than
the cloth, so photos stretched to that outline carry the embroidery outwards and its colour lands
beside the scanned threads (9172D-2105: 1.6 mm on both faces, seen as a ghost). A scan with both
surfaces gives a better anchor, the sheet thickness: creases cancel out, threads and hems remain, and
they are also what is bright in a photo of thin cloth on a dark table.

The displacement is a cubic polynomial over the sheet (robust Gauss-Newton on the band-passed maps)
plus a smooth local correction around strong motifs, faded to zero at the outline so the silhouette
stays where the outline warp put it.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from core.thin_pattern_sync import PlaneGrid, _aligned_cameras, render_ortho


def band_pass(img: np.ndarray, ok: np.ndarray, lo: float, hi: float) -> np.ndarray:
    w = ok.astype(np.float32)

    def smooth(sigma: float) -> np.ndarray:
        return ndimage.gaussian_filter(img * w, sigma) / np.maximum(ndimage.gaussian_filter(w, sigma), 1e-3)

    return np.where(ok, smooth(lo) - smooth(hi), 0.0).astype(np.float32)


def thickness_map(verts: np.ndarray, faces: np.ndarray, grid: PlaneGrid) -> tuple[np.ndarray, np.ndarray]:
    """(H, W) distance between the two surfaces of the sheet and the mask where both exist."""
    n = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    dot = n @ grid.n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    layers, seen = [], []
    for sign in (1.0, -1.0):
        f = faces[dot * sign > 0.3]
        acc = np.zeros(grid.H * grid.W)
        cnt = np.zeros(grid.H * grid.W)
        for bc in ((1 / 3, 1 / 3, 1 / 3), (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6)):
            P = sum(b * verts[f[:, k]] for k, b in enumerate(bc))
            uv = grid.to_uv(P)
            ix = np.clip(((uv[:, 0] - grid.lo[0]) * grid.res).astype(np.int64), 0, grid.W - 1)
            iy = np.clip(((uv[:, 1] - grid.lo[1]) * grid.res).astype(np.int64), 0, grid.H - 1)
            acc += np.bincount(iy * grid.W + ix, weights=grid.height(P), minlength=acc.size)
            cnt += np.bincount(iy * grid.W + ix, minlength=cnt.size)
        a = ndimage.gaussian_filter(acc.reshape(grid.H, grid.W), 0.6)
        c = ndimage.gaussian_filter(cnt.reshape(grid.H, grid.W), 0.6)
        layers.append(a / np.maximum(c, 1e-6))
        seen.append(c > 0.05)
    ok = ndimage.binary_erosion(ndimage.binary_fill_holes(seen[0] & seen[1]), iterations=3)
    return np.where(ok, layers[0] - layers[1], 0.0).astype(np.float32), ok


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt(max(float((a * a).sum() * (b * b).sum()), 1e-12)))


def _motif_offsets(ref: np.ndarray, img: np.ndarray, inner: np.ndarray, res: float, tile_mm: float = 24.0,
                   step_mm: float = 12.0, search_mm: float = 3.0, min_conf: float = 0.45) -> np.ndarray:
    """Tiles where a distinct 2-D motif of `ref` is found in `img`: rows (y, x, dx_mm, dy_mm, conf)."""
    T, R, st = (int(round(v * res)) for v in (tile_mm, search_mm, step_mm))
    rows = []
    for y in range(R, ref.shape[0] - T - R, st):
        for x in range(R, ref.shape[1] - T - R, st):
            if not inner[y:y + T, x:x + T].all():
                continue
            a = ref[y:y + T, x:x + T]
            gy, gx = np.gradient(ndimage.gaussian_filter(a, 1.0))
            # both directions constrained: a crease or a hem alone slides along itself
            ev = np.linalg.eigvalsh([[float((gx * gx).mean()), float((gx * gy).mean())],
                                     [float((gx * gy).mean()), float((gy * gy).mean())]])
            if ev[0] < 1e-3 or ev[0] < 0.2 * ev[1]:
                continue
            b = img[y - R:y + T + R, x - R:x + T + R]
            a0 = a - a.mean()
            pad = np.zeros_like(b)
            pad[:T, :T] = a0
            c = np.fft.irfft2(np.fft.rfft2(b - b.mean()) * np.conj(np.fft.rfft2(pad)), b.shape)[:2 * R + 1, :2 * R + 1]
            ky, kx = np.unravel_index(int(np.argmax(c)), c.shape)
            conf = _corr(a, b[ky:ky + T, kx:kx + T])
            if conf >= min_conf and 0 < ky < 2 * R and 0 < kx < 2 * R:
                rows.append((y + T / 2, x + T / 2, (kx - R) / res, (ky - R) / res, conf))
    return np.asarray(rows, float).reshape(-1, 5)


def fit_relief_offset(
    relief: np.ndarray,
    photo: np.ndarray,
    ok: np.ndarray,
    res: float,
    relief_mm: float = 0.12,
    photo_grey: float = 8.0,
    max_mm: float = 4.0,
    edge_mm: float = 5.0,
    min_gain: float = 0.03,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """In-plane offset (H, W, 2) in mm so that `photo(p + offset)` shows the relief at p."""
    H, W = relief.shape
    ref = np.clip(band_pass(relief, ok, 0.25 * res, 3.0 * res) / relief_mm, -1, 1)
    img = np.clip(band_pass(photo, ok, 0.25 * res, 3.0 * res) / photo_grey, -1, 1)
    depth = ndimage.distance_transform_edt(ok) / res
    inner = depth > 3.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lattice = np.zeros_like(inner)
    lattice[::2, ::2] = True
    m = inner & lattice
    if m.sum() < 2000:
        return None, {"applied": False, "reason": "sheet_too_small"}
    ym, xm = yy[m], xx[m]
    X, Y = (xm - W / 2) / (W / 2), (ym - H / 2) / (H / 2)
    dx, dy = np.zeros_like(xm), np.zeros_like(ym)
    for blur, deg, iters in ((1.25, 1, 25), (0.75, 2, 25), (0.5, 3, 25), (0.25, 3, 15)):
        R = ndimage.gaussian_filter(ref, blur * res)[m]
        Q = ndimage.gaussian_filter(img, blur * res)
        gy, gx = np.gradient(Q)
        B = np.stack([X ** i * Y ** j for i in range(deg + 1) for j in range(deg + 1 - i)])
        for _ in range(iters):
            at = [ym + dy, xm + dx]
            w, a, b = (ndimage.map_coordinates(g, at, order=1) for g in (Q, gx, gy))
            w0, r0 = w - w.mean(), R - R.mean()
            k = float(w0 @ r0) / max(float(w0 @ w0), 1e-9)
            if k <= 0:
                break
            e = r0 - k * w0
            wt = 1.0 / (1.0 + (e / 0.25) ** 2)
            J = np.concatenate([B * (k * a), B * (k * b)])
            A = (J * wt) @ J.T
            p = np.linalg.solve(A + np.eye(len(A)) * (np.trace(A) / len(A) * 1e-3 + 1e-9), (J * wt) @ e)
            ux, uy = p[:len(B)] @ B, p[len(B):] @ B
            top = float(np.hypot(ux, uy).max())
            s = min(1.0, 2.0 / max(top, 1e-6))
            dx, dy = dx + s * ux, dy + s * uy
            if top < 0.02:
                break
    # polynomial over the whole grid
    B = np.stack([X ** i * Y ** j for i in range(4) for j in range(4 - i)])
    cx, cy = (np.linalg.lstsq(B.T, d, rcond=None)[0] for d in (dx, dy))
    GX, GY = (xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)
    terms = [GX ** i * GY ** j for i in range(4) for j in range(4 - i)]
    off = np.stack([sum(c * t for c, t in zip(cx, terms)), sum(c * t for c, t in zip(cy, terms))], -1)

    def moved(o: np.ndarray) -> np.ndarray:
        return ndimage.map_coordinates(img, [yy + o[..., 1], xx + o[..., 0]], order=1)

    before = _motif_offsets(ref, img, inner, res)
    rows = _motif_offsets(ref, moved(off), inner, res)
    if len(rows):
        # local correction, fading out ~20 mm away from the motifs that ask for it
        w = np.zeros((H, W), np.float32)
        add = np.zeros((H, W, 2), np.float32)
        for y, x, ox, oy, conf in rows:
            g = conf ** 2 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * (14.0 * res) ** 2))
            w += g
            add += g[..., None] * np.array([ox, oy], np.float32) * res
        off = off + add / (w + 0.05)[..., None]
    corr0, corr1 = _corr(ref[inner], img[inner]), _corr(ref[inner], moved(off)[inner])
    after = _motif_offsets(ref, moved(off), inner, res)
    med = lambda r: round(float(np.median(np.hypot(r[:, 2], r[:, 3]))), 3) if len(r) else None  # noqa: E731
    mag = np.hypot(off[..., 0], off[..., 1]) / res
    info: dict[str, Any] = {
        "applied": False, "corr_before": round(corr0, 3), "corr_after": round(corr1, 3),
        "motif_tiles": int(len(after)), "motif_before_mm": med(before), "motif_after_mm": med(after),
        "shift_median_mm": round(float(np.median(mag[inner])), 2), "shift_max_mm": round(float(mag[inner].max()), 2),
    }
    if info["shift_max_mm"] > max_mm:
        return None, {**info, "reason": "offset_too_large"}
    if corr1 < corr0 + min_gain:
        return None, {**info, "reason": "no_gain"}
    if len(before) and len(after) and med(after) > med(before):
        return None, {**info, "reason": "motifs_worse"}
    fade = np.clip(depth / edge_mm, 0.0, 1.0)
    fade = fade * fade * (3 - 2 * fade)
    return off / res * fade[..., None], {**info, "applied": True}


def relief_sync(
    base: np.ndarray,
    faces: np.ndarray,
    poses: list[dict[str, Any]],
    axis: np.ndarray,
    res: float = 4.0,
    logger: logging.Logger | None = None,
) -> tuple[list[np.ndarray] | None, list[dict[str, Any]]]:
    """Move each pose's projection mesh onto the scan relief. `poses`: dicts with `verts` (projection
    mesh, same vertex order as `base`), `cameras_json`, `T`, `camera` (label to measure on).
    All poses or none: moving one face only would pull front and back patterns apart."""
    log = logger or logging.getLogger(__name__)
    base = np.asarray(base, float)
    grid = PlaneGrid(base, axis, res_px_per_mm=res, cell_mm=1.0)
    relief, ok = thickness_map(base, faces, grid)
    uv = grid.to_uv(base)
    at = [(uv[:, 1] - grid.lo[1]) * res - 0.5, (uv[:, 0] - grid.lo[0]) * res - 0.5]
    out, infos = [], []
    for p in poses:
        views = _aligned_cameras(json.loads(Path(p["cameras_json"]).read_text(encoding="utf-8")), np.asarray(p["T"], float))
        view = next((v for v in views if v["label"] == p["camera"]), None)
        if view is None:
            return None, [{"applied": False, "reason": "no_camera"}]
        side = 1.0 if (view["c_stl"] - grid.pivot) @ grid.n >= 0 else -1.0
        height, sup = grid.side_height_field(base, side)
        photo, seen = render_ortho(view, grid, height, sup, offset_uv=grid.inplane_offset_field(base, p["verts"]))
        off, info = fit_relief_offset(relief, photo, ok & seen, res)
        info["camera"] = p["camera"]
        infos.append(info)
        log.info("Relief sync (%s): %s", p["camera"], info)
        if off is None:
            return None, infos
        d = np.stack([ndimage.map_coordinates(off[..., k], at, order=1, mode="nearest") for k in range(2)], 1)
        out.append(np.asarray(p["verts"], float) + d[:, :1] * grid.e1 + d[:, 1:] * grid.e2)
    return out, infos
