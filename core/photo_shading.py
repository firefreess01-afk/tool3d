"""Even out soft shadows and small misplacements between the photos of a thin sheet's sharp pass.

The sharpest frames are usually the closest ones, where the photographer or camera shades part of
the cloth by 10-20 %. Mosaicking them with evenly lit frames leaves light/dark patches on plain
fabric, and dropping them loses most of the stitch detail. So each photo gets a smooth gain field:
(median low-frequency colour of all near-nadir photos) / (low-frequency colour of this photo),
measured on the cloth plane. Only variations wider than `sigma_mm` change; threads, stitches and
folds keep the photo's own contrast.

Cloth never lies exactly as it was scanned, so where it is a few mm higher or lower each photo puts
the same stitch 1-2 mm apart and the mosaic shows a faint double line. The photos are therefore also
shifted locally (`align`) onto the sharpest frame that sees the whole sheet.

Originals are never modified: corrected copies go to `out_dir`.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import RBFInterpolator

from core.raycast_camera import pixels_to_normalized
from core.silhouette_qa import project_points_metashape
from core.thin_pattern_sync import PlaneGrid, _aligned_cameras, _reject_outliers, _stats, estimate_offset_field, render_ortho


def smooth_masked(img: np.ndarray, ok: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian low-pass that ignores pixels outside `ok` and extends smoothly past its edge."""
    w = ndimage.gaussian_filter(ok.astype(np.float32), sigma_px)
    out = ndimage.gaussian_filter(np.where(ok, img, 0.0).astype(np.float32), sigma_px) / np.maximum(w, 1e-6)
    far = w < 1e-3
    if np.any(far) and not np.all(far):
        idx = ndimage.distance_transform_edt(far, return_distances=False, return_indices=True)
        out = out[idx[0], idx[1]]
    return out


def gain_fields(lows: list[np.ndarray], seen: list[np.ndarray], max_gain: float = 1.6) -> list[np.ndarray]:
    """(median of the low-frequency fields that see each spot) / (own field), within [1/max_gain, max_gain]."""
    stack = np.stack(lows)
    mask = np.stack(seen)
    nobody = ~mask.any(axis=0)
    ref = np.nanmedian(np.where((mask | nobody)[..., None], stack, np.nan), axis=0)
    return [np.clip(ref / np.maximum(lo, 1.0), 1.0 / max_gain, max_gain) for lo in lows]


def _pixel_plane_uv(view: dict[str, Any], grid: PlaneGrid, plane_h: float, U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """In-plane mm coordinates seen by the given photo pixels, (N, 2)."""
    x, y = pixels_to_normalized(U.ravel(), V.ravel(), view["sensor"])
    d = np.stack([x, y, np.ones_like(x)], axis=1) @ np.asarray(view["R_c"]).T
    dn = d @ grid.n
    dn = np.where(np.abs(dn) < 1e-6, 1e-6, dn)
    t = (plane_h - float((view["c_stl"] - grid.pivot) @ grid.n)) / dn
    return grid.to_uv(view["c_stl"] + d * np.where(t > 0, t, 1e6)[:, None])


def _pixel_lattice(view: dict[str, Any], step: int = 32) -> tuple[np.ndarray, np.ndarray, int, int]:
    w, h = int(view["sensor"]["width"]), int(view["sensor"]["height"])
    U, V = np.meshgrid(np.linspace(0.5, w - 0.5, w // step + 2), np.linspace(0.5, h - 0.5, h // step + 2))
    return U, V, w, h


def _upsample(field: np.ndarray, w: int, h: int) -> np.ndarray:
    """Lattice values (corners at the outer pixel centres) -> full photo resolution."""
    fy = np.linspace(0, field.shape[0] - 1, h, dtype=np.float32)
    fx = np.linspace(0, field.shape[1] - 1, w, dtype=np.float32)
    y0 = np.minimum(fy.astype(int), field.shape[0] - 2)
    x0 = np.minimum(fx.astype(int), field.shape[1] - 2)
    wx = (fx - x0)[None, :]
    wy = (fy - y0)[:, None]
    rows = field.astype(np.float32)
    rows = rows[:, x0] * (1 - wx) + rows[:, x0 + 1] * wx
    return rows[y0] * (1 - wy) + rows[y0 + 1] * wy


def _image_gain(view: dict[str, Any], grid: PlaneGrid, gain: np.ndarray, plane_h: float) -> np.ndarray:
    """Resample a plane-space gain field (H, W, 3) into the photo's pixel frame."""
    U, V, w, h = _pixel_lattice(view)
    uv = _pixel_plane_uv(view, grid, plane_h, U, V)
    px = [(uv[:, 1] - grid.lo[1]) * grid.res - 0.5, (uv[:, 0] - grid.lo[0]) * grid.res - 0.5]
    return np.stack(
        [_upsample(ndimage.map_coordinates(gain[..., k], px, order=1, mode="nearest").reshape(U.shape), w, h) for k in range(3)],
        axis=-1,
    )


def _offset_interpolator(rows: np.ndarray, grid: PlaneGrid, max_mm: float) -> RBFInterpolator | None:
    """Smooth in-plane offset field from tile measurements (y_px, x_px, dx, dy, conf)."""
    if len(rows) < 8:
        return None
    pts = np.stack([grid.lo[0] + rows[:, 1] / grid.res, grid.lo[1] + rows[:, 0] / grid.res], axis=1)
    return RBFInterpolator(pts, np.clip(rows[:, 2:4], -max_mm, max_mm), neighbors=min(24, len(rows)), smoothing=5.0, kernel="linear")


def _shift_photo(rgb: np.ndarray, view: dict[str, Any], grid: PlaneGrid, plane_h: float, field: Any, max_mm: float) -> np.ndarray:
    """Move the photo's content by the plane-space offset `field(uv_mm)` (cubic resampling, cloth area only)."""
    U, V, w, h = _pixel_lattice(view)
    uv = _pixel_plane_uv(view, grid, plane_h, U, V)
    uv_c = np.clip(uv, grid.lo, grid.hi)
    d = np.clip(field(uv_c), -max_mm, max_mm)

    def _pix(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        P = grid.pivot + q[:, :1] * grid.e1 + q[:, 1:] * grid.e2 + plane_h * grid.n
        u, v, _ = project_points_metashape(P, view["R_c"], view["c_stl"], view["sensor"])
        return u, v

    (u0, v0), (u1, v1) = _pix(uv_c), _pix(uv_c - d)
    du = _upsample((u1 - u0).reshape(U.shape), w, h)
    dv = _upsample((v1 - v0).reshape(U.shape), w, h)
    on = np.all((uv >= grid.lo - 5) & (uv <= grid.hi + 5), axis=1).reshape(U.shape)
    ys, xs = np.nonzero(on)
    y0, y1 = int(max(V[ys.min(), 0] - 33, 0)), int(min(V[ys.max(), 0] + 33, h))
    x0, x1 = int(max(U[0, xs.min()] - 33, 0)), int(min(U[0, xs.max()] + 33, w))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    coords = np.stack([yy + dv[y0:y1, x0:x1], xx + du[y0:y1, x0:x1]])
    out = rgb.copy()
    for k in range(3):
        out[y0:y1, x0:x1, k] = ndimage.map_coordinates(rgb[..., k], coords, order=3, mode="nearest", output=np.float32)
    return out


def even_photo_shading(
    verts: np.ndarray,
    cameras_json: Path,
    T_ms_to_stl: np.ndarray,
    thin_axis: np.ndarray,
    labels: list[str],
    out_dir: Path,
    sigma_mm: float = 12.0,
    min_cos: float = 0.9,
    min_change: float = 0.02,
    align: bool = True,
    max_shift_mm: float = 4.0,
    logger: logging.Logger | None = None,
    partial: set[str] | None = None,
) -> dict[str, Any]:
    """Write evened copies of the photos in `labels`. Returns {"photo_paths": {label: path}, "photos": [...]}."""
    log = logger or logging.getLogger(__name__)
    cams = json.loads(Path(cameras_json).read_text(encoding="utf-8"))
    views = _aligned_cameras(cams, np.asarray(T_ms_to_stl, dtype=np.float64))
    grid = PlaneGrid(verts, thin_axis, res_px_per_mm=1.0, cell_mm=2.0)
    if not views:
        return {"photo_paths": {}, "photos": [], "reason": "no_views"}
    side = 1.0 if np.median([float((v["c_stl"] - grid.pivot) @ grid.n) for v in views]) >= 0 else -1.0
    height, sup = grid.side_height_field(verts, side)
    sup = ndimage.binary_erosion(sup, iterations=3)  # keep the dark table out of the averages
    views = [v for v in views if float(-(v["R_c"][:, 2] @ grid.n) * side) >= min_cos]

    def _low(v: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
        with Image.open(v["cam"]["photo_path"]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        ch = [render_ortho(v, grid, height, sup, gray=rgb[..., k]) for k in range(3)]
        ok = ch[0][1] & sup
        if ok.sum() < (0.03 if v["label"] in (partial or ()) else 0.3) * sup.sum():
            return None
        return np.stack([smooth_masked(c[0], ok, sigma_mm * grid.res) for c in ch], axis=-1), ok

    with ThreadPoolExecutor(max_workers=4) as ex:
        pairs = [(v, lo) for v, lo in zip(views, ex.map(_low, views)) if lo is not None]
    if len(pairs) < 4:
        return {"photo_paths": {}, "photos": [], "reason": "too_few_views"}
    gains = gain_fields([lo for _, (lo, _) in pairs], [ok for _, (_, ok) in pairs])
    plane_h = float(np.median(height[sup]))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Local shifts of every sharp photo onto the first (sharpest) one that sees the whole sheet
    fields: dict[str, Any] = {}
    shifts: dict[str, dict[str, float]] = {}
    seen = {v["label"]: (v, float(ok.sum()) / max(float(sup.sum()), 1.0)) for v, (_, ok) in pairs}
    ref_label = next((lb for lb in labels if lb in seen and seen[lb][1] >= 0.97), None) if align else None
    if ref_label:
        fine = PlaneGrid(verts, thin_axis, res_px_per_mm=4.0, cell_mm=1.5)
        h_f, sup_f = fine.side_height_field(verts, side)
        sup_f = ndimage.binary_erosion(sup_f, iterations=12)
        A, ok_a = render_ortho(seen[ref_label][0], fine, h_f, sup_f)

        def _measure(lb: str) -> tuple[str, np.ndarray]:
            B, ok_b = render_ortho(seen[lb][0], fine, h_f, sup_f)
            rows = estimate_offset_field(
                A, B, ok_a & ok_b, fine.res, step_mm=12.0, search_mm=max_shift_mm, min_conf=0.35, min_texture_std=3.0
            )
            return lb, _reject_outliers(rows, fine.res)

        with ThreadPoolExecutor(max_workers=4) as ex:
            for lb, rows in ex.map(_measure, [lb for lb in labels if lb in seen and lb != ref_label]):
                shifts[lb] = _stats(rows)
                field = _offset_interpolator(rows, fine, max_shift_mm)
                if field is not None and shifts[lb].get("p90_mm", 0.0) >= 0.15:
                    fields[lb] = field

    def _write(item: tuple[dict[str, Any], np.ndarray, np.ndarray]) -> dict[str, Any] | None:
        v, g, ok = item
        if v["label"] not in labels:
            return None
        dev = float(np.percentile(np.abs(g[ok] - 1.0), 90))
        rep = {"label": v["label"], "shade_p90": round(dev, 4), "shift": shifts.get(v["label"]), "path": None}
        field = fields.get(v["label"])
        if dev >= min_change or field is not None:
            src = Path(v["cam"]["photo_path"])
            with Image.open(src) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
            if dev >= min_change:
                rgb = rgb * _image_gain(v, grid, g, plane_h)
            if field is not None:
                rgb = _shift_photo(rgb, v, grid, plane_h, field, max_shift_mm)
            dst = out_dir / f"{src.stem}.jpg"
            Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8)).save(dst, quality=97, subsampling=0)
            rep["path"] = str(dst.resolve())
        return rep

    with ThreadPoolExecutor(max_workers=3) as ex:
        photos = [r for r in ex.map(_write, zip([v for v, _ in pairs], gains, [ok for _, (_, ok) in pairs])) if r]
    paths = {r["label"]: r["path"] for r in photos if r["path"]}
    log.info(
        "Sharp photos evened: %d/%d (shade ref = median of %d, position ref = %s) | %s",
        len(paths), len(labels), len(pairs), ref_label,
        ", ".join(f"{r['label']} {r['shade_p90'] * 100:.0f}% {(r['shift'] or {}).get('p90_mm', 0.0):.1f}mm" for r in photos),
    )
    return {"photo_paths": paths, "photos": photos, "position_ref": ref_label}
