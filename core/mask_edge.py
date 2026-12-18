"""Mask edge calibration: where is the object's real edge relative to the mask boundary?

AI masks are often a little tight or loose (guided filter / erode): on 6855KL1014 the masks sit
~2 px inside the photo edge on every camera. Silhouette metrics (M1) and the silhouette pose
refinement (P1a) treat the mask boundary as the object outline, so a uniformly tight mask reads
as "STL 2 px too big" and P1a would shrink / shift a correct pose to fit it.

`estimate_mask_edge_offset` measures, along the mask normal at sampled boundary points, where the
photo's luminance step is strongest (sub-pixel). The result is independent of the STL / pose:
offset > 0 = the real edge lies OUTSIDE the mask (mask too tight) by that many full-res px.
`register_offsets` makes `multipose_consistency.mask_sd` move the boundary by that amount.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None

# str(mask_path) -> offset in full-res px (+ = grow the mask outward)
MASK_EDGE_OFFSET_PX: dict[str, float] = {}


def estimate_mask_edge_offset(
    photo: Path, mask: Path, samples: int = 2500, search_px: float = 8.0, min_step: float = 4.0, seed: int = 0
) -> dict[str, Any]:
    with Image.open(mask) as mi:
        m_full = np.asarray(ImageOps.exif_transpose(mi).convert("L")) > 127
    ys, xs = np.nonzero(m_full)
    if len(xs) < 1000:
        return {"offset_px": None, "n": 0}
    pad = int(search_px) + 12
    y0, y1 = max(0, ys.min() - pad), min(m_full.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(m_full.shape[1], xs.max() + pad + 1)
    m = m_full[y0:y1, x0:x1]
    with Image.open(photo) as pi:
        pi = ImageOps.exif_transpose(pi)
        if pi.size != (m_full.shape[1], m_full.shape[0]):
            return {"offset_px": None, "n": 0, "reason": "photo/mask size differ"}
        g = np.asarray(pi.crop((x0, y0, x1, y1)).convert("L"), dtype=np.float32)
    g = ndimage.gaussian_filter(g, 0.8)
    sd = ndimage.distance_transform_edt(m) - ndimage.distance_transform_edt(~m)
    gy, gx = np.gradient(ndimage.gaussian_filter(sd, 2.0))
    nn = np.hypot(gx, gy) + 1e-9
    nx, ny = gx / nn, gy / nn  # inward normal
    edge = np.argwhere(m & ~ndimage.binary_erosion(m))
    if len(edge) < 50:
        return {"offset_px": None, "n": 0}
    rng = np.random.default_rng(seed)
    edge = edge[rng.choice(len(edge), size=min(samples, len(edge)), replace=False)]
    step = 0.25
    offs = np.arange(-search_px, search_px + step / 2, step)
    yy, xx = edge[:, 0].astype(np.float64), edge[:, 1].astype(np.float64)
    py = yy[:, None] + offs[None, :] * ny[edge[:, 0], edge[:, 1]][:, None]
    px = xx[:, None] + offs[None, :] * nx[edge[:, 0], edge[:, 1]][:, None]
    prof = ndimage.map_coordinates(g, [py.ravel(), px.ravel()], order=1).reshape(py.shape)
    d = np.abs(np.gradient(prof, step, axis=1))
    k = np.argmax(d, axis=1)
    strong = d[np.arange(len(k)), k] >= min_step
    ok = strong & (k > 0) & (k < len(offs) - 1)
    if ok.sum() < 100:
        return {"offset_px": None, "n": int(ok.sum())}
    i = np.arange(len(k))[ok]
    a, b, c = d[i, k[ok] - 1], d[i, k[ok]], d[i, k[ok] + 1]
    den = a - 2 * b + c
    sub = np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / den, 0.0)
    peak = offs[k[ok]] + np.clip(sub, -0.5, 0.5) * step
    # boundary pixel centres are 0.5 px inside the mask boundary (mask_signed_distance convention)
    edge_from_boundary = peak + 0.5  # + = real edge inside mask boundary
    off = -float(np.median(edge_from_boundary))
    return {
        "offset_px": off,
        "n": int(ok.sum()),
        "iqr_px": float(np.subtract(*np.percentile(edge_from_boundary, [75, 25]))),
    }


def calibrate_views(views: Iterable[Any], max_abs_px: float = 6.0, logger: Any = None) -> dict[str, Any]:
    """Estimate + register the offset of every view's mask. Unreliable cameras get the median."""
    per: dict[str, float] = {}
    raw: dict[str, dict[str, Any]] = {}
    vlist = [v for v in views if getattr(v, "mask_path", None) and getattr(v, "photo_path", None)]
    for v in vlist:
        try:
            r = estimate_mask_edge_offset(Path(v.photo_path), Path(v.mask_path))
        except Exception as exc:
            r = {"offset_px": None, "error": str(exc)}
        raw[v.label] = r
        if r.get("offset_px") is not None and abs(r["offset_px"]) <= max_abs_px and r.get("iqr_px", 99) <= 3.0:
            per[v.label] = float(r["offset_px"])
    if not per:
        return {"applied": False, "reason": "no reliable edge measurement"}
    med = float(np.median(list(per.values())))
    for v in vlist:
        MASK_EDGE_OFFSET_PX[str(v.mask_path)] = per.get(v.label, med)
    _clear_sd_cache()
    info = {
        "applied": True,
        "median_offset_px": round(med, 3),
        "p10_p90_px": [round(float(np.percentile(list(per.values()), q)), 3) for q in (10, 90)],
        "cameras": len(vlist),
        "measured": len(per),
    }
    if logger:
        logger.info(
            "Mask edge calibration: real edge %+.2f px outside the mask boundary (median over %d/%d cameras, p10..p90 %s)",
            med, len(per), len(vlist), info["p10_p90_px"],
        )
    return info


def offset_for(mask_path: Any) -> float:
    return float(MASK_EDGE_OFFSET_PX.get(str(mask_path), 0.0))


def reset() -> None:
    MASK_EDGE_OFFSET_PX.clear()
    _clear_sd_cache()


def _clear_sd_cache() -> None:
    try:
        from core import multipose_consistency as mc

        mc._MASK_SD_CACHE.clear()
    except Exception:
        pass
