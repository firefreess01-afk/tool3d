"""Object-only photo sharpness, to keep out-of-focus / shaken photos out of the texture.

Mosaic blending picks, per face, the camera with the best angle/resolution, not the sharpest one,
so one soft photo can paint a soft patch. The object may cover only a few % of a 24 MP frame, so
the score is measured on the mask's bounding box at full resolution (a whole-frame thumbnail
would only see the background):

    score = variance of the Laplacian of luminance, inside the mask eroded away from the
            silhouette edge (the object/background step is not texture detail)

A camera is "soft" when its score < ratio * median of all cameras (same lens, same session).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None


def masked_sharpness(photo: Path, mask: Path, max_edge: int = 2500, erode_frac: float = 0.04) -> float | None:
    with Image.open(mask) as mi:
        m = np.asarray(ImageOps.exif_transpose(mi).convert("L")) > 127
    ys, xs = np.nonzero(m)
    if len(xs) < 400:
        return None
    pad = int(0.02 * max(m.shape))
    x0, x1 = max(0, xs.min() - pad), min(m.shape[1], xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(m.shape[0], ys.max() + pad + 1)
    with Image.open(photo) as pi:
        pi = ImageOps.exif_transpose(pi)
        if pi.size != (m.shape[1], m.shape[0]):
            return None
        crop = pi.crop((x0, y0, x1, y1)).convert("L")
    mc = m[y0:y1, x0:x1]
    long_edge = max(crop.size)
    if long_edge > max_edge:
        s = max_edge / long_edge
        size = (max(1, round(crop.size[0] * s)), max(1, round(crop.size[1] * s)))
        crop = crop.resize(size, Image.Resampling.BOX)
        mc = np.asarray(Image.fromarray(mc.astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST)) > 127
    a = np.asarray(crop, dtype=np.float32)
    lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4.0 * a[1:-1, 1:-1]
    it = max(2, int(erode_frac * min(mc.shape)))
    inner = ndimage.binary_erosion(mc, iterations=it)[1:-1, 1:-1]
    if inner.sum() < 200:
        inner = mc[1:-1, 1:-1]
    return float(np.var(lap[inner]))


def score_cameras(views: Iterable[Any]) -> dict[str, float]:
    """`views`: objects or dicts with label, photo_path, mask_path (cameras.json cameras work)."""
    out: dict[str, float] = {}
    for v in views:
        get = v.get if isinstance(v, dict) else (lambda k, _v=v: getattr(_v, k, None))
        ph, mk = get("photo_path"), get("mask_path")
        if not ph or not mk or not Path(ph).is_file() or not Path(mk).is_file():
            continue
        try:
            s = masked_sharpness(Path(ph), Path(mk))
        except Exception:
            s = None
        if s is not None:
            out[str(get("label"))] = s
    return out


def coverage_safe_soft_cameras(
    stl_path: Path,
    cameras_json: Path,
    T_ms_to_stl: np.ndarray,
    scores: dict[str, float],
    ratio: float = 0.5,
    min_sharp_views: int = 2,
    min_cos: float = 0.35,
    keep_if_needed_frac: float = 0.01,
    n_points: int = 30000,
    exclude: Iterable[str] = (),
) -> tuple[list[str], dict[str, Any]]:
    """Drop a soft camera only where it is redundant.

    Soft = score < ratio x median. A soft camera is dropped from texturing when no more than
    `keep_if_needed_frac` of the STL points it sees (cos > 0.1) lack `min_sharp_views` sharp cameras
    seeing them at cos > `min_cos`. Otherwise it is kept: a soft photo is better than a hole or a
    grazing-angle smear. Cameras in `exclude` (already rejected) count as neither.
    """
    from core.multipose_consistency import _project_visible, load_stl, load_views, sample_surface, stl_raycaster

    excl = set(exclude)
    views = [v for v in load_views(cameras_json) if v.label not in excl and v.label in scores]
    if len(views) < 8:
        return [], {"reason": "too few scored cameras"}
    med = float(np.median([scores[v.label] for v in views]))
    thr = ratio * med
    soft = {v.label for v in views if scores[v.label] < thr}
    if not soft:
        return [], {"median": round(med, 2), "threshold": round(thr, 2), "soft": 0, "dropped": 0}

    V, F = load_stl(stl_path)
    rc = stl_raycaster(V, F)
    pts, nrm = sample_surface(V, F, n_points)
    diag = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))
    T = np.asarray(T_ms_to_stl, dtype=np.float64)
    sharp_count = np.zeros(len(pts), dtype=np.int32)
    seen_by: dict[str, np.ndarray] = {}
    for v in views:
        idx, _, cosv, _ = _project_visible(rc, pts, nrm, v, T, 0.1, 0.004 * diag)
        if v.label in soft:
            seen_by[v.label] = idx
        else:
            sharp_count[idx[cosv > min_cos]] += 1
    dropped, kept = [], {}
    for lbl in sorted(soft, key=lambda k: scores[k]):
        idx = seen_by.get(lbl, np.empty(0, dtype=np.int64))
        need = float(np.mean(sharp_count[idx] < min_sharp_views)) if len(idx) else 0.0
        if need <= keep_if_needed_frac:
            dropped.append(lbl)
        else:
            kept[lbl] = round(need, 3)
    uncovered = float(np.mean(sharp_count < min_sharp_views))
    return dropped, {
        "median": round(med, 2), "threshold": round(thr, 2), "ratio": ratio, "cameras": len(views),
        "soft": len(soft), "dropped": len(dropped), "kept_needed": kept,
        "surface_lacking_sharp_views": round(uncovered, 4),
        "scores_rel": {k: round(scores[k] / med, 3) for k in sorted(soft, key=lambda k: scores[k])},
    }


def soft_cameras(scores: dict[str, float], ratio: float = 0.5, max_fraction: float = 0.2) -> tuple[list[str], dict[str, Any]]:
    """Cameras below `ratio` x median; never more than `max_fraction` of them (the softest)."""
    if len(scores) < 8 or ratio <= 0:
        return [], {"reason": "too few cameras" if len(scores) < 8 else "off"}
    vals = np.array(list(scores.values()), dtype=np.float64)
    med = float(np.median(vals))
    thr = ratio * med
    soft = sorted((k for k, v in scores.items() if v < thr), key=lambda k: scores[k])
    cap = max(1, int(max_fraction * len(scores)))
    capped = len(soft) > cap
    soft = soft[:cap]
    return soft, {"median": round(med, 2), "threshold": round(thr, 2), "ratio": ratio, "flagged": len(soft),
                  "cameras": len(scores), "capped": capped,
                  "scores_rel": {k: round(scores[k] / med, 3) for k in soft}}
