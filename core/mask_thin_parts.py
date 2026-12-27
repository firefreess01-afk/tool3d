"""Give back thin dark parts that background-removal AI cuts off (6700-kl859: the end plate of a hook,
seen edge-on, is 6 px wide and was missing in ~20 of 294 masks - a silhouette hull then loses it).

Only for dark objects on a bright backdrop. A part comes back when it is as dark as the object, thin,
and sticks OUT of the mask: a contact shadow also touches the mask, but lies along it.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from core.align_masks import _link, _masks_by_photo


def thin_dark_parts(rgb: np.ndarray, mask: np.ndarray, min_reach: int = 18, max_width: int = 26) -> np.ndarray:
    """Pixels to add to `mask` (bool, same size as rgb)."""
    out = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return out
    pad = 200
    y0, x0 = max(0, ys.min() - pad), max(0, xs.min() - pad)
    sl = (slice(y0, ys.max() + pad), slice(x0, xs.max() + pad))
    m, g = mask[sl], rgb[sl].max(axis=2).astype(np.float32)
    f = 8  # backdrop brightness nearby, not lowered by the object itself
    bg = ndimage.maximum_filter(ndimage.median_filter(g[::f, ::f], 5), 9)
    bg = np.repeat(np.repeat(bg, f, 0), f, 1)[: g.shape[0], : g.shape[1]]
    if np.median(bg) < 120:
        return out
    dark = ndimage.gaussian_filter(g, 0.8) < 0.66 * bg
    wide = ndimage.binary_dilation(ndimage.binary_opening(dark & ~m, iterations=max_width // 2), iterations=max_width // 2 + 2)
    cand = dark & ~m & ~wide
    near = ndimage.binary_dilation(m, iterations=3)
    lab, n = ndimage.label(cand | (near & dark & ~m), np.ones((3, 3)))
    if n == 0:
        return out
    dist = ndimage.distance_transform_edt(~m)
    idx = np.arange(1, n + 1)
    reach = ndimage.maximum(dist, lab, idx)
    touch = ndimage.sum(near, lab, idx) / 3.0  # length of the contact line
    keep = [i for i, r, t in zip(idx, reach, touch) if r >= min_reach and 0 < t <= 1.2 * r + max_width]
    if keep:
        out[sl] = ndimage.binary_dilation(np.isin(lab, keep), iterations=1) & ~m
    return out


def restore_thin_parts(photos_dir: Path, masks_dir: Path, out_dir: Path, workers: int = 6,
                       logger: logging.Logger | None = None) -> tuple[Path, dict[str, int]]:
    """Copy of `masks_dir` with the thin parts added; {photo: pixels added}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    photos = {p.stem: p for p in Path(photos_dir).iterdir() if p.is_file()}

    def one(item: tuple[str, Path]) -> tuple[str, int]:
        stem, mp = item
        dst = out_dir / mp.name
        dst.unlink(missing_ok=True)
        if stem in photos:
            im = Image.open(mp)
            m = np.asarray(im.convert("L")) > 127
            rgb = np.asarray(Image.open(photos[stem]).convert("RGB"))
            if rgb.shape[:2] == m.shape:
                add = thin_dark_parts(rgb, m)
                if add.any():
                    Image.fromarray(((m | add) * 255).astype(np.uint8)).save(dst.with_suffix(".png"), compress_level=1)
                    return stem, int(add.sum())
        _link(mp, dst)
        return stem, 0

    with ThreadPoolExecutor(workers) as ex:
        added = {s: n for s, n in ex.map(one, sorted(_masks_by_photo(masks_dir).items())) if n}
    if logger:
        logger.info("Thin parts given back to %d masks: %s", len(added), ", ".join(sorted(added)[:15]) or "none")
    return out_dir, added
