"""Matching masks for rigid photo-only objects shot on a dotted turntable (mug 7075/KL.1234).

Used ONLY for matching. The first pose also keeps the small bright dots stuck on the turntable (they
turn with the object, so they tie the straight-down photos to the side rings); every other pose keeps
the object only, otherwise the same dots would glue two different flips together. The rest of the
backdrop stays hidden: it does not turn, or it mirrors the object.
"""

from __future__ import annotations

import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

_WORK_W = 1500  # dot detection width in px


def _link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _masks_by_photo(masks_dir: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for m in Path(masks_dir).iterdir():
        if m.is_file():
            stem = m.stem
            out[stem[:-5] if stem.lower().endswith(("_mask", "-mask")) else stem] = m
    return out


def detect_dots(rgb: np.ndarray, obj: np.ndarray, min_contrast: float = 35.0,
                dark: bool = False) -> tuple[np.ndarray, int]:
    """Small, compact, neutral blobs outside the object, not touching the frame edge: bright ones on a
    dark table, or (`dark`) dark ones / rings on a white table."""
    h, w = obj.shape
    # min channel: coloured LEDs stay dark; max channel for dark dots: coloured spots stay bright
    g = (rgb.max(axis=2) if dark else rgb.min(axis=2)).astype(np.float32)
    bg = ndimage.median_filter(g[::3, ::3], 15).repeat(3, 0).repeat(3, 1)[:h, :w]
    cand = ((bg - g if dark else g - bg) > min_contrast) & ~ndimage.binary_dilation(obj, iterations=12)
    if dark:
        cand &= bg > 120  # the table is white; the black base under it carries no dots
        cand = ndimage.binary_fill_holes(cand)  # rings with a white centre
    lab, _ = ndimage.label(cand)
    keep = np.zeros_like(cand)
    n = 0
    for i, s in enumerate(ndimage.find_objects(lab), 1):
        bh, bw = s[0].stop - s[0].start, s[1].stop - s[1].start
        if max(bh, bw) > 0.03 * w or s[0].start == 0 or s[1].start == 0 or s[0].stop >= h or s[1].stop >= w:
            continue
        comp = lab[s] == i
        area = int(comp.sum())
        if area < 6 or area < 0.45 * bh * bw:
            continue
        if dark:  # white table all around, else it is a piece of the table's shadowed rim
            pad = 4 + max(bh, bw) // 3
            y0, x0 = max(0, s[0].start - pad), max(0, s[1].start - pad)
            box = g[y0:s[0].stop + pad, x0:s[1].stop + pad]
            around = ~ndimage.binary_dilation(lab[y0:s[0].stop + pad, x0:s[1].stop + pad] == i, iterations=2)
            if (box[around] < 0.75 * bg[s].max()).mean() > 0.04:
                continue
        keep[s] |= comp
        n += 1
    return ndimage.binary_dilation(keep, iterations=6), n


def build_dot_match_masks(jspec: dict[str, Any], out_dir: Path, min_dots: int = 5,
                          logger: logging.Logger | None = None) -> Path | None:
    """Matching masks for a joint spec; None when the turntable has no usable dots."""
    photos = {p.stem: p for p in Path(jspec["photos_dir"]).iterdir() if p.is_file()}
    masks = _masks_by_photo(jspec["masks_dir"])
    members: dict[str, str] = jspec["members"]
    first = next(iter(members.values()))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    def count(stem: str, dark: bool) -> tuple[np.ndarray, int]:
        m = Image.open(masks[stem]).convert("L")
        im = Image.open(photos[stem])
        size = (_WORK_W, max(1, round(_WORK_W * im.height / im.width)))
        im.draft("RGB", size)
        return detect_dots(np.asarray(im.convert("RGB").resize(size)), np.asarray(m.resize(size)) > 127, dark=dark)

    # White table with dark dots, or dark table with bright ones: ask a few photos
    probe = [s for s in members if members[s] == first and s in masks and s in photos]
    probe = probe[:: max(1, len(probe) // 8)]
    dark = bool(probe) and float(np.median([count(s, True)[1] for s in probe])) >= min_dots

    def one(stem: str) -> int | None:
        mp = masks[stem]
        dst = out_dir / f"{stem}_mask.png"
        if members[stem] != first:
            _link(mp, dst) if mp.suffix.lower() == ".png" else Image.open(mp).convert("L").save(dst)
            return None
        m = Image.open(mp).convert("L")
        dots, n = count(stem, dark)
        big = Image.fromarray((dots * 255).astype(np.uint8)).resize(m.size, Image.NEAREST)
        Image.fromarray(np.maximum(np.asarray(m), np.asarray(big))).save(dst, compress_level=1)
        return n

    with ThreadPoolExecutor(6) as ex:
        counts = [c for c in ex.map(one, [s for s in members if s in masks and s in photos]) if c is not None]
    med = float(np.median(counts)) if counts else 0.0
    if logger:
        logger.info("Turntable dots (%s): median %.0f per photo in pose %s (%d photos)%s",
                    "dark" if dark else "bright", med, first, len(counts),
                    "" if med >= min_dots else " -> too few, matching on the object only")
    return out_dir if med >= min_dots else None
