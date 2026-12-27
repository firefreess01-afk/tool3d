"""Which part of which photo may paint the texture: focus masks + one brightness per photo (rigid objects with STL).

Deep objects (basket 181m-32, bowls, pots) do not fit in the depth of field: a photo focused on the near rim
shows the inside blurred. Metashape prefers the closest, most frontal photo, sharp or not, and its own
`out_of_focus_filter` changed nothing on such photos. Dropping whole photos (core/photo_sharpness.py) would lose
the sharp rim, so the blurred AREA of each photo is masked instead:

  1. Every photo is cut into ~150 x 100 blocks. A ray through each block finds the surface cell it looks at
     (position + facing side, so the inside and outside of a thin wall stay apart).
  2. Block sharpness (fine band-pass energy inside the mask, sensor noise removed) is compared with the sharpest
     photos of the same cell. Below `min_ratio` of them = out of focus there.
  3. A cell never loses its best photo, and cells without visible detail (plain glaze) are never judged.

The same blocks give one brightness factor per photo (+ white balance limited to +-4 %, the project's colour
rule), solved from cells seen by several photos: photos taken with other exposure settings or light no longer
leave patches. Originals are never changed; masks and photo copies go to `work/<pose>/`.
"""

from __future__ import annotations

import json
import logging
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None
BLOCKS_ACROSS = 150


# ---------------------------------------------------------------- measuring one photo
def white_background(rgb: np.ndarray, mask: np.ndarray, grow_px: int = 4) -> np.ndarray:
    """Studio white seen through the weave (bright, almost no colour), inside the object mask."""
    q = rgb.astype(np.int16)
    lo, hi = q.min(2), q.max(2)
    return ndimage.binary_dilation((lo > 105) & ((hi - lo) < 0.30 * hi) & mask, iterations=grow_px) & mask


def _blocks(a: np.ndarray, b: int) -> np.ndarray:
    h, w = a.shape[0] // b, a.shape[1] // b
    return a[: h * b, : w * b].reshape(h, b, w, b, *a.shape[2:]).sum(axis=(1, 3), dtype=np.float64)


def block_stats(rgb: np.ndarray, mask: np.ndarray, b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(sharpness, mean RGB, masked share) per block. Sharpness = fine band-pass RMS over 3x3 blocks, minus noise."""
    grey = rgb.astype(np.float32) @ np.array([0.30, 0.59, 0.11], np.float32)
    band = ndimage.gaussian_filter(grey, 1.0, truncate=3) - ndimage.gaussian_filter(grey, 2.2, truncate=3)
    band *= band
    # Sensor noise: the calmest blocks of the frame (studio backdrop, blurred parts).
    noise = float(np.percentile(_blocks(band, b), 5)) / (b * b)
    n = _blocks(mask.astype(np.float32), b)
    e = _blocks(np.where(mask, band, 0), b)
    n3, e3 = ndimage.uniform_filter(n, 3), ndimage.uniform_filter(e, 3)
    sharp = np.sqrt(np.maximum(e3 / np.maximum(n3, 1.0) - noise, 0.0))
    colour = _blocks(rgb.astype(np.float32) * mask[..., None], b) / np.maximum(n, 1.0)[..., None]
    return sharp, colour, n / (b * b)


# ---------------------------------------------------------------- comparing photos
def _group_percentile(cell: np.ndarray, val: np.ndarray, q: float, n_cells: int) -> tuple[np.ndarray, np.ndarray]:
    """Percentile of `val` and count per cell id (0..n_cells-1); NaN where empty."""
    o = np.lexsort((val, cell))
    c, v = cell[o], val[o]
    n = np.bincount(c, minlength=n_cells)
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    out = np.full(n_cells, np.nan)
    has = n > 0
    out[has] = v[start[has] + np.minimum((n[has] * q).astype(int), n[has] - 1)]
    return out, n


def blurred_blocks(
    sharp: list[np.ndarray], cells: list[np.ndarray], min_ratio: float = 0.55, min_views: int = 4, min_detail: float = 1.0
) -> list[np.ndarray]:
    """Per photo: True where the block is out of focus against the best photos of the same surface cell.
    `cells` holds a cell id per block, -1 where the photo does not show the object."""
    all_c = np.concatenate([c[c >= 0] for c in cells])
    n_cells = int(all_c.max()) + 1 if len(all_c) else 0
    if not n_cells:
        return [np.zeros(c.shape, bool) for c in cells]
    ref, _ = _group_percentile(all_c, np.concatenate([s[c >= 0] for s, c in zip(sharp, cells)]), 0.9, n_cells)
    n = np.zeros(n_cells, int)  # photos, not blocks, that see the cell
    for c in cells:
        n[np.unique(c[c >= 0])] += 1
    # Few photos, or nothing to see even in the best one: cannot judge.
    ref[(n < min_views) | (ref < min_detail)] = np.nan
    ratios, bad = [], []
    for s, c in zip(sharp, cells):
        r = np.where(c >= 0, s / ref[np.maximum(c, 0)], np.nan)
        # Focus changes slowly over the photo; the texture of single blocks does not.
        pad = np.pad(r, 2, constant_values=np.nan)
        win = np.lib.stride_tricks.sliding_window_view(pad, (5, 5)).reshape(*r.shape, 25)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # blocks off the object: all NaN
            m = np.nanmedian(win, axis=-1)
        ratios.append(m)
        bad.append((c >= 0) & np.isfinite(r) & (m < min_ratio))
    # A cell keeps its best view, whatever the smoothing said.
    kept = np.bincount(np.concatenate([c[(c >= 0) & ~b] for c, b in zip(cells, bad)]), minlength=n_cells)
    best = np.zeros(n_cells)
    for m, c in zip(ratios, cells):
        k = (c >= 0) & np.isfinite(m)
        np.maximum.at(best, c[k], m[k])
    return [b & ~((kept[np.maximum(c, 0)] == 0) & (m >= 0.9 * best[np.maximum(c, 0)])) for b, c, m in zip(bad, cells, ratios)]


def photo_gains(
    colour: list[np.ndarray], cells: list[np.ndarray], use: list[np.ndarray], max_gain: float = 1.4, max_wb: float = 0.04, iters: int = 25
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """(gain, wb_rgb) to multiply each photo with, so that cells seen by several photos agree."""
    n_ph = len(colour)
    ph, ce, y = [], [], []
    for i, (rgb, c, u) in enumerate(zip(colour, cells, use)):
        k = u & (c >= 0) & (rgb.min(-1) > 3) & (rgb.max(-1) < 250)
        ph.append(np.full(int(k.sum()), i))
        ce.append(c[k])
        y.append(np.log(rgb[k]))
    ph, ce, y = np.concatenate(ph), np.concatenate(ce), np.concatenate(y)
    if len(ph) == 0:
        return np.ones(n_ph), np.ones((n_ph, 3)), {}
    # One value per (photo, cell).
    key, inv = np.unique(ph.astype(np.int64) * (int(ce.max()) + 1) + ce, return_inverse=True)
    cnt = np.bincount(inv)
    y = np.stack([np.bincount(inv, y[:, k]) / cnt for k in range(3)], 1)
    ph, ce = key // (int(ce.max()) + 1), np.unique(key % (int(ce.max()) + 1), return_inverse=True)[1]
    n_ce = int(ce.max()) + 1
    lum = y @ np.array([0.30, 0.59, 0.11])
    seen = np.bincount(ph, minlength=n_ph) >= 8

    def solve(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = np.zeros(n_ph)
        base = np.zeros(n_ce)
        for _ in range(iters):
            base = _group_percentile(ce, v - g[ph], 0.5, n_ce)[0]
            g = np.where(seen, np.nan_to_num(_group_percentile(ph, v - base[ce], 0.5, n_ph)[0]), 0.0)
            g -= np.median(g[seen]) if seen.any() else 0.0
        return g, base

    g, base = solve(lum)
    before = lum - _group_percentile(ce, lum, 0.5, n_ce)[0][ce]
    tint = np.stack([solve(y[:, k] - lum)[0] for k in range(3)], 1)
    wb = np.exp(-(tint - tint.mean(1, keepdims=True)))
    info = {"spread_before": round(float(before.std()), 4), "spread_after": round(float((lum - g[ph] - base[ce]).std()), 4)}
    return np.clip(np.exp(-g), 1 / max_gain, max_gain), np.clip(wb, 1 - max_wb, 1 + max_wb), info


# ---------------------------------------------------------------- driver
def prepare_texture_photos(
    pose_results: list[dict[str, Any]],
    stl_path: Path,
    focus: bool,
    even: bool,
    weave_gaps: bool = False,
    min_ratio: float = 0.55,
    workers: int = 6,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Writes `work/<pose>/masks_focus` and `work/<pose>/photos_even`, and points each pose result at them
    (`texture_masks_dir`, `photo_map`). Only texturing uses them; alignment is finished by then."""
    from core.multipose_consistency import load_stl, stl_raycaster
    from core.pose_exposure import apply_to_image
    from core.raycast_camera import pixels_to_normalized

    V, F = load_stl(Path(stl_path))
    rc = stl_raycaster(V, F)
    cell_mm = float(np.linalg.norm(V.max(0) - V.min(0))) / 60.0
    origin = V.min(0) - 2 * cell_mm
    jobs: list[dict[str, Any]] = []
    for pr in pose_results:
        data = json.loads(Path(pr["cameras_json"]).read_text(encoding="utf-8"))
        T = np.load(str(pr["T_ms_to_stl_path"]))
        k = np.cbrt(np.linalg.det(T[:3, :3]))
        bad = set(((pr.get("reg_metrics") or {}).get("silhouette_audit") or {}).get("bad_cameras", []) or [])
        masks = {p.stem.lower(): p for p in Path(pr["eroded_masks_dir"]).glob("*") if p.is_file()} if pr.get("eroded_masks_dir") else {}
        photo_map = {str(a).lower(): b for a, b in (pr.get("photo_map") or {}).items()}
        for c in data["cameras"]:
            if not c.get("transform_c2w") or c["label"] in bad or not c.get("photo_path"):
                continue
            src = Path(c["photo_path"]).resolve()
            mk = masks.get(f"{src.stem.lower()}_mask") or masks.get(src.stem.lower()) or (Path(c["mask_path"]) if c.get("mask_path") else None)
            if mk is None or not Path(mk).is_file():
                continue
            q = np.array(c["transform_c2w"], float).reshape(4, 4)
            jobs.append({
                "pr": pr, "label": c["label"], "src": src, "photo": Path(photo_map.get(str(src).lower(), src)), "mask": Path(mk),
                "sensor": data["sensors"][str(c["sensor_key"])], "R": T[:3, :3] / k @ q[:3, :3], "o": (T @ np.r_[q[:3, 3], 1.0])[:3],
            })
    if len(jobs) < 4:
        return {"applied": False, "reason": "too few cameras with masks"}

    def load_mask(j: dict[str, Any], size: tuple[int, int]) -> np.ndarray:
        with Image.open(j["mask"]) as im:
            return np.asarray(im.convert("L").resize(size, Image.Resampling.NEAREST)) > 127

    def measure(j: dict[str, Any]) -> dict[str, Any]:
        with Image.open(j["photo"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        h, w = rgb.shape[:2]
        b = max(8, max(h, w) // BLOCKS_ACROSS)
        m = load_mask(j, (w, h))
        # Only the blocks around the object (plus a rim of backdrop, for the noise level).
        ys, xs = np.nonzero(m[::b, ::b])
        if len(ys) == 0:
            y0, y1, x0, x1 = 0, 3, 0, 3
        else:
            y0, y1, x0, x1 = max(ys.min() - 2, 0), min(ys.max() + 3, h // b), max(xs.min() - 2, 0), min(xs.max() + 3, w // b)
        win = (slice(y0 * b, y1 * b), slice(x0 * b, x1 * b))
        rgb, m = rgb[win], m[win]
        if weave_gaps:
            m = m & ~white_background(rgb, m)
        sharp, colour, share = block_stats(rgb, m, b)
        nh, nw = share.shape
        sen = {**j["sensor"]}
        # Block centres of a frame cropped to whole blocks, in full-resolution pixels.

        s = float(sen["width"]) / w
        u, v = np.meshgrid((np.arange(x0, x1) + 0.5) * b * s, (np.arange(y0, y1) + 0.5) * b * s)
        x, y = pixels_to_normalized(u.ravel(), v.ravel(), sen)
        d = np.stack([x, y, np.ones_like(x)], 1)
        d = d / np.linalg.norm(d, axis=1, keepdims=True) @ j["R"].T
        hit = rc.cast(np.broadcast_to(j["o"], d.shape), d)
        ok = np.isfinite(hit["t_hit"]) & (share.ravel() > 0.2)
        P = j["o"] + d * np.where(ok, hit["t_hit"], 0.0)[:, None]
        n = hit["primitive_normals"] * np.where((hit["primitive_normals"] * d).sum(1) > 0, -1.0, 1.0)[:, None]
        n = np.where(ok[:, None], n, 0.0).reshape(nh, nw, 3)
        n = np.stack([ndimage.uniform_filter(n[..., a], 5) for a in range(3)], -1).reshape(-1, 3)  # over the weave relief
        ax = np.abs(n).argmax(1)
        side = ax * 2 + (n[np.arange(len(n)), ax] > 0)
        g = np.floor((P - origin) / cell_mm).astype(np.int64).clip(0, 127)
        cell = np.where(ok, (((g[:, 0] * 128 + g[:, 1]) * 128) + g[:, 2]) * 6 + side, -1).reshape(nh, nw)
        return {"sharp": sharp, "colour": colour, "cell": cell, "b": b, "size": (w, h), "win": win, "mask": np.packbits(m)}

    with ThreadPoolExecutor(workers) as ex:
        meas = list(ex.map(measure, jobs))
    ids = np.unique(np.concatenate([m["cell"].ravel() for m in meas]))
    ids = ids[ids >= 0]
    cells = [np.where(m["cell"] >= 0, np.searchsorted(ids, np.maximum(m["cell"], 0)), -1) for m in meas]
    sharp = [m["sharp"] for m in meas]
    bad = blurred_blocks(sharp, cells, min_ratio=min_ratio) if focus else [np.zeros(c.shape, bool) for c in cells]
    share = [float(b.sum() / max((c >= 0).sum(), 1)) for b, c in zip(bad, cells)]
    info: dict[str, Any] = {"applied": True, "photos": len(jobs), "cells": int(len(ids)), "cell_mm": round(cell_mm, 2)}
    if focus:
        info["photos_over_30pct_blurred"] = int(np.sum(np.array(share) > 0.3))
        info["blurred_share"] = {j["label"]: round(s, 3) for j, s in zip(jobs, share) if s > 0.05}
    gain, wb = np.ones(len(jobs)), np.ones((len(jobs), 3))
    if even:
        gain, wb, g_info = photo_gains([m["colour"] for m in meas], cells, [~b for b in bad])
        info["even"] = {**g_info, "gain_p5_p95": [round(float(x), 3) for x in np.percentile(gain, [5, 95])]}

    def write(a: tuple[dict[str, Any], dict[str, Any], np.ndarray, float, np.ndarray]) -> tuple[str, str, str] | None:
        j, m, bd, g, w3 = a
        wd = Path(j["pr"]["work_dir"])
        if focus or weave_gaps:
            w, h = m["size"]
            mk = np.zeros((h, w), bool)
            up = np.kron(bd, np.ones((m["b"], m["b"]), bool))
            mk[m["win"]] = np.unpackbits(m["mask"], count=up.size).astype(bool).reshape(up.shape) & ~up
            (wd / "masks_focus").mkdir(parents=True, exist_ok=True)
            Image.fromarray(mk.astype(np.uint8) * 255).save(wd / "masks_focus" / f"{j['src'].stem}_mask.png", compress_level=1)
        if even and (abs(g - 1) > 0.01 or np.abs(w3 - 1).max() > 0.01):
            dst = wd / "photos_even" / j["src"].name
            apply_to_image(j["photo"], dst, float(g), [float(x) for x in w3])
            return j["pr"]["pose_id"], str(j["src"]), str(dst.resolve())
        return None

    with ThreadPoolExecutor(workers) as ex:
        done = [r for r in ex.map(write, zip(jobs, meas, bad, gain, wb)) if r]
    for pr in pose_results:
        if focus or weave_gaps:
            d = Path(pr["work_dir"]) / "masks_focus"
            pr["texture_masks_dir"] = d if d.is_dir() else None
        new = {src: dst for pid, src, dst in done if pid == pr["pose_id"]}
        if new:
            low = {k.lower() for k in new}
            pr["photo_map"] = {**{a: b for a, b in (pr.get("photo_map") or {}).items() if str(a).lower() not in low}, **new}
    if logger:
        logger.info(
            "[LayNet] %d ảnh: %s ảnh mất nét > 30%% diện tích vật (đã che vùng đó khỏi bước tô)%s", len(jobs),
            info.get("photos_over_30pct_blurred", 0),
            f"; cân sáng từng ảnh: lệch {100 * info['even']['spread_before']:.1f}% -> {100 * info['even']['spread_after']:.1f}%"
            if info.get("even", {}).get("spread_before") is not None else "",
        )
    return info
