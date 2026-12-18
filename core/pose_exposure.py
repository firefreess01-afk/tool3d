"""Exposure / white-balance harmonisation between the flips of a rigid artifact (P3a).

Each flip is a separate photo session: the turntable, lights and camera auto-exposure differ a
little, so Mosaic texturing across poses leaves visible brightness / tint steps at the seams.
Colour rule of the project: ONE luminance gain per pose + a neutral white-balance correction
limited to +-4 % per channel. Never per-channel curves (they shift hue of real pigments).

Gains are solved in the log domain from the median colour ratios of STL points seen by both
poses of every overlapping pair (``multipose_consistency.colour_pair_stats``), reference = the
geometric mean of all poses (or a chosen pose), so the overall brightness is preserved.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def solve_pose_gains(
    pose_ids: list[str],
    pair_stats: dict[str, dict[str, Any]],
    reference: str | None = None,
    max_wb: float = 0.04,
    max_gain: float = 1.6,
    min_points: int = 300,
) -> dict[str, Any]:
    """Least-squares log gains from pair ratios. ``pair_stats`` keys are 'a|b' (B over A ratios)."""
    idx = {p: i for i, p in enumerate(pose_ids)}
    n = len(pose_ids)
    rows, rhs, w = [], [], []
    rows_c: list[list[float]] = [[], [], []]
    for key, st in pair_stats.items():
        a, b = key.split("|")
        if a not in idx or b not in idx or st.get("n_points", 0) < min_points or "log_lum_ratio_b_over_a" not in st:
            continue
        r = np.zeros(n)
        r[idx[b]] = 1.0
        r[idx[a]] = -1.0
        rows.append(r)
        rhs.append(st["log_lum_ratio_b_over_a"])
        w.append(np.sqrt(st["n_points"]))
        for k in range(3):
            rows_c[k].append(st["log_rgb_ratio_b_over_a"][k] - st["log_lum_ratio_b_over_a"])
    if not rows:
        return {"applied": False, "reason": "no overlapping pose pairs", "gains": {p: 1.0 for p in pose_ids}}
    A = np.array(rows) * np.array(w)[:, None]
    y = np.array(rhs) * np.array(w)
    # Gauge: reference pose fixed at 0, else sum of logs = 0.
    if reference is not None and reference in idx:
        g = np.zeros(n)
        g[idx[reference]] = 1.0
    else:
        g = np.ones(n)
    A = np.vstack([A, 10.0 * g])
    y = np.append(y, 0.0)
    log_b, *_ = np.linalg.lstsq(A, y, rcond=None)  # log brightness of each pose relative to gauge
    # Per-channel residual tint (relative to luminance), same pair structure.
    tints = np.zeros((n, 3))
    for k in range(3):
        yk = np.append(np.array(rows_c[k]) * np.array(w), 0.0)
        tk, *_ = np.linalg.lstsq(A, yk, rcond=None)
        tints[:, k] = tk
    gains, wb = {}, {}
    for p, i in idx.items():
        gain = float(np.clip(np.exp(-log_b[i]), 1.0 / max_gain, max_gain))
        corr = np.exp(-tints[i])
        corr = corr / np.exp(np.mean(np.log(corr)))  # neutral: geometric mean 1, luminance kept by gain
        corr = np.clip(corr, 1.0 - max_wb, 1.0 + max_wb)
        gains[p] = gain
        wb[p] = [float(x) for x in corr]
    return {"applied": True, "gains": gains, "wb_rgb": wb, "pairs_used": len(rows)}


def apply_to_image(src: Path, dst: Path, gain: float, wb_rgb: list[float], quality: int = 95) -> None:
    with Image.open(src) as im:
        exif = im.info.get("exif")
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    arr = arr * (gain * np.asarray(wb_rgb, dtype=np.float32))[None, None, :]
    out = Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8))
    dst.parent.mkdir(parents=True, exist_ok=True)
    kw: dict[str, Any] = {"quality": quality, "subsampling": 0}
    if exif:
        kw["exif"] = exif
    if dst.suffix.lower() in (".jpg", ".jpeg"):
        out.save(dst, **kw)
    else:
        out.save(dst)


def harmonize_pose_photos(
    cameras_json: Path,
    gain: float,
    wb_rgb: list[float],
    out_dir: Path,
    out_cameras_json: Path | None = None,
    min_change: float = 0.01,
) -> dict[str, Any]:
    """Write corrected copies of a pose's photos (+ a cameras.json pointing at them).

    If the correction is negligible (all factors within ``min_change`` of 1) the originals are
    hard-linked instead, so nothing is re-encoded.
    """
    data = json.loads(Path(cameras_json).read_text(encoding="utf-8"))
    factors = gain * np.asarray(wb_rgb, dtype=np.float64)
    negligible = bool(np.all(np.abs(factors - 1.0) <= min_change))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for cam in data.get("cameras", []):
        src = cam.get("photo_path")
        if not src or not Path(src).is_file():
            continue
        dst = out_dir / Path(src).name
        if dst.exists():
            dst.unlink()
        if negligible:
            try:
                os.link(src, dst)
            except OSError:
                import shutil

                shutil.copy2(src, dst)
        else:
            apply_to_image(Path(src), dst, gain, wb_rgb)
        cam["photo_path"] = str(dst.resolve())
        n += 1
    if out_cameras_json is not None:
        Path(out_cameras_json).write_text(json.dumps(data, indent=1), encoding="utf-8")
    return {"photos": n, "gain": gain, "wb_rgb": list(wb_rgb), "reencoded": not negligible}
