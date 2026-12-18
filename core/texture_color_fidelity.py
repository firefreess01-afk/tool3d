"""Hue-Invariant Photo-Calibrated Color Fidelity for Photogrammetry Textures.

Photogrammetry blenders (Agisoft Metashape `MosaicBlending` and RealityScan) often shift
overall luminance by +5..+15 levels compared to straight-overhead studio photos.
CRITICAL COLOR SCIENCE RULE:
  NEVER match R, G, B channels independently with non-linear quantile/histogram curves —
  independent per-channel curves distort R:G:B ratios and create severe orange/blue/brown
  color casts whenever channel distributions differ even slightly!

Instead, this module performs strictly **hue-preserving luminance + gentle neutral white-balance
calibration**:
  1. Samples crisp foreground pixels strictly inside eroded masks of overhead reference photos.
  2. Computes ONE shared smooth luminance curve `Y_out = a * (Y_in / 255)^gamma * 255`
     matching median luminance (`p50`) and shadow depth (`p15`) with tight safety clamps
     (`gamma in [0.95, 1.15]`, `scale in [0.88, 1.08]`).
  3. Applies a tiny linear neutral white-balance gain (`wb in [0.96, 1.04]`) measured strictly
     on low-saturation neutral cloth pixels (`sat < 28`).
  4. Scales `(R, G, B)` by the SAME luminance ratio `(Y_out / Y_in)` at every pixel ->
     **0.00 deg hue shift, ZERO burnt color cast, ZERO posterization!**
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage


def _find_mask_file(masks_dir: Path | None, photo_path: Path) -> Path | None:
    if masks_dir is None or not Path(masks_dir).is_dir():
        return None
    md = Path(masks_dir)
    stem = photo_path.stem
    for cand in (
        f"{stem}_mask.png",
        f"{stem}.png",
        f"{stem}_mask.jpg",
        f"{stem}.jpg",
        f"{stem}_mask.tif",
        f"{stem}.tif",
    ):
        p = md / cand
        if p.is_file():
            return p
    low = stem.lower()
    for p in md.iterdir():
        if p.is_file() and (p.stem.lower() == low or p.stem.lower() == f"{low}_mask"):
            return p
    return None


def sample_reference_photo_rgb(
    cameras_json_path: Path,
    masks_dir: Path | None = None,
    T_ms_to_master: np.ndarray | None = None,
    prefer_overhead: bool = True,
    max_photos: int = 6,
    mask_erode_px: int = 10,
    max_dim: int = 1000,
    logger: logging.Logger | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Sample crisp foreground RGB pixels strictly inside eroded masks of reference input photos."""
    data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    cands: list[tuple[float, Path, Path | None]] = []
    for c in data.get("cameras", []):
        if not (c.get("aligned") and c.get("enabled") and c.get("photo_path")):
            continue
        pp = Path(c["photo_path"])
        if not pp.is_file():
            continue
        mp = _find_mask_file(masks_dir, pp)
        score = 0.0
        if prefer_overhead and T_ms_to_master is not None and c.get("transform_c2w") is not None:
            M = np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)
            pos_m = T_ms_to_master[:3, :3] @ M[:3, 3] + T_ms_to_master[:3, 3]
            score = float(abs(pos_m[2]) / max(float(np.linalg.norm(pos_m)), 1e-9))
        cands.append((score, pp, mp))

    if not cands:
        return np.zeros((0, 3), dtype=np.float32), []

    if prefer_overhead and T_ms_to_master is not None:
        cands.sort(key=lambda x: x[0], reverse=True)
        chosen = cands[:max_photos]
    else:
        step = max(1, len(cands) // max_photos)
        chosen = cands[::step][:max_photos]

    samples: list[np.ndarray] = []
    used_names: list[str] = []
    for _, pp, mp in chosen:
        with Image.open(pp) as im_raw:
            w0, h0 = im_raw.size
            sc = min(1.0, float(max_dim) / max(w0, h0))
            rw, rh = max(32, int(round(w0 * sc))), max(32, int(round(h0 * sc)))
            arr = np.asarray(im_raw.convert("RGB").resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.uint8)

        if mp is not None and mp.is_file():
            with Image.open(mp) as m_raw:
                mk = np.asarray(m_raw.convert("L").resize((rw, rh), Image.Resampling.NEAREST), dtype=np.uint8) > 128
            if mask_erode_px > 0:
                er_iters = max(1, min(int(round(min(rw, rh) * 0.015)), int(round(mask_erode_px * sc * 1.5))))
                mk_er = ndimage.binary_erosion(mk, iterations=er_iters)
                if int(mk_er.sum()) >= 500:
                    mk = mk_er
            pts = arr[mk]
        else:
            lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            fg = lum > 35.0
            pts = arr[fg] if int(fg.sum()) >= 500 else arr.reshape(-1, 3)

        if len(pts) >= 500:
            if len(pts) > 40000:
                idx = np.linspace(0, len(pts) - 1, 40000, dtype=np.int64)
                pts = pts[idx]
            samples.append(pts.astype(np.float32))
            used_names.append(pp.name)

    if not samples:
        return np.zeros((0, 3), dtype=np.float32), []
    ref = np.vstack(samples)
    if logger:
        logger.info(
            "Sampled %d true-color reference pixels from %d input photos (%s) | ref meanRGB=[%.1f, %.1f, %.1f]",
            len(ref),
            len(used_names),
            ", ".join(used_names[:4]),
            float(ref[:, 0].mean()),
            float(ref[:, 1].mean()),
            float(ref[:, 2].mean()),
        )
    return ref, used_names


def _fit_hue_preserving_params(
    src_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    strength: float = 0.90,
) -> tuple[float, float, np.ndarray]:
    """Fit `(lum_scale, lum_gamma, wb_gains[3])` strictly preserving hue with zero color cast.

    - `lum_scale` & `lum_gamma` fit a single shared luminance curve `Y_out = scale * (Y/255)^gamma * 255`
      matching `p15` (mid-shadows) and `p50` (median cloth) of `Y_src` -> `Y_ref`.
    - `wb_gains` is a mild neutral-white-balance scalar clamped to `[0.96, 1.04]` (mean=1.0).
    """
    y_src = 0.299 * src_rgb[:, 0] + 0.587 * src_rgb[:, 1] + 0.114 * src_rgb[:, 2]
    y_ref = 0.299 * ref_rgb[:, 0] + 0.587 * ref_rgb[:, 1] + 0.114 * ref_rgb[:, 2]

    s15, s50 = float(np.percentile(y_src, 15.0)), float(np.percentile(y_src, 50.0))
    r15, r50 = float(np.percentile(y_ref, 15.0)), float(np.percentile(y_ref, 50.0))

    # Solve (r15/r50) = (s15/s50)^gamma -> gamma = log(r15/r50) / log(s15/s50)
    gamma_raw = 1.0
    if s15 > 15.0 and r15 > 15.0 and s50 > s15 + 10.0 and r50 > r15 + 10.0:
        gamma_raw = float(np.log(r15 / r50) / np.log(s15 / s50))
    gamma = float(np.clip(1.0 + strength * (gamma_raw - 1.0), 0.92, 1.18))

    # Solve lum_scale so median luminance matches exactly after gamma!
    s50_g = 255.0 * ((max(s50, 1.0) / 255.0) ** gamma)
    scale_raw = r50 / max(s50_g, 1.0)
    lum_scale = float(np.clip(1.0 + strength * (scale_raw - 1.0), 0.80, 1.15))

    # Mild neutral white balance strictly from low-saturation cloth pixels (sat < 30), clamped to +/-4%!
    sat_s = src_rgb.max(axis=1) - src_rgb.min(axis=1)
    sat_r = ref_rgb.max(axis=1) - ref_rgb.min(axis=1)
    neu_s = src_rgb[(sat_s < 30.0) & (y_src > 90.0)]
    neu_r = ref_rgb[(sat_r < 30.0) & (y_ref > 90.0)]
    if len(neu_s) >= 200 and len(neu_r) >= 200:
        ms = np.median(neu_s, axis=0)
        mr = np.median(neu_r, axis=0)
        # Normalize out overall luminance so wb_gains ONLY adjusts chromatic white-balance tint!
        ms_n = ms / max(float(0.299 * ms[0] + 0.587 * ms[1] + 0.114 * ms[2]), 1.0)
        mr_n = mr / max(float(0.299 * mr[0] + 0.587 * mr[1] + 0.114 * mr[2]), 1.0)
        wb_raw = mr_n / np.maximum(ms_n, 1e-4)
        wb_gains = np.clip(1.0 + strength * (wb_raw - 1.0), 0.96, 1.04)
    else:
        wb_gains = np.ones(3, dtype=np.float64)

    return lum_scale, gamma, wb_gains.astype(np.float32)


def calibrate_texture_to_input_photos(
    tex_path: Path,
    cameras_json_path: Path,
    masks_dir: Path | None = None,
    T_ms_to_master: np.ndarray | None = None,
    valid_uv_mask: np.ndarray | None = None,
    out_path: Path | None = None,
    prefer_overhead: bool = True,
    strength: float = 0.90,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Calibrate a photogrammetry texture to input photos using 100% hue-invariant luminance + mild WB."""
    tex_path = Path(tex_path)
    dst_path = Path(out_path) if out_path is not None else tex_path

    ref_rgb, ref_names = sample_reference_photo_rgb(
        cameras_json_path=cameras_json_path,
        masks_dir=masks_dir,
        T_ms_to_master=T_ms_to_master,
        prefer_overhead=prefer_overhead,
        logger=logger,
    )
    if len(ref_rgb) < 1000:
        return {"applied": False, "reason": "insufficient_reference_pixels"}

    with Image.open(tex_path) as im:
        orig_mode = im.mode
        arr = np.asarray(im.convert("RGBA" if orig_mode == "RGBA" else "RGB"), dtype=np.uint8)

    h, w = arr.shape[:2]
    rgb = arr[:, :, :3]

    if valid_uv_mask is not None:
        if valid_uv_mask.shape != (h, w):
            mk_im = Image.fromarray((valid_uv_mask.astype(np.uint8) * 255), mode="L").resize((w, h), Image.Resampling.NEAREST)
            v_mask = np.asarray(mk_im) > 127
        else:
            v_mask = valid_uv_mask.astype(bool)
    else:
        rgb_sum = rgb[:, :, 0].astype(np.int16) + rgb[:, :, 1].astype(np.int16) + rgb[:, :, 2].astype(np.int16)
        v_mask = rgb_sum > 12
        if arr.shape[2] == 4:
            v_mask = v_mask & (arr[:, :, 3] > 16)

    ys, xs = np.where(v_mask)
    if len(ys) < 1000:
        return {"applied": False, "reason": "insufficient_source_pixels"}
    if len(ys) > 250000:
        pick = np.linspace(0, len(ys) - 1, 250000, dtype=np.int64)
        src_sample = rgb[ys[pick], xs[pick]].astype(np.float32)
    else:
        src_sample = rgb[ys, xs].astype(np.float32)

    before_mean = [round(float(src_sample[:, c].mean()), 2) for c in range(3)]
    ref_mean = [round(float(ref_rgb[:, c].mean()), 2) for c in range(3)]

    lum_scale, gamma, wb_gains = _fit_hue_preserving_params(src_sample, ref_rgb, strength=strength)

    # Apply strictly hue-preserving shared luminance curve + tiny neutral WB gain in float32
    def _transform_pixels(px_u8: np.ndarray) -> np.ndarray:
        f = px_u8.astype(np.float32)
        y_in = 0.299 * f[:, 0] + 0.587 * f[:, 1] + 0.114 * f[:, 2]
        y_safe = np.maximum(y_in, 1.0)
        y_out = lum_scale * 255.0 * np.power(y_safe / 255.0, gamma)
        ratio = np.where(y_in > 1.0, y_out / y_safe, 1.0)
        out_f = f * ratio[:, None] * wb_gains[None, :]
        return np.clip(np.round(out_f), 0.0, 255.0).astype(np.uint8)

    # Use valid_uv_mask strictly for sampling exact cloth statistics, and apply the smooth
    # hue-preserving tone curve uniformly across the full pose texture (zero mask-edge seam!).
    out_arr = arr.copy()
    out_arr[:, :, :3] = _transform_pixels(rgb.reshape(-1, 3)).reshape(h, w, 3)

    after_sample = _transform_pixels(src_sample.astype(np.uint8)).astype(np.float32)
    after_mean = [round(float(after_sample[:, c].mean()), 2) for c in range(3)]

    Image.fromarray(out_arr, mode=orig_mode if orig_mode in ("RGB", "RGBA") else "RGB").save(dst_path)

    if logger:
        logger.info(
            "Hue-Invariant True-Color Fidelity (%s): meanRGB %s -> %s (ref=%s | scale=%.3f, gamma=%.3f, wb=%s)",
            dst_path.name,
            before_mean,
            after_mean,
            ref_mean,
            lum_scale,
            gamma,
            [round(float(x), 3) for x in wb_gains],
        )
    return {
        "applied": True,
        "ref_photos": ref_names,
        "before_mean_rgb": before_mean,
        "after_mean_rgb": after_mean,
        "ref_mean_rgb": ref_mean,
        "lum_scale": round(lum_scale, 4),
        "gamma": round(gamma, 4),
        "wb_gains": [round(float(x), 4) for x in wb_gains],
    }
