"""Surgical Chroma-Key Studio Background Fringe Despill for Textured 3D OBJ Models.

Eliminates bright blue/green studio screen color bleed along thin ruffled edges, folds,
and mask boundaries on 8K Master OBJ textures without touching authentic embroidery colors
(red roses, yellow birds, green foliage, or interior motifs).

Key features:
  - Auto-samples the EXACT studio background color from masked-out exterior pixels of the
    original source photos referenced in `report.json` (zero guesswork!).
  - Falls back safely to explicit `bg_mode` (`"blue"` | `"green"` | `"auto"`) when source
    photos are unavailable.
  - Uses hue-locked + saturation + chroma-excess gating plus 3px halo cleanup, replacing
    despilled pixels smoothly with local neighboring non-fringe fabric pixels.
  - Preserves a one-time `.pre_despill_bak` backup alongside the texture for reversibility.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def _rgb_to_hsv_np(rgb_f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized RGB [0..255] -> (H [0..360), S [0..1], V [0..1])."""
    r = rgb_f[:, :, 0] / 255.0
    g = rgb_f[:, :, 1] / 255.0
    b = rgb_f[:, :, 2] / 255.0
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax, dtype=np.float32)
    nz = delta > 1e-6
    r_max = nz & (cmax == r)
    g_max = nz & (~r_max) & (cmax == g)
    b_max = nz & (~r_max) & (~g_max)

    h[r_max] = (60.0 * ((g[r_max] - b[r_max]) / delta[r_max])) % 360.0
    h[g_max] = (60.0 * ((b[g_max] - r[g_max]) / delta[g_max]) + 120.0) % 360.0
    h[b_max] = (60.0 * ((r[b_max] - g[b_max]) / delta[b_max]) + 240.0) % 360.0

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0).astype(np.float32)
    return h, s, cmax.astype(np.float32)


def _hue_diff_deg(h1: np.ndarray, h2: float) -> np.ndarray:
    d = np.abs(h1 - float(h2)) % 360.0
    return np.minimum(d, 360.0 - d)


def _find_obj_textures(obj_path: Path) -> list[Path]:
    """Resolve diffuse texture image paths referenced by `obj_path`'s `.mtl` file."""
    mtl_path: Path | None = None
    try:
        with obj_path.open("r", encoding="utf-8", errors="replace") as f:
            for _ in range(50):
                ln = f.readline()
                if not ln:
                    break
                s = ln.strip()
                if s.lower().startswith("mtllib "):
                    cand = obj_path.parent / s.split(None, 1)[1].strip()
                    if cand.is_file():
                        mtl_path = cand
                        break
    except Exception:
        pass
    if mtl_path is None:
        cand = obj_path.with_suffix(".mtl")
        if cand.is_file():
            mtl_path = cand

    found: list[Path] = []
    if mtl_path is not None and mtl_path.is_file():
        for ln in mtl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if s.lower().startswith("map_kd "):
                tp = (mtl_path.parent / s.split(None, 1)[1].strip()).resolve()
                if tp.is_file() and tp not in found:
                    found.append(tp)
    if not found:
        for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            cand = obj_path.with_suffix(ext)
            if cand.is_file():
                found.append(cand.resolve())
                break
    return found


def sample_studio_background_from_report(
    output_dir: Path,
    max_samples: int = 4,
) -> dict[str, Any] | None:
    """Inspect masked-out exterior pixels of source studio photos referenced in `report.json`."""
    rep_path = output_dir / "report.json"
    if not rep_path.is_file():
        return None
    try:
        report = json.loads(rep_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    pairs: list[tuple[Path, Path]] = []
    inp = report.get("inputs", {})
    if isinstance(inp, dict):
        p_single = inp.get("photos_dir") or inp.get("images_dir")
        m_single = inp.get("masks_dir")
        if p_single and m_single and Path(p_single).is_dir() and Path(m_single).is_dir():
            pairs.append((Path(p_single), Path(m_single)))
        for pose in inp.get("poses", []) or []:
            if isinstance(pose, dict):
                pd = pose.get("photos_dir") or pose.get("images_dir")
                md = pose.get("masks_dir")
                if pd and md and Path(pd).is_dir() and Path(md).is_dir():
                    pairs.append((Path(pd), Path(md)))

    bg_pixels: list[np.ndarray] = []
    for p_dir, m_dir in pairs:
        photos = sorted([p for p in p_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
        if not photos:
            continue
        m_map = {p.stem.lower(): p for p in m_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
        step = max(1, len(photos) // max(1, max_samples // max(1, len(pairs))))
        for ph in photos[::step][:max_samples]:
            mp = m_map.get(ph.stem.lower()) or m_map.get(f"{ph.stem.lower()}_mask")
            if mp is None:
                continue
            try:
                with Image.open(ph) as im_p, Image.open(mp) as im_m:
                    rgb = np.asarray(im_p.convert("RGB").resize((320, 240), Image.Resampling.BILINEAR), dtype=np.float32)
                    msk = np.asarray(im_m.convert("L").resize((320, 240), Image.Resampling.NEAREST)) > 127
                    outer = binary_dilation(msk, iterations=12) & (~binary_dilation(msk, iterations=2))
                    if int(outer.sum()) < 50:
                        outer = ~msk
                    if int(outer.sum()) >= 50:
                        bg_pixels.append(rgb[outer])
            except Exception:
                continue

    if not bg_pixels:
        return None

    all_bg = np.concatenate(bg_pixels, axis=0)
    med_rgb = np.median(all_bg, axis=0).astype(np.float32)
    h_arr, s_arr, v_arr = _rgb_to_hsv_np(med_rgb.reshape(1, 1, 3))
    bg_h = float(h_arr[0, 0])
    bg_s = float(s_arr[0, 0])
    bg_v = float(v_arr[0, 0])

    bg_type = "neutral"
    if bg_s >= 0.28 and 185.0 <= bg_h <= 255.0 and med_rgb[2] > med_rgb[0] * 1.25:
        bg_type = "blue_chroma"
    elif bg_s >= 0.28 and 75.0 <= bg_h <= 165.0 and med_rgb[1] > med_rgb[0] * 1.20:
        bg_type = "green_chroma"
    elif (0.299 * med_rgb[0] + 0.587 * med_rgb[1] + 0.114 * med_rgb[2]) < 45.0:
        bg_type = "dark_studio"

    return {
        "bg_type": bg_type,
        "bg_rgb": [round(float(x), 1) for x in med_rgb],
        "bg_hue_deg": round(bg_h, 1),
        "bg_sat": round(bg_s, 3),
        "bg_val": round(bg_v, 3),
    }


def despill_chroma_fringe_image(
    tex_path: Path,
    bg_mode: str = "auto",
    bg_info: dict[str, Any] | None = None,
    strength: float = 0.92,
    in_place: bool = True,
    out_path: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Remove studio chroma-key (blue/green screen) fringe patches from a single texture image.

    Carefully preserves authentic embroidery colors by requiring BOTH:
      - hue-locked chroma match to the studio screen (blue ~205-245 deg or green ~90-155 deg), AND
      - strong saturation + channel dominance exceeding natural cloth/thread tints.
    """
    tex_path = Path(tex_path).resolve()
    if not tex_path.is_file():
        raise FileNotFoundError(f"Texture not found: {tex_path}")

    with Image.open(tex_path) as im:
        orig_mode = im.mode
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)

    rgb_f = rgba[:, :, :3].astype(np.float32)
    h, s, v = _rgb_to_hsv_np(rgb_f)
    r, g, b = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]

    mode = bg_mode.strip().lower()
    target_hue: float | None = None
    if mode == "auto" and bg_info is not None:
        bt = bg_info.get("bg_type", "")
        if bt == "blue_chroma":
            mode = "blue"
            target_hue = float(bg_info.get("bg_hue_deg", 218.0))
        elif bt == "green_chroma":
            mode = "green"
            target_hue = float(bg_info.get("bg_hue_deg", 120.0))
        else:
            # Ground-truth studio photos confirmed non-chroma backdrop (e.g. dark table / neutral wall):
            # NEVER despill authentic blue/green embroidery or crocheted trim!
            return {
                "texture_path": str(tex_path),
                "mode": "none",
                "bg_type": bt,
                "despilled_pct": 0.0,
                "changed": False,
                "reason": f"Studio backdrop verified as '{bt}' (not a blue/green chroma screen); authentic colors preserved.",
            }

    # If still auto (no report/photos), detect dominant chroma screen spill directly from texture
    if mode == "auto":
        blue_cand = (s > 0.48) & (b > 95.0) & ((b - np.maximum(r, g)) > 42.0) & (_hue_diff_deg(h, 216.0) < 28.0)
        green_cand = (s > 0.48) & (g > 95.0) & ((g - np.maximum(r, b)) > 42.0) & (_hue_diff_deg(h, 122.0) < 28.0)
        b_cnt = int(blue_cand.sum())
        g_cnt = int(green_cand.sum())
        if b_cnt >= g_cnt and b_cnt > 500:
            mode = "blue"
            target_hue = 216.0
        elif g_cnt > 500:
            mode = "green"
            target_hue = 122.0
        else:
            return {
                "texture_path": str(tex_path),
                "mode": "none",
                "despilled_pct": 0.0,
                "changed": False,
                "reason": "No chroma-key studio fringe detected.",
            }

    if mode == "blue":
        th = target_hue if target_hue is not None else 216.0
        # Core saturated studio blue-screen blotches (never touches red roses, yellow birds, green leaves!)
        core_mask = (
            (_hue_diff_deg(h, th) <= 28.0)
            & (s >= 0.42)
            & (b >= 78.0)
            & ((b - np.maximum(r, g)) >= 34.0)
            & (b >= r * 1.48)
        )
        # Soft anti-aliased cyan/blue halo immediately bordering core screen blobs
        halo_zone = binary_dilation(core_mask, iterations=4)
        halo_mask = (
            halo_zone
            & (~core_mask)
            & (_hue_diff_deg(h, th) <= 36.0)
            & (s >= 0.22)
            & ((b - r) >= 22.0)
        )
    elif mode == "green":
        th = target_hue if target_hue is not None else 122.0
        core_mask = (
            (_hue_diff_deg(h, th) <= 28.0)
            & (s >= 0.42)
            & (g >= 78.0)
            & ((g - np.maximum(r, b)) >= 34.0)
            & (g >= r * 1.42)
            & (g >= b * 1.35)
        )
        halo_zone = binary_dilation(core_mask, iterations=4)
        halo_mask = (
            halo_zone
            & (~core_mask)
            & (_hue_diff_deg(h, th) <= 36.0)
            & (s >= 0.22)
            & ((g - np.maximum(r, b)) >= 18.0)
        )
    else:
        return {
            "texture_path": str(tex_path),
            "mode": mode,
            "despilled_pct": 0.0,
            "changed": False,
            "reason": f"Unsupported bg_mode={mode}",
        }

    fringe_mask = core_mask | halo_mask
    n_fringe = int(fringe_mask.sum())
    total_px = max(1, fringe_mask.size)
    fringe_pct = round(100.0 * n_fringe / total_px, 4)

    if n_fringe < 64:
        return {
            "texture_path": str(tex_path),
            "mode": mode,
            "despilled_pct": fringe_pct,
            "changed": False,
            "reason": "Fringe area negligible (< 64 px).",
        }

    # Replace fringe patches cleanly with nearest clean non-fringe neighboring cloth pixels
    rgb_sum = r + g + b
    clean_donor = (~fringe_mask) & (rgb_sum > 18.0) & (s < 0.28)
    if int(clean_donor.sum()) < 1000:
        clean_donor = (~fringe_mask) & (rgb_sum > 18.0)
    if not np.any(clean_donor):
        return {
            "texture_path": str(tex_path),
            "mode": mode,
            "despilled_pct": fringe_pct,
            "changed": False,
            "reason": "No clean donor pixels available.",
        }

    _, nn_idx = distance_transform_edt(~clean_donor, return_indices=True)
    donor_rgb = rgb_f[nn_idx[0], nn_idx[1]]

    # Smooth feather mask so replacement blends invisibly into surrounding cloth weave
    raw_alpha = np.where(core_mask, float(strength), np.where(halo_mask, float(strength) * 0.65, 0.0)).astype(
        np.float32
    )
    blend_alpha = np.clip(gaussian_filter(raw_alpha, sigma=1.2), 0.0, 1.0)
    # Keep zero modification outside immediate neighborhood of fringe
    safe_zone = binary_dilation(fringe_mask, iterations=2)
    blend_alpha = np.where(safe_zone, blend_alpha, 0.0)

    out_rgb = rgb_f * (1.0 - blend_alpha[:, :, None]) + donor_rgb * blend_alpha[:, :, None]
    out_rgba = rgba.copy()
    out_rgba[:, :, :3] = np.clip(out_rgb, 0.0, 255.0).astype(np.uint8)

    dest = tex_path if (in_place and out_path is None) else Path(out_path or tex_path)
    if dest.resolve() == tex_path.resolve():
        bak = tex_path.with_name(f"{tex_path.name}.pre_despill_bak")
        if not bak.exists():
            shutil.copy2(tex_path, bak)

    out_im = Image.fromarray(out_rgba, mode="RGBA")
    if orig_mode != "RGBA" or dest.suffix.lower() in {".jpg", ".jpeg"}:
        out_im = out_im.convert("RGB")
    save_kw: dict[str, Any] = {}
    if dest.suffix.lower() in {".jpg", ".jpeg"}:
        save_kw["quality"] = 95
    out_im.save(dest, **save_kw)

    info = {
        "texture_path": str(dest),
        "mode": mode,
        "target_hue_deg": round(float(th), 1),
        "despilled_pixels": n_fringe,
        "despilled_pct": fringe_pct,
        "changed": True,
    }
    if logger:
        logger.info(
            "[Despill] Cleaned %s chroma fringe on %s: %d px (%.2f%%)",
            mode,
            dest.name,
            n_fringe,
            fringe_pct,
        )
    return info


def despill_chroma_fringe_obj(
    obj_path: Path,
    bg_mode: str = "auto",
    strength: float = 0.92,
    in_place: bool = True,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Despill studio chroma-key background fringe on all textures referenced by `obj_path`."""
    obj_path = Path(obj_path).resolve()
    if not obj_path.is_file():
        raise FileNotFoundError(f"OBJ not found: {obj_path}")

    bg_info = sample_studio_background_from_report(obj_path.parent)
    tex_paths = _find_obj_textures(obj_path)
    if not tex_paths:
        return {
            "obj_path": str(obj_path),
            "bg_info": bg_info,
            "textures": [],
            "changed": False,
            "reason": "No textures found for OBJ.",
        }

    results = []
    any_changed = False
    for tp in tex_paths:
        r = despill_chroma_fringe_image(
            tex_path=tp,
            bg_mode=bg_mode,
            bg_info=bg_info,
            strength=strength,
            in_place=in_place,
            logger=logger,
        )
        results.append(r)
        if r.get("changed"):
            any_changed = True

    return {
        "obj_path": str(obj_path),
        "bg_info": bg_info,
        "textures": results,
        "changed": any_changed,
    }
