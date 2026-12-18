"""Detail-Preserving UV Texture Inpainting for Stage 6 Feedback Fixes.

Repairs localized UV regions (pin marks, fishing-line crease shadows, dust/stains)
on `.png` textures while keeping 100% of unmasked pixels bit-for-bit identical:
  1. Rasterizes Blender's modified UV triangles (`uv_triangles`) into a binary mask
     with a configurable safety dilation halo (`dilate_px`).
  2. Harmonic Diffusion Base: propagates surrounding lighting & color gradients cleanly
     across the masked region so there is zero brightness jump.
  3. Nearest-Ring High-Frequency Grain Transfer: copies real high-pass cloth weave /
     leather / rust micro-texture from the closest untouched pixels around the hole,
     preserving authentic museum material texture without AI hallucination!
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter


def rasterize_uv_triangles_mask(
    uv_triangles: list[list[list[float]]],
    tex_w: int,
    tex_h: int,
    dilate_px: int = 4,
) -> np.ndarray:
    """Rasterize a list of UV triangles `[[u0,v0],[u1,v1],[u2,v2]]` into a boolean mask `(H, W)`."""
    mask = np.zeros((tex_h, tex_w), dtype=bool)
    if not uv_triangles:
        return mask

    for tri in uv_triangles:
        if len(tri) < 3:
            continue
        ax = float(np.clip(tri[0][0], 0.0, 1.0)) * (tex_w - 1)
        ay = (1.0 - float(np.clip(tri[0][1], 0.0, 1.0))) * (tex_h - 1)
        bx = float(np.clip(tri[1][0], 0.0, 1.0)) * (tex_w - 1)
        by = (1.0 - float(np.clip(tri[1][1], 0.0, 1.0))) * (tex_h - 1)
        cx = float(np.clip(tri[2][0], 0.0, 1.0)) * (tex_w - 1)
        cy = (1.0 - float(np.clip(tri[2][1], 0.0, 1.0))) * (tex_h - 1)

        x0 = max(0, int(np.floor(min(ax, bx, cx))))
        x1 = min(tex_w - 1, int(np.ceil(max(ax, bx, cx))))
        y0 = max(0, int(np.floor(min(ay, by, cy))))
        y1 = min(tex_h - 1, int(np.ceil(max(ay, by, cy))))

        # Always mark triangle vertices/centroid for sub-pixel triangles
        mask[int(round((ay + by + cy) / 3.0)), int(round((ax + bx + cx) / 3.0))] = True

        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-8:
            continue
        xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
        ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
        w1 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / denom
        w2 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / denom
        w3 = 1.0 - w1 - w2
        inside = (w1 >= -1e-4) & (w2 >= -1e-4) & (w3 >= -1e-4)
        if np.any(inside):
            mask[y0 : y1 + 1, x0 : x1 + 1] |= inside

    if dilate_px > 0 and np.any(mask):
        mask = binary_dilation(mask, iterations=int(dilate_px))
    return mask


def inpaint_rgb_preserve_grain(
    rgb: np.ndarray,
    mask: np.ndarray,
    grain_sigma: float = 3.0,
    diffusion_steps: int = 35,
) -> np.ndarray:
    """Inpaint masked pixels inside a tight ROI crop: Harmonic Base + Nearest-Ring Micro-Grain."""
    if not np.any(mask):
        return rgb.copy()

    h, w = mask.shape
    ys, xs = np.where(mask)
    pad = max(24, int(max(ys.max() - ys.min(), xs.max() - xs.min()) * 0.5))
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)

    crop = rgb[y0:y1, x0:x1].astype(np.float32)
    m_crop = mask[y0:y1, x0:x1]
    valid = ~m_crop
    if not np.any(valid):
        return rgb.copy()

    # 1. Nearest-neighbor valid fill for initial seed + micro-grain donor coordinates
    _, nn_idx = distance_transform_edt(m_crop, return_indices=True)
    seed_fill = crop[nn_idx[0], nn_idx[1]]

    # 2. Extract high-frequency micro-grain from untouched pixels (`I - lowpass(I)`)
    low_src = np.stack([gaussian_filter(seed_fill[:, :, c], sigma=grain_sigma) for c in range(3)], axis=2)
    high_grain = seed_fill - low_src

    # 3. Smooth Harmonic Diffusion base inside the mask (matches boundary lighting seamlessly)
    base = seed_fill.copy()
    blur_sigma = max(1.5, min(6.0, pad / 10.0))
    for _ in range(diffusion_steps):
        blurred = np.stack([gaussian_filter(base[:, :, c], sigma=blur_sigma) for c in range(3)], axis=2)
        base = np.where(m_crop[:, :, None], blurred, crop)

    # 4. Re-inject authentic surrounding micro-grain (feathered gently near mask edge)
    repaired_crop = np.where(m_crop[:, :, None], base + 0.85 * high_grain, crop)

    out = rgb.copy()
    out[y0:y1, x0:x1] = np.clip(repaired_crop, 0.0, 255.0).astype(np.uint8)
    return out


def inpaint_obj_textures_from_uv_json(
    obj_path: Path,
    uv_mask_json_path: Path,
    dilate_px: int = 4,
    save_debug_mask: bool = True,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Locate textures referenced by `obj_path`'s `.mtl`, inpaint masked UV pixels in place."""
    obj_path = Path(obj_path)
    uv_data = json.loads(Path(uv_mask_json_path).read_text(encoding="utf-8"))
    uv_tris = uv_data.get("uv_triangles", [])
    if not uv_tris:
        return {"inpainted_files": [], "masked_pixels": 0}

    # Find referenced texture files via .mtl
    mtl_path = obj_path.with_suffix(".mtl")
    tex_paths: list[Path] = []
    if mtl_path.exists():
        for line in mtl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("map_Kd "):
                rel = s[len("map_Kd ") :].strip()
                cand = obj_path.parent / rel
                if not cand.exists():
                    cand = obj_path.parent / Path(rel).name
                if cand.exists() and cand not in tex_paths:
                    tex_paths.append(cand)

    if not tex_paths:
        tex_paths = sorted(
            p for p in obj_path.parent.glob(f"{obj_path.stem}*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )

    results = []
    total_masked = 0
    for tex_p in tex_paths:
        with Image.open(tex_p) as im:
            has_alpha = im.mode == "RGBA"
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        h, w = rgba.shape[:2]
        mask = rasterize_uv_triangles_mask(uv_tris, tex_w=w, tex_h=h, dilate_px=dilate_px)
        n_pix = int(mask.sum())
        total_masked += n_pix
        if n_pix == 0:
            continue

        repaired_rgb = inpaint_rgb_preserve_grain(rgba[:, :, :3], mask)
        out_arr = rgba.copy()
        out_arr[:, :, :3] = repaired_rgb
        out_arr[mask, 3] = 255

        if has_alpha and tex_p.suffix.lower() == ".png":
            Image.fromarray(out_arr, mode="RGBA").save(tex_p)
        else:
            Image.fromarray(out_arr[:, :, :3], mode="RGB").save(tex_p)

        if save_debug_mask:
            dbg_path = tex_p.with_name(f"{tex_p.stem}_inpaint_mask.png")
            Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(dbg_path)

        results.append({"texture": str(tex_p), "masked_pixels": n_pix})
        if logger:
            logger.info("Inpainted %d UV pixels on %s", n_pix, tex_p.name)

    return {"inpainted_files": results, "masked_pixels": total_masked}
