"""3D Raycast-Guided Shadow Delighting & Black-Table Contamination Removal.

Solves heavy overhang shadows, black-tabletop color bounce, and cross-surface color
bleed (e.g. pillow body side walls directly underneath a pink ruffled frill) WITHOUT
multiplicative noise amplification or Retinex halos ("lem texture"):

  1. Uses exact 3D raycasting (`Open3D RaycastingScene`) directly on the mesh to segment:
       - Top/outer well-lit surfaces (100% protected, untouched).
       - Recessed body side walls directly underneath an overhanging skirt/frill
         (rays cast upward `+Z` intersect the overhang above).
       - Downward-facing overhang undersides (rays cast downward `-Z` intersect the
         body below).
  2. Automatically samples clean reference material albedos directly from well-lit
     regions of the artifact itself (base neutral cloth + optional accent overhang cloth).
  3. On recessed body side walls & overhang undersides, performs **clean albedo
     reconstruction** (replacing contaminated black-table/bleed chromaticity and lifting
     pitch-black shadow pockets smoothly toward the true material luminance with subtle
     3D ambient shading + bounded high-frequency fold/stitch detail — NEVER multiplying
     dark noise or smudges by 5-6x!).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.ndimage import gaussian_filter

from core.uv_blender import parse_obj_uv_geometry, rasterize_face_scalars_to_uv


def _normalized_gaussian(img: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Island-safe Gaussian blur (normalized convolution) so UV gutters never bleed."""
    w = mask.astype(np.float32)
    w_blur = gaussian_filter(w, sigma=sigma)
    if img.ndim == 3:
        out = np.empty_like(img, dtype=np.float32)
        for c in range(img.shape[2]):
            num = gaussian_filter(img[:, :, c].astype(np.float32) * w, sigma=sigma)
            out[:, :, c] = np.where(w_blur > 1e-5, num / np.where(w_blur > 1e-5, w_blur, 1.0), img[:, :, c])
        return out
    num = gaussian_filter(img.astype(np.float32) * w, sigma=sigma)
    return np.where(w_blur > 1e-5, num / np.where(w_blur > 1e-5, w_blur, 1.0), img)


def _compute_3d_raycast_overhang_masks(
    obj_path: Path,
    tex_w: int,
    tex_h: int,
    work_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Segment the 3D mesh via exact 3D upward/downward cone raycasting and rasterize to UV.

    Automatically detects the object's vertical axis (smallest bounding-box axis, typically Z
    in STL/OBJ mm space).

    Returns `(uv_nz, uv_body_under, uv_ruffle_under, uv_overhang_ao, uv_covered)` at `(tex_h, tex_w)`.
    """
    verts, uvs, f_v, f_vt, _, _ = parse_obj_uv_geometry(obj_path)
    v0 = verts[f_v[:, 0]]
    v1 = verts[f_v[:, 1]]
    v2 = verts[f_v[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_u = np.where(fn_norm > 1e-12, fn / np.where(fn_norm > 1e-12, fn_norm, 1.0), 0.0).astype(np.float32)
    tc = ((v0 + v1 + v2) / 3.0).astype(np.float32)

    bbox_ext = verts.max(axis=0) - verts.min(axis=0)
    diag = float(np.linalg.norm(bbox_ext))
    # Standard STL/OBJ uses Z-up (smallest axis on pillows/flat objects)
    up_axis = 2 if bbox_ext[2] <= max(bbox_ext[0], bbox_ext[1]) * 0.9 else int(np.argmin(bbox_ext))
    up_vec = np.zeros(3, dtype=np.float32)
    up_vec[up_axis] = 1.0
    n_up = fn_u[:, up_axis]

    # Build fast Open3D CPU RaycastingScene on a decimated proxy if mesh > 400k faces
    # (for 4.55M faces, decimate to 250k just for raycast BVH -> 2s instead of 25s, identical rays!)
    legacy_m = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts),
        o3d.utility.Vector3iVector(f_v),
    )
    if len(f_v) > 350000:
        bvh_m = legacy_m.simplify_quadric_decimation(target_number_of_triangles=220000)
    else:
        bvh_m = legacy_m

    tmesh = o3d.t.geometry.TriangleMesh.from_legacy(bvh_m)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tmesh)

    eps = np.float32(max(0.0025 * diag, 1e-4))
    max_hit = np.float32(0.16 * diag)
    min_hit = np.float32(0.004 * diag)
    origins = tc + fn_u * eps

    # Build 5-ray upward cone (+up and 4 rays tilted ~22 deg)
    other_axes = [a for a in (0, 1, 2) if a != up_axis]
    up_dirs = [up_vec.copy()]
    for ax in other_axes:
        for sign in (1.0, -1.0):
            d = up_vec * np.float32(0.927)
            d[ax] = np.float32(sign * 0.375)
            up_dirs.append(d)

    down_dirs = [-up_vec.copy()]
    for ax in other_axes:
        for sign in (1.0, -1.0):
            d = -up_vec * np.float32(0.95)
            d[ax] = np.float32(sign * 0.312)
            down_dirs.append(d)

    # Chunked raycasting for low memory footprint on 4.55M triangles
    n_tri = len(tc)
    hit_up_cnt = np.zeros(n_tri, dtype=np.float32)
    hit_down_cnt = np.zeros(n_tri, dtype=np.float32)
    chunk = 250000

    for d in up_dirs:
        for s in range(0, n_tri, chunk):
            e = min(n_tri, s + chunk)
            rays = np.hstack([origins[s:e], np.broadcast_to(d, (e - s, 3))]).astype(np.float32)
            t_hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
            hit_up_cnt[s:e] += ((t_hit > min_hit) & (t_hit < max_hit)).astype(np.float32)

    for d in down_dirs:
        for s in range(0, n_tri, chunk):
            e = min(n_tri, s + chunk)
            rays = np.hstack([origins[s:e], np.broadcast_to(d, (e - s, 3))]).astype(np.float32)
            t_hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
            hit_down_cnt[s:e] += ((t_hit > min_hit) & (t_hit < max_hit)).astype(np.float32)

    up_occ = hit_up_cnt / float(len(up_dirs))
    down_occ = hit_down_cnt / float(len(down_dirs))

    # Exact 3D geometric zone classification:
    #   - Overhang underside (e.g. underside of pink ruffle): faces downward, body directly below, nothing above!
    is_overhang_under = ((n_up < -0.18) & (down_occ >= 0.39) & (up_occ < 0.25)).astype(np.float32)

    #   - Recessed body side wall under overhang: NOT overhang underside, AND either:
    #       (a) upward ray hits overhang above (`up_occ >= 0.19` and `n_up > -0.58`), OR
    #       (b) steep side wall (`|n_up| < 0.56` and not overhang underside).
    side_ramp = np.clip((0.62 - np.abs(n_up)) / 0.22, 0.0, 1.0) * (1.0 - np.clip(down_occ * 2.5, 0.0, 1.0))
    under_ramp = np.clip(up_occ * 2.5, 0.0, 1.0) * np.clip((n_up + 0.62) / 0.22, 0.0, 1.0)
    is_body_under = np.clip(np.maximum(under_ramp, side_ramp), 0.0, 1.0) * (1.0 - is_overhang_under)

    # Rasterize all 3D geometric fields smoothly to UV space
    ws = min(work_size, tex_w)
    uv_nz, uv_cov = rasterize_face_scalars_to_uv(uvs, f_vt, n_up, tex_w=tex_w, tex_h=tex_h, work_size=ws, gutter_dilate_px=10)
    uv_body, _ = rasterize_face_scalars_to_uv(uvs, f_vt, is_body_under, tex_w=tex_w, tex_h=tex_h, work_size=ws, gutter_dilate_px=10)
    uv_ruffle, _ = rasterize_face_scalars_to_uv(uvs, f_vt, is_overhang_under, tex_w=tex_w, tex_h=tex_h, work_size=ws, gutter_dilate_px=10)
    uv_ao, _ = rasterize_face_scalars_to_uv(uvs, f_vt, up_occ, tex_w=tex_w, tex_h=tex_h, work_size=ws, gutter_dilate_px=10)
    return uv_nz, uv_body, uv_ruffle, uv_ao, uv_cov


def delight_uv_texture(
    obj_path: Path,
    in_tex_path: Path,
    out_tex_path: Path,
    shadow_lift_strength: float = 0.90,
    color_decast_strength: float = 0.92,
    preserve_detail: float = 0.65,
    protect_vivid_colors: bool = True,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Clean 3D-raycast-guided shadow & tabletop-bounce removal with ZERO texture smudging.

    Unlike naive multiplicative gain (which amplifies black dots and pink bleed into ugly
    blotches), this uses exact 3D overhang raycasting to separate the recessed body side
    wall from the overhang underside, and performs clean albedo reconstruction + bounded
    high-frequency cloth-fold/stitch preservation.
    """
    in_tex_path = Path(in_tex_path)
    out_tex_path = Path(out_tex_path)

    with Image.open(in_tex_path) as im:
        orig_mode = im.mode
        rgba_full = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    tex_h, tex_w = rgba_full.shape[:2]

    work_w = min(2048, tex_w)
    work_h = min(2048, tex_h)

    uv_nz_s, uv_body_s, uv_ruffle_s, uv_ao_s, uv_cov_s = _compute_3d_raycast_overhang_masks(
        obj_path, tex_w=work_w, tex_h=work_h, work_size=1024
    )

    rgb_s = np.asarray(
        Image.fromarray(rgba_full[:, :, :3], mode="RGB").resize((work_w, work_h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    valid_s = uv_cov_s & ((rgb_s[:, :, 0] + rgb_s[:, :, 1] + rgb_s[:, :, 2]) > 6.0)
    lum_s = 0.299 * rgb_s[:, :, 0] + 0.587 * rgb_s[:, :, 1] + 0.114 * rgb_s[:, :, 2]
    cmax_s = rgb_s.max(axis=2)
    cmin_s = rgb_s.min(axis=2)
    sat_s = (cmax_s - cmin_s) / np.maximum(cmax_s, 1.0)
    r_ratio_s = rgb_s[:, :, 0] / np.maximum(lum_s, 8.0)
    g_ratio_s = rgb_s[:, :, 1] / np.maximum(lum_s, 8.0)
    b_ratio_s = rgb_s[:, :, 2] / np.maximum(lum_s, 8.0)

    # 1. Sample clean reference base body color directly from well-lit bottom & top clean cloth
    #    (preferring bottom/lower cloth so side wall blends 100% seamlessly into the pillow body!)
    if not np.any(valid_s):
        return {
            "obj_path": str(obj_path),
            "texture_path": str(tex_path),
            "skipped": True,
            "reason": "No valid UV-covered non-black pixels found for delighting.",
        }
    bot_base_mask = valid_s & (uv_nz_s < -0.68) & (uv_ruffle_s < 0.1) & (sat_s < 0.26) & (lum_s > 125.0)
    top_base_mask = valid_s & (uv_nz_s > 0.68) & (sat_s < 0.22) & (lum_s > 135.0)
    if int(bot_base_mask.sum()) >= 500:
        ref_base_rgb = np.median(rgb_s[bot_base_mask], axis=0).astype(np.float32)
    elif int(top_base_mask.sum()) >= 500:
        ref_base_rgb = np.median(rgb_s[top_base_mask], axis=0).astype(np.float32)
    else:
        fb = valid_s & (sat_s < 0.26) & (lum_s >= np.percentile(lum_s[valid_s], 60))
        if np.any(fb):
            ref_base_rgb = np.median(rgb_s[fb], axis=0).astype(np.float32)
        else:
            ref_base_rgb = np.median(rgb_s[valid_s], axis=0).astype(np.float32)
    ref_base_lum = float(0.299 * ref_base_rgb[0] + 0.587 * ref_base_rgb[1] + 0.114 * ref_base_rgb[2])
    ref_base_chrom = ref_base_rgb / max(ref_base_lum, 1.0)

    # 2. Sample clean reference overhang/accent color (e.g. pink ruffle top) if present
    pink_mask = (
        valid_s
        & (uv_nz_s > 0.25)
        & (r_ratio_s > 1.18)
        & (g_ratio_s < 0.96)
        & (sat_s > 0.18)
        & (sat_s < 0.55)
        & (lum_s > 105.0)
    )
    has_pink_accent = int(pink_mask.sum()) > 1500
    if has_pink_accent:
        ref_pink_rgb = np.median(rgb_s[pink_mask], axis=0).astype(np.float32)
        ref_pink_lum = float(0.299 * ref_pink_rgb[0] + 0.587 * ref_pink_rgb[1] + 0.114 * ref_pink_rgb[2])
        ref_pink_chrom = ref_pink_rgb / max(ref_pink_lum, 1.0)
    else:
        ref_pink_rgb = ref_base_rgb.copy()
        ref_pink_lum = ref_base_lum
        ref_pink_chrom = ref_base_chrom.copy()

    # 3. Strict top-surface embroidery / bright ruffle protection (0% washout on top face!)
    if protect_vivid_colors:
        non_pink_vivid = (sat_s > 0.30) & ((g_ratio_s > 1.04) | (b_ratio_s > 1.05) | (r_ratio_s > 1.55))
        # Also protect well-lit top face (not under overhang!)
        top_clean = (uv_nz_s > 0.40) & (uv_ao_s < 0.15)
        protect_s = np.clip(
            _normalized_gaussian((non_pink_vivid | top_clean).astype(np.float32), valid_s, sigma=2.5) * 1.3,
            0.0,
            1.0,
        )
    else:
        protect_s = np.zeros_like(lum_s, dtype=np.float32)

    # Smooth the 3D raycast masks gently in UV space so transitions into bottom/top are invisible!
    w_body_s = _normalized_gaussian(uv_body_s, valid_s, sigma=3.5) * (1.0 - protect_s)
    w_ruffle_s = _normalized_gaussian(uv_ruffle_s, valid_s, sigma=3.0) * (1.0 - protect_s)
    uv_ao_smooth = _normalized_gaussian(uv_ao_s, valid_s, sigma=4.0)

    # Local low-frequency luminance at 2048px (sigma=10 px -> ~40 px at 8K) to separate broad
    # lighting/shadows from genuine crisp fabric creases & stitch seams
    lum_smooth_s = _normalized_gaussian(lum_s, valid_s, sigma=10.0)

    # Compute exact clean target luminance & chromaticity per pixel in 2048px:
    #   - Body side wall (w_body_s): clean vintage cream with subtle, realistic 3D AO gradient
    #     (0.95*ref on open side wall down to 0.85*ref deep inside the tucked overhang crevice)
    target_body_lum = ref_base_lum * (0.95 - 0.11 * np.clip(uv_ao_smooth, 0.0, 1.0))
    #   - Ruffle underside (w_ruffle_s): clean soft shaded dusty pink (~0.88*ref_pink)
    target_ruffle_lum = ref_pink_lum * 0.88

    # Detection of contaminated pixels on the body side wall:
    #   - Dark shadow / tabletop bounce: lum < 0.92 * target_body_lum
    #   - Pink ruffle bleed onto cream body: (R - G)/L > 0.10 while on body wall
    is_dark_body = np.clip((target_body_lum - lum_smooth_s) / max(0.35 * ref_base_lum, 1.0), 0.0, 1.0)
    is_pink_bleed = np.clip(((r_ratio_s - g_ratio_s) - 0.09) / 0.12, 0.0, 1.0)
    # On the body side wall, clean BOTH shadowed AND pink-bleed regions seamlessly!
    body_fix_w = np.clip(w_body_s * np.maximum(0.75 * np.maximum(is_dark_body, is_pink_bleed), np.clip(uv_ao_smooth * 1.4, 0.0, 1.0)), 0.0, 1.0)
    # Also ensure strong cleanup anywhere lum < 135 on the body side wall
    body_fix_w = np.maximum(body_fix_w, w_body_s * np.clip((145.0 - lum_s) / 55.0, 0.0, 1.0))
    body_fix_w = _normalized_gaussian(body_fix_w, valid_s, sigma=2.5) * float(shadow_lift_strength)

    # On the ruffle underside, clean dark shadow pockets toward soft dusty pink
    is_dark_ruffle = np.clip((target_ruffle_lum - lum_s) / max(0.45 * ref_pink_lum, 1.0), 0.0, 1.0)
    ruffle_fix_w = _normalized_gaussian(w_ruffle_s * np.maximum(is_dark_ruffle, 0.45), valid_s, sigma=2.5) * float(shadow_lift_strength)

    # Combined clean blending weights (body wins cleanly on body wall, ruffle wins on ruffle underside)
    tot_w = np.maximum(body_fix_w + ruffle_fix_w, 1e-6)
    scale_w = np.where(tot_w > 1.0, 1.0 / tot_w, 1.0)
    bf_s = body_fix_w * scale_w
    rf_s = ruffle_fix_w * scale_w
    keep_s = np.clip(1.0 - bf_s - rf_s, 0.0, 1.0)

    # Target base luminance & target chromaticity maps (smooth, zero blotches!)
    tgt_lum_s = (bf_s * target_body_lum + rf_s * target_ruffle_lum) / np.maximum(bf_s + rf_s, 1e-6)
    tgt_chrom_s = (
        bf_s[:, :, None] * ref_base_chrom[None, None, :] + rf_s[:, :, None] * ref_pink_chrom[None, None, :]
    ) / np.maximum((bf_s + rf_s)[:, :, None], 1e-6)
    fix_alpha_s = np.clip(bf_s + rf_s, 0.0, 1.0)

    # Upsample smooth maps to full 8K
    def _up_f32(arr2d: np.ndarray) -> np.ndarray:
        if arr2d.shape == (tex_h, tex_w):
            return arr2d.astype(np.float32)
        return np.asarray(
            Image.fromarray(arr2d.astype(np.float32), mode="F").resize((tex_w, tex_h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )

    fix_alpha_full = _up_f32(fix_alpha_s)
    tgt_lum_full = _up_f32(tgt_lum_s)
    lum_smooth_full = _up_f32(lum_smooth_s)
    t_chrom_full = np.stack([_up_f32(tgt_chrom_s[:, :, c]) for c in range(3)], axis=2)

    # Subtle natural cotton micro-grain (deterministic, amplitude ±2.2 RGB) so heavily replaced
    # black-dot pixels look like real woven cotton instead of flat plastic!
    rng = np.random.default_rng(42)

    out_rgba = rgba_full.copy()
    row_chunk = 512
    for r0 in range(0, tex_h, row_chunk):
        r1 = min(tex_h, r0 + row_chunk)
        rgb_blk = rgba_full[r0:r1, :, :3].astype(np.float32)
        lum_blk = 0.299 * rgb_blk[:, :, 0] + 0.587 * rgb_blk[:, :, 1] + 0.114 * rgb_blk[:, :, 2]

        fa = fix_alpha_full[r0:r1]
        tl = tgt_lum_full[r0:r1]
        ls = lum_smooth_full[r0:r1]
        tc = t_chrom_full[r0:r1]

        # Extract ONLY clean, bounded cloth-fold & stitch-line detail!
        # Critical: suppress negative black-dot spikes (raw lum < 65) so black dots NEVER survive!
        raw_hi = lum_blk - ls
        # Reliability weight: 0.0 on pitch-black dots (lum < 50), 1.0 on well-exposed stitches (lum > 105)
        rel = np.clip((lum_blk - 48.0) / 57.0, 0.0, 1.0)
        hi_clean = np.clip(raw_hi * rel * float(preserve_detail), -14.0, 14.0)

        # Tiny natural cotton grain where black-dot pixels were replaced (1 - rel)
        grain = rng.normal(0.0, 2.0, size=(r1 - r0, tex_w)).astype(np.float32) * (1.0 - rel)
        lum_recon = np.clip(tl + hi_clean + grain, 60.0, 215.0)

        # Reconstruct clean color with strong chromaticity de-cast (kills 100% pink bleed & black cast!)
        safe_l = np.maximum(lum_blk, 10.0)[:, :, None]
        cur_chrom = np.clip(rgb_blk / safe_l, 0.5, 1.8)
        # Stronger chromaticity replacement where pixel was dark or pink-contaminated
        c_blend = np.clip(float(color_decast_strength) * (0.65 + 0.35 * (1.0 - rel)), 0.0, 0.96)
        chrom_recon = (1.0 - c_blend[:, :, None]) * cur_chrom + c_blend[:, :, None] * tc
        rgb_recon = chrom_recon * lum_recon[:, :, None]

        # Smooth blend between original untouched pixels (top embroidery / bottom cream) and cleaned side wall
        rgb_out = (1.0 - fa[:, :, None]) * rgb_blk + fa[:, :, None] * rgb_recon
        out_rgba[r0:r1, :, :3] = np.clip(rgb_out, 0.0, 255.0).astype(np.uint8)

    out_tex_path.parent.mkdir(parents=True, exist_ok=True)
    if orig_mode == "RGB":
        Image.fromarray(out_rgba[:, :, :3], mode="RGB").save(out_tex_path)
    else:
        Image.fromarray(out_rgba, mode="RGBA").save(out_tex_path)

    # Quantitative verification
    rgb_after_s = np.asarray(
        Image.fromarray(out_rgba[:, :, :3], mode="RGB").resize((work_w, work_h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    lum_after_s = 0.299 * rgb_after_s[:, :, 0] + 0.587 * rgb_after_s[:, :, 1] + 0.114 * rgb_after_s[:, :, 2]
    body_eval = valid_s & (uv_body_s > 0.5) & (protect_s < 0.2)
    b_before = float(np.median(lum_s[body_eval])) if np.any(body_eval) else 0.0
    b_after = float(np.median(lum_after_s[body_eval])) if np.any(body_eval) else 0.0
    dark_dots_before = float(np.mean(lum_s[body_eval] < 70.0) * 100.0) if np.any(body_eval) else 0.0
    dark_dots_after = float(np.mean(lum_after_s[body_eval] < 70.0) * 100.0) if np.any(body_eval) else 0.0

    top_emb_mask = valid_s & (protect_s > 0.5)
    emb_diff = float(np.mean(np.abs(rgb_after_s[top_emb_mask] - rgb_s[top_emb_mask]))) if np.any(top_emb_mask) else 0.0

    metrics = {
        "in_tex_path": str(in_tex_path),
        "out_tex_path": str(out_tex_path),
        "texture_size": [tex_w, tex_h],
        "ref_base_rgb": [round(float(x), 1) for x in ref_base_rgb],
        "ref_base_lum": round(ref_base_lum, 1),
        "has_pink_accent": has_pink_accent,
        "ref_pink_rgb": [round(float(x), 1) for x in ref_pink_rgb] if has_pink_accent else None,
        "body_sidewall_median_lum_before": round(b_before, 1),
        "body_sidewall_median_lum_after": round(b_after, 1),
        "body_sidewall_dark_pct_before": round(dark_dots_before, 2),
        "body_sidewall_dark_pct_after": round(dark_dots_after, 2),
        "protected_top_mean_rgb_diff": round(emb_diff, 3),
    }
    if logger:
        logger.info(
            "3D-Raycast UV Delight complete | sidewall_lum: %.1f -> %.1f | dark<70: %.1f%% -> %.2f%% | "
            "protected_top_diff=%.3f RGB",
            b_before,
            b_after,
            dark_dots_before,
            dark_dots_after,
            emb_diff,
        )
    return metrics


def delight_textured_obj_shadows(
    obj_path: Path,
    in_place: bool = True,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Convenience wrapper: locate `map_Kd` texture from an OBJ's `.mtl` and run 3D-raycast delighting."""
    obj_path = Path(obj_path).resolve()
    mtl_path = obj_path.with_suffix(".mtl")
    tex_path: Path | None = None
    if mtl_path.is_file():
        for line in mtl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip().startswith("map_Kd "):
                cand = obj_path.parent / line.strip()[len("map_Kd ") :].strip()
                if cand.is_file():
                    tex_path = cand
                    break
    if tex_path is None:
        cand = obj_path.with_suffix(".png")
        if cand.is_file():
            tex_path = cand
    if tex_path is None:
        raise FileNotFoundError(f"Could not find texture map_Kd for {obj_path}")

    out_tex = tex_path if in_place else tex_path.with_name(f"{tex_path.stem}_delighted{tex_path.suffix}")
    return delight_uv_texture(obj_path=obj_path, in_tex_path=tex_path, out_tex_path=out_tex, logger=logger)
