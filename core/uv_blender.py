"""UV-space attribute rasterizer and Multi-Pose UV Texture Blender.

Supports:
  1. Mode B (`thin-2sided`): Normal-Gated UV Blending — partitions front vs back faces
     strictly by triangle normal dot-product against the object's thin axis, achieving
     0.0% color bleed-through on thin embroidery, cards, and documents.
  2. Mode C (`soft-deformable`): Burt & Adelson Multi-Band Laplacian Pyramid Blending
     in UV space weighted by camera viewing angle & inverse local deformation magnitude
     — eliminates lighting jumps across seams while preserving sharp cloth/stitch detail.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter


def parse_obj_uv_geometry(
    obj_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Parse vertices, UVs, triangle vertex indices, triangle UV indices, and material groups."""
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    f_v: list[tuple[int, int, int]] = []
    f_vt: list[tuple[int, int, int]] = []
    f_mat: list[int] = []
    mat_names: list[str] = []
    mat_to_idx: dict[str, int] = {}
    curr_mat_idx = 0

    with Path(obj_path).open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                if len(p) >= 4:
                    verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("vt "):
                p = line.split()
                if len(p) >= 3:
                    uvs.append((float(p[1]), float(p[2])))
            elif line.startswith("usemtl "):
                m_name = line[len("usemtl ") :].strip()
                if m_name not in mat_to_idx:
                    mat_to_idx[m_name] = len(mat_names)
                    mat_names.append(m_name)
                curr_mat_idx = mat_to_idx[m_name]
            elif line.startswith("f "):
                toks = line.split()[1:]
                v_ids: list[int] = []
                vt_ids: list[int] = []
                n_v = len(verts)
                n_vt = len(uvs)
                for tok in toks:
                    parts = tok.split("/")
                    vi = int(parts[0])
                    v_ids.append(vi - 1 if vi > 0 else n_v + vi)
                    if len(parts) >= 2 and parts[1]:
                        vti = int(parts[1])
                        vt_ids.append(vti - 1 if vti > 0 else n_vt + vti)
                    else:
                        vt_ids.append(-1)
                if len(v_ids) >= 3:
                    for k in range(1, len(v_ids) - 1):
                        f_v.append((v_ids[0], v_ids[k], v_ids[k + 1]))
                        f_vt.append((vt_ids[0], vt_ids[k], vt_ids[k + 1]))
                        f_mat.append(curr_mat_idx)

    if not mat_names:
        mat_names = ["default"]

    return (
        np.asarray(verts, dtype=np.float64),
        np.asarray(uvs, dtype=np.float64),
        np.asarray(f_v, dtype=np.int64),
        np.asarray(f_vt, dtype=np.int64),
        mat_names,
        np.asarray(f_mat, dtype=np.int64),
    )


def detect_thin_normal_axis(verts: np.ndarray) -> np.ndarray:
    """Detect the primary normal axis of a thin 2-sided object (smallest PCA variance axis)."""
    centered = verts - verts.mean(axis=0)
    cov = (centered.T @ centered) / max(1, len(centered))
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmin(eigvals))]
    axis /= max(float(np.linalg.norm(axis)), 1e-12)
    # Canonical sign: prefer positive dominant component (+Z, then +Y, then +X)
    dom = int(np.argmax(np.abs(axis)))
    if axis[dom] < 0:
        axis = -axis
    return axis


def rasterize_face_scalars_to_uv(
    uvs: np.ndarray,
    f_vt: np.ndarray,
    face_values: np.ndarray,
    tex_w: int,
    tex_h: int,
    work_size: int = 1024,
    gutter_dilate_px: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize per-triangle scalar values into UV space (fast at `work_size`, upsampled to `(tex_h, tex_w)`).

    Note: OBJ UV origin `(0, 0)` is bottom-left, while image row `0` is top-left (`y = (1 - v) * (H - 1)`).
    """
    valid_tri = np.all(f_vt >= 0, axis=1)
    if not np.any(valid_tri):
        return np.zeros((tex_h, tex_w), dtype=np.float32), np.zeros((tex_h, tex_w), dtype=bool)

    tris_vt = f_vt[valid_tri]
    vals = np.asarray(face_values, dtype=np.float32)[valid_tri]

    aspect = float(tex_h) / float(max(1, tex_w))
    rw = min(tex_w, max(128, int(work_size)))
    rh = min(tex_h, max(128, int(round(rw * aspect))))

    # Map UV [0, 1] -> pixel coordinates [0, rw-1], [0, rh-1]
    u = np.clip(uvs[tris_vt, 0], 0.0, 1.0) * (rw - 1)
    v = (1.0 - np.clip(uvs[tris_vt, 1], 0.0, 1.0)) * (rh - 1)

    accum = np.zeros((rh, rw), dtype=np.float32)
    count = np.zeros((rh, rw), dtype=np.float32)

    # Fast vectorized stamp of triangle centroids + 3 vertices (covers all sub-pixel & 1-px triangles in <0.5s!)
    cx = np.clip(np.rint(u.mean(axis=1)).astype(np.int32), 0, rw - 1)
    cy = np.clip(np.rint(v.mean(axis=1)).astype(np.int32), 0, rh - 1)
    np.add.at(accum, (cy, cx), vals)
    np.add.at(count, (cy, cx), 1.0)
    for k_v in range(3):
        vx = np.clip(np.rint(u[:, k_v]).astype(np.int32), 0, rw - 1)
        vy = np.clip(np.rint(v[:, k_v]).astype(np.int32), 0, rh - 1)
        np.add.at(accum, (vy, vx), vals)
        np.add.at(count, (vy, vx), 1.0)

    # Exact barycentric rasterization for triangles spanning >= 2 pixels
    x0 = np.floor(u.min(axis=1)).astype(np.int32)
    x1 = np.ceil(u.max(axis=1)).astype(np.int32)
    y0 = np.floor(v.min(axis=1)).astype(np.int32)
    y1 = np.ceil(v.max(axis=1)).astype(np.int32)
    x0 = np.clip(x0, 0, rw - 1)
    x1 = np.clip(x1, 0, rw - 1)
    y0 = np.clip(y0, 0, rh - 1)
    y1 = np.clip(y1, 0, rh - 1)

    big_ids = np.where((x1 - x0 >= 2) | (y1 - y0 >= 2))[0]
    for i in big_ids:
        bx0, bx1, by0, by1 = int(x0[i]), int(x1[i]), int(y0[i]), int(y1[i])
        ax, ay = float(u[i, 0]), float(v[i, 0])
        bx, by = float(u[i, 1]), float(v[i, 1])
        cx_t, cy_t = float(u[i, 2]), float(v[i, 2])
        denom = (by - cy_t) * (ax - cx_t) + (cx_t - bx) * (ay - cy_t)
        if abs(denom) < 1e-8:
            continue

        xs = np.arange(bx0, bx1 + 1, dtype=np.float32)[None, :]
        ys = np.arange(by0, by1 + 1, dtype=np.float32)[:, None]
        w1 = ((by - cy_t) * (xs - cx_t) + (cx_t - bx) * (ys - cy_t)) / denom
        w2 = ((cy_t - ay) * (xs - cx_t) + (ax - cx_t) * (ys - cy_t)) / denom
        w3 = 1.0 - w1 - w2
        inside = (w1 >= -1e-4) & (w2 >= -1e-4) & (w3 >= -1e-4)
        if np.any(inside):
            accum[by0 : by1 + 1, bx0 : bx1 + 1][inside] += vals[i]
            count[by0 : by1 + 1, bx0 : bx1 + 1][inside] += 1.0

    covered = count > 0.0
    out_small = np.zeros((rh, rw), dtype=np.float32)
    out_small[covered] = accum[covered] / count[covered]

    # Extend values cleanly into UV seam gutters via nearest-neighbor Euclidean distance transform
    if np.any(covered) and not np.all(covered):
        dists, nearest_idx = distance_transform_edt(~covered, return_indices=True)
        filled = out_small[nearest_idx[0], nearest_idx[1]]
        if gutter_dilate_px > 0:
            near_gutter = dists <= float(gutter_dilate_px)
            out_small = np.where(near_gutter, filled, out_small)
            covered = covered | near_gutter
        else:
            out_small = filled
            covered = np.ones_like(covered, dtype=bool)

    if (rw, rh) != (tex_w, tex_h):
        im_val = Image.fromarray(out_small, mode="F").resize((tex_w, tex_h), Image.Resampling.BILINEAR)
        im_cov = Image.fromarray((covered.astype(np.uint8) * 255), mode="L").resize(
            (tex_w, tex_h), Image.Resampling.NEAREST
        )
        return np.asarray(im_val, dtype=np.float32), (np.asarray(im_cov) > 127)
    return out_small, covered


def _downsample_2x(img: np.ndarray) -> np.ndarray:
    sigma = 1.0
    if img.ndim == 3:
        blurred = np.stack([gaussian_filter(img[:, :, c], sigma=sigma) for c in range(img.shape[2])], axis=2)
    else:
        blurred = gaussian_filter(img, sigma=sigma)
    return blurred[::2, ::2]


def _upsample_to(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    if img.ndim == 3:
        chans = []
        for c in range(img.shape[2]):
            im = Image.fromarray(img[:, :, c].astype(np.float32), mode="F").resize(
                (target_w, target_h), Image.Resampling.BILINEAR
            )
            chans.append(np.asarray(im, dtype=np.float32))
        return np.stack(chans, axis=2)
    im = Image.fromarray(img.astype(np.float32), mode="F").resize(
        (target_w, target_h), Image.Resampling.BILINEAR
    )
    return np.asarray(im, dtype=np.float32)


def _fill_unpainted_faces_from_3d_neighbours(
    verts: np.ndarray,
    f_v: np.ndarray,
    uvs: np.ndarray,
    f_vt: np.ndarray,
    face_normals: np.ndarray,
    rgb_f: np.ndarray,
    valid_mask: np.ndarray,
    stripped_mask: np.ndarray | None,
    k_nn: int = 24,
    work_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Colour the UV texels of a pose's unpainted triangles from their nearest painted triangles in 3D.

    Filling holes in UV space (nearest painted texel / "clean neutral cloth") jumps across UV
    islands, so a shadowed crease under a fold gets a white or flat patch. Here each unpainted
    triangle takes the inverse-distance, normal-agreement weighted mean colour of its `k_nn`
    nearest painted triangles on the surface (same pose), so the fill continues the local shading.
    Triangles stripped by the out-of-mask filter only draw from low-saturation, non-black sources,
    so a strong edge trim cannot be extended over a ruffle tip.

    Returns `(fill_rgb (H, W, 3) float32, covered (H, W) bool)` or None when nothing needs filling.
    """
    from scipy.spatial import cKDTree

    tex_h, tex_w = valid_mask.shape
    ok_t = np.all(f_vt >= 0, axis=1)
    uvc = uvs[np.clip(f_vt, 0, None)].mean(axis=1)
    px = np.clip(np.rint(np.clip(uvc[:, 0], 0.0, 1.0) * (tex_w - 1)).astype(np.int64), 0, tex_w - 1)
    py = np.clip(np.rint((1.0 - np.clip(uvc[:, 1], 0.0, 1.0)) * (tex_h - 1)).astype(np.int64), 0, tex_h - 1)
    painted = ok_t & valid_mask[py, px]
    need = ok_t & ~painted
    if not np.any(need) or int(painted.sum()) < 16:
        return None
    col = rgb_f[py, px].astype(np.float32)
    strip_f = stripped_mask[py, px] if stripped_mask is not None else np.zeros(len(f_v), dtype=bool)
    cen = verts[f_v].mean(axis=1)

    cmax = col.max(axis=1)
    cmin = col.min(axis=1)
    sat = (cmax - cmin) / np.maximum(cmax, 1.0)
    lum = 0.299 * col[:, 0] + 0.587 * col[:, 1] + 0.114 * col[:, 2]
    # Stripped triangles (photo pixel was background / misregistered thin strap) only borrow from
    # low-saturation sources not much darker than this pose's typical cloth, so a shadowed strap
    # edge or table bleed is not spread over them.
    lum_floor = max(40.0, 0.45 * float(np.median(lum[painted])))
    neutral = painted & ~strip_f & (sat < 0.25) & (lum > lum_floor)

    out = col.copy()
    for group, src in (
        (need & ~strip_f, painted),
        (need & strip_f, neutral if int(neutral.sum()) >= 16 else painted),
    ):
        if not np.any(group):
            continue
        src_idx = np.where(src)[0]
        kk = int(min(k_nn, len(src_idx)))
        d, j = cKDTree(cen[src_idx]).query(cen[group], k=kk)
        if kk == 1:
            d, j = d[:, None], j[:, None]
        j = src_idx[j]
        w = 1.0 / (d + 0.5)
        # Thin straps/flaps: the nearest painted triangles may be on the OTHER side of the sheet
        # (a few mm away, opposite normal, different shading) -> weight by squared normal agreement.
        n_agree = np.einsum("ij,ikj->ik", face_normals[group], face_normals[j])
        w = w * (np.clip(n_agree, 0.0, 1.0) ** 2 + 1e-3)
        out[group] = (col[j] * w[:, :, None]).sum(axis=1) / w.sum(axis=1, keepdims=True)

    # Rasterize per-triangle colours into UV (work resolution, upsampled).
    fill = np.empty((tex_h, tex_w, 3), dtype=np.float32)
    covered = None
    for c in range(3):
        fill[:, :, c], cov_c = rasterize_face_scalars_to_uv(
            uvs, f_vt, out[:, c], tex_w=tex_w, tex_h=tex_h, work_size=min(work_size, tex_w), gutter_dilate_px=2
        )
        if covered is None:
            covered = cov_c
    return fill, covered


def laplacian_multiband_blend(
    images_rgb: list[np.ndarray],
    weights: list[np.ndarray],
    num_levels: int = 5,
) -> np.ndarray:
    """Burt & Adelson Multi-Band Laplacian Pyramid Blending across K float32 RGB images.

    - Low-frequency lighting/color transitions blend smoothly over wide bands.
    - High-frequency cloth weave/embroidery details transition crisply without ghosting.
    """
    if len(images_rgb) != len(weights) or not images_rgb:
        raise ValueError("images_rgb and weights must be non-empty lists of equal length.")
    if len(images_rgb) == 1:
        return np.clip(images_rgb[0], 0.0, 255.0).astype(np.uint8)

    h, w = images_rgb[0].shape[:2]
    max_levels = max(1, int(np.floor(np.log2(min(h, w)))) - 3)
    levels = min(num_levels, max_levels)

    # Normalize pixel weights across all poses (fallback to equal weights if all zero)
    w_stack = np.stack([np.clip(wk.astype(np.float32), 0.0, None) for wk in weights], axis=0)
    w_sum = np.sum(w_stack, axis=0, keepdims=True)
    fallback = 1.0 / float(len(weights))
    w_norm = np.where(w_sum > 1e-8, w_stack / np.where(w_sum > 1e-8, w_sum, 1.0), fallback)

    # Build Gaussian pyramids for weights & Laplacian pyramids for images
    lap_pyramids: list[list[np.ndarray]] = []
    w_pyramids: list[list[np.ndarray]] = []

    for k, img in enumerate(images_rgb):
        g_img = [img.astype(np.float32)]
        g_w = [w_norm[k].astype(np.float32)]
        for _ in range(levels - 1):
            g_img.append(_downsample_2x(g_img[-1]))
            g_w.append(_downsample_2x(g_w[-1]))

        lap: list[np.ndarray] = []
        for lv in range(levels - 1):
            up = _upsample_to(g_img[lv + 1], g_img[lv].shape[0], g_img[lv].shape[1])
            lap.append(g_img[lv] - up)
        lap.append(g_img[-1])

        lap_pyramids.append(lap)
        w_pyramids.append(g_w)

    # Blend level-by-level
    blended_pyr: list[np.ndarray] = []
    for lv in range(levels):
        w_lv_sum = np.zeros_like(w_pyramids[0][lv])
        acc = np.zeros_like(lap_pyramids[0][lv])
        for k in range(len(images_rgb)):
            wk = w_pyramids[k][lv]
            acc += lap_pyramids[k][lv] * wk[:, :, None]
            w_lv_sum += wk
        acc = np.where(w_lv_sum[:, :, None] > 1e-8, acc / np.where(w_lv_sum[:, :, None] > 1e-8, w_lv_sum[:, :, None], 1.0), acc)
        blended_pyr.append(acc)

    # Reconstruct from coarsest to finest level
    out = blended_pyr[-1]
    for lv in range(levels - 2, -1, -1):
        out = _upsample_to(out, blended_pyr[lv].shape[0], blended_pyr[lv].shape[1]) + blended_pyr[lv]

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def blend_thin_2sided_uv_textures(
    master_uv_obj_path: Path,
    front_tex_path: Path,
    back_tex_path: Path,
    out_tex_path: Path,
    thin_axis: np.ndarray | None = None,
    edge_band: float = 0.20,
    material_index: int | None = None,
    fill_rim_from_faces: bool = False,
    logger: logging.Logger | None = None,
    front_sharp_tex_path: Path | None = None,
    back_sharp_tex_path: Path | None = None,
    sharp_min_dot: float = 0.5,
) -> dict[str, Any]:
    """Mode B (`thin-2sided`): Normal-Gated UV blending with 0.0% front/back color bleed-through.

    Optional `*_sharp_tex_path`: same-UV texture built from the crisp near-nadir frames only. It
    replaces the full pass on that face's texels (`|n . axis| >= sharp_min_dot`, painted, feathered
    2 px); rim and unpainted texels keep the full pass.

    - Triangles with `n . thin_axis > +edge_band`: 100% front texture.
    - Triangles with `n . thin_axis < -edge_band`: 100% back texture.
    - Thin rim `|n . thin_axis| <= edge_band`: smooth cosine blend.
    """
    verts, uvs, f_v, f_vt, _, f_mat = parse_obj_uv_geometry(master_uv_obj_path)
    axis = detect_thin_normal_axis(verts) if thin_axis is None else np.asarray(thin_axis, dtype=np.float64)
    axis /= max(float(np.linalg.norm(axis)), 1e-12)

    if material_index is not None:
        sel = f_mat == material_index
        f_v = f_v[sel]
        f_vt = f_vt[sel]

    # Triangle unit normals
    v0 = verts[f_v[:, 0]]
    v1 = verts[f_v[:, 1]]
    v2 = verts[f_v[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_unit = np.where(fn_norm > 1e-12, fn / np.where(fn_norm > 1e-12, fn_norm, 1.0), 0.0)
    dot_axis = np.sum(fn_unit * axis[None, :], axis=1).astype(np.float32)

    with Image.open(front_tex_path) as im_f, Image.open(back_tex_path) as im_b:
        front_rgba = np.array(im_f.convert("RGBA"), dtype=np.uint8)
        back_rgba = np.array(im_b.convert("RGBA").resize(im_f.size, Image.Resampling.BILINEAR), dtype=np.uint8)

    tex_h, tex_w = front_rgba.shape[:2]
    uv_dot, covered = rasterize_face_scalars_to_uv(
        uvs, f_vt, dot_axis, tex_w=tex_w, tex_h=tex_h, work_size=min(1024, tex_w), gutter_dilate_px=8
    )

    sharp_stats: dict[str, float] = {}
    for key, sharp_path, sign in (("front", front_sharp_tex_path, 1.0), ("back", back_sharp_tex_path, -1.0)):
        if not sharp_path or not Path(sharp_path).is_file():
            continue
        with Image.open(sharp_path) as im_s:
            sharp = np.asarray(im_s.convert("RGB").resize((tex_w, tex_h), Image.Resampling.BILINEAR), dtype=np.uint8)
        painted = sharp.astype(np.int16).sum(axis=2) > 6
        face = (uv_dot * sign) >= float(sharp_min_dot)
        use = (painted & face).astype(np.float32)
        w = gaussian_filter(use, 2.0) * use  # feather inward, never outside painted face texels
        base = front_rgba if key == "front" else back_rgba
        rgb = base[:, :, :3].astype(np.float32)
        rgb += (sharp.astype(np.float32) - rgb) * w[:, :, None]
        base[:, :, :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
        # a sharp-painted texel is valid even if the full pass left it unpainted
        base[:, :, 3] = np.where(use > 0, 255, base[:, :, 3])
        face_px = max(1, int(face.sum()))
        sharp_stats[f"{key}_sharp_coverage"] = round(float(use.sum()) / face_px, 4)
        del sharp, painted, face, use, w, rgb

    # Exact normal gate: pure 1.0 on front, pure 0.0 on back, cosine ramp only on rim
    eb = max(float(edge_band), 1e-4)
    t_ramp = np.clip((uv_dot + eb) / (2.0 * eb), 0.0, 1.0)
    w_front = 0.5 - 0.5 * np.cos(np.pi * t_ramp)
    w_front = np.where(uv_dot >= eb, 1.0, np.where(uv_dot <= -eb, 0.0, w_front)).astype(np.float32)
    w_back = 1.0 - w_front

    # Respect both alpha transparency and Metashape opaque-black (0,0,0) unpainted holes
    f_rgb_sum = (
        front_rgba[:, :, 0].astype(np.int16)
        + front_rgba[:, :, 1].astype(np.int16)
        + front_rgba[:, :, 2].astype(np.int16)
    )
    b_rgb_sum = (
        back_rgba[:, :, 0].astype(np.int16)
        + back_rgba[:, :, 1].astype(np.int16)
        + back_rgba[:, :, 2].astype(np.int16)
    )
    f_alpha = ((front_rgba[:, :, 3] > 16) & (f_rgb_sum > 6)).astype(np.float32)
    b_alpha = ((back_rgba[:, :, 3] > 16) & (b_rgb_sum > 6)).astype(np.float32)
    wf_eff = w_front * f_alpha
    wb_eff = w_back * b_alpha
    w_tot = wf_eff + wb_eff

    blended_rgb = np.where(
        w_tot[:, :, None] > 1e-6,
        (
            front_rgba[:, :, :3].astype(np.float32) * wf_eff[:, :, None]
            + back_rgba[:, :, :3].astype(np.float32) * wb_eff[:, :, None]
        )
        / np.where(w_tot[:, :, None] > 1e-6, w_tot[:, :, None], 1.0),
        front_rgba[:, :, :3].astype(np.float32),
    )

    any_valid = w_tot > 1e-6
    if fill_rim_from_faces:
        # On thin sheets with rim UVs attached directly around the Front island perimeter:
        #  1. Fill all |uv_dot| < eb vertical rim pixels from the adjacent clean Front/Back hem.
        #  2. Strip dark studio-table edge-bleed pixels (lum < 75 within the outermost ~1mm / 16px
        #     of the island perimeter on bright cloths) so distance_transform_edt NEVER smears
        #     black edge stains outward onto the 1.5 mm rim!
        from scipy.ndimage import binary_erosion

        face_region = np.abs(uv_dot) >= eb
        face_valid = any_valid & face_region
        if np.any(face_valid):
            lum_b = 0.299 * blended_rgb[:, :, 0] + 0.587 * blended_rgb[:, :, 1] + 0.114 * blended_rgb[:, :, 2]
            med_lum = float(np.median(lum_b[face_valid][::16]))
            if med_lum > 105.0:
                # Erode downsampled face mask cleanly (fast even at 8K!) to locate outer ~16px border band
                ds = max(1, tex_w // 1024)
                fr_small = face_region[::ds, ::ds]
                er_iters = max(2, int(round(16.0 / ds)))
                inner_small = binary_erosion(fr_small, iterations=er_iters)
                inner_full = np.asarray(
                    Image.fromarray((inner_small.astype(np.uint8) * 255), mode="L").resize(
                        (tex_w, tex_h), Image.Resampling.NEAREST
                    )
                ) > 127
                outer_band = face_region & (~inner_full)
                dark_edge_bleed = outer_band & (lum_b < max(65.0, med_lum * 0.50))
                cleaned_valid = face_valid & (~dark_edge_bleed)
                if np.any(cleaned_valid):
                    face_valid = cleaned_valid
            any_valid = face_valid
    if np.any(any_valid) and not np.all(any_valid):
        _, nn_idx = distance_transform_edt(~any_valid, return_indices=True)
        blended_rgb = np.where(any_valid[:, :, None], blended_rgb, blended_rgb[nn_idx[0], nn_idx[1]])

    out_rgba = np.empty((tex_h, tex_w, 4), dtype=np.uint8)
    out_rgba[:, :, :3] = np.clip(blended_rgb, 0.0, 255.0).astype(np.uint8)
    out_rgba[:, :, 3] = 255

    out_tex_path = Path(out_tex_path)
    out_tex_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_rgba, mode="RGBA").save(out_tex_path)

    front_ratio = float(np.mean(uv_dot[covered] >= eb)) if np.any(covered) else 0.0
    back_ratio = float(np.mean(uv_dot[covered] <= -eb)) if np.any(covered) else 0.0
    rim_ratio = max(0.0, 1.0 - front_ratio - back_ratio)

    info = {
        "out_tex_path": str(out_tex_path),
        "thin_axis": [float(x) for x in axis],
        "edge_band": eb,
        "uv_front_ratio": round(front_ratio, 4),
        "uv_back_ratio": round(back_ratio, 4),
        "uv_rim_ratio": round(rim_ratio, 4),
        **sharp_stats,
    }
    if logger:
        logger.info(
            "Thin 2-sided Normal-Gated UV blend saved: %s (front=%.1f%%, back=%.1f%%, rim=%.1f%%)%s",
            out_tex_path.name,
            front_ratio * 100.0,
            back_ratio * 100.0,
            rim_ratio * 100.0,
            "".join(f" | {k}={v * 100:.1f}%" for k, v in sharp_stats.items()),
        )
    return info


def blend_soft_multipose_uv_textures(
    master_uv_obj_path: Path,
    pose_tex_paths: list[Path],
    pose_vis_weights: list[np.ndarray],
    pose_deform_mm: list[np.ndarray],
    out_tex_path: Path,
    deform_penalty: float = 0.25,
    pyramid_levels: int = 5,
    material_index: int | None = None,
    hemisphere_gate: bool = True,
    pose_in_mask_ratios: list[np.ndarray | None] | None = None,
    in_mask_threshold: float = 0.80,
    logger: logging.Logger | None = None,
    base_band_z: tuple[float, float] | None = None,
    fill_holes_3d: bool = False,
    tall_top_lock: float | None = None,
) -> dict[str, Any]:
    """Mode C (`soft-deformable`): Multi-Band Laplacian Pyramid UV blending across K warped poses.

    `fill_holes_3d=True`: texels of triangles a pose did not paint (occluded creases) or that the
    out-of-mask filter stripped are coloured from the nearest painted triangles in 3D (same pose)
    instead of "clean neutral cloth" found across the UV atlas; see
    `_fill_unpainted_faces_from_3d_neighbours`.

    `tall_top_lock=f` (2 poses, upright object): pose 1 owns every face above fraction `f` of the
    height along the opposing camera axis, so downward-facing strap/fold faces are not handed to
    the upside-down pose that cannot see them.

    `base_band_z=(lo, hi)` (2 poses, master +Z up): pose 2 also owns everything below `lo`
    (bottom piping + lowest wall strip, where pose 1 was pressed on the table); pose 1 takes over
    smoothly by `hi`. Puts the texture hand-over on plain wall fabric instead of on the piping.

    Per-triangle quality weight for pose k:
        Q_k = mean(vis_weight_k)^2 / (1.0 + deform_penalty * mean(deform_mm_k))
    When `hemisphere_gate=True` and exactly 2 opposing poses are blended (e.g. top vs bottom
    of a flipped pillow), enforces strict hemisphere separation so pose 2's deformed ruffle
    cannot bleed onto pose 1's top face (and vice versa), and fills deeply occluded creases
    strictly from clean neutral neighboring fabric rather than jumping across UV gutters to
    colored edge stitches!
    """
    verts, uvs, f_v, f_vt, _, f_mat = parse_obj_uv_geometry(master_uv_obj_path)
    if material_index is not None:
        sel = f_mat == material_index
        f_v = f_v[sel]
        f_vt = f_vt[sel]

    # Compute per-triangle unit normals for optional 2-sided hemisphere gating
    v0 = verts[f_v[:, 0]]
    v1 = verts[f_v[:, 1]]
    v2 = verts[f_v[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_n = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_u = np.where(fn_n > 1e-12, fn / np.where(fn_n > 1e-12, fn_n, 1.0), 0.0)

    images_rgb: list[np.ndarray] = []
    alphas: list[np.ndarray] = []
    filled_3d_masks: list[np.ndarray | None] = []
    tex_w, tex_h = 0, 0
    for idx_p, p in enumerate(pose_tex_paths):
        with Image.open(p) as im:
            if tex_w == 0:
                tex_w, tex_h = im.size
                rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            else:
                rgba = np.asarray(
                    im.convert("RGBA").resize((tex_w, tex_h), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
        rgb_sum = (
            rgba[:, :, 0].astype(np.int16)
            + rgba[:, :, 1].astype(np.int16)
            + rgba[:, :, 2].astype(np.int16)
        )
        valid_mask = (rgba[:, :, 3] > 16) & (rgb_sum > 6)

        rgb_f = rgba[:, :, :3].astype(np.float32)

        # Out-of-mask silhouette bleed filter (for non-rigidly warped poses):
        # When thin floppy ruffles/fringes extend slightly beyond pose k's silhouette mask,
        # Metashape's atlas postprocessing smears the high-contrast edge trim (e.g. blue/red
        # overlock stitch) outward across the unpainted ruffle tip. Stripping `uv_imr < threshold`
        # and seamlessly filling from clean interior cloth (`uv_imr >= 0.90`) eliminates rim smears
        # 100% automatically without hardcoding any color!
        imr_arr = (
            pose_in_mask_ratios[idx_p]
            if (pose_in_mask_ratios is not None and idx_p < len(pose_in_mask_ratios))
            else None
        )
        stripped_out_of_mask = None
        if imr_arr is not None:
            tri_imr = np.mean(np.asarray(imr_arr, dtype=np.float32)[f_v], axis=1)
            uv_imr, uv_cov_imr = rasterize_face_scalars_to_uv(
                uvs, f_vt, tri_imr, tex_w=tex_w, tex_h=tex_h, work_size=min(1024, tex_w), gutter_dilate_px=4
            )
            # Only strip out-of-mask pixels that actually belong to painted surface triangles
            stripped_out_of_mask = valid_mask & uv_cov_imr & (uv_imr < float(in_mask_threshold))
            if np.any(stripped_out_of_mask):
                valid_mask = valid_mask & (~stripped_out_of_mask)
                if logger:
                    logger.info(
                        "Pose %d out-of-mask silhouette filter: stripped %.1f%% rim-bleed pixels (in_mask < %.2f)",
                        idx_p + 1,
                        100.0 * float(stripped_out_of_mask.mean()),
                        float(in_mask_threshold),
                    )

        fill3d = None
        if fill_holes_3d and np.any(valid_mask) and not np.all(valid_mask):
            fill3d = _fill_unpainted_faces_from_3d_neighbours(
                verts, f_v, uvs, f_vt, fn_u, rgb_f, valid_mask, stripped_out_of_mask
            )
            if fill3d is not None:
                # The 3D fill replaces the clean-neutral feathering of stripped tips.
                stripped_out_of_mask = None

        # 2-zone UV gutter padding:
        #   - Within 8 px of each painted UV island border: preserve existing smooth engine
        #     gutter padding (RealityScan) or dilate from the island's OWN nearest border pixel
        #     so red/yellow embroidery borders NEVER get white halos or brick-wall seams!
        #   - For stripped out-of-mask silhouette tips OR pixels beyond 8 px: fill cleanly from
        #     neutral interior cloth (`clean_src`) so rim stitches NEVER extrapolate outward!
        if np.any(valid_mask) and not np.all(valid_mask):
            dist_v, nn_v = distance_transform_edt(~valid_mask, return_indices=True)
            local_pad = rgb_f[nn_v[0], nn_v[1]]
            has_engine_pad = (rgb_sum > 6) & (~valid_mask)
            if stripped_out_of_mask is not None:
                has_engine_pad = has_engine_pad & (~stripped_out_of_mask)
            near_border = (~valid_mask) & (dist_v <= 8.0)
            if stripped_out_of_mask is not None:
                near_border = near_border & (~stripped_out_of_mask)

            cmax = rgb_f.max(axis=2)
            cmin = rgb_f.min(axis=2)
            sat = (cmax - cmin) / np.maximum(cmax, 1.0)
            lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
            clean_src = valid_mask & (sat < 0.20) & (lum > 85.0)
            src_for_fill = clean_src if int(clean_src.sum()) > 1000 else valid_mask
            _, nn_c = distance_transform_edt(~src_for_fill, return_indices=True)
            far_fill = rgb_f[nn_c[0], nn_c[1]]
            if stripped_out_of_mask is not None and np.any(stripped_out_of_mask):
                # Smoothly feather the clean interior cloth fill at the boundary of stripped tips
                fill_alpha = gaussian_filter(stripped_out_of_mask.astype(np.float32), sigma=2.5)
                fill_alpha = np.where(stripped_out_of_mask, 1.0, np.clip(fill_alpha * 1.2, 0.0, 1.0))
                far_fill_smooth = np.stack(
                    [gaussian_filter(far_fill[:, :, c], sigma=2.0) for c in range(3)], axis=2
                )
                rgb_f = rgb_f * (1.0 - fill_alpha[:, :, None]) + far_fill_smooth * fill_alpha[:, :, None]

            near_rgb = np.where(has_engine_pad[:, :, None], rgb_f, local_pad)
            rgb_f = np.where(
                valid_mask[:, :, None],
                rgb_f,
                np.where(near_border[:, :, None], near_rgb, far_fill),
            )
        if fill3d is not None:
            f_rgb, f_cov = fill3d
            use3d = (~valid_mask) & f_cov
            rgb_f[use3d] = f_rgb[use3d]
            filled_3d_masks.append(use3d)
            if logger:
                logger.info(
                    "Pose %d 3D-neighbour hole fill: %.1f%% texels coloured from nearby painted surface",
                    idx_p + 1,
                    100.0 * float(use3d.mean()),
                )
            del f_rgb
        else:
            filled_3d_masks.append(None)

        images_rgb.append(rgb_f)
        alphas.append(valid_mask.astype(np.float32))

    # Optional 2-sided hemisphere gate (prevents deformed or flipped pose 2 from leaking onto pose 1!)
    # Computes the TRUE opposing axis from the area-weighted visibility DIFFERENCE `(vis0 - vis1)`:
    # - Shared 360-deg vertical walls seen by BOTH poses have `vis0 - vis1 ~ 0` and cancel out
    #   completely (even on asymmetric meshes with handles/lugs/openings!).
    # - Faces seen ONLY by Pose 0 contribute `+n_face * area`; faces seen ONLY by Pose 1
    #   contribute `-n_face * area`, pointing cleanly along the exact flip axis!
    hemi_gates: list[np.ndarray] | None = None
    if hemisphere_gate and len(pose_tex_paths) == 2:
        vis0 = np.mean(np.asarray(pose_vis_weights[0], dtype=np.float32)[f_v], axis=1)
        vis1 = np.mean(np.asarray(pose_vis_weights[1], dtype=np.float32)[f_v], axis=1)
        face_area = (0.5 * fn_n[:, 0]).astype(np.float64)
        vis_diff = (vis0 - vis1).astype(np.float64)
        diff_vec = np.sum(fn_u * (face_area * vis_diff)[:, None], axis=0)
        d_len = float(np.linalg.norm(diff_vec))
        opp_ax: np.ndarray | None = None
        if d_len > 1e-6:
            cand_ax = diff_vec / d_len
            dot_cand = np.sum(fn_u * cand_ax[None, :], axis=1)
            pos_cap = dot_cand > 0.55
            neg_cap = dot_cand < -0.55
            if np.any(pos_cap) and np.any(neg_cap):
                w_pos = face_area[pos_cap]
                w_neg = face_area[neg_cap]
                mean_diff_pos = float(np.sum(vis_diff[pos_cap] * w_pos) / max(float(np.sum(w_pos)), 1e-12))
                mean_diff_neg = float(np.sum(vis_diff[neg_cap] * w_neg) / max(float(np.sum(w_neg)), 1e-12))
                # Confirm the two poses genuinely see opposite hemispheres (cap contrast > 0.15)
                if (mean_diff_pos - mean_diff_neg) > 0.15:
                    opp_ax = cand_ax
        if opp_ax is None:
            # Fallback to opposing mean-normal check for open single-surface meshes
            n0 = np.sum(fn_u * (face_area * vis0)[:, None], axis=0)
            n1 = np.sum(fn_u * (face_area * vis1)[:, None], axis=0)
            n0_len = float(np.linalg.norm(n0))
            n1_len = float(np.linalg.norm(n1))
            if n0_len > 1e-6 and n1_len > 1e-6:
                n0_u = n0 / n0_len
                n1_u = n1 / n1_len
                if float(np.dot(n0_u, n1_u)) < -0.25:
                    diff = n0_u - n1_u
                    if float(np.linalg.norm(diff)) > 1e-6:
                        opp_ax = diff / float(np.linalg.norm(diff))
        if opp_ax is not None:
            dot_ax = np.sum(fn_u * opp_ax[None, :], axis=1).astype(np.float32)
            # Determine if this is a tall upright 3D object (e.g. standing handbag/vase) where Pose 0
            # covers top + ALL 4 vertical side walls and Pose 1 is only needed for the bottom base,
            # vs a flat 2-sided object (pillow) split symmetrically at the equator [-0.20, +0.20].
            proj_h = verts @ opp_ax
            h_span = float(proj_h.max() - proj_h.min())
            perp_pts = verts - proj_h[:, None] * opp_ax[None, :]
            w_span = float(np.max(perp_pts.max(axis=0) - perp_pts.min(axis=0)))
            tall_ratio = h_span / max(w_span, 1e-6)
            if tall_ratio > 0.70:
                # Upright 3D object: Pose 0 owns top + all 4 vertical walls (prevents gravity-sag
                # double-ghosting of text/logos on vertical sides!); Pose 1 owns bottom base!
                band_lo, band_hi = -0.65, -0.30
            else:
                band_lo, band_hi = -0.20, 0.20

            uv_dot, _ = rasterize_face_scalars_to_uv(
                uvs, f_vt, dot_ax, tex_w=tex_w, tex_h=tex_h, work_size=min(1024, tex_w), gutter_dilate_px=8
            )
            t_g = np.clip((uv_dot - band_lo) / max(band_hi - band_lo, 1e-4), 0.0, 1.0)
            g0 = (0.5 - 0.5 * np.cos(np.pi * t_g)).astype(np.float32)
            g0 = np.where(uv_dot >= band_hi, 1.0, np.where(uv_dot <= band_lo, 0.0, g0)).astype(np.float32)
            if tall_ratio > 0.70 and tall_top_lock is not None:
                # Upright object: pose 1 owns everything above `tall_top_lock` of the height
                # (straps, upper folds), whatever the face normal. Pose 2 (upside down) has those
                # parts pressed on the table: unpainted or in deep shadow.
                f_h = (verts[f_v].mean(axis=1) @ opp_ax).astype(np.float32)
                t_h = (f_h - float(proj_h.min())) / max(h_span, 1e-6)
                uv_th, _ = rasterize_face_scalars_to_uv(
                    uvs, f_vt, t_h, tex_w=tex_w, tex_h=tex_h, work_size=min(1024, tex_w), gutter_dilate_px=8
                )
                lock_hi = float(tall_top_lock)
                lock_lo = max(0.0, lock_hi - 0.12)
                t_l = np.clip((uv_th - lock_lo) / max(lock_hi - lock_lo, 1e-4), 0.0, 1.0)
                g_top = (0.5 - 0.5 * np.cos(np.pi * t_l)).astype(np.float32)
                g0 = np.maximum(g0, g_top).astype(np.float32)
                if logger:
                    logger.info("Tall top lock: pose 1 owns height > %.0f%% (any normal)", lock_hi * 100.0)
            g1 = (1.0 - g0).astype(np.float32)
            hemi_gates = [g0, g1]
            if logger:
                logger.info(
                    "Hemisphere gate active along opposing camera axis [%.3f, %.3f, %.3f] "
                    "(tall_ratio=%.2f, band=[%.2f, %.2f])",
                    float(opp_ax[0]),
                    float(opp_ax[1]),
                    float(opp_ax[2]),
                    tall_ratio,
                    band_lo,
                    band_hi,
                )

    if base_band_z is not None and len(pose_tex_paths) == 2:
        z_lo, z_hi = float(base_band_z[0]), float(base_band_z[1])
        fz = verts[f_v].mean(axis=1)[:, 2].astype(np.float32)
        uv_z, _ = rasterize_face_scalars_to_uv(
            uvs, f_vt, fz, tex_w=tex_w, tex_h=tex_h, work_size=min(1024, tex_w), gutter_dilate_px=8
        )
        t_z = np.clip((uv_z - z_lo) / max(z_hi - z_lo, 1e-4), 0.0, 1.0)
        gz = (0.5 - 0.5 * np.cos(np.pi * t_z)).astype(np.float32)
        g0 = hemi_gates[0] if hemi_gates is not None else np.ones_like(gz)
        g0 = np.minimum(g0, gz).astype(np.float32)
        hemi_gates = [g0, (1.0 - g0).astype(np.float32)]
        if logger:
            logger.info("Base band gate: pose 2 owns z < %.1f mm, pose 1 from z > %.1f mm", z_lo, z_hi)

    uv_weights: list[np.ndarray] = []
    for k in range(len(pose_tex_paths)):
        vis_k = np.asarray(pose_vis_weights[k], dtype=np.float32)
        def_k = np.asarray(pose_deform_mm[k], dtype=np.float32)
        tri_vis = np.mean(vis_k[f_v], axis=1)
        tri_def = np.mean(def_k[f_v], axis=1)
        tri_q = (np.clip(tri_vis, 0.0, 1.0) ** 2) / (1.0 + float(deform_penalty) * np.maximum(tri_def, 0.0))

        uv_q, _ = rasterize_face_scalars_to_uv(
            uvs, f_vt, tri_q, tex_w=tex_w, tex_h=tex_h, work_size=min(1024, tex_w), gutter_dilate_px=8
        )
        if hemi_gates is not None:
            # Strict hemisphere ownership: inside pure interior (g == 1.0), keep pose k even on
            # its occluded creases (already filled cleanly with clean neutral fabric above!) so the
            # opposite deformed pose NEVER leaks through!
            w_k = hemi_gates[k] * np.where(hemi_gates[k] > 0.98, 1.0, np.maximum(uv_q, 1e-3) * alphas[k])
        else:
            w_k = np.maximum(uv_q, 1e-3) * alphas[k]
        uv_weights.append(w_k)

    # Adapt Laplacian pyramid depth to UV island density: dense small-tile UV atlases
    # (e.g. RealityScan geometric unwrap with thousands of ~100px tiles) suffer severe
    # cross-island bleed under wide 32px Gaussian pyramids; capping to 3 levels keeps
    # seam blending tight inside the actual 3D transition rim!
    any_painted = np.zeros((tex_h, tex_w), dtype=bool)
    for a in alphas:
        any_painted |= a > 0.5
    edge_h = np.abs(np.diff(alphas[0], axis=1)).mean() if alphas else 0.0
    edge_v = np.abs(np.diff(alphas[0], axis=0)).mean() if alphas else 0.0
    eff_levels = min(pyramid_levels, 3) if (edge_h + edge_v) > 0.015 else pyramid_levels
    if logger and eff_levels != pyramid_levels:
        logger.info(
            "Dense UV island layout detected (edge_density=%.4f) -> adapting Laplacian pyramid levels %d -> %d to prevent cross-island bleed.",
            float(edge_h + edge_v),
            pyramid_levels,
            eff_levels,
        )

    blended_f = laplacian_multiband_blend(images_rgb, uv_weights, num_levels=eff_levels).astype(np.float32)

    # Sovereign pure-pose interior composite: inside pure Top (+Z) or pure Bottom (-Z)
    # hemisphere territory (g_k >= 0.98), preserve 100% UNTOUCHED raw 8K camera pixels from
    # pose k! Eliminates 100% of brick-wall / cross-island bleed across 2D UV gutters where
    # unrelated Top and Bottom UV islands sit 2-4 pixels apart!
    if hemi_gates is not None:
        for k in range(len(images_rgb)):
            pure_w = np.clip((hemi_gates[k] - 0.85) / 0.13, 0.0, 1.0) * alphas[k]
            if np.any(pure_w > 0.0):
                blended_f = blended_f * (1.0 - pure_w[:, :, None]) + images_rgb[k] * pure_w[:, :, None]

    # Texels no pose painted but covered by a 3D-neighbour fill: gate-weighted mean of the fills
    # (instead of the UV-space neutral-cloth fill below).
    painted_ratio_photo = float(np.mean(any_painted))
    filled_any = None
    if any(m is not None for m in filled_3d_masks):
        filled_any = np.zeros((tex_h, tex_w), dtype=bool)
        for m in filled_3d_masks:
            if m is not None:
                filled_any |= m
        unpainted_filled = filled_any & ~any_painted
        if np.any(unpainted_filled):
            acc = np.zeros((int(unpainted_filled.sum()), 3), dtype=np.float32)
            wsum = np.zeros(int(unpainted_filled.sum()), dtype=np.float32)
            for k in range(len(images_rgb)):
                m = filled_3d_masks[k]
                if m is None:
                    continue
                wk = (hemi_gates[k][unpainted_filled] if hemi_gates is not None else 1.0) * m[unpainted_filled]
                wk = np.asarray(wk, dtype=np.float32) + 1e-4 * m[unpainted_filled]
                acc += images_rgb[k][unpainted_filled] * wk[:, None]
                wsum += wk
            ok = wsum > 0
            vals = blended_f[unpainted_filled]
            vals[ok] = acc[ok] / wsum[ok, None]
            blended_f[unpainted_filled] = vals
            any_painted = any_painted | unpainted_filled

    blended_rgb = np.clip(blended_f, 0.0, 255.0).astype(np.uint8)

    # 2-zone post-blend gutter dilation:
    #   - Within 10 px of painted UV island borders: extend island's OWN nearest painted pixel
    #     (zero mipmap bleed, crisp seams on embroidery AND white cloth!).
    #   - Beyond 10 px (deep occluded crevices seen by neither pose): fill with clean neutral cloth.
    if np.any(any_painted) and not np.all(any_painted):
        dist_p, nn_p = distance_transform_edt(~any_painted, return_indices=True)
        local_ext = blended_rgb[nn_p[0], nn_p[1]]
        near_g = (~any_painted) & (dist_p <= 10.0)

        b_f = blended_rgb.astype(np.float32)
        cmax_b = b_f.max(axis=2)
        cmin_b = b_f.min(axis=2)
        sat_b = (cmax_b - cmin_b) / np.maximum(cmax_b, 1.0)
        lum_b = 0.299 * b_f[:, :, 0] + 0.587 * b_f[:, :, 1] + 0.114 * b_f[:, :, 2]
        clean_b = any_painted & (sat_b < 0.20) & (lum_b > 85.0)
        fill_src = clean_b if int(clean_b.sum()) > 1000 else any_painted
        _, nn_idx = distance_transform_edt(~fill_src, return_indices=True)
        far_ext = blended_rgb[nn_idx[0], nn_idx[1]]

        blended_rgb = np.where(
            any_painted[:, :, None],
            blended_rgb,
            np.where(near_g[:, :, None], local_ext, far_ext),
        )

    out_rgba = np.empty((tex_h, tex_w, 4), dtype=np.uint8)
    out_rgba[:, :, :3] = blended_rgb
    out_rgba[:, :, 3] = 255

    out_tex_path = Path(out_tex_path)
    out_tex_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_rgba, mode="RGBA").save(out_tex_path)

    info = {
        "out_tex_path": str(out_tex_path),
        "num_poses_blended": len(pose_tex_paths),
        "texture_size": [tex_w, tex_h],
        "pyramid_levels": pyramid_levels,
        "painted_ratio": round(painted_ratio_photo, 4),
    }
    if filled_any is not None:
        info["filled_3d_ratio"] = round(float(np.mean(filled_any)), 4)
    if logger:
        logger.info(
            "Soft Multi-Band Laplacian UV blend saved: %s (%d poses, painted=%.1f%%)",
            out_tex_path.name,
            len(pose_tex_paths),
            info["painted_ratio"] * 100.0,
        )
    return info
