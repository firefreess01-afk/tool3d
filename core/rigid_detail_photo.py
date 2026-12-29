"""Fine detail of one side taken from a single named photo (engraved text on small shiny objects).

The mosaic blends many photos that sit a pixel or two apart, each with glare elsewhere: on a 2 mm
needle that smears the letters. Here the colours stay as built and only the detail finer than
``sigma_px`` photo pixels is swapped for that of the named photo. The swap is computed in the photo's
own pixels (photo detail minus the detail of the present texture rendered from the same camera) and
added to every texel the photo sees, so charts and pages need no seam handling.

Flag: ``multiface.rigid_detail_photos`` (photo names without extension, [] = off) and
``multiface.rigid_detail_sigma_px``: 5 = letters only; ~40 (3-4 mm) with some ten sharp photos covering
the object also brings back blotches (rust, zinc spangle) that the mosaic averages flat (tin box 6787).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from core.rigid_unseen_fix import _sample_at, face_normals, splat_face_texels

_PAD = 40


def masked_detail(img: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    """img minus its blur, where the blur only averages pixels inside the mask."""
    from scipy.ndimage import gaussian_filter

    a = m.astype(np.float32)
    w = np.maximum(gaussian_filter(a, sigma), 1e-3)
    return np.stack([(img[..., c] - gaussian_filter(img[..., c] * a, sigma) / w) * a for c in range(3)], axis=-1)


def remove_streak(d: np.ndarray, m: np.ndarray, angle_rad: float, sigma: float) -> np.ndarray:
    """Take out bright lines running along ``angle_rad`` (the glare line of a rod); short marks stay."""
    from scipy.ndimage import affine_transform, gaussian_filter1d

    h, w = m.shape
    n = int(np.ceil(np.hypot(h, w)))
    ca, sa = np.cos(angle_rad), np.sin(angle_rad)
    A = np.array([[ca, sa], [-sa, ca]])  # rotated (row, col) -> source (row, col): columns run along the rod
    mid, rmid = np.array([(h - 1) / 2, (w - 1) / 2]), np.array([(n - 1) / 2] * 2)
    off = mid - A @ rmid
    lum = d.mean(axis=2)
    num = gaussian_filter1d(affine_transform(lum, A, off, (n, n), order=1), sigma, axis=1)
    den = gaussian_filter1d(affine_transform(m.astype(np.float32), A, off, (n, n), order=1), sigma, axis=1)
    line = np.maximum(num / np.maximum(den, 0.05), 0.0)
    back = affine_transform(line, A.T, rmid - A.T @ mid, (h, w), order=1)
    return d - back[..., None] * m[..., None]


def paint_detail(
    obj_path: Path,
    poses: list[dict[str, Any]],
    photos: list[str],
    sigma_px: float = 5.0,
    min_cos: float = 0.3,
    max_up: float = 45.0,
    edge_px: float = 3.0,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Rewrite the pages of ``obj_path``. ``poses``: [{cameras_json, T_ms_to_stl_path}]. Later photos
    only add where earlier ones do not see. Never raises; "changed" says if pages were rewritten."""
    from PIL import Image
    from scipy.ndimage import distance_transform_edt, map_coordinates

    from core.multipose_consistency import load_views, stl_raycaster
    from core.raycast_camera import pixels_to_normalized
    from core.rigid_primary_fill import read_obj_mesh
    from core.silhouette_qa import project_points_metashape

    log = logger or logging.getLogger(__name__)
    rep: dict[str, Any] = {"changed": False, "photos": {}}
    try:
        Image.MAX_IMAGE_PIXELS = None
        want = [Path(str(p)).stem for p in photos]
        found = {}
        for p in poses:
            for v in load_views(Path(p["cameras_json"]), labels=want):
                found[v.label] = (v, np.load(str(p["T_ms_to_stl_path"])))
        missing = [n for n in want if n not in found]
        if missing:
            rep["not_aligned"] = missing
            log.warning("Detail photos without a position (not aligned or unknown name): %s", missing)
        if not found:
            return rep
        mesh = read_obj_mesh(Path(obj_path))
        V, fv = mesh["V"], mesh["fv"]
        imgs = [np.array(Image.open(p).convert("RGB")) for p in mesh["page_imgs"]]
        rc, nrm = stl_raycaster(V, fv), face_normals(V, fv)
        cen, pc = np.linalg.svd(V - V.mean(0), full_matrices=False)[1:]
        long_ax = pc[0] if cen[0] > 4.0 * cen[1] else None
        taken = np.zeros(len(fv), dtype=np.float32)  # weight already given per face
        for name in [n for n in want if n in found]:
            view, T = found[name]
            R, c = view.in_stl(T)
            to_cam = c - mesh["centers"]
            to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
            cos = np.einsum("ij,ij->i", to_cam, nrm)
            seen = np.where(cos > min_cos)[0]
            seen = seen[rc.visible_from(mesh["centers"][seen] + 0.02 * nrm[seen], c, 0.05)]
            photo = np.asarray(Image.open(view.photo_path).convert("RGB"))
            mask = np.asarray(Image.open(view.mask_path).convert("L")) > 127 if view.mask_path else np.ones(photo.shape[:2], bool)
            u, v, _ = project_points_metashape(mesh["centers"][seen], R, c, view.sensor)
            H, W = photo.shape[:2]
            x0, x1 = max(int(u.min()) - _PAD, 0), min(int(u.max()) + _PAD, W)
            y0, y1 = max(int(v.min()) - _PAD, 0), min(int(v.max()) + _PAD, H)
            ph, mk = photo[y0:y1, x0:x1].astype(np.float32), mask[y0:y1, x0:x1]
            h, w = mk.shape
            vv, uu = np.nonzero(mk)  # rays only where the photo shows the object
            x, y = pixels_to_normalized(uu + x0 + 0.5, vv + y0 + 0.5, view.sensor)
            d = np.stack([x, y, np.ones_like(x)], 1) @ R.T
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            hit = rc.cast(np.broadcast_to(c, d.shape), d)
            ok = np.isfinite(hit["t_hit"])
            on = np.zeros(h * w, bool)
            on[(vv * w + uu)[ok]] = True
            now = np.zeros((h * w, 3), np.float32)
            now[on] = _sample_at(hit["primitive_ids"][ok], hit["primitive_uvs"][ok], mesh["uv"], mesh["pages"], imgs)
            inside = mk & on.reshape(h, w)
            det = masked_detail(ph, inside, sigma_px)
            if long_ax is not None:
                a, b = (np.array(project_points_metashape(V.mean(0)[None] + s * long_ax, R, c, view.sensor)[:2]).ravel() for s in (0.0, 1.0))
                det = remove_streak(det, inside, float(np.arctan2(b[1] - a[1], b[0] - a[0])), 6.0 * sigma_px)
            delta = np.minimum(det, max_up) - masked_detail(now.reshape(h, w, 3), inside, sigma_px)
            depth = np.clip((distance_transform_edt(inside) - edge_px) / 3.0, 0, 1).astype(np.float32)
            fw = np.clip((cos[seen] - min_cos) / 0.25, 0, 1).astype(np.float32) * (1.0 - taken[seen])
            changed = 0
            for pi, img in enumerate(imgs):
                k = np.where(mesh["pages"][seen] == pi)[0]
                if not len(k):
                    continue
                ys, xs, pos, fi = splat_face_texels(mesh["uv"][seen[k]], V[fv[seen[k]]], img.shape[:2])
                pu, pv, _ = project_points_metashape(pos, R, c, view.sensor)
                at = [pv - y0 - 0.5, pu - x0 - 0.5]
                wt = map_coordinates(depth, at, order=1) * fw[k][fi]
                g = wt > 0.01
                at = [q[g] for q in at]
                add = np.stack([map_coordinates(delta[..., ch], at, order=1) for ch in range(3)], 1) * wt[g, None]
                img[ys[g], xs[g]] = np.clip(np.rint(img[ys[g], xs[g]] + add), 0, 255).astype(np.uint8)
                changed += int(g.sum())
            taken[seen] = np.maximum(taken[seen], np.clip((cos[seen] - min_cos) / 0.25, 0, 1))
            rep["photos"][name] = {"faces": int(len(seen)), "texels": changed}
            rep["changed"] |= changed > 0
        if rep["changed"]:
            for p, img in zip(mesh["page_imgs"], imgs):
                Image.fromarray(img).save(p, compress_level=1)
            log.info("Detail from single photos: %s", rep["photos"])
        return rep
    except Exception as exc:
        log.error("Detail from single photos failed (%s); the texture stays as it was.", exc)
        return {"changed": False, "error": str(exc)}
