"""rigid-multiface: texture for surface no trusted photo shows (multiface.rigid_unseen_fix).

After the primary-fill composite (core/rigid_primary_fill.py) some surface is seen by no photo,
or only at a grazing angle that smears dark streaks: the underside of loose straps (the primary
session never looks up at them, the other session has them hanging elsewhere) and deep crevices.
Metashape leaves those texels black or mottled. Per texel of such a face:

  1. Through-thickness copy: cast a ray inward along the face normal; if it exits through a
     trusted, opposite-facing surface within ``mirror_max_mm`` (a strap ~2 mm thick, a basket
     wall), take the texel there. A strap is braided the same on both faces, so the pattern stays
     continuous.
  2. 3D clone: otherwise shift by the (smoothed) offset to the nearest trusted surface and take
     the texel at that shifted point projected back onto the mesh -- a clone stamp in 3D, so the
     copied patch keeps real weave detail instead of a flat average.
  3. Anything farther than ``clone_max_mm`` is left for the usual dominant-colour fill.

"Trusted" faces: seen by the primary session with >= 1 photo at >= ``trusted_q`` px/mm (effective,
incl. obliquity), or taken from the fill session (weight > 0.5).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np


def face_normals(V: np.ndarray, fv: np.ndarray) -> np.ndarray:
    t = V[fv]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def splat_face_texels(uv_tris: np.ndarray, pos_tris: np.ndarray, size: tuple[int, int]):
    """Texels covered by the given faces at full page resolution: (yi, xi, pos (n,3), local face idx).
    Dense barycentric samples per face; one entry per texel (first face wins)."""
    from core.rigid_primary_fill import _bary_grid

    H, W = size
    xy = np.empty(uv_tris.shape, dtype=np.float64)
    xy[..., 0] = uv_tris[..., 0] * W - 0.5
    xy[..., 1] = (1.0 - uv_tris[..., 1]) * H - 0.5
    edge = np.max(np.linalg.norm(xy - np.roll(xy, 1, axis=1), axis=2), axis=1)
    k_all = np.clip(np.ceil(2.0 * edge), 1, 512).astype(np.int64)
    ys, xs, ps, fs = [], [], [], []
    for k in np.unique(k_all):
        sel = np.where(k_all == k)[0]
        bg = _bary_grid(int(k))
        for s0 in range(0, len(sel), max(1, 4_000_000 // len(bg))):
            ss = sel[s0:s0 + max(1, 4_000_000 // len(bg))]
            pxy = np.einsum("pk,fkd->fpd", bg, xy[ss])
            pp = np.einsum("pk,fkd->fpd", bg, pos_tris[ss])
            xs.append(np.clip(np.rint(pxy[..., 0]).astype(np.int64), 0, W - 1).ravel())
            ys.append(np.clip(np.rint(pxy[..., 1]).astype(np.int64), 0, H - 1).ravel())
            ps.append(pp.reshape(-1, 3))
            fs.append(np.repeat(ss, len(bg)))
    if not xs:
        e = np.zeros(0, dtype=np.int64)
        return e, e, np.zeros((0, 3)), e
    xs, ys, ps, fs = np.concatenate(xs), np.concatenate(ys), np.concatenate(ps), np.concatenate(fs)
    lin = ys * W + xs
    _, first = np.unique(lin, return_index=True)
    return ys[first], xs[first], ps[first], fs[first]


def _bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    H, W = img.shape[:2]
    x = np.clip(u * W - 0.5, 0, W - 1.001)
    y = np.clip((1.0 - v) * H - 0.5, 0, H - 1.001)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    a = img[y0, x0].astype(np.float32)
    b = img[y0, x0 + 1].astype(np.float32)
    c = img[y0 + 1, x0].astype(np.float32)
    d = img[y0 + 1, x0 + 1].astype(np.float32)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def _sample_at(faces: np.ndarray, bary_uv: np.ndarray, uv: np.ndarray, pages: np.ndarray, imgs: list[np.ndarray]) -> np.ndarray:
    """Colour at points given as (face, open3d barycentric (u, v)) on the textured mesh."""
    u, v = bary_uv[:, 0:1], bary_uv[:, 1:2]
    t = uv[faces]
    st = (1.0 - u - v) * t[:, 0] + u * t[:, 1] + v * t[:, 2]
    out = np.zeros((len(faces), 3), np.float32)
    for pi, img in enumerate(imgs):
        m = pages[faces] == pi
        if m.any():
            out[m] = _bilinear(img, st[m, 0], st[m, 1])
    return out


def fix_unseen_texels(
    mesh: dict[str, Any],
    imgs: list[np.ndarray],
    trusted_face: np.ndarray,
    mirror_max_mm: float = 8.0,
    clone_max_mm: float = 40.0,
    clone_smooth_k: int = 12,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Rewrite (in place) the texels of untrusted faces in ``imgs`` (one uint8 RGB array per page)."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    log = logger or logging.getLogger(__name__)
    V, fv, uv, pages = mesh["V"], mesh["fv"], mesh["uv"], mesh["pages"]
    bad = np.where(~trusted_face)[0]
    rep: dict[str, Any] = {"untrusted_faces": int(len(bad)), "faces": int(len(fv))}
    if not len(bad):
        return rep
    fn = face_normals(V, fv)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(fv.astype(np.uint32)))
    # Trusted surface points (face centres) for the 3D clone offsets.
    trusted_idx = np.where(trusted_face)[0]
    good_c = mesh["centers"][trusted_idx]
    good_tree = cKDTree(good_c)
    bad_c = mesh["centers"][bad]
    d_near, i_near = good_tree.query(bad_c, workers=-1)
    off = good_c[i_near] - bad_c
    if clone_smooth_k > 1 and len(bad) > clone_smooth_k:
        nb = cKDTree(bad_c).query(bad_c, k=clone_smooth_k, workers=-1)[1]
        off = off[nb].mean(axis=1)  # coherent shift per region: copied weave stays in one piece
    off_len = np.linalg.norm(off, axis=1)
    n_mirror = n_clone = n_left = 0
    for pi, img in enumerate(imgs):
        sel = bad[pages[bad] == pi]
        if not len(sel):
            continue
        H, W = img.shape[:2]
        ys, xs, pos, lf = splat_face_texels(uv[sel], V[fv[sel]], (H, W))
        if not len(ys):
            continue
        f_g = sel[lf]
        nrm = fn[f_g]
        col = np.full((len(ys), 3), np.nan, np.float32)
        # 1. through-thickness
        org = pos - nrm * 0.02
        rays = np.hstack([org, -nrm]).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))
        t = hit["t_hit"].numpy()
        hf = hit["primitive_ids"].numpy().astype(np.int64)
        ok = np.isfinite(t) & (t <= mirror_max_mm)
        hf_safe = np.where(ok, hf, 0)
        ok &= (np.einsum("ij,ij->i", fn[hf_safe], nrm) < -0.3) & trusted_face[hf_safe]
        if ok.any():
            col[ok] = _sample_at(hf[ok], hit["primitive_uvs"].numpy()[ok], uv, pages, imgs)
        n_mirror += int(ok.sum())
        # 2. 3D clone
        rest = np.where(~ok)[0]
        if len(rest):
            bi = np.searchsorted(bad, f_g[rest])  # row of each texel's face in the bad-face arrays
            o = off[bi]
            ln = off_len[bi]
            near = (ln <= clone_max_mm) | (d_near[bi] <= clone_max_mm)
            rest = rest[near]
            if len(rest):
                q = (pos[rest] + o[near]).astype(np.float32)
                cp = scene.compute_closest_points(o3d.core.Tensor(q))
                cf = cp["primitive_ids"].numpy().astype(np.int64)
                bu = cp["primitive_uvs"].numpy()
                good = trusted_face[cf]
                # Shift landed on untrusted surface: take the nearest trusted face itself.
                alt = trusted_idx[i_near[np.searchsorted(bad, f_g[rest[~good]])]]
                cf[~good] = alt
                bu[~good] = 1.0 / 3.0
                col[rest] = _sample_at(cf, bu, uv, pages, imgs)
                n_clone += int(len(rest))
        done = ~np.isnan(col[:, 0])
        n_left += int((~done).sum())
        img[ys[done], xs[done]] = np.clip(np.rint(col[done]), 0, 255).astype(np.uint8)
    tot = max(1, n_mirror + n_clone + n_left)
    rep.update(
        {
            "texels_through_thickness_pct": round(100.0 * n_mirror / tot, 1),
            "texels_clone3d_pct": round(100.0 * n_clone / tot, 1),
            "texels_left_pct": round(100.0 * n_left / tot, 1),
            "texels_total": int(tot),
        }
    )
    log.info("Unseen-texel fix: %s", rep)
    return rep


def faces_from_samples(
    centers: np.ndarray,
    fnrm: np.ndarray,
    pts: np.ndarray,
    nrm: np.ndarray,
    values: np.ndarray,
    k: int = 8,
    default: Any = 0,
) -> tuple[np.ndarray, int]:
    """Per-face value of the nearest surface sample facing the same way (a 2 mm strap has samples
    of both faces within reach; the normal test keeps the right one). Also returns the winding sign
    (+1 / -1) of the mesh relative to the samples' normals."""
    from scipy.spatial import cKDTree

    d, idx = cKDTree(pts).query(centers, k=k, workers=-1)
    dots = np.einsum("fkd,fd->fk", nrm[idx], fnrm)
    sign = 1 if np.median(dots[:, 0]) >= 0 else -1
    agree = dots * sign > 0.3
    first = np.argmax(agree, axis=1)
    has = agree[np.arange(len(centers)), first]
    out = np.full(len(centers), default, dtype=np.asarray(values).dtype)
    out[has] = values[idx[np.arange(len(centers)), first][has]]
    return out, sign


def unpainted_faces(mesh: dict[str, Any], imgs: list[np.ndarray]) -> np.ndarray:
    """Faces Metashape left without any photo: pure (0,0,0) at the centre or next to a corner.
    (With ``fill_holes`` off those texels are black, and the page has no alpha to tell them by.)"""
    uv, pages = mesh["uv"], mesh["pages"]
    out = np.zeros(len(uv), dtype=bool)
    for w in ((1, 1, 1), (8, 1, 1), (1, 8, 1), (1, 1, 8)):
        st = np.einsum("fkd,k->fd", uv, np.asarray(w, dtype=np.float64) / sum(w))
        for pi, img in enumerate(imgs):
            s = np.where(pages == pi)[0]
            H, W = img.shape[:2]
            x = np.clip((st[s, 0] * W).astype(np.int64), 0, W - 1)
            y = np.clip(((1.0 - st[s, 1]) * H).astype(np.int64), 0, H - 1)
            out[s] |= img[y, x].max(axis=1) == 0
    # one ring more: faces along the hole are often half painted
    hole = np.zeros(len(mesh["V"]), dtype=bool)
    hole[mesh["fv"][out]] = True
    return hole[mesh["fv"]].any(axis=1)


def blend_in_colour(mesh: dict[str, Any], imgs: list[np.ndarray], bad: np.ndarray, k: int = 400,
                    normal_mm: float = 0.0) -> None:
    """Paint (in place) the ``bad`` faces with colours interpolated from the good surface around them
    (inverse square distance, per vertex, linear inside a face). ``normal_mm`` > 0: surface facing
    another way counts as that much farther, so a 2 mm handle does not take the colour of its other side."""
    from scipy.spatial import cKDTree

    V, fv, uv, pages = mesh["V"], mesh["fv"], mesh["uv"], mesh["pages"]
    good = np.where(~bad)[0]
    col = _sample_at(good, np.full((len(good), 2), 1.0 / 3.0), uv, pages, imgs)
    src, dst = mesh["centers"][good], V[fv[bad]].reshape(-1, 3)
    if normal_mm > 0:
        n = face_normals(V, fv)
        vn = np.zeros_like(V)
        for c in range(3):
            np.add.at(vn, fv[:, c], n)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        src, dst = np.hstack([src, n[good] * normal_mm]), np.hstack([dst, vn[fv[bad]].reshape(-1, 3) * normal_mm])
    d, i = cKDTree(src).query(dst, k=min(k, len(good)), workers=-1)
    w = 1.0 / (d.reshape(len(d), -1) ** 2 + 1e-4)
    corner = np.einsum("nk,nkc->nc", w / w.sum(axis=1, keepdims=True), col[i.reshape(len(d), -1)]).reshape(-1, 3, 3)
    ids = np.where(bad)[0]
    for pi, img in enumerate(imgs):
        on = np.where(pages[ids] == pi)[0]
        if not len(on):
            continue
        tri = V[fv[ids[on]]]
        ys, xs, pos, f = splat_face_texels(uv[ids[on]], tri, img.shape[:2])
        e1, e2, p = tri[f, 1] - tri[f, 0], tri[f, 2] - tri[f, 0], pos - tri[f, 0]
        a, b, c = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
        q, r = (p * e1).sum(1), (p * e2).sum(1)
        det = np.maximum(a * c - b * b, 1e-18)
        s, t = np.clip((c * q - b * r) / det, 0, 1)[:, None], np.clip((a * r - b * q) / det, 0, 1)[:, None]
        cc = corner[on[f]]
        img[ys, xs] = np.clip(np.rint((1 - s - t) * cc[:, 0] + s * cc[:, 1] + t * cc[:, 2]), 0, 255).astype(np.uint8)


def fill_unpainted(
    obj_path: Path,
    stl_path: Path,
    poses: list[dict[str, Any]],
    mf_cfg: dict[str, Any],
    logger: logging.Logger | None = None,
    average_obj: Path | None = None,
    black_is_unpainted: bool = True,
    normal_mm: float = 0.0,
) -> dict[str, Any]:
    """Rigid build without a primary pose: faces no photo painted.

    1. ``average_obj`` (same UV, average blending): the mosaic gives a whole patch to one photo and
       leaves it empty where that photo is masked, even if thirty others see it; take those there.
    2. The rest copies the nearest painted surface. ``rigid_unseen_min_cos`` > 0 also redoes faces
       that photos only see at a more grazing angle than that (thin round rods: mirror streaks of
       the table), and then blends colours in smoothly from around instead of copying texture.
    ``black_is_unpainted`` False: the pages were already filled, so black there is a real dark spot.
    ``poses``: [{cameras_json, T_ms_to_stl_path, exclude}]. Never raises; "changed" says if pages were rewritten."""
    from PIL import Image

    from core.rigid_primary_fill import pose_coverage, read_obj_mesh

    log = logger or logging.getLogger(__name__)
    try:
        Image.MAX_IMAGE_PIXELS = None
        mesh = read_obj_mesh(Path(obj_path))
        imgs = [np.array(Image.open(p).convert("RGB")) for p in mesh["page_imgs"]]
        bad = unpainted_faces(mesh, imgs) if black_is_unpainted else np.zeros(len(mesh["fv"]), dtype=bool)
        rep: dict[str, Any] = {"unpainted_faces": int(bad.sum()), "changed": False}
        if average_obj is not None and bad.any() and not bad.all():
            avg = read_obj_mesh(Path(average_obj))
            if not np.array_equal(avg["pages"], mesh["pages"]) or np.abs(avg["uv"] - mesh["uv"]).max() > 1e-4:
                raise ValueError("average texture is not on the same UV")
            for pi, img in enumerate(imgs):
                sel = np.where(bad & (mesh["pages"] == pi))[0]
                src = np.asarray(Image.open(avg["page_imgs"][pi]).convert("RGB"))
                ys, xs, _pos, _f = splat_face_texels(mesh["uv"][sel], mesh["V"][mesh["fv"][sel]], img.shape[:2])
                k = src[ys, xs].max(axis=1) > 0
                img[ys[k], xs[k]] = src[ys[k], xs[k]]
            bad = unpainted_faces(mesh, imgs)
            rep.update(unpainted_after_average=int(bad.sum()), changed=True)
        min_cos = float(mf_cfg.get("rigid_unseen_min_cos", 0.0) or 0.0)
        if min_cos > 0:
            from core.multipose_consistency import load_stl, load_views, sample_surface, stl_raycaster

            V, F = load_stl(stl_path)
            rc = stl_raycaster(V, F)
            pts, nrm = sample_surface(V, F, int(mf_cfg.get("rigid_primary_fill_samples", 300000)))
            seen = np.zeros(len(pts), dtype=bool)
            for p in poses:
                views = load_views(Path(p["cameras_json"]), exclude=p.get("exclude") or ())
                seen |= pose_coverage(rc, pts, nrm, views, np.load(str(p["T_ms_to_stl_path"])), min_cos=min_cos)[0] > 0
            ok, _ = faces_from_samples(mesh["centers"], face_normals(mesh["V"], mesh["fv"]), pts, nrm, seen, default=True)
            rep["grazing_faces"] = int((~ok & ~bad).sum())
            bad |= ~ok
        if bad.any() and not bad.all():
            if min_cos > 0:
                blend_in_colour(mesh, imgs, bad, normal_mm=normal_mm)
            else:  # No through-thickness copy: the far side of a solid body is another picture.
                rep.update(fix_unseen_texels(mesh, imgs, ~bad, mirror_max_mm=0.0,
                                             clone_max_mm=float(mf_cfg.get("rigid_unseen_clone_max_mm", 40.0)), logger=log))
            rep["changed"] = True
        if not rep["changed"]:
            return rep
        for p, img in zip(mesh["page_imgs"], imgs):
            Image.fromarray(img).save(p, compress_level=1)
        log.info("Unpainted faces: %s", rep)
        return rep
    except Exception as exc:
        log.error("Filling unpainted faces failed (%s); the texture stays as Metashape made it.", exc)
        return {"changed": False, "error": str(exc)}
