"""rigid-multiface: one primary photo session + fill only what it cannot see (multiface.rigid_primary_pose).

Default Metashape texturing merges every pose's cameras. When two sessions are still offset by a
few px after registration, mosaic blending stacks two copies of a fine pattern (woven rattan) and
the texture goes soft. With a primary pose set:

  1. Metashape builds the texture twice on the SAME UV: primary cameras only, then the other poses
     only (``ms_multiface_texture.py`` with manifest ``primary_fill``).
  2. ``fill_weights`` decides, on STL surface samples, where the primary session is weak (seen by
     fewer than 2 good photos, or far worse than the other session), e.g. the bottom of a basket
     photographed standing upright. Small islands are dropped; weight 1 inside, ramping to 0 over
     ``feather_mm`` outside, only where the fill session sees the surface well.
  3. ``composite_pages`` rasterises that weight into each texture page and blends: low frequencies
     by the weight, high frequencies taken whole from the dominant source (no double pattern),
     fill pages colour-matched to the primary on the transition ring.

Everything outside the fill region keeps the primary texture texel for texel.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

# ----------------------------------------------------------------------------- pose choice


def resolve_primary_pose(value: Any, pose_results: list[dict[str, Any]], pose_dirs: dict[str, str] | None = None) -> str | None:
    """``value`` is a pose id (pose_2) or the photo folder name (mat-tren); '' / None -> off."""
    v = str(value or "").strip().lower()
    if not v or len(pose_results) < 2:
        return None
    for pr in pose_results:
        if pr["pose_id"].lower() == v:
            return pr["pose_id"]
    for pid, d in (pose_dirs or {}).items():
        if Path(str(d)).name.lower() == v:
            return pid
    return None


# ----------------------------------------------------------------------------- coverage -> weights


def pose_coverage(rc, pts, nrm, views, T, good_px_per_mm: float = 2.5, min_cos: float = 0.26, vis_tol: float = 1.5):
    """Per sample: best effective resolution (px per mm on the surface, f/dist*cos) and the number
    of photos reaching ``good_px_per_mm``."""
    from core.multipose_consistency import _project_visible

    best = np.zeros(len(pts))
    cnt = np.zeros(len(pts), dtype=np.int32)
    for view in views:
        idx, _uv, cosv, dist = _project_visible(rc, pts, nrm, view, T, min_cos, vis_tol)
        if not len(idx):
            continue
        q = float(view.sensor["f"]) / np.maximum(dist, 1e-6) * cosv
        np.maximum.at(best, idx, q)
        np.add.at(cnt, idx, (q >= good_px_per_mm).astype(np.int32))
    return best, cnt


def _components(pts: np.ndarray, radius: float) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if not len(pts):
        return np.zeros(0, dtype=np.int64)
    pairs = cKDTree(pts).query_pairs(radius, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(pts), len(pts)))
    return connected_components(g, directed=False)[1]


def fill_weights(
    pts: np.ndarray,
    q_p: np.ndarray,
    n_p: np.ndarray,
    q_s: np.ndarray,
    n_s: np.ndarray,
    area_per_pt: float,
    feather_mm: float = 8.0,
    smooth_mm: float = 6.0,
    min_island_mm2: float = 400.0,
    min_island_frac: float = 0.15,
    min_views: int = 2,
    good_q: float = 3.0,
    worse_ratio: float = 0.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Weight of the fill session per sample (0 = primary texel kept, 1 = fill texel)."""
    from scipy.spatial import cKDTree

    sec_good = (n_s >= min_views) & (q_s >= good_q)
    weak_p = (n_p < min_views) | (q_p < worse_ratio * q_s)
    target = weak_p & sec_good
    tree = cKDTree(pts)
    # Majority vote over a small neighbourhood: closes pinholes, opens specks.
    if smooth_mm > 0 and target.any():
        nb = tree.query_ball_point(pts, smooth_mm, return_length=False, workers=-1)
        frac = np.array([target[i].mean() if len(i) else 0.0 for i in nb])
        target = (frac > 0.5) & sec_good
    # Drop small islands (a crevice the primary happens to miss, the underside of a loose strap that
    # hangs elsewhere in the other session): keep islands >= min_island_mm2 and >= min_island_frac
    # of the largest one (the region the primary session truly never faced, e.g. a basket bottom).
    spacing = float(np.sqrt(max(area_per_pt, 1e-9)))
    kept = 0
    if target.any():
        ti = np.where(target)[0]
        lab = _components(pts[ti], 2.5 * spacing)
        sizes = np.bincount(lab) * area_per_pt
        thr = max(float(min_island_mm2), float(min_island_frac) * float(sizes.max()))
        keep = sizes[lab] >= thr
        target[ti[~keep]] = False
        kept = int((sizes >= thr).sum())
    w = target.astype(np.float64)
    if target.any() and (~target).any() and feather_mm > 0:
        d_out = cKDTree(pts[target]).query(pts[~target], workers=-1)[0]
        ramp = np.clip(1.0 - d_out / float(feather_mm), 0.0, 1.0)
        ramp[~sec_good[~target]] = 0.0
        w[~target] = ramp
    stats = {
        "fill_area_pct": round(100.0 * float(target.mean()), 2),
        "ring_area_pct": round(100.0 * float(((w > 0) & (w < 1)).mean()), 2),
        "fill_islands": kept,
        "primary_weak_pct": round(100.0 * float(weak_p.mean()), 2),
        "unseen_by_both_pct": round(100.0 * float(((n_p < 1) & (n_s < 1)).mean()), 2),
    }
    return w, stats


# ----------------------------------------------------------------------------- OBJ / texture pages


def read_obj_uv_faces(obj_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Path]]:
    """Face centres (F,3), UV triangles (F,3,2), page index per face and page image paths (mtl order
    of first use)."""
    m = read_obj_mesh(obj_path)
    return m["centers"], m["uv"], m["pages"], m["page_imgs"]


def read_obj_mesh(obj_path: Path) -> dict[str, Any]:
    """Triangle OBJ with UVs: V (N,3), fv (F,3), centers, uv (F,3,2), pages (F,), page_imgs."""
    obj_path = Path(obj_path)
    text = obj_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    del text
    v_l, vt_l, f_l, f_page = [], [], [], []
    mtl_file = None
    page_of: dict[str, int] = {}
    cur = -1
    for ln in lines:
        if not ln:
            continue
        c0 = ln[0]
        if c0 == "v":
            if ln.startswith("v "):
                v_l.append(ln[2:])
            elif ln.startswith("vt "):
                vt_l.append(ln[3:])
        elif c0 == "f":
            f_l.append(ln[2:])
            f_page.append(cur)
        elif ln.startswith("usemtl "):
            name = ln[7:].strip()
            cur = page_of.setdefault(name, len(page_of))
        elif ln.startswith("mtllib "):
            mtl_file = ln[7:].strip()
    del lines
    V = np.array(" ".join(v_l).split(), dtype=np.float64).reshape(len(v_l), -1)[:, :3]
    VT = np.array(" ".join(vt_l).split(), dtype=np.float64).reshape(len(vt_l), -1)[:, :2]
    del v_l, vt_l
    first = f_l[0].split()[0]
    per = first.count("/") + 1
    raw = np.array(" ".join(f_l).replace("//", "/0/").replace("/", " ").split(), dtype=np.int64)
    if raw.size != len(f_l) * 3 * per:
        raise ValueError("OBJ faces are not all triangles with the same vertex format")
    raw = raw.reshape(len(f_l), 3, per)
    del f_l
    fv = raw[:, :, 0] - 1
    fv[fv < 0] += len(V) + 1
    centers = V[fv].mean(axis=1)
    if per < 2:
        raise ValueError("OBJ has no texture coordinates")
    ft = raw[:, :, 1] - 1
    uv = VT[ft]
    pages = np.asarray(f_page, dtype=np.int64)
    # Page image per material, from the mtl.
    page_imgs: list[Path] = []
    if mtl_file:
        mats: dict[str, str] = {}
        cur_m = None
        for ln in (obj_path.parent / mtl_file).read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if ln.startswith("newmtl "):
                cur_m = ln[7:].strip()
            elif ln.startswith("map_Kd ") and cur_m:
                mats[cur_m] = ln[7:].strip()
        inv = {i: n for n, i in page_of.items()}
        page_imgs = [obj_path.parent / mats.get(inv[i], "") for i in range(len(inv))]
    return {"V": V, "fv": fv, "centers": centers, "uv": uv, "pages": pages, "page_imgs": page_imgs}


def _bary_grid(k: int) -> np.ndarray:
    i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
    m = i + j <= k
    a, b = i[m] / k, j[m] / k
    return np.stack([1.0 - a - b, a, b], axis=1)


def rasterize_weight(uv_tris: np.ndarray, w_face: np.ndarray, size: tuple[int, int], down: int = 4) -> np.ndarray:
    """Weight image (H,W) float32. Faces are splatted (dense barycentric samples) on a grid ``down``
    times coarser, higher weights winning shared texels; texels outside any face take the nearest
    painted value (atlas gutters follow their island); then bilinear upscale. The weight is a smooth
    feather many texels wide, so the coarse grid loses nothing visible."""
    from PIL import Image
    from scipy.ndimage import distance_transform_edt

    H, W = size
    h, w = max(1, H // down), max(1, W // down)
    xy = np.empty(uv_tris.shape, dtype=np.float64)
    xy[..., 0] = uv_tris[..., 0] * w - 0.5
    xy[..., 1] = (1.0 - uv_tris[..., 1]) * h - 0.5
    edge = np.max(np.linalg.norm(xy - np.roll(xy, 1, axis=1), axis=2), axis=1)
    k_all = np.clip(np.ceil(2.0 * edge), 1, 256).astype(np.int64)
    wf = np.asarray(w_face, dtype=np.float32)
    img = np.zeros((h, w), np.float32)
    painted = np.zeros((h, w), bool)
    order = np.argsort(wf, kind="stable")  # higher weights painted last (win shared texels)
    chunk = 200000
    for s0 in range(0, len(order), chunk):
        ids = order[s0:s0 + chunk]
        for k in np.unique(k_all[ids]):
            sel = ids[k_all[ids] == k]
            bg = _bary_grid(int(k))
            pts = np.einsum("pk,fkd->fpd", bg, xy[sel])
            xi = np.clip(np.rint(pts[..., 0]).astype(np.int64), 0, w - 1).ravel()
            yi = np.clip(np.rint(pts[..., 1]).astype(np.int64), 0, h - 1).ravel()
            img[yi, xi] = np.repeat(wf[sel], bg.shape[0])
            painted[yi, xi] = True
    if not painted.all():
        _, (iy, ix) = distance_transform_edt(~painted, return_indices=True)
        img = img[iy, ix]
    if (h, w) != (H, W):
        img = np.asarray(Image.fromarray(img, mode="F").resize((W, H), Image.BILINEAR), dtype=np.float32)
    return np.clip(img, 0.0, 1.0)


def match_colour(src: np.ndarray, ref: np.ndarray, sel: np.ndarray, max_gain: float = 1.3) -> tuple[np.ndarray, list[float]]:
    """Per-channel gain so the mean of ``src`` on ``sel`` equals ``ref``'s. Brightness/white balance
    only: contrast is left alone (a std transfer flattened the fill region on the basket bottom)."""
    out = src.astype(np.float32).copy()
    gains: list[float] = []
    if sel.sum() < 500:
        return out, gains
    for ch in range(3):
        a = float(src[..., ch][sel].astype(np.float64).mean())
        b = float(ref[..., ch][sel].astype(np.float64).mean())
        g = float(np.clip(b / max(a, 1e-3), 1.0 / max_gain, max_gain))
        out[..., ch] = out[..., ch] * g
        gains.append(round(g, 3))
    return np.clip(out, 0, 255), gains


def two_band_blend(prim: np.ndarray, fill: np.ndarray, w: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Low frequencies mixed by ``w``; high frequencies whole from the dominant source (w>0.5 -> fill)."""
    from scipy.ndimage import gaussian_filter

    out = np.empty(prim.shape, np.uint8)
    wf = w.astype(np.float32)
    take_fill = wf > 0.5
    for ch in range(prim.shape[2]):  # per channel: keeps peak memory to a few float32 pages
        p = prim[..., ch].astype(np.float32)
        f = fill[..., ch].astype(np.float32)
        lp = gaussian_filter(p, sigma)
        lf = gaussian_filter(f, sigma)
        o = lp * (1.0 - wf) + lf * wf + np.where(take_fill, f - lf, p - lp)
        out[..., ch] = np.clip(np.rint(o), 0, 255).astype(np.uint8)
    return out


def composite_pages(
    obj_path: Path,
    fill_obj_path: Path,
    sample_pts: np.ndarray,
    sample_w: np.ndarray,
    logger: logging.Logger | None = None,
    max_gain: float = 1.0,
) -> dict[str, Any]:
    """Write the blended pages over the primary pages of ``obj_path`` (UV identical in both OBJs)."""
    from PIL import Image
    from scipy.spatial import cKDTree

    log = logger or logging.getLogger(__name__)
    Image.MAX_IMAGE_PIXELS = None
    centers, uv, pages, imgs = read_obj_uv_faces(obj_path)
    if Path(fill_obj_path).is_file():
        _c2, _uv2, _p2, fill_imgs = read_obj_uv_faces(fill_obj_path)
        if len(_c2) != len(centers) or not np.allclose(_uv2[:1000], uv[:1000], atol=1e-6):
            raise ValueError("fill OBJ does not share the primary OBJ's UV layout")
        del _c2, _uv2, _p2
    else:  # re-run from kept pages (the big fill OBJ is deleted after the first composite)
        fstem = Path(fill_obj_path).stem
        fill_imgs = [Path(fill_obj_path).parent / (p.name.replace(Path(obj_path).stem, fstem, 1)) for p in imgs]
        if not all(f.is_file() for f in fill_imgs):
            raise FileNotFoundError(f"fill pages missing: {fill_imgs}")
    w_face = sample_w[cKDTree(sample_pts).query(centers, workers=-1)[1]]
    report: dict[str, Any] = {"pages": []}
    for pi, (pimg, fimg) in enumerate(zip(imgs, fill_imgs)):
        sel = pages == pi
        if not sel.any() or not (w_face[sel] > 0).any():
            report["pages"].append({"page": pimg.name, "fill_texels_pct": 0.0})
            continue
        backup = Path(fill_obj_path).parent / f"{pimg.stem}_primary{pimg.suffix}"
        if not backup.exists():  # keep the primary-only page: lets the blend be redone without Metashape
            backup.write_bytes(pimg.read_bytes())
        prim = np.asarray(Image.open(backup).convert("RGB"))
        fill = np.asarray(Image.open(fimg).convert("RGB"))
        H, W = prim.shape[:2]
        wimg = rasterize_weight(uv[sel], w_face[sel], (H, W))
        ring = (wimg > 0.02) & (wimg < 0.98) & (prim.max(axis=2) > 8) & (fill.max(axis=2) > 8)
        fill_m, gains = match_colour(fill, prim, ring, max_gain=max_gain)
        out = two_band_blend(prim, fill_m, wimg)
        Image.fromarray(out).save(pimg, compress_level=1)
        rep = {
            "page": pimg.name,
            "fill_texels_pct": round(100.0 * float((wimg > 0.5).mean()), 2),
            "ring_texels": int(ring.sum()),
            "colour_gain_rgb": gains,
        }
        report["pages"].append(rep)
        log.info("Primary-fill page %s: %s", pimg.name, rep)
    return report


# ----------------------------------------------------------------------------- pipeline entry


def run_primary_fill(
    stl_path: Path,
    poses: list[dict[str, Any]],
    primary: str,
    obj_path: Path,
    fill_obj_path: Path,
    work_dir: Path,
    mf_cfg: dict[str, Any],
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """``poses``: [{pose_id, cameras_json, T_ms_to_stl_path, exclude}]. Writes work/primary_fill.json."""
    from core.multipose_consistency import load_stl, load_views, sample_surface, stl_raycaster

    log = logger or logging.getLogger(__name__)
    V, F = load_stl(stl_path)
    rc = stl_raycaster(V, F)
    n = int(mf_cfg.get("rigid_primary_fill_samples", 300000))
    pts, nrm = sample_surface(V, F, n)
    tri = V[F]
    total_area = float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())
    del tri
    q_p = np.zeros(n)
    n_p = np.zeros(n, dtype=np.int32)
    q_s = np.zeros(n)
    n_s = np.zeros(n, dtype=np.int32)
    for p in poses:
        views = load_views(Path(p["cameras_json"]), exclude=p.get("exclude") or ())
        T = np.load(str(p["T_ms_to_stl_path"]))
        q, c = pose_coverage(rc, pts, nrm, views, T)
        if p["pose_id"] == primary:
            q_p, n_p = np.maximum(q_p, q), n_p + c
        else:
            q_s, n_s = np.maximum(q_s, q), n_s + c
    w, stats = fill_weights(
        pts, q_p, n_p, q_s, n_s, total_area / n,
        feather_mm=float(mf_cfg.get("rigid_primary_fill_feather_mm", 8.0)),
        min_island_mm2=float(mf_cfg.get("rigid_primary_fill_min_island_mm2", 400.0)),
        min_island_frac=float(mf_cfg.get("rigid_primary_fill_min_island_frac", 0.15)),
    )
    stats["primary"] = primary
    log.info("Primary-fill (%s): %s", primary, stats)
    stats["composite"] = composite_pages(
        obj_path, fill_obj_path, pts, w, logger=log,
        max_gain=float(mf_cfg.get("rigid_primary_fill_colour_max_gain", 1.0)),
    )
    if bool(mf_cfg.get("rigid_unseen_fix", True)):
        stats["unseen_fix"] = _fix_unseen(obj_path, pts, nrm, q_p, w, mf_cfg, log)
    (Path(work_dir) / "primary_fill.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def _fix_unseen(obj_path: Path, pts, nrm, q_p, w, mf_cfg: dict[str, Any], log: logging.Logger) -> dict[str, Any]:
    """core/rigid_unseen_fix.py on the composited pages (strap undersides, crevices)."""
    from PIL import Image

    from core.rigid_unseen_fix import face_normals, faces_from_samples, fix_unseen_texels

    Image.MAX_IMAGE_PIXELS = None
    mesh = read_obj_mesh(obj_path)
    fn = face_normals(mesh["V"], mesh["fv"])
    trusted_s = (q_p >= float(mf_cfg.get("rigid_unseen_trusted_px_per_mm", 3.0))) | (w > 0.5)
    trusted_f, sign = faces_from_samples(mesh["centers"], fn, pts, nrm, trusted_s, default=False)
    if sign < 0:  # OBJ wound opposite to the STL: flip so "inward" is inward
        mesh["fv"] = mesh["fv"][:, ::-1].copy()
        mesh["uv"] = mesh["uv"][:, ::-1].copy()
    imgs = [np.array(Image.open(p).convert("RGB")) for p in mesh["page_imgs"]]
    rep = fix_unseen_texels(
        mesh, imgs, trusted_f,
        mirror_max_mm=float(mf_cfg.get("rigid_unseen_mirror_max_mm", 8.0)),
        clone_max_mm=float(mf_cfg.get("rigid_unseen_clone_max_mm", 40.0)),
        logger=log,
    )
    for p, img in zip(mesh["page_imgs"], imgs):
        Image.fromarray(img).save(p, compress_level=1)
    rep["winding_sign"] = int(sign)
    return rep


def remove_fill_export(fill_obj_path: Path) -> None:
    """The fill OBJ is only a carrier for its pages; keep the pages in work/, drop the big OBJ."""
    try:
        Path(fill_obj_path).unlink()
    except OSError:
        pass



def run_primary_fill_stage(
    stl_path: Path,
    manifest_poses: list[dict[str, Any]],
    pose_results: list[dict[str, Any]],
    primary: str,
    obj_path: Path,
    fill_obj_path: Path,
    work_dir: Path,
    config: dict[str, Any],
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Orchestrator hook (after the two Metashape texture passes). Never raises: on failure the
    primary-only pages stay, and unseen texels get the usual dominant-colour fill."""
    log = logger or logging.getLogger(__name__)
    excl = {m["pose_id"]: list(m.get("bad_cameras") or []) for m in manifest_poses}
    poses = [
        {
            "pose_id": pr["pose_id"],
            "cameras_json": pr["cameras_json"],
            "T_ms_to_stl_path": pr["T_ms_to_stl_path"],
            "exclude": excl.get(pr["pose_id"], []),
        }
        for pr in pose_results
    ]
    try:
        stats = run_primary_fill(stl_path, poses, primary, obj_path, fill_obj_path, work_dir, config.get("multiface", {}), logger=log)
        remove_fill_export(fill_obj_path)
        return stats
    except Exception as exc:
        log.error("Primary-fill compositing failed (%s); keeping the primary-only texture.", exc)
        return {"primary": primary, "error": str(exc)}
