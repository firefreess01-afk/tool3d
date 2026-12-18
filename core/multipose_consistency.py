"""Multi-pose consistency metrics for rigid artifacts textured from several flips (P0).

  M1  edge error   : projected STL occluding contour vs mask boundary, per camera, full-res px
                     (sub-pixel: contour by ray bisection, mask by signed distance transform).
  M2  pattern shift: for texture-rich surface patches seen by two poses, the tangent-plane
                     shift (mm) that best aligns pose B's photo detail onto pose A's (NCC search).
                     A rigid object registered perfectly gives ~0; a ghost/seam offset shows up here.
  M3  seam colour  : CIE76 Delta-E of the colour each pose assigns to the same STL points
                     (+ per-pose luminance / RGB ratios, the input of exposure harmonisation).

All poses are given as (pose_id, cameras.json, T_ms_to_stl). Works on real Metashape exports
and on the virtual bench alike.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from core.raycast_camera import (
    MeshRaycaster,
    extract_contour_points,
    mask_signed_distance,
    sample_grid_bilinear,
)
from core.silhouette_qa import decompose_rigid_camera_in_stl, project_points_metashape


# --------------------------------------------------------------------------- inputs


@dataclass
class CameraView:
    label: str
    sensor: dict[str, Any]
    M_c2w_ms: np.ndarray
    photo_path: Path | None
    mask_path: Path | None

    def in_stl(self, T_ms_to_stl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return decompose_rigid_camera_in_stl(self.M_c2w_ms, np.asarray(T_ms_to_stl, dtype=np.float64))


def load_views(cameras_json: Path, exclude: Iterable[str] = (), labels: Iterable[str] | None = None) -> list[CameraView]:
    data = json.loads(Path(cameras_json).read_text(encoding="utf-8"))
    sensors = {str(k): v for k, v in data.get("sensors", {}).items()}
    excl = set(exclude)
    only = set(labels) if labels is not None else None
    out = []
    for cam in data.get("cameras", []):
        if not (cam.get("aligned") and cam.get("enabled") and cam.get("transform_c2w")):
            continue
        if cam["label"] in excl or (only is not None and cam["label"] not in only):
            continue
        sensor = sensors.get(str(cam.get("sensor_key")))
        if sensor is None:
            continue
        out.append(
            CameraView(
                label=cam["label"],
                sensor=sensor,
                M_c2w_ms=np.asarray(cam["transform_c2w"], dtype=np.float64).reshape(4, 4),
                photo_path=Path(cam["photo_path"]) if cam.get("photo_path") else None,
                mask_path=Path(cam["mask_path"]) if cam.get("mask_path") else None,
            )
        )
    return out


def spread_subset(views: list[CameraView], max_views: int) -> list[CameraView]:
    """Farthest-point subset by viewing direction (same idea as silhouette_qa.select_spread_cameras)."""
    if max_views <= 0 or len(views) <= max_views:
        return list(views)
    dirs = np.array([v.M_c2w_ms[:3, 2] / max(np.linalg.norm(v.M_c2w_ms[:3, 2]), 1e-12) for v in views])
    sel = [0]
    mind = np.full(len(views), np.inf)
    for _ in range(max_views - 1):
        mind = np.minimum(mind, 1.0 - dirs @ dirs[sel[-1]])
        mind[sel] = -1.0
        sel.append(int(np.argmax(mind)))
    return [views[i] for i in sorted(sel)]


def load_stl(stl_path: Path) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    m = trimesh.load(str(stl_path), process=False, force="mesh")
    return np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64)


def stl_raycaster(vertices: np.ndarray, faces: np.ndarray) -> MeshRaycaster:
    rc = MeshRaycaster()
    rc.add_mesh(vertices, faces)
    return rc


def sample_surface(vertices: np.ndarray, faces: np.ndarray, n: int, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    v = vertices[faces]
    cr = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    fid = rng.choice(len(faces), size=int(n), p=area / area.sum())
    r1, r2 = rng.random(len(fid)), rng.random(len(fid))
    f = r1 + r2 > 1
    r1[f], r2[f] = 1 - r1[f], 1 - r2[f]
    pts = (1 - r1 - r2)[:, None] * v[fid, 0] + r1[:, None] * v[fid, 1] + r2[:, None] * v[fid, 2]
    nrm = cr[fid] / np.maximum(np.linalg.norm(cr[fid], axis=1, keepdims=True), 1e-12)
    return pts, nrm


_MASK_SD_CACHE: dict[tuple[str, float], np.ndarray] = {}


def mask_sd(mask_path: Path, sensor: dict[str, Any], mask_scale: float) -> np.ndarray:
    """Signed distance to the mask boundary (mask raster px, + inside), moved outward by the
    calibrated mask edge offset of this mask (core/mask_edge.py; 0 when not calibrated)."""
    from core.mask_edge import offset_for

    off = offset_for(mask_path)
    key = (str(mask_path), round(mask_scale, 4), round(off, 4))
    if key not in _MASK_SD_CACHE:
        if len(_MASK_SD_CACHE) > 64:
            _MASK_SD_CACHE.clear()
        w = max(16, int(round(sensor["width"] * mask_scale)))
        h = max(16, int(round(sensor["height"] * mask_scale)))
        with Image.open(mask_path) as im:
            g = im.convert("L")
            if g.size != (w, h):
                g = g.resize((w, h), Image.Resampling.BILINEAR)
            m = np.asarray(g) > 127
        _MASK_SD_CACHE[key] = mask_signed_distance(m) + off * mask_scale
    return _MASK_SD_CACHE[key]


def load_image(path: Path, sensor: dict[str, Any], img_scale: float) -> np.ndarray:
    w = max(16, int(round(sensor["width"] * img_scale)))
    h = max(16, int(round(sensor["height"] * img_scale)))
    with Image.open(path) as im:
        if img_scale < 0.99:
            im.draft("RGB", (w, h))
        im = im.convert("RGB")
        if im.size != (w, h):
            im = im.resize((w, h), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.float32)


# --------------------------------------------------------------------------- M1 edge error


def camera_edge_residuals(
    rc: MeshRaycaster,
    view: CameraView,
    T_ms_to_stl: np.ndarray,
    contour_scale: float = 0.5,
    mask_scale: float = 1.0,
    max_points: int = 3000,
) -> tuple[np.ndarray, np.ndarray]:
    """Signed residuals (full-res px, + = STL contour inside the mask) and the 3D contour points."""
    R_c, c = view.in_stl(T_ms_to_stl)
    pts, uv = extract_contour_points(rc, R_c, c, view.sensor, scale=contour_scale, max_points=max_points)
    if len(pts) == 0 or view.mask_path is None or not view.mask_path.is_file():
        return np.empty(0), pts
    sd = mask_sd(view.mask_path, view.sensor, mask_scale)
    res = sample_grid_bilinear(sd, uv[:, 0] * mask_scale, uv[:, 1] * mask_scale) / mask_scale
    return res, pts


def edge_error_report(
    rc: MeshRaycaster,
    views: list[CameraView],
    T_ms_to_stl: np.ndarray,
    contour_scale: float = 0.5,
    mask_scale: float = 1.0,
    max_views: int = 0,
) -> dict[str, Any]:
    per_cam: dict[str, dict[str, float]] = {}
    for v in spread_subset(views, max_views):
        res, _ = camera_edge_residuals(rc, v, T_ms_to_stl, contour_scale, mask_scale)
        if len(res) < 20:
            continue
        a = np.abs(res)
        per_cam[v.label] = {
            "median_px": float(np.median(a)),
            "p90_px": float(np.percentile(a, 90)),
            "bias_px": float(np.median(res)),
            "n": int(len(res)),
        }
    if not per_cam:
        return {"cameras": 0, "per_camera": {}}
    med = np.array([d["median_px"] for d in per_cam.values()])
    p90 = np.array([d["p90_px"] for d in per_cam.values()])
    return {
        "cameras": len(per_cam),
        "median_px": float(np.median(med)),
        "p90_px": float(np.median(p90)),
        "worst_camera_median_px": float(med.max()),
        "bias_px": float(np.median([d["bias_px"] for d in per_cam.values()])),
        "per_camera": per_cam,
    }


# --------------------------------------------------------------------------- per-pose colour sampling


def _project_visible(
    rc: MeshRaycaster, pts: np.ndarray, nrm: np.ndarray, view: CameraView, T: np.ndarray, min_cos: float, vis_tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Indices of points visible in ``view`` with their full-res (u, v), cos(view, normal) and distance."""
    R_c, c = view.in_stl(T)
    u, v, front = project_points_metashape(pts, R_c, c, view.sensor)
    idx = np.where(front)[0]
    W, H = float(view.sensor["width"]), float(view.sensor["height"])
    ok = (u > 2) & (u < W - 2) & (v > 2) & (v < H - 2)
    idx, u, v = idx[ok], u[ok], v[ok]
    vec = c - pts[idx]
    dist = np.linalg.norm(vec, axis=1)
    cosv = np.einsum("ij,ij->i", vec / np.maximum(dist, 1e-12)[:, None], nrm[idx])
    sel = cosv > min_cos
    idx, u, v, cosv, dist = idx[sel], u[sel], v[sel], cosv[sel], dist[sel]
    if len(idx):
        vis = rc.visible_from(pts[idx], c, vis_tol)
        idx, u, v, cosv, dist = idx[vis], u[vis], v[vis], cosv[vis], dist[vis]
    return idx, np.stack([u, v], axis=1), cosv, dist


def pose_colours(
    rc: MeshRaycaster,
    pts: np.ndarray,
    nrm: np.ndarray,
    views: list[CameraView],
    T: np.ndarray,
    img_scale: float = 0.5,
    min_cos: float = 0.5,
    vis_tol: float = 0.5,
    use_mask: bool = True,
) -> dict[str, np.ndarray]:
    """cos^4-weighted mean RGB of each STL point over the pose's cameras, plus best-camera info."""
    n = len(pts)
    acc = np.zeros((n, 3))
    wsum = np.zeros(n)
    best_cos = np.zeros(n)
    best_cam = np.full(n, -1, dtype=np.int64)
    best_dist = np.zeros(n)
    best_rgb = np.zeros((n, 3))
    for ci, view in enumerate(views):
        if view.photo_path is None or not view.photo_path.is_file():
            continue
        idx, uv, cosv, dist = _project_visible(rc, pts, nrm, view, T, min_cos, vis_tol)
        if len(idx) == 0:
            continue
        if use_mask and view.mask_path is not None and view.mask_path.is_file():
            sd = mask_sd(view.mask_path, view.sensor, img_scale)
            inm = sample_grid_bilinear(sd, uv[:, 0] * img_scale, uv[:, 1] * img_scale) > 1.0
            idx, uv, cosv, dist = idx[inm], uv[inm], cosv[inm], dist[inm]
        img = load_image(view.photo_path, view.sensor, img_scale)
        col = sample_grid_bilinear(img, uv[:, 0] * img_scale, uv[:, 1] * img_scale)
        wt = cosv**4
        acc[idx] += col * wt[:, None]
        wsum[idx] += wt
        better = cosv > best_cos[idx]
        best_cos[idx[better]] = cosv[better]
        best_cam[idx[better]] = ci
        best_dist[idx[better]] = dist[better]
        best_rgb[idx[better]] = col[better]
    seen = wsum > 1e-6
    out = np.zeros_like(acc)
    out[seen] = acc[seen] / wsum[seen, None]
    return {"rgb": out, "seen": seen, "best_cam": best_cam, "best_cos": best_cos, "best_dist": best_dist, "best_rgb": best_rgb}


def srgb_to_lab(rgb255: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(rgb255, dtype=np.float64) / 255.0, 0, 1)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[:, 1] - 16
    a = 500 * (f[:, 0] - f[:, 1])
    b = 200 * (f[:, 1] - f[:, 2])
    return np.stack([L, a, b], axis=1)


def colour_pair_stats(
    ca: dict[str, np.ndarray], cb: dict[str, np.ndarray], min_points: int = 200, frontal_cos: float = 0.8
) -> dict[str, Any]:
    """Delta-E of the blended colours + exposure ratios B/A.

    Ratios use each pose's most frontal camera on points both poses see nearly head-on: lighting
    is fixed to the camera rig, so a flip changes the shading of oblique views much more than
    that of frontal ones (averaging every camera mixes shading into the exposure estimate).
    """
    both = ca["seen"] & cb["seen"]
    n = int(both.sum())
    if n < min_points:
        return {"n_points": n}
    A, B = ca["rgb"][both], cb["rgb"][both]
    de = np.linalg.norm(srgb_to_lab(A) - srgb_to_lab(B), axis=1)
    front = both & (ca.get("best_cos", np.zeros(len(both))) > frontal_cos) & (cb.get("best_cos", np.zeros(len(both))) > frontal_cos)
    if int(front.sum()) >= min_points and "best_rgb" in ca and "best_rgb" in cb:
        RA, RB, ratio_src, n_ratio = ca["best_rgb"][front], cb["best_rgb"][front], "frontal_best_camera", int(front.sum())
    else:
        RA, RB, ratio_src, n_ratio = A, B, "blended", n
    la, lb = RA.mean(axis=1), RB.mean(axis=1)
    ok = (la > 8) & (lb > 8) & (la < 247) & (lb < 247)
    log_ratio = float(np.median(np.log(lb[ok] / la[ok]))) if ok.sum() > 20 else 0.0
    ch = []
    for k in range(3):
        okk = ok & (RA[:, k] > 8) & (RB[:, k] > 8)
        ch.append(float(np.median(np.log(RB[okk, k] / RA[okk, k]))) if okk.sum() > 20 else log_ratio)
    return {
        "n_points": n,
        "delta_e_median": float(np.median(de)),
        "delta_e_p90": float(np.percentile(de, 90)),
        "log_lum_ratio_b_over_a": log_ratio,
        "log_rgb_ratio_b_over_a": ch,
        "ratio_source": ratio_src,
        "ratio_points": n_ratio,
    }


# --------------------------------------------------------------------------- M2 pattern shift


def _lum(img: np.ndarray) -> np.ndarray:
    return img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def pattern_shift(
    rc: MeshRaycaster,
    pts: np.ndarray,
    nrm: np.ndarray,
    views_a: list[CameraView],
    T_a: np.ndarray,
    cols_a: dict[str, np.ndarray],
    views_b: list[CameraView],
    T_b: np.ndarray,
    cols_b: dict[str, np.ndarray],
    n_patches: int = 160,
    half_px: int = 10,
    max_shift_mm: float = 2.5,
    min_cos: float = 0.6,
    min_ncc: float = 0.7,
    seed: int = 5,
) -> dict[str, Any]:
    """Shift (mm) of pose B's photo detail relative to pose A on shared, textured surface patches.

    A patch is a pixel block of pose A's most frontal camera; its pixels are ray-cast onto the STL
    (exact surface points, no tangent-plane parallax), projected into pose B's most frontal camera
    and B is searched over pixel shifts. Both patches are de-trended (plane fit) so shading and
    exposure differences between poses do not bias the NCC peak.
    """
    from core.raycast_camera import pixels_to_normalized

    rng = np.random.default_rng(seed)
    cand = np.where((cols_a["best_cos"] > min_cos) & (cols_b["best_cos"] > min_cos))[0]
    if len(cand) < 20:
        return {"patches": 0, "valid": 0}
    cand = rng.choice(cand, size=min(len(cand), n_patches * 3), replace=False)
    g = np.arange(-half_px, half_px + 1, dtype=np.float64)
    gu, gv = np.meshgrid(g, g)
    gu, gv = gu.ravel(), gv.ravel()
    G = len(gu)
    X = np.stack([np.ones(G), gu, gv], axis=1)
    Q = np.eye(G) - X @ np.linalg.pinv(X)  # removes mean + linear ramp

    # 1) A patches: pixels around the projection in A's best camera -> exact STL points.
    surf = np.full((len(cand), G, 3), np.nan)
    a_vals = np.full((len(cand), G), np.nan)
    cam_a = cols_a["best_cam"][cand]
    for ci in np.unique(cam_a):
        rows = np.where(cam_a == ci)[0]
        v = views_a[int(ci)]
        R_c, c = v.in_stl(T_a)
        u0, v0, _ = project_points_metashape(pts[cand[rows]], R_c, c, v.sensor)
        uu = (u0[:, None] + gu[None, :]).ravel()
        vv = (v0[:, None] + gv[None, :]).ravel()
        x, y = pixels_to_normalized(uu, vv, v.sensor)
        d = np.stack([x, y, np.ones_like(x)], axis=1)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        d = d @ R_c.T
        hit = rc.cast(np.broadcast_to(c, d.shape), d)
        t = hit["t_hit"]
        P = c + d * np.where(np.isfinite(t), t, np.nan)[:, None]
        surf[rows] = P.reshape(len(rows), G, 3)
        img = _lum(load_image(v.photo_path, v.sensor, 1.0))
        a_vals[rows] = sample_grid_bilinear(img, uu, vv).reshape(len(rows), G)
    # Reject patches crossing a depth discontinuity (points far from the centre sample).
    rad = np.linalg.norm(surf - pts[cand][:, None, :], axis=2)
    fa = np.array([float(views_a[i].sensor["f"]) for i in cam_a])
    pitch_a = cols_a["best_dist"][cand] / fa
    ok = np.all(np.isfinite(rad), axis=1) & (np.nanmax(rad, axis=1) < 3.0 * half_px * pitch_a)
    ad = a_vals @ Q.T
    detail = np.sqrt(np.nanmean(ad * ad, axis=1))
    detail[~ok] = 0
    keep = np.argsort(-detail)[:n_patches]
    keep = keep[detail[keep] > 3.0]
    if len(keep) == 0:
        return {"patches": 0, "valid": 0}

    # 2) B: project the same surface points into B's best camera, search pixel shifts.
    cam_b = cols_b["best_cam"][cand[keep]]
    fb = np.array([float(views_b[i].sensor["f"]) for i in cam_b])
    pitch_b = cols_b["best_dist"][cand[keep]] / fb
    steps = int(np.clip(math.ceil(max_shift_mm / max(float(np.median(pitch_b)), 1e-6)), 2, 16))
    s = np.arange(-steps, steps + 1, dtype=np.float64)
    su, sv = np.meshgrid(s, s)
    su, sv = su.ravel(), sv.ravel()
    S = len(su)
    ncc = np.full((len(keep), S), -2.0)
    for ci in np.unique(cam_b):
        rows = np.where(cam_b == ci)[0]
        v = views_b[int(ci)]
        R_c, c = v.in_stl(T_b)
        img = _lum(load_image(v.photo_path, v.sensor, 1.0))
        H, W = img.shape
        for r in rows:
            k = keep[r]
            ub, vb, front = project_points_metashape(surf[k], R_c, c, v.sensor)
            if len(ub) != G or not np.all(front):
                continue
            uu = ub[None, :] + su[:, None]
            vv = vb[None, :] + sv[:, None]
            inside = (uu > 1) & (uu < W - 1) & (vv > 1) & (vv < H - 1)
            if not inside.all():
                continue
            bvals = sample_grid_bilinear(img, uu.ravel(), vv.ravel()).reshape(S, G)
            bd = bvals @ Q.T
            a = ad[k]
            ncc[r] = (bd @ a) / (np.sqrt((bd * bd).sum(axis=1) * (a @ a)) + 1e-9)
    best = np.argmax(ncc, axis=1)
    peak = ncc[np.arange(len(keep)), best]
    n_side = 2 * steps + 1
    bi, bj = best // n_side, best % n_side
    interior = (bi > 0) & (bi < n_side - 1) & (bj > 0) & (bj < n_side - 1)
    valid = (peak >= min_ncc) & interior
    mags = np.full(len(keep), np.nan)
    vecs = np.full((len(keep), 3), np.nan)

    def _parab(m1: float, c0: float, p1: float) -> float:
        d = m1 - 2 * c0 + p1
        return 0.0 if abs(d) < 1e-12 else float(np.clip(0.5 * (m1 - p1) / d, -0.5, 0.5))

    for r in np.where(valid)[0]:
        grid = ncc[r].reshape(n_side, n_side)
        i, j = bi[r], bj[r]
        du = s[j] + _parab(grid[i, j - 1], grid[i, j], grid[i, j + 1])
        dv = s[i] + _parab(grid[i - 1, j], grid[i, j], grid[i + 1, j])
        mags[r] = math.hypot(du, dv) * pitch_b[r]
        v = views_b[int(cam_b[r])]
        R_c, _ = v.in_stl(T_b)
        vecs[r] = (du * R_c[:, 0] + dv * R_c[:, 1]) * pitch_b[r]
    nv = int(valid.sum())
    out: dict[str, Any] = {"patches": int(len(keep)), "valid": nv, "search_mm": float(steps * np.median(pitch_b))}
    if nv:
        m = mags[valid]
        out.update(
            {
                "median_mm": float(np.median(m)),
                "p90_mm": float(np.percentile(m, 90)),
                "median_px_b": float(np.median(m / pitch_b[valid])),
                "mean_vector_mm": [float(x) for x in np.median(vecs[valid], axis=0)],
                "median_ncc": float(np.median(peak[valid])),
                "pixel_mm_b": float(np.median(pitch_b)),
            }
        )
    return out


# --------------------------------------------------------------------------- full report


def evaluate_multipose(
    stl_path: Path,
    poses: list[tuple[str, Path, np.ndarray]],
    exclude: dict[str, list[str]] | None = None,
    n_points: int = 30000,
    contour_scale: float = 0.5,
    mask_scale: float = 1.0,
    img_scale: float = 0.5,
    edge_views: int = 0,
    do_m1: bool = True,
    do_m2: bool = True,
    do_m3: bool = True,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """M1 per pose, M2 + M3 per pose pair. ``poses`` = [(pose_id, cameras.json, T_ms_to_stl)]."""
    verts, faces = load_stl(stl_path)
    rc = stl_raycaster(verts, faces)
    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    pts, nrm = sample_surface(verts, faces, n_points)
    exclude = exclude or {}
    report: dict[str, Any] = {"stl_diag_mm": diag, "poses": {}, "pairs": {}}
    views = {pid: load_views(cj, exclude.get(pid, ())) for pid, cj, _ in poses}
    Ts = {pid: np.asarray(T, dtype=np.float64) for pid, _, T in poses}
    cols: dict[str, dict[str, np.ndarray]] = {}
    for pid, _, _ in poses:
        entry: dict[str, Any] = {"cameras": len(views[pid])}
        if do_m1:
            entry["m1_edge"] = edge_error_report(rc, views[pid], Ts[pid], contour_scale, mask_scale, edge_views)
        if do_m2 or do_m3:
            cols[pid] = pose_colours(rc, pts, nrm, views[pid], Ts[pid], img_scale=img_scale, vis_tol=0.004 * diag)
            entry["coverage"] = float(cols[pid]["seen"].mean())
        report["poses"][pid] = entry
        if logger:
            m1 = entry.get("m1_edge", {})
            logger.info("M1 %s: median %.2f px p90 %.2f px (%s cams)", pid, m1.get("median_px", float("nan")), m1.get("p90_px", float("nan")), m1.get("cameras"))
    ids = [p[0] for p in poses]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            pair: dict[str, Any] = {}
            if do_m3:
                pair["m3_colour"] = colour_pair_stats(cols[a], cols[b])
            if do_m2:
                pair["m2_shift"] = pattern_shift(rc, pts, nrm, views[a], Ts[a], cols[a], views[b], Ts[b], cols[b])
            report["pairs"][f"{a}|{b}"] = pair
            if logger:
                logger.info(
                    "pair %s|%s: M2 median %s mm (%s/%s patches), M3 dE %s",
                    a,
                    b,
                    pair.get("m2_shift", {}).get("median_mm"),
                    pair.get("m2_shift", {}).get("valid"),
                    pair.get("m2_shift", {}).get("patches"),
                    pair.get("m3_colour", {}).get("delta_e_median"),
                )
    report["summary"] = summarize(report)
    report["_colours"] = cols  # in-memory only (dropped by write_report)
    return report


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    m1 = [p["m1_edge"]["median_px"] for p in report["poses"].values() if p.get("m1_edge", {}).get("cameras")]
    m1p = [p["m1_edge"]["p90_px"] for p in report["poses"].values() if p.get("m1_edge", {}).get("cameras")]
    m2 = [q["m2_shift"]["median_mm"] for q in report["pairs"].values() if q.get("m2_shift", {}).get("valid")]
    m3 = [q["m3_colour"]["delta_e_median"] for q in report["pairs"].values() if "delta_e_median" in q.get("m3_colour", {})]
    return {
        "m1_median_px": float(np.max(m1)) if m1 else None,
        "m1_p90_px": float(np.max(m1p)) if m1p else None,
        "m2_median_mm": float(np.max(m2)) if m2 else None,
        "m3_delta_e": float(np.max(m3)) if m3 else None,
    }


def write_report(report: dict[str, Any], path: Path) -> None:
    clean = {k: v for k, v in report.items() if not k.startswith("_")}
    Path(path).write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
