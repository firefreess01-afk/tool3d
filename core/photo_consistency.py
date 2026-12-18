"""Photometric agreement between two registered photo poses on the shared STL.

Used to break the 180-degree "yaw" ambiguity of box-like soft artifacts (handbags): the
body looks the same from the front and back, so a pose whose geometric fit is weak (straps,
noisy rough mesh) can land rotated 180 deg about its viewing axis with the same silhouette
IoU. The fabric details seen by BOTH poses on the side band (stencils, seams, stains) then
disagree. We colour STL surface samples from each pose's photos, keep only local detail
(luminance minus a neighbourhood mean, so per-session lighting cancels), and correlate.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from core.silhouette_qa import decompose_rigid_camera_in_stl, project_points_metashape


def sample_stl_surface(stl_path: Path, n_points: int = 200000, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    mesh = trimesh.load(str(stl_path), process=False, force="mesh")
    pts, fid = trimesh.sample.sample_surface_even(mesh, int(n_points), seed=seed)
    return np.asarray(pts, dtype=np.float64), np.asarray(mesh.face_normals[fid], dtype=np.float64)


def colour_points_from_pose(
    pts: np.ndarray,
    nrm: np.ndarray,
    cameras_json: Path,
    T_ms_to_stl: np.ndarray,
    scale: float = 0.25,
    min_cos: float = 0.35,
    depth_tol_mm: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean colour of each STL sample over the pose cameras that see it (z-buffered, in-mask)."""
    data = json.loads(Path(cameras_json).read_text(encoding="utf-8"))
    sensors = {str(k): v for k, v in data.get("sensors", {}).items()}
    acc = np.zeros((len(pts), 3), dtype=np.float64)
    wsum = np.zeros(len(pts), dtype=np.float64)
    for cam in data.get("cameras", []):
        if not (cam.get("aligned") and cam.get("enabled") and cam.get("transform_c2w") and cam.get("photo_path")):
            continue
        sensor = sensors.get(str(cam.get("sensor_key")))
        if sensor is None or not Path(cam["photo_path"]).is_file():
            continue
        R_c, c_c = decompose_rigid_camera_in_stl(np.asarray(cam["transform_c2w"], dtype=np.float64).reshape(4, 4), T_ms_to_stl)
        u, v, front = project_points_metashape(pts, R_c, c_c, sensor, scale=scale)
        idx = np.where(front)[0]
        w = max(16, int(sensor["width"] * scale))
        h = max(16, int(sensor["height"] * scale))
        ui = np.rint(u).astype(np.int64)
        vi = np.rint(v).astype(np.int64)
        ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        idx, ui, vi = idx[ok], ui[ok], vi[ok]
        if len(idx) == 0:
            continue
        view = c_c - pts[idx]
        dist = np.linalg.norm(view, axis=1)
        view /= np.maximum(dist, 1e-9)[:, None]
        cosv = np.einsum("ij,ij->i", view, nrm[idx])
        zbuf = np.full((h, w), np.inf)
        np.minimum.at(zbuf, (vi, ui), dist)
        vis = (dist <= zbuf[vi, ui] + depth_tol_mm) & (cosv > min_cos)
        with Image.open(cam["photo_path"]) as im:
            im.draft("RGB", (w, h))
            img = np.asarray(im.convert("RGB").resize((w, h)), dtype=np.float64)
        if cam.get("mask_path") and Path(cam["mask_path"]).is_file():
            with Image.open(cam["mask_path"]) as mk:
                mask = np.asarray(mk.convert("L").resize((w, h))) > 127
            vis &= mask[vi, ui]
        sel = idx[vis]
        wt = cosv[vis] ** 4
        acc[sel] += img[vi[vis], ui[vis]] * wt[:, None]
        wsum[sel] += wt
    seen = wsum > 1e-3
    col = np.zeros_like(acc)
    col[seen] = acc[seen] / wsum[seen, None]
    return col, seen


def _local_detail(pts: np.ndarray, lum: np.ndarray, seen: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros(len(pts), dtype=np.float64)
    if int(seen.sum()) <= k:
        return out
    tree = cKDTree(pts[seen])
    _, nn = tree.query(pts[seen], k=k, workers=-1)
    vals = lum[seen]
    out[seen] = vals - vals[nn].mean(axis=1)
    return out


def detail_correlation(
    pts: np.ndarray,
    nrm: np.ndarray,
    col_a: np.ndarray,
    seen_a: np.ndarray,
    col_b: np.ndarray,
    seen_b: np.ndarray,
    side_axis: np.ndarray,
    k: int = 25,
    max_axis_cos: float = 0.6,
) -> dict[str, float]:
    """Correlation of local luminance detail on the side band seen by both poses."""
    ax = np.asarray(side_axis, dtype=np.float64)
    ax /= max(float(np.linalg.norm(ax)), 1e-12)
    both = seen_a & seen_b & (np.abs(nrm @ ax) < max_axis_cos)
    n = int(both.sum())
    if n < 500:
        return {"n_points": n, "raw_corr": 0.0, "detail_corr": 0.0}
    la, lb = col_a.mean(axis=1), col_b.mean(axis=1)
    da = _local_detail(pts, la, seen_a, k)
    db = _local_detail(pts, lb, seen_b, k)
    return {
        "n_points": n,
        "raw_corr": float(np.corrcoef(la[both], lb[both])[0, 1]),
        "detail_corr": float(np.corrcoef(da[both], db[both])[0, 1]),
    }


def yaw180_transform(axis: np.ndarray, center: np.ndarray) -> np.ndarray:
    """4x4 rigid 180-deg rotation about `axis` through `center`."""
    a = np.asarray(axis, dtype=np.float64)
    a /= max(float(np.linalg.norm(a)), 1e-12)
    R = 2.0 * np.outer(a, a) - np.eye(3)
    Y = np.eye(4)
    Y[:3, :3] = R
    Y[:3, 3] = np.asarray(center, dtype=np.float64) - R @ np.asarray(center, dtype=np.float64)
    return Y


def check_yaw180_by_photo_consistency(
    stl_path: Path,
    weak_cameras_json: Path,
    T_weak: np.ndarray,
    ref_cameras_json: Path,
    T_ref: np.ndarray,
    weak_cam_dir: np.ndarray,
    min_gain: float = 0.10,
    min_detail: float = 0.05,
    n_points: int = 200000,
    scale: float = 0.25,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Test the weak pose rotated 180 deg about its own viewing axis against the reference pose.

    Returns metrics plus ``apply`` and ``T_yaw`` (MS->STL similarity to seed re-registration).
    """
    pts, nrm = sample_stl_surface(stl_path, n_points=n_points)
    center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    axis = np.asarray(weak_cam_dir, dtype=np.float64)
    Y = yaw180_transform(axis, center)
    T_yaw = Y @ np.asarray(T_weak, dtype=np.float64)

    col_r, seen_r = colour_points_from_pose(pts, nrm, ref_cameras_json, T_ref, scale=scale)
    col_c, seen_c = colour_points_from_pose(pts, nrm, weak_cameras_json, T_weak, scale=scale)
    col_y, seen_y = colour_points_from_pose(pts, nrm, weak_cameras_json, T_yaw, scale=scale)
    cur = detail_correlation(pts, nrm, col_c, seen_c, col_r, seen_r, axis)
    yaw = detail_correlation(pts, nrm, col_y, seen_y, col_r, seen_r, axis)
    apply = bool(yaw["detail_corr"] >= cur["detail_corr"] + min_gain and yaw["detail_corr"] >= min_detail)
    if logger:
        logger.info(
            "Photo yaw check: detail corr current=%.3f vs 180deg=%.3f (raw %.3f vs %.3f, %d pts) -> %s",
            cur["detail_corr"],
            yaw["detail_corr"],
            cur["raw_corr"],
            yaw["raw_corr"],
            yaw["n_points"],
            "ROTATE 180" if apply else "keep",
        )
    return {"current": cur, "yaw180": yaw, "apply": apply, "T_yaw": T_yaw}
