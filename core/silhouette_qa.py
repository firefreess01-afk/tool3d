"""Fast 2D Silhouette IoU projection & camera alignment verification using exact Metashape calibration.

Projects sampled STL surface points through Metashape's exact Brown-Conrady lens
model (f, cx, cy, b1, b2, k1..k4, p1, p2) onto camera masks to:
  1. Break 180-degree / rotational symmetry ambiguities on symmetric objects in seconds.
  2. Audit every aligned camera after ICP and flag drifted/bad cameras (IoU < threshold)
     before Metashape BuildTexture.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage


def decompose_rigid_camera_in_stl(
    M_c2w_ms: np.ndarray, T_ms_to_stl: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Transform a Metashape rigid camera pose into STL mm space.

    Given `p_stl = s * R * p_ms + t`, a camera pose `[R_c | c_ms]` becomes:
      - `R_c_stl = R @ R_c` (strictly orthonormal, det = +1)
      - `c_stl   = s * (R @ c_ms) + t` (camera center in STL mm coordinates)
    """
    A = T_ms_to_stl[:3, :3]
    t = T_ms_to_stl[:3, 3]
    U, S, Vt = np.linalg.svd(A)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    s = float(np.mean(S))

    R_c = M_c2w_ms[:3, :3]
    c_ms = M_c2w_ms[:3, 3]
    R_c_stl = R @ R_c
    c_stl = s * (R @ c_ms) + t
    return R_c_stl, c_stl


def project_points_metashape(
    pts_stl: np.ndarray,
    R_c_stl: np.ndarray,
    c_stl: np.ndarray,
    sensor: dict[str, Any],
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D STL points into 2D pixel coords using Metashape's exact Brown-Conrady model."""
    # Camera frame: p_cam = R_c^T (P - c)
    p_cam = (pts_stl - c_stl) @ R_c_stl
    z = p_cam[:, 2]
    front = z > 1e-6
    if not np.any(front):
        return np.empty(0), np.empty(0), front

    x = p_cam[front, 0] / z[front]
    y = p_cam[front, 1] / z[front]

    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    r8 = r4 * r4

    k1 = float(sensor.get("k1", 0.0))
    k2 = float(sensor.get("k2", 0.0))
    k3 = float(sensor.get("k3", 0.0))
    k4 = float(sensor.get("k4", 0.0))
    p1 = float(sensor.get("p1", 0.0))
    p2 = float(sensor.get("p2", 0.0))
    b1 = float(sensor.get("b1", 0.0))
    b2 = float(sensor.get("b2", 0.0))
    f = float(sensor["f"])
    cx = float(sensor.get("cx", 0.0))
    cy = float(sensor.get("cy", 0.0))
    w = float(sensor["width"])
    h = float(sensor["height"])

    rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r6 + k4 * r8
    xd = x * rad + p1 * (r2 + 2.0 * x * x) + 2.0 * p2 * x * y
    yd = y * rad + p2 * (r2 + 2.0 * y * y) + 2.0 * p1 * x * y

    u = (0.5 * w + cx + xd * f + xd * b1 + yd * b2) * scale
    v = (0.5 * h + cy + yd * f) * scale
    return u, v, front


def load_binary_mask(mask_path: Path, target_w: int, target_h: int) -> np.ndarray:
    """Load a mask PNG (white=object, black=background) resized to (target_w, target_h)."""
    with Image.open(mask_path) as im:
        gray = im.convert("L").resize((target_w, target_h), Image.Resampling.NEAREST)
        arr = np.asarray(gray)
    return arr > 127


def rasterize_points_silhouette(
    u: np.ndarray, v: np.ndarray, width: int, height: int, dilate_radius: int = 2
) -> np.ndarray:
    """Rasterize projected dense surface points into a filled 2D binary silhouette mask."""
    ui = np.rint(u).astype(np.int32)
    vi = np.rint(v).astype(np.int32)
    valid = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    sil = np.zeros((height, width), dtype=bool)
    if not np.any(valid):
        return sil
    sil[vi[valid], ui[valid]] = True

    if dilate_radius > 0:
        struct = ndimage.generate_binary_structure(2, 2)
        sil = ndimage.binary_dilation(sil, structure=struct, iterations=dilate_radius)
        sil = ndimage.binary_fill_holes(sil)
        sil = ndimage.binary_erosion(sil, structure=struct, iterations=max(1, dilate_radius - 1))
    else:
        sil = ndimage.binary_fill_holes(sil)
    return sil


def compute_mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    inter = int(np.logical_and(pred_mask, gt_mask).sum())
    union = int(np.logical_or(pred_mask, gt_mask).sum())
    return float(inter / union) if union > 0 else 0.0


def select_spread_cameras(cameras_data: dict[str, Any], max_views: int = 10) -> list[dict[str, Any]]:
    """Select up to `max_views` aligned cameras with masks maximally spread across viewing angles."""
    usable = [
        c
        for c in cameras_data.get("cameras", [])
        if c.get("aligned")
        and c.get("enabled")
        and c.get("transform_c2w") is not None
        and c.get("mask_path")
        and Path(c["mask_path"]).exists()
    ]
    if len(usable) <= max_views:
        return usable

    # Viewing direction = 3rd column (+Z) of camera-to-world rotation matrix
    dirs = []
    for c in usable:
        M = np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)
        d = M[:3, 2]
        n = np.linalg.norm(d)
        dirs.append(d / n if n > 1e-12 else np.array([0.0, 0.0, 1.0]))
    dirs_arr = np.asarray(dirs, dtype=np.float64)

    selected_idx = [0]
    min_dists = np.full(len(usable), np.inf, dtype=np.float64)
    for _ in range(max_views - 1):
        last_dir = dirs_arr[selected_idx[-1]]
        dists = 1.0 - np.clip(dirs_arr @ last_dir, -1.0, 1.0)
        min_dists = np.minimum(min_dists, dists)
        min_dists[selected_idx] = -1.0
        next_i = int(np.argmax(min_dists))
        selected_idx.append(next_i)

    return [usable[i] for i in selected_idx]


def preload_camera_masks(
    cameras_subset: list[dict[str, Any]],
    sensors: dict[str, Any],
    render_scale: float = 0.15,
) -> list[dict[str, Any]]:
    """Preload and resize masks once so scoring multiple pose candidates takes milliseconds."""
    cache: list[dict[str, Any]] = []
    for cam in cameras_subset:
        s_key = str(cam["sensor_key"])
        sensor = sensors.get(s_key) or sensors.get(int(cam["sensor_key"]))  # type: ignore[arg-type]
        if sensor is None:
            continue
        w = max(64, int(round(sensor["width"] * render_scale)))
        h = max(64, int(round(sensor["height"] * render_scale)))
        mask = load_binary_mask(Path(cam["mask_path"]), target_w=w, target_h=h)
        cache.append(
            {
                "label": cam["label"],
                "sensor": sensor,
                "M_c2w_ms": np.asarray(cam["transform_c2w"], dtype=np.float64).reshape(4, 4),
                "w": w,
                "h": h,
                "scale": w / float(sensor["width"]),
                "mask": mask,
            }
        )
    return cache


def score_transform_on_cached_masks(
    stl_pts: np.ndarray,
    cached_views: list[dict[str, Any]],
    T_ms_to_stl: np.ndarray,
    dilate_radius: int = 2,
) -> tuple[float, dict[str, float]]:
    """Compute mean Silhouette IoU across preloaded camera masks for candidate T_ms_to_stl."""
    per_cam: dict[str, float] = {}
    if not cached_views:
        return 0.0, per_cam

    for item in cached_views:
        R_c_stl, c_stl = decompose_rigid_camera_in_stl(item["M_c2w_ms"], T_ms_to_stl)
        u, v, _ = project_points_metashape(
            stl_pts, R_c_stl, c_stl, item["sensor"], scale=item["scale"]
        )
        pred = rasterize_points_silhouette(u, v, item["w"], item["h"], dilate_radius=dilate_radius)
        per_cam[item["label"]] = compute_mask_iou(pred, item["mask"])

    mean_iou = float(np.mean(list(per_cam.values()))) if per_cam else 0.0
    return mean_iou, per_cam


def audit_all_cameras_iou(
    stl_pts: np.ndarray,
    cameras_json_path: Path,
    T_ms_to_stl: np.ndarray,
    min_camera_iou: float = 0.82,
    render_scale: float = 0.12,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Audit Silhouette IoU for every aligned camera with a mask to flag drifted cameras."""
    data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    sensors = data.get("sensors", {})
    usable = [
        c
        for c in data.get("cameras", [])
        if c.get("aligned")
        and c.get("enabled")
        and c.get("transform_c2w") is not None
        and c.get("mask_path")
        and Path(c["mask_path"]).exists()
    ]
    if not usable:
        return {
            "audited_cameras": 0,
            "mean_iou": None,
            "median_iou": None,
            "min_iou": None,
            "bad_cameras": [],
            "per_camera_iou": {},
        }

    cached = preload_camera_masks(usable, sensors, render_scale=render_scale)
    mean_iou, per_cam = score_transform_on_cached_masks(
        stl_pts, cached, T_ms_to_stl, dilate_radius=2
    )
    vals = list(per_cam.values())
    bad_cams = sorted([lbl for lbl, iou in per_cam.items() if iou < min_camera_iou])

    result = {
        "audited_cameras": len(per_cam),
        "mean_iou": mean_iou,
        "median_iou": float(np.median(vals)),
        "min_iou": float(np.min(vals)),
        "min_camera_iou_threshold": min_camera_iou,
        "bad_cameras": bad_cams,
        "per_camera_iou": per_cam,
    }
    if logger:
        logger.info(
            "Silhouette audit (%d cameras): mean_iou=%.4f | median_iou=%.4f | min_iou=%.4f | flagged=%d (%s)",
            len(per_cam),
            mean_iou,
            result["median_iou"],
            result["min_iou"],
            len(bad_cams),
            ", ".join(bad_cams[:10]) if bad_cams else "none",
        )
    return result
