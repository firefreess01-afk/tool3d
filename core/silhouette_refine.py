"""Sub-pixel silhouette-edge refinement of a pose's MS->STL similarity (P1a).

Tie-point ICP leaves ~0.3-2 mm of error on real artifacts (sparse, noisy points), which shows
up as ghosting / misaligned seams once several flips are textured together. Every aligned
camera with a mask constrains the pose through its occluding contour, so we run a
silhouette ICP:

  repeat:
    for each camera: 3D STL contour points under the current T (ray bisection, sub-pixel)
    solve 7-DOF (or 6) similarity F about the object centre minimising the Huber loss of the
      signed distance of projected F(p) to the mask boundary (all cameras jointly)
    T <- F^-1 T ; drop cameras whose residual stays far above the others (drifted / bad mask)
  accept only if the median edge error (M1) improves.

Projection invariance used: projecting STL point p with the camera expressed under
T' = F^-1 T equals projecting F(p) with the camera under T.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from core.multipose_consistency import (
    CameraView,
    camera_edge_residuals,
    edge_error_report,
    mask_sd,
    spread_subset,
)
from core.raycast_camera import MeshRaycaster, sample_grid_bilinear
from core.silhouette_qa import project_points_metashape


def _rotvec_to_R(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-15:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def similarity_about(theta: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """theta = (rotvec[3] rad, t[3] mm, log_scale) -> 4x4  p -> s R (p - centre) + centre + t."""
    R = _rotvec_to_R(theta[:3])
    s = math.exp(float(theta[6])) if len(theta) > 6 else 1.0
    F = np.eye(4)
    F[:3, :3] = s * R
    F[:3, 3] = centre - s * R @ centre + theta[3:6]
    return F


def refine_pose_by_silhouette(
    rc: MeshRaycaster,
    views: list[CameraView],
    T_init: np.ndarray,
    centre: np.ndarray,
    radius_mm: float,
    contour_scale: float = 0.5,
    mask_scale: float = 1.0,
    max_views: int = 40,
    points_per_camera: int = 600,
    outer_iters: int = 6,
    refine_scale: bool = True,
    huber_px: float = 1.0,
    reject_factor: float = 3.0,
    reject_min_px: float = 2.5,
    min_gain_px: float = 0.05,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Return {"T": refined (or T_init if not better), "applied", "before", "after", ...}."""
    from scipy.optimize import least_squares

    T0 = np.asarray(T_init, dtype=np.float64)
    use = [v for v in spread_subset(views, max_views) if v.mask_path is not None and v.mask_path.is_file()]
    if len(use) < 4:
        return {"T": T0, "applied": False, "reason": f"only {len(use)} cameras with masks"}

    before = edge_error_report(rc, use, T0, contour_scale, mask_scale)
    T = T0.copy()
    active = {v.label for v in use}
    rejected: dict[str, float] = {}
    n_par = 7 if refine_scale else 6
    x_scale = np.array([1.0 / radius_mm] * 3 + [1.0] * 3 + ([1.0 / radius_mm] if refine_scale else []))
    history = []
    rng = np.random.default_rng(0)

    for it in range(outer_iters):
        cams = []
        for v in use:
            if v.label not in active:
                continue
            _, pts = camera_edge_residuals(rc, v, T, contour_scale, mask_scale, max_points=points_per_camera * 3)
            if len(pts) < 20:
                continue
            if len(pts) > points_per_camera:
                pts = pts[rng.choice(len(pts), size=points_per_camera, replace=False)]
            R_c, c = v.in_stl(T)
            cams.append((v, pts, R_c, c, mask_sd(v.mask_path, v.sensor, mask_scale)))
        if len(cams) < 4:
            break

        def residuals(theta: np.ndarray) -> np.ndarray:
            th = theta if n_par == 7 else np.append(theta, 0.0)
            F = similarity_about(th, centre)
            out = []
            for v, pts, R_c, c, sd in cams:
                q = pts @ F[:3, :3].T + F[:3, 3]
                u, vv, front = project_points_metashape(q, R_c, c, v.sensor)
                r = np.full(len(q), 0.0)
                r[front] = sample_grid_bilinear(sd, u * mask_scale, vv * mask_scale) / mask_scale
                out.append(r)
            return np.concatenate(out)

        sol = least_squares(residuals, np.zeros(n_par), loss="huber", f_scale=huber_px, x_scale=x_scale, method="trf", max_nfev=60)
        th = sol.x if n_par == 7 else np.append(sol.x, 0.0)
        F = similarity_about(th, centre)
        T = np.linalg.inv(F) @ T
        res = sol.fun
        # Per-camera residual after this step (for rejection of drifted cameras / bad masks).
        per_cam = {}
        k = 0
        for v, pts, *_ in cams:
            per_cam[v.label] = float(np.median(np.abs(res[k : k + len(pts)])))
            k += len(pts)
        med_all = float(np.median(list(per_cam.values())))
        thr = max(reject_min_px, reject_factor * med_all)
        for lbl, val in per_cam.items():
            if val > thr and len(active) > 6:
                active.discard(lbl)
                rejected[lbl] = val
        step_mm = float(np.linalg.norm(th[:3]) * radius_mm + np.linalg.norm(th[3:6]) + abs(th[6]) * radius_mm)
        history.append({"iter": it, "step_mm": step_mm, "median_px": med_all, "cameras": len(cams), "rejected": len(rejected)})
        if logger:
            logger.info("silhouette refine it%d: step %.3f mm, median %.3f px, %d cams, %d rejected", it, step_mm, med_all, len(cams), len(rejected))
        if step_mm < 0.002 * max(1.0, radius_mm / 50.0) and it >= 1:
            break

    kept = [v for v in use if v.label in active]
    after = edge_error_report(rc, kept, T, contour_scale, mask_scale)
    before_kept = edge_error_report(rc, kept, T0, contour_scale, mask_scale)
    gain = (before_kept.get("median_px") or 0) - (after.get("median_px") or 0)
    applied = bool(after.get("cameras")) and gain >= min_gain_px
    return {
        "T": T if applied else T0,
        "T_refined": T,
        "applied": applied,
        "gain_px": float(gain),
        "before": {k: before[k] for k in ("cameras", "median_px", "p90_px", "bias_px") if k in before},
        "before_kept": {k: before_kept[k] for k in ("cameras", "median_px", "p90_px") if k in before_kept},
        "after": {k: after[k] for k in ("cameras", "median_px", "p90_px", "bias_px") if k in after},
        "rejected_cameras": rejected,
        "history": history,
    }
