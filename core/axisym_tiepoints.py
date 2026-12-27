"""Azimuth of round, woven or carved objects (baskets, trays) from the relief seen by the tie points.

Turned a few degrees about its axis, a round basket still matches every silhouette, and ICP stays
stuck: each strand rests in the groove next to its own (181m-32: 8.7 deg off, the texture painted a
hand's width beside the scanned rim ties, yet median IoU was 0.97). The tie points do carry the
relief, so the true angle shows as the smallest point-to-plane distance - in a basin narrower than
one strand, which ICP from a single start cannot reach.

Method: start a short ICP from many angles around the current one, refine the best few with a tight
kernel, and accept only when the distance drops clearly below what the same ICP reaches from 0 deg.
Tie points are split: one half drives the ICP, the other half scores it.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from core.axisym_refine import _rot_about, analyze_axisymmetry


def _plane_icp(q, tree, V, N, A, centre, iterations, keep, floor_mm, kernel_mm):
    """Point-to-plane similarity ICP (Cauchy weights) on the closest `keep` share of the points."""
    for _ in range(iterations):
        x = q @ A[:3, :3].T + A[:3, 3]
        d, i = tree.query(x, workers=-1)
        g = d <= max(float(np.quantile(d, keep)), floor_mm)
        x, n = x[g], N[i[g]]
        r = ((V[i[g]] - x) * n).sum(1)
        J = np.hstack([np.cross(x - centre, n), n, ((x - centre) * n).sum(1)[:, None]])
        w = 1.0 / (1.0 + (r / kernel_mm) ** 2)
        s = np.linalg.solve(J.T @ (J * w[:, None]) + 1e-6 * np.eye(7), J.T @ (r * w))
        D = np.eye(4)
        D[:3, :3] = Rotation.from_rotvec(s[:3]).as_matrix() * (1.0 + s[6])
        D[:3, 3] = centre + s[3:6] - D[:3, :3] @ centre
        A = D @ A
        if float(np.abs(s[:3]).max()) < 1e-6 and float(np.abs(s[3:6]).max()) < 1e-4:
            break
    return A


def refine_azimuth_by_tie_points(
    stl_pts: np.ndarray,
    stl_normals: np.ndarray,
    tie_pts: np.ndarray,
    T_ms_to_stl: np.ndarray,
    window_deg: float = 15.0,
    step_deg: float = 0.75,
    min_sym_fraction: float = 0.7,
    min_drop: float = 0.15,
    min_drop_diag: float = 3e-5,
    n_points: int = 25000,
    logger: logging.Logger | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return (T, info); T changes only when the held-out distance drops by at least the share
    `min_drop` and by `min_drop_diag` of the object diagonal (not just noise getting smaller)."""
    T = np.asarray(T_ms_to_stl, dtype=np.float64)
    V, N = np.asarray(stl_pts, dtype=np.float64), np.asarray(stl_normals, dtype=np.float64)
    rng = np.random.default_rng(0)
    sym = analyze_axisymmetry(V[rng.choice(len(V), min(50000, len(V)), replace=False)])
    info: dict[str, Any] = {"applied": False, "sym_fraction": round(sym["sym_fraction"], 4)}
    if sym["sym_fraction"] < min_sym_fraction:
        info["reason"] = "not near-axisymmetric"
        return T, info
    axis, centre = sym["axis"], sym["center"]
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    tree = cKDTree(V)
    p = np.asarray(tie_pts, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]
    p = p[tree.query(p, workers=-1)[0] < 0.02 * diag]  # turntable, stray points
    if len(p) < 2000:
        info["reason"] = "too few tie points on the object"
        return T, info
    p = p[rng.permutation(len(p))]
    half = min(n_points, len(p) // 2)
    fit, held = p[:half], p[half : 2 * half]

    def residual(A: np.ndarray) -> float:
        x = held @ A[:3, :3].T + A[:3, 3]
        _d, i = tree.query(x, workers=-1)
        return float(np.median(np.abs(((x - V[i]) * N[i]).sum(1))))

    unit = max(residual(np.eye(4)), 1e-6)  # current error: sets the kernels, so mm or m both work

    def coarse(a: float) -> np.ndarray:
        return _plane_icp(fit, tree, V, N, _rot_about(axis, centre, a), centre, 8, 0.7, 0.5 * unit, 0.7 * unit)

    def fine(A: np.ndarray) -> np.ndarray:
        return _plane_icp(fit, tree, V, N, A, centre, 40, 0.6, 0.35 * unit, 0.35 * unit)

    n = int(round(window_deg / step_deg))
    angles = np.arange(-n, n + 1) * step_deg
    runs = [(residual(A), float(a), A) for a, A in ((a, coarse(float(a))) for a in angles)]
    stay = fine(next(A for _r, a, A in runs if a == 0.0))
    r_stay = residual(stay)
    a0 = min(runs, key=lambda t: t[0])[1]
    tries = [fine(coarse(a0 + k * step_deg / 3.0)) for k in range(-2, 3)]

    def motion(A: np.ndarray) -> tuple[float, float]:
        k = float(np.cbrt(np.linalg.det(A[:3, :3])))
        return float(np.degrees(Rotation.from_matrix(A[:3, :3] / k).as_rotvec() @ axis)), k

    # A smooth cone lets ICP shrink or spin freely: such a result says nothing about the angle
    tries = [A for A in tries if abs(motion(A)[0]) <= window_deg and abs(motion(A)[1] - 1.0) <= 0.01]
    if not tries:
        info["reason"] = "no stable angle (smooth surface)"
        return T, info
    r_best, best = min(((residual(A), A) for A in tries), key=lambda t: t[0])
    angle, scale = motion(best)
    drop = 1.0 - r_best / max(r_stay, 1e-9)
    info.update(
        angle_deg=round(angle, 3), scale=round(scale, 5), residual_before=round(unit, 4), residual_stay=round(r_stay, 4),
        residual_after=round(r_best, 4), drop=round(drop, 3), tie_points=int(2 * half),
    )
    if abs(a0) >= window_deg - 1e-6:
        info["reason"] = "best angle on the edge of the window"
    elif drop < min_drop or r_stay - r_best < min_drop_diag * diag:
        info["reason"] = "no significant gain"
    else:
        info["applied"] = True
        T = best @ T
    if logger:
        logger.info(
            "Tie-point azimuth: %+.2f deg, relief distance %.3f -> %.3f (from 0 deg: %.3f) -> %s",
            angle, unit, r_best, r_stay, "APPLIED" if info["applied"] else f"kept ({info.get('reason')})",
        )
    return T, info
