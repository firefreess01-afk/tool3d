"""Full-resolution outline (silhouette) refinement for 2-sided thin sheets.

The silhouette search in `ortho_stitch_matcher` works on 512 px masks with 0.5 deg / 2 % steps:
on a 160 mm comb that leaves up to ~0.7 mm at the ends, more than a 1.3 mm tooth, so the second
side's photos land beside the teeth. This refines that 2D similarity (angle, scale, shift) on the
full ortho by minimising the symmetric chamfer distance between the two outlines.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage, optimize


def _boundary_points(mask: np.ndarray, max_pts: int, seed: int) -> np.ndarray:
    m = np.asarray(mask, bool)
    b = m & ~ndimage.binary_erosion(m)
    rc = np.argwhere(b)
    if len(rc) > max_pts:
        rc = rc[np.random.default_rng(seed).choice(len(rc), max_pts, replace=False)]
    return rc[:, ::-1].astype(np.float64)  # (u, v)


def _delta(p: np.ndarray, c: float) -> np.ndarray:
    """Similarity about the image centre: p = (ang_deg, log_scale, du, dv)."""
    th = np.radians(p[0])
    s = float(np.exp(p[1]))
    ca, sa = s * np.cos(th), s * np.sin(th)
    return np.array([[ca, -sa, c + p[2] - (ca * c - sa * c)],
                     [sa, ca, c + p[3] - (sa * c + ca * c)],
                     [0.0, 0.0, 1.0]])


def refine_outline_similarity(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    M_pix: np.ndarray,
    trunc_px: float = 25.0,
    max_pts: int = 20000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Refine `M_pix` (maps `mask_b` pixels (u, v) onto `mask_a`) so the two outlines coincide.

    Returns `(M_pix_refined, info)`; the input is returned unchanged when refinement does not
    lower the chamfer cost or moves implausibly far (> 3 deg, > 4 % scale).
    """
    mask_a = np.asarray(mask_a, bool)
    mask_b = np.asarray(mask_b, bool)
    c = (mask_a.shape[0] - 1) * 0.5
    pa = _boundary_points(mask_a, max_pts, 0)
    pb = _boundary_points(mask_b, max_pts, 1)
    if len(pa) < 50 or len(pb) < 50:
        return M_pix, {"applied": False, "reason": "outline too small"}
    dt_a = ndimage.distance_transform_edt(~(mask_a & ~ndimage.binary_erosion(mask_a)))
    dt_b = ndimage.distance_transform_edt(~(mask_b & ~ndimage.binary_erosion(mask_b)))
    hb = np.c_[pb, np.ones(len(pb))]
    ha = np.c_[pa, np.ones(len(pa))]

    def cost(p: np.ndarray) -> float:
        M = _delta(p, c) @ M_pix
        qa = hb @ M.T  # B outline -> A pixels
        da = ndimage.map_coordinates(dt_a, [qa[:, 1], qa[:, 0]], order=1, mode="constant", cval=trunc_px)
        qb = ha @ np.linalg.inv(M).T  # A outline -> B pixels
        db = ndimage.map_coordinates(dt_b, [qb[:, 1], qb[:, 0]], order=1, mode="constant", cval=trunc_px)
        return float(np.mean(np.minimum(da, trunc_px)) + np.mean(np.minimum(db, trunc_px)))

    p0 = np.zeros(4)
    c0 = cost(p0)
    best = p0
    for step in (1.0, 0.25):  # coarse then fine simplex (deg, log-scale, px, px)
        simplex = np.vstack([best, best + np.diag([0.5 * step, 0.01 * step, 3.0 * step, 3.0 * step])])
        res = optimize.minimize(cost, best, method="Nelder-Mead",
                                options={"initial_simplex": simplex, "xatol": 1e-3, "fatol": 1e-4, "maxiter": 600})
        best = res.x
    c1 = cost(best)
    info = {
        "applied": False,
        "chamfer_px_before": round(c0 / 2.0, 3),
        "chamfer_px_after": round(c1 / 2.0, 3),
        "d_angle_deg": round(float(best[0]), 4),
        "d_scale": round(float(np.exp(best[1])), 5),
        "d_shift_px": [round(float(best[2]), 2), round(float(best[3]), 2)],
    }
    if c1 >= c0 or abs(best[0]) > 3.0 or abs(best[1]) > 0.04:
        info["reason"] = "no gain or implausible move"
        return M_pix, info
    info["applied"] = True
    return _delta(best, c) @ M_pix, info
