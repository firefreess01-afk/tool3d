"""Lock the rotation about the symmetry axis between flips by photo detail (P1b for bodies of revolution).

A pot, plate or vase without handles is invisible to ICP and silhouettes when rotated about its
own axis, so each flip lands at an arbitrary azimuth (virtual bench: 10-156 deg). Every flip then
paints the texture rotated by a different angle -> ghosted / misaligned pattern at the seams.
The absolute azimuth does not matter for a body of revolution; the flips must agree.

Method: colour STL samples once per pose (z-buffered, frontal-weighted), keep local luminance
detail (minus neighbourhood mean, so lighting cancels), then for every other pose scan the angle
theta about the axis: pose-k colour at R(theta) p is looked up by nearest neighbour (the rotated
point is still on the surface). Best theta -> T_k <- R(-theta) T_k. Coarse 2 deg, then 0.2 deg.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from core.axisym_refine import _rot_about, analyze_axisymmetry


def local_detail(pts: np.ndarray, lum: np.ndarray, seen: np.ndarray, k: int = 20) -> np.ndarray:
    out = np.zeros(len(pts))
    idx = np.where(seen)[0]
    if len(idx) <= k:
        return out
    tree = cKDTree(pts[idx])
    _, nn = tree.query(pts[idx], k=k, workers=-1)
    vals = lum[idx]
    out[idx] = vals - vals[nn].mean(axis=1)
    return out


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 200:
        return -1.0
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt((a @ a) * (b @ b)))
    return float(a @ b / d) if d > 1e-12 else -1.0


def azimuth_scan(
    pts: np.ndarray,
    det_ref: np.ndarray,
    ok_ref: np.ndarray,
    det_k: np.ndarray,
    ok_k: np.ndarray,
    axis: np.ndarray,
    centre: np.ndarray,
    max_nn_mm: float,
    coarse_deg: float = 2.0,
    fine_deg: float = 0.2,
    window_deg: float = 360.0,
) -> dict[str, Any]:
    tree = cKDTree(pts)
    src = np.where(ok_ref)[0]

    def score(theta: float) -> float:
        D = _rot_about(axis, centre, theta)
        q = pts[src] @ D[:3, :3].T + D[:3, 3]
        dist, nn = tree.query(q, workers=-1)
        good = (dist < max_nn_mm) & ok_k[nn]
        return _corr(det_ref[src[good]], det_k[nn[good]])

    coarse = np.arange(0.0, 360.0, coarse_deg) if window_deg >= 360.0 else np.arange(-window_deg, window_deg + 1e-9, coarse_deg)
    sc = np.array([score(t) for t in coarse])
    t0 = float(coarse[int(np.argmax(sc))])
    fine = np.arange(t0 - coarse_deg, t0 + coarse_deg + 1e-9, fine_deg)
    sf = np.array([score(t) for t in fine])
    best = float(fine[int(np.argmax(sf))])
    # second-best peak at least 15 deg away (ambiguity of repeating patterns)
    far = np.abs(((coarse - t0 + 180.0) % 360.0) - 180.0) > 15.0
    return {
        "theta_deg": ((best + 180.0) % 360.0) - 180.0,
        "corr_best": float(sf.max()),
        "corr_zero": float(score(0.0)),
        "corr_second_peak": float(sc[far].max()) if far.any() else -1.0,
    }


def lock_axial_rotation(
    rc: Any,
    vertices: np.ndarray,
    faces: np.ndarray,
    poses: list[tuple[str, list, np.ndarray]],
    n_points: int = 80000,
    img_scale: float = 0.5,
    min_sym_fraction: float = 0.8,
    min_gain: float = 0.10,
    min_corr: float = 0.1,
    min_peak_margin: float = 0.05,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """``poses`` = [(pose_id, views, T_ms_to_stl)], first = reference. Returns corrected T per pose."""
    from core.multipose_consistency import pose_colours, sample_surface

    pts, nrm = sample_surface(vertices, faces, n_points)
    ana = analyze_axisymmetry(pts)
    out: dict[str, Any] = {"sym_fraction": ana["sym_fraction"], "T": {pid: T for pid, _, T in poses}, "poses": {}}
    if ana["sym_fraction"] < min_sym_fraction or len(poses) < 2:
        out["applied"] = False
        out["reason"] = f"not a body of revolution (sym {ana['sym_fraction']:.2f})" if len(poses) >= 2 else "single pose"
        return out
    axis, centre = np.asarray(ana["axis"]), np.asarray(ana["center"])
    diag = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    spacing = float(np.sqrt(np.pi * (0.5 * diag) ** 2 * 2.0 / n_points))
    dets, oks = {}, {}
    for pid, views, T in poses:
        c = pose_colours(rc, pts, nrm, views, T, img_scale=img_scale, min_cos=0.4, vis_tol=0.004 * diag)
        lum = c["rgb"].mean(axis=1)
        dets[pid] = local_detail(pts, lum, c["seen"])
        oks[pid] = c["seen"] & (c["best_cos"] > 0.5)
    ref = poses[0][0]
    applied_any = False
    for pid, _, T in poses[1:]:
        r = azimuth_scan(pts, dets[ref], oks[ref], dets[pid], oks[pid], axis, centre, max_nn_mm=2.5 * spacing)
        ok = (
            r["corr_best"] >= min_corr
            and r["corr_best"] - r["corr_zero"] >= min_gain
            and r["corr_best"] - r["corr_second_peak"] >= min_peak_margin
        )
        r["applied"] = bool(ok)
        if ok:
            # pose-k colour at R(theta) p matches the reference at p -> T_k <- R(-theta) T_k
            T_new = _rot_about(axis, centre, -r["theta_deg"]) @ T
            # Pass 2: re-colour under the new pose, fine scan +-5 deg (the coarse scan works on
            # colours painted with the wrong pose, so its peak is blunt for large angles).
            views_k = next(v for q, v, _ in poses if q == pid)
            c2 = pose_colours(rc, pts, nrm, views_k, T_new, img_scale=img_scale, min_cos=0.4, vis_tol=0.004 * diag)
            d2 = local_detail(pts, c2["rgb"].mean(axis=1), c2["seen"])
            ok2 = c2["seen"] & (c2["best_cos"] > 0.5)
            r2 = azimuth_scan(pts, dets[ref], oks[ref], d2, ok2, axis, centre, max_nn_mm=2.5 * spacing,
                              coarse_deg=0.5, fine_deg=0.1, window_deg=5.0)
            if r2["corr_best"] > r2["corr_zero"]:
                T_new = _rot_about(axis, centre, -r2["theta_deg"]) @ T_new
            r["pass2"] = r2
            out["T"][pid] = T_new
            applied_any = True
        out["poses"][pid] = r
        if logger:
            logger.info(
                "Axial photo lock %s vs %s: theta %.1f deg, corr %.3f (at 0: %.3f, 2nd peak %.3f) -> %s",
                pid, ref, r["theta_deg"], r["corr_best"], r["corr_zero"], r["corr_second_peak"], "ROTATE" if ok else "keep",
            )
    out["applied"] = applied_any
    out["axis"] = axis.tolist()
    out["centre"] = centre.tolist()
    return out
