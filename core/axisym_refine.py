"""Azimuth refinement for near-axisymmetric artifacts (cans, vases, lamps, cups).

A body of revolution looks the same in every silhouette and every point-to-surface ICP when it
is rotated about its own axis, so tie-point ICP can settle several degrees (6829KL988 lamp:
14.5 deg) away from the truth. Silhouette IoU stays high, but the texture is projected rotated on
the STL: holes and slots are painted beside the real ones, hooks receive body colour.

The few NON-axisymmetric parts (hooks, clips, handles, spouts, slots) fix the azimuth. They are
found geometrically: bin STL samples by (height along the axis, radius); for a body of revolution
every occupied (h, r) cell is filled at all azimuths, so points in cells covered only over a few
azimuth sectors are asymmetric features. The registration is then rotated about the axis so that
those features project inside the photo masks of the aligned cameras.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation

from core.silhouette_qa import (
    audit_all_cameras_iou,
    decompose_rigid_camera_in_stl,
    load_binary_mask,
    project_points_metashape,
    select_spread_cameras,
)


def _fit_revolution_axis(
    pts: np.ndarray, axis0: np.ndarray, center0: np.ndarray, h_bin: float, n_sub: int = 30000
) -> tuple[np.ndarray, np.ndarray]:
    """Axis of revolution: robust circle centre of each height slice, then a line through them.

    Each slice (thickness ~2 h_bin) is projected on the plane normal to the current axis and a
    circle is fitted (algebraic fit, points beyond 3 MAD of the residual dropped, refit); the
    axis is the principal line through the slice centres (outlier centres trimmed). Two passes.
    Asymmetric parts (hooks) are outliers of their slices, so they do not tilt the axis.
    """
    rng = np.random.default_rng(0)
    P = pts[rng.choice(len(pts), min(n_sub * 2, len(pts)), replace=False)]
    axis, center = axis0 / np.linalg.norm(axis0), center0.copy()
    for _ in range(3):
        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u1 = np.cross(axis, ref)
        u1 /= np.linalg.norm(u1)
        u2 = np.cross(axis, u1)
        q = P - center
        h = q @ axis
        x, y = q @ u1, q @ u2
        thick = 2.0 * h_bin
        cents, weights = [], []
        for h0 in np.arange(h.min(), h.max(), thick):
            s = (h >= h0) & (h < h0 + thick)
            if s.sum() < 60:
                continue
            xs, ys = x[s], y[s]
            keep = np.ones(len(xs), dtype=bool)
            cx = cy = rr = None
            for _it in range(3):
                A = np.column_stack([xs[keep], ys[keep], np.ones(int(keep.sum()))])
                b = xs[keep] ** 2 + ys[keep] ** 2
                sol, *_ = np.linalg.lstsq(A, b, rcond=None)
                cx, cy = sol[0] / 2.0, sol[1] / 2.0
                rr = float(np.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-12)))
                res = np.abs(np.hypot(xs - cx, ys - cy) - rr)
                mad = float(np.median(res[keep])) + 1e-6
                keep = res < 3.0 * 1.4826 * mad + 0.05 * h_bin
                if keep.sum() < 30:
                    break
            if cx is None or keep.sum() < 30:
                continue
            # Caps / floors (a filled disc) are not a ring: their centre fit is meaningless
            if keep.mean() < 0.6 or float(np.median(res[keep])) > 0.03 * max(rr, 1e-6):
                continue
            # A slice whose points cover the full circle constrains its centre well
            ang = np.arctan2(ys[keep] - cy, xs[keep] - cx)
            if np.unique(((ang + np.pi) / (2 * np.pi) * 12).astype(int)).size < 9:
                continue
            cents.append(center + (h0 + thick / 2.0) * axis + cx * u1 + cy * u2)
            weights.append(1.0)  # equal weight per slice: dense slices must not dominate
        if len(cents) < 4:
            break
        C = np.asarray(cents)
        w = np.asarray(weights)
        for _it in range(2):
            m = (C * w[:, None]).sum(0) / w.sum()
            _ev, _evec = np.linalg.eigh(((C - m) * w[:, None]).T @ (C - m))
            d = _evec[:, -1]
            off = np.linalg.norm((C - m) - np.outer((C - m) @ d, d), axis=1)
            thr = 3.0 * 1.4826 * float(np.median(off)) + 1e-3
            w = np.where(off <= thr, w, 0.0)
        axis = d * (1.0 if float(d @ axis) >= 0 else -1.0)
        center = m
    return axis, center


def analyze_axisymmetry(
    stl_pts: np.ndarray,
    h_bin_mm: float | None = None,
    r_bin_mm: float | None = None,
    n_sectors: int = 36,
    min_sector_cover: float = 0.35,
) -> dict[str, Any]:
    """Symmetry axis, fraction of points on a body of revolution, and the asymmetric-point mask."""
    pts = np.asarray(stl_pts, dtype=np.float64)
    center0 = pts.mean(axis=0)
    ev, evec = np.linalg.eigh(np.cov((pts - center0).T))  # ascending
    diag = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    # Bins ~1% of the diagonal tolerate scan noise, dents and slight ovality of real objects
    hb = h_bin_mm or max(0.5, diag / 100.0)
    rb = r_bin_mm or max(0.5, diag / 100.0)

    def sym_mask(axis: np.ndarray, center: np.ndarray) -> np.ndarray:
        q = pts - center
        h = q @ axis
        radial = q - np.outer(h, axis)
        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(axis, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        r = np.linalg.norm(radial, axis=1)
        ang = np.arctan2(radial @ e2, radial @ e1)
        sec = ((ang + np.pi) / (2 * np.pi) * n_sectors).astype(np.int64) % n_sectors
        hi = np.floor((h - h.min()) / hb).astype(np.int64)
        ri = np.floor(r / rb).astype(np.int64)
        cell = hi * (int(ri.max()) + 1) + ri
        uniq, inv = np.unique(cell, return_inverse=True)
        cover = np.zeros((len(uniq), n_sectors), dtype=bool)
        cover[inv, sec] = True
        # Small rings (near the axis on caps) hold few samples: compare with what they could cover
        counts = np.bincount(inv, minlength=len(uniq))
        possible = np.minimum(counts, n_sectors).astype(np.float64)
        frac = (cover.sum(axis=1) / np.maximum(possible, 1.0))[inv]
        return frac >= min_sector_cover

    best: dict[str, Any] | None = None
    for i in range(3):
        # Asymmetric parts bias the centroid / principal axis off the axis of revolution: fit the
        # axis robustly (radius spread per height slice, median-based), then classify.
        axis, center = _fit_revolution_axis(pts, evec[:, i].copy(), center0.copy(), hb)
        sym = sym_mask(axis, center)
        res = {
            "axis": axis,
            "center": center,
            "sym_fraction": float(sym.mean()),
            "asym_mask": ~sym,
            "axis_index": i,
        }
        if best is None or res["sym_fraction"] > best["sym_fraction"]:
            best = res
    assert best is not None
    return best


def _rot_about(axis: np.ndarray, center: np.ndarray, deg: float) -> np.ndarray:
    D = np.eye(4)
    D[:3, :3] = Rotation.from_rotvec(axis * np.radians(deg)).as_matrix()
    D[:3, 3] = center - D[:3, :3] @ center
    return D


def _load_views(cameras_json_path: Path, max_views: int, render_scale: float, dilate_px: int, allowed=None):
    data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    sensors = data.get("sensors", {})
    if allowed is not None:
        data = dict(data)
        data["cameras"] = [c for c in data.get("cameras", []) if c.get("label") in allowed]
    cams = select_spread_cameras(data, max_views=max_views)
    views = []
    for c in cams:
        s = sensors.get(str(c["sensor_key"]))
        if s is None:
            continue
        w = max(64, int(round(s["width"] * render_scale)))
        h = max(64, int(round(s["height"] * render_scale)))
        mk = load_binary_mask(Path(c["mask_path"]), w, h)
        if dilate_px > 0:
            mk = binary_dilation(mk, iterations=dilate_px)
        views.append((c["label"], np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4), s, w, h, mk))
    return views


def _precision(asym_pts, views, T) -> float:
    vals = []
    for _lbl, M, s, w, h, mk in views:
        R_c, c = decompose_rigid_camera_in_stl(M, T)
        u, v, _front = project_points_metashape(asym_pts, R_c, c, s, scale=w / float(s["width"]))
        if len(u) == 0:
            continue
        ui = np.rint(u).astype(np.int64)
        vi = np.rint(v).astype(np.int64)
        ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        if ok.sum() < 20:
            continue
        vals.append(float(mk[vi[ok], ui[ok]].mean()))
    return float(np.mean(vals)) if vals else 0.0


def refine_azimuth_by_asymmetric_parts(
    stl_pts: np.ndarray,
    cameras_json_path: Path,
    T_ms_to_stl: np.ndarray,
    min_sym_fraction: float = 0.80,
    min_asym_fraction: float = 0.003,
    max_views: int = 40,
    min_camera_iou: float | None = 0.76,
    render_scale: float = 0.3,
    dilate_px: int = 3,
    coarse_step_deg: float = 2.0,
    fine_step_deg: float = 0.25,
    min_gain: float = 0.05,
    min_gain_floor: float = 0.01,
    min_mismatch_cut: float = 0.5,
    min_peak_margin: float = 0.015,
    max_asym_points: int = 20000,
    logger: logging.Logger | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rotate the MS->STL similarity about the STL symmetry axis to fit the asymmetric parts.

    Returns (T, info); T is unchanged unless the asymmetric-part mask precision improves by at
    least `min_gain`. Skipped (info["applied"] False, with a reason) for bodies that are not
    near-axisymmetric or have no asymmetric parts.
    """
    T = np.asarray(T_ms_to_stl, dtype=np.float64)
    info: dict[str, Any] = {"applied": False}
    sym = analyze_axisymmetry(stl_pts)
    asym_frac = float(sym["asym_mask"].mean())
    info.update({"sym_fraction": round(sym["sym_fraction"], 4), "asym_fraction": round(asym_frac, 4)})
    if sym["sym_fraction"] < min_sym_fraction:
        info["reason"] = "not near-axisymmetric"
        return T, info
    if asym_frac < min_asym_fraction:
        info["reason"] = "no asymmetric parts to lock the azimuth"
        return T, info
    asym_pts = np.asarray(stl_pts)[sym["asym_mask"]]
    if len(asym_pts) > max_asym_points:
        sel = np.random.default_rng(0).choice(len(asym_pts), max_asym_points, replace=False)
        asym_pts = asym_pts[sel]
    # Only cameras whose silhouette already agrees: badly placed cameras (another sub-pose that
    # the joint alignment put in the wrong spot) would vote for random azimuths.
    allowed = None
    if min_camera_iou is not None:
        aud = audit_all_cameras_iou(np.asarray(stl_pts)[::4], Path(cameras_json_path), T,
                                    min_camera_iou=min_camera_iou, render_scale=0.12)
        allowed = {k for k, v in aud.get("per_camera_iou", {}).items() if v >= min_camera_iou}
        info["cameras_used"] = len(allowed)
    views = _load_views(Path(cameras_json_path), max_views, render_scale, dilate_px, allowed)
    if len(views) < 3:
        info["reason"] = "too few cameras with masks"
        return T, info
    axis, center = sym["axis"], sym["center"]

    def score(deg: float) -> float:
        return _precision(asym_pts, views, _rot_about(axis, center, deg) @ T)

    base = score(0.0)
    coarse = [(a, score(a)) for a in np.arange(-180.0, 180.0, coarse_step_deg)]
    a0 = max(coarse, key=lambda t: t[1])[0]
    span = 3.0 * coarse_step_deg
    fine = [(a, score(a)) for a in np.arange(a0 - span, a0 + span + 1e-9, fine_step_deg)]
    best_s = max(s for _a, s in fine)
    # Dilated masks give a flat top: take the middle of the contiguous plateau around the peak
    i_best = int(np.argmax([s for _a, s in fine]))
    lo = hi = i_best
    tol = 0.002
    while lo > 0 and fine[lo - 1][1] >= best_s - tol:
        lo -= 1
    while hi < len(fine) - 1 and fine[hi + 1][1] >= best_s - tol:
        hi += 1
    best_a = 0.5 * (fine[lo][0] + fine[hi][0])
    best_s = score(best_a)
    best_a = float((best_a + 180.0) % 360.0 - 180.0)
    # Second-best separated peak (symmetric hook sets give several near-equal peaks)
    far = [s for a, s in coarse if min(abs(a - best_a), 360 - abs(a - best_a)) > 20.0]
    info.update(
        {
            "views": len(views),
            "asym_points": int(len(asym_pts)),
            "precision_before": round(base, 4),
            "precision_after": round(best_s, 4),
            "best_angle_deg": round(best_a, 3),
            "runner_up_precision": round(max(far), 4) if far else None,
        }
    )
    runner = max(far) if far else 0.0
    # Significant = absolute gain, or (when the base is already high) the mismatch at least halved:
    # 6855KL1014 (4 near-identical fins) went 0.959 -> 0.990 at -90 deg = 75% less mismatch, a
    # real 90 deg error that the absolute 0.05 rule left in place.
    mismatch_cut = 1.0 - (1.0 - best_s) / max(1e-6, 1.0 - base)
    significant = (best_s - base >= min_gain) or (best_s - base >= min_gain_floor and mismatch_cut >= min_mismatch_cut)
    info["mismatch_reduction"] = round(mismatch_cut, 3)
    if not significant or abs(best_a) <= 1e-6:
        info["reason"] = "no significant gain"
    elif best_s - runner < min_peak_margin:
        # e.g. three identical hooks at 120 deg and no other cue: do not guess between peaks
        info["reason"] = "ambiguous peaks"
    else:
        T = _rot_about(axis, center, best_a) @ T
        info["applied"] = True
    if logger:
        logger.info(
            "Axisymmetric azimuth refine: sym=%.3f asym=%.4f | asym-part mask precision %.3f -> %.3f at %+.2f deg "
            "(runner-up %.3f) -> %s",
            sym["sym_fraction"], asym_frac, base, best_s, best_a,
            info["runner_up_precision"] if info["runner_up_precision"] is not None else float("nan"),
            "APPLIED" if info["applied"] else f"kept ({info.get('reason')})",
        )
    return T, info
