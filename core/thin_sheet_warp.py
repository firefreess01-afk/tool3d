"""thin-2sided: in-plane silhouette warp of the STL per photo pose (texture projection only).

A soft sheet (handkerchief) never lies exactly as it did on the scanner, and it changes shape
again when flipped. After the best rigid fit, a few mm of outline still disagree, so STL rim
areas outside the photographed cloth receive table-black or smeared grazing pixels.

This module bends the STL *within the sheet plane* so its outline lands on the photographed
outline seen from the most top-down cameras. The bent copy is used only to project that pose's
photos; the deliverable geometry stays the original STL, sharing the same UVs. Net effect: the
photo's cloth edge is painted onto the STL's edge.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator, RBFInterpolator
from scipy.spatial import cKDTree

from core.silhouette_qa import (
    decompose_rigid_camera_in_stl,
    load_binary_mask,
    project_points_metashape,
)


def _plane_frame(pts: np.ndarray, thin_axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pivot = pts.mean(axis=0)
    n = np.asarray(thin_axis, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return pivot, e1, e2, n


def _largest_component(mask: np.ndarray) -> np.ndarray:
    lab, num = ndimage.label(mask)
    if num <= 1:
        return mask
    sizes = ndimage.sum(mask, lab, index=np.arange(1, num + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def _boundary(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask)


def _stl_outline_uv(uv: np.ndarray, cell_mm: float) -> np.ndarray:
    """Outline (cell centres) of the sheet footprint rasterised in plane coordinates."""
    lo = uv.min(axis=0) - 3 * cell_mm
    ij = np.floor((uv - lo) / cell_mm).astype(np.int64)
    shape = ij.max(axis=0) + 4
    occ = np.zeros((int(shape[0]), int(shape[1])), dtype=bool)
    occ[ij[:, 0], ij[:, 1]] = True
    occ = ndimage.binary_closing(occ, iterations=2)
    occ = _largest_component(ndimage.binary_fill_holes(occ))
    bi = np.argwhere(_boundary(occ))
    return lo + (bi + 0.5) * cell_mm


def _order_by_angle(pts: np.ndarray) -> np.ndarray:
    c = pts.mean(axis=0)
    return np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))


def _top_down_views(cams: dict[str, Any], T: np.ndarray, n: np.ndarray, max_views: int) -> list[dict[str, Any]]:
    scored = []
    for c in cams.get("cameras", []):
        if not (c.get("aligned") and c.get("enabled") and c.get("transform_c2w") and c.get("mask_path")):
            continue
        if not Path(c["mask_path"]).exists():
            continue
        M = np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)
        R_c, c_stl = decompose_rigid_camera_in_stl(M, T)
        cos = abs(float(R_c[:, 2] @ n))
        scored.append((cos, c, R_c, c_stl))
    scored.sort(key=lambda s: -s[0])
    out = []
    for cos, c, R_c, c_stl in scored[:max_views]:
        if cos < 0.94 and out:
            break
        out.append({"cos": cos, "cam": c, "R_c": R_c, "c_stl": c_stl})
    return out


def compute_inplane_silhouette_warp(
    verts_stl: np.ndarray,
    cameras_json_path: Path,
    T_ms_to_stl: np.ndarray,
    thin_axis: np.ndarray,
    max_views: int = 3,
    mask_scale: float = 0.5,
    cell_mm: float = 1.0,
    num_controls: int = 240,
    max_disp_ratio: float = 0.05,
    smoothing: float = 25.0,
    logger: logging.Logger | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Return in-plane displaced vertices (STL mm space) matching the photo outline, or None."""
    verts_stl = np.asarray(verts_stl, dtype=np.float64)
    pivot, e1, e2, n = _plane_frame(verts_stl, thin_axis)
    rel = verts_stl - pivot
    uv = np.stack([rel @ e1, rel @ e2], axis=1)
    hgt = rel @ n
    diag = float(np.linalg.norm(uv.max(axis=0) - uv.min(axis=0)))

    cams = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    sensors = cams.get("sensors", {})
    views = _top_down_views(cams, np.asarray(T_ms_to_stl, dtype=np.float64), n, max_views)
    if not views:
        return None, {"applied": False, "reason": "no_top_down_camera"}

    stl_outline = _stl_outline_uv(uv, cell_mm)
    order = _order_by_angle(stl_outline)
    stl_outline = stl_outline[order]
    step = max(1, len(stl_outline) // num_controls)
    ctrl_src = stl_outline[::step]

    ctrl_b: list[np.ndarray] = []
    ctrl_d: list[np.ndarray] = []
    per_view: list[dict[str, Any]] = []
    max_disp = max_disp_ratio * diag
    lo, hi = uv.min(axis=0) - 0.08 * diag, uv.max(axis=0) + 0.08 * diag
    for v in views:
        cam = v["cam"]
        sensor = sensors.get(str(cam["sensor_key"])) or sensors.get(cam["sensor_key"])
        if sensor is None:
            continue
        w = int(round(sensor["width"] * mask_scale))
        h = int(round(sensor["height"] * mask_scale))
        side = 1.0 if float((v["c_stl"] - pivot) @ n) >= 0 else -1.0
        facing = hgt * side > 0
        h_plane = float(np.median(hgt[facing])) if np.any(facing) else 0.0

        # Forward-project a plane grid, then invert pixel -> plane by interpolation (handles distortion)
        gu = np.arange(lo[0], hi[0], cell_mm * 1.5)
        gv = np.arange(lo[1], hi[1], cell_mm * 1.5)
        GU, GV = np.meshgrid(gu, gv, indexing="ij")
        g_uv = np.stack([GU.ravel(), GV.ravel()], axis=1)
        g3 = pivot + g_uv[:, :1] * e1 + g_uv[:, 1:] * e2 + h_plane * n
        pu, pv, front = project_points_metashape(g3, v["R_c"], v["c_stl"], sensor, scale=mask_scale)
        if len(pu) < 100:
            continue
        inv = LinearNDInterpolator(np.stack([pu, pv], axis=1), g_uv[front])

        mask = _largest_component(load_binary_mask(Path(cam["mask_path"]), w, h))
        mask = ndimage.binary_fill_holes(mask)
        by, bx = np.nonzero(_boundary(mask))
        photo_uv = inv(np.stack([bx.astype(np.float64), by.astype(np.float64)], axis=1))
        photo_uv = photo_uv[np.all(np.isfinite(photo_uv), axis=1)]
        if len(photo_uv) < 50:
            continue

        dist, idx = cKDTree(photo_uv).query(ctrl_src, k=1)
        disp = photo_uv[idx] - ctrl_src
        # Smooth along the outline (circular moving average) to drop pixel noise
        k = 2
        disp_s = np.mean([np.roll(disp, s, axis=0) for s in range(-k, k + 1)], axis=0)
        ok = np.linalg.norm(disp_s, axis=1) <= max_disp
        ctrl_b.append(ctrl_src[ok])
        ctrl_d.append(disp_s[ok])
        per_view.append(
            {
                "camera": cam.get("label"),
                "cos": round(v["cos"], 4),
                "median_gap_mm": round(float(np.median(dist)), 3),
                "p95_gap_mm": round(float(np.percentile(dist, 95)), 3),
                "controls": int(ok.sum()),
            }
        )

    if not ctrl_b or sum(len(b) for b in ctrl_b) < 20:
        return None, {"applied": False, "reason": "no_outline_correspondences", "views": per_view}

    B = np.concatenate(ctrl_b)
    D = np.concatenate(ctrl_d)
    rbf = RBFInterpolator(B, D, kernel="thin_plate_spline", smoothing=smoothing, degree=1)
    disp_v = np.empty_like(uv)
    for s in range(0, len(uv), 200_000):
        disp_v[s : s + 200_000] = rbf(uv[s : s + 200_000])
    mag = np.linalg.norm(disp_v, axis=1)
    if float(mag.max()) > 1.5 * max_disp:
        scale = 1.5 * max_disp / float(mag.max())
        disp_v *= scale
        mag *= scale
    warped = verts_stl + disp_v[:, :1] * e1 + disp_v[:, 1:] * e2
    info = {
        "applied": True,
        "views": per_view,
        "controls": int(len(B)),
        "median_disp_mm": round(float(np.median(mag)), 3),
        "max_disp_mm": round(float(mag.max()), 3),
    }
    return warped, info


def _unbiased_silhouette_iou(
    pts_stl: np.ndarray,
    cameras_json_path: Path,
    T_ms_to_stl: np.ndarray,
    render_scale: float = 0.3,
    max_views: int = 12,
    close_iters: int = 3,
) -> list[float]:
    """Per-camera IoU with a symmetric closing (dilate k, fill, erode k).

    `silhouette_qa.rasterize_points_silhouette` erodes one step less than it dilates, which grows
    the predicted outline by ~1 px; at audit resolution that favours an STL that is slightly too
    small, so it cannot judge an outline that was moved outward to meet the photo.
    """
    from core.silhouette_qa import preload_camera_masks, select_spread_cameras

    cams = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    views = preload_camera_masks(select_spread_cameras(cams, max_views=max_views), cams.get("sensors", {}), render_scale)
    st = ndimage.generate_binary_structure(2, 2)
    out = []
    for it in views:
        R_c, c_stl = decompose_rigid_camera_in_stl(it["M_c2w_ms"], np.asarray(T_ms_to_stl, dtype=np.float64))
        u, v, _ = project_points_metashape(pts_stl, R_c, c_stl, it["sensor"], scale=it["scale"])
        ui, vi = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
        ok = (ui >= 0) & (ui < it["w"]) & (vi >= 0) & (vi < it["h"])
        sil = np.zeros((it["h"], it["w"]), dtype=bool)
        sil[vi[ok], ui[ok]] = True
        sil = ndimage.binary_dilation(sil, structure=st, iterations=close_iters)
        sil = ndimage.binary_erosion(ndimage.binary_fill_holes(sil), structure=st, iterations=close_iters)
        m = it["mask"]
        union = int((sil | m).sum())
        out.append(float((sil & m).sum()) / union if union else 0.0)
    return out


def warp_and_verify(
    verts_stl: np.ndarray,
    cameras_json_path: Path,
    T_ms_to_stl: np.ndarray,
    thin_axis: np.ndarray,
    min_gain: float = 0.003,
    verify_scale: float = 0.3,
    logger: logging.Logger | None = None,
    **kw: Any,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Warp, then keep it only if the per-camera silhouette IoU (median) actually improves."""
    verts_stl = np.asarray(verts_stl, dtype=np.float64)
    warped_v, info = compute_inplane_silhouette_warp(verts_stl, cameras_json_path, T_ms_to_stl, thin_axis, logger=logger, **kw)
    if warped_v is None:
        if logger:
            logger.info("Thin-sheet silhouette warp skipped: %s", info.get("reason"))
        return None, info
    nv = len(verts_stl)
    # Judge on a dense subsample of the mesh itself so the closing never leaves holes
    sub = max(1, nv // 600_000)
    i0 = _unbiased_silhouette_iou(verts_stl[::sub], cameras_json_path, T_ms_to_stl, render_scale=verify_scale)
    i1 = _unbiased_silhouette_iou(warped_v[::sub], cameras_json_path, T_ms_to_stl, render_scale=verify_scale)
    m0 = float(np.median(i0)) if i0 else 0.0
    m1 = float(np.median(i1)) if i1 else 0.0
    info.update({"median_iou_before": round(m0, 4), "median_iou_after": round(m1, 4)})
    keep = m1 >= m0 + min_gain
    info["applied"] = bool(keep)
    if logger:
        logger.info(
            "Thin-sheet silhouette warp: median IoU %.4f -> %.4f | disp med %.2f / max %.2f mm | %s",
            m0, m1, info["median_disp_mm"], info["max_disp_mm"], "applied" if keep else "rejected",
        )
    return (warped_v if keep else None), info
