"""Exact per-pixel ray casting through Metashape's Brown-Conrady camera model.

Shared by the virtual bench (rendering synthetic photos/masks), the multi-pose consistency
metrics (M1 edge error, visibility) and silhouette-edge pose refinement (P1a).

Conventions match ``core.silhouette_qa.project_points_metashape``:
  u = 0.5*w + cx + xd*(f + b1) + yd*b2,  v = 0.5*h + cy + yd*f
with (xd, yd) the distorted normalized coordinates of the camera-frame point
``p_cam = R_c^T (P - c)``. Pixel index ``i`` covers u in [i, i+1) (centre at i + 0.5).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _sensor_params(sensor: dict[str, Any]) -> dict[str, float]:
    keys = ("f", "cx", "cy", "b1", "b2", "k1", "k2", "k3", "k4", "p1", "p2", "width", "height")
    return {k: float(sensor.get(k, 0.0)) for k in keys}


def undistort_normalized(xd: np.ndarray, yd: np.ndarray, sensor: dict[str, Any], iters: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Invert the Brown radial/tangential distortion by fixed-point iteration."""
    p = _sensor_params(sensor)
    x = xd.copy()
    y = yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        rad = 1.0 + p["k1"] * r2 + p["k2"] * r2**2 + p["k3"] * r2**3 + p["k4"] * r2**4
        dx = p["p1"] * (r2 + 2.0 * x * x) + 2.0 * p["p2"] * x * y
        dy = p["p2"] * (r2 + 2.0 * y * y) + 2.0 * p["p1"] * x * y
        x = (xd - dx) / rad
        y = (yd - dy) / rad
    return x, y


def pixels_to_normalized(u: np.ndarray, v: np.ndarray, sensor: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Full-resolution pixel coordinates -> undistorted normalized camera coordinates."""
    p = _sensor_params(sensor)
    yd = (v - 0.5 * p["height"] - p["cy"]) / p["f"]
    xd = (u - 0.5 * p["width"] - p["cx"] - yd * p["b2"]) / (p["f"] + p["b1"])
    return undistort_normalized(xd, yd, sensor)


def camera_ray_grid(sensor: dict[str, Any], scale: float = 1.0) -> tuple[np.ndarray, int, int]:
    """Unit ray directions (camera frame, +Z forward) through every pixel centre of a scaled image."""
    w = max(8, int(round(float(sensor["width"]) * scale)))
    h = max(8, int(round(float(sensor["height"]) * scale)))
    sx = w / float(sensor["width"])
    sy = h / float(sensor["height"])
    jj, ii = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    u = (jj + 0.5) / sx
    v = (ii + 0.5) / sy
    x, y = pixels_to_normalized(u.ravel(), v.ravel(), sensor)
    d = np.stack([x, y, np.ones_like(x)], axis=1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d, w, h


class MeshRaycaster:
    """Thin wrapper over ``open3d.t.geometry.RaycastingScene`` for one or more triangle meshes."""

    def __init__(self) -> None:
        import open3d as o3d

        self._o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self._ray_cache: dict[tuple, tuple[np.ndarray, int, int]] = {}

    def add_mesh(self, vertices: np.ndarray, faces: np.ndarray) -> int:
        o3d = self._o3d
        m = o3d.t.geometry.TriangleMesh()
        m.vertex.positions = o3d.core.Tensor(np.ascontiguousarray(vertices, dtype=np.float32))
        m.triangle.indices = o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.int32))
        return int(self.scene.add_triangles(m))

    def cast(self, origins: np.ndarray, dirs: np.ndarray) -> dict[str, np.ndarray]:
        o3d = self._o3d
        rays = np.concatenate([origins, dirs], axis=1).astype(np.float32)
        ans = self.scene.cast_rays(o3d.core.Tensor(rays))
        return {
            "t_hit": ans["t_hit"].numpy().astype(np.float64),
            "geometry_ids": ans["geometry_ids"].numpy().astype(np.int64),
            "primitive_ids": ans["primitive_ids"].numpy().astype(np.int64),
            "primitive_uvs": ans["primitive_uvs"].numpy().astype(np.float64),
            "primitive_normals": ans["primitive_normals"].numpy().astype(np.float64),
        }

    def render_camera(
        self, R_c: np.ndarray, c: np.ndarray, sensor: dict[str, Any], scale: float = 1.0
    ) -> dict[str, Any]:
        """Cast one ray per pixel. Returns hit maps shaped (h, w) plus ``dirs_world`` (h*w, 3)."""
        key = (
            round(float(scale), 6),
            tuple(round(float(sensor.get(k, 0.0)), 9) for k in ("f", "cx", "cy", "b1", "b2", "k1", "k2", "k3", "k4", "p1", "p2", "width", "height")),
        )
        if key not in self._ray_cache:
            self._ray_cache = {key: camera_ray_grid(sensor, scale)}
        d_cam, w, h = self._ray_cache[key]
        d_world = d_cam @ np.asarray(R_c, dtype=np.float64).T
        origins = np.broadcast_to(np.asarray(c, dtype=np.float64), d_world.shape)
        hit = self.cast(origins, d_world)
        miss = ~np.isfinite(hit["t_hit"])
        gid = hit["geometry_ids"].copy()
        gid[miss] = -1
        return {
            "w": w,
            "h": h,
            "t_hit": hit["t_hit"].reshape(h, w),
            "geometry_ids": gid.reshape(h, w),
            "primitive_ids": hit["primitive_ids"].reshape(h, w),
            "primitive_uvs": hit["primitive_uvs"].reshape(h, w, 2),
            "normals": hit["primitive_normals"].reshape(h, w, 3),
            "dirs_world": d_world,
            "origin": np.asarray(c, dtype=np.float64),
        }

    def visible_from(self, pts: np.ndarray, c: np.ndarray, tol: float) -> np.ndarray:
        """True where the segment camera centre -> point is not blocked earlier than ``tol``."""
        c = np.asarray(c, dtype=np.float64)
        v = pts - c
        dist = np.linalg.norm(v, axis=1)
        d = v / np.maximum(dist, 1e-12)[:, None]
        hit = self.cast(np.broadcast_to(c, d.shape), d)
        return hit["t_hit"] >= dist - tol


def silhouette_mask(
    rc: MeshRaycaster, R_c: np.ndarray, c: np.ndarray, sensor: dict[str, Any], scale: float = 1.0, geometry_id: int | None = None
) -> np.ndarray:
    r = rc.render_camera(R_c, c, sensor, scale)
    g = r["geometry_ids"]
    return (g >= 0) if geometry_id is None else (g == int(geometry_id))


# --------------------------------------------------------------------------- sub-pixel silhouette edges


def extract_contour_points(
    rc: MeshRaycaster,
    R_c: np.ndarray,
    c: np.ndarray,
    sensor: dict[str, Any],
    scale: float = 0.5,
    bisect_iters: int = 7,
    max_points: int = 4000,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """3D surface points on the occluding contour, located to ~1/100 px by ray bisection.

    Edge pixels of the ray-cast silhouette (hit with a missed 4-neighbour) are paired with that
    neighbour; the boundary between the two pixel centres is found by bisection in full-res pixel
    coordinates. Returns (points (n,3) in the mesh frame, uv (n,2) full-res pixel coordinates).
    """
    r = rc.render_camera(R_c, c, sensor, scale)
    hit = r["geometry_ids"] >= 0
    h, w = hit.shape
    sx = w / float(sensor["width"])
    sy = h / float(sensor["height"])
    pairs = []
    hit_p = np.pad(hit, 1, constant_values=False)
    for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        nb = hit_p[1 + di : 1 + di + h, 1 + dj : 1 + dj + w]
        ii, jj = np.nonzero(hit & ~nb)
        if len(ii):
            pairs.append(np.stack([ii, jj, ii + di, jj + dj], axis=1))
    if not pairs:
        return np.empty((0, 3)), np.empty((0, 2))
    P = np.concatenate(pairs)
    # Ignore edges touching the image border (object cut by the frame).
    inner = (P[:, 0] > 0) & (P[:, 0] < h - 1) & (P[:, 1] > 0) & (P[:, 1] < w - 1)
    P = P[inner]
    if len(P) > max_points:
        rng = rng or np.random.default_rng(0)
        P = P[rng.choice(len(P), size=max_points, replace=False)]
    if len(P) == 0:
        return np.empty((0, 3)), np.empty((0, 2))
    uv_in = np.stack([(P[:, 1] + 0.5) / sx, (P[:, 0] + 0.5) / sy], axis=1)
    uv_out = np.stack([(P[:, 3] + 0.5) / sx, (P[:, 2] + 0.5) / sy], axis=1)
    lo = np.zeros(len(P))
    hi = np.ones(len(P))
    R_c = np.asarray(R_c, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)

    def _cast(tq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        uv = uv_in + (uv_out - uv_in) * tq[:, None]
        x, y = pixels_to_normalized(uv[:, 0], uv[:, 1], sensor)
        d = np.stack([x, y, np.ones_like(x)], axis=1)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        d = d @ R_c.T
        res = rc.cast(np.broadcast_to(c, d.shape), d)
        return np.isfinite(res["t_hit"]), c + d * np.where(np.isfinite(res["t_hit"]), res["t_hit"], 0.0)[:, None]

    ok0, pts = _cast(lo)
    keep = ok0
    for _ in range(bisect_iters):
        mid = 0.5 * (lo + hi)
        ok, p_mid = _cast(mid)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
        pts = np.where(ok[:, None], p_mid, pts)
    uv = uv_in + (uv_out - uv_in) * lo[:, None]
    return pts[keep], uv[keep]


def mask_signed_distance(mask: np.ndarray) -> np.ndarray:
    """Signed distance (px of this raster) to the mask boundary: > 0 inside, < 0 outside."""
    from scipy import ndimage

    m = np.asarray(mask, dtype=bool)
    if m.all() or not m.any():
        return np.full(m.shape, 1e6 if m.all() else -1e6)
    d_in = ndimage.distance_transform_edt(m)
    d_out = ndimage.distance_transform_edt(~m)
    return np.where(m, d_in - 0.5, -(d_out - 0.5))


def sample_grid_bilinear(arr: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Sample a (h, w[, c]) raster at continuous pixel coordinates (pixel i centre = i + 0.5)."""
    h, w = arr.shape[:2]
    x = np.clip(u - 0.5, 0, w - 1.000001)
    y = np.clip(v - 0.5, 0, h - 1.000001)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = x - x0
    fy = y - y0
    if arr.ndim == 3:
        fx = fx[:, None]
        fy = fy[:, None]
    a = arr[y0, x0] * (1 - fx) + arr[y0, x0 + 1] * fx
    b = arr[y0 + 1, x0] * (1 - fx) + arr[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy
