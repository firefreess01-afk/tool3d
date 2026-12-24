"""Watertight mesh from depth-map points that many photos agree on (`photo_only_rigid_consensus_mesh`).

Metashape's own mesh step breaks thin shiny walls: under a cup's rolled rim the upright photos measure a
ghost ring, the wall is ~1 mm thick, and the two together open a crack right through it. Here every depth
sample is checked against all other photos:

  support   another depth map has the same surface there AND the same facing (the two sides of a thin
            wall never support each other);
  conflict  another photo sees through the sample, or its mask says background there.

Samples with enough support are averaged with their supporters. Where the photos do not agree (the smooth
inside of a cup) points of the Metashape mesh that no majority of photos sees through fill the gap. A
Poisson surface closes the result. Lengths are shares of the longest edge, so no real size is needed.
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SEE_THROUGH = 0.0037   # conflict when the other surface lies this much further (0.35 mm on a 95 mm cup)
AGREE = 0.0026         # support when closer than this
VOXEL = 0.00125        # point spacing handed to Poisson
FILL_GAP = 0.012       # mesh points fill only where no agreed point is nearer than this


def _load_view(label: str, cal: dict[str, Any], tif: Path, mask_path: str | None) -> dict[str, Any] | None:
    """One depth map cropped to the object, with world normals; None when it holds almost nothing."""
    d = np.asarray(Image.open(tif), dtype=np.float32)
    d = np.where((d > 0) & (d < 1e6), d, 0)
    ys, xs = np.nonzero(d)
    if len(ys) < 500:
        return None
    y0, y1 = max(ys.min() - 40, 0), ys.max() + 41
    x0, x1 = max(xs.min() - 40, 0), xs.max() + 41
    d = d[y0:y1, x0:x1].copy()  # a view would keep the full-size map alive (16 GB for 160 photos)
    w, h, f = cal["w"], cal["h"], cal["f"]
    T = np.asarray(cal["T"], dtype=np.float64).reshape(4, 4)
    if mask_path and Path(mask_path).is_file():
        m = np.asarray(Image.open(mask_path).convert("L").resize((w, h), Image.Resampling.BOX))[y0:y1, x0:x1] > 100
        bg = ~ndimage.binary_dilation(m, iterations=max(2, 4 * w // 3000))
    else:
        bg = np.zeros(d.shape, dtype=bool)
    v = {"label": label, "d": d, "bg": bg, "x0": int(x0), "y0": int(y0), "w": w, "h": h, "f": f,
         "cx": cal["cx"], "cy": cal["cy"], "T": T, "Ti": np.linalg.inv(T).astype(np.float32)}
    X = _points(v)
    s = max(1, round(w / 1500))
    a, b = np.zeros_like(X), np.zeros_like(X)
    a[:, s:-s] = X[:, 2 * s:] - X[:, :-2 * s]
    b[s:-s] = X[2 * s:] - X[:-2 * s]
    n = np.cross(b, a)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    dist = np.maximum(np.linalg.norm(X, axis=-1), 1e-9)
    c = -(n * X).sum(-1) / dist
    n *= np.where(c < 0, -1.0, 1.0)[..., None]
    cos = np.where(ndimage.binary_erosion(d > 0, iterations=s), np.abs(c), 0)
    v["cos"] = cos.astype(np.float16)
    v["fac"] = (cos / np.maximum(d / dist, 0.1)).astype(np.float16)  # depth difference -> distance across the surface
    v["n"] = np.rint((n @ T[:3, :3].T) * 127).astype(np.int8)
    return v


def _points(v: dict[str, Any]) -> np.ndarray:
    d = v["d"]
    u = (np.arange(d.shape[1]) + v["x0"] + 0.5 - v["w"] / 2 - v["cx"]) / v["f"]
    t = (np.arange(d.shape[0]) + v["y0"] + 0.5 - v["h"] / 2 - v["cy"]) / v["f"]
    return np.stack([u[None] * d, t[:, None] * d, d], -1).astype(np.float32)


def load_depth_views(depth_dir: Path, cameras_json: Path, workers: int = 6) -> list[dict[str, Any]]:
    cal = json.loads((Path(depth_dir) / "cal.json").read_text(encoding="utf-8"))
    masks = {c["label"]: c.get("mask_path") for c in json.loads(Path(cameras_json).read_text(encoding="utf-8"))["cameras"]}
    with ThreadPoolExecutor(workers) as ex:
        views = ex.map(lambda k: _load_view(k, cal[k], Path(depth_dir) / f"{k}.tif", masks.get(k)), sorted(cal))
        return [v for v in views if v is not None]


def vote(p: np.ndarray, n: np.ndarray, views: list[dict[str, Any]], size: float, skip: int = -1
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(support, conflict, points moved to the mean of their supporters, mean normals)."""
    p = p.astype(np.float32)
    sup, con, ws, we = (np.zeros(len(p), dtype=np.float32) for _ in range(4))
    sn = n.astype(np.float32).copy()
    for j, b in enumerate(views):
        if j == skip:
            continue
        q = p @ b["Ti"][:3, :3].T + b["Ti"][:3, 3]
        z = np.maximum(q[:, 2], 1e-6)
        c = np.rint(np.clip(q[:, 0] / z * b["f"] + b["w"] / 2 + b["cx"] - 0.5 - b["x0"], -9, 1e6)).astype(np.int64)
        r = np.rint(np.clip(q[:, 1] / z * b["f"] + b["h"] / 2 + b["cy"] - 0.5 - b["y0"], -9, 1e6)).astype(np.int64)
        H, W = b["d"].shape
        k = np.flatnonzero((c >= 0) & (r >= 0) & (c < W) & (r < H) & (q[:, 2] > 0))
        fl = r[k] * W + c[k]
        dj, g = b["d"].ravel()[fl], b["fac"].ravel()[fl].astype(np.float32)
        e = (dj - q[k, 2]) * g
        seen = (dj > 0) & (g > 0.2)
        con[k[(seen & (e > SEE_THROUGH * size)) | b["bg"].ravel()[fl]]] += 1
        i = np.flatnonzero(seen & (np.abs(e) < AGREE * size))
        nj = b["n"].reshape(-1, 3)[fl[i]].astype(np.float32) / 127.0
        same = (nj * n[k[i]]).sum(1) > 0.5
        i, nj = i[same], nj[same]
        t, w = k[i], g[i]
        sup[t] += 1
        ws[t] += w
        we[t] += w * e[i]
        sn[t] += nj * w[:, None]
    sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-9)
    return sup, con, p - n * (we / (ws + 0.5))[:, None], sn


def agreed_points(views: list[dict[str, Any]], size: float, max_samples: int = 9_000_000, workers: int = 10
                  ) -> tuple[np.ndarray, np.ndarray]:
    total = sum(int((v["cos"] > 0.3).sum()) for v in views)
    st = max(1, int(np.ceil(np.sqrt(total / max_samples))))

    def one(i: int) -> tuple[np.ndarray, np.ndarray]:
        v = views[i]
        sel = np.zeros(v["d"].shape, dtype=bool)
        sel[i % st::st, (i // st) % st::st] = True
        ys, xs = np.nonzero(sel & (v["cos"] > 0.3))
        p = _points(v)[ys, xs] @ v["T"][:3, :3].T + v["T"][:3, 3]
        n = v["n"][ys, xs].astype(np.float32) / 127.0
        sup, con, pm, nm = vote(p, n, views, size, skip=i)
        ok = (sup >= 3) & (con <= 0.5 * sup)
        return pm[ok], nm[ok]

    with ThreadPoolExecutor(workers) as ex:
        parts = list(ex.map(one, range(len(views))))
    return np.concatenate([a for a, _ in parts]), np.concatenate([b for _, b in parts])


def consensus_mesh(depth_dir: Path, cameras_json: Path, base_mesh: Path, out_path: Path, poisson_depth: int = 10,
                   max_faces: int = 1_500_000, logger: logging.Logger | None = None) -> dict[str, Any]:
    """Write the closed mesh (chunk frame, like `base_mesh`) and return its numbers."""
    import open3d as o3d

    from core.stl_free_merge import is_closed

    t0 = time.perf_counter()
    base = o3d.io.read_triangle_mesh(str(base_mesh))
    base.compute_vertex_normals()
    lo, hi = np.percentile(np.asarray(base.vertices), [0.05, 99.95], axis=0)
    size = float((hi - lo).max())
    views = load_depth_views(depth_dir, cameras_json)
    p, n = agreed_points(views, size)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p.astype(np.float64)))
    cloud.normals = o3d.utility.Vector3dVector(n.astype(np.float64))
    cloud = cloud.voxel_down_sample(VOXEL * size)
    cloud, _ = cloud.remove_statistical_outlier(16, 2.5)
    cloud.normalize_normals()

    # gaps: points of the Metashape mesh, unless photos see through them
    v, f = np.asarray(base.vertices), np.asarray(base.triangles)
    a, b, c = v[f[:, 0]] - v.mean(0), v[f[:, 1]] - v.mean(0), v[f[:, 2]] - v.mean(0)
    outward = 1.0 if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0 else -1.0
    o3d.utility.random.seed(0)
    s = base.sample_points_uniformly(600_000)
    sp, sn = np.asarray(s.points), np.asarray(s.normals) * outward
    cn = np.asarray(cloud.normals)
    np.save(str(Path(out_path).with_suffix(".npy")), np.hstack([np.asarray(cloud.points), cn]).astype(np.float32))
    # nearest agreed point with the same facing: normals as extra coordinates keep the two wall sides apart
    k = FILL_GAP * size
    near = cKDTree(np.hstack([np.asarray(cloud.points), cn * k])).query(np.hstack([sp, sn * k]), distance_upper_bound=1.2 * k, workers=-1)[0]
    gap = ~np.isfinite(near)
    sp, sn = sp[gap], sn[gap]
    if len(sp):
        sup, con, _, _ = vote(sp, sn, views, size)
        ok = con <= np.maximum(2, 0.5 * sup)
        sp, sn = sp[ok], sn[ok]
    allp = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack([np.asarray(cloud.points), sp])))
    allp.normals = o3d.utility.Vector3dVector(np.vstack([cn, sn]))
    n_views, n_agreed = len(views), len(cloud.points)
    del views, base, s, p, n  # several GB, not needed for the surface
    if logger:
        logger.info("Consensus mesh: %d agreed points + %d fill points (%.0fs)", n_agreed, len(sp), time.perf_counter() - t0)
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(allp, depth=int(poisson_depth), scale=1.05)
    f = np.asarray(mesh.triangles)
    nv = len(mesh.vertices)
    # largest piece by vertex graph: Open3D's own clustering needs > 10 GB on 7 million faces
    comp = connected_components(coo_matrix((np.ones(2 * len(f), dtype=np.int8), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])),
                                           shape=(nv, nv)), directed=False)[1]
    mesh.remove_vertices_by_mask(comp != np.bincount(comp).argmax())
    if logger:
        logger.info("Consensus mesh: Poisson %d faces (%.0fs)", len(f), time.perf_counter() - t0)
    if len(mesh.triangles) > max_faces:
        mesh = mesh.simplify_quadric_decimation(max_faces)
    if outward < 0:
        mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.triangles)[:, ::-1])
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out_path), mesh, write_ascii=False)
    ext = np.ptp(np.asarray(mesh.vertices), axis=0).max() / size
    info = {"views": n_views, "agreed_points": n_agreed, "fill_points": int(len(sp)), "faces": len(mesh.triangles),
            "watertight": is_closed(mesh), "size_ratio": round(float(ext), 4),
            "seconds": round(time.perf_counter() - t0, 1)}
    if logger:
        logger.info("Consensus mesh: %d agreed points + %d fill points -> %d faces, watertight=%s (%.0fs)",
                    info["agreed_points"], info["fill_points"], info["faces"], info["watertight"], info["seconds"])
    return info
