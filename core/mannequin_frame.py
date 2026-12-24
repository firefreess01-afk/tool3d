"""Garment on a mannequin: stand the model upright and remove the stand pole.

  * `upright_axes`  - vertical axis from the way the camera was held (EXIF orientation): in a level
    photo the image's horizontal axis is horizontal in the room, whatever the pitch. Front = the
    first photo.
  * `cut_stand_pole` - the pole is the only long, straight, near-vertical thin part below the body
    (fingers are shorter); it is cut where it widens into the mount.
  * `mask_out_pole` - the pole is gone from the mesh, so it no longer occludes: without masking it
    out, its pixels would be painted on whatever is behind it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# EXIF orientation -> (display right, display up) in raw camera axes (x right, y DOWN)
_EXIF_AXES = {
    1: ((1, 0, 0), (0, -1, 0)),
    3: ((-1, 0, 0), (0, 1, 0)),
    6: ((0, -1, 0), (-1, 0, 0)),
    8: ((0, 1, 0), (1, 0, 0)),
}


def _aligned(cameras_json: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = json.loads(Path(cameras_json).read_text(encoding="utf-8"))
    return data, [c for c in data["cameras"] if c.get("aligned") and c.get("transform_c2w") is not None]


def upright_axes(cameras_json: Path, center: np.ndarray, orientations: dict[str, int] | None = None,
                 labels: set[str] | None = None) -> np.ndarray | None:
    """Rows = new (x, y, z) axes in chunk space: +Z up, first photo looks at the object from -Y.
    `labels`: only these photos (the pose where the object stands; flipped poses are upside down).

    None when the photos do not agree on a vertical (caller keeps its own frame)."""
    _, cams = _aligned(cameras_json)
    if labels is not None:
        cams = [c for c in cams if c["label"] in labels]
    rights, ups, first = [], [], None
    for c in cams:
        o = (orientations or {}).get(c["label"])
        if o is None:
            try:
                with Image.open(c["photo_path"]) as im:
                    o = int(im.getexif().get(274, 1))
            except Exception:
                o = 1
        r_ax, u_ax = _EXIF_AXES.get(o, _EXIF_AXES[1])
        M = np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)
        rights.append(M[:3, :3] @ np.asarray(r_ax, float))
        ups.append(M[:3, :3] @ np.asarray(u_ax, float))
        if first is None:
            first = M[:3, 3]
    if len(rights) < 6:
        return None
    rights, ups = np.asarray(rights), np.asarray(ups)
    keep = np.ones(len(rights), dtype=bool)
    up = None
    for _ in range(4):  # drop photos held at an angle (straight-up / straight-down shots)
        w, V = np.linalg.eigh(rights[keep].T @ rights[keep])
        if w[1] < 0.05 * w[2]:  # photos from one side only: the vertical is not determined
            return None
        up = V[:, 0]
        tilt = np.abs(rights @ up)
        keep = tilt <= max(np.sin(np.radians(5)), 2.5 * float(np.median(tilt)))
    if keep.sum() < 0.5 * len(rights):
        return None
    if float(np.mean(ups @ up)) < 0:
        up = -up
    front = np.asarray(first) - np.asarray(center)
    front -= front @ up * up
    if np.linalg.norm(front) < 1e-9:
        return None
    y = -front / np.linalg.norm(front)
    return np.vstack([np.cross(y, up), y, up])


def _slice_blobs(p: np.ndarray, cell: float) -> list[tuple[np.ndarray, float]]:
    """2D connected blobs of one slice -> [(bbox centre, largest extent)]."""
    from scipy.ndimage import find_objects, label

    lo = p.min(0)
    ij = np.floor((p - lo) / cell).astype(int) + 1
    g = np.zeros(ij.max(0) + 2, dtype=bool)
    g[ij[:, 0], ij[:, 1]] = True
    lab, _ = label(g, structure=np.ones((3, 3)))
    ids = lab[ij[:, 0], ij[:, 1]]
    out = []
    for k in range(1, len(find_objects(lab)) + 1):
        q = p[ids == k]
        out.append(((q.min(0) + q.max(0)) / 2, float((q.max(0) - q.min(0)).max())))
    return out


def find_stand_pole(pts: np.ndarray, max_width: float = 0.06, min_length: float = 0.07) -> dict[str, Any] | None:
    """`pts`: dense upright surface points (+Z up). Returns the pole axis and the height where the mount starts.

    `max_width` / `min_length` are shares of the total height."""
    z0, z1 = float(pts[:, 2].min()), float(pts[:, 2].max())
    H = z1 - z0
    dz = H / 300.0
    order = np.argsort(pts[:, 2])
    P = pts[order]
    n_sl = 180  # lower 60 % of the height
    edges = np.searchsorted(P[:, 2], z0 + dz * np.arange(n_sl + 1))
    chains: list[dict[str, Any]] = []
    live: list[dict[str, Any]] = []
    body_low = np.inf  # lowest slice holding a body-size blob
    for i in range(n_sl):
        q = P[edges[i]:edges[i + 1], :2]
        blobs = _slice_blobs(q, H / 250.0) if len(q) else []
        z = z0 + (i + 0.5) * dz
        nxt = []
        for c, w in blobs:
            if w > max_width * H:
                if w > 0.15 * H:
                    body_low = min(body_low, z)
                continue
            hit = next((ch for ch in live if np.linalg.norm(ch["c"][-1] - c) < 0.012 * H), None)
            if hit is None:
                hit = {"z": [], "c": [], "w": []}
                chains.append(hit)
            else:
                live = [ch for ch in live if ch is not hit]
            hit["z"].append(z), hit["c"].append(c), hit["w"].append(w)
            nxt.append(hit)
        live = nxt
    best = None
    for ch in chains:
        z, c, w = np.asarray(ch["z"]), np.asarray(ch["c"]), np.asarray(ch["w"])
        if len(z) * dz < min_length * H or z[0] > body_low - 0.5 * min_length * H:
            continue  # too short, or does not stick out below the body
        # grow from the bottom while the width stays that of a rod
        ref = np.median(w[: max(5, int(0.6 * len(w)))])
        wide = np.flatnonzero((w > 1.35 * ref) & (np.arange(len(w)) > 0.4 * len(w)))
        n = int(wide[0]) if len(wide) else len(z)
        if n * dz < min_length * H:
            continue
        A = np.column_stack([z[:n], np.ones(n)])
        sol, *_ = np.linalg.lstsq(A, c[:n], rcond=None)
        res = float(np.sqrt(((A @ sol - c[:n]) ** 2).sum(1).mean()))
        slope = float(np.linalg.norm(sol[0]))
        if res > 0.004 * H or slope > np.tan(np.radians(12)):
            continue
        cand = {"slope": sol[0], "offset": sol[1], "z_cut": float(z[n - 1]), "z_low": float(z[0]),
                "width": float(np.percentile(w[:n], 80)), "length": n * dz, "residual": res}
        if best is None or cand["length"] > best["length"]:
            best = cand
    return best


def cut_stand_pole(mesh: Any, R: np.ndarray, logger: Any = None) -> tuple[Any, dict[str, Any] | None]:
    """Remove the pole from an Open3D mesh in chunk space; the cut is capped with a flat fan."""
    import open3d as o3d

    from core.stl_free_merge import cap_small_holes

    pts = np.asarray(mesh.vertices) @ R.T
    o3d.utility.random.seed(0)
    # even sampling: raw vertices of a decimated mesh are too sparse to form closed slice outlines
    pole = find_stand_pole(np.asarray(mesh.sample_points_uniformly(600000).points) @ R.T)
    if pole is None:
        if logger:
            logger.info("Mannequin stand: no pole found, nothing cut.")
        return mesh, None
    axis_xy = pts[:, 2:3] * pole["slope"] + pole["offset"]
    drop = (pts[:, 2] < pole["z_cut"]) & (np.linalg.norm(pts[:, :2] - axis_xy, axis=1) < 1.2 * pole["width"])
    n0 = len(mesh.triangles)
    mesh.remove_vertices_by_mask(drop)
    tc, cn, _ = mesh.cluster_connected_triangles()
    cn = np.asarray(cn)
    mesh.remove_triangles_by_mask(cn[np.asarray(tc)] < 0.01 * cn.max())
    mesh.remove_unreferenced_vertices()
    mesh, capped = cap_small_holes(mesh, max_perimeter=6.0 * pole["width"])
    info = {k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in pole.items()}
    info.update({"faces_removed": int(n0 - len(mesh.triangles)), "holes_capped": int(capped), "R": np.asarray(R).tolist()})
    if logger:
        logger.info("Mannequin stand: pole cut (length %.1f%% of height, %d faces removed)",
                    100 * pole["length"] / np.ptp(pts[:, 2]), info["faces_removed"])
    return mesh, info


def flatten_end_caps(mesh: Any, R: np.ndarray, logger: Any = None, tol: float = 0.006, min_radius: float = 0.045) -> int:
    """Flatten the mannequin's cut faces (legs, top of the neck): plain surfaces give lumpy depth.

    Only near-horizontal discs: facing down anywhere, or facing up at the very top. `tol` and
    `min_radius` are shares of the height. Returns the number of discs flattened, in place."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    v = np.asarray(mesh.vertices) @ R.T
    H = float(np.ptp(v[:, 2]))
    smooth = o3d.geometry.TriangleMesh(mesh).filter_smooth_taubin(60, 0.45, -0.46)
    smooth.compute_vertex_normals()
    nz = np.asarray(smooth.vertex_normals) @ R[2]
    done = 0
    for cand in (np.flatnonzero(nz < -0.6), np.flatnonzero((nz > 0.6) & (v[:, 2] > v[:, 2].max() - 0.04 * H))):
        for _ in range(3):
            if len(cand) < 500:
                break
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(v[cand]))
            o3d.utility.random.seed(0)
            plane, inl = pc.segment_plane(0.5 * tol * H, 3, 2000)
            pl = np.asarray(plane) / np.linalg.norm(plane[:3])
            inl = cand[np.asarray(inl)]
            # the largest compact patch of the plane, not scattered bits of cloth at the same height
            lab = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(v[inl])).cluster_dbscan(0.008 * H, 4))
            if lab.max() < 0:
                break
            patch = v[inl[lab == np.bincount(lab[lab >= 0]).argmax()]]
            ctr = np.median(patch, axis=0)
            rad = np.linalg.norm(patch - ctr, axis=1)
            r = float(np.percentile(rad, 95))
            cand = np.setdiff1d(cand, inl)
            # a full disc has a median radius of 0.71 r; a ring or a strip does not
            if abs(pl[2]) < 0.8 or r < min_radius * H or not 0.55 < np.median(rad) / r < 0.8:
                continue
            tree = cKDTree(patch)
            near = np.flatnonzero(np.linalg.norm(v - ctr, axis=1) < 1.15 * r)
            dist = v[near] @ pl[:3] + pl[3]
            hit = (np.abs(dist) < tol * H) & (tree.query(v[near])[0] < tol * H)
            v[near[hit]] -= dist[hit, None] * pl[:3]
            done += 1
    if done:
        mesh.vertices = o3d.utility.Vector3dVector(v @ R)
    if logger:
        logger.info("Mannequin: %d flat end caps cleaned.", done)
    return done


def mask_out_pole(masks_dir: Path, cameras_json: Path, pole: dict[str, Any], margin: float = 1.5) -> int:
    """Black out the pole (extended down to the floor) in every texture mask, in place."""
    from PIL import ImageDraw

    from core.silhouette_qa import project_points_metashape

    data, cams = _aligned(cameras_json)
    R = np.asarray(pole["R"])
    files = {p.stem.removesuffix("_mask"): p for p in Path(masks_dir).glob("*.png")}
    H = pole["length"]
    z = np.linspace(pole["z_cut"], pole["z_low"] - 12 * H, 400)
    axis = np.column_stack([z[:, None] * np.asarray(pole["slope"]) + np.asarray(pole["offset"]), z]) @ R
    n = 0
    for c in cams:
        path = files.get(c["label"])
        if path is None:
            continue
        s = data["sensors"][str(c["sensor_key"])]
        M = np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)
        u, v, front = project_points_metashape(axis, M[:3, :3], M[:3, 3], s)
        idx = np.flatnonzero(front)
        cam = (axis[idx] - M[:3, 3]) @ M[:3, :3]
        depth = cam[:, 2]
        # The lens polynomial is only valid inside the frame: far outside it folds back into the photo
        corner = 0.5 * np.hypot(s["width"], s["height"]) / float(s["f"])
        valid = np.hypot(cam[:, 0], cam[:, 1]) <= 1.1 * corner * depth
        idx, depth, u, v = idx[valid], depth[valid], u[valid], v[valid]
        r = 0.5 * margin * pole["width"] * float(s["f"]) / np.maximum(depth, 1e-6)
        with Image.open(path) as im:
            m = im.convert("L")
        d = ImageDraw.Draw(m)
        prev = None
        for x, y, rr, i in zip(u, v, r, idx):
            if not (-m.width < x < 2 * m.width and -m.height < y < 2 * m.height):
                prev = None
                continue
            if prev is not None and prev[2] == i - 1:
                d.line([prev[0], prev[1], x, y], fill=0, width=max(1, int(2 * rr)))
            prev = (x, y, i)
        m.save(path)
        n += 1
    return n
