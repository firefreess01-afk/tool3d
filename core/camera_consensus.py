"""Find the cameras that agree on ONE rigid object, using only masks (no mesh, no STL).

Metashape sometimes places a whole group of photos wrongly (e.g. one turntable ring of a part-
symmetric object locked onto the wrong side). Their depth maps then add a ghost copy to the mesh,
and a silhouette audit against that contaminated mesh no longer separates good from bad cameras.

A voting visual hull does not depend on the mesh: a voxel belongs to the object when it projects
inside the mask of most cameras that see it. Misplaced cameras are a minority, so their masks do not
create volume, and the consensus hull's projection disagrees with their own mask (low IoU). They are
dropped and the hull is re-voted among the remaining cameras until the set is stable.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from core.silhouette_qa import preload_camera_masks, project_points_metashape


def _voxel_grid(bbox_pts: np.ndarray, res: int, pad: float) -> tuple[np.ndarray, float, np.ndarray, tuple]:
    """Voxel centres (C order) over the padded box, the voxel size, the first centre and the shape."""
    lo, hi = bbox_pts.min(0), bbox_pts.max(0)
    span = hi - lo
    lo, hi = lo - pad * span, hi + pad * span
    step = float((hi - lo).max()) / res
    axes = [np.arange(lo[i] + 0.5 * step, hi[i], step) for i in range(3)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return g, step, np.array([a[0] for a in axes]), tuple(len(a) for a in axes)


def trim_mesh_to_hull(mesh_path: Path, hull_npz: Path, out_path: Path, dilate_voxels: int = 2,
                      logger: logging.Logger | None = None) -> dict[str, Any]:
    """Drop mesh faces outside the (dilated) consensus hull: ghost copies built from the depth maps of
    cameras misplaced along their viewing ray keep a plausible silhouette but lie outside the hull."""
    import open3d as o3d
    from scipy import ndimage

    h = np.load(str(hull_npz))
    occ = h["occ"].reshape(tuple(h["shape"]))
    if dilate_voxels > 0:
        occ = ndimage.binary_dilation(occ, structure=ndimage.generate_binary_structure(3, 1), iterations=dilate_voxels)
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    v = np.asarray(mesh.vertices)
    ijk = np.rint((v - h["origin"]) / float(h["step"])).astype(np.int64)
    ok = np.all((ijk >= 0) & (ijk < np.asarray(occ.shape)), axis=1)
    keep_v = np.zeros(len(v), dtype=bool)
    keep_v[ok] = occ[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
    tri = np.asarray(mesh.triangles)
    drop = ~keep_v[tri].all(axis=1)
    n0 = len(tri)
    mesh.remove_triangles_by_mask(drop)
    mesh.remove_unreferenced_vertices()
    tc, cn, _ = mesh.cluster_connected_triangles()
    cn = np.asarray(cn)
    if len(cn) > 1:  # loose crumbs left by the cut
        mesh.remove_triangles_by_mask(np.asarray(cn)[np.asarray(tc)] < 0.01 * cn.max())
        mesh.remove_unreferenced_vertices()
    o3d.io.write_triangle_mesh(str(out_path), mesh, write_ascii=False)
    info = {"faces_in": int(n0), "faces_out": int(len(mesh.triangles)), "dropped_ratio": round(1 - len(mesh.triangles) / max(n0, 1), 4)}
    if logger:
        logger.info("Hull trim: %d -> %d faces (%.1f%% outside the camera-consensus hull removed)",
                    n0, info["faces_out"], 100 * info["dropped_ratio"])
    return info


def _inside_matrix(grid: np.ndarray, views: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, list[tuple]]:
    """Per camera: voxel projects inside the frame (seen) and inside the mask (inside)."""
    n = len(grid)
    seen = np.zeros((len(views), n), dtype=bool)
    inside = np.zeros((len(views), n), dtype=bool)
    proj: list[tuple] = []
    for i, v in enumerate(views):
        M = v["M_c2w_ms"]
        u, vv, front = project_points_metashape(grid, M[:3, :3], M[:3, 3], v["sensor"], scale=v["scale"])
        idx = np.flatnonzero(front)
        ui, vi = np.rint(u).astype(np.int64), np.rint(vv).astype(np.int64)
        ok = (ui >= 0) & (ui < v["w"]) & (vi >= 0) & (vi < v["h"])
        sid = idx[ok]
        seen[i, sid] = True
        inside[i, sid] = v["mask"][vi[ok], ui[ok]]
        proj.append((idx, u, vv))
    return seen, inside, proj


def hull_rejection(hull: np.ndarray, seen: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Per camera: share of the consensus-hull voxels it sees that its own mask calls background."""
    s = seen & hull[None, :]
    n = s.sum(1)
    rej = 1.0 - (inside & s).sum(1) / np.maximum(n, 1)
    rej[n == 0] = 0.0
    return rej


def consensus_camera_filter(
    cameras_json_path: Path,
    bbox_pts: np.ndarray,
    res: int = 80,
    render_scale: float = 0.04,
    first_vote: float = 0.7,
    vote: float = 0.85,
    min_reject: float = 0.12,
    reject_vs_median: float = 3.0,
    min_keep: int = 6,
    max_iter: int = 6,
    hull_out: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Split aligned, masked cameras into a self-consistent `good` set and `bad` (misplaced) ones.

    `bbox_pts`: points in the chunk frame spanning the object (tie points or a rough mesh; ghosts
    only enlarge the box). A camera is bad when its mask rejects more of the voted hull than
    max(`min_reject`, `reject_vs_median` x median rejection). Returns {good, bad,
    per_camera_reject, iterations, hull_voxels, voxel_size}.
    """
    data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    usable = [
        c for c in data.get("cameras", [])
        if c.get("aligned") and c.get("enabled", True) and c.get("transform_c2w") is not None
        and c.get("mask_path") and Path(c["mask_path"]).exists()
    ]
    views = preload_camera_masks(usable, data.get("sensors", {}), render_scale=render_scale)
    labels = [v["label"] for v in views]
    if len(views) < max(3, min_keep):
        return {"good": labels, "bad": [], "per_camera_reject": {}, "iterations": 0, "skipped": "too few cameras"}

    grid, step, origin, shape = _voxel_grid(np.asarray(bbox_pts, dtype=np.float64), res, pad=0.08)
    seen, inside, _ = _inside_matrix(grid, views)
    active = np.ones(len(views), dtype=bool)
    rej = np.zeros(len(views))
    hull = np.zeros(len(grid), dtype=bool)
    it = 0
    for it in range(1, max_iter + 1):
        q = first_vote if it == 1 else vote
        n_seen = seen[active].sum(0)
        n_in = inside[active].sum(0)
        hull = (n_seen >= 3) & (n_in >= q * np.maximum(n_seen, 1))
        if not hull.any():
            break
        rej = hull_rejection(hull, seen, inside)
        thr = max(min_reject, reject_vs_median * float(np.median(rej[active])))
        new_active = rej <= thr
        if new_active.sum() < min_keep:
            new_active = np.zeros(len(views), dtype=bool)
            new_active[np.argsort(rej)[:min_keep]] = True
        if logger:
            logger.info("Camera consensus pass %d (vote %.2f): hull %d voxels | %d/%d cameras agree (reject <= %.3f)",
                        it, q, int(hull.sum()), int(new_active.sum()), len(views), thr)
        if np.array_equal(new_active, active) and it > 1:
            break
        active = new_active
    per = {lbl: round(float(x), 4) for lbl, x in zip(labels, rej)}
    if hull_out is not None and hull.any():
        # final hull voted by the good cameras only
        n_seen, n_in = seen[active].sum(0), inside[active].sum(0)
        final = (n_seen >= 3) & (n_in >= vote * np.maximum(n_seen, 1))
        np.savez_compressed(str(hull_out), occ=final, shape=np.asarray(shape), origin=origin, step=step)
    good = [lbl for lbl, a in zip(labels, active) if a]
    bad = [lbl for lbl, a in zip(labels, active) if not a]
    if logger:
        logger.info("Camera consensus: %d good, %d misplaced%s", len(good), len(bad),
                    (": " + ", ".join(bad[:15]) + (" ..." if len(bad) > 15 else "")) if bad else "")
    return {"good": good, "bad": bad, "per_camera_reject": per, "iterations": it,
            "hull_voxels": int(hull.sum()), "voxel_size": step,
            "hull_path": str(hull_out) if hull_out is not None and hull.any() else None}
