"""Photo-only rigid mesh from a primary session + the other session's view of what it cannot see.

Same idea as the texture's primary-fill (core/rigid_primary_fill.py), applied to geometry:

  1. ``region_faces``: on a reference mesh (scan or earlier mesh) mark the region the primary session
     cannot see (core) and an overlap band around it.
  2. ``write_region_masks``: per secondary camera, mask = its object mask AND the rendered
     core+band region, so the secondary depth maps only add the bottom (a strap hanging elsewhere
     in that session never enters the mesh). Cameras that see too little of it are left out.
  3. Metashape (metashape_scripts/ms_photo_fuse.py, phase depth): depth maps + mesh per session.
  4. ``icp_band_delta``: rigid ICP of the secondary mesh onto the primary mesh using the band only
     (photo-to-photo: does not trust the reference mesh's shape).
  5. Metashape (phase fuse): merge chunks with depth maps, one mesh from all depth maps.
Scale/frame come from the primary's similarity to the reference (scan size); shape is from photos.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np


def region_faces(
    face_centers: np.ndarray,
    pts: np.ndarray,
    w: np.ndarray,
    band_mm: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """(core, band) booleans per face: core = fill weight > 0.5 at the nearest sample; band = not
    core but within ``band_mm`` of a core sample."""
    from scipy.spatial import cKDTree

    core_s = w > 0.5
    idx = cKDTree(pts).query(face_centers, workers=-1)[1]
    core = core_s[idx]
    band = np.zeros(len(face_centers), bool)
    if core_s.any():
        d = cKDTree(pts[core_s]).query(face_centers[~core], workers=-1)[0]
        band[np.where(~core)[0][d <= band_mm]] = True
    return core, band


def write_region_masks(
    V: np.ndarray,
    F: np.ndarray,
    keep_face: np.ndarray,
    cameras_json: Path,
    T_ms_to_ref: np.ndarray,
    masks_dir: Path | None,
    out_dir: Path,
    scale: float = 0.25,
    min_frac: float = 0.01,
    dilate_px: int = 24,
    exclude: list[str] | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """One ``<stem>_mask.png`` per camera that sees >= ``min_frac`` of its frame of the kept faces."""
    from PIL import Image
    from scipy.ndimage import binary_dilation

    from core.multipose_consistency import load_views, stl_raycaster

    log = logger or logging.getLogger(__name__)
    rc = stl_raycaster(V, F)
    out_dir.mkdir(parents=True, exist_ok=True)
    kept, skipped = 0, 0
    for view in load_views(cameras_json, exclude=exclude or ()):
        R_c, c = view.in_stl(T_ms_to_ref)
        r = rc.render_camera(R_c, c, view.sensor, scale)
        prim = r["primitive_ids"]
        hit = r["geometry_ids"] >= 0
        reg = np.zeros(prim.shape, bool)
        reg[hit] = keep_face[prim[hit]]
        if reg.mean() < min_frac:
            skipped += 1
            continue
        reg = binary_dilation(reg, iterations=max(1, int(round(dilate_px * scale))))
        W, H = int(view.sensor["width"]), int(view.sensor["height"])
        full = np.asarray(Image.fromarray((reg * 255).astype(np.uint8)).resize((W, H), Image.NEAREST)) > 127
        if masks_dir is not None:
            src = Path(masks_dir) / f"{Path(view.photo_path).stem}_mask.png" if view.photo_path else None
            if src is not None and src.is_file():
                full &= np.asarray(Image.open(src).convert("L")) > 127
        Image.fromarray((full * 255).astype(np.uint8)).save(out_dir / f"{Path(view.photo_path).stem}_mask.png")
        kept += 1
    log.info("Region masks: %d cameras kept, %d skipped -> %s", kept, skipped, out_dir)
    return {"kept": kept, "skipped": skipped, "dir": str(out_dir)}


def icp_band_delta(
    sec_mesh: Path,
    prim_mesh: Path,
    band_pts: np.ndarray,
    near_mm: float = 4.0,
    n_points: int = 400000,
    logger: logging.Logger | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rigid 4x4 moving the secondary mesh onto the primary over the overlap band (mm frame)."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    log = logger or logging.getLogger(__name__)
    ms = o3d.io.read_triangle_mesh(str(sec_mesh))
    mp = o3d.io.read_triangle_mesh(str(prim_mesh))
    ps = ms.sample_points_uniformly(n_points)
    pp = mp.sample_points_uniformly(n_points * 2)
    pp.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4.0, max_nn=30))
    sp = np.asarray(ps.points)
    d = cKDTree(band_pts).query(sp, workers=-1)[0]
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sp[d <= near_mm]))
    T = np.eye(4)
    info: dict[str, Any] = {"band_points": int(len(src.points))}
    if len(src.points) < 2000:
        info["skipped"] = "too few band points"
        return T, info
    for dist in (6.0, 3.0, 1.5):
        r = o3d.pipelines.registration.registration_icp(
            src, pp, dist, T, o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60),
        )
        T = np.asarray(r.transformation)
        info[f"rmse_{dist:g}mm"] = round(float(r.inlier_rmse), 3)
        info[f"fitness_{dist:g}mm"] = round(float(r.fitness), 3)
    info["translation_mm"] = round(float(np.linalg.norm(T[:3, 3])), 3)
    info["rotation_deg"] = round(float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))), 3)
    log.info("Band ICP secondary->primary: %s", info)
    return T, info


def mesh_deviation(a_mesh: Path, b_V: np.ndarray, b_F: np.ndarray, n: int = 300000) -> dict[str, float]:
    """Unsigned distance (mm) from points on mesh A to mesh B: median, p90, p99."""
    import open3d as o3d

    m = o3d.io.read_triangle_mesh(str(a_mesh))
    p = np.asarray(m.sample_points_uniformly(n).points).astype(np.float32)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(b_V.astype(np.float32)), o3d.core.Tensor(b_F.astype(np.uint32)))
    d = sc.compute_distance(o3d.core.Tensor(p)).numpy()
    return {"median_mm": round(float(np.median(d)), 3), "p90_mm": round(float(np.percentile(d, 90)), 3),
            "p99_mm": round(float(np.percentile(d, 99)), 3)}


def splice_meshes(
    prim_mesh: Path,
    sec_mesh: Path,
    sec_delta: np.ndarray,
    pts: np.ndarray,
    w: np.ndarray,
    out_path: Path,
    cut_mm: float = 8.0,
    overlap_mm: float = 1.5,
    min_component_frac: float = 0.002,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """One mesh: primary everywhere except the core region (+ ``cut_mm`` into the band), secondary
    (moved by ``sec_delta``) there, both kept over a ``overlap_mm`` strip so the seam has no crack.
    The primary's own surface over the core is interpolation filler (it never saw it) and goes."""
    import open3d as o3d
    import trimesh
    from scipy.spatial import cKDTree

    log = logger or logging.getLogger(__name__)
    core_s = w > 0.5
    core_tree = cKDTree(pts[core_s])

    def _load(p: Path, T: np.ndarray | None = None):
        m = trimesh.load(str(p), process=False, force="mesh")
        V = np.asarray(m.vertices, dtype=np.float64)
        if T is not None:
            V = V @ T[:3, :3].T + T[:3, 3]
        return V, np.asarray(m.faces, dtype=np.int64)

    Vp, Fp = _load(prim_mesh)
    Vs, Fs = _load(sec_mesh, sec_delta)
    dp = core_tree.query(Vp[Fp].mean(axis=1), workers=-1)[0]
    ds = core_tree.query(Vs[Fs].mean(axis=1), workers=-1)[0]
    keep_p = dp > cut_mm
    keep_s = ds <= cut_mm + overlap_mm
    V = np.vstack([Vp, Vs])
    F = np.vstack([Fp[keep_p], Fs[keep_s] + len(Vp)])
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    m.remove_unreferenced_vertices()
    lab, cnt, _ = m.cluster_connected_triangles()
    lab, cnt = np.asarray(lab), np.asarray(cnt)
    small = cnt[lab] < max(500, min_component_frac * cnt.max())
    m.remove_triangles_by_mask(small)
    m.remove_unreferenced_vertices()
    Vo, Fo = np.asarray(m.vertices), np.asarray(m.triangles)
    trimesh.Trimesh(Vo, Fo, process=False).export(str(out_path))
    rep = {"faces_primary": int(keep_p.sum()), "faces_secondary": int(keep_s.sum()),
           "faces": int(len(Fo)), "components_removed": int((cnt < max(500, min_component_frac * cnt.max())).sum()),
           "bbox_mm": (Vo.max(0) - Vo.min(0)).round(1).tolist()}
    log.info("Spliced photo mesh: %s", rep)
    return rep
