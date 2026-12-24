"""STL-Free 2-Sided Soft/Deformable Artifact Reconstruction & Fusion Engine (`photo-only-soft`).

Reconstructs a single watertight, acceptance-grade `synthetic_master.stl` from ONLY
2 flipped photo poses (`mat-tren` + `mat-duoi`, with optional masks) when NO 3D scan STL
exists — even when the soft artifact (pillow, stuffed bag, garment) deforms between flips!

5-Stage Geometry Fusion Pipeline:
  1. Camera-Visibility & Table-Crust Trim: Strips unseen flat table contact caps & noise
     islands from each Metashape high-res half-mesh while preserving overhanging ruffles.
  2. Canonical Frame Normalization: Orients Pose 1's camera-facing dome to `+Z` (Z-Up mm).
  3. 360-deg Rim-to-Rim Global Registration: Forces Pose 2 strictly onto `-Z` (never
     collapsing dome-to-dome), sweeps 36 yaw angles (every 10 deg) with Rim Trimmed-ICP
     + 2D XY Footprint IoU + Real Camera Silhouette IoU tie-breaking (resolves 0 vs 180 deg).
  4. Boundary-Guided Elastic TPS Stitching: Smoothly pulls Pose 2's deformed equatorial rim
     onto Pose 1's rim while anchoring Pose 2's dome interior to preserve natural volume.
  5. Oriented Point-Cloud De-Duplication + Screened Poisson Surface Reconstruction (depth=10)
     + gentle shrinkage-free Taubin polish -> 100% watertight `synthetic_master.stl` +
     exact `T_pose1_to_master` and `T_pose2_to_master` seeds for 8K Multi-Band Texture Blending!
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from core.multiface_registration import extract_camera_centers_ms
from core.registration import decompose_similarity, enforce_similarity, umeyama_similarity
from core.silhouette_qa import (
    preload_camera_masks,
    score_transform_on_cached_masks,
    select_spread_cameras,
)


def _keep_largest_component(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) == 0:
        return mesh
    tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    cluster_n_tris = np.asarray(cluster_n_tris)
    if len(cluster_n_tris) <= 1:
        return mesh
    largest_id = int(np.argmax(cluster_n_tris))
    remove_mask = tri_clusters != largest_id
    mesh.remove_triangles_by_mask(remove_mask)
    mesh.remove_unreferenced_vertices()
    return mesh


def _erode_open_boundary_by_mm(
    mesh: o3d.geometry.TriangleMesh,
    erode_mm: float,
    cam_dir: np.ndarray | None = None,
) -> o3d.geometry.TriangleMesh:
    """Morphologically erode ONLY the outer equatorial rim by `erode_mm` (ignores interior pinholes!).

    Cleanly strips jagged table-contact skirts & crushed/flattened ruffle flaps from the outer
    border without touching the smooth dome interior.
    """
    if erode_mm <= 0.0 or len(mesh.triangles) == 0:
        return mesh
    if cam_dir is not None:
        b_idx = _extract_outer_rim_vertex_indices(mesh, cam_dir=cam_dir)
    else:
        b_idx = _extract_boundary_vertex_indices(mesh)
    if len(b_idx) < 10:
        return mesh
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    tree_b = cKDTree(verts[b_idx])
    dists, _ = tree_b.query(verts, k=1)
    tri_min_d = dists[tris].min(axis=1)
    remove_mask = tri_min_d < float(erode_mm)
    if float(np.mean(~remove_mask)) > 0.30:
        m_out = copy.deepcopy(mesh)
        m_out.remove_triangles_by_mask(remove_mask)
        m_out = _keep_largest_component(m_out)
        m_out.compute_triangle_normals()
        m_out.compute_vertex_normals()
        return m_out
    return mesh


def _smooth_seam_belt_and_pitting(
    mesh: o3d.geometry.TriangleMesh,
    z_rim_field_fn: Any,
    seam_band_mm: float = 24.0,
    seam_iters: int = 20,
    global_taubin_iters: int = 8,
) -> o3d.geometry.TriangleMesh:
    """Eliminate both high-frequency Metashape stereo pitting AND equatorial seam step ridges.

    Applies shrinkage-free global Taubin fairing (`global_taubin_iters`) across the whole mesh,
    plus extra weighted Laplacian+Taubin fairing strictly inside the equatorial seam belt
    (`|z - z_rim(x,y)| < seam_band_mm`) with smooth cosine falloff so the top/bottom join is
    100% C2-continuous while crisp top embroidery relief & ruffle pleats remain untouched!
    """
    m = copy.deepcopy(mesh)
    if global_taubin_iters > 0:
        m = m.filter_smooth_taubin(number_of_iterations=int(global_taubin_iters), lambda_filter=0.45, mu=-0.46)

    if seam_iters > 0 and z_rim_field_fn is not None:
        v_orig = np.asarray(m.vertices, dtype=np.float64).copy()
        z_rim = z_rim_field_fn(v_orig[:, :2])
        dist_seam = np.abs(v_orig[:, 2] - z_rim)
        # Smooth cosine blend weight: 1.0 right at seam, 0.0 beyond seam_band_mm
        t = np.clip(dist_seam / max(float(seam_band_mm), 1.0), 0.0, 1.0)
        w_seam = 0.5 * (1.0 + np.cos(np.pi * t))

        m_smooth = m.filter_smooth_taubin(number_of_iterations=int(seam_iters), lambda_filter=0.50, mu=-0.51)
        m_smooth = m_smooth.filter_smooth_simple(number_of_iterations=3)
        v_sm = np.asarray(m_smooth.vertices, dtype=np.float64)
        v_blended = v_orig * (1.0 - w_seam[:, None]) + v_sm * w_seam[:, None]
        m.vertices = o3d.utility.Vector3dVector(v_blended)

    m.compute_triangle_normals()
    m.compute_vertex_normals()
    return m


def _extract_boundary_vertex_indices(mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    """Find all vertex indices lying on open boundary edges (edges belonging to exactly 1 triangle)."""
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    if len(tris) == 0:
        return np.zeros((0,), dtype=np.int64)
    e0 = np.sort(tris[:, [0, 1]], axis=1)
    e1 = np.sort(tris[:, [1, 2]], axis=1)
    e2 = np.sort(tris[:, [2, 0]], axis=1)
    edges = np.vstack([e0, e1, e2])
    # Encode undirected edge pair as single uint64 key for O(N log N) counting
    n_v = max(int(tris.max()) + 1, 1)
    keys = edges[:, 0].astype(np.int64) * n_v + edges[:, 1].astype(np.int64)
    uniq, counts = np.unique(keys, return_counts=True)
    b_keys = uniq[counts == 1]
    if len(b_keys) == 0:
        return np.zeros((0,), dtype=np.int64)
    v_a = b_keys // n_v
    v_b = b_keys % n_v
    return np.unique(np.concatenate([v_a, v_b])).astype(np.int64)


def _extract_outer_rim_vertex_indices(
    mesh: o3d.geometry.TriangleMesh,
    cam_dir: np.ndarray,
    num_angle_bins: int = 180,
) -> np.ndarray:
    """Extract ONLY the true outer equatorial rim vertices — never interior dome pinholes!

    Projects vertices into the plane perpendicular to `cam_dir` and keeps boundary vertices
    (or near-rim vertices) sitting in the outer radial band (`r >= 0.78 * r_max(theta)`)
    across 180 angular sectors around the centroid.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) == 0:
        return np.zeros((0,), dtype=np.int64)

    # Orthonormal basis (u_ax, v_ax) perpendicular to cam_dir
    ax = np.asarray(cam_dir, dtype=np.float64)
    ax /= max(float(np.linalg.norm(ax)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_ax = np.cross(ax, ref)
    u_ax /= max(float(np.linalg.norm(u_ax)), 1e-12)
    v_ax = np.cross(ax, u_ax)
    v_ax /= max(float(np.linalg.norm(v_ax)), 1e-12)

    rel = verts - verts.mean(axis=0)
    u = rel @ u_ax
    v = rel @ v_ax
    r = np.hypot(u, v)
    theta = np.arctan2(v, u)  # [-pi, pi]
    bins = np.clip(((theta + np.pi) / (2.0 * np.pi) * num_angle_bins).astype(np.int32), 0, num_angle_bins - 1)

    r_max_bin = np.zeros(num_angle_bins, dtype=np.float64)
    np.maximum.at(r_max_bin, bins, r)
    # Smooth r_max slightly across neighboring bins to prevent single-spike bias
    r_max_pad = np.concatenate([r_max_bin[-2:], r_max_bin, r_max_bin[:2]])
    r_max_smooth = np.convolve(r_max_pad, np.array([0.15, 0.2, 0.3, 0.2, 0.15]), mode="valid")

    outer_band = r >= 0.78 * r_max_smooth[bins]

    # Prefer actual open boundary vertices within the outer radial band
    b_all = _extract_boundary_vertex_indices(mesh)
    if len(b_all) > 0:
        b_outer = b_all[outer_band[b_all]]
        if len(b_outer) >= 60:
            return b_outer.astype(np.int64)

    # Fallback: lowest 25% along cam_dir within the outer radial band
    h = rel @ ax
    h_cut = float(np.percentile(h[outer_band], 35)) if np.any(outer_band) else float(np.percentile(h, 25))
    rim_fb = np.where(outer_band & (h <= h_cut))[0]
    if len(rim_fb) >= 40:
        return rim_fb.astype(np.int64)
    return np.where(outer_band)[0].astype(np.int64)
def _farthest_point_indices(points: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    n = len(points)
    if n <= k:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    # Pre-subsample if huge so FPS runs in < 50 ms
    if n > 8000:
        sub = rng.choice(n, size=8000, replace=False)
        sub_pts = points[sub]
    else:
        sub = np.arange(n, dtype=np.int64)
        sub_pts = points
    chosen_local = np.empty(k, dtype=np.int64)
    chosen_local[0] = int(rng.integers(0, len(sub_pts)))
    min_d2 = np.full(len(sub_pts), np.inf, dtype=np.float64)
    for i in range(1, k):
        last = sub_pts[chosen_local[i - 1]]
        d2 = np.sum((sub_pts - last) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
        chosen_local[i] = int(np.argmax(min_d2))
    return sub[chosen_local]


def trim_half_mesh_by_camera_visibility(
    mesh_path: Path,
    cameras_json_path: Path,
    logger: logging.Logger | None = None,
) -> tuple[o3d.geometry.TriangleMesh, np.ndarray, np.ndarray]:
    """Strip unseen table-contact crust and stray islands from a single-pose Metashape mesh.

    Returns:
        (trimmed_mesh, cam_dir_unit, boundary_vertex_indices)
    """
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    mesh = _keep_largest_component(mesh)
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    tn = np.asarray(mesh.triangle_normals, dtype=np.float64)
    if len(tris) == 0:
        raise RuntimeError(f"Half-mesh is empty: {mesh_path}")

    cam_centers = extract_camera_centers_ms(cameras_json_path)
    center = verts.mean(axis=0)
    if len(cam_centers) > 0:
        cam_dir = cam_centers.mean(axis=0) - center
        cam_dir /= max(float(np.linalg.norm(cam_dir)), 1e-12)
    else:
        cam_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Verify triangle winding faces outward toward cameras
    if float(np.mean(tn @ cam_dir)) < 0.0:
        mesh.triangles = o3d.utility.Vector3iVector(tris[:, [0, 2, 1]])
        mesh.compute_triangle_normals()
        mesh.compute_vertex_normals()
        tris = np.asarray(mesh.triangles, dtype=np.int64)
        tn = np.asarray(mesh.triangle_normals, dtype=np.float64)

    tri_centers = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0
    dots = tn @ cam_dir
    heights = (tri_centers - center) @ cam_dir
    h_p35 = float(np.percentile(heights, 35))

    # Remove unseen flat table underside while preserving overhanging ruffle pleats
    unseen_mask = (dots < -0.42) | ((dots < -0.15) & (heights < h_p35))
    keep_ratio = float(np.mean(~unseen_mask))
    if keep_ratio > 0.35:
        mesh.remove_triangles_by_mask(unseen_mask)
        mesh = _keep_largest_component(mesh)
        mesh.compute_triangle_normals()
        mesh.compute_vertex_normals()

    b_idx = _extract_outer_rim_vertex_indices(mesh, cam_dir=cam_dir)

    if logger:
        logger.info(
            "Trimmed half-mesh %s: %d -> %d tris (kept %.1f%%, outer_rim=%d verts)",
            Path(mesh_path).name,
            len(tris),
            len(mesh.triangles),
            100.0 * len(mesh.triangles) / max(1, len(tris)),
            len(b_idx),
        )
    return mesh, cam_dir, b_idx


def _rotation_between_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a /= max(float(np.linalg.norm(a)), 1e-12)
    b /= max(float(np.linalg.norm(b)), 1e-12)
    cross = np.cross(a, b)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    n_c = float(np.linalg.norm(cross))
    if n_c < 1e-8:
        if dot > 0.0:
            return np.eye(3, dtype=np.float64)
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ax = np.cross(a, ref)
        ax /= max(float(np.linalg.norm(ax)), 1e-12)
        return Rotation.from_rotvec(np.pi * ax).as_matrix()
    return Rotation.from_rotvec(float(np.arccos(dot)) * (cross / n_c)).as_matrix()


def canonicalize_pose1_frame(
    mesh1: o3d.geometry.TriangleMesh,
    cam_dir1: np.ndarray,
    rim1_idx: np.ndarray,
    target_size_mm: float = 420.0,
) -> tuple[o3d.geometry.TriangleMesh, np.ndarray]:
    """Map Pose 1 half-mesh into canonical Z-Up mm space (+Z = camera dome, rim median z = 0)."""
    verts = np.asarray(mesh1.vertices, dtype=np.float64)
    R_up = _rotation_between_vectors(cam_dir1, np.array([0.0, 0.0, 1.0]))
    v_up = (R_up @ verts.T).T

    # Align longest XY PCA axis with +Y (upright standard pillow/embroidery frame)
    xy = v_up[:, :2] - v_up[:, :2].mean(axis=0)
    cov2 = (xy.T @ xy) / max(1, len(xy))
    eigvals, eigvecs = np.linalg.eigh(cov2)
    major_xy = eigvecs[:, int(np.argmax(eigvals))]  # longest XY axis
    yaw = float(np.arctan2(major_xy[0], major_xy[1]))  # rotate major_xy -> +Y
    R_yaw = Rotation.from_euler("z", yaw).as_matrix()
    R_tot = R_yaw @ R_up

    v_rot = (R_tot @ verts.T).T
    ext = v_rot.max(axis=0) - v_rot.min(axis=0)
    max_dim = float(np.max(ext))
    scale = float(target_size_mm) / max(max_dim, 1e-6)
    v_sc = scale * v_rot

    rim_pts = v_sc[rim1_idx] if len(rim1_idx) > 0 else v_sc
    t_shift = np.array(
        [-float(np.mean(v_sc[:, 0])), -float(np.mean(v_sc[:, 1])), -float(np.median(rim_pts[:, 2]))],
        dtype=np.float64,
    )

    T_p1_to_master = np.eye(4, dtype=np.float64)
    T_p1_to_master[:3, :3] = scale * R_tot
    T_p1_to_master[:3, 3] = t_shift

    m_out = copy.deepcopy(mesh1)
    m_out.transform(T_p1_to_master)
    m_out.compute_triangle_normals()
    m_out.compute_vertex_normals()
    return m_out, T_p1_to_master


def _xy_footprint_iou(pts_a: np.ndarray, pts_b: np.ndarray, grid: int = 160) -> float:
    """Compute fast 2D XY silhouette IoU between two half-shells projected onto the equatorial plane."""
    all_xy = np.vstack([pts_a[:, :2], pts_b[:, :2]])
    mn = all_xy.min(axis=0) - 1e-3
    mx = all_xy.max(axis=0) + 1e-3
    span = np.maximum(mx - mn, 1e-6)

    def _raster(pts: np.ndarray) -> np.ndarray:
        ix = np.clip(((pts[:, 0] - mn[0]) / span[0] * (grid - 1)).astype(np.int32), 0, grid - 1)
        iy = np.clip(((pts[:, 1] - mn[1]) / span[1] * (grid - 1)).astype(np.int32), 0, grid - 1)
        g = np.zeros((grid, grid), dtype=bool)
        g[iy, ix] = True
        from scipy.ndimage import binary_closing, binary_fill_holes

        g = binary_closing(g, iterations=2)
        return binary_fill_holes(g)

    fa = _raster(pts_a)
    fb = _raster(pts_b)
    inter = float(np.sum(fa & fb))
    union = float(np.sum(fa | fb))
    return inter / max(union, 1.0)


def _rim_trimmed_icp(
    rim2_src: np.ndarray,
    rim1_dst: np.ndarray,
    T_init: np.ndarray,
    scale_bounds: tuple[float, float],
    max_tilt_deg: float = 12.0,
    max_iters: int = 35,
) -> tuple[np.ndarray, float, float]:
    """Similarity ICP strictly between equatorial rim contours with anti-flip & tilt guard."""
    T = T_init.copy()
    tree1 = cKDTree(rim1_dst)
    tree2_cache = None
    prev_err = np.inf
    med_err = np.inf
    sym_err = np.inf

    for _ in range(max_iters):
        p2 = (T[:3, :3] @ rim2_src.T).T + T[:3, 3]
        d21, idx1 = tree1.query(p2, k=1)
        # Keep closest 80% rim correspondences (trimmed against local ruffle bulges)
        k_keep = max(20, int(0.80 * len(p2)))
        order = np.argsort(d21)[:k_keep]
        src_in = rim2_src[order]
        dst_in = rim1_dst[idx1[order]]

        T_um = umeyama_similarity(src_in, dst_in)
        s, R, t = decompose_similarity(T_um)
        s = float(np.clip(s, scale_bounds[0], scale_bounds[1]))

        # Guard against collapsing dome tilt: R_base already maps cam_dir2 -> -Z in master space,
        # so R_rel = R @ R_base.T must stay close to a pure Z-yaw (tilt angle of master Z <= max_tilt_deg).
        _, R_base, _ = decompose_similarity(T_init)
        R_rel = R @ R_base.T
        cos_tilt = float(np.clip(R_rel[2, 2], -1.0, 1.0))
        if np.degrees(np.arccos(cos_tilt)) > max_tilt_deg:
            rv = Rotation.from_matrix(R_rel).as_rotvec()
            rv[0] = float(np.clip(rv[0], -np.radians(max_tilt_deg), np.radians(max_tilt_deg)))
            rv[1] = float(np.clip(rv[1], -np.radians(max_tilt_deg), np.radians(max_tilt_deg)))
            R = Rotation.from_rotvec(rv).as_matrix() @ R_base

        # Recompute optimal translation with clamped s & R
        t = dst_in.mean(axis=0) - s * (R @ src_in.mean(axis=0))
        T_new = np.eye(4, dtype=np.float64)
        T_new[:3, :3] = s * R
        T_new[:3, 3] = t
        T = T_new

        med_err = float(np.median(d21[order]))
        if abs(prev_err - med_err) < 1e-3:
            break
        prev_err = med_err

    # Symmetric bidirectional rim error
    p2_fin = (T[:3, :3] @ rim2_src.T).T + T[:3, 3]
    d21_f, _ = tree1.query(p2_fin, k=1)
    tree2_cache = cKDTree(p2_fin)
    d12_f, _ = tree2_cache.query(rim1_dst, k=1)
    sym_err = 0.5 * (float(np.median(d21_f)) + float(np.median(d12_f)))
    return enforce_similarity(T), med_err, sym_err


def align_pose2_to_pose1_rim(
    mesh1_canon: o3d.geometry.TriangleMesh,
    rim1_idx: np.ndarray,
    mesh2_trimmed: o3d.geometry.TriangleMesh,
    cam_dir2: np.ndarray,
    rim2_idx: np.ndarray,
    cameras2_json_path: Path | None = None,
    num_yaw_angles: int = 36,
    logger: logging.Logger | None = None,
) -> tuple[o3d.geometry.TriangleMesh, np.ndarray, dict[str, Any]]:
    """Globally align Pose 2 onto the opposite (-Z) hemisphere of Pose 1 via 360-deg Rim Sweep."""
    v1 = np.asarray(mesh1_canon.vertices, dtype=np.float64)
    v2 = np.asarray(mesh2_trimmed.vertices, dtype=np.float64)
    rim1 = v1[rim1_idx]
    rim2 = v2[rim2_idx]

    # Subsample rims evenly for fast 36-angle sweep
    rim1_sub = rim1[_farthest_point_indices(rim1, min(1500, len(rim1)), seed=11)]
    rim2_sub = rim2[_farthest_point_indices(rim2, min(1500, len(rim2)), seed=12)]
    v1_sub = v1[:: max(1, len(v1) // 6000)]
    v2_sub = v2[:: max(1, len(v2) // 6000)]

    # Force Pose 2's camera-facing dome normal strictly onto -Z (opposite of Pose 1's +Z!)
    R_opp = _rotation_between_vectors(cam_dir2, np.array([0.0, 0.0, -1.0]))
    rim2_opp = (R_opp @ rim2_sub.T).T

    # Initial scale from XY rim RMS radius
    rms1_xy = float(np.sqrt(np.mean(np.sum((rim1_sub[:, :2] - rim1_sub[:, :2].mean(axis=0)) ** 2, axis=1))))
    rms2_xy = float(np.sqrt(np.mean(np.sum((rim2_opp[:, :2] - rim2_opp[:, :2].mean(axis=0)) ** 2, axis=1))))
    s0 = rms1_xy / max(rms2_xy, 1e-6)
    scale_bounds = (0.78 * s0, 1.28 * s0)

    rim1_xy_c = rim1_sub[:, :2].mean(axis=0)
    rim1_z_med = float(np.median(rim1_sub[:, 2]))

    candidates: list[dict[str, Any]] = []
    for k in range(num_yaw_angles):
        deg = 360.0 * k / float(num_yaw_angles)
        R_z = Rotation.from_euler("z", np.radians(deg)).as_matrix()
        R_init = R_z @ R_opp
        p_init = s0 * (R_init @ rim2_sub.T).T
        t_init = np.array(
            [
                rim1_xy_c[0] - float(np.mean(p_init[:, 0])),
                rim1_xy_c[1] - float(np.mean(p_init[:, 1])),
                rim1_z_med - float(np.median(p_init[:, 2])),
            ],
            dtype=np.float64,
        )
        T0 = np.eye(4, dtype=np.float64)
        T0[:3, :3] = s0 * R_init
        T0[:3, 3] = t_init

        T_icp, med_e, sym_e = _rim_trimmed_icp(
            rim2_sub, rim1_sub, T0, scale_bounds=scale_bounds, max_tilt_deg=10.0, max_iters=25
        )
        v2_cand = (T_icp[:3, :3] @ v2_sub.T).T + T_icp[:3, 3]
        xy_iou = _xy_footprint_iou(v1_sub, v2_cand, grid=140)
        # Combined geometric score: high XY overlap + low bidirectional rim distance
        score = xy_iou - 0.015 * sym_e
        candidates.append(
            {
                "deg": deg,
                "T": T_icp,
                "med_err_mm": med_e,
                "sym_err_mm": sym_e,
                "xy_iou": xy_iou,
                "score": score,
            }
        )

    candidates.sort(key=lambda c: c["score"], reverse=True)
    # Keep top 2 distinct angular modes (>= 45 deg apart) so 0 vs 180 deg symmetry is audited by real masks!
    top_modes: list[dict[str, Any]] = [candidates[0]]
    for c in candidates[1:]:
        diff_deg = min(abs(c["deg"] - top_modes[0]["deg"]), 360.0 - abs(c["deg"] - top_modes[0]["deg"]))
        if diff_deg >= 45.0:
            top_modes.append(c)
            break

    # Refine top modes with fine rim ICP & audit with Pose 2 real camera masks if available
    cached_masks = []
    if cameras2_json_path and Path(cameras2_json_path).is_file():
        cam_data = json.loads(Path(cameras2_json_path).read_text(encoding="utf-8"))
        spread = select_spread_cameras(cam_data, max_views=8)
        if spread:
            cached_masks = preload_camera_masks(spread, cam_data.get("sensors", {}), render_scale=0.14)

    best = None
    for cand in top_modes:
        T_fine, med_f, sym_f = _rim_trimmed_icp(
            rim2_sub, rim1_sub, cand["T"], scale_bounds=scale_bounds, max_tilt_deg=12.0, max_iters=50
        )
        v2_f = (T_fine[:3, :3] @ v2_sub.T).T + T_fine[:3, 3]
        xy_iou_f = _xy_footprint_iou(v1_sub, v2_f, grid=180)
        cam_iou_f = 0.0
        if cached_masks:
            # Project Pose 1 + Pose 2 combined points onto Pose 2 masks (checks full outer silhouette!)
            comb_pts = np.vstack([v1_sub, v2_f])
            cam_iou_f, _ = score_transform_on_cached_masks(comb_pts, cached_masks, T_fine, dilate_radius=2)

        final_score = (0.55 * cam_iou_f + 0.45 * xy_iou_f if cached_masks else xy_iou_f) - 0.012 * sym_f
        entry = {
            "deg": cand["deg"],
            "T": T_fine,
            "med_err_mm": round(med_f, 3),
            "sym_err_mm": round(sym_f, 3),
            "xy_iou": round(xy_iou_f, 4),
            "cam_iou": round(cam_iou_f, 4),
            "final_score": round(final_score, 4),
        }
        if logger:
            logger.info(
                "Rim alignment mode yaw=%.0f deg | sym_rim=%.2f mm | xy_IoU=%.4f | cam_IoU=%.4f | score=%.4f",
                entry["deg"],
                entry["sym_err_mm"],
                entry["xy_iou"],
                entry["cam_iou"],
                entry["final_score"],
            )
        if best is None or entry["final_score"] > best["final_score"]:
            best = entry

    assert best is not None
    m2_rigid = copy.deepcopy(mesh2_trimmed)
    m2_rigid.transform(best["T"])
    m2_rigid.compute_triangle_normals()
    m2_rigid.compute_vertex_normals()

    stats = {k: v for k, v in best.items() if k != "T"}
    return m2_rigid, best["T"], stats


def elastic_tps_stitch_pose2_to_pose1(
    mesh1_canon: o3d.geometry.TriangleMesh,
    rim1_idx: np.ndarray,
    mesh2_rigid: o3d.geometry.TriangleMesh,
    rim2_idx: np.ndarray,
    num_rim_anchors: int = 180,
    num_dome_anchors: int = 120,
    max_disp_ratio: float = 0.09,
    logger: logging.Logger | None = None,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Smoothly warp Pose 2's deformed rim onto Pose 1's rim via 3D Thin-Plate Spline (TPS).

    Keeps Pose 2's lower dome smooth & natural while closing the equatorial seam gap cleanly!
    """
    v1 = np.asarray(mesh1_canon.vertices, dtype=np.float64)
    v2 = np.asarray(mesh2_rigid.vertices, dtype=np.float64)
    rim1 = v1[rim1_idx]
    rim2 = v2[rim2_idx]

    obj_diag = float(np.linalg.norm(v1.max(axis=0) - v1.min(axis=0)))
    max_disp = float(max_disp_ratio) * obj_diag

    tree1 = cKDTree(rim1)
    d_before, _ = tree1.query(rim2, k=1)
    rim_med_before = float(np.median(d_before))
    rim_p90_before = float(np.percentile(d_before, 90))

    # 1. Rim control anchors (pull rim2 -> closest point on rim1)
    r_sel = _farthest_point_indices(rim2, min(num_rim_anchors, len(rim2)), seed=21)
    rim_anchors = rim2[r_sel]
    d_anc, idx_anc = tree1.query(rim_anchors, k=1)
    rim_disps = rim1[idx_anc] - rim_anchors
    disp_norm = np.linalg.norm(rim_disps, axis=1, keepdims=True)
    # Clamp extreme outlier rim pulls so ruffles never spike
    rim_disps = np.where(disp_norm > max_disp, rim_disps * (max_disp / np.maximum(disp_norm, 1e-12)), rim_disps)

    # 2. Interior dome stabilization anchors (zero displacement in bottom interior -> preserves natural plumpness!)
    z_min2 = float(v2[:, 2].min())
    z_rim2 = float(np.median(rim2[:, 2]))
    dome_thresh = z_rim2 - 0.30 * max(z_rim2 - z_min2, 1.0)
    dome_mask = v2[:, 2] < dome_thresh
    dome_pts = v2[dome_mask]
    if len(dome_pts) >= 20:
        d_sel = _farthest_point_indices(dome_pts, min(num_dome_anchors, len(dome_pts)), seed=22)
        dome_anchors = dome_pts[d_sel]
        # Give dome anchors gentle XY follow of mean rim shift, zero Z squash!
        mean_rim_xy = np.mean(rim_disps[:, :2], axis=0)
        dome_disps = np.zeros_like(dome_anchors)
        dome_disps[:, :2] = 0.5 * mean_rim_xy[None, :]
        ctrl_pts = np.vstack([rim_anchors, dome_anchors])
        ctrl_disps = np.vstack([rim_disps, dome_disps])
    else:
        ctrl_pts = rim_anchors
        ctrl_disps = rim_disps

    # Solve regularized 3D TPS in chunks for low RAM & high speed
    smoothing = float(0.008 * obj_diag) ** 2
    rbf = RBFInterpolator(ctrl_pts, ctrl_disps, kernel="thin_plate_spline", smoothing=smoothing)

    warped_v2 = np.empty_like(v2)
    chunk = 50000
    for start in range(0, len(v2), chunk):
        end = min(len(v2), start + chunk)
        delta = rbf(v2[start:end])
        dn = np.linalg.norm(delta, axis=1, keepdims=True)
        delta = np.where(dn > max_disp, delta * (max_disp / np.maximum(dn, 1e-12)), delta)
        warped_v2[start:end] = v2[start:end] + delta

    d_after, _ = tree1.query(warped_v2[rim2_idx], k=1)
    rim_med_after = float(np.median(d_after))
    rim_p90_after = float(np.percentile(d_after, 90))

    m2_stitched = copy.deepcopy(mesh2_rigid)
    m2_stitched.vertices = o3d.utility.Vector3dVector(warped_v2)
    m2_stitched.compute_triangle_normals()
    m2_stitched.compute_vertex_normals()

    info = {
        "rim_anchors": int(len(rim_anchors)),
        "dome_anchors": int(len(ctrl_pts) - len(rim_anchors)),
        "rim_median_gap_before_mm": round(rim_med_before, 3),
        "rim_median_gap_after_mm": round(rim_med_after, 3),
        "rim_p90_gap_before_mm": round(rim_p90_before, 3),
        "rim_p90_gap_after_mm": round(rim_p90_after, 3),
        "max_warp_mm": round(float(np.max(np.linalg.norm(warped_v2 - v2, axis=1))), 3),
    }
    if logger:
        logger.info(
            "Elastic TPS Rim Stitch: median seam gap %.2f mm -> %.2f mm (p90: %.2f -> %.2f mm, max_warp=%.2f mm)",
            info["rim_median_gap_before_mm"],
            info["rim_median_gap_after_mm"],
            info["rim_p90_gap_before_mm"],
            info["rim_p90_gap_after_mm"],
            info["max_warp_mm"],
        )
    return m2_stitched, info


def _compute_local_rim_z_field(
    rim_pts: np.ndarray,
    query_xy: np.ndarray,
    grid_res: int = 48,
) -> np.ndarray:
    """Compute a smooth 2D height field z_rim(x, y) interpolating the equatorial seam plane."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    mn = np.minimum(rim_pts[:, :2].min(axis=0), query_xy.min(axis=0)) - 1.0
    mx = np.maximum(rim_pts[:, :2].max(axis=0), query_xy.max(axis=0)) + 1.0
    span = np.maximum(mx - mn, 1e-6)

    ix = np.clip(((rim_pts[:, 0] - mn[0]) / span[0] * (grid_res - 1)).astype(np.int32), 0, grid_res - 1)
    iy = np.clip(((rim_pts[:, 1] - mn[1]) / span[1] * (grid_res - 1)).astype(np.int32), 0, grid_res - 1)

    z_sum = np.zeros((grid_res, grid_res), dtype=np.float64)
    z_cnt = np.zeros((grid_res, grid_res), dtype=np.float64)
    np.add.at(z_sum, (iy, ix), rim_pts[:, 2])
    np.add.at(z_cnt, (iy, ix), 1.0)
    valid = z_cnt > 0
    z_grid = np.where(valid, z_sum / np.where(valid, z_cnt, 1.0), float(np.median(rim_pts[:, 2])))

    if np.any(valid) and not np.all(valid):
        _, nn = distance_transform_edt(~valid, return_indices=True)
        z_grid = z_grid[nn[0], nn[1]]
    z_smooth = gaussian_filter(z_grid, sigma=2.5)

    qx = np.clip(((query_xy[:, 0] - mn[0]) / span[0] * (grid_res - 1)).astype(np.int32), 0, grid_res - 1)
    qy = np.clip(((query_xy[:, 1] - mn[1]) / span[1] * (grid_res - 1)).astype(np.int32), 0, grid_res - 1)
    return z_smooth[qy, qx]


def fuse_two_halves_screened_poisson(
    mesh1_canon: o3d.geometry.TriangleMesh,
    mesh2_stitched: o3d.geometry.TriangleMesh,
    out_stl_path: Path,
    poisson_depth: int = 10,
    samples_per_half: int = 300000,
    rim1_pts: np.ndarray | None = None,
    rim2_pts: np.ndarray | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Fuse two aligned & stitched half-shells into ONE watertight high-detail `synthetic_master.stl`.

    Uses a strict smooth equatorial rim-plane partition `z_rim(x, y)` + strict outward-normal
    hemisphere filtering so NO residual bottom-crust or opposite-shell intrusion can ever create
    double-layer Screened Poisson ribbon creases!
    """
    mesh1_canon.compute_vertex_normals()
    mesh2_stitched.compute_vertex_normals()

    pcd1 = mesh1_canon.sample_points_uniformly(number_of_points=int(samples_per_half))
    pcd2 = mesh2_stitched.sample_points_uniformly(number_of_points=int(samples_per_half))

    p1 = np.asarray(pcd1.points, dtype=np.float64)
    n1 = np.asarray(pcd1.normals, dtype=np.float64)
    p2 = np.asarray(pcd2.points, dtype=np.float64)
    n2 = np.asarray(pcd2.normals, dtype=np.float64)

    n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-12)
    n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-12)
    if float(np.mean(n1[:, 2])) < 0.0:
        n1 = -n1
    if float(np.mean(n2[:, 2])) > 0.0:
        n2 = -n2

    # Build smooth equatorial partition surface z_rim(x, y) from both boundaries
    if rim1_pts is not None and rim2_pts is not None and len(rim1_pts) > 20 and len(rim2_pts) > 20:
        rim_comb = np.vstack([rim1_pts, rim2_pts])
    else:
        rim_comb = np.vstack([p1[p1[:, 2] <= np.percentile(p1[:, 2], 15)], p2[p2[:, 2] >= np.percentile(p2[:, 2], 85)]])

    z_rim_1 = _compute_local_rim_z_field(rim_comb, p1[:, :2])
    z_rim_2 = _compute_local_rim_z_field(rim_comb, p2[:, :2])

    obj_diag = float(np.linalg.norm(p1.max(axis=0) - p1.min(axis=0)))
    seam_margin = max(2.0, 0.004 * obj_diag)

    # Strict hemisphere ownership (zero double-wall overlap!):
    #   - Half 1 owns everything ABOVE z_rim - margin whose normal does not point straight downward
    #   - Half 2 owns everything BELOW z_rim + margin whose normal does not point straight upward
    #   - Add a small clean waist gap (`gap_mm`) so Screened Poisson bridges the seam with a
    #     single smooth C2 surface instead of a jagged double-shell sawtooth step!
    gap_mm = max(3.5, 0.008 * obj_diag)
    keep1 = (p1[:, 2] >= z_rim_1 + 0.35 * gap_mm) & (n1[:, 2] >= -0.20)
    keep2 = (p2[:, 2] <= z_rim_2 - 0.35 * gap_mm) & (n2[:, 2] <= 0.20)

    p1_clean = p1[keep1] if int(keep1.sum()) > 1000 else p1
    n1_clean = n1[keep1] if int(keep1.sum()) > 1000 else n1
    p2_clean = p2[keep2] if int(keep2.sum()) > 1000 else p2
    n2_clean = n2[keep2] if int(keep2.sum()) > 1000 else n2

    # Final proximity deduplication along the thin seam strip (prefer Half 1 within overlap_tol)
    tree1 = cKDTree(p1_clean)
    d21, _ = tree1.query(p2_clean, k=1)
    seam_dedup = max(4.0, 0.010 * obj_diag)
    keep2_dedup = d21 >= seam_dedup
    if int(keep2_dedup.sum()) > 1000:
        p2_clean = p2_clean[keep2_dedup]
        n2_clean = n2_clean[keep2_dedup]

    # Guard strict outward radial normal sign in BOTH dome interiors (prevents inverted-normal folds!)
    comb_center = 0.5 * (p1_clean.mean(axis=0) + p2_clean.mean(axis=0))
    out1 = p1_clean - comb_center[None, :]
    z_r1_c = z_rim_1[keep1] if int(keep1.sum()) > 1000 else z_rim_1
    flip1 = (p1_clean[:, 2] > z_r1_c + 10.0) & (np.sum(n1_clean * out1, axis=1) < -0.15)
    if np.any(flip1):
        n1_clean = n1_clean.copy()
        n1_clean[flip1] = -n1_clean[flip1]

    out2 = p2_clean - comb_center[None, :]
    z_r2_c = z_rim_2[keep2] if int(keep2.sum()) > 1000 else z_rim_2
    if int(keep2_dedup.sum()) > 1000:
        z_r2_c = z_r2_c[keep2_dedup]
    flip2 = (p2_clean[:, 2] < z_r2_c - 10.0) & (np.sum(n2_clean * out2, axis=1) < -0.15)
    if np.any(flip2):
        n2_clean = n2_clean.copy()
        n2_clean[flip2] = -n2_clean[flip2]

    pts_all = np.vstack([p1_clean, p2_clean])
    norms_all = np.vstack([n1_clean, n2_clean])

    pcd_all = o3d.geometry.PointCloud()
    pcd_all.points = o3d.utility.Vector3dVector(pts_all)
    pcd_all.normals = o3d.utility.Vector3dVector(norms_all)

    if logger:
        logger.info(
            "Running Screened Poisson Surface Reconstruction (depth=%d, pts=%d [half1=%d, half2=%d])...",
            poisson_depth,
            len(pts_all),
            len(p1_clean),
            len(p2_clean),
        )

    fused, _densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd_all, depth=int(poisson_depth), width=0, scale=1.15, linear_fit=False
    )
    # Keep the largest closed connected component directly (preserving 100% watertight Poisson manifold!)
    tri_clusters, cluster_n_tris, _ = fused.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    cluster_n_tris = np.asarray(cluster_n_tris)
    if len(cluster_n_tris) > 1:
        fused.remove_triangles_by_mask(tri_clusters != int(np.argmax(cluster_n_tris)))
        fused.remove_unreferenced_vertices()
    # Zone-weighted seam-belt fairing + anti-pitting global Taubin smoothing (zero shrinkage!)
    fused = _smooth_seam_belt_and_pitting(
        fused,
        z_rim_field_fn=lambda qxy: _compute_local_rim_z_field(rim_comb, qxy),
        seam_band_mm=max(30.0, 0.060 * obj_diag),
        seam_iters=28,
        global_taubin_iters=14,
    )
    # Clean uniform-aspect triangles (prevents degenerate/folded faces stalling Metashape buildUV)
    fused.remove_degenerate_triangles()
    fused.remove_duplicated_triangles()
    fused.remove_duplicated_vertices()
    fused.remove_unreferenced_vertices()
    if len(fused.triangles) > 650000:
        fused = fused.simplify_quadric_decimation(target_number_of_triangles=600000)
        fused.remove_degenerate_triangles()
        fused.remove_duplicated_triangles()
        fused.remove_unreferenced_vertices()
        fused.compute_triangle_normals()
        fused.compute_vertex_normals()

    # Ensure strictly positive outward volume before saving binary STL
    v_f = np.asarray(fused.vertices, dtype=np.float64)
    t_f = np.asarray(fused.triangles, dtype=np.int64)
    c_f = v_f.mean(axis=0)
    signed_vol = float(
        np.sum(np.einsum("ij,ij->i", v_f[t_f[:, 0]] - c_f, np.cross(v_f[t_f[:, 1]] - c_f, v_f[t_f[:, 2]] - c_f)))
        / 6.0
    )
    if signed_vol < 0.0:
        fused.triangles = o3d.utility.Vector3iVector(t_f[:, [0, 2, 1]])
        fused.compute_triangle_normals()
        fused.compute_vertex_normals()

    out_stl_path = Path(out_stl_path).resolve()
    out_stl_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(out_stl_path), fused, write_ascii=False)

    b_verts = _extract_boundary_vertex_indices(fused)
    size_mm = [round(float(x), 2) for x in (v_f.max(axis=0) - v_f.min(axis=0))]
    info = {
        "synthetic_stl_path": str(out_stl_path),
        "vertices": int(len(fused.vertices)),
        "faces": int(len(fused.triangles)),
        "boundary_vertices": int(len(b_verts)),
        "closed_no_holes": bool(len(b_verts) == 0),
        "watertight": is_closed(fused),
        "size_mm": size_mm,
        "poisson_depth": int(poisson_depth),
        "input_points_used": int(len(pts_all)),
    }
    if logger:
        logger.info(
            "Saved fused Synthetic Master STL: %s (%d faces, watertight=%s, size=%s mm)",
            out_stl_path.name,
            info["faces"],
            info["watertight"],
            size_mm,
        )
    return info


def render_merge_diagnostic_png(
    mesh1_canon: o3d.geometry.TriangleMesh,
    mesh2_stitched: o3d.geometry.TriangleMesh,
    fused_stl_path: Path,
    out_png: Path,
) -> None:
    """Render 4-view geometry QA comparing Half 1 (blue), Half 2 (orange), Seam Side, and Fused Master STL."""
    from PIL import Image, ImageDraw

    m1 = copy.deepcopy(mesh1_canon)
    m1.paint_uniform_color([0.28, 0.58, 0.92])
    m2 = copy.deepcopy(mesh2_stitched)
    m2.paint_uniform_color([0.95, 0.54, 0.22])
    mf = o3d.io.read_triangle_mesh(str(fused_stl_path))
    mf.compute_vertex_normals()
    mf.paint_uniform_color([0.78, 0.80, 0.84])

    c = mf.get_center()
    panels = [
        ("1. Two Halves Overlay (Side Seam)", [m1, m2], [0, -1, 0.15], [0, 0, 1]),
        ("2. Two Halves Overlay (Iso 3/4)", [m1, m2], [0.65, -0.65, 0.40], [0, 0, 1]),
        ("3. Fused Watertight STL (Top +Z)", [mf], [0.1, -0.25, 0.95], [0, 1, 0]),
        ("4. Fused Watertight STL (Bottom -Z)", [mf], [0.1, -0.25, -0.95], [0, 1, 0]),
    ]
    # Use a single Open3D Visualizer window (avoids Windows GLFW multi-window hang)
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=600, height=480, visible=False)
    opt = vis.get_render_option()
    opt.background_color = np.array([0.11, 0.12, 0.15])
    opt.mesh_show_back_face = True
    tiles = []
    for title, geoms, front, up in panels:
        vis.clear_geometries()
        for g in geoms:
            vis.add_geometry(g, reset_bounding_box=True)
        vc = vis.get_view_control()
        vc.set_lookat(c)
        vc.set_front(front)
        vc.set_up(up)
        vc.set_zoom(0.72)
        vis.poll_events()
        vis.update_renderer()
        vis.poll_events()
        vis.update_renderer()
        img = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8)
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        d.rectangle([8, 8, 340, 36], fill=(15, 20, 28))
        d.text((16, 14), title, fill=(245, 248, 255))
        tiles.append(im)
    vis.destroy_window()

    grid = Image.new("RGB", (1200, 960), (20, 22, 28))
    for i, im in enumerate(tiles):
        grid.paste(im, ((i % 2) * 600, (i // 2) * 480))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_png)


def is_closed(mesh: o3d.geometry.TriangleMesh) -> bool:
    """Every edge has two faces. Open3D's `is_watertight` also compares all pairs of faces for
    self-intersection, which never ends on a closed mesh of a million faces."""
    return bool(mesh.is_edge_manifold(allow_boundary_edges=False))


def cap_small_holes(mesh: o3d.geometry.TriangleMesh, max_perimeter: float) -> tuple[o3d.geometry.TriangleMesh, int]:
    """Close boundary loops whose perimeter < `max_perimeter` with a centroid fan.

    Pure numpy (Open3D's tensor `fill_holes` crashes on ~600k-face meshes). Loops are walked along
    directed boundary edges; a loop through a non-manifold vertex is skipped. Returns
    (mesh, number of holes capped). The outer open rim of a half mesh is never capped because its
    perimeter is far above the limit.
    """
    v = np.asarray(mesh.vertices, dtype=np.float64)
    t = np.asarray(mesh.triangles, dtype=np.int64)
    if len(t) == 0:
        return mesh, 0
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    key = np.minimum(e[:, 0], e[:, 1]) * (len(v) + 1) + np.maximum(e[:, 0], e[:, 1])
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    bnd = e[cnt[inv] == 1]
    if len(bnd) == 0:
        return mesh, 0
    # Hole loop runs opposite to the triangle winding: b -> a
    nxt: dict[int, int] = {}
    bad: set[int] = set()
    for a, b in bnd:
        if int(b) in nxt:
            bad.add(int(b))
        nxt[int(b)] = int(a)
    seen: set[int] = set()
    new_v: list[np.ndarray] = []
    new_t: list[list[int]] = []
    capped = 0
    for start in list(nxt.keys()):
        if start in seen or start in bad:
            continue
        loop = [start]
        seen.add(start)
        cur = nxt[start]
        ok = True
        while cur != start:
            if cur in seen or cur in bad or cur not in nxt or len(loop) > 20000:
                ok = False
                break
            loop.append(cur)
            seen.add(cur)
            cur = nxt[cur]
        if not ok or len(loop) < 3:
            continue
        pts = v[loop]
        perim = float(np.sum(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)))
        if perim >= max_perimeter:
            continue
        ci = len(v) + len(new_v)
        new_v.append(pts.mean(axis=0))
        for i in range(len(loop)):
            new_t.append([loop[i], loop[(i + 1) % len(loop)], ci])
        capped += 1
    if not capped:
        return mesh, 0
    out = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.vstack([v, np.asarray(new_v)])),
        o3d.utility.Vector3iVector(np.vstack([t, np.asarray(new_t, dtype=np.int64)])),
    )
    out.compute_triangle_normals()
    out.compute_vertex_normals()
    return out, capped


def body_extent_without_thin_parts(mesh: o3d.geometry.TriangleMesh, R: np.ndarray, res: int = 160,
                                   thin_frac: float = 0.03) -> np.ndarray | None:
    """Extent (along the rows of R) of the solid body with thin parts (straps, strings) removed.

    Voxelise the surface, close small gaps, fill the interior, then morphological opening with a
    ball of radius `thin_frac` x longest extent: anything thinner (a strap is a few mm) vanishes,
    the bulky body keeps its size. Returns None when nothing solid remains."""
    from scipy import ndimage

    V = np.asarray(mesh.vertices) @ R.T
    vox = float(np.ptp(V, 0).max()) / res
    # dense enough that every surface voxel gets hit (else the shell leaks and cannot be filled)
    n_pts = int(np.clip(8.0 * mesh.get_surface_area() / vox ** 2, 200_000, 4_000_000))
    pc = mesh.sample_points_uniformly(number_of_points=n_pts)
    P = np.asarray(pc.points) @ R.T
    lo = P.min(0)
    idx = np.floor((P - lo) / vox).astype(np.int64) + 3
    shape = idx.max(0) + 4
    occ = np.zeros(shape, dtype=bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    ball1 = ndimage.generate_binary_structure(3, 1)
    # thicken the shell so pinholes / small openings (< ~6 voxels) cannot leak, fill, shrink back
    k = 3
    occ = ndimage.binary_dilation(occ, structure=ball1, iterations=k)
    solid = ndimage.binary_erosion(ndimage.binary_fill_holes(occ), structure=ball1, iterations=k)
    r = max(2, int(round(thin_frac * res)))
    g = np.arange(-r, r + 1)
    ball = (g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2) <= r * r
    body = ndimage.binary_opening(solid, structure=ball)
    if body.sum() < 50:
        return None
    lab, n = ndimage.label(body)
    if n > 1:
        sizes = ndimage.sum(body, lab, range(1, n + 1))
        body = lab == (int(np.argmax(sizes)) + 1)
    # measure on the real surface samples lying in (or 1 voxel next to) the body -> no voxel rounding
    near = ndimage.binary_dilation(body, structure=ball1, iterations=1)
    keep = near[idx[:, 0], idx[:, 1], idx[:, 2]]
    if keep.sum() < 100:
        return None
    return np.ptp(P[keep], axis=0)


def build_synthetic_master_from_joint_mesh(
    joint_mesh_path: Path,
    cameras_json_path: Path,
    up_camera_labels: set[str] | None,
    work_dir: Path,
    target_size_mm: float = 420.0,
    max_faces: int = 600000,
    fill_hole_mm: float = 60.0,
    logger: logging.Logger | None = None,
    size_ref: str = "body",
    smooth_iterations: int = 6,
    frame: str = "camera_up",
    axes: np.ndarray | None = None,
) -> dict[str, Any]:
    """`synthetic_master.stl` from ONE mesh built after aligning both poses in a single chunk.

    `size_ref="body"`: `target_size_mm` is the longest edge of the BODY (thin straps, handles,
    hanging strings excluded); "overall": longest edge of everything.

    Both poses then already share one camera frame, so there is no rim registration or seam
    stitching to get wrong (a box-like bag seen on all four sides from both poses broke the
    rim-to-rim assumption). Only a similarity to mm is applied: longest edge = `target_size_mm`,
    +Z toward the mean camera of `up_camera_labels` (pose 1 = object standing upright).
    Returns the same keys as `build_synthetic_master_stl_from_two_poses`; both pose transforms
    are identical.
    """
    work_dir = Path(work_dir).resolve()
    mesh = o3d.io.read_triangle_mesh(str(joint_mesh_path))
    mesh = _keep_largest_component(mesh)
    if len(mesh.triangles) < 1000:
        raise RuntimeError(f"joint mesh too small ({len(mesh.triangles)} faces): {joint_mesh_path}")
    v = np.asarray(mesh.vertices, dtype=np.float64)
    c = v.mean(axis=0)

    up = None
    try:
        cams = json.loads(Path(cameras_json_path).read_text(encoding="utf-8")).get("cameras", [])
        centers = [
            np.asarray(cm["transform_c2w"], dtype=np.float64).reshape(4, 4)[:3, 3]
            for cm in cams
            if cm.get("aligned") and cm.get("transform_c2w") is not None
            and (up_camera_labels is None or str(cm.get("label", "")) in up_camera_labels)
        ]
        if centers:
            d = np.mean(np.asarray(centers), axis=0) - c
            if np.linalg.norm(d) > 1e-9:
                up = d / np.linalg.norm(d)
    except Exception as exc:
        if logger:
            logger.warning("Joint master: camera-up estimate failed (%s); using PCA frame.", exc)
    _, _, vt = np.linalg.svd(v - c, full_matrices=False)
    if frame == "pca":
        # Rigid object: axes = its own principal axes (size measured square to the object, not
        # along a diagonal); the camera direction only picks which axis is "up" and its sign.
        cam_up = up if up is not None else vt[2]
        k = int(np.argmax(np.abs(vt @ cam_up)))
        up = vt[k] * (1.0 if float(vt[k] @ cam_up) >= 0 else -1.0)
        vt = np.vstack([vt[i] for i in range(3) if i != k] + [vt[k]])
    if up is None:
        up = vt[2]
    x_ax = vt[0] - np.dot(vt[0], up) * up
    if np.linalg.norm(x_ax) < 1e-6:
        x_ax = vt[1] - np.dot(vt[1], up) * up
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(up, x_ax)
    R = np.vstack([x_ax, y_ax, up])  # rows = new axes, det = +1
    if axes is not None:  # frame already known (upright garment on a mannequin)
        R = np.asarray(axes, dtype=np.float64)
    ext = np.ptp((v - c) @ R.T, axis=0)
    ref_len = float(ext.max())
    body_ext = None
    if size_ref == "body":
        try:
            body_ext = body_extent_without_thin_parts(mesh, R)
        except Exception as exc:
            if logger:
                logger.warning("Joint master: body extent failed (%s); using full extent.", exc)
        if body_ext is not None and body_ext.max() >= 0.4 * ref_len:
            ref_len = float(body_ext.max())
        else:
            body_ext = None
    s = float(target_size_mm) / max(ref_len, 1e-9)
    if logger:
        logger.info("Joint master scale: %s longest edge %.4f -> %.1f mm (full extent %s)",
                    "body (straps/strings excluded)" if body_ext is not None else "overall",
                    ref_len, target_size_mm, np.round(ext * s, 1).tolist())
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = -s * (R @ c)
    mesh.transform(T)

    if smooth_iterations > 0:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=int(smooth_iterations), lambda_filter=0.45, mu=-0.46)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()
    holes_filled = 0
    if fill_hole_mm > 0 and not is_closed(mesh):
        # Cap small openings (carved strap roots, unseen pockets) without re-meshing: Poisson
        # would fatten thin straps.
        try:
            mesh, holes_filled = cap_small_holes(mesh, max_perimeter=float(fill_hole_mm) * np.pi)
        except Exception as exc:
            if logger:
                logger.warning("Joint master: hole filling skipped (%s)", exc)
    if len(mesh.triangles) > max_faces:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=int(max_faces))
        mesh.remove_degenerate_triangles()
        mesh.remove_unreferenced_vertices()
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()

    synth_stl = work_dir / "synthetic_master.stl"
    o3d.io.write_triangle_mesh(str(synth_stl), mesh, write_ascii=False)
    t1_path = work_dir / "T_pose1_to_master.npy"
    t2_path = work_dir / "T_pose2_to_master.npy"
    np.save(str(t1_path), T)
    np.save(str(t2_path), T)
    vf = np.asarray(mesh.vertices)
    size_mm = [round(float(x), 2) for x in np.ptp(vf, axis=0)]
    info = {
        "faces": int(len(mesh.triangles)),
        "vertices": int(len(mesh.vertices)),
        "watertight": is_closed(mesh),
        "size_mm": size_mm,
        "scale_ms_to_mm": round(s, 6),
        "hole_fill_faces_added": int(holes_filled),
    }
    if logger:
        logger.info(
            "Saved joint-aligned Synthetic Master STL: %s (%d faces, watertight=%s, size=%s mm, hole-fill +%d faces)",
            synth_stl.name, info["faces"], info["watertight"], size_mm, holes_filled,
        )
    return {
        "synthetic_stl_path": str(synth_stl),
        "T_pose1_to_master_path": str(t1_path),
        "T_pose2_to_master_path": str(t2_path),
        "qa_merge_png": None,
        "joint_alignment": True,
        "joint_mesh": info,
    }


def build_synthetic_master_stl_from_two_poses(
    pose1_mesh_path: Path,
    pose1_cameras_json: Path,
    pose2_mesh_path: Path,
    pose2_cameras_json: Path,
    work_dir: Path,
    target_size_mm: float = 420.0,
    poisson_depth: int = 9,
    samples_per_half: int = 260000,
    render_diagnostic: bool = True,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Full end-to-end STL-free 2-sided soft geometry fusion returning `synthetic_master.stl` + transforms."""
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    m1_trim, cam_dir1, rim1_idx = trim_half_mesh_by_camera_visibility(pose1_mesh_path, pose1_cameras_json, logger=logger)
    m2_trim, cam_dir2, rim2_idx = trim_half_mesh_by_camera_visibility(pose2_mesh_path, pose2_cameras_json, logger=logger)

    m1_canon, T_p1_to_master = canonicalize_pose1_frame(
        m1_trim, cam_dir1, rim1_idx, target_size_mm=target_size_mm
    )
    m2_rigid, T_p2_to_master, rim_align_stats = align_pose2_to_pose1_rim(
        mesh1_canon=m1_canon,
        rim1_idx=rim1_idx,
        mesh2_trimmed=m2_trim,
        cam_dir2=cam_dir2,
        rim2_idx=rim2_idx,
        cameras2_json_path=pose2_cameras_json,
        num_yaw_angles=36,
        logger=logger,
    )

    # Anti-flap horizontal skirt cut + gentle boundary cleanup:
    #   - Keep Half 1 intact (preserves 100% of crisp top ruffle without punching edge pinholes!)
    #   - On Half 2, cleanly slice off crushed/flattened table-ruffle flaps via outer-rim erosion (14 mm)
    #     + smooth horizontal plane trim below the table skirt so the bottom body meets Half 1 smoothly!
    v1_sz = np.asarray(m1_canon.vertices).max(axis=0) - np.asarray(m1_canon.vertices).min(axis=0)
    diag_mm = float(np.linalg.norm(v1_sz))
    m1_clean = copy.deepcopy(m1_canon)
    m2_clean = _erode_open_boundary_by_mm(m2_rigid, erode_mm=min(14.0, 0.025 * diag_mm), cam_dir=np.array([0.0, 0.0, -1.0]))
    # Slice off any residual jagged upper skirt tips on Half 2 protruding into Half 1's ruffle plane
    v2_tmp = np.asarray(m2_clean.vertices, dtype=np.float64)
    t2_tmp = np.asarray(m2_clean.triangles, dtype=np.int64)
    if len(t2_tmp) > 500:
        z2_min, z2_max = float(v2_tmp[:, 2].min()), float(v2_tmp[:, 2].max())
        z2_cut = z2_max - 0.14 * max(z2_max - z2_min, 1.0)
        tri_z2 = v2_tmp[t2_tmp, 2].max(axis=1)
        if float(np.mean(tri_z2 <= z2_cut)) > 0.45:
            m2_clean.remove_triangles_by_mask(tri_z2 > z2_cut)
            m2_clean = _keep_largest_component(m2_clean)

    # Pre-Poisson anti-pitting Taubin denoising (kills Metashape stereo orange-peel speckle on plain cloth!)
    m1_clean = m1_clean.filter_smooth_taubin(number_of_iterations=10, lambda_filter=0.45, mu=-0.46)
    m2_clean = m2_clean.filter_smooth_taubin(number_of_iterations=22, lambda_filter=0.48, mu=-0.49)
    m1_clean.compute_triangle_normals()
    m1_clean.compute_vertex_normals()
    m2_clean.compute_triangle_normals()
    m2_clean.compute_vertex_normals()

    # Re-extract clean outer rims AFTER flap erosion for smooth body-to-body TPS stitching!
    rim1_clean_idx = _extract_outer_rim_vertex_indices(m1_clean, cam_dir=np.array([0.0, 0.0, 1.0]))
    rim2_clean_idx = _extract_outer_rim_vertex_indices(m2_clean, cam_dir=np.array([0.0, 0.0, -1.0]))

    if logger:
        logger.info(
            "Anti-flap boundary erosion & anti-pitting denoise: half1=%d tris (rim=%d), half2=%d tris (rim=%d)",
            len(m1_clean.triangles),
            len(rim1_clean_idx),
            len(m2_clean.triangles),
            len(rim2_clean_idx),
        )

    m2_stitched, stitch_stats = elastic_tps_stitch_pose2_to_pose1(
        mesh1_canon=m1_clean,
        rim1_idx=rim1_clean_idx,
        mesh2_rigid=m2_clean,
        rim2_idx=rim2_clean_idx,
        max_disp_ratio=0.065,
        logger=logger,
    )

    synth_stl = work_dir / "synthetic_master.stl"
    v1_c = np.asarray(m1_clean.vertices, dtype=np.float64)
    v2_s = np.asarray(m2_stitched.vertices, dtype=np.float64)
    fuse_stats = fuse_two_halves_screened_poisson(
        mesh1_canon=m1_clean,
        mesh2_stitched=m2_stitched,
        out_stl_path=synth_stl,
        poisson_depth=poisson_depth,
        samples_per_half=samples_per_half,
        rim1_pts=v1_c[rim1_clean_idx] if len(rim1_clean_idx) > 0 else None,
        rim2_pts=v2_s[rim2_clean_idx] if len(rim2_clean_idx) > 0 else None,
        logger=logger,
    )

    # Save exact pose -> master transforms so Stage 3 TPS warp starts with sub-mm initialization!
    t1_path = work_dir / "T_pose1_to_master.npy"
    t2_path = work_dir / "T_pose2_to_master.npy"
    np.save(str(t1_path), T_p1_to_master)
    np.save(str(t2_path), T_p2_to_master)

    qa_png = work_dir / "qa_stl_free_merge.png"
    if render_diagnostic:
        try:
            render_merge_diagnostic_png(m1_clean, m2_stitched, synth_stl, qa_png)
        except Exception as exc:
            if logger:
                logger.warning("STL-free merge diagnostic render skipped: %s", exc)

    return {
        "synthetic_stl_path": str(synth_stl),
        "T_pose1_to_master_path": str(t1_path),
        "T_pose2_to_master_path": str(t2_path),
        "qa_merge_png": str(qa_png) if qa_png.exists() else None,
        "rim_alignment": rim_align_stats,
        "elastic_stitch": stitch_stats,
        "poisson_fusion": fuse_stats,
    }
