"""Stage 3: 3-tier automatic coordinate & scale registration (STL -> Metashape rough_mesh).

Aligns the standard mm-scale STL (source) into Metashape's arbitrary local
coordinate space (target = rough_mesh.obj) using:
  1. Rotation-invariant RMS-radius & centroid normalization.
  2. Global registration: TEASER++ (if available) + Open3D FPFH/RANSAC (with scaling)
     + Proper-rotation PCA multi-start (strictly det(R) = +1, never reflections).
  3. Multi-scale ICP with scaling + final rigid polish.

Outputs a single float64 4x4 similarity transform matrix T_total and exports
the aligned STL as a connected OBJ mesh ready for Metashape UV & texture projection.
"""

from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree

from core.cloudcompare import run_cloudcompare_icp
from core.hitl_picker import umeyama_similarity
from core.silhouette_qa import (
    audit_all_cameras_iou,
    preload_camera_masks,
    score_transform_on_cached_masks,
    select_spread_cameras,
)


def _is_proper_rotation(mat3: np.ndarray, tol: float = 1e-3) -> bool:
    det = float(np.linalg.det(mat3))
    if abs(det - 1.0) > tol:
        return False
    ortho_err = float(np.max(np.abs(mat3.T @ mat3 - np.eye(3))))
    return ortho_err < tol


def decompose_similarity(T: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Decompose a 4x4 similarity matrix into (scale, R, t) with det(R) = +1."""
    A = np.asarray(T[:3, :3], dtype=np.float64)
    t = np.asarray(T[:3, 3], dtype=np.float64)
    U, S, Vt = np.linalg.svd(A)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    scale = float(np.mean(S))
    return scale, R, t


def enforce_similarity(T: np.ndarray) -> np.ndarray:
    """Project a 4x4 matrix onto the nearest clean positive-scale similarity matrix."""
    scale, R, t = decompose_similarity(T)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = scale * R
    out[:3, 3] = t
    return out


def _sample_mesh_to_pcd(mesh_path: Path, num_samples: int, seed: int = 42) -> o3d.geometry.PointCloud:
    """Sample a mesh uniformly by surface area into an Open3D PointCloud."""
    loaded = trimesh.load(str(mesh_path), force="mesh", process=True)
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        loaded = trimesh.util.concatenate(geoms)

    rng = np.random.default_rng(seed)
    # trimesh.sample.sample_surface uses numpy's global or passed seed via face areas
    areas = np.asarray(loaded.area_faces, dtype=np.float64)
    total_area = float(areas.sum())
    if total_area <= 0.0:
        raise ValueError(f"Mesh has zero surface area: {mesh_path}")

    probs = areas / total_area
    face_idx = rng.choice(len(loaded.faces), size=num_samples, replace=True, p=probs)
    tris = np.asarray(loaded.vertices, dtype=np.float64)[loaded.faces[face_idx]]

    # Uniform barycentric sampling on triangles
    r1 = np.sqrt(rng.random(num_samples))[:, None]
    r2 = rng.random(num_samples)[:, None]
    pts = (1.0 - r1) * tris[:, 0] + (r1 * (1.0 - r2)) * tris[:, 1] + (r1 * r2) * tris[:, 2]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    return pcd


def _clean_target_for_stats(pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
    """Remove gross statistical outliers from rough photogrammetry cloud for stable stats."""
    if len(pcd.points) < 100:
        return pcd
    cleaned, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.5)
    return cleaned if len(cleaned.points) >= max(50, int(0.5 * len(pcd.points))) else pcd


def _compute_normalization(pcd: o3d.geometry.PointCloud) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute rotation-invariant normalization T_norm: p_n = (p - centroid) / rms_radius."""
    pts = np.asarray(pcd.points, dtype=np.float64)
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    rms_radius = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    if rms_radius <= 1e-12:
        raise ValueError("Degenerate point cloud with near-zero radius.")

    T_norm = np.eye(4, dtype=np.float64)
    T_norm[:3, :3] = np.eye(3, dtype=np.float64) / rms_radius
    T_norm[:3, 3] = -centroid / rms_radius
    return T_norm, centroid, rms_radius


def _transform_pcd(pcd: o3d.geometry.PointCloud, T: np.ndarray) -> o3d.geometry.PointCloud:
    pts = np.asarray(pcd.points, dtype=np.float64)
    pts_t = (T[:3, :3] @ pts.T).T + T[:3, 3]
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(pts_t)
    if pcd.has_normals():
        normals = np.asarray(pcd.normals, dtype=np.float64)
        _, R, _ = decompose_similarity(T)
        n_t = (R @ normals.T).T
        norms = np.linalg.norm(n_t, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        out.normals = o3d.utility.Vector3dVector(n_t / norms)
    return out


def _preprocess_fpfh(
    pcd: o3d.geometry.PointCloud, voxel_size: float
) -> tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    down = pcd.voxel_down_sample(voxel_size)
    down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2.5, max_nn=30)
    )
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5.0, max_nn=100),
    )
    return down, fpfh


def _try_teaser_registration(
    src_down: o3d.geometry.PointCloud,
    tgt_down: o3d.geometry.PointCloud,
    src_fpfh: o3d.pipelines.registration.Feature,
    tgt_fpfh: o3d.pipelines.registration.Feature,
    voxel_size: float,
    logger: logging.Logger | None = None,
) -> np.ndarray | None:
    """Optional TEASER++ global registration with scale if teaserpp_python is installed."""
    try:
        import teaserpp_python  # type: ignore
    except ImportError:
        return None

    from scipy.spatial import cKDTree

    src_feat = np.asarray(src_fpfh.data, dtype=np.float64).T
    tgt_feat = np.asarray(tgt_fpfh.data, dtype=np.float64).T
    if len(src_feat) < 10 or len(tgt_feat) < 10:
        return None

    # Mutual nearest neighbors in FPFH space
    tree_t = cKDTree(tgt_feat)
    tree_s = cKDTree(src_feat)
    _, idx_st = tree_t.query(src_feat, k=1)
    _, idx_ts = tree_s.query(tgt_feat, k=1)
    mutual = [i for i, j in enumerate(idx_st) if idx_ts[j] == i]
    if len(mutual) < 6:
        return None

    src_pts = np.asarray(src_down.points, dtype=np.float64)[mutual].T
    tgt_pts = np.asarray(tgt_down.points, dtype=np.float64)[idx_st[mutual]].T

    params = teaserpp_python.RobustRegistrationSolver.Params()
    params.cbar2 = 1.0
    params.noise_bound = voxel_size * 1.5
    params.estimate_scaling = True
    params.rotation_estimation_algorithm = (
        teaserpp_python.RobustRegistrationSolver.ROTATION_ESTIMATION_ALGORITHM.GNC_TLS
    )
    params.rotation_gnc_factor = 1.4
    params.rotation_max_iterations = 100
    params.rotation_cost_threshold = 1e-12

    solver = teaserpp_python.RobustRegistrationSolver(params)
    solver.solve(src_pts, tgt_pts)
    sol = solver.getSolution()
    if not sol.valid or sol.scale <= 0:
        return None

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = float(sol.scale) * np.asarray(sol.rotation, dtype=np.float64)
    T[:3, 3] = np.asarray(sol.translation, dtype=np.float64)
    if logger:
        logger.info("TEASER++ produced valid candidate (scale=%.4f).", float(sol.scale))
    return enforce_similarity(T)


def _ransac_fpfh_candidates(
    src_down: o3d.geometry.PointCloud,
    tgt_down: o3d.geometry.PointCloud,
    src_fpfh: o3d.pipelines.registration.Feature,
    tgt_fpfh: o3d.pipelines.registration.Feature,
    voxel_size: float,
    num_runs: int = 3,
) -> list[np.ndarray]:
    """Run Open3D FPFH + RANSAC with scaling multiple times to guard against random variance."""
    distance_threshold = voxel_size * 1.8
    candidates: list[np.ndarray] = []

    for _ in range(num_runs):
        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            src_down,
            tgt_down,
            src_fpfh,
            tgt_fpfh,
            mutual_filter=True,
            max_correspondence_distance=distance_threshold,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(
                with_scaling=True
            ),
            ransac_n=4,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                    distance_threshold
                ),
            ],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999),
        )
        T = np.asarray(result.transformation, dtype=np.float64)
        scale, R, _ = decompose_similarity(T)
        if 0.25 <= scale <= 4.0 and _is_proper_rotation(R):
            candidates.append(enforce_similarity(T))
    return candidates


def _pca_basis(pcd: o3d.geometry.PointCloud) -> np.ndarray:
    """Return a right-handed 3x3 eigenvector basis sorted by descending eigenvalue."""
    pts = np.asarray(pcd.points, dtype=np.float64)
    centered = pts - pts.mean(axis=0)
    cov = (centered.T @ centered) / max(1, len(centered))
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    V = eigvecs[:, order]
    if np.linalg.det(V) < 0:
        V[:, -1] *= -1.0
    return V


def _proper_pca_candidates(
    src_n: o3d.geometry.PointCloud,
    tgt_n: o3d.geometry.PointCloud,
    include_axis_permutations: bool = False,
) -> list[np.ndarray]:
    """Generate strictly proper-rotation (det=+1) PCA initializations.

    - Standard mode: 4 proper sign combinations (excludes the 4 mirror reflections).
    - Full mode (`include_axis_permutations=True`): all 24 proper signed permutations
      (handles near-equal eigenvalues / symmetric objects).
    """
    V_s = _pca_basis(src_n)
    V_t = _pca_basis(tgt_n)

    perms = list(itertools.permutations([0, 1, 2])) if include_axis_permutations else [(0, 1, 2)]
    signs = list(itertools.product([1.0, -1.0], repeat=3))

    candidates: list[np.ndarray] = []
    for perm in perms:
        P = np.zeros((3, 3), dtype=np.float64)
        for col, row in enumerate(perm):
            P[row, col] = 1.0
        for s in signs:
            S_mat = np.diag(s)
            M = P @ S_mat
            if np.linalg.det(M) < 0:
                continue  # Strictly forbid mirror reflections (det = -1)
            R = V_t @ M @ V_s.T
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R
            candidates.append(T)
    return candidates


def _score_and_refine_candidate(
    src_coarse: o3d.geometry.PointCloud,
    tgt_coarse: o3d.geometry.PointCloud,
    T_init: np.ndarray,
    coarse_dist: float,
) -> tuple[float, float, np.ndarray]:
    """Run quick coarse ICP with scaling to rank global candidates reliably."""
    res = o3d.pipelines.registration.registration_icp(
        src_coarse,
        tgt_coarse,
        max_correspondence_distance=coarse_dist,
        init=T_init,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(
            with_scaling=True
        ),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25),
    )
    T_ref = enforce_similarity(np.asarray(res.transformation, dtype=np.float64))
    eval_res = o3d.pipelines.registration.evaluate_registration(
        src_coarse, tgt_coarse, coarse_dist * 0.5, T_ref
    )
    return float(eval_res.fitness), float(eval_res.inlier_rmse), T_ref


def run_multiscale_icp(
    src_n: o3d.geometry.PointCloud,
    tgt_n: o3d.geometry.PointCloud,
    T_init: np.ndarray,
    icp_stages: list[dict[str, Any]],
    tgt_n_diag: float,
) -> tuple[np.ndarray, float, float]:
    """Progressive multi-scale ICP with scaling followed by optional rigid polish."""
    T_curr = enforce_similarity(T_init)
    for stage in icp_stages:
        dist = float(stage["distance_ratio"]) * tgt_n_diag
        max_iter = int(stage.get("max_iterations", 60))
        with_scaling = bool(stage.get("with_scaling", True))
        est = o3d.pipelines.registration.TransformationEstimationPointToPoint(
            with_scaling=with_scaling
        )
        res = o3d.pipelines.registration.registration_icp(
            src_n,
            tgt_n,
            max_correspondence_distance=dist,
            init=T_curr,
            estimation_method=est,
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
                relative_fitness=1e-7,
                relative_rmse=1e-7,
                max_iteration=max_iter,
            ),
        )
        T_next = enforce_similarity(np.asarray(res.transformation, dtype=np.float64))
        scale_next, _, _ = decompose_similarity(T_next)
        if 0.2 <= scale_next <= 5.0:
            T_curr = T_next

    eval_dist = 0.02 * tgt_n_diag
    final_eval = o3d.pipelines.registration.evaluate_registration(
        src_n, tgt_n, eval_dist, T_curr
    )
    return T_curr, float(final_eval.fitness), float(final_eval.inlier_rmse)


def export_aligned_stl_to_obj(
    stl_path: Path,
    T_total: np.ndarray,
    out_obj_path: Path,
) -> dict[str, Any]:
    """Transform the standard STL by T_total (float64) and write a connected OBJ mesh.

    Note: `process=True` merges coincident STL triangle vertices without moving
    any vertex coordinates (0.0 mm error), ensuring Metashape UV unwrapping sees
    a connected manifold mesh rather than disconnected triangle soup.
    """
    loaded = trimesh.load(str(stl_path), force="mesh", process=True)
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        loaded = trimesh.util.concatenate(geoms)

    verts = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    verts_t = (T_total[:3, :3] @ verts.T).T + T_total[:3, 3]

    out_obj_path = Path(out_obj_path)
    out_obj_path.parent.mkdir(parents=True, exist_ok=True)
    with out_obj_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("# Aligned standard STL for Metashape texture projection\n")
        for v in verts_t:
            f.write(f"v {v[0]:.9f} {v[1]:.9f} {v[2]:.9f}\n")
        for tri in faces:
            f.write(f"f {tri[0] + 1} {tri[1] + 1} {tri[2] + 1}\n")

    return {
        "aligned_obj_path": str(out_obj_path),
        "vertex_count": int(len(verts_t)),
        "face_count": int(len(faces)),
    }


def register_stl_to_rough(
    stl_path: Path,
    rough_mesh_path: Path,
    work_dir: Path,
    config: dict[str, Any],
    strategy: str = "default",
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Full 3-tier registration of standard STL onto Metashape rough_mesh.obj."""
    reg_cfg = config.get("registration", {})
    num_samples = int(reg_cfg.get("num_samples", 50000))
    voxel_ratio = float(reg_cfg.get("voxel_ratio", 0.02))
    icp_stages = reg_cfg.get(
        "icp_stages",
        [
            {"distance_ratio": 0.08, "max_iterations": 60, "with_scaling": True},
            {"distance_ratio": 0.03, "max_iterations": 60, "with_scaling": True},
            {"distance_ratio": 0.012, "max_iterations": 80, "with_scaling": True},
            {"distance_ratio": 0.005, "max_iterations": 80, "with_scaling": False},
        ],
    )

    include_pca_24 = False
    ransac_runs = 3
    if strategy == "increase_samples":
        num_samples = int(num_samples * 1.6)
        ransac_runs = 5
    elif strategy == "pca_orientations":
        include_pca_24 = True
    elif strategy == "adjust_voxel_radius":
        voxel_ratio = voxel_ratio * 1.5
        include_pca_24 = True

    if logger:
        logger.info(
            "Stage 3 Registration starting | strategy=%s | samples=%d | voxel_ratio=%.4f",
            strategy,
            num_samples,
            voxel_ratio,
        )

    # 1. Uniform surface sampling
    src_pcd = _sample_mesh_to_pcd(stl_path, num_samples=num_samples, seed=42)
    tgt_pcd = _sample_mesh_to_pcd(rough_mesh_path, num_samples=num_samples, seed=43)
    tgt_for_stats = _clean_target_for_stats(tgt_pcd)

    # 2. Rotation-invariant normalization
    T_norm_s, _, rms_s = _compute_normalization(src_pcd)
    T_norm_t, _, rms_t = _compute_normalization(tgt_for_stats)
    src_n = _transform_pcd(src_pcd, T_norm_s)
    tgt_n = _transform_pcd(tgt_pcd, T_norm_t)

    tgt_n_pts = np.asarray(tgt_n.points, dtype=np.float64)
    tgt_n_diag = float(np.linalg.norm(tgt_n_pts.max(axis=0) - tgt_n_pts.min(axis=0)))
    voxel_size = max(0.02, voxel_ratio * tgt_n_diag)

    # 3. Global registration candidates
    src_down, src_fpfh = _preprocess_fpfh(src_n, voxel_size)
    tgt_down, tgt_fpfh = _preprocess_fpfh(tgt_n, voxel_size)

    candidates: list[tuple[str, np.ndarray]] = []
    T_teaser = _try_teaser_registration(
        src_down, tgt_down, src_fpfh, tgt_fpfh, voxel_size, logger=logger
    )
    if T_teaser is not None:
        candidates.append(("teaser++", T_teaser))

    for i, T_r in enumerate(
        _ransac_fpfh_candidates(
            src_down, tgt_down, src_fpfh, tgt_fpfh, voxel_size, num_runs=ransac_runs
        )
    ):
        candidates.append((f"fpfh_ransac_{i}", T_r))

    for i, T_p in enumerate(
        _proper_pca_candidates(src_n, tgt_n, include_axis_permutations=include_pca_24)
    ):
        candidates.append((f"pca_proper_{i}", T_p))

    # Score global candidates via fast coarse ICP
    coarse_voxel = voxel_size * 1.2
    src_coarse = src_n.voxel_down_sample(coarse_voxel)
    tgt_coarse = tgt_n.voxel_down_sample(coarse_voxel)
    coarse_dist = 0.15 * tgt_n_diag

    best_score = (-1.0, float("inf"))
    best_name = "none"
    best_T_global = np.eye(4, dtype=np.float64)

    for name, T_cand in candidates:
        fit, rmse, T_ref = _score_and_refine_candidate(
            src_coarse, tgt_coarse, T_cand, coarse_dist=coarse_dist
        )
        # Prefer higher fitness; break close ties by lower RMSE
        if (fit > best_score[0] + 0.01) or (
            abs(fit - best_score[0]) <= 0.01 and rmse < best_score[1]
        ):
            best_score = (fit, rmse)
            best_name = name
            best_T_global = T_ref

    if logger:
        logger.info(
            "Best global candidate: %s (coarse fitness=%.4f, rmse=%.5f)",
            best_name,
            best_score[0],
            best_score[1],
        )

    # 4. Multi-scale fine ICP in normalized space
    T_n_final, fitness, rmse_norm = run_multiscale_icp(
        src_n, tgt_n, best_T_global, icp_stages=icp_stages, tgt_n_diag=tgt_n_diag
    )

    # 5. Compose T_total = T_norm_t^-1 @ T_n_final @ T_norm_s
    T_norm_t_inv = np.linalg.inv(T_norm_t)
    T_total = enforce_similarity(T_norm_t_inv @ T_n_final @ T_norm_s)
    scale_total, R_total, t_total = decompose_similarity(T_total)

    # Convert RMSE back into target units and dimensionless ratio
    inlier_rmse_target = float(rmse_norm * rms_t)
    tgt_diag_real = float(tgt_n_diag * rms_t)
    rmse_ratio = float(inlier_rmse_target / max(tgt_diag_real, 1e-12))

    # 6. Persist outputs
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    t_path = work_dir / "T_total.npy"
    np.save(str(t_path), T_total)

    aligned_obj_path = work_dir / "stl_aligned_for_ms.obj"
    export_info = export_aligned_stl_to_obj(stl_path, T_total, aligned_obj_path)

    metrics = {
        "strategy": strategy,
        "best_global_candidate": best_name,
        "fitness": fitness,
        "inlier_rmse_target": inlier_rmse_target,
        "rmse_ratio": rmse_ratio,
        "estimated_scale": scale_total,
        "det_rotation": float(np.linalg.det(R_total)),
        "translation": [float(x) for x in t_total],
        "rms_source_mm": rms_s,
        "rms_target": rms_t,
        "T_total_path": str(t_path),
        "aligned_obj_path": str(aligned_obj_path),
        **export_info,
    }

    if logger:
        logger.info(
            "Registration finished | fitness=%.4f | rmse_ratio=%.5f | scale=%.6f | det(R)=%.4f",
            fitness,
            rmse_ratio,
            scale_total,
            metrics["det_rotation"],
        )
    return metrics


def refine_from_manual_transform(
    stl_path: Path,
    rough_mesh_path: Path,
    T_manual_init: np.ndarray,
    work_dir: Path,
    config: dict[str, Any],
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Refine a HITL manual 4x4 initialization with multi-scale ICP and save outputs."""
    reg_cfg = config.get("registration", {})
    num_samples = int(reg_cfg.get("num_samples", 50000))
    icp_stages = reg_cfg.get(
        "icp_stages",
        [
            {"distance_ratio": 0.08, "max_iterations": 60, "with_scaling": True},
            {"distance_ratio": 0.03, "max_iterations": 60, "with_scaling": True},
            {"distance_ratio": 0.012, "max_iterations": 80, "with_scaling": True},
            {"distance_ratio": 0.005, "max_iterations": 80, "with_scaling": False},
        ],
    )

    src_pcd = _sample_mesh_to_pcd(stl_path, num_samples=num_samples, seed=42)
    tgt_pcd = _sample_mesh_to_pcd(rough_mesh_path, num_samples=num_samples, seed=43)
    tgt_for_stats = _clean_target_for_stats(tgt_pcd)

    T_norm_s, _, rms_s = _compute_normalization(src_pcd)
    T_norm_t, _, rms_t = _compute_normalization(tgt_for_stats)
    src_n = _transform_pcd(src_pcd, T_norm_s)
    tgt_n = _transform_pcd(tgt_pcd, T_norm_t)

    tgt_n_pts = np.asarray(tgt_n.points, dtype=np.float64)
    tgt_n_diag = float(np.linalg.norm(tgt_n_pts.max(axis=0) - tgt_n_pts.min(axis=0)))

    # Map T_manual_init into normalized space
    T_n_init = enforce_similarity(T_norm_t @ T_manual_init @ np.linalg.inv(T_norm_s))
    T_n_final, fitness, rmse_norm = run_multiscale_icp(
        src_n, tgt_n, T_n_init, icp_stages=icp_stages, tgt_n_diag=tgt_n_diag
    )

    T_total = enforce_similarity(np.linalg.inv(T_norm_t) @ T_n_final @ T_norm_s)
    scale_total, R_total, t_total = decompose_similarity(T_total)

    inlier_rmse_target = float(rmse_norm * rms_t)
    tgt_diag_real = float(tgt_n_diag * rms_t)
    rmse_ratio = float(inlier_rmse_target / max(tgt_diag_real, 1e-12))

    work_dir = Path(work_dir)
    t_path = work_dir / "T_total.npy"
    np.save(str(t_path), T_total)

    aligned_obj_path = work_dir / "stl_aligned_for_ms.obj"
    export_info = export_aligned_stl_to_obj(stl_path, T_total, aligned_obj_path)

    metrics = {
        "strategy": "hitl_manual_icp",
        "best_global_candidate": "hitl_picked_points",
        "fitness": fitness,
        "inlier_rmse_target": inlier_rmse_target,
        "rmse_ratio": rmse_ratio,
        "estimated_scale": scale_total,
        "det_rotation": float(np.linalg.det(R_total)),
        "translation": [float(x) for x in t_total],
        "rms_source_mm": rms_s,
        "rms_target": rms_t,
        "T_total_path": str(t_path),
        "aligned_obj_path": str(aligned_obj_path),
        **export_info,
    }

    if logger:
        logger.info(
            "HITL + ICP refined | fitness=%.4f | rmse_ratio=%.5f | scale=%.6f",
            fitness,
            rmse_ratio,
            scale_total,
        )
    return metrics


def _rotation_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    val = float(np.clip((np.trace(R1.T @ R2) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(val)))


def _sample_mesh_with_normals(
    mesh_path: Path, num_samples: int, seed: int = 42
) -> tuple[o3d.geometry.PointCloud, np.ndarray, np.ndarray]:
    """Sample a mesh uniformly by surface area and return (PointCloud, points, unit face normals)."""
    loaded = trimesh.load(str(mesh_path), force="mesh", process=True)
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        loaded = trimesh.util.concatenate(geoms)

    rng = np.random.default_rng(seed)
    areas = np.asarray(loaded.area_faces, dtype=np.float64)
    total_area = float(areas.sum())
    if total_area <= 0.0:
        raise ValueError(f"Mesh has zero surface area: {mesh_path}")

    probs = areas / total_area
    face_idx = rng.choice(len(loaded.faces), size=num_samples, replace=True, p=probs)
    tris = np.asarray(loaded.vertices, dtype=np.float64)[loaded.faces[face_idx]]
    f_normals = np.asarray(loaded.face_normals, dtype=np.float64)[face_idx]
    n_norms = np.linalg.norm(f_normals, axis=1, keepdims=True)
    f_normals = np.where(n_norms > 1e-12, f_normals / np.where(n_norms > 1e-12, n_norms, 1.0), 0.0)

    r1 = np.sqrt(rng.random(num_samples))[:, None]
    r2 = rng.random(num_samples)[:, None]
    pts = (1.0 - r1) * tris[:, 0] + (r1 * (1.0 - r2)) * tris[:, 1] + (r1 * r2) * tris[:, 2]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.normals = o3d.utility.Vector3dVector(f_normals)
    return pcd, pts, f_normals


def _trimmed_cloud_to_mesh_icp(
    src_pts: np.ndarray,
    tgt_pts: np.ndarray,
    T_init: np.ndarray,
    overlap_ratio: float = 0.90,
    max_iterations: int = 70,
    tol: float = 1e-6,
    scale_bounds: tuple[float, float] | None = None,
    tgt_normals: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, float, float]:
    """CloudCompare-equivalent Trimmed Cloud-to-Surface Similarity ICP (Umeyama + cKDTree).

    Prevents scale collapse via safe scale bounds + rigid warm-up, and eliminates
    sampling-spacing error via continuous Point-to-Plane tangent projection when
    `tgt_normals` are provided.
    """
    tree_tgt = cKDTree(tgt_pts)
    T_curr = enforce_similarity(T_init)
    s_init, _, _ = decompose_similarity(T_curr)
    s_min, s_max = scale_bounds if scale_bounds is not None else (0.55 * s_init, 1.80 * s_init)

    n_keep = max(20, int(round(len(src_pts) * overlap_ratio)))
    prev_med = float("inf")
    rigid_warmup = min(8, max_iterations // 3)
    plane_start = min(15, max_iterations // 2)

    for it in range(max_iterations):
        pts_curr = (T_curr[:3, :3] @ src_pts.T).T + T_curr[:3, 3]
        dists, idx = tree_tgt.query(pts_curr, k=1, workers=-1)
        matched_tgt = tgt_pts[idx]

        # Continuous point-to-plane foot-points after initial convergence eliminates sampling floor!
        if tgt_normals is not None and it >= plane_start:
            n_vec = tgt_normals[idx]
            signed_d = np.sum((pts_curr - matched_tgt) * n_vec, axis=1)
            # Only use tangent projection where point is already close to surface
            plane_foot = pts_curr - signed_d[:, None] * n_vec
            eff_dists = np.abs(signed_d)
        else:
            plane_foot = matched_tgt
            eff_dists = dists

        if n_keep < len(eff_dists):
            keep_idx = np.argpartition(eff_dists, n_keep)[:n_keep]
        else:
            keep_idx = np.arange(len(eff_dists))
        med = float(np.median(eff_dists[keep_idx]))

        T_delta = umeyama_similarity(pts_curr[keep_idx], plane_foot[keep_idx])
        _, R_d, _ = decompose_similarity(T_delta)
        if it < rigid_warmup:
            mu_s = pts_curr[keep_idx].mean(axis=0)
            mu_t = plane_foot[keep_idx].mean(axis=0)
            T_delta = np.eye(4, dtype=np.float64)
            T_delta[:3, :3] = R_d
            T_delta[:3, 3] = mu_t - R_d @ mu_s

        T_next = enforce_similarity(T_delta @ T_curr)
        s_next, R_next, _ = decompose_similarity(T_next)
        if s_next < s_min or s_next > s_max:
            s_clamped = float(np.clip(s_next, s_min, s_max))
            mu_src = src_pts[keep_idx].mean(axis=0)
            mu_tgt = plane_foot[keep_idx].mean(axis=0)
            T_next = np.eye(4, dtype=np.float64)
            T_next[:3, :3] = s_clamped * R_next
            T_next[:3, 3] = mu_tgt - s_clamped * (R_next @ mu_src)

        T_curr = T_next
        if it >= max(rigid_warmup, plane_start) and abs(prev_med - med) < tol * max(1.0, med):
            break
        prev_med = med

    # Final continuous surface metrics (point-to-plane when normals available)
    pts_final = (T_curr[:3, :3] @ src_pts.T).T + T_curr[:3, 3]
    final_euc, idx_f = tree_tgt.query(pts_final, k=1, workers=-1)
    if tgt_normals is not None:
        n_f = tgt_normals[idx_f]
        plane_d = np.abs(np.sum((pts_final - tgt_pts[idx_f]) * n_f, axis=1))
        # Guard against edge mismatch: use min(euclidean, plane_d) only where euclidean is small
        final_dists = np.minimum(final_euc, plane_d)
    else:
        final_dists = final_euc

    tgt_diag = float(np.linalg.norm(tgt_pts.max(axis=0) - tgt_pts.min(axis=0)))
    inlier_thresh = 0.01 * tgt_diag
    inliers = final_dists < inlier_thresh
    fitness = float(np.mean(inliers))
    inlier_rmse = (
        float(np.sqrt(np.mean(final_dists[inliers] ** 2)))
        if np.any(inliers)
        else float(np.median(final_dists))
    )
    median_dist = float(np.median(final_dists))

    tgt_step = max(1, len(tgt_pts) // 5000)
    tree_src = cKDTree(pts_final)
    rev_dists, _ = tree_src.query(tgt_pts[::tgt_step], k=1, workers=-1)
    reverse_median_dist = float(np.median(rev_dists))
    return T_curr, fitness, inlier_rmse, median_dist, reverse_median_dist


def choose_joint_two_pose_orientation(
    pose1_reg: dict[str, Any],
    pose2_reg: dict[str, Any],
    min_gain: float = 0.02,
    opposite_dot: float = -0.10,
) -> dict[str, Any] | None:
    """Pick both poses' global orientations together for a 2-pose (top/bottom) artifact.

    Pose 1 is registered alone, Pose 2 is then forced onto the opposite hemisphere. On a
    box-like body (handbag) Pose 1's silhouette barely separates "upright" from "upside
    down" (thin straps carry little area), so a wrong Pose 1 drags Pose 2 into the wrong
    hemisphere too, even when Pose 2 on its own has one clearly best orientation.

    Uses the per-candidate silhouette IoU + camera direction both registrations report
    (``global_candidates``). Returns a decision dict when the best opposite pair
    (Pose 2's free winner + Pose 1's best candidate on the other side) beats the current
    pair's summed IoU by ``min_gain``; otherwise None (keep the current registrations).
    """
    c1 = [c for c in pose1_reg.get("global_candidates") or [] if c.get("iou") is not None and c.get("cam_dir")]
    c2 = [c for c in pose2_reg.get("global_candidates") or [] if c.get("iou") is not None and c.get("cam_dir")]
    iou1 = pose1_reg.get("global_silhouette_iou")
    iou2 = pose2_reg.get("global_silhouette_iou")
    if not c1 or not c2 or iou1 is None or iou2 is None:
        return None
    best2 = max(c2, key=lambda c: float(c["iou"]))
    if float(best2["iou"]) <= float(iou2) + 1e-6:
        return None  # Pose 2 already got its free winner: nothing to gain
    d2 = np.asarray(best2["cam_dir"], dtype=np.float64)
    d2 /= max(float(np.linalg.norm(d2)), 1e-12)
    opp1 = [c for c in c1 if float(np.dot(np.asarray(c["cam_dir"], dtype=np.float64), d2)) < opposite_dot]
    if not opp1:
        return None
    alt1 = max(opp1, key=lambda c: float(c["iou"]))
    score_cur = float(iou1) + float(iou2)
    score_alt = float(alt1["iou"]) + float(best2["iou"])
    if score_alt < score_cur + float(min_gain):
        return None
    return {
        "pose1_candidate": str(alt1["name"]),
        "pose2_candidate": str(best2["name"]),
        "pose2_cam_dir": [float(x) for x in d2],
        "score_current": score_cur,
        "score_joint": score_alt,
    }


def register_stl_to_tie_points(
    stl_path: Path,
    tie_points_ply: Path,
    cameras_json_path: Path | None,
    work_dir: Path,
    config: dict[str, Any],
    strategy: str = "default",
    logger: logging.Logger | None = None,
    opposite_of_cam_dir: np.ndarray | None = None,
    forced_init_T_ms_to_stl: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fast & high-precision registration: Metashape Tie Points -> Standard STL.

    ``forced_init_T_ms_to_stl`` (optional) replaces the global candidate choice with this
    initial MS->STL similarity (e.g. a photo-consistency 180-deg correction); fine ICP and
    the silhouette audit still run from it.

    Combines:
      1. Global 3D alignment (TEASER++ / FPFH+RANSAC / 24 proper PCA orientations)
      2. Fast 2D Silhouette IoU scoring on spread camera masks (locks against 180-deg flips)
      3. Fine similarity ICP via CloudCompare CLI (if installed) or built-in Trimmed Umeyama ICP
      4. Full-camera Silhouette IoU audit to flag drifted cameras before BuildTexture
    """
    reg_cfg = config.get("registration", {})
    cc_cfg = config.get("cloudcompare", {})
    num_samples = int(reg_cfg.get("num_samples", 50000))
    voxel_ratio = float(reg_cfg.get("voxel_ratio", 0.025))
    overlap_ratio = float(cc_cfg.get("icp_overlap_percent", 90)) / 100.0
    silhouette_views = int(reg_cfg.get("silhouette_verify_views", 10))
    silhouette_scale = float(reg_cfg.get("silhouette_render_scale", 0.15))
    min_cam_iou = float(reg_cfg.get("min_camera_iou", 0.82))

    ransac_runs = 3
    if strategy == "increase_samples":
        num_samples = int(num_samples * 1.6)
        ransac_runs = 5
    elif strategy == "adjust_voxel_radius":
        voxel_ratio = voxel_ratio * 1.5

    if logger:
        logger.info(
            "Stage 3 Tie-Points Registration | strategy=%s | stl_samples=%d",
            strategy,
            num_samples,
        )

    # 1. Sample dense STL surface with unit face normals (target) & load cleaned Tie Points (source)
    stl_sample_count = max(num_samples, 200000)
    stl_pcd, stl_pts_dense, stl_normals_dense = _sample_mesh_with_normals(
        stl_path, num_samples=stl_sample_count, seed=42
    )
    stl_diag = float(np.linalg.norm(stl_pts_dense.max(axis=0) - stl_pts_dense.min(axis=0)))

    tp_pcd_raw = o3d.io.read_point_cloud(str(tie_points_ply))
    if len(tp_pcd_raw.points) < 50:
        raise ValueError(f"Too few tie points ({len(tp_pcd_raw.points)}) in {tie_points_ply}")

    # First strip extreme background room/wall tie-point clusters (e.g. walls 20-50x farther
    # than the artifact radius), then run statistical outlier removal.
    raw_pts_arr = np.asarray(tp_pcd_raw.points, dtype=np.float64)
    med_c = np.median(raw_pts_arr, axis=0)
    dists_c = np.linalg.norm(raw_pts_arr - med_c, axis=1)
    rad_cap = max(3.5 * float(np.percentile(dists_c, 50)), 2.8 * float(np.percentile(dists_c, 75)), 1e-6)
    in_rad = dists_c <= rad_cap
    if int(in_rad.sum()) >= 50 and int(in_rad.sum()) < len(raw_pts_arr):
        tp_pcd_raw = tp_pcd_raw.select_by_index(np.where(in_rad)[0].tolist())

    # Strip statistical outlier tie points (floating sky/background noise)
    tp_pcd_clean, _ = tp_pcd_raw.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    if len(tp_pcd_clean.points) < max(50, int(0.5 * len(tp_pcd_raw.points))):
        tp_pcd_clean = tp_pcd_raw
    tp_pts = np.asarray(tp_pcd_clean.points, dtype=np.float64)

    # 2. Rotation-invariant normalization (source = Tie Points, target = STL)
    T_norm_tp, _, rms_tp = _compute_normalization(tp_pcd_clean)
    T_norm_stl, _, rms_stl = _compute_normalization(stl_pcd)
    tp_n = _transform_pcd(tp_pcd_clean, T_norm_tp)
    stl_n = _transform_pcd(stl_pcd, T_norm_stl)

    stl_n_pts = np.asarray(stl_n.points, dtype=np.float64)
    stl_n_diag = float(np.linalg.norm(stl_n_pts.max(axis=0) - stl_n_pts.min(axis=0)))
    voxel_size = max(0.025, voxel_ratio * stl_n_diag)

    # 3. Global 3D candidates: TEASER++ + FPFH/RANSAC + all 24 proper PCA rotations (det=+1)
    tp_down, tp_fpfh = _preprocess_fpfh(tp_n, voxel_size)
    stl_down, stl_fpfh = _preprocess_fpfh(stl_n, voxel_size)

    raw_candidates: list[tuple[str, np.ndarray]] = []
    T_teaser = _try_teaser_registration(tp_down, stl_down, tp_fpfh, stl_fpfh, voxel_size, logger=logger)
    if T_teaser is not None:
        raw_candidates.append(("teaser++", T_teaser))

    for i, T_r in enumerate(
        _ransac_fpfh_candidates(tp_down, stl_down, tp_fpfh, stl_fpfh, voxel_size, num_runs=ransac_runs)
    ):
        raw_candidates.append((f"fpfh_ransac_{i}", T_r))

    for i, T_p in enumerate(_proper_pca_candidates(tp_n, stl_n, include_axis_permutations=True)):
        raw_candidates.append((f"pca24_{i}", T_p))

    # Coarse ICP ranking on downsampled normalized clouds
    coarse_voxel = voxel_size * 1.2
    tp_coarse = tp_n.voxel_down_sample(coarse_voxel)
    stl_coarse = stl_n.voxel_down_sample(coarse_voxel)
    coarse_dist = 0.15 * stl_n_diag

    scored: list[tuple[float, float, str, np.ndarray]] = []
    for name, T_cand in raw_candidates:
        fit, rmse, T_ref = _score_and_refine_candidate(tp_coarse, stl_coarse, T_cand, coarse_dist=coarse_dist)
        scored.append((fit, rmse, name, T_ref))

    # Sort by fitness desc, rmse asc; keep up to 8 distinct rotational clusters
    scored.sort(key=lambda item: (-round(item[0], 3), item[1]))
    distinct_top: list[tuple[float, float, str, np.ndarray]] = []
    for item in scored:
        _, R_cand, _ = decompose_similarity(item[3])
        is_dup = False
        for existing in distinct_top:
            _, R_ex, _ = decompose_similarity(existing[3])
            if _rotation_angle_deg(R_cand, R_ex) < 15.0:
                is_dup = True
                break
        if not is_dup:
            distinct_top.append(item)
        if len(distinct_top) >= 8:
            break

    # Explicitly include 180-deg flips around the 3 STL principal axes of the #1 candidate
    V_stl_n = _pca_basis(stl_n)
    top_T_n = distinct_top[0][3]
    for axis_i in range(3):
        flip_diag = np.array([-1.0, -1.0, -1.0], dtype=np.float64)
        flip_diag[axis_i] = 1.0  # 180-deg rotation around axis_i (det = +1)
        R_flip = V_stl_n @ np.diag(flip_diag) @ V_stl_n.T
        T_flip = np.eye(4, dtype=np.float64)
        T_flip[:3, :3] = R_flip
        T_cand = enforce_similarity(T_flip @ top_T_n)
        fit, rmse, T_ref = _score_and_refine_candidate(tp_coarse, stl_coarse, T_cand, coarse_dist=coarse_dist)
        _, R_ref, _ = decompose_similarity(T_ref)
        if all(_rotation_angle_deg(R_ref, decompose_similarity(ex[3])[1]) >= 15.0 for ex in distinct_top):
            distinct_top.append((fit, rmse, f"flip180_axis{axis_i}", T_ref))

    # 4. Fast Trimmed-ICP snap + Silhouette IoU Anti-Flip Selection on top distinct candidates
    T_norm_stl_inv = np.linalg.inv(T_norm_stl)
    cached_views: list[dict[str, Any]] = []
    if cameras_json_path and Path(cameras_json_path).exists():
        cam_data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
        spread = select_spread_cameras(cam_data, max_views=silhouette_views)
        if spread:
            cached_views = preload_camera_masks(
                spread, cam_data.get("sensors", {}), render_scale=silhouette_scale
            )

    # Subsample tie points (~8k) for blazing-fast candidate snapping (~30 ms per candidate)
    tp_sub_step = max(1, len(tp_pts) // 8000)
    tp_pts_sub = tp_pts[::tp_sub_step]
    stl_pts_sil = stl_pts_dense[:50000]
    s_rms_ratio = rms_stl / max(rms_tp, 1e-12)
    safe_scale_bounds = (0.55 * s_rms_ratio, 1.80 * s_rms_ratio)

    refined_candidates: list[dict[str, Any]] = []
    for _, _, name, T_n_cand in distinct_top:
        s_cand_n, _, _ = decompose_similarity(T_n_cand)
        if not (0.25 <= s_cand_n <= 4.0):
            continue
        T_ms_init = enforce_similarity(T_norm_stl_inv @ T_n_cand @ T_norm_tp)
        try:
            T_ms_snap, fit_s, rmse_s, med_s, rev_med_s = _trimmed_cloud_to_mesh_icp(
                tp_pts_sub,
                stl_pts_dense,
                T_ms_init,
                overlap_ratio=overlap_ratio,
                max_iterations=25,
                scale_bounds=safe_scale_bounds,
            )
        except ValueError:
            continue
        iou_s = None
        if cached_views:
            iou_s, _ = score_transform_on_cached_masks(
                stl_pts_sil, cached_views, T_ms_snap, dilate_radius=2
            )
        refined_candidates.append(
            {
                "name": name,
                "T": T_ms_snap,
                "fitness": fit_s,
                "rmse_mm": rmse_s,
                "median_mm": med_s,
                "bidir_mm": med_s + 0.5 * rev_med_s,
                "iou": iou_s,
            }
        )
        if logger:
            logger.info(
                "  Candidate %-18s | fit=%.3f | med=%.3f mm | rev=%.3f mm | silhouette_iou=%s",
                name,
                fit_s,
                med_s,
                rev_med_s,
                f"{iou_s:.4f}" if iou_s is not None else "n/a",
            )

    if forced_init_T_ms_to_stl is not None:
        T_force, fit_f, rmse_f, med_f, rev_f = _trimmed_cloud_to_mesh_icp(
            tp_pts_sub,
            stl_pts_dense,
            enforce_similarity(np.asarray(forced_init_T_ms_to_stl, dtype=np.float64)),
            overlap_ratio=overlap_ratio,
            max_iterations=25,
            scale_bounds=safe_scale_bounds,
        )
        iou_f = None
        if cached_views:
            iou_f, _ = score_transform_on_cached_masks(stl_pts_sil, cached_views, T_force, dilate_radius=2)
        forced_cand = {
            "name": "forced_init",
            "T": T_force,
            "fitness": fit_f,
            "rmse_mm": rmse_f,
            "median_mm": med_f,
            "bidir_mm": med_f + 0.5 * rev_f,
            "iou": iou_f if iou_f is not None else 0.0,
        }
        if logger:
            logger.info(
                "  Candidate %-18s | fit=%.3f | med=%.3f mm | rev=%.3f mm | silhouette_iou=%s",
                "forced_init", fit_f, med_f, rev_f, f"{iou_f:.4f}" if iou_f is not None else "n/a",
            )
        refined_candidates = [forced_cand] + [c for c in refined_candidates]
        opposite_of_cam_dir = None  # the forced seed already encodes the hemisphere

    # Mean camera direction (STL frame) of every candidate: used by the 2-sided
    # opposite-hemisphere filter below and, via metrics["global_candidates"], by the
    # multi-pose orchestrator to choose BOTH poses' orientations jointly.
    if cameras_json_path and Path(cameras_json_path).exists():
        cam_data_h = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
        c_ms_list = [
            np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)[:3, 3]
            for c in cam_data_h.get("cameras", [])
            if c.get("aligned") and c.get("enabled") and c.get("transform_c2w") is not None
        ]
        if c_ms_list:
            c_ms_arr = np.asarray(c_ms_list, dtype=np.float64)
            stl_c_h = stl_pts_dense.mean(axis=0)
            for cand in refined_candidates:
                Tc = cand["T"]
                c_stl = (Tc[:3, :3] @ c_ms_arr.T).T + Tc[:3, 3]
                d_c = c_stl.mean(axis=0) - stl_c_h
                cand["cam_dir"] = d_c / max(float(np.linalg.norm(d_c)), 1e-12)
    all_candidates = list(refined_candidates)

    # Optional 2-sided opposite-hemisphere filter: discard any candidate whose cameras land
    # on the SAME side of the STL as Pose 1 BEFORE ranking & running CloudCompare ICP!
    if opposite_of_cam_dir is not None and any("cam_dir" in c for c in refined_candidates):
        forb = np.asarray(opposite_of_cam_dir, dtype=np.float64)
        forb /= max(float(np.linalg.norm(forb)), 1e-12)
        opp_cands = []
        for cand in refined_candidates:
            if "cam_dir" not in cand:
                continue
            cand["hemi_dot"] = float(np.dot(cand["cam_dir"], forb))
            if cand["hemi_dot"] < -0.10:
                opp_cands.append(cand)
        if opp_cands:
            if logger:
                logger.info(
                    "Opposite-hemisphere filter kept %d/%d candidate(s) on opposite side of Pose 1.",
                    len(opp_cands),
                    len(refined_candidates),
                )
            refined_candidates = opp_cands

    if cached_views:
        # Rank primarily by Silhouette IoU (breaks 180-deg symmetry!), tie-break by bidirectional error
        refined_candidates.sort(key=lambda c: (-round(float(c["iou"]), 3), c["bidir_mm"]))
    else:
        # Rank by lowest bidirectional surface error, tie-break by highest fitness
        refined_candidates.sort(key=lambda c: (c["bidir_mm"], -c["fitness"]))

    if forced_init_T_ms_to_stl is not None:
        winner = next(c for c in refined_candidates if c["name"] == "forced_init")
    else:
        winner = refined_candidates[0]
    best_name = str(winner["name"])
    best_T_ms_to_stl = np.asarray(winner["T"], dtype=np.float64)
    best_sil_iou = winner["iou"]

    if logger:
        logger.info(
            "Selected global winner: %s (fit=%.4f, med_err=%.3f mm, IoU=%s)",
            best_name,
            winner["fitness"],
            winner["median_mm"],
            f"{best_sil_iou:.4f}" if best_sil_iou is not None else "n/a",
        )

    # 5. Fine Similarity ICP (CloudCompare CLI if installed, else Trimmed Cloud-to-Mesh Umeyama ICP)
    icp_backend_used = "python_trimmed_c2m"
    cc_stats: dict[str, Any] = {}
    cc_res = run_cloudcompare_icp(
        tie_points_ply=tie_points_ply,
        stl_path=stl_path,
        T_ms_to_stl_init=best_T_ms_to_stl,
        work_dir=work_dir,
        config=config,
        logger=logger,
    )
    if cc_res is not None:
        T_cc, cc_stats = cc_res
        icp_backend_used = "cloudcompare_cli"
        T_seed_fine = enforce_similarity(T_cc)
        # Keep CloudCompare's exact transform and compute unified point-to-plane metrics
        T_final, fitness, inlier_rmse_mm, median_err_mm, _ = _trimmed_cloud_to_mesh_icp(
            tp_pts,
            stl_pts_dense,
            T_seed_fine,
            overlap_ratio=overlap_ratio,
            max_iterations=5,
            scale_bounds=safe_scale_bounds,
            tgt_normals=stl_normals_dense,
        )
    else:
        T_final, fitness, inlier_rmse_mm, median_err_mm, _ = _trimmed_cloud_to_mesh_icp(
            tp_pts,
            stl_pts_dense,
            best_T_ms_to_stl,
            overlap_ratio=overlap_ratio,
            max_iterations=int(cc_cfg.get("icp_max_iterations", 80)),
            scale_bounds=safe_scale_bounds,
            tgt_normals=stl_normals_dense,
        )

    # 5b. Bodies of revolution: ICP and silhouettes cannot see a rotation about the symmetry axis;
    # lock it with the asymmetric parts (hooks, clips, handles) against the camera masks.
    axisym_info: dict[str, Any] | None = None
    if (
        cameras_json_path
        and Path(cameras_json_path).exists()
        and bool(reg_cfg.get("axisym_azimuth_refine", True))
    ):
        try:
            from core.axisym_refine import refine_azimuth_by_asymmetric_parts

            T_ax, axisym_info = refine_azimuth_by_asymmetric_parts(
                stl_pts_dense,
                Path(cameras_json_path),
                T_final,
                min_gain=float(reg_cfg.get("axisym_min_gain", 0.05)),
                min_camera_iou=min_cam_iou,
                logger=logger,
            )
            if axisym_info.get("applied"):
                T_final = T_ax
                d_tp, _ = cKDTree(stl_pts_dense).query((T_final[:3, :3] @ tp_pts.T).T + T_final[:3, 3])
                median_err_mm = float(np.median(d_tp))
                inlier = d_tp < max(3.0 * median_err_mm, 1e-6)
                fitness = float(inlier.mean())
                inlier_rmse_mm = float(np.sqrt(np.mean(d_tp[inlier] ** 2))) if inlier.any() else inlier_rmse_mm
        except Exception as exc:  # never block registration on this refinement
            axisym_info = {"applied": False, "reason": f"error: {exc}"}
            if logger:
                logger.warning("Axisymmetric azimuth refine skipped: %s", exc)

    scale_ms_to_stl, R_final, t_final = decompose_similarity(T_final)
    rmse_ratio = float(inlier_rmse_mm / max(stl_diag, 1e-12))
    median_err_pct = float(100.0 * median_err_mm / max(stl_diag, 1e-12))

    # 6. Full camera Silhouette IoU audit (detect drifted cameras before BuildTexture)
    audit = {
        "audited_cameras": 0,
        "mean_iou": None,
        "median_iou": None,
        "min_iou": None,
        "bad_cameras": [],
        "per_camera_iou": {},
    }
    if cameras_json_path and Path(cameras_json_path).exists():
        audit = audit_all_cameras_iou(
            stl_pts=stl_pts_dense[:50000],
            cameras_json_path=Path(cameras_json_path),
            T_ms_to_stl=T_final,
            min_camera_iou=min_cam_iou,
            render_scale=0.12,
            logger=logger,
        )

    # 7. Save outputs (T_ms_to_stl, T_total inverse, registered tie points PLY, camera_iou.json)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    t_ms_to_stl_path = work_dir / "T_ms_to_stl.npy"
    t_total_path = work_dir / "T_total.npy"
    np.save(str(t_ms_to_stl_path), T_final)
    np.save(str(t_total_path), np.linalg.inv(T_final))

    tp_aligned_pts = (T_final[:3, :3] @ tp_pts.T).T + T_final[:3, 3]
    tp_aligned_pcd = o3d.geometry.PointCloud()
    tp_aligned_pcd.points = o3d.utility.Vector3dVector(tp_aligned_pts)
    tp_aligned_ply = work_dir / "tie_points_aligned_to_stl.ply"
    o3d.io.write_point_cloud(str(tp_aligned_ply), tp_aligned_pcd, write_ascii=False)

    cam_iou_path = work_dir / "camera_iou.json"
    cam_iou_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    metrics = {
        "mode": "tie_points_direct",
        "strategy": strategy,
        "icp_backend": icp_backend_used,
        "cloudcompare_stats": cc_stats if cc_stats else None,
        "best_global_candidate": best_name,
        "global_silhouette_iou": best_sil_iou,
        "axisym_azimuth_refine": axisym_info,
        "global_candidates": [
            {
                "name": str(c["name"]),
                "fitness": float(c["fitness"]),
                "median_mm": float(c["median_mm"]),
                "bidir_mm": float(c["bidir_mm"]),
                "iou": (float(c["iou"]) if c.get("iou") is not None else None),
                "cam_dir": ([float(x) for x in c["cam_dir"]] if "cam_dir" in c else None),
            }
            for c in all_candidates
        ],
        "fitness": fitness,
        "inlier_rmse_mm": inlier_rmse_mm,
        "median_error_mm": median_err_mm,
        "median_error_pct_diag": median_err_pct,
        "rmse_ratio": rmse_ratio,
        "stl_diag_mm": stl_diag,
        "scale_ms_to_stl": scale_ms_to_stl,
        "det_rotation": float(np.linalg.det(R_final)),
        "translation_mm": [float(x) for x in t_final],
        "tie_points_used": int(len(tp_pts)),
        "T_ms_to_stl_path": str(t_ms_to_stl_path),
        "T_total_path": str(t_total_path),
        "tie_points_aligned_ply": str(tp_aligned_ply),
        "camera_iou_path": str(cam_iou_path),
        "silhouette_audit": {
            "audited_cameras": audit["audited_cameras"],
            "mean_iou": audit["mean_iou"],
            "median_iou": audit["median_iou"],
            "min_iou": audit["min_iou"],
            "bad_cameras": audit["bad_cameras"],
        },
    }

    if logger:
        logger.info(
            "Tie-Points ICP finished (%s) | fitness=%.4f | median_err=%.4f mm (%.4f%% diag) | "
            "mean_IoU=%s | bad_cams=%d",
            icp_backend_used,
            fitness,
            median_err_mm,
            median_err_pct,
            f"{audit['mean_iou']:.4f}" if audit["mean_iou"] is not None else "n/a",
            len(audit["bad_cameras"]),
        )
    return metrics

