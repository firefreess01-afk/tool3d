"""Human-in-the-Loop (HITL) landmark point picker fallback using Open3D.

Opens two minimal Open3D editing windows so the operator can Shift+LeftClick
4-6 matching landmarks on the standard STL and Metashape rough_mesh.obj, then
computes the closed-form Umeyama similarity transform (with scaling, det(R)=+1).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import open3d as o3d


def umeyama_similarity(src_pts: np.ndarray, tgt_pts: np.ndarray) -> np.ndarray:
    """Closed-form Umeyama 3D similarity transform mapping src_pts -> tgt_pts (det(R)=+1)."""
    src = np.asarray(src_pts, dtype=np.float64)
    tgt = np.asarray(tgt_pts, dtype=np.float64)
    if src.shape != tgt.shape or src.shape[0] < 3 or src.shape[1] != 3:
        raise ValueError(f"Need >= 3 matching 3D point pairs, got {src.shape} and {tgt.shape}")

    mu_s = src.mean(axis=0)
    mu_t = tgt.mean(axis=0)
    src_c = src - mu_s
    tgt_c = tgt - mu_t

    var_s = float(np.mean(np.sum(src_c * src_c, axis=1)))
    if var_s <= 1e-12:
        raise ValueError("Picked source landmarks are degenerate (coincident).")

    cov = (tgt_c.T @ src_c) / float(len(src))
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0

    R = U @ S @ Vt
    scale = float(np.trace(np.diag(D) @ S) / var_s)
    t = mu_t - scale * (R @ mu_s)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = scale * R
    T[:3, 3] = t
    return T


def _pick_points_on_mesh(mesh_path: Path, window_title: str) -> np.ndarray:
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()

    # Sample a dense point cloud on the surface so VisualizerWithEditing picks cleanly anywhere
    pcd = mesh.sample_points_uniformly(number_of_points=min(150000, max(30000, len(mesh.vertices) * 2)))
    pcd.estimate_normals()

    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(window_name=window_title, width=1280, height=800)
    vis.add_geometry(pcd)
    vis.run()
    vis.destroy_window()

    picked_indices = vis.get_picked_points()
    pts = np.asarray(pcd.points, dtype=np.float64)[picked_indices]
    return pts


def run_hitl_picker(
    stl_path: Path,
    rough_mesh_path: Path,
    min_points: int = 4,
    logger: logging.Logger | None = None,
) -> np.ndarray:
    """Prompt the user to pick >= 4 corresponding points on STL and rough mesh."""
    banner = (
        "\n======================================================================\n"
        "  HITL MANUAL POINT PICKER (Fallback Registration)\n"
        "  1) Window 1 = Standard STL. Hold SHIFT + Left-Click 4-6 distinct landmarks.\n"
        "     (SHIFT + Right-Click undoes last point). Press Q when finished.\n"
        "  2) Window 2 = Metashape Rough Mesh. Pick the SAME landmarks in the SAME order.\n"
        "     Press Q when finished.\n"
        "======================================================================\n"
    )
    print(banner, flush=True)
    if logger:
        logger.info("Launching Open3D HITL point picker (min_points=%d).", min_points)

    src_pts = _pick_points_on_mesh(
        stl_path,
        "STEP 1/2: Standard STL — Shift+Click 4-6 landmarks, then press Q",
    )
    if len(src_pts) < min_points:
        raise RuntimeError(
            f"HITL cancelled or insufficient STL landmarks picked ({len(src_pts)} < {min_points})."
        )

    tgt_pts = _pick_points_on_mesh(
        rough_mesh_path,
        f"STEP 2/2: Metashape Rough Mesh — Shift+Click SAME {len(src_pts)} landmarks in SAME order, then press Q",
    )
    if len(tgt_pts) != len(src_pts):
        raise RuntimeError(
            f"Landmark count mismatch: picked {len(src_pts)} on STL vs {len(tgt_pts)} on Rough Mesh."
        )

    T_init = umeyama_similarity(src_pts, tgt_pts)
    if logger:
        logger.info("Computed Umeyama manual transform from %d landmark pairs.", len(src_pts))
    return T_init
