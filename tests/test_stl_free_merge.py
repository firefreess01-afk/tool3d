"""Unit tests for STL-Free 2-Sided Soft Artifact Fusion (`core/stl_free_merge.py`) & auto-classification."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial.transform import Rotation

from core.batch_manager import scan_artifact_folder
from core.stl_free_merge import build_synthetic_master_stl_from_two_poses


def _write_fake_cameras_json(path: Path, cam_center: np.ndarray) -> None:
    M = np.eye(4, dtype=np.float64)
    M[:3, 3] = cam_center
    payload = {
        "sensors": {},
        "cameras": [
            {
                "key": 0,
                "label": "cam_0",
                "enabled": True,
                "aligned": True,
                "sensor_key": None,
                "photo_path": None,
                "mask_path": None,
                "transform_c2w": M.reshape(-1).tolist(),
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_pillow_half_mesh(
    z_sign: float,
    squash_x: float = 1.0,
    squash_y: float = 1.0,
    add_table_cap: bool = True,
) -> o3d.geometry.TriangleMesh:
    """Create a realistic ellipsoidal pillow half-shell (`z_sign = +1` top, `-1` bottom) with optional flat table cap."""
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=24)
    v = np.asarray(sphere.vertices, dtype=np.float64)
    # Asymmetric pillow proportions: X=180, Y=215, Z=75 + gentle corner asymmetry so yaw is unique
    v[:, 0] *= 180.0 * squash_x
    v[:, 1] *= 215.0 * squash_y
    v[:, 2] *= 75.0
    v[:, 0] += 14.0 * np.sin(v[:, 1] / 120.0)  # subtle non-symmetric contour

    tris = np.asarray(sphere.triangles, dtype=np.int64)
    tc_z = v[tris, 2].mean(axis=1)
    if z_sign > 0:
        keep = tc_z >= -8.0
    else:
        keep = tc_z <= 8.0

    # Keep the half-shell
    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(v)
    m.triangles = o3d.utility.Vector3iVector(tris[keep])
    m.remove_unreferenced_vertices()
    m.compute_triangle_normals()
    m.compute_vertex_normals()

    if add_table_cap:
        # Close flat bottom cap facing away from dome (simulates Metashape studio table crust)
        v_cur = np.asarray(m.vertices, dtype=np.float64)
        t_cur = np.asarray(m.triangles, dtype=np.int64)
        cap_z = -8.0 if z_sign > 0 else 8.0
        # Find rim vertices near cap_z
        rim = np.where(np.abs(v_cur[:, 2] - cap_z) < 12.0)[0]
        if len(rim) >= 6:
            ang = np.arctan2(v_cur[rim, 1], v_cur[rim, 0])
            rim_ord = rim[np.argsort(ang)]
            c_idx = len(v_cur)
            v_ext = np.vstack([v_cur, [[0.0, 0.0, cap_z]]])
            cap_tris = []
            for i in range(len(rim_ord)):
                a = int(rim_ord[i])
                b = int(rim_ord[(i + 1) % len(rim_ord)])
                # Outward normal of cap faces -z_sign (away from cameras)
                cap_tris.append([c_idx, b, a] if z_sign > 0 else [c_idx, a, b])
            m.vertices = o3d.utility.Vector3dVector(v_ext)
            m.triangles = o3d.utility.Vector3iVector(np.vstack([t_cur, np.asarray(cap_tris, dtype=np.int64)]))
            m.compute_triangle_normals()
            m.compute_vertex_normals()
    return m


def test_stl_free_two_half_deformable_fusion(tmp_path: Path) -> None:
    """Two deformed pillow halves in arbitrary poses/scales fuse into a single watertight synthetic STL."""
    m1 = _make_pillow_half_mesh(z_sign=+1.0, squash_x=1.0, squash_y=1.0, add_table_cap=True)
    # Half 2 is squashed 8% wider in X, rotated arbitrarily in 3D, and scaled 0.015x (Metashape arbitrary units)
    m2 = _make_pillow_half_mesh(z_sign=-1.0, squash_x=1.07, squash_y=0.95, add_table_cap=True)

    R1 = Rotation.from_euler("xyz", [25, -18, 40], degrees=True).as_matrix()
    T1 = np.eye(4)
    T1[:3, :3] = 0.01 * R1
    T1[:3, 3] = [1.2, -0.5, 0.8]
    m1.transform(T1)
    cam1 = (T1[:3, :3] @ np.array([0.0, 0.0, 500.0])) + T1[:3, 3]

    R2 = Rotation.from_euler("xyz", [145, 22, -70], degrees=True).as_matrix()
    T2 = np.eye(4)
    T2[:3, :3] = 0.015 * R2
    T2[:3, 3] = [-2.0, 3.1, -1.4]
    m2.transform(T2)
    cam2 = (T2[:3, :3] @ np.array([0.0, 0.0, -500.0])) + T2[:3, 3]

    p1_mesh = tmp_path / "half1.obj"
    p2_mesh = tmp_path / "half2.obj"
    p1_cams = tmp_path / "cams1.json"
    p2_cams = tmp_path / "cams2.json"
    o3d.io.write_triangle_mesh(str(p1_mesh), m1)
    o3d.io.write_triangle_mesh(str(p2_mesh), m2)
    _write_fake_cameras_json(p1_cams, cam1)
    _write_fake_cameras_json(p2_cams, cam2)

    res = build_synthetic_master_stl_from_two_poses(
        pose1_mesh_path=p1_mesh,
        pose1_cameras_json=p1_cams,
        pose2_mesh_path=p2_mesh,
        pose2_cameras_json=p2_cams,
        work_dir=tmp_path / "work",
        target_size_mm=430.0,
        poisson_depth=7,
        samples_per_half=30000,
        render_diagnostic=False,
    )

    stl_p = Path(res["synthetic_stl_path"])
    assert stl_p.is_file()
    assert res["poisson_fusion"]["closed_no_holes"] is True
    assert res["poisson_fusion"]["boundary_vertices"] == 0
    assert res["poisson_fusion"]["faces"] > 5000
    # Elastic TPS must tighten the deformed rim seam significantly after anti-flap boundary erosion
    assert res["elastic_stitch"]["rim_median_gap_after_mm"] < 0.75 * res["elastic_stitch"]["rim_median_gap_before_mm"]
    # Output thickness Z must remain plump (NOT collapsed to a flat pancake!)
    sz = res["poisson_fusion"]["size_mm"]
    assert sz[2] > 100.0


def test_batch_auto_classifies_no_stl_two_pose_as_photo_only_soft(tmp_path: Path) -> None:
    art = tmp_path / "NO_STL_PILLOW"
    for sub in ("mat-tren", "mat-duoi"):
        p_dir = art / "jpg" / sub
        m_dir = art / "mask" / sub
        p_dir.mkdir(parents=True)
        m_dir.mkdir(parents=True)
        Image.new("RGB", (64, 64), (200, 190, 180)).save(p_dir / "01.jpg")
        Image.new("L", (64, 64), 255).save(m_dir / "01.png")

    scan = scan_artifact_folder(art)
    assert scan.valid is True
    assert scan.stl_path is None
    assert scan.recommended_mode == "photo-only-soft"
    assert len(scan.poses) == 2
