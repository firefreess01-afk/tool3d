"""Unit tests for renderer (6-view offscreen grid), HITL Umeyama solver, state machine, and CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from core.hitl_picker import umeyama_similarity
from core.renderer import render_registration_overlay
from core.state import PipelineState
from main import build_parser


def test_umeyama_similarity_exact_recovery() -> None:
    rng = np.random.default_rng(7)
    src = rng.uniform(-50.0, 50.0, size=(5, 3))
    scale = 0.042
    R = Rotation.from_euler("zyx", [135.0, -60.0, 22.0], degrees=True).as_matrix()
    t = np.array([12.5, -8.3, 4.1], dtype=np.float64)

    tgt = scale * (R @ src.T).T + t
    T_est = umeyama_similarity(src, tgt)

    T_true = np.eye(4, dtype=np.float64)
    T_true[:3, :3] = scale * R
    T_true[:3, 3] = t

    assert np.allclose(T_est, T_true, atol=1e-9)
    assert np.linalg.det(T_est[:3, :3] / scale) == pytest.approx(1.0, abs=1e-9)


def test_offscreen_6view_overlay_render(tmp_path: Path) -> None:
    mesh_a = trimesh.creation.box(extents=[10.0, 6.0, 4.0])
    mesh_b = trimesh.creation.box(extents=[10.1, 6.1, 4.1]).apply_translation([0.05, 0.0, 0.0])

    path_a = tmp_path / "aligned.obj"
    path_b = tmp_path / "rough.obj"
    out_png = tmp_path / "qa_reg_overlay.png"
    mesh_a.export(str(path_a))
    mesh_b.export(str(path_b))

    saved = render_registration_overlay(
        aligned_stl_path=path_a,
        rough_mesh_path=path_b,
        out_png_path=out_png,
        width=320,
        height=240,
        fitness=0.98,
        rmse_ratio=0.004,
    )
    assert saved.exists()
    img = Image.open(saved)
    assert img.width > 900 and img.height > 500
    arr = np.asarray(img)
    # Verify rendered image is not uniform/blank
    assert float(arr.std()) > 10.0


def test_pipeline_state_resume(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    state = PipelineState.load_or_create(
        work_dir=work_dir,
        stl_path=tmp_path / "model.stl",
        photos_dir=tmp_path / "photos",
        out_dir=tmp_path / "out",
        resume=False,
    )
    assert not state.is_stage_done("stage2_metashape_align")
    state.mark_stage_done("stage2_metashape_align", {"aligned_ratio": 0.95})

    resumed = PipelineState.load_or_create(
        work_dir=work_dir,
        stl_path=tmp_path / "model.stl",
        photos_dir=tmp_path / "photos",
        out_dir=tmp_path / "out",
        resume=True,
    )
    assert resumed.is_stage_done("stage2_metashape_align")
    assert resumed.data["resumed_count"] == 1
    assert resumed.get_stage_metrics("stage2_metashape_align")["aligned_ratio"] == 0.95


def test_cli_argument_parser() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["--stl", "a.stl", "--photos", "imgs", "--out", "out_dir", "--resume", "--no-vlm"]
    )
    assert args.stl == Path("a.stl")
    assert args.resume is True
    assert args.no_vlm is True
    assert args.use_vlm is False
    assert args.use_rough_mesh is False


def test_tie_points_registration_with_outliers(tmp_path: Path) -> None:
    """Verify fast Tie-Points -> STL registration handles random scale/rotation + 5% outlier noise."""
    import open3d as o3d
    from core.registration import decompose_similarity, register_stl_to_tie_points
    from tests.test_registration_and_restore import _build_asymmetric_mm_mesh

    orig_mesh = _build_asymmetric_mm_mesh()
    stl_path = tmp_path / "std_artifact.stl"
    orig_mesh.export(str(stl_path))

    # Simulate Metashape Tie Points in arbitrary local space (~12k surface pts + 400 outlier pts)
    rng = np.random.default_rng(123)
    pts_stl, _ = trimesh.sample.sample_surface(orig_mesh, 12000)
    pts_stl = np.asarray(pts_stl, dtype=np.float64)

    true_scale_ms_to_stl = 85.0  # Metashape unit -> mm
    true_R = Rotation.from_euler("xyz", [-35.0, 125.0, 72.0], degrees=True).as_matrix()
    true_t = np.array([25.0, -40.0, 18.0], dtype=np.float64)
    T_true = np.eye(4, dtype=np.float64)
    T_true[:3, :3] = true_scale_ms_to_stl * true_R
    T_true[:3, 3] = true_t
    T_stl_to_ms = np.linalg.inv(T_true)

    tp_surface_ms = (T_stl_to_ms[:3, :3] @ pts_stl.T).T + T_stl_to_ms[:3, 3]
    tp_surface_ms += rng.normal(0.0, 0.001, size=tp_surface_ms.shape)
    outliers_ms = rng.uniform(-3.0, 3.0, size=(400, 3)) + tp_surface_ms.mean(axis=0)
    tp_all = np.vstack([tp_surface_ms, outliers_ms])

    tp_ply = tmp_path / "tie_points.ply"
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(tp_all)
    o3d.io.write_point_cloud(str(tp_ply), pcd, write_ascii=False)

    cfg = {
        "registration": {"num_samples": 30000, "voxel_ratio": 0.025},
        "cloudcompare": {"icp_backend": "python", "icp_overlap_percent": 90, "icp_max_iterations": 60},
    }
    res = register_stl_to_tie_points(
        stl_path=stl_path,
        tie_points_ply=tp_ply,
        cameras_json_path=None,
        work_dir=tmp_path / "work",
        config=cfg,
    )
    assert res["fitness"] >= 0.90
    assert res["median_error_mm"] < 0.5
    T_est = np.load(res["T_ms_to_stl_path"])
    est_s, est_R, _ = decompose_similarity(T_est)
    assert abs(est_s - true_scale_ms_to_stl) / true_scale_ms_to_stl < 0.01
    rot_err = np.degrees(np.arccos(np.clip((np.trace(est_R.T @ true_R) - 1.0) / 2.0, -1.0, 1.0)))
    assert rot_err < 1.0

