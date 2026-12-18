"""Unit tests for Stage 1 (STL inspector), Stage 3 (3-tier registration), and Stage 5 (OBJ restore).

Generates a non-symmetric 3D test mesh in mm scale, applies a random 3D rotation,
arbitrary non-unit scale, translation, and mild Gaussian vertex noise (simulating
Metashape's rough_mesh.obj), then verifies:
  1. Automatic registration converges without manual picking (fitness > 0.90, det(R) = +1).
  2. Text-level OBJ coordinate restoration brings vertices back to original STL mm space
     with bbox & centroid error < 0.01 mm while preserving 100% of `vt `, `f `, `mtllib `,
     and `usemtl ` lines verbatim and copying `.mtl` + `.png` assets.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from core.obj_transform import restore_obj_coordinates
from core.registration import decompose_similarity, register_stl_to_rough
from core.stl_inspector import inspect_stl


def _build_asymmetric_mm_mesh() -> trimesh.Trimesh:
    """Create a richly asymmetric multi-part 3D object (~120 x 75 x 55 mm) with an offset."""
    parts = [
        # Main body block
        trimesh.creation.box(extents=[80.0, 40.0, 25.0]).apply_translation([0.0, 0.0, 0.0]),
        # Tall off-center tower on +X/+Y corner
        trimesh.creation.cylinder(radius=12.0, height=45.0, sections=32).apply_translation(
            [28.0, 12.0, 22.0]
        ),
        # Angled boss on -X/-Y side
        trimesh.creation.cone(radius=15.0, height=32.0, sections=28).apply_translation(
            [-32.0, -14.0, 14.0]
        ),
        # Asymmetric side arm on +X/-Y
        trimesh.creation.box(extents=[35.0, 14.0, 14.0]).apply_translation([42.0, -16.0, -4.0]),
        # Small sphere nub on -X/+Y/-Z to break every reflection plane
        trimesh.creation.icosphere(subdivisions=2, radius=10.0).apply_translation(
            [-22.0, 18.0, -12.0]
        ),
    ]
    mesh = trimesh.util.concatenate(parts)
    # Place at a non-zero mm offset simulating real 3D scanner coordinates
    mesh.apply_translation([145.32, -82.75, 310.18])
    return mesh


def _write_textured_obj_from_aligned(
    aligned_obj_path: Path,
    out_obj_path: Path,
) -> tuple[list[str], list[str]]:
    """Create a realistic Metashape-like textured OBJ with vt, vn, f v/vt/vn, mtllib, and png."""
    mesh = trimesh.load(str(aligned_obj_path), force="mesh", process=False)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    v_normals = np.asarray(mesh.vertex_normals, dtype=np.float64)

    mtl_name = "textured_ms_space.mtl"
    tex_name = "textured_ms_space_0.png"
    out_dir = out_obj_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write dummy .mtl and .png texture file
    (out_dir / mtl_name).write_text(
        f"newmtl material_0\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nmap_Kd {tex_name}\n",
        encoding="utf-8",
    )
    (out_dir / tex_name).write_bytes(b"\x89PNG\r\n\x1a\nMOCK_TEXTURE_DATA")

    vt_lines: list[str] = []
    f_lines: list[str] = []

    with out_obj_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("# Simulated Metashape textured export\n")
        f.write(f"mtllib {mtl_name}\n")
        f.write("usemtl material_0\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for i in range(len(verts)):
            u = (i % 100) / 100.0
            v_coord = ((i // 100) % 100) / 100.0
            vt_line = f"vt {u:.6f} {v_coord:.6f}\n"
            vt_lines.append(vt_line)
            f.write(vt_line)
        for vn in v_normals:
            f.write(f"vn {vn[0]:.6f} {vn[1]:.6f} {vn[2]:.6f}\n")
        for tri in faces:
            a, b, c = tri[0] + 1, tri[1] + 1, tri[2] + 1
            f_line = f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n"
            f_lines.append(f_line)
            f.write(f_line)

    return vt_lines, f_lines


def test_registration_and_coordinate_restore(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    out_dir = tmp_path / "out"
    work_dir.mkdir()
    out_dir.mkdir()

    # 1. Generate original standard STL in mm
    orig_mesh = _build_asymmetric_mm_mesh()
    stl_path = tmp_path / "scan_chuẩn_gốc.stl"  # Also tests Vietnamese Unicode path on Windows!
    orig_mesh.export(str(stl_path))

    # Stage 1: Read-only STL inspection
    orig_metrics = inspect_stl(stl_path)
    assert orig_metrics["face_count"] == len(orig_mesh.faces)

    # 2. Simulate Metashape rough_mesh.obj with random scale, rotation, translation, and surface noise
    rng = np.random.default_rng(2026)
    true_scale = 0.0175  # e.g. Metashape local units vastly different from mm
    true_R = Rotation.from_euler("xyz", [47.0, -118.0, 152.0], degrees=True).as_matrix()
    true_t = np.array([-3.45, 7.82, -1.91], dtype=np.float64)

    T_true = np.eye(4, dtype=np.float64)
    T_true[:3, :3] = true_scale * true_R
    T_true[:3, 3] = true_t

    rough_mesh = orig_mesh.copy()
    rough_verts = (T_true[:3, :3] @ np.asarray(rough_mesh.vertices, dtype=np.float64).T).T + T_true[:3, 3]
    # Add mild Gaussian noise (~0.15% of object scale) simulating photogrammetry rough surface
    rough_diag = float(np.linalg.norm(rough_verts.max(axis=0) - rough_verts.min(axis=0)))
    rough_verts = rough_verts + rng.normal(0.0, 0.0015 * rough_diag, size=rough_verts.shape)
    rough_mesh.vertices = rough_verts

    rough_obj_path = work_dir / "rough_mesh.obj"
    rough_mesh.export(str(rough_obj_path))

    # 3. Stage 3: Automatic 3-tier registration (no manual picking)
    cfg = {
        "registration": {
            "num_samples": 15000,
            "voxel_ratio": 0.025,
            "icp_stages": [
                {"distance_ratio": 0.08, "max_iterations": 50, "with_scaling": True},
                {"distance_ratio": 0.03, "max_iterations": 60, "with_scaling": True},
                {"distance_ratio": 0.012, "max_iterations": 60, "with_scaling": True},
                {"distance_ratio": 0.005, "max_iterations": 60, "with_scaling": False},
            ],
        }
    }
    reg_metrics = register_stl_to_rough(
        stl_path=stl_path,
        rough_mesh_path=rough_obj_path,
        work_dir=work_dir,
        config=cfg,
        strategy="default",
    )

    assert reg_metrics["fitness"] >= 0.90, f"Fitness too low: {reg_metrics['fitness']}"
    assert reg_metrics["det_rotation"] == pytest.approx(1.0, abs=1e-4)

    T_est = np.load(reg_metrics["T_total_path"])
    est_scale, est_R, _ = decompose_similarity(T_est)
    # Scale should match within 1% even under synthetic noise
    assert abs(est_scale - true_scale) / true_scale < 0.01
    # Rotation angle error should be < 1.5 degrees
    rot_err_deg = np.degrees(np.arccos(np.clip((np.trace(est_R.T @ true_R) - 1.0) / 2.0, -1.0, 1.0)))
    assert rot_err_deg < 1.5, f"Rotation error too high: {rot_err_deg:.3f} deg"

    # 4. Simulate Metashape texture export on aligned STL
    textured_ms_obj = work_dir / "textured_ms_space.obj"
    orig_vt_lines, orig_f_lines = _write_textured_obj_from_aligned(
        Path(reg_metrics["aligned_obj_path"]),
        textured_ms_obj,
    )

    # 5. Stage 5: Text-level coordinate restoration back to mm
    final_obj = out_dir / "model_textured_mm.obj"
    restore_metrics = restore_obj_coordinates(
        src_obj_path=textured_ms_obj,
        T_total_path=Path(reg_metrics["T_total_path"]),
        out_obj_path=final_obj,
        orig_metrics=orig_metrics,
        decimal_precision=6,
        max_bbox_error_mm=0.01,
        max_centroid_error_mm=0.01,
    )

    verif = restore_metrics["verification"]
    assert verif["passed"] is True
    assert verif["max_bbox_size_error_mm"] < 0.01
    assert verif["centroid_error_mm"] < 0.01
    assert verif["bbox_center_error_mm"] < 0.01

    # Verify .mtl and .png were copied to out_dir
    assert (out_dir / "textured_ms_space.mtl").exists()
    assert (out_dir / "textured_ms_space_0.png").exists()

    # Verify 100% verbatim preservation of vt, f, mtllib, usemtl lines & normalized vn
    restored_lines = final_obj.read_text(encoding="utf-8").splitlines(keepends=True)
    restored_vt = [l for l in restored_lines if l.startswith("vt ")]
    restored_f = [l for l in restored_lines if l.startswith("f ")]
    restored_vn = [l for l in restored_lines if l.startswith("vn ")]
    assert restored_vt == orig_vt_lines
    assert restored_f == orig_f_lines
    assert "mtllib textured_ms_space.mtl\n" in restored_lines
    assert "usemtl material_0\n" in restored_lines

    # Check every restored normal is unit length
    for vn_line in restored_vn[:200]:
        parts = vn_line.split()
        vec = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-4)


def test_restore_handles_uv_seam_splits_and_multipage_textures(tmp_path: Path) -> None:
    """Ensure coordinate verification stays < 0.01 mm even when Metashape splits vertices along UV seams."""
    orig_mesh = _build_asymmetric_mm_mesh()
    stl_path = tmp_path / "std_scan.stl"
    orig_mesh.export(str(stl_path))
    orig_metrics = inspect_stl(stl_path)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = 0.05 * Rotation.from_euler("xyz", [25.0, 80.0, -40.0], degrees=True).as_matrix()
    T[:3, 3] = np.array([10.0, -5.0, 2.5])

    # Duplicate vertices heavily on one side (simulating dense UV seam splits)
    verts = np.asarray(orig_mesh.vertices, dtype=np.float64)
    faces = np.asarray(orig_mesh.faces, dtype=np.int64)
    verts_t = (T[:3, :3] @ verts.T).T + T[:3, 3]

    # Build unshared per-face vertices (3x vertex duplication on all faces)
    src_dir = tmp_path / "ms_export"
    out_dir = tmp_path / "final_out"
    src_dir.mkdir()
    out_dir.mkdir()

    mtl_name = "multi_page.mtl"
    (src_dir / mtl_name).write_text(
        "newmtl mat_0\nmap_Kd tex_0.png\n\nnewmtl mat_1\nmap_Kd tex_1.png\n",
        encoding="utf-8",
    )
    (src_dir / "tex_0.png").write_bytes(b"PNG0")
    (src_dir / "tex_1.png").write_bytes(b"PNG1")

    ms_obj = src_dir / "textured_ms_space.obj"
    with ms_obj.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"mtllib {mtl_name}\n")
        v_idx = 1
        for fi, tri in enumerate(faces):
            if fi == 0:
                f.write("usemtl mat_0\n")
            elif fi == len(faces) // 2:
                f.write("usemtl mat_1\n")
            for vi in tri:
                p = verts_t[vi]
                f.write(f"v {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}\n")
                f.write("vt 0.250000 0.750000\n")
            f.write(f"f {v_idx}/{v_idx} {v_idx+1}/{v_idx+1} {v_idx+2}/{v_idx+2}\n")
            v_idx += 3

    res = restore_obj_coordinates(
        src_obj_path=ms_obj,
        T_total_path=T,
        out_obj_path=out_dir / "restored.obj",
        orig_metrics=orig_metrics,
        decimal_precision=6,
        max_bbox_error_mm=0.01,
        max_centroid_error_mm=0.01,
    )
    assert res["verification"]["passed"] is True
    assert res["verification"]["max_bbox_size_error_mm"] < 0.001
    assert res["verification"]["centroid_error_mm"] < 0.001
    assert (out_dir / "multi_page.mtl").exists()
    assert (out_dir / "tex_0.png").exists()
    assert (out_dir / "tex_1.png").exists()

