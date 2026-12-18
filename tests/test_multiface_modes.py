"""Comprehensive synthetic 2-sided unit tests for all 3 multi-face / multi-material modes:
  1. Mode A (`rigid-multiface`): Two independently flipped poses mapped onto 1 standard STL.
  2. Mode B (`thin-2sided`): Ultra-thin 2-sided plaque (200x120x2 mm) — verifies side-hint
     anti-flip, 2D Silhouette/Chamfer contour optimization, and 0.0% front/back color bleed-through.
  3. Mode C (`soft-deformable`): Soft pillow mesh with synthetic 12 mm flattening/shift — verifies
     Shared-UV 3D Thin-Plate Spline warp (>70% error reduction, 100% verbatim UV preservation),
     5-level Laplacian Multi-Band UV Blending, and 0.000000 mm restore onto original STL.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from core.multiface_orchestrator import _write_final_master_obj_and_mtl, discover_pose_dirs
from core.multiface_registration import (
    enforce_pose_side_hint,
    refine_thin_pose_by_silhouette_chamfer,
)
from core.nonrigid_warp import warp_mesh_nonrigid_tps
from core.obj_transform import verify_direct_obj_against_stl
from core.registration import decompose_similarity, register_stl_to_tie_points
from core.silhouette_qa import project_points_metashape, rasterize_points_silhouette
from core.stl_inspector import inspect_stl
from core.uv_blender import (
    blend_soft_multipose_uv_textures,
    blend_thin_2sided_uv_textures,
    detect_thin_normal_axis,
)
from main import build_parser
from tests.test_registration_and_restore import _build_asymmetric_mm_mesh


def _make_lookat_c2w(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Build Metashape/OpenCV camera-to-world 4x4 matrix (+Z forward, +X right, +Y down)."""
    z_axis = target - eye
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, up)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.cross(z_axis, np.array([1.0, 0.0, 0.0]))
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    M = np.eye(4, dtype=np.float64)
    M[:3, 0] = x_axis
    M[:3, 1] = y_axis
    M[:3, 2] = z_axis
    M[:3, 3] = eye
    return M


def _write_box_with_front_back_uv(mesh: trimesh.Trimesh, out_obj: Path) -> None:
    """Write a 2-sided box/plaque OBJ with non-overlapping UV islands:
    - Front (+Z) faces mapped to u in [0.05, 0.45], v in [0.10, 0.90]
    - Back  (-Z) faces mapped to u in [0.55, 0.95], v in [0.10, 0.90]
    - Rim faces mapped to u in [0.47, 0.53], v in [0.10, 0.90]
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    f_normals = np.asarray(mesh.face_normals, dtype=np.float64)

    xmin, ymin = verts[:, 0].min(), verts[:, 1].min()
    xspan = max(1e-6, verts[:, 0].max() - xmin)
    yspan = max(1e-6, verts[:, 1].max() - ymin)

    out_obj.parent.mkdir(parents=True, exist_ok=True)
    with out_obj.open("w", encoding="utf-8", newline="\n") as f:
        f.write("usemtl material_0\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        vt_idx = 1
        face_lines: list[str] = []
        for fi, tri in enumerate(faces):
            nz = float(f_normals[fi, 2])
            vt_ids = []
            for vi in tri:
                nx = (verts[vi, 0] - xmin) / xspan
                ny = (verts[vi, 1] - ymin) / yspan
                if nz > 0.5:
                    u = 0.05 + 0.40 * nx
                elif nz < -0.5:
                    u = 0.55 + 0.40 * nx
                else:
                    u = 0.47 + 0.06 * nx
                v_c = 0.10 + 0.80 * ny
                f.write(f"vt {u:.6f} {v_c:.6f}\n")
                vt_ids.append(vt_idx)
                vt_idx += 1
            face_lines.append(
                f"f {tri[0]+1}/{vt_ids[0]} {tri[1]+1}/{vt_ids[1]} {tri[2]+1}/{vt_ids[2]}\n"
            )
        for fl in face_lines:
            f.write(fl)


def test_mode_a_rigid_multiface_two_poses(tmp_path: Path) -> None:
    """Mode A: Verify 2 independently flipped poses map cleanly onto 1 single standard STL."""
    orig_mesh = _build_asymmetric_mm_mesh()
    stl_path = tmp_path / "rigid_2sided.stl"
    orig_mesh.export(str(stl_path))

    pts_stl, _ = trimesh.sample.sample_surface(orig_mesh, 14000)
    pts_stl = np.asarray(pts_stl, dtype=np.float64)
    rng = np.random.default_rng(101)

    pose_specs = [
        ("pose_1", 65.0, [25.0, -40.0, 110.0], np.array([15.0, -20.0, 30.0])),
        ("pose_2", 140.0, [-155.0, 35.0, -70.0], np.array([-45.0, 60.0, -25.0])),
    ]

    cfg = {
        "registration": {"num_samples": 30000, "voxel_ratio": 0.025},
        "cloudcompare": {"icp_backend": "python", "icp_overlap_percent": 90, "icp_max_iterations": 60},
    }

    for pid, true_scale, euler_deg, true_t in pose_specs:
        true_R = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
        T_true_ms_to_stl = np.eye(4, dtype=np.float64)
        T_true_ms_to_stl[:3, :3] = true_scale * true_R
        T_true_ms_to_stl[:3, 3] = true_t
        T_stl_to_ms = np.linalg.inv(T_true_ms_to_stl)

        tp_ms = (T_stl_to_ms[:3, :3] @ pts_stl.T).T + T_stl_to_ms[:3, 3]
        tp_ms += rng.normal(0.0, 0.0008, size=tp_ms.shape)

        p_dir = tmp_path / pid
        p_dir.mkdir()
        tp_ply = p_dir / "tie_points.ply"
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(tp_ms)
        o3d.io.write_point_cloud(str(tp_ply), pcd, write_ascii=False)

        res = register_stl_to_tie_points(
            stl_path=stl_path,
            tie_points_ply=tp_ply,
            cameras_json_path=None,
            work_dir=p_dir / "work",
            config=cfg,
        )
        T_est = np.load(res["T_ms_to_stl_path"])
        s_est, R_est, _ = decompose_similarity(T_est)
        assert abs(s_est - true_scale) / true_scale < 0.01
        rot_err = np.degrees(np.arccos(np.clip((np.trace(R_est.T @ true_R) - 1.0) / 2.0, -1.0, 1.0)))
        assert rot_err < 1.0, f"{pid} rotation error too high: {rot_err:.2f} deg"


def test_mode_b_thin_2sided_contour_align_and_zero_bleed(tmp_path: Path) -> None:
    """Mode B: Thin 200x120x2 mm plaque — verifies side-hint anti-flip, 2D contour alignment, and 0% bleed."""
    # Ultra-thin 2-sided embroidery plaque / card
    plaque = trimesh.creation.box(extents=[200.0, 120.0, 2.0])
    plaque_uv_obj = tmp_path / "plaque_master_uv.obj"
    _write_box_with_front_back_uv(plaque, plaque_uv_obj)

    pts_stl, _ = trimesh.sample.sample_surface(plaque, 30000)
    pts_stl = np.asarray(pts_stl, dtype=np.float64)

    # 1. Verify thin normal axis auto-detection == +/-Z
    axis = detect_thin_normal_axis(pts_stl)
    assert abs(axis[2]) > 0.99

    # 2. Generate 6 calibrated cameras viewing Front (+Z) & their ground-truth silhouette masks
    sensor = {"key": 0, "width": 1000, "height": 800, "f": 950.0, "cx": 0.0, "cy": 0.0}
    cam_positions_stl = [
        np.array([0.0, 0.0, 360.0]),
        np.array([120.0, 70.0, 340.0]),
        np.array([-120.0, 70.0, 340.0]),
        np.array([120.0, -70.0, 340.0]),
        np.array([-120.0, -70.0, 340.0]),
        np.array([0.0, 140.0, 320.0]),
    ]

    # Put Metashape cameras in an arbitrary rotated/scaled chunk space
    T_true_ms_to_stl = np.eye(4, dtype=np.float64)
    T_true_ms_to_stl[:3, :3] = 50.0 * Rotation.from_euler("xyz", [18.0, -22.0, 35.0], degrees=True).as_matrix()
    T_true_ms_to_stl[:3, 3] = np.array([12.0, -8.0, 5.0])
    T_stl_to_ms = np.linalg.inv(T_true_ms_to_stl)
    s_inv, R_inv, t_inv = decompose_similarity(T_stl_to_ms)

    masks_dir = tmp_path / "front_masks"
    masks_dir.mkdir()
    cams_list = []
    for i, eye_stl in enumerate(cam_positions_stl):
        M_c2w_stl = _make_lookat_c2w(eye_stl, np.zeros(3), np.array([0.0, 1.0, 0.0]))
        u, v, _ = project_points_metashape(pts_stl, M_c2w_stl[:3, :3], M_c2w_stl[:3, 3], sensor, scale=1.0)
        gt_sil = rasterize_points_silhouette(u, v, sensor["width"], sensor["height"], dilate_radius=2)
        m_path = masks_dir / f"cam_{i:02d}_mask.png"
        Image.fromarray((gt_sil.astype(np.uint8) * 255), mode="L").save(m_path)

        # Express camera in Metashape space
        M_c2w_ms = np.eye(4, dtype=np.float64)
        M_c2w_ms[:3, :3] = R_inv @ M_c2w_stl[:3, :3]
        M_c2w_ms[:3, 3] = s_inv * (R_inv @ M_c2w_stl[:3, 3]) + t_inv
        cams_list.append(
            {
                "key": i,
                "label": f"cam_{i:02d}",
                "enabled": True,
                "aligned": True,
                "sensor_key": 0,
                "photo_path": None,
                "mask_path": str(m_path),
                "transform_c2w": M_c2w_ms.flatten().tolist(),
            }
        )

    cams_json = tmp_path / "front_cameras.json"
    cams_json.write_text(json.dumps({"sensors": {"0": sensor}, "cameras": cams_list}), encoding="utf-8")

    # 3. Deliberately flip 180 deg onto the WRONG side + add in-plane slide (6mm) + 3 deg twist + 3% scale error
    T_flip_wrong = np.eye(4, dtype=np.float64)
    T_flip_wrong[:3, :3] = Rotation.from_euler("x", 180.0, degrees=True).as_matrix()
    T_pert = np.eye(4, dtype=np.float64)
    T_pert[:3, :3] = 1.03 * Rotation.from_euler("xyz", [1.0, -1.0, 3.0], degrees=True).as_matrix()
    T_pert[:3, 3] = np.array([6.0, -4.5, 2.0])
    T_bad_init = T_pert @ T_flip_wrong @ T_true_ms_to_stl

    # Side-hint must flip cameras cleanly back onto +Z (front)
    T_sided = enforce_pose_side_hint(T_bad_init, cams_json, pts_stl, thin_axis=axis, side_sign=+1)
    # 2D Silhouette/Chamfer contour optimizer must pull IoU up sharply!
    T_opt, info = refine_thin_pose_by_silhouette_chamfer(
        stl_pts=pts_stl,
        cameras_json_path=cams_json,
        T_ms_to_stl_init=T_sided,
        max_views=6,
        render_scale=0.30,
        max_evals=160,
    )
    assert info["iou_after"] > info["iou_before"]
    assert info["iou_after"] >= 0.94, f"Thin contour alignment IoU too low: {info}"

    # 4. Verify Normal-Gated UV blending achieves STRICT 0.0% front/back color bleed-through!
    tex_size = 256
    front_tex = tmp_path / "tex_front.png"
    back_tex = tmp_path / "tex_back.png"
    blended_tex = tmp_path / "tex_blended_thin.png"

    # Front texture is pure RED; Back texture is pure BLUE
    red_img = np.zeros((tex_size, tex_size, 4), dtype=np.uint8)
    red_img[:, :] = [240, 20, 20, 255]
    blue_img = np.zeros((tex_size, tex_size, 4), dtype=np.uint8)
    blue_img[:, :] = [20, 40, 240, 255]
    Image.fromarray(red_img, mode="RGBA").save(front_tex)
    Image.fromarray(blue_img, mode="RGBA").save(back_tex)

    b_info = blend_thin_2sided_uv_textures(
        master_uv_obj_path=plaque_uv_obj,
        front_tex_path=front_tex,
        back_tex_path=back_tex,
        out_tex_path=blended_tex,
        thin_axis=axis,
        edge_band=0.20,
    )
    assert b_info["uv_front_ratio"] > 0.35
    assert b_info["uv_back_ratio"] > 0.35

    out_arr = np.asarray(Image.open(blended_tex).convert("RGB"))
    # Front interior island: u in [0.12, 0.38] -> cols [31, 97], rows [40, 215] -> MUST be 100% pure RED!
    front_patch = out_arr[40:215, 31:97]
    assert np.all(front_patch[:, :, 0] == 240)
    assert np.all(front_patch[:, :, 2] == 20)

    # Back interior island: u in [0.62, 0.88] -> cols [159, 225], rows [40, 215] -> MUST be 100% pure BLUE!
    back_patch = out_arr[40:215, 159:225]
    assert np.all(back_patch[:, :, 0] == 20)
    assert np.all(back_patch[:, :, 2] == 240)


def test_mode_c_soft_deformable_tps_warp_and_multiband_blend(tmp_path: Path) -> None:
    """Mode C: Soft pillow with 12 mm flattening — verifies TPS warp, Shared-UV preservation & Laplacian blend."""
    # Create a smooth subdivided pillow/cushion mesh (~220x150x60 mm)
    pillow = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    pillow.vertices = pillow.vertices * np.array([110.0, 75.0, 30.0])
    stl_path = tmp_path / "soft_pillow.stl"
    pillow.export(str(stl_path))
    orig_metrics = inspect_stl(stl_path)

    # Write Master OBJ with Shared UV (top hemisphere u in [0.05, 0.45], bottom hemisphere u in [0.55, 0.95])
    master_uv_obj = tmp_path / "master_with_uv.obj"
    _write_box_with_front_back_uv(pillow, master_uv_obj)
    orig_lines = master_uv_obj.read_text(encoding="utf-8").splitlines(keepends=True)
    orig_vt = [l for l in orig_lines if l.startswith("vt ")]
    orig_f = [l for l in orig_lines if l.startswith("f ")]

    # Simulate Pose 1 deformed rough_mesh (squashed 12 mm on bottom/sides + smooth elastic bulge)
    deformed = pillow.copy()
    v = np.asarray(deformed.vertices, dtype=np.float64).copy()
    # Smooth non-rigid deformation (pillow resting on table + 10 mm side slump)
    v[:, 2] += np.where(v[:, 2] < 0, 0.35 * np.abs(v[:, 2]), -0.05 * v[:, 2])
    v[:, 0] += 8.0 * np.sin(v[:, 1] / 50.0)
    v[:, 1] += 6.0 * np.cos(v[:, 0] / 70.0)

    # Place deformed rough mesh in arbitrary Metashape space (scale=0.02, rotated)
    T_stl_to_ms = np.eye(4, dtype=np.float64)
    T_stl_to_ms[:3, :3] = 0.02 * Rotation.from_euler("xyz", [30.0, -15.0, 45.0], degrees=True).as_matrix()
    T_stl_to_ms[:3, 3] = np.array([1.2, -0.8, 0.5])
    deformed.vertices = (T_stl_to_ms[:3, :3] @ v.T).T + T_stl_to_ms[:3, 3]

    rough_path = tmp_path / "rough_pose1.obj"
    deformed.export(str(rough_path))

    # Pose 1 cameras looking from +Z (top) transformed to MS space
    top_cams_stl = np.array([[0, 0, 350], [150, 0, 300], [-150, 0, 300], [0, 150, 300]], dtype=np.float64)
    top_cams_ms = (T_stl_to_ms[:3, :3] @ top_cams_stl.T).T + T_stl_to_ms[:3, 3]

    warped_obj = tmp_path / "warped_pose1.obj"
    warp_metrics = warp_mesh_nonrigid_tps(
        master_uv_obj_path=master_uv_obj,
        target_rough_mesh_path=rough_path,
        T_stl_to_ms=T_stl_to_ms,
        out_warped_obj_path=warped_obj,
        camera_centers_ms=top_cams_ms,
        num_anchors=240,
        max_displacement_ratio=0.12,
        smoothing_ratio=0.01,
        iterations=3,
    )

    # 1. Non-rigid TPS warp must dramatically reduce surface error onto deformed rough_mesh!
    assert warp_metrics["error_reduction_pct"] > 70.0, f"Weak TPS reduction: {warp_metrics}"
    assert warp_metrics["max_deform_mm"] > 5.0

    # 2. Shared UV `vt` and `f` lines must remain 100% verbatim!
    warped_lines = warped_obj.read_text(encoding="utf-8").splitlines(keepends=True)
    assert [l for l in warped_lines if l.startswith("vt ")] == orig_vt
    assert [l for l in warped_lines if l.startswith("f ")] == orig_f

    # 3. Test 5-level Multi-Band Laplacian UV Blending across Pose 1 (top) & Pose 2 (bottom)
    vis1 = np.load(warp_metrics["vis_weight_path"])
    def1 = np.load(warp_metrics["deform_mag_path"])
    # Pose 2 sees the opposite side (-Z) cleanly with low deformation on bottom
    vis2 = np.clip(1.0 - vis1, 0.0, 1.0)
    def2 = np.maximum(0.0, float(def1.max()) - def1)

    tex_sz = 256
    tex1 = tmp_path / "tex_pose1.png"
    tex2 = tmp_path / "tex_pose2.png"
    img1 = np.zeros((tex_sz, tex_sz, 4), dtype=np.uint8)
    img1[:, :] = [210, 160, 110, 255]  # Warm tan fabric on top
    img2 = np.zeros((tex_sz, tex_sz, 4), dtype=np.uint8)
    img2[:, :] = [110, 150, 200, 255]  # Cool blue fabric on back
    Image.fromarray(img1, mode="RGBA").save(tex1)
    Image.fromarray(img2, mode="RGBA").save(tex2)

    blended_png = tmp_path / "blended_soft.png"
    b_info = blend_soft_multipose_uv_textures(
        master_uv_obj_path=master_uv_obj,
        pose_tex_paths=[tex1, tex2],
        pose_vis_weights=[vis1, vis2],
        pose_deform_mm=[def1, def2],
        out_tex_path=blended_png,
        deform_penalty=0.25,
        pyramid_levels=5,
    )
    assert b_info["painted_ratio"] == 1.0
    assert blended_png.exists()

    # 4. Re-attach blended texture onto UNDEFORMED master_with_uv.obj and verify < 0.01 mm exact match!
    out_dir = tmp_path / "final_soft_out"
    final_obj = out_dir / "pillow_textured.obj"
    mtl_path, tex_list = _write_final_master_obj_and_mtl(master_uv_obj, [blended_png], final_obj)
    assert mtl_path.exists()
    assert len(tex_list) == 1 and tex_list[0].exists()

    verif = verify_direct_obj_against_stl(final_obj, orig_metrics, max_bbox_error_mm=0.01, max_centroid_error_mm=0.01)
    assert verif["verification"]["passed"] is True
    assert verif["verification"]["max_bbox_size_error_mm"] < 0.001
    assert verif["verification"]["centroid_error_mm"] < 0.001


def test_multiface_cli_and_pose_discovery(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--artifact-type", "soft-deformable",
            "--stl", "pillow.stl",
            "--poses", "p1/jpg", "p2/jpg",
            "--pose-masks", "p1/mask", "p2/mask",
            "--out", "out",
        ]
    )
    assert args.artifact_type == "soft-deformable"
    assert len(args.poses) == 2
    assert len(args.pose_masks) == 2

    # Auto-discovery from parent folder containing pose_1/ & pose_2/
    (tmp_path / "pose_1" / "jpg").mkdir(parents=True)
    (tmp_path / "pose_1" / "mask").mkdir(parents=True)
    (tmp_path / "pose_2" / "jpg").mkdir(parents=True)
    discovered = discover_pose_dirs(poses=None, pose_masks=None, photos_parent=tmp_path)
    assert len(discovered) == 2
    assert discovered[0]["pose_id"] == "pose_1"
    assert discovered[0]["masks_dir"] == (tmp_path / "pose_1" / "mask").resolve()
    assert discovered[1]["masks_dir"] is None


def test_hemisphere_gate_activates_on_tall_cylinder_with_shared_walls(tmp_path: Path) -> None:
    """Regression test: tall upright object where BOTH poses see all 360-deg side walls.

    Pose 0 (upright) must keep 100% untouched pixels on Top +Z & all side walls;
    Pose 1 (flipped) must keep 100% untouched pixels on Bottom -Z, with ZERO 50/50 wall ghosting!
    """
    cyl = trimesh.creation.box(extents=[120.0, 120.0, 150.0])  # tall_ratio = 1.25 > 0.70
    cyl_obj = tmp_path / "tall_cyl_uv.obj"
    _write_box_with_front_back_uv(cyl, cyl_obj)

    verts = np.asarray(cyl.vertices, dtype=np.float64)
    normals = np.asarray(cyl.vertex_normals, dtype=np.float64)
    # Both poses see all vertical side walls (vis ~ 0.9), while Pose 0 sees Top +Z and Pose 1 sees Bot -Z
    vis0 = np.where(normals[:, 2] < -0.5, 0.05, 0.95).astype(np.float32)
    vis1 = np.where(normals[:, 2] > 0.5, 0.05, 0.95).astype(np.float32)
    def_zero = np.zeros(len(verts), dtype=np.float32)

    tex_sz = 256
    t0 = tmp_path / "p0.png"
    t1 = tmp_path / "p1.png"
    img0 = np.full((tex_sz, tex_sz, 4), [220, 40, 40, 255], dtype=np.uint8)   # Pure RED (Pose 0)
    img1 = np.full((tex_sz, tex_sz, 4), [40, 40, 220, 255], dtype=np.uint8)   # Pure BLUE (Pose 1)
    Image.fromarray(img0, mode="RGBA").save(t0)
    Image.fromarray(img1, mode="RGBA").save(t1)

    out_png = tmp_path / "blended_cyl.png"
    blend_soft_multipose_uv_textures(
        master_uv_obj_path=cyl_obj,
        pose_tex_paths=[t0, t1],
        pose_vis_weights=[vis0, vis1],
        pose_deform_mm=[def_zero, def_zero],
        out_tex_path=out_png,
        deform_penalty=0.0,
        pyramid_levels=4,
        hemisphere_gate=True,
    )
    arr = np.asarray(Image.open(out_png).convert("RGB"))
    # Top (+Z) island is u in [0.05, 0.45], side wall rim is u in [0.47, 0.53], Bottom (-Z) is u in [0.55, 0.95]
    top_rgb = arr[64:192, 30:100].mean(axis=(0, 1))
    wall_rgb = arr[64:192, 122:134].mean(axis=(0, 1))
    bot_rgb = arr[64:192, 160:230].mean(axis=(0, 1))
    # Top & vertical side walls must stay 100% pure Pose 0 RED (zero Pose 1 BLUE bleed!)
    assert top_rgb[0] > 210 and top_rgb[2] < 50, f"Top leaked Pose 1: {top_rgb}"
    assert wall_rgb[0] > 200 and wall_rgb[2] < 60, f"Side wall leaked Pose 1: {wall_rgb}"
    # Bottom must stay 100% pure Pose 1 BLUE (zero Pose 0 RED bleed!)
    assert bot_rgb[2] > 210 and bot_rgb[0] < 50, f"Bottom leaked Pose 0: {bot_rgb}"


def test_out_of_mask_silhouette_bleed_filter_strips_deformed_rim_smears(tmp_path: Path) -> None:
    """Ensure out-of-mask rim smears on deformed Pose 1 are stripped and filled from clean interior cloth."""
    plaque = trimesh.creation.box(extents=[200.0, 120.0, 10.0]).subdivide()
    uv_obj = tmp_path / "pillow_rim_uv.obj"
    _write_box_with_front_back_uv(plaque, uv_obj)

    verts = np.asarray(plaque.vertices, dtype=np.float64)
    normals = np.asarray(plaque.vertex_normals, dtype=np.float64)
    vis0 = np.where(normals[:, 2] > 0.3, 0.95, 0.05).astype(np.float32)
    vis1 = np.where(normals[:, 2] < -0.3, 0.95, 0.05).astype(np.float32)
    def0 = np.zeros(len(verts), dtype=np.float32)
    def1 = np.full(len(verts), 10.0, dtype=np.float32)
    # Mark right half of bottom face (x > 40) as out-of-mask (in_mask_ratio = 0.2)
    imr1 = np.where(verts[:, 0] > 40.0, 0.20, 0.98).astype(np.float32)

    tex_sz = 256
    t0 = tmp_path / "p0.png"
    t1 = tmp_path / "p1.png"
    img0 = np.full((tex_sz, tex_sz, 4), [230, 230, 230, 255], dtype=np.uint8)
    img1 = np.full((tex_sz, tex_sz, 4), [235, 235, 235, 255], dtype=np.uint8)
    # Inject bright blue smear on the out-of-mask right portion of the bottom UV island (u in [0.80, 0.95])
    img1[:, 200:246] = [10, 60, 240, 255]
    Image.fromarray(img0, mode="RGBA").save(t0)
    Image.fromarray(img1, mode="RGBA").save(t1)

    out_png = tmp_path / "blended_clean.png"
    blend_soft_multipose_uv_textures(
        master_uv_obj_path=uv_obj,
        pose_tex_paths=[t0, t1],
        pose_vis_weights=[vis0, vis1],
        pose_deform_mm=[def0, def1],
        out_tex_path=out_png,
        deform_penalty=0.25,
        pyramid_levels=4,
        hemisphere_gate=True,
        pose_in_mask_ratios=[None, imr1],
        in_mask_threshold=0.80,
    )
    arr = np.asarray(Image.open(out_png).convert("RGB"))
    # The previously smeared blue strip on the bottom UV island (cols 215..238) must now be clean neutral cloth!
    cleaned_strip = arr[64:192, 215:238].mean(axis=(0, 1))
    assert cleaned_strip[0] > 180 and cleaned_strip[1] > 180 and cleaned_strip[2] > 180, (
        f"Out-of-mask blue smear was NOT cleaned: {cleaned_strip}"
    )


def test_fill_holes_3d_continues_local_shading_instead_of_far_neutral_cloth(tmp_path: Path) -> None:
    """An unseen crease inside a dark (shadowed) face is filled from nearby dark surface in 3D,
    not with bright "clean neutral cloth" found elsewhere in the UV atlas."""
    plaque = trimesh.creation.box(extents=[200.0, 120.0, 10.0])
    for _ in range(4):
        plaque = plaque.subdivide()
    uv_obj = tmp_path / "dark_face_uv.obj"
    _write_box_with_front_back_uv(plaque, uv_obj)
    normals = np.asarray(plaque.vertex_normals, dtype=np.float64)
    vis0 = np.where(normals[:, 2] > 0.3, 0.95, 0.05).astype(np.float32)
    vis1 = np.where(normals[:, 2] < -0.3, 0.95, 0.05).astype(np.float32)
    zero = np.zeros(len(plaque.vertices), dtype=np.float32)

    tex_sz = 256
    img0 = np.full((tex_sz, tex_sz, 4), [230, 230, 230, 255], dtype=np.uint8)
    img0[:, 10:118] = [70, 70, 70, 255]  # front (+Z) island in shadow
    img0[110:150, 50:80] = [0, 0, 0, 255]  # unpainted crease (Metashape opaque black)
    img1 = np.full((tex_sz, tex_sz, 4), [235, 235, 235, 255], dtype=np.uint8)
    t0, t1 = tmp_path / "p0.png", tmp_path / "p1.png"
    Image.fromarray(img0, mode="RGBA").save(t0)
    Image.fromarray(img1, mode="RGBA").save(t1)

    def _run(fill: bool) -> np.ndarray:
        out_png = tmp_path / f"blend_{int(fill)}.png"
        blend_soft_multipose_uv_textures(
            master_uv_obj_path=uv_obj,
            pose_tex_paths=[t0, t1],
            pose_vis_weights=[vis0, vis1],
            pose_deform_mm=[zero, zero],
            out_tex_path=out_png,
            deform_penalty=0.0,
            pyramid_levels=4,
            hemisphere_gate=True,
            fill_holes_3d=fill,
        )
        return np.asarray(Image.open(out_png).convert("RGB")).astype(float)

    hole_new = _run(True)[118:142, 56:74].mean(axis=(0, 1))
    assert hole_new.max() < 110, f"3D fill did not continue the dark shading: {hole_new}"
    hole_old = _run(False)[118:142, 56:74].mean(axis=(0, 1))
    assert hole_old.min() > 150, f"expected old UV fill to use bright neutral cloth: {hole_old}"


def test_fill_holes_3d_keeps_out_of_mask_trim_from_spreading(tmp_path: Path) -> None:
    """Stripped out-of-mask texels only borrow from neutral sources: a blue edge smear stays gone."""
    plaque = trimesh.creation.box(extents=[200.0, 120.0, 10.0]).subdivide().subdivide()
    uv_obj = tmp_path / "pillow_rim_uv.obj"
    _write_box_with_front_back_uv(plaque, uv_obj)
    verts = np.asarray(plaque.vertices, dtype=np.float64)
    normals = np.asarray(plaque.vertex_normals, dtype=np.float64)
    vis0 = np.where(normals[:, 2] > 0.3, 0.95, 0.05).astype(np.float32)
    vis1 = np.where(normals[:, 2] < -0.3, 0.95, 0.05).astype(np.float32)
    zero = np.zeros(len(verts), dtype=np.float32)
    imr1 = np.where(verts[:, 0] > 40.0, 0.20, 0.98).astype(np.float32)
    img0 = np.full((256, 256, 4), [230, 230, 230, 255], dtype=np.uint8)
    img1 = np.full((256, 256, 4), [235, 235, 235, 255], dtype=np.uint8)
    img1[:, 200:246] = [10, 60, 240, 255]
    t0, t1 = tmp_path / "p0.png", tmp_path / "p1.png"
    Image.fromarray(img0, mode="RGBA").save(t0)
    Image.fromarray(img1, mode="RGBA").save(t1)
    out_png = tmp_path / "blended.png"
    blend_soft_multipose_uv_textures(
        master_uv_obj_path=uv_obj,
        pose_tex_paths=[t0, t1],
        pose_vis_weights=[vis0, vis1],
        pose_deform_mm=[zero, zero],
        out_tex_path=out_png,
        deform_penalty=0.25,
        pyramid_levels=4,
        hemisphere_gate=True,
        pose_in_mask_ratios=[None, imr1],
        in_mask_threshold=0.80,
        fill_holes_3d=True,
    )
    strip = np.asarray(Image.open(out_png).convert("RGB"))[64:192, 215:238].mean(axis=(0, 1))
    assert strip.min() > 180, f"blue trim spread into stripped texels: {strip}"


def test_tall_top_lock_keeps_high_downward_faces_on_upright_pose(tmp_path: Path) -> None:
    """Upright 2-pose object: a downward-facing strap underside near the top belongs to pose 1
    (upright), not to the flipped pose that only sees the base."""
    body = trimesh.creation.box(extents=[120.0, 120.0, 150.0])
    strap = trimesh.creation.box(extents=[40.0, 40.0, 4.0])
    strap.apply_translation([90.0, 0.0, 60.0])
    mesh = trimesh.util.concatenate([body, strap])
    uv_obj = tmp_path / "tall_strap_uv.obj"
    _write_box_with_front_back_uv(mesh, uv_obj)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    vis0 = np.where(normals[:, 2] < -0.5, 0.05, 0.95).astype(np.float32)
    vis1 = np.where(normals[:, 2] > 0.5, 0.05, 0.95).astype(np.float32)
    zero = np.zeros(len(mesh.vertices), dtype=np.float32)
    t0, t1 = tmp_path / "p0.png", tmp_path / "p1.png"
    Image.fromarray(np.full((256, 256, 4), [220, 40, 40, 255], dtype=np.uint8), mode="RGBA").save(t0)
    Image.fromarray(np.full((256, 256, 4), [40, 40, 220, 255], dtype=np.uint8), mode="RGBA").save(t1)

    def _run(lock: float | None) -> np.ndarray:
        out_png = tmp_path / f"blend_{lock}.png"
        blend_soft_multipose_uv_textures(
            master_uv_obj_path=uv_obj,
            pose_tex_paths=[t0, t1],
            pose_vis_weights=[vis0, vis1],
            pose_deform_mm=[zero, zero],
            out_tex_path=out_png,
            deform_penalty=0.0,
            pyramid_levels=4,
            hemisphere_gate=True,
            tall_top_lock=lock,
        )
        return np.asarray(Image.open(out_png).convert("RGB")).astype(float)

    locked = _run(0.40)
    # back (-Z) island: body base x in [-60, 60] -> cols ~141..213; strap underside x in [70, 110] -> cols ~219..243
    under = locked[105:150, 224:240].mean(axis=(0, 1))
    base = locked[64:192, 150:205].mean(axis=(0, 1))
    assert under[0] > 180 and under[2] < 80, f"strap underside not taken from upright pose: {under}"
    assert base[2] > 180 and base[0] < 80, f"base must stay on flipped pose: {base}"
    unlocked = _run(None)[105:150, 224:240].mean(axis=(0, 1))
    assert unlocked[2] > 180, f"without the lock the underside follows its normal (flipped pose): {unlocked}"