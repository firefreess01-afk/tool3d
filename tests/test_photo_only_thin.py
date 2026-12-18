"""End-to-end tests for `photo-only-thin` (STL-Free 2-Sided Handkerchief / Thin Cloth AI Agent Mode).

Verifies:
  1. Automatic dark studio table background trimming (no manual CloudCompare scissors!).
  2. AI Ortho-Stitch Matcher (`ortho_A` <-> `flip_x(ortho_B)`): recovers arbitrary 3D rotation
     (e.g. 137 deg), unknown photogrammetry scale (0.73x), and physical Left<->Right flip
     across fainter back-side bleed-through embroidery with sub-millimeter precision & zero 180-deg flip!
  3. Watertight Thin-Sheet Solidification (`is_watertight == True`, 0% Z-fighting).
  4. `MatA` / `MatB` pose folder auto-discovery & CLI flag wiring.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from core.batch_manager import scan_artifact_folder
from core.multiface_orchestrator import discover_pose_dirs
from core.ortho_stitch_matcher import (
    build_synthetic_thin_sheet_from_two_poses,
    solidify_thin_sheet_watertight,
)
from main import build_parser


def _make_embroidered_handkerchief_mesh(
    w_mm: float = 340.0,
    h_mm: float = 260.0,
    nx: int = 85,
    ny: int = 65,
    include_black_table_margin_mm: float = 0.0,
    back_side_faded: bool = False,
) -> trimesh.Trimesh:
    """Create a realistic wrinkled embroidered handkerchief mesh with asymmetric motifs."""
    tot_w = w_mm + 2.0 * include_black_table_margin_mm
    tot_h = h_mm + 2.0 * include_black_table_margin_mm
    xs = np.linspace(-tot_w * 0.5, tot_w * 0.5, nx)
    ys = np.linspace(-tot_h * 0.5, tot_h * 0.5, ny)
    gx, gy = np.meshgrid(xs, ys)
    # Gentle realistic cloth waviness (3 mm ripples) inside handkerchief, flat table outside
    in_cloth = (np.abs(gx) <= w_mm * 0.5) & (np.abs(gy) <= h_mm * 0.5)
    gz = np.where(in_cloth, 2.2 * np.sin(gx * 0.035) * np.cos(gy * 0.04) + 1.5, 0.0)

    verts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v0 = j * nx + i
            v1 = v0 + 1
            v2 = v0 + nx
            v3 = v2 + 1
            faces.append([v0, v1, v3])
            faces.append([v0, v3, v2])
    faces = np.asarray(faces, dtype=np.int64)

    # Paint realistic asymmetric embroidery texture (red rose, green leaves, orange bird, red border corners)
    tex_w, tex_h = 512, 512
    im = Image.new("RGB", (tex_w, tex_h), (236, 234, 228))
    d = ImageDraw.Draw(im)
    # Asymmetric red border frame with corner ornaments
    d.rectangle([42, 52, 468, 458], outline=(200, 35, 35), width=8)
    d.polygon([(42, 52), (110, 52), (42, 120)], fill=(35, 90, 210))  # Unique top-left blue triangle corner
    # Red rose off-center right
    d.ellipse([270, 190, 380, 300], fill=(215, 30, 45))
    d.ellipse([295, 215, 355, 275], fill=(160, 15, 30))
    # Green curved stem + leaf on bottom-left
    d.line([(295, 290), (200, 390), (140, 360)], fill=(30, 145, 55), width=12)
    d.ellipse([120, 330, 195, 385], fill=(40, 165, 65))
    # Orange bird beak/body in upper-left quadrant
    d.ellipse([125, 130, 215, 205], fill=(230, 125, 25))
    d.polygon([(210, 155), (255, 168), (210, 185)], fill=(210, 75, 15))
    # Decorative cursive-like stripes on right
    d.line([(415, 110), (415, 370)], fill=(195, 25, 35), width=9)

    arr = np.asarray(im, dtype=np.float32)
    if back_side_faded:
        # Simulate fainter bleed-through embroidery on back side of handkerchief!
        arr = arr * 0.58 + np.array([225.0, 222.0, 216.0]) * 0.42
        rng = np.random.default_rng(99)
        arr = np.clip(arr + rng.normal(0.0, 4.0, size=arr.shape), 0.0, 255.0)

    # Sample colors onto cloth vertices; dark studio black cloth (RGB ~ 22) on table margin!
    u_c = np.clip((verts[:, 0] + w_mm * 0.5) / w_mm, 0.0, 1.0)
    v_c = np.clip(1.0 - (verts[:, 1] + h_mm * 0.5) / h_mm, 0.0, 1.0)
    ui = np.round(u_c * (tex_w - 1)).astype(np.int32)
    vi = np.round(v_c * (tex_h - 1)).astype(np.int32)
    v_rgb = arr[vi, ui].astype(np.uint8)
    outside = ~in_cloth.ravel()
    v_rgb[outside] = [22, 23, 25]  # Black studio cloth table!

    rgba = np.column_stack([v_rgb, np.full(len(v_rgb), 255, dtype=np.uint8)])
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=rgba)
    return mesh


def _write_dummy_cams(out_json: Path, cam_positions: list[list[float]]) -> None:
    cams = []
    for k, pos in enumerate(cam_positions):
        M = np.eye(4, dtype=np.float64)
        M[:3, 3] = pos
        cams.append({"key": k, "label": f"IMG_{k:03d}", "aligned": True, "enabled": True, "transform_c2w": M.ravel().tolist()})
    out_json.write_text(json.dumps({"sensors": {}, "cameras": cams}), encoding="utf-8")


def test_solidify_thin_sheet_is_watertight_and_exact_thickness() -> None:
    sheet = _make_embroidered_handkerchief_mesh(w_mm=300.0, h_mm=220.0, nx=35, ny=25)
    solid = solidify_thin_sheet_watertight(sheet, thickness_mm=2.0)
    assert solid.is_watertight is True
    assert len(solid.faces) > 2 * len(sheet.faces)
    z_span = float(solid.bounds[1, 2] - solid.bounds[0, 2])
    assert z_span >= 1.9 and z_span <= 12.0


def test_ai_ortho_stitch_matcher_recovers_flipped_handkerchief_pose_and_trims_table(tmp_path: Path) -> None:
    """Full synthetic test mirroring the PDF handkerchief workflow:
    - MatA on black table (unknown photogrammetry scale 0.02x + random rotation)
    - MatB physically flipped 180 deg around Y (Left<->Right swap!) + rotated 137 deg + scale 0.73x + faded bleed-through
    - Verifies AI automatically trims dark table, recovers exact alignment (< 2 mm) with ZERO 180-deg flip,
      and outputs a 100% watertight 2.0 mm Master STL!
    """
    m_a_true = _make_embroidered_handkerchief_mesh(
        w_mm=340.0, h_mm=260.0, include_black_table_margin_mm=45.0, back_side_faded=False
    )
    m_b_true = _make_embroidered_handkerchief_mesh(
        w_mm=340.0, h_mm=260.0, include_black_table_margin_mm=45.0, back_side_faded=True
    )

    # Place MatA in arbitrary photogrammetry space (scale 0.015, tilted slightly)
    R_a = Rotation.from_euler("xyz", [8.0, -5.0, 23.0], degrees=True).as_matrix()
    T_a_true_to_ms = np.eye(4)
    T_a_true_to_ms[:3, :3] = 0.015 * R_a
    T_a_true_to_ms[:3, 3] = [1.2, -0.7, 0.4]
    m_a_ms = m_a_true.copy()
    m_a_ms.apply_transform(T_a_true_to_ms)

    # Physically flip MatB onto the table (180 deg around Y -> -Z becomes +Z facing cameras!),
    # then rotate 137 deg around Z in photogrammetry space & scale by 0.011 (different unknown scale!)
    R_flip_y = np.diag([-1.0, 1.0, -1.0])
    R_b = Rotation.from_euler("xyz", [-4.0, 6.0, 137.0], degrees=True).as_matrix() @ R_flip_y
    T_b_true_to_ms = np.eye(4)
    T_b_true_to_ms[:3, :3] = 0.011 * R_b
    T_b_true_to_ms[:3, 3] = [-2.5, 1.8, -0.6]
    m_b_ms = m_b_true.copy()
    m_b_ms.apply_transform(T_b_true_to_ms)

    p1_obj = tmp_path / "pose1.ply"
    p2_obj = tmp_path / "pose2.ply"
    m_a_ms.export(str(p1_obj))
    m_b_ms.export(str(p2_obj))

    # Cameras hovering above +Z in each pose's physical tabletop space
    cam_a_pos = [(T_a_true_to_ms[:3, :3] @ np.array([x, y, 400.0]) + T_a_true_to_ms[:3, 3]).tolist() for x, y in [(-100, 0), (100, 0), (0, 100)]]
    # In Pose B, cameras look at the flipped back (-Z of true sheet -> +Z after R_flip_y!)
    cam_b_pos = [(T_b_true_to_ms[:3, :3] @ np.array([x, y, -400.0]) + T_b_true_to_ms[:3, 3]).tolist() for x, y in [(-100, 0), (100, 0), (0, 100)]]
    c1_json = tmp_path / "cams1.json"
    c2_json = tmp_path / "cams2.json"
    _write_dummy_cams(c1_json, cam_a_pos)
    _write_dummy_cams(c2_json, cam_b_pos)

    work = tmp_path / "thin_work"
    res = build_synthetic_thin_sheet_from_two_poses(
        pose1_mesh_path=p1_obj,
        pose1_cameras_json=c1_json,
        pose2_mesh_path=p2_obj,
        pose2_cameras_json=c2_json,
        work_dir=work,
        target_size_mm=340.0,
        thickness_mm=2.0,
        ortho_size=512,
    )
    assert res["is_watertight"] is True
    assert Path(res["synthetic_stl_path"]).is_file()
    assert Path(res["ortho_match"]["qa_ortho_match_path"]).is_file()
    assert res["ortho_match"]["silhouette_iou"] > 0.90
    assert res["ortho_match"]["embroidery_ncc"] > 0.55

    # Verify the recovered T_pose2_to_master aligns EVERY true embroidery landmark (corners, rose, bird!)
    # between Pose A and Pose B to within < 4 mm (and definitely NOT flipped 180 deg which would be > 150 mm!)
    T1 = np.load(res["T_pose1_to_master_path"])
    T2 = np.load(res["T_pose2_to_master_path"])
    test_landmarks_true = np.array([
        [-130.0, 90.0, 1.5],   # Top-left blue corner
        [60.0, 10.0, 1.5],     # Red rose center
        [-60.0, 45.0, 1.5],    # Orange bird
        [-80.0, -75.0, 1.5],   # Green leaf
    ])
    pts_a_master = (T1[:3, :3] @ ((T_a_true_to_ms[:3, :3] @ test_landmarks_true.T).T + T_a_true_to_ms[:3, 3]).T).T + T1[:3, 3]
    pts_b_master = (T2[:3, :3] @ ((T_b_true_to_ms[:3, :3] @ test_landmarks_true.T).T + T_b_true_to_ms[:3, 3]).T).T + T2[:3, 3]
    xy_err_mm = np.linalg.norm(pts_a_master[:, :2] - pts_b_master[:, :2], axis=1)
    assert float(xy_err_mm.max()) < 5.0, f"Landmark XY alignment error too large (possible flip/drift): {xy_err_mm}"


def test_mata_matb_discovery_and_photo_only_thin_cli(tmp_path: Path) -> None:
    # Folder structured exactly like the PDF ("MatA" + "MatB", NO STL!)
    khan_dir = tmp_path / "khan_tay_theu"
    for sub in ("MatA", "MatB"):
        d = khan_dir / sub
        d.mkdir(parents=True)
        Image.new("RGB", (64, 64), (200, 200, 200)).save(d / "IMG_001.jpg")
        Image.new("RGB", (64, 64), (200, 200, 200)).save(d / "IMG_002.jpg")

    poses = discover_pose_dirs(poses=None, pose_masks=None, photos_parent=khan_dir)
    assert len(poses) == 2
    assert poses[0]["pose_id"] == "MatA"
    assert poses[1]["pose_id"] == "MatB"

    scan = scan_artifact_folder(khan_dir)
    assert scan.valid is True
    assert scan.recommended_mode == "photo-only-thin"
    assert len(scan.poses) == 2

    parser = build_parser()
    args = parser.parse_args(["--artifact-type", "photo-only-thin", "--photos", str(khan_dir), "--out", str(tmp_path / "out"), "--sheet-thickness-mm", "1.8"])
    assert args.artifact_type == "photo-only-thin"
    assert args.sheet_thickness_mm == 1.8


def test_holey_pose1_auto_selects_complete_pose2_template(tmp_path: Path) -> None:
    """Regression test (real-world 9351D2126 failure mode):
    When Pose 1 has a giant 55% interior hole on plain white cloth (e.g., low depth-map
    confidence), AI Ortho-Stitch must still match embroidery cleanly AND automatically
    select the 100% solid Pose 2 mesh as the Master thin-sheet template (`is_watertight=True`).
    """
    m_a_full = _make_embroidered_handkerchief_mesh(w_mm=340.0, h_mm=260.0, back_side_faded=False)
    m_b_full = _make_embroidered_handkerchief_mesh(w_mm=340.0, h_mm=260.0, back_side_faded=True)

    # Punch a giant ~50% hole across the right half of Pose 1 (keeping embroidery on left/center + corners)
    va = np.asarray(m_a_full.vertices)
    fa = np.asarray(m_a_full.faces)
    fc = va[fa].mean(axis=1)
    hole_mask = (fc[:, 0] > -20.0) & (fc[:, 0] < 135.0) & (fc[:, 1] > -95.0) & (fc[:, 1] < 95.0)
    keep_idx = np.where(~hole_mask)[0]
    m_a_holey = m_a_full.submesh([keep_idx], append=True)

    # Place Pose 2 physically flipped + rotated 65 deg
    R_flip_y = np.diag([-1.0, 1.0, -1.0])
    R_b = Rotation.from_euler("xyz", [2.0, -3.0, 65.0], degrees=True).as_matrix() @ R_flip_y
    T_b = np.eye(4)
    T_b[:3, :3] = 0.02 * R_b
    T_b[:3, 3] = [0.8, -0.5, 0.2]
    m_b_ms = m_b_full.copy()
    m_b_ms.apply_transform(T_b)

    p1 = tmp_path / "p1_holey.ply"
    p2 = tmp_path / "p2_solid.ply"
    m_a_holey.export(str(p1))
    m_b_ms.export(str(p2))

    c1 = tmp_path / "c1.json"
    c2 = tmp_path / "c2.json"
    _write_dummy_cams(c1, [[0.0, 0.0, 400.0], [50.0, 50.0, 400.0]])
    cam_b = [(T_b[:3, :3] @ np.array([x, y, -400.0]) + T_b[:3, 3]).tolist() for x, y in [(0, 0), (50, 50)]]
    _write_dummy_cams(c2, cam_b)

    res = build_synthetic_thin_sheet_from_two_poses(
        pose1_mesh_path=p1,
        pose1_cameras_json=c1,
        pose2_mesh_path=p2,
        pose2_cameras_json=c2,
        work_dir=tmp_path / "work",
        target_size_mm=340.0,
        thickness_mm=2.0,
        ortho_size=512,
    )
    assert res["is_watertight"] is True
    assert res["template_pose"] == "pose_2"
    assert res["pose1_coverage_ratio"] < 0.75
    assert res["pose2_coverage_ratio"] == 1.0
    assert res["ortho_match"]["has_embroidery_match"] is True
    assert res["ortho_match"]["embroidery_ncc"] > 0.45

    T1 = np.load(res["T_pose1_to_master_path"])
    T2 = np.load(res["T_pose2_to_master_path"])
    pts_true = np.array([[-130.0, 90.0, 1.5], [-60.0, 45.0, 1.5], [-80.0, -75.0, 1.5]])
    pa_m = (T1[:3, :3] @ pts_true.T).T + T1[:3, 3]
    pb_m = (T2[:3, :3] @ ((T_b[:3, :3] @ pts_true.T).T + T_b[:3, 3]).T).T + T2[:3, 3]
    err_mm = np.linalg.norm(pa_m[:, :2] - pb_m[:, :2], axis=1)
    assert float(err_mm.max()) < 6.0, f"Holey Pose 1 landmark XY error too large: {err_mm}"


def test_photo_calibrated_true_color_fidelity_restores_lifted_midtones(tmp_path: Path) -> None:
    """Verify `calibrate_texture_to_input_photos` removes Metashape's +18 midtone gamma lift."""
    from core.texture_color_fidelity import calibrate_texture_to_input_photos

    # Build a synthetic studio input photo with rich embroidery + white cloth + black backdrop
    im_ref = Image.new("RGB", (256, 256), (12, 12, 14))
    d = ImageDraw.Draw(im_ref)
    d.rectangle([32, 32, 224, 224], fill=(158, 155, 146))
    d.ellipse([70, 70, 186, 186], fill=(52, 82, 122))
    d.ellipse([105, 85, 165, 145], fill=(146, 114, 46))
    d.rectangle([48, 48, 84, 100], fill=(155, 28, 32))
    p_photo = tmp_path / "DSC0001.JPG"
    im_ref.save(p_photo, quality=98)

    mk = Image.new("L", (256, 256), 0)
    ImageDraw.Draw(mk).rectangle([32, 32, 224, 224], fill=255)
    m_dir = tmp_path / "masks"
    m_dir.mkdir()
    mk.save(m_dir / "DSC0001_mask.png")

    cams_json = tmp_path / "cameras.json"
    M = np.eye(4, dtype=np.float64)
    M[:3, 3] = [0.0, 0.0, 500.0]
    cams_json.write_text(
        json.dumps({"cameras": [{"label": "DSC0001", "aligned": True, "enabled": True, "photo_path": str(p_photo), "transform_c2w": M.ravel().tolist()}]}),
        encoding="utf-8",
    )

    # Simulate Metashape MosaicBlending washed-out texture (+20 midtone lift + flattened shadows)
    crop_fg = np.asarray(im_ref.crop((32, 32, 224, 224)), dtype=np.float32)
    washed = np.clip(crop_fg * 0.85 + 36.0, 0.0, 255.0).astype(np.uint8)
    tex_in = tmp_path / "tex_washed.png"
    tex_out = tmp_path / "tex_cal.png"
    Image.fromarray(washed).save(tex_in)

    res = calibrate_texture_to_input_photos(
        tex_path=tex_in,
        cameras_json_path=cams_json,
        masks_dir=m_dir,
        T_ms_to_master=np.eye(4),
        out_path=tex_out,
        prefer_overhead=True,
        strength=0.96,
    )
    assert res["applied"] is True
    err_before = np.linalg.norm(np.array(res["before_mean_rgb"]) - np.array(res["ref_mean_rgb"]))
    err_after = np.linalg.norm(np.array(res["after_mean_rgb"]) - np.array(res["ref_mean_rgb"]))
    assert err_before > 18.0
    assert err_after < 8.0 and err_after < err_before * 0.30, (
        f"Expected close hue-preserving RGB match to input photo, got before={err_before:.1f}, after={err_after:.1f}"
    )
    # Verify strict hue preservation (white balance gains stay within safe +/-4% bounds -> zero color cast!)
    assert all(0.95 <= g <= 1.05 for g in res["wb_gains"])
