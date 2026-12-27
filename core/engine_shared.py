"""Engine-independent helpers shared by the Metashape and RealityScan pipelines.

Moved out of core/realityscan.py (2026-12-18) so the Metashape flow does not depend on the
RealityScan module, which is frozen (see DECISIONS.md). realityscan.py re-imports these names.

- filter_tie_points_by_masks: drop sparse tie points that project onto the background.
- compute_pose_visibility_weights_for_rigid: per-vertex view weights for rigid multi-pose blending.
- export_web_pbr_glb_universal: Web PBR GLB (meters, Y-up) via Blender, trimesh fallback.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from core.silhouette_qa import (
    load_binary_mask,
    project_points_metashape,
    select_spread_cameras,
)


def _read_ply_xyz(ply_path: Path) -> np.ndarray:
    """Load 3D point cloud XYZ coordinates from ASCII or binary PLY."""
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(ply_path))
    return np.asarray(pcd.points, dtype=np.float64)


def _write_ascii_ply_xyz(pts: np.ndarray, ply_out: Path) -> int:
    ply_out.parent.mkdir(parents=True, exist_ok=True)
    with ply_out.open("w", encoding="utf-8", newline="\n") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property double x\n")
        f.write("property double y\n")
        f.write("property double z\n")
        f.write("end_header\n")
        for x, y, z in pts:
            f.write(f"{x:.8f} {y:.8f} {z:.8f}\n")
    return int(len(pts))


def filter_tie_points_by_masks(
    tie_points_ply: Path,
    cameras_data: dict[str, Any],
    max_views: int = 16,
    render_scale: float = 0.25,
    min_fg_ratio: float = 0.50,
    logger: logging.Logger | None = None,
) -> tuple[int, int]:
    """Filter sparse tie points in-place to keep ONLY points projecting inside object masks.

    Mirrors Metashape's `filter_mask=False, mask_tiepoints=True`: background features still
    stabilized camera alignment, while the exported `tie_points.ply` contains strictly clean
    object surface points for rapid, outlier-free STL <-> Tie-Points registration.
    """
    pts = _read_ply_xyz(tie_points_ply)
    n_before = len(pts)
    if n_before == 0:
        return 0, 0

    views = select_spread_cameras(cameras_data, max_views=max_views)
    if not views:
        return n_before, 0

    sensors = cameras_data.get("sensors", {})
    visible_counts = np.zeros(n_before, dtype=np.int32)
    fg_counts = np.zeros(n_before, dtype=np.int32)

    for cam in views:
        s_key = str(cam["sensor_key"])
        sensor = sensors.get(s_key) or sensors.get(cam["sensor_key"])
        if sensor is None:
            continue
        w = max(64, int(round(sensor["width"] * render_scale)))
        h = max(64, int(round(sensor["height"] * render_scale)))
        scale = w / float(sensor["width"])
        mask = load_binary_mask(Path(cam["mask_path"]), target_w=w, target_h=h)
        M = np.asarray(cam["transform_c2w"], dtype=np.float64).reshape(4, 4)
        R_c = M[:3, :3]
        c_pos = M[:3, 3]
        u, v, front = project_points_metashape(pts, R_c, c_pos, sensor, scale=scale)
        front_idx = np.flatnonzero(front)
        if front_idx.size == 0:
            continue
        in_bounds = (
            np.isfinite(u)
            & np.isfinite(v)
            & (u >= -0.5)
            & (u < w - 0.5)
            & (v >= -0.5)
            & (v < h - 0.5)
        )
        if not np.any(in_bounds):
            continue
        ui = np.clip(np.rint(u[in_bounds]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(v[in_bounds]).astype(np.int32), 0, h - 1)
        vis_idx = front_idx[in_bounds]
        visible_counts[vis_idx] += 1
        fg_hits = mask[vi, ui]
        fg_counts[vis_idx[fg_hits]] += 1

    has_obs = visible_counts > 0
    keep = np.zeros(n_before, dtype=bool)
    keep[has_obs] = (fg_counts[has_obs] / visible_counts[has_obs]) >= min_fg_ratio
    n_after = int(keep.sum())

    # Safety guard: never wipe out the cloud if masks are inverted/misaligned
    if n_after < max(150, int(0.05 * n_before)):
        if logger:
            logger.warning(
                "[TiePoints] Mask tie-point filter would retain only %d/%d points; keeping unfiltered cloud.",
                n_after,
                n_before,
            )
        return n_before, 0

    kept_pts = pts[keep]
    # Purge distant background ray-intersection outliers (radial MAD + Open3D SOR on dense clouds)
    # so CloudCompare ICP never gets skewed by far-field studio wall tie points!
    if len(kept_pts) >= 500:
        med_c = np.median(kept_pts, axis=0)
        dists = np.linalg.norm(kept_pts - med_c[None, :], axis=1)
        med_d = float(np.median(dists))
        mad_d = float(np.median(np.abs(dists - med_d)))
        if mad_d > 1e-9:
            rad_keep = dists <= (med_d + 5.0 * mad_d)
            if int(rad_keep.sum()) >= max(150, int(0.5 * len(kept_pts))):
                kept_pts = kept_pts[rad_keep]
        try:
            import open3d as o3d

            pcd_tmp = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(kept_pts))
            pcd_clean, _ = pcd_tmp.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.5)
            sor_pts = np.asarray(pcd_clean.points, dtype=np.float64)
            if len(sor_pts) >= max(150, int(0.5 * len(kept_pts))):
                kept_pts = sor_pts
        except Exception:
            pass

    n_after = int(len(kept_pts))
    _write_ascii_ply_xyz(kept_pts, tie_points_ply)
    removed = n_before - n_after
    if logger:
        logger.info(
            "[TiePoints] Mask + SOR filtered tie points: kept %d/%d foreground points (%d outliers removed).",
            n_after,
            n_before,
            removed,
        )
    return n_after, removed


def export_web_pbr_glb_universal(
    master_obj_path: Path,
    out_glb_path: Path,
    config: dict[str, Any],
    target_faces: int = 200000,
    tex_size: int = 4096,
    bake_ao: bool = True,
    roughness: float = 0.90,
    specular_ior: float = 0.12,
    metallic: float = 0.0,
    metal_mask: bool = False,
    bake_normal: bool = True,
    normal_size: int = 0,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Build lightweight Web PBR `.glb` (meters, Y-Up, Diffuse + Normal + AO) via Blender 5.x.

    Produces the exact same glTF 2.0 Y-Up meters coordinate convention as Metashape's
    `gltf_y_up=True` + `0.001` scale, so `patch_glb_double_sided()` and
    `export_viewer_obj_from_glb()` work identically with zero drift.
    """
    from core.artifact_folder import version_dir
    from core.system_info import find_blender_info

    project_root = Path(__file__).resolve().parent.parent
    blender_script = project_root / "blender_scripts" / "blender_web_glb.py"
    blender_exe, _ = find_blender_info(config)

    if blender_exe is not None and blender_exe.is_file() and blender_script.is_file():
        metrics_path = version_dir(out_glb_path.parent) / "work" / f"{out_glb_path.stem}_web_glb_metrics.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(blender_exe),
            "--background",
            "--python",
            str(blender_script),
            "--",
            "--in-obj",
            str(master_obj_path),
            "--out-glb",
            str(out_glb_path),
            "--target-faces",
            str(int(target_faces)),
            "--texture-size",
            str(int(tex_size)),
            "--roughness",
            str(float(roughness)),
            "--specular-ior",
            str(float(specular_ior)),
            "--metallic",
            str(float(metallic)),
            "--metrics-out",
            str(metrics_path),
        ]
        if metal_mask:
            cmd.append("--metal-mask")
        if not bake_ao:
            cmd.append("--no-ao")
        if not bake_normal:
            cmd.append("--no-normal")
        if normal_size > 0:
            cmd += ["--normal-size", str(int(normal_size))]

        if logger:
            logger.info(
                "[WebGLB] Baking Web PBR GLB via Blender (%d faces, %dpx, AO=%s)...",
                target_faces,
                tex_size,
                bake_ao,
            )
        timeout = int(config.get("blender", {}).get("timeout_seconds", 900))
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for raw_ln in proc.stdout:
            ln = raw_ln.rstrip("\r\n")
            if ln.strip() and ("[BLENDER" in ln or "Error" in ln or "Baking" in ln):
                if logger:
                    logger.info("[Blender] %s", ln)
        rc = proc.wait(timeout=timeout)
        if rc == 0 and out_glb_path.is_file():
            if metrics_path.is_file():
                return json.loads(metrics_path.read_text(encoding="utf-8"))
            return {
                "out_glb_path": str(out_glb_path),
                "backend": "blender",
                "texture_size": int(tex_size),
                "size_mb": round(out_glb_path.stat().st_size / (1024 * 1024), 2),
            }
        if logger:
            logger.warning("[WebGLB] Blender PBR GLB bake exited rc=%d; falling back to direct trimesh GLB.", rc)

    # Lightweight Python fallback (no Blender installed): convert mm Z-Up OBJ -> meters Y-Up GLB
    import trimesh

    t0 = time.perf_counter()
    scene_or_mesh = trimesh.load(str(master_obj_path), process=False)
    # Match Metashape/glTF Y-Up transform: (x_glb, y_glb, z_glb) = (x/1000, z/1000, -y/1000)
    M_mm_zup_to_m_yup = np.array(
        [
            [0.001, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.001, 0.0],
            [0.0, -0.001, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    scene_or_mesh.apply_transform(M_mm_zup_to_m_yup)
    out_glb_path.parent.mkdir(parents=True, exist_ok=True)
    scene_or_mesh.export(str(out_glb_path), file_type="glb")
    return {
        "out_glb_path": str(out_glb_path),
        "backend": "trimesh_fallback",
        "texture_size": int(tex_size),
        "baked_maps": ["DiffuseMap"],
        "size_mb": round(out_glb_path.stat().st_size / (1024 * 1024), 2) if out_glb_path.is_file() else None,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def compute_pose_visibility_weights_for_rigid(
    master_uv_obj_path: Path,
    cameras_json_path: Path,
    T_rs_to_stl: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-vertex camera viewing visibility weights (`vis_w`, zero `deform_mm`) for rigid-multiface blending.

    IMPORTANT: Uses `parse_obj_uv_geometry()` so vertex indices match the raw OBJ `v` table
    1-to-1 with `blend_soft_multipose_uv_textures()` (trimesh splits vertices at UV seams and
    reorders them, which would scramble `vis_k[f_v]`!).
    """
    from core.uv_blender import parse_obj_uv_geometry

    verts, _, f_v, _, _, _ = parse_obj_uv_geometry(master_uv_obj_path)
    # Compute smooth area-weighted per-vertex normals directly in exact raw OBJ `v` index order
    v0 = verts[f_v[:, 0]]
    v1 = verts[f_v[:, 1]]
    v2 = verts[f_v[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(verts, dtype=np.float64)
    np.add.at(normals, f_v[:, 0], fn)
    np.add.at(normals, f_v[:, 1], fn)
    np.add.at(normals, f_v[:, 2], fn)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(n_len > 1e-12, normals / np.where(n_len > 1e-12, n_len, 1.0), 0.0)

    cam_data = json.loads(cameras_json_path.read_text(encoding="utf-8"))
    T = np.asarray(T_rs_to_stl, dtype=np.float64)
    A = T[:3, :3]
    t = T[:3, 3]

    cam_centers = []
    for c in cam_data.get("cameras", []):
        if c.get("aligned") and c.get("enabled") and c.get("transform_c2w") is not None:
            M = np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)
            c_stl = A @ M[:3, 3] + t
            cam_centers.append(c_stl)

    if not cam_centers:
        return np.ones(len(verts), dtype=np.float32), np.zeros(len(verts), dtype=np.float32)

    # Subsample up to 24 spread cameras for fast exact grazing-angle visibility scoring
    cam_arr = np.asarray(cam_centers, dtype=np.float64)
    if len(cam_arr) > 24:
        step = max(1, len(cam_arr) // 24)
        cam_arr = cam_arr[::step]

    best_cos = np.zeros(len(verts), dtype=np.float32)
    for c_pos in cam_arr:
        v_dir = c_pos[None, :] - verts
        dist = np.linalg.norm(v_dir, axis=1, keepdims=True)
        v_dir /= np.maximum(dist, 1e-9)
        cos_a = np.sum(normals * v_dir, axis=1).astype(np.float32)
        best_cos = np.maximum(best_cos, np.clip(cos_a, 0.0, 1.0))

    deform_zero = np.zeros(len(verts), dtype=np.float32)
    return best_cos, deform_zero
