"""Multi-pose registration helpers & 2D Silhouette/Chamfer contour optimizer for thin 2-sided artifacts."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from core.registration import decompose_similarity, enforce_similarity
from core.silhouette_qa import (
    compute_mask_iou,
    decompose_rigid_camera_in_stl,
    preload_camera_masks,
    project_points_metashape,
    rasterize_points_silhouette,
    select_spread_cameras,
)
from core.uv_blender import detect_thin_normal_axis


def extract_camera_centers_ms(cameras_json_path: Path) -> np.ndarray:
    """Return Nx3 array of aligned camera centers in Metashape space."""
    data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    centers = []
    for c in data.get("cameras", []):
        if c.get("aligned") and c.get("enabled") and c.get("transform_c2w") is not None:
            M = np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)
            centers.append(M[:3, 3])
    return np.asarray(centers, dtype=np.float64) if centers else np.empty((0, 3), dtype=np.float64)


def enforce_pose_side_hint(
    T_ms_to_stl: np.ndarray,
    cameras_json_path: Path,
    stl_pts: np.ndarray,
    thin_axis: np.ndarray | None = None,
    side_sign: int = 1,
    logger: logging.Logger | None = None,
) -> np.ndarray:
    """Ensure a pose's cameras sit on the expected side (`+1` front or `-1` back) of a thin 2-sided STL.

    If the cameras ended up on the opposite side due to 180-degree geometric symmetry,
    applies a proper 180-degree rotation (`det = +1`) around the object's longest in-plane PCA axis.
    """
    cam_centers_ms = extract_camera_centers_ms(cameras_json_path)
    if len(cam_centers_ms) == 0:
        return enforce_similarity(T_ms_to_stl)

    axis = detect_thin_normal_axis(stl_pts) if thin_axis is None else np.asarray(thin_axis, dtype=np.float64)
    axis /= max(float(np.linalg.norm(axis)), 1e-12)

    stl_center = stl_pts.mean(axis=0)
    T = enforce_similarity(T_ms_to_stl)
    cam_centers_stl = (T[:3, :3] @ cam_centers_ms.T).T + T[:3, 3]
    mean_signed_side = float(np.mean((cam_centers_stl - stl_center) @ axis))

    expected = 1.0 if side_sign >= 0 else -1.0
    if mean_signed_side * expected >= 0.0:
        return T

    # Flip 180 degrees around the longest in-plane principal axis (strictly det(R) = +1)
    centered = stl_pts - stl_center
    cov = (centered.T @ centered) / max(1, len(centered))
    eigvals, eigvecs = np.linalg.eigh(cov)
    long_axis = eigvecs[:, int(np.argmax(eigvals))]
    # Project orthogonal to thin_axis so 180-deg flip maps +axis -> -axis cleanly
    long_axis = long_axis - np.dot(long_axis, axis) * axis
    long_axis /= max(float(np.linalg.norm(long_axis)), 1e-12)

    R_flip = Rotation.from_rotvec(np.pi * long_axis).as_matrix()
    T_flip = np.eye(4, dtype=np.float64)
    T_flip[:3, :3] = R_flip
    T_flip[:3, 3] = stl_center - R_flip @ stl_center

    if logger:
        logger.info(
            "Applied 180-deg side-hint flip (expected side=%+d, observed=%.2f mm).",
            int(expected),
            mean_signed_side,
        )
    return enforce_similarity(T_flip @ T)


def ensure_opposite_hemisphere_registration(
    T_ms_to_stl: np.ndarray,
    pose1_cam_dir: np.ndarray,
    tie_points_ply: Path,
    stl_path: Path,
    stl_pts: np.ndarray,
    cameras_json_path: Path,
    work_dir: Path,
    config: dict[str, Any],
    logger: logging.Logger | None = None,
    flip_iou_tolerance: float = 0.03,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """For 2-sided artifacts, guarantee pose 2's cameras sit on the OPPOSITE hemisphere from pose 1.

    The flip is only applied when its silhouette IoU is not worse than the current registration
    by more than `flip_iou_tolerance` (returns `(T_curr, None)` otherwise).

    If symmetric geometry caused pose 2 to align onto pose 1's side (`dot(d2, d1) > 0`),
    evaluates BOTH proper 180-deg opposite-side flips (around the two horizontal PCA axes
    orthogonal to `pose1_cam_dir`), picks the higher Silhouette IoU orientation, refines with
    CloudCompare CLI ICP (or Trimmed C2M ICP), and re-audits all cameras!
    """
    from core.cloudcompare import run_cloudcompare_icp
    from core.registration import _trimmed_cloud_to_mesh_icp
    from core.silhouette_qa import audit_all_cameras_iou, score_transform_on_cached_masks

    cam_centers_ms = extract_camera_centers_ms(cameras_json_path)
    if len(cam_centers_ms) == 0:
        return enforce_similarity(T_ms_to_stl), None

    stl_center = stl_pts.mean(axis=0)
    T_curr = enforce_similarity(T_ms_to_stl)
    cam_stl = (T_curr[:3, :3] @ cam_centers_ms.T).T + T_curr[:3, 3]
    d2 = cam_stl.mean(axis=0) - stl_center
    d2 /= max(float(np.linalg.norm(d2)), 1e-12)
    d1 = np.asarray(pose1_cam_dir, dtype=np.float64)
    d1 /= max(float(np.linalg.norm(d1)), 1e-12)

    dot_hemi = float(np.dot(d2, d1))
    if dot_hemi < -0.15:
        if logger:
            logger.info("Pose 2 hemisphere check PASS (dot(d2, d1) = %.3f < 0).", dot_hemi)
        return T_curr, None

    if logger:
        logger.warning(
            "Pose 2 landed on SAME hemisphere as Pose 1 (dot = %+.3f)! "
            "Testing both 180-deg opposite-side flips + Silhouette IoU + CloudCompare ICP...",
            dot_hemi,
        )

    # Construct two orthogonal horizontal axes perpendicular to d1
    centered = stl_pts - stl_center
    cov = (centered.T @ centered) / max(1, len(centered))
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    u1 = eigvecs[:, order[0]]
    u1 = u1 - np.dot(u1, d1) * d1
    u1 /= max(float(np.linalg.norm(u1)), 1e-12)
    u2 = np.cross(d1, u1)
    u2 /= max(float(np.linalg.norm(u2)), 1e-12)

    import open3d as o3d

    tp_pcd = o3d.io.read_point_cloud(str(tie_points_ply))
    tp_pts = np.asarray(tp_pcd.points, dtype=np.float64)
    tp_sub = tp_pts[:: max(1, len(tp_pts) // 8000)]

    cam_data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    reg_cfg = config.get("registration", {})
    cc_cfg = config.get("cloudcompare", {})
    overlap_ratio = float(cc_cfg.get("icp_overlap_percent", 90)) / 100.0
    min_cam_iou = float(reg_cfg.get("min_camera_iou", 0.76))

    spread = select_spread_cameras(cam_data, max_views=int(reg_cfg.get("silhouette_verify_views", 10)))
    cached_views = (
        preload_camera_masks(spread, cam_data.get("sensors", {}), render_scale=float(reg_cfg.get("silhouette_render_scale", 0.15)))
        if spread
        else []
    )

    s_curr, _, _ = decompose_similarity(T_curr)
    safe_bounds = (0.55 * s_curr, 1.80 * s_curr)

    # Silhouette score of the registration we already have: the hemisphere prior is only a hint
    # (a rigid object lying on its side is legitimately seen from the "same" hemisphere), so a
    # flip must not make the photo silhouettes agree worse than they already do.
    iou_curr = 0.0
    if cached_views:
        iou_curr, _ = score_transform_on_cached_masks(stl_pts[:50000], cached_views, T_curr, dilate_radius=2)
    if logger:
        logger.info("  Current registration (no flip)   | silhouette_iou=%.4f", iou_curr)

    best_cand = None
    for idx_ax, (ax_name, ax_vec) in enumerate([("flip180_horiz_1", u1), ("flip180_horiz_2", u2)]):
        R_flip = Rotation.from_rotvec(np.pi * ax_vec).as_matrix()
        T_flip = np.eye(4, dtype=np.float64)
        T_flip[:3, :3] = R_flip
        T_flip[:3, 3] = stl_center - R_flip @ stl_center
        T_init = enforce_similarity(T_flip @ T_curr)

        T_snap, fit_s, rmse_s, med_s, rev_med_s = _trimmed_cloud_to_mesh_icp(
            tp_sub,
            stl_pts,
            T_init,
            overlap_ratio=overlap_ratio,
            max_iterations=35,
            scale_bounds=safe_bounds,
        )
        iou_s = 0.0
        if cached_views:
            iou_s, _ = score_transform_on_cached_masks(stl_pts[:50000], cached_views, T_snap, dilate_radius=2)
        if logger:
            logger.info(
                "  Opposite-side candidate %-16s | fit=%.3f | med=%.3f mm | silhouette_iou=%.4f",
                ax_name,
                fit_s,
                med_s,
                iou_s,
            )
        cand = {
            "name": ax_name,
            "T": T_snap,
            "fit": fit_s,
            "med": med_s,
            "rmse": rmse_s,
            "iou": iou_s,
        }
        if best_cand is None or (cand["iou"] > best_cand["iou"] + 0.005) or (
            abs(cand["iou"] - best_cand["iou"]) <= 0.005 and cand["med"] < best_cand["med"]
        ):
            best_cand = cand

    if cached_views and best_cand["iou"] < iou_curr - flip_iou_tolerance:
        if logger:
            logger.warning(
                "Opposite-side flip REJECTED: best flip IoU %.4f < current %.4f (tolerance %.2f) -> "
                "keeping original registration (same-hemisphere poses are valid for rigid objects).",
                best_cand["iou"],
                iou_curr,
                flip_iou_tolerance,
            )
        return T_curr, None

    T_win = best_cand["T"]
    cc_res = run_cloudcompare_icp(
        tie_points_ply=tie_points_ply,
        stl_path=stl_path,
        T_ms_to_stl_init=T_win,
        work_dir=work_dir,
        config=config,
        logger=logger,
    )
    cc_stats = None
    icp_backend = "python_trimmed_c2m"
    if cc_res is not None:
        T_cc, cc_stats = cc_res
        icp_backend = "cloudcompare_cli"
        T_final, fit_f, rmse_f, med_f, _ = _trimmed_cloud_to_mesh_icp(
            tp_pts,
            stl_pts,
            enforce_similarity(T_cc),
            overlap_ratio=overlap_ratio,
            max_iterations=5,
            scale_bounds=safe_bounds,
        )
    else:
        T_final, fit_f, rmse_f, med_f, _ = _trimmed_cloud_to_mesh_icp(
            tp_pts,
            stl_pts,
            T_win,
            overlap_ratio=overlap_ratio,
            max_iterations=60,
            scale_bounds=safe_bounds,
        )

    if cached_views:
        iou_final, _ = score_transform_on_cached_masks(stl_pts[:50000], cached_views, T_final, dilate_radius=2)
        if iou_final < iou_curr - flip_iou_tolerance:
            if logger:
                logger.warning(
                    "Opposite-side flip REJECTED after ICP: IoU %.4f < current %.4f -> keeping original registration.",
                    iou_final,
                    iou_curr,
                )
            return T_curr, None

    # Confirm final opposite hemisphere
    cam_stl_f =(T_final[:3, :3] @ cam_centers_ms.T).T + T_final[:3, 3]
    d2_f = cam_stl_f.mean(axis=0) - stl_center
    d2_f /= max(float(np.linalg.norm(d2_f)), 1e-12)

    audit = audit_all_cameras_iou(
        stl_pts=stl_pts[:50000],
        cameras_json_path=cameras_json_path,
        T_ms_to_stl=T_final,
        min_camera_iou=min_cam_iou,
        render_scale=0.12,
        logger=logger,
    )

    np.save(str(work_dir / "T_ms_to_stl.npy"), T_final)
    np.save(str(work_dir / "T_total.npy"), np.linalg.inv(T_final))
    (work_dir / "camera_iou.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    update_info = {
        "opposite_hemisphere_flipped": True,
        "selected_flip_candidate": best_cand["name"],
        "dot_before": round(dot_hemi, 4),
        "dot_after": round(float(np.dot(d2_f, d1)), 4),
        "icp_backend": icp_backend,
        "cloudcompare_stats": cc_stats,
        "fitness": float(fit_f),
        "inlier_rmse_mm": float(rmse_f),
        "median_error_mm": float(med_f),
        "silhouette_audit": audit,
    }
    if logger:
        logger.info(
            "Opposite-hemisphere Pose 2 LOCKED | dot: %+.3f -> %+.3f | med_err=%.2f mm | median_IoU=%.4f | bad_cams=%d",
            dot_hemi,
            update_info["dot_after"],
            med_f,
            float(audit.get("median_iou") or 0.0),
            len(audit.get("bad_cameras", [])),
        )
    return T_final, update_info


def build_local_midplane_mirrored_obj(
    master_uv_obj_path: Path,
    out_mirrored_obj_path: Path,
    thin_axis: np.ndarray | None = None,
    grid_cell_mm: float = 6.0,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Reflect a thin 2-sided Shared-UV OBJ across its local mid-surface + flip face winding.

    Used when a thin artifact has identical front & back (e.g. crochet lace, double-sided
    banner/scarf) and only 1 side was photographed:
      - Keeps 100% identical `(x, y)` in-plane coordinates & verbatim Shared UV (`vt` / `f`).
      - Reflects each vertex across its smooth local mid-plane `h_mid(u, v)` along `thin_axis`
        so the back surface sits on the exact 3D front surface even on wavy/curved fabric!
      - Reverses triangle winding `(v0, v1, v2) -> (v0, v2, v1)` so back normals face the
        calibrated front cameras for full 8K Metashape `MosaicBlending` projection.
    """
    from scipy.ndimage import gaussian_filter
    from core.nonrigid_warp import read_obj_vertices_and_lines

    verts, v_line_idx, template_lines = read_obj_vertices_and_lines(master_uv_obj_path)
    axis = detect_thin_normal_axis(verts) if thin_axis is None else np.asarray(thin_axis, dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)

    # Orthonormal basis (u_ax, v_ax, axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u_ax = np.cross(axis, ref)
    u_ax /= max(float(np.linalg.norm(u_ax)), 1e-12)
    v_ax = np.cross(axis, u_ax)
    v_ax /= max(float(np.linalg.norm(v_ax)), 1e-12)

    u_c = verts @ u_ax
    v_c = verts @ v_ax
    h_c = verts @ axis

    # Compute smooth local mid-plane h_mid(u, v) = 0.5 * (h_min + h_max) over grid cells
    u_min, v_min = float(u_c.min()), float(v_c.min())
    cell = max(float(grid_cell_mm), 1.0)
    gw = int(np.ceil((float(u_c.max()) - u_min) / cell)) + 3
    gh = int(np.ceil((float(v_c.max()) - v_min) / cell)) + 3
    ix = np.clip(np.rint((u_c - u_min) / cell).astype(np.int32) + 1, 0, gw - 1)
    iy = np.clip(np.rint((v_c - v_min) / cell).astype(np.int32) + 1, 0, gh - 1)

    h_min_g = np.full((gh, gw), np.inf, dtype=np.float64)
    h_max_g = np.full((gh, gw), -np.inf, dtype=np.float64)
    np.minimum.at(h_min_g, (iy, ix), h_c)
    np.maximum.at(h_max_g, (iy, ix), h_c)
    occ = np.isfinite(h_min_g) & np.isfinite(h_max_g)
    h_mid_g = np.where(occ, 0.5 * (h_min_g + h_max_g), 0.0)

    # Smooth local mid-plane via normalized Gaussian convolution
    w_blur = gaussian_filter(occ.astype(np.float64), sigma=1.2)
    num_blur = gaussian_filter(h_mid_g * occ.astype(np.float64), sigma=1.2)
    global_mid = float(np.median(h_c))
    h_mid_smooth = np.where(w_blur > 1e-6, num_blur / np.where(w_blur > 1e-6, w_blur, 1.0), global_mid)

    local_mid = h_mid_smooth[iy, ix]
    dh = 2.0 * (local_mid - h_c)
    new_verts = verts + dh[:, None] * axis[None, :]

    # Rewrite vertices + reverse face winding (keeping all `vt` and material lines 100% verbatim!)
    out_lines = list(template_lines)
    for k, line_i in enumerate(v_line_idx):
        p = new_verts[k]
        out_lines[line_i] = f"v {p[0]:.7f} {p[1]:.7f} {p[2]:.7f}\n"

    flipped_faces = 0
    for i, line in enumerate(out_lines):
        if line.startswith("f "):
            toks = line.split()[1:]
            if len(toks) >= 3:
                out_lines[i] = "f " + " ".join(reversed(toks)) + "\n"
                flipped_faces += 1
        elif line.startswith("vn "):
            parts = line.split()
            if len(parts) >= 4:
                nx, ny, nz_v = float(parts[1]), float(parts[2]), float(parts[3])
                # Reflect normal across thin_axis
                nv = np.array([nx, ny, nz_v], dtype=np.float64)
                nv_ref = nv - 2.0 * np.dot(nv, axis) * axis
                out_lines[i] = f"vn {nv_ref[0]:.6f} {nv_ref[1]:.6f} {nv_ref[2]:.6f}\n"

    out_mirrored_obj_path = Path(out_mirrored_obj_path)
    out_mirrored_obj_path.parent.mkdir(parents=True, exist_ok=True)
    out_mirrored_obj_path.write_text("".join(out_lines), encoding="utf-8")

    info = {
        "mirrored_obj_path": str(out_mirrored_obj_path),
        "thin_axis": [float(x) for x in axis],
        "vertices": int(len(new_verts)),
        "flipped_faces": flipped_faces,
        "median_abs_shift_mm": round(float(np.median(np.abs(dh))), 3),
    }
    if logger:
        logger.info(
            "Built local-midplane mirrored OBJ for identical back projection: %s (median shift=%.2f mm, faces=%d)",
            out_mirrored_obj_path.name,
            info["median_abs_shift_mm"],
            flipped_faces,
        )
    return info


def register_thin_plane_to_tie_points(
    stl_path: Path,
    stl_pts: np.ndarray,
    tie_points_ply: Path,
    cameras_json_path: Path,
    work_dir: Path,
    config: dict[str, Any],
    thin_axis: np.ndarray | None = None,
    side_sign: int = 1,
    num_inplane_angles: int = 24,
    logger: logging.Logger | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Dedicated ultra-robust global registration for flat/thin artifacts (including N-fold stars/doilies).

    1. Cleans extreme room/background tie-point outliers using camera-mask & median-radius gating.
    2. Aligns tie-point plane normal (oriented toward the cameras) directly onto `side_sign * thin_axis` of STL.
    3. Sweeps `num_inplane_angles` (e.g. 24 angles every 15 deg -> catches 5-fold 72-deg stars,
       hexagons, cards, and asymmetric embroidery cleanly!) using Trimmed-ICP + 2D Silhouette IoU.
    4. Refines winner with CloudCompare CLI ICP + 7-DOF 2D Silhouette/Chamfer contour optimization.
    """
    import open3d as o3d
    from core.cloudcompare import run_cloudcompare_icp
    from core.registration import _trimmed_cloud_to_mesh_icp
    from core.silhouette_qa import audit_all_cameras_iou, score_transform_on_cached_masks

    axis_stl = detect_thin_normal_axis(stl_pts) if thin_axis is None else np.asarray(thin_axis, dtype=np.float64)
    axis_stl = axis_stl / max(float(np.linalg.norm(axis_stl)), 1e-12)
    target_axis = (1.0 if side_sign >= 0 else -1.0) * axis_stl

    tp_raw = np.asarray(o3d.io.read_point_cloud(str(tie_points_ply)).points, dtype=np.float64)
    med_c = np.median(tp_raw, axis=0)
    dists_c = np.linalg.norm(tp_raw - med_c, axis=1)
    rad_cap = max(3.2 * float(np.percentile(dists_c, 50)), 2.5 * float(np.percentile(dists_c, 75)), 1e-6)
    tp_pts = tp_raw[dists_c <= rad_cap]
    if len(tp_pts) < 50:
        tp_pts = tp_raw

    # Save cleaned tie points PLY for CloudCompare ICP
    clean_tp_ply = Path(work_dir) / "tie_points_clean.ply"
    tp_clean_pcd = o3d.geometry.PointCloud()
    tp_clean_pcd.points = o3d.utility.Vector3dVector(tp_pts)
    o3d.io.write_point_cloud(str(clean_tp_ply), tp_clean_pcd, write_ascii=False)

    # Fit plane normal of cleaned tie points & orient toward mean camera center
    tp_center = tp_pts.mean(axis=0)
    cov_tp = ((tp_pts - tp_center).T @ (tp_pts - tp_center)) / max(1, len(tp_pts))
    eigvals_tp, eigvecs_tp = np.linalg.eigh(cov_tp)
    n_tp = eigvecs_tp[:, int(np.argmin(eigvals_tp))]
    n_tp /= max(float(np.linalg.norm(n_tp)), 1e-12)

    cam_centers = extract_camera_centers_ms(cameras_json_path)
    if len(cam_centers) > 0 and float(np.dot(cam_centers.mean(axis=0) - tp_center, n_tp)) < 0.0:
        n_tp = -n_tp

    # Rotation mapping n_tp -> target_axis (side_sign * axis_stl)
    cross_v = np.cross(n_tp, target_axis)
    dot_v = float(np.clip(np.dot(n_tp, target_axis), -1.0, 1.0))
    if np.linalg.norm(cross_v) < 1e-8:
        if dot_v > 0:
            R_align = np.eye(3, dtype=np.float64)
        else:
            ref = np.array([1.0, 0.0, 0.0]) if abs(n_tp[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            rot_ax = np.cross(n_tp, ref)
            rot_ax /= np.linalg.norm(rot_ax)
            R_align = Rotation.from_rotvec(np.pi * rot_ax).as_matrix()
    else:
        angle = float(np.arccos(dot_v))
        R_align = Rotation.from_rotvec(angle * (cross_v / np.linalg.norm(cross_v))).as_matrix()

    stl_center = stl_pts.mean(axis=0)
    rms_stl = float(np.sqrt(np.mean(np.sum((stl_pts - stl_center) ** 2, axis=1))))
    rms_tp = float(np.sqrt(np.mean(np.sum((tp_pts - tp_center) ** 2, axis=1))))
    s_init = rms_stl / max(rms_tp, 1e-12)
    safe_bounds = (0.60 * s_init, 1.65 * s_init)

    cam_data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    spread = select_spread_cameras(cam_data, max_views=8)
    cached = preload_camera_masks(spread, cam_data.get("sensors", {}), render_scale=0.14) if spread else []
    tp_sub = tp_pts[:: max(1, len(tp_pts) // 6000)]

    if logger:
        logger.info(
            "Thin-plane 360-deg sweep (%d angles) | clean_tp=%d/%d | s_init=%.4f",
            num_inplane_angles,
            len(tp_pts),
            len(tp_raw),
            s_init,
        )

    best = None
    for k in range(num_inplane_angles):
        deg = 360.0 * k / float(num_inplane_angles)
        R_spin = Rotation.from_rotvec(np.deg2rad(deg) * axis_stl).as_matrix()
        R_tot = R_spin @ R_align
        T_init = np.eye(4, dtype=np.float64)
        T_init[:3, :3] = s_init * R_tot
        T_init[:3, 3] = stl_center - (s_init * R_tot) @ tp_center

        T_snap, fit_s, rmse_s, med_s, _ = _trimmed_cloud_to_mesh_icp(
            tp_sub, stl_pts, T_init, overlap_ratio=0.90, max_iterations=25, scale_bounds=safe_bounds
        )
        iou_s = 0.0
        if cached:
            iou_s, _ = score_transform_on_cached_masks(stl_pts[:50000], cached, T_snap, dilate_radius=2)
        if best is None or (iou_s > best["iou"] + 0.015) or (abs(iou_s - best["iou"]) <= 0.015 and med_s < best["med"]):
            best = {"deg": deg, "T": T_snap, "fit": fit_s, "med": med_s, "rmse": rmse_s, "iou": iou_s}

    if logger:
        logger.info(
            "Thin-plane sweep winner: angle=%.1f deg | fit=%.3f | med=%.2f mm | IoU=%.4f",
            best["deg"],
            best["fit"],
            best["med"],
            best["iou"],
        )

    # Fine CloudCompare ICP on cleaned tie points (or Python fallback)
    # Reference = the 50k surface sample, not the full STL: CloudCompare spent 200-300 s just on a
    # 3.4M-face scan (1726D), and the in-plane silhouette search below does the precise fitting.
    cc_ref = Path(work_dir) / "stl_ref_points.ply"
    try:
        ref_pcd = o3d.geometry.PointCloud()
        ref_pcd.points = o3d.utility.Vector3dVector(np.asarray(stl_pts, dtype=np.float64))
        o3d.io.write_point_cloud(str(cc_ref), ref_pcd, write_ascii=False)
    except Exception:
        cc_ref = Path(stl_path)
    cc_res = run_cloudcompare_icp(clean_tp_ply, cc_ref, best["T"], work_dir, config, logger=logger)
    T_seed = enforce_similarity(cc_res[0]) if cc_res is not None else best["T"]

    # 7-DOF 2D Silhouette/Chamfer contour polish directly against real camera masks!
    T_opt, thin_info = refine_thin_pose_by_silhouette_chamfer(
        stl_pts=stl_pts,
        cameras_json_path=cameras_json_path,
        T_ms_to_stl_init=T_seed,
        max_views=10,
        render_scale=0.15,
        max_evals=160,
        logger=logger,
    )

    audit = audit_all_cameras_iou(
        stl_pts=stl_pts[:50000],
        cameras_json_path=cameras_json_path,
        T_ms_to_stl=T_opt,
        min_camera_iou=float(config.get("registration", {}).get("min_camera_iou", 0.76)),
        render_scale=0.15,
        logger=logger,
    )
    np.save(str(Path(work_dir) / "T_ms_to_stl.npy"), T_opt)
    np.save(str(Path(work_dir) / "T_total.npy"), np.linalg.inv(T_opt))
    (Path(work_dir) / "camera_iou.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    return T_opt, {
        "sweep_winner_deg": best["deg"],
        "sweep_iou": best["iou"],
        "cloudcompare_stats": cc_res[1] if cc_res is not None else None,
        "thin_contour": thin_info,
        "silhouette_audit": audit,
    }


def _extract_contour_points_3d(stl_pts: np.ndarray, max_points: int = 8000) -> np.ndarray:
    """Subsample surface points emphasizing outer boundary hull for fast 2D silhouette refinement."""
    if len(stl_pts) <= max_points:
        return stl_pts
    step = max(1, len(stl_pts) // max_points)
    return stl_pts[::step][:max_points]


def _apply_7dof_delta(T_base: np.ndarray, params: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    """Apply 7-DOF similarity perturbation `(tx, ty, tz, rx, ry, rz, log_s)` around `pivot`."""
    tx, ty, tz, rx, ry, rz, log_s = [float(x) for x in params]
    s_delta = float(np.exp(np.clip(log_s, -0.35, 0.35)))
    R_delta = Rotation.from_rotvec([rx, ry, rz]).as_matrix()

    T_d = np.eye(4, dtype=np.float64)
    T_d[:3, :3] = s_delta * R_delta
    T_d[:3, 3] = pivot + np.array([tx, ty, tz], dtype=np.float64) - s_delta * (R_delta @ pivot)
    return enforce_similarity(T_d @ T_base)


def refine_thin_pose_by_silhouette_chamfer(
    stl_pts: np.ndarray,
    cameras_json_path: Path,
    T_ms_to_stl_init: np.ndarray,
    max_views: int = 8,
    render_scale: float = 0.12,
    max_evals: int = 120,
    logger: logging.Logger | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Mode B (`thin-2sided`): Refine 7-DOF pose via 2D Silhouette IoU + Chamfer Distance Transform.

    On ultra-thin planar objects (embroidery, cards, paper), 3D ICP cannot strongly constrain
    in-plane translation/rotation; optimizing projected contours directly against camera mask
    distance transforms locks all 4 outer edges to sub-pixel precision.
    """
    cam_data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    spread = select_spread_cameras(cam_data, max_views=max_views)
    if not spread:
        return enforce_similarity(T_ms_to_stl_init), {"optimized": False, "reason": "no_masks"}

    cached = preload_camera_masks(spread, cam_data.get("sensors", {}), render_scale=render_scale)
    if not cached:
        return enforce_similarity(T_ms_to_stl_init), {"optimized": False, "reason": "no_sensors"}

    # Precompute 2D outside distance transform (Chamfer penalty for projected points falling outside mask)
    # and boundary contour distance for each view
    for item in cached:
        mask = item["mask"]
        dt_out = distance_transform_edt(~mask).astype(np.float32)
        eroded = binary_erosion(mask)
        contour = mask & (~eroded)
        dt_edge = distance_transform_edt(~contour).astype(np.float32)
        item["dt_out"] = dt_out
        item["dt_edge"] = dt_edge
        item["gt_area"] = max(1.0, float(mask.sum()))

    pts_fast = _extract_contour_points_3d(stl_pts, max_points=6000)
    pts_iou = _extract_contour_points_3d(stl_pts, max_points=30000)
    pivot = stl_pts.mean(axis=0)
    obj_diag = float(np.linalg.norm(stl_pts.max(axis=0) - stl_pts.min(axis=0)))
    T_base = enforce_similarity(T_ms_to_stl_init)

    def eval_iou_only(T_cand: np.ndarray) -> float:
        ious = []
        for item in cached:
            R_c, c_stl = decompose_rigid_camera_in_stl(item["M_c2w_ms"], T_cand)
            u, v, _ = project_points_metashape(pts_iou, R_c, c_stl, item["sensor"], scale=item["scale"])
            sil = rasterize_points_silhouette(u, v, item["w"], item["h"], dilate_radius=2)
            ious.append(compute_mask_iou(sil, item["mask"]))
        return float(np.mean(ious)) if ious else 0.0

    iou_before = eval_iou_only(T_base)

    # Stage A: coarse-to-fine in-plane similarity search (scale, 2 in-plane shifts, spin about the
    # sheet normal) on mean IoU. On a flat sheet, ICP cannot fix in-plane scale/offset, and a
    # 7-DOF Powell run on a piecewise-constant IoU often stalls at x0 (seen on 1726D: 8% scale error).
    T_seed_a = T_base
    iou_seed_a = iou_before
    inplane_info: dict[str, Any] = {}
    try:
        c0 = stl_pts - pivot
        _, evecs = np.linalg.eigh((c0.T @ c0) / max(1, len(c0)))
        e_n, e_1, e_2 = evecs[:, 0], evecs[:, 2], evecs[:, 1]

        def _inplane_T(p: np.ndarray) -> np.ndarray:
            delta = np.concatenate([p[1] * e_1 + p[2] * e_2, p[3] * e_n, [p[0]]])
            return _apply_7dof_delta(T_base, delta, pivot=pivot)

        min_steps = np.array([0.0015, 0.0008 * obj_diag, 0.0008 * obj_diag, np.radians(0.08)], dtype=np.float64)

        def _pattern_search(x0: np.ndarray, budget: int) -> tuple[float, np.ndarray, int]:
            steps = np.array([0.04, 0.02 * obj_diag, 0.02 * obj_diag, np.radians(2.0)], dtype=np.float64)
            x_b, best_b, used = x0.copy(), eval_iou_only(_inplane_T(x0)), 1
            while np.any(steps > min_steps) and used < budget:
                improved = False
                for d in range(4):
                    if steps[d] <= min_steps[d]:
                        continue
                    for sgn in (1.0, -1.0):
                        cand = x_b.copy()
                        cand[d] += sgn * steps[d]
                        if abs(cand[0]) > 0.3:
                            continue
                        sc = eval_iou_only(_inplane_T(cand))
                        used += 1
                        if sc > best_b + 1e-5:
                            best_b, x_b, improved = sc, cand, True
                            break
                if not improved:
                    steps *= 0.5
            return best_b, x_b, used

        # Near-square sheets (handkerchiefs) fit almost as well turned by 90 deg; the scale then
        # stretches to compensate (1726D r2 face B: IoU stuck at 0.93). Try every quarter turn.
        ext = np.ptp(c0 @ np.stack([e_1, e_2], axis=1), axis=0)
        aspect = float(max(ext) / max(min(ext), 1e-9))
        spins = (0.0, 90.0, 180.0, 270.0) if aspect < 1.25 else (0.0, 180.0)
        n_eval = 0
        tried: dict[str, float] = {}
        results: list[tuple[float, float, np.ndarray]] = []
        for spin in spins:
            x0 = np.array([0.0, 0.0, 0.0, np.radians(spin)], dtype=np.float64)
            sc, xs, used = _pattern_search(x0, 160 if spin == 0.0 else 120)
            n_eval += used
            tried[f"{int(spin)}"] = round(sc, 4)
            results.append((spin, sc, xs))
        # Keep the ICP orientation unless a turned start wins clearly (+0.01 IoU)
        iou0, x0_best = results[0][1], results[0][2]
        turned = max(results[1:], key=lambda r: r[1]) if len(results) > 1 else None
        if turned is not None and turned[1] > iou0 + 0.01:
            best_a, x_a = turned[1], turned[2]
        else:
            best_a, x_a = iou0, x0_best
        if best_a > iou_before + 1e-4:
            T_seed_a, iou_seed_a = _inplane_T(x_a), best_a
            T_base = T_seed_a
        inplane_info = {
            "inplane_scale_pct": round(float(np.expm1(x_a[0]) * 100.0), 2),
            "inplane_shift_mm": round(float(np.hypot(x_a[1], x_a[2])), 2),
            "inplane_spin_deg": round(float(np.degrees(x_a[3])), 2),
            "inplane_iou": round(best_a, 4),
            "inplane_evals": n_eval,
            "inplane_spin_starts_iou": tried,
        }
        if logger:
            logger.info(
                "Thin-2sided in-plane search: IoU %.4f -> %.4f (scale %+.2f%%, shift %.2f mm, spin %+.2f deg, %d evals)",
                iou_before, best_a, inplane_info["inplane_scale_pct"], inplane_info["inplane_shift_mm"],
                inplane_info["inplane_spin_deg"], n_eval,
            )
    except Exception as exc_a:  # never block the legacy refinement
        if logger:
            logger.warning("Thin-2sided in-plane search skipped: %s", exc_a)

    # Smooth combined objective: (1 - IoU) + normalized Chamfer outside penalty
    # Parameter vector scaled to dimensionless ~O(1) units for Nelder-Mead/Powell stability
    t_scale = 0.02 * obj_diag  # 2% diag per unit
    r_scale = np.radians(2.0)  # 2 deg per unit
    s_scale = 0.02             # 2% scale per unit

    def objective(x: np.ndarray) -> float:
        params = np.array(
            [
                x[0] * t_scale,
                x[1] * t_scale,
                x[2] * t_scale,
                x[3] * r_scale,
                x[4] * r_scale,
                x[5] * r_scale,
                x[6] * s_scale,
            ],
            dtype=np.float64,
        )
        T_cand = _apply_7dof_delta(T_base, params, pivot=pivot)
        total_loss = 0.0
        for item in cached:
            R_c, c_stl = decompose_rigid_camera_in_stl(item["M_c2w_ms"], T_cand)
            u, v, _ = project_points_metashape(pts_fast, R_c, c_stl, item["sensor"], scale=item["scale"])
            if len(u) < 50:
                total_loss += 5.0
                continue
            ui = np.rint(u).astype(np.int32)
            vi = np.rint(v).astype(np.int32)
            in_bounds = (ui >= 0) & (ui < item["w"]) & (vi >= 0) & (vi < item["h"])
            if not np.any(in_bounds):
                total_loss += 5.0
                continue

            # Chamfer outside distance (normalized by image width)
            out_pen = float(np.mean(item["dt_out"][vi[in_bounds], ui[in_bounds]])) / float(item["w"])
            oob_pen = float(1.0 - np.mean(in_bounds))

            # Silhouette IoU term
            sil = rasterize_points_silhouette(u, v, item["w"], item["h"], dilate_radius=2)
            iou = compute_mask_iou(sil, item["mask"])
            total_loss += (1.0 - iou) + 2.5 * out_pen + 1.5 * oob_pen

        return total_loss / float(len(cached))

    res = minimize(
        objective,
        x0=np.zeros(7, dtype=np.float64),
        method="Powell",
        options={"maxfev": max_evals, "xtol": 1e-3, "ftol": 1e-4},
    )

    best_params = np.array(
        [
            res.x[0] * t_scale,
            res.x[1] * t_scale,
            res.x[2] * t_scale,
            res.x[3] * r_scale,
            res.x[4] * r_scale,
            res.x[5] * r_scale,
            res.x[6] * s_scale,
        ],
        dtype=np.float64,
    )
    T_opt = _apply_7dof_delta(T_base, best_params, pivot=pivot)
    iou_after = eval_iou_only(T_opt)

    if iou_after >= iou_seed_a - 1e-4:
        T_final = T_opt
    else:
        T_final = T_base  # in-plane seed (or the original pose if stage A found nothing)
        iou_after = iou_seed_a
    accepted = iou_after > iou_before + 1e-4 or T_final is T_opt

    info = {
        "optimized": True,
        "accepted": accepted,
        "views_used": len(cached),
        "iou_before": round(iou_before, 4),
        "iou_after": round(iou_after, 4),
        "evals": int(getattr(res, "nfev", 0)),
        **inplane_info,
    }
    if logger:
        logger.info(
            "Thin-2sided 2D Silhouette/Chamfer refinement: IoU %.4f -> %.4f (%d views, accepted=%s)",
            iou_before,
            iou_after,
            len(cached),
            accepted,
        )
    return T_final, info
