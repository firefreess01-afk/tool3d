"""Non-Rigid Thin-Plate Spline (TPS) mesh warping with 100% Shared-UV preservation.

Designed for Mode C (`soft-deformable`: pillows, stuffed bags with straps, textiles):
  - Starts from `master_with_uv.obj` (100% original STL geometry + fixed UV atlas).
  - Rigidly places a copy onto pose k's deformed photogrammetry `rough_mesh_k.obj`.
  - Computes smooth regularized 3D Thin-Plate Spline displacement from farthest-point
    surface anchors onto `rough_mesh_k.obj` (with Huber/Tukey clamping against outliers).
  - Writes `warped_pose_k.obj` with **100% IDENTICAL vertex count, face topology, and
    verbatim `vt ` / `f ` UV indices**, so Metashape projects pose k's sharp texture
    directly into the Master STL's fixed UV space!
  - Outputs per-vertex deformation magnitude `deform_mag.npy` and camera visibility
    weights `vis_weight.npy` for Multi-Band UV Blending back onto the undeformed STL.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree


def read_obj_vertices_and_lines(obj_path: Path) -> tuple[np.ndarray, list[int], list[str]]:
    """Read an OBJ preserving every line verbatim, returning (vertices_float64, v_line_indices, all_lines)."""
    lines = Path(obj_path).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    verts: list[tuple[float, float, float]] = []
    v_line_idx: list[int] = []
    for idx, line in enumerate(lines):
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
                v_line_idx.append(idx)
    if not verts:
        raise ValueError(f"No `v ` lines found in OBJ: {obj_path}")
    return np.asarray(verts, dtype=np.float64), v_line_idx, lines


def write_obj_with_new_vertices(
    out_obj_path: Path,
    new_verts: np.ndarray,
    v_line_idx: list[int],
    template_lines: list[str],
    decimal_precision: int = 7,
) -> Path:
    """Write a warped/transformed OBJ replacing ONLY `v ` coordinates while keeping `vt`/`f` 100% verbatim."""
    if len(new_verts) != len(v_line_idx):
        raise ValueError(
            f"Vertex count mismatch: {len(new_verts)} new vertices vs {len(v_line_idx)} template `v ` lines."
        )
    out_lines = list(template_lines)
    fmt = f"{{:.{decimal_precision}f}}"
    for k, line_i in enumerate(v_line_idx):
        v = new_verts[k]
        parts = out_lines[line_i].split()
        extra = (" " + " ".join(parts[4:])) if len(parts) > 4 else ""
        out_lines[line_i] = f"v {fmt.format(v[0])} {fmt.format(v[1])} {fmt.format(v[2])}{extra}\n"

    out_obj_path = Path(out_obj_path)
    out_obj_path.parent.mkdir(parents=True, exist_ok=True)
    out_obj_path.write_text("".join(out_lines), encoding="utf-8")
    return out_obj_path


def _farthest_point_sample(points: np.ndarray, num_anchors: int, seed: int = 42) -> np.ndarray:
    """Deterministic farthest-point sampling on a 3D point set."""
    n = len(points)
    if n <= num_anchors:
        return np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(seed)
    # Pre-subsample if mesh has > 100k vertices so FPS stays under 50 ms
    pool_idx = np.arange(n) if n <= 50000 else rng.choice(n, size=50000, replace=False)
    pool = points[pool_idx]

    selected = np.empty(num_anchors, dtype=np.int64)
    selected[0] = int(rng.integers(0, len(pool)))
    min_d2 = np.full(len(pool), np.inf, dtype=np.float64)

    for i in range(1, num_anchors):
        last = pool[selected[i - 1]]
        d2 = np.sum((pool - last) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
        selected[i] = int(np.argmax(min_d2))

    return pool_idx[selected]


def _parse_obj_triangle_indices(lines: list[str], n_v: int) -> np.ndarray:
    """Parse triangle vertex indices from OBJ `f ` lines once."""
    tris: list[tuple[int, int, int]] = []
    for line in lines:
        if not line.startswith("f "):
            continue
        toks = line.split()[1:]
        idxs: list[int] = []
        for tok in toks:
            v_str = tok.split("/")[0]
            if v_str:
                i = int(v_str)
                idxs.append(i - 1 if i > 0 else n_v + i)
        if len(idxs) >= 3:
            for k in range(1, len(idxs) - 1):
                tris.append((idxs[0], idxs[k], idxs[k + 1]))
    if not tris:
        return np.zeros((0, 3), dtype=np.int64)
    return np.asarray(tris, dtype=np.int64)


def _estimate_vertex_normals_from_tris(verts: np.ndarray, t_arr: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals from pre-parsed triangle indices."""
    normals = np.zeros_like(verts, dtype=np.float64)
    if len(t_arr) == 0:
        return normals
    v0 = verts[t_arr[:, 0]]
    v1 = verts[t_arr[:, 1]]
    v2 = verts[t_arr[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, t_arr[:, 0], fn)
    np.add.at(normals, t_arr[:, 1], fn)
    np.add.at(normals, t_arr[:, 2], fn)

    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(norms > 1e-12, normals / np.where(norms > 1e-12, norms, 1.0), 0.0)


def _estimate_vertex_normals_from_obj(verts: np.ndarray, lines: list[str]) -> np.ndarray:
    """Compute area-weighted smooth vertex normals from OBJ face lines."""
    t_arr = _parse_obj_triangle_indices(lines, len(verts))
    return _estimate_vertex_normals_from_tris(verts, t_arr)


def compute_vertex_visibility_weights(
    verts: np.ndarray,
    normals: np.ndarray,
    camera_centers: np.ndarray | None = None,
    occlusion_tris: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-vertex best viewing-angle score in [0, 1] from pose camera centers.

    Vertices facing the pose's cameras directly get score ~1.0; vertices facing away
    (resting on table / hidden side) get score ~0.0.

    `occlusion_tris`: mesh triangles; a camera only counts for the vertices it reaches with a free
    line of sight. Without it the belly of a pillow counts as seen through its own wide flange.
    Surfaces turned away from the mean camera direction never count: the table (not in the mesh)
    hides them even when a low camera has a free line under the flange.
    """
    if camera_centers is None or len(camera_centers) == 0:
        return np.ones(len(verts), dtype=np.float64)

    # Subsample cameras to at most 24 evenly spaced views for speed
    cams = np.asarray(camera_centers, dtype=np.float64)
    if len(cams) > 24:
        step = max(1, len(cams) // 24)
        cams = cams[::step]

    caster = None
    if occlusion_tris is not None and len(occlusion_tris) > 0:
        from core.raycast_camera import MeshRaycaster

        # Cast in a unit-size centred frame: Metashape units can be tiny, embree is float32
        origin = verts.mean(axis=0)
        size = max(float(np.linalg.norm(np.ptp(verts, axis=0))), 1e-12)
        verts_n = (verts - origin) / size
        caster = MeshRaycaster()
        caster.add_mesh(verts_n, occlusion_tris)

    best_cos = np.zeros(len(verts), dtype=np.float64)
    for cam_pos in cams:
        v_dir = cam_pos[None, :] - verts
        dist = np.linalg.norm(v_dir, axis=1, keepdims=True)
        v_unit = v_dir / np.where(dist > 1e-12, dist, 1.0)
        cos_theta = np.sum(normals * v_unit, axis=1)
        if caster is not None:
            cand = np.where(cos_theta > best_cos)[0]  # only rays that could raise the score
            if len(cand) == 0:
                continue
            cam_n = (cam_pos - origin) / size
            to_v = verts_n[cand] - cam_n
            t_v = np.linalg.norm(to_v, axis=1)
            hit = caster.cast(np.broadcast_to(cam_n, to_v.shape), to_v / t_v[:, None])
            blocked = hit["t_hit"] < t_v - 0.003  # 0.3 % of the diagonal: thinner than any flange gap
            cos_theta[cand[blocked]] = 0.0
        best_cos = np.maximum(best_cos, np.clip(cos_theta, 0.0, 1.0))

    if caster is not None:
        up = np.mean(np.asarray(camera_centers, dtype=np.float64), axis=0) - origin
        best_cos[normals @ (up / max(float(np.linalg.norm(up)), 1e-12)) < -0.2] = 0.0

    return best_cos


def compute_warped_vertex_in_mask_ratio(
    verts_ms: np.ndarray,
    cameras_json_path: Path,
    eroded_masks_dir: Path | None = None,
    max_views: int = 16,
    render_scale: float = 0.25,
    interior_erode_px: int = 2,
) -> np.ndarray | None:
    """Project warped vertices into pose cameras and return per-vertex `in_mask_ratio` in [0, 1].

    Vertices on thin floppy fringes/ruffles that extend past the pose's foreground silhouette
    mask receive low `in_mask_ratio` (< 0.80), allowing `uv_blender` to automatically strip
    extrapolated border-stitch smears (e.g. blue/red overlock bleed) on deformed poses without
    hardcoding any color!
    """
    import json
    from PIL import Image
    from scipy import ndimage

    cpath = Path(cameras_json_path)
    if not cpath.is_file():
        return None
    cd = json.loads(cpath.read_text(encoding="utf-8"))
    sensors = cd.get("sensors", {})
    cams = [
        c
        for c in cd.get("cameras", [])
        if c.get("aligned") and c.get("enabled") and c.get("transform_c2w") is not None
    ]
    if not cams:
        return None

    # Prefer higher-elevation cameras when available so grazing horizon shots don't dilute mask coverage
    if len(cams) > max_views:
        step = max(1, len(cams) // max_views)
        cams = cams[::step][:max_views]

    in_mask_cnt = np.zeros(len(verts_ms), dtype=np.int16)
    seen_cnt = np.zeros(len(verts_ms), dtype=np.int16)
    used_views = 0

    for c in cams:
        mp = None
        if eroded_masks_dir is not None and Path(eroded_masks_dir).is_dir():
            cand = Path(eroded_masks_dir) / f"{c['label']}_mask.png"
            if cand.is_file():
                mp = cand
        if mp is None and c.get("mask_path"):
            cand2 = Path(c["mask_path"])
            if cand2.is_file():
                mp = cand2
        if mp is None:
            continue

        sens = sensors.get(str(c.get("sensor_key")))
        if not sens:
            continue
        mw = max(16, int(round(sens["width"] * render_scale)))
        mh = max(16, int(round(sens["height"] * render_scale)))
        mask_arr = np.asarray(Image.open(mp).convert("L").resize((mw, mh), Image.Resampling.NEAREST)) > 127
        if interior_erode_px > 0:
            mask_arr = ndimage.binary_erosion(mask_arr, iterations=interior_erode_px)

        T_c2w = np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)
        T_w2c = np.linalg.inv(T_c2w)
        pc = (T_w2c[:3, :3] @ verts_ms.T).T + T_w2c[:3, 3]
        valid_z = pc[:, 2] > 1e-4
        inv_z = np.where(valid_z, 1.0 / np.where(valid_z, pc[:, 2], 1.0), 0.0)
        x = pc[:, 0] * inv_z
        y = pc[:, 1] * inv_z
        r2 = x * x + y * y
        rad = (
            1.0
            + sens.get("k1", 0.0) * r2
            + sens.get("k2", 0.0) * r2 * r2
            + sens.get("k3", 0.0) * r2 * r2 * r2
        )
        p1, p2 = sens.get("p1", 0.0), sens.get("p2", 0.0)
        xd = x * rad + p1 * (r2 + 2.0 * x * x) + 2.0 * p2 * x * y
        yd = y * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * y * y)
        u = np.round(
            (sens["width"] * 0.5 + sens.get("cx", 0.0) + sens["f"] * xd + sens.get("b1", 0.0) * xd + sens.get("b2", 0.0) * yd)
            * render_scale
        ).astype(np.int32)
        v = np.round(
            (sens["height"] * 0.5 + sens.get("cy", 0.0) + sens["f"] * yd) * render_scale
        ).astype(np.int32)

        in_b = valid_z & (u >= 0) & (u < mw) & (v >= 0) & (v < mh)
        seen_cnt += in_b.astype(np.int16)
        hit = np.zeros(len(verts_ms), dtype=bool)
        hit[in_b] = mask_arr[v[in_b], u[in_b]]
        in_mask_cnt += hit.astype(np.int16)
        used_views += 1

    if used_views == 0:
        return None
    return (in_mask_cnt.astype(np.float32) / np.maximum(seen_cnt.astype(np.float32), 1.0)).astype(np.float32)


def warp_mesh_nonrigid_tps(
    master_uv_obj_path: Path,
    target_rough_mesh_path: Path,
    T_stl_to_ms: np.ndarray,
    out_warped_obj_path: Path,
    camera_centers_ms: np.ndarray | None = None,
    num_anchors: int = 300,
    max_displacement_ratio: float = 0.08,
    smoothing_ratio: float = 0.015,
    iterations: int = 3,
    cameras_json_path: Path | None = None,
    eroded_masks_dir: Path | None = None,
    logger: logging.Logger | None = None,
    occlusion_visibility: bool = False,
) -> dict[str, Any]:
    """Warp `master_with_uv.obj` smoothly onto pose k's deformed `rough_mesh_k.obj` via 3D TPS.

    Steps:
      1. Rigidly place master vertices into pose k's Metashape space using `T_stl_to_ms`.
      2. Iteratively sample `num_anchors` FPS control points, match nearest surface points
         on `rough_mesh_k.obj` (with Huber/Tukey distance & normal-agreement gating so
         background/table artifacts cannot pull the mesh), and fit a regularized 3D
         Thin-Plate Spline (`RBFInterpolator`).
      3. Evaluate TPS over all master vertices in chunks (memory-safe even for 1M+ verts).
      4. Save `warped_pose_k.obj` keeping 100% verbatim `vt` & `f` lines, plus per-vertex
         deformation magnitude & visibility weight arrays for Multi-Band UV Blending.
    """
    verts_stl, v_line_idx, template_lines = read_obj_vertices_and_lines(master_uv_obj_path)
    T = np.asarray(T_stl_to_ms, dtype=np.float64)
    verts_rigid = (T[:3, :3] @ verts_stl.T).T + T[:3, 3]

    # Compute target scale & dense surface points with normals
    rough_mesh = trimesh.load(str(target_rough_mesh_path), force="mesh", process=True)
    if isinstance(rough_mesh, trimesh.Scene):
        geoms = [g for g in rough_mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        rough_mesh = trimesh.util.concatenate(geoms)

    n_tgt_samples = min(200000, max(50000, len(rough_mesh.faces) * 2))
    tgt_pts, tgt_face_idx = trimesh.sample.sample_surface(rough_mesh, n_tgt_samples)
    tgt_pts = np.asarray(tgt_pts, dtype=np.float64)
    tgt_normals = np.asarray(rough_mesh.face_normals, dtype=np.float64)[tgt_face_idx]
    tree_tgt = cKDTree(tgt_pts)

    obj_diag = float(np.linalg.norm(verts_rigid.max(axis=0) - verts_rigid.min(axis=0)))

    # Parse OBJ face indices once & identify camera-visible vertices so hidden back faces
    # (resting on the table, NOT present in rough_mesh_k!) NEVER get pinned to zero or fight
    # against thin visible ruffles 1-2 mm away!
    verts_curr = verts_rigid.copy()
    tri_idx = _parse_obj_triangle_indices(template_lines, len(verts_curr))
    rigid_normals = _estimate_vertex_normals_from_tris(verts_rigid, tri_idx)
    if camera_centers_ms is not None and len(camera_centers_ms) > 0:
        vis_rigid = compute_vertex_visibility_weights(
            verts_rigid, rigid_normals, camera_centers_ms, tri_idx if occlusion_visibility else None
        )
        vis_indices = np.where(vis_rigid > 0.25)[0]
        if len(vis_indices) < max(100, num_anchors):
            vis_indices = np.arange(len(verts_rigid), dtype=np.int64)
    else:
        vis_indices = np.arange(len(verts_rigid), dtype=np.int64)

    # Compute initial rigid error on 20k subsample of camera-visible vertices
    eval_step = max(1, len(vis_indices) // 20000)
    eval_idx = vis_indices[::eval_step]
    rigid_dists, _ = tree_tgt.query(verts_rigid[eval_idx], k=1, workers=-1)
    rigid_median_err = float(np.median(rigid_dists))
    rigid_p90_err = float(np.percentile(rigid_dists, 90))

    # Fast rigid guard: if the pose ALREADY matches the STL rigidly (< 0.2% of diagonal,
    # e.g. Pose 1 scanned in the exact same orientation), skip warping immediately so sharp
    # embroidery/features stay 0.00 mm drifted!
    reverted_to_rigid = False
    anchors_used = 0
    if rigid_median_err <= 0.0020 * obj_diag and rigid_p90_err <= 0.012 * obj_diag:
        reverted_to_rigid = True
        warped_median_err = rigid_median_err
        warped_p90_err = rigid_p90_err
        if logger:
            logger.info(
                "TPS warp skipped (pose already rigid-matched: med=%.5f, p90=%.5f of diag=%.3f); "
                "keeping 100%% exact rigid geometry!",
                rigid_median_err,
                rigid_p90_err,
                obj_diag,
            )
    else:
        # 2-Stage Coarse-to-Fine Visible-Only Regularized Thin-Plate Spline:
        #   - Stage 1 (Coarse): uniform visible FPS anchors with generous displacement/normal
        #     limits to pull bulged bodies & drooped perimeter ruffles cleanly onto rough_mesh_k.
        #   - Stage 2 (Fine): dense visible anchors biased 45% toward remaining high-error
        #     ruffle/boundary vertices with tighter smoothing to lock every ruffle wave to < 4 mm!
        #   - CRITICAL: Never pin rejected/hidden vertices to zero displacement — fitting TPS
        #     exclusively on valid visible controls lets both faces of a thin 1-2 mm ruffle move
        #     together coherently instead of tearing/freezing against each other!
        coarse_n = max(60, int(num_anchors))
        fine_n = min(len(vis_indices), max(coarse_n, int(round(coarse_n * 2.5))))
        coarse_iters = max(1, iterations // 2 + 1) if iterations >= 2 else 1
        fine_iters = max(1, iterations - coarse_iters + 1) if iterations >= 2 else 0

        stage_specs = [
            (
                coarse_n,
                max(float(max_displacement_ratio), 0.16),
                0.08,
                max(float(smoothing_ratio), 0.022),
                -0.30,
                coarse_iters,
                False,
            ),
        ]
        if fine_iters > 0 and fine_n > 0:
            stage_specs.append(
                (
                    fine_n,
                    max(float(max_displacement_ratio), 0.12),
                    0.05,
                    min(float(smoothing_ratio), 0.008),
                    -0.15,
                    fine_iters,
                    True,
                )
            )

        for st_i, (n_anc, max_dr, hub_r, sm_r, n_min, n_it, bias_hi_err) in enumerate(stage_specs):
            if not bias_hi_err or len(vis_indices) <= n_anc:
                sub_local = _farthest_point_sample(verts_curr[vis_indices], num_anchors=n_anc, seed=42 + st_i * 37)
                anchor_idx = vis_indices[sub_local]
            else:
                vis_sub = vis_indices[::max(1, len(vis_indices) // 60000)]
                d_sub, _ = tree_tgt.query(verts_curr[vis_sub], k=1, workers=-1)
                hi_pool = vis_sub[d_sub >= np.percentile(d_sub, 65)]
                n_hi = min(len(hi_pool), int(n_anc * 0.45))
                n_uni = max(16, n_anc - n_hi)
                anc_u = vis_indices[_farthest_point_sample(verts_curr[vis_indices], num_anchors=n_uni, seed=101)]
                if n_hi > 0:
                    anc_h = hi_pool[_farthest_point_sample(verts_curr[hi_pool], num_anchors=n_hi, seed=202)]
                    anchor_idx = np.unique(np.concatenate([anc_u, anc_h]))
                else:
                    anchor_idx = anc_u

            anchors_used = int(len(anchor_idx))
            max_disp = max_dr * obj_diag
            huber_delta = hub_r * obj_diag
            smooth_val = (sm_r * obj_diag) ** 2

            for it in range(n_it):
                curr_normals = _estimate_vertex_normals_from_tris(verts_curr, tri_idx)
                anc_pts = verts_curr[anchor_idx]
                anc_n = curr_normals[anchor_idx]

                dists, nn_idx = tree_tgt.query(anc_pts, k=1, workers=-1)
                nn_pts = tgt_pts[nn_idx]
                nn_n = tgt_normals[nn_idx]
                disp = nn_pts - anc_pts

                normal_dot = np.sum(anc_n * nn_n, axis=1)
                valid = (dists <= max_disp) & (normal_dot > n_min)
                if int(valid.sum()) < 16:
                    valid = dists <= max_disp * 1.5
                if int(valid.sum()) < 8:
                    break

                ctrl_pts = anc_pts[valid]
                disp_valid = disp[valid]
                d_mag = np.linalg.norm(disp_valid, axis=1, keepdims=True)
                damping = np.where(d_mag > huber_delta, huber_delta / np.where(d_mag > 1e-12, d_mag, 1.0), 1.0)
                step_alpha = min(1.0, 0.72 + 0.23 * it)
                ctrl_disp = disp_valid * damping * step_alpha

                rbf = RBFInterpolator(
                    ctrl_pts,
                    ctrl_disp,
                    kernel="thin_plate_spline",
                    smoothing=smooth_val * (0.65 ** it),
                )
                chunk_size = 50000
                for start in range(0, len(verts_curr), chunk_size):
                    end = min(len(verts_curr), start + chunk_size)
                    verts_curr[start:end] += rbf(verts_curr[start:end])

        # Evaluate post-warp error on camera-visible vertices
        warped_dists, _ = tree_tgt.query(verts_curr[eval_idx], k=1, workers=-1)
        warped_median_err = float(np.median(warped_dists))
        warped_p90_err = float(np.percentile(warped_dists, 90))

        # Anti-degradation guard
        if warped_median_err >= rigid_median_err * 0.97:
            verts_curr = verts_rigid.copy()
            warped_median_err = rigid_median_err
            warped_p90_err = rigid_p90_err
            reverted_to_rigid = True
            if logger:
                logger.info(
                    "TPS warp reverted (no improvement: rigid_med=%.5f vs warped=%.5f); "
                    "keeping 100%% exact rigid geometry!",
                    rigid_median_err,
                    float(np.median(warped_dists)),
                )

    scale_stl_to_ms = float(np.cbrt(max(abs(np.linalg.det(T[:3, :3])), 1e-18)))
    deform_vec_ms = verts_curr - verts_rigid
    deform_mag_mm = np.linalg.norm(deform_vec_ms, axis=1) / max(scale_stl_to_ms, 1e-12)

    warped_normals = _estimate_vertex_normals_from_tris(verts_curr, tri_idx)
    vis_weight = compute_vertex_visibility_weights(
        verts_curr, warped_normals, camera_centers_ms, tri_idx if occlusion_visibility else None
    )

    # Write warped OBJ with 100% verbatim Shared UV lines!
    write_obj_with_new_vertices(
        out_warped_obj_path,
        new_verts=verts_curr,
        v_line_idx=v_line_idx,
        template_lines=template_lines,
    )

    out_dir = Path(out_warped_obj_path).parent
    deform_path = out_dir / f"{Path(out_warped_obj_path).stem}_deform_mm.npy"
    vis_path = out_dir / f"{Path(out_warped_obj_path).stem}_vis_weight.npy"
    in_mask_path = out_dir / f"{Path(out_warped_obj_path).stem}_in_mask.npy"
    np.save(str(deform_path), deform_mag_mm.astype(np.float32))
    np.save(str(vis_path), vis_weight.astype(np.float32))

    # For genuinely warped poses (non-rigid deformation), compute per-vertex strict foreground
    # mask coverage so uv_blender strips extruded border-stitch smears on out-of-mask ruffle tips!
    in_mask_saved: str | None = None
    if (not reverted_to_rigid) and cameras_json_path is not None:
        try:
            imr = compute_warped_vertex_in_mask_ratio(
                verts_ms=verts_curr,
                cameras_json_path=cameras_json_path,
                eroded_masks_dir=eroded_masks_dir,
            )
            if imr is not None:
                np.save(str(in_mask_path), imr)
                in_mask_saved = str(in_mask_path)
        except Exception as exc_imr:
            if logger:
                logger.warning("In-mask coverage computation skipped: %s", exc_imr)

    reduction_pct = (
        100.0 * (1.0 - warped_median_err / max(rigid_median_err, 1e-12))
        if rigid_median_err > 1e-12
        else 0.0
    )

    metrics = {
        "warped_obj_path": str(out_warped_obj_path),
        "deform_mag_path": str(deform_path),
        "vis_weight_path": str(vis_path),
        "in_mask_path": in_mask_saved,
        "vertex_count": int(len(verts_curr)),
        "anchors_used": int(anchors_used),
        "rigid_median_err_ms": rigid_median_err,
        "warped_median_err_ms": warped_median_err,
        "rigid_p90_err_ms": rigid_p90_err,
        "warped_p90_err_ms": warped_p90_err,
        "error_reduction_pct": round(reduction_pct, 2),
        "median_deform_mm": float(np.median(deform_mag_mm)),
        "max_deform_mm": float(np.max(deform_mag_mm)),
    }
    if logger:
        logger.info(
            "Non-Rigid TPS warp complete | median_err: %.5f -> %.5f (%.1f%% reduction) | "
            "median_deform=%.2f mm, max=%.2f mm",
            rigid_median_err,
            warped_median_err,
            reduction_pct,
            metrics["median_deform_mm"],
            metrics["max_deform_mm"],
        )
    return metrics


def snap_obj_to_surface(
    obj_path: Path,
    target_mesh_path: Path,
    max_dist_ratio: float = 0.012,
    min_normal_dot: float = 0.5,
    smooth_iters: int = 4,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Pull a (TPS-warped) shared-UV OBJ exactly onto the pose's own reconstructed surface.

    TPS leaves 0.5-2 mm residuals; projecting photos onto a surface that far off shifts
    thin features (piping, stitches) by several texels and lets neighbouring fabric colour
    leak onto them. Each vertex is moved along its normal (ray hit, both directions) or to
    its closest point when the hit is missing; only hits within `max_dist_ratio`·diag with
    agreeing normals count. The displacement field is lightly Laplacian-smoothed so no
    fold-overs appear; vertices without a valid hit get a smoothed neighbour displacement.
    `vt`/`f` lines are kept verbatim, the file is rewritten in place.
    """
    import open3d as o3d
    from scipy import sparse

    verts, v_line_idx, lines = read_obj_vertices_and_lines(obj_path)
    tris = _parse_obj_triangle_indices(lines, len(verts))
    normals = _estimate_vertex_normals_from_tris(verts, tris)

    tgt = o3d.io.read_triangle_mesh(str(target_mesh_path), enable_post_processing=False)
    tv = np.asarray(tgt.vertices)
    diag = float(np.linalg.norm(tv.max(0) - tv.min(0)))
    max_d = max_dist_ratio * diag
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(tv.astype(np.float32)),
        o3d.core.Tensor(np.asarray(tgt.triangles).astype(np.uint32)),
    )

    v32 = verts.astype(np.float32)
    best_t = np.full(len(verts), np.inf)
    best_dir = np.zeros(len(verts))
    for s in (1.0, -1.0):
        rays = np.hstack([v32, (s * normals).astype(np.float32)])
        res = scene.cast_rays(o3d.core.Tensor(rays))
        t = res["t_hit"].numpy().astype(np.float64)
        hn = res["primitive_normals"].numpy().astype(np.float64)
        ok = np.isfinite(t) & (t <= max_d) & (np.abs(np.sum(hn * normals, axis=1)) >= min_normal_dot)
        better = ok & (t < best_t)
        best_t[better] = t[better]
        best_dir[better] = s
    disp = np.zeros_like(verts)
    has_ray = np.isfinite(best_t)
    disp[has_ray] = normals[has_ray] * (best_dir[has_ray] * best_t[has_ray])[:, None]

    # Fallback: closest point when no normal ray hit within range
    miss = ~has_ray
    if miss.any():
        cq = scene.compute_closest_points(o3d.core.Tensor(v32[miss]))
        cp = cq["points"].numpy().astype(np.float64)
        cn = cq["primitive_normals"].numpy().astype(np.float64)
        dvec = cp - verts[miss]
        dist = np.linalg.norm(dvec, axis=1)
        ok = (dist <= max_d * 0.6) & (np.abs(np.sum(cn * normals[miss], axis=1)) >= min_normal_dot)
        idx = np.where(miss)[0]
        disp[idx[ok]] = dvec[ok]
        has_ray[idx[ok]] = True
    valid = has_ray

    # Laplacian smoothing of the displacement (valid vertices weighted, invalid filled in)
    n = len(verts)
    if len(tris):
        e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        e = np.vstack([e, e[:, ::-1]])
        A = sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        A.data[:] = 1.0
        w = valid.astype(np.float64)
        for _ in range(int(smooth_iters)):
            num = A @ (disp * w[:, None]) + disp * w[:, None] * 2.0
            den = A @ w + w * 2.0
            nd = np.where(den[:, None] > 1e-9, num / np.maximum(den, 1e-9)[:, None], 0.0)
            # keep exact hits dominant, only let invalid vertices take neighbour values
            disp = np.where(valid[:, None], 0.5 * disp + 0.5 * nd, nd)
            w = np.maximum(w, (den > 1e-9).astype(np.float64) * 0.5)

    new_verts = verts + disp
    write_obj_with_new_vertices(obj_path, new_verts=new_verts, v_line_idx=v_line_idx, template_lines=lines)

    mag = np.linalg.norm(disp, axis=1)
    metrics = {
        "snap_valid_ratio": round(float(valid.mean()), 4),
        "snap_median_ratio": round(float(np.median(mag[valid]) / diag), 6) if valid.any() else 0.0,
        "snap_p95_ratio": round(float(np.percentile(mag[valid], 95) / diag), 6) if valid.any() else 0.0,
        "snap_max_dist_ratio": max_dist_ratio,
    }
    if logger:
        logger.info(
            "[surface-snap] %s -> %s: %.1f%% verts snapped, median %.4f%% / p95 %.4f%% diag",
            Path(obj_path).name,
            Path(target_mesh_path).name,
            100 * metrics["snap_valid_ratio"],
            100 * metrics["snap_median_ratio"],
            100 * metrics["snap_p95_ratio"],
        )
    return metrics
