"""Register + bend the scan onto the FLIPPED pose of a cloth object (`multiface.soft_flip_bend`).

A flipped pillow keeps its cloth but not its shape: the filling settles and a wide flange falls to
the other side. A scale-free ICP then shrinks the pose (9167D-2100: -13 %) and cannot tell 0 from
180 deg. Here the scale comes from the still background shared by both poses, both turns are bent
and judged by the photo outlines, and the winner is refined with `core.cloth_arap`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np


def fit_similarity(a: np.ndarray, b: np.ndarray, rounds: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robust 4x4 similarity a -> b. Returns (T, residuals, inliers)."""
    keep = np.ones(len(a), bool)
    T, r = np.eye(4), np.zeros(len(a))
    for _ in range(rounds):
        ma, mb = a[keep].mean(0), b[keep].mean(0)
        A, B = a[keep] - ma, b[keep] - mb
        U, D, Vt = np.linalg.svd(B.T @ A / keep.sum())
        E = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
        R = U @ E @ Vt
        s = float((D * np.diag(E)).sum() / (A**2).sum(1).mean())
        T[:3, :3], T[:3, 3] = s * R, mb - s * R @ ma
        r = np.linalg.norm(a @ T[:3, :3].T + T[:3, 3] - b, axis=1)
        keep = r <= max(3.0 * float(np.median(r)), 1e-9)
    return T, r, keep


def scale_from_background(centers: dict[str, list[float]], ref_cameras_json: Path, cameras_json: Path,
                          T_ref: np.ndarray, diag_mm: float) -> dict[str, Any]:
    """mm per Metashape unit of a pose, carried over from the reference pose through the common frame."""
    fits = []
    for p in (ref_cameras_json, cameras_json):
        cams = [c for c in json.loads(Path(p).read_text(encoding="utf-8"))["cameras"] if c.get("transform_c2w") is not None]
        k = [c for c in cams if c["label"] in centers]
        if len(k) < max(8, 0.6 * len(cams)):
            return {"ok": False, "reason": f"{len(k)}/{len(cams)} cameras share the background"}
        T, r, keep = fit_similarity(np.array([np.reshape(c["transform_c2w"], (4, 4))[:3, 3] for c in k], float),
                                    np.array([centers[c["label"]] for c in k], float))
        fits.append((float(np.cbrt(np.linalg.det(T[:3, :3]))), float(np.median(r)), int(keep.sum()), len(k)))
    mm_per_bg = float(np.cbrt(np.linalg.det(T_ref[:3, :3]))) / fits[0][0]
    err = max(f[1] for f in fits) * mm_per_bg
    return {"ok": err < 0.01 * diag_mm, "mm_per_unit": fits[1][0] * mm_per_bg, "camera_residual_mm": err,
            "cameras": [f"{f[2]}/{f[3]}" for f in fits], "reason": "" if err < 0.01 * diag_mm else "background moved"}


def openwork_points(verts: np.ndarray, faces: np.ndarray, axis: int, step: float = 0.5, min_holes: int = 40) -> np.ndarray | None:
    """Centres of small holes that go right through the cloth along the thin axis (hemstitch, lace)."""
    from scipy import ndimage as nd

    from core.raycast_camera import MeshRaycaster

    rc = MeshRaycaster()
    rc.add_mesh(verts, faces)
    a, b = [i for i in range(3) if i != axis]
    lo, hi = verts.min(0), verts.max(0)
    ga, gb = np.meshgrid(np.arange(lo[a], hi[a], step), np.arange(lo[b], hi[b], step))
    o = np.zeros((ga.size, 3))
    top = hi[axis] + 10.0
    o[:, a], o[:, b], o[:, axis] = ga.ravel(), gb.ravel(), top
    d = np.zeros_like(o)
    d[:, axis] = -1.0
    t = rc.cast(o, d)["t_hit"].reshape(ga.shape)
    hit = np.isfinite(t)
    hole = nd.binary_fill_holes(hit) & ~hit
    lab, k = nd.label(hole)
    if k == 0:
        return None
    idx = np.arange(1, k + 1)
    small = nd.sum(hole, lab, idx) * step * step < 60.0
    if small.sum() < min_holes:
        return None
    c = np.array(nd.center_of_mass(hole, lab, idx[small]))
    ci = np.clip(c.round().astype(int), 0, np.array(hit.shape) - 1)
    height = nd.maximum_filter(np.where(hit, top - t, -1e9), size=5)[ci[:, 0], ci[:, 1]]
    out = np.zeros((len(c), 3))
    out[:, a], out[:, b], out[:, axis] = lo[a] + c[:, 1] * step, lo[b] + c[:, 0] * step, height
    return out[height > -1e8]


def bend_onto_flipped_pose(
    master_uv_obj: Path, rough_mesh: Path, cameras_json: Path, masks_dir: Path, photos_dir: Path,
    T_guess: np.ndarray, mm_per_unit: float, out_warped_obj: Path, node_spacing_mm: float = 9.0,
    logger: Any = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fixed-scale registration (0 / 180 deg) + cloth bend. Writes the warped OBJ in the pose's Metashape
    space plus the per-vertex arrays the UV blender needs. Returns (T_ms_to_stl, `nonrigid_warp` metrics)."""
    import open3d as o3d
    import trimesh
    from scipy.spatial import cKDTree

    from core.cloth_arap import ClothWarp, ImagePull
    from core.nonrigid_warp import (
        _estimate_vertex_normals_from_tris, _parse_obj_triangle_indices, compute_vertex_visibility_weights,
        compute_warped_vertex_in_mask_ratio, read_obj_vertices_and_lines, write_obj_with_new_vertices,
    )

    say: Callable[..., None] = logger.info if logger else (lambda *a: None)
    verts, v_lines, lines = read_obj_vertices_and_lines(master_uv_obj)
    faces = _parse_obj_triangle_indices(lines, len(verts))
    normals = _estimate_vertex_normals_from_tris(verts, faces)
    size = np.ptp(verts, axis=0)
    axis = int(np.argmin(size))
    cams = json.loads(Path(cameras_json).read_text(encoding="utf-8"))
    centers = np.array([np.reshape(c["transform_c2w"], (4, 4))[:3, 3] for c in cams["cameras"] if c.get("transform_c2w") is not None], float)

    rough = trimesh.load(str(rough_mesh), force="mesh", process=False)
    q0, fi = trimesh.sample.sample_surface(rough, 250000, seed=0)
    q0, qn0 = np.asarray(q0) * mm_per_unit, np.asarray(rough.face_normals)[fi]
    R0 = T_guess[:3, :3] / np.cbrt(np.linalg.det(T_guess[:3, :3]))
    toward = np.sign((R0 @ (centers.mean(0) * mm_per_unit - q0.mean(0)))[axis])
    side = normals[:, axis] * toward > 0.15
    rng = np.random.default_rng(0)
    sub = rng.choice(np.where(side)[0], min(200000, int(side.sum())), replace=False)

    def cloud(p: np.ndarray, n: np.ndarray) -> Any:
        c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))
        c.normals = o3d.utility.Vector3dVector(n)
        return c

    reg = o3d.pipelines.registration
    target = cloud(verts[sub], normals[sub])
    ref_c = 0.5 * (verts[sub].min(0) + verts[sub].max(0))
    pick = rng.choice(len(q0), 60000, replace=False)
    pull = ImagePull(cams, np.eye(4), faces, masks_dir, photos_dir)  # views re-posed per candidate below
    outcomes = []
    for turn in (0, 180):
        Z = np.eye(3)
        if turn:
            Z = -np.eye(3)
            Z[axis, axis] = 1.0
        T = np.eye(4)
        T[:3, :3] = Z @ R0
        p = q0 @ T[:3, :3].T
        T[:3, 3] = ref_c - 0.5 * (p.min(0) + p.max(0))
        for d in (40.0, 20.0, 10.0):
            T = np.array(reg.registration_icp(
                cloud(q0[pick], qn0[pick]), target, d, T,
                reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=d / 2)),
                reg.ICPConvergenceCriteria(max_iteration=60)).transformation)
        q, qn = q0 @ T[:3, :3].T + T[:3, 3], qn0 @ T[:3, :3].T
        T_ms = T.copy()
        T_ms[:3, :3] *= mm_per_unit
        C = centers @ T_ms[:3, :3].T + T_ms[:3, 3]
        vis = compute_vertex_visibility_weights(verts, normals, C, faces) > 0.2
        w = ClothWarp(verts, normals, vis, node_spacing_mm)
        w.solve(q, qn, 60.0, 6.0, 40)
        x = w.skin()
        pull.set_pose(cams, T_ms)
        _, rep = pull(x, 15.0)
        say("Flip bend %3d deg: outline median %.2f mm | matched %.2f | stretch p95 %.3f", turn, rep["outline_p50"], w.matched, w.stretch_p95())
        outcomes.append((rep["outline_p50"], turn, T_ms, w, q, qn, x))
    outcomes.sort(key=lambda o: o[0])
    _, turn, T_ms, w, q, qn, x = outcomes[0]
    margin = outcomes[1][0] / max(outcomes[0][0], 1e-6)

    pull.set_pose(cams, T_ms)
    holes = openwork_points(verts, faces, axis)
    hole_idx = cKDTree(verts).query(holes)[1] if holes is not None else None
    for gate in (15.0, 10.0, 8.0, 6.0, 5.0):
        pp, rep = pull(x, gate, None if hole_idx is None else x[hole_idx])
        w.solve(q, qn, 6.0, 5.0, 8, pp)
        x = w.skin()
    _, rep = pull(x, 5.0, None if hole_idx is None else x[hole_idx])
    say("Flip bend done: turn %d deg (runner-up %.2fx worse) | outline median %.2f mm | openwork %.2f mm (%d holes) | stretch p95 %.3f",
        turn, margin, rep["outline_p50"], rep["seam_p50"], 0 if holes is None else len(holes), w.stretch_p95())

    inv = np.linalg.inv(T_ms)
    x_ms = x @ inv[:3, :3].T + inv[:3, 3]
    write_obj_with_new_vertices(out_warped_obj, new_verts=x_ms, v_line_idx=v_lines, template_lines=lines)
    stem = Path(out_warped_obj).with_suffix("")
    vis_w = compute_vertex_visibility_weights(x_ms, _estimate_vertex_normals_from_tris(x_ms, faces), centers, faces)
    deform = np.linalg.norm(x - verts, axis=1)
    paths = {k: f"{stem}_{k}.npy" for k in ("vis_weight", "deform_mm", "in_mask")}
    np.save(paths["vis_weight"], vis_w.astype(np.float32))
    np.save(paths["deform_mm"], deform.astype(np.float32))
    imr = compute_warped_vertex_in_mask_ratio(verts_ms=x_ms, cameras_json_path=cameras_json, eroded_masks_dir=masks_dir)
    if imr is not None:
        np.save(paths["in_mask"], imr)
    return T_ms, {
        "method": "flip_bend", "warped_obj_path": str(out_warped_obj), "deform_mag_path": paths["deform_mm"],
        "vis_weight_path": paths["vis_weight"], "in_mask_path": paths["in_mask"] if imr is not None else None,
        "vertex_count": len(verts), "turn_deg": turn, "turn_margin": round(margin, 3), "stretch_p95": round(w.stretch_p95(), 4),
        "median_deform_mm": float(np.median(deform)), "max_deform_mm": float(deform.max()), **{k: round(float(v), 3) for k, v in rep.items()},
    }


def register_flipped_pose(
    ref: dict[str, Any], pose: dict[str, Any], work_dir: Path, master_uv_obj: Path, reg_m: dict[str, Any],
    run_metashape: Callable[..., Any], min_camera_iou: float = 0.8, logger: Any = None,
) -> dict[str, Any] | None:
    """Orchestrator entry. `ref` / `pose`: {"work_dir", "photos_dir", "masks_dir"}; `reg_m`: the pose's rigid
    registration. Returns the updated metrics (files in the pose's work dir are rewritten) or None = keep TPS."""
    from core.nonrigid_warp import read_obj_vertices_and_lines
    from core.silhouette_qa import audit_all_cameras_iou

    if not (ref.get("masks_dir") and pose.get("masks_dir")):
        return None
    p_work, bg = Path(pose["work_dir"]), Path(work_dir) / "background"
    bg.mkdir(parents=True, exist_ok=True)
    out = bg / "centers.json"
    if not out.is_file():
        run_metashape(["--photos", str(ref["photos_dir"]), str(pose["photos_dir"]),
                       "--masks", str(ref["masks_dir"]), str(pose["masks_dir"]),
                       "--project", str(bg / "background.psx"), "--out", str(out)])
    T_ref = np.load(str(Path(ref["work_dir"]) / "T_ms_to_stl.npy"))
    verts, _, _ = read_obj_vertices_and_lines(master_uv_obj)
    sc = scale_from_background(json.loads(out.read_text(encoding="utf-8"))["centers"], Path(ref["work_dir"]) / "cameras.json",
                               p_work / "cameras.json", T_ref, float(np.linalg.norm(np.ptp(verts, axis=0))))
    if not sc["ok"]:
        if logger:
            logger.warning("Flip bend skipped: no common scale from the background (%s) -> TPS warp.", sc["reason"])
        return None
    T_old = np.load(str(p_work / "T_ms_to_stl.npy"))
    if logger:
        logger.info("Scale from the still background: %.3f mm/unit (free ICP had %.3f) | camera residual %.2f mm | %s",
                    sc["mm_per_unit"], float(np.cbrt(np.linalg.det(T_old[:3, :3]))), sc["camera_residual_mm"], sc["cameras"])
    warped = p_work / "warped_with_uv.obj"
    eroded = p_work / "masks_eroded"
    T, warp_m = bend_onto_flipped_pose(master_uv_obj, p_work / "rough_mesh.obj", p_work / "cameras.json",
                                       Path(pose["masks_dir"]), Path(pose["photos_dir"]), T_old, sc["mm_per_unit"], warped, logger=logger)
    np.save(str(p_work / "T_ms_to_stl.npy"), T)
    np.save(str(p_work / "T_total.npy"), np.linalg.inv(T))
    x, _, _ = read_obj_vertices_and_lines(warped)
    pts = x[np.random.default_rng(13).choice(len(x), min(25000, len(x)), replace=False)]
    audit = audit_all_cameras_iou(stl_pts=pts, cameras_json_path=p_work / "cameras.json", T_ms_to_stl=np.eye(4),
                                  min_camera_iou=min_camera_iou, logger=logger)
    (p_work / "camera_iou.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return {**reg_m, "scale_ms_to_stl": sc["mm_per_unit"], "background_scale": sc, "nonrigid_warp": warp_m,
            "silhouette_audit_pre_warp": reg_m.get("silhouette_audit"), "silhouette_audit": audit}
