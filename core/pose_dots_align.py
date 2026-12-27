"""Alignment of dark / plain rigid objects shot on a dotted turntable (6700-kl859).

A dark, nearly round wooden handle looks alike from many sides, so matching the photos on the object
puts most cameras in the wrong place (knife: 122 of 195). The dots on the table are the reliable
thing in every photo:
  1. Metashape aligns each flip alone on object + dots; the flip that works best gives the dot layout;
  2. every photo of every flip is placed by the dots it shows (`core/dot_resection.py`);
  3. the object moves between flips, and creeps within one when it stands badly: its outline tells
     where it was in every photo (`core/object_motion.py`), which gives one camera set around it;
  4. Metashape builds one mesh from all photos with these cameras (`ms_known_cameras.py`). Dark steel and
     charred wood give it little to hold on to, so the hull of all outlines is kept instead when it
     matches the photos clearly better (knife: 0.98 against 0.89).
Thin parts that the masks miss are given back first (`core/mask_thin_parts.py`).
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from core.align_masks import _masks_by_photo, build_dot_match_masks
from core.dot_resection import LENS, camera_to_world, load_centres, solve_cameras
from core.mask_thin_parts import restore_thin_parts
from core.object_motion import Outline, fit_photos, hull_mesh, load_outline, main_axes, match_flip, repair_photos
from core.raycast_camera import MeshRaycaster

MAX_OUTLINE_PX = 4.0  # a photo whose outline misses the object by more stays out


def _focal_group(photo: Path) -> int:
    try:
        return int(round(float(Image.open(photo).getexif().get_ifd(0x8769)[0x920A])))
    except Exception:
        return 0


def _trusted_start(cameras_json: Path, tie_ply: Path) -> tuple[dict[str, tuple], np.ndarray]:
    """Cameras of one flip that agree with each other's masks, as dot_resection wants them, + tie points."""
    import open3d as o3d

    from core.camera_consensus import consensus_camera_filter

    pts = np.asarray(o3d.io.read_point_cloud(str(tie_ply)).points)
    r = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
    good = set(consensus_camera_filter(cameras_json, pts[r < 4 * np.median(r)])["good"])
    data = json.loads(Path(cameras_json).read_text(encoding="utf-8"))
    out = {}
    for c in data["cameras"]:
        if c["label"] in good and c.get("transform_c2w"):
            s = data["sensors"][str(c["sensor_key"])]
            M = np.asarray(c["transform_c2w"], float).reshape(4, 4)
            R = M[:3, :3].T
            out[c["label"]] = (Rotation.from_matrix(R).as_rotvec(), -R @ M[:3, 3],
                               np.array([float(s.get(k) or 0.0) for k in LENS]), (s["width"], s["height"]))
    return out, pts


def _raycaster(v: np.ndarray, f: np.ndarray) -> MeshRaycaster:
    rc = MeshRaycaster()
    rc.add_mesh(v, f)
    return rc


def _moved(v: Outline, T: np.ndarray) -> Outline:
    return Outline(v.label, T @ v.M, v.sensor, v.sd, v.x0, v.y0, v.k, v.slack)


def silhouette_iou(v: np.ndarray, f: np.ndarray, cams: dict[str, np.ndarray], lens: dict[str, dict[str, Any]],
                   masks: dict[str, Path], count: int = 40, scale: float = 0.2) -> float:
    """Median overlap of the mesh outline with the masks."""
    rc, out = _raycaster(v, f), []
    for n in sorted(cams)[:: max(1, len(cams) // count)]:
        M = cams[n]
        hit = rc.render_camera(M[:3, :3], M[:3, 3], lens[n], scale)["geometry_ids"] >= 0
        m = np.asarray(Image.open(masks[n]).convert("L").resize(hit.shape[::-1])) > 127
        out.append((hit & m).sum() / max(1, (hit | m).sum()))
    return float(np.median(out))


def _own_hull(views: list[Outline], box: np.ndarray, axes: np.ndarray, size: float, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Hull of one flip: coarse over the whole table, then fine around the object."""
    tol = max(1, len(views) // 60)
    v, _ = hull_mesh(views[:: max(1, len(views) // 45)], box, axes, size / 250, tol)
    A = main_axes(v)
    q = v @ A.T
    pad = 0.05 * np.ptp(q[:, 0])  # thin ends are lost on the coarse grid
    return hull_mesh(views, np.array([q.min(0) - pad, q.max(0) + pad]), A, step, tol)


def object_cameras(cams: dict[str, np.ndarray], lens: dict[str, dict[str, Any]], masks: dict[str, Path], pose_of: dict[str, str],
                   X: np.ndarray, size_mm: float, logger: Any = None
                   ) -> tuple[dict[str, np.ndarray], tuple[np.ndarray, np.ndarray], dict[str, Any]]:
    """Cameras (4x4 to world, table units) -> cameras around one still object, in about mm, and its hull."""
    names = sorted(cams)
    with ThreadPoolExecutor(6) as ex:
        views = dict(zip(names, ex.map(lambda n: load_outline(n, cams[n], lens[n], masks[n]), names)))
    c = X.mean(0)
    n = np.linalg.svd(X - c)[2][2]
    n = n * (np.sign(n @ (np.mean([M[:3, 3] for M in cams.values()], axis=0) - c)) or 1.0)
    a = np.linalg.svd(X - c)[2][0]
    tab = np.stack([a, np.cross(n, a), n])
    reach = float(np.abs((X - c) @ tab.T)[:, :2].max())
    box = np.array([[-reach, -reach, -0.05 * reach], [reach, reach, 0.6 * reach]]) + tab @ c
    by_pose: dict[str, list[Outline]] = {}
    for m in names:
        by_pose.setdefault(pose_of[m], []).append(views[m])

    # The flip whose photos agree best with their own hull is the still one
    hulls, own = {}, {}
    for p, vs in by_pose.items():
        v, f = _own_hull(vs, box, tab, 2 * reach, 2 * reach / 500)
        e = fit_photos(_raycaster(v, f), vs[:: max(1, len(vs) // 30)], [np.eye(4)] * len(vs[:: max(1, len(vs) // 30)]),
                       v.mean(0), 1.0, iters=1)[1]
        hulls[p], own[p] = (v, f), float(np.median(e))
    base = min(own, key=own.get)
    if logger:
        logger.info("Outline error of each flip against its own hull: %s -> model from %s",
                    ", ".join(f"{p} {e:.1f} px" for p, e in own.items()), base)
    v0 = hulls[base][0]
    U = size_mm / float(np.ptp(v0 @ main_axes(v0)[0]))
    for v in views.values():
        v.M = v.M.copy()
        v.M[:3, 3] *= U
    step = size_mm / 800
    A = main_axes(v0)
    q = v0 * U @ A.T
    pad = 0.05 * size_mm
    box = np.array([q.min(0) - pad, q.max(0) + pad])
    for v in by_pose[base]:
        v.slack = 0.7
    model = hull_mesh(by_pose[base], box, A, step, 2)
    centre, radius = model[0].mean(0), size_mm / 4
    moves: dict[str, np.ndarray] = {v.label: np.eye(4) for v in by_pose[base]}
    err: dict[str, float] = {}
    others = [p for p in by_pose if p != base]
    for p in others:
        vs, rc = by_pose[p], _raycaster(*model)
        probe = vs[:: max(1, len(vs) // 14)]
        best = None
        for _, T in match_flip(model[0], hulls[p][0] * U)[:4]:
            X0, e = fit_photos(rc, probe, [T] * len(probe), centre, radius, stay_mm=0.02 * size_mm, iters=8)
            if best is None or np.median(e) < best[0]:
                best = (float(np.median(e)), X0[int(np.argmin(e))])
        for v in vs:
            moves[v.label] = best[1]

    def all_views() -> list[Outline]:
        for p in others:
            for v in by_pose[p]:
                v.slack = 1.0 + 0.7 * min(err[v.label], MAX_OUTLINE_PX)
        return by_pose[base] + [_moved(v, moves[v.label]) for p in others for v in by_pose[p] if err[v.label] <= MAX_OUTLINE_PX]

    # One flip never sees everything: refit the others on the hull of all photos. The still flip is the
    # reference and has to keep matching.
    tol = max(2, len(names) // 70)
    for k in range(2 if others else 0):
        rc = _raycaster(*model)
        for p in others:
            vs = by_pose[p]
            T_all, e = fit_photos(rc, vs, [moves[v.label] for v in vs], centre, radius, stay_mm=0.01 * size_mm,
                                  iters=10, logger=logger)
            T_all, _, use = repair_photos(rc, vs, T_all, centre, radius, stay_mm=0.01 * size_mm, logger=logger)
            e = fit_photos(rc, vs, T_all, centre, radius, iters=1)[1]  # one step from here: the error itself
            moves.update({v.label: t for v, t in zip(vs, T_all)})
            err.update({v.label: float(x) if u else np.inf for v, x, u in zip(vs, e, use)})
        model = hull_mesh(all_views(), box, A, step if k == 0 else size_mm / 1400, tol)
    if not others:
        model = hull_mesh(by_pose[base], box, A, size_mm / 1400, 2)
    ref = fit_photos(_raycaster(*model), by_pose[base][::3], [np.eye(4)] * len(by_pose[base][::3]), centre, radius, iters=1)[1]
    out = {m: moves[m] @ views[m].M for m in names if err.get(m, 0.0) <= MAX_OUTLINE_PX}
    creep = {}
    for p in others:
        d = np.array([moves[v.label][:3, :3] @ centre + moves[v.label][:3, 3] for v in by_pose[p] if v.label in out])
        creep[p] = round(float(np.percentile(np.linalg.norm(d - np.median(d, axis=0), axis=1), 90)), 2)
    info = {"model_flip": base, "own_outline_px": {p: round(e, 2) for p, e in own.items()},
            "fitted_outline_px": round(float(np.median(list(err.values()))), 2) if err else None,
            "still_flip_outline_px": round(float(np.median(ref)), 2), "object_creep_mm_p90": creep, "left_out": [m for m in names if m not in out]}
    return out, model, info


def align_poses_with_dots(
    poses_spec: list[dict[str, Any]], work_dir: Path, metashape_exe: Path, config: dict[str, Any],
    mf_cfg: dict[str, Any], target_size_mm: float, depth_downscale: int, face_count: str, timeout: int,
    state: Any, resume: bool, logger: Any,
) -> dict[str, Any] | None:
    """Same result shape as `_try_joint_alignment`; None = not usable, the caller goes on as before."""
    from core.stl_free_orchestrator import MS_SCRIPTS_DIR, _photo_stems_by_pose, _run_metashape_script
    from core.stl_free_rigid import single_pose_spec

    ms_cfg = config.get("metashape", {})
    members = _photo_stems_by_pose(poses_spec)
    specs = {p["pose_id"]: single_pose_spec(p) for p in poses_spec}
    if len(members) != sum(len(s["members"]) for s in specs.values()):
        logger.warning("Alignment by turntable dots skipped: two poses share photo names.")
        return None
    root = Path(work_dir) / "pose_dots"
    stage = "stage1_pose_dots"
    psx, cams_json, mesh = root / "project.psx", root / "cameras.json", root / "mesh.obj"
    hull_ply = root / "outline_mesh.ply"
    t0 = time.perf_counter()

    def result(info: dict[str, Any]) -> dict[str, Any]:
        detail = ", ".join(f"{k} {v['placed']}/{v['photos']}" for k, v in info["poses"].items())
        return {"spec": {"members": members, "masks_dirs": [root / p["pose_id"] / "masks" for p in poses_spec]},
                "work_dir": root, "project_psx": psx, "cameras_json": cams_json,
                "mesh_obj": hull_ply if info["mesh_from"] == "outlines" else mesh, "outline_mesh": info["mesh_from"] == "outlines",
                "align_metrics": info, "detail": f"turntable dots: {detail}"}

    if resume and state.is_stage_done(stage) and psx.exists() and cams_json.exists() and mesh.exists():
        logger.info("[RESUME] Skipping %s", stage)
        return result(state.get_stage_metrics(stage))
    state.mark_stage_started(stage)
    min_ratio = float(mf_cfg.get("photo_only_rigid_min_pose_ratio", 0.5))
    try:
        info: dict[str, Any] = {"poses": {}, "thin_parts": {}}
        poses_spec = [dict(p) for p in poses_spec]
        for p in poses_spec:
            p["masks_dir"], added = restore_thin_parts(p["photos_dir"], p["masks_dir"], root / p["pose_id"] / "masks", logger=logger)
            info["thin_parts"][p["pose_id"]] = len(added)
        specs = {p["pose_id"]: single_pose_spec(p) for p in poses_spec}
        photos = {ph.stem: ph for s in specs.values() for ph in Path(s["photos_dir"]).iterdir() if ph.stem in members}
        masks = {k: m for s in specs.values() for k, m in _masks_by_photo(s["masks_dir"]).items() if k in members}
        photos = {k: v for k, v in photos.items() if k in masks}
        starts, match_dirs = [], {}
        for pid, spec in specs.items():
            w = root / pid
            w.mkdir(parents=True, exist_ok=True)
            match_dirs[pid] = build_dot_match_masks(spec, w / "masks_match", logger=logger)
            if match_dirs[pid] is None:
                raise RuntimeError(f"{pid}: no turntable dots")
            try:
                _run_metashape_script(
                    metashape_exe=metashape_exe, script_path=MS_SCRIPTS_DIR / "ms_align_and_rough.py",
                    script_args=[
                        "--photos", str(spec["photos_dir"]), "--project", str(w / "project.psx"),
                        "--tie-points-out", str(w / "tie_points.ply"), "--cameras-out", str(w / "cameras.json"),
                        "--metrics-out", str(w / "metrics.json"), "--min-quality", "0",
                        "--match-downscale", str(ms_cfg.get("match_downscale", 0)),
                        "--keypoint-limit", str(ms_cfg.get("keypoint_limit", 60000)),
                        "--tiepoint-limit", str(ms_cfg.get("tiepoint_limit", 4000)),
                        "--reproj-filter", str(ms_cfg.get("gradual_selection_reproj_px", 0.6)),
                        "--adaptive-fitting", "on", "--match-masks", str(match_dirs[pid]),
                        "--masks", str(spec["masks_dir"]), "--filter-mask-strict",
                    ],
                    timeout_seconds=timeout, logger=logger,
                )
                start, tie = _trusted_start(w / "cameras.json", w / "tie_points.ply")
            except Exception as exc:
                logger.warning("%s cannot be aligned on its own (%s)", pid, exc)
                continue
            logger.info("%s alone: %d of %d cameras agree", pid, len(start), len(spec["members"]))
            if len(start) >= 12:
                starts.append((start, tie, pid))
        if not starts:
            raise RuntimeError("no flip aligns well enough to learn the dot layout")

        probe = dict(list(sorted(photos.items()))[:: max(1, len(photos) // 8)])
        counts = {d: float(np.median([len(u) for u in load_centres(probe, masks, d)[0].values()])) for d in (True, False)}
        uv, wh = load_centres(photos, masks, counts[True] >= counts[False])
        group = {n: _focal_group(p) for n, p in photos.items()}
        sol = None
        for start, tie, pid in sorted(starts, key=lambda q: -len(q[0])):
            got = solve_cameras(uv, wh, group, {n: v for n, v in start.items() if n in uv}, tie, logger=logger)
            logger.info("Dot layout learnt from %s: %d of %d photos placed", pid, len(got["cams"]) if got else 0, len(uv))
            if got and (sol is None or len(got["cams"]) > len(sol["cams"])):
                sol = got
            if sol and len(sol["cams"]) >= 0.8 * len(uv):
                break
        if sol is None:
            raise RuntimeError("the dots do not give a table layout")
        placed = {n: camera_to_world(q) for n, q in sol["cams"].items()}
        lens = {n: {**dict(zip(LENS, map(float, sol["lens"][group[n]]))), "width": wh[n][0], "height": wh[n][1]} for n in placed}
        cams, hull, info["motion"] = object_cameras(placed, lens, masks, members, sol["X"], target_size_mm, logger)
        for pid, spec in specs.items():
            k = sum(members[n] == pid for n in cams)
            info["poses"][pid] = {"placed": k, "photos": len(spec["members"])}
            if k < min_ratio * len(spec["members"]):
                raise RuntimeError(f"{pid}: only {k}/{len(spec['members'])} photos placed")
        logger.info("Cameras by dots + outline: %s", json.dumps(info))

        base = info["motion"]["model_flip"]  # its dots stand still with the object and help the matching
        on = sorted(cams)
        (root / "known_cameras.json").write_text(json.dumps({
            "photos": [str(photos[n]) for n in on], "masks_dirs": [str(s["masks_dir"]) for s in specs.values()],
            "match_masks": {n: str(match_dirs[base] / f"{n}_mask.png") for n in on if members[n] == base},
            "lenses": {str(g): dict(zip(LENS, map(float, v))) for g, v in sol["lens"].items()},
            "cameras": {n: {"lens": str(group[n]), "c2w": cams[n].ravel().tolist()} for n in on},
        }), encoding="utf-8")
        _run_metashape_script(
            metashape_exe=metashape_exe, script_path=MS_SCRIPTS_DIR / "ms_known_cameras.py",
            script_args=[
                "--cameras-in", str(root / "known_cameras.json"), "--project", str(psx), "--cameras-out", str(cams_json),
                "--tie-points-out", str(root / "tie_points.ply"), "--mesh-out", str(mesh),
                "--metrics-out", str(root / "metrics.json"), "--depth-downscale", str(depth_downscale),
                "--face-count", face_count,
                "--volumetric-masks", "on" if bool(mf_cfg.get("photo_only_rigid_volumetric_masks", True)) else "off",
            ],
            timeout_seconds=timeout, logger=logger,
        )
        info["mesh"] = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
        import open3d as o3d

        hm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(hull[0]), o3d.utility.Vector3iVector(hull[1]))
        hm = hm.filter_smooth_taubin(number_of_iterations=8)  # facets where single outlines touch the surface
        hull = (np.asarray(hm.vertices), np.asarray(hm.triangles))
        o3d.io.write_triangle_mesh(str(hull_ply), hm)
        ms = o3d.io.read_triangle_mesh(str(mesh))
        info["iou_metashape"] = round(silhouette_iou(np.asarray(ms.vertices), np.asarray(ms.triangles), cams, lens, masks), 4)
        info["iou_outlines"] = round(silhouette_iou(*hull, cams, lens, masks), 4)
        # hollows never show in an outline: keep the measured surface unless it is clearly wrong
        info["mesh_from"] = "outlines" if info["iou_outlines"] > max(0.95, info["iou_metashape"] + 0.03) else "metashape"
        logger.info("Mesh against the photos: Metashape %.3f, outlines %.3f -> %s",
                    info["iou_metashape"], info["iou_outlines"], info["mesh_from"])
    except Exception as exc:
        logger.warning("Alignment by turntable dots failed (%s) -> joint alignment.", exc)
        return None
    state.mark_stage_done(stage, info)
    logger.info("Alignment by turntable dots ACCEPTED (%.0fs)", time.perf_counter() - t0)
    return result(info)
