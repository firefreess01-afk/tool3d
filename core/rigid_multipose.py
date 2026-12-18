"""Pipeline hook for rigid-multiface: P0 report, P1a silhouette refinement, P3a exposure.

Called by ``multiface_orchestrator`` between Stage 3 (registration) and Stage 4 (texture) with the
list of ``pose_results``. Every step is behind a config flag and never raises: a failure is
logged and the pipeline continues with the tie-point registration as before.

  multiface.rigid_silhouette_refine   -> T_ms_to_stl.npy replaced by the refined pose when M1
                                         improves (original kept as T_ms_to_stl_tiepoints.npy)
  multiface.rigid_exposure_harmonize  -> per-pose corrected photo copies + ``photo_map`` for the
                                         texture manifest (needs >= 2 poses, per-pose alignment)
  multiface.rigid_axial_photo_lock    -> bodies of revolution: flips agree on the rotation about the
                                         axis by photo detail (core/axisym_photo.py), after P1a
  multiface.rigid_consistency_report  -> work/multipose_consistency.json (M1/M2/M3 after the above)
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np


def _scales_for(cameras_json: Path) -> tuple[float, float, float]:
    """Contour raster ~1200 px wide, mask distance field ~2000 px, colour sampling ~1500 px."""
    try:
        data = json.loads(Path(cameras_json).read_text(encoding="utf-8"))
        w = max(float(s.get("width", 1500)) for s in data.get("sensors", {}).values())
    except Exception:
        w = 6000.0
    return min(0.5, 1200.0 / w), min(1.0, 2000.0 / w), min(0.5, 1500.0 / w)


def run_rigid_multipose_steps(
    pose_results: list[dict[str, Any]],
    stl_path: Path,
    work_dir: Path,
    config: dict[str, Any],
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    mf = config.get("multiface", {})
    do_refine = bool(mf.get("rigid_silhouette_refine", False))
    do_expo = bool(mf.get("rigid_exposure_harmonize", False))
    do_report = bool(mf.get("rigid_consistency_report", True))
    do_soft = bool(mf.get("rigid_soft_camera_reject", False))
    info: dict[str, Any] = {}
    if not (do_refine or do_expo or do_report or do_soft) or not pose_results:
        return info
    try:
        from core.multipose_consistency import evaluate_multipose, load_stl, load_views, stl_raycaster, write_report
        from core.silhouette_refine import refine_pose_by_silhouette

        t0 = time.time()
        from core import mask_edge

        mask_edge.reset()
        if bool(mf.get("rigid_mask_edge_calibrate", True)) and (do_refine or do_report):
            info["mask_edge"] = {}
            for pr in pose_results:
                try:
                    info["mask_edge"][pr["pose_id"]] = mask_edge.calibrate_views(load_views(pr["cameras_json"]), logger=logger)
                except Exception as exc:
                    info["mask_edge"][pr["pose_id"]] = {"error": str(exc)}
        V, F = load_stl(stl_path)
        rc = stl_raycaster(V, F)
        lo, hi = V.min(axis=0), V.max(axis=0)
        centre, radius = 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo))
        excluded: dict[str, list[str]] = {}
        for pr in pose_results:
            audit = (pr.get("reg_metrics") or {}).get("silhouette_audit", {}) or {}
            excluded[pr["pose_id"]] = list(audit.get("bad_cameras", []) or [])

        if do_refine:
            info["silhouette_refine"] = {}
            for pr in pose_results:
                pid = pr["pose_id"]
                try:
                    cs, ms, _ = _scales_for(pr["cameras_json"])
                    T_path = Path(pr["T_ms_to_stl_path"])
                    T0 = np.load(str(T_path))
                    res = refine_pose_by_silhouette(
                        rc, load_views(pr["cameras_json"]), T0, centre, radius, contour_scale=cs, mask_scale=ms
                    )
                    entry = {k: res[k] for k in ("applied", "gain_px", "before", "after", "rejected_cameras")}
                    if res["applied"]:
                        backup = T_path.with_name("T_ms_to_stl_tiepoints.npy")
                        if not backup.exists():
                            np.save(str(backup), T0)
                        np.save(str(T_path), res["T"])
                        np.save(str(T_path.with_name("T_total.npy")), np.linalg.inv(res["T"]))
                        # Cameras far off the refined silhouette are drifted -> excluded from texture.
                        audit = pr["reg_metrics"].setdefault("silhouette_audit", {})
                        audit["bad_cameras"] = sorted(set(res["rejected_cameras"]))
                        audit["bad_cameras_source"] = "silhouette_edge_refine"
                        excluded[pid] = audit["bad_cameras"]
                    pr["reg_metrics"]["silhouette_refine"] = entry
                    info["silhouette_refine"][pid] = entry
                    if logger:
                        logger.info(
                            "P1a %s: edge %.2f -> %.2f px (%s), %d drifted cameras",
                            pid,
                            res["before"].get("median_px") or float("nan"),
                            res["after"].get("median_px") or float("nan"),
                            "APPLIED" if res["applied"] else "kept tie-point pose",
                            len(res["rejected_cameras"]),
                        )
                except Exception as exc:
                    info["silhouette_refine"][pid] = {"error": str(exc)}
                    if logger:
                        logger.warning("P1a silhouette refine skipped for %s: %s", pid, exc)

        if bool(mf.get("rigid_soft_camera_reject", False)):
            from core.photo_sharpness import coverage_safe_soft_cameras, score_cameras

            info["soft_cameras"] = {}
            for pr in pose_results:
                pid = pr["pose_id"]
                try:
                    data = json.loads(Path(pr["cameras_json"]).read_text(encoding="utf-8"))
                    cams = [c for c in data.get("cameras", []) if c.get("aligned") and c.get("enabled")]
                    scores = score_cameras(cams)
                    dropped, sinfo = coverage_safe_soft_cameras(
                        stl_path,
                        Path(pr["cameras_json"]),
                        np.load(str(pr["T_ms_to_stl_path"])),
                        scores,
                        ratio=float(mf.get("rigid_soft_camera_ratio", 0.5)),
                        min_sharp_views=int(mf.get("rigid_soft_camera_min_sharp_views", 2)),
                        exclude=excluded.get(pid, []),
                    )
                    if dropped:
                        audit = pr["reg_metrics"].setdefault("silhouette_audit", {})
                        audit["bad_cameras"] = sorted(set(audit.get("bad_cameras", []) or []) | set(dropped))
                        audit["soft_cameras"] = dropped
                        excluded[pid] = audit["bad_cameras"]
                    info["soft_cameras"][pid] = {"dropped": dropped, **{k: v for k, v in sinfo.items() if k != "scores_rel"}}
                    if logger:
                        logger.info(
                            "Soft-camera reject %s: %d soft (< %.2f x median sharpness), %d dropped, %d kept (only view of some surface)",
                            pid, sinfo.get("soft", 0), float(mf.get("rigid_soft_camera_ratio", 0.5)), len(dropped),
                            len(sinfo.get("kept_needed", {}) or {}),
                        )
                except Exception as exc:
                    info["soft_cameras"][pid] = {"error": str(exc)}
                    if logger:
                        logger.warning("Soft-camera reject skipped for %s: %s", pid, exc)

        if bool(mf.get("rigid_axial_photo_lock", False)) and len(pose_results) >= 2:
            from core.axisym_photo import lock_axial_rotation

            try:
                lp = []
                for pr in pose_results:
                    vs = [v for v in load_views(pr["cameras_json"]) if v.label not in set(excluded.get(pr["pose_id"], []))]
                    lp.append((pr["pose_id"], vs, np.load(str(pr["T_ms_to_stl_path"]))))
                _, _, img_s0 = _scales_for(pose_results[0]["cameras_json"])
                lock = lock_axial_rotation(rc, V, F, lp, img_scale=img_s0, logger=logger)
                for pr in pose_results:
                    pid = pr["pose_id"]
                    if lock.get("poses", {}).get(pid, {}).get("applied"):
                        T_path = Path(pr["T_ms_to_stl_path"])
                        backup = T_path.with_name("T_ms_to_stl_tiepoints.npy")
                        if not backup.exists():
                            np.save(str(backup), np.load(str(T_path)))
                        np.save(str(T_path), lock["T"][pid])
                        np.save(str(T_path.with_name("T_total.npy")), np.linalg.inv(lock["T"][pid]))
                info["axial_photo_lock"] = {k: v for k, v in lock.items() if k != "T"}
            except Exception as exc:
                info["axial_photo_lock"] = {"error": str(exc)}
                if logger:
                    logger.warning("Axial photo lock skipped: %s", exc)

        poses = [(pr["pose_id"], Path(pr["cameras_json"]), np.load(str(pr["T_ms_to_stl_path"]))) for pr in pose_results]
        report = None
        if do_report or (do_expo and len(poses) >= 2):
            cs, ms, img_s = _scales_for(pose_results[0]["cameras_json"])
            report = evaluate_multipose(
                stl_path,
                poses,
                exclude=excluded,
                contour_scale=cs,
                mask_scale=ms,
                img_scale=img_s,
                edge_views=24,
                do_m2=do_report and len(poses) >= 2,
                logger=logger,
            )
            write_report(report, Path(work_dir) / "multipose_consistency.json")
            info["consistency"] = report["summary"]

        if do_expo and len(poses) >= 2 and report is not None:
            from core.pose_exposure import harmonize_pose_photos, solve_pose_gains

            stats = {k: v["m3_colour"] for k, v in report["pairs"].items() if "m3_colour" in v}
            sol = solve_pose_gains([p[0] for p in poses], stats)
            info["exposure"] = {k: sol.get(k) for k in ("applied", "gains", "wb_rgb", "pairs_used", "reason")}
            if sol.get("applied"):
                for pr in pose_results:
                    pid = pr["pose_id"]
                    data = json.loads(Path(pr["cameras_json"]).read_text(encoding="utf-8"))
                    out_dir = Path(pr["work_dir"]) / "photos_harmonized"
                    hj = Path(pr["work_dir"]) / "cameras_harmonized.json"
                    r = harmonize_pose_photos(pr["cameras_json"], sol["gains"][pid], sol["wb_rgb"][pid], out_dir, hj)
                    new = json.loads(hj.read_text(encoding="utf-8"))
                    pr["photo_map"] = {
                        str(Path(a["photo_path"]).resolve()).lower(): b["photo_path"]
                        for a, b in zip(data["cameras"], new["cameras"])
                        if a.get("photo_path") and b.get("photo_path")
                    }
                    if logger:
                        logger.info("P3a %s: gain %.3f wb %s (%d photos)", pid, r["gain"], [round(x, 3) for x in r["wb_rgb"]], r["photos"])
        info["elapsed_sec"] = round(time.time() - t0, 1)
    except Exception as exc:
        info["error"] = str(exc)
        if logger:
            logger.warning("rigid multipose steps failed (pipeline continues): %s", exc)
    return info
