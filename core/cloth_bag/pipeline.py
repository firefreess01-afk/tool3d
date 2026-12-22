"""Run the whole cloth-bag merge: photos + masks of 2 poses -> master OBJ (mm), web GLB, view OBJ, report.json."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from core.cloth_bag import base, body, match, merge, qa
from core.engine_shared import export_web_pbr_glb_universal
from core.obj_view_export import export_viewer_obj_from_glb, patch_glb_double_sided
from core.orchestrator import MS_SCRIPTS_DIR, _run_metashape_script
from core.state import PipelineState, setup_logger, utc_now_iso
from core.system_info import resolve_photogrammetry_engine

SIZE_REFS = ("flat_width", "longest")


def run_cloth_bag_pipeline(
    poses_spec: list[dict[str, Any]],
    out_dir: Path,
    config: dict[str, Any],
    work_dir: Path | None = None,
    out_name: str | None = None,
    target_size_mm: float = 340.0,
    resume: bool = False,
) -> dict[str, Any]:
    """Pose 1 = bag standing with its mouth open, pose 2 = flipped so the base is visible."""
    if len(poses_spec) != 2:
        raise ValueError(f"Ghép túi vải cần đúng 2 tư thế (đang có {len(poses_spec)}).")
    missing = [p["pose_id"] for p in poses_spec if not p.get("masks_dir")]
    if missing:
        raise ValueError(f"Ghép túi vải cần mask cho cả 2 tư thế (thiếu: {', '.join(missing)}).")
    ms_cfg, mf_cfg = config.get("metashape", {}), config.get("multiface", {})
    size_ref = str(mf_cfg.get("cloth_bag_size_ref", "flat_width"))
    if size_ref not in SIZE_REFS:
        raise ValueError(f"multiface.cloth_bag_size_ref phải là một trong {SIZE_REFS}")
    engine, exe = resolve_photogrammetry_engine(config)
    if engine != "metashape":
        raise ValueError("Ghép túi vải chỉ chạy với Agisoft Metashape.")

    out_dir = Path(out_dir).resolve()
    root = Path(work_dir).resolve() if work_dir else out_dir / "work"
    work = root / "cloth_bag"
    work.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(root)
    stem = Path(out_name).stem if out_name else out_dir.name.replace("output_", "").removesuffix("_textured") + "_textured"
    obj, glb, sheet = out_dir / f"{stem}.obj", out_dir / f"{stem}.glb", out_dir / "qa_so_sanh_anh_goc.png"
    state = PipelineState.load_or_create(work_dir=root, stl_path=work / "body.npz", photos_dir=poses_spec[0]["photos_dir"],
                                         out_dir=out_dir, masks_dir=poses_spec[0]["masks_dir"], resume=resume)
    t_all, timings, redo = time.perf_counter(), {}, False
    logger.info("stl-tex-harness GHÉP TÚI VẢI 2 PHOM | %s = %.0f mm | resume=%s", size_ref, target_size_mm, resume)

    def stage(name, outputs, fn):
        """Skip a finished stage on resume; once one stage runs, all later ones run too."""
        nonlocal redo
        if resume and not redo and state.is_stage_done(name) and all(Path(p).exists() for p in outputs):
            logger.info("[RESUME] Bỏ qua %s", name)
            return state.get_stage_metrics(name)
        redo = True
        t0 = time.perf_counter()
        logger.info("=== %s", name)
        state.mark_stage_started(name)
        m = fn() or {}
        state.mark_stage_done(name, m)
        timings[name] = round(time.perf_counter() - t0, 1)
        return m

    def metashape(step, project, *extra):
        metrics = work / f"ms_{step}.json"
        args = ["--step", step, "--project", str(project), "--work", str(work), "--metrics-out", str(metrics), *extra]
        _run_metashape_script(metashape_exe=exe, script_path=MS_SCRIPTS_DIR / "ms_cloth_bag.py", script_args=args,
                              timeout_seconds=int(ms_cfg.get("timeout_seconds", 7200)), logger=logger)
        return json.loads(metrics.read_text(encoding="utf-8"))

    sources = ["--photos", *(str(p["photos_dir"]) for p in poses_spec), "--masks", *(str(p["masks_dir"]) for p in poses_spec)]
    project = work / "project.psx"

    def log(msg):
        logger.info("[cloth-bag] %s", msg)

    def foot():
        body.cut_foot(work, log)
        m = {"match": match.pose_similarity(work, log), "flow": match.wall_flow(work, log)}
        match.cloth_strips(work, log)
        m["seam"] = match.seam_on_pose2(work, log)
        m["base"] = base.lay_base(work, log)
        return m

    def web():
        info = export_web_pbr_glb_universal(obj, glb, config, target_faces=int(ms_cfg.get("web_glb_target_faces", 200000)),
                                            tex_size=int(ms_cfg.get("web_glb_texture_size", 4096)),
                                            bake_ao=bool(ms_cfg.get("web_glb_bake_ao", True)), logger=logger)
        patch_glb_double_sided(glb)
        return {"web_glb_info": info, "view_obj_info": export_viewer_obj_from_glb(glb, logger=logger)}

    m: dict[str, Any] = {}
    m["align"] = stage("stage1_align_and_mesh", [project, work / "cams.json", work / "pc_pose_2.ply"],
                       lambda: metashape("build", project, *sources, "--depth-downscale", str(mf_cfg.get("photo_only_depth_downscale", 2))))
    stage("stage1_cross_pose_match", [work / "cross.json"], lambda: metashape("cross", work / "cross" / "cross.psx", *sources))
    stage("stage2_body", [work / "outer.npz", work / "bag.json"], lambda: body.build_outer(work, log))
    m |= stage("stage2_base_seam", [work / "base.npz", work / "seam_match.npz"], foot)
    size = {"size_mm": float(target_size_mm), "size_ref": size_ref}
    if any(state.get_stage_metrics("stage2_shell").get(k) != v for k, v in size.items()):
        (work / "shell.npz").unlink(missing_ok=True)  # resumed with another size: scale again from here
    m["shell"] = stage("stage2_shell", [work / "shell.npz"], lambda: base.build_shell(work, target_size_mm, size_ref, log) | size)
    stage("stage3_texture", [work / "tex_body.obj", work / "tex_inner.obj", work / "tex_base.obj"],
          lambda: metashape("texture", project, "--texture-size", str(ms_cfg.get("texture_size", 8192))))
    m["merge"] = stage("stage4_merge", [obj], lambda: merge.merge_parts(work, obj, log))
    tex = stage("stage5_web_glb", [glb], web) if bool(ms_cfg.get("export_glb", True)) else {}
    m["silhouette"] = stage("stage6_check", [sheet], lambda: qa.check_against_photos(work, obj, poses_spec[0]["masks_dir"], sheet))

    g, sil = m["merge"], m["silhouette"]
    lo, hi = np.array(g["bbox_min"]), np.array(g["bbox_max"])
    err = float(max(np.abs(np.array(sil["reopened_bbox_min"]) - lo).max(), np.abs(np.array(sil["reopened_bbox_max"]) - hi).max()))
    if sil["reopened_faces"] != g["faces"] or err > 0.01:
        raise RuntimeError(f"OBJ ghi ra không khớp lưới đã ghép (lệch {err:.3f} mm, {sil['reopened_faces']}/{g['faces']} mặt).")
    warnings = qa.quality_warnings(m)
    view = tex.get("view_obj_info") or {}
    report = {
        "completed_at": utc_now_iso(), "status": "SUCCESS", "photogrammetry_engine": engine, "artifact_type": "photo-only-soft",
        "merge_method": "cloth-bag", "total_elapsed_sec": round(time.perf_counter() - t_all, 1), "stage_timings_sec": timings,
        "inputs": {"stl_path": None, "target_size_mm": target_size_mm, "size_ref": size_ref,
                   "poses": [{"pose_id": p["pose_id"], "photos_dir": str(p["photos_dir"]), "masks_dir": str(p["masks_dir"])} for p in poses_spec]},
        "outputs": {"final_obj": str(obj), "final_glb": str(glb) if glb.exists() else None, "final_view_obj": view.get("view_obj_path"),
                    "mtl_files": [g["mtl"]], "texture_files": g["textures"], "qa_sheet": str(sheet), "agisoft_project": str(project)},
        "quality_warnings": warnings,
        "stage1_stl_reference": {"face_count": g["faces"], "vertex_count": g["vertices"], "orig_bbox_size": (hi - lo).round(2).tolist(),
                                 "orig_bbox_min": lo.tolist(), "orig_bbox_max": hi.tolist()},
        "stage2_stl_free_merge": {"method": "cloth-bag", "master_model_faces": g["faces"],
                                  **{k: m[k] for k in ("match", "flow", "seam", "base", "shell", "merge")}},
        "poses_alignment_and_registration": [
            {"pose_id": p["pose_id"],
             "align": {"aligned_cameras": a["aligned"], "total_photos": a["photos"], "aligned_ratio": round(a["aligned"] / max(a["photos"], 1), 4)},
             "registration": {"silhouette_audit": sil} if n == 0 else {}}
            for n, (p, a) in enumerate(zip(poses_spec, m["align"].values()))],
        "stage4_texture_projection": {"artifact_type": "photo-only-soft", "out_obj_path": str(obj), "texture_files": g["textures"], **tex},
        "stage5_verification": {"bbox_error_mm": round(err, 5), "mtl_files": [g["mtl"]], "texture_files": g["textures"],
                                "verification": {"bbox_error_mm": round(err, 5), "passed": True}},
    }
    path = out_dir / "report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    state.mark_pipeline_done(path)
    logger.info("Dáng so với ảnh gốc: IoU giữa %.3f, thấp nhất %.3f | kích thước %s mm", sil["median_iou"], sil["min_iou"], g["size_mm"])
    for w in warnings:
        logger.warning("[CẦN XEM] %s", w)
    logger.info("GHÉP TÚI VẢI XONG sau %.0f s: %s", report["total_elapsed_sec"], obj)
    return report
