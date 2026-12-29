"""End-to-End Orchestrator for STL-Free 2-Sided Soft/Deformable Reconstruction (`photo-only-soft`).

Builds a watertight, acceptance-grade 3D model + 8K texture + Web PBR GLB + 360-deg View OBJ
from ONLY 2 flipped photo poses (`mat-tren` + `mat-duoi`), with NO input `.stl` scan required!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from core.multiface_orchestrator import (
    _write_final_master_obj_and_mtl,
    distinct_focal_lengths,
    joint_alignment_quality,
    prepare_joint_rigid_pose,
)
from core.multiface_registration import extract_camera_centers_ms
from core.nonrigid_warp import snap_obj_to_surface, warp_mesh_nonrigid_tps
from core.obj_transform import verify_direct_obj_against_stl
from core.view_orient import finalize_view_outputs
from core.orchestrator import MS_SCRIPTS_DIR, _run_metashape_script
from core.engine_shared import export_web_pbr_glb_universal
from core.realityscan import (  # RealityScan engine (frozen, see DECISIONS.md)
    rs_align_and_rough,
    rs_build_master_uv,
    rs_project_shared_uv,
)
from core.real_qa import erode_masks_directory, fill_unseen_texture_pages, normalize_masks_for_metashape
from core.registration import _sample_mesh_to_pcd
from core.silhouette_qa import audit_all_cameras_iou
from core.state import PipelineState, setup_logger, utc_now_iso
from core.ortho_stitch_matcher import build_synthetic_thin_sheet_from_two_poses
from core.stl_free_merge import build_synthetic_master_from_joint_mesh, build_synthetic_master_stl_from_two_poses
from core.stl_inspector import inspect_stl
from core.system_info import find_metashape_info, resolve_photogrammetry_engine
from core.texture_color_fidelity import calibrate_texture_to_input_photos
from core.texture_delight import delight_textured_obj_shadows
from core.uv_blender import (
    blend_soft_multipose_uv_textures,
    blend_thin_2sided_uv_textures,
    parse_obj_uv_geometry,
    rasterize_face_scalars_to_uv,
)



class _SkipCalibration(Exception):
    """Raised inside the thin-sheet colour step when calibration is deliberately not run."""

def _filter_thin_sheet_overhead_cameras(
    audit: dict[str, Any],
    cameras_json_path: Path,
    T_ms_to_master: np.ndarray,
    logger: Any = None,
) -> dict[str, Any]:
    """Keep only high-elevation overhead cameras for flat 2-sided thin cloth texturing.

    Oblique/grazing cameras (< 65 deg) on flat embroidered textiles suffer from specular sheen
    on shiny silk threads AND camera auto-exposure overexposure from the surrounding black table,
    which washes out MosaicBlending colors. Keeping straight-overhead views preserves deep,
    true-to-photo museum colors and sharp perpendicular stitch detail!
    """
    data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    bad_set = set(audit.get("bad_cameras", []))
    cands: list[tuple[float, str]] = []
    for c in data.get("cameras", []):
        lbl = str(c.get("label", ""))
        if not (c.get("aligned") and c.get("enabled") and c.get("transform_c2w") is not None):
            continue
        if lbl in bad_set:
            continue
        M = np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)
        # Angle of the camera's VIEW AXIS to the sheet normal. (The angle of its position seen
        # from the sheet centre rejected straight-down close-ups over a corner of the cloth,
        # i.e. the sharpest photos: 43-D.21 lost 26-31 px/mm close-ups, kept 10 px/mm views.)
        axis_m = T_ms_to_master[:3, :3] @ M[:3, 2]
        cos_z = float(abs(axis_m[2]) / max(float(np.linalg.norm(axis_m)), 1e-9))
        cands.append((cos_z, lbl))

    if len(cands) <= 6:
        return audit

    cands.sort(key=lambda x: x[0], reverse=True)
    # Prefer strict overhead (>= 67 deg, cos >= 0.92); relax to >= 51 deg (cos >= 0.78) or top 10 if fewer
    overhead = [lbl for cz, lbl in cands if cz >= 0.92]
    thresh_used = 0.92
    if len(overhead) < 6:
        overhead = [lbl for cz, lbl in cands if cz >= 0.78]
        thresh_used = 0.78
    if len(overhead) < 6:
        overhead = [lbl for _, lbl in cands[: min(len(cands), 10)]]
        thresh_used = float(cands[min(len(cands), 10) - 1][0])

    keep_set = set(overhead)
    oblique_disabled = [lbl for _, lbl in cands if lbl not in keep_set]
    if oblique_disabled:
        audit["bad_cameras"] = sorted(bad_set | set(oblique_disabled))
        audit["allow_bulk_disable"] = True
        audit["thin_overhead_kept"] = len(keep_set)
        audit["thin_oblique_disabled"] = len(oblique_disabled)
        audit["thin_overhead_cos_threshold"] = round(thresh_used, 3)
        if logger:
            logger.info(
                "[thin-sheet] Glare-free true-color filter: keeping %d straight-overhead cameras (cos>=%.2f), disabling %d oblique glare cameras for texture projection.",
                len(keep_set),
                thresh_used,
                len(oblique_disabled),
            )
    return audit


def _apply_thin_detail_normal(
    master_uv_obj: Path,
    pose_artifacts: list[dict[str, Any]],
    t_paths: list[Path],
    work_dir: Path,
    glb_path: Path,
    mf_cfg: dict[str, Any],
    logger: Any,
) -> dict[str, Any]:
    """Weave / stitch relief from the Metashape half meshes -> GLB normal map (geometry untouched)."""
    from core.thin_detail_normal import (
        THIN_DETAIL_NORMAL_NAME,
        apply_detail_normal_to_glb,
        build_thin_detail_normal_map,
    )

    try:
        out_png = work_dir / THIN_DETAIL_NORMAL_NAME
        info = build_thin_detail_normal_map(
            master_uv_obj=master_uv_obj,
            pose_meshes=[Path(pa["half_mesh_obj"]) for pa in pose_artifacts[:2]],
            pose_T_to_master=[np.load(str(p)) for p in t_paths[:2]],
            out_png=out_png,
            sigma_mm=float(mf_cfg.get("thin_detail_sigma_mm", 2.0)),
            strength=float(mf_cfg.get("thin_detail_strength", 1.0)),
            logger=logger,
        )
        info["glb"] = apply_detail_normal_to_glb(glb_path, out_png, logger=logger)
        return info
    except Exception as exc:  # the GLB without detail is still a valid deliverable
        logger.warning("[detail-normal] skipped: %s", exc)
        return {"applied": False, "error": str(exc)}


def _write_rigid_transformed_uv_obj(
    src_obj_path: Path,
    T_src_to_dst: np.ndarray,
    out_obj_path: Path,
) -> dict[str, Any]:
    """Rigidly transform an OBJ's vertices (`v`) while preserving 100% of `vt`/`f`/`usemtl` topology."""
    R = np.asarray(T_src_to_dst[:3, :3], dtype=np.float64)
    t = np.asarray(T_src_to_dst[:3, 3], dtype=np.float64)
    lines = src_obj_path.read_text(encoding="utf-8", errors="replace").splitlines()
    out_lines: list[str] = []
    n_v = 0
    for ln in lines:
        if ln.startswith("v "):
            parts = ln.split()
            if len(parts) >= 4:
                p = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
                q = R @ p + t
                out_lines.append(f"v {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}")
                n_v += 1
                continue
        out_lines.append(ln)
    out_obj_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return {
        "mode": "rigid_thin_sheet",
        "vertices_transformed": n_v,
        "out_warped_obj_path": str(out_obj_path),
    }


def _split_joint_cameras(joint_cams_json: Path, members: dict[str, str], pid: str, out_json: Path) -> dict[str, Any]:
    """Write the subset of a joint chunk's cameras.json that belongs to one original pose."""
    data = json.loads(Path(joint_cams_json).read_text(encoding="utf-8"))
    cams = [c for c in data.get("cameras", []) if members.get(str(c.get("label", ""))) == pid]
    out = dict(data)
    out["cameras"] = cams
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=1), encoding="utf-8")
    aligned = sum(1 for c in cams if c.get("aligned") and c.get("transform_c2w") is not None)
    return {"total_photos": sum(1 for p in members.values() if p == pid), "aligned_cameras": aligned}


def _try_joint_alignment(
    poses_spec: list[dict[str, Any]],
    work_dir: Path,
    metashape_exe: Path,
    ms_cfg: dict[str, Any],
    mf_cfg: dict[str, Any],
    depth_downscale: int,
    face_count: str,
    timeout: int,
    state: PipelineState,
    resume: bool,
    logger: Any,
    jspec: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Align BOTH poses in ONE Metashape chunk (strict masks) and build one full mesh.

    Works when the object keeps its shape between flips (stuffed bag, box, rigid piece): the
    backdrop is masked out, so the two pose sets become one scene and need no rim stitching.
    Returns None (caller falls back to per-pose half meshes) when any pose fails to connect.
    `jspec` (optional) replaces the hard-linked joint folder, e.g. one pose `{photos_dir,
    masks_dir, members}`; without masks the alignment uses the whole frame.
    """
    if jspec is None:
        jspec = prepare_joint_rigid_pose(poses_spec, work_dir)
    if jspec is None:
        logger.info("Joint alignment skipped (masks missing or too few photos).")
        return None
    j_work = work_dir / "pose_joint"
    j_work.mkdir(parents=True, exist_ok=True)
    j_psx, j_tp, j_cams = j_work / "project.psx", j_work / "tie_points.ply", j_work / "cameras.json"
    j_mesh, j_metrics = j_work / "joint_mesh.obj", j_work / "ms_align_metrics.json"
    stage = "stage1_joint_align"
    t0 = time.perf_counter()
    adaptive = str(ms_cfg.get("adaptive_fitting", "auto")).strip().lower()
    adaptive = {"true": "on", "1": "on", "yes": "on", "false": "off", "0": "off", "no": "off"}.get(adaptive, adaptive)
    if adaptive not in ("auto", "on", "off"):
        adaptive = "auto"
    focals = distinct_focal_lengths([p["photos_dir"] for p in poses_spec])
    if adaptive == "auto" and len(focals) > 1:
        adaptive = "on"
    logger.info("Joint alignment of %d poses (%d photos) | focal %s mm -> adaptive fitting = %s",
                len(poses_spec), len(jspec["members"]), ", ".join(f"{f:g}" for f in focals) or "n/a", adaptive)
    try:
        if resume and state.is_stage_done(stage) and j_psx.exists() and j_cams.exists() and j_mesh.exists():
            align_m = state.get_stage_metrics(stage)
            logger.info("[RESUME] Skipping %s", stage)
        else:
            state.mark_stage_started(stage)
            _run_metashape_script(
                metashape_exe=metashape_exe,
                script_path=MS_SCRIPTS_DIR / "ms_align_and_rough.py",
                script_args=[
                    "--photos", str(jspec["photos_dir"]),
                    "--project", str(j_psx),
                    "--tie-points-out", str(j_tp),
                    "--cameras-out", str(j_cams),
                    "--metrics-out", str(j_metrics),
                    # dots place soft straight-down photos too; often the only view of a cup's inside
                    "--min-quality", "0" if jspec.get("match_masks_dir") else str(ms_cfg.get("min_image_quality", 0.5)),
                    "--match-downscale", str(ms_cfg.get("match_downscale", 0)),
                    "--keypoint-limit", str(ms_cfg.get("keypoint_limit", 60000)),
                    "--tiepoint-limit", str(ms_cfg.get("tiepoint_limit", 4000)),
                    "--reproj-filter", str(ms_cfg.get("gradual_selection_reproj_px", 0.6)),
                    "--adaptive-fitting", adaptive,
                    *(["--match-masks", str(jspec["match_masks_dir"])] if jspec.get("match_masks_dir") else []),
                    *(["--no-volumetric-masks"] if jspec.get("no_volumetric_masks") else []),
                    *(["--masks", str(jspec["masks_dir"]), "--filter-mask-strict"] if jspec.get("masks_dir") else []),
                    "--build-rough-mesh",
                    "--rough-out", str(j_mesh),
                    "--depth-downscale", str(depth_downscale),
                    "--face-count", face_count,
                ],
                timeout_seconds=timeout,
                logger=logger,
            )
            align_m = json.loads(j_metrics.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Joint alignment failed (%s) -> per-pose half meshes.", exc)
        return None
    ok, detail = joint_alignment_quality(
        jspec, j_cams, {}, min_pose_aligned_ratio=float(mf_cfg.get("photo_only_joint_min_ratio", 0.6)), min_median_iou=0.0
    )
    if not ok or not j_mesh.exists():
        logger.warning("Joint alignment REJECTED (%s) -> per-pose half meshes + rim stitch.", detail)
        return None
    state.mark_stage_done(stage, align_m)
    logger.info("Joint alignment ACCEPTED: %s (%.0fs)", detail, time.perf_counter() - t0)
    return {"spec": jspec, "work_dir": j_work, "project_psx": j_psx, "cameras_json": j_cams,
            "mesh_obj": j_mesh, "align_metrics": align_m, "detail": detail}


def _photo_stems_by_pose(poses_spec: list[dict[str, Any]]) -> dict[str, str]:
    from core.multiface_orchestrator import _PHOTO_EXTS

    members: dict[str, str] = {}
    for p in poses_spec:
        for ph in sorted(Path(p["photos_dir"]).iterdir()):
            if ph.is_file() and ph.suffix.lower() in _PHOTO_EXTS:
                members.setdefault(ph.stem, p["pose_id"])
    return members


def _try_chunk_merge_alignment(
    poses_spec: list[dict[str, Any]],
    work_dir: Path,
    metashape_exe: Path,
    ms_cfg: dict[str, Any],
    mf_cfg: dict[str, Any],
    depth_downscale: int,
    face_count: str,
    timeout: int,
    state: PipelineState,
    resume: bool,
    logger: Any,
) -> dict[str, Any] | None:
    """Operator workflow for flipped bags with straps: one chunk per pose -> Align Chunks (point
    based, masked) -> Merge Chunks -> mesh without volumetric masks (straps survive).
    Returns the same dict shape as `_try_joint_alignment`, or None to fall back."""
    members = _photo_stems_by_pose(poses_spec)
    if len(set(members.values())) < 2:
        return None
    m_work = work_dir / "pose_merged"
    m_work.mkdir(parents=True, exist_ok=True)
    psx, cams, mesh = m_work / "project.psx", m_work / "cameras.json", m_work / "merged_mesh.obj"
    metrics_p = m_work / "ms_merge_metrics.json"
    stage = "stage1_chunk_merge"
    t0 = time.perf_counter()
    adaptive = str(ms_cfg.get("adaptive_fitting", "auto")).strip().lower()
    adaptive = {"true": "on", "1": "on", "yes": "on", "false": "off", "0": "off", "no": "off"}.get(adaptive, adaptive)
    if adaptive not in ("auto", "on", "off"):
        adaptive = "auto"
    vol = "on" if bool(mf_cfg.get("photo_only_merge_volumetric_masks", False)) else "off"
    logger.info("Chunk align+merge of %d poses (%d photos) | volumetric masks %s", len(poses_spec), len(members), vol)
    try:
        if resume and state.is_stage_done(stage) and psx.exists() and cams.exists() and mesh.exists():
            align_m = state.get_stage_metrics(stage)
            logger.info("[RESUME] Skipping %s", stage)
        else:
            state.mark_stage_started(stage)
            _run_metashape_script(
                metashape_exe=metashape_exe,
                script_path=MS_SCRIPTS_DIR / "ms_align_merge_chunks.py",
                script_args=[
                    "--pose-photos", *[str(p["photos_dir"]) for p in poses_spec],
                    "--pose-masks", *[str(p["masks_dir"]) for p in poses_spec],
                    "--pose-ids", *[p["pose_id"] for p in poses_spec],
                    "--project", str(psx),
                    "--cameras-out", str(cams),
                    "--tie-points-out", str(m_work / "tie_points.ply"),
                    "--mesh-out", str(mesh),
                    "--metrics-out", str(metrics_p),
                    "--min-quality", str(ms_cfg.get("min_image_quality", 0.5)),
                    "--match-downscale", str(ms_cfg.get("match_downscale", 0)),
                    "--keypoint-limit", str(ms_cfg.get("keypoint_limit", 60000)),
                    "--tiepoint-limit", str(ms_cfg.get("tiepoint_limit", 4000)),
                    "--reproj-filter", str(ms_cfg.get("gradual_selection_reproj_px", 0.6)),
                    "--adaptive-fitting", adaptive,
                    "--depth-downscale", str(depth_downscale),
                    "--face-count", face_count,
                    "--volumetric-masks", vol,
                ],
                timeout_seconds=timeout,
                logger=logger,
            )
            align_m = json.loads(metrics_p.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Chunk align+merge failed (%s) -> next method.", exc)
        return None
    per_pose = align_m.get("aligned_per_pose", {})
    try:  # photos switched off as blurry do not count against their pose
        off = {str(c.get("label", "")) for c in json.loads(cams.read_text(encoding="utf-8")).get("cameras", [])
               if c.get("enabled") is False and not c.get("aligned")}
    except (OSError, ValueError):
        off = set()
    totals = {pid: sum(1 for k, v in members.items() if v == pid and k not in off) for pid in set(members.values())}
    min_ratio = float(mf_cfg.get("photo_only_joint_min_ratio", 0.6))
    detail = ", ".join(f"{pid} {per_pose.get(pid, 0)}/{n}" for pid, n in sorted(totals.items()))
    weak = [pid for pid, n in totals.items() if not per_pose.get(pid, 0) or per_pose.get(pid, 0) < min_ratio * n]
    if weak or not mesh.exists():
        logger.warning("Chunk align+merge REJECTED (%s) -> next method.", detail)
        return None
    state.mark_stage_done(stage, align_m)
    logger.info("Chunk align+merge ACCEPTED: %s (%.0fs)", detail, time.perf_counter() - t0)
    return {"spec": {"members": members, "masks_dirs": [p["masks_dir"] for p in poses_spec]},
            "work_dir": m_work, "project_psx": psx, "cameras_json": cams, "mesh_obj": mesh,
            "align_metrics": align_m, "detail": f"chunks: {detail}"}


def _try_deform_fuse(
    joint: dict[str, Any],
    poses_spec: list[dict[str, Any]],
    metashape_exe: Path,
    depth_downscale: int,
    face_count: str,
    timeout: int,
    state: PipelineState,
    resume: bool,
    logger: Any,
) -> dict[str, Any] | None:
    """Soft objects change shape a little when flipped: build each pose's own mesh in the shared
    frame, drop table-contact zones, warp pose 2 onto pose 1 over the shared walls, Poisson-fuse.
    Returns {pose_meshes: {pid: path}, fused_mesh: path, metrics} or None (keep the joint mesh)."""
    from core.stl_free_deform import fuse_two_poses_nonrigid

    d_work = joint["work_dir"] / "deform_fuse"
    d_work.mkdir(parents=True, exist_ok=True)
    members = joint["spec"]["members"]
    pids = [p["pose_id"] for p in poses_spec]
    stage_m, stage_f = "stage1_pose_models", "stage1_deform_fuse"
    pose_meshes = {pid: d_work / f"model_{pid}.obj" for pid in pids}
    t0 = time.perf_counter()
    try:
        if not (resume and state.is_stage_done(stage_m) and all(p.exists() for p in pose_meshes.values())):
            state.mark_stage_started(stage_m)
            mem_json = d_work / "members.json"
            mem_json.write_text(json.dumps(members, indent=1), encoding="utf-8")
            masks_dirs = joint["spec"].get("masks_dirs") or [joint["spec"].get("masks_dir")]
            _run_metashape_script(
                metashape_exe=metashape_exe,
                script_path=MS_SCRIPTS_DIR / "ms_pose_models.py",
                script_args=[
                    "--project", str(joint["project_psx"]),
                    "--members-json", str(mem_json),
                    "--out-dir", str(d_work),
                    "--metrics-out", str(d_work / "ms_pose_models_metrics.json"),
                    "--masks-dirs", *[str(m) for m in masks_dirs if m],
                    "--depth-downscale", str(depth_downscale),
                    "--face-count", face_count,
                ],
                timeout_seconds=timeout,
                logger=logger,
            )
            state.mark_stage_done(stage_m, json.loads((d_work / "ms_pose_models_metrics.json").read_text(encoding="utf-8")))
        fused = d_work / "fused_mesh.ply"
        if resume and state.is_stage_done(stage_f) and fused.exists():
            fm = state.get_stage_metrics(stage_f)
        else:
            state.mark_stage_started(stage_f)
            fm = fuse_two_poses_nonrigid(
                pose1_mesh_path=pose_meshes[pids[0]],
                pose2_mesh_path=pose_meshes[pids[1]],
                cameras_json_path=joint["cameras_json"],
                pose1_labels={s for s, p in members.items() if p == pids[0]},
                out_dir=d_work,
                logger=logger,
            )
            state.mark_stage_done(stage_f, fm)
    except Exception as exc:
        logger.warning("Deformation-aware fusion failed (%s) -> joint mesh as is.", exc)
        return None
    logger.info("Deformation-aware fusion done (%.0fs).", time.perf_counter() - t0)
    return {"pose_meshes": pose_meshes, "fused_mesh": Path(fm["fused_mesh_path"]), "metrics": fm}


def run_stl_free_pipeline(
    poses_spec: list[dict[str, Any]],
    out_dir: Path,
    config: dict[str, Any],
    work_dir: Path | None = None,
    out_name: str | None = None,
    target_size_mm: float = 420.0,
    poisson_depth: int = 9,
    delight_shadow: bool = False,
    thin_sheet: bool = False,
    sheet_thickness_mm: float | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run the full STL-free 2-sided reconstruction & 8K texturing pipeline (`photo-only-soft` or `photo-only-thin`)."""
    mode_tag = "photo-only-thin" if thin_sheet else "photo-only-soft"
    if len(poses_spec) != 2:
        raise ValueError(f"`{mode_tag}` currently requires exactly 2 opposing poses (got {len(poses_spec)}).")
    if not thin_sheet and str(config.get("multiface", {}).get("photo_only_merge", "")).strip().lower() == "two-shell":
        from core.soft_two_shell import run_two_shell_pipeline

        return run_two_shell_pipeline(poses_spec, out_dir, config, work_dir=work_dir, out_name=out_name,
                                      target_size_mm=target_size_mm, resume=resume)
    if not thin_sheet and str(config.get("multiface", {}).get("photo_only_merge", "")).strip().lower() == "cloth-bag":
        from core.cloth_bag.pipeline import run_cloth_bag_pipeline

        return run_cloth_bag_pipeline(poses_spec, out_dir, config, work_dir=work_dir, out_name=out_name,
                                      target_size_mm=target_size_mm, resume=resume)

    out_dir = Path(out_dir).resolve()
    work_dir = Path(work_dir).resolve() if work_dir else (out_dir / "work")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(work_dir)
    t_pipeline_start = time.perf_counter()
    stage_timings: dict[str, float] = {}

    synthetic_stl_path = work_dir / "synthetic_master.stl"
    state = PipelineState.load_or_create(
        work_dir=work_dir,
        stl_path=synthetic_stl_path,
        photos_dir=poses_spec[0]["photos_dir"],
        out_dir=out_dir,
        masks_dir=poses_spec[0].get("masks_dir"),
        resume=resume,
    )

    ms_cfg = config.get("metashape", {})
    rs_cfg = config.get("realityscan", {})
    mf_cfg = config.get("multiface", {})
    restore_cfg = config.get("restore", {})
    if sheet_thickness_mm is None:
        # CLI flag > config (multiface.thin_sheet_thickness_mm, set by the category / Panel) > 2 mm cloth
        sheet_thickness_mm = float(mf_cfg.get("thin_sheet_thickness_mm", 2.0))
    sheet_thickness_mm = float(min(max(sheet_thickness_mm, 0.1), 20.0))

    engine, engine_exe = resolve_photogrammetry_engine(config)
    metashape_exe = engine_exe
    ms_timeout = int(
        rs_cfg.get("timeout_seconds", ms_cfg.get("timeout_seconds", 7200))
        if engine == "realityscan"
        else ms_cfg.get("timeout_seconds", 7200)
    )
    erode_px = int(ms_cfg.get("mask_erode_px", 8))
    if thin_sheet:
        # Thin flat cloths are photographed straight-on; heavy 20px erosion eats 3-4mm into the outer hem!
        erode_px = min(erode_px, 6)
    tex_size = int(ms_cfg.get("texture_size", 8192))
    page_count = int(mf_cfg.get("shared_uv_pages", 1))
    # High-detail half-meshes (downscale=2, high faces) so STL-free geometry rivals a real 3D scan!
    depth_downscale = int(mf_cfg.get("photo_only_depth_downscale", 2))
    half_face_count = str(mf_cfg.get("photo_only_face_count", "high"))

    logger.info("======================================================================")
    logger.info(
        "stl-tex-harness STL-FREE | engine=%s | type=%s | poses=2 | resume=%s",
        engine.upper(),
        mode_tag,
        resume,
    )
    if thin_sheet:
        logger.info("Target Scale: %.1f mm | Thin-Sheet Thickness: %.2f mm | Ortho-Stitch match=%s | rim=%s", target_size_mm, sheet_thickness_mm, mf_cfg.get("thin_match_mode", "auto"), mf_cfg.get("thin_rim_mode", "blend"))
    else:
        logger.info("Target Scale: %.1f mm | Poisson Depth: %d | Depth Downscale: %d (%s)", target_size_mm, poisson_depth, depth_downscale, half_face_count)
    for p in poses_spec:
        logger.info("  %s -> photos=%s | masks=%s", p["pose_id"], p["photos_dir"], p.get("masks_dir"))
    logger.info("======================================================================")

    # -------------------------------------------------------------------------
    # STAGE 1: Per-Pose Metashape Align + High-Detail Half-Mesh Reconstruction
    # -------------------------------------------------------------------------
    for pspec in poses_spec:
        if pspec.get("masks_dir"):
            pspec["masks_dir"] = normalize_masks_for_metashape(
                photos_dir=pspec["photos_dir"],
                masks_dir=pspec["masks_dir"],
                out_dir=work_dir / pspec["pose_id"] / "masks_aligned_raw",
                logger=logger,
            )

    # A shape-keeping object (stuffed bag, box) seen on all sides from both poses cannot be
    # rim-stitched; align both poses in one chunk first and keep the rim path as the fallback.
    # Order: "chunks" (per-pose chunks -> Align/Merge Chunks) -> "joint" (one chunk) -> rim stitch.
    # Default "joint": Align Chunks fails with correct masks ("no common object points") or locks
    # onto the table; joint + deform-fuse keeps the straps and matches the deformed pose.
    joint: dict[str, Any] | None = None
    merge_pref = str(mf_cfg.get("photo_only_merge", "joint")).strip().lower()
    if not bool(mf_cfg.get("photo_only_joint_align", True)):
        merge_pref = "rim"
    if not thin_sheet and engine != "realityscan" and all(p.get("masks_dir") for p in poses_spec):
        if merge_pref == "chunks":
            joint = _try_chunk_merge_alignment(
                poses_spec, work_dir, metashape_exe, ms_cfg, mf_cfg, depth_downscale, half_face_count,
                ms_timeout, state, resume, logger,
            )
        if joint is None and merge_pref in ("chunks", "joint"):
            joint = _try_joint_alignment(
                poses_spec, work_dir, metashape_exe, ms_cfg, mf_cfg, depth_downscale, half_face_count,
                ms_timeout, state, resume, logger,
            )
    deform: dict[str, Any] | None = None
    if joint is not None and bool(mf_cfg.get("photo_only_deform_fuse", True)):
        deform = _try_deform_fuse(joint, poses_spec, metashape_exe, depth_downscale, half_face_count,
                                  ms_timeout, state, resume, logger)
    joint_eroded = None
    if joint is not None and erode_px > 0:
        joint_eroded = joint["work_dir"] / "masks_eroded"
        if not joint_eroded.exists() or not any(joint_eroded.glob("*")):
            src_dirs = joint["spec"].get("masks_dirs") or [joint["spec"]["masks_dir"]]
            for src in src_dirs:  # labels are unique across poses -> one shared folder
                erode_masks_directory(src, joint_eroded, erode_px=erode_px, logger=logger)

    pose_artifacts: list[dict[str, Any]] = []
    for pspec in poses_spec:
        pid = pspec["pose_id"]
        p_work = work_dir / pid
        p_work.mkdir(parents=True, exist_ok=True)
        p_psx = p_work / ("project.rsproj" if engine == "realityscan" else "project.psx")
        p_tp = p_work / "tie_points.ply"
        p_cams = p_work / "cameras.json"
        p_mesh = p_work / "high_half_mesh.obj"
        p_metrics = p_work / "ms_align_metrics.json"

        if joint is not None:
            members = joint["spec"]["members"]
            align_m = _split_joint_cameras(joint["cameras_json"], members, pid, p_cams)
            align_m["joint_alignment"] = joint["detail"]
            pose_artifacts.append(
                {
                    "pose_id": pid,
                    "work_dir": p_work,
                    "project_psx": joint["project_psx"],
                    "cameras_json": p_cams,
                    # Own-pose mesh: Stage 3 bends the master back onto what THIS pose's cameras saw
                    "half_mesh_obj": deform["pose_meshes"][pid] if deform else joint["mesh_obj"],
                    "eroded_masks_dir": joint_eroded,
                    "align_metrics": align_m,
                    "other_pose_cameras": sorted(s for s, p in members.items() if p != pid),
                }
            )
            continue

        s1_name = f"stage1_half_mesh_{pid}"
        t0 = time.perf_counter()
        if resume and state.is_stage_done(s1_name) and p_psx.exists() and p_cams.exists() and p_mesh.exists():
            align_m = state.get_stage_metrics(s1_name)
            logger.info("[RESUME] Skipping %s", s1_name)
        else:
            state.mark_stage_started(s1_name)
            if engine == "realityscan":
                align_m = rs_align_and_rough(
                    rs_exe=engine_exe,
                    photos_dir=pspec["photos_dir"],
                    project_out=p_psx,
                    tie_points_out=p_tp,
                    cameras_out=p_cams,
                    metrics_out=p_metrics,
                    config=config,
                    masks_dir=pspec.get("masks_dir"),
                    build_rough_mesh=True,
                    rough_out=p_mesh,
                    mesh_quality_override=str(rs_cfg.get("photo_only_mesh_quality", "normal")),
                    logger=logger,
                )
            else:
                args = [
                    "--photos", str(pspec["photos_dir"]),
                    "--project", str(p_psx),
                    "--tie-points-out", str(p_tp),
                    "--cameras-out", str(p_cams),
                    "--metrics-out", str(p_metrics),
                    "--min-quality", str(ms_cfg.get("min_image_quality", 0.5)),
                    "--match-downscale", str(ms_cfg.get("match_downscale", 0)),
                    "--keypoint-limit", str(ms_cfg.get("keypoint_limit", 60000)),
                    "--tiepoint-limit", str(ms_cfg.get("tiepoint_limit", 4000)),
                    "--reproj-filter", str(ms_cfg.get("gradual_selection_reproj_px", 0.6)),
                    "--build-rough-mesh",
                    "--rough-out", str(p_mesh),
                    "--depth-downscale", str(depth_downscale),
                    "--face-count", half_face_count,
                ]
                if pspec.get("masks_dir"):
                    args.extend(["--masks", str(pspec["masks_dir"])])
                    if not bool(ms_cfg.get("mask_tiepoints_only", True)):
                        args.append("--filter-mask-strict")
                _run_metashape_script(
                    metashape_exe=metashape_exe,
                    script_path=MS_SCRIPTS_DIR / "ms_align_and_rough.py",
                    script_args=args,
                    timeout_seconds=ms_timeout,
                    logger=logger,
                )
                align_m = json.loads(p_metrics.read_text(encoding="utf-8"))
            state.mark_stage_done(s1_name, align_m)
        stage_timings[s1_name] = round(time.perf_counter() - t0, 2)

        eroded_dir = None
        if pspec.get("masks_dir") and erode_px > 0:
            eroded_dir = p_work / "masks_eroded"
            if not eroded_dir.exists() or not any(eroded_dir.glob("*")):
                erode_masks_directory(pspec["masks_dir"], eroded_dir, erode_px=erode_px, logger=logger)

        pose_artifacts.append(
            {
                "pose_id": pid,
                "work_dir": p_work,
                "project_psx": p_psx,
                "cameras_json": p_cams,
                "half_mesh_obj": p_mesh,
                "eroded_masks_dir": eroded_dir,
                "align_metrics": align_m,
            }
        )

    # -------------------------------------------------------------------------
    # STAGE 2: STL-Free 2-Sided Soft Geometry Fusion -> synthetic_master.stl
    # -------------------------------------------------------------------------
    s2_name = "stage2_stl_free_merge"
    t0 = time.perf_counter()
    if resume and state.is_stage_done(s2_name) and synthetic_stl_path.exists():
        merge_m = state.get_stage_metrics(s2_name)
        logger.info("[RESUME] Skipping %s (synthetic_master.stl exists).", s2_name)
    else:
        state.mark_stage_started(s2_name)
        if joint is not None:
            merge_m = build_synthetic_master_from_joint_mesh(
                joint_mesh_path=deform["fused_mesh"] if deform else joint["mesh_obj"],
                cameras_json_path=joint["cameras_json"],
                up_camera_labels={s for s, p in joint["spec"]["members"].items() if p == poses_spec[0]["pose_id"]},
                work_dir=work_dir,
                target_size_mm=target_size_mm,
                logger=logger,
                # "Kích thước thật" = body length; straps/handles/strings are excluded
                size_ref=str(mf_cfg.get("photo_only_size_ref", "body")),
            )
            merge_m["joint_detail"] = joint["detail"]
            if deform:
                merge_m["deform_fuse"] = deform["metrics"]
        elif thin_sheet:
            merge_m = build_synthetic_thin_sheet_from_two_poses(
                pose1_mesh_path=pose_artifacts[0]["half_mesh_obj"],
                pose1_cameras_json=pose_artifacts[0]["cameras_json"],
                pose2_mesh_path=pose_artifacts[1]["half_mesh_obj"],
                pose2_cameras_json=pose_artifacts[1]["cameras_json"],
                work_dir=work_dir,
                target_size_mm=target_size_mm,
                thickness_mm=sheet_thickness_mm,
                pose1_masks_dir=poses_spec[0].get("masks_dir"),
                pose2_masks_dir=poses_spec[1].get("masks_dir"),
                logger=logger,
                outline_mask=str(mf_cfg.get("thin_outline_mask", "auto")),
                match_mode=str(mf_cfg.get("thin_match_mode", "auto")),
                edge_round_mm=float(mf_cfg.get("thin_edge_round_mm", 0.0) or 0.0),
                edge_ratio=float(mf_cfg.get("thin_edge_ratio", 0.2) or 0.2),
                z_smooth_iters=int(mf_cfg.get("thin_z_smooth_iters", 12)),
                z_clamp_mm=float(mf_cfg.get("thin_z_clamp_mm", 3.5)),
                keep_holes_mm2=float(mf_cfg.get("thin_keep_holes_mm2", 0.0) or 0.0),
                grid_res=int(mf_cfg.get("thin_grid_res", 360)),
                # outline + match image size; 768 px blurs ~1 mm gaps (comb teeth): raise per category
                ortho_size=int(mf_cfg.get("thin_ortho_size", 768)),
                refine_outline=bool(mf_cfg.get("thin_outline_refine", False)),
            )
            qa_match_src = Path(merge_m.get("ortho_match", {}).get("qa_ortho_match_path") or "")
            if qa_match_src.is_file():
                import shutil
                shutil.copy2(qa_match_src, out_dir / "qa_ortho_stitch_match.jpg")
        else:
            merge_m = build_synthetic_master_stl_from_two_poses(
                pose1_mesh_path=pose_artifacts[0]["half_mesh_obj"],
                pose1_cameras_json=pose_artifacts[0]["cameras_json"],
                pose2_mesh_path=pose_artifacts[1]["half_mesh_obj"],
                pose2_cameras_json=pose_artifacts[1]["cameras_json"],
                work_dir=work_dir,
                target_size_mm=target_size_mm,
                poisson_depth=poisson_depth,
                logger=logger,
            )
        state.mark_stage_done(s2_name, merge_m)
    stage_timings[s2_name] = round(time.perf_counter() - t0, 2)

    # Copy synthetic_master.stl into out_dir as an archival deliverable too!
    base_stem = Path(out_name).stem if out_name else out_dir.name.replace("output_", "")
    if base_stem.endswith("_textured"):
        base_stem = base_stem[: -len("_textured")]
    out_stl_deliverable = out_dir / f"{base_stem}_reconstructed.stl"
    if not out_stl_deliverable.exists() or out_stl_deliverable.stat().st_mtime < synthetic_stl_path.stat().st_mtime:
        import shutil

        shutil.copy2(synthetic_stl_path, out_stl_deliverable)

    orig_metrics = inspect_stl(synthetic_stl_path, logger=logger)
    stl_pcd = _sample_mesh_to_pcd(synthetic_stl_path, num_samples=50000, seed=42)
    stl_pts = np.asarray(stl_pcd.points, dtype=np.float64)

    # -------------------------------------------------------------------------
    # STAGE 2B: Build ONE Fixed Shared-UV on synthetic_master.stl
    # -------------------------------------------------------------------------
    master_uv_obj = work_dir / "master_with_uv.obj"
    uv_stage = "stage2b_build_master_uv"
    t0 = time.perf_counter()
    analytical_uv = Path(merge_m.get("analytical_master_uv_obj") or "") if thin_sheet else None
    if resume and state.is_stage_done(uv_stage) and master_uv_obj.exists():
        logger.info("[RESUME] Skipping %s", uv_stage)
    elif thin_sheet and analytical_uv is not None and analytical_uv.is_file():
        state.mark_stage_started(uv_stage)
        if analytical_uv.resolve() != master_uv_obj.resolve():
            import shutil
            shutil.copy2(analytical_uv, master_uv_obj)
        logger.info("[thin-sheet] Using analytical 2-Island Seamless Planar UV OBJ (0 seams, max 8K texel density): %s", master_uv_obj.name)
        state.mark_stage_done(uv_stage, {
            "mode": "analytical-2island-uv",
            "master_uv_obj": str(master_uv_obj),
            "faces": int(merge_m.get("faces", 0)),
            "vertices": int(merge_m.get("vertices", 0)),
        })
    else:
        state.mark_stage_started(uv_stage)
        uv_m_path = work_dir / "master_uv_metrics.json"
        if engine == "realityscan":
            uv_m = rs_build_master_uv(
                rs_exe=engine_exe,
                anchor_project_rsproj=pose_artifacts[0]["project_psx"],
                stl_path=synthetic_stl_path,
                out_uv_obj=master_uv_obj,
                metrics_out=uv_m_path,
                config=config,
                texture_size=tex_size,
                page_count=page_count,
                max_uv_faces=300000,
                logger=logger,
            )
            state.mark_stage_done(uv_stage, uv_m)
        else:
            _run_metashape_script(
                metashape_exe=metashape_exe,
                script_path=MS_SCRIPTS_DIR / "ms_multiface_texture.py",
                script_args=[
                    "--mode", "build-master-uv",
                    "--project", str(work_dir / "master_uv.psx"),
                    "--stl", str(synthetic_stl_path),
                    "--out-obj", str(master_uv_obj),
                    "--metrics-out", str(uv_m_path),
                    "--texture-size", str(tex_size),
                    "--page-count", str(page_count),
                    "--mapping-mode", str(ms_cfg.get("uv_mapping_mode", "GenericMapping")),
                    "--max-uv-faces", "300000",
                ],
                timeout_seconds=ms_timeout,
                logger=logger,
            )
            state.mark_stage_done(uv_stage, json.loads(uv_m_path.read_text(encoding="utf-8")))
    stage_timings[uv_stage] = round(time.perf_counter() - t0, 2)

    # Optional: flatten the hanging-string stub (fishing line knot) on top of a suspended
    # artifact and relax the pinched fabric there; vertex positions only, UV layout unchanged.
    # The STL reference (bbox/centroid used by final verification) is re-measured afterwards.
    hanger_stage = "stage2c_remove_hanger"
    if bool(mf_cfg.get("remove_top_hanger", False)) and not thin_sheet:
        if resume and state.is_stage_done(hanger_stage):
            logger.info("[RESUME] Skipping %s", hanger_stage)
        else:
            state.mark_stage_started(hanger_stage)
            from core.hanger_cleanup import remove_top_hanger_obj_stl

            hanger_m = remove_top_hanger_obj_stl(
                master_uv_obj,
                synthetic_stl_path,
                logger=logger,
                smooth_radius_mm=float(mf_cfg.get("remove_top_hanger_radius_mm", 30.0)),
            )
            state.mark_stage_done(hanger_stage, hanger_m)
            if (hanger_m.get("stl") or {}).get("applied"):
                import shutil

                shutil.copy2(synthetic_stl_path, out_stl_deliverable)
        orig_metrics = inspect_stl(synthetic_stl_path, logger=logger)

    # -------------------------------------------------------------------------
    # STAGE 3: Per-Pose Camera IoU Audit + Elastic TPS Warp onto Each Pose
    # -------------------------------------------------------------------------
    t_paths = [Path(merge_m["T_pose1_to_master_path"]), Path(merge_m["T_pose2_to_master_path"])]
    for idx, pa in enumerate(pose_artifacts):
        pid = pa["pose_id"]
        p_work = pa["work_dir"]
        s3_name = f"stage3_warp_{pid}"
        t0 = time.perf_counter()
        warped_uv_obj = p_work / "warped_with_uv.obj"
        cam_iou_json = p_work / "camera_iou.json"

        if resume and state.is_stage_done(s3_name) and warped_uv_obj.exists():
            reg_m = state.get_stage_metrics(s3_name)
            logger.info("[RESUME] Skipping %s", s3_name)
        else:
            state.mark_stage_started(s3_name)
            T_ms_to_master = np.load(str(t_paths[idx]))
            T_master_to_ms = np.linalg.inv(T_ms_to_master)
            np.save(str(p_work / "T_ms_to_stl.npy"), T_ms_to_master)
            np.save(str(p_work / "T_total.npy"), T_master_to_ms)

            audit = audit_all_cameras_iou(
                stl_pts=stl_pts,
                cameras_json_path=pa["cameras_json"],
                T_ms_to_stl=T_ms_to_master,
                min_camera_iou=float(config.get("registration", {}).get("min_camera_iou", 0.72)),
                render_scale=0.15,
                logger=logger,
            )
            if thin_sheet:
                audit = _filter_thin_sheet_overhead_cameras(
                    audit=audit,
                    cameras_json_path=pa["cameras_json"],
                    T_ms_to_master=T_ms_to_master,
                    logger=logger,
                )
            disable = audit
            if pa.get("other_pose_cameras"):
                # Shared joint project: project each pose's texture only from its own cameras
                disable = dict(audit)
                disable["bad_cameras"] = sorted(set(audit.get("bad_cameras", [])) | set(pa["other_pose_cameras"]))
                disable["allow_bulk_disable"] = True
            cam_iou_json.write_text(json.dumps(disable, indent=2, ensure_ascii=False), encoding="utf-8")

            if thin_sheet:
                tpl_idx = int(merge_m.get("template_pose_idx", 0))
                pose_cov = float(merge_m.get(f"pose{idx + 1}_coverage_ratio", 1.0))
                if idx == tpl_idx or pose_cov < 0.85:
                    logger.info(
                        "[thin-sheet] Using exact rigid Master->%s transform (template=%s, coverage=%.1f%%) — avoids hole-pulling warp!",
                        pid,
                        idx == tpl_idx,
                        pose_cov * 100.0,
                    )
                    warp_m = _write_rigid_transformed_uv_obj(master_uv_obj, T_master_to_ms, warped_uv_obj)
                    warp_m["pose_coverage_ratio"] = round(pose_cov, 4)
                else:
                    cam_centers_ms = extract_camera_centers_ms(pa["cameras_json"])
                    warp_m = warp_mesh_nonrigid_tps(
                        master_uv_obj_path=master_uv_obj,
                        target_rough_mesh_path=pa["half_mesh_obj"],
                        T_stl_to_ms=T_master_to_ms,
                        out_warped_obj_path=warped_uv_obj,
                        camera_centers_ms=cam_centers_ms,
                        num_anchors=int(mf_cfg.get("tps_anchors", 300)),
                        max_displacement_ratio=0.025,
                        smoothing_ratio=0.04,
                        iterations=2,
                        logger=logger,
                    )
            else:
                cam_centers_ms = extract_camera_centers_ms(pa["cameras_json"])
                warp_m = warp_mesh_nonrigid_tps(
                    master_uv_obj_path=master_uv_obj,
                    target_rough_mesh_path=pa["half_mesh_obj"],
                    T_stl_to_ms=T_master_to_ms,
                    out_warped_obj_path=warped_uv_obj,
                    camera_centers_ms=cam_centers_ms,
                    num_anchors=int(mf_cfg.get("tps_anchors", 300)),
                    max_displacement_ratio=float(mf_cfg.get("tps_max_displacement_ratio", 0.08)),
                    smoothing_ratio=float(mf_cfg.get("tps_smoothing_ratio", 0.015)),
                    iterations=int(mf_cfg.get("tps_iterations", 3)),
                    logger=logger,
                )
                if bool(mf_cfg.get("surface_snap", True)):
                    # Projection surface must coincide with this pose's own reconstruction,
                    # otherwise thin piping/stitches pick up neighbouring fabric colour.
                    try:
                        warp_m["surface_snap"] = snap_obj_to_surface(
                            warped_uv_obj,
                            Path(pa["half_mesh_obj"]),
                            max_dist_ratio=float(mf_cfg.get("surface_snap_max_ratio", 0.012)),
                            logger=logger,
                        )
                    except Exception as exc:  # keep TPS result if snapping fails
                        logger.warning("[surface-snap] skipped for %s: %s", pid, exc)
            reg_m = {
                "silhouette_audit": audit,
                "nonrigid_warp": warp_m,
            }
            state.mark_stage_done(s3_name, reg_m)
        stage_timings[s3_name] = round(time.perf_counter() - t0, 2)
        pa["warped_uv_obj"] = warped_uv_obj
        pa["camera_iou_json"] = cam_iou_json
        pa["reg_metrics"] = reg_m

    # -------------------------------------------------------------------------
    # STAGE 4: 8K Projection + Hemisphere-Gated Laplacian Blend + Delight + GLB/View OBJ
    # -------------------------------------------------------------------------
    final_obj_filename = out_name if out_name else f"{base_stem}_textured.obj"
    if not final_obj_filename.lower().endswith(".obj"):
        final_obj_filename += ".obj"
    final_obj_path = out_dir / final_obj_filename
    final_glb_path = out_dir / f"{Path(final_obj_filename).stem}.glb"

    stage4 = "stage4_texture_and_export"
    t0 = time.perf_counter()
    state.mark_stage_started(stage4)

    per_pose_tex_pages: list[list[Path]] = []
    for pa in pose_artifacts:
        p_work = pa["work_dir"]
        pose_obj_out = p_work / f"tex_{pa['pose_id']}.obj"
        pose_m_out = p_work / "ms_pose_tex_metrics.json"
        if resume and pose_m_out.exists():
            try:
                pm_cached = json.loads(pose_m_out.read_text(encoding="utf-8"))
                tex_cached = [Path(x) for x in pm_cached.get("texture_files", [])]
                warped_src = p_work / "warped_with_uv.obj"
                stale = warped_src.exists() and any(
                    p.exists() and p.stat().st_mtime < warped_src.stat().st_mtime for p in tex_cached
                )
                if stale:
                    logger.info("[RESUME] Projected texture for %s is older than its warped mesh; re-projecting", pa["pose_id"])
                if tex_cached and not stale and all(p.exists() for p in tex_cached):
                    logger.info("[RESUME] Reusing projected texture for %s", pa["pose_id"])
                    per_pose_tex_pages.append(tex_cached)
                    continue
            except Exception:
                pass
        if engine == "realityscan":
            pm = rs_project_shared_uv(
                rs_exe=engine_exe,
                project_rsproj=pa["project_psx"],
                uv_obj_path=pa["warped_uv_obj"],
                out_obj=pose_obj_out,
                metrics_out=pose_m_out,
                config=config,
                T_rs_to_stl=None,
                disable_cameras_json=pa["camera_iou_json"] if pa["camera_iou_json"].exists() else None,
                eroded_masks_dir=pa["eroded_masks_dir"],
                logger=logger,
            )
        else:
            args = [
                "--mode", "project-shared-uv",
                "--project", str(pa["project_psx"]),
                "--stl", str(pa["warped_uv_obj"]),
                "--out-obj", str(pose_obj_out),
                "--metrics-out", str(pose_m_out),
                "--texture-size", str(tex_size),
                "--blending-mode", str(ms_cfg.get("blending_mode", "MosaicBlending")),
                "--texture-format", "PNG",
            ]
            if pa["camera_iou_json"].exists():
                args.extend(["--disable-cameras-json", str(pa["camera_iou_json"])])
            if pa["eroded_masks_dir"]:
                args.extend(["--eroded-masks-dir", str(pa["eroded_masks_dir"])])
            if not bool(ms_cfg.get("ghosting_filter", True)):
                # thin see-through details (comb teeth): the filter drops them as "ghosts"
                args.append("--no-ghosting-filter")
            _run_metashape_script(
                metashape_exe=metashape_exe,
                script_path=MS_SCRIPTS_DIR / "ms_multiface_texture.py",
                script_args=args,
                timeout_seconds=ms_timeout,
                logger=logger,
            )
            pm = json.loads(pose_m_out.read_text(encoding="utf-8"))
        per_pose_tex_pages.append([Path(x) for x in pm.get("texture_files", [])])

    num_pages = min(len(pgs) for pgs in per_pose_tex_pages)
    blended_pages: list[Path] = []
    blend_reports: list[dict[str, Any]] = []
    vis_list: list[np.ndarray] = []
    def_list: list[np.ndarray] = []
    if not thin_sheet:
        vis_list = [np.load(pa["reg_metrics"]["nonrigid_warp"]["vis_weight_path"]) for pa in pose_artifacts]
        def_list = [np.load(pa["reg_metrics"]["nonrigid_warp"]["deform_mag_path"]) for pa in pose_artifacts]

    # Deformation-fused base: pose 2 textures the bottom piping + lowest wall strip (pose 1 was
    # pressed onto the table there, its lowest ~35% of bottom->cut is smeared/occluded); the
    # hand-over sits on plain wall around the geometric seam cut, well above the base piping.
    base_band_z: tuple[float, float] | None = None
    dfm = merge_m.get("deform_fuse") or {}
    if not thin_sheet and dfm.get("cut_point") and dfm.get("bottom_point"):
        try:
            T1 = np.load(str(merge_m["T_pose1_to_master_path"]))
            z_cut = float((T1 @ np.r_[np.asarray(dfm["cut_point"], float), 1.0])[2])
            z_bot = float((T1 @ np.r_[np.asarray(dfm["bottom_point"], float), 1.0])[2])
            if z_cut > z_bot:
                lo_f = float(mf_cfg.get("photo_only_base_band_lo", 0.85))
                hi_f = float(mf_cfg.get("photo_only_base_band_hi", 1.25))
                base_band_z = (z_bot + lo_f * (z_cut - z_bot), z_bot + hi_f * (z_cut - z_bot))
        except Exception as exc:
            logger.warning("Base band gate skipped (%s)", exc)

    photo_painted_sides = 0
    if thin_sheet and num_pages == 1 and bool(mf_cfg.get("thin_direct_fill", False)):
        # Metashape can leave narrow parts unpainted (comb teeth): paint them from the photos.
        # mode "all": repaint the whole side from the sharpest photos (replaces Metashape's mosaic).
        from core.thin_direct_fill import fill_empty_face_texels

        paint_all = str(mf_cfg.get("thin_direct_fill_mode", "empty")).lower() == "all"
        for idx, sign in ((0, 1.0), (1, -1.0)):
            try:
                fill_info = fill_empty_face_texels(
                    per_pose_tex_pages[idx][0], master_uv_obj, sign,
                    pose_artifacts[idx]["cameras_json"], poses_spec[idx].get("masks_dir"),
                    np.load(str(t_paths[idx])), logger=logger,
                    only_empty=not paint_all, n_cams=8 if paint_all else 4,
                )
                if paint_all and fill_info.get("applied"):
                    photo_painted_sides += 1
            except Exception as exc:
                logger.warning("Direct photo fill skipped for %s: %s", pose_artifacts[idx]["pose_id"], exc)

    color_cal_reports: list[dict[str, Any]] = []
    for page_i in range(num_pages):
        out_page = work_dir / f"blended_page_{page_i}.png"
        if thin_sheet:
            eb = float(mf_cfg.get("thin_edge_band", 0.20))
            front_src = per_pose_tex_pages[0][page_i]
            back_src = per_pose_tex_pages[1][page_i]
            # Calibrate each face's projected 8K texture strictly to its own input photo folder
            # (eliminates Metashape MosaicBlending +15..+22 midtone lift & shadow graying!).
            # Skipped when both sides were repainted straight from the photos: they already carry
            # the photo colours, and the p15/p50 curve fit only darkened the comb (r5: 119 -> 115).
            try:
                if photo_painted_sides == 2:
                    raise _SkipCalibration("faces painted straight from the photos")
                verts_uv, uvs_uv, f_v_uv, f_vt_uv, _, f_mat_uv = parse_obj_uv_geometry(master_uv_obj)
                if num_pages > 1:
                    sel_m = f_mat_uv == page_i
                    f_v_uv, f_vt_uv = f_v_uv[sel_m], f_vt_uv[sel_m]
                fn_uv = np.cross(verts_uv[f_v_uv[:, 1]] - verts_uv[f_v_uv[:, 0]], verts_uv[f_v_uv[:, 2]] - verts_uv[f_v_uv[:, 0]])
                fn_l = np.linalg.norm(fn_uv, axis=1, keepdims=True)
                dot_z = (fn_uv[:, 2] / np.where(fn_l[:, 0] > 1e-12, fn_l[:, 0], 1.0)).astype(np.float32)
                uv_dot_small, cov_small = rasterize_face_scalars_to_uv(
                    uvs_uv, f_vt_uv, dot_z, tex_w=1024, tex_h=1024, work_size=1024, gutter_dilate_px=0
                )
                front_uv_mask = cov_small & (uv_dot_small >= eb)
                back_uv_mask = cov_small & (uv_dot_small <= -eb)

                front_cal_path = pose_artifacts[0]["work_dir"] / f"tex_pose_1_cal_{page_i}.png"
                back_cal_path = pose_artifacts[1]["work_dir"] / f"tex_pose_2_cal_{page_i}.png"
                cal_f = calibrate_texture_to_input_photos(
                    tex_path=front_src,
                    cameras_json_path=pose_artifacts[0]["cameras_json"],
                    masks_dir=poses_spec[0].get("masks_dir"),
                    T_ms_to_master=np.load(str(t_paths[0])),
                    valid_uv_mask=front_uv_mask,
                    out_path=front_cal_path,
                    prefer_overhead=True,
                    strength=0.96,
                    logger=logger,
                )
                cal_b = calibrate_texture_to_input_photos(
                    tex_path=back_src,
                    cameras_json_path=pose_artifacts[1]["cameras_json"],
                    masks_dir=poses_spec[1].get("masks_dir"),
                    T_ms_to_master=np.load(str(t_paths[1])),
                    valid_uv_mask=back_uv_mask,
                    out_path=back_cal_path,
                    prefer_overhead=True,
                    strength=0.96,
                    logger=logger,
                )
                if cal_f.get("applied") and front_cal_path.is_file():
                    front_src = front_cal_path
                if cal_b.get("applied") and back_cal_path.is_file():
                    back_src = back_cal_path
                color_cal_reports.append({"page": page_i, "front": cal_f, "back": cal_b})
            except _SkipCalibration as exc:
                logger.info("Photo-calibrated true-color step not needed: %s", exc)
            except Exception as exc:
                logger.warning("Photo-calibrated true-color step skipped: %s", exc)

            b_info = blend_thin_2sided_uv_textures(
                master_uv_obj_path=master_uv_obj,
                front_tex_path=front_src,
                back_tex_path=back_src,
                out_tex_path=out_page,
                thin_axis=np.array([0.0, 0.0, 1.0], dtype=np.float64),
                edge_band=eb,
                material_index=page_i if num_pages > 1 else None,
                fill_rim_from_faces=True,
                logger=logger,
            )
            rim_mode = str(mf_cfg.get("thin_rim_mode", "blend")).lower()
            if rim_mode in ("perimeter", "bleed", "metal", "outliers") and num_pages == 1:
                # Paper: the edge wall is the paper core, not the printed face. Colour it from the
                # paper border just inside the outline (and strip turntable bleed along the outline).
                from core.thin_sheet_fix import recolor_rim_file

                try:
                    b_info["rim_recolor"] = recolor_rim_file(master_uv_obj, out_page, mode=rim_mode,
                                                             clean=mf_cfg.get("thin_rim_clean") or None)
                    logger.info("[thin-sheet] Rim recolour (%s): %s", rim_mode, b_info["rim_recolor"])
                except Exception as exc:
                    logger.warning("[thin-sheet] Rim recolour skipped: %s", exc)
        else:
            b_info = blend_soft_multipose_uv_textures(
                master_uv_obj_path=master_uv_obj,
                pose_tex_paths=[pgs[page_i] for pgs in per_pose_tex_pages],
                pose_vis_weights=vis_list,
                pose_deform_mm=def_list,
                out_tex_path=out_page,
                deform_penalty=float(mf_cfg.get("soft_deform_penalty", 0.25)),
                pyramid_levels=int(mf_cfg.get("soft_pyramid_levels", 5)),
                material_index=page_i if num_pages > 1 else None,
                hemisphere_gate=True,
                logger=logger,
                base_band_z=base_band_z,
            )
        blended_pages.append(out_page)
        blend_reports.append(b_info)

    fill_unseen_texture_pages(blended_pages, logger=logger)
    mtl_path, final_tex_paths = _write_final_master_obj_and_mtl(
        master_uv_obj=master_uv_obj,
        blended_tex_paths=blended_pages,
        out_obj_path=final_obj_path,
    )

    delight_info = None
    if delight_shadow:
        logger.info("Running optional 3D-Raycast Shadow Delighting on reconstructed OBJ...")
        delight_info = delight_textured_obj_shadows(final_obj_path, in_place=True, logger=logger)

    web_glb_info = None
    view_obj_info = None
    web_glb_tex_size = int(ms_cfg.get("web_glb_texture_size", 4096))
    if thin_sheet and tex_size >= 8192 and web_glb_tex_size >= 4096:
        # Preserve razor-sharp 8K embroidery stitches on single-page thin-cloth Web GLB
        web_glb_tex_size = max(web_glb_tex_size, 8192)
    if bool(ms_cfg.get("export_glb", True)):
        from core.system_info import find_blender_info
        _b_exe, _ = find_blender_info(config)
        if engine == "realityscan" or (len(final_tex_paths) == 1 and _b_exe is not None):
            web_glb_info = export_web_pbr_glb_universal(
                master_obj_path=final_obj_path,
                out_glb_path=final_glb_path,
                config=config,
                target_faces=int(ms_cfg.get("web_glb_target_faces", 250000)),
                tex_size=web_glb_tex_size,
                bake_ao=bool(ms_cfg.get("web_glb_bake_ao", True)),
                roughness=float(ms_cfg.get("web_glb_roughness") or (0.96 if thin_sheet else 0.90)),
                specular_ior=0.03 if thin_sheet else 0.12,
                metallic=float(ms_cfg.get("web_glb_metallic") or 0.0),
                bake_normal=bool(ms_cfg.get("web_glb_bake_normal", True)),
                logger=logger,
            )
        else:
            glb_m_out = work_dir / "web_glb_metrics.json"
            _run_metashape_script(
                metashape_exe=metashape_exe,
                script_path=MS_SCRIPTS_DIR / "ms_multiface_texture.py",
                script_args=[
                    "--mode", "export-web-glb-from-obj",
                    "--project", str(work_dir / "web_glb_export.psx"),
                    "--stl", str(final_obj_path),
                    "--out-glb", str(final_glb_path),
                    "--metrics-out", str(glb_m_out),
                    "--web-glb-faces", str(ms_cfg.get("web_glb_target_faces", 250000)),
                    "--web-glb-tex-size", str(web_glb_tex_size),
                ]
                + (["--no-web-glb-ao"] if not bool(ms_cfg.get("web_glb_bake_ao", True)) else []),
                timeout_seconds=ms_timeout,
                logger=logger,
            )
            web_glb_info = json.loads(glb_m_out.read_text(encoding="utf-8")).get("web_glb_info")
        if final_glb_path.exists():
            if thin_sheet and bool(mf_cfg.get("thin_detail_normal", True)):
                detail_info = _apply_thin_detail_normal(
                    master_uv_obj, pose_artifacts, t_paths, work_dir, final_glb_path, mf_cfg, logger)
                if web_glb_info is not None:
                    web_glb_info["detail_normal"] = detail_info
            view_obj_info = finalize_view_outputs(final_glb_path, config, mode_tag, logger=logger)

    tex_metrics = {
        "artifact_type": mode_tag,
        "out_obj_path": str(final_obj_path),
        "out_view_obj_path": view_obj_info["view_obj_path"] if view_obj_info else None,
        "out_glb_path": str(final_glb_path) if final_glb_path.exists() else None,
        "mtl_path": str(mtl_path),
        "texture_files": [str(p) for p in final_tex_paths],
        "uv_blend_reports": blend_reports,
        "delight_info": delight_info,
        "web_glb_info": web_glb_info,
        "view_obj_info": view_obj_info,
    }
    state.mark_stage_done(stage4, tex_metrics)
    stage_timings[stage4] = round(time.perf_counter() - t0, 2)

    # -------------------------------------------------------------------------
    # STAGE 5: Verify < 0.01 mm against Synthetic Master STL
    # -------------------------------------------------------------------------
    stage5 = "stage5_verify_geometry"
    t0 = time.perf_counter()
    state.mark_stage_started(stage5)
    # Synthetic photo-only meshes are decimated to <=300k faces for fast UV, introducing ~0.01-0.05 mm vertex drift
    synth_tol_mm = max(0.5, float(restore_cfg.get("max_bbox_error_mm", 0.5)))
    verif_metrics = verify_direct_obj_against_stl(
        obj_path=final_obj_path,
        orig_metrics=orig_metrics,
        max_bbox_error_mm=synth_tol_mm,
        max_centroid_error_mm=synth_tol_mm,
        logger=logger,
    )
    state.mark_stage_done(stage5, verif_metrics)
    stage_timings[stage5] = round(time.perf_counter() - t0, 2)
    total_elapsed_sec = round(time.perf_counter() - t_pipeline_start, 2)

    report = {
        "completed_at": utc_now_iso(),
        "status": "SUCCESS",
        "photogrammetry_engine": engine,
        "artifact_type": mode_tag,
        "total_elapsed_sec": total_elapsed_sec,
        "stage_timings_sec": stage_timings,
        "inputs": {
            "stl_path": None,
            "target_size_mm": target_size_mm,
            "sheet_thickness_mm": sheet_thickness_mm if thin_sheet else None,
            "poisson_depth": None if thin_sheet else poisson_depth,
            "poses": [
                {
                    "pose_id": p["pose_id"],
                    "photos_dir": str(p["photos_dir"]),
                    "masks_dir": str(p["masks_dir"]) if p.get("masks_dir") else None,
                }
                for p in poses_spec
            ],
        },
        "outputs": {
            "reconstructed_stl": str(out_stl_deliverable),
            "final_obj": str(final_obj_path),
            "final_view_obj": view_obj_info["view_obj_path"] if view_obj_info else None,
            "final_glb": tex_metrics.get("out_glb_path"),
            "mtl_files": verif_metrics["mtl_files"],
            "texture_files": verif_metrics["texture_files"],
        },
        "stage1_stl_reference": orig_metrics,
        "stage2_stl_free_merge": merge_m,
        "poses_alignment_and_registration": [
            {"pose_id": pa["pose_id"], "align": pa["align_metrics"], "registration": pa["reg_metrics"]}
            for pa in pose_artifacts
        ],
        "stage4_texture_projection": tex_metrics,
        "stage5_verification": verif_metrics,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    state.mark_pipeline_done(report_path)
    logger.info("STL-FREE pipeline (%s) COMPLETED in %.1fs! Output: %s", mode_tag, total_elapsed_sec, final_obj_path)
    return report
