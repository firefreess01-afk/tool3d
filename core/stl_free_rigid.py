"""STL-free texturing of a RIGID artifact (`photo-only-rigid`): no scan, geometry from the photos.

A rigid object keeps its shape when it is flipped, so every pose is one rigid scene once the
(moving) backdrop is masked out. The pipeline therefore needs no rim stitching, no TPS warp and no
multi-pose blending:

  1. Align ALL photos (all poses) in ONE Metashape chunk with strict masks and build one mesh
     from the depth maps. Fallback for >= 2 poses: per-pose chunks -> Align/Merge Chunks.
     One continuous pose (no flip) is aligned on its own.
  2. Similarity to mm: longest edge = the real size given by a person (no STL to measure),
     +Z toward pose 1's cameras (pose 1 = object standing as displayed).
  3. Silhouette audit of every camera against that mesh. Cameras that Metashape placed wrongly
     (common on turntables with repeated features) are dropped, and the mesh is rebuilt from the
     remaining cameras' depth maps so their ghost surfaces disappear.
  4. One shared UV on the master, ONE BuildTexture from all good cameras moved into mm space
     (same as `rigid-multiface`), eroded masks against background halo.
  5. OBJ + PNG + Web GLB + viewer OBJ, verification against the reconstructed STL.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from core.multiface_orchestrator import _PHOTO_EXTS, _write_final_master_obj_and_mtl, prepare_joint_rigid_pose
from core.obj_transform import verify_direct_obj_against_stl
from core.view_orient import finalize_view_outputs
from core.orchestrator import MS_SCRIPTS_DIR, _run_metashape_script
from core.real_qa import erode_masks_directory, fill_unseen_texture_pages, normalize_masks_for_metashape
from core.registration import _sample_mesh_to_pcd, decompose_similarity
from core.silhouette_qa import audit_all_cameras_iou
from core.state import PipelineState, setup_logger, utc_now_iso
from core.stl_free_merge import build_synthetic_master_from_joint_mesh
from core.stl_free_orchestrator import _try_chunk_merge_alignment, _try_joint_alignment
from core.stl_inspector import inspect_stl
from core.system_info import find_metashape_info, resolve_photogrammetry_engine

MODE_TAG = "photo-only-rigid"


def single_pose_spec(pose: dict[str, Any]) -> dict[str, Any]:
    """Joint-style spec for one continuous pose (no flip): its own photos/masks, one member set."""
    members = {
        ph.stem: pose["pose_id"]
        for ph in sorted(Path(pose["photos_dir"]).iterdir())
        if ph.is_file() and ph.suffix.lower() in _PHOTO_EXTS
    }
    return {
        "pose_id": "pose_joint",
        "photos_dir": Path(pose["photos_dir"]),
        "masks_dir": Path(pose["masks_dir"]) if pose.get("masks_dir") else None,
        "joint": False,
        "members": members,
    }


def select_rebuild_cameras(
    audit: dict[str, Any],
    cameras_json: Path,
    min_keep_ratio: float = 0.5,
    min_keep: int = 6,
) -> tuple[list[str], list[str]] | None:
    """Split aligned cameras into (good, bad) by the silhouette audit.

    Returns None when a rebuild is pointless (nothing flagged) or unsafe (too few good cameras
    left: then the mesh itself, not the cameras, is probably what is wrong)."""
    bad = set(audit.get("bad_cameras") or [])
    if not bad:
        return None
    cams = json.loads(Path(cameras_json).read_text(encoding="utf-8")).get("cameras", [])
    aligned = [
        str(c.get("label", ""))
        for c in cams
        if c.get("aligned") and c.get("enabled", True) and c.get("transform_c2w") is not None
    ]
    good = [lbl for lbl in aligned if lbl not in bad]
    flagged = [lbl for lbl in aligned if lbl in bad]
    if not flagged or len(good) < max(int(min_keep), int(np.ceil(min_keep_ratio * len(aligned)))):
        return None
    return good, flagged


def similarity_transform_json(T_ms_to_master: np.ndarray, stl_metrics: dict[str, Any], out_path: Path) -> Path:
    """Write the `--transform-json` that moves the chunk's cameras into master mm space."""
    s, R, t = decompose_similarity(T_ms_to_master)
    data = {
        "scale": float(s),
        "R": np.asarray(R).tolist(),
        "t": np.asarray(t).tolist(),
        "stl_bbox_min": stl_metrics.get("orig_bbox_min"),
        "stl_bbox_max": stl_metrics.get("orig_bbox_max"),
    }
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out_path


def _build_master(mesh_path: Path, joint: dict[str, Any], up_pose: str, out_dir: Path, target_size_mm: float,
                  mf_cfg: dict[str, Any], logger: Any, axes: np.ndarray | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return build_synthetic_master_from_joint_mesh(
        joint_mesh_path=mesh_path,
        cameras_json_path=joint["cameras_json"],
        up_camera_labels={s for s, p in joint["spec"]["members"].items() if p == up_pose},
        work_dir=out_dir,
        target_size_mm=target_size_mm,
        logger=logger,
        size_ref=str(mf_cfg.get("photo_only_rigid_size_ref", "overall")),
        smooth_iterations=int(mf_cfg.get("photo_only_rigid_smooth_iterations", 2)),
        fill_hole_mm=float(mf_cfg.get("photo_only_rigid_fill_hole_mm", 60.0)),
        frame="pca",
        axes=axes,
        max_faces=int(mf_cfg.get("photo_only_rigid_max_faces", 600000)),
    )


def _prepare_mannequin(mesh_path: Path, joint: dict[str, Any], work_dir: Path, logger: Any
                       ) -> tuple[Path, np.ndarray | None, dict[str, Any] | None]:
    """Upright axes, stand pole removed, mannequin cut faces flattened; on failure the mesh and the default frame are kept."""
    import open3d as o3d

    from core.mannequin_frame import cut_stand_pole, flatten_end_caps, upright_axes

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    axes = upright_axes(joint["cameras_json"], np.asarray(mesh.vertices).mean(axis=0))
    if axes is None:
        logger.warning("Mannequin: photos do not agree on a vertical -> default frame, stand kept.")
        return mesh_path, None, None
    mesh, pole = cut_stand_pole(mesh, axes, logger)
    flatten_end_caps(mesh, axes, logger)
    out = work_dir / "mesh_no_stand.ply"
    o3d.io.write_triangle_mesh(str(out), mesh, write_ascii=False)
    return out, axes, pole


def _consensus_mesh(mesh_path: Path, joint: dict[str, Any], work_dir: Path, metashape_exe: Path, timeout: int,
                    bad: list[str], logger: Any) -> tuple[Path, dict[str, Any]]:
    """Closed mesh from depth samples that photos agree on; on failure the mesh handed in is kept."""
    from core.depth_consensus import consensus_mesh

    depth_dir = work_dir / "depth_tiff"
    try:
        _run_metashape_script(
            metashape_exe=metashape_exe, script_path=MS_SCRIPTS_DIR / "ms_depth_export.py",
            script_args=["--project", str(joint["project_psx"]), "--out-dir", str(depth_dir),
                         *(["--exclude", *bad] if bad else [])],
            timeout_seconds=timeout, logger=logger)
        out = work_dir / "mesh_consensus.ply"
        info = consensus_mesh(depth_dir, Path(joint["cameras_json"]), mesh_path, out, logger=logger)
        if not 0.97 < info["size_ratio"] < 1.03:
            raise RuntimeError(f"size changed x{info['size_ratio']}")
        return out, info
    except Exception as exc:
        logger.warning("Consensus mesh skipped (%s)", exc)
        return mesh_path, {"error": str(exc)}
    finally:
        shutil.rmtree(depth_dir, ignore_errors=True)  # hundreds of MB, rebuilt from the project when needed


def _audit(master_stl: Path, T_ms_to_master: np.ndarray, cameras_json: Path, min_iou: float, logger: Any) -> dict[str, Any]:
    pts = np.asarray(_sample_mesh_to_pcd(master_stl, num_samples=50000, seed=42).points, dtype=np.float64)
    return audit_all_cameras_iou(
        stl_pts=pts,
        cameras_json_path=cameras_json,
        T_ms_to_stl=T_ms_to_master,
        min_camera_iou=min_iou,
        render_scale=0.15,
        logger=logger,
    )


def _retouch_texture(obj: Path, stl: Path, cameras_json: Path, T_path: Path, bad: list[str], mf_cfg: dict[str, Any],
                     logger: Any) -> dict[str, Any]:
    """Optional touch-ups on the finished pages, same keys as rigid-multiface: `rigid_unseen_min_cos` (surface photos
    only see at a grazing angle) and `rigid_detail_photos` (fine detail from named photos). Both off by default."""
    out: dict[str, Any] = {}
    poses = [{"cameras_json": cameras_json, "T_ms_to_stl_path": T_path, "exclude": bad}]
    if float(mf_cfg.get("rigid_unseen_min_cos", 0.0) or 0.0) > 0:
        from core.rigid_unseen_fix import fill_unpainted

        # pages are filled already: black is real shadow; colours come from surface facing the same way
        out["grazing"] = fill_unpainted(obj, stl, poses, mf_cfg, logger, black_is_unpainted=False, normal_mm=20.0)
    if mf_cfg.get("rigid_detail_photos"):
        from core.rigid_detail_photo import paint_detail

        out["detail_photos"] = paint_detail(obj, poses, list(mf_cfg["rigid_detail_photos"]),
                                            sigma_px=float(mf_cfg.get("rigid_detail_sigma_px", 5.0)), logger=logger)
    return out


def run_photo_only_rigid_pipeline(
    poses_spec: list[dict[str, Any]],
    out_dir: Path,
    config: dict[str, Any],
    work_dir: Path | None = None,
    out_name: str | None = None,
    target_size_mm: float = 420.0,
    delight_shadow: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Run `photo-only-rigid` end to end (see module docstring). `poses_spec`: 1..N poses."""
    if not poses_spec:
        raise ValueError(f"`{MODE_TAG}` needs at least one photo folder.")
    if len(poses_spec) >= 2 and any(not p.get("masks_dir") for p in poses_spec):
        raise ValueError(
            f"`{MODE_TAG}` with {len(poses_spec)} flipped poses needs masks for every pose: the backdrop "
            "moves with the turntable/flip and would tie the poses together wrongly."
        )
    if float(target_size_mm) <= 0:
        raise ValueError(f"`{MODE_TAG}` needs the real longest size of the artifact in mm (> 0).")

    out_dir = Path(out_dir).resolve()
    work_dir = Path(work_dir).resolve() if work_dir else (out_dir / "work")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(work_dir)
    t_start = time.perf_counter()
    timings: dict[str, float] = {}

    synth_stl = work_dir / "synthetic_master.stl"
    state = PipelineState.load_or_create(
        work_dir=work_dir,
        stl_path=synth_stl,
        photos_dir=poses_spec[0]["photos_dir"],
        out_dir=out_dir,
        masks_dir=poses_spec[0].get("masks_dir"),
        resume=resume,
    )
    ms_cfg = config.get("metashape", {})
    mf_cfg = dict(config.get("multiface", {}))
    reg_cfg = config.get("registration", {})
    restore_cfg = config.get("restore", {})

    engine, engine_exe = resolve_photogrammetry_engine(config)
    metashape_exe = engine_exe
    if engine != "metashape":
        ms_exe, _ = find_metashape_info(config)
        if ms_exe is None:
            raise RuntimeError(f"`{MODE_TAG}` needs Agisoft Metashape (RealityScan path not implemented).")
        logger.warning("%s runs on Metashape (engine=%s ignored for this mode).", MODE_TAG, engine)
        metashape_exe = ms_exe
    ms_timeout = int(ms_cfg.get("timeout_seconds", 7200))
    erode_px = min(int(ms_cfg.get("mask_erode_px", 8)), int(mf_cfg.get("photo_only_rigid_mask_erode_px", 8)))
    tex_size = int(ms_cfg.get("texture_size", 8192))
    page_count = int(mf_cfg.get("shared_uv_pages", 1))
    depth_downscale = int(mf_cfg.get("photo_only_rigid_depth_downscale", mf_cfg.get("photo_only_depth_downscale", 2)))
    face_count = str(mf_cfg.get("photo_only_rigid_face_count", mf_cfg.get("photo_only_face_count", "high")))
    min_cam_iou = float(mf_cfg.get("photo_only_rigid_min_camera_iou", reg_cfg.get("min_camera_iou", 0.76)))
    # joint acceptance: each pose must keep this share of its photos aligned
    mf_cfg["photo_only_joint_min_ratio"] = float(mf_cfg.get("photo_only_rigid_min_pose_ratio", 0.5))

    logger.info("======================================================================")
    logger.info("stl-tex-harness STL-FREE RIGID | type=%s | poses=%d | size=%.1f mm | resume=%s",
                MODE_TAG, len(poses_spec), target_size_mm, resume)
    for p in poses_spec:
        logger.info("  %s -> photos=%s | masks=%s", p["pose_id"], p["photos_dir"], p.get("masks_dir"))
    logger.info("======================================================================")

    # ------------------------------------------------------------------ STAGE 1: one-chunk alignment
    t0 = time.perf_counter()
    for p in poses_spec:
        if p.get("masks_dir"):
            p["masks_dir"] = normalize_masks_for_metashape(
                photos_dir=p["photos_dir"], masks_dir=p["masks_dir"],
                out_dir=work_dir / p["pose_id"] / "masks_aligned_raw", logger=logger,
            )
    joint: dict[str, Any] | None
    jspec = single_pose_spec(poses_spec[0]) if len(poses_spec) == 1 else prepare_joint_rigid_pose(poses_spec, work_dir)
    if jspec is not None and jspec.get("masks_dir"):
        jspec["no_volumetric_masks"] = not bool(mf_cfg.get("photo_only_rigid_volumetric_masks", True))
        if bool(mf_cfg.get("photo_only_rigid_turntable_dots", False)):
            from core.align_masks import build_dot_match_masks

            jspec["match_masks_dir"] = build_dot_match_masks(jspec, work_dir / "masks_match", logger=logger)
    joint = None
    if len(poses_spec) > 1 and bool(mf_cfg.get("photo_only_rigid_dots_per_pose", False)):
        from core.pose_dots_align import align_poses_with_dots

        joint = align_poses_with_dots(poses_spec, work_dir, metashape_exe, config, mf_cfg, target_size_mm,
                                      depth_downscale, face_count, ms_timeout, state, resume, logger)
    if joint is not None:
        pass
    elif len(poses_spec) == 1:
        joint = _try_joint_alignment(
            poses_spec, work_dir, metashape_exe, ms_cfg, mf_cfg, depth_downscale, face_count,
            ms_timeout, state, resume, logger, jspec=jspec,
        )
    else:
        joint = _try_joint_alignment(
            poses_spec, work_dir, metashape_exe, ms_cfg, mf_cfg, depth_downscale, face_count,
            ms_timeout, state, resume, logger, jspec=jspec,
        ) if jspec is not None else None
        if joint is None and bool(mf_cfg.get("photo_only_rigid_chunk_fallback", True)):
            logger.info("Joint alignment failed -> trying per-pose chunks + Align/Merge Chunks.")
            joint = _try_chunk_merge_alignment(
                poses_spec, work_dir, metashape_exe, ms_cfg, mf_cfg, depth_downscale, face_count,
                ms_timeout, state, resume, logger,
            )
    if joint is None:
        raise RuntimeError(
            "Không ghép được các mặt chụp thành một khối (align chung và Align Chunks đều thất bại). "
            "Hiện vật cần có chi tiết không lặp lại nhìn thấy được giữa các lần lật (hoặc dán marker), "
            "và mask phải sạch nền."
        )
    timings["stage1_align"] = round(time.perf_counter() - t0, 2)
    up_pose = poses_spec[0]["pose_id"]

    # ------------------------------------------------- STAGE 2: master in mm + camera audit + rebuild
    t0 = time.perf_counter()
    s2 = "stage2_rigid_master"
    if resume and state.is_stage_done(s2) and synth_stl.exists():
        master_m = state.get_stage_metrics(s2)
        logger.info("[RESUME] Skipping %s", s2)
    else:
        state.mark_stage_started(s2)
        master_m: dict[str, Any] = {}
        final_mesh = Path(joint["mesh_obj"])
        split = None
        if bool(mf_cfg.get("photo_only_rigid_rebuild_without_bad", True)):
            # Misplaced cameras add a ghost copy to the joint mesh, so judge them by a voting visual
            # hull of the masks (independent of that mesh); without masks fall back to the mesh audit.
            cons = None
            try:
                import open3d as o3d

                from core.camera_consensus import consensus_camera_filter

                bbox_pts = np.asarray(o3d.io.read_triangle_mesh(str(joint["mesh_obj"])).vertices)
                cons = consensus_camera_filter(
                    joint["cameras_json"], bbox_pts,
                    min_reject=float(mf_cfg.get("photo_only_rigid_consensus_reject", 0.12)),
                    hull_out=work_dir / "consensus_hull.npz", logger=logger,
                )
            except Exception as exc:
                logger.warning("Camera consensus skipped (%s)", exc)
            if cons and cons.get("per_camera_reject"):
                master_m["camera_consensus"] = cons
                split = select_rebuild_cameras({"bad_cameras": cons["bad"]}, joint["cameras_json"],
                                               min_keep_ratio=float(mf_cfg.get("photo_only_rigid_rebuild_min_keep", 0.3)))
            else:
                pass1_dir = work_dir / "master_pass1"
                m1 = _build_master(Path(joint["mesh_obj"]), joint, up_pose, pass1_dir, target_size_mm, mf_cfg, logger)
                audit1 = _audit(Path(m1["synthetic_stl_path"]), np.load(m1["T_pose1_to_master_path"]),
                                joint["cameras_json"], min_cam_iou, logger)
                master_m["pass1"] = {"audit_median_iou": audit1.get("median_iou"), "bad_cameras": audit1.get("bad_cameras", [])}
                split = select_rebuild_cameras(audit1, joint["cameras_json"],
                                               min_keep_ratio=float(mf_cfg.get("photo_only_rigid_rebuild_min_keep", 0.3)))
        if joint.get("outline_mesh"):
            split = None  # mesh made of the outlines themselves: nothing to rebuild from depth maps
        if split is not None:
            good, flagged = split
            logger.info("Rebuilding mesh without %d misplaced cameras (%d kept): %s",
                        len(flagged), len(good), ", ".join(flagged[:12]) + (" ..." if len(flagged) > 12 else ""))
            rb_dir = Path(joint["work_dir"]) / "clean_mesh"
            rb_dir.mkdir(parents=True, exist_ok=True)
            mem_json = rb_dir / "members.json"
            mem_json.write_text(json.dumps({lbl: "clean" for lbl in good}, indent=1), encoding="utf-8")
            masks_dirs = joint["spec"].get("masks_dirs") or [joint["spec"].get("masks_dir")]
            try:
                _run_metashape_script(
                    metashape_exe=metashape_exe,
                    script_path=MS_SCRIPTS_DIR / "ms_pose_models.py",
                    script_args=[
                        "--project", str(joint["project_psx"]),
                        "--members-json", str(mem_json),
                        "--out-dir", str(rb_dir),
                        "--metrics-out", str(rb_dir / "ms_clean_mesh_metrics.json"),
                        "--masks-dirs", *[str(m) for m in masks_dirs if m],
                        "--depth-downscale", str(depth_downscale),
                        "--face-count", face_count,
                    ],
                    timeout_seconds=ms_timeout,
                    logger=logger,
                )
                if (rb_dir / "model_clean.obj").exists():
                    final_mesh = rb_dir / "model_clean.obj"
                    master_m["rebuild"] = {"excluded_cameras": flagged, "kept_cameras": len(good)}
            except Exception as exc:
                logger.warning("Clean mesh rebuild failed (%s) -> keeping the full mesh.", exc)
                master_m["rebuild"] = {"error": str(exc)}
        hull_path = (master_m.get("camera_consensus") or {}).get("hull_path")
        if hull_path and bool(mf_cfg.get("photo_only_rigid_hull_trim", True)) and not joint.get("outline_mesh"):
            # Cameras misplaced along their viewing ray pass the silhouette test but still add a
            # ghost surface from their depth maps: cut everything outside the consensus hull.
            try:
                from core.camera_consensus import trim_mesh_to_hull

                trimmed = work_dir / "mesh_hull_trimmed.ply"
                master_m["hull_trim"] = trim_mesh_to_hull(
                    final_mesh, Path(hull_path), trimmed,
                    dilate_voxels=int(mf_cfg.get("photo_only_rigid_hull_trim_dilate", 2)), logger=logger,
                )
                final_mesh = trimmed
            except Exception as exc:
                logger.warning("Hull trim skipped (%s)", exc)
        if bool(mf_cfg.get("photo_only_rigid_consensus_mesh", False)):
            final_mesh, master_m["consensus_mesh"] = _consensus_mesh(final_mesh, joint, work_dir, metashape_exe, ms_timeout,
                                                                    (master_m.get("camera_consensus") or {}).get("bad") or [], logger)
        cavity = float(mf_cfg.get("photo_only_rigid_cavity_smooth", 0.0) or 0.0)
        if cavity > 0 and hull_path:
            try:
                import open3d as o3d

                from core.cavity_smooth import smooth_cavity

                cav_mesh = o3d.io.read_triangle_mesh(str(final_mesh))
                pts_npy = work_dir / "mesh_consensus.npy"
                trusted = np.load(str(pts_npy)) if final_mesh == pts_npy.with_suffix(".ply") else None
                master_m["cavity_smooth"] = smooth_cavity(cav_mesh, Path(hull_path), cavity, logger, trusted=trusted)
                final_mesh = work_dir / "mesh_cavity_smooth.ply"
                o3d.io.write_triangle_mesh(str(final_mesh), cav_mesh, write_ascii=False)
            except Exception as exc:
                logger.warning("Cavity smoothing skipped (%s)", exc)
        axes = None
        if bool(mf_cfg.get("photo_only_rigid_mannequin", False)):
            final_mesh, axes, master_m["stand_pole"] = _prepare_mannequin(final_mesh, joint, work_dir, logger)
        elif bool(mf_cfg.get("photo_only_rigid_upright", False)):
            import open3d as o3d

            from core.mannequin_frame import upright_axes

            center = np.asarray(o3d.io.read_triangle_mesh(str(final_mesh)).vertices).mean(axis=0)
            axes = upright_axes(joint["cameras_json"], center,
                                labels={s for s, p in joint["spec"]["members"].items() if p == up_pose})
            logger.info("Upright frame from the photos of %s: %s", up_pose, "ok" if axes is not None else "undetermined, default frame")
        m2 = _build_master(final_mesh, joint, up_pose, work_dir, target_size_mm, mf_cfg, logger, axes=axes)
        master_m.update(m2)
        master_m["mesh_source"] = str(final_mesh)
        master_m["alignment_detail"] = joint["detail"]
        state.mark_stage_done(s2, master_m)
    timings[s2] = round(time.perf_counter() - t0, 2)

    T_ms_to_master = np.load(master_m["T_pose1_to_master_path"])
    np.save(str(work_dir / "T_ms_to_stl.npy"), T_ms_to_master)
    orig_metrics = inspect_stl(synth_stl, logger=logger)
    audit = _audit(synth_stl, T_ms_to_master, joint["cameras_json"], min_cam_iou, logger)
    cons_bad = (master_m.get("camera_consensus") or {}).get("bad") or []
    if cons_bad:
        audit["consensus_bad_cameras"] = list(cons_bad)
        audit["bad_cameras"] = sorted(set(audit.get("bad_cameras", [])) | set(cons_bad))
    if bool(mf_cfg.get("photo_only_rigid_soft_reject", False)):
        # Mosaic favours the closest photo, even an out-of-focus one: engraved text fades there
        from core.photo_sharpness import coverage_safe_soft_cameras, score_cameras

        cams = json.loads(Path(joint["cameras_json"]).read_text(encoding="utf-8"))["cameras"]
        soft, soft_info = coverage_safe_soft_cameras(
            synth_stl, joint["cameras_json"], T_ms_to_master, score_cameras([c for c in cams if c.get("aligned")]),
            ratio=float(mf_cfg.get("rigid_soft_camera_ratio", 0.5)),
            min_sharp_views=int(mf_cfg.get("rigid_soft_camera_min_sharp_views", 2)), exclude=audit.get("bad_cameras", []))
        audit["soft_cameras"] = {"dropped": soft, **soft_info}
        audit["bad_cameras"] = sorted(set(audit.get("bad_cameras", [])) | set(soft))
        logger.info("Soft photos kept out of the texture: %s", ", ".join(soft) or "none")
    audit["allow_bulk_disable"] = True  # the script still keeps >= 6 cameras
    cam_iou_json = work_dir / "camera_iou.json"
    cam_iou_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    med = audit.get("median_iou")
    if med is not None and med < float(mf_cfg.get("photo_only_rigid_warn_median_iou", 0.8)):
        logger.warning("Median silhouette IoU %.3f is low: the reconstruction or alignment may be off.", med)

    base_stem = Path(out_name).stem if out_name else out_dir.name.replace("output_", "")
    if base_stem.endswith("_textured"):
        base_stem = base_stem[: -len("_textured")]
    out_stl = out_dir / f"{base_stem}_reconstructed.stl"
    shutil.copy2(synth_stl, out_stl)

    # ------------------------------------------------------------------ STAGE 2B: shared UV
    t0 = time.perf_counter()
    master_uv_obj = work_dir / "master_with_uv.obj"
    uv_stage = "stage2b_build_master_uv"
    if resume and state.is_stage_done(uv_stage) and master_uv_obj.exists():
        logger.info("[RESUME] Skipping %s", uv_stage)
    else:
        state.mark_stage_started(uv_stage)
        uv_m_path = work_dir / "master_uv_metrics.json"
        _run_metashape_script(
            metashape_exe=metashape_exe,
            script_path=MS_SCRIPTS_DIR / "ms_multiface_texture.py",
            script_args=[
                "--mode", "build-master-uv",
                "--project", str(work_dir / "master_uv.psx"),
                "--stl", str(synth_stl),
                "--out-obj", str(master_uv_obj),
                "--metrics-out", str(uv_m_path),
                "--texture-size", str(tex_size),
                "--page-count", str(page_count),
                "--mapping-mode", str(ms_cfg.get("uv_mapping_mode", "GenericMapping")),
                "--max-uv-faces", str(int(mf_cfg.get("photo_only_rigid_max_uv_faces", 300000))),
            ],
            timeout_seconds=ms_timeout,
            logger=logger,
        )
        state.mark_stage_done(uv_stage, json.loads(uv_m_path.read_text(encoding="utf-8")))
    timings[uv_stage] = round(time.perf_counter() - t0, 2)

    # ------------------------------------------------------------------ STAGE 4: one BuildTexture
    t0 = time.perf_counter()
    stage4 = "stage4_texture_and_export"
    state.mark_stage_started(stage4)
    eroded_dir = None
    if erode_px > 0:
        src_dirs = [d for d in (joint["spec"].get("masks_dirs") or [joint["spec"].get("masks_dir")]) if d]
        if src_dirs:
            eroded_dir = work_dir / "masks_eroded"
            if not eroded_dir.exists() or not any(eroded_dir.glob("*")):
                for src in src_dirs:  # labels are unique across poses -> one shared folder
                    erode_masks_directory(src, eroded_dir, erode_px=erode_px, logger=logger)
                if master_m.get("stand_pole"):
                    from core.mannequin_frame import mask_out_pole

                    n_pole = mask_out_pole(eroded_dir, joint["cameras_json"], master_m["stand_pole"])
                    logger.info("Mannequin stand: pole blacked out in %d texture masks.", n_pole)
    tf_json = similarity_transform_json(T_ms_to_master, orig_metrics, work_dir / "T_ms_to_master.json")
    tex_obj = work_dir / "tex_rigid.obj"
    tex_m_path = work_dir / "ms_rigid_tex_metrics.json"
    args = [
        "--mode", "project-shared-uv",
        "--project", str(joint["project_psx"]),
        "--stl", str(master_uv_obj),
        "--out-obj", str(tex_obj),
        "--metrics-out", str(tex_m_path),
        "--texture-size", str(tex_size),
        "--blending-mode", str(ms_cfg.get("blending_mode", "MosaicBlending")),
        "--texture-format", "PNG",
        "--transform-json", str(tf_json),
        "--disable-cameras-json", str(cam_iou_json),
    ]
    if bool(ms_cfg.get("calibrate_colors", False)):
        args.append("--calibrate-colors")
    if eroded_dir is not None:
        args.extend(["--eroded-masks-dir", str(eroded_dir)])
    _run_metashape_script(
        metashape_exe=metashape_exe,
        script_path=MS_SCRIPTS_DIR / "ms_multiface_texture.py",
        script_args=args,
        timeout_seconds=ms_timeout,
        logger=logger,
    )
    tex_m = json.loads(tex_m_path.read_text(encoding="utf-8"))
    tex_pages = [Path(x) for x in tex_m.get("texture_files", [])]
    if not tex_pages:
        raise RuntimeError("BuildTexture produced no texture page.")
    fill_stats = fill_unseen_texture_pages(tex_pages, logger=logger)

    final_obj_name = out_name if out_name else f"{base_stem}_textured.obj"
    if not final_obj_name.lower().endswith(".obj"):
        final_obj_name += ".obj"
    final_obj = out_dir / final_obj_name
    final_glb = out_dir / f"{final_obj.stem}.glb"
    mtl_path, final_tex = _write_final_master_obj_and_mtl(
        master_uv_obj=master_uv_obj, blended_tex_paths=tex_pages, out_obj_path=final_obj
    )
    retouch = _retouch_texture(final_obj, synth_stl, joint["cameras_json"], work_dir / "T_ms_to_stl.npy",
                               audit.get("bad_cameras", []), mf_cfg, logger)

    delight_info = None
    if delight_shadow:
        from core.texture_delight import delight_textured_obj_shadows

        delight_info = delight_textured_obj_shadows(final_obj, in_place=True, logger=logger)

    web_glb_info = None
    view_obj_info = None
    if bool(ms_cfg.get("export_glb", True)):
        from core.engine_shared import export_web_pbr_glb_universal
        from core.system_info import find_blender_info

        web_tex = int(ms_cfg.get("web_glb_texture_size", 4096))
        b_exe, _ = find_blender_info(config)
        if len(final_tex) == 1 and b_exe is not None:
            web_glb_info = export_web_pbr_glb_universal(
                master_obj_path=final_obj,
                out_glb_path=final_glb,
                config=config,
                target_faces=int(ms_cfg.get("web_glb_target_faces", 250000)),
                tex_size=web_tex,
                bake_ao=bool(ms_cfg.get("web_glb_bake_ao", True)),
                roughness=float(ms_cfg.get("web_glb_roughness") or 0.75),
                metallic=float(ms_cfg.get("web_glb_metallic") or 0.0),
                metal_mask=bool(ms_cfg.get("web_glb_metal_mask", False)),
                specular_ior=0.25 if ms_cfg.get("web_glb_specular") is None else float(ms_cfg["web_glb_specular"]),
                bake_normal=bool(ms_cfg.get("web_glb_bake_normal", True)),
                normal_size=int(ms_cfg.get("web_glb_normal_size") or 0),
                logger=logger,
            )
        else:
            glb_m = work_dir / "web_glb_metrics.json"
            _run_metashape_script(
                metashape_exe=metashape_exe,
                script_path=MS_SCRIPTS_DIR / "ms_multiface_texture.py",
                script_args=[
                    "--mode", "export-web-glb-from-obj",
                    "--project", str(work_dir / "web_glb_export.psx"),
                    "--stl", str(final_obj),
                    "--out-glb", str(final_glb),
                    "--metrics-out", str(glb_m),
                    "--web-glb-faces", str(ms_cfg.get("web_glb_target_faces", 250000)),
                    "--web-glb-tex-size", str(web_tex),
                ] + (["--no-web-glb-ao"] if not bool(ms_cfg.get("web_glb_bake_ao", True)) else []),
                timeout_seconds=ms_timeout,
                logger=logger,
            )
            web_glb_info = json.loads(glb_m.read_text(encoding="utf-8")).get("web_glb_info")
        if final_glb.exists():
            view_obj_info = finalize_view_outputs(final_glb, config, MODE_TAG, logger=logger)

    tex_metrics = {
        "artifact_type": MODE_TAG,
        "out_obj_path": str(final_obj),
        "out_glb_path": str(final_glb) if final_glb.exists() else None,
        "out_view_obj_path": view_obj_info["view_obj_path"] if view_obj_info else None,
        "mtl_path": str(mtl_path),
        "texture_files": [str(p) for p in final_tex],
        "cameras_disabled": len(audit.get("bad_cameras", [])),
        "dominant_fill_stats": fill_stats,
        "retouch": retouch,
        "delight_info": delight_info,
        "web_glb_info": web_glb_info,
    }
    state.mark_stage_done(stage4, tex_metrics)
    timings[stage4] = round(time.perf_counter() - t0, 2)

    # ------------------------------------------------------------------ STAGE 5: verify
    stage5 = "stage5_verify_geometry"
    state.mark_stage_started(stage5)
    tol = max(0.5, float(restore_cfg.get("max_bbox_error_mm", 0.5)))
    verif = verify_direct_obj_against_stl(
        obj_path=final_obj, orig_metrics=orig_metrics, max_bbox_error_mm=tol, max_centroid_error_mm=tol, logger=logger
    )
    state.mark_stage_done(stage5, verif)
    total = round(time.perf_counter() - t_start, 2)

    # A mesh that fills barely half of the masks is a failed reconstruction, not a finished one
    status = "SUCCESS"
    if med is not None and med < float(mf_cfg.get("photo_only_rigid_fail_median_iou", 0.6)):
        status = "NEEDS_REVIEW"
        logger.error("CHƯA ĐẠT: model chỉ khớp %.0f%% viền ảnh (IoU trung vị), hiện vật dựng thiếu hoặc ghép ảnh sai. "
                     "Không dùng bản này; xem lại cách ghép ảnh.", 100.0 * med)
    report = {
        "completed_at": utc_now_iso(),
        "status": status,
        "photogrammetry_engine": "metashape",
        "artifact_type": MODE_TAG,
        "total_elapsed_sec": total,
        "stage_timings_sec": timings,
        "inputs": {
            "stl_path": None,
            "target_size_mm": target_size_mm,
            "size_ref": str(mf_cfg.get("photo_only_rigid_size_ref", "overall")),
            "poses": [
                {"pose_id": p["pose_id"], "photos_dir": str(p["photos_dir"]),
                 "masks_dir": str(p["masks_dir"]) if p.get("masks_dir") else None}
                for p in poses_spec
            ],
        },
        "outputs": {
            "reconstructed_stl": str(out_stl),
            "final_obj": str(final_obj),
            "final_view_obj": tex_metrics["out_view_obj_path"],
            "final_glb": tex_metrics["out_glb_path"],
            "mtl_files": verif.get("mtl_files"),
            "texture_files": verif.get("texture_files"),
        },
        "alignment": {"detail": joint["detail"], "metrics": joint.get("align_metrics")},
        "stage2_rigid_master": master_m,
        "silhouette_audit": {k: audit.get(k) for k in ("audited_cameras", "median_iou", "min_iou", "bad_cameras", "soft_cameras")},
        "stage1_stl_reference": orig_metrics,
        "stage4_texture_projection": tex_metrics,
        "stage5_verification": verif,
    }
    from core.agisoft_export import export_agisoft_project

    report["agisoft_project"] = export_agisoft_project(
        out_dir, config, report=report, metashape_exe=metashape_exe, logger=logger
    )
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    state.mark_pipeline_done(report_path)
    logger.info("STL-FREE RIGID pipeline COMPLETED in %.1fs! Output: %s", total, final_obj)
    return report
