"""5-stage pipeline orchestrator: Agisoft Metashape + CloudCompare + Silhouette/Real QA + AI Agent.

Default High-Speed & High-Precision Mode (`use_tie_points_mode: true`):
  Stage 1: Read-only STL inspection (record mm BBox & surface centroid)
  Stage 2: Metashape Align Photos -> export clean Tie Points PLY + calibrated cameras JSON
           (skips slow Build Depth Maps / Build Rough Mesh!)
  Stage 3: Direct STL <-> Tie Points Global 3D + 2D Silhouette IoU anti-flip lock +
           CloudCompare CLI / Trimmed Cloud-to-Mesh ICP + per-camera IoU audit +
           6-view QA overlay + optional VLM QA / HITL fallback
  Stage 4: Erode masks -> Metashape transforms cameras rigidly into exact STL mm space,
           disables low-IoU cameras, imports original `.stl` directly, builds UV & Texture,
           exports `.obj` (exact mm) + optional `.glb` (meters)
  Stage 5: Verify `< 0.01 mm` exact match against original STL + fill unseen texture pixels +
           Quantitative Real-Photo QA ("Đo thật": IoU, pixel shift, color MAE) + report.json

Fallback Rough-Mesh Mode (`--use-rough-mesh` or `use_tie_points_mode: false`):
  Preserves full Build Depth Maps -> rough_mesh.obj -> STL-to-Rough registration ->
  Metashape texture -> text-level OBJ inverse transform workflow.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from core.cloudcompare import find_cloudcompare, run_cloudcompare_hitl
from core.hitl_picker import run_hitl_picker
from core.obj_transform import restore_obj_coordinates, verify_direct_obj_against_stl
from core.realityscan import rs_align_and_rough, rs_project_texture_single
from core.real_qa import (
    erode_masks_directory,
    fill_unseen_texture_pages,
    normalize_masks_for_metashape,
    run_real_photo_qa,
)
from core.registration import (
    decompose_similarity,
    refine_from_manual_transform,
    register_stl_to_rough,
    register_stl_to_tie_points,
)
from core.renderer import (
    render_registration_overlay,
    render_textured_check,
    render_tiepoints_overlay,
)
from core.state import PipelineState, setup_logger, utc_now_iso
from core.stl_inspector import inspect_stl
from core.system_info import find_metashape_info, resolve_photogrammetry_engine
from core.vlm_qa import evaluate_registration_qa, evaluate_texture_qa

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MS_SCRIPTS_DIR = PROJECT_ROOT / "metashape_scripts"


def _run_metashape_script(
    metashape_exe: Path,
    script_path: Path,
    script_args: list[str],
    timeout_seconds: int,
    logger: logging.Logger,
) -> None:
    if not metashape_exe.exists():
        raise FileNotFoundError(
            f"Metashape executable not found at: {metashape_exe}. "
            "Update `metashape.executable` in config.yaml."
        )
    cmd = [str(metashape_exe), "-r", str(script_path), *script_args]
    logger.info("Executing Metashape subprocess: %s", script_path.name)

    # Track --metrics-out mtime before launch so we can safely distinguish a post-exit
    # Windows GPU-driver teardown crash (e.g. 0xC0000005 after main() wrote valid metrics)
    # from an actual script failure.
    metrics_out_path: Path | None = None
    for i, tok in enumerate(script_args):
        if tok == "--metrics-out" and i + 1 < len(script_args):
            metrics_out_path = Path(script_args[i + 1])
            break
    prev_mtime = metrics_out_path.stat().st_mtime if (metrics_out_path and metrics_out_path.exists()) else -1.0

    # Stream Metashape stdout/stderr live so Control Panel progress & logs update in real time!
    import threading
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    output_lines: list[str] = []
    timed_out = False

    def _watch_timeout() -> None:
        nonlocal timed_out
        if timeout_seconds > 0:
            try:
                proc.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    proc.kill()
                except Exception:
                    pass

    watcher = threading.Thread(target=_watch_timeout, daemon=True)
    watcher.start()

    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\r\n")
        if not line.strip():
            continue
        output_lines.append(line)
        if "[MS ERROR]" in line or "Warning:" in line or "Error:" in line:
            logger.warning("[Metashape] %s", line)
        else:
            logger.info("[Metashape] %s", line)

    rc = proc.wait()
    watcher.join(timeout=1.0)
    if timed_out:
        raise subprocess.TimeoutExpired(cmd, timeout_seconds, output="\n".join(output_lines[-40:]))

    combined_out = "\n".join(output_lines)
    if rc != 0:
        has_ms_error = "[MS ERROR]" in combined_out
        if (
            not has_ms_error
            and metrics_out_path is not None
            and metrics_out_path.exists()
            and metrics_out_path.stat().st_mtime > prev_mtime
        ):
            try:
                json.loads(metrics_out_path.read_text(encoding="utf-8"))
                logger.warning(
                    "Metashape %s exited with post-completion teardown code %d after writing valid metrics JSON (%s); continuing.",
                    script_path.name,
                    rc,
                    metrics_out_path.name,
                )
                return
            except Exception:
                pass
        raise RuntimeError(
            f"Metashape script {script_path.name} exited with code {rc}."
        )


def run_pipeline(
    stl_path: Path,
    photos_dir: Path,
    out_dir: Path,
    config: dict[str, Any],
    work_dir: Path | None = None,
    masks_dir: Path | None = None,
    out_name: str | None = None,
    resume: bool = False,
    use_vlm: bool | None = None,
    texture_qa: bool | None = None,
    use_rough_mesh: bool | None = None,
    hitl_tool: str | None = None,
    force_hitl: bool = False,
    allow_hitl: bool = True,
) -> dict[str, Any]:
    """Execute the full 5-stage stl-tex-harness pipeline."""
    stl_path = Path(stl_path).resolve()
    photos_dir = Path(photos_dir).resolve()
    out_dir = Path(out_dir).resolve()
    work_dir = Path(work_dir).resolve() if work_dir else (out_dir / "work")
    masks_dir = Path(masks_dir).resolve() if masks_dir else None

    if not stl_path.exists():
        raise FileNotFoundError(f"Input STL not found: {stl_path}")
    if not photos_dir.exists() or not photos_dir.is_dir():
        raise FileNotFoundError(f"Photos directory not found: {photos_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(work_dir)
    state = PipelineState.load_or_create(
        work_dir=work_dir,
        stl_path=stl_path,
        photos_dir=photos_dir,
        out_dir=out_dir,
        masks_dir=masks_dir,
        resume=resume,
    )

    ms_cfg = config.get("metashape", {})
    reg_cfg = config.get("registration", {})
    qa_cfg = config.get("qa", {})
    restore_cfg = config.get("restore", {})

    engine, engine_exe = resolve_photogrammetry_engine(config)
    metashape_exe = engine_exe
    ms_timeout = int(
        config.get("realityscan", {}).get("timeout_seconds", ms_cfg.get("timeout_seconds", 7200))
        if engine == "realityscan"
        else ms_cfg.get("timeout_seconds", 7200)
    )
    tie_points_mode = (
        not bool(use_rough_mesh)
        if use_rough_mesh is not None
        else bool(ms_cfg.get("use_tie_points_mode", True))
    )
    vlm_enabled = bool(qa_cfg.get("enable_vlm", False)) if use_vlm is None else bool(use_vlm)
    tex_qa_enabled = (
        bool(qa_cfg.get("enable_texture_qa", False)) if texture_qa is None else bool(texture_qa)
    )
    real_qa_enabled = bool(qa_cfg.get("enable_real_photo_qa", True))
    render_w = int(qa_cfg.get("render_width", 640))
    render_h = int(qa_cfg.get("render_height", 480))

    logger.info("======================================================================")
    logger.info(
        "stl-tex-harness started | engine=%s | mode=%s | resume=%s | vlm=%s",
        engine.upper(),
        "TIE_POINTS_DIRECT" if tie_points_mode else "ROUGH_MESH",
        resume,
        vlm_enabled,
    )
    logger.info("STL:    %s", stl_path)
    logger.info("Photos: %s", photos_dir)
    if masks_dir:
        logger.info("Masks:  %s", masks_dir)
        masks_dir = normalize_masks_for_metashape(
            photos_dir=photos_dir,
            masks_dir=masks_dir,
            out_dir=work_dir / "masks_aligned_raw",
            logger=logger,
        )
    logger.info("Work:   %s", work_dir)
    logger.info("Output: %s", out_dir)
    logger.info("======================================================================")

    # -------------------------------------------------------------------------
    # STAGE 1: Read-only inspection of standard STL
    # -------------------------------------------------------------------------
    stage1 = "stage1_inspect_stl"
    if resume and state.is_stage_done(stage1) and state.get_stage_metrics(stage1):
        orig_metrics = state.get_stage_metrics(stage1)
        logger.info("[RESUME] Skipping %s (already completed).", stage1)
    else:
        state.mark_stage_started(stage1)
        try:
            orig_metrics = inspect_stl(stl_path, logger=logger)
            state.mark_stage_done(stage1, orig_metrics)
        except Exception as exc:
            state.mark_stage_failed(stage1, str(exc))
            raise

    # -------------------------------------------------------------------------
    # STAGE 2: Align Photos (+ Tie Points & Cameras; optional Rough Mesh)
    # -------------------------------------------------------------------------
    stage2 = "stage2_metashape_align"
    project_psx = work_dir / ("project.rsproj" if engine == "realityscan" else "project.psx")
    tie_points_ply = work_dir / "tie_points.ply"
    cameras_json = work_dir / "cameras.json"
    rough_mesh_obj = work_dir / "rough_mesh.obj"
    ms_align_metrics_path = work_dir / "ms_align_metrics.json"

    stage2_artifacts_ok = (
        project_psx.exists()
        and (
            (tie_points_mode and tie_points_ply.exists() and cameras_json.exists())
            or ((not tie_points_mode) and rough_mesh_obj.exists())
        )
    )

    if resume and state.is_stage_done(stage2) and stage2_artifacts_ok:
        align_metrics = state.get_stage_metrics(stage2)
        logger.info("[RESUME] Skipping %s (%s & alignment outputs exist).", stage2, project_psx.name)
    else:
        state.mark_stage_started(stage2)
        try:
            if engine == "realityscan":
                align_metrics = rs_align_and_rough(
                    rs_exe=engine_exe,
                    photos_dir=photos_dir,
                    project_out=project_psx,
                    tie_points_out=tie_points_ply,
                    cameras_out=cameras_json,
                    metrics_out=ms_align_metrics_path,
                    config=config,
                    masks_dir=masks_dir,
                    build_rough_mesh=not tie_points_mode,
                    rough_out=rough_mesh_obj if not tie_points_mode else None,
                    logger=logger,
                )
            else:
                args = [
                    "--photos", str(photos_dir),
                    "--project", str(project_psx),
                    "--tie-points-out", str(tie_points_ply),
                    "--cameras-out", str(cameras_json),
                    "--metrics-out", str(ms_align_metrics_path),
                    "--min-quality", str(ms_cfg.get("min_image_quality", 0.5)),
                    "--match-downscale", str(ms_cfg.get("match_downscale", 0)),
                    "--keypoint-limit", str(ms_cfg.get("keypoint_limit", 60000)),
                    "--tiepoint-limit", str(ms_cfg.get("tiepoint_limit", 4000)),
                    "--reproj-filter", str(ms_cfg.get("gradual_selection_reproj_px", 0.6)),
                ]
                if masks_dir:
                    args.extend(["--masks", str(masks_dir)])
                    if not bool(ms_cfg.get("mask_tiepoints_only", True)):
                        args.append("--filter-mask-strict")
                if not bool(ms_cfg.get("ignore_gps_exif", True)):
                    args.append("--keep-gps")
                if not tie_points_mode:
                    args.extend(
                        [
                            "--build-rough-mesh",
                            "--rough-out", str(rough_mesh_obj),
                            "--depth-downscale", str(ms_cfg.get("depth_downscale", 4)),
                            "--face-count", str(ms_cfg.get("rough_face_count", "medium")),
                        ]
                    )

                _run_metashape_script(
                    metashape_exe=metashape_exe,
                    script_path=MS_SCRIPTS_DIR / "ms_align_and_rough.py",
                    script_args=args,
                    timeout_seconds=ms_timeout,
                    logger=logger,
                )
                align_metrics = json.loads(ms_align_metrics_path.read_text(encoding="utf-8"))
            min_ratio = float(ms_cfg.get("min_aligned_ratio", 0.80))
            if float(align_metrics.get("aligned_ratio", 0.0)) < min_ratio:
                logger.warning(
                    "Aligned camera ratio %.1f%% is below recommended %.1f%%.",
                    float(align_metrics.get("aligned_ratio", 0.0)) * 100.0,
                    min_ratio * 100.0,
                )
            state.mark_stage_done(stage2, align_metrics)
        except Exception as exc:
            state.mark_stage_failed(stage2, str(exc))
            raise

    # -------------------------------------------------------------------------
    # STAGE 3: Coordinate Registration + Silhouette Verify + CloudCompare/Python ICP + QA
    # -------------------------------------------------------------------------
    stage3 = "stage3_register_and_qa"
    t_total_path = work_dir / "T_total.npy"
    t_ms_to_stl_path = work_dir / "T_ms_to_stl.npy"
    aligned_stl_obj = work_dir / "stl_aligned_for_ms.obj"
    tp_aligned_ply = work_dir / "tie_points_aligned_to_stl.ply"
    camera_iou_json = work_dir / "camera_iou.json"
    qa_overlay_png = work_dir / "qa_reg_overlay.png"

    stage3_artifacts_ok = (
        t_ms_to_stl_path.exists()
        if tie_points_mode
        else (t_total_path.exists() and aligned_stl_obj.exists())
    )

    if resume and not force_hitl and state.is_stage_done(stage3) and stage3_artifacts_ok:
        reg_metrics = state.get_stage_metrics(stage3)
        logger.info("[RESUME] Skipping %s (registration transform exists).", stage3)
    else:
        state.mark_stage_started(stage3)
        try:
            fitness_thresh = float(reg_cfg.get("fitness_threshold", 0.85))
            rmse_thresh = float(reg_cfg.get("rmse_ratio_threshold", 0.015))
            max_retries = int(reg_cfg.get("max_retries", 3))

            default_strategies = [
                "default",
                "pca_orientations",
                "increase_samples",
                "adjust_voxel_radius",
            ]
            attempts_history: list[dict[str, Any]] = []
            reg_metrics: dict[str, Any] = {}
            accepted = False
            needs_hitl = force_hitl

            if not force_hitl:
                next_strategy = default_strategies[0]
                used_strategies: set[str] = set()

                for attempt in range(1, max_retries + 1):
                    used_strategies.add(next_strategy)
                    logger.info(
                        "Registration attempt %d/%d | mode=%s | strategy=%s",
                        attempt,
                        max_retries,
                        "tie_points" if tie_points_mode else "rough_mesh",
                        next_strategy,
                    )

                    if tie_points_mode:
                        reg_metrics = register_stl_to_tie_points(
                            stl_path=stl_path,
                            tie_points_ply=tie_points_ply,
                            cameras_json_path=cameras_json if cameras_json.exists() else None,
                            work_dir=work_dir,
                            config=config,
                            strategy=next_strategy,
                            logger=logger,
                        )
                        try:
                            render_tiepoints_overlay(
                                stl_path=stl_path,
                                aligned_tiepoints_ply=tp_aligned_ply,
                                out_png_path=qa_overlay_png,
                                width=render_w,
                                height=render_h,
                                fitness=reg_metrics["fitness"],
                                median_err_mm=reg_metrics.get("median_error_mm"),
                                mean_iou=reg_metrics.get("silhouette_audit", {}).get("mean_iou"),
                                logger=logger,
                            )
                        except Exception as render_exc:
                            logger.warning("Offscreen 6-view tie-points render failed: %s", render_exc)
                    else:
                        reg_metrics = register_stl_to_rough(
                            stl_path=stl_path,
                            rough_mesh_path=rough_mesh_obj,
                            work_dir=work_dir,
                            config=config,
                            strategy=next_strategy,
                            logger=logger,
                        )
                        try:
                            render_registration_overlay(
                                aligned_stl_path=aligned_stl_obj,
                                rough_mesh_path=rough_mesh_obj,
                                out_png_path=qa_overlay_png,
                                width=render_w,
                                height=render_h,
                                fitness=reg_metrics["fitness"],
                                rmse_ratio=reg_metrics["rmse_ratio"],
                                logger=logger,
                            )
                        except Exception as render_exc:
                            logger.warning("Offscreen 6-view overlay render failed: %s", render_exc)

                    numeric_ok = (
                        reg_metrics["fitness"] >= fitness_thresh
                        and reg_metrics["rmse_ratio"] <= rmse_thresh
                    )
                    # Also require strong Silhouette IoU when masks were audited
                    sil_iou = reg_metrics.get("silhouette_audit", {}).get("median_iou")
                    if sil_iou is not None and sil_iou < 0.85:
                        numeric_ok = False

                    vlm_decision = None
                    if vlm_enabled and qa_overlay_png.exists():
                        vlm_decision = evaluate_registration_qa(
                            grid_png_path=qa_overlay_png,
                            fitness=reg_metrics["fitness"],
                            rmse_ratio=reg_metrics["rmse_ratio"],
                            config=config,
                            logger=logger,
                        )

                    attempts_history.append(
                        {
                            "attempt": attempt,
                            "strategy": next_strategy,
                            "fitness": reg_metrics["fitness"],
                            "rmse_ratio": reg_metrics["rmse_ratio"],
                            "silhouette_median_iou": sil_iou,
                            "numeric_ok": numeric_ok,
                            "vlm": vlm_decision.model_dump() if vlm_decision else None,
                        }
                    )

                    if vlm_decision is not None:
                        if vlm_decision.decision == "PASS" and numeric_ok:
                            accepted = True
                            break
                        if vlm_decision.decision == "HITL":
                            needs_hitl = True
                            break
                        suggested = vlm_decision.suggested_strategy
                        if suggested in default_strategies and suggested not in used_strategies:
                            next_strategy = suggested
                        else:
                            remaining = [s for s in default_strategies if s not in used_strategies]
                            next_strategy = remaining[0] if remaining else "pca_orientations"
                    else:
                        if numeric_ok:
                            accepted = True
                            break
                        remaining = [s for s in default_strategies if s not in used_strategies]
                        next_strategy = remaining[0] if remaining else "pca_orientations"

                if not accepted:
                    needs_hitl = True

            if needs_hitl:
                if not allow_hitl:
                    raise RuntimeError(
                        "Automatic registration did not meet QA thresholds and HITL is disabled "
                        f"(--no-hitl). Inspect {qa_overlay_png} or re-run without --no-hitl."
                    )
                cc_cfg = config.get("cloudcompare", {})
                chosen_hitl = (hitl_tool or str(cc_cfg.get("hitl_tool", "auto"))).lower()
                use_cc_gui = (
                    tie_points_mode
                    and tie_points_ply.exists()
                    and (
                        chosen_hitl == "cloudcompare"
                        or (chosen_hitl == "auto" and find_cloudcompare(config) is not None)
                    )
                )
                if use_cc_gui:
                    T_ms_to_stl_manual = run_cloudcompare_hitl(
                        stl_path=stl_path,
                        tie_points_ply=tie_points_ply,
                        work_dir=work_dir,
                        config=config,
                        logger=logger,
                    )
                    np.save(str(t_ms_to_stl_path), T_ms_to_stl_manual)
                    np.save(str(t_total_path), np.linalg.inv(T_ms_to_stl_manual))
                    reg_metrics = {
                        "mode": "tie_points_direct",
                        "strategy": "cloudcompare_gui_hitl",
                        "icp_backend": "cloudcompare_gui",
                        "T_ms_to_stl_path": str(t_ms_to_stl_path),
                        "T_total_path": str(t_total_path),
                    }
                else:
                    target_for_hitl = rough_mesh_obj if rough_mesh_obj.exists() else tie_points_ply
                    T_manual = run_hitl_picker(
                        stl_path=stl_path,
                        rough_mesh_path=target_for_hitl,
                        min_points=4,
                        logger=logger,
                    )
                    reg_metrics = refine_from_manual_transform(
                        stl_path=stl_path,
                        rough_mesh_path=target_for_hitl,
                        T_manual_init=T_manual,
                        work_dir=work_dir,
                        config=config,
                        logger=logger,
                    )
                    # Save inverse as T_ms_to_stl so direct STL-space texture stage works too
                    T_stl_to_ms = np.load(str(t_total_path))
                    np.save(str(t_ms_to_stl_path), np.linalg.inv(T_stl_to_ms))

            reg_metrics["attempts_history"] = attempts_history
            reg_metrics["qa_overlay_path"] = str(qa_overlay_png) if qa_overlay_png.exists() else None
            reg_metrics["used_hitl"] = needs_hitl
            state.mark_stage_done(stage3, reg_metrics)
        except Exception as exc:
            state.mark_stage_failed(stage3, str(exc))
            raise

    # -------------------------------------------------------------------------
    # STAGE 4: Metashape UV & Texture Projection (Direct STL Space OR Legacy OBJ)
    # -------------------------------------------------------------------------
    stage4 = "stage4_metashape_texture"
    final_obj_filename = out_name if out_name else f"{stl_path.stem}_textured.obj"
    if not final_obj_filename.lower().endswith(".obj"):
        final_obj_filename += ".obj"
    final_obj_path = out_dir / final_obj_filename
    final_glb_path = out_dir / f"{Path(final_obj_filename).stem}.glb"

    textured_ms_obj = final_obj_path if tie_points_mode else (work_dir / "textured_ms_space.obj")
    ms_tex_metrics_path = work_dir / "ms_texture_metrics.json"
    qa_tex_png = work_dir / "qa_texture_check.png"

    if resume and state.is_stage_done(stage4) and textured_ms_obj.exists():
        tex_metrics = state.get_stage_metrics(stage4)
        logger.info("[RESUME] Skipping %s (textured output exists).", stage4)
    else:
        state.mark_stage_started(stage4)
        try:
            if engine == "realityscan":
                eroded_dir = None
                erode_px = int(ms_cfg.get("mask_erode_px", 20))
                if masks_dir and erode_px > 0:
                    eroded_dir = work_dir / "masks_eroded"
                    erode_masks_directory(masks_dir, eroded_dir, erode_px=erode_px, logger=logger)

                if t_ms_to_stl_path.exists():
                    T_rs_to_stl = np.load(str(t_ms_to_stl_path))
                else:
                    T_rs_to_stl = np.linalg.inv(np.load(str(t_total_path)))
                    np.save(str(t_ms_to_stl_path), T_rs_to_stl)

                tex_metrics = rs_project_texture_single(
                    rs_exe=engine_exe,
                    project_rsproj=project_psx,
                    stl_path=stl_path,
                    T_rs_to_stl=T_rs_to_stl,
                    out_obj=final_obj_path,
                    metrics_out=ms_tex_metrics_path,
                    config=config,
                    orig_metrics=orig_metrics,
                    disable_cameras_json=camera_iou_json if camera_iou_json.exists() else None,
                    eroded_masks_dir=eroded_dir,
                    out_glb=final_glb_path if bool(ms_cfg.get("export_glb", True)) else None,
                    logger=logger,
                )
                textured_ms_obj = final_obj_path
            else:
                args = [
                    "--project", str(project_psx),
                    "--out-obj", str(textured_ms_obj),
                    "--metrics-out", str(ms_tex_metrics_path),
                    "--texture-size", str(ms_cfg.get("texture_size", 8192)),
                    "--page-count", str(ms_cfg.get("page_count", 2)),
                    "--mapping-mode", str(ms_cfg.get("uv_mapping_mode", "GenericMapping")),
                    "--blending-mode", str(ms_cfg.get("blending_mode", "MosaicBlending")),
                    "--texture-format", str(ms_cfg.get("texture_format", "PNG")),
                ]

                if tie_points_mode:
                    # Prepare transform JSON (s, R, t, bbox) to move Metashape cameras into STL mm space
                    T_ms_to_stl = np.load(str(t_ms_to_stl_path))
                    s_val, R_val, t_val = decompose_similarity(T_ms_to_stl)
                    ms_transform_json = work_dir / "ms_transform.json"
                    ms_transform_json.write_text(
                        json.dumps(
                            {
                                "scale": float(s_val),
                                "R": R_val.tolist(),
                                "t": t_val.tolist(),
                                "stl_bbox_min": orig_metrics["orig_bbox_min"],
                                "stl_bbox_max": orig_metrics["orig_bbox_max"],
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    args.extend(
                        [
                            "--aligned-stl", str(stl_path),
                            "--direct-stl-space",
                            "--transform-json", str(ms_transform_json),
                        ]
                    )
                    if camera_iou_json.exists():
                        args.extend(["--disable-cameras-json", str(camera_iou_json)])

                    # Erode masks before BuildTexture to eliminate background fringing on edges
                    erode_px = int(ms_cfg.get("mask_erode_px", 20))
                    if masks_dir and erode_px > 0:
                        eroded_dir = work_dir / "masks_eroded"
                        erode_masks_directory(masks_dir, eroded_dir, erode_px=erode_px, logger=logger)
                        args.extend(["--eroded-masks-dir", str(eroded_dir)])

                    if bool(ms_cfg.get("export_glb", True)):
                        args.extend(["--out-glb", str(final_glb_path)])
                        if bool(ms_cfg.get("web_glb_optimize", True)):
                            args.extend(
                                [
                                    "--web-glb-optimize",
                                    "--web-glb-faces", str(ms_cfg.get("web_glb_target_faces", 200000)),
                                    "--web-glb-tex-size", str(ms_cfg.get("web_glb_texture_size", 4096)),
                                ]
                            )
                            if not bool(ms_cfg.get("web_glb_bake_ao", True)):
                                args.append("--no-web-glb-ao")
                else:
                    args.extend(["--aligned-stl", str(aligned_stl_obj)])

                if not bool(ms_cfg.get("ghosting_filter", True)):
                    args.append("--no-ghosting-filter")
                if bool(ms_cfg.get("out_of_focus_filter", False)):
                    args.append("--out-of-focus-filter")
                if not bool(ms_cfg.get("fill_holes", False)):
                    args.append("--no-fill-holes")

                _run_metashape_script(
                    metashape_exe=metashape_exe,
                    script_path=MS_SCRIPTS_DIR / "ms_project_texture.py",
                    script_args=args,
                    timeout_seconds=ms_timeout,
                    logger=logger,
                )
                tex_metrics = json.loads(ms_tex_metrics_path.read_text(encoding="utf-8"))

            # Fill transparent unseen texture pixels cleanly with median dominant color
            if (not bool(ms_cfg.get("fill_holes", False))) and bool(
                ms_cfg.get("fill_unseen_dominant_color", True)
            ):
                tex_files = [Path(p) for p in tex_metrics.get("texture_files", [])]
                tex_metrics["dominant_fill_stats"] = fill_unseen_texture_pages(
                    tex_files, logger=logger
                )

            if tex_qa_enabled:
                try:
                    render_textured_check(
                        textured_obj_path=textured_ms_obj,
                        out_png_path=qa_tex_png,
                        width=render_w,
                        height=render_h,
                        logger=logger,
                    )
                    tex_metrics["qa_texture_check_path"] = str(qa_tex_png)
                    if vlm_enabled:
                        tex_vlm = evaluate_texture_qa(qa_tex_png, config=config, logger=logger)
                        if tex_vlm:
                            tex_metrics["vlm_texture_qa"] = tex_vlm.model_dump()
                except Exception as exc:
                    logger.warning("Optional 6-view textured QA check failed: %s", exc)

            # Patch GLB doubleSided=True + derive lightweight Y-Up 360-deg viewer OBJ
            glb_out = tex_metrics.get("out_glb_path")
            if glb_out and Path(glb_out).is_file():
                from core.obj_view_export import export_viewer_obj_from_glb, patch_glb_double_sided

                patch_glb_double_sided(Path(glb_out))
                try:
                    tex_metrics["view_obj_info"] = export_viewer_obj_from_glb(Path(glb_out), logger=logger)
                except Exception as exc:
                    logger.warning("Failed to export 360-deg viewer OBJ from GLB: %s", exc)

            state.mark_stage_done(stage4, tex_metrics)
        except Exception as exc:
            state.mark_stage_failed(stage4, str(exc))
            raise

    # -------------------------------------------------------------------------
    # STAGE 5: Geometric < 0.01 mm Verification + Quantitative Real-Photo QA
    # -------------------------------------------------------------------------
    stage5 = "stage5_verify_and_restore"
    state.mark_stage_started(stage5)
    try:
        if tie_points_mode or engine == "realityscan":
            # OBJ was already exported/restored in exact STL mm space — verify < 0.01 mm!
            restore_metrics = verify_direct_obj_against_stl(
                obj_path=final_obj_path,
                orig_metrics=orig_metrics,
                max_bbox_error_mm=float(restore_cfg.get("max_bbox_error_mm", 0.01)),
                max_centroid_error_mm=float(restore_cfg.get("max_centroid_error_mm", 0.01)),
                logger=logger,
            )
        else:
            restore_metrics = restore_obj_coordinates(
                src_obj_path=textured_ms_obj,
                T_total_path=t_total_path,
                out_obj_path=final_obj_path,
                orig_metrics=orig_metrics,
                decimal_precision=int(restore_cfg.get("decimal_precision", 6)),
                max_bbox_error_mm=float(restore_cfg.get("max_bbox_error_mm", 0.01)),
                max_centroid_error_mm=float(restore_cfg.get("max_centroid_error_mm", 0.01)),
                logger=logger,
            )

        real_qa_metrics = None
        if real_qa_enabled and cameras_json.exists() and t_ms_to_stl_path.exists():
            try:
                T_ms_to_stl = np.load(str(t_ms_to_stl_path))
                real_qa_metrics = run_real_photo_qa(
                    textured_obj_path=final_obj_path,
                    cameras_json_path=cameras_json,
                    T_ms_to_stl=T_ms_to_stl,
                    out_dir=work_dir,
                    num_views=int(qa_cfg.get("real_qa_views", 10)),
                    logger=logger,
                )
            except Exception as qa_exc:
                logger.warning("Real-photo QA failed (non-fatal): %s", qa_exc)

        restore_metrics["real_photo_qa"] = real_qa_metrics
        state.mark_stage_done(stage5, restore_metrics)
    except Exception as exc:
        state.mark_stage_failed(stage5, str(exc))
        raise

    # Write final completion report
    report = {
        "completed_at": utc_now_iso(),
        "status": "SUCCESS",
        "photogrammetry_engine": engine,
        "mode": "TIE_POINTS_DIRECT" if tie_points_mode else "ROUGH_MESH",
        "inputs": {
            "stl_path": str(stl_path),
            "photos_dir": str(photos_dir),
            "masks_dir": str(masks_dir) if masks_dir else None,
        },
        "outputs": {
            "final_obj": str(final_obj_path),
            "final_glb": tex_metrics.get("out_glb_path"),
            "mtl_files": restore_metrics["mtl_files"],
            "texture_files": restore_metrics["texture_files"],
            "qa_reg_overlay": reg_metrics.get("qa_overlay_path"),
            "qa_real_comparison": (real_qa_metrics or {}).get("comparison_image"),
            "qa_texture_check": tex_metrics.get("qa_texture_check_path"),
        },
        "stage1_stl_reference": orig_metrics,
        "stage2_metashape_align": align_metrics,
        "stage3_registration": reg_metrics,
        "stage4_texture_projection": tex_metrics,
        "stage5_verification": restore_metrics,
    }
    if engine == "metashape":
        from core.agisoft_export import export_agisoft_project

        report["agisoft_project"] = export_agisoft_project(
            out_dir, config, report=report, metashape_exe=metashape_exe, logger=logger
        )
    report_path = out_dir / "report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    state.mark_pipeline_done(report_path)
    logger.info("Pipeline COMPLETED successfully! Final model: %s", final_obj_path)
    logger.info("Full report saved to: %s", report_path)
    return report
