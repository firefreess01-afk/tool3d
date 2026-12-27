"""CLI entrypoint for stl-tex-harness (Agisoft Metashape + CloudCompare + AI Agent QA)."""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from core import quality_gate
from core.auto_mask import ensure_masks_for_dir, fill_missing_pose_masks, list_photos
from core.multiface_orchestrator import discover_pose_dirs, run_multiface_pipeline
from core.orchestrator import run_pipeline
from core.state import load_config
from core.stl_free_orchestrator import run_stl_free_pipeline
from core.stl_free_rigid import run_photo_only_rigid_pipeline


def build_parser() -> argparse.ArgumentParser:
    default_cfg = Path(__file__).resolve().parent / "config.yaml"
    parser = argparse.ArgumentParser(
        prog="stl-tex-harness",
        description=(
            "High-precision photogrammetry texture projection onto a standard mm-scale STL "
            "using Agisoft Metashape Pro + CloudCompare/ICP + Silhouette Anti-Flip + Real-photo QA. "
            "Supports single-pose rigid AND 2-sided / multi-pose rigid, thin, and soft deformable artifacts."
        ),
    )
    parser.add_argument(
        "--engine",
        choices=["auto", "metashape", "realityscan"],
        default=None,
        help="Photogrammetry engine backend (default: from config.yaml; auto | metashape | realityscan)",
    )
    parser.add_argument(
        "--artifact-type",
        choices=["rigid", "rigid-multiface", "thin-2sided", "soft-deformable", "photo-only-rigid", "photo-only-soft", "photo-only-thin"],
        default="rigid",
        help=(
            "Artifact physical mode (default: rigid; photo-only-rigid = rigid object without STL, 1..N flipped poses; "
            "photo-only-thin for 2-sided handkerchiefs/cloths without STL)"
        ),
    )
    parser.add_argument(
        "--stl",
        required=False,
        type=Path,
        default=None,
        help="Path to single standard .stl file (mm); omit for photo-only-rigid / photo-only-soft / photo-only-thin",
    )
    parser.add_argument(
        "--target-size-mm",
        type=float,
        default=420.0,
        help="Real longest dimension in mm for photo-only-* modes (no STL to measure; default: 420.0)",
    )
    parser.add_argument(
        "--poisson-depth",
        type=int,
        default=9,
        help="Screened Poisson octree depth for photo-only-soft watertight fusion (default: 9)",
    )
    parser.add_argument(
        "--sheet-thickness-mm",
        type=float,
        default=None,
        help="Sheet thickness in mm for photo-only-thin (default: config multiface.thin_sheet_thickness_mm, set by the artifact category; else 2.0 for cloth; paper ~0.1-0.5)",
    )
    parser.add_argument(
        "--delight-shadow",
        action="store_true",
        help="Apply 3D-raycast overhang shadow delighting before baking Web GLB (photo-only-soft)",
    )
    parser.add_argument("--photos", type=Path, default=None, help="Folder containing photos (or parent with pose_1/pose_2)")
    parser.add_argument(
        "--poses",
        nargs="+",
        type=Path,
        default=None,
        help="Two or more pose photo folders for multi-face modes (e.g. --poses pose_1/jpg pose_2/jpg)",
    )
    parser.add_argument(
        "--pose-masks",
        nargs="+",
        type=Path,
        default=None,
        help="Optional per-pose mask folders matching --poses order",
    )
    parser.add_argument("--out", required=True, type=Path, help="Output directory for textured .obj/.glb")
    parser.add_argument("--work-dir", type=Path, default=None, help="Working directory (default: <out>/work)")
    parser.add_argument("--masks", type=Path, default=None, help="Optional folder containing photo masks")
    parser.add_argument("--out-name", type=str, default=None, help="Output OBJ filename (default: <stl>_textured.obj)")
    parser.add_argument("--config", type=Path, default=default_cfg, help="Path to config.yaml")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from work/state.json and skip already completed stages (e.g. Align Photos)",
    )
    parser.add_argument(
        "--use-rough-mesh",
        action="store_true",
        help="Fallback mode: build Metashape Depth Maps + rough_mesh.obj instead of direct Tie-Points mode",
    )

    # --use-vlm / --no-vlm: removed pipeline VLM QA (2026-12-18). Still accepted (ignored) so old
    # command lines and batch_manager keep working. AI QA now lives in the Auto-QA tab.
    vlm_group = parser.add_mutually_exclusive_group()
    vlm_group.add_argument("--use-vlm", action="store_true", help=argparse.SUPPRESS)
    vlm_group.add_argument("--no-vlm", action="store_true", help=argparse.SUPPRESS)

    parser.add_argument(
        "--texture-qa",
        action="store_true",
        help="Render 6-view textured check grid after Stage 4",
    )
    parser.add_argument(
        "--hitl-tool",
        choices=["auto", "cloudcompare", "open3d"],
        default=None,
        help="HITL alignment GUI tool (auto prefers CloudCompare GUI if installed, else Open3D)",
    )
    parser.add_argument(
        "--force-hitl",
        action="store_true",
        help="Skip automatic registration and open manual CloudCompare / Open3D picker directly",
    )
    parser.add_argument(
        "--no-hitl",
        action="store_true",
        help="Disable interactive HITL window fallback (for non-interactive batch runs)",
    )
    polish_group = parser.add_mutually_exclusive_group()
    polish_group.add_argument(
        "--export-blend-polish",
        action="store_true",
        help="Generate <ID>_polish.blend Texture Paint workspace with Pose 1/2 Clone slots + 1-click re-export .bat",
    )
    polish_group.add_argument(
        "--no-blend-polish",
        action="store_true",
        help="Skip generating <ID>_polish.blend workspace",
    )
    mask_group = parser.add_mutually_exclusive_group()
    mask_group.add_argument(
        "--auto-mask",
        action="store_true",
        help="Generate missing masks with the Batch AI Background Remover tool (config auto_mask; default: on)",
    )
    mask_group.add_argument(
        "--no-auto-mask",
        action="store_true",
        help="Never generate masks; poses without a mask folder run without masks",
    )
    agi_group = parser.add_mutually_exclusive_group()
    agi_group.add_argument(
        "--no-agisoft-project",
        action="store_true",
        help="Do not export the editable Agisoft project <ID>.psx next to the deliverables",
    )
    agi_group.add_argument(
        "--agisoft-dense",
        action="store_true",
        help="Also build depth maps + point cloud in the exported Agisoft project",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    # Piped stdout on Windows defaults to cp1252: one Vietnamese log line would stop an unattended run
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.engine:
        config.setdefault("photogrammetry", {})["engine"] = args.engine
    if args.export_blend_polish:
        config.setdefault("multiface", {})["export_blender_polish_workspace"] = True
    elif args.no_blend_polish:
        config.setdefault("multiface", {})["export_blender_polish_workspace"] = False
    if args.no_agisoft_project:
        config.setdefault("agisoft_project", {})["export"] = False
    elif args.agisoft_dense:
        config.setdefault("agisoft_project", {})["build_dense"] = True
    if args.auto_mask:
        config.setdefault("auto_mask", {})["enabled"] = True
    elif args.no_auto_mask:
        config.setdefault("auto_mask", {})["enabled"] = False

    if args.use_vlm:
        print("[!] --use-vlm da bo (2026-12-18): dung tab Auto-QA trong Control Panel de cham bang AI.")

    quality_gate.arm(config)
    try:
        effective_work_dir = args.work_dir if args.work_dir is not None else (args.out / "work")
        # One flat photo folder without masks (rigid, or a multi-pose folder that gets auto-split
        # by flip pauses): make its masks first, so every split pose inherits them.
        if args.photos is not None and not args.poses and args.masks is None and list_photos(args.photos):
            args.masks = ensure_masks_for_dir(
                args.photos, None, config, effective_work_dir, label=Path(args.photos).name
            )
        if args.artifact_type == "photo-only-rigid":
            try:
                poses_spec = discover_pose_dirs(
                    poses=args.poses,
                    pose_masks=args.pose_masks,
                    photos_parent=args.photos,
                    allow_single_pose=False,
                    single_masks=args.masks,
                    auto_split_work_dir=effective_work_dir,
                )
            except ValueError:
                # One continuous pose (no flip pause found): a rigid object can still be built from it
                poses_spec = discover_pose_dirs(
                    poses=args.poses,
                    pose_masks=args.pose_masks,
                    photos_parent=args.photos,
                    allow_single_pose=True,
                    single_masks=args.masks,
                )
            fill_missing_pose_masks(poses_spec, config, effective_work_dir)
            quality_gate.check_masks([(p["photos_dir"], p.get("masks_dir")) for p in poses_spec])
            run_photo_only_rigid_pipeline(
                poses_spec=poses_spec,
                out_dir=args.out,
                config=config,
                work_dir=args.work_dir,
                out_name=args.out_name,
                target_size_mm=args.target_size_mm,
                delight_shadow=args.delight_shadow,
                resume=args.resume,
            )
        elif args.artifact_type in {"photo-only-soft", "photo-only-thin"}:
            poses_spec = discover_pose_dirs(
                poses=args.poses,
                pose_masks=args.pose_masks,
                photos_parent=args.photos,
                allow_single_pose=False,
                single_masks=args.masks,
                auto_split_work_dir=effective_work_dir,
            )
            fill_missing_pose_masks(poses_spec, config, effective_work_dir)
            quality_gate.check_masks([(p["photos_dir"], p.get("masks_dir")) for p in poses_spec])
            run_stl_free_pipeline(
                poses_spec=poses_spec,
                out_dir=args.out,
                config=config,
                work_dir=args.work_dir,
                out_name=args.out_name,
                target_size_mm=args.target_size_mm,
                poisson_depth=args.poisson_depth,
                delight_shadow=args.delight_shadow,
                thin_sheet=(args.artifact_type == "photo-only-thin"),
                sheet_thickness_mm=args.sheet_thickness_mm,
                resume=args.resume,
            )
        elif args.artifact_type == "rigid":
            if args.stl is None:
                parser.error(f"--stl is required for --artifact-type {args.artifact_type} (only photo-only-* modes run without an STL).")
            if args.photos is None:
                parser.error("--photos is required when --artifact-type is 'rigid'.")
            quality_gate.check_masks([(args.photos, args.masks)])
            run_pipeline(
                stl_path=args.stl,
                photos_dir=args.photos,
                out_dir=args.out,
                config=config,
                work_dir=args.work_dir,
                masks_dir=args.masks,
                out_name=args.out_name,
                resume=args.resume,
                                texture_qa=True if args.texture_qa else None,
                use_rough_mesh=True if args.use_rough_mesh else None,
                hitl_tool=args.hitl_tool,
                force_hitl=args.force_hitl,
                allow_hitl=not args.no_hitl,
            )
        else:
            if args.stl is None:
                parser.error(f"--stl is required for --artifact-type {args.artifact_type} (only photo-only-* modes run without an STL).")
            try:
                poses_spec = discover_pose_dirs(
                    poses=args.poses,
                    pose_masks=args.pose_masks,
                    photos_parent=args.photos,
                    allow_single_pose=(args.artifact_type == "thin-2sided"),
                    single_masks=args.masks,
                    auto_split_work_dir=effective_work_dir,
                )
            except ValueError:
                # Graceful fallback: if user selected `rigid-multiface` on a truly continuous 1-pose folder,
                # route cleanly to single-pose `rigid` instead of crashing!
                if args.artifact_type == "rigid-multiface" and (args.poses or args.photos):
                    single_p = Path(args.poses[0]) if args.poses else Path(args.photos)
                    single_m = Path(args.pose_masks[0]) if args.pose_masks else args.masks
                    if single_m is None:
                        single_m = ensure_masks_for_dir(single_p, None, config, effective_work_dir, label=single_p.name)
                    print(
                        "[WARN] Chỉ có 1 tư thế chụp liên tục (không thấy khoảng dừng lật hiện vật) "
                        "-> tự động chuyển sang chế độ `rigid` 1 tư thế để tiếp tục xử lý.",
                        flush=True,
                    )
                    run_pipeline(
                        stl_path=args.stl,
                        photos_dir=single_p,
                        out_dir=args.out,
                        config=config,
                        work_dir=args.work_dir,
                        masks_dir=single_m,
                        out_name=args.out_name,
                        resume=args.resume,
                                                texture_qa=True if args.texture_qa else None,
                        use_rough_mesh=True if args.use_rough_mesh else None,
                        hitl_tool=args.hitl_tool,
                        force_hitl=args.force_hitl,
                        allow_hitl=not args.no_hitl,
                    )
                    return 0
                raise
            fill_missing_pose_masks(poses_spec, config, effective_work_dir)
            quality_gate.check_masks([(p["photos_dir"], p.get("masks_dir")) for p in poses_spec])
            run_multiface_pipeline(
                artifact_type=args.artifact_type,
                stl_path=args.stl,
                poses_spec=poses_spec,
                out_dir=args.out,
                config=config,
                work_dir=args.work_dir,
                out_name=args.out_name,
                resume=args.resume,
            )
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted by user. Re-run with --resume to continue from last completed stage.", file=sys.stderr)
        return 130
    except quality_gate.QualityStop as exc:
        quality_gate.save(args.out, "stopped", [str(exc)], notes=[])
        print(f"\n[CỔNG] DỪNG SỚM: {exc}", flush=True)
        return quality_gate.EXIT_CODE
    except Exception as exc:
        traceback.print_exc()
        print(f"\n[ERROR] Pipeline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
