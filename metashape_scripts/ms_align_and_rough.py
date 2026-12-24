"""Metashape Pro 2.3.x script (Stage 2): Align Photos, Optimize Calibration & Export Tie Points.

High-speed, high-accuracy workflow:
  - Uses `filter_mask=False, mask_tiepoints=True` when masks are provided so the
    background stabilizes camera alignment while keeping Tie Points strictly on the object.
  - Retries alignment once on any unaligned cameras.
  - Filters noisy tie points (reprojection error) and optimizes full lens calibration.
  - Exports clean 3D Tie Points (`tie_points.ply`) + calibrated camera poses (`cameras.json`),
    completely skipping slow Build Depth Maps / Build Rough Mesh by default.
  - Optional `--build-rough-mesh` flag preserves the rough-mesh fallback when needed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import Metashape

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".dng"}


def resolve_enum(enum_cls_name: str, member_name: str, fallbacks: list[str] | None = None):
    enum_cls = getattr(Metashape, enum_cls_name, None)
    if enum_cls is None:
        raise AttributeError(f"Metashape.{enum_cls_name} not found in API {Metashape.app.version}")
    for cand in [member_name] + (fallbacks or []):
        val = getattr(enum_cls, cand, None)
        if val is not None:
            return val
    raise AttributeError(
        f"None of {[member_name] + (fallbacks or [])} found on Metashape.{enum_cls_name}"
    )


_VIRTUAL_GPU_TOKENS = (
    "microsoft basic",
    "remote display",
    "llvmpipe",
    "swiftshader",
    "warp",
    "software",
    "parsec",
    "vmware",
    "qxl",
    "virtualbox",
)
_INTEGRATED_GPU_TOKENS = (
    "intel(r) uhd",
    "intel uhd",
    "intel(r) hd graphics",
    "intel hd graphics",
    "intel(r) iris",
    "intel iris",
    "amd radeon(tm) graphics",
    "amd radeon graphics",
)
_DISCRETE_GPU_TOKENS = (
    "nvidia",
    "geforce",
    "rtx",
    "gtx",
    "quadro",
    "tesla",
    "radeon rx",
    "radeon pro",
    "intel arc",
    "intel(r) arc",
)


def _gpu_mem_gb(raw_mem: int) -> float:
    if raw_mem <= 0:
        return 0.0
    if raw_mem > 1_000_000:
        return raw_mem / float(1024**3)
    return raw_mem / 1024.0


def configure_gpu() -> int:
    """Enable discrete physical GPUs only, skipping virtual/software & weak iGPUs when dGPU exists."""
    try:
        gpus = Metashape.app.enumGPUDevices() or []
        if not gpus:
            Metashape.app.cpu_enable = True
            print("[MS] No GPU devices reported by Metashape; falling back to CPU.", flush=True)
            return 0

        valid_indices: list[int] = []
        dedicated_indices: list[int] = []
        for idx, dev in enumerate(gpus):
            if isinstance(dev, dict):
                name = str(dev.get("name", f"GPU #{idx}"))
                vendor = str(dev.get("vendor", ""))
                mem_gb = _gpu_mem_gb(int(dev.get("mem_size", 0) or 0))
            else:
                name = str(dev)
                vendor = ""
                mem_gb = 0.0
            low = f"{name} {vendor}".lower()
            if any(tok in low for tok in _VIRTUAL_GPU_TOKENS):
                print(f"[MS] Skipping virtual/software GPU #{idx}: {name}", flush=True)
                continue
            valid_indices.append(idx)
            is_discrete = (
                any(tok in low for tok in _DISCRETE_GPU_TOKENS)
                or (not any(tok in low for tok in _INTEGRATED_GPU_TOKENS) and mem_gb >= 2.0)
            )
            if is_discrete:
                dedicated_indices.append(idx)

        chosen = dedicated_indices or valid_indices
        if not chosen:
            Metashape.app.gpu_mask = 0
            Metashape.app.cpu_enable = True
            print("[MS] Only virtual/software GPUs detected; falling back to CPU.", flush=True)
            return 0

        mask = 0
        labels: list[str] = []
        for idx in chosen:
            mask |= 1 << idx
            dev = gpus[idx]
            if isinstance(dev, dict):
                d_name = str(dev.get("name", f"GPU #{idx}"))
                d_gb = _gpu_mem_gb(int(dev.get("mem_size", 0) or 0))
                labels.append(f"#{idx} {d_name} ({d_gb:.1f} GB)" if d_gb > 0 else f"#{idx} {d_name}")
            else:
                labels.append(f"#{idx} {dev}")

        Metashape.app.gpu_mask = mask
        Metashape.app.cpu_enable = False
        print(f"[MS] Enabled GPU(s) [mask=0x{mask:x}]: {', '.join(labels)}", flush=True)
        return len(chosen)
    except Exception as exc:
        print(f"[WARN] Could not configure GPU devices: {exc}", flush=True)
    return 0


def collect_photos(photos_dir: Path) -> list[str]:
    return [
        str(p.resolve())
        for p in sorted(photos_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]


def build_mask_lookup(masks_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    by_name: dict[str, Path] = {}
    by_stem: dict[str, Path] = {}
    for p in masks_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            by_name[p.name.lower()] = p
            by_stem[p.stem.lower()] = p
    return by_name, by_stem


def match_mask_for_photo(photo_path: Path, by_name: dict[str, Path], by_stem: dict[str, Path]) -> Path | None:
    stem_l = photo_path.stem.lower()
    name_l = photo_path.name.lower()
    for candidate_stem in (f"{stem_l}_mask", f"{stem_l}-mask", stem_l):
        if candidate_stem in by_stem:
            return by_stem[candidate_stem]
    return by_name.get(name_l)


def apply_masks_from_dir(chunk, masks_dir: Path) -> dict[str, str]:
    """Attach masks to cameras and return {camera_label: mask_path} mapping."""
    by_name, by_stem = build_mask_lookup(masks_dir)
    cam_to_mask: dict[str, str] = {}

    # Fast batch import if all masks follow `{filename}_mask.png`
    sample_cam = next((c for c in chunk.cameras if c.photo and c.photo.path), None)
    batch_ok = False
    if sample_cam is not None:
        sample_stem = Path(sample_cam.photo.path).stem
        if (masks_dir / f"{sample_stem}_mask.png").exists():
            try:
                masking_file = resolve_enum("MaskingMode", "MaskingModeFile")
                mask_op = resolve_enum("MaskOperation", "MaskOperationReplacement")
                chunk.generateMasks(
                    path=str(masks_dir / "{filename}_mask.png"),
                    masking_mode=masking_file,
                    mask_operation=mask_op,
                )
                batch_ok = True
            except Exception as exc:
                print(f"[WARN] Batch generateMasks fallback to per-camera: {exc}", flush=True)

    for cam in chunk.cameras:
        if not cam.photo or not cam.photo.path:
            continue
        matched = match_mask_for_photo(Path(cam.photo.path), by_name, by_stem)
        if matched is not None:
            cam_to_mask[cam.label] = str(matched.resolve())
            if not batch_ok:
                img = Metashape.Image.open(str(matched))
                mask = Metashape.Mask()
                mask.setImage(img)
                cam.mask = mask

    return cam_to_mask


def export_tie_points_ply(chunk, ply_out: Path) -> int:
    """Export valid 3D tie points in chunk internal coordinates as ASCII PLY."""
    pts: list[tuple[float, float, float]] = []
    if chunk.tie_points and chunk.tie_points.points:
        for tp in chunk.tie_points.points:
            if not tp.valid:
                continue
            c = tp.coord
            if c is None or abs(c.w) < 1e-12:
                continue
            pts.append((float(c.x / c.w), float(c.y / c.w), float(c.z / c.w)))

    ply_out.parent.mkdir(parents=True, exist_ok=True)
    with ply_out.open("w", encoding="utf-8", newline="\n") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property double x\n")
        f.write("property double y\n")
        f.write("property double z\n")
        f.write("end_header\n")
        for x, y, z in pts:
            f.write(f"{x:.8f} {y:.8f} {z:.8f}\n")
    return len(pts)


def export_cameras_json(chunk, cam_to_mask: dict[str, str], out_json: Path) -> int:
    """Export aligned cameras' poses + exact Metashape lens calibration for Silhouette & Real QA."""
    sensors_data: dict[int, dict] = {}
    for sensor in chunk.sensors:
        cal = sensor.calibration
        sensors_data[sensor.key] = {
            "key": sensor.key,
            "width": int(sensor.width),
            "height": int(sensor.height),
            "f": float(cal.f),
            "cx": float(cal.cx),
            "cy": float(cal.cy),
            "b1": float(getattr(cal, "b1", 0.0)),
            "b2": float(getattr(cal, "b2", 0.0)),
            "k1": float(getattr(cal, "k1", 0.0)),
            "k2": float(getattr(cal, "k2", 0.0)),
            "k3": float(getattr(cal, "k3", 0.0)),
            "k4": float(getattr(cal, "k4", 0.0)),
            "p1": float(getattr(cal, "p1", 0.0)),
            "p2": float(getattr(cal, "p2", 0.0)),
        }

    cameras_list: list[dict] = []
    for cam in chunk.cameras:
        aligned = cam.transform is not None
        mat_flat = None
        if aligned:
            m = cam.transform
            mat_flat = [float(m[r, c]) for r in range(4) for c in range(4)]
        cameras_list.append(
            {
                "key": int(cam.key),
                "label": cam.label,
                "enabled": bool(cam.enabled),
                "aligned": aligned,
                "sensor_key": int(cam.sensor.key) if cam.sensor else None,
                "photo_path": str(cam.photo.path) if (cam.photo and cam.photo.path) else None,
                "mask_path": cam_to_mask.get(cam.label),
                "transform_c2w": mat_flat,
            }
        )

    payload = {
        "metashape_version": str(Metashape.app.version),
        "sensors": sensors_data,
        "cameras": cameras_list,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return sum(1 for c in cameras_list if c["aligned"] and c["enabled"])


def gradual_selection_filter(chunk, max_reproj_px: float) -> int:
    """Remove noisy tie points with high reprojection error before final camera optimization."""
    if max_reproj_px <= 0 or not chunk.tie_points:
        return 0
    try:
        flt = Metashape.TiePoints.Filter()
        flt.init(chunk, criterion=Metashape.TiePoints.Filter.ReprojectionError)
        before = sum(1 for p in chunk.tie_points.points if p.valid)
        # Never remove more than 30% of tie points
        values = sorted(flt.values)
        if not values:
            return 0
        cap_thresh = values[int(0.70 * (len(values) - 1))]
        thresh = max(max_reproj_px, cap_thresh)
        flt.removePoints(thresh)
        after = sum(1 for p in chunk.tie_points.points if p.valid)
        return max(0, before - after)
    except Exception as exc:
        print(f"[WARN] Gradual selection skipped: {exc}", flush=True)
        return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Metashape Align Photos & Export Tie Points / Rough Mesh")
    parser.add_argument("--photos", type=str, default="", help="Directory of input photos")
    parser.add_argument("--project", type=str, default="", help="Output .psx project path")
    parser.add_argument("--tie-points-out", type=str, default="", help="Output tie_points.ply path")
    parser.add_argument("--cameras-out", type=str, default="", help="Output cameras.json path")
    parser.add_argument("--rough-out", type=str, default="", help="Optional rough_mesh.obj output path")
    parser.add_argument("--metrics-out", type=str, default="", help="Output metrics JSON path")
    parser.add_argument("--masks", type=str, default="", help="Optional masks directory")
    parser.add_argument("--min-quality", type=float, default=0.5, help="Min image quality score")
    parser.add_argument("--match-downscale", type=int, default=0, help="matchPhotos downscale (0=Highest)")
    parser.add_argument("--keypoint-limit", type=int, default=60000, help="matchPhotos keypoint_limit")
    parser.add_argument("--tiepoint-limit", type=int, default=4000, help="matchPhotos tiepoint_limit")
    parser.add_argument("--reproj-filter", type=float, default=0.6, help="Gradual selection reproj px")
    parser.add_argument("--filter-mask-strict", action="store_true", help="Exclude masked pixels during matchPhotos too")
    parser.add_argument("--match-masks", type=str, default="",
                        help="Masks used for matching only (object + turntable dots); --masks is put back before depth maps")
    parser.add_argument("--no-volumetric-masks", action="store_true",
                        help="Do not carve the mesh with the masks (one bitten mask cuts through the whole object)")
    parser.add_argument("--build-rough-mesh", action="store_true", help="Also build depth maps & rough_mesh.obj")
    parser.add_argument("--depth-downscale", type=int, default=4, help="buildDepthMaps downscale")
    parser.add_argument("--face-count", type=str, default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--keep-gps", action="store_true", help="Keep camera GPS EXIF reference")
    parser.add_argument(
        "--adaptive-fitting",
        type=str,
        default="auto",
        choices=["auto", "on", "off"],
        help="Adaptive camera model fitting (auto = on when photos span >1 focal length / sensor)",
    )
    parser.add_argument("--dry-run-check", action="store_true", help="Validate Metashape API and exit")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    t0 = time.time()

    face_map = {
        "low": resolve_enum("FaceCount", "LowFaceCount"),
        "medium": resolve_enum("FaceCount", "MediumFaceCount"),
        "high": resolve_enum("FaceCount", "HighFaceCount"),
    }
    surface_enum = resolve_enum("SurfaceType", "Arbitrary")
    interp_enum = resolve_enum("Interpolation", "EnabledInterpolation")
    source_enum = resolve_enum("DataSource", "DepthMapsData")
    filter_enum = resolve_enum("FilterMode", "MildFiltering")
    obj_fmt = resolve_enum("ModelFormat", "ModelFormatOBJ")

    if args.dry_run_check:
        info = {
            "script": "ms_align_and_rough.py",
            "status": "ok",
            "metashape_version": str(Metashape.app.version),
            "activated": bool(Metashape.app.activated),
            "gpu_count": len(Metashape.app.enumGPUDevices()),
            "has_analyzeImages": hasattr(Metashape.Chunk, "analyzeImages"),
            "has_tie_points_filter": hasattr(Metashape.TiePoints, "Filter"),
        }
        print(json.dumps(info, indent=2), flush=True)
        return 0

    if not Metashape.app.activated:
        raise RuntimeError("Metashape Pro license is not activated.")

    photos_dir = Path(args.photos)
    project_path = Path(args.project)
    metrics_out = Path(args.metrics_out)
    tie_points_out = Path(args.tie_points_out) if args.tie_points_out else (project_path.parent / "tie_points.ply")
    cameras_out = Path(args.cameras_out) if args.cameras_out else (project_path.parent / "cameras.json")

    project_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    photo_paths = collect_photos(photos_dir)
    if len(photo_paths) < 3:
        raise RuntimeError(f"Found only {len(photo_paths)} images in {photos_dir}; need at least 3.")

    gpu_count = configure_gpu()
    print(
        f"[MS] Align starting | photos={len(photo_paths)} | GPUs={gpu_count} | "
        f"downscale={args.match_downscale} | build_rough={args.build_rough_mesh}",
        flush=True,
    )

    doc = Metashape.Document()
    doc.save(str(project_path))
    chunk = doc.addChunk()
    chunk.label = "main_chunk"
    chunk.addPhotos(photo_paths)

    # Clear GPS EXIF so chunk operates strictly in Local Coordinates
    ignore_gps = not args.keep_gps
    if ignore_gps:
        chunk.crs = None
        for cam in chunk.cameras:
            if cam.reference:
                cam.reference.location = None
                cam.reference.rotation = None
                cam.reference.enabled = False

    # Optional masks
    cam_to_mask: dict[str, str] = {}
    if args.masks:
        masks_dir = Path(args.masks)
        if masks_dir.exists():
            cam_to_mask = apply_masks_from_dir(chunk, masks_dir)
            print(f"[MS] Applied masks to {len(cam_to_mask)}/{len(chunk.cameras)} cameras.", flush=True)
        else:
            print(f"[WARN] Masks directory not found: {masks_dir}", flush=True)

    # Quality check (blur filter) — use filter_mask=True when masks exist so studio bokeh background
    # does not penalize sharp foreground objects!
    has_masks = len(cam_to_mask) > 0
    disabled_blurry = 0
    quality_scores: list[float] = []
    if args.min_quality > 0.0 and hasattr(chunk, "analyzeImages"):
        chunk.analyzeImages(filter_mask=has_masks)
        for cam in chunk.cameras:
            q_raw = None
            for meta_obj in (cam.meta, cam.photo.meta if cam.photo else None):
                if meta_obj is None:
                    continue
                try:
                    val = meta_obj["Image/Quality"]
                    if val is not None:
                        q_raw = val
                        break
                except Exception:
                    pass
            if q_raw is not None:
                try:
                    q_val = float(q_raw)
                    quality_scores.append(q_val)
                    if q_val < args.min_quality:
                        cam.enabled = False
                        disabled_blurry += 1
                except ValueError:
                    pass

    enabled_cameras = [c for c in chunk.cameras if c.enabled]
    if len(enabled_cameras) < 3:
        raise RuntimeError(
            f"Only {len(enabled_cameras)} cameras remained enabled after quality filter "
            f"(min_quality={args.min_quality})."
        )
    print(
        f"[MS] Quality filter (filter_mask={has_masks}): enabled={len(enabled_cameras)}, "
        f"disabled_blurry={disabled_blurry}",
        flush=True,
    )
    if args.match_masks:
        n_mm = len(apply_masks_from_dir(chunk, Path(args.match_masks)))
        print(f"[MS] Matching masks (object + turntable dots) on {n_mm} cameras.", flush=True)

    # Key technique: let background aid alignment (filter_mask=False) while keeping Tie Points
    # strictly on the masked object (mask_tiepoints=True)!
    use_filter_mask = has_masks and args.filter_mask_strict
    use_mask_tiepoints = has_masks and (not args.filter_mask_strict)

    chunk.matchPhotos(
        downscale=args.match_downscale,
        generic_preselection=True,
        reference_preselection=not ignore_gps,
        filter_mask=use_filter_mask,
        mask_tiepoints=use_mask_tiepoints,
        filter_stationary_points=True,
        keypoint_limit=args.keypoint_limit,
        tiepoint_limit=args.tiepoint_limit,
    )
    # Zoom-lens shoots (e.g. 34/49/59/61 mm) get one calibration group per focal length; with few
    # photos per group a full Brown model over-fits, so let Metashape pick the parameters per group.
    focal_set = set()
    for cam in chunk.cameras:
        try:
            focal_set.add(round(float(cam.sensor.focal_length or 0.0), 1))
        except Exception:
            pass
    n_sensors = len(chunk.sensors)
    if args.adaptive_fitting == "on":
        adaptive = True
    elif args.adaptive_fitting == "off":
        adaptive = False
    else:
        adaptive = n_sensors > 1 or len(focal_set) > 1
    print(
        f"[MS] Calibration groups={n_sensors} focal_mm={sorted(focal_set)} | adaptive_fitting={adaptive}",
        flush=True,
    )
    chunk.alignCameras(adaptive_fitting=adaptive)

    # Rescue any unaligned enabled cameras with one focused retry pass
    unaligned = [c for c in enabled_cameras if c.transform is None]
    if 0 < len(unaligned) < len(enabled_cameras):
        print(f"[MS] Retrying alignment for {len(unaligned)} unaligned camera(s)...", flush=True)
        chunk.alignCameras(cameras=unaligned, adaptive_fitting=adaptive)

    aligned_cameras = [c for c in enabled_cameras if c.transform is not None]
    aligned_ratio = len(aligned_cameras) / max(1, len(enabled_cameras))
    print(
        f"[MS] Aligned {len(aligned_cameras)}/{len(enabled_cameras)} cameras ({aligned_ratio:.1%})",
        flush=True,
    )
    if len(aligned_cameras) < 3:
        raise RuntimeError(
            f"Photo alignment failed: only {len(aligned_cameras)}/{len(enabled_cameras)} cameras aligned."
        )

    # Gradual selection + full lens calibration optimization
    removed_noisy_tp = gradual_selection_filter(chunk, max_reproj_px=args.reproj_filter)
    chunk.optimizeCameras(
        fit_f=True,
        fit_cx=True,
        fit_cy=True,
        fit_b1=True,
        fit_b2=True,
        fit_k1=True,
        fit_k2=True,
        fit_k3=True,
        fit_p1=True,
        fit_p2=True,
        # turntable dots spread points over the frame: enough to solve the full lens model
        adaptive_fitting=adaptive and not args.match_masks,
    )
    if args.match_masks:
        apply_masks_from_dir(chunk, Path(args.masks))
    doc.save()

    # Export clean Tie Points PLY & calibrated cameras JSON
    tie_point_count = export_tie_points_ply(chunk, tie_points_out)
    exported_cam_count = export_cameras_json(chunk, cam_to_mask, cameras_out)
    print(
        f"[MS] Exported {tie_point_count} tie points ({removed_noisy_tp} noisy filtered) "
        f"and {exported_cam_count} calibrated cameras.",
        flush=True,
    )

    rough_faces = None
    rough_verts = None
    rough_out_str = None
    if args.build_rough_mesh and args.rough_out:
        rough_out = Path(args.rough_out)
        rough_out.parent.mkdir(parents=True, exist_ok=True)
        chunk.buildDepthMaps(downscale=args.depth_downscale, filter_mode=filter_enum)
        build_model_kwargs = dict(
            surface_type=surface_enum,
            interpolation=interp_enum,
            face_count=face_map[args.face_count],
            source_data=source_enum,
            vertex_colors=False,
            build_texture=False,
        )
        if cam_to_mask:
            build_model_kwargs["volumetric_masks"] = not args.no_volumetric_masks
        try:
            chunk.buildModel(**build_model_kwargs)
        except TypeError:
            build_model_kwargs.pop("volumetric_masks", None)
            chunk.buildModel(**build_model_kwargs)
        except Exception as exc:  # Metashape raises a plain Exception("Empty model")
            # Strict volumetric masks carve with EVERY camera: a few misplaced cameras (turntable
            # rings aligned into the wrong spot) can carve the whole object away -> "Empty model".
            # Depth-map fusion without carving still gives the object; callers drop bad cameras later.
            if not build_model_kwargs.get("volumetric_masks") or "empty" not in str(exc).lower():
                raise
            print("[MS] Volumetric masks carved the model empty -> rebuilding without volumetric masks.", flush=True)
            build_model_kwargs["volumetric_masks"] = False
            chunk.model = None
            chunk.buildModel(**build_model_kwargs)
        doc.save()
        if chunk.model is None:
            raise RuntimeError("Metashape buildModel did not produce a rough mesh.")
        chunk.exportModel(
            path=str(rough_out),
            binary=False,
            precision=6,
            save_texture=False,
            save_uv=False,
            save_normals=True,
            save_colors=False,
            save_cameras=False,
            save_markers=False,
            format=obj_fmt,
            shift=Metashape.Vector([0.0, 0.0, 0.0]),
        )
        rough_faces = int(len(chunk.model.faces))
        rough_verts = int(len(chunk.model.vertices))
        rough_out_str = str(rough_out)

    metrics = {
        "metashape_version": str(Metashape.app.version),
        "total_photos": len(photo_paths),
        "disabled_blurry": disabled_blurry,
        "enabled_cameras": len(enabled_cameras),
        "aligned_cameras": len(aligned_cameras),
        "aligned_ratio": aligned_ratio,
        "masks_applied": len(cam_to_mask),
        "tie_points_count": tie_point_count,
        "removed_noisy_tie_points": removed_noisy_tp,
        "min_quality_threshold": args.min_quality,
        "calibration_groups": n_sensors,
        "focal_lengths_mm": sorted(focal_set),
        "adaptive_fitting": bool(adaptive),
        "mean_image_quality": (
            sum(quality_scores) / len(quality_scores) if quality_scores else None
        ),
        "tie_points_path": str(tie_points_out),
        "cameras_json_path": str(cameras_out),
        "rough_mesh_path": rough_out_str,
        "rough_mesh_faces": rough_faces,
        "rough_mesh_vertices": rough_verts,
        "project_path": str(project_path),
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    with metrics_out.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"[MS] Stage 2 Align complete in {metrics['elapsed_seconds']}s.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:
        print(f"[MS ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
