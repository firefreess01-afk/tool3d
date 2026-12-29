"""Metashape Pro 2.3.x script for Multi-Pose / 2-Sided Texture Projection (Modes A, B, C).

Supports 4 focused sub-commands via `--mode`:
  1. `rigid-multiface`:
     Merges aligned cameras from K poses into ONE unified Chunk in exact STL mm coordinates,
     imports the single standard `.stl` directly, builds UV + Texture once across all poses,
     and exports Master `.obj` (mm) + optional Web PBR `.glb` (200k faces + Normal + AO).
  2. `build-master-uv`:
     Imports the single standard `.stl` in exact mm coordinates, runs `buildUV` ONCE, and
     exports `master_with_uv.obj` (shared UV foundation for `thin-2sided` and `soft-deformable`).
  3. `project-shared-uv`:
     Opens a pose's immutable `project.psx` (saving to `project_textured.psx`), imports a
     UV-equipped OBJ (`master_with_uv.obj` or `warped_pose_k.obj`), SKIPS `buildUV` to keep
     100% shared UV layout, runs ONLY `buildTexture`, and exports `tex_pose_k.obj` + PNG(s).
  4. `export-web-glb-from-obj`:
     Imports the final blended Master `.obj` (with final blended PNG textures), creates a
     decimated web copy, bakes 4K Diffuse + NormalMap + OcclusionMap from the full-res STL,
     and exports the lightweight Web PBR `.glb` (meters).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import Metashape


def save_doc(doc, *path: str, tries: int = 6) -> None:
    """doc.save that waits out a file lock: a virus scanner or indexer holding the freshly written
    .files folder makes Metashape fail with "Access is denied" and would lose a finished build."""
    for i in range(tries):
        try:
            doc.save(*path)
            return
        except Exception as exc:
            if i == tries - 1 or not any(k in str(exc).lower() for k in ("denied", "being used", "can't replace")):
                raise
            print(f"[MS] Save blocked ({exc}); trying again in {2 * (i + 1)}s")
            time.sleep(2 * (i + 1))


def resolve_enum(enum_cls_name: str, member_name: str, fallbacks: list[str] | None = None):
    enum_cls = getattr(Metashape, enum_cls_name, None)
    if enum_cls is None:
        raise AttributeError(f"Metashape.{enum_cls_name} not found in API {Metashape.app.version}")
    for cand in [member_name] + (fallbacks or []):
        val = getattr(enum_cls, cand, None)
        if val is not None:
            return val
    raise AttributeError(f"None of {[member_name] + (fallbacks or [])} found on Metashape.{enum_cls_name}")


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
        print(f"[WARN] Could not configure GPU: {exc}", flush=True)
    return 0


def _mat3_mul_mat3(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _mat3_mul_vec3(A: list[list[float]], v: list[float]) -> list[float]:
    return [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]


def _transform_camera_matrix(m, scale: float, R: list[list[float]], t: list[float]):
    R_c = [[float(m[r, c]) for c in range(3)] for r in range(3)]
    c_ms = [float(m[r, 3]) for r in range(3)]
    R_new = _mat3_mul_mat3(R, R_c)
    Rc = _mat3_mul_vec3(R, c_ms)
    c_new = [scale * Rc[i] + t[i] for i in range(3)]
    return Metashape.Matrix(
        [
            [R_new[0][0], R_new[0][1], R_new[0][2], c_new[0]],
            [R_new[1][0], R_new[1][1], R_new[1][2], c_new[1]],
            [R_new[2][0], R_new[2][1], R_new[2][2], c_new[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _apply_masks_dir(chunk, masks_dir: Path, cameras_subset=None) -> int:
    if not masks_dir or not masks_dir.exists():
        return 0
    by_stem = {p.stem.lower(): p for p in masks_dir.glob("*") if p.is_file()}
    applied = 0
    cams = cameras_subset if cameras_subset is not None else chunk.cameras
    for cam in cams:
        if not cam.enabled or not cam.photo or not cam.photo.path:
            continue
        stem_l = Path(cam.photo.path).stem.lower()
        matched = by_stem.get(f"{stem_l}_mask") or by_stem.get(stem_l)
        if matched is not None:
            img = Metashape.Image.open(str(matched))
            mask = Metashape.Mask()
            mask.setImage(img)
            cam.mask = mask
            applied += 1
    return applied


def _set_chunk_region(chunk, bbox_min: list[float] | None, bbox_max: list[float] | None) -> None:
    if bbox_min and bbox_max:
        center = [0.5 * (bbox_min[i] + bbox_max[i]) for i in range(3)]
        size = [max(1.0, (bbox_max[i] - bbox_min[i]) * 1.25) for i in range(3)]
        chunk.region.center = Metashape.Vector(center)
        chunk.region.size = Metashape.Vector(size)
        chunk.region.rot = Metashape.Matrix.Diag([1.0, 1.0, 1.0])


def _export_web_pbr_glb(
    doc,
    chunk,
    master_model,
    out_glb: Path,
    target_faces: int,
    tex_size: int,
    bake_ao: bool,
    mapping_enum,
    gltf_fmt,
    jpeg_fmt,
) -> dict:
    t_web = time.time()
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    export_model = master_model
    baked_maps = ["DiffuseMap"]

    if len(master_model.faces) > target_faces:
        before_keys = {m.key for m in chunk.models}
        chunk.decimateModel(face_count=target_faces, model=master_model.key, replace_asset=False)
        new_models = [m for m in chunk.models if m.key not in before_keys]
        if new_models:
            web_model = new_models[-1]
            web_model.label = "web_glb_pbr"
            chunk.model = web_model
            chunk.buildUV(mapping_mode=mapping_enum, page_count=1, texture_size=tex_size)
            model_data = resolve_enum("DataSource", "ModelData")
            chunk.buildTexture(
                texture_size=tex_size,
                texture_type=Metashape.Model.DiffuseMap,
                source_data=model_data,
                source_asset=master_model.key,
                transfer_texture=True,
                fill_holes=True,
            )
            try:
                chunk.buildTexture(
                    texture_size=tex_size,
                    texture_type=Metashape.Model.NormalMap,
                    source_data=model_data,
                    source_asset=master_model.key,
                    transfer_texture=False,
                )
                baked_maps.append("NormalMap")
            except Exception as exc:
                print(f"[WARN] NormalMap bake skipped: {exc}", flush=True)
            if bake_ao:
                try:
                    chunk.buildTexture(
                        texture_size=tex_size,
                        texture_type=Metashape.Model.OcclusionMap,
                        source_data=model_data,
                        source_asset=master_model.key,
                        transfer_texture=False,
                    )
                    baked_maps.append("OcclusionMap")
                except Exception as exc:
                    print(f"[WARN] OcclusionMap bake skipped: {exc}", flush=True)
            export_model = web_model

    prev_mat = chunk.transform.matrix
    chunk.transform.matrix = Metashape.Matrix.Diag([0.001, 0.001, 0.001, 1.0])
    try:
        chunk.exportModel(
            path=str(out_glb),
            binary=True,
            texture_format=jpeg_fmt,
            save_texture=True,
            save_uv=True,
            save_normals=True,
            save_colors=False,
            save_cameras=False,
            save_markers=False,
            gltf_y_up=True,
            format=gltf_fmt,
            model=export_model.key,
        )
    finally:
        chunk.transform.matrix = prev_mat
        chunk.model = master_model
        save_doc(doc)

    return {
        "out_glb_path": str(out_glb),
        "faces": int(len(export_model.faces)),
        "texture_size": tex_size,
        "baked_maps": baked_maps,
        "size_mb": round(out_glb.stat().st_size / (1024 * 1024), 2) if out_glb.exists() else None,
        "elapsed_seconds": round(time.time() - t_web, 2),
    }


def _copy_sensor_calibration(dst_sensor, src_sensor) -> None:
    dst_sensor.width = src_sensor.width
    dst_sensor.height = src_sensor.height
    dst_sensor.type = src_sensor.type
    for s_attr in ("pixel_width", "pixel_height", "focal_length", "filmback_width", "filmback_height"):
        if hasattr(src_sensor, s_attr) and hasattr(dst_sensor, s_attr):
            try:
                val = getattr(src_sensor, s_attr)
                if val is not None:
                    setattr(dst_sensor, s_attr, val)
            except Exception:
                pass
    cal_src = src_sensor.calibration
    cal_copy = Metashape.Calibration()
    cal_copy.width = src_sensor.width
    cal_copy.height = src_sensor.height
    cal_copy.type = src_sensor.type
    for attr in ("f", "cx", "cy", "b1", "b2", "k1", "k2", "k3", "k4", "p1", "p2"):
        if hasattr(cal_src, attr) and hasattr(cal_copy, attr):
            setattr(cal_copy, attr, getattr(cal_src, attr))
    dst_sensor.user_calib = cal_copy
    dst_sensor.calibration = cal_copy
    dst_sensor.fixed = True


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Metashape Multi-Face / 2-Sided Texture Pipeline")
    parser.add_argument(
        "--mode",
        type=str,
        default="rigid-multiface",
        choices=["rigid-multiface", "build-master-uv", "project-shared-uv", "export-web-glb-from-obj"],
    )
    parser.add_argument("--project", type=str, default="", help="Project .psx path")
    parser.add_argument("--stl", type=str, default="", help="Standard STL or UV OBJ path")
    parser.add_argument("--poses-manifest", type=str, default="", help="JSON manifest for rigid-multiface")
    parser.add_argument("--transform-json", type=str, default="", help="Optional transform JSON for project-shared-uv")
    parser.add_argument("--disable-cameras-json", type=str, default="", help="Optional bad cameras JSON")
    parser.add_argument("--photo-paths-json", type=str, default="", help="Optional {label: path} of same-size photos to texture from")
    parser.add_argument("--eroded-masks-dir", type=str, default="", help="Optional eroded masks dir")
    parser.add_argument("--out-obj", type=str, default="", help="Output OBJ path")
    parser.add_argument("--out-glb", type=str, default="", help="Optional output Web PBR GLB path")
    parser.add_argument("--metrics-out", type=str, default="", help="Output metrics JSON path")
    parser.add_argument("--texture-size", type=int, default=8192)
    parser.add_argument("--page-count", type=int, default=2)
    parser.add_argument("--mapping-mode", type=str, default="GenericMapping")
    parser.add_argument("--blending-mode", type=str, default="MosaicBlending")
    parser.add_argument("--texture-format", type=str, default="PNG", choices=["PNG", "JPEG", "TIFF"])
    parser.add_argument("--no-ghosting-filter", action="store_true")
    parser.add_argument("--calibrate-colors", action="store_true", help="Even out exposure between photos before texturing")
    parser.add_argument("--no-fill-holes", action="store_true")
    parser.add_argument("--average-obj", type=str, default="", help="rigid-multiface: also export an AverageBlending texture on the same UV")
    parser.add_argument("--web-glb-faces", type=int, default=200000)
    parser.add_argument("--web-glb-tex-size", type=int, default=4096)
    parser.add_argument("--max-uv-faces", type=int, default=0, help="Optional cap on faces before buildUV (for synthetic meshes)")
    parser.add_argument("--no-web-glb-ao", action="store_true")
    parser.add_argument("--dry-run-check", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    t0 = time.time()

    mapping_enum = resolve_enum("MappingMode", args.mapping_mode, fallbacks=["GenericMapping"])
    blending_name = args.blending_mode if args.blending_mode.endswith("Blending") else f"{args.blending_mode}Blending"
    blending_enum = resolve_enum("BlendingMode", blending_name, fallbacks=["MosaicBlending", "NaturalBlending"])
    obj_fmt = resolve_enum("ModelFormat", "ModelFormatOBJ")
    stl_fmt = resolve_enum("ModelFormat", "ModelFormatSTL")
    gltf_fmt = resolve_enum("ModelFormat", "ModelFormatGLTF")
    tex_fmt_map = {
        "PNG": resolve_enum("ImageFormat", "ImageFormatPNG"),
        "JPEG": resolve_enum("ImageFormat", "ImageFormatJPEG"),
        "TIFF": resolve_enum("ImageFormat", "ImageFormatTIFF"),
    }
    tex_fmt_enum = tex_fmt_map[args.texture_format]
    source_images = resolve_enum("DataSource", "ImagesData")

    if args.dry_run_check:
        print(
            json.dumps(
                {
                    "script": "ms_multiface_texture.py",
                    "status": "ok",
                    "metashape_version": str(Metashape.app.version),
                    "activated": bool(Metashape.app.activated),
                    "modes": ["rigid-multiface", "build-master-uv", "project-shared-uv", "export-web-glb-from-obj"],
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if not Metashape.app.activated:
        raise RuntimeError("Metashape Pro license is not activated.")

    configure_gpu()
    metrics: dict = {"mode": args.mode, "metashape_version": str(Metashape.app.version)}

    # -------------------------------------------------------------------------
    # MODE 1: build-master-uv (generate ONE fixed Shared-UV OBJ from standard STL)
    # -------------------------------------------------------------------------
    if args.mode == "build-master-uv":
        out_obj = Path(args.out_obj)
        project_path = Path(args.project)
        project_path.parent.mkdir(parents=True, exist_ok=True)
        out_obj.parent.mkdir(parents=True, exist_ok=True)
        # Clear any stale lock / previous master_uv project from an interrupted run
        stale_files_dir = project_path.with_suffix(".files")
        if stale_files_dir.exists():
            for lck in stale_files_dir.rglob("lock"):
                try:
                    lck.unlink()
                except Exception:
                    pass
            try:
                shutil.rmtree(stale_files_dir, ignore_errors=True)
            except Exception:
                pass
        if project_path.exists():
            try:
                project_path.unlink()
            except Exception:
                pass

        doc = Metashape.Document()
        save_doc(doc, str(project_path))
        chunk = doc.addChunk()
        chunk.crs = None
        chunk.transform.matrix = Metashape.Matrix.Diag([1.0, 1.0, 1.0, 1.0])
        chunk.importModel(path=str(args.stl), format=stl_fmt, shift=Metashape.Vector([0.0, 0.0, 0.0]))
        if chunk.model is not None:
            print(f"[MS] Imported model: {len(chunk.model.faces):,} faces, {len(chunk.model.vertices):,} verts", flush=True)
            if args.max_uv_faces > 0:
                try:
                    chunk.model.fixTopology()
                    print(f"[MS] After fixTopology: {len(chunk.model.faces):,} faces, {len(chunk.model.vertices):,} verts", flush=True)
                except Exception as exc:
                    print(f"[WARN] fixTopology skipped: {exc}", flush=True)
                if len(chunk.model.faces) > args.max_uv_faces:
                    print(f"[MS] Decimating synthetic mesh {len(chunk.model.faces):,} -> {args.max_uv_faces:,} faces for fast clean UV...", flush=True)
                    chunk.decimateModel(face_count=args.max_uv_faces)
        print(f"[MS] Running buildUV ({args.mapping_mode}, {args.texture_size}px x {args.page_count})...", flush=True)
        chunk.buildUV(mapping_mode=mapping_enum, page_count=args.page_count, texture_size=args.texture_size)
        save_doc(doc)
        chunk.exportModel(
            path=str(out_obj),
            binary=False,
            precision=6,
            save_texture=False,
            save_uv=True,
            save_normals=True,
            save_colors=False,
            save_cameras=False,
            save_markers=False,
            format=obj_fmt,
            shift=Metashape.Vector([0.0, 0.0, 0.0]),
        )
        metrics.update(
            {
                "master_uv_obj": str(out_obj),
                "vertices": int(len(chunk.model.vertices)),
                "faces": int(len(chunk.model.faces)),
                "elapsed_seconds": round(time.time() - t0, 2),
            }
        )

    # -------------------------------------------------------------------------
    # MODE 2: rigid-multiface (merge all poses' cameras in STL mm space -> BuildTexture once)
    # -------------------------------------------------------------------------
    elif args.mode == "rigid-multiface":
        manifest = json.loads(Path(args.poses_manifest).read_text(encoding="utf-8"))
        out_obj = Path(args.out_obj)
        project_path = Path(args.project)
        project_path.parent.mkdir(parents=True, exist_ok=True)
        out_obj.parent.mkdir(parents=True, exist_ok=True)
        # Clear any stale lock / previous master_uv project from an interrupted run
        stale_files_dir = project_path.with_suffix(".files")
        if stale_files_dir.exists():
            for lck in stale_files_dir.rglob("lock"):
                try:
                    lck.unlink()
                except Exception:
                    pass
            try:
                shutil.rmtree(stale_files_dir, ignore_errors=True)
            except Exception:
                pass
        if project_path.exists():
            try:
                project_path.unlink()
            except Exception:
                pass

        doc = Metashape.Document()
        save_doc(doc, str(project_path))
        chunk = doc.addChunk()
        chunk.label = "merged_multiface"
        chunk.crs = None
        chunk.transform.matrix = Metashape.Matrix.Diag([1.0, 1.0, 1.0, 1.0])
        _set_chunk_region(chunk, manifest.get("stl_bbox_min"), manifest.get("stl_bbox_max"))

        total_added_cams = 0
        pose_summary: list[dict] = []
        cam_keys_by_pose: dict[str, set] = {}

        for pose_entry in manifest["poses"]:
            src_doc = Metashape.Document()
            src_doc.open(str(pose_entry["project_psx"]), read_only=True)
            src_chunk = src_doc.chunk
            bad_set = set(pose_entry.get("bad_cameras", []))
            t_info = pose_entry["transform"]
            scale = float(t_info["scale"])
            R = t_info["R"]
            t = t_info["t"]

            # Create dedicated calibrated sensors per pose in the merged chunk
            sensor_map = {}
            for s in src_chunk.sensors:
                new_s = chunk.addSensor()
                new_s.label = f"{pose_entry['pose_id']}_{s.label}"
                _copy_sensor_calibration(new_s, s)
                sensor_map[s.key] = new_s

            valid_src_cams = [
                c
                for c in src_chunk.cameras
                if c.enabled and c.transform is not None and c.label not in bad_set and c.photo and c.photo.path
            ]
            # Optional exposure-harmonised copies (core/pose_exposure.py): original path -> corrected path.
            photo_map = {str(k).lower(): str(v) for k, v in (pose_entry.get("photo_map") or {}).items()}

            def _use_path(c):
                orig = str(c.photo.path)
                alt = photo_map.get(str(Path(orig).resolve()).lower())
                return alt if alt and Path(alt).exists() else orig

            photo_paths = [_use_path(c) for c in valid_src_cams]
            src_by_path = {str(Path(_use_path(c)).resolve()).lower(): c for c in valid_src_cams}
            existing_keys = {c.key for c in chunk.cameras}
            if photo_paths:
                chunk.addPhotos(photo_paths)
            # Metashape may sort chunk.cameras alphabetically on addPhotos(), so slicing
            # chunk.cameras[before_n:] can grab cameras from earlier poses instead of newly added ones.
            added_cams = [c for c in chunk.cameras if c.key not in existing_keys]

            matched_count = 0
            for dst_cam in added_cams:
                dp = str(Path(dst_cam.photo.path).resolve()).lower() if (dst_cam.photo and dst_cam.photo.path) else ""
                src_cam = src_by_path.get(dp)
                if src_cam is None:
                    dst_cam.enabled = False
                    continue
                dst_cam.label = f"{pose_entry['pose_id']}_{src_cam.label}"
                dst_cam.sensor = sensor_map[src_cam.sensor.key]
                dst_cam.transform = _transform_camera_matrix(src_cam.transform, scale, R, t)
                dst_cam.enabled = True
                matched_count += 1

            eroded_dir = pose_entry.get("eroded_masks_dir")
            if eroded_dir:
                _apply_masks_dir(chunk, Path(eroded_dir), cameras_subset=added_cams)

            cam_keys_by_pose[pose_entry["pose_id"]] = {c.key for c in added_cams if c.enabled}
            total_added_cams += matched_count
            pose_summary.append({"pose_id": pose_entry["pose_id"], "merged_cameras": matched_count})
            print(
                f"[MS] Merged {matched_count}/{len(added_cams)} cameras from {pose_entry['pose_id']} into STL mm space.",
                flush=True,
            )

        chunk.importModel(path=str(args.stl), format=stl_fmt, shift=Metashape.Vector([0.0, 0.0, 0.0]))
        if chunk.model is not None:
            print(f"[MS] Imported model: {len(chunk.model.faces):,} faces, {len(chunk.model.vertices):,} verts", flush=True)
            if args.max_uv_faces > 0:
                try:
                    chunk.model.fixTopology()
                    print(f"[MS] After fixTopology: {len(chunk.model.faces):,} faces, {len(chunk.model.vertices):,} verts", flush=True)
                except Exception as exc:
                    print(f"[WARN] fixTopology skipped: {exc}", flush=True)
                if len(chunk.model.faces) > args.max_uv_faces:
                    print(f"[MS] Decimating synthetic mesh {len(chunk.model.faces):,} -> {args.max_uv_faces:,} faces for fast clean UV...", flush=True)
                    chunk.decimateModel(face_count=args.max_uv_faces)
        print(f"[MS] Running buildUV ({args.mapping_mode}, {args.texture_size}px x {args.page_count})...", flush=True)
        chunk.buildUV(mapping_mode=mapping_enum, page_count=args.page_count, texture_size=args.texture_size)
        bt_kwargs_rigid = dict(
            blending_mode=blending_enum,
            texture_size=args.texture_size,
            fill_holes=not args.no_fill_holes,
            ghosting_filter=not args.no_ghosting_filter,
            source_data=source_images,
        )
        def _build_and_export(path: Path) -> None:
            # Use downscale=1 (full 100% photo resolution) when supported by Metashape 2.3+,
            # matching project-shared-uv so high-frequency textures (woven rattan, embroidery) stay crisp.
            try:
                chunk.buildTexture(downscale=1, **bt_kwargs_rigid)
            except TypeError:
                chunk.buildTexture(**bt_kwargs_rigid)
            save_doc(doc)
            chunk.exportModel(
                path=str(path),
                binary=False,
                precision=6,
                texture_format=tex_fmt_enum,
                save_texture=True,
                save_uv=True,
                save_normals=True,
                save_colors=False,
                save_cameras=False,
                save_markers=False,
                format=obj_fmt,
                shift=Metashape.Vector([0.0, 0.0, 0.0]),
            )

        # Optional (core/rigid_primary_fill.py): texture twice on the same UV, primary pose cameras
        # only, then the other poses only; the orchestrator composites the second into the regions
        # the primary cannot see. No blending of two sessions on one surface.
        primary_fill = manifest.get("primary_fill") or {}
        primary_id = primary_fill.get("primary")
        if primary_id and primary_id in cam_keys_by_pose:
            prim_keys = cam_keys_by_pose[primary_id]
            usable = [c for c in chunk.cameras if c.enabled]
            for c in usable:
                c.enabled = c.key in prim_keys
            print(f"[MS] Primary-fill: texture from {primary_id} only ({len(prim_keys)} cameras)...", flush=True)
            _build_and_export(out_obj)
            for c in usable:
                c.enabled = c.key not in prim_keys
            fill_obj = Path(primary_fill["fill_obj"])
            print(f"[MS] Primary-fill: texture from the other poses ({len(usable) - len(prim_keys)} cameras)...", flush=True)
            _build_and_export(fill_obj)
            for c in usable:
                c.enabled = True
            save_doc(doc)
            metrics["primary_fill"] = {"primary": primary_id, "fill_obj": str(fill_obj)}
        else:
            if args.average_obj:  # first, so the project keeps the main texture
                print("[MS] Average-blend texture (fills what the mosaic leaves empty)...", flush=True)
                mosaic = bt_kwargs_rigid["blending_mode"]
                bt_kwargs_rigid["blending_mode"] = Metashape.AverageBlending
                _build_and_export(Path(args.average_obj))
                bt_kwargs_rigid["blending_mode"] = mosaic
            _build_and_export(out_obj)

        web_info = None
        if args.out_glb:
            web_info = _export_web_pbr_glb(
                doc,
                chunk,
                chunk.model,
                Path(args.out_glb),
                target_faces=args.web_glb_faces,
                tex_size=args.web_glb_tex_size,
                bake_ao=not args.no_web_glb_ao,
                mapping_enum=mapping_enum,
                gltf_fmt=gltf_fmt,
                jpeg_fmt=tex_fmt_map["JPEG"],
            )

        stem = out_obj.stem
        tex_files = sorted(
            str(p)
            for p in out_obj.parent.glob(f"{stem}*")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
            and "_cal_" not in p.stem  # colour-calibrated copies from an earlier run are not pages
        )
        metrics.update(
            {
                "total_merged_cameras": total_added_cams,
                "poses": pose_summary,
                "out_obj_path": str(out_obj),
                "out_glb_path": args.out_glb if args.out_glb else None,
                "web_glb_info": web_info,
                "texture_files": tex_files,
                "elapsed_seconds": round(time.time() - t0, 2),
            }
        )

    # -------------------------------------------------------------------------
    # MODE 3: project-shared-uv (project single pose texture WITHOUT rebuilding UV!)
    # -------------------------------------------------------------------------
    elif args.mode == "project-shared-uv":
        project_path = Path(args.project)
        out_obj = Path(args.out_obj)
        out_obj.parent.mkdir(parents=True, exist_ok=True)

        doc = Metashape.Document()
        doc.open(str(project_path))
        textured_psx = project_path.with_name(f"{project_path.stem}_shared_uv_tex.psx")
        save_doc(doc, str(textured_psx))
        chunk = doc.chunk

        if args.transform_json and Path(args.transform_json).exists():
            t_data = json.loads(Path(args.transform_json).read_text(encoding="utf-8"))
            chunk.crs = None
            chunk.transform.matrix = Metashape.Matrix.Diag([1.0, 1.0, 1.0, 1.0])
            for cam in chunk.cameras:
                if cam.transform is not None:
                    cam.transform = _transform_camera_matrix(
                        cam.transform, float(t_data["scale"]), t_data["R"], t_data["t"]
                    )
            _set_chunk_region(chunk, t_data.get("stl_bbox_min"), t_data.get("stl_bbox_max"))

        if args.photo_paths_json and Path(args.photo_paths_json).exists():
            swap = json.loads(Path(args.photo_paths_json).read_text(encoding="utf-8"))
            n_swap = 0
            for cam in chunk.cameras:
                new_path = swap.get(cam.label)
                if new_path and Path(new_path).is_file():
                    photo = cam.photo.copy()
                    photo.path = str(new_path)
                    cam.photo = photo
                    n_swap += 1
            print(f"[MS] Texturing from evened copies of {n_swap}/{len(swap)} photos.", flush=True)

        if args.disable_cameras_json and Path(args.disable_cameras_json).exists():
            disable_data = json.loads(Path(args.disable_cameras_json).read_text(encoding="utf-8"))
            bad_set = set(disable_data.get("bad_cameras", []))
            allow_bulk = bool(disable_data.get("allow_bulk_disable", False))
            enabled_aligned = [c for c in chunk.cameras if c.enabled and c.transform is not None]
            remaining = len(enabled_aligned) - sum(1 for c in enabled_aligned if c.label in bad_set)
            min_keep = 6 if allow_bulk else max(6, len(enabled_aligned) // 2)
            # Safety guard: never disable more than 50% unless explicitly requested (e.g. thin-sheet overhead filter)
            if bad_set and remaining >= min_keep:
                for cam in chunk.cameras:
                    if cam.label in bad_set:
                        cam.enabled = False
                print(
                    f"[MS] Disabled {len(enabled_aligned) - remaining}/{len(enabled_aligned)} cameras (kept {remaining} for texture projection).",
                    flush=True,
                )
            elif bad_set:
                print(
                    f"[MS] Skipping bulk camera disable ({len(bad_set)}/{len(enabled_aligned)} flagged) to preserve coverage.",
                    flush=True,
                )

        if args.eroded_masks_dir:
            _apply_masks_dir(chunk, Path(args.eroded_masks_dir))

        before_keys = {m.key for m in chunk.models}
        chunk.importModel(
            path=str(args.stl),
            format=obj_fmt,
            shift=Metashape.Vector([0.0, 0.0, 0.0]),
            replace_asset=False,
        )
        new_models = [m for m in chunk.models if m.key not in before_keys]
        chunk.model = new_models[-1] if new_models else chunk.models[-1]

        if args.calibrate_colors:
            chunk.calibrateColors(source_data=resolve_enum("DataSource", "ModelData"), white_balance=False)
            print("[MS] Photo exposure balanced (calibrateColors, no white balance).", flush=True)

        # CRITICAL: Do NOT call buildUV! Keep 100% Shared UV from imported OBJ!
        bt_kwargs = dict(
            blending_mode=blending_enum,
            texture_size=args.texture_size,
            fill_holes=False,
            ghosting_filter=not args.no_ghosting_filter,
            source_data=source_images,
        )
        try:
            chunk.buildTexture(downscale=1, **bt_kwargs)
        except TypeError:
            chunk.buildTexture(**bt_kwargs)
        save_doc(doc)
        chunk.exportModel(
            path=str(out_obj),
            binary=False,
            precision=6,
            texture_format=tex_fmt_enum,
            save_texture=True,
            save_uv=True,
            save_normals=True,
            save_colors=False,
            save_cameras=False,
            save_markers=False,
            format=obj_fmt,
            shift=Metashape.Vector([0.0, 0.0, 0.0]),
        )
        stem = out_obj.stem
        tex_files = sorted(
            str(p)
            for p in out_obj.parent.glob(f"{stem}*")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
            and "_cal_" not in p.stem  # colour-calibrated copies from an earlier run are not pages
        )
        metrics.update(
            {
                "out_obj_path": str(out_obj),
                "texture_files": tex_files,
                "elapsed_seconds": round(time.time() - t0, 2),
            }
        )

    # -------------------------------------------------------------------------
    # MODE 4: export-web-glb-from-obj (convert blended Master OBJ -> Web PBR GLB)
    # -------------------------------------------------------------------------
    elif args.mode == "export-web-glb-from-obj":
        project_path = Path(args.project)
        project_path.parent.mkdir(parents=True, exist_ok=True)
        doc = Metashape.Document()
        save_doc(doc, str(project_path))
        chunk = doc.addChunk()
        chunk.crs = None
        chunk.transform.matrix = Metashape.Matrix.Diag([1.0, 1.0, 1.0, 1.0])
        chunk.importModel(path=str(args.stl), format=obj_fmt, shift=Metashape.Vector([0.0, 0.0, 0.0]))
        save_doc(doc)

        web_info = _export_web_pbr_glb(
            doc,
            chunk,
            chunk.model,
            Path(args.out_glb),
            target_faces=args.web_glb_faces,
            tex_size=args.web_glb_tex_size,
            bake_ao=not args.no_web_glb_ao,
            mapping_enum=mapping_enum,
            gltf_fmt=gltf_fmt,
            jpeg_fmt=tex_fmt_map["JPEG"],
        )
        metrics.update({"web_glb_info": web_info, "elapsed_seconds": round(time.time() - t0, 2)})

    if args.metrics_out:
        m_path = Path(args.metrics_out)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[MS] Multiface mode '{args.mode}' finished in {metrics.get('elapsed_seconds', 0)}s.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:
        print(f"[MS ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
