"""Metashape Pro 2.3.x script (Stage 4): Project Texture directly onto Standard STL.

Supports two modes:
  1. Direct STL-Space Mode (`--direct-stl-space` + `--transform-json`):
     - Transforms Metashape cameras rigidly into exact STL mm space using (s, R, t)
       so the original standard `.stl` is imported directly without touching its vertices!
     - Optionally disables drifted cameras (`--disable-cameras-json`) detected by Silhouette IoU.
     - Optionally loads eroded masks (`--eroded-masks-dir`) to eliminate edge halo/fringing.
     - Runs BuildUV + BuildTexture and exports `.obj` in exact STL mm coordinates
       plus optional `.glb` in meters (glTF 2.0 standard).
  2. Legacy Aligned-OBJ Mode (`--aligned-stl` without `--direct-stl-space`):
     - Imports pre-transformed OBJ into Metashape chunk space and exports textured OBJ.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import Metashape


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


def _mat3_mul_mat3(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    return [
        [sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _mat3_mul_vec3(A: list[list[float]], v: list[float]) -> list[float]:
    return [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]


def apply_similarity_to_chunk_cameras(
    chunk,
    scale: float,
    R: list[list[float]],
    t: list[float],
    stl_bbox_min: list[float] | None = None,
    stl_bbox_max: list[float] | None = None,
) -> int:
    """Move all aligned cameras & tie points rigidly into exact STL mm coordinate space."""
    chunk.crs = None
    chunk.transform.matrix = Metashape.Matrix.Diag([1.0, 1.0, 1.0, 1.0])

    updated_cams = 0
    for cam in chunk.cameras:
        if cam.transform is None:
            continue
        m = cam.transform
        R_c = [[float(m[r, c]) for c in range(3)] for r in range(3)]
        c_ms = [float(m[r, 3]) for r in range(3)]

        R_new = _mat3_mul_mat3(R, R_c)
        Rc = _mat3_mul_vec3(R, c_ms)
        c_new = [scale * Rc[i] + t[i] for i in range(3)]

        cam.transform = Metashape.Matrix(
            [
                [R_new[0][0], R_new[0][1], R_new[0][2], c_new[0]],
                [R_new[1][0], R_new[1][1], R_new[1][2], c_new[1]],
                [R_new[2][0], R_new[2][1], R_new[2][2], c_new[2]],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        updated_cams += 1

    # Also move tie points so chunk bounding region & viewer stay consistent
    if chunk.tie_points and chunk.tie_points.points:
        for tp in chunk.tie_points.points:
            if not tp.valid or tp.coord is None or abs(tp.coord.w) < 1e-12:
                continue
            p = [float(tp.coord.x / tp.coord.w), float(tp.coord.y / tp.coord.w), float(tp.coord.z / tp.coord.w)]
            Rp = _mat3_mul_vec3(R, p)
            tp.coord = Metashape.Vector([scale * Rp[0] + t[0], scale * Rp[1] + t[1], scale * Rp[2] + t[2], 1.0])

    # Update chunk region tightly around STL bounding box
    if stl_bbox_min and stl_bbox_max:
        center = [0.5 * (stl_bbox_min[i] + stl_bbox_max[i]) for i in range(3)]
        size = [max(1.0, (stl_bbox_max[i] - stl_bbox_min[i]) * 1.25) for i in range(3)]
        chunk.region.center = Metashape.Vector(center)
        chunk.region.size = Metashape.Vector(size)
        chunk.region.rot = Metashape.Matrix.Diag([1.0, 1.0, 1.0])

    return updated_cams


def apply_eroded_masks(chunk, masks_dir: Path) -> int:
    """Replace camera masks with eroded masks before BuildTexture to remove edge halo."""
    masks_dir = Path(masks_dir)
    if not masks_dir.exists():
        return 0

    by_stem = {p.stem.lower(): p for p in masks_dir.glob("*") if p.is_file()}
    applied = 0
    for cam in chunk.cameras:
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


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Metashape Direct STL Texture Projection")
    parser.add_argument("--project", type=str, default="", help="Existing .psx project path")
    parser.add_argument("--aligned-stl", type=str, default="", help="Input STL or aligned OBJ path")
    parser.add_argument("--out-obj", type=str, default="", help="Output textured OBJ path")
    parser.add_argument("--out-glb", type=str, default="", help="Optional meters-scaled GLB output path")
    parser.add_argument("--web-glb-optimize", action="store_true", help="Decimate copy + bake Normal/AO for lightweight GLB")
    parser.add_argument("--web-glb-faces", type=int, default=200000, help="Target face count for web GLB")
    parser.add_argument("--web-glb-tex-size", type=int, default=4096, help="Texture size for web GLB")
    parser.add_argument("--no-web-glb-ao", action="store_true", help="Skip AO baking for web GLB")
    parser.add_argument("--metrics-out", type=str, default="", help="Output JSON metrics path")
    parser.add_argument("--direct-stl-space", action="store_true", help="Transform cameras into STL mm space")
    parser.add_argument("--transform-json", type=str, default="", help="JSON with scale, R, t, bbox")
    parser.add_argument("--disable-cameras-json", type=str, default="", help="JSON with bad_cameras list")
    parser.add_argument("--eroded-masks-dir", type=str, default="", help="Directory of eroded masks")
    parser.add_argument("--texture-size", type=int, default=8192, help="Texture width/height px")
    parser.add_argument("--page-count", type=int, default=2, help="Number of UV atlas pages")
    parser.add_argument("--mapping-mode", type=str, default="GenericMapping", help="UV MappingMode")
    parser.add_argument("--blending-mode", type=str, default="MosaicBlending", help="BlendingMode")
    parser.add_argument("--texture-format", type=str, default="PNG", choices=["PNG", "JPEG", "TIFF"])
    parser.add_argument("--no-ghosting-filter", action="store_true", help="Disable ghosting filter")
    parser.add_argument("--out-of-focus-filter", action="store_true", help="Enable out-of-focus filter")
    parser.add_argument("--no-fill-holes", action="store_true", help="Disable Metashape fill_holes")
    parser.add_argument("--dry-run-check", action="store_true", help="Validate API and exit")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    t0 = time.time()

    mapping_enum = resolve_enum("MappingMode", args.mapping_mode, fallbacks=["GenericMapping"])
    blending_name = args.blending_mode
    if not blending_name.endswith("Blending"):
        blending_name = f"{blending_name}Blending"
    blending_enum = resolve_enum(
        "BlendingMode",
        blending_name,
        fallbacks=["MosaicBlending", "NaturalBlending"],
    )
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
        info = {
            "script": "ms_project_texture.py",
            "status": "ok",
            "metashape_version": str(Metashape.app.version),
            "activated": bool(Metashape.app.activated),
            "mapping_mode": str(mapping_enum),
            "blending_mode": str(blending_enum),
            "texture_format": str(tex_fmt_enum),
            "supports_stl_import": stl_fmt is not None,
            "supports_glb_export": gltf_fmt is not None,
        }
        print(json.dumps(info, indent=2), flush=True)
        return 0

    if not Metashape.app.activated:
        raise RuntimeError("Metashape Pro license is not activated.")

    project_path = Path(args.project)
    model_path = Path(args.aligned_stl)
    out_obj = Path(args.out_obj)
    metrics_out = Path(args.metrics_out)

    if not project_path.exists():
        raise FileNotFoundError(f"Metashape project not found: {project_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    out_obj.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    gpu_count = configure_gpu()
    print(
        f"[MS] Texture projection | GPUs={gpu_count} | direct_stl={args.direct_stl_space} | "
        f"tex={args.texture_size}x{args.page_count} | blending={blending_name}",
        flush=True,
    )

    doc = Metashape.Document()
    doc.open(str(project_path))
    # Never mutate Stage 2's aligned `project.psx` in-place so `--resume` is 100% idempotent!
    textured_psx = project_path.with_name(f"{project_path.stem}_textured.psx")
    doc.save(str(textured_psx))
    chunk = doc.chunk
    if chunk is None:
        raise RuntimeError("Opened Metashape project has no active chunk.")

    # Direct STL-Space mode: transform cameras rigidly into exact STL mm space!
    transformed_cams = 0
    if args.direct_stl_space:
        if not args.transform_json or not Path(args.transform_json).exists():
            raise FileNotFoundError("Direct STL space mode requires --transform-json.")
        t_data = json.loads(Path(args.transform_json).read_text(encoding="utf-8"))
        transformed_cams = apply_similarity_to_chunk_cameras(
            chunk,
            scale=float(t_data["scale"]),
            R=t_data["R"],
            t=t_data["t"],
            stl_bbox_min=t_data.get("stl_bbox_min"),
            stl_bbox_max=t_data.get("stl_bbox_max"),
        )
        print(
            f"[MS] Transformed {transformed_cams} cameras into exact STL mm space "
            f"(scale={float(t_data['scale']):.6f}).",
            flush=True,
        )

    # Disable any drifted cameras flagged by Silhouette IoU audit
    disabled_bad_cams: list[str] = []
    if args.disable_cameras_json and Path(args.disable_cameras_json).exists():
        bad_info = json.loads(Path(args.disable_cameras_json).read_text(encoding="utf-8"))
        bad_set = set(bad_info.get("bad_cameras", []))
        if bad_set:
            for cam in chunk.cameras:
                if cam.label in bad_set and cam.enabled:
                    cam.enabled = False
                    disabled_bad_cams.append(cam.label)
            print(
                f"[MS] Disabled {len(disabled_bad_cams)} low-IoU camera(s): {', '.join(disabled_bad_cams)}",
                flush=True,
            )

    # Reload eroded masks before BuildTexture to eliminate background fringing on edges
    eroded_applied = 0
    if args.eroded_masks_dir:
        eroded_applied = apply_eroded_masks(chunk, Path(args.eroded_masks_dir))
        print(f"[MS] Applied eroded masks to {eroded_applied} active cameras.", flush=True)

    # Import model (STL directly in direct mode, or OBJ)
    import_fmt = stl_fmt if model_path.suffix.lower() == ".stl" else obj_fmt
    before_keys = {m.key for m in chunk.models}
    chunk.importModel(
        path=str(model_path),
        format=import_fmt,
        shift=Metashape.Vector([0.0, 0.0, 0.0]),
        replace_asset=False,
    )
    new_models = [m for m in chunk.models if m.key not in before_keys]
    chunk.model = new_models[-1] if new_models else chunk.models[-1]
    if chunk.model is None:
        raise RuntimeError("Failed to activate imported model in Metashape.")

    chunk.model.label = "standard_stl_textured"
    print(
        f"[MS] Imported active model: verts={len(chunk.model.vertices)}, faces={len(chunk.model.faces)}",
        flush=True,
    )

    # Build UV & Texture
    chunk.buildUV(
        mapping_mode=mapping_enum,
        page_count=args.page_count,
        texture_size=args.texture_size,
    )
    chunk.buildTexture(
        blending_mode=blending_enum,
        texture_size=args.texture_size,
        fill_holes=not args.no_fill_holes,
        ghosting_filter=not args.no_ghosting_filter,
        out_of_focus_filter=args.out_of_focus_filter,
        source_data=source_images,
    )
    doc.save()

    # Export OBJ in exact current coordinates (STL mm in direct mode)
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
    if not out_obj.exists():
        raise RuntimeError(f"Expected textured OBJ was not created: {out_obj}")

    # Optional GLB export scaled to meters (glTF 2.0 standard = meters)
    out_glb_str = None
    web_glb_info = None
    if args.out_glb:
        out_glb = Path(args.out_glb)
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        master_model = chunk.model
        export_model_obj = master_model
        glb_tex_fmt = tex_fmt_enum

        if args.web_glb_optimize and len(master_model.faces) > args.web_glb_faces:
            print(
                f"[MS] Building Web-Ready PBR GLB: decimate {len(master_model.faces)} -> "
                f"{args.web_glb_faces} faces + bake {args.web_glb_tex_size}px Diffuse/Normal/AO...",
                flush=True,
            )
            t_web = time.time()
            before_web_keys = {m.key for m in chunk.models}
            chunk.decimateModel(
                face_count=args.web_glb_faces,
                model=master_model.key,
                replace_asset=False,
            )
            web_models = [m for m in chunk.models if m.key not in before_web_keys]
            if web_models:
                web_model = web_models[-1]
                web_model.label = "web_glb_pbr"
                chunk.model = web_model

                chunk.buildUV(
                    mapping_mode=mapping_enum,
                    page_count=1,
                    texture_size=args.web_glb_tex_size,
                )
                model_data_src = resolve_enum("DataSource", "ModelData")
                # Transfer high-res Diffuse color from Master STL model
                chunk.buildTexture(
                    texture_size=args.web_glb_tex_size,
                    texture_type=Metashape.Model.DiffuseMap,
                    source_data=model_data_src,
                    source_asset=master_model.key,
                    transfer_texture=True,
                    fill_holes=True,
                )
                # Bake Normal Map from Master STL 3D geometry (transfer_texture=False!)
                baked_maps = ["DiffuseMap"]
                try:
                    chunk.buildTexture(
                        texture_size=args.web_glb_tex_size,
                        texture_type=Metashape.Model.NormalMap,
                        source_data=model_data_src,
                        source_asset=master_model.key,
                        transfer_texture=False,
                    )
                    baked_maps.append("NormalMap")
                except Exception as exc:
                    print(f"[WARN] NormalMap bake skipped: {exc}", flush=True)

                # Bake Ambient Occlusion map from Master STL 3D geometry (transfer_texture=False!)
                if not args.no_web_glb_ao:
                    try:
                        chunk.buildTexture(
                            texture_size=args.web_glb_tex_size,
                            texture_type=Metashape.Model.OcclusionMap,
                            source_data=model_data_src,
                            source_asset=master_model.key,
                            transfer_texture=False,
                        )
                        baked_maps.append("OcclusionMap")
                    except Exception as exc:
                        print(f"[WARN] OcclusionMap bake skipped: {exc}", flush=True)

                export_model_obj = web_model
                glb_tex_fmt = tex_fmt_map["JPEG"]
                web_glb_info = {
                    "faces": int(len(web_model.faces)),
                    "vertices": int(len(web_model.vertices)),
                    "texture_size": args.web_glb_tex_size,
                    "texture_format": "JPEG",
                    "baked_maps": baked_maps,
                    "elapsed_seconds": round(time.time() - t_web, 2),
                }
                print(
                    f"[MS] Web PBR model ready in {web_glb_info['elapsed_seconds']}s "
                    f"({web_glb_info['faces']} faces, maps={baked_maps}).",
                    flush=True,
                )

        prev_mat = chunk.transform.matrix
        if args.direct_stl_space:
            # Convert mm -> meters for standard glTF/GLB viewers
            chunk.transform.matrix = Metashape.Matrix.Diag([0.001, 0.001, 0.001, 1.0])
        try:
            chunk.exportModel(
                path=str(out_glb),
                binary=True,
                texture_format=glb_tex_fmt,
                save_texture=True,
                save_uv=True,
                save_normals=True,
                save_colors=False,
                save_cameras=False,
                save_markers=False,
                gltf_y_up=True,
                format=gltf_fmt,
                model=export_model_obj.key,
            )
            out_glb_str = str(out_glb)
            print(
                f"[MS] Exported GLB (meters): {out_glb} ({out_glb.stat().st_size / (1024*1024):.2f} MB)",
                flush=True,
            )
        finally:
            chunk.transform.matrix = prev_mat
            chunk.model = master_model
            doc.save()

    stem = out_obj.stem
    generated_textures = sorted(
        str(p)
        for p in out_obj.parent.glob(f"{stem}*")
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    )
    mtl_path = out_obj.with_suffix(".mtl")

    metrics = {
        "metashape_version": str(Metashape.app.version),
        "direct_stl_space": args.direct_stl_space,
        "transformed_cameras": transformed_cams,
        "disabled_bad_cameras": disabled_bad_cams,
        "eroded_masks_applied": eroded_applied,
        "out_obj_path": str(out_obj),
        "out_glb_path": out_glb_str,
        "web_glb_info": web_glb_info,
        "mtl_path": str(mtl_path) if mtl_path.exists() else None,
        "texture_files": generated_textures,
        "texture_size": args.texture_size,
        "page_count": args.page_count,
        "mapping_mode": str(mapping_enum),
        "blending_mode": str(blending_enum),
        "texture_format": args.texture_format,
        "model_vertices": int(len(chunk.model.vertices)),
        "model_faces": int(len(chunk.model.faces)),
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    with metrics_out.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"[MS] Texture projection complete in {metrics['elapsed_seconds']}s.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:
        print(f"[MS ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
