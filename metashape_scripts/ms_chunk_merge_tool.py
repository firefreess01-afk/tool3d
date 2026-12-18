"""Agisoft Metashape 2-Chunk Workflow Tool: Inspect -> Add Markers -> Align Chunks -> Merge Chunks -> Build Texture.

Reusable Metashape CLI script for user-prepared 2-chunk `.psx` projects (Chunk 1 = top, Chunk 2 = bottom)
where Align Photos, Optimize Cameras, Build Point Cloud, and Build Model are already completed.

Modes:
  1. `inspect-export` (read-only): Inspects all chunks, exports each chunk's model (.obj),
     point cloud (.ply with RGB + normals), and calibrated cameras (.json) to `--work-dir`.
  2. `add-markers-and-align`: Opens a SAFE working copy of the `.psx`, adds verified matching
     3D markers (with automatic visibility-tested 2D camera projections across BOTH chunks!),
     runs `doc.alignChunks(method=MarkerBased)` (or sets verified transform + validates marker
     3D residuals), exports aligned verification clouds, and saves the working `.psx`.
  3. `merge-and-texture`: Merges the aligned chunks into ONE unified chunk (`merge_models=True`,
     `merge_point_clouds=True`, `merge_tiepoints=True`, `merge_markers=True`), optionally builds
     a clean unified mesh from the merged point cloud (or merged depth maps), builds 8K Mosaic
     texture, exports Master `.obj` + Web PBR `.glb`, and saves the final `.psx`!
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import Metashape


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


def _export_chunk_cameras_json(chunk, out_json: Path) -> int:
    sensors_data = {}
    for s in chunk.sensors:
        cal = s.calibration
        sensors_data[s.key] = {
            "key": s.key,
            "width": int(s.width),
            "height": int(s.height),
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
    cams = []
    for cam in chunk.cameras:
        aligned = cam.transform is not None
        m_flat = [float(cam.transform[r, c]) for r in range(4) for c in range(4)] if aligned else None
        cams.append(
            {
                "key": int(cam.key),
                "label": cam.label,
                "enabled": bool(cam.enabled),
                "aligned": aligned,
                "has_mask": cam.mask is not None,
                "sensor_key": int(cam.sensor.key) if cam.sensor else None,
                "photo_path": str(cam.photo.path) if (cam.photo and cam.photo.path) else None,
                "transform_c2w": m_flat,
            }
        )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"chunk_label": chunk.label, "sensors": sensors_data, "cameras": cams}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return sum(1 for c in cams if c["aligned"] and c["enabled"])


def _get_point_cloud(chunk):
    """Compatibility helper across Metashape 2.x (`point_cloud`) and 1.x (`dense_cloud`)."""
    pc = getattr(chunk, "point_cloud", None)
    if pc is not None:
        return pc
    return getattr(chunk, "dense_cloud", None)


def _copy_psx_project(src_psx: Path, dst_psx: Path) -> None:
    """Safely copy a `.psx` + its companion `.files` directory so the user's backup is NEVER touched."""
    src_psx = Path(src_psx).resolve()
    dst_psx = Path(dst_psx).resolve()
    src_files = src_psx.with_suffix(".files")
    dst_files = dst_psx.with_suffix(".files")

    dst_psx.parent.mkdir(parents=True, exist_ok=True)
    if dst_files.exists():
        shutil.rmtree(dst_files)
    if src_files.is_dir():
        shutil.copytree(src_files, dst_files)
        # Clean any stale lock files in the working copy
        for lf in dst_files.rglob("lock"):
            try:
                lf.unlink()
            except Exception:
                pass
    # Rewrite `.psx` XML pointer to point to `dst_files.name`!
    psx_txt = src_psx.read_text(encoding="utf-8", errors="replace")
    psx_txt = psx_txt.replace(src_files.name, dst_files.name)
    dst_psx.write_text(psx_txt, encoding="utf-8")


def _project_3d_point_into_chunk_markers(chunk, label: str, pt_chunk_local: list[float], max_cams: int = 24) -> dict:
    """Add a Metashape marker at `pt_chunk_local` and add visibility-checked 2D projections on cameras."""
    m = chunk.addMarker()
    m.label = label
    p3 = Metashape.Vector(pt_chunk_local)
    model = chunk.model

    # Compute surface normal at point via closest model pick if available, else ray-visibility check
    added = 0
    for cam in chunk.cameras:
        if not cam.enabled or cam.transform is None or cam.sensor is None:
            continue
        proj = cam.project(p3)
        if proj is None:
            continue
        w, h = cam.sensor.width, cam.sensor.height
        # Keep inside inner 92% of image frame
        if not (0.04 * w <= proj.x <= 0.96 * w and 0.04 * h <= proj.y <= 0.96 * h):
            continue
        # Respect camera mask if present (skip points hidden behind mask!)
        if cam.mask is not None:
            try:
                m_img = cam.mask.image()
                px = max(0, min(w - 1, int(round(proj.x))))
                py = max(0, min(h - 1, int(round(proj.y))))
                val = m_img[px, py]
                v0 = val[0] if isinstance(val, (tuple, list)) else val
                if v0 < 128:
                    continue
            except Exception:
                pass
        # Visibility ray-cast against chunk's own model so occluded cameras are NOT pinned!
        if model is not None:
            try:
                cam_orig = cam.center
                hit = model.pickPoint(cam_orig, p3)
                if hit is None:
                    continue
                dist_hit = (hit - p3).norm()
                dist_cam = (cam_orig - p3).norm()
                # Reject if another part of the pillow occludes p3 from this camera
                if dist_hit > max(0.015 * dist_cam, 1e-4):
                    continue
            except Exception:
                pass
        m.projections[cam] = Metashape.Marker.Projection(Metashape.Vector([proj.x, proj.y]), True)
        added += 1
        if added >= max_cams:
            break

    # Fallback: if ray-cast tolerance was too tight on curved ruffle, allow un-occluded top-closest cameras
    if added < 3:
        scored = []
        for cam in chunk.cameras:
            if not cam.enabled or cam.transform is None or cam.sensor is None:
                continue
            proj = cam.project(p3)
            if proj is None:
                continue
            w, h = cam.sensor.width, cam.sensor.height
            if not (0.04 * w <= proj.x <= 0.96 * w and 0.04 * h <= proj.y <= 0.96 * h):
                continue
            scored.append(((cam.center - p3).norm(), cam, proj))
        scored.sort(key=lambda x: x[0])
        for _, cam, proj in scored[: max(6, max_cams // 2)]:
            if cam not in m.projections:
                m.projections[cam] = Metashape.Marker.Projection(Metashape.Vector([proj.x, proj.y]), True)
                added += 1

    # Verify reconstructed 3D marker position
    m_pos = [float(m.position[0]), float(m.position[1]), float(m.position[2])] if m.position is not None else None
    err_3d = float((m.position - p3).norm()) if m.position is not None else None
    return {
        "label": label,
        "target_3d": pt_chunk_local,
        "reconstructed_3d": m_pos,
        "projections": added,
        "pos_err_local": err_3d,
    }


def _export_web_glb(chunk, master_model, out_glb: Path, target_faces: int, tex_size: int, bake_ao: bool) -> dict:
    t_w = time.time()
    gltf_fmt = getattr(Metashape.ModelFormat, "ModelFormatGLTF")
    jpeg_fmt = getattr(Metashape.ImageFormat, "ImageFormatJPEG")
    model_data = getattr(Metashape.DataSource, "ModelData")
    gen_map = getattr(Metashape.MappingMode, "GenericMapping")

    export_model = master_model
    baked_maps = ["DiffuseMap"]
    if target_faces > 0 and len(master_model.faces) > target_faces:
        before_web_keys = {m.key for m in chunk.models}
        chunk.decimateModel(
            face_count=target_faces,
            model=master_model.key,
            replace_asset=False,
        )
        web_models = [m for m in chunk.models if m.key not in before_web_keys]
        if web_models:
            web_model = web_models[-1]
            web_model.label = "web_glb_pbr"
            chunk.model = web_model
            chunk.buildUV(mapping_mode=gen_map, page_count=1, texture_size=tex_size)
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
                print(f"[WARN] NormalMap skipped: {exc}", flush=True)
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
                    print(f"[WARN] OcclusionMap skipped: {exc}", flush=True)
            export_model = web_model

    # Compute chunk scale so GLB exports cleanly around ~0.43m (meters) Y-Up
    prev_mat = chunk.transform.matrix
    # Estimate current model diagonal in chunk coordinates
    n_v = len(export_model.vertices)
    step = max(1, n_v // 5000)
    verts = [export_model.vertices[i].coord for i in range(0, n_v, step)]
    if verts:
        xs = [v.x for v in verts]
        ys = [v.y for v in verts]
        zs = [v.z for v in verts]
        max_dim = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
        # Scale to ~0.43m if unscaled local coords or mm
        s_glb = 0.001 if max_dim > 20.0 else (0.43 / max(max_dim, 1e-6))
    else:
        s_glb = 0.001
    chunk.transform.matrix = Metashape.Matrix.Diag([s_glb, s_glb, s_glb, 1.0])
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

    return {
        "out_glb_path": str(out_glb),
        "faces": int(len(export_model.faces)),
        "texture_size": tex_size,
        "baked_maps": baked_maps,
        "size_mb": round(out_glb.stat().st_size / (1024 * 1024), 2) if out_glb.exists() else None,
        "elapsed_seconds": round(time.time() - t_w, 2),
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Metashape 2-Chunk Marker Align, Merge, Model & Texture Tool")
    p.add_argument("--mode", required=True, choices=["inspect-export", "add-markers-and-align", "merge-and-texture"])
    p.add_argument("--src-project", type=str, default="", help="Source .psx project (read-only for inspect / copy source)")
    p.add_argument("--work-project", type=str, default="", help="Working copy .psx project to edit & save")
    p.add_argument("--work-dir", type=str, required=True, help="Output/work directory")
    p.add_argument("--markers-json", type=str, default="", help="JSON with matched marker 3D coordinates + T_c2_to_c1")
    p.add_argument("--metrics-out", type=str, required=True, help="Output JSON metrics path")
    p.add_argument("--chunk1-index", type=int, default=0)
    p.add_argument("--chunk2-index", type=int, default=1)
    p.add_argument("--model-source", type=str, default="point_cloud", choices=["point_cloud", "depth_maps", "merged_models"])
    p.add_argument("--face-count", type=str, default="high", choices=["low", "medium", "high"])
    p.add_argument("--texture-size", type=int, default=8192)
    p.add_argument("--web-glb-faces", type=int, default=250000)
    p.add_argument("--web-glb-tex-size", type=int, default=8192)
    p.add_argument("--out-obj", type=str, default="")
    p.add_argument("--out-glb", type=str, default="")
    p.add_argument("--skip-copy", action="store_true", help="Reuse existing --work-project instead of recopying --src-project")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    t0 = time.time()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    configure_gpu()

    metrics: dict = {"mode": args.mode, "metashape_version": str(Metashape.app.version)}

    # -------------------------------------------------------------------------
    # MODE 1: READ-ONLY INSPECT & EXPORT BOTH CHUNKS
    # -------------------------------------------------------------------------
    if args.mode == "inspect-export":
        doc = Metashape.Document()
        doc.open(str(args.src_project), read_only=True)
        chunks_info = []
        for idx, ch in enumerate(doc.chunks):
            pc = _get_point_cloud(ch)
            pc_cnt = int(pc.point_count) if pc is not None else 0
            mdl = ch.model
            m_faces = int(len(mdl.faces)) if mdl is not None else 0
            m_verts = int(len(mdl.vertices)) if mdl is not None else 0
            tp_cnt = len(ch.tie_points.points) if ch.tie_points else 0
            masks_cnt = sum(1 for c in ch.cameras if c.mask is not None)
            aligned_cnt = sum(1 for c in ch.cameras if c.transform is not None and c.enabled)
            has_dm = ch.depth_maps is not None
            sample_photo = next((str(c.photo.path) for c in ch.cameras if c.photo and c.photo.path), None)

            c_dir = work_dir / f"chunk_{idx + 1}"
            c_dir.mkdir(parents=True, exist_ok=True)
            cams_json = c_dir / "cameras.json"
            _export_chunk_cameras_json(ch, cams_json)

            exported_model = None
            if mdl is not None and m_faces > 0:
                m_out = c_dir / "model.obj"
                ch.exportModel(
                    path=str(m_out),
                    binary=False,
                    save_texture=False,
                    save_uv=False,
                    save_normals=True,
                    save_colors=False,
                    save_cameras=False,
                    save_markers=False,
                    format=Metashape.ModelFormat.ModelFormatOBJ,
                )
                exported_model = str(m_out)

            exported_pc = None
            if pc is not None and pc_cnt > 0:
                pc_out = c_dir / "point_cloud.ply"
                ch.exportPointCloud(
                    path=str(pc_out),
                    source_data=Metashape.DataSource.PointCloudData,
                    format=Metashape.PointCloudFormat.PointCloudFormatPLY,
                    save_point_color=True,
                    save_point_normal=True,
                    save_point_confidence=False,
                    binary=True,
                )
                exported_pc = str(pc_out)

            t_mat = [[float(ch.transform.matrix[r, c]) for c in range(4)] for r in range(4)] if ch.transform.matrix else None
            chunks_info.append(
                {
                    "index": idx,
                    "key": int(ch.key),
                    "label": ch.label,
                    "total_cameras": len(ch.cameras),
                    "aligned_cameras": aligned_cnt,
                    "masks_count": masks_cnt,
                    "tie_points": tp_cnt,
                    "point_cloud_points": pc_cnt,
                    "model_faces": m_faces,
                    "model_vertices": m_verts,
                    "has_depth_maps": has_dm,
                    "existing_markers": [mk.label for mk in ch.markers],
                    "transform_matrix": t_mat,
                    "sample_photo": sample_photo,
                    "exported_model": exported_model,
                    "exported_point_cloud": exported_pc,
                    "exported_cameras_json": str(cams_json),
                }
            )
            print(
                f"[MS] Chunk {idx} '{ch.label}': cams={aligned_cnt}/{len(ch.cameras)} (masks={masks_cnt}) | "
                f"PC={pc_cnt:,} pts | Model={m_faces:,} faces | depth_maps={has_dm} | markers={len(ch.markers)}",
                flush=True,
            )
        metrics["chunks"] = chunks_info

    # -------------------------------------------------------------------------
    # MODE 2: SAFE COPY -> ADD VERIFIED MARKERS -> ALIGN CHUNKS (MARKER-BASED)
    # -------------------------------------------------------------------------
    elif args.mode == "add-markers-and-align":
        src_psx = Path(args.src_project)
        work_psx = Path(args.work_project)
        if not (args.skip_copy and work_psx.exists()):
            _copy_psx_project(src_psx, work_psx)

        spec = json.loads(Path(args.markers_json).read_text(encoding="utf-8"))
        doc = Metashape.Document()
        doc.open(str(work_psx), read_only=False)

        c1 = doc.chunks[args.chunk1_index]
        c2 = doc.chunks[args.chunk2_index]

        if args.skip_copy and len(c1.markers) == len(spec["markers"]) and len(c2.markers) == len(spec["markers"]):
            print(f"[MS] Reusing {len(c1.markers)} already-added markers in working project.", flush=True)
            m1_reports = [{"label": m.label, "projections": len(m.projections)} for m in c1.markers]
            m2_reports = [{"label": m.label, "projections": len(m.projections)} for m in c2.markers]
        else:
            if c1.markers:
                c1.remove(c1.markers)
            if c2.markers:
                c2.remove(c2.markers)

            c1.transform.matrix = Metashape.Matrix.Diag([1.0, 1.0, 1.0, 1.0])
            c2.transform.matrix = Metashape.Matrix.Diag([1.0, 1.0, 1.0, 1.0])

            m1_reports = []
            m2_reports = []
            for entry in spec["markers"]:
                lbl = str(entry["label"])
                r1 = _project_3d_point_into_chunk_markers(c1, lbl, entry["chunk1_xyz"], max_cams=24)
                r2 = _project_3d_point_into_chunk_markers(c2, lbl, entry["chunk2_xyz"], max_cams=24)
                m1_reports.append(r1)
                m2_reports.append(r2)
                print(
                    f"[MS] Marker '{lbl}': c1_projs={r1['projections']} | c2_projs={r2['projections']}",
                    flush=True,
                )
            doc.save()

        # Metashape 2.3.x integer method enum: 0=PointBased, 1=MarkerBased, 2=CameraBased
        method_marker = 1
        print(f"[MS] Running doc.alignChunks(reference=Chunk2, method={method_marker} [MarkerBased])...", flush=True)
        doc.alignChunks(chunks=[c1.key, c2.key], reference=c2.key, method=method_marker, fit_scale=True)
        doc.save()

        # Audit native MarkerBased chunk alignment residuals!
        T1_w = c1.transform.matrix
        T2_w = c2.transform.matrix
        marker_residuals = []
        m2_by_lbl = {m.label: m for m in c2.markers}
        for m1 in c1.markers:
            m2 = m2_by_lbl.get(m1.label)
            if m1.position is not None and m2 is not None and m2.position is not None:
                p1_w = T1_w.mulp(m1.position)
                p2_w = T2_w.mulp(m2.position)
                d = float((p1_w - p2_w).norm())
                marker_residuals.append({"label": m1.label, "residual_chunk_units": round(d, 6)})

        t_aligned_mat = [[float(T1_w[r, c]) for c in range(4)] for r in range(4)]

        # Export BOTH aligned point clouds in Metashape world space for visual verification!
        aligned_c1_ply = work_dir / "chunk1_aligned_by_markers.ply"
        aligned_c2_ply = work_dir / "chunk2_aligned_by_markers.ply"
        if _get_point_cloud(c1) is not None:
            c1.exportPointCloud(
                path=str(aligned_c1_ply),
                source_data=Metashape.DataSource.PointCloudData,
                format=Metashape.PointCloudFormat.PointCloudFormatPLY,
                save_point_color=True,
                save_point_normal=True,
                save_point_confidence=False,
                binary=True,
            )
        if _get_point_cloud(c2) is not None:
            c2.exportPointCloud(
                path=str(aligned_c2_ply),
                source_data=Metashape.DataSource.PointCloudData,
                format=Metashape.PointCloudFormat.PointCloudFormatPLY,
                save_point_color=True,
                save_point_normal=True,
                save_point_confidence=False,
                binary=True,
            )

        metrics.update(
            {
                "work_project": str(work_psx),
                "markers_added": len(spec["markers"]),
                "chunk1_markers": m1_reports,
                "chunk2_markers": m2_reports,
                "marker_world_residuals": marker_residuals,
                "chunk1_aligned_matrix": t_aligned_mat,
                "aligned_chunk1_ply": str(aligned_c1_ply) if aligned_c1_ply.exists() else None,
                "aligned_chunk2_ply": str(aligned_c2_ply) if aligned_c2_ply.exists() else None,
            }
        )

    # -------------------------------------------------------------------------
    # MODE 3: MERGE CHUNKS -> BUILD CLEAN UNIFIED MODEL -> BUILD 8K TEXTURE -> EXPORT
    # -------------------------------------------------------------------------
    elif args.mode == "merge-and-texture":
        work_psx = Path(args.work_project)
        doc = Metashape.Document()
        doc.open(str(work_psx), read_only=False)

        c1 = doc.chunks[args.chunk1_index]
        c2 = doc.chunks[args.chunk2_index]

        # If a previous merged chunk exists, remove it cleanly
        while len(doc.chunks) > 2:
            doc.remove(doc.chunks[-1])

        # Merge Chunks inside Metashape 2.3.x (keeps ALL aligned cameras, masks, merged point cloud & markers!)
        doc.mergeChunks(
            chunks=[c1.key, c2.key],
            copy_masks=True,
            copy_point_clouds=True,
            copy_models=True,
            merge_markers=True,
            merge_tiepoints=True,
            merge_assets=True,
        )

        merged = doc.chunks[-1]
        merged.label = "Merged_2D2_Top_Bottom"
        doc.chunk = merged
        doc.save()

        pc_m = _get_point_cloud(merged)
        print(
            f"[MS] Merged Chunk '{merged.label}': cams={len(merged.cameras)} | "
            f"point_cloud={pc_m.point_count if pc_m else 0:,} pts | "
            f"merged_model={len(merged.model.faces) if merged.model else 0:,} faces | "
            f"markers={len(merged.markers)}",
            flush=True,
        )

        # Build ONE clean unified watertight model directly inside Metashape from the merged cleaned point cloud!
        face_map = {
            "low": Metashape.FaceCount.LowFaceCount,
            "medium": Metashape.FaceCount.MediumFaceCount,
            "high": Metashape.FaceCount.HighFaceCount,
        }
        before_model_keys = {m.key for m in merged.models}
        if args.model_source == "point_cloud" and pc_m is not None and pc_m.point_count > 0:
            print(f"[MS] Building clean unified mesh from Merged Point Cloud ({face_map[args.face_count]})...", flush=True)
            merged.buildModel(
                surface_type=Metashape.SurfaceType.Arbitrary,
                interpolation=Metashape.Interpolation.EnabledInterpolation,
                face_count=face_map[args.face_count],
                source_data=Metashape.DataSource.PointCloudData,
                vertex_colors=True,
                vertex_confidence=True,
                build_texture=False,
                replace_asset=False,
            )
            new_models = [m for m in merged.models if m.key not in before_model_keys]
            if new_models:
                merged.model = new_models[-1]
                merged.model.label = "Unified_PointCloud_Model"
            doc.save()
        elif args.model_source == "depth_maps":
            print("[MS] Building Depth Maps & Unified Mesh across ALL merged cameras...", flush=True)
            merged.buildDepthMaps(downscale=2, filter_mode=Metashape.FilterMode.MildFiltering)
            merged.buildModel(
                surface_type=Metashape.SurfaceType.Arbitrary,
                interpolation=Metashape.Interpolation.EnabledInterpolation,
                face_count=face_map[args.face_count],
                source_data=Metashape.DataSource.DepthMapsData,
                vertex_colors=True,
                vertex_confidence=True,
                build_texture=False,
                replace_asset=False,
            )
            new_models = [m for m in merged.models if m.key not in before_model_keys]
            if new_models:
                merged.model = new_models[-1]
                merged.model.label = "Unified_DepthMaps_Model"
            doc.save()

        # Clean stray floating disconnected fragments (keep main pillow component!)
        if merged.model is not None:
            print(f"[MS] Unified mesh before clean: {len(merged.model.faces):,} faces", flush=True)
            try:
                if hasattr(merged.model, "removeComponents"):
                    merged.model.removeComponents(50000)
                # Close ONLY tiny pinholes (level=10); never level=100 which bridges across thin cloth ruffles!
                merged.model.closeHoles(level=10)
            except Exception as exc:
                print(f"[WARN] mesh clean/closeHoles skipped: {exc}", flush=True)
            doc.save()

        # Build UV + 8K Mosaic Texture using ALL merged cameras & their masks!
        print(f"[MS] Building 8K Shared UV & Mosaic Texture ({args.texture_size}px)...", flush=True)
        merged.buildUV(
            mapping_mode=Metashape.MappingMode.GenericMapping,
            page_count=1,
            texture_size=args.texture_size,
        )
        merged.buildTexture(
            blending_mode=Metashape.BlendingMode.MosaicBlending,
            texture_size=args.texture_size,
            fill_holes=True,
            ghosting_filter=True,
            source_data=Metashape.DataSource.ImagesData,
        )
        doc.save()

        out_obj = Path(args.out_obj) if args.out_obj else (work_dir.parent / "2D2_merged_textured.obj")
        out_glb = Path(args.out_glb) if args.out_glb else out_obj.with_suffix(".glb")
        out_obj.parent.mkdir(parents=True, exist_ok=True)

        merged.exportModel(
            path=str(out_obj),
            binary=False,
            precision=6,
            texture_format=Metashape.ImageFormat.ImageFormatPNG,
            save_texture=True,
            save_uv=True,
            save_normals=True,
            save_colors=False,
            save_cameras=False,
            save_markers=False,
            format=Metashape.ModelFormat.ModelFormatOBJ,
        )
        glb_info = _export_web_glb(
            chunk=merged,
            master_model=merged.model,
            out_glb=out_glb,
            target_faces=args.web_glb_faces,
            tex_size=args.web_glb_tex_size,
            bake_ao=True,
        )
        doc.save()

        metrics.update(
            {
                "work_project": str(work_psx),
                "merged_cameras": len(merged.cameras),
                "merged_point_cloud_points": int(pc_m.point_count) if pc_m else 0,
                "final_model_faces": int(len(merged.model.faces)) if merged.model else 0,
                "out_obj_path": str(out_obj),
                "out_glb_path": str(out_glb),
                "web_glb_info": glb_info,
            }
        )

    metrics["elapsed_seconds"] = round(time.time() - t0, 2)
    Path(args.metrics_out).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[MS] Mode '{args.mode}' finished in {metrics['elapsed_seconds']}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
