"""Metashape Pro 2.3.x script: one chunk per pose -> Align Chunks -> Merge Chunks -> mesh.

The operator workflow for flipped soft objects with straps (handbags): each pose (mat-tren,
mat-duoi) is aligned in its OWN chunk (the table backdrop helps inside one pose), then the
chunks are registered on the object's own matching points (Align Chunks, point based, masked)
and merged into one chunk. Depth maps + mesh are built on the merged chunk WITHOUT volumetric
masks by default, so straps that hang differently in each pose are not carved away.

Outputs: project .psx, merged cameras.json (internal frame = mesh frame), tie_points.ply,
merged mesh OBJ, metrics JSON with per-pose aligned counts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import Metashape

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ms_align_and_rough import (  # noqa: E402
    apply_masks_from_dir,
    collect_photos,
    configure_gpu,
    export_cameras_json,
    export_tie_points_ply,
    gradual_selection_filter,
    resolve_enum,
)


def _gpu_retry(fn, *a, **kw):
    """Run a Metashape step; on GPU memory failure (another Metashape holding VRAM) retry on CPU."""
    try:
        return fn(*a, **kw)
    except Exception as exc:
        msg = str(exc).lower()
        if not any(s in msg for s in ("tile size", "out of memory", "vram", "cuda", "opencl", "gpu")):
            raise
        print(f"[WARN] GPU step failed ({exc}); retrying on CPU.", flush=True)
        Metashape.app.gpu_mask = 0
        Metashape.app.cpu_enable = True
        return fn(*a, **kw)


def _ensure_masks(chunk, cam_to_mask: dict[str, str]) -> int:
    """Attach masks per camera where missing. Batch `generateMasks` can land on the document's
    active chunk instead of this one (seen: pose-2 chunk ended with 0 masks -> its depth maps
    kept the table and doubled the bag's lower walls)."""
    n = 0
    for cam in chunk.cameras:
        path = cam_to_mask.get(cam.label)
        if cam.mask is None and path:
            m = Metashape.Mask()
            m.setImage(Metashape.Image.open(path))
            cam.mask = m
            n += 1
    return n


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Per-pose chunks -> alignChunks -> mergeChunks -> mesh")
    p.add_argument("--pose-photos", nargs="+", required=True)
    p.add_argument("--pose-masks", nargs="+", required=True)
    p.add_argument("--pose-ids", nargs="+", default=None)
    p.add_argument("--project", required=True)
    p.add_argument("--cameras-out", required=True)
    p.add_argument("--tie-points-out", required=True)
    p.add_argument("--mesh-out", required=True)
    p.add_argument("--metrics-out", required=True)
    p.add_argument("--min-quality", type=float, default=0.5)
    p.add_argument("--match-downscale", type=int, default=0)
    p.add_argument("--keypoint-limit", type=int, default=60000)
    p.add_argument("--tiepoint-limit", type=int, default=4000)
    p.add_argument("--reproj-filter", type=float, default=0.6)
    p.add_argument("--adaptive-fitting", default="auto", choices=["auto", "on", "off"])
    p.add_argument("--align-downscale", type=int, default=1, help="alignChunks matching downscale (1=High)")
    p.add_argument("--align-keypoint-limit", type=int, default=40000)
    p.add_argument("--depth-downscale", type=int, default=2)
    p.add_argument("--face-count", default="high", choices=["low", "medium", "high"])
    p.add_argument("--volumetric-masks", default="off", choices=["on", "off"])
    return p.parse_args(argv)


def _align_pose_chunk(chunk, photos: list[str], masks_dir: Path, args) -> dict:
    chunk.addPhotos(photos)
    chunk.crs = None
    for cam in chunk.cameras:
        if cam.reference:
            cam.reference.location = None
            cam.reference.rotation = None
            cam.reference.enabled = False
    try:
        chunk.document.chunk = chunk  # batch mask import acts on the active chunk
    except Exception:
        pass
    cam_to_mask = apply_masks_from_dir(chunk, masks_dir) if masks_dir.exists() else {}
    late = _ensure_masks(chunk, cam_to_mask)
    with_mask = sum(1 for c in chunk.cameras if c.mask is not None)
    print(f"[MS] Chunk {chunk.label}: masks {with_mask}/{len(chunk.cameras)} (per-camera fix {late})", flush=True)
    disabled = 0
    if args.min_quality > 0 and hasattr(chunk, "analyzeImages"):
        chunk.analyzeImages(filter_mask=bool(cam_to_mask))
        for cam in chunk.cameras:
            try:
                q = cam.meta["Image/Quality"] or (cam.photo.meta["Image/Quality"] if cam.photo else None)
                if q is not None and float(q) < args.min_quality:
                    cam.enabled = False
                    disabled += 1
            except Exception:
                pass
    enabled = [c for c in chunk.cameras if c.enabled]
    # Inside ONE pose the object does not move on the table: backdrop features stabilise
    # alignment, tie points stay on the object (same as ms_align_and_rough default).
    _gpu_retry(
        chunk.matchPhotos,
        downscale=args.match_downscale,
        generic_preselection=True,
        reference_preselection=False,
        filter_mask=False,
        mask_tiepoints=bool(cam_to_mask),
        filter_stationary_points=True,
        keypoint_limit=args.keypoint_limit,
        tiepoint_limit=args.tiepoint_limit,
    )
    focal_set = {round(float(c.sensor.focal_length or 0.0), 1) for c in chunk.cameras if c.sensor}
    adaptive = {"on": True, "off": False}.get(args.adaptive_fitting, len(chunk.sensors) > 1 or len(focal_set) > 1)
    chunk.alignCameras(adaptive_fitting=adaptive)
    unaligned = [c for c in enabled if c.transform is None]
    if 0 < len(unaligned) < len(enabled):
        chunk.alignCameras(cameras=unaligned, adaptive_fitting=adaptive)
    aligned = [c for c in enabled if c.transform is not None]
    if len(aligned) < 3:
        raise RuntimeError(f"chunk {chunk.label}: only {len(aligned)}/{len(enabled)} cameras aligned")
    removed = gradual_selection_filter(chunk, max_reproj_px=args.reproj_filter)
    chunk.optimizeCameras(fit_f=True, fit_cx=True, fit_cy=True, fit_b1=True, fit_b2=True, fit_k1=True,
                          fit_k2=True, fit_k3=True, fit_p1=True, fit_p2=True, adaptive_fitting=adaptive)
    info = {
        "label": chunk.label, "photos": len(photos), "masks": len(cam_to_mask), "disabled_blurry": disabled,
        "enabled": len(enabled), "aligned": len(aligned), "adaptive_fitting": bool(adaptive),
        "focal_mm": sorted(focal_set), "removed_noisy_tie_points": removed,
    }
    print(f"[MS] Chunk {chunk.label}: aligned {len(aligned)}/{len(enabled)} (blurry off {disabled})", flush=True)
    return info, cam_to_mask


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    t0 = time.time()
    if len(args.pose_photos) != len(args.pose_masks) or len(args.pose_photos) < 2:
        raise RuntimeError("need >= 2 poses with one mask folder each")
    pose_ids = args.pose_ids or [f"pose_{i + 1}" for i in range(len(args.pose_photos))]
    if not Metashape.app.activated:
        raise RuntimeError("Metashape Pro license is not activated.")
    configure_gpu()

    project = Path(args.project)
    project.parent.mkdir(parents=True, exist_ok=True)
    doc = Metashape.Document()
    doc.save(str(project))

    chunk_infos, cam_to_mask, chunks = [], {}, []
    for pid, ph_dir, m_dir in zip(pose_ids, args.pose_photos, args.pose_masks):
        ch = doc.addChunk()
        ch.label = pid
        photos = collect_photos(Path(ph_dir))
        info, c2m = _align_pose_chunk(ch, photos, Path(m_dir), args)
        chunk_infos.append(info)
        cam_to_mask.update(c2m)
        chunks.append(ch)
    doc.save()

    # Align Chunks on the object's own matching points (masked: each pose has its own backdrop)
    ref = chunks[0]
    align_kwargs = dict(
        chunks=[c.key for c in chunks], reference=ref.key, method=0, fit_scale=True,
        downscale=args.align_downscale, generic_preselection=True, filter_mask=True,
        mask_tiepoints=False, keypoint_limit=args.align_keypoint_limit,
    )
    try:
        _gpu_retry(doc.alignChunks, **align_kwargs)
    except TypeError:
        for k in ("mask_tiepoints", "filter_mask", "generic_preselection"):
            align_kwargs.pop(k, None)
        _gpu_retry(doc.alignChunks, **align_kwargs)
    moved = []
    for c in chunks[1:]:
        m = c.transform.matrix
        moved.append(m is not None and any(abs(m[r, k] - (1.0 if r == k else 0.0)) > 1e-9 for r in range(4) for k in range(4)))
    print(f"[MS] alignChunks point-based done | chunks moved={moved}", flush=True)
    if not all(moved):
        raise RuntimeError("alignChunks did not register every pose chunk (no common object points found)")
    doc.save()

    merge_kwargs = dict(chunks=[c.key for c in chunks], merge_markers=True, merge_tiepoints=True)
    try:
        doc.mergeChunks(**merge_kwargs)
    except TypeError:
        doc.mergeChunks(chunks=[c.key for c in chunks])
    merged = doc.chunks[-1]
    merged.label = "merged"
    # Mesh + cameras must share one frame for the pipeline: work in internal coordinates
    merged.crs = None
    merged.transform.matrix = Metashape.Matrix.Diag([1.0, 1.0, 1.0, 1.0])
    pose_of = {}
    for pid, info_ch in zip(pose_ids, chunks):
        for cam in info_ch.cameras:
            pose_of[cam.label] = pid
    # Downstream scripts open the project and use the active chunk: keep only the merged one
    try:
        doc.remove(chunks)
    except Exception as exc:
        print(f"[WARN] could not remove pose chunks: {exc}", flush=True)
    try:
        doc.chunk = merged
    except Exception:
        pass
    late = _ensure_masks(merged, cam_to_mask)
    masks_by_pose = {pid: 0 for pid in pose_ids}
    for cam in merged.cameras:
        if cam.mask is not None and cam.label in pose_of:
            masks_by_pose[pose_of[cam.label]] += 1
    print(f"[MS] Merged masks per pose {masks_by_pose} (re-attached {late})", flush=True)
    doc.save()
    per_pose = {pid: 0 for pid in pose_ids}
    for cam in merged.cameras:
        if cam.enabled and cam.transform is not None and cam.label in pose_of:
            per_pose[pose_of[cam.label]] += 1
    print(f"[MS] Merged chunk: {len(merged.cameras)} cameras | aligned per pose {per_pose}", flush=True)

    tie_n = export_tie_points_ply(merged, Path(args.tie_points_out))
    cam_n = export_cameras_json(merged, cam_to_mask, Path(args.cameras_out))

    _gpu_retry(merged.buildDepthMaps, downscale=args.depth_downscale, filter_mode=resolve_enum("FilterMode", "MildFiltering"))
    face_map = {"low": "LowFaceCount", "medium": "MediumFaceCount", "high": "HighFaceCount"}
    kw = dict(
        surface_type=resolve_enum("SurfaceType", "Arbitrary"),
        interpolation=resolve_enum("Interpolation", "EnabledInterpolation"),
        face_count=resolve_enum("FaceCount", face_map[args.face_count]),
        source_data=resolve_enum("DataSource", "DepthMapsData"),
        vertex_colors=False,
        build_texture=False,
        volumetric_masks=args.volumetric_masks == "on",
    )
    try:
        _gpu_retry(merged.buildModel, **kw)
    except TypeError:
        kw.pop("volumetric_masks", None)
        _gpu_retry(merged.buildModel, **kw)
    doc.save()
    if merged.model is None:
        raise RuntimeError("buildModel produced no mesh on the merged chunk")
    mesh_out = Path(args.mesh_out)
    mesh_out.parent.mkdir(parents=True, exist_ok=True)
    merged.exportModel(path=str(mesh_out), binary=False, precision=6, save_texture=False, save_uv=False,
                       save_normals=True, save_colors=False, save_cameras=False, save_markers=False,
                       format=resolve_enum("ModelFormat", "ModelFormatOBJ"), shift=Metashape.Vector([0.0, 0.0, 0.0]))
    metrics = {
        "metashape_version": str(Metashape.app.version),
        "method": "chunks_align_merge",
        "pose_chunks": chunk_infos,
        "merged_cameras": len(merged.cameras),
        "aligned_per_pose": per_pose,
        "exported_cameras": cam_n,
        "tie_points_count": tie_n,
        "volumetric_masks": args.volumetric_masks == "on",
        "mesh_path": str(mesh_out),
        "mesh_faces": int(len(merged.model.faces)),
        "mesh_vertices": int(len(merged.model.vertices)),
        "project_path": str(project),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.metrics_out).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[MS] Chunk align+merge complete in {metrics['elapsed_seconds']}s.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:
        print(f"[MS ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
