"""Photo-only mesh from two already-aligned pose projects (core/photo_primary_fuse.py).

phase depth: append each pose project into one document as its own chunk, set the chunk transform
             to the pose's similarity into the target frame (mm), apply per-pose mask folders (the
             secondary pose gets masks limited to the region the primary cannot see + an overlap
             band), disable cameras whose mask is empty, build depth maps and a per-chunk mesh,
             export each mesh (target frame, OBJ).
phase fuse:  update chunk transforms (ICP delta between the two meshes from Python), merge chunks
             WITH depth maps, build one mesh from all depth maps, decimate, export (target frame).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import Metashape


def resolve_enum(enum_cls_name: str, member_name: str):
    cls = getattr(Metashape, enum_cls_name, None)
    if cls is not None and hasattr(cls, member_name):
        return getattr(cls, member_name)
    return getattr(Metashape, member_name)


def _gpu_retry(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except Exception as exc:
        msg = str(exc).lower()
        if not any(s in msg for s in ("tile size", "out of memory", "vram", "cuda", "opencl", "gpu", "vk error", "device")):
            raise
        print(f"[WARN] GPU step failed ({exc}); retrying on CPU.", flush=True)
        Metashape.app.gpu_mask = 0
        Metashape.app.cpu_enable = True
        return fn(*a, **kw)


def _configure_gpu() -> None:
    try:
        devs = Metashape.app.enumGPUDevices()
        if devs:
            Metashape.app.gpu_mask = (1 << len(devs)) - 1
            Metashape.app.cpu_enable = False
    except Exception:
        pass


def _matrix(m16: list[float]) -> "Metashape.Matrix":
    return Metashape.Matrix([[m16[4 * r + c] for c in range(4)] for r in range(4)])


def _export_obj(chunk, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    chunk.exportModel(
        path=str(path), binary=False, precision=6, save_texture=False, save_uv=False, save_normals=False,
        save_colors=False, save_cameras=False, save_markers=False,
        format=resolve_enum("ModelFormat", "ModelFormatOBJ"), shift=Metashape.Vector([0.0, 0.0, 0.0]),
    )


def _apply_masks(chunk, masks_dir: Path) -> tuple[int, int]:
    by_stem = {p.stem.lower(): p for p in masks_dir.glob("*.png")}
    applied = disabled = 0
    for cam in chunk.cameras:
        if cam.transform is None or not cam.photo:
            continue
        stem = Path(cam.photo.path).stem.lower()
        mp = by_stem.get(f"{stem}_mask") or by_stem.get(stem)
        if mp is None:
            cam.enabled = False
            disabled += 1
            continue
        m = Metashape.Mask()
        m.setImage(Metashape.Image.open(str(mp)))
        cam.mask = m
        cam.enabled = True
        applied += 1
    return applied, disabled


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["depth", "fuse", "models"], required=True)
    p.add_argument("--plan", required=True, help="JSON: poses [{pose_id, project_psx, T (16), masks_dir}], out paths")
    a = p.parse_args(argv)
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    _configure_gpu()
    t0 = time.time()
    doc_path = Path(plan["project"])
    metrics: dict = {"phase": a.phase}
    face_map = {"low": "LowFaceCount", "medium": "MediumFaceCount", "high": "HighFaceCount"}
    model_kw = dict(
        surface_type=resolve_enum("SurfaceType", "Arbitrary"),
        interpolation=resolve_enum("Interpolation", "EnabledInterpolation"),
        source_data=resolve_enum("DataSource", "DepthMapsData"),
        vertex_colors=False,
    )
    if "build_texture" in (Metashape.Chunk.buildModel.__doc__ or ""):
        model_kw["build_texture"] = False  # Metashape 2.3 textures by default; texture comes later
    if a.phase == "depth":
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc = Metashape.Document()
        doc.save(str(doc_path))
        for pose in plan["poses"]:
            before = {c.key for c in doc.chunks}
            src_doc = Metashape.Document()
            src_doc.open(str(pose["project_psx"]), read_only=True)
            doc.append(src_doc)
            chunk = [c for c in doc.chunks if c.key not in before][0]
            chunk.label = pose["pose_id"]
            chunk.transform.matrix = _matrix(pose["T"])
            n_m, n_off = _apply_masks(chunk, Path(pose["masks_dir"]))
            print(f"[MS] {pose['pose_id']}: masks {n_m}, cameras disabled {n_off}", flush=True)
            _gpu_retry(chunk.buildDepthMaps, downscale=int(plan.get("depth_downscale", 2)),
                       filter_mode=resolve_enum("FilterMode", plan.get("filter_mode", "MildFiltering")))
            _gpu_retry(chunk.buildModel, face_count=resolve_enum("FaceCount", face_map["medium"]), **model_kw)
            doc.save()
            _export_obj(chunk, Path(pose["mesh_out"]))
            metrics[pose["pose_id"]] = {"masked_cameras": n_m, "disabled": n_off,
                                         "faces": len(chunk.model.faces) if chunk.model else 0}
        doc.save()
    elif a.phase == "models":
        # Per-session meshes at full detail from the depth maps kept by phase depth; Python splices
        # them (core/photo_primary_fuse.splice_meshes). Merging chunks lost the secondary's depth maps.
        doc = Metashape.Document()
        doc.open(str(doc_path))
        chunks = {c.label: c for c in doc.chunks}
        for pose in plan["poses"]:
            chunk = chunks[pose["pose_id"]]
            chunk.transform.matrix = _matrix(pose["T"])
            _gpu_retry(chunk.buildModel, face_count=resolve_enum("FaceCount", "CustomFaceCount"),
                       face_count_custom=int(pose.get("faces_hi", 2000000)), **model_kw)
            doc.save()
            _export_obj(chunk, Path(pose["mesh_hi_out"]))
            metrics[pose["pose_id"]] = {"faces": len(chunk.model.faces)}
    else:
        doc = Metashape.Document()
        doc.open(str(doc_path))
        chunks = {c.label: c for c in doc.chunks}
        for pose in plan["poses"]:
            chunks[pose["pose_id"]].transform.matrix = _matrix(pose["T"])
        src = [chunks[pose["pose_id"]] for pose in plan["poses"]]
        before = {c.key for c in doc.chunks}
        doc.mergeChunks(chunks=[c.key for c in src], copy_depth_maps=True, copy_models=False,
                        merge_markers=False, merge_tiepoints=False)
        merged = [c for c in doc.chunks if c.key not in before][0]
        merged.label = "fused"
        fc = plan.get("face_count", "high")
        _gpu_retry(merged.buildModel, face_count=resolve_enum("FaceCount", face_map.get(fc, "HighFaceCount")), **model_kw)
        n_raw = len(merged.model.faces)
        target = int(plan.get("target_faces", 0))
        if target and n_raw > target:
            merged.decimateModel(face_count=target)
        doc.save()
        _export_obj(merged, Path(plan["fused_out"]))
        metrics.update({"faces_raw": n_raw, "faces": len(merged.model.faces), "fused_out": plan["fused_out"]})
    metrics["elapsed_seconds"] = round(time.time() - t0, 1)
    Path(plan["metrics_out"].replace(".json", f"_{a.phase}.json")).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[MS] done", json.dumps(metrics), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
