"""Metashape Pro 2.3.x script: on an aligned joint / merged chunk with depth maps, build one mesh per
pose from that pose's cameras only (no volumetric masks -> straps survive) and export each as OBJ.

All meshes share the chunk's internal frame, so they can be compared / non-rigidly fused directly.
The project file is not modified unless masks were missing (then masks are attached, all depth maps
rebuilt and the project saved).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import Metashape

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ms_align_and_rough import build_mask_lookup, configure_gpu, match_mask_for_photo, resolve_enum  # noqa: E402
from ms_align_merge_chunks import _ensure_masks, _gpu_retry  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Per-pose meshes from one aligned chunk")
    p.add_argument("--project", required=True)
    p.add_argument("--members-json", required=True, help="{camera_label: pose_id}")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--metrics-out", required=True)
    p.add_argument("--masks-dirs", nargs="*", default=[])
    p.add_argument("--depth-downscale", type=int, default=2)
    p.add_argument("--face-count", default="high", choices=["low", "medium", "high"])
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    t0 = time.time()
    configure_gpu()
    members = json.loads(Path(args.members_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = Metashape.Document()
    doc.open(str(args.project))
    ch = doc.chunk
    if ch is None:
        raise RuntimeError("project has no active chunk")

    cam_to_mask: dict[str, str] = {}
    for d in args.masks_dirs:
        dp = Path(d)
        if not dp.is_dir():
            continue
        by_name, by_stem = build_mask_lookup(dp)
        for cam in ch.cameras:
            if cam.label in cam_to_mask:
                continue
            src = Path(cam.photo.path) if cam.photo and cam.photo.path else Path(cam.label + ".jpg")
            hit = match_mask_for_photo(src, by_name, by_stem)
            if hit is not None:
                cam_to_mask[cam.label] = str(Path(hit).resolve())
    attached = _ensure_masks(ch, cam_to_mask)
    need_depth = attached > 0 or not ch.depth_maps
    print(f"[MS] masks attached late: {attached} | depth maps present: {bool(ch.depth_maps)}", flush=True)
    if need_depth:
        _gpu_retry(ch.buildDepthMaps, downscale=args.depth_downscale,
                   filter_mode=resolve_enum("FilterMode", "MildFiltering"), reuse_depth=False)
        doc.save()

    face_map = {"low": "LowFaceCount", "medium": "MediumFaceCount", "high": "HighFaceCount"}
    out: dict[str, dict] = {}
    for pid in sorted(set(members.values())):
        cams = [c for c in ch.cameras if members.get(c.label) == pid and c.transform is not None and c.enabled]
        if len(cams) < 3:
            raise RuntimeError(f"{pid}: only {len(cams)} aligned cameras")
        kw = dict(
            surface_type=resolve_enum("SurfaceType", "Arbitrary"),
            interpolation=resolve_enum("Interpolation", "EnabledInterpolation"),
            face_count=resolve_enum("FaceCount", face_map[args.face_count]),
            source_data=resolve_enum("DataSource", "DepthMapsData"),
            vertex_colors=False,
            build_texture=False,
            volumetric_masks=False,
            cameras=[c.key for c in cams],
        )
        ch.model = None
        try:
            _gpu_retry(ch.buildModel, **kw)
        except TypeError:
            kw.pop("volumetric_masks", None)
            _gpu_retry(ch.buildModel, **kw)
        if ch.model is None:
            raise RuntimeError(f"{pid}: buildModel produced no mesh")
        path = out_dir / f"model_{pid}.obj"
        ch.exportModel(path=str(path), binary=False, precision=6, save_texture=False, save_uv=False,
                       save_normals=True, save_colors=False, save_cameras=False, save_markers=False,
                       format=resolve_enum("ModelFormat", "ModelFormatOBJ"), shift=Metashape.Vector([0.0, 0.0, 0.0]))
        out[pid] = {"cameras": len(cams), "faces": int(len(ch.model.faces)), "mesh_path": str(path)}
        print(f"[MS] {pid}: {len(cams)} cameras -> {out[pid]['faces']} faces", flush=True)
    # The project is NOT saved here: its stored model stays the joint / merged mesh.
    metrics = {"poses": out, "masks_attached_late": attached, "depth_rebuilt": need_depth,
               "elapsed_seconds": round(time.time() - t0, 2)}
    Path(args.metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:
        print(f"[MS ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
