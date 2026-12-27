"""Metashape Pro 2.3.x script: photos with KNOWN camera positions and lenses -> tie points on the
object -> depth maps -> mesh. The positions come from the turntable dots (`core/dot_resection.py`);
Metashape does not align anything here, it only measures the object.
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
    build_mask_lookup,
    configure_gpu,
    export_cameras_json,
    export_tie_points_ply,
    match_mask_for_photo,
    resolve_enum,
)
from ms_align_merge_chunks import _ensure_masks, _gpu_retry  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Known cameras -> depth maps -> mesh")
    p.add_argument("--cameras-in", required=True,
                   help='{"photos": [paths], "masks_dirs": [..], "lenses": {name: {f,cx,cy,k1..}}, '
                        '"cameras": {label: {"lens": name, "c2w": 16 floats}}, "match_masks": {label: path} (optional: '
                        'object + dots, used for matching only)}')
    p.add_argument("--project", required=True)
    p.add_argument("--cameras-out", required=True)
    p.add_argument("--tie-points-out", required=True)
    p.add_argument("--mesh-out", required=True)
    p.add_argument("--metrics-out", required=True)
    p.add_argument("--match-downscale", type=int, default=1)
    p.add_argument("--keypoint-limit", type=int, default=60000)
    p.add_argument("--depth-downscale", type=int, default=2)
    p.add_argument("--face-count", default="high", choices=["low", "medium", "high"])
    p.add_argument("--volumetric-masks", default="off", choices=["on", "off"])
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    t0 = time.time()
    if not Metashape.app.activated:
        raise RuntimeError("Metashape Pro license is not activated.")
    configure_gpu()
    spec = json.loads(Path(args.cameras_in).read_text(encoding="utf-8"))
    doc = Metashape.Document()
    Path(args.project).parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(args.project))
    ch = doc.addChunk()
    ch.label = "known_cameras"
    ch.addPhotos(list(spec["photos"]))
    ch.crs = None
    lookups = [build_mask_lookup(Path(d)) for d in spec["masks_dirs"]]
    cam_to_mask: dict[str, str] = {}
    sensors: dict[tuple, object] = {}
    for cam in ch.cameras:
        if cam.reference:
            cam.reference.location = None
            cam.reference.rotation = None
            cam.reference.enabled = False
        for by_name, by_stem in lookups:
            hit = match_mask_for_photo(Path(cam.photo.path), by_name, by_stem)
            if hit is not None:
                cam_to_mask[cam.label] = str(Path(hit).resolve())
                break
        known = spec["cameras"].get(cam.label)
        if known is None:
            cam.enabled = False
            continue
        key = (known["lens"], cam.sensor.width, cam.sensor.height)
        if key not in sensors:
            s = ch.addSensor(cam.sensor)
            s.label = f"lens {known['lens']}"
            cal = Metashape.Calibration()
            cal.width, cal.height = s.width, s.height
            for k, v in spec["lenses"][known["lens"]].items():
                setattr(cal, k, float(v))
            s.user_calib = cal
            s.calibration = cal
            s.fixed = True
            sensors[key] = s
        cam.sensor = sensors[key]
    # A dark object alone shares too few points between photos to pick depth neighbours: the dots help
    match = spec.get("match_masks") or {}
    _ensure_masks(ch, {**cam_to_mask, **match})
    on = [c for c in ch.cameras if c.enabled]
    _gpu_retry(ch.matchPhotos, downscale=args.match_downscale, generic_preselection=False, reference_preselection=False,
               filter_mask=True, mask_tiepoints=False, filter_stationary_points=False,
               keypoint_limit=args.keypoint_limit, tiepoint_limit=0, cameras=on)
    for cam in on:
        m = spec["cameras"][cam.label]["c2w"]
        cam.transform = Metashape.Matrix([m[0:4], m[4:8], m[8:12], m[12:16]])
    # No bundle adjustment here: a dark object gives too few tie points and the cameras run away
    # (knife 6700-kl859: outline error 1.1 -> 3.3 px, single photos up to 40 px).
    ch.triangulateTiePoints(max_error=2.0, min_image=2)
    if match:
        for cam in ch.cameras:
            cam.mask = None
        _ensure_masks(ch, cam_to_mask)
    tie_n = export_tie_points_ply(ch, Path(args.tie_points_out))
    print(f"[MS] {len(on)} known cameras | {tie_n} tie points on the object", flush=True)
    doc.save()
    cam_n = export_cameras_json(ch, cam_to_mask, Path(args.cameras_out))
    _gpu_retry(ch.buildDepthMaps, downscale=args.depth_downscale, filter_mode=resolve_enum("FilterMode", "MildFiltering"))
    face_map = {"low": "LowFaceCount", "medium": "MediumFaceCount", "high": "HighFaceCount"}
    kw = dict(
        surface_type=resolve_enum("SurfaceType", "Arbitrary"), interpolation=resolve_enum("Interpolation", "EnabledInterpolation"),
        face_count=resolve_enum("FaceCount", face_map[args.face_count]), source_data=resolve_enum("DataSource", "DepthMapsData"),
        vertex_colors=False, build_texture=False, volumetric_masks=args.volumetric_masks == "on",
    )
    _gpu_retry(ch.buildModel, **kw)
    doc.save()
    if ch.model is None:
        raise RuntimeError("buildModel produced no mesh")
    ch.exportModel(path=str(args.mesh_out), binary=False, precision=6, save_texture=False, save_uv=False,
                   save_normals=True, save_colors=False, save_cameras=False, save_markers=False,
                   format=resolve_enum("ModelFormat", "ModelFormatOBJ"), shift=Metashape.Vector([0.0, 0.0, 0.0]))
    metrics = {"metashape_version": str(Metashape.app.version), "method": "known_cameras", "cameras": cam_n,
               "tie_points_count": tie_n, "mesh_faces": int(len(ch.model.faces)), "mesh_path": str(args.mesh_out),
               "elapsed_seconds": round(time.time() - t0, 2)}
    Path(args.metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[MS] Known cameras done: {metrics['mesh_faces']} faces in {metrics['elapsed_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:
        print(f"[MS ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
