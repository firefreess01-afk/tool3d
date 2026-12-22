"""Metashape Pro script for the cloth-bag merge (core/cloth_bag). Steps, chosen with --step:
  build    one chunk per pose: align, depth maps, rough mesh, dense point cloud; exports PLY + cameras + tie points
  cross    temporary project matching photos of pose 1 against pose 2; exports tracks seen in both
  texture  UV + texture for the merged parts: body, inner cloth, base
Runs in Metashape's own Python (no numpy).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import Metashape

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ms_align_and_rough import IMAGE_EXTENSIONS, build_mask_lookup, configure_gpu, match_mask_for_photo  # noqa: E402
from ms_align_and_rough import resolve_enum as E  # noqa: E402
from ms_align_merge_chunks import _gpu_retry  # noqa: E402

T0 = time.time()


def log(*a):
    print("[MS bag] %4ds" % (time.time() - T0), *a, flush=True)


def photos_of(folder):
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if Path(f).suffix.lower() in IMAGE_EXTENSIONS]


def attach_masks(cams, folder):
    """Per camera on purpose: batch generateMasks can land on another chunk."""
    names, stems = build_mask_lookup(Path(folder))
    n = 0
    for c in cams:
        p = match_mask_for_photo(Path(c.photo.path), names, stems)
        if p is not None:
            m = Metashape.Mask()
            m.load(str(p))
            c.mask = m
            n += 1
    if n < 0.9 * len(cams):
        raise RuntimeError("only %d/%d masks found in %s" % (n, len(cams), folder))


def matrix(M):
    return [[M[i, j] for j in range(4)] for i in range(4)]


def step_build(a):
    doc = Metashape.Document()
    doc.save(a.project)
    metrics = {}
    for k, (photos, masks) in enumerate(zip(a.photos, a.masks), 1):
        ch = doc.addChunk()
        ch.label = "pose_%d" % k
        ch.addPhotos(photos_of(photos))
        attach_masks(ch.cameras, masks)
        # The background keeps the two-sided cloth from locking onto a mirrored solution
        _gpu_retry(ch.matchPhotos, downscale=1, generic_preselection=True, reference_preselection=False,
                   filter_mask=False, mask_tiepoints=False, keypoint_limit=60000, tiepoint_limit=0)
        ch.alignCameras()
        n = sum(c.transform is not None for c in ch.cameras)
        log(ch.label, "aligned %d/%d" % (n, len(ch.cameras)))
        metrics[ch.label] = {"photos": len(ch.cameras), "aligned": n}
        doc.save()
        ch.optimizeCameras(fit_f=True, fit_cx=True, fit_cy=True, fit_k1=True, fit_k2=True, fit_k3=True, fit_p1=True, fit_p2=True)
        ch.resetRegion()
        _gpu_retry(ch.buildDepthMaps, downscale=a.depth_downscale, filter_mode=E("FilterMode", "MildFiltering"))
        _gpu_retry(ch.buildModel, source_data=E("DataSource", "DepthMapsData"), surface_type=E("SurfaceType", "Arbitrary"),
                   face_count=E("FaceCount", "HighFaceCount"), interpolation=E("Interpolation", "EnabledInterpolation"))
        ch.buildPointCloud(point_colors=True, point_confidence=True, keep_depth=True)
        log(ch.label, "mesh", len(ch.model.faces), "points", ch.point_cloud.point_count)
        doc.save()
    export(doc, a.work)
    return metrics


def export(doc, work):
    cams = {}
    for ch in doc.chunks:
        ch.exportModel(path=os.path.join(work, "raw_%s.ply" % ch.label), format=E("ModelFormat", "ModelFormatPLY"),
                       save_texture=False, save_colors=False, save_normals=False)
        ch.exportPointCloud(path=os.path.join(work, "pc_%s.ply" % ch.label), source_data=E("DataSource", "PointCloudData"),
                            save_point_normal=True, save_point_color=True, format=E("PointCloudFormat", "PointCloudFormatPLY"))
        T = ch.transform.matrix or Metashape.Matrix.Diag([1, 1, 1, 1])
        pts = []
        for p in ch.tie_points.points:
            if p.valid:
                q = p.coord
                pts.append([q[0] / q[3], q[1] / q[3], q[2] / q[3]])
        one = {}
        for c in ch.cameras:
            if c.transform is not None:
                k = c.sensor.calibration
                one[c.label] = {"T": matrix(c.transform), "f": k.f, "cx": k.cx, "cy": k.cy, "w": k.width, "h": k.height,
                                "k": [k.k1, k.k2, k.k3, k.p1, k.p2], "photo": c.photo.path}
        cams[ch.label] = {"T": matrix(T), "cams": one, "tie": pts}
    Path(work, "cams.json").write_text(json.dumps(cams), encoding="utf-8")


def step_cross(a):
    doc = Metashape.Document()
    doc.save(a.project)
    ch = doc.addChunk()
    first = 0
    for photos, masks in zip(a.photos, a.masks):
        n = len(ch.cameras)
        first = first or n
        ch.addPhotos(photos_of(photos))
        attach_masks(list(ch.cameras)[n:], masks)
    cams = list(ch.cameras)
    pairs = [(x.key, y.key) for x in cams[:first] for y in cams[first:]]
    _gpu_retry(ch.matchPhotos, downscale=1, generic_preselection=False, reference_preselection=False, filter_mask=True,
               mask_tiepoints=True, keypoint_limit=40000, tiepoint_limit=0, pairs=pairs, filter_stationary_points=False)
    rows = []
    for i, c in enumerate(cams):
        try:
            proj = ch.tie_points.projections[c]
        except Exception:  # photo without any match
            continue
        rows += [(q.track_id, i, q.coord.x, q.coord.y) for q in proj]
    Path(a.work, "cross.json").write_text(json.dumps({"cams": [c.label for c in cams], "first": first, "rows": rows}), encoding="utf-8")
    log("cross rows", len(rows))
    return {"rows": len(rows)}


def step_texture(a):
    doc = Metashape.Document()
    doc.open(a.project, read_only=False)
    chunks = {c.label: c for c in doc.chunks}
    plan = json.loads(Path(a.work, "texture_plan.json").read_text(encoding="utf-8"))
    F = plan["frame"]
    for part in plan["parts"]:
        ch = chunks[part["chunk"]]
        label = "bag_" + part["name"]
        for m in list(ch.models):
            if m.label == label:
                ch.remove(m)
        old = {m.key for m in ch.models}
        ch.importModel(path=os.path.join(a.work, "m_%s.ply" % part["name"]), format=E("ModelFormat", "ModelFormatPLY"), replace_asset=False)
        model = [m for m in ch.models if m.key not in old][-1]
        model.label = label
        ch.model = model
        enabled = {c.key: c.enabled for c in ch.cameras}
        if part.get("min_camera_z") is not None:  # only photos looking in from above the mouth
            for c in ch.cameras:
                if c.transform is not None:
                    p = c.center
                    c.enabled = c.enabled and F[2][0] * p.x + F[2][1] * p.y + F[2][2] * p.z + F[2][3] > part["min_camera_z"]
        log(part["name"], len(model.faces), "faces,", sum(c.enabled for c in ch.cameras), "cameras")
        ch.buildUV(mapping_mode=E("MappingMode", "GenericMapping"), page_count=part["pages"], texture_size=a.texture_size)
        _gpu_retry(ch.buildTexture, blending_mode=E("BlendingMode", "MosaicBlending"), texture_size=a.texture_size,
                   fill_holes=bool(part["fill"]), ghosting_filter=True, out_of_focus_filter=True, source_data=E("DataSource", "ImagesData"))
        ch.exportModel(path=os.path.join(a.work, "tex_%s.obj" % part["name"]), format=E("ModelFormat", "ModelFormatOBJ"), save_texture=True,
                       texture_format=E("ImageFormat", "ImageFormatPNG"), save_uv=True, save_normals=False, save_colors=False, model=model.key)
        for c in ch.cameras:
            c.enabled = enabled[c.key]
    doc.save()
    return {"parts": [p["name"] for p in plan["parts"]]}


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step", required=True, choices=["build", "cross", "texture"])
    p.add_argument("--project", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--metrics-out", required=True)
    p.add_argument("--photos", nargs=2)
    p.add_argument("--masks", nargs=2)
    p.add_argument("--depth-downscale", type=int, default=2)
    p.add_argument("--texture-size", type=int, default=8192)
    a = p.parse_args(argv)
    configure_gpu()
    os.makedirs(a.work, exist_ok=True)
    os.makedirs(os.path.dirname(a.project), exist_ok=True)
    out = {"build": step_build, "cross": step_cross, "texture": step_texture}[a.step](a)
    Path(a.metrics_out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    log(a.step, "done")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception as exc:
        print("[MS ERROR] %s" % exc, file=sys.stderr, flush=True)
        sys.exit(1)
