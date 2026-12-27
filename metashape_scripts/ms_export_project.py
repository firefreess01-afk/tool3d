"""Metashape Pro 2.3.x: build the editable hand-off project `<ID>.psx` of a finished run.

Driven by `core/agisoft_export.py` (manifest JSON). For every aligned source project
(`work/<pose>/project.psx`, never modified):
  1. copy its chunk (tie points, sensors/calibration, masks, cameras) into the new document;
  2. set `chunk.transform` = registration MS -> STL similarity, so chunk coordinates are STL mm;
  3. point each photo at the hard-linked copy in `<out>/jpg/` (relative paths on save);
  4. disable (not delete) cameras the pipeline rejected.
Several chunks are also merged into one. The final textured OBJ is imported as the active model
of the main chunk and its position checked against the STL bounding box. Optional depth maps +
point cloud. Saved with relative paths next to the deliverables.

Usage (Metashape bundled Python):
    metashape.exe -r ms_export_project.py --manifest manifest.json --metrics-out metrics.json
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
from ms_multiface_texture import configure_gpu, resolve_enum  # noqa: E402


def _norm(p: str) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


def _matrix(rows: list[list[float]]) -> "Metashape.Matrix":
    return Metashape.Matrix([[float(v) for v in r] for r in rows])


def _save(doc, path: str | None = None) -> None:
    kwargs = {"absolute_paths": False}
    try:
        if path:
            doc.save(path, **kwargs)
        else:
            doc.save(**kwargs)
    except TypeError:
        if path:
            doc.save(path)
        else:
            doc.save()


def _unique_names(photo_map: dict[str, str]) -> dict[str, str]:
    """{source file name: new path} for names that occur once. Metashape stores relative photo paths,
    so a work project copied from another output folder points to places that do not exist."""
    names: dict[str, list[str]] = {}
    for src, dst in photo_map.items():
        names.setdefault(os.path.basename(src), []).append(dst)
    return {n: d[0] for n, d in names.items() if len(d) == 1}


def _prepare_chunk(chunk, spec: dict, photo_map: dict[str, str]) -> dict:
    """Transform to STL mm, re-link photos, disable rejected cameras."""
    chunk.label = spec["label"]
    chunk.crs = None
    chunk.transform.matrix = _matrix(spec["T_ms_to_stl"])

    bad = set(spec.get("bad_cameras") or [])
    relinked = missing = disabled = 0
    by_name = _unique_names(photo_map)
    for cam in chunk.cameras:
        if cam.photo is not None and cam.photo.path:
            key = _norm(cam.photo.path)
            new_p = photo_map.get(key)
            if new_p is None:
                new_p = by_name.get(os.path.basename(key))
            if new_p:
                cam.photo.path = new_p
                relinked += 1
            else:
                missing += 1
        if cam.label in bad and cam.enabled:
            cam.enabled = False
            disabled += 1
    aligned = sum(1 for c in chunk.cameras if c.transform is not None)
    enabled = sum(1 for c in chunk.cameras if c.enabled and c.transform is not None)
    n_tp = 0
    try:
        n_tp = len(chunk.tie_points.points) if chunk.tie_points else 0
    except Exception:
        pass
    print(
        f"[MS] Chunk '{chunk.label}': cameras={len(chunk.cameras)} aligned={aligned} enabled={enabled} "
        f"disabled_by_pipeline={disabled} photos_relinked={relinked} not_relinked={missing} tie_points={n_tp}",
        flush=True,
    )
    return {
        "label": chunk.label,
        "pose_id": spec.get("pose_id"),
        "cameras": len(chunk.cameras),
        "aligned": aligned,
        "enabled": enabled,
        "disabled_by_pipeline": disabled,
        "photos_relinked": relinked,
        "photos_not_relinked": missing,
        "tie_points": n_tp,
    }


def join_mask_sets(chunk) -> int:
    """`mergeChunks` keeps one mask set per source chunk and only the first is active, so the other
    poses' photos look unmasked (background bleeds in when texturing again). Copy every mask into the
    active set. Returns how many cameras still have no mask although some set has one."""
    sets = list(getattr(chunk, "mask_sets", None) or [])
    if len(sets) < 2:
        return 0
    left = 0
    for cam in chunk.cameras:
        if cam.mask:
            continue
        mask = next((s[cam] for s in sets if cam in s.keys()), None)
        if mask is None:
            continue
        cam.mask = mask
        left += 0 if cam.mask else 1
    print(f"[MS] Joined {len(sets)} mask sets: {sum(1 for c in chunk.cameras if c.mask)}/{len(chunk.cameras)} cameras masked", flush=True)
    return left


def _merge(doc, chunks: list) -> "Metashape.Chunk":
    keys = [c.key for c in chunks]
    attempts = [
        dict(chunks=keys, merge_markers=True, merge_tiepoints=True, copy_masks=True),
        dict(chunks=keys, merge_markers=True, merge_tiepoints=True),
        dict(chunks=keys),
    ]
    last_exc = None
    for kw in attempts:
        try:
            doc.mergeChunks(**kw)
            break
        except TypeError as exc:
            last_exc = exc
    else:
        raise RuntimeError(f"mergeChunks failed: {last_exc}")
    merged = doc.chunks[-1]
    merged.label = "Gộp các tư thế"
    merged.crs = None
    if join_mask_sets(merged):
        print("[WARN] Merged chunk: some photos lost their mask; texture again from the per-pose chunks", flush=True)
    print(f"[MS] Merged {len(chunks)} chunks -> '{merged.label}' ({len(merged.cameras)} cameras)", flush=True)
    return merged


def _sample_vertices(model, n: int = 4000) -> list:
    verts = model.vertices
    total = len(verts)
    step = max(1, total // n)
    return [verts[i].coord for i in range(0, total, step)]


def _inside_ratio(points: list, bmin: list[float], bmax: list[float], tol: float) -> float:
    if not points:
        return 0.0
    inside = 0
    for p in points:
        if all(bmin[k] - tol <= p[k] <= bmax[k] + tol for k in range(3)):
            inside += 1
    return inside / len(points)


def _model_matrix(model):
    """The model's own vertex transform (Metashape 2.x); identity when absent."""
    t = getattr(model, "transform", None)
    return t if t is not None else Metashape.Matrix.Diag([1.0, 1.0, 1.0, 1.0])


def _import_final_model(chunk, spec: dict) -> dict:
    """Import the final textured OBJ and make sure it sits on the STL in chunk (world) coordinates."""
    obj_fmt = resolve_enum("ModelFormat", "ModelFormatOBJ")
    before = {m.key for m in chunk.models}
    try:
        chunk.importModel(path=spec["obj"], format=obj_fmt, shift=Metashape.Vector([0.0, 0.0, 0.0]), replace_asset=False)
    except TypeError:
        chunk.importModel(path=spec["obj"], format=obj_fmt, shift=Metashape.Vector([0.0, 0.0, 0.0]))
    new_models = [m for m in chunk.models if m.key not in before]
    model = new_models[-1] if new_models else chunk.models[-1]
    chunk.model = model
    try:
        model.label = spec.get("label") or "Thành phẩm"
    except Exception:
        pass

    info: dict = {"faces": len(model.faces), "vertices": len(model.vertices), "coord_mode": "unchecked"}
    try:
        info["textures"] = len(model.textures)
    except Exception:
        pass
    bmin, bmax = spec.get("expected_bbox_min"), spec.get("expected_bbox_max")
    if not (bmin and bmax):
        return info

    # Metashape 2.x stores model vertices relative to the model's own transform (a recentring
    # offset): internal = model.transform x vertex.coord, world = chunk.transform x internal.
    # Ignoring model.transform made earlier checks report a 76 mm error on a correctly placed model.
    M = chunk.transform.matrix * _model_matrix(model)
    tol = 0.01 * max(bmax[k] - bmin[k] for k in range(3))
    world = [M.mulp(v) for v in _sample_vertices(model)]
    r_world = _inside_ratio(world, bmin, bmax, tol)
    info["inside_ratio_world"] = round(r_world, 4)

    if r_world >= 0.99:
        info["coord_mode"] = "world_ok"
    else:
        info["coord_mode"] = "mismatch"
        print(
            f"[WARN] Final model does not match the STL bbox (inside ratio {r_world:.3f}).",
            flush=True,
        )

    # Exact check on the bbox of all vertices (world coordinates)
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3
    for v in model.vertices:
        w = M.mulp(v.coord)
        for k in range(3):
            if w[k] < lo[k]:
                lo[k] = w[k]
            if w[k] > hi[k]:
                hi[k] = w[k]
    err = max(max(abs(lo[k] - bmin[k]), abs(hi[k] - bmax[k])) for k in range(3))
    info["bbox_error_mm"] = round(float(err), 6)
    print(f"[MS] Final model '{model.label}': faces={info['faces']} bbox error vs STL = {err:.6f} mm", flush=True)
    return info


def _build_dense(chunk, downscale: int) -> dict:
    configure_gpu()
    t0 = time.time()
    chunk.buildDepthMaps(downscale=int(downscale), filter_mode=resolve_enum("FilterMode", "MildFiltering"))
    if hasattr(chunk, "buildPointCloud"):
        chunk.buildPointCloud()
    else:
        chunk.buildDenseCloud()
    print(f"[MS] Depth maps + point cloud built in {time.time() - t0:.0f} s", flush=True)
    return {"built": True, "downscale": int(downscale), "seconds": round(time.time() - t0, 1)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--metrics-out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()

    if not Metashape.app.activated:
        raise RuntimeError("Metashape Pro license is not activated.")

    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_psx = man["out_psx"]
    Path(out_psx).parent.mkdir(parents=True, exist_ok=True)
    photo_map = {_norm(k): v for k, v in (man.get("photo_map") or {}).items()}
    specs = man["chunks"]

    # 1. Source chunks -> one new document (sources are opened read-only; never modified)
    doc = Metashape.Document()
    _save(doc, out_psx)
    for spec in specs:
        src = Metashape.Document()
        src.open(spec["project_psx"], read_only=True)
        src_chunk = src.chunk if src.chunk is not None else src.chunks[0]
        before = {c.key for c in doc.chunks}
        doc.append(src, chunks=[src_chunk])
        new_chunks = [c for c in doc.chunks if c.key not in before]
        if not new_chunks:
            raise RuntimeError(f"Could not copy the chunk of {spec['project_psx']}")
        spec["_chunk"] = new_chunks[0]
        print(f"[MS] Copied chunk from {spec['project_psx']}", flush=True)

    chunk_metrics = [_prepare_chunk(spec["_chunk"], spec, photo_map) for spec in specs]
    main_chunk = specs[0]["_chunk"]
    if man.get("merge_chunks") and len(specs) > 1:
        main_chunk = _merge(doc, [s["_chunk"] for s in specs])

    # 2. Final deliverable model (geometry + final texture)
    model_info = _import_final_model(main_chunk, man["final_model"])

    # 3. Optional depth maps + point cloud
    dense_info = {"built": False}
    if man.get("build_dense"):
        dense_info = _build_dense(main_chunk, man.get("depth_downscale", 2))

    doc.chunk = main_chunk
    _save(doc)

    metrics = {
        "project_psx": out_psx,
        "metashape_version": str(Metashape.app.version),
        "chunks": chunk_metrics,
        "main_chunk": main_chunk.label,
        "final_model": model_info,
        "dense": dense_info,
        "units": "mm (như STL)",
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    Path(args.metrics_out).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[MS] Saved hand-off project {out_psx} in {metrics['elapsed_seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:
        print(f"[MS ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
