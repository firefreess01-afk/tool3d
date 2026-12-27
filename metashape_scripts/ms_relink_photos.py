"""Metashape Pro 2.3.x: point every photo of a project at the shared `<artifact>/jpg/` folder.

Driven by `core/artifact_folder.py`. The plan maps the photo's current file name to its path under
`--jpg-root`. Keypoints of merged chunks (over 1 GB, only used while matching) are dropped; tie points,
cameras, masks and models stay. Saved with relative paths.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import Metashape

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ms_export_project import _save, join_mask_sets  # noqa: E402


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--psx", required=True)
    ap.add_argument("--jpg-root", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--metrics-out", required=True)
    a = ap.parse_args(argv)
    names = {k.lower(): v for k, v in json.loads(Path(a.plan).read_text(encoding="utf-8"))["names"].items()}
    doc = Metashape.Document()
    doc.open(a.psx, read_only=False, ignore_lock=True)
    res = {"relinked": 0, "not_found": 0, "chunks": [], "keypoints_dropped": 0}
    for chunk in doc.chunks:
        for cam in chunk.cameras:
            if cam.photo is None or not cam.photo.path:
                continue
            rel = names.get(os.path.basename(cam.photo.path).lower())
            new = os.path.join(a.jpg_root, *rel.split("/")) if rel else ""
            if new and os.path.isfile(new):
                photo = cam.photo.copy()  # editing cam.photo in place is not saved: the frame stays "clean"
                photo.path = new
                cam.photo = photo
                res["relinked"] += 1
            else:
                res["not_found"] += 1
        join_mask_sets(chunk)
        if len(doc.chunks) > 1 and chunk.tie_points is not None and chunk.label.startswith("Gộp"):
            chunk.tie_points.removeKeypoints()
            res["keypoints_dropped"] += 1
        res["chunks"].append({"label": chunk.label, "cameras": len(chunk.cameras),
                              "masked": sum(1 for c in chunk.cameras if c.mask),
                              "aligned": sum(1 for c in chunk.cameras if c.transform),
                              "tie_points": len(chunk.tie_points.points) if chunk.tie_points else 0})
    _save(doc)
    Path(a.metrics_out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:
        print(f"[MS ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
