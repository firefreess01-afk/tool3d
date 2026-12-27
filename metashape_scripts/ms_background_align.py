"""Metashape: align the photos of several poses in ONE frame by the still room / table around the object.

The object itself is hidden by its masks, so moving or flipping it between the poses does not matter.
Output JSON: {"centers": {label: [x, y, z]}, "aligned": n, "total": n}.
"""
import argparse
import json
import os
import sys

import Metashape


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", nargs="+", required=True, help="photo folder of every pose")
    ap.add_argument("--masks", nargs="+", required=True, help="mask folder of every pose, same order (white = object)")
    ap.add_argument("--project", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(sys.argv[1:])
    doc = Metashape.Document()
    doc.save(a.project)
    chunk = doc.addChunk()
    exts = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
    mask_of, files = {}, []
    for photos, masks in zip(a.photos, a.masks):
        by_stem = {os.path.splitext(f)[0].replace("_mask", ""): os.path.join(masks, f) for f in os.listdir(masks)}
        for f in sorted(os.listdir(photos)):
            stem, ext = os.path.splitext(f)
            if ext.lower() in exts and stem in by_stem:
                files.append(os.path.join(photos, f))
                mask_of[os.path.normcase(os.path.abspath(files[-1]))] = by_stem[stem]
    chunk.addPhotos(files)
    for cam in chunk.cameras:  # sorted by name, not by the order added
        m = Metashape.Mask()
        m.load(mask_of[os.path.normcase(os.path.abspath(cam.photo.path))])
        cam.mask = m.invert()
    chunk.matchPhotos(downscale=2, generic_preselection=True, reference_preselection=False, filter_mask=True,
                      mask_tiepoints=False, keypoint_limit=30000, tiepoint_limit=4000)
    chunk.alignCameras()
    centers = {c.label: list(c.transform.translation()) for c in chunk.cameras if c.transform}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"centers": centers, "aligned": len(centers), "total": len(chunk.cameras)}, f)
    print("[MS] background align: %d/%d" % (len(centers), len(chunk.cameras)))


main()
