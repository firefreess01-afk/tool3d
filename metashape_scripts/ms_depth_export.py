"""Metashape Pro 2.3.x script: save the depth maps of an aligned project as float TIFFs plus `cal.json`
(pinhole calibration and camera-to-chunk matrix per photo) for `core/depth_consensus.py`. Read-only."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import Metashape


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="Export depth maps")
    p.add_argument("--project", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--exclude", nargs="*", default=[], help="camera labels to leave out (misplaced photos)")
    a = p.parse_args(argv)
    t0 = time.time()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    doc = Metashape.Document()
    doc.open(a.project, read_only=True)
    chunk = doc.chunk
    if chunk is None or chunk.depth_maps is None:
        raise RuntimeError("Project has no depth maps.")
    skip = set(a.exclude)
    cal = {}
    for cam, dm in chunk.depth_maps.items():
        if cam.transform is None or not cam.enabled or cam.label in skip:
            continue
        k = dm.calibration
        dm.image().save(str(out / f"{cam.label}.tif"))
        cal[cam.label] = {"w": k.width, "h": k.height, "f": k.f, "cx": k.cx, "cy": k.cy,
                          "T": [float(cam.transform[r, c]) for r in range(4) for c in range(4)]}
    (out / "cal.json").write_text(json.dumps(cal), encoding="utf-8")
    print(f"[MS] Exported {len(cal)} depth maps in {time.time() - t0:.0f}s.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:
        print(f"[MS ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
