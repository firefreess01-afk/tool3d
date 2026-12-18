"""thin-2sided silhouette warp: STL outline bent in-plane onto a photo outline that bulges by 6 mm."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from core.silhouette_qa import project_points_metashape, rasterize_points_silhouette
from core.thin_sheet_warp import warp_and_verify
from tests.test_multiface_modes import _make_lookat_c2w


def test_silhouette_warp_follows_bulged_edge(tmp_path: Path) -> None:
    sheet = trimesh.creation.box(extents=[260.0, 290.0, 3.0])
    pts, _ = trimesh.sample.sample_surface(sheet, 60000, seed=5)
    pts = np.asarray(pts, dtype=np.float64)
    # Photographed cloth: right edge bulges outward by up to 6 mm (soft cloth laid differently)
    photo = pts.copy()
    right = photo[:, 0] > 0
    photo[right, 0] += 6.0 * (photo[right, 0] / 130.0) * (1.0 - (photo[right, 1] / 145.0) ** 2)

    sensor = {"key": 0, "width": 1200, "height": 900, "f": 1100.0, "cx": 0.0, "cy": 0.0}
    eyes = [np.array([0.0, 0.0, 600.0]), np.array([10.0, 5.0, 610.0]), np.array([140.0, 0.0, 560.0])]
    cams = []
    for i, eye in enumerate(eyes):
        M = _make_lookat_c2w(eye, np.zeros(3), np.array([0.0, 1.0, 0.0]))
        u, v, _ = project_points_metashape(photo, M[:3, :3], M[:3, 3], sensor)
        sil = rasterize_points_silhouette(u, v, sensor["width"], sensor["height"], dilate_radius=2)
        mp = tmp_path / f"c{i}_mask.png"
        Image.fromarray(sil.astype(np.uint8) * 255, mode="L").save(mp)
        cams.append({"key": i, "label": f"c{i}", "enabled": True, "aligned": True, "sensor_key": 0,
                     "mask_path": str(mp), "transform_c2w": M.flatten().tolist()})
    cj = tmp_path / "cameras.json"
    cj.write_text(json.dumps({"sensors": {"0": sensor}, "cameras": cams}), encoding="utf-8")

    warped, info = warp_and_verify(pts, cj, np.eye(4), np.array([0.0, 0.0, 1.0]), mask_scale=1.0,
                                   verify_scale=0.6)
    assert info["applied"] and warped is not None, info
    assert info["median_iou_after"] > info["median_iou_before"] + 0.003, info
    # Right edge moved outward ~6 mm at mid-height; left edge stays put; thickness axis untouched
    mid_r = (pts[:, 0] > 125) & (np.abs(pts[:, 1]) < 20)
    mid_l = (pts[:, 0] < -125) & (np.abs(pts[:, 1]) < 20)
    assert 3.5 < float(np.median(warped[mid_r, 0] - pts[mid_r, 0])) < 8.0
    assert abs(float(np.median(warped[mid_l, 0] - pts[mid_l, 0]))) < 1.5
    assert np.allclose(warped[:, 2], pts[:, 2])
